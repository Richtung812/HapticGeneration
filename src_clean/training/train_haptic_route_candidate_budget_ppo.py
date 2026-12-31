"""Train a one-step route-aware PPO policy for diffusion candidate budgets.

The language reasoner, semantic adapter, generator, both diffusion routes and
the Route-Aware Pairwise Improvement Critic remain frozen.  The policy only
chooses the number of residual trajectories K in {0, 1, 3, 5}.  For K > 0,
all configured residual scales for the first K fixed-order trajectories are
considered, the frozen Critic selects one candidate, and the action-specific
Train-calibrated margin can still reject it in favour of the deterministic
outside option.

Train paired targets are used to evaluate the realised reward of that frozen
selection rule.  No paired target is an input to the policy.  Validation
targets are used for checkpoint selection/reporting only; Test is never read.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, kl_divergence
from torch.optim import AdamW

from src_clean.models.codec_base import ACTION_TO_ID, ID_TO_ACTION
from src_clean.training.train_haptic_route_pairwise_critic import (
    ACTIONS,
    CACHE_VERSION,
    RouteAwarePairwiseImprovementCritic,
    RouteCriticCache,
    RoutePairwiseCriticConfig,
    calibrate_train_action_margins,
    grouped_bootstrap_ci,
    predict_cache,
)
from src_clean.training.train_residual_diffusion import safe_load, set_seed


OBJECTIVE_VERSION = "route_aware_candidate_budget_contextual_ppo_v1"


def parse_int_tuple(value: str) -> Tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected comma-separated integers.") from error
    if not result:
        raise argparse.ArgumentTypeError("The tuple cannot be empty.")
    return result


def parse_float_tuple(value: str) -> Tuple[float, ...]:
    try:
        result = tuple(float(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected comma-separated numbers.") from error
    if not result:
        raise argparse.ArgumentTypeError("The tuple cannot be empty.")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/evaluate route-aware diffusion-budget PPO."
    )
    parser.add_argument("--mode", choices=("train", "evaluate"), required=True)
    parser.add_argument("--train-cache", type=Path, required=True)
    parser.add_argument("--val-cache", type=Path, required=True)
    parser.add_argument("--critic-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy-checkpoint", type=Path)
    parser.add_argument(
        "--candidate-budgets", type=parse_int_tuple, default=(0, 1, 3, 5)
    )
    parser.add_argument(
        "--initial-budget-probabilities", type=parse_float_tuple,
        default=(0.10, 0.15, 0.25, 0.50),
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--rollouts-per-condition", type=int, default=3)
    parser.add_argument("--ppo-update-epochs", type=int, default=6)
    parser.add_argument("--ppo-minibatch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--clip-ratio", type=float, default=0.20)
    parser.add_argument("--value-loss-weight", type=float, default=0.5)
    parser.add_argument("--entropy-weight", type=float, default=0.005)
    parser.add_argument("--anchor-kl-weight", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--target-candidate-reduction", type=float, default=0.40)
    parser.add_argument("--lagrange-learning-rate", type=float, default=0.05)
    parser.add_argument("--initial-lagrange", type=float, default=0.02)
    parser.add_argument(
        "--quality-noninferiority-tolerance", type=float, default=0.005
    )
    parser.add_argument("--critic-batch-size", type=int, default=8)
    parser.add_argument("--score-batch-size", type=int, default=256)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for path, label in (
        (args.train_cache, "Train route-Critic cache"),
        (args.val_cache, "Validation route-Critic cache"),
        (args.critic_checkpoint, "route-aware Critic checkpoint"),
    ):
        if not path.is_file():
            raise FileNotFoundError("Missing {}:\n  {}".format(label, path))
    budgets = tuple(args.candidate_budgets)
    if budgets[0] != 0 or any(a >= b for a, b in zip(budgets, budgets[1:])):
        raise ValueError("Candidate budgets must start at 0 and increase strictly.")
    if len(args.initial_budget_probabilities) != len(budgets):
        raise ValueError("Initial probabilities must match candidate budgets.")
    if min(args.initial_budget_probabilities) <= 0.0:
        raise ValueError("Initial probabilities must be positive.")
    if not 0.0 < args.target_candidate_reduction < 1.0:
        raise ValueError("Target candidate reduction must be within (0, 1).")
    if args.quality_noninferiority_tolerance <= 0.0:
        raise ValueError("Quality non-inferiority tolerance must be positive.")
    if args.bootstrap_samples < 100:
        raise ValueError("At least 100 bootstrap samples are required.")


def prepare_output(path: Path, overwrite: bool) -> Path:
    path = path.resolve()
    if path.exists() and overwrite:
        shutil.rmtree(path)
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(
            "Output exists; pass --overwrite only for a fresh training run:\n  {}".format(path)
        )
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class BudgetPolicyConfig:
    numeric_state_dim: int
    action_count: int = 3
    action_embedding_dim: int = 12
    hidden_dim: int = 192
    dropout: float = 0.10
    candidate_budgets: Tuple[int, ...] = (0, 1, 3, 5)
    initial_probabilities: Tuple[float, ...] = (0.10, 0.15, 0.25, 0.50)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "BudgetPolicyConfig":
        copied = dict(value)
        copied["candidate_budgets"] = tuple(copied["candidate_budgets"])
        copied["initial_probabilities"] = tuple(copied["initial_probabilities"])
        return cls(**copied)


class RouteCandidateBudgetPolicy(nn.Module):
    def __init__(self, config: BudgetPolicyConfig):
        super().__init__()
        self.config = config
        self.action_embedding = nn.Embedding(
            config.action_count, config.action_embedding_dim
        )
        input_dim = config.numeric_state_dim + config.action_embedding_dim
        self.input = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim), nn.SiLU(),
        )
        self.residual = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim), nn.SiLU(), nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.output_norm = nn.LayerNorm(config.hidden_dim)
        self.actor = nn.Linear(config.hidden_dim, len(config.candidate_budgets))
        self.value = nn.Linear(config.hidden_dim, 1)
        self.register_buffer(
            "state_mean", torch.zeros(1, config.numeric_state_dim)
        )
        self.register_buffer(
            "state_std", torch.ones(1, config.numeric_state_dim)
        )
        probability = torch.as_tensor(config.initial_probabilities).float()
        probability = probability / probability.sum()
        nn.init.zeros_(self.actor.weight)
        with torch.no_grad():
            self.actor.bias.copy_(torch.log(probability))
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    @torch.no_grad()
    def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.state_mean.copy_(torch.as_tensor(mean).float().reshape(1, -1))
        self.state_std.copy_(torch.as_tensor(std).float().reshape(1, -1).clamp_min(1e-5))

    def forward(self, state: torch.Tensor, action_id: torch.Tensor) -> dict:
        state = ((state.float() - self.state_mean) / self.state_std).clamp(-8.0, 8.0)
        hidden = self.input(torch.cat((state, self.action_embedding(action_id.long())), dim=-1))
        hidden = self.output_norm(hidden + self.residual(hidden))
        return {"logits": self.actor(hidden), "value": self.value(hidden).squeeze(-1)}


def _waveform_statistics(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    difference = np.diff(values, axis=-1)
    return np.concatenate((
        values.mean(axis=-1), values.std(axis=-1),
        np.sqrt(np.mean(values ** 2, axis=-1) + 1e-8),
        np.mean(np.abs(values), axis=-1), np.max(np.abs(values), axis=-1),
        np.mean(np.abs(difference), axis=-1),
    ), axis=-1).astype(np.float32)


def _spectrum_statistics(values: np.ndarray) -> np.ndarray:
    magnitude = np.maximum(values.astype(np.float32), 0.0)
    normalizer = magnitude.sum(axis=-1, keepdims=True) + 1e-8
    probability = magnitude / normalizer
    frequency = np.linspace(0.0, 1.0, magnitude.shape[-1], dtype=np.float32)
    centroid = (probability * frequency).sum(axis=-1)
    entropy = -(probability * np.log(probability + 1e-8)).sum(axis=-1)
    entropy /= math.log(max(2, magnitude.shape[-1]))
    return np.concatenate((
        magnitude.mean(axis=-1), magnitude.std(axis=-1),
        magnitude.max(axis=-1), centroid, entropy,
    ), axis=-1).astype(np.float32)


def build_state(cache: RouteCriticCache) -> np.ndarray:
    route = np.eye(2, dtype=np.float32)[cache.route_id.astype(np.int64)]
    return np.concatenate((
        cache.semantic.astype(np.float32), cache.control.astype(np.float32),
        cache.control_mask.astype(np.float32), route,
        _waveform_statistics(cache.det_time),
        _spectrum_statistics(cache.det_spectrum),
    ), axis=-1).astype(np.float32)


def validate_candidate_layout(cache: RouteCriticCache, budgets: Sequence[int]) -> np.ndarray:
    maximum = int(cache.num_diffusion_candidates)
    if int(max(budgets)) != maximum:
        raise ValueError("Largest budget must equal cached candidate count {}.".format(maximum))
    count = len(cache.candidate_scales)
    if count % maximum != 0:
        raise ValueError("Candidate axis is not divisible by trajectory count.")
    slot = np.arange(count, dtype=np.int64) % maximum
    for start in range(0, count, maximum):
        block = cache.candidate_scales[start:start + maximum]
        if not np.allclose(block, block[0]):
            raise ValueError("Cache is not scale-major with fixed candidate ordering.")
    return slot


def load_frozen_critic(path: Path, device: torch.device):
    checkpoint = safe_load(path, device)
    if checkpoint.get("cache_version") != CACHE_VERSION:
        raise ValueError("Critic checkpoint/cache version mismatch.")
    config = RoutePairwiseCriticConfig.from_dict(checkpoint["model_config"])
    model = RouteAwarePairwiseImprovementCritic(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    gain_scales = torch.as_tensor(
        checkpoint["gain_scales"], device=device, dtype=torch.float32
    )
    return model, gain_scales, checkpoint


@dataclass
class BudgetOutcomes:
    gain: np.ndarray
    selected_index: np.ndarray
    accepted: np.ndarray
    predicted_gain: np.ndarray


def build_budget_outcomes(
    prediction: np.ndarray,
    cache: RouteCriticCache,
    budgets: Sequence[int],
    candidate_slot: np.ndarray,
    action_calibration: Dict[str, dict],
) -> BudgetOutcomes:
    sample_count = len(cache)
    budget_count = len(budgets)
    gain = np.zeros((sample_count, budget_count), dtype=np.float32)
    selected_index = np.full((sample_count, budget_count), -1, dtype=np.int64)
    accepted = np.zeros((sample_count, budget_count), dtype=bool)
    predicted_gain = np.zeros((sample_count, budget_count), dtype=np.float32)
    rows = np.arange(sample_count)
    margins = np.asarray([
        action_calibration[ID_TO_ACTION[int(value)]]["margin"]
        for value in cache.action_id
    ], dtype=np.float32)
    for budget_action, budget in enumerate(budgets):
        if budget == 0:
            continue
        eligible = np.flatnonzero(candidate_slot < int(budget))
        local = prediction[:, eligible].argmax(axis=1)
        chosen = eligible[local]
        score = prediction[rows, chosen]
        use = score > margins
        selected_index[:, budget_action] = chosen
        accepted[:, budget_action] = use
        predicted_gain[:, budget_action] = score
        gain[:, budget_action] = np.where(
            use, cache.target_gain[rows, chosen], 0.0
        )
    return BudgetOutcomes(gain, selected_index, accepted, predicted_gain)


def deterministic_policy_actions(
    model: RouteCandidateBudgetPolicy,
    state: np.ndarray,
    action_id: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    output = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(state), batch_size):
            end = min(start + batch_size, len(state))
            value = model(
                torch.from_numpy(state[start:end]).to(device),
                torch.from_numpy(action_id[start:end]).to(device),
            )["logits"].argmax(dim=-1)
            output.append(value.cpu().numpy())
    return np.concatenate(output).astype(np.int64)


def evaluate_policy_arrays(
    policy: RouteCandidateBudgetPolicy,
    state: np.ndarray,
    cache: RouteCriticCache,
    outcomes: BudgetOutcomes,
    budgets: Sequence[int],
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    budget_action = deterministic_policy_actions(
        policy, state, cache.action_id.astype(np.int64), device, args.score_batch_size
    )
    rows = np.arange(len(cache))
    selected_gain = outcomes.gain[rows, budget_action]
    selected_index = outcomes.selected_index[rows, budget_action]
    accepted = outcomes.accepted[rows, budget_action]
    chosen_budget = np.asarray(budgets, dtype=np.int64)[budget_action]
    fixed_five_action = int(list(budgets).index(max(budgets)))
    fixed_five_gain = outcomes.gain[:, fixed_five_action]
    difference_vs_fixed = selected_gain - fixed_five_gain
    ci_det = grouped_bootstrap_ci(
        selected_gain, cache.material_id, args.bootstrap_samples, args.seed + 600
    )
    ci_fixed = grouped_bootstrap_ci(
        difference_vs_fixed, cache.material_id,
        args.bootstrap_samples, args.seed + 610,
    )
    maximum = float(max(budgets))
    mean_budget = float(chosen_budget.mean())
    reduction = float(1.0 - mean_budget / maximum)
    return {
        "budget_action": budget_action,
        "chosen_budget": chosen_budget,
        "selected_gain": selected_gain,
        "selected_index": selected_index,
        "accepted": accepted,
        "mean_gain": float(selected_gain.mean()),
        "gain_ci_vs_deterministic": ci_det,
        "mean_gain_difference_vs_fixed_k5": float(difference_vs_fixed.mean()),
        "gain_difference_ci_vs_fixed_k5": ci_fixed,
        "mean_candidate_budget": mean_budget,
        "candidate_reduction_fraction": reduction,
        "acceptance_rate": float(accepted.mean()),
    }


def fixed_budget_summary(
    cache: RouteCriticCache,
    outcomes: BudgetOutcomes,
    budgets: Sequence[int],
    args: argparse.Namespace,
) -> dict:
    result = {}
    for action_index, budget in enumerate(budgets):
        gain = outcomes.gain[:, action_index]
        ci = grouped_bootstrap_ci(
            gain, cache.material_id, args.bootstrap_samples,
            args.seed + 700 + action_index,
        )
        result[str(budget)] = {
            "mean_gain_vs_deterministic": float(gain.mean()),
            "grouped_bootstrap_95_percent_ci": list(ci),
            "total": float(np.mean(cache.deterministic_total - gain)),
            "acceptance_rate": float(outcomes.accepted[:, action_index].mean()),
            "residual_trajectory_budget": int(budget),
            "candidate_waveforms_scored": int(
                budget * (len(cache.candidate_scales) // cache.num_diffusion_candidates)
            ),
        }
    return result


def ppo_update(
    policy: RouteCandidateBudgetPolicy,
    optimizer: AdamW,
    states: torch.Tensor,
    actions: torch.Tensor,
    old_log_prob: torch.Tensor,
    returns: torch.Tensor,
    advantages: torch.Tensor,
    anchor_probability: torch.Tensor,
    args: argparse.Namespace,
) -> dict:
    count = len(states)
    metrics = {"loss": [], "policy": [], "value": [], "entropy": [], "kl": []}
    for _ in range(args.ppo_update_epochs):
        order = torch.randperm(count, device=states.device)
        for start in range(0, count, args.ppo_minibatch_size):
            index = order[start:start + args.ppo_minibatch_size]
            output = policy(states[index, :-1], states[index, -1].long())
            distribution = Categorical(logits=output["logits"])
            log_prob = distribution.log_prob(actions[index])
            ratio = torch.exp(log_prob - old_log_prob[index])
            clipped = ratio.clamp(1.0 - args.clip_ratio, 1.0 + args.clip_ratio)
            policy_loss = -torch.minimum(
                ratio * advantages[index], clipped * advantages[index]
            ).mean()
            value_loss = F.smooth_l1_loss(output["value"], returns[index])
            entropy = distribution.entropy().mean()
            anchor = Categorical(probs=anchor_probability.expand(len(index), -1))
            anchor_kl = kl_divergence(distribution, anchor).mean()
            loss = (
                policy_loss + args.value_loss_weight * value_loss
                - args.entropy_weight * entropy
                + args.anchor_kl_weight * anchor_kl
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
            optimizer.step()
            metrics["loss"].append(float(loss.detach().cpu()))
            metrics["policy"].append(float(policy_loss.detach().cpu()))
            metrics["value"].append(float(value_loss.detach().cpu()))
            metrics["entropy"].append(float(entropy.detach().cpu()))
            metrics["kl"].append(float(anchor_kl.detach().cpu()))
    return {key: float(np.mean(value)) for key, value in metrics.items()}


def train_policy(
    policy: RouteCandidateBudgetPolicy,
    train_state: np.ndarray,
    train_cache: RouteCriticCache,
    train_outcomes: BudgetOutcomes,
    val_state: np.ndarray,
    val_cache: RouteCriticCache,
    val_outcomes: BudgetOutcomes,
    critic_gain_scales: np.ndarray,
    output: Path,
    device: torch.device,
    action_calibration: Dict[str, dict],
    args: argparse.Namespace,
) -> Tuple[RouteCandidateBudgetPolicy, int, float, list]:
    optimizer = AdamW(
        policy.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    prior = torch.as_tensor(
        args.initial_budget_probabilities, device=device, dtype=torch.float32
    )
    prior = prior / prior.sum()
    budgets_tensor = torch.as_tensor(
        args.candidate_budgets, device=device, dtype=torch.float32
    )
    maximum_budget = float(max(args.candidate_budgets))
    target_cost = 1.0 - float(args.target_candidate_reduction)
    lagrange = float(args.initial_lagrange)
    state_tensor = torch.from_numpy(train_state).to(device)
    action_tensor = torch.from_numpy(train_cache.action_id.astype(np.int64)).to(device)
    quality = train_outcomes.gain / np.maximum(
        critic_gain_scales[train_cache.action_id][:, None], 1e-4
    )
    quality_tensor = torch.from_numpy(quality.astype(np.float32)).to(device)
    checkpoint_path = output / "best_route_candidate_budget_ppo.pt"
    history = []
    best_score, best_epoch, stale = math.inf, -1, 0

    for epoch in range(1, args.epochs + 1):
        repeated = np.repeat(np.arange(len(train_cache)), args.rollouts_per_condition)
        rng = np.random.default_rng(args.seed + epoch)
        rng.shuffle(repeated)
        index = torch.from_numpy(repeated.astype(np.int64)).to(device)
        rollout_state = state_tensor[index]
        rollout_action_id = action_tensor[index]
        policy.eval()
        with torch.no_grad():
            old = policy(rollout_state, rollout_action_id)
            distribution = Categorical(logits=old["logits"])
            budget_action = distribution.sample()
            old_log_prob = distribution.log_prob(budget_action)
            quality_reward = quality_tensor[index, budget_action]
            cost = budgets_tensor[budget_action] / maximum_budget
            reward = quality_reward - lagrange * (cost - target_cost)
            returns = reward
            advantage = reward - old["value"]
            advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-6)
        packed_state = torch.cat(
            (rollout_state, rollout_action_id.float().unsqueeze(-1)), dim=-1
        )
        policy.train()
        ppo = ppo_update(
            policy, optimizer, packed_state, budget_action, old_log_prob,
            returns, advantage, prior, args,
        )
        mean_cost = float(cost.mean().cpu())
        lagrange = max(
            0.0, lagrange + args.lagrange_learning_rate * (mean_cost - target_cost)
        )
        validation = evaluate_policy_arrays(
            policy, val_state, val_cache, val_outcomes,
            args.candidate_budgets, device, args,
        )
        budget_excess = max(
            0.0,
            validation["mean_candidate_budget"] / maximum_budget - target_cost,
        )
        gain_ci_lower = float(validation["gain_ci_vs_deterministic"][0])
        gain_difference_ci_lower = float(
            validation["gain_difference_ci_vs_fixed_k5"][0]
        )
        noninferiority_excess = max(
            0.0,
            -args.quality_noninferiority_tolerance - gain_difference_ci_lower,
        )
        selection_score = (
            -gain_ci_lower
            + 2.0 * budget_excess
            + 10.0 * noninferiority_excess
        )
        record = {
            "epoch": epoch,
            "validation_selection_score": float(selection_score),
            "rollout_quality_reward_mean": float(quality_reward.mean().cpu()),
            "rollout_mean_candidate_cost": mean_cost,
            "lagrange_multiplier": float(lagrange),
            **{"ppo_{}".format(key): value for key, value in ppo.items()},
            "val_mean_gain": validation["mean_gain"],
            "val_gain_ci_lower_vs_deterministic": gain_ci_lower,
            "val_gain_ci_upper_vs_deterministic": float(
                validation["gain_ci_vs_deterministic"][1]
            ),
            "val_mean_candidate_budget": validation["mean_candidate_budget"],
            "val_candidate_reduction_fraction": validation["candidate_reduction_fraction"],
            "val_gain_difference_vs_fixed_k5": validation[
                "mean_gain_difference_vs_fixed_k5"
            ],
            "val_gain_difference_ci_lower_vs_fixed_k5": gain_difference_ci_lower,
            "val_gain_difference_ci_upper_vs_fixed_k5": float(
                validation["gain_difference_ci_vs_fixed_k5"][1]
            ),
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if selection_score < best_score - 1e-9:
            best_score, best_epoch, stale = float(selection_score), epoch, 0
            torch.save({
                "model": "Route-Aware Candidate-Budget Contextual PPO",
                "objective_version": OBJECTIVE_VERSION,
                "epoch": epoch,
                "model_config": policy.config.to_dict(),
                "model_state_dict": policy.state_dict(),
                "action_margin_calibration": action_calibration,
                "critic_gain_scales": critic_gain_scales,
                "target_candidate_reduction": args.target_candidate_reduction,
                "quality_noninferiority_tolerance": args.quality_noninferiority_tolerance,
                "checkpoint_selection_rule": (
                    "maximize Validation grouped-material bootstrap lower bound "
                    "vs deterministic subject to candidate reduction and "
                    "fixed-K5 noninferiority lower-bound constraints"
                ),
                "lagrange_multiplier": lagrange,
            }, checkpoint_path)
        else:
            stale += 1
            if stale >= args.patience:
                print("Early stopping.", flush=True)
                break
    pd.DataFrame(history).to_csv(
        output / "route_candidate_budget_ppo_history.csv",
        index=False, encoding="utf-8-sig",
    )
    checkpoint = safe_load(checkpoint_path, device)
    policy.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return policy, best_epoch, best_score, history


def final_report(
    policy: RouteCandidateBudgetPolicy,
    val_state: np.ndarray,
    val_cache: RouteCriticCache,
    val_outcomes: BudgetOutcomes,
    action_calibration: Dict[str, dict],
    critic_checkpoint: dict,
    output: Path,
    device: torch.device,
    args: argparse.Namespace,
    best_epoch: int,
    best_score: float,
) -> dict:
    adaptive = evaluate_policy_arrays(
        policy, val_state, val_cache, val_outcomes,
        args.candidate_budgets, device, args,
    )
    fixed = fixed_budget_summary(
        val_cache, val_outcomes, args.candidate_budgets, args
    )
    counts = {
        str(budget): int(np.sum(adaptive["chosen_budget"] == budget))
        for budget in args.candidate_budgets
    }
    per_action = {}
    for action in ACTIONS:
        selected = val_cache.action_id == ACTION_TO_ID[action]
        action_gain = adaptive["selected_gain"][selected]
        action_ci = grouped_bootstrap_ci(
            action_gain, val_cache.material_id[selected], args.bootstrap_samples,
            args.seed + 800 + ACTION_TO_ID[action],
        )
        per_action[action] = {
            "samples": int(selected.sum()),
            "mean_gain_vs_deterministic": float(action_gain.mean()),
            "grouped_bootstrap_95_percent_ci": list(action_ci),
            "mean_candidate_budget": float(adaptive["chosen_budget"][selected].mean()),
            "candidate_reduction_fraction": float(
                1.0 - adaptive["chosen_budget"][selected].mean()
                / max(args.candidate_budgets)
            ),
            "acceptance_rate": float(adaptive["accepted"][selected].mean()),
        }
    rows = []
    for row_index, sample_id in enumerate(val_cache.sample_id):
        candidate_index = int(adaptive["selected_index"][row_index])
        rows.append({
            "sample_id": str(sample_id),
            "material_id": int(val_cache.material_id[row_index]),
            "action": ID_TO_ACTION[int(val_cache.action_id[row_index])],
            "candidate_budget": int(adaptive["chosen_budget"][row_index]),
            "accepted": bool(adaptive["accepted"][row_index]),
            "selected_candidate_index": candidate_index,
            "selected_scale": (
                float(val_cache.candidate_scales[candidate_index])
                if candidate_index >= 0 else 0.0
            ),
            "true_gain_reporting_only": float(adaptive["selected_gain"][row_index]),
            "deterministic_total": float(val_cache.deterministic_total[row_index]),
            "selected_total_reporting_only": float(
                val_cache.deterministic_total[row_index]
                - adaptive["selected_gain"][row_index]
            ),
        })
    table_path = output / "route_candidate_budget_ppo_validation.csv"
    pd.DataFrame(rows).to_csv(table_path, index=False, encoding="utf-8-sig")
    ready = bool(
        adaptive["gain_ci_vs_deterministic"][0] > 0.0
        and adaptive["gain_difference_ci_vs_fixed_k5"][0]
        >= -args.quality_noninferiority_tolerance
        and adaptive["candidate_reduction_fraction"]
        >= args.target_candidate_reduction
    )
    summary = {
        "completed": True,
        "test_used": False,
        "evaluation_split": "val",
        "model": "Route-Aware Candidate-Budget Contextual PPO",
        "objective_version": OBJECTIVE_VERSION,
        "policy_is_one_step_contextual_bandit": True,
        "frozen_modules": [
            "language_reasoner", "semantic_adapter", "generator", "codec",
            "latent_residual_diffusion", "signal_residual_diffusion",
            "route_pairwise_critic",
        ],
        "train_ground_truth_used_for_policy_reward": True,
        "paired_ground_truth_available_to_deployed_policy": False,
        "validation_ground_truth_used_for_checkpoint_selection_and_reporting": True,
        "validation_ground_truth_used_for_policy_gradient": False,
        "candidate_budget_definition": (
            "number of fixed-order residual trajectories; every retained "
            "trajectory is evaluated across all cached residual scales"
        ),
        "candidate_budgets": list(args.candidate_budgets),
        "residual_scales": sorted(set(
            float(value) for value in val_cache.candidate_scales.tolist()
        )),
        "action_router": {
            "press": "latent_z_material_z_low",
            "tap": "latent_z_material_z_low",
            "slide": "output_signal_residual",
        },
        "train_calibrated_action_margins": action_calibration,
        "fixed_budget_validation": fixed,
        "adaptive_mean_gain_vs_deterministic": adaptive["mean_gain"],
        "adaptive_gain_ci_vs_deterministic": list(
            adaptive["gain_ci_vs_deterministic"]
        ),
        "adaptive_selected_total": float(
            np.mean(val_cache.deterministic_total - adaptive["selected_gain"])
        ),
        "deterministic_total": float(val_cache.deterministic_total.mean()),
        "adaptive_mean_gain_difference_vs_fixed_k5": adaptive[
            "mean_gain_difference_vs_fixed_k5"
        ],
        "adaptive_gain_difference_ci_vs_fixed_k5": list(
            adaptive["gain_difference_ci_vs_fixed_k5"]
        ),
        "quality_noninferiority_tolerance": args.quality_noninferiority_tolerance,
        "adaptive_mean_candidate_budget": adaptive["mean_candidate_budget"],
        "candidate_reduction_fraction": adaptive["candidate_reduction_fraction"],
        "adaptive_acceptance_rate": adaptive["acceptance_rate"],
        "selected_budget_counts": counts,
        "per_action": per_action,
        "best_epoch": int(best_epoch),
        "best_validation_selection_score": float(best_score),
        "checkpoint_selection_rule": (
            "Maximize the grouped-material Validation bootstrap lower bound "
            "versus deterministic, subject to the candidate-reduction target "
            "and the fixed-K5 noninferiority lower-bound constraint."
        ),
        "checkpoint": "best_route_candidate_budget_ppo.pt",
        "critic_checkpoint_epoch": int(critic_checkpoint.get("epoch", -1)),
        "route_budget_ppo_ready": ready,
        "latency_claim_ready": False,
        "latency_next_step": (
            "If quality and candidate-reduction criteria pass, benchmark actual "
            "online CUDA mean/P95 latency against fixed K=1, K=3 and K=5."
        ),
        "decision_rule": (
            "Confirm PPO only when its grouped-material Validation gain lower "
            "bound versus deterministic is above zero, its lower bound versus "
            "fixed K=5 is at least -0.005, and it reduces residual trajectories "
            "by at least 40 percent. Test remains untouched."
        ),
        "table": table_path.name,
    }
    summary_path = output / "route_candidate_budget_ppo_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def prepare_data(args: argparse.Namespace, device: torch.device):
    train_cache = RouteCriticCache(args.train_cache)
    val_cache = RouteCriticCache(args.val_cache)
    train_slot = validate_candidate_layout(train_cache, args.candidate_budgets)
    val_slot = validate_candidate_layout(val_cache, args.candidate_budgets)
    if not np.array_equal(train_slot, val_slot):
        raise ValueError("Train/Validation candidate layouts differ.")
    critic, gain_scales, critic_checkpoint = load_frozen_critic(
        args.critic_checkpoint, device
    )
    train_prediction = predict_cache(
        critic, train_cache, device, gain_scales, args
    )
    val_prediction = predict_cache(
        critic, val_cache, device, gain_scales, args
    )
    action_calibration = calibrate_train_action_margins(
        train_prediction, train_cache, args
    )
    train_outcomes = build_budget_outcomes(
        train_prediction, train_cache, args.candidate_budgets,
        train_slot, action_calibration,
    )
    val_outcomes = build_budget_outcomes(
        val_prediction, val_cache, args.candidate_budgets,
        val_slot, action_calibration,
    )
    return {
        "train_cache": train_cache,
        "val_cache": val_cache,
        "train_state": build_state(train_cache),
        "val_state": build_state(val_cache),
        "train_outcomes": train_outcomes,
        "val_outcomes": val_outcomes,
        "action_calibration": action_calibration,
        "critic_gain_scales": gain_scales.detach().cpu().numpy(),
        "critic_checkpoint": critic_checkpoint,
    }


def train(args: argparse.Namespace) -> None:
    validate_args(args)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = prepare_output(args.output, args.overwrite)
    data = prepare_data(args, device)
    mean = data["train_state"].mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(
        data["train_state"].std(axis=0, dtype=np.float64), 1e-4
    ).astype(np.float32)
    config = BudgetPolicyConfig(
        numeric_state_dim=data["train_state"].shape[1],
        candidate_budgets=tuple(args.candidate_budgets),
        initial_probabilities=tuple(args.initial_budget_probabilities),
    )
    policy = RouteCandidateBudgetPolicy(config).to(device)
    policy.set_normalization(mean, std)
    policy, best_epoch, best_score, _ = train_policy(
        policy, data["train_state"], data["train_cache"],
        data["train_outcomes"], data["val_state"], data["val_cache"],
        data["val_outcomes"], data["critic_gain_scales"], output, device,
        data["action_calibration"], args,
    )
    final_report(
        policy, data["val_state"], data["val_cache"], data["val_outcomes"],
        data["action_calibration"], data["critic_checkpoint"], output,
        device, args, best_epoch, best_score,
    )


def evaluate(args: argparse.Namespace) -> None:
    validate_args(args)
    if args.policy_checkpoint is None:
        raise ValueError("--policy-checkpoint is required in evaluate mode.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    data = prepare_data(args, device)
    checkpoint = safe_load(args.policy_checkpoint, device)
    config = BudgetPolicyConfig.from_dict(checkpoint["model_config"])
    policy = RouteCandidateBudgetPolicy(config).to(device)
    policy.load_state_dict(checkpoint["model_state_dict"], strict=True)
    final_report(
        policy, data["val_state"], data["val_cache"], data["val_outcomes"],
        checkpoint["action_margin_calibration"], data["critic_checkpoint"],
        args.output, device, args, int(checkpoint["epoch"]), float("nan"),
    )


def main() -> None:
    args = parse_args()
    if args.mode == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
