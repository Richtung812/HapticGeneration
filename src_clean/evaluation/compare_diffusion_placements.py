"""One-run Validation benchmark for residual-diffusion design choices.

Expensive DDIM residuals are sampled once and reused for placement comparison,
small-scale search, deterministic fallback, latent-component ablations,
per-action/per-material summaries and latency measurement.

The component study masks/scales residuals from one jointly trained latent
model. It is an inference ablation, not four separately trained models.
Validation truth is used only for Oracle upper bounds. Critic, PPO and Test are
never used.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src_clean.models.codec_base import (
    ACTION_TO_ID,
    ACTION_VALID_CHANNELS,
    ACTION_VALID_LENGTH,
    ID_TO_ACTION,
    action_reconstruction_loss,
)
from src_clean.models.residual_diffusion import (
    SignalResidualDiffusionConfig,
    SignalResidualDiffusionSchedule,
    SignalResidualDiffusionUNet,
)
from src_clean.training.train_generator_stage2 import (
    SemanticSignalDataset,
    denormalize_prediction,
    move_batch,
)
from src_clean.training.train_latent_residual_diffusion import (
    CACHE_VERSION,
    LATENT_LENGTH,
    decode_prediction,
    denormalize_residual as denormalize_latent_residual,
    load_residual_stats as load_latent_residual_stats,
    pack_latent,
    unpack_latent,
)
from src_clean.training.train_residual_diffusion import (
    build_valid_mask_from_length,
    denormalize_residual as denormalize_signal_residual,
    load_residual_stats as load_signal_residual_stats,
    load_step6_model,
    safe_load,
)
from src_clean.utils.model_io import load_codec, load_generator, load_latent_stats


ACTIONS = ("press", "tap", "slide")
COMMON_ACTIONS = ("tap", "slide")
VIBRATION_CHANNELS = (3, 4, 5)
REFERENCE_SCALE = 0.10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the consolidated diffusion-design Validation benchmark."
    )
    parser.add_argument("--semantic-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--signal-root", type=Path, required=True)
    parser.add_argument("--signal-normalization", type=Path, required=True)
    parser.add_argument("--latent-root", type=Path, required=True)
    parser.add_argument("--latent-normalization", type=Path, required=True)
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
    parser.add_argument("--codec-checkpoint", type=Path, required=True)
    parser.add_argument("--latent-diffusion-checkpoint", type=Path, required=True)
    parser.add_argument("--latent-residual-stats", type=Path, required=True)
    parser.add_argument("--signal-diffusion-checkpoint", type=Path, required=True)
    parser.add_argument("--signal-residual-stats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-candidates", type=int, default=5)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument(
        "--candidate-scales",
        type=float,
        nargs="+",
        default=[0.02, 0.05, 0.10, 0.15, 0.25, 0.50, 1.00],
    )
    parser.add_argument(
        "--independent-scales",
        type=float,
        nargs="+",
        default=[0.05, 0.10, 0.25],
    )
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}:\n  {path}")


def validate_args(args: argparse.Namespace) -> None:
    for path, label in (
        (args.manifest, "manifest"),
        (args.signal_normalization, "signal normalization"),
        (args.latent_normalization, "latent normalization"),
        (args.generator_checkpoint, "generator checkpoint"),
        (args.codec_checkpoint, "codec checkpoint"),
        (args.latent_diffusion_checkpoint, "latent diffusion checkpoint"),
        (args.latent_residual_stats, "latent residual statistics"),
        (args.signal_diffusion_checkpoint, "signal diffusion checkpoint"),
        (args.signal_residual_stats, "signal residual statistics"),
    ):
        require_file(path, label)
    for path, label in (
        (args.semantic_root, "semantic root"),
        (args.signal_root, "signal root"),
        (args.latent_root, "latent root"),
    ):
        if not path.is_dir():
            raise FileNotFoundError(f"Missing {label}:\n  {path}")
    if args.num_candidates < 2:
        raise ValueError("--num-candidates must be at least 2.")
    if args.ddim_steps < 2:
        raise ValueError("--ddim-steps must be at least 2.")
    if args.bootstrap_samples < 100:
        raise ValueError("--bootstrap-samples must be at least 100.")
    for name, values in (
        ("candidate scales", args.candidate_scales),
        ("independent scales", args.independent_scales),
    ):
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate values in {name}.")
        if any(not 0.0 < value <= 1.0 for value in values):
            raise ValueError(f"Every value in {name} must be within (0, 1].")
    if not any(abs(value - REFERENCE_SCALE) < 1e-8 for value in args.candidate_scales):
        raise ValueError("--candidate-scales must include 0.10.")


def prepare_output(path: Path, overwrite: bool) -> Path:
    path = path.resolve()
    if path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output exists: {path}\nRe-run with --overwrite to replace it."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_latent_model(path: Path, device: torch.device):
    checkpoint = safe_load(path, device)
    if checkpoint.get("cache_version") != CACHE_VERSION:
        raise ValueError("Latent checkpoint is not the current effective model.")
    config = SignalResidualDiffusionConfig.from_dict(checkpoint["model_config"])
    model = SignalResidualDiffusionUNet(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    schedule = SignalResidualDiffusionSchedule(config).to(device)
    return model, schedule, checkpoint


def loss_from_signal(
    signal: torch.Tensor, batch: dict
) -> tuple[torch.Tensor, torch.Tensor]:
    total = signal.new_zeros(signal.shape[0])
    mae = total.clone()
    for action in ACTIONS:
        selected = batch["action_id"] == ACTION_TO_ID[action]
        if not bool(selected.any()):
            continue
        losses = action_reconstruction_loss(
            action, signal[selected], batch["signal"][selected]
        )
        total[selected] = losses["total_per_sample"].to(total.dtype)
        mae[selected] = losses["mae_per_sample"].to(mae.dtype)
    return total, mae


def sample_diversity(signals: list[np.ndarray], action: str) -> float:
    length = ACTION_VALID_LENGTH[action]
    channels = list(ACTION_VALID_CHANNELS[action])
    distances = []
    for first in range(len(signals)):
        for second in range(first + 1, len(signals)):
            distances.append(float(np.mean(np.abs(
                signals[first][channels, :length]
                - signals[second][channels, :length]
            ))))
    return float(np.mean(distances)) if distances else 0.0


def latent_configurations(
    candidate_scales: list[float], independent_scales: list[float]
) -> list[dict]:
    small = [value for value in candidate_scales if value <= 0.25 + 1e-8]
    configs: list[dict] = []
    for value in small:
        configs.extend([
            {
                "design": "z_material_only",
                "config_id": f"material_m{value:.2f}_l0.00",
                "alpha_material": value,
                "alpha_low": 0.0,
            },
            {
                "design": "z_low_only",
                "config_id": f"low_m0.00_l{value:.2f}",
                "alpha_material": 0.0,
                "alpha_low": value,
            },
        ])
    for value in candidate_scales:
        configs.append({
            "design": "joint_tied",
            "config_id": f"joint_m{value:.2f}_l{value:.2f}",
            "alpha_material": value,
            "alpha_low": value,
        })
    for material_scale in independent_scales:
        for low_scale in independent_scales:
            if abs(material_scale - low_scale) < 1e-8:
                continue
            configs.append({
                "design": "joint_independent",
                "config_id": f"independent_m{material_scale:.2f}_l{low_scale:.2f}",
                "alpha_material": material_scale,
                "alpha_low": low_scale,
            })
    ids = [value["config_id"] for value in configs]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Latent configuration IDs are not unique.")
    return configs


def add_condition_rows(
    rows: list[dict],
    placement: str,
    design: str,
    config_id: str,
    alpha_material: float | None,
    alpha_low: float | None,
    alpha_signal: float | None,
    batch: dict,
    deterministic_total: np.ndarray,
    candidate_totals: list[np.ndarray],
    candidate_signals: list[np.ndarray],
    applicable: np.ndarray,
) -> None:
    stacked = np.stack(candidate_totals, axis=1)
    material_ids = batch["material_id"].detach().cpu().numpy()
    action_ids = batch["action_id"].detach().cpu().numpy()
    for local_index, sample_id in enumerate(batch["sample_id"]):
        if not bool(applicable[local_index]):
            continue
        action = ID_TO_ACTION[int(action_ids[local_index])]
        signals = [value[local_index] for value in candidate_signals]
        rows.append({
            "sample_id": str(sample_id),
            "material_id": int(material_ids[local_index]),
            "action": action,
            "placement": placement,
            "design": design,
            "config_id": config_id,
            "alpha_material": alpha_material,
            "alpha_low": alpha_low,
            "alpha_signal": alpha_signal,
            "deterministic_total": float(deterministic_total[local_index]),
            "random_candidate_total": float(stacked[local_index, 0]),
            "oracle_candidate_total": float(stacked[local_index].min()),
            "oracle_candidate_index": int(stacked[local_index].argmin()),
            "candidate_diversity_l1": sample_diversity(signals, action),
        })


def material_bootstrap_ci(
    material_improvements: np.ndarray, samples: int, seed: int
) -> list[float]:
    rng = np.random.default_rng(seed)
    count = len(material_improvements)
    draws = rng.integers(0, count, size=(samples, count))
    means = material_improvements[draws].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def oracle_condition_frame(
    frame: pd.DataFrame,
    placement: str,
    designs: tuple[str, ...],
    actions: tuple[str, ...],
) -> pd.DataFrame:
    """Return one mixed-scale Oracle record per condition.

    The returned ground-truth Oracle is for Validation analysis only.  It is
    never an input to a deployable selector.
    """
    selected = frame.loc[
        (frame["placement"] == placement)
        & (frame["design"].isin(designs))
        & (frame["action"].isin(actions))
    ].copy()
    if selected.empty:
        raise ValueError(
            f"No rows for placement={placement}, designs={designs}, "
            f"actions={actions}."
        )
    index_columns = [
        "sample_id", "material_id", "action", "deterministic_total"
    ]
    oracle = selected.pivot_table(
        index=index_columns,
        columns="config_id",
        values="oracle_candidate_total",
        aggfunc="first",
    )
    result = oracle.index.to_frame(index=False).reset_index(drop=True)
    result["oracle_candidate_total"] = oracle.min(axis=1).to_numpy(
        dtype=np.float64
    )
    result["oracle_config_id"] = oracle.idxmin(axis=1).to_numpy(dtype=object)
    result["oracle_with_fallback_total"] = np.minimum(
        result["deterministic_total"].to_numpy(dtype=np.float64),
        result["oracle_candidate_total"].to_numpy(dtype=np.float64),
    )
    result["accepted"] = (
        result["oracle_candidate_total"] < result["deterministic_total"]
    )
    result["improvement"] = (
        result["deterministic_total"]
        - result["oracle_with_fallback_total"]
    )
    result["placement"] = placement
    result["design"] = "+".join(designs)
    return result


def summarize_condition_oracle(
    conditions: pd.DataFrame,
    bootstrap_samples: int,
    seed: int,
) -> dict:
    deterministic_total = float(conditions["deterministic_total"].mean())
    oracle_total = float(conditions["oracle_candidate_total"].mean())
    fallback_total = float(conditions["oracle_with_fallback_total"].mean())
    material = conditions.groupby("material_id", as_index=False).agg(
        samples=("sample_id", "count"),
        deterministic_total=("deterministic_total", "mean"),
        oracle_with_fallback_total=("oracle_with_fallback_total", "mean"),
        mean_improvement=("improvement", "mean"),
    )
    material["improvement_percent"] = (
        100.0 * material["mean_improvement"] / material["deterministic_total"]
    )
    ci = material_bootstrap_ci(
        material["mean_improvement"].to_numpy(dtype=np.float64),
        bootstrap_samples,
        seed,
    )
    return {
        "actions": sorted(str(value) for value in conditions["action"].unique()),
        "samples": int(len(conditions)),
        "materials": int(conditions["material_id"].nunique()),
        "deterministic_total": deterministic_total,
        "mixed_candidate_oracle_total": oracle_total,
        "mixed_oracle_with_fallback_total": fallback_total,
        "mixed_oracle_improvement_vs_deterministic_percent": (
            100.0 * (deterministic_total - oracle_total) / deterministic_total
        ),
        "fallback_oracle_improvement_vs_deterministic_percent": (
            100.0 * (deterministic_total - fallback_total) / deterministic_total
        ),
        "fallback_acceptance_rate": float(conditions["accepted"].mean()),
        "material_equal_weight_mean_improvement": float(
            material["mean_improvement"].mean()
        ),
        "material_bootstrap_95_percent_ci_for_mean_improvement": ci,
        "per_material": json.loads(material.to_json(orient="records")),
    }


def build_action_routed_oracle(
    frame: pd.DataFrame,
    bootstrap_samples: int,
    seed: int,
) -> tuple[dict, pd.DataFrame]:
    route = {
        "press": ("latent_residual", ("joint_tied",)),
        "tap": ("latent_residual", ("joint_tied",)),
        "slide": ("output_signal_residual", ("output_signal",)),
    }
    routed_parts = []
    for action in ACTIONS:
        placement, designs = route[action]
        part = oracle_condition_frame(frame, placement, designs, (action,))
        part["route"] = f"{action}->{placement}"
        routed_parts.append(part)
    routed = pd.concat(routed_parts, ignore_index=True)
    summary = summarize_condition_oracle(routed, bootstrap_samples, seed)
    summary.update({
        "route": {
            "press": "latent_z_material_z_low",
            "tap": "latent_z_material_z_low",
            "slide": "output_signal_residual",
        },
        "computed_from_condition_level_candidates_in_this_run": True,
        "deployable": False,
        "reason_not_deployable": (
            "Ground-truth Validation loss selects the candidate within each "
            "routed branch. A learned selector is still required."
        ),
    })
    return summary, routed


def paired_placement_comparison(
    frame: pd.DataFrame,
    actions: tuple[str, ...],
    bootstrap_samples: int,
    seed: int,
) -> tuple[dict, pd.DataFrame]:
    latent = oracle_condition_frame(
        frame, "latent_residual", ("joint_tied",), actions
    )
    signal = oracle_condition_frame(
        frame, "output_signal_residual", ("output_signal",), actions
    )
    keys = ["sample_id", "material_id", "action", "deterministic_total"]
    paired = latent[keys + [
        "oracle_with_fallback_total", "improvement"
    ]].merge(
        signal[keys + ["oracle_with_fallback_total", "improvement"]],
        on=keys,
        how="inner",
        validate="one_to_one",
        suffixes=("_latent", "_output_signal"),
    )
    if len(paired) != len(latent) or len(paired) != len(signal):
        raise RuntimeError(
            "Latent/output condition sets differ; paired comparison is invalid."
        )
    paired["output_minus_latent_improvement"] = (
        paired["improvement_output_signal"] - paired["improvement_latent"]
    )
    material = paired.groupby("material_id", as_index=False).agg(
        samples=("sample_id", "count"),
        latent_improvement=("improvement_latent", "mean"),
        output_signal_improvement=("improvement_output_signal", "mean"),
        output_minus_latent_improvement=(
            "output_minus_latent_improvement", "mean"
        ),
    )
    ci = material_bootstrap_ci(
        material["output_minus_latent_improvement"].to_numpy(dtype=np.float64),
        bootstrap_samples,
        seed,
    )
    mean_difference = float(paired["output_minus_latent_improvement"].mean())
    if ci[0] > 0.0:
        conclusion = "output_signal_residual_better"
    elif ci[1] < 0.0:
        conclusion = "latent_residual_better"
    else:
        conclusion = "inconclusive"
    summary = {
        "actions": list(actions),
        "samples": int(len(paired)),
        "materials": int(paired["material_id"].nunique()),
        "difference_definition": (
            "output-signal improvement minus latent improvement; positive "
            "values favor output-signal residual diffusion"
        ),
        "latent_oracle_with_fallback_total": float(
            paired["oracle_with_fallback_total_latent"].mean()
        ),
        "output_signal_oracle_with_fallback_total": float(
            paired["oracle_with_fallback_total_output_signal"].mean()
        ),
        "mean_paired_improvement_difference": mean_difference,
        "material_bootstrap_95_percent_ci_for_paired_difference": ci,
        "paired_material_level_conclusion": conclusion,
        "per_material": json.loads(material.to_json(orient="records")),
    }
    return summary, paired


def aggregate_design(
    frame: pd.DataFrame,
    placement: str,
    designs: tuple[str, ...],
    actions: tuple[str, ...],
    bootstrap_samples: int,
    seed: int,
) -> dict:
    selected = frame.loc[
        (frame["placement"] == placement)
        & (frame["design"].isin(designs))
        & (frame["action"].isin(actions))
    ].copy()
    if selected.empty:
        raise ValueError(
            f"No rows for placement={placement}, designs={designs}, actions={actions}."
        )
    index_columns = [
        "sample_id", "material_id", "action", "deterministic_total"
    ]
    oracle = selected.pivot_table(
        index=index_columns,
        columns="config_id",
        values="oracle_candidate_total",
        aggfunc="first",
    )
    random = selected.pivot_table(
        index=index_columns,
        columns="config_id",
        values="random_candidate_total",
        aggfunc="first",
    )
    deterministic = np.asarray(
        [index[3] for index in oracle.index], dtype=np.float64
    )
    mixed_oracle = oracle.min(axis=1).to_numpy(dtype=np.float64)
    oracle_with_fallback = np.minimum(deterministic, mixed_oracle)
    random_means = random.mean(axis=0)
    deterministic_total = float(deterministic.mean())
    mixed_oracle_total = float(mixed_oracle.mean())
    fallback_total = float(oracle_with_fallback.mean())

    condition_summary = oracle.index.to_frame(index=False)
    condition_summary["oracle_with_fallback"] = oracle_with_fallback
    condition_summary["improvement"] = deterministic - oracle_with_fallback
    material = condition_summary.groupby("material_id", as_index=False).agg(
        samples=("sample_id", "count"),
        deterministic_total=("deterministic_total", "mean"),
        oracle_with_fallback_total=("oracle_with_fallback", "mean"),
        mean_improvement=("improvement", "mean"),
    )
    material["improvement_percent"] = (
        100.0 * material["mean_improvement"] / material["deterministic_total"]
    )
    ci = material_bootstrap_ci(
        material["mean_improvement"].to_numpy(dtype=np.float64),
        bootstrap_samples,
        seed,
    )

    per_config = {}
    metadata_columns = [
        "design", "alpha_material", "alpha_low", "alpha_signal"
    ]
    for config_id, config_frame in selected.groupby("config_id", sort=True):
        config_oracle = config_frame["oracle_candidate_total"].to_numpy()
        config_det = config_frame["deterministic_total"].to_numpy()
        config_fallback = np.minimum(config_det, config_oracle)
        metadata = config_frame.iloc[0]
        per_config[str(config_id)] = {
            key: (
                None if pd.isna(metadata[key])
                else float(metadata[key]) if key.startswith("alpha_")
                else str(metadata[key])
            )
            for key in metadata_columns
        }
        per_config[str(config_id)].update({
            "random_candidate_total": float(
                config_frame["random_candidate_total"].mean()
            ),
            "oracle_candidate_total": float(config_oracle.mean()),
            "oracle_with_fallback_total": float(config_fallback.mean()),
            "oracle_with_fallback_acceptance_rate": float(
                np.mean(config_oracle < config_det)
            ),
            "candidate_diversity_l1": float(
                config_frame["candidate_diversity_l1"].mean()
            ),
        })
    return {
        "placement": placement,
        "designs": list(designs),
        "configuration_count": int(len(oracle.columns)),
        "actions": list(actions),
        "samples": int(len(oracle)),
        "materials": int(material["material_id"].nunique()),
        "deterministic_total": deterministic_total,
        "best_fixed_random_config": str(random_means.idxmin()),
        "best_fixed_random_total": float(random_means.min()),
        "mixed_candidate_oracle_total": mixed_oracle_total,
        "mixed_oracle_with_fallback_total": fallback_total,
        "mixed_oracle_improvement_vs_deterministic_percent": (
            100.0 * (deterministic_total - mixed_oracle_total) / deterministic_total
        ),
        "fallback_oracle_improvement_vs_deterministic_percent": (
            100.0 * (deterministic_total - fallback_total) / deterministic_total
        ),
        "fallback_acceptance_rate": float(np.mean(mixed_oracle < deterministic)),
        "material_equal_weight_mean_improvement": float(
            material["mean_improvement"].mean()
        ),
        "material_bootstrap_95_percent_ci_for_mean_improvement": ci,
        "per_material": json.loads(material.to_json(orient="records")),
        "per_config": per_config,
    }


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> None:
    validate_args(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = prepare_output(args.output, args.overwrite)
    latent_stats = load_latent_stats(args.latent_normalization)
    generator = load_generator(args.generator_checkpoint, device)
    codec = load_codec(args.codec_checkpoint, device)
    latent_model, latent_schedule, latent_checkpoint = load_latent_model(
        args.latent_diffusion_checkpoint, device
    )
    latent_residual_stats = load_latent_residual_stats(args.latent_residual_stats)
    signal_model, signal_schedule = load_step6_model(
        args.signal_diffusion_checkpoint, device
    )
    for parameter in signal_model.parameters():
        parameter.requires_grad_(False)
    signal_checkpoint = safe_load(args.signal_diffusion_checkpoint, "cpu")
    signal_residual_stats = load_signal_residual_stats(args.signal_residual_stats)

    dataset = SemanticSignalDataset(
        split="val",
        semantic_root=args.semantic_root,
        manifest=args.manifest,
        signal_root=args.signal_root,
        signal_normalization=args.signal_normalization,
        latent_root=args.latent_root,
        latent_stats=latent_stats,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    latent_configs = latent_configurations(
        args.candidate_scales, args.independent_scales
    )
    rows: list[dict] = []
    timing = {
        "deterministic_seconds": 0.0,
        "latent_sampling_seconds": 0.0,
        "latent_reference_decode_and_loss_seconds": 0.0,
        "signal_sampling_seconds": 0.0,
        "signal_reference_build_and_loss_seconds": 0.0,
    }
    timed_deterministic_conditions = 0
    timed_latent_conditions = 0
    timed_signal_conditions = 0
    signal_timing_warmed = False

    for batch_index, batch in enumerate(loader):
        batch = move_batch(batch, device)
        record_timing = batch_index > 0
        batch_conditions = len(batch["sample_id"])
        synchronize(device)
        started = time.perf_counter()
        prediction = generator(
            batch["semantic"], batch["action_id"],
            batch["control"], batch["control_mask"],
        )
        deterministic_raw = denormalize_prediction(
            prediction, batch["action_id"], latent_stats
        )
        deterministic_signal, deterministic_total_tensor, _ = decode_prediction(
            codec, deterministic_raw, batch
        )
        synchronize(device)
        if record_timing:
            timing["deterministic_seconds"] += time.perf_counter() - started
            timed_deterministic_conditions += batch_conditions
        deterministic_total = (
            deterministic_total_tensor.detach().cpu().numpy().astype(np.float64)
        )

        deterministic_latent = pack_latent(
            prediction["z_material"], prediction["z_low"]
        )
        latent_mask = deterministic_latent.new_ones(
            deterministic_latent.shape[0], 1, LATENT_LENGTH
        )
        synchronize(device)
        started = time.perf_counter()
        latent_residuals = []
        for candidate_index in range(args.num_candidates):
            rng = torch.Generator(device=device)
            rng.manual_seed(args.seed + batch_index * 100000 + candidate_index + 1000)
            normalized = latent_schedule.ddim_sample(
                latent_model,
                shape=tuple(deterministic_latent.shape),
                semantic=batch["semantic"],
                action_id=batch["action_id"],
                control=batch["control"],
                control_mask=batch["control_mask"],
                deterministic_high=deterministic_latent,
                valid_mask=latent_mask,
                device=device,
                steps=args.ddim_steps,
                eta=0.0,
                generator=rng,
            )
            latent_residuals.append(denormalize_latent_residual(
                normalized, batch["action_id"], latent_residual_stats
            ))
        synchronize(device)
        if record_timing:
            timing["latent_sampling_seconds"] += time.perf_counter() - started
            timed_latent_conditions += batch_conditions

        latent_applicable = np.ones(len(batch["sample_id"]), dtype=bool)
        for config_value in latent_configs:
            is_reference = (
                config_value["design"] == "joint_tied"
                and abs(config_value["alpha_material"] - REFERENCE_SCALE) < 1e-8
            )
            if is_reference:
                synchronize(device)
                started = time.perf_counter()
            totals, signals = [], []
            for residual in latent_residuals:
                candidate_latent = deterministic_latent.clone()
                candidate_latent[:, :, 0] += (
                    float(config_value["alpha_material"]) * residual[:, :, 0]
                )
                candidate_latent[:, :, 1:] += (
                    float(config_value["alpha_low"]) * residual[:, :, 1:]
                )
                z_material, z_low = unpack_latent(candidate_latent)
                raw = denormalize_prediction({
                    "z_material": z_material,
                    "z_low": z_low,
                    "z_high": prediction["z_high"],
                }, batch["action_id"], latent_stats)
                signal, total, _ = decode_prediction(codec, raw, batch)
                signals.append(signal.detach().cpu().numpy().astype(np.float32))
                totals.append(total.detach().cpu().numpy().astype(np.float64))
            if is_reference:
                synchronize(device)
                if record_timing:
                    timing["latent_reference_decode_and_loss_seconds"] += (
                        time.perf_counter() - started
                    )
            add_condition_rows(
                rows,
                placement="latent_residual",
                design=config_value["design"],
                config_id=config_value["config_id"],
                alpha_material=float(config_value["alpha_material"]),
                alpha_low=float(config_value["alpha_low"]),
                alpha_signal=None,
                batch=batch,
                deterministic_total=deterministic_total,
                candidate_totals=totals,
                candidate_signals=signals,
                applicable=latent_applicable,
            )

        signal_indices = torch.tensor([
            index for index, action_id in enumerate(batch["action_id"].tolist())
            if ID_TO_ACTION[int(action_id)] in COMMON_ACTIONS
        ], device=device, dtype=torch.long)
        signal_applicable = np.asarray([
            ID_TO_ACTION[int(value)] in COMMON_ACTIONS
            for value in batch["action_id"].tolist()
        ], dtype=bool)
        if signal_indices.numel() == 0:
            continue
        record_signal_timing = signal_timing_warmed
        deterministic_high = deterministic_signal[signal_indices][
            :, VIBRATION_CHANNELS, :
        ]
        selected_action_id = batch["action_id"][signal_indices]
        valid_length = torch.tensor([
            ACTION_VALID_LENGTH[ID_TO_ACTION[int(value)]]
            for value in selected_action_id.tolist()
        ], device=device, dtype=torch.long)
        signal_mask = build_valid_mask_from_length(
            valid_length, device=device, dtype=deterministic_high.dtype
        )
        synchronize(device)
        started = time.perf_counter()
        signal_residuals = []
        for candidate_index in range(args.num_candidates):
            rng = torch.Generator(device=device)
            rng.manual_seed(args.seed + batch_index * 100000 + candidate_index + 50000)
            normalized = signal_schedule.ddim_sample(
                signal_model,
                shape=tuple(deterministic_high.shape),
                semantic=batch["semantic"][signal_indices],
                action_id=selected_action_id,
                control=batch["control"][signal_indices],
                control_mask=batch["control_mask"][signal_indices],
                deterministic_high=deterministic_high,
                valid_mask=signal_mask,
                device=device,
                steps=args.ddim_steps,
                eta=0.0,
                generator=rng,
            )
            signal_residuals.append(denormalize_signal_residual(
                normalized, selected_action_id, signal_residual_stats
            ) * signal_mask)
        synchronize(device)
        if record_signal_timing:
            timing["signal_sampling_seconds"] += time.perf_counter() - started
            timed_signal_conditions += int(signal_indices.numel())

        channel_index = torch.tensor(VIBRATION_CHANNELS, device=device)
        for scale in args.candidate_scales:
            is_reference = abs(scale - REFERENCE_SCALE) < 1e-8
            if is_reference:
                synchronize(device)
                started = time.perf_counter()
            totals, signals = [], []
            for residual in signal_residuals:
                candidate = deterministic_signal.clone()
                selected_signal = candidate[signal_indices].clone()
                selected_signal[:, channel_index, :] = (
                    deterministic_high + float(scale) * residual
                )
                candidate[signal_indices] = selected_signal
                total, _ = loss_from_signal(candidate, batch)
                signals.append(candidate.detach().cpu().numpy().astype(np.float32))
                totals.append(total.detach().cpu().numpy().astype(np.float64))
            if is_reference:
                synchronize(device)
                if record_signal_timing:
                    timing["signal_reference_build_and_loss_seconds"] += (
                        time.perf_counter() - started
                    )
            add_condition_rows(
                rows,
                placement="output_signal_residual",
                design="output_signal",
                config_id=f"signal_a{scale:.2f}",
                alpha_material=None,
                alpha_low=None,
                alpha_signal=float(scale),
                batch=batch,
                deterministic_total=deterministic_total,
                candidate_totals=totals,
                candidate_signals=signals,
                applicable=signal_applicable,
            )
        signal_timing_warmed = True
        if (batch_index + 1) % 10 == 0 or batch_index + 1 == len(loader):
            print(
                f"Processed Validation batch {batch_index + 1}/{len(loader)}",
                flush=True,
            )

    table = pd.DataFrame(rows)
    table_path = output / "diffusion_design_benchmark_conditions.csv"
    table.to_csv(table_path, index=False, encoding="utf-8-sig")

    def aggregate(
        placement: str, designs: tuple[str, ...], actions: tuple[str, ...], offset: int
    ) -> dict:
        return aggregate_design(
            table, placement, designs, actions,
            args.bootstrap_samples, args.seed + offset,
        )

    latent_joint_common = aggregate(
        "latent_residual", ("joint_tied",), COMMON_ACTIONS, 1
    )
    signal_common = aggregate(
        "output_signal_residual", ("output_signal",), COMMON_ACTIONS, 2
    )
    ablation = {
        design: aggregate("latent_residual", (design,), ACTIONS, 10 + index)
        for index, design in enumerate((
            "z_material_only", "z_low_only", "joint_tied", "joint_independent"
        ))
    }
    latent_all = aggregate(
        "latent_residual",
        ("z_material_only", "z_low_only", "joint_tied", "joint_independent"),
        ACTIONS,
        20,
    )
    per_action = {}
    for index, action in enumerate(ACTIONS):
        per_action[action] = {
            "latent_joint_tied": aggregate(
                "latent_residual", ("joint_tied",), (action,), 30 + index
            )
        }
        if action in COMMON_ACTIONS:
            per_action[action]["output_signal"] = aggregate(
                "output_signal_residual", ("output_signal",), (action,), 40 + index
            )

    routed_oracle, routed_conditions = build_action_routed_oracle(
        table, args.bootstrap_samples, args.seed + 60
    )
    routed_path = output / "action_routed_oracle_conditions.csv"
    routed_conditions.to_csv(routed_path, index=False, encoding="utf-8-sig")

    paired_common, paired_common_table = paired_placement_comparison(
        table, COMMON_ACTIONS, args.bootstrap_samples, args.seed + 70
    )
    paired_by_action = {}
    paired_tables = [paired_common_table.assign(comparison_scope="tap+slide")]
    for index, action in enumerate(COMMON_ACTIONS):
        action_summary, action_table = paired_placement_comparison(
            table, (action,), args.bootstrap_samples, args.seed + 80 + index
        )
        paired_by_action[action] = action_summary
        paired_tables.append(action_table.assign(comparison_scope=action))
    paired_path = output / "placement_paired_comparison.csv"
    pd.concat(paired_tables, ignore_index=True).to_csv(
        paired_path, index=False, encoding="utf-8-sig"
    )

    latent_value = latent_joint_common["mixed_oracle_with_fallback_total"]
    signal_value = signal_common["mixed_oracle_with_fallback_total"]
    winner = (
        "latent_z_material_z_low"
        if latent_value < signal_value
        else "output_signal_residual"
    )
    latent_headroom = (
        latent_value < latent_joint_common["deterministic_total"]
        and latent_value < latent_joint_common["best_fixed_random_total"]
    )
    signal_headroom = (
        signal_value < signal_common["deterministic_total"]
        and signal_value < signal_common["best_fixed_random_total"]
    )
    timing_summary = {
        **{key: float(value) for key, value in timing.items()},
        "warmup_batches_excluded": 1,
        "timed_deterministic_conditions": int(timed_deterministic_conditions),
        "timed_latent_conditions": int(timed_latent_conditions),
        "timed_signal_conditions": int(timed_signal_conditions),
        "deterministic_ms_per_condition": (
            1000.0 * timing["deterministic_seconds"]
            / timed_deterministic_conditions
        ),
        "latent_k5_reference_pipeline_ms_per_condition": (
            1000.0 * (
                timing["latent_sampling_seconds"]
                + timing["latent_reference_decode_and_loss_seconds"]
            ) / timed_latent_conditions
        ),
        "output_signal_k5_reference_pipeline_ms_per_condition": (
            1000.0 * (
                timing["signal_sampling_seconds"]
                + timing["signal_reference_build_and_loss_seconds"]
            ) / timed_signal_conditions
        ),
        "timing_scope": (
            "CUDA-synchronized model computation; dataset I/O and host-to-device "
            "copy excluded. K=5 reference uses alpha=0.10."
        ),
    }

    summary = {
        "completed": True,
        "evaluation_name": "Consolidated Diffusion Design Validation Benchmark",
        "evaluation_split": "val",
        "test_used": False,
        "ground_truth_used_for_oracle_reporting_only": True,
        "oracle_deployable": False,
        "critic_used": False,
        "ppo_used": False,
        "joint_diffusion_residuals_sampled_once_and_reused": True,
        "latent_component_ablation_type": (
            "inference masking/scaling of one jointly trained latent model"
        ),
        "separate_ablation_models_trained": False,
        "num_candidates": int(args.num_candidates),
        "ddim_steps": int(args.ddim_steps),
        "candidate_scales": [float(value) for value in args.candidate_scales],
        "independent_scales": [float(value) for value in args.independent_scales],
        "fair_placement_comparison_common_actions": {
            "actions": list(COMMON_ACTIONS),
            "latent_joint_tied": latent_joint_common,
            "output_signal": signal_common,
            "oracle_with_fallback_winner": winner,
            "latent_headroom_confirmed": bool(latent_headroom),
            "output_signal_headroom_confirmed": bool(signal_headroom),
        },
        "paired_placement_difference": {
            "common_actions": paired_common,
            "per_action": paired_by_action,
        },
        "action_routed_mixed_diffusion_oracle": routed_oracle,
        "latent_component_ablation_all_actions": ablation,
        "latent_all_inference_designs_upper_bound": latent_all,
        "per_action": per_action,
        "runtime": timing_summary,
        "winner_is_not_yet_deployable": True,
        "decision_rule": (
            "Use paired same-condition comparisons to freeze the action router: "
            "Press/Tap use joint z_material+z_low latent residual diffusion and "
            "Slide uses output-signal residual diffusion. Press remains a "
            "provisional engineering route because only ten Validation conditions "
            "and no output-signal Press comparison are available. The routed "
            "Oracle is an upper bound and still requires a learned selector."
        ),
        "next_step": (
            "Freeze both diffusion checkpoints and train one route-aware pairwise "
            "improvement Critic with the deterministic output as the outside "
            "option. Only if Critic+fallback has positive grouped-bootstrap "
            "Validation gain should sequential candidate-budget PPO be trained."
        ),
        "checkpoint_epochs": {
            "latent_diffusion": int(latent_checkpoint.get("epoch", -1)),
            "output_signal_diffusion": int(signal_checkpoint.get("epoch", -1)),
        },
        "table": table_path.name,
        "routed_oracle_table": routed_path.name,
        "paired_placement_table": paired_path.name,
    }
    overview_items = {
        "latent_joint_tied_common": latent_joint_common,
        "output_signal_common": signal_common,
        "action_routed_oracle_all_actions": routed_oracle,
        **{f"latent_{key}_all_actions": value for key, value in ablation.items()},
    }
    overview_rows = []
    for name, value in overview_items.items():
        ci = value["material_bootstrap_95_percent_ci_for_mean_improvement"]
        overview_rows.append({
            "comparison": name,
            "actions": "+".join(value["actions"]),
            "configuration_count": value.get("configuration_count", np.nan),
            "samples": value["samples"],
            "materials": value["materials"],
            "deterministic_total": value["deterministic_total"],
            "best_fixed_random_total": value.get(
                "best_fixed_random_total", np.nan
            ),
            "mixed_candidate_oracle_total": value["mixed_candidate_oracle_total"],
            "mixed_oracle_with_fallback_total": value[
                "mixed_oracle_with_fallback_total"
            ],
            "fallback_oracle_improvement_percent": value[
                "fallback_oracle_improvement_vs_deterministic_percent"
            ],
            "fallback_acceptance_rate": value["fallback_acceptance_rate"],
            "material_mean_improvement_ci_low": ci[0],
            "material_mean_improvement_ci_high": ci[1],
        })
    overview_path = output / "diffusion_design_benchmark_overview.csv"
    pd.DataFrame(overview_rows).to_csv(
        overview_path, index=False, encoding="utf-8-sig"
    )
    summary["overview_table"] = overview_path.name
    summary_path = output / "diffusion_design_benchmark_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    console_summary = {
        "completed": True,
        "test_used": False,
        "winner_on_tap_slide": winner,
        "latent_oracle_with_fallback_total": latent_value,
        "output_signal_oracle_with_fallback_total": signal_value,
        "latent_headroom_confirmed": bool(latent_headroom),
        "output_signal_headroom_confirmed": bool(signal_headroom),
        "routed_oracle_with_fallback_total": routed_oracle[
            "mixed_oracle_with_fallback_total"
        ],
        "routed_oracle_improvement_percent": routed_oracle[
            "fallback_oracle_improvement_vs_deterministic_percent"
        ],
        "paired_common_actions_conclusion": paired_common[
            "paired_material_level_conclusion"
        ],
        "summary": summary_path.name,
        "overview": overview_path.name,
        "details": table_path.name,
        "routed_details": routed_path.name,
        "paired_details": paired_path.name,
    }
    print("\n===== Consolidated Diffusion Design Benchmark Complete =====")
    print(json.dumps(console_summary, ensure_ascii=False, indent=2))


def main() -> None:
    evaluate(parse_args())


if __name__ == "__main__":
    main()
