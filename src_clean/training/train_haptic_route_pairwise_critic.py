"""Train the route-aware pairwise improvement critic.

The frozen action router is:
  Press/Tap -> joint z_material + z_low latent residual diffusion
  Slide     -> output-signal residual diffusion

Train ground truth is used only to construct signed improvement labels.
At inference the critic sees the deterministic/candidate signals, semantic and
interaction conditions, route id and residual scale; it never sees a paired
target. Validation ground truth is reporting/checkpoint-selection only. Test is
never loaded.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src_clean.evaluation.compare_diffusion_placements import (
    load_latent_model,
    loss_from_signal,
)
from src_clean.models.codec_base import (
    ACTION_TO_ID,
    ACTION_VALID_CHANNELS,
    ACTION_VALID_LENGTH,
    ID_TO_ACTION,
)
from src_clean.training.train_generator_stage2 import (
    SemanticSignalDataset,
    denormalize_prediction,
    move_batch,
)
from src_clean.training.train_latent_residual_diffusion import (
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
    set_seed,
)
from src_clean.utils.model_io import load_codec, load_generator, load_latent_stats


CACHE_VERSION = "route_pairwise_improvement_v1"
ACTIONS = ("press", "tap", "slide")
VIBRATION_CHANNELS = (3, 4, 5)
TIME_BINS = 256
SPECTRAL_BINS = 64
ROUTE_NAMES = ("latent_z_material_z_low", "output_signal_residual")


def move_route_critic_batch(batch: dict, device: torch.device) -> dict:
    """Move a cached Critic batch without assuming generator-dataset keys."""
    return {
        key: value.to(device, non_blocking=True)
        if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/evaluate the route-aware pairwise improvement critic."
    )
    parser.add_argument("--mode", choices=("train", "evaluate"), required=True)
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
    parser.add_argument("--critic-cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--critic-checkpoint", type=Path)
    parser.add_argument(
        "--candidate-scales", type=float, nargs="+",
        default=[0.02, 0.05, 0.10, 0.15, 0.25, 0.50, 1.00],
    )
    parser.add_argument("--num-diffusion-candidates", type=int, default=5)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--generation-batch-size", type=int, default=4)
    parser.add_argument("--critic-batch-size", type=int, default=8)
    parser.add_argument("--score-batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--regression-loss-weight", type=float, default=1.0)
    parser.add_argument("--classification-loss-weight", type=float, default=0.5)
    parser.add_argument("--ranking-loss-weight", type=float, default=0.5)
    parser.add_argument("--false-accept-loss-weight", type=float, default=0.25)
    parser.add_argument("--ranking-gap", type=float, default=1e-4)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rebuild-critic-cache", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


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
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}:\n  {path}")
    for path, label in (
        (args.semantic_root, "semantic root"),
        (args.signal_root, "signal root"),
        (args.latent_root, "latent root"),
    ):
        if not path.is_dir():
            raise FileNotFoundError(f"Missing {label}:\n  {path}")
    if len(set(args.candidate_scales)) != len(args.candidate_scales):
        raise ValueError("--candidate-scales contains duplicates.")
    if any(not 0.0 < value <= 1.0 for value in args.candidate_scales):
        raise ValueError("Every candidate scale must be within (0, 1].")
    if args.num_diffusion_candidates < 2:
        raise ValueError("At least two diffusion candidates are required.")
    if args.ddim_steps < 2:
        raise ValueError("--ddim-steps must be at least 2.")
    if args.bootstrap_samples < 100:
        raise ValueError("--bootstrap-samples must be at least 100.")


def prepare_output(path: Path, overwrite: bool) -> Path:
    path = path.resolve()
    if path.exists() and overwrite:
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_path(args: argparse.Namespace, split: str) -> Path:
    scales = "_".join(f"{value:.2f}" for value in args.candidate_scales)
    return args.critic_cache_root / (
        f"{split}_{CACHE_VERSION}_s{scales}_k{args.num_diffusion_candidates}.npz"
    )


def _action_feature_masks(action_id: torch.Tensor, length: int, dtype) -> tuple:
    batch_size = int(action_id.shape[0])
    time_mask = torch.zeros(batch_size, 1, length, device=action_id.device, dtype=dtype)
    channel_mask = torch.zeros(batch_size, 6, 1, device=action_id.device, dtype=dtype)
    for action in ACTIONS:
        selected = action_id == ACTION_TO_ID[action]
        if not bool(selected.any()):
            continue
        time_mask[selected, :, :ACTION_VALID_LENGTH[action]] = 1.0
        sample_index = torch.nonzero(selected, as_tuple=False).flatten()
        channel_index = torch.as_tensor(
            ACTION_VALID_CHANNELS[action], device=action_id.device, dtype=torch.long
        )
        channel_mask[
            sample_index[:, None], channel_index[None, :], 0
        ] = 1.0
    return time_mask, channel_mask


def extract_observable_features(
    signal: torch.Tensor, action_id: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-size time/spectrum features using only action-observable regions."""
    time_mask, channel_mask = _action_feature_masks(
        action_id, signal.shape[-1], signal.dtype
    )
    masked = signal.float() * time_mask * channel_mask
    time_feature = F.adaptive_avg_pool1d(masked, TIME_BINS)
    spectrum = torch.log1p(torch.fft.rfft(masked, dim=-1).abs())
    spectral_feature = F.adaptive_avg_pool1d(spectrum, SPECTRAL_BINS)
    return time_feature, spectral_feature


@torch.no_grad()
def build_cache(args: argparse.Namespace, split: str, device: torch.device) -> Path:
    path = cache_path(args, split)
    if path.is_file() and not args.rebuild_critic_cache:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)

    latent_stats = load_latent_stats(args.latent_normalization)
    generator = load_generator(args.generator_checkpoint, device)
    codec = load_codec(args.codec_checkpoint, device)
    latent_model, latent_schedule, _ = load_latent_model(
        args.latent_diffusion_checkpoint, device
    )
    latent_residual_stats = load_latent_residual_stats(args.latent_residual_stats)
    signal_model, signal_schedule = load_step6_model(
        args.signal_diffusion_checkpoint, device
    )
    for parameter in signal_model.parameters():
        parameter.requires_grad_(False)
    signal_residual_stats = load_signal_residual_stats(args.signal_residual_stats)

    dataset = SemanticSignalDataset(
        split=split,
        semantic_root=args.semantic_root,
        manifest=args.manifest,
        signal_root=args.signal_root,
        signal_normalization=args.signal_normalization,
        latent_root=args.latent_root,
        latent_stats=latent_stats,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.generation_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    keys = (
        "det_time", "det_spectrum", "candidate_time", "candidate_spectrum",
        "semantic", "action_id", "control", "control_mask", "material_id",
        "deterministic_total", "candidate_total", "target_gain", "route_id",
    )
    collected: dict[str, list] = {key: [] for key in keys}
    sample_ids: list[str] = []
    split_offset = 0 if split == "train" else 1_000_000
    candidate_scales = np.repeat(
        np.asarray(args.candidate_scales, dtype=np.float32),
        args.num_diffusion_candidates,
    )

    for batch_index, batch in enumerate(loader):
        batch = move_batch(batch, device)
        prediction = generator(
            batch["semantic"], batch["action_id"],
            batch["control"], batch["control_mask"],
        )
        deterministic_raw = denormalize_prediction(
            prediction, batch["action_id"], latent_stats
        )
        deterministic_signal, deterministic_total, _ = decode_prediction(
            codec, deterministic_raw, batch
        )
        det_time, det_spectrum = extract_observable_features(
            deterministic_signal, batch["action_id"]
        )

        deterministic_latent = pack_latent(
            prediction["z_material"], prediction["z_low"]
        )
        latent_mask = deterministic_latent.new_ones(
            deterministic_latent.shape[0], 1, LATENT_LENGTH
        )
        latent_residuals = []
        for candidate_index in range(args.num_diffusion_candidates):
            rng = torch.Generator(device=device)
            rng.manual_seed(
                args.seed + split_offset + batch_index * 100000
                + candidate_index + 1000
            )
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

        slide_indices = torch.nonzero(
            batch["action_id"] == ACTION_TO_ID["slide"], as_tuple=False
        ).flatten()
        signal_residuals: list[torch.Tensor] = []
        if slide_indices.numel() > 0:
            deterministic_high = deterministic_signal[slide_indices][
                :, VIBRATION_CHANNELS, :
            ]
            selected_action_id = batch["action_id"][slide_indices]
            valid_length = torch.full(
                (slide_indices.numel(),), ACTION_VALID_LENGTH["slide"],
                device=device, dtype=torch.long,
            )
            signal_mask = build_valid_mask_from_length(
                valid_length, device=device, dtype=deterministic_high.dtype
            )
            for candidate_index in range(args.num_diffusion_candidates):
                rng = torch.Generator(device=device)
                rng.manual_seed(
                    args.seed + split_offset + batch_index * 100000
                    + candidate_index + 50000
                )
                normalized = signal_schedule.ddim_sample(
                    signal_model,
                    shape=tuple(deterministic_high.shape),
                    semantic=batch["semantic"][slide_indices],
                    action_id=selected_action_id,
                    control=batch["control"][slide_indices],
                    control_mask=batch["control_mask"][slide_indices],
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

        candidate_time, candidate_spectrum, candidate_totals = [], [], []
        channel_index = torch.tensor(VIBRATION_CHANNELS, device=device)
        for scale in args.candidate_scales:
            for candidate_index in range(args.num_diffusion_candidates):
                residual = latent_residuals[candidate_index]
                candidate_latent = deterministic_latent.clone()
                candidate_latent[:, :, 0] += float(scale) * residual[:, :, 0]
                candidate_latent[:, :, 1:] += float(scale) * residual[:, :, 1:]
                z_material, z_low = unpack_latent(candidate_latent)
                latent_raw = denormalize_prediction({
                    "z_material": z_material,
                    "z_low": z_low,
                    "z_high": prediction["z_high"],
                }, batch["action_id"], latent_stats)
                routed_signal, _, _ = decode_prediction(codec, latent_raw, batch)

                if slide_indices.numel() > 0:
                    selected = routed_signal[slide_indices].clone()
                    selected[:, channel_index, :] = (
                        deterministic_signal[slide_indices][:, channel_index, :]
                        + float(scale) * signal_residuals[candidate_index]
                    )
                    routed_signal[slide_indices] = selected

                total, _ = loss_from_signal(routed_signal, batch)
                time_feature, spectrum_feature = extract_observable_features(
                    routed_signal, batch["action_id"]
                )
                candidate_time.append(time_feature)
                candidate_spectrum.append(spectrum_feature)
                candidate_totals.append(total)

        candidate_time_tensor = torch.stack(candidate_time, dim=1)
        candidate_spectrum_tensor = torch.stack(candidate_spectrum, dim=1)
        candidate_total_tensor = torch.stack(candidate_totals, dim=1)
        target_gain = deterministic_total[:, None] - candidate_total_tensor
        route_id = (
            batch["action_id"] == ACTION_TO_ID["slide"]
        ).long()

        tensor_values = {
            "det_time": det_time,
            "det_spectrum": det_spectrum,
            "candidate_time": candidate_time_tensor,
            "candidate_spectrum": candidate_spectrum_tensor,
            "semantic": batch["semantic"],
            "action_id": batch["action_id"],
            "control": batch["control"],
            "control_mask": batch["control_mask"],
            "material_id": batch["material_id"],
            "deterministic_total": deterministic_total,
            "candidate_total": candidate_total_tensor,
            "target_gain": target_gain,
            "route_id": route_id,
        }
        for key, value in tensor_values.items():
            collected[key].append(value.detach().cpu().numpy())
        sample_ids.extend(str(value) for value in batch["sample_id"])

        if (batch_index + 1) % 20 == 0 or batch_index + 1 == len(loader):
            print(
                f"Built {split} route-Critic cache batch "
                f"{batch_index + 1}/{len(loader)}", flush=True
            )

    arrays = {key: np.concatenate(value) for key, value in collected.items()}
    np.savez_compressed(
        path,
        cache_version=np.asarray(CACHE_VERSION),
        sample_id=np.asarray(sample_ids, dtype=str),
        candidate_scales=candidate_scales,
        num_diffusion_candidates=np.asarray(
            args.num_diffusion_candidates, dtype=np.int64
        ),
        ddim_steps=np.asarray(args.ddim_steps, dtype=np.int64),
        det_time=arrays["det_time"].astype(np.float16),
        det_spectrum=arrays["det_spectrum"].astype(np.float16),
        candidate_time=arrays["candidate_time"].astype(np.float16),
        candidate_spectrum=arrays["candidate_spectrum"].astype(np.float16),
        semantic=arrays["semantic"].astype(np.float32),
        action_id=arrays["action_id"].astype(np.int64),
        control=arrays["control"].astype(np.float32),
        control_mask=arrays["control_mask"].astype(np.float32),
        material_id=arrays["material_id"].astype(np.int64),
        deterministic_total=arrays["deterministic_total"].astype(np.float32),
        candidate_total=arrays["candidate_total"].astype(np.float32),
        target_gain=arrays["target_gain"].astype(np.float32),
        route_id=arrays["route_id"].astype(np.int64),
    )
    return path


class RouteCriticCache:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            version = str(data["cache_version"])
            if version != CACHE_VERSION:
                raise ValueError(
                    f"Incompatible cache {path}: {version!r}; "
                    "rebuild with --rebuild-critic-cache."
                )
            for key in (
                "det_time", "det_spectrum", "candidate_time",
                "candidate_spectrum", "semantic", "action_id", "control",
                "control_mask", "material_id", "deterministic_total",
                "candidate_total", "target_gain", "route_id", "sample_id",
                "candidate_scales",
            ):
                setattr(self, key, np.asarray(data[key]))
            self.num_diffusion_candidates = int(data["num_diffusion_candidates"])
            self.ddim_steps = int(data["ddim_steps"])
        count = len(self.sample_id)
        if any(len(getattr(self, key)) != count for key in (
            "det_time", "candidate_time", "semantic", "action_id",
            "control", "control_mask", "material_id", "target_gain", "route_id",
        )):
            raise ValueError("Route-Critic cache arrays are not sample-aligned.")
        if self.candidate_time.shape[1] != len(self.candidate_scales):
            raise ValueError("Candidate scale metadata is not candidate-aligned.")

    def __len__(self) -> int:
        return len(self.sample_id)


class RouteCriticDataset(Dataset):
    def __init__(self, cache: RouteCriticCache, augment: bool):
        self.cache = cache
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, index: int) -> dict:
        det_time = torch.from_numpy(np.array(self.cache.det_time[index], copy=True)).float()
        candidate_time = torch.from_numpy(
            np.array(self.cache.candidate_time[index], copy=True)
        ).float()
        det_spectrum = torch.from_numpy(
            np.array(self.cache.det_spectrum[index], copy=True)
        ).float()
        candidate_spectrum = torch.from_numpy(
            np.array(self.cache.candidate_spectrum[index], copy=True)
        ).float()
        if self.augment:
            amplitude = 0.99 + 0.02 * torch.rand(1)
            noise = 0.001 * torch.randn_like(candidate_time)
            det_time = det_time * amplitude
            candidate_time = candidate_time * amplitude + noise
        return {
            "det_time": det_time,
            "det_spectrum": det_spectrum,
            "candidate_time": candidate_time,
            "candidate_spectrum": candidate_spectrum,
            "semantic": torch.from_numpy(self.cache.semantic[index]).float(),
            "action_id": torch.tensor(self.cache.action_id[index], dtype=torch.long),
            "control": torch.from_numpy(self.cache.control[index]).float(),
            "control_mask": torch.from_numpy(self.cache.control_mask[index]).float(),
            "route_id": torch.tensor(self.cache.route_id[index], dtype=torch.long),
            "scale": torch.from_numpy(self.cache.candidate_scales).float(),
            "target_gain": torch.from_numpy(self.cache.target_gain[index]).float(),
            "material_id": torch.tensor(self.cache.material_id[index], dtype=torch.long),
            "condition_index": torch.tensor(index, dtype=torch.long),
        }


@dataclass
class RoutePairwiseCriticConfig:
    signal_channels: int = 6
    semantic_dim: int = 10
    control_dim: int = 16
    action_count: int = 3
    route_count: int = 2
    token_dim: int = 128
    attention_heads: int = 4
    attention_layers: int = 2
    feedforward_dim: int = 256
    dropout: float = 0.10

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "RoutePairwiseCriticConfig":
        return cls(**dict(value))


class RouteAwarePairwiseImprovementCritic(nn.Module):
    """Scores candidate improvement relative to the deterministic outside option."""

    def __init__(self, config: RoutePairwiseCriticConfig | None = None):
        super().__init__()
        self.config = config or RoutePairwiseCriticConfig()
        pair_channels = self.config.signal_channels * 4
        self.time_encoder = nn.Sequential(
            nn.Conv1d(pair_channels, 64, 9, stride=4, padding=4),
            nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv1d(64, 96, 7, stride=2, padding=3),
            nn.GroupNorm(8, 96), nn.SiLU(),
            nn.Conv1d(96, self.config.token_dim, 5, stride=2, padding=2),
            nn.GroupNorm(8, self.config.token_dim), nn.SiLU(),
        )
        self.spectrum_encoder = nn.Sequential(
            nn.Conv1d(pair_channels, 64, 5, stride=2, padding=2),
            nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv1d(64, self.config.token_dim, 3, stride=2, padding=1),
            nn.GroupNorm(8, self.config.token_dim), nn.SiLU(),
        )
        self.action_embedding = nn.Embedding(self.config.action_count, 16)
        self.route_embedding = nn.Embedding(self.config.route_count, 8)
        condition_dim = self.config.semantic_dim + 16 + 8 + 1 + 2 * self.config.control_dim
        self.condition_encoder = nn.Sequential(
            nn.Linear(condition_dim, self.config.token_dim), nn.SiLU(),
            nn.Linear(self.config.token_dim, self.config.token_dim),
        )
        self.query = nn.Parameter(torch.randn(1, 1, self.config.token_dim) * 0.02)
        self.time_modality = nn.Parameter(
            torch.randn(1, 1, self.config.token_dim) * 0.02
        )
        self.spectrum_modality = nn.Parameter(
            torch.randn(1, 1, self.config.token_dim) * 0.02
        )
        self.time_position = nn.Parameter(
            torch.randn(1, 16, self.config.token_dim) * 0.01
        )
        self.spectrum_position = nn.Parameter(
            torch.randn(1, 16, self.config.token_dim) * 0.01
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.config.token_dim,
            nhead=self.config.attention_heads,
            dim_feedforward=self.config.feedforward_dim,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.attention = nn.TransformerEncoder(
            layer, num_layers=self.config.attention_layers,
            norm=nn.LayerNorm(self.config.token_dim),
        )
        self.fusion_norm = nn.LayerNorm(self.config.token_dim)
        self.gain_head = nn.Sequential(
            nn.Linear(self.config.token_dim, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.improvement_head = nn.Sequential(
            nn.Linear(self.config.token_dim, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    @staticmethod
    def _pair(det: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        delta = candidate - det
        return torch.cat((det, candidate, delta, delta.abs()), dim=1)

    def forward(
        self, det_time, candidate_time, det_spectrum, candidate_spectrum,
        semantic, action_id, control, control_mask, route_id, scale,
    ) -> dict[str, torch.Tensor]:
        time_tokens = self.time_encoder(
            self._pair(det_time, candidate_time)
        ).transpose(1, 2)
        spectrum_tokens = self.spectrum_encoder(
            self._pair(det_spectrum, candidate_spectrum)
        ).transpose(1, 2)
        if time_tokens.shape[1] > self.time_position.shape[1]:
            raise ValueError("Time-token count exceeds configured positions.")
        if spectrum_tokens.shape[1] > self.spectrum_position.shape[1]:
            raise ValueError("Spectrum-token count exceeds configured positions.")
        time_tokens = (
            time_tokens + self.time_modality
            + self.time_position[:, :time_tokens.shape[1]]
        )
        spectrum_tokens = (
            spectrum_tokens + self.spectrum_modality
            + self.spectrum_position[:, :spectrum_tokens.shape[1]]
        )
        condition = self.condition_encoder(torch.cat((
            semantic.float(), self.action_embedding(action_id.long()),
            self.route_embedding(route_id.long()), scale.float().unsqueeze(-1),
            control.float(), control_mask.float(),
        ), dim=-1))
        query = self.query.expand(det_time.shape[0], -1, -1) + condition.unsqueeze(1)
        encoded = self.attention(torch.cat((query, time_tokens, spectrum_tokens), dim=1))
        state = self.fusion_norm(encoded[:, 0] + condition)
        return {
            "gain_normalized": self.gain_head(state).squeeze(-1),
            "improvement_logit": self.improvement_head(state).squeeze(-1),
        }


def fit_gain_scales(cache: RouteCriticCache) -> np.ndarray:
    scales = np.ones(3, dtype=np.float32)
    for action_id in range(3):
        values = np.abs(cache.target_gain[cache.action_id == action_id]).reshape(-1)
        scales[action_id] = max(float(np.quantile(values, 0.75)), 1e-3)
    return scales


def flatten_candidate_batch(batch: dict) -> dict:
    batch_size, candidate_count = batch["candidate_time"].shape[:2]
    def repeat(value):
        return value[:, None].expand(batch_size, candidate_count, *value.shape[1:]).reshape(
            batch_size * candidate_count, *value.shape[1:]
        )
    return {
        "batch_size": batch_size,
        "candidate_count": candidate_count,
        "det_time": repeat(batch["det_time"]),
        "det_spectrum": repeat(batch["det_spectrum"]),
        "candidate_time": batch["candidate_time"].reshape(
            batch_size * candidate_count, *batch["candidate_time"].shape[2:]
        ),
        "candidate_spectrum": batch["candidate_spectrum"].reshape(
            batch_size * candidate_count, *batch["candidate_spectrum"].shape[2:]
        ),
        "semantic": repeat(batch["semantic"]),
        "action_id": repeat(batch["action_id"]),
        "control": repeat(batch["control"]),
        "control_mask": repeat(batch["control_mask"]),
        "route_id": repeat(batch["route_id"]),
        "scale": batch["scale"].reshape(batch_size * candidate_count),
        "target_gain": batch["target_gain"],
    }


def critic_loss(output, flat, gain_scales, args) -> tuple[torch.Tensor, dict]:
    batch_size = flat["batch_size"]
    candidate_count = flat["candidate_count"]
    prediction = output["gain_normalized"].reshape(batch_size, candidate_count)
    logits = output["improvement_logit"].reshape(batch_size, candidate_count)
    action_id = flat["action_id"].reshape(batch_size, candidate_count)[:, 0]
    action_scale = gain_scales[action_id].unsqueeze(1)
    target = flat["target_gain"]
    target_normalized = (target / action_scale).clamp(-8.0, 8.0)
    regression = F.smooth_l1_loss(prediction, target_normalized)
    classification = F.binary_cross_entropy_with_logits(
        logits, (target > 0.0).float()
    )

    target_difference = target_normalized[:, :, None] - target_normalized[:, None, :]
    prediction_difference = prediction[:, :, None] - prediction[:, None, :]
    pair_mask = target_difference.abs() > float(args.ranking_gap)
    if bool(pair_mask.any()):
        ranking = F.softplus(
            -torch.sign(target_difference[pair_mask])
            * prediction_difference[pair_mask]
        ).mean()
    else:
        ranking = prediction.sum() * 0.0
    negative = target <= 0.0
    false_accept = (
        F.relu(prediction[negative]).mean()
        if bool(negative.any()) else prediction.sum() * 0.0
    )
    total = (
        float(args.regression_loss_weight) * regression
        + float(args.classification_loss_weight) * classification
        + float(args.ranking_loss_weight) * ranking
        + float(args.false_accept_loss_weight) * false_accept
    )
    return total, {
        "regression": regression,
        "classification": classification,
        "ranking": ranking,
        "false_accept": false_accept,
    }


def run_epoch(model, loader, device, gain_scales, args, optimizer=None) -> dict:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, list] = {
        "total": [], "regression": [], "classification": [],
        "ranking": [], "false_accept": [],
    }
    for batch in loader:
        batch = move_route_critic_batch(batch, device)
        flat = flatten_candidate_batch(batch)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            output = model(**{
                key: flat[key] for key in (
                    "det_time", "candidate_time", "det_spectrum",
                    "candidate_spectrum", "semantic", "action_id", "control",
                    "control_mask", "route_id", "scale",
                )
            })
            total, parts = critic_loss(output, flat, gain_scales, args)
            if training:
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        totals["total"].append(float(total.detach().cpu()))
        for key, value in parts.items():
            totals[key].append(float(value.detach().cpu()))
    return {key: float(np.mean(value)) for key, value in totals.items()}


@torch.no_grad()
def predict_cache(model, cache, device, gain_scales, args) -> np.ndarray:
    loader = DataLoader(
        RouteCriticDataset(cache, augment=False),
        batch_size=args.critic_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    predictions = []
    model.eval()
    for batch in loader:
        batch = move_route_critic_batch(batch, device)
        flat = flatten_candidate_batch(batch)
        output = model(**{
            key: flat[key] for key in (
                "det_time", "candidate_time", "det_spectrum",
                "candidate_spectrum", "semantic", "action_id", "control",
                "control_mask", "route_id", "scale",
            )
        })
        normalized = output["gain_normalized"].reshape(
            flat["batch_size"], flat["candidate_count"]
        )
        action_id = flat["action_id"].reshape(
            flat["batch_size"], flat["candidate_count"]
        )[:, 0]
        actual = normalized * gain_scales[action_id].unsqueeze(1)
        predictions.append(actual.cpu().numpy())
    return np.concatenate(predictions, axis=0)


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def prediction_metrics(prediction: np.ndarray, target: np.ndarray) -> dict:
    pred_flat, target_flat = prediction.reshape(-1), target.reshape(-1)
    pred_rank, target_rank = _rankdata(pred_flat), _rankdata(target_flat)
    spearman = float(np.corrcoef(pred_rank, target_rank)[0, 1])
    pred_diff = prediction[:, :, None] - prediction[:, None, :]
    target_diff = target[:, :, None] - target[:, None, :]
    pair_mask = np.abs(target_diff) > 1e-6
    pairwise = float(np.mean(
        np.sign(pred_diff[pair_mask]) == np.sign(target_diff[pair_mask])
    ))
    return {
        "gain_mae": float(np.mean(np.abs(pred_flat - target_flat))),
        "gain_spearman": spearman,
        "pairwise_ranking_accuracy": pairwise,
        "positive_classification_accuracy": float(np.mean(
            (pred_flat > 0.0) == (target_flat > 0.0)
        )),
    }


def grouped_bootstrap_ci(
    gains: np.ndarray, material_ids: np.ndarray, samples: int, seed: int
) -> tuple[float, float]:
    materials = np.unique(material_ids)
    means = np.asarray([
        gains[material_ids == material].mean() for material in materials
    ], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot = means[rng.integers(0, len(means), size=(samples, len(means)))].mean(axis=1)
    low, high = np.quantile(boot, (0.025, 0.975))
    return float(low), float(high)


def select_with_margin(
    prediction: np.ndarray, target_gain: np.ndarray, margin: float
) -> tuple[np.ndarray, np.ndarray]:
    candidate = prediction.argmax(axis=1)
    best_score = prediction[np.arange(len(prediction)), candidate]
    accepted = best_score > float(margin)
    selected_gain = np.where(
        accepted, target_gain[np.arange(len(target_gain)), candidate], 0.0
    )
    return candidate, selected_gain


def calibrate_train_margin(
    prediction: np.ndarray, cache: RouteCriticCache, args
) -> dict:
    return calibrate_margin_arrays(
        prediction=prediction,
        target_gain=cache.target_gain,
        material_id=cache.material_id,
        args=args,
        seed=args.seed + 100,
    )


def calibrate_margin_arrays(
    prediction: np.ndarray,
    target_gain: np.ndarray,
    material_id: np.ndarray,
    args,
    seed: int,
) -> dict:
    best_score = prediction.max(axis=1)
    grid = np.unique(np.concatenate((
        [0.0], np.quantile(best_score, np.linspace(0.0, 1.0, 101))
    )))
    candidates = []
    for margin in grid:
        _, gain = select_with_margin(prediction, target_gain, float(margin))
        accepted = prediction.max(axis=1) > float(margin)
        ci = grouped_bootstrap_ci(
            gain, material_id, args.bootstrap_samples, seed
        )
        candidates.append({
            "margin": float(margin),
            "mean_gain": float(gain.mean()),
            "ci": ci,
            "acceptance_rate": float(accepted.mean()),
        })
    feasible = [value for value in candidates if value["ci"][0] > 0.0]
    chosen = max(feasible or candidates, key=lambda value: value["mean_gain"])
    return chosen


def calibrate_train_action_margins(
    prediction: np.ndarray, cache: RouteCriticCache, args
) -> dict:
    calibrations = {}
    for action in ACTIONS:
        action_id = ACTION_TO_ID[action]
        selected = cache.action_id == action_id
        calibrations[action] = calibrate_margin_arrays(
            prediction=prediction[selected],
            target_gain=cache.target_gain[selected],
            material_id=cache.material_id[selected],
            args=args,
            seed=args.seed + 110 + action_id,
        )
    return calibrations


def select_with_action_margins(
    prediction: np.ndarray,
    target_gain: np.ndarray,
    action_id: np.ndarray,
    calibrations: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    candidate = prediction.argmax(axis=1)
    best_score = prediction[np.arange(len(prediction)), candidate]
    margins = np.asarray([
        calibrations[ID_TO_ACTION[int(value)]]["margin"] for value in action_id
    ], dtype=np.float32)
    accepted = best_score > margins
    selected_gain = np.where(
        accepted, target_gain[np.arange(len(target_gain)), candidate], 0.0
    )
    return candidate, selected_gain, accepted, margins


def evaluate_model(
    model, train_cache, val_cache, device, gain_scales, output, args
) -> dict:
    train_prediction = predict_cache(model, train_cache, device, gain_scales, args)
    val_prediction = predict_cache(model, val_cache, device, gain_scales, args)
    global_calibration = calibrate_train_margin(
        train_prediction, train_cache, args
    )
    global_index, global_gain = select_with_margin(
        val_prediction, val_cache.target_gain, global_calibration["margin"]
    )
    global_score = val_prediction[np.arange(len(val_prediction)), global_index]
    global_accepted = global_score > global_calibration["margin"]
    global_ci = grouped_bootstrap_ci(
        global_gain, val_cache.material_id,
        args.bootstrap_samples, args.seed + 190,
    )

    action_calibrations = calibrate_train_action_margins(
        train_prediction, train_cache, args
    )
    selected_index, selected_gain, accepted, applied_margin = (
        select_with_action_margins(
            val_prediction, val_cache.target_gain, val_cache.action_id,
            action_calibrations,
        )
    )
    selected_score = val_prediction[np.arange(len(val_prediction)), selected_index]
    ci = grouped_bootstrap_ci(
        selected_gain, val_cache.material_id,
        args.bootstrap_samples, args.seed + 200,
    )
    metrics = prediction_metrics(val_prediction, val_cache.target_gain)
    oracle_gain = np.maximum(val_cache.target_gain.max(axis=1), 0.0)
    oracle_ci = grouped_bootstrap_ci(
        oracle_gain, val_cache.material_id,
        args.bootstrap_samples, args.seed + 300,
    )
    per_action = {}
    for action in ACTIONS:
        selected = val_cache.action_id == ACTION_TO_ID[action]
        action_ci = grouped_bootstrap_ci(
            selected_gain[selected], val_cache.material_id[selected],
            args.bootstrap_samples, args.seed + 400 + ACTION_TO_ID[action],
        )
        per_action[action] = {
            "samples": int(selected.sum()),
            "mean_selected_gain": float(selected_gain[selected].mean()),
            "grouped_bootstrap_95_percent_ci": list(action_ci),
            "acceptance_rate": float(accepted[selected].mean()),
        }

    rows = []
    for index, sample_id in enumerate(val_cache.sample_id):
        candidate_index = int(selected_index[index])
        rows.append({
            "sample_id": str(sample_id),
            "material_id": int(val_cache.material_id[index]),
            "action": ID_TO_ACTION[int(val_cache.action_id[index])],
            "route": ROUTE_NAMES[int(val_cache.route_id[index])],
            "selected_candidate_index": candidate_index,
            "selected_scale": float(val_cache.candidate_scales[candidate_index]),
            "predicted_gain": float(selected_score[index]),
            "applied_action_margin": float(applied_margin[index]),
            "accepted": bool(accepted[index]),
            "true_gain_reporting_only": float(selected_gain[index]),
            "deterministic_total": float(val_cache.deterministic_total[index]),
            "selected_total_reporting_only": float(
                val_cache.deterministic_total[index] - selected_gain[index]
            ),
        })
    table_path = output / "route_pairwise_critic_validation.csv"
    pd.DataFrame(rows).to_csv(table_path, index=False, encoding="utf-8-sig")

    ready = bool(
        ci[0] > 0.0
        and metrics["pairwise_ranking_accuracy"] >= 0.60
        and metrics["gain_spearman"] >= 0.30
        and 0.02 <= float(accepted.mean()) <= 0.95
    )
    summary = {
        "completed": True,
        "test_used": False,
        "evaluation_split": "val",
        "model": "Route-Aware Pairwise Improvement Critic",
        "action_router": {
            "press": "latent_z_material_z_low",
            "tap": "latent_z_material_z_low",
            "slide": "output_signal_residual",
        },
        "ground_truth_used_for_deployable_scoring": False,
        "train_ground_truth_used_for_supervised_improvement_labels": True,
        "validation_ground_truth_used_for_checkpoint_selection_and_reporting": True,
        "validation_ground_truth_used_for_margin_calibration": False,
        "deployment_selection_mode": "train_calibrated_per_action_margin_with_deterministic_fallback",
        "train_action_margin_calibration": action_calibrations,
        "global_margin_comparator": {
            "margin": float(global_calibration["margin"]),
            "validation_mean_selected_gain": float(global_gain.mean()),
            "validation_grouped_bootstrap_95_percent_ci": list(global_ci),
            "validation_acceptance_rate": float(global_accepted.mean()),
        },
        **metrics,
        "validation_mean_selected_gain": float(selected_gain.mean()),
        "validation_grouped_bootstrap_95_percent_ci": list(ci),
        "validation_acceptance_rate": float(accepted.mean()),
        "validation_deterministic_fallback_rate": float((~accepted).mean()),
        "validation_selected_total": float(
            np.mean(val_cache.deterministic_total - selected_gain)
        ),
        "validation_deterministic_total": float(
            np.mean(val_cache.deterministic_total)
        ),
        "oracle_mean_gain": float(oracle_gain.mean()),
        "oracle_grouped_bootstrap_95_percent_ci": list(oracle_ci),
        "oracle_gain_recovered_percent": float(
            100.0 * selected_gain.mean() / max(oracle_gain.mean(), 1e-12)
        ),
        "per_action": per_action,
        "route_pairwise_critic_ready_for_budget_ppo": ready,
        "decision_rule": (
            "Use one acceptance margin per action, calibrated only from Train, "
            "because the latent and signal routes have different score scales. "
            "Proceed to candidate-budget PPO only when this predeclared policy "
            "has a positive grouped-material bootstrap lower bound on unseen-"
            "material Validation, pairwise accuracy >= 0.60, Spearman >= 0.30, "
            "and a non-degenerate acceptance rate. Test remains untouched."
        ),
        "table": table_path.name,
    }
    (output / "route_pairwise_critic_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def make_loaders(train_cache, val_cache, args):
    counts = np.bincount(train_cache.action_id, minlength=3).astype(np.float64)
    weights = np.asarray([
        len(train_cache) / (3.0 * counts[value])
        for value in train_cache.action_id
    ], dtype=np.float64)
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(train_cache), replacement=True,
    )
    train_loader = DataLoader(
        RouteCriticDataset(train_cache, augment=True),
        batch_size=args.critic_batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        RouteCriticDataset(val_cache, augment=False),
        batch_size=args.critic_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def train(args: argparse.Namespace) -> None:
    validate_args(args)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = prepare_output(args.output, args.overwrite)
    train_path = build_cache(args, "train", device)
    val_path = build_cache(args, "val", device)
    train_cache, val_cache = RouteCriticCache(train_path), RouteCriticCache(val_path)
    gain_scales_np = fit_gain_scales(train_cache)
    gain_scales = torch.as_tensor(gain_scales_np, device=device, dtype=torch.float32)
    train_loader, val_loader = make_loaders(train_cache, val_cache, args)

    config = RoutePairwiseCriticConfig()
    model = RouteAwarePairwiseImprovementCritic(config).to(device)
    optimizer = AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    best_score, best_epoch, stale = math.inf, -1, 0
    history = []
    checkpoint_path = output / "best_haptic_route_pairwise_critic.pt"
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, device, gain_scales, args, optimizer
        )
        val_metrics = run_epoch(
            model, val_loader, device, gain_scales, args, optimizer=None
        )
        val_prediction = predict_cache(model, val_cache, device, gain_scales, args)
        diagnostic = prediction_metrics(val_prediction, val_cache.target_gain)
        selection_score = (
            val_metrics["regression"]
            + max(0.0, 0.60 - diagnostic["pairwise_ranking_accuracy"])
            + max(0.0, 0.30 - diagnostic["gain_spearman"])
        )
        record = {
            "epoch": epoch, "validation_selection_score": selection_score,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
            **{f"val_{key}": value for key, value in diagnostic.items()},
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if selection_score < best_score - 1e-8:
            best_score, best_epoch, stale = selection_score, epoch, 0
            torch.save({
                "model": "Route-Aware Pairwise Improvement Critic",
                "cache_version": CACHE_VERSION,
                "epoch": epoch,
                "model_config": config.to_dict(),
                "model_state_dict": model.state_dict(),
                "gain_scales": gain_scales_np,
                "candidate_scales": list(args.candidate_scales),
                "num_diffusion_candidates": args.num_diffusion_candidates,
                "ddim_steps": args.ddim_steps,
                "action_router": {
                    "press": "latent_z_material_z_low",
                    "tap": "latent_z_material_z_low",
                    "slide": "output_signal_residual",
                },
            }, checkpoint_path)
        else:
            stale += 1
            if stale >= args.patience:
                print("Early stopping.", flush=True)
                break

    pd.DataFrame(history).to_csv(
        output / "route_pairwise_critic_training_history.csv",
        index=False, encoding="utf-8-sig",
    )
    checkpoint = safe_load(checkpoint_path, device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    summary = evaluate_model(
        model, train_cache, val_cache, device, gain_scales, output, args
    )
    summary["best_epoch"] = int(best_epoch)
    summary["best_validation_selection_score"] = float(best_score)
    summary["checkpoint"] = checkpoint_path.name
    (output / "route_pairwise_critic_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def evaluate(args: argparse.Namespace) -> None:
    validate_args(args)
    if args.critic_checkpoint is None:
        raise ValueError("--critic-checkpoint is required in evaluate mode.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = prepare_output(args.output, args.overwrite)
    train_cache = RouteCriticCache(cache_path(args, "train"))
    val_cache = RouteCriticCache(cache_path(args, "val"))
    checkpoint = safe_load(args.critic_checkpoint, device)
    config = RoutePairwiseCriticConfig.from_dict(checkpoint["model_config"])
    model = RouteAwarePairwiseImprovementCritic(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    gain_scales = torch.as_tensor(
        checkpoint["gain_scales"], device=device, dtype=torch.float32
    )
    evaluate_model(
        model, train_cache, val_cache, device, gain_scales, output, args
    )


def main() -> None:
    args = parse_args()
    if args.mode == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
