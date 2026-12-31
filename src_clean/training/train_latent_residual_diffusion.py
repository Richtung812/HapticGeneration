"""Train/evaluate residual diffusion in the effective Shared-High latent space.

The frozen semantic generator predicts normalized z_material and z_low.  This
module learns the residual from that deterministic prediction to the encoded
Train latent target.  z_material is represented as one token and concatenated
with the 40 z_low tokens, producing a [128, 41] latent sequence.

z_high is deliberately excluded: the final Shared-High codec replaces every
external z_high with an action-specific prototype.  The frozen generator,
codec and Train-only normalizers are not updated.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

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
    parse_vector,
)
from src_clean.utils.model_io import (
    load_codec,
    load_generator,
    load_latent_stats,
    safe_load,
)


CACHE_VERSION = "effective_latent_residual_v1"
LATENT_CHANNELS = 128
MATERIAL_TOKENS = 1
LOW_TOKENS = 40
LATENT_LENGTH = MATERIAL_TOKENS + LOW_TOKENS
ACTIONS = ("press", "tap", "slide")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Effective z_material+z_low latent residual diffusion."
    )
    parser.add_argument("--mode", choices=["train", "evaluate"], required=True)
    parser.add_argument("--semantic-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--signal-root", type=Path, required=True)
    parser.add_argument("--signal-normalization", type=Path, required=True)
    parser.add_argument("--latent-root", type=Path, required=True)
    parser.add_argument("--latent-normalization", type=Path, required=True)
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
    parser.add_argument("--codec-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--residual-stats", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--evaluation-batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--num-candidates", type=int, default=5)
    parser.add_argument(
        "--candidate-scales",
        type=float,
        nargs="+",
        default=[0.10, 0.25, 0.50, 1.00],
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}:\n  {path}")


def validate_args(args: argparse.Namespace) -> None:
    for path, label in (
        (args.manifest, "training manifest"),
        (args.signal_normalization, "signal normalization"),
        (args.latent_normalization, "latent normalization"),
        (args.generator_checkpoint, "generator checkpoint"),
        (args.codec_checkpoint, "codec checkpoint"),
    ):
        require_file(path, label)
    if not args.semantic_root.is_dir():
        raise FileNotFoundError(f"Missing semantic root:\n  {args.semantic_root}")
    if not args.signal_root.is_dir():
        raise FileNotFoundError(f"Missing signal root:\n  {args.signal_root}")
    if not args.latent_root.is_dir():
        raise FileNotFoundError(f"Missing latent root:\n  {args.latent_root}")
    if args.mode == "evaluate":
        if args.checkpoint is None or args.residual_stats is None:
            raise ValueError(
                "Evaluate requires --checkpoint and --residual-stats."
            )
        require_file(args.checkpoint, "latent-diffusion checkpoint")
        require_file(args.residual_stats, "Train-only residual statistics")
    if args.num_candidates < 2:
        raise ValueError("--num-candidates must be at least 2.")
    if any(not 0.0 < scale <= 1.0 for scale in args.candidate_scales):
        raise ValueError("Every candidate scale must be within (0, 1.0].")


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


class EffectiveLatentDataset(Dataset):
    """Latents and structured conditions only; no waveform I/O during training."""

    def __init__(
        self,
        split: str,
        semantic_root: Path,
        latent_root: Path,
        latent_stats: dict[str, np.ndarray],
    ) -> None:
        semantic = pd.read_csv(
            semantic_root / f"{split}_haptic_semantic_manifest_v1.csv"
        )
        with np.load(
            latent_root / f"{split}_latent_factors_v1.npz",
            allow_pickle=False,
        ) as latent_file:
            required = (
                "sample_id",
                "action_id",
                "control",
                "control_mask",
                "z_material",
                "z_low",
            )
            missing = [key for key in required if key not in latent_file.files]
            if missing:
                raise KeyError(f"{split}: latent file missing keys {missing}.")
            latent = {key: np.asarray(latent_file[key]) for key in required}
        semantic_ids = semantic["sample_id"].astype(str).to_numpy()
        latent_ids = latent["sample_id"].astype(str)
        if not np.array_equal(semantic_ids, latent_ids):
            raise ValueError(f"{split}: semantic/latent sample_id mismatch.")
        self.sample_id = latent_ids
        self.action_id = latent["action_id"].astype(np.int64)
        self.semantic = np.stack(
            [
                parse_vector(value)
                for value in semantic["observable_semantic_vector_10d_json"]
            ],
            axis=0,
        ).astype(np.float32)
        self.control = latent["control"].astype(np.float32)
        self.control_mask = latent["control_mask"].astype(np.float32)
        self.z_material = self._normalize(
            latent["z_material"].astype(np.float32),
            "z_material",
            latent_stats,
        )
        self.z_low = self._normalize(
            latent["z_low"].astype(np.float32),
            "z_low",
            latent_stats,
        )
        if self.z_material.shape[1:] != (LATENT_CHANNELS,):
            raise ValueError(
                f"Expected z_material [N,{LATENT_CHANNELS}], got "
                f"{self.z_material.shape}."
            )
        if self.z_low.shape[1:] != (LATENT_CHANNELS, LOW_TOKENS):
            raise ValueError(
                f"Expected z_low [N,{LATENT_CHANNELS},{LOW_TOKENS}], got "
                f"{self.z_low.shape}."
            )
        counts = np.bincount(self.action_id, minlength=3).astype(np.float64)
        if np.any(counts <= 0):
            raise ValueError(f"{split}: every action must be represented.")
        self.sample_weight = np.asarray(
            [len(self.action_id) / (3.0 * counts[value]) for value in self.action_id],
            dtype=np.float32,
        )
        self.action_counts = {
            ID_TO_ACTION[index]: int(counts[index]) for index in range(3)
        }

    def _normalize(
        self,
        raw: np.ndarray,
        name: str,
        latent_stats: dict[str, np.ndarray],
    ) -> np.ndarray:
        output = np.empty_like(raw, dtype=np.float32)
        for action_value in range(3):
            selected = self.action_id == action_value
            output[selected] = (
                raw[selected] - latent_stats[f"{name}_mean"][action_value]
            ) / latent_stats[f"{name}_std"][action_value]
        return output

    def __len__(self) -> int:
        return len(self.sample_id)

    def __getitem__(self, index: int) -> dict:
        return {
            "sample_id": str(self.sample_id[index]),
            "action_id": torch.tensor(self.action_id[index], dtype=torch.long),
            "semantic": torch.from_numpy(self.semantic[index]),
            "control": torch.from_numpy(self.control[index]),
            "control_mask": torch.from_numpy(self.control_mask[index]),
            "z_material": torch.from_numpy(self.z_material[index]),
            "z_low": torch.from_numpy(self.z_low[index]),
            "sample_weight": torch.tensor(
                self.sample_weight[index], dtype=torch.float32
            ),
        }


def move_latent_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def pack_latent(z_material: torch.Tensor, z_low: torch.Tensor) -> torch.Tensor:
    if z_material.ndim != 2 or z_low.ndim != 3:
        raise ValueError("Latent pack expects z_material [B,C], z_low [B,C,T].")
    return torch.cat([z_material.unsqueeze(-1), z_low], dim=-1)


def unpack_latent(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if value.shape[1:] != (LATENT_CHANNELS, LATENT_LENGTH):
        raise ValueError(f"Unexpected packed latent shape: {tuple(value.shape)}")
    return value[:, :, 0], value[:, :, 1:]


@torch.no_grad()
def deterministic_and_target(
    generator,
    batch: dict,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    prediction = generator(
        batch["semantic"],
        batch["action_id"],
        batch["control"],
        batch["control_mask"],
    )
    deterministic = pack_latent(prediction["z_material"], prediction["z_low"])
    target = pack_latent(batch["z_material"], batch["z_low"])
    return prediction, deterministic, target


@torch.no_grad()
def compute_train_residual_stats(
    dataset: EffectiveLatentDataset,
    generator,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> dict[str, np.ndarray]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    residuals = []
    action_ids = []
    for batch in loader:
        batch = move_latent_batch(batch, device)
        _prediction, deterministic, target = deterministic_and_target(
            generator, batch
        )
        residuals.append((target - deterministic).cpu().numpy().astype(np.float32))
        action_ids.append(batch["action_id"].cpu().numpy().astype(np.int64))
    residual = np.concatenate(residuals, axis=0)
    action_id = np.concatenate(action_ids, axis=0)
    mean = np.zeros((3, LATENT_CHANNELS, LATENT_LENGTH), dtype=np.float32)
    std = np.ones_like(mean)
    for action_value in range(3):
        selected = residual[action_id == action_value].astype(np.float64)
        mean[action_value] = selected.mean(axis=0).astype(np.float32)
        std[action_value] = np.maximum(
            selected.std(axis=0), 1e-4
        ).astype(np.float32)
    return {"mean": mean, "std": std}


def normalize_residual(
    residual: torch.Tensor,
    action_id: torch.Tensor,
    stats: dict[str, np.ndarray],
) -> torch.Tensor:
    mean = torch.as_tensor(
        stats["mean"], device=residual.device, dtype=residual.dtype
    )[action_id]
    std = torch.as_tensor(
        stats["std"], device=residual.device, dtype=residual.dtype
    )[action_id]
    return (residual - mean) / std


def denormalize_residual(
    residual: torch.Tensor,
    action_id: torch.Tensor,
    stats: dict[str, np.ndarray],
) -> torch.Tensor:
    mean = torch.as_tensor(
        stats["mean"], device=residual.device, dtype=residual.dtype
    )[action_id]
    std = torch.as_tensor(
        stats["std"], device=residual.device, dtype=residual.dtype
    )[action_id]
    return residual * std + mean


def latent_config() -> SignalResidualDiffusionConfig:
    return SignalResidualDiffusionConfig(
        signal_channels=LATENT_CHANNELS,
        signal_length=LATENT_LENGTH,
        padded_length=64,
        semantic_dim=10,
        action_count=3,
        action_embedding_dim=16,
        control_dim=16,
        condition_dim=192,
        time_embedding_dim=128,
        widths=(48, 64, 96, 128, 160, 192),
        timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
    )


def diffusion_batch_loss(
    model,
    schedule,
    generator,
    batch: dict,
    residual_stats: dict[str, np.ndarray],
) -> torch.Tensor:
    with torch.no_grad():
        _prediction, deterministic, target = deterministic_and_target(
            generator, batch
        )
        residual = normalize_residual(
            target - deterministic,
            batch["action_id"],
            residual_stats,
        )
    timestep = torch.randint(
        0,
        schedule.timesteps,
        (residual.shape[0],),
        device=residual.device,
    )
    valid_mask = residual.new_ones(residual.shape[0], 1, LATENT_LENGTH)
    noise = torch.randn_like(residual) * valid_mask
    noisy = schedule.q_sample(residual, timestep, noise, valid_mask)
    prediction = model(
        noisy,
        timestep,
        batch["semantic"],
        batch["action_id"],
        batch["control"],
        batch["control_mask"],
        deterministic,
        valid_mask,
    )
    per_sample = F.mse_loss(prediction, noise, reduction="none").mean(dim=(1, 2))
    weight = batch["sample_weight"]
    return torch.sum(per_sample * weight) / weight.sum().clamp_min(1e-8)


@torch.no_grad()
def validation_noise_mse(
    model,
    schedule,
    generator,
    loader: DataLoader,
    device: torch.device,
    residual_stats: dict[str, np.ndarray],
    seed: int,
) -> float:
    model.eval()
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    values = []
    for batch in loader:
        batch = move_latent_batch(batch, device)
        _prediction, deterministic, target = deterministic_and_target(
            generator, batch
        )
        residual = normalize_residual(
            target - deterministic,
            batch["action_id"],
            residual_stats,
        )
        timestep = torch.randint(
            0,
            schedule.timesteps,
            (residual.shape[0],),
            device=device,
            generator=rng,
        )
        valid_mask = residual.new_ones(residual.shape[0], 1, LATENT_LENGTH)
        noise = torch.randn(
            residual.shape,
            device=device,
            generator=rng,
            dtype=residual.dtype,
        )
        noisy = schedule.q_sample(residual, timestep, noise, valid_mask)
        prediction = model(
            noisy,
            timestep,
            batch["semantic"],
            batch["action_id"],
            batch["control"],
            batch["control_mask"],
            deterministic,
            valid_mask,
        )
        values.append(
            F.mse_loss(prediction, noise, reduction="none")
            .mean(dim=(1, 2))
            .cpu()
            .numpy()
        )
    return float(np.concatenate(values).mean())


def train(args: argparse.Namespace) -> None:
    output = prepare_output(args.output, args.overwrite)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    latent_stats = load_latent_stats(args.latent_normalization)
    generator = load_generator(args.generator_checkpoint, device)
    train_dataset = EffectiveLatentDataset(
        "train", args.semantic_root, args.latent_root, latent_stats
    )
    val_dataset = EffectiveLatentDataset(
        "val", args.semantic_root, args.latent_root, latent_stats
    )
    residual_stats = compute_train_residual_stats(
        train_dataset,
        generator,
        device,
        args.batch_size,
        args.num_workers,
    )
    residual_stats_path = output / "latent_residual_normalization_train_only.npz"
    np.savez_compressed(
        residual_stats_path,
        mean=residual_stats["mean"],
        std=residual_stats["std"],
        cache_version=np.asarray(CACHE_VERSION),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    config = latent_config()
    model = SignalResidualDiffusionUNet(config).to(device)
    schedule = SignalResidualDiffusionSchedule(config).to(device)

    preflight = move_latent_batch(next(iter(val_loader)), device)
    with torch.no_grad():
        _pred, deterministic, target = deterministic_and_target(generator, preflight)
        residual = normalize_residual(
            target - deterministic,
            preflight["action_id"],
            residual_stats,
        )
        timestep = torch.zeros(
            residual.shape[0], device=device, dtype=torch.long
        )
        valid_mask = residual.new_ones(residual.shape[0], 1, LATENT_LENGTH)
        preflight_output = model(
            residual,
            timestep,
            preflight["semantic"],
            preflight["action_id"],
            preflight["control"],
            preflight["control_mask"],
            deterministic,
            valid_mask,
        )
    if preflight_output.shape != residual.shape:
        raise RuntimeError("Latent diffusion preflight shape mismatch.")

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    checkpoint_path = output / "best_effective_latent_residual_diffusion.pt"
    history = []
    best_value = math.inf
    best_epoch = -1
    stale = 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_values = []
        for batch in train_loader:
            batch = move_latent_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = diffusion_batch_loss(
                model,
                schedule,
                generator,
                batch,
                residual_stats,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_values.append(float(loss.detach().cpu()))
        scheduler.step()
        val_value = validation_noise_mse(
            model,
            schedule,
            generator,
            val_loader,
            device,
            residual_stats,
            args.seed + 9000,
        )
        row = {
            "epoch": epoch,
            "train_noise_mse": float(np.mean(train_values)),
            "val_noise_mse": val_value,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if val_value < best_value - 1e-6:
            best_value = val_value
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": config.to_dict(),
                    "epoch": epoch,
                    "val_noise_mse": val_value,
                    "latent_layout": {
                        "channels": LATENT_CHANNELS,
                        "material_tokens": MATERIAL_TOKENS,
                        "low_tokens": LOW_TOKENS,
                        "length": LATENT_LENGTH,
                    },
                    "residual_stats_file": residual_stats_path.name,
                    "cache_version": CACHE_VERSION,
                    "train_actions": list(ACTIONS),
                },
                checkpoint_path,
            )
        else:
            stale += 1
        if stale >= args.patience:
            print("Early stopping.")
            break
    pd.DataFrame(history).to_csv(
        output / "training_history.csv", index=False, encoding="utf-8-sig"
    )
    summary = {
        "completed": True,
        "mode": "train",
        "model": "Effective z_material+z_low Latent Residual Diffusion",
        "cache_version": CACHE_VERSION,
        "test_used": False,
        "generator_frozen": True,
        "codec_changed": False,
        "z_high_used": False,
        "latent_shape": [LATENT_CHANNELS, LATENT_LENGTH],
        "latent_layout": "z_material token 0; z_low tokens 1:41",
        "train_examples": len(train_dataset),
        "val_examples": len(val_dataset),
        "train_action_counts": train_dataset.action_counts,
        "val_action_counts": val_dataset.action_counts,
        "best_epoch": best_epoch,
        "best_validation_noise_mse": best_value,
        "checkpoint": checkpoint_path.name,
        "residual_stats": residual_stats_path.name,
        "elapsed_hours": (time.time() - started) / 3600.0,
        "next_step": (
            "Run evaluate mode. Validation reconstruction and candidate-oracle "
            "headroom, not noise MSE alone, decide whether latent placement is useful."
        ),
    }
    (output / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n===== Effective Latent Residual Diffusion Training Complete =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def load_residual_stats(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        mean = np.asarray(data["mean"], dtype=np.float32)
        std = np.asarray(data["std"], dtype=np.float32)
        version = str(np.asarray(data["cache_version"]).item())
    expected = (3, LATENT_CHANNELS, LATENT_LENGTH)
    if mean.shape != expected or std.shape != expected:
        raise ValueError(
            f"Latent residual stats shape mismatch: {mean.shape}, {std.shape}."
        )
    if version != CACHE_VERSION:
        raise ValueError(
            f"Latent residual stats version mismatch: {version} != {CACHE_VERSION}."
        )
    return {"mean": mean, "std": std}


def decode_prediction(
    codec,
    prediction_raw: dict[str, torch.Tensor],
    batch: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    signal = batch["signal"].new_zeros(batch["signal"].shape)
    total = batch["signal"].new_zeros(batch["signal"].shape[0])
    mae = total.clone()
    for action in ACTIONS:
        selected = batch["action_id"] == ACTION_TO_ID[action]
        if not bool(selected.any()):
            continue
        factors = {
            key: value[selected]
            for key, value in prediction_raw.items()
        }
        reconstruction = codec.decode_action(
            action,
            factors,
            batch["time_mask"][selected],
            batch["channel_mask"][selected],
        )
        losses = action_reconstruction_loss(
            action,
            reconstruction,
            batch["signal"][selected],
        )
        signal[selected] = reconstruction
        total[selected] = losses["total_per_sample"].to(total.dtype)
        mae[selected] = losses["mae_per_sample"].to(mae.dtype)
    return signal, total, mae


def candidate_diversity(
    signals: list[np.ndarray],
    action: str,
) -> float:
    if len(signals) < 2:
        return 0.0
    length = ACTION_VALID_LENGTH[action]
    channels = list(ACTION_VALID_CHANNELS[action])
    values = []
    for first in range(len(signals)):
        for second in range(first + 1, len(signals)):
            values.append(
                float(
                    np.mean(
                        np.abs(
                            signals[first][channels, :length]
                            - signals[second][channels, :length]
                        )
                    )
                )
            )
    return float(np.mean(values))


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> None:
    output = prepare_output(args.output, args.overwrite)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    latent_stats = load_latent_stats(args.latent_normalization)
    residual_stats = load_residual_stats(args.residual_stats)
    generator = load_generator(args.generator_checkpoint, device)
    codec = load_codec(args.codec_checkpoint, device)
    checkpoint = safe_load(args.checkpoint, device)
    if checkpoint.get("cache_version") != CACHE_VERSION:
        raise ValueError("Checkpoint is not the current effective-latent model.")
    config = SignalResidualDiffusionConfig.from_dict(checkpoint["model_config"])
    model = SignalResidualDiffusionUNet(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    schedule = SignalResidualDiffusionSchedule(config).to(device)

    val_dataset = SemanticSignalDataset(
        split="val",
        semantic_root=args.semantic_root,
        manifest=args.manifest,
        signal_root=args.signal_root,
        signal_normalization=args.signal_normalization,
        latent_root=args.latent_root,
        latent_stats=latent_stats,
    )
    loader = DataLoader(
        val_dataset,
        batch_size=args.evaluation_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    rows = []
    condition_rows = []
    for batch_index, batch in enumerate(loader):
        batch = move_batch(batch, device)
        prediction = generator(
            batch["semantic"],
            batch["action_id"],
            batch["control"],
            batch["control_mask"],
        )
        deterministic_latent = pack_latent(
            prediction["z_material"], prediction["z_low"]
        )
        deterministic_raw = denormalize_prediction(
            prediction, batch["action_id"], latent_stats
        )
        deterministic_signal, deterministic_total, deterministic_mae = (
            decode_prediction(codec, deterministic_raw, batch)
        )
        valid_mask = deterministic_latent.new_ones(
            deterministic_latent.shape[0], 1, LATENT_LENGTH
        )
        sampled_residuals = []
        for candidate_index in range(args.num_candidates):
            rng = torch.Generator(device=device)
            rng.manual_seed(
                args.seed + 100000 * batch_index + 1000 + candidate_index
            )
            normalized = schedule.ddim_sample(
                model,
                shape=tuple(deterministic_latent.shape),
                semantic=batch["semantic"],
                action_id=batch["action_id"],
                control=batch["control"],
                control_mask=batch["control_mask"],
                deterministic_high=deterministic_latent,
                valid_mask=valid_mask,
                device=device,
                steps=args.ddim_steps,
                eta=0.0,
                generator=rng,
            )
            sampled_residuals.append(
                denormalize_residual(
                    normalized,
                    batch["action_id"],
                    residual_stats,
                )
            )
        for local_index, sample_id in enumerate(batch["sample_id"]):
            action = ID_TO_ACTION[int(batch["action_id"][local_index].cpu())]
            condition_rows.append({
                "sample_id": str(sample_id),
                "action": action,
                "deterministic_total": float(
                    deterministic_total[local_index].cpu()
                ),
                "deterministic_mae": float(
                    deterministic_mae[local_index].cpu()
                ),
            })
        for scale in args.candidate_scales:
            candidate_signals = []
            candidate_totals = []
            for candidate_index, residual in enumerate(sampled_residuals):
                candidate_latent = (
                    deterministic_latent + float(scale) * residual
                )
                candidate_material, candidate_low = unpack_latent(candidate_latent)
                candidate_normalized = {
                    "z_material": candidate_material,
                    "z_low": candidate_low,
                    "z_high": prediction["z_high"],
                }
                candidate_raw = denormalize_prediction(
                    candidate_normalized,
                    batch["action_id"],
                    latent_stats,
                )
                candidate_signal, candidate_total, candidate_mae = decode_prediction(
                    codec, candidate_raw, batch
                )
                candidate_signals.append(
                    candidate_signal.detach().cpu().numpy().astype(np.float32)
                )
                candidate_totals.append(
                    candidate_total.detach().cpu().numpy().astype(np.float64)
                )
                for local_index, sample_id in enumerate(batch["sample_id"]):
                    action = ID_TO_ACTION[int(batch["action_id"][local_index].cpu())]
                    length = ACTION_VALID_LENGTH[action]
                    channels = list(ACTION_VALID_CHANNELS[action])
                    deviation = float(
                        torch.mean(
                            torch.abs(
                                candidate_signal[
                                    local_index, channels, :length
                                ]
                                - deterministic_signal[
                                    local_index, channels, :length
                                ]
                            )
                        ).cpu()
                    )
                    rows.append({
                        "sample_id": str(sample_id),
                        "action": action,
                        "scale": float(scale),
                        "candidate_index": candidate_index,
                        "deterministic_total": float(
                            deterministic_total[local_index].cpu()
                        ),
                        "candidate_total": float(candidate_total[local_index].cpu()),
                        "candidate_mae": float(candidate_mae[local_index].cpu()),
                        "deviation_from_deterministic": deviation,
                    })
            stacked_total = np.stack(candidate_totals, axis=1)
            for local_index, sample_id in enumerate(batch["sample_id"]):
                action = ID_TO_ACTION[int(batch["action_id"][local_index].cpu())]
                indices = [
                    np.asarray(signal[local_index], dtype=np.float32)
                    for signal in candidate_signals
                ]
                for condition in condition_rows[-len(batch["sample_id"]):]:
                    if condition["sample_id"] == str(sample_id):
                        condition[f"scale_{scale:.2f}_random_total"] = float(
                            stacked_total[local_index, 0]
                        )
                        condition[f"scale_{scale:.2f}_oracle_total"] = float(
                            stacked_total[local_index].min()
                        )
                        condition[f"scale_{scale:.2f}_diversity_l1"] = (
                            candidate_diversity(indices, action)
                        )
                        break

    candidate_table = pd.DataFrame(rows)
    condition_table = pd.DataFrame(condition_rows)
    candidate_table.to_csv(
        output / "latent_diffusion_validation_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )
    condition_table.to_csv(
        output / "latent_diffusion_validation_conditions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    deterministic_total = float(condition_table["deterministic_total"].mean())
    per_scale = {}
    all_oracle_columns = []
    all_random_columns = []
    for scale in args.candidate_scales:
        key = f"{scale:.2f}"
        random_column = f"scale_{scale:.2f}_random_total"
        oracle_column = f"scale_{scale:.2f}_oracle_total"
        diversity_column = f"scale_{scale:.2f}_diversity_l1"
        random_total = float(condition_table[random_column].mean())
        oracle_total = float(condition_table[oracle_column].mean())
        diversity = float(condition_table[diversity_column].mean())
        per_scale[key] = {
            "random_candidate_total": random_total,
            "oracle_total": oracle_total,
            "candidate_diversity_l1": diversity,
            "random_change_vs_deterministic_percent": (
                100.0 * (deterministic_total - random_total) / deterministic_total
            ),
            "oracle_improvement_vs_deterministic_percent": (
                100.0 * (deterministic_total - oracle_total) / deterministic_total
            ),
        }
        all_oracle_columns.append(oracle_column)
        all_random_columns.append(random_column)
    mixed_oracle_per_sample = condition_table[all_oracle_columns].min(axis=1)
    mixed_oracle_total = float(mixed_oracle_per_sample.mean())
    best_random_total = float(
        min(condition_table[column].mean() for column in all_random_columns)
    )
    action_metrics = {}
    for action in ACTIONS:
        selected = condition_table["action"] == action
        action_metrics[action] = {
            "samples": int(selected.sum()),
            "deterministic_total": float(
                condition_table.loc[selected, "deterministic_total"].mean()
            ),
            "mixed_scale_oracle_total": float(
                mixed_oracle_per_sample.loc[selected].mean()
            ),
        }
    headroom = bool(
        mixed_oracle_total < deterministic_total
        and mixed_oracle_total < best_random_total
        and all(
            value["candidate_diversity_l1"] > 1e-8
            for value in per_scale.values()
        )
    )
    summary = {
        "completed": True,
        "mode": "evaluate",
        "model": "Effective z_material+z_low Latent Residual Diffusion",
        "evaluation_split": "val",
        "test_used": False,
        "ground_truth_used_for_oracle_reporting_only": True,
        "oracle_deployable": False,
        "critic_used": False,
        "ppo_used": False,
        "z_high_used": False,
        "validation_samples": len(condition_table),
        "num_candidates_per_scale": int(args.num_candidates),
        "candidate_scales": [float(value) for value in args.candidate_scales],
        "ddim_steps": int(args.ddim_steps),
        "deterministic_total": deterministic_total,
        "best_single_scale_random_total": best_random_total,
        "mixed_scale_oracle_total": mixed_oracle_total,
        "mixed_oracle_improvement_vs_deterministic_percent": (
            100.0
            * (deterministic_total - mixed_oracle_total)
            / deterministic_total
        ),
        "mixed_oracle_improvement_vs_best_random_percent": (
            100.0 * (best_random_total - mixed_oracle_total) / best_random_total
        ),
        "per_scale": per_scale,
        "per_action": action_metrics,
        "latent_selection_headroom_confirmed": headroom,
        "decision_rule": (
            "Retain latent diffusion as a candidate placement only when the "
            "Validation mixed-scale oracle beats both the deterministic generator "
            "and the best single-scale random candidate while final-waveform "
            "diversity is non-zero. Oracle scores are an upper bound and are never "
            "reported as deployable Test performance."
        ),
        "next_step": (
            "If headroom is confirmed, compare this result directly with the "
            "existing output-signal residual diffusion using the same Validation "
            "loss. Only the better placement receives a Critic selector and PPO "
            "budget controller."
        ),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "tables": [
            "latent_diffusion_validation_candidates.csv",
            "latent_diffusion_validation_conditions.csv",
        ],
    }
    (output / "latent_diffusion_evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n===== Effective Latent Residual Diffusion Evaluation Complete =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.mode == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
