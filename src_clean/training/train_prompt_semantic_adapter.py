"""Train the bridge from prompt semantics to the existing 10D generator input.

Two mutually exclusive frozen semantic sources are supported: the legacy
MiniLM Reasoner checkpoint, or a versioned Qwen structured-output cache.  In
the Qwen route the cache is split by Train material into fit/internal-dev
partitions; original Validation and Test are never opened.  In both routes
only the compact mask-aware adapter is trained and the haptic generator stays
frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src_clean.models.prompt_semantic_adapter import (
    ACTION_SEMANTIC_INDICES,
    GENERATOR_SEMANTIC_NAMES,
    PROMPT_ATTRIBUTE_NAMES,
    MaskAwarePromptSemanticAdapter,
    PromptSemanticAdapterConfig,
)
from src_clean.training.train_prompt_semantic_reasoner import (
    TokenAttributeCrossAttentionReasoner,
    load_decoder_state_dict,
    load_transformer_components,
)
from src_clean.utils.model_io import load_generator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--language-checkpoint", type=Path)
    parser.add_argument(
        "--semantic-cache",
        type=Path,
        help=(
            "Frozen Qwen structured semantic NPZ. Its sibling row table and "
            "summary are integrity-checked and provide Train-only fit/dev splits."
        ),
    )
    parser.add_argument("--physics-semantic-targets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generator-checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--direct-anchor-loss-weight", type=float, default=0.25)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--residual-scale", type=float, default=0.50)
    parser.add_argument(
        "--spectral-regularity-reliability", type=float, default=0.25
    )
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_prompt_frame(root: Path, split: str) -> pd.DataFrame:
    path = root / f"{split}_prompt_semantic_reasoner_v1.csv"
    frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    required = {"material_id", "prompt_id", "prompt_en"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{path.name} missing columns: {missing}")
    frame["material_id"] = frame["material_id"].astype(int)
    # The 144 language-only contrastive examples train the reasoner but have no
    # physical material target, so they are correctly excluded here.
    return frame.loc[frame["material_id"] >= 0].reset_index(drop=True)


def load_physics_targets(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    required = {"material_id", *GENERATOR_SEMANTIC_NAMES}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{path.name} missing columns: {missing}")
    frame["material_id"] = frame["material_id"].astype(int)
    if frame["material_id"].duplicated().any():
        duplicated = frame.loc[
            frame["material_id"].duplicated(), "material_id"
        ].tolist()
        raise ValueError(f"Duplicate physics targets for materials: {duplicated}")
    values = frame[GENERATOR_SEMANTIC_NAMES].to_numpy(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Physics semantic targets contain non-finite values.")
    if np.max(np.abs(values)) > 1.0001:
        raise ValueError("Physics semantic targets must stay in [-1, 1].")
    return frame


def join_targets(prompt_frame: pd.DataFrame, targets: pd.DataFrame, split: str) -> pd.DataFrame:
    target_columns = ["material_id", *GENERATOR_SEMANTIC_NAMES]
    merged = prompt_frame.merge(
        targets[target_columns], on="material_id", how="left", validate="many_to_one"
    )
    if merged[GENERATOR_SEMANTIC_NAMES].isna().any().any():
        missing = sorted(
            set(merged.loc[merged[GENERATOR_SEMANTIC_NAMES].isna().any(axis=1), "material_id"])
        )
        raise ValueError(f"{split} materials missing physics targets: {missing}")
    return merged


def load_qwen_semantic_cache(
    cache_path: Path,
    targets: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Load an immutable Qwen cache without touching original Val/Test files."""
    cache_path = cache_path.resolve()
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    row_path = cache_path.with_name("qwen_direct_v3_train_rows.csv")
    summary_path = cache_path.with_name("qwen_direct_v3_train_cache_summary.json")
    if not row_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(
            "Qwen cache requires sibling qwen_direct_v3_train_rows.csv and "
            "qwen_direct_v3_train_cache_summary.json files."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("completed") is not True:
        raise RuntimeError("Qwen semantic cache is not marked completed.")
    if summary.get("validation_used") is not False or summary.get("test_used") is not False:
        raise RuntimeError("Qwen semantic cache must not use Validation or Test.")
    expected = summary.get("artifact_sha256", {})
    if expected.get(cache_path.name) != sha256_file(cache_path):
        raise RuntimeError("Qwen semantic NPZ hash differs from its frozen summary.")
    if expected.get(row_path.name) != sha256_file(row_path):
        raise RuntimeError("Qwen semantic row-table hash differs from its frozen summary.")

    rows = pd.read_csv(row_path, encoding="utf-8-sig", keep_default_na=False)
    required = {"split", "material_id", "prompt_id", "prompt_en"}
    missing = sorted(required - set(rows.columns))
    if missing:
        raise KeyError(f"{row_path.name} missing columns: {missing}")
    if set(rows["split"].astype(str)) != {"train", "dev"}:
        raise ValueError("Qwen cache rows must contain exactly train and dev splits.")
    rows["material_id"] = rows["material_id"].astype(int)
    if (rows["material_id"] < 0).any():
        raise ValueError("Qwen Adapter cache may contain only material-backed Train rows.")

    with np.load(cache_path, allow_pickle=False) as archive:
        required_arrays = {"level_probability", "mask_probability"}
        if not required_arrays.issubset(archive.files):
            raise KeyError(f"Qwen cache missing arrays: {sorted(required_arrays - set(archive.files))}")
        levels_np = np.asarray(archive["level_probability"], dtype=np.float32)
        masks_np = np.asarray(archive["mask_probability"], dtype=np.float32)
    expected_level_shape = (len(rows), len(PROMPT_ATTRIBUTE_NAMES), 3)
    expected_mask_shape = (len(rows), len(PROMPT_ATTRIBUTE_NAMES))
    if levels_np.shape != expected_level_shape or masks_np.shape != expected_mask_shape:
        raise ValueError(
            f"Qwen cache shape mismatch: levels={levels_np.shape}, masks={masks_np.shape}; "
            f"expected {expected_level_shape} and {expected_mask_shape}."
        )
    if not np.isfinite(levels_np).all() or not np.isfinite(masks_np).all():
        raise ValueError("Qwen semantic cache contains non-finite values.")
    if np.min(levels_np) < 0.0 or np.max(levels_np) > 1.0:
        raise ValueError("Qwen level probabilities are outside [0,1].")
    if not np.allclose(levels_np.sum(axis=-1), 1.0, atol=1e-6):
        raise ValueError("Qwen level probabilities must sum to one per attribute.")
    if np.min(masks_np) < 0.0 or np.max(masks_np) > 1.0:
        raise ValueError("Qwen mask probabilities are outside [0,1].")

    train_indices = np.flatnonzero(rows["split"].eq("train").to_numpy())
    dev_indices = np.flatnonzero(rows["split"].eq("dev").to_numpy())
    train_frame = join_targets(rows.iloc[train_indices].reset_index(drop=True), targets, "train")
    dev_frame = join_targets(rows.iloc[dev_indices].reset_index(drop=True), targets, "internal-dev")
    train_materials = set(train_frame["material_id"])
    dev_materials = set(dev_frame["material_id"])
    if train_materials & dev_materials:
        raise ValueError("Qwen Train-only fit/internal-dev material leakage.")
    return (
        train_frame,
        dev_frame,
        torch.from_numpy(levels_np[train_indices]),
        torch.from_numpy(masks_np[train_indices]),
        torch.from_numpy(levels_np[dev_indices]),
        torch.from_numpy(masks_np[dev_indices]),
        summary,
    )


def load_reasoner(checkpoint_path: Path, device: torch.device):
    checkpoint = safe_load(checkpoint_path, device)
    required = {"model_state_dict", "model_config", "sentence_model", "attribute_names"}
    missing = sorted(required - set(checkpoint))
    if missing:
        raise KeyError(f"Language checkpoint missing: {missing}")
    if list(checkpoint["attribute_names"]) != PROMPT_ATTRIBUTE_NAMES:
        raise ValueError("Language checkpoint attribute order does not match adapter.")

    tokenizer, encoder, resolved_source = load_transformer_components(
        str(checkpoint["sentence_model"])
    )
    config = dict(checkpoint["model_config"])
    reasoner = TokenAttributeCrossAttentionReasoner(
        encoder=encoder,
        hidden_dim=int(config.get("hidden_dim", 256)),
        dropout=float(config.get("dropout", 0.10)),
        attention_heads=int(config.get("attention_heads", 4)),
        max_length=int(config.get("max_length", 64)),
    ).to(device)
    load_decoder_state_dict(reasoner, checkpoint["model_state_dict"])
    reasoner.eval()
    for parameter in reasoner.parameters():
        parameter.requires_grad = False
    return tokenizer, reasoner, checkpoint, resolved_source


@torch.no_grad()
def encode_prompts(
    frame: pd.DataFrame,
    tokenizer,
    reasoner: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_level_probability = []
    all_mask_probability = []
    texts = frame["prompt_en"].astype(str).tolist()
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(
            texts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(device)
        attention_mask = tokens["attention_mask"].to(device)
        level_logits, mask_logits = reasoner(input_ids, attention_mask)
        all_level_probability.append(torch.softmax(level_logits, dim=-1).cpu())
        all_mask_probability.append(torch.sigmoid(mask_logits).cpu())
    return torch.cat(all_level_probability), torch.cat(all_mask_probability)


class AdapterDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        level_probability: torch.Tensor,
        mask_probability: torch.Tensor,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.level_probability = level_probability.float()
        self.mask_probability = mask_probability.float()
        self.target = torch.from_numpy(
            self.frame[GENERATOR_SEMANTIC_NAMES].to_numpy(np.float32)
        )
        self.material_id = torch.from_numpy(
            self.frame["material_id"].to_numpy(np.int64)
        )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "level_probability": self.level_probability[index],
            "mask_probability": self.mask_probability[index],
            "target": self.target[index],
            "material_id": self.material_id[index],
        }


def material_balanced_sampler(dataset: AdapterDataset) -> WeightedRandomSampler:
    counts = Counter(dataset.material_id.tolist())
    weights = torch.tensor(
        [1.0 / counts[int(value)] for value in dataset.material_id.tolist()],
        dtype=torch.double,
    )
    return WeightedRandomSampler(weights, len(weights), replacement=True)


def adapter_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    prompt_mask: torch.Tensor,
    direct_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    reconstruction = F.smooth_l1_loss(prediction, target)

    firmness_weight = torch.maximum(prompt_mask[:, 0], prompt_mask[:, 3])
    springiness_weight = prompt_mask[:, 2]
    friction_weight = prompt_mask[:, 1]
    weights = torch.stack(
        [firmness_weight, springiness_weight, friction_weight], dim=-1
    )
    direct_prediction = prediction[:, [0, 1, 6]]
    direct_target = target[:, [0, 1, 6]]
    direct = (
        (direct_prediction - direct_target).abs() * weights
    ).sum() / weights.sum().clamp_min(1.0)
    total = reconstruction + float(direct_weight) * direct
    return total, {
        "reconstruction": float(reconstruction.detach().cpu()),
        "direct": float(direct.detach().cpu()),
    }


@torch.no_grad()
def evaluate(
    model: MaskAwarePromptSemanticAdapter,
    loader: DataLoader,
    device: torch.device,
    train_material_mean: torch.Tensor,
) -> tuple[dict, pd.DataFrame]:
    model.eval()
    predictions = []
    targets = []
    material_ids = []
    for batch in loader:
        output = model(
            batch["level_probability"].to(device),
            batch["mask_probability"].to(device),
        )["generator_semantic"]
        predictions.append(output.cpu())
        targets.append(batch["target"].cpu())
        material_ids.append(batch["material_id"].cpu())
    prediction = torch.cat(predictions)
    target = torch.cat(targets)
    material_id = torch.cat(material_ids)
    absolute = (prediction - target).abs()
    squared = (prediction - target).square()

    baseline = train_material_mean[None, :].expand_as(target)
    baseline_absolute = (baseline - target).abs()
    metrics = {
        "macro_mae": float(absolute.mean()),
        "macro_rmse": float(torch.sqrt(squared.mean())),
        "train_mean_baseline_mae": float(baseline_absolute.mean()),
        "improvement_vs_train_mean_percent": float(
            100.0
            * (baseline_absolute.mean() - absolute.mean())
            / baseline_absolute.mean().clamp_min(1e-8)
        ),
        "range_violation_rate": float((prediction.abs() > 1.0001).float().mean()),
    }
    for action, indices in ACTION_SEMANTIC_INDICES.items():
        metrics[f"{action}_mae"] = float(absolute[:, indices].mean())
        metrics[f"{action}_baseline_mae"] = float(
            baseline_absolute[:, indices].mean()
        )
    for index, name in enumerate(GENERATOR_SEMANTIC_NAMES):
        metrics[f"{name}_mae"] = float(absolute[:, index].mean())

    table = pd.DataFrame({
        "material_id": material_id.numpy(),
        **{
            f"target_{name}": target[:, index].numpy()
            for index, name in enumerate(GENERATOR_SEMANTIC_NAMES)
        },
        **{
            f"predicted_{name}": prediction[:, index].numpy()
            for index, name in enumerate(GENERATOR_SEMANTIC_NAMES)
        },
    })
    return metrics, table


@torch.no_grad()
def generator_connectivity_check(
    generator_checkpoint: Path | None,
    adapter: MaskAwarePromptSemanticAdapter,
    validation_dataset: AdapterDataset,
    device: torch.device,
) -> dict:
    if generator_checkpoint is None:
        return {"performed": False, "reason": "generator checkpoint not requested"}
    if not generator_checkpoint.is_file():
        raise FileNotFoundError(generator_checkpoint)
    generator = load_generator(generator_checkpoint, device)
    example = validation_dataset[0]
    semantic = adapter(
        example["level_probability"][None, :].to(device),
        example["mask_probability"][None, :].to(device),
    )["generator_semantic"].repeat(3, 1)
    action_id = torch.arange(3, device=device, dtype=torch.long)
    control = torch.zeros(3, generator.config.control_dim, device=device)
    control_mask = torch.zeros_like(control)
    output = generator(semantic, action_id, control, control_mask)
    expected = {
        "z_material": (3, generator.config.z_material_dim),
        "z_low": (3, generator.config.z_low_channels, generator.config.z_low_length),
        "z_high": (3, generator.config.z_high_channels, generator.config.z_high_length),
    }
    shapes = {name: tuple(output[name].shape) for name in expected}
    if shapes != expected:
        raise RuntimeError(f"Generator connectivity shape mismatch: {shapes} != {expected}")
    return {
        "performed": True,
        "generator_checkpoint": str(generator_checkpoint),
        "actions_checked": ["press", "tap", "slide"],
        "control_policy": "all-zero placeholder; real Touch controls are connected later",
        "output_shapes": {name: list(shape) for name, shape in shapes.items()},
        "finite": bool(all(torch.isfinite(output[name]).all() for name in expected)),
    }


def train(args: argparse.Namespace) -> None:
    start_time = time.time()
    if (args.language_checkpoint is None) == (args.semantic_cache is None):
        raise ValueError(
            "Choose exactly one semantic source: --language-checkpoint or --semantic-cache."
        )
    set_seed(args.seed)
    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output already exists; pass --overwrite explicitly:\n  {output}"
            )
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    targets = load_physics_targets(args.physics_semantic_targets.resolve())
    semantic_cache_summary = None
    language_checkpoint = None
    resolved_encoder = None
    if args.semantic_cache is not None:
        (
            train_frame,
            val_frame,
            train_levels,
            train_masks,
            val_levels,
            val_masks,
            semantic_cache_summary,
        ) = load_qwen_semantic_cache(args.semantic_cache, targets)
        semantic_source = "frozen_qwen3_14b_awq_structured_cache"
        development_split_name = "train_only_grouped_material_internal_dev"
    else:
        train_frame = load_prompt_frame(args.dataset_root.resolve(), "train")
        val_frame = load_prompt_frame(args.dataset_root.resolve(), "val")
        train_frame = join_targets(train_frame, targets, "train")
        val_frame = join_targets(val_frame, targets, "val")
        tokenizer, reasoner, language_checkpoint, resolved_encoder = load_reasoner(
            args.language_checkpoint.resolve(), device
        )
        max_length = int(language_checkpoint["model_config"].get("max_length", 64))
        train_levels, train_masks = encode_prompts(
            train_frame, tokenizer, reasoner, device, args.batch_size, max_length
        )
        val_levels, val_masks = encode_prompts(
            val_frame, tokenizer, reasoner, device, args.batch_size, max_length
        )
        semantic_source = "frozen_minilm_reasoner"
        development_split_name = "original_unseen_material_validation"
    train_materials = set(train_frame["material_id"])
    val_materials = set(val_frame["material_id"])
    if train_materials & val_materials:
        raise ValueError("Train/Validation material leakage in adapter data.")
    train_dataset = AdapterDataset(train_frame, train_levels, train_masks)
    val_dataset = AdapterDataset(val_frame, val_levels, val_masks)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=material_balanced_sampler(train_dataset),
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    unique_train_targets = (
        train_frame[["material_id", *GENERATOR_SEMANTIC_NAMES]]
        .drop_duplicates("material_id")
        .sort_values("material_id")
    )
    train_material_mean = torch.from_numpy(
        unique_train_targets[GENERATOR_SEMANTIC_NAMES].to_numpy(np.float32).mean(axis=0)
    )

    model_config = PromptSemanticAdapterConfig(
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        residual_scale=args.residual_scale,
        spectral_regularity_reliability=args.spectral_regularity_reliability,
    )
    model = MaskAwarePromptSemanticAdapter(model_config).to(device)
    optimizer = AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    checkpoint_path = output / "best_prompt_semantic_adapter.pt"
    history = []
    best_score = math.inf
    best_epoch = 0
    wait = 0
    epochs = 2 if args.smoke else args.epochs

    for epoch in range(1, epochs + 1):
        model.train()
        rows = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            result = model(
                batch["level_probability"].to(device),
                batch["mask_probability"].to(device),
            )
            loss, parts = adapter_loss(
                result["generator_semantic"],
                batch["target"].to(device),
                batch["mask_probability"].to(device),
                args.direct_anchor_loss_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            rows.append({"loss": float(loss.detach().cpu()), **parts})
        scheduler.step()

        validation, _ = evaluate(model, val_loader, device, train_material_mean)
        row = {
            "epoch": epoch,
            "train_total": float(np.mean([item["loss"] for item in rows])),
            "train_reconstruction": float(
                np.mean([item["reconstruction"] for item in rows])
            ),
            "train_direct": float(np.mean([item["direct"] for item in rows])),
            **{f"val_{key}": value for key, value in validation.items()},
        }
        history.append(row)
        pd.DataFrame(history).to_csv(
            output / "training_history.csv", index=False, encoding="utf-8-sig"
        )
        print(json.dumps(row, ensure_ascii=False))

        score = validation["macro_mae"]
        if score < best_score - 1e-6:
            best_score = float(score)
            best_epoch = epoch
            wait = 0
            source_metadata = {
                "semantic_source": semantic_source,
                "semantic_cache": (
                    str(args.semantic_cache.resolve()) if args.semantic_cache else None
                ),
                "semantic_cache_sha256": (
                    sha256_file(args.semantic_cache.resolve()) if args.semantic_cache else None
                ),
                "qwen_model_source_sha256": (
                    semantic_cache_summary.get("qwen_model_source_sha256")
                    if semantic_cache_summary else None
                ),
                "language_checkpoint": (
                    str(args.language_checkpoint.resolve())
                    if args.language_checkpoint else None
                ),
                "language_checkpoint_sha256": (
                    sha256_file(args.language_checkpoint.resolve())
                    if args.language_checkpoint else None
                ),
                "language_checkpoint_epoch": (
                    int(language_checkpoint.get("epoch", -1))
                    if language_checkpoint else None
                ),
                "language_encoder_trainable_layers_during_reasoner_training": (
                    int(language_checkpoint.get("model_config", {}).get(
                        "encoder_trainable_layers", 0
                    )) if language_checkpoint else None
                ),
            }
            torch.save({
                "model_name": "Mask-Aware Prompt-to-Generator Semantic Adapter",
                "model_state_dict": model.state_dict(),
                "model_config": model_config.to_dict(),
                "prompt_attribute_names": PROMPT_ATTRIBUTE_NAMES,
                "generator_semantic_names": GENERATOR_SEMANTIC_NAMES,
                "action_semantic_indices": ACTION_SEMANTIC_INDICES,
                "train_material_mean_10d": train_material_mean.tolist(),
                "epoch": epoch,
                "validation": validation,
                "development_split": development_split_name,
                "original_validation_used": bool(args.semantic_cache is None),
                "test_used": False,
                **source_metadata,
            }, checkpoint_path)
        else:
            wait += 1
        if not args.smoke and wait >= args.patience:
            print("Early stopping.")
            break

    best = safe_load(checkpoint_path, device)
    model.load_state_dict(best["model_state_dict"], strict=True)
    validation, table = evaluate(model, val_loader, device, train_material_mean)
    table.insert(0, "prompt_id", val_frame["prompt_id"].astype(str).tolist())
    table.insert(1, "prompt_en", val_frame["prompt_en"].astype(str).tolist())
    prediction_filename = (
        "semantic_adapter_internal_dev_predictions.csv"
        if args.semantic_cache else "semantic_adapter_validation_predictions.csv"
    )
    table.to_csv(
        output / prediction_filename,
        index=False,
        encoding="utf-8-sig",
    )
    connectivity = generator_connectivity_check(
        args.generator_checkpoint, model, val_dataset, device
    )
    ready = bool(
        validation["macro_mae"] < validation["train_mean_baseline_mae"]
        and validation["range_violation_rate"] == 0.0
        and (not connectivity["performed"] or connectivity["finite"])
    )
    summary = {
        "completed": True,
        "smoke": bool(args.smoke),
        "model": "Mask-Aware Prompt-to-Generator Semantic Adapter",
        "role": "8D prompt semantics + mask + confidence -> existing 10D generator semantics",
        "semantic_source": semantic_source,
        "semantic_parser_frozen": True,
        "language_reasoner_frozen": True,
        "language_checkpoint": (
            str(args.language_checkpoint.resolve()) if args.language_checkpoint else None
        ),
        "language_checkpoint_sha256": (
            sha256_file(args.language_checkpoint.resolve())
            if args.language_checkpoint else None
        ),
        "language_checkpoint_epoch": (
            int(language_checkpoint.get("epoch", -1)) if language_checkpoint else None
        ),
        "language_encoder_trainable_layers_during_reasoner_training": (
            int(language_checkpoint.get("model_config", {}).get(
                "encoder_trainable_layers", 0
            )) if language_checkpoint else None
        ),
        "semantic_cache": (
            str(args.semantic_cache.resolve()) if args.semantic_cache else None
        ),
        "semantic_cache_sha256": (
            sha256_file(args.semantic_cache.resolve()) if args.semantic_cache else None
        ),
        "qwen_model_source_sha256": (
            semantic_cache_summary.get("qwen_model_source_sha256")
            if semantic_cache_summary else None
        ),
        "dataset_root": str(args.dataset_root.resolve()),
        "haptic_generator_frozen": True,
        "train_materials": len(train_materials),
        "val_materials": len(val_materials),
        "train_prompts": len(train_dataset),
        "val_prompts": len(val_dataset),
        "development_split": development_split_name,
        "original_validation_used": bool(args.semantic_cache is None),
        "language_only_prompts_excluded": True,
        "test_used": False,
        "prompt_attribute_names": PROMPT_ATTRIBUTE_NAMES,
        "generator_semantic_names": GENERATOR_SEMANTIC_NAMES,
        "direct_physical_anchors": {
            "firmness": "hardness + inverse deformation",
            "springiness": "rebound",
            "friction": "friction",
        },
        "spectral_regularity_policy": (
            "retained as a weak internal proxy with reliability 0.25"
        ),
        "best_epoch": best_epoch,
        "best_validation": validation,
        "generator_connectivity": connectivity,
        "semantic_adapter_ready": ready,
        "decision_rule": (
            "Candidate screen only: the fixed internal-dev MAE must beat the fit-material "
            "mean baseline, outputs must stay in [-1,1], and generator connectivity "
            "must be finite. Qwen-cache mode does not open original Validation/Test "
            "and cannot adopt a route without new prospective human evidence."
            if args.semantic_cache else
            "Proceed only if unseen-material Validation MAE beats the Train-material "
            "mean baseline, outputs stay in [-1,1], the generator connectivity check "
            "is finite, and Test remains untouched."
        ),
        "checkpoint": str(checkpoint_path),
        "validation_table": prediction_filename,
        "resolved_encoder_source": (
            str(resolved_encoder) if resolved_encoder is not None else None
        ),
        "elapsed_seconds": time.time() - start_time,
    }
    (output / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n===== Prompt-to-Generator Semantic Adapter Complete =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()

