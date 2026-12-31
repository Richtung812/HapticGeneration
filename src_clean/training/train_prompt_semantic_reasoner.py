"""Train the prompt-aware material semantic reasoner.

Input: an English material description.
Output: eight material-attribute masks and low/moderate/high probabilities.

Action and runtime controls are intentionally not inputs here.  They are
combined with the parsed semantic vector by the downstream haptic generator.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


ATTRIBUTE_NAMES = [
    "hardness",
    "friction",
    "rebound",
    "deformation",
    "roughness",
    "grain",
    "texture_scale_proxy",
    "spectral_regularity_proxy",
]
SOURCE_ATTRIBUTE_INDICES = [0, 1, 2, 3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sentence-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--encoder-learning-rate",
        type=float,
        default=2e-5,
        help="Learning rate for explicitly unfrozen top encoder layers.",
    )
    parser.add_argument(
        "--encoder-trainable-layers",
        type=int,
        default=0,
        help=(
            "Number of final Transformer layers to fine-tune; 0 preserves the "
            "original fully frozen encoder and -1 fine-tunes the full encoder."
        ),
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--mask-loss-weight", type=float, default=0.5)
    parser.add_argument("--ordinal-loss-weight", type=float, default=0.5)
    parser.add_argument(
        "--paraphrase-consistency-weight",
        type=float,
        default=0.0,
        help=(
            "Within-batch consistency weight for examples sharing the same "
            "eight-attribute mask and ordinal target signature."
        ),
    )
    parser.add_argument("--weak-label-weight", type=float, default=0.75)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--expected-train-examples", type=int, default=1824)
    parser.add_argument("--expected-val-examples", type=int, default=15)
    parser.add_argument("--balanced-attribute-sampling", action="store_true")
    parser.add_argument("--max-sampling-weight", type=float, default=3.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_vector(value: object, dtype, expected: int = 8) -> np.ndarray:
    result = np.asarray(json.loads(str(value)), dtype=dtype)
    if result.shape != (expected,):
        raise ValueError(f"Expected vector [{expected}], got {result.shape}.")
    return result


def load_split(root: Path, split: str) -> pd.DataFrame:
    path = root / f"{split}_prompt_semantic_reasoner_v1.csv"
    frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    required = {
        "material_id",
        "prompt_id",
        "prompt_en",
        "semantic_level_ids_8d_json",
        "specified_attribute_mask_8d_json",
        "weak_label_mask_8d_json",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{path.name} missing columns: {missing}")
    if frame["prompt_en"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{path.name} contains an empty prompt.")
    return frame


def frame_to_examples(frame: pd.DataFrame) -> list[dict]:
    examples = []
    for _, row in frame.iterrows():
        levels = parse_vector(row["semantic_level_ids_8d_json"], np.int64)
        mask = parse_vector(row["specified_attribute_mask_8d_json"], np.float32)
        weak = parse_vector(row["weak_label_mask_8d_json"], np.float32)
        if not np.any(mask > 0.5):
            raise ValueError(f"Prompt has no specified attribute: {row['prompt_en']}")
        if np.any((mask > 0.5) & (levels < 0)):
            raise ValueError("Specified attribute is missing its level target.")
        examples.append({
            "material_id": int(row["material_id"]),
            "prompt_id": str(row["prompt_id"]),
            "text": str(row["prompt_en"]),
            "levels": levels,
            "mask": mask,
            "weak": weak,
        })
    return examples


def load_transformer_components(model_name: str):
    """Load tokenizer and token encoder, preferring a complete local snapshot."""
    try:
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:
        raise RuntimeError("transformers is required.") from exc

    errors = []
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        snapshot_download = None
        errors.append(f"huggingface_hub import: {type(exc).__name__}: {exc}")

    if snapshot_download is not None:
        try:
            cached_snapshot = snapshot_download(
                repo_id=model_name,
                local_files_only=True,
            )
            source = str(cached_snapshot)
            return (
                AutoTokenizer.from_pretrained(source),
                AutoModel.from_pretrained(source),
                source,
            )
        except Exception as exc:
            errors.append(f"cached snapshot: {type(exc).__name__}: {exc}")

    try:
        return (
            AutoTokenizer.from_pretrained(model_name),
            AutoModel.from_pretrained(model_name),
            model_name,
        )
    except Exception as exc:
        errors.append(f"normal load: {type(exc).__name__}: {exc}")

    if snapshot_download is not None:
        try:
            downloaded_snapshot = snapshot_download(
                repo_id=model_name,
                local_files_only=False,
            )
            source = str(downloaded_snapshot)
            return (
                AutoTokenizer.from_pretrained(source),
                AutoModel.from_pretrained(source),
                source,
            )
        except Exception as exc:
            errors.append(f"downloaded snapshot: {type(exc).__name__}: {exc}")

    detail = "\n  - ".join(errors)
    raise RuntimeError(
        "Could not load the token encoder. The semantic dataset is valid, but "
        "the local model cache is missing or incomplete. Connect to the internet once "
        f"to complete {model_name}.\n  - {detail}"
    )


class PromptSemanticDataset(Dataset):
    def __init__(self, examples: list[dict], tokenizer, max_length: int):
        self.examples = examples
        texts = [item["text"] for item in examples]
        self.tokens = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=int(max_length),
            return_tensors="pt",
        )
        signatures = {
            (
                tuple(int(value) for value in item["levels"]),
                tuple(int(value > 0.5) for value in item["mask"]),
            )
            for item in examples
        }
        signature_to_id = {
            signature: index for index, signature in enumerate(sorted(signatures))
        }
        self.signature_ids = torch.tensor(
            [
                signature_to_id[
                    (
                        tuple(int(value) for value in item["levels"]),
                        tuple(int(value > 0.5) for value in item["mask"]),
                    )
                ]
                for item in examples
            ],
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.examples[index]
        return {
            "input_ids": self.tokens["input_ids"][index],
            "attention_mask": self.tokens["attention_mask"][index],
            "levels": torch.from_numpy(item["levels"]),
            "mask": torch.from_numpy(item["mask"]),
            "weak": torch.from_numpy(item["weak"]),
            "signature_id": self.signature_ids[index],
        }


class ResidualSemanticBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.network(self.norm(value))


class TokenAttributeCrossAttentionReasoner(nn.Module):
    """Eight attribute queries attend independently to MiniLM token features."""

    def __init__(
        self,
        encoder: nn.Module,
        hidden_dim: int = 256,
        dropout: float = 0.10,
        attention_heads: int = 4,
        max_length: int = 64,
        encoder_trainable_layers: int = 0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        transformer_layers = getattr(
            getattr(self.encoder, "encoder", None), "layer", None
        )
        if transformer_layers is None:
            raise RuntimeError(
                "Unsupported encoder: expected a Transformer layer stack at "
                "encoder.layer."
            )
        layer_count = len(transformer_layers)
        if encoder_trainable_layers < -1 or encoder_trainable_layers > layer_count:
            raise ValueError(
                "--encoder-trainable-layers must be -1 or within "
                f"[0, {layer_count}], got {encoder_trainable_layers}."
            )
        selected_count = (
            layer_count if encoder_trainable_layers == -1
            else int(encoder_trainable_layers)
        )
        if selected_count:
            for layer in transformer_layers[-selected_count:]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True
        self.encoder_trainable_layers = int(selected_count)
        self.encoder_total_layers = int(layer_count)
        text_dim = int(self.encoder.config.hidden_size)
        self.token_projection = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
        )
        self.attribute_queries = nn.Parameter(
            torch.randn(len(ATTRIBUTE_NAMES), hidden_dim) * 0.02
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.context_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.residual_block = ResidualSemanticBlock(hidden_dim, dropout)
        self.level_head = nn.Linear(hidden_dim, 3)
        self.mask_head = nn.Linear(hidden_dim, 1)
        self.text_dim = int(text_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.attention_heads = int(attention_heads)
        self.max_length = int(max_length)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.encoder_trainable_layers == 0:
            self.encoder.eval()
        return self

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attention: bool = False,
    ):
        encoder_context = (
            torch.no_grad() if self.encoder_trainable_layers == 0
            else torch.enable_grad()
        )
        with encoder_context:
            encoded = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            ).last_hidden_state
        tokens = self.token_projection(encoded)
        query = self.attribute_queries[None, :, :].expand(tokens.shape[0], -1, -1)
        attended, attention = self.cross_attention(
            query=query,
            key=tokens,
            value=tokens,
            key_padding_mask=attention_mask == 0,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        feature = self.attention_norm(query + attended)
        valid = attention_mask.unsqueeze(-1).to(tokens.dtype)
        global_context = (tokens * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        global_context = global_context[:, None, :].expand_as(feature)
        gate = torch.sigmoid(
            self.context_gate(torch.cat([feature, global_context], dim=-1))
        )
        feature = self.fusion_norm(feature + gate * global_context)
        feature = self.residual_block(feature)
        outputs = self.level_head(feature), self.mask_head(feature).squeeze(-1)
        if return_attention:
            return outputs[0], outputs[1], attention
        return outputs

    def config_dict(self) -> dict:
        return {
            "text_dim": self.text_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "attention_heads": self.attention_heads,
            "max_length": self.max_length,
            "encoder_trainable_layers": self.encoder_trainable_layers,
            "encoder_total_layers": self.encoder_total_layers,
            "attribute_names": ATTRIBUTE_NAMES,
        }


def checkpoint_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Save the decoder plus any encoder parameters changed by fine-tuning."""
    named_parameters = dict(model.named_parameters())
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if (
            not name.startswith("encoder.")
            or (
                name in named_parameters
                and named_parameters[name].requires_grad
            )
        )
    }


def load_decoder_state_dict(model: nn.Module, state_dict: dict) -> None:
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    invalid_missing = [name for name in missing if not name.startswith("encoder.")]
    if invalid_missing or unexpected:
        raise RuntimeError(
            f"Decoder checkpoint mismatch; missing={invalid_missing}, unexpected={unexpected}"
        )


def class_weights_from_examples(examples: list[dict]) -> torch.Tensor:
    counts = np.zeros((len(ATTRIBUTE_NAMES), 3), dtype=np.float64)
    for item in examples:
        for axis in range(len(ATTRIBUTE_NAMES)):
            if item["mask"][axis] > 0.5:
                counts[axis, int(item["levels"][axis])] += 1.0
    weights = np.ones_like(counts)
    for axis in range(len(ATTRIBUTE_NAMES)):
        nonzero = counts[axis] > 0
        if np.any(nonzero):
            total = counts[axis, nonzero].sum()
            weights[axis, nonzero] = total / (
                nonzero.sum() * counts[axis, nonzero]
            )
            weights[axis, nonzero] /= weights[axis, nonzero].mean()
    return torch.tensor(weights, dtype=torch.float32)


def majority_levels_from_examples(examples: list[dict]) -> torch.Tensor:
    counts = np.zeros((len(ATTRIBUTE_NAMES), 3), dtype=np.int64)
    for item in examples:
        for axis in range(len(ATTRIBUTE_NAMES)):
            if item["mask"][axis] > 0.5:
                counts[axis, int(item["levels"][axis])] += 1
    return torch.tensor(np.argmax(counts, axis=1), dtype=torch.long)


def mask_positive_weights_from_examples(examples: list[dict]) -> torch.Tensor:
    """Balance mentioned attributes without allowing extreme rare-axis weights."""
    masks = np.stack([item["mask"] for item in examples], axis=0).astype(np.float64)
    positive = masks.sum(axis=0)
    negative = len(examples) - positive
    ratio = negative / np.maximum(positive, 1.0)
    return torch.tensor(np.clip(ratio, 1.0, 4.0), dtype=torch.float32)


def balanced_sampling_weights(
    examples: list[dict], max_weight: float
) -> tuple[torch.Tensor, list[float]]:
    """Mildly oversample examples containing rare explicit attributes."""
    masks = np.stack([item["mask"] for item in examples], axis=0).astype(np.float64)
    counts = masks.sum(axis=0)
    maximum = max(float(counts.max()), 1.0)
    axis_weights = np.sqrt(maximum / np.maximum(counts, 1.0))
    axis_weights = np.clip(axis_weights, 1.0, float(max_weight))
    sample_weights = []
    for mask in masks:
        active = axis_weights[mask > 0.5]
        sample_weights.append(float(active.max()) if len(active) else 1.0)
    sample_weights = np.asarray(sample_weights, dtype=np.float64)
    sample_weights /= max(float(sample_weights.mean()), 1e-8)
    return torch.tensor(sample_weights, dtype=torch.double), axis_weights.tolist()


def compute_loss(
    level_logits: torch.Tensor,
    mask_logits: torch.Tensor,
    levels: torch.Tensor,
    mask: torch.Tensor,
    weak: torch.Tensor,
    signature_id: torch.Tensor,
    class_weights: torch.Tensor,
    mask_positive_weights: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    valid = mask > 0.5
    safe_levels = levels.clamp_min(0)
    log_probability = F.log_softmax(level_logits, dim=-1)
    nll = -torch.gather(
        log_probability, dim=-1, index=safe_levels.unsqueeze(-1)
    ).squeeze(-1)
    axis_index = torch.arange(len(ATTRIBUTE_NAMES), device=levels.device)[None, :]
    sample_weight = class_weights[axis_index, safe_levels]
    provenance_weight = torch.where(
        weak > 0.5,
        torch.full_like(weak, float(args.weak_label_weight)),
        torch.ones_like(weak),
    )
    level_weight = valid.float() * sample_weight * provenance_weight
    level_loss = (nll * level_weight).sum() / level_weight.sum().clamp_min(1.0)

    probability = torch.softmax(level_logits, dim=-1)
    level_axis = torch.arange(3, device=levels.device, dtype=torch.float32)
    expected = (probability * level_axis).sum(dim=-1) / 2.0
    target = safe_levels.float() / 2.0
    # Directly optimize the same ordinal distance used by the soft-MAE report.
    # Cross-entropy still supplies class separation, while this term makes a
    # low<->high reversal cost more than an adjacent-level error.
    ordinal = torch.abs(expected - target)
    ordinal_loss = (ordinal * valid.float()).sum() / valid.float().sum().clamp_min(1.0)

    mask_loss = F.binary_cross_entropy_with_logits(
        mask_logits,
        mask,
        pos_weight=mask_positive_weights,
    )
    semantic_representation = torch.cat(
        [torch.sigmoid(mask_logits), probability.flatten(start_dim=1)], dim=-1
    )
    consistency_terms = []
    for value in torch.unique(signature_id):
        selected = semantic_representation[signature_id == value]
        if selected.shape[0] > 1:
            centroid = selected.mean(dim=0, keepdim=True)
            consistency_terms.append(F.mse_loss(selected, centroid.expand_as(selected)))
    consistency_loss = (
        torch.stack(consistency_terms).mean()
        if consistency_terms else semantic_representation.sum() * 0.0
    )
    total = (
        level_loss
        + float(args.mask_loss_weight) * mask_loss
        + float(args.ordinal_loss_weight) * ordinal_loss
        + float(args.paraphrase_consistency_weight) * consistency_loss
    )
    return total, {
        "level_loss": float(level_loss.detach().cpu()),
        "mask_bce": float(mask_loss.detach().cpu()),
        "ordinal_loss": float(ordinal_loss.detach().cpu()),
        "paraphrase_consistency": float(consistency_loss.detach().cpu()),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    majority_levels: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    all_truth = []
    all_mask = []
    all_probability = []
    all_mask_probability = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        level_logits, mask_logits = model(input_ids, attention_mask)
        all_truth.append(batch["levels"].cpu())
        all_mask.append(batch["mask"].cpu())
        all_probability.append(torch.softmax(level_logits, dim=-1).cpu())
        all_mask_probability.append(torch.sigmoid(mask_logits).cpu())

    truth = torch.cat(all_truth)
    mask = torch.cat(all_mask) > 0.5
    probability = torch.cat(all_probability)
    mask_probability = torch.cat(all_mask_probability)
    predicted_mask = mask_probability >= 0.5
    predicted_level = probability.argmax(dim=-1)
    safe_truth = truth.clamp_min(0)
    specified_count = mask.sum().clamp_min(1)

    level_accuracy = ((predicted_level == safe_truth) & mask).sum() / specified_count
    expected_level = (
        probability * torch.arange(3, dtype=torch.float32)[None, None, :]
    ).sum(dim=-1)
    soft_mae = (
        torch.abs(expected_level - safe_truth.float()) * mask.float()
    ).sum() / specified_count
    soft_mae_normalized = soft_mae / 2.0

    majority = majority_levels[None, :].expand_as(safe_truth)
    majority_accuracy = ((majority == safe_truth) & mask).sum() / specified_count

    tp = (predicted_mask & mask).sum(dim=0).float()
    fp = (predicted_mask & ~mask).sum(dim=0).float()
    fn = (~predicted_mask & mask).sum(dim=0).float()
    f1_axis = 2.0 * tp / (2.0 * tp + fp + fn).clamp_min(1.0)
    active_axes = mask.sum(dim=0) > 0
    macro_f1 = f1_axis[active_axes].mean() if active_axes.any() else torch.tensor(0.0)
    micro_f1 = 2.0 * tp.sum() / (2.0 * tp.sum() + fp.sum() + fn.sum()).clamp_min(1.0)

    joint_ok = torch.all(
        (predicted_mask == mask) & (~mask | (predicted_level == safe_truth)),
        dim=1,
    ).float().mean()

    source_mask = mask.clone()
    source_mask[:, len(SOURCE_ATTRIBUTE_INDICES):] = False
    source_count = source_mask.sum().clamp_min(1)
    source_accuracy = (
        ((predicted_level == safe_truth) & source_mask).sum() / source_count
    )

    metrics = {
        "specified_level_accuracy": float(level_accuracy),
        "specified_soft_ordinal_mae": float(soft_mae),
        "specified_soft_ordinal_mae_normalized": float(soft_mae_normalized),
        "majority_level_accuracy": float(majority_accuracy),
        "mask_macro_f1": float(macro_f1),
        "mask_micro_f1": float(micro_f1),
        "semantic_exact_match_rate": float(joint_ok),
        "source_attribute_level_accuracy": float(source_accuracy),
        "specified_attribute_count": int(specified_count),
    }
    for index, name in enumerate(ATTRIBUTE_NAMES):
        if mask[:, index].any():
            count = mask[:, index].sum().clamp_min(1)
            accuracy = (
                (predicted_level[:, index] == safe_truth[:, index])
                & mask[:, index]
            ).sum() / count
            metrics[f"{name}_level_accuracy"] = float(accuracy)
            metrics[f"{name}_mask_f1"] = float(f1_axis[index])
    return metrics


def main() -> None:
    args = parse_args()
    if args.learning_rate <= 0.0 or args.encoder_learning_rate <= 0.0:
        raise ValueError("Learning rates must be positive.")
    if args.encoder_trainable_layers < -1:
        raise ValueError("--encoder-trainable-layers must be -1 or non-negative.")
    if args.paraphrase_consistency_weight < 0.0:
        raise ValueError("--paraphrase-consistency-weight must be non-negative.")
    set_seed(args.seed)
    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)

    train_frame = load_split(args.dataset_root, "train")
    val_frame = load_split(args.dataset_root, "val")
    train_examples = frame_to_examples(train_frame)
    val_examples = frame_to_examples(val_frame)
    if len(train_examples) != args.expected_train_examples:
        raise ValueError(
            f"Expected {args.expected_train_examples} Train examples, got {len(train_examples)}."
        )
    if len(val_examples) != args.expected_val_examples:
        raise ValueError(
            f"Expected {args.expected_val_examples} Validation examples, got {len(val_examples)}."
        )
    train_materials = {
        value for value in train_frame["material_id"].astype(int) if value >= 0
    }
    val_materials = {
        value for value in val_frame["material_id"].astype(int) if value >= 0
    }
    if train_materials & val_materials:
        raise ValueError("Train/Validation material leakage detected.")

    tokenizer, encoder, resolved_encoder_source = load_transformer_components(
        args.sentence_model
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_dataset = PromptSemanticDataset(train_examples, tokenizer, args.max_length)
    sampling_axis_weights = [1.0] * len(ATTRIBUTE_NAMES)
    sampler = None
    if args.balanced_attribute_sampling:
        sampling_weights, sampling_axis_weights = balanced_sampling_weights(
            train_examples, args.max_sampling_weight
        )
        sampler = WeightedRandomSampler(
            weights=sampling_weights,
            num_samples=len(train_dataset),
            replacement=True,
            generator=generator,
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        generator=(generator if sampler is None else None),
        num_workers=0,
    )
    val_loader = DataLoader(
        PromptSemanticDataset(val_examples, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TokenAttributeCrossAttentionReasoner(
        encoder=encoder,
        attention_heads=args.attention_heads,
        max_length=args.max_length,
        encoder_trainable_layers=args.encoder_trainable_layers,
    ).to(device)
    decoder_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and not name.startswith("encoder.")
    ]
    encoder_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and name.startswith("encoder.")
    ]
    optimizer_groups = [
        {"params": decoder_parameters, "lr": args.learning_rate},
    ]
    if encoder_parameters:
        optimizer_groups.append(
            {"params": encoder_parameters, "lr": args.encoder_learning_rate}
        )
    optimizer = AdamW(optimizer_groups, weight_decay=args.weight_decay)
    epochs = 1 if args.smoke else args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    class_weights = class_weights_from_examples(train_examples).to(device)
    mask_positive_weights = mask_positive_weights_from_examples(train_examples).to(device)
    majority_levels = majority_levels_from_examples(train_examples)

    started = time.time()
    history = []
    best_score = float("inf")
    best_epoch = -1
    wait = 0
    checkpoint_path = output / "best_prompt_semantic_reasoner.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        batch_rows = []
        for batch_index, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            levels = batch["levels"].to(device)
            mask = batch["mask"].to(device)
            weak = batch["weak"].to(device)
            signature_id = batch["signature_id"].to(device)
            level_logits, mask_logits = model(input_ids, attention_mask)
            loss, parts = compute_loss(
                level_logits,
                mask_logits,
                levels,
                mask,
                weak,
                signature_id,
                class_weights,
                mask_positive_weights,
                args,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batch_rows.append({"total": float(loss.detach().cpu()), **parts})
            if args.smoke and batch_index >= 1:
                break
        scheduler.step()

        validation = evaluate(model, val_loader, device, majority_levels)
        selection_score = (
            validation["specified_soft_ordinal_mae_normalized"]
            + 0.25 * (1.0 - validation["mask_macro_f1"])
        )
        row = {
            "epoch": epoch,
            "selection_score": float(selection_score),
            "train_total": float(np.mean([item["total"] for item in batch_rows])),
            "train_level_loss": float(np.mean([item["level_loss"] for item in batch_rows])),
            "train_mask_bce": float(np.mean([item["mask_bce"] for item in batch_rows])),
            "train_ordinal_loss": float(np.mean([item["ordinal_loss"] for item in batch_rows])),
            "train_paraphrase_consistency": float(
                np.mean([item["paraphrase_consistency"] for item in batch_rows])
            ),
            **{f"val_{key}": value for key, value in validation.items()},
        }
        history.append(row)
        pd.DataFrame(history).to_csv(
            output / "training_history.csv", index=False, encoding="utf-8-sig"
        )
        print(json.dumps(row, ensure_ascii=False))

        if selection_score < best_score - 1e-6:
            best_score = float(selection_score)
            best_epoch = epoch
            wait = 0
            torch.save({
                "model_name": "Token-Level Prompt-Aware Material Semantic Reasoner",
                "model_state_dict": checkpoint_state_dict(model),
                "model_config": model.config_dict(),
                "sentence_model": args.sentence_model,
                "resolved_encoder_source": resolved_encoder_source,
                "encoder_frozen": model.encoder_trainable_layers == 0,
                "encoder_total_layers": model.encoder_total_layers,
                "encoder_trainable_layers": model.encoder_trainable_layers,
                "decoder_learning_rate": float(args.learning_rate),
                "encoder_learning_rate": float(args.encoder_learning_rate),
                "balanced_attribute_sampling": bool(
                    args.balanced_attribute_sampling
                ),
                "ordinal_distance_loss": "absolute_expected_level_distance",
                "ordinal_loss_weight": float(args.ordinal_loss_weight),
                "paraphrase_consistency_weight": float(
                    args.paraphrase_consistency_weight
                ),
                "attribute_names": ATTRIBUTE_NAMES,
                "epoch": epoch,
                "validation": validation,
                "test_used": False,
            }, checkpoint_path)
        else:
            wait += 1
        if not args.smoke and wait >= args.patience:
            print("Early stopping.")
            break

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    load_decoder_state_dict(model, checkpoint["model_state_dict"])
    best_validation = evaluate(model, val_loader, device, majority_levels)

    summary = {
        "completed": True,
        "smoke": bool(args.smoke),
        "model": "Token-Level Prompt-Aware Material Semantic Reasoner",
        "encoder": args.sentence_model,
        "token_level_encoder": True,
        "attribute_cross_attention": True,
        "encoder_frozen": model.encoder_trainable_layers == 0,
        "encoder_total_layers": model.encoder_total_layers,
        "encoder_trainable_layers": model.encoder_trainable_layers,
        "decoder_learning_rate": float(args.learning_rate),
        "encoder_learning_rate": float(args.encoder_learning_rate),
        "trainable_encoder_parameter_count": int(
            sum(parameter.numel() for parameter in encoder_parameters)
        ),
        "trainable_decoder_parameter_count": int(
            sum(parameter.numel() for parameter in decoder_parameters)
        ),
        "attention_heads": int(args.attention_heads),
        "max_length": int(args.max_length),
        "task": "English material prompt -> specified-attribute mask + 8D ordinal material semantics",
        "attribute_names": ATTRIBUTE_NAMES,
        "runtime_action_used_by_language_reasoner": False,
        "runtime_action_reserved_for_downstream_generator": True,
        "train_materials": len(train_materials),
        "val_materials": len(val_materials),
        "train_examples": len(train_examples),
        "masked_micro_training_enabled": True,
        "controlled_language_augmentation_enabled": True,
        "contrastive_language_training_enabled": True,
        "language_only_contrastive_examples": int(
            train_frame.get("language_only_prompt", pd.Series(dtype=object))
            .astype(str)
            .str.lower()
            .isin(["true", "1"])
            .sum()
        ),
        "balanced_attribute_sampling_enabled": bool(
            args.balanced_attribute_sampling
        ),
        "balanced_sampling_axis_weights": [
            float(value) for value in sampling_axis_weights
        ],
        "ordinal_distance_loss": "absolute_expected_level_distance",
        "ordinal_loss_weight": float(args.ordinal_loss_weight),
        "paraphrase_consistency_weight": float(
            args.paraphrase_consistency_weight
        ),
        "mask_positive_weights": [
            float(value) for value in mask_positive_weights.detach().cpu().tolist()
        ],
        "val_examples": len(val_examples),
        "test_used": False,
        "best_epoch": best_epoch,
        "best_validation_selection_score": best_score,
        "best_validation": best_validation,
        "best_checkpoint": str(checkpoint_path),
        "elapsed_hours": (time.time() - started) / 3600.0,
        "decision_rule": (
            "Proceed only when specified-level accuracy exceeds the Train-majority baseline, "
            "mask Macro-F1 is at least 0.80, and normalized soft ordinal MAE is at most 0.20. "
            "Test remains untouched."
        ),
    }
    (output / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n===== Token-Level Prompt-Aware Material Semantic Reasoner Complete =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
