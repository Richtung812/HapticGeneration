# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader

from src_clean.models.generator import (
    SHGConfig,
    SemanticHapticGeneratorV1,
)

from src_clean.data.dataset import SENS3MultimodalDataset

from src_clean.models.codec_base import (
    ACTION_TO_ID,
    ID_TO_ACTION,
    TriFHapCodec,
    TriFHapCodecConfig,
    action_reconstruction_loss,
)


ACTION_ORDER = [
    "press",
    "tap",
    "slide",
]


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Semantic Haptic Generator V1 Stage-2: "
            "Action-observable semantics + Action + Control -> "
            "Latents -> Frozen V4.2 Decoder -> Haptic Signal."
        )
    )

    p.add_argument(
        "--semantic-root",
        type=Path,
        required=True,
    )
    p.add_argument(
        "--manifest",
        type=Path,
        required=True,
    )
    p.add_argument(
        "--signal-root",
        type=Path,
        required=True,
    )
    p.add_argument(
        "--signal-normalization",
        type=Path,
        required=True,
    )
    p.add_argument(
        "--latent-root",
        type=Path,
        required=True,
    )
    p.add_argument(
        "--latent-normalization",
        type=Path,
        required=True,
    )
    p.add_argument(
        "--stage1-checkpoint",
        type=Path,
        required=True,
    )
    p.add_argument(
        "--codec-checkpoint",
        type=Path,
        required=True,
    )
    p.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    p.add_argument(
        "--epochs",
        type=int,
        default=100,
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=12,
    )
    p.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
    )
    p.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )
    p.add_argument(
        "--latent-weight",
        type=float,
        default=0.50,
    )
    p.add_argument(
        "--signal-weight",
        type=float,
        default=1.00,
    )
    p.add_argument(
        "--signal-ramp-epochs",
        type=int,
        default=10,
    )
    p.add_argument(
        "--patience",
        type=int,
        default=20,
    )
    p.add_argument(
        "--grad-clip",
        type=float,
        default=5.0,
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )
    p.add_argument(
        "--seed",
        type=int,
        default=2026,
    )
    p.add_argument(
        "--smoke",
        action="store_true",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
    )

    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_torch_load(
    path: Path,
    device: torch.device,
):
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location=device,
        )


def parse_vector(
    value: str,
) -> np.ndarray:
    result = np.asarray(
        json.loads(value),
        dtype=np.float32,
    )

    if result.shape != (10,):
        raise ValueError(
            f"Expected semantic vector [10], got {result.shape}"
        )

    return result


def load_latent_stats(
    path: Path,
):
    with np.load(
        path,
        allow_pickle=False,
    ) as data:
        required = [
            "z_material_mean",
            "z_material_std",
            "z_low_mean",
            "z_low_std",
            "z_high_mean",
            "z_high_std",
        ]

        missing = [
            key
            for key in required
            if key not in data.files
        ]

        if missing:
            raise KeyError(
                f"Missing latent stats: {missing}"
            )

        return {
            key: np.asarray(
                data[key],
                dtype=np.float32,
            )
            for key in required
        }


class SemanticSignalDataset(Dataset):
    def __init__(
        self,
        split: str,
        semantic_root: Path,
        manifest: Path,
        signal_root: Path,
        signal_normalization: Path,
        latent_root: Path,
        latent_stats,
    ):
        self.split = split

        self.signal_dataset = (
            SENS3MultimodalDataset(
                manifest_csv=manifest,
                signal_root=signal_root,
                normalization_json=signal_normalization,
                split=split,
                use_text_augmentation=False,
            )
        )

        semantic = pd.read_csv(
            semantic_root
            / f"{split}_haptic_semantic_manifest_v1.csv"
        )

        latent = np.load(
            latent_root
            / f"{split}_latent_factors_v1.npz",
            allow_pickle=False,
        )

        signal_ids = (
            self.signal_dataset.data[
                "sample_id"
            ]
            .astype(str)
            .to_numpy()
        )

        semantic_ids = (
            semantic[
                "sample_id"
            ]
            .astype(str)
            .to_numpy()
        )

        latent_ids = latent[
            "sample_id"
        ].astype(str)

        if not np.array_equal(
            signal_ids,
            semantic_ids,
        ):
            raise ValueError(
                f"{split}: signal/semantic sample_id mismatch."
            )

        if not np.array_equal(
            signal_ids,
            latent_ids,
        ):
            raise ValueError(
                f"{split}: signal/latent sample_id mismatch."
            )

        self.sample_id = latent_ids

        self.material_id = latent[
            "material_id"
        ].astype(np.int64)

        self.action_id = latent[
            "action_id"
        ].astype(np.int64)

        self.semantic = np.stack(
            [
                parse_vector(value)
                for value in semantic[
                    "observable_semantic_vector_10d_json"
                ]
            ],
            axis=0,
        ).astype(np.float32)

        self.control = latent[
            "control"
        ].astype(np.float32)

        self.control_mask = latent[
            "control_mask"
        ].astype(np.float32)

        self.raw = {}

        self.normalized = {}

        for key in [
            "z_material",
            "z_low",
            "z_high",
        ]:
            raw = latent[
                key
            ].astype(np.float32)

            normalized = np.empty_like(
                raw,
                dtype=np.float32,
            )

            for action_value in range(3):
                selected = (
                    self.action_id
                    == action_value
                )

                normalized[selected] = (
                    raw[selected]
                    - latent_stats[
                        f"{key}_mean"
                    ][action_value]
                ) / latent_stats[
                    f"{key}_std"
                ][action_value]

            self.raw[key] = raw
            self.normalized[
                key
            ] = normalized

        counts = np.bincount(
            self.action_id,
            minlength=3,
        ).astype(np.float64)

        total = float(
            len(self.action_id)
        )

        self.sample_weight = np.asarray(
            [
                total
                / (
                    3.0
                    * counts[action_value]
                )
                for action_value
                in self.action_id
            ],
            dtype=np.float32,
        )

        self.action_counts = {
            ID_TO_ACTION[index]: int(
                counts[index]
            )
            for index in range(3)
        }

    def __len__(self):
        return len(
            self.sample_id
        )

    def __getitem__(
        self,
        index,
    ):
        signal_item = self.signal_dataset[
            index
        ]

        if (
            str(
                signal_item[
                    "sample_id"
                ]
            )
            != str(
                self.sample_id[
                    index
                ]
            )
        ):
            raise RuntimeError(
                "Runtime sample alignment mismatch."
            )

        return {
            "sample_id": str(
                self.sample_id[
                    index
                ]
            ),
            "material_id": torch.tensor(
                self.material_id[
                    index
                ],
                dtype=torch.long,
            ),
            "action_id": torch.tensor(
                self.action_id[
                    index
                ],
                dtype=torch.long,
            ),
            "semantic": torch.from_numpy(
                self.semantic[
                    index
                ]
            ),
            "control": torch.from_numpy(
                self.control[
                    index
                ]
            ),
            "control_mask": torch.from_numpy(
                self.control_mask[
                    index
                ]
            ),
            "signal": signal_item[
                "signal"
            ],
            "time_mask": signal_item[
                "time_mask"
            ],
            "channel_mask": signal_item[
                "channel_mask"
            ],
            "z_material": torch.from_numpy(
                self.normalized[
                    "z_material"
                ][index]
            ),
            "z_low": torch.from_numpy(
                self.normalized[
                    "z_low"
                ][index]
            ),
            "z_high": torch.from_numpy(
                self.normalized[
                    "z_high"
                ][index]
            ),
            "z_material_raw": torch.from_numpy(
                self.raw[
                    "z_material"
                ][index]
            ),
            "z_low_raw": torch.from_numpy(
                self.raw[
                    "z_low"
                ][index]
            ),
            "z_high_raw": torch.from_numpy(
                self.raw[
                    "z_high"
                ][index]
            ),
            "sample_weight": torch.tensor(
                self.sample_weight[
                    index
                ],
                dtype=torch.float32,
            ),
        }


def move_batch(
    batch,
    device,
):
    output = dict(
        batch
    )

    for key in [
        "material_id",
        "action_id",
        "semantic",
        "control",
        "control_mask",
        "signal",
        "time_mask",
        "channel_mask",
        "z_material",
        "z_low",
        "z_high",
        "z_material_raw",
        "z_low_raw",
        "z_high_raw",
        "sample_weight",
    ]:
        output[
            key
        ] = batch[
            key
        ].to(
            device,
            non_blocking=True,
        )

    return output


def load_generator(
    checkpoint_path: Path,
    device: torch.device,
):
    checkpoint = safe_torch_load(
        checkpoint_path,
        device,
    )

    config = SHGConfig.from_dict(
        checkpoint[
            "model_config"
        ]
    )

    model = (
        SemanticHapticGeneratorV1(
            config
        )
        .to(
            device
        )
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True,
    )

    return (
        model,
        checkpoint,
    )


def load_codec(
    checkpoint_path: Path,
    device: torch.device,
):
    checkpoint = safe_torch_load(
        checkpoint_path,
        device,
    )

    config = (
        TriFHapCodecConfig.from_dict(
            checkpoint[
                "model_config"
            ]
        )
    )

    codec = TriFHapCodec(
        config
    ).to(
        device
    )

    codec.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True,
    )

    codec.eval()

    for parameter in codec.parameters():
        parameter.requires_grad = False

    return (
        codec,
        checkpoint,
    )


def per_sample_smooth_l1(
    prediction,
    target,
):
    loss = F.smooth_l1_loss(
        prediction,
        target,
        reduction="none",
    )

    return loss.flatten(
        start_dim=1
    ).mean(
        dim=1
    )


def latent_loss_per_sample(
    prediction,
    batch,
):
    material = per_sample_smooth_l1(
        prediction[
            "z_material"
        ],
        batch[
            "z_material"
        ],
    )

    low = per_sample_smooth_l1(
        prediction[
            "z_low"
        ],
        batch[
            "z_low"
        ],
    )

    high = per_sample_smooth_l1(
        prediction[
            "z_high"
        ],
        batch[
            "z_high"
        ],
    )

    return {
        "material": material,
        "low": low,
        "high": high,
        "total": (
            material
            + low
            + high
        ),
    }


def weighted_mean(
    value,
    weight,
):
    return (
        value
        * weight
    ).sum() / weight.sum().clamp_min(
        1e-8
    )


def denormalize_prediction(
    prediction,
    action_id,
    stats,
):
    output = {}

    for key in [
        "z_material",
        "z_low",
        "z_high",
    ]:
        mean = torch.as_tensor(
            stats[
                f"{key}_mean"
            ],
            device=prediction[
                key
            ].device,
            dtype=prediction[
                key
            ].dtype,
        )

        std = torch.as_tensor(
            stats[
                f"{key}_std"
            ],
            device=prediction[
                key
            ].device,
            dtype=prediction[
                key
            ].dtype,
        )

        output[
            key
        ] = (
            prediction[
                key
            ]
            * std[
                action_id
            ]
            + mean[
                action_id
            ]
        )

    return output


def decode_and_loss(
    codec,
    prediction_raw,
    batch,
):
    batch_size = batch[
        "action_id"
    ].shape[
        0
    ]

    signal_total = batch[
        "signal"
    ].new_zeros(
        batch_size
    )

    signal_mae = batch[
        "signal"
    ].new_zeros(
        batch_size
    )

    for action in ACTION_ORDER:
        action_value = ACTION_TO_ID[
            action
        ]

        selected = (
            batch[
                "action_id"
            ]
            == action_value
        )

        if not bool(
            selected.any()
        ):
            continue

        factors = {
            "z_material": prediction_raw[
                "z_material"
            ][selected],
            "z_low": prediction_raw[
                "z_low"
            ][selected],
            "z_high": prediction_raw[
                "z_high"
            ][selected],
        }

        reconstruction = codec.decode_action(
            action,
            factors,
            batch[
                "time_mask"
            ][selected],
            batch[
                "channel_mask"
            ][selected],
        )

        losses = action_reconstruction_loss(
            action,
            reconstruction,
            batch[
                "signal"
            ][selected],
        )

        signal_total[
            selected
        ] = losses[
            "total_per_sample"
        ].to(
            signal_total.dtype
        )

        signal_mae[
            selected
        ] = losses[
            "mae_per_sample"
        ].to(
            signal_mae.dtype
        )

    return (
        signal_total,
        signal_mae,
    )


def build_train_semantic_means(
    dataset: SemanticSignalDataset,
):
    result = {}

    for action_value in range(3):
        selected = (
            dataset.action_id
            == action_value
        )

        result[
            action_value
        ] = dataset.semantic[
            selected
        ].mean(
            axis=0
        ).astype(
            np.float32
        )

    return result


def semantic_condition(
    condition,
    batch,
    train_semantic_means,
):
    semantic = batch[
        "semantic"
    ]

    if condition == "full":
        return semantic

    if condition == "zero":
        return torch.zeros_like(
            semantic
        )

    if condition == "action_mean":
        output = torch.zeros_like(
            semantic
        )

        for action_value in range(
            3
        ):
            selected = (
                batch[
                    "action_id"
                ]
                == action_value
            )

            if not bool(
                selected.any()
            ):
                continue

            mean = torch.as_tensor(
                train_semantic_means[
                    action_value
                ],
                device=semantic.device,
                dtype=semantic.dtype,
            )

            output[
                selected
            ] = mean

        return output

    if condition == (
        "wrong_material"
    ):
        output = semantic.clone()

        # Strict material-level semantic mismatch.
        # For each action, every material receives another material's semantic vector.
        for action_value in range(
            3
        ):
            action_selected = (
                batch[
                    "action_id"
                ]
                == action_value
            )

            if not bool(
                action_selected.any()
            ):
                continue

            material_values = torch.unique(
                batch[
                    "material_id"
                ][action_selected]
            )

            if material_values.numel() <= 1:
                continue

            material_values, _ = torch.sort(
                material_values
            )

            shifted = torch.roll(
                material_values,
                shifts=-1,
            )

            for source_material, target_material in zip(
                material_values,
                shifted,
            ):
                source_selected = (
                    action_selected
                    & (
                        batch[
                            "material_id"
                        ]
                        == source_material
                    )
                )

                donor_selected = (
                    action_selected
                    & (
                        batch[
                            "material_id"
                        ]
                        == target_material
                    )
                )

                donor_indices = torch.nonzero(
                    donor_selected,
                    as_tuple=False,
                ).flatten()

                if donor_indices.numel() == 0:
                    continue

                donor_semantic = semantic[
                    donor_indices[
                        0
                    ]
                ]

                output[
                    source_selected
                ] = donor_semantic

        return output

    raise KeyError(
        condition
    )


@torch.no_grad()
def evaluate_codec_reference(
    codec,
    loader,
    device,
):
    total_by_action = {
        action: []
        for action in ACTION_ORDER
    }

    mae_by_action = {
        action: []
        for action in ACTION_ORDER
    }

    for batch in loader:
        batch = move_batch(
            batch,
            device,
        )

        for action in ACTION_ORDER:
            action_value = ACTION_TO_ID[
                action
            ]

            selected = (
                batch[
                    "action_id"
                ]
                == action_value
            )

            if not bool(
                selected.any()
            ):
                continue

            factors = {
                "z_material": batch[
                    "z_material_raw"
                ][selected],
                "z_low": batch[
                    "z_low_raw"
                ][selected],
                "z_high": batch[
                    "z_high_raw"
                ][selected],
            }

            reconstruction = codec.decode_action(
                action,
                factors,
                batch[
                    "time_mask"
                ][selected],
                batch[
                    "channel_mask"
                ][selected],
            )

            losses = action_reconstruction_loss(
                action,
                reconstruction,
                batch[
                    "signal"
                ][selected],
            )

            total_by_action[
                action
            ].extend(
                losses[
                    "total_per_sample"
                ]
                .detach()
                .float()
                .cpu()
                .tolist()
            )

            mae_by_action[
                action
            ].extend(
                losses[
                    "mae_per_sample"
                ]
                .detach()
                .float()
                .cpu()
                .tolist()
            )

    result = {}

    for action in ACTION_ORDER:
        result[
            f"{action}_signal_total"
        ] = float(
            np.mean(
                total_by_action[
                    action
                ]
            )
        )

        result[
            f"{action}_signal_mae"
        ] = float(
            np.mean(
                mae_by_action[
                    action
                ]
            )
        )

    result[
        "macro_signal_total"
    ] = float(
        np.mean(
            [
                result[
                    f"{action}_signal_total"
                ]
                for action in ACTION_ORDER
            ]
        )
    )

    result[
        "macro_signal_mae"
    ] = float(
        np.mean(
            [
                result[
                    f"{action}_signal_mae"
                ]
                for action in ACTION_ORDER
            ]
        )
    )

    return result


@torch.no_grad()
def evaluate_generator(
    generator,
    codec,
    loader,
    latent_stats,
    device,
    train_semantic_means,
    condition="full",
):
    generator.eval()
    codec.eval()

    signal_total_by_action = {
        action: []
        for action in ACTION_ORDER
    }

    signal_mae_by_action = {
        action: []
        for action in ACTION_ORDER
    }

    latent_by_action = {
        action: []
        for action in ACTION_ORDER
    }

    for batch in loader:
        batch = move_batch(
            batch,
            device,
        )

        semantic_input = semantic_condition(
            condition,
            batch,
            train_semantic_means,
        )

        prediction = generator(
            semantic_input,
            batch[
                "action_id"
            ],
            batch[
                "control"
            ],
            batch[
                "control_mask"
            ],
        )

        latent_losses = latent_loss_per_sample(
            prediction,
            batch,
        )

        prediction_raw = denormalize_prediction(
            prediction,
            batch[
                "action_id"
            ],
            latent_stats,
        )

        (
            signal_total,
            signal_mae,
        ) = decode_and_loss(
            codec,
            prediction_raw,
            batch,
        )

        for action in ACTION_ORDER:
            action_value = ACTION_TO_ID[
                action
            ]

            selected = (
                batch[
                    "action_id"
                ]
                == action_value
            )

            if not bool(
                selected.any()
            ):
                continue

            signal_total_by_action[
                action
            ].extend(
                signal_total[
                    selected
                ]
                .detach()
                .float()
                .cpu()
                .tolist()
            )

            signal_mae_by_action[
                action
            ].extend(
                signal_mae[
                    selected
                ]
                .detach()
                .float()
                .cpu()
                .tolist()
            )

            latent_by_action[
                action
            ].extend(
                latent_losses[
                    "total"
                ][selected]
                .detach()
                .float()
                .cpu()
                .tolist()
            )

    result = {}

    for action in ACTION_ORDER:
        result[
            f"{action}_signal_total"
        ] = float(
            np.mean(
                signal_total_by_action[
                    action
                ]
            )
        )

        result[
            f"{action}_signal_mae"
        ] = float(
            np.mean(
                signal_mae_by_action[
                    action
                ]
            )
        )

        result[
            f"{action}_latent_loss"
        ] = float(
            np.mean(
                latent_by_action[
                    action
                ]
            )
        )

    result[
        "macro_signal_total"
    ] = float(
        np.mean(
            [
                result[
                    f"{action}_signal_total"
                ]
                for action in ACTION_ORDER
            ]
        )
    )

    result[
        "macro_signal_mae"
    ] = float(
        np.mean(
            [
                result[
                    f"{action}_signal_mae"
                ]
                for action in ACTION_ORDER
            ]
        )
    )

    result[
        "macro_latent_loss"
    ] = float(
        np.mean(
            [
                result[
                    f"{action}_latent_loss"
                ]
                for action in ACTION_ORDER
            ]
        )
    )

    return result


def save_plots(
    history,
    output,
    codec_reference,
):
    frame = pd.DataFrame(
        history
    )

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        frame["epoch"],
        frame["train_total_loss"],
        label="Train total",
    )

    plt.plot(
        frame["epoch"],
        frame["val_macro_signal_total"],
        label="Val macro signal loss",
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Loss"
    )

    plt.title(
        "Semantic Haptic Generator V1 Stage-2"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output
        / "stage2_training_curve.png",
        dpi=180,
    )

    plt.close()

    plt.figure(
        figsize=(8, 5)
    )

    for action in ACTION_ORDER:
        plt.plot(
            frame["epoch"],
            frame[
                f"val_{action}_signal_mae"
            ],
            label=action.capitalize(),
        )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Normalized signal MAE"
    )

    plt.title(
        "Signal MAE by action"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output
        / "validation_signal_mae_by_action.png",
        dpi=180,
    )

    plt.close()

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        frame["epoch"],
        frame[
            "val_macro_signal_mae"
        ],
        label="Semantic Generator",
    )

    plt.axhline(
        codec_reference[
            "macro_signal_mae"
        ],
        linestyle="--",
        label=(
            "Encoder-latent reconstruction reference"
        ),
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Macro signal MAE"
    )

    plt.title(
        "Semantic Generator vs Codec Reference"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output
        / "semantic_generator_vs_codec_reference.png",
        dpi=180,
    )

    plt.close()


def main():
    args = parse_args()
    set_seed(
        args.seed
    )

    output = args.output.resolve()

    if output.exists():
        if args.overwrite:
            shutil.rmtree(
                output
            )
        else:
            raise FileExistsError(
                output
            )

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    latent_stats = load_latent_stats(
        args.latent_normalization.resolve()
    )

    train_dataset = SemanticSignalDataset(
        split="train",
        semantic_root=args.semantic_root,
        manifest=args.manifest,
        signal_root=args.signal_root,
        signal_normalization=args.signal_normalization,
        latent_root=args.latent_root,
        latent_stats=latent_stats,
    )

    val_dataset = SemanticSignalDataset(
        split="val",
        semantic_root=args.semantic_root,
        manifest=args.manifest,
        signal_root=args.signal_root,
        signal_normalization=args.signal_normalization,
        latent_root=args.latent_root,
        latent_stats=latent_stats,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    generator, stage1_checkpoint = load_generator(
        args.stage1_checkpoint.resolve(),
        device,
    )

    if stage1_checkpoint.get(
        "semantic_mode",
        None,
    ) != "action_observable":
        raise ValueError(
            "Stage-2 mainline requires the selected "
            "action_observable Stage-1 checkpoint."
        )

    codec, codec_checkpoint = load_codec(
        args.codec_checkpoint.resolve(),
        device,
    )

    train_semantic_means = (
        build_train_semantic_means(
            train_dataset
        )
    )

    codec_reference = (
        evaluate_codec_reference(
            codec,
            val_loader,
            device,
        )
    )

    stage1_full = evaluate_generator(
        generator,
        codec,
        val_loader,
        latent_stats,
        device,
        train_semantic_means,
        condition="full",
    )

    # Pretraining semantic-utilization diagnostic.
    stage1_ablation = {
        condition: evaluate_generator(
            generator,
            codec,
            val_loader,
            latent_stats,
            device,
            train_semantic_means,
            condition=condition,
        )
        for condition in [
            "full",
            "action_mean",
            "wrong_material",
            "zero",
        ]
    }

    (
        output
        / "stage2_pretraining_baselines.json"
    ).write_text(
        json.dumps(
            {
                "codec_reference": codec_reference,
                "stage1_full": stage1_full,
                "stage1_semantic_ablation": stage1_ablation,
                "test_used": False,
                "note": (
                    "Codec reference is not a strict upper bound. "
                    "It is the reconstruction obtained from V4.2 encoder latents."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    optimizer = AdamW(
        generator.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(
            args.epochs,
            1,
        ),
        eta_min=(
            args.learning_rate
            * 0.03
        ),
    )

    best_value = float(
        "inf"
    )

    best_epoch = 0
    wait = 0
    history = []

    checkpoint_path = (
        output
        / "best_semantic_haptic_generator_stage2.pt"
    )

    epochs = (
        1
        if args.smoke
        else args.epochs
    )

    started = time.time()

    for epoch in range(
        1,
        epochs
        + 1,
    ):
        generator.train()
        codec.eval()

        train_values = defaultdict(
            list
        )

        if args.signal_ramp_epochs <= 1:
            current_signal_weight = (
                args.signal_weight
            )
        else:
            progress = min(
                1.0,
                epoch
                / float(
                    args.signal_ramp_epochs
                ),
            )

            current_signal_weight = (
                args.signal_weight
                * (
                    0.10
                    + 0.90
                    * progress
                )
            )

        for batch_index, batch in enumerate(
            train_loader
        ):
            if (
                args.smoke
                and batch_index >= 2
            ):
                break

            batch = move_batch(
                batch,
                device,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            prediction = generator(
                batch[
                    "semantic"
                ],
                batch[
                    "action_id"
                ],
                batch[
                    "control"
                ],
                batch[
                    "control_mask"
                ],
            )

            latent_losses = (
                latent_loss_per_sample(
                    prediction,
                    batch,
                )
            )

            prediction_raw = (
                denormalize_prediction(
                    prediction,
                    batch[
                        "action_id"
                    ],
                    latent_stats,
                )
            )

            (
                signal_total,
                signal_mae,
            ) = decode_and_loss(
                codec,
                prediction_raw,
                batch,
            )

            balanced_latent = weighted_mean(
                latent_losses[
                    "total"
                ],
                batch[
                    "sample_weight"
                ],
            )

            balanced_signal = weighted_mean(
                signal_total,
                batch[
                    "sample_weight"
                ],
            )

            total_loss = (
                args.latent_weight
                * balanced_latent
                + current_signal_weight
                * balanced_signal
            )

            total_loss.backward()

            clip_grad_norm_(
                generator.parameters(),
                args.grad_clip,
            )

            optimizer.step()

            train_values[
                "total"
            ].append(
                float(
                    total_loss
                    .detach()
                    .cpu()
                )
            )

            train_values[
                "latent"
            ].append(
                float(
                    balanced_latent
                    .detach()
                    .cpu()
                )
            )

            train_values[
                "signal"
            ].append(
                float(
                    balanced_signal
                    .detach()
                    .cpu()
                )
            )

            train_values[
                "signal_mae"
            ].append(
                float(
                    weighted_mean(
                        signal_mae,
                        batch[
                            "sample_weight"
                        ],
                    )
                    .detach()
                    .cpu()
                )
            )

        validation = evaluate_generator(
            generator,
            codec,
            val_loader,
            latent_stats,
            device,
            train_semantic_means,
            condition="full",
        )

        scheduler.step()

        row = {
            "epoch": int(
                epoch
            ),
            "learning_rate": float(
                optimizer.param_groups[
                    0
                ]["lr"]
            ),
            "current_signal_weight": float(
                current_signal_weight
            ),
            "train_total_loss": float(
                np.mean(
                    train_values[
                        "total"
                    ]
                )
            ),
            "train_latent_loss": float(
                np.mean(
                    train_values[
                        "latent"
                    ]
                )
            ),
            "train_signal_loss": float(
                np.mean(
                    train_values[
                        "signal"
                    ]
                )
            ),
            "train_signal_mae": float(
                np.mean(
                    train_values[
                        "signal_mae"
                    ]
                )
            ),
        }

        row.update({
            f"val_{key}": value
            for key, value
            in validation.items()
        })

        history.append(
            row
        )

        pd.DataFrame(
            history
        ).to_csv(
            output
            / "training_history.csv",
            index=False,
            encoding="utf-8-sig",
        )

        save_plots(
            history,
            output,
            codec_reference,
        )

        selection = validation[
            "macro_signal_total"
        ]

        if (
            math.isfinite(
                selection
            )
            and selection
            < best_value
            - 1e-6
        ):
            best_value = float(
                selection
            )
            best_epoch = int(
                epoch
            )
            wait = 0

            torch.save(
                {
                    "model_name": (
                        "Semantic Haptic Generator V1 Stage-2"
                    ),
                    "semantic_mode": (
                        "action_observable"
                    ),
                    "model_state_dict": (
                        generator.state_dict()
                    ),
                    "model_config": (
                        generator.config.to_dict()
                    ),
                    "epoch": int(
                        epoch
                    ),
                    "validation": validation,
                    "codec_reference": (
                        codec_reference
                    ),
                    "stage1_full": (
                        stage1_full
                    ),
                    "test_used": False,
                    "codec_frozen": True,
                    "selection_metric": (
                        "val_macro_signal_total"
                    ),
                },
                checkpoint_path,
            )

        else:
            wait += 1

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train={row['train_total_loss']:.4f} | "
            f"val_total={validation['macro_signal_total']:.4f} | "
            f"val_mae={validation['macro_signal_mae']:.4f} | "
            f"P={validation['press_signal_mae']:.4f} | "
            f"T={validation['tap_signal_mae']:.4f} | "
            f"S={validation['slide_signal_mae']:.4f}"
        )

        if (
            not args.smoke
            and wait >= args.patience
        ):
            print(
                "Early stopping."
            )
            break

    if not checkpoint_path.is_file():
        raise RuntimeError(
            "No Stage-2 checkpoint saved."
        )

    best_checkpoint = safe_torch_load(
        checkpoint_path,
        device,
    )

    generator.load_state_dict(
        best_checkpoint[
            "model_state_dict"
        ],
        strict=True,
    )

    # Final semantic-utilization diagnostic on the best validation checkpoint.
    stage2_ablation = {
        condition: evaluate_generator(
            generator,
            codec,
            val_loader,
            latent_stats,
            device,
            train_semantic_means,
            condition=condition,
        )
        for condition in [
            "full",
            "action_mean",
            "wrong_material",
            "zero",
        ]
    }

    full_mae = stage2_ablation[
        "full"
    ][
        "macro_signal_mae"
    ]

    full_total = stage2_ablation[
        "full"
    ][
        "macro_signal_total"
    ]

    ablation_summary = {}

    for condition, metrics in stage2_ablation.items():
        ablation_summary[
            condition
        ] = {
            "macro_signal_total": (
                metrics[
                    "macro_signal_total"
                ]
            ),
            "macro_signal_mae": (
                metrics[
                    "macro_signal_mae"
                ]
            ),
            "delta_total_vs_full": (
                metrics[
                    "macro_signal_total"
                ]
                - full_total
            ),
            "delta_mae_vs_full": (
                metrics[
                    "macro_signal_mae"
                ]
                - full_mae
            ),
            "relative_mae_degradation_percent": float(
                (
                    metrics[
                        "macro_signal_mae"
                    ]
                    - full_mae
                )
                / max(
                    full_mae,
                    1e-12,
                )
                * 100.0
            ),
        }

    (
        output
        / "semantic_condition_ablation.json"
    ).write_text(
        json.dumps(
            {
                "completed": True,
                "test_used": False,
                "ablation": (
                    ablation_summary
                ),
                "interpretation": {
                    "action_mean": (
                        "Removes material-specific semantic variation "
                        "while staying in-distribution."
                    ),
                    "wrong_material": (
                        "Assigns each validation material another material's "
                        "action-observable semantic vector. This is a stricter "
                        "material-level mismatch than random sample shuffling."
                    ),
                    "zero": (
                        "Removes the semantic vector completely; interpret "
                        "together with action_mean because zero may be more OOD."
                    ),
                    "success_rule": (
                        "Full semantics should outperform action_mean and "
                        "wrong_material semantics. This demonstrates functional "
                        "use of material-specific structured semantics."
                    ),
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "completed": True,
        "smoke": bool(
            args.smoke
        ),
        "model": (
            "Semantic Haptic Generator V1 Stage-2"
        ),
        "semantic_mode": (
            "action_observable"
        ),
        "task": (
            "Structured semantics + action + control -> "
            "latent factors -> Frozen V4.2 decoder -> haptic signal"
        ),
        "train_samples": int(
            len(
                train_dataset
            )
        ),
        "val_samples": int(
            len(
                val_dataset
            )
        ),
        "train_action_counts": (
            train_dataset.action_counts
        ),
        "val_action_counts": (
            val_dataset.action_counts
        ),
        "test_used": False,
        "codec_frozen": True,
        "best_epoch": int(
            best_epoch
        ),
        "best_val_macro_signal_total": float(
            best_value
        ),
        "best_validation": (
            best_checkpoint[
                "validation"
            ]
        ),
        "codec_reference": (
            codec_reference
        ),
        "stage1_signal_baseline": (
            stage1_full
        ),
        "stage1_semantic_ablation": (
            stage1_ablation
        ),
        "stage2_semantic_ablation": (
            ablation_summary
        ),
        "best_checkpoint": str(
            checkpoint_path
        ),
        "elapsed_hours": float(
            (
                time.time()
                - started
            )
            / 3600.0
        ),
        "scientific_decision_rule": (
            "Proceed to LLM natural-language-to-semantic reasoning only if "
            "Stage-2 full semantics outperform the MiniLM Stage-2 reference "
            "and material-specific semantic ablations (action_mean / "
            "wrong_material) clearly degrade generation."
        ),
    }

    (
        output
        / "training_summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n===== Semantic Haptic Generator Stage-2 Complete ====="
    )

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
