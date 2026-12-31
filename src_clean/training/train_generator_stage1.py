# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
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


ACTION_NAMES = {
    0: "press",
    1: "tap",
    2: "slide",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train Semantic Haptic Generator V1 Stage-1."
        )
    )

    parser.add_argument(
        "--semantic-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--latent-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--semantic-mode",
        choices=[
            "full_10d",
            "action_observable",
        ],
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=180,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
    )

    parser.add_argument(
        "--grad-clip",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--control-injection",
        choices=["early_fusion", "slide_late_residual"],
        default="early_fusion",
        help=(
            "early_fusion reproduces the existing generator; "
            "slide_late_residual keeps the material base independent of F/S "
            "and injects controls only through a Slide residual."
        ),
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def set_seed(
    seed: int,
):
    random.seed(
        seed
    )
    np.random.seed(
        seed
    )
    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )


def parse_json_vector(
    value: str,
) -> np.ndarray:
    result = np.asarray(
        json.loads(
            value
        ),
        dtype=np.float32,
    )

    if result.shape != (
        10,
    ):
        raise ValueError(
            f"Expected 10D semantic vector, got {result.shape}"
        )

    return result


def compute_latent_stats(
    latent_path: Path,
):
    data = np.load(
        latent_path,
        allow_pickle=False,
    )

    action_id = data[
        "action_id"
    ].astype(
        np.int64
    )

    stats = {}

    for key in [
        "z_material",
        "z_low",
        "z_high",
    ]:
        value = data[
            key
        ].astype(
            np.float32
        )

        means = []
        stds = []

        for action_value in range(
            3
        ):
            selected = (
                action_id
                == action_value
            )

            x = value[
                selected
            ]

            means.append(
                x.mean(
                    axis=0,
                    dtype=np.float64,
                ).astype(
                    np.float32
                )
            )

            stds.append(
                np.maximum(
                    x.std(
                        axis=0,
                        dtype=np.float64,
                    ).astype(
                        np.float32
                    ),
                    1e-4,
                )
            )

        stats[
            f"{key}_mean"
        ] = np.stack(
            means
        )

        stats[
            f"{key}_std"
        ] = np.stack(
            stds
        )

    return stats


class SemanticLatentDataset(
    Dataset
):
    def __init__(
        self,
        split: str,
        semantic_root: Path,
        latent_root: Path,
        semantic_mode: str,
        latent_stats,
    ):
        self.split = split
        self.semantic_mode = (
            semantic_mode
        )

        semantic_manifest = (
            pd.read_csv(
                semantic_root
                / f"{split}_haptic_semantic_manifest_v1.csv"
            )
        )

        latent = np.load(
            latent_root
            / f"{split}_latent_factors_v1.npz",
            allow_pickle=False,
        )

        semantic_ids = (
            semantic_manifest[
                "sample_id"
            ]
            .astype(
                str
            )
            .to_numpy()
        )

        latent_ids = (
            latent[
                "sample_id"
            ]
            .astype(
                str
            )
        )

        if not np.array_equal(
            semantic_ids,
            latent_ids,
        ):
            raise ValueError(
                f"{split}: semantic/latent sample_id mismatch."
            )

        self.sample_id = (
            latent_ids
        )

        self.action_id = latent[
            "action_id"
        ].astype(
            np.int64
        )

        self.control = latent[
            "control"
        ].astype(
            np.float32
        )

        self.control_mask = latent[
            "control_mask"
        ].astype(
            np.float32
        )

        if semantic_mode == (
            "full_10d"
        ):
            self.semantic = np.stack(
                [
                    parse_json_vector(
                        value
                    )
                    for value in semantic_manifest[
                        "semantic_vector_json"
                    ]
                ]
            )

        elif semantic_mode == (
            "action_observable"
        ):
            self.semantic = np.stack(
                [
                    parse_json_vector(
                        value
                    )
                    for value in semantic_manifest[
                        "observable_semantic_vector_10d_json"
                    ]
                ]
            )

        else:
            raise KeyError(
                semantic_mode
            )

        self.raw = {}

        self.normalized = {}

        for key in [
            "z_material",
            "z_low",
            "z_high",
        ]:
            raw = latent[
                key
            ].astype(
                np.float32
            )

            normalized = (
                np.empty_like(
                    raw,
                    dtype=np.float32,
                )
            )

            for action_value in range(
                3
            ):
                selected = (
                    self.action_id
                    == action_value
                )

                normalized[
                    selected
                ] = (
                    raw[
                        selected
                    ]
                    - latent_stats[
                        f"{key}_mean"
                    ][
                        action_value
                    ]
                ) / latent_stats[
                    f"{key}_std"
                ][
                    action_value
                ]

            self.raw[
                key
            ] = raw

            self.normalized[
                key
            ] = normalized

    def __len__(
        self,
    ):
        return len(
            self.sample_id
        )

    def __getitem__(
        self,
        index,
    ):
        return {
            "sample_id": str(
                self.sample_id[
                    index
                ]
            ),
            "semantic": torch.from_numpy(
                self.semantic[
                    index
                ]
            ),
            "action_id": torch.tensor(
                self.action_id[
                    index
                ],
                dtype=torch.long,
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
            "z_material": torch.from_numpy(
                self.normalized[
                    "z_material"
                ][
                    index
                ]
            ),
            "z_low": torch.from_numpy(
                self.normalized[
                    "z_low"
                ][
                    index
                ]
            ),
            "z_high": torch.from_numpy(
                self.normalized[
                    "z_high"
                ][
                    index
                ]
            ),
            "z_material_raw": torch.from_numpy(
                self.raw[
                    "z_material"
                ][
                    index
                ]
            ),
            "z_low_raw": torch.from_numpy(
                self.raw[
                    "z_low"
                ][
                    index
                ]
            ),
            "z_high_raw": torch.from_numpy(
                self.raw[
                    "z_high"
                ][
                    index
                ]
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
        "semantic",
        "action_id",
        "control",
        "control_mask",
        "z_material",
        "z_low",
        "z_high",
        "z_material_raw",
        "z_low_raw",
        "z_high_raw",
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


def factor_loss(
    prediction,
    batch,
):
    material = (
        F.smooth_l1_loss(
            prediction[
                "z_material"
            ],
            batch[
                "z_material"
            ],
        )
    )

    low = F.smooth_l1_loss(
        prediction[
            "z_low"
        ],
        batch[
            "z_low"
        ],
    )

    high = F.smooth_l1_loss(
        prediction[
            "z_high"
        ],
        batch[
            "z_high"
        ],
    )

    return {
        "material": (
            material
        ),
        "low": (
            low
        ),
        "high": (
            high
        ),
        "total": (
            material
            + low
            + high
        ),
    }


def denormalize(
    prediction,
    action_id,
    stats,
    key,
):
    mean = torch.as_tensor(
        stats[
            f"{key}_mean"
        ],
        device=prediction.device,
        dtype=prediction.dtype,
    )

    std = torch.as_tensor(
        stats[
            f"{key}_std"
        ],
        device=prediction.device,
        dtype=prediction.dtype,
    )

    return (
        prediction
        * std[
            action_id
        ]
        + mean[
            action_id
        ]
    )


@torch.no_grad()
def evaluate(
    model,
    loader,
    stats,
    device,
):
    model.eval()

    normalized = defaultdict(
        list
    )

    raw_by_action = {
        action_name: {
            "material": [],
            "low": [],
            "high": [],
        }
        for action_name
        in ACTION_NAMES.values()
    }

    for batch in loader:
        batch = move_batch(
            batch,
            device,
        )

        prediction = model(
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

        losses = factor_loss(
            prediction,
            batch,
        )

        for name, value in losses.items():
            normalized[
                name
            ].append(
                float(
                    value.detach().cpu()
                )
            )

        raw_prediction = {
            key: denormalize(
                prediction[
                    key
                ],
                batch[
                    "action_id"
                ],
                stats,
                key,
            )
            for key in [
                "z_material",
                "z_low",
                "z_high",
            ]
        }

        raw_mae = {
            "material": torch.mean(
                torch.abs(
                    raw_prediction[
                        "z_material"
                    ]
                    - batch[
                        "z_material_raw"
                    ]
                ),
                dim=1,
            ),
            "low": torch.mean(
                torch.abs(
                    raw_prediction[
                        "z_low"
                    ]
                    - batch[
                        "z_low_raw"
                    ]
                ),
                dim=(
                    1,
                    2,
                ),
            ),
            "high": torch.mean(
                torch.abs(
                    raw_prediction[
                        "z_high"
                    ]
                    - batch[
                        "z_high_raw"
                    ]
                ),
                dim=(
                    1,
                    2,
                ),
            ),
        }

        for action_value, action_name in ACTION_NAMES.items():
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

            for factor_name in [
                "material",
                "low",
                "high",
            ]:
                raw_by_action[
                    action_name
                ][
                    factor_name
                ].extend(
                    raw_mae[
                        factor_name
                    ][
                        selected
                    ]
                    .detach()
                    .cpu()
                    .tolist()
                )

    result = {
        "normalized_total_loss": float(
            np.mean(
                normalized[
                    "total"
                ]
            )
        ),
        "normalized_material_loss": float(
            np.mean(
                normalized[
                    "material"
                ]
            )
        ),
        "normalized_low_loss": float(
            np.mean(
                normalized[
                    "low"
                ]
            )
        ),
        "normalized_high_loss": float(
            np.mean(
                normalized[
                    "high"
                ]
            )
        ),
    }

    for action_name in ACTION_NAMES.values():
        for factor_name in [
            "material",
            "low",
            "high",
        ]:
            result[
                f"{action_name}_{factor_name}_mae"
            ] = float(
                np.mean(
                    raw_by_action[
                        action_name
                    ][
                        factor_name
                    ]
                )
            )

    result[
        "macro_material_mae"
    ] = float(
        np.mean(
            [
                result[
                    f"{action}_material_mae"
                ]
                for action
                in ACTION_NAMES.values()
            ]
        )
    )

    result[
        "macro_low_mae"
    ] = float(
        np.mean(
            [
                result[
                    f"{action}_low_mae"
                ]
                for action
                in ACTION_NAMES.values()
            ]
        )
    )

    result[
        "macro_high_mae"
    ] = float(
        np.mean(
            [
                result[
                    f"{action}_high_mae"
                ]
                for action
                in ACTION_NAMES.values()
            ]
        )
    )

    return result


def save_plot(
    history,
    output,
):
    frame = pd.DataFrame(
        history
    )

    plt.figure(
        figsize=(
            8,
            5,
        )
    )

    plt.plot(
        frame[
            "epoch"
        ],
        frame[
            "train_total_loss"
        ],
        label="Train",
    )

    plt.plot(
        frame[
            "epoch"
        ],
        frame[
            "val_normalized_total_loss"
        ],
        label="Validation",
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Normalized latent loss"
    )

    plt.title(
        "Semantic Haptic Generator V1"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output
        / "training_curve.png",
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

    stats = compute_latent_stats(
        args.latent_root
        / "train_latent_factors_v1.npz"
    )

    np.savez_compressed(
        output
        / "latent_normalization_train_only.npz",
        **stats,
    )

    train_dataset = (
        SemanticLatentDataset(
            "train",
            args.semantic_root,
            args.latent_root,
            args.semantic_mode,
            stats,
        )
    )

    val_dataset = (
        SemanticLatentDataset(
            "val",
            args.semantic_root,
            args.latent_root,
            args.semantic_mode,
            stats,
        )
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

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = (
        SemanticHapticGeneratorV1(
            SHGConfig(
                control_injection=args.control_injection,
            )
        )
        .to(
            device
        )
    )

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    scheduler = (
        CosineAnnealingLR(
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
    )

    best_value = float(
        "inf"
    )
    best_epoch = 0
    wait = 0
    history = []

    epochs = (
        1
        if args.smoke
        else args.epochs
    )

    checkpoint_path = (
        output
        / (
            "best_semantic_haptic_generator_"
            f"{args.semantic_mode}.pt"
        )
    )

    started = time.time()

    for epoch in range(
        1,
        epochs
        + 1,
    ):
        model.train()

        train_values = []

        for batch_index, batch in enumerate(
            train_loader
        ):
            if (
                args.smoke
                and batch_index
                >= 2
            ):
                break

            batch = move_batch(
                batch,
                device,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            prediction = model(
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

            losses = factor_loss(
                prediction,
                batch,
            )

            losses[
                "total"
            ].backward()

            clip_grad_norm_(
                model.parameters(),
                args.grad_clip,
            )

            optimizer.step()

            train_values.append(
                float(
                    losses[
                        "total"
                    ]
                    .detach()
                    .cpu()
                )
            )

        validation = evaluate(
            model,
            val_loader,
            stats,
            device,
        )

        scheduler.step()

        row = {
            "epoch": (
                epoch
            ),
            "learning_rate": float(
                optimizer.param_groups[
                    0
                ][
                    "lr"
                ]
            ),
            "train_total_loss": float(
                np.mean(
                    train_values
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

        save_plot(
            history,
            output,
        )

        selection = (
            validation[
                "normalized_total_loss"
            ]
        )

        if (
            selection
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
                        "Semantic Haptic Generator V1"
                    ),
                    "semantic_mode": (
                        args.semantic_mode
                    ),
                    "control_injection": args.control_injection,
                    "model_state_dict": (
                        model.state_dict()
                    ),
                    "model_config": (
                        model.config.to_dict()
                    ),
                    "epoch": (
                        epoch
                    ),
                    "validation": (
                        validation
                    ),
                    "test_used": (
                        False
                    ),
                },
                checkpoint_path,
            )

        else:
            wait += 1

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train={row['train_total_loss']:.4f} | "
            f"val={validation['normalized_total_loss']:.4f} | "
            f"zm={validation['macro_material_mae']:.4f} | "
            f"zlow={validation['macro_low_mae']:.4f} | "
            f"zhigh={validation['macro_high_mae']:.4f}"
        )

        if (
            not args.smoke
            and wait
            >= args.patience
        ):
            print(
                "Early stopping."
            )
            break

    summary = {
        "completed": True,
        "smoke": bool(
            args.smoke
        ),
        "model": (
            "Semantic Haptic Generator V1"
        ),
        "semantic_mode": (
            args.semantic_mode
        ),
        "control_injection": args.control_injection,
        "task": (
            "Structured semantics + action + control -> "
            "z_material + z_low + z_high"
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
        "test_used": False,
        "best_epoch": int(
            best_epoch
        ),
        "best_val_normalized_total_loss": float(
            best_value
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
        "next_step": (
            "Compare full_10d and action_observable validation results. "
            "The better semantic mode will then be connected to the "
            "frozen V4.2 decoder for signal-level Stage-2 training."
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
        "\n===== Semantic Haptic Generator V1 complete ====="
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
