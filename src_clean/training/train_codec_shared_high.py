# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import math
import os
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
from torch.utils.data import DataLoader

from src_clean.data.material_semantics import (
    PhysicsSemanticMaterialHead,
    physics_semantic_alignment_loss,
)
from src_clean.data.dataset import (
    SENS3MultimodalDataset,
    sens3_collate_fn,
)
from src_clean.data.material_sampling import (
    ACTION_ORDER,
    MaterialTripletDataset,
    UniqueMaterialBatchSampler,
    material_triplet_collate,
)
from src_clean.models.codec_base import (
    TriFHapCodecConfig,
    action_reconstruction_loss,
)
from src_clean.models.codec_shared_high import (
    SharedHighExperiment3Codec,
    count_trainable_parameters,
)


SEMANTIC_AXES = [
    "firmness",
    "springiness",
    "impact_strength",
    "impact_vibration",
    "impact_frequency",
    "impact_sustain",
    "friction",
    "sliding_vibration",
    "sliding_frequency",
    "friction_variability",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train Shared-High Experiment-3 ablation from random initialization."
        )
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--signal-root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--normalization",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--semantic-targets",
        type=Path,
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
        default=140,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=7,
    )
    parser.add_argument(
        "--repeats-per-material",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=6e-4,
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=2e-4,
    )
    parser.add_argument(
        "--semantic-loss-weight",
        type=float,
        default=0.15,
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=22,
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=5.0,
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
        "--max-train-batches",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    parser.add_argument(
        "--private-blocks",
        type=int,
        default=2,
        help=(
            "Number of shallow downsampling blocks kept action-specific. "
            "Default 2 means blocks 1-2 private and blocks 3-7 shared."
        ),
    )

    parser.add_argument(
        "--ablation",
        type=str,
        required=True,
        choices=["final_shared_high", "no_material", "no_low"],
        help=(
            "Shared-High Experiment-3 variant. final_shared_high is the new final "
            "representation; no_material removes material information from the "
            "decoder; no_low removes sample-specific low-frequency dynamics."
        ),
    )

    parser.add_argument(
        "--deterministic",
        action="store_true",
        help=(
            "Enable reproducibility-oriented CUDA/cuDNN settings. "
            "The model, loss, optimizer and checkpoint-selection logic "
            "remain unchanged."
        ),
    )

    return parser.parse_args()


def set_seed(
    seed: int,
    deterministic: bool = False,
) -> None:
    """
    Configure RNG state.

    deterministic=False:
        Preserve the historical training behaviour.

    deterministic=True:
        Improve same-machine reproducibility without changing
        the model architecture, objective, optimizer, sampler,
        learning-rate schedule, AMP policy, or selection score.
    """
    if deterministic:
        # Must be set before the first CUDA BLAS operation.
        os.environ.setdefault(
            "CUBLAS_WORKSPACE_CONFIG",
            ":4096:8",
        )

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

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        # warn_only=True prevents unsupported deterministic kernels
        # from crashing the experiment, while the duplicate-run check
        # later verifies whether the actual training trajectory repeats.
        try:
            torch.use_deterministic_algorithms(
                True,
                warn_only=True,
            )
        except TypeError:
            torch.use_deterministic_algorithms(
                True
            )

    else:
        # Historical behaviour used in the original experiments.
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

def make_grad_scaler(
    enabled: bool,
):
    try:
        return torch.amp.GradScaler(
            "cuda",
            enabled=enabled,
        )
    except (
        AttributeError,
        TypeError,
    ):
        return torch.cuda.amp.GradScaler(
            enabled=enabled
        )


def move_batch(
    batch: dict[
        str,
        Any,
    ],
    device: torch.device,
) -> dict[
    str,
    Any,
]:
    result = dict(
        batch
    )

    for key in [
        "signal",
        "time_mask",
        "channel_mask",
        "action_id",
    ]:
        result[
            key
        ] = batch[
            key
        ].to(
            device,
            non_blocking=True,
        )

    return result


def load_semantic_targets(
    path: Path,
) -> tuple[
    dict[
        int,
        torch.Tensor,
    ],
    pd.DataFrame,
]:
    frame = pd.read_csv(
        path
    )

    missing = [
        column
        for column in [
            "material_id",
            "split",
            *SEMANTIC_AXES,
        ]
        if column not in frame.columns
    ]

    if missing:
        raise KeyError(
            f"Semantic target columns missing: {missing}"
        )

    targets = {}

    for _, row in frame.iterrows():
        material_id = int(
            row[
                "material_id"
            ]
        )

        values = np.asarray(
            [
                float(
                    row[
                        axis
                    ]
                )
                for axis in SEMANTIC_AXES
            ],
            dtype=np.float32,
        )

        if not np.isfinite(
            values
        ).all():
            raise ValueError(
                f"Nonfinite semantic target for material {material_id}"
            )

        targets[
            material_id
        ] = torch.from_numpy(
            values
        )

    return targets, frame


def build_train_loader(
    base_dataset: SENS3MultimodalDataset,
    batch_size: int,
    repeats_per_material: int,
    seed: int,
    num_workers: int,
):
    triplet_dataset = MaterialTripletDataset(
        base_dataset,
        repeats_per_material=repeats_per_material,
        seed=seed,
    )

    batch_sampler = UniqueMaterialBatchSampler(
        triplet_dataset,
        batch_size=batch_size,
        seed=seed,
        drop_last=False,
    )

    loader = DataLoader(
        triplet_dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        collate_fn=material_triplet_collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(
            num_workers > 0
        ),
    )

    return (
        triplet_dataset,
        batch_sampler,
        loader,
    )


def build_validation_loader(
    dataset: SENS3MultimodalDataset,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=sens3_collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=(
            num_workers > 0
        ),
    )


@torch.no_grad()
def evaluate_reconstruction(
    model: TriFHapCodec,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    max_batches: int,
) -> dict[
    str,
    float,
]:
    model.eval()

    metrics = {
        action: defaultdict(
            list
        )
        for action in ACTION_ORDER
    }

    for batch_index, batch in enumerate(
        loader
    ):
        if (
            max_batches > 0
            and batch_index
            >= max_batches
        ):
            break

        batch = move_batch(
            batch,
            device,
        )
        action_ids = batch[
            "action_id"
        ]

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            reconstruction, _ = model(
                batch[
                    "signal"
                ],
                batch[
                    "time_mask"
                ],
                batch[
                    "channel_mask"
                ],
                action_ids,
            )

        for action, action_value in [
            (
                "press",
                0,
            ),
            (
                "tap",
                1,
            ),
            (
                "slide",
                2,
            ),
        ]:
            selected = (
                action_ids
                == action_value
            )

            if not bool(
                selected.any()
            ):
                continue

            losses = action_reconstruction_loss(
                action,
                reconstruction[
                    selected
                ],
                batch[
                    "signal"
                ][
                    selected
                ],
            )

            metrics[
                action
            ][
                "total"
            ].extend(
                losses[
                    "total_per_sample"
                ]
                .detach()
                .float()
                .cpu()
                .tolist()
            )

            metrics[
                action
            ][
                "mae"
            ].extend(
                losses[
                    "mae_per_sample"
                ]
                .detach()
                .float()
                .cpu()
                .tolist()
            )

    summary = {}

    for action in ACTION_ORDER:
        for metric in [
            "total",
            "mae",
        ]:
            values = metrics[
                action
            ][
                metric
            ]

            summary[
                f"{action}_{metric}"
            ] = (
                float(
                    np.mean(
                        values
                    )
                )
                if values
                else math.inf
            )

    summary[
        "macro_total"
    ] = float(
        np.mean(
            [
                summary[
                    f"{action}_total"
                ]
                for action in ACTION_ORDER
            ]
        )
    )

    summary[
        "macro_mae"
    ] = float(
        np.mean(
            [
                summary[
                    f"{action}_mae"
                ]
                for action in ACTION_ORDER
            ]
        )
    )

    return summary


def retrieval_pair(
    first: torch.Tensor,
    second: torch.Tensor,
) -> tuple[
    float,
    float,
    float,
]:
    first = F.normalize(
        first.float(),
        dim=-1,
    )
    second = F.normalize(
        second.float(),
        dim=-1,
    )

    similarity = (
        first
        @ second.T
    )

    count = int(
        similarity.shape[
            0
        ]
    )

    labels = torch.arange(
        count
    )

    forward = float(
        torch.mean(
            (
                torch.argmax(
                    similarity,
                    dim=1,
                )
                == labels
            ).float()
        )
    )

    backward = float(
        torch.mean(
            (
                torch.argmax(
                    similarity,
                    dim=0,
                )
                == labels
            ).float()
        )
    )

    diagonal = torch.diagonal(
        similarity
    )

    off_mask = ~torch.eye(
        count,
        dtype=torch.bool,
    )

    different = similarity[
        off_mask
    ]

    return (
        forward,
        backward,
        float(
            diagonal.mean()
            - different.mean()
        ),
    )


@torch.no_grad()
def evaluate_semantics(
    model: TriFHapCodec,
    semantic_head: PhysicsSemanticMaterialHead,
    triplet_dataset: MaterialTripletDataset,
    semantic_targets: dict[
        int,
        torch.Tensor,
    ],
    device: torch.device,
) -> dict[
    str,
    float,
]:
    model.eval()
    semantic_head.eval()

    original_epoch = triplet_dataset.epoch
    triplet_dataset.set_epoch(
        0
    )

    material_ids = list(
        triplet_dataset.material_ids
    )

    factors = {
        action: []
        for action in ACTION_ORDER
    }
    predictions = {
        action: []
        for action in ACTION_ORDER
    }
    targets = []

    for material_position, material_id in enumerate(
        material_ids
    ):
        item = triplet_dataset[
            material_position
        ]

        target = semantic_targets[
            int(
                material_id
            )
        ].to(
            device
        )

        targets.append(
            target.detach().float().cpu()
        )

        for action in ACTION_ORDER:
            sample = item[
                action
            ]

            encoded = model.encode_action(
                action,
                sample[
                    "signal"
                ][
                    None
                ].to(
                    device
                ),
                sample[
                    "time_mask"
                ][
                    None
                ].to(
                    device
                ),
                sample[
                    "channel_mask"
                ][
                    None
                ].to(
                    device
                ),
            )

            z = encoded[
                "z_material"
            ]

            prediction = semantic_head(
                z
            )

            factors[
                action
            ].append(
                z[
                    0
                ]
                .detach()
                .float()
                .cpu()
            )

            predictions[
                action
            ].append(
                prediction[
                    0
                ]
                .detach()
                .float()
                .cpu()
            )

    triplet_dataset.set_epoch(
        original_epoch
    )

    target_tensor = torch.stack(
        targets,
        dim=0,
    )

    factor_tensor = {
        action: torch.stack(
            values,
            dim=0,
        )
        for action, values in factors.items()
    }

    prediction_tensor = {
        action: torch.stack(
            values,
            dim=0,
        )
        for action, values in predictions.items()
    }

    result = {}

    semantic_mae_values = []

    for action in ACTION_ORDER:
        mae = float(
            torch.mean(
                torch.abs(
                    prediction_tensor[
                        action
                    ]
                    - target_tensor
                )
            )
        )

        result[
            f"{action}_semantic_mae"
        ] = mae
        semantic_mae_values.append(
            mae
        )

    result[
        "semantic_macro_mae"
    ] = float(
        np.mean(
            semantic_mae_values
        )
    )

    consistency = (
        torch.mean(
            torch.abs(
                prediction_tensor[
                    "press"
                ]
                - prediction_tensor[
                    "tap"
                ]
            )
        )
        + torch.mean(
            torch.abs(
                prediction_tensor[
                    "press"
                ]
                - prediction_tensor[
                    "slide"
                ]
            )
        )
        + torch.mean(
            torch.abs(
                prediction_tensor[
                    "tap"
                ]
                - prediction_tensor[
                    "slide"
                ]
            )
        )
    ) / 3.0

    result[
        "semantic_cross_action_consistency"
    ] = float(
        consistency
    )

    retrieval_values = []
    margin_values = []

    for first, second in [
        (
            "press",
            "tap",
        ),
        (
            "press",
            "slide",
        ),
        (
            "tap",
            "slide",
        ),
    ]:
        (
            forward,
            backward,
            margin,
        ) = retrieval_pair(
            factor_tensor[
                first
            ],
            factor_tensor[
                second
            ],
        )

        result[
            f"{first}_to_{second}_top1"
        ] = forward
        result[
            f"{second}_to_{first}_top1"
        ] = backward

        retrieval_values.extend(
            [
                forward,
                backward,
            ]
        )
        margin_values.append(
            margin
        )

    result[
        "cross_action_retrieval_top1"
    ] = float(
        np.mean(
            retrieval_values
        )
    )

    result[
        "material_cosine_margin"
    ] = float(
        np.mean(
            margin_values
        )
    )

    result[
        "random_top1"
    ] = (
        1.0
        / max(
            len(
                material_ids
            ),
            1,
        )
    )

    semantic_identification = []

    for action in ACTION_ORDER:
        distances = torch.cdist(
            prediction_tensor[
                action
            ],
            target_tensor,
            p=2,
        )

        labels = torch.arange(
            len(
                material_ids
            )
        )

        accuracy = float(
            torch.mean(
                (
                    torch.argmin(
                        distances,
                        dim=1,
                    )
                    == labels
                ).float()
            )
        )

        result[
            f"{action}_semantic_target_top1"
        ] = accuracy

        semantic_identification.append(
            accuracy
        )

    result[
        "semantic_target_top1"
    ] = float(
        np.mean(
            semantic_identification
        )
    )

    return result


def save_checkpoint(
    path: Path,
    model: TriFHapCodec,
    semantic_head: PhysicsSemanticMaterialHead,
    epoch: int,
    validation: dict[
        str,
        float,
    ],
    semantic_validation: dict[
        str,
        float,
    ],
    selection_score: float,
    args: argparse.Namespace,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "semantic_head_state_dict": semantic_head.state_dict(),
            "model_config": model.config.to_dict(),
            "semantic_axes": SEMANTIC_AXES,
            "epoch": int(
                epoch
            ),
            "validation": validation,
            "semantic_validation": semantic_validation,
            "selection_score": float(
                selection_score
            ),
            "training_args": vars(
                args
            ),
            "independent_training": True,
            "depends_on_previous_checkpoint": False,
            "model_name": (
                "Experiment-3 Shared-High Representation Ablation"
            ),
            "ablation": str(args.ablation),
            "private_blocks": int(args.private_blocks),
            "shared_blocks": int(7 - args.private_blocks),
            "material_objective": (
                "Physics-Semantic Material Alignment"
            ),
            "experiment3_protocol": (
                "full retraining from random initialization; Train/Validation only; "
                "action-specific shared high-frequency prototype fixed as the base design"
            ),
        },
        path,
    )


def save_plots(
    history: pd.DataFrame,
    output_root: Path,
) -> None:
    plt.figure(
        figsize=(
            8,
            5,
        )
    )
    plt.plot(
        history[
            "epoch"
        ],
        history[
            "train_total"
        ],
        label="Train total",
    )
    plt.plot(
        history[
            "epoch"
        ],
        history[
            "val_macro_total"
        ],
        label="Validation macro total",
    )
    plt.xlabel(
        "Epoch"
    )
    plt.ylabel(
        "Loss"
    )
    plt.title(
        "TriF-HapCodec V4.2-PSMA training"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_root
        / "training_loss_curve.png",
        dpi=180,
    )
    plt.close()

    plt.figure(
        figsize=(
            8,
            5,
        )
    )
    for action in ACTION_ORDER:
        plt.plot(
            history[
                "epoch"
            ],
            history[
                f"val_{action}_mae"
            ],
            label=action.capitalize(),
        )
    plt.xlabel(
        "Epoch"
    )
    plt.ylabel(
        "Normalized MAE"
    )
    plt.title(
        "Validation MAE by action"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_root
        / "validation_mae_by_action.png",
        dpi=180,
    )
    plt.close()

    plt.figure(
        figsize=(
            8,
            5,
        )
    )
    plt.plot(
        history[
            "epoch"
        ],
        history[
            "val_semantic_macro_mae"
        ],
        label="Semantic MAE",
    )
    plt.xlabel(
        "Epoch"
    )
    plt.ylabel(
        "MAE"
    )
    plt.title(
        "Physics-semantic material prediction"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_root
        / "semantic_mae_curve.png",
        dpi=180,
    )
    plt.close()

    plt.figure(
        figsize=(
            8,
            5,
        )
    )
    plt.plot(
        history[
            "epoch"
        ],
        history[
            "val_cross_action_retrieval_top1"
        ],
        label="Cross-action latent Top-1",
    )
    plt.plot(
        history[
            "epoch"
        ],
        history[
            "val_semantic_target_top1"
        ],
        label="Semantic-target Top-1",
    )
    plt.plot(
        history[
            "epoch"
        ],
        history[
            "val_random_top1"
        ],
        label="Random Top-1",
    )
    plt.xlabel(
        "Epoch"
    )
    plt.ylabel(
        "Accuracy"
    )
    plt.title(
        "Material semantic retrieval"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_root
        / "material_semantic_retrieval_curve.png",
        dpi=180,
    )
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed(
        args.seed,
        deterministic=args.deterministic,
    )

    output_root = args.output.resolve()

    if output_root.exists():
        if args.overwrite:
            shutil.rmtree(
                output_root
            )
        else:
            raise FileExistsError(
                output_root
            )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    semantic_targets, semantic_frame = load_semantic_targets(
        args.semantic_targets.resolve()
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    use_amp = (
        device.type
        == "cuda"
        and not args.no_amp
    )

    train_base = SENS3MultimodalDataset(
        manifest_csv=args.manifest,
        signal_root=args.signal_root,
        normalization_json=args.normalization,
        split="train",
        use_text_augmentation=False,
    )

    val_base = SENS3MultimodalDataset(
        manifest_csv=args.manifest,
        signal_root=args.signal_root,
        normalization_json=args.normalization,
        split="val",
        use_text_augmentation=False,
    )

    (
        train_triplets,
        train_batch_sampler,
        train_loader,
    ) = build_train_loader(
        train_base,
        args.batch_size,
        args.repeats_per_material,
        args.seed,
        args.num_workers,
    )

    val_loader = build_validation_loader(
        val_base,
        args.batch_size,
        args.num_workers,
    )

    val_triplets = MaterialTripletDataset(
        val_base,
        repeats_per_material=1,
        seed=args.seed,
    )

    for material_id in [
        *train_triplets.material_ids,
        *val_triplets.material_ids,
    ]:
        if int(
            material_id
        ) not in semantic_targets:
            raise KeyError(
                f"Missing semantic target for material {material_id}"
            )

    config = TriFHapCodecConfig()

    model = SharedHighExperiment3Codec(
        config,
        private_blocks=args.private_blocks,
        variant=args.ablation,
    ).to(
        device
    )

    print(f"\n===== Experiment-3 Shared-High Ablation: {args.ablation} =====")
    print(model.architecture_summary())
    print(
        "Trainable codec parameters:",
        f"{count_trainable_parameters(model):,}",
    )

    semantic_head = PhysicsSemanticMaterialHead(
        material_dim=config.material_dim,
        semantic_dim=len(
            SEMANTIC_AXES
        ),
    ).to(
        device
    )

    optimizer = AdamW(
        list(
            model.parameters()
        )
        + list(
            semantic_head.parameters()
        ),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(
            args.epochs,
            1,
        ),
        eta_min=args.learning_rate
        * 0.03,
    )

    scaler = make_grad_scaler(
        use_amp
    )

    history_rows = []
    best_score = float(
        "inf"
    )
    best_epoch = 0
    epochs_without_improvement = 0

    checkpoint_path = (
        output_root
        / f"best_shared_high_experiment3_{args.ablation}.pt"
    )

    started = time.time()

    for epoch in range(
        1,
        args.epochs
        + 1,
    ):
        model.train()
        semantic_head.train()

        train_triplets.set_epoch(
            epoch
        )
        train_batch_sampler.set_epoch(
            epoch
        )

        train_metrics = defaultdict(
            list
        )

        for batch_index, triplet_batch in enumerate(
            train_loader
        ):
            if (
                args.max_train_batches
                > 0
                and batch_index
                >= args.max_train_batches
            ):
                break

            optimizer.zero_grad(
                set_to_none=True
            )

            material_ids = (
                triplet_batch[
                    "material_id"
                ]
                .detach()
                .cpu()
                .tolist()
            )

            semantic_target = torch.stack(
                [
                    semantic_targets[
                        int(
                            material_id
                        )
                    ]
                    for material_id in material_ids
                ],
                dim=0,
            ).to(
                device
            )

            action_factors = {}
            action_losses = {}

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                for action in ACTION_ORDER:
                    batch = move_batch(
                        triplet_batch[
                            action
                        ],
                        device,
                    )

                    reconstruction, factors = model.forward_action(
                        action,
                        batch[
                            "signal"
                        ],
                        batch[
                            "time_mask"
                        ],
                        batch[
                            "channel_mask"
                        ],
                    )

                    action_factors[
                        action
                    ] = factors

                    action_losses[
                        action
                    ] = action_reconstruction_loss(
                        action,
                        reconstruction,
                        batch[
                            "signal"
                        ],
                    )

                semantic_losses = physics_semantic_alignment_loss(
                    semantic_head,
                    {
                        action: action_factors[
                            action
                        ][
                            "z_material"
                        ]
                        for action in ACTION_ORDER
                    },
                    semantic_target,
                )

                reconstruction_macro = torch.stack(
                    [
                        action_losses[
                            action
                        ][
                            "total"
                        ]
                        for action in ACTION_ORDER
                    ]
                ).mean()

                total_loss = (
                    reconstruction_macro
                    + args.semantic_loss_weight
                    * semantic_losses[
                        "total"
                    ]
                )

            scaler.scale(
                total_loss
            ).backward()

            scaler.unscale_(
                optimizer
            )

            clip_grad_norm_(
                list(
                    model.parameters()
                )
                + list(
                    semantic_head.parameters()
                ),
                args.grad_clip,
            )

            scaler.step(
                optimizer
            )
            scaler.update()

            train_metrics[
                "total"
            ].append(
                float(
                    total_loss
                    .detach()
                    .float()
                    .cpu()
                )
            )

            train_metrics[
                "reconstruction_macro"
            ].append(
                float(
                    reconstruction_macro
                    .detach()
                    .float()
                    .cpu()
                )
            )

            for name in [
                "total",
                "regression",
                "prediction_consistency",
                "relational",
                "latent_alignment",
                "variance",
            ]:
                train_metrics[
                    f"semantic_{name}"
                ].append(
                    float(
                        semantic_losses[
                            name
                        ]
                        .detach()
                        .float()
                        .cpu()
                    )
                )

            for action in ACTION_ORDER:
                train_metrics[
                    f"{action}_mae"
                ].append(
                    float(
                        action_losses[
                            action
                        ][
                            "mae"
                        ]
                        .detach()
                        .float()
                        .cpu()
                    )
                )

        validation = evaluate_reconstruction(
            model,
            val_loader,
            device,
            use_amp,
            args.max_val_batches,
        )

        semantic_validation = evaluate_semantics(
            model,
            semantic_head,
            val_triplets,
            semantic_targets,
            device,
        )

        scheduler.step()

        retrieval_deficit = max(
            0.0,
            semantic_validation[
                "random_top1"
            ]
            - semantic_validation[
                "cross_action_retrieval_top1"
            ],
        )

        selection_score = (
            validation[
                "macro_total"
            ]
            + 0.15
            * semantic_validation[
                "semantic_macro_mae"
            ]
            + 0.05
            * retrieval_deficit
        )

        row = {
            "epoch": epoch,
            "learning_rate": float(
                optimizer.param_groups[
                    0
                ][
                    "lr"
                ]
            ),
            "selection_score": float(
                selection_score
            ),
        }

        for name, values in train_metrics.items():
            row[
                f"train_{name}"
            ] = float(
                np.mean(
                    values
                )
            )

        row.update(
            {
                f"val_{key}": value
                for key, value in validation.items()
            }
        )

        row.update(
            {
                f"val_{key}": value
                for key, value in semantic_validation.items()
            }
        )

        history_rows.append(
            row
        )

        history = pd.DataFrame(
            history_rows
        )

        history.to_csv(
            output_root
            / "training_history.csv",
            index=False,
            encoding="utf-8-sig",
        )

        save_plots(
            history,
            output_root,
        )

        improved = (
            math.isfinite(
                selection_score
            )
            and selection_score
            < best_score
            - 1e-6
        )

        if improved:
            best_score = float(
                selection_score
            )
            best_epoch = int(
                epoch
            )
            epochs_without_improvement = 0

            save_checkpoint(
                checkpoint_path,
                model,
                semantic_head,
                epoch,
                validation,
                semantic_validation,
                selection_score,
                args,
            )

        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train={row['train_total']:.6f} | "
            f"press={validation['press_mae']:.6f} | "
            f"tap={validation['tap_mae']:.6f} | "
            f"slide={validation['slide_mae']:.6f} | "
            f"sem_mae={semantic_validation['semantic_macro_mae']:.4f} | "
            f"retrieval={semantic_validation['cross_action_retrieval_top1']:.4f} | "
            f"sem_top1={semantic_validation['semantic_target_top1']:.4f} | "
            f"margin={semantic_validation['material_cosine_margin']:.4f} | "
            f"score={selection_score:.6f}"
        )

        if (
            epochs_without_improvement
            >= args.patience
        ):
            print(
                "Early stopping: "
                f"{args.patience} epochs without improvement."
            )
            break

    if not checkpoint_path.is_file():
        raise RuntimeError(
            f"No valid Experiment-3 checkpoint produced for {args.ablation}."
        )

    summary = {
        "completed": True,
        "model_name": (
            "Experiment-3 Shared-High Representation Ablation"
        ),
        "ablation": str(args.ablation),
        "independent_training": True,
        "depends_on_previous_checkpoint": False,
        "initialization": "random",
        "deterministic_mode": bool(
            args.deterministic
        ),
        "seed": int(
            args.seed
        ),
        "cudnn_benchmark": bool(
            torch.backends.cudnn.benchmark
        ),
        "cudnn_deterministic": bool(
            torch.backends.cudnn.deterministic
        ),
        "device": str(
            device
        ),
        "best_epoch": int(
            best_epoch
        ),
        "best_selection_score": float(
            best_score
        ),
        "epochs_completed": int(
            len(
                history_rows
            )
        ),
        "elapsed_hours": (
            time.time()
            - started
        ) / 3600.0,
        "semantic_axes": SEMANTIC_AXES,
        "semantic_dimension": len(
            SEMANTIC_AXES
        ),
        "semantic_loss_weight": float(
            args.semantic_loss_weight
        ),
        "replaced_component": (
            "Material-ID prototype classification"
        ),
        "new_component": (
            "Physics-Semantic Material Alignment (PSMA)"
        ),
        "model_core_unchanged": [
            "action-specific encoders",
            "controlled z_material/z_low/z_high factorization",
            "Touch/Piezo hardware-aware decoding",
        ],
        "best_checkpoint": str(
            checkpoint_path
        ),
        "next_step": (
            "Compare the four Experiment-3 variants on Validation only."
        ),
    }

    (
        output_root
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
        "\n===== TriF-HapCodec V4.2-PSMA training complete ====="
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
