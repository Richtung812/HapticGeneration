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
from torch.utils.data import Dataset, DataLoader

from src_clean.models.codec_base import (
    ACTION_TO_ID,
    ID_TO_ACTION,
    ACTION_VALID_LENGTH,
    action_reconstruction_loss,
)

from src_clean.training.train_generator_stage2 import (
    SemanticSignalDataset,
)

from src_clean.utils.model_io import (
    load_latent_stats,
    denormalize,
    move_batch,
    load_generator,
    load_codec,
)

from src_clean.models.residual_diffusion import (
    SignalResidualDiffusionConfig,
    SignalResidualDiffusionUNet,
    SignalResidualDiffusionSchedule,
)

from src_clean.evaluation.residual_candidate_selector import (
    select_oracle_signal,
)


ACTION_NAMES = [
    "tap",
    "slide",
]

RESIDUAL_SCALES = [
    0.10,
    0.25,
    0.50,
    0.75,
    1.00,
]

DEFAULT_CANDIDATE_SELECTION_ACTION = "tap"
DEFAULT_CANDIDATE_SELECTION_SCALES = [
    0.10,
    0.25,
    0.50,
    0.75,
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "STEP 6: Decoder-aware high-frequency signal residual diffusion."
        )
    )

    parser.add_argument(
        "--mode",
        choices=[
            "train",
            "evaluate",
        ],
        required=True,
    )

    parser.add_argument(
        "--semantic-root",
        type=Path,
        required=True,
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
        "--signal-normalization",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--latent-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--latent-normalization",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--generator-checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--codec-checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--cache-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
    )

    parser.add_argument(
        "--plain-evaluation-summary",
        type=Path,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=120,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=20,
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
        "--ddim-steps",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--candidate-selection-action",
        choices=ACTION_NAMES,
        default=DEFAULT_CANDIDATE_SELECTION_ACTION,
        help=(
            "Validation-only action used for random-vs-oracle residual "
            "candidate selection."
        ),
    )

    parser.add_argument(
        "--candidate-selection-scales",
        type=float,
        nargs="+",
        default=DEFAULT_CANDIDATE_SELECTION_SCALES,
        help=(
            "Residual scales used by the Validation-only per-scale and "
            "mixed-scale candidate-selection upper-bound experiment."
        ),
    )

    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def set_seed(seed):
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


def safe_load(
    path,
    device,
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


def decode_generator_signal(
    generator,
    codec,
    latent_stats,
    batch,
):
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

    raw = {
        "z_material": denormalize(
            prediction[
                "z_material"
            ],
            batch[
                "action_id"
            ],
            latent_stats[
                "z_material_mean"
            ],
            latent_stats[
                "z_material_std"
            ],
        ),
        "z_low": denormalize(
            prediction[
                "z_low"
            ],
            batch[
                "action_id"
            ],
            latent_stats[
                "z_low_mean"
            ],
            latent_stats[
                "z_low_std"
            ],
        ),
        "z_high": denormalize(
            prediction[
                "z_high"
            ],
            batch[
                "action_id"
            ],
            latent_stats[
                "z_high_mean"
            ],
            latent_stats[
                "z_high_std"
            ],
        ),
    }

    output = torch.zeros_like(
        batch[
            "signal"
        ]
    )

    for action_name, action_value in (
        ACTION_TO_ID.items()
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

        factors = {
            key: value[
                selected
            ]
            for key, value
            in raw.items()
        }

        output[
            selected
        ] = codec.decode_action(
            action_name,
            factors,
            batch[
                "time_mask"
            ][
                selected
            ],
            batch[
                "channel_mask"
            ][
                selected
            ],
        )

    return output


def build_valid_mask_from_length(
    valid_length,
    device,
    dtype,
):
    position = torch.arange(
        5000,
        device=device,
    )[None, :]

    mask = (
        position
        < valid_length[
            :,
            None,
        ]
    ).to(
        dtype=dtype
    )

    return mask[
        :,
        None,
        :
    ]


def _residual_stats_from_arrays(
    residual,
    action_id,
    valid_length,
):
    mean = np.zeros(
        (
            3,
            3,
        ),
        dtype=np.float32,
    )

    std = np.ones(
        (
            3,
            3,
        ),
        dtype=np.float32,
    )

    for action_name in ACTION_NAMES:
        action_value = (
            ACTION_TO_ID[
                action_name
            ]
        )

        selected_indices = np.where(
            action_id
            == action_value
        )[0]

        values_by_channel = [
            []
            for _ in range(
                3
            )
        ]

        for index in selected_indices:
            length = int(
                valid_length[
                    index
                ]
            )

            sample = residual[
                index,
                :,
                :length,
            ]

            for channel in range(
                3
            ):
                values_by_channel[
                    channel
                ].append(
                    sample[
                        channel
                    ]
                )

        for channel in range(
            3
        ):
            values = np.concatenate(
                values_by_channel[
                    channel
                ],
                axis=0,
            ).astype(
                np.float64
            )

            mean[
                action_value,
                channel,
            ] = float(
                values.mean()
            )

            std[
                action_value,
                channel,
            ] = max(
                float(
                    values.std()
                ),
                1e-4,
            )

    return {
        "mean": mean,
        "std": std,
    }


def normalize_residual_numpy(
    residual,
    action_id,
    valid_length,
    stats,
):
    output = np.zeros_like(
        residual,
        dtype=np.float32,
    )

    for index in range(
        len(
            action_id
        )
    ):
        action_value = int(
            action_id[
                index
            ]
        )

        length = int(
            valid_length[
                index
            ]
        )

        output[
            index,
            :,
            :length,
        ] = (
            residual[
                index,
                :,
                :length,
            ]
            - stats[
                "mean"
            ][
                action_value,
                :,
                None,
            ]
        ) / stats[
            "std"
        ][
            action_value,
            :,
            None,
        ]

    return output


def save_residual_stats(
    path,
    stats,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez(
        path,
        residual_mean=stats[
            "mean"
        ],
        residual_std=stats[
            "std"
        ],
    )


def load_residual_stats(
    path,
):
    with np.load(
        path,
        allow_pickle=False,
    ) as data:
        return {
            "mean": np.asarray(
                data[
                    "residual_mean"
                ],
                dtype=np.float32,
            ),
            "std": np.asarray(
                data[
                    "residual_std"
                ],
                dtype=np.float32,
            ),
        }


@torch.no_grad()
def build_cache_split(
    split,
    args,
    generator,
    codec,
    latent_stats,
    device,
    residual_stats=None,
):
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
        batch_size=12,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    sample_ids = []
    action_ids = []
    semantics = []
    controls = []
    control_masks = []
    deterministic_high = []
    residual_raw = []
    valid_lengths = []

    for batch in loader:
        batch = move_batch(
            batch,
            device,
        )

        deterministic_signal = decode_generator_signal(
            generator,
            codec,
            latent_stats,
            batch,
        )

        stochastic = (
            batch[
                "action_id"
            ]
            != ACTION_TO_ID[
                "press"
            ]
        )

        if not bool(
            stochastic.any()
        ):
            continue

        selected_action = batch[
            "action_id"
        ][
            stochastic
        ]

        selected_target = batch[
            "signal"
        ][
            stochastic
        ]

        selected_deterministic = deterministic_signal[
            stochastic
        ]

        current_valid_length = torch.as_tensor(
            [
                ACTION_VALID_LENGTH[
                    ID_TO_ACTION[
                        int(
                            value
                        )
                    ]
                ]
                for value in (
                    selected_action
                    .detach()
                    .cpu()
                    .tolist()
                )
            ],
            device=device,
            dtype=torch.long,
        )

        mask = build_valid_mask_from_length(
            current_valid_length,
            device=device,
            dtype=selected_target.dtype,
        )

        current_residual = (
            selected_target[
                :,
                3:6,
                :,
            ]
            - selected_deterministic[
                :,
                3:6,
                :,
            ]
        ) * mask

        deterministic_high.append(
            selected_deterministic[
                :,
                3:6,
                :,
            ]
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        residual_raw.append(
            current_residual
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        action_ids.append(
            selected_action
            .detach()
            .cpu()
            .numpy()
        )

        semantics.append(
            batch[
                "semantic"
            ][
                stochastic
            ]
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        controls.append(
            batch[
                "control"
            ][
                stochastic
            ]
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        control_masks.append(
            batch[
                "control_mask"
            ][
                stochastic
            ]
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        valid_lengths.append(
            current_valid_length
            .detach()
            .cpu()
            .numpy()
        )

        batch_sample_ids = np.asarray(
            batch[
                "sample_id"
            ]
        )

        sample_ids.extend(
            batch_sample_ids[
                stochastic
                .detach()
                .cpu()
                .numpy()
            ].tolist()
        )

    action_id = np.concatenate(
        action_ids,
        axis=0,
    ).astype(
        np.int64
    )

    semantic = np.concatenate(
        semantics,
        axis=0,
    ).astype(
        np.float32
    )

    control = np.concatenate(
        controls,
        axis=0,
    ).astype(
        np.float32
    )

    control_mask = np.concatenate(
        control_masks,
        axis=0,
    ).astype(
        np.float32
    )

    det_high = np.concatenate(
        deterministic_high,
        axis=0,
    ).astype(
        np.float32
    )

    raw_residual = np.concatenate(
        residual_raw,
        axis=0,
    ).astype(
        np.float32
    )

    valid_length = np.concatenate(
        valid_lengths,
        axis=0,
    ).astype(
        np.int64
    )

    if residual_stats is None:
        residual_stats = _residual_stats_from_arrays(
            raw_residual,
            action_id,
            valid_length,
        )

    normalized_residual = normalize_residual_numpy(
        raw_residual,
        action_id,
        valid_length,
        residual_stats,
    )

    expected = (
        1996
        if split
        == "train"
        else 301
    )

    if len(
        action_id
    ) != expected:
        raise RuntimeError(
            f"{split}: expected {expected} Tap/Slide samples, "
            f"got {len(action_id)}."
        )

    output_path = (
        args.cache_root
        / f"{split}_signal_residual_cache.npz"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,
        sample_id=np.asarray(
            sample_ids
        ),
        action_id=action_id,
        semantic=semantic,
        control=control,
        control_mask=control_mask,
        deterministic_high=det_high.astype(
            np.float16
        ),
        residual_normalized=normalized_residual.astype(
            np.float16
        ),
        valid_length=valid_length.astype(
            np.int16
        ),
    )

    return residual_stats


@torch.no_grad()
def ensure_cache(
    args,
    device,
):
    train_cache = (
        args.cache_root
        / "train_signal_residual_cache.npz"
    )

    val_cache = (
        args.cache_root
        / "val_signal_residual_cache.npz"
    )

    stats_path = (
        args.cache_root
        / "residual_normalization_stats.npz"
    )

    if (
        not args.rebuild_cache
        and train_cache.is_file()
        and val_cache.is_file()
        and stats_path.is_file()
    ):
        return

    if args.cache_root.exists():
        shutil.rmtree(
            args.cache_root
        )

    args.cache_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    generator = load_generator(
        args.generator_checkpoint,
        device,
    )

    codec = load_codec(
        args.codec_checkpoint,
        device,
    )

    latent_stats = load_latent_stats(
        args.latent_normalization
    )

    train_stats = build_cache_split(
        "train",
        args,
        generator,
        codec,
        latent_stats,
        device,
        residual_stats=None,
    )

    save_residual_stats(
        stats_path,
        train_stats,
    )

    build_cache_split(
        "val",
        args,
        generator,
        codec,
        latent_stats,
        device,
        residual_stats=train_stats,
    )


class ResidualCacheDataset(
    Dataset
):
    def __init__(
        self,
        cache_path,
    ):
        with np.load(
            cache_path,
            allow_pickle=False,
        ) as data:
            self.sample_id = (
                data[
                    "sample_id"
                ]
                .astype(str)
            )

            self.action_id = (
                data[
                    "action_id"
                ]
                .astype(
                    np.int64
                )
            )

            self.semantic = (
                data[
                    "semantic"
                ]
                .astype(
                    np.float32
                )
            )

            self.control = (
                data[
                    "control"
                ]
                .astype(
                    np.float32
                )
            )

            self.control_mask = (
                data[
                    "control_mask"
                ]
                .astype(
                    np.float32
                )
            )

            self.deterministic_high = (
                data[
                    "deterministic_high"
                ]
                .astype(
                    np.float32
                )
            )

            self.residual = (
                data[
                    "residual_normalized"
                ]
                .astype(
                    np.float32
                )
            )

            self.valid_length = (
                data[
                    "valid_length"
                ]
                .astype(
                    np.int64
                )
            )

        counts = {
            action_value: int(
                (
                    self.action_id
                    == action_value
                ).sum()
            )
            for action_value in [
                ACTION_TO_ID[
                    "tap"
                ],
                ACTION_TO_ID[
                    "slide"
                ],
            ]
        }

        total = float(
            len(
                self.action_id
            )
        )

        self.sample_weight = np.asarray(
            [
                total
                / (
                    2.0
                    * counts[
                        int(
                            action_value
                        )
                    ]
                )
                for action_value
                in self.action_id
            ],
            dtype=np.float32,
        )

        self.action_counts = {
            "tap": counts[
                ACTION_TO_ID[
                    "tap"
                ]
            ],
            "slide": counts[
                ACTION_TO_ID[
                    "slide"
                ]
            ],
        }

    def __len__(
        self,
    ):
        return len(
            self.action_id
        )

    def __getitem__(
        self,
        index,
    ):
        length = int(
            self.valid_length[
                index
            ]
        )

        valid_mask = np.zeros(
            (
                1,
                5000,
            ),
            dtype=np.float32,
        )

        valid_mask[
            :,
            :length,
        ] = 1.0

        return {
            "sample_id": str(
                self.sample_id[
                    index
                ]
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
            "deterministic_high": torch.from_numpy(
                self.deterministic_high[
                    index
                ]
            ),
            "residual": torch.from_numpy(
                self.residual[
                    index
                ]
            ),
            "valid_mask": torch.from_numpy(
                valid_mask
            ),
            "sample_weight": torch.tensor(
                self.sample_weight[
                    index
                ],
                dtype=torch.float32,
            ),
        }


def weighted_masked_noise_loss(
    predicted_noise,
    target_noise,
    valid_mask,
    sample_weight,
):
    squared = (
        predicted_noise
        - target_noise
    ) ** 2

    squared = (
        squared
        * valid_mask
    )

    denominator = (
        valid_mask.sum(
            dim=(
                1,
                2,
            )
        )
        * predicted_noise.shape[
            1
        ]
    ).clamp_min(
        1.0
    )

    per_sample = squared.sum(
        dim=(
            1,
            2,
        )
    ) / denominator

    return (
        per_sample
        * sample_weight
    ).sum() / sample_weight.sum().clamp_min(
        1e-8
    ), per_sample


@torch.no_grad()
def validate_noise(
    model,
    schedule,
    loader,
    device,
    seed,
):
    model.eval()

    generator = torch.Generator(
        device=device
    )

    generator.manual_seed(
        seed
    )

    values = {
        "tap": [],
        "slide": [],
    }

    for batch in loader:
        batch = move_batch(
            batch,
            device,
        )

        timestep = torch.randint(
            0,
            schedule.timesteps,
            (
                batch[
                    "residual"
                ].shape[
                    0
                ],
            ),
            device=device,
            generator=generator,
        )

        noise = torch.randn(
            batch[
                "residual"
            ].shape,
            device=device,
            generator=generator,
        )

        noise = (
            noise
            * batch[
                "valid_mask"
            ]
        )

        noisy = schedule.q_sample(
            batch[
                "residual"
            ],
            timestep,
            noise,
            batch[
                "valid_mask"
            ],
        )

        predicted = model(
            noisy,
            timestep,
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
            batch[
                "deterministic_high"
            ],
            batch[
                "valid_mask"
            ],
        )

        _, per_sample = weighted_masked_noise_loss(
            predicted,
            noise,
            batch[
                "valid_mask"
            ],
            torch.ones_like(
                batch[
                    "sample_weight"
                ]
            ),
        )

        for action_name in ACTION_NAMES:
            selected = (
                batch[
                    "action_id"
                ]
                == ACTION_TO_ID[
                    action_name
                ]
            )

            if bool(
                selected.any()
            ):
                values[
                    action_name
                ].extend(
                    per_sample[
                        selected
                    ]
                    .detach()
                    .cpu()
                    .tolist()
                )

    tap = float(
        np.mean(
            values[
                "tap"
            ]
        )
    )

    slide = float(
        np.mean(
            values[
                "slide"
            ]
        )
    )

    return {
        "tap_noise_mse": tap,
        "slide_noise_mse": slide,
        "macro_noise_mse": (
            tap
            + slide
        )
        / 2.0,
    }


def train(
    args,
):
    set_seed(
        args.seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    ensure_cache(
        args,
        device,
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

    train_dataset = ResidualCacheDataset(
        args.cache_root
        / "train_signal_residual_cache.npz"
    )

    val_dataset = ResidualCacheDataset(
        args.cache_root
        / "val_signal_residual_cache.npz"
    )

    if len(
        train_dataset
    ) != 1996:
        raise RuntimeError(
            "Unexpected STEP 6 train count."
        )

    if len(
        val_dataset
    ) != 301:
        raise RuntimeError(
            "Unexpected STEP 6 val count."
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    config = SignalResidualDiffusionConfig()

    model = SignalResidualDiffusionUNet(
        config
    ).to(
        device
    )

    schedule = SignalResidualDiffusionSchedule(
        config
    ).to(
        device
    )

    # Preflight before a long training job.
    preflight_batch = next(
        iter(
            val_loader
        )
    )

    preflight_batch = move_batch(
        preflight_batch,
        device,
    )

    with torch.no_grad():
        test_timestep = torch.zeros(
            preflight_batch[
                "action_id"
            ].shape[
                0
            ],
            device=device,
            dtype=torch.long,
        )

        test_output = model(
            preflight_batch[
                "residual"
            ],
            test_timestep,
            preflight_batch[
                "semantic"
            ],
            preflight_batch[
                "action_id"
            ],
            preflight_batch[
                "control"
            ],
            preflight_batch[
                "control_mask"
            ],
            preflight_batch[
                "deterministic_high"
            ],
            preflight_batch[
                "valid_mask"
            ],
        )

    if test_output.shape != (
        preflight_batch[
            "residual"
        ].shape
    ):
        raise RuntimeError(
            "STEP 6 model preflight shape mismatch."
        )

    optimizer = AdamW(
        model.parameters(),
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

    checkpoint_path = (
        output
        / "best_signal_residual_diffusion.pt"
    )

    best = float(
        "inf"
    )

    best_epoch = 0
    wait = 0
    history = []

    started = time.time()

    for epoch in range(
        1,
        args.epochs
        + 1,
    ):
        model.train()

        train_losses = []

        for batch in train_loader:
            batch = move_batch(
                batch,
                device,
            )

            timestep = torch.randint(
                0,
                schedule.timesteps,
                (
                    batch[
                        "residual"
                    ].shape[
                        0
                    ],
                ),
                device=device,
            )

            noise = torch.randn_like(
                batch[
                    "residual"
                ]
            )

            noise = (
                noise
                * batch[
                    "valid_mask"
                ]
            )

            noisy = schedule.q_sample(
                batch[
                    "residual"
                ],
                timestep,
                noise,
                batch[
                    "valid_mask"
                ],
            )

            predicted_noise = model(
                noisy,
                timestep,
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
                batch[
                    "deterministic_high"
                ],
                batch[
                    "valid_mask"
                ],
            )

            loss, _ = weighted_masked_noise_loss(
                predicted_noise,
                noise,
                batch[
                    "valid_mask"
                ],
                batch[
                    "sample_weight"
                ],
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0,
            )

            optimizer.step()

            train_losses.append(
                float(
                    loss
                    .detach()
                    .cpu()
                )
            )

        validation = validate_noise(
            model,
            schedule,
            val_loader,
            device,
            args.seed
            + 1000,
        )

        scheduler.step()

        row = {
            "epoch": int(
                epoch
            ),
            "learning_rate": float(
                optimizer.param_groups[
                    0
                ][
                    "lr"
                ]
            ),
            "train_noise_mse": float(
                np.mean(
                    train_losses
                )
            ),
            **validation,
        }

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

        current = validation[
            "macro_noise_mse"
        ]

        if (
            math.isfinite(
                current
            )
            and current
            < best
            - 1e-6
        ):
            best = float(
                current
            )

            best_epoch = int(
                epoch
            )

            wait = 0

            torch.save(
                {
                    "model_name": (
                        "Decoder-Aware High-Frequency Signal Residual Diffusion"
                    ),
                    "model_state_dict": (
                        model.state_dict()
                    ),
                    "model_config": (
                        config.to_dict()
                    ),
                    "epoch": int(
                        epoch
                    ),
                    "validation": validation,
                    "test_used": False,
                    "train_actions": [
                        "tap",
                        "slide",
                    ],
                    "press_policy": (
                        "deterministic"
                    ),
                    "residual_target": (
                        "normalized target acceleration signal minus "
                        "frozen deterministic Generator+Codec acceleration signal"
                    ),
                },
                checkpoint_path,
            )

        else:
            wait += 1

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train={row['train_noise_mse']:.5f} | "
            f"tap={validation['tap_noise_mse']:.5f} | "
            f"slide={validation['slide_noise_mse']:.5f} | "
            f"macro={validation['macro_noise_mse']:.5f}"
        )

        if wait >= args.patience:
            print(
                "Early stopping."
            )
            break

    summary = {
        "completed": True,
        "test_used": False,
        "model": (
            "Decoder-Aware High-Frequency Signal Residual Diffusion"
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
        "best_epoch": int(
            best_epoch
        ),
        "best_val_macro_noise_mse": float(
            best
        ),
        "epochs_completed": int(
            len(
                history
            )
        ),
        "checkpoint": str(
            checkpoint_path
        ),
        "elapsed_hours": float(
            (
                time.time()
                - started
            )
            / 3600.0
        ),
        "scientific_scope": (
            "Tap/Slide high-frequency acceleration residual only. "
            "No z_low guidance and no encoder-z_high target."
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
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )


def empty_signal_store():
    return {
        action_name: {
            "total": [],
            "mae": [],
            "components": {},
        }
        for action_name in [
            "press",
            "tap",
            "slide",
        ]
    }


def add_signal_metrics(
    store,
    prediction,
    batch,
):
    for action_name in [
        "press",
        "tap",
        "slide",
    ]:
        selected = (
            batch[
                "action_id"
            ]
            == ACTION_TO_ID[
                action_name
            ]
        )

        if not bool(
            selected.any()
        ):
            continue

        losses = action_reconstruction_loss(
            action_name,
            prediction[
                selected
            ],
            batch[
                "signal"
            ][
                selected
            ],
        )

        store[
            action_name
        ][
            "total"
        ].extend(
            losses[
                "total_per_sample"
            ]
            .detach()
            .cpu()
            .tolist()
        )

        store[
            action_name
        ][
            "mae"
        ].extend(
            losses[
                "mae_per_sample"
            ]
            .detach()
            .cpu()
            .tolist()
        )

        for key, value in losses.items():
            if not key.endswith(
                "_per_sample"
            ):
                continue

            component = key[
                :-len(
                    "_per_sample"
                )
            ]

            store[
                action_name
            ][
                "components"
            ].setdefault(
                component,
                [],
            )

            store[
                action_name
            ][
                "components"
            ][
                component
            ].extend(
                value
                .detach()
                .cpu()
                .tolist()
            )


def summarize_signal_store(
    store,
):
    result = {}

    totals = []
    maes = []

    for action_name in [
        "press",
        "tap",
        "slide",
    ]:
        total = float(
            np.mean(
                store[
                    action_name
                ][
                    "total"
                ]
            )
        )

        mae = float(
            np.mean(
                store[
                    action_name
                ][
                    "mae"
                ]
            )
        )

        result[
            f"{action_name}_signal_total"
        ] = total

        result[
            f"{action_name}_signal_mae"
        ] = mae

        result[
            f"{action_name}_total"
        ] = total

        result[
            f"{action_name}_mae"
        ] = mae

        totals.append(
            total
        )

        maes.append(
            mae
        )

        for component, values in (
            store[
                action_name
            ][
                "components"
            ].items()
        ):
            result[
                f"{action_name}_{component}"
            ] = float(
                np.mean(
                    values
                )
            )

    result[
        "macro_signal_total"
    ] = float(
        np.mean(
            totals
        )
    )

    result[
        "macro_signal_mae"
    ] = float(
        np.mean(
            maes
        )
    )

    return result


def denormalize_residual(
    normalized_residual,
    action_id,
    stats,
):
    mean = torch.as_tensor(
        stats[
            "mean"
        ],
        device=normalized_residual.device,
        dtype=normalized_residual.dtype,
    )

    std = torch.as_tensor(
        stats[
            "std"
        ],
        device=normalized_residual.device,
        dtype=normalized_residual.dtype,
    )

    selected_mean = mean[
        action_id
    ][
        :,
        :,
        None,
    ]

    selected_std = std[
        action_id
    ][
        :,
        :,
        None,
    ]

    return (
        normalized_residual
        * selected_std
        + selected_mean
    )


def pairwise_l1(
    samples,
):
    values = []

    for first in range(
        len(
            samples
        )
    ):
        for second in range(
            first
            + 1,
            len(
                samples
            ),
        ):
            values.extend(
                torch.abs(
                    samples[
                        first
                    ]
                    - samples[
                        second
                    ]
                )
                .flatten(
                    start_dim=1
                )
                .mean(
                    dim=1
                )
                .detach()
                .cpu()
                .tolist()
            )

    return values


def load_step6_model(
    checkpoint_path,
    device,
):
    checkpoint = safe_load(
        checkpoint_path,
        device,
    )

    config = SignalResidualDiffusionConfig.from_dict(
        checkpoint[
            "model_config"
        ]
    )

    model = SignalResidualDiffusionUNet(
        config
    ).to(
        device
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True,
    )

    model.eval()

    schedule = SignalResidualDiffusionSchedule(
        config
    ).to(
        device
    )

    return (
        model,
        schedule,
    )


@torch.no_grad()
def evaluate(
    args,
):
    if args.checkpoint is None:
        raise ValueError(
            "--checkpoint is required for evaluation."
        )

    if args.num_samples < 2:
        raise ValueError(
            "--num-samples must be at least 2 for candidate selection."
        )

    candidate_scales = sorted(
        {
            float(scale)
            for scale in args.candidate_selection_scales
        }
    )

    if not candidate_scales:
        raise ValueError(
            "--candidate-selection-scales requires at least one scale."
        )

    if any(
        scale <= 0.0 or scale > 1.0
        for scale in candidate_scales
    ):
        raise ValueError(
            "--candidate-selection-scales values must be within (0, 1]."
        )

    set_seed(
        args.seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    ensure_cache(
        args,
        device,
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

    latent_stats = load_latent_stats(
        args.latent_normalization
    )

    residual_stats = load_residual_stats(
        args.cache_root
        / "residual_normalization_stats.npz"
    )

    generator = load_generator(
        args.generator_checkpoint,
        device,
    )

    codec = load_codec(
        args.codec_checkpoint,
        device,
    )

    model, schedule = load_step6_model(
        args.checkpoint,
        device,
    )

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
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    evaluation_scales = sorted(
        set(
            RESIDUAL_SCALES
        ).union(
            candidate_scales
        )
    )

    scale_method_names = [
        f"signal_residual_scale_{scale:.2f}"
        for scale in evaluation_scales
    ]

    candidate_action = str(
        args.candidate_selection_action
    )

    candidate_random_methods = {
        scale: (
            f"{candidate_action}_candidate_random_"
            f"scale_{scale:.2f}"
        )
        for scale in candidate_scales
    }
    candidate_oracle_methods = {
        scale: (
            f"{candidate_action}_candidate_oracle_"
            f"scale_{scale:.2f}"
        )
        for scale in candidate_scales
    }
    mixed_scale_oracle_method = (
        f"{candidate_action}_candidate_oracle_mixed_scale"
    )

    candidate_method_names = [
        *candidate_random_methods.values(),
        *candidate_oracle_methods.values(),
        mixed_scale_oracle_method,
    ]

    method_names = [
        "deterministic",
        *scale_method_names,
        *candidate_method_names,
    ]

    stores = {
        method_name: empty_signal_store()
        for method_name in method_names
    }

    diversity = {
        method_name: {
            "tap": [],
            "slide": [],
        }
        for method_name in scale_method_names
    }

    candidate_selection_rows = []
    mixed_scale_selection_rows = []

    for batch_index, batch in enumerate(
        loader
    ):
        batch = move_batch(
            batch,
            device,
        )

        deterministic_signal = decode_generator_signal(
            generator,
            codec,
            latent_stats,
            batch,
        )

        add_signal_metrics(
            stores[
                "deterministic"
            ],
            deterministic_signal,
            batch,
        )

        stochastic = (
            batch[
                "action_id"
            ]
            != ACTION_TO_ID[
                "press"
            ]
        )

        if not bool(
            stochastic.any()
        ):
            for method_name in method_names[
                1:
            ]:
                add_signal_metrics(
                    stores[
                        method_name
                    ],
                    deterministic_signal,
                    batch,
                )
            continue

        stochastic_action = batch[
            "action_id"
        ][
            stochastic
        ]

        valid_length = torch.as_tensor(
            [
                ACTION_VALID_LENGTH[
                    ID_TO_ACTION[
                        int(
                            value
                        )
                    ]
                ]
                for value in (
                    stochastic_action
                    .detach()
                    .cpu()
                    .tolist()
                )
            ],
            device=device,
            dtype=torch.long,
        )

        valid_mask = build_valid_mask_from_length(
            valid_length,
            device=device,
            dtype=deterministic_signal.dtype,
        )

        deterministic_high = deterministic_signal[
            stochastic,
            3:6,
            :,
        ]

        sampled_by_scale = {
            scale: []
            for scale in evaluation_scales
        }

        candidate_action_mask = (
            batch[
                "action_id"
            ]
            == ACTION_TO_ID[
                candidate_action
            ]
        )

        candidate_action_in_stochastic = (
            stochastic_action
            == ACTION_TO_ID[
                candidate_action
            ]
        )

        candidate_signals_by_scale = {
            scale: []
            for scale in candidate_scales
        }

        for sample_index in range(
            args.num_samples
        ):
            rng = torch.Generator(
                device=device
            )

            rng.manual_seed(
                args.seed
                + batch_index
                * 1000
                + sample_index
            )

            residual_normalized = schedule.ddim_sample(
                model,
                shape=(
                    int(
                        stochastic.sum().item()
                    ),
                    3,
                    5000,
                ),
                semantic=batch[
                    "semantic"
                ][
                    stochastic
                ],
                action_id=stochastic_action,
                control=batch[
                    "control"
                ][
                    stochastic
                ],
                control_mask=batch[
                    "control_mask"
                ][
                    stochastic
                ],
                deterministic_high=deterministic_high,
                valid_mask=valid_mask,
                device=device,
                steps=args.ddim_steps,
                eta=0.0,
                generator=rng,
            )

            residual_raw = denormalize_residual(
                residual_normalized,
                stochastic_action,
                residual_stats,
            ) * valid_mask

            if bool(
                candidate_action_mask.any()
            ):
                for candidate_scale in candidate_scales:
                    candidate_signal = deterministic_signal.clone()

                    candidate_signal[
                        candidate_action_mask,
                        3:6,
                        :,
                    ] = (
                        deterministic_high[
                            candidate_action_in_stochastic
                        ]
                        + candidate_scale
                        * residual_raw[
                            candidate_action_in_stochastic
                        ]
                    )

                    candidate_signals_by_scale[
                        candidate_scale
                    ].append(
                        candidate_signal
                    )

            for scale in evaluation_scales:
                final_signal = deterministic_signal.clone()

                final_signal[
                    stochastic,
                    3:6,
                    :,
                ] = (
                    deterministic_high
                    + float(
                        scale
                    )
                    * residual_raw
                )

                method_name = (
                    f"signal_residual_scale_{scale:.2f}"
                )

                add_signal_metrics(
                    stores[
                        method_name
                    ],
                    final_signal,
                    batch,
                )

                sampled_by_scale[
                    scale
                ].append(
                    final_signal[
                        stochastic,
                        3:6,
                        :,
                    ].clone()
                )

        if bool(
            candidate_action_mask.any()
        ):
            selected_target = batch[
                "signal"
            ][
                candidate_action_mask
            ]

            deterministic_selected_loss = (
                action_reconstruction_loss(
                    candidate_action,
                    deterministic_signal[
                        candidate_action_mask
                    ],
                    selected_target,
                )[
                    "total_per_sample"
                ]
            )

            selected_sample_ids = [
                str(sample_id)
                for sample_id, selected
                in zip(
                    batch[
                        "sample_id"
                    ],
                    candidate_action_mask
                    .detach()
                    .cpu()
                    .tolist(),
                )
                if selected
            ]

            deterministic_values = (
                deterministic_selected_loss
                .detach()
                .cpu()
                .tolist()
            )

            selected_stacks_by_scale = {}

            for candidate_scale in candidate_scales:
                candidate_stack = torch.stack(
                    candidate_signals_by_scale[
                        candidate_scale
                    ],
                    dim=0,
                )

                selected_candidates = candidate_stack[
                    :,
                    candidate_action_mask,
                ]
                selected_stacks_by_scale[
                    candidate_scale
                ] = selected_candidates

                oracle = select_oracle_signal(
                    signal_candidates=selected_candidates,
                    target_signal=selected_target,
                    action=candidate_action,
                )

                random_signal = deterministic_signal.clone()
                random_signal[
                    candidate_action_mask
                ] = selected_candidates[
                    0
                ]

                oracle_signal = deterministic_signal.clone()
                oracle_signal[
                    candidate_action_mask
                ] = oracle[
                    "signal"
                ]

                add_signal_metrics(
                    stores[
                        candidate_random_methods[
                            candidate_scale
                        ]
                    ],
                    random_signal,
                    batch,
                )

                add_signal_metrics(
                    stores[
                        candidate_oracle_methods[
                            candidate_scale
                        ]
                    ],
                    oracle_signal,
                    batch,
                )

                candidate_total = oracle[
                    "candidate_scores"
                ][
                    "total"
                ]
                random_values = (
                    candidate_total[
                        0
                    ]
                    .detach()
                    .cpu()
                    .tolist()
                )
                oracle_values = (
                    oracle[
                        "scores"
                    ][
                        "total"
                    ]
                    .detach()
                    .cpu()
                    .tolist()
                )
                selected_indices = (
                    oracle[
                        "index"
                    ]
                    .detach()
                    .cpu()
                    .tolist()
                )
                all_candidate_values = (
                    candidate_total
                    .detach()
                    .cpu()
                    .T
                    .tolist()
                )

                for row_index, sample_id in enumerate(
                    selected_sample_ids
                ):
                    deterministic_value = float(
                        deterministic_values[
                            row_index
                        ]
                    )
                    random_value = float(
                        random_values[
                            row_index
                        ]
                    )
                    oracle_value = float(
                        oracle_values[
                            row_index
                        ]
                    )

                    row = {
                        "sample_id": sample_id,
                        "action": candidate_action,
                        "residual_scale": candidate_scale,
                        "num_candidates": int(
                            args.num_samples
                        ),
                        "selected_candidate_index": int(
                            selected_indices[
                                row_index
                            ]
                        ),
                        "deterministic_total": deterministic_value,
                        "random_candidate_total": random_value,
                        "oracle_total": oracle_value,
                        "oracle_improvement_vs_random_percent": float(
                            (
                                random_value
                                - oracle_value
                            )
                            / max(
                                abs(
                                    random_value
                                ),
                                1e-12,
                            )
                            * 100.0
                        ),
                        "oracle_improvement_vs_deterministic_percent": float(
                            (
                                deterministic_value
                                - oracle_value
                            )
                            / max(
                                abs(
                                    deterministic_value
                                ),
                                1e-12,
                            )
                            * 100.0
                        ),
                    }

                    for candidate_index, value in enumerate(
                        all_candidate_values[
                            row_index
                        ]
                    ):
                        row[
                            f"candidate_{candidate_index}_total"
                        ] = float(
                            value
                        )

                    candidate_selection_rows.append(
                        row
                    )

            mixed_candidate_stack = torch.cat(
                [
                    selected_stacks_by_scale[
                        scale
                    ]
                    for scale in candidate_scales
                ],
                dim=0,
            )

            mixed_oracle = select_oracle_signal(
                signal_candidates=mixed_candidate_stack,
                target_signal=selected_target,
                action=candidate_action,
            )

            mixed_oracle_signal = deterministic_signal.clone()
            mixed_oracle_signal[
                candidate_action_mask
            ] = mixed_oracle[
                "signal"
            ]

            add_signal_metrics(
                stores[
                    mixed_scale_oracle_method
                ],
                mixed_oracle_signal,
                batch,
            )

            mixed_indices = (
                mixed_oracle[
                    "index"
                ]
                .detach()
                .cpu()
                .tolist()
            )
            mixed_oracle_values = (
                mixed_oracle[
                    "scores"
                ][
                    "total"
                ]
                .detach()
                .cpu()
                .tolist()
            )
            mixed_candidate_values = (
                mixed_oracle[
                    "candidate_scores"
                ][
                    "total"
                ]
                .detach()
                .cpu()
                .T
                .tolist()
            )

            for row_index, sample_id in enumerate(
                selected_sample_ids
            ):
                pool_index = int(
                    mixed_indices[
                        row_index
                    ]
                )
                scale_index = (
                    pool_index
                    // int(
                        args.num_samples
                    )
                )
                selected_candidate_index = (
                    pool_index
                    % int(
                        args.num_samples
                    )
                )
                selected_scale = float(
                    candidate_scales[
                        scale_index
                    ]
                )
                deterministic_value = float(
                    deterministic_values[
                        row_index
                    ]
                )
                oracle_value = float(
                    mixed_oracle_values[
                        row_index
                    ]
                )

                row = {
                    "sample_id": sample_id,
                    "action": candidate_action,
                    "num_scales": int(
                        len(
                            candidate_scales
                        )
                    ),
                    "num_candidates_per_scale": int(
                        args.num_samples
                    ),
                    "total_pool_size": int(
                        len(
                            candidate_scales
                        )
                        * args.num_samples
                    ),
                    "selected_pool_index": pool_index,
                    "selected_residual_scale": selected_scale,
                    "selected_candidate_index": selected_candidate_index,
                    "deterministic_total": deterministic_value,
                    "oracle_total": oracle_value,
                    "oracle_improvement_vs_deterministic_percent": float(
                        (
                            deterministic_value
                            - oracle_value
                        )
                        / max(
                            abs(
                                deterministic_value
                            ),
                            1e-12,
                        )
                        * 100.0
                    ),
                }

                pool_values = mixed_candidate_values[
                    row_index
                ]

                for scale_index, scale in enumerate(
                    candidate_scales
                ):
                    start = (
                        scale_index
                        * int(
                            args.num_samples
                        )
                    )

                    for candidate_index in range(
                        int(
                            args.num_samples
                        )
                    ):
                        row[
                            f"scale_{scale:.2f}_candidate_"
                            f"{candidate_index}_total"
                        ] = float(
                            pool_values[
                                start
                                + candidate_index
                            ]
                        )

                mixed_scale_selection_rows.append(
                    row
                )

        else:
            for method_name in candidate_method_names:
                add_signal_metrics(
                    stores[
                        method_name
                    ],
                    deterministic_signal,
                    batch,
                )

        for scale in evaluation_scales:
            method_name = (
                f"signal_residual_scale_{scale:.2f}"
            )

            stack = sampled_by_scale[
                scale
            ]

            for action_name in ACTION_NAMES:
                selected = (
                    stochastic_action
                    == ACTION_TO_ID[
                        action_name
                    ]
                )

                if not bool(
                    selected.any()
                ):
                    continue

                length = ACTION_VALID_LENGTH[
                    action_name
                ]

                action_samples = [
                    sample[
                        selected,
                        :,
                        :length,
                    ]
                    for sample in stack
                ]

                diversity[
                    method_name
                ][
                    action_name
                ].extend(
                    pairwise_l1(
                        action_samples
                    )
                )

    metrics = {
        method_name: summarize_signal_store(
            store
        )
        for method_name, store in (
            stores.items()
        )
    }

    if (
        not candidate_selection_rows
        or not mixed_scale_selection_rows
    ):
        raise RuntimeError(
            "Validation split contains no samples for candidate selection."
        )

    candidate_selection_frame = pd.DataFrame(
        candidate_selection_rows
    )

    candidate_selection_table = (
        output
        / "candidate_selection_oracle_table.csv"
    )

    mixed_scale_selection_frame = pd.DataFrame(
        mixed_scale_selection_rows
    )

    mixed_scale_selection_table = (
        output
        / "candidate_selection_mixed_scale_oracle_table.csv"
    )

    candidate_selection_frame.to_csv(
        candidate_selection_table,
        index=False,
        encoding="utf-8-sig",
    )

    mixed_scale_selection_frame.to_csv(
        mixed_scale_selection_table,
        index=False,
        encoding="utf-8-sig",
    )

    diversity_summary = {}

    for method_name, action_values in (
        diversity.items()
    ):
        tap = float(
            np.mean(
                action_values[
                    "tap"
                ]
            )
        )

        slide = float(
            np.mean(
                action_values[
                    "slide"
                ]
            )
        )

        diversity_summary[
            method_name
        ] = {
            "tap_pairwise_l1": tap,
            "slide_pairwise_l1": slide,
            "macro_pairwise_l1": (
                tap
                + slide
            )
            / 2.0,
        }

    deterministic = metrics[
        "deterministic"
    ]

    comparisons = {}

    for method_name in method_names[
        1:
    ]:
        current = metrics[
            method_name
        ]

        comparisons[
            f"{method_name}_vs_deterministic"
        ] = {
            "macro_signal_total_delta": float(
                current[
                    "macro_signal_total"
                ]
                - deterministic[
                    "macro_signal_total"
                ]
            ),
            "macro_signal_mae_delta": float(
                current[
                    "macro_signal_mae"
                ]
                - deterministic[
                    "macro_signal_mae"
                ]
            ),
            "tap_signal_total_delta": float(
                current[
                    "tap_signal_total"
                ]
                - deterministic[
                    "tap_signal_total"
                ]
            ),
            "slide_signal_total_delta": float(
                current[
                    "slide_signal_total"
                ]
                - deterministic[
                    "slide_signal_total"
                ]
            ),
            "tap_stft_delta": float(
                current[
                    "tap_stft"
                ]
                - deterministic[
                    "tap_stft"
                ]
            ),
            "slide_stft_delta": float(
                current[
                    "slide_stft"
                ]
                - deterministic[
                    "slide_stft"
                ]
            ),
            "tap_high_waveform_delta": float(
                current[
                    "tap_high_waveform"
                ]
                - deterministic[
                    "tap_high_waveform"
                ]
            ),
            "slide_high_waveform_delta": float(
                current[
                    "slide_high_waveform"
                ]
                - deterministic[
                    "slide_high_waveform"
                ]
            ),
        }

    plain_reference = None

    if (
        args.plain_evaluation_summary
        is not None
        and args.plain_evaluation_summary.is_file()
    ):
        payload = json.loads(
            args.plain_evaluation_summary.read_text(
                encoding="utf-8"
            )
        )

        plain_reference = (
            payload.get(
                "methods",
                {},
            ).get(
                "conditional_diffusion"
            )
        )

    best_fidelity_method = min(
        scale_method_names,
        key=lambda name: metrics[
            name
        ][
            "macro_signal_total"
        ],
    )

    candidate_metric_prefix = (
        f"{candidate_action}_signal"
    )

    deterministic_candidate_total = float(
        metrics[
            "deterministic"
        ][
            f"{candidate_metric_prefix}_total"
        ]
    )
    fidelity_tolerance_percent = 5.0
    per_scale_oracle = {}

    for candidate_scale in candidate_scales:
        scale_frame = candidate_selection_frame[
            np.isclose(
                candidate_selection_frame[
                    "residual_scale"
                ].to_numpy(),
                candidate_scale,
            )
        ]

        random_candidate_total = float(
            metrics[
                candidate_random_methods[
                    candidate_scale
                ]
            ][
                f"{candidate_metric_prefix}_total"
            ]
        )
        oracle_candidate_total = float(
            metrics[
                candidate_oracle_methods[
                    candidate_scale
                ]
            ][
                f"{candidate_metric_prefix}_total"
            ]
        )

        diversity_method = (
            f"signal_residual_scale_{candidate_scale:.2f}"
        )
        mean_candidate_total = float(
            metrics[
                diversity_method
            ][
                f"{candidate_metric_prefix}_total"
            ]
        )

        selected_counts = {
            str(int(index)): int(count)
            for index, count in (
                scale_frame[
                    "selected_candidate_index"
                ]
                .value_counts()
                .sort_index()
                .items()
            )
        }

        per_scale_oracle[
            f"{candidate_scale:.2f}"
        ] = {
            "residual_scale": candidate_scale,
            "random_candidate_total": random_candidate_total,
            "mean_candidate_total_over_all_samples": (
                mean_candidate_total
            ),
            "oracle_total": oracle_candidate_total,
            "random_degradation_vs_deterministic_percent": float(
                (
                    random_candidate_total
                    - deterministic_candidate_total
                )
                / max(
                    abs(
                        deterministic_candidate_total
                    ),
                    1e-12,
                )
                * 100.0
            ),
            "random_within_5_percent_fidelity_tolerance": bool(
                random_candidate_total
                <= deterministic_candidate_total
                * (
                    1.0
                    + fidelity_tolerance_percent
                    / 100.0
                )
            ),
            "mean_candidate_degradation_vs_deterministic_percent": float(
                (
                    mean_candidate_total
                    - deterministic_candidate_total
                )
                / max(
                    abs(
                        deterministic_candidate_total
                    ),
                    1e-12,
                )
                * 100.0
            ),
            "mean_candidate_within_5_percent_fidelity_tolerance": bool(
                mean_candidate_total
                <= deterministic_candidate_total
                * (
                    1.0
                    + fidelity_tolerance_percent
                    / 100.0
                )
            ),
            "oracle_improvement_vs_random_percent": float(
                (
                    random_candidate_total
                    - oracle_candidate_total
                )
                / max(
                    abs(
                        random_candidate_total
                    ),
                    1e-12,
                )
                * 100.0
            ),
            "oracle_improvement_vs_deterministic_percent": float(
                (
                    deterministic_candidate_total
                    - oracle_candidate_total
                )
                / max(
                    abs(
                        deterministic_candidate_total
                    ),
                    1e-12,
                )
                * 100.0
            ),
            "oracle_beats_deterministic_sample_rate": float(
                np.mean(
                    scale_frame[
                        "oracle_total"
                    ].to_numpy()
                    < scale_frame[
                        "deterministic_total"
                    ].to_numpy()
                )
            ),
            "candidate_pairwise_l1": float(
                diversity_summary[
                    diversity_method
                ][
                    f"{candidate_action}_pairwise_l1"
                ]
            ),
            "selected_candidate_counts": selected_counts,
            "selection_headroom_confirmed": bool(
                oracle_candidate_total
                < random_candidate_total
                and oracle_candidate_total
                < deterministic_candidate_total
            ),
        }

    fidelity_eligible_scales = [
        scale_key
        for scale_key, item in per_scale_oracle.items()
        if item[
            "mean_candidate_within_5_percent_fidelity_tolerance"
        ]
        and item[
            "candidate_pairwise_l1"
        ]
        > 0.0
    ]

    best_fidelity_diversity_tradeoff_scale = None

    if fidelity_eligible_scales:
        best_fidelity_diversity_tradeoff_scale = max(
            fidelity_eligible_scales,
            key=lambda scale_key: per_scale_oracle[
                scale_key
            ][
                "candidate_pairwise_l1"
            ],
        )

    best_random_candidate_total = min(
        item[
            "random_candidate_total"
        ]
        for item in per_scale_oracle.values()
    )
    mixed_oracle_total = float(
        metrics[
            mixed_scale_oracle_method
        ][
            f"{candidate_metric_prefix}_total"
        ]
    )

    mixed_selected_scale_counts = {
        f"{float(scale):.2f}": int(count)
        for scale, count in (
            mixed_scale_selection_frame[
                "selected_residual_scale"
            ]
            .value_counts()
            .sort_index()
            .items()
        )
    }
    mixed_selected_candidate_counts = {
        str(int(index)): int(count)
        for index, count in (
            mixed_scale_selection_frame[
                "selected_candidate_index"
            ]
            .value_counts()
            .sort_index()
            .items()
        )
    }

    mixed_scale_oracle = {
        "pool_size": int(
            len(
                candidate_scales
            )
            * args.num_samples
        ),
        "oracle_total": mixed_oracle_total,
        "best_single_scale_random_total": (
            best_random_candidate_total
        ),
        "oracle_improvement_vs_best_random_percent": float(
            (
                best_random_candidate_total
                - mixed_oracle_total
            )
            / max(
                abs(
                    best_random_candidate_total
                ),
                1e-12,
            )
            * 100.0
        ),
        "oracle_improvement_vs_deterministic_percent": float(
            (
                deterministic_candidate_total
                - mixed_oracle_total
            )
            / max(
                abs(
                    deterministic_candidate_total
                ),
                1e-12,
            )
            * 100.0
        ),
        "oracle_beats_deterministic_sample_rate": float(
            np.mean(
                mixed_scale_selection_frame[
                    "oracle_total"
                ].to_numpy()
                < mixed_scale_selection_frame[
                    "deterministic_total"
                ].to_numpy()
            )
        ),
        "selected_scale_counts": mixed_selected_scale_counts,
        "selected_candidate_counts": mixed_selected_candidate_counts,
        "selection_headroom_confirmed": bool(
            mixed_oracle_total
            < best_random_candidate_total
            and mixed_oracle_total
            < deterministic_candidate_total
        ),
    }

    candidate_selection_summary = {
        "scope": "Validation-only multi-scale upper-bound analysis",
        "deployable": False,
        "ground_truth_used_for_selection": True,
        "action": candidate_action,
        "candidate_residual_scales": candidate_scales,
        "num_candidates_per_scale": int(
            args.num_samples
        ),
        "num_evaluated_samples": int(
            len(
                mixed_scale_selection_frame
            )
        ),
        "random_candidate_policy": (
            "candidate index 0 under the fixed evaluation seed"
        ),
        "oracle_objective": (
            "minimum action_reconstruction_loss total_per_sample"
        ),
        "deterministic_total": deterministic_candidate_total,
        "fidelity_tolerance_percent": fidelity_tolerance_percent,
        "per_scale": per_scale_oracle,
        "mixed_scale_oracle": mixed_scale_oracle,
        "best_fidelity_diversity_tradeoff_scale": (
            best_fidelity_diversity_tradeoff_scale
        ),
        "selection_headroom_confirmed": mixed_scale_oracle[
            "selection_headroom_confirmed"
        ],
        "per_scale_table": candidate_selection_table.name,
        "mixed_scale_table": mixed_scale_selection_table.name,
    }

    result = {
        "completed": True,
        "test_used": False,
        "evaluation_split": "val",
        "experiment": (
            "Decoder-aware high-frequency signal residual diffusion"
        ),
        "stochastic_actions": [
            "tap",
            "slide",
        ],
        "press_policy": (
            "deterministic Generator+Codec output"
        ),
        "residual_definition": (
            "target normalized acceleration signal minus frozen "
            "deterministic Generator+Codec normalized acceleration signal"
        ),
        "condition": (
            "structured semantics + action + control + control mask + "
            "deterministic high-frequency signal"
        ),
        "ddim_steps": int(
            args.ddim_steps
        ),
        "num_samples_per_condition": int(
            args.num_samples
        ),
        "residual_scales": (
            evaluation_scales
        ),
        "methods": metrics,
        "final_signal_high_frequency_diversity": (
            diversity_summary
        ),
        "comparisons": comparisons,
        "candidate_selection_oracle": (
            candidate_selection_summary
        ),
        "plain_z_high_diffusion_reference": (
            plain_reference
        ),
        "best_validation_fidelity_scale_method": (
            best_fidelity_method
        ),
        "decision_rule": (
            "A useful STEP 6 model should retain non-zero final-signal "
            "diversity while keeping random-candidate fidelity within the "
            "declared 5 percent tolerance of the deterministic baseline. "
            "Multi-scale selection headroom is confirmed only when the "
            "mixed-scale Validation Oracle beats both the best single-scale "
            "random candidate and the deterministic baseline. Oracle results "
            "are an upper bound and must never be reported as deployable Test "
            "performance."
        ),
    }

    (
        output
        / "evaluation_summary.json"
    ).write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )


def main():
    args = parse_args()

    if args.mode == "train":
        train(
            args
        )
    else:
        evaluate(
            args
        )


if __name__ == "__main__":
    main()
