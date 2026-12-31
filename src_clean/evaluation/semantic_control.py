# -*- coding: utf-8 -*-
"""
实验四：最终 Shared-High 模型语义可控性验证（Validation only）

最终模型：
    材料级全局表征
  + 样本特异低频动态表征
  + 动作级共享高频原型

本实验：
- 不训练；
- 不使用 Test；
- 固定最终 codec（best epoch=194）；
- 固定最终 Stage-2 generator（seed=2028）；
- 每次只改变一个动作可观测语义维度；
- 语义 low/mid/high 水平只从 TRAIN 实际支持值中选取；
- 在 Validation 上评价语义变化是否引起方向一致的响应变化。

同时自动输出：
1. 10 个语义维度的完整汇总；
2. 每个样本的 low/mid/high 曲线；
3. 代表性三维度（impact_strength / impact_vibration /
   sliding_vibration）的 Origin 相对变化均值与 SE；
4. 10 张趋势预览图。
"""

from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
from src_clean.training import train_generator_stage2 as gf

from src_clean.models.final_codec_adapter import (
    load_final_shared_high_codec,
)


# ============================================================
# 锁定的最终模型路径
# ============================================================

CODEC_CHECKPOINT = (
    config.RUN_ROOT
    / "experiment3_shared_high_final"
    / "final_shared_high_200"
    / "best_shared_high_experiment3_final_shared_high.pt"
)

LATENT_ROOT = (
    config.DATA_ROOT
    / "latents_shared_high_final200"
)

STAGE1_ROOT = (
    config.RUN_ROOT
    / "generator_latent_shared_high_final200_seed2028"
)

LATENT_NORMALIZATION = (
    STAGE1_ROOT
    / "latent_normalization_train_only.npz"
)

GENERATOR_CHECKPOINT = (
    config.RUN_ROOT
    / "generator_stage2_shared_high_final200_seed2028"
    / "best_semantic_haptic_generator_stage2.pt"
)

OUTPUT_ROOT = (
    config.REPORT_ROOT
    / "semantic_control_final_shared_high"
)


# ============================================================
# 实验设置
# ============================================================

SEED = 2028
BATCH_SIZE = 32
NUM_WORKERS = 0
FS_HZ = 10000.0
EPS = 1e-8

ACTION_TO_ID = {
    "press": 0,
    "tap": 1,
    "slide": 2,
}

# action, semantic index, semantic name, response feature
SEMANTIC_SPECS = [
    (
        "press",
        0,
        "firmness",
        "normalized_stiffness_proxy",
    ),
    (
        "press",
        1,
        "springiness",
        "indentation_recovery_proxy",
    ),
    (
        "tap",
        2,
        "impact_strength",
        "normalized_peak_force_proxy",
    ),
    (
        "tap",
        3,
        "impact_vibration",
        "acceleration_rms_proxy",
    ),
    (
        "tap",
        4,
        "impact_frequency",
        "acceleration_spectral_centroid_hz",
    ),
    (
        "tap",
        5,
        "impact_sustain",
        "post_impact_sustain_ratio",
    ),
    (
        "slide",
        6,
        "friction",
        "normalized_tangential_force_magnitude",
    ),
    (
        "slide",
        7,
        "sliding_vibration",
        "acceleration_rms_proxy",
    ),
    (
        "slide",
        8,
        "sliding_frequency",
        "acceleration_spectral_centroid_hz",
    ),
    (
        "slide",
        9,
        "friction_variability",
        "tangential_force_variability_proxy",
    ),
]

REPRESENTATIVE_DIMS = [
    (
        "tap",
        "impact_strength",
        "Tap Impact Strength",
    ),
    (
        "tap",
        "impact_vibration",
        "Tap Impact Vibration",
    ),
    (
        "slide",
        "sliding_vibration",
        "Slide Sliding Vibration",
    ),
]

CHANNEL = {
    "normal_force": 0,
    "tangential_force": 1,
    "indentation": 2,
    "acceleration_x": 3,
    "acceleration_y": 4,
    "acceleration_z": 5,
}


# ============================================================
# 基础工具
# ============================================================

def require(
    path: Path,
    name: str,
) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"\n{name} 不存在：\n{path}\n"
        )


def set_seed(
    seed: int,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_supported_three_levels(
    values: np.ndarray,
):
    """
    只从 TRAIN 中真实出现的语义值选择 low/mid/high。
    近似选择 25%、50%、75% 支持点。
    """
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    values = values[
        np.isfinite(values)
    ]

    unique = np.unique(values)

    if len(unique) == 0:
        raise ValueError(
            "No finite TRAIN semantic values."
        )

    if len(unique) == 1:
        return [
            float(unique[0]),
        ] * 3

    if len(unique) == 2:
        return [
            float(unique[0]),
            float(unique[0]),
            float(unique[1]),
        ]

    positions = [
        0.25,
        0.50,
        0.75,
    ]

    indices = [
        int(
            round(
                q
                * (
                    len(unique)
                    - 1
                )
            )
        )
        for q in positions
    ]

    levels = [
        float(
            unique[index]
        )
        for index in indices
    ]

    if len(
        set(levels)
    ) < 3:
        levels = [
            float(unique[0]),
            float(
                unique[
                    len(unique)
                    // 2
                ]
            ),
            float(unique[-1]),
        ]

    return levels


def valid_length(
    time_mask_1d: np.ndarray,
    max_len: int,
) -> int:
    x = np.asarray(
        time_mask_1d
    ).reshape(-1)

    n = int(
        np.sum(
            x > 0.5
        )
    )

    return max(
        1,
        min(
            n,
            max_len,
        ),
    )


def acceleration_magnitude(
    signal: np.ndarray,
) -> np.ndarray:
    acceleration = signal[
        CHANNEL["acceleration_x"]:
        CHANNEL["acceleration_z"]
        + 1
    ]

    return np.sqrt(
        np.sum(
            np.square(
                acceleration
            ),
            axis=0,
        )
    )


def spectral_centroid_hz(
    x: np.ndarray,
    fs_hz: float = FS_HZ,
) -> float:
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    if x.size < 4:
        return float(
            "nan"
        )

    x = (
        x
        - np.mean(x)
    )

    power = (
        np.abs(
            np.fft.rfft(x)
        )
        ** 2
    )

    frequencies = np.fft.rfftfreq(
        x.size,
        d=1.0
        / fs_hz,
    )

    denominator = float(
        np.sum(power)
    )

    if denominator <= EPS:
        return 0.0

    return float(
        np.sum(
            frequencies
            * power
        )
        / denominator
    )


# ============================================================
# 10 个语义维度对应的响应代理
# ============================================================

def normalized_stiffness_proxy(
    signal: np.ndarray,
) -> float:
    force = signal[
        CHANNEL[
            "normal_force"
        ]
    ]

    indentation = signal[
        CHANNEL[
            "indentation"
        ]
    ]

    force_amp = float(
        np.max(force)
        - np.min(force)
    )

    indentation_amp = float(
        np.max(indentation)
        - np.min(indentation)
    )

    return (
        force_amp
        / (
            indentation_amp
            + EPS
        )
    )


def indentation_recovery_proxy(
    signal: np.ndarray,
) -> float:
    indentation = np.asarray(
        signal[
            CHANNEL[
                "indentation"
            ]
        ],
        dtype=np.float64,
    )

    n = len(
        indentation
    )

    if n < 10:
        return float(
            "nan"
        )

    head = max(
        1,
        int(
            round(
                0.10
                * n
            )
        ),
    )

    tail = max(
        1,
        int(
            round(
                0.10
                * n
            )
        ),
    )

    baseline = float(
        np.median(
            indentation[
                :head
            ]
        )
    )

    deviation = np.abs(
        indentation
        - baseline
    )

    peak_index = int(
        np.argmax(
            deviation
        )
    )

    peak_deviation = float(
        deviation[
            peak_index
        ]
    )

    final_level = float(
        np.median(
            indentation[
                -tail:
            ]
        )
    )

    residual_deviation = abs(
        final_level
        - baseline
    )

    if peak_deviation <= EPS:
        return 0.0

    return float(
        1.0
        - residual_deviation
        / (
            peak_deviation
            + EPS
        )
    )


def acceleration_rms_proxy(
    signal: np.ndarray,
) -> float:
    acceleration = signal[
        CHANNEL["acceleration_x"]:
        CHANNEL["acceleration_z"]
        + 1
    ]

    return float(
        np.sqrt(
            np.mean(
                np.square(
                    acceleration
                )
            )
        )
    )


def post_impact_sustain_ratio(
    signal: np.ndarray,
) -> float:
    magnitude = acceleration_magnitude(
        signal
    )

    n = len(
        magnitude
    )

    if n < 20:
        return float(
            "nan"
        )

    peak = int(
        np.argmax(
            np.abs(
                magnitude
            )
        )
    )

    post = magnitude[
        peak:
    ]

    if len(post) < 10:
        return 0.0

    early_end = max(
        2,
        int(
            round(
                0.25
                * len(post)
            )
        ),
    )

    late_start = min(
        len(post)
        - 1,
        max(
            early_end,
            int(
                round(
                    0.60
                    * len(post)
                )
            ),
        ),
    )

    early = post[
        :early_end
    ]

    late = post[
        late_start:
    ]

    early_rms = float(
        np.sqrt(
            np.mean(
                np.square(
                    early
                )
            )
        )
    )

    late_rms = (
        float(
            np.sqrt(
                np.mean(
                    np.square(
                        late
                    )
                )
            )
        )
        if len(late)
        else 0.0
    )

    return (
        late_rms
        / (
            early_rms
            + EPS
        )
    )


def tangential_force_variability_proxy(
    signal: np.ndarray,
) -> float:
    tangential = np.asarray(
        signal[
            CHANNEL[
                "tangential_force"
            ]
        ],
        dtype=np.float64,
    )

    scale = float(
        np.mean(
            np.abs(
                tangential
            )
        )
    )

    return float(
        np.std(
            tangential
        )
        / (
            scale
            + EPS
        )
    )


def extract_feature(
    action: str,
    semantic_name: str,
    signal: np.ndarray,
) -> float:
    if (
        action == "press"
        and semantic_name
        == "firmness"
    ):
        return normalized_stiffness_proxy(
            signal
        )

    if (
        action == "press"
        and semantic_name
        == "springiness"
    ):
        return indentation_recovery_proxy(
            signal
        )

    if (
        action == "tap"
        and semantic_name
        == "impact_strength"
    ):
        return float(
            np.max(
                np.abs(
                    signal[
                        CHANNEL[
                            "normal_force"
                        ]
                    ]
                )
            )
        )

    if (
        action == "tap"
        and semantic_name
        == "impact_vibration"
    ):
        return acceleration_rms_proxy(
            signal
        )

    if (
        action == "tap"
        and semantic_name
        == "impact_frequency"
    ):
        return spectral_centroid_hz(
            acceleration_magnitude(
                signal
            )
        )

    if (
        action == "tap"
        and semantic_name
        == "impact_sustain"
    ):
        return post_impact_sustain_ratio(
            signal
        )

    if (
        action == "slide"
        and semantic_name
        == "friction"
    ):
        return float(
            np.mean(
                np.abs(
                    signal[
                        CHANNEL[
                            "tangential_force"
                        ]
                    ]
                )
            )
        )

    if (
        action == "slide"
        and semantic_name
        == "sliding_vibration"
    ):
        return acceleration_rms_proxy(
            signal
        )

    if (
        action == "slide"
        and semantic_name
        == "sliding_frequency"
    ):
        return spectral_centroid_hz(
            acceleration_magnitude(
                signal
            )
        )

    if (
        action == "slide"
        and semantic_name
        == "friction_variability"
    ):
        return tangential_force_variability_proxy(
            signal
        )

    raise KeyError(
        (
            action,
            semantic_name,
        )
    )


# ============================================================
# 统计工具
# ============================================================

def rank_corr_three(
    values,
) -> float:
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if not np.all(
        np.isfinite(
            values
        )
    ):
        return float(
            "nan"
        )

    if np.allclose(
        values,
        values[0],
    ):
        return 0.0

    x_rank = np.asarray(
        [
            1.0,
            2.0,
            3.0,
        ]
    )

    y_rank = (
        pd.Series(
            values
        )
        .rank(
            method="average"
        )
        .to_numpy(
            dtype=float
        )
    )

    sx = float(
        np.std(
            x_rank
        )
    )

    sy = float(
        np.std(
            y_rank
        )
    )

    if (
        sx <= EPS
        or sy <= EPS
    ):
        return 0.0

    return float(
        np.corrcoef(
            x_rank,
            y_rank,
        )[
            0,
            1
        ]
    )


def cohens_d_paired(
    low,
    high,
) -> float:
    low = np.asarray(
        low,
        dtype=np.float64,
    )

    high = np.asarray(
        high,
        dtype=np.float64,
    )

    delta = (
        high
        - low
    )

    if len(delta) < 2:
        return float(
            "nan"
        )

    standard_deviation = float(
        np.std(
            delta,
            ddof=1,
        )
    )

    if standard_deviation <= EPS:
        return 0.0

    return float(
        np.mean(
            delta
        )
        / standard_deviation
    )


def to_device(
    batch,
    device,
):
    output = {}

    for key, value in batch.items():
        if torch.is_tensor(
            value
        ):
            output[key] = value.to(
                device,
                non_blocking=True,
            )
        else:
            output[key] = value

    return output


def sample_ids_for_selected(
    batch,
    selected_cpu,
):
    ids = batch[
        "sample_id"
    ]

    return [
        str(
            ids[index]
        )
        for index, keep in enumerate(
            selected_cpu.tolist()
        )
        if keep
    ]


def material_ids_for_selected(
    batch,
    selected,
):
    return (
        batch[
            "material_id"
        ][
            selected
        ]
        .detach()
        .cpu()
        .numpy()
        .astype(int)
        .tolist()
    )


# ============================================================
# 单个语义维度 sweep
# ============================================================

@torch.no_grad()
def run_one_dimension(
    spec,
    levels,
    generator,
    codec,
    latent_stats,
    val_loader,
    device,
):
    (
        action,
        dim_index,
        semantic_name,
        feature_name,
    ) = spec

    action_id = ACTION_TO_ID[
        action
    ]

    curve_rows = []
    sensitivity_rows = []

    generator.eval()
    codec.eval()

    for batch in val_loader:
        batch = to_device(
            batch,
            device,
        )

        selected = (
            batch[
                "action_id"
            ]
            == action_id
        )

        if not bool(
            selected.any()
        ):
            continue

        selected_cpu = (
            selected
            .detach()
            .cpu()
        )

        ids = sample_ids_for_selected(
            batch,
            selected_cpu,
        )

        materials = material_ids_for_selected(
            batch,
            selected,
        )

        action_ids = batch[
            "action_id"
        ][
            selected
        ]

        control = batch[
            "control"
        ][
            selected
        ]

        control_mask = batch[
            "control_mask"
        ][
            selected
        ]

        time_mask = batch[
            "time_mask"
        ][
            selected
        ]

        channel_mask = batch[
            "channel_mask"
        ][
            selected
        ]

        predictions = {}
        reconstructions = {}

        for (
            level_name,
            semantic_value,
        ) in zip(
            [
                "low",
                "mid",
                "high",
            ],
            levels,
        ):
            semantic = batch[
                "semantic"
            ][
                selected
            ].clone()

            semantic[
                :,
                dim_index
            ] = float(
                semantic_value
            )

            prediction_normalized = generator(
                semantic,
                action_ids,
                control,
                control_mask,
            )

            prediction_raw = gf.denormalize_prediction(
                prediction_normalized,
                action_ids,
                latent_stats,
            )

            factors = {
                "z_material": prediction_raw[
                    "z_material"
                ],
                "z_low": prediction_raw[
                    "z_low"
                ],
                # The final codec adapter ignores this predicted z_high and
                # replaces it by the learned action-specific shared prototype.
                "z_high": prediction_raw[
                    "z_high"
                ],
            }

            reconstruction = codec.decode_action(
                action,
                factors,
                time_mask,
                channel_mask,
            )

            predictions[
                level_name
            ] = prediction_normalized

            reconstructions[
                level_name
            ] = reconstruction

            reconstruction_np = (
                reconstruction
                .detach()
                .float()
                .cpu()
                .numpy()
            )

            time_mask_np = (
                time_mask
                .detach()
                .float()
                .cpu()
                .numpy()
            )

            for (
                local_index,
                sample_id,
            ) in enumerate(
                ids
            ):
                n = valid_length(
                    time_mask_np[
                        local_index
                    ],
                    reconstruction_np.shape[
                        -1
                    ],
                )

                signal = reconstruction_np[
                    local_index,
                    :,
                    :n,
                ]

                value = extract_feature(
                    action,
                    semantic_name,
                    signal,
                )

                curve_rows.append(
                    {
                        "sample_id": sample_id,
                        "material_id": int(
                            materials[
                                local_index
                            ]
                        ),
                        "action": action,
                        "semantic_dimension": semantic_name,
                        "semantic_index": int(
                            dim_index
                        ),
                        "semantic_level": level_name,
                        "semantic_value": float(
                            semantic_value
                        ),
                        "response_feature": feature_name,
                        "response_value": float(
                            value
                        ),
                    }
                )

        # Low -> High sensitivity.
        # Effective shared high prototype is identical across semantic levels,
        # hence its effective low/high difference is exactly zero.
        for (
            local_index,
            sample_id,
        ) in enumerate(
            ids
        ):
            row = {
                "sample_id": sample_id,
                "material_id": int(
                    materials[
                        local_index
                    ]
                ),
                "action": action,
                "semantic_dimension": semantic_name,
            }

            for key in [
                "z_material",
                "z_low",
            ]:
                low = predictions[
                    "low"
                ][
                    key
                ][
                    local_index
                ]

                high = predictions[
                    "high"
                ][
                    key
                ][
                    local_index
                ]

                row[
                    f"{key}_low_high_l1"
                ] = float(
                    torch.mean(
                        torch.abs(
                            high
                            - low
                        )
                    )
                    .detach()
                    .cpu()
                )

            # Diagnostic only: generator may still emit a z_high tensor,
            # but it is not used by the final Shared-High decoder.
            predicted_low_high = (
                predictions[
                    "high"
                ][
                    "z_high"
                ][
                    local_index
                ]
                - predictions[
                    "low"
                ][
                    "z_high"
                ][
                    local_index
                ]
            )

            row[
                "unused_predicted_z_high_low_high_l1"
            ] = float(
                torch.mean(
                    torch.abs(
                        predicted_low_high
                    )
                )
                .detach()
                .cpu()
            )

            row[
                "effective_shared_high_low_high_l1"
            ] = 0.0

            low_signal = reconstructions[
                "low"
            ][
                local_index
            ]

            high_signal = reconstructions[
                "high"
            ][
                local_index
            ]

            row[
                "signal_low_high_l1"
            ] = float(
                torch.mean(
                    torch.abs(
                        high_signal
                        - low_signal
                    )
                )
                .detach()
                .cpu()
            )

            sensitivity_rows.append(
                row
            )

    return (
        curve_rows,
        sensitivity_rows,
    )


def summarize_dimension(
    frame: pd.DataFrame,
    sensitivity: pd.DataFrame,
):
    semantic_dimension = str(
        frame[
            "semantic_dimension"
        ].iloc[
            0
        ]
    )

    action = str(
        frame[
            "action"
        ].iloc[
            0
        ]
    )

    response_feature = str(
        frame[
            "response_feature"
        ].iloc[
            0
        ]
    )

    pivot = frame.pivot_table(
        index=[
            "sample_id",
            "material_id",
        ],
        columns="semantic_level",
        values="response_value",
        aggfunc="first",
    ).dropna(
        subset=[
            "low",
            "mid",
            "high",
        ]
    )

    low = pivot[
        "low"
    ].to_numpy(
        dtype=float
    )

    mid = pivot[
        "mid"
    ].to_numpy(
        dtype=float
    )

    high = pivot[
        "high"
    ].to_numpy(
        dtype=float
    )

    monotonic = (
        (
            low
            <= mid
        )
        & (
            mid
            <= high
        )
    )

    per_sample_rho = np.asarray(
        [
            rank_corr_three(
                [
                    a,
                    b,
                    c,
                ]
            )
            for a, b, c in zip(
                low,
                mid,
                high,
            )
        ],
        dtype=float,
    )

    level_values = (
        frame[
            [
                "semantic_level",
                "semantic_value",
            ]
        ]
        .drop_duplicates()
        .set_index(
            "semantic_level"
        )[
            "semantic_value"
        ]
        .to_dict()
    )

    summary = {
        "action": action,
        "semantic_dimension": semantic_dimension,
        "response_feature": response_feature,
        "validation_samples": int(
            len(pivot)
        ),
        "semantic_low": float(
            level_values[
                "low"
            ]
        ),
        "semantic_mid": float(
            level_values[
                "mid"
            ]
        ),
        "semantic_high": float(
            level_values[
                "high"
            ]
        ),
        "feature_low_mean": float(
            np.mean(
                low
            )
        ),
        "feature_mid_mean": float(
            np.mean(
                mid
            )
        ),
        "feature_high_mean": float(
            np.mean(
                high
            )
        ),
        "feature_low_std": (
            float(
                np.std(
                    low,
                    ddof=1,
                )
            )
            if len(low) > 1
            else 0.0
        ),
        "feature_mid_std": (
            float(
                np.std(
                    mid,
                    ddof=1,
                )
            )
            if len(mid) > 1
            else 0.0
        ),
        "feature_high_std": (
            float(
                np.std(
                    high,
                    ddof=1,
                )
            )
            if len(high) > 1
            else 0.0
        ),
        "low_to_high_mean_change": float(
            np.mean(
                high
                - low
            )
        ),
        "monotonic_increasing_fraction": float(
            np.mean(
                monotonic
            )
        ),
        "mean_per_sample_spearman_rho": float(
            np.nanmean(
                per_sample_rho
            )
        ),
        "paired_cohens_d_low_to_high": float(
            cohens_d_paired(
                low,
                high,
            )
        ),
    }

    if not sensitivity.empty:
        for key in [
            "z_material_low_high_l1",
            "z_low_low_high_l1",
            "effective_shared_high_low_high_l1",
            "signal_low_high_l1",
        ]:
            if key in sensitivity.columns:
                summary[
                    f"mean_{key}"
                ] = float(
                    sensitivity[
                        key
                    ].mean()
                )

    return summary


def plot_dimension(
    frame: pd.DataFrame,
    summary: dict,
    output: Path,
) -> None:
    order = [
        "low",
        "mid",
        "high",
    ]

    statistics = (
        frame
        .groupby(
            "semantic_level"
        )[
            "response_value"
        ]
        .agg(
            [
                "mean",
                "std",
                "count",
            ]
        )
        .reindex(
            order
        )
    )

    semantics = (
        frame[
            [
                "semantic_level",
                "semantic_value",
            ]
        ]
        .drop_duplicates()
        .set_index(
            "semantic_level"
        )
        .reindex(
            order
        )
    )

    x = semantics[
        "semantic_value"
    ].to_numpy(
        dtype=float
    )

    y = statistics[
        "mean"
    ].to_numpy(
        dtype=float
    )

    standard_error = (
        statistics[
            "std"
        ]
        .fillna(
            0.0
        )
        .to_numpy(
            dtype=float
        )
        / np.sqrt(
            np.maximum(
                statistics[
                    "count"
                ]
                .to_numpy(
                    dtype=float
                ),
                1.0,
            )
        )
    )

    plt.figure(
        figsize=(
            6.6,
            4.8,
        )
    )

    plt.errorbar(
        x,
        y,
        yerr=standard_error,
        marker="o",
        capsize=4,
    )

    plt.xlabel(
        f"{summary['semantic_dimension']} "
        "(train-supported level)"
    )

    plt.ylabel(
        summary[
            "response_feature"
        ]
    )

    plt.title(
        f"{summary['action'].capitalize()}: "
        f"{summary['semantic_dimension']} control"
    )

    plt.tight_layout()

    plt.savefig(
        output
        / (
            f"{summary['action']}_"
            f"{summary['semantic_dimension']}.png"
        ),
        dpi=220,
    )

    plt.close()


# ============================================================
# 精确生成 Origin 代表性三图的数据
# ============================================================

def export_representative_origin_data(
    curve_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    output: Path,
) -> pd.DataFrame:

    rows = []

    for (
        action,
        dimension,
        display_name,
    ) in REPRESENTATIVE_DIMS:

        subset = curve_df[
            (
                curve_df[
                    "action"
                ]
                == action
            )
            & (
                curve_df[
                    "semantic_dimension"
                ]
                == dimension
            )
        ].copy()

        if subset.empty:
            continue

        pivot = subset.pivot_table(
            index=[
                "sample_id",
                "material_id",
            ],
            columns="semantic_level",
            values="response_value",
            aggfunc="first",
        ).dropna(
            subset=[
                "low",
                "mid",
                "high",
            ]
        )

        low = pivot[
            "low"
        ].to_numpy(
            dtype=float
        )

        mid = pivot[
            "mid"
        ].to_numpy(
            dtype=float
        )

        high = pivot[
            "high"
        ].to_numpy(
            dtype=float
        )

        denominator = (
            np.abs(
                low
            )
            + EPS
        )

        relative = {
            "Low": np.zeros_like(
                low
            ),
            "Mid": (
                mid
                - low
            )
            / denominator
            * 100.0,
            "High": (
                high
                - low
            )
            / denominator
            * 100.0,
        }

        summary_row = summary_df[
            (
                summary_df[
                    "action"
                ]
                == action
            )
            & (
                summary_df[
                    "semantic_dimension"
                ]
                == dimension
            )
        ].iloc[
            0
        ]

        for level in [
            "Low",
            "Mid",
            "High",
        ]:
            values = relative[
                level
            ]

            mean_value = float(
                np.mean(
                    values
                )
            )

            if len(values) > 1:
                standard_error = float(
                    np.std(
                        values,
                        ddof=1,
                    )
                    / math.sqrt(
                        len(values)
                    )
                )
            else:
                standard_error = 0.0

            rows.append(
                {
                    "Panel": display_name,
                    "Action": action,
                    "Semantic Dimension": dimension,
                    "Level": level,
                    "Relative Response Change (%)": mean_value,
                    "SE (%)": standard_error,
                    "N": int(
                        len(values)
                    ),
                    "Monotonic Consistency": float(
                        summary_row[
                            "monotonic_increasing_fraction"
                        ]
                    ),
                    "Spearman rho": float(
                        summary_row[
                            "mean_per_sample_spearman_rho"
                        ]
                    ),
                }
            )

    result = pd.DataFrame(
        rows
    )

    result.to_csv(
        output
        / "representative_semantic_control_origin.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return result


# ============================================================
# 主程序
# ============================================================

def main() -> None:
    set_seed(
        SEED
    )

    require(
        CODEC_CHECKPOINT,
        "Final Shared-High codec checkpoint",
    )

    require(
        GENERATOR_CHECKPOINT,
        "Final Shared-High Stage-2 generator checkpoint",
    )

    require(
        LATENT_ROOT,
        "Final Shared-High latent root",
    )

    require(
        LATENT_NORMALIZATION,
        "Final Shared-High latent normalization",
    )

    output = OUTPUT_ROOT.resolve()

    if output.exists():
        shutil.rmtree(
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

    latent_stats = gf.load_latent_stats(
        LATENT_NORMALIZATION.resolve()
    )

    train_dataset = gf.SemanticSignalDataset(
        split="train",
        semantic_root=config.HAPTIC_SEMANTIC_ROOT.resolve(),
        manifest=config.CAPTION_MANIFEST.resolve(),
        signal_root=config.VIBRATION_ROOT.resolve(),
        signal_normalization=config.SIGNAL_NORMALIZATION.resolve(),
        latent_root=LATENT_ROOT.resolve(),
        latent_stats=latent_stats,
    )

    val_dataset = gf.SemanticSignalDataset(
        split="val",
        semantic_root=config.HAPTIC_SEMANTIC_ROOT.resolve(),
        manifest=config.CAPTION_MANIFEST.resolve(),
        signal_root=config.VIBRATION_ROOT.resolve(),
        signal_normalization=config.SIGNAL_NORMALIZATION.resolve(),
        latent_root=LATENT_ROOT.resolve(),
        latent_stats=latent_stats,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    generator, generator_checkpoint = gf.load_generator(
        GENERATOR_CHECKPOINT.resolve(),
        device,
    )

    generator.eval()

    for parameter in generator.parameters():
        parameter.requires_grad = False

    codec, codec_checkpoint = (
        load_final_shared_high_codec(
            CODEC_CHECKPOINT.resolve(),
            device,
        )
    )

    print(
        "\n============================================================"
    )
    print(
        "EXPERIMENT 4 | FINAL SHARED-HIGH SEMANTIC CONTROLLABILITY"
    )
    print(
        "============================================================"
    )
    print(
        f"Device          : {device}"
    )
    print(
        f"Codec epoch     : {codec_checkpoint.get('epoch', -1)}"
    )
    print(
        f"Generator epoch : {generator_checkpoint.get('epoch', -1)}"
    )
    print(
        f"Generator seed  : {SEED}"
    )
    print(
        "Model retrained : NO"
    )
    print(
        "Evaluation      : Validation only"
    )
    print(
        "Test used       : NO"
    )
    print(
        "Sweep levels    : TRAIN-supported low/mid/high"
    )
    print(
        "============================================================\n"
    )

    all_curve_rows = []
    all_sensitivity_rows = []
    summaries = []

    for spec in SEMANTIC_SPECS:
        (
            action,
            dim_index,
            semantic_name,
            _,
        ) = spec

        action_id = ACTION_TO_ID[
            action
        ]

        train_selected = (
            train_dataset.action_id
            == action_id
        )

        train_values = train_dataset.semantic[
            train_selected,
            dim_index,
        ]

        levels = choose_supported_three_levels(
            train_values
        )

        (
            curve_rows,
            sensitivity_rows,
        ) = run_one_dimension(
            spec,
            levels,
            generator,
            codec,
            latent_stats,
            val_loader,
            device,
        )

        frame = pd.DataFrame(
            curve_rows
        )

        sensitivity = pd.DataFrame(
            sensitivity_rows
        )

        if frame.empty:
            raise RuntimeError(
                f"No validation rows for "
                f"{action}/{semantic_name}"
            )

        summary = summarize_dimension(
            frame,
            sensitivity,
        )

        summaries.append(
            summary
        )

        all_curve_rows.extend(
            curve_rows
        )

        all_sensitivity_rows.extend(
            sensitivity_rows
        )

        plot_dimension(
            frame,
            summary,
            output,
        )

        print(
            f"{action:5s} | "
            f"{semantic_name:22s} | "
            f"levels={levels} | "
            f"mono={summary['monotonic_increasing_fraction']:.3f} | "
            f"rho={summary['mean_per_sample_spearman_rho']:.3f} | "
            f"signal_L1="
            f"{summary.get('mean_signal_low_high_l1', float('nan')):.6f}"
        )

    curve_df = pd.DataFrame(
        all_curve_rows
    )

    sensitivity_df = pd.DataFrame(
        all_sensitivity_rows
    )

    summary_df = pd.DataFrame(
        summaries
    )

    curve_df.to_csv(
        output
        / "semantic_control_curves.csv",
        index=False,
        encoding="utf-8-sig",
    )

    sensitivity_df.to_csv(
        output
        / "semantic_control_latent_signal_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary_df.to_csv(
        output
        / "semantic_control_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    representative_df = export_representative_origin_data(
        curve_df,
        summary_df,
        output,
    )

    macro = {
        "mean_monotonic_increasing_fraction": float(
            summary_df[
                "monotonic_increasing_fraction"
            ].mean()
        ),
        "mean_per_sample_spearman_rho": float(
            summary_df[
                "mean_per_sample_spearman_rho"
            ].mean()
        ),
        "dimensions_with_monotonic_fraction_ge_0_70": int(
            (
                summary_df[
                    "monotonic_increasing_fraction"
                ]
                >= 0.70
            ).sum()
        ),
        "total_dimensions": int(
            len(
                summary_df
            )
        ),
    }

    report = {
        "completed": True,
        "experiment": (
            "final_shared_high_validation_only_semantic_controllability"
        ),
        "test_used": False,
        "model_retrained": False,
        "generator_frozen": True,
        "codec_frozen": True,
        "generator_seed": SEED,
        "evaluation_split": "val",
        "semantic_sweep_levels": (
            "Three values selected from actual TRAIN support only."
        ),
        "important_note": (
            "Amplitude-related response metrics are normalized response proxies. "
            "Only spectral-centroid metrics are in Hz."
        ),
        "codec_checkpoint": str(
            CODEC_CHECKPOINT.resolve()
        ),
        "generator_checkpoint": str(
            GENERATOR_CHECKPOINT.resolve()
        ),
        "codec_epoch": int(
            codec_checkpoint.get(
                "epoch",
                -1,
            )
        ),
        "generator_epoch": generator_checkpoint.get(
            "epoch"
        ),
        "macro": macro,
        "dimensions": summaries,
    }

    (
        output
        / "semantic_control_summary.json"
    ).write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n===== FINAL EXPERIMENT 4 SUMMARY ====="
    )

    print(
        summary_df[
            [
                "action",
                "semantic_dimension",
                "monotonic_increasing_fraction",
                "mean_per_sample_spearman_rho",
                "low_to_high_mean_change",
                "mean_signal_low_high_l1",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n===== MACRO ====="
    )

    print(
        json.dumps(
            macro,
            ensure_ascii=False,
            indent=2,
        )
    )

    print(
        "\n===== REPRESENTATIVE ORIGIN DATA ====="
    )

    print(
        representative_df.to_string(
            index=False
        )
    )

    print(
        f"\nSaved to: {output}"
    )
    print(
        "Test used: NO"
    )

    print(
        "\n把下面三部分完整发给 ChatGPT："
    )
    print(
        "1. FINAL EXPERIMENT 4 SUMMARY"
    )
    print(
        "2. MACRO"
    )
    print(
        "3. REPRESENTATIVE ORIGIN DATA"
    )


if __name__ == "__main__":
    main()
