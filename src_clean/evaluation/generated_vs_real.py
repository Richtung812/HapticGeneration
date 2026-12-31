# -*- coding: utf-8 -*-
"""
实验五预览版：最终 Shared-High 模型生成信号 vs SENS3 真实采集信号

目的
====
直接比较：
    Ground Truth = SENS3 中对应样本的真实触觉响应
    Generated    = Final Shared-High 语言驱动模型生成的触觉响应

当前只使用 Validation，不使用 Test，不重新训练。

代表样本选择
============
不是挑“最好看”的样本。
对 Press / Tap / Slide 分别计算所有 Validation 样本的 Total Error，
选择“最接近该动作中位数误差”的样本作为代表样本，避免 cherry-picking。

输出
====
1. Press:
   - 法向力：Ground Truth vs Generated
   - 压入位移：Ground Truth vs Generated

2. Tap:
   - GT 中 RMS 最大的加速度轴：Ground Truth vs Generated
   - 加速度模长频谱：Ground Truth vs Generated

3. Slide:
   - 切向摩擦力：Ground Truth vs Generated
   - GT 中 RMS 最大的加速度轴：Ground Truth vs Generated
   - 加速度模长频谱：Ground Truth vs Generated

同时导出：
- Origin 可直接导入的 CSV
- Pearson r
- MAE（物理单位）
- Spectrum cosine similarity
- 代表样本选择审计表

最终模型：
- Final Shared-High codec: epoch 194
- Final Stage-2 generator: seed 2028, best epoch 14
- Validation only
- Test used: NO
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
from src_clean.training import train_generator_stage2 as gf

from src_clean.models.codec_base import (
    ACTION_TO_ID,
    ACTION_VALID_LENGTH,
    action_reconstruction_loss,
)
from src_clean.data.dataset import CHANNEL_NAMES

from src_clean.models.final_codec_adapter import (
    load_final_shared_high_codec,
)


FS_HZ = 10000.0
BATCH_SIZE = 24
NUM_WORKERS = 0
EPS = 1e-12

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
    / "experiment5_final_shared_high_validation_preview"
)


def require(
    path: Path,
    name: str,
) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"\n{name} not found:\n{path}\n"
        )


def safe_pearson(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    x = np.asarray(
        x,
        dtype=np.float64,
    )
    y = np.asarray(
        y,
        dtype=np.float64,
    )

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return float(
            "nan"
        )

    if (
        np.std(x) <= EPS
        or np.std(y) <= EPS
    ):
        return 0.0

    return float(
        np.corrcoef(
            x,
            y,
        )[0, 1]
    )


def mae(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    return float(
        np.mean(
            np.abs(
                np.asarray(x)
                - np.asarray(y)
            )
        )
    )


def load_signal_normalization(
    path: Path,
):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def denormalize_signal(
    normalized: np.ndarray,
    action: str,
    normalization: dict,
) -> np.ndarray:
    """
    Decoder and dataset both operate in normalized signal space.
    Convert curves back to physical units for paper visualization.
    """
    output = np.asarray(
        normalized,
        dtype=np.float64,
    ).copy()

    stats = normalization[
        "signal"
    ][
        action
    ]

    for channel_index, channel_name in enumerate(
        CHANNEL_NAMES
    ):
        channel_stats = stats[
            channel_name
        ]

        mean = float(
            channel_stats[
                "mean"
            ]
        )
        std = max(
            float(
                channel_stats[
                    "std"
                ]
            ),
            1e-6,
        )

        output[
            channel_index
        ] = (
            output[
                channel_index
            ]
            * std
            + mean
        )

    return output


def move_batch(
    batch,
    device,
):
    return gf.move_batch(
        batch,
        device,
    )


@torch.no_grad()
def generate_batch(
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

    prediction_raw = (
        gf.denormalize_prediction(
            prediction,
            batch[
                "action_id"
            ],
            latent_stats,
        )
    )

    reconstruction = torch.zeros_like(
        batch[
            "signal"
        ]
    )

    total = torch.zeros(
        batch[
            "action_id"
        ].shape[0],
        device=batch[
            "signal"
        ].device,
        dtype=batch[
            "signal"
        ].dtype,
    )

    overall_mae = torch.zeros_like(
        total
    )

    for action, action_id in (
        ACTION_TO_ID.items()
    ):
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

        factors = {
            "z_material": prediction_raw[
                "z_material"
            ][
                selected
            ],
            "z_low": prediction_raw[
                "z_low"
            ][
                selected
            ],
            # FinalSharedHighCodec will replace this
            # by the learned action-shared prototype.
            "z_high": prediction_raw[
                "z_high"
            ][
                selected
            ],
        }

        reconstructed = codec.decode_action(
            action,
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

        reconstruction[
            selected
        ] = reconstructed

        losses = action_reconstruction_loss(
            action,
            reconstructed,
            batch[
                "signal"
            ][
                selected
            ],
        )

        total[
            selected
        ] = losses[
            "total_per_sample"
        ]

        overall_mae[
            selected
        ] = losses[
            "mae_per_sample"
        ]

    return (
        reconstruction,
        total,
        overall_mae,
    )


@torch.no_grad()
def select_representative_samples(
    dataset,
    loader,
    generator,
    codec,
    latent_stats,
    device,
):
    """
    Select sample closest to action-wise median Total Error.
    """
    records = {
        "press": [],
        "tap": [],
        "slide": [],
    }

    dataset_index = 0

    for batch in loader:
        batch_device = move_batch(
            batch,
            device,
        )

        (
            _,
            total,
            overall_mae,
        ) = generate_batch(
            generator,
            codec,
            latent_stats,
            batch_device,
        )

        batch_size = int(
            batch_device[
                "action_id"
            ].shape[0]
        )

        for local_index in range(
            batch_size
        ):
            action_id = int(
                batch_device[
                    "action_id"
                ][
                    local_index
                ]
                .detach()
                .cpu()
                .item()
            )

            action = next(
                name
                for name, value
                in ACTION_TO_ID.items()
                if value == action_id
            )

            records[
                action
            ].append(
                {
                    "dataset_index": (
                        dataset_index
                        + local_index
                    ),
                    "sample_id": str(
                        batch[
                            "sample_id"
                        ][
                            local_index
                        ]
                    ),
                    "material_id": int(
                        batch_device[
                            "material_id"
                        ][
                            local_index
                        ]
                        .detach()
                        .cpu()
                        .item()
                    ),
                    "total_error": float(
                        total[
                            local_index
                        ]
                        .detach()
                        .cpu()
                        .item()
                    ),
                    "macro_mae": float(
                        overall_mae[
                            local_index
                        ]
                        .detach()
                        .cpu()
                        .item()
                    ),
                }
            )

        dataset_index += (
            batch_size
        )

    selected = {}

    audit_rows = []

    for action, action_records in (
        records.items()
    ):
        errors = np.asarray(
            [
                row[
                    "total_error"
                ]
                for row in action_records
            ],
            dtype=np.float64,
        )

        action_median = float(
            np.median(
                errors
            )
        )

        chosen = min(
            action_records,
            key=lambda row: abs(
                row[
                    "total_error"
                ]
                - action_median
            ),
        )

        chosen = dict(
            chosen
        )
        chosen[
            "action_median_total_error"
        ] = action_median
        chosen[
            "distance_to_median"
        ] = abs(
            chosen[
                "total_error"
            ]
            - action_median
        )

        selected[
            action
        ] = chosen

        for row in action_records:
            audit_rows.append(
                {
                    "action": action,
                    **row,
                    "action_median_total_error": (
                        action_median
                    ),
                    "selected_as_representative": (
                        row[
                            "dataset_index"
                        ]
                        == chosen[
                            "dataset_index"
                        ]
                    ),
                }
            )

    return (
        selected,
        pd.DataFrame(
            audit_rows
        ),
    )


def prepare_single_batch(
    dataset,
    index: int,
    device,
):
    item = dataset[
        index
    ]

    batch = {}

    for key, value in item.items():
        if torch.is_tensor(
            value
        ):
            batch[
                key
            ] = (
                value[
                    None
                ]
                .to(
                    device
                )
            )
        else:
            batch[
                key
            ] = [
                value
            ]

    return batch


def dominant_acceleration_axis(
    physical_signal: np.ndarray,
    valid_length: int,
):
    acceleration = np.asarray(
        physical_signal[
            3:6,
            :valid_length,
        ],
        dtype=np.float64,
    )

    rms = np.sqrt(
        np.mean(
            np.square(
                acceleration
            ),
            axis=1,
        )
    )

    local_axis = int(
        np.argmax(
            rms
        )
    )

    channel_index = (
        3
        + local_axis
    )

    axis_name = (
        "X",
        "Y",
        "Z",
    )[
        local_axis
    ]

    return (
        channel_index,
        axis_name,
        rms,
    )


def acceleration_magnitude(
    physical_signal: np.ndarray,
    valid_length: int,
):
    return np.sqrt(
        np.sum(
            np.square(
                physical_signal[
                    3:6,
                    :valid_length,
                ]
            ),
            axis=0,
        )
    )


def spectrum(
    x: np.ndarray,
):
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    x = (
        x
        - np.mean(
            x
        )
    )

    window = np.hanning(
        len(x)
    )

    fft = np.abs(
        np.fft.rfft(
            x
            * window
        )
    )

    frequencies = np.fft.rfftfreq(
        len(x),
        d=1.0
        / FS_HZ,
    )

    return (
        frequencies,
        fft,
    )


def spectrum_cosine(
    gt: np.ndarray,
    generated: np.ndarray,
    max_hz: float = 1000.0,
):
    frequencies, gt_spectrum = (
        spectrum(
            gt
        )
    )

    _, generated_spectrum = (
        spectrum(
            generated
        )
    )

    selected = (
        frequencies
        <= max_hz
    )

    a = gt_spectrum[
        selected
    ]
    b = generated_spectrum[
        selected
    ]

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator <= EPS:
        return 0.0

    return float(
        np.dot(
            a,
            b,
        )
        / denominator
    )


def write_curve_csv(
    path: Path,
    x_name: str,
    x: np.ndarray,
    gt_name: str,
    gt: np.ndarray,
    generated_name: str,
    generated: np.ndarray,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame = pd.DataFrame(
        {
            x_name: x,
            gt_name: gt,
            generated_name: generated,
        }
    )

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


def save_time_plot(
    output: Path,
    filename: str,
    x: np.ndarray,
    gt: np.ndarray,
    generated: np.ndarray,
    xlabel: str,
    ylabel: str,
    title: str,
):
    figure = plt.figure(
        figsize=(
            8.0,
            4.5,
        )
    )

    plt.plot(
        x,
        gt,
        label="Ground Truth",
    )

    plt.plot(
        x,
        generated,
        label="Generated",
    )

    plt.xlabel(
        xlabel
    )
    plt.ylabel(
        ylabel
    )
    plt.title(
        title
    )
    plt.legend()
    plt.tight_layout()

    figure.savefig(
        output
        / filename,
        dpi=220,
    )

    plt.close(
        figure
    )


def save_spectrum_plot(
    output: Path,
    filename: str,
    gt: np.ndarray,
    generated: np.ndarray,
    title: str,
):
    frequencies, gt_spectrum = (
        spectrum(
            gt
        )
    )

    _, generated_spectrum = (
        spectrum(
            generated
        )
    )

    selected = (
        frequencies
        <= 1000.0
    )

    figure = plt.figure(
        figsize=(
            8.0,
            4.5,
        )
    )

    plt.plot(
        frequencies[
            selected
        ],
        gt_spectrum[
            selected
        ],
        label="Ground Truth",
    )

    plt.plot(
        frequencies[
            selected
        ],
        generated_spectrum[
            selected
        ],
        label="Generated",
    )

    plt.xlabel(
        "Frequency (Hz)"
    )
    plt.ylabel(
        "Magnitude"
    )
    plt.title(
        title
    )
    plt.legend()
    plt.tight_layout()

    figure.savefig(
        output
        / filename,
        dpi=220,
    )

    plt.close(
        figure
    )


def record_curve_metric(
    rows: list[dict],
    *,
    action: str,
    sample_id: str,
    material_id: int,
    signal_name: str,
    unit: str,
    gt: np.ndarray,
    generated: np.ndarray,
):
    rows.append(
        {
            "action": action,
            "sample_id": sample_id,
            "material_id": material_id,
            "signal": signal_name,
            "unit": unit,
            "Pearson_r": safe_pearson(
                gt,
                generated,
            ),
            "MAE_physical_unit": mae(
                gt,
                generated,
            ),
        }
    )


def main() -> None:
    for path, name in [
        (
            CODEC_CHECKPOINT,
            "Final Shared-High codec checkpoint",
        ),
        (
            GENERATOR_CHECKPOINT,
            "Final Stage-2 generator checkpoint",
        ),
        (
            LATENT_ROOT,
            "Final latent root",
        ),
        (
            LATENT_NORMALIZATION,
            "Final latent normalization",
        ),
        (
            config.CAPTION_MANIFEST,
            "Current manifest",
        ),
        (
            config.SIGNAL_NORMALIZATION,
            "Current Train-only signal normalization",
        ),
        (
            config.HAPTIC_SEMANTIC_ROOT,
            "Current semantic root",
        ),
    ]:
        require(
            Path(
                path
            ),
            name,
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

    origin_root = (
        output
        / "origin_csv"
    )

    origin_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    signal_normalization = (
        load_signal_normalization(
            Path(
                config.SIGNAL_NORMALIZATION
            ).resolve()
        )
    )

    latent_stats = gf.load_latent_stats(
        LATENT_NORMALIZATION.resolve()
    )

    dataset = gf.SemanticSignalDataset(
        split="val",
        semantic_root=Path(
            config.HAPTIC_SEMANTIC_ROOT
        ).resolve(),
        manifest=Path(
            config.CAPTION_MANIFEST
        ).resolve(),
        signal_root=Path(
            config.VIBRATION_ROOT
        ).resolve(),
        signal_normalization=Path(
            config.SIGNAL_NORMALIZATION
        ).resolve(),
        latent_root=LATENT_ROOT.resolve(),
        latent_stats=latent_stats,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    generator, generator_checkpoint = (
        gf.load_generator(
            GENERATOR_CHECKPOINT.resolve(),
            device,
        )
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
        "EXPERIMENT 5 PREVIEW | GENERATED vs REAL SENS3 SIGNALS"
    )
    print(
        "============================================================"
    )
    print(
        "Evaluation split : Validation only"
    )
    print(
        "Ground Truth     : real SENS3 acquired response"
    )
    print(
        "Generated        : Final Shared-High model output"
    )
    print(
        f"Codec epoch      : {codec_checkpoint.get('epoch', -1)}"
    )
    print(
        f"Generator epoch  : {generator_checkpoint.get('epoch', -1)}"
    )
    print(
        "Representative   : closest to action-wise median Total Error"
    )
    print(
        "Test used        : NO"
    )
    print(
        "============================================================\n"
    )

    (
        selected,
        selection_audit,
    ) = select_representative_samples(
        dataset,
        loader,
        generator,
        codec,
        latent_stats,
        device,
    )

    selection_audit.to_csv(
        output
        / "representative_selection_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metrics_rows = []
    selection_rows = []

    for action in [
        "press",
        "tap",
        "slide",
    ]:
        selection = selected[
            action
        ]

        batch = prepare_single_batch(
            dataset,
            selection[
                "dataset_index"
            ],
            device,
        )

        (
            reconstruction,
            total,
            normalized_mae,
        ) = generate_batch(
            generator,
            codec,
            latent_stats,
            batch,
        )

        gt_normalized = (
            batch[
                "signal"
            ][
                0
            ]
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        generated_normalized = (
            reconstruction[
                0
            ]
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        gt = denormalize_signal(
            gt_normalized,
            action,
            signal_normalization,
        )

        generated = denormalize_signal(
            generated_normalized,
            action,
            signal_normalization,
        )

        valid_length = ACTION_VALID_LENGTH[
            action
        ]

        time_s = (
            np.arange(
                valid_length,
                dtype=np.float64,
            )
            / FS_HZ
        )

        sample_id = selection[
            "sample_id"
        ]

        material_id = selection[
            "material_id"
        ]

        selection_rows.append(
            {
                "action": action,
                "sample_id": sample_id,
                "material_id": material_id,
                "selected_total_error": float(
                    total[
                        0
                    ]
                    .detach()
                    .cpu()
                    .item()
                ),
                "action_median_total_error": selection[
                    "action_median_total_error"
                ],
                "normalized_macro_mae": float(
                    normalized_mae[
                        0
                    ]
                    .detach()
                    .cpu()
                    .item()
                ),
                "selection_rule": (
                    "closest_to_action_median_total_error"
                ),
            }
        )

        # ----------------------------------------------------
        # Press
        # ----------------------------------------------------
        if action == "press":
            gt_force = gt[
                0,
                :valid_length,
            ]
            generated_force = generated[
                0,
                :valid_length,
            ]

            gt_indent = gt[
                2,
                :valid_length,
            ]
            generated_indent = generated[
                2,
                :valid_length,
            ]

            write_curve_csv(
                origin_root
                / "press_normal_force.csv",
                "Time_s",
                time_s,
                "Ground_Truth_Normal_Force_N",
                gt_force,
                "Generated_Normal_Force_N",
                generated_force,
            )

            write_curve_csv(
                origin_root
                / "press_indentation.csv",
                "Time_s",
                time_s,
                "Ground_Truth_Indentation_mm",
                gt_indent,
                "Generated_Indentation_mm",
                generated_indent,
            )

            save_time_plot(
                output,
                "press_normal_force_gt_vs_generated.png",
                time_s,
                gt_force,
                generated_force,
                "Time (s)",
                "Normal Force (N)",
                "Press: Ground Truth vs Generated",
            )

            save_time_plot(
                output,
                "press_indentation_gt_vs_generated.png",
                time_s,
                gt_indent,
                generated_indent,
                "Time (s)",
                "Indentation (mm)",
                "Press Indentation: Ground Truth vs Generated",
            )

            record_curve_metric(
                metrics_rows,
                action=action,
                sample_id=sample_id,
                material_id=material_id,
                signal_name="normal_force",
                unit="N",
                gt=gt_force,
                generated=generated_force,
            )

            record_curve_metric(
                metrics_rows,
                action=action,
                sample_id=sample_id,
                material_id=material_id,
                signal_name="indentation",
                unit="mm",
                gt=gt_indent,
                generated=generated_indent,
            )

        # ----------------------------------------------------
        # Tap
        # ----------------------------------------------------
        elif action == "tap":
            (
                channel_index,
                axis_name,
                axis_rms,
            ) = dominant_acceleration_axis(
                gt,
                valid_length,
            )

            gt_axis = gt[
                channel_index,
                :valid_length,
            ]

            generated_axis = generated[
                channel_index,
                :valid_length,
            ]

            write_curve_csv(
                origin_root
                / "tap_dominant_axis_acceleration.csv",
                "Time_s",
                time_s,
                f"Ground_Truth_Acceleration_{axis_name}_g",
                gt_axis,
                f"Generated_Acceleration_{axis_name}_g",
                generated_axis,
            )

            save_time_plot(
                output,
                "tap_dominant_axis_acceleration_gt_vs_generated.png",
                time_s,
                gt_axis,
                generated_axis,
                "Time (s)",
                f"Acceleration {axis_name} (g)",
                (
                    "Tap: Ground Truth vs Generated "
                    f"(dominant axis {axis_name})"
                ),
            )

            gt_magnitude = (
                acceleration_magnitude(
                    gt,
                    valid_length,
                )
            )

            generated_magnitude = (
                acceleration_magnitude(
                    generated,
                    valid_length,
                )
            )

            frequencies, gt_spectrum = spectrum(
                gt_magnitude
            )
            _, generated_spectrum = spectrum(
                generated_magnitude
            )

            selected_frequency = (
                frequencies
                <= 1000.0
            )

            write_curve_csv(
                origin_root
                / "tap_acceleration_spectrum.csv",
                "Frequency_Hz",
                frequencies[
                    selected_frequency
                ],
                "Ground_Truth_Magnitude",
                gt_spectrum[
                    selected_frequency
                ],
                "Generated_Magnitude",
                generated_spectrum[
                    selected_frequency
                ],
            )

            save_spectrum_plot(
                output,
                "tap_acceleration_spectrum_gt_vs_generated.png",
                gt_magnitude,
                generated_magnitude,
                "Tap Acceleration Spectrum: Ground Truth vs Generated",
            )

            record_curve_metric(
                metrics_rows,
                action=action,
                sample_id=sample_id,
                material_id=material_id,
                signal_name=(
                    f"dominant_acceleration_axis_{axis_name}"
                ),
                unit="g",
                gt=gt_axis,
                generated=generated_axis,
            )

            metrics_rows.append(
                {
                    "action": action,
                    "sample_id": sample_id,
                    "material_id": material_id,
                    "signal": "acceleration_magnitude_spectrum_0_1000Hz",
                    "unit": "cosine_similarity",
                    "Pearson_r": float(
                        "nan"
                    ),
                    "MAE_physical_unit": float(
                        "nan"
                    ),
                    "Spectrum_cosine_similarity": (
                        spectrum_cosine(
                            gt_magnitude,
                            generated_magnitude,
                        )
                    ),
                    "dominant_axis": axis_name,
                    "gt_axis_rms_x": float(
                        axis_rms[
                            0
                        ]
                    ),
                    "gt_axis_rms_y": float(
                        axis_rms[
                            1
                        ]
                    ),
                    "gt_axis_rms_z": float(
                        axis_rms[
                            2
                        ]
                    ),
                }
            )

        # ----------------------------------------------------
        # Slide
        # ----------------------------------------------------
        else:
            gt_tangential = gt[
                1,
                :valid_length,
            ]

            generated_tangential = generated[
                1,
                :valid_length,
            ]

            write_curve_csv(
                origin_root
                / "slide_tangential_force.csv",
                "Time_s",
                time_s,
                "Ground_Truth_Tangential_Force_N",
                gt_tangential,
                "Generated_Tangential_Force_N",
                generated_tangential,
            )

            save_time_plot(
                output,
                "slide_tangential_force_gt_vs_generated.png",
                time_s,
                gt_tangential,
                generated_tangential,
                "Time (s)",
                "Tangential Force (N)",
                "Slide: Ground Truth vs Generated",
            )

            (
                channel_index,
                axis_name,
                axis_rms,
            ) = dominant_acceleration_axis(
                gt,
                valid_length,
            )

            gt_axis = gt[
                channel_index,
                :valid_length,
            ]

            generated_axis = generated[
                channel_index,
                :valid_length,
            ]

            write_curve_csv(
                origin_root
                / "slide_dominant_axis_acceleration.csv",
                "Time_s",
                time_s,
                f"Ground_Truth_Acceleration_{axis_name}_g",
                gt_axis,
                f"Generated_Acceleration_{axis_name}_g",
                generated_axis,
            )

            save_time_plot(
                output,
                "slide_dominant_axis_acceleration_gt_vs_generated.png",
                time_s,
                gt_axis,
                generated_axis,
                "Time (s)",
                f"Acceleration {axis_name} (g)",
                (
                    "Slide Acceleration: Ground Truth vs Generated "
                    f"(dominant axis {axis_name})"
                ),
            )

            gt_magnitude = acceleration_magnitude(
                gt,
                valid_length,
            )

            generated_magnitude = acceleration_magnitude(
                generated,
                valid_length,
            )

            frequencies, gt_spectrum = spectrum(
                gt_magnitude
            )
            _, generated_spectrum = spectrum(
                generated_magnitude
            )

            selected_frequency = (
                frequencies
                <= 1000.0
            )

            write_curve_csv(
                origin_root
                / "slide_acceleration_spectrum.csv",
                "Frequency_Hz",
                frequencies[
                    selected_frequency
                ],
                "Ground_Truth_Magnitude",
                gt_spectrum[
                    selected_frequency
                ],
                "Generated_Magnitude",
                generated_spectrum[
                    selected_frequency
                ],
            )

            save_spectrum_plot(
                output,
                "slide_acceleration_spectrum_gt_vs_generated.png",
                gt_magnitude,
                generated_magnitude,
                "Slide Acceleration Spectrum: Ground Truth vs Generated",
            )

            record_curve_metric(
                metrics_rows,
                action=action,
                sample_id=sample_id,
                material_id=material_id,
                signal_name="tangential_force",
                unit="N",
                gt=gt_tangential,
                generated=generated_tangential,
            )

            record_curve_metric(
                metrics_rows,
                action=action,
                sample_id=sample_id,
                material_id=material_id,
                signal_name=(
                    f"dominant_acceleration_axis_{axis_name}"
                ),
                unit="g",
                gt=gt_axis,
                generated=generated_axis,
            )

            metrics_rows.append(
                {
                    "action": action,
                    "sample_id": sample_id,
                    "material_id": material_id,
                    "signal": "acceleration_magnitude_spectrum_0_1000Hz",
                    "unit": "cosine_similarity",
                    "Pearson_r": float(
                        "nan"
                    ),
                    "MAE_physical_unit": float(
                        "nan"
                    ),
                    "Spectrum_cosine_similarity": (
                        spectrum_cosine(
                            gt_magnitude,
                            generated_magnitude,
                        )
                    ),
                    "dominant_axis": axis_name,
                    "gt_axis_rms_x": float(
                        axis_rms[
                            0
                        ]
                    ),
                    "gt_axis_rms_y": float(
                        axis_rms[
                            1
                        ]
                    ),
                    "gt_axis_rms_z": float(
                        axis_rms[
                            2
                        ]
                    ),
                }
            )

    selection_df = pd.DataFrame(
        selection_rows
    )

    metrics_df = pd.DataFrame(
        metrics_rows
    )

    selection_df.to_csv(
        output
        / "representative_samples.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metrics_df.to_csv(
        output
        / "representative_signal_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "completed": True,
        "experiment": (
            "experiment5_final_shared_high_generated_vs_real_validation_preview"
        ),
        "evaluation_split": "val",
        "test_used": False,
        "model_retrained": False,
        "ground_truth_definition": (
            "The corresponding real SENS3 acquired signal after the same "
            "preprocessing pipeline and converted back from z-score space "
            "to physical units for visualization."
        ),
        "generated_definition": (
            "Final Shared-High language-conditioned generator output decoded "
            "by the frozen final codec."
        ),
        "representative_selection": (
            "For each action, choose the validation sample whose Total Error "
            "is closest to that action's median Total Error."
        ),
        "codec_checkpoint": str(
            CODEC_CHECKPOINT.resolve()
        ),
        "codec_epoch": int(
            codec_checkpoint.get(
                "epoch",
                -1,
            )
        ),
        "generator_checkpoint": str(
            GENERATOR_CHECKPOINT.resolve()
        ),
        "generator_epoch": int(
            generator_checkpoint.get(
                "epoch",
                -1,
            )
        ),
        "representatives": selection_rows,
    }

    (
        output
        / "experiment5_summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n===== EXPERIMENT 5 | REPRESENTATIVE SAMPLES ====="
    )

    print(
        selection_df.to_string(
            index=False
        )
    )

    print(
        "\n===== EXPERIMENT 5 | SIGNAL METRICS ====="
    )

    print(
        metrics_df.to_string(
            index=False
        )
    )

    print(
        f"\nSaved to: {output}"
    )
    print(
        "Ground Truth = real SENS3 response"
    )
    print(
        "Generated    = Final Shared-High model response"
    )
    print(
        "Test used    = NO"
    )

    print(
        "\n优先把以下图片发给 ChatGPT："
    )
    print(
        "1. press_normal_force_gt_vs_generated.png"
    )
    print(
        "2. press_indentation_gt_vs_generated.png"
    )
    print(
        "3. tap_dominant_axis_acceleration_gt_vs_generated.png"
    )
    print(
        "4. tap_acceleration_spectrum_gt_vs_generated.png"
    )
    print(
        "5. slide_tangential_force_gt_vs_generated.png"
    )
    print(
        "6. slide_acceleration_spectrum_gt_vs_generated.png"
    )

    print(
        "\n同时把 EXPERIMENT 5 | SIGNAL METRICS 表发给 ChatGPT。"
    )


if __name__ == "__main__":
    main()
