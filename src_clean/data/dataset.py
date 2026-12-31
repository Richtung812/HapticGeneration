# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler


CHANNEL_NAMES = [
    "normal_force",
    "tangential_force",
    "indentation",
    "acceleration_x",
    "acceleration_y",
    "acceleration_z",
]

MODALITY_TO_ID = {
    "press": 0,
    "tap": 1,
    "slide": 2,
}

MODALITY_VALID_LENGTH = {
    "press": 4096,
    "tap": 3000,
    "slide": 5000,
}

GLOBAL_SIGNAL_LENGTH = 5000

CONTROL_NAMES = [
    "force_bin",
    "speed_bin",
    "normal_force_n",
    "speed_mm_s",
    "peak_force_n",
    "stiffness_n_per_mm",
    "maximum_indentation_mm",
    "recovery_ratio",
    "peak_impact_force_n",
    "tap_acceleration_rms_g",
    "tap_spectral_centroid_hz",
    "tap_decay_ratio",
    "friction_coefficient",
    "slide_acceleration_rms_g",
    "slide_spectral_centroid_hz",
    "friction_variability",
]


def _safe_number(value: Any) -> float | None:
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if np.isfinite(number) else None


def _load_json_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value

    if value is None:
        return {}

    try:
        if pd.isna(value):
            return {}
    except (TypeError, ValueError):
        pass

    try:
        parsed = json.loads(str(value))
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}

    return parsed if isinstance(parsed, dict) else {}


def _ensure_time_channels(array: np.ndarray, expected_channels: int | None = None) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)

    if array.ndim == 1:
        return array[:, None]

    if array.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D array, got shape {array.shape}")

    if expected_channels is not None:
        if array.shape[1] == expected_channels:
            return array
        if array.shape[0] == expected_channels:
            return array.T

    # Heuristic: the channel dimension is usually much smaller than time.
    if array.shape[0] <= 12 and array.shape[1] > array.shape[0]:
        return array.T

    return array


def _linear_resample(signal: np.ndarray, target_length: int) -> np.ndarray:
    signal = _ensure_time_channels(signal)
    source_length, channel_count = signal.shape

    if source_length == target_length:
        return signal.astype(np.float32, copy=False)

    if source_length < 2:
        return np.repeat(signal[:1], target_length, axis=0).astype(np.float32)

    source_x = np.linspace(0.0, 1.0, source_length, dtype=np.float64)
    target_x = np.linspace(0.0, 1.0, target_length, dtype=np.float64)

    output = np.empty((target_length, channel_count), dtype=np.float32)

    for channel in range(channel_count):
        values = np.asarray(signal[:, channel], dtype=np.float64)
        finite = np.isfinite(values)

        if finite.sum() == 0:
            output[:, channel] = 0.0
        elif finite.sum() == 1:
            output[:, channel] = float(values[finite][0])
        else:
            output[:, channel] = np.interp(
                target_x,
                source_x[finite],
                values[finite],
            ).astype(np.float32)

    return output


def _orient_tap_normal_force(force_centered_6d: np.ndarray) -> np.ndarray:
    force = _ensure_time_channels(force_centered_6d, expected_channels=6)
    z = np.asarray(force[:, 2], dtype=np.float32)

    positive_peak = float(np.nanmax(z))
    negative_peak = float(abs(np.nanmin(z)))
    orientation = 1.0 if positive_peak >= negative_peak else -1.0

    oriented = orientation * z
    return np.nan_to_num(oriented, nan=0.0, posinf=0.0, neginf=0.0)


def load_unified_signal(
    npz_path: Path,
    modality: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Return:
      signal: [6, 5000]
      time_mask: [5000]
      channel_mask: [6]
      valid_length: int

    Channel semantics:
      0 normal force
      1 tangential/friction force
      2 indentation
      3 acceleration x
      4 acceleration y
      5 acceleration z
    """
    modality = str(modality).lower()

    if modality not in MODALITY_TO_ID:
        raise ValueError(f"Unsupported modality: {modality}")

    valid_length = MODALITY_VALID_LENGTH[modality]
    signal = np.zeros(
        (len(CHANNEL_NAMES), GLOBAL_SIGNAL_LENGTH),
        dtype=np.float32,
    )
    time_mask = np.zeros(GLOBAL_SIGNAL_LENGTH, dtype=np.float32)
    channel_mask = np.zeros(len(CHANNEL_NAMES), dtype=np.float32)

    with np.load(npz_path, allow_pickle=False) as data:
        keys = set(data.files)

        if modality == "press":
            required = {"compression_force_n", "indentation_mm"}
            missing = required - keys
            if missing:
                raise KeyError(f"Missing Press keys: {sorted(missing)}")

            normal = _linear_resample(
                np.asarray(data["compression_force_n"], dtype=np.float32),
                valid_length,
            )[:, 0]
            indentation = _linear_resample(
                np.asarray(data["indentation_mm"], dtype=np.float32),
                valid_length,
            )[:, 0]

            signal[0, :valid_length] = normal
            signal[2, :valid_length] = indentation
            channel_mask[[0, 2]] = 1.0

        elif modality == "tap":
            required = {
                "force_centered_6d",
                "acceleration_centered_3d_g",
            }
            missing = required - keys
            if missing:
                raise KeyError(f"Missing Tap keys: {sorted(missing)}")

            normal = _orient_tap_normal_force(data["force_centered_6d"])
            normal = _linear_resample(normal, valid_length)[:, 0]

            acceleration = _linear_resample(
                _ensure_time_channels(
                    np.asarray(
                        data["acceleration_centered_3d_g"],
                        dtype=np.float32,
                    ),
                    expected_channels=3,
                ),
                valid_length,
            )

            signal[0, :valid_length] = normal
            signal[3:6, :valid_length] = acceleration.T
            channel_mask[[0, 3, 4, 5]] = 1.0

        else:
            required = {
                "normal_force_n",
                "friction_force_n",
                "acceleration_centered_3d_g",
            }
            missing = required - keys
            if missing:
                raise KeyError(f"Missing Slide keys: {sorted(missing)}")

            normal = _linear_resample(
                np.asarray(data["normal_force_n"], dtype=np.float32),
                valid_length,
            )[:, 0]
            friction = _linear_resample(
                np.asarray(data["friction_force_n"], dtype=np.float32),
                valid_length,
            )[:, 0]
            acceleration = _linear_resample(
                _ensure_time_channels(
                    np.asarray(
                        data["acceleration_centered_3d_g"],
                        dtype=np.float32,
                    ),
                    expected_channels=3,
                ),
                valid_length,
            )

            signal[0, :valid_length] = normal
            signal[1, :valid_length] = friction
            signal[3:6, :valid_length] = acceleration.T
            channel_mask[[0, 1, 3, 4, 5]] = 1.0

    signal = np.nan_to_num(
        signal,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    time_mask[:valid_length] = 1.0

    return signal, time_mask, channel_mask, valid_length


def build_control_vector(
    structured_control_json: Any,
) -> tuple[np.ndarray, np.ndarray]:
    payload = _load_json_dict(structured_control_json)

    values = np.zeros(len(CONTROL_NAMES), dtype=np.float32)
    mask = np.zeros(len(CONTROL_NAMES), dtype=np.float32)

    key_aliases = {
        "force_bin": ["force_bin"],
        "speed_bin": ["speed_bin"],
        "normal_force_n": ["normal_force_n"],
        "speed_mm_s": ["speed_mm_s"],
        "peak_force_n": ["peak_force_n"],
        "stiffness_n_per_mm": ["stiffness_n_per_mm"],
        "maximum_indentation_mm": ["maximum_indentation_mm"],
        "recovery_ratio": ["recovery_ratio"],
        "peak_impact_force_n": ["peak_impact_force_n"],
        "tap_acceleration_rms_g": ["acceleration_rms_g"],
        "tap_spectral_centroid_hz": ["spectral_centroid_hz"],
        "tap_decay_ratio": ["decay_ratio"],
        "friction_coefficient": ["friction_coefficient"],
        "slide_acceleration_rms_g": ["acceleration_rms_g"],
        "slide_spectral_centroid_hz": ["spectral_centroid_hz"],
        "friction_variability": ["friction_variability"],
    }

    modality = str(payload.get("action", "")).lower()

    for index, control_name in enumerate(CONTROL_NAMES):
        candidates = key_aliases[control_name]

        # The acceleration/frequency aliases exist in both Tap and Slide.
        if control_name.startswith("tap_") and modality != "tap":
            continue
        if control_name.startswith("slide_") and modality != "slide":
            continue

        number = None
        for key in candidates:
            number = _safe_number(payload.get(key))
            if number is not None:
                break

        if number is not None:
            values[index] = float(number)
            mask[index] = 1.0

    return values, mask


def normalize_signal(
    signal: np.ndarray,
    time_mask: np.ndarray,
    channel_mask: np.ndarray,
    modality: str,
    normalization_stats: dict[str, Any],
    clip_value: float = 8.0,
) -> np.ndarray:
    output = np.asarray(signal, dtype=np.float32).copy()

    modality_stats = normalization_stats["signal"][modality]

    for channel_index, channel_name in enumerate(CHANNEL_NAMES):
        if channel_mask[channel_index] <= 0:
            output[channel_index] = 0.0
            continue

        mean = float(modality_stats[channel_name]["mean"])
        std = max(float(modality_stats[channel_name]["std"]), 1e-6)

        valid = time_mask > 0
        output[channel_index, valid] = (
            output[channel_index, valid] - mean
        ) / std
        output[channel_index, valid] = np.clip(
            output[channel_index, valid],
            -clip_value,
            clip_value,
        )
        output[channel_index, ~valid] = 0.0

    return output


def normalize_control(
    values: np.ndarray,
    mask: np.ndarray,
    normalization_stats: dict[str, Any],
    clip_value: float = 8.0,
) -> np.ndarray:
    output = np.asarray(values, dtype=np.float32).copy()
    stats = normalization_stats["control"]

    for index, name in enumerate(CONTROL_NAMES):
        if mask[index] <= 0:
            output[index] = 0.0
            continue

        mean = float(stats[name]["mean"])
        std = max(float(stats[name]["std"]), 1e-6)
        output[index] = np.clip(
            (output[index] - mean) / std,
            -clip_value,
            clip_value,
        )

    return output


class SENS3MultimodalDataset(Dataset):
    def __init__(
        self,
        manifest_csv: str | Path,
        signal_root: str | Path,
        normalization_json: str | Path | None = None,
        split: str | None = None,
        use_text_augmentation: bool = False,
        random_seed: int = 2026,
        return_raw_control: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_csv).resolve()
        self.signal_root = Path(signal_root).resolve()

        if not self.manifest_path.is_file():
            raise FileNotFoundError(self.manifest_path)
        if not self.signal_root.is_dir():
            raise FileNotFoundError(self.signal_root)

        self.data = pd.read_csv(self.manifest_path)

        if split is not None:
            split = str(split).lower()
            self.data = self.data[
                self.data["split"].astype(str).str.lower() == split
            ].copy()

        self.data = self.data.reset_index(drop=True)

        if self.data.empty:
            raise ValueError(f"No rows found for split={split!r}")

        self.use_text_augmentation = bool(use_text_augmentation)
        self.random_seed = int(random_seed)
        self.return_raw_control = bool(return_raw_control)

        if normalization_json is None:
            self.normalization_stats = None
        else:
            normalization_path = Path(normalization_json).resolve()
            self.normalization_stats = json.loads(
                normalization_path.read_text(encoding="utf-8")
            )

    def __len__(self) -> int:
        return len(self.data)

    def _choose_text(self, row: pd.Series, index: int) -> str:
        primary = str(row["text_input_primary_en"])

        if not self.use_text_augmentation:
            return primary

        try:
            pool = json.loads(str(row["text_input_pool_json"]))
        except (json.JSONDecodeError, TypeError, ValueError):
            return primary

        if not isinstance(pool, list) or not pool:
            return primary

        # Deterministic per sample and epoch-independent in V1.
        sample_id = str(row["sample_id"])
        digest = abs(hash((sample_id, index, self.random_seed)))
        choice = pool[digest % len(pool)]
        return str(choice)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.data.iloc[index]
        modality = str(row["modality"]).lower()
        signal_path = self.signal_root / str(row["target_signal_path"])

        signal, time_mask, channel_mask, valid_length = load_unified_signal(
            signal_path,
            modality,
        )

        control_raw, control_mask = build_control_vector(
            row["structured_control_json"]
        )

        if self.normalization_stats is not None:
            signal = normalize_signal(
                signal,
                time_mask,
                channel_mask,
                modality,
                self.normalization_stats,
            )
            control = normalize_control(
                control_raw,
                control_mask,
                self.normalization_stats,
            )
        else:
            control = control_raw.copy()

        item = {
            "sample_id": str(row["sample_id"]),
            "material_id": int(row["material_id"]),
            "participant_id": int(row["participant_id"]),
            "split": str(row["split"]),
            "modality": modality,
            "action_id": torch.tensor(
                MODALITY_TO_ID[modality],
                dtype=torch.long,
            ),
            "user_text": self._choose_text(row, index),
            "action_text": str(row["action_text_input_en"]),
            "signal": torch.from_numpy(signal),
            "time_mask": torch.from_numpy(time_mask),
            "channel_mask": torch.from_numpy(channel_mask),
            "control": torch.from_numpy(control),
            "control_mask": torch.from_numpy(control_mask),
            "valid_length": torch.tensor(valid_length, dtype=torch.long),
            "signal_path": str(signal_path),
        }

        if self.return_raw_control:
            item["control_raw"] = torch.from_numpy(control_raw)

        return item


def sens3_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    tensor_keys = [
        "action_id",
        "signal",
        "time_mask",
        "channel_mask",
        "control",
        "control_mask",
        "valid_length",
    ]

    if "control_raw" in batch[0]:
        tensor_keys.append("control_raw")

    output: dict[str, Any] = {}

    for key in tensor_keys:
        output[key] = torch.stack([item[key] for item in batch], dim=0)

    list_keys = [
        "sample_id",
        "material_id",
        "participant_id",
        "split",
        "modality",
        "user_text",
        "action_text",
        "signal_path",
    ]

    for key in list_keys:
        output[key] = [item[key] for item in batch]

    return output


def make_balanced_modality_sampler(
    dataset: SENS3MultimodalDataset,
    num_samples: int | None = None,
) -> WeightedRandomSampler:
    modalities = dataset.data["modality"].astype(str).str.lower()
    counts = modalities.value_counts().to_dict()

    weights = np.asarray(
        [1.0 / counts[modality] for modality in modalities],
        dtype=np.float64,
    )

    if num_samples is None:
        num_samples = len(dataset)

    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=int(num_samples),
        replacement=True,
    )
