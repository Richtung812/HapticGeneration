# -*- coding: utf-8 -*-
"""Train-only Slide semantic/physical grounding diagnostic.

This script is the next audit after
``train_final_slide_prompt_mask_robustness.py`` has made the complete frozen
Prompt -> waveform path active.

It does NOT train a model and does NOT read Validation/Test signals.  It joins:

1. the already generated counterfactual Prompt results; and
2. Train-only SENS3 raw Slide signals at the same F/S bin.

The comparison is deliberately a *physical plausibility screen*, not proof of
human perceptual correctness.  Raw Train signals are used only as an external
reference and are never supplied to the generator in this audit.  Older
manifest scalars are separately audited for metric-definition compatibility.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = (
    PROJECT_ROOT / "workspace" / "data" / "captions" / "final_training_manifest_v5.csv"
)
DEFAULT_SIGNAL_ROOT = PROJECT_ROOT / "workspace" / "data" / "vibration"
DEFAULT_COUNTERFACTUAL = (
    PROJECT_ROOT
    / "workspace"
    / "runs"
    / "slide_prompt_semantic_control_mask_robust"
    / "slide_prompt_semantic_control_per_prompt.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "workspace"
    / "runs"
    / "slide_semantic_physical_grounding"
)
LEVEL_NAMES = {0: "low", 1: "mid", 2: "high"}
EPS = 1e-12
FS_HZ = 10000.0
SLIDE_LENGTH = 5000


# Every real reference below is recomputed from Train raw signals with exactly
# the same formula as the generated counterfactual metric.  Manifest scalar
# values are retained only for a separate metric-consistency audit.
AXES: dict[str, dict[str, Any]] = {
    "friction": {
        "generated_metric": "friction_magnitude",
        "real_metric": "raw_friction_magnitude",
        "expected_direction": 1,
        "status": "strong_physical_prior",
        "note": "At fixed achieved F/S, requested friction should not reduce tangential-force magnitude.",
    },
    "roughness": {
        "generated_metric": "acceleration_rms",
        "real_metric": "raw_acceleration_rms",
        "expected_direction": 1,
        "status": "exploratory_proxy",
        "note": "Acceleration RMS is not a complete or universally monotonic roughness measure.",
    },
    "grain": {
        "generated_metric": "acceleration_rms",
        "real_metric": "raw_acceleration_rms",
        "expected_direction": 1,
        "status": "exploratory_proxy",
        "note": "Acceleration RMS cannot by itself establish perceived graininess.",
    },
    "texture_scale_proxy": {
        "generated_metric": "spectral_centroid_hz",
        "real_metric": "raw_spectral_centroid_hz",
        "expected_direction": -1,
        "status": "fixed_speed_hypothesis",
        "note": "At fixed speed, larger spatial features are expected to shift energy lower; this remains a proxy.",
    },
    "spectral_regularity_proxy": {
        "generated_metric": "spectral_entropy",
        "real_metric": "raw_spectral_entropy",
        "expected_direction": -1,
        "status": "raw_signal_proxy",
        "note": "Spectral entropy is now computed identically for real and generated signals, but remains a proxy for perceived regularity.",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train-only physical grounding of frozen Slide Prompt counterfactuals."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--signal-root", type=Path, default=DEFAULT_SIGNAL_ROOT)
    parser.add_argument("--counterfactual-csv", type=Path, default=DEFAULT_COUNTERFACTUAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force-bin", type=int, default=2, choices=range(5))
    parser.add_argument("--speed-bin", type=int, default=3, choices=range(6))
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def require(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}:\n  {path}")


def prepare_output(path: Path, overwrite: bool) -> Path:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {path}\nUse --overwrite to replace it.")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    path.mkdir(parents=True, exist_ok=False)
    return path


def parse_json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if pd.isna(value):
        return {}
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid structured_control_json: {value!r}") from exc
    return parsed if isinstance(parsed, dict) else {}


def ensure_time_channels(array: np.ndarray, expected_channels: int | None = None) -> np.ndarray:
    value = np.asarray(array, dtype=np.float32)
    if value.ndim == 1:
        return value[:, None]
    if value.ndim != 2:
        raise ValueError(f"Expected a 1-D/2-D signal, got shape {value.shape}")
    if expected_channels is not None:
        if value.shape[1] == expected_channels:
            return value
        if value.shape[0] == expected_channels:
            return value.T
    if value.shape[0] <= 12 and value.shape[1] > value.shape[0]:
        return value.T
    return value


def linear_resample(array: np.ndarray, target_length: int) -> np.ndarray:
    value = ensure_time_channels(array)
    if value.shape[0] == target_length:
        return value.astype(np.float32, copy=False)
    if value.shape[0] < 2:
        return np.repeat(value[:1], target_length, axis=0).astype(np.float32)
    source_x = np.linspace(0.0, 1.0, value.shape[0], dtype=np.float64)
    target_x = np.linspace(0.0, 1.0, target_length, dtype=np.float64)
    result = np.empty((target_length, value.shape[1]), dtype=np.float32)
    for channel in range(value.shape[1]):
        column = np.asarray(value[:, channel], dtype=np.float64)
        finite = np.isfinite(column)
        if finite.sum() == 0:
            result[:, channel] = 0.0
        elif finite.sum() == 1:
            result[:, channel] = float(column[finite][0])
        else:
            result[:, channel] = np.interp(
                target_x, source_x[finite], column[finite]
            ).astype(np.float32)
    return result


def load_raw_slide_signal(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        required = {"normal_force_n", "friction_force_n", "acceleration_centered_3d_g"}
        missing = sorted(required.difference(data.files))
        if missing:
            raise KeyError(f"Raw Slide file {path} is missing keys: {missing}")
        normal = linear_resample(np.asarray(data["normal_force_n"]), SLIDE_LENGTH)[:, 0]
        friction = linear_resample(np.asarray(data["friction_force_n"]), SLIDE_LENGTH)[:, 0]
        acceleration = linear_resample(
            ensure_time_channels(np.asarray(data["acceleration_centered_3d_g"]), 3),
            SLIDE_LENGTH,
        )
    signal = np.zeros((6, SLIDE_LENGTH), dtype=np.float32)
    signal[0] = normal
    signal[1] = friction
    signal[3:6] = acceleration.T
    return np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)


def spectral_metrics(acceleration: np.ndarray) -> dict[str, float]:
    value = np.asarray(acceleration, dtype=np.float64)
    value = value - value.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(value * np.hanning(value.shape[1])[None, :], axis=1)
    power = np.square(np.abs(spectrum)).sum(axis=0)
    frequency = np.fft.rfftfreq(value.shape[1], d=1.0 / FS_HZ)
    positive = frequency > 0.0
    power = power[positive]
    frequency = frequency[positive]
    total = float(power.sum()) + EPS
    probability = power / total
    entropy = -float(np.sum(probability * np.log(probability + EPS)))
    entropy /= max(math.log(max(len(probability), 2)), EPS)
    return {
        "spectral_centroid_hz": float(np.sum(frequency * power) / total),
        "spectral_entropy": float(entropy),
    }


def signal_metrics(signal: np.ndarray) -> dict[str, float]:
    value = np.asarray(signal[:, :SLIDE_LENGTH], dtype=np.float64)
    acceleration = value[3:6]
    result = {
        "friction_magnitude": float(np.mean(np.abs(value[1]))),
        "acceleration_rms": float(np.sqrt(np.mean(np.square(acceleration)))),
    }
    result.update(spectral_metrics(acceleration))
    return result


def extract_train_reference(
    manifest: pd.DataFrame,
    signal_root: Path,
    force_bin: int,
    speed_bin: int,
) -> pd.DataFrame:
    required = {"sample_id", "material_id", "modality", "split", "structured_control_json"}
    missing = sorted(required.difference(manifest.columns))
    if missing:
        raise KeyError(f"Manifest is missing columns: {missing}")

    selected = manifest[
        manifest["split"].astype(str).str.lower().eq("train")
        & manifest["modality"].astype(str).str.lower().eq("slide")
    ].copy()
    if selected.empty:
        raise RuntimeError("No Train/Slide rows were found in the manifest.")

    path_column = "target_signal_path" if "target_signal_path" in selected.columns else "output_path"
    if path_column not in selected.columns:
        raise KeyError("Manifest needs target_signal_path or output_path for raw-signal alignment.")
    records: list[dict[str, Any]] = []
    numeric_fields = (
        "force_bin",
        "speed_bin",
        "normal_force_n",
        "speed_mm_s",
        "friction_coefficient",
        "slide_acceleration_rms_g",
        "spectral_centroid_hz",
        "friction_variability",
    )
    for row in selected.itertuples(index=False):
        control = parse_json_object(getattr(row, "structured_control_json"))
        record = {
            "sample_id": str(getattr(row, "sample_id")),
            "material_id": str(getattr(row, "material_id")),
            "signal_relative_path": str(getattr(row, path_column)),
        }
        for name in numeric_fields:
            value = control.get(name, np.nan)
            record[name] = pd.to_numeric(value, errors="coerce")
        records.append(record)
    frame = pd.DataFrame(records)

    # Older manifests sometimes use acceleration_rms_g rather than the current
    # slide_acceleration_rms_g key.  Recover it without hiding missing data.
    if frame["slide_acceleration_rms_g"].isna().all():
        recovered = []
        for value in selected["structured_control_json"]:
            recovered.append(
                pd.to_numeric(parse_json_object(value).get("acceleration_rms_g", np.nan), errors="coerce")
            )
        frame["slide_acceleration_rms_g"] = recovered

    matched = frame[
        np.isclose(frame["force_bin"], float(force_bin), equal_nan=False)
        & np.isclose(frame["speed_bin"], float(speed_bin), equal_nan=False)
    ].copy()
    if matched.empty:
        combinations = (
            frame.dropna(subset=["force_bin", "speed_bin"])
            .groupby(["force_bin", "speed_bin"])
            .size()
            .sort_index()
        )
        raise RuntimeError(
            f"No Train/Slide rows match F{force_bin}/S{speed_bin}. "
            f"Available combinations:\n{combinations.to_string()}"
        )

    matched = matched.rename(
        columns={
            "slide_acceleration_rms_g": "acceleration_rms_g",
        }
    )
    matched["friction_force_proxy_n"] = np.abs(
        matched["friction_coefficient"] * matched["normal_force_n"]
    )

    raw_rows = []
    missing_files = []
    for row in matched.itertuples(index=False):
        candidate = Path(str(row.signal_relative_path))
        path = candidate if candidate.is_absolute() else signal_root / candidate
        if not path.is_file():
            missing_files.append(str(path))
            continue
        metric = signal_metrics(load_raw_slide_signal(path))
        raw_rows.append(
            {
                "sample_id": str(row.sample_id),
                **{f"raw_{name}": value for name, value in metric.items()},
            }
        )
    if missing_files:
        preview = "\n".join(f"  {value}" for value in missing_files[:10])
        raise FileNotFoundError(
            f"Missing {len(missing_files)} matched raw Slide files under {signal_root}.\n"
            f"First missing paths:\n{preview}\n"
            "Sync the required workspace/data/vibration/slide files and rerun."
        )
    raw_frame = pd.DataFrame(raw_rows)
    matched = matched.merge(raw_frame, on="sample_id", how="left", validate="one_to_one")
    return matched.reset_index(drop=True)


def metric_consistency_rows(frame: pd.DataFrame) -> pd.DataFrame:
    pairs = {
        "friction": ("friction_force_proxy_n", "raw_friction_magnitude"),
        "acceleration_rms": ("acceleration_rms_g", "raw_acceleration_rms"),
        "spectral_centroid": ("spectral_centroid_hz", "raw_spectral_centroid_hz"),
    }
    rows = []
    for name, (manifest_column, raw_column) in pairs.items():
        clean = frame[[manifest_column, raw_column]].dropna()
        left = clean[manifest_column].to_numpy(dtype=float)
        right = clean[raw_column].to_numpy(dtype=float)
        correlation = (
            float(np.corrcoef(left, right)[0, 1])
            if len(clean) >= 3 and np.std(left) > EPS and np.std(right) > EPS
            else math.nan
        )
        ratio = left / np.maximum(np.abs(right), EPS)
        rows.append(
            {
                "metric": name,
                "manifest_column": manifest_column,
                "raw_recomputed_column": raw_column,
                "samples": int(len(clean)),
                "manifest_mean": float(np.mean(left)) if len(clean) else math.nan,
                "raw_recomputed_mean": float(np.mean(right)) if len(clean) else math.nan,
                "manifest_over_raw_median_ratio": float(np.median(ratio)) if len(clean) else math.nan,
                "pearson": correlation,
                "same_definition_likely": bool(
                    len(clean) > 0
                    and 0.8 <= float(np.median(ratio)) <= 1.25
                    and (not np.isfinite(correlation) or correlation >= 0.8)
                ),
            }
        )
    return pd.DataFrame(rows)


def grouped_material_bootstrap_ci(
    frame: pd.DataFrame,
    value_column: str,
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    clean = frame[["material_id", value_column]].dropna()
    material_means = clean.groupby("material_id")[value_column].mean().to_numpy(dtype=float)
    if material_means.size == 0:
        return (math.nan, math.nan)
    if material_means.size == 1 or samples <= 0:
        value = float(material_means.mean())
        return (value, value)
    indices = rng.integers(0, material_means.size, size=(samples, material_means.size))
    means = material_means[indices].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def real_metric_summary(
    frame: pd.DataFrame,
    value_column: str,
    samples: int,
    rng: np.random.Generator,
) -> dict[str, float | int]:
    values = frame[value_column].dropna().to_numpy(dtype=float)
    if values.size == 0:
        return {
            "real_sample_count": 0,
            "real_material_count": 0,
            "real_material_balanced_mean": math.nan,
            "real_mean_ci_low": math.nan,
            "real_mean_ci_high": math.nan,
            "real_p01": math.nan,
            "real_p05": math.nan,
            "real_p25": math.nan,
            "real_p50": math.nan,
            "real_p75": math.nan,
            "real_p95": math.nan,
            "real_p99": math.nan,
        }
    clean = frame.dropna(subset=[value_column])
    material_means = clean.groupby("material_id")[value_column].mean()
    ci_low, ci_high = grouped_material_bootstrap_ci(clean, value_column, samples, rng)
    quantiles = np.quantile(values, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    return {
        "real_sample_count": int(len(clean)),
        "real_material_count": int(clean["material_id"].nunique()),
        "real_material_balanced_mean": float(material_means.mean()),
        "real_mean_ci_low": ci_low,
        "real_mean_ci_high": ci_high,
        "real_p01": float(quantiles[0]),
        "real_p05": float(quantiles[1]),
        "real_p25": float(quantiles[2]),
        "real_p50": float(quantiles[3]),
        "real_p75": float(quantiles[4]),
        "real_p95": float(quantiles[5]),
        "real_p99": float(quantiles[6]),
    }


def empirical_percentile(values: np.ndarray, query: float) -> float:
    clean = np.sort(values[np.isfinite(values)])
    if clean.size == 0 or not np.isfinite(query):
        return math.nan
    return float(100.0 * np.searchsorted(clean, query, side="right") / clean.size)


def plot_summary(axis_frame: pd.DataFrame, output: Path) -> None:
    available = axis_frame[axis_frame["real_reference_available"]].copy()
    if available.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    axes = axes.ravel()
    for axis, (_, row) in zip(axes, available.iterrows()):
        levels = np.array([0, 1, 2])
        generated = np.array(
            [row["generated_low"], row["generated_mid"], row["generated_high"]],
            dtype=float,
        )
        axis.axhspan(row["real_p05"], row["real_p95"], color="#DCE9F6", alpha=0.9, label="Real Train P05-P95")
        axis.axhline(row["real_p50"], color="#4C78A8", linestyle="--", linewidth=1.4, label="Real median")
        axis.plot(levels, generated, marker="o", color="#E45756", linewidth=2.0, label="Generated")
        axis.set_xticks(levels, ["Low", "Mid", "High"])
        axis.set_title(str(row["attribute"]))
        axis.set_ylabel(str(row["generated_metric"]))
        axis.grid(alpha=0.25)
    for axis in axes[len(available) :]:
        axis.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Slide semantic response vs matched Train physical range (F2/S3 by default)", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output / "slide_semantic_physical_grounding.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    require(args.manifest, "final training manifest")
    require(args.counterfactual_csv, "mask-robust counterfactual Prompt result")
    if not args.signal_root.is_dir():
        raise FileNotFoundError(f"Missing raw vibration root:\n  {args.signal_root}")
    output = prepare_output(args.output, args.overwrite)

    manifest = pd.read_csv(args.manifest)
    generated = pd.read_csv(args.counterfactual_csv)
    generated_required = {"attribute", "requested_level"}
    missing = sorted(generated_required.difference(generated.columns))
    if missing:
        raise KeyError(f"Counterfactual CSV is missing columns: {missing}")
    generated["requested_level"] = pd.to_numeric(generated["requested_level"], errors="raise").astype(int)
    if not set(generated["requested_level"].unique()).issubset({0, 1, 2}):
        raise ValueError("requested_level must contain only 0, 1, 2.")

    real = extract_train_reference(manifest, args.signal_root, args.force_bin, args.speed_bin)
    real.to_csv(output / "matched_train_slide_reference.csv", index=False, encoding="utf-8-sig")
    consistency = metric_consistency_rows(real)
    consistency.to_csv(output / "manifest_vs_raw_metric_consistency.csv", index=False, encoding="utf-8-sig")
    rng = np.random.default_rng(args.seed)

    rows: list[dict[str, Any]] = []
    level_rows: list[dict[str, Any]] = []
    for attribute, spec in AXES.items():
        metric = str(spec["generated_metric"])
        if metric not in generated.columns:
            raise KeyError(f"Counterfactual CSV is missing generated metric: {metric}")
        selected = generated[generated["attribute"].astype(str).eq(attribute)]
        if selected.empty:
            raise RuntimeError(f"Counterfactual CSV has no rows for attribute={attribute!r}")
        means = (
            selected.groupby("requested_level")[metric]
            .mean()
            .reindex([0, 1, 2])
            .to_numpy(dtype=float)
        )
        if not np.isfinite(means).all():
            raise RuntimeError(f"Non-finite or missing Low/Mid/High values for {attribute}/{metric}.")
        direction = int(spec["expected_direction"])
        directed_steps = direction * np.diff(means)
        direction_pass = bool(np.all(directed_steps > 0.0))

        real_metric = spec["real_metric"]
        reference_available = bool(real_metric is not None and str(real_metric) in real.columns)
        reference = real_metric_summary(real, str(real_metric), args.bootstrap_samples, rng) if reference_available else real_metric_summary(pd.DataFrame({"material_id": [], "missing": []}), "missing", 0, rng)
        real_values = (
            real[str(real_metric)].to_numpy(dtype=float)
            if reference_available
            else np.array([], dtype=float)
        )
        iqr = float(reference["real_p75"] - reference["real_p25"]) if reference_available else math.nan
        endpoint_signed = float(direction * (means[2] - means[0]))
        endpoint_iqr = endpoint_signed / max(abs(iqr), EPS) if np.isfinite(iqr) else math.nan

        in_broad_range = []
        percentiles = []
        for level, value in enumerate(means):
            if reference_available:
                within = bool(reference["real_p01"] <= value <= reference["real_p99"])
                percentile = empirical_percentile(real_values, float(value))
            else:
                within = False
                percentile = math.nan
            in_broad_range.append(within)
            percentiles.append(percentile)
            level_rows.append(
                {
                    "attribute": attribute,
                    "level": int(level),
                    "level_name": LEVEL_NAMES[level],
                    "generated_metric": metric,
                    "generated_value": float(value),
                    "real_reference_metric": real_metric,
                    "real_empirical_percentile": percentile,
                    "within_real_p01_p99": within if reference_available else None,
                }
            )

        row = {
            "attribute": attribute,
            "generated_metric": metric,
            "real_reference_metric": real_metric,
            "evidence_status": str(spec["status"]),
            "expected_direction": direction,
            "generated_low": float(means[0]),
            "generated_mid": float(means[1]),
            "generated_high": float(means[2]),
            "generated_direction_pass": direction_pass,
            "directed_low_to_mid_change": float(directed_steps[0]),
            "directed_mid_to_high_change": float(directed_steps[1]),
            "directed_endpoint_span": endpoint_signed,
            "directed_endpoint_span_real_iqr": float(endpoint_iqr),
            "real_reference_available": reference_available,
            "generated_levels_within_real_p01_p99": int(sum(in_broad_range)),
            "generated_low_real_percentile": float(percentiles[0]),
            "generated_mid_real_percentile": float(percentiles[1]),
            "generated_high_real_percentile": float(percentiles[2]),
            "interpretation_note": str(spec["note"]),
        }
        row.update(reference)
        rows.append(row)

    axis_frame = pd.DataFrame(rows)
    level_frame = pd.DataFrame(level_rows)
    axis_frame.to_csv(
        output / "slide_semantic_physical_axis_summary.csv", index=False, encoding="utf-8-sig"
    )
    level_frame.to_csv(
        output / "slide_semantic_physical_levels.csv", index=False, encoding="utf-8-sig"
    )
    plot_summary(axis_frame, output)

    friction = axis_frame.loc[axis_frame["attribute"].eq("friction")].iloc[0]
    # This is intentionally a narrow engineering gate.  It does not use
    # roughness/grain/regularity because those proxies lack independent human
    # labels.  Passing means only that the current deterministic Slide response
    # is physically plausible enough to justify the next model experiment.
    friction_gate = bool(
        friction["generated_direction_pass"]
        and int(friction["generated_levels_within_real_p01_p99"]) == 3
    )
    if friction_gate:
        decision = "proceed_to_small_slide_generator_grounding_experiment"
        next_step = (
            "The hard friction plausibility gate passed. Freeze this Reasoner and run one "
            "small Slide generator experiment with a Train-only friction-direction regularizer; "
            "keep Codec, Diffusion, Critic and PPO frozen. Independent semantic/haptic validation "
            "is still required before a correctness claim."
        )
    else:
        decision = "do_not_retrain_diffusion_fix_slide_physical_grounding_first"
        next_step = (
            "The current deterministic Slide response does not yet pass the hard friction "
            "direction-and-range gate. Do not retrain Diffusion. First add one Train-only "
            "friction-direction/range constraint to the Slide deterministic generator while "
            "freezing the accepted Reasoner, Codec, Press and Tap paths."
        )

    summary = {
        "completed": True,
        "evaluation_name": "Train-only Slide Semantic-Physical Grounding Diagnostic",
        "new_model_trained": False,
        "models_frozen": True,
        "train_metadata_used": True,
        "validation_used": False,
        "test_used": False,
        "raw_target_waveforms_used": True,
        "raw_target_waveform_split": "train_only",
        "target_derived_metadata_used_as_generator_input": False,
        "reference_condition": {
            "action": "slide",
            "force_bin": int(args.force_bin),
            "speed_bin": int(args.speed_bin),
            "meaning": "offline achieved-condition labels; not a real-time deployment claim",
        },
        "matched_train_samples": int(len(real)),
        "matched_train_materials": int(real["material_id"].nunique()),
        "counterfactual_prompt_rows": int(len(generated)),
        "manifest_vs_raw_metric_consistency": consistency.replace({np.nan: None}).to_dict(orient="records"),
        "axis_results": axis_frame.replace({np.nan: None}).to_dict(orient="records"),
        "hard_physical_gate": {
            "axis": "friction",
            "requires_monotonic_direction": True,
            "requires_all_levels_within_real_p01_p99": True,
            "passed": friction_gate,
        },
        "decision": decision,
        "ready_for_slide_diffusion_retraining": False,
        "semantic_correctness_claimed": False,
        "human_perceptual_correctness_claimed": False,
        "limitations": [
            "The real reference is recomputed from Train raw signals with the same metric code used for generated signals.",
            "Manifest target-derived scalars are used only to audit whether older metric definitions are compatible.",
            "The generic counterfactual Prompts are not paired with specific material identities.",
            "Roughness, grain and texture-scale metrics are proxies rather than human labels.",
            "Spectral entropy is an objective proxy and still requires independent perceptual validation.",
            "Passing this screen would justify a controlled generator experiment, not a perceptual claim.",
        ],
        "next_step": next_step,
        "files": [
            "matched_train_slide_reference.csv",
            "manifest_vs_raw_metric_consistency.csv",
            "slide_semantic_physical_axis_summary.csv",
            "slide_semantic_physical_levels.csv",
            "slide_semantic_physical_grounding.png",
        ],
    }
    summary_path = output / "slide_semantic_physical_grounding_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n===== Slide Semantic-Physical Grounding Diagnostic Complete =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
