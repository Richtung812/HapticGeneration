# -*- coding: utf-8 -*-
"""
FINAL language-generator retraining for the 200-epoch Shared-High codec.

Why this step is necessary
--------------------------
The earlier Shared-High generator was trained with the older Shared-High codec
checkpoint (best epoch 135). Experiment 3 later retrained and locked a stronger
Shared-High codec (best epoch 194). Therefore Stage-1 and Stage-2 must be
retrained once against the FINAL codec before Experiment 4 is rerun.

Protocol
--------
- Codec: final 200-epoch Shared-High checkpoint
- Generator seed: 2028 (fixed; no new seed search)
- TRAIN + VAL only
- TEST IS NOT USED
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import config


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPORT_SCRIPT = (
    PROJECT_ROOT
    / "src_clean"
    / "pipelines"
    / "export_final_latents_trainval.py"
)

STAGE2_ADAPTER = (
    PROJECT_ROOT
    / "src_clean"
    / "training"
    / "train_generator_stage2_final.py"
)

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

STAGE1_CHECKPOINT = (
    STAGE1_ROOT
    / "best_semantic_haptic_generator_action_observable.pt"
)

LATENT_NORMALIZATION = (
    STAGE1_ROOT
    / "latent_normalization_train_only.npz"
)

STAGE2_ROOT = (
    config.RUN_ROOT
    / "generator_stage2_shared_high_final200_seed2028"
)

STAGE2_SUMMARY = (
    STAGE2_ROOT
    / "training_summary.json"
)

STAGE2_CHECKPOINT = (
    STAGE2_ROOT
    / "best_semantic_haptic_generator_stage2.pt"
)

SEED = 2028

# Historical validation references only; not used for tuning.
OLD_PARTIAL_SHARED = {
    "press": 0.171346,
    "tap": 0.709238,
    "slide": 0.862351,
    "macro_total": 0.580978,
    "macro_mae": 0.242784,
}

OLD_SHARED_HIGH_135 = {
    "press": 0.187042,
    "tap": 0.446336,
    "slide": 0.851195,
    "macro_total": 0.494858,
    "macro_mae": 0.201870,
}


def require(
    path: Path,
    name: str,
) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"\n{name} not found:\n{path}\n"
        )


def run(
    command: list[str],
) -> None:
    print(
        "\nRUN:"
    )
    print(
        " ".join(command)
    )

    subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        check=True,
    )


def main() -> None:
    require(
        PROJECT_ROOT
        / "src_clean"
        / "models"
        / "codec_shared_high.py",
        "Final Shared-High codec model",
    )
    require(
        PROJECT_ROOT
        / "src_clean"
        / "models"
        / "final_codec_adapter.py",
        "Final Shared-High codec adapter",
    )
    require(
        PROJECT_ROOT
        / "src_clean"
        / "training"
        / "train_generator_stage1.py",
        "generator_train.py",
    )
    require(
        PROJECT_ROOT
        / "src_clean"
        / "training"
        / "train_generator_stage2.py",
        "generator_finetune.py",
    )
    require(
        EXPORT_SCRIPT,
        "Final latent export script",
    )
    require(
        STAGE2_ADAPTER,
        "Final Stage-2 adapter",
    )
    require(
        CODEC_CHECKPOINT,
        "Final 200-epoch Shared-High codec checkpoint",
    )

    print(
        "\n============================================================"
    )
    print(
        "FINAL SHARED-HIGH GENERATOR RETRAINING"
    )
    print(
        "============================================================"
    )
    print(
        "Codec            : Final Shared-High 200-epoch"
    )
    print(
        "Codec best epoch : expected 194"
    )
    print(
        f"Generator seed   : {SEED}"
    )
    print(
        "Seed search      : NO"
    )
    print(
        "Train/Val        : YES"
    )
    print(
        "Test used        : NO"
    )
    print(
        "============================================================\n"
    )

    # --------------------------------------------------------
    # 1. Export final-codec latent targets
    # --------------------------------------------------------
    run(
        [
            sys.executable,
            str(EXPORT_SCRIPT),
        ]
    )

    require(
        LATENT_ROOT
        / "train_latent_factors_v1.npz",
        "Final Shared-High train latent file",
    )
    require(
        LATENT_ROOT
        / "val_latent_factors_v1.npz",
        "Final Shared-High val latent file",
    )

    # --------------------------------------------------------
    # 2. Stage-1 generator
    # --------------------------------------------------------
    run(
        [
            sys.executable,
            str(
                PROJECT_ROOT
                / "src_clean"
                / "training"
                / "train_generator_stage1.py"
            ),
            "--semantic-root",
            str(config.HAPTIC_SEMANTIC_ROOT),
            "--latent-root",
            str(LATENT_ROOT),
            "--semantic-mode",
            "action_observable",
            "--output",
            str(STAGE1_ROOT),
            "--epochs",
            "180",
            "--batch-size",
            "32",
            "--learning-rate",
            "0.0003",
            "--weight-decay",
            "0.0001",
            "--patience",
            "30",
            "--num-workers",
            "0",
            "--seed",
            str(SEED),
            "--grad-clip",
            "5.0",
            "--overwrite",
        ]
    )

    require(
        STAGE1_CHECKPOINT,
        "Final Shared-High Stage-1 checkpoint",
    )
    require(
        LATENT_NORMALIZATION,
        "Final Shared-High latent normalization",
    )

    # --------------------------------------------------------
    # 3. Stage-2 generator
    # --------------------------------------------------------
    run(
        [
            sys.executable,
            str(STAGE2_ADAPTER),
            "--semantic-root",
            str(config.HAPTIC_SEMANTIC_ROOT),
            "--manifest",
            str(config.CAPTION_MANIFEST),
            "--signal-root",
            str(config.VIBRATION_ROOT),
            "--signal-normalization",
            str(config.SIGNAL_NORMALIZATION),
            "--latent-root",
            str(LATENT_ROOT),
            "--latent-normalization",
            str(LATENT_NORMALIZATION),
            "--stage1-checkpoint",
            str(STAGE1_CHECKPOINT),
            "--codec-checkpoint",
            str(CODEC_CHECKPOINT),
            "--output",
            str(STAGE2_ROOT),
            "--epochs",
            "100",
            "--batch-size",
            "12",
            "--learning-rate",
            "0.0001",
            "--weight-decay",
            "0.0001",
            "--latent-weight",
            "0.50",
            "--signal-weight",
            "1.00",
            "--signal-ramp-epochs",
            "10",
            "--patience",
            "20",
            "--grad-clip",
            "5.0",
            "--num-workers",
            "0",
            "--seed",
            str(SEED),
            "--overwrite",
        ]
    )

    require(
        STAGE2_SUMMARY,
        "Final Shared-High Stage-2 summary",
    )
    require(
        STAGE2_CHECKPOINT,
        "Final Shared-High Stage-2 checkpoint",
    )

    summary = json.loads(
        STAGE2_SUMMARY.read_text(
            encoding="utf-8"
        )
    )

    if bool(
        summary.get(
            "test_used",
            True,
        )
    ):
        raise RuntimeError(
            "Unexpected TEST usage detected."
        )

    val = summary["best_validation"]

    current = {
        "press": float(val["press_signal_total"]),
        "tap": float(val["tap_signal_total"]),
        "slide": float(val["slide_signal_total"]),
        "macro_total": float(val["macro_signal_total"]),
        "macro_mae": float(val["macro_signal_mae"]),
    }

    print(
        "\n\n===== FINAL SHARED-HIGH GENERATOR VALIDATION COMPLETE ====="
    )
    print(
        "Model | Press Total | Tap Total | Slide Total | "
        "Macro Total | Macro MAE"
    )
    print(
        "-" * 110
    )

    print(
        "Old Partial Shared | "
        f"{OLD_PARTIAL_SHARED['press']:.6f} | "
        f"{OLD_PARTIAL_SHARED['tap']:.6f} | "
        f"{OLD_PARTIAL_SHARED['slide']:.6f} | "
        f"{OLD_PARTIAL_SHARED['macro_total']:.6f} | "
        f"{OLD_PARTIAL_SHARED['macro_mae']:.6f}"
    )

    print(
        "Shared-High (old codec ep135) | "
        f"{OLD_SHARED_HIGH_135['press']:.6f} | "
        f"{OLD_SHARED_HIGH_135['tap']:.6f} | "
        f"{OLD_SHARED_HIGH_135['slide']:.6f} | "
        f"{OLD_SHARED_HIGH_135['macro_total']:.6f} | "
        f"{OLD_SHARED_HIGH_135['macro_mae']:.6f}"
    )

    print(
        "Final Shared-High (codec ep194) | "
        f"{current['press']:.6f} | "
        f"{current['tap']:.6f} | "
        f"{current['slide']:.6f} | "
        f"{current['macro_total']:.6f} | "
        f"{current['macro_mae']:.6f}"
    )

    change_vs_old_shared = (
        current["macro_total"]
        / OLD_SHARED_HIGH_135["macro_total"]
        - 1.0
    ) * 100.0

    mae_change_vs_old_shared = (
        current["macro_mae"]
        / OLD_SHARED_HIGH_135["macro_mae"]
        - 1.0
    ) * 100.0

    print(
        "\nFinal200 vs old Shared-High:"
    )
    print(
        f"Macro Total change: {change_vs_old_shared:+.2f}%"
    )
    print(
        f"Macro MAE change  : {mae_change_vs_old_shared:+.2f}%"
    )
    print(
        f"Best Stage-2 epoch: {summary.get('best_epoch')}"
    )
    print(
        f"Checkpoint        : {STAGE2_CHECKPOINT}"
    )
    print(
        "Test used         : NO"
    )

    print(
        "\n下一步：只有这一步完成后，才重新跑实验四语义可控性。"
    )
    print(
        "把上面的 FINAL SHARED-HIGH GENERATOR VALIDATION COMPLETE "
        "整张表发给 ChatGPT。"
    )


if __name__ == "__main__":
    main()
