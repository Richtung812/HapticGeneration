# -*- coding: utf-8 -*-
"""
Export TRAIN + VAL latent targets from the FINAL 200-epoch Shared-High codec.

TEST IS NOT USED.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

import config
from src_clean.data import latent_export as base

from src_clean.data.dataset import SENS3MultimodalDataset
from src_clean.models.final_codec_adapter import (
    load_final_shared_high_codec,
)


CHECKPOINT = (
    config.RUN_ROOT
    / "experiment3_shared_high_final"
    / "final_shared_high_200"
    / "best_shared_high_experiment3_final_shared_high.pt"
)

OUTPUT_ROOT = (
    config.DATA_ROOT
    / "latents_shared_high_final200"
)


def require(
    path: Path,
    name: str,
) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"\n{name} not found:\n{path}\n"
        )


def main() -> None:
    require(
        CHECKPOINT,
        "Final Shared-High 200-epoch checkpoint",
    )

    output = OUTPUT_ROOT.resolve()

    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing latent data: {output}")

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model, checkpoint = (
        load_final_shared_high_codec(
            CHECKPOINT,
            device,
        )
    )

    expected = {
        "train": 2066,
        "val": 311,
    }

    summaries = {}

    print(
        "\n============================================================"
    )
    print(
        "FINAL SHARED-HIGH 200 | LATENT EXPORT"
    )
    print(
        "============================================================"
    )
    print(
        f"Codec checkpoint : {CHECKPOINT}"
    )
    print(
        f"Codec best epoch : {checkpoint.get('epoch', -1)}"
    )
    print(
        "Splits           : TRAIN + VAL only"
    )
    print(
        "Test used        : NO"
    )
    print(
        "============================================================\n"
    )

    for split in [
        "train",
        "val",
    ]:
        dataset = SENS3MultimodalDataset(
            manifest_csv=config.CAPTION_MANIFEST,
            signal_root=config.VIBRATION_ROOT,
            normalization_json=config.SIGNAL_NORMALIZATION,
            split=split,
            use_text_augmentation=False,
            random_seed=2026,
        )

        summary = base.export_split(
            model=model,
            dataset=dataset,
            split=split,
            output_root=output,
            batch_size=24,
            num_workers=0,
            device=device,
        )

        if int(summary["count"]) != expected[split]:
            raise RuntimeError(
                f"{split}: expected {expected[split]}, "
                f"got {summary['count']}"
            )

        summaries[split] = summary

        print(
            f"{split:>5s}: "
            f"N={summary['count']} | "
            f"z_material={summary['z_material_shape']} | "
            f"z_low={summary['z_low_shape']} | "
            f"z_high={summary['z_high_shape']}"
        )

    report = {
        "completed": True,
        "test_used": False,
        "codec_checkpoint": str(
            CHECKPOINT.resolve()
        ),
        "codec_epoch": int(
            checkpoint.get(
                "epoch",
                -1,
            )
        ),
        "representation": (
            "material representation + sample-specific low-frequency dynamics "
            "+ action-specific shared high-frequency prototype"
        ),
        "splits": summaries,
    }

    (
        output
        / "latent_export_summary_final_shared_high200.json"
    ).write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\nOutput root: {output}"
    )
    print(
        "Test used: NO"
    )


if __name__ == "__main__":
    main()
