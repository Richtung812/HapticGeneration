# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src_clean.data.dataset import (
    CONTROL_NAMES,
    SENS3MultimodalDataset,
    sens3_collate_fn,
)
from src_clean.models.codec_base import (
    TriFHapCodec,
    TriFHapCodecConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export V4.2-PSMA haptic latent factors for "
            "language-conditioned haptic generation."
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
        "--checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=24,
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def move_batch(
    batch: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    result = dict(batch)

    for key in [
        "signal",
        "time_mask",
        "channel_mask",
        "action_id",
        "control",
        "control_mask",
    ]:
        result[key] = batch[key].to(
            device,
            non_blocking=True,
        )

    return result


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[TriFHapCodec, dict[str, Any]]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain model_state_dict."
        )

    config = TriFHapCodecConfig.from_dict(
        checkpoint["model_config"]
    )

    model = TriFHapCodec(
        config
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint


@torch.no_grad()
def export_split(
    model: TriFHapCodec,
    dataset: SENS3MultimodalDataset,
    split: str,
    output_root: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> dict[str, Any]:
    loader = DataLoader(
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

    sample_ids = []
    material_ids = []
    participant_ids = []
    modalities = []
    action_ids = []
    user_texts = []
    action_texts = []
    signal_paths = []

    z_material_list = []
    z_low_list = []
    z_high_list = []

    control_list = []
    control_mask_list = []

    for batch in loader:
        moved = move_batch(
            batch,
            device,
        )

        _, factors = model(
            moved["signal"],
            moved["time_mask"],
            moved["channel_mask"],
            moved["action_id"],
        )

        z_material_list.append(
            factors["z_material"]
            .detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.float16)
        )
        z_low_list.append(
            factors["z_low"]
            .detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.float16)
        )
        z_high_list.append(
            factors["z_high"]
            .detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.float16)
        )

        control_list.append(
            moved["control"]
            .detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        control_mask_list.append(
            moved["control_mask"]
            .detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        sample_ids.extend(
            [str(v) for v in batch["sample_id"]]
        )
        material_ids.extend(
            [int(v) for v in batch["material_id"]]
        )
        participant_ids.extend(
            [int(v) for v in batch["participant_id"]]
        )
        modalities.extend(
            [str(v) for v in batch["modality"]]
        )
        action_ids.extend(
            moved["action_id"]
            .detach()
            .cpu()
            .tolist()
        )
        user_texts.extend(
            [str(v) for v in batch["user_text"]]
        )
        action_texts.extend(
            [str(v) for v in batch["action_text"]]
        )
        signal_paths.extend(
            [str(v) for v in batch["signal_path"]]
        )

    z_material = np.concatenate(
        z_material_list,
        axis=0,
    )
    z_low = np.concatenate(
        z_low_list,
        axis=0,
    )
    z_high = np.concatenate(
        z_high_list,
        axis=0,
    )
    control = np.concatenate(
        control_list,
        axis=0,
    )
    control_mask = np.concatenate(
        control_mask_list,
        axis=0,
    )

    expected_count = len(dataset)

    if not (
        len(sample_ids)
        == z_material.shape[0]
        == z_low.shape[0]
        == z_high.shape[0]
        == control.shape[0]
        == expected_count
    ):
        raise RuntimeError(
            "Exported array lengths do not match dataset length."
        )

    if not (
        np.isfinite(z_material).all()
        and np.isfinite(z_low).all()
        and np.isfinite(z_high).all()
        and np.isfinite(control).all()
    ):
        raise RuntimeError(
            f"Nonfinite values detected in {split} latent export."
        )

    latent_path = (
        output_root
        / f"{split}_latent_factors_v1.npz"
    )

    np.savez_compressed(
        latent_path,
        sample_id=np.asarray(
            sample_ids,
            dtype=str,
        ),
        material_id=np.asarray(
            material_ids,
            dtype=np.int32,
        ),
        participant_id=np.asarray(
            participant_ids,
            dtype=np.int16,
        ),
        modality=np.asarray(
            modalities,
            dtype=str,
        ),
        action_id=np.asarray(
            action_ids,
            dtype=np.int64,
        ),
        z_material=z_material,
        z_low=z_low,
        z_high=z_high,
        control=control,
        control_mask=control_mask,
    )

    metadata = pd.DataFrame({
        "sample_id": sample_ids,
        "material_id": material_ids,
        "participant_id": participant_ids,
        "split": [split] * expected_count,
        "modality": modalities,
        "action_id": action_ids,
        "text_input_primary_en": user_texts,
        "action_text_input_en": action_texts,
        "signal_path": signal_paths,
    })

    metadata_path = (
        output_root
        / f"{split}_latent_metadata_v1.csv"
    )

    metadata.to_csv(
        metadata_path,
        index=False,
        encoding="utf-8-sig",
    )

    return {
        "split": split,
        "count": int(expected_count),
        "latent_file": str(latent_path),
        "metadata_file": str(metadata_path),
        "z_material_shape": list(
            z_material.shape
        ),
        "z_low_shape": list(
            z_low.shape
        ),
        "z_high_shape": list(
            z_high.shape
        ),
        "control_shape": list(
            control.shape
        ),
        "z_material_dtype": str(
            z_material.dtype
        ),
        "z_low_dtype": str(
            z_low.dtype
        ),
        "z_high_dtype": str(
            z_high.dtype
        ),
    }


def main() -> None:
    args = parse_args()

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

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model, checkpoint = load_model(
        args.checkpoint.resolve(),
        device,
    )

    split_summaries = {}

    for split in [
        "train",
        "val",
        "test",
    ]:
        dataset = SENS3MultimodalDataset(
            manifest_csv=(
                args.manifest
            ),
            signal_root=(
                args.signal_root
            ),
            normalization_json=(
                args.normalization
            ),
            split=split,
            use_text_augmentation=False,
        )

        split_summaries[split] = (
            export_split(
                model=model,
                dataset=dataset,
                split=split,
                output_root=output_root,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=device,
            )
        )

        print(
            f"{split}: "
            f"{split_summaries[split]['count']} samples"
        )

    total_count = sum(
        value["count"]
        for value in split_summaries.values()
    )

    expected_counts = {
        "train": 2066,
        "val": 311,
        "test": 598,
    }

    count_check = {
        split: (
            split_summaries[
                split
            ][
                "count"
            ]
            == expected
        )
        for split, expected in expected_counts.items()
    }

    summary = {
        "completed": True,
        "model": (
            "TriF-HapCodec V4.2-PSMA"
        ),
        "checkpoint": str(
            args.checkpoint.resolve()
        ),
        "checkpoint_epoch": int(
            checkpoint.get(
                "epoch",
                -1,
            )
        ),
        "device": str(device),
        "total_samples": int(
            total_count
        ),
        "expected_total_samples": 2975,
        "count_check": count_check,
        "all_count_checks_passed": bool(
            all(
                count_check.values()
            )
            and total_count == 2975
        ),
        "latent_interpretation": {
            "z_material": (
                "Action-conditioned content/material-response code. "
                "Do NOT interpret as a proven universal cross-action "
                "material identity code."
            ),
            "z_low": (
                "Coarse low-frequency haptic dynamics."
            ),
            "z_high": (
                "Fine high-frequency/vibrotactile dynamics."
            ),
        },
        "factor_shapes_per_sample": {
            "z_material": [
                128
            ],
            "z_low": [
                128,
                40,
            ],
            "z_high": [
                64,
                160,
            ],
            "control": [
                len(
                    CONTROL_NAMES
                )
            ],
        },
        "splits": split_summaries,
        "next_stage_target": (
            "Train a language-conditioned, action-adaptive latent "
            "generator: Text + Action + Structured Control -> "
            "z_material + z_low + z_high. "
            "Keep the V4.2 decoder frozen."
        ),
    }

    (
        output_root
        / "latent_export_summary_v1.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
        output_root
        / "control_names_v1.json"
    ).write_text(
        json.dumps(
            CONTROL_NAMES,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n===== Latent export complete ====="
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
