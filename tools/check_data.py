"""Check the processed paper split. The optional full check reads all signal arrays."""
import argparse
import csv
from collections import Counter

import config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Read all NPZs with the model loader")
    args = parser.parse_args()
    for path in [config.CAPTION_MANIFEST, config.SIGNAL_NORMALIZATION, config.PHYSICS_SEMANTIC_CSV]:
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Set HAPTIC_DATA_ROOT to the processed data folder.")
    with config.CAPTION_MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for field, expected in [("modality", {"press":100, "tap":600, "slide":2275}),
                            ("split", {"train":2066, "val":311, "test":598})]:
        actual = Counter(row[field] for row in rows)
        if actual != expected:
            raise SystemExit(f"Unexpected {field} counts: {actual}")
        print(field, dict(actual))
    if len({r["sample_id"] for r in rows}) != 2975:
        raise SystemExit("Sample identifiers must be unique")
    splits = [{r["material_id"] for r in rows if r["split"] == s} for s in ("train","val","test")]
    if list(map(len,splits)) != [35,5,10] or len(set.union(*splits)) != 50:
        raise SystemExit("Material overlap or incorrect split")
    for row in rows:
        path = (config.VIBRATION_ROOT / row["target_signal_path"]).resolve()
        if not path.is_relative_to(config.VIBRATION_ROOT.resolve()) or not path.is_file():
            raise SystemExit(f"Invalid signal file: {path}")
    print("Validated 2,975 paths and 50 disjointly split materials.")
    if args.full:
        import torch
        from src_clean.data.dataset import SENS3MultimodalDataset, MODALITY_VALID_LENGTH
        torch.set_num_threads(1)
        ds = SENS3MultimodalDataset(config.CAPTION_MANIFEST, config.VIBRATION_ROOT, config.SIGNAL_NORMALIZATION)
        expected_channels = {
            "press": [1, 0, 1, 0, 0, 0],
            "tap": [1, 0, 0, 1, 1, 1],
            "slide": [1, 1, 0, 1, 1, 1],
        }
        for i in range(len(ds)):
            item = ds[i]
            if (tuple(item["signal"].shape) != (6, 5000)
                    or int(item["valid_length"]) != MODALITY_VALID_LENGTH[item["modality"]]
                    or item["channel_mask"].tolist() != expected_channels[item["modality"]]
                    or not torch.equal(item["time_mask"].bool(), torch.arange(5000) < int(item["valid_length"]))
                    or not torch.isfinite(item["control"]).all()
                    or not torch.isfinite(item["signal"]).all()):
                raise SystemExit(f"Invalid sample: {item['sample_id']}")
        print(f"Loaded and checked {len(ds)} signals.")


if __name__ == "__main__":
    main()
