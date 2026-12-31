from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = PROJECT_ROOT / "src_clean" / "training" / "train_codec_shared_high.py"
OUTPUT = config.RUN_ROOT / "experiment3_shared_high_final" / "final_shared_high_200"


def main():
    cmd = [
        sys.executable, str(TRAIN_SCRIPT),
        "--manifest", str(config.CAPTION_MANIFEST),
        "--signal-root", str(config.VIBRATION_ROOT),
        "--normalization", str(config.SIGNAL_NORMALIZATION),
        "--semantic-targets", str(config.PHYSICS_SEMANTIC_CSV),
        "--output", str(OUTPUT),
        "--epochs", "200",
        "--batch-size", "7",
        "--repeats-per-material", "8",
        "--learning-rate", "0.0006",
        "--weight-decay", "0.0002",
        "--semantic-loss-weight", "0.15",
        "--patience", "22",
        "--grad-clip", "5.0",
        "--num-workers", "0",
        "--seed", "2026",
        "--private-blocks", "2",
        "--ablation", "final_shared_high",
        "--deterministic",
        "--overwrite",
    ]
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


if __name__ == "__main__":
    main()
