# -*- coding: utf-8 -*-
"""Stage-2 generator fine-tuning against the CURRENT final Shared-High codec."""
from __future__ import annotations

from pathlib import Path
import torch

from src_clean.training import train_generator_stage2 as base
from src_clean.models.final_codec_adapter import load_final_shared_high_codec


def load_codec(checkpoint_path: Path, device: torch.device):
    codec, checkpoint = load_final_shared_high_codec(checkpoint_path, device)
    print("\n===== FINAL SHARED-HIGH CODEC LOADED FOR STAGE-2 =====")
    print(f"Checkpoint  : {checkpoint_path}")
    print(f"Codec epoch : {checkpoint.get('epoch', -1)}")
    print("z_high      : action-specific shared prototype")
    print("Codec frozen: YES")
    return codec, checkpoint


base.load_codec = load_codec

if __name__ == "__main__":
    base.main()
