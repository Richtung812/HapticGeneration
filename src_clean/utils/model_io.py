from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src_clean.models.generator import SHGConfig, SemanticHapticGeneratorV1
from src_clean.models.final_codec_adapter import load_final_shared_high_codec


def safe_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_latent_stats(path: Path):
    with np.load(path, allow_pickle=False) as data:
        return {
            key: np.asarray(data[key], dtype=np.float32)
            for key in [
                "z_material_mean",
                "z_material_std",
                "z_low_mean",
                "z_low_std",
                "z_high_mean",
                "z_high_std",
            ]
        }


def denormalize(value, action_id, mean, std):
    mean_tensor = torch.as_tensor(mean, dtype=value.dtype, device=value.device)
    std_tensor = torch.as_tensor(std, dtype=value.dtype, device=value.device)
    return value * std_tensor[action_id] + mean_tensor[action_id]


def move_batch(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def load_generator(checkpoint_path: Path, device: torch.device):
    checkpoint = safe_load(checkpoint_path, device)
    config = SHGConfig.from_dict(checkpoint["model_config"])
    model = SemanticHapticGeneratorV1(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def load_codec(checkpoint_path: Path, device: torch.device):
    """Load the CURRENT final Shared-High codec, not the legacy TriFHapCodec."""
    model, _checkpoint = load_final_shared_high_codec(checkpoint_path, device)
    return model
