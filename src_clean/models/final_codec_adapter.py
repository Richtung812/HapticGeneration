# -*- coding: utf-8 -*-
"""
Final Shared-High codec adapter for the language generator.

The final Experiment-3 codec uses:
    material representation
  + sample-specific low-frequency dynamics
  + action-specific shared high-frequency prototype

During language-conditioned decoding, z_high must come from the learned
action-specific prototype, not from the generator's sample-specific prediction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src_clean.models.codec_base import TriFHapCodecConfig
from src_clean.models.codec_shared_high import (
    SharedHighExperiment3Codec,
)


class FinalSharedHighCodec(
    SharedHighExperiment3Codec
):
    def __init__(
        self,
        config: TriFHapCodecConfig | None = None,
        private_blocks: int = 2,
    ) -> None:
        super().__init__(
            config=config,
            private_blocks=private_blocks,
            variant="final_shared_high",
        )

    def decode_action(
        self,
        action: str,
        factors: dict[str, torch.Tensor],
        time_mask: torch.Tensor,
        channel_mask: torch.Tensor,
    ) -> torch.Tensor:
        replaced = dict(factors)

        batch_size = int(
            replaced["z_low"].shape[0]
        )

        # Enforce the learned action-specific shared prototype.
        replaced["z_high"] = (
            self.high_prototypes[action]
            .expand(
                batch_size,
                -1,
                -1,
            )
        )

        return super().decode_action(
            action,
            replaced,
            time_mask,
            channel_mask,
        )


def safe_load(
    path: Path,
    device: torch.device,
) -> dict[str, Any]:
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location=device,
        )


def load_final_shared_high_codec(
    checkpoint_path: Path,
    device: torch.device,
):
    checkpoint = safe_load(
        checkpoint_path,
        device,
    )

    config = TriFHapCodecConfig.from_dict(
        checkpoint["model_config"]
    )

    private_blocks = int(
        checkpoint.get(
            "private_blocks",
            2,
        )
    )

    codec = FinalSharedHighCodec(
        config=config,
        private_blocks=private_blocks,
    ).to(device)

    codec.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    codec.eval()

    for parameter in codec.parameters():
        parameter.requires_grad = False

    return codec, checkpoint
