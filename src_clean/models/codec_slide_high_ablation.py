# -*- coding: utf-8 -*-
"""Targeted Slide high-frequency codec ablations.

The existing final Shared-High codec uses one learned high-frequency prototype
per action.  This module keeps that model intact and adds two controlled Slide
alternatives:

``sample_specific_high``
    z_high is projected from the encoder feature at temporal length 160.

``residual_high``
    z_high is the learned Slide prototype plus a bounded, sample-specific
    residual projected from the same length-160 encoder feature.

``shared_high``
    The original representation.  It is included as a same-budget fine-tuning
    control so that extra optimization is not confused with architectural gain.

Only the Slide high branch is intended to be trainable.  Press/Tap, the shared
encoder, z_material, z_low and every low-frequency decoder parameter remain
bitwise warm-started from the original checkpoint.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src_clean.models.codec_base import ResidualConvBlock, TriFHapCodecConfig
from src_clean.models.codec_shared_high import SharedHighExperiment3Codec


SLIDE_HIGH_VARIANTS = {
    "shared_high",
    "sample_specific_high",
    "residual_high",
}


def safe_load(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


class SlideHighAblationCodec(SharedHighExperiment3Codec):
    """Warm-startable codec with a targeted Slide high-frequency branch."""

    def __init__(
        self,
        config: TriFHapCodecConfig | None = None,
        private_blocks: int = 2,
        slide_high_variant: str = "residual_high",
        residual_scale_initial: float = 0.10,
        residual_scale_maximum: float = 1.0,
    ) -> None:
        super().__init__(
            config=config,
            private_blocks=private_blocks,
            variant="final_shared_high",
        )
        if slide_high_variant not in SLIDE_HIGH_VARIANTS:
            raise ValueError(
                f"slide_high_variant must be one of {sorted(SLIDE_HIGH_VARIANTS)}, "
                f"got {slide_high_variant!r}."
            )
        if not 0.0 < residual_scale_initial < residual_scale_maximum:
            raise ValueError(
                "residual_scale_initial must be inside (0, residual_scale_maximum)."
            )

        self.slide_high_variant = str(slide_high_variant)
        self.residual_scale_maximum = float(residual_scale_maximum)

        # Overall encoder block 4 yields temporal length 160.  With two private
        # blocks this is shared block index 2, but the calculation below also
        # supports any valid private_block_count.
        self.high_source_overall_block = 4
        high_source_width = self.config.encoder_widths[
            self.high_source_overall_block
        ]
        self.slide_high_projection = nn.Sequential(
            nn.Conv1d(
                high_source_width,
                self.config.high_channels,
                kernel_size=1,
            ),
            ResidualConvBlock(self.config.high_channels, dilation=1),
        )

        probability = residual_scale_initial / residual_scale_maximum
        initial_logit = torch.log(
            torch.tensor(probability / (1.0 - probability), dtype=torch.float32)
        )
        self.slide_residual_scale_logit = nn.Parameter(initial_logit)

    def residual_scale(self) -> torch.Tensor:
        return self.residual_scale_maximum * torch.sigmoid(
            self.slide_residual_scale_logit
        )

    def encode_action(
        self,
        action: str,
        signal: torch.Tensor,
        time_mask: torch.Tensor,
        channel_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = self.prepare_encoder_input(signal, time_mask, channel_mask)

        high_source = None
        overall_index = -1
        for block in self.private_down_blocks[action]:
            overall_index += 1
            x = block(x)
            if overall_index == self.high_source_overall_block:
                high_source = x

        for block in self.shared_down_blocks:
            overall_index += 1
            x = block(x)
            if overall_index == self.high_source_overall_block:
                high_source = x

        if high_source is None:
            raise RuntimeError("The length-160 high-frequency feature was not captured.")
        if high_source.shape[-1] != self.config.high_length:
            raise RuntimeError(
                "Unexpected high-source length: "
                f"{high_source.shape[-1]} != {self.config.high_length}."
            )

        z_material = self.material_head(x)
        z_low = self.low_projection(x)
        prototype = self.high_prototypes[action].expand(x.shape[0], -1, -1)

        if action != "slide" or self.slide_high_variant == "shared_high":
            z_high = prototype
        else:
            sample_high = self.slide_high_projection(high_source)
            if self.slide_high_variant == "sample_specific_high":
                z_high = sample_high
            elif self.slide_high_variant == "residual_high":
                z_high = prototype + self.residual_scale() * sample_high
            else:  # defensive; constructor already validates this
                raise RuntimeError(self.slide_high_variant)

        return {
            "z_material": z_material,
            "z_low": z_low,
            "z_high": z_high,
        }

    def architecture_summary(self) -> dict[str, Any]:
        result = super().architecture_summary()
        result.update(
            {
                "slide_high_variant": self.slide_high_variant,
                "slide_sample_specific_high": (
                    self.slide_high_variant != "shared_high"
                ),
                "slide_residual_high": (
                    self.slide_high_variant == "residual_high"
                ),
                "press_tap_shared_high_unchanged": True,
                "high_source_overall_block": self.high_source_overall_block,
            }
        )
        return result


def load_warm_started_slide_high_codec(
    baseline_checkpoint: Path,
    device: torch.device,
    slide_high_variant: str,
) -> tuple[SlideHighAblationCodec, dict[str, Any]]:
    """Load the original Shared-High checkpoint without modifying it."""
    checkpoint = safe_load(baseline_checkpoint, device)
    config = TriFHapCodecConfig.from_dict(checkpoint["model_config"])
    private_blocks = int(checkpoint.get("private_blocks", 2))
    model = SlideHighAblationCodec(
        config=config,
        private_blocks=private_blocks,
        slide_high_variant=slide_high_variant,
    ).to(device)
    incompatible = model.load_state_dict(
        checkpoint["model_state_dict"], strict=False
    )
    allowed_missing_prefixes = (
        "slide_high_projection.",
        "slide_residual_scale_logit",
    )
    unexpected = list(incompatible.unexpected_keys)
    forbidden_missing = [
        key
        for key in incompatible.missing_keys
        if not key.startswith(allowed_missing_prefixes)
    ]
    if unexpected or forbidden_missing:
        raise RuntimeError(
            "Baseline checkpoint is incompatible with the Slide ablation model: "
            f"unexpected={unexpected}, forbidden_missing={forbidden_missing}"
        )
    return model, checkpoint


def load_trained_slide_high_codec(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[SlideHighAblationCodec, dict[str, Any]]:
    checkpoint = safe_load(checkpoint_path, device)
    config = TriFHapCodecConfig.from_dict(checkpoint["model_config"])
    model = SlideHighAblationCodec(
        config=config,
        private_blocks=int(checkpoint.get("private_blocks", 2)),
        slide_high_variant=str(checkpoint["slide_high_variant"]),
        residual_scale_initial=float(
            checkpoint.get("residual_scale_initial", 0.10)
        ),
        residual_scale_maximum=float(
            checkpoint.get("residual_scale_maximum", 1.0)
        ),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, checkpoint


def configure_slide_high_trainable_parameters(
    model: SlideHighAblationCodec,
) -> list[str]:
    """Freeze the model and open only the targeted Slide high path."""
    for parameter in model.parameters():
        parameter.requires_grad = False

    modules: list[nn.Module] = [
        model.decoders["slide"].material_high,
        model.decoders["slide"].high_gate,
        model.decoders["slide"].vibration_trunk,
        model.decoders["slide"].vibration_head,
    ]
    if model.slide_high_variant != "shared_high":
        modules.append(model.slide_high_projection)

    for module in modules:
        if module is None:
            raise RuntimeError("Slide high decoder module is unexpectedly missing.")
        for parameter in module.parameters():
            parameter.requires_grad = True

    if model.slide_high_variant in {"shared_high", "residual_high"}:
        model.high_prototypes["slide"].requires_grad = True
    if model.slide_high_variant == "residual_high":
        model.slide_residual_scale_logit.requires_grad = True

    return [name for name, p in model.named_parameters() if p.requires_grad]


def protected_parameter_max_change(
    baseline_state: dict[str, torch.Tensor],
    trained_state: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Audit that protected Press/Tap and low-frequency weights did not move."""
    groups = {
        "press": [],
        "tap": [],
        "shared_encoder": [],
        "slide_low_path": [],
    }
    for name, before in baseline_state.items():
        if name not in trained_state:
            continue
        after = trained_state[name].detach().cpu()
        before_cpu = before.detach().cpu()
        change = float(torch.max(torch.abs(after - before_cpu)))
        if name.startswith("private_down_blocks.press") or name.startswith(
            "decoders.press"
        ) or name == "high_prototypes.press":
            groups["press"].append(change)
        if name.startswith("private_down_blocks.tap") or name.startswith(
            "decoders.tap"
        ) or name == "high_prototypes.tap":
            groups["tap"].append(change)
        if name.startswith("shared_down_blocks") or name.startswith(
            "material_head"
        ) or name.startswith("low_projection"):
            groups["shared_encoder"].append(change)
        if name.startswith("decoders.slide.kinematic") or name.startswith(
            "decoders.slide.material_low"
        ) or name.startswith("decoders.slide.low_gate"):
            groups["slide_low_path"].append(change)
    return {
        group: max(values, default=0.0) for group, values in groups.items()
    }
