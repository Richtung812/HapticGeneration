# -*- coding: utf-8 -*-
"""Experiment-3 ablation around the new Shared-High final representation.

Final representation:
    material representation
  + sample-specific low-frequency dynamics
  + action-specific shared high-frequency prototype

Controlled variants:
    final_shared_high
    no_material
    no_low

The old sample-specific high-frequency version is NOT retrained here because
its controlled checkpoint already exists from the previous strict Experiment-3
"full" run and is loaded by the runner as a comparison row.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src_clean.models.codec_base import (
    ACTION_TO_ID,
    ACTION_VALID_LENGTH,
    KINEMATIC_CHANNELS,
    VIBRATION_CHANNELS,
    ConvDownBlock,
    ResidualConvBlock,
    InterpolationTrunk,
    TriFHapCodec,
    TriFHapCodecConfig,
)


VALID_VARIANTS = {
    "final_shared_high",
    "no_material",
    "no_low",
}


class SharedHighActionDecoder(nn.Module):
    def __init__(
        self,
        action: str,
        config: TriFHapCodecConfig,
        variant: str,
    ) -> None:
        super().__init__()

        self.action = action
        self.config = config
        self.variant = variant

        self.valid_length = ACTION_VALID_LENGTH[action]
        self.kinematic_channels = KINEMATIC_CHANNELS[action]
        self.vibration_channels = VIBRATION_CHANNELS[action]

        # Material information reaches the decoder in every variant except
        # the controlled "no_material" ablation.
        if self.variant != "no_material":
            self.material_low = nn.Linear(
                config.material_dim,
                config.low_channels,
            )
            self.material_high = nn.Linear(
                config.material_dim,
                config.high_channels,
            )

            self.low_gate = nn.Sequential(
                nn.Linear(
                    config.material_dim,
                    config.low_channels,
                ),
                nn.Sigmoid(),
            )

            self.high_gate = nn.Sequential(
                nn.Linear(
                    config.material_dim,
                    config.high_channels,
                ),
                nn.Sigmoid(),
            )
        else:
            self.material_low = None
            self.material_high = None
            self.low_gate = None
            self.high_gate = None

        self.kinematic_trunk = InterpolationTrunk(
            input_channels=config.low_channels,
            hidden_channels=config.decoder_hidden,
            source_length=config.low_length,
            target_length=self.valid_length,
        )

        self.kinematic_head = nn.Conv1d(
            config.decoder_hidden,
            len(self.kinematic_channels),
            kernel_size=7,
            padding=3,
            padding_mode="reflect",
        )

        if self.vibration_channels:
            self.vibration_trunk = InterpolationTrunk(
                input_channels=config.high_channels,
                hidden_channels=config.decoder_hidden,
                source_length=config.high_length,
                target_length=self.valid_length,
            )

            self.vibration_head = nn.Conv1d(
                config.decoder_hidden,
                len(self.vibration_channels),
                kernel_size=5,
                padding=2,
                padding_mode="reflect",
            )
        else:
            self.vibration_trunk = None
            self.vibration_head = None

    def forward(
        self,
        factors: dict[str, torch.Tensor],
        global_length: int,
    ) -> torch.Tensor:

        z_material = factors["z_material"]
        z_low = factors["z_low"]
        z_high = factors["z_high"]

        if self.variant == "no_material":
            low_input = z_low
        else:
            low_bias = self.material_low(
                z_material
            )[:, :, None]

            low_gate = self.low_gate(
                z_material
            )[:, :, None]

            low_input = (
                z_low
                * (
                    0.5
                    + low_gate
                )
                + low_bias
            )

        kinematic_features = self.kinematic_trunk(
            low_input
        )

        kinematic_output = self.kinematic_head(
            kinematic_features
        )

        output = low_input.new_zeros(
            low_input.shape[0],
            self.config.input_channels,
            global_length,
        )

        for local_index, channel_index in enumerate(
            self.kinematic_channels
        ):
            output[
                :,
                channel_index,
                : self.valid_length,
            ] = kinematic_output[
                :,
                local_index,
            ]

        if (
            self.vibration_trunk is not None
            and self.vibration_head is not None
        ):
            if self.variant == "no_material":
                high_input = z_high
            else:
                high_bias = self.material_high(
                    z_material
                )[:, :, None]

                high_gate = self.high_gate(
                    z_material
                )[:, :, None]

                high_input = (
                    z_high
                    * (
                        0.5
                        + high_gate
                    )
                    + high_bias
                )

            vibration_features = self.vibration_trunk(
                high_input
            )

            vibration_output = self.vibration_head(
                vibration_features
            )

            for local_index, channel_index in enumerate(
                self.vibration_channels
            ):
                output[
                    :,
                    channel_index,
                    : self.valid_length,
                ] = vibration_output[
                    :,
                    local_index,
                ]

        return output


class SharedHighExperiment3Codec(
    TriFHapCodec
):
    def __init__(
        self,
        config: TriFHapCodecConfig | None = None,
        private_blocks: int = 2,
        variant: str = "final_shared_high",
    ) -> None:

        super().__init__(
            config
        )

        if variant not in VALID_VARIANTS:
            raise ValueError(
                f"variant must be one of "
                f"{sorted(VALID_VARIANTS)}, "
                f"got {variant!r}."
            )

        self.variant = str(
            variant
        )

        self.private_block_count = int(
            private_blocks
        )

        if not (
            1
            <= self.private_block_count
            < len(
                self.config.encoder_widths
            )
        ):
            raise ValueError(
                "private_blocks must be in "
                "[1, len(encoder_widths)-1]."
            )

        del self.encoders
        del self.decoders

        widths = self.config.encoder_widths

        input_channels = (
            self.config.input_channels
            * 2
            + 1
        )

        # Shallow action-specific blocks.
        private_modules = {}

        for action in ACTION_TO_ID:
            blocks = nn.ModuleList()
            previous = input_channels

            for block_index in range(
                self.private_block_count
            ):
                width = widths[
                    block_index
                ]

                blocks.append(
                    ConvDownBlock(
                        previous,
                        width,
                    )
                )

                previous = width

            private_modules[
                action
            ] = blocks

        self.private_down_blocks = nn.ModuleDict(
            private_modules
        )

        # Deep shared blocks.
        shared_blocks = []

        previous = widths[
            self.private_block_count
            - 1
        ]

        for block_index in range(
            self.private_block_count,
            len(
                widths
            ),
        ):
            width = widths[
                block_index
            ]

            shared_blocks.append(
                ConvDownBlock(
                    previous,
                    width,
                )
            )

            previous = width

        self.shared_down_blocks = nn.ModuleList(
            shared_blocks
        )

        # New final design:
        # z_high is ALWAYS action-specific shared prototype.
        self.high_projection = None

        self.high_prototypes = nn.ParameterDict({
            action: nn.Parameter(
                torch.zeros(
                    1,
                    self.config.high_channels,
                    self.config.high_length,
                )
            )
            for action in ACTION_TO_ID
        })

        # Low remains sample-specific except in the no_low ablation.
        if self.variant != "no_low":
            self.low_projection = nn.Sequential(
                nn.Conv1d(
                    widths[6],
                    self.config.low_channels,
                    kernel_size=1,
                ),
                ResidualConvBlock(
                    self.config.low_channels,
                    dilation=2,
                ),
            )

            self.low_prototypes = None
        else:
            self.low_projection = None

            self.low_prototypes = nn.ParameterDict({
                action: nn.Parameter(
                    torch.zeros(
                        1,
                        self.config.low_channels,
                        self.config.low_length,
                    )
                )
                for action in ACTION_TO_ID
            })

        # Always retained for semantic auxiliary learning.
        # In no_material it is auxiliary-only and not decoded.
        self.material_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(
                1
            ),
            nn.Flatten(),
            nn.Linear(
                widths[6],
                self.config.material_dim,
            ),
            nn.LayerNorm(
                self.config.material_dim
            ),
        )

        self.decoders = nn.ModuleDict({
            action: SharedHighActionDecoder(
                action,
                self.config,
                self.variant,
            )
            for action in ACTION_TO_ID
        })

    def encode_action(
        self,
        action: str,
        signal: torch.Tensor,
        time_mask: torch.Tensor,
        channel_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:

        x = self.prepare_encoder_input(
            signal,
            time_mask,
            channel_mask,
        )

        for block in (
            self.private_down_blocks[
                action
            ]
        ):
            x = block(
                x
            )

        for block in self.shared_down_blocks:
            x = block(
                x
            )

        z_material = self.material_head(
            x
        )

        if self.variant == "no_low":
            z_low = self.low_prototypes[
                action
            ].expand(
                x.shape[0],
                -1,
                -1,
            )
        else:
            z_low = self.low_projection(
                x
            )

        z_high = self.high_prototypes[
            action
        ].expand(
            x.shape[0],
            -1,
            -1,
        )

        return {
            "z_material": z_material,
            "z_low": z_low,
            "z_high": z_high,
        }

    def architecture_summary(
        self,
    ) -> dict[
        str,
        int
        | str
        | bool
    ]:
        return {
            "variant": self.variant,
            "private_blocks_per_action": (
                self.private_block_count
            ),
            "shared_blocks": len(
                self.shared_down_blocks
            ),
            "decoder_uses_material_representation": (
                self.variant
                != "no_material"
            ),
            "sample_specific_low_frequency_dynamics": (
                self.variant
                != "no_low"
            ),
            "sample_specific_high_frequency_dynamics": False,
            "action_specific_shared_high_frequency_prototype": True,
            "semantic_material_feature_retained": True,
        }


def count_trainable_parameters(
    model: nn.Module,
) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
