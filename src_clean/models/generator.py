# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import torch
import torch.nn as nn


@dataclass
class SHGConfig:
    semantic_dim: int = 10
    action_vocab_size: int = 3
    action_dim: int = 32
    control_dim: int = 16
    control_hidden: int = 64
    context_dim: int = 256

    z_material_dim: int = 128
    z_low_channels: int = 128
    z_low_length: int = 40
    z_high_channels: int = 64
    z_high_length: int = 160

    low_rank: int = 96
    high_rank: int = 192
    dropout: float = 0.10
    control_injection: str = "early_fusion"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SHGConfig":
        return cls(**dict(value))


class ResidualMLP(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.norm = nn.LayerNorm(
            dim
        )

        self.net = nn.Sequential(
            nn.Linear(
                dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim,
                dim,
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return (
            x
            + self.net(
                self.norm(
                    x
                )
            )
        )


class FactorizedLatentHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        rank: int,
        output_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.coefficient_head = nn.Sequential(
            nn.LayerNorm(
                input_dim
            ),
            nn.Linear(
                input_dim,
                input_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                input_dim,
                rank,
            ),
        )

        self.basis = nn.Parameter(
            torch.randn(
                rank,
                output_dim,
            )
            * 0.02
        )

        self.bias = nn.Parameter(
            torch.zeros(
                output_dim
            )
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        coefficients = (
            self.coefficient_head(
                x
            )
        )

        output = (
            coefficients
            @ self.basis
            + self.bias
        )

        return (
            output,
            coefficients,
        )


class SemanticHapticGeneratorV1(
    nn.Module
):
    """
    Structured Semantics + Action + Control
        ->
    z_material -> z_low -> z_high

    This is intentionally parallel to the LAHG V1 latent generator,
    so the semantic-vs-text comparison changes the conditioning source
    rather than silently changing the overall latent-generation design.
    """

    def __init__(
        self,
        config: SHGConfig | None = None,
    ) -> None:
        super().__init__()

        self.config = (
            config
            or SHGConfig()
        )

        c = self.config

        if c.control_injection not in {"early_fusion", "slide_late_residual"}:
            raise ValueError(
                "control_injection must be 'early_fusion' or "
                f"'slide_late_residual', got {c.control_injection!r}"
            )

        self.semantic_encoder = nn.Sequential(
            nn.LayerNorm(
                c.semantic_dim
            ),
            nn.Linear(
                c.semantic_dim,
                c.context_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                c.dropout
            ),
            ResidualMLP(
                dim=c.context_dim,
                hidden_dim=(
                    c.context_dim
                    * 2
                ),
                dropout=c.dropout,
            ),
        )

        self.action_embedding = nn.Embedding(
            c.action_vocab_size,
            c.action_dim,
        )

        self.control_encoder = nn.Sequential(
            nn.Linear(
                c.control_dim
                * 2,
                c.control_hidden,
            ),
            nn.GELU(),
            nn.Linear(
                c.control_hidden,
                c.control_hidden,
            ),
            nn.GELU(),
        )

        fusion_input_dim = (
            c.context_dim
            + c.action_dim
            + c.control_hidden
        )

        self.fusion = nn.Sequential(
            nn.Linear(
                fusion_input_dim,
                c.context_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                c.dropout
            ),
            ResidualMLP(
                dim=c.context_dim,
                hidden_dim=(
                    c.context_dim
                    * 2
                ),
                dropout=c.dropout,
            ),
            nn.LayerNorm(
                c.context_dim
            ),
        )

        self.action_adapters = (
            nn.ModuleList(
                [
                    ResidualMLP(
                        dim=c.context_dim,
                        hidden_dim=(
                            c.context_dim
                            * 2
                        ),
                        dropout=c.dropout,
                    )
                    for _ in range(
                        c.action_vocab_size
                    )
                ]
            )
        )

        # In the late-control ablation, material semantics and action first form
        # a condition-independent base representation.  Force/speed controls are
        # then injected only for Slide as a residual.  The legacy early-fusion
        # graph is left byte-for-byte compatible with existing checkpoints.
        if c.control_injection == "slide_late_residual":
            self.late_control_context = nn.Sequential(
                nn.Linear(c.context_dim + c.control_hidden, c.context_dim),
                nn.GELU(),
                nn.Dropout(c.dropout),
                ResidualMLP(
                    dim=c.context_dim,
                    hidden_dim=c.context_dim * 2,
                    dropout=c.dropout,
                ),
                nn.LayerNorm(c.context_dim),
            )
            self.z_material_control_residual_head = nn.Sequential(
                nn.LayerNorm(c.context_dim + c.control_hidden),
                nn.Linear(c.context_dim + c.control_hidden, c.context_dim),
                nn.GELU(),
                nn.Dropout(c.dropout),
                nn.Linear(c.context_dim, c.z_material_dim),
            )
            # Conservative initialization: the model starts close to the
            # action/semantic base and learns how much F/S correction is needed.
            self.late_residual_logit = nn.Parameter(torch.tensor(-2.0))

        self.z_material_head = nn.Sequential(
            nn.LayerNorm(
                c.context_dim
            ),
            nn.Linear(
                c.context_dim,
                c.context_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                c.dropout
            ),
            nn.Linear(
                c.context_dim,
                c.z_material_dim,
            ),
        )

        self.z_low_head = (
            FactorizedLatentHead(
                input_dim=(
                    c.context_dim
                    + c.z_material_dim
                ),
                rank=c.low_rank,
                output_dim=(
                    c.z_low_channels
                    * c.z_low_length
                ),
                dropout=c.dropout,
            )
        )

        self.z_high_head = (
            FactorizedLatentHead(
                input_dim=(
                    c.context_dim
                    + c.z_material_dim
                    + c.low_rank
                ),
                rank=c.high_rank,
                output_dim=(
                    c.z_high_channels
                    * c.z_high_length
                ),
                dropout=c.dropout,
            )
        )

    def apply_action_adapter(
        self,
        context: torch.Tensor,
        action_id: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros_like(
            context
        )

        for action_value in range(
            self.config.action_vocab_size
        ):
            selected = (
                action_id
                == action_value
            )

            if not bool(
                selected.any()
            ):
                continue

            output[
                selected
            ] = (
                self.action_adapters[
                    action_value
                ](
                    context[
                        selected
                    ]
                )
            )

        return output

    def forward(
        self,
        semantic_vector: torch.Tensor,
        action_id: torch.Tensor,
        control: torch.Tensor,
        control_mask: torch.Tensor,
    ) -> dict[
        str,
        torch.Tensor,
    ]:
        c = self.config

        semantic_feature = (
            self.semantic_encoder(
                semantic_vector
            )
        )

        action_feature = (
            self.action_embedding(
                action_id
            )
        )

        control_feature = (
            self.control_encoder(
                torch.cat(
                    [
                        control,
                        control_mask,
                    ],
                    dim=-1,
                )
            )
        )

        fusion_control = (
            torch.zeros_like(control_feature)
            if c.control_injection == "slide_late_residual"
            else control_feature
        )

        base_context = self.fusion(
            torch.cat(
                [
                    semantic_feature,
                    action_feature,
                    fusion_control,
                ],
                dim=-1,
            )
        )

        base_context = (
            self.apply_action_adapter(
                base_context,
                action_id,
            )
        )

        z_material_base = (
            self.z_material_head(
                base_context
            )
        )

        if c.control_injection == "slide_late_residual":
            slide_gate = (action_id == 2).to(base_context.dtype).unsqueeze(-1)
            late_input = torch.cat([base_context, control_feature], dim=-1)
            context_residual = self.late_control_context(late_input)
            material_residual = self.z_material_control_residual_head(late_input)
            residual_scale = torch.sigmoid(self.late_residual_logit)
            context = base_context + slide_gate * residual_scale * context_residual
            z_material_control_residual = (
                slide_gate * residual_scale * material_residual
            )
            z_material = z_material_base + z_material_control_residual
        else:
            context = base_context
            z_material_control_residual = torch.zeros_like(z_material_base)
            z_material = z_material_base

        low_flat, low_coeff = (
            self.z_low_head(
                torch.cat(
                    [
                        context,
                        z_material,
                    ],
                    dim=-1,
                )
            )
        )

        z_low = low_flat.view(
            -1,
            c.z_low_channels,
            c.z_low_length,
        )

        high_flat, high_coeff = (
            self.z_high_head(
                torch.cat(
                    [
                        context,
                        z_material,
                        low_coeff,
                    ],
                    dim=-1,
                )
            )
        )

        z_high = high_flat.view(
            -1,
            c.z_high_channels,
            c.z_high_length,
        )

        return {
            "z_material": (
                z_material
            ),
            "z_material_base": (
                z_material_base
            ),
            "z_material_control_residual": (
                z_material_control_residual
            ),
            "z_low": (
                z_low
            ),
            "z_high": (
                z_high
            ),
            "low_coeff": (
                low_coeff
            ),
            "high_coeff": (
                high_coeff
            ),
            "context": (
                context
            ),
        }
