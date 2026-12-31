"""Mask-aware adapter from prompt semantics to generator semantics.

The language reasoner predicts eight user-facing material attributes.  The
existing haptic generator was trained with ten action-observable semantic
axes.  This module connects both spaces without changing either pretrained
model.

Only three correspondences are imposed as interpretable anchors:

* hardness and inverse deformation -> firmness
* rebound -> springiness
* friction -> friction

The remaining action-specific response axes are learned from Train materials.
Missing prompt attributes are completed with a learned Train-only prior.  The
weak spectral-regularity proxy is retained, but receives lower reliability so
that a noisy language prediction cannot dominate the generated condition.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn


PROMPT_ATTRIBUTE_NAMES = [
    "hardness",
    "friction",
    "rebound",
    "deformation",
    "roughness",
    "grain",
    "texture_scale_proxy",
    "spectral_regularity_proxy",
]

GENERATOR_SEMANTIC_NAMES = [
    "firmness",
    "springiness",
    "impact_strength",
    "impact_vibration",
    "impact_frequency",
    "impact_sustain",
    "friction",
    "sliding_vibration",
    "sliding_frequency",
    "friction_variability",
]

ACTION_SEMANTIC_INDICES = {
    "press": [0, 1],
    "tap": [2, 3, 4, 5],
    "slide": [6, 7, 8, 9],
}


@dataclass
class PromptSemanticAdapterConfig:
    prompt_semantic_dim: int = 8
    generator_semantic_dim: int = 10
    hidden_dim: int = 96
    dropout: float = 0.10
    residual_scale: float = 0.50
    spectral_regularity_reliability: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PromptSemanticAdapterConfig":
        return cls(**dict(value))


class ResidualAdapterBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.network = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.network(self.norm(value))


class MaskAwarePromptSemanticAdapter(nn.Module):
    """Convert eight probabilistic prompt attributes into the generator's 10D input."""

    def __init__(
        self,
        config: PromptSemanticAdapterConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or PromptSemanticAdapterConfig()
        c = self.config
        if c.prompt_semantic_dim != len(PROMPT_ATTRIBUTE_NAMES):
            raise ValueError("Prompt semantic dimension does not match attribute names.")
        if c.generator_semantic_dim != len(GENERATOR_SEMANTIC_NAMES):
            raise ValueError("Generator semantic dimension does not match semantic names.")

        # tanh(prior_logits) is the Train-only default for attributes that the
        # user did not mention.  It prevents unspecified semantics from being
        # interpreted as an explicit medium-level request.
        self.prior_logits = nn.Parameter(torch.zeros(c.prompt_semantic_dim))

        reliability = torch.ones(c.prompt_semantic_dim, dtype=torch.float32)
        reliability[-1] = float(c.spectral_regularity_reliability)
        self.register_buffer("axis_reliability", reliability)

        input_dim = c.prompt_semantic_dim * 3
        self.feature_encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, c.hidden_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            ResidualAdapterBlock(c.hidden_dim, c.dropout),
        )
        self.residual_head = nn.Linear(c.hidden_dim, c.generator_semantic_dim)

    @staticmethod
    def _validate_inputs(
        level_probabilities: torch.Tensor,
        mask_probabilities: torch.Tensor,
    ) -> None:
        if level_probabilities.ndim != 3 or level_probabilities.shape[-2:] != (8, 3):
            raise ValueError(
                "level_probabilities must have shape [batch, 8, 3], got "
                f"{tuple(level_probabilities.shape)}"
            )
        if mask_probabilities.shape != level_probabilities.shape[:2]:
            raise ValueError(
                "mask_probabilities must have shape [batch, 8], got "
                f"{tuple(mask_probabilities.shape)}"
            )

    @staticmethod
    def ordinal_expectation(level_probabilities: torch.Tensor) -> torch.Tensor:
        """Map low/moderate/high probabilities to the generator range [-1, 1]."""
        support = level_probabilities.new_tensor([-1.0, 0.0, 1.0])
        return (level_probabilities * support).sum(dim=-1)

    @staticmethod
    def ordinal_confidence(level_probabilities: torch.Tensor) -> torch.Tensor:
        """Return normalized inverse entropy in [0, 1]."""
        probability = level_probabilities.clamp_min(1e-8)
        entropy = -(probability * probability.log()).sum(dim=-1)
        maximum = level_probabilities.new_tensor(3.0).log()
        return (1.0 - entropy / maximum).clamp(0.0, 1.0)

    @staticmethod
    def _weighted_anchor(
        first_value: torch.Tensor,
        first_weight: torch.Tensor,
        second_value: torch.Tensor,
        second_weight: torch.Tensor,
        fallback: torch.Tensor,
    ) -> torch.Tensor:
        denominator = first_weight + second_weight
        estimate = (
            first_weight * first_value + second_weight * second_value
        ) / denominator.clamp_min(1e-6)
        return torch.where(denominator > 1e-6, estimate, fallback)

    def forward(
        self,
        level_probabilities: torch.Tensor,
        mask_probabilities: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        self._validate_inputs(level_probabilities, mask_probabilities)

        value = self.ordinal_expectation(level_probabilities)
        confidence = self.ordinal_confidence(level_probabilities)
        reliability = (
            mask_probabilities.clamp(0.0, 1.0)
            * confidence
            * self.axis_reliability[None, :]
        )
        prior = torch.tanh(self.prior_logits)[None, :].expand_as(value)
        completed = reliability * value + (1.0 - reliability) * prior

        # Interpretable base mapping.  Deformation is inverted because larger
        # deformation implies lower firmness.
        base = value.new_zeros(
            value.shape[0], self.config.generator_semantic_dim
        )
        base[:, 0] = self._weighted_anchor(
            value[:, 0],
            reliability[:, 0],
            -value[:, 3],
            reliability[:, 3],
            completed[:, 0],
        )
        base[:, 1] = completed[:, 2]
        base[:, 6] = completed[:, 1]

        feature = torch.cat([completed, reliability, confidence], dim=-1)
        hidden = self.feature_encoder(feature)
        residual = torch.tanh(self.residual_head(hidden))
        output = torch.tanh(base + self.config.residual_scale * residual)

        return {
            "generator_semantic": output,
            "prompt_semantic": value,
            "completed_prompt_semantic": completed,
            "specified_reliability": reliability,
            "ordinal_confidence": confidence,
            "physical_anchor": base,
        }

