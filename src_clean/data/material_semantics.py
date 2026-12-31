# -*- coding: utf-8 -*-

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsSemanticMaterialHead(nn.Module):
    """
    Maps z_material to a shared interpretable physics-semantic space.

    The semantic space is shared by Press, Tap and Slide and contains
    material-level weak semantic axes such as firmness, springiness,
    impact vibration and friction.
    """

    def __init__(
        self,
        material_dim: int = 128,
        semantic_dim: int = 10,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()

        self.material_dim = int(
            material_dim
        )
        self.semantic_dim = int(
            semantic_dim
        )

        self.network = nn.Sequential(
            nn.LayerNorm(
                self.material_dim
            ),
            nn.Linear(
                self.material_dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Linear(
                hidden_dim,
                self.semantic_dim,
            ),
            nn.Tanh(),
        )

    def forward(
        self,
        z_material: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(
            z_material
        )


def pairwise_relational_loss(
    latent: torch.Tensor,
    semantic_target: torch.Tensor,
) -> torch.Tensor:
    """
    Align pairwise material geometry with pairwise semantic geometry.

    This replaces Material-ID memorization with a continuous relation:
    semantically dissimilar materials should be farther apart.
    """
    if latent.shape[0] < 2:
        return latent.new_zeros(())

    latent_normalized = F.normalize(
        latent.float(),
        dim=-1,
    )

    latent_distance = (
        1.0
        - latent_normalized
        @ latent_normalized.T
    )

    semantic_distance = torch.cdist(
        semantic_target.float(),
        semantic_target.float(),
        p=2,
    )

    mask = torch.triu(
        torch.ones_like(
            latent_distance,
            dtype=torch.bool,
        ),
        diagonal=1,
    )

    latent_values = latent_distance[
        mask
    ]
    semantic_values = semantic_distance[
        mask
    ]

    latent_scale = latent_values.mean().detach().clamp_min(
        1e-6
    )
    semantic_scale = semantic_values.mean().detach().clamp_min(
        1e-6
    )

    return F.smooth_l1_loss(
        latent_values
        / latent_scale,
        semantic_values
        / semantic_scale,
    )


def latent_variance_loss(
    latent: torch.Tensor,
    target_std: float = 0.35,
) -> torch.Tensor:
    if latent.shape[0] < 2:
        return latent.new_zeros(())

    std = torch.sqrt(
        latent.float().var(
            dim=0,
            unbiased=False,
        )
        + 1e-4
    )

    return torch.mean(
        F.relu(
            float(target_std)
            - std
        )
    )


def cross_action_cosine_alignment(
    factors: dict[
        str,
        torch.Tensor,
    ],
) -> torch.Tensor:
    press = factors[
        "press"
    ].float()
    tap = factors[
        "tap"
    ].float()
    slide = factors[
        "slide"
    ].float()

    return (
        torch.mean(
            1.0
            - F.cosine_similarity(
                press,
                tap,
                dim=-1,
            )
        )
        + torch.mean(
            1.0
            - F.cosine_similarity(
                press,
                slide,
                dim=-1,
            )
        )
        + torch.mean(
            1.0
            - F.cosine_similarity(
                tap,
                slide,
                dim=-1,
            )
        )
    ) / 3.0


def physics_semantic_alignment_loss(
    semantic_head: PhysicsSemanticMaterialHead,
    material_factors: dict[
        str,
        torch.Tensor,
    ],
    semantic_target: torch.Tensor,
    regression_weight: float = 1.0,
    prediction_consistency_weight: float = 0.20,
    relational_weight: float = 0.15,
    latent_alignment_weight: float = 0.05,
    variance_weight: float = 0.05,
) -> dict[
    str,
    torch.Tensor,
]:
    predictions = {
        action: semantic_head(
            material_factors[
                action
            ]
        )
        for action in [
            "press",
            "tap",
            "slide",
        ]
    }

    regression = torch.stack(
        [
            F.smooth_l1_loss(
                predictions[
                    action
                ],
                semantic_target,
            )
            for action in [
                "press",
                "tap",
                "slide",
            ]
        ]
    ).mean()

    consistency = (
        F.smooth_l1_loss(
            predictions[
                "press"
            ],
            predictions[
                "tap"
            ],
        )
        + F.smooth_l1_loss(
            predictions[
                "press"
            ],
            predictions[
                "slide"
            ],
        )
        + F.smooth_l1_loss(
            predictions[
                "tap"
            ],
            predictions[
                "slide"
            ],
        )
    ) / 3.0

    latent_mean = (
        material_factors[
            "press"
        ].float()
        + material_factors[
            "tap"
        ].float()
        + material_factors[
            "slide"
        ].float()
    ) / 3.0

    relational = pairwise_relational_loss(
        latent_mean,
        semantic_target,
    )

    latent_alignment = cross_action_cosine_alignment(
        material_factors
    )

    variance = latent_variance_loss(
        latent_mean
    )

    total = (
        float(
            regression_weight
        )
        * regression
        + float(
            prediction_consistency_weight
        )
        * consistency
        + float(
            relational_weight
        )
        * relational
        + float(
            latent_alignment_weight
        )
        * latent_alignment
        + float(
            variance_weight
        )
        * variance
    )

    return {
        "total": total,
        "regression": regression,
        "prediction_consistency": consistency,
        "relational": relational,
        "latent_alignment": latent_alignment,
        "variance": variance,
        "predictions": predictions,
    }
