"""Validation-only upper-bound analysis for residual-diffusion candidates.

Oracle selection is allowed to inspect the ground-truth signal and therefore
must never be used for Test evaluation or deployment. Its only purpose is to
measure whether a generated candidate set contains useful selection headroom.
"""
from __future__ import annotations

import torch

from src_clean.models.codec_base import action_reconstruction_loss


@torch.no_grad()
def score_signal_candidates(
    signal_candidates: torch.Tensor,
    target_signal: torch.Tensor,
    action: str,
) -> dict[str, torch.Tensor]:
    """Score K candidate signals for every sample with the paper loss.

    Args:
        signal_candidates: Tensor with shape ``[K, B, C, T]``.
        target_signal: Tensor with shape ``[B, C, T]``.
        action: One of ``press``, ``tap`` or ``slide``.

    Returns:
        Per-component matrices with shape ``[K, B]``. The ``total`` matrix is
        the exact action-specific reconstruction objective already used by the
        current codec/generator evaluation.
    """
    if signal_candidates.ndim != 4:
        raise ValueError(
            "signal_candidates must have shape [K, B, C, T]."
        )

    if target_signal.ndim != 3:
        raise ValueError(
            "target_signal must have shape [B, C, T]."
        )

    candidate_count, batch_size, channels, length = (
        signal_candidates.shape
    )

    if candidate_count < 1:
        raise ValueError("At least one candidate is required.")

    if target_signal.shape != (batch_size, channels, length):
        raise ValueError(
            "Candidate and target signal shapes are incompatible."
        )

    flat_candidates = signal_candidates.reshape(
        candidate_count * batch_size,
        channels,
        length,
    )

    repeated_target = (
        target_signal.unsqueeze(0)
        .expand(candidate_count, -1, -1, -1)
        .reshape(candidate_count * batch_size, channels, length)
    )

    losses = action_reconstruction_loss(
        action,
        flat_candidates,
        repeated_target,
    )

    matrices = {}

    for name, value in losses.items():
        if not name.endswith("_per_sample"):
            continue

        component = name[: -len("_per_sample")]
        matrices[component] = value.reshape(
            candidate_count,
            batch_size,
        )

    return matrices


@torch.no_grad()
def select_oracle_signal(
    signal_candidates: torch.Tensor,
    target_signal: torch.Tensor,
    action: str,
) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
    """Select the minimum-total-loss candidate for each validation sample."""
    score_matrices = score_signal_candidates(
        signal_candidates=signal_candidates,
        target_signal=target_signal,
        action=action,
    )

    total = score_matrices["total"]
    selected_index = torch.argmin(total, dim=0)
    batch_index = torch.arange(
        total.shape[1],
        device=total.device,
    )

    selected_signal = signal_candidates[
        selected_index,
        batch_index,
    ]

    selected_scores = {
        component: matrix[selected_index, batch_index]
        for component, matrix in score_matrices.items()
    }

    return {
        "signal": selected_signal,
        "index": selected_index,
        "scores": selected_scores,
        "candidate_scores": score_matrices,
    }
