"""Training-free scores proposed for SynthID Text detection.

These functions reproduce the formulas in Google DeepMind's reference
``detector_mean.py`` implementation.  They operate on precomputed g-values and
the repeated-context mask; threshold calibration is deliberately left to the
evaluation harness.
"""

from __future__ import annotations

import torch


def _validate_inputs(
    g_values: torch.Tensor, mask: torch.Tensor
) -> tuple[int, torch.Tensor]:
    if g_values.ndim != 3:
        raise ValueError("g_values must have shape [batch, sequence, depth]")
    if mask.ndim != 2 or mask.shape != g_values.shape[:2]:
        raise ValueError("mask must have shape [batch, sequence]")
    if not g_values.is_floating_point():
        raise ValueError("g_values must use a floating-point dtype")
    counts = mask.to(dtype=g_values.dtype).sum(dim=1)
    if torch.any(counts == 0):
        raise ValueError("every row must contain at least one unmasked g-value")
    return g_values.shape[-1], counts


def mean_score(g_values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return the unweighted mean across unmasked positions and all layers."""
    depth, counts = _validate_inputs(g_values, mask)
    expanded_mask = mask.to(dtype=g_values.dtype).unsqueeze(-1)
    return (g_values * expanded_mask).sum(dim=(1, 2)) / (depth * counts)


def default_weighted_mean_weights(
    depth: int, *, device: torch.device | str, dtype: torch.dtype
) -> torch.Tensor:
    """Return the reference linearly decreasing 10-to-1 layer weights."""
    if depth < 1:
        raise ValueError("depth must be positive")
    weights = torch.linspace(10, 1, steps=depth, device=device, dtype=dtype)
    return weights * (depth / weights.sum())


def weighted_mean_score(
    g_values: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return Google's reference weighted-mean score.

    When ``weights`` is omitted, tournament layers receive linearly decreasing
    weights from 10 to 1.  The weights are normalized to sum to the watermark
    depth before scoring, exactly as in the public SynthID Text reference.
    """
    depth, counts = _validate_inputs(g_values, mask)
    if weights is None:
        normalized = default_weighted_mean_weights(
            depth, device=g_values.device, dtype=g_values.dtype
        )
    else:
        if weights.ndim != 1 or len(weights) != depth:
            raise ValueError("weights must have shape [depth]")
        if torch.any(weights < 0) or not torch.isfinite(weights).all():
            raise ValueError("weights must be finite and non-negative")
        weight_sum = weights.sum()
        if weight_sum == 0:
            raise ValueError("weights must have a positive sum")
        normalized = weights.to(device=g_values.device, dtype=g_values.dtype)
        normalized = normalized * (depth / normalized.sum())
    expanded_mask = mask.to(dtype=g_values.dtype).unsqueeze(-1)
    return (g_values * normalized.view(1, 1, -1) * expanded_mask).sum(dim=(1, 2)) / (
        depth * counts
    )
