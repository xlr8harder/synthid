from __future__ import annotations

import pytest
import torch

from vllm_synthid.detector_scores import (
    default_weighted_mean_weights,
    mean_score,
    weighted_mean_score,
)


def test_mean_score_matches_reference_formula() -> None:
    g_values = torch.tensor(
        [
            [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]],
            [[1.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
        ]
    )
    mask = torch.tensor([[True, False, True], [False, True, True]])

    expected = (g_values * mask[..., None]).sum(dim=(1, 2)) / (
        g_values.shape[-1] * mask.sum(dim=1)
    )
    torch.testing.assert_close(mean_score(g_values, mask), expected)


def test_weighted_mean_matches_google_reference_default() -> None:
    g_values = torch.tensor([[[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]]])
    mask = torch.tensor([[True, False, True]])
    weights = torch.linspace(10, 1, steps=3)
    weights *= 3 / weights.sum()
    expected = (g_values * weights * mask[..., None]).sum(dim=(1, 2)) / (
        3 * mask.sum(dim=1)
    )

    torch.testing.assert_close(weighted_mean_score(g_values, mask), expected)
    torch.testing.assert_close(
        default_weighted_mean_weights(3, device="cpu", dtype=torch.float32),
        weights,
    )


def test_weighted_mean_normalizes_custom_weights_without_mutating_them() -> None:
    g_values = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    mask = torch.tensor([[True, True]])
    weights = torch.tensor([3.0, 1.0])
    original = weights.clone()

    result = weighted_mean_score(g_values, mask, weights)

    assert result.item() == pytest.approx(0.5)
    torch.testing.assert_close(weights, original)


@pytest.mark.parametrize(
    ("g_values", "mask", "message"),
    [
        (torch.ones(2, 3), torch.ones(2, 3, dtype=torch.bool), "g_values"),
        (torch.ones(2, 3, 4), torch.ones(2, 2, dtype=torch.bool), "mask"),
        (torch.ones(1, 3, 4), torch.zeros(1, 3, dtype=torch.bool), "unmasked"),
    ],
)
def test_score_input_validation(
    g_values: torch.Tensor, mask: torch.Tensor, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        weighted_mean_score(g_values, mask)
