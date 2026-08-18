"""Contract test that becomes active in the rented vLLM environment."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

vllm = pytest.importorskip("vllm")

from vllm import SamplingParams
from vllm.v1.sample.logits_processor import (
    BatchUpdate,
    MoveDirectionality,
)

from vllm_synthid.processor import VLLMSynthIDLogitsProcessor


def _params():
    return SamplingParams(
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        extra_args={
            "synthid": {
                "ngram_len": 3,
                "keys": [10, 20, 30],
                "temperature": 0.6,
                "top_k": 4,
                "top_p": 0.95,
            }
        },
    )


def test_live_output_ids_and_persistent_batch_moves():
    processor = VLLMSynthIDLogitsProcessor(
        SimpleNamespace(), torch.device("cpu"), False
    )
    first: list[int] = []
    second: list[int] = [5]
    update = BatchUpdate(
        batch_size=2,
        removed=[],
        added=[(0, _params(), [1, 2], first), (1, _params(), [3, 4], second)],
        moved=[],
    )
    processor.update_state(update)
    assert processor.states[0].context == (0, 0)
    assert processor.states[1].context == (0, 5)

    logits = torch.randn(2, 17)
    processed = processor.apply(logits.clone())
    assert processed.shape == logits.shape
    assert not torch.equal(processed, logits)

    first.append(-1)
    processor.update_state(None)
    assert processor.states[0].context == (0, 0)

    first[-1] = 9
    first.append(-1)
    processor.update_state(None)
    assert processor.states[0].context == (0, 9)

    move = BatchUpdate(
        batch_size=1,
        removed=[1],
        added=[],
        moved=[(0, 1, MoveDirectionality.UNIDIRECTIONAL)],
    )
    processor.update_state(move)
    assert set(processor.states) == {1}
    assert processor.states[1].output_ids is first


def test_non_neutral_vllm_sampling_is_rejected():
    params = _params()
    params.temperature = 0.6
    with pytest.raises(ValueError, match="temperature=1.0"):
        VLLMSynthIDLogitsProcessor.validate_params(params)


def test_async_scheduling_is_rejected():
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True)
    )
    with pytest.raises(ValueError, match="--no-async-scheduling"):
        VLLMSynthIDLogitsProcessor(config, torch.device("cpu"), False)
