"""Distributional conformance against the installed Transformers release."""

from __future__ import annotations

import torch
from transformers import (
    SynthIDTextWatermarkLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from vllm_synthid.config import SynthIDConfig
from vllm_synthid.core import (
    SynthIDState,
    _candidate_g_values,
    make_sampling_table,
    process_dense,
    process_sparse,
    process_sparse_fast,
    process_sparse_support,
)


def _hf_step(processor, input_ids, scores, config):
    scores = TemperatureLogitsWarper(config.temperature)(input_ids, scores)
    scores = TopKLogitsWarper(config.top_k)(input_ids, scores)
    scores = TopPLogitsWarper(config.top_p)(input_ids, scores)
    return processor(input_ids, scores)


def test_sampling_table_hashes_and_g_values_match_hugging_face_exactly():
    config = SynthIDConfig(
        ngram_len=5,
        keys=(654, 400, 836, 123, 340),
        sampling_table_size=2**16,
        sampling_table_seed=0,
        top_k=20,
    )
    processor = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=config.ngram_len,
        keys=list(config.keys),
        sampling_table_size=config.sampling_table_size,
        sampling_table_seed=config.sampling_table_seed,
        context_history_size=config.context_history_size,
        device=torch.device("cpu"),
        skip_first_ngram_calls=config.skip_first_ngram_calls,
    )
    table = make_sampling_table(config, torch.device("cpu"))
    assert torch.equal(table, processor.sampling_table)

    contexts = torch.tensor(
        [[0, 0, 11, 12], [101, 102, 103, 104]], dtype=torch.long
    )
    candidate_ids = torch.tensor(
        [[0, 1, 7, 151935], [3, 5, 11, 13]], dtype=torch.long
    )
    hf_keys, _ = processor._compute_keys(contexts, candidate_ids)
    expected = processor.sample_g_values(hf_keys)
    actual = _candidate_g_values(
        contexts,
        candidate_ids,
        torch.tensor(config.keys, dtype=torch.long),
        table,
    )
    assert torch.equal(expected, actual)


def test_multistep_distribution_matches_hugging_face():
    config = SynthIDConfig(
        ngram_len=5,
        keys=(654, 400, 836, 123, 340, 443, 597, 160, 57),
        sampling_table_size=2**16,
        sampling_table_seed=0,
        context_history_size=16,
        temperature=0.6,
        top_k=20,
        top_p=0.95,
    )
    processor = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=config.ngram_len,
        keys=list(config.keys),
        sampling_table_size=config.sampling_table_size,
        sampling_table_seed=config.sampling_table_seed,
        context_history_size=config.context_history_size,
        device=torch.device("cpu"),
        skip_first_ngram_calls=config.skip_first_ngram_calls,
    )
    output_ids: list[int] = []
    state = SynthIDState(config, output_ids)
    keys = torch.tensor(config.keys, dtype=torch.long)
    table = make_sampling_table(config, torch.device("cpu"))
    prompt = torch.tensor([[101, 102, 103]])
    generated = [7, 11, 7, 11, 7, 13]

    for step, next_id in enumerate(generated):
        scores = torch.randn(
            (1, 101), generator=torch.Generator().manual_seed(900 + step)
        )
        input_ids = torch.cat([prompt, torch.tensor([output_ids])], dim=1)
        expected = _hf_step(processor, input_ids, scores.clone(), config)
        contexts = torch.tensor([state.context], dtype=torch.long)
        bypass = torch.tensor([state.bypass_watermark])
        dense = process_dense(scores.clone(), contexts, bypass, config, keys, table)
        sparse = process_sparse(scores.clone(), contexts, bypass, config, keys, table)
        sparse_fast = process_sparse_fast(
            scores.clone(), contexts, bypass, config, keys, table
        )
        sparse_support = process_sparse_support(
            scores.clone(), contexts, bypass, config, keys, table
        )

        assert torch.equal(expected, dense)
        assert torch.allclose(
            expected.softmax(dim=-1),
            sparse.softmax(dim=-1),
            atol=2e-7,
            rtol=2e-6,
        )
        assert torch.allclose(
            expected.softmax(dim=-1),
            sparse_support.softmax(dim=-1),
            atol=2e-7,
            rtol=2e-6,
        )
        assert torch.allclose(
            expected.softmax(dim=-1),
            sparse_fast.softmax(dim=-1),
            atol=2e-7,
            rtol=2e-6,
        )
        output_ids.append(next_id)
        state.sync()


def test_paper_sampling_profile_matches_hugging_face():
    config = SynthIDConfig(
        ngram_len=5,
        keys=tuple(range(100, 130)),
        temperature=0.7,
        top_k=100,
        top_p=1.0,
        implementation="sparse_support",
    )
    processor = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=config.ngram_len,
        keys=list(config.keys),
        sampling_table_size=config.sampling_table_size,
        sampling_table_seed=config.sampling_table_seed,
        context_history_size=config.context_history_size,
        device=torch.device("cpu"),
        skip_first_ngram_calls=config.skip_first_ngram_calls,
    )
    scores = torch.randn((3, 512), generator=torch.Generator().manual_seed(2507))
    contexts = torch.zeros((3, 4), dtype=torch.long)
    input_ids = torch.tensor(
        [[1, 2, 3, 4], [11, 12, 13, 14], [101, 102, 103, 104]],
        dtype=torch.long,
    )
    expected = _hf_step(processor, input_ids, scores.clone(), config)
    actual = process_sparse_support(
        scores.clone(),
        contexts,
        torch.zeros(3, dtype=torch.bool),
        config,
        torch.tensor(config.keys, dtype=torch.long),
        make_sampling_table(config, torch.device("cpu")),
    )

    assert torch.equal(torch.isfinite(expected), torch.isfinite(actual))
    assert torch.allclose(
        expected.softmax(dim=-1),
        actual.softmax(dim=-1),
        atol=2e-7,
        rtol=2e-6,
    )


def test_skip_first_calls_and_repeated_context_match_hugging_face():
    config = SynthIDConfig(
        ngram_len=3,
        keys=(10, 20, 30),
        context_history_size=4,
        skip_first_ngram_calls=True,
        temperature=0.7,
        top_k=4,
        top_p=0.9,
    )
    processor = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=config.ngram_len,
        keys=list(config.keys),
        sampling_table_size=config.sampling_table_size,
        sampling_table_seed=config.sampling_table_seed,
        context_history_size=config.context_history_size,
        device=torch.device("cpu"),
        skip_first_ngram_calls=True,
    )
    output_ids: list[int] = []
    state = SynthIDState(config, output_ids)
    keys = torch.tensor(config.keys, dtype=torch.long)
    table = make_sampling_table(config, torch.device("cpu"))
    prompt = torch.tensor([[3, 4]])

    for step, next_id in enumerate([8, 8, 8, 8, 8, 8]):
        scores = torch.randn(
            (1, 17), generator=torch.Generator().manual_seed(50 + step)
        )
        input_ids = torch.cat([prompt, torch.tensor([output_ids])], dim=1)
        expected = _hf_step(processor, input_ids, scores.clone(), config)
        actual = process_dense(
            scores,
            torch.tensor([state.context]),
            torch.tensor([state.bypass_watermark]),
            config,
            keys,
            table,
        )
        assert torch.equal(expected, actual)
        output_ids.append(next_id)
        state.sync()
