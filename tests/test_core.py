from __future__ import annotations

import pytest
import torch

from vllm_synthid.config import SynthIDConfig
from vllm_synthid.core import (
    SynthIDState,
    accumulate_hash_python,
    make_sampling_table,
    load_sampling_table,
    process_base_filter,
    process_dense,
    process_sparse,
    process_sparse_fast,
    process_sparse_support,
    sampling_table_bytes,
    sampling_table_sha256,
)

try:
    from vllm import SamplingParams

    from vllm_synthid.processor import _config_from_params
except ImportError:
    SamplingParams = None
    _config_from_params = None

CONFIG = SynthIDConfig(
    ngram_len=5,
    keys=(654, 400, 836, 123, 340, 443, 597, 160, 57),
    context_history_size=8,
    temperature=0.6,
    top_k=20,
    top_p=0.95,
)


def _materials(config: SynthIDConfig):
    keys = torch.tensor(config.keys, dtype=torch.long)
    table = make_sampling_table(config, torch.device("cpu"))
    return keys, table


def test_config_rejects_unknown_fields_and_duplicate_keys():
    with pytest.raises(ValueError, match="unknown synthid fields"):
        SynthIDConfig.from_mapping({"ngram_len": 5, "keys": [1], "typo": 2})
    with pytest.raises(ValueError, match="must be unique"):
        SynthIDConfig(ngram_len=5, keys=(1, 1))


@pytest.mark.skipif(SamplingParams is None, reason="vLLM is not installed")
def test_processor_accepts_json_string_transport():
    assert SamplingParams is not None
    assert _config_from_params is not None
    params = SamplingParams(
        extra_args={"synthid": '{"ngram_len":2,"keys":[3,5],"top_k":20}'}
    )
    config = _config_from_params(params)
    assert config is not None
    assert config.keys == (3, 5)


def test_state_uses_generated_tokens_not_prompt_tokens():
    output_ids: list[int] = []
    state = SynthIDState(CONFIG, output_ids)
    assert state.context == (0, 0, 0, 0)
    assert state.num_calls == 1

    output_ids.extend([11, 12])
    state.sync()
    assert state.context == (0, 0, 11, 12)
    assert state.num_calls == 3


def test_state_ignores_trailing_vllm_sampling_placeholders():
    output_ids: list[int] = []
    state = SynthIDState(CONFIG, output_ids)

    output_ids.append(-1)
    state.sync()
    assert state.context == (0, 0, 0, 0)
    assert state.num_calls == 1

    output_ids[-1] = 11
    output_ids.append(-1)
    state.sync()
    assert state.context == (0, 0, 0, 11)
    assert state.num_calls == 2

    output_ids[-1] = 12
    output_ids.extend([-1, -1])
    state.sync()
    assert state.context == (0, 0, 11, 12)
    assert state.num_calls == 3


def test_state_repeated_context_bypasses_watermark():
    config = SynthIDConfig(
        ngram_len=2,
        keys=(1, 2),
        context_history_size=4,
        top_k=2,
    )
    output_ids: list[int] = []
    state = SynthIDState(config, output_ids)
    output_ids.append(9)
    state.sync()
    assert not state.repeated
    output_ids.append(9)
    state.sync()
    assert state.repeated
    assert state.bypass_watermark


def test_python_hash_matches_torch_int64_overflow():
    values = [0, 151935, 11, 2**31]
    expected = torch.tensor(1, dtype=torch.long)
    for value in values:
        expected = (expected + value) * 6364136223846793005 + 1
    assert accumulate_hash_python(1, values) == expected.item()


def test_sampling_table_round_trip_and_hash(tmp_path):
    table = make_sampling_table(CONFIG, torch.device("cpu"))
    path = tmp_path / "sampling-table.int64le"
    path.write_bytes(sampling_table_bytes(table))
    expected_hash = sampling_table_sha256(table)
    loaded = load_sampling_table(
        str(path),
        size=CONFIG.sampling_table_size,
        device=torch.device("cpu"),
        expected_sha256=expected_hash,
    )
    assert torch.equal(table, loaded)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_sampling_table(
            str(path),
            size=CONFIG.sampling_table_size,
            device=torch.device("cpu"),
            expected_sha256="0" * 64,
        )


def test_sparse_distribution_matches_dense_without_ties():
    generator = torch.Generator().manual_seed(47)
    scores = torch.randn((4, 137), generator=generator, dtype=torch.float32)
    contexts = torch.randint(0, 137, (4, CONFIG.ngram_len - 1), generator=generator)
    bypass = torch.tensor([False, False, True, False])
    keys, table = _materials(CONFIG)

    dense = process_dense(scores.clone(), contexts, bypass, CONFIG, keys, table)
    sparse = process_sparse(scores.clone(), contexts, bypass, CONFIG, keys, table)
    sparse_fast = process_sparse_fast(
        scores.clone(), contexts, bypass, CONFIG, keys, table
    )
    sparse_support = process_sparse_support(
        scores.clone(), contexts, bypass, CONFIG, keys, table
    )

    assert torch.equal(torch.isfinite(dense), torch.isfinite(sparse))
    assert torch.allclose(
        dense.softmax(dim=-1),
        sparse.softmax(dim=-1),
        atol=2e-7,
        rtol=2e-6,
    )
    assert torch.allclose(
        dense.softmax(dim=-1),
        sparse_support.softmax(dim=-1),
        atol=2e-7,
        rtol=2e-6,
    )
    assert torch.allclose(
        dense.softmax(dim=-1),
        sparse_fast.softmax(dim=-1),
        atol=2e-7,
        rtol=2e-6,
    )


def test_base_filter_matches_dense_when_watermark_is_bypassed():
    generator = torch.Generator().manual_seed(99)
    scores = torch.randn((3, 137), generator=generator, dtype=torch.float32)
    contexts = torch.randint(0, 137, (3, CONFIG.ngram_len - 1), generator=generator)
    bypass = torch.ones(3, dtype=torch.bool)
    keys, table = _materials(CONFIG)
    expected = process_dense(scores.clone(), contexts, bypass, CONFIG, keys, table)
    actual = process_base_filter(scores.clone(), CONFIG)
    assert torch.equal(expected, actual)


def test_sparse_falls_back_on_top_k_boundary_tie():
    config = SynthIDConfig(ngram_len=2, keys=(3, 5), top_k=2, top_p=1.0)
    scores = torch.tensor([[3.0, 2.0, 2.0, 1.0]])
    contexts = torch.tensor([[7]])
    bypass = torch.tensor([False])
    keys, table = _materials(config)
    dense = process_dense(scores.clone(), contexts, bypass, config, keys, table)
    sparse = process_sparse(scores.clone(), contexts, bypass, config, keys, table)
    sparse_support = process_sparse_support(
        scores.clone(), contexts, bypass, config, keys, table
    )
    assert torch.equal(dense, sparse)
    assert torch.equal(dense, sparse_support)


def test_sparse_fast_has_an_explicit_tie_behavior_difference():
    config = SynthIDConfig(
        ngram_len=2,
        keys=(3, 5),
        top_k=2,
        top_p=1.0,
        implementation="sparse_fast",
    )
    scores = torch.tensor([[3.0, 2.0, 2.0, 1.0]])
    contexts = torch.tensor([[7]])
    bypass = torch.tensor([False])
    keys, table = _materials(config)
    dense = process_dense(scores.clone(), contexts, bypass, config, keys, table)
    sparse_fast = process_sparse_fast(
        scores.clone(), contexts, bypass, config, keys, table
    )
    assert not torch.equal(dense.softmax(dim=-1), sparse_fast.softmax(dim=-1))
