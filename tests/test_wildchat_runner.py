from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from run_wildchat import (  # noqa: E402
    RESPONSE_SCHEMA,
    _check_existing_response,
    _load_jobs,
    _request_projection,
    _verify_manifest_meta,
)
from train_synthid_detector import _features, _load_dataset_records  # noqa: E402
from score_synthid_mean import _load_records as _load_score_records  # noqa: E402

import torch
from transformers import SynthIDTextWatermarkLogitsProcessor


def test_frozen_pilot_manifest_is_balanced_and_committed() -> None:
    repository = Path(__file__).parents[1]
    jobs_path = repository / "artifacts/wildchat-classification-v1/pilot-jobs.jsonl"
    meta_path = repository / "artifacts/wildchat-classification-v1/manifest.json"
    if not jobs_path.exists() or not meta_path.exists():
        pytest.skip("frozen local manifest was intentionally not copied to this host")
    jobs = _load_jobs(jobs_path)
    _verify_manifest_meta(jobs_path, meta_path)
    assert len(jobs) == 8_000
    assert sum(job["arm"] == "base_filter" for job in jobs) == 4_000
    assert sum(job["arm"] == "sparse_support" for job in jobs) == 4_000


def test_public_request_projection_does_not_contain_private_processor_payload() -> None:
    args = SimpleNamespace(model="example/model", max_tokens=512)
    job = {
        "prompt": "hello",
        "sampling_seed": 123,
        "arm": "sparse_support",
    }
    projection = _request_projection(
        args,
        job,
        {
            "ngram_len": 5,
            "key_depth": 30,
            "commitment": "abc",
            "implementation": "sparse_support",
        },
    )
    rendered = json.dumps(projection)
    assert '"keys"' not in rendered
    assert "vllm_xargs" not in rendered
    assert projection["messages"] == [{"role": "user", "content": "hello"}]


def test_resume_rejects_malformed_or_mismatched_response(tmp_path: Path) -> None:
    path = tmp_path / "response.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        _check_existing_response(path, "expected")

    path.write_text(
        json.dumps(
            {
                "schema": RESPONSE_SCHEMA,
                "job": {"job_id": "different"},
                "response": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="job mismatch"):
        _check_existing_response(path, "expected")


def test_detector_features_mask_padding_after_each_saved_sequence() -> None:
    processor = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=5,
        keys=[1, 2, 3],
        sampling_table_size=1024,
        sampling_table_seed=0,
        context_history_size=32,
        device="cpu",
    )
    records = [
        {"token_ids": list(range(10)), "token_count": 10},
        {"token_ids": list(range(20)), "token_count": 20},
    ]
    g_values, masks = _features(records, processor, 24, 2, torch.device("cpu"))
    assert g_values.shape == (2, 20, 3)
    assert masks.shape == (2, 20)
    assert not masks[0, 6:].any()
    assert not masks[1, 16:].any()


def test_training_free_scorer_classifies_three_arm_records(tmp_path: Path) -> None:
    response_dir = tmp_path / "responses"
    response_dir.mkdir()
    configs = (
        ("qwen_unwatermarked", None),
        ("qwen_synthid_key_a", "key_a"),
        ("qwen_synthid_key_b", "key_b"),
    )
    for index, (dataset_config, key_id) in enumerate(configs):
        (response_dir / f"{index:05d}.json").write_text(
            json.dumps(
                {
                    "job": {
                        "job_id": f"job-{index}",
                        "dataset_config": dataset_config,
                        "watermark_key_id": key_id,
                    },
                    "response": {"choices": [{"token_ids": [1, 2, 3, 4, 5]}]},
                }
            ),
            encoding="utf-8",
        )
    records = _load_score_records(tmp_path, "qwen_synthid_key_a")
    assert [record["arm"] for record in records] == [
        "base",
        "synthid",
        "other_watermark",
    ]


def test_hf_dataset_loader_enforces_matched_and_unmatched_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load_dataset(dataset_name, config, *, split, revision):
        assert dataset_name == "example/qwen-synthid"
        assert revision == "abc123"
        partition, phase = split.split("_", 1)
        if partition == "matched":
            prompt_id = f"matched-{phase}"
            sampling_seed = {"train": 11, "validation": 12, "test": 13}[phase]
        else:
            prompt_id = f"unmatched-{config}-{phase}"
            sampling_seed = hash(prompt_id) % (2**31)
        return [
            {
                "prompt_id": prompt_id,
                "sampling_seed": sampling_seed,
                "token_ids": [1, 2, 3, 4, 5],
            }
        ]

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)
    records = _load_dataset_records(
        "example/qwen-synthid",
        "abc123",
        "qwen_unwatermarked",
        "qwen_synthid_key_a",
    )
    assert len(records) == 12
    assert sum(row["condition"] == "paired" for row in records) == 6
    assert sum(row["condition"] == "unpaired" for row in records) == 6
    assert sum(row["label"] == 0 for row in records) == 6
    assert sum(row["label"] == 1 for row in records) == 6
