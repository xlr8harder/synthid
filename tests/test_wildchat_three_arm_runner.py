from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from prepare_wildchat_three_arm import (  # noqa: E402
    Design,
    load_key_commitment,
    write_manifests,
)
from run_wildchat_three_arm import (  # noqa: E402
    _job_selected,
    _load_configs,
    _load_jobs,
    _request_projection,
    _unit_selected,
    _verify_manifest_meta,
)


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _write_key(directory: Path, key_id: str, keys: list[int]) -> tuple[Path, Path]:
    config = {
        "ngram_len": 5,
        "keys": keys,
        "sampling_table_size": 65536,
        "sampling_table_seed": 0,
        "context_history_size": 1024,
        "skip_first_ngram_calls": False,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.8,
        "implementation": "sparse_support",
    }
    value = hashlib.sha256(_canonical(config)).hexdigest()
    commitment = {
        "algorithm": "sha256",
        "canonicalization": "JSON sort_keys compact UTF-8 of config",
        "value": value,
    }
    private = directory / f"{key_id}-private.json"
    public = directory / f"{key_id}-commitment.json"
    private.write_text(
        json.dumps(
            {
                "schema": "synthid-watermark-config/v1",
                "config": config,
                "commitment": commitment,
            }
        ),
        encoding="utf-8",
    )
    public.write_text(
        json.dumps(
            {
                "schema": "synthid-watermark-commitment/v1",
                "commitment": commitment,
                "public_parameters": {
                    key: value for key, value in config.items() if key != "keys"
                }
                | {"key_depth": len(keys)},
            }
        ),
        encoding="utf-8",
    )
    return private, public


def _fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, Path]]:
    source = tmp_path / "source.jsonl"
    source.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"prompt-{index:03d}",
                    "prompt": f"prompt text {index}",
                    "score": 1 + index % 5,
                }
            )
            + "\n"
            for index in range(100)
        ),
        encoding="utf-8",
    )
    key_a_private, key_a_public = _write_key(tmp_path, "key-a", [1, 2, 3])
    key_b_private, key_b_public = _write_key(tmp_path, "key-b", [4, 5, 6])
    output = tmp_path / "manifest"
    write_manifests(
        source=source,
        output_dir=output,
        source_repo="example/source",
        source_revision="abc123",
        selection_seed="runner-test",
        design=Design(
            matched_train=3,
            matched_validation=1,
            matched_test=1,
            unmatched_train_per_config=3,
            unmatched_validation_per_config=1,
            unmatched_test_per_config=1,
            pilot_matched_train=3,
            pilot_matched_validation=1,
            pilot_matched_test=1,
            pilot_unmatched_train_per_config=3,
            pilot_unmatched_validation_per_config=1,
            pilot_unmatched_test_per_config=1,
        ),
        watermark_keys={
            "key_a": load_key_commitment(key_a_public, "key_a"),
            "key_b": load_key_commitment(key_b_public, "key_b"),
        },
        model="example/model",
        model_revision="model123",
        max_tokens=4096,
    )
    return output / "jobs.jsonl", output / "manifest.json", {
        "key_a_private": key_a_private,
        "key_a_public": key_a_public,
        "key_b_private": key_b_private,
        "key_b_public": key_b_public,
    }


def test_runner_loads_committed_three_arm_contract_without_exposing_keys(
    tmp_path: Path,
) -> None:
    jobs_path, meta_path, keys = _fixture(tmp_path)
    jobs = _load_jobs(jobs_path)
    meta = _verify_manifest_meta(jobs_path, meta_path)
    configs, public = _load_configs(
        SimpleNamespace(
            key_a_watermark_config=keys["key_a_private"],
            key_a_commitment=keys["key_a_public"],
            key_b_watermark_config=keys["key_b_private"],
            key_b_commitment=keys["key_b_public"],
        ),
        meta,
    )

    assert len(jobs) == 30
    assert configs["qwen_unwatermarked"].implementation == "base_filter"
    assert configs["qwen_synthid_key_a"].keys == (1, 2, 3)
    assert configs["qwen_synthid_key_b"].keys == (4, 5, 6)
    projection = _request_projection(
        meta["generation_contract"], jobs[0], public[jobs[0]["dataset_config"]]
    )
    assert '"keys"' not in json.dumps(projection)
    assert projection["model_revision"] == "model123"
    assert projection["sampling"]["transport"]["min_p"] == 0.0


def test_runner_rejects_manifest_job_contract_tampering(tmp_path: Path) -> None:
    jobs_path, _meta_path, _keys = _fixture(tmp_path)
    rows = [json.loads(line) for line in jobs_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["synthid_mode"] = "dense"
    tampered = tmp_path / "tampered.jsonl"
    tampered.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="mode mismatch"):
        _load_jobs(tampered)


def test_modulo_shards_keep_complete_queue_units() -> None:
    selected = [
        unit
        for unit in range(10)
        if _unit_selected(unit, shard_count=3, shard_index=1, max_units=None)
    ]
    assert selected == [1, 4, 7]
    assert not _unit_selected(10, shard_count=3, shard_index=1, max_units=10)


def test_job_filters_preserve_source_queue_identity() -> None:
    base = {
        "queue_unit": 4,
        "condition": "matched",
        "dataset_config": "qwen_unwatermarked",
    }
    key_a = base | {"dataset_config": "qwen_synthid_key_a"}
    key_b = base | {"dataset_config": "qwen_synthid_key_b"}
    kwargs = {
        "shard_count": 3,
        "shard_index": 1,
        "max_units": None,
        "conditions": frozenset({"matched"}),
        "dataset_configs": frozenset(
            {"qwen_unwatermarked", "qwen_synthid_key_a"}
        ),
    }

    assert _job_selected(base, **kwargs)
    assert _job_selected(key_a, **kwargs)
    assert not _job_selected(key_b, **kwargs)
    assert not _job_selected(base | {"condition": "unmatched"}, **kwargs)
    assert not _job_selected(base | {"queue_unit": 5}, **kwargs)
