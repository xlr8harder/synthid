from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from export_wildchat_three_arm import (  # noqa: E402
    RESPONSE_JOB_FIELDS,
    export_dataset,
)
from prepare_wildchat_three_arm import (  # noqa: E402
    DATASET_CONFIGS,
    Design,
    write_manifests,
)
from run_aime2026 import _file_sha256  # noqa: E402
from run_wildchat_three_arm import RESPONSE_SCHEMA, RUN_SCHEMA, _load_jobs  # noqa: E402


def _keys() -> dict[str, dict[str, object]]:
    parameters = {
        "ngram_len": 5,
        "sampling_table_size": 65536,
        "sampling_table_seed": 0,
        "context_history_size": 1024,
        "skip_first_ngram_calls": False,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.8,
        "implementation": "sparse_support",
        "key_depth": 3,
    }
    return {
        key_id: {
            "watermark_key_id": key_id,
            "commitment": {
                "algorithm": "sha256",
                "canonicalization": "test",
                "value": value * 64,
            },
            "public_parameters": dict(parameters),
            "source_file": f"{key_id}.json",
            "source_sha256": value * 64,
        }
        for key_id, value in (("key_a", "a"), ("key_b", "b"))
    }


def _fixture(tmp_path: Path, *, omit_last: bool = False) -> tuple[Path, Path, Path]:
    source = tmp_path / "source.jsonl"
    source.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"prompt-{index:03d}",
                    "prompt": f"prompt {index}",
                    "score": 1 + index % 5,
                }
            )
            + "\n"
            for index in range(30)
        ),
        encoding="utf-8",
    )
    manifest_dir = tmp_path / "manifest"
    meta = write_manifests(
        source=source,
        output_dir=manifest_dir,
        source_repo="example/source",
        source_revision="source123",
        selection_seed="export-test",
        design=Design(
            matched_train=1,
            matched_validation=1,
            matched_test=1,
            unmatched_train_per_config=1,
            unmatched_validation_per_config=1,
            unmatched_test_per_config=1,
            pilot_matched_train=1,
            pilot_matched_validation=1,
            pilot_matched_test=1,
            pilot_unmatched_train_per_config=1,
            pilot_unmatched_validation_per_config=1,
            pilot_unmatched_test_per_config=1,
        ),
        watermark_keys=_keys(),
        model="example/model",
        model_revision="model123",
        max_tokens=16,
    )
    jobs_path = manifest_dir / "jobs.jsonl"
    meta_path = manifest_dir / "manifest.json"
    jobs = _load_jobs(jobs_path)
    dataset_configs = {
        "qwen_unwatermarked": {
            **meta["watermark_keys"]["key_a"]["public_parameters"],
            "implementation": "base_filter",
            "watermark_key_id": None,
            "commitment": None,
        },
        "qwen_synthid_key_a": {
            **meta["watermark_keys"]["key_a"]["public_parameters"],
            "watermark_key_id": "key_a",
            "commitment": meta["watermark_keys"]["key_a"]["commitment"]["value"],
        },
        "qwen_synthid_key_b": {
            **meta["watermark_keys"]["key_b"]["public_parameters"],
            "watermark_key_id": "key_b",
            "commitment": meta["watermark_keys"]["key_b"]["commitment"]["value"],
        },
    }
    configuration = {
        "model": "example/model",
        "model_revision": "model123",
        "base_url": "http://127.0.0.1:8000",
        "jobs_manifest_sha256": _file_sha256(jobs_path),
        "jobs_manifest_rows": len(jobs),
        "manifest_meta_sha256": _file_sha256(meta_path),
        "source_dataset": meta["source"],
        "generation_contract": meta["generation_contract"],
        "dataset_configs": dataset_configs,
        "return_token_ids": True,
        "private_key_material_stored_in_run": False,
    }
    run_dir = tmp_path / "run"
    (run_dir / "responses").mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps({"schema": RUN_SCHEMA, "configuration": configuration}),
        encoding="utf-8",
    )
    selected = jobs[:-1] if omit_last else jobs
    for job in selected:
        token_ids = [10, 11, 12]
        response = {
            "id": f"request-{job['queue_index']}",
            "model": "example/model",
            "system_fingerprint": None,
            "prompt_token_ids": [1, 2],
            "usage": {"completion_tokens": len(token_ids)},
            "choices": [
                {
                    "finish_reason": "stop",
                    "stop_reason": None,
                    "message": {"content": f"response {job['queue_index']}"},
                    "token_ids": token_ids,
                }
            ],
        }
        record = {
            "schema": RESPONSE_SCHEMA,
            "job": {key: job[key] for key in RESPONSE_JOB_FIELDS},
            "response": response,
            "requested_at": "2026-01-01T00:00:00Z",
            "completed_at": "2026-01-01T00:00:01Z",
            "elapsed_seconds": 1.0,
        }
        (run_dir / "responses" / f"{job['queue_index']:05d}.json").write_text(
            json.dumps(record), encoding="utf-8"
        )
    return run_dir, jobs_path, meta_path


def test_export_builds_three_configs_and_six_splits(tmp_path: Path) -> None:
    run_dir, jobs_path, meta_path = _fixture(tmp_path)
    output = tmp_path / "dataset"
    result = export_dataset(
        run_dir=run_dir,
        jobs_path=jobs_path,
        meta_path=meta_path,
        output_dir=output,
        allow_partial=False,
        code_repo_url="https://example.test/code",
    )

    assert result["complete"] is True
    assert result["counts"]["exported_rows"] == 18
    assert result["counts"]["missing_rows"] == 0
    for config in DATASET_CONFIGS:
        for split in (
            "matched_train",
            "matched_validation",
            "matched_test",
            "unmatched_train",
            "unmatched_validation",
            "unmatched_test",
        ):
            path = output / config / f"{split}.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            assert len(rows) == 1
            assert rows[0]["dataset_config"] == config
            assert rows[0]["split"] == split
            assert rows[0]["raw_response_sha256"]
            assert rows[0]["sampling_parameters"] == {
                "temperature": 0.7,
                "top_k": 20,
                "top_p": 0.8,
                "min_p": 0.0,
            }
            assert rows[0]["watermark_parameters"]["temperature"] == 0.7
    card = (output / "README.md").read_text(encoding="utf-8")
    assert "example/source" in card
    assert "https://example.test/code" in card
    assert "## Generation profile" in card
    public_manifest = (output / "dataset-export.json").read_text(encoding="utf-8")
    assert "127.0.0.1" not in public_manifest


def test_export_refuses_incomplete_run_without_explicit_partial_flag(
    tmp_path: Path,
) -> None:
    run_dir, jobs_path, meta_path = _fixture(tmp_path, omit_last=True)
    with pytest.raises(ValueError, match="run is incomplete"):
        export_dataset(
            run_dir=run_dir,
            jobs_path=jobs_path,
            meta_path=meta_path,
            output_dir=tmp_path / "dataset",
            allow_partial=False,
            code_repo_url="CODE_REPOSITORY_URL",
        )


def test_export_preserves_effective_sampler_profile(tmp_path: Path) -> None:
    run_dir, jobs_path, meta_path = _fixture(tmp_path)
    run_path = run_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["configuration"]["generation_contract"]["effective_sampling_fields"] = {
        "temperature": 0.7,
        "top_k": 100,
        "top_p": 1.0,
        "min_p": 0.0,
    }
    run_path.write_text(json.dumps(run), encoding="utf-8")
    output = tmp_path / "dataset-paper-profile"

    export_dataset(
        run_dir=run_dir,
        jobs_path=jobs_path,
        meta_path=meta_path,
        output_dir=output,
        allow_partial=False,
        code_repo_url="https://example.test/code",
    )

    row = json.loads(
        (output / "qwen_unwatermarked" / "matched_train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert row["sampling_parameters"] == {
        "temperature": 0.7,
        "top_k": 100,
        "top_p": 1.0,
        "min_p": 0.0,
    }
    assert row["watermark_parameters"]["top_k"] == 20
    card = (output / "README.md").read_text(encoding="utf-8")
    assert "- Top-k: `100`" in card
    assert "- Top-p: `1.0`" in card


def test_export_unions_modulo_shards_and_rejects_wrong_shard(tmp_path: Path) -> None:
    run_zero, jobs_path, meta_path = _fixture(tmp_path)
    jobs = _load_jobs(jobs_path)
    run_one = tmp_path / "run-one"
    (run_one / "responses").mkdir(parents=True)

    manifest_zero = json.loads((run_zero / "run.json").read_text(encoding="utf-8"))
    manifest_one = json.loads(json.dumps(manifest_zero))
    manifest_zero["configuration"]["work_selection"] = {
        "scheme": "queue_unit_modulo_v1",
        "shard_count": 2,
        "shard_index": 0,
    }
    manifest_one["configuration"]["work_selection"] = {
        "scheme": "queue_unit_modulo_v1",
        "shard_count": 2,
        "shard_index": 1,
    }
    (run_zero / "run.json").write_text(json.dumps(manifest_zero), encoding="utf-8")
    (run_one / "run.json").write_text(json.dumps(manifest_one), encoding="utf-8")
    for job in jobs:
        if job["queue_unit"] % 2:
            source = run_zero / "responses" / f"{job['queue_index']:05d}.json"
            source.replace(run_one / "responses" / source.name)

    result = export_dataset(
        run_dir=[run_zero, run_one],
        jobs_path=jobs_path,
        meta_path=meta_path,
        output_dir=tmp_path / "dataset-sharded",
        allow_partial=False,
        code_repo_url="https://example.test/code",
    )
    assert result["complete"] is True
    assert result["counts"]["exported_rows"] == len(jobs)
    assert [row["response_rows"] for row in result["source"]["run_archives"]] == [
        9,
        9,
    ]

    even_job = next(job for job in jobs if job["queue_unit"] % 2 == 0)
    source = run_zero / "responses" / f"{even_job['queue_index']:05d}.json"
    shutil.copyfile(source, run_one / "responses" / source.name)
    with pytest.raises(ValueError, match="outside its run's declared shard"):
        export_dataset(
            run_dir=[run_zero, run_one],
            jobs_path=jobs_path,
            meta_path=meta_path,
            output_dir=tmp_path / "dataset-wrong-shard",
            allow_partial=False,
            code_repo_url="https://example.test/code",
        )
