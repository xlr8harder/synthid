#!/usr/bin/env python3
"""Run the resumable three-arm WildChat work queue against local vLLM."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from prepare_wildchat_three_arm import (
    DATASET_CONFIGS,
    JOB_SCHEMA,
    KEY_IDS,
    META_SCHEMA,
    SPLITS,
    SYNTHID_MODES,
)
from run_aime2026 import (
    PermanentRequestError,
    _atomic_copy_exclusive,
    _atomic_write_exclusive,
    _file_sha256,
    _jsonable,
    _snapshot_code,
    _validate_response,
)
from vllm_synthid.config import SynthIDConfig


RESPONSE_SCHEMA = "synthid-wildchat-response/v2"
RUN_SCHEMA = "synthid-wildchat-run/v2"
EXPECTED_JOB_FIELDS = {
    "schema",
    "job_id",
    "prompt_id",
    "prompt",
    "openness_score",
    "prompt_chars",
    "stratum",
    "condition",
    "split",
    "dataset_split",
    "dataset_config",
    "watermark_key_id",
    "synthid_mode",
    "sampling_seed",
    "queue_index",
    "queue_unit",
    "queue_unit_kind",
}


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _load_jobs(path: Path) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    seen_job_ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                job = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(job, dict) or job.get("schema") != JOB_SCHEMA:
                raise ValueError(f"unknown job schema at {path}:{line_number}")
            if set(job) != EXPECTED_JOB_FIELDS:
                raise ValueError(
                    f"unexpected fields at {path}:{line_number}: "
                    f"{sorted(set(job) ^ EXPECTED_JOB_FIELDS)}"
                )
            if job["queue_index"] != len(jobs):
                raise ValueError(f"queue_index must be contiguous at {path}:{line_number}")
            if job["job_id"] in seen_job_ids:
                raise ValueError(f"duplicate job_id at {path}:{line_number}")
            config = job["dataset_config"]
            if config not in DATASET_CONFIGS:
                raise ValueError(f"unknown dataset_config at {path}:{line_number}")
            if job["watermark_key_id"] != KEY_IDS[config]:
                raise ValueError(f"watermark key mismatch at {path}:{line_number}")
            if job["synthid_mode"] != SYNTHID_MODES[config]:
                raise ValueError(f"SynthID mode mismatch at {path}:{line_number}")
            if job["condition"] not in {"matched", "unmatched"}:
                raise ValueError(f"unknown condition at {path}:{line_number}")
            if job["split"] not in SPLITS:
                raise ValueError(f"unknown split at {path}:{line_number}")
            if job["dataset_split"] != f"{job['condition']}_{job['split']}":
                raise ValueError(f"dataset split mismatch at {path}:{line_number}")
            if not isinstance(job["prompt"], str) or not job["prompt"]:
                raise ValueError(f"empty prompt at {path}:{line_number}")
            if not isinstance(job["sampling_seed"], int) or isinstance(
                job["sampling_seed"], bool
            ):
                raise ValueError(f"invalid sampling seed at {path}:{line_number}")
            seen_job_ids.add(job["job_id"])
            jobs.append(job)
    if not jobs:
        raise ValueError(f"no jobs in {path}")
    if len(jobs) % 3:
        raise ValueError("three-arm job count must be divisible by three")

    prompt_jobs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index in range(0, len(jobs), 3):
        unit = jobs[index : index + 3]
        unit_id = unit[0]["queue_unit"]
        if unit_id != index // 3 or {job["queue_unit"] for job in unit} != {unit_id}:
            raise ValueError(f"queue unit split or non-contiguous at indices {index}:{index + 3}")
        if {job["dataset_config"] for job in unit} != set(DATASET_CONFIGS):
            raise ValueError(f"queue unit {unit_id} is not three-arm balanced")
        kinds = {job["queue_unit_kind"] for job in unit}
        if len(kinds) != 1:
            raise ValueError(f"queue unit {unit_id} has inconsistent kinds")
        kind = kinds.pop()
        conditions = {job["condition"] for job in unit}
        splits = {job["split"] for job in unit}
        if len(conditions) != 1 or len(splits) != 1:
            raise ValueError(f"queue unit {unit_id} mixes conditions or splits")
        if kind == "matched_triplet":
            if conditions != {"matched"}:
                raise ValueError(f"matched queue unit {unit_id} has wrong condition")
            if len({job["prompt_id"] for job in unit}) != 1 or len(
                {job["sampling_seed"] for job in unit}
            ) != 1:
                raise ValueError(f"matched queue unit {unit_id} is not paired")
        elif kind == "unmatched_balanced_triplet":
            if conditions != {"unmatched"}:
                raise ValueError(f"unmatched queue unit {unit_id} has wrong condition")
            if len({job["prompt_id"] for job in unit}) != 3 or len(
                {job["sampling_seed"] for job in unit}
            ) != 3:
                raise ValueError(f"unmatched queue unit {unit_id} reuses prompt or seed")
        else:
            raise ValueError(f"unknown queue unit kind in unit {unit_id}: {kind!r}")
        for job in unit:
            prompt_jobs[job["prompt_id"]].append(job)

    for prompt_id, rows in prompt_jobs.items():
        conditions = {row["condition"] for row in rows}
        if len(conditions) != 1:
            raise ValueError(f"prompt {prompt_id} appears in matched and unmatched jobs")
        if conditions == {"matched"}:
            if len(rows) != 3 or {row["dataset_config"] for row in rows} != set(
                DATASET_CONFIGS
            ):
                raise ValueError(f"matched prompt {prompt_id} is not a complete triplet")
        elif len(rows) != 1:
            raise ValueError(f"unmatched prompt {prompt_id} appears more than once")
    return jobs


def _verify_manifest_meta(jobs_path: Path, meta_path: Path) -> dict[str, Any]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema") != META_SCHEMA:
        raise ValueError("unknown manifest metadata schema")
    expected = meta.get("artifacts", {}).get(jobs_path.name, {}).get("sha256")
    actual = _file_sha256(jobs_path)
    if expected != actual:
        raise ValueError(f"jobs manifest hash differs from metadata: {actual} != {expected}")
    if meta.get("dataset_configs") != list(DATASET_CONFIGS):
        raise ValueError("manifest dataset configs differ from runner contract")
    return meta


def _load_public_commitment(path: Path, key_id: str) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != "synthid-watermark-commitment/v1":
        raise ValueError(f"unknown public commitment schema for {key_id}")
    return document


def _load_private_config(
    path: Path,
    public_path: Path,
    key_id: str,
    expected: dict[str, Any],
) -> tuple[SynthIDConfig, dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != "synthid-watermark-config/v1":
        raise ValueError(f"unknown private watermark config schema for {key_id}")
    raw_config = document.get("config")
    commitment = document.get("commitment")
    if not isinstance(raw_config, dict) or not isinstance(commitment, dict):
        raise ValueError(f"malformed private watermark config for {key_id}")
    calculated = hashlib.sha256(_canonical_json(raw_config)).hexdigest()
    if commitment.get("algorithm") != "sha256" or commitment.get("value") != calculated:
        raise ValueError(f"private watermark config commitment mismatch for {key_id}")
    public_document = _load_public_commitment(public_path, key_id)
    if public_document.get("commitment") != commitment:
        raise ValueError(f"public/private watermark commitment mismatch for {key_id}")
    if _file_sha256(public_path) != expected.get("source_sha256"):
        raise ValueError(f"public commitment file hash differs from manifest for {key_id}")
    if expected.get("commitment") != commitment:
        raise ValueError(f"watermark commitment differs from manifest for {key_id}")
    if public_document.get("public_parameters") != expected.get("public_parameters"):
        raise ValueError(f"public watermark parameters differ from manifest for {key_id}")
    config = SynthIDConfig.from_mapping(raw_config)
    if config.implementation != "sparse_support":
        raise ValueError(f"{key_id} does not use sparse_support")
    public_from_private = {
        key: value for key, value in _jsonable(asdict(config)).items() if key != "keys"
    } | {"key_depth": len(config.keys)}
    if public_from_private != expected.get("public_parameters"):
        raise ValueError(f"private config parameters differ from manifest for {key_id}")
    return config, {
        **public_from_private,
        "watermark_key_id": key_id,
        "commitment": calculated,
    }


def _load_configs(
    args: argparse.Namespace, manifest_meta: dict[str, Any]
) -> tuple[dict[str, SynthIDConfig], dict[str, dict[str, Any]]]:
    expected = manifest_meta.get("watermark_keys")
    if not isinstance(expected, dict) or set(expected) != {"key_a", "key_b"}:
        raise ValueError("manifest lacks the two committed watermark keys")
    key_a, public_a = _load_private_config(
        args.key_a_watermark_config,
        args.key_a_commitment,
        "key_a",
        expected["key_a"],
    )
    key_b, public_b = _load_private_config(
        args.key_b_watermark_config,
        args.key_b_commitment,
        "key_b",
        expected["key_b"],
    )
    if replace(key_a, keys=key_b.keys) != key_b:
        raise ValueError("key A and key B differ in parameters other than keys")
    base = replace(key_a, implementation="base_filter")
    public_base = {
        key: value for key, value in _jsonable(asdict(base)).items() if key != "keys"
    } | {
        "key_depth": len(base.keys),
        "watermark_key_id": None,
        "commitment": None,
    }
    return (
        {
            "qwen_unwatermarked": base,
            "qwen_synthid_key_a": key_a,
            "qwen_synthid_key_b": key_b,
        },
        {
            "qwen_unwatermarked": public_base,
            "qwen_synthid_key_a": public_a,
            "qwen_synthid_key_b": public_b,
        },
    )


def _response_path(run_dir: Path, job: dict[str, Any]) -> Path:
    return run_dir / "responses" / f"{job['queue_index']:05d}.json"


def _unit_selected(
    queue_unit: int,
    *,
    shard_count: int,
    shard_index: int,
    max_units: int | None,
) -> bool:
    return (max_units is None or queue_unit < max_units) and (
        queue_unit % shard_count == shard_index
    )


def _job_selected(
    job: dict[str, Any],
    *,
    shard_count: int,
    shard_index: int,
    max_units: int | None,
    conditions: frozenset[str],
    dataset_configs: frozenset[str],
) -> bool:
    """Select jobs without weakening validation of their balanced source queue."""

    return (
        job["condition"] in conditions
        and job["dataset_config"] in dataset_configs
        and _unit_selected(
            job["queue_unit"],
            shard_count=shard_count,
            shard_index=shard_index,
            max_units=max_units,
        )
    )


def _check_existing_response(path: Path, expected_job_id: str) -> None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"malformed existing response {path}: {error}") from error
    if record.get("schema") != RESPONSE_SCHEMA:
        raise ValueError(f"unknown existing response schema in {path}")
    if record.get("job", {}).get("job_id") != expected_job_id:
        raise ValueError(f"existing response job mismatch in {path}")
    _validate_response(record.get("response"))


def _request_projection(
    generation: dict[str, Any],
    job: dict[str, Any],
    public_config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": generation["model"],
        "model_revision": generation["model_revision"],
        "messages": [{"role": "user", "content": job["prompt"]}],
        "max_tokens": generation["max_tokens"],
        "seed": job["sampling_seed"],
        "return_token_ids": True,
        "sampling": {
            "dataset_config": job["dataset_config"],
            "watermark_key_id": job["watermark_key_id"],
            "public_synthid_config": public_config,
            "transport": {
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
                "min_p": 0.0,
                "plugin_owns_sampling_filters": True,
            },
        },
    }


async def main_async(args: argparse.Namespace) -> None:
    jobs = _load_jobs(args.jobs)
    manifest_meta = _verify_manifest_meta(args.jobs, args.manifest_meta)
    generation = manifest_meta.get("generation_contract")
    if not isinstance(generation, dict):
        raise ValueError("manifest is missing generation_contract")
    configs, public_configs = _load_configs(args, manifest_meta)
    selected_conditions = frozenset(args.condition or ("matched", "unmatched"))
    selected_dataset_configs = frozenset(args.dataset_config or DATASET_CONFIGS)
    configuration = {
        "model": generation["model"],
        "model_revision": generation["model_revision"],
        "base_url": args.base_url.rstrip("/"),
        "jobs_manifest_sha256": _file_sha256(args.jobs),
        "jobs_manifest_rows": len(jobs),
        "manifest_meta_sha256": _file_sha256(args.manifest_meta),
        "source_dataset": manifest_meta["source"],
        "generation_contract": generation,
        "dataset_configs": public_configs,
        "return_token_ids": True,
        "private_key_material_stored_in_run": False,
    }
    if selected_conditions != frozenset(("matched", "unmatched")) or (
        selected_dataset_configs != frozenset(DATASET_CONFIGS)
    ):
        configuration["job_filters"] = {
            "conditions": sorted(selected_conditions),
            "dataset_configs": sorted(selected_dataset_configs),
        }
    if args.shard_count > 1:
        configuration["work_selection"] = {
            "scheme": "queue_unit_modulo_v1",
            "shard_count": args.shard_count,
            "shard_index": args.shard_index,
        }
    run_manifest_path = args.run_dir / "run.json"
    if run_manifest_path.exists():
        existing = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if existing.get("configuration") != configuration:
            raise ValueError("existing run.json configuration differs from invocation")
    else:
        _atomic_copy_exclusive(args.jobs, args.run_dir / "provenance" / args.jobs.name)
        _atomic_copy_exclusive(
            args.manifest_meta,
            args.run_dir / "provenance" / args.manifest_meta.name,
        )
        for key_id, path in (
            ("key-a", args.key_a_commitment),
            ("key-b", args.key_b_commitment),
        ):
            _atomic_copy_exclusive(
                path, args.run_dir / "provenance" / f"{key_id}-commitment.json"
            )
        _atomic_write_exclusive(
            run_manifest_path,
            {
                "schema": RUN_SCHEMA,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "configuration": configuration,
                "code_snapshot_sha256": _snapshot_code(args.run_dir),
            },
        )

    selected: list[dict[str, Any]] = []
    existing_count = 0
    for job in jobs:
        path = _response_path(args.run_dir, job)
        if path.exists():
            if not _job_selected(
                job,
                shard_count=args.shard_count,
                shard_index=args.shard_index,
                max_units=None,
                conditions=selected_conditions,
                dataset_configs=selected_dataset_configs,
            ):
                raise ValueError(
                    f"existing response is outside this run's selection: {path}"
                )
            _check_existing_response(path, job["job_id"])
            existing_count += 1
        elif _job_selected(
            job,
            shard_count=args.shard_count,
            shard_index=args.shard_index,
            max_units=args.max_units,
            conditions=selected_conditions,
            dataset_configs=selected_dataset_configs,
        ):
            selected.append(job)
    if not selected:
        print(f"all selected jobs already complete ({existing_count}/{len(jobs)})")
        return

    invocation_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        + f"-{uuid.uuid4().hex[:8]}"
    )
    _atomic_write_exclusive(
        args.run_dir / "invocations" / f"{invocation_id}.json",
        {
            "schema": "synthid-wildchat-invocation/v2",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "selected_jobs": len(selected),
            "already_complete": existing_count,
            "execution": {
                "max_in_flight": args.max_in_flight,
                "max_attempts": args.max_attempts,
                "max_units": args.max_units,
                "shard_count": args.shard_count,
                "shard_index": args.shard_index,
                "conditions": sorted(selected_conditions),
                "dataset_configs": sorted(selected_dataset_configs),
                "read_timeout": args.read_timeout,
                "stop_after_seconds": args.stop_after_seconds,
            },
        },
    )

    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    for job in selected:
        queue.put_nowait(job)
    workers = min(args.max_in_flight, len(selected))
    for _ in range(workers):
        queue.put_nowait(None)
    limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
    timeout = httpx.Timeout(
        connect=30.0, read=args.read_timeout, write=60.0, pool=60.0
    )
    progress_lock = asyncio.Lock()
    completed = 0
    completion_tokens = 0
    completed_by_config: Counter[str] = Counter()
    started_at = time.monotonic()

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:

        async def worker() -> None:
            nonlocal completed, completion_tokens
            while (job := await queue.get()) is not None:
                if (
                    args.stop_after_seconds is not None
                    and time.monotonic() - started_at >= args.stop_after_seconds
                ):
                    queue.task_done()
                    continue
                config = configs[job["dataset_config"]]
                public_config = public_configs[job["dataset_config"]]
                projection = _request_projection(generation, job, public_config)
                request = {
                    "model": generation["model"],
                    "messages": projection["messages"],
                    "max_tokens": generation["max_tokens"],
                    "seed": job["sampling_seed"],
                    "return_token_ids": True,
                    "temperature": 1.0,
                    "top_k": 0,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "vllm_xargs": {
                        "synthid": json.dumps(
                            _jsonable(asdict(config)),
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    },
                }
                attempts_dir = args.run_dir / "attempts" / f"{job['queue_index']:05d}"
                first_attempt = len(list(attempts_dir.glob("*.json"))) + 1
                for offset in range(args.max_attempts):
                    attempt = first_attempt + offset
                    request_started = time.monotonic()
                    requested_at = datetime.now(timezone.utc).isoformat()
                    response: httpx.Response | None = None
                    try:
                        response = await client.post(
                            f"{args.base_url.rstrip('/')}/v1/chat/completions",
                            json=request,
                            headers={"Authorization": f"Bearer {args.api_key}"},
                        )
                        if response.status_code >= 400:
                            raise httpx.HTTPStatusError(
                                f"HTTP {response.status_code}",
                                request=response.request,
                                response=response,
                            )
                        raw = response.json()
                        _validate_response(raw)
                        record = {
                            "schema": RESPONSE_SCHEMA,
                            "job": {
                                key: job[key]
                                for key in (
                                    "job_id",
                                    "prompt_id",
                                    "condition",
                                    "split",
                                    "dataset_split",
                                    "dataset_config",
                                    "watermark_key_id",
                                    "synthid_mode",
                                    "sampling_seed",
                                    "queue_index",
                                    "queue_unit",
                                    "queue_unit_kind",
                                    "openness_score",
                                    "stratum",
                                )
                            },
                            "request_projection": projection,
                            "response": raw,
                            "response_headers": dict(response.headers),
                            "elapsed_seconds": time.monotonic() - request_started,
                            "requested_at": requested_at,
                            "completed_at": datetime.now(timezone.utc).isoformat(),
                        }
                        _atomic_write_exclusive(_response_path(args.run_dir, job), record)
                        async with progress_lock:
                            completed += 1
                            tokens = raw["usage"]["completion_tokens"]
                            completion_tokens += tokens
                            completed_by_config[job["dataset_config"]] += 1
                            if completed == 1 or completed % args.progress_every == 0:
                                elapsed = time.monotonic() - started_at
                                event = {
                                    "schema": "synthid-wildchat-progress/v2",
                                    "at": datetime.now(timezone.utc).isoformat(),
                                    "new_completed": completed,
                                    "selected_jobs": len(selected),
                                    "already_complete": existing_count,
                                    "completed_by_config": dict(
                                        sorted(completed_by_config.items())
                                    ),
                                    "completion_tokens": completion_tokens,
                                    "responses_per_second": completed / elapsed,
                                    "completion_tokens_per_second": (
                                        completion_tokens / elapsed
                                    ),
                                }
                                _atomic_write_exclusive(
                                    args.run_dir
                                    / "progress"
                                    / f"{invocation_id}-{completed:05d}.json",
                                    event,
                                )
                                print(
                                    f"completed {completed}/{len(selected)}; "
                                    f"{completion_tokens / elapsed:.1f} generated tok/s",
                                    flush=True,
                                )
                        break
                    except Exception as exc:
                        status = (
                            exc.response.status_code
                            if isinstance(exc, httpx.HTTPStatusError)
                            else None
                        )
                        body_sha256 = (
                            None
                            if response is None
                            else hashlib.sha256(response.content).hexdigest()
                        )
                        _atomic_write_exclusive(
                            attempts_dir / f"{attempt:04d}.json",
                            {
                                "schema": "synthid-wildchat-attempt/v2",
                                "job_id": job["job_id"],
                                "attempt": attempt,
                                "status_code": status,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                                "request_projection": projection,
                                "response_body_sha256": body_sha256,
                                "elapsed_seconds": time.monotonic() - request_started,
                                "requested_at": requested_at,
                                "at": datetime.now(timezone.utc).isoformat(),
                            },
                        )
                        transient = status is None or status in {408, 409, 429} or status >= 500
                        if not transient:
                            raise PermanentRequestError(
                                f"{job['job_id']}: HTTP {status}"
                            ) from exc
                        if offset + 1 == args.max_attempts:
                            raise RuntimeError(
                                f"{job['job_id']}: exhausted {args.max_attempts} attempts"
                            ) from exc
                        await asyncio.sleep(min(30.0, 2.0**offset))
                queue.task_done()

        worker_results = await asyncio.gather(
            *(worker() for _ in range(workers)), return_exceptions=True
        )
        worker_errors = [
            result for result in worker_results if isinstance(result, BaseException)
        ]
        if worker_errors:
            first = worker_errors[0]
            raise RuntimeError(
                f"{len(worker_errors)} queue workers failed; first error: {first}"
            ) from first

    elapsed = time.monotonic() - started_at
    _atomic_write_exclusive(
        args.run_dir / "invocations" / f"{invocation_id}-finished.json",
        {
            "schema": "synthid-wildchat-invocation-result/v2",
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "new_completed": completed,
            "selected_jobs": len(selected),
            "already_complete": existing_count,
            "completed_by_config": dict(sorted(completed_by_config.items())),
            "completion_tokens": completion_tokens,
            "completion_tokens_per_second": completion_tokens / elapsed,
            "elapsed_seconds": elapsed,
        },
    )
    print(f"completed selected queue: {completed} new responses")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--manifest-meta", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--key-a-watermark-config", type=Path, required=True)
    parser.add_argument("--key-b-watermark-config", type=Path, required=True)
    parser.add_argument("--key-a-commitment", type=Path, required=True)
    parser.add_argument("--key-b-commitment", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--max-in-flight", type=int, default=512)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--read-timeout", type=float, default=900)
    parser.add_argument(
        "--condition",
        action="append",
        choices=("matched", "unmatched"),
        help="condition to generate; repeat to select more than one",
    )
    parser.add_argument(
        "--dataset-config",
        action="append",
        choices=DATASET_CONFIGS,
        help="dataset configuration to generate; repeat to select more than one",
    )
    parser.add_argument(
        "--shard-count",
        type=int,
        default=1,
        help="partition complete queue units by queue_unit modulo this value",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="zero-based modulo shard owned by this run directory",
    )
    parser.add_argument(
        "--max-units",
        type=int,
        help="run only the first N balanced three-job queue units",
    )
    parser.add_argument("--stop-after-seconds", type=float)
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()
    if args.max_in_flight < 1:
        parser.error("--max-in-flight must be >= 1")
    if args.max_attempts < 1:
        parser.error("--max-attempts must be >= 1")
    if args.shard_count < 1:
        parser.error("--shard-count must be >= 1")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must satisfy 0 <= index < shard count")
    if args.max_units is not None and args.max_units < 1:
        parser.error("--max-units must be >= 1")
    if args.progress_every < 1:
        parser.error("--progress-every must be >= 1")
    try:
        asyncio.run(main_async(args))
    except Exception as error:
        print(f"run failed: {error}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
