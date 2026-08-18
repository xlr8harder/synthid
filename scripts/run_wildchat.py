#!/usr/bin/env python3
"""Run a resumable WildChat base/SynthID manifest against a vLLM server."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from run_aime2026 import (
    PermanentRequestError,
    _atomic_copy_exclusive,
    _atomic_write_exclusive,
    _file_sha256,
    _jsonable,
    _load_watermark,
    _snapshot_code,
    _validate_response,
)


JOB_SCHEMA = "synthid-wildchat-job-manifest/v1"
RESPONSE_SCHEMA = "synthid-wildchat-response/v1"
RUN_SCHEMA = "synthid-wildchat-run/v1"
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
    "arm",
    "sampling_seed",
    "queue_index",
    "queue_unit",
}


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
                raise ValueError(
                    f"queue_index must be contiguous at {path}:{line_number}"
                )
            if job["job_id"] in seen_job_ids:
                raise ValueError(f"duplicate job_id at {path}:{line_number}")
            if job["arm"] not in {"base_filter", "sparse_support"}:
                raise ValueError(f"unknown arm at {path}:{line_number}")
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
    if len(jobs) % 2:
        raise ValueError("job count must be even")
    for index in range(0, len(jobs), 2):
        pair = jobs[index : index + 2]
        if pair[0]["queue_unit"] != pair[1]["queue_unit"]:
            raise ValueError(f"queue unit split at indices {index} and {index + 1}")
        if {job["arm"] for job in pair} != {"base_filter", "sparse_support"}:
            raise ValueError(f"queue unit {pair[0]['queue_unit']} is not arm-balanced")
    return jobs


def _verify_manifest_meta(jobs_path: Path, meta_path: Path) -> dict[str, Any]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema") != "synthid-wildchat-manifest-meta/v1":
        raise ValueError("unknown manifest metadata schema")
    expected = meta.get("artifacts", {}).get(jobs_path.name, {}).get("sha256")
    actual = _file_sha256(jobs_path)
    if expected != actual:
        raise ValueError(
            f"jobs manifest hash differs from metadata: {actual} != {expected}"
        )
    return meta


def _public_watermark(config: Any, commitment: str | None) -> dict[str, Any]:
    public = {key: value for key, value in _jsonable(asdict(config)).items() if key != "keys"}
    public["key_depth"] = len(config.keys)
    public["commitment"] = commitment
    return public


def _response_path(run_dir: Path, job: dict[str, Any]) -> Path:
    return run_dir / "responses" / f"{job['queue_index']:05d}.json"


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
    args: argparse.Namespace,
    job: dict[str, Any],
    public_config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": args.model,
        "messages": [{"role": "user", "content": job["prompt"]}],
        "max_tokens": args.max_tokens,
        "seed": job["sampling_seed"],
        "return_token_ids": True,
        "sampling": {
            "arm": job["arm"],
            "public_watermark_config": public_config,
            "transport": {
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
                "plugin_owns_sampling_filters": True,
            },
        },
    }


async def main_async(args: argparse.Namespace) -> None:
    jobs = _load_jobs(args.jobs)
    manifest_meta = _verify_manifest_meta(args.jobs, args.manifest_meta)
    watermark, watermark_source = _load_watermark(args)
    base_filter = replace(watermark, implementation="base_filter")
    public_watermark = _public_watermark(
        watermark, watermark_source.get("commitment")
    )
    public_base = _public_watermark(base_filter, watermark_source.get("commitment"))
    configuration = {
        "model": args.model,
        "base_url": args.base_url.rstrip("/"),
        "jobs_manifest_sha256": _file_sha256(args.jobs),
        "jobs_manifest_rows": len(jobs),
        "source_dataset": manifest_meta["source"],
        "max_tokens": args.max_tokens,
        "watermark": public_watermark,
        "base_filter": public_base,
        "return_token_ids": True,
        "private_key_material_stored_in_shareable_run": False,
        "required_server_precision": {
            "model_dtype": "bfloat16",
            "kv_cache_dtype": "auto (bfloat16 for this model)",
        },
    }
    run_manifest_path = args.run_dir / "run.json"
    if run_manifest_path.exists():
        existing = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if existing.get("configuration") != configuration:
            raise ValueError("existing run.json configuration differs from invocation")
    else:
        _atomic_copy_exclusive(
            args.jobs, args.run_dir / "provenance" / args.jobs.name
        )
        _atomic_copy_exclusive(
            args.manifest_meta,
            args.run_dir / "provenance" / args.manifest_meta.name,
        )
        if args.watermark_commitment is not None:
            _atomic_copy_exclusive(
                args.watermark_commitment,
                args.run_dir / "provenance" / "watermark-commitment.json",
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
            _check_existing_response(path, job["job_id"])
            existing_count += 1
        else:
            selected.append(job)
    if args.max_jobs is not None:
        selected = selected[: args.max_jobs]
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
            "schema": "synthid-wildchat-invocation/v1",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "selected_jobs": len(selected),
            "already_complete": existing_count,
            "execution": {
                "max_in_flight": args.max_in_flight,
                "max_attempts": args.max_attempts,
                "max_jobs": args.max_jobs,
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
    limits = httpx.Limits(
        max_connections=workers, max_keepalive_connections=workers
    )
    timeout = httpx.Timeout(
        connect=30.0, read=args.read_timeout, write=60.0, pool=60.0
    )
    progress_lock = asyncio.Lock()
    completed = 0
    started_at = time.monotonic()

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:

        async def worker() -> None:
            nonlocal completed
            while (job := await queue.get()) is not None:
                if (
                    args.stop_after_seconds is not None
                    and time.monotonic() - started_at >= args.stop_after_seconds
                ):
                    queue.task_done()
                    continue
                arm_config = (
                    base_filter if job["arm"] == "base_filter" else watermark
                )
                public_config = (
                    public_base if job["arm"] == "base_filter" else public_watermark
                )
                projection = _request_projection(args, job, public_config)
                request = {
                    "model": args.model,
                    "messages": projection["messages"],
                    "max_tokens": args.max_tokens,
                    "seed": job["sampling_seed"],
                    "return_token_ids": True,
                    "temperature": 1.0,
                    "top_k": 0,
                    "top_p": 1.0,
                    "vllm_xargs": {
                        "synthid": json.dumps(
                            _jsonable(asdict(arm_config)),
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
                                    "arm",
                                    "sampling_seed",
                                    "queue_index",
                                    "queue_unit",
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
                        _atomic_write_exclusive(
                            _response_path(args.run_dir, job), record
                        )
                        async with progress_lock:
                            completed += 1
                            if completed == 1 or completed % args.progress_every == 0:
                                elapsed = time.monotonic() - started_at
                                event = {
                                    "schema": "synthid-wildchat-progress/v1",
                                    "at": datetime.now(timezone.utc).isoformat(),
                                    "new_completed": completed,
                                    "selected_jobs": len(selected),
                                    "already_complete": existing_count,
                                    "responses_per_second": completed / elapsed,
                                }
                                _atomic_write_exclusive(
                                    args.run_dir
                                    / "progress"
                                    / f"{invocation_id}-{completed:05d}.json",
                                    event,
                                )
                                print(
                                    f"completed {completed}/{len(selected)} "
                                    f"({completed / elapsed:.2f} responses/s)",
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
                            else __import__("hashlib").sha256(response.content).hexdigest()
                        )
                        _atomic_write_exclusive(
                            attempts_dir / f"{attempt:04d}.json",
                            {
                                "schema": "synthid-wildchat-attempt/v1",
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
                        transient = (
                            status is None or status in {408, 409, 429} or status >= 500
                        )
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

        await asyncio.gather(*(worker() for _ in range(workers)))

    _atomic_write_exclusive(
        args.run_dir / "invocations" / f"{invocation_id}-finished.json",
        {
            "schema": "synthid-wildchat-invocation-result/v1",
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "new_completed": completed,
            "selected_jobs": len(selected),
            "already_complete": existing_count,
            "elapsed_seconds": time.monotonic() - started_at,
        },
    )
    print(f"completed selected queue: {completed} new responses")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--manifest-meta", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--watermark-config", type=Path, required=True)
    parser.add_argument("--watermark-commitment", type=Path)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help=(
            "maximum generated tokens per response (default: 4096; use a "
            "generous cap so ordinary completions can stop naturally)"
        ),
    )
    parser.add_argument("--max-in-flight", type=int, default=512)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--read-timeout", type=float, default=900)
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--stop-after-seconds", type=float)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument(
        "--synthid-implementation",
        choices=("sparse", "sparse_fast", "sparse_support", "dense"),
        default="sparse_support",
    )
    args = parser.parse_args()
    if args.max_in_flight < 1:
        parser.error("--max-in-flight must be >= 1")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    try:
        asyncio.run(main_async(args))
    except Exception as error:
        print(f"run failed: {error}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
