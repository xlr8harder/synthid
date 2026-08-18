#!/usr/bin/env python3
"""Resumable, continuously queued IFBench base/SynthID generation."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import subprocess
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


UPSTREAM_FILES = (
    "LICENSE",
    "README.md",
    "requirements.txt",
    "evaluation_lib.py",
    "instructions.py",
    "instructions_registry.py",
    "instructions_util.py",
    "run_eval.py",
    "data/IFBench_test.jsonl",
)


def _git_head(repository: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _load_prompts(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at line {line_number}") from error
            if set(row) != {"key", "prompt", "instruction_id_list", "kwargs"}:
                raise ValueError(f"unexpected fields at line {line_number}: {sorted(row)}")
            rows.append(row)

    if len(rows) != 300:
        raise ValueError(f"IFBench test must contain exactly 300 rows, got {len(rows)}")
    keys = [row["key"] for row in rows]
    expected_keys = [str(index) for index in range(300)]
    if keys != expected_keys:
        raise ValueError("IFBench keys must be ordered strings 0..299")
    prompts = [row["prompt"] for row in rows]
    if any(not isinstance(prompt, str) or not prompt for prompt in prompts):
        raise ValueError("every IFBench prompt must be a non-empty string")
    if len(set(prompts)) != len(prompts):
        raise ValueError("IFBench prompts must be unique")
    for row in rows:
        instruction_ids = row["instruction_id_list"]
        kwargs = row["kwargs"]
        if (
            not isinstance(instruction_ids, list)
            or not instruction_ids
            or not all(isinstance(item, str) and item for item in instruction_ids)
            or not isinstance(kwargs, list)
            or len(kwargs) != len(instruction_ids)
            or not all(isinstance(item, dict) for item in kwargs)
        ):
            raise ValueError(f"invalid instruction projection for key {row['key']}")
    return rows


def _job_id(key: str, sample_index: int, arm: str) -> str:
    """Keep the original k=1 filenames stable and suffix later samples."""

    if sample_index == 0:
        return f"ifb-{int(key):03d}-{arm}"
    return f"ifb-{int(key):03d}-s{sample_index:05d}-{arm}"


def _seed(
    key: str, sample_index: int, arm: str, salt: str, paired: bool
) -> int:
    # Preserve the exact already-generated sample-zero seeds. Later samples
    # add their stable index and remain paired between the two arms.
    if sample_index == 0:
        identity = f"{salt}:{key}:{'' if paired else arm}"
    else:
        identity = f"{salt}:{key}:{sample_index}:{'' if paired else arm}"
    return int.from_bytes(
        hashlib.blake2s(identity.encode(), digest_size=4).digest(), "big"
    )


def _upstream_provenance(args: argparse.Namespace) -> dict[str, Any]:
    head = _git_head(args.ifbench_dir)
    if head != args.ifbench_revision:
        raise ValueError(
            f"IFBench checkout is at {head}, expected {args.ifbench_revision}"
        )
    hashes: dict[str, str] = {}
    for relative in UPSTREAM_FILES:
        source = args.ifbench_dir / relative
        if not source.is_file():
            raise ValueError(f"missing IFBench upstream file: {source}")
        hashes[relative] = _file_sha256(source)
    return {
        "repository": "https://github.com/allenai/IFBench",
        "git_revision": head,
        "files_sha256": hashes,
    }


def _copy_upstream(args: argparse.Namespace) -> None:
    root = args.run_dir / "provenance" / "ifbench-upstream"
    for relative in UPSTREAM_FILES:
        _atomic_copy_exclusive(args.ifbench_dir / relative, root / relative)


async def main_async(args: argparse.Namespace) -> None:
    input_path = args.ifbench_dir / "data" / "IFBench_test.jsonl"
    prompts = _load_prompts(input_path)
    upstream = _upstream_provenance(args)
    watermark, watermark_source = _load_watermark(args)
    base_filter = replace(watermark, implementation="base_filter")
    configuration = {
        "model": args.model,
        "model_revision": args.model_revision,
        "base_url": args.base_url.rstrip("/"),
        "max_tokens": args.max_tokens,
        "base_sampling": _jsonable(asdict(base_filter)),
        "watermark": _jsonable(asdict(watermark)),
        "watermark_source": watermark_source,
        "paired_seeds": args.paired_seeds,
        "seed_salt": args.seed_salt,
        "return_token_ids": True,
        "sampling_transport": (
            "both arms use neutral vLLM fields and vllm_xargs.synthid JSON string"
        ),
        "required_server_precision": {
            "model_dtype": "bfloat16",
            "kv_cache_dtype": "auto (bfloat16 for this model)",
        },
        "ifbench_upstream": upstream,
        "experiment_note": (
            "Stochastic SynthID stress evaluation; unlike the official IFBench "
            "leaderboard, this uses temperature 0.7, top_k 100, and top_p 1.0."
        ),
    }
    run_manifest_path = args.run_dir / "run.json"
    if run_manifest_path.exists():
        existing = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        existing_configuration = existing.get("configuration")
        comparable_existing = (
            {
                key: value
                for key, value in existing_configuration.items()
                if key != "base_url"
            }
            if isinstance(existing_configuration, dict)
            else existing_configuration
        )
        comparable_requested = {
            key: value for key, value in configuration.items() if key != "base_url"
        }
        if comparable_existing != comparable_requested:
            raise ValueError("existing run.json configuration does not match invocation")
    else:
        _copy_upstream(args)
        if args.watermark_config is not None:
            _atomic_copy_exclusive(
                args.watermark_config,
                args.run_dir / "provenance" / "watermark-config-private.json",
            )
        code_snapshot_sha256 = _snapshot_code(args.run_dir)
        _atomic_write_exclusive(
            run_manifest_path,
            {
                "schema": "synthid-ifbench-run/v1",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "configuration": configuration,
                "code_snapshot_sha256": code_snapshot_sha256,
            },
        )

    invocation_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        + f"-{uuid.uuid4().hex[:8]}"
    )
    invocation_code_path = (
        args.run_dir
        / "provenance"
        / "invocation-code"
        / invocation_id
        / "run_ifbench.py"
    )
    _atomic_copy_exclusive(Path(__file__).resolve(), invocation_code_path)
    _atomic_write_exclusive(
        args.run_dir / "invocations" / f"{invocation_id}.json",
        {
            "schema": "synthid-ifbench-invocation/v1",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "execution": {
                "arms": list(args.arms),
                "target_k": args.target_k,
                "max_in_flight": args.max_in_flight,
                "max_attempts": args.max_attempts,
                "max_jobs": args.max_jobs,
                "progress_every": args.progress_every,
                "queue_seed": args.queue_seed,
                "read_timeout": args.read_timeout,
                "synthid_implementation": args.synthid_implementation,
                "base_url": args.base_url.rstrip("/"),
            },
            "client_code": {
                "path": str(invocation_code_path.relative_to(args.run_dir)),
                "sha256": _file_sha256(invocation_code_path),
            },
        },
    )

    jobs: list[tuple[dict[str, Any], int, str]] = []
    selected_arms = tuple(args.arms)
    for sample_index in range(args.target_k):
        shuffled = prompts.copy()
        random.Random(args.queue_seed + sample_index).shuffle(shuffled)
        for position, prompt in enumerate(shuffled):
            arm_order = (
                selected_arms
                if (position + sample_index) % 2 == 0
                else tuple(reversed(selected_arms))
            )
            for arm in arm_order:
                response_path = (
                    args.run_dir
                    / "responses"
                    / f"{_job_id(prompt['key'], sample_index, arm)}.json"
                )
                if not response_path.exists():
                    jobs.append((prompt, sample_index, arm))
    if args.max_jobs is not None:
        jobs = jobs[: args.max_jobs]
    if not jobs:
        print("all selected jobs are already complete")
        return

    queue: asyncio.Queue[tuple[dict[str, Any], int, str] | None] = asyncio.Queue()
    for job in jobs:
        queue.put_nowait(job)
    worker_count = min(args.max_in_flight, len(jobs))
    for _ in range(worker_count):
        queue.put_nowait(None)

    limits = httpx.Limits(
        max_connections=worker_count,
        max_keepalive_connections=worker_count,
    )
    timeout = httpx.Timeout(
        connect=30.0,
        read=args.read_timeout,
        write=60.0,
        pool=60.0,
    )
    progress_lock = asyncio.Lock()
    completed = 0
    started_at = time.monotonic()

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:

        async def worker() -> None:
            nonlocal completed
            while (job := await queue.get()) is not None:
                prompt, sample_index, arm = job
                job_id = _job_id(prompt["key"], sample_index, arm)
                seed = _seed(
                    prompt["key"], sample_index, arm, args.seed_salt, args.paired_seeds
                )
                arm_config = base_filter if arm == "base" else watermark
                request: dict[str, Any] = {
                    "model": args.model,
                    "messages": [{"role": "user", "content": prompt["prompt"]}],
                    "max_tokens": args.max_tokens,
                    "return_token_ids": True,
                    "seed": seed,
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
                prior_attempts = list(
                    (args.run_dir / "attempts" / job_id).glob("*.json")
                )
                first_attempt = len(prior_attempts) + 1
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
                        raw = response.json()
                        if response.status_code >= 400:
                            raise httpx.HTTPStatusError(
                                f"HTTP {response.status_code}: {raw}",
                                request=response.request,
                                response=response,
                            )
                        _validate_response(raw)
                        record = {
                            "schema": "synthid-ifbench-response/v1",
                            "job": {
                                "job_id": job_id,
                                "ifbench_key": prompt["key"],
                                "sample_index": sample_index,
                                "arm": arm,
                                "seed": seed,
                            },
                            "prompt_projection": {
                                "prompt": prompt["prompt"],
                                "instruction_id_list": prompt["instruction_id_list"],
                                "kwargs": prompt["kwargs"],
                            },
                            "request": request,
                            "response": raw,
                            "response_headers": dict(response.headers),
                            "elapsed_seconds": time.monotonic() - request_started,
                            "requested_at": requested_at,
                            "completed_at": datetime.now(timezone.utc).isoformat(),
                        }
                        _atomic_write_exclusive(
                            args.run_dir / "responses" / f"{job_id}.json", record
                        )
                        async with progress_lock:
                            completed += 1
                            if completed == 1 or completed % args.progress_every == 0:
                                elapsed = time.monotonic() - started_at
                                print(
                                    f"completed {completed}/{len(jobs)} "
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
                        _atomic_write_exclusive(
                            args.run_dir
                            / "attempts"
                            / job_id
                            / f"{attempt:04d}.json",
                            {
                                "schema": "synthid-ifbench-attempt/v1",
                                "job_id": job_id,
                                "attempt": attempt,
                                "status_code": status,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                                "request": request,
                                "response": (
                                    None
                                    if response is None
                                    else {
                                        "status_code": response.status_code,
                                        "headers": dict(response.headers),
                                        "body": response.text,
                                    }
                                ),
                                "elapsed_seconds": time.monotonic() - request_started,
                                "requested_at": requested_at,
                                "at": datetime.now(timezone.utc).isoformat(),
                            },
                        )
                        transient = (
                            status is None
                            or status in {408, 409, 429}
                            or status >= 500
                        )
                        if not transient:
                            raise PermanentRequestError(f"{job_id}: {exc}") from exc
                        if offset + 1 == args.max_attempts:
                            raise RuntimeError(
                                f"{job_id}: exhausted {args.max_attempts} attempts"
                            ) from exc
                        await asyncio.sleep(min(30.0, 2.0**offset))
                queue.task_done()

        await asyncio.gather(*(worker() for _ in range(worker_count)))

    print(f"completed selected queue: {completed} new responses")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ifbench-dir", type=Path, required=True)
    parser.add_argument("--ifbench-revision", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--watermark-config", type=Path, required=True)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=("base", "synthid"),
        default=("base", "synthid"),
        help="Execution scope only; run.json always describes the two-arm target.",
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--target-k",
        type=int,
        default=1,
        help="Cumulative samples per prompt and arm; completed stable jobs are skipped.",
    )
    parser.add_argument("--max-in-flight", type=int, default=300)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--read-timeout", type=float, default=7200)
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument(
        "--paired-seeds", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--seed-salt", default="ifbench-synthid-v1")
    parser.add_argument("--queue-seed", type=int, default=20260818)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--synthid-implementation",
        choices=("sparse", "sparse_fast", "sparse_support"),
        default="sparse_support",
    )
    args = parser.parse_args()
    if args.max_in_flight < 1:
        parser.error("--max-in-flight must be >= 1")
    if args.target_k < 1:
        parser.error("--target-k must be >= 1")
    try:
        asyncio.run(main_async(args))
    except Exception as error:
        print(f"run failed: {error}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
