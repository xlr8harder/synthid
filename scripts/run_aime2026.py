#!/usr/bin/env python3
"""Resumable, continuously queued AIME 2026 base/SynthID generation."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import shutil
import sys
import time
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from parity_report import DEFAULT_KEYS

from vllm_synthid.config import SynthIDConfig


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    """Normalize tuples and other JSON-compatible containers."""

    return json.loads(json.dumps(value))


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _load_watermark(args: argparse.Namespace) -> tuple[SynthIDConfig, dict[str, Any]]:
    if args.watermark_config is None:
        config = SynthIDConfig(
            ngram_len=5,
            keys=DEFAULT_KEYS,
            temperature=0.6,
            top_k=20,
            top_p=0.95,
            implementation=args.synthid_implementation,
        )
        return config, {"kind": "built-in-test-key", "commitment": None}

    document = json.loads(args.watermark_config.read_text(encoding="utf-8"))
    if document.get("schema") != "synthid-watermark-config/v1":
        raise ValueError("unknown watermark config schema")
    raw_config = document.get("config")
    if not isinstance(raw_config, dict):
        raise ValueError("watermark config document is missing config object")
    commitment = document.get("commitment")
    if not isinstance(commitment, dict) or commitment.get("algorithm") != "sha256":
        raise ValueError("watermark config requires a sha256 commitment")
    calculated = hashlib.sha256(_canonical_json(raw_config)).hexdigest()
    if commitment.get("value") != calculated:
        raise ValueError("watermark config commitment does not match config")
    config = SynthIDConfig.from_mapping(raw_config)
    if config.implementation != args.synthid_implementation:
        raise ValueError(
            "--synthid-implementation does not match watermark config implementation"
        )
    return config, {
        "kind": "committed-file",
        "commitment": calculated,
        "file_sha256": _file_sha256(args.watermark_config),
    }


def _atomic_write_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    encoded = (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()
    with temporary.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_copy_exclusive(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if _file_sha256(source) != _file_sha256(destination):
            raise ValueError(f"immutable provenance file differs: {destination}")
        return
    temporary = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.tmp"
    with source.open("rb") as source_handle, temporary.open("xb") as output_handle:
        shutil.copyfileobj(source_handle, output_handle, length=1024 * 1024)
        output_handle.flush()
        os.fsync(output_handle.fileno())
    try:
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _snapshot_code(run_dir: Path) -> dict[str, str]:
    repository = Path(__file__).resolve().parents[1]
    paths = [
        repository / "pyproject.toml",
        repository / "uv.lock",
        repository / "README.md",
        *sorted((repository / "src").rglob("*.py")),
        *sorted((repository / "scripts").glob("*.py")),
        *sorted((repository / "docs").glob("*.md")),
    ]
    hashes: dict[str, str] = {}
    for source in paths:
        relative = source.relative_to(repository)
        destination = run_dir / "provenance" / "code" / relative
        _atomic_copy_exclusive(source, destination)
        hashes[str(relative)] = _file_sha256(source)
    return hashes


def _load_problems(path: Path) -> list[dict[str, Any]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "aime-2026-prompts/v1":
        raise ValueError(f"unknown prompt manifest schema: {manifest.get('schema')!r}")
    problems = manifest.get("problems")
    if not isinstance(problems, list) or len(problems) != 30:
        raise ValueError("prompt manifest must contain exactly 30 problems")
    ids = [problem.get("problem_id") for problem in problems]
    if ids != list(range(1, 31)):
        raise ValueError(f"problem IDs must be exactly 1..30, got {ids}")
    if any(not isinstance(problem.get("prompt"), str) for problem in problems):
        raise ValueError("every problem must have a string prompt")
    return problems


def _job_id(problem_id: int, sample_index: int, arm: str) -> str:
    return f"p{problem_id:02d}-s{sample_index:05d}-{arm}"


def _work_shard(problem_id: int, sample_index: int, shard_count: int) -> int:
    """Assign a paired problem/sample work unit to one stable shard."""

    return (sample_index * 30 + problem_id - 1) % shard_count


def _seed(problem_id: int, sample_index: int, arm: str, salt: str, paired: bool) -> int:
    identity = f"{salt}:{problem_id}:{sample_index}:{'' if paired else arm}"
    return int.from_bytes(
        hashlib.blake2s(identity.encode(), digest_size=4).digest(), "big"
    )


def _validate_response(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValueError("response is not an object")
    choices = value.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("response choices must be a one-element list")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ValueError("response choice is not an object")
    message = choice.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("response is missing choices[0].message.content")
    token_ids = choice.get("token_ids")
    if not isinstance(token_ids, list) or not all(
        isinstance(token_id, int) for token_id in token_ids
    ):
        raise ValueError("response is missing integer choices[0].token_ids")
    prompt_token_ids = value.get("prompt_token_ids")
    if not isinstance(prompt_token_ids, list) or not all(
        isinstance(token_id, int) for token_id in prompt_token_ids
    ):
        raise ValueError("response is missing integer prompt_token_ids")
    usage = value.get("usage")
    if not isinstance(usage, dict) or not isinstance(
        usage.get("completion_tokens"), int
    ):
        raise ValueError("response is missing integer usage.completion_tokens")


class PermanentRequestError(RuntimeError):
    pass


async def main_async(args: argparse.Namespace) -> None:
    problems = _load_problems(args.problems)
    if not 1 <= args.enqueue_k <= args.target_k:
        raise ValueError("enqueue-k must be in [1, target-k]")
    watermark, watermark_source = _load_watermark(args)
    base_filter = replace(watermark, implementation="base_filter")
    configuration = {
        "model": args.model,
        "base_url": args.base_url.rstrip("/"),
        "target_k": args.target_k,
        "max_tokens": args.max_tokens,
        "base_sampling": _jsonable(asdict(base_filter)),
        "watermark": _jsonable(asdict(watermark)),
        "watermark_source": watermark_source,
        "paired_seeds": args.paired_seeds,
        "omit_request_seeds": args.omit_request_seeds,
        "seed_salt": args.seed_salt,
        "return_token_ids": True,
        "sampling_transport": (
            "both arms use neutral vLLM fields and vllm_xargs.synthid JSON string"
        ),
        "required_server_precision": {
            "model_dtype": "bfloat16",
            "kv_cache_dtype": "auto (bfloat16 for this model)",
        },
        "prompt_manifest_sha256": _file_sha256(args.problems),
    }
    if args.model_revision is not None:
        configuration["model_revision"] = args.model_revision
    run_manifest_path = args.run_dir / "run.json"
    if run_manifest_path.exists():
        existing = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        existing_configuration = existing.get("configuration")
        comparable_existing = (
            {key: value for key, value in existing_configuration.items() if key != "base_url"}
            if isinstance(existing_configuration, dict)
            else existing_configuration
        )
        comparable_requested = {
            key: value for key, value in configuration.items() if key != "base_url"
        }
        if comparable_existing != comparable_requested:
            raise ValueError(
                "existing run.json configuration does not match this invocation"
            )
    else:
        _atomic_copy_exclusive(
            args.problems,
            args.run_dir / "provenance" / "aime2026-prompts.json",
        )
        if args.watermark_config is not None:
            _atomic_copy_exclusive(
                args.watermark_config,
                args.run_dir / "provenance" / "watermark-config.json",
            )
        code_snapshot_sha256 = _snapshot_code(args.run_dir)
        _atomic_write_exclusive(
            run_manifest_path,
            {
                "schema": "synthid-aime-run/v1",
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
        / "run_aime2026.py"
    )
    _atomic_copy_exclusive(Path(__file__).resolve(), invocation_code_path)
    _atomic_write_exclusive(
        args.run_dir / "invocations" / f"{invocation_id}.json",
        {
            "schema": "synthid-aime-invocation/v1",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "execution": {
                "arms": list(args.arms),
                "enqueue_k": args.enqueue_k,
                "max_in_flight": args.max_in_flight,
                "max_attempts": args.max_attempts,
                "max_jobs": args.max_jobs,
                "progress_every": args.progress_every,
                "queue_seed": args.queue_seed,
                "read_timeout": args.read_timeout,
                "synthid_implementation": args.synthid_implementation,
                "base_url": args.base_url.rstrip("/"),
                "shard_count": args.shard_count,
                "shard_index": args.shard_index,
            },
            "client_code": {
                "path": str(invocation_code_path.relative_to(args.run_dir)),
                "sha256": _file_sha256(invocation_code_path),
            },
        },
    )

    # Balanced rounds: each sample index visits every problem and both arms
    # before moving to the next index. Individual requests remain n=1 jobs;
    # vLLM performs only its normal continuous batching of active decode steps.
    jobs = []
    selected_arms = tuple(args.arms)
    for sample_index in range(args.enqueue_k):
        round_problems = problems.copy()
        random.Random(args.queue_seed + sample_index).shuffle(round_problems)
        for position, problem in enumerate(round_problems):
            if (
                _work_shard(
                    problem["problem_id"], sample_index, args.shard_count
                )
                != args.shard_index
            ):
                continue
            arm_order = (
                selected_arms
                if (position + sample_index) % 2 == 0
                else tuple(reversed(selected_arms))
            )
            for arm in arm_order:
                response_path = (
                    args.run_dir
                    / "responses"
                    / f"{_job_id(problem['problem_id'], sample_index, arm)}.json"
                )
                if not response_path.exists():
                    jobs.append((problem, sample_index, arm))
    if args.max_jobs is not None:
        jobs = jobs[: args.max_jobs]
    if not jobs:
        print("all selected jobs are already complete")
        return

    queue: asyncio.Queue[tuple[dict[str, Any], int, str] | None] = asyncio.Queue()
    for job in jobs:
        queue.put_nowait(job)
    for _ in range(args.max_in_flight):
        queue.put_nowait(None)

    limits = httpx.Limits(
        max_connections=args.max_in_flight,
        max_keepalive_connections=args.max_in_flight,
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
                problem, sample_index, arm = job
                job_id = _job_id(problem["problem_id"], sample_index, arm)
                seed = _seed(
                    problem["problem_id"],
                    sample_index,
                    arm,
                    args.seed_salt,
                    args.paired_seeds,
                )
                request: dict[str, Any] = {
                    "model": args.model,
                    "messages": [{"role": "user", "content": problem["prompt"]}],
                    "max_tokens": args.max_tokens,
                    "return_token_ids": True,
                }
                arm_config = base_filter if arm == "base" else watermark
                request.update(
                    temperature=1.0,
                    top_k=0,
                    top_p=1.0,
                    vllm_xargs={
                        "synthid": json.dumps(
                            _jsonable(asdict(arm_config)),
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    },
                )
                if not args.omit_request_seeds:
                    request["seed"] = seed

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
                            "schema": "synthid-aime-response/v1",
                            "job": {
                                "job_id": job_id,
                                "problem_id": problem["problem_id"],
                                "sample_index": sample_index,
                                "arm": arm,
                                "seed": None if args.omit_request_seeds else seed,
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
                        attempt_record = {
                            "schema": "synthid-aime-attempt/v1",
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
                        }
                        _atomic_write_exclusive(
                            args.run_dir / "attempts" / job_id / f"{attempt:04d}.json",
                            attempt_record,
                        )
                        transient = (
                            status is None or status in {408, 409, 429} or status >= 500
                        )
                        if not transient:
                            raise PermanentRequestError(f"{job_id}: {exc}") from exc
                        if offset + 1 == args.max_attempts:
                            raise RuntimeError(
                                f"{job_id}: exhausted {args.max_attempts} attempts"
                            ) from exc
                        await asyncio.sleep(min(30.0, 2.0**offset))
                queue.task_done()

        await asyncio.gather(*(worker() for _ in range(args.max_in_flight)))

    print(f"completed selected queue: {completed} new responses")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Thinking-2507")
    parser.add_argument(
        "--model-revision",
        help="Immutable model revision served by the remote vLLM process.",
    )
    parser.add_argument("--watermark-config", type=Path)
    parser.add_argument("--target-k", type=int, default=1024)
    parser.add_argument("--enqueue-k", type=int, default=4)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=("base", "synthid"),
        default=("base", "synthid"),
        help="Execution scope only; run.json always describes the two-arm target.",
    )
    parser.add_argument("--max-tokens", type=int, default=81920)
    parser.add_argument("--max-in-flight", type=int, default=256)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--read-timeout", type=float, default=7200)
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument(
        "--paired-seeds", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--omit-request-seeds", action="store_true")
    parser.add_argument("--seed-salt", default="aime2026-synthid-v1")
    parser.add_argument("--queue-seed", type=int, default=20260817)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--synthid-implementation",
        choices=(
            "sparse",
            "sparse_fast",
            "sparse_support",
            "base_filter",
            "dense",
        ),
        default="sparse_support",
        help="Use sparse for exact HF tie handling; sparse_fast is an explicit tuning mode.",
    )
    args = parser.parse_args()
    if args.max_in_flight < 1:
        parser.error("--max-in-flight must be >= 1")
    if args.shard_count < 1:
        parser.error("--shard-count must be >= 1")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must be in [0, shard-count)")
    try:
        asyncio.run(main_async(args))
    except Exception as error:
        print(f"run failed: {error}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
