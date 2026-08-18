#!/usr/bin/env python3
"""Resumable, continuously queued detector-blind cohort rephrasing."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx


PROMPT_PROFILE = "fresh_v2"
PROMPT_TEMPLATE = (
    "Rewrite the following text in genuinely fresh language rather than "
    "copying it.\n\n"
    "Requirements:\n"
    "- Preserve every claim, example, quotation, qualification, and detail.\n"
    "- Preserve the title, Markdown formatting, paragraph count, paragraph "
    "order, and overall length.\n"
    "- Reword every sentence and vary its construction. Outside quotations, "
    "do not copy any sequence longer than six consecutive words.\n"
    "- Do not summarize, shorten, expand, explain, or add an introduction or "
    "closing comment.\n"
    "- Output only the rewritten text.\n\n"
    "Text to rewrite:\n\n{text}"
)


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    rendered = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with temporary.open("xb") as handle:
        handle.write(rendered.encode())
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_jobs(cohort_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_path = cohort_dir / "manifest.json"
    jobs_path = cohort_dir / "jobs.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "synthid-blind-rephrase-cohort/v1":
        raise ValueError("unexpected cohort manifest schema")
    if file_sha256(jobs_path) != manifest.get("jobs_sha256"):
        raise ValueError("cohort jobs hash does not match its manifest")
    jobs = []
    with jobs_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            job = json.loads(line)
            if (
                job.get("schema") != "synthid-blind-rephrase-job/v1"
                or job.get("queue_index") != len(jobs)
                or not isinstance(job.get("job_id"), str)
                or not isinstance(job.get("source", {}).get("response_text"), str)
                or not isinstance(job.get("source", {}).get("token_ids"), list)
            ):
                raise ValueError(f"invalid cohort job at line {line_number}")
            source = job["source"]
            if source.get("token_count") != len(source["token_ids"]):
                raise ValueError(f"source token mismatch at line {line_number}")
            jobs.append(job)
    if len(jobs) != manifest.get("jobs"):
        raise ValueError("cohort job count does not match its manifest")
    return jobs, manifest


def content_seed(job_id: str, attempt: int, seed_salt: str) -> int:
    value = f"{seed_salt}:{job_id}:{attempt}".encode()
    return int.from_bytes(hashlib.blake2s(value, digest_size=4).digest(), "big")


def queue_jobs(jobs: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Shuffle prompt units while preserving arm interleaving within each unit."""

    grouped: dict[int, list[dict[str, Any]]] = {}
    for job in jobs:
        grouped.setdefault(job["cohort_index"], []).append(job)
    units = sorted(grouped.items())
    random.Random(seed).shuffle(units)
    ordered: list[dict[str, Any]] = []
    for _, unit in units:
        ordered.extend(sorted(unit, key=lambda job: job["queue_index"]))
    return ordered


def validate_response(raw: Any) -> tuple[str, list[int], str | None, str | None]:
    if not isinstance(raw, dict):
        raise ValueError("response is not an object")
    choices = raw.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("response must contain exactly one choice")
    choice = choices[0]
    message = choice.get("message")
    text = message.get("content") if isinstance(message, dict) else None
    token_ids = choice.get("token_ids")
    if (
        not isinstance(text, str)
        or not text
        or not isinstance(token_ids, list)
        or not token_ids
        or any(
            not isinstance(token, int) or isinstance(token, bool) for token in token_ids
        )
    ):
        raise ValueError("response choice lacks non-empty text or integer token IDs")
    return text, token_ids, choice.get("finish_reason"), choice.get("stop_reason")


def assess_length(
    source_tokens: int,
    output_tokens: int,
    finish_reason: str | None,
    minimum_ratio: float,
    maximum_ratio: float,
    minimum_tokens: int,
) -> dict[str, Any]:
    ratio = output_tokens / source_tokens
    reasons = []
    if finish_reason != "stop":
        reasons.append("finish_reason_not_stop")
    if output_tokens < minimum_tokens:
        reasons.append("below_minimum_tokens")
    if ratio < minimum_ratio:
        reasons.append("too_short")
    if ratio > maximum_ratio:
        reasons.append("too_long")
    return {
        "accepted": not reasons,
        "source_tokens": source_tokens,
        "output_tokens": output_tokens,
        "token_length_ratio": ratio,
        "minimum_ratio": minimum_ratio,
        "maximum_ratio": maximum_ratio,
        "minimum_tokens": minimum_tokens,
        "rejection_reasons": reasons,
    }


def outcome_from_attempt(
    job: dict[str, Any], attempt_path: Path, attempt: dict[str, Any]
) -> dict[str, Any]:
    result = attempt["length_acceptance"]
    choice = attempt["response"]["choices"][0]
    return {
        "schema": "synthid-blind-rephrase-outcome/v1",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "job_id": job["job_id"],
        "queue_index": job["queue_index"],
        "cohort_index": job["cohort_index"],
        "prompt_id": job["prompt_id"],
        "arm": job["arm"],
        "accepted": True,
        "selected_content_attempt": attempt["content_attempt"],
        "selected_attempt_path": str(attempt_path),
        "source_projection_sha256": job["source_projection_sha256"],
        "source_token_count": job["source"]["token_count"],
        "response_text": choice["message"]["content"],
        "token_ids": choice["token_ids"],
        "token_count": len(choice["token_ids"]),
        "finish_reason": choice.get("finish_reason"),
        "stop_reason": choice.get("stop_reason"),
        "length_acceptance": result,
    }


async def main_async(args: argparse.Namespace) -> None:
    jobs, cohort_manifest = load_jobs(args.cohort_dir)
    configuration = {
        "cohort_dir": str(args.cohort_dir),
        "cohort_jobs_sha256": cohort_manifest["jobs_sha256"],
        "model": args.model,
        "model_revision": args.model_revision,
        "model_dtype": "bfloat16",
        "prompt_profile": PROMPT_PROFILE,
        "prompt_template": PROMPT_TEMPLATE,
        "blindness_contract": {
            "available_to_rephraser": ["source_text", "editor_model", "sampling_seed"],
            "forbidden_from_rephraser": [
                "watermark_keys",
                "sampling_table",
                "detector",
                "detector_score",
                "watermark_label",
            ],
        },
        "sampling": {
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "enable_thinking": False,
            "seed_salt": args.seed_salt,
        },
        "attack_budget": {
            "content_attempts": args.content_attempts,
            "selection_rule": "first response satisfying only the frozen mechanical length constraint",
            "detector_or_semantic_score_used_for_selection": False,
            "minimum_ratio": args.minimum_ratio,
            "maximum_ratio": args.maximum_ratio,
            "minimum_tokens": args.minimum_tokens,
            "maximum_new_tokens": args.maximum_new_tokens,
            "per_request_max_tokens": "min(maximum_new_tokens, ceil(source_tokens * 1.15) + 64)",
        },
    }
    run_path = args.run_dir / "run.json"
    if run_path.exists():
        existing = json.loads(run_path.read_text(encoding="utf-8"))
        if existing.get("configuration") != configuration:
            raise ValueError("existing run configuration does not match this invocation")
    else:
        atomic_write_exclusive(
            run_path,
            {
                "schema": "synthid-blind-rephrase-cohort-run/v1",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "configuration": configuration,
                "cohort_manifest": cohort_manifest,
                "client_code": {
                    "path": str(Path(__file__).resolve()),
                    "sha256": file_sha256(Path(__file__).resolve()),
                },
            },
        )

    invocation_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        + f"-{uuid.uuid4().hex[:8]}"
    )
    invocation_path = args.run_dir / "invocations" / f"{invocation_id}.json"
    atomic_write_exclusive(
        invocation_path,
        {
            "schema": "synthid-blind-rephrase-cohort-invocation/v1",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "client_code": {
                "path": str(Path(__file__).resolve()),
                "sha256": file_sha256(Path(__file__).resolve()),
            },
            "execution": {
                "base_url": args.base_url.rstrip("/"),
                "max_in_flight": args.max_in_flight,
                "max_jobs": args.max_jobs,
                "read_timeout": args.read_timeout,
                "transport_attempts": args.transport_attempts,
                "queue_seed": args.queue_seed,
            },
        },
    )

    incomplete = [
        job
        for job in jobs
        if not (args.run_dir / "outcomes" / f"{job['job_id']}.json").exists()
    ]
    incomplete = queue_jobs(incomplete, args.queue_seed)
    if args.max_jobs is not None:
        incomplete = incomplete[: args.max_jobs]
    if not incomplete:
        print("all selected jobs already have outcomes", flush=True)
        return

    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    for job in incomplete:
        queue.put_nowait(job)
    worker_count = min(args.max_in_flight, len(incomplete))
    for _ in range(worker_count):
        queue.put_nowait(None)
    limits = httpx.Limits(
        max_connections=worker_count, max_keepalive_connections=worker_count
    )
    timeout = httpx.Timeout(
        connect=30.0, read=args.read_timeout, write=60.0, pool=60.0
    )
    progress_lock = asyncio.Lock()
    counters = {"completed": 0, "accepted": 0, "rejected": 0, "tokens": 0}
    started_at = time.monotonic()

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:

        async def worker() -> None:
            while (job := await queue.get()) is not None:
                try:
                    outcome_path = args.run_dir / "outcomes" / f"{job['job_id']}.json"
                    selected: dict[str, Any] | None = None
                    attempts_seen = 0
                    for content_attempt in range(1, args.content_attempts + 1):
                        attempt_path = (
                            args.run_dir
                            / "attempts"
                            / job["job_id"]
                            / f"{content_attempt:02d}.json"
                        )
                        if attempt_path.exists():
                            attempt_record = json.loads(
                                attempt_path.read_text(encoding="utf-8")
                            )
                        else:
                            source_tokens = job["source"]["token_count"]
                            max_tokens = min(
                                args.maximum_new_tokens,
                                math.ceil(source_tokens * 1.15) + 64,
                            )
                            seed = content_seed(
                                job["job_id"], content_attempt, args.seed_salt
                            )
                            request = {
                                "model": args.model,
                                "messages": [
                                    {
                                        "role": "user",
                                        "content": PROMPT_TEMPLATE.format(
                                            text=job["source"]["response_text"]
                                        ),
                                    }
                                ],
                                "max_tokens": max_tokens,
                                "return_token_ids": True,
                                "seed": seed,
                                "temperature": args.temperature,
                                "top_k": args.top_k,
                                "top_p": args.top_p,
                                "chat_template_kwargs": {"enable_thinking": False},
                            }
                            start_path = (
                                args.run_dir
                                / "request-starts"
                                / job["job_id"]
                                / f"{content_attempt:02d}.json"
                            )
                            if not start_path.exists():
                                atomic_write_exclusive(
                                    start_path,
                                    {
                                        "schema": "synthid-blind-rephrase-request-start/v1",
                                        "started_at": datetime.now(timezone.utc).isoformat(),
                                        "job_id": job["job_id"],
                                        "queue_index": job["queue_index"],
                                        "prompt_id": job["prompt_id"],
                                        "arm": job["arm"],
                                        "content_attempt": content_attempt,
                                        "seed": seed,
                                        "source_tokens": source_tokens,
                                        "max_tokens": max_tokens,
                                    },
                                )
                            response: httpx.Response | None = None
                            raw: Any = None
                            request_started = time.monotonic()
                            requested_at = datetime.now(timezone.utc).isoformat()
                            for transport_attempt in range(1, args.transport_attempts + 1):
                                try:
                                    response = await client.post(
                                        f"{args.base_url.rstrip('/')}/v1/chat/completions",
                                        json=request,
                                        headers={
                                            "Authorization": f"Bearer {args.api_key}"
                                        },
                                    )
                                    raw = response.json()
                                    if response.status_code >= 400:
                                        raise httpx.HTTPStatusError(
                                            f"HTTP {response.status_code}: {raw}",
                                            request=response.request,
                                            response=response,
                                        )
                                    _, token_ids, finish_reason, _ = validate_response(raw)
                                    break
                                except Exception as exc:
                                    status = (
                                        exc.response.status_code
                                        if isinstance(exc, httpx.HTTPStatusError)
                                        else None
                                    )
                                    atomic_write_exclusive(
                                        args.run_dir
                                        / "transport-errors"
                                        / job["job_id"]
                                        / f"{content_attempt:02d}-{transport_attempt:02d}.json",
                                        {
                                            "schema": "synthid-blind-rephrase-transport-error/v1",
                                            "at": datetime.now(timezone.utc).isoformat(),
                                            "job_id": job["job_id"],
                                            "content_attempt": content_attempt,
                                            "transport_attempt": transport_attempt,
                                            "status_code": status,
                                            "error_type": type(exc).__name__,
                                            "error": str(exc),
                                            "request": request,
                                            "response_body": (
                                                None if response is None else response.text
                                            ),
                                        },
                                    )
                                    transient = (
                                        status is None
                                        or status in {408, 409, 429}
                                        or (status is not None and status >= 500)
                                    )
                                    if not transient or transport_attempt == args.transport_attempts:
                                        raise
                                    await asyncio.sleep(min(30.0, 2.0 ** (transport_attempt - 1)))
                            length_acceptance = assess_length(
                                source_tokens,
                                len(token_ids),
                                finish_reason,
                                args.minimum_ratio,
                                args.maximum_ratio,
                                args.minimum_tokens,
                            )
                            attempt_record = {
                                "schema": "synthid-blind-rephrase-cohort-attempt/v1",
                                "job_id": job["job_id"],
                                "queue_index": job["queue_index"],
                                "prompt_id": job["prompt_id"],
                                "arm": job["arm"],
                                "content_attempt": content_attempt,
                                "seed": seed,
                                "requested_at": requested_at,
                                "completed_at": datetime.now(timezone.utc).isoformat(),
                                "elapsed_seconds": time.monotonic() - request_started,
                                "request": request,
                                "response": raw,
                                "response_headers": dict(response.headers),
                                "length_acceptance": length_acceptance,
                            }
                            atomic_write_exclusive(attempt_path, attempt_record)
                        attempts_seen += 1
                        counters["tokens"] += attempt_record["length_acceptance"][
                            "output_tokens"
                        ]
                        if attempt_record["length_acceptance"]["accepted"]:
                            selected = outcome_from_attempt(job, attempt_path, attempt_record)
                            break

                    if selected is None:
                        selected = {
                            "schema": "synthid-blind-rephrase-outcome/v1",
                            "completed_at": datetime.now(timezone.utc).isoformat(),
                            "job_id": job["job_id"],
                            "queue_index": job["queue_index"],
                            "cohort_index": job["cohort_index"],
                            "prompt_id": job["prompt_id"],
                            "arm": job["arm"],
                            "accepted": False,
                            "content_attempts": attempts_seen,
                            "source_projection_sha256": job[
                                "source_projection_sha256"
                            ],
                            "source_token_count": job["source"]["token_count"],
                            "failure_reason": "no length-valid response within content-attempt budget",
                        }
                    atomic_write_exclusive(outcome_path, selected)
                    async with progress_lock:
                        counters["completed"] += 1
                        counters["accepted" if selected["accepted"] else "rejected"] += 1
                        if (
                            counters["completed"] == 1
                            or counters["completed"] % args.progress_every == 0
                        ):
                            elapsed = time.monotonic() - started_at
                            print(
                                json.dumps(
                                    {
                                        **counters,
                                        "selected_jobs": len(incomplete),
                                        "elapsed_seconds": elapsed,
                                        "generated_tokens_per_second": counters[
                                            "tokens"
                                        ]
                                        / elapsed,
                                    }
                                ),
                                flush=True,
                            )
                finally:
                    queue.task_done()

        results = await asyncio.gather(
            *(worker() for _ in range(worker_count)), return_exceptions=True
        )
    errors = [result for result in results if isinstance(result, BaseException)]
    if errors:
        raise RuntimeError(
            f"{len(errors)} workers failed; first error: {errors[0]}"
        ) from errors[0]
    invocation = json.loads(invocation_path.read_text(encoding="utf-8"))
    invocation["completed_at"] = datetime.now(timezone.utc).isoformat()
    invocation["result"] = counters
    completed_path = invocation_path.with_name(f"{invocation_path.stem}.completed.json")
    atomic_write_exclusive(completed_path, invocation)
    print(f"completed selected queue: {counters}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--content-attempts", type=int, default=3)
    parser.add_argument("--transport-attempts", type=int, default=3)
    parser.add_argument("--minimum-ratio", type=float, default=0.9)
    parser.add_argument("--maximum-ratio", type=float, default=1.1)
    parser.add_argument("--minimum-tokens", type=int, default=200)
    parser.add_argument("--maximum-new-tokens", type=int, default=4800)
    parser.add_argument("--seed-salt", default="blind-rephrase-cohort-v1")
    parser.add_argument("--queue-seed", type=int, default=20260818)
    parser.add_argument("--max-in-flight", type=int, default=256)
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--read-timeout", type=float, default=7200.0)
    parser.add_argument("--progress-every", type=int, default=10)
    args = parser.parse_args()
    if not args.cohort_dir.is_dir():
        parser.error(f"cohort directory does not exist: {args.cohort_dir}")
    if args.content_attempts < 1 or args.transport_attempts < 1:
        parser.error("attempt counts must be positive")
    if not 0 < args.minimum_ratio <= 1 <= args.maximum_ratio:
        parser.error("length ratios must satisfy 0 < minimum <= 1 <= maximum")
    if args.minimum_tokens < 1 or args.maximum_new_tokens < args.minimum_tokens:
        parser.error("invalid token bounds")
    if args.max_in_flight < 1 or args.progress_every < 1:
        parser.error("max-in-flight and progress-every must be positive")
    if args.max_jobs is not None and args.max_jobs < 1:
        parser.error("max-jobs must be positive")
    if args.top_k < 1 or not 0 < args.temperature or not 0 < args.top_p <= 1:
        parser.error("invalid sampling parameters")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
