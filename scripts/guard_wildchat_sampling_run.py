#!/usr/bin/env python3
"""Audit a matched two-arm sampling run and terminate its exact Prime pod."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DATASET_CONFIGS = {
    "qwen_unwatermarked",
    "qwen_synthid_key_a",
    "qwen_synthid_key_b",
}


def emit(path: Path, event: str, **fields: object) -> None:
    record = {
        "at": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    rendered = json.dumps(record, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(rendered + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(rendered, flush=True)


def expected_jobs(
    path: Path,
    *,
    conditions: set[str],
    dataset_configs: set[str],
    shard_count: int,
    shard_index: int,
) -> dict[str, dict[str, Any]]:
    expected: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if (
                row["condition"] in conditions
                and row["dataset_config"] in dataset_configs
                and row["queue_unit"] % shard_count == shard_index
            ):
                expected[f"{row['queue_index']:05d}.json"] = row
    return expected


def contains_private_keys(value: object) -> bool:
    if isinstance(value, dict):
        return "keys" in value or any(contains_private_keys(item) for item in value.values())
    if isinstance(value, list):
        return any(contains_private_keys(item) for item in value)
    return False


def audit(
    *,
    responses_dir: Path,
    expected: dict[str, dict[str, Any]],
    temperature: float,
    top_k: int,
    top_p: float,
) -> None:
    actual = {path.name for path in responses_dir.glob("*.json")}
    missing = sorted(set(expected) - actual)
    unexpected = sorted(actual - set(expected))
    if missing or unexpected:
        raise RuntimeError(
            f"response filenames differ: missing={missing[:5]} unexpected={unexpected[:5]}"
        )

    for name, job in sorted(expected.items()):
        record = json.loads((responses_dir / name).read_text(encoding="utf-8"))
        if record.get("schema") != "synthid-wildchat-response/v2":
            raise RuntimeError(f"unexpected response schema: {name}")
        saved_job = record.get("job")
        if not isinstance(saved_job, dict):
            raise RuntimeError(f"missing job projection: {name}")
        for field in (
            "job_id",
            "prompt_id",
            "condition",
            "split",
            "dataset_config",
            "watermark_key_id",
            "synthid_mode",
            "sampling_seed",
            "queue_index",
            "queue_unit",
        ):
            if saved_job.get(field) != job[field]:
                raise RuntimeError(f"job field {field} differs: {name}")

        projection = record.get("request_projection")
        if not isinstance(projection, dict) or contains_private_keys(projection):
            raise RuntimeError(f"invalid or private request projection: {name}")
        sampling = projection.get("sampling", {})
        public = sampling.get("public_synthid_config", {})
        implementation = (
            "base_filter"
            if job["dataset_config"] == "qwen_unwatermarked"
            else "sparse_support"
        )
        observed = {
            "temperature": public.get("temperature"),
            "top_k": public.get("top_k"),
            "top_p": public.get("top_p"),
            "implementation": public.get("implementation"),
            "key_depth": public.get("key_depth"),
        }
        expected_public = {
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "implementation": implementation,
            "key_depth": 30,
        }
        if observed != expected_public:
            raise RuntimeError(f"sampling projection differs: {name}")
        if sampling.get("transport") != {
            "temperature": 1.0,
            "top_k": 0,
            "top_p": 1.0,
            "min_p": 0.0,
            "plugin_owns_sampling_filters": True,
        }:
            raise RuntimeError(f"transport projection differs: {name}")

        response = record.get("response", {})
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise RuntimeError(f"invalid choices: {name}")
        message = choices[0].get("message", {})
        token_ids = choices[0].get("token_ids")
        if not isinstance(message.get("content"), str) or not isinstance(token_ids, list):
            raise RuntimeError(f"missing saved response data: {name}")
        completion_tokens = response.get("usage", {}).get("completion_tokens")
        if completion_tokens != len(token_ids):
            raise RuntimeError(f"completion token count differs: {name}")


def prime(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PRIME_DISABLE_VERSION_CHECK"] = "1"
    return subprocess.run(
        ["prime", "--plain", *args],
        text=True,
        capture_output=True,
        check=check,
        env=env,
    )


def listed_pods() -> list[dict[str, Any]]:
    result = prime("pods", "list", "--output", "json")
    payload = json.loads(result.stdout)
    pods = payload.get("pods")
    if not isinstance(pods, list):
        raise RuntimeError("Prime pod list has an unexpected schema")
    return pods


def stop_exact_pod(*, pod_id: str, pod_name: str, pod_gpu: str, events: Path) -> None:
    status = prime("pods", "status", pod_id, check=False)
    if status.returncode != 0:
        if not any(pod.get("id") == pod_id for pod in listed_pods()):
            emit(events, "pod_already_absent", pod_id=pod_id)
            return
        raise RuntimeError(f"could not resolve pod: {status.stderr.strip()}")
    name = re.search(r"(?m)^Name\s+(\S+)\s*$", status.stdout)
    gpu = re.search(r"(?m)^GPU\s+(.+?)\s*$", status.stdout)
    state = re.search(r"(?m)^Status\s+(\S+)\s*$", status.stdout)
    resolved = {
        "name": name.group(1) if name else None,
        "gpu": gpu.group(1) if gpu else None,
        "status": state.group(1) if state else None,
    }
    expected = {"name": pod_name, "gpu": pod_gpu, "status": "ACTIVE"}
    if resolved != expected:
        raise RuntimeError(f"refusing unexpected pod identity or state: {resolved}")
    emit(events, "pod_termination_started", pod_id=pod_id, **resolved)
    result = prime("pods", "terminate", pod_id, "-y")
    emit(events, "pod_termination_returned", stdout=result.stdout.strip())
    deadline = time.monotonic() + 180
    while any(pod.get("id") == pod_id for pod in listed_pods()):
        if time.monotonic() >= deadline:
            raise RuntimeError("pod remained listed after termination")
        time.sleep(2)
    emit(events, "pod_absence_verified", pod_id=pod_id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--top-p", type=float, required=True)
    parser.add_argument("--pod-id", required=True)
    parser.add_argument("--pod-name", required=True)
    parser.add_argument("--pod-gpu", required=True)
    parser.add_argument(
        "--condition",
        action="append",
        choices=("matched", "unmatched"),
    )
    parser.add_argument(
        "--dataset-config",
        action="append",
        choices=sorted(DATASET_CONFIGS),
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--expected-target", type=int, default=4_000)
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="validate a complete selection without terminating its shared pod",
    )
    args = parser.parse_args()
    if args.shard_count < 1:
        parser.error("--shard-count must be >= 1")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must satisfy 0 <= index < shard count")
    if args.expected_target < 1:
        parser.error("--expected-target must be >= 1")

    events = args.run_dir / "provenance" / "completion-monitor.jsonl"
    expected = expected_jobs(
        args.jobs,
        conditions=set(args.condition or ("matched",)),
        dataset_configs=set(
            args.dataset_config
            or ("qwen_unwatermarked", "qwen_synthid_key_a")
        ),
        shard_count=args.shard_count,
        shard_index=args.shard_index,
    )
    target = len(expected)
    if target != args.expected_target:
        raise RuntimeError(
            f"expected selection has {target} jobs, not {args.expected_target}"
        )
    emit(events, "monitor_started", target=target, pod_id=args.pod_id)
    last_count = -1
    while True:
        count = sum(1 for _ in (args.run_dir / "responses").glob("*.json"))
        if count != last_count:
            emit(events, "progress", responses=count)
            last_count = count
        if count > target:
            raise RuntimeError(f"response count exceeded target: {count}>{target}")
        if count == target:
            audit(
                responses_dir=args.run_dir / "responses",
                expected=expected,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            )
            emit(events, "audit_passed", responses=count)
            if args.audit_only:
                emit(events, "monitor_completed", pod_termination_skipped=True)
                return
            stop_exact_pod(
                pod_id=args.pod_id,
                pod_name=args.pod_name,
                pod_gpu=args.pod_gpu,
                events=events,
            )
            emit(events, "monitor_completed")
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        run_dir = Path(__import__("sys").argv[__import__("sys").argv.index("--run-dir") + 1])
        emit(run_dir / "provenance" / "completion-monitor.jsonl", "monitor_failed", error=repr(error))
        raise
