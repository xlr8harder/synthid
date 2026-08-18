#!/usr/bin/env python3
"""Audit an AIME generation run and terminate its exact Prime pod.

The guard treats a vanished client as terminal: once no more responses can be
saved locally, keeping the paid inference server alive cannot advance the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from summarize_run import build_report

ARMS = ("base", "synthid")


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


def expected_jobs(enqueue_k: int) -> dict[str, dict[str, Any]]:
    expected: dict[str, dict[str, Any]] = {}
    for problem_id in range(1, 31):
        for sample_index in range(enqueue_k):
            for arm in ARMS:
                job_id = f"p{problem_id:02d}-s{sample_index:05d}-{arm}"
                expected[f"{job_id}.json"] = {
                    "job_id": job_id,
                    "problem_id": problem_id,
                    "sample_index": sample_index,
                    "arm": arm,
                }
    return expected


def audit(
    *,
    run_dir: Path,
    expected: dict[str, dict[str, Any]],
) -> dict[str, int]:
    responses_dir = run_dir / "responses"
    actual = {path.name for path in responses_dir.glob("*.json")}
    missing = sorted(set(expected) - actual)
    unexpected = sorted(actual - set(expected))
    if missing or unexpected:
        raise RuntimeError(
            f"response filenames differ: missing={missing[:5]} "
            f"unexpected={unexpected[:5]}"
        )

    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("schema") != "synthid-aime-run/v1":
        raise RuntimeError("unknown run manifest schema")
    configuration = run.get("configuration")
    if not isinstance(configuration, dict):
        raise RuntimeError("run manifest lacks configuration")
    expected_configs = {
        "base": configuration.get("base_sampling"),
        "synthid": configuration.get("watermark"),
    }
    paired_seeds: dict[tuple[int, int], dict[str, int]] = {}
    finish_counts: dict[str, int] = {}

    for name, identity in sorted(expected.items()):
        record = json.loads((responses_dir / name).read_text(encoding="utf-8"))
        if record.get("schema") != "synthid-aime-response/v1":
            raise RuntimeError(f"unexpected response schema: {name}")
        job = record.get("job")
        if not isinstance(job, dict):
            raise RuntimeError(f"missing job projection: {name}")
        for field, value in identity.items():
            if job.get(field) != value:
                raise RuntimeError(f"job field {field} differs: {name}")
        seed = job.get("seed")
        if not isinstance(seed, int):
            raise RuntimeError(f"missing integer request seed: {name}")
        pair = paired_seeds.setdefault(
            (identity["problem_id"], identity["sample_index"]), {}
        )
        pair[identity["arm"]] = seed

        request = record.get("request")
        if not isinstance(request, dict):
            raise RuntimeError(f"missing request: {name}")
        neutral = {
            "temperature": request.get("temperature"),
            "top_k": request.get("top_k"),
            "top_p": request.get("top_p"),
        }
        if neutral != {"temperature": 1.0, "top_k": 0, "top_p": 1.0}:
            raise RuntimeError(f"non-neutral transport sampler: {name}: {neutral}")
        xargs = request.get("vllm_xargs")
        if not isinstance(xargs, dict) or not isinstance(xargs.get("synthid"), str):
            raise RuntimeError(f"missing SynthID plugin payload: {name}")
        plugin_config = json.loads(xargs["synthid"])
        if plugin_config != expected_configs[identity["arm"]]:
            raise RuntimeError(f"plugin configuration differs: {name}")

        response = record.get("response")
        if not isinstance(response, dict):
            raise RuntimeError(f"missing response: {name}")
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise RuntimeError(f"invalid choices: {name}")
        choice = choices[0]
        message = choice.get("message")
        token_ids = choice.get("token_ids")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise RuntimeError(f"missing response text: {name}")
        if not isinstance(token_ids, list) or not all(
            isinstance(token_id, int) for token_id in token_ids
        ):
            raise RuntimeError(f"missing response token IDs: {name}")
        completion_tokens = response.get("usage", {}).get("completion_tokens")
        if completion_tokens != len(token_ids):
            raise RuntimeError(f"completion token count differs: {name}")
        finish_reason = choice.get("finish_reason")
        if finish_reason not in {"stop", "length"}:
            raise RuntimeError(f"unexpected finish reason {finish_reason!r}: {name}")
        finish_counts[finish_reason] = finish_counts.get(finish_reason, 0) + 1

    for pair_id, seeds in paired_seeds.items():
        if set(seeds) != set(ARMS) or seeds["base"] != seeds["synthid"]:
            raise RuntimeError(f"request seeds are not paired: {pair_id}: {seeds}")
    return finish_counts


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


def tmux_session_exists(name: str) -> bool:
    return (
        subprocess.run(
            ["tmux", "has-session", "-t", f"={name}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
        == 0
    )


def stop_tmux_session(name: str, events: Path) -> None:
    if not tmux_session_exists(name):
        return
    subprocess.run(["tmux", "kill-session", "-t", f"={name}"], check=True)
    emit(events, "tmux_session_stopped", session=name)


def capture_guard(run_dir: Path) -> str:
    source = Path(__file__).resolve()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = run_dir / "provenance" / "guard-aime-run.py"
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
            raise RuntimeError("immutable guard snapshot differs")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    return digest


def write_final_report(*, run_dir: Path, problems: Path) -> None:
    destination = run_dir / "reports" / "final-score.json"
    report = build_report(problems, run_dir)
    rendered = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        handle.write(rendered)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--problems", type=Path, required=True)
    parser.add_argument("--enqueue-k", type=int, required=True)
    parser.add_argument("--client-session", required=True)
    parser.add_argument("--metrics-session", required=True)
    parser.add_argument("--scores-session", required=True)
    parser.add_argument("--pod-id", required=True)
    parser.add_argument("--pod-name", required=True)
    parser.add_argument("--pod-gpu", required=True)
    parser.add_argument("--poll-seconds", type=float, default=15)
    args = parser.parse_args()
    if args.enqueue_k < 1:
        parser.error("--enqueue-k must be >= 1")

    events = args.run_dir / "provenance" / "completion-monitor.jsonl"
    expected = expected_jobs(args.enqueue_k)
    guard_sha256 = capture_guard(args.run_dir)
    emit(
        events,
        "monitor_started",
        target=len(expected),
        pod_id=args.pod_id,
        guard_sha256=guard_sha256,
    )
    last_count = -1
    while True:
        count = sum(1 for _ in (args.run_dir / "responses").glob("*.json"))
        if count != last_count:
            emit(events, "progress", responses=count)
            last_count = count
        if count > len(expected):
            raise RuntimeError(
                f"response count exceeded target: {count}>{len(expected)}"
            )
        if count == len(expected):
            finish_counts = audit(run_dir=args.run_dir, expected=expected)
            emit(events, "audit_passed", responses=count, finish_counts=finish_counts)
            write_final_report(run_dir=args.run_dir, problems=args.problems)
            emit(
                events,
                "final_score_written",
                report_path="reports/final-score.json",
            )
            stop_tmux_session(args.metrics_session, events)
            stop_tmux_session(args.scores_session, events)
            stop_exact_pod(
                pod_id=args.pod_id,
                pod_name=args.pod_name,
                pod_gpu=args.pod_gpu,
                events=events,
            )
            emit(events, "monitor_completed")
            return
        if not tmux_session_exists(args.client_session):
            raise RuntimeError(
                f"client session ended with incomplete run: {count}/{len(expected)}"
            )
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        argv = sys.argv
        if "--run-dir" not in argv:
            raise
        run_dir = Path(argv[argv.index("--run-dir") + 1])
        events = run_dir / "provenance" / "completion-monitor.jsonl"
        emit(events, "monitor_failed", error=repr(error))
        if all(flag in argv for flag in ("--pod-id", "--pod-name", "--pod-gpu")):
            try:
                stop_exact_pod(
                    pod_id=argv[argv.index("--pod-id") + 1],
                    pod_name=argv[argv.index("--pod-name") + 1],
                    pod_gpu=argv[argv.index("--pod-gpu") + 1],
                    events=events,
                )
            except Exception as shutdown_error:  # noqa: BLE001 - preserve root failure
                emit(events, "emergency_shutdown_failed", error=repr(shutdown_error))
        raise
