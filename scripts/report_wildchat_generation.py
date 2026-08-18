#!/usr/bin/env python3
"""Aggregate progress and generation-quality counters across WildChat shards."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from run_aime2026 import _validate_response
from run_wildchat_three_arm import RESPONSE_SCHEMA


SCHEMA = "synthid-wildchat-generation-progress/v1"


def build_report(run_dirs: list[Path], expected_rows: int) -> dict[str, Any]:
    if not run_dirs or len(run_dirs) != len(set(run_dirs)):
        raise ValueError("run directories must be non-empty and unique")
    counts: Counter[str] = Counter()
    token_counts: Counter[str] = Counter()
    cap_hits: Counter[str] = Counter()
    job_ids: set[str] = set()
    completion_times: list[str] = []
    by_run: dict[str, dict[str, Any]] = {}
    rows = 0
    for run_dir in run_dirs:
        if not (run_dir / "run.json").is_file():
            raise ValueError(f"missing run manifest: {run_dir / 'run.json'}")
        run_rows = 0
        run_tokens = 0
        run_caps = 0
        run_completion_times: list[str] = []
        for path in sorted((run_dir / "responses").glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("schema") != RESPONSE_SCHEMA:
                raise ValueError(f"unknown response schema: {path}")
            job = record.get("job")
            if not isinstance(job, dict) or not isinstance(job.get("job_id"), str):
                raise ValueError(f"malformed response job: {path}")
            if job["job_id"] in job_ids:
                raise ValueError(f"duplicate job ID: {job['job_id']}")
            job_ids.add(job["job_id"])
            response = record.get("response")
            _validate_response(response)
            choice = response["choices"][0]
            config = job["dataset_config"]
            split = f"{job['condition']}_{job['split']}"
            counts[f"config/{config}"] += 1
            counts[f"split/{split}"] += 1
            counts[f"config_split/{config}/{split}"] += 1
            tokens = response["usage"]["completion_tokens"]
            token_counts[config] += tokens
            run_tokens += tokens
            if choice.get("finish_reason") == "length":
                cap_hits[config] += 1
                run_caps += 1
            completed_at = record.get("completed_at")
            if isinstance(completed_at, str):
                completion_times.append(completed_at)
                run_completion_times.append(completed_at)
            run_rows += 1
            rows += 1
        by_run[str(run_dir)] = {
            "completed_rows": run_rows,
            "completion_tokens": run_tokens,
            "mean_completion_tokens": run_tokens / run_rows if run_rows else None,
            "cap_hits": run_caps,
            "first_completed_at": (
                min(run_completion_times) if run_completion_times else None
            ),
            "last_completed_at": (
                max(run_completion_times) if run_completion_times else None
            ),
        }
    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "expected_rows": expected_rows,
        "completed_rows": rows,
        "remaining_rows": expected_rows - rows,
        "completion_fraction": rows / expected_rows,
        "run_dirs": [str(path) for path in run_dirs],
        "by_run": by_run,
        "counts": dict(sorted(counts.items())),
        "completion_tokens": dict(sorted(token_counts.items())),
        "cap_hits": dict(sorted(cap_hits.items())),
        "first_completed_at": min(completion_times) if completion_times else None,
        "last_completed_at": max(completion_times) if completion_times else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, default=120_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.expected_rows < 1:
        parser.error("--expected-rows must be positive")
    report = build_report(args.run_dir, args.expected_rows)
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
