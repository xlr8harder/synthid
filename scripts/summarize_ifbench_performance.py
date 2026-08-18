#!/usr/bin/env python3
"""Summarize full-queue client throughput for each IFBench arm."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    with temporary.open("x", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _arm_report(run_dir: Path, arm: str) -> dict[str, Any]:
    invocations = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (run_dir / "invocations").glob("*.json")
    ]
    full = [
        item
        for item in invocations
        if item["execution"]["arms"] == [arm]
        and item["execution"]["max_jobs"] is None
    ]
    if len(full) != 1:
        raise ValueError(f"expected one full-queue {arm} invocation, got {len(full)}")
    invocation = full[0]
    start = datetime.fromisoformat(invocation["started_at"])
    records = []
    for path in (run_dir / "responses").glob(f"ifb-*-{arm}.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        requested = datetime.fromisoformat(record["requested_at"])
        if requested >= start:
            records.append(record)
    if not records:
        raise ValueError(f"full-queue {arm} invocation has no responses")
    end = max(datetime.fromisoformat(record["completed_at"]) for record in records)
    duration = (end - start).total_seconds()
    tokens = sum(record["response"]["usage"]["completion_tokens"] for record in records)
    return {
        "responses_generated": len(records),
        "preexisting_responses": 300 - len(records),
        "started_at": start.isoformat(),
        "last_response_completed_at": end.isoformat(),
        "wall_seconds": duration,
        "completion_tokens": tokens,
        "completion_tokens_per_wall_second": tokens / duration,
        "max_in_flight": invocation["execution"]["max_in_flight"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    arms = {arm: _arm_report(args.run_dir, arm) for arm in ("base", "synthid")}
    base_rate = arms["base"]["completion_tokens_per_wall_second"]
    synthid_rate = arms["synthid"]["completion_tokens_per_wall_second"]
    script_path = Path(__file__).resolve()
    report = {
        "schema": "synthid-ifbench-client-performance/v1",
        "arms": arms,
        "synthid_vs_base": {
            "tokens_per_second_ratio": synthid_rate / base_rate,
            "observed_throughput_change_fraction": synthid_rate / base_rate - 1,
            "caveat": (
                "This is an end-to-end arm comparison, not a controlled sampler "
                "microbenchmark: generated lengths and long-tail composition differ."
            ),
        },
        "analysis_code": {
            "path": "summarize_ifbench_performance.py",
            "sha256": _sha256(script_path),
        },
    }
    output_dir = args.run_dir / "reports" / "performance"
    _atomic_text(
        output_dir / "summarize_ifbench_performance.py",
        script_path.read_text(encoding="utf-8"),
    )
    _atomic_text(
        output_dir / "client-arm-throughput.json",
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
