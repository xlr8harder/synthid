#!/usr/bin/env python3
"""Summarize throughput and scheduler behavior under mature KV pressure."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import uuid
from datetime import datetime
from pathlib import Path


def _find(metrics: dict[str, float], prefix: str) -> float | None:
    values = [
        value
        for name, value in metrics.items()
        if name == prefix or name == f"{prefix}_total"
    ]
    return sum(values) if values else None


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    with temporary.open("x", encoding="utf-8") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics_dir", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--min-duration", type=float, default=900)
    parser.add_argument("--kv-pressure-threshold", type=float, default=0.95)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    loaded_snapshots = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.metrics_dir.glob("*.json"))
    ]
    snapshots = [
        snapshot
        for snapshot in loaded_snapshots
        if isinstance(snapshot.get("metrics"), dict)
        and isinstance(snapshot.get("sampled_at"), str)
    ]
    scrape_errors = len(loaded_snapshots) - len(snapshots)
    if len(snapshots) < 2:
        raise SystemExit("need at least two metric snapshots")
    times = [datetime.fromisoformat(snapshot["sampled_at"]) for snapshot in snapshots]
    duration = (times[-1] - times[0]).total_seconds()
    kv = [
        value
        for snapshot in snapshots
        if (value := _find(snapshot["metrics"], "vllm:kv_cache_usage_perc")) is not None
    ]
    running = [
        value
        for snapshot in snapshots
        if (value := _find(snapshot["metrics"], "vllm:num_requests_running"))
        is not None
    ]
    waiting = [
        value
        for snapshot in snapshots
        if (value := _find(snapshot["metrics"], "vllm:num_requests_waiting"))
        is not None
    ]
    first_metrics = snapshots[0]["metrics"]
    last_metrics = snapshots[-1]["metrics"]
    generation_values = [
        _find(snapshot["metrics"], "vllm:generation_tokens") or 0
        for snapshot in snapshots
    ]
    generation_delta = generation_values[-1] - generation_values[0]
    active_indices = [
        index
        for index in range(1, len(generation_values))
        if generation_values[index] > generation_values[index - 1]
    ]
    if active_indices:
        active_start = active_indices[0] - 1
        active_end = active_indices[-1]
        active_duration = (times[active_end] - times[active_start]).total_seconds()
        active_generation_delta = (
            generation_values[active_end] - generation_values[active_start]
        )
    else:
        active_duration = 0.0
        active_generation_delta = 0.0
    preemption_delta = (_find(last_metrics, "vllm:num_preemptions") or 0) - (
        _find(first_metrics, "vllm:num_preemptions") or 0
    )
    max_kv = max(kv, default=None)
    capacity_exercised = max_kv is not None and max_kv >= args.kv_pressure_threshold
    pressure_indices = [
        index
        for index, snapshot in enumerate(snapshots)
        if (
            _find(snapshot["metrics"], "vllm:kv_cache_usage_perc") or 0
        )
        >= args.kv_pressure_threshold
    ]
    if len(pressure_indices) >= 2:
        pressure_start = pressure_indices[0]
        pressure_end = pressure_indices[-1]
        pressure_duration = (
            times[pressure_end] - times[pressure_start]
        ).total_seconds()
        pressure_generation_delta = (
            generation_values[pressure_end] - generation_values[pressure_start]
        )
        pressure_preemption_delta = (
            _find(
                snapshots[pressure_end]["metrics"], "vllm:num_preemptions"
            )
            or 0
        ) - (
            _find(
                snapshots[pressure_start]["metrics"], "vllm:num_preemptions"
            )
            or 0
        )
    else:
        pressure_duration = 0.0
        pressure_generation_delta = 0.0
        pressure_preemption_delta = 0.0
    result = {
        "schema": "vllm-tuning-summary/v1",
        "label": args.label,
        "metric_snapshots": len(snapshots),
        "metric_scrape_errors": scrape_errors,
        "duration_seconds": duration,
        "active_generation_seconds": active_duration,
        "generation_tokens": generation_delta,
        "generation_tokens_per_second": active_generation_delta / active_duration
        if active_duration > 0
        else None,
        "preemptions": preemption_delta,
        "preemptions_per_million_tokens": (
            preemption_delta * 1_000_000 / generation_delta
            if generation_delta > 0
            else None
        ),
        "kv_pressure_window": {
            "duration_seconds": pressure_duration,
            "generation_tokens": pressure_generation_delta,
            "generation_tokens_per_second": (
                pressure_generation_delta / pressure_duration
                if pressure_duration > 0
                else None
            ),
            "preemptions": pressure_preemption_delta,
            "preemptions_per_million_tokens": (
                pressure_preemption_delta * 1_000_000 / pressure_generation_delta
                if pressure_generation_delta > 0
                else None
            ),
        },
        "kv_cache_usage": {
            "max": max_kv,
            "median": statistics.median(kv) if kv else None,
        },
        "requests_running_max": max(running, default=None),
        "requests_waiting_max": max(waiting, default=None),
        "capacity_exercised": capacity_exercised,
        "soak_long_enough": duration >= args.min_duration,
        "interpretable_for_selection": (
            duration >= args.min_duration and capacity_exercised
        ),
        "warning": (
            None
            if capacity_exercised
            else "KV cache never reached the pressure threshold; apparent concurrency is not a steady-state capacity result."
        ),
    }
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        _atomic_text(args.output, rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
