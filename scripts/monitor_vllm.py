#!/usr/bin/env python3
"""Persist raw vLLM Prometheus snapshots and print capacity signals."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SIGNALS = (
    "vllm:kv_cache_usage_perc",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:num_preemptions",
    "vllm:generation_tokens",
    "vllm:prompt_tokens",
)


def _parse(text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name_and_labels, separator, raw_value = line.rpartition(" ")
        if not separator:
            continue
        bare_name = name_and_labels.split("{", 1)[0]
        if any(
            bare_name == signal or bare_name == f"{signal}_total" for signal in SIGNALS
        ):
            try:
                value = float(raw_value)
            except ValueError:
                continue
            values[bare_name] = values.get(bare_name, 0.0) + value
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument(
        "--count", type=int, default=0, help="0 means run until interrupted"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    previous: dict[str, float] = {}
    previous_at: float | None = None
    sequence = 0
    while args.count == 0 or sequence < args.count:
        sampled_at = time.monotonic()
        stamp = datetime.now(timezone.utc)
        try:
            with urllib.request.urlopen(
                f"{args.base_url.rstrip('/')}/metrics", timeout=30
            ) as response:
                raw = response.read().decode()
        except OSError as error:
            payload = {
                "schema": "vllm-metrics-fetch-error/v1",
                "sampled_at": stamp.isoformat(),
                "error_type": type(error).__name__,
                "error": str(error),
            }
            stem = f"{stamp.strftime('%Y%m%dT%H%M%S.%fZ')}-{sequence:06d}"
            with (args.output_dir / f"{stem}.error.json").open(
                "x", encoding="utf-8"
            ) as handle:
                json.dump(payload, handle, sort_keys=True)
                handle.write("\n")
            print(json.dumps(payload, sort_keys=True), flush=True)
            sequence += 1
            if args.count == 0 or sequence < args.count:
                time.sleep(args.interval)
            continue
        parsed = _parse(raw)
        derived = {}
        if previous_at is not None:
            elapsed = sampled_at - previous_at
            for name, value in parsed.items():
                if ("tokens" in name or "preemptions" in name) and name in previous:
                    derived[f"{name}_per_second"] = (value - previous[name]) / elapsed
        payload = {
            "schema": "vllm-metrics-snapshot/v1",
            "sampled_at": stamp.isoformat(),
            "metrics": parsed,
            "rates": derived,
        }
        stem = f"{stamp.strftime('%Y%m%dT%H%M%S.%fZ')}-{sequence:06d}"
        with (args.output_dir / f"{stem}.prom").open("x", encoding="utf-8") as handle:
            handle.write(raw)
        with (args.output_dir / f"{stem}.json").open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.write("\n")
        print(json.dumps(payload, sort_keys=True), flush=True)
        previous = parsed
        previous_at = sampled_at
        sequence += 1
        if args.count == 0 or sequence < args.count:
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
