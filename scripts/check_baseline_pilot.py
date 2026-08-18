#!/usr/bin/env python3
"""Fail-fast plausibility gate for the Qwen AIME baseline pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--min-n", type=int, default=120, help="K=4 across 30 problems")
    parser.add_argument("--accuracy-min", type=float, default=0.72)
    parser.add_argument("--accuracy-max", type=float, default=0.92)
    parser.add_argument("--mean-tokens-min", type=float, default=10000)
    parser.add_argument("--mean-tokens-max", type=float, default=35000)
    parser.add_argument("--max-parse-failure-rate", type=float, default=0.05)
    parser.add_argument("--max-length-finish-rate", type=float, default=0.02)
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    base = report["selected_arms"]["base"]
    failures = []
    if base["n"] < args.min_n:
        failures.append(f"only {base['n']} baseline responses; need {args.min_n}")
    if (
        base["accuracy"] is None
        or not args.accuracy_min <= base["accuracy"] <= args.accuracy_max
    ):
        failures.append(
            f"accuracy {base['accuracy']} outside [{args.accuracy_min}, {args.accuracy_max}]"
        )
    mean_tokens = base.get("completion_tokens", {}).get("mean")
    if (
        mean_tokens is None
        or not args.mean_tokens_min <= mean_tokens <= args.mean_tokens_max
    ):
        failures.append(
            f"mean tokens {mean_tokens} outside [{args.mean_tokens_min}, {args.mean_tokens_max}]"
        )
    n = max(base["n"], 1)
    if base.get("parse_failures", 0) / n > args.max_parse_failure_rate:
        failures.append(f"parse failure rate {base['parse_failures'] / n:.3f} too high")
    if base.get("length_finishes", 0) / n > args.max_length_finish_rate:
        failures.append(
            f"length finish rate {base['length_finishes'] / n:.3f} too high"
        )

    result = {
        "pass": not failures,
        "failures": failures,
        "reference": {
            "source": "MathArena public qwen/qwen3_4b_2507 outputs, 4 per problem",
            "accuracy": 0.825,
            "mean_completion_tokens": 21205.6,
            "note": "Bounds are investigation gates, not acceptance intervals.",
        },
        "observed": base,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
