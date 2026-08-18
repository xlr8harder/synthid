#!/usr/bin/env python3
"""Create a paired base/SynthID IFBench comparison with bootstrap intervals."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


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


def _quantile(sorted_values: list[float], probability: float) -> float:
    index = round((len(sorted_values) - 1) * probability)
    return sorted_values[index]


def _paired_prompt_report(
    base: list[dict[str, Any]],
    synthid: list[dict[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    if len(base) != 300 or len(synthid) != 300:
        raise ValueError("paired comparison requires exactly 300 rows per arm")
    if [row["prompt"] for row in base] != [row["prompt"] for row in synthid]:
        raise ValueError("base and SynthID prompt order differs")
    outcomes = [
        (
            bool(base_row["follow_all_instructions"]),
            bool(synthid_row["follow_all_instructions"]),
        )
        for base_row, synthid_row in zip(base, synthid, strict=True)
    ]
    base_correct = sum(base_value for base_value, _ in outcomes)
    synthid_correct = sum(synthid_value for _, synthid_value in outcomes)
    deltas = [int(synthid_value) - int(base_value) for base_value, synthid_value in outcomes]
    rng = random.Random(seed)
    bootstrap = sorted(
        sum(deltas[rng.randrange(len(deltas))] for _ in deltas) / len(deltas)
        for _ in range(bootstrap_samples)
    )
    counts = {
        "both_fail": outcomes.count((False, False)),
        "base_fail_synthid_pass": outcomes.count((False, True)),
        "base_pass_synthid_fail": outcomes.count((True, False)),
        "both_pass": outcomes.count((True, True)),
    }
    return {
        "n": len(outcomes),
        "base": {"correct": base_correct, "accuracy": base_correct / len(outcomes)},
        "synthid": {
            "correct": synthid_correct,
            "accuracy": synthid_correct / len(outcomes),
        },
        "synthid_minus_base": {
            "accuracy_delta": (synthid_correct - base_correct) / len(outcomes),
            "paired_prompt_bootstrap_95_percentile_interval": [
                _quantile(bootstrap, 0.025),
                _quantile(bootstrap, 0.975),
            ],
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_seed": seed,
        },
        "paired_outcomes": counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260818)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")

    scores_root = args.run_dir / "reports" / "ifbench"
    modes: dict[str, Any] = {}
    for mode in ("strict", "loose"):
        base_path = scores_root / "base" / f"eval-results-{mode}.jsonl"
        synthid_path = scores_root / "synthid" / f"eval-results-{mode}.jsonl"
        modes[mode] = _paired_prompt_report(
            _read_jsonl(base_path),
            _read_jsonl(synthid_path),
            bootstrap_samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )

    base_report_path = scores_root / "base" / "report.json"
    synthid_report_path = scores_root / "synthid" / "report.json"
    base_report = json.loads(base_report_path.read_text(encoding="utf-8"))
    synthid_report = json.loads(synthid_report_path.read_text(encoding="utf-8"))
    script_path = Path(__file__).resolve()
    report = {
        "schema": "synthid-ifbench-paired-comparison/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "primary_metric": "loose prompt-level accuracy",
        "modes": modes,
        "generation": {
            "base": base_report["generation"],
            "synthid": synthid_report["generation"],
        },
        "inputs": {
            "base_report_sha256": _sha256(base_report_path),
            "synthid_report_sha256": _sha256(synthid_report_path),
        },
        "analysis_code": {
            "path": "compare_ifbench_arms.py",
            "sha256": _sha256(script_path),
        },
    }
    output_dir = scores_root / "paired-comparison"
    _atomic_text(
        output_dir / "compare_ifbench_arms.py",
        script_path.read_text(encoding="utf-8"),
    )
    _atomic_text(
        output_dir / "report.json",
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
