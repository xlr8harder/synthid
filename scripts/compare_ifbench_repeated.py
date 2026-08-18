#!/usr/bin/env python3
"""Paired repeated-IFBench comparison and precommitted k=64 gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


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


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _interval(values: np.ndarray) -> list[float]:
    return [
        float(np.quantile(values, 0.025, method="nearest")),
        float(np.quantile(values, 0.975, method="nearest")),
    ]


def _bootstrap_intervals(
    deltas: np.ndarray, *, samples: int, seed: int, batch_size: int = 256
) -> tuple[list[float], list[float]]:
    """Return conditional-on-prompts and prompt-population intervals."""

    if deltas.shape[0] != 300 or deltas.ndim != 2:
        raise ValueError(f"expected a 300 x k delta matrix, got {deltas.shape}")
    prompt_count, k = deltas.shape
    rng = np.random.default_rng(seed)
    conditional = np.empty(samples, dtype=np.float64)
    prompt_population = np.empty(samples, dtype=np.float64)
    prompt_means = deltas.mean(axis=1)
    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        batch = stop - start
        within_indices = rng.integers(
            0, k, size=(batch, prompt_count, k), dtype=np.int16
        )
        resampled = np.take_along_axis(
            deltas[np.newaxis, :, :], within_indices, axis=2
        )
        conditional[start:stop] = resampled.mean(axis=(1, 2))
        prompt_indices = rng.integers(
            0, prompt_count, size=(batch, prompt_count), dtype=np.int16
        )
        prompt_population[start:stop] = prompt_means[prompt_indices].mean(axis=1)
    return _interval(conditional), _interval(prompt_population)


def _mode_report(
    *,
    root: Path,
    mode: str,
    k: int,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    base_matrix = np.empty((300, k), dtype=np.int8)
    synthid_matrix = np.empty((300, k), dtype=np.int8)
    for sample_index in range(k):
        arm_rows = {}
        for arm in ("base", "synthid"):
            path = (
                root
                / arm
                / f"eval-results-{mode}"
                / f"sample-{sample_index:05d}.jsonl"
            )
            rows = _read_jsonl(path)
            if len(rows) != 300:
                raise ValueError(f"expected 300 rows: {path}")
            if [row["ifbench_key"] for row in rows] != [str(i) for i in range(300)]:
                raise ValueError(f"IFBench key order differs: {path}")
            if any(row["sample_index"] != sample_index for row in rows):
                raise ValueError(f"sample index differs: {path}")
            arm_rows[arm] = rows
        if [row["prompt"] for row in arm_rows["base"]] != [
            row["prompt"] for row in arm_rows["synthid"]
        ]:
            raise ValueError(f"paired prompt order differs at sample {sample_index}")
        base_matrix[:, sample_index] = [
            row["follow_all_instructions"] for row in arm_rows["base"]
        ]
        synthid_matrix[:, sample_index] = [
            row["follow_all_instructions"] for row in arm_rows["synthid"]
        ]

    deltas = synthid_matrix - base_matrix
    conditional_interval, prompt_interval = _bootstrap_intervals(
        deltas, samples=bootstrap_samples, seed=seed
    )
    base_correct = int(base_matrix.sum())
    synthid_correct = int(synthid_matrix.sum())
    total = int(base_matrix.size)
    flat_base = base_matrix.ravel()
    flat_synthid = synthid_matrix.ravel()
    outcomes = {
        "both_fail": int(((flat_base == 0) & (flat_synthid == 0)).sum()),
        "base_fail_synthid_pass": int(
            ((flat_base == 0) & (flat_synthid == 1)).sum()
        ),
        "base_pass_synthid_fail": int(
            ((flat_base == 1) & (flat_synthid == 0)).sum()
        ),
        "both_pass": int(((flat_base == 1) & (flat_synthid == 1)).sum()),
    }
    return {
        "cells": total,
        "prompts": 300,
        "k": k,
        "base": {"correct": base_correct, "accuracy": base_correct / total},
        "synthid": {
            "correct": synthid_correct,
            "accuracy": synthid_correct / total,
        },
        "synthid_minus_base": {
            "accuracy_delta": (synthid_correct - base_correct) / total,
            "conditional_on_fixed_prompts_stratified_bootstrap_95_interval": (
                conditional_interval
            ),
            "prompt_population_cluster_bootstrap_95_interval": prompt_interval,
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_seed": seed,
        },
        "paired_outcomes": outcomes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260818)
    parser.add_argument("--equivalence-margin", type=float, default=0.01)
    args = parser.parse_args()
    if args.k < 1 or args.bootstrap_samples < 1 or args.equivalence_margin <= 0:
        parser.error("k, bootstrap-samples, and equivalence-margin must be positive")

    root = args.run_dir / "reports" / f"ifbench-k{args.k:04d}"
    modes = {
        mode: _mode_report(
            root=root,
            mode=mode,
            k=args.k,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )
        for mode in ("strict", "loose")
    }
    lower, upper = modes["loose"]["synthid_minus_base"][
        "conditional_on_fixed_prompts_stratified_bootstrap_95_interval"
    ]
    decision_applicable = args.k >= 16
    equivalent = lower >= -args.equivalence_margin and upper <= args.equivalence_margin
    gate = {
        "precommitted_primary_metric": "loose prompt-level accuracy",
        "interval": "conditional-on-fixed-prompts stratified paired bootstrap 95%",
        "equivalence_margin": [-args.equivalence_margin, args.equivalence_margin],
        "decision_applicable": decision_applicable,
        "interval_contained_in_equivalence_band": equivalent,
        "continue_to_k64": (
            not equivalent and 16 <= args.k < 64 if decision_applicable else None
        ),
        "rule": (
            "At k=16, continue to k=64 iff the primary interval is not wholly "
            "contained in the +/-1 percentage-point equivalence band."
        ),
    }
    base_report_path = root / "base" / "report.json"
    synthid_report_path = root / "synthid" / "report.json"
    script_path = Path(__file__).resolve()
    report = {
        "schema": "synthid-ifbench-repeated-paired-comparison/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "k": args.k,
        "primary_metric": "loose prompt-level accuracy",
        "modes": modes,
        "decision_gate": gate,
        "generation": {
            "base": json.loads(base_report_path.read_text())["generation"],
            "synthid": json.loads(synthid_report_path.read_text())["generation"],
        },
        "inputs": {
            "base_report_sha256": _sha256(base_report_path),
            "synthid_report_sha256": _sha256(synthid_report_path),
        },
        "analysis_code": {
            "path": "compare_ifbench_repeated.py",
            "sha256": _sha256(script_path),
        },
    }
    output_dir = root / "paired-comparison"
    _atomic_text(output_dir / "compare_ifbench_repeated.py", script_path.read_text())
    _atomic_text(
        output_dir / "report.json",
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
