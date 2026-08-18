#!/usr/bin/env python3
"""Rebuild detector evaluation cohorts from saved per-response scores."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path
from typing import Any

from train_synthid_detector import _evaluate, _thresholds


def rebuild(report_path: Path, scores_path: Path) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in scores_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    cohorts = {
        "paired_train": lambda row: row["condition"] == "paired"
        and row["split"] == "train",
        "paired_validation": lambda row: row["condition"] == "paired"
        and row["split"] == "validation",
        "paired_test": lambda row: row["condition"] == "paired"
        and row["split"] == "test",
        "unpaired_train": lambda row: row["condition"] == "unpaired"
        and row["split"] == "train",
        "unpaired_validation": lambda row: row["condition"] == "unpaired"
        and row["split"] == "validation",
        "unpaired_test": lambda row: row["condition"] == "unpaired"
        and row["split"] == "test",
        "unpaired_all": lambda row: row["condition"] == "unpaired",
    }
    evaluation = {}
    for prefix in report["evaluation"]:
        scored = [row for row in rows if prefix in row["scores"]]
        validation_base = [
            row["scores"][prefix]
            for row in scored
            if row["condition"] == "paired"
            and row["split"] == "validation"
            and row["arm"] == "base_filter"
        ]
        thresholds = _thresholds(validation_base)
        evaluation[prefix] = {}
        for cohort, selector in cohorts.items():
            selected = [row for row in scored if selector(row)]
            evaluation[prefix][cohort] = _evaluate(
                [row["scores"][prefix] for row in selected],
                [int(row["arm"] == "sparse_support") for row in selected],
                thresholds,
            )
    report["evaluation"] = evaluation
    report["evaluation_cohorts"] = {
        "threshold_source": "paired_validation base_filter",
        "unpaired_test_is_split_specific": True,
        "unpaired_all_is_all_unpaired_splits": True,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError(f"output already exists: {args.output}")
    report = rebuild(args.report, args.scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.parent / f".{args.output.name}.{uuid.uuid4().hex}.tmp"
    with temporary.open("xb") as handle:
        handle.write((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())
    os.link(temporary, args.output)
    temporary.unlink()
    print(args.output)


if __name__ == "__main__":
    main()
