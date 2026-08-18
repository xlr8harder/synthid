#!/usr/bin/env python3
"""Render a compact, detector-centric view of a saved detector-grid report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

INPUT_SCHEMA = "synthid-detector-grid-report/v1"
OUTPUT_SCHEMA = "synthid-detector-summary-grid/v1"
PAIR_SUFFIX = re.compile(r"-(?:matched|unmatched)$")


def _default_groups(cohort_names: list[str]) -> dict[str, list[str]]:
    """Collapse matched/unmatched variants while preserving source order."""
    groups: dict[str, list[str]] = {}
    for cohort_name in cohort_names:
        group_name = PAIR_SUFFIX.sub("", cohort_name)
        groups.setdefault(group_name, []).append(cohort_name)
    return groups


def _aggregate(
    cohorts: dict[str, dict[str, Any]],
    cohort_names: list[str],
    target_fpr: str,
) -> tuple[float, int]:
    detected = 0.0
    eligible = 0
    for cohort_name in cohort_names:
        cohort = cohorts[cohort_name]
        count = cohort["test_rows"]
        rate = cohort["positive_call_rate"][target_fpr]
        if not isinstance(count, int) or count < 1:
            raise ValueError(f"invalid eligible row count for {cohort_name!r}: {count}")
        if not isinstance(rate, (int, float)) or not 0 <= rate <= 1:
            raise ValueError(f"invalid positive-call rate for {cohort_name!r}: {rate}")
        detected += rate * count
        eligible += count
    return detected / eligible, eligible


def build_summary(
    report: dict[str, Any],
    *,
    prefix_tokens: int,
    target_fpr: str,
) -> dict[str, Any]:
    if report.get("schema") != INPUT_SCHEMA:
        raise ValueError(f"unexpected detector-grid schema: {report.get('schema')!r}")
    spec = report.get("spec")
    detectors = report.get("detectors")
    if not isinstance(spec, dict) or not isinstance(spec.get("cohorts"), dict):
        raise ValueError("detector-grid report is missing cohort declarations")
    if not isinstance(detectors, dict) or not detectors:
        raise ValueError("detector-grid report is missing detectors")

    cohort_names = list(spec["cohorts"])
    groups = _default_groups(cohort_names)
    rows = []
    score_name = str(prefix_tokens)
    for detector_name, detector in detectors.items():
        operating_points = detector.get("operating_points", {})
        if score_name not in operating_points:
            raise ValueError(
                f"detector {detector_name!r} has no {prefix_tokens}-token result"
            )
        operating_point = operating_points[score_name]
        thresholds = operating_point.get("thresholds", {})
        if target_fpr not in thresholds:
            raise ValueError(
                f"detector {detector_name!r} has no target FPR {target_fpr}"
            )
        cohorts = operating_point.get("cohorts", {})
        if set(cohorts) != set(cohort_names):
            raise ValueError(
                f"detector {detector_name!r} cohort set differs from the grid spec"
            )

        positive_cohorts = detector.get("positive_cohorts")
        if not isinstance(positive_cohorts, list) or not positive_cohorts:
            raise ValueError(f"detector {detector_name!r} has no positive cohorts")
        positive_set = set(positive_cohorts)
        if not positive_set <= set(cohort_names):
            raise ValueError(f"detector {detector_name!r} has unknown positive cohorts")
        if detector.get("training_positive") not in positive_set:
            raise ValueError(
                f"detector {detector_name!r} training positive is not positive"
            )

        true_detection_rate, positive_rows = _aggregate(
            cohorts, positive_cohorts, target_fpr
        )
        false_positive_rates: dict[str, dict[str, Any] | None] = {}
        for group_name, group_cohorts in groups.items():
            group_roles = {cohorts[name]["role"] for name in group_cohorts}
            if len(group_roles) != 1:
                raise ValueError(
                    f"detector {detector_name!r} group {group_name!r} mixes roles"
                )
            role = next(iter(group_roles))
            group_is_positive = set(group_cohorts) <= positive_set
            if role == "watermarked_positive" and not group_is_positive:
                raise ValueError(
                    f"detector {detector_name!r} has inconsistent positive roles"
                )
            if group_is_positive:
                false_positive_rates[group_name] = None
                continue
            rate, eligible_rows = _aggregate(cohorts, group_cohorts, target_fpr)
            false_positive_rates[group_name] = {
                "rate": rate,
                "eligible_rows": eligible_rows,
                "cohorts": group_cohorts,
            }

        rows.append(
            {
                "detector": detector_name,
                "positive_training_set": detector["training_positive"],
                "negative_training_set": detector["training_negative"],
                "threshold": thresholds[target_fpr],
                "false_negative_rate": {
                    "rate": 1.0 - true_detection_rate,
                    "eligible_rows": positive_rows,
                    "cohorts": positive_cohorts,
                },
                "false_positive_rates": false_positive_rates,
            }
        )

    rows.sort(
        key=lambda row: (
            row["positive_training_set"],
            row["negative_training_set"],
            row["detector"],
        )
    )
    return {
        "schema": OUTPUT_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prefix_tokens": prefix_tokens,
        "validation_target_fpr": float(target_fpr),
        "decision_rule": "score > threshold",
        "grouping_rule": "matched and unmatched suffix variants are pooled",
        "cohort_groups": groups,
        "rows": rows,
    }


def _format_cell(value: dict[str, Any] | None) -> str:
    if value is None:
        return "-"
    return f"{value['rate']:.3%} (n={value['eligible_rows']:,})"


def _write_outputs(output_dir: Path, summary: dict[str, Any]) -> None:
    groups = list(summary["cohort_groups"])
    csv_fields = [
        "detector",
        "positive_training_set",
        "negative_training_set",
        "prefix_tokens",
        "validation_target_fpr",
        "threshold",
        "positive_test_cohorts",
        "false_negative_rate",
        "false_negative_eligible_rows",
    ]
    for group_name in groups:
        csv_fields.extend(
            [
                f"{group_name}_false_positive_rate",
                f"{group_name}_eligible_rows",
            ]
        )

    with (output_dir / "detector-summary-grid.csv").open(
        "x", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in summary["rows"]:
            false_negative = row["false_negative_rate"]
            flat = {
                "detector": row["detector"],
                "positive_training_set": row["positive_training_set"],
                "negative_training_set": row["negative_training_set"],
                "prefix_tokens": summary["prefix_tokens"],
                "validation_target_fpr": summary["validation_target_fpr"],
                "threshold": row["threshold"],
                "positive_test_cohorts": ";".join(false_negative["cohorts"]),
                "false_negative_rate": false_negative["rate"],
                "false_negative_eligible_rows": false_negative["eligible_rows"],
            }
            for group_name, result in row["false_positive_rates"].items():
                flat[f"{group_name}_false_positive_rate"] = (
                    "" if result is None else result["rate"]
                )
                flat[f"{group_name}_eligible_rows"] = (
                    "" if result is None else result["eligible_rows"]
                )
            writer.writerow(flat)

    headers = [
        "Detector",
        "Positive train",
        "Negative train",
        "FNR: same-key test",
        *[f"FPR: {group_name}" for group_name in groups],
    ]
    lines = [
        f"# Detector summary at {summary['prefix_tokens']} tokens",
        "",
        (
            "Thresholds are calibrated independently for each detector at "
            f"{summary['validation_target_fpr']:.1%} FPR on its negative validation "
            "split. Matched and unmatched test cohorts are pooled."
        ),
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---", "---", "---"] + ["---:"] * (len(headers) - 3)) + "|",
    ]
    for row in summary["rows"]:
        cells = [
            f"`{row['detector']}`",
            f"`{row['positive_training_set']}`",
            f"`{row['negative_training_set']}`",
            _format_cell(row["false_negative_rate"]),
            *[
                _format_cell(row["false_positive_rates"][group_name])
                for group_name in groups
            ],
        ]
        lines.append("| " + " | ".join(cells) + " |")
    (output_dir / "detector-summary-grid.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    (output_dir / "report.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def render(
    report_path: Path,
    output_dir: Path,
    *,
    prefix_tokens: int,
    target_fpr: str,
) -> dict[str, Any]:
    if output_dir.exists():
        raise ValueError(f"output directory already exists: {output_dir}")
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    summary = build_summary(report, prefix_tokens=prefix_tokens, target_fpr=target_fpr)
    summary["source_report"] = {
        "path": str(report_path),
        "sha256": hashlib.sha256(report_bytes).hexdigest(),
    }
    temporary = output_dir.parent / f".{output_dir.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir(parents=True)
    _write_outputs(temporary, summary)
    os.rename(temporary, output_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix-tokens", type=int, default=200)
    parser.add_argument(
        "--target-fpr", choices=("0.001", "0.01", "0.05"), default="0.01"
    )
    args = parser.parse_args()
    if args.prefix_tokens < 1:
        parser.error("--prefix-tokens must be >= 1")
    summary = render(
        args.report,
        args.output_dir,
        prefix_tokens=args.prefix_tokens,
        target_fpr=args.target_fpr,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "detectors": len(summary["rows"]),
                "cohort_groups": list(summary["cohort_groups"]),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
