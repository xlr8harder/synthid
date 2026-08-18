#!/usr/bin/env python3
"""Render frozen-detector generalization across declared sampling profiles."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

INPUT_SCHEMA = "synthid-detector-grid-report/v1"
OUTPUT_SCHEMA = "synthid-cross-sampling-detector-grid/v1"
KEY_SUFFIX = re.compile(r"key-([ab])$")


def _aggregate(
    cohorts: dict[str, dict[str, Any]], names: list[str], target_fpr: str
) -> dict[str, Any]:
    calls = 0.0
    rows = 0
    for name in names:
        result = cohorts[name]
        count = result["test_rows"]
        rate = result["positive_call_rate"][target_fpr]
        calls += count * rate
        rows += count
    if rows < 1:
        raise ValueError("cannot aggregate an empty cohort group")
    return {"rate": calls / rows, "eligible_rows": rows, "cohorts": names}


def build_summary(
    report: dict[str, Any], *, prefix_tokens: int, target_fpr: str
) -> dict[str, Any]:
    if report.get("schema") != INPUT_SCHEMA:
        raise ValueError(f"unexpected detector-grid schema: {report.get('schema')!r}")
    spec = report.get("spec", {})
    profiles = spec.get("sampling_profiles")
    detectors = report.get("detectors")
    if not isinstance(profiles, dict) or len(profiles) < 2:
        raise ValueError("grid spec must declare at least two sampling_profiles")
    if not isinstance(detectors, dict) or not detectors:
        raise ValueError("detector-grid report has no detectors")

    rows = []
    score_name = str(prefix_tokens)
    for detector_name, detector in detectors.items():
        match = KEY_SUFFIX.search(detector_name)
        if match is None:
            raise ValueError(f"detector name has no key suffix: {detector_name!r}")
        key = match.group(1)
        operating_point = detector["operating_points"][score_name]
        threshold = operating_point["thresholds"][target_fpr]
        cohorts = operating_point["cohorts"]
        profile_results = {}
        for profile_name, profile in profiles.items():
            required = {"key_a", "key_b", "base", "top_k", "top_p"}
            if not isinstance(profile, dict) or set(profile) != required:
                raise ValueError(f"malformed sampling profile: {profile_name!r}")
            same_key = profile[f"key_{key}"]
            wrong_key = profile["key_b" if key == "a" else "key_a"]
            profile_results[profile_name] = {
                "top_k": profile["top_k"],
                "top_p": profile["top_p"],
                "same_key_true_detection_rate": _aggregate(
                    cohorts, same_key, target_fpr
                ),
                "unwatermarked_false_positive_rate": _aggregate(
                    cohorts, profile["base"], target_fpr
                ),
                "wrong_key_positive_call_rate": _aggregate(
                    cohorts, wrong_key, target_fpr
                ),
            }
        rows.append(
            {
                "detector": detector_name,
                "key": f"key-{key}",
                "training_negative": detector["training_negative"],
                "training_positive": detector["training_positive"],
                "threshold": threshold,
                "profiles": profile_results,
            }
        )
    rows.sort(key=lambda row: (row["key"], row["training_negative"], row["detector"]))
    return {
        "schema": OUTPUT_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prefix_tokens": prefix_tokens,
        "validation_target_fpr": float(target_fpr),
        "decision_rule": "score > threshold",
        "rows": rows,
    }


def _cell(result: dict[str, Any]) -> str:
    return f"{result['rate']:.3%} (n={result['eligible_rows']:,})"


def _write_outputs(output_dir: Path, summary: dict[str, Any]) -> None:
    profile_names = list(summary["rows"][0]["profiles"])
    csv_fields = [
        "detector",
        "key",
        "training_negative",
        "training_positive",
        "prefix_tokens",
        "validation_target_fpr",
        "threshold",
        "sampling_profile",
        "top_k",
        "top_p",
        "same_key_true_detection_rate",
        "same_key_eligible_rows",
        "unwatermarked_false_positive_rate",
        "unwatermarked_eligible_rows",
        "wrong_key_positive_call_rate",
        "wrong_key_eligible_rows",
    ]
    with (output_dir / "cross-sampling-grid.csv").open(
        "x", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in summary["rows"]:
            for profile_name, profile in row["profiles"].items():
                same = profile["same_key_true_detection_rate"]
                base = profile["unwatermarked_false_positive_rate"]
                wrong = profile["wrong_key_positive_call_rate"]
                writer.writerow(
                    {
                        "detector": row["detector"],
                        "key": row["key"],
                        "training_negative": row["training_negative"],
                        "training_positive": row["training_positive"],
                        "prefix_tokens": summary["prefix_tokens"],
                        "validation_target_fpr": summary["validation_target_fpr"],
                        "threshold": row["threshold"],
                        "sampling_profile": profile_name,
                        "top_k": profile["top_k"],
                        "top_p": profile["top_p"],
                        "same_key_true_detection_rate": same["rate"],
                        "same_key_eligible_rows": same["eligible_rows"],
                        "unwatermarked_false_positive_rate": base["rate"],
                        "unwatermarked_eligible_rows": base["eligible_rows"],
                        "wrong_key_positive_call_rate": wrong["rate"],
                        "wrong_key_eligible_rows": wrong["eligible_rows"],
                    }
                )

    headers = ["Detector", "Training negative"]
    for profile_name in profile_names:
        headers.extend(
            [
                f"TDR: {profile_name}",
                f"Base FPR: {profile_name}",
                f"Wrong-key rate: {profile_name}",
            ]
        )
    lines = [
        f"# Cross-sampling detector grid at {summary['prefix_tokens']} tokens",
        "",
        (
            "Every detector and decision threshold is frozen from the paper-sampling "
            f"training run at a {summary['validation_target_fpr']:.1%} validation FPR target."
        ),
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---", "---"] + ["---:"] * (len(headers) - 2)) + "|",
    ]
    for row in summary["rows"]:
        cells = [f"`{row['detector']}`", f"`{row['training_negative']}`"]
        for profile_name in profile_names:
            profile = row["profiles"][profile_name]
            cells.extend(
                [
                    _cell(profile["same_key_true_detection_rate"]),
                    _cell(profile["unwatermarked_false_positive_rate"]),
                    _cell(profile["wrong_key_positive_call_rate"]),
                ]
            )
        lines.append("| " + " | ".join(cells) + " |")
    (output_dir / "cross-sampling-grid.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (output_dir / "report.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix-tokens", type=int, default=200)
    parser.add_argument(
        "--target-fpr", choices=("0.001", "0.01", "0.05"), default="0.01"
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    summary = build_summary(
        report, prefix_tokens=args.prefix_tokens, target_fpr=args.target_fpr
    )
    temporary = args.output_dir.parent / f".{args.output_dir.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir(parents=True)
    try:
        _write_outputs(temporary, summary)
        os.rename(temporary, args.output_dir)
    except BaseException:
        raise
    print(json.dumps({"output_dir": str(args.output_dir), "rows": len(summary["rows"])}))


if __name__ == "__main__":
    main()
