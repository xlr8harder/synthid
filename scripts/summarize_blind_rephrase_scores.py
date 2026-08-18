#!/usr/bin/env python3
"""Summarize frozen-detector source/rewrite scores for a cohort snapshot."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_scores(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != "synthid-detector-scores/v1":
        raise ValueError(f"unexpected detector-score schema: {path}")
    operating_point = document.get("operating_point")
    if not isinstance(operating_point, dict):
        raise ValueError(f"score document has no operating point: {path}")
    rows = {}
    for row in document.get("rows", []):
        job_id = row.get("job_id")
        if not isinstance(job_id, str) or job_id in rows:
            raise ValueError(f"invalid or duplicate job ID in {path}")
        rows[job_id] = row
    return rows, operating_point


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total == 0:
        return None
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / total + z * z / (4 * total * total)
        )
        / denominator
    )
    return [center - radius, center + radius]


def rate(values: list[bool]) -> dict[str, Any]:
    positives = sum(values)
    return {
        "n": len(values),
        "positive": positives,
        "rate": positives / len(values) if values else None,
        "wilson_95": wilson(positives, len(values)),
    }


def auc(negative: list[float], positive: list[float]) -> float | None:
    if not negative or not positive:
        return None
    labelled = [(value, 0) for value in negative] + [(value, 1) for value in positive]
    labelled.sort(key=lambda item: item[0])
    positive_rank_sum = 0.0
    index = 0
    while index < len(labelled):
        end = index + 1
        while end < len(labelled) and labelled[end][0] == labelled[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2
        positive_rank_sum += average_rank * sum(
            label_value for _, label_value in labelled[index:end]
        )
        index = end
    return (
        positive_rank_sum - len(positive) * (len(positive) + 1) / 2
    ) / (len(positive) * len(negative))


def eligible(rows: dict[str, dict[str, Any]], arm: str) -> list[dict[str, Any]]:
    return [
        row
        for row in rows.values()
        if row.get("arm") == arm and row.get("eligible") is True
    ]


def detector_summary(
    detector_key: str,
    source: dict[str, dict[str, Any]],
    rewrite: dict[str, dict[str, Any]],
    operating_point: dict[str, Any],
) -> dict[str, Any]:
    correct_arm = detector_key
    wrong_arm = "key_b" if detector_key == "key_a" else "key_a"
    common = set(source) & set(rewrite)
    paired = [
        (source[job_id], rewrite[job_id])
        for job_id in sorted(common)
        if source[job_id].get("arm") == correct_arm
        and source[job_id].get("eligible") is True
        and rewrite[job_id].get("eligible") is True
    ]
    originally_detected = [pair for pair in paired if pair[0]["is_watermarked"]]
    removed = [not pair[1]["is_watermarked"] for pair in originally_detected]
    per_arm = {}
    for arm in ("base", "key_a", "key_b"):
        source_arm = eligible(source, arm)
        rewrite_arm = eligible(rewrite, arm)
        per_arm[arm] = {
            "source_positive_rate": rate(
                [bool(row["is_watermarked"]) for row in source_arm]
            ),
            "rewrite_positive_rate": rate(
                [bool(row["is_watermarked"]) for row in rewrite_arm]
            ),
            "source_score_mean": (
                statistics.fmean(float(row["score"]) for row in source_arm)
                if source_arm
                else None
            ),
            "rewrite_score_mean": (
                statistics.fmean(float(row["score"]) for row in rewrite_arm)
                if rewrite_arm
                else None
            ),
        }
    source_base = [float(row["score"]) for row in eligible(source, "base")]
    source_positive = [float(row["score"]) for row in eligible(source, correct_arm)]
    rewrite_base = [float(row["score"]) for row in eligible(rewrite, "base")]
    rewrite_positive = [float(row["score"]) for row in eligible(rewrite, correct_arm)]
    return {
        "detector_key": detector_key,
        "correct_arm": correct_arm,
        "wrong_key_arm": wrong_arm,
        "operating_point": operating_point,
        "paired_correct_key_rows": len(paired),
        "originally_detected_rows": len(originally_detected),
        "removal_rate_among_originally_detected": rate(removed),
        "per_arm": per_arm,
        "source_correct_key_vs_base_auroc": auc(source_base, source_positive),
        "rewrite_correct_key_vs_base_auroc": auc(rewrite_base, rewrite_positive),
    }


def write_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    rendered = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with temporary.open("xb") as handle:
        handle.write(rendered.encode())
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_text_exclusive(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    with temporary.open("xb") as handle:
        handle.write(value.encode())
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-key-a", type=Path, required=True)
    parser.add_argument("--rewrite-key-a", type=Path, required=True)
    parser.add_argument("--source-key-b", type=Path, required=True)
    parser.add_argument("--rewrite-key-b", type=Path, required=True)
    parser.add_argument("--analysis-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".md").exists():
        parser.error("output JSON or Markdown already exists")

    source_a, operating_a_source = load_scores(args.source_key_a)
    rewrite_a, operating_a_rewrite = load_scores(args.rewrite_key_a)
    source_b, operating_b_source = load_scores(args.source_key_b)
    rewrite_b, operating_b_rewrite = load_scores(args.rewrite_key_b)
    if operating_a_source != operating_a_rewrite:
        raise ValueError("key-A source and rewrite operating points differ")
    if operating_b_source != operating_b_rewrite:
        raise ValueError("key-B source and rewrite operating points differ")
    analysis_report = json.loads(args.analysis_report.read_text(encoding="utf-8"))
    report = {
        "schema": "synthid-blind-rephrase-detector-summary/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "analysis_snapshot": analysis_report,
        "detectors": {
            "key_a": detector_summary(
                "key_a", source_a, rewrite_a, operating_a_source
            ),
            "key_b": detector_summary(
                "key_b", source_b, rewrite_b, operating_b_source
            ),
        },
        "primary_metric_status": (
            "Detector removal is computed, but semantic-preserving removal remains "
            "unqualified until blinded fidelity judgments are joined."
        ),
    }
    write_exclusive(args.output, report)
    lines = [
        "# Blind rephrasing detector snapshot",
        "",
        "Frozen 200-token detector thresholds at the validation-calibrated 1% FPR operating point.",
        "Semantic fidelity is not yet qualified in this snapshot.",
        "",
        "| Detector | Originally detected | Removed after rewrite | Source TPR | Rewrite TPR | Rewrite base FPR | Rewrite wrong-key FPR | Source AUROC | Rewrite AUROC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("key_a", "key_b"):
        result = report["detectors"][key]
        correct = result["correct_arm"]
        wrong = result["wrong_key_arm"]
        lines.append(
            "| {key} | {n:,} | {removed} | {source_tpr} | {rewrite_tpr} | "
            "{base_fpr} | {wrong_fpr} | {source_auc:.4f} | {rewrite_auc:.4f} |".format(
                key=key,
                n=result["originally_detected_rows"],
                removed=percent(
                    result["removal_rate_among_originally_detected"]["rate"]
                ),
                source_tpr=percent(
                    result["per_arm"][correct]["source_positive_rate"]["rate"]
                ),
                rewrite_tpr=percent(
                    result["per_arm"][correct]["rewrite_positive_rate"]["rate"]
                ),
                base_fpr=percent(
                    result["per_arm"]["base"]["rewrite_positive_rate"]["rate"]
                ),
                wrong_fpr=percent(
                    result["per_arm"][wrong]["rewrite_positive_rate"]["rate"]
                ),
                source_auc=result["source_correct_key_vs_base_auroc"],
                rewrite_auc=result["rewrite_correct_key_vs_base_auroc"],
            )
        )
    write_text_exclusive(args.output.with_suffix(".md"), "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
