#!/usr/bin/env python3
"""Compare Bayesian, weighted-mean, and unweighted SynthID score families."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from run_detector_comparisons import _write_json
from run_training_free_detector_grid import (
    REPORT_SCHEMA as TRAINING_FREE_SCHEMA,
)
from run_training_free_detector_grid import (
    _bootstrap_rate_interval,
    _bootstrap_thresholds,
    _distribution,
    _positive_call,
    _stable_seed,
)

REPORT_SCHEMA = "synthid-detector-score-family-comparison/v1"
BAYESIAN_SCHEMA = "synthid-detector-grid-report/v1"
PREFIX = "200"
TARGET = "0.01"
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20260819
KEY_SUFFIXES = {"key-a": "key-a", "key-b": "key-b"}


def _read_jsonl_scores(path: Path, score_name: str) -> list[float]:
    scores: list[float] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            value = row.get("scores", {}).get(score_name)
            if value is not None:
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise ValueError(f"invalid score at {path}:{line_number}")
                scores.append(float(value))
    if not scores:
        raise ValueError(f"no {score_name!r} scores in {path}")
    return scores


def _key_from_detector(name: str) -> str:
    for suffix, key in KEY_SUFFIXES.items():
        if name.endswith(suffix):
            return key
    raise ValueError(f"cannot infer key from Bayesian detector {name!r}")


def _summarize_family(
    *,
    scorer: str,
    key: str,
    calibration_negative: str,
    threshold: float,
    validation_rows: int,
    validation_observed_fpr: float,
    positive_cohorts: list[str],
    evaluation_rates: dict[str, float],
    evaluation_distributions: dict[str, dict[str, Any]],
    evaluation_intervals: dict[str, dict[str, list[float]]],
) -> dict[str, Any]:
    matching_matched = f"qwen-{key}-matched"
    matching_unmatched = f"qwen-{key}-unmatched"
    if set(positive_cohorts) != {matching_matched, matching_unmatched}:
        raise ValueError(f"unexpected positive cohorts for {scorer}/{key}")
    negative_rates = {
        cohort: rate
        for cohort, rate in evaluation_rates.items()
        if cohort not in positive_cohorts
    }
    max_cohort, max_fpr = max(negative_rates.items(), key=lambda item: item[1])
    reference = evaluation_distributions[calibration_negative]
    negative_shifts = {}
    for cohort in negative_rates:
        distribution = evaluation_distributions[cohort]
        standard_deviation = reference["population_stddev"]
        negative_shifts[cohort] = {
            "mean": distribution["mean"] - reference["mean"],
            "mean_in_calibration_test_stddevs": (
                (distribution["mean"] - reference["mean"]) / standard_deviation
                if standard_deviation
                else None
            ),
            "p99": distribution["p99"] - reference["p99"],
        }
    return {
        "scorer": scorer,
        "key": key,
        "calibration_negative": calibration_negative,
        "threshold": threshold,
        "validation_negative_rows": validation_rows,
        "validation_observed_fpr": validation_observed_fpr,
        "matching_key_matched_tpr": evaluation_rates[matching_matched],
        "matching_key_matched_intervals": evaluation_intervals[matching_matched],
        "matching_key_unmatched_tpr": evaluation_rates[matching_unmatched],
        "matching_key_unmatched_intervals": evaluation_intervals[matching_unmatched],
        "calibration_negative_heldout_fpr": negative_rates[calibration_negative],
        "maximum_negative_fpr": max_fpr,
        "maximum_negative_fpr_cohort": max_cohort,
        "maximum_negative_fpr_intervals": evaluation_intervals[max_cohort],
        "negative_fprs": negative_rates,
        "negative_score_distributions": {
            cohort: evaluation_distributions[cohort] for cohort in negative_rates
        },
        "negative_score_shifts_from_calibration_test": negative_shifts,
    }


def _bayesian_rows(report_path: Path) -> list[dict[str, Any]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != BAYESIAN_SCHEMA:
        raise ValueError("unexpected Bayesian grid schema")
    rows = []
    for detector_name, detector in report["detectors"].items():
        key = _key_from_detector(detector_name)
        calibration_negative = detector["training_negative"]
        operating_point = detector["operating_points"][PREFIX]
        validation_path = (
            report_path.parent
            / "scores"
            / detector_name
            / f"{calibration_negative}-validation.jsonl"
        )
        validation_scores = _read_jsonl_scores(validation_path, PREFIX)
        if len(validation_scores) != operating_point["validation_negative_rows"]:
            raise ValueError(
                f"Bayesian validation score count differs for {detector_name}"
            )
        threshold_samples = _bootstrap_thresholds(
            validation_scores,
            target_fpr=float(TARGET),
            resamples=BOOTSTRAP_RESAMPLES,
            seed=_stable_seed(
                BOOTSTRAP_SEED,
                "bayesian",
                detector_name,
                calibration_negative,
                "threshold",
            ),
        )
        distributions = {}
        rates = {}
        intervals = {}
        for cohort, evaluation in operating_point["cohorts"].items():
            path = (
                report_path.parent / "scores" / detector_name / f"{cohort}-test.jsonl"
            )
            values = _read_jsonl_scores(path, PREFIX)
            if len(values) != evaluation["test_rows"]:
                raise ValueError(
                    f"Bayesian score count differs for {detector_name}/{cohort}"
                )
            distributions[cohort] = _distribution(values)
            rates[cohort] = evaluation["positive_call_rate"][TARGET]
            _, recalculated_rate, wilson = _positive_call(
                values, operating_point["thresholds"][TARGET]
            )
            if abs(recalculated_rate - rates[cohort]) > 1e-15:
                raise ValueError(
                    f"Bayesian positive-call rate differs for {detector_name}/{cohort}"
                )
            intervals[cohort] = {
                "wilson_95": wilson,
                "calibration_and_test_bootstrap_95": _bootstrap_rate_interval(
                    values,
                    threshold_samples,
                    seed=_stable_seed(
                        BOOTSTRAP_SEED,
                        "bayesian",
                        detector_name,
                        calibration_negative,
                        cohort,
                        "test-rate",
                    ),
                ),
            }
        rows.append(
            _summarize_family(
                scorer="bayesian",
                key=key,
                calibration_negative=calibration_negative,
                threshold=operating_point["thresholds"][TARGET],
                validation_rows=operating_point["validation_negative_rows"],
                validation_observed_fpr=operating_point["validation_observed_fpr"][
                    TARGET
                ],
                positive_cohorts=detector["positive_cohorts"],
                evaluation_rates=rates,
                evaluation_distributions=distributions,
                evaluation_intervals=intervals,
            )
        )
    return rows


def _training_free_rows(report_path: Path) -> list[dict[str, Any]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != TRAINING_FREE_SCHEMA:
        raise ValueError("unexpected training-free grid schema")
    rows = []
    for calibration in report["calibrations"].values():
        rates = {
            cohort: evaluation["positive_call_rate"]
            for cohort, evaluation in calibration["evaluations"].items()
        }
        distributions = {
            cohort: evaluation["score_distribution"]
            for cohort, evaluation in calibration["evaluations"].items()
        }
        intervals = {
            cohort: {
                "wilson_95": evaluation["wilson_95_interval"],
                "calibration_and_test_bootstrap_95": evaluation[
                    "calibration_and_test_bootstrap_95_interval"
                ],
            }
            for cohort, evaluation in calibration["evaluations"].items()
        }
        rows.append(
            _summarize_family(
                scorer=calibration["scorer"],
                key=calibration["key"],
                calibration_negative=calibration["calibration_negative"],
                threshold=calibration["threshold"],
                validation_rows=calibration["validation_negative_rows"],
                validation_observed_fpr=calibration["validation_observed_fpr"],
                positive_cohorts=calibration["positive_cohorts"],
                evaluation_rates=rates,
                evaluation_distributions=distributions,
                evaluation_intervals=intervals,
            )
        )
    return rows


def build_report(
    bayesian_report_path: Path, training_free_report_path: Path
) -> dict[str, Any]:
    rows = _bayesian_rows(bayesian_report_path) + _training_free_rows(
        training_free_report_path
    )
    rows.sort(key=lambda row: (row["calibration_negative"], row["key"], row["scorer"]))
    expected = {
        (scorer, key, calibration)
        for scorer in ("bayesian", "weighted_mean", "mean")
        for key in ("key-a", "key-b")
        for calibration in (
            "qwen-unwatermarked-matched",
            "eli5-human-lfqa",
            "wildchat-original",
        )
    }
    actual = {(row["scorer"], row["key"], row["calibration_negative"]) for row in rows}
    if actual != expected:
        raise ValueError(
            f"score-family matrix differs: missing={expected - actual} extra={actual - expected}"
        )
    return {
        "schema": REPORT_SCHEMA,
        "contract": {
            "prefix_tokens": int(PREFIX),
            "validation_target_fpr": float(TARGET),
            "positive_rule": "score > validation-calibrated threshold",
            "maximum_negative_fpr": "maximum across the same six held-out negative corpora",
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_interval": "resamples both validation calibration scores and held-out test scores",
        },
        "bayesian_report": str(bayesian_report_path),
        "training_free_report": str(training_free_report_path),
        "rows": rows,
    }


def _write_tables(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "calibration_negative",
        "key",
        "scorer",
        "matching_key_matched_tpr",
        "matching_key_unmatched_tpr",
        "calibration_negative_heldout_fpr",
        "maximum_negative_fpr",
        "maximum_negative_fpr_cohort",
        "validation_negative_rows",
        "validation_observed_fpr",
        "threshold",
    ]
    with (output_dir / "summary.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "| Calibration negative | Key | Score | Matched TPR | Unmatched TPR | Held-out calibration FPR | Maximum negative FPR | Maximum corpus |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| `{calibration}` | `{key}` | `{scorer}` | {matched:.3%} | "
            "{unmatched:.3%} | {heldout:.3%} | {maximum:.3%} | `{cohort}` |".format(
                calibration=row["calibration_negative"],
                key=row["key"],
                scorer=row["scorer"],
                matched=row["matching_key_matched_tpr"],
                unmatched=row["matching_key_unmatched_tpr"],
                heldout=row["calibration_negative_heldout_fpr"],
                maximum=row["maximum_negative_fpr"],
                cohort=row["maximum_negative_fpr_cohort"],
            )
        )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bayesian-report", type=Path, required=True)
    parser.add_argument("--training-free-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    report = build_report(args.bayesian_report, args.training_free_report)
    _write_json(args.output_dir / "report.json", report)
    _write_tables(args.output_dir, report["rows"])
    print(
        json.dumps(
            {"output": str(args.output_dir), "rows": len(report["rows"])}, indent=2
        )
    )


if __name__ == "__main__":
    main()
