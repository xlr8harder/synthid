#!/usr/bin/env python3
"""Compare two matched-prompt SynthID sampling conditions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import uuid
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _auc(negative: list[float], positive: list[float]) -> float:
    ordered = sorted(
        [(score, 0) for score in negative] + [(score, 1) for score in positive]
    )
    positive_rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        positive_rank_sum += ((index + 1 + end) / 2) * sum(
            label for _, label in ordered[index:end]
        )
        index = end
    positives = len(positive)
    negatives = len(negative)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (
        positives * negatives
    )


def _detector_pairs(
    path: Path, prefix: str
) -> tuple[dict[str, tuple[float, float]], set[str]]:
    grouped: dict[str, dict[str, float]] = {}
    all_prompts = set()
    for row in _read_jsonl(path):
        if row.get("condition") != "paired" or row.get("split") != "test":
            continue
        prompt_id = row["prompt_id"]
        all_prompts.add(prompt_id)
        score = row.get("scores", {}).get(prefix)
        if score is not None:
            grouped.setdefault(prompt_id, {})[row["arm"]] = score
    pairs = {
        prompt_id: (arms["base_filter"], arms["sparse_support"])
        for prompt_id, arms in grouped.items()
        if set(arms) == {"base_filter", "sparse_support"}
    }
    return pairs, all_prompts


def _threshold_metrics(
    negative: list[float], positive: list[float], thresholds: dict[str, float]
) -> dict[str, dict[str, float]]:
    return {
        target: {
            "threshold": threshold,
            "observed_fpr": sum(score > threshold for score in negative)
            / len(negative),
            "observed_tpr": sum(score > threshold for score in positive)
            / len(positive),
        }
        for target, threshold in thresholds.items()
    }


def _condition_metrics(
    negative: list[float], positive: list[float], thresholds: dict[str, float]
) -> dict[str, Any]:
    return {
        "prompt_pairs": len(negative),
        "auroc": _auc(negative, positive),
        "base_mean": statistics.fmean(negative),
        "synthid_mean": statistics.fmean(positive),
        "thresholds": _threshold_metrics(negative, positive, thresholds),
    }


def _metric_vector(
    negative: list[float], positive: list[float], thresholds: dict[str, float]
) -> dict[str, float]:
    result = {"auroc": _auc(negative, positive)}
    for target, values in _threshold_metrics(negative, positive, thresholds).items():
        result[f"fpr_at_{target}"] = values["observed_fpr"]
        result[f"tpr_at_{target}"] = values["observed_tpr"]
    return result


def _paired_bootstrap(
    baseline: list[tuple[float, float]],
    candidate: list[tuple[float, float]],
    baseline_thresholds: dict[str, float],
    candidate_thresholds: dict[str, float],
    samples: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    rng = random.Random(seed)
    deltas: dict[str, list[float]] = {}
    for _ in range(samples):
        indices = [rng.randrange(len(baseline)) for _ in baseline]
        old_negative = [baseline[index][0] for index in indices]
        old_positive = [baseline[index][1] for index in indices]
        new_negative = [candidate[index][0] for index in indices]
        new_positive = [candidate[index][1] for index in indices]
        old_metrics = _metric_vector(
            old_negative, old_positive, baseline_thresholds
        )
        new_metrics = _metric_vector(
            new_negative, new_positive, candidate_thresholds
        )
        for name in old_metrics:
            deltas.setdefault(name, []).append(new_metrics[name] - old_metrics[name])
    return {
        name: {
            "mean_delta": statistics.fmean(values),
            "ci_95_low": float(np.quantile(values, 0.025)),
            "ci_95_high": float(np.quantile(values, 0.975)),
        }
        for name, values in sorted(deltas.items())
    }


def _mean_g_metrics(path: Path, prefix: str) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = [
        row
        for row in report["rows"]
        if row.get("condition") == "matched" and prefix in row.get("scores", {})
    ]
    base = [row["scores"][prefix] for row in rows if row["arm"] == "base"]
    synthid = [
        row["scores"][prefix] for row in rows if row["arm"] == "synthid"
    ]
    return {
        "base_n": len(base),
        "synthid_n": len(synthid),
        "base_mean": statistics.fmean(base),
        "synthid_mean": statistics.fmean(synthid),
        "mean_difference": statistics.fmean(synthid) - statistics.fmean(base),
        "auroc": _auc(base, synthid),
    }


def _public_config(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    config = document["config"]
    return {
        "commitment": document["commitment"],
        "public_parameters": {key: value for key, value in config.items() if key != "keys"}
        | {"key_depth": len(config["keys"])},
        "source_sha256": _sha256(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--baseline-scores", type=Path, required=True)
    parser.add_argument("--baseline-mean-report", type=Path, required=True)
    parser.add_argument("--baseline-config", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--candidate-scores", type=Path, required=True)
    parser.add_argument("--candidate-mean-report", type=Path, required=True)
    parser.add_argument("--candidate-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", default="200")
    parser.add_argument("--bootstrap-samples", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError(f"output already exists: {args.output}")

    old_report = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    new_report = json.loads(args.candidate_report.read_text(encoding="utf-8"))
    for report in (old_report, new_report):
        if report.get("schema") != "synthid-bayesian-detector-report/v1":
            raise ValueError("unexpected detector report schema")

    old_pairs, old_prompts = _detector_pairs(args.baseline_scores, args.prefix)
    new_pairs, new_prompts = _detector_pairs(args.candidate_scores, args.prefix)
    if old_prompts != new_prompts:
        raise ValueError("baseline and candidate test prompt sets differ")
    common_ids = sorted(set(old_pairs) & set(new_pairs))
    if not common_ids:
        raise ValueError("no common eligible paired prompts")

    old_eval = old_report["evaluation"][args.prefix]["paired_test"]
    new_eval = new_report["evaluation"][args.prefix]["paired_test"]
    old_thresholds = {
        target: values["threshold"]
        for target, values in old_eval["paired_validation_thresholds"].items()
    }
    new_thresholds = {
        target: values["threshold"]
        for target, values in new_eval["paired_validation_thresholds"].items()
    }
    old_common = [old_pairs[prompt_id] for prompt_id in common_ids]
    new_common = [new_pairs[prompt_id] for prompt_id in common_ids]
    old_common_metrics = _condition_metrics(
        [pair[0] for pair in old_common],
        [pair[1] for pair in old_common],
        old_thresholds,
    )
    new_common_metrics = _condition_metrics(
        [pair[0] for pair in new_common],
        [pair[1] for pair in new_common],
        new_thresholds,
    )

    result = {
        "schema": "synthid-sampling-ablation-comparison/v1",
        "prefix_tokens": int(args.prefix),
        "cohort": {
            "test_prompt_ids": len(old_prompts),
            "baseline_complete_eligible_pairs": len(old_pairs),
            "candidate_complete_eligible_pairs": len(new_pairs),
            "common_complete_eligible_pairs": len(common_ids),
            "prompt_ids_sha256": hashlib.sha256(
                "".join(f"{prompt_id}\n" for prompt_id in sorted(old_prompts)).encode()
            ).hexdigest(),
        },
        "conditions": {
            "baseline": {
                "config": _public_config(args.baseline_config),
                "detector_all_eligible": old_eval,
                "detector_common_pairs": old_common_metrics,
                "mean_g_matched_all_splits": _mean_g_metrics(
                    args.baseline_mean_report, args.prefix
                ),
            },
            "candidate": {
                "config": _public_config(args.candidate_config),
                "detector_all_eligible": new_eval,
                "detector_common_pairs": new_common_metrics,
                "mean_g_matched_all_splits": _mean_g_metrics(
                    args.candidate_mean_report, args.prefix
                ),
            },
        },
        "paired_bootstrap_candidate_minus_baseline": {
            "samples": args.bootstrap_samples,
            "seed": args.seed,
            "confidence_intervals": _paired_bootstrap(
                old_common,
                new_common,
                old_thresholds,
                new_thresholds,
                args.bootstrap_samples,
                args.seed,
            ),
        },
        "sources": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in {
                "baseline_report": args.baseline_report,
                "baseline_scores": args.baseline_scores,
                "baseline_mean_report": args.baseline_mean_report,
                "candidate_report": args.candidate_report,
                "candidate_scores": args.candidate_scores,
                "candidate_mean_report": args.candidate_mean_report,
            }.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.parent / f".{args.output.name}.{uuid.uuid4().hex}.tmp"
    with temporary.open("xb") as handle:
        handle.write((json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())
    os.link(temporary, args.output)
    temporary.unlink()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
