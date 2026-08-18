#!/usr/bin/env python3
"""Summarize a matched-prompt 2x2 top-k/top-p SynthID experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np

from compare_sampling_ablation import (
    _auc,
    _detector_pairs,
    _metric_vector,
    _public_config,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _mean_g_pairs(
    path: Path, prefix: str
) -> tuple[dict[str, tuple[float, float]], set[str]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    grouped: dict[str, dict[str, float]] = {}
    all_prompts: set[str] = set()
    for row in report["rows"]:
        if row.get("condition") != "matched" or row.get("split") != "test":
            continue
        if row.get("arm") not in {"base", "synthid"}:
            continue
        prompt_id = row["prompt_id"]
        all_prompts.add(prompt_id)
        score = row.get("scores", {}).get(prefix)
        if score is not None:
            grouped.setdefault(prompt_id, {})[row["arm"]] = score
    pairs = {
        prompt_id: (arms["base"], arms["synthid"])
        for prompt_id, arms in grouped.items()
        if set(arms) == {"base", "synthid"}
    }
    return pairs, all_prompts


def _mean_g_vector(pairs: list[tuple[float, float]]) -> dict[str, float]:
    negative = [pair[0] for pair in pairs]
    positive = [pair[1] for pair in pairs]
    base_mean = statistics.fmean(negative)
    synthid_mean = statistics.fmean(positive)
    return {
        "auroc": _auc(negative, positive),
        "base_mean": base_mean,
        "synthid_mean": synthid_mean,
        "mean_difference": synthid_mean - base_mean,
    }


def _contrasts(
    metrics: dict[tuple[int, float], dict[str, float]],
    low_k: int,
    high_k: int,
    low_p: float,
    high_p: float,
) -> dict[str, dict[str, float]]:
    cells = {
        "ll": metrics[(low_k, low_p)],
        "hl": metrics[(high_k, low_p)],
        "lh": metrics[(low_k, high_p)],
        "hh": metrics[(high_k, high_p)],
    }
    result: dict[str, dict[str, float]] = {}
    for metric in cells["ll"]:
        top_k_low_p = cells["hl"][metric] - cells["ll"][metric]
        top_k_high_p = cells["hh"][metric] - cells["lh"][metric]
        top_p_low_k = cells["lh"][metric] - cells["ll"][metric]
        top_p_high_k = cells["hh"][metric] - cells["hl"][metric]
        result[metric] = {
            "top_k_at_low_top_p": top_k_low_p,
            "top_k_at_high_top_p": top_k_high_p,
            "top_p_at_low_top_k": top_p_low_k,
            "top_p_at_high_top_k": top_p_high_k,
            "top_k_average_main_effect": (top_k_low_p + top_k_high_p) / 2,
            "top_p_average_main_effect": (top_p_low_k + top_p_high_k) / 2,
            "interaction": top_k_high_p - top_k_low_p,
        }
    return result


def _bootstrap_contrasts(
    *,
    prompt_ids: list[str],
    pairs_by_cell: dict[tuple[int, float], dict[str, tuple[float, float]]],
    metric_fn: Callable[[tuple[int, float], list[tuple[float, float]]], dict[str, float]],
    low_k: int,
    high_k: int,
    low_p: float,
    high_p: float,
    samples: int,
    seed: int,
) -> dict[str, dict[str, dict[str, float]]]:
    rng = random.Random(seed)
    values: dict[str, dict[str, list[float]]] = {}
    for _ in range(samples):
        selected = [prompt_ids[rng.randrange(len(prompt_ids))] for _ in prompt_ids]
        metrics = {
            cell: metric_fn(cell, [pairs[prompt_id] for prompt_id in selected])
            for cell, pairs in pairs_by_cell.items()
        }
        for metric, contrasts in _contrasts(
            metrics, low_k, high_k, low_p, high_p
        ).items():
            for name, value in contrasts.items():
                values.setdefault(metric, {}).setdefault(name, []).append(value)
    return {
        metric: {
            name: {
                "mean": statistics.fmean(samples_for_contrast),
                "ci_95_low": float(np.quantile(samples_for_contrast, 0.025)),
                "ci_95_high": float(np.quantile(samples_for_contrast, 0.975)),
            }
            for name, samples_for_contrast in sorted(contrasts.items())
        }
        for metric, contrasts in sorted(values.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cell",
        action="append",
        nargs=7,
        metavar=("LABEL", "TOP_K", "TOP_P", "REPORT", "SCORES", "MEAN", "CONFIG"),
        required=True,
        help="repeat four times, once per factorial cell",
    )
    parser.add_argument("--prefix", default="200")
    parser.add_argument("--bootstrap-samples", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.cell) != 4:
        parser.error("--cell must be supplied exactly four times")
    if args.output.exists():
        raise ValueError(f"output already exists: {args.output}")

    cells: dict[tuple[int, float], dict[str, Any]] = {}
    detector_prompt_sets: list[set[str]] = []
    mean_prompt_sets: list[set[str]] = []
    for label, top_k_raw, top_p_raw, report_raw, scores_raw, mean_raw, config_raw in args.cell:
        top_k = int(top_k_raw)
        top_p = float(top_p_raw)
        cell = (top_k, top_p)
        if cell in cells:
            raise ValueError(f"duplicate factorial cell: {cell}")
        report_path = Path(report_raw)
        scores_path = Path(scores_raw)
        mean_path = Path(mean_raw)
        config_path = Path(config_raw)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("schema") != "synthid-bayesian-detector-report/v1":
            raise ValueError(f"unexpected detector report schema for {label}")
        detector_pairs, detector_prompts = _detector_pairs(scores_path, args.prefix)
        mean_pairs, mean_prompts = _mean_g_pairs(mean_path, args.prefix)
        detector_prompt_sets.append(detector_prompts)
        mean_prompt_sets.append(mean_prompts)
        evaluation = report["evaluation"][args.prefix]["paired_test"]
        thresholds = {
            target: values["threshold"]
            for target, values in evaluation["paired_validation_thresholds"].items()
        }
        cells[cell] = {
            "label": label,
            "paths": {
                "report": report_path,
                "scores": scores_path,
                "mean": mean_path,
            },
            "config": _public_config(config_path),
            "detector_pairs": detector_pairs,
            "mean_pairs": mean_pairs,
            "detector_all_eligible": evaluation,
            "thresholds": thresholds,
        }

    top_ks = sorted({cell[0] for cell in cells})
    top_ps = sorted({cell[1] for cell in cells})
    expected_cells = {(top_k, top_p) for top_k in top_ks for top_p in top_ps}
    if len(top_ks) != 2 or len(top_ps) != 2 or set(cells) != expected_cells:
        raise ValueError("cells do not form a complete 2x2 top-k/top-p matrix")
    if any(prompts != detector_prompt_sets[0] for prompts in detector_prompt_sets[1:]):
        raise ValueError("detector test prompt sets differ")
    if any(prompts != mean_prompt_sets[0] for prompts in mean_prompt_sets[1:]):
        raise ValueError("mean-g test prompt sets differ")

    common_detector_ids = sorted(
        set.intersection(*(set(cell["detector_pairs"]) for cell in cells.values()))
    )
    common_mean_ids = sorted(
        set.intersection(*(set(cell["mean_pairs"]) for cell in cells.values()))
    )
    if not common_detector_ids or not common_mean_ids:
        raise ValueError("no common eligible prompt pairs")

    detector_metrics: dict[tuple[int, float], dict[str, float]] = {}
    mean_metrics: dict[tuple[int, float], dict[str, float]] = {}
    for cell, values in cells.items():
        detector_pairs = [
            values["detector_pairs"][prompt_id]
            for prompt_id in common_detector_ids
        ]
        detector_metrics[cell] = _metric_vector(
            [pair[0] for pair in detector_pairs],
            [pair[1] for pair in detector_pairs],
            values["thresholds"],
        )
        mean_metrics[cell] = _mean_g_vector(
            [values["mean_pairs"][prompt_id] for prompt_id in common_mean_ids]
        )

    low_k, high_k = top_ks
    low_p, high_p = top_ps
    detector_pairs_by_cell = {
        cell: values["detector_pairs"] for cell, values in cells.items()
    }
    mean_pairs_by_cell = {cell: values["mean_pairs"] for cell, values in cells.items()}

    def detector_metric_fn(
        cell: tuple[int, float], pairs: list[tuple[float, float]]
    ) -> dict[str, float]:
        return _metric_vector(
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
            cells[cell]["thresholds"],
        )

    result = {
        "schema": "synthid-sampling-factorial-report/v1",
        "prefix_tokens": int(args.prefix),
        "factor_levels": {"top_k": top_ks, "top_p": top_ps},
        "cohort": {
            "test_prompt_ids": len(detector_prompt_sets[0]),
            "common_detector_eligible_pairs": len(common_detector_ids),
            "common_mean_g_eligible_pairs": len(common_mean_ids),
            "prompt_ids_sha256": hashlib.sha256(
                "".join(
                    f"{prompt_id}\n"
                    for prompt_id in sorted(detector_prompt_sets[0])
                ).encode()
            ).hexdigest(),
        },
        "cells": {
            values["label"]: {
                "top_k": cell[0],
                "top_p": cell[1],
                "config": values["config"],
                "detector_all_eligible": values["detector_all_eligible"],
                "detector_common_pairs": detector_metrics[cell],
                "mean_g_common_pairs": mean_metrics[cell],
                "eligible_detector_pairs": len(values["detector_pairs"]),
                "eligible_mean_g_pairs": len(values["mean_pairs"]),
                "sources": {
                    name: {"path": str(path), "sha256": _sha256(path)}
                    for name, path in values["paths"].items()
                },
            }
            for cell, values in sorted(cells.items())
        },
        "contrasts_on_common_pairs": {
            "detector": _contrasts(
                detector_metrics, low_k, high_k, low_p, high_p
            ),
            "mean_g": _contrasts(mean_metrics, low_k, high_k, low_p, high_p),
        },
        "paired_prompt_bootstrap": {
            "samples": args.bootstrap_samples,
            "seed": args.seed,
            "detector": _bootstrap_contrasts(
                prompt_ids=common_detector_ids,
                pairs_by_cell=detector_pairs_by_cell,
                metric_fn=detector_metric_fn,
                low_k=low_k,
                high_k=high_k,
                low_p=low_p,
                high_p=high_p,
                samples=args.bootstrap_samples,
                seed=args.seed,
            ),
            "mean_g": _bootstrap_contrasts(
                prompt_ids=common_mean_ids,
                pairs_by_cell=mean_pairs_by_cell,
                metric_fn=lambda _cell, pairs: _mean_g_vector(pairs),
                low_k=low_k,
                high_k=high_k,
                low_p=low_p,
                high_p=high_p,
                samples=args.bootstrap_samples,
                seed=args.seed,
            ),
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
