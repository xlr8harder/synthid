#!/usr/bin/env python3
"""Summarize one frozen detector across a matched 2x2 sampling factorial."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import uuid
from pathlib import Path
from typing import Any

from compare_sampling_ablation import _metric_vector
from summarize_sampling_factorial import _bootstrap_contrasts, _contrasts


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pairs(path: Path) -> tuple[dict[str, tuple[float, float]], set[str]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != "synthid-detector-scores/v1":
        raise ValueError(f"unexpected detector score schema: {path}")
    grouped: dict[str, dict[str, float]] = {}
    prompt_ids = set()
    for row in document["rows"]:
        prompt_id = row.get("prompt_id")
        arm = row.get("arm")
        if not isinstance(prompt_id, str) or arm not in {"base", "synthid"}:
            raise ValueError(f"malformed scored row in {path}")
        prompt_ids.add(prompt_id)
        score = row.get("score")
        if score is not None:
            grouped.setdefault(prompt_id, {})[arm] = float(score)
    return (
        {
            prompt_id: (arms["base"], arms["synthid"])
            for prompt_id, arms in grouped.items()
            if set(arms) == {"base", "synthid"}
        },
        prompt_ids,
    )


def _metrics(
    pairs: list[tuple[float, float]], thresholds: dict[str, float]
) -> dict[str, Any]:
    base = [pair[0] for pair in pairs]
    synthid = [pair[1] for pair in pairs]
    return {
        "prompt_pairs": len(pairs),
        "base_mean": statistics.fmean(base),
        "synthid_mean": statistics.fmean(synthid),
        **_metric_vector(base, synthid, thresholds),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cell",
        action="append",
        nargs=4,
        metavar=("LABEL", "TOP_K", "TOP_P", "SCORES"),
        required=True,
    )
    parser.add_argument("--detector-report", type=Path, required=True)
    parser.add_argument("--prefix", default="200")
    parser.add_argument("--bootstrap-samples", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.cell) != 4:
        parser.error("--cell must be supplied exactly four times")
    if args.output.exists():
        raise ValueError(f"output already exists: {args.output}")

    detector_report = json.loads(args.detector_report.read_text(encoding="utf-8"))
    evaluation = detector_report["evaluation"][args.prefix]["paired_test"]
    thresholds = {
        target: result["threshold"]
        for target, result in evaluation["paired_validation_thresholds"].items()
    }
    cells: dict[tuple[int, float], dict[str, Any]] = {}
    prompt_sets = []
    for label, top_k_raw, top_p_raw, scores_raw in args.cell:
        cell = (int(top_k_raw), float(top_p_raw))
        if cell in cells:
            raise ValueError(f"duplicate factorial cell: {cell}")
        scores_path = Path(scores_raw)
        pairs, prompts = _pairs(scores_path)
        prompt_sets.append(prompts)
        cells[cell] = {
            "label": label,
            "scores": scores_path,
            "pairs": pairs,
            "eligible_metrics": _metrics(list(pairs.values()), thresholds),
        }
    top_ks = sorted({cell[0] for cell in cells})
    top_ps = sorted({cell[1] for cell in cells})
    if (
        len(top_ks) != 2
        or len(top_ps) != 2
        or set(cells) != {(top_k, top_p) for top_k in top_ks for top_p in top_ps}
    ):
        raise ValueError("cells do not form a complete 2x2 factorial")
    if any(prompts != prompt_sets[0] for prompts in prompt_sets[1:]):
        raise ValueError("factorial cells have different test prompt sets")
    common_ids = sorted(set.intersection(*(set(cell["pairs"]) for cell in cells.values())))
    if not common_ids:
        raise ValueError("factorial cells have no common eligible prompt pairs")

    common_metrics = {
        cell: _metrics([values["pairs"][prompt] for prompt in common_ids], thresholds)
        for cell, values in cells.items()
    }
    low_k, high_k = top_ks
    low_p, high_p = top_ps
    metric_vectors = {
        cell: {
            name: value
            for name, value in metrics.items()
            if name == "auroc" or name.startswith("fpr_at_") or name.startswith("tpr_at_")
        }
        for cell, metrics in common_metrics.items()
    }
    pairs_by_cell = {cell: values["pairs"] for cell, values in cells.items()}

    def metric_fn(
        _cell: tuple[int, float], pairs: list[tuple[float, float]]
    ) -> dict[str, float]:
        return _metric_vector(
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
            thresholds,
        )

    result = {
        "schema": "synthid-cross-sampling-factorial/v1",
        "prefix_tokens": int(args.prefix),
        "frozen_detector": {
            "report": str(args.detector_report),
            "report_sha256": _sha256(args.detector_report),
            "thresholds": thresholds,
            "threshold_calibration": "paper-sampling paired validation split",
        },
        "factor_levels": {"top_k": top_ks, "top_p": top_ps},
        "cohort": {
            "test_prompt_ids": len(prompt_sets[0]),
            "common_eligible_prompt_pairs": len(common_ids),
            "prompt_ids_sha256": hashlib.sha256(
                "".join(f"{prompt}\n" for prompt in sorted(prompt_sets[0])).encode()
            ).hexdigest(),
        },
        "cells": {
            values["label"]: {
                "top_k": cell[0],
                "top_p": cell[1],
                "all_eligible": values["eligible_metrics"],
                "common_pairs": common_metrics[cell],
                "scores": str(values["scores"]),
                "scores_sha256": _sha256(values["scores"]),
            }
            for cell, values in sorted(cells.items())
        },
        "contrasts_on_common_pairs": _contrasts(
            metric_vectors, low_k, high_k, low_p, high_p
        ),
        "paired_prompt_bootstrap": {
            "samples": args.bootstrap_samples,
            "seed": args.seed,
            "contrasts": _bootstrap_contrasts(
                prompt_ids=common_ids,
                pairs_by_cell=pairs_by_cell,
                metric_fn=metric_fn,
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
    try:
        os.link(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps({"output": str(args.output), "common_pairs": len(common_ids)}))


if __name__ == "__main__":
    main()
