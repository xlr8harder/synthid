#!/usr/bin/env python3
"""Compare aligned release exports generated with two sampling profiles."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = "synthid-sampling-profile-comparison/v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(
    export_dir: Path,
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    manifest_path = export_dir / "dataset-export.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") not in {
        "synthid-wildchat-dataset-export/v1",
        "synthid-wildchat-dataset-export/v2",
    }:
        raise ValueError(f"unexpected export schema: {manifest_path}")
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    effective_sampling: dict[str, Any] | None = None
    for relative in sorted(manifest.get("artifacts", {})):
        if not relative.endswith(".jsonl"):
            continue
        path = export_dir / relative
        for line_number, line in enumerate(path.open(encoding="utf-8"), 1):
            row = json.loads(line)
            if row.get("schema") not in {
                "synthid-wildchat-dataset-row/v1",
                "synthid-wildchat-dataset-row/v2",
            }:
                raise ValueError(f"unexpected row schema: {path}:{line_number}")
            row_sampling = row.get("sampling_parameters", {})
            selected_sampling = {
                "temperature": row_sampling.get("temperature"),
                "top_k": row_sampling.get("top_k"),
                "top_p": row_sampling.get("top_p"),
                "min_p": row_sampling.get("min_p", 0.0),
            }
            if effective_sampling is None:
                effective_sampling = selected_sampling
            elif selected_sampling != effective_sampling:
                raise ValueError(f"effective sampling differs at {path}:{line_number}")
            key = (row["dataset_config"], row["split"], row["prompt_id"])
            if key in rows:
                raise ValueError(f"duplicate row identity: {key}")
            rows[key] = row
    return rows, {
        "path": str(export_dir),
        "manifest_sha256": _sha256(manifest_path),
        "sampling_parameters": effective_sampling,
    }


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise ValueError("cannot summarize an empty sequence")
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _summary(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "min": min(values),
        "p10": _percentile(values, 0.10),
        "p50": _percentile(values, 0.50),
        "p90": _percentile(values, 0.90),
        "p95": _percentile(values, 0.95),
        "p99": _percentile(values, 0.99),
        "max": max(values),
        "mean": statistics.fmean(values),
    }


def build_report(baseline_dir: Path, candidate_dir: Path) -> dict[str, Any]:
    baseline, baseline_source = _load(baseline_dir)
    candidate, candidate_source = _load(candidate_dir)
    if baseline.keys() != candidate.keys():
        missing = sorted(baseline.keys() - candidate.keys())[:5]
        extra = sorted(candidate.keys() - baseline.keys())[:5]
        raise ValueError(f"export row identities differ: missing={missing}, extra={extra}")

    grouped: dict[tuple[str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for key in sorted(baseline):
        left = baseline[key]
        right = candidate[key]
        for field in ("dataset_config", "split", "prompt_id", "sampling_seed"):
            if left[field] != right[field]:
                raise ValueError(f"aligned row differs in {field}: {key}")
        config = left["dataset_config"]
        condition = left["condition"]
        if condition != right["condition"]:
            raise ValueError(f"aligned row differs in condition: {key}")
        grouped[(config, "all")].append((left, right))
        grouped[(config, condition)].append((left, right))

    cohorts: dict[str, Any] = {}
    for (config, condition), pairs in sorted(grouped.items()):
        left_tokens = [float(left["token_count"]) for left, _ in pairs]
        right_tokens = [float(right["token_count"]) for _, right in pairs]
        deltas = [right - left for left, right in zip(left_tokens, right_tokens, strict=True)]
        left_caps = [bool(left["cap_truncated"]) for left, _ in pairs]
        right_caps = [bool(right["cap_truncated"]) for _, right in pairs]
        cohorts[f"{config}/{condition}"] = {
            "n": len(pairs),
            "baseline_mean_tokens": statistics.fmean(left_tokens),
            "candidate_mean_tokens": statistics.fmean(right_tokens),
            "candidate_minus_baseline_tokens": _summary(deltas),
            "baseline_cap_rate": sum(left_caps) / len(pairs),
            "candidate_cap_rate": sum(right_caps) / len(pairs),
            "cap_discordant": sum(
                left != right for left, right in zip(left_caps, right_caps, strict=True)
            ),
            "exact_response_text_rate": sum(
                left["response_text"] == right["response_text"]
                for left, right in pairs
            )
            / len(pairs),
        }

    return {
        "schema": SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "baseline": baseline_source,
        "candidate": candidate_source,
        "aligned_rows": len(baseline),
        "cohorts": cohorts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-export", type=Path, required=True)
    parser.add_argument("--candidate-export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.baseline_export, args.candidate_export)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
