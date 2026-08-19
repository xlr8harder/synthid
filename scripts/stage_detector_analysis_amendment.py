#!/usr/bin/env python3
"""Stage the public score-family amendment for the detector Hub repository."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BAYESIAN_SCHEMA = "synthid-detector-grid-report/v1"
TRAINING_FREE_SCHEMA = "synthid-training-free-detector-grid-report/v1"
COMPARISON_SCHEMA = "synthid-detector-score-family-comparison/v1"
MANIFEST_SCHEMA = "synthid-detector-analysis-amendment/v1"


def _load(path: Path, schema: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != schema:
        raise ValueError(f"unexpected schema in {path}: {value.get('schema')!r}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise ValueError(f"missing analysis source file: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _copy_tree(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise ValueError(f"missing analysis source directory: {source}")
    shutil.copytree(source, destination)


def stage(
    bayesian_dir: Path,
    training_free_dir: Path,
    comparison_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        raise ValueError(f"output directory already exists: {output_dir}")
    bayesian = _load(bayesian_dir / "report.json", BAYESIAN_SCHEMA)
    training_free = _load(training_free_dir / "report.json", TRAINING_FREE_SCHEMA)
    comparison = _load(comparison_dir / "report.json", COMPARISON_SCHEMA)
    if bayesian.get("table_contract", {}).get("prefix_tokens") != 200:
        raise ValueError("Bayesian source is not the 200-token release grid")
    if training_free.get("contract", {}).get("prefix_tokens") != 200:
        raise ValueError("training-free source is not the 200-token grid")
    if comparison.get("contract", {}).get("prefix_tokens") != 200:
        raise ValueError("comparison source is not the 200-token grid")
    if not {"source", "commit"} <= set(training_free.get("official_reference", {})):
        raise ValueError("training-free report lacks its official source pin")

    temporary = output_dir.parent / f".{output_dir.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir(parents=True)
    try:
        bayesian_output = temporary / "bayesian-v1"
        training_free_output = temporary / "training-free-mean-v1"
        comparison_output = temporary / "score-family-comparison-v2"
        for filename in (
            "report.json",
            "operating-point-table.csv",
            "operating-point-table.md",
        ):
            _copy_file(bayesian_dir / filename, bayesian_output / filename)
            _copy_file(training_free_dir / filename, training_free_output / filename)
        _copy_tree(bayesian_dir / "scores", bayesian_output / "scores")
        _copy_tree(training_free_dir / "scores", training_free_output / "scores")
        for filename in ("report.json", "summary.csv", "summary.md"):
            _copy_file(comparison_dir / filename, comparison_output / filename)

        readme = """# SynthID detector score-family amendment

This directory extends the initial six-detector release with a like-for-like
comparison of three score families at 200 visible tokens:

- `bayesian-v1/`: the released learned Bayesian detector scores;
- `training-free-mean-v1/`: Google's official weighted mean and the simple
  unweighted mean, including raw per-sample scores and unmasked-position
  counts; and
- `score-family-comparison-v2/`: the joined 18-row comparison and negative
  score-distribution shifts.

Each threshold is calibrated only on its declared validation-negative split
at a target 1% FPR and is frozen across held-out tests. The training-free report
also includes 2,000-draw calibration-plus-test bootstrap intervals.

Methodology, results, limitations, and graphics:
https://github.com/xlr8harder/synthid/blob/main/docs/DETECTOR_SCORE_FAMILY_AMENDMENT.md
"""
        (temporary / "README.md").write_text(readme, encoding="utf-8")

        files = []
        for path in sorted(temporary.rglob("*")):
            if path.is_file():
                files.append(
                    {
                        "path": str(path.relative_to(temporary)),
                        "bytes": path.stat().st_size,
                        "sha256": _sha256(path),
                    }
                )
        manifest = {
            "schema": MANIFEST_SCHEMA,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "prefix_tokens": 200,
            "validation_target_fpr": 0.01,
            "files": files,
            "total_bytes_excluding_manifest": sum(item["bytes"] for item in files),
        }
        manifest_path = temporary / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.rename(temporary, output_dir)
        return manifest
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bayesian-dir", type=Path, required=True)
    parser.add_argument("--training-free-dir", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = stage(
        args.bayesian_dir,
        args.training_free_dir,
        args.comparison_dir,
        args.output_dir,
    )
    print(
        json.dumps(
            {
                "output": str(args.output_dir),
                "files": len(manifest["files"]),
                "bytes": manifest["total_bytes_excluding_manifest"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
