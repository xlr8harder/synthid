#!/usr/bin/env python3
"""Stage the compact multi-detector Hugging Face model repository."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = "synthid-detector-release/v2"
GRID_REPORT_SCHEMA = "synthid-detector-grid-report/v1"
DATASET_EXPORT_SCHEMAS = {
    "synthid-wildchat-dataset-export/v1",
    "synthid-wildchat-dataset-export/v2",
}
MODEL_FILES = {
    "config.json",
    "model.safetensors",
    "sampling-table.int64le",
    "synthid-detector-bundle.json",
}
PRIVATE_FIELD_NAMES = {"keys", "watermark_keys", "private_keys"}


@dataclass(frozen=True)
class Variant:
    release_path: str
    detector_path: str
    detector_name: str
    key_id: str
    negative_description: str


VARIANTS = (
    Variant(
        "same-model-matched/key-a",
        "key-a",
        "same-model-matched-key-a",
        "key-a",
        "Unwatermarked Qwen responses to matched prompts",
    ),
    Variant(
        "same-model-matched/key-b",
        "key-b",
        "same-model-matched-key-b",
        "key-b",
        "Unwatermarked Qwen responses to matched prompts",
    ),
    Variant(
        "human-eli5-lfqa-test/key-a",
        "human-eli5-lfqa-test/key-a",
        "human-eli5-lfqa-key-a",
        "key-a",
        "Canonical highest-scored human LFQA answers",
    ),
    Variant(
        "human-eli5-lfqa-test/key-b",
        "human-eli5-lfqa-test/key-b",
        "human-eli5-lfqa-key-b",
        "key-b",
        "Canonical highest-scored human LFQA answers",
    ),
    Variant(
        "other-model-wildchat-original/key-a",
        "other-model-wildchat-original/key-a",
        "other-model-wildchat-key-a",
        "key-a",
        "Original heterogeneous WildChat assistant responses",
    ),
    Variant(
        "other-model-wildchat-original/key-b",
        "other-model-wildchat-original/key-b",
        "other-model-wildchat-key-b",
        "key-b",
        "Original heterogeneous WildChat assistant responses",
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _reject_private_fields(value: Any, location: str = "$") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in PRIVATE_FIELD_NAMES:
                raise ValueError(f"private key field at {location}.{key}")
            _reject_private_fields(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_private_fields(child, f"{location}[{index}]")


def _find_training_report(detector_dir: Path) -> Path:
    corrected = detector_dir / "report-split-corrected.json"
    return corrected if corrected.exists() else detector_dir / "report.json"


def _format_rate(value: float | None) -> str:
    return "-" if value is None else f"{value:.3%}"


def _validate_grid_report(report: dict[str, Any]) -> None:
    if report.get("schema") != GRID_REPORT_SCHEMA:
        raise ValueError(f"unexpected detector-grid schema: {report.get('schema')!r}")
    contract = report.get("table_contract")
    if not isinstance(contract, dict):
        raise ValueError("detector-grid report is missing its table contract")
    if contract.get("prefix_tokens") != 200:
        raise ValueError("release table must use 200 visible tokens")
    if contract.get("validation_target_fpr") != 0.01:
        raise ValueError("release table must use the 1% validation-FPR operating point")
    rows = report.get("table_rows")
    detectors = report.get("detectors")
    if not isinstance(rows, list) or not isinstance(detectors, dict):
        raise ValueError("detector-grid report is missing rows or detectors")
    expected = {variant.detector_name for variant in VARIANTS}
    if set(detectors) != expected:
        raise ValueError(
            "detector-grid detector set differs from release variants: "
            f"expected={sorted(expected)} actual={sorted(detectors)}"
        )
    cohort_count = len(report.get("spec", {}).get("cohorts", {}))
    if cohort_count < 2:
        raise ValueError("detector-grid report has no cohort declaration")
    for detector_name in sorted(expected):
        detector_rows = [row for row in rows if row.get("detector") == detector_name]
        if len(detector_rows) != cohort_count:
            raise ValueError(
                f"{detector_name} has {len(detector_rows)} table rows; "
                f"expected {cohort_count}"
            )
        thresholds = {row.get("threshold") for row in detector_rows}
        if len(thresholds) != 1:
            raise ValueError(f"{detector_name} does not use one fixed threshold")
        for row in detector_rows:
            tdr = row.get("true_detection_rate")
            fpr = row.get("false_positive_rate")
            if (tdr is None) == (fpr is None):
                raise ValueError(
                    f"{detector_name}/{row.get('evaluation_dataset')} must report "
                    "exactly one of true_detection_rate and false_positive_rate"
                )


def _dataset_provenance(
    dataset_export_path: Path,
    sampling_profile: str,
) -> dict[str, Any]:
    export = _load_json(dataset_export_path)
    _reject_private_fields(export)
    if export.get("schema") not in DATASET_EXPORT_SCHEMAS:
        raise ValueError(f"unexpected dataset-export schema: {export.get('schema')!r}")
    if export.get("complete") is not True:
        raise ValueError("detector release requires a complete dataset export")
    if export.get("counts", {}).get("missing_rows") != 0:
        raise ValueError("detector release dataset export has missing rows")

    configuration = export.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("dataset export has no configuration")
    generation_contract = configuration.get("generation_contract")
    dataset_configs = configuration.get("dataset_configs")
    if not isinstance(generation_contract, dict) or not isinstance(
        dataset_configs, dict
    ):
        raise ValueError("dataset export lacks generation or dataset configuration")
    effective = generation_contract.get("effective_sampling_fields")
    if not isinstance(effective, dict):
        # The v1 Qwen-default export predates the redundant effective-fields block.
        base = dataset_configs.get("qwen_unwatermarked", {})
        effective = {name: base.get(name) for name in ("temperature", "top_k", "top_p")}
        effective["min_p"] = 0.0
    required = {"temperature", "top_k", "top_p", "min_p"}
    if set(effective) != required or any(effective[name] is None for name in required):
        raise ValueError(f"incomplete effective sampling fields: {effective!r}")

    table = generation_contract.get("sampling_table")
    if not isinstance(table, dict) or not table.get("sha256"):
        raise ValueError("dataset export lacks a frozen sampling-table hash")
    return {
        "sampling_profile": sampling_profile,
        "dataset_export_schema": export["schema"],
        "dataset_export_sha256": _sha256(dataset_export_path),
        "exported_rows": export["counts"].get("exported_rows"),
        "model": generation_contract.get("model"),
        "model_revision": generation_contract.get("model_revision"),
        "model_dtype": generation_contract.get("model_dtype"),
        "max_tokens": generation_contract.get("max_tokens"),
        "effective_sampling_fields": effective,
        "sampling_table": table,
        "dataset_configs": dataset_configs,
    }


def _model_card(
    variants: list[dict[str, Any]],
    table_rows: list[dict[str, Any]],
    dataset_repo: str,
    code_repo: str,
    model_repo: str,
    provenance: dict[str, Any] | None,
) -> str:
    release_paths = {row["detector_name"]: row["release_path"] for row in variants}
    table = [
        "| Detector bundle | Trained negative | Trained positive | Evaluation dataset | N | True detection rate | False positive rate |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for row in table_rows:
        table.append(
            "| `{bundle}` | `{negative}` | `{positive}` | `{evaluation}` | "
            "{count} | {tdr} | {fpr} |".format(
                bundle=release_paths[row["detector"]],
                negative=row["training_negative"],
                positive=row["training_positive"],
                evaluation=row["evaluation_dataset"],
                count=row["test_rows"],
                tdr=_format_rate(row["true_detection_rate"]),
                fpr=_format_rate(row["false_positive_rate"]),
            )
        )
    profile = "unspecified"
    generation_lines = "Sampler provenance was not supplied while staging."
    if provenance is not None:
        profile = provenance["sampling_profile"]
        sampling = provenance["effective_sampling_fields"]
        generation_lines = "\n".join(
            [
                f"- Model revision: `{provenance['model_revision']}`",
                f"- Native dtype: `{provenance['model_dtype']}`",
                f"- Maximum generated tokens: `{provenance['max_tokens']}`",
                f"- Temperature: `{sampling['temperature']}`",
                f"- Top-k: `{sampling['top_k']}`",
                f"- Top-p: `{sampling['top_p']}`",
                f"- Min-p: `{sampling['min_p']}`",
                f"- Sampling-table SHA-256: `{provenance['sampling_table']['sha256']}`",
            ]
        )
    return f"""---
library_name: transformers
license: mit
tags:
- synthid
- text-watermarking
- watermark-detection
---

# Qwen3-4B SynthID detector family

This repository contains independently loadable Bayesian SynthID detector
bundles for `Qwen/Qwen3-4B-Instruct-2507`. The generated response corpus is
[`{dataset_repo}`](https://huggingface.co/datasets/{dataset_repo}); training,
generation, vLLM integration, and evaluation code is in
[`{code_repo}`](https://github.com/{code_repo}).

The Nature paper proposes several g-value scoring functions and uses the
Bayesian scorer for its default SynthID experiments. A post-release amendment
compares these learned models with Google's official training-free weighted
mean and the simple mean on the identical 200-token transfer grid. The reports
and per-sample raw scores are under `analysis/`; methodology and interpretation
are in
[`DETECTOR_SCORE_FAMILY_AMENDMENT.md`](https://github.com/{code_repo}/blob/main/docs/DETECTOR_SCORE_FAMILY_AMENDMENT.md).

## Generation profile: `{profile}`

{generation_lines}

Sampler settings are part of the detector provenance: these classifiers were
fit on this profile and should not be described as sampler-independent merely
because the watermark key and sampling table are unchanged.

## Fixed operating-point transfer grid

Every detector selected one threshold on its own training-negative validation
split at a target false-positive rate of 1%. The same threshold was then
applied unchanged to all held-out test cohorts at 200 visible tokens.
Matching-key Qwen rows report true detection rate and a dash for FPR. All
other rows—including unwatermarked Qwen, the other watermark key, human ELI5,
and original WildChat responses—report FPR and a dash for true detection rate.

{chr(10).join(table)}

The human-ELI5 and original-WildChat variants are not pure watermark-only
classifiers: their positive and negative classes also differ by model and
domain. Use `same-model-matched/*` for the clean incremental watermark
comparison. `detector-grid-report.json` contains the other evaluated lengths
and operating points; `operating-point-table.csv` is the machine-readable
version of the table above.

## Loading

```python
from transformers import BayesianDetectorModel

detector = BayesianDetectorModel.from_pretrained(
    "{model_repo}",
    subfolder="same-model-matched/key-a/model",
)
```

The model weights and sampling table do not contain the private watermark key.
Scoring token IDs requires the matching experiment key to recompute SynthID
g-values. The two experiment-only keys are intentionally public for exact
reproduction and must not be reused for deployment:

- [`key-a.json`](https://github.com/{code_repo}/blob/main/reference/experiment-keys/key-a.json)
- [`key-b.json`](https://github.com/{code_repo}/blob/main/reference/experiment-keys/key-b.json)

Their original pre-generation commitments are included in every bundle.

These artifacts are for research evaluation, not production provenance or
adversarially robust attribution.
"""


def stage(
    detector_root: Path,
    grid_root: Path,
    output_dir: Path,
    dataset_repo: str,
    code_repo: str,
    sampling_profile: str = "unspecified",
    dataset_export_path: Path | None = None,
    model_repo: str = "xlr8harder/synthid-qwen3-4b-instruct-2507-detectors",
) -> dict[str, Any]:
    if output_dir.exists():
        raise ValueError(f"output directory already exists: {output_dir}")
    grid_report_path = grid_root / "report.json"
    grid_table_csv = grid_root / "operating-point-table.csv"
    grid_table_md = grid_root / "operating-point-table.md"
    for required in (grid_report_path, grid_table_csv, grid_table_md):
        if not required.is_file():
            raise ValueError(f"missing detector-grid release input: {required}")
    grid_report = _load_json(grid_report_path)
    _reject_private_fields(grid_report)
    _validate_grid_report(grid_report)
    provenance = (
        _dataset_provenance(dataset_export_path, sampling_profile)
        if dataset_export_path is not None
        else None
    )

    temporary = output_dir.parent / f".{output_dir.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir(parents=True)
    staged_variants: list[dict[str, Any]] = []
    try:
        for variant in VARIANTS:
            source = detector_root / variant.detector_path
            model_source = source / "model"
            actual_files = {
                path.name for path in model_source.iterdir() if path.is_file()
            }
            if actual_files != MODEL_FILES:
                raise ValueError(
                    f"unexpected model files for {variant.release_path}: "
                    f"expected={sorted(MODEL_FILES)} actual={sorted(actual_files)}"
                )
            training_report = _find_training_report(source)
            if not training_report.is_file():
                raise ValueError(f"missing release input: {training_report}")
            _reject_private_fields(_load_json(training_report))
            bundle = _load_json(model_source / "synthid-detector-bundle.json")
            _reject_private_fields(bundle)
            if bundle.get("private_watermark_keys_in_bundle") is not False:
                raise ValueError(f"unsafe detector bundle: {model_source}")
            if provenance is not None:
                dataset_config = provenance["dataset_configs"].get(
                    f"qwen_synthid_{variant.key_id.replace('-', '_')}"
                )
                expected_commitment = (
                    dataset_config.get("commitment")
                    if isinstance(dataset_config, dict)
                    else None
                )
                if bundle.get("watermark_commitment") != expected_commitment:
                    raise ValueError(
                        f"detector/dataset commitment mismatch for {variant.release_path}: "
                        f"detector={bundle.get('watermark_commitment')} "
                        f"dataset={expected_commitment}"
                    )
                if (
                    bundle.get("sampling_table", {}).get("sha256")
                    != provenance["sampling_table"]["sha256"]
                ):
                    raise ValueError(
                        f"detector/dataset sampling-table mismatch for {variant.release_path}"
                    )

            destination = temporary / variant.release_path
            model_destination = destination / "model"
            model_destination.mkdir(parents=True)
            for filename in sorted(MODEL_FILES):
                shutil.copy2(model_source / filename, model_destination / filename)
            shutil.copy2(training_report, destination / "training-report.json")

            detector_report = grid_report["detectors"][variant.detector_name]
            detector_rows = [
                row
                for row in grid_report["table_rows"]
                if row["detector"] == variant.detector_name
            ]
            evaluation_summary = {
                "schema": "synthid-detector-evaluation-summary/v1",
                "detector": variant.detector_name,
                "table_contract": grid_report["table_contract"],
                "training_negative": detector_report["training_negative"],
                "training_positive": detector_report["training_positive"],
                "positive_cohorts": detector_report["positive_cohorts"],
                "operating_points": detector_report["operating_points"],
                "table_rows": detector_rows,
            }
            (destination / "evaluation-summary.json").write_text(
                json.dumps(evaluation_summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            staged_variants.append(
                {
                    "release_path": variant.release_path,
                    "detector_name": variant.detector_name,
                    "key_id": variant.key_id,
                    "training_negative": detector_report["training_negative"],
                    "training_positive": detector_report["training_positive"],
                    "negative_description": variant.negative_description,
                    "watermark_commitment": bundle["watermark_commitment"],
                    "table_rows": detector_rows,
                }
            )

        shutil.copy2(grid_report_path, temporary / "detector-grid-report.json")
        shutil.copy2(grid_table_csv, temporary / "operating-point-table.csv")
        shutil.copy2(grid_table_md, temporary / "operating-point-table.md")
        (temporary / "README.md").write_text(
            _model_card(
                staged_variants,
                grid_report["table_rows"],
                dataset_repo,
                code_repo,
                model_repo,
                provenance,
            ),
            encoding="utf-8",
        )

        files = {}
        for path in sorted(temporary.rglob("*")):
            if path.is_file():
                relative = str(path.relative_to(temporary))
                files[relative] = {
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
        manifest = {
            "schema": SCHEMA,
            "dataset_repo": dataset_repo,
            "model_repo": model_repo,
            "code_repo": code_repo,
            "sampling_profile": sampling_profile,
            "dataset_provenance": provenance,
            "private_watermark_keys_in_release": False,
            "experiment_keys_disclosed_in_code_repo": True,
            "disclosed_key_files": {
                "key-a": "reference/experiment-keys/key-a.json",
                "key-b": "reference/experiment-keys/key-b.json",
            },
            "table_contract": grid_report["table_contract"],
            "variants": staged_variants,
            "files": files,
        }
        (temporary / "release-manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.rename(temporary, output_dir)
        return manifest
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detector-root", type=Path, required=True)
    parser.add_argument("--grid-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset-repo",
        default="xlr8harder/synthid-qwen3-4b-instruct-2507-wildchat",
    )
    parser.add_argument("--code-repo", default="xlr8harder/synthid")
    parser.add_argument(
        "--model-repo",
        default="xlr8harder/synthid-qwen3-4b-instruct-2507-detectors",
    )
    parser.add_argument(
        "--sampling-profile",
        default="unspecified",
        help="Stable public name for the generator sampling profile",
    )
    parser.add_argument(
        "--dataset-export",
        type=Path,
        help="Dataset export manifest used to verify sampler, table, and commitments",
    )
    args = parser.parse_args()
    manifest = stage(
        args.detector_root,
        args.grid_root,
        args.output_dir,
        args.dataset_repo,
        args.code_repo,
        args.sampling_profile,
        args.dataset_export,
        args.model_repo,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "variants": len(manifest["variants"]),
                "files": len(manifest["files"]) + 1,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
