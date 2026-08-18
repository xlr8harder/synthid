from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_SCRIPT = Path(__file__).parents[1] / "scripts" / "stage_detector_release.py"
_SPEC = importlib.util.spec_from_file_location("stage_detector_release", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_stage_uses_fixed_operating_point_grid(tmp_path: Path) -> None:
    detector_root = tmp_path / "detectors"
    detector_names = []
    table_rows = []
    detectors = {}
    for variant in _MODULE.VARIANTS:
        detector_names.append(variant.detector_name)
        model_dir = detector_root / variant.detector_path / "model"
        model_dir.mkdir(parents=True)
        for filename in _MODULE.MODEL_FILES - {"synthid-detector-bundle.json"}:
            (model_dir / filename).write_bytes(b"model-data")
        _write_json(
            model_dir / "synthid-detector-bundle.json",
            {
                "private_watermark_keys_in_bundle": False,
                "watermark_commitment": f"commit-{variant.key_id}",
            },
        )
        _write_json(detector_root / variant.detector_path / "report.json", {})
        negative = f"negative-{variant.detector_name}"
        positive = f"positive-{variant.detector_name}"
        detectors[variant.detector_name] = {
            "training_negative": negative,
            "training_positive": positive,
            "positive_cohorts": [positive],
            "operating_points": {"200": {"thresholds": {"0.01": 0.5}}},
        }
        table_rows.extend(
            [
                {
                    "detector": variant.detector_name,
                    "training_negative": negative,
                    "training_positive": positive,
                    "evaluation_dataset": negative,
                    "test_rows": 10,
                    "threshold": 0.5,
                    "true_detection_rate": None,
                    "false_positive_rate": 0.01,
                },
                {
                    "detector": variant.detector_name,
                    "training_negative": negative,
                    "training_positive": positive,
                    "evaluation_dataset": positive,
                    "test_rows": 10,
                    "threshold": 0.5,
                    "true_detection_rate": 0.9,
                    "false_positive_rate": None,
                },
            ]
        )

    grid_root = tmp_path / "grid"
    grid_root.mkdir()
    _write_json(
        grid_root / "report.json",
        {
            "schema": _MODULE.GRID_REPORT_SCHEMA,
            "table_contract": {
                "prefix_tokens": 200,
                "validation_target_fpr": 0.01,
            },
            "spec": {"cohorts": {"negative": {}, "positive": {}}},
            "detectors": detectors,
            "table_rows": table_rows,
        },
    )
    (grid_root / "operating-point-table.csv").write_text("header\n", encoding="utf-8")
    (grid_root / "operating-point-table.md").write_text("table\n", encoding="utf-8")

    output = tmp_path / "release"
    manifest = _MODULE.stage(
        detector_root,
        grid_root,
        output,
        "owner/dataset",
        "owner/code",
    )

    assert len(manifest["variants"]) == len(detector_names)
    card = (output / "README.md").read_text(encoding="utf-8")
    assert "True detection rate | False positive rate" in card
    assert "90.000% | -" in card
    assert "- | 1.000%" in card
    assert (output / "detector-grid-report.json").is_file()
    for variant in _MODULE.VARIANTS:
        assert (output / variant.release_path / "evaluation-summary.json").is_file()


def test_stage_binds_detectors_to_dataset_sampler_and_commitments(tmp_path: Path) -> None:
    detector_root = tmp_path / "detectors"
    table_rows = []
    detectors = {}
    for variant in _MODULE.VARIANTS:
        model_dir = detector_root / variant.detector_path / "model"
        model_dir.mkdir(parents=True)
        for filename in _MODULE.MODEL_FILES - {"synthid-detector-bundle.json"}:
            (model_dir / filename).write_bytes(b"model-data")
        _write_json(
            model_dir / "synthid-detector-bundle.json",
            {
                "private_watermark_keys_in_bundle": False,
                "watermark_commitment": f"commit-{variant.key_id}",
                "sampling_table": {"sha256": "table-sha"},
            },
        )
        _write_json(detector_root / variant.detector_path / "report.json", {})
        negative = f"negative-{variant.detector_name}"
        positive = f"positive-{variant.detector_name}"
        detectors[variant.detector_name] = {
            "training_negative": negative,
            "training_positive": positive,
            "positive_cohorts": [positive],
            "operating_points": {"200": {"thresholds": {"0.01": 0.5}}},
        }
        for evaluation, tdr, fpr in ((negative, None, 0.01), (positive, 0.9, None)):
            table_rows.append(
                {
                    "detector": variant.detector_name,
                    "training_negative": negative,
                    "training_positive": positive,
                    "evaluation_dataset": evaluation,
                    "test_rows": 10,
                    "threshold": 0.5,
                    "true_detection_rate": tdr,
                    "false_positive_rate": fpr,
                }
            )

    grid_root = tmp_path / "grid"
    grid_root.mkdir()
    _write_json(
        grid_root / "report.json",
        {
            "schema": _MODULE.GRID_REPORT_SCHEMA,
            "table_contract": {"prefix_tokens": 200, "validation_target_fpr": 0.01},
            "spec": {"cohorts": {"negative": {}, "positive": {}}},
            "detectors": detectors,
            "table_rows": table_rows,
        },
    )
    (grid_root / "operating-point-table.csv").write_text("header\n", encoding="utf-8")
    (grid_root / "operating-point-table.md").write_text("table\n", encoding="utf-8")

    dataset_export = tmp_path / "dataset-export.json"
    _write_json(
        dataset_export,
        {
            "schema": "synthid-wildchat-dataset-export/v2",
            "complete": True,
            "counts": {"missing_rows": 0, "exported_rows": 120000},
            "configuration": {
                "generation_contract": {
                    "model": "Qwen/Qwen3-4B-Instruct-2507",
                    "model_revision": "revision",
                    "model_dtype": "bfloat16",
                    "max_tokens": 4096,
                    "effective_sampling_fields": {
                        "temperature": 0.7,
                        "top_k": 100,
                        "top_p": 1.0,
                        "min_p": 0.0,
                    },
                    "sampling_table": {"sha256": "table-sha"},
                },
                "dataset_configs": {
                    "qwen_unwatermarked": {},
                    "qwen_synthid_key_a": {"commitment": "commit-key-a"},
                    "qwen_synthid_key_b": {"commitment": "commit-key-b"},
                },
            },
        },
    )

    output = tmp_path / "release"
    manifest = _MODULE.stage(
        detector_root,
        grid_root,
        output,
        "owner/dataset",
        "owner/code",
        "synthid-paper",
        dataset_export,
        "owner/detectors",
    )
    assert manifest["sampling_profile"] == "synthid-paper"
    assert manifest["dataset_provenance"]["effective_sampling_fields"]["top_k"] == 100
    card = (output / "README.md").read_text(encoding="utf-8")
    assert "Generation profile: `synthid-paper`" in card
    assert "Top-p: `1.0`" in card
    assert '"owner/detectors"' in card


def test_dataset_provenance_records_sampling_profile(tmp_path: Path) -> None:
    export = tmp_path / "dataset-export.json"
    _write_json(
        export,
        {
            "schema": "synthid-wildchat-dataset-export/v2",
            "complete": True,
            "counts": {"missing_rows": 0, "exported_rows": 1},
            "configuration": {
                "generation_contract": {
                    "effective_sampling_fields": {
                        "temperature": 0.7,
                        "top_k": 100,
                        "top_p": 1.0,
                        "min_p": 0.0,
                    },
                    "sampling_table": {"sha256": "table-sha"},
                },
                "dataset_configs": {},
            },
        },
    )
    provenance = _MODULE._dataset_provenance(export, "synthid-paper")
    assert provenance["dataset_configs"] == {}
    assert provenance["sampling_profile"] == "synthid-paper"
    assert provenance["effective_sampling_fields"]["top_k"] == 100
