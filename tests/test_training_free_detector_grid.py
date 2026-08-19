from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).parents[1] / "scripts" / "run_training_free_detector_grid.py"
sys.path.insert(0, str(_SCRIPT.parent))
_SPEC = importlib.util.spec_from_file_location(
    "run_training_free_detector_grid", _SCRIPT
)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def _declaration(config: str, key: str, negative: str) -> dict[str, object]:
    return {
        "model": "unused",
        "watermark_config": config,
        "training_negative": negative,
        "training_positive": f"qwen-key-{key}-matched",
        "positive_cohorts": [
            f"qwen-key-{key}-matched",
            f"qwen-key-{key}-unmatched",
        ],
    }


def test_infer_key_groups_preserves_calibration_and_positive_contracts(
    tmp_path: Path,
) -> None:
    spec = {
        "detectors": {
            "same-a": _declaration("a.json", "a", "base"),
            "human-a": _declaration("a.json", "a", "human"),
            "same-b": _declaration("b.json", "b", "base"),
        }
    }

    groups = _MODULE._infer_key_groups(spec, tmp_path)

    assert set(groups) == {"key-a", "key-b"}
    assert groups["key-a"]["calibration_negatives"] == ["base", "human"]
    assert groups["key-a"]["positive_cohorts"] == [
        "qwen-key-a-matched",
        "qwen-key-a-unmatched",
    ]


def test_infer_key_groups_rejects_conflicting_positive_contract(
    tmp_path: Path,
) -> None:
    first = _declaration("a.json", "a", "base")
    second = _declaration("a.json", "a", "human")
    second["positive_cohorts"] = ["qwen-key-a-matched"]
    spec = {"detectors": {"one": first, "two": second}}

    with pytest.raises(ValueError, match="disagree"):
        _MODULE._infer_key_groups(spec, tmp_path)


def test_threshold_and_rate_use_strict_greater_than() -> None:
    values = list(map(float, range(101)))
    threshold = _MODULE._threshold(values, 0.01)

    assert threshold == 99.0
    hits, rate, _ = _MODULE._positive_call(values, threshold)
    assert hits == 1
    assert rate == pytest.approx(1 / 101)


def test_bootstrap_is_deterministic_and_order_stable() -> None:
    values = list(np.linspace(0, 1, 50))
    first = _MODULE._bootstrap_thresholds(
        values, target_fpr=0.01, resamples=100, seed=17, chunk_size=13
    )
    second = _MODULE._bootstrap_thresholds(
        values, target_fpr=0.01, resamples=100, seed=17, chunk_size=13
    )

    np.testing.assert_array_equal(first, second)


def test_public_config_mapping_parser_rejects_malformed_or_duplicate() -> None:
    assert _MODULE._parse_key_paths(["key-a=a.json"]) == {"key-a": Path("a.json")}
    with pytest.raises(ValueError, match="KEY=PATH"):
        _MODULE._parse_key_paths(["a.json"])
    with pytest.raises(ValueError, match="duplicate"):
        _MODULE._parse_key_paths(["key-a=a.json", "key-a=b.json"])


def test_tiny_grid_preserves_raw_scores_and_frozen_thresholds(
    tmp_path: Path,
) -> None:
    rows = [
        {"id": str(index), "token_ids": list(range(index + 1, index + 13))}
        for index in range(8)
    ]
    cohorts = {}
    for name in (
        "base",
        "qwen-key-a-matched",
        "qwen-key-a-unmatched",
        "qwen-key-b-matched",
        "qwen-key-b-unmatched",
    ):
        cohorts[name] = {}
        for partition in ("validation", "test"):
            path = tmp_path / f"{name}-{partition}.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            cohorts[name][partition] = {"input": path.name}

    config = {
        "ngram_len": 3,
        "keys": [11, 23, 37],
        "sampling_table_size": 64,
        "sampling_table_seed": 0,
        "context_history_size": 16,
    }
    for key in ("a", "b"):
        (tmp_path / f"{key}.json").write_text(
            json.dumps({"config": config}), encoding="utf-8"
        )
    table_path = tmp_path / "table.int64le"
    np.asarray([index % 2 for index in range(64)], dtype="<i8").tofile(table_path)
    spec = {
        "schema": "synthid-detector-grid-spec/v1",
        "cohorts": cohorts,
        "detectors": {
            "same-model-key-a": _declaration("a.json", "a", "base"),
            "same-model-key-b": _declaration("b.json", "b", "base"),
        },
        "token_ids_field": "token_ids",
        "text_field": "response_text",
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    output_dir = tmp_path / "output"

    report = _MODULE.run(
        spec_path,
        table_path,
        output_dir,
        device=_MODULE.torch.device("cpu"),
        batch_size=4,
        prefix_tokens=10,
        target_fpr=0.25,
        bootstrap_resamples=100,
        bootstrap_seed=7,
    )

    assert report["schema"] == _MODULE.REPORT_SCHEMA
    assert len(report["calibrations"]) == 4
    assert len(report["table_rows"]) == 20
    raw = (output_dir / "scores/key-a/base-test.jsonl").read_text(encoding="utf-8")
    assert '"unmasked_positions"' in raw
    assert '"weighted_mean"' in raw
    calibration = report["calibrations"]["weighted_mean-base-key-a"]
    assert calibration["validation_negative_rows"] == 8
    assert set(calibration["evaluations"]) == set(cohorts)
