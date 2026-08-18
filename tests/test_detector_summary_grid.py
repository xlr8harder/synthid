from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[1] / "scripts" / "render_detector_summary_grid.py"
_SPEC = importlib.util.spec_from_file_location("render_detector_summary_grid", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def _cohort(role: str, rows: int, rate: float) -> dict:
    return {
        "role": role,
        "test_rows": rows,
        "positive_call_rate": {"0.01": rate},
    }


def _report() -> dict:
    cohort_names = [
        "base-matched",
        "base-unmatched",
        "key-a-matched",
        "key-a-unmatched",
        "key-b-matched",
        "key-b-unmatched",
        "human",
    ]
    key_a_cohorts = {
        "base-matched": _cohort("negative", 4, 0.25),
        "base-unmatched": _cohort("negative", 2, 0.0),
        "key-a-matched": _cohort("watermarked_positive", 4, 0.75),
        "key-a-unmatched": _cohort("watermarked_positive", 2, 0.5),
        "key-b-matched": _cohort("negative", 4, 0.25),
        "key-b-unmatched": _cohort("negative", 2, 0.5),
        "human": _cohort("negative", 5, 0.0),
    }
    key_b_cohorts = {
        name: {
            **cohort,
            "role": (
                "watermarked_positive" if name.startswith("key-b-") else "negative"
            ),
        }
        for name, cohort in key_a_cohorts.items()
    }
    for name in ("key-a-matched", "key-a-unmatched"):
        key_b_cohorts[name]["role"] = "negative"
    return {
        "schema": "synthid-detector-grid-report/v1",
        "spec": {"cohorts": {name: {} for name in cohort_names}},
        "detectors": {
            "detector-a": {
                "training_positive": "key-a-matched",
                "training_negative": "base-matched",
                "positive_cohorts": ["key-a-matched", "key-a-unmatched"],
                "operating_points": {
                    "200": {
                        "thresholds": {"0.01": 0.7},
                        "cohorts": key_a_cohorts,
                    }
                },
            },
            "detector-b": {
                "training_positive": "key-b-matched",
                "training_negative": "human",
                "positive_cohorts": ["key-b-matched", "key-b-unmatched"],
                "operating_points": {
                    "200": {
                        "thresholds": {"0.01": 0.8},
                        "cohorts": key_b_cohorts,
                    }
                },
            },
        },
    }


def test_summary_combines_same_key_and_control_cohorts() -> None:
    summary = _MODULE.build_summary(_report(), prefix_tokens=200, target_fpr="0.01")

    assert summary["cohort_groups"] == {
        "base": ["base-matched", "base-unmatched"],
        "key-a": ["key-a-matched", "key-a-unmatched"],
        "key-b": ["key-b-matched", "key-b-unmatched"],
        "human": ["human"],
    }
    detector_a = next(row for row in summary["rows"] if row["detector"] == "detector-a")
    assert detector_a["false_negative_rate"]["rate"] == pytest.approx(1 / 3)
    assert detector_a["false_negative_rate"]["eligible_rows"] == 6
    assert detector_a["false_positive_rates"]["base"] == {
        "rate": pytest.approx(1 / 6),
        "eligible_rows": 6,
        "cohorts": ["base-matched", "base-unmatched"],
    }
    assert detector_a["false_positive_rates"]["key-a"] is None
    assert detector_a["false_positive_rates"]["key-b"]["rate"] == pytest.approx(1 / 3)


def test_summary_writes_one_fixed_column_grid(tmp_path: Path) -> None:
    summary = _MODULE.build_summary(_report(), prefix_tokens=200, target_fpr="0.01")
    output = tmp_path / "summary"
    output.mkdir()
    _MODULE._write_outputs(output, summary)

    markdown = (output / "detector-summary-grid.md").read_text()
    assert "FNR: same-key test" in markdown
    assert "FPR: base" in markdown
    assert "FPR: key-a" in markdown
    assert "33.333% (n=6)" in markdown
    assert markdown.count("| `detector-") == 2

    csv_text = (output / "detector-summary-grid.csv").read_text()
    assert "key-a_false_positive_rate" in csv_text
    assert "false_negative_eligible_rows" in csv_text


def test_summary_rejects_group_with_mixed_roles() -> None:
    report = _report()
    report["detectors"]["detector-a"]["positive_cohorts"] = ["key-a-matched"]
    with pytest.raises(ValueError, match="inconsistent positive roles"):
        _MODULE.build_summary(report, prefix_tokens=200, target_fpr="0.01")
