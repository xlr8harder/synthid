from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[1] / "scripts" / "analyze_detector_score_families.py"
sys.path.insert(0, str(_SCRIPT.parent))
_SPEC = importlib.util.spec_from_file_location(
    "analyze_detector_score_families", _SCRIPT
)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def test_summary_identifies_maximum_negative_and_standardized_shift() -> None:
    distributions = {
        "base": {"mean": 0.4, "p99": 0.8, "population_stddev": 0.1},
        "other": {"mean": 0.5, "p99": 0.9, "population_stddev": 0.2},
        "qwen-key-a-matched": {"mean": 0.8, "p99": 0.99, "population_stddev": 0.1},
        "qwen-key-a-unmatched": {"mean": 0.79, "p99": 0.99, "population_stddev": 0.1},
    }
    row = _MODULE._summarize_family(
        scorer="weighted_mean",
        key="key-a",
        calibration_negative="base",
        threshold=0.7,
        validation_rows=100,
        validation_observed_fpr=0.01,
        positive_cohorts=["qwen-key-a-matched", "qwen-key-a-unmatched"],
        evaluation_rates={
            "base": 0.01,
            "other": 0.03,
            "qwen-key-a-matched": 0.7,
            "qwen-key-a-unmatched": 0.69,
        },
        evaluation_distributions=distributions,
        evaluation_intervals={
            cohort: {
                "wilson_95": [0.0, 1.0],
                "calibration_and_test_bootstrap_95": [0.0, 1.0],
            }
            for cohort in distributions
        },
    )

    assert row["maximum_negative_fpr"] == 0.03
    assert row["maximum_negative_fpr_cohort"] == "other"
    assert row["negative_score_shifts_from_calibration_test"]["other"][
        "mean_in_calibration_test_stddevs"
    ] == pytest.approx(1.0)


def test_summary_rejects_wrong_positive_contract() -> None:
    with pytest.raises(ValueError, match="unexpected positive"):
        _MODULE._summarize_family(
            scorer="mean",
            key="key-a",
            calibration_negative="base",
            threshold=0.5,
            validation_rows=10,
            validation_observed_fpr=0.0,
            positive_cohorts=["wrong"],
            evaluation_rates={},
            evaluation_distributions={},
            evaluation_intervals={},
        )
