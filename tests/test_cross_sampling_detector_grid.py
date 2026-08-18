import importlib.util
import sys
from pathlib import Path


_SCRIPT = (
    Path(__file__).parents[1] / "scripts" / "render_cross_sampling_detector_grid.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "render_cross_sampling_detector_grid", _SCRIPT
)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def test_build_summary_keeps_sampling_profiles_separate():
    profiles = {
        "wide": {
            "top_k": 100,
            "top_p": 1.0,
            "key_a": ["wide-a-matched", "wide-a-unmatched"],
            "key_b": ["wide-b-matched", "wide-b-unmatched"],
            "base": ["wide-base-matched", "wide-base-unmatched"],
        },
        "narrow": {
            "top_k": 20,
            "top_p": 0.8,
            "key_a": ["narrow-a-matched", "narrow-a-unmatched"],
            "key_b": ["narrow-b-matched", "narrow-b-unmatched"],
            "base": ["narrow-base-matched", "narrow-base-unmatched"],
        },
    }
    cohort_results = {}
    rates = {
        "wide-a-matched": (0.8, 80),
        "wide-a-unmatched": (0.6, 20),
        "wide-b-matched": (0.02, 50),
        "wide-b-unmatched": (0.04, 50),
        "wide-base-matched": (0.01, 50),
        "wide-base-unmatched": (0.03, 50),
        "narrow-a-matched": (0.4, 50),
        "narrow-a-unmatched": (0.2, 50),
        "narrow-b-matched": (0.05, 50),
        "narrow-b-unmatched": (0.07, 50),
        "narrow-base-matched": (0.02, 50),
        "narrow-base-unmatched": (0.04, 50),
    }
    for name, (rate, count) in rates.items():
        cohort_results[name] = {
            "test_rows": count,
            "positive_call_rate": {"0.01": rate},
        }
    report = {
        "schema": "synthid-detector-grid-report/v1",
        "spec": {"sampling_profiles": profiles},
        "detectors": {
            "same-model-key-a": {
                "training_negative": "wide-base-matched",
                "training_positive": "wide-a-matched",
                "operating_points": {
                    "200": {
                        "thresholds": {"0.01": 0.75},
                        "cohorts": cohort_results,
                    }
                },
            }
        },
    }

    result = _MODULE.build_summary(report, prefix_tokens=200, target_fpr="0.01")
    row = result["rows"][0]
    assert row["profiles"]["wide"]["same_key_true_detection_rate"]["rate"] == 0.76
    assert row["profiles"]["narrow"]["same_key_true_detection_rate"]["rate"] == 0.3
    assert row["profiles"]["narrow"]["unwatermarked_false_positive_rate"]["rate"] == 0.03
    assert row["profiles"]["wide"]["wrong_key_positive_call_rate"]["rate"] == 0.03
