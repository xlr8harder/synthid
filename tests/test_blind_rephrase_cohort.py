from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))


def load_script(name: str):
    path = _SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_PREPARE = load_script("prepare_blind_rephrase_cohort")
_RUN = load_script("run_blind_rephrase_cohort")
_SUMMARY = load_script("summarize_blind_rephrase_scores")


def test_selection_rank_is_stable_and_seeded() -> None:
    first = _PREPARE.selection_rank("prompt-1", 7)
    assert first == _PREPARE.selection_rank("prompt-1", 7)
    assert first != _PREPARE.selection_rank("prompt-1", 8)
    assert first != _PREPARE.selection_rank("prompt-2", 7)


def test_content_seed_is_stable_per_job_attempt() -> None:
    first = _RUN.content_seed("br-0001-key_a", 1, "salt")
    assert first == _RUN.content_seed("br-0001-key_a", 1, "salt")
    assert first != _RUN.content_seed("br-0001-key_a", 2, "salt")
    assert first != _RUN.content_seed("br-0001-key_b", 1, "salt")


def test_length_acceptance_uses_inclusive_frozen_band() -> None:
    low = _RUN.assess_length(200, 180, "stop", 0.9, 1.1, 100)
    high = _RUN.assess_length(200, 220, "stop", 0.9, 1.1, 100)
    assert low["accepted"] is True
    assert high["accepted"] is True

    too_short = _RUN.assess_length(200, 179, "stop", 0.9, 1.1, 100)
    too_long = _RUN.assess_length(200, 221, "stop", 0.9, 1.1, 100)
    capped = _RUN.assess_length(200, 200, "length", 0.9, 1.1, 100)
    assert too_short["rejection_reasons"] == ["too_short"]
    assert too_long["rejection_reasons"] == ["too_long"]
    assert capped["rejection_reasons"] == ["finish_reason_not_stop"]


def test_minimum_token_requirement_is_separate_from_ratio() -> None:
    result = _RUN.assess_length(100, 100, "stop", 0.9, 1.1, 200)
    assert result["accepted"] is False
    assert result["rejection_reasons"] == ["below_minimum_tokens"]


def test_queue_shuffle_preserves_prompt_units() -> None:
    jobs = [
        {
            "cohort_index": cohort,
            "queue_index": cohort * 3 + arm_index,
            "arm": arm,
        }
        for cohort in range(5)
        for arm_index, arm in enumerate(("base", "key_a", "key_b"))
    ]
    ordered = _RUN.queue_jobs(jobs, 17)
    assert ordered != jobs
    for start in range(0, len(ordered), 3):
        unit = ordered[start : start + 3]
        assert len({job["cohort_index"] for job in unit}) == 1
        assert {job["arm"] for job in unit} == {"base", "key_a", "key_b"}


def test_auc_handles_perfect_ordering_and_ties() -> None:
    assert _SUMMARY.auc([0.0, 0.1], [0.9, 1.0]) == 1.0
    assert _SUMMARY.auc([0.5], [0.5]) == 0.5


def test_wilson_interval_contains_observed_rate() -> None:
    interval = _SUMMARY.wilson(7, 10)
    assert interval is not None
    assert interval[0] < 0.7 < interval[1]
