from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
from transformers import (
    BayesianDetectorConfig,
    BayesianDetectorModel,
    SynthIDTextWatermarkLogitsProcessor,
)

_SCRIPT = Path(__file__).parents[1] / "scripts" / "run_detector_grid.py"
sys.path.insert(0, str(_SCRIPT.parent))
from run_detector_comparisons import _score_rows

_SPEC = importlib.util.spec_from_file_location("run_detector_grid", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def test_table_row_reports_detection_only_for_matching_key() -> None:
    row = _MODULE._table_row(
        detector_name="detector-a",
        training_negative="base",
        training_positive="key-a-matched",
        evaluation_cohort="key-a-unmatched",
        positive_cohorts={"key-a-matched", "key-a-unmatched"},
        prefix_tokens=200,
        target_fpr=0.01,
        threshold=0.5,
        scores=[0.1, 0.8, 0.9],
    )

    assert row["true_detection_rate"] == 2 / 3
    assert row["false_positive_rate"] is None


def test_table_row_reports_false_positive_only_for_negative() -> None:
    row = _MODULE._table_row(
        detector_name="detector-a",
        training_negative="base",
        training_positive="key-a-matched",
        evaluation_cohort="human",
        positive_cohorts={"key-a-matched", "key-a-unmatched"},
        prefix_tokens=200,
        target_fpr=0.01,
        threshold=0.5,
        scores=[0.1, 0.8, 0.4, 0.3],
    )

    assert row["true_detection_rate"] is None
    assert row["false_positive_rate"] == 0.25
    assert _MODULE._format_rate(None) == "-"


def test_grouped_scorer_matches_single_detector_reference() -> None:
    device = torch.device("cpu")
    config = {
        "ngram_len": 3,
        "keys": [11, 23, 37],
        "sampling_table_size": 64,
        "sampling_table_seed": 0,
        "context_history_size": 16,
    }
    processor = SynthIDTextWatermarkLogitsProcessor(
        **config,
        device=device,
    )
    model = BayesianDetectorModel(
        BayesianDetectorConfig(watermarking_depth=len(config["keys"]))
    ).eval()
    rows = [
        {"id": "a", "token_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9]},
        {"id": "b", "token_ids": [8, 3, 1, 7, 4, 9]},
    ]
    prefixes = [5, 8]
    reference = _score_rows(
        rows,
        model=model,
        processor=processor,
        config=config,
        tokenizer_name=None,
        token_ids_field="token_ids",
        text_field="response_text",
        prefix_lengths=prefixes,
        batch_size=2,
        device=device,
    )
    grouped = _MODULE._score_token_rows_for_detectors(
        rows,
        [row["token_ids"] for row in rows],
        models={"detector": model},
        processor=processor,
        config=config,
        prefix_lengths=prefixes,
        include_full=True,
        batch_size=2,
        device=device,
    )["detector"]

    assert grouped == reference

    prefix_only = _MODULE._score_token_rows_for_detectors(
        rows,
        [row["token_ids"] for row in rows],
        models={"detector": model},
        processor=processor,
        config=config,
        prefix_lengths=prefixes,
        include_full=False,
        batch_size=2,
        device=device,
    )["detector"]
    expected_prefix_only = [
        {
            **row,
            "scores": {
                key: value for key, value in row["scores"].items() if key != "full"
            },
        }
        for row in reference
    ]
    assert prefix_only == expected_prefix_only
