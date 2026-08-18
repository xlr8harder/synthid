from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import BayesianDetectorConfig, BayesianDetectorModel

_SCRIPT = Path(__file__).parents[1] / "scripts" / "train_synthid_detector.py"
_SPEC = importlib.util.spec_from_file_location("train_synthid_detector", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
_load_run_records = _MODULE._load_run_records
_load_run_shards = _MODULE._load_run_shards
_load_external_negative_records = _MODULE._load_external_negative_records
_replace_base_with_external_negatives = _MODULE._replace_base_with_external_negatives
_score = _MODULE._score
_training_prefix = _MODULE._training_prefix


def _write_record(
    responses: Path,
    index: int,
    dataset_config: str,
    condition: str = "matched",
) -> None:
    value = {
        "schema": "synthid-wildchat-response/v2",
        "job": {
            "job_id": f"job-{index}",
            "prompt_id": f"prompt-{index}",
            "dataset_config": dataset_config,
            "condition": condition,
            "split": "train",
        },
        "response": {"choices": [{"token_ids": [1, 2, 3, 4, 5]}]},
    }
    (responses / f"{index:04d}.json").write_text(json.dumps(value), encoding="utf-8")


def test_three_arm_run_selects_config_by_commitment(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    responses = run_dir / "responses"
    responses.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "configuration": {
                    "dataset_configs": {
                        "qwen_unwatermarked": {"commitment": None},
                        "qwen_synthid_key_a": {"commitment": "a" * 64},
                        "qwen_synthid_key_b": {"commitment": "b" * 64},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    _write_record(responses, 0, "qwen_unwatermarked")
    _write_record(responses, 1, "qwen_synthid_key_a")
    _write_record(responses, 2, "qwen_synthid_key_b")
    _write_record(responses, 3, "qwen_unwatermarked", "unmatched")
    _write_record(responses, 4, "qwen_synthid_key_a", "unmatched")

    records, selected = _load_run_records(run_dir, "a" * 64)

    assert selected == "qwen_synthid_key_a"
    assert [row["label"] for row in records] == [0, 1, 0, 1]
    assert [row["condition"] for row in records] == [
        "paired",
        "paired",
        "unpaired",
        "unpaired",
    ]


def test_three_arm_run_rejects_mismatched_explicit_config(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "responses").mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "configuration": {
                    "dataset_configs": {
                        "qwen_synthid_key_a": {"commitment": "a" * 64},
                        "qwen_synthid_key_b": {"commitment": "b" * 64},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match"):
        _load_run_records(
            run_dir,
            "a" * 64,
            watermarked_dataset_config="qwen_synthid_key_b",
        )


def test_run_shards_prefix_sources_and_reject_duplicate_jobs(tmp_path: Path) -> None:
    run_dirs = [tmp_path / "shard-zero", tmp_path / "shard-one"]
    for index, run_dir in enumerate(run_dirs):
        responses = run_dir / "responses"
        responses.mkdir(parents=True)
        (run_dir / "run.json").write_text(
            json.dumps(
                {
                    "configuration": {
                        "dataset_configs": {
                            "qwen_unwatermarked": {"commitment": None},
                            "qwen_synthid_key_a": {"commitment": "a" * 64},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        _write_record(responses, index, "qwen_unwatermarked")

    records, selected = _load_run_shards(run_dirs, "a" * 64)
    assert selected == "qwen_synthid_key_a"
    assert [row["source"].split("/", 1)[0] for row in records] == [
        "shard-zero",
        "shard-one",
    ]

    duplicate = json.loads(
        (run_dirs[1] / "responses" / "0001.json").read_text(encoding="utf-8")
    )
    duplicate["job"]["job_id"] = "job-0"
    (run_dirs[1] / "responses" / "0001.json").write_text(
        json.dumps(duplicate), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate job ID"):
        _load_run_shards(run_dirs, "a" * 64)


def test_training_prefix_drops_positions_masked_by_training_length() -> None:
    g_values = torch.arange(2 * 12 * 3).reshape(2, 12, 3)
    masks = torch.ones((2, 12), dtype=torch.bool)

    training_g, training_masks, feature_length = _training_prefix(
        g_values, masks, training_length=8, ngram_len=5
    )

    assert feature_length == 4
    assert torch.equal(training_g, g_values[:, :4])
    assert torch.equal(training_masks, masks[:, :4])

    model = BayesianDetectorModel(BayesianDetectorConfig(watermarking_depth=3))
    with torch.no_grad():
        full_scores = model(g_values.float(), masks & (torch.arange(12) < 4))[0]
        prefix_scores = model(training_g.float(), training_masks)[0]
    assert torch.allclose(full_scores, prefix_scores)


def test_score_drops_columns_masked_for_every_response() -> None:
    class RecordingModel:
        def __init__(self) -> None:
            self.shapes: list[tuple[int, ...]] = []

        def eval(self) -> None:
            return None

        def __call__(self, g_values: torch.Tensor, mask: torch.Tensor):
            self.shapes.append(tuple(g_values.shape))
            return (mask.float().sum(dim=1),)

    model = RecordingModel()
    g_values = torch.ones((5, 12, 3), dtype=torch.uint8)
    masks = torch.zeros((5, 12), dtype=torch.bool)
    masks[:, :4] = True

    scores = _score(model, g_values, masks, torch.device("cpu"), batch_size=2)

    assert scores == [4.0] * 5
    assert model.shapes == [(2, 4, 3), (2, 4, 3), (1, 4, 3)]


def test_external_negative_corpus_is_hash_checked_and_replaces_base(
    tmp_path: Path,
) -> None:
    negative_dir = tmp_path / "negatives"
    negative_dir.mkdir()
    artifacts = {}
    for split in ("train", "validation", "test"):
        path = negative_dir / f"{split}.jsonl"
        path.write_text(
            json.dumps(
                {
                    "schema": "synthid-negative-response/v1",
                    "id": f"negative-{split}",
                    "prompt_id": f"negative-prompt-{split}",
                    "split": split,
                    "response_text": "negative text",
                    "token_ids": [1, 2, 3, 4, 5],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        artifacts[path.name] = {
            "rows": 1,
            "sha256": _MODULE._sha256(path),
        }
    (negative_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "synthid-negative-corpus/v1",
                "source": {"dataset": "example/human"},
                "alignment": "unmatched_source_prompts",
                "counts": {"train": 1, "validation": 1, "test": 1},
                "artifacts": artifacts,
            }
        ),
        encoding="utf-8",
    )

    negatives, metadata = _load_external_negative_records(negative_dir)
    positives = [
        {
            "source": f"positive-{split}",
            "job_id": f"positive-{split}",
            "prompt_id": f"positive-prompt-{split}",
            "condition": "paired",
            "split": split,
            "arm": "sparse_support",
            "label": 1,
            "token_ids": [5, 4, 3, 2, 1],
            "token_count": 5,
        }
        for split in ("train", "validation", "test")
    ]
    combined = _replace_base_with_external_negatives(positives, negatives)

    assert metadata["negative_alignment"] == "unmatched_source_prompts"
    assert len(combined) == 6
    assert {row["condition"] for row in combined} == {"external"}
    assert sorted(row["label"] for row in combined) == [0, 0, 0, 1, 1, 1]

    (negative_dir / "test.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        _load_external_negative_records(negative_dir)
