from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from monitor_vllm import _parse
from run_aime2026 import _validate_response
from summarize_run import _parse_aime_answer, build_report


def test_metrics_parser_excludes_prometheus_created_timestamp():
    parsed = _parse(
        'vllm:num_preemptions_total{engine="0"} 2\n'
        'vllm:num_preemptions_created{engine="0"} 1786946243\n'
        'vllm:kv_cache_usage_perc{engine="0"} 0.5'
    )
    assert parsed == {
        "vllm:num_preemptions_total": 2.0,
        "vllm:kv_cache_usage_perc": 0.5,
    }


def test_runner_requires_exact_prompt_and_completion_token_ids():
    response = {
        "choices": [
            {
                "message": {"content": r"\boxed{1}"},
                "token_ids": [10, 11],
            }
        ],
        "prompt_token_ids": [1, 2, 3],
        "usage": {"completion_tokens": 2},
    }
    _validate_response(response)
    del response["choices"][0]["token_ids"]
    with pytest.raises(ValueError, match="token_ids"):
        _validate_response(response)


def test_aime_parser_handles_nested_box_and_fallback():
    assert _parse_aime_answer(r"work \boxed{\mathrm{039}}") == (39, "last_boxed")
    assert _parse_aime_answer("No box, final answer is 277") == (
        277,
        "fallback_last_integer",
    )
    assert _parse_aime_answer(r"\boxed{1000}")[0] is None


def _write_response(path, problem_id, sample_index, arm, text, tokens=100):
    value = {
        "schema": "synthid-aime-response/v1",
        "job": {
            "job_id": path.stem,
            "problem_id": problem_id,
            "sample_index": sample_index,
            "arm": arm,
            "seed": 1,
        },
        "request": {},
        "response": {
            "choices": [
                {
                    "message": {"content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": tokens},
        },
    }
    path.write_text(json.dumps(value), encoding="utf-8")


def test_report_separates_partial_paired_and_balanced_scores(tmp_path):
    problems = tmp_path / "problems.json"
    problems.write_text(
        json.dumps(
            {
                "schema": "aime-2026-prompts/v1",
                "problems": [
                    {
                        "problem_id": index,
                        "gold_answer": str(index),
                        "prompt": f"problem {index}",
                    }
                    for index in range(1, 31)
                ],
            }
        ),
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    responses = run_dir / "responses"
    responses.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps({"configuration": {"target_k": 2}}), encoding="utf-8"
    )
    for problem_id in range(1, 31):
        for arm in ("base", "synthid"):
            _write_response(
                responses / f"p{problem_id:02d}-s00000-{arm}.json",
                problem_id,
                0,
                arm,
                rf"\boxed{{{problem_id}}}",
            )
    # One early extra completion must not advance the balanced frontier.
    _write_response(responses / "p01-s00001-base.json", 1, 1, "base", r"\boxed{999}")

    report = build_report(problems, run_dir)
    assert report["responses_complete"] == 61
    assert report["paired"]["n_pairs"] == 30
    assert report["balanced_frontier"]["k"] == 1
    assert report["balanced_frontier"]["base"]["accuracy"] == 1.0
    assert report["balanced_frontier"]["synthid"]["accuracy"] == 1.0
