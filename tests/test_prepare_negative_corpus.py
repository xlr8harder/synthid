from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_negative_corpus.py"
_SPEC = importlib.util.spec_from_file_location("prepare_negative_corpus", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def test_first_user_and_answer_uses_immediately_following_assistant() -> None:
    conversation = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "question"},
        {"role": "tool", "content": "tool output"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "follow-up"},
        {"role": "assistant", "content": "second answer"},
    ]

    assert _MODULE._first_user_and_answer(conversation) == ("question", "answer")


def test_stable_hash_is_namespaced() -> None:
    assert _MODULE._stable_hash("seed", "row", "id") == _MODULE._stable_hash(
        "seed", "row", "id"
    )
    assert _MODULE._stable_hash("seed", "row", "id") != _MODULE._stable_hash(
        "seed", "other", "id"
    )


def test_canonical_eli5_answer_uses_score_sorted_rank_zero() -> None:
    row = {
        "answers": {
            "a_id": ["top", "second"],
            "text": ["highest scored answer", "second answer"],
            "score": [12, 7],
        }
    }

    assert _MODULE._canonical_eli5_answer(row) == (
        "top",
        "highest scored answer",
        12,
    )


def test_canonical_eli5_answer_rejects_unsorted_mirror() -> None:
    row = {
        "answers": {
            "a_id": ["low", "top"],
            "text": ["lower scored answer", "highest scored answer"],
            "score": [7, 12],
        }
    }

    try:
        _MODULE._canonical_eli5_answer(row)
    except ValueError as error:
        assert "score-descending" in str(error)
    else:
        raise AssertionError("unsorted ELI5 answer lists must fail")
