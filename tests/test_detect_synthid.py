from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_SCRIPT = Path(__file__).parents[1] / "scripts" / "detect_synthid.py"
sys.path.insert(0, str(_SCRIPT.parent))
_SPEC = importlib.util.spec_from_file_location("detect_synthid", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def test_load_operating_point_defaults_to_release_table_contract(
    tmp_path: Path,
) -> None:
    summary = tmp_path / "evaluation-summary.json"
    summary.write_text(
        json.dumps(
            {
                "schema": "synthid-detector-evaluation-summary/v1",
                "detector": "same-model-matched-key-a",
                "training_negative": "qwen-unwatermarked-matched",
                "training_positive": "qwen-key-a-matched",
                "table_contract": {"prefix_tokens": 200},
                "operating_points": {
                    "200": {"thresholds": {"0.01": 0.75}},
                },
            }
        ),
        encoding="utf-8",
    )

    prefix, operating_point = _MODULE._load_operating_point(
        summary, None, "0.01"
    )

    assert prefix == 200
    assert operating_point["threshold"] == 0.75
    assert operating_point["decision_rule"] == "score > threshold"
