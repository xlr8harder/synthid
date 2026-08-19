from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_SCRIPT = Path(__file__).parents[1] / "scripts" / "stage_detector_analysis_amendment.py"
_SPEC = importlib.util.spec_from_file_location(
    "stage_detector_analysis_amendment", _SCRIPT
)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def _write_run(
    root: Path, schema: str, report_extra: dict[str, object], table: bool
) -> None:
    root.mkdir()
    (root / "report.json").write_text(
        json.dumps({"schema": schema, **report_extra}), encoding="utf-8"
    )
    if table:
        (root / "operating-point-table.csv").write_text("header\n", encoding="utf-8")
        (root / "operating-point-table.md").write_text("table\n", encoding="utf-8")
        score_dir = root / "scores/key-a"
        score_dir.mkdir(parents=True)
        (score_dir / "test.jsonl").write_text("{}\n", encoding="utf-8")
    else:
        (root / "summary.csv").write_text("header\n", encoding="utf-8")
        (root / "summary.md").write_text("table\n", encoding="utf-8")


def test_stage_preserves_reports_and_raw_scores(tmp_path: Path) -> None:
    bayesian = tmp_path / "bayesian"
    training_free = tmp_path / "training-free"
    comparison = tmp_path / "comparison"
    _write_run(
        bayesian,
        _MODULE.BAYESIAN_SCHEMA,
        {"table_contract": {"prefix_tokens": 200}},
        True,
    )
    _write_run(
        training_free,
        _MODULE.TRAINING_FREE_SCHEMA,
        {
            "contract": {"prefix_tokens": 200},
            "official_reference": {"source": "source", "commit": "commit"},
        },
        True,
    )
    _write_run(
        comparison,
        _MODULE.COMPARISON_SCHEMA,
        {"contract": {"prefix_tokens": 200}},
        False,
    )
    output = tmp_path / "release"

    manifest = _MODULE.stage(bayesian, training_free, comparison, output)

    assert (output / "bayesian-v1/scores/key-a/test.jsonl").is_file()
    assert (output / "training-free-mean-v1/report.json").is_file()
    assert (output / "score-family-comparison-v2/summary.csv").is_file()
    assert (output / "manifest.json").is_file()
    assert manifest["total_bytes_excluding_manifest"] > 0
