from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from report_wildchat_generation import build_report  # noqa: E402
from test_wildchat_three_arm_export import _fixture  # noqa: E402


def test_report_aggregates_complete_three_arm_fixture(tmp_path: Path) -> None:
    run_dir, _, _ = _fixture(tmp_path)
    report = build_report([run_dir], expected_rows=18)

    assert report["completed_rows"] == 18
    assert report["remaining_rows"] == 0
    assert report["completion_fraction"] == 1.0
    assert report["counts"]["config/qwen_unwatermarked"] == 6
    assert report["counts"]["config/qwen_synthid_key_a"] == 6
    assert report["counts"]["config/qwen_synthid_key_b"] == 6
    assert report["counts"]["split/matched_train"] == 3
    assert report["counts"]["split/unmatched_test"] == 3
    assert report["by_run"][str(run_dir)]["completed_rows"] == 18
    assert report["by_run"][str(run_dir)]["mean_completion_tokens"] == 3.0
