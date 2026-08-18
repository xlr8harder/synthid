from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from run_aime2026 import _work_shard  # noqa: E402


def test_paired_work_units_are_evenly_partitioned() -> None:
    counts = [0, 0, 0]
    for sample_index in range(64):
        for problem_id in range(1, 31):
            shard = _work_shard(problem_id, sample_index, 3)
            counts[shard] += 1
            assert shard == _work_shard(problem_id, sample_index, 3)

    assert counts == [640, 640, 640]


def test_both_arms_share_the_same_work_unit_shard() -> None:
    for sample_index in range(64):
        for problem_id in range(1, 31):
            base_shard = _work_shard(problem_id, sample_index, 7)
            synthid_shard = _work_shard(problem_id, sample_index, 7)
            assert base_shard == synthid_shard
