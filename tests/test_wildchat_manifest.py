from __future__ import annotations

import json
import importlib.util
import sys
from pathlib import Path


_SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_wildchat.py"
_SPEC = importlib.util.spec_from_file_location("prepare_wildchat", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
Design = _MODULE.Design
build_jobs = _MODULE.build_jobs
build_prompts = _MODULE.build_prompts
write_manifests = _MODULE.write_manifests


def _source_rows(count: int = 500) -> list[dict[str, object]]:
    return [
        {
            "id": f"prompt-{index:04d}",
            "prompt": "x" * (25 + (index * 37) % 2_500),
            "score": 1 + index % 5,
        }
        for index in range(count)
    ]


def _design() -> Design:
    return Design(
        paired_train=12,
        paired_validation=4,
        paired_test=4,
        unpaired_per_arm=20,
        pilot_paired_train=4,
        pilot_paired_validation=2,
        pilot_paired_test=2,
        pilot_unpaired_per_arm=5,
    )


def test_manifest_counts_balance_and_pair_seeds() -> None:
    prompts = build_prompts(_source_rows(), _design(), "test-seed")
    jobs = build_jobs(prompts, "test-seed", pilot_only=False)
    pilot = build_jobs(prompts, "test-seed", pilot_only=True)

    assert len(prompts) == 60
    assert len(jobs) == 80
    assert len(pilot) == 26
    assert sum(job["arm"] == "base_filter" for job in jobs) == 40
    assert sum(job["arm"] == "sparse_support" for job in jobs) == 40
    assert sum(job["arm"] == "base_filter" for job in pilot) == 13
    assert sum(job["arm"] == "sparse_support" for job in pilot) == 13
    assert all(jobs[index]["arm"] != jobs[index + 1]["arm"] for index in range(0, 80, 2))

    paired: dict[str, list[dict[str, object]]] = {}
    for job in jobs:
        if job["condition"] == "paired":
            paired.setdefault(str(job["prompt_id"]), []).append(job)
    assert len(paired) == 20
    assert all(len(pair) == 2 for pair in paired.values())
    assert all(pair[0]["sampling_seed"] == pair[1]["sampling_seed"] for pair in paired.values())


def test_manifest_is_deterministic_and_records_source(tmp_path: Path) -> None:
    source = tmp_path / "prompts.jsonl"
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in _source_rows()),
        encoding="utf-8",
    )
    first = write_manifests(
        source,
        tmp_path / "first",
        "example/dataset",
        "abc123",
        "test-seed",
        _design(),
    )
    second = write_manifests(
        source,
        tmp_path / "second",
        "example/dataset",
        "abc123",
        "test-seed",
        _design(),
    )
    assert first["source"] == second["source"]
    assert first["artifacts"] == second["artifacts"]
    for filename in ("prompts.jsonl", "jobs.jsonl", "pilot-jobs.jsonl"):
        assert (tmp_path / "first" / filename).read_bytes() == (
            tmp_path / "second" / filename
        ).read_bytes()
