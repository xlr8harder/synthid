from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


_SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_wildchat_three_arm.py"
_SPEC = importlib.util.spec_from_file_location("prepare_wildchat_three_arm", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
DATASET_CONFIGS = _MODULE.DATASET_CONFIGS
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
        matched_train=7,
        matched_validation=3,
        matched_test=10,
        unmatched_train_per_config=7,
        unmatched_validation_per_config=3,
        unmatched_test_per_config=10,
        pilot_matched_train=2,
        pilot_matched_validation=1,
        pilot_matched_test=2,
        pilot_unmatched_train_per_config=2,
        pilot_unmatched_validation_per_config=1,
        pilot_unmatched_test_per_config=2,
    )


def _keys() -> dict[str, dict[str, object]]:
    parameters = {
        "ngram_len": 5,
        "sampling_table_size": 65536,
        "sampling_table_seed": 0,
        "context_history_size": 1024,
        "skip_first_ngram_calls": False,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.8,
        "implementation": "sparse_support",
        "key_depth": 30,
    }
    return {
        key_id: {
            "watermark_key_id": key_id,
            "commitment": {
                "algorithm": "sha256",
                "canonicalization": "test",
                "value": value * 64,
            },
            "public_parameters": dict(parameters),
            "source_file": f"{key_id}.json",
            "source_sha256": ("c" if key_id == "key_a" else "d") * 64,
        }
        for key_id, value in (("key_a", "a"), ("key_b", "b"))
    }


def test_three_arm_counts_splits_queue_units_and_seeds() -> None:
    prompts = build_prompts(_source_rows(), _design(), "test-seed")
    jobs = build_jobs(prompts, "test-seed", pilot_only=False)
    pilot = build_jobs(prompts, "test-seed", pilot_only=True)

    assert len(prompts) == 80
    assert len({row["prompt_id"] for row in prompts}) == 80
    assert len({row["sampling_seed"] for row in prompts}) == 80
    assert len(jobs) == 120
    assert len(pilot) == 30
    assert Counter(job["dataset_config"] for job in jobs) == {
        config: 40 for config in DATASET_CONFIGS
    }
    assert Counter(job["dataset_config"] for job in pilot) == {
        config: 10 for config in DATASET_CONFIGS
    }

    units: dict[int, list[dict[str, object]]] = defaultdict(list)
    for job in jobs:
        units[int(job["queue_unit"])].append(job)
    assert list(units) == list(range(40))
    assert all(len(unit) == 3 for unit in units.values())
    assert all(
        {job["dataset_config"] for job in unit} == set(DATASET_CONFIGS)
        for unit in units.values()
    )
    for unit in units.values():
        if unit[0]["condition"] == "matched":
            assert len({job["prompt_id"] for job in unit}) == 1
            assert len({job["sampling_seed"] for job in unit}) == 1
        else:
            assert len({job["prompt_id"] for job in unit}) == 3
            assert len({job["sampling_seed"] for job in unit}) == 3

    by_config_split = Counter(
        (job["dataset_config"], job["dataset_split"]) for job in jobs
    )
    for config in DATASET_CONFIGS:
        assert by_config_split[(config, "matched_train")] == 7
        assert by_config_split[(config, "matched_validation")] == 3
        assert by_config_split[(config, "matched_test")] == 10
        assert by_config_split[(config, "unmatched_train")] == 7
        assert by_config_split[(config, "unmatched_validation")] == 3
        assert by_config_split[(config, "unmatched_test")] == 10

    matched_ids = {
        row["prompt_id"] for row in prompts if row["condition"] == "matched"
    }
    unmatched_sets = [
        {
            row["prompt_id"]
            for row in prompts
            if row["condition"] == "unmatched"
            and row["dataset_config"] == config
        }
        for config in DATASET_CONFIGS
    ]
    assert all(not (matched_ids & values) for values in unmatched_sets)
    assert all(
        not (unmatched_sets[left] & unmatched_sets[right])
        for left in range(len(unmatched_sets))
        for right in range(left + 1, len(unmatched_sets))
    )


def test_three_arm_manifest_is_deterministic_and_public(tmp_path: Path) -> None:
    source = tmp_path / "prompts.jsonl"
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in _source_rows()),
        encoding="utf-8",
    )
    kwargs = {
        "source": source,
        "source_repo": "example/dataset",
        "source_revision": "abc123",
        "selection_seed": "test-seed",
        "design": _design(),
        "watermark_keys": _keys(),
        "model": "example/model",
        "model_revision": "model123",
        "max_tokens": 4096,
    }
    first = write_manifests(output_dir=tmp_path / "first", **kwargs)
    second = write_manifests(output_dir=tmp_path / "second", **kwargs)

    assert first["source"] == second["source"]
    assert first["artifacts"] == second["artifacts"]
    assert first["counts"] == second["counts"]
    assert first["counts"]["prompts"] == 80
    assert first["counts"]["jobs"] == 120
    assert first["counts"]["pilot_jobs"] == 30
    for filename in ("prompts.jsonl", "jobs.jsonl", "pilot-jobs.jsonl"):
        assert (tmp_path / "first" / filename).read_bytes() == (
            tmp_path / "second" / filename
        ).read_bytes()
    rendered = (tmp_path / "first" / "manifest.json").read_text(encoding="utf-8")
    assert '"keys"' not in rendered
    assert "a" * 64 in rendered
    assert "b" * 64 in rendered
