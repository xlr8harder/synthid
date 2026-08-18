#!/usr/bin/env python3
"""Freeze the three-arm WildChat prompt and work-queue manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROMPT_SCHEMA = "synthid-wildchat-prompt-manifest/v2"
JOB_SCHEMA = "synthid-wildchat-job-manifest/v2"
META_SCHEMA = "synthid-wildchat-manifest-meta/v2"
DATASET_CONFIGS = (
    "qwen_unwatermarked",
    "qwen_synthid_key_a",
    "qwen_synthid_key_b",
)
SPLITS = ("train", "validation", "test")
KEY_IDS = {
    "qwen_unwatermarked": None,
    "qwen_synthid_key_a": "key_a",
    "qwen_synthid_key_b": "key_b",
}
SYNTHID_MODES = {
    "qwen_unwatermarked": "base_filter",
    "qwen_synthid_key_a": "sparse_support",
    "qwen_synthid_key_b": "sparse_support",
}
LENGTH_BOUNDS = (100, 250, 500, 1_000, 2_000)
DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
SAMPLING_TABLE_SHA256 = (
    "cb6af87dfb8414177e71cbc9c2790a771a8018ce1925916b160ab1b8f327dbad"
)


@dataclass(frozen=True)
class Design:
    # Match the paper's 10k-example development corpus (70% fit, 30%
    # cross-validation) plus a separate 10k-example test corpus.
    matched_train: int = 7_000
    matched_validation: int = 3_000
    matched_test: int = 10_000
    unmatched_train_per_config: int = 7_000
    unmatched_validation_per_config: int = 3_000
    unmatched_test_per_config: int = 10_000
    # Preserve that 35/15/50 split in the bounded 2k-per-partition gate.
    pilot_matched_train: int = 700
    pilot_matched_validation: int = 300
    pilot_matched_test: int = 1_000
    pilot_unmatched_train_per_config: int = 700
    pilot_unmatched_validation_per_config: int = 300
    pilot_unmatched_test_per_config: int = 1_000

    def _targets(self, pilot: bool) -> dict[str, int]:
        prefix = "pilot_" if pilot else ""
        result = {
            f"matched:{split}": getattr(self, f"{prefix}matched_{split}")
            for split in SPLITS
        }
        for dataset_config in DATASET_CONFIGS:
            for split in SPLITS:
                result[f"unmatched:{dataset_config}:{split}"] = getattr(
                    self, f"{prefix}unmatched_{split}_per_config"
                )
        return result

    @property
    def group_targets(self) -> dict[str, int]:
        return self._targets(False)

    @property
    def pilot_targets(self) -> dict[str, int]:
        return self._targets(True)


def _hash_bytes(seed: str, namespace: str, value: str) -> bytes:
    return hashlib.sha256(f"{seed}\0{namespace}\0{value}".encode()).digest()


def _initial_sampling_seed(seed: str, prompt_id: str) -> int:
    return int.from_bytes(
        _hash_bytes(seed, "generation-seed", prompt_id)[:8], "big"
    ) % (2**31)


def _assign_unique_sampling_seeds(
    prompts: list[dict[str, Any]], selection_seed: str
) -> None:
    """Assign deterministic, unique signed-31-bit request seeds in place."""

    used: set[int] = set()
    ordered = sorted(
        prompts,
        key=lambda row: (
            _hash_bytes(selection_seed, "generation-seed-order", row["prompt_id"]),
            row["prompt_id"],
        ),
    )
    for row in ordered:
        candidate = _initial_sampling_seed(selection_seed, row["prompt_id"])
        while candidate in used:
            candidate = (candidate + 1) % (2**31)
        used.add(candidate)
        row["sampling_seed"] = candidate


def _length_bucket(length: int) -> str:
    lower = 0
    for upper in LENGTH_BOUNDS:
        if length < upper:
            return f"{lower:04d}-{upper - 1:04d}"
        lower = upper
    return f"{LENGTH_BOUNDS[-1]:04d}-plus"


def _stratum(row: dict[str, Any]) -> str:
    return f"score-{row['score']}__chars-{_length_bucket(len(row['prompt']))}"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_source(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"row at {path}:{line_number} is not an object")
            unknown = set(row) - {"id", "prompt", "score", "analysis"}
            missing = {"id", "prompt", "score"} - set(row)
            if unknown or missing:
                raise ValueError(
                    f"unexpected schema at {path}:{line_number}; "
                    f"missing={sorted(missing)}, unknown={sorted(unknown)}"
                )
            prompt_id = row["id"]
            prompt = row["prompt"]
            score = row["score"]
            if not isinstance(prompt_id, str) or not prompt_id:
                raise ValueError(f"invalid id at {path}:{line_number}")
            if prompt_id in seen:
                raise ValueError(f"duplicate id {prompt_id!r} at {path}:{line_number}")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"invalid prompt at {path}:{line_number}")
            if not isinstance(score, int) or isinstance(score, bool) or not 1 <= score <= 5:
                raise ValueError(f"invalid openness score at {path}:{line_number}")
            seen.add(prompt_id)
            rows.append({"id": prompt_id, "prompt": prompt, "score": score})
    if not rows:
        raise ValueError(f"no rows in {path}")
    return rows


def _largest_remainder_quotas(counts: dict[str, int], target: int) -> dict[str, int]:
    total = sum(counts.values())
    if target > total:
        raise ValueError(f"requested {target} rows from a source with {total}")
    raw = {key: target * value / total for key, value in counts.items()}
    quotas = {key: math.floor(value) for key, value in raw.items()}
    remaining = target - sum(quotas.values())
    order = sorted(counts, key=lambda key: (-(raw[key] - quotas[key]), key))
    for key in order[:remaining]:
        quotas[key] += 1
    return quotas


def _allocate_groups_by_stratum(
    selected: dict[str, list[dict[str, Any]]], targets: dict[str, int]
) -> dict[str, list[dict[str, Any]]]:
    total = sum(len(rows) for rows in selected.values())
    if sum(targets.values()) != total:
        raise ValueError("group targets do not match selected row count")
    assigned = Counter({group: 0 for group in targets})
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    processed = 0
    for stratum in sorted(selected):
        for row in selected[stratum]:
            next_processed = processed + 1
            eligible = [group for group in targets if assigned[group] < targets[group]]
            group = max(
                eligible,
                key=lambda candidate: (
                    targets[candidate] * next_processed / total - assigned[candidate],
                    candidate,
                ),
            )
            result[group].append(row)
            assigned[group] += 1
            processed = next_processed
    if dict(assigned) != targets:
        raise AssertionError(f"allocation mismatch: {dict(assigned)} != {targets}")
    return dict(result)


def _group_fields(group: str) -> tuple[str, str, str | None]:
    parts = group.split(":")
    if parts[0] == "matched" and len(parts) == 2:
        return "matched", parts[1], None
    if parts[0] == "unmatched" and len(parts) == 3:
        return "unmatched", parts[2], parts[1]
    raise AssertionError(f"unknown allocation group: {group}")


def build_prompts(
    source_rows: list[dict[str, Any]], design: Design, selection_seed: str
) -> list[dict[str, Any]]:
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source_rows:
        by_stratum[_stratum(row)].append(row)
    selected_total = sum(design.group_targets.values())
    quotas = _largest_remainder_quotas(
        {key: len(value) for key, value in by_stratum.items()}, selected_total
    )
    selected: dict[str, list[dict[str, Any]]] = {}
    for stratum, rows in by_stratum.items():
        ranked = sorted(
            rows,
            key=lambda row: _hash_bytes(selection_seed, "select", row["id"]),
        )
        selected[stratum] = ranked[: quotas[stratum]]
    groups = _allocate_groups_by_stratum(selected, design.group_targets)

    pilot_ids: set[str] = set()
    for group, rows in groups.items():
        target = design.pilot_targets[group]
        if target > len(rows):
            raise ValueError(f"pilot target for {group} exceeds the full group")
        group_strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            group_strata[_stratum(row)].append(row)
        pilot_quotas = _largest_remainder_quotas(
            {key: len(value) for key, value in group_strata.items()}, target
        )
        for stratum, stratum_rows in group_strata.items():
            ranked = sorted(
                stratum_rows,
                key=lambda row: _hash_bytes(
                    selection_seed, f"pilot:{group}", row["id"]
                ),
            )
            pilot_ids.update(row["id"] for row in ranked[: pilot_quotas[stratum]])

    prompts: list[dict[str, Any]] = []
    for group, rows in groups.items():
        condition, split, dataset_config = _group_fields(group)
        for row in rows:
            prompts.append(
                {
                    "schema": PROMPT_SCHEMA,
                    "prompt_id": row["id"],
                    "prompt": row["prompt"],
                    "openness_score": row["score"],
                    "prompt_chars": len(row["prompt"]),
                    "stratum": _stratum(row),
                    "condition": condition,
                    "split": split,
                    "dataset_config": dataset_config,
                    "pilot": row["id"] in pilot_ids,
                }
            )
    _assign_unique_sampling_seeds(prompts, selection_seed)
    return sorted(prompts, key=lambda row: row["prompt_id"])


def _job(prompt: dict[str, Any], dataset_config: str) -> dict[str, Any]:
    return {
        "schema": JOB_SCHEMA,
        "job_id": f"{prompt['prompt_id']}:{dataset_config}",
        "prompt_id": prompt["prompt_id"],
        "prompt": prompt["prompt"],
        "openness_score": prompt["openness_score"],
        "prompt_chars": prompt["prompt_chars"],
        "stratum": prompt["stratum"],
        "condition": prompt["condition"],
        "split": prompt["split"],
        "dataset_split": f"{prompt['condition']}_{prompt['split']}",
        "dataset_config": dataset_config,
        "watermark_key_id": KEY_IDS[dataset_config],
        "synthid_mode": SYNTHID_MODES[dataset_config],
        "sampling_seed": prompt["sampling_seed"],
    }


def _schedule_units(
    prompts: list[dict[str, Any]], selection_seed: str, pilot_only: bool
) -> list[tuple[str, str, list[dict[str, Any]]]]:
    eligible = [row for row in prompts if row["pilot"] or not pilot_only]
    units: list[tuple[str, str, list[dict[str, Any]]]] = []
    for row in eligible:
        if row["condition"] == "matched":
            units.append(
                (
                    f"matched:{row['prompt_id']}",
                    "matched_triplet",
                    [_job(row, dataset_config) for dataset_config in DATASET_CONFIGS],
                )
            )

    for split in SPLITS:
        by_config = {
            dataset_config: sorted(
                (
                    row
                    for row in eligible
                    if row["condition"] == "unmatched"
                    and row["split"] == split
                    and row["dataset_config"] == dataset_config
                ),
                key=lambda row: _hash_bytes(
                    selection_seed,
                    f"unmatched-schedule:{split}:{dataset_config}",
                    row["prompt_id"],
                ),
            )
            for dataset_config in DATASET_CONFIGS
        }
        sizes = {len(rows) for rows in by_config.values()}
        if len(sizes) != 1:
            raise AssertionError(f"unmatched {split} configs are not balanced")
        for rows in zip(*(by_config[config] for config in DATASET_CONFIGS), strict=True):
            unit_id = "unmatched:" + ":".join(row["prompt_id"] for row in rows)
            units.append(
                (
                    unit_id,
                    "unmatched_balanced_triplet",
                    [
                        _job(row, dataset_config)
                        for row, dataset_config in zip(rows, DATASET_CONFIGS, strict=True)
                    ],
                )
            )

    units.sort(key=lambda item: _hash_bytes(selection_seed, "unit-schedule", item[0]))
    rotated: list[tuple[str, str, list[dict[str, Any]]]] = []
    for index, (unit_id, unit_kind, jobs) in enumerate(units):
        offset = index % len(jobs)
        rotated.append((unit_id, unit_kind, jobs[offset:] + jobs[:offset]))
    return rotated


def build_jobs(
    prompts: list[dict[str, Any]], selection_seed: str, pilot_only: bool
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for unit_index, (_unit_id, unit_kind, unit) in enumerate(
        _schedule_units(prompts, selection_seed, pilot_only)
    ):
        for job in unit:
            jobs.append(
                {
                    **job,
                    "queue_index": len(jobs),
                    "queue_unit": unit_index,
                    "queue_unit_kind": unit_kind,
                }
            )
    return jobs


def load_key_commitment(path: Path, expected_key_id: str) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != "synthid-watermark-commitment/v1":
        raise ValueError(f"unknown watermark commitment schema: {path}")
    commitment = document.get("commitment")
    parameters = document.get("public_parameters")
    if (
        not isinstance(commitment, dict)
        or commitment.get("algorithm") != "sha256"
        or not isinstance(commitment.get("value"), str)
        or len(commitment["value"]) != 64
        or not isinstance(parameters, dict)
    ):
        raise ValueError(f"malformed watermark commitment: {path}")
    return {
        "watermark_key_id": expected_key_id,
        "commitment": commitment,
        "public_parameters": parameters,
        "source_file": path.name,
        "source_sha256": _file_sha256(path),
    }


def _validate_key_descriptors(keys: dict[str, dict[str, Any]]) -> None:
    if set(keys) != {"key_a", "key_b"}:
        raise ValueError("watermark keys must contain exactly key_a and key_b")
    if keys["key_a"]["commitment"]["value"] == keys["key_b"]["commitment"]["value"]:
        raise ValueError("key_a and key_b commitments must differ")
    if keys["key_a"]["public_parameters"] != keys["key_b"]["public_parameters"]:
        raise ValueError("key_a and key_b public sampling parameters must match")
    parameters = keys["key_a"]["public_parameters"]
    if parameters.get("implementation") != "sparse_support":
        raise ValueError("three-arm generation requires sparse_support watermark configs")


def _write_jsonl_exclusive(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _counts(rows: Iterable[dict[str, Any]], fields: tuple[str, ...]) -> dict[str, int]:
    return dict(
        sorted(
            Counter("/".join(str(row[field]) for field in fields) for row in rows).items()
        )
    )


def write_manifests(
    *,
    source: Path,
    output_dir: Path,
    source_repo: str,
    source_revision: str,
    selection_seed: str,
    design: Design,
    watermark_keys: dict[str, dict[str, Any]],
    model: str = DEFAULT_MODEL,
    model_revision: str = DEFAULT_MODEL_REVISION,
    max_tokens: int = 4_096,
) -> dict[str, Any]:
    _validate_key_descriptors(watermark_keys)
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    source_rows = load_source(source)
    prompts = build_prompts(source_rows, design, selection_seed)
    jobs = build_jobs(prompts, selection_seed, pilot_only=False)
    pilot_jobs = build_jobs(prompts, selection_seed, pilot_only=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = output_dir / "prompts.jsonl"
    jobs_path = output_dir / "jobs.jsonl"
    pilot_path = output_dir / "pilot-jobs.jsonl"
    _write_jsonl_exclusive(prompt_path, prompts)
    _write_jsonl_exclusive(jobs_path, jobs)
    _write_jsonl_exclusive(pilot_path, pilot_jobs)
    meta = {
        "schema": META_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "repo": source_repo,
            "revision": source_revision,
            "filename": source.name,
            "sha256": _file_sha256(source),
            "rows": len(source_rows),
        },
        "generation_contract": {
            "model": model,
            "model_revision": model_revision,
            "model_dtype": "bfloat16",
            "kv_cache_dtype": "auto (bfloat16 for this model)",
            "max_tokens": max_tokens,
            "return_token_ids": True,
            "chat_projection": "single source prompt as one user message",
            "vllm_sampling_fields": {
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
                "min_p": 0.0,
            },
            "plugin_owns_sampling_filters": True,
            "sampling_table": {
                "producer": "transformers.SynthIDTextWatermarkLogitsProcessor",
                "generator_device_type": "cuda",
                "entries": 65_536,
                "encoding": "little-endian signed int64",
                "sha256": SAMPLING_TABLE_SHA256,
            },
        },
        "watermark_keys": watermark_keys,
        "selection_seed": selection_seed,
        "sampling_seed_contract": (
            "unique signed-31-bit seed per prompt_id; shared across all three "
            "configs only for matched prompts"
        ),
        "dataset_configs": list(DATASET_CONFIGS),
        "dataset_splits": [
            f"{condition}_{split}"
            for condition in ("matched", "unmatched")
            for split in SPLITS
        ],
        "design": asdict(design),
        "counts": {
            "prompts": len(prompts),
            "prompt_groups": _counts(
                prompts, ("condition", "split", "dataset_config")
            ),
            "jobs": len(jobs),
            "job_configs": _counts(jobs, ("dataset_config",)),
            "job_splits": _counts(jobs, ("dataset_config", "dataset_split")),
            "pilot_jobs": len(pilot_jobs),
            "pilot_job_configs": _counts(pilot_jobs, ("dataset_config",)),
            "pilot_job_splits": _counts(
                pilot_jobs, ("dataset_config", "dataset_split")
            ),
        },
        "artifacts": {
            path.name: {"sha256": _file_sha256(path), "bytes": path.stat().st_size}
            for path in (prompt_path, jobs_path, pilot_path)
        },
    }
    meta_path = output_dir / "manifest.json"
    with meta_path.open("x", encoding="utf-8", errors="strict") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--key-a-commitment", type=Path, required=True)
    parser.add_argument("--key-b-commitment", type=Path, required=True)
    parser.add_argument(
        "--source-repo", default="xlr8harder/wildchat-filtered-rated-prompts"
    )
    parser.add_argument(
        "--source-revision",
        default="96357ecb1ff1291aba8fb9d9d1bcbbf38651f08e",
    )
    parser.add_argument("--selection-seed", default="synthid-wildchat-three-arm-v1")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--max-tokens", type=int, default=4_096)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta = write_manifests(
        source=args.source,
        output_dir=args.output_dir,
        source_repo=args.source_repo,
        source_revision=args.source_revision,
        selection_seed=args.selection_seed,
        design=Design(),
        watermark_keys={
            "key_a": load_key_commitment(args.key_a_commitment, "key_a"),
            "key_b": load_key_commitment(args.key_b_commitment, "key_b"),
        },
        model=args.model,
        model_revision=args.model_revision,
        max_tokens=args.max_tokens,
    )
    print(json.dumps(meta, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
