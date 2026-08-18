#!/usr/bin/env python3
"""Freeze deterministic paired and unpaired WildChat experiment manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROMPT_SCHEMA = "synthid-wildchat-prompt-manifest/v1"
JOB_SCHEMA = "synthid-wildchat-job-manifest/v1"
META_SCHEMA = "synthid-wildchat-manifest-meta/v1"
LENGTH_BOUNDS = (100, 250, 500, 1_000, 2_000)


@dataclass(frozen=True)
class Design:
    paired_train: int = 6_000
    paired_validation: int = 2_000
    paired_test: int = 2_000
    unpaired_per_arm: int = 10_000
    pilot_paired_train: int = 1_200
    pilot_paired_validation: int = 400
    pilot_paired_test: int = 400
    pilot_unpaired_per_arm: int = 2_000

    @property
    def group_targets(self) -> dict[str, int]:
        return {
            "paired_train": self.paired_train,
            "paired_validation": self.paired_validation,
            "paired_test": self.paired_test,
            "unpaired_base": self.unpaired_per_arm,
            "unpaired_synthid": self.unpaired_per_arm,
        }

    @property
    def pilot_targets(self) -> dict[str, int]:
        return {
            "paired_train": self.pilot_paired_train,
            "paired_validation": self.pilot_paired_validation,
            "paired_test": self.pilot_paired_test,
            "unpaired_base": self.pilot_unpaired_per_arm,
            "unpaired_synthid": self.pilot_unpaired_per_arm,
        }


def _hash_bytes(seed: str, namespace: str, value: str) -> bytes:
    return hashlib.sha256(
        f"{seed}\0{namespace}\0{value}".encode("utf-8")
    ).digest()


def _stable_seed(seed: str, prompt_id: str) -> int:
    # Stay inside the broadly supported signed 31-bit seed range.
    return int.from_bytes(_hash_bytes(seed, "generation-seed", prompt_id)[:8], "big") % (
        2**31
    )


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


def _largest_remainder_quotas(
    counts: dict[str, int], target: int
) -> dict[str, int]:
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
    """Allocate exact group totals while keeping every stratum nearly proportional."""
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
        condition, split, arm = {
            "paired_train": ("paired", "train", None),
            "paired_validation": ("paired", "validation", None),
            "paired_test": ("paired", "test", None),
            "unpaired_base": ("unpaired", "test", "base_filter"),
            "unpaired_synthid": ("unpaired", "test", "sparse_support"),
        }[group]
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
                    "arm": arm,
                    "pilot": row["id"] in pilot_ids,
                    "sampling_seed": _stable_seed(selection_seed, row["id"]),
                }
            )
    return sorted(prompts, key=lambda row: row["prompt_id"])


def _schedule_units(
    prompts: list[dict[str, Any]], selection_seed: str, pilot_only: bool
) -> list[list[dict[str, Any]]]:
    eligible = [row for row in prompts if row["pilot"] or not pilot_only]
    units: list[tuple[str, list[dict[str, Any]]]] = []
    for row in eligible:
        if row["condition"] != "paired":
            continue
        units.append(
            (
                f"paired:{row['prompt_id']}",
                [
                    _job(row, "base_filter"),
                    _job(row, "sparse_support"),
                ],
            )
        )
    unpaired_by_arm = {
        arm: sorted(
            (
                row
                for row in eligible
                if row["condition"] == "unpaired" and row["arm"] == arm
            ),
            key=lambda row: _hash_bytes(
                selection_seed, f"unpaired-schedule:{arm}", row["prompt_id"]
            ),
        )
        for arm in ("base_filter", "sparse_support")
    }
    if len(unpaired_by_arm["base_filter"]) != len(unpaired_by_arm["sparse_support"]):
        raise AssertionError("unpaired arms are not balanced")
    for base, synthid in zip(
        unpaired_by_arm["base_filter"], unpaired_by_arm["sparse_support"], strict=True
    ):
        units.append(
            (
                f"unpaired:{base['prompt_id']}:{synthid['prompt_id']}",
                [_job(base, "base_filter"), _job(synthid, "sparse_support")],
            )
        )
    units.sort(key=lambda item: _hash_bytes(selection_seed, "unit-schedule", item[0]))
    result: list[list[dict[str, Any]]] = []
    for index, (_, jobs) in enumerate(units):
        if index % 2:
            jobs.reverse()
        result.append(jobs)
    return result


def _job(prompt: dict[str, Any], arm: str) -> dict[str, Any]:
    return {
        "schema": JOB_SCHEMA,
        "job_id": f"{prompt['prompt_id']}:{arm}",
        "prompt_id": prompt["prompt_id"],
        "prompt": prompt["prompt"],
        "openness_score": prompt["openness_score"],
        "prompt_chars": prompt["prompt_chars"],
        "stratum": prompt["stratum"],
        "condition": prompt["condition"],
        "split": prompt["split"],
        "arm": arm,
        "sampling_seed": prompt["sampling_seed"],
    }


def build_jobs(
    prompts: list[dict[str, Any]], selection_seed: str, pilot_only: bool
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for unit_index, unit in enumerate(
        _schedule_units(prompts, selection_seed, pilot_only)
    ):
        for job in unit:
            jobs.append({**job, "queue_index": len(jobs), "queue_unit": unit_index})
    return jobs


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _counts(rows: Iterable[dict[str, Any]], fields: tuple[str, ...]) -> dict[str, int]:
    return dict(
        sorted(
            Counter("/".join(str(row[field]) for field in fields) for row in rows).items()
        )
    )


def write_manifests(
    source: Path,
    output_dir: Path,
    source_repo: str,
    source_revision: str,
    selection_seed: str,
    design: Design,
) -> dict[str, Any]:
    source_rows = load_source(source)
    prompts = build_prompts(source_rows, design, selection_seed)
    jobs = build_jobs(prompts, selection_seed, pilot_only=False)
    pilot_jobs = build_jobs(prompts, selection_seed, pilot_only=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = output_dir / "prompts.jsonl"
    jobs_path = output_dir / "jobs.jsonl"
    pilot_path = output_dir / "pilot-jobs.jsonl"
    _write_jsonl(prompt_path, prompts)
    _write_jsonl(jobs_path, jobs)
    _write_jsonl(pilot_path, pilot_jobs)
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
        "selection_seed": selection_seed,
        "design": design.__dict__,
        "counts": {
            "prompts": len(prompts),
            "prompt_groups": _counts(prompts, ("condition", "split", "arm")),
            "jobs": len(jobs),
            "job_arms": _counts(jobs, ("arm",)),
            "pilot_jobs": len(pilot_jobs),
            "pilot_job_arms": _counts(pilot_jobs, ("arm",)),
        },
        "artifacts": {
            path.name: {"sha256": _file_sha256(path), "bytes": path.stat().st_size}
            for path in (prompt_path, jobs_path, pilot_path)
        },
    }
    meta_path = output_dir / "manifest.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--source-repo", default="xlr8harder/wildchat-filtered-rated-prompts"
    )
    parser.add_argument(
        "--source-revision",
        default="96357ecb1ff1291aba8fb9d9d1bcbbf38651f08e",
    )
    parser.add_argument("--selection-seed", default="synthid-wildchat-v1")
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
    )
    print(json.dumps(meta, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
