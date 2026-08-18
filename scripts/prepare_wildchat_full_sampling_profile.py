#!/usr/bin/env python3
"""Freeze a new sampling profile over the full three-arm WildChat queue."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prepare_wildchat_three_arm import (
    DATASET_CONFIGS,
    META_SCHEMA,
    _validate_key_descriptors,
    load_key_commitment,
)


EXPECTED_SPLITS = {"train": 7_000, "validation": 3_000, "test": 10_000}
EXPECTED_ROWS = 120_000
EXPECTED_PROMPTS = 80_000


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_jobs(path: Path) -> tuple[int, int, str]:
    rows = 0
    prompt_ids: set[str] = set()
    counts: Counter[tuple[str, str, str]] = Counter()
    job_ids: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row: dict[str, Any] = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from error
            if row.get("queue_index") != rows:
                raise ValueError(f"non-contiguous queue index at {path}:{line_number}")
            counts[(row["dataset_config"], row["condition"], row["split"])] += 1
            prompt_ids.add(row["prompt_id"])
            job_ids.append(row["job_id"])
            rows += 1

    expected = Counter(
        {
            (config, condition, split): count
            for config in DATASET_CONFIGS
            for condition in ("matched", "unmatched")
            for split, count in EXPECTED_SPLITS.items()
        }
    )
    if counts != expected:
        raise ValueError("full jobs manifest does not have the frozen split counts")
    if rows != EXPECTED_ROWS or len(prompt_ids) != EXPECTED_PROMPTS:
        raise ValueError(
            f"unexpected full queue shape: rows={rows}, prompts={len(prompt_ids)}"
        )
    selection_hash = hashlib.sha256(
        "".join(f"{job_id}\n" for job_id in sorted(job_ids)).encode()
    ).hexdigest()
    return rows, len(prompt_ids), selection_hash


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--key-a-commitment", type=Path, required=True)
    parser.add_argument("--key-b-commitment", type=Path, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--top-p", type=float, required=True)
    parser.add_argument("--purpose", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.temperature <= 0:
        parser.error("--temperature must be > 0")
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")

    parent = json.loads(args.parent_manifest.read_text(encoding="utf-8"))
    if parent.get("schema") != META_SCHEMA:
        raise ValueError("unknown parent manifest schema")
    jobs_hash = _file_sha256(args.jobs)
    expected_hash = parent.get("artifacts", {}).get(args.jobs.name, {}).get("sha256")
    if jobs_hash != expected_hash:
        raise ValueError("jobs file differs from its parent manifest")
    rows, prompt_ids, selection_hash = _validate_jobs(args.jobs)

    watermark_keys = {
        "key_a": load_key_commitment(args.key_a_commitment, "key_a"),
        "key_b": load_key_commitment(args.key_b_commitment, "key_b"),
    }
    _validate_key_descriptors(watermark_keys)
    expected_sampling = {
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
    }
    for key_id, descriptor in watermark_keys.items():
        parameters = descriptor["public_parameters"]
        observed = {key: parameters.get(key) for key in expected_sampling}
        if observed != expected_sampling:
            raise ValueError(
                f"{key_id} commitment does not use the requested sampling profile"
            )

    output = copy.deepcopy(parent)
    output["generated_at"] = datetime.now(timezone.utc).isoformat()
    output["watermark_keys"] = watermark_keys
    output["generation_contract"]["effective_sampling_fields"] = (
        expected_sampling | {"min_p": 0.0}
    )
    output["generation_contract"]["vllm_sampling_fields"] = {
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "min_p": 0.0,
    }
    output["derived_experiment"] = {
        "schema": "synthid-wildchat-derived-experiment/v1",
        "purpose": args.purpose,
        "parent_manifest": {
            "filename": args.parent_manifest.name,
            "sha256": _file_sha256(args.parent_manifest),
        },
        "jobs": {"filename": args.jobs.name, "sha256": jobs_hash},
        "selection": {
            "conditions": ["matched", "unmatched"],
            "dataset_configs": list(DATASET_CONFIGS),
            "job_ids_sha256": selection_hash,
            "jobs": rows,
            "prompt_ids": prompt_ids,
            "per_arm_condition_split_counts": EXPECTED_SPLITS,
        },
        "internal_sampling": expected_sampling | {"min_p": 0.0},
        "reference": {
            "paper": "https://doi.org/10.1038/s41586-024-08025-4",
            "headline_temperature": 0.7,
            "paper_top_k": 100,
        },
    }
    if output.get("dataset_configs") != list(DATASET_CONFIGS):
        raise ValueError("parent dataset configuration contract changed")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": _file_sha256(args.output),
                "selected_jobs": rows,
                "prompt_ids": prompt_ids,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
