#!/usr/bin/env python3
"""Freeze metadata for one matched sampling-profile WildChat pilot cell."""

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


SELECTED_CONFIGS = ("qwen_unwatermarked", "qwen_synthid_key_a")
EXPECTED_SPLITS = {"train": 700, "validation": 300, "test": 1_000}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_selected_jobs(path: Path) -> tuple[list[dict[str, Any]], str]:
    selected: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from error
            if row.get("condition") == "matched" and row.get(
                "dataset_config"
            ) in set(SELECTED_CONFIGS):
                selected.append(row)

    counts = Counter((row["dataset_config"], row["split"]) for row in selected)
    expected = Counter(
        {
            (config, split): count
            for config in SELECTED_CONFIGS
            for split, count in EXPECTED_SPLITS.items()
        }
    )
    if counts != expected:
        raise ValueError(f"selected cohort counts differ: {dict(counts)} != {dict(expected)}")
    if len(selected) != 4_000:
        raise ValueError(f"selected cohort has {len(selected)} jobs, expected 4000")

    by_prompt: dict[str, list[dict[str, Any]]] = {}
    for row in selected:
        by_prompt.setdefault(row["prompt_id"], []).append(row)
    if len(by_prompt) != 2_000:
        raise ValueError("selected cohort must contain exactly 2000 prompt IDs")
    for prompt_id, pair in by_prompt.items():
        if len(pair) != 2 or {row["dataset_config"] for row in pair} != set(
            SELECTED_CONFIGS
        ):
            raise ValueError(f"prompt {prompt_id} is not a complete base/key-A pair")
        if len({row["sampling_seed"] for row in pair}) != 1 or len(
            {row["prompt"] for row in pair}
        ) != 1:
            raise ValueError(f"prompt {prompt_id} does not share prompt and seed")

    canonical_ids = "".join(
        f"{row['job_id']}\n" for row in sorted(selected, key=lambda row: row["job_id"])
    ).encode()
    return selected, hashlib.sha256(canonical_ids).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--key-a-commitment", type=Path, required=True)
    parser.add_argument("--key-b-commitment", type=Path, required=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--purpose", default="paper-like decoding sensitivity pilot"
    )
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
    expected_jobs_hash = parent.get("artifacts", {}).get(args.jobs.name, {}).get(
        "sha256"
    )
    jobs_hash = _file_sha256(args.jobs)
    if jobs_hash != expected_jobs_hash:
        raise ValueError("jobs file differs from its parent manifest")
    selected, selection_sha256 = _load_selected_jobs(args.jobs)

    watermark_keys = {
        "key_a": load_key_commitment(args.key_a_commitment, "key_a"),
        "key_b": load_key_commitment(args.key_b_commitment, "key_b"),
    }
    _validate_key_descriptors(watermark_keys)
    parameters = watermark_keys["key_a"]["public_parameters"]
    expected_sampling = {
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
    }
    if {key: parameters.get(key) for key in expected_sampling} != expected_sampling:
        raise ValueError("key commitments do not use the requested sampling profile")

    output = copy.deepcopy(parent)
    output["generated_at"] = datetime.now(timezone.utc).isoformat()
    output["watermark_keys"] = watermark_keys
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
            "condition": "matched",
            "dataset_configs": list(SELECTED_CONFIGS),
            "job_ids_sha256": selection_sha256,
            "jobs": len(selected),
            "prompt_ids": len({row["prompt_id"] for row in selected}),
            "per_arm_split_counts": EXPECTED_SPLITS,
        },
        "internal_sampling": expected_sampling | {"min_p": 0.0},
        "factorial_cell": {
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
        },
        "reference": {
            "paper": "https://doi.org/10.1038/s41586-024-08025-4",
            "paper_models": [
                "Gemma 2B-IT",
                "Gemma 7B-IT",
                "Mistral 7B-IT v0.2",
            ],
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
                "selected_jobs": len(selected),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
