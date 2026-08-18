#!/usr/bin/env python3
"""Freeze a detector-blind, matched three-arm rephrasing cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ARMS = {
    "base": "qwen_unwatermarked",
    "key_a": "qwen_synthid_key_a",
    "key_b": "qwen_synthid_key_b",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_exclusive(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    with temporary.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def load_arm(path: Path, expected_config: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            row = json.loads(raw_line)
            prompt_id = row.get("prompt_id")
            token_ids = row.get("token_ids")
            text = row.get("response_text")
            if (
                not isinstance(prompt_id, str)
                or not prompt_id
                or not isinstance(text, str)
                or not text
                or not isinstance(token_ids, list)
                or not token_ids
                or any(
                    not isinstance(token, int) or isinstance(token, bool)
                    for token in token_ids
                )
                or row.get("dataset_config") != expected_config
                or row.get("split") != "matched_test"
            ):
                raise ValueError(f"invalid source row at {path}:{line_number}")
            if row.get("token_count") != len(token_ids):
                raise ValueError(f"token count mismatch at {path}:{line_number}")
            if prompt_id in rows:
                raise ValueError(f"duplicate prompt_id={prompt_id} in {path}")
            rows[prompt_id] = {
                "line_number": line_number,
                "line_sha256": hashlib.sha256(raw_line).hexdigest(),
                "row": row,
            }
    if not rows:
        raise ValueError(f"no source rows in {path}")
    return rows


def selection_rank(prompt_id: str, seed: int) -> bytes:
    return hashlib.blake2b(
        f"synthid-blind-rephrase:{seed}:{prompt_id}".encode(), digest_size=16
    ).digest()


def build_cohort(
    dataset_root: Path,
    sample_size: int,
    selection_seed: int,
    minimum_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sources: dict[str, dict[str, dict[str, Any]]] = {}
    source_files: dict[str, dict[str, Any]] = {}
    for arm, config in ARMS.items():
        path = dataset_root / config / "matched_test.jsonl"
        if not path.is_file():
            raise ValueError(f"missing source file: {path}")
        sources[arm] = load_arm(path, config)
        source_files[arm] = {
            "path": str(path),
            "sha256": file_sha256(path),
            "rows": len(sources[arm]),
            "dataset_config": config,
            "split": "matched_test",
        }

    prompt_sets = {arm: set(rows) for arm, rows in sources.items()}
    if len({frozenset(values) for values in prompt_sets.values()}) != 1:
        raise ValueError("matched-test prompt IDs differ between source arms")
    prompt_ids = next(iter(prompt_sets.values()))
    eligible = [
        prompt_id
        for prompt_id in prompt_ids
        if all(
            len(sources[arm][prompt_id]["row"]["token_ids"]) >= minimum_tokens
            for arm in ARMS
        )
    ]
    eligible.sort(key=lambda prompt_id: (selection_rank(prompt_id, selection_seed), prompt_id))
    if sample_size > len(eligible):
        raise ValueError(
            f"requested {sample_size} prompts but only {len(eligible)} are eligible"
        )
    selected = eligible[:sample_size]

    jobs: list[dict[str, Any]] = []
    arm_names = tuple(ARMS)
    for cohort_index, prompt_id in enumerate(selected):
        ordered_arms = (
            arm_names if cohort_index % 2 == 0 else tuple(reversed(arm_names))
        )
        prompt_values = {
            sources[arm][prompt_id]["row"].get("prompt") for arm in ARMS
        }
        if len(prompt_values) != 1:
            raise ValueError(f"prompt text differs between arms for {prompt_id}")
        for arm in ordered_arms:
            source = sources[arm][prompt_id]
            row = source["row"]
            source_record = {
                "arm": arm,
                "dataset_config": ARMS[arm],
                "split": "matched_test",
                "prompt_id": prompt_id,
                "response_text": row["response_text"],
                "token_ids": row["token_ids"],
                "token_count": row["token_count"],
                "finish_reason": row.get("finish_reason"),
                "cap_truncated": row.get("cap_truncated"),
                "model_id": row.get("model_id"),
                "model_revision": row.get("model_revision"),
                "model_dtype": row.get("model_dtype"),
                "sampling_parameters": row.get("sampling_parameters"),
                "watermark_key_id": row.get("watermark_key_id"),
                "watermark_commitment": row.get("watermark_commitment"),
                "source_line_number": source["line_number"],
                "source_line_sha256": source["line_sha256"],
            }
            jobs.append(
                {
                    "schema": "synthid-blind-rephrase-job/v1",
                    "queue_index": len(jobs),
                    "cohort_index": cohort_index,
                    "job_id": f"br-{cohort_index:04d}-{arm}",
                    "prompt_id": prompt_id,
                    "arm": arm,
                    "source": source_record,
                    "source_projection_sha256": hashlib.sha256(
                        canonical_json(source_record)
                    ).hexdigest(),
                }
            )

    metadata = {
        "schema": "synthid-blind-rephrase-cohort/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_dataset_root": str(dataset_root),
        "source_files": source_files,
        "selection": {
            "source_split": "matched_test",
            "condition": "all three arms have at least minimum_tokens",
            "minimum_tokens": minimum_tokens,
            "eligible_prompts": len(eligible),
            "sample_size": sample_size,
            "selection_seed": selection_seed,
            "ranking": "BLAKE2b-128('synthid-blind-rephrase:' + seed + ':' + prompt_id)",
            "detector_scores_used": False,
        },
        "arms": ARMS,
        "jobs": len(jobs),
    }
    return jobs, metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--selection-seed", type=int, default=20260818)
    parser.add_argument("--minimum-tokens", type=int, default=200)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    if args.sample_size < 1 or args.minimum_tokens < 1:
        parser.error("sample-size and minimum-tokens must be positive")

    jobs, metadata = build_cohort(
        args.dataset_root,
        args.sample_size,
        args.selection_seed,
        args.minimum_tokens,
    )
    jobs_bytes = b"".join(canonical_json(row) + b"\n" for row in jobs)
    metadata["jobs_sha256"] = hashlib.sha256(jobs_bytes).hexdigest()
    metadata["jobs_bytes"] = len(jobs_bytes)
    write_exclusive(args.output_dir / "jobs.jsonl", jobs_bytes)
    write_exclusive(
        args.output_dir / "manifest.json",
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True).encode()
        + b"\n",
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "prompts": args.sample_size,
                "jobs": len(jobs),
                "eligible_prompts": metadata["selection"]["eligible_prompts"],
                "jobs_sha256": metadata["jobs_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
