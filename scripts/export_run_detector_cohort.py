#!/usr/bin/env python3
"""Export a filtered raw-response run cohort as detector-ready JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from collections import Counter
from pathlib import Path
from typing import Any


def _selected_arm(job: dict[str, Any], positive_config: str) -> str | None:
    dataset_config = job.get("dataset_config")
    if dataset_config == "qwen_unwatermarked":
        return "base"
    if dataset_config == positive_config:
        return "synthid"
    if dataset_config is not None:
        return None
    arm = job.get("arm")
    return {
        "base": "base",
        "base_filter": "base",
        "synthid": "synthid",
        "sparse_support": "synthid",
    }.get(arm)


def export(
    run_dir: Path,
    output: Path,
    *,
    positive_config: str,
    condition: str,
    split: str,
) -> dict[str, Any]:
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    paths = sorted((run_dir / "responses").glob("*.json"))
    if not paths:
        raise ValueError(f"no responses under {run_dir}")
    rows = []
    seen_job_ids = set()
    sampling_profiles = set()
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        job = record.get("job")
        choices = record.get("response", {}).get("choices")
        if not isinstance(job, dict) or not isinstance(choices, list) or len(choices) != 1:
            raise ValueError(f"malformed response: {path}")
        if job.get("condition") != condition or job.get("split") != split:
            continue
        arm = _selected_arm(job, positive_config)
        if arm is None:
            continue
        token_ids = choices[0].get("token_ids")
        if not isinstance(token_ids, list) or not token_ids or any(
            not isinstance(token_id, int) or isinstance(token_id, bool)
            for token_id in token_ids
        ):
            raise ValueError(f"missing integer token IDs: {path}")
        job_id = job.get("job_id")
        prompt_id = job.get("prompt_id")
        if not isinstance(job_id, str) or not isinstance(prompt_id, str):
            raise ValueError(f"missing job identity: {path}")
        if job_id in seen_job_ids:
            raise ValueError(f"duplicate job ID: {job_id}")
        seen_job_ids.add(job_id)
        public = (
            record.get("request_projection", {})
            .get("sampling", {})
            .get("public_synthid_config", {})
        )
        profile = (
            public.get("temperature"),
            public.get("top_k"),
            public.get("top_p"),
        )
        if not all(isinstance(value, (int, float)) for value in profile):
            raise ValueError(f"response has no public sampling profile: {path}")
        sampling_profiles.add(profile)
        rows.append(
            {
                "source": str(path.relative_to(run_dir)),
                "job_id": job_id,
                "prompt_id": prompt_id,
                "condition": condition,
                "split": split,
                "arm": arm,
                "dataset_config": job.get("dataset_config"),
                "sampling_seed": job.get("sampling_seed"),
                "token_count": len(token_ids),
                "token_ids": token_ids,
            }
        )
    if not rows:
        raise ValueError("filters selected no response rows")
    if len(sampling_profiles) != 1:
        raise ValueError(f"selected rows mix sampling profiles: {sampling_profiles}")
    counts = Counter(row["arm"] for row in rows)
    prompt_sets = {
        arm: {row["prompt_id"] for row in rows if row["arm"] == arm}
        for arm in counts
    }
    if set(counts) != {"base", "synthid"} or prompt_sets["base"] != prompt_sets["synthid"]:
        raise ValueError("selected cohort is not a complete prompt-matched pair set")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.parent / f".{output.name}.{uuid.uuid4().hex}.tmp"
    digest = hashlib.sha256()
    with temporary.open("xb") as handle:
        for row in rows:
            encoded = (json.dumps(row, sort_keys=True) + "\n").encode()
            handle.write(encoded)
            digest.update(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    temperature, top_k, top_p = sampling_profiles.pop()
    return {
        "output": str(output),
        "sha256": digest.hexdigest(),
        "rows": len(rows),
        "prompt_pairs": len(prompt_sets["base"]),
        "arms": dict(sorted(counts.items())),
        "sampling": {"temperature": temperature, "top_k": top_k, "top_p": top_p},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--positive-dataset-config", required=True)
    parser.add_argument("--condition", default="matched")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    print(
        json.dumps(
            export(
                args.run_dir,
                args.output,
                positive_config=args.positive_dataset_config,
                condition=args.condition,
                split=args.split,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
