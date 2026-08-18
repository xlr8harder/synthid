#!/usr/bin/env python3
"""Fail-fast audit for a cumulative repeated paired IFBench run."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path


ARMS = ("base", "synthid")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _job_id(key: str, sample_index: int, arm: str) -> str:
    if sample_index == 0:
        return f"ifb-{int(key):03d}-{arm}"
    return f"ifb-{int(key):03d}-s{sample_index:05d}-{arm}"


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    with temporary.open("x", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, required=True)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")

    run_path = args.run_dir / "run.json"
    run = json.loads(run_path.read_text())
    if run.get("schema") != "synthid-ifbench-run/v1":
        raise ValueError("unknown run schema")
    configuration = run["configuration"]
    expected_configs = {
        "base": configuration["base_sampling"],
        "synthid": configuration["watermark"],
    }
    input_path = (
        args.run_dir
        / "provenance"
        / "ifbench-upstream"
        / "data"
        / "IFBench_test.jsonl"
    )
    input_rows = [json.loads(line) for line in input_path.read_text().splitlines()]
    if len(input_rows) != 300:
        raise ValueError("pinned IFBench input does not contain 300 rows")
    inputs = {row["key"]: row for row in input_rows}
    expected_names = {
        f"{_job_id(str(index), sample_index, arm)}.json"
        for sample_index in range(args.k)
        for index in range(300)
        for arm in ARMS
    }
    response_dir = args.run_dir / "responses"
    actual_names = {path.name for path in response_dir.glob("*.json")}
    if actual_names != expected_names:
        raise ValueError(
            "response filenames differ: "
            f"missing={sorted(expected_names - actual_names)[:5]} "
            f"unexpected={sorted(actual_names - expected_names)[:5]}"
        )

    parent_checksums_path = args.run_dir / "provenance" / "parent-CHECKSUMS.json"
    parent_checksums = json.loads(parent_checksums_path.read_text())
    parent_entries = {entry["path"]: entry for entry in parent_checksums["files"]}
    pair_seeds: dict[tuple[int, str], dict[str, int]] = collections.defaultdict(dict)
    finishes = {arm: collections.Counter() for arm in ARMS}
    tokens: collections.Counter[str] = collections.Counter()
    for sample_index in range(args.k):
        for index in range(300):
            key = str(index)
            for arm in ARMS:
                job_id = _job_id(key, sample_index, arm)
                path = response_dir / f"{job_id}.json"
                if sample_index == 0:
                    parent_entry = parent_entries[f"responses/{path.name}"]
                    if (
                        path.stat().st_size != parent_entry["size"]
                        or _sha256(path) != parent_entry["sha256"]
                    ):
                        raise ValueError(f"imported parent response differs: {path}")
                record = json.loads(path.read_text())
                if record.get("schema") != "synthid-ifbench-response/v1":
                    raise ValueError(f"unexpected response schema: {path}")
                job = record.get("job")
                if (
                    not isinstance(job, dict)
                    or job.get("job_id") != job_id
                    or job.get("ifbench_key") != key
                    or job.get("sample_index", 0) != sample_index
                    or job.get("arm") != arm
                    or not isinstance(job.get("seed"), int)
                ):
                    raise ValueError(f"invalid job identity: {path}")
                pair_seeds[(sample_index, key)][arm] = job["seed"]
                source = inputs[key]
                if record.get("prompt_projection") != {
                    "prompt": source["prompt"],
                    "instruction_id_list": source["instruction_id_list"],
                    "kwargs": source["kwargs"],
                }:
                    raise ValueError(f"prompt projection differs: {path}")
                request = record.get("request")
                if not isinstance(request, dict):
                    raise ValueError(f"missing request: {path}")
                if {
                    "temperature": request.get("temperature"),
                    "top_k": request.get("top_k"),
                    "top_p": request.get("top_p"),
                } != {"temperature": 1.0, "top_k": 0, "top_p": 1.0}:
                    raise ValueError(f"transport sampler is not neutral: {path}")
                xargs = request.get("vllm_xargs")
                if (
                    not isinstance(xargs, dict)
                    or not isinstance(xargs.get("synthid"), str)
                    or json.loads(xargs["synthid"]) != expected_configs[arm]
                    or request.get("seed") != job["seed"]
                ):
                    raise ValueError(f"plugin configuration or seed differs: {path}")
                response = record.get("response")
                choice = response.get("choices", [None])[0]
                if not isinstance(choice, dict):
                    raise ValueError(f"missing response choice: {path}")
                token_ids = choice.get("token_ids")
                completion_tokens = response.get("usage", {}).get("completion_tokens")
                if (
                    not isinstance(token_ids, list)
                    or not all(isinstance(item, int) for item in token_ids)
                    or completion_tokens != len(token_ids)
                    or choice.get("finish_reason") not in {"stop", "length"}
                ):
                    raise ValueError(f"response payload differs: {path}")
                finishes[arm][choice["finish_reason"]] += 1
                tokens[arm] += completion_tokens

    for identity, seeds in pair_seeds.items():
        if set(seeds) != set(ARMS) or seeds["base"] != seeds["synthid"]:
            raise ValueError(f"unpaired seed: {identity}: {seeds}")
    for arm in ARMS:
        report_path = (
            args.run_dir
            / "reports"
            / f"ifbench-k{args.k:04d}"
            / arm
            / "report.json"
        )
        report = json.loads(report_path.read_text())
        if (
            report.get("schema") != "synthid-ifbench-repeated-score/v1"
            or report.get("arm") != arm
            or report.get("k") != args.k
        ):
            raise ValueError(f"score report differs: {report_path}")
    comparison_path = (
        args.run_dir
        / "reports"
        / f"ifbench-k{args.k:04d}"
        / "paired-comparison"
        / "report.json"
    )
    comparison = json.loads(comparison_path.read_text())
    if comparison.get("k") != args.k:
        raise ValueError("paired comparison k differs")

    attempts = list((args.run_dir / "attempts").glob("**/*.json"))
    script_path = Path(__file__).resolve()
    report = {
        "schema": "synthid-ifbench-repeated-audit/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "k": args.k,
        "responses": len(actual_names),
        "responses_per_arm": 300 * args.k,
        "paired_seeds": len(pair_seeds),
        "imported_parent_responses_verified": 600,
        "failed_attempt_records": len(attempts),
        "completion_tokens": dict(tokens),
        "finish_reasons": {
            arm: dict(sorted(counts.items())) for arm, counts in finishes.items()
        },
        "run_manifest_sha256": _sha256(run_path),
        "comparison_sha256": _sha256(comparison_path),
        "audit_code": {
            "path": "audit_ifbench_repeated.py",
            "sha256": _sha256(script_path),
        },
    }
    output_dir = (
        args.run_dir / "reports" / f"ifbench-k{args.k:04d}" / "audit"
    )
    _atomic_text(output_dir / "audit_ifbench_repeated.py", script_path.read_text())
    _atomic_text(
        output_dir / "report.json",
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
