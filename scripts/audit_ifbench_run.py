#!/usr/bin/env python3
"""Fail-fast structural audit for a completed paired IFBench run."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ARMS = ("base", "synthid")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    args = parser.parse_args()

    run_path = args.run_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("schema") != "synthid-ifbench-run/v1":
        raise ValueError("unknown run schema")
    configuration = run.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("missing run configuration")
    expected_configs = {
        "base": configuration.get("base_sampling"),
        "synthid": configuration.get("watermark"),
    }
    input_path = (
        args.run_dir
        / "provenance"
        / "ifbench-upstream"
        / "data"
        / "IFBench_test.jsonl"
    )
    input_rows = [
        json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines()
    ]
    if len(input_rows) != 300:
        raise ValueError("pinned IFBench input does not contain 300 rows")
    inputs = {row["key"]: row for row in input_rows}
    expected_names = {
        f"ifb-{index:03d}-{arm}.json" for index in range(300) for arm in ARMS
    }
    response_dir = args.run_dir / "responses"
    actual_names = {path.name for path in response_dir.glob("*.json")}
    if actual_names != expected_names:
        raise ValueError(
            "response filenames differ: "
            f"missing={sorted(expected_names - actual_names)[:5]} "
            f"unexpected={sorted(actual_names - expected_names)[:5]}"
        )

    seeds: dict[str, dict[str, int]] = collections.defaultdict(dict)
    finishes: dict[str, collections.Counter[str]] = {
        arm: collections.Counter() for arm in ARMS
    }
    tokens: collections.Counter[str] = collections.Counter()
    for index in range(300):
        key = str(index)
        for arm in ARMS:
            path = response_dir / f"ifb-{index:03d}-{arm}.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("schema") != "synthid-ifbench-response/v1":
                raise ValueError(f"unexpected response schema: {path}")
            job = record.get("job")
            if (
                not isinstance(job, dict)
                or job.get("job_id") != f"ifb-{index:03d}-{arm}"
                or job.get("ifbench_key") != key
                or job.get("arm") != arm
                or not isinstance(job.get("seed"), int)
            ):
                raise ValueError(f"invalid job identity: {path}")
            seeds[key][arm] = job["seed"]
            source = inputs[key]
            projection = record.get("prompt_projection")
            expected_projection = {
                "prompt": source["prompt"],
                "instruction_id_list": source["instruction_id_list"],
                "kwargs": source["kwargs"],
            }
            if projection != expected_projection:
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
            ):
                raise ValueError(f"plugin sampler differs: {path}")
            if request.get("seed") != job["seed"]:
                raise ValueError(f"request seed differs: {path}")
            response = record.get("response")
            if not isinstance(response, dict):
                raise ValueError(f"missing response: {path}")
            choice = response.get("choices", [None])[0]
            if not isinstance(choice, dict):
                raise ValueError(f"missing response choice: {path}")
            token_ids = choice.get("token_ids")
            completion_tokens = response.get("usage", {}).get("completion_tokens")
            if (
                not isinstance(token_ids, list)
                or not all(isinstance(item, int) for item in token_ids)
                or completion_tokens != len(token_ids)
            ):
                raise ValueError(f"response token projection differs: {path}")
            finish_reason = choice.get("finish_reason")
            if finish_reason not in {"stop", "length"}:
                raise ValueError(f"unexpected finish reason: {path}")
            finishes[arm][finish_reason] += 1
            tokens[arm] += completion_tokens

    for key, pair in seeds.items():
        if set(pair) != set(ARMS) or pair["base"] != pair["synthid"]:
            raise ValueError(f"unpaired request seed for IFBench key {key}: {pair}")
    attempts = list((args.run_dir / "attempts").glob("**/*.json"))
    for arm in ARMS:
        report_path = args.run_dir / "reports" / "ifbench" / arm / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("schema") != "synthid-ifbench-score/v1" or report.get(
            "arm"
        ) != arm:
            raise ValueError(f"invalid score report: {report_path}")

    script_path = Path(__file__).resolve()
    report = {
        "schema": "synthid-ifbench-audit/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "responses": len(actual_names),
        "responses_per_arm": 300,
        "paired_seeds": len(seeds),
        "failed_attempt_records": len(attempts),
        "completion_tokens": dict(tokens),
        "finish_reasons": {
            arm: dict(sorted(counts.items())) for arm, counts in finishes.items()
        },
        "run_manifest_sha256": _sha256(run_path),
        "audit_code": {
            "path": "audit_ifbench_run.py",
            "sha256": _sha256(script_path),
        },
    }
    output_dir = args.run_dir / "reports" / "audit"
    _atomic_text(output_dir / "audit_ifbench_run.py", script_path.read_text())
    _atomic_text(
        output_dir / "report.json",
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
