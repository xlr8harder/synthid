#!/usr/bin/env python3
"""Score one completed IFBench arm with the run-pinned official verifier."""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import importlib
import json
import os
import statistics
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from error
            if not isinstance(value, dict):
                raise ValueError(f"non-object JSON at {path}:{line_number}")
            rows.append(value)
    return rows


def _percentile(values: list[int], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _metric_report(outputs: list[Any]) -> dict[str, Any]:
    prompt_correct = sum(output.follow_all_instructions for output in outputs)
    instruction_total = sum(len(output.follow_instruction_list) for output in outputs)
    instruction_correct = sum(
        sum(output.follow_instruction_list) for output in outputs
    )
    tier0_total: collections.Counter[str] = collections.Counter()
    tier0_correct: collections.Counter[str] = collections.Counter()
    tier1_total: collections.Counter[str] = collections.Counter()
    tier1_correct: collections.Counter[str] = collections.Counter()
    for output in outputs:
        for instruction_id, followed in zip(
            output.instruction_id_list, output.follow_instruction_list, strict=True
        ):
            tier0 = instruction_id.split(":", maxsplit=1)[0]
            tier0_total[tier0] += 1
            tier1_total[instruction_id] += 1
            if followed:
                tier0_correct[tier0] += 1
                tier1_correct[instruction_id] += 1

    def categories(
        totals: collections.Counter[str], correct: collections.Counter[str]
    ) -> dict[str, dict[str, float | int]]:
        return {
            key: {
                "correct": correct[key],
                "total": total,
                "accuracy": correct[key] / total,
            }
            for key, total in sorted(totals.items())
        }

    return {
        "prompt": {
            "correct": prompt_correct,
            "total": len(outputs),
            "accuracy": prompt_correct / len(outputs),
        },
        "instruction": {
            "correct": instruction_correct,
            "total": instruction_total,
            "accuracy": instruction_correct / instruction_total,
        },
        "tier0": categories(tier0_total, tier0_correct),
        "tier1": categories(tier1_total, tier1_correct),
    }


def _output_jsonl(outputs: list[Any]) -> str:
    return "".join(
        json.dumps(dataclasses.asdict(output), ensure_ascii=False, sort_keys=True)
        + "\n"
        for output in outputs
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=("base", "synthid"), required=True)
    parser.add_argument("--upstream-dir", type=Path)
    args = parser.parse_args()

    run = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("schema") != "synthid-ifbench-run/v1":
        raise ValueError("unknown IFBench run schema")
    configuration = run.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("run configuration is missing")
    upstream_config = configuration.get("ifbench_upstream")
    if not isinstance(upstream_config, dict):
        raise ValueError("run lacks IFBench upstream provenance")
    upstream_dir = args.upstream_dir or (
        args.run_dir / "provenance" / "ifbench-upstream"
    )
    expected_hashes = upstream_config.get("files_sha256")
    if not isinstance(expected_hashes, dict):
        raise ValueError("run lacks IFBench upstream hashes")
    for relative, expected in expected_hashes.items():
        path = upstream_dir / relative
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"IFBench upstream provenance differs: {relative}")

    input_path = upstream_dir / "data" / "IFBench_test.jsonl"
    prompt_rows = _read_jsonl(input_path)
    if len(prompt_rows) != 300:
        raise ValueError(f"expected 300 prompts, got {len(prompt_rows)}")
    response_paths = sorted(
        (args.run_dir / "responses").glob(f"ifb-*-{args.arm}.json")
    )
    if len(response_paths) != 300:
        raise ValueError(
            f"expected 300 {args.arm} responses, got {len(response_paths)}"
        )

    by_key: dict[str, dict[str, Any]] = {}
    lengths: list[int] = []
    finish_reasons: collections.Counter[str] = collections.Counter()
    prompt_to_response: dict[str, str] = {}
    expected_sampler = configuration[
        "base_sampling" if args.arm == "base" else "watermark"
    ]
    for path in response_paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") != "synthid-ifbench-response/v1":
            raise ValueError(f"unexpected response schema: {path}")
        job = record.get("job")
        if not isinstance(job, dict) or job.get("arm") != args.arm:
            raise ValueError(f"invalid job projection: {path}")
        key = job.get("ifbench_key")
        if not isinstance(key, str) or key in by_key:
            raise ValueError(f"invalid or duplicate IFBench key: {path}")
        request = record.get("request")
        if not isinstance(request, dict):
            raise ValueError(f"missing request: {path}")
        neutral = {
            "temperature": request.get("temperature"),
            "top_k": request.get("top_k"),
            "top_p": request.get("top_p"),
        }
        if neutral != {"temperature": 1.0, "top_k": 0, "top_p": 1.0}:
            raise ValueError(f"non-neutral transport sampler: {path}")
        xargs = request.get("vllm_xargs")
        if not isinstance(xargs, dict) or not isinstance(xargs.get("synthid"), str):
            raise ValueError(f"missing plugin payload: {path}")
        if json.loads(xargs["synthid"]) != expected_sampler:
            raise ValueError(f"plugin sampler differs from run manifest: {path}")
        response = record.get("response")
        if not isinstance(response, dict):
            raise ValueError(f"missing response: {path}")
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError(f"invalid response choices: {path}")
        choice = choices[0]
        content = choice.get("message", {}).get("content")
        token_ids = choice.get("token_ids")
        completion_tokens = response.get("usage", {}).get("completion_tokens")
        if (
            not isinstance(content, str)
            or not isinstance(token_ids, list)
            or not all(isinstance(item, int) for item in token_ids)
            or completion_tokens != len(token_ids)
        ):
            raise ValueError(f"invalid response payload: {path}")
        projection = record.get("prompt_projection")
        if not isinstance(projection, dict) or projection.get("prompt") != request.get(
            "messages", [{}]
        )[0].get("content"):
            raise ValueError(f"prompt projection differs: {path}")
        by_key[key] = record
        prompt_to_response[projection["prompt"]] = content
        lengths.append(completion_tokens)
        finish_reasons[choice.get("finish_reason")] += 1

    expected_keys = {str(index) for index in range(300)}
    if set(by_key) != expected_keys:
        raise ValueError("response key set differs from IFBench keys 0..299")
    for prompt_row in prompt_rows:
        record = by_key[prompt_row["key"]]
        projection = record["prompt_projection"]
        if projection != {
            "prompt": prompt_row["prompt"],
            "instruction_id_list": prompt_row["instruction_id_list"],
            "kwargs": prompt_row["kwargs"],
        }:
            raise ValueError(f"response prompt projection differs: {prompt_row['key']}")
    if len(prompt_to_response) != 300:
        raise ValueError("prompt/response mapping is not one-to-one")

    sys.path.insert(0, str(upstream_dir.resolve()))
    evaluation_lib = importlib.import_module("evaluation_lib")
    # Match the official run_eval.py execution order. The strict verifier
    # removes null kwargs in place, and the loose verifier relies on those
    # cleaned InputExample objects rather than re-reading the source file.
    inputs = evaluation_lib.read_prompt_list(str(input_path))
    strict_outputs = [
        evaluation_lib.test_instruction_following_strict(item, prompt_to_response)
        for item in inputs
    ]
    loose_outputs = [
        evaluation_lib.test_instruction_following_loose(item, prompt_to_response)
        for item in inputs
    ]

    output_dir = args.run_dir / "reports" / "ifbench" / args.arm
    scorer_path = Path(__file__).resolve()
    official_responses = "".join(
        json.dumps(
            {"prompt": row["prompt"], "response": prompt_to_response[row["prompt"]]},
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n"
        for row in prompt_rows
    )
    _atomic_text(output_dir / "responses.jsonl", official_responses)
    _atomic_text(output_dir / "score_ifbench.py", scorer_path.read_text(encoding="utf-8"))
    _atomic_text(output_dir / "eval-results-strict.jsonl", _output_jsonl(strict_outputs))
    _atomic_text(output_dir / "eval-results-loose.jsonl", _output_jsonl(loose_outputs))
    report = {
        "schema": "synthid-ifbench-score/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "arm": args.arm,
        "run_manifest_sha256": _sha256(args.run_dir / "run.json"),
        "scorer": {
            "path": "score_ifbench.py",
            "sha256": _sha256(scorer_path),
        },
        "ifbench_upstream": upstream_config,
        "scoring": {
            "official_note": (
                "IFBench generally reports prompt-level loose accuracy. This run "
                "uses the official verifier pinned in run provenance."
            ),
            "strict": _metric_report(strict_outputs),
            "loose": _metric_report(loose_outputs),
        },
        "generation": {
            "responses": len(lengths),
            "completion_tokens": sum(lengths),
            "mean_completion_tokens": statistics.fmean(lengths),
            "median_completion_tokens": statistics.median(lengths),
            "p90_completion_tokens": _percentile(lengths, 0.9),
            "max_completion_tokens": max(lengths),
            "finish_reasons": dict(sorted(finish_reasons.items())),
        },
    }
    _atomic_text(
        output_dir / "report.json",
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
