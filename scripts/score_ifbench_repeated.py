#!/usr/bin/env python3
"""Score cumulative repeated IFBench generations with the pinned verifier."""

from __future__ import annotations

import argparse
import collections
import dataclasses
import importlib
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from score_ifbench import _atomic_text, _metric_report, _percentile, _sha256


def _job_id(key: str, sample_index: int, arm: str) -> str:
    if sample_index == 0:
        return f"ifb-{int(key):03d}-{arm}"
    return f"ifb-{int(key):03d}-s{sample_index:05d}-{arm}"


def _validate_record(
    *,
    path: Path,
    record: dict[str, Any],
    source: dict[str, Any],
    sample_index: int,
    arm: str,
    expected_sampler: dict[str, Any],
) -> tuple[str, int, str]:
    if record.get("schema") != "synthid-ifbench-response/v1":
        raise ValueError(f"unexpected response schema: {path}")
    job = record.get("job")
    expected_job_id = _job_id(source["key"], sample_index, arm)
    if (
        not isinstance(job, dict)
        or job.get("job_id") != expected_job_id
        or job.get("ifbench_key") != source["key"]
        or job.get("arm") != arm
        or job.get("sample_index", 0) != sample_index
        or not isinstance(job.get("seed"), int)
    ):
        raise ValueError(f"invalid job identity: {path}")
    projection = record.get("prompt_projection")
    if projection != {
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
        raise ValueError(f"non-neutral transport sampler: {path}")
    xargs = request.get("vllm_xargs")
    if (
        not isinstance(xargs, dict)
        or not isinstance(xargs.get("synthid"), str)
        or json.loads(xargs["synthid"]) != expected_sampler
    ):
        raise ValueError(f"plugin sampler differs: {path}")
    if request.get("seed") != job["seed"]:
        raise ValueError(f"request seed differs: {path}")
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
    finish_reason = choice.get("finish_reason")
    if (
        not isinstance(content, str)
        or not isinstance(token_ids, list)
        or not all(isinstance(item, int) for item in token_ids)
        or completion_tokens != len(token_ids)
        or finish_reason not in {"stop", "length"}
    ):
        raise ValueError(f"invalid response payload: {path}")
    return content, completion_tokens, finish_reason


def _render_outputs(
    outputs: list[Any], prompt_rows: list[dict[str, Any]], sample_index: int
) -> str:
    return "".join(
        json.dumps(
            {
                "sample_index": sample_index,
                "ifbench_key": source["key"],
                **dataclasses.asdict(output),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n"
        for source, output in zip(prompt_rows, outputs, strict=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=("base", "synthid"), required=True)
    parser.add_argument("--k", type=int, required=True)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")

    run_path = args.run_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("schema") != "synthid-ifbench-run/v1":
        raise ValueError("unknown IFBench run schema")
    configuration = run["configuration"]
    expected_sampler = configuration[
        "base_sampling" if args.arm == "base" else "watermark"
    ]
    upstream_dir = args.run_dir / "provenance" / "ifbench-upstream"
    upstream_config = configuration["ifbench_upstream"]
    for relative, expected in upstream_config["files_sha256"].items():
        path = upstream_dir / relative
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"IFBench upstream provenance differs: {relative}")
    input_path = upstream_dir / "data" / "IFBench_test.jsonl"
    prompt_rows = [
        json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines()
    ]
    if len(prompt_rows) != 300:
        raise ValueError("pinned IFBench input must contain 300 rows")

    sys.path.insert(0, str(upstream_dir.resolve()))
    evaluation_lib = importlib.import_module("evaluation_lib")
    all_outputs: dict[str, list[Any]] = {"strict": [], "loose": []}
    lengths: list[int] = []
    finish_reasons: collections.Counter[str] = collections.Counter()
    per_sample: list[dict[str, Any]] = []
    response_files: list[str] = []
    strict_files: list[str] = []
    loose_files: list[str] = []
    output_dir = args.run_dir / "reports" / f"ifbench-k{args.k:04d}" / args.arm

    for sample_index in range(args.k):
        prompt_to_response: dict[str, str] = {}
        response_rows: list[dict[str, str]] = []
        for source in prompt_rows:
            job_id = _job_id(source["key"], sample_index, args.arm)
            path = args.run_dir / "responses" / f"{job_id}.json"
            if not path.is_file():
                raise ValueError(f"missing response: {path}")
            record = json.loads(path.read_text(encoding="utf-8"))
            content, completion_tokens, finish_reason = _validate_record(
                path=path,
                record=record,
                source=source,
                sample_index=sample_index,
                arm=args.arm,
                expected_sampler=expected_sampler,
            )
            prompt_to_response[source["prompt"]] = content
            response_rows.append({"prompt": source["prompt"], "response": content})
            lengths.append(completion_tokens)
            finish_reasons[finish_reason] += 1
        if len(prompt_to_response) != 300:
            raise ValueError(f"sample {sample_index} prompt mapping is not one-to-one")

        # Match official run_eval.py: strict cleans null kwargs in place, then
        # loose evaluates those same InputExample objects.
        inputs = evaluation_lib.read_prompt_list(str(input_path))
        strict_outputs = [
            evaluation_lib.test_instruction_following_strict(item, prompt_to_response)
            for item in inputs
        ]
        loose_outputs = [
            evaluation_lib.test_instruction_following_loose(item, prompt_to_response)
            for item in inputs
        ]
        all_outputs["strict"].extend(strict_outputs)
        all_outputs["loose"].extend(loose_outputs)
        per_sample.append(
            {
                "sample_index": sample_index,
                "strict_prompt_correct": sum(
                    output.follow_all_instructions for output in strict_outputs
                ),
                "loose_prompt_correct": sum(
                    output.follow_all_instructions for output in loose_outputs
                ),
            }
        )

        response_relative = f"responses/sample-{sample_index:05d}.jsonl"
        strict_relative = f"eval-results-strict/sample-{sample_index:05d}.jsonl"
        loose_relative = f"eval-results-loose/sample-{sample_index:05d}.jsonl"
        _atomic_text(
            output_dir / response_relative,
            "".join(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                for row in response_rows
            ),
        )
        _atomic_text(
            output_dir / strict_relative,
            _render_outputs(strict_outputs, prompt_rows, sample_index),
        )
        _atomic_text(
            output_dir / loose_relative,
            _render_outputs(loose_outputs, prompt_rows, sample_index),
        )
        response_files.append(response_relative)
        strict_files.append(strict_relative)
        loose_files.append(loose_relative)

    scorer_path = Path(__file__).resolve()
    _atomic_text(output_dir / "score_ifbench_repeated.py", scorer_path.read_text())
    report = {
        "schema": "synthid-ifbench-repeated-score/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "arm": args.arm,
        "k": args.k,
        "run_manifest_sha256": _sha256(run_path),
        "scorer": {
            "path": "score_ifbench_repeated.py",
            "sha256": _sha256(scorer_path),
        },
        "ifbench_upstream": upstream_config,
        "scoring": {
            "official_note": (
                "Each sample index is independently evaluated in the exact pinned "
                "official strict-then-loose verifier order; metrics then pool cells."
            ),
            "strict": _metric_report(all_outputs["strict"]),
            "loose": _metric_report(all_outputs["loose"]),
            "per_sample": per_sample,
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
        "files": {
            "responses": response_files,
            "strict": strict_files,
            "loose": loose_files,
        },
    }
    _atomic_text(
        output_dir / "report.json",
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
