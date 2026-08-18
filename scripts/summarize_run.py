#!/usr/bin/env python3
"""Produce one immutable, length-bias-aware score snapshot for a run."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import regex

BOX_PATTERN = regex.compile(r"(?:boxed|fbox)\{((?:[^{}]|\{(?1)\})*)\}")


def _parse_aime_answer(text: str) -> tuple[int | None, str]:
    matches = list(BOX_PATTERN.finditer(text))
    if matches:
        candidate = matches[-1].group(1)
        method = "last_boxed"
    else:
        integers = regex.findall(r"(?<![\d.])-?\d+(?![\d.])", text)
        if not integers:
            return None, "missing"
        candidate = integers[-1]
        method = "fallback_last_integer"
    normalized = candidate.replace(",", "").replace("$", "").strip()
    normalized = regex.sub(r"\\(?:text|mathrm)\s*\{([^{}]*)\}", r"\1", normalized)
    normalized = regex.sub(r"\s+", "", normalized)
    if not regex.fullmatch(r"\d{1,3}", normalized):
        return None, f"unparsed_{method}"
    value = int(normalized)
    return (value, method) if 0 <= value <= 999 else (None, f"out_of_range_{method}")


def _score(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"n": 0, "accuracy": None}
    return {
        "n": len(records),
        "correct": sum(record["correct"] for record in records),
        "accuracy": sum(record["correct"] for record in records) / len(records),
        "completion_tokens": {
            "total": sum(record["completion_tokens"] for record in records),
            "mean": statistics.fmean(record["completion_tokens"] for record in records),
            "median": statistics.median(
                record["completion_tokens"] for record in records
            ),
            "max": max(record["completion_tokens"] for record in records),
        },
        "parse_failures": sum(record["parsed_answer"] is None for record in records),
        "fallback_parses": sum(
            record["parse_method"] == "fallback_last_integer" for record in records
        ),
        "length_finishes": sum(
            record["finish_reason"] == "length" for record in records
        ),
    }


def build_report(problems_path: Path, run_dir: Path) -> dict[str, Any]:
    problem_manifest = json.loads(problems_path.read_text(encoding="utf-8"))
    gold = {
        int(problem["problem_id"]): int(problem["gold_answer"])
        for problem in problem_manifest["problems"]
    }
    run_manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    records = []
    seen = set()
    for path in sorted((run_dir / "responses").glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("schema") != "synthid-aime-response/v1":
            raise ValueError(f"unknown response schema in {path}")
        job = raw["job"]
        key = (int(job["problem_id"]), int(job["sample_index"]), job["arm"])
        if key in seen:
            raise ValueError(f"duplicate response identity {key}")
        seen.add(key)
        if key[0] not in gold or key[2] not in {"base", "synthid"}:
            raise ValueError(f"unknown response identity {key}")
        response = raw["response"]
        choice = response["choices"][0]
        text = choice["message"]["content"]
        parsed, method = _parse_aime_answer(text)
        records.append(
            {
                "problem_id": key[0],
                "sample_index": key[1],
                "arm": key[2],
                "parsed_answer": parsed,
                "parse_method": method,
                "correct": parsed == gold[key[0]],
                "completion_tokens": response["usage"]["completion_tokens"],
                "finish_reason": choice.get("finish_reason"),
            }
        )

    by_arm = {
        arm: [record for record in records if record["arm"] == arm]
        for arm in ("base", "synthid")
    }
    identities = {(r["problem_id"], r["sample_index"], r["arm"]): r for r in records}
    paired = []
    for problem_id in range(1, 31):
        sample_indices = {
            record["sample_index"]
            for record in records
            if record["problem_id"] == problem_id
        }
        for sample_index in sample_indices:
            base = identities.get((problem_id, sample_index, "base"))
            synthid = identities.get((problem_id, sample_index, "synthid"))
            if base is not None and synthid is not None:
                paired.append(
                    {
                        "problem_id": problem_id,
                        "sample_index": sample_index,
                        "base_correct": base["correct"],
                        "synthid_correct": synthid["correct"],
                        "difference": int(synthid["correct"]) - int(base["correct"]),
                    }
                )

    contiguous_counts = []
    for problem_id in range(1, 31):
        for arm in ("base", "synthid"):
            present = {
                record["sample_index"]
                for record in by_arm[arm]
                if record["problem_id"] == problem_id
            }
            count = 0
            while count in present:
                count += 1
            contiguous_counts.append(count)
    balanced_k = min(contiguous_counts, default=0)
    balanced = {
        arm: [record for record in by_arm[arm] if record["sample_index"] < balanced_k]
        for arm in ("base", "synthid")
    }

    per_problem = {}
    for problem_id in range(1, 31):
        per_problem[str(problem_id)] = {
            arm: _score(
                [record for record in by_arm[arm] if record["problem_id"] == problem_id]
            )
            for arm in ("base", "synthid")
        }
    paired_differences = [pair["difference"] for pair in paired]
    return {
        "schema": "synthid-aime-score/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scoring": {
            "parser": "provisional AIME integer parser",
            "warning": "Final publication scores must be replayed through the pinned MathArena parser.",
        },
        "run_configuration": run_manifest["configuration"],
        "responses_complete": len(records),
        "selected_arms": {arm: _score(by_arm[arm]) for arm in ("base", "synthid")},
        "paired": {
            "n_pairs": len(paired),
            "base_accuracy": (
                statistics.fmean(int(pair["base_correct"]) for pair in paired)
                if paired
                else None
            ),
            "synthid_accuracy": (
                statistics.fmean(int(pair["synthid_correct"]) for pair in paired)
                if paired
                else None
            ),
            "mean_difference": statistics.fmean(paired_differences) if paired else None,
            "outcomes": {
                "both_correct": sum(
                    pair["base_correct"] and pair["synthid_correct"] for pair in paired
                ),
                "base_only_correct": sum(
                    pair["base_correct"] and not pair["synthid_correct"]
                    for pair in paired
                ),
                "synthid_only_correct": sum(
                    pair["synthid_correct"] and not pair["base_correct"]
                    for pair in paired
                ),
                "both_incorrect": sum(
                    not pair["base_correct"] and not pair["synthid_correct"]
                    for pair in paired
                ),
            },
        },
        "balanced_frontier": {
            "k": balanced_k,
            "base": _score(balanced["base"]),
            "synthid": _score(balanced["synthid"]),
        },
        "per_problem": per_problem,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--watch",
        type=float,
        default=0,
        metavar="SECONDS",
        help="Continuously write immutable snapshots at this interval.",
    )
    parser.add_argument("--reports-dir", type=Path)
    args = parser.parse_args()
    if args.watch and args.output:
        parser.error("--output is only valid for a one-shot report")
    if args.watch and args.reports_dir is None:
        parser.error("--reports-dir is required with --watch")

    while True:
        report = build_report(args.problems, args.run_dir)
        rendered = (
            json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        )
        if not args.watch:
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("x", encoding="utf-8") as handle:
                    handle.write(rendered)
            print(rendered, end="")
            return

        assert args.reports_dir is not None
        args.reports_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        snapshot = args.reports_dir / f"score-{stamp}.json"
        with snapshot.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
        selected = report["selected_arms"]
        paired = report["paired"]
        print(
            f"responses={report['responses_complete']} "
            f"base={selected['base']['accuracy']} "
            f"synthid={selected['synthid']['accuracy']} "
            f"pairs={paired['n_pairs']} paired_delta={paired['mean_difference']} "
            f"balanced_k={report['balanced_frontier']['k']}",
            flush=True,
        )
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
