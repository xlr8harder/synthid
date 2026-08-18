#!/usr/bin/env python3
"""Replay saved AIME responses through a pinned MathArena parser checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from summarize_run import _parse_aime_answer

EXPECTED_MATHARENA_COMMIT = "a11194deff8c67a232974a383795e8a2776b4c6f"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_output(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, stderr=subprocess.STDOUT
    ).strip()


def _load_matharena(repo: Path, expected_commit: str) -> tuple[Any, dict[str, Any]]:
    if not (repo / ".git").is_dir():
        raise ValueError(f"not a Git checkout: {repo}")
    actual_commit = _git_output(repo, "rev-parse", "HEAD")
    if actual_commit != expected_commit:
        raise ValueError(
            f"MathArena commit mismatch: expected {expected_commit}, got {actual_commit}"
        )
    status = _git_output(repo, "status", "--porcelain")
    if status:
        raise ValueError(f"MathArena checkout is dirty:\n{status}")

    parser_path = repo / "src" / "matharena" / "parser.py"
    manual_path = repo / "src" / "matharena" / "parse_manual.py"
    config_path = repo / "configs" / "competitions" / "aime" / "aime_2026.yaml"
    for path in (parser_path, manual_path, config_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    sys.path.insert(0, str(repo / "src"))
    try:
        from matharena import parser as matharena_parser
    finally:
        sys.path.pop(0)

    configuration = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if configuration.get("strict_parsing") is not False:
        raise ValueError(
            "pinned AIME configuration no longer specifies non-strict parsing"
        )
    provenance = {
        "repository": "https://github.com/eth-sri/matharena",
        "commit": actual_commit,
        "checkout_clean": True,
        "parser_path": "src/matharena/parser.py",
        "parser_sha256": _sha256(parser_path),
        "manual_mapper_path": "src/matharena/parse_manual.py",
        "manual_mapper_sha256": _sha256(manual_path),
        "competition_config_path": "configs/competitions/aime/aime_2026.yaml",
        "competition_config_sha256": _sha256(config_path),
        "competition_config": configuration,
    }
    return matharena_parser, provenance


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
        "parser_warnings": sum(record["warning_value"] > 0 for record in records),
        "length_finishes": sum(
            record["finish_reason"] == "length" for record in records
        ),
    }


def _stable_answer(answer: Any) -> str | None:
    return None if answer is None else str(answer)


def build_report(
    *,
    problems_path: Path,
    run_dir: Path,
    matharena_repo: Path,
    expected_commit: str,
) -> dict[str, Any]:
    parser, parser_provenance = _load_matharena(matharena_repo, expected_commit)
    problem_manifest = json.loads(problems_path.read_text(encoding="utf-8"))
    gold = {
        int(problem["problem_id"]): str(problem["gold_answer"])
        for problem in problem_manifest["problems"]
    }
    if sorted(gold) != list(range(1, 31)):
        raise ValueError(f"expected problem IDs 1..30, got {sorted(gold)}")

    config = parser_provenance["competition_config"]
    strict_parsing = bool(config.get("strict_parsing", False))
    typed_delimiters = bool(config.get("typed_delimited_answers", True))
    run_manifest_path = run_dir / "run.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    response_paths = sorted((run_dir / "responses").glob("*.json"))
    if not response_paths:
        raise ValueError(f"no response files found in {run_dir / 'responses'}")

    records: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    response_tree_digest = hashlib.sha256()
    warning_audit: list[dict[str, Any]] = []
    disagreement_audit: list[dict[str, Any]] = []
    warning_counts: Counter[str] = Counter()

    parsed_gold: dict[int, Any] = {}
    for problem_id, gold_answer in gold.items():
        parsed, warning = parser.parse_answer(
            gold_answer,
            list_answer=False,
            typed_delimiters=typed_delimiters,
        )
        if parsed is None or warning.value != 0:
            raise ValueError(
                f"gold answer failed clean MathArena parsing for problem {problem_id}: "
                f"answer={gold_answer!r}, parsed={parsed!r}, warning={warning.name}"
            )
        parsed_gold[problem_id] = parsed

    for path in response_paths:
        raw_bytes = path.read_bytes()
        response_tree_digest.update(path.name.encode("utf-8"))
        response_tree_digest.update(b"\0")
        response_tree_digest.update(hashlib.sha256(raw_bytes).digest())
        raw = json.loads(raw_bytes)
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
        choices = response.get("choices", [])
        if len(choices) != 1:
            raise ValueError(f"expected one choice in {path}, got {len(choices)}")
        choice = choices[0]
        text = choice["message"]["content"]
        if not isinstance(text, str) or not text:
            raise ValueError(f"missing assistant text in {path}")

        parsed, warning = parser.extract_answer(
            text,
            strict_parsing=strict_parsing,
            parse=True,
            list_answer=False,
            typed_delimiters=typed_delimiters,
        )
        correct = bool(parser.check_answers(parsed, parsed_gold[key[0]]))
        provisional_parsed, provisional_method = _parse_aime_answer(text)
        provisional_correct = provisional_parsed == int(gold[key[0]])
        warning_name = warning.name
        warning_counts[warning_name] += 1

        record = {
            "problem_id": key[0],
            "sample_index": key[1],
            "arm": key[2],
            "parsed_answer": _stable_answer(parsed),
            "warning_name": warning_name,
            "warning_value": warning.value,
            "correct": correct,
            "completion_tokens": int(response["usage"]["completion_tokens"]),
            "finish_reason": choice.get("finish_reason"),
            "provisional_parsed_answer": provisional_parsed,
            "provisional_parse_method": provisional_method,
            "provisional_correct": provisional_correct,
        }
        records.append(record)

        identity = {
            "job_id": job["job_id"],
            "problem_id": key[0],
            "sample_index": key[1],
            "arm": key[2],
            "response_file": path.name,
        }
        if warning.value > 0:
            warning_audit.append(
                {
                    **identity,
                    "parsed_answer": record["parsed_answer"],
                    "warning_name": warning_name,
                    "warning_value": warning.value,
                    "correct": correct,
                }
            )
        if (
            record["parsed_answer"]
            != (None if provisional_parsed is None else str(provisional_parsed))
            or correct != provisional_correct
        ):
            disagreement_audit.append(
                {
                    **identity,
                    "matharena_parsed_answer": record["parsed_answer"],
                    "matharena_warning": warning_name,
                    "matharena_correct": correct,
                    "provisional_parsed_answer": provisional_parsed,
                    "provisional_parse_method": provisional_method,
                    "provisional_correct": provisional_correct,
                }
            )

    by_arm = {
        arm: [record for record in records if record["arm"] == arm]
        for arm in ("base", "synthid")
    }
    identities = {
        (record["problem_id"], record["sample_index"], record["arm"]): record
        for record in records
    }
    pairs: list[dict[str, Any]] = []
    for problem_id in range(1, 31):
        sample_indices = sorted(
            {
                record["sample_index"]
                for record in records
                if record["problem_id"] == problem_id
            }
        )
        for sample_index in sample_indices:
            base = identities.get((problem_id, sample_index, "base"))
            synthid = identities.get((problem_id, sample_index, "synthid"))
            if base is not None and synthid is not None:
                pairs.append(
                    {
                        "problem_id": problem_id,
                        "sample_index": sample_index,
                        "base_correct": base["correct"],
                        "synthid_correct": synthid["correct"],
                        "difference": int(synthid["correct"]) - int(base["correct"]),
                    }
                )

    contiguous_counts: list[int] = []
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
    balanced_pairs = [pair for pair in pairs if pair["sample_index"] < balanced_k]

    per_problem = {
        str(problem_id): {
            arm: _score(
                [
                    record
                    for record in by_arm[arm]
                    if record["problem_id"] == problem_id
                    and record["sample_index"] < balanced_k
                ]
            )
            for arm in ("base", "synthid")
        }
        for problem_id in range(1, 31)
    }

    return {
        "schema": "synthid-aime-matharena-score/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "run_dir": str(run_dir),
            "run_manifest_sha256": _sha256(run_manifest_path),
            "problems_path": str(problems_path),
            "problems_sha256": _sha256(problems_path),
            "response_files": len(response_paths),
            "response_tree_sha256": response_tree_digest.hexdigest(),
        },
        "parser": parser_provenance,
        "run_configuration": run_manifest["configuration"],
        "responses_complete": len(records),
        "selected_arms": {arm: _score(by_arm[arm]) for arm in ("base", "synthid")},
        "paired": {
            "n_pairs": len(balanced_pairs),
            "base_accuracy": statistics.fmean(
                int(pair["base_correct"]) for pair in balanced_pairs
            ),
            "synthid_accuracy": statistics.fmean(
                int(pair["synthid_correct"]) for pair in balanced_pairs
            ),
            "mean_difference": statistics.fmean(
                pair["difference"] for pair in balanced_pairs
            ),
            "outcomes": {
                "both_correct": sum(
                    pair["base_correct"] and pair["synthid_correct"]
                    for pair in balanced_pairs
                ),
                "base_only_correct": sum(
                    pair["base_correct"] and not pair["synthid_correct"]
                    for pair in balanced_pairs
                ),
                "synthid_only_correct": sum(
                    pair["synthid_correct"] and not pair["base_correct"]
                    for pair in balanced_pairs
                ),
                "both_incorrect": sum(
                    not pair["base_correct"] and not pair["synthid_correct"]
                    for pair in balanced_pairs
                ),
            },
        },
        "balanced_frontier": {
            "k": balanced_k,
            "base": _score(balanced["base"]),
            "synthid": _score(balanced["synthid"]),
        },
        "per_problem": per_problem,
        "audit": {
            "warning_counts": dict(sorted(warning_counts.items())),
            "warnings": warning_audit,
            "provisional_disagreement_count": len(disagreement_audit),
            "provisional_disagreements": disagreement_audit,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--matharena-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-commit", default=EXPECTED_MATHARENA_COMMIT)
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing report: {args.output}")
    report = build_report(
        problems_path=args.problems.resolve(),
        run_dir=args.run_dir.resolve(),
        matharena_repo=args.matharena_repo.resolve(),
        expected_commit=args.expected_commit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    frontier = report["balanced_frontier"]
    print(
        json.dumps(
            {
                "output": str(args.output),
                "k": frontier["k"],
                "base_accuracy": frontier["base"]["accuracy"],
                "synthid_accuracy": frontier["synthid"]["accuracy"],
                "delta": report["paired"]["mean_difference"],
                "warning_counts": report["audit"]["warning_counts"],
                "provisional_disagreement_count": report["audit"][
                    "provisional_disagreement_count"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
