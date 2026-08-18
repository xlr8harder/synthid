#!/usr/bin/env python3
"""Build an immutable scoring/structural snapshot of a rephrasing run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import uuid
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from run_blind_rephrase_cohort import file_sha256, load_jobs


WORD_RE = re.compile(r"\w+(?:['’]\w+)?", re.UNICODE)
QUOTE_RE = re.compile(r"“([^”]+)”|\"([^\"]+)\"")


def words(text: str) -> list[str]:
    return [match.group(0).casefold() for match in WORD_RE.finditer(text)]


def paragraphs(text: str) -> list[str]:
    return [part for part in re.split(r"\n\s*\n", text.strip()) if part.strip()]


def quotes(text: str) -> list[str]:
    return [(a or b).strip() for a, b in QUOTE_RE.findall(text) if (a or b).strip()]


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


def structural_metrics(source: str, rewrite: str) -> dict[str, Any]:
    source_words = words(source)
    rewrite_words = words(rewrite)
    matching = SequenceMatcher(
        None, source_words, rewrite_words, autojunk=False
    ).get_matching_blocks()
    source_quotes = quotes(source)
    retained_quotes = sum(quote in rewrite for quote in source_quotes)
    return {
        "source_word_count": len(source_words),
        "rewrite_word_count": len(rewrite_words),
        "word_count_ratio": (
            len(rewrite_words) / len(source_words) if source_words else None
        ),
        "source_paragraph_count": len(paragraphs(source)),
        "rewrite_paragraph_count": len(paragraphs(rewrite)),
        "paragraph_count_matches": len(paragraphs(source)) == len(paragraphs(rewrite)),
        "character_similarity": SequenceMatcher(
            None, source, rewrite, autojunk=False
        ).ratio(),
        "longest_exact_word_run": max((block.size for block in matching), default=0),
        "source_quoted_spans": len(source_quotes),
        "exact_source_quotes_retained": retained_quotes,
        "exact_source_quote_retention": (
            retained_quotes / len(source_quotes) if source_quotes else None
        ),
    }


def structural_row(payload: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """Compute one independent structural row in a worker process."""
    job, outcome = payload
    source = job["source"]
    return {
        "schema": "synthid-blind-rephrase-structural/v1",
        "job_id": job["job_id"],
        "prompt_id": job["prompt_id"],
        "cohort_index": job["cohort_index"],
        "arm": job["arm"],
        "selected_content_attempt": outcome["selected_content_attempt"],
        "source_token_count": source["token_count"],
        "rewrite_token_count": outcome["token_count"],
        "token_length_ratio": outcome["length_acceptance"][
            "token_length_ratio"
        ],
        **structural_metrics(source["response_text"], outcome["response_text"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    jobs, cohort_manifest = load_jobs(args.cohort_dir)
    jobs_by_id = {job["job_id"]: job for job in jobs}

    outcomes: dict[str, dict[str, Any]] = {}
    outcome_paths: dict[str, Path] = {}
    for path in sorted((args.run_dir / "outcomes").glob("*.json")):
        outcome = json.loads(path.read_text(encoding="utf-8"))
        job_id = outcome.get("job_id")
        job = jobs_by_id.get(job_id)
        if (
            outcome.get("schema") != "synthid-blind-rephrase-outcome/v1"
            or job is None
            or outcome.get("source_projection_sha256")
            != job["source_projection_sha256"]
            or job_id in outcomes
        ):
            raise ValueError(f"invalid or duplicate outcome: {path}")
        outcomes[job_id] = outcome
        outcome_paths[job_id] = path

    source_rows = []
    rewrite_rows = []
    structural_inputs = []
    for job in jobs:
        outcome = outcomes.get(job["job_id"])
        if outcome is None or not outcome["accepted"]:
            continue
        source = job["source"]
        token_ids = outcome.get("token_ids")
        text = outcome.get("response_text")
        if (
            not isinstance(token_ids, list)
            or len(token_ids) != outcome.get("token_count")
            or not isinstance(text, str)
        ):
            raise ValueError(f"accepted outcome lacks text or token IDs: {job['job_id']}")
        identity = {
            "job_id": job["job_id"],
            "prompt_id": job["prompt_id"],
            "cohort_index": job["cohort_index"],
            "arm": job["arm"],
        }
        source_rows.append(
            {
                "schema": "synthid-blind-rephrase-score-input/v1",
                **identity,
                "kind": "source",
                "response_text": source["response_text"],
                "token_ids": source["token_ids"],
            }
        )
        rewrite_rows.append(
            {
                "schema": "synthid-blind-rephrase-score-input/v1",
                **identity,
                "kind": "rewrite",
                "response_text": text,
                "token_ids": token_ids,
            }
        )
        structural_inputs.append((job, outcome))

    def jsonl(rows: list[dict[str, Any]]) -> bytes:
        return b"".join(
            json.dumps(
                row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode()
            + b"\n"
            for row in rows
        )

    source_data = jsonl(source_rows)
    rewrite_data = jsonl(rewrite_rows)
    # Emit the immutable detector inputs before the more expensive, independent
    # text-comparison pass so scoring can proceed concurrently.
    write_exclusive(args.output_dir / "source.jsonl", source_data)
    write_exclusive(args.output_dir / "rewrite.jsonl", rewrite_data)

    max_workers = min(16, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        structural_rows = list(
            executor.map(structural_row, structural_inputs, chunksize=8)
        )
    structural_data = jsonl(structural_rows)
    write_exclusive(args.output_dir / "structural.jsonl", structural_data)

    accepted = [outcome for outcome in outcomes.values() if outcome["accepted"]]
    structural_summary: dict[str, Any] = {}
    if structural_rows:
        structural_summary = {
            "token_length_ratio_mean": statistics.fmean(
                row["token_length_ratio"] for row in structural_rows
            ),
            "word_count_ratio_mean": statistics.fmean(
                row["word_count_ratio"]
                for row in structural_rows
                if row["word_count_ratio"] is not None
            ),
            "paragraph_count_match_rate": statistics.fmean(
                row["paragraph_count_matches"] for row in structural_rows
            ),
            "character_similarity_mean": statistics.fmean(
                row["character_similarity"] for row in structural_rows
            ),
            "longest_exact_word_run_mean": statistics.fmean(
                row["longest_exact_word_run"] for row in structural_rows
            ),
        }
    report = {
        "schema": "synthid-blind-rephrase-analysis-snapshot/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cohort": {
            "path": str(args.cohort_dir),
            "jobs_sha256": cohort_manifest["jobs_sha256"],
            "jobs": len(jobs),
        },
        "run": {
            "path": str(args.run_dir),
            "run_sha256": file_sha256(args.run_dir / "run.json"),
        },
        "progress": {
            "outcomes": len(outcomes),
            "accepted": len(accepted),
            "rejected": len(outcomes) - len(accepted),
            "remaining": len(jobs) - len(outcomes),
            "by_arm": {
                arm: {
                    "outcomes": sum(row["arm"] == arm for row in outcomes.values()),
                    "accepted": sum(
                        row["arm"] == arm and row["accepted"]
                        for row in outcomes.values()
                    ),
                }
                for arm in ("base", "key_a", "key_b")
            },
            "selected_attempts": dict(
                sorted(
                    Counter(
                        str(row["selected_content_attempt"]) for row in accepted
                    ).items()
                )
            ),
        },
        "structural_summary": structural_summary,
        "artifacts": {
            "source.jsonl": {
                "rows": len(source_rows),
                "sha256": hashlib.sha256(source_data).hexdigest(),
            },
            "rewrite.jsonl": {
                "rows": len(rewrite_rows),
                "sha256": hashlib.sha256(rewrite_data).hexdigest(),
            },
            "structural.jsonl": {
                "rows": len(structural_rows),
                "sha256": hashlib.sha256(structural_data).hexdigest(),
            },
        },
        "limitations": [
            "This snapshot applies only mechanical length acceptance and structural proxies.",
            "Structural proxies are not semantic-fidelity judgments.",
        ],
    }
    write_exclusive(
        args.output_dir / "report.json",
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True).encode() + b"\n",
    )
    print(json.dumps(report["progress"], indent=2))


if __name__ == "__main__":
    main()
