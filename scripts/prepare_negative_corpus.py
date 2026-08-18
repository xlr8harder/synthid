#!/usr/bin/env python3
"""Freeze provenance-aware non-watermarked detector corpora."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

SCHEMA = "synthid-negative-corpus/v1"
ROW_SCHEMA = "synthid-negative-response/v1"
SPLIT_COUNTS = {"train": 7_000, "validation": 3_000, "test": 10_000}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_hash(seed: str, namespace: str, value: str) -> str:
    return hashlib.sha256(f"{seed}\0{namespace}\0{value}".encode()).hexdigest()


def _tokenize_rows(rows: list[dict[str, Any]], tokenizer: Any, batch_size: int) -> None:
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        encoded = tokenizer(
            [row["response_text"] for row in batch],
            add_special_tokens=False,
            padding=False,
            truncation=False,
        )["input_ids"]
        for row, token_ids in zip(batch, encoded, strict=True):
            if not token_ids:
                raise ValueError(f"empty token sequence for {row['id']!r}")
            row["token_ids"] = token_ids
            row["token_count"] = len(token_ids)


def _first_user_and_answer(
    conversation: list[dict[str, Any]],
) -> tuple[str, str] | None:
    for index, message in enumerate(conversation):
        if message.get("role") != "user":
            continue
        prompt = message.get("content")
        for answer in conversation[index + 1 :]:
            if answer.get("role") == "assistant":
                response = answer.get("content")
                if isinstance(prompt, str) and isinstance(response, str) and response:
                    return prompt, response
                return None
        return None
    return None


def _load_matched_prompts(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            if row.get("condition") != "matched":
                continue
            prompt_id = row.get("prompt_id")
            if not isinstance(prompt_id, str) or prompt_id in rows:
                raise ValueError(
                    f"invalid or duplicate prompt_id at {path}:{line_number}"
                )
            if row.get("split") not in SPLIT_COUNTS:
                raise ValueError(f"invalid split at {path}:{line_number}")
            rows[prompt_id] = row
    expected = sum(SPLIT_COUNTS.values())
    if len(rows) != expected:
        raise ValueError(f"expected {expected} matched prompts, found {len(rows)}")
    return rows


def _wildchat_rows(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("WildChat preparation requires pyarrow") from error

    prompts = _load_matched_prompts(args.prompt_manifest)
    parquet_paths = sorted(args.parquet_dir.glob("*.parquet"))
    if not parquet_paths:
        raise ValueError(f"no Parquet files under {args.parquet_dir}")
    found: dict[str, dict[str, Any]] = {}
    duplicate_counts: Counter[str] = Counter()
    for path in parquet_paths:
        parquet = pq.ParquetFile(path)
        id_field = (
            "conversation_hash"
            if "conversation_hash" in parquet.schema_arrow.names
            else "conversation_id"
        )
        for batch in parquet.iter_batches(
            columns=[id_field, "model", "conversation"], batch_size=512
        ):
            columns = batch.to_pydict()
            for conversation_id, model, conversation in zip(
                columns[id_field],
                columns["model"],
                columns["conversation"],
                strict=True,
            ):
                prompt_row = prompts.get(conversation_id)
                if prompt_row is None:
                    continue
                pair = _first_user_and_answer(conversation)
                if pair is None:
                    raise ValueError(
                        f"no first-turn assistant response for {conversation_id}"
                    )
                prompt, response = pair
                if prompt == prompt_row["prompt"]:
                    prompt_match = "exact"
                elif prompt.strip() == prompt_row["prompt"]:
                    prompt_match = "after_source_strip"
                else:
                    raise ValueError(f"prompt mismatch for {conversation_id}")
                candidate = {
                    "schema": ROW_SCHEMA,
                    "id": f"wildchat-original:{conversation_id}",
                    "prompt_id": conversation_id,
                    "split": prompt_row["split"],
                    "prompt": prompt,
                    "response_text": response,
                    "source": {
                        "conversation_id": conversation_id,
                        "model": model,
                        "prompt_match": prompt_match,
                    },
                }
                prior = found.get(conversation_id)
                if prior is None:
                    found[conversation_id] = candidate
                    continue
                same_text = (
                    prior["prompt"] == candidate["prompt"]
                    and prior["response_text"] == candidate["response_text"]
                )
                duplicate_counts["same_text" if same_text else "conflicting_text"] += 1
                # A conversation hash is the stable source identity. Some archive
                # releases contain duplicate rows with changed metadata or text;
                # freeze one reproducibly and report every ambiguity.
                if json.dumps(candidate, sort_keys=True) < json.dumps(
                    prior, sort_keys=True
                ):
                    found[conversation_id] = candidate
    missing = sorted(set(prompts) - set(found))
    if missing:
        raise ValueError(
            f"source is missing {len(missing)} of {len(prompts)} matched conversations; "
            f"first={missing[0]}"
        )
    rows = [found[prompt_id] for prompt_id in sorted(found)]
    model_counts = Counter(str(row["source"]["model"]) for row in rows)
    prompt_match_counts = Counter(row["source"]["prompt_match"] for row in rows)
    return (
        rows,
        {
            "dataset": args.source_dataset,
            "revision": args.source_revision,
            "config": None,
            "split": "train",
            "response_kind": "original ChatGPT assistant response",
            "license": "odc-by",
            "parquet_files": [path.name for path in parquet_paths],
            "model_counts": dict(sorted(model_counts.items())),
            "prompt_match_counts": dict(sorted(prompt_match_counts.items())),
            "duplicate_counts": dict(sorted(duplicate_counts.items())),
            "prompt_manifest": str(args.prompt_manifest),
            "prompt_manifest_sha256": _sha256(args.prompt_manifest),
        },
        "prompt_matched",
    )


def _canonical_eli5_answer(source_row: dict[str, Any]) -> tuple[str, str, int]:
    answers = source_row.get("answers")
    if not isinstance(answers, dict):
        raise ValueError("ELI5 row is missing the LFQA answers mapping")
    answer_ids = answers.get("a_id")
    answer_texts = answers.get("text")
    answer_scores = answers.get("score")
    if not all(
        isinstance(values, list) for values in (answer_ids, answer_texts, answer_scores)
    ):
        raise ValueError("ELI5 answers must contain a_id, text, and score lists")
    if not answer_texts or not (
        len(answer_ids) == len(answer_texts) == len(answer_scores)
    ):
        raise ValueError("ELI5 answer lists are empty or have unequal lengths")
    if any(
        answer_scores[index] < answer_scores[index + 1]
        for index in range(len(answer_scores) - 1)
    ):
        raise ValueError("ELI5 answers are not in LFQA score-descending order")
    answer_id, answer_text, answer_score = (
        answer_ids[0],
        answer_texts[0],
        answer_scores[0],
    )
    if not isinstance(answer_id, str) or not isinstance(answer_text, str):
        raise ValueError("ELI5 canonical answer has an invalid ID or text")
    if not isinstance(answer_score, int):
        raise ValueError("ELI5 canonical answer has an invalid score")
    return answer_id, answer_text, answer_score


def _eli5_rows(
    args: argparse.Namespace, tokenizer: Any
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError("ELI5 preparation requires datasets") from error

    dataset = load_dataset(
        args.source_dataset,
        args.source_config,
        split=args.source_split,
        revision=args.source_revision,
        streaming=True,
    )
    required_columns = {"q_id", "title", "answers", "split"}
    missing_columns = required_columns - set(dataset.column_names)
    if missing_columns:
        raise ValueError(
            f"ELI5 source is missing required columns: {sorted(missing_columns)}"
        )
    dataset = dataset.select_columns(sorted(required_columns))
    candidates: dict[str, dict[str, Any]] = {}
    buffer: list[tuple[int, str, str, str, str, int]] = []

    def process_buffer() -> None:
        if not buffer:
            return
        tokenized = tokenizer(
            [answer for _, _, _, answer, _, _ in buffer],
            add_special_tokens=False,
            padding=False,
            truncation=False,
        )["input_ids"]
        for (
            source_index,
            question_id,
            question,
            answer,
            answer_id,
            score,
        ), token_ids in zip(buffer, tokenized, strict=True):
            if len(token_ids) < args.minimum_tokens:
                continue
            row_id = f"eli5:{question_id}"
            order = _stable_hash(args.selection_seed, "row", row_id)
            candidate = {
                "schema": ROW_SCHEMA,
                "id": row_id,
                "prompt_id": row_id,
                "prompt": question,
                "response_text": answer,
                "token_ids": token_ids,
                "token_count": len(token_ids),
                "source": {
                    "row_index": source_index,
                    "q_id": question_id,
                    "answer_id": answer_id,
                    "answer_score": score,
                    "answer_rank": 0,
                    "lfqa_split": args.eli5_source_split,
                },
                "_order": order,
            }
            prior = candidates.get(question_id)
            if prior is not None:
                raise ValueError(f"duplicate ELI5 q_id in source: {question_id}")
            candidates[question_id] = candidate

    for source_index, source_row in enumerate(dataset):
        if source_row.get("split") != args.eli5_source_split:
            continue
        question_id = source_row.get("q_id")
        question = source_row.get("title")
        if not isinstance(question_id, str) or not question_id:
            raise ValueError(f"invalid ELI5 q_id at source row {source_index}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"invalid ELI5 title for {question_id}")
        answer_id, answer, score = _canonical_eli5_answer(source_row)
        if not answer.strip():
            raise ValueError(f"empty ELI5 canonical answer for {question_id}")
        buffer.append((source_index, question_id, question, answer, answer_id, score))
        if len(buffer) >= args.tokenizer_batch_size:
            process_buffer()
            buffer.clear()
    process_buffer()
    required = sum(SPLIT_COUNTS.values())
    if len(candidates) < required:
        raise ValueError(
            f"only {len(candidates)} unique questions have >= {args.minimum_tokens} tokens; "
            f"need {required}"
        )
    rows = sorted(candidates.values(), key=lambda row: (row["_order"], row["id"]))[
        :required
    ]
    offset = 0
    for split, count in SPLIT_COUNTS.items():
        for row in rows[offset : offset + count]:
            row["split"] = split
            del row["_order"]
        offset += count
    return (
        rows,
        {
            "dataset": args.source_dataset,
            "revision": args.source_revision,
            "config": args.source_config,
            "split": args.source_split,
            "lfqa_split": args.eli5_source_split,
            "question_field": "title",
            "response_field": "answers.text[0]",
            "response_selection": (
                "rank-0 answer from the LFQA builder's score-descending answer list"
            ),
            "response_kind": "human-written Reddit ELI5 answer",
            "license": "unknown",
            "minimum_tokens": args.minimum_tokens,
            "eligible_unique_questions": len(candidates),
            "historical_paper_source": "eli5/LFQA_reddit",
            "historical_paper_source_status": (
                "defunct; exact-schema Parquet mirror with historical split labels used"
            ),
            "paper_replication_scope": (
                "paper cohort IDs and selection seed were not published"
            ),
        },
        "unmatched_source_prompts",
    )


def _write_corpus(
    output_dir: Path,
    rows: list[dict[str, Any]],
    source: dict[str, Any],
    alignment: str,
    tokenizer_name: str,
    tokenizer_revision: str,
    selection_seed: str,
) -> None:
    if output_dir.exists():
        raise ValueError(f"output directory already exists: {output_dir}")
    temporary = output_dir.parent / f".{output_dir.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir(parents=True)
    try:
        artifacts = {}
        for split, expected_count in SPLIT_COUNTS.items():
            path = temporary / f"{split}.jsonl"
            split_rows = sorted(
                (row for row in rows if row["split"] == split),
                key=lambda row: row["id"],
            )
            if len(split_rows) != expected_count:
                raise ValueError(
                    f"expected {expected_count} {split} rows, found {len(split_rows)}"
                )
            with path.open("x", encoding="utf-8") as handle:
                for row in split_rows:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            artifacts[path.name] = {
                "rows": len(split_rows),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        manifest = {
            "schema": SCHEMA,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "alignment": alignment,
            "counts": SPLIT_COUNTS,
            "selection_seed": selection_seed,
            "tokenizer": {
                "model": tokenizer_name,
                "revision": tokenizer_revision,
                "add_special_tokens": False,
            },
            "artifacts": artifacts,
        }
        manifest_path = temporary / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.rename(temporary, output_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_kind", choices=("wildchat-original", "eli5"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument(
        "--tokenizer-revision",
        default="cdbee75f17c01a7cc42f958dc650907174af0554",
    )
    parser.add_argument("--tokenizer-batch-size", type=int, default=512)
    parser.add_argument("--selection-seed", default="synthid-negative-corpus-v1")
    parser.add_argument("--source-dataset")
    parser.add_argument("--source-revision")
    parser.add_argument("--source-config")
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--prompt-manifest", type=Path)
    parser.add_argument("--parquet-dir", type=Path)
    parser.add_argument("--eli5-source-split", default="test_eli5")
    parser.add_argument(
        "--minimum-tokens",
        type=int,
        default=5,
        help=(
            "minimum complete-answer length; fixed-prefix evaluation later "
            "selects rows long enough for each requested prefix"
        ),
    )
    args = parser.parse_args()
    if args.tokenizer_batch_size < 1:
        parser.error("--tokenizer-batch-size must be >= 1")
    if args.minimum_tokens < 5:
        parser.error("--minimum-tokens must be >= 5")

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, revision=args.tokenizer_revision
    )
    if args.source_kind == "wildchat-original":
        args.source_dataset = args.source_dataset or "allenai/WildChat-4.8M"
        args.source_revision = (
            args.source_revision or "c827c6df8fcf008219ffaffa4d1dd77491099367"
        )
        if args.prompt_manifest is None or args.parquet_dir is None:
            parser.error("WildChat requires --prompt-manifest and --parquet-dir")
        rows, source, alignment = _wildchat_rows(args)
        _tokenize_rows(rows, tokenizer, args.tokenizer_batch_size)
    else:
        args.source_dataset = args.source_dataset or "dhmeltzer/ELI5_embedded"
        args.source_revision = (
            args.source_revision or "10e0eefb97093bfe59099a7d2f7380e96ca99d43"
        )
        rows, source, alignment = _eli5_rows(args, tokenizer)
    _write_corpus(
        args.output_dir,
        rows,
        source,
        alignment,
        args.tokenizer,
        args.tokenizer_revision,
        args.selection_seed,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "rows": len(rows),
                "counts": SPLIT_COUNTS,
                "alignment": alignment,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
