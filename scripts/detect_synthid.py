#!/usr/bin/env python3
"""Score saved token sequences with a trained Bayesian SynthID detector."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoTokenizer,
    BayesianDetectorModel,
    SynthIDTextWatermarkLogitsProcessor,
)

from vllm_synthid.core import load_sampling_table, sampling_table_sha256


def _load_config(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    config = document.get("config", document)
    if not isinstance(config, dict):
        raise ValueError("watermark configuration must be a JSON object")
    required = {
        "ngram_len",
        "keys",
        "sampling_table_size",
        "sampling_table_seed",
        "context_history_size",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"watermark configuration is missing {sorted(missing)}")
    return config


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"row at {path}:{line_number} is not an object")
            rows.append(row)
    if not rows:
        raise ValueError(f"no rows in {path}")
    return rows


def _atomic_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    with temporary.open("xb") as handle:
        handle.write((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _tokenize_rows(
    rows: list[dict[str, Any]],
    token_ids_field: str,
    text_field: str,
    tokenizer_name: str | None,
    tokenizer_revision: str | None = None,
) -> list[list[int]]:
    token_rows = []
    tokenizer = None
    for index, row in enumerate(rows):
        token_ids = row.get(token_ids_field)
        if token_ids is None:
            text = row.get(text_field)
            if not isinstance(text, str):
                raise ValueError(
                    f"row {index} has neither integer {token_ids_field!r} nor text {text_field!r}"
                )
            if tokenizer_name is None:
                raise ValueError("--tokenizer is required when rows do not contain token IDs")
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_name, revision=tokenizer_revision
                )
            token_ids = tokenizer(text, add_special_tokens=False).input_ids
        if not isinstance(token_ids, list) or not token_ids or any(
            not isinstance(token_id, int) or isinstance(token_id, bool)
            for token_id in token_ids
        ):
            raise ValueError(f"row {index} has invalid {token_ids_field!r}")
        token_rows.append(token_ids)
    return token_rows


def _load_operating_point(
    path: Path, prefix_tokens: int | None, target_fpr: str
) -> tuple[int, dict[str, Any]]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("schema") != "synthid-detector-evaluation-summary/v1":
        raise ValueError(f"unexpected evaluation-summary schema in {path}")
    contract = summary.get("table_contract")
    if not isinstance(contract, dict):
        raise ValueError("evaluation summary is missing its table contract")
    resolved_prefix = prefix_tokens or contract.get("prefix_tokens")
    if not isinstance(resolved_prefix, int):
        raise ValueError("no integer prefix length was supplied or declared")
    try:
        threshold = summary["operating_points"][str(resolved_prefix)]["thresholds"]
        threshold = float(threshold[target_fpr])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"evaluation summary has no {resolved_prefix}-token/{target_fpr}-FPR "
            "operating point"
        ) from error
    return resolved_prefix, {
        "evaluation_summary": str(path),
        "detector": summary.get("detector"),
        "training_negative": summary.get("training_negative"),
        "training_positive": summary.get("training_positive"),
        "prefix_tokens": resolved_prefix,
        "validation_target_fpr": float(target_fpr),
        "threshold": threshold,
        "decision_rule": "score > threshold",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--watermark-config", type=Path, required=True)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--input", type=Path)
    source_group.add_argument("--dataset")
    parser.add_argument("--dataset-config")
    parser.add_argument("--dataset-split")
    parser.add_argument("--dataset-revision")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sampling-table", type=Path)
    parser.add_argument("--tokenizer")
    parser.add_argument("--tokenizer-revision")
    parser.add_argument("--token-ids-field", default="token_ids")
    parser.add_argument("--text-field", default="response")
    parser.add_argument(
        "--prefix-tokens",
        type=int,
        help="score exactly this many visible tokens; every row must be long enough",
    )
    parser.add_argument(
        "--evaluation-summary",
        type=Path,
        help=(
            "released evaluation-summary.json; adds a binary decision using its "
            "frozen validation threshold"
        ),
    )
    parser.add_argument(
        "--target-fpr",
        choices=("0.001", "0.01", "0.05"),
        default="0.01",
        help="validation operating point to use with --evaluation-summary",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.prefix_tokens is not None and args.prefix_tokens < 1:
        parser.error("--prefix-tokens must be >= 1")
    if args.dataset is not None and (
        args.dataset_config is None or args.dataset_split is None
    ):
        parser.error("--dataset-config and --dataset-split are required with --dataset")
    if args.input is not None and (
        args.dataset_config is not None
        or args.dataset_split is not None
        or args.dataset_revision is not None
    ):
        parser.error("dataset flags cannot be used with --input")
    if args.tokenizer_revision is not None and args.tokenizer is None:
        parser.error("--tokenizer-revision requires --tokenizer")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    config = _load_config(args.watermark_config)
    operating_point = None
    if args.evaluation_summary is not None:
        args.prefix_tokens, operating_point = _load_operating_point(
            args.evaluation_summary,
            args.prefix_tokens,
            args.target_fpr,
        )
    if (
        args.prefix_tokens is not None
        and args.prefix_tokens < config["ngram_len"]
    ):
        parser.error("--prefix-tokens must be at least the SynthID n-gram length")
    model = BayesianDetectorModel.from_pretrained(args.detector).to(device).eval()
    if model.config.watermarking_depth != len(config["keys"]):
        raise ValueError("detector depth does not match the watermark key depth")
    processor = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=config["ngram_len"],
        keys=config["keys"],
        sampling_table_size=config["sampling_table_size"],
        sampling_table_seed=config["sampling_table_seed"],
        context_history_size=config["context_history_size"],
        device=device,
        skip_first_ngram_calls=config.get("skip_first_ngram_calls", False),
    )

    bundle_path = args.detector / "synthid-detector-bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8")) if bundle_path.exists() else None
    table_path = args.sampling_table
    expected_table_hash = None
    if table_path is None and bundle is not None:
        table_info = bundle.get("sampling_table")
        if not isinstance(table_info, dict):
            raise ValueError("detector bundle has invalid sampling_table metadata")
        table_path = args.detector / table_info["filename"]
        expected_table_hash = table_info["sha256"]
    if table_path is not None:
        processor.sampling_table = load_sampling_table(
            str(table_path),
            size=config["sampling_table_size"],
            device=device,
            expected_sha256=expected_table_hash,
        )
    elif device.type == "cpu":
        raise ValueError(
            "CPU scoring requires a frozen --sampling-table or a detector bundle; "
            "the same table seed produces different CPU and CUDA tables"
        )

    if args.input is not None:
        rows = _load_jsonl(args.input)
        source = {"input": str(args.input), "rows": len(rows)}
    else:
        try:
            from datasets import load_dataset
        except ImportError as error:
            raise RuntimeError(
                "Hub dataset loading requires: pip install 'vllm-synthid[detector]'"
            ) from error
        rows = list(
            load_dataset(
                args.dataset,
                args.dataset_config,
                split=args.dataset_split,
                revision=args.dataset_revision,
            )
        )
        if not rows:
            raise ValueError("selected dataset split is empty")
        source = {
            "dataset": args.dataset,
            "config": args.dataset_config,
            "split": args.dataset_split,
            "revision": args.dataset_revision,
            "rows": len(rows),
        }
    token_rows = _tokenize_rows(
        rows,
        args.token_ids_field,
        args.text_field,
        args.tokenizer,
        args.tokenizer_revision,
    )
    minimum = config["ngram_len"]
    too_short = [index for index, tokens in enumerate(token_rows) if len(tokens) < minimum]
    if too_short and args.prefix_tokens is None:
        raise ValueError(
            f"{len(too_short)} rows are shorter than ngram_len={minimum}; first={too_short[0]}"
        )
    if args.prefix_tokens is not None:
        eligible_indices = [
            index
            for index, tokens in enumerate(token_rows)
            if len(tokens) >= args.prefix_tokens
        ]
        scored_token_rows = [
            token_rows[index][: args.prefix_tokens] for index in eligible_indices
        ]
    else:
        eligible_indices = list(range(len(token_rows)))
        scored_token_rows = token_rows

    scores: list[float] = []
    with torch.no_grad():
        for start in range(0, len(scored_token_rows), args.batch_size):
            batch = scored_token_rows[start : start + args.batch_size]
            lengths = torch.tensor([len(tokens) for tokens in batch], device=device)
            width = max(len(tokens) for tokens in batch)
            input_ids = torch.zeros((len(batch), width), dtype=torch.long, device=device)
            for index, tokens in enumerate(batch):
                input_ids[index, : len(tokens)] = torch.tensor(tokens, device=device)
            g_values = processor.compute_g_values(input_ids).to(torch.float32)
            repetition = processor.compute_context_repetition_mask(input_ids)
            positions = torch.arange(g_values.shape[1], device=device)[None, :]
            valid = positions < (lengths[:, None] - config["ngram_len"] + 1)
            batch_scores = model(g_values, repetition & valid)[0]
            scores.extend(batch_scores.cpu().tolist())

    scores_by_index = dict(zip(eligible_indices, scores, strict=True))
    output_rows = []
    for index, (row, tokens) in enumerate(zip(rows, token_rows, strict=True)):
        identity = {
            key: row[key]
            for key in ("id", "job_id", "prompt_id", "split", "partition", "arm")
            if key in row
        }
        score = scores_by_index.get(index)
        eligible = score is not None
        output_rows.append(
            {
                "row_index": index,
                **identity,
                "token_count": len(tokens),
                "eligible": eligible,
                "scored_token_count": (
                    min(len(tokens), args.prefix_tokens)
                    if eligible and args.prefix_tokens is not None
                    else len(tokens) if eligible else None
                ),
                "score": score,
                **(
                    {
                        "is_watermarked": (
                            score > operating_point["threshold"] if eligible else None
                        ),
                    }
                    if operating_point is not None
                    else {}
                ),
            }
        )
    _atomic_write(
        args.output,
        {
            "schema": "synthid-detector-scores/v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "detector": {
                "path": str(args.detector),
                "watermark_key_depth": len(config["keys"]),
            "sampling_table_sha256": sampling_table_sha256(
                processor.sampling_table
            ),
            "tokenization": {
                "token_ids_field": args.token_ids_field,
                "text_field": args.text_field,
                "tokenizer": args.tokenizer,
                "tokenizer_revision": args.tokenizer_revision,
            },
        },
            "operating_point": operating_point,
            "rows": output_rows,
        },
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "rows": len(output_rows),
                "scored_rows": len(scores),
                "ineligible_rows": len(output_rows) - len(scores),
                "positive_calls": (
                    sum(row["is_watermarked"] is True for row in output_rows)
                    if operating_point is not None
                    else None
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
