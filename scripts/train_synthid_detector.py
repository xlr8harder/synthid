#!/usr/bin/env python3
"""Train and evaluate the key-aware Bayesian SynthID detector on a saved run."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import statistics
import uuid
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    BayesianDetectorConfig,
    BayesianDetectorModel,
    SynthIDTextWatermarkLogitsProcessor,
)

from vllm_synthid.core import (
    load_sampling_table,
    sampling_table_bytes,
    sampling_table_sha256,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_exclusive(path: Path, value: Any) -> None:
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


def _run_positive_dataset_config(
    run_dir: Path,
    commitment: str | None,
    requested_config: str | None,
) -> str | None:
    run_path = run_dir / "run.json"
    if not run_path.exists():
        return requested_config
    run = json.loads(run_path.read_text(encoding="utf-8"))
    dataset_configs = run.get("configuration", {}).get("dataset_configs", {})
    if not dataset_configs:
        return requested_config
    if requested_config is not None:
        public = dataset_configs.get(requested_config)
        if not isinstance(public, dict) or public.get("commitment") != commitment:
            raise ValueError(
                "--watermarked-dataset-config does not match the private "
                "watermark commitment"
            )
        return requested_config
    matches = [
        name
        for name, public in dataset_configs.items()
        if isinstance(public, dict) and public.get("commitment") == commitment
    ]
    if len(matches) != 1:
        raise ValueError(
            "could not uniquely match the private watermark commitment to a "
            "three-arm dataset config"
        )
    return matches[0]


def _load_run_records(
    run_dir: Path,
    commitment: str | None = None,
    watermarked_dataset_config: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    positive_config = _run_positive_dataset_config(
        run_dir, commitment, watermarked_dataset_config
    )
    records = []
    for path in sorted((run_dir / "responses").glob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        schema = value.get("schema")
        if schema not in {
            "synthid-wildchat-response/v1",
            "synthid-wildchat-response/v2",
        }:
            raise ValueError(f"unexpected response schema: {path}")
        job = value.get("job")
        choices = value.get("response", {}).get("choices")
        if (
            not isinstance(job, dict)
            or not isinstance(choices, list)
            or len(choices) != 1
        ):
            raise ValueError(f"malformed response: {path}")
        token_ids = choices[0].get("token_ids")
        if not isinstance(token_ids, list) or any(
            not isinstance(token_id, int) for token_id in token_ids
        ):
            raise ValueError(f"missing token IDs: {path}")
        if schema == "synthid-wildchat-response/v2":
            dataset_config = job.get("dataset_config")
            if positive_config is None:
                raise ValueError(
                    "three-arm responses require a selected watermarked dataset config"
                )
            if dataset_config == "qwen_unwatermarked":
                arm = "base_filter"
            elif dataset_config == positive_config:
                arm = "sparse_support"
            elif dataset_config in {
                "qwen_synthid_key_a",
                "qwen_synthid_key_b",
            }:
                continue
            else:
                raise ValueError(
                    f"unknown dataset config in {path}: {dataset_config!r}"
                )
            condition = {"matched": "paired", "unmatched": "unpaired"}.get(
                job.get("condition")
            )
            if condition is None:
                raise ValueError(f"unknown condition in {path}")
        else:
            arm = job.get("arm")
            if arm not in {"base_filter", "sparse_support"}:
                raise ValueError(f"unknown arm in {path}")
            condition = job["condition"]
        records.append(
            {
                "source": str(path.relative_to(run_dir)),
                "job_id": job["job_id"],
                "prompt_id": job["prompt_id"],
                "condition": condition,
                "split": job["split"],
                "arm": arm,
                "label": int(arm == "sparse_support"),
                "token_ids": token_ids,
                "token_count": len(token_ids),
            }
        )
    if not records:
        raise ValueError(f"no responses under {run_dir}")
    return records, positive_config


def _load_run_shards(
    run_dirs: Sequence[Path],
    commitment: str | None = None,
    watermarked_dataset_config: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    records: list[dict[str, Any]] = []
    positive_configs: set[str | None] = set()
    seen_job_ids: set[str] = set()
    for run_dir in run_dirs:
        shard_records, positive_config = _load_run_records(
            run_dir, commitment, watermarked_dataset_config
        )
        positive_configs.add(positive_config)
        for row in shard_records:
            if row["job_id"] in seen_job_ids:
                raise ValueError(f"duplicate job ID across run shards: {row['job_id']}")
            seen_job_ids.add(row["job_id"])
            row["source"] = f"{run_dir.name}/{row['source']}"
            records.append(row)
    if len(positive_configs) != 1:
        raise ValueError("run shards resolve to different watermarked dataset configs")
    return records, positive_configs.pop()


def _load_dataset_records(
    dataset_name: str,
    revision: str | None,
    base_config: str,
    watermarked_config: str,
) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "dataset training requires the detector extra: "
            "pip install 'vllm-synthid[detector]'"
        ) from error

    records: list[dict[str, Any]] = []
    prompt_groups: dict[tuple[str, str, str], dict[str, int]] = {}
    all_sets: dict[tuple[str, str, str], set[str]] = {}
    for published_split in (
        "matched_train",
        "matched_validation",
        "matched_test",
        "unmatched_train",
        "unmatched_validation",
        "unmatched_test",
    ):
        condition, split = published_split.split("_", 1)
        internal_condition = "paired" if condition == "matched" else "unpaired"
        for arm, dataset_config, label in (
            ("base_filter", base_config, 0),
            ("sparse_support", watermarked_config, 1),
        ):
            rows = load_dataset(
                dataset_name,
                dataset_config,
                split=published_split,
                revision=revision,
            )
            seen: set[str] = set()
            seeds: dict[str, int] = {}
            for index, row in enumerate(rows):
                prompt_id = row.get("prompt_id")
                sampling_seed = row.get("sampling_seed")
                token_ids = row.get("token_ids")
                if not isinstance(prompt_id, str) or not prompt_id:
                    raise ValueError(
                        f"{dataset_config}/{published_split}:{index} has invalid prompt_id"
                    )
                if prompt_id in seen:
                    raise ValueError(
                        f"duplicate prompt_id {prompt_id!r} in "
                        f"{dataset_config}/{published_split}"
                    )
                if not isinstance(sampling_seed, int) or isinstance(
                    sampling_seed, bool
                ):
                    raise ValueError(
                        f"{dataset_config}/{published_split}:{index} has invalid sampling_seed"
                    )
                if (
                    not isinstance(token_ids, list)
                    or not token_ids
                    or any(
                        not isinstance(token_id, int) or isinstance(token_id, bool)
                        for token_id in token_ids
                    )
                ):
                    raise ValueError(
                        f"{dataset_config}/{published_split}:{index} has invalid token_ids"
                    )
                seen.add(prompt_id)
                seeds[prompt_id] = sampling_seed
                records.append(
                    {
                        "source": (
                            f"hf://datasets/{dataset_name}/{dataset_config}/"
                            f"{published_split}/{index}"
                        ),
                        "job_id": row.get("job_id", f"{prompt_id}:{dataset_config}"),
                        "prompt_id": prompt_id,
                        "condition": internal_condition,
                        "split": split,
                        "arm": arm,
                        "label": label,
                        "token_ids": token_ids,
                        "token_count": len(token_ids),
                    }
                )
            all_sets[(condition, split, arm)] = seen
            prompt_groups[(condition, split, arm)] = seeds

    for split in ("train", "validation", "test"):
        base_seeds = prompt_groups[("matched", split, "base_filter")]
        watermarked_seeds = prompt_groups[("matched", split, "sparse_support")]
        if base_seeds != watermarked_seeds:
            raise ValueError(
                f"matched_{split} prompt IDs or sampling seeds differ between configs"
            )

    named_sets = list(all_sets.items())
    for index, (left_name, left) in enumerate(named_sets):
        for right_name, right in named_sets[index + 1 :]:
            if (
                left_name[0] == right_name[0] == "matched"
                and left_name[1] == right_name[1]
            ):
                # The two arms of the same matched split must overlap exactly.
                continue
            overlap = left & right
            if overlap:
                raise ValueError(
                    f"prompt leakage between {left_name} and {right_name}: "
                    f"{next(iter(overlap))!r}"
                )
    return records


def _load_external_negative_records(
    negative_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_path = negative_dir / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"external negative directory has no manifest: {negative_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "synthid-negative-corpus/v1":
        raise ValueError(f"unknown external negative manifest schema: {manifest_path}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for split in ("train", "validation", "test"):
        path = negative_dir / f"{split}.jsonl"
        expected = manifest.get("artifacts", {}).get(path.name)
        if not isinstance(expected, dict):
            raise ValueError(
                f"external negative manifest does not describe {path.name}"
            )
        if _sha256(path) != expected.get("sha256"):
            raise ValueError(f"external negative artifact hash mismatch: {path}")
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                row = json.loads(line)
                if row.get("schema") != "synthid-negative-response/v1":
                    raise ValueError(f"unknown row schema at {path}:{line_number}")
                row_id = row.get("id")
                token_ids = row.get("token_ids")
                if not isinstance(row_id, str) or not row_id:
                    raise ValueError(f"invalid id at {path}:{line_number}")
                if row_id in seen_ids:
                    raise ValueError(f"duplicate external negative id: {row_id!r}")
                if row.get("split") != split:
                    raise ValueError(f"split mismatch at {path}:{line_number}")
                if (
                    not isinstance(token_ids, list)
                    or not token_ids
                    or any(
                        not isinstance(token_id, int) or isinstance(token_id, bool)
                        for token_id in token_ids
                    )
                ):
                    raise ValueError(f"invalid token_ids at {path}:{line_number}")
                seen_ids.add(row_id)
                records.append(
                    {
                        "source": f"{negative_dir.name}/{path.name}:{line_number}",
                        "job_id": row_id,
                        "prompt_id": row.get("prompt_id", row_id),
                        "condition": "external",
                        "split": split,
                        "arm": "external_negative",
                        "label": 0,
                        "token_ids": token_ids,
                        "token_count": len(token_ids),
                    }
                )
        if len(records) != sum(
            manifest.get("counts", {}).get(name, 0)
            for name in ("train", "validation", "test")[
                : ("train", "validation", "test").index(split) + 1
            ]
        ):
            raise ValueError(f"external negative row count mismatch after {path}")
    return records, {
        "negative_dir": str(negative_dir),
        "negative_manifest_sha256": _sha256(manifest_path),
        "negative_source": manifest.get("source"),
        "negative_alignment": manifest.get("alignment"),
    }


def _replace_base_with_external_negatives(
    records: list[dict[str, Any]], negative_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    positives = []
    for row in records:
        if row["condition"] == "paired" and row["label"] == 1:
            copied = dict(row)
            copied["condition"] = "external"
            positives.append(copied)
    if not positives:
        raise ValueError("source contains no matched watermarked positives")
    for split in ("train", "validation", "test"):
        positive_count = sum(row["split"] == split for row in positives)
        negative_count = sum(row["split"] == split for row in negative_records)
        if positive_count != negative_count:
            raise ValueError(
                f"external negative count differs from positive count for {split}: "
                f"{negative_count} != {positive_count}"
            )
    return [*negative_records, *positives]


def _cohort_selectors(training_condition: str) -> dict[str, Any]:
    if training_condition == "external":
        return {
            f"external_{split}": (
                lambda row, selected_split=split: (
                    row["condition"] == "external" and row["split"] == selected_split
                )
            )
            for split in ("train", "validation", "test")
        }
    return {
        "paired_train": lambda row: (
            row["condition"] == "paired" and row["split"] == "train"
        ),
        "paired_validation": lambda row: (
            row["condition"] == "paired" and row["split"] == "validation"
        ),
        "paired_test": lambda row: (
            row["condition"] == "paired" and row["split"] == "test"
        ),
        "unpaired_train": lambda row: (
            row["condition"] == "unpaired" and row["split"] == "train"
        ),
        "unpaired_validation": lambda row: (
            row["condition"] == "unpaired" and row["split"] == "validation"
        ),
        "unpaired_test": lambda row: (
            row["condition"] == "unpaired" and row["split"] == "test"
        ),
        "unpaired_all": lambda row: row["condition"] == "unpaired",
    }


def _features(
    records: list[dict[str, Any]],
    processor: SynthIDTextWatermarkLogitsProcessor,
    max_length: int,
    batch_size: int,
    device: torch.device,
    progress_every: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_g = []
    all_masks = []
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        lengths = torch.tensor(
            [min(row["token_count"], max_length) for row in batch],
            dtype=torch.long,
            device=device,
        )
        input_ids = torch.zeros(
            (len(batch), max_length), dtype=torch.long, device=device
        )
        for index, row in enumerate(batch):
            length = lengths[index].item()
            input_ids[index, :length] = torch.tensor(
                row["token_ids"][:length], dtype=torch.long, device=device
            )
        g_values = processor.compute_g_values(input_ids)
        repetition = processor.compute_context_repetition_mask(input_ids)
        valid = torch.arange(g_values.shape[1], device=device)[None, :] < (
            lengths[:, None] - processor.ngram_len + 1
        )
        all_g.append(g_values.to(torch.uint8).cpu())
        all_masks.append((repetition & valid).to(torch.bool).cpu())
        completed = min(start + batch_size, len(records))
        if progress_every and (
            completed == len(records) or completed // progress_every != start // progress_every
        ):
            print(
                json.dumps(
                    {
                        "event": "feature_progress",
                        "completed": completed,
                        "total": len(records),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    return torch.cat(all_g), torch.cat(all_masks)


def _auc(scores: list[float], labels: list[int]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    ordered = sorted(zip(scores, labels, strict=True), key=lambda item: item[0])
    rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        rank_sum += ((index + 1 + end) / 2) * sum(
            label for _, label in ordered[index:end]
        )
        index = end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _thresholds(negative_scores: list[float]) -> dict[str, float]:
    return {
        str(target): float(
            np.quantile(np.asarray(negative_scores), 1 - target, method="higher")
        )
        for target in (0.001, 0.01, 0.05)
    }


def _evaluate(
    scores: list[float], labels: list[int], thresholds: dict[str, float] | None
) -> dict[str, Any]:
    base = [score for score, label in zip(scores, labels, strict=True) if not label]
    synthid = [score for score, label in zip(scores, labels, strict=True) if label]
    result: dict[str, Any] = {
        "base_n": len(base),
        "synthid_n": len(synthid),
        "auroc": _auc(scores, labels),
        "base_mean": statistics.fmean(base) if base else None,
        "synthid_mean": statistics.fmean(synthid) if synthid else None,
    }
    if thresholds is not None and base and synthid:
        result["paired_validation_thresholds"] = {
            target: {
                "threshold": threshold,
                "observed_fpr": sum(score > threshold for score in base) / len(base),
                "observed_tpr": sum(score > threshold for score in synthid)
                / len(synthid),
            }
            for target, threshold in thresholds.items()
        }
    return result


def _score(
    model: BayesianDetectorModel,
    g_values: torch.Tensor,
    mask: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> list[float]:
    scores = []
    model.eval()
    # Avoid expanding positions that are masked for every response. This makes
    # prefix evaluation proportional to the requested prefix rather than the
    # longest saved response while preserving identical detector inputs.
    active_columns = mask.any(dim=0).nonzero(as_tuple=False)
    active_length = int(active_columns[-1].item()) + 1 if len(active_columns) else 0
    g_values = g_values[:, :active_length]
    mask = mask[:, :active_length]
    with torch.no_grad():
        for start in range(0, len(g_values), batch_size):
            end = start + batch_size
            batch_scores = model(
                g_values[start:end].to(device=device, dtype=torch.float32),
                mask[start:end].to(device),
            )[0]
            scores.extend(batch_scores.cpu().tolist())
    return scores


def _training_prefix(
    g_values: torch.Tensor,
    masks: torch.Tensor,
    training_length: int,
    ngram_len: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    feature_length = max(0, training_length - ngram_len + 1)
    return (
        g_values[:, :feature_length],
        masks[:, :feature_length],
        feature_length,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--run-dir",
        type=Path,
        action="append",
        help="repeat to train directly from deterministic local run shards",
    )
    source_group.add_argument("--dataset")
    parser.add_argument("--dataset-revision")
    parser.add_argument("--base-dataset-config", default="qwen_unwatermarked")
    parser.add_argument("--watermarked-dataset-config")
    parser.add_argument(
        "--external-negative-dir",
        type=Path,
        help=(
            "frozen synthid-negative-corpus/v1 directory; replaces the "
            "same-model base arm while retaining matched watermarked positives"
        ),
    )
    parser.add_argument("--watermark-config", type=Path, required=True)
    parser.add_argument(
        "--sampling-table",
        type=Path,
        help=(
            "frozen little-endian int64 sampling table; use this when feature "
            "extraction runs on a different device type than generation"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--max-length",
        type=int,
        help=(
            "optional feature ceiling; by default score every saved token rather "
            "than silently truncating responses"
        ),
    )
    parser.add_argument(
        "--training-length",
        type=int,
        default=200,
        help="visible-token ceiling used while fitting and selecting the detector",
    )
    parser.add_argument(
        "--prefix-lengths",
        type=int,
        nargs="+",
        default=(50, 100, 200, 400, 800, 1600, 3200),
    )
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--train-batch-size", type=int, default=64)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=5000,
        help="emit machine-readable feature progress every approximately N rows; 0 disables",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=2.1e-2)
    parser.add_argument(
        "--l2-weights", type=float, nargs="+", default=(0.001, 0.002154, 0.004642, 0.01)
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise ValueError(f"output directory already exists: {args.output_dir}")
    if args.max_length is not None and args.max_length < 5:
        parser.error("--max-length must be >= 5")
    if args.training_length < 5:
        parser.error("--training-length must be >= 5")
    if args.progress_every < 0:
        parser.error("--progress-every must be >= 0")
    prefix_lengths = sorted(set(args.prefix_lengths))
    if not prefix_lengths or prefix_lengths[0] < 5:
        parser.error("--prefix-lengths must all be >= 5")
    if args.dataset is not None and args.watermarked_dataset_config is None:
        parser.error("--watermarked-dataset-config is required with --dataset")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    private = json.loads(args.watermark_config.read_text(encoding="utf-8"))
    config = private.get("config")
    if not isinstance(config, dict):
        raise ValueError("watermark config is missing config")
    commitment = private.get("commitment", {}).get("value")
    processor = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=config["ngram_len"],
        keys=config["keys"],
        sampling_table_size=config["sampling_table_size"],
        sampling_table_seed=config["sampling_table_seed"],
        context_history_size=config["context_history_size"],
        device=device,
        skip_first_ngram_calls=config.get("skip_first_ngram_calls", False),
    )
    if args.sampling_table is not None:
        processor.sampling_table = load_sampling_table(
            str(args.sampling_table),
            size=config["sampling_table_size"],
            device=device,
        )
    table_sha256 = sampling_table_sha256(processor.sampling_table)
    if args.run_dir is not None:
        records, positive_config = _load_run_shards(
            args.run_dir, commitment, args.watermarked_dataset_config
        )
        source_description: dict[str, Any] = {
            "run_dirs": [str(path) for path in args.run_dir],
            "base_config": (
                "qwen_unwatermarked" if positive_config is not None else None
            ),
            "watermarked_config": positive_config,
        }
    else:
        assert args.dataset is not None
        assert args.watermarked_dataset_config is not None
        records = _load_dataset_records(
            args.dataset,
            args.dataset_revision,
            args.base_dataset_config,
            args.watermarked_dataset_config,
        )
        source_description = {
            "dataset": args.dataset,
            "revision": args.dataset_revision,
            "base_config": args.base_dataset_config,
            "watermarked_config": args.watermarked_dataset_config,
        }
    training_condition = "paired"
    if args.external_negative_dir is not None:
        negative_records, negative_source = _load_external_negative_records(
            args.external_negative_dir
        )
        records = _replace_base_with_external_negatives(records, negative_records)
        source_description.update(negative_source)
        training_condition = "external"
    observed_max_length = max(row["token_count"] for row in records)
    feature_max_length = args.max_length or observed_max_length
    print(
        json.dumps(
            {"event": "records_loaded", "records": len(records)}, sort_keys=True
        ),
        flush=True,
    )
    g_values, masks = _features(
        records,
        processor,
        feature_max_length,
        args.feature_batch_size,
        device,
        args.progress_every,
    )
    # The detector's likelihood model expands every supplied position by the
    # watermark depth before applying the mask. Positions beyond the fitting
    # prefix are all masked, so slicing both tensors here is mathematically
    # equivalent and avoids a very large, unused validation allocation.
    training_g_values, training_masks, training_feature_length = _training_prefix(
        g_values, masks, args.training_length, config["ngram_len"]
    )
    labels = torch.tensor([row["label"] for row in records], dtype=torch.float32)
    train_indices = [
        index
        for index, row in enumerate(records)
        if row["condition"] == training_condition and row["split"] == "train"
    ]
    validation_indices = [
        index
        for index, row in enumerate(records)
        if row["condition"] == training_condition and row["split"] == "validation"
    ]
    if len(train_indices) < 128 or len(validation_indices) < 64:
        raise ValueError("insufficient paired train/validation responses")
    train_g = training_g_values[train_indices].to(device=device, dtype=torch.float32)
    train_m = training_masks[train_indices].to(device)
    train_y = labels[train_indices].to(device)
    val_g = training_g_values[validation_indices].to(device=device, dtype=torch.float32)
    val_m = training_masks[validation_indices].to(device)
    val_y = labels[validation_indices].to(device)
    candidates = []
    best_loss = float("inf")
    best_state = None
    best_l2 = None
    for l2_weight in args.l2_weights:
        torch.manual_seed(args.seed)
        model = BayesianDetectorModel(
            BayesianDetectorConfig(watermarking_depth=len(config["keys"]))
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        best_candidate_loss = float("inf")
        best_candidate_state = None
        history = []
        for epoch in range(args.epochs):
            model.train()
            generator = torch.Generator(device="cpu").manual_seed(args.seed + epoch)
            permutation = torch.randperm(len(train_g), generator=generator)
            losses = []
            batches = max(1, len(train_g) // args.train_batch_size)
            for start in range(0, len(permutation), args.train_batch_size):
                indices = permutation[start : start + args.train_batch_size].to(device)
                if len(indices) < args.train_batch_size:
                    continue
                optimizer.zero_grad()
                loss = model(
                    train_g[indices],
                    train_m[indices],
                    labels=train_y[indices],
                    loss_batch_weight=l2_weight / batches,
                )[1]
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            model.eval()
            with torch.no_grad():
                val_loss = model(val_g, val_m, labels=val_y, loss_batch_weight=0)[
                    1
                ].item()
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": statistics.fmean(losses),
                    "validation_loss": val_loss,
                }
            )
            if val_loss < best_candidate_loss:
                best_candidate_loss = val_loss
                best_candidate_state = copy.deepcopy(model.state_dict())
        candidates.append(
            {
                "l2_weight": l2_weight,
                "best_validation_loss": best_candidate_loss,
                "history": history,
            }
        )
        print(
            json.dumps(
                {
                    "event": "candidate_complete",
                    "l2_weight": l2_weight,
                    "best_validation_loss": best_candidate_loss,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if best_candidate_loss < best_loss:
            best_loss = best_candidate_loss
            best_state = best_candidate_state
            best_l2 = l2_weight
    assert best_state is not None
    best_model = BayesianDetectorModel(
        BayesianDetectorConfig(watermarking_depth=len(config["keys"]))
    ).to(device)
    best_model.load_state_dict(best_state)

    row_scores = [
        {
            key: row[key]
            for key in (
                "source",
                "job_id",
                "prompt_id",
                "condition",
                "split",
                "arm",
                "token_count",
            )
        }
        | {"scores": {}}
        for row in records
    ]
    summaries: dict[str, Any] = {}
    labels_list = labels.to(torch.int).tolist()
    for prefix in ["full", *map(str, prefix_lengths)]:
        if prefix == "full":
            prefix_mask = masks
        else:
            prefix_length = int(prefix)
            positions = torch.arange(masks.shape[1])[None, :] < max(
                0, prefix_length - config["ngram_len"] + 1
            )
            eligible_rows = torch.tensor(
                [row["token_count"] >= prefix_length for row in records],
                dtype=torch.bool,
            )
            prefix_mask = masks & positions & eligible_rows[:, None]
        eligible = prefix_mask.any(dim=1)
        indices = eligible.nonzero(as_tuple=False).flatten().tolist()
        prefix_scores = _score(
            best_model,
            g_values[indices],
            prefix_mask[indices],
            device,
            args.train_batch_size,
        )
        for index, score in zip(indices, prefix_scores, strict=True):
            row_scores[index]["scores"][prefix] = score
        validation_base = [
            score
            for index, score in zip(indices, prefix_scores, strict=True)
            if records[index]["condition"] == training_condition
            and records[index]["split"] == "validation"
            and records[index]["label"] == 0
        ]
        thresholds = _thresholds(validation_base) if validation_base else None
        cohorts = _cohort_selectors(training_condition)
        summaries[prefix] = {}
        score_by_index = dict(zip(indices, prefix_scores, strict=True))
        for name, selector in cohorts.items():
            cohort_indices = [index for index in indices if selector(records[index])]
            summaries[prefix][name] = _evaluate(
                [score_by_index[index] for index in cohort_indices],
                [labels_list[index] for index in cohort_indices],
                thresholds,
            )
        print(
            json.dumps(
                {
                    "event": "prefix_scored",
                    "prefix": prefix,
                    "eligible": len(indices),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    args.output_dir.mkdir(parents=True)
    model_dir = args.output_dir / "model"
    best_model.save_pretrained(model_dir)
    table_filename = "sampling-table.int64le"
    with (model_dir / table_filename).open("xb") as handle:
        handle.write(sampling_table_bytes(processor.sampling_table))
        handle.flush()
        os.fsync(handle.fileno())
    _write_exclusive(
        model_dir / "synthid-detector-bundle.json",
        {
            "schema": "synthid-detector-bundle/v1",
            "watermark_commitment": commitment,
            "watermark_key_depth": len(config["keys"]),
            "ngram_len": config["ngram_len"],
            "context_history_size": config["context_history_size"],
            "sampling_table_seed": config["sampling_table_seed"],
            "sampling_table_size": config["sampling_table_size"],
            "sampling_table": {
                "filename": table_filename,
                "encoding": "little-endian signed int64",
                "sha256": table_sha256,
            },
            "private_watermark_keys_in_bundle": False,
        },
    )
    _write_exclusive(
        args.output_dir / "report.json",
        {
            "schema": "synthid-bayesian-detector-report/v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": {
                **source_description,
                "responses": len(records),
                "response_counts": dict(
                    sorted(
                        Counter(
                            f"{row['condition']}/{row['split']}/{row['arm']}"
                            for row in records
                        ).items()
                    )
                ),
                "watermark_commitment": commitment,
                "watermark_config_sha256": _sha256(args.watermark_config),
            },
            "training": {
                "training_length": args.training_length,
                "training_feature_length": training_feature_length,
                "epochs": args.epochs,
                "learning_rate": args.learning_rate,
                "train_batch_size": args.train_batch_size,
                "seed": args.seed,
                "best_l2_weight": best_l2,
                "best_validation_loss": best_loss,
                "candidates": candidates,
            },
            "scoring": {
                "feature_max_length": feature_max_length,
                "observed_max_length": observed_max_length,
                "saved_tokens_truncated_for_features": sum(
                    max(0, row["token_count"] - feature_max_length) for row in records
                ),
                "prefix_lengths": prefix_lengths,
                "full_uses_all_saved_tokens": feature_max_length >= observed_max_length,
            },
            "evaluation": summaries,
            "environment": {
                "device": str(device),
                "device_name": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else None,
                "torch": torch.__version__,
                "sampling_table_source": (
                    str(args.sampling_table)
                    if args.sampling_table is not None
                    else f"torch.Generator(device={device.type})"
                ),
                "sampling_table_sha256": table_sha256,
            },
        },
    )
    with (args.output_dir / "scores.jsonl").open("x", encoding="utf-8") as handle:
        for row in row_scores:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "responses": len(records),
                "best_l2_weight": best_l2,
                "best_validation_loss": best_loss,
                "evaluation": summaries,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
