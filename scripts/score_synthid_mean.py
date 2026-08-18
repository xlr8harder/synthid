#!/usr/bin/env python3
"""Score saved token IDs with the training-free SynthID mean detector."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import SynthIDTextWatermarkLogitsProcessor


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    encoded = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    with temporary.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_records(
    run_dir: Path, positive_dataset_config: str | None = None
) -> list[dict[str, Any]]:
    records = []
    for path in sorted((run_dir / "responses").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        job = record.get("job")
        choices = record.get("response", {}).get("choices")
        if not isinstance(job, dict) or not isinstance(choices, list) or not choices:
            raise ValueError(f"malformed response record: {path}")
        token_ids = choices[0].get("token_ids")
        if not isinstance(token_ids, list) or any(
            not isinstance(token_id, int) for token_id in token_ids
        ):
            raise ValueError(f"missing integer token_ids: {path}")
        dataset_config = job.get("dataset_config")
        original_arm = job.get("arm") or dataset_config
        if dataset_config is not None:
            if dataset_config == "qwen_unwatermarked":
                arm = "base"
            elif dataset_config == positive_dataset_config:
                arm = "synthid"
            elif dataset_config in {"qwen_synthid_key_a", "qwen_synthid_key_b"}:
                arm = "other_watermark"
            else:
                arm = None
        else:
            arm = {
                "base": "base",
                "base_filter": "base",
                "synthid": "synthid",
                "sparse_support": "synthid",
            }.get(original_arm)
        if arm is None:
            raise ValueError(f"unknown arm in {path}: {original_arm!r}")
        records.append(
            {
                "source": str(path.relative_to(run_dir)),
                "job_id": job.get("job_id"),
                "problem_id": job.get("problem_id"),
                "sample_index": job.get("sample_index"),
                "arm": arm,
                "original_arm": original_arm,
                "dataset_config": dataset_config,
                "watermark_key_id": job.get("watermark_key_id"),
                "prompt_id": job.get("prompt_id"),
                "condition": job.get("condition"),
                "split": job.get("split"),
                "queue_index": job.get("queue_index"),
                "queue_unit": job.get("queue_unit"),
                "token_ids": token_ids,
            }
        )
    if not records:
        raise ValueError(f"no response records found under {run_dir}")
    return records


def _auc(scores: list[float], labels: list[int]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    ordered = sorted(zip(scores, labels, strict=True), key=lambda item: item[0])
    positive_rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2
        positive_rank_sum += average_rank * sum(
            label for _, label in ordered[index:end]
        )
        index = end
    return (
        positive_rank_sum - positives * (positives + 1) / 2
    ) / (positives * negatives)


def _arm_summary(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "population_stddev": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def _fixed_fpr(
    negatives: list[float], positives: list[float], target_fpr: float
) -> dict[str, float]:
    # Strict greater-than with a higher empirical quantile keeps the observed
    # FPR at or below the requested value even when scores tie.
    threshold = float(
        np.quantile(np.asarray(negatives), 1 - target_fpr, method="higher")
    )
    return {
        "target_fpr": target_fpr,
        "threshold": threshold,
        "observed_fpr": sum(value > threshold for value in negatives)
        / len(negatives),
        "observed_tpr": sum(value > threshold for value in positives)
        / len(positives),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--watermark-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prefix-lengths", type=int, nargs="+", default=(50, 100, 200, 400, 512)
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument(
        "--positive-dataset-config",
        choices=("qwen_synthid_key_a", "qwen_synthid_key_b"),
        help=(
            "three-arm dataset config matching --watermark-config; inferred "
            "from run.json commitment when omitted"
        ),
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    prefix_lengths = sorted(set(args.prefix_lengths))
    if not prefix_lengths or prefix_lengths[0] < 5:
        parser.error("prefix lengths must be >= 5")

    private_document = json.loads(
        args.watermark_config.read_text(encoding="utf-8")
    )
    config = private_document.get("config")
    if not isinstance(config, dict):
        raise ValueError("watermark config is missing config object")
    commitment = private_document.get("commitment", {}).get("value")
    positive_dataset_config = args.positive_dataset_config
    run_manifest_path = args.run_dir / "run.json"
    if positive_dataset_config is None and run_manifest_path.exists():
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        dataset_configs = run_manifest.get("configuration", {}).get(
            "dataset_configs", {}
        )
        matches = [
            name
            for name, public in dataset_configs.items()
            if isinstance(public, dict) and public.get("commitment") == commitment
        ]
        if len(matches) == 1:
            positive_dataset_config = matches[0]
        elif dataset_configs:
            raise ValueError(
                "could not uniquely match --watermark-config commitment to a "
                "three-arm dataset config"
            )
    if positive_dataset_config is not None and run_manifest_path.exists():
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        public = run_manifest.get("configuration", {}).get("dataset_configs", {}).get(
            positive_dataset_config
        )
        if isinstance(public, dict) and public.get("commitment") != commitment:
            raise ValueError(
                "--positive-dataset-config does not match --watermark-config commitment"
            )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA scoring requested but CUDA is unavailable")
    processor = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=config["ngram_len"],
        keys=config["keys"],
        sampling_table_size=config["sampling_table_size"],
        sampling_table_seed=config["sampling_table_seed"],
        context_history_size=config["context_history_size"],
        device=device,
        skip_first_ngram_calls=config.get("skip_first_ngram_calls", False),
    )
    sampling_table_sha256 = hashlib.sha256(
        processor.sampling_table.cpu().numpy().tobytes()
    ).hexdigest()
    records = _load_records(args.run_dir, positive_dataset_config)
    public_rows = [
        {
            key: record[key]
            for key in (
                "source",
                "job_id",
                "problem_id",
                "sample_index",
                "arm",
                "original_arm",
                "dataset_config",
                "watermark_key_id",
                "prompt_id",
                "condition",
                "split",
                "queue_index",
                "queue_unit",
            )
        }
        | {"token_count": len(record["token_ids"]), "scores": {}}
        for record in records
    ]

    summary: dict[str, Any] = {}
    for prefix_length in prefix_lengths:
        eligible = [
            index
            for index, record in enumerate(records)
            if len(record["token_ids"]) >= prefix_length
        ]
        for start in range(0, len(eligible), args.batch_size):
            indices = eligible[start : start + args.batch_size]
            input_ids = torch.tensor(
                [records[index]["token_ids"][:prefix_length] for index in indices],
                dtype=torch.long,
                device=device,
            )
            mask = processor.compute_context_repetition_mask(input_ids)
            g_values = processor.compute_g_values(input_ids).to(torch.float32)
            numerators = (g_values * mask[..., None]).sum(dim=(1, 2))
            denominators = mask.sum(dim=1) * g_values.shape[-1]
            batch_scores = (numerators / denominators).cpu().tolist()
            for index, score in zip(indices, batch_scores, strict=True):
                public_rows[index]["scores"][str(prefix_length)] = score

        base = [
            row["scores"][str(prefix_length)]
            for row in public_rows
            if row["arm"] == "base" and str(prefix_length) in row["scores"]
        ]
        synthid = [
            row["scores"][str(prefix_length)]
            for row in public_rows
            if row["arm"] == "synthid" and str(prefix_length) in row["scores"]
        ]
        other_watermark = [
            row["scores"][str(prefix_length)]
            for row in public_rows
            if row["arm"] == "other_watermark"
            and str(prefix_length) in row["scores"]
        ]
        if not base or not synthid:
            summary[str(prefix_length)] = {
                "base_n": len(base),
                "synthid_n": len(synthid),
                "warning": "both arms are required for a comparison",
            }
            continue
        scores = base + synthid
        labels = [0] * len(base) + [1] * len(synthid)
        summary[str(prefix_length)] = {
            "base": _arm_summary(base),
            "synthid": _arm_summary(synthid),
            "mean_difference": statistics.fmean(synthid) - statistics.fmean(base),
            "auroc": _auc(scores, labels),
            "same_data_fixed_fpr_diagnostic": [
                _fixed_fpr(base, synthid, target)
                for target in (0.001, 0.01, 0.05)
            ],
        }
        if other_watermark:
            summary[str(prefix_length)]["other_watermark"] = _arm_summary(
                other_watermark
            )
            summary[str(prefix_length)]["positive_vs_other_watermark_auroc"] = _auc(
                other_watermark + synthid,
                [0] * len(other_watermark) + [1] * len(synthid),
            )

    output = {
        "schema": "synthid-mean-detector-scores/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": {
            "name": "training-free mean g-value",
            "expected_unwatermarked_mean": 0.5,
            "uniform_lm_single_layer_watermarked_mean": (
                processor.expected_mean_g_value(args.vocab_size)
            ),
            "context_repetition_mask": True,
            "warning": (
                "fixed-FPR values select and evaluate thresholds on the same "
                "partial corpus; use independent calibration/test splits for claims"
            ),
        },
        "source": {
            "run_dir": str(args.run_dir),
            "responses": len(records),
            "watermark_config_sha256": _sha256(args.watermark_config),
            "watermark_commitment": commitment,
            "positive_dataset_config": positive_dataset_config,
        },
        "environment": {
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else None
            ),
            "torch": torch.__version__,
            "sampling_table_sha256": sampling_table_sha256,
        },
        "summary": summary,
        "rows": public_rows,
    }
    _write_exclusive(args.output, output)
    print(json.dumps({"output": str(args.output), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
