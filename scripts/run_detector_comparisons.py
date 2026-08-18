#!/usr/bin/env python3
"""Score named cohorts with one trained detector and run declared comparisons."""

from __future__ import annotations

import argparse
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import BayesianDetectorModel, SynthIDTextWatermarkLogitsProcessor

from detect_synthid import _load_config, _load_jsonl, _tokenize_rows
from train_synthid_detector import _evaluate, _thresholds
from vllm_synthid.core import load_sampling_table, sampling_table_sha256


SCHEMA = "synthid-detector-comparison-spec/v1"
REPORT_SCHEMA = "synthid-detector-comparison-report/v1"
NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")


def _resolve_path(value: str, base: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def _load_source(source: dict[str, Any], base: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if set(source) & {"input"}:
        allowed = {"input"}
        if set(source) != allowed:
            raise ValueError(f"local source has unexpected fields: {sorted(set(source) - allowed)}")
        path = _resolve_path(source["input"], base)
        rows = _load_jsonl(path)
        return rows, {"input": str(path), "rows": len(rows)}
    required = {"dataset", "config", "split"}
    allowed = required | {"revision"}
    if not required <= set(source) or set(source) - allowed:
        raise ValueError(f"malformed dataset source: {source!r}")
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Hub dataset loading requires: pip install 'vllm-synthid[detector]'"
        ) from error
    rows = list(
        load_dataset(
            source["dataset"],
            source["config"],
            split=source["split"],
            revision=source.get("revision"),
        )
    )
    if not rows:
        raise ValueError(f"dataset source is empty: {source!r}")
    return rows, {**source, "rows": len(rows)}


def _load_detector(
    detector_path: Path,
    watermark_config_path: Path,
    sampling_table_path: Path | None,
    device: torch.device,
) -> tuple[BayesianDetectorModel, SynthIDTextWatermarkLogitsProcessor, dict[str, Any]]:
    config = _load_config(watermark_config_path)
    model = BayesianDetectorModel.from_pretrained(detector_path).to(device).eval()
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
    bundle_path = detector_path / "synthid-detector-bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    table_info = bundle.get("sampling_table")
    if not isinstance(table_info, dict):
        raise ValueError("detector bundle has invalid sampling_table metadata")
    table_path = sampling_table_path or detector_path / table_info["filename"]
    processor.sampling_table = load_sampling_table(
        str(table_path),
        size=config["sampling_table_size"],
        device=device,
        expected_sha256=table_info["sha256"],
    )
    return model, processor, config


def _score_rows(
    rows: list[dict[str, Any]],
    *,
    model: BayesianDetectorModel,
    processor: SynthIDTextWatermarkLogitsProcessor,
    config: dict[str, Any],
    tokenizer_name: str | None,
    token_ids_field: str,
    text_field: str,
    prefix_lengths: list[int],
    batch_size: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    token_rows = _tokenize_rows(rows, token_ids_field, text_field, tokenizer_name)
    scored = [
        {
            "row_index": index,
            **{
                key: row[key]
                for key in (
                    "id",
                    "job_id",
                    "prompt_id",
                    "split",
                    "partition",
                    "dataset_config",
                )
                if key in row
            },
            "token_count": len(tokens),
            "scores": {},
        }
        for index, (row, tokens) in enumerate(zip(rows, token_rows, strict=True))
    ]
    score_lengths: list[tuple[str, int | None]] = [("full", None)] + [
        (str(prefix), prefix) for prefix in prefix_lengths
    ]
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = token_rows[start : start + batch_size]
            lengths = torch.tensor([len(tokens) for tokens in batch], device=device)
            width = max(max(len(tokens) for tokens in batch), config["ngram_len"])
            input_ids = torch.zeros((len(batch), width), dtype=torch.long, device=device)
            for index, tokens in enumerate(batch):
                input_ids[index, : len(tokens)] = torch.tensor(tokens, device=device)
            g_values = processor.compute_g_values(input_ids).to(torch.float32)
            repetition = processor.compute_context_repetition_mask(input_ids)
            positions = torch.arange(g_values.shape[1], device=device)[None, :]
            valid = positions < (lengths[:, None] - config["ngram_len"] + 1)
            for score_name, prefix in score_lengths:
                required_tokens = prefix or config["ngram_len"]
                eligible = lengths >= required_tokens
                indices = eligible.nonzero(as_tuple=False).flatten()
                if not len(indices):
                    continue
                mask = repetition & valid
                if prefix is not None:
                    mask = mask & (
                        positions < prefix - config["ngram_len"] + 1
                    )
                selected_mask = mask[indices]
                active_columns = selected_mask.any(dim=0).nonzero(as_tuple=False)
                active_length = int(active_columns[-1].item()) + 1
                batch_scores = model(
                    g_values[indices, :active_length],
                    selected_mask[:, :active_length],
                )[0].cpu().tolist()
                for local_index, score in zip(indices.cpu().tolist(), batch_scores, strict=True):
                    scored[start + local_index]["scores"][score_name] = score
    return scored


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _write_json(path: Path, value: Any) -> None:
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    with temporary.open("xb") as handle:
        handle.write((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())
    os.link(temporary, path)
    temporary.unlink()


def run(spec_path: Path, output_dir: Path, device: torch.device, batch_size: int) -> dict[str, Any]:
    if output_dir.exists():
        raise ValueError(f"output directory already exists: {output_dir}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("schema") != SCHEMA:
        raise ValueError(f"unknown comparison spec schema: {spec.get('schema')!r}")
    base = spec_path.parent
    detector = spec.get("detector")
    if not isinstance(detector, dict):
        raise ValueError("comparison spec is missing detector")
    detector_path = _resolve_path(detector["model"], base)
    watermark_config_path = _resolve_path(detector["watermark_config"], base)
    sampling_table_path = (
        _resolve_path(detector["sampling_table"], base)
        if detector.get("sampling_table")
        else None
    )
    model, processor, config = _load_detector(
        detector_path, watermark_config_path, sampling_table_path, device
    )
    prefix_lengths = sorted(set(spec.get("prefix_lengths", [200, 400, 800, 1600])))
    if any(not isinstance(prefix, int) or prefix < config["ngram_len"] for prefix in prefix_lengths):
        raise ValueError("prefix lengths must be integers >= ngram_len")
    cohorts = spec.get("cohorts")
    if not isinstance(cohorts, dict) or len(cohorts) < 2:
        raise ValueError("comparison spec requires at least two cohorts")
    for name in cohorts:
        if not NAME_RE.fullmatch(name):
            raise ValueError(f"invalid cohort name: {name!r}")
    output_dir.mkdir(parents=True)
    score_dir = output_dir / "scores"
    score_dir.mkdir()
    scored_cohorts: dict[str, dict[str, list[dict[str, Any]]]] = {}
    sources: dict[str, dict[str, Any]] = {}
    for cohort_name, partitions in cohorts.items():
        if not isinstance(partitions, dict) or set(partitions) != {"validation", "test"}:
            raise ValueError(f"cohort {cohort_name!r} requires validation and test sources")
        scored_cohorts[cohort_name] = {}
        sources[cohort_name] = {}
        for partition in ("validation", "test"):
            rows, source = _load_source(partitions[partition], base)
            scores = _score_rows(
                rows,
                model=model,
                processor=processor,
                config=config,
                tokenizer_name=spec.get("tokenizer"),
                token_ids_field=spec.get("token_ids_field", "token_ids"),
                text_field=spec.get("text_field", "response_text"),
                prefix_lengths=prefix_lengths,
                batch_size=batch_size,
                device=device,
            )
            scored_cohorts[cohort_name][partition] = scores
            sources[cohort_name][partition] = source
            _write_jsonl(score_dir / f"{cohort_name}-{partition}.jsonl", scores)
    comparisons = spec.get("comparisons")
    if not isinstance(comparisons, list) or not comparisons:
        raise ValueError("comparison spec requires comparisons")
    comparison_report = {}
    for comparison in comparisons:
        if not isinstance(comparison, dict) or set(comparison) != {"negative", "positive"}:
            raise ValueError(f"malformed comparison: {comparison!r}")
        negative = comparison["negative"]
        positive = comparison["positive"]
        if negative not in cohorts or positive not in cohorts or negative == positive:
            raise ValueError(f"invalid comparison: {comparison!r}")
        name = f"{negative}__vs__{positive}"
        comparison_report[name] = {}
        for score_name in ["full", *map(str, prefix_lengths)]:
            validation_negative = [
                row["scores"][score_name]
                for row in scored_cohorts[negative]["validation"]
                if score_name in row["scores"]
            ]
            if not validation_negative:
                raise ValueError(f"no eligible validation negatives for {name}/{score_name}")
            thresholds = _thresholds(validation_negative)
            negative_scores = [
                row["scores"][score_name]
                for row in scored_cohorts[negative]["test"]
                if score_name in row["scores"]
            ]
            positive_scores = [
                row["scores"][score_name]
                for row in scored_cohorts[positive]["test"]
                if score_name in row["scores"]
            ]
            comparison_report[name][score_name] = _evaluate(
                negative_scores + positive_scores,
                [0] * len(negative_scores) + [1] * len(positive_scores),
                thresholds,
            )
    report = {
        "schema": REPORT_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "spec": spec,
        "detector": {
            "model": str(detector_path),
            "watermark_commitment": json.loads(
                watermark_config_path.read_text(encoding="utf-8")
            ).get("commitment", {}).get("value"),
            "sampling_table_sha256": sampling_table_sha256(processor.sampling_table),
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None,
        },
        "sources": sources,
        "comparisons": comparison_report,
    }
    _write_json(output_dir / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    report = run(args.spec, args.output_dir, device, args.batch_size)
    print(
        json.dumps(
            {
                "output": str(args.output_dir / "report.json"),
                "comparisons": list(report["comparisons"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
