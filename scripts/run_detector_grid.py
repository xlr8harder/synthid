#!/usr/bin/env python3
"""Evaluate detector operating points across a shared cohort grid."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from detect_synthid import _tokenize_rows
from run_detector_comparisons import (
    _load_detector,
    _load_source,
    _write_json,
    _write_jsonl,
)
from train_synthid_detector import _thresholds

SCHEMA = "synthid-detector-grid-spec/v1"
REPORT_SCHEMA = "synthid-detector-grid-report/v1"
NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")


def _score_token_rows_for_detectors(
    rows: list[dict[str, Any]],
    token_rows: list[list[int]],
    *,
    models: dict[str, torch.nn.Module],
    processor: Any,
    config: dict[str, Any],
    prefix_lengths: list[int],
    include_full: bool,
    batch_size: int,
    device: torch.device,
) -> dict[str, list[dict[str, Any]]]:
    """Score one key's g-values with every detector trained for that key."""
    metadata = [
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
        }
        for index, (row, tokens) in enumerate(zip(rows, token_rows, strict=True))
    ]
    scored = {
        name: [{**row, "scores": {}} for row in metadata] for name in models
    }
    feature_token_rows = (
        token_rows
        if include_full
        else [tokens[: prefix_lengths[-1]] for tokens in token_rows]
    )
    score_lengths: list[tuple[str, int | None]] = (
        [("full", None)] if include_full else []
    ) + [(str(prefix), prefix) for prefix in prefix_lengths]
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = feature_token_rows[start : start + batch_size]
            lengths = torch.tensor([len(tokens) for tokens in batch], device=device)
            width = max(max(len(tokens) for tokens in batch), config["ngram_len"])
            input_ids = torch.zeros(
                (len(batch), width), dtype=torch.long, device=device
            )
            for index, tokens in enumerate(batch):
                input_ids[index, : len(tokens)] = torch.tensor(tokens, device=device)
            g_values = processor.compute_g_values(input_ids).to(torch.float32)
            repetition = processor.compute_context_repetition_mask(input_ids)
            positions = torch.arange(g_values.shape[1], device=device)[None, :]
            valid = positions < (lengths[:, None] - config["ngram_len"] + 1)
            base_mask = repetition & valid
            for score_name, prefix in score_lengths:
                required_tokens = prefix or config["ngram_len"]
                indices = (lengths >= required_tokens).nonzero(as_tuple=False).flatten()
                if not len(indices):
                    continue
                mask = base_mask
                if prefix is not None:
                    mask = mask & (positions < prefix - config["ngram_len"] + 1)
                selected_mask = mask[indices]
                active_columns = selected_mask.any(dim=0).nonzero(as_tuple=False)
                active_length = int(active_columns[-1].item()) + 1
                features = g_values[indices, :active_length]
                feature_mask = selected_mask[:, :active_length]
                output_indices = indices.cpu().tolist()
                for detector_name, model in models.items():
                    batch_scores = model(features, feature_mask)[0].cpu().tolist()
                    for local_index, score in zip(
                        output_indices, batch_scores, strict=True
                    ):
                        scored[detector_name][start + local_index]["scores"][
                            score_name
                        ] = score
    return scored


def _rate(scores: list[float], threshold: float) -> float:
    if not scores:
        raise ValueError("cannot compute an operating rate without scores")
    return sum(score > threshold for score in scores) / len(scores)


def _table_row(
    *,
    detector_name: str,
    training_negative: str,
    training_positive: str,
    evaluation_cohort: str,
    positive_cohorts: set[str],
    prefix_tokens: int,
    target_fpr: float,
    threshold: float,
    scores: list[float],
) -> dict[str, Any]:
    positive_rate = _rate(scores, threshold)
    is_positive = evaluation_cohort in positive_cohorts
    return {
        "detector": detector_name,
        "training_negative": training_negative,
        "training_positive": training_positive,
        "evaluation_dataset": evaluation_cohort,
        "evaluation_role": "watermarked_positive" if is_positive else "negative",
        "prefix_tokens": prefix_tokens,
        "validation_target_fpr": target_fpr,
        "threshold": threshold,
        "test_rows": len(scores),
        "true_detection_rate": positive_rate if is_positive else None,
        "false_positive_rate": None if is_positive else positive_rate,
    }


def _format_rate(value: float | None) -> str:
    return "-" if value is None else f"{value:.3%}"


def _write_table(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "detector",
        "training_negative",
        "training_positive",
        "evaluation_dataset",
        "evaluation_role",
        "prefix_tokens",
        "validation_target_fpr",
        "threshold",
        "test_rows",
        "true_detection_rate",
        "false_positive_rate",
    ]
    csv_path = output_dir / "operating-point-table.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "| Detector | Training negative | Training positive | Evaluation dataset | N | True detection rate | False positive rate |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| `{detector}` | `{negative}` | `{positive}` | `{evaluation}` | "
            "{count} | {tdr} | {fpr} |".format(
                detector=row["detector"],
                negative=row["training_negative"],
                positive=row["training_positive"],
                evaluation=row["evaluation_dataset"],
                count=row["test_rows"],
                tdr=_format_rate(row["true_detection_rate"]),
                fpr=_format_rate(row["false_positive_rate"]),
            )
        )
    (output_dir / "operating-point-table.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _validate_spec(spec: dict[str, Any]) -> None:
    if spec.get("schema") != SCHEMA:
        raise ValueError(f"unknown grid schema: {spec.get('schema')!r}")
    cohorts = spec.get("cohorts")
    detectors = spec.get("detectors")
    if not isinstance(cohorts, dict) or len(cohorts) < 2:
        raise ValueError("grid requires at least two cohorts")
    if not isinstance(detectors, dict) or not detectors:
        raise ValueError("grid requires at least one detector")
    for name, partitions in cohorts.items():
        if not NAME_RE.fullmatch(name):
            raise ValueError(f"invalid cohort name: {name!r}")
        if not isinstance(partitions, dict) or set(partitions) != {
            "validation",
            "test",
        }:
            raise ValueError(f"cohort {name!r} requires validation and test")
    for name, detector in detectors.items():
        if not NAME_RE.fullmatch(name) or not isinstance(detector, dict):
            raise ValueError(f"invalid detector declaration: {name!r}")
        required = {
            "model",
            "watermark_config",
            "training_negative",
            "training_positive",
            "positive_cohorts",
        }
        if set(detector) != required:
            raise ValueError(
                f"detector {name!r} fields differ: "
                f"expected={sorted(required)} actual={sorted(detector)}"
            )
        if detector["training_negative"] not in cohorts:
            raise ValueError(f"unknown training negative for {name}")
        if detector["training_positive"] not in cohorts:
            raise ValueError(f"unknown training positive for {name}")
        positive_cohorts = detector["positive_cohorts"]
        if (
            not isinstance(positive_cohorts, list)
            or detector["training_positive"] not in positive_cohorts
            or not positive_cohorts
            or any(cohort not in cohorts for cohort in positive_cohorts)
        ):
            raise ValueError(f"invalid positive cohorts for {name}")


def run(
    spec_path: Path, output_dir: Path, device: torch.device, batch_size: int
) -> dict[str, Any]:
    if output_dir.exists():
        raise ValueError(f"output directory already exists: {output_dir}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    _validate_spec(spec)
    prefix_lengths = sorted(set(spec.get("prefix_lengths", [200])))
    include_full = spec.get("include_full", True)
    if not isinstance(include_full, bool):
        raise ValueError("include_full must be a boolean")
    score_names = (["full"] if include_full else []) + list(
        map(str, prefix_lengths)
    )
    table_prefix = spec.get("table_prefix", 200)
    table_target = str(spec.get("table_target_fpr", 0.01))
    if table_prefix not in prefix_lengths:
        raise ValueError("table_prefix must be present in prefix_lengths")
    if table_target not in {"0.001", "0.01", "0.05"}:
        raise ValueError("table_target_fpr must be one of 0.001, 0.01, or 0.05")
    base = spec_path.parent
    temporary = output_dir.parent / f".{output_dir.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir(parents=True)
    report_detectors: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []
    try:
        loaded_models: dict[str, torch.nn.Module] = {}
        model_paths: dict[str, Path] = {}
        detector_groups: dict[str, str] = {}
        group_processors: dict[str, Any] = {}
        group_configs: dict[str, dict[str, Any]] = {}
        for detector_name, declaration in spec["detectors"].items():
            model_path = base / declaration["model"]
            config_path = base / declaration["watermark_config"]
            model, processor, config = _load_detector(
                model_path, config_path, None, device
            )
            if any(prefix < config["ngram_len"] for prefix in prefix_lengths):
                raise ValueError("prefix length is shorter than the SynthID n-gram")
            group_name = str(config_path.resolve())
            if group_name in group_processors:
                if config != group_configs[group_name]:
                    raise ValueError(
                        f"detectors sharing {config_path} loaded different configs"
                    )
                if not torch.equal(
                    processor.sampling_table,
                    group_processors[group_name].sampling_table,
                ):
                    raise ValueError(
                        f"detectors sharing {config_path} loaded different tables"
                    )
            else:
                group_processors[group_name] = processor
                group_configs[group_name] = config
            loaded_models[detector_name] = model
            model_paths[detector_name] = model_path
            detector_groups[detector_name] = group_name
            detector_score_dir = temporary / "scores" / detector_name
            detector_score_dir.mkdir(parents=True)

        scores: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {
            name: {} for name in spec["detectors"]
        }
        sources: dict[str, dict[str, dict[str, Any]]] = {
            name: {} for name in spec["detectors"]
        }
        validation_cohorts = {
            declaration["training_negative"]
            for declaration in spec["detectors"].values()
        }
        scoring_tasks = [
            (cohort_name, "validation")
            for cohort_name in spec["cohorts"]
            if cohort_name in validation_cohorts
        ] + [(cohort_name, "test") for cohort_name in spec["cohorts"]]
        for cohort_name, partition in scoring_tasks:
            partitions = spec["cohorts"][cohort_name]
            rows, source = _load_source(partitions[partition], base)
            token_rows = _tokenize_rows(
                rows,
                spec.get("token_ids_field", "token_ids"),
                spec.get("text_field", "response_text"),
                spec.get("tokenizer"),
            )
            for group_name, processor in group_processors.items():
                requested_models = {
                    name: model
                    for name, model in loaded_models.items()
                    if detector_groups[name] == group_name
                    and (
                        partition == "test"
                        or spec["detectors"][name]["training_negative"]
                        == cohort_name
                    )
                }
                if not requested_models:
                    continue
                cohort_scores = _score_token_rows_for_detectors(
                    rows,
                    token_rows,
                    models=requested_models,
                    processor=processor,
                    config=group_configs[group_name],
                    prefix_lengths=prefix_lengths,
                    include_full=include_full,
                    batch_size=batch_size,
                    device=device,
                )
                live_results = []
                for detector_name, detector_scores in cohort_scores.items():
                    scores[detector_name].setdefault(cohort_name, {})[partition] = {
                        score_name: [
                            row["scores"][score_name]
                            for row in detector_scores
                            if score_name in row["scores"]
                        ]
                        for score_name in score_names
                    }
                    sources[detector_name].setdefault(cohort_name, {})[
                        partition
                    ] = source
                    detector_score_dir = temporary / "scores" / detector_name
                    _write_jsonl(
                        detector_score_dir / f"{cohort_name}-{partition}.jsonl",
                        detector_scores,
                    )
                    if partition == "test":
                        declaration = spec["detectors"][detector_name]
                        negative = declaration["training_negative"]
                        negative_validation = scores[detector_name][negative][
                            "validation"
                        ][str(table_prefix)]
                        threshold = _thresholds(negative_validation)[table_target]
                        test_scores = scores[detector_name][cohort_name]["test"][
                            str(table_prefix)
                        ]
                        is_positive = cohort_name in declaration["positive_cohorts"]
                        live_results.append(
                            {
                                "detector": detector_name,
                                "metric": (
                                    "true_detection_rate"
                                    if is_positive
                                    else "false_positive_rate"
                                ),
                                "rate": _rate(test_scores, threshold),
                                "eligible_rows": len(test_scores),
                            }
                        )
                print(
                    json.dumps(
                        {
                            "event": "cohort_scored",
                            "cohort": cohort_name,
                            "partition": partition,
                            "detectors": sorted(requested_models),
                            "rows": len(rows),
                            "operating_point_results": live_results,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

        for detector_name, declaration in spec["detectors"].items():
            negative_name = declaration["training_negative"]
            positive_cohorts = set(declaration["positive_cohorts"])
            operating_points = {}
            for score_name in score_names:
                negative_validation = scores[detector_name][negative_name][
                    "validation"
                ][score_name]
                thresholds = _thresholds(negative_validation)
                cohort_results = {}
                for cohort_name in spec["cohorts"]:
                    test_scores = scores[detector_name][cohort_name]["test"][
                        score_name
                    ]
                    cohort_results[cohort_name] = {
                        "role": (
                            "watermarked_positive"
                            if cohort_name in positive_cohorts
                            else "negative"
                        ),
                        "test_rows": len(test_scores),
                        "positive_call_rate": {
                            target: _rate(test_scores, threshold)
                            for target, threshold in thresholds.items()
                        },
                    }
                    if score_name == str(table_prefix):
                        table_rows.append(
                            _table_row(
                                detector_name=detector_name,
                                training_negative=negative_name,
                                training_positive=declaration["training_positive"],
                                evaluation_cohort=cohort_name,
                                positive_cohorts=positive_cohorts,
                                prefix_tokens=table_prefix,
                                target_fpr=float(table_target),
                                threshold=thresholds[table_target],
                                scores=test_scores,
                            )
                        )
                operating_points[score_name] = {
                    "validation_negative_rows": len(negative_validation),
                    "thresholds": thresholds,
                    "validation_observed_fpr": {
                        target: _rate(negative_validation, threshold)
                        for target, threshold in thresholds.items()
                    },
                    "cohorts": cohort_results,
                }
            report_detectors[detector_name] = {
                "training_negative": negative_name,
                "training_positive": declaration["training_positive"],
                "positive_cohorts": sorted(positive_cohorts),
                "model": str(model_paths[detector_name]),
                "sources": sources[detector_name],
                "operating_points": operating_points,
            }

        table_rows.sort(key=lambda row: (row["detector"], row["evaluation_dataset"]))
        report = {
            "schema": REPORT_SCHEMA,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "spec": spec,
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else None
            ),
            "table_contract": {
                "prefix_tokens": table_prefix,
                "validation_target_fpr": float(table_target),
                "positive_rule": (
                    "matching-key cohorts report true_detection_rate and dash for FPR"
                ),
                "negative_rule": (
                    "all other cohorts report false_positive_rate and dash for TDR"
                ),
            },
            "detectors": report_detectors,
            "table_rows": table_rows,
        }
        _write_table(temporary, table_rows)
        _write_json(temporary / "report.json", report)
        os.rename(temporary, output_dir)
        return report
    except BaseException:
        print(
            json.dumps(
                {
                    "event": "failed",
                    "intermediate_output": str(temporary),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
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
                "output": str(args.output_dir),
                "detectors": len(report["detectors"]),
                "table_rows": len(report["table_rows"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
