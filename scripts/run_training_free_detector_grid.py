#!/usr/bin/env python3
"""Evaluate SynthID mean scorers across the released detector cohort grid.

The weighted score reproduces Google DeepMind's public ``detector_mean.py``
formula.  No classifier is trained.  Each operating point is nevertheless
calibrated on one declared validation-negative corpus and then frozen before
being applied to every held-out test corpus.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from detect_synthid import _load_config, _tokenize_rows
from run_detector_comparisons import _load_source, _write_json, _write_jsonl
from run_detector_grid import _validate_spec
from transformers import SynthIDTextWatermarkLogitsProcessor

from vllm_synthid.core import load_sampling_table, sampling_table_sha256
from vllm_synthid.detector_scores import mean_score, weighted_mean_score

REPORT_SCHEMA = "synthid-training-free-detector-grid-report/v1"
REFERENCE_COMMIT = "addb4a158143c7c6851a1308f78b89fceed59683"
REFERENCE_SOURCE = (
    "https://github.com/google-deepmind/synthid-text/blob/"
    f"{REFERENCE_COMMIT}/src/synthid_text/detector_mean.py"
)
KEY_FROM_POSITIVE = re.compile(r"qwen-(key-[a-z0-9]+)-matched")
SCORERS = ("mean", "weighted_mean")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_seed(base_seed: int, *parts: str) -> int:
    payload = "\0".join((str(base_seed), *parts)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _parse_key_paths(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        key, separator, raw_path = value.partition("=")
        if not separator or not key or not raw_path:
            raise ValueError("public config mappings must use KEY=PATH")
        if key in result:
            raise ValueError(f"duplicate public config mapping for {key}")
        result[key] = Path(raw_path)
    return result


def _infer_key_groups(
    spec: dict[str, Any], spec_base: Path
) -> dict[str, dict[str, Any]]:
    """Infer the two key contracts already declared by the Bayesian grid."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for declaration in spec["detectors"].values():
        path = str((spec_base / declaration["watermark_config"]).resolve())
        grouped.setdefault(path, []).append(declaration)

    result: dict[str, dict[str, Any]] = {}
    for path, declarations in grouped.items():
        training_positives = {item["training_positive"] for item in declarations}
        positive_sets = {
            tuple(sorted(item["positive_cohorts"])) for item in declarations
        }
        if len(training_positives) != 1 or len(positive_sets) != 1:
            raise ValueError(
                f"detectors sharing {path} disagree about their positive cohorts"
            )
        training_positive = next(iter(training_positives))
        match = KEY_FROM_POSITIVE.fullmatch(training_positive)
        if match is None:
            raise ValueError(
                f"cannot infer watermark key from positive cohort {training_positive!r}"
            )
        key_name = match.group(1)
        if key_name in result:
            raise ValueError(f"more than one watermark config maps to {key_name}")
        result[key_name] = {
            "watermark_config": path,
            "training_positive": training_positive,
            "positive_cohorts": list(next(iter(positive_sets))),
            "calibration_negatives": sorted(
                {item["training_negative"] for item in declarations}
            ),
        }
    if len(result) < 2:
        raise ValueError("training-free comparison requires at least two keys")
    return dict(sorted(result.items()))


def _score_rows(
    rows: list[dict[str, Any]],
    token_rows: list[list[int]],
    *,
    processor: SynthIDTextWatermarkLogitsProcessor,
    config: dict[str, Any],
    prefix_tokens: int,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, Any]]:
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
            "unmasked_positions": None,
            "scores": {},
        }
        for index, (row, tokens) in enumerate(zip(rows, token_rows, strict=True))
    ]
    truncated = [tokens[:prefix_tokens] for tokens in token_rows]
    ngram_len = config["ngram_len"]
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = truncated[start : start + batch_size]
            lengths = torch.tensor([len(tokens) for tokens in batch], device=device)
            width = max(max(len(tokens) for tokens in batch), ngram_len)
            input_ids = torch.zeros(
                (len(batch), width), dtype=torch.long, device=device
            )
            for index, tokens in enumerate(batch):
                input_ids[index, : len(tokens)] = torch.tensor(tokens, device=device)
            g_values = processor.compute_g_values(input_ids).to(torch.float32)
            repetition = processor.compute_context_repetition_mask(input_ids)
            positions = torch.arange(g_values.shape[1], device=device)[None, :]
            valid = positions < (lengths[:, None] - ngram_len + 1)
            mask = repetition & valid
            eligible_indices = (
                (lengths >= prefix_tokens).nonzero(as_tuple=False).flatten()
            )
            if not len(eligible_indices):
                continue
            selected_mask = mask[eligible_indices]
            active_columns = selected_mask.any(dim=0).nonzero(as_tuple=False)
            if not len(active_columns):
                raise ValueError("eligible batch contains no unmasked g-values")
            active_length = int(active_columns[-1].item()) + 1
            features = g_values[eligible_indices, :active_length]
            feature_mask = selected_mask[:, :active_length]
            unmasked = feature_mask.sum(dim=1)
            if torch.any(unmasked == 0):
                raise ValueError("eligible row contains no unmasked g-values")
            score_values = {
                "mean": mean_score(features, feature_mask).cpu().tolist(),
                "weighted_mean": weighted_mean_score(features, feature_mask)
                .cpu()
                .tolist(),
            }
            for local_index, count, mean, weighted in zip(
                eligible_indices.cpu().tolist(),
                unmasked.cpu().tolist(),
                score_values["mean"],
                score_values["weighted_mean"],
                strict=True,
            ):
                output = scored[start + local_index]
                output["unmasked_positions"] = count
                output["scores"] = {
                    "mean": mean,
                    "weighted_mean": weighted,
                }
    return scored


def _distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        raise ValueError("cannot summarize an empty score distribution")
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": len(values),
        "mean": float(array.mean()),
        "population_stddev": float(array.std()),
        "min": float(array.min()),
        "median": float(np.quantile(array, 0.5)),
        "p90": float(np.quantile(array, 0.9)),
        "p95": float(np.quantile(array, 0.95)),
        "p99": float(np.quantile(array, 0.99)),
        "p999": float(np.quantile(array, 0.999)),
        "max": float(array.max()),
        "quantile_method": "linear",
    }


def _wilson_interval(successes: int, total: int) -> list[float]:
    if total < 1 or not 0 <= successes <= total:
        raise ValueError("invalid binomial counts")
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return [max(0.0, center - margin), min(1.0, center + margin)]


def _threshold(values: list[float], target_fpr: float) -> float:
    return float(
        np.quantile(
            np.asarray(values, dtype=np.float64),
            1 - target_fpr,
            method="higher",
        )
    )


def _bootstrap_thresholds(
    values: list[float],
    *,
    target_fpr: float,
    resamples: int,
    seed: int,
    chunk_size: int = 200,
) -> np.ndarray:
    if resamples < 1:
        raise ValueError("bootstrap resamples must be positive")
    array = np.asarray(values, dtype=np.float64)
    rank = math.ceil((1 - target_fpr) * (len(array) - 1))
    rng = np.random.default_rng(seed)
    thresholds = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, chunk_size):
        count = min(chunk_size, resamples - start)
        indices = rng.integers(0, len(array), size=(count, len(array)))
        sampled = array[indices]
        thresholds[start : start + count] = np.partition(sampled, rank, axis=1)[:, rank]
    return thresholds


def _bootstrap_rate_interval(
    test_values: list[float],
    thresholds: np.ndarray,
    *,
    seed: int,
) -> list[float]:
    ordered = np.sort(np.asarray(test_values, dtype=np.float64))
    positive_counts = len(ordered) - np.searchsorted(ordered, thresholds, side="right")
    probabilities = positive_counts / len(ordered)
    rng = np.random.default_rng(seed)
    rates = rng.binomial(len(ordered), probabilities) / len(ordered)
    return [
        float(np.quantile(rates, 0.025)),
        float(np.quantile(rates, 0.975)),
    ]


def _positive_call(
    values: list[float], threshold: float
) -> tuple[int, float, list[float]]:
    successes = sum(value > threshold for value in values)
    return successes, successes / len(values), _wilson_interval(successes, len(values))


def _write_table(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "scorer",
        "key",
        "calibration_negative",
        "evaluation_dataset",
        "evaluation_role",
        "test_rows",
        "threshold",
        "positive_calls",
        "true_detection_rate",
        "false_positive_rate",
        "wilson_95_low",
        "wilson_95_high",
        "bootstrap_95_low",
        "bootstrap_95_high",
        "score_mean",
        "score_p99",
        "mean_shift_from_calibration_test",
        "p99_shift_from_calibration_test",
    ]
    with (output_dir / "operating-point-table.csv").open(
        "x", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "| Score | Key | Calibration negative | Test corpus | Role | N | TPR | FPR | Wilson 95% CI | Bootstrap 95% CI |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        rate = (
            row["true_detection_rate"]
            if row["true_detection_rate"] is not None
            else row["false_positive_rate"]
        )
        lines.append(
            "| `{scorer}` | `{key}` | `{calibration}` | `{evaluation}` | {role} | "
            "{count} | {tpr} | {fpr} | {wilson_low:.2%}–{wilson_high:.2%} | "
            "{bootstrap_low:.2%}–{bootstrap_high:.2%} |".format(
                scorer=row["scorer"],
                key=row["key"],
                calibration=row["calibration_negative"],
                evaluation=row["evaluation_dataset"],
                role=row["evaluation_role"],
                count=row["test_rows"],
                tpr="-" if row["true_detection_rate"] is None else f"{rate:.3%}",
                fpr="-" if row["false_positive_rate"] is None else f"{rate:.3%}",
                wilson_low=row["wilson_95_low"],
                wilson_high=row["wilson_95_high"],
                bootstrap_low=row["bootstrap_95_low"],
                bootstrap_high=row["bootstrap_95_high"],
            )
        )
    (output_dir / "operating-point-table.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run(
    spec_path: Path,
    sampling_table_path: Path,
    output_dir: Path,
    *,
    device: torch.device,
    batch_size: int,
    prefix_tokens: int,
    target_fpr: float,
    bootstrap_resamples: int,
    bootstrap_seed: int,
    public_config_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        raise ValueError(f"output directory already exists: {output_dir}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    _validate_spec(spec)
    key_groups = _infer_key_groups(spec, spec_path.parent)
    if prefix_tokens < 1:
        raise ValueError("prefix_tokens must be positive")
    if not 0 < target_fpr < 1:
        raise ValueError("target_fpr must be between zero and one")

    table_hash = _sha256(sampling_table_path)
    processors: dict[str, SynthIDTextWatermarkLogitsProcessor] = {}
    configs: dict[str, dict[str, Any]] = {}
    config_metadata: dict[str, dict[str, Any]] = {}
    public_config_paths = public_config_paths or {}
    if set(public_config_paths) - set(key_groups):
        raise ValueError(
            f"public config mappings contain unknown keys: {set(public_config_paths) - set(key_groups)}"
        )
    for key_name, group in key_groups.items():
        config_path = Path(group["watermark_config"])
        config = _load_config(config_path)
        if prefix_tokens < config["ngram_len"]:
            raise ValueError("prefix_tokens is shorter than the SynthID n-gram")
        processor = SynthIDTextWatermarkLogitsProcessor(
            ngram_len=config["ngram_len"],
            keys=config["keys"],
            sampling_table_size=config["sampling_table_size"],
            sampling_table_seed=config["sampling_table_seed"],
            context_history_size=config["context_history_size"],
            device=device,
            skip_first_ngram_calls=config.get("skip_first_ngram_calls", False),
        )
        processor.sampling_table = load_sampling_table(
            str(sampling_table_path),
            size=config["sampling_table_size"],
            device=device,
            expected_sha256=table_hash,
        )
        if sampling_table_sha256(processor.sampling_table) != table_hash:
            raise ValueError("loaded sampling-table hash differs from source bytes")
        document = json.loads(config_path.read_text(encoding="utf-8"))
        report_config_path = config_path
        report_document = document
        if key_name in public_config_paths:
            report_config_path = public_config_paths[key_name]
            report_document = json.loads(report_config_path.read_text(encoding="utf-8"))
            if _load_config(report_config_path) != config:
                raise ValueError(
                    f"public watermark config differs from scoring config for {key_name}"
                )
            if report_document.get("commitment", {}).get("value") != document.get(
                "commitment", {}
            ).get("value"):
                raise ValueError(f"public watermark commitment differs for {key_name}")
        processors[key_name] = processor
        configs[key_name] = config
        config_metadata[key_name] = {
            "path": str(report_config_path),
            "sha256": _sha256(report_config_path),
            "commitment": document.get("commitment", {}).get("value"),
            "depth": len(config["keys"]),
            "ngram_len": config["ngram_len"],
        }

    temporary = output_dir.parent / f".{output_dir.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir(parents=True)
    score_dir = temporary / "scores"
    score_dir.mkdir()
    needed_validation = {
        cohort
        for group in key_groups.values()
        for cohort in group["calibration_negatives"]
    }
    scoring_tasks = [
        (cohort, "validation")
        for cohort in spec["cohorts"]
        if cohort in needed_validation
    ] + [(cohort, "test") for cohort in spec["cohorts"]]
    scores: dict[str, dict[str, dict[str, dict[str, list[float] | list[int]]]]] = {
        key: {} for key in key_groups
    }
    sources: dict[str, dict[str, Any]] = {}
    try:
        for cohort_name, partition in scoring_tasks:
            rows, source = _load_source(
                spec["cohorts"][cohort_name][partition], spec_path.parent
            )
            if "input" in source:
                source["sha256"] = _sha256(Path(source["input"]))
            sources.setdefault(cohort_name, {})[partition] = source
            token_rows = _tokenize_rows(
                rows,
                spec.get("token_ids_field", "token_ids"),
                spec.get("text_field", "response_text"),
                spec.get("tokenizer"),
            )
            for key_name, processor in processors.items():
                if (
                    partition == "validation"
                    and cohort_name not in key_groups[key_name]["calibration_negatives"]
                ):
                    continue
                scored = _score_rows(
                    rows,
                    token_rows,
                    processor=processor,
                    config=configs[key_name],
                    prefix_tokens=prefix_tokens,
                    batch_size=batch_size,
                    device=device,
                )
                key_score_dir = score_dir / key_name
                key_score_dir.mkdir(exist_ok=True)
                _write_jsonl(key_score_dir / f"{cohort_name}-{partition}.jsonl", scored)
                eligible = [row for row in scored if row["scores"]]
                scores[key_name].setdefault(cohort_name, {})[partition] = {
                    scorer: [row["scores"][scorer] for row in eligible]
                    for scorer in SCORERS
                } | {
                    "unmasked_positions": [
                        int(row["unmasked_positions"]) for row in eligible
                    ]
                }
                print(
                    json.dumps(
                        {
                            "event": "cohort_scored",
                            "key": key_name,
                            "cohort": cohort_name,
                            "partition": partition,
                            "input_rows": len(rows),
                            "eligible_rows": len(eligible),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

        distributions: dict[str, Any] = {}
        for key_name, cohort_scores in scores.items():
            distributions[key_name] = {}
            for cohort_name, partitions in cohort_scores.items():
                distributions[key_name][cohort_name] = {}
                for partition, values in partitions.items():
                    distributions[key_name][cohort_name][partition] = {
                        scorer: _distribution(values[scorer]) for scorer in SCORERS
                    } | {
                        "unmasked_positions": _distribution(
                            values["unmasked_positions"]
                        )
                    }

        calibrations: dict[str, Any] = {}
        table_rows: list[dict[str, Any]] = []
        for key_name, group in key_groups.items():
            for scorer in SCORERS:
                for calibration_negative in group["calibration_negatives"]:
                    calibration_id = f"{scorer}-{calibration_negative}-{key_name}"
                    validation_values = scores[key_name][calibration_negative][
                        "validation"
                    ][scorer]
                    threshold = _threshold(validation_values, target_fpr)
                    threshold_samples = _bootstrap_thresholds(
                        validation_values,
                        target_fpr=target_fpr,
                        resamples=bootstrap_resamples,
                        seed=_stable_seed(
                            bootstrap_seed,
                            key_name,
                            scorer,
                            calibration_negative,
                            "threshold",
                        ),
                    )
                    validation_hits, validation_rate, validation_wilson = (
                        _positive_call(validation_values, threshold)
                    )
                    calibration_test_distribution = distributions[key_name][
                        calibration_negative
                    ]["test"][scorer]
                    evaluations: dict[str, Any] = {}
                    for cohort_name in spec["cohorts"]:
                        test_values = scores[key_name][cohort_name]["test"][scorer]
                        hits, rate, wilson = _positive_call(test_values, threshold)
                        bootstrap_interval = _bootstrap_rate_interval(
                            test_values,
                            threshold_samples,
                            seed=_stable_seed(
                                bootstrap_seed,
                                key_name,
                                scorer,
                                calibration_negative,
                                cohort_name,
                                "test-rate",
                            ),
                        )
                        is_positive = cohort_name in group["positive_cohorts"]
                        distribution = distributions[key_name][cohort_name]["test"][
                            scorer
                        ]
                        shift = None
                        if not is_positive:
                            shift = {
                                "reference": calibration_negative,
                                "mean": distribution["mean"]
                                - calibration_test_distribution["mean"],
                                "p99": distribution["p99"]
                                - calibration_test_distribution["p99"],
                            }
                        evaluations[cohort_name] = {
                            "role": (
                                "watermarked_positive" if is_positive else "negative"
                            ),
                            "test_rows": len(test_values),
                            "positive_calls": hits,
                            "positive_call_rate": rate,
                            "wilson_95_interval": wilson,
                            "calibration_and_test_bootstrap_95_interval": bootstrap_interval,
                            "score_distribution": distribution,
                            "score_shift_from_calibration_negative_test": shift,
                        }
                        table_rows.append(
                            {
                                "scorer": scorer,
                                "key": key_name,
                                "calibration_negative": calibration_negative,
                                "evaluation_dataset": cohort_name,
                                "evaluation_role": evaluations[cohort_name]["role"],
                                "test_rows": len(test_values),
                                "threshold": threshold,
                                "positive_calls": hits,
                                "true_detection_rate": rate if is_positive else None,
                                "false_positive_rate": None if is_positive else rate,
                                "wilson_95_low": wilson[0],
                                "wilson_95_high": wilson[1],
                                "bootstrap_95_low": bootstrap_interval[0],
                                "bootstrap_95_high": bootstrap_interval[1],
                                "score_mean": distribution["mean"],
                                "score_p99": distribution["p99"],
                                "mean_shift_from_calibration_test": (
                                    None if shift is None else shift["mean"]
                                ),
                                "p99_shift_from_calibration_test": (
                                    None if shift is None else shift["p99"]
                                ),
                            }
                        )
                    calibrations[calibration_id] = {
                        "scorer": scorer,
                        "key": key_name,
                        "calibration_negative": calibration_negative,
                        "training_positive": None,
                        "positive_cohorts": group["positive_cohorts"],
                        "threshold": threshold,
                        "validation_target_fpr": target_fpr,
                        "validation_negative_rows": len(validation_values),
                        "validation_positive_calls": validation_hits,
                        "validation_observed_fpr": validation_rate,
                        "validation_wilson_95_interval": validation_wilson,
                        "threshold_bootstrap_95_interval": [
                            float(np.quantile(threshold_samples, 0.025)),
                            float(np.quantile(threshold_samples, 0.975)),
                        ],
                        "evaluations": evaluations,
                    }

        table_rows.sort(
            key=lambda row: (
                row["scorer"],
                row["calibration_negative"],
                row["key"],
                row["evaluation_dataset"],
            )
        )
        calibration_contract = copy.deepcopy(spec)
        calibration_contract.pop("detectors")
        calibration_contract["key_calibrations"] = {
            key_name: {
                "watermark_config": config_metadata[key_name]["path"],
                "training_positive": group["training_positive"],
                "positive_cohorts": group["positive_cohorts"],
                "calibration_negatives": group["calibration_negatives"],
            }
            for key_name, group in key_groups.items()
        }
        report = {
            "schema": REPORT_SCHEMA,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_grid_spec": spec_path.name,
            "source_grid_spec_sha256": _sha256(spec_path),
            "cohort_and_calibration_contract": calibration_contract,
            "official_reference": {
                "source": REFERENCE_SOURCE,
                "commit": REFERENCE_COMMIT,
                "mean_formula": "mean of all unmasked g-values",
                "weighted_mean_default": (
                    "linearly decreasing layer weights from 10 to 1, normalized "
                    "to sum to the watermark depth"
                ),
            },
            "contract": {
                "prefix_tokens": prefix_tokens,
                "validation_target_fpr": target_fpr,
                "threshold_quantile_method": "higher",
                "positive_rule": "score > threshold",
                "context_mask": "Transformers one-sequence repeated-context mask",
                "threshold_source": (
                    "declared validation-negative partition only; frozen across tests"
                ),
                "fixed_threshold_interval": "Wilson 95% binomial interval",
                "bootstrap_interval": (
                    "95% percentile interval resampling both calibration and test "
                    "empirical distributions"
                ),
                "bootstrap_resamples": bootstrap_resamples,
                "bootstrap_seed": bootstrap_seed,
            },
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else None
            ),
            "sampling_table": {
                "path": str(sampling_table_path),
                "sha256": table_hash,
            },
            "keys": config_metadata,
            "sources": sources,
            "score_distributions": distributions,
            "calibrations": calibrations,
            "table_rows": table_rows,
        }
        _write_table(temporary, table_rows)
        _write_json(temporary / "report.json", report)
        os.rename(temporary, output_dir)
        return report
    except BaseException:
        print(
            json.dumps(
                {"event": "failed", "intermediate_output": str(temporary)},
                sort_keys=True,
            ),
            flush=True,
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--sampling-table", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--prefix-tokens", type=int, default=200)
    parser.add_argument("--target-fpr", type=float, default=0.01)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260819)
    parser.add_argument(
        "--public-watermark-config",
        action="append",
        default=[],
        metavar="KEY=PATH",
        help=(
            "public equivalent of a scoring config to record in the report; "
            "repeat once per key"
        ),
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.bootstrap_resamples < 100:
        parser.error("--bootstrap-resamples must be at least 100")
    try:
        public_config_paths = _parse_key_paths(args.public_watermark_config)
    except ValueError as error:
        parser.error(str(error))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    report = run(
        args.spec,
        args.sampling_table,
        args.output_dir,
        device=device,
        batch_size=args.batch_size,
        prefix_tokens=args.prefix_tokens,
        target_fpr=args.target_fpr,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        public_config_paths=public_config_paths,
    )
    print(
        json.dumps(
            {
                "output": str(args.output_dir),
                "calibrations": len(report["calibrations"]),
                "table_rows": len(report["table_rows"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
