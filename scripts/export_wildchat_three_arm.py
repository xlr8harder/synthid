#!/usr/bin/env python3
"""Export a completed or explicitly partial three-arm run as Hub-ready JSONL."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from prepare_wildchat_three_arm import DATASET_CONFIGS, SPLITS
from run_aime2026 import _file_sha256, _validate_response
from run_wildchat_three_arm import (
    RESPONSE_SCHEMA,
    RUN_SCHEMA,
    _load_jobs,
    _verify_manifest_meta,
)

DATASET_ROW_SCHEMA = "synthid-wildchat-dataset-row/v2"
EXPORT_SCHEMA = "synthid-wildchat-dataset-export/v2"
RESPONSE_JOB_FIELDS = {
    "job_id",
    "prompt_id",
    "condition",
    "split",
    "dataset_split",
    "dataset_config",
    "watermark_key_id",
    "synthid_mode",
    "sampling_seed",
    "queue_index",
    "queue_unit",
    "queue_unit_kind",
    "openness_score",
    "stratum",
}


def _load_run(run_dir: Path, jobs_path: Path, meta_path: Path) -> dict[str, Any]:
    run_path = run_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("schema") != RUN_SCHEMA:
        raise ValueError(f"unknown run schema: {run_path}")
    configuration = run.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("run.json is missing configuration")
    checks = {
        "jobs_manifest_sha256": _file_sha256(jobs_path),
        "manifest_meta_sha256": _file_sha256(meta_path),
    }
    for field, actual in checks.items():
        if configuration.get(field) != actual:
            raise ValueError(
                f"run configuration {field} differs from supplied provenance: "
                f"{configuration.get(field)} != {actual}"
            )
    return run


def _normalize_run_dirs(run_dir: Path | Sequence[Path]) -> list[Path]:
    run_dirs = [run_dir] if isinstance(run_dir, Path) else list(run_dir)
    if not run_dirs:
        raise ValueError("at least one run directory is required")
    if len(set(run_dirs)) != len(run_dirs):
        raise ValueError("run directories must be unique")
    return run_dirs


def _scientific_configuration(configuration: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in configuration.items()
        if key not in {"base_url", "work_selection"}
    }


def _response_belongs_to_run(
    job: dict[str, Any], configuration: dict[str, Any]
) -> bool:
    selection = configuration.get("work_selection")
    if selection is None:
        return True
    if (
        not isinstance(selection, dict)
        or selection.get("scheme") != "queue_unit_modulo_v1"
    ):
        raise ValueError(f"unknown run work selection: {selection!r}")
    shard_count = selection.get("shard_count")
    shard_index = selection.get("shard_index")
    if (
        not isinstance(shard_count, int)
        or isinstance(shard_count, bool)
        or shard_count < 1
        or not isinstance(shard_index, int)
        or isinstance(shard_index, bool)
        or not 0 <= shard_index < shard_count
    ):
        raise ValueError(f"malformed run work selection: {selection!r}")
    return job["queue_unit"] % shard_count == shard_index


def _response_row(
    *,
    path: Path,
    run_dir: Path,
    job: dict[str, Any],
    configuration: dict[str, Any],
) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") != RESPONSE_SCHEMA:
        raise ValueError(f"unknown response schema: {path}")
    saved_job = record.get("job")
    if not isinstance(saved_job, dict) or set(saved_job) != RESPONSE_JOB_FIELDS:
        raise ValueError(f"malformed saved job projection: {path}")
    expected_job = {key: job[key] for key in RESPONSE_JOB_FIELDS}
    if saved_job != expected_job:
        raise ValueError(f"saved response job differs from manifest: {path}")
    response = record.get("response")
    _validate_response(response)
    choice = response["choices"][0]
    token_ids = choice["token_ids"]
    usage = response["usage"]
    if usage["completion_tokens"] != len(token_ids):
        raise ValueError(f"completion token count differs from token_ids: {path}")
    finish_reason = choice.get("finish_reason")
    if not isinstance(finish_reason, str):
        raise ValueError(f"response is missing finish_reason: {path}")
    public_sampling = configuration["dataset_configs"][job["dataset_config"]]
    generation = configuration["generation_contract"]
    effective_sampling = generation.get("effective_sampling_fields")
    if not isinstance(effective_sampling, dict):
        # Compatibility with the original corpus manifest, whose public
        # per-arm descriptor already carried the effective filter settings.
        effective_sampling = {
            "temperature": public_sampling["temperature"],
            "top_k": public_sampling["top_k"],
            "top_p": public_sampling["top_p"],
            "min_p": 0.0,
        }
    return {
        "schema": DATASET_ROW_SCHEMA,
        "dataset_config": job["dataset_config"],
        "split": job["dataset_split"],
        "condition": job["condition"],
        "prompt_id": job["prompt_id"],
        "prompt": job["prompt"],
        "openness_score": job["openness_score"],
        "prompt_chars": job["prompt_chars"],
        "stratum": job["stratum"],
        "model_id": generation["model"],
        "model_revision": generation["model_revision"],
        "model_dtype": generation["model_dtype"],
        "watermark_key_id": job["watermark_key_id"],
        "watermark_commitment": public_sampling.get("commitment"),
        "sampling_seed": job["sampling_seed"],
        "sampling_parameters": effective_sampling,
        "watermark_parameters": public_sampling,
        "max_tokens": generation["max_tokens"],
        "response_text": choice["message"]["content"],
        "token_ids": token_ids,
        "prompt_token_ids": response["prompt_token_ids"],
        "token_count": len(token_ids),
        "finish_reason": finish_reason,
        "stop_reason": choice.get("stop_reason"),
        "cap_truncated": finish_reason == "length",
        "request_id": response.get("id"),
        "system_fingerprint": response.get("system_fingerprint"),
        "queue_index": job["queue_index"],
        "queue_unit": job["queue_unit"],
        "queue_unit_kind": job["queue_unit_kind"],
        "requested_at": record.get("requested_at"),
        "completed_at": record.get("completed_at"),
        "elapsed_seconds": record.get("elapsed_seconds"),
        "raw_response_path": str(path.relative_to(run_dir)),
        "raw_response_sha256": _file_sha256(path),
    }


def _card(
    *,
    source_repo: str,
    source_revision: str,
    code_repo_url: str,
    complete: bool,
    generation_contract: dict[str, Any],
) -> str:
    effective_sampling = generation_contract.get("effective_sampling_fields")
    if not isinstance(effective_sampling, dict):
        effective_sampling = {}
    lines = ["---", "configs:"]
    for config in DATASET_CONFIGS:
        lines.extend([f"- config_name: {config}", "  data_files:"])
        for condition in ("matched", "unmatched"):
            for split in SPLITS:
                split_name = f"{condition}_{split}"
                lines.extend(
                    [
                        f"  - split: {split_name}",
                        f"    path: {config}/{split_name}.jsonl",
                    ]
                )
    lines.extend(
        [
            "license: odc-by",
            "task_categories:",
            "- text-generation",
            "---",
            "",
            "# Qwen3-4B SynthID three-arm corpus",
            "",
            "This export contains aligned unwatermarked, SynthID key-A, and SynthID key-B",
            "responses from `Qwen/Qwen3-4B-Instruct-2507`. Matched splits share prompts",
            "and request seeds across configurations; unmatched splits use mutually disjoint",
            "prompt pools.",
            "",
            f"Export complete for its source work queue: `{str(complete).lower()}`.",
            "",
            "## Generation profile",
            "",
            f"- Model revision: `{generation_contract['model_revision']}`",
            f"- Native model dtype: `{generation_contract['model_dtype']}`",
            f"- Maximum generated tokens: `{generation_contract['max_tokens']}`",
            f"- Temperature: `{effective_sampling.get('temperature', 'see dataset-export.json')}`",
            f"- Top-k: `{effective_sampling.get('top_k', 'see dataset-export.json')}`",
            f"- Top-p: `{effective_sampling.get('top_p', 'see dataset-export.json')}`",
            f"- Min-p: `{effective_sampling.get('min_p', 'see dataset-export.json')}`",
            "",
            "Every row repeats these effective sampler fields in `sampling_parameters`",
            "and records the arm-specific public SynthID descriptor in",
            "`watermark_parameters`. The latter includes the key commitment for",
            "watermarked arms; it never contains private key material.",
            "",
            "## Source prompts",
            "",
            f"- Repository: <https://huggingface.co/datasets/{source_repo}>",
            f"- Revision: `{source_revision}`",
            "- License: `ODC-BY-1.0` (inherited from WildChat)",
            "",
            "## Reproduction code",
            "",
            f"<{code_repo_url}>",
            "",
            "The two experiment-only watermark keys are published under",
            "`reference/experiment-keys/` in that repository for exact",
            "reproduction. They must not be reused as deployment keys.",
            "",
            "See `dataset-export.json` for exact source hashes, row counts, and generation",
            "configuration. The raw API response records remain in the source run archive and",
            "are linked from every exported row by path and SHA-256.",
            "",
        ]
    )
    return "\n".join(lines)


def export_dataset(
    *,
    run_dir: Path | Sequence[Path],
    jobs_path: Path,
    meta_path: Path,
    output_dir: Path,
    allow_partial: bool,
    code_repo_url: str,
) -> dict[str, Any]:
    jobs = _load_jobs(jobs_path)
    meta = _verify_manifest_meta(jobs_path, meta_path)
    run_dirs = _normalize_run_dirs(run_dir)
    runs = [_load_run(path, jobs_path, meta_path) for path in run_dirs]
    configuration = runs[0]["configuration"]
    expected_scientific = _scientific_configuration(configuration)
    for path, run in zip(run_dirs[1:], runs[1:], strict=True):
        if _scientific_configuration(run["configuration"]) != expected_scientific:
            raise ValueError(f"run scientific configuration differs: {path}")
    expected_names = {f"{job['queue_index']:05d}.json" for job in jobs}
    jobs_by_index = {job["queue_index"]: job for job in jobs}
    response_sources: dict[int, tuple[Path, Path]] = {}
    for source_run_dir, run in zip(run_dirs, runs, strict=True):
        actual_paths = sorted((source_run_dir / "responses").glob("*.json"))
        extras = sorted(
            path.name for path in actual_paths if path.name not in expected_names
        )
        if extras:
            raise ValueError(
                f"run has responses not present in the job manifest: {extras[:10]}"
            )
        for path in actual_paths:
            queue_index = int(path.stem)
            job = jobs_by_index[queue_index]
            if not _response_belongs_to_run(job, run["configuration"]):
                raise ValueError(
                    f"response is outside its run's declared shard: {path}"
                )
            if queue_index in response_sources:
                previous = response_sources[queue_index][1]
                raise ValueError(
                    f"duplicate response for queue index {queue_index}: {previous}, {path}"
                )
            response_sources[queue_index] = (source_run_dir, path)
    missing = [
        job["job_id"] for job in jobs if job["queue_index"] not in response_sources
    ]
    if missing and not allow_partial:
        raise ValueError(
            f"run is incomplete: {len(missing)} of {len(jobs)} responses are missing; "
            "pass --allow-partial only for a labelled interim export"
        )
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    counts: Counter[tuple[str, str]] = Counter()
    artifacts: dict[str, dict[str, Any]] = {}
    with ExitStack() as stack:
        handles: dict[tuple[str, str], TextIO] = {}
        for config in DATASET_CONFIGS:
            config_dir = output_dir / config
            config_dir.mkdir()
            for condition in ("matched", "unmatched"):
                for split in SPLITS:
                    split_name = f"{condition}_{split}"
                    handles[(config, split_name)] = stack.enter_context(
                        (config_dir / f"{split_name}.jsonl").open("x", encoding="utf-8")
                    )
        for job in jobs:
            source = response_sources.get(job["queue_index"])
            if source is None:
                continue
            source_run_dir, path = source
            row = _response_row(
                path=path,
                run_dir=source_run_dir,
                job=job,
                configuration=configuration,
            )
            if len(run_dirs) > 1:
                row["raw_response_path"] = (
                    f"{source_run_dir.name}/{row['raw_response_path']}"
                )
            key = (job["dataset_config"], job["dataset_split"])
            handles[key].write(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            )
            counts[key] += 1

    for path in sorted(output_dir.glob("*/*.jsonl")):
        artifacts[str(path.relative_to(output_dir))] = {
            "bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
        }
    complete = not missing
    public_configuration = {
        key: configuration[key]
        for key in (
            "model",
            "model_revision",
            "jobs_manifest_sha256",
            "jobs_manifest_rows",
            "manifest_meta_sha256",
            "source_dataset",
            "generation_contract",
            "dataset_configs",
            "return_token_ids",
            "private_key_material_stored_in_run",
        )
    }
    card_path = output_dir / "README.md"
    card_path.write_text(
        _card(
            source_repo=meta["source"]["repo"],
            source_revision=meta["source"]["revision"],
            code_repo_url=code_repo_url,
            complete=complete,
            generation_contract=configuration["generation_contract"],
        ),
        encoding="utf-8",
    )
    artifacts[card_path.name] = {
        "bytes": card_path.stat().st_size,
        "sha256": _file_sha256(card_path),
    }
    export = {
        "schema": EXPORT_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "complete": complete,
        "source": {
            "run_archives": [
                {
                    "name": path.name,
                    "run_manifest_sha256": _file_sha256(path / "run.json"),
                    "response_rows": sum(
                        source_run_dir == path
                        for source_run_dir, _ in response_sources.values()
                    ),
                }
                for path in run_dirs
            ],
            "jobs_manifest_sha256": _file_sha256(jobs_path),
            "jobs_manifest_rows": len(jobs),
            "manifest_meta_sha256": _file_sha256(meta_path),
            "prompt_dataset": meta["source"],
        },
        "configuration": public_configuration,
        "counts": {
            "exported_rows": sum(counts.values()),
            "missing_rows": len(missing),
            "by_config_split": {
                f"{config}/{split}": counts[(config, split)]
                for config in DATASET_CONFIGS
                for split in (
                    "matched_train",
                    "matched_validation",
                    "matched_test",
                    "unmatched_train",
                    "unmatched_validation",
                    "unmatched_test",
                )
            },
        },
        "artifacts": artifacts,
    }
    export_path = output_dir / "dataset-export.json"
    with export_path.open("x", encoding="utf-8") as handle:
        json.dump(export, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return export


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=Path,
        action="append",
        required=True,
        help="repeat for deterministic shards produced by multiple backends",
    )
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--manifest-meta", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--code-repo-url", default="CODE_REPOSITORY_URL")
    args = parser.parse_args()
    result = export_dataset(
        run_dir=args.run_dir,
        jobs_path=args.jobs,
        meta_path=args.manifest_meta,
        output_dir=args.output_dir,
        allow_partial=args.allow_partial,
        code_repo_url=args.code_repo_url,
    )
    print(json.dumps(result["counts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
