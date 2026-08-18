#!/usr/bin/env python3
"""Audit staged code, dataset, and detector artifacts before publication."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

PRIVATE_FIELDS = {"keys", "watermark_keys", "private_keys"}
EXPECTED_SAMPLING = {
    "temperature": 0.7,
    "top_k": 100,
    "top_p": 1.0,
    "min_p": 0.0,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _reject_private_fields(value: Any, location: str) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in PRIVATE_FIELDS:
                raise ValueError(f"private field {key!r} at {location}")
            _reject_private_fields(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_private_fields(child, f"{location}[{index}]")


def _verify_manifest_files(root: Path, files: dict[str, Any]) -> int:
    for relative, descriptor in files.items():
        path = root / relative
        if not path.is_file():
            raise ValueError(f"missing staged file: {path}")
        if path.stat().st_size != descriptor["bytes"]:
            raise ValueError(f"size mismatch: {path}")
        if _sha256(path) != descriptor["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
    return len(files)


def audit_dataset(root: Path) -> dict[str, Any]:
    export_path = root / "dataset-export.json"
    export = _load_json(export_path)
    _reject_private_fields(export, "dataset-export.json")
    if (
        export.get("complete") is not True
        or export.get("counts", {}).get("missing_rows") != 0
    ):
        raise ValueError("dataset export is incomplete")
    if "license: odc-by" not in (root / "README.md").read_text(encoding="utf-8"):
        raise ValueError("dataset card must declare the inherited ODC-BY license")
    configuration = export["configuration"]
    effective = configuration["generation_contract"]["effective_sampling_fields"]
    if effective != EXPECTED_SAMPLING:
        raise ValueError(f"unexpected primary sampler: {effective!r}")
    artifact_count = _verify_manifest_files(root, export["artifacts"])

    expected_counts = export["counts"]["by_config_split"]
    observed: Counter[str] = Counter()
    matched: dict[str, dict[str, tuple[int, str]]] = {}
    unmatched_seen: set[str] = set()
    all_matched_ids: set[str] = set()
    request_ids: set[str] = set()
    total = 0
    for path in sorted(root.glob("*/*.jsonl")):
        config = path.parent.name
        split = path.stem
        key = f"{config}/{split}"
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                row = json.loads(line)
                location = f"{path}:{line_number}"
                _reject_private_fields(row, location)
                if row.get("dataset_config") != config or row.get("split") != split:
                    raise ValueError(f"row/file identity mismatch at {location}")
                if row.get("sampling_parameters") != EXPECTED_SAMPLING:
                    raise ValueError(f"sampler mismatch at {location}")
                if row.get("token_count") != len(row.get("token_ids", [])):
                    raise ValueError(f"token count mismatch at {location}")
                request_id = row.get("request_id")
                if request_id in request_ids:
                    raise ValueError(f"duplicate request_id at {location}")
                request_ids.add(request_id)
                prompt_id = row["prompt_id"]
                if split.startswith("matched_"):
                    partition = split.removeprefix("matched_")
                    matched.setdefault(config, {})[f"{partition}/{prompt_id}"] = (
                        row["sampling_seed"],
                        row["prompt"],
                    )
                    all_matched_ids.add(prompt_id)
                else:
                    if prompt_id in unmatched_seen:
                        raise ValueError(f"unmatched prompt reused at {location}")
                    unmatched_seen.add(prompt_id)
                observed[key] += 1
                total += 1

    if dict(observed) != expected_counts:
        raise ValueError("dataset JSONL counts differ from dataset-export.json")
    matched_configs = sorted(matched)
    reference = matched[matched_configs[0]]
    for config in matched_configs[1:]:
        if matched[config] != reference:
            raise ValueError(f"matched prompts or seeds differ for {config}")
    overlap = all_matched_ids & unmatched_seen
    if overlap:
        raise ValueError(f"matched/unmatched prompt overlap: {len(overlap)}")
    return {
        "schema": export.get("schema"),
        "manifest_sha256": _sha256(export_path),
        "files_verified": artifact_count,
        "rows_verified": total,
        "sampling_parameters": effective,
        "matched_prompt_ids": len(all_matched_ids),
        "unmatched_prompt_ids": len(unmatched_seen),
        "private_fields_found": 0,
    }


def audit_detector(root: Path) -> dict[str, Any]:
    manifest_path = root / "release-manifest.json"
    manifest = _load_json(manifest_path)
    _reject_private_fields(manifest, "detector release-manifest.json")
    if manifest.get("private_watermark_keys_in_release") is not False:
        raise ValueError("detector release does not assert a private-key-free boundary")
    provenance = manifest.get("dataset_provenance")
    if not isinstance(provenance, dict):
        raise ValueError("detector release lacks dataset provenance")
    if provenance.get("effective_sampling_fields") != EXPECTED_SAMPLING:
        raise ValueError("detector release uses the wrong sampling profile")
    if "license: mit" not in (root / "README.md").read_text(encoding="utf-8"):
        raise ValueError("detector card must declare the MIT license")
    file_count = _verify_manifest_files(root, manifest["files"])
    for path in root.rglob("*.json"):
        _reject_private_fields(_load_json(path), str(path))
    commitments = sorted(
        {variant["watermark_commitment"] for variant in manifest["variants"]}
    )
    if len(commitments) != 2:
        raise ValueError("detector release must contain exactly two key commitments")
    return {
        "schema": manifest.get("schema"),
        "manifest_sha256": _sha256(manifest_path),
        "files_verified": file_count,
        "variants": len(manifest["variants"]),
        "sampling_profile": manifest["sampling_profile"],
        "key_commitments": commitments,
        "private_fields_found": 0,
    }


def audit_code(root: Path) -> dict[str, Any]:
    manifest_path = root / "release-manifest.json"
    manifest = _load_json(manifest_path)
    file_count = _verify_manifest_files(root, manifest["files"])
    if manifest.get("publication_ready") is not False:
        raise ValueError("review stage unexpectedly claims publication readiness")
    if manifest.get("license") != "MIT" or not (root / "LICENSE").is_file():
        raise ValueError("code stage lacks its MIT license")
    if manifest.get("experiment_keys_disclosed") is not True:
        raise ValueError("code stage does not declare the approved key disclosure")
    commitments = []
    for relative in manifest.get("disclosed_key_files", []):
        document = _load_json(root / relative)
        config = document.get("config")
        commitment = document.get("commitment", {}).get("value")
        actual = hashlib.sha256(
            json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if (
            commitment != actual
            or document.get("disclosure", {}).get("status") != "public"
        ):
            raise ValueError(f"invalid disclosed experiment key: {relative}")
        commitments.append(commitment)
    if len(set(commitments)) != 2:
        raise ValueError(
            "code stage must disclose exactly two distinct experiment keys"
        )
    return {
        "schema": manifest.get("schema"),
        "manifest_sha256": _sha256(manifest_path),
        "files_verified": file_count,
        "publication_ready": False,
        "publication_blockers": manifest["publication_blockers"],
        "key_commitments": sorted(commitments),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--detectors", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    code = audit_code(args.code)
    dataset = audit_dataset(args.dataset)
    detectors = audit_detector(args.detectors)
    if code["key_commitments"] != detectors["key_commitments"]:
        raise ValueError("disclosed keys do not match detector commitments")
    report = {
        "schema": "synthid-release-audit/v1",
        "code": code,
        "dataset": dataset,
        "detectors": detectors,
        "cross_artifact_key_commitments_match": True,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
