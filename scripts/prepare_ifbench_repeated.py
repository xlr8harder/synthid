#!/usr/bin/env python3
"""Import a checksummed k=1 IFBench run into a cumulative repeated run."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from run_aime2026 import _atomic_copy_exclusive, _atomic_write_exclusive, _file_sha256


def _verify_parent(parent: Path) -> tuple[Path, dict]:
    checksums_path = parent / "CHECKSUMS.json"
    manifest = json.loads(checksums_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "synthid-run-checksums/v1":
        raise ValueError("unknown parent checksum schema")
    expected = {entry["path"]: entry for entry in manifest["files"]}
    for relative, entry in expected.items():
        path = parent / relative
        if (
            not path.is_file()
            or path.stat().st_size != entry["size"]
            or _file_sha256(path) != entry["sha256"]
        ):
            raise ValueError(f"parent checksum differs: {relative}")
    return checksums_path, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    if (args.output_run / "run.json").exists():
        raise ValueError("output run is already initialized")

    checksums_path, _ = _verify_parent(args.parent_run)
    parent_run_path = args.parent_run / "run.json"
    parent_run = json.loads(parent_run_path.read_text(encoding="utf-8"))
    if parent_run.get("schema") != "synthid-ifbench-run/v1":
        raise ValueError("parent is not an IFBench run")
    response_paths = sorted((args.parent_run / "responses").glob("ifb-*.json"))
    expected_names = {
        f"ifb-{index:03d}-{arm}.json"
        for index in range(300)
        for arm in ("base", "synthid")
    }
    if {path.name for path in response_paths} != expected_names:
        raise ValueError("parent does not contain exactly the 600 k=1 responses")

    digest = hashlib.sha256()
    total_bytes = 0
    for source in response_paths:
        destination = args.output_run / "responses" / source.name
        _atomic_copy_exclusive(source, destination)
        file_hash = _file_sha256(source)
        digest.update(f"{source.name}\0{file_hash}\n".encode())
        total_bytes += source.stat().st_size
    _atomic_copy_exclusive(
        args.protocol,
        args.output_run / "provenance" / "sequential-decision-protocol.json",
    )
    _atomic_copy_exclusive(
        checksums_path,
        args.output_run / "provenance" / "parent-CHECKSUMS.json",
    )
    _atomic_write_exclusive(
        args.output_run / "provenance" / "parent-import.json",
        {
            "schema": "synthid-ifbench-parent-import/v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "parent_path": str(args.parent_run.resolve()),
            "parent_run_manifest_sha256": _file_sha256(parent_run_path),
            "parent_checksums_sha256": _file_sha256(checksums_path),
            "protocol_sha256": _file_sha256(args.protocol),
            "imported_sample_indices": [0],
            "response_files": len(response_paths),
            "response_bytes": total_bytes,
            "response_name_hash_commitment_sha256": digest.hexdigest(),
        },
    )
    print(f"imported {len(response_paths)} immutable sample-zero responses")


if __name__ == "__main__":
    main()
