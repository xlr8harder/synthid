#!/usr/bin/env python3
"""Write or verify a content manifest for a stopped experiment run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _files(run_dir: Path, manifest_path: Path) -> list[Path]:
    files = []
    for path in sorted(run_dir.rglob("*")):
        if path == manifest_path or path.name.startswith("."):
            continue
        if path.is_symlink():
            raise ValueError(f"run contains a symlink: {path}")
        if path.is_file():
            files.append(path)
    return files


def _write_exclusive(path: Path, value: Any) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    manifest_path = run_dir / "CHECKSUMS.json"

    if args.verify:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {entry["path"]: entry for entry in manifest["files"]}
        actual_paths = {
            str(path.relative_to(run_dir)): path
            for path in _files(run_dir, manifest_path)
        }
        if actual_paths.keys() != expected.keys():
            missing = sorted(expected.keys() - actual_paths.keys())
            extra = sorted(actual_paths.keys() - expected.keys())
            raise ValueError(
                f"manifest file-set mismatch: missing={missing}, extra={extra}"
            )
        for relative, path in actual_paths.items():
            entry = expected[relative]
            if path.stat().st_size != entry["size"] or _sha256(path) != entry["sha256"]:
                raise ValueError(f"checksum mismatch: {relative}")
        print(f"verified {len(expected)} files in {run_dir}")
        return

    if manifest_path.exists():
        raise FileExistsError(f"manifest already exists: {manifest_path}")
    files = _files(run_dir, manifest_path)
    manifest = {
        "schema": "synthid-run-checksums/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": [
            {
                "path": str(path.relative_to(run_dir)),
                "size": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in files
        ],
    }
    _write_exclusive(manifest_path, manifest)
    print(f"wrote {manifest_path} for {len(files)} files")


if __name__ == "__main__":
    main()
