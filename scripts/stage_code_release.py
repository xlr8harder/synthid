#!/usr/bin/env python3
"""Build a reviewable, checksummed public-code tree without run artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

SCHEMA = "synthid-code-release/v1"
ROOT_FILES = (
    ".dockerignore",
    ".gitignore",
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "uv.lock",
)
PUBLIC_DIRECTORIES = (
    "article",
    "docker",
    "docs",
    "reference",
    "scripts",
    "src",
    "tests",
)
EXCLUDED_FOLLOW_UP = {
    "scripts/run_blind_likelihood_editor.py",
    "scripts/run_blind_rephrase.py",
    "scripts/score_blind_edit_trace.py",
    "scripts/summarize_blind_rephrases.py",
}
IGNORED_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_private_key(config: Path) -> tuple[int, ...]:
    value: Any = json.loads(config.read_text(encoding="utf-8"))
    if isinstance(value, dict) and isinstance(value.get("config"), dict):
        value = value["config"]
    keys = value.get("keys") if isinstance(value, dict) else None
    if (
        not isinstance(keys, list)
        or not keys
        or any(not isinstance(item, int) for item in keys)
    ):
        raise ValueError(
            f"private config does not contain an integer keys list: {config}"
        )
    return tuple(keys)


def _contains_key_sequence(text: str, keys: tuple[int, ...]) -> bool:
    pattern = r"\[\s*" + r"\s*,\s*".join(re.escape(str(key)) for key in keys) + r"\s*\]"
    return re.search(pattern, text) is not None


def _public_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for relative in ROOT_FILES:
        path = root / relative
        if not path.is_file():
            raise ValueError(f"missing public root file: {path}")
        files.append(path)
    for directory in PUBLIC_DIRECTORIES:
        base = root / directory
        if not base.is_dir():
            raise ValueError(f"missing public directory: {base}")
        for path in sorted(base.rglob("*")):
            relative = path.relative_to(root)
            if not path.is_file():
                continue
            if any(part in IGNORED_NAMES for part in relative.parts):
                continue
            if str(relative) in EXCLUDED_FOLLOW_UP or path.suffix == ".pyc":
                continue
            files.append(path)
    return sorted(files, key=lambda path: str(path.relative_to(root)))


def stage(
    root: Path,
    output_dir: Path,
    private_configs: list[Path],
    disclosed_key_files: list[Path] | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    if output_dir.exists():
        raise ValueError(f"output directory already exists: {output_dir}")
    private_keys = [_load_private_key(path) for path in private_configs]
    if len(set(private_keys)) != len(private_keys):
        raise ValueError("duplicate private key material supplied to release scan")
    disclosed_key_files = disclosed_key_files or []
    if disclosed_key_files and len(disclosed_key_files) != len(private_configs):
        raise ValueError(
            "provide one disclosed key file per private config, in matching order"
        )
    disclosed_relatives = []
    for path in disclosed_key_files:
        relative = path.resolve().relative_to(root)
        if _load_private_key(path) != private_keys[len(disclosed_relatives)]:
            raise ValueError(f"disclosed key differs from private config: {path}")
        disclosed_relatives.append(str(relative))

    temporary = output_dir.parent / f".{output_dir.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir(parents=True)
    try:
        for source in _public_files(root):
            relative = source.relative_to(root)
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

        occurrences: list[list[str]] = [[] for _ in private_keys]
        for path in sorted(temporary.rglob("*")):
            if not path.is_file() or path.suffix not in {
                ".json",
                ".md",
                ".py",
                ".toml",
                ".lock",
            }:
                continue
            text = path.read_text(encoding="utf-8")
            for index, keys in enumerate(private_keys):
                if _contains_key_sequence(text, keys):
                    occurrences[index].append(str(path.relative_to(temporary)))
        for index, found in enumerate(occurrences):
            expected = [disclosed_relatives[index]] if disclosed_relatives else []
            if found != expected:
                raise ValueError(
                    "experiment key material occurred outside its approved disclosure file: "
                    f"expected={expected} actual={found}"
                )

        files = {}
        for path in sorted(temporary.rglob("*")):
            if path.is_file():
                relative = str(path.relative_to(temporary))
                files[relative] = {
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
        manifest = {
            "schema": SCHEMA,
            "publication_ready": False,
            "publication_blockers": [
                "pin immutable GitHub, dataset, and detector revisions",
            ],
            "license": "MIT",
            "experiment_keys_disclosed": bool(disclosed_relatives),
            "disclosed_key_files": disclosed_relatives,
            "private_key_sequences_scanned": [
                {"depth": len(keys), "config_sha256": _sha256(config)}
                for keys, config in zip(private_keys, private_configs, strict=True)
            ],
            "excluded_follow_up_scripts": sorted(EXCLUDED_FOLLOW_UP),
            "files": files,
        }
        (temporary / "release-manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.rename(temporary, output_dir)
        return manifest
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--private-config",
        type=Path,
        action="append",
        default=[],
        help="Local private config whose exact key sequence must not appear in the stage",
    )
    parser.add_argument(
        "--disclosed-key-file",
        type=Path,
        action="append",
        default=[],
        help="Approved public key file matching --private-config in the same position",
    )
    args = parser.parse_args()
    manifest = stage(
        args.root,
        args.output_dir,
        args.private_config,
        args.disclosed_key_file,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "files": len(manifest["files"]) + 1,
                "publication_ready": manifest["publication_ready"],
                "blockers": manifest["publication_blockers"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
