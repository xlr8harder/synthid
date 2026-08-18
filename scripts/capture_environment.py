#!/usr/bin/env python3
"""Capture a shareable, secret-free snapshot of the inference environment."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _run(command: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return {
            "argv": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        return {
            "argv": command,
            "returncode": None,
            "stdout": "",
            "stderr": f"{type(error).__name__}: {error}",
        }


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print the JSON snapshot instead of writing under --run-dir.",
    )
    parser.add_argument(
        "--server-command",
        help="Exact server command for provenance only; it is not executed.",
    )
    args = parser.parse_args()
    if args.stdout and args.run_dir is not None:
        parser.error("--stdout and --run-dir are mutually exclusive")
    if not args.stdout and args.run_dir is None:
        parser.error("one of --stdout or --run-dir is required")

    package_versions = {}
    for package in ("torch", "transformers", "vllm", "vllm-synthid"):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = None

    commands = [
        [sys.executable, "-VV"],
        [sys.executable, "-m", "pip", "freeze", "--all"],
        ["vllm", "--version"],
        ["nvidia-smi", "-q"],
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,driver_version,memory.total,pci.bus_id",
            "--format=csv,noheader",
        ],
        ["nvcc", "--version"],
        ["uname", "-a"],
    ]
    snapshot = {
        "schema": "synthid-environment/v1",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_executable": sys.executable,
        "package_versions": package_versions,
        "server_command": args.server_command,
        "commands": [_run(command) for command in commands],
    }
    if args.stdout:
        print(json.dumps(snapshot, ensure_ascii=False, indent=2))
    else:
        assert args.run_dir is not None
        output = args.run_dir / "provenance" / "environment.json"
        _write_exclusive(output, snapshot)
        print(output)


if __name__ == "__main__":
    main()
