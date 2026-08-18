#!/usr/bin/env python3
"""Create directly usable public copies of committed experiment-only keys."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def disclose(source: Path, output: Path, key_id: str) -> dict[str, Any]:
    document = json.loads(source.read_text(encoding="utf-8"))
    if document.get("schema") != "synthid-watermark-config/v1":
        raise ValueError(f"unexpected private config schema: {source}")
    config = document.get("config")
    commitment = document.get("commitment")
    if not isinstance(config, dict) or not isinstance(commitment, dict):
        raise ValueError(f"malformed private config: {source}")
    keys = config.get("keys")
    if (
        not isinstance(keys, list)
        or not keys
        or any(not isinstance(key, int) or isinstance(key, bool) for key in keys)
        or len(keys) != len(set(keys))
    ):
        raise ValueError(f"invalid experiment key list: {source}")
    actual = hashlib.sha256(_canonical(config)).hexdigest()
    if commitment.get("algorithm") != "sha256" or commitment.get("value") != actual:
        raise ValueError(f"commitment mismatch: {source}")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite disclosed key: {output}")
    public = {
        "schema": "synthid-watermark-config/v1",
        "created_at": document.get("created_at"),
        "config": config,
        "commitment": commitment,
        "disclosure": {
            "status": "public",
            "watermark_key_id": key_id,
            "purpose": "Research reproduction only; do not reuse as a deployment key.",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(public, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "output": str(output),
        "watermark_key_id": key_id,
        "key_depth": len(keys),
        "commitment": actual,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--key-id", required=True)
    args = parser.parse_args()
    print(json.dumps(disclose(args.source, args.output, args.key_id), indent=2))


if __name__ == "__main__":
    main()
