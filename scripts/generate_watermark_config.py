#!/usr/bin/env python3
"""Generate a private SynthID configuration and public hash commitment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path


def _canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commitment-output", type=Path)
    parser.add_argument("--depth", type=int, default=30)
    parser.add_argument("--reuse-keys-from", type=Path)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    args = parser.parse_args()
    if args.depth < 1:
        parser.error("--depth must be >= 1")
    if args.temperature <= 0:
        parser.error("--temperature must be > 0")
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")

    if args.reuse_keys_from is None:
        keys: list[int] = []
        seen: set[int] = set()
        while len(keys) < args.depth:
            candidate = secrets.randbelow(2**31)
            if candidate not in seen:
                seen.add(candidate)
                keys.append(candidate)
        key_source = {"kind": "fresh-random", "depth": args.depth}
    else:
        source = json.loads(args.reuse_keys_from.read_text(encoding="utf-8"))
        if source.get("schema") != "synthid-watermark-config/v1":
            parser.error("--reuse-keys-from has an unknown schema")
        source_config = source.get("config")
        if not isinstance(source_config, dict):
            parser.error("--reuse-keys-from is missing config")
        keys = source_config.get("keys")
        if (
            not isinstance(keys, list)
            or len(keys) != args.depth
            or any(
                not isinstance(key, int) or isinstance(key, bool) or key < 0
                for key in keys
            )
            or len(set(keys)) != len(keys)
        ):
            parser.error("--reuse-keys-from has invalid keys or depth")
        key_source = {
            "kind": "reused-committed-key",
            "source_commitment": source.get("commitment", {}).get("value"),
            "depth": len(keys),
        }
    config = {
        "ngram_len": 5,
        "keys": keys,
        "sampling_table_size": 2**16,
        "sampling_table_seed": 0,
        "context_history_size": 1024,
        "skip_first_ngram_calls": False,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "implementation": "sparse_support",
    }
    commitment = hashlib.sha256(_canonical(config)).hexdigest()
    created_at = datetime.now(timezone.utc).isoformat()
    document = {
        "schema": "synthid-watermark-config/v1",
        "created_at": created_at,
        "config": config,
        "commitment": {
            "algorithm": "sha256",
            "canonicalization": "JSON sort_keys compact UTF-8 of config",
            "value": commitment,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True)
        handle.write("\n")
    commitment_output = args.commitment_output or Path(f"{args.output}.commitment.json")
    public_document = {
        "schema": "synthid-watermark-commitment/v1",
        "created_at": created_at,
        "commitment": document["commitment"],
        "public_parameters": {
            key: value for key, value in config.items() if key != "keys"
        }
        | {"key_depth": len(config["keys"])},
        "key_source": key_source,
    }
    commitment_output.parent.mkdir(parents=True, exist_ok=True)
    with commitment_output.open("x", encoding="utf-8") as handle:
        json.dump(public_document, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "commitment_output": str(commitment_output),
                "commitment": commitment,
            }
        )
    )


if __name__ == "__main__":
    main()
