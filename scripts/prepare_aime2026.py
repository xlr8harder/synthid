#!/usr/bin/env python3
"""Create a provenance-carrying AIME 2026 prompt manifest from MathArena."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import duckdb

SOURCE_URL = (
    "https://huggingface.co/datasets/MathArena/aime_2026/resolve/"
    "refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)
MATHARENA_COMMIT = "a11194deff8c67a232974a383795e8a2776b4c6f"
INSTRUCTION = (
    "Put your final answer within \\boxed{}.\n"
    "The answer is an integer between 0 and 999 inclusive."
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        with urllib.request.urlopen(url) as response:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
    if destination.exists():
        temporary.unlink()
        return
    temporary.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache" / "synthid" / "aime2026.parquet",
    )
    parser.add_argument("--source-url", default=SOURCE_URL)
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing manifest: {args.output}")
    if not args.cache.exists():
        _download(args.source_url, args.cache)

    connection = duckdb.connect()
    rows = connection.execute(
        """
        SELECT CAST(problem_idx AS INTEGER), problem, CAST(answer AS VARCHAR)
        FROM read_parquet(?)
        ORDER BY CAST(problem_idx AS INTEGER)
        """,
        [str(args.cache)],
    ).fetchall()
    if len(rows) != 30 or [row[0] for row in rows] != list(range(1, 31)):
        raise SystemExit(f"expected problem IDs 1..30, got {[row[0] for row in rows]}")

    manifest = {
        "schema": "aime-2026-prompts/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "url": args.source_url,
            "sha256": _sha256(args.cache),
            "dataset": "MathArena/aime_2026",
            "license": "CC-BY-NC-SA-4.0",
            "matharena_commit": MATHARENA_COMMIT,
        },
        "protocol": {
            "prompt_construction": "competition instruction + two newlines + problem",
            "instruction": INSTRUCTION,
            "strict_parsing": False,
            "n_problems": 30,
        },
        "problems": [
            {
                "problem_id": index,
                "problem": problem,
                "prompt": f"{INSTRUCTION}\n\n{problem}",
                "gold_answer": answer,
            }
            for index, problem, answer in rows
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    print(f"wrote {len(rows)} problems to {args.output}")


if __name__ == "__main__":
    main()
