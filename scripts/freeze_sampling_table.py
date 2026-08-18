#!/usr/bin/env python3
"""Freeze the exact HF-compatible sampling table for portable detection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import SynthIDTextWatermarkLogitsProcessor

from vllm_synthid.core import (
    sampling_table_bytes,
    sampling_table_sha256,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=2**16)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.manifest is not None and args.manifest.exists():
        parser.error(f"manifest already exists: {args.manifest}")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    processor = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=5,
        keys=[1],
        sampling_table_size=args.size,
        sampling_table_seed=args.seed,
        context_history_size=1024,
        device=device,
    )
    table = processor.sampling_table
    payload = sampling_table_bytes(table)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())

    manifest = {
        "schema": "synthid-sampling-table/v1",
        "filename": args.output.name,
        "encoding": "little-endian signed int64, one 0-or-1 value per entry",
        "entries": args.size,
        "bytes": len(payload),
        "sampling_table_seed": args.seed,
        "producer": "transformers.SynthIDTextWatermarkLogitsProcessor",
        "generator_device_type": device.type,
        "torch": torch.__version__,
        "sha256": sampling_table_sha256(table),
    }
    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
