#!/usr/bin/env python3
"""Microbenchmark dense versus sparse SynthID processing."""

from __future__ import annotations

import argparse
import json
import time

import torch
from parity_report import DEFAULT_KEYS

from vllm_synthid.config import SynthIDConfig
from vllm_synthid.core import (
    make_sampling_table,
    process_dense,
    process_sparse,
    process_sparse_fast,
    process_sparse_support,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure(fn, warmup: int, iterations: int, device: torch.device) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    started = time.perf_counter()
    for _ in range(iterations):
        fn()
    _sync(device)
    return (time.perf_counter() - started) * 1000 / iterations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--include-dense", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    config = SynthIDConfig(
        ngram_len=5,
        keys=DEFAULT_KEYS,
        temperature=0.6,
        top_k=20,
        top_p=0.95,
    )
    generator = torch.Generator(device=device).manual_seed(123)
    scores = torch.randn(
        (args.batch_size, args.vocab_size),
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    contexts = torch.randint(
        0,
        args.vocab_size,
        (args.batch_size, config.ngram_len - 1),
        device=device,
        generator=generator,
    )
    bypass = torch.zeros(args.batch_size, dtype=torch.bool, device=device)
    keys = torch.tensor(config.keys, dtype=torch.long, device=device)
    table = make_sampling_table(config, device)

    result = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else None,
        "batch_size": args.batch_size,
        "vocab_size": args.vocab_size,
        "depth": len(config.keys),
        "sparse_ms_per_step": _measure(
            lambda: process_sparse(scores, contexts, bypass, config, keys, table),
            args.warmup,
            args.iterations,
            device,
        ),
        "sparse_fast_ms_per_step": _measure(
            lambda: process_sparse_fast(
                scores, contexts, bypass, config, keys, table
            ),
            args.warmup,
            args.iterations,
            device,
        ),
        "sparse_support_ms_per_step": _measure(
            lambda: process_sparse_support(
                scores, contexts, bypass, config, keys, table
            ),
            args.warmup,
            args.iterations,
            device,
        ),
    }
    if args.include_dense:
        result["dense_ms_per_step"] = _measure(
            lambda: process_dense(scores, contexts, bypass, config, keys, table),
            args.warmup,
            args.iterations,
            device,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
