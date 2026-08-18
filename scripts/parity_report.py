#!/usr/bin/env python3
"""Emit an auditable HF-versus-plugin SynthID conformance report."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import (
    SynthIDTextWatermarkLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from vllm_synthid.config import SynthIDConfig
from vllm_synthid.core import (
    SynthIDState,
    _candidate_g_values,
    make_sampling_table,
    process_dense,
    process_sparse,
    process_sparse_fast,
    process_sparse_support,
)

DEFAULT_KEYS = (
    654,
    400,
    836,
    123,
    340,
    443,
    597,
    160,
    57,
    885,
    912,
    263,
    731,
    468,
    299,
    104,
    777,
    522,
    681,
    349,
    918,
    205,
    746,
    431,
    690,
    154,
    808,
    377,
    962,
    286,
)

# Candidate-only softmax and reduction kernels do not sum the same number of
# zero-probability entries as HF's full-vocabulary kernels. Eight float32 eps
# is a strict distributional bound while admitting that reduction-order noise.
SPARSE_MAX_PROBABILITY_ATOL = 1e-6


def _sha256_source(value) -> str:
    return hashlib.sha256(inspect.getsource(value).encode()).hexdigest()


def _hf_step(processor, input_ids, scores, config):
    scores = TemperatureLogitsWarper(config.temperature)(input_ids, scores)
    scores = TopKLogitsWarper(config.top_k)(input_ids, scores)
    scores = TopPLogitsWarper(config.top_p)(input_ids, scores)
    return processor(input_ids, scores)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    device = torch.device(args.device)
    config = SynthIDConfig(
        ngram_len=5,
        keys=DEFAULT_KEYS,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        context_history_size=1024,
    )
    hf = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=config.ngram_len,
        keys=list(config.keys),
        sampling_table_size=config.sampling_table_size,
        sampling_table_seed=config.sampling_table_seed,
        context_history_size=config.context_history_size,
        device=device,
        skip_first_ngram_calls=config.skip_first_ngram_calls,
    )
    output_ids: list[int] = []
    state = SynthIDState(config, output_ids)
    keys = torch.tensor(config.keys, dtype=torch.long, device=device)
    table = make_sampling_table(config, device)
    prompt = torch.tensor([[101, 102, 103]], dtype=torch.long, device=device)
    token_schedule = [7, 11, 7, 11, 7, 13, 7, 11]

    dense_exact = True
    max_dense_prob_delta = 0.0
    max_sparse_prob_delta = 0.0
    max_sparse_total_variation = 0.0
    max_sparse_fast_prob_delta = 0.0
    max_sparse_fast_total_variation = 0.0
    max_sparse_support_prob_delta = 0.0
    max_sparse_support_total_variation = 0.0
    g_values_exact = True
    for step in range(args.steps):
        generator = torch.Generator(device=device).manual_seed(900 + step)
        scores = torch.randn((1, args.vocab_size), generator=generator, device=device)
        generated = torch.tensor([output_ids], dtype=torch.long, device=device)
        input_ids = torch.cat([prompt, generated], dim=1)
        expected = _hf_step(hf, input_ids, scores.clone(), config)
        contexts = torch.tensor([state.context], dtype=torch.long, device=device)
        bypass = torch.tensor([state.bypass_watermark], dtype=torch.bool, device=device)
        audit_ids = torch.arange(
            min(args.vocab_size, 64), dtype=torch.long, device=device
        )[None, :]
        hf_keys, _ = hf._compute_keys(contexts, audit_ids)
        expected_g = hf.sample_g_values(hf_keys)
        actual_g = _candidate_g_values(contexts, audit_ids, keys, table)
        g_values_exact = g_values_exact and torch.equal(expected_g, actual_g)
        dense = process_dense(scores.clone(), contexts, bypass, config, keys, table)
        sparse = process_sparse(scores.clone(), contexts, bypass, config, keys, table)
        sparse_fast = process_sparse_fast(
            scores.clone(), contexts, bypass, config, keys, table
        )
        sparse_support = process_sparse_support(
            scores.clone(), contexts, bypass, config, keys, table
        )
        dense_exact = dense_exact and torch.equal(expected, dense)
        expected_probs = expected.softmax(dim=-1)
        max_dense_prob_delta = max(
            max_dense_prob_delta,
            (expected_probs - dense.softmax(dim=-1)).abs().max().item(),
        )
        sparse_delta = (expected_probs - sparse.softmax(dim=-1)).abs()
        max_sparse_prob_delta = max(max_sparse_prob_delta, sparse_delta.max().item())
        max_sparse_total_variation = max(
            max_sparse_total_variation,
            0.5 * sparse_delta.sum(dim=-1).max().item(),
        )
        sparse_fast_delta = (
            expected_probs - sparse_fast.softmax(dim=-1)
        ).abs()
        max_sparse_fast_prob_delta = max(
            max_sparse_fast_prob_delta, sparse_fast_delta.max().item()
        )
        max_sparse_fast_total_variation = max(
            max_sparse_fast_total_variation,
            0.5 * sparse_fast_delta.sum(dim=-1).max().item(),
        )
        sparse_support_delta = (
            expected_probs - sparse_support.softmax(dim=-1)
        ).abs()
        max_sparse_support_prob_delta = max(
            max_sparse_support_prob_delta, sparse_support_delta.max().item()
        )
        max_sparse_support_total_variation = max(
            max_sparse_support_total_variation,
            0.5 * sparse_support_delta.sum(dim=-1).max().item(),
        )
        output_ids.append(token_schedule[step % len(token_schedule)])
        state.sync()

    try:
        vllm_version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        vllm_version = None
    report = {
        "schema": "synthid-parity/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "vllm": vllm_version,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None,
        },
        "source_hashes": {
            "hf_synthid_processor_sha256": _sha256_source(
                SynthIDTextWatermarkLogitsProcessor
            ),
            "plugin_dense_sha256": _sha256_source(process_dense),
            "plugin_sparse_sha256": _sha256_source(process_sparse),
            "plugin_sparse_fast_sha256": _sha256_source(process_sparse_fast),
            "plugin_sparse_support_sha256": _sha256_source(process_sparse_support),
        },
        "case": {
            "vocab_size": args.vocab_size,
            "steps": args.steps,
            "config": asdict(config),
        },
        "result": {
            "sampling_table_bit_exact": torch.equal(table, hf.sampling_table),
            "sampling_table_sha256": hashlib.sha256(
                table.cpu().numpy().tobytes()
            ).hexdigest(),
            "g_values_bit_exact": g_values_exact,
            "dense_logits_bit_exact": dense_exact,
            "max_dense_probability_abs_delta": max_dense_prob_delta,
            "max_sparse_probability_abs_delta": max_sparse_prob_delta,
            "max_sparse_total_variation": max_sparse_total_variation,
            "max_sparse_fast_probability_abs_delta": max_sparse_fast_prob_delta,
            "max_sparse_fast_total_variation": max_sparse_fast_total_variation,
            "max_sparse_support_probability_abs_delta": max_sparse_support_prob_delta,
            "max_sparse_support_total_variation": max_sparse_support_total_variation,
            "pass": torch.equal(table, hf.sampling_table)
            and g_values_exact
            and dense_exact
            and max_sparse_prob_delta <= SPARSE_MAX_PROBABILITY_ATOL
            and max_sparse_fast_prob_delta <= SPARSE_MAX_PROBABILITY_ATOL
            and max_sparse_support_prob_delta <= SPARSE_MAX_PROBABILITY_ATOL,
            "sparse_support_pass": (
                max_sparse_support_prob_delta <= SPARSE_MAX_PROBABILITY_ATOL
            ),
        },
        "comparison_contract": {
            "integer_core": (
                "sampling table and candidate g-values must be bit-exact with "
                "Transformers on the same torch RNG device family"
            ),
            "processor": "exact post-processor logits for dense reference",
            "optimization": (
                "candidate-only path: max per-token post-processor probability "
                f"delta <= {SPARSE_MAX_PROBABILITY_ATOL:g}"
            ),
            "sampling": "distributional, not token-identical; HF and vLLM use different RNG samplers",
        },
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
    print(rendered, end="")
    if not report["result"]["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
