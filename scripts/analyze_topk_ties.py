#!/usr/bin/env python3
"""Measure exact top-k ties on saved traces using native-precision model logits."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from parity_report import DEFAULT_KEYS
from transformers import AutoModelForCausalLM

from vllm_synthid.config import SynthIDConfig
from vllm_synthid.core import (
    SynthIDState,
    make_sampling_table,
    process_dense,
    process_sparse_support,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Thinking-2507")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--parity-positions-per-file", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    paths = sorted(args.responses.glob("*.json"))
    if args.max_files is not None:
        paths = paths[: args.max_files]
    if not paths:
        raise ValueError(f"no response JSON files found in {args.responses}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to("cuda")
    model.eval()

    config = SynthIDConfig(
        ngram_len=5,
        keys=DEFAULT_KEYS,
        temperature=0.6,
        top_k=args.top_k,
        top_p=0.95,
    )
    keys = torch.tensor(config.keys, dtype=torch.long, device="cuda")
    sampling_table = make_sampling_table(config, torch.device("cuda"))

    boundary_ties = 0
    internal_ties = 0
    examined = 0
    boundary_gaps: list[torch.Tensor] = []
    retained_counts: list[torch.Tensor] = []
    per_file: list[dict[str, int | str]] = []
    logits_dtype: str | None = None
    parity_positions = 0
    max_support_probability_delta = 0.0

    with torch.inference_mode():
        for index, path in enumerate(paths, start=1):
            record = json.loads(path.read_text(encoding="utf-8"))
            prompt_ids = record["response"]["prompt_token_ids"]
            output_ids = record["response"]["choices"][0]["token_ids"]
            if not prompt_ids or not output_ids:
                raise ValueError(f"empty token sequence in {path}")
            input_ids = torch.tensor(
                [prompt_ids + output_ids], dtype=torch.long, device="cuda"
            )
            logits = model(input_ids=input_ids, use_cache=False).logits
            logits_dtype = str(logits.dtype)
            generated_logits = logits[
                0, len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(output_ids)
            ]
            values = torch.topk(
                generated_logits,
                k=args.top_k + 1,
                dim=-1,
                largest=True,
                sorted=True,
            ).values
            boundary = values[:, args.top_k - 1] == values[:, args.top_k]
            internal = (
                values[:, : args.top_k - 1] == values[:, 1 : args.top_k]
            ).any(dim=-1)
            file_boundary = int(boundary.sum().item())
            file_internal = int(internal.sum().item())
            file_tokens = values.shape[0]
            boundary_ties += file_boundary
            internal_ties += file_internal
            examined += file_tokens
            boundary_gaps.append(
                (values[:, args.top_k - 1] - values[:, args.top_k]).float().cpu()
            )
            threshold = values[:, args.top_k - 1, None]
            retained_counts.append((generated_logits >= threshold).sum(dim=-1).cpu())
            if args.parity_positions_per_file:
                position_count = min(args.parity_positions_per_file, len(output_ids))
                positions = torch.linspace(
                    0,
                    len(output_ids) - 1,
                    steps=position_count,
                    dtype=torch.long,
                    device="cuda",
                )
                output_ids_live: list[int] = []
                state = SynthIDState(config, output_ids_live)
                all_contexts: list[tuple[int, ...]] = []
                all_bypass: list[bool] = []
                for token_id in output_ids:
                    all_contexts.append(state.context)
                    all_bypass.append(state.bypass_watermark)
                    output_ids_live.append(token_id)
                    state.sync()
                selected_indices = positions.cpu().tolist()
                contexts = torch.tensor(
                    [all_contexts[position] for position in selected_indices],
                    dtype=torch.long,
                    device="cuda",
                )
                bypass = torch.tensor(
                    [all_bypass[position] for position in selected_indices],
                    dtype=torch.bool,
                    device="cuda",
                )
                # vLLM promotes model logits to float32 before processors.
                selected_scores = generated_logits.index_select(0, positions).float()
                dense = process_dense(
                    selected_scores.clone(),
                    contexts,
                    bypass,
                    config,
                    keys,
                    sampling_table,
                )
                support = process_sparse_support(
                    selected_scores.clone(),
                    contexts,
                    bypass,
                    config,
                    keys,
                    sampling_table,
                )
                delta = (
                    dense.softmax(dim=-1) - support.softmax(dim=-1)
                ).abs()
                max_support_probability_delta = max(
                    max_support_probability_delta, float(delta.max())
                )
                parity_positions += position_count
            per_file.append(
                {
                    "path": path.name,
                    "tokens": file_tokens,
                    "boundary_ties": file_boundary,
                    "internal_ties": file_internal,
                }
            )
            print(
                f"examined {index}/{len(paths)} files, {examined} token positions",
                flush=True,
            )
            del input_ids, logits, generated_logits, values

    gaps = torch.cat(boundary_gaps)
    counts = torch.cat(retained_counts)
    quantile_levels = torch.tensor([0, 0.001, 0.01, 0.05, 0.5, 1.0])
    quantile_values = torch.quantile(gaps, quantile_levels)
    report = {
        "schema": "synthid-top-k-ties/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "model_dtype": str(model.dtype),
        "logits_dtype": logits_dtype,
        "top_k": args.top_k,
        "files": len(paths),
        "token_positions": examined,
        "boundary_ties": boundary_ties,
        "boundary_tie_rate": boundary_ties / examined,
        "internal_ties": internal_ties,
        "internal_tie_rate": internal_ties / examined,
        "top_k_tie_expanded_support": {
            "mean": float(counts.float().mean()),
            "max": int(counts.max()),
            "positions_over_32": int((counts > 32).sum()),
            "positions_over_64": int((counts > 64).sum()),
            "positions_over_128": int((counts > 128).sum()),
        },
        "dense_vs_sparse_support": {
            "positions": parity_positions,
            "max_probability_abs_delta": max_support_probability_delta,
        },
        "boundary_gap_quantiles": {
            str(float(level)): float(value)
            for level, value in zip(quantile_levels, quantile_values, strict=True)
        },
        "per_file": per_file,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
