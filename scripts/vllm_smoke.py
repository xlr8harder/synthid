#!/usr/bin/env python3
"""Exercise the processor through a real offline vLLM engine."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from parity_report import DEFAULT_KEYS
from vllm import LLM, SamplingParams


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Thinking-2507")
    parser.add_argument("--model-revision")
    parser.add_argument("--watermark-config", type=Path)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=86000)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    watermark_config = {
        "ngram_len": 5,
        "keys": list(DEFAULT_KEYS),
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
    }
    if args.watermark_config is not None:
        document = json.loads(args.watermark_config.read_text(encoding="utf-8"))
        loaded = document.get("config")
        if document.get("schema") != "synthid-watermark-config/v1" or not isinstance(
            loaded, dict
        ):
            raise ValueError("--watermark-config has an unexpected schema")
        watermark_config = loaded
        expected_sampling = (
            watermark_config.get("temperature"),
            watermark_config.get("top_k"),
            watermark_config.get("top_p"),
        )
        requested_sampling = (args.temperature, args.top_k, args.top_p)
        if expected_sampling != requested_sampling:
            raise ValueError(
                "CLI sampling parameters differ from --watermark-config: "
                f"cli={requested_sampling} config={expected_sampling}"
            )

    llm = LLM(
        model=args.model,
        revision=args.model_revision,
        dtype=args.dtype,
        kv_cache_dtype=args.kv_cache_dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        async_scheduling=False,
        logits_processors=["vllm_synthid.processor:VLLMSynthIDLogitsProcessor"],
    )
    prompt = (
        "Solve carefully and put the final integer answer in \\boxed{}. "
        "What is 17 times 23?"
    )
    common = {
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
    }
    base_params = SamplingParams(**common)
    wm_params = SamplingParams(
        max_tokens=args.max_tokens,
        seed=args.seed,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        extra_args={"synthid": watermark_config},
    )

    records = []
    for arm, params in (("base", base_params), ("synthid", wm_params)):
        started = time.perf_counter()
        result = llm.generate([prompt], params, use_tqdm=False)[0]
        elapsed = time.perf_counter() - started
        output = result.outputs[0]
        records.append(
            {
                "arm": arm,
                "request_id": result.request_id,
                "seed": args.seed,
                "token_count": len(output.token_ids),
                "token_ids": list(output.token_ids),
                "finish_reason": output.finish_reason,
                "elapsed_seconds": elapsed,
                "text": output.text,
            }
        )
    rendered = json.dumps(records, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
