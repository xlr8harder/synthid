#!/usr/bin/env python3
"""Compare ordinary vLLM sampling with plugin-owned HF base filtering."""

from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from parity_report import DEFAULT_KEYS


def _post(base_url: str, request: dict) -> dict:
    encoded = json.dumps(request).encode()
    http_request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=encoded,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(http_request, timeout=1800) as response:
        return json.loads(response.read())


def _first_difference(left: list[int], right: list[int]) -> int | None:
    for index, (left_id, right_id) in enumerate(zip(left, right, strict=False)):
        if left_id != right_id:
            return index
    return None if len(left) == len(right) else min(len(left), len(right))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Thinking-2507")
    parser.add_argument("--problems", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.problems.read_text(encoding="utf-8"))
    prompts = [problem["prompt"] for problem in manifest["problems"]]
    watermark_config = {
        "ngram_len": 5,
        "keys": list(DEFAULT_KEYS),
        "sampling_table_size": 2**16,
        "sampling_table_seed": 0,
        "context_history_size": 1024,
        "skip_first_ngram_calls": False,
        "temperature": 0.6,
        "top_k": 20,
        "top_p": 0.95,
        "implementation": "base_filter",
    }

    pairs = []
    equal_pairs = 0
    for index in range(args.pairs):
        seed = 810000 + index
        common = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompts[index % len(prompts)]}],
            "max_tokens": args.max_tokens,
            "seed": seed,
            "return_token_ids": True,
        }
        ordinary_request = dict(common, temperature=0.6, top_k=20, top_p=0.95)
        plugin_request = dict(
            common,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            vllm_xargs={
                "synthid": json.dumps(
                    watermark_config, sort_keys=True, separators=(",", ":")
                )
            },
        )
        ordinary = _post(args.base_url, ordinary_request)
        plugin = _post(args.base_url, plugin_request)
        ordinary_ids = ordinary["choices"][0]["token_ids"]
        plugin_ids = plugin["choices"][0]["token_ids"]
        equal = ordinary_ids == plugin_ids
        equal_pairs += int(equal)
        pairs.append(
            {
                "index": index,
                "seed": seed,
                "equal": equal,
                "first_different_token": _first_difference(ordinary_ids, plugin_ids),
                "ordinary_request": ordinary_request,
                "plugin_request": plugin_request,
                "ordinary_response": ordinary,
                "plugin_response": plugin,
            }
        )
        print(f"pair {index + 1}/{args.pairs}: {'equal' if equal else 'DIFFERENT'}")

    report = {
        "schema": "synthid-base-filter-online-check/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "pairs": args.pairs,
        "equal_pairs": equal_pairs,
        "all_equal": equal_pairs == args.pairs,
        "records": pairs,
    }
    rendered = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
    print(json.dumps({key: report[key] for key in ("pairs", "equal_pairs", "all_equal")}, indent=2))


if __name__ == "__main__":
    main()
