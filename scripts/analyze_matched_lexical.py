#!/usr/bin/env python3
"""Audit lexical differences across aligned three-arm matched generations."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import re
import statistics
from collections import Counter
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path
from typing import Any, Iterable


CONFIGS = (
    "qwen_unwatermarked",
    "qwen_synthid_key_a",
    "qwen_synthid_key_b",
)
SPLITS = ("matched_train", "matched_validation", "matched_test")
WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def _words(text: str) -> list[str]:
    return [word.casefold() for word in WORD_RE.findall(text)]


def _summary(values: Iterable[float]) -> dict[str, float | int | None]:
    ordered = sorted(values)
    if not ordered:
        return {"n": 0, "mean": None, "min": None, "p50": None, "p90": None,
                "p95": None, "p99": None, "max": None}

    def percentile(q: float) -> float:
        index = min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)
        return float(ordered[index])

    return {
        "n": len(ordered),
        "mean": statistics.fmean(ordered),
        "min": float(ordered[0]),
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": float(ordered[-1]),
    }


def _js_and_tv(left: Counter[str], right: Counter[str]) -> tuple[float, float]:
    left_total = sum(left.values())
    right_total = sum(right.values())
    js = 0.0
    tv = 0.0
    for word in left.keys() | right.keys():
        p = left[word] / left_total
        q = right[word] / right_total
        midpoint = (p + q) / 2
        if p:
            js += 0.5 * p * math.log2(p / midpoint)
        if q:
            js += 0.5 * q * math.log2(q / midpoint)
        tv += abs(p - q) / 2
    return js, tv


def _rate_differences(
    left: Counter[str], right: Counter[str], minimum_combined_count: int = 200
) -> list[dict[str, float | int | str]]:
    left_total = sum(left.values())
    right_total = sum(right.values())
    rows = []
    for word in left.keys() | right.keys():
        left_count = left[word]
        right_count = right[word]
        if left_count + right_count < minimum_combined_count:
            continue
        left_ppm = left_count * 1_000_000 / left_total
        right_ppm = right_count * 1_000_000 / right_total
        rows.append(
            {
                "word": word,
                "left_count": left_count,
                "right_count": right_count,
                "left_per_million": left_ppm,
                "right_per_million": right_ppm,
                "difference_per_million": right_ppm - left_ppm,
            }
        )
    return sorted(rows, key=lambda row: abs(row["difference_per_million"]), reverse=True)[:30]


def _push_outlier(
    heap: list[tuple[int, str, dict[str, Any]]], row: dict[str, Any], limit: int = 30
) -> None:
    item = (row["token_range"], row["prompt_id"], row)
    if len(heap) < limit:
        heapq.heappush(heap, item)
    elif item[:2] > heap[0][:2]:
        heapq.heapreplace(heap, item)


def analyze(export_dir: Path) -> dict[str, Any]:
    aggregate: dict[str, dict[str, Any]] = {
        config: {
            "rows": 0,
            "caps": 0,
            "token_counts": [],
            "word_counts_per_response": [],
            "character_counts": [],
            "line_counts": [],
            "word_unigrams": Counter(),
            "punctuation": Counter(),
        }
        for config in CONFIGS
    }
    pair_names = (
        (CONFIGS[0], CONFIGS[1]),
        (CONFIGS[0], CONFIGS[2]),
        (CONFIGS[1], CONFIGS[2]),
    )
    pairs: dict[str, dict[str, Any]] = {
        f"{left}__vs__{right}": {
            "token_delta_right_minus_left": [],
            "absolute_token_delta": [],
            "token_ratio_right_over_left": [],
            "word_set_jaccard": [],
            "cap_discordant": 0,
        }
        for left, right in pair_names
    }
    outliers: list[tuple[int, str, dict[str, Any]]] = []

    for split in SPLITS:
        with ExitStack() as stack:
            handles = [
                stack.enter_context(
                    (export_dir / config / f"{split}.jsonl").open(encoding="utf-8")
                )
                for config in CONFIGS
            ]
            for line_number, lines in enumerate(zip_longest(*handles), start=1):
                if any(line is None for line in lines):
                    raise ValueError(f"row-count mismatch in {split} at line {line_number}")
                rows = [json.loads(line) for line in lines]
                prompt_ids = {row.get("prompt_id") for row in rows}
                prompts = {row.get("prompt") for row in rows}
                if len(prompt_ids) != 1 or len(prompts) != 1:
                    raise ValueError(f"alignment mismatch in {split} at line {line_number}")
                by_config = dict(zip(CONFIGS, rows, strict=True))
                tokenized: dict[str, list[str]] = {}
                for config, row in by_config.items():
                    if row.get("dataset_config") != config or row.get("split") != split:
                        raise ValueError(
                            f"config/split mismatch in {split} at line {line_number}"
                        )
                    text = row["response_text"]
                    words = _words(text)
                    tokenized[config] = words
                    stats = aggregate[config]
                    stats["rows"] += 1
                    stats["caps"] += int(row["cap_truncated"])
                    stats["token_counts"].append(row["token_count"])
                    stats["word_counts_per_response"].append(len(words))
                    stats["character_counts"].append(len(text))
                    stats["line_counts"].append(text.count("\n") + 1)
                    stats["word_unigrams"].update(words)
                    stats["punctuation"].update(
                        character
                        for character in text
                        if not character.isalnum() and not character.isspace()
                    )

                for left, right in pair_names:
                    pair = pairs[f"{left}__vs__{right}"]
                    left_count = by_config[left]["token_count"]
                    right_count = by_config[right]["token_count"]
                    pair["token_delta_right_minus_left"].append(right_count - left_count)
                    pair["absolute_token_delta"].append(abs(right_count - left_count))
                    pair["token_ratio_right_over_left"].append(right_count / left_count)
                    left_set = set(tokenized[left])
                    right_set = set(tokenized[right])
                    union = left_set | right_set
                    pair["word_set_jaccard"].append(
                        len(left_set & right_set) / len(union) if union else 1.0
                    )
                    pair["cap_discordant"] += int(
                        by_config[left]["cap_truncated"]
                        != by_config[right]["cap_truncated"]
                    )

                token_counts = {
                    config: by_config[config]["token_count"] for config in CONFIGS
                }
                _push_outlier(
                    outliers,
                    {
                        "prompt_id": rows[0]["prompt_id"],
                        "split": split,
                        "prompt_excerpt": rows[0]["prompt"][:240],
                        "token_counts": token_counts,
                        "finish_reasons": {
                            config: by_config[config]["finish_reason"]
                            for config in CONFIGS
                        },
                        "token_range": max(token_counts.values()) - min(token_counts.values()),
                    },
                )

    aggregate_report = {}
    for config, stats in aggregate.items():
        punctuation_total = sum(stats["punctuation"].values())
        aggregate_report[config] = {
            "rows": stats["rows"],
            "cap_count": stats["caps"],
            "cap_rate": stats["caps"] / stats["rows"],
            "completion_tokens": _summary(stats["token_counts"]),
            "lexical_words_per_response": _summary(stats["word_counts_per_response"]),
            "characters_per_response": _summary(stats["character_counts"]),
            "lines_per_response": _summary(stats["line_counts"]),
            "lexical_word_total": sum(stats["word_unigrams"].values()),
            "lexical_vocabulary_size": len(stats["word_unigrams"]),
            "top_words": stats["word_unigrams"].most_common(30),
            "punctuation_total": punctuation_total,
            "punctuation_per_million": {
                mark: count * 1_000_000 / punctuation_total
                for mark, count in stats["punctuation"].most_common(30)
            },
        }

    pair_report = {}
    for pair_name, pair in pairs.items():
        pair_report[pair_name] = {
            "token_delta_right_minus_left": _summary(
                pair["token_delta_right_minus_left"]
            ),
            "absolute_token_delta": _summary(pair["absolute_token_delta"]),
            "token_ratio_right_over_left": _summary(
                pair["token_ratio_right_over_left"]
            ),
            "word_set_jaccard": _summary(pair["word_set_jaccard"]),
            "cap_discordant": pair["cap_discordant"],
        }

    distributions = {}
    for left, right in pair_names:
        left_counts = aggregate[left]["word_unigrams"]
        right_counts = aggregate[right]["word_unigrams"]
        js, tv = _js_and_tv(left_counts, right_counts)
        distributions[f"{left}__vs__{right}"] = {
            "jensen_shannon_divergence_bits": js,
            "total_variation_distance": tv,
            "largest_common_word_rate_differences": _rate_differences(
                left_counts, right_counts
            ),
        }

    return {
        "schema": "synthid-matched-lexical-audit/v1",
        "scope": {
            "conditions": ["matched"],
            "splits": list(SPLITS),
            "configs": list(CONFIGS),
            "word_pattern": WORD_RE.pattern,
        },
        "aggregate": aggregate_report,
        "paired": pair_report,
        "word_unigram_distributions": distributions,
        "largest_paired_token_range_outliers": [
            row for _, _, row in sorted(outliers, reverse=True)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.export_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "rows_per_config": {
                    config: report["aggregate"][config]["rows"]
                    for config in CONFIGS
                },
                "paired": report["paired"],
                "word_unigram_distributions": {
                    pair: {
                        "jensen_shannon_divergence_bits": values[
                            "jensen_shannon_divergence_bits"
                        ],
                        "total_variation_distance": values[
                            "total_variation_distance"
                        ],
                    }
                    for pair, values in report["word_unigram_distributions"].items()
                },
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
