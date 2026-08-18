"""Strict configuration parsing for the vLLM SynthID processor."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_FIELDS = frozenset(
    {
        "ngram_len",
        "keys",
        "sampling_table_size",
        "sampling_table_seed",
        "context_history_size",
        "skip_first_ngram_calls",
        "temperature",
        "top_k",
        "top_p",
        "implementation",
    }
)


@dataclass(frozen=True, slots=True)
class SynthIDConfig:
    """One immutable SynthID and base-sampling configuration.

    ``temperature``, ``top_k``, and ``top_p`` live here because SynthID must be
    applied *after* all three. The corresponding vLLM SamplingParams fields
    must therefore be neutral.
    """

    ngram_len: int
    keys: tuple[int, ...]
    sampling_table_size: int = 2**16
    sampling_table_seed: int = 0
    context_history_size: int = 1024
    skip_first_ngram_calls: bool = False
    temperature: float = 0.6
    top_k: int = 20
    top_p: float = 0.95
    implementation: str = "sparse"

    def __post_init__(self) -> None:
        if not isinstance(self.ngram_len, int) or self.ngram_len < 2:
            raise ValueError("synthid.ngram_len must be an integer >= 2")
        if not self.keys or any(not isinstance(key, int) for key in self.keys):
            raise ValueError("synthid.keys must be a non-empty list of integers")
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("synthid.keys must be unique")
        if not isinstance(self.sampling_table_size, int) or not (
            1 <= self.sampling_table_size <= 2**24
        ):
            raise ValueError("synthid.sampling_table_size must be in [1, 2**24]")
        if not isinstance(self.sampling_table_seed, int):
            raise ValueError("synthid.sampling_table_seed must be an integer")
        if (
            not isinstance(self.context_history_size, int)
            or self.context_history_size < 1
        ):
            raise ValueError("synthid.context_history_size must be >= 1")
        if not isinstance(self.skip_first_ngram_calls, bool):
            raise ValueError("synthid.skip_first_ngram_calls must be boolean")
        if not isinstance(self.temperature, (float, int)) or self.temperature <= 0:
            raise ValueError("synthid.temperature must be > 0")
        if not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError(
                "synthid.top_k must be >= 1; sparse mode requires finite top-k"
            )
        if not isinstance(self.top_p, (float, int)) or not 0 < self.top_p <= 1:
            raise ValueError("synthid.top_p must be in (0, 1]")
        if self.implementation not in {
            "sparse",
            "sparse_fast",
            "sparse_support",
            "base_filter",
            "dense",
        }:
            raise ValueError(
                "synthid.implementation must be 'sparse', 'sparse_fast', "
                "'sparse_support', 'base_filter', or 'dense'"
            )

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> SynthIDConfig:
        unknown = set(value) - _FIELDS
        if unknown:
            raise ValueError(f"unknown synthid fields: {sorted(unknown)}")
        if "ngram_len" not in value or "keys" not in value:
            raise ValueError("synthid requires ngram_len and keys")
        parsed = dict(value)
        keys = parsed.get("keys")
        if isinstance(keys, list):
            parsed["keys"] = tuple(keys)
        elif not isinstance(keys, tuple):
            raise ValueError("synthid.keys must be a list of integers")
        return cls(**parsed)
