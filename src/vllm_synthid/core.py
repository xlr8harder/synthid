"""HF-compatible SynthID math and per-request state.

The sparse path only hashes finite top-k candidates. This is distributionally
equivalent to Hugging Face's dense implementation after temperature, top-k,
and top-p, except at an exact top-k boundary tie. Boundary ties automatically
fall back to the dense implementation.

The explicitly named ``sparse_fast`` path omits that fallback. It avoids a
per-token device-to-host synchronization and is therefore suitable only after
measuring exact top-k ties on the target model and precision.
"""

from __future__ import annotations

import hashlib
import sys
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from .config import SynthIDConfig

_HASH_MULTIPLIER = 6364136223846793005
_HASH_INCREMENT = 1
_UINT64_MASK = (1 << 64) - 1
_INT64_SIGN = 1 << 63


def sampling_table_bytes(table: torch.Tensor) -> bytes:
    """Return the canonical little-endian int64 representation of a table."""

    if sys.byteorder != "little":
        raise RuntimeError("sampling-table serialization requires a little-endian host")
    normalized = table.detach().to(device="cpu", dtype=torch.int64).contiguous()
    return normalized.numpy().tobytes()


def sampling_table_sha256(table: torch.Tensor) -> str:
    """Hash the canonical representation used in detector bundles."""

    return hashlib.sha256(sampling_table_bytes(table)).hexdigest()


def load_sampling_table(
    path: str,
    *,
    size: int,
    device: torch.device,
    expected_sha256: str | None = None,
) -> torch.Tensor:
    """Load and validate a frozen SynthID table on any torch device."""

    if sys.byteorder != "little":
        raise RuntimeError("sampling-table loading requires a little-endian host")
    with open(path, "rb") as handle:
        payload = handle.read()
    if len(payload) != size * 8:
        raise ValueError(
            f"sampling table has {len(payload)} bytes; expected {size * 8}"
        )
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f"sampling-table SHA-256 mismatch: {actual_sha256} != {expected_sha256}"
        )
    # bytearray provides writable storage and avoids torch's non-writable-buffer
    # warning. Clone detaches the tensor from that temporary storage.
    table = torch.frombuffer(bytearray(payload), dtype=torch.int64).clone()
    if not torch.logical_or(table == 0, table == 1).all().item():
        raise ValueError("sampling table contains values other than 0 and 1")
    return table.to(device)


def _to_int64(value: int) -> int:
    value &= _UINT64_MASK
    return value - (1 << 64) if value >= _INT64_SIGN else value


def accumulate_hash_python(current_hash: int, data: Sequence[int]) -> int:
    """Match overflowing ``torch.int64`` arithmetic used by Transformers."""

    result = current_hash
    for item in data:
        result = _to_int64((result + int(item)) * _HASH_MULTIPLIER + _HASH_INCREMENT)
    return result


@dataclass(slots=True)
class SynthIDState:
    """Incremental state matching one HF processor generation sequence.

    HF initializes the first generation call with an all-zero context and then
    shifts generated tokens into it. Prompt tokens are deliberately not used.
    ``output_ids`` is retained by reference because vLLM updates that list.
    vLLM may expose one or more trailing negative placeholder IDs while a
    sampling slot is being prepared; placeholders are not generated tokens.
    """

    config: SynthIDConfig
    output_ids: list[int]
    context: tuple[int, ...] = field(init=False)
    repeated: bool = field(init=False, default=False)
    num_calls: int = field(init=False, default=0)
    _history: deque[int] = field(init=False)
    _processed_output_len: int = field(init=False, default=-1)

    def __post_init__(self) -> None:
        self._history = deque(
            [0] * self.config.context_history_size,
            maxlen=self.config.context_history_size,
        )
        self.context = (0,) * (self.config.ngram_len - 1)
        self.sync()

    def _context_at(self, output_len: int) -> tuple[int, ...]:
        width = self.config.ngram_len - 1
        suffix = tuple(self.output_ids[max(0, output_len - width) : output_len])
        return (0,) * (width - len(suffix)) + suffix

    def _effective_output_len(self) -> int:
        output_len = len(self.output_ids)
        while output_len and self.output_ids[output_len - 1] < 0:
            output_len -= 1
        return output_len

    def _record_call(self, output_len: int) -> None:
        self.context = self._context_at(output_len)
        self.num_calls = output_len + 1
        if (
            self.config.skip_first_ngram_calls
            and self.num_calls < self.config.ngram_len
        ):
            # HF returns before computing or recording a context on these
            # calls. Recording it would change later repetition behavior.
            self.repeated = False
            return
        context_hash = accumulate_hash_python(1, self.context)
        self.repeated = context_hash in self._history
        self._history.appendleft(context_hash)

    def sync(self) -> None:
        """Consume newly appended output IDs, including a resumed sequence."""

        current_len = self._effective_output_len()
        if current_len < self._processed_output_len:
            self._history = deque(
                [0] * self.config.context_history_size,
                maxlen=self.config.context_history_size,
            )
            self._processed_output_len = -1
        for output_len in range(self._processed_output_len + 1, current_len + 1):
            self._record_call(output_len)
        self._processed_output_len = current_len

    @property
    def bypass_watermark(self) -> bool:
        return self.repeated or (
            self.config.skip_first_ngram_calls
            and self.num_calls < self.config.ngram_len
        )


def make_sampling_table(config: SynthIDConfig, device: torch.device) -> torch.Tensor:
    """Construct the same device-specific random table as Transformers."""

    generator = torch.Generator(device=device).manual_seed(config.sampling_table_seed)
    return torch.randint(
        low=0,
        high=2,
        size=(config.sampling_table_size,),
        generator=generator,
        device=device,
    )


def _accumulate_hash_tensor(
    current_hash: torch.Tensor, data: torch.Tensor
) -> torch.Tensor:
    for index in range(data.shape[-1]):
        current_hash = torch.add(current_hash, data[..., index])
        current_hash = torch.mul(current_hash, _HASH_MULTIPLIER)
        current_hash = torch.add(current_hash, _HASH_INCREMENT)
    return current_hash


def _candidate_g_values(
    contexts: torch.Tensor,
    candidate_ids: torch.Tensor,
    keys: torch.Tensor,
    sampling_table: torch.Tensor,
) -> torch.Tensor:
    """Return g values shaped ``[batch, candidates, depth]``."""

    batch_size, num_candidates = candidate_ids.shape
    context_hash = _accumulate_hash_tensor(
        torch.ones(batch_size, dtype=torch.long, device=contexts.device),
        contexts,
    )
    token_hash = context_hash[:, None].expand(-1, num_candidates)
    token_hash = _accumulate_hash_tensor(token_hash, candidate_ids[..., None])
    keyed_hash = token_hash[..., None].expand(-1, -1, keys.shape[0])
    keyed_hash = _accumulate_hash_tensor(keyed_hash, keys[None, None, :, None])
    return sampling_table[keyed_hash.remainder(sampling_table.shape[0])]


def _apply_synthid_probs(
    candidate_scores: torch.Tensor, g_values: torch.Tensor
) -> torch.Tensor:
    probs = torch.softmax(candidate_scores, dim=-1)
    for depth in range(g_values.shape[-1]):
        g_at_depth = g_values[..., depth]
        g_mass = (g_at_depth * probs).sum(dim=-1, keepdim=True)
        probs = probs * (1 + g_at_depth - g_mass)
    log_probs = torch.log(probs)
    return torch.where(
        torch.isfinite(log_probs),
        log_probs,
        torch.finfo(log_probs.dtype).min,
    )


def _top_p_filter(scores: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return scores
    sorted_logits, sorted_indices = torch.sort(scores, descending=False)
    cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    sorted_remove = cumulative_probs <= (1 - top_p)
    sorted_remove[..., -1:] = False
    remove = sorted_remove.scatter(1, sorted_indices, sorted_remove)
    return scores.masked_fill(remove, -float("inf"))


def _dense_base_filter(scores: torch.Tensor, config: SynthIDConfig) -> torch.Tensor:
    scores = scores / config.temperature
    top_k = min(config.top_k, scores.shape[-1])
    threshold = torch.topk(scores, top_k, dim=-1).values[..., -1, None]
    scores = scores.masked_fill(scores < threshold, -float("inf"))
    return _top_p_filter(scores, config.top_p)


def process_base_filter(scores: torch.Tensor, config: SynthIDConfig) -> torch.Tensor:
    """Apply only the HF temperature/top-k/top-p pipeline."""

    return _dense_base_filter(scores, config)


def process_dense(
    scores: torch.Tensor,
    contexts: torch.Tensor,
    bypass: torch.Tensor,
    config: SynthIDConfig,
    keys: torch.Tensor,
    sampling_table: torch.Tensor,
) -> torch.Tensor:
    """Dense reference path matching the HF processing sequence."""

    filtered = _dense_base_filter(scores, config)
    vocab_ids = torch.arange(scores.shape[-1], device=scores.device)[None, :]
    vocab_ids = vocab_ids.expand(scores.shape[0], -1)
    g_values = _candidate_g_values(contexts, vocab_ids, keys, sampling_table)
    watermarked = _apply_synthid_probs(filtered, g_values)
    return torch.where(bypass[:, None], filtered, watermarked)


def process_sparse(
    scores: torch.Tensor,
    contexts: torch.Tensor,
    bypass: torch.Tensor,
    config: SynthIDConfig,
    keys: torch.Tensor,
    sampling_table: torch.Tensor,
) -> torch.Tensor:
    """Candidate-only path for finite top-k sampling.

    Temperature need only be applied to selected values because positive
    scalar division cannot change top-k membership. HF's threshold-based
    top-k can retain more than k tokens on a boundary tie, so any such row is
    delegated to ``process_dense``.
    """

    vocab_size = scores.shape[-1]
    if config.top_k >= vocab_size:
        return process_dense(scores, contexts, bypass, config, keys, sampling_table)

    top_values_plus, top_ids_plus = torch.topk(
        scores,
        k=config.top_k + 1,
        dim=-1,
        largest=True,
        sorted=True,
    )
    boundary_tie = (
        top_values_plus[:, config.top_k - 1] == top_values_plus[:, config.top_k]
    )
    # Ties within the retained set can make top-p token identity backend-sort
    # dependent. Preserve HF behavior for those rare rows too.
    internal_tie = (
        top_values_plus[:, : config.top_k - 1] == top_values_plus[:, 1 : config.top_k]
    ).any(dim=1)
    dense_rows = boundary_tie | internal_tie

    candidate_scores = top_values_plus[:, : config.top_k] / config.temperature
    candidate_ids = top_ids_plus[:, : config.top_k]
    candidate_scores = _top_p_filter(candidate_scores, config.top_p)
    g_values = _candidate_g_values(contexts, candidate_ids, keys, sampling_table)
    watermarked = _apply_synthid_probs(candidate_scores, g_values)
    candidate_output = torch.where(bypass[:, None], candidate_scores, watermarked)

    # HF converts zero-probability logits to finfo.min only when the watermark
    # is active; bypassed rows retain the base filter's -inf values.
    fill_values = torch.where(
        bypass,
        torch.tensor(-float("inf"), dtype=scores.dtype, device=scores.device),
        torch.tensor(
            torch.finfo(scores.dtype).min, dtype=scores.dtype, device=scores.device
        ),
    )
    output = fill_values[:, None].expand_as(scores).clone()
    output.scatter_(1, candidate_ids, candidate_output)

    if dense_rows.any():
        row_ids = dense_rows.nonzero(as_tuple=False).squeeze(1)
        dense_output = process_dense(
            scores.index_select(0, row_ids),
            contexts.index_select(0, row_ids),
            bypass.index_select(0, row_ids),
            config,
            keys,
            sampling_table,
        )
        output.index_copy_(0, row_ids, dense_output)
    return output


def process_sparse_fast(
    scores: torch.Tensor,
    contexts: torch.Tensor,
    bypass: torch.Tensor,
    config: SynthIDConfig,
    keys: torch.Tensor,
    sampling_table: torch.Tensor,
) -> torch.Tensor:
    """Candidate-only path without the strict tie fallback.

    Unlike :func:`process_sparse`, this function never converts a CUDA tensor
    to a Python boolean. Avoiding that implicit synchronization is important
    for an asynchronous decoding engine. For rows without an exact tie among
    the top-k logits, the resulting distribution is the same as the strict
    sparse path (up to floating-point reduction order).
    """

    vocab_size = scores.shape[-1]
    if config.top_k >= vocab_size:
        return process_dense(scores, contexts, bypass, config, keys, sampling_table)

    candidate_scores, candidate_ids = torch.topk(
        scores,
        k=config.top_k,
        dim=-1,
        largest=True,
        sorted=True,
    )
    candidate_scores = candidate_scores / config.temperature
    candidate_scores = _top_p_filter(candidate_scores, config.top_p)
    g_values = _candidate_g_values(contexts, candidate_ids, keys, sampling_table)
    watermarked = _apply_synthid_probs(candidate_scores, g_values)
    candidate_output = torch.where(bypass[:, None], candidate_scores, watermarked)

    fill_values = torch.where(
        bypass,
        torch.tensor(-float("inf"), dtype=scores.dtype, device=scores.device),
        torch.tensor(
            torch.finfo(scores.dtype).min, dtype=scores.dtype, device=scores.device
        ),
    )
    output = fill_values[:, None].expand_as(scores).clone()
    output.scatter_(1, candidate_ids, candidate_output)
    return output


def process_sparse_support(
    scores: torch.Tensor,
    contexts: torch.Tensor,
    bypass: torch.Tensor,
    config: SynthIDConfig,
    keys: torch.Tensor,
    sampling_table: torch.Tensor,
) -> torch.Tensor:
    """Exact full-vocabulary filtering followed by fixed-capacity hashing.

    This preserves HF's top-k tie expansion and top-p tie ordering by running
    those filters on the full vocabulary. Only the resulting finite support is
    passed through the costly depth-wise SynthID hashes. The fixed capacity is
    deliberately at least four times ``top_k``; its adequacy must also be
    audited on target-model logits before an experimental run.
    """

    filtered = _dense_base_filter(scores, config)
    capacity = min(scores.shape[-1], max(64, 4 * config.top_k))
    candidate_scores, candidate_ids = torch.topk(
        filtered,
        k=capacity,
        dim=-1,
        largest=True,
        sorted=True,
    )
    g_values = _candidate_g_values(contexts, candidate_ids, keys, sampling_table)
    watermarked = _apply_synthid_probs(candidate_scores, g_values)
    candidate_output = torch.where(bypass[:, None], candidate_scores, watermarked)

    fill_values = torch.where(
        bypass,
        torch.tensor(-float("inf"), dtype=scores.dtype, device=scores.device),
        torch.tensor(
            torch.finfo(scores.dtype).min, dtype=scores.dtype, device=scores.device
        ),
    )
    output = fill_values[:, None].expand_as(scores).clone()
    output.scatter_(1, candidate_ids, candidate_output)
    return output
