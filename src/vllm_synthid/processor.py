"""vLLM V1 batch-level SynthID Text logits processor."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from vllm import SamplingParams
from vllm.v1.sample.logits_processor import (
    BatchUpdate,
    LogitsProcessor,
    MoveDirectionality,
)

from .config import SynthIDConfig
from .core import (
    SynthIDState,
    make_sampling_table,
    process_base_filter,
    process_dense,
    process_sparse,
    process_sparse_fast,
    process_sparse_support,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def _config_from_params(params: SamplingParams) -> SynthIDConfig | None:
    extra_args = params.extra_args
    if not extra_args or "synthid" not in extra_args:
        return None
    value: Any = extra_args["synthid"]
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("vllm_xargs.synthid is not valid JSON") from error
    if not isinstance(value, Mapping):
        raise ValueError("vllm_xargs.synthid must encode an object")
    return SynthIDConfig.from_mapping(value)


class VLLMSynthIDLogitsProcessor(LogitsProcessor):
    """Sparse SynthID processor for continuously batched vLLM requests.

    The processor owns base temperature/top-k/top-p so that the operation
    order matches Transformers:

        raw logits -> temperature -> top-k -> top-p -> SynthID -> sample

    vLLM's corresponding built-ins must be neutral. Non-neutral penalties are
    rejected because vLLM applies them after non-argmax-invariant processors,
    which would otherwise silently change the intended order.
    """

    @classmethod
    def validate_params(cls, params: SamplingParams) -> None:
        config = _config_from_params(params)
        if config is None:
            return
        errors: list[str] = []
        if params.temperature != 1.0:
            errors.append("temperature=1.0")
        if params.top_k not in (0, -1):
            errors.append("top_k=0")
        if params.top_p != 1.0:
            errors.append("top_p=1.0")
        if params.min_p != 0.0:
            errors.append("min_p=0.0")
        if params.presence_penalty != 0.0:
            errors.append("presence_penalty=0.0")
        if params.frequency_penalty != 0.0:
            errors.append("frequency_penalty=0.0")
        if params.repetition_penalty != 1.0:
            errors.append("repetition_penalty=1.0")
        if errors:
            joined = ", ".join(errors)
            raise ValueError(
                "SynthID owns sampling order; set neutral vLLM fields: " + joined
            )

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        is_pin_memory: bool,
    ) -> None:
        del is_pin_memory
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        if getattr(scheduler_config, "async_scheduling", False):
            raise ValueError(
                "SynthID requires current generated token IDs; start vLLM with "
                "--no-async-scheduling"
            )
        self.device = torch.device(device)
        self.states: dict[int, SynthIDState] = {}
        self._keys: dict[SynthIDConfig, torch.Tensor] = {}
        self._tables: dict[SynthIDConfig, torch.Tensor] = {}
        self._debug_state_path = os.environ.get("VLLM_SYNTHID_DEBUG_STATE_PATH")

    def is_argmax_invariant(self) -> bool:
        # SynthID may change the argmax. This also places the processor before
        # vLLM's temperature/top-k/top-p stage, which is why those are neutral.
        return False

    @staticmethod
    def _new_state(
        params: SamplingParams, output_ids: list[int]
    ) -> SynthIDState | None:
        config = _config_from_params(params)
        return None if config is None else SynthIDState(config, output_ids)

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        if batch_update is not None:
            # vLLM's persistent-batch contract requires this exact order.
            for index in batch_update.removed:
                self.states.pop(index, None)

            for index, params, _prompt_ids, output_ids in batch_update.added:
                self.validate_params(params)
                state = self._new_state(params, output_ids)
                if state is None:
                    self.states.pop(index, None)
                else:
                    self.states[index] = state

            for source, destination, direction in batch_update.moved:
                source_state = self.states.pop(source, None)
                destination_state = self.states.pop(destination, None)
                if source_state is not None:
                    self.states[destination] = source_state
                if (
                    direction == MoveDirectionality.SWAP
                    and destination_state is not None
                ):
                    self.states[source] = destination_state

        # The output ID lists are live references. This call consumes any
        # tokens appended since the previous engine step even when the batch
        # makeup itself did not change and batch_update is None.
        for state in self.states.values():
            state.sync()

        # Opt-in diagnostic trace for validating the live vLLM batch contract.
        # It deliberately excludes key material and is disabled in normal runs.
        if self._debug_state_path:
            with open(self._debug_state_path, "a", encoding="utf-8") as handle:
                for row, state in sorted(self.states.items()):
                    handle.write(
                        json.dumps(
                            {
                                "row": row,
                                "implementation": state.config.implementation,
                                "raw_output_len": len(state.output_ids),
                                "effective_output_len": state._effective_output_len(),
                                "context": state.context,
                                "num_calls": state.num_calls,
                                "repeated": state.repeated,
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )

    def _material(self, config: SynthIDConfig) -> tuple[torch.Tensor, torch.Tensor]:
        keys = self._keys.get(config)
        if keys is None:
            keys = torch.tensor(config.keys, dtype=torch.long, device=self.device)
            self._keys[config] = keys
        table = self._tables.get(config)
        if table is None:
            table = make_sampling_table(config, self.device)
            self._tables[config] = table
        return keys, table

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.states:
            return logits

        groups: dict[SynthIDConfig, list[tuple[int, SynthIDState]]] = defaultdict(list)
        for row, state in self.states.items():
            groups[state.config].append((row, state))

        for config, entries in groups.items():
            rows = torch.tensor(
                [row for row, _ in entries],
                dtype=torch.long,
                device=logits.device,
            )
            contexts = torch.tensor(
                [state.context for _, state in entries],
                dtype=torch.long,
                device=logits.device,
            )
            bypass = torch.tensor(
                [state.bypass_watermark for _, state in entries],
                dtype=torch.bool,
                device=logits.device,
            )
            selected = logits.index_select(0, rows)
            if config.implementation == "base_filter":
                selected = process_base_filter(selected, config)
            else:
                keys, table = self._material(config)
                if config.implementation == "dense":
                    selected = process_dense(
                        selected, contexts, bypass, config, keys, table
                    )
                elif config.implementation == "sparse_fast":
                    selected = process_sparse_fast(
                        selected, contexts, bypass, config, keys, table
                    )
                elif config.implementation == "sparse_support":
                    selected = process_sparse_support(
                        selected, contexts, bypass, config, keys, table
                    )
                else:
                    selected = process_sparse(
                        selected, contexts, bypass, config, keys, table
                    )
            logits.index_copy_(0, rows, selected)
        return logits


__all__ = ["VLLMSynthIDLogitsProcessor"]
