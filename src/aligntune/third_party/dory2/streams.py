# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified from NVIDIA-NeMo/Automodel (nemo_automodel/components/models/dory2/streams.py and the DoryCache class of
# nemo_automodel/components/models/dory/model.py); see PATCH_NOTES.md.

"""Token-stream layout and generation cache of Dory2.

Every Dory2 layer works on a flat token stream ``[tokens, hidden]`` with sequence boundaries ``cu_seqlens``. This
module builds that stream from padded batches (one sequence per row, or document ids inside a row) and keeps the
per-loop generation cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer

__all__ = ["Dory2Cache"]


class Dory2Cache(DynamicCache):
    """Generation cache with one slot per layer execution: recurrent layers have one slot per loop.

    Slot ``layer_idx + loop * num_hidden_layers`` holds the keys and values of an attention layer (in the
    ``DynamicCache`` layers) or the convolution and recurrent states of a GDP layer. Rows are left-padded; the padded
    keys are masked with the attention mask that ``generate`` passes. Every loop keeps its own slots ("per_loop").
    """

    def __init__(self) -> None:
        """Create an empty cache; slots are filled on first use."""
        super().__init__()
        self.conv_states: dict[int, torch.Tensor] = {}
        self.recurrent_states: dict[int, torch.Tensor] = {}
        self.tokens = 0
        self.num_loops: int | None = None  # the loop count the states were built with

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append keys/values to slot ``layer_idx``, creating the missing slots.

        Args:
            key_states: New keys ``[batch, kv_heads, new_tokens, head_dim]``.
            value_states: New values, same shape as ``key_states``.
            layer_idx: Slot index, ``layer_idx + loop * num_hidden_layers`` of the block execution.
            *args: Forwarded unchanged to ``DynamicCache.update``.
            **kwargs: Forwarded unchanged to ``DynamicCache.update``.

        Returns:
            All cached keys and values of that slot, ``[batch, kv_heads, cached_tokens, head_dim]`` each.
        """
        while len(self.layers) <= layer_idx:
            self.layers.append(DynamicLayer())
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return the number of cached tokens per row (including left padding).

        Args:
            layer_idx: Unused; every slot holds the same tokens.

        Returns:
            The cached sequence length.
        """
        return self.tokens

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        """Reorder the rows of every slot for beam search: keys, values, convolution and recurrent states.

        Args:
            beam_idx: Int64 tensor of shape [rows]; the old row that each new row continues.
        """
        super().reorder_cache(beam_idx)
        for states in (self.conv_states, self.recurrent_states):
            for slot, state in states.items():
                states[slot] = state.index_select(0, beam_idx.to(state.device))


@dataclass
class _Generation:
    """State of a forward that reads or writes a :class:`Dory2Cache`.

    Attributes:
        cache: The cache.
        rows: Number of sequences (batch rows).
        incremental: Whether the cache already holds tokens of every row; each row then brings ``new_tokens``
            valid tokens that continue its cached sequence.
        new_tokens: Tokens per row in this forward.
        valid: Boolean tensor of shape [rows, new_tokens] marking the valid (non-padding) new tokens.
        key_mask: Boolean tensor of shape [rows, cached + new_tokens] marking the valid keys, for incremental
            forwards.
    """

    cache: Dory2Cache
    rows: int
    incremental: bool
    new_tokens: int
    valid: torch.Tensor
    key_mask: torch.Tensor | None = None


@dataclass
class _Stream:
    """Layout of the flat token stream of one forward, shared by every layer.

    Attributes:
        cu_seqlens: Int32 tensor of shape [sequences + 1]: the sequence boundaries over the tokens.
        max_seqlen: Longest sequence.
        generation: Cache state when generating, else None.
    """

    cu_seqlens: torch.Tensor
    max_seqlen: int
    generation: _Generation | None = None

    @cached_property
    def host_cu_seqlens(self) -> list[int]:
        """The boundaries as Python ints, read from the device once per forward instead of once per layer."""
        return self.cu_seqlens.tolist()


def _document_ids(
    attention_mask: torch.Tensor | None,
    packed_seq_ids: torch.Tensor | None,
    rows: int,
    new_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    """Document id of every new token (0 = padding, rows numbered independently).

    Args:
        attention_mask: Optional tensor of shape [rows, total_sequence]: 0/1 validity, or document ids.
        packed_seq_ids: Optional document ids of shape [rows, new_tokens] (preferred over ``attention_mask``).
        rows: Batch rows.
        new_tokens: Tokens per row in this forward; with a cache, the last ``new_tokens`` columns of
            ``attention_mask`` are the new ones.
        device: Device of the result when both masks are None.

    Returns:
        Int64 tensor of shape [rows, new_tokens].
    """
    if packed_seq_ids is not None:
        return packed_seq_ids.long()
    if attention_mask is None:
        return torch.ones(rows, new_tokens, dtype=torch.long, device=device)
    return attention_mask[:, -new_tokens:].long()


def _packed_ids_from_positions(
    position_ids: torch.Tensor | None, attention_mask: torch.Tensor | None, new_tokens: int
) -> torch.Tensor | None:
    """Document ids of a packed row, read from ``position_ids`` that restart at 0 for each document.

    Packed batches (TRL ``packing`` and ``padding_free``) join several examples into one row and mark the joins only
    by resetting the positions to 0. Ordinary batches and generation never restart inside a row (left padding is
    ``1`` before the first ``0``), so ``None`` is returned for them and ``attention_mask`` stays in charge.

    Args:
        position_ids: Optional tensor of shape [rows, new_tokens].
        attention_mask: Optional 0/1 validity of shape [rows, total_sequence]; its padding stays padding (id 0).
        new_tokens: Tokens per row in this forward.

    Returns:
        Int64 tensor of shape [rows, new_tokens] (1-based document ids, 0 = padding), or ``None``.
    """
    if position_ids is None or new_tokens < 2 or position_ids.shape[-1] != new_tokens:
        return None
    valid = torch.ones_like(position_ids, dtype=torch.bool)
    if attention_mask is not None:
        if bool((attention_mask > 1).any()):
            return None  # document ids given in the mask are explicit and win
        valid = attention_mask[:, -new_tokens:] > 0
    # A 0 restarts a document only when it follows a valid token (the first token of a left-padded row is not a restart).
    if not bool(((position_ids[:, 1:] == 0) & valid[:, 1:] & valid[:, :-1]).any()):
        return None
    return (position_ids == 0).long().cumsum(-1) * valid.long()


def _rows_stream(document_ids: torch.Tensor, generation: _Generation | None) -> _Stream:
    """Layout of the valid tokens of a [rows, sequence] batch, one sequence per document of every row.

    Args:
        document_ids: Int64 tensor of shape [rows, sequence] on the token device (0 = padding).
            Positive document IDs are local to each row. Boundaries occur where valid IDs change
            within a row, or between rows. This input is read-only.
        generation: Cache state when generating (then one sequence per row).

    Returns:
        The stream layout over the valid tokens, row after row.

    Raises:
        ValueError: When generating with a batch that is not one sequence per row.
    """
    valid = document_ids > 0
    flat_ids = document_ids[valid]
    row_of = torch.arange(document_ids.shape[0], device=document_ids.device).unsqueeze(1).expand_as(document_ids)
    flat_rows = row_of[valid]
    starts = torch.ones_like(flat_ids, dtype=torch.bool)
    if flat_ids.numel() > 1:
        starts[1:] = (flat_ids[1:] != flat_ids[:-1]) | (flat_rows[1:] != flat_rows[:-1])
    boundaries = torch.nonzero(starts).flatten().to(torch.int32)
    total = torch.tensor([flat_ids.numel()], dtype=torch.int32, device=document_ids.device)
    cu_seqlens = torch.cat([boundaries, total])
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    if generation is not None and lengths.numel() != generation.rows:
        raise ValueError("Dory2 generation takes one sequence per row (left padding, no document ids)")
    max_seqlen = int(lengths.max()) if lengths.numel() else 0
    return _Stream(cu_seqlens, max_seqlen, generation=generation)


def _scatter_rows(flat: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Place the valid tokens back into their rows, with zeros at the padding.

    Args:
        flat: Tensor of shape [valid_tokens, hidden].
        valid: Boolean tensor of shape [rows, sequence].

    Returns:
        Tensor of shape [rows, sequence, hidden].
    """
    output = flat.new_zeros(*valid.shape, flat.shape[-1])
    output[valid] = flat
    return output
