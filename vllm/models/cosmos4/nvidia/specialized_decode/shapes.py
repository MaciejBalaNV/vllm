# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check vLLM's physical decode shape and KV views before selecting the fast path."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    import torch


class LayerInputs(NamedTuple):
    """Views into existing storage for one layer, in K1 argument order."""

    positions: torch.Tensor
    cache: torch.Tensor
    block_table: torch.Tensor
    lengths: torch.Tensor
    slots: torch.Tensor


class PackedInputs(NamedTuple):
    """One physical query tile with changing request boundaries on the GPU."""

    positions: torch.Tensor
    cache: torch.Tensor
    block_table: torch.Tensor
    lengths: torch.Tensor
    slots: torch.Tensor
    offsets: torch.Tensor


DecodePlan = tuple[tuple[int, int], list[LayerInputs | PackedInputs]]
SHAPES = frozenset(
    {
        (1, 1),
        (1, 6),
        (1, 8),
        (2, 8),
        (1, 9),
        (2, 9),
        (4, 9),
        (4, 1),
        (8, 1),
        (16, 1),
        (32, 1),
        (64, 1),
        (4, 8),
        (8, 8),
    }
)
# Physical scratch keys only. Packed queries always fit in a single dense
# tile, so no request can cross a launch boundary while a graph is replaying.
PACKED_SHAPES = {
    4: (4, 1),
    8: (1, 8),
    9: (1, 9),
    16: (2, 8),
    18: (2, 9),
    32: (4, 8),
    36: (4, 9),
}
FP8_KV_DTYPES = ("fp8", "fp8_e4m3")
_DECODE_ROWS = frozenset(batch * q for batch, q in SHAPES)


class DecodeContext(NamedTuple):
    """The subset of a layer's forward context used by the K1 launcher."""

    cache: torch.Tensor
    slots: torch.Tensor
    block_tables: torch.Tensor
    seq_lens: torch.Tensor
    order: tuple[int, ...]
    kv_dtype: str
    q_dtype: torch.dtype
    batch: int
    width: int
    rows: int
    offsets: torch.Tensor | None = None

    @classmethod
    def from_attention(
        cls, meta: Any, attn: Any, cache: torch.Tensor, slots: torch.Tensor | None
    ) -> DecodeContext | None:
        from vllm.v1.attention.backends.flashinfer import (
            FlashInferMetadata,
            FlashInferTrtllmAPIDecode,
        )

        if (
            not isinstance(meta, FlashInferMetadata)
            or not isinstance(meta.decode, FlashInferTrtllmAPIDecode)
            or meta.num_prefills != 0
            or not meta.causal
            or meta.decode.mask is not None
            or meta.decode.dcp_query_start_loc is not None
            or slots is None
        ):
            return None
        return cls(
            cache,
            slots,
            meta.decode.block_tables,
            meta.decode.seq_lens,
            meta.kv_cache_layout.layer_view_order,
            attn.kv_cache_dtype,
            meta.q_data_type_decode,
            meta.num_decodes,
            meta.decode.q_len_per_req,
            meta.num_decode_tokens,
            meta.decode.q_cu_seq_lens,
        )


def decode_shape(context: DecodeContext, rows: int) -> tuple[int, int] | None:
    """Return the storage shape for a supported causal FlashInfer decode."""
    batch, q, offsets = context.batch, context.width, context.offsets
    if context.rows != rows or not isinstance(batch, int) or not isinstance(q, int):
        return None
    if offsets is not None:
        if (
            not 1 <= batch <= 8
            or not 1 <= q <= 9
            or getattr(offsets, "shape", None) != (batch + 1,)
        ):
            return None
        return PACKED_SHAPES.get(rows)
    if (batch, q) not in SHAPES or batch * q != rows:
        return None
    return batch, q


def plan_decode(
    positions: torch.Tensor, contexts: Iterable[DecodeContext | None]
) -> DecodePlan | None:
    """Validate all layer groups without reading device values or moving KV data."""
    import torch

    if positions.dtype != torch.int64:
        return None
    if positions.ndim == 1:
        # Single-token text uses the original 16-byte-aligned DLPack view.
        if not positions.is_contiguous() or (
            positions.numel() == 1 and positions.data_ptr() % 16
        ):
            return None
    elif positions.ndim != 2 or positions.shape[0] != 3:
        return None
    # vLLM slices [3, max_tokens + 1] along the last axis. Keep the original pitch.
    rows = positions.shape[-1]
    if rows not in _DECODE_ROWS:
        return None
    inputs: list[LayerInputs | PackedInputs] = []
    shape = None
    for context in contexts:
        if context is None:
            return None
        kv, slot = context.cache, context.slots
        current = decode_shape(context, rows)
        if current is None or (shape is not None and shape != current):
            return None
        shape = current
        order = context.order
        if order is None or sorted(order) != [0, 1, 2, 3] or kv is None or kv.ndim != 4:
            return None
        # FlashInfer stores E4M3 as raw bytes. Other formats also use
        # uint8, so require the layer's logical cache type as well.
        if context.kv_dtype in FP8_KV_DTYPES:
            # Respect FlashInfer's BF16-Q override by sending that case to vLLM.
            if context.q_dtype != torch.float8_e4m3fn:
                return None
            if kv.dtype not in (torch.uint8, torch.float8_e4m3fn):
                return None
            kv = kv.view(torch.uint8)
        elif kv.dtype != torch.bfloat16:
            return None
        cache = kv.permute(*order)
        blocks, heads, page, width = cache.shape
        if (
            heads != 1
            or width != 256
            or blocks == 0
            or page not in (16, 32, 64, 128, 256, 512, 1024)
            or cache.stride()[2:] != (256, 1)
            or cache.stride(0) < page * 256
            or cache.stride(0) * cache.element_size() % 16
        ):
            return None
        table = context.block_tables
        lengths = context.seq_lens
        offsets = context.offsets
        batch = context.batch
        if offsets is not None and (
            offsets.dtype != torch.int32
            or not offsets.is_contiguous()
            or offsets.device != positions.device
        ):
            return None
        if (
            lengths is None
            or lengths.dtype != torch.int32
            or lengths.shape != (batch,)
            or not lengths.is_contiguous()
            or table.ndim != 2
            or table.shape[0] != batch
            or table.dtype != torch.int32
            or table.shape[1] == 0
            or table.stride(1) != 1
            or table.stride(0) < table.shape[1]
            or slot is None
            or slot.ndim != 1
            or slot.numel() < rows
            or slot.dtype != torch.int64
            or not slot.is_contiguous()
        ):
            return None
        if any(t.device != positions.device for t in (cache, table, lengths, slot)):
            return None
        # K1 loads 16-byte vectors for either cache format. The single-token launcher
        # also assumes this alignment for its page table, lengths and slots.
        aligned = (cache, table, lengths, slot) if rows == 1 else (cache,)
        if any(t.data_ptr() % 16 for t in aligned):
            return None
        # Preserve the physical page stride, including pages interleaved across layers.
        if inputs and (
            isinstance(inputs[0], PackedInputs) != (offsets is not None)
            or inputs[0].lengths.shape != lengths.shape
        ):
            return None
        args = positions, cache.view(blocks, page, 2, 128), table, lengths, slot[:rows]
        inputs.append(
            LayerInputs(*args) if offsets is None else PackedInputs(*args, offsets)
        )
    return (shape, inputs) if shape is not None else None
