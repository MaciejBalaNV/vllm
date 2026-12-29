# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launchers for TP decode tiles. The M=1 implementation stays separate."""

from typing import Any, cast

import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import from_dlpack, make_fake_stream

from vllm.models.cosmos4.nvidia.specialized_decode.kernels.batch_attention import (
    PARTIALS,
    WORDS,
    batch_qkv,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.batch_experts import (
    FLAGS,
    GRID,
    MAX_GROUPS,
    UNIT,
    batch_experts,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.batch_front import (
    batch_front,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.batch_tail import (
    SHARED_RMS_MIN_ROWS,
    batch_tail,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.front import WORDS as SCRATCH
from vllm.models.cosmos4.nvidia.specialized_decode.launch import (
    BF16,
    I32,
    FrontOutputs,
    alloc,
    compile_kernel,
    front_outputs,
    kv_view,
    stream,
    tensors,
)
from vllm.models.cosmos4.nvidia.specialized_decode.layout import (
    EMPTY,
    Mailbox,
    MailboxLayout,
    slice_buffer,
)
from vllm.models.cosmos4.nvidia.specialized_decode.shapes import (
    LayerInputs,
    PackedInputs,
)
from vllm.models.cosmos4.nvidia.specialized_decode.weights import (
    AttentionWeights,
    LayerWeights,
)


class BatchAttention:
    def __init__(
        self, layer: AttentionWeights, rows: int, q: int, compiled: dict[Any, Any]
    ) -> None:
        self.layer, self.rows, self.q, self.compiled = layer, rows, q, compiled
        self.scales = tuple(Float32(s) for s in layer.qkv_scales)
        self.w = layer.folded_weight
        # Wide attention merges within each cluster, so only small full
        # attention needs space for a second softmax reduction in GMEM.
        partials = PARTIALS if rows <= 8 and not layer.sliding else 0
        self.mail = alloc(2 * rows * (WORDS + partials), dtype=I32).fill_(EMPTY)
        self.epochs = alloc(128, dtype=I32).zero_()
        self.out = alloc(rows, layer.qkv.shape[0] - 256)

    def __call__(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        cache: torch.Tensor,
        table: torch.Tensor,
        length: torch.Tensor,
        slot: torch.Tensor,
        offsets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        a = self.layer
        page = cache.shape[1]
        kv = kv_view(cache)
        assert pos.shape in ((self.rows,), (3, self.rows)) and slot.numel() == self.rows
        assert offsets is not None or self.rows == length.numel() * self.q
        assert (
            pos.dtype == slot.dtype == torch.int64
            and table.dtype == length.dtype == I32
        )
        assert table.stride(1) == 1 and table.shape[0] == length.numel()
        size = (table.shape[0] - 1) * table.stride(0) + table.shape[1]
        args = tensors(self.w, x, a.qg, a.kg, a.freq)
        # Request slices can start at an odd length or table offset.
        args += [
            from_dlpack(
                t.detach(),
                assumed_align=16
                if t.dtype in (BF16, torch.uint8)
                else t.element_size(),
            )
            for t in (pos, kv, table.as_strided((size,), (1,)), length, slot)
        ]
        args.append(
            None if offsets is None else from_dlpack(offsets.detach(), assumed_align=4)
        )
        args += tensors(a.sinks, self.mail, self.epochs, self.out.view(-1))
        args.append(self.scales if cache.dtype == torch.uint8 else None)
        section = a.mrope_section if pos.ndim == 2 else None
        # Packed K1 handles up to eight proposals per request and cannot pair
        # neighboring queries across a dynamic boundary. Its offset count is static.
        width = 9 if offsets is not None else self.q
        params = (
            page,
            cache.stride(0),
            table.stride(0),
            a.sliding,
            self.rows,
            width,
            section,
        )
        # The TMA descriptor bakes in the KV extent. vLLM can replace a small
        # profiling cache with a larger serving cache that has the same strides.
        # The flattened table extent includes gaps between request rows.
        key = (
            self.w.shape[0],
            cache.dtype,
            kv.numel(),
            size,
            pos.stride(),
            None if offsets is None else offsets.numel(),
            *params,
        )
        if key not in self.compiled:
            self.compiled[key] = compile_kernel(
                batch_qkv, *args, make_fake_stream(), *params
            )
        self.compiled[key](*args, stream())
        return self.out


class BatchFront:
    def __init__(
        self,
        rank: int,
        buffer: Mailbox,
        weights: tuple[torch.Tensor, ...],
        rows: int,
        compiled: dict[Any, Any],
        case: FrontOutputs | None = None,
    ) -> None:
        self.rank, self.rows, self.compiled = rank, rows, compiled
        self.ow, self.fw, self.gamma, self.bias = weights
        self.inbox, self.mc, self.handle = buffer
        tp = 8192 // self.ow.shape[1]
        assert self.inbox.numel() >= rows * MailboxLayout(tp).inbox
        self.epochs = alloc(128, dtype=I32).zero_()
        # The first two banks hold routing and shared-expert values.
        # Larger tiles append two packed BF16 inputs for the projection CTAs.
        words = rows * 2 * SCRATCH
        normalized = rows * 2 * 2048 if rows >= 16 else 0
        self.workspace = alloc(words + normalized, dtype=I32)
        if normalized:
            self.workspace[words:].fill_(EMPTY)
        self.scratch = self.workspace[:words].fill_(-1)
        self.post = alloc(rows, 4096)
        self.case = case or front_outputs(rows, tp=tp)

    def __call__(
        self, a: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, FrontOutputs]:
        args = tensors(
            self.ow,
            self.fw,
            a.view(-1),
            x.view(-1),
            self.gamma,
            self.bias,
            self.inbox,
            self.epochs,
            self.workspace,
            self.post.view(-1),
            *(v.view(-1) for v in self.case),
        )
        args += [Int64(self.mc), Int32(self.rank)]
        key = ("front", self.ow.shape[1], self.rows)
        if key not in self.compiled:
            self.compiled[key] = compile_kernel(
                batch_front, *args, make_fake_stream(), self.rows
            )
        self.compiled[key](*args, stream())
        return self.post, self.case


class BatchExperts:
    """The table and generation flags also cover maximum routing skew."""

    def __init__(
        self,
        weights: tuple[torch.Tensor, ...],
        rows: int,
        mc: int,
        rank: int,
        compiled: dict[Any, Any],
    ) -> None:
        w1, w2, s1, s2 = weights
        self.weights = (
            w1.view(torch.uint8),
            w2.view(torch.uint8),
            s1.view(-1),
            s2.view(-1),
        )
        self.rows, self.mc, self.rank, self.compiled = rows, mc, rank, compiled
        blocks = w2.shape[1]
        self.act = alloc(16 * rows * blocks * 128, dtype=torch.uint8)
        self.scales = alloc(16 * rows * blocks, dtype=torch.float32)
        self.down = alloc(16 * rows * 2048)
        self.plan = alloc(1 + MAX_GROUPS * UNIT, dtype=I32).zero_()
        self.flags = alloc(2 * FLAGS, dtype=I32).zero_()
        self.epochs = alloc(GRID, dtype=I32).zero_()
        # With multicast K4 reuses this buffer for local normalization.
        self.out = alloc(rows * 1024, dtype=I32)
        if mc and rows >= SHARED_RMS_MIN_ROWS:
            self.out.fill_(EMPTY)

    def __call__(self, case: FrontOutputs) -> torch.Tensor | None:
        x, xs, ids, prob = case[:4]
        args = tensors(
            *self.weights,
            x.view(I32).view(-1),
            xs.view(-1),
            ids.view(-1),
            prob.view(-1),
            self.act,
            self.act.view(I32),
            self.scales,
            self.down,
            self.plan,
            self.flags,
            self.epochs,
            self.out,
        ) + [Int64(self.mc), Int32(self.rank)]
        key = ("experts", self.weights[1].shape[1], self.rows, bool(self.mc))
        if key not in self.compiled:
            self.compiled[key] = compile_kernel(
                batch_experts, *args, make_fake_stream(), self.rows, bool(self.mc)
            )
        self.compiled[key](*args, stream())
        if not self.mc:
            return self.out.view(BF16).view(self.rows, 2048)
        return None


class BatchTail:
    def __init__(
        self,
        rank: int,
        buf: Mailbox,
        gamma: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        out: torch.Tensor,
        epochs: torch.Tensor,
        compiled: dict[Any, Any],
        scratch: torch.Tensor,
    ) -> None:
        self.scratch = scratch
        self.rank, self.rows, self.epochs, self.compiled = (
            rank,
            out.shape[0],
            epochs,
            compiled,
        )
        self.inbox, self.mc, self.handle = buf
        self.gamma, self.up, self.down = gamma, up, down
        self.out = out

    def __call__(self, shared: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        args = tensors(
            self.up,
            self.down,
            self.inbox,
            shared.view(-1),
            self.gamma,
            residual.view(-1),
            self.epochs,
            self.scratch,
            self.out.view(-1),
        ) + [Int64(self.mc), Int32(self.rank)]
        key = ("tail", self.up.shape[1], self.rows)
        if key not in self.compiled:
            self.compiled[key] = compile_kernel(
                batch_tail, *args, make_fake_stream(), self.rows
            )
        self.compiled[key](*args, stream())
        return self.out


def decode_tiles(batch: int, q: int) -> list[tuple[int, int]]:
    """Keep each request intact and use one launch for supported wide tiles."""
    if not (1 <= q <= 9 and batch >= 1 and 2 <= batch * q <= 128):
        raise ValueError(
            "Multi-token kernels require 2..128 positions with uniform width 1..9"
        )
    if batch * q in (16, 32, 64) or (q == 9 and batch in (2, 4)):
        return [(0, batch * q)]
    # Eight proposals and the current token must share the same causal KV tile.
    stride = max(1, 8 // q) * q
    return [(i, min(i + stride, batch * q)) for i in range(0, batch * q, stride)]


class BatchLayer:
    """Keep the entire expert batch intact across dense tiles."""

    def __init__(
        self,
        rank: int,
        buf: Mailbox,
        weights: LayerWeights,
        batch: int,
        q: int,
        compiled: dict[Any, Any],
    ) -> None:
        attention, front, expert, gamma, up, down = weights
        rows = batch * q
        tiles = decode_tiles(batch, q)
        self.rows, self.q = rows, q
        self.out = alloc(rows, 4096)
        tp = 2048 // up.shape[1]
        layout = MailboxLayout(tp)
        self.case = front_outputs(rows, tp=tp)
        split = rows * layout.inbox
        self.experts = BatchExperts(expert, rows, buf[1] + split * 4, rank, compiled)
        self.tiles = []
        for start, stop in tiles:
            n = stop - start
            a = BatchAttention(attention, n, q, compiled)
            part = cast(FrontOutputs, tuple(t[start:stop] for t in self.case))
            f = BatchFront(
                rank,
                slice_buffer(buf, start * layout.inbox, n * layout.inbox),
                front,
                n,
                compiled,
                part,
            )
            t = BatchTail(
                rank,
                slice_buffer(buf, split + start * layout.tail, n * layout.tail),
                gamma,
                up,
                down,
                self.out[start:stop],
                self.experts.epochs,
                compiled,
                self.experts.out[start * 1024 : stop * 1024],
            )
            self.tiles.append((start, stop, a, f, t))

    def __call__(
        self, x: torch.Tensor, data: LayerInputs | PackedInputs
    ) -> torch.Tensor:
        pos, cache, table, length, slot = data[:5]
        offsets = data.offsets if isinstance(data, PackedInputs) else None
        assert x.shape == (self.rows, 4096) and x.dtype == BF16
        assert pos.shape[-1] == slot.numel() == self.rows
        assert offsets is None or len(self.tiles) == 1
        for first, last, a, f, _ in self.tiles:
            lo, hi = (
                (first // self.q, last // self.q)
                if offsets is None
                else (0, length.numel())
            )
            part = x[first:last].view(-1)
            heads = a(
                part,
                pos[..., first:last],
                cache,
                table[lo:hi],
                length[lo:hi],
                slot[first:last],
                offsets,
            )
            f(heads, part)
        self.experts(self.case)
        for _, _, _, f, t in self.tiles:
            t(f.case[4], f.post)
        return self.out
