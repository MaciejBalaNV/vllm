# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""M=1 Ultra launchers shared by vLLM and the standalone graph tests.

The compiled functions are shared across layers. Weights, output buffers and
mailbox epochs are private to each layer and must outlive graph replay.
"""

from typing import Any

import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import from_dlpack, make_fake_stream

from vllm.models.cosmos4.nvidia.specialized_decode.kernels.attention import (
    PARTIALS,
    qkv_attention,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.attention import (
    WORDS as ATTN_WORDS,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.experts import (
    BANK_TILES,
    routed,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.front import (
    WORDS as FRONT_SCRATCH_WORDS,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.front import front
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.tail import tail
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
from vllm.models.cosmos4.nvidia.specialized_decode.layout import EMPTY, Mailbox
from vllm.models.cosmos4.nvidia.specialized_decode.shapes import (
    LayerInputs,
    PackedInputs,
)
from vllm.models.cosmos4.nvidia.specialized_decode.weights import AttentionWeights


class Attention:
    def __init__(
        self, weights: AttentionWeights, compiled: dict[Any, Any] | None = None
    ) -> None:
        self.weights = weights
        self.scales = tuple(Float32(s) for s in weights.qkv_scales)
        self.compiled: dict[Any, Any] = {} if compiled is None else compiled
        sliding = weights.sliding
        self.epochs = alloc(80 if sliding else 120, dtype=I32).zero_()
        self.mail = alloc(
            2 * ATTN_WORDS + (0 if sliding else 2 * PARTIALS), dtype=I32
        ).fill_(EMPTY)
        self.out = alloc(weights.qkv.shape[0] - 256)
        self.fn: Any = None

    def __call__(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        cache: torch.Tensor,
        table: torch.Tensor,
        length: torch.Tensor,
        slot: torch.Tensor,
    ) -> torch.Tensor:
        w = self.weights
        page = cache.shape[1]
        kv = kv_view(cache)
        assert pos.shape in ((1,), (3, 1)) and length.numel() == slot.numel() == 1
        assert (
            pos.dtype == slot.dtype == torch.int64
            and table.dtype == length.dtype == I32
        )
        args = tensors(w.qkv, x, w.gamma, w.qg, w.kg, w.freq)
        args.append(from_dlpack(pos.detach(), assumed_align=16 if pos.ndim == 1 else 8))
        args += tensors(
            kv,
            table.view(-1),
            length,
            slot,
            w.sinks,
            self.mail,
            self.epochs,
            self.out,
        )
        args.append(self.scales if cache.dtype == torch.uint8 else None)
        # The page size, physical strides and rotary layout are compile-time constants.
        section = w.mrope_section if pos.ndim == 2 else None
        params = (page, cache.stride(0), cache.stride(2), w.sliding, section)
        # The flattened DLPack views have static extents even when a larger
        # serving allocation preserves the profiling cache's page strides.
        key = (
            "attention",
            w.qkv.shape[0],
            cache.dtype,
            kv.numel(),
            table.numel(),
            pos.stride(),
            *params,
        )
        if key not in self.compiled:
            self.compiled[key] = compile_kernel(
                qkv_attention, *args, make_fake_stream(), *params
            )
        self.fn = self.compiled[key]
        self.fn(*args, stream())
        return self.out


class Front:
    def __init__(
        self,
        rank: int,
        buf: Mailbox,
        ow: torch.Tensor,
        fw: torch.Tensor,
        gamma: torch.Tensor,
        bias: torch.Tensor,
    ) -> None:
        self.inbox, self.mc = buf[:2]
        self.rank = rank
        self.ow, self.fw, self.gamma, self.bias = ow, fw, gamma, bias
        self.epochs = alloc(128, dtype=I32).zero_()
        self.scratch = alloc(FRONT_SCRATCH_WORDS * 2, dtype=I32).fill_(-1)
        self.post = alloc(4096)
        self.case = front_outputs(tp=8192 // ow.shape[1])
        self.fn: Any = None

    def args(self, a: torch.Tensor, r: torch.Tensor) -> list[Any]:
        return tensors(
            self.ow,
            self.fw,
            a,
            r,
            self.gamma,
            self.bias,
            self.inbox,
            self.epochs,
            self.scratch,
            self.post,
            *self.case,
        ) + [Int64(self.mc), Int32(self.rank)]

    def __call__(
        self, a: torch.Tensor, r: torch.Tensor
    ) -> tuple[torch.Tensor, FrontOutputs]:
        args = self.args(a, r)
        if self.fn is None:
            self.fn = compile_kernel(front, *args, make_fake_stream())
        self.fn(*args, stream())
        return self.post, self.case


class Experts:
    def __init__(
        self,
        weights: tuple[torch.Tensor, ...],
        example: FrontOutputs,
        mc: int,
        rank: int,
        *,
        compiled: Any = None,
    ) -> None:
        w1, w2, s1, s2 = weights
        # Use the FlashInfer BlockMajorK storage directly, including vLLM FP8 views.
        w1, w2 = w1.view(torch.uint8), w2.view(torch.uint8)
        self.weights = [w1, w2, s1.flatten(), s2.flatten()]
        self.act = torch.full((2, BANK_TILES * 32), EMPTY, dtype=I32, device="cuda")
        self.scales = torch.full((2, BANK_TILES), -1.0, device="cuda")
        self.epochs = torch.ones(128, device="cuda", dtype=I32)
        self.out = torch.empty(1024, device="cuda", dtype=I32)
        self.mc, self.rank = Int64(mc), Int32(rank)
        self.push = bool(mc)
        self.fn = compiled or compile_kernel(
            routed, *self.args(example), make_fake_stream(), self.push
        )

    def args(self, case: FrontOutputs) -> list[Any]:
        x, xs, ids, prob = case[:4]
        return tensors(
            *self.weights,
            x.view(I32),
            xs,
            ids,
            prob,
            self.act.flatten(),
            self.scales.flatten(),
            self.epochs,
            self.out,
        ) + [self.mc, self.rank]

    def __call__(self, case: FrontOutputs) -> torch.Tensor:
        self.fn(*self.args(case), stream())
        return self.out.view(BF16)


class Tail:
    """Consume the experts' multicast and reduce the latent and shared projections."""

    def __init__(
        self,
        gamma: torch.Tensor,
        tail_weights: tuple[torch.Tensor, ...],
        rank: int,
        buffer: Mailbox,
        epochs: torch.Tensor,
        example: FrontOutputs,
        *,
        compiled: Any = None,
    ) -> None:
        self.inbox, self.mc, self.handle = buffer
        self.rank, self.gamma = rank, gamma
        self.up, self.down, self.residual = tail_weights
        self.out = torch.empty_like(self.residual)
        self.epochs = epochs
        self.fn = compiled or compile_kernel(
            tail, *self.args(example), make_fake_stream()
        )

    def args(self, case: FrontOutputs) -> list[Any]:
        shared = case[4]
        return tensors(
            self.up,
            self.down,
            self.inbox,
            shared,
            self.gamma,
            self.residual,
            self.epochs,
            self.out,
        ) + [
            Int64(self.mc),
            Int32(self.rank),
            Float32(1e-6),
        ]

    def __call__(self, case: FrontOutputs) -> torch.Tensor:
        self.fn(*self.args(case), stream())
        return self.out


class Layer:
    def __init__(
        self,
        rank: int,
        buffers: tuple[Mailbox, Mailbox],
        attention: AttentionWeights,
        front_weights: tuple[torch.Tensor, ...],
        experts: tuple[torch.Tensor, ...],
        gamma: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        compiled: dict[Any, Any],
    ) -> None:
        front_buffer, tail_buffer = buffers
        self.attention = Attention(attention, compiled)
        self.front = Front(rank, front_buffer, *front_weights)
        self.compiled = compiled.setdefault(("layer", up.shape[1]), {})
        example = self.front.case
        self.experts = Experts(
            experts,
            example,
            tail_buffer[1],
            rank,
            compiled=self.compiled.get("experts"),
        )
        self.tail = Tail(
            gamma,
            (up, down, self.front.post),
            rank,
            tail_buffer,
            self.experts.epochs,
            example,
            compiled=self.compiled.get("tail"),
        )
        self.compiled.update(experts=self.experts.fn, tail=self.tail.fn)

    def __call__(
        self, x: torch.Tensor, cache_args: LayerInputs | PackedInputs
    ) -> torch.Tensor:
        self.front.fn = self.compiled.get("front")

        assert not isinstance(cache_args, PackedInputs)
        a = self.attention(x, *cache_args)
        _, case = self.front(a, x)
        self.experts(case)
        out = self.tail(case)

        self.compiled["front"] = self.front.fn
        return out
