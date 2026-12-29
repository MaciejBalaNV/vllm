# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind one set of TP weights to independent, replayable decode graphs."""

from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from vllm.models.cosmos4.nvidia.specialized_decode.batch import BatchLayer
from vllm.models.cosmos4.nvidia.specialized_decode.layout import (
    EMPTY,
    Mailbox,
    MailboxLayout,
    layer_buffers,
    slice_buffer,
)
from vllm.models.cosmos4.nvidia.specialized_decode.shapes import (
    LayerInputs,
    PackedInputs,
)
from vllm.models.cosmos4.nvidia.specialized_decode.single import Layer
from vllm.models.cosmos4.nvidia.specialized_decode.weights import LayerWeights


def multicast_buffer(
    words: int, device: torch.device, group: dist.ProcessGroup
) -> Mailbox:
    """Collective during warmup only. All TP ranks must have a multicast mapping."""
    memory = symm.empty((words,), dtype=torch.int32, device=device)
    handle = symm.rendezvous(memory, group)
    mc = int(handle.multicast_ptr or 0)
    # Binding may fail on just one rank. Never offset a null multicast address
    # or leave peers spinning on a mailbox that one rank cannot publish to.
    available = torch.tensor([bool(mc)], dtype=torch.int32, device=device)
    dist.all_reduce(available, op=dist.ReduceOp.MIN, group=group)
    if not available.item():
        raise RuntimeError("Ultra decode requires NVLink multicast on every TP rank")
    memory.fill_(EMPTY)
    dist.barrier(group=group)
    return memory, mc, handle


def build_layers(
    rank: int,
    weights: list[LayerWeights],
    buf: Mailbox,
    batch: int,
    q: int,
    compiled: dict[Any, Any],
) -> list[Layer] | list[BatchLayer]:
    """Share weights and compiled kernels across shapes, never scratch or epochs."""
    rows = batch * q
    tp = 2048 // weights[0].latent_up.shape[1]
    if rows == 1:
        return [
            Layer(rank, layer_buffers(buf, i, tp), *w, compiled)
            for i, w in enumerate(weights)
        ]
    width = rows * MailboxLayout(tp).layer
    return [
        BatchLayer(rank, slice_buffer(buf, i * width, width), w, batch, q, compiled)
        for i, w in enumerate(weights)
    ]


class Pipeline:
    """Execute the MoE stack over views of the caller's paged KV cache."""

    def __init__(
        self, weights: list[LayerWeights], group: dist.ProcessGroup, rank: int
    ) -> None:
        self.weights, self.group, self.rank = weights, group, rank
        self.device = weights[0].attention.qkv.device
        self.layout = MailboxLayout(group.size())
        if weights[0].latent_up.shape[1] * group.size() != 2048:
            raise ValueError("Ultra layer weights and TP group size disagree")
        self.compiled: dict[Any, Any] = {}
        self.graphs: dict[tuple[int, int], Sequence[Layer | BatchLayer]] = {}

    def prepare(self, shape: tuple[int, int]) -> None:
        if shape in self.graphs:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Warm up Ultra decode shape {shape} before CUDA graph capture"
            )
        batch, q = shape
        buf = multicast_buffer(
            len(self.weights) * batch * q * self.layout.layer, self.device, self.group
        )
        self.graphs[shape] = build_layers(
            self.rank, self.weights, buf, batch, q, self.compiled
        )

    def layer_output(self, shape: tuple[int, int], index: int) -> torch.Tensor:
        """Return a two-dimensional view of one MoE layer's pre-norm residual."""
        layer = self.graphs[shape][index]
        return layer.tail.out.view(1, 4096) if isinstance(layer, Layer) else layer.out

    def __call__(
        self,
        x: torch.Tensor,
        shape: tuple[int, int],
        inputs: list[LayerInputs | PackedInputs],
    ) -> torch.Tensor:
        layers = self.graphs[shape]
        rows = shape[0] * shape[1]
        x = x.view(-1) if rows == 1 else x.view(rows, 4096)
        for layer, data in zip(layers, inputs, strict=True):
            x = layer(x, data)
        return x.view(rows, 4096)
