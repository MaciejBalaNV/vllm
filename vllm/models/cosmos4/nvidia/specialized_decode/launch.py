# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA launch utilities shared by single-token and batched schedules."""

from typing import Any

import cuda.bindings.driver as cuda
import torch
from cutlass import cute
from cutlass.cute.runtime import from_dlpack

FrontOutputs = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]

BF16 = torch.bfloat16
I32 = torch.int32


def compile_kernel(fn: Any, *args: Any) -> Any:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm this Ultra kernel specialization before graph capture")
    return cute.compile(fn, *args)


def view(t: torch.Tensor) -> cute.Tensor:
    assert t.is_contiguous() and t.data_ptr() % 16 == 0
    # Some checkpoint parameters retain requires_grad even inside inference_mode.
    return from_dlpack(t.detach(), assumed_align=16)


def kv_view(cache: torch.Tensor) -> torch.Tensor:
    """Flatten physical pages without dropping the gaps between interleaved layers."""
    page = cache.shape[1]
    assert cache.shape[1:] == (page, 2, 128) and cache.stride()[1:] == (256, 128, 1)
    assert cache.dtype in (BF16, torch.uint8) and cache.stride(0) >= page * 256
    extent = (cache.shape[0] - 1) * cache.stride(0) + page * 256
    return cache.as_strided((extent,), (1,))


def stream() -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def tensors(*items: torch.Tensor) -> list[Any]:
    return [view(t) for t in items]


def alloc(*shape: int, dtype: torch.dtype = BF16) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device="cuda")


def front_outputs(*batch: int, tp: int) -> FrontOutputs:
    """Quantized latent, block scales, top-16 IDs and weights, shared activation."""
    return (
        alloc(*batch, 2048, dtype=torch.uint8),
        alloc(*batch, 16, dtype=torch.float32),
        alloc(*batch, 16, dtype=I32),
        alloc(*batch, 16, dtype=torch.float32),
        alloc(*batch, 1536 // tp),
    )
