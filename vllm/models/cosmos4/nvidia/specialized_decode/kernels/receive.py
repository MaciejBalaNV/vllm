# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP reductions and local normalized-input exchange."""

import cutlass
from cutlass import BFloat16, Float32, Int32, Uint16, cute
from cutlass.experimental import primitives as p

from vllm.models.cosmos4.nvidia.specialized_decode.layout import EMPTY


@cute.jit
def try_vector(
    inbox: cutlass.Array,
    slot: Int32,
    tid: Int32,
    stride: cutlass.Constexpr,
    acc: cute.Tensor,
    start: cutlass.Constexpr,
    tp: cutlass.Constexpr,
) -> cutlass.Boolean:
    pending = cutlass.Boolean(False)
    for i in cutlass.range_constexpr(8):
        acc[start + i] = Float32(0)
    for peer in cutlass.range_constexpr(tp):
        offset = (slot * tp + peer) * stride + tid * 4
        vec = inbox.load(idx=offset, vector_size=4, alignment=16, is_volatile=True)
        for i in cutlass.range_constexpr(4):
            word = Int32(vec[i])
            pending |= word == Int32(EMPTY)
            acc[start + 2 * i] += Float32(Uint16(word & 65535).bitcast(BFloat16))
            acc[start + 2 * i + 1] += Float32(Uint16(word >> 16).bitcast(BFloat16))
    return pending


@cute.jit
def read_rows(
    inbox: cutlass.Array,
    slot: Int32,
    tid: Int32,
    stride: cutlass.Constexpr,
    pitch: cutlass.Constexpr,
    count: cutlass.Constexpr,
    tp: cutlass.Constexpr,
) -> cute.Tensor:
    """Issue all independent TP reads, then poll only incomplete vectors."""
    acc = cute.make_rmem_tensor((8 * count,), Float32)
    pending = Int32(0)
    for r in cutlass.range_constexpr(count):
        miss = try_vector(inbox.subview(r * pitch), slot, tid, stride, acc, r * 8, tp)
        pending |= Int32(miss) << r
    while pending != 0:
        again = Int32(0)
        for r in cutlass.range_constexpr(count):
            if pending & (1 << r) != 0:
                miss = try_vector(
                    inbox.subview(r * pitch), slot, tid, stride, acc, r * 8, tp
                )
                again |= Int32(miss) << r
        pending = again
    return acc


@cute.jit
def read_vector(
    inbox: cutlass.Array,
    slot: Int32,
    tid: Int32,
    stride: cutlass.Constexpr,
    tp: cutlass.Constexpr,
    split_retry: cutlass.Constexpr = False,
) -> cute.Tensor:
    # Each word is its own readiness signal. A late sender can only stall
    # consumers of that word. Read exclusively from the local mapping.
    acc = cute.make_rmem_tensor((8,), Float32)
    pending = cutlass.Boolean(True)
    while pending:
        pending = try_vector(inbox, slot, tid, stride, acc, 0, tp)
        if cutlass.const_expr(split_retry):  # noqa: SIM102 - specialize the output exchange only
            if pending:
                # A zero-duration instruction keeps the first probe and retry
                # loop separate in Blackwell SASS. Timed sleeps slowed polling.
                p.nanosleep(0)
    return acc


@cute.jit
def store_normalized(
    dest: cutlass.Array,
    index: Int32,
    values: cute.Tensor,
    g: cutlass.Vector,
    inv: Float32,
) -> None:
    """Publish a 16-byte BF16 vector. Reserve the negative-zero pair for polling."""
    data = cute.make_rmem_tensor((4,), Int32)
    for k in cutlass.range_constexpr(4):
        x = BFloat16(Float32(values[2 * k]) * inv * Float32(g[2 * k]))
        y = BFloat16(Float32(values[2 * k + 1]) * inv * Float32(g[2 * k + 1]))
        word = Int32(x.bitcast(Uint16)) | (Int32(y.bitcast(Uint16)) << 16)
        data[k] = cutlass.select_(word == Int32(EMPTY), Int32(0), word)
    dest.store(data.load().to_vector(), idx=index, alignment=16, is_volatile=True)


@cute.jit
def try_normalized(
    mail: cutlass.Array, index: Int32, data: cute.Tensor, pos: cutlass.Constexpr
) -> Int32:
    w = mail.load(idx=index, vector_size=4, alignment=16, is_volatile=True)
    pending = cutlass.Boolean(False)
    for k in cutlass.range_constexpr(4):
        pending |= w[k] == Int32(EMPTY)
        data[8 * pos + 2 * k] = Uint16(w[k]).bitcast(BFloat16)
        data[8 * pos + 2 * k + 1] = Uint16(w[k] >> 16).bitcast(BFloat16)
    return Int32(pending) << pos


@cute.jit
def fetch_normalized(
    norm: cutlass.Array,
    index: Int32,
    pitch: cutlass.Constexpr = 0,
    count: cutlass.Constexpr = 1,
) -> cute.Tensor:
    """Take one vector in K4 or four independent rows in K2."""
    data = cute.make_rmem_tensor((count * 8,), BFloat16)
    if cutlass.const_expr(count == 1):
        pending = Int32(1)
        while pending != 0:
            pending = try_normalized(norm, index, data, 0)
    else:
        pending = Int32(0)
        for j in cutlass.range_constexpr(count):
            pending |= try_normalized(norm, index + j * pitch, data, j)
        while pending != 0:
            missing = Int32(0)
            for j in cutlass.range_constexpr(count):
                if pending & (1 << j) != 0:
                    missing |= try_normalized(norm, index + j * pitch, data, j)
            pending = missing
    return data
