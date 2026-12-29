# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-K BF16 primitives shared by Ultra's two projection kernels.

One four-CTA cluster projects 128 rows. Each launch sizes its TMA ring
independently. The weight producer can refill it during the TP reduction.
"""

import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass.cute.experimental import iket
from cutlass.experimental import cuda as tensor_map
from cutlass.experimental import primitives as p

from vllm.models.cosmos4.nvidia.specialized_decode.kernels.common import (
    descriptor,
    send,
    wait,
)

TILE = 128 * 64


@cute.jit
def weight_map(w: cute.Tensor) -> tensor_map.TensorMap:
    # Split the contiguous K axis into 64-column slabs. One 32 KiB TMA
    # fills two adjacent 128x64 slots without rearranging checkpoint rows.
    rows, k = w.shape
    return tensor_map.create_tensor_map_tiled(
        global_address=w.iterator.toint(),
        dtype=BFloat16,
        global_dims=[64, rows, k // 64],
        global_strides=[k // 8, 8],
        box_dims=[64, 128, 2],
        swizzle=tensor_map.TensorMapSwizzle.s128b,
    )


@cute.jit
def weights_in(
    desc: tensor_map.TensorMap,
    weights: cutlass.Array,
    ready: cutlass.Array,
    done: cutlass.Array,
    tile: Int32,
    first_k: Int32,
    steps: cutlass.Constexpr,
    base: cutlass.Constexpr,
    stages: cutlass.Constexpr,
    group: cutlass.Constexpr = 1,
) -> None:
    # Single-token QKV streams one 16 KiB tile. Batch QKV and the front pair tiles.
    # The first ready barrier and last done barrier cover the whole group.
    assert group in (1, 2) and steps % group == base % group == stages % group == 0
    for j in cutlass.range_constexpr(steps // group):
        i = j * group
        if cutlass.const_expr(base + i >= stages):
            iket.range_push("tma.free", base + i + group - 1)
            wait(done.subview(base + i + group - 1 - stages))
            iket.range_pop()
        if p.elect_sync():
            if cutlass.const_expr(group == 2):
                coords = (Int32(0), tile * 128, first_k + i)  # type: tuple[Int32, ...]
            else:
                coords = ((first_k + i) * 64, tile * 128)
            p.mbarrier_arrive_expect_tx(ready.subview(base + i), TILE * 2 * group)
            p.cp_async_bulk_tensor_shared_cta_global(
                weights.subview((base + i) % stages * TILE),
                desc.get_ptr(),
                coords,
                ready.subview(base + i),
            )


@cute.jit
def matvec(
    weights: cutlass.Array,
    x: cutlass.Array,
    ready: cutlass.Array,
    done: cutlass.Array,
    tmem: Int32,
    steps: cutlass.Constexpr,
    base: cutlass.Constexpr,
    stages: cutlass.Constexpr,
    group: cutlass.Constexpr = 1,
    columns: cutlass.Constexpr = 8,
) -> None:
    inst = p.Tcgen05InstrDesc.build(
        c_dtype=Float32, a_dtype=BFloat16, b_dtype=BFloat16, m_dim=128, n_dim=columns
    )
    for i in cutlass.range_constexpr(steps):
        if cutlass.const_expr(i % group == 0):
            iket.range_push("mma.wait", base + i)
            wait(ready.subview(base + i))
            iket.range_pop()
            p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
        a = descriptor(weights, (base + i) % stages * TILE)
        # The caller passes the B operand for this projection. The ring
        # and completion barriers can continue from a previous projection.
        b = descriptor(x, i * columns * 64)
        if p.elect_sync():
            for k in cutlass.range_constexpr(4):
                p.tcgen05_mma(
                    p.Tcgen05MMAKind.F16,
                    p.CTAGroup.CTA_1,
                    cutlass.inttoptr(tmem, 6, Int32),
                    a + k * 2,
                    b + k * 2,
                    inst,
                    i != 0 or k != 0,
                )
            if cutlass.const_expr((i + 1) % group == 0):
                p.tcgen05_commit(done.subview(base + i))


@cute.jit
def scatter(
    tmem: Int32,
    done: cutlass.Array,
    sums: cutlass.Array,
    arrived: cutlass.Array,
    cta: Int32,
    tid: Int32,
) -> None:
    iket.range_push("split.wait_mma")
    wait(done)
    iket.range_pop()
    p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
    acc = p.tcgen05_ld("32x32b", cutlass.inttoptr(tmem, 6, Float32), num=1)
    p.tcgen05_wait(p.Tcgen05Wait.LOAD)
    p.tcgen05_fence(p.Tcgen05Fence.BEFORE_THREAD_SYNC)
    send(acc[0], sums, cta * 128 + tid, arrived, Int32(0))


@cute.jit
def scatter_rows(
    tm: Int32,
    done: cutlass.Array,
    sums: cutlass.Array,
    bar: cutlass.Array,
    tid: Int32,
    cta: Int32,
    rows: cutlass.Constexpr,
) -> None:
    """Split the N columns across the four CTAs for split-K reduction."""
    wait(done)
    p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
    for k in cutlass.range_constexpr((rows + 7) // 8):
        acc = p.tcgen05_ld("32x32b", cutlass.inttoptr(tm + k * 8, 6, Float32), num=8)
        p.tcgen05_wait(p.Tcgen05Wait.LOAD)
        for i in cutlass.range_constexpr(min(rows - 8 * k, 8)):
            j = 8 * k + i
            send(
                acc[i],
                sums,
                j // 4 * 512 + cta * 128 + tid,
                bar.subview(j // 4),
                Int32(j % 4),
            )
    p.tcgen05_fence(p.Tcgen05Fence.BEFORE_THREAD_SYNC)


@cute.jit
def reduced(sums: cutlass.Array, arrived: cutlass.Array, tid: Int32) -> Float32:
    iket.range_push("split.wait_cluster")
    wait(arrived)
    iket.range_pop()
    return (sums.load(idx=tid) + sums.load(idx=tid + 128)) + (
        sums.load(idx=tid + 256) + sums.load(idx=tid + 384)
    )


@cute.jit
def send_four(
    dst: cutlass.Array,
    index: Int32,
    bar: cutlass.Array,
    peer: Int32,
    data: cute.Tensor,
    start: cutlass.Constexpr,
    stride: cutlass.Constexpr,
) -> None:
    # K2 interleaves rows across owners. K4 sends consecutive rows.
    cute.arch.store_async_dsmem(
        cute.make_ptr(Float32, dst.data_ptr(index).ir_value(), assumed_align=16),
        (
            data[start].bitcast(Int32),
            data[start + stride].bitcast(Int32),
            data[start + 2 * stride].bitcast(Int32),
            data[start + 3 * stride].bitcast(Int32),
        ),
        cute.make_ptr(Int64, bar.data_ptr().ir_value()),
        peer_cta_rank=peer,
    )


@cute.jit
def reduce_four(
    dst: cutlass.Array, index: Int32, pitch: cutlass.Constexpr
) -> cute.Tensor:
    a = dst.load(idx=index, vector_size=4, alignment=16)
    b = dst.load(idx=index + pitch, vector_size=4, alignment=16)
    c = dst.load(idx=index + 2 * pitch, vector_size=4, alignment=16)
    d = dst.load(idx=index + 3 * pitch, vector_size=4, alignment=16)
    result = cute.make_rmem_tensor((4,), Float32)
    for z in cutlass.range_constexpr(4):
        result[z] = (Float32(a[z]) + Float32(b[z])) + (Float32(c[z]) + Float32(d[z]))
    return result


@cute.jit
def warp_sum(x: Float32) -> Float32:
    for j in cutlass.range_constexpr(5):
        x += cute.arch.shuffle_sync_bfly(x, 1 << j)
    return x


@cute.jit
def inv_rms(
    total: Float32,
    scratch: cutlass.Array,
    tid: Int32,
    count: cutlass.Constexpr,
    threads: cutlass.Constexpr,
    bar: cutlass.Constexpr,
) -> Float32:
    partial = warp_sum(total)
    if tid % 32 == 0:
        scratch.store(partial, idx=tid // 32)
    p.barrier_cta_sync(barrier_id=bar, thread_count=threads)
    total = Float32(0)
    for k in cutlass.range_constexpr(threads // 32):
        total += scratch.load(idx=k)
    return cute.math.rsqrt(total * Float32(1.0 / count) + Float32(1e-6))


@cute.jit
def norm_input(
    x: cutlass.Array,
    gamma: cutlass.Array,
    operand: cutlass.Array,
    work: cutlass.Array,
    ready: cutlass.Array,
    cta: Int32,
    tid: Int32,
) -> None:
    """M=1. Only X depends on the previous layer. Keep this CTA's K shard."""
    col = cta * 1024 + tid * 8
    g = gamma.load(idx=col, vector_size=8, alignment=16)
    p.griddepcontrol("wait")
    iket.range_push("qkv.input_norm")
    own = cute.make_rmem_tensor((8,), BFloat16)
    sums = cute.make_rmem_tensor((4,), Float32)
    for i in cutlass.range_constexpr(4):
        vals = x.load(idx=(i * 128 + tid) * 8, vector_size=8, alignment=16)
        total = Float32(0)
        for j in cutlass.range_constexpr(8):
            y = Float32(vals[j])
            total += y * y
        if cta == i:
            for j in cutlass.range_constexpr(8):
                own[j] = vals[j]
        sums[i] = total
    inv = inv_rms((sums[0] + sums[1]) + (sums[2] + sums[3]), work, tid, 4096, 128, 1)
    for j in cutlass.range_constexpr(8):
        own[j] = BFloat16(Float32(own[j]) * inv * Float32(g[j]))
    operand.store(
        own.load().to_vector(), idx=tid // 8 * 512 + tid % 8 * 8, alignment=16
    )
    p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
    p.mbarrier_arrive(ready)
    iket.range_pop()
