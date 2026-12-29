# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Consume TP expert pushes while projecting the shared expert.

32 clusters own 128 hidden channels each. All four CTAs own one K shard
 of latent-up, CTAs 0..2 also own a shared-down shard.
CTA 3 computes the full-row RMS once per cluster and broadcasts it.
"""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, Uint16, cute
from cutlass.cute.experimental import iket
from cutlass.experimental import cuda as tensor_map
from cutlass.experimental import primitives as p

from vllm.models.cosmos4.nvidia.specialized_decode.kernels.common import (
    descriptor,
    multicast,
    send,
    wait,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.receive import (
    read_rows,
    read_vector,
)
from vllm.models.cosmos4.nvidia.specialized_decode.layout import (
    EMPTY,
    TP_SLOTS,
    MailboxLayout,
)


@cute.jit
def rms(
    inbox: cutlass.Array,
    slot: Int32,
    squares: cutlass.Array,
    inv: cutlass.Array,
    ready: cutlass.Array,
    tid: Int32,
    eps: Float32,
    tp: cutlass.Constexpr,
    paired: cutlass.Constexpr = False,
) -> None:
    # The shared-down projection in the other CTAs hides this reduction.
    total = Float32(0)
    if cutlass.const_expr(paired):
        values = read_rows(inbox, slot, tid, 1024, 512, 2, tp)
    for j in cutlass.range_constexpr(2):
        if cutlass.const_expr(not paired):
            row = read_vector(inbox, slot, tid + j * 128, 1024, tp)
        for i in cutlass.range_constexpr(8):
            value = values[j * 8 + i] if cutlass.const_expr(paired) else row[i]
            x = Float32(BFloat16(value))
            total += x * x
    for i in cutlass.range_constexpr(5):
        total += cute.arch.shuffle_sync_bfly(total, 1 << i)
    if tid % 32 == 0:
        squares.store(total, idx=tid // 32)
    p.barrier_cta_sync(barrier_id=1, thread_count=128)
    if tid < 4:
        value = (squares.load(idx=0) + squares.load(idx=1)) + (
            squares.load(idx=2) + squares.load(idx=3)
        )
        send(
            cute.math.rsqrt(value * Float32(1 / 2048) + eps), inv, Int32(0), ready, tid
        )


@cute.jit
def issue_projection(
    weights: cutlass.Array,
    operand: cutlass.Array,
    tmem: Int32,
    full: cutlass.Array,
    first: cutlass.Constexpr,
    accumulate: bool | cutlass.Boolean,
    steps: cutlass.Constexpr,
    columns: cutlass.Constexpr = 8,
) -> None:
    desc = p.Tcgen05InstrDesc.build(
        c_dtype=Float32, a_dtype=BFloat16, b_dtype=BFloat16, m_dim=128, n_dim=columns
    )
    for tile in cutlass.range_constexpr(steps):
        wait(full.subview(first + tile))
        p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
        da = descriptor(weights, (first + tile) * 8192)
        db = descriptor(operand, (first + tile) * columns * 64)
        if p.elect_sync():
            for k in cutlass.range_constexpr(4):
                use_d = accumulate if tile == 0 and k == 0 else True
                p.tcgen05_mma(
                    p.Tcgen05MMAKind.F16,
                    p.CTAGroup.CTA_1,
                    cutlass.inttoptr(tmem, 6, Int32),
                    da + k * 2,
                    db + k * 2,
                    desc,
                    use_d,
                )


@cute.kernel
def tail_kernel(
    latent_map: cutlass.GridConstant[tensor_map.TensorMap],
    shared_map: cutlass.GridConstant[tensor_map.TensorMap],
    inbox: cutlass.Array,
    shared: cutlass.Array,
    gamma: cutlass.Array,
    residual: cutlass.Array,
    epochs: cutlass.Array,
    result: cutlass.Array,
    mc: Int64,
    rank: Int32,
    eps: Float32,
    tp: cutlass.Constexpr,
) -> None:
    layout = MailboxLayout(tp)
    steps = 8 // tp
    width = 64 * steps
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane, cta, tile = tid % 32, bid % 4, bid // 4
    weights = cutlass.Array(
        BFloat16, 4 * 8192, space=cutlass.AddressSpace.smem, alignment=1024
    )
    operand = cutlass.Array(
        BFloat16, 4 * 512, space=cutlass.AddressSpace.smem, alignment=1024
    )
    full = cutlass.Array(Int64, 4, space=cutlass.AddressSpace.smem, alignment=8)
    done = cutlass.Array(Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    scale_ready = cutlass.Array(Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    partial_ready = cutlass.Array(
        Int64, 1, space=cutlass.AddressSpace.smem, alignment=8
    )
    sums = cutlass.Array(Float32, 128, space=cutlass.AddressSpace.smem, alignment=128)
    squares = cutlass.Array(Float32, 4, space=cutlass.AddressSpace.smem)
    inv = cutlass.Array(Float32, 1, space=cutlass.AddressSpace.smem)
    tmem = cutlass.Array(Int32, 1, space=cutlass.AddressSpace.smem)
    # Allow the next layer to stage QKV weights during the TP reductions.
    p.griddepcontrol("launch_dependents")
    # The producer advanced its per-CTA count at the end of the preceding kernel.
    slot = (epochs.load(idx=bid) + TP_SLOTS - 1) % TP_SLOTS
    if tid < 4:
        p.mbarrier_init(full.subview(tid), 33)
    if tid == 0:
        p.mbarrier_init(done, 1)
        p.mbarrier_init(scale_ready, 1)
        p.mbarrier_init(partial_ready, 1)
        p.mbarrier_arrive_expect_tx(scale_ready, 4)
        p.mbarrier_arrive_expect_tx(partial_ready, 128 * 4)
    if warp == 6:
        p.tcgen05_alloc(tmem, 32)
        p.tcgen05_relinquish_alloc_permit()
    p.fence_mbarrier_init()
    p.barrier_cta_sync()
    p.barrier_cluster_arrive_relaxed()
    p.barrier_cluster_wait()
    if warp == 4:  # noqa: SIM102 — elect only within the TMA warp
        if p.elect_sync():
            for j in cutlass.range_constexpr(2 * steps):
                i = (j // steps) * 2 + j % steps
                if (cta < 3) | (i >= 2):
                    p.mbarrier_arrive_expect_tx(full.subview(i), 16384)
                    desc = shared_map.get_ptr() if i < 2 else latent_map.get_ptr()
                    p.cp_async_bulk_tensor_shared_cta_global(
                        weights.subview(i * 8192),
                        desc,
                        (cta * width + (i % 2) * 64, tile * 128),
                        full.subview(i),
                    )
    if warp == 5:
        if cta < 3:
            if lane < width // 8:
                vals = shared.load(
                    idx=cta * width + lane * 8, vector_size=8, alignment=16
                )
                operand.store(vals, idx=lane // 8 * 512 + lane % 8 * 8, alignment=16)
            p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
            p.mbarrier_arrive(full)
            p.mbarrier_arrive(full.subview(1))
        iket.range_push("tail.latent")
        col = (rank * 4 + cta) * width + (lane % (width // 8)) * 8
        g = gamma.load(idx=col, vector_size=8, alignment=16)
        partial = read_vector(inbox, slot, col // 8, 1024, tp)
        wait(scale_ready)
        if lane < width // 8:
            norm = cute.make_rmem_tensor((8,), BFloat16)
            for j in cutlass.range_constexpr(8):
                value = Float32(BFloat16(partial[j])) * inv.load() * Float32(g[j])
                norm[j] = BFloat16(value)
            operand.store(
                norm.load().to_vector(),
                idx=(2 + lane // 8) * 512 + (lane % 8) * 8,
                alignment=16,
            )
        p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
        p.mbarrier_arrive(full.subview(2))
        p.mbarrier_arrive(full.subview(3))
        iket.range_pop()
    if warp == 6:
        if cta < 3:
            issue_projection(weights, operand, tmem.load(), full, 0, False, steps)
        issue_projection(weights, operand, tmem.load(), full, 2, cta < 3, steps)
        if p.elect_sync():
            p.tcgen05_commit(done)
    if warp < 4:
        if cta == 3:
            iket.range_push("tail.rms")
            rms(inbox, slot, squares, inv, scale_ready, tid, eps, tp)
            iket.range_pop()
        wait(done)
        p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
        val = p.tcgen05_ld("32x32b", cutlass.inttoptr(tmem.load(), 6, Float32), num=1)
        p.tcgen05_wait(p.Tcgen05Wait.LOAD)
        p.tcgen05_fence(p.Tcgen05Fence.BEFORE_THREAD_SYNC)
        send(val[0], sums, cta * 32 + lane, partial_ready, warp)
    if warp == 7:
        # Multiple clusters read each latent. Rearm the previous slot only,
        # after the previous kernel's readers have all retired. The next use
        # is two pushes away and ordered by the intervening all-rank handoff.
        prev = (slot + TP_SLOTS - 1) % TP_SLOTS
        for j in cutlass.range_constexpr(tp // 4):
            inbox.store(
                Int32(EMPTY),
                idx=prev * layout.routed_slot + (bid * (tp // 4) + j) * 32 + lane,
            )
        for j in cutlass.range_constexpr(tp // 2):
            inbox.store(
                Int32(EMPTY),
                idx=layout.routed
                + prev * layout.hidden_slot
                + (bid * (tp // 2) + j) * 32
                + lane,
            )
        wait(partial_ready)
        v = (sums.load(idx=lane) + sums.load(idx=32 + lane)) + (
            sums.load(idx=64 + lane) + sums.load(idx=96 + lane)
        )
        bits = Int32(BFloat16(v).bitcast(Uint16))
        bits = cutlass.select_(bits == 0x8000, Int32(0), bits)
        odd = cute.arch.shuffle_sync_bfly(bits, 1)
        if lane % 2 == 0:
            idx = layout.routed + (slot * tp + rank) * 2048 + bid * 16 + lane // 2
            multicast(mc + Int64(idx * 4), bits | (odd << 16))
        iket.range_push("tail.output_reduce")
        if lane < 4:
            vec = bid * 4 + lane
            res = residual.load(idx=vec * 8, vector_size=8, alignment=16)
            reduced = read_vector(inbox.subview(layout.routed), slot, vec, 2048, tp)
            vals = cute.make_rmem_tensor((8,), BFloat16)
            for j in cutlass.range_constexpr(8):
                vals[j] = BFloat16(Float32(BFloat16(reduced[j])) + Float32(res[j]))
            result.store(vals.load().to_vector(), idx=vec * 8, alignment=16)
        iket.range_pop()
    p.barrier_cta_sync()
    if warp == 6:
        p.tcgen05_dealloc(cutlass.inttoptr(tmem.load(), 6, Int32), 32)


@cute.jit
def tail(
    latent_up: cute.Tensor,
    shared_down: cute.Tensor,
    inbox: cute.Tensor,
    shared: cute.Tensor,
    gamma: cute.Tensor,
    residual: cute.Tensor,
    epochs: cute.Tensor,
    result: cute.Tensor,
    mc: Int64,
    rank: Int32,
    eps: Float32,
    stream: cuda.CUstream,
) -> None:
    lm = tensor_map.create_tensor_map_tiled_from_view(
        latent_up, (128, 64), swizzle=tensor_map.TensorMapSwizzle.s128b
    )
    sm = tensor_map.create_tensor_map_tiled_from_view(
        shared_down, (128, 64), swizzle=tensor_map.TensorMapSwizzle.s128b
    )
    tp = 2048 // cute.size(latent_up, mode=[1])
    tail_kernel(
        lm, sm, inbox, shared, gamma, residual, epochs, result, mc, rank, eps, tp
    ).launch(
        grid=(128, 1, 1),
        block=(256, 1, 1),
        cluster=(4, 1, 1),
        cooperative=True,
        stream=stream,
    )
