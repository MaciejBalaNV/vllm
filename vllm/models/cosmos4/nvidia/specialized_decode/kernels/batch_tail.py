# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP reduction and the shared-down and latent-up projections for up to 64 rows."""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, Uint16, cute
from cutlass.cute.experimental import iket
from cutlass.experimental import cuda as tensor_map
from cutlass.experimental import primitives as p

from vllm.models.cosmos4.nvidia.specialized_decode.kernels.common import (
    multicast,
    send,
    wait,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.projection import (
    reduce_four,
    send_four,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.receive import (
    fetch_normalized,
    read_rows,
    read_vector,
    store_normalized,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.tail import (
    issue_projection,
    rms,
)
from vllm.models.cosmos4.nvidia.specialized_decode.layout import (
    EMPTY,
    TP_SLOTS,
    MailboxLayout,
)

SHARED_RMS_MIN_ROWS = 6


def projection_ctas(tp: int, rows: int) -> int:
    """At TP8, one CTA can hold all four projection slices for eight rows."""
    return 1 if tp == 8 and rows == 8 else 4


@cute.jit
def normalize_row(
    inbox: cutlass.Array,
    slot: Int32,
    squares: cutlass.Array,
    tid: Int32,
    rank: Int32,
    g: cutlass.Vector,
    normalized: cutlass.Array,
    tp: cutlass.Constexpr,
    rows: cutlass.Constexpr,
) -> None:
    lanes = 256 // tp
    col = tid % lanes * 8
    if cutlass.const_expr(rows == 8):
        # Two warp groups read the two halves concurrently. Pass the upper
        # half through SMEM to preserve the original 16-value RMS sum order.
        scratch = cutlass.Array(
            BFloat16, 1024, space=cutlass.AddressSpace.smem, alignment=16
        )
        part = read_vector(inbox, slot, tid, 1024, tp)
        lower = cute.make_rmem_tensor((8,), BFloat16)
        for k in cutlass.range_constexpr(8):
            lower[k] = BFloat16(part[k])
        if tid >= 128:
            scratch.store(lower.load().to_vector(), idx=(tid - 128) * 8, alignment=16)
        p.barrier_cta_sync(barrier_id=3, thread_count=256)
        acc = cute.make_rmem_tensor((16,), Float32)
        if tid < 128:
            upper = scratch.load(idx=tid * 8, vector_size=8, alignment=16)
            for k in cutlass.range_constexpr(8):
                acc[k] = Float32(lower[k])
                acc[8 + k] = Float32(upper[k])
    else:
        acc = read_rows(inbox, slot, tid, 1024, 512, 2, tp)
    if tid < 128:
        total = Float32(0)
        for j in cutlass.range_constexpr(16):
            x = Float32(BFloat16(acc[j]))
            total += x * x
        for j in cutlass.range_constexpr(5):
            total += cute.arch.shuffle_sync_bfly(total, 1 << j)
        if tid % 32 == 0:
            squares.store(total, idx=tid // 32)
        p.barrier_cta_sync(barrier_id=1, thread_count=128)
        if tid // lanes == rank % (tp // 2):
            value = (squares.load(idx=0) + squares.load(idx=1)) + (
                squares.load(idx=2) + squares.load(idx=3)
            )
            inv = cute.math.rsqrt(value * Float32(1 / 2048) + Float32(1e-6))
            # This rank owns its slice of the 2048 latent channels.
            values = cute.make_rmem_tensor((8,), BFloat16)
            for k in cutlass.range_constexpr(8):
                values[k] = BFloat16(
                    cutlass.select_(rank < tp // 2, acc[k], acc[k + 8])
                )
            store_normalized(normalized, col // 2, values, g, inv)


@cute.jit
def output_offset(
    bid: Int32, row: Int32, rows: cutlass.Constexpr, tp: cutlass.Constexpr
) -> Int32:
    # Each 32-channel stripe occupies 16 words. Lay them out CTA first so
    # a warp reads adjacent rows together. Every 128 stripes skip past
    # the next routed inbox. The slot rotation and clear cover the same words.
    layout = MailboxLayout(tp)
    stripe = bid * rows + row
    return stripe // 128 * layout.tail + layout.routed + stripe % 128 * 16


@cute.jit
def output_bits(value: Float32) -> Int32:
    # Reserve the negative-zero word for an empty mailbox.
    bits = Int32(BFloat16(value).bitcast(Uint16))
    return cutlass.select_(bits == 0x8000, Int32(0), bits)


@cute.jit
def publish_sum(
    value: Float32,
    mc: Int64,
    slot: Int32,
    rank: Int32,
    bid: Int32,
    row: Int32,
    lane: Int32,
    rows: cutlass.Constexpr,
    tp: cutlass.Constexpr,
    adjacent: Float32 | None = None,
) -> None:
    bits = output_bits(value)
    if cutlass.const_expr(adjacent is None):
        odd = cute.arch.shuffle_sync_bfly(bits, 1)
    else:
        assert adjacent is not None
        odd = output_bits(adjacent)
    if lane % 2 == 0:
        idx = output_offset(bid, row, rows, tp) + (slot * tp + rank) * 2048 + lane // 2
        multicast(mc + Int64(idx * 4), bits | (odd << 16))


@cute.kernel
def batch_tail_kernel(
    latent_map: cutlass.GridConstant[tensor_map.TensorMap],
    shared_map: cutlass.GridConstant[tensor_map.TensorMap],
    inbox: cutlass.Array,
    shared: cutlass.Array,
    gamma: cutlass.Array,
    residual: cutlass.Array,
    epochs: cutlass.Array,
    scratch: cutlass.Array,
    result: cutlass.Array,
    mc: Int64,
    rank: Int32,
    rows: cutlass.Constexpr,
    tp: cutlass.Constexpr,
) -> None:
    layout = MailboxLayout(tp)
    ctas = projection_ctas(tp, rows)
    stripes = 4 // ctas
    steps = stripes * (8 // tp)
    stages = max(2, steps)
    width = 64 * steps
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane, cta, tile = tid % 32, bid % ctas, bid // ctas
    # From six rows onward, sharing normalization across projection clusters
    # saves more peer polling than the extra local handoff costs.
    wide = rows >= SHARED_RMS_MIN_ROWS
    columns = ((rows + 7) // 8) * 8
    ncols = 64 if rows > 32 else 32
    weights = cutlass.Array(
        BFloat16, 2 * stages * 8192, space=cutlass.AddressSpace.smem, alignment=1024
    )
    operand = cutlass.Array(
        BFloat16,
        2 * stages * columns * 64,
        space=cutlass.AddressSpace.smem,
        alignment=1024,
    )
    full = cutlass.Array(
        Int64, 2 * stages, space=cutlass.AddressSpace.smem, alignment=8
    )
    done = cutlass.Array(Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    scale_ready = cutlass.Array(Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    partial_ready = cutlass.Array(
        Int64, 1, space=cutlass.AddressSpace.smem, alignment=8
    )
    sums = cutlass.Array(
        Float32, rows * 128, space=cutlass.AddressSpace.smem, alignment=128
    )
    squares = cutlass.Array(Float32, rows * 4, space=cutlass.AddressSpace.smem)
    inv = cutlass.Array(Float32, rows, space=cutlass.AddressSpace.smem)
    tmem = cutlass.Array(Int32, 1, space=cutlass.AddressSpace.smem)
    p.griddepcontrol("launch_dependents")
    if tid < 2 * stages:
        p.mbarrier_init(
            full.subview(tid),
            cutlass.select_(tid < stages, Int32(65 if wide else 33), Int32(129)),
        )
    if tid == 0:
        p.mbarrier_init(done, 1)
        if cutlass.const_expr(not wide):
            p.mbarrier_init(scale_ready, 1)
            p.mbarrier_arrive_expect_tx(scale_ready, 4 * rows)
        if cutlass.const_expr(ctas > 1):
            p.mbarrier_init(partial_ready, 1)
            p.mbarrier_arrive_expect_tx(partial_ready, 128 * 4 * rows)
    if warp == 6:
        p.tcgen05_alloc(tmem, ncols)
        p.tcgen05_relinquish_alloc_permit()
    p.fence_mbarrier_init()
    p.barrier_cta_sync()
    p.barrier_cluster_arrive_relaxed()
    p.barrier_cluster_wait()
    if warp == 4:  # noqa: SIM102 — elect only within the TMA warp
        if p.elect_sync():
            for j in cutlass.range_constexpr(2 * steps):
                i = (j // steps) * stages + j % steps
                if (cta * steps + j < 24 // tp) | (i >= stages):
                    p.mbarrier_arrive_expect_tx(full.subview(i), 16384)
                    desc = shared_map.get_ptr() if i < stages else latent_map.get_ptr()
                    p.cp_async_bulk_tensor_shared_cta_global(
                        weights.subview(i * 8192),
                        desc,
                        (cta * width + (i % stages) * 64, tile * 128),
                        full.subview(i),
                    )
    # Gamma is immutable. Each RMS producer can fetch it before the K3 dependency.
    if cutlass.const_expr(wide):
        gamma_vec = cute.make_rmem_tensor((8,), BFloat16)
        if (bid < rows) & (warp < 4):
            col = rank * (2048 // tp) + tid % (256 // tp) * 8
            weights_rms = gamma.load(idx=col, vector_size=8, alignment=16)
            for k in cutlass.range_constexpr(8):
                gamma_vec[k] = weights_rms[k]
    # K3 publishes both the routed activations and the epoch that selects their slot.
    p.griddepcontrol("wait")
    epoch = epochs.load(idx=bid)
    slot = (epoch + TP_SLOTS - 1) % TP_SLOTS
    # K3 writes directly to the TP inbox. Its unused local output holds
    # two generations of this rank's normalized latent shard.
    bank = (epoch & 1) * 512
    if cutlass.const_expr(wide):
        # One producer per row serves all 32 projection clusters.
        if (bid < rows) & ((warp < 4) | (rows == 8)):
            iket.range_push("tail.rms")
            normalize_row(
                inbox.subview(bid * layout.tail),
                slot,
                squares,
                tid,
                rank,
                gamma_vec.load().to_vector(),
                scratch.subview(bid * 1024 + bank),
                tp,
                rows,
            )
            iket.range_pop()
    else:
        # Distribute the rows across four CTAs. Each row's reduction broadcasts
        # its inverse RMS to the cluster while warp 5 stages the shared input.
        if warp < 4:
            iket.range_push("tail.rms")
            for r in cutlass.range(cta, rows, 4, unroll=1):
                rms(
                    inbox.subview(r * layout.tail),
                    slot,
                    squares.subview(r * 4),
                    inv.subview(r),
                    scale_ready,
                    tid,
                    Float32(1e-6),
                    tp,
                    paired=True,
                )
            iket.range_pop()
    # Stage the shared expert in parallel with the latent producers.
    if ((warp == 5) | ((warp == 7) & wide)) & (cta < 3):
        if cutlass.const_expr(ctas == 1):
            # Three shared K64 tiles and four latent K64 tiles at TP8.
            r = (warp - 5) * 2 + lane // 8
            col = lane % 8 * 8
            for k in cutlass.range_constexpr(3):
                vals = shared.load(
                    idx=r * 192 + k * 64 + col, vector_size=8, alignment=16
                )
                operand.store(
                    vals, idx=(k * columns + r) * 64 + (col ^ (r * 8)), alignment=16
                )
        else:
            lanes = width // 8
            step = (64 if wide else 32) // lanes
            for a in cutlass.range_constexpr((rows + step - 1) // step):
                r = a * step + ((warp - 5) * 16 + lane) // lanes
                if r < rows:
                    col = lane % lanes * 8
                    vals = shared.load(
                        idx=r * (1536 // tp) + cta * width + col,
                        vector_size=8,
                        alignment=16,
                    )
                    offset = (col // 64 * columns + r) * 64 + (col % 64 ^ ((r % 8) * 8))
                    operand.store(vals, idx=offset, alignment=16)
        p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
        for k in cutlass.range_constexpr(stages):
            p.mbarrier_arrive(full.subview(k))
    # All epilogue warps participate in the second input gather.
    if warp < 4:
        iket.range_push("tail.latent")
        lanes = width // 8
        stride = 128 // lanes
        if cutlass.const_expr(wide):
            col = cta * width + tid % lanes * 8
            count = 2 if rows == 64 else 1
            for a in cutlass.range_constexpr(
                (rows + count * stride - 1) // (count * stride)
            ):
                first = tid // lanes + a * count * stride
                if (rows % (count * stride) == 0) | (first < rows):
                    v = fetch_normalized(
                        scratch, first * 1024 + bank + col // 2, stride * 1024, count
                    )
                    for j in cutlass.range_constexpr(count):
                        r = first + j * stride
                        offset = ((stages + tid % lanes // 8) * columns + r) * 64 + (
                            (tid % 8) ^ (r % 8)
                        ) * 8
                        norm = cute.make_rmem_tensor((8,), BFloat16)
                        for k in cutlass.range_constexpr(8):
                            norm[k] = v[8 * j + k]
                        operand.store(norm.load().to_vector(), idx=offset, alignment=16)
        else:
            col = (rank * 4 + cta) * width + (tid % lanes) * 8
            g = gamma.load(idx=col, vector_size=8, alignment=16)
            for r in cutlass.range(tid // lanes, rows, stride, unroll=1):
                partial = read_vector(
                    inbox.subview(r * layout.tail), slot, col // 8, 1024, tp
                )
                wait(scale_ready)
                norm = cute.make_rmem_tensor((8,), BFloat16)
                for j in cutlass.range_constexpr(8):
                    norm[j] = BFloat16(
                        Float32(BFloat16(partial[j])) * inv.load(idx=r) * Float32(g[j])
                    )
                offset = ((stages + tid % lanes // 8) * columns + r) * 64 + (
                    (tid % 8) ^ (r % 8)
                ) * 8
                operand.store(norm.load().to_vector(), idx=offset, alignment=16)
        iket.range_pop()
        p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
        for k in cutlass.range_constexpr(stages):
            p.mbarrier_arrive(full.subview(stages + k))
    if warp == 6:
        # Keep a distinct accumulator for each original split, even when
        # all four fit in one CTA. Split 3 has no shared-expert contribution.
        for k in cutlass.range_constexpr(stripes):
            if cta * stripes + k < 3:
                issue_projection(
                    weights,
                    operand,
                    tmem.load() + k * columns,
                    full,
                    k,
                    False,
                    8 // tp,
                    columns,
                )
        for k in cutlass.range_constexpr(stripes):
            issue_projection(
                weights,
                operand,
                tmem.load() + k * columns,
                full,
                stages + k,
                cta * stripes + k < 3,
                8 // tp,
                columns,
            )
        if p.elect_sync():
            p.tcgen05_commit(done)
    if warp < 4:
        wait(done)
        p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
        if cutlass.const_expr(ctas == 1):
            # TMEM holds four independent [128, 8] results. Sum in the
            # same order as the four-CTA path and multicast directly.
            val = p.tcgen05_ld(
                "32x32b", cutlass.inttoptr(tmem.load(), 6, Float32), num=32
            )
            p.tcgen05_wait(p.Tcgen05Wait.LOAD)
            for j in cutlass.range_constexpr(8):
                v = (val[j] + val[j + 8]) + (val[j + 16] + val[j + 24])
                publish_sum(v, mc, slot, rank, bid * 4 + warp, Int32(j), lane, rows, tp)
        else:
            for k in cutlass.range_constexpr(columns // 8):
                val = p.tcgen05_ld(
                    "32x32b", cutlass.inttoptr(tmem.load() + k * 8, 6, Float32), num=8
                )
                p.tcgen05_wait(p.Tcgen05Wait.LOAD)
                if cutlass.const_expr(rows == 64):
                    for j in cutlass.range_constexpr(2):
                        index = (2 * k + j) * 512 + cta * 128 + lane * 4
                        send_four(sums, index, partial_ready, warp, val, 4 * j, 1)
                else:
                    for j in cutlass.range_constexpr(min(8, rows - k * 8)):
                        send(
                            val[j],
                            sums,
                            (k * 8 + j) * 128 + cta * 32 + lane,
                            partial_ready,
                            warp,
                        )
        p.tcgen05_fence(p.Tcgen05Fence.BEFORE_THREAD_SYNC)
    # All 128 logical output stripes clear their previous TP slots.
    routed_words = stripes * tp // 4
    hidden_words = stripes * tp // 2
    for a in cutlass.range_constexpr((rows + 7) // 8):
        r = a * 8 + warp
        if r < rows:
            if wide & (bid < 8):
                scratch.store(Int32(EMPTY), idx=r * 1024 + 512 - bank + bid * 32 + lane)
            prev = (slot + TP_SLOTS - 1) % TP_SLOTS
            for j in cutlass.range_constexpr(routed_words):
                inbox.store(
                    Int32(EMPTY),
                    idx=r * layout.tail
                    + prev * layout.routed_slot
                    + (bid * routed_words + j) * 32
                    + lane,
                )
            for j in cutlass.range_constexpr(hidden_words):
                inbox.store(
                    Int32(EMPTY),
                    idx=r * layout.tail
                    + layout.routed
                    + prev * layout.hidden_slot
                    + (bid * hidden_words + j) * 32
                    + lane,
                )
    iket.range_push("tail.output")
    # For short rows the first warp can fetch the whole residual
    # before waiting for split-K. Keep the wide path's register lifetime short.
    if cutlass.const_expr(not wide):
        prefetched = cute.make_rmem_tensor((8,), BFloat16)
        if tid < rows * 4:
            v = residual.load(
                idx=tid // 4 * 4096 + (bid * 4 + tid % 4) * 8,
                vector_size=8,
                alignment=16,
            )
            for j in cutlass.range_constexpr(8):
                prefetched[j] = v[j]
    if cutlass.const_expr(ctas > 1):
        wait(partial_ready)
    if cutlass.const_expr(rows == 8 and ctas > 1):
        # One lane owns a complete multicast word. Each half-warp reduces one row.
        if warp < 4:
            r, col = tid // 16, (tid % 16) * 2
            i = r * 128 + col
            a = sums.load(idx=i, vector_size=2, alignment=8)
            b = sums.load(idx=i + 32, vector_size=2, alignment=8)
            c = sums.load(idx=i + 64, vector_size=2, alignment=8)
            d = sums.load(idx=i + 96, vector_size=2, alignment=8)
            lo = (a[0] + b[0]) + (c[0] + d[0])
            hi = (a[1] + b[1]) + (c[1] + d[1])
            publish_sum(lo, mc, slot, rank, bid, r, col, rows, tp, hi)
    elif cutlass.const_expr(rows == 64):
        for group in cutlass.range(warp, rows // 4, 8, unroll=1):
            values = reduce_four(sums, group * 512 + lane * 4, 128)
            for z in cutlass.range_constexpr(4):
                publish_sum(
                    values[z], mc, slot, rank, bid, group * 4 + z, lane, rows, tp
                )
    elif cutlass.const_expr(ctas > 1):
        for a in cutlass.range_constexpr((rows + 7) // 8):
            r = a * 8 + warp
            if r < rows:
                i = r * 128 + lane
                v = (sums.load(idx=i) + sums.load(idx=32 + i)) + (
                    sums.load(idx=64 + i) + sums.load(idx=96 + i)
                )
                publish_sum(v, mc, slot, rank, bid, r, lane, rows, tp)
    # All TMEM reads have finished. Release the allocation before polling peers.
    p.barrier_cta_sync()
    if warp == 6:
        p.tcgen05_dealloc(cutlass.inttoptr(tmem.load(), 6, Int32), ncols)
    if tid < rows * 4 * stripes:
        stripe = bid * stripes + tid // (rows * 4)
        r, vec = tid // 4 % rows, stripe * 4 + tid % 4
        if cutlass.const_expr(wide):
            vals = residual.load(idx=r * 4096 + vec * 8, vector_size=8, alignment=16)
        else:
            vals = prefetched
        mail = inbox.subview(output_offset(stripe, r, rows, tp))
        reduced = read_vector(mail, slot, tid % 4, 2048, tp, split_retry=True)
        vout = cute.make_rmem_tensor((8,), BFloat16)
        for j in cutlass.range_constexpr(8):
            vout[j] = BFloat16(Float32(BFloat16(reduced[j])) + Float32(vals[j]))
        result.store(vout.load().to_vector(), idx=r * 4096 + vec * 8, alignment=16)
    iket.range_pop()


@cute.jit
def batch_tail(
    latent_up: cute.Tensor,
    shared_down: cute.Tensor,
    inbox: cute.Tensor,
    shared: cute.Tensor,
    gamma: cute.Tensor,
    residual: cute.Tensor,
    epochs: cute.Tensor,
    scratch: cute.Tensor,
    result: cute.Tensor,
    mc: Int64,
    rank: Int32,
    stream: cuda.CUstream,
    rows: cutlass.Constexpr,
) -> None:
    lm = tensor_map.create_tensor_map_tiled_from_view(
        latent_up, (128, 64), swizzle=tensor_map.TensorMapSwizzle.s128b
    )
    sm = tensor_map.create_tensor_map_tiled_from_view(
        shared_down, (128, 64), swizzle=tensor_map.TensorMapSwizzle.s128b
    )
    tp = 2048 // cute.size(latent_up, mode=[1])
    ctas = projection_ctas(tp, rows)
    batch_tail_kernel(
        lm,
        sm,
        inbox,
        shared,
        gamma,
        residual,
        epochs,
        scratch,
        result,
        mc,
        rank,
        rows,
        tp,
    ).launch(
        grid=(32 * ctas, 1, 1),
        block=(256, 1, 1),
        cluster=(ctas, 1, 1),
        cooperative=True,
        use_pdl=True,
        stream=stream,
    )
