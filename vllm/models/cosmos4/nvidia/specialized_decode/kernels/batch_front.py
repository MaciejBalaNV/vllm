# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One O and one MoE projection weight pass for 2–64 rows.

From 16 rows onward, one CTA per token reduces and normalizes the projection.
The projection clusters consume the published BF16 vectors. The same
producers then join the remote latent gather or route selection.
"""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16, cute
from cutlass.cute.experimental import iket
from cutlass.experimental import cuda as tensor_map
from cutlass.experimental import primitives as p

from vllm.models.cosmos4.nvidia.specialized_decode.kernels.common import (
    EXPERT_PDL_MAX_ROWS,
    multicast,
    quant,
    wait,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.front import (
    STAGES,
    WORDS,
    latent_scale,
    output_front,
    project_front,
    reduce_and_stage,
    reduction_teams,
    select_top,
    stage_front,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.projection import (
    TILE,
    matvec,
    reduce_four,
    reduced,
    scatter_rows,
    send_four,
    warp_sum,
    weight_map,
    weights_in,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.receive import (
    fetch_normalized,
    read_rows,
    store_normalized,
)
from vllm.models.cosmos4.nvidia.specialized_decode.layout import (
    EMPTY,
    EPOCH_PERIOD,
    TP_SLOTS,
    MailboxLayout,
)


@cute.jit
def publish_input(
    inbox: cutlass.Array,
    slot: Int32,
    residual: cutlass.Array,
    post: cutlass.Array,
    norm: cutlass.Array,
    gamma: cutlass.Array,
    squares: cutlass.Array,
    tid: Int32,
    tp: cutlass.Constexpr,
) -> None:
    # Four independent 1024-channel reductions. Preserve the FP32 TP,
    # warp and shard reduction orders of the cluster implementation.
    iket.range_push("front.read_peers")
    # Load the local residual before polling the peer O projections.
    values = cute.make_rmem_tensor((32,), BFloat16)
    for j in cutlass.range_constexpr(4):
        col = (128 * j + tid) * 8
        v = residual.load(idx=col, vector_size=8, alignment=16)
        for k in cutlass.range_constexpr(8):
            values[8 * j + k] = v[k]
    acc = read_rows(inbox, slot, tid, 2048, 512, 4, tp)
    for j in cutlass.range_constexpr(4):
        col = (128 * j + tid) * 8
        ss = Float32(0)
        part = cute.make_rmem_tensor((8,), BFloat16)
        for k in cutlass.range_constexpr(8):
            x = BFloat16(Float32(values[8 * j + k]) + Float32(BFloat16(acc[8 * j + k])))
            values[8 * j + k] = x
            part[k] = x
            ss += Float32(x) * Float32(x)
        post.store(part.load().to_vector(), idx=col, alignment=16)
        ss = warp_sum(ss)
        if tid % 32 == 0:
            squares.store(ss, idx=4 * j + tid // 32)
    iket.range_pop()
    iket.range_push("front.cluster_rms")
    p.barrier_cta_sync(barrier_id=2, thread_count=128)
    sums = cute.make_rmem_tensor((4,), Float32)
    for j in cutlass.range_constexpr(4):
        s = squares.subview(j * 4)
        sums[j] = (s.load() + s.load(idx=1)) + (s.load(idx=2) + s.load(idx=3))
    total = (sums[0] + sums[1]) + (sums[2] + sums[3])
    inv = cute.math.rsqrt(total * Float32(1.0 / 4096) + Float32(1e-6))
    for j in cutlass.range_constexpr(4):
        col = (128 * j + tid) * 8
        g = gamma.load(idx=col, vector_size=8, alignment=16)
        shard = cute.make_rmem_tensor((8,), BFloat16)
        for k in cutlass.range_constexpr(8):
            shard[k] = values[8 * j + k]
        store_normalized(norm, col // 2, shard, g, inv)
    iket.range_pop()


@cute.jit
def stage_input(
    norm: cutlass.Array,
    operand: cutlass.Array,
    cta: Int32,
    tid: Int32,
    rows: cutlass.Constexpr,
    start: cutlass.Constexpr,
) -> None:
    t = tid % 128
    vec = cta * 128 + t
    # Only MMA operands include padding. TP mailboxes contain live rows.
    columns = ((rows + 15) // 16) * 16
    width = 4 if rows % 8 == 0 else 2 if rows % 4 == 0 else 1
    for j in cutlass.range(rows // (2 * width), unroll=1):
        r0 = j * 2 * width + tid // 128
        data = fetch_normalized(norm, r0 * 2048 + vec * 4, 2 * 2048, width)
        for a in cutlass.range_constexpr(width):
            r = r0 + 2 * a
            out = cute.make_rmem_tensor((8,), BFloat16)
            for k in cutlass.range_constexpr(8):
                out[k] = data[8 * a + k]
            offset = ((start + t // 8) * columns + r) * 64 + ((t % 8) ^ (r % 8)) * 8
            operand.store(out.load().to_vector(), idx=offset, alignment=16)
    p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)


@cute.jit
def send_rows(
    tm: Int32,
    done: cutlass.Array,
    dst: cutlass.Array,
    flags: cutlass.Array,
    tid: Int32,
    cta: Int32,
    rows: cutlass.Constexpr,
) -> None:
    # Each owner receives rows cta, cta+4, cta+8 and cta+12 together.
    wait(done)
    p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
    for i in cutlass.range_constexpr(rows // 16):
        data = p.tcgen05_ld("32x32b", cutlass.inttoptr(tm + i * 16, 6, Float32), num=16)
        p.tcgen05_wait(p.Tcgen05Wait.LOAD)
        for j in cutlass.range_constexpr(4):
            pos = i * 2048 + cta * 512 + tid * 4
            send_four(dst, pos, flags.subview(i), Int32(j), data, j, 4)
    p.tcgen05_fence(p.Tcgen05Fence.BEFORE_THREAD_SYNC)


@cute.jit
def publish_groups(
    sums: cutlass.Array,
    flags: cutlass.Array,
    tid: Int32,
    cta: Int32,
    tile: Int32,
    outputs: tuple,
    rows: cutlass.Constexpr,
    role: cutlass.Constexpr,
    tp: cutlass.Constexpr,
) -> None:
    layout = MailboxLayout(tp)
    # Branch once on the projection role. Bound code size to a single
    # 16-row group even at M=64. The owner handles four of those rows.
    scratch, base, q, sf, shared, squares, mc, latent, rank = outputs
    for chunk in cutlass.range((rows + 15) // 16, unroll=1):
        iket.range_push("split.wait_cluster")
        wait(flags.subview(chunk))
        iket.range_pop()
        values = reduce_four(sums, chunk * 2048 + tid * 4, 512)
        for z in cutlass.range_constexpr(4):
            j = chunk * 4 + z
            r = cta + j * 4
            if (rows % 16 == 0) | (r < rows):
                output_front(
                    tile,
                    tid,
                    values[z],
                    scratch,
                    base + r * 2 * WORDS,
                    q.subview(r * 2048),
                    sf.subview(r * 16),
                    shared.subview(r * (1536 // tp)),
                    squares.subview(j * 4),
                    mc + Int64(r * layout.inbox * 4),
                    latent,
                    rank,
                    tp,
                    role,
                )


@cute.kernel
def batch_front_kernel(
    ow: cutlass.GridConstant[tensor_map.TensorMap],
    fw: cutlass.GridConstant[tensor_map.TensorMap],
    attention: cutlass.Array,
    residual: cutlass.Array,
    gamma: cutlass.Array,
    bias: cutlass.Array,
    inbox: cutlass.Array,
    epochs: cutlass.Array,
    scratch: cutlass.Array,
    post: cutlass.Array,
    q: cutlass.Array,
    sf: cutlass.Array,
    ids: cutlass.Array,
    prob: cutlass.Array,
    shared: cutlass.Array,
    mc: Int64,
    rank: Int32,
    rows: cutlass.Constexpr,
    tp: cutlass.Constexpr,
) -> None:
    layout = MailboxLayout(tp)
    steps = 32 // tp
    local_blocks = 16 // tp
    tiles = 4 + local_blocks + 24 // tp
    # The wide split-K epilogue reduces 16 rows per cluster round.
    granularity = 16 if rows >= 16 else 8
    columns = (rows + granularity - 1) // granularity * granularity
    groups = columns // 4
    # Trade two weight slots for the wider operands and split-K partials.
    wide = rows >= 16
    # Use two CTAs per remote latent block at M>=32. This frees 24
    # more selectors, so top-16 needs at most two waves even at M=64.
    per_block = 2 if rows >= 32 else 4
    first_normalizer = tiles * 4
    first_selector = first_normalizer + (16 - local_blocks) * per_block
    reuse = rows > 32
    input_base = 0 if reuse else 8
    stages = 4 if reuse else (6 if rows > 16 else STAGES)
    second = 0 if reuse else groups
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane, cta, tile = tid % 32, bid % 4, bid // 4
    tmem = cutlass.Array(Int32, 1, space=cutlass.AddressSpace.smem)
    ncols = 512 if not wide else (128 if reuse else 2 * columns)
    if warp == 6:
        p.tcgen05_alloc(tmem, ncols)
        p.tcgen05_relinquish_alloc_permit()
    epoch = epochs.load(idx=bid)
    # The barriers fit in the alignment gap before the 1 KiB-aligned TMA ring.
    ready = cutlass.Array(Int64, 24, space=cutlass.AddressSpace.smem, alignment=8)
    done = cutlass.Array(Int64, 24, space=cutlass.AddressSpace.smem, alignment=8)
    weights = cutlass.Array(
        BFloat16, stages * TILE, space=cutlass.AddressSpace.smem, alignment=1024
    )
    operand = cutlass.Array(
        BFloat16,
        (16 if reuse else 24) * columns * 64,
        space=cutlass.AddressSpace.smem,
        alignment=1024,
    )
    barriers = groups + groups // 4 if wide else 2 * groups + rows
    arrived = cutlass.Array(
        Int64, barriers, space=cutlass.AddressSpace.smem, alignment=8
    )
    sums = cutlass.Array(
        Float32, (groups + second) * 512, space=cutlass.AddressSpace.smem, alignment=128
    )
    squares = cutlass.Array(
        Float32,
        groups * 4 if wide else rows * 8 + groups * 4,
        space=cutlass.AddressSpace.smem,
    )
    slot = epoch % TP_SLOTS
    prev = (slot + TP_SLOTS - 1) % TP_SLOTS
    latent = layout.o + slot * 2048
    base = (epoch & 1) * WORDS
    if tid < 24:
        p.mbarrier_init(
            ready.subview(tid),
            cutlass.select_(tid == 0, Int32(1 + steps * (16 if wide else 8)), Int32(1)),
        )
        p.mbarrier_init(done.subview(tid), 1)
    # Only the projection clusters receive the second split and the RMS sums.
    if (tid < groups) | ((tile < tiles) & (tid < barriers)):
        p.mbarrier_init(arrived.subview(tid), 1)
        if cutlass.const_expr(wide):
            size = cutlass.select_(tid < groups, Int32(2048), Int32(8192))
        else:
            size = cutlass.select_(tid < 2 * groups, Int32(2048), Int32(16))
        p.mbarrier_arrive_expect_tx(arrived.subview(tid), size)
    if warp == 4:
        p.prefetch_tensormap(ow.get_ptr())
        p.prefetch_tensormap(fw.get_ptr())
    p.fence_mbarrier_init()
    p.barrier_cta_sync()
    p.barrier_cluster_arrive_relaxed()
    p.barrier_cluster_wait()
    if warp == 4:
        weights_in(ow, weights, ready, done, tile, cta * steps, steps, 0, stages, 2)
    if tid < steps * (16 if wide else 8):
        p.griddepcontrol("wait")
        for a in cutlass.range_constexpr(rows // 2 if wide else rows):
            r = a * 2 + tid // (steps * 8) if cutlass.const_expr(wide) else a
            v = attention.load(
                idx=(r * 4 + cta) * (steps * 64) + (tid % (steps * 8)) * 8,
                vector_size=8,
                alignment=16,
            )
            operand.store(
                v,
                idx=(tid % (steps * 8) // 8 * columns + r) * 64
                + ((tid % 8) ^ (r % 8)) * 8,
                alignment=16,
            )
        p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
        p.mbarrier_arrive(ready)
    if (warp == 5) | (warp == 7):
        ident = lane + (warp - 5) * 16
        empty = (Int32(EMPTY),) * 4
        for j in cutlass.range_constexpr((rows + 3) // 4):
            r = j * 4 + ident // 16
            if r < rows:
                for plane in cutlass.range_constexpr(tp // 4):
                    offset = (plane * 128 + bid) * 64 + (ident % 16) * 4
                    inbox.store(
                        empty,
                        idx=r * layout.inbox + prev * layout.hidden_slot + offset,
                        alignment=16,
                    )
                if bid < 32:
                    inbox.store(
                        empty,
                        idx=r * layout.inbox
                        + layout.o
                        + prev * 2048
                        + bid * 64
                        + (ident % 16) * 4,
                        alignment=16,
                    )
                if bid < 14:
                    scratch.store(
                        (Int32(-1),) * 4,
                        idx=(r * 2 + 1 - (epoch & 1)) * WORDS
                        + bid * 64
                        + (ident % 16) * 4,
                        alignment=16,
                    )
    if warp == 6:
        matvec(weights, operand, ready, done, tmem.load(), steps, 0, stages, 2, columns)
    if tid < 128:
        scatter_rows(
            tmem.load(), done.subview(steps - 1), sums, arrived, tid, cta, rows
        )
        for j in cutlass.range_constexpr((rows + 3) // 4):
            r = cta + j * 4
            if r < rows:
                x = reduced(sums.subview(j * 512), arrived.subview(j), tid)
                bits = Int32(BFloat16(x).bitcast(Uint16))
                bits = cutlass.select_(bits == 0x8000, Int32(0), bits)
                adj = cute.arch.shuffle_sync_bfly(bits, 1)
                if tid % 2 == 0:
                    i = (
                        r * layout.inbox
                        + (slot * tp + rank) * 2048
                        + tile * 64
                        + tid // 2
                    )
                    multicast(mc + Int64(i * 4), bits | (adj << 16))
    if cutlass.const_expr(rows <= EXPERT_PDL_MAX_ROWS):
        # K3 can clear its inactive bank while the projections finish.
        p.griddepcontrol("launch_dependents")
    if cutlass.const_expr(wide):
        # The producer leaves a row ready until the next invocation clears it.
        # Keep these two banks disjoint from the router and shared up values.
        workspace = scratch.subview(rows * 2 * WORDS)
        norm = workspace.subview((epoch & 1) * rows * 2048)
        if (bid >= first_normalizer) & (bid < first_normalizer + rows) & (tid < 128):
            r = bid - first_normalizer
            publish_input(
                inbox.subview(r * layout.inbox),
                slot,
                residual.subview(r * 4096),
                post.subview(r * 4096),
                norm.subview(r * 2048),
                gamma,
                squares,
                tid,
                tp,
            )
        if tid < 64:
            for j in cutlass.range_constexpr((rows + 15) // 16):
                offset = j * 32768 + bid * 256 + (tid % 64) * 4
                if (rows % 16 == 0) | (offset < rows * 2048):
                    workspace.store(
                        (Int32(EMPTY),) * 4,
                        idx=(1 - (epoch & 1)) * rows * 2048 + offset,
                        alignment=16,
                    )
    if tile < tiles:
        if (warp == 4) & (tile >= 4 + local_blocks) & (not wide):
            wait(done.subview(steps - 1))
        if warp == 4:
            weights_in(
                fw, weights, ready, done, tile, cta * 16, stages, steps, stages, 2
            )
            if cutlass.const_expr(wide):
                if p.elect_sync():
                    for i in cutlass.range_constexpr((16 - stages) // 2):
                        p.cp_async_bulk_tensor_prefetch(
                            fw.get_ptr(),
                            [Int32(0), tile * 128, cta * 16 + stages + i * 2],
                            [],
                        )
            else:
                weights_in(
                    fw,
                    weights,
                    ready,
                    done,
                    tile,
                    cta * 16 + 8,
                    8,
                    steps + 8,
                    STAGES,
                    2,
                )
        if cutlass.const_expr(not wide) and warp == 6:
            stage_front(weights, ready, done, tmem, steps)
        if cutlass.const_expr(wide):
            iket.range_push("front.rows")
            stage_input(norm, operand, cta, tid, rows, input_base)
            iket.range_pop()
        else:
            if tid < 128 * reduction_teams(rows):
                iket.range_push("front.rows")
                reduce_and_stage(
                    inbox,
                    slot,
                    residual,
                    post,
                    operand,
                    gamma,
                    cta,
                    tid,
                    bid,
                    squares,
                    arrived.subview(2 * groups),
                    tp,
                    rows,
                    columns,
                )
                iket.range_pop()
        if cutlass.const_expr(reuse):
            # A published row already implies that O consumed its operand.
            # Wait for all four CTAs to finish reading O's split-K buffer
            # before scattering the second projection to those same addresses.
            p.barrier_cluster_arrive()
            p.barrier_cluster_wait()
        else:
            p.barrier_cta_sync()
        if cutlass.const_expr(wide):
            if warp == 4:
                weights_in(
                    fw,
                    weights,
                    ready,
                    done,
                    tile,
                    cta * 16 + stages,
                    16 - stages,
                    steps + stages,
                    stages,
                    2,
                )
            if warp == 6:
                rhs = operand.subview(input_base * columns * 64)
                matvec(
                    weights,
                    rhs,
                    ready,
                    done,
                    tmem.load() + columns,
                    16,
                    steps,
                    stages,
                    2,
                    columns,
                )
        elif warp == 6:
            project_front(weights, operand, ready, done, tmem, steps, columns)
        if tid < 128:
            if cutlass.const_expr(wide):
                dst = sums.subview(second * 512)
                flags = arrived.subview(groups)
                send_rows(
                    tmem.load() + columns,
                    done.subview(steps + 15),
                    dst,
                    flags,
                    tid,
                    cta,
                    columns,
                )
                outputs = scratch, base, q, sf, shared, squares, mc, latent, rank
                if tile < 4:
                    publish_groups(dst, flags, tid, cta, tile, outputs, rows, 0, tp)
                elif tile < 4 + local_blocks:
                    publish_groups(dst, flags, tid, cta, tile, outputs, rows, 4, tp)
                elif tile < 7 + local_blocks:
                    publish_groups(
                        dst, flags, tid, cta, tile, outputs, rows, 4 + local_blocks, tp
                    )
                else:
                    publish_groups(dst, flags, tid, cta, tile, outputs, rows, 11, tp)
            else:
                scatter_rows(
                    tmem.load() + columns,
                    done.subview(steps + 15),
                    sums.subview(second * 512),
                    arrived.subview(groups),
                    tid,
                    cta,
                    rows,
                )
                for j in cutlass.range_constexpr((rows + 3) // 4):
                    r = cta + j * 4
                    if r < rows:
                        v = reduced(
                            sums.subview((second + j) * 512),
                            arrived.subview(groups + j),
                            tid,
                        )
                        output_front(
                            tile,
                            tid,
                            v,
                            scratch,
                            base + r * 2 * WORDS,
                            q.subview(r * 2048),
                            sf.subview(r * 16),
                            shared.subview(r * (1536 // tp)),
                            squares.subview(rows * 8 + j * 4),
                            mc + Int64(r * layout.inbox * 4),
                            latent,
                            rank,
                            tp,
                        )
    elif bid < first_selector:
        # Each warp reads and quantizes a 128-channel block. Four contiguous
        # values per lane eliminate the shared-memory max reduction.
        remote = (bid - first_normalizer) // per_block
        block = cutlass.select_(
            remote < rank * local_blocks, remote, remote + local_blocks
        )
        first_row = (bid - first_normalizer) % per_block + warp * per_block
        for r in cutlass.range(first_row, rows, 8 * per_block, unroll=1):
            ix = r * layout.inbox + latent + block * 128 + lane * 4
            iket.range_push("front.latent_peers")
            values = cute.make_rmem_tensor((4,), Float32)
            pending = cutlass.Boolean(True)
            while pending:
                pending = cutlass.Boolean(False)
                data = inbox.load(idx=ix, vector_size=4, alignment=16, is_volatile=True)
                for k in cutlass.range_constexpr(4):
                    pending |= data[k] == Int32(EMPTY)
                    values[k] = Float32(Uint16(data[k]).bitcast(BFloat16))
            iket.range_pop()
            iket.range_push("front.quant_remote")
            peak = Float32(0)
            for k in cutlass.range_constexpr(4):
                peak = cute.arch.fmax(peak, cute.math.abs(values[k]))
            peak = p.redux_sync(peak, p.ReductionKind.FMAX, 0xFFFFFFFF, abs=True)
            scale = latent_scale(peak)
            out = cute.make_rmem_tensor((4,), Uint8)
            for k in cutlass.range_constexpr(4):
                out[k] = quant(values[k], scale).bitcast(Uint8)
            q.store(
                out.load().to_vector(),
                idx=r * 2048 + block * 128 + lane * 4,
                alignment=4,
            )
            if lane == 0:
                sf.store(scale, idx=r * 16 + block)
            iket.range_pop()
    elif bid < first_selector + rows:
        for r in cutlass.range(
            bid - first_selector, rows, 128 - first_selector, unroll=1
        ):
            p.barrier_cta_sync()
            if (rows != 8) | (tid < 256):
                select_top(
                    scratch,
                    bias,
                    ids.subview(r * 16),
                    prob.subview(r * 16),
                    base + r * 2 * WORDS,
                    tid,
                    sums,
                )
    p.barrier_cta_sync()
    if warp == 6:
        p.tcgen05_dealloc(cutlass.inttoptr(tmem.load(), 6, Int32), ncols)
    if tid == 0:
        epochs.store((epoch + 1) % EPOCH_PERIOD, idx=bid)


@cute.jit
def batch_front(
    ow: cute.Tensor,
    fw: cute.Tensor,
    attention: cute.Tensor,
    residual: cute.Tensor,
    gamma: cute.Tensor,
    bias: cute.Tensor,
    inbox: cute.Tensor,
    epochs: cute.Tensor,
    scratch: cute.Tensor,
    post: cute.Tensor,
    q: cute.Tensor,
    sf: cute.Tensor,
    ids: cute.Tensor,
    prob: cute.Tensor,
    shared: cute.Tensor,
    mc: Int64,
    rank: Int32,
    stream: cuda.CUstream,
    rows: cutlass.Constexpr,
) -> None:
    threads = max(256, 128 * reduction_teams(rows))
    batch_front_kernel(
        weight_map(ow),
        weight_map(fw),
        attention,
        residual,
        gamma,
        bias,
        inbox,
        epochs,
        scratch,
        post,
        q,
        sf,
        ids,
        prob,
        shared,
        mc,
        rank,
        rows,
        8192 // cute.size(ow, mode=[1]),
    ).launch(
        grid=(128, 1, 1),
        block=(threads, 1, 1),
        cluster=(4, 1, 1),
        cooperative=True,
        use_pdl=True,
        stream=stream,
    )
