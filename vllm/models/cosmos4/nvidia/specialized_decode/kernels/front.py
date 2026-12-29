# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused TP output projection, reduction, residual, RMSNorm and MoE front.

After O projection, 14 (TP4) or 9 (TP8) clusters refill their weight rings.
Four project the router, 4/2 project local latent rows and 6/3 project
shared up/gate. Another 12/14 clusters receive the remote latent blocks.
A single CTA selects the top 16 and normalizes the weights.
"""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16, cute
from cutlass.cute.experimental import iket
from cutlass.experimental import cuda as tensor_map
from cutlass.experimental import primitives as p

from vllm.models.cosmos4.nvidia.specialized_decode.kernels.common import (
    descriptor,
    multicast,
    quant,
    send,
    wait,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.projection import (
    TILE,
    matvec,
    reduced,
    scatter,
    warp_sum,
    weight_map,
    weights_in,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.receive import read_vector
from vllm.models.cosmos4.nvidia.specialized_decode.layout import (
    EMPTY,
    EPOCH_PERIOD,
    TP_SLOTS,
    MailboxLayout,
)

STAGES = 8
# Two banks of 512 router scores and 384 shared up values. Winners stay in SMEM.
WORDS = 512 + 384


@cute.jit
def poll(scratch: cutlass.Array, i: Int32) -> Float32:
    bits = scratch.load(idx=i, is_volatile=True)
    while bits == Int32(-1):
        bits = scratch.load(idx=i, is_volatile=True)
    return bits.bitcast(Float32)


@cute.jit
def put(scratch: cutlass.Array, i: Int32, x: Float32) -> None:
    p.store_ext(x.bitcast(Int32).ir_value(), scratch.subview(i), order="volatile")


@cute.jit
def rank_all(scores: cutlass.Array, winners: cutlass.Array, lane: Int32) -> None:
    # All ties and unusually concentrated routing can overflow the shortlist.
    # Select the largest remaining FP32 key, then the lowest ID at that key.
    vals = cute.make_rmem_tensor((16,), Float32)
    for i in cutlass.range_constexpr(16):
        vals[i] = scores.load(idx=i * 32 + lane)
    available = Int32(0xFFFF)
    for pos in cutlass.range(16, unroll=1):
        best = vals[0]
        for j in cutlass.range_constexpr(15):
            best = cute.arch.fmax(best, vals[j + 1])
        best = cute.arch.warp_redux_sync(best, "fmax")
        first = Int32(512)
        for j in cutlass.range_constexpr(16):
            match = (vals[j] == best) & ((available & (1 << j)) != 0)
            first = cutlass.select_((first == 512) & match, Int32(j * 32) + lane, first)
        win = cute.arch.warp_redux_sync(first, "min")
        if lane == 0:
            winners.store(win, idx=pos)
        # Keep previously selected -inf keys out of the tie break as well.
        if win % 32 == lane:
            available ^= Int32(1) << (win // 32)
        for j in cutlass.range_constexpr(16):
            vals[j] = cutlass.select_(
                lane + j * 32 == win, Float32(-float("inf")), vals[j]
            )


@cute.jit
def shortlist(k0: Float32, k1: Float32, tid: Int32, candidates: cutlass.Array) -> None:
    # Only the first eight warps participate in selection, including
    # when the projection CTAs use a larger block for the TP reduction.
    # Each warp samples the two highest distinct keys from each half.
    # The 16th largest sample lower-bounds the true 16th key. Equal peaks
    # can lower this bound, so keep every tie and handle overflow below.
    top = cutlass.Array(Float32, 32, space=cutlass.AddressSpace.smem, alignment=16)
    lane, warp = tid % 32, tid // 32
    for j in cutlass.range_constexpr(2):
        key = k0 if j == 0 else k1
        peak = cute.arch.warp_redux_sync(key, "fmax")
        second = cute.arch.warp_redux_sync(
            cutlass.select_(key == peak, Float32(-float("inf")), key), "fmax"
        )
        if lane == 0:
            top.store(peak, idx=j * 16 + warp)
            top.store(second, idx=j * 16 + 8 + warp)
    if tid == 0:
        candidates.store(Int32(0), idx=32)
    p.barrier_cta_sync(barrier_id=5, thread_count=256)
    mine = top.load(idx=lane)
    count = Int32(0)
    for i in cutlass.range_constexpr(8):
        quad = top.load(idx=i * 4, vector_size=4, alignment=16)
        for j in cutlass.range_constexpr(4):
            count += Int32(Float32(quad[j]) > mine)
    limit = cute.arch.warp_redux_sync(
        cutlass.select_(count < 16, mine, Float32(float("inf"))), "fmin"
    )

    # Reserve one contiguous run per warp with a single shared atomic.
    m0 = p.vote_sync(0xFFFFFFFF, k0 >= limit, p.VoteSync.BALLOT)
    m1 = p.vote_sync(0xFFFFFFFF, k1 >= limit, p.VoteSync.BALLOT)
    n0 = cute.arch.popc(m0)
    n = n0 + cute.arch.popc(m1)
    offset = Int32(0)
    if lane == 0:
        offset = cute.arch.atomic_add(
            candidates.data_ptr(32), n, sem="relaxed", scope="cta"
        )
    offset = cute.arch.shuffle_sync(offset, 0)
    lower = Int32(cute.arch.lanemask_lt())
    i0 = offset + cute.arch.popc(m0 & lower)
    i1 = offset + n0 + cute.arch.popc(m1 & lower)
    if (k0 >= limit) & (i0 < 32):
        candidates.store(tid, idx=i0)
    if (k1 >= limit) & (i1 < 32):
        candidates.store(tid + 256, idx=i1)
    p.barrier_cta_sync(barrier_id=5, thread_count=256)


@cute.jit
def rank_candidates(
    scores_tile: cutlass.Array,
    candidates: cutlass.Array,
    winners: cutlass.Array,
    lane: Int32,
    warp: Int32,
) -> None:
    size = candidates.load(idx=32)
    if size <= 32:
        # Warp w ranks candidates 4*w..4*w+3. One ballot counts all
        # candidates ahead of the chosen expert, including ties.
        expert = candidates.load(idx=cutlass.select_(lane < size, lane, Int32(0)))
        key = scores_tile.load(idx=expert)
        for i in cutlass.range_constexpr(4):
            pos = warp * 4 + i
            target = cute.arch.shuffle_sync(key, pos)
            idx = cute.arch.shuffle_sync(expert, pos)
            beats = (key > target) | ((key == target) & (expert < idx))
            rank = cute.arch.popc(
                p.vote_sync(0xFFFFFFFF, (lane < size) & beats, p.VoteSync.BALLOT)
            )
            if (lane == i) & (pos < size) & (rank < 16):
                winners.store(idx, idx=rank)
    elif warp == 0:
        rank_all(scores_tile, winners, lane)


@cute.jit
def select_top(
    scratch: cutlass.Array,
    bias: cutlass.Array,
    ids: cutlass.Array,
    prob: cutlass.Array,
    base: Int32,
    tid: Int32,
    scores_tile: cutlass.Array,
) -> None:
    # Split-K is done. Reuse its SMEM for the 512 biased keys and 512
    # original scores. Only the original sigmoid scores enter the weights.
    candidates = cutlass.Array(Int32, 33, space=cutlass.AddressSpace.smem, alignment=16)
    winners = cutlass.Array(Int32, 16, space=cutlass.AddressSpace.smem, alignment=16)
    lane, warp = tid % 32, tid // 32
    iket.range_push("front.scores")
    b0 = bias.load(idx=tid)
    b1 = bias.load(idx=tid + 256)
    lo = scratch.load(idx=base + tid, is_volatile=True)
    hi = scratch.load(idx=base + 256 + tid, is_volatile=True)
    while (lo == Int32(-1)) | (hi == Int32(-1)):
        lo = scratch.load(idx=base + tid, is_volatile=True)
        hi = scratch.load(idx=base + 256 + tid, is_volatile=True)
    iket.range_pop()
    iket.range_push("front.topk")
    raw0 = lo.bitcast(Float32)
    raw1 = hi.bitcast(Float32)
    # Graph padding can leave a row of NaNs in the dense residual. NaNs
    # fail every shortlist comparison and leave candidate IDs uninitialized.
    # Map only the ranking keys to -inf. Keep the original routing weights.
    k0 = cute.arch.fmax(raw0 + b0, Float32(-float("inf")))
    k1 = cute.arch.fmax(raw1 + b1, Float32(-float("inf")))
    scores_tile.store(raw0, idx=512 + tid)
    scores_tile.store(raw1, idx=768 + tid)
    scores_tile.store(k0, idx=tid)
    scores_tile.store(k1, idx=256 + tid)
    shortlist(k0, k1, tid, candidates)
    rank_candidates(scores_tile, candidates, winners, lane, warp)
    p.barrier_cta_sync(barrier_id=5, thread_count=256)
    if warp == 0:
        idx = winners.load(idx=lane % 16)
        raw = scores_tile.load(idx=512 + idx)
        total = warp_sum(cutlass.select_(lane < 16, raw, Float32(0)))
        if lane < 16:
            ids.store(idx, idx=lane)
            prob.store(raw / total * Float32(2.5), idx=lane)
    iket.range_pop()


@cute.jit
def latent_scale(peak: Float32) -> Float32:
    # vLLM's Blackwell input quantizer uses UE8M0. Round up by
    # clearing the mantissa after carrying any nonzero fraction.
    raw = cute.arch.fmax(peak / Float32(448), Float32(1e-10))
    return ((raw.bitcast(Int32) + Int32(0x7FFFFF)) & Int32(0x7F800000)).bitcast(Float32)


@cute.jit
def quantize_latent(
    block: Int32,
    tid: Int32,
    v: Float32,
    q: cutlass.Array,
    sf: cutlass.Array,
    workspace: cutlass.Array,
) -> None:
    value = Float32(BFloat16(v))
    peak = p.redux_sync(
        cute.math.abs(value), p.ReductionKind.FMAX, 0xFFFFFFFF, abs=True
    )
    if tid % 32 == 0:
        workspace.store(peak, idx=tid // 32)
    p.barrier_cta_sync(barrier_id=3, thread_count=128)
    for i in cutlass.range_constexpr(4):
        peak = cute.arch.fmax(peak, workspace.load(idx=i))
    scale = latent_scale(peak)
    q.store(quant(value, scale).bitcast(Uint8), idx=block * 128 + tid)
    if tid == 0:
        sf.store(scale, idx=block)


@cute.jit
def swiglu(gate: Float32, up: Float32) -> BFloat16:
    return BFloat16(gate / (Float32(1) + cute.math.exp(-gate)) * up)


@cute.jit
def output_front(
    tile: Int32,
    tid: Int32,
    v: Float32,
    scratch: cutlass.Array,
    base: Int32,
    q: cutlass.Array,
    sf: cutlass.Array,
    shared: cutlass.Array,
    workspace: cutlass.Array,
    mc: Int64,
    latent: cutlass.Array,
    rank: Int32,
    tp: cutlass.Constexpr,
    role: cutlass.Constexpr = None,
) -> None:
    local_blocks = 16 // tp
    selector = tile if cutlass.const_expr(role is None) else role
    if selector < 4:
        put(
            scratch,
            base + tile * 128 + tid,
            Float32(1) / (Float32(1) + cute.math.exp(-v)),
        )
    elif selector < 4 + local_blocks:
        block = rank * local_blocks + tile - 4
        # Zero-extension keeps every BF16 bit pattern distinct from EMPTY.
        word = Int32(BFloat16(v).bitcast(Uint16))
        multicast(mc + Int64((latent + block * 128 + tid) * 4), word)
        quantize_latent(block, tid, v, q, sf, workspace)
    elif cutlass.const_expr(tp == 8):
        # Adjacent lanes own up and gate. The odd lane writes their product.
        gate = Float32(BFloat16(v))
        up = cute.arch.shuffle_sync_bfly(gate, 1)
        if tid % 2 == 1:
            idx = (tile - 6) * 64 + tid // 2
            shared.store(swiglu(gate, up), idx=idx)
    elif selector < 11:
        put(scratch, base + 512 + (tile - 8) * 128 + tid, Float32(BFloat16(v)))
    else:
        idx = (tile - 11) * 128 + tid
        up = poll(scratch, base + 512 + idx)
        gate = Float32(BFloat16(v))
        shared.store(swiglu(gate, up), idx=idx)


def reduction_teams(rows: int) -> int:
    """Use four warp groups at M=8 so each group polls only two rows."""
    return 4 if rows == 8 else (2 if rows % 2 == 0 else 1)


@cute.jit
def reduce_and_stage(
    inbox: cutlass.Array,
    slot: Int32,
    residual: cutlass.Array,
    post: cutlass.Array,
    operand: cutlass.Array,
    gamma: cutlass.Array,
    cta: Int32,
    tid: Int32,
    bid: Int32,
    squares: cutlass.Array,
    ready: cutlass.Array,
    tp: cutlass.Constexpr,
    rows: cutlass.Constexpr = 1,
    columns: cutlass.Constexpr = 8,
) -> None:
    layout = MailboxLayout(tp)
    # Each CTA reads one quarter of the TP payload. Collect the row
    # statistics together so a single barrier serves the entire tile.
    # Each warp group keeps its interleaved rows in registers through RMS.
    teams = reduction_teams(rows)
    team = tid // 128
    tid = tid % 128
    vec = cta * 128 + tid
    g = gamma.load(idx=vec * 8, vector_size=8, alignment=16)
    count = rows // teams
    iket.range_push("front.read_peers")
    values = cute.make_rmem_tensor((count * 8,), BFloat16)
    values.fill(BFloat16(0))
    for j in cutlass.range_constexpr(count):
        r = teams * j + team
        v = residual.load(idx=r * 4096 + vec * 8, vector_size=8, alignment=16)
        acc = read_vector(inbox.subview(r * layout.inbox), slot, vec, 2048, tp)
        ss = Float32(0)
        result = cute.make_rmem_tensor((8,), BFloat16)
        for k in cutlass.range_constexpr(8):
            x = BFloat16(Float32(v[k]) + Float32(BFloat16(acc[k])))
            result[k] = x
            values[j * 8 + k] = x
            ss += Float32(x) * Float32(x)
        if bid < 4:
            post.store(result.load().to_vector(), idx=r * 4096 + vec * 8, alignment=16)
        ss = warp_sum(ss)
        if tid % 32 == 0:
            squares.store(ss, idx=r * 8 + tid // 32)
    iket.range_pop()
    iket.range_push("front.cluster_rms")
    p.barrier_cta_sync(barrier_id=2, thread_count=128 * teams)
    if tid < 4:
        for j in cutlass.range_constexpr(count):
            r = teams * j + team
            s = squares.subview(r * 8)
            part = (s.load(idx=0) + s.load(idx=1)) + (s.load(idx=2) + s.load(idx=3))
            send(Float32(part), s, 4 + cta, ready.subview(r), tid)
    for j in cutlass.range_constexpr(count):
        r = teams * j + team
        wait(ready.subview(r))
        s = squares.subview(r * 8)
        total = (s.load(idx=4) + s.load(idx=5)) + (s.load(idx=6) + s.load(idx=7))
        inv = cute.math.rsqrt(total * Float32(1.0 / 4096.0) + Float32(1e-6))
        vout = cute.make_rmem_tensor((8,), BFloat16)
        for k in cutlass.range_constexpr(8):
            vout[k] = BFloat16(Float32(values[j * 8 + k]) * inv * Float32(g[k]))
        offset = ((8 + tid // 8) * columns + r) * 64 + ((tid % 8) ^ (r % 8)) * 8
        operand.store(vout.load().to_vector(), idx=offset, alignment=16)
    iket.range_pop()
    p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)


@cute.jit
def stage_front(
    weights: cutlass.Array,
    ready: cutlass.Array,
    done: cutlass.Array,
    tmem: cutlass.Array,
    steps: cutlass.Constexpr,
) -> None:
    # Keep the first half of the second projection in columns 32..287.
    # Each committed pair releases two slots to the weight producer.
    iket.range_push("front.stage_tmem")
    for i in cutlass.range_constexpr(8):
        if cutlass.const_expr(i % 2 == 0):
            wait(ready.subview(steps + i))
            p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
        desc = descriptor(weights, (steps + i) % STAGES * TILE)
        if p.elect_sync():
            for j in cutlass.range_constexpr(4):
                addr = cutlass.inttoptr(tmem.load() + 32 + i * 32 + j * 8, 6, Int32)
                p.tcgen05_cp(p.Tcgen05CpShape.SHAPE_128X256B, addr, desc + j * 2)
            if cutlass.const_expr(i % 2 == 1):
                p.tcgen05_commit(done.subview(steps + i))
    iket.range_pop()


@cute.jit
def project_front(
    weights: cutlass.Array,
    operand: cutlass.Array,
    ready: cutlass.Array,
    done: cutlass.Array,
    tmem: cutlass.Array,
    steps: cutlass.Constexpr,
    columns: cutlass.Constexpr = 8,
) -> None:
    # The first eight slabs are in TMEM, the rest have refilled SMEM.
    # Two adjacent accumulators occupy columns 0..31 at most. The staged
    # weights start at 32, including for a nine-row tile padded to sixteen.
    desc = p.Tcgen05InstrDesc.build(
        c_dtype=Float32, a_dtype=BFloat16, b_dtype=BFloat16, m_dim=128, n_dim=columns
    )
    for i in cutlass.range_constexpr(16):
        b = descriptor(operand, (8 + i) * columns * 64)
        if cutlass.const_expr(i >= 8 and i % 2 == 0):
            iket.range_push("mma.wait", steps + i)
            wait(ready.subview(steps + i))
            iket.range_pop()
            p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
        if p.elect_sync():
            for j in cutlass.range_constexpr(4):
                if cutlass.const_expr(i < 8):
                    a = cutlass.inttoptr(tmem.load() + 32 + i * 32 + j * 8, 6, Int32)
                else:
                    a = descriptor(weights, (steps + i) % STAGES * TILE) + j * 2
                p.tcgen05_mma(
                    p.Tcgen05MMAKind.F16,
                    p.CTAGroup.CTA_1,
                    cutlass.inttoptr(tmem.load() + columns, 6, Int32),
                    a,
                    b + j * 2,
                    desc,
                    i != 0 or j != 0,
                )
    if p.elect_sync():
        p.tcgen05_commit(done.subview(steps + 15))


@cute.kernel
def front_kernel(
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
    tp: cutlass.Constexpr,
) -> None:
    layout = MailboxLayout(tp)
    steps = 32 // tp
    local_blocks = 16 // tp
    tiles = 4 + local_blocks + 24 // tp
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane, cta, tile = tid % 32, bid % 4, bid // 4
    weights = cutlass.Array(
        BFloat16, STAGES * TILE, space=cutlass.AddressSpace.smem, alignment=1024
    )
    operand = cutlass.Array(
        BFloat16, 24 * 512, space=cutlass.AddressSpace.smem, alignment=1024
    )
    ready = cutlass.Array(Int64, 24, space=cutlass.AddressSpace.smem, alignment=8)
    done = cutlass.Array(Int64, 24, space=cutlass.AddressSpace.smem, alignment=8)
    arrived = cutlass.Array(Int64, 3, space=cutlass.AddressSpace.smem, alignment=8)
    sums = cutlass.Array(Float32, 1024, space=cutlass.AddressSpace.smem, alignment=128)
    squares = cutlass.Array(Float32, 12, space=cutlass.AddressSpace.smem)
    tmem = cutlass.Array(Int32, 1, space=cutlass.AddressSpace.smem)
    epoch = epochs.load(idx=bid)
    slot = epoch % TP_SLOTS
    prev = (slot + TP_SLOTS - 1) % TP_SLOTS
    latent = layout.o + slot * 2048
    base = (epoch & 1) * WORDS
    if tid < 24:
        p.mbarrier_init(
            ready.subview(tid),
            cutlass.select_(tid == 0, Int32(steps * 8 + 1), Int32(1)),
        )
        p.mbarrier_init(done.subview(tid), 1)
    if tid == 2:
        p.mbarrier_init(arrived.subview(2), 1)
        p.mbarrier_arrive_expect_tx(arrived.subview(2), 16)
    if (tid < 2) & (cta == 0):
        p.mbarrier_init(arrived.subview(tid), 1)
        p.mbarrier_arrive_expect_tx(arrived.subview(tid), 512 * 4)
    if warp == 6:
        p.tcgen05_alloc(tmem, 512)
        p.tcgen05_relinquish_alloc_permit()
    if warp == 4:
        p.prefetch_tensormap(ow.get_ptr())
        p.prefetch_tensormap(fw.get_ptr())
    p.fence_mbarrier_init()
    p.barrier_cta_sync()
    p.barrier_cluster_arrive_relaxed()
    p.barrier_cluster_wait()
    if warp == 4:
        weights_in(ow, weights, ready, done, tile, cta * steps, steps, 0, STAGES, 2)
    if tid < steps * 8:
        # K1 may still be completing paged attention. O weights are independent.
        p.griddepcontrol("wait")
        v = attention.load(
            idx=cta * (steps * 64) + tid * 8, vector_size=8, alignment=16
        )
        operand.store(v, idx=tid // 8 * 512 + tid % 8 * 8, alignment=16)
        p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
        p.mbarrier_arrive(ready)
    if warp == 7:
        for j in cutlass.range_constexpr(tp // 2):
            inbox.store(
                Int32(EMPTY),
                idx=prev * layout.hidden_slot + (bid * (tp // 2) + j) * 32 + lane,
            )
        i = bid * 32 + lane
        if i < 2048:
            inbox.store(Int32(EMPTY), idx=layout.o + prev * 2048 + i)
        if i < WORDS:
            scratch.store(Int32(-1), idx=(1 - (epoch & 1)) * WORDS + i)
    if warp == 6:
        matvec(weights, operand, ready, done, tmem.load(), steps, 0, STAGES, 2)
    if tid < 128:
        scatter(tmem.load(), done.subview(steps - 1), sums, arrived, cta, tid)
        if cta == 0:
            x = reduced(sums, arrived, tid)
            bits = Int32(BFloat16(x).bitcast(Uint16))
            bits = cutlass.select_(bits == 0x8000, Int32(0), bits)
            other = cute.arch.shuffle_sync_bfly(bits, 1)
            if tid % 2 == 0:
                i = (slot * tp + rank) * 2048 + tile * 64 + tid // 2
                multicast(mc + Int64(i * 4), bits | (other << 16))
    # K3 can initialize its barriers before the router and latent producers finish.
    p.griddepcontrol("launch_dependents")
    if tile < tiles:
        # Give routing and remote latent publication first use of the TMA queue.
        if (warp == 4) & (tile >= 4 + local_blocks):
            wait(done.subview(steps - 1))
        if warp == 4:
            weights_in(fw, weights, ready, done, tile, cta * 16, 8, steps, STAGES, 2)
            weights_in(
                fw, weights, ready, done, tile, cta * 16 + 8, 8, steps + 8, STAGES, 2
            )
        # Move the first 512 BF16 K elements to TMEM columns 32..287.
        # The TMA warp refills each released pair while the epilogue warps
        # reduce O across TP ranks. Columns 0 and 8 hold the two accumulators.
        if warp == 6:
            stage_front(weights, ready, done, tmem, steps)
        if tid < 128:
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
                arrived.subview(2),
                tp,
            )
        p.barrier_cta_sync()
        if warp == 6:
            project_front(weights, operand, ready, done, tmem, steps)
        if tid < 128:
            scatter(
                tmem.load() + 8,
                done.subview(steps + 15),
                sums.subview(512),
                arrived.subview(1),
                cta,
                tid,
            )
            if cta == 0:
                v = reduced(sums.subview(512), arrived.subview(1), tid)
                output_front(
                    tile,
                    tid,
                    v,
                    scratch,
                    base,
                    q,
                    sf,
                    shared,
                    squares.subview(8),
                    mc,
                    latent,
                    rank,
                    tp,
                )
    elif tile < tiles + 16 - local_blocks:
        # One consumer per remote 128-row block. Skip this rank's
        # local blocks, which the projection leaders quantize directly.
        if (cta == 0) & (tid < 128):
            iket.range_push("front.latent_peers")
            remote = tile - tiles
            block = cutlass.select_(
                remote < rank * local_blocks, remote, remote + local_blocks
            )
            ix = latent + block * 128 + tid
            word = inbox.load(idx=ix, is_volatile=True)
            while word == Int32(EMPTY):
                word = inbox.load(idx=ix, is_volatile=True)
            iket.range_pop()
            v = Float32(Uint16(word).bitcast(BFloat16))
            quantize_latent(block, tid, v, q, sf, squares.subview(8))
    elif bid == (tiles + 16 - local_blocks) * 4:
        p.barrier_cta_sync()
        select_top(scratch, bias, ids, prob, base, tid, sums)
    p.barrier_cta_sync()
    if warp == 6:
        p.tcgen05_dealloc(cutlass.inttoptr(tmem.load(), 6, Int32), 512)
    if tid == 0:
        epochs.store((epoch + 1) % EPOCH_PERIOD, idx=bid)


@cute.jit
def front(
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
) -> None:
    om, fm = weight_map(ow), weight_map(fw)
    front_kernel(
        om,
        fm,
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
        8192 // cute.size(ow, mode=[1]),
    ).launch(
        grid=(128, 1, 1),
        block=(256, 1, 1),
        cluster=(4, 1, 1),
        cooperative=True,
        use_pdl=True,
        stream=stream,
    )
