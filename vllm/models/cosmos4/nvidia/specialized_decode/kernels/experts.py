# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""B=1 Ultra routed experts, with one TP shard on each Blackwell GPU.

Each selected expert has two four-CTA clusters in FC1.
In FC2 each owns 64 output rows. TP4 splits the first up/gate pair across
clusters. At TP8 each cluster owns a complete pair.
"""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64, Uint8, Uint16, cute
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
from vllm.models.cosmos4.nvidia.specialized_decode.layout import (
    EMPTY,
    EPOCH_CYCLE,
    TP_SLOTS,
)

STAGES = 6
# Keep the same index in both planes. Only tile zero uses the up plane.
PLANE = 16 * 3
BANK_TILES = 2 * PLANE
TILE = 128 * 128


@cute.jit
def fc1_map(w1: cute.Tensor) -> tensor_map.TensorMap:
    """Load a full 128-row tile, letting TMA zero-fill the padded rows at TP8."""
    if cutlass.const_expr(cute.size(w1, mode=[2]) == 512):
        # The packed tensor is [expert, K block, up/gate, 256, 128].
        # Expose 192 rows per projection but keep the padded strides. Fold
        # expert and K block together so both TP sizes use four coordinates.
        ptr = w1.iterator
        assert isinstance(ptr, cute.Pointer)
        return tensor_map.create_tensor_map_tiled(
            global_address=ptr.toint(),
            dtype=Uint8,
            global_dims=[128, 192, 2, cute.size(w1, mode=[0]) * 16],
            global_strides=[8, 256 * 8, 512 * 8],
            box_dims=[128, 128, 1, 1],
            swizzle=tensor_map.TensorMapSwizzle.s128b,
        )
    return tensor_map.create_tensor_map_tiled_from_view(
        w1, (1, 1, 128, 128), swizzle=tensor_map.TensorMapSwizzle.s128b
    )


@cute.jit
def fc1_coords(
    tile: Int32, k: Int32, expert: Int32, blocks: cutlass.Constexpr
) -> tuple[Int32, Int32, Int32, Int32]:
    if cutlass.const_expr(blocks == 2):
        return (Int32(0), tile % 2 * 128, tile // 2, expert * 16 + k)
    return (Int32(0), tile * 128, k, expert)


@cute.jit
def fc1_tile(cta: Int32, group: cutlass.Constexpr, blocks: cutlass.Constexpr) -> Int32:
    if cutlass.const_expr(blocks == 2):
        return cta // 4 + group * blocks
    # TP4 up rows are 0..2, gate rows are 3..5. Both clusters work on the
    # first activation. Each owns both halves of its remaining activation.
    if cutlass.const_expr(group == 0):
        return cta // 4 * 3
    return cta // 4 + 1 + (group - 1) * 3


@cute.jit
def weight_producer(
    w1: tensor_map.TensorMap,
    w2: tensor_map.TensorMap,
    weights: cutlass.Array,
    full: cutlass.Array,
    done: cutlass.Array,
    ids: cutlass.Array,
    pair_id: Int32,
    cta: Int32,
    blocks: cutlass.Constexpr,
) -> None:
    # w1 stores up then gate. Each padded 128-channel block has a matching w2 slice.
    # There is a distinct completion barrier for every MMA. The epilogue
    # and TMA issuer can observe it independently without a phase race.
    expert = ids.load(idx=pair_id)
    down_ids = []
    for j in cutlass.range_constexpr(4):
        down_ids.append(ids.load(idx=cta % 4 * 4 + j))
    for i in cutlass.range_constexpr(6 * blocks):
        if cutlass.const_expr(i >= STAGES):
            iket.range_push("weights.wait_slot", i)
            wait(done.subview(i - STAGES))
            iket.range_pop()
        if p.elect_sync():
            p.mbarrier_arrive_expect_tx(full.subview(i), TILE)
            if cutlass.const_expr(i < 4 * blocks):
                tile = fc1_tile(cta, i // 4, blocks)
                kg = cta % 4 * 4 + i % 4
                p.cp_async_bulk_tensor_shared_cta_global(
                    weights.subview(i % STAGES * TILE),
                    w1.get_ptr(),
                    fc1_coords(tile, kg, expert, blocks),
                    full.subview(i),
                )
            else:
                # Stack two experts' 64 output rows in one M128 MMA.
                row = (pair_id * 2 + cta // 4) * 64
                for h in cutlass.range_constexpr(2):
                    p.cp_async_bulk_tensor_shared_cta_global(
                        weights.subview(i % STAGES * TILE + h * (TILE // 2)),
                        w2.get_ptr(),
                        (
                            Int32(0),
                            row,
                            Int32((i - 4 * blocks) // 2),
                            down_ids[i % 2 * 2 + h],
                        ),
                        full.subview(i),
                    )


@cute.jit
def read_tile(
    act: cutlass.Array, scales: cutlass.Array, idx: Int32, lane: Int32
) -> tuple[Int32, Float32]:
    word = act.load(idx=idx * 32 + lane, is_volatile=True)
    scale = scales.load(idx=idx, is_volatile=True)
    while (word == Int32(EMPTY)) | (scale < Float32(0)):
        word = act.load(idx=idx * 32 + lane, is_volatile=True)
        scale = scales.load(idx=idx, is_volatile=True)
    return word, scale


@cute.jit
def input_producer(
    x: cutlass.Array,
    b: cutlass.Array,
    act: cutlass.Array,
    act_scale: cutlass.Array,
    b_ready: cutlass.Array,
    b_scale: cutlass.Array,
    epoch: Int32,
    cta: Int32,
    lane: Int32,
    blocks: cutlass.Constexpr,
) -> None:
    # The token occupies column zero of an N=8 MMA. Each K block has
    # a dedicated B tile. All 32 lanes write one 128-byte token row.
    for k in cutlass.range_constexpr(4):
        b.store(x.load(idx=(cta % 4 * 4 + k) * 32 + lane), idx=k * 256 + lane)
    p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
    p.mbarrier_arrive(b_ready)
    # Read four experts at once. Each 32-bit data word is its own flag.
    for k in cutlass.range_constexpr(blocks):
        iket.range_push("activation.wait", k)
        first = (epoch & 1) * BANK_TILES + cta % 4 * (4 * blocks) + k
        # While FC1 is still producing the first tile, poll a single scale
        # instead of rereading all four payloads. Each word still needs its
        # own readiness check, since the scale can arrive before the data.
        if cutlass.const_expr(k == 0):
            waiting = cutlass.Boolean(True)
            while waiting:
                waiting = act_scale.load(idx=first, is_volatile=True) < Float32(0)
        values = cute.make_rmem_tensor((4,), Int32)
        pending = cutlass.Boolean(True)
        sf = Float32(0)
        while pending:
            sf = act_scale.load(idx=first + (lane % 4) * blocks, is_volatile=True)
            pending = sf < Float32(0)
            for h in cutlass.range_constexpr(4):
                word = act.load(idx=(first + h * blocks) * 32 + lane, is_volatile=True)
                values[h] = word
                pending |= word == Int32(EMPTY)
        iket.range_pop()
        if lane < 4:
            b_scale.store(sf, idx=k * 4 + lane)
        for h in cutlass.range_constexpr(4):
            b.store(
                values[h],
                idx=(4 + 2 * k + h // 2) * 256 + (h % 2) * 32 + (lane ^ (4 * (h % 2))),
            )
        p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
        p.mbarrier_arrive(b_ready.subview(1 + k * 2))
        p.mbarrier_arrive(b_ready.subview(2 + k * 2))


@cute.jit
def mma_stream(
    tmem: Int32,
    weights: cutlass.Array,
    b: cutlass.Array,
    full: cutlass.Array,
    done: cutlass.Array,
    b_ready: cutlass.Array,
    blocks: cutlass.Constexpr,
) -> None:
    desc = p.Tcgen05InstrDesc.build(
        c_dtype=Float32, a_dtype=Float8E4M3FN, b_dtype=Float8E4M3FN, m_dim=128, n_dim=8
    )
    for i in cutlass.range_constexpr(6 * blocks):
        iket.range_push("mma.wait_weight", i)
        wait(full.subview(i))
        iket.range_pop()
        if cutlass.const_expr(i == 0 or i >= 4 * blocks):
            iket.range_push("mma.wait_input", i)
            wait(b_ready.subview(0 if i == 0 else i - 4 * blocks + 1))
            iket.range_pop()
        p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
        da = descriptor(weights, i % STAGES * TILE)
        db = descriptor(b, (i % 4 if i < 4 * blocks else 4 + i - 4 * blocks) * 256)
        acc = cutlass.inttoptr(tmem + i * 8, 6, Int32)
        # Independent FP32 dot per 128-wide K block, four K32 instructions.
        if p.elect_sync():
            for k in cutlass.range_constexpr(4):
                p.tcgen05_mma(
                    p.Tcgen05MMAKind.F8F6F4,
                    p.CTAGroup.CTA_1,
                    acc,
                    da + k * 2,
                    db + k * 2,
                    desc,
                    k != 0,
                )
            p.tcgen05_commit(done.subview(i))


@cute.jit
def dot(
    tmem: Int32,
    done: cutlass.Array,
    tid: Int32,
    i: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
) -> Float32:
    wait(done.subview(i))
    p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
    v = p.tcgen05_ld("32x32b", cutlass.inttoptr(tmem + i * 8, 6, Float32), num=2)
    p.tcgen05_wait(p.Tcgen05Wait.LOAD)
    if cutlass.const_expr(i < 4 * blocks):
        return v[0]
    return cutlass.select_(tid < 64, v[0], v[1])


@cute.jit
def epilogue(
    tmem: Int32,
    done: cutlass.Array,
    ids: cutlass.Array,
    prob: cutlass.Array,
    xs: cutlass.Array,
    s1: cutlass.Array,
    s2: cutlass.Array,
    b_scale: cutlass.Array,
    parts: cutlass.Array,
    fc1_bar: cutlass.Array,
    sums: cutlass.Array,
    fc2_bar: cutlass.Array,
    pair_id: Int32,
    cta: Int32,
    tid: Int32,
    blocks: cutlass.Constexpr,
) -> None:
    # Undo FlashInfer's epilogue_tile_m=64 shuffle, independently in each 16 rows.
    row = (tid // 16) * 16 + (tid % 8) * 2 + (tid % 16) // 8
    expert = ids.load(idx=pair_id)
    # Start both FC2 scale lookups before waiting for the first FC1 result.
    # Each half of the CTA folds a different pair of experts.
    down_scale = []
    down_prob = []
    for j in cutlass.range_constexpr(2):
        slot = cta % 4 * 4 + j * 2 + tid // 64
        e = ids.load(idx=slot)
        down_prob.append(prob.load(idx=slot))
        for k in cutlass.range_constexpr(blocks):
            down_scale.append(s2.load(idx=(e * 16 + pair_id) * blocks + k))
    for group in cutlass.range_constexpr(blocks):
        iket.range_push("fc1.drain", group)
        partial = Float32(0)
        for k in cutlass.range_constexpr(4):
            kg = cta % 4 * 4 + k
            ws = s1.load(
                idx=(expert * (2 * blocks) + fc1_tile(cta, group, blocks)) * 16 + kg
            )
            partial += dot(tmem, done, tid, group * 4 + k, blocks) * (
                xs.load(idx=kg) * ws
            )
        # CTA 0 reduces the first tile. CTA 1 gets both up and gate for its own tile.
        dest = 0 if blocks == 3 and group == 0 else 1
        slot = 1 if group == blocks - 1 else 0
        send(
            partial,
            parts,
            slot * 512 + cta % 4 * 128 + row,
            fc1_bar.subview(slot),
            Int32(dest),
        )
        iket.range_pop()
    pair = Float32(0)
    iket.range_push("fc2.drain")
    for j in cutlass.range_constexpr(2):
        value = Float32(0)
        for k in cutlass.range_constexpr(blocks):
            ws = down_scale[j * blocks + k]
            raw = dot(tmem, done, tid, 4 * blocks + 2 * k + j, blocks)
            value += raw * (ws * b_scale.load(idx=2 * (2 * k + j) + tid // 64))
        pair += Float32(BFloat16(value)) * down_prob[j]
    # Scatter 16-channel stripes across the four CTAs. Each receives eight
    # weighted pairs, so combine and multicast are entirely cluster local.
    send(pair, sums, (cta % 4 * 2 + tid // 64) * 16 + row % 16, fc2_bar, row % 64 // 16)
    p.tcgen05_fence(p.Tcgen05Fence.BEFORE_THREAD_SYNC)
    iket.range_pop()


@cute.jit
def quant_scale(vals: cute.Tensor) -> Float32:
    peak = Float32(0)
    for i in cutlass.range_constexpr(4):
        peak = cute.arch.fmax(peak, cute.math.abs(vals[i]))
    peak = p.redux_sync(peak, p.ReductionKind.FMAX, 0xFFFFFFFF, abs=True)
    return cute.arch.fmax(peak / Float32(448.0), Float32(1.1754943508222875e-38))


@cute.jit
def reduce_split_k(
    parts: cutlass.Array, fc1_bar: cutlass.Array, lane: Int32, slot: cutlass.Constexpr
) -> cute.Tensor:
    iket.range_push("activation.wait_split_k", slot)
    wait(fc1_bar.subview(slot))
    iket.range_pop()
    y = cute.make_rmem_tensor((4,), Float32)
    base = slot * 512 + lane * 4
    a = parts.load(idx=base, vector_size=4, alignment=16)
    b = parts.load(idx=base + 128, vector_size=4, alignment=16)
    c = parts.load(idx=base + 256, vector_size=4, alignment=16)
    d = parts.load(idx=base + 384, vector_size=4, alignment=16)
    for i in cutlass.range_constexpr(4):
        y[i] = (a[i] + c[i]) + (b[i] + d[i])
    return y


@cute.jit
def publish_tile(
    y: cute.Tensor,
    scale: Float32,
    act: cutlass.Array,
    act_scale: cutlass.Array,
    idx: Int32,
    lane: Int32,
) -> None:
    packed = Int32(0)
    for i in cutlass.range_constexpr(4):
        packed |= Int32(quant(y[i], scale).bitcast(Uint8)) << (8 * i)
    # EMPTY decodes to signed zeros in both FP8x4 and BF16x2.
    packed = cutlass.select_(packed == Int32(EMPTY), Int32(0), packed)
    p.store_ext(packed.ir_value(), act.subview(idx * 32 + lane), order="volatile")
    if lane == 0:
        p.store_ext(scale.ir_value(), act_scale.subview(idx), order="volatile")


@cute.jit
def rounded_gate(x: Float32, scale: Float32) -> Float32:
    value = Float32(quant(x, scale)) * scale
    return value / (Float32(1) + cute.math.exp(-value))


@cute.jit
def activate(
    parts: cutlass.Array,
    fc1_bar: cutlass.Array,
    act: cutlass.Array,
    act_scale: cutlass.Array,
    epoch: Int32,
    pair_id: Int32,
    cta: Int32,
    lane: Int32,
    blocks: cutlass.Constexpr,
) -> None:
    first = reduce_split_k(parts, fc1_bar, lane, 0)
    scale = quant_scale(first)
    idx = (epoch & 1) * BANK_TILES + pair_id * blocks
    if (blocks == 3) & (cta == 0):
        publish_tile(first, scale, act, act_scale, idx + PLANE, lane)
    else:
        up = cute.make_rmem_tensor((4,), Float32)
        gate = cute.make_rmem_tensor((4,), Float32)
        if (blocks == 3) & (cta == 4):
            # Finish the local gate while the other cluster publishes up.
            iket.range_push("activation.gate")
            for i in cutlass.range_constexpr(4):
                gate[i] = rounded_gate(first[i], scale)
            iket.range_pop()
            iket.range_push("activation.wait_up")
            packet, up_scale = read_tile(act, act_scale, idx + PLANE, lane)
            iket.range_pop()
            for i in cutlass.range_constexpr(4):
                up[i] = (
                    Float32(Uint8(packet >> (8 * i)).bitcast(Float8E4M3FN)) * up_scale
                )
        else:
            idx += (blocks - 2) + cta // 4
            for i in cutlass.range_constexpr(4):
                up[i] = Float32(quant(first[i], scale)) * scale
            second = reduce_split_k(parts, fc1_bar, lane, 1)
            gate_scale = quant_scale(second)
            iket.range_push("activation.gate")
            for i in cutlass.range_constexpr(4):
                gate[i] = rounded_gate(second[i], gate_scale)
            iket.range_pop()
        iket.range_push("activation.swiglu")
        y = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(4):
            y[i] = gate[i] * up[i]
        publish_tile(y, quant_scale(y), act, act_scale, idx, lane)
        iket.range_pop()


@cute.jit
def combine(
    sums: cutlass.Array,
    fc2_bar: cutlass.Array,
    out: cutlass.Array,
    mc: Int64,
    rank: Int32,
    epoch: Int32,
    bid: Int32,
    lane: Int32,
    push: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
) -> None:
    iket.range_push("combine.wait_pairs")
    wait(fc2_bar)
    iket.range_pop()
    iket.range_push("combine.emit")
    v = Float32(0)
    for peer in cutlass.range_constexpr(8):
        v += sums.load(idx=peer * 16 + lane % 16)
    bits = Int32(BFloat16(v).bitcast(Uint16))
    bits = cutlass.select_(bits == 0x8000, Int32(0), bits)
    odd = cute.arch.shuffle_sync_bfly(bits, 1)
    if (lane < 16) & (lane % 2 == 0):
        word = bits | (odd << 16)
        index = bid * 8 + lane // 2
        if cutlass.const_expr(push):
            tp = 8 if blocks == 2 else 4
            multicast(
                mc + Int64((((epoch % TP_SLOTS) * tp + rank) * 1024 + index) * 4), word
            )
        else:
            out.store(word, idx=index)
    iket.range_pop()


@cute.kernel
def routed_kernel(
    w1: cutlass.GridConstant[tensor_map.TensorMap],
    w2: cutlass.GridConstant[tensor_map.TensorMap],
    s1: cutlass.Array,
    s2: cutlass.Array,
    x: cutlass.Array,
    xs: cutlass.Array,
    ids: cutlass.Array,
    prob: cutlass.Array,
    act: cutlass.Array,
    act_scale: cutlass.Array,
    epochs: cutlass.Array,
    out: cutlass.Array,
    mc: Int64,
    rank: Int32,
    push: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
) -> None:
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tid % 32
    # cta runs from 0 to 7 across two adjacent four-CTA hardware clusters.
    pair_id, cta = bid // 8, bid % 8
    weights = cutlass.Array(
        Uint8, TILE * STAGES, space=cutlass.AddressSpace.smem, alignment=1024
    )
    operands = cutlass.Array(
        Int32, 10 * 256, space=cutlass.AddressSpace.smem, alignment=1024
    )
    parts = cutlass.Array(
        Float32, 2 * 4 * 128, space=cutlass.AddressSpace.smem, alignment=128
    )
    sums = cutlass.Array(
        Float32, 8 * 16, space=cutlass.AddressSpace.smem, alignment=128
    )
    full = cutlass.Array(
        Int64, 6 * blocks, space=cutlass.AddressSpace.smem, alignment=8
    )
    done = cutlass.Array(
        Int64, 6 * blocks, space=cutlass.AddressSpace.smem, alignment=8
    )
    b_ready = cutlass.Array(Int64, 7, space=cutlass.AddressSpace.smem, alignment=8)
    fc1_bar = cutlass.Array(Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    fc2_bar = cutlass.Array(Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    tmem = cutlass.Array(Int32, 1, space=cutlass.AddressSpace.smem)
    scales = cutlass.Array(Float32, 12, space=cutlass.AddressSpace.smem)
    generation = cutlass.Array(Int32, 1, space=cutlass.AddressSpace.smem)
    if tid < 6 * blocks:
        p.mbarrier_init(full.subview(tid), 1)
        p.mbarrier_init(done.subview(tid), 1)
    if tid < 7:
        p.mbarrier_init(b_ready.subview(tid), 32)
    if tid == 0:
        generation.store(epochs.load(idx=bid))
        p.mbarrier_init(fc1_bar, 1)
        p.mbarrier_init(fc1_bar.subview(1), 1)
        p.mbarrier_init(fc2_bar, 1)
        if (cta % 4 == 1) | ((blocks == 3) & (cta % 4 == 0)):
            p.mbarrier_arrive_expect_tx(fc1_bar, 4 * 128 * 4)
        if cta % 4 == 1:
            p.mbarrier_arrive_expect_tx(fc1_bar.subview(1), 4 * 128 * 4)
        p.mbarrier_arrive_expect_tx(fc2_bar, 8 * 16 * 4)
    if warp == 6:
        p.tcgen05_alloc(tmem, 256)
        p.tcgen05_relinquish_alloc_permit()
    if warp == 4:
        p.prefetch_tensormap(w1.get_ptr())
        p.prefetch_tensormap(w2.get_ptr())
    p.fence_mbarrier_init()
    p.barrier_cta_sync()
    epoch = generation.load()
    p.barrier_cluster_arrive_relaxed()
    p.barrier_cluster_wait()
    if (warp == 3) & (cta % 4 < blocks):
        # Opposite bank is idle until the next serialized invocation.
        nxt = (
            (1 - (epoch & 1)) * BANK_TILES
            + pair_id * blocks
            + cta % 4
            + (1 - cta // 4) * PLANE
        )
        act.store(Int32(EMPTY), idx=nxt * 32 + lane)
        if lane == 0:
            act_scale.store(Float32(-1), idx=nxt)
    # Static setup can overlap K2. All input and expert-ID reads follow the wait.
    p.griddepcontrol("wait")
    if warp == 4:
        weight_producer(w1, w2, weights, full, done, ids, pair_id, cta, blocks)
    if warp == 5:
        input_producer(
            x, operands, act, act_scale, b_ready, scales, epoch, cta, lane, blocks
        )
    if warp == 6:
        mma_stream(tmem.load(), weights, operands, full, done, b_ready, blocks)
    if warp < 4:
        epilogue(
            tmem.load(),
            done,
            ids,
            prob,
            xs,
            s1,
            s2,
            scales,
            parts,
            fc1_bar,
            sums,
            fc2_bar,
            pair_id,
            cta,
            tid,
            blocks,
        )
    if warp == 7:
        if (cta % 4 == 1) | ((blocks == 3) & (cta % 4 == 0)):
            activate(parts, fc1_bar, act, act_scale, epoch, pair_id, cta, lane, blocks)
        combine(sums, fc2_bar, out, mc, rank, epoch, bid, lane, push, blocks)
        if lane == 0:
            epochs.store((epoch + 1) % EPOCH_CYCLE, idx=bid)
    # Every remote store has a corresponding completed mbarrier before exit.
    p.barrier_cta_sync()
    if warp == 6:
        p.tcgen05_dealloc(cutlass.inttoptr(tmem.load(), 6, Int32), 256)


@cute.jit
def routed(
    w1: cute.Tensor,
    w2: cute.Tensor,
    s1: cute.Tensor,
    s2: cute.Tensor,
    x: cute.Tensor,
    xs: cute.Tensor,
    ids: cute.Tensor,
    prob: cute.Tensor,
    act: cute.Tensor,
    act_scale: cute.Tensor,
    epochs: cute.Tensor,
    out: cute.Tensor,
    mc: Int64,
    rank: Int32,
    stream: cuda.CUstream,
    push: cutlass.Constexpr,
) -> None:
    w1map = fc1_map(w1)
    w2map = tensor_map.create_tensor_map_tiled_from_view(
        w2, (1, 1, 64, 128), swizzle=tensor_map.TensorMapSwizzle.s128b
    )
    # All clusters participate in cross-cluster waits. CUDA rejects a grid
    # that cannot be resident together rather than leaving a blocked consumer.
    routed_kernel(
        w1map,
        w2map,
        s1,
        s2,
        x,
        xs,
        ids,
        prob,
        act,
        act_scale,
        epochs,
        out,
        mc,
        rank,
        push,
        cute.size(w2, mode=[1]),
    ).launch(
        grid=(128, 1, 1),
        block=(256, 1, 1),
        cluster=(4, 1, 1),
        cooperative=True,
        use_pdl=True,
        stream=stream,
    )
