# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent block-FP8 experts for up to 128 target rows on Blackwell.

Each unit names an expert and up to eight (token, top-16 slot) pairs.
For more than eight rows, independent warps load weights, gather inputs,
issue MMA and publish 128-channel SwiGLU blocks across successive FC1 jobs.
FC2 jobs wait only for their own activation blocks.
The last phase folds all 16 slots in order and multicasts the latent.
"""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import (
    BFloat16,
    Float8E4M3FN,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    cute,
)
from cutlass.cute.experimental import iket
from cutlass.experimental import cuda as tensor_map
from cutlass.experimental import primitives as p

from vllm.models.cosmos4.nvidia.specialized_decode.kernels.common import (
    EXPERT_PDL_MAX_ROWS,
    descriptor,
    multicast,
    quant,
    wait_phase,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.experts import (
    TILE,
    fc1_coords,
    fc1_map,
)
from vllm.models.cosmos4.nvidia.specialized_decode.layout import (
    EPOCH_CYCLE,
    TP_SLOTS,
    MailboxLayout,
)

GRID = 148  # One resident CTA per B300 SM.
STAGES = 12
FC2_TILES = 4
UNIT = 9  # expert * 16 + valid columns, then eight flattened route IDs
MAX_GROUPS = (128 * 16 + 7 * 512) // 8
# Per-bank FC1 completions followed by the grid count, the table publication
# flag and the cursor for FC2 work beyond the first wave.
GRID_DONE = MAX_GROUPS
TABLE_READY = GRID_DONE + 1
FC2_CURSOR = TABLE_READY + 1
FLAGS = FC2_CURSOR + 1


@cute.jit
def make_groups(
    ids: cutlass.Array, table: cutlass.Array, tid: Int32, rows: cutlass.Constexpr
) -> None:
    # Deterministic expert order lets every CTA reconstruct the same units.
    # One bit per token is sufficient because top-16 contains distinct IDs.
    words = (rows + 31) // 32
    # M=65..96 has a three-word stride. Arbitrary expert IDs and mask
    # indices only guarantee scalar alignment.
    masks = cutlass.Array(Uint32, 512 * words, space=cutlass.AddressSpace.smem)
    start = cutlass.Array(Int32, 512, space=cutlass.AddressSpace.smem)
    totals = cutlass.Array(Int32, 8, space=cutlass.AddressSpace.smem)
    for j in cutlass.range_constexpr(2 * words):
        masks.store(Uint32(0), idx=tid + j * 256)
    p.barrier_cta_sync()
    for j in cutlass.range_constexpr((rows + 15) // 16):
        pair = tid + j * 256
        if pair < rows * 16:
            e = ids.load(idx=pair)
            r = pair // 16
            cute.arch.atomic_or(
                masks.data_ptr(e * words + r // 32),
                Uint32(1) << (r % 32),
                sem="relaxed",
                scope="cta",
            )
    p.barrier_cta_sync()
    n = cute.make_rmem_tensor((2,), Int32)
    count = Int32(0)
    for j in cutlass.range_constexpr(2):
        hits = Int32(0)
        for k in cutlass.range_constexpr(words):
            hits += Int32(cute.arch.popc(masks.load(idx=(tid * 2 + j) * words + k)))
        n[j] = hits
        count += (hits + 7) // 8
    total = count
    for i in cutlass.range_constexpr(5):
        prev = cute.arch.shuffle_sync_up(total, 1 << i)
        if tid % 32 >= (1 << i):
            total += prev
    if tid % 32 == 31:
        totals.store(total, idx=tid // 32)
    p.barrier_cta_sync()
    idx = total - count
    for k in cutlass.range_constexpr(7):
        if tid // 32 > k:
            idx += totals.load(idx=k)
    for j in cutlass.range_constexpr(2):
        e = tid * 2 + j
        start.store(idx, idx=e)
        for u in cutlass.range((n[j] + 7) // 8, unroll=1):
            live = cutlass.min(n[j] - 8 * u, Int32(8))
            table.store(e * 16 + live, idx=1 + idx * UNIT)
            idx += 1
    if tid == 255:
        table.store(idx)
    p.barrier_cta_sync()
    for j in cutlass.range_constexpr((rows + 15) // 16):
        pair = tid + j * 256
        if pair < rows * 16:
            e = ids.load(idx=pair)
            token = pair // 16
            before = Int32(0)
            for w in cutlass.range_constexpr(words):
                bits = masks.load(idx=e * words + w)
                if token // 32 > w:
                    before += Int32(cute.arch.popc(bits))
                elif token // 32 == w:
                    before += Int32(
                        cute.arch.popc(bits & ((Uint32(1) << (token % 32)) - Uint32(1)))
                    )
            group = start.load(idx=e) + before // 8
            table.store(pair, idx=2 + group * UNIT + before % 8)
    p.barrier_cta_sync()


@cute.jit
def wait_count(flags: cutlass.Array, index: Int32, count: cutlass.Constexpr) -> None:
    ready = cute.arch.load(flags.data_ptr(index), Int32, sem="acquire", scope="gpu")
    while ready != count:
        ready = cute.arch.load(flags.data_ptr(index), Int32, sem="acquire", scope="gpu")


@cute.jit
def load_down_tile(
    wmap: tensor_map.TensorMap,
    weights: cutlass.Array,
    full: cutlass.Array,
    expert: Int32,
    tile: Int32,
    i: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
) -> None:
    row = (tile + i // blocks) * 128
    p.mbarrier_arrive_expect_tx(full.subview(i), TILE)
    p.cp_async_bulk_tensor_shared_cta_global(
        weights.subview(i * TILE),
        wmap.get_ptr(),
        (Int32(0), row, Int32(i % blocks), expert),
        full.subview(i),
    )


@cute.jit
def mma(
    weights: cutlass.Array,
    x: cutlass.Array,
    full: cutlass.Array,
    done: cutlass.Array,
    phase: Int32,
    tm: Int32,
    fc1: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
    fc2_tiles: cutlass.Constexpr = FC2_TILES,
) -> None:
    desc = p.Tcgen05InstrDesc.build(
        c_dtype=Float32, a_dtype=Float8E4M3FN, b_dtype=Float8E4M3FN, m_dim=128, n_dim=8
    )
    for i in cutlass.range_constexpr(32 if fc1 else blocks * fc2_tiles):
        if cutlass.const_expr(i in (0, 8, 16, 24)):
            iket.range_push("fc1.weight" if fc1 else "fc2.weight", i)
        wait_phase(full.subview(i), phase)
        if cutlass.const_expr(i in (0, 8, 16, 24)):
            iket.range_pop()
        p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
        a, b = (
            descriptor(weights, i % STAGES * TILE),
            descriptor(x, i % (16 if fc1 else blocks) * 256),
        )
        if p.elect_sync():
            for k in cutlass.range_constexpr(4):
                p.tcgen05_mma(
                    p.Tcgen05MMAKind.F8F6F4,
                    p.CTAGroup.CTA_1,
                    cutlass.inttoptr(tm + i * 8, 6, Int32),
                    a + k * 2,
                    b + k * 2,
                    desc,
                    k != 0,
                )
            p.tcgen05_commit(done.subview(i))


@cute.jit
def stage_inputs(
    src: cutlass.Array,
    sf: cutlass.Array,
    operand: cutlass.Array,
    scales: cutlass.Array,
    table: cutlass.Array,
    base: Int32,
    live: Int32,
    tid: Int32,
    fc1: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
    lanes: cutlass.Constexpr = 32,
) -> None:
    # Each 128-byte K block has eight 16-byte vectors. Normally a warp
    # owns one column and loads up to four blocks at once. During FC2
    # prefetch, four lanes load one column in two passes per block.
    assert lanes == 32 or (lanes == 4 and not fc1)
    col, lane = tid // lanes, tid % lanes
    if col < live:
        pair = table.load(idx=base + 1 + col)
        row = pair // 16 if fc1 else pair
        k_blocks = 16 if fc1 else blocks
        for j in cutlass.range_constexpr((k_blocks * 8 + lanes - 1) // lanes):
            if cutlass.const_expr(lanes == 4):
                k, vec = j // 2, j % 2 * 4 + lane
            else:
                k, vec = j * 4 + lane // 8, lane % 8
            if k < k_blocks:
                data = src.load(
                    idx=(row * k_blocks + k) * 32 + vec * 4, vector_size=4, alignment=16
                )
                operand.store(
                    data, idx=k * 256 + col * 32 + (vec ^ col) * 4, alignment=16
                )
        if lane < k_blocks:
            scales.store(sf.load(idx=row * k_blocks + lane), idx=lane * 8 + col)
    p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)


@cute.jit
def drain(
    tm: Int32,
    done: cutlass.Array,
    phase: Int32,
    scales: cutlass.Array,
    ws: cutlass.Array,
    offset: Int32,
    first: cutlass.Constexpr,
    steps: cutlass.Constexpr,
    width: cutlass.Constexpr = 8,
) -> cute.Tensor:
    result = cute.make_rmem_tensor((width,), Float32)
    result.fill(Float32(0))
    for k in cutlass.range_constexpr(steps):
        # Sample four of 32 FC1 blocks and two FC2 blocks to bound
        # trace volume. Payloads identify the K block within the job.
        sample = (steps == 16 and k in (0, 8)) or (
            steps < 16 and k == 0 and first in (0, 2 * steps)
        )
        w = ws.load(idx=offset + k)
        if cutlass.const_expr(sample):
            iket.range_push(
                "fc1.wait_mma" if steps == 16 else "fc2.wait_mma", first + k
            )
        wait_phase(done.subview(first + k), phase)
        if cutlass.const_expr(sample):
            iket.range_pop()
            iket.range_push("fc1.tmem" if steps == 16 else "fc2.tmem", first + k)
        p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
        vals = p.tcgen05_ld(
            "32x32b", cutlass.inttoptr(tm + (first + k) * 8, 6, Float32), num=width
        )
        p.tcgen05_wait(p.Tcgen05Wait.LOAD)
        if cutlass.const_expr(sample):
            iket.range_pop()
            iket.range_push("fc1.scale" if steps == 16 else "fc2.scale", first + k)
        for j in cutlass.range_constexpr(width):
            result[j] += vals[j] * (w * scales.load(idx=k * 8 + j))
        if cutlass.const_expr(sample):
            iket.range_pop()
    p.tcgen05_fence(p.Tcgen05Fence.BEFORE_THREAD_SYNC)
    return result


@cute.jit
def warp_peak(value: Float32, scratch: cutlass.Array, tid: Int32) -> Float32:
    peak = cute.arch.warp_redux_sync(cute.math.abs(value), "fmax")
    if tid % 32 == 0:
        scratch.store(peak, idx=tid // 32)
    return peak


@cute.jit
def block_scale(peak: Float32, scratch: cutlass.Array) -> Float32:
    for j in cutlass.range_constexpr(4):
        peak = cute.arch.fmax(peak, scratch.load(idx=j))
    return cute.arch.fmax(peak / Float32(448), Float32(1.1754943508222875e-38))


@cute.jit
def activate_one(
    up: cute.Tensor,
    gate: cute.Tensor,
    act: cutlass.Array,
    sf: cutlass.Array,
    scratch: cutlass.Array,
    table: cutlass.Array,
    base: Int32,
    tile: Int32,
    tid: Int32,
    j: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
) -> None:
    # Publish the four warp maxima of both independent projections together.
    # The product has its own scratch. Its barrier protects these reads, and
    # the next column's projection barrier protects the product reads.
    up_peak = warp_peak(up[j], scratch, tid)
    gate_peak = warp_peak(gate[j], scratch.subview(4), tid)
    p.barrier_cta_sync(barrier_id=2, thread_count=128)
    u = block_scale(up_peak, scratch)
    g = block_scale(gate_peak, scratch.subview(4))
    a = Float32(quant(up[j], u)) * u
    b = Float32(quant(gate[j], g)) * g
    y = b / (Float32(1) + cute.math.exp(-b)) * a
    peak = warp_peak(y, scratch.subview(8), tid)
    p.barrier_cta_sync(barrier_id=2, thread_count=128)
    s = block_scale(peak, scratch.subview(8))
    idx = table.load(idx=base + 1 + j) * blocks + tile
    # Keep the shuffled order during the max reductions, then
    # undo the 16-row permutation before staging FC2.
    row = tid // 16 * 16 + (tid % 8) * 2 + tid % 16 // 8
    act.store(quant(y, s).bitcast(Uint8), idx=idx * 128 + row)
    if tid == 0:
        sf.store(s, idx=idx)


@cute.jit
def activate(
    up: cute.Tensor,
    gate: cute.Tensor,
    act: cutlass.Array,
    sf: cutlass.Array,
    scratch: cutlass.Array,
    table: cutlass.Array,
    base: Int32,
    live: Int32,
    tile: Int32,
    tid: Int32,
    blocks: cutlass.Constexpr,
) -> None:
    # A group always has at least one hit. Bypass the other seven
    # unrolled columns together on the frequent one-hit path.
    activate_one(up, gate, act, sf, scratch, table, base, tile, tid, 0, blocks)
    if live > 1:
        for j in cutlass.range_constexpr(1, 8):
            if j < live:
                activate_one(
                    up, gate, act, sf, scratch, table, base, tile, tid, j, blocks
                )


@cute.jit
def load_up_tile(
    wmap: tensor_map.TensorMap,
    weights: cutlass.Array,
    full: cutlass.Array,
    expert: Int32,
    tile: Int32,
    i: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
) -> None:
    # The gate follows the up blocks. Both halves use the same X.
    coords = fc1_coords(tile + i // 16 * blocks, Int32(i % 16), expert, blocks)
    p.mbarrier_arrive_expect_tx(full.subview(i), TILE)
    p.cp_async_bulk_tensor_shared_cta_global(
        weights.subview(i % STAGES * TILE), wmap.get_ptr(), coords, full.subview(i)
    )


@cute.jit
def finish_fc1(
    table: cutlass.Array,
    s1: cutlass.Array,
    act: cutlass.Array,
    sf: cutlass.Array,
    base: Int32,
    expert: Int32,
    live: Int32,
    tile: Int32,
    tid: Int32,
    phase: Int32,
    buffers: tuple,
    drained: cutlass.Array | None,
    blocks: cutlass.Constexpr,
) -> None:
    _, _, scales, _, done, scratch, tm = buffers
    iket.range_push("fc1.drain")
    up = drain(tm, done, phase, scales, s1, (expert * (2 * blocks) + tile) * 16, 0, 16)
    gate = drain(
        tm,
        done,
        phase,
        scales,
        s1,
        (expert * (2 * blocks) + tile + blocks) * 16,
        16,
        16,
    )
    if cutlass.const_expr(drained is not None):
        p.mbarrier_arrive(drained)
    iket.range_pop()
    iket.range_push("fc1.activate")
    activate(up, gate, act, sf, scratch, table, base, live, tile, tid, blocks)
    iket.range_pop()


@cute.jit
def narrow_fc1(
    table: cutlass.Array,
    groups: Int32,
    w2: tensor_map.TensorMap,
    first_down: Int32,
    w1: tensor_map.TensorMap,
    s1: cutlass.Array,
    x: cutlass.Array,
    xs: cutlass.Array,
    act: cutlass.Array,
    sf: cutlass.Array,
    flags: cutlass.Array,
    bank: Int32,
    bid: Int32,
    tid: Int32,
    warp: Int32,
    buffers: tuple,
    blocks: cutlass.Constexpr,
    fc2_tiles: cutlass.Constexpr,
) -> None:
    """Use the entire CTA for the short, local-table schedule."""
    # A partial refill uses only the slots in FC1's final pass through the ring.
    assert blocks * fc2_tiles == STAGES or blocks * fc2_tiles <= 32 % STAGES
    weights, operand, scales, full, done, _, tm = buffers
    for job in cutlass.range(bid, groups * blocks, GRID, unroll=1):
        group, tile = job // blocks, job % blocks
        base = 1 + group * UNIT
        tag = table.load(idx=base)
        e, live = tag // 16, tag % 16
        phase = job // GRID & 1
        # The TMA warp can fill its ring while the other warps gather X.
        if warp == 4:  # noqa: SIM102 - elect only within the TMA warp
            if p.elect_sync():
                for i in cutlass.range_constexpr(STAGES):
                    load_up_tile(w1, weights, full, e, tile, i, blocks)
        iket.range_push("fc1.gather")
        stage_inputs(x, xs, operand, scales, table, base, live, tid, True, blocks)
        p.barrier_cta_sync()
        iket.range_pop()
        if warp == 4:
            for i in cutlass.range_constexpr(STAGES, 32):
                wait_phase(done.subview(i - STAGES), phase)
                if p.elect_sync():
                    load_up_tile(w1, weights, full, e, tile, i, blocks)
            # Refill only the slots used by FC2, in order of last use.
            # A full stripe fills slots 8..11 then 0..7. A two-tile
            # stripe refills only slots 0..5 on TP4 or 0..3 on TP8.
            if (job + GRID >= groups * blocks) & (
                first_down < groups * (16 // fc2_tiles)
            ):
                next_group = first_down // (16 // fc2_tiles)
                next_tile = first_down % (16 // fc2_tiles) * fc2_tiles
                other = table.load(idx=1 + next_group * UNIT) // 16
                for j in cutlass.range_constexpr(blocks * fc2_tiles):
                    last = 32 - max(32 % STAGES, blocks * fc2_tiles) + j
                    index = last % STAGES
                    wait_phase(done.subview(last), phase)
                    if p.elect_sync():
                        load_down_tile(
                            w2,
                            weights,
                            full.subview(32),
                            other,
                            next_tile,
                            index,
                            blocks,
                        )
        if warp == 6:
            mma(weights, operand, full, done, phase, tm, True, blocks)
        if tid < 128:
            finish_fc1(
                table,
                s1,
                act,
                sf,
                base,
                e,
                live,
                tile,
                tid,
                phase,
                buffers,
                None,
                blocks,
            )
        p.barrier_cta_sync()
        if tid == 0:
            cute.arch.atomic_add(
                flags.data_ptr(bank + group), Int32(1), sem="release", scope="gpu"
            )


@cute.jit
def stream_fc1(
    table: cutlass.Array,
    groups: Int32,
    w1: tensor_map.TensorMap,
    s1: cutlass.Array,
    x: cutlass.Array,
    xs: cutlass.Array,
    act: cutlass.Array,
    sf: cutlass.Array,
    flags: cutlass.Array,
    bank: Int32,
    bid: Int32,
    tid: Int32,
    warp: Int32,
    buffers: tuple,
    blocks: cutlass.Constexpr,
) -> None:
    """Stream successive FC1 jobs without a CTA barrier between jobs."""
    weights, operand, scales, full, done, _, tm = buffers
    gathered = cutlass.Array(Int64, 1, space=cutlass.AddressSpace.smem)
    drained = cutlass.Array(Int64, 1, space=cutlass.AddressSpace.smem)
    if tid == 0:
        p.mbarrier_init(gathered, 64)
        p.mbarrier_init(drained, 128)
    p.fence_mbarrier_init()
    p.barrier_cta_sync()

    if warp == 4:
        # One full/done pair per K block. The 12 weight slots wrap within a
        # job. On the first lap, wait for each slot's last use in the prior job.
        for job in cutlass.range(bid, groups * blocks, GRID, unroll=1):
            group, tile = job // blocks, job % blocks
            e = table.load(idx=1 + group * UNIT) // 16
            iteration = job // GRID
            for i in cutlass.range_constexpr(32):
                if cutlass.const_expr(i < STAGES):
                    if iteration > 0:
                        last = i + (31 - i) // STAGES * STAGES
                        wait_phase(done.subview(last), (iteration - 1) & 1)
                else:
                    wait_phase(done.subview(i - STAGES), iteration & 1)
                if p.elect_sync():
                    load_up_tile(w1, weights, full, e, tile, i, blocks)
    if (warp == 5) | (warp == 7):
        # The epilogue releases X scales and TMEM together. Gathering the
        # next pair of columns can overlap the previous SwiGLU and stores.
        for job in cutlass.range(bid, groups * blocks, GRID, unroll=1):
            base = 1 + job // blocks * UNIT
            live = table.load(idx=base) % 16
            iteration = job // GRID
            if iteration > 0:
                wait_phase(drained, (iteration - 1) & 1)
            iket.range_push("fc1.gather")
            for col in cutlass.range((warp - 5) // 2, live, 2, unroll=1):
                stage_inputs(
                    x,
                    xs,
                    operand,
                    scales,
                    table,
                    base,
                    live,
                    col * 32 + tid % 32,
                    True,
                    blocks,
                )
            p.mbarrier_arrive(gathered)
            iket.range_pop()
    if warp == 6:
        for job in cutlass.range(bid, groups * blocks, GRID, unroll=1):
            phase = job // GRID & 1
            iket.range_push("fc1.wait_input")
            wait_phase(gathered, phase)
            iket.range_pop()
            mma(weights, operand, full, done, phase, tm, True, blocks)
    if tid < 128:
        for job in cutlass.range(bid, groups * blocks, GRID, unroll=1):
            group, tile = job // blocks, job % blocks
            base = 1 + group * UNIT
            tag = table.load(idx=base)
            e, live = tag // 16, tag % 16
            phase = job // GRID & 1
            finish_fc1(
                table,
                s1,
                act,
                sf,
                base,
                e,
                live,
                tile,
                tid,
                phase,
                buffers,
                drained,
                blocks,
            )
            # Publish the whole tile after both the values and scales are
            # visible to the elected thread. FC2 acquires the last arrival.
            p.barrier_cta_sync(barrier_id=2, thread_count=128)
            if tid == 0:
                cute.arch.atomic_add(
                    flags.data_ptr(bank + group), Int32(1), sem="release", scope="gpu"
                )
    p.barrier_cta_sync()


@cute.jit
def prepare_next(
    group: Int32,
    lane: Int32,
    bank: Int32,
    flags: cutlass.Array,
    table: cutlass.Array,
    words: cutlass.Array,
    sf: cutlass.Array,
    operand: cutlass.Array,
    scales: cutlass.Array,
    blocks: cutlass.Constexpr,
) -> None:
    """Gather the next FC2 input before the CTA barrier at the end of this stripe."""
    base = 1 + group * UNIT
    live = table.load(idx=base) % 16
    if lane == 0:
        iket.range_push("fc2.next_ready")
        wait_count(flags, bank + group, blocks)
        iket.range_pop()
    # Share lane zero's acquire with the other lanes before reading FC1 output.
    cute.arch.sync_warp()
    # A single warp covers the entire eight-column group.
    iket.range_push("fc2.next_gather")
    stage_inputs(
        words, sf, operand, scales, table, base, live, lane, False, blocks, lanes=4
    )
    iket.range_pop()


@cute.jit
def drain_fc2(
    tm: Int32,
    done: cutlass.Array,
    phase: Int32,
    scales: cutlass.Array,
    weights: cutlass.Array,
    table: cutlass.Array,
    down: cutlass.Array,
    expert: Int32,
    tile: Int32,
    row: Int32,
    live: Int32,
    width: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
    fc2_tiles: cutlass.Constexpr,
) -> None:
    for h in cutlass.range_constexpr(fc2_tiles):
        val = drain(
            tm,
            done,
            phase,
            scales,
            weights,
            (expert * 16 + tile + h) * blocks,
            h * blocks,
            blocks,
            width,
        )
        for j in cutlass.range_constexpr(width):
            if j < live:
                pair = table.load(idx=j)
                down.store(BFloat16(val[j]), idx=pair * 2048 + (tile + h) * 128 + row)


@cute.jit
def expert_tiles(
    table: cutlass.Array,
    w1: tensor_map.TensorMap,
    w2: tensor_map.TensorMap,
    s1: cutlass.Array,
    s2: cutlass.Array,
    x: cutlass.Array,
    xs: cutlass.Array,
    act: cutlass.Array,
    words: cutlass.Array,
    sf: cutlass.Array,
    down: cutlass.Array,
    flags: cutlass.Array,
    bank: Int32,
    bid: Int32,
    tid: Int32,
    warp: Int32,
    rows: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
) -> None:
    # At six to eight rows, keep the CTA-local FC1 schedule and
    # prefetch the first FC2 stripe. Let early finishers take more stripes
    # instead of waiting for a CTA with an extra FC1 job or a popular expert.
    stream_fc1_jobs = rows > 8
    dynamic_fc2 = rows >= 6
    # Two-tile stripes spread the last groups over more CTAs. Above
    # 16 TP4 rows the extra claims cost more than the shorter tail saves.
    narrow = (blocks == 2 and not stream_fc1_jobs) or (blocks == 3 and 6 <= rows <= 16)
    fc2_tiles = 2 if narrow else FC2_TILES
    prefetch = rows >= 3
    weights = cutlass.Array(
        Uint8, STAGES * TILE, space=cutlass.AddressSpace.smem, alignment=1024
    )
    operand = cutlass.Array(
        Int32, 16 * 256, space=cutlass.AddressSpace.smem, alignment=1024
    )
    scales = cutlass.Array(
        Float32, 16 * 8, space=cutlass.AddressSpace.smem, alignment=16
    )
    full = cutlass.Array(
        Int64, 32 + blocks * fc2_tiles, space=cutlass.AddressSpace.smem, alignment=8
    )
    done = cutlass.Array(
        Int64, 32 + blocks * fc2_tiles, space=cutlass.AddressSpace.smem, alignment=8
    )
    scratch = cutlass.Array(Float32, 12, space=cutlass.AddressSpace.smem)
    tmem = cutlass.Array(Int32, 1, space=cutlass.AddressSpace.smem)
    if tid < 32 + blocks * fc2_tiles:
        p.mbarrier_init(full.subview(tid), 1)
        p.mbarrier_init(done.subview(tid), 1)
    if warp == 6:
        p.tcgen05_alloc(tmem, 256)
        p.tcgen05_relinquish_alloc_permit()
    if warp == 4:
        p.prefetch_tensormap(w1.get_ptr())
        p.prefetch_tensormap(w2.get_ptr())
    p.fence_mbarrier_init()
    p.barrier_cta_sync()
    groups = table.load()
    buffers = weights, operand, scales, full, done, scratch, tmem.load()
    # Start FC2 where FC1 finishes first. With a single wave, idle
    # CTAs also have to wait for activations. In later waves the CTAs
    # with one fewer FC1 job can overlap extra FC2 work with that job.
    # The static schedule assigns three extra short stripes at TP8 and
    # one extra full stripe at TP4. Dynamic CTAs claim work after the first stripe.
    remainder = groups * blocks % GRID
    light = GRID - remainder
    index = (bid + light) % GRID
    job = index
    if cutlass.const_expr(not dynamic_fc2):
        extra = 3 if fc2_tiles == 2 else 1
        bonus = cutlass.select_(groups * blocks > GRID, Int32(extra), Int32(0))
        if index >= light:
            job += light * bonus
    if cutlass.const_expr(stream_fc1_jobs):
        stream_fc1(
            table,
            groups,
            w1,
            s1,
            x,
            xs,
            act,
            sf,
            flags,
            bank,
            bid,
            tid,
            warp,
            buffers,
            blocks,
        )
    else:
        narrow_fc1(
            table,
            groups,
            w2,
            job,
            w1,
            s1,
            x,
            xs,
            act,
            sf,
            flags,
            bank,
            bid,
            tid,
            warp,
            buffers,
            blocks,
            fc2_tiles,
        )
    # Separate consecutive claims so the producer cannot overwrite an ID
    # while another warp is leaving the previous CTA barrier.
    stripes = 16 // fc2_tiles
    following = cutlass.Array(Int32, 2, space=cutlass.AddressSpace.smem)
    iteration = Int32(0)
    while job < groups * stripes:
        group, tile = job // stripes, job % stripes * fc2_tiles
        base = 1 + group * UNIT
        tag = table.load(idx=base)
        e, live = tag // 16, tag % 16
        # Barrier parity follows this CTA’s reuse count, independent of job ID.
        phase = iteration & 1
        next_job = Int32(0)
        if cutlass.const_expr(not dynamic_fc2):
            stride = cutlass.select_(
                (index < light) & (iteration < bonus), light, Int32(GRID)
            )
            next_job = job + stride
        if (  # noqa: SIM102 - elect only within the TMA warp
            (warp == 4)
            & (iteration == 0)
            & ((bid >= groups * blocks) | stream_fc1_jobs)
        ):
            if p.elect_sync():
                for j in cutlass.range_constexpr(blocks * fc2_tiles):
                    load_down_tile(w2, weights, full.subview(32), e, tile, j, blocks)
        # FC2 uses two or three of FC1's 16 K blocks. Alternate halves of the
        # same allocation so warp 7 can stage the next stripe during this one.
        # Each half holds 8 blocks of 256 int32 words and 8 scales per block.
        slot = phase if cutlass.const_expr(prefetch) else Int32(0)
        current = operand.subview(slot * 2048)
        current_scales = scales.subview(slot * 64)
        if (iteration == 0) | (not prefetch):
            if tid == 0:
                iket.range_push("fc2.wait_fc1")
                wait_count(flags, bank + group, blocks)
                iket.range_pop()
            p.barrier_cta_sync()
            iket.range_push("fc2.gather")
            stage_inputs(
                words,
                sf,
                current,
                current_scales,
                table,
                base,
                live,
                tid,
                False,
                blocks,
            )
            p.barrier_cta_sync()
            iket.range_pop()
        if cutlass.const_expr(dynamic_fc2):  # noqa: SIM102 - specialize away the loader rendezvous
            # Only the weight and activation loaders need the new ID now.
            # Other warps pick it up at the end-of-stripe CTA barrier.
            if (warp == 4) | (warp == 7):
                if tid == 128:
                    next_job = GRID + cute.arch.atomic_add(
                        flags.data_ptr(bank + FC2_CURSOR),
                        Int32(1),
                        sem="relaxed",
                        scope="gpu",
                    )
                    following.store(next_job, idx=phase)
                p.barrier_cta_sync(barrier_id=3, thread_count=64)
                next_job = following.load(idx=phase)
        if warp == 6:
            mma(
                weights,
                current,
                full.subview(32),
                done.subview(32),
                phase,
                tmem.load(),
                False,
                blocks,
                fc2_tiles,
            )
        if cutlass.const_expr(prefetch):  # noqa: SIM102 - compile-time guard
            if (warp == 7) & (next_job < groups * stripes):
                prepare_next(
                    next_job // stripes,
                    tid % 32,
                    bank,
                    flags,
                    table,
                    words,
                    sf,
                    operand.subview((1 - slot) * 2048),
                    scales.subview((1 - slot) * 64),
                    blocks,
                )
        if (warp == 4) & (next_job < groups * stripes):
            next_group = next_job // stripes
            next_tile = next_job % stripes * fc2_tiles
            other = table.load(idx=1 + next_group * UNIT) // 16
            for j in cutlass.range_constexpr(blocks * fc2_tiles):
                wait_phase(done.subview(32 + j), phase)
                if p.elect_sync():
                    load_down_tile(
                        w2, weights, full.subview(32), other, next_tile, j, blocks
                    )
        if tid < 128:
            iket.range_push("fc2.drain")
            row = tid // 16 * 16 + (tid % 8) * 2 + tid % 16 // 8
            # Skip unused columns of sparse experts. The verification graph
            # favors a two-column load. Larger batches benefit from four.
            # The MMA and both scale and TMEM strides stay eight columns wide.
            short = 2 if rows <= 6 else 4
            pairs = table.subview(base + 1)
            if live <= short:
                drain_fc2(
                    tmem.load(),
                    done.subview(32),
                    phase,
                    current_scales,
                    s2,
                    pairs,
                    down,
                    e,
                    tile,
                    row,
                    live,
                    short,
                    blocks,
                    fc2_tiles,
                )
            else:
                drain_fc2(
                    tmem.load(),
                    done.subview(32),
                    phase,
                    current_scales,
                    s2,
                    pairs,
                    down,
                    e,
                    tile,
                    row,
                    live,
                    8,
                    blocks,
                    fc2_tiles,
                )
            iket.range_pop()
        p.barrier_cta_sync()
        job = following.load(idx=phase) if cutlass.const_expr(dynamic_fc2) else next_job
        iteration += 1
    if warp == 6:
        p.tcgen05_dealloc(cutlass.inttoptr(tmem.load(), 6, Int32), 256)
    p.barrier_cta_sync()
    # K4 can stage weights while these CTAs rendezvous and fold the top-16 slots.
    p.griddepcontrol("launch_dependents")
    if tid == 0:
        iket.range_push("combine.grid")
        last = bank + GRID_DONE
        cute.arch.atomic_add(flags.data_ptr(last), Int32(1), sem="acq_rel", scope="gpu")
        wait_count(flags, last, GRID)
        iket.range_pop()
    p.barrier_cta_sync()


@cute.jit
def bf16_bits(value: Float32) -> Int32:
    # The TP inbox reserves a pair of signed zeros as its empty sentinel.
    bits = Int32(BFloat16(value).bitcast(Uint16))
    return cutlass.select_(bits == 0x8000, Int32(0), bits)


@cute.jit
def write_pair(
    out: cutlass.Array,
    mc: Int64,
    rank: Int32,
    epoch: Int32,
    row: Int32,
    pair: Int32,
    packed: Int32,
    push: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
) -> None:
    if cutlass.const_expr(push):
        tp = 8 if blocks == 2 else 4
        idx = (
            row * MailboxLayout(tp).tail + (epoch % TP_SLOTS * tp + rank) * 1024 + pair
        )
        multicast(mc + Int64(idx * 4), packed)
    else:
        out.store(packed, idx=row * 1024 + pair)


@cute.jit
def combine(
    down: cutlass.Array,
    prob: cutlass.Array,
    out: cutlass.Array,
    mc: Int64,
    rank: Int32,
    epoch: Int32,
    index: Int32,
    rows: cutlass.Constexpr,
    push: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
) -> None:
    # A wide batch has enough parallel rows for each lane to own a full
    # BF16 pair. Keep one lane per channel for smaller batches.
    paired = rows > 8
    columns = 1024 if paired else 2048
    for j in cutlass.range(index, rows * columns, GRID * 256, unroll=1):
        row, col = j // columns, j % columns
        lo, hi = Float32(0), Float32(0)
        for k in cutlass.range_constexpr(16):
            pair = row * 16 + k
            weight = prob.load(idx=pair)
            if cutlass.const_expr(paired):
                values = down.load(
                    idx=pair * 2048 + col * 2, vector_size=2, alignment=4
                )
                lo += Float32(values[0]) * weight
                hi += Float32(values[1]) * weight
            else:
                lo += Float32(down.load(idx=pair * 2048 + col)) * weight
        bits = bf16_bits(lo)
        if cutlass.const_expr(paired):
            write_pair(
                out,
                mc,
                rank,
                epoch,
                row,
                col,
                bits | (bf16_bits(hi) << 16),
                push,
                blocks,
            )
        else:
            adj = cute.arch.shuffle_sync_bfly(bits, 1)
            if j % 2 == 0:
                write_pair(
                    out,
                    mc,
                    rank,
                    epoch,
                    row,
                    col // 2,
                    bits | (adj << 16),
                    push,
                    blocks,
                )


@cute.kernel
def batch_expert_kernel(
    w1: cutlass.GridConstant[tensor_map.TensorMap],
    w2: cutlass.GridConstant[tensor_map.TensorMap],
    s1: cutlass.Array,
    s2: cutlass.Array,
    x: cutlass.Array,
    xs: cutlass.Array,
    ids: cutlass.Array,
    prob: cutlass.Array,
    act: cutlass.Array,
    words: cutlass.Array,
    sf: cutlass.Array,
    down: cutlass.Array,
    plan: cutlass.Array,
    flags: cutlass.Array,
    epochs: cutlass.Array,
    out: cutlass.Array,
    mc: Int64,
    rank: Int32,
    rows: cutlass.Constexpr,
    push: cutlass.Constexpr,
    blocks: cutlass.Constexpr,
) -> None:
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    epoch = epochs.load(idx=bid)
    bank = (epoch & 1) * FLAGS
    index = bid * 256 + tid
    # Each CTA owns its epoch. Clear the other bank for the next replay.
    if index < FLAGS:
        flags.store(Int32(0), idx=FLAGS - bank + index)
    if cutlass.const_expr(rows <= EXPERT_PDL_MAX_ROWS):
        # Routing consumes K2 outputs. Only the setup above is independent.
        p.griddepcontrol("wait")
    if cutlass.const_expr(rows <= 8):
        # A one-word header and nine-word records give only 4-byte alignment.
        # A wider promise lets the compiler merge the two M=2 stores.
        table = cutlass.Array(
            Int32, 1 + 16 * rows * UNIT, space=cutlass.AddressSpace.smem
        )
        if cutlass.const_expr(rows <= 2):
            if tid < 16 * rows:
                table.store(ids.load(idx=tid) * 16 + 1, idx=1 + tid * UNIT)
                table.store(tid, idx=2 + tid * UNIT)
            if tid == 0:
                table.store(Int32(16 * rows))
            p.barrier_cta_sync()
        else:
            iket.range_push("group.local")
            make_groups(ids, table, tid, rows)
            iket.range_pop()
        expert_tiles(
            table,
            w1,
            w2,
            s1,
            s2,
            x,
            xs,
            act,
            words,
            sf,
            down,
            flags,
            bank,
            bid,
            tid,
            warp,
            rows,
            blocks,
        )
    else:
        # All CTAs are resident. One publishes the group table for this
        # launch. The previous bank is cleared independently above.
        ready = bank + TABLE_READY
        iket.range_push("route.table")
        if bid == 0:
            make_groups(ids, plan, tid, rows)
            if tid == 0:
                cute.arch.atomic_add(
                    flags.data_ptr(ready), Int32(1), sem="release", scope="gpu"
                )
        if tid == 0:
            wait_count(flags, ready, 1)
        p.barrier_cta_sync()
        iket.range_pop()
        expert_tiles(
            plan,
            w1,
            w2,
            s1,
            s2,
            x,
            xs,
            act,
            words,
            sf,
            down,
            flags,
            bank,
            bid,
            tid,
            warp,
            rows,
            blocks,
        )
    iket.range_push("combine.fold")
    combine(down, prob, out, mc, rank, epoch, index, rows, push, blocks)
    iket.range_pop()
    if tid == 0:
        epochs.store((epoch + 1) % EPOCH_CYCLE, idx=bid)


@cute.jit
def batch_experts(
    w1: cute.Tensor,
    w2: cute.Tensor,
    s1: cute.Tensor,
    s2: cute.Tensor,
    x: cute.Tensor,
    xs: cute.Tensor,
    ids: cute.Tensor,
    prob: cute.Tensor,
    act: cute.Tensor,
    words: cute.Tensor,
    sf: cute.Tensor,
    down: cute.Tensor,
    plan: cute.Tensor,
    flags: cute.Tensor,
    epochs: cute.Tensor,
    out: cute.Tensor,
    mc: Int64,
    rank: Int32,
    stream: cuda.CUstream,
    rows: cutlass.Constexpr,
    push: cutlass.Constexpr,
) -> None:
    a = fc1_map(w1)
    b = tensor_map.create_tensor_map_tiled_from_view(
        w2, (1, 1, 128, 128), swizzle=tensor_map.TensorMapSwizzle.s128b
    )
    batch_expert_kernel(
        a,
        b,
        s1,
        s2,
        x,
        xs,
        ids,
        prob,
        act,
        words,
        sf,
        down,
        plan,
        flags,
        epochs,
        out,
        mc,
        rank,
        rows,
        push,
        cute.size(w2, mode=[1]),
    ).launch(
        grid=(GRID, 1, 1),
        block=(256, 1, 1),
        cooperative=True,
        use_pdl=rows <= EXPERT_PDL_MAX_ROWS,
        stream=stream,
    )
