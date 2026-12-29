# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A shared QKV projection and up to 32 clusters of causal paged GQA.

Each query tile contains whole requests with uniform or packed widths.
A verification query reads
all preceding in-flight K/V from the producer mailboxes instead of racing
the paged stores. The remaining history is read from the page table.
"""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, cute
from cutlass.cute.experimental import iket
from cutlass.experimental import cuda as tensor_map
from cutlass.experimental import primitives as p

from vllm.models.cosmos4.nvidia.specialized_decode.kernels.attention import (
    WORDS,
    accumulate,
    attention_storage,
    attn_mma,
    copy_current,
    finish_den,
    merge_factor,
    merge_heads,
    probabilities,
    publish_head,
    rotary_angle,
    stage_q,
    start_softmax,
    vector_coords,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.common import wait
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.projection import (
    TILE,
    matvec,
    reduced,
    scatter_rows,
    warp_sum,
    weight_map,
    weights_in,
)
from vllm.models.cosmos4.nvidia.specialized_decode.layout import EMPTY

STAGES = 10
# Two 512-token context partitions per query, each advances by 1,024.
PARTIALS = 2 * 16 * 130


def attention_grid(local_heads: int, rows: int, sliding: bool) -> int:
    """Keep the same CTA count for every replay sharing a mailbox."""
    if sliding:
        return min(128, 4 * (local_heads + 2 + rows))
    # Full attention merges one (row, head) per CTA through eight rows.
    # TP4 needs all 128 at M=8. TP8 needs 64 and can overlap the
    # 88-CTA grid with the previous layer's 32-CTA tail.
    return 88 if rows == 8 and local_heads == 8 else 128


@cute.jit
def merge_pair(
    mail: cutlass.Array,
    offset: Int32,
    out: cutlass.Array,
    head: Int32,
    tid: Int32,
    local_heads: cutlass.Constexpr,
) -> None:
    """Fold the two softmax states. Only partition zero carries the sink."""
    # Probe both splits in one pass. Each producer publishes three
    # independent words per lane, so test every word before consuming it.
    states = cute.make_rmem_tensor((2, 3), Float32)
    pending = cutlass.Boolean(True)
    while pending:
        pending = cutlass.Boolean(False)
        for i in cutlass.range_constexpr(2):
            base = offset + (head + i * local_heads) * 130
            stats = mail.load(
                idx=base + 128, vector_size=2, alignment=8, is_volatile=True
            )
            peak_bits = Int32(stats[0])
            sum_bits = Int32(stats[1])
            value_bits = Int32(mail.load(idx=base + tid, is_volatile=True))
            pending |= (
                (peak_bits == Int32(EMPTY))
                | (sum_bits == Int32(EMPTY))
                | (value_bits == Int32(EMPTY))
            )
            states[i, 0] = peak_bits.bitcast(Float32)
            states[i, 1] = sum_bits.bitcast(Float32)
            states[i, 2] = value_bits.bitcast(Float32)
    m0, m1 = states[0, 0], states[1, 0]
    z0, z1 = states[0, 1], states[1, 1]
    x0, x1 = states[0, 2], states[1, 2]
    peak = cute.arch.fmax(m0, m1)
    f0 = merge_factor(m0, peak)
    f1 = merge_factor(m1, peak)
    result = (x0 * f0 + x1 * f1) / (z0 * f0 + z1 * f1)
    out.store(BFloat16(result), idx=head * 128 + tid)


@cute.jit
def publish_rows(
    sums: cutlass.Array,
    arrived: cutlass.Array,
    work: cutlass.Array,
    rms: cutlass.Array,
    qg: cutlass.Array,
    kg: cutlass.Array,
    freq: cutlass.Array,
    pos: cute.Tensor,
    cache: cutlass.Array,
    slots: cutlass.Array,
    mail: cutlass.Array,
    base: Int32,
    head: Int32,
    cta: Int32,
    tid: Int32,
    page: cutlass.Constexpr,
    bs: cutlass.Constexpr,
    sliding: cutlass.Constexpr,
    rows: cutlass.Constexpr,
    section: cutlass.Constexpr,
    scales: tuple | None,
    local_heads: cutlass.Constexpr,
) -> None:
    """Reduce up to four rows per CTA barrier, then apply QK norm and RoPE."""
    # With eight positions, each of the four CTAs owns two rows.
    width = 4 if rows % 16 == 0 else 2 if rows == 8 else 1
    for j in cutlass.range(0, (rows + 3) // 4, width, unroll=1):
        if cta + j * 4 < rows:
            # Overlap the parameter, slot and position reads with the split-K reduction.
            g = cutlass.select_(head < local_heads, qg.load(idx=tid), kg.load(idx=tid))
            slot_ids = cute.make_rmem_tensor((width,), Int64)
            for k in cutlass.range_constexpr(width):
                slot_ids[k] = slots.load(idx=cta + (j + k) * 4)
            angles = cute.make_rmem_tensor((width,), Float32)
            if cutlass.const_expr(sliding):
                for k in cutlass.range_constexpr(width):
                    angles[k] = rotary_angle(pos, freq, cta + (j + k) * 4, tid, section)
            values = cute.make_rmem_tensor((width,), Float32)
            for k in cutlass.range_constexpr(width):
                # Gamma is folded into W. Restore the row scale before BF16
                # rounding, Q/K normalization (including epsilon) and the V store.
                v = Float32(
                    BFloat16(
                        reduced(
                            sums.subview((j + k) * 512), arrived.subview(j + k), tid
                        )
                        * rms.load(idx=j + k)
                    )
                )
                values[k] = v
                s = warp_sum(v * v)
                if tid % 32 == 0:
                    work.store(s, idx=k * 4 + tid // 32)
            if head < local_heads + 1:
                p.barrier_cta_sync(barrier_id=2, thread_count=128)
                for k in cutlass.range_constexpr(width):
                    total = Float32(0)
                    for i in cutlass.range_constexpr(4):
                        total += work.load(idx=k * 4 + i)
                    inv = cute.math.rsqrt(total * Float32(1 / 128) + Float32(1e-6))
                    values[k] = Float32(BFloat16(values[k] * inv * Float32(g)))
                    if cutlass.const_expr(sliding):
                        work.store(values[k], idx=width * 4 + k * 128 + tid)
                if cutlass.const_expr(sliding):
                    p.barrier_cta_sync(barrier_id=3, thread_count=128)
                    for k in cutlass.range_constexpr(width):
                        other = work.load(idx=width * 4 + k * 128 + (tid ^ 64))
                        phi = angles[k]
                        values[k] = values[k] * cute.math.cos(phi) + cutlass.select_(
                            tid < 64, -other, other
                        ) * cute.math.sin(phi)
            for k in cutlass.range_constexpr(width):
                row = cta + (j + k) * 4
                publish_head(
                    BFloat16(values[k]),
                    cache,
                    slot_ids[k],
                    mail,
                    base + row * WORDS,
                    head,
                    tid,
                    page,
                    bs,
                    scales,
                    local_heads,
                )
            p.barrier_cta_sync(barrier_id=1, thread_count=128)


@cute.jit
def input_map(x: cute.Tensor, rows: cutlass.Constexpr) -> tensor_map.TensorMap:
    """Pair the same 64-channel K slices as the weight map. TMA pads N to eight."""
    return tensor_map.create_tensor_map_tiled(
        global_address=x.iterator.toint(),
        dtype=BFloat16,
        global_dims=[64, rows, 64],
        global_strides=[512, 8],
        box_dims=[64, (rows + 7) // 8 * 8, 2],
        swizzle=tensor_map.TensorMapSwizzle.s128b,
    )


@cute.jit
def inputs_in(
    xmap: tensor_map.TensorMap,
    operand: cutlass.Array,
    ready: cutlass.Array,
    cta: Int32,
    columns: cutlass.Constexpr,
) -> None:
    p.griddepcontrol("wait")
    if p.elect_sync():
        for k in cutlass.range_constexpr(0, 16, 2):
            p.mbarrier_arrive_expect_tx(ready.subview(k), 256 * columns)
            p.cp_async_bulk_tensor_shared_cta_global(
                operand.subview(k * columns * 64),
                xmap.get_ptr(),
                (Int32(0), Int32(0), cta * 16 + k),
                ready.subview(k),
            )


@cute.jit
def concurrent_norm(
    x: cutlass.Array,
    rms: cutlass.Array,
    work: cutlass.Array,
    cta: Int32,
    tid: Int32,
    rows: cutlass.Constexpr,
) -> None:
    # One CTA owns each row's split-K result. It can compute inverse RMS
    # while the separate activation and weight producers feed the tensor core.
    p.griddepcontrol("wait")
    iket.range_push("qkv.input_norm")
    chunk = min(4, (rows + 3) // 4)
    for first in cutlass.range(0, (rows + 3) // 4, chunk, unroll=1):
        for j in cutlass.range_constexpr(chunk):
            r = (first + j) * 4 + cta
            total = Float32(0)
            for k in cutlass.range_constexpr(4):
                vals = x.load(
                    idx=cutlass.select_(r < rows, r, Int32(0)) * 4096
                    + (k * 128 + tid) * 8,
                    vector_size=8,
                    alignment=16,
                )
                for h in cutlass.range_constexpr(8):
                    v = Float32(vals[h])
                    total += v * v
            part = warp_sum(total)
            if tid % 32 == 0:
                work.store(part, idx=j * 4 + tid // 32)
        p.barrier_cta_sync(barrier_id=1, thread_count=128)
        if tid < chunk:
            total = Float32(0)
            for k in cutlass.range_constexpr(4):
                total += work.load(idx=tid * 4 + k)
            rms.store(
                cute.math.rsqrt(total * Float32(1.0 / 4096) + Float32(1e-6)),
                idx=first + tid,
            )
        p.barrier_cta_sync(barrier_id=1, thread_count=128)
    iket.range_pop()


@cute.jit
def prefetch_suffix(
    mem: cutlass.Array,
    cache: cutlass.Array,
    table: cutlass.Array,
    start: Int32,
    prefix: Int32,
    tid: Int32,
    page: cutlass.Constexpr,
    bs: cutlass.Constexpr,
    columns: cutlass.Constexpr,
) -> None:
    # Only committed rows can be read from cache. Zero-fill everything
    # else and patch in-flight rows from their QKV publication words.
    iket.range_push("gqa.prefetch_suffix")
    vec = 16 if cache.dtype == Uint8 else 8
    width = vec * 8
    d, row, dst = vector_coords(tid, vec)
    step = vec if columns == 8 else 2 * vec
    for j in cutlass.range_constexpr(128 // step):
        tok = start + j * step + row
        valid = (tok >= 0) & (tok < prefix)
        pos = cutlass.select_(valid, tok, Int32(0))
        block = table.load(idx=pos // page)
        src = Int64(block) * bs + Int64(pos % page) * 256 + Int64(d)
        size = cutlass.select_(valid, Int32(16), Int32(0))
        for h in cutlass.range_constexpr(2):
            p.cp_async_shared_global(
                mem.subview(dst + j * step * width + h * 16384),
                cache.subview(src + h * 128),
                16,
                p.LoadCacheModifier.CG,
                cp_size=size,
            )
    cute.arch.cp_async_commit_group()
    iket.range_pop()


@cute.jit
def patch_current(
    mem: cutlass.Array,
    mail: cutlass.Array,
    base: Int32,
    start: Int32,
    seq: Int32,
    tid: Int32,
    prior: Int32,
    q: cutlass.Constexpr,
    columns: cutlass.Constexpr,
    local_heads: cutlass.Constexpr,
) -> None:
    iket.range_push("gqa.history")
    p.barrier_cta_sync(barrier_id=5, thread_count=columns * 16)
    iket.range_pop()
    # The current row comes from the projection, independently of cache stores.
    current = seq - 1 - start
    # In verification, prior query positions are still being written to
    # the cache. Consume those K/V pairs through the same ready words.
    if cutlass.const_expr(q == 1):
        if (current >= 0) & (current < 128) & (tid < 128):
            copy_current(mem, mail, base, current, tid, local_heads)
    elif (current >= 0) & (current < 128 + prior):
        # Each warp group copies one token's K and V in parallel with the
        # other groups. Only the final tile can touch this in-flight suffix.
        groups = columns // 8
        for i in cutlass.range_constexpr((q + groups - 1) // groups):
            j = i * groups + tid // 128
            row = current - j
            if (j <= prior) & (row >= 0) & (row < 128):
                copy_current(mem, mail, base - j * WORDS, row, tid % 128, local_heads)


@cute.jit
def prefetch_pages(
    desc: tensor_map.TensorMap,
    table: cutlass.Array,
    start: Int32,
    smem: cutlass.Array,
    bar: cutlass.Array,
    page: cutlass.Constexpr,
) -> None:
    """Load 128-byte rows directly into MMA layout. Each head has one or two slabs."""
    width = 128 if smem.dtype == Uint8 else 64
    if p.elect_sync():
        p.mbarrier_arrive_expect_tx(bar, 128 * 128 * (256 // width))
        for i in cutlass.range_constexpr(max(1, 128 // page)):
            block = table.load(idx=start // page + i)
            for j in cutlass.range_constexpr(256 // width):
                p.cp_async_bulk_tensor_shared_cta_global(
                    smem.subview((j * 128 + i * page) * width),
                    desc.get_ptr(),
                    (Int32(0), start % page, Int32(j), block),
                    bar,
                )


# Each bank has an independent parity bit. Q is published once. A PV
# completion releases both its KV bank to TMA and its numerator to the readers.
QK_DONE = 0
KV_READY = 2
PV_DONE = 4
P_READY = 6
Q_READY = 8
TAIL_QK = 9
TAIL_PV = 10


@cute.jit
def history_tiles(
    ring: cutlass.Array,
    kvmap: tensor_map.TensorMap,
    blocks: cutlass.Array,
    bars: cutlass.Array,
    begin: Int32,
    step_size: int,
    tiles: Int32,
    page: cutlass.Constexpr,
) -> None:
    for step in cutlass.range(tiles, unroll=1):
        bank = step & 1
        if step >= 2:
            iket.range_push("gqa.empty")
            while not cute.arch.mbarrier_test_wait(
                bars.data_ptr(PV_DONE + bank), ((step - 2) // 2) & 1
            ):
                pass
            iket.range_pop()
        prefetch_pages(
            kvmap,
            blocks,
            begin + step * step_size,
            ring.subview(bank * 32768),
            bars.subview(KV_READY + bank),
            page,
        )


@cute.jit
def attention_mmas(
    ring: cutlass.Array,
    operand: cutlass.Array,
    tm: Int32,
    bars: cutlass.Array,
    tiles: Int32,
    columns: cutlass.Constexpr,
) -> None:
    if tiles > 0:
        wait(bars.subview(Q_READY))
    for step in cutlass.range(tiles, unroll=1):
        bank = step & 1
        phase = (step // 2) & 1
        mem = ring.subview(bank * 32768)
        iket.range_push("gqa.wait_kv")
        while not cute.arch.mbarrier_test_wait(bars.data_ptr(KV_READY + bank), phase):
            pass
        iket.range_pop()
        # Each P_READY arrival follows the previous accumulator read. The next
        # QK can issue as soon as PV is committed, ahead of its readback.
        attn_mma(mem, operand, tm, bars.subview(QK_DONE + bank), False, columns)
        iket.range_push("gqa.wait_prob")
        while not cute.arch.mbarrier_test_wait(bars.data_ptr(P_READY + bank), phase):
            pass
        iket.range_pop()
        attn_mma(
            mem, operand, tm + columns, bars.subview(PV_DONE + bank), True, columns
        )


@cute.jit
def gathered_step(
    mem: cutlass.Array,
    operand: cutlass.Array,
    tm: Int32,
    bars: cutlass.Array,
    work: cutlass.Array,
    mail: cutlass.Array,
    base: Int32,
    row: Int32,
    start: Int32,
    seq: Int32,
    prior: Int32,
    tid: Int32,
    warp: Int32,
    maximum: cute.Tensor,
    den: cute.Tensor,
    acc: cute.Tensor,
    q: cutlass.Constexpr,
    queries: cutlass.Constexpr,
    phase: Int32,
    scales: tuple | None,
    local_heads: cutlass.Constexpr,
) -> None:
    """Patch the entire tile once, then mask each query at its own causal limit."""
    wg, t = tid // 128, tid % 128
    columns = local_heads * queries
    patch_current(
        mem, mail, base + row * WORDS, start, seq, tid, prior, q, columns, local_heads
    )
    p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
    p.barrier_cta_sync(barrier_id=4, thread_count=columns * 16)
    if warp == (2 if columns == 8 else 6):
        attn_mma(mem, operand, tm, bars.subview(TAIL_QK), False, columns)
    probabilities(
        tm,
        bars.subview(TAIL_QK),
        phase,
        work.subview(wg * 64),
        operand.subview(wg * (1024 if operand.dtype == Uint8 else 512)),
        maximum,
        den,
        acc,
        t,
        wg,
        -start,
        seq - start - (queries - 1 - wg // (local_heads // 8)),
        columns,
        scales,
    )
    p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
    p.barrier_cta_sync(barrier_id=4, thread_count=columns * 16)
    if warp == (2 if columns == 8 else 6):
        attn_mma(mem, operand, tm + columns, bars.subview(TAIL_PV), True, columns)
    accumulate(tm + columns, bars.subview(TAIL_PV), phase, acc, wg)


@cute.jit
def query_bounds(
    length: cutlass.Array, offsets: cute.Tensor | None, row: Int32, q: cutlass.Constexpr
) -> tuple[Int32, Int32, Int32]:
    """Find request, in-flight predecessors and causal KV extent for a row."""
    if cutlass.const_expr(offsets is None):
        req, prior = row // q, row % q
        seq = length.load(idx=req) - (q - 1) + prior
    else:
        assert offsets is not None
        # Adaptive verification can change the partition on every graph replay.
        # Scan the small request tile in registers. Trailing empty requests
        # repeat the end offset. Padding rows have no KV to gather or merge.
        req = Int32(0)
        start = Int32(0)
        end = offsets[1]
        for i in cutlass.range_constexpr(1, cute.size(offsets) - 1):
            after = row >= offsets[i]
            req = cutlass.select_(after, Int32(i), req)
            start = cutlass.select_(after, offsets[i], start)
            end = cutlass.select_(after, offsets[i + 1], end)
        prior = row - start
        seq = cutlass.select_(row < end, length.load(idx=req) - end + row + 1, Int32(0))
    return req, prior, seq


@cute.jit
def paged_gqa(
    ring: cutlass.Array,
    tm: Int32,
    bars: cutlass.Array,
    sums: cutlass.Array,
    arrived: cutlass.Array,
    work: cutlass.Array,
    cache: cutlass.Array,
    kvmap: tensor_map.TensorMap,
    table: cutlass.Array,
    mail: cutlass.Array,
    base: Int32,
    length: cutlass.Array,
    offsets: cute.Tensor | None,
    sinks: cutlass.Array,
    out: cutlass.Array,
    job: Int32,
    cta: Int32,
    tid: Int32,
    warp: Int32,
    partial: Int32,
    page: cutlass.Constexpr,
    bs: cutlass.Constexpr,
    stride: cutlass.Constexpr,
    sliding: cutlass.Constexpr,
    peers: cutlass.Constexpr,
    q: cutlass.Constexpr,
    splits: cutlass.Constexpr,
    teams: cutlass.Constexpr,
    queries: cutlass.Constexpr,
    use_tma: cutlass.Constexpr,
    scales: tuple | None,
    local_heads: cutlass.Constexpr,
    shards: cutlass.Constexpr,
) -> None:
    """A team stages KV once for all heads and one or two adjacent queries."""
    wg, t = tid // 128, tid % 128
    member = cta % peers
    split = job // (teams * peers)
    team = job // peers % teams
    if cutlass.const_expr(q == 8 and teams * queries >= 32 and sliding):
        # Give the teams that skip QKV work a share of every request.
        batch = teams * queries // q
        first = team % batch * q + team // batch * queries
    else:
        first = team * queries
    row = first + queries - 1
    req, prior, seq = query_bounds(length, offsets, row, q)
    blocks = table.subview(req * stride)
    columns = queries * local_heads
    # One warp group per eight heads. Two producer warps serve the whole team.
    consumer_warps = columns // 2
    my_row, group = first + wg // (local_heads // 8), wg % (local_heads // 8)
    operand = ring.subview(65536)
    if seq > 0:
        begin = (split * peers + member) * 128
        if cutlass.const_expr(sliding):
            begin += seq - 512
        step_size = peers * splits * 128
        count = cutlass.select_(
            seq > begin, (seq - begin + step_size - 1) // step_size, Int32(0)
        )
        prefix = seq - 1 - prior
        # With at least two CTAs per team and Q <= 9, at most the final
        # tile on each CTA intersects the in-flight suffix.
        tiles = Int32(0)
        if cutlass.const_expr(use_tma):
            tail = (count > 0) & (begin + (count - 1) * step_size + 128 > prefix)
            tiles = count - cutlass.select_(tail, Int32(1), Int32(0))
            if warp == consumer_warps:
                history_tiles(ring, kvmap, blocks, bars, begin, step_size, tiles, page)
            if warp == consumer_warps + 1:
                attention_mmas(ring, operand, tm, bars, tiles, columns)
        if tid < consumer_warps * 32:
            if (tiles == 0) & (count > 0) & (tid < 256):
                prefetch_suffix(
                    ring, cache, blocks, begin, prefix, tid, page, bs, columns
                )
            if count > 0:
                stage_q(
                    operand.subview(wg * (1024 if operand.dtype == Uint8 else 512)),
                    mail,
                    base + my_row * WORDS,
                    group,
                    t,
                    columns,
                )
                p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
                p.mbarrier_arrive(bars.subview(Q_READY))
            maximum = cute.make_rmem_tensor((8,), Float32)
            den = cute.make_rmem_tensor((8,), Float32)
            acc = cute.make_rmem_tensor((8,), Float32)
            start_softmax(
                maximum,
                den,
                acc,
                sinks,
                group,
                member,
                split,
                t,
                operand.dtype == Uint8,
            )
            if cutlass.const_expr(use_tma):
                end = begin + tiles * step_size
                suffix = ring.subview((tiles & 1) * 32768)
                for step in cutlass.range(tiles, unroll=1):
                    if tail & (step + 1 == tiles) & (tid < 256):
                        prefetch_suffix(
                            suffix, cache, blocks, end, prefix, tid, page, bs, columns
                        )
                    bank = step & 1
                    phase = (step // 2) & 1
                    probabilities(
                        tm,
                        bars.subview(QK_DONE + bank),
                        phase,
                        work.subview(wg * 64),
                        operand.subview(wg * (1024 if operand.dtype == Uint8 else 512)),
                        maximum,
                        den,
                        acc,
                        t,
                        wg,
                        0,
                        128,
                        columns,
                        scales,
                    )
                    p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
                    p.mbarrier_arrive(bars.subview(P_READY + bank))
                    accumulate(
                        tm + columns, bars.subview(PV_DONE + bank), phase, acc, wg
                    )
                if tail:
                    cute.arch.cp_async_wait_group(0)
                    gathered_step(
                        suffix,
                        operand,
                        tm,
                        bars,
                        work,
                        mail,
                        base,
                        row,
                        end,
                        seq,
                        prior,
                        tid,
                        warp,
                        maximum,
                        den,
                        acc,
                        q,
                        queries,
                        0,
                        scales,
                        local_heads,
                    )
            else:
                # Sliding windows can begin mid-page. Use cp.async even for
                # the first tile so history loads can overlap Q publication.
                for step in cutlass.range(count, unroll=1):
                    start = begin + step * step_size
                    bank = step & 1
                    if step + 1 < count:
                        if tid < 256:
                            prefetch_suffix(
                                ring.subview((1 - bank) * 32768),
                                cache,
                                blocks,
                                start + step_size,
                                prefix,
                                tid,
                                page,
                                bs,
                                columns,
                            )
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                    gathered_step(
                        ring.subview(bank * 32768),
                        operand,
                        tm,
                        bars,
                        work,
                        mail,
                        base,
                        row,
                        start,
                        seq,
                        prior,
                        tid,
                        warp,
                        maximum,
                        den,
                        acc,
                        q,
                        queries,
                        step & 1,
                        scales,
                        local_heads,
                    )
                    p.barrier_cta_sync(barrier_id=4, thread_count=columns * 16)
            finish_den(den, work.subview(wg * 64), t, columns)
            merge_heads(
                acc,
                maximum,
                den,
                sums,
                arrived,
                mail,
                partial,
                out,
                my_row,
                group,
                split,
                member,
                cta - member + wg,
                wg,
                t,
                peers,
                splits,
                sinks,
                scales,
                local_heads,
                shards,
            )
    elif (split == 0) & (tid < consumer_warps * 32):
        # Padding skips the merge. Only one split owns the output in that case.
        for i in cutlass.range_constexpr(8 // peers):
            out.store(
                BFloat16(0),
                idx=my_row * local_heads * 128
                + group * 1024
                + (i * peers + member) * 128
                + t,
            )


@cute.kernel
def batch_qkv_kernel(
    kvmap: cutlass.GridConstant[tensor_map.TensorMap],
    xmap: cutlass.GridConstant[tensor_map.TensorMap],
    wmap: cutlass.GridConstant[tensor_map.TensorMap],
    x: cutlass.Array,
    qg: cutlass.Array,
    kg: cutlass.Array,
    freq: cutlass.Array,
    pos: cute.Tensor,
    cache: cutlass.Array,
    table: cutlass.Array,
    length: cutlass.Array,
    offsets: cute.Tensor | None,
    slots: cutlass.Array,
    sinks: cutlass.Array,
    mail: cutlass.Array,
    epochs: cutlass.Array,
    out: cutlass.Array,
    scales: tuple | None,
    page: cutlass.Constexpr,
    bs: cutlass.Constexpr,
    stride: cutlass.Constexpr,
    sliding: cutlass.Constexpr,
    rows: cutlass.Constexpr,
    q: cutlass.Constexpr,
    queries: cutlass.Constexpr,
    use_tma: cutlass.Constexpr,
    section: cutlass.Constexpr,
    local_heads: cutlass.Constexpr,
) -> None:
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tile, cta = bid // 4, bid % 4
    columns = (rows + 7) // 8 * 8
    ncols = 64
    stages = 4 if rows > 32 else 8 if rows > 16 else STAGES
    if cutlass.const_expr(rows == 8 or (local_heads == 8 and rows < 8)):
        stages = 12
    groups = (rows + 3) // 4
    weights = cutlass.Array(
        BFloat16,
        stages * TILE + 16 * columns * 64,
        space=cutlass.AddressSpace.smem,
        alignment=1024,
    )
    operand = weights.subview(stages * TILE)
    ready = cutlass.Array(Int64, 16, space=cutlass.AddressSpace.smem, alignment=8)
    done = cutlass.Array(Int64, 27, space=cutlass.AddressSpace.smem, alignment=8)
    arrived = cutlass.Array(
        Int64, groups + 1, space=cutlass.AddressSpace.smem, alignment=8
    )
    sums = cutlass.Array(
        Float32, max(4160, groups * 512), space=cutlass.AddressSpace.smem, alignment=128
    )
    work_size = 528 if rows >= 16 else 264 if rows == 8 else 136
    work = cutlass.Array(Float32, work_size, space=cutlass.AddressSpace.smem)
    rms = cutlass.Array(Float32, (groups + 3) // 4 * 4, space=cutlass.AddressSpace.smem)
    tmem = cutlass.Array(Int32, 1, space=cutlass.AddressSpace.smem)
    epoch = epochs.load(idx=bid)
    base = epoch * rows * WORDS
    # Each pair of K tiles needs both the weight TMA and the raw X TMA.
    if tid < 16:
        p.mbarrier_init(ready.subview(tid), 2)
    consumers = 16 * local_heads * queries
    threads = max(256, consumers + (64 if use_tma else 0))
    grid = attention_grid(local_heads, rows, sliding)
    splits = 2 if rows <= 8 and not sliding else 1
    # At TP8, share the eight heads across all peers assigned to a query.
    # At TP4, each group of eight heads has one owner.
    # Keep the same history partition as uniform 4x8 verification. At TP8
    # full attention normally pairs those queries over four CTAs. Packed
    # positions need separate teams, which still fit in the 128-CTA grid.
    peers = 2 if rows in (32, 36, 64) and queries == 1 else 4
    if cutlass.const_expr(
        offsets is not None and rows == 32 and local_heads == 8 and not sliding
    ):
        peers = 4
    teams = rows // queries
    shards = peers // queries if local_heads == 8 else 1
    # Slots 0–15 belong to QKV. Attention uses the next 11 slots.
    # Both P_READY slots and Q_READY count all consumer threads.
    if tid < 27:
        p.mbarrier_init(
            done.subview(tid),
            cutlass.select_((tid >= 22) & (tid < 25), Int32(consumers), Int32(1)),
        )
    owners = local_heads // 8 * queries * shards
    if (tid < groups) | ((tid == groups) & (cta % peers < owners)):
        p.mbarrier_init(arrived.subview(tid), 1)
        p.mbarrier_arrive_expect_tx(
            arrived.subview(tid),
            cutlass.select_(
                tid == groups, Int32(peers * 1040 * 4 // shards), Int32(512 * 4)
            ),
        )
    if warp == 6:
        p.tcgen05_alloc(tmem, ncols)
        p.tcgen05_relinquish_alloc_permit()
    if (warp == 4) & (tile < local_heads + 2):
        p.prefetch_tensormap(wmap.get_ptr())
    p.fence_mbarrier_init()
    p.barrier_cta_sync()
    p.barrier_cluster_arrive_relaxed()
    p.barrier_cluster_wait()
    i = bid * threads + tid
    for j in cutlass.range(i, rows * WORDS, grid * threads, unroll=1):
        mail.store(Int32(EMPTY), idx=(1 - epoch) * rows * WORDS + j)
    if tile < local_heads + 2:
        if warp == 4:
            weights_in(wmap, weights, ready, done, tile, cta * 16, 16, 0, stages, 2)
        if warp == 5:
            inputs_in(xmap, operand, ready, cta, columns)
        if tid < 128:
            concurrent_norm(x, rms, work, cta, tid, rows)
        if warp == 6:
            matvec(
                weights, operand, ready, done, tmem.load(), 16, 0, stages, 2, columns
            )
        if tid < 128:
            iket.range_push("qkv.qkv")
            scatter_rows(tmem.load(), done.subview(15), sums, arrived, tid, cta, rows)
            publish_rows(
                sums,
                arrived,
                work,
                rms,
                qg,
                kg,
                freq,
                pos,
                cache,
                slots,
                mail,
                base,
                tile,
                cta,
                tid,
                page,
                bs,
                sliding,
                rows,
                section,
                scales,
                local_heads,
            )
            iket.range_pop()
    # QKV and attention share the same allocation. Each team owns a
    # contiguous group of CTAs in the last clusters of the grid.
    p.barrier_cluster_arrive()
    p.barrier_cluster_wait()
    first = grid - teams * peers * splits
    partial = 2 * WORDS * rows + epoch * rows * PARTIALS
    if cutlass.const_expr(splits == 2):
        for j in cutlass.range(i, rows * PARTIALS, grid * threads, unroll=1):
            mail.store(
                Int32(EMPTY), idx=2 * WORDS * rows + (1 - epoch) * rows * PARTIALS + j
            )
    # Let K2 stage the O weights once the QKV weight stream finishes.
    p.griddepcontrol("launch_dependents")
    if bid >= first:
        paged_gqa(
            attention_storage(weights, cache),
            tmem.load(),
            done.subview(16),
            sums,
            arrived.subview(groups),
            work,
            cache,
            kvmap,
            table,
            mail,
            base,
            length,
            offsets,
            sinks,
            out,
            bid - first,
            cta,
            tid,
            warp,
            partial,
            page,
            bs,
            stride,
            sliding,
            peers,
            q,
            splits,
            teams,
            queries,
            use_tma,
            scales,
            local_heads,
            shards,
        )
    if cutlass.const_expr(splits == 2):  # noqa: SIM102 - specialize before testing CTA and lane IDs
        if (bid < rows * local_heads) & (tid < 128):
            r = bid // local_heads
            _, _, seq = query_bounds(length, offsets, r, q)
            if seq > 0:
                iket.range_push("gqa.final_reduce")
                merge_pair(
                    mail,
                    partial + r * (local_heads * 260),
                    out.subview(r * local_heads * 128),
                    bid % local_heads,
                    tid,
                    local_heads,
                )
                iket.range_pop()
    p.barrier_cluster_arrive()
    p.barrier_cluster_wait()
    p.barrier_cta_sync()
    if warp == 6:
        p.tcgen05_dealloc(cutlass.inttoptr(tmem.load(), 6, Int32), ncols)
    if tid == 0:
        epochs.store(1 - epoch, idx=bid)


@cute.jit
def batch_qkv(
    w: cute.Tensor,
    x: cute.Tensor,
    qg: cute.Tensor,
    kg: cute.Tensor,
    freq: cute.Tensor,
    pos: cute.Tensor,
    cache: cute.Tensor,
    table: cute.Tensor,
    length: cute.Tensor,
    slots: cute.Tensor,
    offsets: cute.Tensor | None,
    sinks: cute.Tensor,
    mail: cute.Tensor,
    epochs: cute.Tensor,
    out: cute.Tensor,
    scales: tuple | None,
    stream: cuda.CUstream,
    page: cutlass.Constexpr,
    bs: cutlass.Constexpr,
    stride: cutlass.Constexpr,
    sliding: cutlass.Constexpr,
    rows: cutlass.Constexpr,
    q: cutlass.Constexpr,
    section: cutlass.Constexpr = None,
) -> None:
    # At TP8 two adjacent positions fill the same 16 columns as one at TP4.
    # Sliding windows have different left boundaries, so keep them separate.
    local_heads = cute.size(w, mode=[0]) // 128 - 2
    paired = (local_heads == 8 and q % 2 == 0) or (rows == 64 and q == 8)
    queries = 2 if paired and not sliding else 1
    wm = weight_map(w)
    use_tma = not sliding and page in (16, 32, 64, 128, 256)
    if cutlass.const_expr(use_tma):
        width = 128 if cache.element_type == Uint8 else 64
        km = tensor_map.create_tensor_map_tiled(
            global_address=cache.iterator.toint(),
            dtype=cache.element_type,
            global_dims=[
                width,
                page,
                256 // width,
                1 + (cache.shape[0] - page * 256) // bs,
            ],
            global_strides=[256 // (width // 8), 8, bs // (width // 8)],
            box_dims=[width, min(page, 128), 1, 1],
            swizzle=tensor_map.TensorMapSwizzle.s128b,
        )
    else:
        # The gather path never dereferences the second descriptor.
        km = wm
    batch_qkv_kernel(
        km,
        input_map(x, rows),
        wm,
        x,
        qg,
        kg,
        freq,
        pos,
        cache,
        table,
        length,
        offsets,
        slots,
        sinks,
        mail,
        epochs,
        out,
        scales,
        page,
        bs,
        stride,
        sliding,
        rows,
        q,
        queries,
        use_tma,
        section,
        local_heads,
    ).launch(
        grid=(attention_grid(local_heads, rows, sliding), 1, 1),
        block=(max(256, 16 * local_heads * queries + (64 if use_tma else 0)), 1, 1),
        cluster=(4, 1, 1),
        cooperative=True,
        use_pdl=True,
        stream=stream,
    )
