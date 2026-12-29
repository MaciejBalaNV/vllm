# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-token QKV and paged GQA, plus shared attention primitives.

One cluster projects each Q/K/V head. One per eight Q heads covers sliding attention.
For full attention, twelve dedicated clusters each handle one context
split for all local heads. Two projection CTAs per head reduce the splits.
"""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64, Uint8, Uint16, cute
from cutlass.cute.experimental import iket
from cutlass.experimental import cuda as tensor_map
from cutlass.experimental import primitives as p

from vllm.models.cosmos4.nvidia.specialized_decode.kernels.common import (
    descriptor,
    quant,
    send,
    wait,
    wait_phase,
)
from vllm.models.cosmos4.nvidia.specialized_decode.kernels.projection import (
    TILE,
    inv_rms,
    matvec,
    norm_input,
    reduced,
    scatter,
    warp_sum,
    weight_map,
    weights_in,
)
from vllm.models.cosmos4.nvidia.specialized_decode.layout import EMPTY

STAGES = 12
WORDS = 18 * 64
SPLITS = 12
PARTIALS = SPLITS * 16 * 130


@cute.jit
def word_at(mailbox: cutlass.Array, offset: Int32) -> Int32:
    word = mailbox.load(idx=offset, is_volatile=True)
    while word == Int32(EMPTY):
        word = mailbox.load(idx=offset, is_volatile=True)
    return word


@cute.jit
def rotary_angle(
    pos: cute.Tensor,
    freq: cutlass.Array,
    row: Int32,
    tid: Int32,
    section: cutlass.Constexpr,
) -> Float32:
    """Use the same frequency slot for both halves of a Q/K pair."""
    slot = tid % 64
    if cutlass.const_expr(section is None):
        position = pos[row]
    else:
        # Match rope.rotary_angles. The remaining high slots belong to time.
        axis = slot % 3
        height = (axis == 1) & (slot < 3 * section[1])
        width = (axis == 2) & (slot < 3 * section[2])
        position = pos[cutlass.select_(height | width, axis, Int32(0)), row]
    return Float32(Int32(position)) * freq.load(idx=slot)


# Scale probabilities relative to the running peak across the full E4M3 range.
# The FP32 denominator uses the unrounded exponential.
P_SCALE = 448.0


@cute.jit
def attention_storage(storage: cutlass.Array, cache: cutlass.Array) -> cutlass.Array:
    """Reuse projection SMEM in the cache's element type after the QKV handoff."""
    if cutlass.const_expr(cache.dtype == Uint8):
        assert storage.shape is not None
        return cutlass.Array(
            storage.ir_value(),
            shape=(storage.shape[0] * 2,),
            dtype=Uint8,
            addrspace=cutlass.AddressSpace.smem.value,
            alignment=1024,
        )
    else:
        return storage


@cute.jit
def publish_head(
    y: BFloat16,
    cache: cutlass.Array,
    slot: Int64,
    mail: cutlass.Array,
    base: Int32,
    head: Int32,
    tid: Int32,
    page: cutlass.Constexpr,
    bs: cutlass.Constexpr,
    scales: tuple | None,
    local_heads: cutlass.Constexpr,
) -> None:
    """Publish a 32-bit word with identical rounding for paged and in-flight KV."""
    if cutlass.const_expr(cache.dtype == Uint8):
        assert scales is not None
        scale = cutlass.select_(
            head < local_heads,
            scales[0],
            cutlass.select_(head == local_heads, scales[1], scales[2]),
        )
        value = quant(Float32(y), scale).bitcast(Uint8)
        bits = Int32(value)
        # The high byte must never create the negative-zero mailbox sentinel.
        bits = cutlass.select_(bits == 0x80, Int32(0), bits)
        pair = bits | (cute.arch.shuffle_sync_bfly(bits, 1) << 8)
        word = pair | (cute.arch.shuffle_sync_bfly(pair, 2) << 16)
        pack = 4
    else:
        value = y
        bits = Int32(y.bitcast(Uint16))
        bits = cutlass.select_(bits == 0x8000, Int32(0), bits)
        word = bits | (cute.arch.shuffle_sync_bfly(bits, 1) << 16)
        pack = 2
    if tid % pack == 0:
        dst = base + head * (128 // pack) + tid // pack
        p.store_ext(word.ir_value(), mail.subview(dst), order="volatile")
    if (head >= local_heads) & (slot >= 0):
        idx = (
            slot // page * bs
            + slot % page * 256
            + Int64((head - local_heads) * 128 + tid)
        )
        cache.store(value, idx=idx)


@cute.jit
def project(
    weights: cutlass.Array,
    operand: cutlass.Array,
    ready: cutlass.Array,
    done: cutlass.Array,
    tm: Int32,
    arrived: cutlass.Array,
    sums: cutlass.Array,
    work: cutlass.Array,
    x: cutlass.Array,
    gamma: cutlass.Array,
    wmap: tensor_map.TensorMap,
    qg: cutlass.Array,
    kg: cutlass.Array,
    freq: cutlass.Array,
    pos: cute.Tensor,
    cache: cutlass.Array,
    slot: Int64,
    mail: cutlass.Array,
    base: Int32,
    tid: Int32,
    warp: Int32,
    head: Int32,
    cta: Int32,
    page: cutlass.Constexpr,
    bs: cutlass.Constexpr,
    vs: cutlass.Constexpr,
    rope: cutlass.Constexpr,
    section: cutlass.Constexpr,
    scales: tuple | None,
    local_heads: cutlass.Constexpr,
) -> None:
    # The first weight transfer and all input vectors share one completion barrier.
    group = 2 if local_heads == 8 else 1
    if warp == 4:
        weights_in(wmap, weights, ready, done, head, cta * 16, 16, 0, STAGES, group)
    if tid < 128:
        norm_input(x, gamma, operand, work, ready, cta, tid)
    if warp == 6:
        matvec(weights, operand, ready, done, tm, 16, 0, STAGES, group)
    if tid < 128:
        scatter(tm, done.subview(15), sums, arrived, cta, tid)
        if cta == 0:
            val = Float32(BFloat16(reduced(sums, arrived, tid)))
            iket.range_push("qkv.normalize_publish")
            if head < local_heads + 1:
                z = inv_rms(val * val, work.subview(4), tid, 128, 128, 2)
                scale = cutlass.select_(
                    head < local_heads, qg.load(idx=tid), kg.load(idx=tid)
                )
                val = Float32(BFloat16(val * z * Float32(scale)))
                if cutlass.const_expr(rope):
                    work.store(val, idx=8 + tid)
                    p.barrier_cta_sync(barrier_id=3, thread_count=128)
                    other = work.load(idx=8 + (tid ^ 64))
                    phi = rotary_angle(pos, freq, Int32(0), tid, section)
                    val = val * cute.math.cos(phi) + cutlass.select_(
                        tid < 64, -other, other
                    ) * cute.math.sin(phi)
            publish_head(
                BFloat16(val),
                cache,
                slot,
                mail,
                base,
                head,
                tid,
                page,
                bs,
                scales,
                local_heads,
            )
            iket.range_pop()


@cute.jit
def vector_coords(tid: Int32, vec: cutlass.Constexpr) -> tuple:
    """Map a 16-byte KV vector into the same 128-byte swizzle as the TMA path."""
    width = vec * 8
    d = tid % (128 // vec) * vec
    row = tid // (128 // vec)
    dst = d // width * 128 * width + row * width + ((d % width) ^ ((row % 8) * vec))
    return d, row, dst


@cute.jit
def copy_kv_vector(
    mem: cutlass.Array,
    cache: cutlass.Array,
    block: Int32,
    offset: Int32,
    d: Int32,
    dst: Int32,
    bs: cutlass.Constexpr,
    vs: cutlass.Constexpr,
) -> None:
    vec = 16 if cache.dtype == Uint8 else 8
    src = Int64(block) * bs + Int64(offset) * 256 + Int64(d)
    for h in cutlass.range_constexpr(2):
        values = cache.load(idx=src + h * vs, vector_size=vec, alignment=16)
        mem.store(values, idx=dst + h * 16384, alignment=16)


@cute.jit
def gather_tile(
    mem: cutlass.Array,
    cache: cutlass.Array,
    table: cutlass.Array,
    start: Int32,
    seq: Int32,
    tid: Int32,
    page: cutlass.Constexpr,
    bs: cutlass.Constexpr,
    vs: cutlass.Constexpr,
) -> None:
    """Load only completed rows. The current token comes from the mailbox."""
    iket.range_push("gqa.history")
    vec = 16 if cache.dtype == Uint8 else 8
    width = vec * 8
    d, row, dst = vector_coords(tid, vec)
    for j in cutlass.range_constexpr(64 // vec):
        tok = start + j * (2 * vec) + row
        offset = dst + j * 2 * vec * width
        if (tok >= 0) & (tok < seq - 1):
            block = table.load(idx=tok // page)
            copy_kv_vector(mem, cache, block, tok % page, d, offset, bs, vs)
        else:
            for h in cutlass.range_constexpr(2):
                zero = Uint8(0) if cache.dtype == Uint8 else BFloat16(0)
                mem.store((zero,) * vec, idx=offset + h * 16384, alignment=16)
    iket.range_pop()


@cute.jit
def copy_current(
    mem: cutlass.Array,
    mail: cutlass.Array,
    base: Int32,
    row: Int32,
    tid: Int32,
    local_heads: cutlass.Constexpr,
) -> None:
    if cutlass.const_expr(mem.dtype == Uint8):
        if tid < 64:
            d = tid % 32 * 4
            dst = tid // 32 * 16384 + row * 128 + (d ^ ((row % 8) * 16))
            word = word_at(mail, base + local_heads * 32 + tid)
            mem.store(
                (Uint8(word), Uint8(word >> 8), Uint8(word >> 16), Uint8(word >> 24)),
                idx=dst,
                alignment=4,
            )
    else:
        h = tid // 64
        d = tid % 64 * 2
        dst = h * 16384 + d // 64 * 8192 + row * 64 + ((d % 64) ^ ((row % 8) * 8))
        word = word_at(mail, base + local_heads * 64 + tid)
        mem.store(Uint16(word).bitcast(BFloat16), idx=dst)
        mem.store(Uint16(word >> 16).bitcast(BFloat16), idx=dst + 1)


@cute.jit
def stage_q(
    operand: cutlass.Array,
    mail: cutlass.Array,
    base: Int32,
    group: Int32,
    tid: Int32,
    columns: cutlass.Constexpr,
    threads: cutlass.Constexpr = 128,
) -> None:
    iket.range_push("gqa.wait_q")
    words = 256 if operand.dtype == Uint8 else 512
    for h in cutlass.range_constexpr(words // threads):
        idx = h * threads + tid
        word = word_at(mail, base + group * words + idx)
        if cutlass.const_expr(operand.dtype == Uint8):
            row = idx // 32
            dst = row * 128 + ((idx % 32 * 4) ^ (row * 16))
            operand.store(
                (Uint8(word), Uint8(word >> 8), Uint8(word >> 16), Uint8(word >> 24)),
                idx=dst,
                alignment=4,
            )
        else:
            row = idx // 64
            d = idx % 64 * 2
            dst = d // 64 * (columns * 64) + row * 64 + ((d % 64) ^ (row * 8))
            operand.store(Uint16(word).bitcast(BFloat16), idx=dst)
            operand.store(Uint16(word >> 16).bitcast(BFloat16), idx=dst + 1)
    iket.range_pop()


@cute.jit
def attn_mma(
    mem: cutlass.Array,
    operand: cutlass.Array,
    tm: Int32,
    bar: cutlass.Array,
    pv: cutlass.Constexpr,
    columns: cutlass.Constexpr = 8,
) -> None:
    # K-major QK and MN-major V share 128-byte rows. E4M3 takes one
    # 128x128 slab per head, BF16 takes two 128x64 slabs.
    fp8 = mem.dtype == Uint8
    dtype = Float8E4M3FN if fp8 else BFloat16
    kind = p.Tcgen05MMAKind.F8F6F4 if fp8 else p.Tcgen05MMAKind.F16
    a = p.Tcgen05SmemDesc.build(
        start_address=mem.subview(16384 if pv else 0),
        leading_byte_offset=16384 if pv else 16,
        stride_byte_offset=1024,
        layout=p.Tcgen05SmemSwizzle.SWIZZLE_128B,
    )
    b = descriptor(operand, columns * 128 if pv else 0)
    inst = p.Tcgen05InstrDesc.build(
        c_dtype=Float32,
        a_dtype=dtype,
        b_dtype=dtype,
        m_dim=128,
        n_dim=columns,
        a_major=1 if pv else 0,
    )
    p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
    if p.elect_sync():
        for k in cutlass.range_constexpr(4 if fp8 else 8):
            da = a + (k * (256 if fp8 else 128) if pv else k // 4 * 1024 + k % 4 * 2)
            db = b + (k // 4 * columns * 8 + k % 4 * 2)
            p.tcgen05_mma(
                kind,
                p.CTAGroup.CTA_1,
                cutlass.inttoptr(tm, 6, Int32),
                da,
                db,
                inst,
                k != 0,
            )
        p.tcgen05_commit(bar)


@cute.jit
def read_acc(tm: Int32, bar: cutlass.Array, phase: Int32) -> cutlass.Vector:
    wait_phase(bar, phase)
    p.tcgen05_fence(p.Tcgen05Fence.AFTER_THREAD_SYNC)
    result = p.tcgen05_ld("32x32b", cutlass.inttoptr(tm, 6, Float32), num=8)
    p.tcgen05_wait(p.Tcgen05Wait.LOAD)
    p.tcgen05_fence(p.Tcgen05Fence.BEFORE_THREAD_SYNC)
    return result


@cute.jit
def start_softmax(
    maximum: cute.Tensor,
    den: cute.Tensor,
    acc: cute.Tensor,
    sinks: cutlass.Array,
    group: Int32,
    member: Int32,
    split: Int32,
    t: Int32,
    fp8: cutlass.Constexpr,
) -> None:
    for i in cutlass.range_constexpr(8):
        acc[i] = Float32(0)
        if cutlass.const_expr(fp8):
            # Include the sink at merge. A large sink would round small E4M3
            # probabilities to zero before PV. Stay above the masked score.
            maximum[i] = Float32(-1e20)
            den[i] = Float32(0)
        else:
            maximum[i] = sinks.load(idx=group * 8 + i)
            den[i] = cutlass.select_(
                (member == 0) & (split == 0) & (t == 0), Float32(1), Float32(0)
            )


@cute.jit
def probabilities(
    tm: Int32,
    bar: cutlass.Array,
    phase: Int32,
    work: cutlass.Array,
    operand: cutlass.Array,
    maximum: cute.Tensor,
    den: cute.Tensor,
    acc: cute.Tensor,
    t: Int32,
    wg: Int32,
    first_key: Int32,
    valid_keys: Int32,
    columns: cutlass.Constexpr,
    scales: tuple | None,
) -> None:
    """One warp group owns eight heads. Only maxima cross warps per tile."""
    score = read_acc(tm + wg * 8, bar, phase)
    vals = cute.make_rmem_tensor((8,), Float32)
    valid = (t >= first_key) & (t < valid_keys)
    qk_scale = Float32(0.08838834764831845)
    if cutlass.const_expr(operand.dtype == Uint8):
        assert scales is not None
        qk_scale *= scales[0] * scales[1]
    iket.range_push("gqa.softmax")
    for i in cutlass.range_constexpr(8):
        v = cutlass.select_(valid, score[i] * qk_scale, Float32(-1e30))
        vals[i] = v
        peak = cute.arch.warp_redux_sync(v, "fmax")
        if t % 32 == 0:
            work.store(peak, idx=i * 4 + t // 32)
    p.barrier_cta_sync(barrier_id=2, thread_count=columns * 16)
    for i in cutlass.range_constexpr(8):
        peak = maximum[i]
        for j in cutlass.range_constexpr(4):
            peak = cute.arch.fmax(peak, work.load(idx=i * 4 + j))
        f = cute.math.exp(maximum[i] - peak, fastmath=True)
        maximum[i] = peak
        acc[i] *= f
        prob = cute.math.exp(vals[i] - peak, fastmath=True)
        den[i] = den[i] * f + prob
        if cutlass.const_expr(operand.dtype == Uint8):
            offset = columns * 128 + i * 128 + (t ^ (i * 16))
            operand.store(
                Float8E4M3FN(prob * Float32(P_SCALE)).bitcast(Uint8), idx=offset
            )
        else:
            offset = (
                columns * 128 + t // 64 * columns * 64 + i * 64 + ((t % 64) ^ (i * 8))
            )
            operand.store(BFloat16(prob), idx=offset)
    iket.range_pop()


@cute.jit
def accumulate(
    tm: Int32, bar: cutlass.Array, phase: Int32, acc: cute.Tensor, wg: Int32
) -> None:
    value = read_acc(tm + wg * 8, bar, phase)
    for i in cutlass.range_constexpr(8):
        acc[i] += value[i]


@cute.jit
def finish_den(
    den: cute.Tensor, work: cutlass.Array, t: Int32, columns: cutlass.Constexpr
) -> None:
    # Each lane's partial sum and the numerator share the running maximum.
    # Reduce once, after the last PV.
    iket.range_push("gqa.sum")
    for i in cutlass.range_constexpr(8):
        part = warp_sum(den[i])
        if t % 32 == 0:
            work.store(part, idx=i * 4 + t // 32)
    p.barrier_cta_sync(barrier_id=3, thread_count=columns * 16)
    for i in cutlass.range_constexpr(8):
        total = Float32(0)
        for j in cutlass.range_constexpr(4):
            total += work.load(idx=i * 4 + j)
        den[i] = total
    iket.range_pop()


@cute.jit
def merge_factor(local_peak: Float32, peak: Float32) -> Float32:
    return cute.math.exp(local_peak - peak, fastmath=True)


@cute.jit
def publish_scalar(mail: cutlass.Array, i: Int32, val: Float32) -> None:
    bits = val.bitcast(Int32)
    p.store_ext(
        cutlass.select_(bits == Int32(EMPTY), Int32(0), bits).ir_value(),
        mail.subview(i),
        order="volatile",
    )


@cute.jit
def merge_splits(
    mail: cutlass.Array,
    partial: Int32,
    tid: Int32,
    bid: Int32,
    sums: cutlass.Array,
    out: cutlass.Array,
    local_heads: cutlass.Constexpr,
) -> None:
    # Two CTAs per head. Each 64-thread group folds three context splits.
    # The producer publishes a numerator, a maximum and a softmax sum.
    iket.range_push("gqa.wait_splits")
    h = bid // 2
    col = bid % 2 * 64 + tid % 64
    vals = cute.make_rmem_tensor((9,), Float32)
    pending = cutlass.Boolean(True)
    while pending:
        pending = cutlass.Boolean(False)
        for j in cutlass.range_constexpr(3):
            offset = partial + ((tid // 64 + j * 4) * local_heads + h) * 130
            for k in cutlass.range_constexpr(3):
                word = mail.load(
                    idx=offset + (col if k == 0 else 127 + k), is_volatile=True
                )
                pending |= word == Int32(EMPTY)
                vals[j * 3 + k] = Int32(word).bitcast(Float32)
    iket.range_pop()
    peak = cute.arch.fmax(vals[1], cute.arch.fmax(vals[4], vals[7]))
    x = Float32(0)
    z = Float32(0)
    for j in cutlass.range_constexpr(3):
        adj = merge_factor(vals[j * 3 + 1], peak)
        x += vals[j * 3] * adj
        z += vals[j * 3 + 2] * adj
    sums.store(x, idx=tid)
    sums.store(peak, idx=256 + tid)
    sums.store(z, idx=512 + tid)
    p.barrier_cta_sync()
    if tid < 64:
        for j in cutlass.range_constexpr(1, 4):
            peak = cute.arch.fmax(peak, sums.load(idx=256 + j * 64 + tid))
        final = Float32(0)
        total = Float32(0)
        for j in cutlass.range_constexpr(4):
            adj = merge_factor(sums.load(idx=256 + j * 64 + tid), peak)
            final += sums.load(idx=j * 64 + tid) * adj
            total += sums.load(idx=512 + j * 64 + tid) * adj
        out.store(BFloat16(final / total), idx=h * 128 + col)


@cute.jit
def merge_heads(
    acc: cute.Tensor,
    maximum: cute.Tensor,
    den: cute.Tensor,
    sums: cutlass.Array,
    arrived: cutlass.Array,
    mail: cutlass.Array,
    partial: Int32,
    out: cutlass.Array,
    row: Int32,
    group: Int32,
    split: Int32,
    member: Int32,
    owner: Int32,
    local_owner: Int32,
    t: Int32,
    peers: cutlass.Constexpr,
    splits: cutlass.Constexpr,
    sinks: cutlass.Array,
    scales: tuple | None,
    local_heads: cutlass.Constexpr,
    shards: cutlass.Constexpr,
) -> None:
    """Distribute each eight-head reduction across the team's destination CTAs."""
    # With two queries, CTAs 0/2 own the first query and 1/3 the second.
    # Even peers with no history must contribute to every head.
    spacing = peers // shards
    width = 8 // shards
    iket.range_push("gqa.merge")
    for i in cutlass.range_constexpr(8):
        num = acc[i]
        if cutlass.const_expr(scales is not None):
            assert scales is not None
            num *= scales[2] * Float32(1.0 / P_SCALE)
        dest = owner + i // width * spacing
        send(num, sums, member * 1024 + i * 128 + t, arrived, dest)
        if t == i:
            send(maximum[i], sums, 4096 + member * 16 + i, arrived, dest)
            send(den[i], sums, 4104 + member * 16 + i, arrived, dest)
    receiver = member if shards == 1 else member % spacing
    if receiver == local_owner:
        wait(arrived)
        for part in cutlass.range_constexpr(width):
            i = part if shards == 1 else member // spacing * width + part
            # A sharded owner needs the peak for its own subset of heads.
            peak = (
                maximum[part]
                if cutlass.const_expr(shards == 1)
                else sums.load(idx=4096 + i)
            )
            for j in cutlass.range_constexpr(0 if shards == 1 else 1, peers):
                peak = cute.arch.fmax(peak, sums.load(idx=4096 + j * 16 + i))
            num = Float32(0)
            if cutlass.const_expr(scales is not None):
                sink = cutlass.select_(
                    split == 0, sinks.load(idx=group * 8 + i), Float32(-1e30)
                )
                peak = cute.arch.fmax(peak, sink)
                total = merge_factor(sink, peak)
            else:
                total = Float32(0)
            for j in cutlass.range_constexpr(peers):
                f = merge_factor(sums.load(idx=4096 + j * 16 + i), peak)
                num += sums.load(idx=j * 1024 + i * 128 + t) * f
                total += sums.load(idx=4104 + j * 16 + i) * f
            head = group * 8 + i
            if cutlass.const_expr(splits == 1):
                out.store(
                    BFloat16(num / total), idx=(row * local_heads + head) * 128 + t
                )
            else:
                offset = partial + ((row * splits + split) * local_heads + head) * 130
                publish_scalar(mail, offset + t, num)
                if t == 0:
                    publish_scalar(mail, offset + 128, peak)
                    publish_scalar(mail, offset + 129, total)
    iket.range_pop()


@cute.jit
def attention(
    mem: cutlass.Array,
    operand: cutlass.Array,
    tm: Int32,
    done: cutlass.Array,
    sums: cutlass.Array,
    arrived: cutlass.Array,
    work: cutlass.Array,
    cache: cutlass.Array,
    table: cutlass.Array,
    mail: cutlass.Array,
    base: Int32,
    seq: Int32,
    sinks: cutlass.Array,
    out: cutlass.Array,
    tile: Int32,
    partial: Int32,
    cta: Int32,
    tid: Int32,
    warp: Int32,
    page: cutlass.Constexpr,
    bs: cutlass.Constexpr,
    vs: cutlass.Constexpr,
    sliding: cutlass.Constexpr,
    scales: tuple | None,
    local_heads: cutlass.Constexpr,
    shards: cutlass.Constexpr,
) -> None:
    heads = 8 if sliding else local_heads
    splits = 1 if sliding else SPLITS
    wg = Int32(0) if heads == 8 else tid // 128
    group = tile - (local_heads + 2) if sliding else wg
    split = Int32(0) if sliding else tile - (local_heads + 2)
    t = tid % 128
    maximum = cute.make_rmem_tensor((8,), Float32)
    acc = cute.make_rmem_tensor((8,), Float32)
    den = cute.make_rmem_tensor((8,), Float32)
    start_softmax(
        maximum, den, acc, sinks, group, cta, split, t, operand.dtype == Uint8
    )
    begin = (seq - 512 if sliding else split * 512) + cta * 128
    count = (
        Int32(1)
        if sliding
        else cutlass.select_(
            seq > begin, (seq - begin + splits * 512 - 1) // (splits * 512), Int32(0)
        )
    )
    for step in cutlass.range(count, unroll=1):
        start = begin + 512 * splits * step
        gather_tile(mem, cache, table, start, seq, tid, page, bs, vs)
        p.barrier_cta_sync()
        current = seq - 1 - start
        if (current >= 0) & (current < 128) & (tid < 128):
            copy_current(mem, mail, base, current, tid, local_heads)
        if step == 0:
            stage_q(
                operand.subview(wg * (1024 if operand.dtype == Uint8 else 512)),
                mail,
                base,
                group,
                tid if heads == 8 else t,
                heads,
                256 if heads == 8 else 128,
            )
        p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
        p.barrier_cta_sync()
        if warp == 6:
            attn_mma(mem, operand, tm, done, False, heads)
        if tid < heads * 16:
            probabilities(
                tm,
                done,
                step & 1,
                work.subview(wg * 64),
                operand.subview(wg * (1024 if operand.dtype == Uint8 else 512)),
                maximum,
                den,
                acc,
                t,
                wg,
                -start,
                seq - start,
                heads,
                scales,
            )
        p.fence_proxy("async_shared", space=p.SharedSpace.shared_cta)
        p.barrier_cta_sync()
        if warp == 6:
            attn_mma(mem, operand, tm + heads, done.subview(1), True, heads)
        if tid < heads * 16:
            accumulate(tm + heads, done.subview(1), step & 1, acc, wg)
        p.barrier_cta_sync()
    if tid < heads * 16:
        finish_den(den, work.subview(wg * 64), t, heads)
        merge_heads(
            acc,
            maximum,
            den,
            sums,
            arrived,
            mail,
            partial,
            out,
            Int32(0),
            group,
            split,
            cta,
            wg,
            wg,
            t,
            4,
            splits,
            sinks,
            scales,
            local_heads,
            shards,
        )


@cute.kernel
def attention_kernel(
    wmap: cutlass.GridConstant[tensor_map.TensorMap],
    x: cutlass.Array,
    gamma: cutlass.Array,
    qg: cutlass.Array,
    kg: cutlass.Array,
    freq: cutlass.Array,
    pos: cute.Tensor,
    cache: cutlass.Array,
    table: cutlass.Array,
    length: cutlass.Array,
    slots: cutlass.Array,
    sinks: cutlass.Array,
    mail: cutlass.Array,
    epochs: cutlass.Array,
    out: cutlass.Array,
    scales: tuple | None,
    page: cutlass.Constexpr,
    bs: cutlass.Constexpr,
    vs: cutlass.Constexpr,
    sliding: cutlass.Constexpr,
    section: cutlass.Constexpr,
    local_heads: cutlass.Constexpr,
) -> None:
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    cta = bid % 4
    tile = bid // 4
    weights = cutlass.Array(
        BFloat16, STAGES * TILE, space=cutlass.AddressSpace.smem, alignment=1024
    )
    operand = cutlass.Array(
        BFloat16, 16 * 512, space=cutlass.AddressSpace.smem, alignment=1024
    )
    ready = cutlass.Array(Int64, 16, space=cutlass.AddressSpace.smem, alignment=8)
    done = cutlass.Array(Int64, 18, space=cutlass.AddressSpace.smem, alignment=8)
    arrived = cutlass.Array(Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    sums = cutlass.Array(Float32, 4160, space=cutlass.AddressSpace.smem, alignment=128)
    work = cutlass.Array(Float32, 136, space=cutlass.AddressSpace.smem)
    tmem = cutlass.Array(Int32, 1, space=cutlass.AddressSpace.smem)
    epoch = epochs.load(idx=bid)
    base = epoch * WORDS
    if tid < 16:
        p.mbarrier_init(
            ready.subview(tid), cutlass.select_(tid == 0, Int32(129), Int32(1))
        )
        p.mbarrier_init(done.subview(tid), 1)
    if (tid >= 16) & (tid < 18):
        p.mbarrier_init(done.subview(tid), 1)
    if (tid == 0) & (cta == 0):
        p.mbarrier_init(arrived, 1)
        p.mbarrier_arrive_expect_tx(arrived, 512 * 4)
    shards = 4 if local_heads == 8 else 1
    owners = (1 if sliding else local_heads // 8) * shards
    if (tid == 0) & (cta < owners):
        p.mbarrier_init(arrived.subview(1), 1)
        p.mbarrier_arrive_expect_tx(arrived.subview(1), 4160 * 4 // shards)
    if warp == 6:
        p.tcgen05_alloc(tmem, 32)
        p.tcgen05_relinquish_alloc_permit()
    if (warp == 4) & (tile < local_heads + 2):
        p.prefetch_tensormap(wmap.get_ptr())
    p.fence_mbarrier_init()
    p.barrier_cta_sync()
    p.barrier_cluster_arrive_relaxed()
    p.barrier_cluster_wait()
    if (tile < local_heads + 2) & (cta == 0) & (tid < 64):
        mail.store(Int32(EMPTY), idx=(1 - epoch) * WORDS + tile * 64 + tid)
    partial = 2 * WORDS + epoch * PARTIALS
    if cutlass.const_expr(not sliding):
        idx = bid * 256 + tid
        if idx < SPLITS * local_heads * 130:
            mail.store(Int32(EMPTY), idx=2 * WORDS + (1 - epoch) * PARTIALS + idx)
    if tile < local_heads + 2:
        project(
            weights,
            operand,
            ready,
            done,
            tmem.load(),
            arrived,
            sums,
            work,
            x,
            gamma,
            wmap,
            qg,
            kg,
            freq,
            pos,
            cache,
            slots.load(),
            mail,
            base,
            tid,
            warp,
            tile,
            cta,
            page,
            bs,
            vs,
            sliding,
            section,
            scales,
            local_heads,
        )
    if cutlass.const_expr(not sliding):
        p.barrier_cluster_arrive()
        p.barrier_cluster_wait()
        if tile < local_heads // 2:
            merge_splits(mail, partial, tid, bid, sums, out, local_heads)
    # Overlap the O weight loads with attention after the QKV weight stream finishes.
    p.griddepcontrol("launch_dependents")
    if tile >= local_heads + 2:
        attention(
            attention_storage(weights, cache),
            attention_storage(operand, cache),
            tmem.load(),
            done.subview(16),
            sums,
            arrived.subview(1),
            work,
            cache,
            table,
            mail,
            base,
            length.load(),
            sinks,
            out,
            tile,
            partial,
            cta,
            tid,
            warp,
            page,
            bs,
            vs,
            sliding,
            scales,
            local_heads,
            shards,
        )
    p.barrier_cta_sync()
    if warp == 6:
        p.tcgen05_dealloc(cutlass.inttoptr(tmem.load(), 6, Int32), 32)
    if tid == 0:
        epochs.store(1 - epoch, idx=bid)


@cute.jit
def qkv_attention(
    w: cute.Tensor,
    x: cute.Tensor,
    gamma: cute.Tensor,
    qg: cute.Tensor,
    kg: cute.Tensor,
    freq: cute.Tensor,
    pos: cute.Tensor,
    cache: cute.Tensor,
    table: cute.Tensor,
    length: cute.Tensor,
    slots: cute.Tensor,
    sinks: cute.Tensor,
    mail: cute.Tensor,
    epochs: cute.Tensor,
    out: cute.Tensor,
    scales: tuple | None,
    stream: cuda.CUstream,
    page: cutlass.Constexpr,
    bs: cutlass.Constexpr,
    vs: cutlass.Constexpr,
    sliding: cutlass.Constexpr,
    section: cutlass.Constexpr = None,
) -> None:
    local_heads = cute.size(w, mode=[0]) // 128 - 2
    clusters = local_heads + 2 + (local_heads // 8 if sliding else SPLITS)
    if cutlass.const_expr(local_heads == 8):
        wm = weight_map(w)
    else:
        wm = tensor_map.create_tensor_map_tiled_from_view(
            w, (128, 64), swizzle=tensor_map.TensorMapSwizzle.s128b
        )
    attention_kernel(
        wm,
        x,
        gamma,
        qg,
        kg,
        freq,
        pos,
        cache,
        table,
        length,
        slots,
        sinks,
        mail,
        epochs,
        out,
        scales,
        page,
        bs,
        vs,
        sliding,
        section,
        local_heads,
    ).launch(
        grid=(4 * clusters, 1, 1),
        block=(256, 1, 1),
        cluster=(4, 1, 1),
        cooperative=True,
        use_pdl=True,
        stream=stream,
    )
