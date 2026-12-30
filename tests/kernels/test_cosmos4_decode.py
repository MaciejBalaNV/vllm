# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Blackwell numerical tests for Ultra rotary, cache and replay behavior."""

import sys

import pytest
import torch


@pytest.mark.parametrize("rows", [1, 4])
def test_k1_recompiles_only_for_changed_extents(rows: int) -> None:
    """Resize KV and the block table independently before serving graph capture."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Requires Blackwell")
    from vllm.models.cosmos4.nvidia.specialized_decode.batch import BatchAttention
    from vllm.models.cosmos4.nvidia.specialized_decode.single import Attention
    from vllm.models.cosmos4.nvidia.specialized_decode.weights import AttentionWeights

    with torch.device("cuda"):
        gamma = torch.ones(4096, dtype=torch.bfloat16)
        weights = AttentionWeights(
            gamma.new_zeros(1280, 4096),
            gamma,
            gamma[:128],
            gamma[:128],
            torch.zeros(8),
            False,
        )
        layer = (
            Attention(weights) if rows == 1 else BatchAttention(weights, rows, 1, {})
        )
        x = gamma.repeat(rows)
        positions = torch.full((rows,), 2, dtype=torch.int64)
        lengths = torch.full((rows,), 3, dtype=torch.int32)
        # Both views retain their strides across resizes. Rebinding a fresh
        # allocation of the same layout must reuse the compiled specialization.
        for pages, width, count in ((8, 8, 1), (64, 8, 2), (64, 16, 3), (64, 16, 3)):
            cache = gamma.new_zeros(pages, 2, 32, 2, 128)[:, 1]
            table = torch.zeros(rows, 64, dtype=torch.int32)[:, :width]
            table[:, 0] = torch.arange(pages - rows, pages)
            slots = table[:, 0].long() * 32 + 2
            layer(x, positions, cache, table, lengths, slots)
            assert len(layer.compiled) == count

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = layer(x, positions, cache, table, lengths, slots)
        # Two unit history values, zero current value and one zero-logit sink.
        cache[-rows:, :2, 1].fill_(1)
        graph.replay()
        assert torch.all(output == 0.5)


@pytest.mark.parametrize(
    ("batch", "q"), [(1, 1), (1, 6), (1, 8), (1, 9), (4, 9), (8, 1), (16, 1)]
)
@pytest.mark.parametrize("section", [(24, 20, 20), (32, 13, 19)])
@pytest.mark.parametrize("heads", [8, 16])
def test_k1_mrope(
    batch: int, q: int, section: tuple[int, int, int], heads: int
) -> None:
    """Replay with changing axes and check published Q/K and KV writes."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Requires Blackwell")
    from vllm.model_executor.models.cosmos4_rope import rotary_angles
    from vllm.models.cosmos4.nvidia.specialized_decode.batch import BatchAttention
    from vllm.models.cosmos4.nvidia.specialized_decode.kernels.attention import WORDS
    from vllm.models.cosmos4.nvidia.specialized_decode.single import Attention
    from vllm.models.cosmos4.nvidia.specialized_decode.weights import AttentionWeights

    rows = batch * q
    dtype = torch.bfloat16
    with torch.device("cuda"):
        gamma = torch.ones(4096, dtype=dtype)
        g = torch.ones(128, dtype=dtype)
        w = AttentionWeights(
            torch.randn((heads + 2) * 128, 4096, dtype=dtype) / 64,
            gamma,
            g,
            g,
            torch.zeros(heads),
            True,
            section,
        )
        layer = Attention(w) if rows == 1 else BatchAttention(w, rows, q, {})
        x = torch.randn(rows * 4096, dtype=dtype)
        pos = torch.zeros((3, 129), dtype=torch.int64)[:, 1 : 1 + rows]
        cache = torch.zeros(batch, 32, 2, 128, dtype=dtype)
        table = torch.arange(batch, dtype=torch.int32)[:, None]
        lengths = torch.full((batch,), q, dtype=torch.int32)
        tokens = torch.arange(rows)
        slots = (tokens // q) * 32 + tokens % q
        text = tokens + 1023

    def published() -> torch.Tensor:
        bank = 1 - int(layer.epochs[0])
        words = layer.mail[: 2 * rows * WORDS].view(2, rows, -1)[
            bank, :, : (heads + 2) * 64
        ]
        return words.view(dtype).reshape(rows, heads + 2, 128).clone()

    args = cache, table, lengths, slots
    # Position zero exposes the same rounded, normalized Q/K before rotation.
    layer(x, pos, *args)
    raw = published()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        layer(x, pos, *args)
    pos.copy_(torch.stack((text, text + 17, text * 3)))
    graph.replay()
    angles = rotary_angles(pos, 128, 10000.0, section).repeat(1, 2)[:, None]
    states = raw[:, :-1].float()
    other = torch.cat((-states[..., 64:], states[..., :64]), dim=-1)
    expected = (states * angles.cos() + other * angles.sin()).to(dtype)
    got = published()
    torch.testing.assert_close(got[:, :-1], expected, rtol=0.008, atol=0.0001)
    assert torch.equal(got[:, -1], raw[:, -1])
    assert torch.equal(cache.view(-1, 2, 128)[slots], got[:, -2:])

    pos.copy_(text)
    graph.replay()
    equal_axes = layer.out.clone()
    layer(x, text, *args)
    assert torch.equal(layer.out, equal_axes)
    layer(x, pos.contiguous(), *args)
    assert torch.equal(layer.out, equal_axes)


@pytest.mark.parametrize(
    ("batch", "q", "sliding"),
    [
        (1, 1, True),
        (1, 1, False),
        (1, 6, True),
        (1, 6, False),
        (1, 8, True),
        (1, 8, False),
        (4, 8, False),
        (1, 9, True),
        (1, 9, False),
        (2, 9, True),
        (4, 9, False),
        (4, 1, True),
        (32, 1, False),
        (8, 8, False),
    ],
)
@pytest.mark.parametrize("heads", [8, 16])
def test_fp8_k1(batch: int, q: int, sliding: bool, heads: int) -> None:
    """Check both cache writes and attention, including in-flight verification rows."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Requires Blackwell")
    from vllm.models.cosmos4.nvidia.specialized_decode.batch import BatchAttention
    from vllm.models.cosmos4.nvidia.specialized_decode.kernels.attention import WORDS
    from vllm.models.cosmos4.nvidia.specialized_decode.single import Attention
    from vllm.models.cosmos4.nvidia.specialized_decode.weights import AttentionWeights

    rows = batch * q
    bf16, fp8 = torch.bfloat16, torch.float8_e4m3fn
    scales = (0.5, 2.0, 0.25)
    page, prefix = 32, 1022
    blocks = (prefix + q + page - 1) // page
    rng = torch.Generator(device="cuda").manual_seed(42)
    with torch.device("cuda"):
        # A large sink can round every non-sink probability to zero in E4M3.
        sinks = (
            torch.full((heads,), 18.0) if q == 6 else torch.randn(heads, generator=rng)
        )
        w = AttentionWeights(
            torch.randn((heads + 2) * 128, 4096, dtype=bf16, generator=rng) / 64,
            torch.ones(4096, dtype=bf16),
            torch.ones(128, dtype=bf16),
            torch.ones(128, dtype=bf16),
            sinks,
            sliding,
            qkv_scales=scales,
        )
        k1 = Attention(w) if rows == 1 else BatchAttention(w, rows, q, {})
        x = torch.randn(rows * 4096, dtype=bf16, generator=rng)
        table = torch.randperm(batch * blocks, dtype=torch.int32, generator=rng).view(
            batch, blocks
        )
        lengths = torch.full((batch,), prefix + q, dtype=torch.int32)
        pos = (torch.arange(q) + prefix).repeat(batch)
        positions = torch.empty(3, rows + 1, dtype=torch.long)[:, :rows]
        positions.copy_(torch.stack((pos, pos + 5, pos * 3)))
        slots = (
            table.gather(1, pos.view(batch, q) // page).flatten().long() * page
            + pos % page
        )
        raw = (
            torch.randn(batch * blocks, 2, page, 2, 128, generator=rng)
            .to(fp8)
            .view(torch.uint8)
        )
        cache = raw[:, 1]
        # Poison the in-flight slots. K1 must read their values from the mailbox.
        cache[slots // page, slots % page] = 0x7F
        before = raw.clone()
        scale = torch.tensor([scales[0]] * heads + list(scales[1:]))[:, None]

    # Use the same projection specialization to isolate E4M3 conversion.
    k1(x, positions, cache.view(fp8).bfloat16(), table, lengths, slots)
    bank = 1 - int(k1.epochs[0])
    mail = k1.mail[: 2 * rows * WORDS].view(2, rows, -1)
    qkv = mail[bank, :, : (heads + 2) * 64].view(bf16).reshape(rows, heads + 2, 128)
    expected = (qkv.float() / scale).clamp(-448, 448).to(fp8)
    args = x, positions, cache, table, lengths, slots
    k1(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        k1(*args)
    for _ in range(3):
        raw.copy_(before)
        k1.out.fill_(float("nan"))  # Catch any head skipped by the merge grid.
        graph.replay()
    before[:, 1][slots // page, slots % page] = expected[:, -2:].view(torch.uint8)
    assert torch.equal(raw, before)
    bank = 1 - int(k1.epochs[0])
    words = mail[bank, :, : (heads + 2) * 32]
    published = words.view(fp8).reshape_as(expected)
    assert torch.equal(
        published.float(), expected.float()
    )  # Mailboxes canonicalize negative zero.

    # Independent causal GQA reference with FP32 softmax, sink and output.
    kv = (
        cache[table.long()]
        .view(fp8)
        .float()
        .reshape(batch, -1, 2, 128)[:, : prefix + q]
    )
    query = expected[:, :-2].float().reshape(batch, q, heads, 128) * scales[0]
    scores = torch.einsum("bqhd,btd->bqht", query, kv[:, :, 0] * scales[1]) * (
        128**-0.5
    )
    distance = pos.view(batch, q, 1, 1) - torch.arange(prefix + q, device="cuda")
    allowed = (distance >= 0) & (distance < (512 if sliding else prefix + q))
    scores.masked_fill_(~allowed, -torch.inf)
    sinks = w.sinks.expand(batch, q, heads).unsqueeze(-1)
    prob = torch.cat((scores, sinks), dim=-1).softmax(-1)[..., :-1]
    ref = torch.einsum("bqht,btd->bqhd", prob, kv[:, :, 1] * scales[2])
    error = (k1.out.float().reshape_as(ref) - ref).norm() / ref.norm()
    assert (
        error.item() < 0.04
    )  # The kernel rounds softmax probabilities to E4M3 for PV.

    # Packed K1 cannot pair neighboring queries. It must still partition
    # history the same way as uniform verification, especially at TP8 M=32.
    if isinstance(k1, BatchAttention) and q == 8 and batch <= 4 and not sliding:
        uniform = k1.out.clone()
        k1.out.fill_(float("nan"))
        cache[slots // page, slots % page] = 0x7F
        offsets = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * q
        k1(*args, offsets=offsets)
        assert torch.equal(k1.out, uniform)
        assert torch.equal(raw, before)


@pytest.mark.parametrize(("heads", "sliding"), [(16, False), (8, True)])
def test_packed_graph_replay(heads: int, sliding: bool) -> None:
    """Change row ownership and trailing padding without recapturing K1."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Requires Blackwell")
    from vllm.models.cosmos4.nvidia.specialized_decode.batch import BatchAttention
    from vllm.models.cosmos4.nvidia.specialized_decode.kernels.attention import WORDS
    from vllm.models.cosmos4.nvidia.specialized_decode.weights import AttentionWeights

    rows, page, blocks = 8, 64, 10
    fp8, bf16 = torch.float8_e4m3fn, torch.bfloat16
    rng = torch.Generator(device="cuda").manual_seed(12)
    with torch.device("cuda"):
        weights = AttentionWeights(
            torch.randn((heads + 2) * 128, 4096, dtype=bf16, generator=rng) / 64,
            torch.ones(4096, dtype=bf16),
            torch.ones(128, dtype=bf16),
            torch.ones(128, dtype=bf16),
            torch.randn(heads, generator=rng),
            sliding,
        )
        k1 = BatchAttention(weights, rows, 8, {})
        x = torch.randn(rows * 4096, dtype=bf16, generator=rng)
        table = torch.arange(3 * blocks, dtype=torch.int32).view(3, blocks)
        cache = (
            torch.randn(3 * blocks, page, 2, 128, generator=rng)
            .to(fp8)
            .view(torch.uint8)
        )
        before = cache.clone()
        pos = torch.zeros(rows, dtype=torch.long)
        slots = torch.full_like(pos, -1)
        lengths = torch.zeros(3, dtype=torch.int32)
        offsets = torch.zeros(4, dtype=torch.int32)
        args = x, pos, cache, table, lengths, slots, offsets
        k1(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            k1(*args)

        for widths in ((8, 0, 0), (3, 1, 4), (5, 2, 0), (0, 0, 0)):
            cache.copy_(before)
            slots.fill_(-1)
            start = 0
            for r, n in enumerate(widths):
                prefix = 574 + r
                pos[start : start + n] = torch.arange(prefix, prefix + n)
                slots[start : start + n] = r * blocks * page + pos[start : start + n]
                lengths[r] = prefix + n if n else 0
                start += n
                offsets[r + 1] = start
            live = slots[:start]
            cache[live // page, live % page] = 0x7F
            k1.out.fill_(float("nan"))
            graph.replay()
            assert torch.count_nonzero(k1.out[start:]) == 0
            bank = 1 - int(k1.epochs[0])
            mail = k1.mail[: 2 * rows * WORDS].view(2, rows, -1)[bank]
            qkv = (
                mail[:, : (heads + 2) * 32].view(fp8).float().view(rows, heads + 2, 128)
            )
            assert torch.equal(
                cache[live // page, live % page].view(fp8).float(), qkv[:start, -2:]
            )
            for i in range(start):
                r = next(j for j in range(3) if i < sum(widths[: j + 1]))
                end = int(pos[i]) + 1
                begin = max(0, end - 512) if sliding else 0
                kv = (
                    cache[table[r].long()].view(fp8).float().view(-1, 2, 128)[begin:end]
                )
                scores = (qkv[i, :-2] @ kv[:, 0].T) * (128**-0.5)
                prob = torch.cat((scores, weights.sinks[:, None]), dim=-1).softmax(-1)[
                    :, :-1
                ]
                ref = prob @ kv[:, 1]
                assert (k1.out[i].float().view_as(ref) - ref).norm() < 0.05 * ref.norm()


@pytest.mark.parametrize("rows", [7, 14])
def test_rc1_fused_convolutions(rows: int) -> None:
    """Compare packing, request boundaries and both residual epilogues."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Requires Blackwell")
    import vllm._C_stable_libtorch as ext

    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.model_executor.models.qwen3_dflash2 import dflash2_grouped_conv
    from vllm.models.cosmos4.nvidia.dspark import finish, prepare

    # Direct calls bypass dspark.initialize(), which resolves the native ops
    # before the first invocation of the Python wrappers.
    for name in ("cosmos4_draft_prepare", "cosmos4_draft_finish"):
        op = getattr(torch.ops._C, name, None)
        assert op is not None and op.default.has_kernel_for_dispatch_key(
            torch._C.DispatchKey.CUDA
        ), (
            f"{sys.executable} loaded {ext.__file__} without a CUDA kernel for "
            f"_C::{name}. Use the Cosmos4 fork built for SM100 or SM103."
        )

    with torch.device("cuda"):
        rng = torch.Generator(device="cuda").manual_seed(7)
        x = torch.randn(rows, 4096, dtype=torch.bfloat16, generator=rng)
        # One nonzero per output gives an exact independent tap projection.
        w = torch.eye(1024, 4096, dtype=x.dtype)
        base = torch.zeros(2, 2, 4096, dtype=x.dtype)
        base[:, 0] = 1
        gamma = torch.randn(4096, dtype=x.dtype, generator=rng)
        residual = torch.randn(x.shape, dtype=x.dtype, generator=rng)
        delta = x[:, :1024].reshape(rows, 2, 2, 256)
        ref = dflash2_grouped_conv(x, delta[:, 0], base[0], 7, 16)
        q, sf, taps = prepare(x, w, base)
        expected, scales = mxfp8_e4m3_quantize(ref, is_sf_swizzled_layout=True)
        assert torch.equal(taps, delta[:, 1])
        assert torch.equal(q.view(torch.uint8), expected.view(torch.uint8))
        # Padded scales are outside the contract of the original quantizer.
        live = torch.arange(rows)
        idx = live % 32 * 16 + live // 32 * 4
        indices = (
            idx[:, None, None] + torch.arange(32)[None, :, None] * 512 + torch.arange(4)
        )
        assert torch.equal(sf[indices], scales.view(torch.uint8).flatten()[indices])
        conv = dflash2_grouped_conv(x, taps, base[1], 7, 16)
        for attention in (None, ref):
            y, r = finish(x, taps, base[1], residual, gamma, 1e-6, attention)
            skip = residual.float()
            if attention is not None:
                skip = skip + attention.float()
            values = conv.float() + skip
            norm = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
            assert torch.equal(r, conv if attention is None else values.bfloat16())
            torch.testing.assert_close(
                y, (norm * gamma.float()).bfloat16(), atol=1e-5, rtol=0.008
            )


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("rows", [1, 8, 18])
def test_local_block_fp8_experts(tp: int, rows: int) -> None:
    """All tokens route to the same experts, including several eight-row groups."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Requires Blackwell")
    from tests.kernels.cosmos4_inputs import experts
    from vllm.models.cosmos4.nvidia.specialized_decode.batch import BatchExperts
    from vllm.models.cosmos4.nvidia.specialized_decode.single import Experts

    with torch.device("cuda"):
        weights = experts(tp)
        x = torch.ones(rows, 2048).to(torch.float8_e4m3fn).view(torch.uint8)
        ids = torch.arange(16, dtype=torch.int32).repeat(rows, 1)
        prob = torch.full((rows, 16), 2.5 / 16)
        inputs = (x, torch.ones(rows, 16), ids, prob, torch.empty(0))
        if rows == 1:
            inputs = (
                x.flatten(),
                inputs[1].flatten(),
                ids.flatten(),
                prob.flatten(),
                inputs[4],
            )
        op = (
            Experts(weights, inputs, 0, 0)
            if rows == 1
            else BatchExperts(weights, rows, 0, 0, {})
        )
        op(inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = op(inputs)
        assert result is not None
        for sign in [1, -1] * 4:
            ids.copy_(torch.arange(16, dtype=torch.int32) + (16 if sign < 0 else 0))
            graph.replay()
            # Each selected expert has unit up/gate and a signed unit down
            # weight. Padding contributes nothing, including TP8 channels 192..255.
            value = (torch.nn.functional.silu(torch.ones(())) * (1536 // tp)).bfloat16()
            expected = (sign * 2.5 * value.float()).bfloat16().expand(rows, 2048)
            torch.testing.assert_close(
                result.view(rows, 2048), expected, atol=0, rtol=0.008
            )
