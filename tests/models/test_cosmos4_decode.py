# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract tests for native Ultra decode and DSpec."""

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch

from vllm.config import KVTransferConfig
from vllm.models.cosmos4.nvidia.specialized_decode.config import (
    _supports_fused_kv,
    use_specialized_decode,
)
from vllm.models.cosmos4.nvidia.specialized_decode.shapes import (
    PACKED_SHAPES,
    SHAPES,
    DecodeContext,
    PackedInputs,
    plan_decode,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

if TYPE_CHECKING:
    from tests.conftest import VllmRunner

pytestmark = pytest.mark.skip_global_cleanup


def context(batch: int, q: int) -> DecodeContext:
    rows = batch * q
    return DecodeContext(
        torch.empty(batch, 1, 32, 256, dtype=torch.bfloat16),
        torch.arange(rows),
        torch.arange(batch, dtype=torch.int32)[:, None],
        torch.full((batch,), q, dtype=torch.int32),
        KVCacheLayout.LBHNC.layer_view_order,
        "auto",
        torch.bfloat16,
        batch,
        q,
        rows,
    )


@pytest.mark.parametrize(("batch", "q"), sorted(SHAPES))
def test_position_views(batch: int, q: int) -> None:
    rows = batch * q
    ctx = context(batch, q)
    # The GPU runner reserves an extra column even for its largest graph.
    pos = torch.arange(3 * 129).view(3, 129)[:, :rows]
    for positions in (torch.arange(rows), pos, pos.contiguous()):
        plan = plan_decode(positions, [ctx])
        assert plan is not None
        shape, (layer,) = plan
        assert shape == (batch, q)
        assert layer.positions is positions
        assert layer.slots.numel() == rows
    for invalid in (pos[:2], pos[:, :-1], pos.int(), pos.unsqueeze(0)):
        assert plan_decode(invalid, [ctx]) is None


@pytest.mark.parametrize("logical", ["fp8", "fp8_e4m3"])
@pytest.mark.parametrize("storage", [torch.uint8, torch.float8_e4m3fn])
def test_interleaved_and_mixed_pages(logical: str, storage: torch.dtype) -> None:
    pos = torch.arange(6)
    # Two layers share a physical page. K1 must preserve its full pitch.
    pages = torch.zeros(2, 2, 1, 32, 256, dtype=storage)[:, 1]
    bf16 = context(1, 6)
    ctx = bf16._replace(cache=pages, kv_dtype=logical, q_dtype=torch.float8_e4m3fn)
    plan = plan_decode(pos, [ctx, bf16])
    assert plan is not None
    fp8, other = plan[1]
    assert fp8.cache.data_ptr() == pages.data_ptr()
    assert fp8.cache.dtype == torch.uint8 and other.cache.dtype == torch.bfloat16
    assert fp8.cache.stride() == (2 * 32 * 256, 256, 128, 1)
    for invalid in [
        None,
        ctx._replace(q_dtype=torch.bfloat16),
        ctx._replace(kv_dtype="fp8_e5m2"),
        ctx._replace(slots=pos.int()),
        ctx._replace(cache=pages.bfloat16()),
        ctx._replace(cache=pages[..., ::2]),
    ]:
        assert plan_decode(pos, [ctx, invalid]) is None


@pytest.mark.parametrize(("rows", "storage_shape"), sorted(PACKED_SHAPES.items()))
def test_packed_decode_metadata(rows: int, storage_shape: tuple[int, int]) -> None:
    """Request count and query capacity are independent for adaptive graphs."""
    batch = (rows + 8) // 9 + 1
    offsets = (torch.arange(batch + 1, dtype=torch.int32) * 9).clamp_max(rows)
    ctx = context(batch, 9)._replace(offsets=offsets, rows=rows)
    pos = torch.arange(rows)
    plan = plan_decode(pos, [ctx])
    assert plan is not None
    shape, (layer,) = plan
    assert shape == storage_shape and isinstance(layer, PackedInputs)
    assert layer.offsets is offsets and layer.lengths is ctx.seq_lens
    for invalid in (
        None,
        offsets.long(),
        offsets[:-1],
        offsets.repeat_interleave(2)[::2],
    ):
        assert plan_decode(pos, [ctx._replace(offsets=invalid)]) is None
    assert plan_decode(pos, [ctx._replace(width=10)]) is None


def test_reject_unsupported_shapes_and_mixed_groups() -> None:
    # Pairing adjacent positions on this tile requires known request boundaries.
    ctx = context(8, 8)
    assert (
        plan_decode(
            torch.arange(64),
            [ctx._replace(offsets=torch.arange(9, dtype=torch.int32) * 8)],
        )
        is None
    )
    assert plan_decode(torch.arange(2), [context(2, 1)]) is None
    assert plan_decode(torch.arange(17), [context(1, 17)]) is None
    assert plan_decode(torch.arange(8), [context(1, 8), context(8, 1)]) is None


def test_request_level_connectors_only() -> None:
    children = [
        {"kv_connector": name, "kv_role": "kv_both"}
        for name in ("NixlConnector", "MooncakeStoreConnector")
    ]
    transfer = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"connectors": children},
    )
    assert _supports_fused_kv(transfer)
    for extra in (
        {"kv_connector_module_path": "external"},
        {"kv_connector": "LMCacheConnectorV1"},
        {"kv_connector_extra_config": {"transfer_mode": "layerwise"}},
    ):
        invalid = replace(
            transfer,
            kv_connector_extra_config={
                "connectors": [children[0], children[1] | extra]
            },
        )
        assert not _supports_fused_kv(invalid)
    assert not _supports_fused_kv(replace(transfer, kv_connector_extra_config={}))


@pytest.mark.parametrize(("tp", "layer_kib"), [(4, 264), (8, 504)])
def test_tp_mailbox_views(tp: int, layer_kib: int) -> None:
    """Each local view must address the same bytes as its multicast pointer."""
    from vllm.models.cosmos4.nvidia.specialized_decode.layout import (
        MailboxLayout,
        layer_buffers,
    )

    layout = MailboxLayout(tp)
    storage = torch.empty(2 * layout.layer, dtype=torch.int32)
    base, handle = 1 << 40, object()
    offset = 0
    for layer in range(2):
        buffers = layer_buffers((storage, base, handle), layer, tp)
        for (local, multicast, owner), size in zip(
            buffers, (layout.inbox, layout.tail), strict=True
        ):
            assert owner is handle
            assert local.numel() == size
            assert local.data_ptr() - storage.data_ptr() == multicast - base == offset
            offset += local.nbytes
        assert offset == (layer + 1) * layer_kib * 1024
    assert offset == storage.nbytes


@pytest.mark.parametrize("tp", [4, 8])
def test_front_weight_packing(tp: int) -> None:
    from vllm.models.cosmos4.nvidia.specialized_decode.weights import front_weights

    # Two columns distinguish interleaved up/gate rows from interleaved elements.
    router, latent, up, gate = (
        torch.arange(5632 * 2).view(-1, 2).split([512, 2048, 1536, 1536])
    )
    for rank in range(tp):
        u, g = up.chunk(tp)[rank], gate.chunk(tp)[rank]
        packed = front_weights(router, latent, u, g, rank, tp)
        r, local, shared = packed.split([512, 2048 // tp, 3072 // tp])
        assert torch.equal(r, router)
        assert torch.equal(local, latent.chunk(tp)[rank])
        a, b = shared.chunk(2) if tp == 4 else (shared[::2], shared[1::2])
        assert torch.equal(a, u)
        assert torch.equal(b, g)


def test_rc1_quantizes_only_the_input_projections() -> None:
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        ReplicatedLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.quantization.online.mxfp8 import (
        Mxfp8OnlineLinearMethod,
    )
    from vllm.model_executor.models.qwen3_dspark_conv import _projection_quant_config

    config = _projection_quant_config()
    for layer_cls, name in [
        (QKVParallelLinear, "self_attn.qkv_proj"),
        (MergedColumnParallelLinear, "mlp.gate_up_proj"),
    ]:
        result = config.resolve_quant_method_cls(layer_cls, f"draft.layers.94.{name}")
        assert result is not None and result[-1] is Mxfp8OnlineLinearMethod
    for layer_cls, name in [
        (ReplicatedLinear, "mlp_conv.kernel_projection"),
        (RowParallelLinear, "mlp.down_proj"),
        (RowParallelLinear, "self_attn.o_proj"),
        (ReplicatedLinear, "attention_conv.kernel_projection"),
        (ReplicatedLinear, "fc"),
    ]:
        assert (
            config.resolve_quant_method_cls(layer_cls, f"draft.layers.94.{name}")
            is None
        )


@pytest.mark.parametrize("rows", [7, 14, 133])
def test_draft_fake_ops_preserve_projection_layout(rows: int) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm.models.cosmos4.nvidia.dspark import finish, prepare

    with FakeTensorMode(), torch.device("cuda:0"):
        x = torch.empty(rows, 4096, dtype=torch.bfloat16)
        base = x.new_empty((2, 2, 4096))
        q, sf, delta = prepare(x, x.new_empty((1024, 4096)), base)
        assert q.shape == x.shape and q.dtype == torch.float8_e4m3fn
        assert sf.shape == (((rows + 127) // 128) * 16384,) and sf.dtype == torch.uint8
        assert delta.shape == (rows, 2, 256)
        y, residual = finish(
            x, delta, x.new_empty((2, 4096)), x, x.new_empty((4096,)), 1e-6, None
        )
        assert y.shape == residual.shape == x.shape
        assert y.dtype == residual.dtype == torch.bfloat16


def test_explicit_decode_rejects_non_ultra_before_allocating_layers(
    tmp_path: Path,
) -> None:
    from tests.models.test_cosmos4_mlp import _cosmos4_config
    from vllm.model_executor.models.cosmos4 import Cosmos4ForCausalLM

    config = _cosmos4_config(tmp_path)
    assert not use_specialized_decode(config)
    config.additional_config = {"cosmos4_specialized_decode": True}
    with pytest.raises(ValueError, match="Ultra 461B"):
        Cosmos4ForCausalLM(vllm_config=config)
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="LMCacheConnectorV1", kv_role="kv_both"
    )
    assert not use_specialized_decode(config)


@pytest.fixture
def ultra_checkpoint(tmp_path: Path) -> Path:
    from vllm.transformers_utils.configs.cosmos4 import Cosmos4TextConfig

    Cosmos4TextConfig(
        architectures=["Cosmos4ForCausalLM"],
        hidden_size=4096,
        intermediate_size=13824,
        num_hidden_layers=94,
        num_attention_heads=64,
        moe_latent_size=2048,
        moe_intermediate_size=1536,
        shared_expert_intermediate_size=1536,
    ).save_pretrained(tmp_path)
    return tmp_path


def test_specialized_decode_accepts_legacy_vlm_rope(ultra_checkpoint: Path) -> None:
    from vllm.engine.arg_utils import EngineArgs

    # Keep the exported config in its original form until the HF loader reads it.
    path = ultra_checkpoint / "config.json"
    text = json.loads(path.read_text())
    text.pop("rope_parameters", None)
    text["rope_theta"] = 10000
    vlm = {
        "model_type": "cosmos4",
        "architectures": ["Cosmos4ForConditionalGeneration"],
        "text_config": text,
    }
    path.write_text(json.dumps(vlm))
    config = EngineArgs(
        model=str(ultra_checkpoint),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        additional_config={"cosmos4_specialized_decode": True},
    ).create_engine_config()
    assert config.model_config.hf_text_config.rope_parameters["rope_theta"] == 10000


def test_specialized_decode_rejects_nested_rope_theta_at_startup(
    ultra_checkpoint: Path, vllm_runner: "type[VllmRunner]"
) -> None:
    # The legacy top-level theta still defaults to 10000.
    with pytest.raises(ValueError, match="requires rope_theta=10000, got 500000"):
        vllm_runner(
            str(ultra_checkpoint),
            load_format="dummy",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            enforce_eager=True,
            hf_overrides={
                "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0}
            },
            additional_config={"cosmos4_specialized_decode": True},
        )


@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "vlm"])
def test_specialized_decode_rejects_online_linear_at_startup(
    ultra_checkpoint: Path,
    vllm_runner: "type[VllmRunner]",
    multimodal: bool,
) -> None:
    from vllm.transformers_utils.configs.cosmos4 import Cosmos4Config, Cosmos4TextConfig

    if multimodal:
        Cosmos4Config(
            architectures=["Cosmos4ForConditionalGeneration"],
            text_config=Cosmos4TextConfig.from_pretrained(ultra_checkpoint),
            vision_config={"deepstack_visual_indexes": []},
        ).save_pretrained(ultra_checkpoint)
    with pytest.raises(ValueError, match="requires BF16 target projections") as exc:
        vllm_runner(
            str(ultra_checkpoint),
            load_format="dummy",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            enforce_eager=True,
            quantization="online",
            quantization_config={
                "linear": "fp8_per_block",
                "moe": "fp8_per_block",
                "ignore": ["*visual*"],
            },
            additional_config={
                "cosmos4_specialized_decode": True,
                "cosmos4_draft_mxfp8": True,
            },
        )
    prefix = "language_model.model" if multimodal else "model"
    assert f"{prefix}.layers.1.self_attn.qkv_proj" in str(exc.value)
    assert '{"moe":"fp8_per_block"}' in str(exc.value)
    assert '"cosmos4_specialized_decode":false' in str(exc.value)


def test_specialized_decode_checks_effective_projection_targets(
    ultra_checkpoint: Path,
) -> None:
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.models.cosmos4 import Cosmos4ForCausalLM

    projection = "language_model.model.layers.93.mlp.shared_expert.down_proj"
    config = EngineArgs(
        model=str(ultra_checkpoint),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enforce_eager=True,
        quantization="online",
        quantization_config={"targets": {projection: "fp8_per_block"}},
        additional_config={"cosmos4_draft_mxfp8": True},
    ).create_engine_config()
    assert not use_specialized_decode(config)
    config.additional_config = {"cosmos4_specialized_decode": True}
    with pytest.raises(ValueError, match="BF16") as exc:
        Cosmos4ForCausalLM(vllm_config=config, prefix="language_model")
    assert projection in str(exc.value)
    # The same rule does not match the text-only prefix. TP1 is rejected next.
    with pytest.raises(ValueError, match="plain TP4 or TP8"):
        Cosmos4ForCausalLM(vllm_config=config)


@pytest.mark.parametrize(
    "options",
    [
        {"moe": "fp8_per_block"},
        {
            "moe": "fp8_per_block",
            "linear": "fp8_per_block",
            "ignore": [
                "*.self_attn.*",
                "*.mlp.latent_*",
                "*.shared_expert.gate_proj",
                "*.shared_expert.up_proj",
                "*.shared_expert.down_proj",
            ],
        },
        {
            "targets": {
                "*.mlp.experts": "fp8_per_block",
                "model.layers.0.self_attn.qkv_proj": "fp8_per_block",
            }
        },
    ],
)
def test_specialized_decode_accepts_quantization_outside_fused_projections(
    ultra_checkpoint: Path, options: dict[str, object]
) -> None:
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    config = EngineArgs(
        model=str(ultra_checkpoint),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enforce_eager=True,
        quantization="online",
        quantization_config=options,
        additional_config={"cosmos4_specialized_decode": True},
    ).create_engine_config()
    assert isinstance(config.quant_config, OnlineQuantizationConfig)
    assert config.quant_config.ignored_layers == options.get("ignore", [])
    assert config.additional_config == {"cosmos4_specialized_decode": True}


@pytest.mark.parametrize("tp", [1, 4])
def test_encoder_only_skips_decode_validation(tmp_path: Path, tp: int) -> None:
    from tests.models.test_cosmos4_mlp import _cosmos4_config
    from vllm.config.multimodal import MultiModalConfig

    # The VLM's text subconfig retains the parent worker's multimodal role.
    config = _cosmos4_config(tmp_path)
    config.parallel_config.tensor_parallel_size = tp
    config.additional_config = {"cosmos4_specialized_decode": True}
    config.model_config.multimodal_config = MultiModalConfig(mm_encoder_only=True)
    assert not use_specialized_decode(config)

    config.model_config.multimodal_config.mm_encoder_only = False
    with pytest.raises(ValueError, match="Ultra 461B"):
        use_specialized_decode(config)


def test_decode_graph_preparation_uses_physical_request_grid(tmp_path: Path) -> None:
    from tests.models.test_cosmos4_mlp import _cosmos4_config
    from vllm.config import CUDAGraphMode
    from vllm.models.cosmos4.nvidia.model_state import capture_shapes

    config = _cosmos4_config(tmp_path)
    compilation = config.compilation_config
    compilation.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    compilation.max_cudagraph_capture_size = 8
    compilation.max_decode_cudagraph_capture_tokens = 8
    compilation.decode_cudagraph_capture_request_sizes = [1, 2, 4, 8, 16]
    assert capture_shapes(config) == [(1, 1), (4, 1), (8, 1)]
    compilation.cudagraph_mode = CUDAGraphMode.PIECEWISE
    assert capture_shapes(config) == []
