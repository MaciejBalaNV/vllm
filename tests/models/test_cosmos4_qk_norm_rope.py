# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.compilation.decorators import ignore_torch_compile
from vllm.config import CompilationMode
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.models import cosmos4
from vllm.model_executor.models.cosmos4_rope import DEFAULT_MROPE_SECTION, rotary_angles
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.cosmos4 import Cosmos4TextConfig
from vllm.utils.torch_utils import set_default_torch_dtype


@pytest.mark.parametrize("num_tokens", [1, 8, 37])
@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "multimodal"])
@torch.inference_mode()
def test_cosmos4_gather_rope_cos_sin(num_tokens: int, multimodal: bool) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if multimodal:
        positions = torch.arange(256, device=device).view(4, 64)[:3, :num_tokens]
    else:
        positions = torch.arange(num_tokens, device=device)
    cache = cosmos4._packed_rope_cache(torch.arange(256, device=device), 128, 10000.0)
    cos, sin = cosmos4._gather_rope_cos_sin(cache, positions, DEFAULT_MROPE_SECTION)
    angles = rotary_angles(positions, 128, 10000.0, DEFAULT_MROPE_SECTION)
    emb = torch.cat((angles, angles), dim=-1).unsqueeze(1)
    torch.testing.assert_close(cos, emb.cos(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(sin, emb.sin(), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("axes", [1, 3])
def test_cosmos4_padded_rotary_positions(axes):
    cache = cosmos4._packed_rope_cache(torch.arange(16), 128, 10000.0)
    positions = torch.tensor([0, 7, 15, 100000000, -100000000])
    if axes == 3:
        positions = positions.expand(3, -1)
    actual = cosmos4._gather_rope_cos_sin(cache, positions, DEFAULT_MROPE_SECTION)
    valid = cosmos4._gather_rope_cos_sin(
        cache, positions[..., :3], DEFAULT_MROPE_SECTION
    )
    for result, expected in zip(actual, valid):
        torch.testing.assert_close(result[:3], expected, rtol=0, atol=0)


@torch.library.custom_op("cosmos4_test::qkv_stub", mutates_args=())
def _qkv_stub(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((x, x[:, :128], x[:, -128:]), dim=-1).contiguous()


@_qkv_stub.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], x.shape[1] + 256), dtype=x.dtype, device=x.device)


@torch.library.custom_op("cosmos4_test::attn_stub", mutates_args=())
def _attn_stub(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (q * 0.5 + k.repeat(1, 8) * 0.25 + v.repeat(1, 8) * 0.25).contiguous()


@_attn_stub.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(q)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform.is_device_capability_family(100),
    reason="requires GB200-class CUDA hardware",
)
@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "multimodal"])
@pytest.mark.parametrize(
    "method,algo", [(None, None), ("modelopt", "FP8"), ("modelopt_fp4", "NVFP4")]
)
@torch.inference_mode()
def test_cosmos4_serving_qk_norm_rope(monkeypatch, multimodal, method, algo) -> None:
    torch.compiler.reset()
    torch.manual_seed(4352)

    class QKV(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.num_heads = 8
            self.num_kv_heads = 1

        def forward(self, x):
            return _qkv_stub(x)

    class Attention(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, q, k, v):
            return _attn_stub(q, k, v)

    @ignore_torch_compile
    class Backbone(cosmos4.Cosmos4TextModel):
        pass

    monkeypatch.setattr(cosmos4, "QKVParallelLinear", QKV)
    monkeypatch.setattr(
        cosmos4, "RowParallelLinear", lambda *args, **kwargs: nn.Identity()
    )
    monkeypatch.setattr(cosmos4, "Attention", Attention)
    monkeypatch.setattr(cosmos4, "Cosmos4MLP", lambda *args, **kwargs: nn.Identity())
    ctx = 16389
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=Cosmos4TextConfig(
                hidden_size=1024,
                num_hidden_layers=2,
                num_attention_heads=8,
                num_key_value_heads=1,
                vocab_size=16,
                head_dim=128,
                mlp_only_layers=[0, 1],
                use_attention_sinks=False,
                layer_types=["sliding_attention", "full_attention"],
            ),
            max_model_len=ctx,
            enforce_eager=False,
            dtype=torch.bfloat16,
        ),
        quant_config=(
            get_quantization_config(method).from_config({"quant_algo": algo})
            if method
            else None
        ),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE,
            backend="inductor",
            inductor_compile_config={},
        ),
        cache_config=None,
        additional_config={},
    )
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        model = Backbone(vllm_config=config)
        config.model_config.enforce_eager = True
        assert Backbone(vllm_config=config).qk_rope_cache is None

    model._set_aux_hidden_state_layers((0, 1, 2))
    sliding, full = (layer.self_attn for layer in model.layers)
    assert sliding.use_cached_rope
    assert not full.use_cached_rope
    cache = model.qk_rope_cache
    assert cache.shape == (ctx, 128) and cache.dtype == torch.float32
    assert "qk_rope_cache" not in model.state_dict()
    text = torch.tensor([0, 97, 12000, ctx - 1], device="cuda")
    pos = torch.stack((text, text // 3, text // 2)) if multimodal else text
    x = torch.randn(4, 1024, dtype=torch.bfloat16, device="cuda")
    options = {"combo_kernels": True, "emulate_precision_casts": False}
    compiled = torch.compile(
        model.forward, fullgraph=True, dynamic=True, options=options
    )
    eager = model(None, pos, x)
    actual = compiled(None, pos, x)
    model.qk_rope_cache = None
    expected = compiled(None, pos, x)
    assert len(actual[1]) == len(expected[1]) == 3
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=8e-3)

    model.qk_rope_cache = cache
    cache.zero_()
    torch.testing.assert_close(model(None, pos, x), eager, atol=0, rtol=0)
    assert not torch.equal(compiled(None, pos, x)[0], actual[0])
