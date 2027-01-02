# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from tests.config_utils import create_test_model_config
from vllm.config import VllmConfig, get_layers_from_vllm_config, set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.reload.layerwise import (
    get_layerwise_info,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.models.cosmos4 import Cosmos4ForCausalLM
from vllm.transformers_utils.configs.cosmos4 import Cosmos4TextConfig
from vllm.utils.torch_utils import set_default_torch_dtype


def _cosmos4_config(
    tmp_path: Path,
    *,
    fp8: bool = False,
    loop_passes: int = 0,
    moe: bool = False,
    head_dtype: str | None = None,
) -> VllmConfig:
    text_config = Cosmos4TextConfig(
        architectures=["Cosmos4ForCausalLM"],
        vocab_size=256,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=3 if loop_passes else 1,
        mlp_only_layers=[0, 1, 2] if loop_passes else [0],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        use_attention_sinks=False,
        loop_enabled=bool(loop_passes),
        loop_num_passes=loop_passes or 2,
        loop_core_start=1,
        loop_core_end=2,
    )
    if moe:
        text_config.mlp_only_layers = []
        text_config.moe_latent_size = 128
        text_config.moe_intermediate_size = 128
        text_config.num_experts = 4
        text_config.num_experts_per_tok = 2
        text_config.num_shared_experts = 0
    if fp8:
        text_config.quantization_config = {
            "quant_method": "modelopt",
            "quant_algo": "FP8",
        }
    text_config.save_pretrained(tmp_path)
    return EngineArgs(
        model=str(tmp_path),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        hf_overrides={"head_dtype": head_dtype} if head_dtype else {},
        enforce_eager=True,
    ).create_engine_config()


@contextmanager
def _model(config: VllmConfig) -> Generator[Cosmos4ForCausalLM]:
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(config.model_config.dtype),
        torch.device(config.device_config.device_type),
    ):
        yield Cosmos4ForCausalLM(vllm_config=config)


@pytest.mark.parametrize("packed", [False, True])
@torch.no_grad()
def test_cosmos4_buffers_all_experts_for_online_quantization(
    tmp_path: Path, dist_init: None, packed: bool
) -> None:
    """Every expert shard must reach the loader before quantization starts."""
    config = _cosmos4_config(tmp_path, moe=True)
    prefix = "model.layers.0.mlp.experts"
    gate, up, down = (
        torch.full((4, 128, 128), value, dtype=torch.bfloat16) for value in (1, 2, 3)
    )
    weights = [(f"{prefix}.down_proj", down)]
    if packed:
        weights.append((f"{prefix}.gate_up_proj", torch.cat((gate, up), dim=1)))
    else:
        weights.extend([(f"{prefix}.gate_proj", gate), (f"{prefix}.up_proj", up)])

    with _model(config) as model:
        experts = model.get_submodule(f"{prefix}.routed_experts")
        # Use the same meta parameters and loaders as online quantization.
        # Defer packing so we can inspect the shards on any backend.
        record_metadata_for_reloading(experts)
        initialize_layerwise_reload(experts, defer_processing=True)
        assert model.load_weights(weights) == {
            f"{prefix}.routed_experts.w13_weight",
            f"{prefix}.routed_experts.w2_weight",
        }
        info = get_layerwise_info(experts)
        assert info.load_numel == gate.numel() + up.numel() + down.numel()
        expected = {"w1": gate, "w3": up, "w2": down}
        for _, args in info.loaded_weights:
            shard = args.arguments["shard_id"]
            expert = args.arguments["expert_id"]
            assert torch.equal(args.arguments["loaded_weight"], expected[shard][expert])


@pytest.mark.parametrize("layout", ["split", "fused", "indexed", "short_row"])
@torch.no_grad()
def test_cosmos4_rejects_incomplete_experts(tmp_path, dist_init, layout):
    config = _cosmos4_config(tmp_path, moe=True)
    prefix = "model.layers.0.mlp.experts"
    with _model(config) as model:
        weights = {
            name: torch.ones_like(param, device="cpu")
            for name, param in model.named_parameters()
            if not name.startswith(prefix)
        }
        if layout in ("indexed", "short_row"):
            weights.update(
                {
                    f"{prefix}.{expert}.{proj}_proj.weight": torch.ones(128, 128)
                    for expert in range(4)
                    for proj in ("gate", "up", "down")
                }
            )
            last_up = f"{prefix}.3.up_proj.weight"
            if layout == "indexed":
                del weights[last_up]
            else:
                weights[last_up] = weights[last_up][:-1]
        else:
            weights[f"{prefix}.down_proj"] = torch.ones(4, 128, 128)
            if layout == "fused":
                weights[f"{prefix}.gate_up_proj"] = torch.ones(3, 256, 128)
            else:
                weights[f"{prefix}.gate_proj"] = torch.ones(4, 128, 128)
                weights[f"{prefix}.up_proj"] = torch.ones(3, 128, 128)
        save_file(weights, tmp_path / "model.safetensors")
        loader = DefaultModelLoader(config.load_config)
        with pytest.raises(ValueError, match="experts"):
            loader.load_weights(model, config.model_config)


@pytest.mark.parametrize("packed", [False, True])
@torch.inference_mode()
def test_cosmos4_mlp_checkpoint_matches_split_swiglu(tmp_path, dist_init, packed):
    config = _cosmos4_config(tmp_path)
    with _model(config) as model:
        prefix = "model.layers.0.mlp"
        down = torch.eye(128, dtype=torch.bfloat16)
        gate = down.roll(1, dims=0)
        up = -down.roll(2, dims=0)
        weights = [(f"{prefix}.down_proj.weight", down)]
        if packed:
            weights.append((f"{prefix}.gate_up_proj.weight", torch.cat((gate, up))))
        else:
            weights.extend(
                [(f"{prefix}.up_proj.weight", up), (f"{prefix}.gate_proj.weight", gate)]
            )
        assert model.load_weights(weights) == {
            f"{prefix}.down_proj.weight",
            f"{prefix}.gate_up_proj.weight",
        }
        process_weights_after_loading(model, config.model_config, down.device)
        x = torch.linspace(-2, 2, 384, dtype=torch.bfloat16).reshape(3, 128)
        product = F.silu(F.linear(x, gate).float()) * F.linear(x, up).float()
        expected = F.linear(product.to(x.dtype), down)
        actual = model.model.layers[0].mlp(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_cosmos4_fused_qkv_scales(tmp_path: Path, dist_init: None) -> None:
    config = _cosmos4_config(tmp_path, fp8=True)
    with _model(config) as model:
        prefix = "model.layers.0.self_attn.qkv_proj"
        scales = {"weight_scale": 0.125, "input_scale": 0.25}
        model.load_weights(
            (f"{prefix}.{key}", torch.tensor(value, dtype=torch.float32))
            for key, value in scales.items()
        )
        for key, value in scales.items():
            actual = model.get_parameter(f"{prefix}.{key}")
            torch.testing.assert_close(actual, torch.full_like(actual, value))


@pytest.mark.parametrize("head_dtype", [None, "model"])
@torch.inference_mode()
def test_cosmos4_logits_match_dense_projection(tmp_path, dist_init, head_dtype):
    config = _cosmos4_config(tmp_path, head_dtype=head_dtype)
    with _model(config) as model:
        generator = torch.Generator(device=model.lm_head.weight.device).manual_seed(0)
        weight = torch.randn(256, 128, generator=generator)
        x = torch.randn(3, 128, generator=generator)
        model.load_weights([("lm_head.weight", weight)])
        if head_dtype == "model":
            expected = F.linear(x, weight)
        elif x.is_cpu:
            expected = F.linear(x.float(), weight.float())
        else:
            expected = torch.mm(x, weight.T, out_dtype=torch.float32)
        torch.testing.assert_close(model.compute_logits(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize(
    "layers,width,heads",
    [(48, 2048, 32), (94, 4096, 64)],
    ids=["super", "ultra"],
)
def test_cosmos4_head_default(multimodal, layers, width, heads):
    config = {
        "model_type": "cosmos4_text",
        "architectures": ["Cosmos4ForCausalLM"],
        "num_hidden_layers": layers,
        "hidden_size": width,
        "num_attention_heads": heads,
    }
    if multimodal:
        config = {
            "model_type": "cosmos4",
            "architectures": ["Cosmos4ForConditionalGeneration"],
            "text_config": config,
        }
    assert (
        create_test_model_config(config, dtype="bfloat16").head_dtype == torch.float32
    )


@pytest.mark.parametrize("passes", [2, 3])
def test_cosmos4_loop_uses_separate_kv_caches(
    tmp_path: Path, dist_init: None, passes: int
) -> None:
    config = _cosmos4_config(tmp_path, loop_passes=passes)
    with _model(config):
        prefix = "model.layers.1.self_attn"
        assert set(get_layers_from_vllm_config(config, Attention)) == {
            f"model.layers.{idx}.self_attn.attn" for idx in range(3)
        } | {f"{prefix}.loop_pass{i}.attn" for i in range(1, passes)}
