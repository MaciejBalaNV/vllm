# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission checks that run without importing CUDA or CuTe."""

from copy import copy
from typing import TYPE_CHECKING

import torch

from vllm.config import CompilationMode, KVTransferConfig, VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.cosmos4_weight_map import (
    TEXT_PACKED_MODULES,
    VLM_PACKED_MODULES,
)
from vllm.models.cosmos4.nvidia.specialized_decode.shapes import FP8_KV_DTYPES
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

logger = init_logger(__name__)

ROPE_THETA = 10000.0

# The six linear weights consumed directly by K1, K2 and K4. Layer zero
# uses the normal decoder, and K3 has its own block-FP8 expert contract.
BF16_PROJECTIONS = (
    "self_attn.qkv_proj",
    "self_attn.o_proj",
    "mlp.latent_down_proj",
    "mlp.latent_up_proj",
    "mlp.shared_expert.gate_up_proj",
    "mlp.shared_expert.down_proj",
)


def _supports_fused_kv(transfer: KVTransferConfig) -> bool:
    # Fused attention skips per-layer KV hooks. Only admit built-ins whose
    # wait_for_layer_load and save_kv_layer are both no-ops.
    # Check each child since external modules can override built-in names.
    extra = transfer.kv_connector_extra_config
    if (
        transfer.kv_connector_module_path is not None
        or extra.get("transfer_mode") == "layerwise"
    ):
        return False
    if transfer.kv_connector == "MultiConnector":
        children = extra.get("connectors", [])
        return bool(children) and all(
            _supports_fused_kv(KVTransferConfig(**child)) for child in children
        )
    return transfer.kv_connector in (
        "NixlConnector",
        "NixlPullConnector",
        "NixlPushConnector",
        "MooncakeStoreConnector",
    )


def _requested(config: VllmConfig) -> bool:
    # Encoder workers still construct the text model on the meta device
    # before replacing it with a stage placeholder.
    if config.is_mm_encoder_only:
        return False
    options = config.additional_config
    if (
        not isinstance(options, dict)
        or options.get("cosmos4_specialized_decode") is not True
    ):
        return False
    transfer = config.kv_transfer_config
    if (
        transfer is None
        or transfer.kv_connector is None
        or _supports_fused_kv(transfer)
    ):
        return True
    logger.warning_once(
        "Using standard Cosmos4 decode for KV connector %s. "
        "Fused attention skips per-layer KV transfer hooks.",
        transfer.kv_connector,
    )
    return False


def _check_projections(
    online: "OnlineQuantizationConfig", model_prefix: str, num_layers: int
) -> None:
    from vllm.model_executor.layers.linear import LinearBase

    if online.args.linear is None and online.args.targets is None:
        return
    for index in range(1, num_layers):
        for projection in BF16_PROJECTIONS:
            name = f"{model_prefix}.layers.{index}.{projection}"
            if online.resolve_quant_method_cls(LinearBase, name) is not None:
                raise ValueError(
                    "cosmos4_specialized_decode requires BF16 target projections, "
                    f"but online quantization selects {name}. "
                    "For specialized decode use --quantization online "
                    '--quantization-config \'{"moe":"fp8_per_block"}\' or set '
                    '"cosmos4_specialized_decode":false in --additional-config '
                    "to keep linear quantization."
                )


def _check_rope_theta(config: VllmConfig) -> None:
    # Transformers normalizes legacy rope_theta and rope_scaling into rope_parameters.
    theta = config.model_config.hf_text_config.rope_parameters.get("rope_theta")
    if theta != ROPE_THETA:
        raise ValueError(
            f"Cosmos4 specialized decode requires rope_theta={ROPE_THETA:g}, "
            f"got {theta}. Disable cosmos4_specialized_decode to use this checkpoint."
        )


def verify_specialized_decode_config(config: VllmConfig) -> None:
    """Check CLI settings before worker creation and quantization backend setup."""
    if not _requested(config):
        return
    _check_rope_theta(config)
    from vllm.config.quantization import resolve_quantization_config
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    model = config.model_config
    if model.quantization is None:
        return
    args = resolve_quantization_config(model.quantization, model.quantization_config)
    if args is None:
        return
    online = OnlineQuantizationConfig(args)
    # Match the loader's fused-shard names for ignore and targets rules.
    if model.is_multimodal_model:
        online.packed_modules_mapping = VLM_PACKED_MODULES
        prefix = "language_model.model"
    else:
        online.packed_modules_mapping = TEXT_PACKED_MODULES
        prefix = "model"
    _check_projections(online, prefix, model.hf_text_config.num_hidden_layers)


def use_specialized_decode(config: VllmConfig, model_prefix: str = "model") -> bool:
    if not _requested(config):
        return False
    validate_deployment(config, model_prefix)
    return True


def validate_deployment(config: VllmConfig, model_prefix: str = "model") -> None:
    """Reject unsupported configurations before allocating any layer weights."""
    # Kernel constants determine the math and the TP mailbox layout.
    text = config.model_config.hf_text_config
    required = {
        "num_hidden_layers": 94,
        "hidden_size": 4096,
        "num_attention_heads": 64,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "attention_bias": False,
        "use_qk_norm": True,
        "use_attention_sinks": True,
        "sliding_window": 512,
        "full_attention_rope": False,
        "rms_norm_eps": 1e-6,
        "mlp_only_layers": [0],
        "num_experts": 512,
        "num_experts_per_tok": 16,
        "moe_latent_size": 2048,
        "moe_intermediate_size": 1536,
        "use_latent_norm": True,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "num_shared_experts": 1,
        "shared_expert_intermediate_size": 1536,
    }
    mismatches = [
        key for key, value in required.items() if getattr(text, key, None) != value
    ]
    if mismatches:
        raise ValueError(
            "Specialized decode requires Ultra 461B. "
            f"Incompatible fields: {', '.join(mismatches)}"
        )
    _check_rope_theta(config)
    if text.loop_enabled or getattr(text, "loop_v2_enabled", False):
        raise ValueError("Specialized decode does not support repeated layers")
    # Direct model construction and nested models can have a different prefix
    # or a resolved online override on a pre-quantized checkpoint.
    if config.quant_config is not None:
        from vllm.model_executor.layers.quantization.online.base import (
            OnlineQuantizationConfig,
        )

        quant = config.quant_config
        if isinstance(quant, OnlineQuantizationConfig):
            _check_projections(quant, model_prefix, text.num_hidden_layers)
        elif quant.online_quantization_config is not None:
            online = copy(quant.online_quantization_config)
            online.packed_modules_mapping = quant.packed_modules_mapping
            _check_projections(online, model_prefix, text.num_hidden_layers)
    parallel = config.parallel_config
    if (
        parallel.tensor_parallel_size not in (4, 8)
        or parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.enable_expert_parallel
        or parallel.use_ubatching
    ):
        raise ValueError("Ultra decode requires plain TP4 or TP8")
    if config.compilation_config.mode not in (
        CompilationMode.NONE,
        CompilationMode.VLLM_COMPILE,
    ):
        raise ValueError(
            "Ultra decode supports compilation mode 0 or 3 for the stock fallback"
        )
    if (
        config.model_config.dtype != torch.bfloat16
        or config.cache_config.cache_dtype
        not in (
            "auto",
            "bfloat16",
            *FP8_KV_DTYPES,
        )
    ):
        raise ValueError(
            "Ultra decode requires BF16 projections and BF16 or per-tensor E4M3 KV"
        )
    if config.lora_config is not None or config.model_config.enable_sleep_mode:
        raise ValueError("Ultra decode requires fixed, resident weights without LoRA")
    if not current_platform.is_cuda() or not (
        current_platform.is_device_capability(100)
        or current_platform.is_device_capability(103)
    ):
        raise ValueError("Ultra decode requires SM100 or SM103 with NVLink multicast")
