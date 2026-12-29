# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cosmos4 and vLLM bindings for the four-kernel Ultra decode path."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models.cosmos4 import Cosmos4MoE
from vllm.models.cosmos4.nvidia.specialized_decode.config import BF16_PROJECTIONS
from vllm.models.cosmos4.nvidia.specialized_decode.shapes import (
    DecodeContext,
    DecodePlan,
    plan_decode,
)
from vllm.models.cosmos4.nvidia.specialized_decode.weights import (
    AttentionWeights,
    LayerWeights,
    front_weights,
)

if TYPE_CHECKING:
    from vllm.model_executor.models.cosmos4 import Cosmos4DecoderLayer, Cosmos4TextModel
    from vllm.models.cosmos4.nvidia.specialized_decode.runtime import Pipeline


def _weight(module: torch.nn.Module) -> torch.Tensor:
    # vLLM installs the parameters on its linear layers at runtime.
    weight = module.weight
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        raise ValueError(
            f"Expected a contiguous BF16 weight on {type(module).__name__}"
        )
    return weight


def verify_quant_methods(layers: list[Cosmos4DecoderLayer]) -> None:
    """Reject unsupported weight formats before the checkpoint is loaded.

    The constructed layers hold the resolved quant methods, whether they come
    from the checkpoint, online quantization or both. ``layer_weights`` checks
    the final packed layouts after loading.
    """
    from vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe import (
        TrtLlmFp8ExpertsMonolithic,
    )

    # Layer zero uses the normal decoder.
    for index, layer in enumerate(layers, start=1):
        for name in BF16_PROJECTIONS:
            method = layer.get_submodule(name).quant_method
            if not isinstance(method, UnquantizedLinearMethod):
                raise ValueError(
                    "cosmos4_specialized_decode requires BF16 target projections, "
                    f"but layer {index} {name} uses {type(method).__name__}. "
                    "Use a checkpoint with BF16 projections or set "
                    '"cosmos4_specialized_decode":false in --additional-config.'
                )
        method = layer.get_submodule("mlp.experts.routed_experts").quant_method
        experts_cls = getattr(method, "experts_cls", None)
        # Checkpoint FP8 can refine its block shape to fit the TP shard.
        block_shape = getattr(
            method, "moe_block_shape", getattr(method, "weight_block_size", None)
        )
        if (
            experts_cls is None
            or not issubclass(experts_cls, TrtLlmFp8ExpertsMonolithic)
            or block_shape != [128, 128]
        ):
            raise ValueError(
                "cosmos4_specialized_decode requires 128x128 block FP8 experts on "
                f"the FlashInfer TRTLLM backend, but layer {index} uses "
                f"{type(method).__name__} with "
                f"{experts_cls.__name__ if experts_cls else 'no FP8 kernel'} and "
                f"block shape {block_shape}. For a BF16 checkpoint use "
                "--quantization online --quantization-config "
                '\'{"moe":"fp8_per_block"}\' --moe-backend flashinfer_trtllm, or set '
                '"cosmos4_specialized_decode":false in --additional-config.'
            )


def layer_weights(layer: Cosmos4DecoderLayer, rank: int, tp: int) -> LayerWeights:
    from vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe import (
        TrtLlmFp8ExpertsMonolithic,
    )

    attn, moe = layer.self_attn, layer.mlp
    if (
        not isinstance(moe, Cosmos4MoE)
        or moe.shared_expert is None
        or attn.sinks is None
    ):
        raise ValueError(
            "Expected an Ultra MoE layer with a shared expert and attention sinks"
        )
    routed = getattr(moe.experts, "routed_experts", None)
    if routed is None:
        raise ValueError("Expected vLLM routed experts")
    backend = getattr(
        getattr(routed.quant_method, "moe_kernel", None), "fused_experts", None
    )

    if not isinstance(
        backend, TrtLlmFp8ExpertsMonolithic
    ) or backend.quant_config.block_shape != [128, 128]:
        raise ValueError("Select the FlashInfer TRTLLM block FP8 MoE backend")
    quant = backend.quant_config
    s1, s2 = quant.w1_scale, quant.w2_scale
    if (
        s1 is None
        or s2 is None
        or s1.dtype != torch.float32
        or s2.dtype != torch.float32
    ):
        raise ValueError("Expert scales must be float32")
    weights = routed.w13_weight, routed.w2_weight, s1, s2
    if any(w.dtype != torch.float8_e4m3fn for w in weights[:2]):
        raise ValueError("Ultra decode requires E4M3 BlockMajorK expert weights")
    # Online FP8 pads each rank's 192-channel shard to two K128 blocks at TP8.
    shared, latent, query = 1536 // tp, 2048 // tp, 8192 // tp
    blocks = (shared + 127) // 128
    shapes = [
        (512, 16, 256 * blocks, 128),
        (512, blocks, 2048, 128),
        (512, 2 * blocks, 16),
        (512, 16, blocks),
    ]
    for t, shape in zip(weights, shapes, strict=True):
        if t.shape != shape or not t.is_contiguous():
            raise ValueError(
                f"Unexpected packed expert layout {t.shape}, expected {shape}"
            )
    qkv, out = _weight(attn.qkv_proj), _weight(attn.o_proj)
    if (
        qkv.shape != (query + 256, 4096)
        or out.shape != (4096, query)
        or attn.sinks.numel() != query // 128
    ):
        raise ValueError(
            f"Ultra TP{tp} needs {64 // tp} local query heads and one KV head"
        )
    # vLLM installs these host floats dynamically when it binds the KV scales.
    qkv_scales = cast(
        "tuple[float, float, float]",
        (attn.attn._q_scale_float, attn.attn._k_scale_float, attn.attn._v_scale_float),
    )
    attention = AttentionWeights(
        qkv,
        _weight(layer.input_layernorm),
        _weight(attn.q_norm),
        _weight(attn.k_norm),
        attn.sinks,
        attn.use_rope,
        attn.mrope_section,
        qkv_scales,
    )
    # The shared MLP stores [gate, up]. Schedule up first for the SiLU consumer.
    gate, up = _weight(moe.shared_expert.gate_up_proj).chunk(2)
    fw = front_weights(
        _weight(moe.router), _weight(moe.latent_down_proj), up, gate, rank, tp
    )
    front = out, fw, _weight(layer.post_attention_layernorm), moe.router.expert_bias
    lu = _weight(moe.latent_up_proj).chunk(tp, dim=1)[rank].contiguous()
    down = _weight(moe.shared_expert.down_proj)
    if (
        fw.shape != (512 + latent + 2 * shared, 4096)
        or lu.shape != (4096, latent)
        or down.shape != (4096, shared)
    ):
        raise ValueError("Unexpected Ultra latent or shared expert shape")
    return LayerWeights(attention, front, weights, _weight(moe.latent_norm), lu, down)


class SpecializedDecode:
    """Make one decision for the entire forward before writing any layer's KV."""

    def __init__(self, model: Cosmos4TextModel) -> None:
        self.model = model
        # Cosmos4TextModel constructs its ModuleList entirely from decoder layers.
        self.layers = cast("list[Cosmos4DecoderLayer]", list(model.layers)[1:])
        verify_quant_methods(self.layers)
        self.names = tuple(layer.self_attn.attn.layer_name for layer in self.layers)
        self.pipeline: Pipeline | None = None

    def plan(
        self, positions: torch.Tensor, intermediate_tensors: object | None
    ) -> DecodePlan | None:
        from vllm.forward_context import (
            in_piecewise_cudagraph,
            is_forward_context_available,
        )
        from vllm.model_executor.layers.attention.attention import get_attention_context

        # A piecewise capture can use one dummy token per request even when
        # the graph will replay a prefill. Capture every stock segment here.
        if (
            intermediate_tensors is not None
            or not self.names
            or not is_forward_context_available()
            or in_piecewise_cudagraph()
        ):
            return None
        return plan_decode(
            positions,
            (
                DecodeContext.from_attention(*get_attention_context(name))
                for name in self.names
            ),
        )

    def bind_weights(self) -> Pipeline:
        from vllm.distributed import get_tp_group
        from vllm.models.cosmos4.nvidia.specialized_decode.runtime import Pipeline
        from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used
        from vllm.v1.attention.backends.flashinfer import FlashInferBackend

        group = get_tp_group()
        rank = group.rank_in_group
        failure = None
        weights: list[LayerWeights] = []
        try:
            if not is_deep_gemm_e8m0_used():
                raise ValueError("Ultra decode requires UE8M0 expert input scales")
            if group.world_size not in (4, 8) or self.model.loop_enabled:
                raise ValueError(
                    "Ultra decode requires plain TP4 or TP8 without looping"
                )
            if any(
                not issubclass(
                    layer.self_attn.attn.get_attn_backend(), FlashInferBackend
                )
                for layer in self.layers
            ):
                raise ValueError(
                    "Ultra decode requires the FLASHINFER attention backend"
                )
            weights = [
                layer_weights(layer, rank, group.world_size) for layer in self.layers
            ]
        except (ValueError, AttributeError, RuntimeError) as exc:
            failure = exc
        # A local layout error must stop peers before their first multicast rendezvous.
        ready = torch.tensor([failure is None], device="cuda", dtype=torch.int32)
        torch.distributed.all_reduce(
            ready, op=torch.distributed.ReduceOp.MIN, group=group.device_group
        )
        if failure is not None:
            raise failure
        if not ready.item():
            raise RuntimeError("Ultra weight binding failed on another TP rank")
        return Pipeline(weights, group.device_group, rank)

    def run(
        self,
        step: DecodePlan,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        aux_layers: tuple[int, ...] = (),
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        shape, inputs = step
        if self.pipeline is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up Ultra decode before CUDA graph capture")
            self.pipeline = self.bind_weights()
        self.pipeline.prepare(shape)
        if inputs_embeds is None:
            assert input_ids is not None
            embeddings = self.model.embed_tokens(input_ids)
        else:
            embeddings = inputs_embeds
        dense = self.model.layers[0](embeddings, inputs[0].positions)
        output = self.model.norm(self.pipeline(dense, shape, inputs))
        if not aux_layers:
            return output
        # Layer 0 is dense. Each subsequent K4 owns its residual until the next replay.
        aux = [embeddings] if 0 in aux_layers else []
        if 1 in aux_layers:
            aux.append(dense)
        aux.extend(
            self.pipeline.layer_output(shape, i - 2) for i in aux_layers if i >= 2
        )
        return output, aux
