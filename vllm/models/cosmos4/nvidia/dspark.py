# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Seven-proposal DSpark RC1 graph with fused input and output convolutions."""

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    expose_input_quant_key,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

logger = init_logger(__name__)


@torch.library.custom_op(
    "vllm::cosmos4_draft_prepare", mutates_args=(), device_types="cuda"
)
def prepare(
    x: torch.Tensor, w: torch.Tensor, base: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.shape[1:] != (4096,) or w.shape != (1024, 4096) or base.shape != (2, 2, 4096):
        raise ValueError("Unexpected RC1 input convolution dimensions")
    if not len(x):
        return _allocate(x, w, base)
    if len(x) != 7:
        # vLLM compiles one graph over all request counts. Keep this
        # dispatch inside the op so it creates no symbolic shape guard.
        delta = torch.nn.functional.linear(x, w).view(len(x), 2, 2, 256)
        y = torch.ops.vllm.dflash2_grouped_conv(x, delta[:, 0], base[0], 7, 16)
        q, sf = mxfp8_e4m3_quantize(y, is_sf_swizzled_layout=True)
        return q, sf, delta[:, 1].contiguous()
    q, sf, d = _allocate(x, w, base)
    torch.ops._C.cosmos4_draft_prepare(x, w, base, q, sf, d)
    return q, sf, d


@prepare.register_fake
def _allocate(
    x: torch.Tensor, w: torch.Tensor, base: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = x.shape[0]
    q = x.new_empty(x.shape, dtype=torch.float8_e4m3fn)
    sf = x.new_empty((((n + 127) // 128) * 16384,), dtype=torch.uint8)
    return q, sf, x.new_empty((n, 2, 256))


@torch.library.custom_op(
    "vllm::cosmos4_draft_finish", mutates_args=(), device_types="cuda"
)
def finish(
    x: torch.Tensor,
    d: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    attention: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        x.shape != (len(x), 4096)
        or d.shape != (len(x), 2, 256)
        or base.shape != (2, 4096)
        or residual.shape != x.shape
        or gamma.shape != (4096,)
        or (attention is not None and attention.shape != x.shape)
    ):
        raise ValueError("Unexpected RC1 output convolution dimensions")
    y, r = torch.empty_like(x), torch.empty_like(x)
    if len(x):
        torch.ops._C.cosmos4_draft_finish(
            x, d, base, residual, gamma, eps, attention, y, r
        )
    return y, r


@finish.register_fake
def _finish_fake(
    x: torch.Tensor,
    d: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    attention: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(x)


def _projection_kernel(conv: Any, linear: Any) -> Any:
    """RC1 and vLLM both supply parts of the input layout."""
    base, weight = conv.base_kernel, conv.kernel_projection.weight
    kernel = linear.quant_method.kernel
    if (
        (conv.block_size, conv.taps, conv.group_size) != (7, 2, 16)
        or base.shape != (2, 2, 4096)
        or weight.shape != (1024, 4096)
        or any(
            t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (base, weight)
        )
        or not isinstance(
            kernel,
            (FlashInferCutedslMxfp8LinearKernel, FlashInferCutlassMxfp8LinearKernel),
        )
        or kernel.input_quant_key() != kMxfp8Dynamic
        or getattr(linear, "requires_unquantized_input", False)
    ):
        return None
    return kernel


def initialize(model: Any) -> bool:
    """Check all twelve projections before opting into the fused forward."""
    if len(model.layers) != 6:
        return False
    if not all(
        hasattr(torch.ops._C, name)
        for name in ("cosmos4_draft_prepare", "cosmos4_draft_finish")
    ):
        logger.warning_once(
            "Draft CUDA ops unavailable. Using the native DSpec forward."
        )
        return False
    projections = []
    try:
        for layer in model.layers:
            for conv, linear in (
                (layer.attention_conv, layer.self_attn.qkv_proj),
                (layer.mlp_conv, layer.mlp.gate_up_proj),
            ):
                kernel = _projection_kernel(conv, linear)
                if kernel is None:
                    logger.warning_once(
                        "Unsupported RC1 projection. Using DSpec forward."
                    )
                    return False
                projections.append((conv, linear, kernel))
    except AttributeError as exc:
        logger.warning_once(
            "Unsupported RC1 projection API (%s). Using DSpec forward.",
            exc,
        )
        return False
    for conv, linear, kernel in projections:
        expose_input_quant_key(linear, kernel)
        conv.quant_key = get_input_quant_key(linear)
    logger.info_once("Using fused seven-proposal MXFP8 DSpec convolutions")
    return True


def _input(x: torch.Tensor, conv: Any) -> tuple[QuantizedActivation, torch.Tensor]:
    q, sf, delta = prepare(x, conv.kernel_projection.weight, conv.base_kernel)
    return QuantizedActivation(
        data=q,
        scale=sf,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=conv.quant_key,
    ), delta


def _output(
    x: torch.Tensor,
    delta: torch.Tensor,
    conv: Any,
    residual: torch.Tensor,
    norm: Any,
    attention: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return finish(
        x,
        delta,
        conv.base_kernel[1],
        residual,
        norm.weight,
        norm.variance_epsilon,
        attention,
    )


def forward(
    model: Any,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    input_embeds: torch.Tensor | None = None,
) -> torch.Tensor:
    """Move each norm to its producer. Keep RC1's attention, MLP and collectives."""
    residual = (
        model.embed_input_ids(input_ids) if input_embeds is None else input_embeds
    )
    x = model.layers[0].input_layernorm(residual)
    for i, layer in enumerate(model.layers):
        packed, delta = _input(x, layer.attention_conv)
        x = layer.self_attn(positions=positions, hidden_states=packed)
        x, attention = _output(
            x, delta, layer.attention_conv, residual, layer.post_attention_layernorm
        )
        packed, delta = _input(x, layer.mlp_conv)
        x = layer.mlp(packed)
        norm = (
            model.layers[i + 1].input_layernorm
            if i + 1 < len(model.layers)
            else model.norm
        )
        x, residual = _output(x, delta, layer.mlp_conv, residual, norm, attention)
    return x
