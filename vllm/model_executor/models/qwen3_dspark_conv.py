# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpec drafter with DFlash2 convolutions and DSpark prediction heads."""

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import StackedColumnParallelLinear
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer
from vllm.model_executor.models.qwen3_dspark import (
    Qwen3DSparkForCausalLM,
    Qwen3DSparkModel,
)
from vllm.model_executor.models.utils import get_draft_quant_config
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dspark.conv_config import DSparkConvSpeculatorConfig

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )


class MarkovHiddenMLP(nn.Module):
    """Residual added to the previous token's embedding for the Markov bias."""

    def __init__(self, hidden_size: int, rank: int, width: int) -> None:
        super().__init__()
        self.state: nn.Linear = nn.Linear(hidden_size, width, bias=False)
        self.token: nn.Linear = nn.Linear(rank, width, bias=False)
        self.out: nn.Linear = nn.Linear(width, rank, bias=False)

    def forward(self, hidden: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:
        return self.out(F.silu(self.state(hidden) + self.token(embed)))


def _projection_quant_config() -> "OnlineQuantizationConfig":
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    # These are the fused runtime names. Context K/V goes through the
    # quantized QKV modules rather than indexing their packed weights.
    return OnlineQuantizationConfig(
        QuantizationConfigArgs(
            targets={
                "*.self_attn.qkv_proj": "mxfp8",
                "*.mlp.gate_up_proj": "mxfp8",
            }
        )
    )


class Qwen3DSparkConvModel(Qwen3DSparkModel):
    decoder_layer_cls: type[DFlash2Qwen3DecoderLayer] = DFlash2Qwen3DecoderLayer
    fused_drafter: bool = False

    @staticmethod
    def _draft_quant_config(vllm_config: VllmConfig) -> QuantizationConfig | None:
        options = vllm_config.additional_config
        if (
            not isinstance(options, dict)
            or options.get("cosmos4_draft_mxfp8") is not True
        ):
            return get_draft_quant_config(vllm_config)

        spec = vllm_config.speculative_config
        assert spec is not None
        draft = spec.draft_model_config.hf_config
        if (
            spec.method != "dspark"
            or spec.target_model_config is None
            or spec.target_model_config.hf_text_config.model_type != "cosmos4_text"
            or not current_platform.is_cuda()
            or not current_platform.is_device_capability_family(100)
            or vllm_config.model_config.dtype != torch.bfloat16
            or draft.hidden_size != 4096
            or draft.num_hidden_layers != 6
        ):
            raise ValueError(
                "cosmos4_draft_mxfp8 requires an Ultra BF16 RC1 draft on SM100/103"
            )
        return _projection_quant_config()

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        # DFlash2 includes a bonus query. With anchor sampling DSpark predicts
        # from the anchor itself, so the next request begins one row earlier.
        block_size = vllm_config.num_lookahead_tokens
        for layer in self.layers:
            assert isinstance(layer, DFlash2Qwen3DecoderLayer)
            layer.attention_conv.block_size = block_size
            layer.mlp_conv.block_size = block_size

        options = vllm_config.additional_config
        self._request_fusion = (
            isinstance(options, dict)
            and options.get("cosmos4_fused_drafter") is True
            and options.get("cosmos4_draft_mxfp8") is True
            and block_size == 7
            and getattr(self.config, "sample_from_anchor", True)
            and self.config.dflash_config.get("target_layer_ids") == [1, 24, 46, 68, 91]
        )

        width = self.config.dflash_config.get("markov_hidden_mlp")
        self.markov_hidden_mlp: MarkovHiddenMLP | None = None
        if width:
            self.markov_hidden_mlp = MarkovHiddenMLP(
                self.config.hidden_size, self.config.markov_rank, width
            )

    def process_weights_after_loading(self) -> None:
        # The effective MXFP8 activation layout is known only after packing.
        if self._request_fusion:
            from vllm.models.cosmos4.nvidia import dspark

            self.fused_drafter = dspark.initialize(self)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.fused_drafter:
            from vllm.models.cosmos4.nvidia import dspark

            return dspark.forward(self, input_ids, positions, input_embeds)
        return super().forward(input_ids, positions, input_embeds)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Online MXFP8 registers derived weight_scale parameters as soon
        # as the last source shard arrives. Only the original BF16 weight
        # is required from the export, including on a later reload.
        required = set(dict(self.named_parameters()))
        if self.quant_config is not None:
            from vllm.model_executor.layers.quantization.online.mxfp8 import (
                Mxfp8OnlineLinearMethod,
            )

            for name, module in self.named_modules():
                if isinstance(
                    getattr(module, "quant_method", None), Mxfp8OnlineLinearMethod
                ):
                    required.discard(f"{name}.weight_scale")
        loaded = super().load_weights(weights)
        # DSpark shares the target embedding and uses its mask token row.
        # Its outer loader discards the parameter names, so check the
        # export here while the per-shard records are still available.
        missing = required - loaded
        missing -= {"embed_tokens.weight", "mask_embedding"}
        for name, module in self.named_modules():
            if isinstance(module, StackedColumnParallelLinear):
                missing.update(f"{name}.{part}" for part in module.pop_missing_shards())
        if missing:
            raise ValueError(f"Missing DSpec weights: {sorted(missing)}")
        return loaded


class Qwen3DSparkConvForCausalLM(Qwen3DSparkForCausalLM):
    speculator_config_class: type[DSparkConvSpeculatorConfig] = (
        DSparkConvSpeculatorConfig
    )
    model_cls: type[Qwen3DSparkConvModel] = Qwen3DSparkConvModel
