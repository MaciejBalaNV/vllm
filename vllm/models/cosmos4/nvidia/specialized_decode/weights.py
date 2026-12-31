# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight views shared by the graphs for every supported decode shape."""

from functools import cached_property
from typing import NamedTuple

import torch

from vllm.model_executor.models.cosmos4_rope import DEFAULT_MROPE_SECTION
from vllm.models.cosmos4.nvidia.specialized_decode.config import ROPE_THETA


class AttentionWeights:
    def __init__(
        self,
        qkv: torch.Tensor,
        gamma: torch.Tensor,
        qg: torch.Tensor,
        kg: torch.Tensor,
        sinks: torch.Tensor,
        sliding: bool,
        mrope_section: tuple[int, int, int] = DEFAULT_MROPE_SECTION,
        qkv_scales: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.qkv, self.gamma, self.qg, self.kg = qkv, gamma, qg, kg
        exponents = torch.arange(64, device=qkv.device, dtype=torch.float32) / 64.0
        self.freq = 1.0 / (ROPE_THETA**exponents)
        self.sinks = sinks.float().contiguous()
        self.sliding = sliding
        self.mrope_section = mrope_section
        # Runtime scalars let layers with different scales share one compiled K1.
        self.qkv_scales = qkv_scales

    @cached_property
    def folded_weight(self) -> torch.Tensor:
        """Share one BF16 copy across all multi-token graphs for this layer."""
        return (self.qkv.float() * self.gamma.float()).bfloat16()


def front_weights(
    router: torch.Tensor,
    latent: torch.Tensor,
    up: torch.Tensor,
    gate: torch.Tensor,
    rank: int,
    tp: int,
) -> torch.Tensor:
    """Pack the router, local latent rows and both shared projections."""
    local = latent.chunk(tp, dim=0)[rank]
    if tp == 8:
        # Each 128-row tile computes 64 complete SwiGLU pairs on adjacent lanes.
        return torch.cat((router, local, torch.stack((up, gate), dim=1).flatten(0, 1)))
    return torch.cat((router, local, up, gate))


class LayerWeights(NamedTuple):
    attention: AttentionWeights
    front: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    experts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    latent_norm: torch.Tensor
    latent_up: torch.Tensor
    shared_down: torch.Tensor
