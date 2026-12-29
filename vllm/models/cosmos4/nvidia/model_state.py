# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Allocate Ultra's persistent decode buffers before profiling KV capacity."""

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.config.compilation import (
    CUDAGraphMode,
    decode_cudagraph_capture_max_tokens,
    decode_cudagraph_capture_shapes,
)
from vllm.logger import init_logger
from vllm.model_executor.models.cosmos4 import Cosmos4ForCausalLM
from vllm.models.cosmos4.nvidia.specialized_decode.shapes import PACKED_SHAPES, SHAPES
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

logger = init_logger(__name__)


def capture_shapes(config: VllmConfig) -> list[tuple[int, int]]:
    """Use the same physical request or token grid as ModelCudaGraphManager."""
    compilation = config.compilation_config
    mode = compilation.cudagraph_mode
    if (
        mode is None
        or not mode.separate_routine()
        or mode.decode_mode() != CUDAGraphMode.FULL
    ):
        return []
    width = config.uniform_decode_query_len
    spec = config.speculative_config
    if spec is not None and spec.enable_adaptive_verification:
        if width > 9:
            return []
        return [
            PACKED_SHAPES[rows]
            for rows in config.get_varlen_decode_cudagraph_token_sizes(width)
            if rows in PACKED_SHAPES
            and min(rows, config.scheduler_config.max_num_seqs) <= 8
        ]
    shapes = decode_cudagraph_capture_shapes(
        compilation.decode_cudagraph_capture_request_sizes or (),
        config.get_decode_cudagraph_query_lens(width),
        decode_cudagraph_capture_max_tokens(compilation),
    )
    return [shape for shape in shapes if shape in SHAPES]


class Cosmos4ModelState(DefaultModelState):
    """The target and draft are loaded and the auxiliary layer IDs are final."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        target = getattr(model, "language_model", model)
        if (
            not isinstance(target, Cosmos4ForCausalLM)
            or target.specialized_decode is None
        ):
            raise ValueError("Missing specialized Cosmos4 target")
        decode = target.specialized_decode
        decode.pipeline = decode.bind_weights()
        # The runner's dry forward before each capture compiles K1 against
        # the actual KV extent, position strides and metadata for that graph.
        shapes = capture_shapes(vllm_config)
        for shape in shapes:
            decode.pipeline.prepare(shape)
        logger.info_once(
            "Cosmos4 specialized decode enabled on TP%d with warmup shapes %s",
            vllm_config.parallel_config.tensor_parallel_size,
            tuple(shapes),
        )
