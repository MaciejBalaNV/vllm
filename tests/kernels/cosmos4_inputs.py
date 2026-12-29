# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Analytically tractable Ultra BlockMajorK weights for Blackwell tests."""

import torch


def experts(tp: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The first latent input drives every gate and up row, with signed down rows."""
    live = 1536 // tp
    blocks = (live + 127) // 128
    # Row-constant matrices are invariant under the TRTLLM 16-row permutation.
    w1 = torch.zeros(512, 16, 2 * blocks * 128, 128, dtype=torch.uint8)
    w2 = torch.zeros(512, blocks, 2048, 128, dtype=torch.uint8)
    w1[:32, 0, :, 0] = 0x38  # E4M3 +1
    w2[:16] = 0x38
    w2[16:32] = 0xB8  # E4M3 -1
    if live % 128:
        w2[:32, -1, :, live % 128 :] = 0
    return (
        w1.view(torch.float8_e4m3fn),
        w2.view(torch.float8_e4m3fn),
        torch.ones(512, 2 * blocks, 16),
        torch.ones(512, 16, blocks),
    )
