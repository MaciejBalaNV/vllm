# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Trellis sampling of a DSpark draft block.

Restricted to each position's K largest base logits, a draft block is a path
through a trellis of N positions by K candidates: a first-order chain in which
a position's distribution depends only on the token drawn before it. The rows
of every position are therefore built for all K candidate predecessors at once,
and each predecessor draws its successor with the position's Gumbel noise. The
noise is shared by a position's predecessors, which is exact because the walk
uses only one of them. The block is then read off by following the drawn
successors from the anchor.

The result is an exact sample of the candidate-restricted chain. It takes one
sampling launch over N * K * K logits and N index lookups, where the sequential
chain takes a full-vocabulary sampling pass per position.

Draft shaping: each row is truncated to the request's top-k and top-p before it
is drawn, as the target distribution it is verified against is. The cached row
is the truncated one, so verification stays lossless.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed


def shape_draft_logits(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
) -> torch.Tensor:
    """Mask `logits` outside top-k, then outside the top-p nucleus.

    Follows `apply_top_k_top_p_pytorch` on `logits / temperature`, but returns
    the pre-temperature logits that the draft logits cache stores.

    Args:
        logits: `[rows, K]` pre-temperature draft logits.
        temperature: `[rows]` sampling temperature; 0 (greedy) masks as 1.
        top_k: `[rows]` number of logits kept; values above K keep all.
        top_p: `[rows]` probability mass of the nucleus; 1 keeps all.

    """
    temperature = torch.where(temperature > 0, temperature, 1.0).unsqueeze(1)
    ordered, order = (logits.float() / temperature).sort(dim=-1)
    num_kept = top_k.clamp(max=logits.shape[-1]).long().unsqueeze(1)
    outside = ordered < ordered.gather(1, logits.shape[-1] - num_kept)
    mass = ordered.masked_fill(outside, float("-inf")).softmax(dim=-1).cumsum(dim=-1)
    below_nucleus = mass <= 1 - top_p.unsqueeze(1)
    below_nucleus[:, -1] = False
    outside = torch.zeros_like(outside).scatter_(1, order, outside | below_nucleus)
    return logits.masked_fill(outside, float("-inf"))


@triton.jit
def _draw_kernel(
    drawn_ptr,
    # [num_rows, K, K] each position's logits for each candidate predecessor
    logits_ptr,
    # [num_rows, K]
    candidates_ptr,
    idx_mapping_ptr,
    seeds_ptr,
    pos_ptr,
    temp_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    PADDED_K: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """The candidate each predecessor of one position draws."""
    row = tl.program_id(0).to(tl.int64)
    prev = tl.program_id(1)
    req_state_idx = tl.load(idx_mapping_ptr + row).to(tl.int64)
    is_valid_req = req_state_idx >= 0
    temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0)
    seed = tl.load(seeds_ptr + req_state_idx, mask=is_valid_req, other=0)
    candidate = tl.arange(0, PADDED_K)
    mask = candidate < K
    logits = tl.load(
        logits_ptr + (row * K + prev) * K + candidate, mask=mask, other=float("-inf")
    ).to(tl.float32)
    # Keyed by token id, position and step, as gumbel_sample keys a draft.
    _, idx = gumbel_noised_argmax(
        logits,
        tl.load(candidates_ptr + row * K + candidate, mask=mask, other=0).to(tl.int32),
        mask,
        spec_step_seed(seed, row % N),
        tl.load(pos_ptr + row),
        temp.to(tl.float32),
        IS_DRAFTING=True,
        USE_FP64=USE_FP64,
    )
    tl.store(drawn_ptr + row * K + prev, idx)


@triton.jit
def _clear_cache_kernel(
    # [max_num_reqs, N, vocab_size]
    cache_ptr,
    cache_stride_0,
    cache_stride_1,
    idx_mapping_ptr,
    vocab_size,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    req_state_idx = tl.load(idx_mapping_ptr + row).to(tl.int64)
    tl.store(
        cache_ptr + req_state_idx * cache_stride_0 + (row % N) * cache_stride_1 + block,
        tl.full((BLOCK_SIZE,), float("-inf"), dtype=tl.float32),
        mask=(block < vocab_size) & (req_state_idx >= 0),
    )


@triton.jit
def _write_cache_kernel(
    cache_ptr,
    cache_stride_0,
    cache_stride_1,
    # [num_rows, K] the row each token was drawn from
    logits_ptr,
    candidates_ptr,
    idx_mapping_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    PADDED_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    candidate = tl.arange(0, PADDED_K)
    mask = candidate < K
    req_state_idx = tl.load(idx_mapping_ptr + row).to(tl.int64)
    tl.store(
        cache_ptr
        + req_state_idx * cache_stride_0
        + (row % N) * cache_stride_1
        + tl.load(candidates_ptr + row * K + candidate, mask=mask, other=0),
        tl.load(logits_ptr + row * K + candidate, mask=mask),
        mask=mask & (req_state_idx >= 0),
    )


def trellis_sample(
    logits: torch.Tensor,
    candidates: torch.Tensor,
    idx_mapping: torch.Tensor,
    sample_pos: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    logits_cache: torch.Tensor | None,
    use_fp64: bool = False,
) -> torch.Tensor:
    """Draw every request's block and cache the rows its tokens were drawn from.

    Args:
        logits: `[num_reqs, N, K, K]` pre-temperature logits of each position's
            K candidates, for each of its K predecessors: the candidates of the
            position before it, in their order. Position 0 has one predecessor,
            the anchor, and reads row 0.
        candidates: `[num_reqs, N, K]` token ids of each position's candidates.
        idx_mapping: `[num_reqs, N]` request state index; -1 skips a row.
        sample_pos: `[num_reqs, N]` sequence position of each drafted token.
        temperature: `[max_num_reqs]`.
        seeds: `[max_num_reqs]`.
        top_k: `[max_num_reqs]`.
        top_p: `[max_num_reqs]`.
        logits_cache: `[max_num_reqs, N, vocab_size]` replicated draft logits
            cache, or None for a greedy draft.
        use_fp64: Draw with fp64 Gumbel noise, as `gumbel_sample` does.

    Returns:
        `[num_reqs, N]` drafted token ids.

    """
    num_reqs, N, K, _ = logits.shape
    num_rows = num_reqs * N
    candidates = candidates.contiguous()
    idx_mapping = idx_mapping.contiguous().view(num_rows)
    PADDED_K = triton.next_power_of_2(K)
    if logits_cache is None:
        drawn = logits.argmax(dim=-1)
    else:
        req_state_idx = idx_mapping.clamp(min=0).long().repeat_interleave(K)
        # Draws and the cache agree bitwise only on values the cache can hold.
        logits = shape_draft_logits(
            logits.to(logits_cache.dtype).view(num_rows * K, K),
            temperature[req_state_idx],
            top_k[req_state_idx],
            top_p[req_state_idx],
        )
        drawn = candidates.new_empty(num_rows, K)
        _draw_kernel[(num_rows, K)](
            drawn,
            logits,
            candidates,
            idx_mapping,
            seeds,
            # A draw is keyed by the position before the sampled token.
            (sample_pos - 1).contiguous(),
            temperature,
            N=N,
            K=K,
            PADDED_K=PADDED_K,
            USE_FP64=use_fp64,
        )

    drawn = drawn.view(num_reqs, N, K)
    step = drawn[:, 0, 0]
    path = [torch.zeros_like(step), step]
    for i in range(1, N):
        step = drawn[:, i].gather(1, step.unsqueeze(1)).squeeze(1)
        path.append(step)
    # [num_reqs, N + 1] the anchor's row, then each position's drawn candidate.
    path = torch.stack(path, dim=1)
    tokens = candidates.gather(2, path[:, 1:].unsqueeze(-1)).squeeze(-1)
    if logits_cache is None:
        return tokens
    sampled_from = logits.view(num_reqs, N, K, K).gather(
        2, path[:, :-1, None, None].expand(-1, -1, 1, K)
    )

    vocab_size = logits_cache.shape[-1]
    BLOCK_SIZE = 4096
    _clear_cache_kernel[(num_rows, triton.cdiv(vocab_size, BLOCK_SIZE))](
        logits_cache,
        logits_cache.stride(0),
        logits_cache.stride(1),
        idx_mapping,
        vocab_size,
        N=N,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    _write_cache_kernel[(num_rows,)](
        logits_cache,
        logits_cache.stride(0),
        logits_cache.stride(1),
        sampled_from.contiguous(),
        candidates,
        idx_mapping,
        N=N,
        K=K,
        PADDED_K=PADDED_K,
    )
    return tokens
