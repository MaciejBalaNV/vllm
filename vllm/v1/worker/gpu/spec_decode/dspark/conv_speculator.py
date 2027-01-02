# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpec sampling on the standard DSpark proposal and rejection paths."""

from typing import TYPE_CHECKING, ClassVar, cast

import torch

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.trellis import trellis_sample

if TYPE_CHECKING:
    from vllm.model_executor.models.qwen3_dspark_conv import Qwen3DSparkConvModel
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.sample.sampler import Sampler


class DSparkConvSpeculator(DSparkSpeculator):
    requires_tp_rank_sync: ClassVar[bool] = True

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        self.markov_skip_first_slot: bool = getattr(
            self.draft_model_config.hf_config, "markov_skip_first_slot", False
        )
        # Draft shaping truncates a draft with the request's own top-k and top-p.
        self.top_k = torch.full(
            (self.max_num_reqs,), self.vocab_size, dtype=torch.int32, device=device
        )
        self.top_p = torch.ones(self.max_num_reqs, dtype=torch.float32, device=device)

    def load_model(self, target_model: torch.nn.Module) -> None:
        super().load_model(target_model)
        if self._draft_topk is not None and (
            self.draft_watermarker is not None or self.use_acceptance_estimator
        ):
            raise ValueError(
                "DSpec trellis sampling (dspark_draft_topk) supports neither draft "
                "watermarking nor the online acceptance estimator."
            )

    def supports_batch_sharded_draft_logits(self) -> bool:
        # DSpec verifies against a full draft logits cache on every TP rank.
        return False

    def prepare_propose(
        self,
        input_batch: "InputBatch",
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        sampler: "Sampler",
    ) -> None:
        super().prepare_propose(input_batch, num_sampled, num_rejected, sampler)
        self.top_k.copy_(sampler.sampling_states.top_k.gpu)
        self.top_p.copy_(sampler.sampling_states.top_p.gpu)

    @property
    def _draft(self) -> "Qwen3DSparkConvModel":
        # This speculator is selected only by Qwen3DSparkConvForCausalLM.
        return cast("Qwen3DSparkConvModel", self.model.model)

    def _bias_embed(
        self, embed: torch.Tensor, draft_hidden: torch.Tensor
    ) -> torch.Tensor:
        """The predecessor embedding that the Markov bias is projected from."""
        # Only the bias sees the residual. The confidence head reads the
        # original predecessor embedding, including at the anchor.
        mlp = self._draft.markov_hidden_mlp
        return embed if mlp is None else embed + mlp(draft_hidden, embed)

    def _markov_bias(
        self, embed: torch.Tensor, draft_hidden: torch.Tensor, step: int
    ) -> torch.Tensor | None:
        if step == 0 and self.markov_skip_first_slot:
            return None
        return self.model.markov_bias(self._bias_embed(embed, draft_hidden))

    def _sample_sequential_topk(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        """Draw every block over its positions' top-k candidates."""
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        hidden = head_hidden[self.sample_indices[:num_sample]]
        confidence = self._sample_trellis(
            self.model.compute_draft_logits(hidden).view(num_reqs, n_spec, -1),
            hidden,
            self.input_buffers.input_ids[self._anchor_idx[:num_reqs]],
            self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec),
            self.sample_pos[:num_sample].view(num_reqs, n_spec),
            self.draft_tokens[:num_reqs],
        )
        if confidence is not None:
            self.draft_token_confidence_probs[:num_reqs] = confidence

    def _sample_trellis(
        self,
        base_logits: torch.Tensor,
        hidden: torch.Tensor,
        anchor: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
    ) -> torch.Tensor | None:
        """`_sample_markov_chain` over each position's top-k candidates.

        The Markov bias of every position is built for all of its candidate
        predecessors at once, so that `trellis_sample` can draw the block
        without a full-vocabulary pass per position.

        Returns:
            [num_reqs, num_speculative_steps] draft confidences, or None
            without a confidence head.

        """
        assert self._draft_topk is not None
        num_reqs, n_spec = out_tokens.shape
        K = self._draft_topk
        values, candidates = base_logits.topk(K, dim=-1)
        hidden_by_step = hidden.view(num_reqs, n_spec, -1)
        # [num_reqs, n_spec, K predecessors, K candidates]
        logits = values.float().unsqueeze(2).repeat(1, 1, K, 1)
        # A position's predecessors are the candidates of the position before
        # it. The first position has one, the anchor.
        logits[:, 1:] += self._candidate_bias(
            candidates[:, :-1], hidden_by_step[:, 1:], candidates[:, 1:]
        )
        if not self.markov_skip_first_slot:
            logits[:, :1] += self._candidate_bias(
                anchor.view(-1, 1, 1), hidden_by_step[:, :1], candidates[:, :1]
            )
        out_tokens[:] = trellis_sample(
            logits,
            candidates,
            idx_map,
            sample_pos,
            self.temperature,
            self.seeds,
            self.top_k,
            self.top_p,
            None if self.draft_logits is None else self.draft_logits.values,
            self.use_fp64_gumbel,
        )
        if not self.use_confidence_head:
            return None
        prev = torch.cat([anchor.unsqueeze(1), out_tokens[:, :-1]], dim=1)
        return self._confidence(hidden, self.model.markov_embed(prev), out_tokens.shape)

    def _candidate_bias(
        self, prev: torch.Tensor, hidden: torch.Tensor, candidates: torch.Tensor
    ) -> torch.Tensor:
        """Markov bias of each position's candidates after each predecessor.

        Args:
            prev: `[num_reqs, steps, P]` predecessor token ids.
            hidden: `[num_reqs, steps, hidden_size]` draft hidden states.
            candidates: `[num_reqs, steps, K]` candidate token ids.

        Returns:
            `[num_reqs, steps, P, K]` fp32 bias.

        """
        embed = self._bias_embed(self.model.markov_embed(prev), hidden.unsqueeze(2))
        weight = self._draft.markov_head.markov_w2.weight[candidates]
        bias = torch.matmul(embed, weight.transpose(-1, -2))
        return bias.float() * self.model.logits_processor.scale
