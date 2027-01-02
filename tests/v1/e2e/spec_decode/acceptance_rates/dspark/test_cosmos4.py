# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Serve Cosmos4 with a bundled DSpec draft and a known target distribution."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tests.conftest import VllmRunner
from tests.models.cosmos4_utils import write_dspec_configs, write_dspec_weights
from tests.v1.e2e.spec_decode.utils import get_spec_decode_metric_value
from vllm import SamplingParams
from vllm.config import CompilationConfig


def _write_target(target: Path) -> None:
    # Identity residual blocks preserve the sign of each input. A negative
    # input predicts 31, a positive one predicts 17. Mask rows are positive,
    # so the mixed batch exercises rejection as well as acceptance.
    embeddings = torch.ones(256, 128, dtype=torch.bfloat16)
    embeddings[[7, 31]] = -1
    head = torch.zeros_like(embeddings)
    head[17], head[31] = 1, -1
    weights = {
        "model.embed_tokens.weight": embeddings,
        "lm_head.weight": head,
        "model.norm.weight": embeddings.new_ones(128),
    }
    for i in range(2):
        prefix = f"model.layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            weights[prefix + name + ".weight"] = embeddings.new_ones(128)
        for name in ("q_norm", "k_norm"):
            weights[prefix + f"self_attn.{name}.weight"] = embeddings.new_ones(64)
        for name, rows in (("q", 128), ("k", 64), ("v", 64), ("o", 128)):
            weights[prefix + f"self_attn.{name}_proj.weight"] = embeddings.new_zeros(
                rows, 128
            )
        weights[prefix + "mlp.gate_up_proj.weight"] = embeddings.new_zeros(512, 128)
        weights[prefix + "mlp.down_proj.weight"] = embeddings.new_zeros(128, 256)
    save_file(weights, target / "model.safetensors", metadata={"format": "pt"})


def _generate(
    path: Path,
    vllm_runner: type[VllmRunner],
    *,
    sampled: bool,
    adaptive: bool,
    draft_topk: int | None,
    draft_scale: float = 1.0,
    **sampling: float,
) -> tuple[list[list[int]], float, float]:
    """Both requests' tokens, then the numbers of drafted and accepted tokens.

    `draft_scale` scales the draft's logits: a small one flattens its
    distribution and keeps its order.
    """
    target, draft = write_dspec_configs(path)
    _write_target(target)
    weights = write_dspec_weights(draft)
    weights["norm.weight"] *= draft_scale
    save_file(weights, draft / "model.safetensors", metadata={"format": "pt"})
    draft.rename(target / "dspec")
    with vllm_runner(
        str(target),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        disable_log_stats=False,
        max_model_len=128,
        max_num_seqs=2,
        max_num_batched_tokens=256,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enforce_eager=not sampled,
        compilation_config=CompilationConfig(),
        speculative_config={
            "method": "dspec",
            "num_speculative_tokens": 8,
            "draft_sample_method": "probabilistic" if sampled else "greedy",
            "rejection_sample_method": "standard",
            "enable_adaptive_verification": adaptive,
            "dspark_draft_topk": draft_topk,
        },
    ) as runner:
        outputs = runner.llm.generate(
            [{"prompt_token_ids": [1, 3]}, {"prompt_token_ids": [1, 4, 7]}],
            SamplingParams(max_tokens=24, seed=13, detokenize=False, **sampling),
        )
        metrics = runner.llm.get_metrics()
    return (
        [list(output.outputs[0].token_ids) for output in outputs],
        get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_draft_tokens"),
        get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_accepted_tokens"),
    )


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("draft_topk", [None, 32], ids=["chain", "trellis"])
def test_cosmos4_dspec_generation(
    tmp_path: Path,
    vllm_runner: type[VllmRunner],
    adaptive: bool,
    draft_topk: int | None,
) -> None:
    tokens, drafted, accepted = _generate(
        tmp_path,
        vllm_runner,
        sampled=adaptive,
        adaptive=adaptive,
        draft_topk=draft_topk,
        temperature=1.0 if adaptive else 0.0,
    )
    assert tokens == [[17] * 24, [31] * 24]
    assert 0 < accepted <= drafted
    if not adaptive:
        assert accepted < drafted


@pytest.mark.parametrize(
    ("draft_topk", "shaped"), [(None, False), (32, True)], ids=["chain", "trellis"]
)
def test_cosmos4_dspec_draft_follows_request_top_k(
    tmp_path: Path,
    vllm_runner: type[VllmRunner],
    draft_topk: int | None,
    shaped: bool,
) -> None:
    """Cut to the request's top-k of 1, a sampled draft is the greedy draft.

    The flattened draft is close to uniform over the vocabulary, so without
    the cut the target rejects almost all of it. Only the trellis sampler
    cuts its draft.
    """
    (tmp_path / "greedy").mkdir()
    greedy = _generate(
        tmp_path / "greedy",
        vllm_runner,
        sampled=False,
        adaptive=False,
        draft_topk=draft_topk,
        draft_scale=2**-6,
        temperature=0.0,
    )
    (tmp_path / "sampled").mkdir()
    sampled = _generate(
        tmp_path / "sampled",
        vllm_runner,
        sampled=True,
        adaptive=False,
        draft_topk=draft_topk,
        draft_scale=2**-6,
        temperature=2.0,
        top_k=1,
    )
    assert sampled[0] == greedy[0] == [[17] * 24, [31] * 24]
    assert greedy[2] > 0
    assert (sampled[1:] == greedy[1:]) == shaped
