# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.models.cosmos4_utils import write_dspec_configs
from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.dspark.trellis import trellis_sample
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)


@contextmanager
def _edit_config(checkpoint: Path) -> Iterator[dict[str, Any]]:
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    yield config
    path.write_text(json.dumps(config))


def _spec(
    target: Path,
    draft: Path | None = None,
    *,
    parallel: ParallelConfig | None = None,
    **options: Any,
) -> SpeculativeConfig:
    options.setdefault("method", "dspark")
    return SpeculativeConfig(
        target_model_config=ModelConfig(
            model=str(target), skip_tokenizer_init=True, dtype="bfloat16"
        ),
        target_parallel_config=parallel or ParallelConfig(),
        model=str(draft) if draft is not None else None,
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
        **options,
    )


@pytest.mark.parametrize(
    ("depth", "target_ids", "expected"),
    [
        pytest.param(48, [1, 12, 23, 34, 45], (2, 13, 24, 35, 46), id="super"),
        pytest.param(94, [1, 24, 46, 68, 91], (2, 25, 47, 69, 92), id="ultra"),
    ],
)
@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "vlm"])
def test_dspec_resolves_exported_layer_ids_once(
    tmp_path: Path,
    depth: int,
    target_ids: list[int],
    expected: tuple[int, ...],
    multimodal: bool,
) -> None:
    target, draft = write_dspec_configs(tmp_path)
    target_file = target / "config.json"
    target_cfg = json.loads(target_file.read_text())
    target_cfg["num_hidden_layers"] = depth
    if multimodal:
        target_cfg = {
            "model_type": "cosmos4",
            "architectures": ["Cosmos4ForConditionalGeneration"],
            "text_config": target_cfg,
            "vision_config": {"deepstack_visual_indexes": []},
        }
    target_file.write_text(json.dumps(target_cfg))
    with _edit_config(draft) as cfg:
        cfg["num_target_layers"] = depth
        cfg["dflash_config"]["target_layer_ids"] = target_ids

    bundled = draft.rename(target / "dspec")
    spec = _spec(target, enable_adaptive_verification=True, num_speculative_tokens=8)
    assert spec.draft_model_config.model == str(bundled)
    assert get_eagle3_aux_layers_from_config(spec) == expected
    assert spec.speculator_config.num_lookahead_tokens == 8
    assert spec.uses_aux_hidden_states


@pytest.mark.parametrize("method", ["dspec", "dspark"])
def test_dspec_method_loads_bundled_draft(tmp_path: Path, method: str) -> None:
    target, draft = write_dspec_configs(tmp_path)
    bundled = draft.rename(target / "dspec")
    spec = _spec(target, method=method)
    assert spec.method == "dspark"
    assert spec.draft_model_config.model == str(bundled)
    assert spec.num_speculative_tokens == 8


def test_dspec_missing_bundle_requires_explicit_draft(tmp_path: Path) -> None:
    target, draft = write_dspec_configs(tmp_path)
    draft = draft.rename(target / "dspark")
    with pytest.raises(ValueError, match=r"dspec/.*speculative_config.model"):
        _spec(target)
    assert _spec(target, subfolder="dspark").draft_model_config.model == str(draft)
    assert _spec(target, draft).draft_model_config.model == str(draft)


@pytest.mark.parametrize("draft_tp", [1, 2])
def test_dspec_rejects_batch_sharded_verification(
    tmp_path: Path, draft_tp: int
) -> None:
    # Qwen3 implements compute_logits_local, so the runner would otherwise
    # verify rank zero's proposals using each request owner's draft logits.
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(target) as cfg:
        cfg.update(model_type="qwen3", architectures=["Qwen3ForCausalLM"])
    parallel = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_batch_sharded_sampling=True,
    )
    with pytest.raises(ValueError, match="DSpec.*batch-sharded sampling"):
        _spec(target, draft, parallel=parallel, draft_tensor_parallel_size=draft_tp)


@pytest.mark.parametrize("anchor", [True, False], ids=["anchor", "fill-in"])
@pytest.mark.parametrize(
    ("location", "method"),
    [("both", "dspark"), ("nested", "dspark"), ("top", "dspark"), ("nested", None)],
)
def test_dspec_defaults_to_all_prediction_slots(
    tmp_path: Path, anchor: bool, location: str, method: str | None
) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(draft) as cfg:
        cfg["sample_from_anchor"] = anchor
        if location == "nested":
            del cfg["block_size"]
        elif location == "top":
            del cfg["dflash_config"]["block_size"]
    spec = _spec(target, draft, method=method)
    assert spec.num_speculative_tokens == (8 if anchor else 7)
    assert spec.speculator_config.num_lookahead_tokens == 8


def test_dspec_fill_in_explicit_width_reserves_anchor(tmp_path: Path) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(draft) as cfg:
        cfg["sample_from_anchor"] = False
    spec = _spec(target, draft, num_speculative_tokens=4)
    assert spec.speculator_config.num_lookahead_tokens == 5
    with pytest.raises(ValueError, match="block_size"):
        _spec(target, draft, num_speculative_tokens=8)
    with _edit_config(draft) as cfg:
        cfg["block_size"] = cfg["dflash_config"]["block_size"] = 1
    with pytest.raises(ValueError, match="block_size"):
        _spec(target, draft)


def test_dspec_accepts_matching_eagle_layers_and_null_mlp(tmp_path: Path) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(draft) as cfg:
        cfg["eagle_aux_hidden_state_layer_ids"] = [1, 2]
        cfg["dflash_config"]["markov_hidden_mlp"] = None
    spec = _spec(target, draft)
    assert get_eagle3_aux_layers_from_config(spec) == (1, 2)


@pytest.mark.parametrize("eagle_ids", [[2, 3], [True, 2]])
def test_dspec_rejects_eagle_layer_override(
    tmp_path: Path, eagle_ids: list[int]
) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(target) as target_cfg:
        target_cfg["num_hidden_layers"] = 3
    with _edit_config(draft) as cfg:
        cfg["num_target_layers"] = 3
        cfg["eagle_aux_hidden_state_layer_ids"] = eagle_ids
    with pytest.raises(ValueError, match="eagle_aux_hidden_state_layer_ids"):
        _spec(target, draft)


@pytest.mark.parametrize("key", ["markov_rank", "block_size"])
@pytest.mark.parametrize("nested", [False, True])
def test_dspec_rejects_boolean_dimensions_equal_to_one(
    tmp_path: Path, key: str, nested: bool
) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(draft) as cfg:
        cfg[key] = cfg["dflash_config"][key] = 1
        section = cfg["dflash_config"] if nested else cfg
        section[key] = True
    with pytest.raises(ValueError, match=key):
        _spec(target, draft, num_speculative_tokens=1)


def test_dspec_rejects_draft_quantization(tmp_path: Path) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with pytest.raises(ValueError, match="DSpec.*quantization"):
        _spec(target, draft, quantization="fp8")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("hidden_size", 256),
        ("vocab_size", 128),
        ("block_size", 7),
        ("num_target_layers", 3),
        ("markov_rank", 32),
        ("draft_vocab_size", 128),
        ("mask_token_id", 256),
        ("mask_token_id", True),
        ("mask_token_id", None),
        ("sample_from_anchor", 1),
        ("target_layer_ids", [0, 0]),
        ("target_layer_ids", [0, 2]),
        ("target_layer_ids", [0, "1"]),
        ("target_layer_ids", [False, True]),
        ("conv_group_size", 21),
        ("conv_group_size", True),
        ("conv_kernel_size", True),
        ("markov_hidden_mlp", False),
        ("slot_embed", True),
        ("markov_hidden_gate", True),
    ],
)
def test_dspec_rejects_incompatible_exports(
    tmp_path: Path, key: str, value: object
) -> None:
    target, draft = write_dspec_configs(tmp_path)
    with _edit_config(draft) as config:
        section = config if key in config else config["dflash_config"]
        section[key] = value
    with pytest.raises(ValueError, match=key):
        _spec(target, draft)


def test_dspec_accepts_trellis_candidate_count(tmp_path: Path) -> None:
    target, draft = write_dspec_configs(tmp_path)
    spec = _spec(target, draft, dspark_draft_topk=32)
    assert spec.draft_model_config.hf_config.dspark_draft_topk == 32


def test_trellis_greedy_draft_follows_argmax_successors() -> None:
    """Without draft logits, a block is the argmax path from the anchor."""
    rng = torch.Generator().manual_seed(0)
    num_reqs, steps, k = 3, 5, 4
    logits = torch.randn(num_reqs, steps, k, k, generator=rng)
    candidates = torch.rand(num_reqs, steps, 50, generator=rng).topk(k).indices
    idx_mapping = torch.zeros(num_reqs, steps, dtype=torch.int32)
    request = torch.ones(1)
    tokens = trellis_sample(
        logits,
        candidates,
        idx_mapping,
        idx_mapping.long(),
        request,
        request.long(),
        request.int(),
        request,
        None,
    )
    for req in range(num_reqs):
        prev = 0
        for step in range(steps):
            prev = int(logits[req, step, prev].argmax())
            assert tokens[req, step] == candidates[req, step, prev]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("use_fp64", [False, True])
def test_trellis_draws_each_token_from_its_cached_row(use_fp64: bool) -> None:
    """Verification reads the cached row of a token. The token must be the
    draft sampler's draw from that row, and the row must be the one after its
    predecessor, truncated to the request's top-k and top-p."""
    device = torch.device("cuda")
    rng = torch.Generator(device).manual_seed(0)
    num_reqs, steps, k, vocab = 4, 6, 5, 97
    logits = 3 * torch.randn(num_reqs, steps, k, k, device=device, generator=rng)
    scores = torch.rand(num_reqs, steps, vocab, device=device, generator=rng)
    candidates = scores.topk(k).indices
    # The last batch row is padding. Request states 1, 2 and 4 are not drafted.
    states = torch.tensor([5, 0, 3, -1], dtype=torch.int32, device=device)
    idx_mapping = states.unsqueeze(1).expand(-1, steps).contiguous()
    sample_pos = torch.arange(steps, device=device) + torch.tensor(
        [[11], [40], [7], [1]], device=device
    )
    temperature = torch.tensor([0.7, 1.0, 1.0, 0.0, 1.0, 1.3], device=device)
    seeds = torch.arange(6, device=device) + 1234
    top_k = torch.tensor(
        [3, vocab, vocab, 2, vocab, vocab], dtype=torch.int32, device=device
    )
    top_p = torch.tensor([1.0, 1.0, 1.0, 0.5, 1.0, 0.8], device=device)
    cache = DraftLogitsCache(
        6, steps, vocab, dtype=torch.float32, fill=0.0, device=device
    )

    tokens = trellis_sample(
        logits,
        candidates,
        idx_mapping,
        sample_pos,
        temperature,
        seeds,
        top_k,
        top_p,
        cache.values,
        use_fp64,
    )[:3]

    drafted = states[:3].long()
    rows = cache.values[drafted]
    # A token's predecessor: row 0 for the anchor, then the token before it.
    prev = (candidates[:3, :-1] == tokens[:, :-1, None]).long().argmax(dim=-1)
    prev = torch.cat([torch.zeros_like(prev[:, :1]), prev], dim=1)
    unshaped = logits[:3].gather(2, prev[:, :, None, None].expand(-1, -1, 1, k))
    unshaped = unshaped.squeeze(2)
    temp = torch.where(temperature > 0, temperature, 1.0)[drafted]
    shaped = apply_top_k_top_p_pytorch(
        (unshaped / temp[:, None, None]).flatten(0, 1),
        top_k[drafted].clamp(max=k).repeat_interleave(steps),
        top_p[drafted].repeat_interleave(steps),
    ).view_as(unshaped)
    expected = torch.full_like(rows, float("-inf")).scatter_(
        2, candidates[:3], unshaped.masked_fill(shaped.isneginf(), float("-inf"))
    )
    assert torch.equal(rows, expected)
    assert not cache.values[[1, 2, 4]].any()

    redrawn = gumbel_sample(
        rows.flatten(0, 1),
        idx_mapping[:3].flatten(),
        temperature,
        seeds,
        (sample_pos[:3] - 1).flatten(),
        apply_temperature=True,
        is_drafting=True,
        # The cache column of a row selects its step's noise.
        logits_cache=torch.empty_like(cache.values),
        logits_cache_col=torch.arange(steps, dtype=torch.int32, device=device).repeat(
            3
        ),
        use_fp64=use_fp64,
    )
    assert torch.equal(redrawn.view_as(tokens), tokens)
