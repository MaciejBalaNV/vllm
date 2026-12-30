# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare single-rank K1 and K3 launches on matching data with warm L2."""

import argparse
import json
import statistics
import time
from collections.abc import Callable

import torch

# Initialize fused_moe before changing the default device. Older vLLM images
# also need it loaded before flashinfer_utils to avoid a circular import.
from vllm.model_executor.layers.fused_moe import RoutingMethodType
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    _shuffle_deepseek_fp8_moe_weights,
)

Launch = Callable[[], torch.Tensor]


def measure(name: str, op: Launch, reference: torch.Tensor | None) -> torch.Tensor:
    from flashinfer.testing import bench_gpu_time

    torch.accelerator.synchronize()
    start = time.perf_counter()
    actual = op()
    torch.accelerator.synchronize()
    cold_ms = 1000 * (time.perf_counter() - start)
    if reference is None:
        reference = actual.detach().float().clone()
    diff = (reference - actual.float()).norm() / reference.norm().clamp_min(1e-8)
    if not torch.isfinite(diff):
        raise ValueError(f"{name} produced non-finite output")
    samples = bench_gpu_time(
        op, enable_cupti=True, cold_l2_cache=False, dry_run_iters=10, repeat_iters=100
    )
    print(
        json.dumps(
            dict(
                provider=name,
                first_call_ms=cold_ms,
                warm_gpu_median_us=1000 * statistics.median(samples),
                warm_gpu_p95_us=1000 * statistics.quantiles(samples, n=20)[18],
                relative_l2=diff.item(),
            )
        )
    )
    if name.startswith("experimental"):
        torch.testing.assert_close(actual.float(), reference, rtol=0, atol=0)
    return reference


def attention(args: argparse.Namespace) -> None:
    from vllm.models.cosmos4.nvidia.specialized_decode.batch import BatchAttention
    from vllm.models.cosmos4.nvidia.specialized_decode.single import Attention
    from vllm.models.cosmos4.nvidia.specialized_decode.weights import AttentionWeights

    rows, heads = args.rows, 64 // args.tp
    w = torch.randn((heads + 2) * 128, 4096, dtype=torch.bfloat16) / 64
    gamma = torch.ones(4096, dtype=torch.bfloat16)
    g = gamma[:128]
    sinks = torch.zeros(heads)
    weights = AttentionWeights(w, gamma, g, g, sinks, args.sliding)
    hidden = torch.randn(rows, 4096, dtype=torch.bfloat16)
    pos = torch.arange(args.prefix, args.prefix + rows)
    blocks = (args.prefix + rows + 63) // 64
    pages = torch.randn(blocks, 64, 2, 128, dtype=torch.bfloat16)
    if args.fp8_kv:
        pages = pages.to(torch.float8_e4m3fn).view(torch.uint8)
    metadata = (
        pos,
        pages,
        torch.arange(blocks, dtype=torch.int32)[None, :],
        torch.tensor([args.prefix + rows], dtype=torch.int32),
        pos,
    )
    op = Attention(weights) if rows == 1 else BatchAttention(weights, rows, rows, {})
    native = measure(
        "native_qkv", lambda: op(hidden.flatten(), *metadata).view(rows, -1), None
    )
    if args.experimental:
        from flashinfer.decode import prepare_fused_qkv_paged_decode

        plan = prepare_fused_qkv_paged_decode(
            w,
            gamma,
            g,
            g,
            sinks,
            rows=rows,
            query_width=rows,
            sliding=args.sliding,
            qkv_scales=(1.0, 1.0, 1.0) if args.fp8_kv else None,
        )
        measure("experimental_qkv", lambda: plan(hidden, *metadata), native)


def experts(args: argparse.Namespace) -> None:
    from flashinfer.fused_moe import trtllm_fp8_block_scale_routed_moe
    from flashinfer.tllm_enums import Fp8QuantizationType, WeightLayout

    from vllm.models.cosmos4.nvidia.specialized_decode.batch import BatchExperts
    from vllm.models.cosmos4.nvidia.specialized_decode.single import Experts

    rows, live = args.rows, 1536 // args.tp
    blocks = (live + 127) // 128
    width = 128 * blocks
    fp8 = torch.float8_e4m3fn

    # Allocate canonical up/gate and down in chunks to limit temporary memory.
    def weight(n: int, k: int) -> torch.Tensor:
        result = torch.empty(512, n, k, dtype=fp8)
        for chunk in result.split(16):
            chunk.copy_(torch.randn(chunk.shape, dtype=torch.bfloat16) * 32)
        return result

    w1, w2 = weight(width * 2, 2048), weight(2048, width)
    if width > live:
        w1.view(torch.uint8).view(512, 2, width, 2048)[:, :, live:].zero_()
        w2.view(torch.uint8)[:, :, live:].zero_()
    s1 = torch.full((512, blocks * 2, 16), 1 / 2048)
    s2 = torch.full((512, 16, blocks), 1 / 512)
    packed_w1, packed_w2 = _shuffle_deepseek_fp8_moe_weights(w1, w2)
    weights = (packed_w1, packed_w2, s1, s2)
    x = (32 * torch.randn(rows, 2048)).to(fp8)
    sf = torch.full((rows, 16), 1 / 32)
    transposed = sf.t().contiguous()
    ids = torch.randn(rows, 512).topk(16).indices.int()
    prob = torch.randn(rows, 16).softmax(-1)
    if args.shared_routes:
        ids = ids[:1].repeat(rows, 1)
    case = (x.view(torch.uint8), sf, ids, prob, torch.empty(0))
    if rows == 1:
        case = (case[0].flatten(), sf.flatten(), ids.flatten(), prob.flatten(), case[4])
    op = (
        Experts(weights, case, 0, 0)
        if rows == 1
        else BatchExperts(weights, rows, 0, 0, {})
    )

    def launch() -> torch.Tensor:
        result = op(case)
        assert result is not None
        return result.view(rows, -1)

    native = measure("native_experts", launch, None)
    if args.experimental:
        from flashinfer.fused_moe import prepare_block_fp8_routed_moe

        plan = prepare_block_fp8_routed_moe(*weights, rows=rows, intermediate_size=live)
        measure("experimental_experts", lambda: plan(x, sf, ids, prob), native)

    output = torch.empty_like(x, dtype=torch.bfloat16)

    def trtllm() -> torch.Tensor:
        trtllm_fp8_block_scale_routed_moe(
            topk_ids=(ids, prob),
            routing_bias=None,
            hidden_states=x,
            hidden_states_scale=transposed,
            gemm1_weights=packed_w1,
            gemm1_weights_scale=s1,
            gemm2_weights=packed_w2,
            gemm2_weights_scale=s2,
            num_experts=512,
            top_k=16,
            n_group=None,
            topk_group=None,
            intermediate_size=width,
            local_expert_offset=0,
            local_num_experts=512,
            routed_scaling_factor=None,
            routing_method_type=RoutingMethodType.Renormalize.value,
            use_shuffled_weight=True,
            weight_layout=WeightLayout.BlockMajorK,
            fp8_quantization_type=Fp8QuantizationType.DeepSeekFp8,
            do_finalize=True,
            output=output,
        )
        return output

    measure("trtllm", trtllm, native)
    if args.frost and rows <= 8:
        from flashinfer.fused_moe import (
            BackendOptions,
            ExpertConfig,
            FrostLowLatencyConfig,
            MoEActivationPack,
            MoEConfig,
            MoEWeightPack,
            QuantConfig,
            QuantFormat,
            RoutingConfig,
            SwiGLU,
        )
        from flashinfer.fused_moe.backends.frost_low_latency.runner import (
            FrostLowLatencyRunner,
        )

        config = MoEConfig(
            routing=RoutingConfig(512, 16),
            quant=QuantConfig(
                weight=QuantFormat.DeepSeekFp8,
                activation=QuantFormat.DeepSeekFp8,
                per_token_scale=False,
            ),
            experts=ExpertConfig(width, local_num_experts=512),
            activation=SwiGLU(),
            backend=BackendOptions((FrostLowLatencyConfig(max_num_tokens=8),)),
        )
        pack = MoEWeightPack()
        pack.prepare_for(
            "frost_low_latency",
            FrostLowLatencyConfig.prepare_deepseek_fp8_weights(w1, s1, w2, s2),
        )
        runner = FrostLowLatencyRunner(config, x.device)
        runner.check_support()
        runner.build()
        inputs = runner.pack_inputs(MoEActivationPack(x, transposed, ids, prob), pack)
        measure("frost", lambda: runner.forward(inputs), native)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tp", type=int, choices=(4, 8), default=4, help="Local shard geometry"
    )
    parser.add_argument("--rows", type=int, choices=(1, 6, 8, 9), default=8)
    parser.add_argument("--prefix", type=int, default=8192)
    parser.add_argument("--sliding", action="store_true")
    parser.add_argument("--fp8-kv", action="store_true")
    parser.add_argument(
        "--experimental", action="store_true", help="Include the FlashInfer JIT plans"
    )
    parser.add_argument("--frost", action="store_true")
    parser.add_argument("--shared-routes", action="store_true")
    args = parser.parse_args()
    if args.prefix < 0:
        parser.error("--prefix must be nonnegative")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        parser.error("SM100 or SM103 is required")
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                **vars(args),
            }
        )
    )
    torch.manual_seed(0)
    with torch.device("cuda"):
        attention(args)
        experts(args)


if __name__ == "__main__":
    main()
