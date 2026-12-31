# Cosmos4 DSpec

Use `dspec` with a matching `Qwen3DSparkConvModel` export.
`dspec` is an alias for `dspark`, so existing method settings still work.
The draft directory must contain the exported `config.json` and
`model.safetensors`. vLLM loads the grouped convolutions, Markov head and
confidence head directly. Disable any external plugins that replace the
Cosmos4 target or the DSpec draft.

## Bundled draft

To bundle the draft with a text or multimodal Cosmos4 checkpoint, place
the draft's `config.json` and `model.safetensors` in the target's `dspec/`
subdirectory. Keep the target's files at the root. The `dspec` method
loads this draft by default.

```bash
vllm serve /models/ultra-4352 --tensor-parallel-size 4 --enable-expert-parallel \
    --speculative-config '{"method":"dspec"}'
```

Omit `--speculative-config` to serve the target alone. If the draft is in
`dspark/`, use `--speculative-config '{"method":"dspec","subfolder":"dspark"}'`.
Set `model` in `--speculative-config` to load a separate draft checkpoint.

## Separate draft checkpoint

The following examples use separate RC1 draft directories. Replace the paths
with your local checkpoints. Each six-layer draft was trained for one target iteration.
Matching tensor dimensions alone cannot establish that the pair is correct.

```bash
serve_cosmos4_dspec() {
    vllm serve "$1" --tensor-parallel-size "$3" "${@:4}" --dtype bfloat16 \
        --quantization online --quantization-config '{"moe":"mxfp8"}' \
        --kv-cache-dtype fp8 \
        --speculative-config "{
          \"method\": \"dspec\",
          \"model\": \"$2\",
          \"num_speculative_tokens\": 8,
          \"draft_sample_method\": \"probabilistic\",
          \"rejection_sample_method\": \"standard\",
          \"enable_adaptive_verification\": true
        }"
}

# Super, iteration 2956, TP 1
serve_cosmos4_dspec /models/super-2956 \
    /models/c4_super_lc1214_i2956_dspec_l6_b8_mxfp8_rc1 1

# Ultra, iteration 4352, TP 4, with expert parallelism
# Run this server separately after stopping Super.
serve_cosmos4_dspec /models/ultra-4352 \
    /models/c4_ultra_lc1214_i4352_dspec_l6_b8_mxfp8_rc1 4 --enable-expert-parallel
```

These examples use MXFP8 for target experts and FP8 for KV caches. To run
entirely in BF16, omit `--quantization`, `--quantization-config` and
`--kv-cache-dtype` and allow for the additional GPU memory.

## Sampling and verification

The drafter loads BF16 weights even when the export directory name includes
`mxfp8`. Leave draft quantization unset. Sampling runs sequentially over the
full vocabulary. For greedy proposals, set `draft_sample_method` to `"greedy"`.

In these RC1 exports, the anchor predicts the first of eight draft tokens.
If you omit `num_speculative_tokens`, vLLM uses all prediction slots in the
exported block. A block of eight yields eight proposals with anchor sampling
and seven with fill-in sampling, where the anchor occupies a separate slot.
You can explicitly request fewer proposals.

With [adaptive verification](adaptive_verification.md), vLLM uses confidence
scores to select how many proposals to verify. This requires full decode
CUDA graphs. Set `enable_adaptive_verification` to `false` for fixed verification.

Both text and multimodal targets supply hidden states from the requested
decoder layers. Looping targets have no unique output for a repeated layer
and cannot serve as DSpec targets. DSpec rejects `--enable-batch-sharded-sampling`
under tensor parallelism. Verification must use the draft probabilities
that produced rank zero's proposals.

## Ultra low-latency decode on Blackwell

For one B200 or B300 NVLink multicast group, use TP4 or TP8, BF16 projections,
FlashInfer attention, and the TRTLLM block-FP8 MoE backend. Use a fixed
checkpoint, with no EP, pipeline, data or context parallelism, microbatching,
LoRA or sleep mode. Keep DeepGEMM UE8M0 activation scaling enabled. The native
model handles text and multimodal requests. Disable any separately installed
Cosmos4 or DSpec replacement plugin on every worker.

Specialized decode checks the target's online quantization rules before
constructing the text layers. The attention QKV and output projections,
latent projections and shared expert projections in every MoE layer require
BF16 weights. Use `--quantization online --quantization-config '{"moe":"fp8_per_block"}'`
to quantize only the routed experts. Excluding `*visual*` alone still quantizes
the text projections when `linear` is set. To quantize those projections,
set `"cosmos4_specialized_decode":false` in `--additional-config`. On GB200,
also pass `--kernel-config '{"linear_backend_per_quant":{"fp8_block_w8a8":"cutlass"}}'`,
because the default DeepGEMM kernel segfaults on the first request. FP8 KV
and `cosmos4_draft_mxfp8` are independent of this check.

Before loading weights, vLLM also checks the format selected for each MoE layer,
including formats set by a quantized checkpoint. Those projections must be BF16,
and the routed experts must use 128x128 block FP8 on the TRTLLM backend.

For ordinary decode, set MODEL to the Ultra checkpoint and run

```bash
vllm serve "$MODEL" --tensor-parallel-size 4 --dtype bfloat16 \
    --quantization online --quantization-config '{"moe":"fp8_per_block"}' \
    --moe-backend flashinfer_trtllm --attention-config '{"backend":"FLASHINFER"}' \
    --kv-cache-dtype fp8 \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,4,8,16,32,64]}' \
    --additional-config '{"cosmos4_specialized_decode":true}'
```

For seven fixed proposals, use a matching BF16 RC1 draft export. This example
enables both online MXFP8 conversion and CUDA convolution fusion. Build the
CUDA extension from this revision for the two draft kernels.

```bash
vllm serve "$MODEL" --tensor-parallel-size 4 --dtype bfloat16 \
    --quantization online --quantization-config '{"moe":"fp8_per_block"}' \
    --moe-backend flashinfer_trtllm --attention-config '{"backend":"FLASHINFER"}' \
    --kv-cache-dtype fp8 \
    --speculative-config '{"method":"dspec","model":"/models/c4_ultra_lc1214_i4352_dspec_l6_b8_mxfp8_rc1","num_speculative_tokens":7,"enable_adaptive_verification":false,"draft_sample_method":"probabilistic","rejection_sample_method":"standard"}' \
    --compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","decode_cudagraph_capture_request_sizes":[1,2,4,8]}' \
    --additional-config '{"cosmos4_specialized_decode":true,"cosmos4_draft_mxfp8":true,"cosmos4_fused_drafter":true}'
```

All four model-specific settings default to false.

- **cosmos4_specialized_decode** runs four CuTe DSL kernels per MoE layer.
  Dense layer zero and the vocabulary-parallel head retain their normal paths.
  Incompatible model and TP configurations raise a startup error.
- **cosmos4_fast_router** uses BF16 operands and FP32 logits for native routing,
  including prefill. This can change expert selection and sampled completions.
- **cosmos4_draft_mxfp8** converts just the draft QKV and gate-up projections
  from BF16 at load time. Keep the general draft quantization argument unset.
- **cosmos4_fused_drafter** requires the preceding draft option, seven anchor
  proposals, the six-layer Ultra RC1 layout and compatible FlashInfer linear
  operators. Other layouts or missing native kernels keep the regular draft
  forward. One request fuses the input projection, grouped convolution and
  packing. Multiple requests reuse the regular input operations. Both fuse
  the output convolution, residual addition and following normalization.

The target supports BF16 or E4M3 KV, including BF16 sliding layers. Fused FP8
attention requires FP8 queries. The following counts include graph padding.

| Positions per request | Physical request counts |
| --- | --- |
| 1 | 1, 4, 8, 16, 32, 64 |
| 6 | 1 |
| 8 | 1, 2, 4, 8 |
| 9 | 1, 2, 4 |

Adaptive verification supports up to eight request slots, query widths through
nine, and 4, 8, 9, 16, 18, 32 or 36 physical rows. Each captured shape retains
scratch space and communication buffers. Start with one capture size for
single-request deployments. Each row per graph needs approximately 24 MiB
per GPU at TP4 or 46 MiB at TP8 for the 93 MoE layers' mailboxes alone.

Prefill, mixed batches, piecewise graphs and incompatible metadata run the
normal decoder using the same KV pages. Direct writes bypass per-layer KV hooks.
Use local KV or the built-in NixlConnector, NixlPullConnector, NixlPushConnector
or MooncakeStoreConnector. MultiConnector requires all children to qualify.
External overrides and layerwise transfers disable specialization with a warning.
Restart after changing weights because the optimized path retains packed copies.

To compare single-rank kernels, use
[benchmark_cosmos4_decode.py](../../../benchmarks/kernels/benchmark_cosmos4_decode.py).
The optional experimental comparison requires a FlashInfer build exposing
both prepared decode plans. Production decode uses the kernels bundled with vLLM.
