// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// DSpark RC1, one seven-token proposal. Both sides of a TP collective
// operate on replicated BF16 rows. No rank IDs or TP-dependent strides.
#include <climits>
#include <optional>
#include <type_traits>
#include <torch/csrc/stable/library.h>
#include <torch/headeronly/core/ScalarType.h>
#include "torch_utils.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline.h>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/mma_sm80.hpp>

namespace {
struct alignas(16) Pack {
  __nv_bfloat16 v[8];
};

using B = __nv_bfloat16;
constexpr int rows = 7, width = 4096, groups = width / 16;
constexpr int warps = 8, splits = 2, vectors = width / 8;
constexpr int tile = 8 * vectors;
constexpr int bytes = 2 * tile * sizeof(uint4);

__device__ __forceinline__ B convolve(B x, B prev, B b0, B b1, B d0, B d1,
                                      bool first) {
  float a = float(b0) + float(d0);
  float b = float(b1) + float(d1);
  return B(__fmaf_rn(a, float(x), first ? 0.f : __fmul_rn(b, float(prev))));
}

__device__ __forceinline__ uint4 load_matrix(const uint4* p) {
  uint4 v;
  cute::SM75_U32x4_LDSM_N::copy(*reinterpret_cast<const cute::uint128_t*>(p),
                                v.x, v.y, v.z, v.w);
  return v;
}

__device__ __forceinline__ void mma(float (&z)[4], unsigned a, unsigned b,
                                    unsigned c, unsigned d) {
  // Replicate the low eight rows in the unused high half of M.
  cute::SM80_16x8x16_F32BF16BF16F32_TN::fma(z[0], z[1], z[2], z[3], a, a, b, b,
                                            c, d, z[0], z[1], z[2], z[3]);
}

// A CTA owns one 32-channel MX block (two groups x two taps x two sides).
// Reduce split K inside the CTA, keeping the input coefficients local.
// Only the two output taps have to survive the intervening projection.
__global__ __launch_bounds__(32 * warps) void dspark_prepare(
    const B* __restrict__ x, const B* __restrict__ w,
    const B* __restrict__ base, unsigned char* __restrict__ q,
    unsigned char* __restrict__ sf, B* __restrict__ delta) {
  extern __shared__ uint4 buf[];
  int t = threadIdx.x, warp = t / 32, lane = t % 32, block = blockIdx.x;
#pragma unroll
  for (int i = t; i < tile; i += 32 * warps) {
    int row = i / vectors, col = i % vectors;
    int wi = (row / 2) * groups + 2 * block + row % 2;
    // XOR the low three bits to give ldmatrix eight distinct banks.
    int index = i ^ row;
    if (row < rows)
      __pipeline_memcpy_async(buf + index,
                              reinterpret_cast<const uint4*>(x) + i, 16);
    else
      buf[index] = {};
    __pipeline_memcpy_async(
        buf + tile + index,
        reinterpret_cast<const uint4*>(w) + wi * vectors + col, 16);
  }
  __pipeline_commit();
  // Padded UE8M0 rows share a 128 x 4 swizzled tile with live rows.
  int scale = block / 4 * 512 + block % 4;
  if (t >= rows && t < 128) sf[scale + (t % 32) * 16 + (t / 32) * 4] = 0;
  __pipeline_wait_prior(0);
  __syncthreads();

  // cuBLAS on this seven-row BF16 shape uses two contiguous K
  // partitions. Preserve their reduction order before rounding the taps.
  __shared__ float2 split[splits][32];
  __shared__ __align__(16) B taps[8][4];
  if (warp < splits) {
    float acc[4] = {};
#pragma unroll
    for (int k = 0; k < vectors / splits; k += 4) {
      int row = lane % 8;
      int col = warp * (vectors / splits) + k + lane / 8;
      auto p = buf + row * vectors + (col ^ row);
      uint4 a = load_matrix(p), b = load_matrix(p + tile);
      mma(acc, a.x, a.y, b.x, b.y);
      mma(acc, a.z, a.w, b.z, b.w);
    }
    split[warp][lane] = make_float2(acc[0], acc[1]);
  }
  __syncthreads();
  if (warp == 0) {
    float2 sum = {};
#pragma unroll
    for (int k = 0; k < splits; ++k) {
      sum.x += split[k][lane].x;
      sum.y += split[k][lane].y;
    }
    int row = lane / 4, tap = lane % 4;
    auto pair = __floats2bfloat162_rn(sum.x, sum.y);
    if (tap < 2)
      reinterpret_cast<__nv_bfloat162*>(taps[row])[tap] = pair;
    else if (row < rows)
      reinterpret_cast<__nv_bfloat162*>(
          delta)[(row * 2 + tap - 2) * (groups / 2) + block] = pair;
  }
  __syncthreads();
  if (warp >= rows) return;
  int c = block * 32 + lane, h = lane / 16, i = warp * width + c;
  float y =
      float(convolve(x[i], x[warp ? i - width : i], base[c], base[width + c],
                     taps[warp][h], taps[warp][h + 2], warp == 0));
  unsigned peak = __reduce_max_sync(0xffffffff, __float_as_uint(fabsf(y)));
  unsigned bits =
      __float_as_uint(__fmul_rn(__uint_as_float(peak), 1.f / 448.f));
  unsigned e =
      min(254u, (bits >> 23) + (bits > 0x400000u && (bits & 0x7fffffu) != 0));
  if (!lane) sf[scale + warp * 16] = e;
  float inv = e ? __uint_as_float((254u - e) << 23) : 0.f;
  q[i] = __nv_cvt_float_to_fp8(y * inv, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
  return x;
}

// One CTA owns a row. The compiled DFlash2 graph recomputes the
// attention residual in FP32 at the MLP boundary. Keep its two BF16
// operands separate, rounding only the final residual and weighted norm.
template <bool MLP>
__global__ void dspark_finish(const Pack* x, const B* delta, const Pack* base,
                              const Pack* residual, const Pack* gamma,
                              const Pack* attn, float eps, Pack* out,
                              Pack* next) {
  int t = threadIdx.x, row = blockIdx.x, i = row * vectors + t;
  int g = row * 2 * groups + t / 2;
  Pack curr = x[i], prev = x[row % rows ? i - vectors : i], r = residual[i],
       w = gamma[t];
  Pack a;
  if constexpr (MLP) a = attn[i];
  Pack b0 = base[t], b1 = base[vectors + t];
  B d0 = delta[g], d1 = delta[g + groups];
  float val[8], ss = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    B y = convolve(curr.v[k], prev.v[k], b0.v[k], b1.v[k], d0, d1,
                   row % rows == 0);
    float skip = float(r.v[k]);
    if constexpr (MLP) skip += float(a.v[k]);
    val[k] = float(y) + skip;
    r.v[k] = MLP ? B(val[k]) : y;
    ss += val[k] * val[k];
  }
  next[i] = r;
  __shared__ float partial[vectors / 32];
  ss = warp_sum(ss);
  if (t % 32 == 0) partial[t / 32] = ss;
  __syncthreads();
  ss = warp_sum(t % 32 < vectors / 32 ? partial[t % 32] : 0.f);
  float inv = rsqrtf(ss / width + eps);
#pragma unroll
  for (int k = 0; k < 8; ++k) w.v[k] = B(val[k] * inv * float(w.v[k]));
  out[i] = w;
}

using Tensor = torch::stable::Tensor;
using DType = torch::headeronly::ScalarType;

void check_buffer(const Tensor& tensor, int device, int64_t count,
                  DType type = DType::BFloat16) {
  STD_TORCH_CHECK(tensor.is_cuda() && tensor.get_device_index() == device &&
                      tensor.scalar_type() == type && tensor.is_contiguous() &&
                      tensor.numel() == count &&
                      reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0,
                  "Expected an aligned contiguous Cosmos4 draft tensor of ",
                  count, " elements on CUDA device ", device);
}

void prepare(const Tensor& x, const Tensor& weight, const Tensor& base,
             Tensor q, Tensor sf, Tensor delta) {
  STD_TORCH_CHECK(x.is_cuda(), "Expected CUDA input");
  const auto dev = x.get_device_index();
  check_buffer(x, dev, rows * width);
  check_buffer(weight, dev, 4 * groups * width);
  check_buffer(base, dev, 4 * width);
  check_buffer(q, dev, rows * width, DType::Float8_e4m3fn);
  check_buffer(sf, dev, 128 * (width / 32), DType::Byte);
  check_buffer(delta, dev, rows * 2 * groups);

  const torch::stable::accelerator::DeviceGuard guard(dev);
  const auto stream = get_current_cuda_stream();
  // Opt in once on each worker thread/device, during the eager warmup.
  static thread_local int initialized_device = -1;
  if (initialized_device != dev) {
    auto rc = cudaFuncSetAttribute(
        dspark_prepare, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    STD_TORCH_CHECK(rc == cudaSuccess, cudaGetErrorString(rc));
    initialized_device = dev;
  }
  dspark_prepare<<<width / 32, 32 * warps, bytes, stream>>>(
      static_cast<const B*>(x.data_ptr()),
      static_cast<const B*>(weight.data_ptr()),
      static_cast<const B*>(base.data_ptr()),
      static_cast<unsigned char*>(q.data_ptr()),
      static_cast<unsigned char*>(sf.data_ptr()),
      static_cast<B*>(delta.data_ptr()));
  auto rc = cudaGetLastError();
  STD_TORCH_CHECK(rc == cudaSuccess, cudaGetErrorString(rc));
}

void finish(const Tensor& x, const Tensor& delta, const Tensor& base,
            const Tensor& residual, const Tensor& gamma, double eps,
            const std::optional<Tensor>& attention, Tensor out, Tensor next) {
  STD_TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == width,
                  "Expected [tokens, 4096] CUDA input");
  const auto dev = x.get_device_index();
  const auto n = x.size(0);
  STD_TORCH_CHECK(n <= INT_MAX / width, "Too many draft rows");
  check_buffer(x, dev, n * width);
  check_buffer(delta, dev, n * 2 * groups);
  check_buffer(base, dev, 2 * width);
  check_buffer(residual, dev, n * width);
  check_buffer(gamma, dev, width);
  check_buffer(out, dev, n * width);
  check_buffer(next, dev, n * width);
  if (attention) check_buffer(*attention, dev, n * width);
  if (!n) return;

  const torch::stable::accelerator::DeviceGuard guard(dev);
  const auto stream = get_current_cuda_stream();
  auto launch = [&](auto is_mlp) {
    dspark_finish<decltype(is_mlp)::value><<<n, vectors, 0, stream>>>(
        static_cast<const Pack*>(x.data_ptr()),
        static_cast<const B*>(delta.data_ptr()),
        static_cast<const Pack*>(base.data_ptr()),
        static_cast<const Pack*>(residual.data_ptr()),
        static_cast<const Pack*>(gamma.data_ptr()),
        attention ? static_cast<const Pack*>(attention->data_ptr()) : nullptr,
        static_cast<float>(eps), static_cast<Pack*>(out.data_ptr()),
        static_cast<Pack*>(next.data_ptr()));
  };
  if (attention)
    launch(std::true_type{});
  else
    launch(std::false_type{});
  auto rc = cudaGetLastError();
  STD_TORCH_CHECK(rc == cudaSuccess, cudaGetErrorString(rc));
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, cosmos4_draft_ops) {
  cosmos4_draft_ops.def(
      "cosmos4_draft_prepare(Tensor x, Tensor weight, Tensor base, "
      "Tensor! q, Tensor! sf, Tensor! delta) -> ()");
  cosmos4_draft_ops.def(
      "cosmos4_draft_finish(Tensor x, Tensor delta, Tensor base, "
      "Tensor residual, Tensor gamma, float eps, Tensor? attention, "
      "Tensor! out, Tensor! next) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, cosmos4_draft_ops) {
  cosmos4_draft_ops.impl("cosmos4_draft_prepare", TORCH_BOX(&prepare));
  cosmos4_draft_ops.impl("cosmos4_draft_finish", TORCH_BOX(&finish));
}
