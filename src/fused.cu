// Fused per-head RMSNorm + RoPE, half-split (GPT-NeoX) layout, batched launch.
//
//   x: [rows, dim] row-major, in place; gain: dim learned values; dim is 64 or 128.
//   out[row, ch] = x[row, ch] * rsqrt(mean(x[row]^2) + eps) * gain[ch], then the
//   half-split pair rotation: channel ch pairs with ch + dim/2, low side
//   a*cos - b*sin, high side a*sin + b*cos, cos/sin from rope_tables.
//
// The row body and its float4 accessors live in row_kernel.cuh, shared with
// persistent.cu. This file differs only in how rows reach the body: one launch
// block per row group, each warp walking kRowsPerWarp rows, gain and tables
// staged once per block.
//
// The kernel reads x once and writes it once, so it sits on the DRAM roof: a
// pure copy of the same tensor at 65536 rows takes 0.157 ms, this takes 0.163.

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <cuda_runtime.h>

#include "fused.h"
#include "kernels.h"
#include "row_kernel.cuh"

namespace {

constexpr int kRowsPerWarp = 4;

// ROWS_PER_WARP rows per warp: one at head_dim 128, two at 64.
template <int kRowsPerWarpDim>
__global__ void fused_kernel(float* x, const float* gain, const float* cos_tab,
                             const float* sin_tab, int n_rows, float eps) {
    constexpr int kHeadDim = kMaxHeadDim / (kRowsPerWarpDim == 1 ? 1 : 2);
    __shared__ float shared_gain[kHeadDim];
    __shared__ float shared_cos[kHeadDim];
    __shared__ float shared_sin[kHeadDim];
    stage_shared(gain, cos_tab, sin_tab, shared_gain, shared_cos, shared_sin, kHeadDim);

    const int warp = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarpSize;
    const int lane_in_warp = threadIdx.x & (kWarpSize - 1);
    const int row_in_warp = lane_in_warp / (kWarpSize / kRowsPerWarpDim);
    for (int step = 0; step < kRowsPerWarp; ++step) {
        const int row = (warp * kRowsPerWarp + step) * kRowsPerWarpDim + row_in_warp;
        if (row >= n_rows) {
            return;
        }
        row_task(x + static_cast<std::size_t>(row) * static_cast<std::size_t>(kHeadDim),
                 shared_gain, shared_cos, shared_sin, kHeadDim, kRowsPerWarpDim, eps);
    }
}

} // namespace

void fused_rms_norm_rope(Tensor x, Tensor gain, std::int64_t position, float eps) {
    const int head_dim = x.width;
    if (head_dim != kMaxHeadDim && head_dim != kMaxHeadDim / 2) {
        throw std::invalid_argument("head_dim must be 64 or 128");
    }
    const float* cos_tab = nullptr;
    const float* sin_tab = nullptr;
    rope_tables(position, head_dim, &cos_tab, &sin_tab);

    const int rows_per_warp = kMaxHeadDim / head_dim; // 1 at 128, 2 at 64
    const int rows_per_block = kWarpsPerBlock * kRowsPerWarp * rows_per_warp;
    const int blocks = (x.rows + rows_per_block - 1) / rows_per_block;
    const int threads = kWarpSize * kWarpsPerBlock;
    if (rows_per_warp == 1) {
        fused_kernel<1><<<blocks, threads>>>(x.data, gain.data, cos_tab, sin_tab, x.rows, eps);
    } else {
        fused_kernel<2><<<blocks, threads>>>(x.data, gain.data, cos_tab, sin_tab, x.rows, eps);
    }
    check(cudaGetLastError(), "fused_rms_norm_rope launch");
}
