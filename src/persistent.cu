// Persistent variant: a capped grid whose blocks stage the gain and rotation
// tables once and then grid-stride rows for the whole launch.
//
// Same contract and same row body as fused.cu (row_kernel.cuh). The difference
// is lifetime: fused.cu re-stages the tables per row group and re-launches per
// group, this stages once per block and walks the grid.
//
// Persistent does not win here: both variants read x once and write x once, so
// both sit on the DRAM roof (0.161 against 0.163 ms at 65536 rows). It matters
// on non-Pascal GPUs, where it is the envelope for TMA, warp specialisation and
// async copies. It is still worth choosing when batching small requests (MoE
// experts, decode) because it stages once per launch instead of once per
// request: 5.5-5.7 us/call from 1 to 256 rows against fused.cu's 5.5-6.1 us.

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <stdexcept>

#include <cuda_runtime.h>

#include "fused.h"
#include "kernels.h"
#include "row_kernel.cuh"

namespace {

// Grid blocks per SM. Swept on a TITAN Xp: 1 block per SM gives 201 GB/s, 8
// give 415; in-flight requests rather than SM slots are the limit.
constexpr int kBlocksPerSm = 8;

template <int kRowsPerWarpDim>
__global__ void persistent_kernel(float* x, const float* gain, const float* cos_tab,
                                  const float* sin_tab, int n_rows, float eps) {
    constexpr int kHeadDim = kMaxHeadDim / (kRowsPerWarpDim == 1 ? 1 : 2);
    __shared__ float shared_gain[kHeadDim];
    __shared__ float shared_cos[kHeadDim];
    __shared__ float shared_sin[kHeadDim];
    stage_shared(gain, cos_tab, sin_tab, shared_gain, shared_cos, shared_sin, kHeadDim);

    const int warp = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarpSize;
    const int stride = gridDim.x * kWarpsPerBlock;
    const int lane_in_warp = threadIdx.x & (kWarpSize - 1);
    const int row_in_warp = lane_in_warp / (kWarpSize / kRowsPerWarpDim);
    for (int group = warp; group * kRowsPerWarpDim < n_rows; group += stride) {
        const int row = group * kRowsPerWarpDim + row_in_warp;
        if (row >= n_rows) {
            return;
        }
        row_task(x + static_cast<std::size_t>(row) * static_cast<std::size_t>(kHeadDim),
                 shared_gain, shared_cos, shared_sin, kHeadDim, kRowsPerWarpDim, eps);
    }
}

} // namespace

void persistent_rms_norm_rope(Tensor x, Tensor gain, std::int64_t position, float eps) {
    const int head_dim = x.width;
    if (head_dim != kMaxHeadDim && head_dim != kMaxHeadDim / 2) {
        throw std::invalid_argument("head_dim must be 64 or 128");
    }
    const float* cos_tab = nullptr;
    const float* sin_tab = nullptr;
    rope_tables(position, head_dim, &cos_tab, &sin_tab);

    int sm_count = 0;
    check(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0), "SM count");
    const int rows_per_warp = kMaxHeadDim / head_dim; // 1 at 128, 2 at 64
    const int row_groups = (x.rows + rows_per_warp - 1) / rows_per_warp;
    const int max_blocks = sm_count * kBlocksPerSm;
    const int blocks = std::min(max_blocks, (row_groups + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const int threads = kWarpSize * kWarpsPerBlock;
    if (rows_per_warp == 1) {
        persistent_kernel<1><<<blocks, threads>>>(x.data, gain.data, cos_tab, sin_tab, x.rows, eps);
    } else {
        persistent_kernel<2><<<blocks, threads>>>(x.data, gain.data, cos_tab, sin_tab, x.rows, eps);
    }
    check(cudaGetLastError(), "persistent_rms_norm_rope launch");
}
