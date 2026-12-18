// Naive RMSNorm + RoPE: one thread per (row, channel). Reads HBM twice per row
// (once to total x^2, once to apply the scale) before its separate rotation.
// Correct and slow; the floor the other variants are compared against.

#include <cstdint>

#include <cuda_runtime.h>

#include "fused.h"
#include "kernels.h"

namespace {

constexpr int kThreadsPerBlock = 256;

// Rescales one channel of a row by the row's RMS with gain applied.
// x is read and written in place, gain supplies the per-channel weight, dim is
// the row width and eps the constant inside the root; no value is returned.
__global__ void rms_norm_kernel(float* x, const float* gain, int dim, float eps) {
    const int row = blockIdx.x;
    const int ch = blockIdx.y * blockDim.x + threadIdx.x;
    if (ch >= dim) {
        return;
    }
    float* base = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(dim);
    float sumsq = 0.0F;
    for (int index = 0; index < dim; ++index) {
        sumsq += base[index] * base[index];
    }
    base[ch] *= rsqrtf(sumsq / static_cast<float>(dim) + eps) * gain[ch];
}

// Rotates each half-split channel pair of a row by its position's angle.
// x is read and written in place, cos_tab and sin_tab hold one position's
// values per channel and dim is the row width; no value is returned.
__global__ void rotate_kernel(float* x, const float* cos_tab, const float* sin_tab, int dim) {
    const int row = blockIdx.x;
    const int low = blockIdx.y * blockDim.x + threadIdx.x;
    if (2 * low >= dim) {
        return;
    }
    const int high = low + dim / 2;
    float* base = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(dim);
    const float low_value = base[low];
    const float high_value = base[high];
    base[low] = low_value * cos_tab[low] - high_value * sin_tab[low];
    base[high] = low_value * sin_tab[low] + high_value * cos_tab[low];
}

} // namespace

void naive_rms_norm_rope(Tensor x, Tensor gain, std::int64_t position, float eps) {
    const int dim = x.width;
    const float* cos_tab = nullptr;
    const float* sin_tab = nullptr;
    rope_tables(position, dim, &cos_tab, &sin_tab);

    const dim3 norm_grid(x.rows, (dim + kThreadsPerBlock - 1) / kThreadsPerBlock);
    rms_norm_kernel<<<norm_grid, kThreadsPerBlock>>>(x.data, gain.data, dim, eps);
    const dim3 rotate_grid(x.rows, (dim / 2 + kThreadsPerBlock - 1) / kThreadsPerBlock);
    rotate_kernel<<<rotate_grid, kThreadsPerBlock>>>(x.data, cos_tab, sin_tab, dim);
    check(cudaGetLastError(), "naive_rms_norm_rope launch");
}
