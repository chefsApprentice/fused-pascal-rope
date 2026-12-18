// Unfused RMSNorm + RoPE: the "before" baseline. Two kernels, an HBM scratch
// between them, then the result copied back.
//
//   rms_norm_kernel   x -> scratch   (read x, read gain, write scratch)
//   rotate_kernel     scratch        (read scratch, read cos/sin, write scratch)
//   copy_kernel       scratch -> x   (the answer lands in place like fused.cu's)
//
// Against fused.cu's one kernel that moves x in and out once, this moves it out,
// back in, out again and back once more: ~2x the HBM traffic at x's size.
//
// The scratch buffer is a function-local device pointer: sized on the largest
// call, grown with cudaFree + cudaMalloc when a bigger call arrives. Everything
// runs on the legacy stream, so the free is ordered after the previous kernels;
// the buffer is never freed while in use.

#include <cstdint>

#include <cuda_runtime.h>

#include "fused.h"
#include "kernels.h"

namespace {

constexpr int kNormalizeThreadsPerBlock = 256;
constexpr int kCopyThreadsPerBlock = 256;

// Writes one channel of a normalised row into the scratch buffer.
// x is read only, gain is the per-channel weight, out the destination scratch,
// dim the row width and eps the constant inside the root; nothing is returned.
__global__ void rms_norm_kernel(const float* x, const float* gain, float* out, int dim, float eps) {
    const int row = blockIdx.x;
    const int ch = blockIdx.y * blockDim.x + threadIdx.x;
    if (ch >= dim) {
        return;
    }
    const float* base = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(dim);
    float sumsq = 0.0F;
    for (int index = 0; index < dim; ++index) {
        sumsq += base[index] * base[index];
    }
    out[static_cast<std::size_t>(row) * static_cast<std::size_t>(dim) + ch] =
        base[ch] * rsqrtf(sumsq / static_cast<float>(dim) + eps) * gain[ch];
}

// Rotates each half-split channel pair of a scratch row in place.
// x is the buffer read and written, cos_tab and sin_tab hold one position's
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

// Copies count floats from one device buffer to another, grid-strided so all
// block counts are legal.
__global__ void copy_kernel(float* dst, const float* src, std::size_t count) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        dst[i] = src[i];
    }
}

float* scratch = nullptr;
std::size_t scratch_bytes = 0;

void reserve_scratch(std::size_t bytes) {
    if (bytes > scratch_bytes) {
        check(cudaFree(scratch), "cudaFree scratch");
        check(cudaMalloc(&scratch, bytes), "cudaMalloc scratch");
        scratch_bytes = bytes;
    }
}

} // namespace

void unfused_rms_norm_rope(Tensor x, Tensor gain, std::int64_t position, float eps) {
    const int dim = x.width;
    const std::size_t count = static_cast<std::size_t>(x.rows) * static_cast<std::size_t>(dim);
    reserve_scratch(count * sizeof(float));

    const float* cos_tab = nullptr;
    const float* sin_tab = nullptr;
    rope_tables(position, dim, &cos_tab, &sin_tab);

    const dim3 norm_grid(x.rows, (dim + kNormalizeThreadsPerBlock - 1) / kNormalizeThreadsPerBlock);
    rms_norm_kernel<<<norm_grid, kNormalizeThreadsPerBlock>>>(x.data, gain.data, scratch, dim, eps);
    rotate_kernel<<<dim3(x.rows, (dim / 2 + kNormalizeThreadsPerBlock - 1) / kNormalizeThreadsPerBlock), kNormalizeThreadsPerBlock>>>(
        scratch, cos_tab, sin_tab, dim);
    const int copy_blocks = static_cast<int>((count + kCopyThreadsPerBlock - 1) / kCopyThreadsPerBlock);
    copy_kernel<<<copy_blocks, kCopyThreadsPerBlock>>>(x.data, scratch, count);
    check(cudaGetLastError(), "unfused_rms_norm_rope launch");
}
