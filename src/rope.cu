// The cos/sin table every rotation in this project reads. The fused kernel is
// not the only caller: the naive and unfused variants rotate too.
//
//   angle(ch) = position * 10000^(-2*ch/dim)  for ch in [0, dim), dim <= 128.
//
// Built on the host once per distinct (position, dim) and uploaded once; reused
// until another pair asks. The tables live on device, so it is a .cu and shares
// the CUDA target's runtime.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "kernels.h"

namespace {

constexpr int kMaxHeadDim = 128;

// Host-side error check: cudaGetErrorString has no device form, so this stays
// a plain host function rather than an inline one shared with kernels.
void checkLaunch(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
        std::exit(EXIT_FAILURE);
    }
}

float* g_cos = nullptr;
float* g_sin = nullptr;
int g_capacity = 0;
std::int64_t g_position = 0;
int g_dim = 0;

void upload_tables(std::int64_t position, int dim) {
    if (dim > g_capacity) {
        checkLaunch(cudaFree(g_cos), "cudaFree cos");
        checkLaunch(cudaFree(g_sin), "cudaFree sin");
        const std::size_t bytes = static_cast<std::size_t>(kMaxHeadDim) * sizeof(float);
        checkLaunch(cudaMalloc(&g_cos, bytes), "cudaMalloc cos");
        checkLaunch(cudaMalloc(&g_sin, bytes), "cudaMalloc sin");
        g_capacity = kMaxHeadDim;
    }

    float cos_host[kMaxHeadDim];
    float sin_host[kMaxHeadDim];
    for (int ch = 0; ch < dim; ++ch) {
        const double angle =
            static_cast<double>(position) * std::pow(10000.0, -2.0 * static_cast<double>(ch) / dim);
        cos_host[ch] = static_cast<float>(std::cos(angle));
        sin_host[ch] = static_cast<float>(std::sin(angle));
    }
    const std::size_t bytes = static_cast<std::size_t>(dim) * sizeof(float);
    checkLaunch(cudaMemcpy(g_cos, cos_host, bytes, cudaMemcpyHostToDevice), "upload cos");
    checkLaunch(cudaMemcpy(g_sin, sin_host, bytes, cudaMemcpyHostToDevice), "upload sin");
    g_position = position;
    g_dim = dim;
}

} // namespace

void rope_tables(std::int64_t position, int dim, const float** cos_tab, const float** sin_tab) {
    if (cos_tab == nullptr || sin_tab == nullptr) {
        throw std::invalid_argument("rope_tables: null output");
    }
    if (dim <= 0 || dim > kMaxHeadDim) {
        throw std::invalid_argument("rope_tables: dim must be 1.." + std::to_string(kMaxHeadDim));
    }
    if (g_capacity == 0 || position != g_position || dim != g_dim) {
        upload_tables(position, dim);
    }
    *cos_tab = g_cos;
    *sin_tab = g_sin;
}
