// Interface of the fused RMSNorm + RoPE kernel. The implementation is in
// src/fused.cu; the demo includes this header and the kernel file once.

#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

struct Tensor {
    float* data;
    int rows;
    int width;
};

inline void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

// Per-head RMSNorm (over each row, eps inside the root mean square) multiplied
// by gain, then the half-split (GPT-NeoX) RoPE rotation at `position`.
// In place, dim = 64 or 128. The math is written out in fused.cu's header.
void fused_rms_norm_rope(Tensor input, Tensor gain, std::int64_t position, float eps);
