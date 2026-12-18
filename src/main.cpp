// Entry point. Runs each RMSNorm + RoPE variant on the same input and diffs it
// against the CPU oracle. Exit 0 means every variant is within tolerance.
//
//   ./fusedrope_demo naive unfused fused persistent   (no arguments: all of them)

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <cuda_runtime.h>

#include "fused.h"
#include "kernels.h"

namespace {

// Plain-loop version of the contract all variants share; the oracle.
void reference(float* x, const float* gain, int rows, int dim, std::int64_t pos, float eps) {
    const double position = static_cast<double>(pos);
    const double epsilon = static_cast<double>(eps);
    for (int row = 0; row < rows; ++row) {
        float* base = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(dim);
        double sumsq = 0.0;
        for (int ch = 0; ch < dim; ++ch) {
            sumsq += static_cast<double>(base[ch]) * static_cast<double>(base[ch]);
        }
        const double scale = 1.0 / std::sqrt(sumsq / static_cast<double>(dim) + epsilon);
        for (int low = 0; low < dim / 2; ++low) {
            const int high = low + dim / 2;
            const double angle =
                position * std::pow(10000.0, -2.0 * static_cast<double>(low) / static_cast<double>(dim));
            const double low_value =
                static_cast<double>(base[low]) * scale * static_cast<double>(gain[low]);
            const double high_value =
                static_cast<double>(base[high]) * scale * static_cast<double>(gain[high]);
            base[low] =
                static_cast<float>(low_value * std::cos(angle) - high_value * std::sin(angle));
            base[high] =
                static_cast<float>(low_value * std::sin(angle) + high_value * std::cos(angle));
        }
    }
}

using Snippet = void (*)(Tensor, Tensor, std::int64_t, float);

struct Variant {
    const char* name;
    Snippet run;
};

// Uploads the fixture, runs one snippet, downloads and compares. Returns exit code.
int run_variant(const Variant& variant, const float* input, const float* gain, const float* want,
                int rows, int dim) {
    const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim);
    float* dev_x = nullptr;
    float* dev_gain = nullptr;
    float* out = new float[count];
    check(cudaMalloc(&dev_x, count * sizeof(float)), "cudaMalloc x");
    check(cudaMalloc(&dev_gain, static_cast<std::size_t>(dim) * sizeof(float)), "cudaMalloc gain");
    // size_t sizes: an int byte count over 2 GiB wraps and copies 0 bytes with no error.
    check(cudaMemcpy(dev_x, input, count * sizeof(float), cudaMemcpyHostToDevice), "upload x");
    check(cudaMemcpy(dev_gain, gain, sizeof(float) * static_cast<std::size_t>(dim),
                     cudaMemcpyHostToDevice),
          "upload gain");

    variant.run({dev_x, rows, dim}, {dev_gain, 1, dim}, 3, 1e-6F);
    check(cudaMemcpy(out, dev_x, count * sizeof(float), cudaMemcpyDeviceToHost), "download");

    float worst = 0.0F;
    std::size_t worst_at = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const float dev = std::fabs(out[i] - want[i]);
        if (dev > worst) {
            worst = dev;
            worst_at = i;
        }
    }
    std::printf("%-8s worst at row %d ch %d: %.6f want %.6f; max |cuda - cpu| = %.3e\n",
                variant.name, static_cast<int>(worst_at / static_cast<std::size_t>(dim)),
                static_cast<int>(worst_at % static_cast<std::size_t>(dim)),
                static_cast<double>(out[worst_at]), static_cast<double>(want[worst_at]),
                static_cast<double>(worst));

    check(cudaFree(dev_x), "cudaFree x");
    check(cudaFree(dev_gain), "cudaFree gain");
    delete[] out;
    return worst < 1e-4F ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    constexpr int dim = 128;
    constexpr int rows = 4;
    float host[rows * dim];
    float want[rows * dim];
    float gain[dim];
    for (int ch = 0; ch < dim; ++ch) {
        gain[ch] = 1.0F + 0.01F * static_cast<float>(ch);
    }
    for (int i = 0; i < rows * dim; ++i) {
        host[i] = static_cast<float>(i % 17 - 8) / 8.0F;
    }
    std::memcpy(want, host, sizeof(host));
    reference(want, gain, rows, dim, 3, 1e-6F);

    const Variant variants[] = {
        {"naive", naive_rms_norm_rope},
        {"unfused", unfused_rms_norm_rope},
    {"fused", fused_rms_norm_rope},
    {"persistent", persistent_rms_norm_rope},
    };

    int status = 0;
    for (const Variant& variant : variants) {
        bool selected = argc < 2;
        for (int i = 1; i < argc; ++i) {
            selected = selected || std::strcmp(argv[i], variant.name) == 0;
        }
        if (selected) {
            status |= run_variant(variant, host, gain, want, rows, dim);
        }
    }
    return status;
}
