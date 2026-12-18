// End-to-end: every variant on device vs the double-precision CPU oracle.
// Covers both head widths, both sides of the half-split pair, odd/zero
// positions, all-negative and all-zero rows, non-default eps, and repeated
// calls (so the shared rope table's cache is exercised).
//
// Exit 0 = every check passed; each failure prints and returns 1.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "fused.h"
#include "kernels.h"

namespace {

using Fn = void (*)(Tensor, Tensor, std::int64_t, float);

// Same contract, computed on the CPU in double; the oracle for every variant.
std::vector<float> reference(const std::vector<float>& x, const std::vector<float>& gain, int dim,
                             std::int64_t position, float eps) {
    const std::size_t rows = x.size() / static_cast<std::size_t>(dim);
    const std::size_t width = static_cast<std::size_t>(dim);
    std::vector<float> out = x;
    for (std::size_t row = 0; row < rows; ++row) {
        const float* row_in = x.data() + row * width;
        float* row_out = out.data() + row * width;
        double sumsq = 0.0;
        for (std::size_t ch = 0; ch < width; ++ch) {
            sumsq += static_cast<double>(row_in[ch]) * static_cast<double>(row_in[ch]);
        }
        const double scale =
            1.0 / std::sqrt(sumsq / static_cast<double>(dim) + static_cast<double>(eps));
        for (std::size_t low = 0; low < width / 2; ++low) {
            const double angle = static_cast<double>(position) *
                                 std::pow(10000.0, -2.0 * static_cast<double>(low) / dim);
            const double a =
                static_cast<double>(row_in[low]) * scale * static_cast<double>(gain[low]);
            const double b = static_cast<double>(row_in[low + width / 2]) * scale *
                             static_cast<double>(gain[low + width / 2]);
            // The rotation is a pure rotation: a blocking bug that writes the wrong
            // pair would still conserve this magnitude but shift channels, so the
            // per-channel comparison below is the real check; this is a sanity net.
            row_out[low] = static_cast<float>(a * std::cos(angle) - b * std::sin(angle));
            row_out[low + width / 2] = static_cast<float>(a * std::sin(angle) + b * std::cos(angle));
        }
    }
    return out;
}

float max_abs_diff(const std::vector<float>& got, const std::vector<float>& want) {
    float worst = 0.0F;
    for (std::size_t i = 0; i < got.size(); ++i) {
        worst = std::fmax(worst, std::fabs(got[i] - want[i]));
    }
    return worst;
}

struct Case {
    const char* name;
    int rows;
    int dim;
    std::int64_t position;
    float eps;
    int pattern; // 0 ramp, 1 negatives, 2 zeros, 3 random-ish, 4 all equal
};

std::vector<float> make_input(const Case& c) {
    std::vector<float> x(static_cast<std::size_t>(c.rows) * static_cast<std::size_t>(c.dim));
    std::uint32_t state = 12345U;
    for (std::size_t i = 0; i < x.size(); ++i) {
        switch (c.pattern) {
        case 0:
            x[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 8.0F;
            break;
        case 1:
            x[i] = -0.5F - static_cast<float>(i % 5) / 4.0F;
            break;
        case 2:
            x[i] = 0.0F;
            break;
        case 3:
            state = state * 1664525U + 1013904223U;
            x[i] = (static_cast<float>(state >> 8) / 16777216.0F) * 2.0F - 1.0F;
            break;
        default:
            x[i] = 0.125F;
            break;
        }
    }
    return x;
}

int run_variant_on_device(const char* name, Fn fn, const Case& c, float tol) {
    const std::vector<float> x = make_input(c);
    std::vector<float> gain(static_cast<std::size_t>(c.dim));
    for (int ch = 0; ch < c.dim; ++ch) {
        gain[static_cast<std::size_t>(ch)] = 1.0F + 0.01F * static_cast<float>(ch);
    }
    const std::vector<float> want = reference(x, gain, c.dim, c.position, c.eps);
    const std::size_t bytes = x.size() * sizeof(float);

    float* dev_x = nullptr;
    float* dev_gain = nullptr;
    std::vector<float> got(x.size());
    float worst = 0.0F;
    try {
        check(cudaMalloc(&dev_x, bytes), "cudaMalloc x");
        check(cudaMalloc(&dev_gain, gain.size() * sizeof(float)), "cudaMalloc gain");
        // Two back-to-back calls: a variant that mutates state (the unfused
        // scratch, the table cache) must give the same answer on the second.
        for (int pass = 0; pass < 2; ++pass) {
            check(cudaMemcpy(dev_x, x.data(), bytes, cudaMemcpyHostToDevice), "upload x");
            check(cudaMemcpy(dev_gain, gain.data(), gain.size() * sizeof(float),
                             cudaMemcpyHostToDevice),
                  "upload gain");
            fn({dev_x, c.rows, c.dim}, {dev_gain, 1, c.dim}, c.position, c.eps);
            check(cudaDeviceSynchronize(), "sync");
            check(cudaMemcpy(got.data(), dev_x, bytes, cudaMemcpyDeviceToHost), "download");
            worst = std::fmax(worst, max_abs_diff(got, want));
        }
    } catch (const std::exception& e) {
        std::printf("FAIL %s/%s: %s\n", name, c.name, e.what());
        return 1;
    }
    check(cudaFree(dev_x), "cudaFree");
    check(cudaFree(dev_gain), "cudaFree");

    if (!(worst <= tol)) {
        std::printf("FAIL %s/%s: max |cuda - cpu| = %.3e > %.1e\n", name, c.name,
                    static_cast<double>(worst), static_cast<double>(tol));
        return 1;
    }
    std::printf("ok   %s/%s (max err %.2e)\n", name, c.name, static_cast<double>(worst));
    return 0;
}

} // namespace

int main() {
    const Case cases[] = {
        {"dim128 ramp pos3", 4, 128, 3, 1e-6F, 0},
        {"dim128 one row", 1, 128, 0, 1e-6F, 0},
        {"dim128 negatives", 3, 128, 7, 1e-6F, 1},
        {"dim128 zeros", 2, 128, 5, 1e-6F, 2},
        {"dim128 random", 7, 128, 99, 1e-6F, 3},
        {"dim128 rows not multiple of block", 5, 128, 1, 1e-6F, 3},
        {"dim64 ramp pos3", 4, 64, 3, 1e-6F, 0},
        {"dim64 odd row count", 3, 64, 11, 1e-6F, 0},
        {"dim64 negatives", 2, 64, 0, 1e-6F, 1},
        {"dim64 equal values", 4, 64, 21, 1e-6F, 4},
        {"dim128 large eps", 2, 128, 3, 0.5F, 3},
        {"dim128 large position", 2, 128, 4096, 1e-6F, 3},
    };

    int failures = 0;
    for (const Case& c : cases) {
        failures += run_variant_on_device("fused", fused_rms_norm_rope, c, 1e-4F);
        failures += run_variant_on_device("naive", naive_rms_norm_rope, c, 1e-4F);
        failures += run_variant_on_device("unfused", unfused_rms_norm_rope, c, 1e-4F);
        failures += run_variant_on_device("persistent", persistent_rms_norm_rope, c, 1e-4F);
    }
    // Unsupported head width must be rejected, not silently computed.
    {
        float dummy = 0.0F;
        bool threw = false;
        try {
            fused_rms_norm_rope({&dummy, 1, 32}, {&dummy, 1, 32}, 0, 1e-6F);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (!threw) {
            std::printf("FAIL fused rejects head_dim 32: no exception\n");
            ++failures;
        } else {
            std::printf("ok   fused rejects head_dim 32\n");
        }
    }
    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all variant checks passed\n");
    return 0;
}
