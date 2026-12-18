// Unit tests for rope_tables: values, cache reuse, both widths, and the angle
// at positions 0 and 4096 (where the exponent is still well-conditioned in
// float). Prints and returns non-zero on the first failing check.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

#include <cuda_runtime.h>

#include "kernels.h"

namespace {

int failures = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

// Reads the device table back and compares each channel against the double value.
void check_table(int dim, std::int64_t position, float tol) {
    const float* cos_dev = nullptr;
    const float* sin_dev = nullptr;
    rope_tables(position, dim, &cos_dev, &sin_dev);
    expect(cos_dev != nullptr && sin_dev != nullptr, "rope_tables returns both pointers");

    float cos_host[128];
    float sin_host[128];
    check(cudaMemcpy(cos_host, cos_dev, static_cast<std::size_t>(dim) * sizeof(float),
                     cudaMemcpyDeviceToHost),
          "copy cos");
    check(cudaMemcpy(sin_host, sin_dev, static_cast<std::size_t>(dim) * sizeof(float),
                     cudaMemcpyDeviceToHost),
          "copy sin");

    float worst = 0.0F;
    for (int ch = 0; ch < dim; ++ch) {
        const double angle = static_cast<double>(position) *
                             std::pow(10000.0, -2.0 * static_cast<double>(ch) / dim);
        worst = std::fmax(worst, std::fabs(cos_host[ch] - static_cast<float>(std::cos(angle))));
        worst = std::fmax(worst, std::fabs(sin_host[ch] - static_cast<float>(std::sin(angle))));
    }
    std::printf("ok   table dim %d pos %lld (max err %.2e)\n", dim, static_cast<long long>(position),
                static_cast<double>(worst));
    expect(worst <= tol, "table values match double cos/sin");
}

} // namespace

int main() {
    // Position 0 is the identity rotation: every angle is 0, so cos = 1, sin = 0.
    {
        const float* c = nullptr;
        const float* s = nullptr;
        rope_tables(0, 128, &c, &s);
        float cos_host[128];
        float sin_host[128];
        check(cudaMemcpy(cos_host, c, sizeof(cos_host), cudaMemcpyDeviceToHost), "copy cos");
        check(cudaMemcpy(sin_host, s, sizeof(sin_host), cudaMemcpyDeviceToHost), "copy sin");
        bool exact = true;
        for (int ch = 0; ch < 128; ++ch) {
            exact = exact && cos_host[ch] == 1.0F && sin_host[ch] == 0.0F;
        }
        expect(exact, "position 0 is exactly cos=1, sin=0");
        std::printf("ok   position 0 identity\n");
    }

    check_table(128, 3, 1e-6F);
    check_table(64, 3, 1e-6F);
    check_table(128, 1, 1e-6F);
    check_table(64, 4096, 1e-5F);

    // Cache: the same (position, dim) must hand back the very same device pointers,
    // and a new pair must replace them (single resident pair, documented in rope.cu).
    {
        const float* c1 = nullptr;
        const float* s1 = nullptr;
        const float* c2 = nullptr;
        const float* s2 = nullptr;
        rope_tables(7, 128, &c1, &s1);
        rope_tables(7, 128, &c2, &s2);
        expect(c1 == c2 && s1 == s2, "same (position, dim) reuses the cached tables");

        // One resident pair: another position replaces it, and asking for the
        // first one again must rebuild the values rather than hand back stale ones.
        rope_tables(9, 128, &c2, &s2);
        float cos_host[128];
        const float* c3 = nullptr;
        const float* s3 = nullptr;
        rope_tables(7, 128, &c3, &s3);
        check(cudaMemcpy(cos_host, c3, sizeof(cos_host), cudaMemcpyDeviceToHost), "copy cos");
        const float expected = static_cast<float>(std::cos(7.0));
        expect(std::fabs(cos_host[0] - expected) <= 1e-6F, "evicted tables are rebuilt correctly");
        std::printf("ok   cache reuse\n");
    }

    // Rejections: the API contract, checked through the throwing path.
    {
        const float* c = nullptr;
        const float* s = nullptr;
        bool threw_null = false;
        try {
            rope_tables(0, 128, nullptr, &s);
        } catch (const std::exception&) {
            threw_null = true;
        }
        expect(threw_null, "null out-parameter is rejected");

        bool threw_dim = false;
        try {
            rope_tables(0, 0, &c, &s);
        } catch (const std::exception&) {
            threw_dim = true;
        }
        bool threw_dim_hi = false;
        try {
            rope_tables(0, 129, &c, &s);
        } catch (const std::exception&) {
            threw_dim_hi = true;
        }
        expect(threw_dim && threw_dim_hi, "dim outside 1..128 is rejected");
        std::printf("ok   argument validation\n");
    }

    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all rope tests passed\n");
    return 0;
}
