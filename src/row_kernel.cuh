// The per-row body both fused.cu and persistent.cu run, plus one shared loader
// and one shared float4 accessor. Device-only: no host code may include this.

#pragma once

#include <cuda_runtime.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxHeadDim = 128;
constexpr int kLanesPerHalfWarp = 16;
constexpr int kChannelsPerLane = kMaxHeadDim / kWarpSize; // one float4 per lane
constexpr int kLaneColumnStride = kWarpSize * kChannelsPerLane;
constexpr int kWarpsPerBlock = 4;
constexpr unsigned kAllLanes = 0xffffffffU;

// One 16-byte LDG/STG per lane. A plain float[4] loop lowered to 16 byte-wide
// LDG.E.U8 loads on sm_61, so its a vector access.
__device__ __forceinline__ void load4(const float* source, float values[4]) {
    const float4 packed = *reinterpret_cast<const float4*>(source);
    values[0] = packed.x;
    values[1] = packed.y;
    values[2] = packed.z;
    values[3] = packed.w;
}

__device__ __forceinline__ void store4(float* destination, const float values[4]) {
    *reinterpret_cast<float4*>(destination) = make_float4(values[0], values[1], values[2], values[3]);
}

// Loads the gain and both rotation tables into shared memory once per block.
// Every row reads all three, so per-lane global loads dominated the kernel until
// they were staged here. head_dim values each, one thread per value.
__device__ __forceinline__ void stage_shared(const float* gain, const float* cos_tab,
                                             const float* sin_tab, float shared_gain[],
                                             float shared_cos[], float shared_sin[], int head_dim) {
    if (threadIdx.x < head_dim) {
        shared_gain[threadIdx.x] = gain[threadIdx.x];
        shared_cos[threadIdx.x] = cos_tab[threadIdx.x];
        shared_sin[threadIdx.x] = sin_tab[threadIdx.x];
    }
    __syncthreads();
}

// Half-split RMSNorm + RoPE for one row, one float4 per lane. half_warps_per_row
// is 1 for head_dim 128 and 2 for 64; a half-warp's lanes hold the row's float4s,
// so the partner channel sits lanes_per_row/2 lanes away and the reduction stops
// one step short of crossing half-warps.
__device__ __forceinline__ void row_task(float* row, const float* shared_gain,
                                         const float* shared_cos, const float* shared_sin,
                                         int head_dim, int half_warps_per_row, float eps) {
    const int lanes_per_row = kWarpSize / half_warps_per_row;
    const int lane_in_row = (threadIdx.x & (kWarpSize - 1)) & (lanes_per_row - 1);
    const int channel = lane_in_row * 4;

    float values[4];
    load4(row + channel, values);
    float sum_sq = values[0] * values[0] + values[1] * values[1] + values[2] * values[2] +
                   values[3] * values[3];
#pragma unroll
    for (int offset = lanes_per_row / 2; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(kAllLanes, sum_sq, offset);
    }
    const float scale = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
    float gain_values[4];
    load4(shared_gain + channel, gain_values);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] *= scale * gain_values[i];
    }

    const bool high_side = lane_in_row >= lanes_per_row / 2;
    float partner[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        partner[i] = __shfl_xor_sync(kAllLanes, values[i], lanes_per_row / 2);
    }
    // The high lane's table entry is the pair's low channel, hence the shift.
    const int low_channel = high_side ? channel - head_dim / 2 : channel;
    float cos_values[4];
    float sin_values[4];
    load4(shared_cos + low_channel, cos_values);
    load4(shared_sin + low_channel, sin_values);
    float rotated[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float low = high_side ? partner[i] : values[i];
        const float high = high_side ? values[i] : partner[i];
        rotated[i] = high_side ? low * sin_values[i] + high * cos_values[i]
                               : low * cos_values[i] - high * sin_values[i];
    }
    store4(row + channel, rotated);
}

} // namespace
