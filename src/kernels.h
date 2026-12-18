// Interface of every RMSNorm + RoPE variant. Same contract for all of them
// (written out in src/fused.cu): out[row][ch] is x[row][ch] normalised
// by rsqrt(mean(x[row]^2) + eps) * gain[ch], then rotated against its half-split
// partner ch + dim/2 at `position`. They differ only in how much HBM they touch,
// so fusedrope_demo diffs them all against one CPU oracle.

#pragma once

#include <cstdint>

#include "fused.h"

// src/fused.cu: one warp per row, in registers; x read once and written once.
void fused_rms_norm_rope(Tensor input, Tensor gain, std::int64_t position, float eps);

// src/tutorial.cu: the cos/sin table at `position` for a head of `dim`, built
// once and reused until another (position, dim) asks. Served to every rotation.
void rope_tables(std::int64_t position, int dim, const float** cos_tab, const float** sin_tab);

// src/naive.cu: one thread per channel, rescanning the row for sum(x^2), then a
// separate rotation. The slow, obviously-correct one.
void naive_rms_norm_rope(Tensor input, Tensor gain, std::int64_t position, float eps);

// src/unfused.cu: norm to an HBM scratch, then rotate from it. The "before"
// baseline for the fused kernel's byte count.
void unfused_rms_norm_rope(Tensor input, Tensor gain, std::int64_t position, float eps);

// src/persistent.cu: one block per SM, tables staged once, grid-strided rows.
void persistent_rms_norm_rope(Tensor input, Tensor gain, std::int64_t position, float eps);
