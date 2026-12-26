// SPDX-License-Identifier: Apache-2.0

#pragma once

// AVX-512 multi-row host kernels for CardHostKernel (TTIOM_BFP4_B, TTIOM_BFP8_B, and FP32 SwiGLU).
// Only card_host_kernels.cpp is compiled with ttiom_host_mxfp4_isa: callers check
// missing_mxfp4_cpu_feature(cpu_features()) == nullptr before calling.
//
// Each row executes the same FMA reduction order regardless of n_rows, so outputs are batch-size invariant.

#include <cstddef>

namespace ttiom::host::detail::card {

// Evaluate 32 output rows [32*nt_idx .. 32*nt_idx+31] of W [N, K] stored as TTIOM_BFP4_B [nt, kt, 576] kn tiles
// for n_rows activation rows: out[r] receives 32 floats from xs[r] (K = kt * 32 floats).
void bfp4_kn_rows_dot(
    const std::byte* slice, int nt_idx, int kt, int n_rows, const float* const* xs, float* const* out);

// Evaluate 32 output rows [32*tr .. 32*tr+31] of W [N, K] stored as TTIOM_BFP8_B [rt, ct, 1088] nk tiles
// for n_rows activation rows: out[r] receives 32 floats from xs[r] (K = ct * 32 floats).
void bfp8_nk_rows_dot(const std::byte* slice, int tr, int ct, int n_rows, const float* const* xs, float* const* out);

// h = weight * (silu(g) * u) in FP32 for 32 values (AVX-512 Cody-Waite exp, ~1 ulp).
// When limit > 0: g = min(g, limit), u = clamp(u, -limit, limit).
void swiglu_block_fp32(const float* g, const float* u, float weight, float limit, float* h);

}  // namespace ttiom::host::detail::card
