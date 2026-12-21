// SPDX-License-Identifier: Apache-2.0
//
// Embedded snippet prepended to Q8 code computes (and reusable by sibling OP-*-Q8 kernels): clear a Dest tile and
// apply one K tile's row-0 scale (FP32, already widened exactly) to its partial and accumulate in FP32 Dest.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/sfpu_binary_bcast.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"
#endif

namespace ttiom::ops::q8_code_matmul_kernel_detail {

#ifdef TRISC_MATH
inline void zero_dst_tile_() {
#pragma GCC unroll 32
    for (int s = 0; s < 32; ++s) {
        sfpi::dst_reg[s] = 0.0f;
    }
}
#endif

// Sets every element of Dest tile `dst` to +0.0f.
ALWI void clear_dst_tile(std::uint32_t dst) {
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(zero_dst_tile_, dst, VectorMode::None)));
}

// dst_acc += dst_partial * row0(dst_scale), in FP32 Dest (the scale row vector sits in row 0 of dst_scale).
ALWI void apply_scale_accumulate(std::uint32_t dst_acc, std::uint32_t dst_partial, std::uint32_t dst_scale) {
    sfpu_bcast_row_init();
    sfpu_mul_bcast_row(dst_partial, dst_scale);
    add_binary_tile_init();
    add_binary_tile(dst_acc, dst_partial, dst_acc);
}

}  // namespace ttiom::ops::q8_code_matmul_kernel_detail
