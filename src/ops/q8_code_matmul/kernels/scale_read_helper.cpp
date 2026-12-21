// SPDX-License-Identifier: Apache-2.0
//
// Embedded snippet prepended to Q8 code readers (and reusable by sibling OP-*-Q8 kernels): exact binary16 -> FP32
// widening of one 64-byte scale strip into row 0 of an FP32 TT tile (face 0 row 0 and face 1 row 0).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace ttiom::ops::q8_code_matmul_kernel_detail {

// Exact binary16 -> binary32 bit widening: zero, subnormal (normalized, value = frac * 2^-24), normal, inf, NaN
// (payload shifted into bits 22..13 so every non-zero NaN payload stays non-zero) and sign preserved.
inline std::uint32_t widen_binary16_bits(std::uint32_t h) {
    const std::uint32_t sign = (h & 0x8000U) << 16U;
    const std::uint32_t exp = (h >> 10U) & 0x1FU;
    const std::uint32_t frac = h & 0x3FFU;
    if (exp == 0U) {
        if (frac == 0U) {
            return sign;
        }
        std::uint32_t msb = 0U;
        for (std::uint32_t t = frac; t > 1U; t >>= 1U) {
            ++msb;
        }
        const std::uint32_t biased = msb + 103U;
        const std::uint32_t mant = ((frac << (10U - msb)) & 0x3FFU) << 13U;
        return sign | (biased << 23U) | mant;
    }
    if (exp == 31U) {
        return sign | (0xFFU << 23U) | (frac << 13U);
    }
    return sign | ((exp + 112U) << 23U) | (frac << 13U);
}

// 32 little-endian binary16 words -> fp32 row 0 (elements 0..15 at word 0, 16..31 at word 256).
inline void widen_scale_strip(const volatile tt_l1_ptr std::uint16_t* raw, volatile tt_l1_ptr std::uint32_t* dst) {
    for (std::uint32_t i = 0; i < 16U; ++i) {
        dst[i] = widen_binary16_bits(raw[i]);
        dst[256U + i] = widen_binary16_bits(raw[16U + i]);
    }
}

}  // namespace ttiom::ops::q8_code_matmul_kernel_detail
