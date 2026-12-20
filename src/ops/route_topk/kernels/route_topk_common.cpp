// SPDX-License-Identifier: Apache-2.0
//
// Shared exact top-8 routing helper for route_topk (prepended to route_topk.cpp and route_topk_multi.cpp).
// Bitwise parity with src/dense/routing.cpp:route_range:
// - canonicalize -0.0f -> +0.0f, strict '>' over ascending expert IDs 0..255 (lower ID wins ties),
// - sequential FP32 sum in descending pick order (__addsf3),
// - exact IEEE-754 division p_j / (sum + 1e-20f) (__divsf3),
// - slot translation via slot_map[layer] and 64 B picks_out record packing.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

extern "C" float __addsf3(float a, float b);
extern "C" float __divsf3(float a, float b);

namespace {

FORCE_INLINE float bits_to_f32(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

FORCE_INLINE uint32_t f32_to_bits(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    return u;
}

FORCE_INLINE void route_top8_row(
    uint32_t probs_l1, uint32_t smap_l1, uint32_t picks_l1, uint16_t (&top_slot)[8], uint32_t (&w_bits)[8]) {
    const auto* probs_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(probs_l1);
    uint32_t top_bits[8];
    uint16_t top_id[8];
    for (uint32_t i = 0U; i < 8U; ++i) {
        uint32_t b = probs_ptr[i];
        if (b == 0x80000000U) {
            b = 0U;
        }
        uint32_t pos = i;
        while (pos > 0U && b > top_bits[pos - 1U]) {
            top_bits[pos] = top_bits[pos - 1U];
            top_id[pos] = top_id[pos - 1U];
            --pos;
        }
        top_bits[pos] = b;
        top_id[pos] = static_cast<uint16_t>(i);
    }
    uint32_t thresh = top_bits[7];
    for (uint32_t i = 8U; i < 256U; ++i) {
        uint32_t b = probs_ptr[i];
        if (b == 0x80000000U) {
            b = 0U;
        }
        if (b > thresh) {
            uint32_t pos = 7U;
            while (pos > 0U && b > top_bits[pos - 1U]) {
                top_bits[pos] = top_bits[pos - 1U];
                top_id[pos] = top_id[pos - 1U];
                --pos;
            }
            top_bits[pos] = b;
            top_id[pos] = static_cast<uint16_t>(i);
            thresh = top_bits[7];
        }
    }

    // Sequential FP32 sum in descending pick order and exact IEEE-754 division.
    float sum = 0.0F;
    for (uint32_t j = 0U; j < 8U; ++j) {
        sum = __addsf3(sum, bits_to_f32(top_bits[j]));
    }
    const float denom = __addsf3(sum, 1.0e-20F);
    for (uint32_t j = 0U; j < 8U; ++j) {
        w_bits[j] = f32_to_bits(__divsf3(bits_to_f32(top_bits[j]), denom));
    }

    // Translate expert IDs through slot_map[layer] and pack 64 B picks_out record.
    const auto* smap_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(smap_l1);
    for (uint32_t j = 0U; j < 8U; ++j) {
        top_slot[j] = smap_ptr[top_id[j]];
    }

    auto* picks_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(picks_l1);
    for (uint32_t j = 0U; j < 4U; ++j) {
        picks_ptr[j] = static_cast<uint32_t>(top_id[2U * j]) | (static_cast<uint32_t>(top_id[2U * j + 1U]) << 16U);
        picks_ptr[4U + j] =
            static_cast<uint32_t>(top_slot[2U * j]) | (static_cast<uint32_t>(top_slot[2U * j + 1U]) << 16U);
    }
    for (uint32_t j = 0U; j < 8U; ++j) {
        picks_ptr[8U + j] = w_bits[j];
    }
}

}  // namespace
