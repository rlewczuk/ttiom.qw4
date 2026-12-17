// SPDX-License-Identifier: Apache-2.0
// Shared FP32 top-k / argmax scan helpers for head_topk (prepended to writer.cpp and helper_scan.cpp).
// argmax_f32_greater follows tt-metal's argmax_float32_greater
// (ttnn/cpp/ttnn/operations/reduction/argmax/device/kernels/argmax_common.hpp:120-128, Apache-2.0).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kSkipRow = 0xFFFF'FFFFu;
constexpr uint32_t kInvalidId = 0xFFFF'FFFFu;
constexpr uint32_t kHeadRows = 32;
constexpr uint32_t kHelperThreshold = 8;
constexpr uint32_t kOutTileBytes = 4096;

FORCE_INLINE uint32_t ordered_f32_key(uint32_t u) {
    const uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x8000'0000u;
    return u ^ mask;
}

FORCE_INLINE uint32_t canonical_f32_key(uint32_t u, uint32_t raw_key) {
    return (u == 0x8000'0000u) ? 0x8000'0000u : raw_key;
}

FORCE_INLINE bool is_nonfinite_f32(uint32_t u) { return (u & 0x7F80'0000u) == 0x7F80'0000u; }

FORCE_INLINE bool is_nan_f32(uint32_t u) { return (u & 0x7F80'0000u) == 0x7F80'0000u && (u & 0x007F'FFFFu) != 0; }

FORCE_INLINE bool argmax_f32_greater(uint32_t a, uint32_t b) {
    const bool a_nan = is_nan_f32(a);
    const bool b_nan = is_nan_f32(b);
    if (a_nan || b_nan) {
        return a_nan && !b_nan;
    }
    if ((a & 0x7FFF'FFFFu) == 0 && (b & 0x7FFF'FFFFu) == 0) {
        return false;
    }
    return ordered_f32_key(a) > ordered_f32_key(b);
}

template <uint32_t TOPK>
__attribute__((noinline)) uint32_t
slow_insert(uint32_t* rec, uint32_t* row_keys, uint32_t u, uint32_t raw_key, uint32_t col, uint32_t cur_thresh) {
    const uint32_t top1_id = rec[1];
    if (top1_id == kInvalidId || argmax_f32_greater(u, rec[0])) {
        rec[0] = u;
        rec[1] = col;
    }

    if (is_nonfinite_f32(u)) {
        rec[2] = rec[2] + 1U;
        return cur_thresh;
    }

    const uint32_t ckey = canonical_f32_key(u, raw_key);
    const uint32_t cnt = rec[3];
    if (cnt == TOPK) {
        const uint32_t last_key = row_keys[TOPK - 1];
        if (ckey < last_key || (ckey == last_key && col >= rec[4 + 2 * (TOPK - 1) + 1])) {
            return cur_thresh;
        }
    }

    uint32_t pos = (cnt < TOPK) ? cnt : (TOPK - 1);
    const uint32_t new_cnt = (cnt < TOPK) ? (cnt + 1U) : TOPK;
    while (pos > 0) {
        const uint32_t pk = row_keys[pos - 1];
        const uint32_t pid = rec[4 + 2 * (pos - 1) + 1];
        if (pk > ckey || (pk == ckey && pid < col)) {
            break;
        }
        row_keys[pos] = pk;
        rec[4 + 2 * pos] = rec[4 + 2 * (pos - 1)];
        rec[4 + 2 * pos + 1] = pid;
        --pos;
    }
    row_keys[pos] = ckey;
    rec[4 + 2 * pos] = u;
    rec[4 + 2 * pos + 1] = col;
    rec[3] = new_cnt;

    if (new_cnt == TOPK) {
        return (row_keys[TOPK - 1] - 0x0080'0000u) + 1U;
    }
    return 0U;
}

template <uint32_t TOPK>
__attribute__((noinline)) uint32_t scan_face_partial(
    const uint32_t* p, uint32_t ncols, uint32_t col_base, uint32_t* rec, uint32_t* row_keys, uint32_t thresh) {
    for (uint32_t c = 0; c < ncols; ++c) {
        const uint32_t u = p[c];
        const uint32_t k = ordered_f32_key(u);
        if (__builtin_expect((k - 0x0080'0000u) >= thresh, 0)) {
            thresh = slow_insert<TOPK>(rec, row_keys, u, k, col_base + c, thresh);
        }
    }
    return thresh;
}

FORCE_INLINE uint32_t any_hit_nonneg_16(const uint32_t* p, int32_t s_thresh) {
    constexpr uint32_t kNegInfM1 = 0xFF7F'FFFFu;
    uint32_t any = 0;
    for (uint32_t c = 0; c < 16; c += 4) {
        const uint32_t u0 = p[c + 0], u1 = p[c + 1], u2 = p[c + 2], u3 = p[c + 3];
        any |= static_cast<uint32_t>(static_cast<int32_t>(u0) > s_thresh) | static_cast<uint32_t>(u0 > kNegInfM1);
        any |= static_cast<uint32_t>(static_cast<int32_t>(u1) > s_thresh) | static_cast<uint32_t>(u1 > kNegInfM1);
        any |= static_cast<uint32_t>(static_cast<int32_t>(u2) > s_thresh) | static_cast<uint32_t>(u2 > kNegInfM1);
        any |= static_cast<uint32_t>(static_cast<int32_t>(u3) > s_thresh) | static_cast<uint32_t>(u3 > kNegInfM1);
    }
    return any;
}

FORCE_INLINE uint32_t any_hit_general_16(const uint32_t* p, uint32_t thresh) {
    uint32_t any = 0;
    for (uint32_t c = 0; c < 16; c += 4) {
        const uint32_t u0 = p[c + 0], u1 = p[c + 1], u2 = p[c + 2], u3 = p[c + 3];
        const uint32_t k0 = ordered_f32_key(u0) - 0x0080'0000u;
        const uint32_t k1 = ordered_f32_key(u1) - 0x0080'0000u;
        const uint32_t k2 = ordered_f32_key(u2) - 0x0080'0000u;
        const uint32_t k3 = ordered_f32_key(u3) - 0x0080'0000u;
        any |= static_cast<uint32_t>(k0 >= thresh) | static_cast<uint32_t>(k1 >= thresh) |
               static_cast<uint32_t>(k2 >= thresh) | static_cast<uint32_t>(k3 >= thresh);
    }
    return any;
}

template <uint32_t TOPK, uint32_t VOCAB>
FORCE_INLINE void scan_tile_batch(
    uint32_t tile_l1,
    uint32_t tile_col_base,
    uint32_t n,
    uint32_t num_my,
    const uint32_t* my_row_off,
    uint32_t* const* my_rec,
    uint32_t* const* my_keys,
    uint32_t* my_thresh) {
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t tile_col = tile_col_base + j;
        const uint32_t col_base = tile_col * 32U;
        if (col_base >= VOCAB) {
            continue;
        }
        const uint32_t rem_cols = VOCAB - col_base;
        const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(tile_l1 + j * kOutTileBytes);
        if (__builtin_expect(rem_cols >= 32U, 1)) {
            for (uint32_t mi = 0; mi < num_my; ++mi) {
                const uint32_t* p0 = tile_u32 + my_row_off[mi];
                const uint32_t* p1 = p0 + 256U;
                uint32_t thresh = my_thresh[mi];
                if (__builtin_expect(thresh >= 0x7F80'0001u, 1)) {
                    const int32_t s_thresh = static_cast<int32_t>(thresh - 0x7F80'0001u);
                    if (__builtin_expect(any_hit_nonneg_16(p0, s_thresh) != 0, 0)) {
                        thresh = scan_face_partial<TOPK>(p0, 16U, col_base, my_rec[mi], my_keys[mi], thresh);
                    }
                    const int32_t s_thresh2 = static_cast<int32_t>(thresh - 0x7F80'0001u);
                    if (__builtin_expect(any_hit_nonneg_16(p1, s_thresh2) != 0, 0)) {
                        thresh = scan_face_partial<TOPK>(p1, 16U, col_base + 16U, my_rec[mi], my_keys[mi], thresh);
                    }
                } else {
                    if (thresh == 0U || any_hit_general_16(p0, thresh) != 0) {
                        thresh = scan_face_partial<TOPK>(p0, 16U, col_base, my_rec[mi], my_keys[mi], thresh);
                    }
                    if (thresh == 0U || any_hit_general_16(p1, thresh) != 0) {
                        thresh = scan_face_partial<TOPK>(p1, 16U, col_base + 16U, my_rec[mi], my_keys[mi], thresh);
                    }
                }
                my_thresh[mi] = thresh;
            }
        } else {
            const uint32_t f0_cols = rem_cols < 16U ? rem_cols : 16U;
            const uint32_t f1_cols = rem_cols > 16U ? (rem_cols - 16U) : 0U;
            for (uint32_t mi = 0; mi < num_my; ++mi) {
                const uint32_t* p0 = tile_u32 + my_row_off[mi];
                uint32_t thresh = my_thresh[mi];
                thresh = scan_face_partial<TOPK>(p0, f0_cols, col_base, my_rec[mi], my_keys[mi], thresh);
                if (f1_cols > 0) {
                    thresh =
                        scan_face_partial<TOPK>(p0 + 256U, f1_cols, col_base + 16U, my_rec[mi], my_keys[mi], thresh);
                }
                my_thresh[mi] = thresh;
            }
        }
    }
}

}  // namespace
