// SPDX-License-Identifier: Apache-2.0
//
// ttiom gr_write_norm: TRISC compute, FP32 DST, every input CB unpacked straight to FP32 DST.
//   Phase 0 (HAS_WRITE): r'_s = post_s * y + r_s (with optional FFN combine y = fp32(bf16(routed + shared_y)) in DST),
//                        packed to cb_rprime (4 tiles).
//   Phase 1 (HAS_NORM):  sum_squares over the 4 tiles in ascending k, row-reduced (exact block_norm tree, or band-0
//                        fast path when 1 <= M_live <= 4), packed to cb_part.
//   Reduce (reducer):    16 partials added in ascending c = 0..15, * fp32(1/2048), + eps, rsqrt, packed to cb_s.
//   Phase 2 (HAS_NORM):  r'_s * inv_rms (col broadcast) * (zero_centred ? 1 + w : w) (row broadcast), packed to cb_xn.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t CB_RES = get_compile_time_arg_val(0);
constexpr uint32_t CB_Y = get_compile_time_arg_val(1);
constexpr uint32_t CB_SHARED = get_compile_time_arg_val(2);
constexpr uint32_t CB_POST = get_compile_time_arg_val(3);
constexpr uint32_t CB_W = get_compile_time_arg_val(4);
constexpr uint32_t CB_RPRIME = get_compile_time_arg_val(5);
constexpr uint32_t CB_PART = get_compile_time_arg_val(6);
constexpr uint32_t CB_RECV = get_compile_time_arg_val(7);
constexpr uint32_t CB_S = get_compile_time_arg_val(8);
constexpr uint32_t CB_SCALE = get_compile_time_arg_val(9);
constexpr uint32_t CB_XN = get_compile_time_arg_val(10);
constexpr uint32_t CB_LIVE_SCRATCH = get_compile_time_arg_val(11);
constexpr bool HAS_WRITE = get_compile_time_arg_val(12) != 0;
constexpr bool HAS_NORM = get_compile_time_arg_val(13) != 0;
constexpr bool HAS_FFN_COMBINE = get_compile_time_arg_val(14) != 0;
constexpr bool ZERO_CENTRED = get_compile_time_arg_val(15) != 0;
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(16);
constexpr uint32_t INV_G_BITS = get_compile_time_arg_val(17);
constexpr bool HAS_LIVE_ROWS = get_compile_time_arg_val(18) != 0;
constexpr bool Y_IS_BF16 = get_compile_time_arg_val(19) != 0;
constexpr bool SHARED_IS_BF16 = get_compile_time_arg_val(20) != 0;

constexpr uint32_t TILES_PER_WORKER = 4;
constexpr uint32_t CHUNKS = 16;
constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);

#ifdef TRISC_MATH
namespace ttiom_gr_write_norm {

using sfpi::dst_reg;
using sfpi::vFloat;
using sfpi::vInt;

#ifndef TTIOM_ALLOW_HALF_LIVE
#define TTIOM_ALLOW_HALF_LIVE 1
#endif

#if TTIOM_ALLOW_HALF_LIVE
// Exact block_norm row_sum on rows 0..15 (Faces 0 and 1) into col 0.
[[gnu::noipa]] inline void row_sum_half_live() {
#pragma GCC unroll 4
    for (int g = 0; g < 8; g += 2) {
        const int left = g;
        const int right = 8 + g;
        vFloat s =
            (vFloat(dst_reg[left]) + vFloat(dst_reg[left + 1])) + (vFloat(dst_reg[right]) + vFloat(dst_reg[right + 1]));
        vFloat t = sfpi::subvec_shflror1(s);
        t = sfpi::subvec_shflror1(t);
        t = sfpi::subvec_shflror1(t);
        t = sfpi::subvec_shflror1(t);
        s = s + t;
        t = sfpi::subvec_shflror1(s);
        t = sfpi::subvec_shflror1(t);
        s = s + t;
        dst_reg[left] = s + sfpi::subvec_shflror1(s);
    }
}
#endif

// Exact block_norm row_sum: one FP32 tree for every row into col 0 of that row (all 32 rows).
[[gnu::noipa]] inline void row_sum_all() {
#pragma GCC unroll 2
    for (int pair = 0; pair < 32; pair += 16) {
#pragma GCC unroll 4
        for (int g = 0; g < 8; g += 2) {
            const int left = pair + g;
            const int right = pair + 8 + g;
            vFloat s = (vFloat(dst_reg[left]) + vFloat(dst_reg[left + 1])) +
                       (vFloat(dst_reg[right]) + vFloat(dst_reg[right + 1]));
            vFloat t = sfpi::subvec_shflror1(s);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            s = s + t;
            t = sfpi::subvec_shflror1(s);
            t = sfpi::subvec_shflror1(t);
            s = s + t;
            dst_reg[left] = s + sfpi::subvec_shflror1(s);
        }
    }
}

// Generic FP32 add: DST0 = DST0 + DST1 over `rows` SFPU vectors per face.
[[gnu::noipa]] inline void add_01(int rows) {
    for (int r = 0; r < rows; ++r) {
        dst_reg[0] = vFloat(dst_reg[0]) + vFloat(dst_reg[32]);
        dst_reg++;
    }
}

// Full-tile square: DST[dst] = DST[dst] * DST[dst] (used for full-tile sum_squares).
[[gnu::noipa]] inline void square_tile(int rows) {
    for (int r = 0; r < rows; ++r) {
        vFloat x = dst_reg[0];
        dst_reg[0] = x * x;
        dst_reg++;
    }
}

// Full-tile write: DST0 = (DST0 * DST1) + DST2, storing intermediate to prevent FMA fusion.
[[gnu::noipa]] inline void write_full(int rows) {
    for (int r = 0; r < rows; ++r) {
        dst_reg[0] = vFloat(dst_reg[0]) * vFloat(dst_reg[32]);
        dst_reg[0] = vFloat(dst_reg[0]) + vFloat(dst_reg[64]);
        dst_reg++;
    }
}

// Full-tile normalize: DST0 = (DST0 * DST1) * (ZERO_CENTRED ? (DST2 + 1.0f) : DST2).
template <bool ZC>
[[gnu::noipa]] inline void norm_full(int rows) {
    for (int r = 0; r < rows; ++r) {
        vFloat w = dst_reg[64];
        if constexpr (ZC) {
            w = w + vFloat(1.0f);
        }
        dst_reg[0] = vFloat(dst_reg[0]) * vFloat(dst_reg[32]);
        dst_reg[0] = vFloat(dst_reg[0]) * w;
        dst_reg++;
    }
}

// Non-unrolled rsqrt over `rows` SFPU vectors so full-tile and band-0 share one binary implementation.
[[gnu::noipa]] inline void rsqrt_rows(int rows) {
    for (int r = 0; r < rows; ++r) {
        ckernel::sfpu::calculate_rsqrt<APPROX, 1, DST_ACCUM_MODE, false>();
    }
}

// Non-unrolled FP32->BF16 typecast over `pairs` 2-vector groups so full-tile and band-0 share one implementation.
[[gnu::noipa]] inline void typecast_f32_bf16_pairs(int pairs) {
    for (int p = 0; p < pairs; ++p) {
        ckernel::sfpu::calculate_typecast_fp32_to_fp16b<APPROX, 2>();
    }
}

// Scale by inv_g then add eps (storing intermediate to prevent FMA fusion, matching mul_unary + add_unary).
[[gnu::noipa]] inline void mul_inv_g_add_eps(int rows) {
    union {
        uint32_t u;
        float f;
    } inv_g_c{INV_G_BITS}, eps_c{EPS_BITS};
    const vFloat inv_g = inv_g_c.f;
    const vFloat eps = eps_c.f;
    for (int r = 0; r < rows; ++r) {
        dst_reg[0] = vFloat(dst_reg[0]) * inv_g;
        dst_reg[0] = vFloat(dst_reg[0]) + eps;
        dst_reg++;
    }
}

// Band-0 (rows 0..3) write: DST0 = (DST0 * DST1) + DST2, storing intermediate to prevent FMA fusion.
[[gnu::noipa]] inline void write_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = vFloat(dst_reg[r]) * vFloat(dst_reg[32 + r]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = vFloat(dst_reg[r]) + vFloat(dst_reg[64 + r]);
    }
}

// Band-0 (rows 0..3) sum of squares of DST0..3 in ascending k order, then row_sum into col 0.
[[gnu::noipa]] inline void sum_squares_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat t0 = dst_reg[r];
        vFloat t1 = dst_reg[32 + r];
        vFloat t2 = dst_reg[64 + r];
        vFloat t3 = dst_reg[96 + r];
        dst_reg[r] = t0 * t0;
        dst_reg[32 + r] = t1 * t1;
        dst_reg[64 + r] = t2 * t2;
        dst_reg[96 + r] = t3 * t3;
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat acc = vFloat(dst_reg[r]) + vFloat(dst_reg[32 + r]);
        acc = acc + vFloat(dst_reg[64 + r]);
        dst_reg[r] = acc + vFloat(dst_reg[96 + r]);
    }
    vFloat s = (vFloat(dst_reg[0]) + vFloat(dst_reg[1])) + (vFloat(dst_reg[8]) + vFloat(dst_reg[9]));
    vFloat t = sfpi::subvec_shflror1(s);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    s = s + t;
    t = sfpi::subvec_shflror1(s);
    t = sfpi::subvec_shflror1(t);
    s = s + t;
    dst_reg[0] = s + sfpi::subvec_shflror1(s);
}

// Band-0 (rows 0..3, col 0) reducer batch add: DST0 += DST1 (+ DST2 (+ DST3)) in ascending order.
[[gnu::noipa]] inline void reduce_add_live4_batch(int batch) {
    vFloat acc = dst_reg[0];
    if (batch >= 1) {
        acc = acc + vFloat(dst_reg[32]);
    }
    if (batch >= 2) {
        acc = acc + vFloat(dst_reg[64]);
    }
    if (batch >= 3) {
        acc = acc + vFloat(dst_reg[96]);
    }
    dst_reg[0] = acc;
}

// Band-0 (rows 0..3) normalize: DST0 = (DST0 * DST1) * (ZERO_CENTRED ? (DST2 + 1.0f) : DST2).
// DST1 (scale) and DST2 (w) are pre-replicated across all 32 cols of rows 0..m_live-1 by reader.cpp.
template <bool ZC>
[[gnu::noipa]] inline void norm_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        if constexpr (ZC) {
            dst_reg[64 + r] = vFloat(dst_reg[64 + r]) + vFloat(1.0f);
        }
        dst_reg[r] = vFloat(dst_reg[r]) * vFloat(dst_reg[32 + r]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = vFloat(dst_reg[r]) * vFloat(dst_reg[64 + r]);
    }
}

}  // namespace ttiom_gr_write_norm
#endif

namespace {

uint32_t srca_cb = CB_RES;
bool srca_is_bf16 = false;

[[gnu::noipa]] void do_copy_init(uint32_t cb) { copy_init(cb); }

[[gnu::noipa]] void do_reconfig_and_copy_init(uint32_t old_cb, uint32_t new_cb) {
    reconfig_data_format_srca(old_cb, new_cb);
    do_copy_init(new_cb);
}

[[gnu::noipa]] void do_copy_tile(uint32_t cb, uint32_t tile, uint32_t dst) { copy_tile(cb, tile, dst); }

[[gnu::noipa]] void do_pack_tile(uint32_t dst, uint32_t cb) { pack_tile(dst, cb); }

inline void copy_fp32(uint32_t cb, uint32_t tile, uint32_t dst) {
    if constexpr (Y_IS_BF16 || SHARED_IS_BF16) {
        if (srca_is_bf16) {
            do_reconfig_and_copy_init(srca_cb, cb);
            srca_cb = cb;
            srca_is_bf16 = false;
        }
    }
    do_copy_tile(cb, tile, dst);
}

template <bool IS_BF16>
inline void copy_maybe_bf16(uint32_t cb, uint32_t tile, uint32_t dst) {
    if constexpr (IS_BF16) {
        if (!srca_is_bf16) {
            do_reconfig_and_copy_init(srca_cb, cb);
            srca_cb = cb;
            srca_is_bf16 = true;
        }
        do_copy_tile(cb, tile, dst);
    } else {
        copy_fp32(cb, tile, dst);
    }
}

inline void write_residual(bool live_fast, bool half_live) {
    DeviceZoneScopedN("gwn_c_write");
    CircularBuffer res(CB_RES);
    CircularBuffer ys(CB_Y);
    CircularBuffer post(CB_POST);
    CircularBuffer rprime(CB_RPRIME);

    post.wait_front(1);
    ys.wait_front(TILES_PER_WORKER);
    if constexpr (HAS_FFN_COMBINE) {
        cb_wait_front(CB_SHARED, TILES_PER_WORKER);
    }
    res.wait_front(TILES_PER_WORKER);

    const auto vmode = half_live ? VectorMode::R : VectorMode::RC;
    const int add_rows = live_fast ? 2 : 8;
    const int tc_pairs = live_fast ? 1 : 4;
    for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
        rprime.reserve_back(1);
        tile_regs_acquire();
        copy_maybe_bf16<Y_IS_BF16>(CB_Y, k, 0);
        if constexpr (HAS_FFN_COMBINE) {
            copy_maybe_bf16<SHARED_IS_BF16>(CB_SHARED, k, 1);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::add_01, 0, vmode, add_rows)));
            typecast_tile_init<f32, bf16>();
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_gr_write_norm::typecast_f32_bf16_pairs, 0, vmode, tc_pairs)));
        }
        copy_fp32(CB_POST, 0, 1);
        copy_fp32(CB_RES, k, 2);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        if (live_fast) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::write_live4, 0, VectorMode::None)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::write_full, 0, vmode, 8)));
        }
        tile_regs_commit();
        tile_regs_wait();
        do_pack_tile(0, CB_RPRIME);
        tile_regs_release();
        rprime.push_back(1);
    }

    res.pop_front(TILES_PER_WORKER);
    ys.pop_front(TILES_PER_WORKER);
    post.pop_front(1);
    if constexpr (HAS_FFN_COMBINE) {
        cb_pop_front(CB_SHARED, TILES_PER_WORKER);
    }
}

template <uint32_t CB_SRC>
inline void sum_squares(bool live_fast, bool half_live) {
    DeviceZoneScopedN("gwn_c_sum_sq");
    CircularBuffer src(CB_SRC);
    CircularBuffer part(CB_PART);

    src.wait_front(TILES_PER_WORKER);
    part.reserve_back(1);
    tile_regs_acquire();
    if (live_fast) {
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            copy_fp32(CB_SRC, k, k);
        }
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::sum_squares_live4, 0, VectorMode::None)));
    } else {
        const auto vmode = half_live ? VectorMode::R : VectorMode::RC;
        copy_fp32(CB_SRC, 0, 0);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::square_tile, 0, vmode, 8)));
        for (uint32_t k = 1; k < TILES_PER_WORKER; ++k) {
            copy_fp32(CB_SRC, k, 1);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::square_tile, 1, vmode, 8)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::add_01, 0, vmode, 8)));
        }
#if TTIOM_ALLOW_HALF_LIVE
        if (half_live) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::row_sum_half_live, 0, VectorMode::None)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::row_sum_all, 0, VectorMode::None)));
        }
#else
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::row_sum_all, 0, VectorMode::None)));
#endif
    }
    tile_regs_commit();
    tile_regs_wait();
    do_pack_tile(0, CB_PART);
    tile_regs_release();
    part.push_back(1);
}

inline void reduce(bool live_fast, bool half_live) {
    DeviceZoneScopedN("gwn_c_reduce");
    CircularBuffer recv(CB_RECV);
    CircularBuffer s(CB_S);

    recv.wait_front(CHUNKS);
    s.reserve_back(1);
    tile_regs_acquire();
    if (live_fast) {
        copy_fp32(CB_RECV, 0, 0);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        uint32_t c = 1;
        while (c < CHUNKS) {
            const uint32_t batch = (CHUNKS - c >= 3U) ? 3U : (CHUNKS - c);
            for (uint32_t j = 0; j < batch; ++j) {
                do_copy_tile(CB_RECV, c + j, 1 + j);
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_gr_write_norm::reduce_add_live4_batch, 0, VectorMode::None, static_cast<int>(batch))));
            c += batch;
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::mul_inv_g_add_eps, 0, VectorMode::None, 1)));
        rsqrt_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::rsqrt_rows, 0, VectorMode::None, 1)));
    } else {
        const auto vmode = half_live ? VectorMode::R : VectorMode::RC;
        copy_fp32(CB_RECV, 0, 0);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        for (uint32_t c = 1; c < CHUNKS; ++c) {
            do_copy_tile(CB_RECV, c, 1);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::add_01, 0, vmode, 8)));
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::mul_inv_g_add_eps, 0, vmode, 8)));
        rsqrt_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::rsqrt_rows, 0, vmode, 8)));
    }
    tile_regs_commit();
    tile_regs_wait();
    do_pack_tile(0, CB_S);
    tile_regs_release();
    s.push_back(1);
    recv.pop_front(CHUNKS);
}

template <uint32_t CB_SRC>
inline void normalize(bool live_fast, bool half_live) {
    DeviceZoneScopedN("gwn_c_norm");
    CircularBuffer src(CB_SRC);
    CircularBuffer ws(CB_W);
    CircularBuffer scales(CB_SCALE);
    CircularBuffer xn(CB_XN);

    scales.wait_front(1);
    ws.wait_front(TILES_PER_WORKER);
    const auto vmode = half_live ? VectorMode::R : VectorMode::RC;
    for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
        xn.reserve_back(1);
        tile_regs_acquire();
        copy_fp32(CB_SRC, k, 0);
        do_copy_tile(CB_SCALE, 0, 1);
        do_copy_tile(CB_W, k, 2);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        if (live_fast) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_gr_write_norm::norm_live4<ZERO_CENTRED>, 0, VectorMode::None)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::norm_full<ZERO_CENTRED>, 0, vmode, 8)));
        }
        tile_regs_commit();
        tile_regs_wait();
        do_pack_tile(0, CB_XN);
        tile_regs_release();
        xn.push_back(1);
    }
    ws.pop_front(TILES_PER_WORKER);
    scales.pop_front(1);
    src.pop_front(TILES_PER_WORKER);
}

}  // namespace

void kernel_main() {
    const uint32_t is_reducer = get_arg_val<uint32_t>(0);

    bool live_fast = false;
    bool half_live = false;
    if constexpr (HAS_LIVE_ROWS) {
        cb_wait_front(CB_LIVE_SCRATCH, 1);
        const uint32_t lr_addr = get_tile_address(CB_LIVE_SCRATCH, 0);
        const uint32_t m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lr_addr);
        cb_pop_front(CB_LIVE_SCRATCH, 1);
        live_fast = (m_live >= 1U && m_live <= 4U);
#if TTIOM_ALLOW_HALF_LIVE
        half_live = (m_live >= 1U && m_live <= 16U);
#else
        half_live = live_fast;
#endif
    }

    constexpr uint32_t first_out_cb = HAS_WRITE ? CB_RPRIME : CB_PART;
    compute_kernel_hw_startup(CB_RES, first_out_cb);
    do_copy_init(CB_RES);

    if constexpr (HAS_WRITE) {
        write_residual(live_fast, half_live);
    }

    if constexpr (HAS_NORM) {
        constexpr uint32_t CB_SRC = HAS_WRITE ? CB_RPRIME : CB_RES;
        sum_squares<CB_SRC>(live_fast, half_live);
        if (is_reducer != 0) {
            reduce(live_fast, half_live);
        }
        normalize<CB_SRC>(live_fast, half_live);
    }
}
