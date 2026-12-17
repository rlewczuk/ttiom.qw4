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
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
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

constexpr uint32_t TILES_PER_WORKER = 4;
constexpr uint32_t CHUNKS = 16;
constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);

#ifdef TRISC_MATH
namespace ttiom_gr_write_norm {

using sfpi::dst_reg;
using sfpi::vFloat;

// Exact block_norm row_sum: one FP32 tree for every row into col 0 of that row (all 32 rows).
inline void row_sum_all() {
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

// Band-0 (rows 0..3) helper: DST0 = DST0 + DST1 (exact IEEE FP32 add on rows 0..3).
inline void add_live4_01() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[r] = vFloat(dst_reg[r]) + vFloat(dst_reg[32 + r]);
    }
}

// Band-0 (rows 0..3) write: DST0 = (DST0 * DST1) + DST2, storing intermediate to prevent FMA fusion.
inline void write_live4() {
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
inline void sum_squares_live4() {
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
template <int BATCH>
inline void reduce_add_live4_batch() {
    vFloat acc = dst_reg[0];
    if constexpr (BATCH >= 1) {
        acc = acc + vFloat(dst_reg[32]);
    }
    if constexpr (BATCH >= 2) {
        acc = acc + vFloat(dst_reg[64]);
    }
    if constexpr (BATCH >= 3) {
        acc = acc + vFloat(dst_reg[96]);
    }
    dst_reg[0] = acc;
}

// Band-0 (rows 0..3) normalize: DST0 = (DST0 * DST1) * (ZERO_CENTRED ? (DST2 + 1.0f) : DST2).
// DST1 (scale) and DST2 (w) are pre-replicated across all 32 cols of rows 0..m_live-1 by reader.cpp.
template <bool ZC>
inline void norm_live4() {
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

uint32_t srca = CB_RES;

inline void copy(uint32_t cb, uint32_t tile, uint32_t dst) {
    if (srca != cb) {
        reconfig_data_format_srca(srca, cb);
        srca = cb;
    }
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

inline void write_residual(bool live_fast) {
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

    pack_reconfig_data_format(CB_RPRIME);
    if (live_fast) {
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            rprime.reserve_back(1);
            tile_regs_acquire();
            copy(CB_Y, k, 0);
            if constexpr (HAS_FFN_COMBINE) {
                copy(CB_SHARED, k, 1);
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::add_live4_01, 0, VectorMode::None)));
                typecast_tile_init<f32, bf16>();
                typecast_tile<f32, bf16>(0);
            }
            copy(CB_POST, 0, 1);
            copy(CB_RES, k, 2);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::write_live4, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_RPRIME);
            tile_regs_release();
            rprime.push_back(1);
        }
    } else {
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            rprime.reserve_back(1);
            tile_regs_acquire();
            copy(CB_Y, k, 0);
            if constexpr (HAS_FFN_COMBINE) {
                copy(CB_SHARED, k, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                typecast_tile_init<f32, bf16>();
                typecast_tile<f32, bf16>(0);
            }
            copy(CB_POST, 0, 1);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);
            copy(CB_RES, k, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_RPRIME);
            tile_regs_release();
            rprime.push_back(1);
        }
    }

    res.pop_front(TILES_PER_WORKER);
    ys.pop_front(TILES_PER_WORKER);
    post.pop_front(1);
    if constexpr (HAS_FFN_COMBINE) {
        cb_pop_front(CB_SHARED, TILES_PER_WORKER);
    }
}

template <uint32_t CB_SRC>
inline void sum_squares(bool live_fast) {
    DeviceZoneScopedN("gwn_c_sum_sq");
    CircularBuffer src(CB_SRC);
    CircularBuffer part(CB_PART);

    src.wait_front(TILES_PER_WORKER);
    part.reserve_back(1);
    pack_reconfig_data_format(CB_PART);
    tile_regs_acquire();
    if (live_fast) {
        if (srca != CB_SRC) {
            reconfig_data_format_srca(srca, CB_SRC);
            srca = CB_SRC;
        }
        copy_init(CB_SRC);
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            copy_tile(CB_SRC, k, k);
        }
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::sum_squares_live4, 0, VectorMode::None)));
    } else {
        copy(CB_SRC, 0, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 0);
        for (uint32_t k = 1; k < TILES_PER_WORKER; ++k) {
            copy(CB_SRC, k, 1);
            mul_binary_tile_init();
            mul_binary_tile(1, 1, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_write_norm::row_sum_all, 0, VectorMode::None)));
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_PART);
    tile_regs_release();
    part.push_back(1);
}

inline void reduce(bool live_fast) {
    DeviceZoneScopedN("gwn_c_reduce");
    CircularBuffer recv(CB_RECV);
    CircularBuffer s(CB_S);

    recv.wait_front(CHUNKS);
    s.reserve_back(1);
    pack_reconfig_data_format(CB_S);
    tile_regs_acquire();
    if (live_fast) {
        if (srca != CB_RECV) {
            reconfig_data_format_srca(srca, CB_RECV);
            srca = CB_RECV;
        }
        copy_init(CB_RECV);
        copy_tile(CB_RECV, 0, 0);
        uint32_t c = 1;
        while (c < CHUNKS) {
            const uint32_t batch = (CHUNKS - c >= 3U) ? 3U : (CHUNKS - c);
            if (c > 1) {
                copy_init(CB_RECV);
            }
            for (uint32_t j = 0; j < batch; ++j) {
                copy_tile(CB_RECV, c + j, 1 + j);
            }
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (batch == 3U) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_write_norm::reduce_add_live4_batch<3>, 0, VectorMode::None)));
            } else if (batch == 2U) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_write_norm::reduce_add_live4_batch<2>, 0, VectorMode::None)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_write_norm::reduce_add_live4_batch<1>, 0, VectorMode::None)));
            }
            c += batch;
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_G_BITS);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
    } else {
        copy(CB_RECV, 0, 0);
        for (uint32_t c = 1; c < CHUNKS; ++c) {
            copy(CB_RECV, c, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_G_BITS);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_S);
    tile_regs_release();
    s.push_back(1);
    recv.pop_front(CHUNKS);
}

template <uint32_t CB_SRC>
inline void normalize(bool live_fast) {
    DeviceZoneScopedN("gwn_c_norm");
    CircularBuffer src(CB_SRC);
    CircularBuffer ws(CB_W);
    CircularBuffer scales(CB_SCALE);
    CircularBuffer xn(CB_XN);

    scales.wait_front(1);
    ws.wait_front(TILES_PER_WORKER);
    pack_reconfig_data_format(CB_XN);
    if (live_fast) {
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            xn.reserve_back(1);
            tile_regs_acquire();
            copy(CB_SRC, k, 0);
            copy(CB_SCALE, 0, 1);
            copy(CB_W, k, 2);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_gr_write_norm::norm_live4<ZERO_CENTRED>, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_XN);
            tile_regs_release();
            xn.push_back(1);
        }
    } else {
        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
            xn.reserve_back(1);
            tile_regs_acquire();
            copy(CB_SRC, k, 0);
            copy(CB_SCALE, 0, 1);
            copy(CB_W, k, 2);
            if constexpr (ZERO_CENTRED) {
                binop_with_scalar_tile_init();
                add_unary_tile(2, 0x3F800000U);  // 1.0f
            }
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);
            sfpu_mul_bcast_row_init();
            sfpu_mul_bcast_row(0, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_XN);
            tile_regs_release();
            xn.push_back(1);
        }
    }
    ws.pop_front(TILES_PER_WORKER);
    scales.pop_front(1);
    src.pop_front(TILES_PER_WORKER);
}

}  // namespace

void kernel_main() {
    const uint32_t is_reducer = get_arg_val<uint32_t>(0);

    bool live_fast = false;
    if constexpr (HAS_LIVE_ROWS) {
        cb_wait_front(CB_LIVE_SCRATCH, 1);
        const uint32_t lr_addr = get_tile_address(CB_LIVE_SCRATCH, 0);
        const uint32_t m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lr_addr);
        cb_pop_front(CB_LIVE_SCRATCH, 1);
        live_fast = (m_live >= 1U && m_live <= 4U);
    }

    constexpr uint32_t first_out_cb = HAS_WRITE ? CB_RPRIME : CB_PART;
    compute_kernel_hw_startup(CB_RES, first_out_cb);

    if constexpr (HAS_WRITE) {
        write_residual(live_fast);
    }

    if constexpr (HAS_NORM) {
        constexpr uint32_t CB_SRC = HAS_WRITE ? CB_RPRIME : CB_RES;
        sum_squares<CB_SRC>(live_fast);
        if (is_reducer != 0) {
            reduce(live_fast);
        }
        normalize<CB_SRC>(live_fast);
    }
}
