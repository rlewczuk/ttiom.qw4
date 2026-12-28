// SPDX-License-Identifier: Apache-2.0
// TRISC compute kernel for 64-core gr_read (CoreRange {0,0}..{7,7}):
//   - Optional Write+Norm prologue (4 tiles/core, 2-tile batched write & norm, exact stream reduction).
//   - GrDown Phase 1 (16 workers x 16 K-tiles/worker x DOWN_NT) + 1-stage exact reduction (9 global reducers).
//   - GrUpMix Phase 1 (1 group of 4 tiles/core + sigmoid) + Phase 2 (1 output tile/core).

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
namespace ttiom_gr_read64 {

using sfpi::dst_reg;
using sfpi::vFloat;

[[gnu::noipa]] inline void add_01(int rows) {
    for (int r = 0; r < rows; ++r) {
        dst_reg[0] = vFloat(dst_reg[0]) + vFloat(dst_reg[32]);
        dst_reg++;
    }
}

[[gnu::noipa]] inline void add_batch3(int rows) {
    for (int r = 0; r < rows; ++r) {
        dst_reg[0] = vFloat(dst_reg[0]) + vFloat(dst_reg[32]) + vFloat(dst_reg[64]) + vFloat(dst_reg[96]);
        dst_reg++;
    }
}

[[gnu::noipa]] inline void square_tile(int rows) {
    for (int r = 0; r < rows; ++r) {
        vFloat x = dst_reg[0];
        dst_reg[0] = x * x;
        dst_reg++;
    }
}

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

[[gnu::noipa]] inline void write_full(int rows, int dst_base) {
    for (int r = 0; r < rows; ++r) {
        dst_reg[dst_base] = vFloat(dst_reg[dst_base]) * vFloat(dst_reg[96]);
        dst_reg[dst_base] = vFloat(dst_reg[dst_base]) + vFloat(dst_reg[64]);
        dst_reg++;
    }
}

[[gnu::noipa]] inline void write_live4(int dst_base) {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[dst_base + r] = vFloat(dst_reg[dst_base + r]) * vFloat(dst_reg[96 + r]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[dst_base + r] = vFloat(dst_reg[dst_base + r]) + vFloat(dst_reg[64 + r]);
    }
}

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

template <uint32_t INV_G_BITS, uint32_t EPS_BITS>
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

[[gnu::noipa]] inline void rsqrt_rows(int rows) {
    for (int r = 0; r < rows; ++r) {
        ckernel::sfpu::calculate_rsqrt<APPROX, 1, DST_ACCUM_MODE, false>();
    }
}

[[gnu::noipa]] inline void typecast_f32_bf16_pairs(int pairs) {
    for (int p = 0; p < pairs; ++p) {
        ckernel::sfpu::calculate_typecast_fp32_to_fp16b<APPROX, 2>();
    }
}

template <bool ZC>
[[gnu::noipa]] inline void norm_full(int rows, int dst_base) {
    for (int r = 0; r < rows; ++r) {
        vFloat w = dst_reg[64];
        if constexpr (ZC) {
            w = w + vFloat(1.0f);
        }
        dst_reg[dst_base] = vFloat(dst_reg[dst_base]) * vFloat(dst_reg[96]);
        dst_reg[dst_base] = vFloat(dst_reg[dst_base]) * w;
        dst_reg++;
    }
}

template <bool ZC>
[[gnu::noipa]] inline void norm_live4(int dst_base) {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        if constexpr (ZC) {
            dst_reg[64 + r] = vFloat(dst_reg[64 + r]) + vFloat(1.0f);
        }
        dst_reg[dst_base + r] = vFloat(dst_reg[dst_base + r]) * vFloat(dst_reg[96 + r]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        dst_reg[dst_base + r] = vFloat(dst_reg[dst_base + r]) * vFloat(dst_reg[64 + r]);
    }
}

[[gnu::noipa]] inline void sigmoid_or_silu_rows(int rows, int mode) {
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
    for (int r = 0; r < rows; ++r) {
        vFloat x = dst_reg[0];
        vFloat y = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(x, 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        if (mode == 2) {
            y = x * y;
        } else if (mode == 1) {
            y = y * 2.0f;
        }
        dst_reg[0] = y;
        dst_reg++;
    }
}

[[gnu::noipa]] inline void mix_one_stream_live4(bool first) {
    const vFloat q = 0.25f;
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat term = (vFloat(dst_reg[64 + r]) * vFloat(dst_reg[96 + r])) * q;
        if (first) {
            dst_reg[r] = term;
        } else {
            dst_reg[r] = vFloat(dst_reg[r]) + term;
        }
    }
}

[[gnu::noipa]] inline void mix_one_stream(int rows, bool first) {
    const vFloat q = 0.25f;
    for (int r = 0; r < rows; ++r) {
        vFloat term = (vFloat(dst_reg[64]) * vFloat(dst_reg[96])) * q;
        if (first) {
            dst_reg[0] = term;
        } else {
            dst_reg[0] = vFloat(dst_reg[0]) + term;
        }
        dst_reg++;
    }
}

}  // namespace ttiom_gr_read64
#endif

namespace {

[[gnu::noipa]] void do_matmul_init_shape(
    uint32_t in0, uint32_t in1, uint32_t ct_dim, uint32_t in1_stride, bool half_row) {
    state_configure(in1, in0, __builtin_LINE());
    const uint32_t in0_r_dim = half_row ? 16U : 32U;
    const uint32_t in0_num_faces = half_row ? 2U : 4U;
    UNPACK((llk_unpack_AB_matmul_init_impl(0, ct_dim, 1, in1_stride, 16, 16, 4, in0_num_faces, false, false)));
    MATH((llk_math_matmul_init_impl<MATH_FIDELITY, 0>(in0_r_dim, 32, 32, 32, false, 0, ct_dim, 1)));
}

[[gnu::noipa]] void do_copy_init(uint32_t cb) { copy_init(cb); }

[[gnu::noipa]] void do_reconfig_and_copy_init(uint32_t old_cb, uint32_t new_cb) {
    reconfig_data_format_srca(old_cb, new_cb);
    do_copy_init(new_cb);
}

[[gnu::noipa]] void do_copy_tile(uint32_t cb, uint32_t idx, uint32_t dst) { copy_tile(cb, idx, dst); }

[[gnu::noipa]] void do_pack_tile(uint32_t dst, uint32_t cb) { pack_tile(dst, cb); }

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W_DOWN = get_compile_time_arg_val(1);
    constexpr uint32_t CB_DOWN_PART = get_compile_time_arg_val(2);
    constexpr uint32_t CB_DOWN_IN = get_compile_time_arg_val(3);
    constexpr uint32_t CB_DOWN_RECV = get_compile_time_arg_val(4);
    constexpr uint32_t CB_DOWN_OUT = get_compile_time_arg_val(5);
    constexpr uint32_t CB_ACT = get_compile_time_arg_val(6);
    constexpr uint32_t CB_W_UP = get_compile_time_arg_val(7);
    constexpr uint32_t CB_XN = get_compile_time_arg_val(8);
    constexpr uint32_t CB_UP_PART = get_compile_time_arg_val(9);
    constexpr uint32_t CB_UP_RECV = get_compile_time_arg_val(10);
    constexpr uint32_t CB_OUT_BF16 = get_compile_time_arg_val(11);
    constexpr uint32_t CB_OUT_FP32 = get_compile_time_arg_val(12);
    constexpr uint32_t CB_LIVE = get_compile_time_arg_val(13);
    constexpr uint32_t DOWN_NT = get_compile_time_arg_val(14);
    constexpr uint32_t PACK_BF16 = get_compile_time_arg_val(15);
    constexpr uint32_t PACK_FP32 = get_compile_time_arg_val(16);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(17);
    constexpr uint32_t WRITE_MODE = get_compile_time_arg_val(18);
    constexpr uint32_t CB_WN_RES = get_compile_time_arg_val(19);
    constexpr uint32_t CB_WN_Y = get_compile_time_arg_val(20);
    constexpr uint32_t CB_WN_SHARED = get_compile_time_arg_val(21);
    constexpr uint32_t CB_WN_POST = get_compile_time_arg_val(22);
    constexpr uint32_t CB_WN_RPRIME = get_compile_time_arg_val(23);
    constexpr uint32_t CB_WN_W = get_compile_time_arg_val(24);
    constexpr uint32_t CB_WN_PART = get_compile_time_arg_val(25);
    constexpr uint32_t CB_WN_RECV = get_compile_time_arg_val(26);
    constexpr uint32_t CB_WN_S = get_compile_time_arg_val(27);
    constexpr uint32_t CB_WN_SCALE = get_compile_time_arg_val(28);
    constexpr bool WN_ZERO_CENTRED = get_compile_time_arg_val(29) != 0;
    constexpr uint32_t WN_EPS_BITS = get_compile_time_arg_val(30);
    constexpr uint32_t WN_INV_G_BITS = get_compile_time_arg_val(31);
    constexpr bool WN_Y_IS_BF16 = get_compile_time_arg_val(32) != 0;
    constexpr bool WN_SHARED_IS_BF16 = get_compile_time_arg_val(33) != 0;

    constexpr uint32_t kF32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t kBf16 = static_cast<uint32_t>(DataFormat::Float16_b);

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t local_id = cid >> 2;
    const uint32_t local_sub = cid & 3U;
    const bool is_down_worker = (local_sub == 0U);
    const bool is_global_reducer = (local_sub == 1U && local_id < DOWN_NT);
    const uint32_t global_n = local_id;
    const bool is_wn_reducer = ((cid & 15U) == 0U);

    uint32_t m_live = 32;
    bool fast_live = false;

    if constexpr (WRITE_MODE != 0) {
        if constexpr (HAS_LIVE_ROWS != 0) {
            cb_wait_front(CB_LIVE, 1);
        }
        constexpr bool HAS_FFN_COMBINE = (WRITE_MODE == 2);
        compute_kernel_hw_startup(CB_WN_RES, CB_WN_RPRIME);
        do_copy_init(CB_WN_RES);

        uint32_t srca_cb = CB_WN_RES;
        bool srca_is_bf16 = false;
        auto copy_fp32 = [&](uint32_t cb, uint32_t tile, uint32_t dst) {
            if (srca_is_bf16) {
                do_reconfig_and_copy_init(srca_cb, cb);
                srca_cb = cb;
                srca_is_bf16 = false;
            }
            do_copy_tile(cb, tile, dst);
        };
        auto copy_bf16 = [&](uint32_t cb, uint32_t tile, uint32_t dst) {
            if (!srca_is_bf16) {
                do_reconfig_and_copy_init(srca_cb, cb);
                srca_cb = cb;
                srca_is_bf16 = true;
            }
            do_copy_tile(cb, tile, dst);
        };
        auto copy_y = [&](uint32_t cb, uint32_t tile, uint32_t dst) {
            if constexpr (WN_Y_IS_BF16) {
                copy_bf16(cb, tile, dst);
            } else {
                copy_fp32(cb, tile, dst);
            }
        };
        auto copy_sh = [&](uint32_t cb, uint32_t tile, uint32_t dst) {
            if constexpr (WN_SHARED_IS_BF16) {
                copy_bf16(cb, tile, dst);
            } else {
                copy_fp32(cb, tile, dst);
            }
        };

        // ---- Write+Norm Phase 0 + 1: 4 tiles (2 pairs) -> CB_WN_RPRIME + CB_WN_PART ----
        {
            cb_wait_front(CB_WN_POST, 1);
            cb_wait_front(CB_WN_RES, 4);
            cb_wait_front(CB_WN_Y, 4);
            if constexpr (HAS_FFN_COMBINE) {
                cb_wait_front(CB_WN_SHARED, 4);
            }
            cb_reserve_back(CB_WN_RPRIME, 4);
            for (uint32_t pair = 0; pair < 2U; ++pair) {
                const uint32_t k0 = pair * 2U;
                const uint32_t k1 = k0 + 1U;
                tile_regs_acquire();
                copy_fp32(CB_WN_POST, 0, 3);
                if constexpr (HAS_LIVE_ROWS != 0) {
                    if (pair == 0) {
                        const uint32_t lr_addr = get_tile_address(CB_LIVE, 0);
                        m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lr_addr);
                        fast_live = (m_live >= 1U && m_live <= 4U);
                    }
                }
                const auto vmode = fast_live ? VectorMode::R : VectorMode::RC;
                const int add_rows = fast_live ? 2 : 8;
                const int tc_pairs = fast_live ? 1 : 4;

                copy_y(CB_WN_Y, k0, 0);
                if constexpr (HAS_FFN_COMBINE) {
                    copy_sh(CB_WN_SHARED, k0, 1);
                    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::add_01, 0, vmode, add_rows)));
                    typecast_tile_init<kF32, kBf16>();
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_read64::typecast_f32_bf16_pairs, 0, vmode, tc_pairs)));
                }
                copy_fp32(CB_WN_RES, k0, 2);
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                if (fast_live) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::write_live4, 0, VectorMode::None, 0)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::write_full, 0, VectorMode::RC, 8, 0)));
                }

                copy_y(CB_WN_Y, k1, 1);
                if constexpr (HAS_FFN_COMBINE) {
                    copy_sh(CB_WN_SHARED, k1, 2);
                    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::add_01, 1, vmode, add_rows)));
                    typecast_tile_init<kF32, kBf16>();
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_read64::typecast_f32_bf16_pairs, 1, vmode, tc_pairs)));
                }
                copy_fp32(CB_WN_RES, k1, 2);
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                if (fast_live) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::write_live4, 0, VectorMode::None, 32)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::write_full, 0, VectorMode::RC, 8, 32)));
                }

                tile_regs_commit();
                tile_regs_wait();
                do_pack_tile(0, CB_WN_RPRIME);
                do_pack_tile(1, CB_WN_RPRIME);
                tile_regs_release();
            }
            cb_push_back(CB_WN_RPRIME, 4);
            cb_pop_front(CB_WN_POST, 1);
            cb_pop_front(CB_WN_RES, 4);
            cb_pop_front(CB_WN_Y, 4);
            if constexpr (HAS_FFN_COMBINE) {
                cb_pop_front(CB_WN_SHARED, 4);
            }

            cb_wait_front(CB_WN_RPRIME, 4);
            cb_reserve_back(CB_WN_PART, 1);
            tile_regs_acquire();
            if (fast_live) {
                for (uint32_t k = 0; k < 4U; ++k) {
                    copy_fp32(CB_WN_RPRIME, k, k);
                }
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::sum_squares_live4, 0, VectorMode::None)));
            } else {
                copy_fp32(CB_WN_RPRIME, 0, 0);
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::square_tile, 0, VectorMode::RC, 8)));
                for (uint32_t k = 1U; k < 4U; ++k) {
                    copy_fp32(CB_WN_RPRIME, k, 1);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::square_tile, 1, VectorMode::RC, 8)));
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::add_01, 0, VectorMode::RC, 8)));
                }
                MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::row_sum_all, 0, VectorMode::None)));
            }
            tile_regs_commit();
            tile_regs_wait();
            do_pack_tile(0, CB_WN_PART);
            tile_regs_release();
            cb_push_back(CB_WN_PART, 1);
        }

        // ---- Stream Reducer: 16 partials in strict ascending c = 0..15 ----
        if (is_wn_reducer) {
            cb_wait_front(CB_WN_RECV, 16);
            cb_reserve_back(CB_WN_S, 1);
            tile_regs_acquire();
            copy_fp32(CB_WN_RECV, 0, 0);
            MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            if (fast_live) {
                uint32_t c = 1;
                while (c < 16U) {
                    const uint32_t batch = (16U - c >= 3U) ? 3U : (16U - c);
                    for (uint32_t j = 0; j < batch; ++j) {
                        do_copy_tile(CB_WN_RECV, c + j, 1U + j);
                    }
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_read64::reduce_add_live4_batch, 0, VectorMode::None, static_cast<int>(batch))));
                    c += batch;
                }
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_read64::mul_inv_g_add_eps<WN_INV_G_BITS, WN_EPS_BITS>, 0, VectorMode::None, 1)));
                rsqrt_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::rsqrt_rows, 0, VectorMode::None, 1)));
            } else {
                for (uint32_t c = 1; c < 16U; ++c) {
                    do_copy_tile(CB_WN_RECV, c, 1);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::add_01, 0, VectorMode::RC, 8)));
                }
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_read64::mul_inv_g_add_eps<WN_INV_G_BITS, WN_EPS_BITS>, 0, VectorMode::RC, 8)));
                rsqrt_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::rsqrt_rows, 0, VectorMode::RC, 8)));
            }
            tile_regs_commit();
            tile_regs_wait();
            do_pack_tile(0, CB_WN_S);
            tile_regs_release();
            cb_push_back(CB_WN_S, 1);
            cb_pop_front(CB_WN_RECV, 16);
        }

        // ---- Write+Norm Phase 2: normalize 4 tiles (2 pairs) directly into CB_IN0 ----
        {
            cb_wait_front(CB_WN_SCALE, 1);
            cb_wait_front(CB_WN_W, 4);
            cb_reserve_back(CB_IN0, 4);
            for (uint32_t t = 0; t < 4U; t += 2U) {
                tile_regs_acquire();
                copy_fp32(CB_WN_SCALE, 0, 3);
                do_copy_tile(CB_WN_RPRIME, t, 0);
                do_copy_tile(CB_WN_RPRIME, t + 1U, 1);
                copy_bf16(CB_WN_W, t, 2);
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                if (fast_live) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_read64::norm_live4<WN_ZERO_CENTRED>, 0, VectorMode::None, 0)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_read64::norm_full<WN_ZERO_CENTRED>, 0, VectorMode::RC, 8, 0)));
                }
                do_copy_tile(CB_WN_W, t + 1U, 2);
                if (fast_live) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_read64::norm_live4<WN_ZERO_CENTRED>, 0, VectorMode::None, 32)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ttiom_gr_read64::norm_full<WN_ZERO_CENTRED>, 0, VectorMode::RC, 8, 32)));
                }
                tile_regs_commit();
                tile_regs_wait();
                do_pack_tile(0, CB_IN0);
                do_pack_tile(1, CB_IN0);
                tile_regs_release();
            }
            cb_push_back(CB_IN0, 4);
            cb_pop_front(CB_WN_W, 4);
            cb_pop_front(CB_WN_SCALE, 1);
            cb_pop_front(CB_WN_RPRIME, 4);
        }

        // Transition to GrDown Phase 1 on the 16 GrDown worker cores.
        if (is_down_worker) {
            reconfig_data_format(CB_W_DOWN, CB_DOWN_IN);
            do_matmul_init_shape(CB_DOWN_IN, CB_W_DOWN, 1, 1, fast_live);
            pack_reconfig_data_format(CB_DOWN_PART);
        }
    } else {
        compute_kernel_hw_startup(CB_W_DOWN, CB_DOWN_IN, CB_DOWN_PART);
        if (is_down_worker) {
            do_matmul_init_shape(CB_DOWN_IN, CB_W_DOWN, 1, 1, false);
            pack_reconfig_data_format(CB_DOWN_PART);
        }
        if constexpr (HAS_LIVE_ROWS != 0) {
            cb_wait_front(CB_LIVE, 1);
        }
    }

    // ---- GrDown Phase 1 (16 worker cores, local_sub == 0): 16 K-tiles/core x DOWN_NT -> CB_DOWN_PART ----
    if (is_down_worker) {
        cb_wait_front(CB_DOWN_IN, 16);
        for (uint32_t ni = 0; ni < DOWN_NT; ++ni) {
            if constexpr (WRITE_MODE == 0) {
                if (ni == 1) {
                    if constexpr (HAS_LIVE_ROWS != 0) {
                        const uint32_t lr_addr = get_tile_address(CB_LIVE, 0);
                        m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lr_addr);
                        fast_live = (m_live >= 1U && m_live <= 4U);
                        if (fast_live) {
                            do_matmul_init_shape(CB_DOWN_IN, CB_W_DOWN, 1, 1, true);
                        }
                    }
                }
            }
            tile_regs_acquire();
            cb_wait_front(CB_W_DOWN, 16);
            for (uint32_t j = 0; j < 16U; ++j) {
                matmul_tiles(CB_DOWN_IN, CB_W_DOWN, j, j, 0);
            }
            cb_pop_front(CB_W_DOWN, 16);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_DOWN_PART, 1);
            do_pack_tile(0, CB_DOWN_PART);
            tile_regs_release();
            cb_push_back(CB_DOWN_PART, 1);
        }
        cb_pop_front(CB_DOWN_IN, 16);
    }

    // ---- GrDown Phase 2: 9 global reducers add 16 worker partials in exact ascending order + SiLU / 2*sigmoid ----
    if (is_global_reducer) {
        cb_wait_front(CB_DOWN_RECV, 16);
        cb_reserve_back(CB_DOWN_OUT, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_DOWN_RECV);
        do_copy_init(CB_DOWN_RECV);
        do_copy_tile(CB_DOWN_RECV, 0, 0);
        // Read CB_LIVE after do_copy_tile(CB_DOWN_RECV, 0, 0) so TRISC1 (MATH) is causally after UNPACK's
        // cb_wait_front(CB_LIVE, 1) and BRISC's DRAM read of live_rows_table.
        if constexpr (WRITE_MODE == 0 && HAS_LIVE_ROWS != 0) {
            const uint32_t lr_addr = get_tile_address(CB_LIVE, 0);
            m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lr_addr);
            fast_live = (m_live >= 1U && m_live <= 4U);
        }
        const int gr_rows = fast_live ? 2 : 8;
        const auto gr_vmode = fast_live ? VectorMode::R : VectorMode::RC;
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        for (uint32_t i = 1U; i < 16U; i += 3U) {
            do_copy_tile(CB_DOWN_RECV, i, 1);
            do_copy_tile(CB_DOWN_RECV, i + 1U, 2);
            do_copy_tile(CB_DOWN_RECV, i + 2U, 3);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::add_batch3, 0, gr_vmode, gr_rows)));
        }
        sigmoid_tile_init<false>();
        const int mode = (global_n < 8U) ? 2 : 1;
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_read64::sigmoid_or_silu_rows, 0, gr_vmode, gr_rows, mode)));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_DOWN_OUT);
        do_pack_tile(0, CB_DOWN_OUT);
        tile_regs_release();
        cb_push_back(CB_DOWN_OUT, 1);
        cb_pop_front(CB_DOWN_RECV, 16);
    }

    // ---- Transition to GrUpMix Phase 1: 1 group of 4 N-tiles/core ----
    cb_wait_front(CB_ACT, 8);
    if constexpr (WRITE_MODE == 0 && HAS_LIVE_ROWS != 0) {
        if (!is_down_worker && !is_global_reducer) {
            // Perform a dummy UNPACK -> MATH sync via CB_ACT before TRISC1 reads CB_LIVE so all TRISCs are causally
            // after BRISC's CB_LIVE push.
            tile_regs_acquire();
            reconfig_data_format_srca(CB_ACT);
            do_copy_init(CB_ACT);
            do_copy_tile(CB_ACT, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release();
            const uint32_t lr_addr = get_tile_address(CB_LIVE, 0);
            m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lr_addr);
            fast_live = (m_live >= 1U && m_live <= 4U);
        }
    }
    const int sfpu_rows = fast_live ? 2 : 8;
    const auto sfpu_vmode = fast_live ? VectorMode::R : VectorMode::RC;

    reconfig_data_format(CB_W_UP, CB_ACT);
    do_matmul_init_shape(CB_ACT, CB_W_UP, 4, 8, fast_live);
    UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(CB_W_UP, 8)));
    pack_reconfig_data_format(CB_UP_PART);

    {
        sigmoid_tile_init<false>();
        tile_regs_acquire();
        cb_wait_front(CB_W_UP, 32);
        for (uint32_t k = 0; k < 8U; ++k) {
            UNPACK((llk_unpack_AB_matmul(CB_ACT, CB_W_UP, k, k, 4, 1, 8)));
            MATH((llk_math_matmul<MATH_FIDELITY, 0>(0, 4, 1)));
        }
        cb_pop_front(CB_W_UP, 32);
        for (uint32_t t = 0; t < 4U; ++t) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ttiom_gr_read64::sigmoid_or_silu_rows, t, sfpu_vmode, sfpu_rows, 0)));
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_UP_PART, 4);
        for (uint32_t t = 0; t < 4U; ++t) {
            do_pack_tile(t, CB_UP_PART);
        }
        tile_regs_release();
        cb_push_back(CB_UP_PART, 4);
    }

    // ---- GrUpMix Phase 2: 1 output tile/core (0.25 * sum_{s=0..3} g_s * xn_s) ----
    {
        cb_wait_front(CB_UP_RECV, 4);
        cb_wait_front(CB_XN, 4);
        reconfig_data_format_srca(CB_UP_RECV);
        if constexpr (PACK_FP32 != 0) {
            cb_reserve_back(CB_OUT_FP32, 1);
            if constexpr (PACK_BF16 == 0) {
                pack_reconfig_data_format(CB_OUT_FP32);
            }
        }
        if constexpr (PACK_BF16 != 0) {
            cb_reserve_back(CB_OUT_BF16, 1);
            if constexpr (PACK_FP32 == 0) {
                pack_reconfig_data_format(CB_OUT_BF16);
            }
        }
        do_copy_init(CB_UP_RECV);
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        tile_regs_acquire();
        for (uint32_t s = 0; s < 4U; ++s) {
            const bool first = (s == 0U);
            do_copy_tile(CB_UP_RECV, s, 2);
            do_copy_tile(CB_XN, s, 3);
            if (fast_live) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_read64::mix_one_stream_live4, 0, VectorMode::None, first)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ttiom_gr_read64::mix_one_stream, 0, sfpu_vmode, sfpu_rows, first)));
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (PACK_FP32 != 0) {
            if constexpr (PACK_BF16 != 0) {
                pack_reconfig_data_format(CB_OUT_FP32);
            }
            do_pack_tile(0, CB_OUT_FP32);
            cb_push_back(CB_OUT_FP32, 1);
        }
        if constexpr (PACK_BF16 != 0) {
            if constexpr (PACK_FP32 != 0) {
                pack_reconfig_data_format(CB_OUT_BF16);
            }
            do_pack_tile(0, CB_OUT_BF16);
            cb_push_back(CB_OUT_BF16, 1);
        }
        tile_regs_release();
        cb_pop_front(CB_XN, 4);
        cb_pop_front(CB_UP_RECV, 4);
    }

    cb_pop_front(CB_ACT, 8);
    if constexpr (HAS_LIVE_ROWS != 0) {
        cb_pop_front(CB_LIVE, 1);
    }
}
