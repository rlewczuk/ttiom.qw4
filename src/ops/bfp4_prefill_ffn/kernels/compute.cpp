// SPDX-License-Identifier: Apache-2.0

// bfp4_prefill_ffn compute (TRISC):
//   Stage A: optional hardware tilize_block(cb_x_rm -> cb_x), paired native Bfp4_b Gate+Up matmul ->
//            FP32 SwiGLU * routing weight -> BF16 pack to cb_h_store.
//   Stage B: 4-tile batched UnpackToDestFp32(cb_acc_in) + native Bfp4_b H @ W_down -> FP32 pack to cb_acc_out.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
namespace ttiom_bfp4_prefill_ffn {

using sfpi::dst_reg;
using sfpi::vFloat;

// Full-tile (all 32 rows) accurate FP32 SwiGLU * w in dst 0 (canonical +0.0f when w == 0.0f).
template <uint32_t LIMIT_BITS>
inline void swiglu_mul_full() {
    const vFloat neg_ln2_hi = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
    const vFloat p0 = ckernel::sfpu::EXP_FP32_P0;
    constexpr float p1 = ckernel::sfpu::EXP_FP32_P1;
    for (int r = 0; r < 32; ++r) {
        const int w_idx = r & ~8;
        vFloat g = dst_reg[r];
        if constexpr (LIMIT_BITS != 0U) {
            constexpr float limit = __builtin_bit_cast(float, LIMIT_BITS);
            g = sfpi::min(g, limit);
        }
        vFloat s = ckernel::sfpu::_sfpu_sigmoid_prgm_<true>(g, 0.0f, 0.0f, 0.0f, neg_ln2_hi, p0, p1);
        vFloat u = dst_reg[32 + r];
        if constexpr (LIMIT_BITS != 0U) {
            constexpr float limit = __builtin_bit_cast(float, LIMIT_BITS);
            u = sfpi::clamp(u, -limit, limit);
        }
        vFloat w = dst_reg[64 + w_idx];
        vFloat h = (g * s * u) * w;
        v_if(w == 0.0f) { h = 0.0f; }
        v_endif;
        dst_reg[r] = h;
    }
}

}  // namespace ttiom_bfp4_prefill_ffn
#endif

void kernel_main() {
    constexpr uint32_t CB_X = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W_GATE = get_compile_time_arg_val(1);
    constexpr uint32_t CB_W_UP = get_compile_time_arg_val(2);
    constexpr uint32_t CB_WGT_TILE = get_compile_time_arg_val(3);
    constexpr uint32_t CB_H_STORE = get_compile_time_arg_val(4);
    constexpr uint32_t CB_H_RECV = get_compile_time_arg_val(5);
    constexpr uint32_t CB_W_DOWN = get_compile_time_arg_val(6);
    constexpr uint32_t CB_ACC_IN = get_compile_time_arg_val(7);
    constexpr uint32_t CB_ACC_OUT = get_compile_time_arg_val(8);
    constexpr uint32_t CB_META = get_compile_time_arg_val(9);
    constexpr uint32_t DT = get_compile_time_arg_val(10);
    constexpr uint32_t IT = get_compile_time_arg_val(11);
    constexpr uint32_t KB_GU = get_compile_time_arg_val(12);
    constexpr uint32_t NB_GU = get_compile_time_arg_val(13);
    constexpr uint32_t KB_DOWN = get_compile_time_arg_val(14);
    constexpr uint32_t NB_DOWN = get_compile_time_arg_val(15);
    constexpr uint32_t MB_WAVE = get_compile_time_arg_val(16);
    constexpr uint32_t NUM_GROUPS = get_compile_time_arg_val(17);
    constexpr uint32_t MAX_IT_PER_CORE = get_compile_time_arg_val(18);
    constexpr uint32_t SWIGLU_LIMIT_BITS = get_compile_time_arg_val(19);
    constexpr uint32_t FAST_DRAM_8B = get_compile_time_arg_val(20);
    constexpr uint32_t CB_X_RM = get_compile_time_arg_val(21);
    constexpr uint32_t USE_TRISC_TILIZE = get_compile_time_arg_val(22);

    constexpr uint32_t H_STORE_TILES = MAX_IT_PER_CORE * MB_WAVE;

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W_GATE, CB_H_STORE);
    sigmoid_tile_init<false>();

    cb_wait_front(CB_META, 1);
    const volatile tt_l1_ptr uint32_t* init_meta =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_tile_address(CB_META, 0));
    const uint32_t num_wi = init_meta[0];
    const uint32_t num_waves = init_meta[1];
    const uint32_t g_id = init_meta[2];
    const uint32_t col_count = init_meta[3];
    const uint32_t c_in_count = init_meta[4];
    cb_pop_front(CB_META, 1);

    if (num_wi == 0U) {
        return;
    }

    uint32_t m_blocks_arr[NUM_GROUPS];

    for (uint32_t w = 0U; w < num_waves; ++w) {
        cb_wait_front(CB_META, 1);
        const volatile tt_l1_ptr uint32_t* wmeta =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_tile_address(CB_META, 0));
        const uint32_t wave_items = wmeta[0];
        for (uint32_t g = 0U; g < wave_items; ++g) {
            m_blocks_arr[g] = wmeta[1U + g];
        }
        cb_pop_front(CB_META, 1);

        // Stage A: optional fast_tilize_block + paired Gate+Up + FP32 SwiGLU * w -> BF16 cb_h_store.
        // Loop m outer, ci inner so CB_X and CB_WGT_TILE are reused across all c_in_count columns!
        if (g_id < wave_items) {
            DeviceZoneScopedN("bfp4_pf_c_stage_a");
            const uint32_t m_blocks = m_blocks_arr[g_id];
            const uint32_t w_tiles = c_in_count * DT;
            if (c_in_count > 0U) {
                cb_reserve_back(CB_H_STORE, H_STORE_TILES);
                cb_wait_front(CB_W_GATE, w_tiles);
                cb_wait_front(CB_W_UP, w_tiles);
            }
            for (uint32_t m = 0U; m < m_blocks; ++m) {
                if constexpr (USE_TRISC_TILIZE != 0U) {
                    cb_wait_front(CB_X_RM, DT);
                    if (c_in_count > 0U) {
                        cb_reserve_back(CB_X, DT);
                        pack_reconfig_data_format(CB_X);
                        fast_tilize_init_with_dt(CB_X_RM, DT, CB_X);
                        fast_tilize_block(CB_X_RM, DT, CB_X);
                        fast_tilize_uninit(CB_X_RM, CB_X, DT);
                        cb_push_back(CB_X, DT);
                    }
                    cb_pop_front(CB_X_RM, DT);
                }
                if (c_in_count > 0U) {
                    cb_wait_front(CB_X, DT);
                    cb_wait_front(CB_WGT_TILE, 1);
                    for (uint32_t ci = 0U; ci < c_in_count; ++ci) {
                        const uint32_t w_col_off = ci * DT;
                        tile_regs_acquire();
                        reconfig_data_format_srca(CB_WGT_TILE);
                        copy_init(CB_WGT_TILE);
                        copy_tile(CB_WGT_TILE, 0, 2);

                        reconfig_data_format<SrcOrder::Reverse>(CB_X, CB_W_GATE);
                        matmul_init(CB_X, CB_W_GATE, 0);
                        for (uint32_t b = 0U; b < NB_GU; ++b) {
                            const uint32_t k_base = b * KB_GU;
                            if constexpr (FAST_DRAM_8B != 0U && KB_GU >= 16U && (KB_GU % 8U) == 0U) {
                                constexpr uint32_t kPagesPerBank = KB_GU / 8U;
                                for (uint32_t k0 = 0U; k0 < 8U; ++k0) {
                                    for (uint32_t p = 0U; p < kPagesPerBank; ++p) {
                                        matmul_tiles(
                                            CB_X,
                                            CB_W_GATE,
                                            k_base + k0 + (p * 8U),
                                            w_col_off + k_base + (k0 * kPagesPerBank) + p,
                                            0);
                                    }
                                }
                                for (uint32_t k0 = 0U; k0 < 8U; ++k0) {
                                    for (uint32_t p = 0U; p < kPagesPerBank; ++p) {
                                        matmul_tiles(
                                            CB_X,
                                            CB_W_UP,
                                            k_base + k0 + (p * 8U),
                                            w_col_off + k_base + (k0 * kPagesPerBank) + p,
                                            1);
                                    }
                                }
                            } else {
                                for (uint32_t k = 0U; k < KB_GU; ++k) {
                                    matmul_tiles(CB_X, CB_W_GATE, k_base + k, w_col_off + k_base + k, 0);
                                }
                                for (uint32_t k = 0U; k < KB_GU; ++k) {
                                    matmul_tiles(CB_X, CB_W_UP, k_base + k, w_col_off + k_base + k, 1);
                                }
                            }
                        }

                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            ttiom_bfp4_prefill_ffn::swiglu_mul_full<SWIGLU_LIMIT_BITS>, 0, VectorMode::None)));
                        tile_regs_commit();

                        tile_regs_wait();
                        pack_reconfig_data_format(CB_H_STORE);
                        pack_tile<true>(0, CB_H_STORE, (ci * MB_WAVE) + m);
                        tile_regs_release();
                    }
                    cb_pop_front(CB_WGT_TILE, 1);
                    cb_pop_front(CB_X, DT);
                } else if constexpr (USE_TRISC_TILIZE == 0U) {
                    cb_wait_front(CB_X, DT);
                    cb_pop_front(CB_X, DT);
                }
            }
            if (c_in_count > 0U) {
                cb_pop_front(CB_W_GATE, w_tiles);
                cb_pop_front(CB_W_UP, w_tiles);
                cb_push_back(CB_H_STORE, H_STORE_TILES);
            }
        }

        // Stage B: 4-tile batched acc_in + H @ W_down -> FP32 cb_acc_out.
        if (col_count > 0U) {
            DeviceZoneScopedN("bfp4_pf_c_stage_b");
            for (uint32_t g = 0U; g < wave_items; ++g) {
                const uint32_t m_blocks = m_blocks_arr[g];
                for (uint32_t c_local = 0U; c_local < col_count; ++c_local) {
                    cb_wait_front(CB_W_DOWN, IT);
                    for (uint32_t m0 = 0U; m0 < m_blocks; m0 += 4U) {
                        const uint32_t bm = ((m_blocks - m0) < 4U) ? (m_blocks - m0) : 4U;
                        cb_wait_front(CB_ACC_IN, 4);
                        tile_regs_acquire();
                        reconfig_data_format_srca(CB_ACC_IN);
                        copy_init(CB_ACC_IN);
                        for (uint32_t dm = 0U; dm < bm; ++dm) {
                            copy_tile(CB_ACC_IN, dm, dm);
                        }
                        cb_pop_front(CB_ACC_IN, 4);

                        reconfig_data_format<SrcOrder::Reverse>(CB_H_RECV, CB_W_DOWN);
                        matmul_init(CB_H_RECV, CB_W_DOWN, 0);
                        for (uint32_t dm = 0U; dm < bm; ++dm) {
                            cb_wait_front(CB_H_RECV, IT);
                            for (uint32_t b = 0U; b < NB_DOWN; ++b) {
                                const uint32_t k_base = b * KB_DOWN;
                                if constexpr (FAST_DRAM_8B != 0U && KB_DOWN >= 16U && (KB_DOWN % 8U) == 0U) {
                                    constexpr uint32_t kPagesPerBank = KB_DOWN / 8U;
                                    for (uint32_t k0 = 0U; k0 < 8U; ++k0) {
                                        for (uint32_t p = 0U; p < kPagesPerBank; ++p) {
                                            matmul_tiles(
                                                CB_H_RECV,
                                                CB_W_DOWN,
                                                k_base + k0 + (p * 8U),
                                                k_base + (k0 * kPagesPerBank) + p,
                                                dm);
                                        }
                                    }
                                } else {
                                    for (uint32_t k = 0U; k < KB_DOWN; ++k) {
                                        matmul_tiles(CB_H_RECV, CB_W_DOWN, k_base + k, k_base + k, dm);
                                    }
                                }
                            }
                            cb_pop_front(CB_H_RECV, IT);
                        }
                        tile_regs_commit();

                        cb_reserve_back(CB_ACC_OUT, 4);
                        tile_regs_wait();
                        pack_reconfig_data_format(CB_ACC_OUT);
                        for (uint32_t dm = 0U; dm < bm; ++dm) {
                            pack_tile<true>(dm, CB_ACC_OUT, dm);
                        }
                        tile_regs_release();
                        cb_push_back(CB_ACC_OUT, 4);
                    }
                    cb_pop_front(CB_W_DOWN, IT);
                }
            }
        }
    }
}
