// SPDX-License-Identifier: Apache-2.0
//
// bfp4_expert_down compute (TRISC): Dst-resident FP32 accumulation from +0.0f across active experts in strict
// ascending group order using native Bfp4_b matmul_tiles (kn, transpose = 0) and IEEE-754 RNE add_binary_tile.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t CB_H = get_compile_time_arg_val(1);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(2);
    constexpr uint32_t CB_META = get_compile_time_arg_val(3);
    constexpr uint32_t KB = get_compile_time_arg_val(4);
    constexpr uint32_t NB = get_compile_time_arg_val(5);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(6);
    constexpr uint32_t NUM_CORES = get_compile_time_arg_val(7);
    constexpr uint32_t NT = get_compile_time_arg_val(8);
    constexpr uint32_t MAX_COLS = get_compile_time_arg_val(9);
    constexpr uint32_t CB_W1 = get_compile_time_arg_val(10);
    constexpr uint32_t FAST_DRAM_8B = get_compile_time_arg_val(11);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_H, CB_W, CB_OUT);
    fill_tile_init();
    add_binary_tile_init();
    matmul_init(CB_H, CB_W, 0);  // kn orientation: no B transpose

    const uint32_t cid =
        (static_cast<uint32_t>(get_absolute_logical_y()) * RECT_W) + static_cast<uint32_t>(get_absolute_logical_x());
    constexpr uint32_t BASE_COLS = NT / NUM_CORES;
    constexpr uint32_t REM_COLS = NT % NUM_CORES;
    const uint32_t col_count = BASE_COLS + (cid < REM_COLS ? 1U : 0U);

    cb_wait_front(CB_META, 1);
    const uint32_t meta_addr = get_tile_address(CB_META, 0);
    const uint32_t active = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_addr)[0];
    const uint32_t m_live = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_addr)[1];
    cb_pop_front(CB_META, 1);
#ifndef TTIOM_ALLOW_HALF_LIVE
#define TTIOM_ALLOW_HALF_LIVE 1
#endif
    const bool fast_live = (m_live >= 1U && m_live <= 4U);
#if TTIOM_ALLOW_HALF_LIVE
    const bool half_live = (m_live >= 1U && m_live <= 16U);
#endif

    DeviceZoneScopedN("bfp4_ed_compute");
    for (uint32_t col_pass = 0; col_pass < MAX_COLS; ++col_pass) {
        if (col_pass >= col_count) {
            for (uint32_t u = 0; u < active; ++u) {
                for (uint32_t b = 0; b < NB; ++b) {
                    cb_wait_front(CB_H, KB);
                    cb_pop_front(CB_H, KB);
                }
            }
            continue;
        }

        tile_regs_acquire();
        fill_tile(0, 0.0f);
        if (active > 0U) {
            MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
        }

        for (uint32_t u = 0; u < active; ++u) {
            if (u > 0U) {
                fill_tile(1, 0.0f);
                MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
            }
            const uint32_t cb_w = (cid != 0U && (u & 1U) != 0U) ? CB_W1 : CB_W;
            for (uint32_t b = 0; b < NB; ++b) {
                cb_wait_front(CB_H, KB);
                cb_wait_front(cb_w, KB);
                if constexpr (FAST_DRAM_8B != 0U && KB == 16U) {
                    for (uint32_t k0 = 0; k0 < 8U; ++k0) {
                        matmul_tiles(CB_H, cb_w, k0, k0 * 2U, 1);
                        matmul_tiles(CB_H, cb_w, k0 + 8U, (k0 * 2U) + 1U, 1);
                    }
                } else {
                    for (uint32_t k = 0; k < KB; ++k) {
                        matmul_tiles(CB_H, cb_w, k, k, 1);
                    }
                }
                cb_pop_front(cb_w, KB);
                cb_pop_front(CB_H, KB);
            }
            if (fast_live) {
                MATH((SFPU_BINARY_CALL(
                    DST_SYNC_MODE,
                    true,
                    calculate_sfpu_binary,
                    (APPROX, ckernel::BinaryOp::ADD, 2, true, ckernel::DstRoundingMode::NearestEven),
                    0,
                    1,
                    0,
                    VectorMode::R)));
#if TTIOM_ALLOW_HALF_LIVE
            } else if (half_live) {
                MATH((SFPU_BINARY_CALL(
                    DST_SYNC_MODE,
                    true,
                    calculate_sfpu_binary,
                    (APPROX, ckernel::BinaryOp::ADD, 8, true, ckernel::DstRoundingMode::NearestEven),
                    0,
                    1,
                    0,
                    VectorMode::R)));
#endif
            } else {
                add_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 1, 0);
            }
        }
        tile_regs_commit();

        cb_reserve_back(CB_OUT, 1);
        tile_regs_wait();
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_push_back(CB_OUT, 1);
    }
}
