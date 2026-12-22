// SPDX-License-Identifier: Apache-2.0
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

// The descriptor selects HiFi4 for matmul_tiles whenever a scaled block is present.
// Each tile leaves SrcA configured for the scale CB. Invalidate the caller's matmul state.
template <uint32_t KT, uint32_t BLK_K, uint32_t CB_OUT>
inline void qsa_scaled_tiles(uint32_t n_cnt) {
    constexpr uint32_t CB_IN0 = 0, CB_W = 2, CB_S = 5;
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;
    constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
    for (uint32_t ni = 0; ni < n_cnt; ++ni) {
        tile_regs_acquire();
        ttiom::ops::q8_code_matmul_kernel_detail::clear_dst_tile(2);
        for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
            const uint32_t k0 = c * BLK_K;
            cb_wait_front(CB_W, BLK_K);
            cb_wait_front(CB_S, BLK_K);
            for (uint32_t j = 0; j < BLK_K; ++j) {
                ttiom::ops::q8_code_matmul_kernel_detail::clear_dst_tile(0);
                reconfig_data_format_srca(CB_W);

                matmul_init(CB_IN0, CB_W, 0);
                matmul_tiles(CB_IN0, CB_W, k0 + j, j, 0);
                reconfig_data_format_srca(CB_W, CB_S);

                copy_init(CB_S);
                copy_tile(CB_S, j, 1);
                ttiom::ops::q8_code_matmul_kernel_detail::apply_scale_accumulate(2, 0, 1);
            }
            cb_pop_front(CB_W, BLK_K);
            cb_pop_front(CB_S, BLK_K);
        }
        if constexpr (CB_OUT == 17) {
            typecast_tile_init<f32, bf16>();
            typecast_tile<f32, bf16>(2);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_OUT, 1);
        pack_reconfig_data_format(CB_OUT);
        pack_tile(2, CB_OUT);
        tile_regs_release();
        cb_push_back(CB_OUT, 1);
    }
}
