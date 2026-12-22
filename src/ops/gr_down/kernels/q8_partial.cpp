// SPDX-License-Identifier: Apache-2.0
// Shared by the streaming and pinned GR paths. The scale helper is prepended by the descriptor.
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

template <uint32_t NT, uint32_t KT, uint32_t BLK, bool PINNED>
inline void gr_q8_partials() {
    using namespace ttiom::ops::q8_code_matmul_kernel_detail;
    constexpr uint32_t X = get_compile_time_arg_val(0);
    constexpr uint32_t W = get_compile_time_arg_val(1);
    constexpr uint32_t PART = get_compile_time_arg_val(2);
    constexpr uint32_t S = 5;
    for (uint32_t n = 0; n < NT; ++n) {
        tile_regs_acquire();
        clear_dst_tile(2);
        for (uint32_t k = 0; k < KT; k += BLK) {
            if constexpr (!PINNED) {
                cb_wait_front(W, BLK);
                cb_wait_front(S, BLK);
            }
            for (uint32_t j = 0; j < BLK; ++j) {
                const uint32_t idx = PINNED ? n * KT + k + j : j;
                clear_dst_tile(0);
                reconfig_data_format_srca(W);
                matmul_init(X, W, 0);
                matmul_tiles(X, W, k + j, idx, 0);
                reconfig_data_format_srca(W, S);
                copy_init(S);
                copy_tile(S, idx, 1);
                apply_scale_accumulate(2, 0, 1);
            }
            if constexpr (!PINNED) {
                cb_pop_front(W, BLK);
                cb_pop_front(S, BLK);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(PART, 1);
        pack_reconfig_data_format(PART);
        pack_tile(2, PART);
        tile_regs_release();
        cb_push_back(PART, 1);
    }
}
