// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

// The writer still exchanges groups of four gates. Use Dest 0/1/2 for dot, scale and sum.
template <uint32_t ACT, uint32_t W, uint32_t PART, uint32_t KT, uint32_t NT, bool PINNED>
inline void project_q8() {
    using namespace ttiom::ops::q8_code_matmul_kernel_detail;
    uint32_t srca = W;
    for (uint32_t n = 0; n < NT; n += 2) {
        if constexpr (!PINNED) {
            cb_wait_front(W, 2 * KT);
        }
        cb_wait_front(CB_SCALE, 2 * KT);
        for (uint32_t i = 0; i < 2; ++i) {
            tile_regs_acquire();
            clear_dst_tile(2);
            for (uint32_t k = 0; k < KT; ++k) {
                clear_dst_tile(0);
                reconfig_data_format_srca(srca, W);
                matmul_init(ACT, W, 0);
                matmul_tiles(ACT, W, k, ((PINNED ? n : 0) + i) * KT + k, 0);
                reconfig_data_format_srca(W, CB_SCALE);
                srca = CB_SCALE;
                copy_init(CB_SCALE);
                copy_tile(CB_SCALE, i * KT + k, 1);
                apply_scale_accumulate(2, 0, 1);
            }
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false>(2);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(PART, 1);
            pack_tile(2, PART);
            tile_regs_release();
            cb_push_back(PART, 1);
        }
        cb_pop_front(CB_SCALE, 2 * KT);
        if constexpr (!PINNED) {
            cb_pop_front(W, 2 * KT);
        }
    }
}
