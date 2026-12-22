// SPDX-License-Identifier: Apache-2.0
// TRISC compute kernel for gr_down:
//   Phase 1 (all 16 workers): split-K FP32 DST matmul over KT_PER_WORKER K-tiles for each n in [0, NT),
//                             packing FP32 partial to CB_PART.
//   Phase 2 (reducers 0..NT-1): fixed-order cid = 0..TOTAL_CORES-1 FP32 reduction from CB_RECV
//                               (UnpackToDestFp32), followed by SiLU (n < 8) or 2*sigmoid (n == 8).

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
namespace ttiom_gr_down {

using sfpi::dst_reg;
using sfpi::vFloat;

// Adds DST tiles 1..batch into DST tile 0 in ascending order for rows 0..3 of all 32 columns
// (Face 0 entries 0,1 and Face 1 entries 8,9; each FP32 tile occupies 32 dst_reg rows).
template <int BATCH>
inline void add_live4_batch() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat acc = dst_reg[r];
        if constexpr (BATCH >= 1) {
            acc = acc + vFloat(dst_reg[32 + r]);
        }
        if constexpr (BATCH >= 2) {
            acc = acc + vFloat(dst_reg[64 + r]);
        }
        if constexpr (BATCH >= 3) {
            acc = acc + vFloat(dst_reg[96 + r]);
        }
        dst_reg[r] = acc;
    }
}

}  // namespace ttiom_gr_down
#endif

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_W = get_compile_time_arg_val(1);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(2);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(3);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(4);
    constexpr uint32_t NT = get_compile_time_arg_val(5);
    constexpr uint32_t KT_PER_WORKER = get_compile_time_arg_val(6);
    constexpr uint32_t BLK_K = get_compile_time_arg_val(7);
    constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(8);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(9);
    constexpr uint32_t CB_LIVE_SCRATCH = get_compile_time_arg_val(10);

    [[maybe_unused]] constexpr uint32_t CHUNKS_PER_N = KT_PER_WORKER / BLK_K;
    constexpr uint32_t TWO_F32_BITS = 0x40000000U;  // 2.0f

    const uint32_t reduce_n = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(CB_W, CB_IN0, CB_PART);
    matmul_init(CB_IN0, CB_W, 0);
    pack_reconfig_data_format(CB_PART);
    cb_wait_front(CB_IN0, KT_PER_WORKER);

    // Phase 1: split-K matmul producing NT FP32 partial tiles.
    {
        DeviceZoneScopedN("gr_down_mm");
#ifdef GR_Q8
        gr_q8_partials<NT, KT_PER_WORKER, BLK_K, false>();
#else
        for (uint32_t ni = 0; ni < NT; ++ni) {
            tile_regs_acquire();
            for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
                const uint32_t k0 = c * BLK_K;
                cb_wait_front(CB_W, BLK_K);
                for (uint32_t j = 0; j < BLK_K; ++j) {
                    matmul_tiles(CB_IN0, CB_W, k0 + j, j, 0);
                }
                cb_pop_front(CB_W, BLK_K);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(CB_PART, 1);
            pack_tile(0, CB_PART);
            tile_regs_release();
            cb_push_back(CB_PART, 1);
        }
#endif
    }

    cb_pop_front(CB_IN0, KT_PER_WORKER);

    // Phase 2: fixed-order FP32 split-K reduction + fused SiLU / 2*sigmoid epilogue.
    if (reduce_n < NT) {
        DeviceZoneScopedN("gr_down_reduce");
        uint32_t m_live = 32;
        if constexpr (HAS_LIVE_ROWS == 1) {
            cb_wait_front(CB_LIVE_SCRATCH, 1);
            const uint32_t lr_addr = get_tile_address(CB_LIVE_SCRATCH, 0);
            m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lr_addr);
            cb_pop_front(CB_LIVE_SCRATCH, 1);
        }
        const bool live_face_fast = (m_live >= 1U && m_live <= 4U);

        cb_wait_front(CB_RECV, TOTAL_CORES);
        cb_reserve_back(CB_OUT, 1);
        tile_regs_acquire();

        reconfig_data_format_srca(CB_RECV);
        copy_init(CB_RECV);
        copy_tile(CB_RECV, 0, 0);
        uint32_t cid = 1;
        while (cid < TOTAL_CORES) {
            const uint32_t batch = (TOTAL_CORES - cid >= 3U) ? 3U : (TOTAL_CORES - cid);
            if (cid > 1) {
                copy_init(CB_RECV);
            }
            for (uint32_t j = 0; j < batch; ++j) {
                copy_tile(CB_RECV, cid + j, 1 + j);
            }
            if (live_face_fast) {
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                if (batch == 3U) {
                    MATH(
                        (_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_down::add_live4_batch<3>, 0, VectorMode::None)));
                } else if (batch == 2U) {
                    MATH(
                        (_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_down::add_live4_batch<2>, 0, VectorMode::None)));
                } else {
                    MATH(
                        (_llk_math_eltwise_unary_sfpu_params_(ttiom_gr_down::add_live4_batch<1>, 0, VectorMode::None)));
                }
            } else {
                add_binary_tile_init();
                for (uint32_t j = 0; j < batch; ++j) {
                    add_binary_tile(0, 1 + j, 0);
                }
            }
            cid += batch;
        }

        if (reduce_n < 8) {
            silu_tile_init();
            if (live_face_fast) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ckernel::sfpu::calculate_silu<DST_ACCUM_MODE, 2>, 0, VectorMode::R)));
            } else {
                silu_tile(0);
            }
        } else {
            sigmoid_tile_init<false>();
            if (live_face_fast) {
                sigmoid_tile<VectorMode::R, false, DST_ACCUM_MODE>(0);
            } else {
                sigmoid_tile<VectorMode::RC, false>(0);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, TWO_F32_BITS);
        }

        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        pack_tile(0, CB_OUT);
        tile_regs_release();
        cb_push_back(CB_OUT, 1);
        cb_pop_front(CB_RECV, TOTAL_CORES);
    }
}
