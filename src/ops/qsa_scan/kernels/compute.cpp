// SPDX-License-Identifier: Apache-2.0
// TRISC: computes QSA indexer scores over [my_start, my_end) in batches of B = 4 k-tiles.
//   FP32_SCORES == 0 (Exact): HiFi2, BF16 Dest, matmul_block + packer ReLU -> cb_qk, then
//     mul_tiles_bcast_cols (ELWMUL, acc_to_dest=1) + packer L1-acc in strict head order h = 0..3 -> cb_acc
//     (matches indexer_score_dsa's default head_group_size=1 path bitwise; DEST-MAC across heads diverges by 1 ULP).
//   FP32_SCORES == 1 (Numeric): HiFi4, FP32 Dest, matmul_block -> SFPI FP32 ReLU + 4-head sum ->
//     mul_unary_tile (full 32-bit float head_weight) -> pack FP32 dst[0] to cb_acc.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
namespace ttiom_qsa_scan {

using sfpi::dst_reg;
using sfpi::vFloat;

inline vFloat relu_fp32(vFloat x) {
    v_if(x <= 0.0f) { x = 0.0f; }
    v_endif;
    return x;
}

// Fast path (1 <= write_rows <= 4): rows 0..3 of all 32 cols live in dst_reg indices {0, 1, 8, 9}.
inline void relu_sum4_live4() {
    constexpr int idxs[4] = {0, 1, 8, 9};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int r = idxs[i];
        vFloat s = relu_fp32(dst_reg[r]);
        s = s + relu_fp32(dst_reg[32 + r]);
        s = s + relu_fp32(dst_reg[64 + r]);
        s = s + relu_fp32(dst_reg[96 + r]);
        dst_reg[r] = s;
    }
}

// Half-tile path (5 <= write_rows <= 16): rows 0..15 live in Faces 0 and 1 (dst_reg indices 0..15).
inline void relu_sum4_live16() {
    for (int r = 0; r < 16; ++r) {
        vFloat s = relu_fp32(dst_reg[r]);
        s = s + relu_fp32(dst_reg[32 + r]);
        s = s + relu_fp32(dst_reg[64 + r]);
        s = s + relu_fp32(dst_reg[96 + r]);
        dst_reg[r] = s;
    }
}

// Full 32-row path: ReLU + sum across all 4 heads in FP32 Dest [0..3] into dst[0].
inline void relu_sum4_all() {
    for (int r = 0; r < 32; ++r) {
        vFloat s = relu_fp32(dst_reg[r]);
        s = s + relu_fp32(dst_reg[32 + r]);
        s = s + relu_fp32(dst_reg[64 + r]);
        s = s + relu_fp32(dst_reg[96 + r]);
        dst_reg[r] = s;
    }
}

}  // namespace ttiom_qsa_scan
#endif

namespace {

constexpr uint32_t kHeads = 4U;
constexpr uint32_t kDimTiles = 4U;
constexpr uint32_t kQTiles = kHeads * kDimTiles;

template <uint32_t CB_Q, uint32_t CB_K, uint32_t CB_QK, uint32_t CB_W, uint32_t CB_ACC>
inline void set_matmul_mode() {
    reconfig_data_format_srca(CB_QK, CB_K);
    pack_reconfig_l1_acc(0);
    matmul_block_init(CB_Q, CB_K, 1 /*transpose k*/, 1 /*ct_dim*/, kHeads /*rt_dim*/, kDimTiles /*kt_dim*/);
    pack_relu_config(ReluConfig::zero());
}

template <uint32_t CB_Q, uint32_t CB_K, uint32_t CB_QK, uint32_t CB_W, uint32_t CB_ACC>
inline void set_mul_mode() {
    pack_relu_config(ReluConfig::none());
    reconfig_data_format_srca(CB_K, CB_QK);
    mul_bcast_cols_init(CB_QK, CB_W);
    MATH((llk_math_eltwise_binary_init<ckernel::EltwiseBinaryType::ELWMUL, ckernel::BroadcastType::COL, MATH_FIDELITY>(
        CB_QK, CB_W, 1 /*acc_to_dest*/)));
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_Q = get_compile_time_arg_val(0);
    constexpr uint32_t CB_K = get_compile_time_arg_val(1);
    constexpr uint32_t CB_QK = get_compile_time_arg_val(2);
    constexpr uint32_t CB_W = get_compile_time_arg_val(3);
    constexpr uint32_t CB_ACC = get_compile_time_arg_val(4);
    constexpr uint32_t CB_META_TRISC = get_compile_time_arg_val(5);
    constexpr uint32_t FP32_SCORES = get_compile_time_arg_val(6);
    constexpr uint32_t kBatchTiles = 4U;

    cb_wait_front(CB_META_TRISC, 1);
    const uint32_t my_start = read_tile_value(CB_META_TRISC, 0, 0);
    const uint32_t my_end = read_tile_value(CB_META_TRISC, 0, 1);
    const uint32_t write_rows = read_tile_value(CB_META_TRISC, 0, 2);
    cb_pop_front(CB_META_TRISC, 1);

    if (write_rows == 0U || my_start >= my_end) {
        return;
    }

    if constexpr (FP32_SCORES != 0U) {
        const uint32_t head_weight_fp32_bits = get_common_arg_val<uint32_t>(0);
        const bool live_fast = (write_rows <= 4U);
        const bool half_live = (write_rows <= 16U);

        compute_kernel_hw_startup<SrcOrder::Reverse>(CB_Q, CB_K, CB_ACC);
        matmul_block_init(CB_Q, CB_K, 1 /*transpose k*/, 1 /*ct_dim*/, kHeads /*rt_dim*/, kDimTiles /*kt_dim*/);
        binop_with_scalar_tile_init();
        cb_wait_front(CB_Q, kQTiles);

        {
            DeviceZoneScopedN("qsa_scan_compute_fp32");
            for (uint32_t kt = my_start; kt < my_end; kt += kBatchTiles) {
                const uint32_t n = (kt + kBatchTiles <= my_end) ? kBatchTiles : (my_end - kt);
                const uint32_t n_tiles = n * kDimTiles;

                cb_wait_front(CB_K, n_tiles);
                cb_reserve_back(CB_ACC, n);
                for (uint32_t c = 0; c < n; ++c) {
                    tile_regs_acquire();
                    for (uint32_t d = 0; d < kDimTiles; ++d) {
                        matmul_block(
                            CB_Q,
                            CB_K,
                            d /*q_base*/,
                            c * kDimTiles + d /*k_base*/,
                            0 /*idst*/,
                            1 /*transpose k*/,
                            1 /*ct_dim*/,
                            kHeads /*rt_dim*/,
                            kDimTiles /*kt_dim*/);
                    }
                    if (live_fast) {
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            ttiom_qsa_scan::relu_sum4_live4, 0, VectorMode::None)));
                    } else if (half_live) {
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            ttiom_qsa_scan::relu_sum4_live16, 0, VectorMode::None)));
                    } else {
                        MATH(
                            (_llk_math_eltwise_unary_sfpu_params_(ttiom_qsa_scan::relu_sum4_all, 0, VectorMode::None)));
                    }
                    mul_unary_tile(0, head_weight_fp32_bits);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_block(0, CB_ACC, 1);
                    tile_regs_release();
                }
                cb_push_back(CB_ACC, n);
                cb_pop_front(CB_K, n_tiles);
            }
        }

        cb_pop_front(CB_Q, kQTiles);
        return;
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_Q, CB_K, CB_QK);
    cb_wait_front(CB_Q, kQTiles);
    cb_wait_front(CB_W, 1);

    {
        DeviceZoneScopedN("qsa_scan_compute_bf16");
        for (uint32_t kt = my_start; kt < my_end; kt += kBatchTiles) {
            const uint32_t n = (kt + kBatchTiles <= my_end) ? kBatchTiles : (my_end - kt);
            const uint32_t n_tiles = n * kDimTiles;

            cb_wait_front(CB_K, n_tiles);

            // Phase 1: matmul + packer ReLU for all n k-tiles into cb_qk (2 k-tiles = 8 Dest tiles per acquire).
            set_matmul_mode<CB_Q, CB_K, CB_QK, CB_W, CB_ACC>();
            cb_reserve_back(CB_QK, n * kHeads);
            for (uint32_t c = 0; c < n;) {
                const uint32_t pair = (c + 1U < n) ? 2U : 1U;
                tile_regs_acquire();
                for (uint32_t d = 0; d < kDimTiles; ++d) {
                    matmul_block(
                        CB_Q,
                        CB_K,
                        d /*q_base*/,
                        c * kDimTiles + d /*k_base*/,
                        0 /*idst*/,
                        1 /*transpose k*/,
                        1 /*ct_dim*/,
                        kHeads /*rt_dim*/,
                        kDimTiles /*kt_dim*/);
                }
                if (pair == 2U) {
                    for (uint32_t d = 0; d < kDimTiles; ++d) {
                        matmul_block(
                            CB_Q,
                            CB_K,
                            d /*q_base*/,
                            (c + 1U) * kDimTiles + d /*k_base*/,
                            kHeads /*idst*/,
                            1 /*transpose k*/,
                            1 /*ct_dim*/,
                            kHeads /*rt_dim*/,
                            kDimTiles /*kt_dim*/);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_block(0, CB_QK, pair * kHeads);
                tile_regs_release();
                c += pair;
            }
            cb_push_back(CB_QK, n * kHeads);
            cb_pop_front(CB_K, n_tiles);

            // Phase 2: bcast-col mul by head_weight + strict head-order hardware packer L1 accumulation.
            // Matches indexer_score_dsa's default head_group_size=1 execution (chunk_heads=1 + pack_reconfig_l1_acc
            // for h > 0) bitwise; accumulating all 4 heads in DEST diverges by 1 ULP on ~5% of elements.
            set_mul_mode<CB_Q, CB_K, CB_QK, CB_W, CB_ACC>();
            cb_wait_front(CB_QK, n * kHeads);
            cb_reserve_back(CB_ACC, n);
            for (uint32_t h = 0; h < kHeads; ++h) {
                for (uint32_t c0 = 0; c0 < n; c0 += 8U) {
                    const uint32_t m = (c0 + 8U <= n) ? 8U : (n - c0);
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < m; ++j) {
                        mul_tiles_bcast_cols(CB_QK, CB_W, (c0 + j) * kHeads + h, 0, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    if (c0 == 0U) {
                        pack_reconfig_l1_acc(h > 0U ? 1U : 0U);
                    }
                    for (uint32_t j = 0; j < m; ++j) {
                        pack_tile<true>(j, CB_ACC, c0 + j);
                    }
                    tile_regs_release();
                }
            }
            pack_reconfig_l1_acc(0);
            cb_push_back(CB_ACC, n);
            cb_pop_front(CB_QK, n * kHeads);
        }
    }

    cb_pop_front(CB_Q, kQTiles);
    cb_pop_front(CB_W, 1);
}
