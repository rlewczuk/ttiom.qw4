// SPDX-License-Identifier: Apache-2.0

// bfp4_slot_matmul compute (TRISC): fp32 Dest accumulation, native Bfp4_b W in kn orientation
// (transpose = 0, matching N-grouped Tensix-layout GPTQ), zero SFPU decode.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t cb_w = get_compile_time_arg_val(0);
constexpr uint32_t cb_x = get_compile_time_arg_val(1);
constexpr uint32_t cb_part = get_compile_time_arg_val(2);
constexpr uint32_t cb_out = get_compile_time_arg_val(3);
constexpr uint32_t cb_count = get_compile_time_arg_val(4);
constexpr uint32_t kb = get_compile_time_arg_val(5);
constexpr uint32_t nb = get_compile_time_arg_val(6);
constexpr uint32_t mt = get_compile_time_arg_val(7);
constexpr uint32_t nt = get_compile_time_arg_val(8);
constexpr uint32_t num_cores = get_compile_time_arg_val(9);
constexpr uint32_t shared = get_compile_time_arg_val(10);
constexpr uint32_t group_parallel = get_compile_time_arg_val(11);
constexpr uint32_t max_part_cols = get_compile_time_arg_val(12);

inline uint32_t first_item(uint32_t u, uint32_t core) {
    return (core + num_cores - ((u * nt) % num_cores)) % num_cores;
}
inline uint32_t item_count(uint32_t first) { return first < nt ? ((nt - 1 - first) / num_cores) + 1 : 0; }

inline void matmul_item(uint32_t b) {
    cb_wait_front(cb_w, kb);
    tile_regs_acquire();
    if (b > 0) {
        reconfig_data_format_srca(cb_part);
        copy_init(cb_part);
        cb_wait_front(cb_part, mt);
        for (uint32_t m = 0; m < mt; ++m) {
            copy_tile(cb_part, m, m);
        }
        cb_pop_front(cb_part, mt);
    }
    reconfig_data_format<SrcOrder::Reverse>(cb_x, cb_w);
    matmul_init(cb_x, cb_w, 0);  // kn orientation: no B transpose
    for (uint32_t k = 0; k < kb; ++k) {
        for (uint32_t m = 0; m < mt; ++m) {
            matmul_tiles(cb_x, cb_w, (m * kb) + k, k, m);
        }
    }
    tile_regs_commit();
    cb_pop_front(cb_w, kb);
    const uint32_t out = b + 1 == nb ? cb_out : cb_part;
    cb_reserve_back(out, mt);
    tile_regs_wait();
    pack_reconfig_data_format(out);
    for (uint32_t m = 0; m < mt; ++m) {
        pack_tile(m, out);
    }
    tile_regs_release();
    cb_push_back(out, mt);
}

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    cb_wait_front(cb_count, 1);
    const uint32_t units = read_tile_value(cb_count, 0, 0);
    cb_pop_front(cb_count, 1);
    constexpr uint32_t block_tiles = mt * kb;
    compute_kernel_hw_startup(cb_x, cb_w);

    if constexpr (group_parallel != 0) {
        const uint32_t total = units * nt;
        const uint32_t base = total / num_cores;
        const uint32_t rem = total % num_cores;
        const uint32_t start = (core * base) + (core < rem ? core : rem);
        const uint32_t end = start + base + (core < rem ? 1U : 0U);
        uint32_t g = start;
        while (g < end) {
            const uint32_t c0 = g % nt;
            uint32_t span = nt - c0;
            if (span > end - g) {
                span = end - g;
            }
            if constexpr (nb > 1) {
                if (span > max_part_cols) {
                    span = max_part_cols;
                }
            }
            for (uint32_t b = 0; b < nb; ++b) {
                cb_wait_front(cb_x, block_tiles);
                for (uint32_t i = 0; i < span; ++i) {
                    matmul_item(b);
                }
                cb_pop_front(cb_x, block_tiles);
            }
            g += span;
        }
        return;
    }

    bool need_x = false;
    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t n_items = item_count(first_item(u, core));
        const bool new_x = shared == 0 || u == 0;
        const bool last_x = shared == 0 || u + 1 == units;
        if (new_x) {
            need_x = true;
        }
        for (uint32_t b = 0; b < nb; ++b) {
            for (uint32_t i = 0; i < n_items; ++i) {
                if (need_x) {
                    cb_wait_front(cb_x, block_tiles);
                    need_x = false;
                }
                matmul_item(b);
            }
            if (nb > 1 || last_x) {
                if (need_x) {
                    cb_wait_front(cb_x, block_tiles);
                }
                cb_pop_front(cb_x, block_tiles);
                need_x = b + 1 < nb;
            }
        }
    }
}
