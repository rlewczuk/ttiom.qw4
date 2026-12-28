// SPDX-License-Identifier: Apache-2.0
//
// NCRISC (NOC_0) bank-local K-sharded DRAM weight reader for router_proj.
// Adapted from:
// - src.ref/tensix-kernels @ bee5b52e26cae4ab53eaf687013517088f8be0f5 (moe/kernels/moe_router_fused_reader.cpp,
//   Apache-2.0, Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.)
// - src.ref/tenstorrent/qwen4-35b-p150x1-4 @ cf231d1652151cb8c67df40687ffa24e0b219320 (port/kernels_rt9/rt9_dm.cpp,
//   Apache-2.0, SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.)
// Changes: worker-contiguous K-sharded WIDTH_SHARDED DRAM layout, NS subblocks of SBW N-tiles (BF16 or BFP8_b),
// plain noc_async_read_barrier() (avoiding short-job TRID stale-L1 bug), and dynamic worker bank assignment.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t CB_W = get_compile_time_arg_val(0);
    constexpr uint32_t NS = get_compile_time_arg_val(1);
    constexpr uint32_t SBW = get_compile_time_arg_val(2);
    constexpr uint32_t KT_PER_WORKER = get_compile_time_arg_val(3);
    constexpr uint32_t W_TILE_BYTES = get_compile_time_arg_val(4);
    constexpr uint32_t CORES_PER_BANK = get_compile_time_arg_val(5);
    constexpr uint32_t NT = get_compile_time_arg_val(6);
    constexpr uint32_t USE_RECT = get_compile_time_arg_val(7);
    constexpr uint32_t RECT_X0 = get_compile_time_arg_val(8);
    constexpr uint32_t RECT_Y0 = get_compile_time_arg_val(9);
    constexpr uint32_t RECT_W = get_compile_time_arg_val(10);

    constexpr uint32_t SB_TILES = SBW * KT_PER_WORKER;
    constexpr uint32_t SB_BYTES = SB_TILES * W_TILE_BYTES;

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t cid = (USE_RECT != 0U) ? ((static_cast<uint32_t>(get_absolute_logical_y()) - RECT_Y0) * RECT_W +
                                             (static_cast<uint32_t>(get_absolute_logical_x()) - RECT_X0))
                                          : get_arg_val<uint32_t>(0);
    const uint32_t bank_id = cid / CORES_PER_BANK;
    const uint32_t worker_tile_base = (cid % CORES_PER_BANK) * NT * KT_PER_WORKER;

    DeviceZoneScopedN("router_proj_rd");
    uint32_t tile_off = worker_tile_base;
    for (uint32_t sb = 0; sb < NS; ++sb) {
        cb_reserve_back(CB_W, SB_TILES);
        const uint64_t dram_noc = get_noc_addr_from_bank_id<true>(bank_id, w_addr + tile_off * W_TILE_BYTES);
        noc_async_read(dram_noc, get_write_ptr(CB_W), SB_BYTES);
        noc_async_read_barrier();
        cb_push_back(CB_W, SB_TILES);
        tile_off += SB_TILES;
    }
}
