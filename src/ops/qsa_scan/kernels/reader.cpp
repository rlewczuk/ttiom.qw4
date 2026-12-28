// SPDX-License-Identifier: Apache-2.0
// NCRISC (NOC_0): root core (0,0) reads dynamic metadata (kv_start, kv_len, optional live_rows_table,
// row_kv_len) once and 2D-multicasts {start_tile, end_tile, write_rows} + row_kv_len to the compute grid,
// then reads ix_q once (Face 0+1 only when 1 <= write_rows <= 4) and 2D-multicasts cb_q. Active cores
// fill cb_w (BF16 mode) and stream pooled_keys in batches of B = 4 k-tiles.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kBf16TileBytes = 2048U;
constexpr uint32_t kBfp8TileBytes = 1088U;
constexpr uint32_t kQTiles = 16U;
constexpr uint32_t kDimTiles = 4U;
constexpr uint32_t kRows = 32U;
constexpr uint32_t kMetaMcastBytes = 192U;

inline __attribute__((always_inline)) void wait_l1_store(uint32_t addr) {
    asm volatile("fence" ::: "memory");
    uint32_t value = *reinterpret_cast<const volatile uint32_t*>(addr & ~3U);
    asm volatile("mv %0, %0" : "+r"(value) : : "memory");
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_Q = get_compile_time_arg_val(0);
    constexpr uint32_t CB_K = get_compile_time_arg_val(1);
    constexpr uint32_t CB_W = get_compile_time_arg_val(2);
    constexpr uint32_t CB_META_TRISC = get_compile_time_arg_val(3);
    constexpr uint32_t CB_META_BRISC = get_compile_time_arg_val(4);
    constexpr uint32_t CB_META_SCRATCH = get_compile_time_arg_val(5);
    constexpr uint32_t CB_META_MCAST = get_compile_time_arg_val(6);
    constexpr uint32_t FP32_SCORES = get_compile_time_arg_val(7);
    constexpr uint32_t KEYS_IS_BFP8 = get_compile_time_arg_val(8);
    constexpr uint32_t GRID_X = get_compile_time_arg_val(9);
    constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(10);
    constexpr uint32_t MC_X0 = get_compile_time_arg_val(11);
    constexpr uint32_t MC_Y0 = get_compile_time_arg_val(12);
    constexpr uint32_t MC_X1 = get_compile_time_arg_val(13);
    constexpr uint32_t MC_Y1 = get_compile_time_arg_val(14);
    constexpr uint32_t SEM_META = get_compile_time_arg_val(15);
    constexpr uint32_t SEM_Q = get_compile_time_arg_val(16);
    constexpr uint32_t SEM_ONE = get_compile_time_arg_val(17);

    constexpr auto q_args = TensorAccessorArgs<18>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto kv_start_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto kv_len_args = TensorAccessorArgs<kv_start_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<kv_len_args.next_compile_time_args_offset()>();
    constexpr auto row_len_args = TensorAccessorArgs<live_args.next_compile_time_args_offset()>();

    constexpr uint32_t kBatchTiles = 4U;
    constexpr uint32_t kTileBytes = (KEYS_IS_BFP8 != 0U) ? kBfp8TileBytes : kBf16TileBytes;

    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t kv_start_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t kv_len_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t row_len_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t total_keys_t = get_common_arg_val<uint32_t>(6);
    const uint32_t kv_start_page = get_common_arg_val<uint32_t>(7);
    const uint32_t kv_len_page = get_common_arg_val<uint32_t>(8);
    const uint32_t live_page = get_common_arg_val<uint32_t>(9);
    const uint32_t row_len_page = get_common_arg_val<uint32_t>(10);
    const uint32_t has_live_rows = get_common_arg_val<uint32_t>(11);
    const uint32_t head_weight_bf16_pair = get_common_arg_val<uint32_t>(12);

    const uint32_t cid =
        static_cast<uint32_t>(get_absolute_logical_y()) * GRID_X + static_cast<uint32_t>(get_absolute_logical_x());

    const uint32_t sem_meta_addr = get_semaphore(SEM_META);
    const uint32_t sem_q_addr = get_semaphore(SEM_Q);
    const uint32_t sem_one_addr = get_semaphore(SEM_ONE);
    auto* sem_meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_meta_addr);
    auto* sem_q = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_q_addr);

    const uint32_t meta_mcast_l1 = get_write_ptr(CB_META_MCAST);

    // 1. Root core (0,0) reads metadata + row_kv_len once and 2D-multicasts to all non-root cores.
    uint32_t global_start_tile = 0U;
    uint32_t global_end_tile = 0U;
    uint32_t global_write_rows = 0U;
    {
        DeviceZoneScopedN("qsa_scan_meta");
        if (cid == 0U) {
            const auto kv_start_acc = TensorAccessor(kv_start_args, kv_start_addr, kv_start_page);
            const auto kv_len_acc = TensorAccessor(kv_len_args, kv_len_addr, kv_len_page);
            const auto row_len_acc = TensorAccessor(row_len_args, row_len_addr, row_len_page);
            const uint32_t scratch = get_write_ptr(CB_META_SCRATCH);
            noc_async_read(kv_start_acc.get_noc_addr(0), scratch + 0U, 4U);
            noc_async_read(kv_len_acc.get_noc_addr(0), scratch + 64U, 4U);
            if (has_live_rows != 0U) {
                const auto live_acc = TensorAccessor(live_args, live_addr, live_page);
                noc_async_read(live_acc.get_noc_addr(0), scratch + 128U, 4U);
            }
            noc_async_read(row_len_acc.get_noc_addr(0), meta_mcast_l1 + 64U, kRows * sizeof(uint32_t));
            noc_async_read_barrier();
            invalidate_l1_cache();

            const uint32_t raw_start = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch + 0U);
            const uint32_t raw_len = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch + 64U);
            uint32_t write_rows = kRows;
            if (has_live_rows != 0U) {
                const uint32_t m_live = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch + 128U);
                if (m_live == 0U) {
                    write_rows = 0U;
                } else if (m_live <= 16U) {
                    write_rows = m_live;
                }
            }

            if (write_rows != 0U && raw_len > raw_start && total_keys_t > 0U) {
                const uint32_t start_tile = raw_start / 32U;
                const uint32_t clamped_len = (raw_len < total_keys_t) ? raw_len : total_keys_t;
                const uint32_t end_tile = (clamped_len == 0U) ? 0U : (1U + (clamped_len - 1U) / 32U);
                if (end_tile > start_tile) {
                    global_start_tile = start_tile;
                    global_end_tile = end_tile;
                    global_write_rows = write_rows;
                }
            }

            auto* meta_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_mcast_l1);
            meta_p[0] = global_start_tile;
            meta_p[1] = global_end_tile;
            meta_p[2] = global_write_rows;
            wait_l1_store(meta_mcast_l1 + 8U);

            if constexpr (TOTAL_CORES > 1U) {
                const uint64_t mc_meta = get_noc_multicast_addr(MC_X0, MC_Y0, MC_X1, MC_Y1, meta_mcast_l1);
                const uint64_t mc_sem_meta = get_noc_multicast_addr(MC_X0, MC_Y0, MC_X1, MC_Y1, sem_meta_addr);
                noc_async_write_multicast(meta_mcast_l1, mc_meta, kMetaMcastBytes, TOTAL_CORES - 1U, true);
                noc_semaphore_set_multicast(sem_one_addr, mc_sem_meta, TOTAL_CORES - 1U, false);
            }
        } else {
            noc_semaphore_wait(sem_meta, 1U);
            noc_semaphore_set(sem_meta, 0U);
            invalidate_l1_cache();
            const auto* meta_p = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_mcast_l1);
            global_start_tile = meta_p[0];
            global_end_tile = meta_p[1];
            global_write_rows = meta_p[2];
        }
    }

    // 2. Partition global span [global_start_tile, global_end_tile) contiguously across cores.
    uint32_t my_start = 0U;
    uint32_t my_end = 0U;
    uint32_t my_write_rows = 0U;
    const bool global_active = (global_write_rows != 0U && global_end_tile > global_start_tile);
    if (global_active) {
        const uint32_t total_tiles = global_end_tile - global_start_tile;
        const uint32_t base = total_tiles / TOTAL_CORES;
        const uint32_t rem = total_tiles % TOTAL_CORES;
        const uint32_t my_tiles = base + (cid < rem ? 1U : 0U);
        if (my_tiles > 0U) {
            const uint32_t my_off = cid * base + (cid < rem ? cid : rem);
            my_start = global_start_tile + my_off;
            my_end = my_start + my_tiles;
            my_write_rows = global_write_rows;
        }
    }

    // 3. Publish mailbox to TRISC and BRISC (row_kv_len is already live in CB_META_MCAST + 64).
    cb_reserve_back(CB_META_TRISC, 1);
    const uint32_t trisc_l1 = get_write_ptr(CB_META_TRISC);
    auto* trisc_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(trisc_l1);
    trisc_p[0] = my_start;
    trisc_p[1] = my_end;
    trisc_p[2] = my_write_rows;
    wait_l1_store(trisc_l1 + 8U);
    cb_push_back(CB_META_TRISC, 1);

    cb_reserve_back(CB_META_BRISC, 1);
    const uint32_t brisc_l1 = get_write_ptr(CB_META_BRISC);
    auto* brisc_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(brisc_l1);
    brisc_p[0] = my_start;
    brisc_p[1] = my_end;
    brisc_p[2] = my_write_rows;
    wait_l1_store(brisc_l1 + 8U);
    cb_push_back(CB_META_BRISC, 1);

    if (!global_active) {
        if constexpr (TOTAL_CORES > 1U) {
            if (cid == 0U) {
                noc_async_write_barrier();
            }
        }
        return;
    }

    // 4. Root reads ix_q once and 2D-multicasts cb_q; active cores overlap K0 DRAM reads + cb_w L1 fill.
    const auto k_acc = TensorAccessor(k_args, k_addr, kTileBytes);
    uint64_t k_bank_addr[8];
    uint32_t k_stride = 0U;
    if constexpr (k_args.is_dram && NUM_DRAM_BANKS == 8U) {
        for (uint32_t b = 0U; b < 8U; ++b) {
            k_bank_addr[b] = k_acc.get_noc_addr(b, 0U);
        }
        k_stride = static_cast<uint32_t>(k_acc.get_noc_addr(8U, 0U)) - static_cast<uint32_t>(k_bank_addr[0]);
    }
    auto issue_k_batch = [&](uint32_t first_page, uint32_t n_tiles, uint32_t dst) __attribute__((always_inline)) {
        if constexpr (k_args.is_dram && NUM_DRAM_BANKS == 8U) {
            for (uint32_t i = 0U; i < n_tiles; ++i) {
                const uint32_t p = first_page + i;
                noc_async_read(k_bank_addr[p & 7U] + (p >> 3U) * k_stride, dst + i * kTileBytes, kTileBytes);
            }
        } else {
            for (uint32_t i = 0U; i < n_tiles; ++i) {
                noc_async_read_page(first_page + i, k_acc, dst + i * kTileBytes);
            }
        }
    };
    uint32_t n0 = 0U;

    {
        DeviceZoneScopedN("qsa_scan_q_k0");
        if (cid == 0U) {
            const auto q_acc = TensorAccessor(q_args, q_addr, kBf16TileBytes);
            cb_reserve_back(CB_Q, kQTiles);
            const uint32_t q_base = get_write_ptr(CB_Q);
            const uint32_t q_read_bytes = (global_write_rows <= 16U) ? 1024U : kBf16TileBytes;
            for (uint32_t i = 0; i < kQTiles; ++i) {
                noc_async_read(q_acc.get_noc_addr(i), q_base + i * kBf16TileBytes, q_read_bytes);
            }
            noc_async_read_barrier();

            if constexpr (TOTAL_CORES > 1U) {
                const uint64_t mc_q = get_noc_multicast_addr(MC_X0, MC_Y0, MC_X1, MC_Y1, q_base);
                const uint64_t mc_sem_q = get_noc_multicast_addr(MC_X0, MC_Y0, MC_X1, MC_Y1, sem_q_addr);
                noc_async_write_multicast(q_base, mc_q, kQTiles * kBf16TileBytes, TOTAL_CORES - 1U, true);
                noc_semaphore_set_multicast(sem_one_addr, mc_sem_q, TOTAL_CORES - 1U, false);
            }
            cb_push_back(CB_Q, kQTiles);
        } else {
            if (my_write_rows == 0U || my_start >= my_end) {
                // Idle core: drain Q multicast semaphore so trace replay starts with sem_q == 0.
                noc_semaphore_wait(sem_q, 1U);
                noc_semaphore_set(sem_q, 0U);
                return;
            }
            cb_reserve_back(CB_Q, kQTiles);
        }

        // Shared active-core path (cid == 0 always has >= 1 tile when global_active is true).
        n0 = (my_start + kBatchTiles <= my_end) ? kBatchTiles : (my_end - my_start);
        const uint32_t n0_tiles = n0 * kDimTiles;
        cb_reserve_back(CB_K, n0_tiles);
        const uint32_t k0_base = get_write_ptr(CB_K);
        const uint32_t first_page0 = my_start * kDimTiles;
        issue_k_batch(first_page0, n0_tiles, k0_base);

        if constexpr (FP32_SCORES == 0U) {
            cb_reserve_back(CB_W, 1);
            const uint32_t w_l1 = get_write_ptr(CB_W);
            auto* w_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1);
            for (uint32_t i = 0; i < (kBf16TileBytes / 4U); ++i) {
                w_p[i] = head_weight_bf16_pair;
            }
            wait_l1_store(w_l1 + kBf16TileBytes - 4U);
            cb_push_back(CB_W, 1);
        }

        if (cid != 0U) {
            noc_semaphore_wait(sem_q, 1U);
            noc_semaphore_set(sem_q, 0U);
            cb_push_back(CB_Q, kQTiles);
        }

        noc_async_read_barrier();
        cb_push_back(CB_K, n0_tiles);
    }

    // 5. Stream remaining pooled_keys batches (double-buffered cb_k).
    {
        DeviceZoneScopedN("qsa_scan_k_stream");
        for (uint32_t kt = my_start + n0; kt < my_end; kt += kBatchTiles) {
            const uint32_t n = (kt + kBatchTiles <= my_end) ? kBatchTiles : (my_end - kt);
            const uint32_t n_tiles = n * kDimTiles;
            cb_reserve_back(CB_K, n_tiles);
            const uint32_t dst = get_write_ptr(CB_K);
            const uint32_t first_page = kt * kDimTiles;
            issue_k_batch(first_page, n_tiles, dst);
            noc_async_read_barrier();
            cb_push_back(CB_K, n_tiles);
        }
    }

    if constexpr (TOTAL_CORES > 1U) {
        if (cid == 0U) {
            noc_async_write_barrier();
        }
    }
}
