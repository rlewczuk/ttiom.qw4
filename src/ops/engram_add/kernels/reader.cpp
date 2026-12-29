// SPDX-License-Identifier: Apache-2.0
//
// ttiom engram_add: NCRISC (NOC_0) reader + tap assembler + history writer.
//   Startup:
//     1. Optionally reads M_live from live_rows_table into cb_live_scratch and publishes to TRISC.
//     2. Reads & inverts tap[0..2], hist[0..2], and write tables into cb_ncrisc_scratch.
//     3. Prefetches & widens norm_key_w, norm_query_w, norm_conv_w (row 0) and conv_w (rows 0..3) into FP32 CBs.
//   Per tile-row rt = 0 .. NUM_TILE_ROWS - 1:
//     4. Reads 4 tiles each of key, streams, value for tile-row rt (pushes to TRISC).
//     5. Issues async 512 B history reads for tile-row rt into hist_tmp (overlapped with TRISC Pass 1 + reduce).
//     6. On reducer (c == 0): waits for 16 partials (sem_partials), pushes cb_recv.
//        On all 64 workers: waits for multicast (gate, scale_n) (sem_scales), splits into cb_gate + cb_scale_n.
//     7. Scatters fetched history rows + zeroes empty tap rows into cb_tap (12 tiles).
//     8. Waits for cb_n (4 tiles) from TRISC, copies within-step taps from cb_n / n_prev into cb_tap,
//        buffers rows with write[r] != skip_row into hist_write_data/slot, saves cb_n -> n_prev (if R > 32),
//        pops cb_n, pushes cb_tap (12 tiles).
//   After all tile-rows finish reading history:
//     9. Flushes all buffered history writes to history DRAM (read-before-write guaranteed).

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t TILES_PER_WORKER = 4;
constexpr uint32_t CHUNKS = 16;
constexpr uint32_t STREAM_TILES = 64;
constexpr uint32_t TOTAL_TILES = 256;
constexpr uint32_t FP32_TILE_BYTES = 4096;
constexpr uint32_t BF16_TILE_BYTES = 2048;
constexpr uint32_t FP32_FACE_BYTES = 1024;
constexpr uint32_t FP32_ROW_BYTES = 64;
constexpr uint32_t WORKER_ROW_BYTES = 512;  // 128 fp32 cols
constexpr uint32_t SKIP_ROW = 0xFFFF'FFFFU;
constexpr uint32_t HIST_BIT = 0x8000'0000U;

constexpr uint32_t align64(uint32_t n) { return (n + 63U) & ~63U; }

// Byte offset of face 0 (cols 0..15) for row r in [0, 32) inside a 32x32 FP32 tile.
inline uint32_t tile_row_f0_off(uint32_t r) { return (r < 16U) ? (r * 64U) : (2048U + (r - 16U) * 64U); }

inline void noc_zero_tile_rows(
    uint32_t dst_tiles, uint32_t rl0, uint32_t len, uint32_t zero_slab_base, uint32_t local_x, uint32_t local_y) {
    const uint32_t df0 = tile_row_f0_off(rl0);
    const uint32_t df1 = df0 + FP32_FACE_BYTES;
    const uint32_t bytes = len * FP32_ROW_BYTES;
    const uint64_t zero_noc = get_noc_addr(local_x, local_y, zero_slab_base);
    for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
        const uint32_t dbase = dst_tiles + k * FP32_TILE_BYTES;
        noc_async_read(zero_noc, dbase + df0, bytes);
        noc_async_read(zero_noc, dbase + df1, bytes);
    }
}

inline void noc_copy_tile_rows(
    uint32_t dst_tiles,
    uint32_t dst_r,
    uint32_t src_tiles,
    uint32_t src_r,
    uint32_t len,
    uint32_t local_x,
    uint32_t local_y) {
    const uint32_t df0 = tile_row_f0_off(dst_r);
    const uint32_t df1 = df0 + FP32_FACE_BYTES;
    const uint32_t sf0 = tile_row_f0_off(src_r);
    const uint32_t sf1 = sf0 + FP32_FACE_BYTES;
    const uint32_t bytes = len * FP32_ROW_BYTES;
    for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
        const uint32_t dbase = dst_tiles + k * FP32_TILE_BYTES;
        const uint32_t sbase = src_tiles + k * FP32_TILE_BYTES;
        noc_async_read(get_noc_addr(local_x, local_y, sbase + sf0), dbase + df0, bytes);
        noc_async_read(get_noc_addr(local_x, local_y, sbase + sf1), dbase + df1, bytes);
    }
}

inline void noc_scatter_rm_to_tiles(
    uint32_t tiles_base, uint32_t r, uint32_t rm_base, uint32_t local_x, uint32_t local_y) {
    const uint32_t f0 = tile_row_f0_off(r);
    const uint32_t f1 = f0 + FP32_FACE_BYTES;
    for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
        const uint32_t tbase = tiles_base + k * FP32_TILE_BYTES;
        noc_async_read(get_noc_addr(local_x, local_y, rm_base + (2U * k) * FP32_ROW_BYTES), tbase + f0, FP32_ROW_BYTES);
        noc_async_read(
            get_noc_addr(local_x, local_y, rm_base + (2U * k + 1U) * FP32_ROW_BYTES), tbase + f1, FP32_ROW_BYTES);
    }
}

inline void noc_gather_tiles_to_rm(
    uint32_t rm_base, uint32_t tiles_base, uint32_t r, uint32_t local_x, uint32_t local_y) {
    const uint32_t f0 = tile_row_f0_off(r);
    const uint32_t f1 = f0 + FP32_FACE_BYTES;
    for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
        const uint32_t tbase = tiles_base + k * FP32_TILE_BYTES;
        noc_async_read(get_noc_addr(local_x, local_y, tbase + f0), rm_base + (2U * k) * FP32_ROW_BYTES, FP32_ROW_BYTES);
        noc_async_read(
            get_noc_addr(local_x, local_y, tbase + f1), rm_base + (2U * k + 1U) * FP32_ROW_BYTES, FP32_ROW_BYTES);
    }
}

inline uint32_t add_one_f32_bits(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } cvt{bits};
    cvt.f += 1.0f;
    return cvt.u;
}

inline void noc_bcast_tiles_from_row0(uint32_t tiles_base, uint32_t num_tiles, uint32_t local_x, uint32_t local_y) {
    // Each tile already has rows 0..3 filled in face 0 (0..255) and face 1 (1024..1279).
    // Replicate 4 rows -> 16 rows in face 0 & face 1, then copy face 0+1 (2048 B) -> face 2+3.
    for (uint32_t t = 0; t < num_tiles; ++t) {
        const uint32_t tb = tiles_base + t * FP32_TILE_BYTES;
        const uint64_t f0_src = get_noc_addr(local_x, local_y, tb);
        const uint64_t f1_src = get_noc_addr(local_x, local_y, tb + FP32_FACE_BYTES);
        noc_async_read(f0_src, tb + 256U, 256U);
        noc_async_read(f0_src, tb + 512U, 256U);
        noc_async_read(f0_src, tb + 768U, 256U);
        noc_async_read(f1_src, tb + FP32_FACE_BYTES + 256U, 256U);
        noc_async_read(f1_src, tb + FP32_FACE_BYTES + 512U, 256U);
        noc_async_read(f1_src, tb + FP32_FACE_BYTES + 768U, 256U);
    }
    noc_async_read_barrier();
    for (uint32_t t = 0; t < num_tiles; ++t) {
        const uint32_t tb = tiles_base + t * FP32_TILE_BYTES;
        noc_async_read(get_noc_addr(local_x, local_y, tb), tb + 2048U, 2048U);
    }
    noc_async_read_barrier();
}

template <bool IS_FP32, bool ZERO_CENTRED, typename Acc>
inline void load_norm_w(
    const Acc& acc,
    uint32_t stream_tile0,
    uint32_t raw_ptr,
    uint32_t cb_dst,
    bool live_fast,
    uint32_t m_live,
    uint32_t local_x,
    uint32_t local_y) {
    constexpr uint32_t SRC_TILE_BYTES = IS_FP32 ? FP32_TILE_BYTES : BF16_TILE_BYTES;
    // Row 0 lies in face 0 (first 64/32 B) and face 1 (at +1024/+512 B).
    constexpr uint32_t READ_BYTES = IS_FP32 ? 1152U : 576U;
    for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
        noc_async_read(acc.get_noc_addr(stream_tile0 + k), raw_ptr + k * SRC_TILE_BYTES, READ_BYTES);
    }
    cb_reserve_back(cb_dst, TILES_PER_WORKER);
    noc_async_read_barrier();
    const uint32_t w_dst = get_write_ptr(cb_dst);
    const uint32_t init_rows = live_fast ? m_live : 4U;
    for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
        auto* dst = reinterpret_cast<uint32_t*>(w_dst + k * FP32_TILE_BYTES);
        if constexpr (IS_FP32) {
            const auto* src = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(raw_ptr + k * FP32_TILE_BYTES);
            for (uint32_t i = 0; i < 16U; ++i) {
                uint32_t v0 = src[i];
                uint32_t v1 = src[256U + i];
                if constexpr (ZERO_CENTRED) {
                    v0 = add_one_f32_bits(v0);
                    v1 = add_one_f32_bits(v1);
                }
                for (uint32_t r = 0U; r < init_rows; ++r) {
                    dst[r * 16U + i] = v0;
                    dst[256U + r * 16U + i] = v1;
                }
            }
        } else {
            const auto* src = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(raw_ptr + k * BF16_TILE_BYTES);
            for (uint32_t i = 0; i < 16U; ++i) {
                uint32_t v0 = static_cast<uint32_t>(src[i]) << 16U;
                uint32_t v1 = static_cast<uint32_t>(src[256U + i]) << 16U;
                if constexpr (ZERO_CENTRED) {
                    v0 = add_one_f32_bits(v0);
                    v1 = add_one_f32_bits(v1);
                }
                for (uint32_t r = 0U; r < init_rows; ++r) {
                    dst[r * 16U + i] = v0;
                    dst[256U + r * 16U + i] = v1;
                }
            }
        }
    }
    if (!live_fast) {
        noc_bcast_tiles_from_row0(w_dst, TILES_PER_WORKER, local_x, local_y);
    }
    cb_push_back(cb_dst, TILES_PER_WORKER);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_KEY = get_compile_time_arg_val(0);
    constexpr uint32_t CB_STREAMS = get_compile_time_arg_val(1);
    constexpr uint32_t CB_VAL = get_compile_time_arg_val(2);
    constexpr uint32_t CB_WK = get_compile_time_arg_val(3);
    constexpr uint32_t CB_WQ = get_compile_time_arg_val(4);
    constexpr uint32_t CB_WC = get_compile_time_arg_val(5);
    constexpr uint32_t CB_WRAW = get_compile_time_arg_val(6);
    constexpr uint32_t CB_CONV_W = get_compile_time_arg_val(7);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(8);
    constexpr uint32_t CB_SCALE = get_compile_time_arg_val(9);
    constexpr uint32_t CB_GATE = get_compile_time_arg_val(10);
    constexpr uint32_t CB_SCALE_N = get_compile_time_arg_val(11);
    constexpr uint32_t CB_N = get_compile_time_arg_val(12);
    constexpr uint32_t CB_TAP = get_compile_time_arg_val(13);
    constexpr uint32_t CB_LIVE_SCRATCH = get_compile_time_arg_val(14);
    constexpr uint32_t CB_NCRISC_SCRATCH = get_compile_time_arg_val(15);

    constexpr uint32_t R = get_compile_time_arg_val(16);
    constexpr uint32_t NUM_TILE_ROWS = get_compile_time_arg_val(17);
    constexpr uint32_t H_TOTAL = get_compile_time_arg_val(18);
    constexpr uint32_t MAX_HIST_WRITES = get_compile_time_arg_val(19);
    constexpr bool NK_IS_FP32 = get_compile_time_arg_val(20) != 0;
    constexpr bool NQ_IS_FP32 = get_compile_time_arg_val(21) != 0;
    constexpr bool NC_IS_FP32 = get_compile_time_arg_val(22) != 0;
    constexpr bool CONV_IS_FP32 = get_compile_time_arg_val(23) != 0;
    constexpr bool CONV_IS_RM = get_compile_time_arg_val(24) != 0;
    constexpr bool HAS_LIVE_ROWS = get_compile_time_arg_val(25) != 0;
    constexpr bool LIVE_IS_DRAM = get_compile_time_arg_val(26) != 0;
    constexpr uint32_t SEM_PARTIALS = get_compile_time_arg_val(27);
    constexpr uint32_t SEM_SCALES = get_compile_time_arg_val(28);

    constexpr uint32_t ZERO_SLAB_OFF = get_compile_time_arg_val(29);
    constexpr uint32_t HIST_TMP_OFF = get_compile_time_arg_val(30);
    constexpr uint32_t TAP_SRC_OFF = get_compile_time_arg_val(31);
    constexpr uint32_t WRITE_TBL_OFF = get_compile_time_arg_val(32);
    constexpr uint32_t RAW_TBL_OFF = get_compile_time_arg_val(33);
    constexpr uint32_t HIST_WRITE_DATA_OFF = get_compile_time_arg_val(34);
    constexpr uint32_t HIST_WRITE_SLOT_OFF = get_compile_time_arg_val(35);
    constexpr uint32_t CB_STREAMS_ALT = get_compile_time_arg_val(36);
    constexpr bool PIPELINE = get_compile_time_arg_val(37) != 0;
    constexpr bool DEDICATED_REDUCERS = get_compile_time_arg_val(38) != 0;
    constexpr bool ZERO_CENTRED = (get_compile_time_arg_val(39) != 0) && (NUM_TILE_ROWS > 1U);

    constexpr auto key_args = TensorAccessorArgs<40>();
    constexpr auto streams_args = TensorAccessorArgs<key_args.next_compile_time_args_offset()>();
    constexpr auto val_args = TensorAccessorArgs<streams_args.next_compile_time_args_offset()>();
    constexpr auto nk_args = TensorAccessorArgs<val_args.next_compile_time_args_offset()>();
    constexpr auto nq_args = TensorAccessorArgs<nk_args.next_compile_time_args_offset()>();
    constexpr auto nc_args = TensorAccessorArgs<nq_args.next_compile_time_args_offset()>();
    constexpr auto conv_args = TensorAccessorArgs<nc_args.next_compile_time_args_offset()>();
    constexpr auto hist_args = TensorAccessorArgs<conv_args.next_compile_time_args_offset()>();
    constexpr auto tap0_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    constexpr auto tap1_args = TensorAccessorArgs<tap0_args.next_compile_time_args_offset()>();
    constexpr auto tap2_args = TensorAccessorArgs<tap1_args.next_compile_time_args_offset()>();
    constexpr auto hist0_args = TensorAccessorArgs<tap2_args.next_compile_time_args_offset()>();
    constexpr auto hist1_args = TensorAccessorArgs<hist0_args.next_compile_time_args_offset()>();
    constexpr auto hist2_args = TensorAccessorArgs<hist1_args.next_compile_time_args_offset()>();
    constexpr auto write_args = TensorAccessorArgs<hist2_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<write_args.next_compile_time_args_offset()>();

    const uint32_t key_addr = get_arg_val<uint32_t>(0);
    const uint32_t streams_addr = get_arg_val<uint32_t>(1);
    const uint32_t val_addr = get_arg_val<uint32_t>(2);
    const uint32_t nk_addr = get_arg_val<uint32_t>(3);
    const uint32_t nq_addr = get_arg_val<uint32_t>(4);
    const uint32_t nc_addr = get_arg_val<uint32_t>(5);
    const uint32_t conv_addr = get_arg_val<uint32_t>(6);
    const uint32_t hist_addr = get_arg_val<uint32_t>(7);
    const uint32_t tap0_addr = get_arg_val<uint32_t>(8);
    const uint32_t tap1_addr = get_arg_val<uint32_t>(9);
    const uint32_t tap2_addr = get_arg_val<uint32_t>(10);
    const uint32_t hist0_addr = get_arg_val<uint32_t>(11);
    const uint32_t hist1_addr = get_arg_val<uint32_t>(12);
    const uint32_t hist2_addr = get_arg_val<uint32_t>(13);
    const uint32_t write_addr = get_arg_val<uint32_t>(14);
    const uint32_t live_addr = get_arg_val<uint32_t>(15);
    const uint32_t stream = get_arg_val<uint32_t>(16);
    const uint32_t chunk = get_arg_val<uint32_t>(17);
    const uint32_t is_dedicated_reducer = get_arg_val<uint32_t>(18);

    if constexpr (DEDICATED_REDUCERS) {
        if (is_dedicated_reducer != 0U) {
            auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_PARTIALS));
            for (uint32_t rt = 0; rt < NUM_TILE_ROWS; ++rt) {
                cb_reserve_back(CB_RECV, CHUNKS);
                {
                    DeviceZoneScopedN("ea_r_wait_part");
                    noc_semaphore_wait(sem, CHUNKS);
                    noc_semaphore_set(sem, 0);
                }
                cb_push_back(CB_RECV, CHUNKS);
            }
            return;
        }
    }

    const uint32_t worker_id = stream * CHUNKS + chunk;
    const uint32_t col_tile0 = chunk * TILES_PER_WORKER;
    const uint32_t stream_tile0 = stream * STREAM_TILES + col_tile0;

    // 1. Read M_live if live_rows_table is provided.
    uint32_t m_live = 32U;
    if constexpr (HAS_LIVE_ROWS) {
        cb_reserve_back(CB_LIVE_SCRATCH, 1);
        const auto live_acc = TensorAccessor(live_args, live_addr, 4);
        const uint32_t scratch_ptr = get_write_ptr(CB_LIVE_SCRATCH);
        constexpr uint32_t READ_BYTES = LIVE_IS_DRAM ? 64U : 4U;
        noc_async_read(live_acc.get_noc_addr(0), scratch_ptr, READ_BYTES);
        noc_async_read_barrier();
        m_live = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_ptr)[0];
        cb_push_back(CB_LIVE_SCRATCH, 1);
    }
    const bool live_fast = (NUM_TILE_ROWS == 1U && HAS_LIVE_ROWS && m_live >= 1U && m_live <= 16U);
    const uint32_t active_rows = live_fast ? m_live : 32U;

    // 2. Partition cb_ncrisc_scratch (64-byte aligned).
    const uint32_t scratch_base = align64(get_write_ptr(CB_NCRISC_SCRATCH));
    const uint32_t zero_slab_base = scratch_base + ZERO_SLAB_OFF;
    const uint32_t hist_tmp_base = scratch_base + HIST_TMP_OFF;
    auto* tap_src = reinterpret_cast<uint32_t*>(scratch_base + TAP_SRC_OFF);
    auto* write_tbl = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch_base + WRITE_TBL_OFF);
    auto* raw_tbl = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch_base + RAW_TBL_OFF);
    const uint32_t hist_write_data = scratch_base + HIST_WRITE_DATA_OFF;
    auto* hist_write_slots = reinterpret_cast<uint32_t*>(scratch_base + HIST_WRITE_SLOT_OFF);
    const uint32_t local_x = my_x[noc_index];
    const uint32_t local_y = my_y[noc_index];

    // Pre-zero 1 KiB face slab for local NoC loopback zeroing.
    {
        auto* zp = reinterpret_cast<uint32_t*>(zero_slab_base);
        for (uint32_t i = 0; i < 256U; ++i) {
            zp[i] = 0U;
        }
    }

    // Initialize tap_src[0..2][0..R-1] to SKIP_ROW.
    for (uint32_t i = 0; i < 3U * R; ++i) {
        tap_src[i] = SKIP_ROW;
    }

    // Read & invert tap[0..2], hist[0..2], and read write_tbl.
    {
        DeviceZoneScopedN("ea_r_tables");
        const uint32_t r_bytes = align64(R * sizeof(uint32_t));

        const auto read_invert_tap = [&](const auto& acc, uint32_t j) {
            noc_async_read(acc.get_noc_addr(0), scratch_base + RAW_TBL_OFF, r_bytes);
            noc_async_read_barrier();
            const auto* tbl = reinterpret_cast<const uint32_t*>(scratch_base + RAW_TBL_OFF);
            uint32_t* dst_base = tap_src + j * R;
            for (uint32_t src_r = 0; src_r < R; ++src_r) {
                const uint32_t dst_r = tbl[src_r];
                if (dst_r < R) {
                    dst_base[dst_r] = src_r;
                }
            }
        };
        const auto read_invert_hist = [&](const auto& acc, uint32_t j) {
            const uint32_t h_bytes = acc.is_dram ? align64(H_TOTAL * sizeof(uint32_t)) : (H_TOTAL * sizeof(uint32_t));
            noc_async_read(acc.get_noc_addr(0), scratch_base + RAW_TBL_OFF, h_bytes);
            noc_async_read_barrier();
            const auto* tbl = reinterpret_cast<const uint32_t*>(scratch_base + RAW_TBL_OFF);
            uint32_t* dst_base = tap_src + j * R;
            for (uint32_t h = 0; h < H_TOTAL; ++h) {
                const uint32_t dst_r = tbl[h];
                if (dst_r < R) {
                    dst_base[dst_r] = HIST_BIT | h;
                }
            }
        };

        read_invert_tap(TensorAccessor(tap0_args, tap0_addr, R * 4U), 0U);
        read_invert_tap(TensorAccessor(tap1_args, tap1_addr, R * 4U), 1U);
        read_invert_tap(TensorAccessor(tap2_args, tap2_addr, R * 4U), 2U);
        read_invert_hist(TensorAccessor(hist0_args, hist0_addr, H_TOTAL * 4U), 0U);
        read_invert_hist(TensorAccessor(hist1_args, hist1_addr, H_TOTAL * 4U), 1U);
        read_invert_hist(TensorAccessor(hist2_args, hist2_addr, H_TOTAL * 4U), 2U);

        const auto write_acc = TensorAccessor(write_args, write_addr, R * 4U);
        noc_async_read(write_acc.get_noc_addr(0), scratch_base + WRITE_TBL_OFF, r_bytes);
        noc_async_read_barrier();
    }

    // 3. Load weights once for all tile-rows: norm_key_w, norm_query_w, norm_conv_w, conv_w.
    {
        DeviceZoneScopedN("ea_r_weights");
        const uint32_t raw_ptr = get_write_ptr(CB_WRAW);
        load_norm_w<NK_IS_FP32, ZERO_CENTRED>(
            TensorAccessor(nk_args, nk_addr, NK_IS_FP32 ? FP32_TILE_BYTES : BF16_TILE_BYTES),
            stream_tile0,
            raw_ptr,
            CB_WK,
            live_fast,
            m_live,
            local_x,
            local_y);
        load_norm_w<NQ_IS_FP32, ZERO_CENTRED>(
            TensorAccessor(nq_args, nq_addr, NQ_IS_FP32 ? FP32_TILE_BYTES : BF16_TILE_BYTES),
            stream_tile0,
            raw_ptr,
            CB_WQ,
            live_fast,
            m_live,
            local_x,
            local_y);
        load_norm_w<NC_IS_FP32, ZERO_CENTRED>(
            TensorAccessor(nc_args, nc_addr, NC_IS_FP32 ? FP32_TILE_BYTES : BF16_TILE_BYTES),
            stream_tile0,
            raw_ptr,
            CB_WC,
            live_fast,
            m_live,
            local_x,
            local_y);

        // Load conv_w [4, 8192] (TILE or ROW_MAJOR, BF16 or FP32) -> 4 taps x 4 FP32 tiles in CB_CONV_W.
        cb_reserve_back(CB_CONV_W, 4U * TILES_PER_WORKER);
        const uint32_t cw_dst = get_write_ptr(CB_CONV_W);
        const uint32_t init_rows = live_fast ? m_live : 4U;
        if constexpr (CONV_IS_RM) {
            constexpr uint32_t ROW_BYTES = CONV_IS_FP32 ? (8192U * 4U) : (8192U * 2U);
            constexpr uint32_t SLICE_BYTES = CONV_IS_FP32 ? 512U : 256U;
            const auto cw_acc = TensorAccessor(conv_args, conv_addr, ROW_BYTES);
            const uint32_t slice_off = worker_id * SLICE_BYTES;
            for (uint32_t t = 0; t < 4U; ++t) {
                noc_async_read(cw_acc.get_noc_addr(t, slice_off), raw_ptr + t * SLICE_BYTES, SLICE_BYTES);
            }
            noc_async_read_barrier();
            for (uint32_t t = 0; t < 4U; ++t) {
                for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                    auto* dst = reinterpret_cast<uint32_t*>(cw_dst + (t * TILES_PER_WORKER + k) * FP32_TILE_BYTES);
                    if constexpr (CONV_IS_FP32) {
                        const auto* src =
                            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(raw_ptr + t * SLICE_BYTES + k * 128U);
                        for (uint32_t i = 0; i < 16U; ++i) {
                            const uint32_t v0 = src[i];
                            const uint32_t v1 = src[16U + i];
                            for (uint32_t r = 0U; r < init_rows; ++r) {
                                dst[r * 16U + i] = v0;
                                dst[256U + r * 16U + i] = v1;
                            }
                        }
                    } else {
                        const auto* src =
                            reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(raw_ptr + t * SLICE_BYTES + k * 64U);
                        for (uint32_t i = 0; i < 16U; ++i) {
                            const uint32_t v0 = static_cast<uint32_t>(src[i]) << 16U;
                            const uint32_t v1 = static_cast<uint32_t>(src[16U + i]) << 16U;
                            for (uint32_t r = 0U; r < init_rows; ++r) {
                                dst[r * 16U + i] = v0;
                                dst[256U + r * 16U + i] = v1;
                            }
                        }
                    }
                }
            }
        } else {
            constexpr uint32_t SRC_TILE_BYTES = CONV_IS_FP32 ? FP32_TILE_BYTES : BF16_TILE_BYTES;
            // Rows 0..3 lie in face 0 and face 1 of tile-row 0.
            constexpr uint32_t READ_BYTES = CONV_IS_FP32 ? 1280U : 640U;
            const auto cw_acc = TensorAccessor(conv_args, conv_addr, SRC_TILE_BYTES);
            for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                noc_async_read(cw_acc.get_noc_addr(stream_tile0 + k), raw_ptr + k * SRC_TILE_BYTES, READ_BYTES);
            }
            noc_async_read_barrier();
            for (uint32_t t = 0; t < 4U; ++t) {
                for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                    auto* dst = reinterpret_cast<uint32_t*>(cw_dst + (t * TILES_PER_WORKER + k) * FP32_TILE_BYTES);
                    if constexpr (CONV_IS_FP32) {
                        const auto* src =
                            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(raw_ptr + k * FP32_TILE_BYTES);
                        for (uint32_t i = 0; i < 16U; ++i) {
                            const uint32_t v0 = src[t * 16U + i];
                            const uint32_t v1 = src[256U + t * 16U + i];
                            for (uint32_t r = 0U; r < init_rows; ++r) {
                                dst[r * 16U + i] = v0;
                                dst[256U + r * 16U + i] = v1;
                            }
                        }
                    } else {
                        const auto* src =
                            reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(raw_ptr + k * BF16_TILE_BYTES);
                        for (uint32_t i = 0; i < 16U; ++i) {
                            const uint32_t v0 = static_cast<uint32_t>(src[t * 16U + i]) << 16U;
                            const uint32_t v1 = static_cast<uint32_t>(src[256U + t * 16U + i]) << 16U;
                            for (uint32_t r = 0U; r < init_rows; ++r) {
                                dst[r * 16U + i] = v0;
                                dst[256U + r * 16U + i] = v1;
                            }
                        }
                    }
                }
            }
        }
        if (!live_fast) {
            noc_bcast_tiles_from_row0(cw_dst, 4U * TILES_PER_WORKER, local_x, local_y);
        }
        cb_push_back(CB_CONV_W, 4U * TILES_PER_WORKER);
    }

    const auto key_acc = TensorAccessor(key_args, key_addr, FP32_TILE_BYTES);
    const auto streams_acc = TensorAccessor(streams_args, streams_addr, FP32_TILE_BYTES);
    const auto val_acc = TensorAccessor(val_args, val_addr, FP32_TILE_BYTES);
    const auto hist_acc = TensorAccessor(hist_args, hist_addr, 8192U * 4U);
    const uint32_t hist_col_off = worker_id * WORKER_ROW_BYTES;
    const uint32_t cb_n_slot0 = get_write_ptr(CB_N);
    constexpr uint32_t CB_N_SLOT_BYTES = TILES_PER_WORKER * FP32_TILE_BYTES;

    uint32_t num_hist_writes = 0U;

    const auto read_inputs = [&](uint32_t target_rt) {
        DeviceZoneScopedN("ea_r_inputs");
        const uint32_t target_wide_tile0 = target_rt * TOTAL_TILES + stream_tile0;
        const uint32_t target_val_tile0 = target_rt * STREAM_TILES + col_tile0;
        const uint32_t cb_str = (PIPELINE && ((target_rt & 1U) != 0U)) ? CB_STREAMS_ALT : CB_STREAMS;
        cb_reserve_back(CB_KEY, TILES_PER_WORKER);
        cb_reserve_back(cb_str, TILES_PER_WORKER);
        cb_reserve_back(CB_VAL, TILES_PER_WORKER);
        const uint32_t key_dst = get_write_ptr(CB_KEY);
        const uint32_t str_dst = get_write_ptr(cb_str);
        const uint32_t val_dst = get_write_ptr(CB_VAL);
        if (live_fast) {
            const uint32_t live_bytes = m_live * FP32_ROW_BYTES;
            for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                const uint64_t kn = key_acc.get_noc_addr(target_wide_tile0 + k);
                const uint64_t sn = streams_acc.get_noc_addr(target_wide_tile0 + k);
                const uint64_t vn = val_acc.get_noc_addr(target_val_tile0 + k);
                const uint32_t off = k * FP32_TILE_BYTES;
                noc_async_read(kn, key_dst + off, live_bytes);
                noc_async_read(kn + FP32_FACE_BYTES, key_dst + off + FP32_FACE_BYTES, live_bytes);
                noc_async_read(sn, str_dst + off, live_bytes);
                noc_async_read(sn + FP32_FACE_BYTES, str_dst + off + FP32_FACE_BYTES, live_bytes);
                noc_async_read(vn, val_dst + off, live_bytes);
                noc_async_read(vn + FP32_FACE_BYTES, val_dst + off + FP32_FACE_BYTES, live_bytes);
            }
        } else {
            for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                noc_async_read_page(target_wide_tile0 + k, key_acc, key_dst + k * FP32_TILE_BYTES);
                noc_async_read_page(target_wide_tile0 + k, streams_acc, str_dst + k * FP32_TILE_BYTES);
                noc_async_read_page(target_val_tile0 + k, val_acc, val_dst + k * FP32_TILE_BYTES);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_KEY, TILES_PER_WORKER);
        cb_push_back(cb_str, TILES_PER_WORKER);
        cb_push_back(CB_VAL, TILES_PER_WORKER);
    };

    if constexpr (PIPELINE && NUM_TILE_ROWS > 1U) {
        read_inputs(0U);
        read_inputs(1U);
    }

    for (uint32_t rt = 0; rt < NUM_TILE_ROWS; ++rt) {
        const uint32_t row_base = rt * 32U;

        if (!DEDICATED_REDUCERS && chunk == 0) {
            cb_reserve_back(CB_RECV, CHUNKS);
        }
        cb_reserve_back(CB_SCALE, 1);

        // 4. Read key, streams, value for tile-row rt (non-pipelined path).
        if constexpr (!(PIPELINE && NUM_TILE_ROWS > 1U)) {
            read_inputs(rt);
        }

        // 5. Issue async history reads for tile-row rt (overlapped with TRISC Pass 1 + reduction).
        bool any_hist_read = false;
        {
            DeviceZoneScopedN("ea_r_hist_issue");
            for (uint32_t j = 0; j < 3U; ++j) {
                for (uint32_t rl = 0; rl < active_rows; ++rl) {
                    const uint32_t src = tap_src[j * R + row_base + rl];
                    if (src != SKIP_ROW && (src & HIST_BIT) != 0U) {
                        const uint32_t h = src & ~HIST_BIT;
                        const uint32_t dst = hist_tmp_base + (j * 32U + rl) * WORKER_ROW_BYTES;
                        noc_async_read(hist_acc.get_noc_addr(h, hist_col_off), dst, WORKER_ROW_BYTES);
                        any_hist_read = true;
                    }
                }
            }
        }

        // 6. Reduction barrier: reducer waits for 16 partials; all workers wait for multicast (gate, scale_n).
        if (!DEDICATED_REDUCERS && chunk == 0) {
            DeviceZoneScopedN("ea_r_wait_part");
            auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_PARTIALS));
            noc_semaphore_wait(sem, CHUNKS);
            noc_semaphore_set(sem, 0);
            cb_push_back(CB_RECV, CHUNKS);
        }
        {
            DeviceZoneScopedN("ea_r_wait_scale");
            auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SCALES));
            noc_semaphore_wait(sem, 1);
            noc_semaphore_set(sem, 0);
            cb_push_back(CB_SCALE, 1);
            cb_wait_front(CB_SCALE, 1);

            cb_reserve_back(CB_GATE, 1);
            cb_reserve_back(CB_SCALE_N, 1);
            const auto* sc = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_SCALE));
            auto* gd = reinterpret_cast<uint32_t*>(get_write_ptr(CB_GATE));
            auto* sd = reinterpret_cast<uint32_t*>(get_write_ptr(CB_SCALE_N));
            if (live_fast) {
                for (uint32_t r = 0; r < m_live; ++r) {
                    const uint32_t gv = sc[r * 16U + 0U];
                    const uint32_t sv = sc[r * 16U + 1U];
                    uint32_t* g0 = gd + r * 16U;
                    uint32_t* g1 = gd + 256U + r * 16U;
                    uint32_t* s0 = sd + r * 16U;
                    uint32_t* s1 = sd + 256U + r * 16U;
#pragma GCC unroll 4
                    for (uint32_t j = 0; j < 16U; ++j) {
                        g0[j] = gv;
                        g1[j] = gv;
                        s0[j] = sv;
                        s1[j] = sv;
                    }
                }
            } else {
                for (uint32_t r = 0; r < 16U; ++r) {
                    const uint32_t gv0 = sc[r * 16U + 0U];
                    const uint32_t gv1 = sc[512U + r * 16U + 0U];
                    const uint32_t sv0 = sc[r * 16U + 1U];
                    const uint32_t sv1 = sc[512U + r * 16U + 1U];
                    uint32_t* g0 = gd + r * 16U;
                    uint32_t* g1 = gd + 256U + r * 16U;
                    uint32_t* g2 = gd + 512U + r * 16U;
                    uint32_t* g3 = gd + 768U + r * 16U;
#pragma GCC unroll 4
                    for (uint32_t j = 0; j < 16U; ++j) {
                        g0[j] = gv0;
                        g1[j] = gv0;
                        g2[j] = gv1;
                        g3[j] = gv1;
                    }
                    uint32_t* s0 = sd + r * 16U;
                    uint32_t* s1 = sd + 256U + r * 16U;
                    uint32_t* s2 = sd + 512U + r * 16U;
                    uint32_t* s3 = sd + 768U + r * 16U;
#pragma GCC unroll 4
                    for (uint32_t j = 0; j < 16U; ++j) {
                        s0[j] = sv0;
                        s1[j] = sv0;
                        s2[j] = sv1;
                        s3[j] = sv1;
                    }
                }
            }
            cb_pop_front(CB_SCALE, 1);
            cb_push_back(CB_GATE, 1);
            cb_push_back(CB_SCALE_N, 1);
        }

        // 7. Reserve cb_tap (12 tiles), wait for history reads, scatter history rows & zero empty rows.
        cb_reserve_back(CB_TAP, 3U * TILES_PER_WORKER);
        const uint32_t tap_base = get_write_ptr(CB_TAP);
        if (any_hist_read) {
            noc_async_read_barrier();
        }
        if constexpr (PIPELINE && NUM_TILE_ROWS > 1U) {
            if (rt >= 1U && rt + 1U < NUM_TILE_ROWS) {
                read_inputs(rt + 1U);
            }
        }
        bool any_tap_noc = false;
        {
            DeviceZoneScopedN("ea_r_tap_hist");
            for (uint32_t j = 0; j < 3U; ++j) {
                const uint32_t jt_base = tap_base + j * TILES_PER_WORKER * FP32_TILE_BYTES;
                const uint32_t tap_row_off = j * R + row_base;
                for (uint32_t half_start = 0; half_start < active_rows; half_start += 16U) {
                    const uint32_t half_end = (half_start + 16U < active_rows) ? (half_start + 16U) : active_rows;
                    uint32_t rl = half_start;
                    while (rl < half_end) {
                        const uint32_t src = tap_src[tap_row_off + rl];
                        if (src == SKIP_ROW) {
                            uint32_t len = 1U;
                            while (rl + len < half_end && tap_src[tap_row_off + rl + len] == SKIP_ROW) {
                                ++len;
                            }
                            noc_zero_tile_rows(jt_base, rl, len, zero_slab_base, local_x, local_y);
                            any_tap_noc = true;
                            rl += len;
                        } else if ((src & HIST_BIT) != 0U) {
                            noc_scatter_rm_to_tiles(
                                jt_base, rl, hist_tmp_base + (j * 32U + rl) * WORKER_ROW_BYTES, local_x, local_y);
                            any_tap_noc = true;
                            ++rl;
                        } else {
                            ++rl;
                        }
                    }
                }
            }
        }

        // 8. Wait for cb_n (4 tiles, or 8 when holding n_prev) from TRISC, fill within-step taps via coalesced
        //    local L1-to-L1 NoC loopback DMA, and buffer history writes. Ping-pong cb_n avoids copying n_prev.
        if constexpr (NUM_TILE_ROWS > 1U) {
            cb_wait_front(CB_N, (rt == 0U) ? TILES_PER_WORKER : (2U * TILES_PER_WORKER));
        } else {
            cb_wait_front(CB_N, TILES_PER_WORKER);
        }
        const uint32_t n_base = (NUM_TILE_ROWS > 1U) ? (cb_n_slot0 + (rt & 1U) * CB_N_SLOT_BYTES) : get_read_ptr(CB_N);
        const uint32_t n_prev_base = (NUM_TILE_ROWS > 1U) ? (cb_n_slot0 + ((rt - 1U) & 1U) * CB_N_SLOT_BYTES) : 0U;
        {
            DeviceZoneScopedN("ea_r_tap_n");
            for (uint32_t j = 0; j < 3U; ++j) {
                const uint32_t jt_base = tap_base + j * TILES_PER_WORKER * FP32_TILE_BYTES;
                const uint32_t tap_row_off = j * R + row_base;
                for (uint32_t half_start = 0; half_start < active_rows; half_start += 16U) {
                    const uint32_t half_end = (half_start + 16U < active_rows) ? (half_start + 16U) : active_rows;
                    uint32_t rl = half_start;
                    while (rl < half_end) {
                        const uint32_t src = tap_src[tap_row_off + rl];
                        if (src == SKIP_ROW || (src & HIST_BIT) != 0U) {
                            ++rl;
                            continue;
                        }
                        if (src >= row_base && src < row_base + 32U) {
                            const uint32_t src_r = src - row_base;
                            const uint32_t src_half_end = (src_r < 16U) ? 16U : 32U;
                            uint32_t len = 1U;
                            while (rl + len < half_end && src_r + len < src_half_end &&
                                   tap_src[tap_row_off + rl + len] == src + len) {
                                ++len;
                            }
                            noc_copy_tile_rows(jt_base, rl, n_base, src_r, len, local_x, local_y);
                            any_tap_noc = true;
                            rl += len;
                        } else if (rt > 0U && src >= row_base - 32U && src < row_base) {
                            const uint32_t src_r = src - (row_base - 32U);
                            const uint32_t src_half_end = (src_r < 16U) ? 16U : 32U;
                            uint32_t len = 1U;
                            while (rl + len < half_end && src_r + len < src_half_end &&
                                   tap_src[tap_row_off + rl + len] == src + len) {
                                ++len;
                            }
                            noc_copy_tile_rows(jt_base, rl, n_prev_base, src_r, len, local_x, local_y);
                            any_tap_noc = true;
                            rl += len;
                        } else {
                            noc_zero_tile_rows(jt_base, rl, 1U, zero_slab_base, local_x, local_y);
                            any_tap_noc = true;
                            ++rl;
                        }
                    }
                }
            }

            // Buffer rows with write[r] != skip_row.
            for (uint32_t rl = 0; rl < active_rows; ++rl) {
                const uint32_t dst_slot = write_tbl[row_base + rl];
                if (dst_slot != SKIP_ROW && dst_slot < H_TOTAL && num_hist_writes < MAX_HIST_WRITES) {
                    noc_gather_tiles_to_rm(
                        hist_write_data + num_hist_writes * WORKER_ROW_BYTES, n_base, rl, local_x, local_y);
                    hist_write_slots[num_hist_writes] = dst_slot;
                    ++num_hist_writes;
                    any_tap_noc = true;
                }
            }

            if (any_tap_noc) {
                noc_async_read_barrier();
            }
        }
        if constexpr (NUM_TILE_ROWS > 1U) {
            if (rt > 0U) {
                cb_pop_front(CB_N, TILES_PER_WORKER);
            }
        } else {
            cb_pop_front(CB_N, TILES_PER_WORKER);
        }
        cb_push_back(CB_TAP, 3U * TILES_PER_WORKER);
    }

    if constexpr (NUM_TILE_ROWS > 1U) {
        cb_pop_front(CB_N, TILES_PER_WORKER);
    }

    // 9. Flush all buffered history writes AFTER all tile-rows have finished reading history.
    if (num_hist_writes > 0U) {
        DeviceZoneScopedN("ea_r_hist_write");
        for (uint32_t i = 0; i < num_hist_writes; ++i) {
            const uint32_t dst_slot = hist_write_slots[i];
            noc_async_write(
                hist_write_data + i * WORKER_ROW_BYTES,
                hist_acc.get_noc_addr(dst_slot, hist_col_off),
                WORKER_ROW_BYTES);
        }
        noc_async_write_barrier();
    }
}
