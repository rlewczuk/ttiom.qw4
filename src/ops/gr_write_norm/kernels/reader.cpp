// SPDX-License-Identifier: Apache-2.0
//
// ttiom gr_write_norm: NCRISC (NOC_0) reader.
//   1. Optionally reads M_live from live_rows_table into cb_live_scratch and publishes to TRISC.
//   2. Issues async reads of this worker's 4 residual tiles, optional 4 y tiles (L1 Direct16c or DRAM),
//      optional 4 shared_y tiles (L1 Direct16c or DRAM), and optional 1 post tile (L1 4-core replicated or DRAM).
//      When 1 <= M_live <= 4, reads only the live rows of faces 0 and 1 (and face 0 of post).
//   3. Extracts stream s's post scalar from col s into col 0 of cb_post.
//   4. Immediately prefetches and widens row 0 of the 4 BF16 norm_w tiles into cb_w (overlapped with TRISC phase 1
//      and the reduction barrier).
//   5. On reducer (c == 0): waits for all 16 partials (sem_partials), resets semaphore, pushes cb_recv.
//      On all 64 workers: waits for multicast scale (sem_scales), resets semaphore, pushes cb_scale.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

[[gnu::noinline]] void replicate_col_to_tile(
    const volatile tt_l1_ptr uint32_t* src,
    volatile tt_l1_ptr uint32_t* dst,
    uint32_t col,
    bool live_fast,
    uint32_t m_live) {
    const uint32_t rows = live_fast ? m_live : 16U;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t v0 = src[r * 16 + col];
        for (uint32_t j = 0; j < 16; ++j) {
            dst[r * 16 + j] = v0;
            dst[256 + r * 16 + j] = v0;
        }
        if (!live_fast) {
            const uint32_t v1 = src[512 + r * 16 + col];
            for (uint32_t j = 0; j < 16; ++j) {
                dst[512 + r * 16 + j] = v1;
                dst[768 + r * 16 + j] = v1;
            }
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_RES = get_compile_time_arg_val(0);
    constexpr uint32_t CB_Y = get_compile_time_arg_val(1);
    constexpr uint32_t CB_SHARED = get_compile_time_arg_val(2);
    constexpr uint32_t CB_POST = get_compile_time_arg_val(3);
    constexpr uint32_t CB_POST_RAW = get_compile_time_arg_val(4);
    constexpr uint32_t CB_WRAW = get_compile_time_arg_val(5);
    constexpr uint32_t CB_W = get_compile_time_arg_val(6);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(7);
    constexpr uint32_t CB_SCALE = get_compile_time_arg_val(8);
    constexpr uint32_t CB_LIVE_SCRATCH = get_compile_time_arg_val(9);
    constexpr uint32_t HAS_WRITE = get_compile_time_arg_val(10);
    constexpr uint32_t HAS_NORM = get_compile_time_arg_val(11);
    constexpr uint32_t HAS_FFN_COMBINE = get_compile_time_arg_val(12);
    constexpr uint32_t Y_IS_L1 = get_compile_time_arg_val(13);
    constexpr uint32_t Y_TILE_BYTES = get_compile_time_arg_val(14);
    constexpr uint32_t SHARED_IS_L1 = get_compile_time_arg_val(15);
    constexpr uint32_t SHARED_TILE_BYTES = get_compile_time_arg_val(16);
    constexpr uint32_t POST_IS_L1 = get_compile_time_arg_val(17);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(18);
    constexpr uint32_t LIVE_IS_DRAM = get_compile_time_arg_val(19);
    constexpr uint32_t SEM_PARTIALS = get_compile_time_arg_val(20);
    constexpr uint32_t SEM_SCALES = get_compile_time_arg_val(21);

    constexpr auto res_args = TensorAccessorArgs<22>();
    constexpr auto y_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto shared_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto post_args = TensorAccessorArgs<shared_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    constexpr uint32_t TILES_PER_WORKER = 4;
    constexpr uint32_t CHUNKS = 16;
    constexpr uint32_t STREAM_TILES = 64;
    constexpr uint32_t FP32_TILE_BYTES = 4096;
    constexpr uint32_t BF16_TILE_BYTES = 2048;
    constexpr uint32_t FP32_FACE_BYTES = 1024;
    constexpr uint32_t FP32_ROW_BYTES = 64;  // 16 fp32 elements per face row
    constexpr uint32_t Y_FACE_BYTES = Y_TILE_BYTES / 4;
    constexpr uint32_t Y_ROW_BYTES = Y_FACE_BYTES / 16;
    constexpr uint32_t SHARED_FACE_BYTES = SHARED_TILE_BYTES / 4;
    constexpr uint32_t SHARED_ROW_BYTES = SHARED_FACE_BYTES / 16;

    const uint32_t res_addr = get_arg_val<uint32_t>(0);
    const uint32_t y_addr = get_arg_val<uint32_t>(1);
    const uint32_t shared_addr = get_arg_val<uint32_t>(2);
    const uint32_t post_addr = get_arg_val<uint32_t>(3);
    const uint32_t w_addr = get_arg_val<uint32_t>(4);
    const uint32_t live_addr = get_arg_val<uint32_t>(5);
    const uint32_t stream = get_arg_val<uint32_t>(6);
    const uint32_t chunk = get_arg_val<uint32_t>(7);
    const uint32_t y_l1_xy = get_arg_val<uint32_t>(8);
    const uint32_t shared_l1_xy = get_arg_val<uint32_t>(9);
    const uint32_t post_l1_xy = get_arg_val<uint32_t>(10);

    const uint32_t col_tile0 = chunk * TILES_PER_WORKER;
    const uint32_t stream_tile0 = stream * STREAM_TILES + col_tile0;

    if constexpr (HAS_NORM == 1) {
        if (chunk == 0) {
            cb_reserve_back(CB_RECV, CHUNKS);
        }
        cb_reserve_back(CB_SCALE, 1);
    }

    // 1. Read M_live if live_rows_table is provided.
    uint32_t m_live = 32;
    if constexpr (HAS_LIVE_ROWS == 1) {
        cb_reserve_back(CB_LIVE_SCRATCH, 1);
        const auto live_acc = TensorAccessor(live_args, live_addr, 4);
        const uint32_t scratch_ptr = get_write_ptr(CB_LIVE_SCRATCH);
        constexpr uint32_t READ_BYTES = LIVE_IS_DRAM ? 64U : 4U;
        noc_async_read(live_acc.get_noc_addr(0), scratch_ptr, READ_BYTES);
        noc_async_read_barrier();
        m_live = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_ptr)[0];
        cb_push_back(CB_LIVE_SCRATCH, 1);
    }
#ifndef TTIOM_ALLOW_HALF_LIVE
#define TTIOM_ALLOW_HALF_LIVE 1
#endif
#if TTIOM_ALLOW_HALF_LIVE
    const bool live_fast = (m_live >= 1 && m_live <= 16);
#else
    const bool live_fast = (m_live >= 1 && m_live <= 4);
#endif

    // 2. Issue async reads for residual, y, shared_y, and post.
    {
        DeviceZoneScopedN("gwn_r_read_in");
        const auto res_acc = TensorAccessor(res_args, res_addr, FP32_TILE_BYTES);
        cb_reserve_back(CB_RES, TILES_PER_WORKER);
        const uint32_t res_dst = get_write_ptr(CB_RES);
        if (live_fast) {
            const uint32_t fp32_live_bytes = m_live * FP32_ROW_BYTES;
            for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                const uint64_t tile_noc = res_acc.get_noc_addr(stream_tile0 + k);
                const uint32_t dst = res_dst + k * FP32_TILE_BYTES;
                noc_async_read(tile_noc, dst, fp32_live_bytes);
                noc_async_read(tile_noc + FP32_FACE_BYTES, dst + FP32_FACE_BYTES, fp32_live_bytes);
            }
        } else {
            for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                noc_async_read_page(stream_tile0 + k, res_acc, res_dst + k * FP32_TILE_BYTES);
            }
        }

        uint32_t post_raw_ptr = 0;
        if constexpr (HAS_WRITE == 1) {
            cb_reserve_back(CB_Y, TILES_PER_WORKER);
            const uint32_t y_dst = get_write_ptr(CB_Y);
            if constexpr (Y_IS_L1 == 1) {
                const uint32_t yx = y_l1_xy >> 16;
                const uint32_t yy = y_l1_xy & 0xFFFFU;
                if (live_fast) {
                    const uint32_t y_live_bytes = m_live * Y_ROW_BYTES;
                    for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                        const uint32_t src = y_addr + k * Y_TILE_BYTES;
                        const uint32_t dst = y_dst + k * Y_TILE_BYTES;
                        noc_async_read(get_noc_addr(yx, yy, src), dst, y_live_bytes);
                        noc_async_read(get_noc_addr(yx, yy, src + Y_FACE_BYTES), dst + Y_FACE_BYTES, y_live_bytes);
                    }
                } else {
                    noc_async_read(get_noc_addr(yx, yy, y_addr), y_dst, TILES_PER_WORKER * Y_TILE_BYTES);
                }
            } else {
                const auto y_acc = TensorAccessor(y_args, y_addr, Y_TILE_BYTES);
                if (live_fast) {
                    const uint32_t y_live_bytes = ((m_live * Y_ROW_BYTES) + 63U) & ~63U;
                    for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                        const uint64_t tile_noc = y_acc.get_noc_addr(col_tile0 + k);
                        const uint32_t dst = y_dst + k * Y_TILE_BYTES;
                        noc_async_read(tile_noc, dst, y_live_bytes);
                        noc_async_read(tile_noc + Y_FACE_BYTES, dst + Y_FACE_BYTES, y_live_bytes);
                    }
                } else {
                    for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                        noc_async_read_page(col_tile0 + k, y_acc, y_dst + k * Y_TILE_BYTES);
                    }
                }
            }

            if constexpr (HAS_FFN_COMBINE == 1) {
                cb_reserve_back(CB_SHARED, TILES_PER_WORKER);
                const uint32_t sh_dst = get_write_ptr(CB_SHARED);
                if constexpr (SHARED_IS_L1 == 1) {
                    const uint32_t sx = shared_l1_xy >> 16;
                    const uint32_t sy = shared_l1_xy & 0xFFFFU;
                    if (live_fast) {
                        const uint32_t sh_live_bytes = m_live * SHARED_ROW_BYTES;
                        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                            const uint32_t src = shared_addr + k * SHARED_TILE_BYTES;
                            const uint32_t dst = sh_dst + k * SHARED_TILE_BYTES;
                            noc_async_read(get_noc_addr(sx, sy, src), dst, sh_live_bytes);
                            noc_async_read(
                                get_noc_addr(sx, sy, src + SHARED_FACE_BYTES), dst + SHARED_FACE_BYTES, sh_live_bytes);
                        }
                    } else {
                        noc_async_read(get_noc_addr(sx, sy, shared_addr), sh_dst, TILES_PER_WORKER * SHARED_TILE_BYTES);
                    }
                } else {
                    const auto sh_acc = TensorAccessor(shared_args, shared_addr, SHARED_TILE_BYTES);
                    if (live_fast) {
                        const uint32_t sh_live_bytes = ((m_live * SHARED_ROW_BYTES) + 63U) & ~63U;
                        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                            const uint64_t tile_noc = sh_acc.get_noc_addr(col_tile0 + k);
                            const uint32_t dst = sh_dst + k * SHARED_TILE_BYTES;
                            noc_async_read(tile_noc, dst, sh_live_bytes);
                            noc_async_read(tile_noc + SHARED_FACE_BYTES, dst + SHARED_FACE_BYTES, sh_live_bytes);
                        }
                    } else {
                        for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                            noc_async_read_page(col_tile0 + k, sh_acc, sh_dst + k * SHARED_TILE_BYTES);
                        }
                    }
                }
            }

            post_raw_ptr = get_write_ptr(CB_POST_RAW);
            if constexpr (POST_IS_L1 == 1) {
                const uint32_t px = post_l1_xy >> 16;
                const uint32_t py = post_l1_xy & 0xFFFFU;
                const uint32_t post_bytes = live_fast ? (m_live * FP32_ROW_BYTES) : FP32_TILE_BYTES;
                noc_async_read(get_noc_addr(px, py, post_addr), post_raw_ptr, post_bytes);
            } else {
                const auto post_acc = TensorAccessor(post_args, post_addr, FP32_TILE_BYTES);
                if (live_fast) {
                    noc_async_read(post_acc.get_noc_addr(0), post_raw_ptr, m_live * FP32_ROW_BYTES);
                } else {
                    noc_async_read_page(0, post_acc, post_raw_ptr);
                }
            }
        }

        noc_async_read_barrier();

        if constexpr (HAS_WRITE == 1) {
            // Extract stream s's post scalar (column s) into cb_post.
            // On live_fast (1 <= M_live <= 4), replicate across all 32 cols of rows 0..m_live-1 so TRISC can
            // multiply directly on band-0 registers without full-tile sfpu_mul_bcast_col.
            cb_reserve_back(CB_POST, 1);
            const auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(post_raw_ptr);
            auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_POST));
            replicate_col_to_tile(src, dst, stream, live_fast, m_live);
            cb_push_back(CB_POST, 1);
            cb_push_back(CB_Y, TILES_PER_WORKER);
            if constexpr (HAS_FFN_COMBINE == 1) {
                cb_push_back(CB_SHARED, TILES_PER_WORKER);
            }
        }
        cb_push_back(CB_RES, TILES_PER_WORKER);
    }

    if constexpr (HAS_NORM == 1) {
        // 3. Prefetch & widen norm_w row 0 during TRISC phase 1 + reduction barrier.
        //    Row 0 of a BF16 tile lies in bytes [0..31] (face 0) and [512..543] (face 1), so 576 B (9x64B) suffices.
        {
            DeviceZoneScopedN("gwn_r_prefetch_w");
            const auto w_acc = TensorAccessor(w_args, w_addr, BF16_TILE_BYTES);
            const uint32_t raw_ptr = get_write_ptr(CB_WRAW);
            constexpr uint32_t W_ROW0_BYTES = 576;
            for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                noc_async_read(w_acc.get_noc_addr(stream_tile0 + k), raw_ptr + k * BF16_TILE_BYTES, W_ROW0_BYTES);
            }
            cb_reserve_back(CB_W, TILES_PER_WORKER);
            noc_async_read_barrier();
            const uint32_t w_dst = get_write_ptr(CB_W);
            for (uint32_t k = 0; k < TILES_PER_WORKER; ++k) {
                const auto* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw_ptr + k * BF16_TILE_BYTES);
                auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_dst + k * FP32_TILE_BYTES);
                for (uint32_t i = 0; i < 16; ++i) {
                    const uint32_t v0 = static_cast<uint32_t>(src[i]) << 16;
                    const uint32_t v1 = static_cast<uint32_t>(src[256 + i]) << 16;
                    if (live_fast) {
                        for (uint32_t r = 0; r < m_live; ++r) {
                            dst[r * 16 + i] = v0;
                            dst[256 + r * 16 + i] = v1;
                        }
                    } else {
                        for (uint32_t r = 0; r < 16; ++r) {
                            dst[r * 16 + i] = v0;
                            dst[256 + r * 16 + i] = v1;
                            dst[512 + r * 16 + i] = v0;
                            dst[768 + r * 16 + i] = v1;
                        }
                    }
                }
            }
            cb_push_back(CB_W, TILES_PER_WORKER);
        }

        // 4. Reducer waits for 16 partials.
        if (chunk == 0) {
            DeviceZoneScopedN("gwn_r_wait_part");
            auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_PARTIALS));
            noc_semaphore_wait(sem, CHUNKS);
            noc_semaphore_set(sem, 0);
            cb_push_back(CB_RECV, CHUNKS);
        }

        // 5. All workers wait for multicast scale.
        {
            DeviceZoneScopedN("gwn_r_wait_scale");
            auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SCALES));
            noc_semaphore_wait(sem, 1);
            noc_semaphore_set(sem, 0);
            auto* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_SCALE));
            replicate_col_to_tile(sc, sc, 0, live_fast, m_live);
            cb_push_back(CB_SCALE, 1);
        }
    }
}
