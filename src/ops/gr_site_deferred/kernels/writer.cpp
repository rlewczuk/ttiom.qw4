// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1) dataflow kernel for gr_site_deferred:
//   1. Reserves remote receive CBs (CB_SS_RECV, CB_RS_SELF, CB_RS_ALL, CB_RECV) at entry.
//   2. Optionally reads M_live from live_rows_table and publishes to TRISC via CB_LIVE_SCRATCH.
//   3. Single-burst async read of all KT_PER_WORKER input tiles (residual, optional y/shared_y/post_in, norm_w).
//   4. Exchanges ss_local with stream reducers, fires non-blocking r' DRAM writes, distributes r_s
//      overlapped with TRISC matmul.
//   5. Sends split-K matmul partials (CB_PART -> CB_RECV).
//   6. Pushes CB_RS_SELF for emit_xn, fires non-blocking xn_out writes, and on down reducers pushes
//      CB_RS_ALL + CB_RECV and writes act_out / post_out.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_RES = get_compile_time_arg_val(0);
    constexpr uint32_t CB_WRAW = get_compile_time_arg_val(1);
    constexpr uint32_t CB_NORM_W = get_compile_time_arg_val(2);
    constexpr uint32_t CB_SS_PART = get_compile_time_arg_val(3);
    constexpr uint32_t CB_SS_RECV = get_compile_time_arg_val(4);
    constexpr uint32_t CB_RS_OUT = get_compile_time_arg_val(5);
    constexpr uint32_t CB_RS_SELF = get_compile_time_arg_val(6);
    constexpr uint32_t CB_RS_ALL = get_compile_time_arg_val(7);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(8);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(9);
    constexpr uint32_t CB_Y = get_compile_time_arg_val(10);
    constexpr uint32_t CB_POST = get_compile_time_arg_val(11);
    constexpr uint32_t CB_POST_RAW = get_compile_time_arg_val(12);
    constexpr uint32_t CB_RPRIME = get_compile_time_arg_val(13);
    constexpr uint32_t CB_SHARED = get_compile_time_arg_val(14);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(15);
    constexpr uint32_t CB_XN = get_compile_time_arg_val(16);
    constexpr uint32_t CB_LIVE_SCRATCH = get_compile_time_arg_val(17);
    constexpr uint32_t CB_HALF1_OUT = get_compile_time_arg_val(18);
    constexpr uint32_t CB_HALF1_IN = get_compile_time_arg_val(19);

    constexpr uint32_t NT = get_compile_time_arg_val(20);
    constexpr uint32_t KT_PER_WORKER = get_compile_time_arg_val(21);
    constexpr uint32_t CHUNKS_PER_WORKER = get_compile_time_arg_val(22);
    constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(23);
    constexpr uint32_t WORKERS_PER_STREAM = get_compile_time_arg_val(24);
    constexpr uint32_t HAS_WRITE = get_compile_time_arg_val(25);
    constexpr uint32_t HAS_FFN_COMBINE = get_compile_time_arg_val(26);
    constexpr uint32_t Y_IS_L1 = get_compile_time_arg_val(27);
    constexpr uint32_t Y_TILE_BYTES = get_compile_time_arg_val(28);
    constexpr uint32_t SHARED_IS_L1 = get_compile_time_arg_val(29);
    constexpr uint32_t SHARED_TILE_BYTES = get_compile_time_arg_val(30);
    constexpr uint32_t POST_IN_IS_L1 = get_compile_time_arg_val(31);
    constexpr uint32_t XN_MODE = get_compile_time_arg_val(32);  // 0=DRAM, 1=L1 zero-copy, 2=L1 remote
    constexpr uint32_t XN_TILES_PER_SHARD = get_compile_time_arg_val(33);
    constexpr uint32_t ACT_IS_L1_SHARDED = get_compile_time_arg_val(34);
    constexpr uint32_t EMIT_INJECT = get_compile_time_arg_val(35);
    constexpr uint32_t POST_OUT_IS_L1 = get_compile_time_arg_val(36);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(37);
    constexpr uint32_t LIVE_IS_DRAM = get_compile_time_arg_val(38);
    constexpr uint32_t SEM_SS = get_compile_time_arg_val(39);
    constexpr uint32_t SEM_RS_SELF = get_compile_time_arg_val(40);
    constexpr uint32_t SEM_RS_ALL = get_compile_time_arg_val(41);
    constexpr uint32_t SEM_RECV = get_compile_time_arg_val(42);
    constexpr uint32_t SEM_HALF1 = get_compile_time_arg_val(43);
    constexpr uint32_t COMPACT_MCAST = get_compile_time_arg_val(44);
    constexpr uint32_t XN_COMMON_16C = get_compile_time_arg_val(45);

    constexpr auto res_args = TensorAccessorArgs<46>();
    constexpr auto y_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto shared_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto post_in_args = TensorAccessorArgs<shared_args.next_compile_time_args_offset()>();
    constexpr auto norm_w_args = TensorAccessorArgs<post_in_args.next_compile_time_args_offset()>();
    constexpr auto res_out_args = TensorAccessorArgs<norm_w_args.next_compile_time_args_offset()>();
    constexpr auto xn_args = TensorAccessorArgs<res_out_args.next_compile_time_args_offset()>();
    constexpr auto act_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();
    constexpr auto post_out_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<post_out_args.next_compile_time_args_offset()>();

    constexpr uint32_t CHUNK_TILES = 4;
    constexpr uint32_t FP32_TILE_BYTES = 4096;
    constexpr uint32_t BF16_TILE_BYTES = 2048;
    constexpr uint32_t FP32_FACE_BYTES = 1024;
    constexpr uint32_t FP32_ROW_BYTES = 64;
    constexpr uint32_t Y_FACE_BYTES = Y_TILE_BYTES / 4;
    constexpr uint32_t Y_ROW_BYTES = Y_FACE_BYTES / 16;
    constexpr uint32_t SHARED_FACE_BYTES = SHARED_TILE_BYTES / 4;
    constexpr uint32_t SHARED_ROW_BYTES = SHARED_FACE_BYTES / 16;
    constexpr uint32_t W_ROW0_BYTES = 576;

    const uint32_t res_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t y_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t shared_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t post_in_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t norm_w_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t res_out_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t xn_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t act_addr = get_common_arg_val<uint32_t>(7);
    const uint32_t post_out_addr = get_common_arg_val<uint32_t>(8);
    const uint32_t live_addr = get_common_arg_val<uint32_t>(9);

    const uint32_t packed = get_arg_val<uint32_t>(0);
    const bool is_stream_reducer = (packed >> 31) != 0;
    const uint32_t cid = (packed >> 16) & 0x7FFFU;
    const uint32_t reduce_n = (packed >> 8) & 0xFFU;
    const uint32_t reduce_s = packed & 0xFFU;
    const uint32_t k_start = cid * KT_PER_WORKER;
    const uint32_t stream = cid / WORKERS_PER_STREAM;
    const uint32_t stream_slot = cid % WORKERS_PER_STREAM;

    constexpr uint32_t XN_ARG_OFF = 1;

    constexpr uint32_t STREAM_REDUCERS_OFF = 10;
    constexpr uint32_t POST_CORES_OFF = 10 + 4 * NT;
    constexpr uint32_t STREAM_RED_CORES_OFF = 10 + 4 * NT + 4;
    constexpr uint32_t RS_ALL_MASK_OFF = 10 + 4 * NT + 8;
    constexpr uint32_t WORKER_CORES_OFF = 10 + 4 * NT + 12;
    constexpr uint32_t Y_SHARD_CORES_OFF = WORKER_CORES_OFF + (COMPACT_MCAST == 1 ? 16U : TOTAL_CORES);
    constexpr uint32_t SH_SHARD_CORES_OFF = Y_SHARD_CORES_OFF + ((HAS_WRITE == 1 && Y_IS_L1 == 1) ? 16U : 0U);
    constexpr uint32_t XN_SHARD_CORES_OFF =
        SH_SHARD_CORES_OFF + ((HAS_FFN_COMBINE == 1 && SHARED_IS_L1 == 1) ? 16U : 0U);
    const uint32_t post_in_l1_xy = get_common_arg_val<uint32_t>(POST_CORES_OFF + stream);
    const uint32_t col_tile0 = stream_slot * KT_PER_WORKER;

    const uint32_t sem_ss_addr = get_semaphore(SEM_SS);
    const uint32_t sem_rs_self_addr = get_semaphore(SEM_RS_SELF);
    const uint32_t sem_rs_all_addr = get_semaphore(SEM_RS_ALL);
    const uint32_t sem_recv_addr = get_semaphore(SEM_RECV);
    const uint32_t sem_half1_addr = get_semaphore(SEM_HALF1);
    auto* sem_ss = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ss_addr);
    auto* sem_rs_self = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rs_self_addr);
    auto* sem_rs_all = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rs_all_addr);
    auto* sem_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_recv_addr);
    auto* sem_half1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_half1_addr);

    // 1. Reserve remote receive CBs at kernel entry (identical base addresses on all workers).
    if (is_stream_reducer) {
        cb_reserve_back(CB_SS_RECV, WORKERS_PER_STREAM);
    }
    cb_reserve_back(CB_RS_SELF, 1);
    const bool need_rs_all = (reduce_n < NT && reduce_s != stream);
    if (reduce_n < NT) {
        if (need_rs_all) {
            cb_reserve_back(CB_RS_ALL, 1);
        }
        cb_reserve_back(CB_RECV, WORKERS_PER_STREAM);
        if (reduce_s == 0) {
            cb_reserve_back(CB_HALF1_IN, 3);
        }
    }
    const uint32_t ss_recv_base = get_write_ptr(CB_SS_RECV);
    const uint32_t rs_self_base = get_write_ptr(CB_RS_SELF);
    const uint32_t rs_all_base = get_write_ptr(CB_RS_ALL);
    const uint32_t recv_base = get_write_ptr(CB_RECV);
    const uint32_t half1_in_base = get_write_ptr(CB_HALF1_IN);

    // 2. Read M_live if live_rows_table is provided and publish to TRISC.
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
    const bool live_fast = (m_live >= 1 && m_live <= 4);

    // 3. Two-stage input read:
    //    Stage A: chunk 0 (4 tiles) + post_in pushed immediately so TRISC starts Phase 0 early.
    //    Stage B: remaining tiles + norm_w read and widened while TRISC runs write_residual + sum_squares.
    {
        DeviceZoneScopedN("gsd_in_burst");
        const auto res_acc = TensorAccessor(res_args, res_addr, FP32_TILE_BYTES);
        const auto w_acc = TensorAccessor(norm_w_args, norm_w_addr, BF16_TILE_BYTES);
        const uint32_t wraw_ptr = get_write_ptr(CB_WRAW);
        constexpr uint32_t REST_TILES = KT_PER_WORKER - CHUNK_TILES;

        auto read_res_range = [&](uint32_t dst_base, uint32_t k0, uint32_t cnt) {
            if (live_fast) {
                const uint32_t fp32_live_bytes = m_live * FP32_ROW_BYTES;
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint64_t tile_noc = res_acc.get_noc_addr(k_start + k0 + k);
                    const uint32_t dst = dst_base + k * FP32_TILE_BYTES;
                    noc_async_read(tile_noc, dst, fp32_live_bytes);
                    noc_async_read(tile_noc + FP32_FACE_BYTES, dst + FP32_FACE_BYTES, fp32_live_bytes);
                }
            } else {
                for (uint32_t k = 0; k < cnt; ++k) {
                    noc_async_read_page(k_start + k0 + k, res_acc, dst_base + k * FP32_TILE_BYTES);
                }
            }
        };

        auto read_y_chunks = [&](uint32_t dst_base, uint32_t ch0, uint32_t ch_cnt) {
            if constexpr (Y_IS_L1 == 1) {
                for (uint32_t c = 0; c < ch_cnt; ++c) {
                    const uint32_t shard_idx = stream_slot * CHUNKS_PER_WORKER + ch0 + c;
                    const uint32_t yxy = get_common_arg_val<uint32_t>(Y_SHARD_CORES_OFF + shard_idx);
                    const uint32_t yx = yxy >> 16;
                    const uint32_t yy = yxy & 0xFFFFU;
                    const uint32_t dst_ch = dst_base + c * CHUNK_TILES * Y_TILE_BYTES;
                    if (live_fast) {
                        const uint32_t y_live_bytes = m_live * Y_ROW_BYTES;
                        for (uint32_t k = 0; k < CHUNK_TILES; ++k) {
                            const uint32_t src = y_addr + k * Y_TILE_BYTES;
                            const uint32_t dst = dst_ch + k * Y_TILE_BYTES;
                            noc_async_read(get_noc_addr(yx, yy, src), dst, y_live_bytes);
                            noc_async_read(get_noc_addr(yx, yy, src + Y_FACE_BYTES), dst + Y_FACE_BYTES, y_live_bytes);
                        }
                    } else {
                        noc_async_read(get_noc_addr(yx, yy, y_addr), dst_ch, CHUNK_TILES * Y_TILE_BYTES);
                    }
                }
            } else {
                const auto y_acc = TensorAccessor(y_args, y_addr, Y_TILE_BYTES);
                const uint32_t k0 = ch0 * CHUNK_TILES;
                const uint32_t cnt = ch_cnt * CHUNK_TILES;
                if (live_fast) {
                    const uint32_t y_live_bytes = m_live * Y_ROW_BYTES;
                    for (uint32_t k = 0; k < cnt; ++k) {
                        const uint64_t tile_noc = y_acc.get_noc_addr(col_tile0 + k0 + k);
                        const uint32_t dst = dst_base + k * Y_TILE_BYTES;
                        noc_async_read(tile_noc, dst, y_live_bytes);
                        noc_async_read(tile_noc + Y_FACE_BYTES, dst + Y_FACE_BYTES, y_live_bytes);
                    }
                } else {
                    for (uint32_t k = 0; k < cnt; ++k) {
                        noc_async_read_page(col_tile0 + k0 + k, y_acc, dst_base + k * Y_TILE_BYTES);
                    }
                }
            }
        };

        auto read_sh_chunks = [&](uint32_t dst_base, uint32_t ch0, uint32_t ch_cnt) {
            if constexpr (SHARED_IS_L1 == 1) {
                for (uint32_t c = 0; c < ch_cnt; ++c) {
                    const uint32_t shard_idx = stream_slot * CHUNKS_PER_WORKER + ch0 + c;
                    const uint32_t sxy = get_common_arg_val<uint32_t>(SH_SHARD_CORES_OFF + shard_idx);
                    const uint32_t sx = sxy >> 16;
                    const uint32_t sy = sxy & 0xFFFFU;
                    const uint32_t dst_ch = dst_base + c * CHUNK_TILES * SHARED_TILE_BYTES;
                    if (live_fast) {
                        const uint32_t sh_live_bytes = m_live * SHARED_ROW_BYTES;
                        for (uint32_t k = 0; k < CHUNK_TILES; ++k) {
                            const uint32_t src = shared_addr + k * SHARED_TILE_BYTES;
                            const uint32_t dst = dst_ch + k * SHARED_TILE_BYTES;
                            noc_async_read(get_noc_addr(sx, sy, src), dst, sh_live_bytes);
                            noc_async_read(
                                get_noc_addr(sx, sy, src + SHARED_FACE_BYTES), dst + SHARED_FACE_BYTES, sh_live_bytes);
                        }
                    } else {
                        noc_async_read(get_noc_addr(sx, sy, shared_addr), dst_ch, CHUNK_TILES * SHARED_TILE_BYTES);
                    }
                }
            } else {
                const auto sh_acc = TensorAccessor(shared_args, shared_addr, SHARED_TILE_BYTES);
                const uint32_t k0 = ch0 * CHUNK_TILES;
                const uint32_t cnt = ch_cnt * CHUNK_TILES;
                if (live_fast) {
                    const uint32_t sh_live_bytes = m_live * SHARED_ROW_BYTES;
                    for (uint32_t k = 0; k < cnt; ++k) {
                        const uint64_t tile_noc = sh_acc.get_noc_addr(col_tile0 + k0 + k);
                        const uint32_t dst = dst_base + k * SHARED_TILE_BYTES;
                        noc_async_read(tile_noc, dst, sh_live_bytes);
                        noc_async_read(tile_noc + SHARED_FACE_BYTES, dst + SHARED_FACE_BYTES, sh_live_bytes);
                    }
                } else {
                    for (uint32_t k = 0; k < cnt; ++k) {
                        noc_async_read_page(col_tile0 + k0 + k, sh_acc, dst_base + k * SHARED_TILE_BYTES);
                    }
                }
            }
        };

        // Stage A: chunk 0 + post_in (+ norm_w in the same burst when REST_TILES == 0).
        cb_reserve_back(CB_RES, CHUNK_TILES);
        read_res_range(get_write_ptr(CB_RES), 0, CHUNK_TILES);
        uint32_t post_raw_ptr = 0;
        if constexpr (HAS_WRITE == 1) {
            cb_reserve_back(CB_Y, CHUNK_TILES);
            read_y_chunks(get_write_ptr(CB_Y), 0, 1);
            if constexpr (HAS_FFN_COMBINE == 1) {
                cb_reserve_back(CB_SHARED, CHUNK_TILES);
                read_sh_chunks(get_write_ptr(CB_SHARED), 0, 1);
            }
            post_raw_ptr = get_write_ptr(CB_POST_RAW);
            if constexpr (POST_IN_IS_L1 == 1) {
                const uint32_t px = post_in_l1_xy >> 16;
                const uint32_t py = post_in_l1_xy & 0xFFFFU;
                const uint32_t post_bytes = live_fast ? (m_live * FP32_ROW_BYTES) : FP32_TILE_BYTES;
                noc_async_read(get_noc_addr(px, py, post_in_addr), post_raw_ptr, post_bytes);
            } else {
                const auto post_acc = TensorAccessor(post_in_args, post_in_addr, FP32_TILE_BYTES);
                if (live_fast) {
                    noc_async_read(post_acc.get_noc_addr(0), post_raw_ptr, m_live * FP32_ROW_BYTES);
                } else {
                    noc_async_read_page(0, post_acc, post_raw_ptr);
                }
            }
        }
        if constexpr (REST_TILES == 0) {
            for (uint32_t k = 0; k < KT_PER_WORKER; ++k) {
                noc_async_read(w_acc.get_noc_addr(k_start + k), wraw_ptr + k * BF16_TILE_BYTES, W_ROW0_BYTES);
            }
            cb_reserve_back(CB_NORM_W, KT_PER_WORKER);
        }
        noc_async_read_barrier();

        if constexpr (HAS_WRITE == 1) {
            cb_reserve_back(CB_POST, 1);
            const auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(post_raw_ptr);
            auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_POST));
            if (live_fast) {
                for (uint32_t r = 0; r < m_live; ++r) {
                    const uint32_t val = src[r * 16 + stream];
                    for (uint32_t j = 0; j < 16; ++j) {
                        dst[r * 16 + j] = val;
                        dst[256 + r * 16 + j] = val;
                    }
                }
            } else {
                for (uint32_t r = 0; r < 16; ++r) {
                    dst[r * 16] = src[r * 16 + stream];
                    dst[512 + r * 16] = src[512 + r * 16 + stream];
                }
            }
            cb_push_back(CB_POST, 1);
            cb_push_back(CB_Y, CHUNK_TILES);
            if constexpr (HAS_FFN_COMBINE == 1) {
                cb_push_back(CB_SHARED, CHUNK_TILES);
            }
        }
        cb_push_back(CB_RES, CHUNK_TILES);

        // Stage B: remaining tiles + norm_w (only when REST_TILES > 0).
        if constexpr (REST_TILES > 0) {
            cb_reserve_back(CB_RES, REST_TILES);
            read_res_range(get_write_ptr(CB_RES), CHUNK_TILES, REST_TILES);
            if constexpr (HAS_WRITE == 1) {
                cb_reserve_back(CB_Y, REST_TILES);
                read_y_chunks(get_write_ptr(CB_Y), 1, CHUNKS_PER_WORKER - 1);
                if constexpr (HAS_FFN_COMBINE == 1) {
                    cb_reserve_back(CB_SHARED, REST_TILES);
                    read_sh_chunks(get_write_ptr(CB_SHARED), 1, CHUNKS_PER_WORKER - 1);
                }
            }
            for (uint32_t k = 0; k < KT_PER_WORKER; ++k) {
                noc_async_read(w_acc.get_noc_addr(k_start + k), wraw_ptr + k * BF16_TILE_BYTES, W_ROW0_BYTES);
            }
            cb_reserve_back(CB_NORM_W, KT_PER_WORKER);
            noc_async_read_barrier();

            if constexpr (HAS_WRITE == 1) {
                cb_push_back(CB_Y, REST_TILES);
                if constexpr (HAS_FFN_COMBINE == 1) {
                    cb_push_back(CB_SHARED, REST_TILES);
                }
            }
            cb_push_back(CB_RES, REST_TILES);
        }

        // Widen BF16 norm_w row 0 into FP32 CB_NORM_W (fast path for m_live == 1 using 32-bit loads).
        const uint32_t w_dst = get_write_ptr(CB_NORM_W);
        if (m_live == 1) {
            for (uint32_t k = 0; k < KT_PER_WORKER; ++k) {
                const auto* src32 = reinterpret_cast<const tt_l1_ptr uint32_t*>(wraw_ptr + k * BF16_TILE_BYTES);
                auto* dst = reinterpret_cast<tt_l1_ptr uint32_t*>(w_dst + k * FP32_TILE_BYTES);
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t p0 = src32[i];
                    dst[2 * i] = p0 << 16;
                    dst[2 * i + 1] = p0 & 0xFFFF0000U;
                    const uint32_t p1 = src32[128 + i];
                    dst[256 + 2 * i] = p1 << 16;
                    dst[256 + 2 * i + 1] = p1 & 0xFFFF0000U;
                }
            }
        } else {
            for (uint32_t k = 0; k < KT_PER_WORKER; ++k) {
                const auto* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(wraw_ptr + k * BF16_TILE_BYTES);
                auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_dst + k * FP32_TILE_BYTES);
                for (uint32_t i = 0; i < 16; ++i) {
                    const uint32_t v0 = static_cast<uint32_t>(src[i]) << 16;
                    const uint32_t v1 = static_cast<uint32_t>(src[256 + i]) << 16;
                    dst[i] = v0;
                    dst[256 + i] = v1;
                    if (live_fast) {
                        for (uint32_t r = 1; r < m_live; ++r) {
                            dst[r * 16 + i] = v0;
                            dst[256 + r * 16 + i] = v1;
                        }
                    }
                }
            }
        }
        cb_push_back(CB_NORM_W, KT_PER_WORKER);
    }

    // 4. Send ss_local to stream reducer; stream reducer waits for SEM_SS and pushes CB_SS_RECV.
    const uint32_t xfer_bytes = live_fast ? (m_live * FP32_ROW_BYTES) : FP32_TILE_BYTES;
    {
        DeviceZoneScopedN("gsd_ss_tx");
        const uint32_t sr_xy = get_common_arg_val<uint32_t>(STREAM_RED_CORES_OFF + stream);
        const uint32_t srx = sr_xy >> 16;
        const uint32_t sry = sr_xy & 0xFFFFU;

        cb_wait_front(CB_SS_PART, 1);
        noc_async_write(
            get_read_ptr(CB_SS_PART), get_noc_addr(srx, sry, ss_recv_base + stream_slot * FP32_TILE_BYTES), xfer_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(srx, sry, sem_ss_addr), 1);
        cb_pop_front(CB_SS_PART, 1);

        if (is_stream_reducer) {
            noc_semaphore_wait(sem_ss, WORKERS_PER_STREAM);
            noc_semaphore_set(sem_ss, 0);
            cb_push_back(CB_SS_RECV, WORKERS_PER_STREAM);
        }
    }

    // 5. Fire non-blocking DRAM writes for all KT_PER_WORKER tiles of r' (overlapped with matmul).
    if constexpr (HAS_WRITE == 1) {
        DeviceZoneScopedN("gsd_rprime_wr");
        cb_wait_front(CB_RPRIME, KT_PER_WORKER);
        const auto res_out_acc = TensorAccessor(res_out_args, res_out_addr, FP32_TILE_BYTES);
        const uint32_t rp_base = get_read_ptr(CB_RPRIME);
        if (live_fast) {
            const uint32_t live_bytes = m_live * FP32_ROW_BYTES;
            for (uint32_t k = 0; k < KT_PER_WORKER; ++k) {
                const uint32_t src = rp_base + k * FP32_TILE_BYTES;
                const uint64_t tile_noc = res_out_acc.get_noc_addr(k_start + k);
                noc_async_write(src, tile_noc, live_bytes);
                noc_async_write(src + FP32_FACE_BYTES, tile_noc + FP32_FACE_BYTES, live_bytes);
            }
        } else {
            for (uint32_t k = 0; k < KT_PER_WORKER; ++k) {
                noc_async_write_page(k_start + k, res_out_acc, rp_base + k * FP32_TILE_BYTES);
            }
        }
    }

    // 6. On stream reducers: distribute r_s to stream workers (CB_RS_SELF via 2x8 row multicast when compact)
    // and only to stream_down_reducers outside this stream (CB_RS_ALL).
    if (is_stream_reducer) {
        DeviceZoneScopedN("gsd_rs_tx");
        cb_wait_front(CB_RS_OUT, 1);
        const uint32_t rs_src = get_read_ptr(CB_RS_OUT);
        const uint32_t rs_mask = get_common_arg_val<uint32_t>(RS_ALL_MASK_OFF + stream);
        const uint32_t red_off = STREAM_REDUCERS_OFF + stream * NT;

        if constexpr (COMPACT_MCAST == 1) {
            const uint32_t b0 = stream * 2U;
            const uint32_t b1 = b0 + 1U;
            const uint32_t s0 = get_common_arg_val<uint32_t>(WORKER_CORES_OFF + 2U * b0);
            const uint32_t e0 = get_common_arg_val<uint32_t>(WORKER_CORES_OFF + 2U * b0 + 1U);
            const uint32_t s1 = get_common_arg_val<uint32_t>(WORKER_CORES_OFF + 2U * b1);
            const uint32_t e1 = get_common_arg_val<uint32_t>(WORKER_CORES_OFF + 2U * b1 + 1U);
            const uint64_t m0 = get_noc_multicast_addr(s0 >> 16, s0 & 0xFFFFU, e0 >> 16, e0 & 0xFFFFU, rs_self_base);
            const uint64_t m1 = get_noc_multicast_addr(s1 >> 16, s1 & 0xFFFFU, e1 >> 16, e1 & 0xFFFFU, rs_self_base);
            noc_async_write_multicast_loopback_src(rs_src, m0, xfer_bytes, 8);
            noc_async_write_multicast_loopback_src(rs_src, m1, xfer_bytes, 8);
            for (uint32_t n = 0; n < NT; ++n) {
                if ((rs_mask >> n) & 1U) {
                    const uint32_t dxy = get_common_arg_val<uint32_t>(red_off + n);
                    noc_async_write(rs_src, get_noc_addr(dxy >> 16, dxy & 0xFFFFU, rs_all_base), xfer_bytes);
                }
            }
            noc_async_write_barrier();
            *sem_rs_self = 1U;
            const uint64_t sm0 =
                get_noc_multicast_addr(s0 >> 16, s0 & 0xFFFFU, e0 >> 16, e0 & 0xFFFFU, sem_rs_self_addr);
            const uint64_t sm1 =
                get_noc_multicast_addr(s1 >> 16, s1 & 0xFFFFU, e1 >> 16, e1 & 0xFFFFU, sem_rs_self_addr);
            noc_semaphore_set_multicast_loopback_src(sem_rs_self_addr, sm0, 8);
            noc_semaphore_set_multicast_loopback_src(sem_rs_self_addr, sm1, 8);
            for (uint32_t n = 0; n < NT; ++n) {
                if ((rs_mask >> n) & 1U) {
                    const uint32_t dxy = get_common_arg_val<uint32_t>(red_off + n);
                    noc_semaphore_inc(get_noc_addr(dxy >> 16, dxy & 0xFFFFU, sem_rs_all_addr), 1);
                }
            }
        } else {
            for (uint32_t w = 0; w < WORKERS_PER_STREAM; ++w) {
                const uint32_t wxy = get_common_arg_val<uint32_t>(WORKER_CORES_OFF + stream * WORKERS_PER_STREAM + w);
                noc_async_write(rs_src, get_noc_addr(wxy >> 16, wxy & 0xFFFFU, rs_self_base), xfer_bytes);
            }
            for (uint32_t n = 0; n < NT; ++n) {
                if ((rs_mask >> n) & 1U) {
                    const uint32_t dxy = get_common_arg_val<uint32_t>(red_off + n);
                    noc_async_write(rs_src, get_noc_addr(dxy >> 16, dxy & 0xFFFFU, rs_all_base), xfer_bytes);
                }
            }
            noc_async_write_barrier();
            for (uint32_t w = 0; w < WORKERS_PER_STREAM; ++w) {
                const uint32_t wxy = get_common_arg_val<uint32_t>(WORKER_CORES_OFF + stream * WORKERS_PER_STREAM + w);
                noc_semaphore_inc(get_noc_addr(wxy >> 16, wxy & 0xFFFFU, sem_rs_self_addr), 1);
            }
            for (uint32_t n = 0; n < NT; ++n) {
                if ((rs_mask >> n) & 1U) {
                    const uint32_t dxy = get_common_arg_val<uint32_t>(red_off + n);
                    noc_semaphore_inc(get_noc_addr(dxy >> 16, dxy & 0xFFFFU, sem_rs_all_addr), 1);
                }
            }
        }
        cb_pop_front(CB_RS_OUT, 1);
    }

    // 7. Send all NT completed FP32 matmul partials (CB_PART -> CB_RECV) behind a single barrier.
    {
        DeviceZoneScopedN("gsd_part_tx");
        const uint32_t red_off = STREAM_REDUCERS_OFF + stream * NT;
        const uint32_t slot_off = stream_slot * FP32_TILE_BYTES;
        const uint32_t part_live_bytes = m_live * FP32_ROW_BYTES;
        const uint32_t part_base = get_read_ptr(CB_PART);
        for (uint32_t n = 0; n < NT; ++n) {
            const uint32_t rxy = get_common_arg_val<uint32_t>(red_off + n);
            const uint32_t rx = rxy >> 16;
            const uint32_t ry = rxy & 0xFFFFU;
            cb_wait_front(CB_PART, n + 1);
            const uint32_t src = part_base + n * FP32_TILE_BYTES;
            const uint32_t dst_off = recv_base + slot_off;
            if (live_fast) {
                noc_async_write(src, get_noc_addr(rx, ry, dst_off), part_live_bytes);
                noc_async_write(
                    src + FP32_FACE_BYTES, get_noc_addr(rx, ry, dst_off + FP32_FACE_BYTES), part_live_bytes);
            } else {
                noc_async_write(src, get_noc_addr(rx, ry, dst_off), FP32_TILE_BYTES);
            }
        }
        noc_async_write_barrier();
        for (int n = static_cast<int>(NT) - 1; n >= 0; --n) {
            const uint32_t rxy = get_common_arg_val<uint32_t>(red_off + static_cast<uint32_t>(n));
            noc_semaphore_inc(get_noc_addr(rxy >> 16, rxy & 0xFFFFU, sem_recv_addr), 1);
        }
        cb_pop_front(CB_PART, NT);
    }

    // 8. Push CB_RS_SELF (already arrived via multicast during matmul!) on all 64 cores.
    {
        noc_semaphore_wait(sem_rs_self, 1);
        noc_semaphore_set(sem_rs_self, 0);
        if (live_fast) {
            auto* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rs_self_base);
            for (uint32_t r = 0; r < m_live; ++r) {
                const uint32_t val = sc[r * 16];
                for (uint32_t j = 0; j < 16; ++j) {
                    sc[r * 16 + j] = val;
                    sc[256 + r * 16 + j] = val;
                }
            }
        }
        cb_push_back(CB_RS_SELF, 1);
    }

    auto run_xn_write = [&]() {
        // Fire non-blocking xn_out writes.
        if constexpr (XN_MODE == 0) {
            DeviceZoneScopedN("gsd_xn_dram");
            const auto xn_acc = TensorAccessor(xn_args, xn_addr, FP32_TILE_BYTES);
            const uint32_t live_bytes = m_live * FP32_ROW_BYTES;
            for (uint32_t k = 0; k < KT_PER_WORKER; ++k) {
                cb_wait_front(CB_XN, k + 1);
                const uint32_t src = get_read_ptr(CB_XN) + k * FP32_TILE_BYTES;
                if (live_fast) {
                    const uint64_t tile_noc = xn_acc.get_noc_addr(k_start + k);
                    noc_async_write(src, tile_noc, live_bytes);
                    noc_async_write(src + FP32_FACE_BYTES, tile_noc + FP32_FACE_BYTES, live_bytes);
                } else {
                    noc_async_write_page(k_start + k, xn_acc, src);
                }
            }
        } else if constexpr (XN_MODE == 2 && XN_COMMON_16C == 1) {
            DeviceZoneScopedN("gsd_xn_l1");
            const uint32_t shard_idx = k_start / XN_TILES_PER_SHARD;
            const uint32_t first_tile_in_shard = k_start % XN_TILES_PER_SHARD;
            const uint32_t sxy = get_common_arg_val<uint32_t>(XN_SHARD_CORES_OFF + shard_idx);
            const uint32_t sx = sxy >> 16;
            const uint32_t sy = sxy & 0xFFFFU;
            const uint32_t base_off = first_tile_in_shard * FP32_TILE_BYTES;
            const uint32_t live_bytes = m_live * FP32_ROW_BYTES;
            for (uint32_t t = 0; t < KT_PER_WORKER; ++t) {
                cb_wait_front(CB_XN, t + 1);
                const uint32_t src = get_read_ptr(CB_XN) + t * FP32_TILE_BYTES;
                const uint32_t dst = xn_addr + base_off + t * FP32_TILE_BYTES;
                if (live_fast) {
                    noc_async_write(src, get_noc_addr(sx, sy, dst), live_bytes);
                    noc_async_write(src + FP32_FACE_BYTES, get_noc_addr(sx, sy, dst + FP32_FACE_BYTES), live_bytes);
                } else {
                    noc_async_write(src, get_noc_addr(sx, sy, dst), FP32_TILE_BYTES);
                }
            }
        } else if constexpr (XN_MODE == 2) {
            DeviceZoneScopedN("gsd_xn_l1");
            const uint32_t num_shards = get_arg_val<uint32_t>(XN_ARG_OFF);
            const uint32_t first_tile_in_shard = get_arg_val<uint32_t>(XN_ARG_OFF + 1);
            const uint32_t tiles_per_write = (XN_TILES_PER_SHARD < KT_PER_WORKER) ? XN_TILES_PER_SHARD : KT_PER_WORKER;
            const uint32_t live_bytes = m_live * FP32_ROW_BYTES;
            uint32_t k_idx = 0;
            for (uint32_t s = 0; s < num_shards; ++s) {
                const uint32_t sxy = get_arg_val<uint32_t>(XN_ARG_OFF + 2 + s);
                const uint32_t sx = sxy >> 16;
                const uint32_t sy = sxy & 0xFFFFU;
                const uint32_t base_off = (s == 0 ? first_tile_in_shard : 0U) * FP32_TILE_BYTES;
                for (uint32_t t = 0; t < tiles_per_write; ++t) {
                    cb_wait_front(CB_XN, k_idx + 1);
                    const uint32_t src = get_read_ptr(CB_XN) + k_idx * FP32_TILE_BYTES;
                    const uint32_t dst = xn_addr + base_off + t * FP32_TILE_BYTES;
                    if (live_fast) {
                        noc_async_write(src, get_noc_addr(sx, sy, dst), live_bytes);
                        noc_async_write(src + FP32_FACE_BYTES, get_noc_addr(sx, sy, dst + FP32_FACE_BYTES), live_bytes);
                    } else {
                        noc_async_write(src, get_noc_addr(sx, sy, dst), FP32_TILE_BYTES);
                    }
                    ++k_idx;
                }
            }
        }
    };

    auto run_down_reduce_io = [&]() {
        {
            DeviceZoneScopedN("gsd_recv_wait");
            if (need_rs_all) {
                noc_semaphore_wait(sem_rs_all, 1);
                noc_semaphore_set(sem_rs_all, 0);
                if (live_fast) {
                    auto* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rs_all_base);
                    for (uint32_t r = 0; r < m_live; ++r) {
                        const uint32_t val = sc[r * 16];
                        for (uint32_t j = 0; j < 16; ++j) {
                            sc[r * 16 + j] = val;
                            sc[256 + r * 16 + j] = val;
                        }
                    }
                }
                cb_push_back(CB_RS_ALL, 1);
            }

            noc_semaphore_wait(sem_recv, WORKERS_PER_STREAM);
            noc_semaphore_set(sem_recv, 0);
            cb_push_back(CB_RECV, WORKERS_PER_STREAM);
        }

        if (reduce_s > 0) {
            // Send z_s to stream-0 final down reducer core reduce_n at slot (reduce_s - 1).
            cb_wait_front(CB_HALF1_OUT, 1);
            const uint32_t src = get_read_ptr(CB_HALF1_OUT);
            const uint32_t dxy = get_common_arg_val<uint32_t>(STREAM_REDUCERS_OFF + reduce_n);
            const uint32_t dx = dxy >> 16;
            const uint32_t dy = dxy & 0xFFFFU;
            const uint32_t dst_off = half1_in_base + (reduce_s - 1U) * FP32_TILE_BYTES;
            if (live_fast) {
                const uint32_t live_bytes = m_live * FP32_ROW_BYTES;
                noc_async_write(src, get_noc_addr(dx, dy, dst_off), live_bytes);
                noc_async_write(src + FP32_FACE_BYTES, get_noc_addr(dx, dy, dst_off + FP32_FACE_BYTES), live_bytes);
            } else {
                noc_async_write(src, get_noc_addr(dx, dy, dst_off), FP32_TILE_BYTES);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(dx, dy, sem_half1_addr), 1);
            cb_pop_front(CB_HALF1_OUT, 1);
        } else {
            // Wait for z_1, z_2, z_3 from stream 1..3 reducers and push CB_HALF1_IN (3 tiles) to TRISC.
            noc_semaphore_wait(sem_half1, 3);
            noc_semaphore_set(sem_half1, 0);
            cb_push_back(CB_HALF1_IN, 3);

            if (reduce_n < 8) {
                if constexpr (ACT_IS_L1_SHARDED == 0) {
                    DeviceZoneScopedN("gsd_act_wr");
                    const auto act_acc = TensorAccessor(act_args, act_addr, FP32_TILE_BYTES);
                    cb_wait_front(CB_OUT, 1);
                    noc_async_write_page(reduce_n, act_acc, get_read_ptr(CB_OUT));
                    noc_async_write_barrier();
                    cb_pop_front(CB_OUT, 1);
                }
            } else if constexpr (EMIT_INJECT == 1) {
                DeviceZoneScopedN("gsd_post_wr");
                cb_wait_front(CB_OUT, 1);
                const uint32_t src = get_read_ptr(CB_OUT);
                if constexpr (POST_OUT_IS_L1 == 1) {
                    const uint32_t post_bytes = live_fast ? (m_live * FP32_ROW_BYTES) : FP32_TILE_BYTES;
                    for (uint32_t p = 0; p < 4; ++p) {
                        const uint32_t pxy = get_common_arg_val<uint32_t>(POST_CORES_OFF + p);
                        noc_async_write(src, get_noc_addr(pxy >> 16, pxy & 0xFFFFU, post_out_addr), post_bytes);
                    }
                    noc_async_write_barrier();
                } else {
                    const auto post_acc = TensorAccessor(post_out_args, post_out_addr, FP32_TILE_BYTES);
                    noc_async_write_page(0, post_acc, src);
                    noc_async_write_barrier();
                }
                cb_pop_front(CB_OUT, 1);
            }
        }
    };

    // 9-10. Match compute.cpp order with single call sites so BRISC text stays compact under Watcher.
    const bool reduce_first = (reduce_n < NT && reduce_s > 0);
    for (uint32_t step = 0; step < 2U; ++step) {
        if ((step == 0U) == reduce_first) {
            if (reduce_n < NT) {
                run_down_reduce_io();
            }
        } else {
            run_xn_write();
        }
    }

    noc_async_write_barrier();
    if constexpr (XN_MODE != 1) {
        cb_pop_front(CB_XN, KT_PER_WORKER);
    }
    if constexpr (HAS_WRITE == 1) {
        cb_pop_front(CB_RPRIME, KT_PER_WORKER);
    }

    noc_async_atomic_barrier();
}
