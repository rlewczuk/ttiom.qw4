// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1) for 64-core gr_read (CoreRange {0,0}..{7,7}):
//   - Optional Write+Norm prologue (4 tiles/core, stream multicast scale, direct BF16 norm_w).
//   - GrDown 1-stage exact reduction (16 workers -> 9 global reducers) + semaphore-synced multicast of act[0..7].
//   - GrUpMix 4-tile scatter + 1-tile/core mix + Direct16c L1 or DRAM output writes.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kFp32TileBytes = 4096;
constexpr uint32_t kBf16TileBytes = 2048;
constexpr uint32_t kFp32FaceBytes = 1024;
constexpr uint32_t kFp32RowBytes = 64;
constexpr uint32_t kBf16FaceBytes = 512;
constexpr uint32_t kBf16RowBytes = 32;

inline void unpack_xy(uint32_t packed, uint32_t& x, uint32_t& y) {
    x = packed >> 16;
    y = packed & 0xFFFFU;
}

[[gnu::noinline]] void read_fp32_tile_or_live(uint64_t src_noc, uint32_t dst, bool fast_live, uint32_t live_bytes) {
    if (fast_live) {
        noc_async_read(src_noc, dst, live_bytes);
        noc_async_read(src_noc + kFp32FaceBytes, dst + kFp32FaceBytes, live_bytes);
    } else {
        noc_async_read(src_noc, dst, kFp32TileBytes);
    }
}

[[gnu::noinline]] void write_fp32_tile_or_live(uint32_t src, uint64_t dst_noc, bool fast_live, uint32_t live_bytes) {
    if (fast_live) {
        noc_async_write(src, dst_noc, live_bytes);
        noc_async_write(src + kFp32FaceBytes, dst_noc + kFp32FaceBytes, live_bytes);
    } else {
        noc_async_write(src, dst_noc, kFp32TileBytes);
    }
}

[[gnu::noinline]] void write_bf16_tile_or_live(
    uint32_t src, uint64_t dst_noc, bool fast_live, uint32_t bf16_live_bytes) {
    if (fast_live) {
        noc_async_write(src, dst_noc, bf16_live_bytes);
        noc_async_write(src + kBf16FaceBytes, dst_noc + kBf16FaceBytes, bf16_live_bytes);
    } else {
        noc_async_write(src, dst_noc, kBf16TileBytes);
    }
}

[[gnu::noinline]] void replicate_col_to_tile(
    const volatile tt_l1_ptr uint32_t* src,
    volatile tt_l1_ptr uint32_t* dst,
    uint32_t col,
    bool fast_live,
    uint32_t m_live) {
    const uint32_t rows = fast_live ? m_live : 16U;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t v0 = src[r * 16 + col];
        for (uint32_t j = 0; j < 16; ++j) {
            dst[r * 16 + j] = v0;
            dst[256 + r * 16 + j] = v0;
        }
        if (!fast_live) {
            const uint32_t v1 = src[512 + r * 16 + col];
            for (uint32_t j = 0; j < 16; ++j) {
                dst[512 + r * 16 + j] = v1;
                dst[768 + r * 16 + j] = v1;
            }
        }
    }
}

[[gnu::noinline]] void broadcast_norm_w_row0_bf16(uint32_t w_base, bool fast_live, uint32_t m_live) {
    if (fast_live && m_live <= 1U) {
        return;
    }
    const uint32_t rows = fast_live ? m_live : 16U;
    for (uint32_t k = 0; k < 4U; ++k) {
        auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_base + k * kBf16TileBytes);
        for (uint32_t i = 0; i < 8U; ++i) {
            const uint32_t v0 = dst[i];
            const uint32_t v1 = dst[128 + i];
            for (uint32_t r = 1U; r < rows; ++r) {
                dst[r * 8 + i] = v0;
                dst[128 + r * 8 + i] = v1;
            }
            if (!fast_live) {
                for (uint32_t r = 0; r < 16U; ++r) {
                    dst[256 + r * 8 + i] = v0;
                    dst[384 + r * 8 + i] = v1;
                }
            }
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_DOWN_PART = get_compile_time_arg_val(1);
    constexpr uint32_t CB_DOWN_IN = get_compile_time_arg_val(2);
    constexpr uint32_t CB_DOWN_RECV = get_compile_time_arg_val(3);
    constexpr uint32_t CB_DOWN_OUT = get_compile_time_arg_val(4);
    constexpr uint32_t CB_ACT = get_compile_time_arg_val(5);
    constexpr uint32_t CB_XN = get_compile_time_arg_val(6);
    constexpr uint32_t CB_UP_PART = get_compile_time_arg_val(7);
    constexpr uint32_t CB_UP_RECV = get_compile_time_arg_val(8);
    constexpr uint32_t CB_LIVE = get_compile_time_arg_val(9);
    constexpr uint32_t CB_OUT_BF16 = get_compile_time_arg_val(10);
    constexpr uint32_t CB_OUT_FP32 = get_compile_time_arg_val(11);
    constexpr uint32_t DOWN_NT = get_compile_time_arg_val(12);
    constexpr uint32_t XN_MODE = get_compile_time_arg_val(13);  // 0=DRAM, 1=L1 Sharded64c zero-copy
    constexpr uint32_t EMIT_INJECT = get_compile_time_arg_val(14);
    constexpr uint32_t POST_IS_L1_SHARDED = get_compile_time_arg_val(15);
    constexpr uint32_t OUT_BF16_MODE = get_compile_time_arg_val(16);  // 0=none, 1=DRAM, 2=Direct16c L1
    constexpr uint32_t OUT_FP32_MODE = get_compile_time_arg_val(17);  // 0=none, 1=DRAM, 2=Direct16c L1
    constexpr uint32_t MIRROR_BF16 = get_compile_time_arg_val(18);
    constexpr uint32_t MIRROR_FP32 = get_compile_time_arg_val(19);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(20);
    constexpr uint32_t LIVE_ROWS_IS_DRAM = get_compile_time_arg_val(21);
    constexpr uint32_t LIVE_PAGE_BYTES = get_compile_time_arg_val(22);
    constexpr uint32_t SEM_LOCAL_RECV = get_compile_time_arg_val(23);
    constexpr uint32_t SEM_DOWN_RECV = get_compile_time_arg_val(24);
    constexpr uint32_t SEM_UP_RECV = get_compile_time_arg_val(25);
    constexpr uint32_t WRITE_MODE = get_compile_time_arg_val(26);  // 0=None, 1=WriteNorm, 2=WriteNormFfnCombine
    constexpr uint32_t CB_WN_RES = get_compile_time_arg_val(27);
    constexpr uint32_t CB_WN_Y = get_compile_time_arg_val(28);
    constexpr uint32_t CB_WN_SHARED = get_compile_time_arg_val(29);
    constexpr uint32_t CB_WN_POST = get_compile_time_arg_val(30);
    constexpr uint32_t CB_WN_POST_RAW = get_compile_time_arg_val(31);
    constexpr uint32_t CB_WN_RPRIME = get_compile_time_arg_val(32);
    constexpr uint32_t CB_WN_W = get_compile_time_arg_val(33);
    constexpr uint32_t CB_WN_PART = get_compile_time_arg_val(34);
    constexpr uint32_t CB_WN_RECV = get_compile_time_arg_val(35);
    constexpr uint32_t CB_WN_S = get_compile_time_arg_val(36);
    constexpr uint32_t CB_WN_SCALE = get_compile_time_arg_val(37);
    constexpr uint32_t WN_RES_IS_L1 = get_compile_time_arg_val(38);
    constexpr uint32_t WN_RES_OUT_IS_L1 = get_compile_time_arg_val(39);
    constexpr uint32_t WN_Y_IS_L1 = get_compile_time_arg_val(40);
    constexpr uint32_t WN_Y_TILE_BYTES = get_compile_time_arg_val(41);
    constexpr uint32_t WN_SHARED_IS_L1 = get_compile_time_arg_val(42);
    constexpr uint32_t WN_SHARED_TILE_BYTES = get_compile_time_arg_val(43);
    constexpr uint32_t WN_POST_IN_IS_L1 = get_compile_time_arg_val(44);
    constexpr uint32_t SEM_WN_PART = get_compile_time_arg_val(45);
    constexpr uint32_t SEM_WN_SCALE = get_compile_time_arg_val(46);
    constexpr uint32_t SEM_ONE = get_compile_time_arg_val(47);
    constexpr uint32_t SEM_ACT_BASE = get_compile_time_arg_val(48);

    constexpr auto xn_args = TensorAccessorArgs<49>();
    constexpr auto post_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();
    constexpr auto out_bf16_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    constexpr auto out_fp32_args = TensorAccessorArgs<out_bf16_args.next_compile_time_args_offset()>();
    constexpr auto mirror_args = TensorAccessorArgs<out_fp32_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<mirror_args.next_compile_time_args_offset()>();
    constexpr auto wn_res_args = TensorAccessorArgs<live_args.next_compile_time_args_offset()>();
    constexpr auto wn_y_args = TensorAccessorArgs<wn_res_args.next_compile_time_args_offset()>();
    constexpr auto wn_shared_args = TensorAccessorArgs<wn_y_args.next_compile_time_args_offset()>();
    constexpr auto wn_post_in_args = TensorAccessorArgs<wn_shared_args.next_compile_time_args_offset()>();
    constexpr auto wn_norm_w_args = TensorAccessorArgs<wn_post_in_args.next_compile_time_args_offset()>();
    constexpr auto wn_res_out_args = TensorAccessorArgs<wn_norm_w_args.next_compile_time_args_offset()>();

    uint32_t arg_idx = 0;
    const uint32_t xn_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t post_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t out_bf16_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t out_fp32_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t mirror_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t live_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t cid = get_arg_val<uint32_t>(arg_idx++);

    uint32_t wn_res_addr = 0;
    uint32_t wn_y_addr = 0;
    uint32_t wn_shared_addr = 0;
    uint32_t wn_post_in_addr = 0;
    uint32_t wn_norm_w_addr = 0;
    uint32_t wn_res_out_addr = 0;
    if constexpr (WRITE_MODE != 0) {
        wn_res_addr = get_arg_val<uint32_t>(arg_idx++);
        wn_y_addr = get_arg_val<uint32_t>(arg_idx++);
        wn_shared_addr = get_arg_val<uint32_t>(arg_idx++);
        wn_post_in_addr = get_arg_val<uint32_t>(arg_idx++);
        wn_norm_w_addr = get_arg_val<uint32_t>(arg_idx++);
        wn_res_out_addr = get_arg_val<uint32_t>(arg_idx++);
    }

    const uint32_t stream = cid >> 4;
    const uint32_t chunk = cid & 15U;
    const uint32_t local_id = cid >> 2;
    const uint32_t local_sub = cid & 3U;
    const bool is_down_worker = (local_sub == 0U);
    const bool is_global_reducer = (local_sub == 1U && local_id < DOWN_NT);
    const uint32_t global_n = local_id;
    const uint32_t stream_tile0 = cid * 4U;
    const uint32_t col_tile0 = chunk * 4U;

    const uint32_t sem_local_recv_addr = get_semaphore(SEM_LOCAL_RECV);
    auto* sem_local_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_local_recv_addr);
    const uint32_t sem_down_recv_addr = get_semaphore(SEM_DOWN_RECV);
    auto* sem_down_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_down_recv_addr);
    const uint32_t sem_up_recv_addr = get_semaphore(SEM_UP_RECV);
    auto* sem_up_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_up_recv_addr);
    const uint32_t sem_one_addr = get_semaphore(SEM_ONE);

    // Reserve peer-targeted CBs up front so base addresses match across all 64 cores.
    if (is_global_reducer) {
        cb_reserve_back(CB_DOWN_RECV, 16);
    }
    const uint32_t down_recv_base = get_write_ptr(CB_DOWN_RECV);
    cb_reserve_back(CB_ACT, 8);
    const uint32_t act_base = get_write_ptr(CB_ACT);
    cb_reserve_back(CB_UP_RECV, 4);
    const uint32_t up_recv_base = get_write_ptr(CB_UP_RECV);

    // 1. Read M_live once into CB_LIVE.
    uint32_t m_live = 32;
    if constexpr (HAS_LIVE_ROWS != 0) {
        cb_reserve_back(CB_LIVE, 1);
        const uint32_t live_l1 = get_write_ptr(CB_LIVE);
        const auto live_acc = TensorAccessor(live_args, live_addr, LIVE_PAGE_BYTES);
        constexpr uint32_t READ_BYTES = LIVE_ROWS_IS_DRAM ? 64U : 4U;
        noc_async_read(live_acc.get_noc_addr(0), live_l1, READ_BYTES);
        noc_async_read_barrier();
        m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(live_l1);
        cb_push_back(CB_LIVE, 1);
    }
    const bool fast_live = (m_live >= 1 && m_live <= 4);
    const uint32_t live_bytes = fast_live ? (m_live * kFp32RowBytes) : kFp32FaceBytes;
    const uint32_t xfer_bytes = fast_live ? live_bytes : kFp32TileBytes;

    // 2. Optional 64-core Write+Norm prologue (4 tiles/core).
    if constexpr (WRITE_MODE != 0) {
        constexpr bool HAS_FFN_COMBINE = (WRITE_MODE == 2);
        constexpr uint32_t WN_Y_FACE_BYTES = WN_Y_TILE_BYTES / 4U;
        constexpr uint32_t WN_Y_ROW_BYTES = WN_Y_FACE_BYTES / 16U;
        constexpr uint32_t WN_SH_FACE_BYTES = WN_SHARED_TILE_BYTES / 4U;
        constexpr uint32_t WN_SH_ROW_BYTES = WN_SH_FACE_BYTES / 16U;

        const uint32_t sem_wn_part_addr = get_semaphore(SEM_WN_PART);
        auto* sem_wn_part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_wn_part_addr);
        const uint32_t sem_wn_scale_addr = get_semaphore(SEM_WN_SCALE);
        auto* sem_wn_scale = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_wn_scale_addr);

        if (chunk == 0) {
            cb_reserve_back(CB_WN_RECV, 16);
        }
        const uint32_t wn_recv_base = get_write_ptr(CB_WN_RECV);
        cb_reserve_back(CB_WN_SCALE, 1);
        const uint32_t wn_scale_base = get_write_ptr(CB_WN_SCALE);

        // Issue all input reads (residual if DRAM, y, optional shared_y, post_in) in one pipelined batch.
        if constexpr (WN_RES_IS_L1 != 0) {
            cb_reserve_back(CB_WN_RES, 4);
            cb_push_back(CB_WN_RES, 4);
        } else {
            cb_reserve_back(CB_WN_RES, 4);
            const auto res_acc = TensorAccessor(wn_res_args, wn_res_addr, kFp32TileBytes);
            const uint32_t res_dst = get_write_ptr(CB_WN_RES);
            for (uint32_t k = 0; k < 4U; ++k) {
                read_fp32_tile_or_live(
                    res_acc.get_noc_addr(stream_tile0 + k), res_dst + k * kFp32TileBytes, fast_live, live_bytes);
            }
        }

        cb_reserve_back(CB_WN_Y, 4);
        const uint32_t y_dst = get_write_ptr(CB_WN_Y);
        const uint32_t y_live_bytes = m_live * WN_Y_ROW_BYTES;
        if constexpr (WN_Y_IS_L1 != 0) {
            uint32_t yx = 0;
            uint32_t yy = 0;
            unpack_xy(get_common_arg_val<uint32_t>(64U + chunk), yx, yy);
            if (fast_live) {
                for (uint32_t k = 0; k < 4U; ++k) {
                    const uint32_t src = wn_y_addr + k * WN_Y_TILE_BYTES;
                    const uint32_t dst = y_dst + k * WN_Y_TILE_BYTES;
                    noc_async_read(get_noc_addr(yx, yy, src), dst, y_live_bytes);
                    noc_async_read(get_noc_addr(yx, yy, src + WN_Y_FACE_BYTES), dst + WN_Y_FACE_BYTES, y_live_bytes);
                }
            } else {
                noc_async_read(get_noc_addr(yx, yy, wn_y_addr), y_dst, 4U * WN_Y_TILE_BYTES);
            }
        } else {
            const auto y_acc = TensorAccessor(wn_y_args, wn_y_addr, WN_Y_TILE_BYTES);
            for (uint32_t k = 0; k < 4U; ++k) {
                const uint64_t src_noc = y_acc.get_noc_addr(col_tile0 + k);
                const uint32_t dst = y_dst + k * WN_Y_TILE_BYTES;
                if (fast_live) {
                    noc_async_read(src_noc, dst, y_live_bytes);
                    noc_async_read(src_noc + WN_Y_FACE_BYTES, dst + WN_Y_FACE_BYTES, y_live_bytes);
                } else {
                    noc_async_read(src_noc, dst, WN_Y_TILE_BYTES);
                }
            }
        }

        if constexpr (HAS_FFN_COMBINE) {
            cb_reserve_back(CB_WN_SHARED, 4);
            const uint32_t sh_dst = get_write_ptr(CB_WN_SHARED);
            const uint32_t sh_live_bytes = m_live * WN_SH_ROW_BYTES;
            if constexpr (WN_SHARED_IS_L1 != 0) {
                uint32_t sx = 0;
                uint32_t sy = 0;
                unpack_xy(get_common_arg_val<uint32_t>(64U + chunk), sx, sy);
                if (fast_live) {
                    for (uint32_t k = 0; k < 4U; ++k) {
                        const uint32_t src = wn_shared_addr + k * WN_SHARED_TILE_BYTES;
                        const uint32_t dst = sh_dst + k * WN_SHARED_TILE_BYTES;
                        noc_async_read(get_noc_addr(sx, sy, src), dst, sh_live_bytes);
                        noc_async_read(
                            get_noc_addr(sx, sy, src + WN_SH_FACE_BYTES), dst + WN_SH_FACE_BYTES, sh_live_bytes);
                    }
                } else {
                    noc_async_read(get_noc_addr(sx, sy, wn_shared_addr), sh_dst, 4U * WN_SHARED_TILE_BYTES);
                }
            } else {
                const auto sh_acc = TensorAccessor(wn_shared_args, wn_shared_addr, WN_SHARED_TILE_BYTES);
                for (uint32_t k = 0; k < 4U; ++k) {
                    const uint64_t src_noc = sh_acc.get_noc_addr(col_tile0 + k);
                    const uint32_t dst = sh_dst + k * WN_SHARED_TILE_BYTES;
                    if (fast_live) {
                        noc_async_read(src_noc, dst, sh_live_bytes);
                        noc_async_read(src_noc + WN_SH_FACE_BYTES, dst + WN_SH_FACE_BYTES, sh_live_bytes);
                    } else {
                        noc_async_read(src_noc, dst, WN_SHARED_TILE_BYTES);
                    }
                }
            }
        }

        const uint32_t post_raw_ptr = get_write_ptr(CB_WN_POST_RAW);
        if constexpr (WN_POST_IN_IS_L1 != 0) {
            uint32_t px = 0;
            uint32_t py = 0;
            unpack_xy(get_common_arg_val<uint32_t>(80U + stream), px, py);
            noc_async_read(get_noc_addr(px, py, wn_post_in_addr), post_raw_ptr, xfer_bytes);
        } else {
            const auto p_acc = TensorAccessor(wn_post_in_args, wn_post_in_addr, kFp32TileBytes);
            if (fast_live) {
                noc_async_read(p_acc.get_noc_addr(0), post_raw_ptr, live_bytes);
            } else {
                noc_async_read_page(0, p_acc, post_raw_ptr);
            }
        }

        noc_async_read_barrier();

        cb_reserve_back(CB_WN_POST, 1);
        replicate_col_to_tile(
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(post_raw_ptr),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_WN_POST)),
            stream,
            fast_live,
            m_live);
        cb_push_back(CB_WN_POST, 1);
        if constexpr (WN_RES_IS_L1 == 0) {
            cb_push_back(CB_WN_RES, 4);
        }
        cb_push_back(CB_WN_Y, 4);
        if constexpr (HAS_FFN_COMBINE) {
            cb_push_back(CB_WN_SHARED, 4);
        }

        // Prefetch 4 BF16 norm_w tiles (row 0 = 576 B each) overlapped with TRISC write+sum_sq.
        cb_reserve_back(CB_WN_W, 4);
        const uint32_t w_base = get_write_ptr(CB_WN_W);
        {
            const auto w_acc = TensorAccessor(wn_norm_w_args, wn_norm_w_addr, kBf16TileBytes);
            constexpr uint32_t W_ROW0_BYTES = 576U;
            for (uint32_t k = 0; k < 4U; ++k) {
                noc_async_read(w_acc.get_noc_addr(stream_tile0 + k), w_base + k * kBf16TileBytes, W_ROW0_BYTES);
            }
        }

        // Send 1 partial tile to stream reducer's CB_WN_RECV[chunk] + sem_wn_part.
        {
            uint32_t rx = 0;
            uint32_t ry = 0;
            unpack_xy(get_common_arg_val<uint32_t>(stream * 16U), rx, ry);
            cb_wait_front(CB_WN_PART, 1);
            noc_async_write(
                get_read_ptr(CB_WN_PART), get_noc_addr(rx, ry, wn_recv_base + chunk * kFp32TileBytes), xfer_bytes);
            noc_semaphore_inc(get_noc_addr(rx, ry, sem_wn_part_addr), 1);
            noc_async_writes_flushed();
            cb_pop_front(CB_WN_PART, 1);
        }

        // On stream reducer (chunk == 0), trigger TRISC reduce immediately as soon as 16 partials arrive,
        // overlapping TRISC reduce with norm_w barrier and optional DRAM residual_out writes.
        if (chunk == 0) {
            noc_semaphore_wait(sem_wn_part, 16);
            noc_semaphore_set(sem_wn_part, 0);
            cb_push_back(CB_WN_RECV, 16);
        }

        // Finish norm_w prefetch.
        noc_async_read_barrier();
        broadcast_norm_w_row0_bf16(w_base, fast_live, m_live);
        cb_push_back(CB_WN_W, 4);

        // Write residual_out to DRAM if not L1 zero-copy.
        if constexpr (WN_RES_OUT_IS_L1 == 0) {
            const auto res_out_acc = TensorAccessor(wn_res_out_args, wn_res_out_addr, kFp32TileBytes);
            cb_wait_front(CB_WN_RPRIME, 4);
            const uint32_t rp_base = get_read_ptr(CB_WN_RPRIME);
            for (uint32_t k = 0; k < 4U; ++k) {
                write_fp32_tile_or_live(
                    rp_base + k * kFp32TileBytes, res_out_acc.get_noc_addr(stream_tile0 + k), fast_live, live_bytes);
            }
            noc_async_writes_flushed();
        }

        // Stream reducer (chunk == 0): hardware multicast scale to 16 stream cores.
        if (chunk == 0) {
            cb_wait_front(CB_WN_S, 1);
            uint32_t sx0 = 0;
            uint32_t sy0 = 0;
            uint32_t sx1 = 0;
            uint32_t sy1 = 0;
            unpack_xy(get_common_arg_val<uint32_t>(86U + stream), sx0, sy0);
            unpack_xy(get_common_arg_val<uint32_t>(90U + stream), sx1, sy1);
            const uint64_t mc_scale = get_noc_multicast_addr(sx0, sy0, sx1, sy1, wn_scale_base);
            const uint64_t mc_sem = get_noc_multicast_addr(sx0, sy0, sx1, sy1, sem_wn_scale_addr);
            noc_async_write_multicast_loopback_src(get_read_ptr(CB_WN_S), mc_scale, xfer_bytes, 16, true);
            noc_semaphore_set_multicast_loopback_src(sem_one_addr, mc_sem, 16);
            noc_async_writes_flushed();
            cb_pop_front(CB_WN_S, 1);
        }

        // All 64 cores wait for scale, replicate col 0, push CB_WN_SCALE.
        noc_semaphore_wait(sem_wn_scale, 1);
        noc_semaphore_set(sem_wn_scale, 0);
        auto* sc_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wn_scale_base);
        replicate_col_to_tile(sc_ptr, sc_ptr, 0, fast_live, m_live);
        cb_push_back(CB_WN_SCALE, 1);

        // Wait for TRISC Write+Norm to finish writing CB_IN0 (xn_64c), then synchronize each 4-core group
        // with its GrDown worker (local_sub == 0).
        cb_wait_front(CB_IN0, 4);
        if (!is_down_worker) {
            uint32_t wx = 0;
            uint32_t wy = 0;
            unpack_xy(get_common_arg_val<uint32_t>(cid & ~3U), wx, wy);
            noc_semaphore_inc(get_noc_addr(wx, wy, sem_local_recv_addr), 1);
            noc_async_writes_flushed();
            cb_pop_front(CB_IN0, 4);
        } else {
            noc_semaphore_wait(sem_local_recv, 3);
            noc_semaphore_set(sem_local_recv, 0);
        }
    }

    // 3. GrDown Phase 1 (16 worker cores, local_sub == 0): gather 16 xn tiles in exact ascending order into
    // CB_DOWN_IN, then send DOWN_NT partials directly to the 9 global reducers (exact Direct16c reduction order).
    if (is_down_worker) {
        cb_reserve_back(CB_DOWN_IN, 16);
        const uint32_t din_base = get_write_ptr(CB_DOWN_IN);
        if constexpr (XN_MODE == 1) {
            for (uint32_t sub = 0; sub < 4U; ++sub) {
                uint32_t px = 0;
                uint32_t py = 0;
                unpack_xy(get_common_arg_val<uint32_t>((cid & ~3U) | sub), px, py);
                for (uint32_t k = 0; k < 4U; ++k) {
                    const uint64_t src_noc = get_noc_addr(px, py, xn_addr + k * kFp32TileBytes);
                    const uint32_t dst = din_base + (sub * 4U + k) * kFp32TileBytes;
                    read_fp32_tile_or_live(src_noc, dst, fast_live, live_bytes);
                }
            }
        } else {
            const auto xn_acc = TensorAccessor(xn_args, xn_addr, kFp32TileBytes);
            for (uint32_t k = 0; k < 16U; ++k) {
                read_fp32_tile_or_live(
                    xn_acc.get_noc_addr(local_id * 16U + k), din_base + k * kFp32TileBytes, fast_live, live_bytes);
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_DOWN_IN, 16);
        if constexpr (WRITE_MODE != 0) {
            cb_pop_front(CB_IN0, 4);
        }

        const uint32_t part_base = get_read_ptr(CB_DOWN_PART);
        const uint32_t slot_off = local_id * kFp32TileBytes;
        for (uint32_t n = 0; n < DOWN_NT; ++n) {
            uint32_t rx = 0;
            uint32_t ry = 0;
            unpack_xy(get_common_arg_val<uint32_t>(n * 4U + 1U), rx, ry);
            cb_wait_front(CB_DOWN_PART, n + 1U);
            write_fp32_tile_or_live(
                part_base + n * kFp32TileBytes, get_noc_addr(rx, ry, down_recv_base + slot_off), fast_live, live_bytes);
            noc_semaphore_inc(get_noc_addr(rx, ry, sem_down_recv_addr), 1);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_DOWN_PART, DOWN_NT);
    }

    // 5. Global reducers (local_sub == 1, local_id < DOWN_NT): wait 16 local sums -> TRISC reduce+act -> multicast act
    // or write post.
    if (is_global_reducer) {
        noc_semaphore_wait(sem_down_recv, 16);
        noc_semaphore_set(sem_down_recv, 0);
        cb_push_back(CB_DOWN_RECV, 16);

        cb_wait_front(CB_DOWN_OUT, 1);
        const uint32_t src = get_read_ptr(CB_DOWN_OUT);
        if (global_n < 8U) {
            uint32_t ax0 = 0;
            uint32_t ay0 = 0;
            uint32_t ax1 = 0;
            uint32_t ay1 = 0;
            unpack_xy(get_common_arg_val<uint32_t>(84U), ax0, ay0);
            unpack_xy(get_common_arg_val<uint32_t>(85U), ax1, ay1);
            const uint32_t dst_act = act_base + global_n * kFp32TileBytes;
            const uint32_t sem_act_n_addr = get_semaphore(SEM_ACT_BASE + global_n);
            if (fast_live) {
                noc_async_write_multicast_loopback_src(
                    src, get_noc_multicast_addr(ax0, ay0, ax1, ay1, dst_act), live_bytes, 64, true);
                noc_async_write_multicast_loopback_src(
                    src + kFp32FaceBytes,
                    get_noc_multicast_addr(ax0, ay0, ax1, ay1, dst_act + kFp32FaceBytes),
                    live_bytes,
                    64,
                    true);
            } else {
                noc_async_write_multicast_loopback_src(
                    src, get_noc_multicast_addr(ax0, ay0, ax1, ay1, dst_act), kFp32TileBytes, 64, true);
            }
            noc_semaphore_set_multicast_loopback_src(
                sem_one_addr, get_noc_multicast_addr(ax0, ay0, ax1, ay1, sem_act_n_addr), 64);
            noc_async_writes_flushed();
        } else if constexpr (EMIT_INJECT != 0) {
            if constexpr (POST_IS_L1_SHARDED != 0) {
                for (uint32_t p = 0; p < 4U; ++p) {
                    uint32_t px = 0;
                    uint32_t py = 0;
                    unpack_xy(get_common_arg_val<uint32_t>(80U + p), px, py);
                    write_fp32_tile_or_live(src, get_noc_addr(px, py, post_addr), fast_live, live_bytes);
                }
                noc_async_writes_flushed();
            } else {
                const auto post_acc = TensorAccessor(post_args, post_addr, kFp32TileBytes);
                noc_async_write_page(0, post_acc, src);
                noc_async_write_barrier();
            }
        }
        cb_pop_front(CB_DOWN_OUT, 1);
    }

    // 6. All 64 cores wait for all 8 multicast act tiles, then issue async reads for 4 CB_XN tiles (overlapped with Up
    // P1).
    for (uint32_t r = 0; r < 8U; ++r) {
        auto* sem_act_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ACT_BASE + r));
        noc_semaphore_wait(sem_act_r, 1);
        noc_semaphore_set(sem_act_r, 0);
    }
    cb_push_back(CB_ACT, 8);

    cb_reserve_back(CB_XN, 4);
    const uint32_t xn_dst_base = get_write_ptr(CB_XN);
    for (uint32_t s = 0; s < 4U; ++s) {
        const uint32_t dst = xn_dst_base + s * kFp32TileBytes;
        if constexpr (XN_MODE == 1) {
            uint32_t sx = 0;
            uint32_t sy = 0;
            unpack_xy(get_common_arg_val<uint32_t>(s * 16U + local_id), sx, sy);
            const uint64_t src_noc = get_noc_addr(sx, sy, xn_addr + local_sub * kFp32TileBytes);
            read_fp32_tile_or_live(src_noc, dst, fast_live, live_bytes);
        } else {
            const auto xn_acc = TensorAccessor(xn_args, xn_addr, kFp32TileBytes);
            read_fp32_tile_or_live(xn_acc.get_noc_addr(s * 64U + cid), dst, fast_live, live_bytes);
        }
    }

    // 7. GrUpMix Phase 1: scatter 4 g tiles to destination combiners (dst_cid = chunk*4 + k, slot = stream).
    {
        cb_wait_front(CB_UP_PART, 4);
        const uint32_t part_base = get_read_ptr(CB_UP_PART);
        const uint32_t dst_off = stream * kFp32TileBytes;
        for (uint32_t k = 0; k < 4U; ++k) {
            uint32_t dx = 0;
            uint32_t dy = 0;
            unpack_xy(get_common_arg_val<uint32_t>(chunk * 4U + k), dx, dy);
            write_fp32_tile_or_live(
                part_base + k * kFp32TileBytes, get_noc_addr(dx, dy, up_recv_base + dst_off), fast_live, live_bytes);
            noc_semaphore_inc(get_noc_addr(dx, dy, sem_up_recv_addr), 1);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_UP_PART, 4);
    }

    // 8. Complete CB_XN reads and wait for all 4 streams' g tiles.
    noc_async_read_barrier();
    cb_push_back(CB_XN, 4);
    noc_semaphore_wait(sem_up_recv, 4);
    noc_semaphore_set(sem_up_recv, 0);
    cb_push_back(CB_UP_RECV, 4);

    // 9. Write 1 output tile per core (Direct16c L1 or DRAM + optional DRAM mirror).
    uint32_t d16_x = 0;
    uint32_t d16_y = 0;
    unpack_xy(get_common_arg_val<uint32_t>(64U + local_id), d16_x, d16_y);

    if constexpr (OUT_FP32_MODE != 0 || MIRROR_FP32 != 0) {
        cb_wait_front(CB_OUT_FP32, 1);
        const uint32_t src = get_read_ptr(CB_OUT_FP32);
        if constexpr (OUT_FP32_MODE == 2) {
            const uint64_t dst_noc = get_noc_addr(d16_x, d16_y, out_fp32_addr + local_sub * kFp32TileBytes);
            write_fp32_tile_or_live(src, dst_noc, fast_live, live_bytes);
        } else if constexpr (OUT_FP32_MODE == 1) {
            const auto acc = TensorAccessor(out_fp32_args, out_fp32_addr, kFp32TileBytes);
            write_fp32_tile_or_live(src, acc.get_noc_addr(cid), fast_live, live_bytes);
        }
        if constexpr (MIRROR_FP32 != 0) {
            const auto macc = TensorAccessor(mirror_args, mirror_addr, kFp32TileBytes);
            write_fp32_tile_or_live(src, macc.get_noc_addr(cid), fast_live, live_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT_FP32, 1);
    }

    if constexpr (OUT_BF16_MODE != 0 || MIRROR_BF16 != 0) {
        const uint32_t bf16_live_bytes = m_live * kBf16RowBytes;
        cb_wait_front(CB_OUT_BF16, 1);
        const uint32_t src = get_read_ptr(CB_OUT_BF16);
        if constexpr (OUT_BF16_MODE == 2) {
            const uint64_t dst_noc = get_noc_addr(d16_x, d16_y, out_bf16_addr + local_sub * kBf16TileBytes);
            write_bf16_tile_or_live(src, dst_noc, fast_live, bf16_live_bytes);
        } else if constexpr (OUT_BF16_MODE == 1) {
            const auto acc = TensorAccessor(out_bf16_args, out_bf16_addr, kBf16TileBytes);
            write_bf16_tile_or_live(src, acc.get_noc_addr(cid), fast_live, bf16_live_bytes);
        }
        if constexpr (MIRROR_BF16 != 0) {
            const auto macc = TensorAccessor(mirror_args, mirror_addr, kBf16TileBytes);
            write_bf16_tile_or_live(src, macc.get_noc_addr(cid), fast_live, bf16_live_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_OUT_BF16, 1);
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
