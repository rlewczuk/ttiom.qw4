// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1): activation fanout / L1 read, Phase 1 g scatter to Direct16c combiners,
// overlapped combiner xn streaming, Phase 2 receive barrier, and optional DRAM output / mirror writes.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

namespace {

constexpr uint32_t kFp32TileBytes = 4096;
constexpr uint32_t kBf16TileBytes = 2048;
constexpr uint32_t kFp32FaceBytes = 1024;
constexpr uint32_t kFp32RowBytes = 64;  // 16 elements * 4 bytes (already 64B-aligned)
constexpr uint32_t kBf16FaceBytes = 512;
constexpr uint32_t kBf16RowBytes = 32;  // 16 elements * 2 bytes

inline void unpack_xy(uint32_t packed, uint32_t& x, uint32_t& y) {
    x = packed >> 16;
    y = packed & 0xFFFFU;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_ACT = get_compile_time_arg_val(0);
    constexpr uint32_t CB_XN = get_compile_time_arg_val(1);
    constexpr uint32_t CB_PART = get_compile_time_arg_val(2);
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(3);
    constexpr uint32_t CB_LIVE = get_compile_time_arg_val(4);
    constexpr uint32_t CB_OUT_BF16 = get_compile_time_arg_val(5);
    constexpr uint32_t CB_OUT_FP32 = get_compile_time_arg_val(6);
    constexpr uint32_t KT = get_compile_time_arg_val(7);
    constexpr uint32_t ACT_MODE =
        get_compile_time_arg_val(8);                           // 0=interleaved, 1=L1 HEIGHT_SHARDED, 2=L1 WIDTH_SHARDED
    constexpr uint32_t XN_MODE = get_compile_time_arg_val(9);  // 0=interleaved, 1=L1 per-tile, 2=L1 4-tile-group
    constexpr uint32_t OUT_BF16_DRAM = get_compile_time_arg_val(10);
    constexpr uint32_t OUT_FP32_DRAM = get_compile_time_arg_val(11);
    constexpr uint32_t MIRROR_BF16 = get_compile_time_arg_val(12);
    constexpr uint32_t MIRROR_FP32 = get_compile_time_arg_val(13);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(14);
    constexpr uint32_t SEM_ACT = get_compile_time_arg_val(15);
    constexpr uint32_t SEM_RECV = get_compile_time_arg_val(16);
    constexpr uint32_t LIVE_PAGE_BYTES = get_compile_time_arg_val(17);

    constexpr auto act_args = TensorAccessorArgs<18>();
    constexpr auto xn_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto out_bf16_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();
    constexpr auto out_fp32_args = TensorAccessorArgs<out_bf16_args.next_compile_time_args_offset()>();
    constexpr auto mirror_args = TensorAccessorArgs<out_fp32_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<mirror_args.next_compile_time_args_offset()>();

    uint32_t arg_idx = 0;
    const uint32_t act_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t xn_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t out_bf16_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t out_fp32_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t mirror_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t live_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t cid = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t stream_id = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t out_u_start = get_arg_val<uint32_t>(arg_idx++);

    // 4 destination combiner physical (x, y) coords for this worker's 4 groups of 4 tiles.
    uint32_t dst_x[4];
    uint32_t dst_y[4];
    for (uint32_t g = 0; g < 4; ++g) {
        unpack_xy(get_arg_val<uint32_t>(arg_idx++), dst_x[g], dst_y[g]);
    }

    // Reserve CB_RECV up front so recv_base is stable before any peer writes into it.
    cb_reserve_back(CB_RECV, 16);
    const uint32_t recv_base = get_write_ptr(CB_RECV);
    const uint32_t sem_recv_addr = get_semaphore(SEM_RECV);
    volatile tt_l1_ptr uint32_t* sem_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_recv_addr);

    // 1. Read dynamic M_live from live_rows_table (default 32 when omitted).
    uint32_t m_live = 32;
    if constexpr (HAS_LIVE_ROWS != 0) {
        cb_reserve_back(CB_LIVE, 1);
        const uint32_t live_l1 = get_write_ptr(CB_LIVE);
        const auto live_acc = TensorAccessor(live_args, live_addr, LIVE_PAGE_BYTES);
        noc_async_read(live_acc.get_noc_addr(0), live_l1, 4);
        noc_async_read_barrier();
        m_live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(live_l1);
        cb_push_back(CB_LIVE, 1);
    }
    const bool fast_live = (m_live >= 1 && m_live <= 4);
    const uint32_t live_bytes = fast_live ? (m_live * kFp32RowBytes) : kFp32FaceBytes;

    // 2. Load act (8 FP32 tiles) into CB_ACT.
    {
        DeviceZoneScopedN("gr_up_mix_act");
        cb_reserve_back(CB_ACT, KT);
        const uint32_t cb_act_base = get_write_ptr(CB_ACT);

        if constexpr (ACT_MODE == 0) {
            const uint32_t n_dsts = get_arg_val<uint32_t>(arg_idx++);
            const uint32_t fanout_arg_base = arg_idx;
            arg_idx += n_dsts;

            const uint32_t sem_act_addr = get_semaphore(SEM_ACT);
            volatile tt_l1_ptr uint32_t* sem_act = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_act_addr);
            const uint32_t compact_tile_bytes = 2 * live_bytes;
            const uint32_t xfer_bytes = fast_live ? (KT * compact_tile_bytes) : (KT * kFp32TileBytes);

            if (cid == 0) {
                const auto act_acc = TensorAccessor(act_args, act_addr, kFp32TileBytes);
                if (fast_live) {
                    for (uint32_t k = 0; k < KT; ++k) {
                        const uint64_t tile_noc = act_acc.get_noc_addr(k);
                        const uint32_t dst = cb_act_base + k * compact_tile_bytes;
                        noc_async_read(tile_noc, dst, live_bytes);
                        noc_async_read(tile_noc + kFp32FaceBytes, dst + live_bytes, live_bytes);
                    }
                } else {
                    for (uint32_t k = 0; k < KT; ++k) {
                        noc_async_read_page(k, act_acc, cb_act_base + k * kFp32TileBytes);
                    }
                }
                noc_async_read_barrier();

                for (uint32_t i = 0; i < n_dsts; ++i) {
                    uint32_t dx = 0;
                    uint32_t dy = 0;
                    unpack_xy(get_arg_val<uint32_t>(fanout_arg_base + i), dx, dy);
                    noc_async_write(cb_act_base, get_noc_addr(dx, dy, cb_act_base), xfer_bytes);
                    noc_semaphore_inc(get_noc_addr(dx, dy, sem_act_addr), 1);
                }
                if (n_dsts > 0) {
                    noc_async_write_barrier();
                }
            } else {
                noc_semaphore_wait_min(sem_act, 1);
                noc_semaphore_set(sem_act, 0);
                if (n_dsts > 0) {
                    for (uint32_t i = 0; i < n_dsts; ++i) {
                        uint32_t dx = 0;
                        uint32_t dy = 0;
                        unpack_xy(get_arg_val<uint32_t>(fanout_arg_base + i), dx, dy);
                        noc_async_write(cb_act_base, get_noc_addr(dx, dy, cb_act_base), xfer_bytes);
                        noc_semaphore_inc(get_noc_addr(dx, dy, sem_act_addr), 1);
                    }
                    noc_async_write_barrier();
                }
            }

            if (fast_live) {
                const uint32_t live_words = live_bytes / 4;
                const uint32_t compact_words = compact_tile_bytes / 4;
                uint32_t* base = reinterpret_cast<uint32_t*>(cb_act_base);
                for (int32_t k = static_cast<int32_t>(KT) - 1; k >= 1; --k) {
                    const uint32_t uk = static_cast<uint32_t>(k);
                    const uint32_t src_w = uk * compact_words;
                    const uint32_t dst_f0 = uk * (kFp32TileBytes / 4);
                    const uint32_t dst_f1 = dst_f0 + (kFp32FaceBytes / 4);
                    for (uint32_t w = 0; w < live_words; ++w) {
                        base[dst_f0 + w] = base[src_w + w];
                        base[dst_f1 + w] = base[src_w + live_words + w];
                    }
                }
                constexpr uint32_t kF1Words = kFp32FaceBytes / 4;
                for (uint32_t w = 0; w < live_words; ++w) {
                    base[kF1Words + w] = base[live_words + w];
                }
            }
        } else if constexpr (ACT_MODE == 2) {
            for (uint32_t k = 0; k < KT; ++k) {
                uint32_t sx = 0;
                uint32_t sy = 0;
                unpack_xy(get_common_arg_val<uint32_t>(k * 2), sx, sy);
                const uint32_t soff = get_common_arg_val<uint32_t>(k * 2 + 1);
                const uint64_t src_noc = get_noc_addr(sx, sy, act_addr + soff);
                const uint32_t dst = cb_act_base + k * kFp32TileBytes;
                if (fast_live) {
                    noc_async_read(src_noc, dst, live_bytes);
                    noc_async_read(src_noc + kFp32FaceBytes, dst + kFp32FaceBytes, live_bytes);
                } else {
                    noc_async_read(src_noc, dst, kFp32TileBytes);
                }
            }
            noc_async_read_barrier();
        }
        cb_push_back(CB_ACT, KT);
    }

    // 3. Issue async reads for this combiner's 16 xn tiles (4 streams x 4 local output tiles)
    //    into CB_XN so they completely overlap with Phase 1 matmul + sigmoid!
    const uint32_t xn_arg_base = arg_idx;
    const auto xn_acc = TensorAccessor(xn_args, xn_addr, kFp32TileBytes);
    cb_reserve_back(CB_XN, 16);
    const uint32_t xn_dst_base = get_write_ptr(CB_XN);
    for (uint32_t s = 0; s < 4; ++s) {
        for (uint32_t lu = 0; lu < 4; ++lu) {
            const uint32_t slot = s * 4 + lu;
            const uint32_t dst = xn_dst_base + slot * kFp32TileBytes;
            uint64_t src_noc = 0;
            if constexpr (XN_MODE == 0) {
                src_noc = xn_acc.get_noc_addr(s * 64 + out_u_start + lu);
            } else if constexpr (XN_MODE == 2) {
                uint32_t sx = 0;
                uint32_t sy = 0;
                unpack_xy(get_arg_val<uint32_t>(xn_arg_base + s * 2), sx, sy);
                const uint32_t soff = get_arg_val<uint32_t>(xn_arg_base + s * 2 + 1) + lu * kFp32TileBytes;
                src_noc = get_noc_addr(sx, sy, xn_addr + soff);
            } else {
                uint32_t sx = 0;
                uint32_t sy = 0;
                unpack_xy(get_arg_val<uint32_t>(xn_arg_base + slot * 2), sx, sy);
                const uint32_t soff = get_arg_val<uint32_t>(xn_arg_base + slot * 2 + 1);
                src_noc = get_noc_addr(sx, sy, xn_addr + soff);
            }
            if (fast_live) {
                noc_async_read(src_noc, dst, live_bytes);
                noc_async_read(src_noc + kFp32FaceBytes, dst + kFp32FaceBytes, live_bytes);
            } else {
                noc_async_read(src_noc, dst, kFp32TileBytes);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_XN, 16);

    // 4. Phase 1: scatter completed 4-tile g groups from CB_PART to destination combiners' CB_RECV.
    {
        DeviceZoneScopedN("gr_up_mix_p1");
        const uint32_t dst_slot_base = recv_base + stream_id * 4 * kFp32TileBytes;
        for (uint32_t grp = 0; grp < 4; ++grp) {
            const uint32_t dx = dst_x[grp];
            const uint32_t dy = dst_y[grp];
            cb_wait_front(CB_PART, 4);
            const uint32_t src_base = get_read_ptr(CB_PART);
            for (uint32_t t = 0; t < 4; ++t) {
                const uint32_t src = src_base + t * kFp32TileBytes;
                const uint32_t dst = dst_slot_base + t * kFp32TileBytes;
                if (fast_live) {
                    noc_async_write(src, get_noc_addr(dx, dy, dst), live_bytes);
                    noc_async_write(src + kFp32FaceBytes, get_noc_addr(dx, dy, dst + kFp32FaceBytes), live_bytes);
                } else {
                    noc_async_write(src, get_noc_addr(dx, dy, dst), kFp32TileBytes);
                }
            }
            noc_semaphore_inc(get_noc_addr(dx, dy, sem_recv_addr), 1);
            noc_async_writes_flushed();
            cb_pop_front(CB_PART, 4);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }

    // 5. Phase 2: wait for all 4 streams' 4 g tiles to arrive, then signal TRISC.
    {
        DeviceZoneScopedN("gr_up_mix_recv");
        noc_semaphore_wait(sem_recv, 4);
        noc_semaphore_set(sem_recv, 0);
        cb_push_back(CB_RECV, 16);
    }

    // 6. Phase 2 DRAM output / mirror writes (L1-sharded outputs are written zero-copy by TRISC).
    if constexpr (OUT_BF16_DRAM != 0 || MIRROR_BF16 != 0 || OUT_FP32_DRAM != 0 || MIRROR_FP32 != 0) {
        DeviceZoneScopedN("gr_up_mix_out");
        const auto out_bf16_acc = TensorAccessor(out_bf16_args, out_bf16_addr, kBf16TileBytes);
        const auto out_fp32_acc = TensorAccessor(out_fp32_args, out_fp32_addr, kFp32TileBytes);
        const auto mirror_acc =
            TensorAccessor(mirror_args, mirror_addr, (MIRROR_BF16 != 0) ? kBf16TileBytes : kFp32TileBytes);

        if constexpr (OUT_FP32_DRAM != 0 || MIRROR_FP32 != 0) {
            cb_wait_front(CB_OUT_FP32, 4);
            const uint32_t rd_base = get_read_ptr(CB_OUT_FP32);
            for (uint32_t lu = 0; lu < 4; ++lu) {
                const uint32_t rd = rd_base + lu * kFp32TileBytes;
                if constexpr (OUT_FP32_DRAM != 0) {
                    if (fast_live) {
                        const uint64_t tile_noc = out_fp32_acc.get_noc_addr(out_u_start + lu);
                        noc_async_write(rd, tile_noc, live_bytes);
                        noc_async_write(rd + kFp32FaceBytes, tile_noc + kFp32FaceBytes, live_bytes);
                    } else {
                        noc_async_write_page(out_u_start + lu, out_fp32_acc, rd);
                    }
                }
                if constexpr (MIRROR_FP32 != 0) {
                    if (fast_live) {
                        const uint64_t tile_noc = mirror_acc.get_noc_addr(out_u_start + lu);
                        noc_async_write(rd, tile_noc, live_bytes);
                        noc_async_write(rd + kFp32FaceBytes, tile_noc + kFp32FaceBytes, live_bytes);
                    } else {
                        noc_async_write_page(out_u_start + lu, mirror_acc, rd);
                    }
                }
            }
            noc_async_write_barrier();
            cb_pop_front(CB_OUT_FP32, 4);
        }
        if constexpr (OUT_BF16_DRAM != 0 || MIRROR_BF16 != 0) {
            const uint32_t bf16_live_bytes = m_live * kBf16RowBytes;
            cb_wait_front(CB_OUT_BF16, 4);
            const uint32_t rd_base = get_read_ptr(CB_OUT_BF16);
            for (uint32_t lu = 0; lu < 4; ++lu) {
                const uint32_t rd = rd_base + lu * kBf16TileBytes;
                if constexpr (OUT_BF16_DRAM != 0) {
                    if (fast_live) {
                        const uint64_t tile_noc = out_bf16_acc.get_noc_addr(out_u_start + lu);
                        noc_async_write(rd, tile_noc, bf16_live_bytes);
                        noc_async_write(rd + kBf16FaceBytes, tile_noc + kBf16FaceBytes, bf16_live_bytes);
                    } else {
                        noc_async_write_page(out_u_start + lu, out_bf16_acc, rd);
                    }
                }
                if constexpr (MIRROR_BF16 != 0) {
                    if (fast_live) {
                        const uint64_t tile_noc = mirror_acc.get_noc_addr(out_u_start + lu);
                        noc_async_write(rd, tile_noc, bf16_live_bytes);
                        noc_async_write(rd + kBf16FaceBytes, tile_noc + kBf16FaceBytes, bf16_live_bytes);
                    } else {
                        noc_async_write_page(out_u_start + lu, mirror_acc, rd);
                    }
                }
            }
            noc_async_write_barrier();
            cb_pop_front(CB_OUT_BF16, 4);
        }
    }
}
