// SPDX-License-Identifier: Apache-2.0
// BRISC (NOC_1) dataflow kernel for fused gr_read (GrDown + GrUpMix on Direct16c, R == 32):
//   1. Reads live_rows_table once (if present) into CB_LIVE.
//   2. Loads GrDown xn tiles into CB_IN0 (zero-copy when Direct16c L1).
//   3. Issues async reads for GrUpMix CB_XN (overlapped with GrDown Phase 1).
//   4. Sends GrDown partials -> reducers 0..DOWN_NT-1; reducers 0..7 push act[r] directly into
//      CB_ACT[r] on all 16 cores (+ sem_act); reducer 8 writes post_out (4-core L1 or DRAM).
//   5. All 16 cores wait sem_act == 8 -> push CB_ACT, finish CB_XN barrier -> push CB_XN.
//   6. GrUpMix Phase 1 g scatter -> CB_UP_RECV, Phase 2 recv barrier, and optional DRAM output/mirror writes.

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

}  // namespace

void kernel_main() {
    constexpr uint32_t CB_IN0 = get_compile_time_arg_val(0);
    constexpr uint32_t CB_DOWN_PART = get_compile_time_arg_val(1);
    constexpr uint32_t CB_DOWN_RECV = get_compile_time_arg_val(2);
    constexpr uint32_t CB_DOWN_OUT = get_compile_time_arg_val(3);
    constexpr uint32_t CB_ACT = get_compile_time_arg_val(4);
    constexpr uint32_t CB_XN = get_compile_time_arg_val(5);
    constexpr uint32_t CB_UP_PART = get_compile_time_arg_val(6);
    constexpr uint32_t CB_UP_RECV = get_compile_time_arg_val(7);
    constexpr uint32_t CB_LIVE = get_compile_time_arg_val(8);
    constexpr uint32_t CB_OUT_BF16 = get_compile_time_arg_val(9);
    constexpr uint32_t CB_OUT_FP32 = get_compile_time_arg_val(10);
    constexpr uint32_t DOWN_NT = get_compile_time_arg_val(11);
    constexpr uint32_t DOWN_KT_PER_WORKER = get_compile_time_arg_val(12);
    constexpr uint32_t TOTAL_CORES = get_compile_time_arg_val(13);
    constexpr uint32_t UP_KT = get_compile_time_arg_val(14);
    constexpr uint32_t XN_DOWN_MODE = get_compile_time_arg_val(15);  // 0=DRAM, 1=L1 zero-copy, 2=L1 remote
    constexpr uint32_t XN_TILES_PER_SHARD = get_compile_time_arg_val(16);
    constexpr uint32_t XN_UP_MODE = get_compile_time_arg_val(17);  // 0=DRAM, 1=L1 per-tile, 2=L1 4-tile-group
    constexpr uint32_t EMIT_INJECT = get_compile_time_arg_val(18);
    constexpr uint32_t POST_IS_L1_SHARDED = get_compile_time_arg_val(19);
    constexpr uint32_t OUT_BF16_DRAM = get_compile_time_arg_val(20);
    constexpr uint32_t OUT_FP32_DRAM = get_compile_time_arg_val(21);
    constexpr uint32_t MIRROR_BF16 = get_compile_time_arg_val(22);
    constexpr uint32_t MIRROR_FP32 = get_compile_time_arg_val(23);
    constexpr uint32_t HAS_LIVE_ROWS = get_compile_time_arg_val(24);
    constexpr uint32_t LIVE_ROWS_IS_DRAM = get_compile_time_arg_val(25);
    constexpr uint32_t LIVE_PAGE_BYTES = get_compile_time_arg_val(26);
    constexpr uint32_t SEM_DOWN_RECV = get_compile_time_arg_val(27);
    constexpr uint32_t SEM_ACT = get_compile_time_arg_val(28);
    constexpr uint32_t SEM_UP_RECV = get_compile_time_arg_val(29);
    constexpr uint32_t CB_UP_PART_TILES = get_compile_time_arg_val(30);

    constexpr auto xn_args = TensorAccessorArgs<31>();
    constexpr auto post_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();
    constexpr auto out_bf16_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    constexpr auto out_fp32_args = TensorAccessorArgs<out_bf16_args.next_compile_time_args_offset()>();
    constexpr auto mirror_args = TensorAccessorArgs<out_fp32_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<mirror_args.next_compile_time_args_offset()>();

    uint32_t arg_idx = 0;
    const uint32_t xn_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t post_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t out_bf16_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t out_fp32_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t mirror_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t live_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t cid = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t down_k_start = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t reduce_n = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t up_stream_id = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t up_out_u_start = get_arg_val<uint32_t>(arg_idx++);

    uint32_t dst_x[4];
    uint32_t dst_y[4];
    for (uint32_t g = 0; g < 4; ++g) {
        unpack_xy(get_arg_val<uint32_t>(arg_idx++), dst_x[g], dst_y[g]);
    }

    const uint32_t sem_down_recv_addr = get_semaphore(SEM_DOWN_RECV);
    volatile tt_l1_ptr uint32_t* sem_down_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_down_recv_addr);
    const uint32_t sem_act_addr = get_semaphore(SEM_ACT);
    volatile tt_l1_ptr uint32_t* sem_act = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_act_addr);
    const uint32_t sem_up_recv_addr = get_semaphore(SEM_UP_RECV);
    volatile tt_l1_ptr uint32_t* sem_up_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_up_recv_addr);

    // Reserve all peer-targeted CBs up front so their L1 base addresses are identical across all 16 cores.
    if (reduce_n < DOWN_NT) {
        cb_reserve_back(CB_DOWN_RECV, TOTAL_CORES);
    }
    const uint32_t down_recv_base = get_write_ptr(CB_DOWN_RECV);
    cb_reserve_back(CB_ACT, UP_KT);
    const uint32_t act_base = get_write_ptr(CB_ACT);
    cb_reserve_back(CB_UP_RECV, 16);
    const uint32_t up_recv_base = get_write_ptr(CB_UP_RECV);

    // 1. When XN_DOWN_MODE == 1 (Direct16c L1 zero-copy), publish CB_IN0 immediately so TRISC starts
    //    GrDown Phase 1 without waiting for the live_rows_table read.
    if constexpr (XN_DOWN_MODE == 1) {
        cb_reserve_back(CB_IN0, DOWN_KT_PER_WORKER);
        cb_push_back(CB_IN0, DOWN_KT_PER_WORKER);
    }

    // 2. Read dynamic M_live once into CB_LIVE and publish to TRISC.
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
    const bool fast_live = (m_live >= 1 && m_live <= 16);
    const uint32_t live_bytes = fast_live ? (m_live * kFp32RowBytes) : kFp32FaceBytes;

    // 3. Load GrDown xn tiles into CB_IN0 when not zero-copy.
    if constexpr (XN_DOWN_MODE != 1) {
        cb_reserve_back(CB_IN0, DOWN_KT_PER_WORKER);
        if constexpr (XN_DOWN_MODE == 0) {
            const auto xn_acc = TensorAccessor(xn_args, xn_addr, kFp32TileBytes);
            const uint32_t cb0_base = get_write_ptr(CB_IN0);
            if (fast_live) {
                for (uint32_t j = 0; j < DOWN_KT_PER_WORKER; ++j) {
                    const uint64_t tile_noc = xn_acc.get_noc_addr(down_k_start + j);
                    const uint32_t dst = cb0_base + j * kFp32TileBytes;
                    noc_async_read(tile_noc, dst, live_bytes);
                    noc_async_read(tile_noc + kFp32FaceBytes, dst + kFp32FaceBytes, live_bytes);
                }
            } else {
                for (uint32_t j = 0; j < DOWN_KT_PER_WORKER; ++j) {
                    noc_async_read_page(down_k_start + j, xn_acc, cb0_base + j * kFp32TileBytes);
                }
            }
            noc_async_read_barrier();
        } else if constexpr (XN_DOWN_MODE == 2) {
            const uint32_t cb0_base = get_write_ptr(CB_IN0);
            const uint32_t num_shards = get_arg_val<uint32_t>(arg_idx++);
            const uint32_t first_tile_in_shard = get_arg_val<uint32_t>(arg_idx++);
            const uint32_t tiles_per_read =
                (XN_TILES_PER_SHARD < DOWN_KT_PER_WORKER) ? XN_TILES_PER_SHARD : DOWN_KT_PER_WORKER;
            if (fast_live) {
                uint32_t dst_tile = 0;
                for (uint32_t s = 0; s < num_shards; ++s) {
                    uint32_t sx = 0;
                    uint32_t sy = 0;
                    unpack_xy(get_arg_val<uint32_t>(arg_idx++), sx, sy);
                    const uint32_t base_off = (s == 0 ? first_tile_in_shard : 0U) * kFp32TileBytes;
                    for (uint32_t t = 0; t < tiles_per_read; ++t) {
                        const uint32_t src_addr = xn_addr + base_off + t * kFp32TileBytes;
                        const uint32_t dst_addr = cb0_base + dst_tile * kFp32TileBytes;
                        noc_async_read(get_noc_addr(sx, sy, src_addr), dst_addr, live_bytes);
                        noc_async_read(
                            get_noc_addr(sx, sy, src_addr + kFp32FaceBytes), dst_addr + kFp32FaceBytes, live_bytes);
                        ++dst_tile;
                    }
                }
            } else {
                const uint32_t chunk_bytes = tiles_per_read * kFp32TileBytes;
                for (uint32_t s = 0; s < num_shards; ++s) {
                    uint32_t sx = 0;
                    uint32_t sy = 0;
                    unpack_xy(get_arg_val<uint32_t>(arg_idx++), sx, sy);
                    const uint32_t src_addr = xn_addr + (s == 0 ? first_tile_in_shard : 0U) * kFp32TileBytes;
                    const uint32_t dst_addr = cb0_base + s * chunk_bytes;
                    noc_async_read(get_noc_addr(sx, sy, src_addr), dst_addr, chunk_bytes);
                }
            }
            noc_async_read_barrier();
        }
        cb_push_back(CB_IN0, DOWN_KT_PER_WORKER);
    }

    // 3. Issue async reads for GrUpMix CB_XN (16 tiles: 4 streams x 4 local output tiles), overlapped with GrDown P1.
    const uint32_t xn_up_arg_base = arg_idx;
    {
        cb_reserve_back(CB_XN, 16);
        const uint32_t xn_dst_base = get_write_ptr(CB_XN);
        for (uint32_t s = 0; s < 4; ++s) {
            for (uint32_t lu = 0; lu < 4; ++lu) {
                const uint32_t slot = s * 4 + lu;
                const uint32_t dst = xn_dst_base + slot * kFp32TileBytes;
                uint64_t src_noc = 0;
                if constexpr (XN_UP_MODE == 0) {
                    const auto xn_acc = TensorAccessor(xn_args, xn_addr, kFp32TileBytes);
                    src_noc = xn_acc.get_noc_addr(s * 64 + up_out_u_start + lu);
                } else if constexpr (XN_UP_MODE == 2) {
                    uint32_t sx = 0;
                    uint32_t sy = 0;
                    unpack_xy(get_arg_val<uint32_t>(xn_up_arg_base + s * 2), sx, sy);
                    const uint32_t soff = get_arg_val<uint32_t>(xn_up_arg_base + s * 2 + 1) + lu * kFp32TileBytes;
                    src_noc = get_noc_addr(sx, sy, xn_addr + soff);
                } else {
                    uint32_t sx = 0;
                    uint32_t sy = 0;
                    unpack_xy(get_arg_val<uint32_t>(xn_up_arg_base + slot * 2), sx, sy);
                    const uint32_t soff = get_arg_val<uint32_t>(xn_up_arg_base + slot * 2 + 1);
                    src_noc = get_noc_addr(sx, sy, xn_addr + soff);
                }
                read_fp32_tile_or_live(src_noc, dst, fast_live, live_bytes);
            }
        }
    }

    // 4. Send each GrDown FP32 partial tile n in [0, DOWN_NT) to reducer n slot cid.
    //    CB_DOWN_PART holds all DOWN_NT tiles so sends pipeline without per-tile flush stalls.
    {
        const uint32_t slot_off = cid * kFp32TileBytes;
        const uint32_t part_base = get_read_ptr(CB_DOWN_PART);
        for (uint32_t n = 0; n < DOWN_NT; ++n) {
            uint32_t rx = 0;
            uint32_t ry = 0;
            unpack_xy(get_common_arg_val<uint32_t>(TOTAL_CORES + n), rx, ry);
            cb_wait_front(CB_DOWN_PART, n + 1);
            const uint32_t src = part_base + n * kFp32TileBytes;
            const uint32_t dst = down_recv_base + slot_off;
            write_fp32_tile_or_live(src, get_noc_addr(rx, ry, dst), fast_live, live_bytes);
            noc_semaphore_inc(get_noc_addr(rx, ry, sem_down_recv_addr), 1);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_DOWN_PART, DOWN_NT);
    }

    // 5. On reducer cores, wait for all TOTAL_CORES partials, trigger TRISC reduction, and push act[r] or post_out.
    if (reduce_n < DOWN_NT) {
        {
            noc_semaphore_wait(sem_down_recv, TOTAL_CORES);
            noc_semaphore_set(sem_down_recv, 0);
            cb_push_back(CB_DOWN_RECV, TOTAL_CORES);
        }

        if (reduce_n < 8) {
            cb_wait_front(CB_DOWN_OUT, 1);
            const uint32_t src = get_read_ptr(CB_DOWN_OUT);
            const uint32_t dst = act_base + reduce_n * kFp32TileBytes;
            for (uint32_t i = 0; i < TOTAL_CORES; ++i) {
                const uint32_t p = (cid + i) & (TOTAL_CORES - 1U);
                uint32_t px = 0;
                uint32_t py = 0;
                unpack_xy(get_common_arg_val<uint32_t>(p), px, py);
                write_fp32_tile_or_live(src, get_noc_addr(px, py, dst), fast_live, live_bytes);
                noc_semaphore_inc(get_noc_addr(px, py, sem_act_addr), 1);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_DOWN_OUT, 1);
        } else if constexpr (EMIT_INJECT == 1) {
            cb_wait_front(CB_DOWN_OUT, 1);
            const uint32_t src = get_read_ptr(CB_DOWN_OUT);
            if constexpr (POST_IS_L1_SHARDED == 1) {
                for (uint32_t p = 0; p < 4; ++p) {
                    uint32_t px = 0;
                    uint32_t py = 0;
                    unpack_xy(get_common_arg_val<uint32_t>(TOTAL_CORES + DOWN_NT + p), px, py);
                    write_fp32_tile_or_live(src, get_noc_addr(px, py, post_addr), fast_live, live_bytes);
                }
                noc_async_writes_flushed();
            } else {
                const auto post_acc = TensorAccessor(post_args, post_addr, kFp32TileBytes);
                noc_async_write_page(0, post_acc, src);
                noc_async_write_barrier();
            }
            cb_pop_front(CB_DOWN_OUT, 1);
        }
    }

    // 6. All 16 cores wait for all 8 act tiles to arrive in CB_ACT, and finish CB_XN reads.
    {
        noc_semaphore_wait(sem_act, UP_KT);
        noc_semaphore_set(sem_act, 0);
        cb_push_back(CB_ACT, UP_KT);
    }
    noc_async_read_barrier();
    cb_push_back(CB_XN, 16);

    // 7. GrUpMix Phase 1: scatter completed 4-tile g groups from CB_UP_PART to destination combiners' CB_UP_RECV.
    {
        DeviceZoneScopedN("grr_w_up_scatter");
        const uint32_t dst_slot_base = up_recv_base + up_stream_id * 4 * kFp32TileBytes;
        if constexpr (CB_UP_PART_TILES >= 16U) {
            const uint32_t part_base = get_read_ptr(CB_UP_PART);
            for (uint32_t grp = 0; grp < 4; ++grp) {
                const uint32_t dx = dst_x[grp];
                const uint32_t dy = dst_y[grp];
                cb_wait_front(CB_UP_PART, (grp + 1U) * 4U);
                const uint32_t src_base = part_base + grp * 4U * kFp32TileBytes;
                for (uint32_t t = 0; t < 4; ++t) {
                    const uint32_t src = src_base + t * kFp32TileBytes;
                    const uint32_t dst = dst_slot_base + t * kFp32TileBytes;
                    write_fp32_tile_or_live(src, get_noc_addr(dx, dy, dst), fast_live, live_bytes);
                }
                noc_semaphore_inc(get_noc_addr(dx, dy, sem_up_recv_addr), 1);
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_UP_PART, 16);
        } else {
            for (uint32_t grp = 0; grp < 4; ++grp) {
                const uint32_t dx = dst_x[grp];
                const uint32_t dy = dst_y[grp];
                cb_wait_front(CB_UP_PART, 4);
                const uint32_t src_base = get_read_ptr(CB_UP_PART);
                for (uint32_t t = 0; t < 4; ++t) {
                    const uint32_t src = src_base + t * kFp32TileBytes;
                    const uint32_t dst = dst_slot_base + t * kFp32TileBytes;
                    write_fp32_tile_or_live(src, get_noc_addr(dx, dy, dst), fast_live, live_bytes);
                }
                noc_semaphore_inc(get_noc_addr(dx, dy, sem_up_recv_addr), 1);
                noc_async_writes_flushed();
                cb_pop_front(CB_UP_PART, 4);
            }
        }
    }

    // 8. GrUpMix Phase 2: wait for all 4 streams' 4 g tiles to arrive, then signal TRISC.
    {
        noc_semaphore_wait(sem_up_recv, 4);
        noc_semaphore_set(sem_up_recv, 0);
        cb_push_back(CB_UP_RECV, 16);
    }

    // 9. GrUpMix Phase 2 DRAM output / mirror writes (L1-sharded outputs are written zero-copy by TRISC).
    if constexpr (OUT_BF16_DRAM != 0 || MIRROR_BF16 != 0 || OUT_FP32_DRAM != 0 || MIRROR_FP32 != 0) {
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
                        const uint64_t tile_noc = out_fp32_acc.get_noc_addr(up_out_u_start + lu);
                        noc_async_write(rd, tile_noc, live_bytes);
                        noc_async_write(rd + kFp32FaceBytes, tile_noc + kFp32FaceBytes, live_bytes);
                    } else {
                        noc_async_write_page(up_out_u_start + lu, out_fp32_acc, rd);
                    }
                }
                if constexpr (MIRROR_FP32 != 0) {
                    if (fast_live) {
                        const uint64_t tile_noc = mirror_acc.get_noc_addr(up_out_u_start + lu);
                        noc_async_write(rd, tile_noc, live_bytes);
                        noc_async_write(rd + kFp32FaceBytes, tile_noc + kFp32FaceBytes, live_bytes);
                    } else {
                        noc_async_write_page(up_out_u_start + lu, mirror_acc, rd);
                    }
                }
            }
            noc_async_write_barrier();
            cb_pop_front(CB_OUT_FP32, 4);
        }
        if constexpr (OUT_BF16_DRAM != 0 || MIRROR_BF16 != 0) {
            const uint32_t bf16_live_bytes = ((m_live * kBf16RowBytes) + 63U) & ~63U;
            cb_wait_front(CB_OUT_BF16, 4);
            const uint32_t rd_base = get_read_ptr(CB_OUT_BF16);
            for (uint32_t lu = 0; lu < 4; ++lu) {
                const uint32_t rd = rd_base + lu * kBf16TileBytes;
                if constexpr (OUT_BF16_DRAM != 0) {
                    if (fast_live) {
                        const uint64_t tile_noc = out_bf16_acc.get_noc_addr(up_out_u_start + lu);
                        noc_async_write(rd, tile_noc, bf16_live_bytes);
                        noc_async_write(rd + kBf16FaceBytes, tile_noc + kBf16FaceBytes, bf16_live_bytes);
                    } else {
                        noc_async_write_page(up_out_u_start + lu, out_bf16_acc, rd);
                    }
                }
                if constexpr (MIRROR_BF16 != 0) {
                    if (fast_live) {
                        const uint64_t tile_noc = mirror_acc.get_noc_addr(up_out_u_start + lu);
                        noc_async_write(rd, tile_noc, bf16_live_bytes);
                        noc_async_write(rd + kBf16FaceBytes, tile_noc + kBf16FaceBytes, bf16_live_bytes);
                    } else {
                        noc_async_write_page(up_out_u_start + lu, mirror_acc, rd);
                    }
                }
            }
            noc_async_write_barrier();
            cb_pop_front(CB_OUT_BF16, 4);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
