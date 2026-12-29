// SPDX-License-Identifier: Apache-2.0
// NCRISC (NOC_0): reads norm_weight row 0 into CB_NORM_INIT (for 1-time TRISC broadcast into CB_NORM_W),
// streams double-buffered streams[m] into CB_STREAMS on NOC_0, pins w_down and w_up (Group 0 reads once
// from DRAM and forwards over L1 NoC to Groups 1..NUM_GROUPS-1, cutting weight DRAM traffic by up to 6x),
// and expands Q8Code scales into CB_Q8_SCALE.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t CB_STREAMS = get_compile_time_arg_val(0);
    constexpr uint32_t CB_NORM_INIT = get_compile_time_arg_val(1);
    constexpr uint32_t CB_W_DOWN = get_compile_time_arg_val(2);
    constexpr uint32_t CB_W_UP = get_compile_time_arg_val(3);
    constexpr uint32_t NORM_W_BF16 = get_compile_time_arg_val(4);
    constexpr uint32_t NT_DOWN = get_compile_time_arg_val(5);
    constexpr uint32_t KT_PER_BANK = get_compile_time_arg_val(6);
    constexpr uint32_t TILES_PER_CORE = get_compile_time_arg_val(7);
    constexpr uint32_t W_DOWN_TILE_BYTES = get_compile_time_arg_val(8);
    constexpr uint32_t UP_KT = get_compile_time_arg_val(9);
    constexpr uint32_t W_UP_TILE_BYTES = get_compile_time_arg_val(10);
    constexpr uint32_t CB_Q8_SCALE = get_compile_time_arg_val(11);
    constexpr uint32_t CB_Q8_DOWN_RAW = get_compile_time_arg_val(12);
    constexpr uint32_t CB_Q8_UP_RAW = get_compile_time_arg_val(13);
    constexpr uint32_t ZERO_CENTRED = get_compile_time_arg_val(14);
    constexpr uint32_t NUM_GROUPS = get_compile_time_arg_val(15);
    constexpr uint32_t SEM_W_DOWN = get_compile_time_arg_val(16);
    constexpr uint32_t SEM_W_UP = get_compile_time_arg_val(17);

    constexpr auto norm_w_args = TensorAccessorArgs<18>();
    constexpr auto streams_args = TensorAccessorArgs<norm_w_args.next_compile_time_args_offset()>();

    constexpr uint32_t FP32_TILE_BYTES = 4096;
    constexpr uint32_t BF16_TILE_BYTES = 2048;
    constexpr uint32_t WIDE_TILES = 256;
    constexpr uint32_t TOTAL_DOWN_TILES = NT_DOWN * TILES_PER_CORE;
    constexpr uint32_t DOWN_ROW_BYTES = TILES_PER_CORE * W_DOWN_TILE_BYTES;
    constexpr uint32_t TOTAL_DOWN_BYTES = TOTAL_DOWN_TILES * W_DOWN_TILE_BYTES;
    constexpr uint32_t TOTAL_UP_TILES = TILES_PER_CORE * UP_KT;
    constexpr uint32_t TOTAL_UP_BYTES = TOTAL_UP_TILES * W_UP_TILE_BYTES;

    const uint32_t streams_addr = get_arg_val<uint32_t>(0);
    const uint32_t norm_w_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_down_addr = get_arg_val<uint32_t>(2);
    const uint32_t w_up_addr = get_arg_val<uint32_t>(3);
    const uint32_t bank_id = get_arg_val<uint32_t>(4);
    const uint32_t k_start = get_arg_val<uint32_t>(5);
    const uint32_t bank_k_start = get_arg_val<uint32_t>(6);
    const uint32_t m_start = get_arg_val<uint32_t>(7);
    const uint32_t m_count = get_arg_val<uint32_t>(8);
    const uint32_t group_id = get_arg_val<uint32_t>(11);
    const uint32_t cid = get_arg_val<uint32_t>(12);
    (void)CB_Q8_SCALE;
    (void)CB_Q8_DOWN_RAW;
    (void)CB_Q8_UP_RAW;

    const uint32_t sem_w_down_addr = get_semaphore(SEM_W_DOWN);
    const uint32_t sem_w_up_addr = get_semaphore(SEM_W_UP);
    volatile tt_l1_ptr uint32_t* sem_w_down = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_w_down_addr);
    volatile tt_l1_ptr uint32_t* sem_w_up = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_w_up_addr);

    const auto streams_acc = TensorAccessor(streams_args, streams_addr, FP32_TILE_BYTES);
    auto issue_streams_read = [&](uint32_t m_idx) {
        cb_reserve_back(CB_STREAMS, TILES_PER_CORE);
        const uint32_t dst_base = get_write_ptr(CB_STREAMS);
        const uint32_t row_tile_base = m_idx * WIDE_TILES + k_start;
        for (uint32_t j = 0; j < TILES_PER_CORE; ++j) {
            noc_async_read_page(row_tile_base + j, streams_acc, dst_base + j * FP32_TILE_BYTES);
        }
    };

    DeviceZoneScopedN("gr_chunk_rd");

    // 1. Burst-read all 16 norm_weight tiles + streams[m_start] under a single DRAM read barrier,
    //    then push CB_NORM_INIT in 4-tile batches as we widen so TRISC starts broadcasting immediately.
    const auto add_one_f32_bits = [](uint32_t bits) -> uint32_t {
        union {
            uint32_t u;
            float f;
        } v;
        v.u = bits;
        v.f = 1.0f + v.f;
        return v.u;
    };
    const auto norm_w_acc = TensorAccessor(norm_w_args, norm_w_addr, NORM_W_BF16 ? BF16_TILE_BYTES : FP32_TILE_BYTES);
    cb_reserve_back(CB_NORM_INIT, TILES_PER_CORE);
    const uint32_t norm_init_base = get_write_ptr(CB_NORM_INIT);
    for (uint32_t j = 0; j < TILES_PER_CORE; ++j) {
        const uint32_t dst_addr = norm_init_base + j * FP32_TILE_BYTES;
        if constexpr (NORM_W_BF16 != 0) {
            noc_async_read_page(k_start + j, norm_w_acc, dst_addr + BF16_TILE_BYTES);
        } else {
            noc_async_read_page(k_start + j, norm_w_acc, dst_addr);
        }
    }
    issue_streams_read(m_start);
    noc_async_read_barrier();
    cb_push_back(CB_STREAMS, TILES_PER_CORE);

    // 2. Immediately issue w_down DRAM read on Groups 0 & 1 so it overlaps with RV32I norm_weight widening!
    const bool is_dram_reader = (group_id < 2U);
    const uint32_t fwd_p1 = group_id + 2U;
    const uint32_t fwd_p2 = group_id + 4U;
    const uint32_t cra_off = cid * NUM_GROUPS;
    cb_reserve_back(CB_W_DOWN, TOTAL_DOWN_TILES);
    const uint32_t w_down_base = get_write_ptr(CB_W_DOWN);
    if (is_dram_reader) {
        uint32_t down_dst = w_down_base;
        for (uint32_t n = 0; n < NT_DOWN; ++n) {
            const uint32_t tile_off = n * KT_PER_BANK + bank_k_start;
            const uint64_t dram_noc =
                get_noc_addr_from_bank_id<true>(bank_id, w_down_addr + tile_off * W_DOWN_TILE_BYTES);
            noc_async_read(dram_noc, down_dst, DOWN_ROW_BYTES);
            down_dst += DOWN_ROW_BYTES;
        }
    }

    for (uint32_t j0 = 0; j0 < TILES_PER_CORE; j0 += 4U) {
        for (uint32_t b = 0; b < 4U; ++b) {
            const uint32_t dst_addr = norm_init_base + (j0 + b) * FP32_TILE_BYTES;
            if constexpr (NORM_W_BF16 != 0) {
                const auto* src = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(dst_addr + BF16_TILE_BYTES);
                auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
                for (uint32_t i = 0; i < 16U; ++i) {
                    uint32_t a = static_cast<uint32_t>(src[i]) << 16;
                    uint32_t c = static_cast<uint32_t>(src[256 + i]) << 16;
                    if constexpr (ZERO_CENTRED != 0) {
                        a = add_one_f32_bits(a);
                        c = add_one_f32_bits(c);
                    }
                    dst[i] = a;
                    dst[256 + i] = c;
                }
            } else if constexpr (ZERO_CENTRED != 0) {
                auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
                for (uint32_t i = 0; i < 16U; ++i) {
                    dst[i] = add_one_f32_bits(dst[i]);
                    dst[256 + i] = add_one_f32_bits(dst[256 + i]);
                }
            }
        }
        cb_push_back(CB_NORM_INIT, 4U);
    }

    // 3. Complete w_down and w_up pinning:
    //    Forward to 11-tile critical-path groups (2, 3) FIRST for both w_down and w_up,
    //    then forward to 10-tile groups (4, 5) which have 54 us of slack.
    auto forward_to = [&](uint32_t g, uint32_t base_addr, uint32_t total_bytes, uint32_t sem_addr) {
        if (g < NUM_GROUPS) {
            const uint32_t pxy = get_common_arg_val<uint32_t>(cra_off + g);
            const uint32_t px = pxy >> 16;
            const uint32_t py = pxy & 0xFFFFU;
            noc_async_write(base_addr, get_noc_addr(px, py, base_addr), total_bytes);
            noc_semaphore_inc(get_noc_addr(px, py, sem_addr), 1);
        }
    };

    cb_reserve_back(CB_W_UP, TOTAL_UP_TILES);
    const uint32_t w_up_base = get_write_ptr(CB_W_UP);

    if (is_dram_reader) {
        noc_async_read_barrier();
        cb_push_back(CB_W_DOWN, TOTAL_DOWN_TILES);
        forward_to(fwd_p1, w_down_base, TOTAL_DOWN_BYTES, sem_w_down_addr);

        const uint64_t up_dram_noc =
            get_noc_addr_from_bank_id<true>(bank_id, w_up_addr + bank_k_start * UP_KT * W_UP_TILE_BYTES);
        noc_async_read(up_dram_noc, w_up_base, TOTAL_UP_BYTES);
        noc_async_read_barrier();
        cb_push_back(CB_W_UP, TOTAL_UP_TILES);
        forward_to(fwd_p1, w_up_base, TOTAL_UP_BYTES, sem_w_up_addr);
        forward_to(fwd_p2, w_down_base, TOTAL_DOWN_BYTES, sem_w_down_addr);
        forward_to(fwd_p2, w_up_base, TOTAL_UP_BYTES, sem_w_up_addr);
    } else {
        noc_semaphore_wait(sem_w_down, 1);
        noc_semaphore_set(sem_w_down, 0);
        cb_push_back(CB_W_DOWN, TOTAL_DOWN_TILES);
        noc_semaphore_wait(sem_w_up, 1);
        noc_semaphore_set(sem_w_up, 0);
        cb_push_back(CB_W_UP, TOTAL_UP_TILES);
    }

#ifdef GR_DOWN_Q8
    const uint32_t down_scales_addr = get_arg_val<uint32_t>(9);
    uint32_t down_raw_dst = get_write_ptr(CB_Q8_DOWN_RAW);
    for (uint32_t n = 0; n < NT_DOWN; ++n) {
        const uint32_t tile_off = n * KT_PER_BANK + bank_k_start;
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank_id, down_scales_addr + tile_off * 64U),
            down_raw_dst,
            TILES_PER_CORE * 64U);
        down_raw_dst += TILES_PER_CORE * 64U;
    }
    noc_async_read_barrier();
    const auto* down_raw_ptr = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(get_write_ptr(CB_Q8_DOWN_RAW));
#endif
#ifdef GR_UP_Q8
    const uint32_t up_scales_addr = get_arg_val<uint32_t>(10);
    noc_async_read(
        get_noc_addr_from_bank_id<true>(bank_id, up_scales_addr + bank_k_start * UP_KT * 64U),
        get_write_ptr(CB_Q8_UP_RAW),
        TOTAL_UP_TILES * 64U);
    noc_async_read_barrier();
    const auto* up_raw_ptr = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(get_write_ptr(CB_Q8_UP_RAW));
#endif

    // 5. Stream remaining streams[m_start + 1 .. m_start + m_count - 1] on NOC_0 (+ Q8 scale expansion).
#if defined(GR_DOWN_Q8) || defined(GR_UP_Q8)
    for (uint32_t m_local = 0; m_local < m_count; ++m_local) {
        if (m_local + 1U < m_count) {
            issue_streams_read(m_start + m_local + 1U);
        }
#ifdef GR_DOWN_Q8
        for (uint32_t n = 0; n < NT_DOWN; ++n) {
            cb_reserve_back(CB_Q8_SCALE, TILES_PER_CORE);
            const uint32_t dst_base = get_write_ptr(CB_Q8_SCALE);
            const volatile tt_l1_ptr uint16_t* row_raw = down_raw_ptr + n * TILES_PER_CORE * 32U;
            for (uint32_t j = 0; j < TILES_PER_CORE; ++j) {
                auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base + j * FP32_TILE_BYTES);
                for (uint32_t lane = 0; lane < 32U; ++lane) {
                    const uint32_t bits =
                        ttiom::ops::q8_code_matmul_kernel_detail::widen_binary16_bits(row_raw[j * 32U + lane]);
                    dst[(lane / 16U) * 256U + (lane % 16U)] = (bits & 0x7fffffffU) ? bits - (2U << 23U) : bits;
                }
            }
            cb_push_back(CB_Q8_SCALE, TILES_PER_CORE);
        }
#endif
#ifdef GR_UP_Q8
        for (uint32_t n = 0; n < TILES_PER_CORE; n += 2U) {
            constexpr uint32_t BATCH = 2U * UP_KT;  // 16 tiles
            cb_reserve_back(CB_Q8_SCALE, BATCH);
            auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_Q8_SCALE));
            for (uint32_t j = 0; j < BATCH; ++j) {
                ttiom::ops::q8_code_matmul_kernel_detail::widen_scale_strip(
                    up_raw_ptr + (n * UP_KT + j) * 32U, dst + j * 1024U);
            }
            cb_push_back(CB_Q8_SCALE, BATCH);
        }
#endif
        if (m_local + 1U < m_count) {
            noc_async_read_barrier();
            cb_push_back(CB_STREAMS, TILES_PER_CORE);
        }
    }
#else
    for (uint32_t m_local = 1; m_local < m_count; ++m_local) {
        issue_streams_read(m_start + m_local);
        noc_async_read_barrier();
        cb_push_back(CB_STREAMS, TILES_PER_CORE);
    }
#endif

    if (is_dram_reader && fwd_p1 < NUM_GROUPS) {
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}
