// SPDX-License-Identifier: Apache-2.0
//
// Single-core BRISC exact 1-row top-8 routing kernel:
// 1. Gate first on eligibility[layer], live_rows[0] == 1, and active_row[0] < 32 (return with zero writes otherwise).
// 2. Burst-read row r of probs ([1, 1, 32, 256] FP32 TILE, 16 x 64 B across 8 tiles) and slot_map[layer] (512 B).
// 3. Exact bitwise top-8 selection (canonicalizing -0.0f -> +0.0f, strict '>' ascending ID so lower IDs win ties),
//    sequential FP32 sum in descending pick order (__addsf3), exact IEEE-754 division by (sum + 1e-20f) (__divsf3).
// 4. Write 64 B picks_out[layer][0], and when b_tables is present, ascending distinct idx + group_weights tiles.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

extern "C" float __addsf3(float a, float b);
extern "C" float __divsf3(float a, float b);

namespace {

FORCE_INLINE float bits_to_f32(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

FORCE_INLINE uint32_t f32_to_bits(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    return u;
}

}  // namespace

void kernel_main() {
    const uint32_t probs_addr = get_arg_val<uint32_t>(0);
    const uint32_t live_addr = get_arg_val<uint32_t>(1);
    const uint32_t smap_addr = get_arg_val<uint32_t>(2);
    const uint32_t elig_addr = get_arg_val<uint32_t>(3);
    const uint32_t picks_addr = get_arg_val<uint32_t>(4);
    const uint32_t arow_addr = get_arg_val<uint32_t>(5);
    const uint32_t idx_addr = get_arg_val<uint32_t>(6);
    const uint32_t gw_addr = get_arg_val<uint32_t>(7);
    const uint32_t layer = get_arg_val<uint32_t>(8);
    const uint32_t has_active_row = get_arg_val<uint32_t>(9);
    const uint32_t pad_with_last = get_arg_val<uint32_t>(10);
    const uint32_t clear_unused_rows = get_arg_val<uint32_t>(11);

    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t align = get_compile_time_arg_val(1);
    constexpr uint32_t has_b_tables = get_compile_time_arg_val(2);
    constexpr uint32_t groups = get_compile_time_arg_val(3);
    constexpr uint32_t live_read_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t arow_read_bytes = get_compile_time_arg_val(5);

    constexpr auto probs_args = TensorAccessorArgs<6>();
    constexpr auto live_args = TensorAccessorArgs<probs_args.next_compile_time_args_offset()>();
    constexpr auto smap_args = TensorAccessorArgs<live_args.next_compile_time_args_offset()>();
    constexpr auto elig_args = TensorAccessorArgs<smap_args.next_compile_time_args_offset()>();
    constexpr auto picks_args = TensorAccessorArgs<elig_args.next_compile_time_args_offset()>();
    constexpr auto arow_args = TensorAccessorArgs<picks_args.next_compile_time_args_offset()>();

    const auto probs = TensorAccessor(probs_args, probs_addr);
    const auto live = TensorAccessor(live_args, live_addr);
    const auto smap = TensorAccessor(smap_args, smap_addr);
    const auto elig = TensorAccessor(elig_args, elig_addr);
    const auto picks = TensorAccessor(picks_args, picks_addr);
    const auto arow = TensorAccessor(arow_args, arow_addr);

    CircularBuffer scratch_cb(cb_scratch);
    scratch_cb.reserve_back(1);
    const uint32_t base = (scratch_cb.get_write_ptr() + align - 1U) & ~(align - 1U);
    const uint32_t elig_l1 = base;
    const uint32_t live_l1 = elig_l1 + align;
    const uint32_t arow_l1 = live_l1 + align;
    const uint32_t probs_l1 = arow_l1 + align;
    const uint32_t smap_l1 = probs_l1 + 1024U;
    const uint32_t picks_l1 = smap_l1 + 512U;

    // 1. Gate first: parallel reads of eligibility[layer], live_rows[0], and optional active_row[0].
    const uint32_t elig_byte = layer * 4U;
    const uint32_t elig_slice = elig_byte & ~(align - 1U);
    noc_async_read(elig.get_noc_addr(0, elig_slice), elig_l1, align);
    noc_async_read(live.get_noc_addr(0), live_l1, live_read_bytes);
    if (has_active_row != 0U) {
        noc_async_read(arow.get_noc_addr(0), arow_l1, arow_read_bytes);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const auto* elig_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(elig_l1);
    const auto* live_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(live_l1);
    const uint32_t elig_val = elig_ptr[(elig_byte - elig_slice) >> 2U];
    const uint32_t m_live = live_ptr[0];
    uint32_t r = 0U;
    if (has_active_row != 0U) {
        const auto* arow_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arow_l1);
        r = arow_ptr[0];
    }
    if (elig_val == 0U || m_live == 0U || m_live > 1U || r >= 32U) {
        return;
    }

    // 2. Parallel input burst: row r across 8 FP32 tiles (16 x 64 B) + slot_map[layer] (512 B).
    const uint32_t at = (r < 16U ? 0U : 2048U) + (r & 15U) * 64U;
    for (uint32_t t = 0U; t < 8U; ++t) {
        const uint64_t tile = probs.get_noc_addr(t);
        noc_async_read(tile + at, probs_l1 + t * 128U, 64U);
        noc_async_read(tile + at + 1024U, probs_l1 + t * 128U + 64U, 64U);
    }
    noc_async_read(smap.get_noc_addr(layer), smap_l1, 512U);
    noc_async_read_barrier();
    invalidate_l1_cache();

    // 3. Exact bitwise top-8 selection (ascending ID scan, strict '>', -0.0f -> +0.0f).
    const auto* probs_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(probs_l1);
    uint32_t top_bits[8];
    uint16_t top_id[8];
    for (uint32_t i = 0U; i < 8U; ++i) {
        uint32_t b = probs_ptr[i];
        if (b == 0x80000000U) {
            b = 0U;
        }
        uint32_t pos = i;
        while (pos > 0U && b > top_bits[pos - 1U]) {
            top_bits[pos] = top_bits[pos - 1U];
            top_id[pos] = top_id[pos - 1U];
            --pos;
        }
        top_bits[pos] = b;
        top_id[pos] = static_cast<uint16_t>(i);
    }
    uint32_t thresh = top_bits[7];
    for (uint32_t i = 8U; i < 256U; ++i) {
        uint32_t b = probs_ptr[i];
        if (b == 0x80000000U) {
            b = 0U;
        }
        if (b > thresh) {
            uint32_t pos = 7U;
            while (pos > 0U && b > top_bits[pos - 1U]) {
                top_bits[pos] = top_bits[pos - 1U];
                top_id[pos] = top_id[pos - 1U];
                --pos;
            }
            top_bits[pos] = b;
            top_id[pos] = static_cast<uint16_t>(i);
            thresh = top_bits[7];
        }
    }

    // Sequential FP32 sum in descending pick order and exact IEEE-754 division.
    float sum = 0.0F;
    for (uint32_t j = 0U; j < 8U; ++j) {
        sum = __addsf3(sum, bits_to_f32(top_bits[j]));
    }
    const float denom = __addsf3(sum, 1.0e-20F);
    uint32_t w_bits[8];
    for (uint32_t j = 0U; j < 8U; ++j) {
        w_bits[j] = f32_to_bits(__divsf3(bits_to_f32(top_bits[j]), denom));
    }

    // Translate expert IDs through slot_map[layer] and pack 64 B picks_out record.
    const auto* smap_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(smap_l1);
    uint16_t top_slot[8];
    for (uint32_t j = 0U; j < 8U; ++j) {
        top_slot[j] = smap_ptr[top_id[j]];
    }

    auto* picks_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(picks_l1);
    for (uint32_t j = 0U; j < 4U; ++j) {
        picks_ptr[j] = static_cast<uint32_t>(top_id[2U * j]) | (static_cast<uint32_t>(top_id[2U * j + 1U]) << 16U);
        picks_ptr[4U + j] =
            static_cast<uint32_t>(top_slot[2U * j]) | (static_cast<uint32_t>(top_slot[2U * j + 1U]) << 16U);
    }
    for (uint32_t j = 0U; j < 8U; ++j) {
        picks_ptr[8U + j] = w_bits[j];
    }

    if constexpr (has_b_tables == 0U) {
        asm volatile("fence" ::: "memory");
        noc_async_write(picks_l1, picks.get_noc_addr(layer), 64U);
        noc_async_write_barrier();
    } else {
        constexpr auto idx_args = TensorAccessorArgs<arow_args.next_compile_time_args_offset()>();
        constexpr auto gw_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
        const auto idx = TensorAccessor(idx_args, idx_addr);
        const auto gw = TensorAccessor(gw_args, gw_addr);

        constexpr uint32_t idx_l1_bytes = (256U + align - 1U) & ~(align - 1U);
        const uint32_t idx_l1 = picks_l1 + 64U;
        const uint32_t wrows_l1 = idx_l1 + idx_l1_bytes;
        const uint32_t ztile_l1 = wrows_l1 + 512U;

        // Sort (slot, weight) ascending by slot and deduplicate defensively.
        uint16_t sorted_slot[8];
        uint32_t sorted_w[8];
        for (uint32_t j = 0U; j < 8U; ++j) {
            const uint16_t s = top_slot[j];
            const uint32_t w = w_bits[j];
            uint32_t pos = j;
            while (pos > 0U && s < sorted_slot[pos - 1U]) {
                sorted_slot[pos] = sorted_slot[pos - 1U];
                sorted_w[pos] = sorted_w[pos - 1U];
                --pos;
            }
            sorted_slot[pos] = s;
            sorted_w[pos] = w;
        }

        uint16_t dist_slot[8];
        uint32_t dist_w[8];
        uint32_t n_distinct = 0U;
        for (uint32_t j = 0U; j < 8U; ++j) {
            if (n_distinct > 0U && sorted_slot[j] == dist_slot[n_distinct - 1U]) {
                dist_w[n_distinct - 1U] =
                    f32_to_bits(__addsf3(bits_to_f32(dist_w[n_distinct - 1U]), bits_to_f32(sorted_w[j])));
            } else {
                dist_slot[n_distinct] = sorted_slot[j];
                dist_w[n_distinct] = sorted_w[j];
                ++n_distinct;
            }
        }

        const uint16_t pad_val = (pad_with_last != 0U) ? dist_slot[n_distinct - 1U] : uint16_t{0xFFFFU};
        auto* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(idx_l1);
        for (uint32_t g = 0U; g < n_distinct; ++g) {
            idx_ptr[g] = dist_slot[g];
        }
        for (uint32_t g = n_distinct; g < groups; ++g) {
            idx_ptr[g] = pad_val;
        }

        for (uint32_t g = 0U; g < n_distinct; ++g) {
            auto* row_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wrows_l1 + g * 64U);
            row_ptr[0] = dist_w[g];
            for (uint32_t c = 1U; c < 16U; ++c) {
                row_ptr[c] = 0U;
            }
        }

        if (clear_unused_rows == 0U) {
            if (n_distinct < groups || r != 0U) {
                auto* zrow_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ztile_l1);
                for (uint32_t c = 0U; c < 16U; ++c) {
                    zrow_ptr[c] = 0U;
                }
            }
            asm volatile("fence" ::: "memory");
            noc_async_write(picks_l1, picks.get_noc_addr(layer), 64U);
            noc_async_write(idx_l1, idx.get_noc_addr(0), groups * 2U);
            for (uint32_t g = 0U; g < n_distinct; ++g) {
                noc_async_write(wrows_l1 + g * 64U, gw.get_noc_addr(g) + at, 64U);
            }
            for (uint32_t g = n_distinct; g < groups; ++g) {
                noc_async_write(ztile_l1, gw.get_noc_addr(g) + at, 64U);
            }
            if (r != 0U) {
                for (uint32_t g = 0U; g < groups; ++g) {
                    noc_async_write(ztile_l1, gw.get_noc_addr(g), 64U);
                }
            }
            noc_async_write_barrier();
        } else {
            auto* ztile_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ztile_l1);
            for (uint32_t c = 0U; c < 1024U; ++c) {
                ztile_ptr[c] = 0U;
            }
            asm volatile("fence" ::: "memory");
            noc_async_write(picks_l1, picks.get_noc_addr(layer), 64U);
            noc_async_write(idx_l1, idx.get_noc_addr(0), groups * 2U);
            for (uint32_t g = 0U; g < groups; ++g) {
                noc_async_write(ztile_l1, gw.get_noc_addr(g), 4096U);
            }
            noc_async_write_barrier();
            for (uint32_t g = 0U; g < n_distinct; ++g) {
                noc_async_write(wrows_l1 + g * 64U, gw.get_noc_addr(g) + at, 64U);
            }
            noc_async_write_barrier();
        }
    }
}
