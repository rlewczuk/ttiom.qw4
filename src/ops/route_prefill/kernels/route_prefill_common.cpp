// SPDX-License-Identifier: Apache-2.0
//
// Shared exact top-8 routing and L1 layout helpers for route_prefill
// (prepended to reader.cpp and writer.cpp).
// Bitwise parity with src/dense/routing.cpp:route_range and route_topk_common.cpp:
// - canonicalize -0.0f -> +0.0f, exact sortable-u32 strict '>' over ascending expert IDs 0..255
//   (lower ID wins ties),
// - sequential FP32 sum in descending pick order (__addsf3),
// - exact IEEE-754 division p_j / (sum + 1e-20f) (__divsf3),
// - slot translation via slot_map[layer], 64 B picks_out record packing,
// - 8-element ascending-slot insertion sort into 48 B RowRecord (uint16_t slot[8] + uint32_t w_bits[8]).

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

extern "C" float __addsf3(float a, float b);
extern "C" float __divsf3(float a, float b);

namespace {

struct WorkerLayout {
    uint32_t elig;
    uint32_t live;
    uint32_t smap;
    uint32_t probs;
    uint32_t picks;
    uint32_t local_rows;
};

struct MergeLayout {
    uint32_t rows_buf;
    uint32_t cnt_a;
    uint32_t cnt_b;
    uint32_t slot_counts;
    uint32_t cnt_peers;  // 7 * cnt_stride for peer Phase-2 histograms (cores 1..7)
    uint32_t cnt_stride;
    uint32_t slot_offsets;
    uint32_t gather_rows;
    uint32_t gather_weights;
    uint32_t target_planes;
};

FORCE_INLINE uint32_t align_up_pow2(uint32_t n, uint32_t a) { return (n + a - 1U) & ~(a - 1U); }

FORCE_INLINE WorkerLayout compute_worker_layout(uint32_t raw_base, uint32_t align) {
    const uint32_t base = align_up_pow2(raw_base, align);
    WorkerLayout wl;
    wl.elig = base;
    wl.live = wl.elig + align;
    wl.smap = wl.live + align;
    wl.probs = wl.smap + align_up_pow2(512U, align);
    wl.picks = wl.probs + 8U * 4096U;
    wl.local_rows = wl.picks + 32U * 64U;
    return wl;
}

FORCE_INLINE MergeLayout compute_merge_layout(uint32_t raw_mbase, uint32_t rows, uint32_t align) {
    const uint32_t mbase = align_up_pow2(raw_mbase, align);
    const uint32_t cnt_stride = align_up_pow2(256U * 4U, align);
    const uint32_t tbl_stride = align_up_pow2(rows * 32U, align);
    MergeLayout ml;
    ml.rows_buf = mbase;
    ml.cnt_a = ml.rows_buf + align_up_pow2(rows * 48U, align);
    ml.cnt_b = ml.cnt_a + cnt_stride;
    ml.slot_counts = ml.cnt_b + cnt_stride;
    ml.cnt_peers = ml.slot_counts + cnt_stride;
    ml.cnt_stride = cnt_stride;
    ml.slot_offsets = ml.cnt_peers + 7U * cnt_stride;
    ml.gather_rows = ml.slot_offsets + align_up_pow2(257U * 4U, align);
    ml.gather_weights = ml.gather_rows + tbl_stride;
    ml.target_planes = ml.gather_weights + tbl_stride;
    return ml;
}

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

FORCE_INLINE uint32_t f32_to_sortable(uint32_t b) {
    if (__builtin_expect(b == 0x80000000U, 0)) {
        b = 0U;
    }
    const uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(b) >> 31) | 0x80000000U;
    return b ^ mask;
}

FORCE_INLINE uint32_t sortable_to_f32(uint32_t k) {
    const uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(~k) >> 31) | 0x80000000U;
    return k ^ mask;
}

FORCE_INLINE void insert_top8(uint32_t (&top_key)[8], uint16_t (&top_id)[8], uint32_t key, uint16_t id) {
    uint32_t pos = 7U;
    while (pos > 0U && key > top_key[pos - 1U]) {
        top_key[pos] = top_key[pos - 1U];
        top_id[pos] = top_id[pos - 1U];
        --pos;
    }
    top_key[pos] = key;
    top_id[pos] = id;
}

FORCE_INLINE void route_prefill_row(
    uint32_t probs_l1, uint32_t r_loc, uint32_t smap_l1, uint32_t picks_l1, uint32_t rec_l1) {
    const auto* probs_words = reinterpret_cast<const uint32_t*>(probs_l1);
    const uint32_t face_base = (r_loc >= 16U) ? 512U : 0U;
    const uint32_t row_off = (r_loc & 15U) * 16U;

    uint32_t top_key[8];
    uint16_t top_id[8];

    // Tile 0, face 0/2: experts 0..7 seed the top-8 list.
    const uint32_t* t0_p0 = probs_words + face_base + row_off;
    for (uint32_t c = 0U; c < 8U; ++c) {
        const uint32_t key = f32_to_sortable(t0_p0[c]);
        uint32_t pos = c;
        while (pos > 0U && key > top_key[pos - 1U]) {
            top_key[pos] = top_key[pos - 1U];
            top_id[pos] = top_id[pos - 1U];
            --pos;
        }
        top_key[pos] = key;
        top_id[pos] = static_cast<uint16_t>(c);
    }
    uint32_t thresh = top_key[7];

    // Tile 0, experts 8..15.
    for (uint32_t c = 8U; c < 16U; ++c) {
        const uint32_t key = f32_to_sortable(t0_p0[c]);
        if (__builtin_expect(key > thresh, 0)) {
            insert_top8(top_key, top_id, key, static_cast<uint16_t>(c));
            thresh = top_key[7];
        }
    }
    // Tile 0, face 1/3: experts 16..31.
    const uint32_t* t0_p1 = t0_p0 + 256U;
    for (uint32_t c = 0U; c < 16U; ++c) {
        const uint32_t key = f32_to_sortable(t0_p1[c]);
        if (__builtin_expect(key > thresh, 0)) {
            insert_top8(top_key, top_id, key, static_cast<uint16_t>(16U + c));
            thresh = top_key[7];
        }
    }

    // Tiles 1..7: experts 32..255 in ascending order.
    for (uint32_t t = 1U; t < 8U; ++t) {
        const uint32_t* p0 = probs_words + t * 1024U + face_base + row_off;
        const uint32_t* p1 = p0 + 256U;
        const uint32_t base_id = t * 32U;
        for (uint32_t c = 0U; c < 16U; ++c) {
            const uint32_t key = f32_to_sortable(p0[c]);
            if (__builtin_expect(key > thresh, 0)) {
                insert_top8(top_key, top_id, key, static_cast<uint16_t>(base_id + c));
                thresh = top_key[7];
            }
        }
        for (uint32_t c = 0U; c < 16U; ++c) {
            const uint32_t key = f32_to_sortable(p1[c]);
            if (__builtin_expect(key > thresh, 0)) {
                insert_top8(top_key, top_id, key, static_cast<uint16_t>(base_id + 16U + c));
                thresh = top_key[7];
            }
        }
    }

    // Sequential FP32 sum in descending pick order and exact IEEE-754 division.
    float top_val[8];
    float sum = 0.0F;
    for (uint32_t j = 0U; j < 8U; ++j) {
        top_val[j] = bits_to_f32(sortable_to_f32(top_key[j]));
        sum = __addsf3(sum, top_val[j]);
    }
    const float denom = __addsf3(sum, 1.0e-20F);
    uint32_t w_bits[8];
    for (uint32_t j = 0U; j < 8U; ++j) {
        w_bits[j] = f32_to_bits(__divsf3(top_val[j], denom));
    }

    // Translate expert IDs via slot_map[layer] and pack 64 B picks_out record.
    const auto* smap_ptr = reinterpret_cast<const uint16_t*>(smap_l1);
    uint16_t top_slot[8];
    for (uint32_t j = 0U; j < 8U; ++j) {
        top_slot[j] = smap_ptr[top_id[j]];
    }

    auto* picks_ptr = reinterpret_cast<uint32_t*>(picks_l1);
    for (uint32_t j = 0U; j < 4U; ++j) {
        picks_ptr[j] = static_cast<uint32_t>(top_id[2U * j]) | (static_cast<uint32_t>(top_id[2U * j + 1U]) << 16U);
        picks_ptr[4U + j] =
            static_cast<uint32_t>(top_slot[2U * j]) | (static_cast<uint32_t>(top_slot[2U * j + 1U]) << 16U);
    }
    for (uint32_t j = 0U; j < 8U; ++j) {
        picks_ptr[8U + j] = w_bits[j];
    }

    // Sort the 8 picks ascending by slot to assign rank q in [0, 7] and write 48 B RowRecord.
    uint16_t sorted_slot[8];
    uint32_t sorted_w[8];
    for (uint32_t j = 0U; j < 8U; ++j) {
        const uint16_t s = top_slot[j];
        const uint32_t w = w_bits[j];
        uint32_t pos = j;
        while (pos > 0U && sorted_slot[pos - 1U] > s) {
            sorted_slot[pos] = sorted_slot[pos - 1U];
            sorted_w[pos] = sorted_w[pos - 1U];
            --pos;
        }
        sorted_slot[pos] = s;
        sorted_w[pos] = w;
    }

    auto* rec_slots = reinterpret_cast<uint16_t*>(rec_l1);
    auto* rec_w = reinterpret_cast<uint32_t*>(rec_l1 + 16U);
    for (uint32_t q = 0U; q < 8U; ++q) {
        rec_slots[q] = sorted_slot[q];
        rec_w[q] = sorted_w[q];
    }
}

FORCE_INLINE void histogram_rows(uint32_t rows_buf_l1, uint32_t r_begin, uint32_t r_end, uint32_t cnt_l1) {
    auto* cnt = reinterpret_cast<uint32_t*>(cnt_l1);
    for (uint32_t s = 0U; s < 256U; ++s) {
        cnt[s] = 0U;
    }
    uint32_t rec_addr = rows_buf_l1 + r_begin * 48U;
    for (uint32_t r = r_begin; r < r_end; ++r, rec_addr += 48U) {
        const auto* rec_slots = reinterpret_cast<const uint16_t*>(rec_addr);
        for (uint32_t q = 0U; q < 8U; ++q) {
            const uint32_t s = rec_slots[q];
            if (__builtin_expect(s < 256U, 1)) {
                ++cnt[s];
            }
        }
    }
}

template <uint32_t SlotsPerRisc>
FORCE_INLINE void scatter_slot_range(const MergeLayout& ml, uint32_t rows, uint32_t m_live_eff, uint32_t lo) {
    const uint32_t hi = lo + SlotsPerRisc;
    const auto* so = reinterpret_cast<const uint32_t*>(ml.slot_offsets);
    uint32_t cursor[SlotsPerRisc];
    for (uint32_t s = 0U; s < SlotsPerRisc; ++s) {
        cursor[s] = so[lo + s];
    }
    auto* g_rows = reinterpret_cast<uint32_t*>(ml.gather_rows);
    auto* g_weights = reinterpret_cast<uint32_t*>(ml.gather_weights);
    auto* t_planes = reinterpret_cast<uint32_t*>(ml.target_planes);
    uint32_t rec_addr = ml.rows_buf;
    for (uint32_t r = 0U; r < m_live_eff; ++r, rec_addr += 48U) {
        const auto* rec_slots = reinterpret_cast<const uint16_t*>(rec_addr);
        if (rec_slots[7] < lo || rec_slots[0] >= hi) {
            continue;
        }
        const auto* rec_w = reinterpret_cast<const uint32_t*>(rec_addr + 16U);
        uint32_t plane = r;
        for (uint32_t q = 0U; q < 8U; ++q, plane += rows) {
            const uint32_t s = rec_slots[q];
            if (s >= hi) {
                break;
            }
            if (s >= lo) {
                const uint32_t pos = cursor[s - lo]++;
                g_rows[pos] = r;
                g_weights[pos] = rec_w[q];
                t_planes[pos] = plane;
            }
        }
    }
}

}  // namespace
