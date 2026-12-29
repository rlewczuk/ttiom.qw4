// SPDX-License-Identifier: Apache-2.0

#include "ops/route_prefill/plan.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace ttiom::ops::detail {

namespace {

std::uint64_t round_up_u64(std::uint64_t n, std::uint64_t a) { return ((n + (a - 1ULL)) / a) * a; }

bool is_power_of_two(std::uint32_t x) { return x != 0U && (x & (x - 1U)) == 0U; }

bool meta_buffers_overlap(const RoutePrefillTensorMeta& a, const RoutePrefillTensorMeta& b) {
    if (a.buf_size == 0U || b.buf_size == 0U) {
        return false;
    }
    const std::uint64_t a_hi = a.buf_addr + a.buf_size;
    const std::uint64_t b_hi = b.buf_addr + b.buf_size;
    return a.buf_addr < b_hi && b.buf_addr < a_hi;
}

void require_device_dram_interleaved(const RoutePrefillTensorMeta& t, const char* name) {
    if (!t.is_device) {
        throw std::invalid_argument(std::string("route_prefill: ") + name + " must be a device tensor");
    }
    if (!t.same_device) {
        throw std::invalid_argument(std::string("route_prefill: ") + name + " must reside on the same device as probs");
    }
    if (!t.is_interleaved) {
        throw std::invalid_argument(std::string("route_prefill: ") + name + " must have INTERLEAVED memory layout");
    }
    if (!t.is_dram) {
        throw std::invalid_argument(std::string("route_prefill: ") + name + " must be in DRAM");
    }
}

void require_rm_tensor(
    const RoutePrefillTensorMeta& t,
    RoutePrefillDtype dtype,
    const std::vector<std::uint32_t>& shape,
    std::uint32_t page_size,
    const char* name) {
    if (t.dtype != dtype) {
        throw std::invalid_argument(std::string("route_prefill: ") + name + " has wrong dtype");
    }
    if (t.layout != RoutePrefillLayout::RowMajor) {
        throw std::invalid_argument(std::string("route_prefill: ") + name + " must have ROW_MAJOR layout");
    }
    if (t.logical_shape != shape || t.padded_shape != t.logical_shape || t.page_size != page_size) {
        throw std::invalid_argument(std::string("route_prefill: ") + name + " has wrong shape or page_size");
    }
}

}  // namespace

RoutePrefillPlan plan_route_prefill(
    std::uint32_t rows, std::uint32_t k, std::uint32_t grid_cores, std::uint64_t l1_budget_bytes, std::uint32_t align) {
    if (rows <= kRoutePrefillTileSide || (rows % kRoutePrefillTileSide) != 0U) {
        throw std::invalid_argument("route_prefill: R must be > 32 and a multiple of 32");
    }
    if (k != kRoutePrefillTopK) {
        throw std::invalid_argument("route_prefill: k must be 8");
    }
    if (grid_cores == 0U) {
        throw std::invalid_argument("route_prefill: grid_cores must be >= 1");
    }
    if (align < 16U || !is_power_of_two(align)) {
        throw std::invalid_argument("route_prefill: align must be a power of two >= 16");
    }

    const std::uint32_t tile_rows = rows / kRoutePrefillTileSide;
    const std::uint32_t num_cores = std::min(grid_cores, tile_rows);
    std::uint32_t num_p2_cores = 1U;
    if (num_cores >= 8U) {
        num_p2_cores = 8U;
    } else if (num_cores >= 4U) {
        num_p2_cores = 4U;
    } else if (num_cores >= 2U) {
        num_p2_cores = 2U;
    }

    const std::uint64_t rows_u64 = rows;
    const std::uint64_t k_u64 = k;
    const std::uint64_t align_u64 = align;

    // Per-core worker CB (cb_worker):
    //   elig (align) + live (align) + smap (round_up(512, align))
    //   + probs (8 * 4096) + picks (32 * 64) + local_rows (32 * 48) + align headroom.
    const std::uint64_t cb_worker_u64 =
        2ULL * align_u64 + round_up_u64(kRoutePrefillSlotMapRowBytes, align_u64) +
        static_cast<std::uint64_t>(kRoutePrefillTileCols) * kRoutePrefillFp32TileBytes +
        static_cast<std::uint64_t>(kRoutePrefillTileSide) * kRoutePrefillPicksBytes +
        static_cast<std::uint64_t>(kRoutePrefillTileSide) * kRoutePrefillRowRecordBytes + align_u64;

    // Merge CB (cb_merge):
    //   rows_buf (round_up(R * 48, align))
    //   + cnt_a + cnt_b + slot_counts + 7 * cnt_peers (10 * round_up(1024, align))
    //   + slot_offsets (round_up(1028, align))
    //   + gather_rows + gather_weights + target_planes (3 * round_up(k * R * 4, align))
    //   + align headroom.
    const std::uint64_t rows_buf_bytes = round_up_u64(rows_u64 * kRoutePrefillRowRecordBytes, align_u64);
    const std::uint64_t counts_bytes =
        10ULL * round_up_u64(static_cast<std::uint64_t>(kRoutePrefillNumExperts) * sizeof(std::uint32_t), align_u64) +
        round_up_u64(static_cast<std::uint64_t>(kRoutePrefillNumExperts + 1U) * sizeof(std::uint32_t), align_u64);
    const std::uint64_t table_bytes = 3ULL * round_up_u64(k_u64 * rows_u64 * sizeof(std::uint32_t), align_u64);
    const std::uint64_t cb_merge_u64 = rows_buf_bytes + counts_bytes + table_bytes + align_u64;
    const std::uint64_t total_l1 = cb_worker_u64 + cb_merge_u64;

    if (cb_worker_u64 > UINT32_MAX || cb_merge_u64 > UINT32_MAX || total_l1 > l1_budget_bytes) {
        throw std::invalid_argument("route_prefill: R exceeds device L1 budget");
    }

    RoutePrefillPlan plan;
    plan.rows = rows;
    plan.tile_rows = tile_rows;
    plan.k = k;
    plan.num_cores = num_cores;
    plan.num_p2_cores = num_p2_cores;
    plan.align = align;
    plan.cb_worker_bytes = static_cast<std::uint32_t>(cb_worker_u64);
    plan.cb_merge_bytes = static_cast<std::uint32_t>(cb_merge_u64);
    plan.total_l1_bytes = total_l1;
    plan.core_tile_ranges.reserve(num_cores);

    const std::uint32_t base = tile_rows / num_cores;
    const std::uint32_t rem = tile_rows % num_cores;
    std::uint32_t cursor = 0U;
    for (std::uint32_t cid = 0U; cid < num_cores; ++cid) {
        const std::uint32_t count = base + (cid < rem ? 1U : 0U);
        plan.core_tile_ranges.emplace_back(cursor, cursor + count);
        cursor += count;
    }

    return plan;
}

std::uint32_t validate_route_prefill_meta(const RoutePrefillMeta& meta, const RoutePrefillConfig& cfg) {
    if (cfg.layer >= kRoutePrefillNumLayers) {
        throw std::invalid_argument("route_prefill: cfg.layer must be in [0, 40]");
    }
    if (cfg.k != kRoutePrefillTopK) {
        throw std::invalid_argument("route_prefill: cfg.k must be 8");
    }

    require_device_dram_interleaved(meta.probs, "probs");
    require_device_dram_interleaved(meta.live_rows, "live_rows");
    require_device_dram_interleaved(meta.slot_map, "slot_map");
    require_device_dram_interleaved(meta.eligibility, "eligibility");
    require_device_dram_interleaved(meta.slot_counts, "slot_counts");
    require_device_dram_interleaved(meta.slot_offsets, "slot_offsets");
    require_device_dram_interleaved(meta.gather_rows, "gather_rows");
    require_device_dram_interleaved(meta.gather_weights, "gather_weights");
    require_device_dram_interleaved(meta.target_planes, "target_planes");
    require_device_dram_interleaved(meta.picks_out, "picks_out");

    // probs: [1, 1, R, 256] FLOAT32 TILE with 32x32 tiles of 16x16 faces, R > 32, R % 32 == 0.
    if (meta.probs.dtype != RoutePrefillDtype::Float32) {
        throw std::invalid_argument("route_prefill: probs must have FLOAT32 dtype");
    }
    if (meta.probs.layout != RoutePrefillLayout::Tile) {
        throw std::invalid_argument("route_prefill: probs must have TILE layout");
    }
    if (meta.probs.tile_h != kRoutePrefillTileSide || meta.probs.tile_w != kRoutePrefillTileSide ||
        meta.probs.face_h != 16U || meta.probs.face_w != 16U || meta.probs.page_size != kRoutePrefillFp32TileBytes) {
        throw std::invalid_argument("route_prefill: probs must use 32x32 FLOAT32 tiles of 16x16 faces");
    }
    const auto& ps = meta.probs.logical_shape;
    if (ps.size() != 4U || ps[0] != 1U || ps[1] != 1U || ps[3] != kRoutePrefillNumExperts ||
        meta.probs.padded_shape != ps) {
        throw std::invalid_argument("route_prefill: probs must have shape [1, 1, R, 256]");
    }
    const std::uint32_t rows = ps[2];
    if (rows <= kRoutePrefillTileSide || (rows % kRoutePrefillTileSide) != 0U) {
        throw std::invalid_argument("route_prefill: probs R must be > 32 and a multiple of 32");
    }

    require_rm_tensor(meta.live_rows, RoutePrefillDtype::Uint32, {1U}, sizeof(std::uint32_t), "live_rows");
    require_rm_tensor(
        meta.slot_map,
        RoutePrefillDtype::Uint16,
        {kRoutePrefillNumLayers, kRoutePrefillNumExperts},
        kRoutePrefillSlotMapRowBytes,
        "slot_map");
    require_rm_tensor(
        meta.eligibility,
        RoutePrefillDtype::Uint32,
        {kRoutePrefillNumLayers},
        kRoutePrefillEligibilityBytes,
        "eligibility");

    const std::uint64_t picks_len_u64 = static_cast<std::uint64_t>(cfg.k) * rows;
    const std::uint64_t picks_bytes_u64 = picks_len_u64 * sizeof(std::uint32_t);
    if (picks_bytes_u64 > UINT32_MAX) {
        throw std::invalid_argument("route_prefill: probs R overflows 32-bit table byte size");
    }
    const std::uint32_t picks_len = static_cast<std::uint32_t>(picks_len_u64);
    const std::uint32_t picks_bytes = static_cast<std::uint32_t>(picks_bytes_u64);
    require_rm_tensor(
        meta.slot_counts,
        RoutePrefillDtype::Uint32,
        {1U, 1U, 1U, kRoutePrefillNumExperts},
        kRoutePrefillNumExperts * static_cast<std::uint32_t>(sizeof(std::uint32_t)),
        "slot_counts");
    require_rm_tensor(
        meta.slot_offsets,
        RoutePrefillDtype::Uint32,
        {1U, 1U, 1U, kRoutePrefillNumExperts + 1U},
        (kRoutePrefillNumExperts + 1U) * static_cast<std::uint32_t>(sizeof(std::uint32_t)),
        "slot_offsets");
    require_rm_tensor(meta.gather_rows, RoutePrefillDtype::Uint32, {1U, 1U, 1U, picks_len}, picks_bytes, "gather_rows");
    require_rm_tensor(
        meta.gather_weights, RoutePrefillDtype::Float32, {1U, 1U, 1U, picks_len}, picks_bytes, "gather_weights");
    require_rm_tensor(
        meta.target_planes, RoutePrefillDtype::Uint32, {1U, 1U, 1U, picks_len}, picks_bytes, "target_planes");
    require_rm_tensor(
        meta.picks_out,
        RoutePrefillDtype::Uint32,
        {kRoutePrefillNumLayers, rows, kRoutePrefillPicksWords},
        kRoutePrefillPicksBytes,
        "picks_out");

    // Outputs must not alias or overlap any input or each other.
    struct NamedMeta {
        const char* name;
        const RoutePrefillTensorMeta* meta;
    };
    const std::array<NamedMeta, 4> inputs = {{
        {"probs", &meta.probs},
        {"live_rows", &meta.live_rows},
        {"slot_map", &meta.slot_map},
        {"eligibility", &meta.eligibility},
    }};
    const std::array<NamedMeta, 6> outputs = {{
        {"slot_counts", &meta.slot_counts},
        {"slot_offsets", &meta.slot_offsets},
        {"gather_rows", &meta.gather_rows},
        {"gather_weights", &meta.gather_weights},
        {"target_planes", &meta.target_planes},
        {"picks_out", &meta.picks_out},
    }};
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        for (const auto& in : inputs) {
            if (meta_buffers_overlap(*outputs[i].meta, *in.meta)) {
                throw std::invalid_argument(
                    std::string("route_prefill: ") + outputs[i].name + " must not alias or overlap " + in.name);
            }
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (meta_buffers_overlap(*outputs[i].meta, *outputs[j].meta)) {
                throw std::invalid_argument(
                    std::string("route_prefill: ") + outputs[i].name + " must not alias or overlap " + outputs[j].name);
            }
        }
    }

    return rows;
}

}  // namespace ttiom::ops::detail
