// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

struct RoutePrefillConfig {
    std::uint32_t layer = 0;  // 0..39 Backbone, 40 Drafter (indexes slot_map, eligibility, picks_out)
    std::uint32_t k = 8;      // top-k experts per row (default 8)
};

// Device-resident prefill routing & expert-binning tables (all DRAM INTERLEAVED ROW_MAJOR).
struct RoutePrefillTables {
    ttnn::Tensor slot_counts;     // [1, 1, 1, 256] UINT32: picks assigned to each slot s in [0, 255]
    ttnn::Tensor slot_offsets;    // [1, 1, 1, 257] UINT32: exclusive prefix sum of slot_counts (total = k * M_live)
    ttnn::Tensor gather_rows;     // [1, 1, 1, k * R] UINT32: token row r in [0, M_live), ascending per slot
    ttnn::Tensor gather_weights;  // [1, 1, 1, k * R] FLOAT32: normalized routing weight for each binned pick
    ttnn::Tensor target_planes;   // [1, 1, 1, k * R] UINT32: q * R + r (rank q in ascending slot order per row r)
    // [41, R, 16] UINT32: per-row 64 B route_topk log (packed u16 expert IDs in words 0..3,
    // packed u16 slots in words 4..7, f32 weight bits in words 8..15).
    ttnn::Tensor picks_out;
};

void route_prefill(
    const ttnn::Tensor& probs,        // [1, 1, R, 256] FLOAT32 TILE DRAM INTERLEAVED (after softmax_in_place)
    const ttnn::Tensor& live_rows,    // [1] UINT32 ROW_MAJOR DRAM (M_live in [1, R])
    const ttnn::Tensor& slot_map,     // [41, 256] UINT16 ROW_MAJOR DRAM (expert -> slot; 0xFFFF = Cold)
    const ttnn::Tensor& eligibility,  // [41] UINT32 ROW_MAJOR DRAM (1 = Fast-path Layer, 0 = host-routed no-op)
    const RoutePrefillTables& out,
    const RoutePrefillConfig& cfg = {});

}  // namespace ttiom::ops
