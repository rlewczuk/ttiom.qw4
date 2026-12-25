// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/expert_shared.hpp"

namespace ttiom::ops {

struct RouteTopkBTable {
    ttnn::Tensor idx;  // [1, 1, 1, G] UINT16 ROW_MAJOR (G in {8, 16, 32, 64, 128}); ascending distinct slots
    ttnn::Tensor
        group_weights;  // [1, G, 32, 1] FLOAT32 TILE; row r weight at (r<16 ? 0 : 512) + (r%16)*16, 0 elsewhere
    bool pad_with_last = false;      // false: 0xFFFF pad (MXFP4); true: repeat last distinct slot (bfp8_slot_matmul)
    bool clear_unused_rows = false;  // true: zero rows [M_live, 32) in group_weights; false: zero [0, m_live_cap) only
};

struct RouteTopkConfig {
    std::uint32_t layer = 0;       // 0..39 Backbone, 40 Drafter (indexes slot_map, eligibility, picks_out)
    std::uint32_t k = 8;           // top-k experts per row (default 8)
    std::uint32_t m_live_cap = 1;  // max live rows in [1, 16]
};

void route_topk(
    const ttnn::Tensor& probs,        // [1, 1, 32, 256] FLOAT32 TILE (Router::probs_ after softmax_in_place)
    const ttnn::Tensor& live_rows,    // [1] UINT32 ROW_MAJOR (StepTables "live_rows")
    const ttnn::Tensor& slot_map,     // [41, 256] UINT16 ROW_MAJOR DRAM (0..39 Backbone, 40 identity; 0xFFFF = Cold)
    const ttnn::Tensor& eligibility,  // [41] UINT32 ROW_MAJOR DRAM (1 = Fast-path Layer, 0 = host-routed no-op)
    const ttnn::Tensor& picks_out,    // [41, m_live_cap, 16] UINT32 ROW_MAJOR DRAM (64 B/layer/row)
    const std::optional<RouteTopkBTable>& b_tables = std::nullopt,
    const RouteTopkConfig& cfg = {},
    const std::optional<ttnn::Tensor>& active_row =
        std::nullopt);  // optional [1] UINT32 RM DRAM row index r in [0, 31] (default 0; m_live_cap == 1 only)

// Disjoint-core concurrent op: runs route_topk on its 1..m_live_cap cores and expert_shared on
// 16 disjoint cores inside a single trace-safe, program-cache-safe ProgramDescriptor.
void route_topk_with_shared(
    const ttnn::Tensor& probs,
    const ttnn::Tensor& live_rows,
    const ttnn::Tensor& slot_map,
    const ttnn::Tensor& eligibility,
    const ttnn::Tensor& picks_out,
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_shared_gate,
    const ttnn::Tensor& w_shared_up,
    const ttnn::Tensor& w_shared_down,
    const ttnn::Tensor& shared_gate,
    const ttnn::Tensor& shared_out,
    const std::optional<RouteTopkBTable>& b_tables = std::nullopt,
    const RouteTopkConfig& route_cfg = {},
    const ExpertSharedConfig& shared_cfg = {},
    const std::optional<ttnn::Tensor>& active_row = std::nullopt,
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt,
    const ExpertSharedScales& shared_scales = {});

}  // namespace ttiom::ops
