// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/row_write.hpp"

namespace ttiom::ops {

// FusedBf16 ranks by descending score (lower ID first on ties), except that the enabled
// all-visible shortcut emits ascending IDs without reading scores. DescendingScore always ranks.
enum class QsaTopkOrder : std::uint8_t { AscendingId, DescendingScore, FusedBf16 };

struct QsaTopkConfig {
    QsaTopkOrder order = QsaTopkOrder::AscendingId;
    bool allow_all_visible_shortcut = true;
};

// Exact top-512 MSB-first radix select over per-row score windows with an in-kernel per-row all-visible shortcut.
// Writes selected global group IDs (and ops::skip_row sentinels past min(512, valid_in_window) and on inactive rows)
// directly into preallocated picks_out with zero per-step device allocation. Safe for CQ0 Metal trace replay.
//
// | Tensor          | Shape           | Dtype               | Layout    | Memory                  |
// |-----------------|-----------------|---------------------|-----------|-------------------------|
// | scores          | [1, 1, 32, T]   | BFLOAT16 or FLOAT32 | ROW_MAJOR | DRAM interleaved        |
// | windows         | [32, 2]         | UINT32              | ROW_MAJOR | DRAM interleaved        |
// | picks_out       | [1, 1, 32, 512] | UINT32              | ROW_MAJOR | DRAM interleaved        |
// | live_rows_table | [1] (optional)  | UINT32              | ROW_MAJOR | DRAM interleaved        |
// | stats_out       | [2] (optional)  | UINT32              | ROW_MAJOR | DRAM interleaved        |
void qsa_topk(
    const ttnn::Tensor& scores,
    const ttnn::Tensor& windows,
    const ttnn::Tensor& picks_out,
    const QsaTopkConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt,
    std::optional<ttnn::Tensor> stats_out = std::nullopt);

}  // namespace ttiom::ops
