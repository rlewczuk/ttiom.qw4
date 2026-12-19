// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

struct QsaScanConfig {
    bool fp32_scores = false;
    float head_weight = 0.0883883476f;  // 1 / sqrt(128)
};

// Partitioned populated-group QSA indexer score scan over [floor32(kv_start), min(ceil32(kv_len), T))
// into a caller-owned preallocated ROW_MAJOR score buffer `scores_out`.
void qsa_scan(
    const ttnn::Tensor& ix_q,
    const ttnn::Tensor& pooled_keys,
    const ttnn::Tensor& kv_start,
    const ttnn::Tensor& kv_len,
    const ttnn::Tensor& row_kv_len,
    const ttnn::Tensor& scores_out,
    const QsaScanConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt);

}  // namespace ttiom::ops
