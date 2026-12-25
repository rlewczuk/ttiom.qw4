// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/expert_shared.hpp"

namespace ttiom::ops::detail {

// Validates all expert_shared tensor and config arguments, returning the validated ExpertSharedPlan.
// Throws std::invalid_argument on any contract violation.
ExpertSharedPlan validate_expert_shared_args(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_gate,
    const ttnn::Tensor& w_up,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& shared_gate,
    const ttnn::Tensor& out,
    const ExpertSharedConfig& cfg,
    const std::optional<ttnn::Tensor>& live_rows_table,
    const std::optional<std::vector<tt::tt_metal::CoreCoord>>& override_cores,
    const ExpertSharedScales& scales);

}  // namespace ttiom::ops::detail
