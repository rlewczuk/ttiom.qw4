// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "ops/gr_down/plan.hpp"
#include "ops/gr_up_mix/plan.hpp"
#include "ttiom/ops/gr_read.hpp"

namespace ttiom::ops::detail {

struct GrReadPlan {
    GrDownPlan down;
    GrUpMixPlan up;
    std::uint64_t cb_bytes = 0;
};

// Builds and validates a single-tile (R == 32) GrReadPlan on host without opening a device.
GrReadPlan plan_gr_read(
    std::uint32_t k,
    std::uint32_t n_down,
    const DenseStreamDeviceInfo& dev,
    const GrReadConfig& cfg,
    ttnn::DataType w_down_dtype,
    ttnn::DataType w_up_dtype,
    std::optional<ttnn::DataType> mirror_dtype = std::nullopt,
    std::optional<ttnn::Shape> up_scales = std::nullopt);

}  // namespace ttiom::ops::detail
