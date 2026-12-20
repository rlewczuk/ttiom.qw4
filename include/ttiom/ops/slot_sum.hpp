// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/core_coord.hpp>
#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

// Reduces src [1, S, R, W] FLOAT32 TILE (DRAM interleaved) along dim 1 into preallocated
// out [1, 1, R, W] FLOAT32 TILE (DRAM interleaved, distinct buffer) as:
//   out[r, c] = (((+0.0f + src[0, r, c]) + src[1, r, c]) + ... + src[S-1, r, c])
// in strict ascending slot order with IEEE-754 FP32 round-to-nearest-even arithmetic.
// Enqueued on CQ0 as a single device op; allocates nothing; traceable.
void slot_sum(
    const ttnn::Tensor& src,
    const ttnn::Tensor& out,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids = std::nullopt);

}  // namespace ttiom::ops
