// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/row_write.hpp"  // skip_row

namespace ttiom::ops {

// Fused untilize + row-scatter: for each r < R with rows[r] != skip_row and rows[r] + row_offset < T:
// dst row (rows[r] + row_offset) = src row r, untilized from src's TILE format, bit-exact (-0, NaN payloads,
// infinities, and denormals included). Every other byte of dst is unchanged. Enqueued on CQ0; allocates nothing;
// traceable: row_offset is a runtime argument, so calls that differ only in it or in buffer addresses share one
// program, and a trace replays the captured value.
//
// src [1, 1, R, W]: FLOAT32, TILE (32 x 32 tiles of 16 x 16 faces), interleaved, in DRAM; R and W positive multiples
// of 32. dst [1, 1, T, W]: FLOAT32, ROW_MAJOR, interleaved, in DRAM, T >= 1, distinct buffer from src.
// rows [R]: UINT32, ROW_MAJOR, interleaved, in DRAM or L1. The targets of written rows must be distinct; a dst row
// written twice has unspecified content.
void untilize_row_scatter(
    const ttnn::Tensor& src, const ttnn::Tensor& rows, const ttnn::Tensor& dst, std::uint32_t row_offset = 0);

}  // namespace ttiom::ops
