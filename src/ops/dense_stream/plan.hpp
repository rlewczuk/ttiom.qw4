// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <utility>

#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kDenseStreamTile = 32;

// Tile byte sizes for supported formats.
std::uint32_t dense_stream_tile_bytes(ttnn::DataType dt);
std::uint32_t dense_stream_weight_tile_bytes(WeightFormat fmt);
WeightFormat weight_format_from_dtype(ttnn::DataType dt);

// Balanced bank partition for BankLocalNMajor: returns (valid_n, out_tile_base) for bank `b`.
std::pair<std::uint32_t, std::uint32_t> bank_n_range(std::uint32_t nt, std::uint32_t banks, std::uint32_t b);

// Converts a flat core list to a CoreRangeSet of single-core ranges.
tt::tt_metal::CoreRangeSet cores_to_range_set(const std::vector<tt::tt_metal::CoreCoord>& cores);

}  // namespace ttiom::ops::detail
