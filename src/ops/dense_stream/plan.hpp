// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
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

// Validates a physical weight shape against a plan's packed layout.
void validate_weight_shape(const DenseStreamPlan& plan, std::uint32_t w_rows, std::uint32_t w_cols);

// Shape-independent config validation shared by dense_stream_supported, plan_dense_stream and dense_stream.
// `wfmt` is validated only for packed paths; pass std::nullopt for the unpacked Chunk fallback.
void validate_dense_stream_config(
    const DenseStreamConfig& cfg, DenseStreamRowMode row_mode, std::optional<WeightFormat> wfmt);

// Converts a flat core list to a CoreRangeSet of single-core ranges.
tt::tt_metal::CoreRangeSet cores_to_range_set(const std::vector<tt::tt_metal::CoreCoord>& cores);

}  // namespace ttiom::ops::detail
