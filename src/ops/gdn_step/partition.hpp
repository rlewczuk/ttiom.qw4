// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <variant>
#include <vector>

#include "ttiom/ops/gdn_step.hpp"

// The host planning of ttiom::ops::gdn_step. The kernels (kernels/reader.cpp) derive the strips and every core's
// units on the device with the same formulas; these are their host mirror, and the op's sizes.
namespace ttiom::ops::detail {

// Norm layout selector (internal: used by opbench and tests to compare candidate layouts; Default picks the winner).
enum class GdnNormLayout : std::uint32_t {
    Default = 0,
    Owner = 1,
    Single = 2,
    SplitCol = 3,
};

// A work unit: value head `head`'s V strip `strip` (columns strip·w … strip·w + w − 1, w = 128 / strips) of the
// table's part `part`, run over the part's rows in order.
struct GdnUnit {
    std::uint32_t part, head, strip;
};

// The table's parts: its entries up to the first with rows 0 (gdn_step_table's unused entries).
std::uint32_t gdn_parts(std::span<const std::uint32_t> table);

// Strips per value head for a table: the smallest S in {1, 2, 4} <= max_strips with S · Σrows · H_v >= (max rows) ·
// cores, else max_strips (and max_strips for an empty table).
std::uint32_t gdn_strips(
    std::span<const std::uint32_t> table, std::uint32_t value_heads, std::uint32_t cores, std::uint32_t max_strips = 4);

// The units of `core`, in order. Units are ordered (part, head, strip), each weighing its part's rows; with P_u the
// weight before unit u and T the total, unit u is core floor(P_u · cores / T)'s. A core's units are contiguous and
// found per part by integer division.
std::vector<GdnUnit> gdn_units(
    std::span<const std::uint32_t> table,
    std::uint32_t value_heads,
    std::uint32_t cores,
    std::uint32_t core,
    std::uint32_t max_strips = 4);

// The most units of one core for any table: ceil(32 * max_strips * H_v / cores).
std::uint32_t gdn_max_units(std::uint32_t value_heads, std::uint32_t cores, std::uint32_t max_strips = 4);

// Compute grid for gdn_step. For SplitCol (max_strips == 2) with H_v <= 32 on an >= 8x8 device grid, shrinks to a
// contiguous 8x8 (64-core) CoreRange so 1-part decode (64 units) has zero idle cores in dispatch and the barrier.
struct GdnGrid {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    constexpr std::uint32_t cores() const { return x * y; }
    constexpr bool operator==(const GdnGrid&) const = default;
};

GdnGrid gdn_grid(std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t value_heads, std::uint32_t max_strips);

// Internal entry point with explicit norm layout selection (for opbench and layout tests).
void gdn_step_with_layout(
    const ttnn::Tensor& qkv,
    const std::variant<GdnDecay, GdnGates>& gates,
    const ttnn::Tensor& conv_w,
    const ttnn::Tensor& parts,
    const ttnn::Tensor& state,
    const ttnn::Tensor& conv_state,
    const ttnn::Tensor& out,
    int key_heads,
    const std::optional<GdnNorm>& norm,
    GdnNormLayout layout);

}  // namespace ttiom::ops::detail
