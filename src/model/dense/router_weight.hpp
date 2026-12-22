// SPDX-License-Identifier: Apache-2.0

// Load-time [2048, 288] router weight for ttiom::ops::router_proj: merges the router weight's 8 N-tile columns
// ([2048, 256] TILE) and the Shared Expert gate's padded 1-column tile ([2048, 1] TILE) from raw tile bytes and packs
// the [64, 9] tile grid in place. Supports BF16 and BFP8_b; no decode or re-encode.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/router_proj.hpp"

namespace ttiom::models::qwen4 {

// Pure host: merges router_tiles ([kt, 8] row-major tiles) and gate_tiles ([kt, 1] padded tile per k-tile) into the
// logical [kt, nt=9] tile grid and packs it in place for router_proj (pack_router_proj_weight_inplace). Validates
// dtype (BF16 or BFP8_b), plan dimensions and byte sizes; std::invalid_argument otherwise.
std::vector<std::byte> merge_router_weight_tile_bytes(
    std::span<const std::byte> router_tiles,
    std::span<const std::byte> gate_tiles,
    ttnn::DataType dtype,
    const ttiom::ops::RouterProjPlan& plan);

// Extracts the raw TILE bytes of a layer's router weight and Shared Expert gate weight (BF16 or BFP8_b, TILE,
// DRAM INTERLEAVED, matching dtype), merges and packs them, and uploads a [1, 1, 288, 2048] TILE tensor in
// router_proj_weight_memory_config. std::invalid_argument on any unsupported tensor spec.
ttnn::Tensor build_router_proj_weight(
    ttnn::MeshDevice& device,
    const ttnn::Tensor& router_w,
    const ttnn::Tensor& gate_w,
    const ttiom::ops::RouterProjPlan& plan);

}  // namespace ttiom::models::qwen4
