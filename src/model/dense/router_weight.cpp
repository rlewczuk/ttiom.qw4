// SPDX-License-Identifier: Apache-2.0

#include "model/dense/router_weight.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/host_buffer/functions.hpp>

#include "ttiom/ops/router_proj.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::uint32_t kRouterNTiles = ttiom::ops::kRouterProjExperts / ttiom::ops::kRouterProjTile;
constexpr std::uint32_t kRouterNTilesMerged = ttiom::ops::kRouterProjN / ttiom::ops::kRouterProjTile;

ttiom::ops::WeightFormat weight_format_for(ttnn::DataType dtype) {
    switch (dtype) {
        case ttnn::DataType::BFLOAT16: return ttiom::ops::WeightFormat::Bf16;
        case ttnn::DataType::BFLOAT8_B: return ttiom::ops::WeightFormat::Bfp8B;
        default: throw std::invalid_argument("router_weight: dtype must be BFLOAT16 or BFLOAT8_B");
    }
}

std::uint32_t tile_bytes_for(ttnn::DataType dtype) {
    return static_cast<std::uint32_t>(ttiom::ops::router_proj_weight_tile_bytes(weight_format_for(dtype)));
}

void validate_plan(const ttiom::ops::RouterProjPlan& plan, ttnn::DataType dtype, std::uint32_t tile_bytes) {
    if (plan.k != ttiom::ops::kRouterProjK || plan.n != ttiom::ops::kRouterProjN ||
        plan.kt != ttiom::ops::kRouterProjK / ttiom::ops::kRouterProjTile || plan.kt == 0U ||
        plan.nt != kRouterNTilesMerged) {
        throw std::invalid_argument("router_weight: plan is not the [2048, 288] router projection plan");
    }
    if (plan.weight_format != weight_format_for(dtype) ||
        tile_bytes != ttiom::ops::router_proj_weight_tile_bytes(plan.weight_format)) {
        throw std::invalid_argument("router_weight: plan weight format does not match dtype");
    }
}

std::vector<std::byte> extract_raw_tile_bytes(const ttnn::Tensor& w, std::size_t expected_bytes, const char* name) {
    const ttnn::Tensor cpu = w.cpu();
    std::vector<std::byte> out;
    if (w.dtype() == ttnn::DataType::BFLOAT16) {
        const auto span = tt::tt_metal::host_buffer::get_as<bfloat16>(cpu);
        const auto bytes = std::as_bytes(span);
        out.assign(bytes.begin(), bytes.end());
    } else {
        const auto span = tt::tt_metal::host_buffer::get_as<std::uint32_t>(cpu);
        const auto bytes = std::as_bytes(span);
        out.assign(bytes.begin(), bytes.end());
    }
    if (out.size() != expected_bytes) {
        throw std::invalid_argument(
            std::string("router_weight: ") + name + " has " + std::to_string(out.size()) + " padded tile bytes, need " +
            std::to_string(expected_bytes));
    }
    return out;
}

bool is_dram_interleaved(const ttnn::Tensor& t) {
    const auto& mc = t.memory_config();
    return !mc.is_sharded() && mc.buffer_type() == tt::tt_metal::BufferType::DRAM &&
           mc.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
}

ttnn::Tensor upload_raw_tile_bytes(
    ttnn::MeshDevice& device, std::vector<std::byte> raw, ttnn::DataType dtype, const tt::tt_metal::MemoryConfig& mc) {
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, ttiom::ops::kRouterProjN, ttiom::ops::kRouterProjK}),
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
    if (dtype == ttnn::DataType::BFLOAT16) {
        std::vector<bfloat16> typed(raw.size() / sizeof(bfloat16));
        std::memcpy(typed.data(), raw.data(), raw.size());
        return ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(typed)), spec).to_device(&device, mc);
    }
    std::vector<std::uint32_t> typed(raw.size() / sizeof(std::uint32_t));
    std::memcpy(typed.data(), raw.data(), raw.size());
    return ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(typed)), spec).to_device(&device, mc);
}

}  // namespace

std::vector<std::byte> merge_router_weight_tile_bytes(
    std::span<const std::byte> router_tiles,
    std::span<const std::byte> gate_tiles,
    ttnn::DataType dtype,
    const ttiom::ops::RouterProjPlan& plan) {
    const std::uint32_t tile_bytes = tile_bytes_for(dtype);
    validate_plan(plan, dtype, tile_bytes);
    const std::size_t kt = plan.kt;
    const std::size_t tb = tile_bytes;
    if (router_tiles.size() != kt * kRouterNTiles * tb) {
        throw std::invalid_argument(
            "router_weight: router tiles have " + std::to_string(router_tiles.size()) + " bytes, need " +
            std::to_string(kt * kRouterNTiles * tb));
    }
    if (gate_tiles.size() != kt * tb) {
        throw std::invalid_argument(
            "router_weight: shared gate tiles have " + std::to_string(gate_tiles.size()) + " bytes, need " +
            std::to_string(kt * tb));
    }
    std::vector<std::byte> merged(kt * kRouterNTilesMerged * tb);
    for (std::size_t k = 0; k < kt; ++k) {
        const auto src = router_tiles.begin() + static_cast<std::ptrdiff_t>(k * kRouterNTiles * tb);
        const auto dst = merged.begin() + static_cast<std::ptrdiff_t>(k * kRouterNTilesMerged * tb);
        std::copy_n(src, kRouterNTiles * tb, dst);
        const auto gate_src = gate_tiles.begin() + static_cast<std::ptrdiff_t>(k * tb);
        std::copy_n(gate_src, tb, dst + static_cast<std::ptrdiff_t>(kRouterNTiles * tb));
    }
    ttiom::ops::pack_router_proj_weight_inplace(merged, tb, plan);
    return merged;
}

ttnn::Tensor build_router_proj_weight(
    ttnn::MeshDevice& device,
    const ttnn::Tensor& router_w,
    const ttnn::Tensor& gate_w,
    const ttiom::ops::RouterProjPlan& plan) {
    if (router_w.device() == nullptr || gate_w.device() == nullptr || router_w.device() != gate_w.device()) {
        throw std::invalid_argument("router_weight: router and shared gate weights must be on the same device");
    }
    if (router_w.layout() != ttnn::Layout::TILE || gate_w.layout() != ttnn::Layout::TILE) {
        throw std::invalid_argument("router_weight: router and shared gate weights must have TILE layout");
    }
    if (!is_dram_interleaved(router_w) || !is_dram_interleaved(gate_w)) {
        throw std::invalid_argument("router_weight: router and shared gate weights must be DRAM interleaved");
    }
    if (router_w.dtype() != gate_w.dtype()) {
        throw std::invalid_argument("router_weight: router and shared gate dtypes differ");
    }
    const ttnn::DataType dtype = router_w.dtype();
    if (dtype != ttnn::DataType::BFLOAT16 && dtype != ttnn::DataType::BFLOAT8_B) {
        throw std::invalid_argument("router_weight: weight dtype must be BFLOAT16 or BFLOAT8_B");
    }
    const auto& rs = router_w.logical_shape();
    const auto& gs = gate_w.logical_shape();
    if (rs.rank() < 2 || rs[-2] != ttiom::ops::kRouterProjK || rs[-1] != ttiom::ops::kRouterProjExperts) {
        throw std::invalid_argument("router_weight: router weight must be [2048, 256]");
    }
    if (gs.rank() < 2 || gs[-2] != ttiom::ops::kRouterProjK || gs[-1] != 1U) {
        throw std::invalid_argument("router_weight: shared gate weight must be [2048, 1]");
    }
    const std::uint32_t tile_bytes = tile_bytes_for(dtype);
    validate_plan(plan, dtype, tile_bytes);
    const std::size_t kt = plan.kt;
    std::vector<std::byte> router_raw =
        extract_raw_tile_bytes(router_w, kt * kRouterNTiles * tile_bytes, "router weight");
    std::vector<std::byte> gate_raw = extract_raw_tile_bytes(gate_w, kt * tile_bytes, "shared gate weight");
    std::vector<std::byte> packed = merge_router_weight_tile_bytes(router_raw, gate_raw, dtype, plan);
    const tt::tt_metal::MemoryConfig w_mc = ttiom::ops::router_proj_weight_memory_config(plan, device);
    return upload_raw_tile_bytes(device, std::move(packed), dtype, w_mc);
}

}  // namespace ttiom::models::qwen4
