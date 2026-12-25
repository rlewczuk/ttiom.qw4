// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <ttnn/types.hpp>

#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/gdn_proj.hpp"

namespace ttiom::ops::detail {

using ttiom::ops::GdnProjWeightLayout;

enum class GdnProjGroup : std::uint8_t {
    Stream,
    Control,
};

struct GdnProjBlockSpec {
    std::uint32_t w_k_tiles = 0;
    std::uint32_t w_n_tiles = 0;
    std::uint32_t shard_n_tiles = 0;  // DsKMajor: Nbt; BankLocalNMajor: nt_per_bank; Interleaved: 0
    std::uint32_t first_col = 0;
    std::uint32_t cols = 0;
    std::uint32_t in0_block_w = 0;  // 0 = auto
    GdnProjWeightLayout w_layout = GdnProjWeightLayout::DsKMajor;
    ttnn::DataType w_dtype = ttnn::DataType::BFLOAT16;
    ttnn::DataType out_dtype = ttnn::DataType::BFLOAT16;
    tt::tt_metal::BufferType out_buffer_type = tt::tt_metal::BufferType::DRAM;
    std::optional<WeightFormat> weight_format = std::nullopt;
    bool has_scales = false;
    std::uint64_t scale_bytes = 0;
    std::optional<tt::tt_metal::MathFidelity> fidelity = std::nullopt;
};

struct GdnProjCoreStrip {
    std::uint32_t block_idx = 0;
    std::uint32_t bank_id = 0;        // DsKMajor / BankLocalNMajor DRAM bank
    std::uint32_t col_start = 0;      // local bank col (DsKMajor/BankLocalNMajor) or global weight col (Interleaved)
    std::uint32_t col_count = 0;      // number of output tile columns owned by this core for this block
    std::uint32_t out_tile_base = 0;  // first output tile index in `out`
    std::uint32_t k_start = 0;        // starting K tile index (cyclic shift for Exact DsKMajor match)
};

struct GdnProjPlannedBlock {
    GdnProjGroup group = GdnProjGroup::Stream;
    GdnProjWeightLayout w_layout = GdnProjWeightLayout::DsKMajor;
    WeightFormat weight_format = WeightFormat::Bf16;
    ttnn::DataType w_dtype = ttnn::DataType::BFLOAT16;
    ttnn::DataType out_dtype = ttnn::DataType::BFLOAT16;
    tt::tt_metal::BufferType out_buffer_type = tt::tt_metal::BufferType::DRAM;
    std::uint32_t w_n_tiles = 0;
    std::uint32_t shard_n_tiles = 0;
    std::uint32_t first_col = 0;
    std::uint32_t cols = 0;
    std::uint32_t in0_block_w = 0;  // effective K blocking
    std::uint32_t ctrl_chunk_tiles = 0;
    std::uint32_t ctrl_core_idx = 0;
};

struct GdnProjPlan {
    std::uint32_t k = 0;
    std::uint32_t kt = 0;
    std::uint32_t banks = 0;
    std::uint32_t m_live = 32;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    tt::tt_metal::MathFidelity stream_fidelity = tt::tt_metal::MathFidelity::HiFi4;
    tt::tt_metal::MathFidelity ctrl_fidelity = tt::tt_metal::MathFidelity::HiFi4;

    std::uint32_t ds_pass_w = 8;
    std::uint32_t ds_blk_k = 4;
    std::uint32_t nm_blk_k = 32;
    std::uint32_t ring_depth = 3;
    std::uint32_t stream_weight_tiles = 0;
    std::uint32_t stream_output_tiles = 0;
    std::uint32_t ctrl_blk_k = 4;
    std::uint32_t ctrl_weight_tiles = 0;
    static constexpr unsigned ctrl_output_tiles = 4;

    bool stream_has_bf16_w = false;
    bool stream_has_q8 = false;
    bool stream_has_bfp8_w = false;
    bool stream_has_bfp4_w = false;
    bool stream_has_bf16_out = false;
    bool stream_has_fp32_out = false;

    bool ctrl_has_bf16_w = false;
    bool ctrl_has_bfp8_w = false;
    bool ctrl_has_bfp4_w = false;
    bool ctrl_has_bf16_out = false;
    bool ctrl_has_fp32_out = false;

    std::uint64_t stream_cb_bytes = 0;
    std::uint64_t ctrl_cb_bytes = 0;

    std::vector<GdnProjPlannedBlock> blocks;
    std::vector<tt::tt_metal::CoreCoord> ctrl_cores;
    std::vector<tt::tt_metal::CoreCoord> stream_cores;
    std::vector<tt::tt_metal::CoreCoord> all_cores;  // ctrl_cores followed by stream_cores

    // Indexed by all_cores index [0, all_cores.size()).
    std::vector<std::vector<GdnProjCoreStrip>> core_strips;
};

struct InterleavedBufferSpan {
    tt::tt_metal::BufferType buffer_type = tt::tt_metal::BufferType::DRAM;
    std::uint64_t address = 0;
    std::uint64_t pages = 0;
    std::uint64_t aligned_page_size = 0;
    std::uint32_t num_banks = 1;
};

// Returns true iff two interleaved buffer spans overlap in per-bank byte range on the same BufferType.
bool interleaved_spans_overlap(const InterleavedBufferSpan& a, const InterleavedBufferSpan& b);

// Builds and validates a GdnProjPlan on host without opening a device.
GdnProjPlan plan_gdn_proj(
    std::uint32_t k,
    std::span<const GdnProjBlockSpec> blocks,
    const DenseStreamDeviceInfo& dev,
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4,
    std::uint32_t m_live = 32);

}  // namespace ttiom::ops::detail
