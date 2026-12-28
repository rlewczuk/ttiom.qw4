// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/compute_config.hpp"
#include "dense/dram_sharded.hpp"
#include "dense/tensor_helpers.hpp"
#include "device_fixture.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ops/gdn_proj/plan.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/gdn_proj.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "q8_reference.hpp"

using namespace ttiom::ops;
using namespace ttiom::ops::detail;
using tt::tt_metal::BufferType;
using tt::tt_metal::HostBuffer;
using tt::tt_metal::Layout;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;
using ttnn::Tensor;

namespace {
// Preserve the original x86-64 GdnProjBlock stride for callers passing a span.
static_assert(sizeof(GdnProjBlock) == 48);

DenseStreamDeviceInfo p150a_device() {
    DenseStreamDeviceInfo info;
    info.banks = 8;
    info.grid_x = 11;
    info.grid_y = 10;
    info.l1_available_bytes = 1350ULL << 10;
    info.optimal_dram_workers = {
        {0, 0},
        {0, 2},
        {0, 4},
        {0, 6},
        {10, 1},
        {10, 3},
        {10, 5},
        {10, 7},
    };
    return info;
}

std::vector<GdnProjBlockSpec> qwen_gdn_blocks() {
    return {
        GdnProjBlockSpec{
            .w_k_tiles = 64,
            .w_n_tiles = 256,
            .shard_n_tiles = 32,
            .first_col = 0,
            .cols = 256,
            .in0_block_w = 0,
            .w_layout = GdnProjWeightLayout::DsKMajor,
            .w_dtype = DataType::BFLOAT16,
            .out_dtype = DataType::BFLOAT16,
            .out_buffer_type = BufferType::DRAM},
        GdnProjBlockSpec{
            .w_k_tiles = 64,
            .w_n_tiles = 128,
            .shard_n_tiles = 16,
            .first_col = 0,
            .cols = 128,
            .in0_block_w = 0,
            .w_layout = GdnProjWeightLayout::DsKMajor,
            .w_dtype = DataType::BFLOAT16,
            .out_dtype = DataType::BFLOAT16,
            .out_buffer_type = BufferType::DRAM},
        GdnProjBlockSpec{
            .w_k_tiles = 64,
            .w_n_tiles = 9,
            .shard_n_tiles = 0,
            .first_col = 0,
            .cols = 1,
            .in0_block_w = 0,
            .w_layout = GdnProjWeightLayout::Interleaved,
            .w_dtype = DataType::BFLOAT16,
            .out_dtype = DataType::FLOAT32,
            .out_buffer_type = BufferType::DRAM},
        GdnProjBlockSpec{
            .w_k_tiles = 64,
            .w_n_tiles = 9,
            .shard_n_tiles = 0,
            .first_col = 8,
            .cols = 1,
            .in0_block_w = 0,
            .w_layout = GdnProjWeightLayout::Interleaved,
            .w_dtype = DataType::BFLOAT16,
            .out_dtype = DataType::FLOAT32,
            .out_buffer_type = BufferType::DRAM},
    };
}

std::vector<bfloat16> make_random_bf16(std::size_t n, std::uint32_t seed, float scale = 0.25F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, scale);
    std::vector<bfloat16> v(n);
    for (bfloat16& x : v) {
        x = bfloat16(dist(rng));
    }
    return v;
}

Tensor upload_bf16_tile(
    ttnn::MeshDevice& dev,
    const std::vector<bfloat16>& vals,
    const ttnn::Shape& shape,
    const MemoryConfig& mc = MemoryConfig{}) {
    const TensorSpec spec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig{}));
    Tensor t = Tensor::from_vector(vals, spec, &dev);
    if (mc != MemoryConfig{}) {
        t = ttnn::to_memory_config(t, mc);
    }
    return t;
}

std::vector<std::byte> raw_q8(unsigned k, unsigned n, unsigned seed) {
    std::vector<std::byte> raw(n * (k / 32) * 34);
    std::mt19937 rng(seed);
    for (unsigned b = 0; b < n * (k / 32); ++b) {
        auto* p = raw.data() + 34 * b;
        // Entire lanes use zeros or signed subnormals, so flushing them exceeds the bound.
        const unsigned lane = b / (k / 32) % 32;
        const unsigned d = lane == 0 ? 0 : lane == 1 ? 0x8001 : 0x1800 + rng() % 2048;
        p[0] = std::byte(d & 255);
        p[1] = std::byte(d >> 8);
        for (unsigned j = 0; j < 32; ++j) {
            p[j + 2] = std::byte((rng() % 255 + 129) & 255);
        }
    }
    return raw;
}

struct DeviceQ8Weight {
    Tensor code;
    Tensor scale;
};

DeviceQ8Weight make_device_weight(
    ttnn::MeshDevice& dev,
    std::span<const std::byte> raw,
    std::uint32_t k,
    std::uint32_t n,
    const Q8CodeMatmulConfig& cfg = {}) {
    const Q8CodeMatmulPlan plan = plan_q8_code_matmul(k, n, dense_stream_device_info(dev), cfg);
    const Q8CodeGeometry& geom = plan.geometry;
    std::vector<std::byte> code_h(geom.padded_code_bytes);
    std::vector<std::byte> scale_h(geom.padded_scale_bytes);
    const auto err = pack_q8_0_bank_local(raw, k, n, geom.banks, code_h, scale_h);
    if (err.has_value()) {
        throw std::runtime_error("test weight pack failed: " + std::to_string(static_cast<int>(*err)));
    }
    const MemoryConfig w_mc = q8_code_weight_memory_config(plan, dev);
    std::vector<std::uint32_t> code_words(code_h.size() / 4U);
    std::memcpy(code_words.data(), code_h.data(), code_h.size());
    const TensorSpec code_spec(
        ttnn::Shape({1, 1, geom.nt_per_bank * 32U, geom.banks * k}),
        TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), w_mc));
    Tensor code = Tensor(HostBuffer(std::move(code_words)), code_spec).to_device(&dev, w_mc);

    const MemoryConfig s_mc = q8_code_scale_memory_config(plan, dev);
    std::vector<std::uint16_t> scale_words(scale_h.size() / 2U);
    std::memcpy(scale_words.data(), scale_h.data(), scale_h.size());
    const TensorSpec scale_spec(
        ttnn::Shape({1, 1, geom.nt_per_bank, geom.banks * geom.kt * 32U}),
        TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), s_mc));
    Tensor scale = Tensor(HostBuffer(std::move(scale_words)), scale_spec).to_device(&dev, s_mc);
    return DeviceQ8Weight{std::move(code), std::move(scale)};
}

Tensor convert_weight(const Tensor& w_bf16_interleaved, DataType dt, const MemoryConfig& mc) {
    Tensor t = (dt == DataType::BFLOAT16) ? w_bf16_interleaved : ttnn::typecast(w_bf16_interleaved, dt);
    if (mc != MemoryConfig{}) {
        t = ttnn::to_memory_config(t, mc);
    }
    return t;
}

std::vector<float> read_rm_fp32(const Tensor& t) {
    return ttnn::to_layout(ttnn::typecast(t, DataType::FLOAT32), Layout::ROW_MAJOR).to_vector<float>();
}

std::vector<std::uint16_t> read_rm_bf16_bits(const Tensor& t) {
    const auto vals = ttnn::to_layout(t, Layout::ROW_MAJOR).to_vector<bfloat16>();
    std::vector<std::uint16_t> bits(vals.size());
    std::memcpy(bits.data(), vals.data(), vals.size() * sizeof(std::uint16_t));
    return bits;
}

std::vector<std::uint32_t> read_rm_fp32_bits(const Tensor& t) {
    const auto vals = ttnn::to_layout(t, Layout::ROW_MAJOR).to_vector<float>();
    std::vector<std::uint32_t> bits(vals.size());
    std::memcpy(bits.data(), vals.data(), vals.size() * sizeof(std::uint32_t));
    return bits;
}

template <typename T>
std::size_t count_diff_bits(const std::vector<T>& a, const std::vector<T>& b) {
    REQUIRE(a.size() == b.size());
    std::size_t diffs = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            ++diffs;
        }
    }
    return diffs;
}

double rel_l2(const std::vector<float>& got, const std::vector<double>& ref, std::uint32_t rows, std::uint32_t cols) {
    double num = 0.0;
    double den = 0.0;
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t c = 0; c < cols; ++c) {
            const std::size_t idx = std::size_t{r} * cols + c;
            const double d = static_cast<double>(got[idx]) - ref[idx];
            num += d * d;
            den += ref[idx] * ref[idx];
        }
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

std::vector<double> host_matmul_fp64(
    const std::vector<bfloat16>& x,
    const std::vector<bfloat16>& w,
    std::uint32_t rows,
    std::uint32_t k,
    std::uint32_t n) {
    std::vector<double> out(std::size_t{rows} * n, 0.0);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t j = 0; j < k; ++j) {
            const double xv = static_cast<double>(static_cast<float>(x[std::size_t{r} * k + j]));
            const bfloat16* wrow = w.data() + std::size_t{j} * n;
            double* orow = out.data() + std::size_t{r} * n;
            for (std::uint32_t c = 0; c < n; ++c) {
                orow[c] += xv * static_cast<double>(static_cast<float>(wrow[c]));
            }
        }
    }
    return out;
}

std::vector<double> host_matmul_fp64_f32w(
    const std::vector<bfloat16>& x, const std::vector<float>& w, std::uint32_t rows, std::uint32_t k, std::uint32_t n) {
    std::vector<double> out(std::size_t{rows} * n, 0.0);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t j = 0; j < k; ++j) {
            const double xv = static_cast<double>(static_cast<float>(x[std::size_t{r} * k + j]));
            const float* wrow = w.data() + std::size_t{j} * n;
            double* orow = out.data() + std::size_t{r} * n;
            for (std::uint32_t c = 0; c < n; ++c) {
                orow[c] += xv * static_cast<double>(wrow[c]);
            }
        }
    }
    return out;
}

std::vector<std::byte> extract_raw_tile_bytes(const Tensor& dev_tile_tensor) {
    const Tensor cpu_t = dev_tile_tensor.cpu();
    if (dev_tile_tensor.dtype() == DataType::BFLOAT16) {
        const auto span = tt::tt_metal::host_buffer::get_as<bfloat16>(cpu_t);
        const auto bytes = std::as_bytes(span);
        return std::vector<std::byte>(bytes.begin(), bytes.end());
    }
    const auto span = tt::tt_metal::host_buffer::get_as<std::uint32_t>(cpu_t);
    const auto bytes = std::as_bytes(span);
    return std::vector<std::byte>(bytes.begin(), bytes.end());
}

Tensor upload_raw_tile_bytes(
    ttnn::MeshDevice& dev,
    std::vector<std::byte> raw_bytes,
    const ttnn::Shape& shape,
    DataType dt,
    const MemoryConfig& mc) {
    const TensorSpec spec(shape, TensorLayout(dt, PageConfig(Layout::TILE), mc));
    if (dt == DataType::BFLOAT16) {
        std::vector<bfloat16> typed(raw_bytes.size() / sizeof(bfloat16));
        std::memcpy(typed.data(), raw_bytes.data(), raw_bytes.size());
        return Tensor(HostBuffer(std::move(typed)), spec).to_device(&dev, mc);
    }
    std::vector<std::uint32_t> typed(raw_bytes.size() / sizeof(std::uint32_t));
    std::memcpy(typed.data(), raw_bytes.data(), raw_bytes.size());
    return Tensor(HostBuffer(std::move(typed)), spec).to_device(&dev, mc);
}

Tensor pack_device_weight_nmajor(ttnn::MeshDevice& dev, const Tensor& w_interleaved, const DenseStreamPlan& plan) {
    const std::size_t tile_bytes = detail::dense_stream_tile_bytes(w_interleaved.dtype());
    std::vector<std::byte> raw = extract_raw_tile_bytes(w_interleaved);
    const std::size_t target_tiles = std::size_t{plan.kt} * plan.banks * plan.nt_per_bank;
    raw.resize(target_tiles * tile_bytes, std::byte{0});
    pack_bank_local_nmajor_inplace(raw, tile_bytes, plan.kt, plan.nt, plan.banks);
    return upload_raw_tile_bytes(
        dev,
        std::move(raw),
        ttnn::Shape({1, 1, plan.nt_per_bank * 32U, plan.banks * plan.k}),
        w_interleaved.dtype(),
        weight_memory_config(plan, dev));
}

// Producer and consumer follow the same sequence of contiguous transactions.
void advance_ring(unsigned& cursor, unsigned pages, unsigned capacity) {
    REQUIRE(cursor + pages <= capacity);
    cursor += pages;
    if (cursor == capacity) {
        cursor = 0;
    }
}

void check_stream_rings(const GdnProjPlan& p) {
    for (const auto& strips : p.core_strips) {
        std::map<DataType, unsigned> weights, outputs;
        for (const auto& s : strips) {
            const auto& b = p.blocks[s.block_idx];
            if (b.group == GdnProjGroup::Control) {
                continue;
            }
            const bool nm = b.w_layout == GdnProjWeightLayout::BankLocalNMajor;
            const unsigned pass = nm ? 1 : p.ds_pass_w;
            const unsigned chunk = nm ? p.nm_blk_k : p.ds_blk_k;
            REQUIRE(p.kt % chunk == 0);
            for (unsigned col = 0; col < s.col_count; col += pass) {
                const auto width = std::min(pass, s.col_count - col);
                for (unsigned k = 0; k < p.kt; k += chunk) {
                    advance_ring(weights[b.w_dtype], chunk * width, p.stream_weight_tiles);
                }
                advance_ring(outputs[b.out_dtype], width, p.stream_output_tiles);
            }
        }
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plain stream and control budgets account for every active ring") {
        auto dev = p150a_device();
        auto blocks = qwen_gdn_blocks();
        blocks[1].out_dtype = DataType::FLOAT32;
        blocks[1].w_dtype = DataType::BFLOAT8_B;
        blocks[2].cols = 3;
        blocks[3].out_dtype = DataType::BFLOAT16;
        blocks[3].w_dtype = DataType::BFLOAT4_B;
        constexpr unsigned input = 64 * 2048;
        constexpr unsigned control = input + 32 * (2048 + 576) + 4 * (4096 + 2048 + 4096);
        constexpr unsigned outputs = 16 * (2048 + 4096);
        constexpr unsigned normal = input + outputs + 96 * (2048 + 1088);
        constexpr unsigned reduced = input + outputs + 32 * (2048 + 1088);
        const auto p = plan_gdn_proj(2048, blocks, dev);
        CHECK(p.ctrl_cb_bytes == control);
        CHECK(p.stream_cb_bytes == normal);
        dev.l1_available_bytes = normal - 1;
        const auto small = plan_gdn_proj(2048, blocks, dev);
        CHECK(small.ctrl_cb_bytes == control);
        CHECK(small.stream_cb_bytes == reduced);
        CHECK(small.ring_depth == 2);
        CHECK(small.stream_weight_tiles == 32);
        CHECK(small.stream_output_tiles == 16);
        check_stream_rings(small);
        dev.l1_available_bytes = reduced - 1;
        CHECK_THROWS_AS(plan_gdn_proj(2048, blocks, dev), std::invalid_argument);
        blocks.erase(blocks.begin(), blocks.begin() + 2);
        dev.l1_available_bytes = control - 1;
        CHECK_THROWS_AS(plan_gdn_proj(2048, blocks, dev), std::invalid_argument);
    }

    TEST_CASE("plain stream strips keep weight and output transactions within shared rings") {
        using enum GdnProjWeightLayout;
        std::vector<GdnProjBlockSpec> blocks;
        SUBCASE("five interleaved columns per worker") {
            blocks = {{.w_k_tiles = 64, .w_n_tiles = 80, .cols = 80, .w_layout = Interleaved}};
        }
        SUBCASE("five bank-local columns at odd K tile count") {
            blocks = {{.w_k_tiles = 15, .w_n_tiles = 80, .shard_n_tiles = 10, .cols = 80, .w_layout = BankLocalNMajor}};
        }
        SUBCASE("fifteen bank-local columns followed by eight interleaved columns") {
            blocks = {
                {.w_k_tiles = 64, .w_n_tiles = 240, .shard_n_tiles = 30, .cols = 240, .w_layout = BankLocalNMajor},
                {.w_k_tiles = 64, .w_n_tiles = 128, .cols = 128, .w_layout = Interleaved}};
        }
        SUBCASE("uneven sharded slices sharing weights across output formats") {
            blocks = {
                {.w_k_tiles = 15,
                 .w_n_tiles = 256,
                 .shard_n_tiles = 32,
                 .first_col = 3,
                 .cols = 252,
                 .w_layout = DsKMajor},
                {.w_k_tiles = 15,
                 .w_n_tiles = 256,
                 .shard_n_tiles = 32,
                 .cols = 256,
                 .w_layout = DsKMajor,
                 .out_dtype = DataType::FLOAT32}};
        }
        REQUIRE(!blocks.empty());
        const auto p = plan_gdn_proj(blocks.front().w_k_tiles * 32, blocks, p150a_device());
        REQUIRE(p.stream_cores.size() == 16);
        check_stream_rings(p);
        auto dev = p150a_device();
        dev.l1_available_bytes = p.stream_cb_bytes - 1;
        const auto small = plan_gdn_proj(p.k, blocks, dev);
        CHECK(small.ring_depth == 2);
        check_stream_rings(small);
        dev.l1_available_bytes = small.stream_cb_bytes - 1;
        CHECK_THROWS_AS(plan_gdn_proj(p.k, blocks, dev), std::invalid_argument);
    }

    TEST_CASE("control weights fit contiguous transactions for widths one through four") {
        std::vector<GdnProjBlockSpec> blocks;
        for (unsigned cols = 1; cols <= 4; ++cols) {
            blocks.push_back(
                {.w_k_tiles = 64, .w_n_tiles = cols, .cols = cols, .w_layout = GdnProjWeightLayout::Interleaved});
        }
        const auto p = plan_gdn_proj(2048, blocks, p150a_device());
        REQUIRE(p.ctrl_cores.size() == 4);
        for (const auto& strips : p.core_strips) {
            REQUIRE(strips.size() == 1);
            const auto& s = strips.front();
            const unsigned payload = p.ctrl_blk_k * s.col_count;
            const unsigned pages = p.blocks[s.block_idx].ctrl_chunk_tiles;
            CHECK(s.col_count <= p.ctrl_output_tiles);
            CHECK(pages >= payload);
            unsigned cursor = 0;
            for (unsigned k = 0; k < p.kt; k += p.ctrl_blk_k) {
                advance_ring(cursor, pages, p.ctrl_weight_tiles);
            }
        }
    }

    TEST_CASE("plan_gdn_proj assigns disjoint control and stream cores and exact k_start") {
        const auto dev = p150a_device();
        const auto blocks = qwen_gdn_blocks();
        const GdnProjPlan plan = plan_gdn_proj(2048, blocks, dev);

        REQUIRE(plan.ctrl_cores.size() == 2);
        REQUIRE(plan.stream_cores.size() == 16);
        REQUIRE(plan.all_cores.size() == 18);
        CHECK(plan.ds_pass_w == 8);
        CHECK(plan.ds_blk_k == 4);
        CHECK(plan.ring_depth == 3);
        check_stream_rings(plan);

        std::set<std::pair<std::size_t, std::size_t>> uniq;
        for (const auto& c : plan.all_cores) {
            CHECK(uniq.emplace(c.x, c.y).second);
        }
        CHECK(plan.all_cores[0] == plan.ctrl_cores[0]);
        CHECK(plan.all_cores[1] == plan.ctrl_cores[1]);

        CHECK(plan.blocks[0].in0_block_w == 2);
        CHECK(plan.blocks[1].in0_block_w == 2);
        CHECK(plan.blocks[2].group == GdnProjGroup::Control);
        CHECK(plan.blocks[3].group == GdnProjGroup::Control);

        REQUIRE(plan.core_strips[0].size() == 1);
        CHECK(plan.core_strips[0][0].block_idx == 2);
        CHECK(plan.core_strips[0][0].col_start == 0);
        CHECK(plan.core_strips[0][0].col_count == 1);
        REQUIRE(plan.core_strips[1].size() == 1);
        CHECK(plan.core_strips[1][0].block_idx == 3);
        CHECK(plan.core_strips[1][0].col_start == 8);
        CHECK(plan.core_strips[1][0].col_count == 1);

        std::vector<bool> seen_qkv(256, false);
        std::vector<bool> seen_z(128, false);
        for (std::uint32_t scid = 0; scid < 16; ++scid) {
            const auto& strips = plan.core_strips[2 + scid];
            REQUIRE(strips.size() == 2);
            CHECK(strips[0].block_idx == 0);
            CHECK(strips[0].col_count == 16);
            CHECK(strips[0].k_start == (scid * 4U) % 64U);
            for (std::uint32_t c = 0; c < strips[0].col_count; ++c) {
                CHECK(!seen_qkv[strips[0].out_tile_base + c]);
                seen_qkv[strips[0].out_tile_base + c] = true;
            }
            CHECK(strips[1].block_idx == 1);
            CHECK(strips[1].col_count == 8);
            CHECK(strips[1].k_start == (scid * 4U) % 64U);
            for (std::uint32_t c = 0; c < strips[1].col_count; ++c) {
                CHECK(!seen_z[strips[1].out_tile_base + c]);
                seen_z[strips[1].out_tile_base + c] = true;
            }
        }
        for (bool v : seen_qkv) {
            CHECK(v);
        }
        for (bool v : seen_z) {
            CHECK(v);
        }
        CHECK(plan.stream_cb_bytes <= dev.l1_available_bytes);
        CHECK(plan.ctrl_cb_bytes <= dev.l1_available_bytes);
    }

    TEST_CASE("plan_gdn_proj partitions BankLocalNMajor and wide Interleaved blocks completely") {
        const auto dev = p150a_device();
        const std::vector<GdnProjBlockSpec> blocks = {
            GdnProjBlockSpec{
                .w_k_tiles = 64,
                .w_n_tiles = 256,
                .shard_n_tiles = 32,
                .first_col = 0,
                .cols = 250,
                .in0_block_w = 0,
                .w_layout = GdnProjWeightLayout::BankLocalNMajor,
                .w_dtype = DataType::BFLOAT8_B,
                .out_dtype = DataType::BFLOAT16,
                .out_buffer_type = BufferType::L1},
            GdnProjBlockSpec{
                .w_k_tiles = 64,
                .w_n_tiles = 40,
                .shard_n_tiles = 0,
                .first_col = 4,
                .cols = 30,
                .in0_block_w = 0,
                .w_layout = GdnProjWeightLayout::Interleaved,
                .w_dtype = DataType::BFLOAT4_B,
                .out_dtype = DataType::BFLOAT16,
                .out_buffer_type = BufferType::DRAM},
        };
        const GdnProjPlan plan = plan_gdn_proj(2048, blocks, dev);
        CHECK(plan.ctrl_cores.empty());
        CHECK(plan.stream_cores.size() == 16);

        std::vector<bool> seen0(250, false);
        std::vector<bool> seen1(30, false);
        for (const auto& strips : plan.core_strips) {
            for (const auto& s : strips) {
                if (s.block_idx == 0) {
                    for (std::uint32_t c = 0; c < s.col_count; ++c) {
                        CHECK(!seen0[s.out_tile_base + c]);
                        seen0[s.out_tile_base + c] = true;
                    }
                } else {
                    CHECK(s.block_idx == 1);
                    for (std::uint32_t c = 0; c < s.col_count; ++c) {
                        CHECK(!seen1[s.out_tile_base + c]);
                        seen1[s.out_tile_base + c] = true;
                    }
                }
            }
        }
        for (bool v : seen0) {
            CHECK(v);
        }
        for (bool v : seen1) {
            CHECK(v);
        }
    }

    TEST_CASE(
        "plain BankLocalNMajor strips reconstruct exact source columns for prefixes, slices, and padded weights") {
        const auto dev = p150a_device();
        constexpr std::uint32_t kt = 16;
        constexpr std::uint32_t k = kt * 32;
        constexpr std::uint32_t banks = 8;

        struct Case {
            const char* name;
            std::uint32_t w_n_tiles;
            std::uint32_t shard_n_tiles;
            std::uint32_t first_col;
            std::uint32_t cols;
        };
        const Case cases[] = {
            {"8-tile prefix of 24-tile weight", 24, 3, 0, 8},
            {"17-tile prefix of 24-tile weight", 24, 3, 0, 17},
            {"whole padded 17-tile weight", 17, 3, 0, 17},
            {"non-zero first_col slice of padded 17-tile weight", 17, 3, 2, 6},
        };

        for (const auto& tc : cases) {
            CAPTURE(tc.name);
            const std::size_t total_tiles = std::size_t{kt} * banks * tc.shard_n_tiles;
            std::vector<std::uint32_t> packed(total_tiles, 0);
            for (std::uint32_t ki = 0; ki < kt; ++ki) {
                for (std::uint32_t n = 0; n < tc.w_n_tiles; ++n) {
                    packed[std::size_t{ki} * tc.w_n_tiles + n] = (ki << 16U) | (n + 1U);
                }
            }
            pack_bank_local_nmajor_inplace(
                std::as_writable_bytes(std::span(packed)), sizeof(std::uint32_t), kt, tc.w_n_tiles, banks);

            const GdnProjBlockSpec blocks[] = {GdnProjBlockSpec{
                .w_k_tiles = kt,
                .w_n_tiles = tc.w_n_tiles,
                .shard_n_tiles = tc.shard_n_tiles,
                .first_col = tc.first_col,
                .cols = tc.cols,
                .w_layout = GdnProjWeightLayout::BankLocalNMajor,
                .w_dtype = DataType::BFLOAT16,
                .out_dtype = DataType::BFLOAT16,
                .out_buffer_type = BufferType::DRAM}};
            const GdnProjPlan plan = plan_gdn_proj(k, blocks, dev);
            check_stream_rings(plan);

            std::vector<bool> seen(tc.cols, false);
            const std::size_t row_stride = std::size_t{banks} * kt;
            for (const auto& strips : plan.core_strips) {
                for (const auto& s : strips) {
                    REQUIRE(s.block_idx == 0);
                    REQUIRE(s.bank_id < banks);
                    for (std::uint32_t c = 0; c < s.col_count; ++c) {
                        const std::uint32_t out_col = s.out_tile_base + c;
                        REQUIRE(out_col < tc.cols);
                        CHECK(!seen[out_col]);
                        seen[out_col] = true;
                        const std::uint32_t nl = s.col_start + c;
                        REQUIRE(nl < tc.shard_n_tiles);
                        const std::uint32_t expected_src_col = tc.first_col + out_col;
                        for (std::uint32_t ki = 0; ki < kt; ++ki) {
                            const std::uint32_t tag =
                                packed[std::size_t{nl} * row_stride + std::size_t{s.bank_id} * kt + ki];
                            REQUIRE(tag != 0);
                            CHECK((tag >> 16U) == ki);
                            CHECK((tag & 0xFFFFU) == expected_src_col + 1U);
                        }
                    }
                }
            }
            for (bool v : seen) {
                CHECK(v);
            }
        }

        // Invalid plain BankLocalNMajor logical widths and ranges fail naming the offending block.
        auto check_err = [&](GdnProjBlockSpec spec, const std::string& expected_substr) {
            const GdnProjBlockSpec blocks[] = {spec};
            try {
                (void)plan_gdn_proj(k, blocks, dev);
                FAIL("expected std::invalid_argument");
            } catch (const std::invalid_argument& e) {
                CHECK(std::string(e.what()).find(expected_substr) != std::string::npos);
            }
        };
        const GdnProjBlockSpec base{
            .w_k_tiles = kt,
            .w_n_tiles = 17,
            .shard_n_tiles = 3,
            .first_col = 0,
            .cols = 17,
            .w_layout = GdnProjWeightLayout::BankLocalNMajor};
        {
            auto b = base;
            b.w_n_tiles = 16;  // < (3 - 1) * 8 + 1
            b.cols = 16;
            check_err(b, "block 0");
        }
        {
            auto b = base;
            b.w_n_tiles = 25;  // > 3 * 8
            b.cols = 17;
            check_err(b, "block 0");
        }
        {
            auto b = base;
            b.shard_n_tiles = 0;
            check_err(b, "block 0");
        }
        {
            auto b = base;
            b.cols = 18;  // exceeds w_n_tiles = 17
            check_err(b, "block 0");
        }
        {
            auto b = base;
            b.first_col = 10;
            b.cols = 8;  // first_col + cols = 18 > 17
            check_err(b, "block 0");
        }
    }

    TEST_CASE("Q8 and plain strips share complete weight chunks and single output tiles") {
        for (unsigned kt : {15U, 64U}) {
            const unsigned width = kt == 15 ? 80 : 256;
            const unsigned first = kt == 15 ? 0 : 2;
            const GdnProjBlockSpec blocks[] = {
                {.w_k_tiles = kt,
                 .w_n_tiles = width,
                 .shard_n_tiles = width / 8,
                 .first_col = first,
                 .cols = width - first,
                 .w_layout = GdnProjWeightLayout::BankLocalNMajor,
                 .w_dtype = DataType::BFLOAT8_B,
                 .weight_format = WeightFormat::Q8Code,
                 .has_scales = true,
                 .scale_bytes = width * kt * 64},
                {.w_k_tiles = kt,
                 .w_n_tiles = 128,
                 .cols = 128,
                 .w_layout = GdnProjWeightLayout::Interleaved,
                 .w_dtype = DataType::BFLOAT8_B}};
            auto dev = p150a_device();
            for (int attempt = 0; attempt < 2; ++attempt) {
                const auto p = plan_gdn_proj(kt * 32, blocks, dev);
                CHECK(p.ds_pass_w == 1);
                CHECK(p.ds_blk_k == p.nm_blk_k);
                CHECK(p.stream_cb_bytes == kt * 2048 + 2 * 2048 + p.nm_blk_k * (64 + p.ring_depth * (1088 + 4096)));
                dev.l1_available_bytes = p.stream_cb_bytes - 1;
            }
        }
    }

    TEST_CASE("Q8 slice uses the complete uneven bank partition and budgets widened scales") {
        auto dev = p150a_device();
        std::vector<GdnProjBlockSpec> blocks = {
            {.w_k_tiles = 64,
             .w_n_tiles = 17,
             .shard_n_tiles = 3,
             .first_col = 2,
             .cols = 2,
             .w_layout = GdnProjWeightLayout::BankLocalNMajor,
             .w_dtype = DataType::BFLOAT8_B,
             .weight_format = WeightFormat::Q8Code,
             .has_scales = true,
             .scale_bytes = 24 * 64 * 64}};
        auto p = plan_gdn_proj(2048, blocks, dev);
        REQUIRE(p.core_strips[0].size() == 1);
        CHECK(p.core_strips[0][0].col_start == 2);
        CHECK(p.core_strips[0][0].out_tile_base == 0);
        REQUIRE(p.core_strips[2].size() == 1);
        CHECK(p.core_strips[2][0].col_start == 0);
        CHECK(p.core_strips[2][0].out_tile_base == 1);
        for (unsigned i = 0; i < p.core_strips.size(); ++i) {
            if (i != 0 && i != 2) {
                CHECK(p.core_strips[i].empty());
            }
        }
        CHECK_THROWS_AS(plan_gdn_proj(2048, blocks, dev, MathFidelity::HiFi2), std::invalid_argument);
        dev.l1_available_bytes = p.stream_cb_bytes - 1;
        CHECK(plan_gdn_proj(2048, blocks, dev).nm_blk_k < p.nm_blk_k);
        blocks.front().scale_bytes--;
        CHECK_THROWS_AS(plan_gdn_proj(2048, blocks, dev), std::invalid_argument);
        blocks.front().scale_bytes++;
        dev.l1_available_bytes = 64 * 2048;
        CHECK_THROWS_AS(plan_gdn_proj(2048, blocks, dev), std::invalid_argument);
    }

    TEST_CASE("plan_gdn_proj validates contract errors and names the offending block") {
        const auto dev = p150a_device();
        CHECK_THROWS_AS(plan_gdn_proj(2048, {}, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_gdn_proj(2000, qwen_gdn_blocks(), dev), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_gdn_proj(2048, qwen_gdn_blocks(), dev, tt::tt_metal::MathFidelity::HiFi4, 0), std::invalid_argument);

        auto check_block_error = [&](std::vector<GdnProjBlockSpec> blocks, const std::string& expected_substr) {
            try {
                (void)plan_gdn_proj(2048, blocks, dev);
                FAIL("expected std::invalid_argument");
            } catch (const std::invalid_argument& e) {
                CHECK(std::string(e.what()).find(expected_substr) != std::string::npos);
            }
        };

        {
            auto b = qwen_gdn_blocks();
            b[1].w_k_tiles = 32;
            check_block_error(b, "block 1");
        }
        {
            auto b = qwen_gdn_blocks();
            b[3].first_col = 9;
            check_block_error(b, "block 3");
        }
        {
            auto b = qwen_gdn_blocks();
            b[0].in0_block_w = 3;
            check_block_error(b, "block 0");
        }
        {
            auto b = qwen_gdn_blocks();
            b[2].out_dtype = DataType::BFLOAT8_B;
            check_block_error(b, "block 2");
        }
        {
            auto b = qwen_gdn_blocks();
            b[0].weight_format = WeightFormat::Q8Code;
            b[0].w_dtype = DataType::BFLOAT8_B;
            b[0].has_scales = false;
            check_block_error(b, "block 0");
            b[0].has_scales = true;
            b[0].weight_format.reset();
            check_block_error(b, "block 0");
        }
        {
            auto b = qwen_gdn_blocks();
            b[1].weight_format = WeightFormat::Bf16;
            b[1].w_dtype = DataType::FLOAT32;
            check_block_error(b, "block 1");
        }
    }

    TEST_CASE("interleaved_spans_overlap distinguishes disjoint page views from overlapping buffers") {
        const InterleavedBufferSpan a{BufferType::DRAM, 0x100000, 1, 4096, 8};
        const InterleavedBufferSpan b{BufferType::DRAM, 0x101000, 1, 4096, 8};
        const InterleavedBufferSpan ab{BufferType::DRAM, 0x100000, 9, 4096, 8};
        const InterleavedBufferSpan l1_a{BufferType::L1, 0x100000, 1, 4096, 110};

        CHECK(!interleaved_spans_overlap(a, b));
        CHECK(interleaved_spans_overlap(a, a));
        CHECK(interleaved_spans_overlap(ab, b));
        CHECK(!interleaved_spans_overlap(a, l1_a));
    }

    TEST_CASE("plan_gdn_proj resolves per-group fidelity and sizes BankLocalNMajor bursts to 32 tiles") {
        auto dev = p150a_device();
        std::vector<GdnProjBlockSpec> blocks = {
            GdnProjBlockSpec{
                .w_k_tiles = 64,
                .w_n_tiles = 256,
                .shard_n_tiles = 32,
                .first_col = 0,
                .cols = 256,
                .w_layout = GdnProjWeightLayout::BankLocalNMajor,
                .w_dtype = DataType::BFLOAT8_B,
                .out_dtype = DataType::BFLOAT16,
                .out_buffer_type = BufferType::DRAM,
                .fidelity = MathFidelity::HiFi2},
            GdnProjBlockSpec{
                .w_k_tiles = 64,
                .w_n_tiles = 128,
                .shard_n_tiles = 16,
                .first_col = 0,
                .cols = 128,
                .w_layout = GdnProjWeightLayout::BankLocalNMajor,
                .w_dtype = DataType::BFLOAT8_B,
                .out_dtype = DataType::BFLOAT16,
                .out_buffer_type = BufferType::DRAM,
                .fidelity = MathFidelity::HiFi2},
            GdnProjBlockSpec{
                .w_k_tiles = 64,
                .w_n_tiles = 9,
                .first_col = 0,
                .cols = 1,
                .w_layout = GdnProjWeightLayout::Interleaved,
                .w_dtype = DataType::BFLOAT16,
                .out_dtype = DataType::FLOAT32,
                .out_buffer_type = BufferType::DRAM,
                .fidelity = MathFidelity::HiFi4},
            GdnProjBlockSpec{
                .w_k_tiles = 64,
                .w_n_tiles = 9,
                .first_col = 8,
                .cols = 1,
                .w_layout = GdnProjWeightLayout::Interleaved,
                .w_dtype = DataType::BFLOAT16,
                .out_dtype = DataType::FLOAT32,
                .out_buffer_type = BufferType::DRAM,
                .fidelity = MathFidelity::HiFi4},
        };

        const GdnProjPlan plan = plan_gdn_proj(2048, blocks, dev, MathFidelity::HiFi4);
        CHECK(plan.stream_fidelity == MathFidelity::HiFi2);
        CHECK(plan.ctrl_fidelity == MathFidelity::HiFi4);
        CHECK(plan.nm_blk_k == 32);
        CHECK(plan.ds_blk_k == 32);
        CHECK(plan.ring_depth == 3);
        check_stream_rings(plan);

        // Tight L1 triggers the (2, 8, 2) fallback.
        auto tight = dev;
        tight.l1_available_bytes = plan.stream_cb_bytes - 1;
        const GdnProjPlan fallback = plan_gdn_proj(2048, blocks, tight, MathFidelity::HiFi4);
        CHECK(fallback.nm_blk_k == 8);
        CHECK(fallback.ds_blk_k == 8);
        CHECK(fallback.ring_depth == 2);
        check_stream_rings(fallback);

        // Intra-group fidelity mismatch is rejected naming the offending block.
        {
            auto bad = blocks;
            bad[1].fidelity = MathFidelity::HiFi4;
            try {
                (void)plan_gdn_proj(2048, bad, dev, MathFidelity::HiFi2);
                FAIL("expected std::invalid_argument");
            } catch (const std::invalid_argument& e) {
                CHECK(std::string(e.what()).find("block 1") != std::string::npos);
            }
        }
        {
            auto bad = blocks;
            bad[3].fidelity = MathFidelity::HiFi2;
            try {
                (void)plan_gdn_proj(2048, bad, dev, MathFidelity::HiFi4);
                FAIL("expected std::invalid_argument");
            } catch (const std::invalid_argument& e) {
                CHECK(std::string(e.what()).find("block 3") != std::string::npos);
            }
        }

        // Q8Code validates against the block's effective fidelity, not just the call default.
        std::vector<GdnProjBlockSpec> q8_blocks = {
            GdnProjBlockSpec{
                .w_k_tiles = 64,
                .w_n_tiles = 256,
                .shard_n_tiles = 32,
                .first_col = 0,
                .cols = 256,
                .w_layout = GdnProjWeightLayout::BankLocalNMajor,
                .w_dtype = DataType::BFLOAT8_B,
                .weight_format = WeightFormat::Q8Code,
                .has_scales = true,
                .scale_bytes = 256ULL * 64 * 64,
                .fidelity = MathFidelity::HiFi4},
        };
        const auto q8_plan = plan_gdn_proj(2048, q8_blocks, dev, MathFidelity::HiFi2);
        CHECK(q8_plan.stream_fidelity == MathFidelity::HiFi4);
        CHECK(q8_plan.nm_blk_k == 32);

        q8_blocks[0].fidelity = MathFidelity::HiFi2;
        CHECK_THROWS_AS(plan_gdn_proj(2048, q8_blocks, dev, MathFidelity::HiFi4), std::invalid_argument);
    }
}

TEST_SUITE("device") {
    TEST_CASE("plain GDN projections match fp64 across weight and output ring boundaries") {
        auto& dev = ttiom::test::dense::device();
        constexpr auto bf16 = DataType::BFLOAT16;
        constexpr unsigned rows = 4;
        auto project = [&](unsigned k, unsigned n, bool bank_local, unsigned second_n = 0, unsigned block_w = 0) {
            INFO("K=" << k << ", N=" << n << ", block_w=" << block_w);
            const auto x_host = make_random_bf16(32 * k, 441);
            const auto w_host = make_random_bf16(k * n, 442);
            const auto x = upload_bf16_tile(dev, x_host, ttnn::Shape({1, 1, 32, k}));
            auto w = upload_bf16_tile(dev, w_host, ttnn::Shape({k, n}));
            if (bank_local) {
                DenseStreamConfig cfg;
                cfg.layout = DenseStreamLayout::BankLocalNMajor;
                const auto plan = plan_dense_stream(k, n, dense_stream_device_info(dev), cfg, bf16, bf16, bf16);
                w = pack_device_weight_nmajor(dev, w, plan);
            }
            const auto out = ttnn::zeros(ttnn::Shape({1, 1, 32, n}), bf16, Layout::TILE, std::ref(dev));
            std::vector<GdnProjBlock> blocks = {{w, 0, n / 32, out, block_w}};
            if (second_n) {
                const auto z_host = make_random_bf16(k * second_n, 443);
                const auto z = upload_bf16_tile(dev, z_host, ttnn::Shape({k, second_n}));
                const auto out_z = ttnn::zeros(ttnn::Shape({1, 1, 32, second_n}), bf16, Layout::TILE, std::ref(dev));
                blocks.push_back({z, 0, second_n / 32, out_z, 0});
                gdn_proj(x, blocks, MathFidelity::HiFi4, rows);
                CHECK(
                    rel_l2(read_rm_fp32(out_z), host_matmul_fp64(x_host, z_host, rows, k, second_n), rows, second_n) <=
                    4e-3);
            } else {
                gdn_proj(x, blocks, MathFidelity::HiFi4, rows);
            }
            CHECK(rel_l2(read_rm_fp32(out), host_matmul_fp64(x_host, w_host, rows, k, n), rows, n) <= 4e-3);
        };
        project(2048, 96, false);
        project(2048, 96, false, 0, 64);  // Single accumulation block.
        project(2048, 2560, false);
        project(480, 2560, true);
        project(2048, 7680, true, 4096);
    }

    TEST_CASE("gdn_proj Qwen shapes bf16 Exact matches ds::Linear, merged a||b matmul, and fp64") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 32;
        constexpr std::uint32_t K = 2048;
        constexpr std::uint32_t N_QKV = 8192;
        constexpr std::uint32_t N_Z = 4096;
        constexpr std::uint32_t N_HEAD = 32;
        const std::uint32_t banks = dev.allocator()->get_num_banks(BufferType::DRAM);
        const std::uint32_t N_AB = (banks + 1) * N_HEAD;

        const auto x_host = make_random_bf16(std::size_t{R} * K, 101);
        const auto w_qkv_host = make_random_bf16(std::size_t{K} * N_QKV, 102);
        const auto w_z_host = make_random_bf16(std::size_t{K} * N_Z, 103);
        const auto w_a_host = make_random_bf16(std::size_t{K} * N_HEAD, 104);
        const auto w_b_host = make_random_bf16(std::size_t{K} * N_HEAD, 105);

        std::vector<bfloat16> w_ab_host(std::size_t{K} * N_AB, bfloat16(0.0F));
        for (std::uint32_t r = 0; r < K; ++r) {
            std::copy_n(w_a_host.begin() + std::size_t{r} * N_HEAD, N_HEAD, w_ab_host.begin() + std::size_t{r} * N_AB);
            std::copy_n(
                w_b_host.begin() + std::size_t{r} * N_HEAD,
                N_HEAD,
                w_ab_host.begin() + std::size_t{r} * N_AB + banks * N_HEAD);
        }

        const auto df = ttiom::dense::ds::device_facts(dev);
        const auto qkv_plan = ttiom::dense::ds::plan(K, N_QKV, 2, 1, df, DataType::BFLOAT16);
        const auto z_plan = ttiom::dense::ds::plan(K, N_Z, 2, 1, df, DataType::BFLOAT16);

        const Tensor x = upload_bf16_tile(dev, x_host, ttnn::Shape({1, 1, R, K}));
        const Tensor w_qkv = upload_bf16_tile(
            dev, w_qkv_host, ttnn::Shape({K, N_QKV}), ttiom::dense::ds::weight_memory_config(qkv_plan, dev));
        const Tensor w_z =
            upload_bf16_tile(dev, w_z_host, ttnn::Shape({K, N_Z}), ttiom::dense::ds::weight_memory_config(z_plan, dev));
        const Tensor w_ab = upload_bf16_tile(dev, w_ab_host, ttnn::Shape({K, N_AB}));

        // Reference outputs: ds::Linear for qkv and z, merged ttnn::matmul for a || b.
        const Tensor ref_qkv =
            ttnn::zeros(ttnn::Shape({1, 1, R, N_QKV}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor ref_z = ttnn::zeros(ttnn::Shape({1, 1, R, N_Z}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor ref_ab = ttnn::zeros(ttnn::Shape({1, 1, R, N_AB}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor ref_a = ttiom::dense::page_view(ref_ab, ttnn::Shape({1, 1, R, N_HEAD}), 0);
        const Tensor ref_b = ttiom::dense::page_view(ref_ab, ttnn::Shape({1, 1, R, N_HEAD}), banks);

        ttiom::dense::ds::Linear(dev, qkv_plan, R, MathFidelity::HiFi4, DataType::BFLOAT16).run(x, w_qkv, ref_qkv);
        ttiom::dense::ds::Linear(dev, z_plan, R, MathFidelity::HiFi4, DataType::BFLOAT16).run(x, w_z, ref_z);
        ttnn::matmul(
            x,
            w_ab,
            false,
            false,
            std::nullopt,
            DataType::FLOAT32,
            std::nullopt,
            std::nullopt,
            ttiom::dense::matmul_config(MathFidelity::HiFi4),
            std::nullopt,
            std::nullopt,
            ref_ab);

        // gdn_proj outputs (a and b are page views of out_ab).
        const Tensor out_qkv =
            ttnn::zeros(ttnn::Shape({1, 1, R, N_QKV}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor out_z = ttnn::zeros(ttnn::Shape({1, 1, R, N_Z}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor out_ab = ttnn::zeros(ttnn::Shape({1, 1, R, N_AB}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor out_a = ttiom::dense::page_view(out_ab, ttnn::Shape({1, 1, R, N_HEAD}), 0);
        const Tensor out_b = ttiom::dense::page_view(out_ab, ttnn::Shape({1, 1, R, N_HEAD}), banks);

        const std::vector<GdnProjBlock> blocks = {
            {w_qkv, 0, N_QKV / 32, out_qkv, 0},
            {w_z, 0, N_Z / 32, out_z, 0},
            {w_ab, 0, 1, out_a, 0},
            {w_ab, banks, 1, out_b, 0},
        };
        gdn_proj(x, blocks, MathFidelity::HiFi4);

        // Bitwise equality (0 differing values) against replaced calls.
        CHECK(count_diff_bits(read_rm_bf16_bits(out_qkv), read_rm_bf16_bits(ref_qkv)) == 0);
        CHECK(count_diff_bits(read_rm_bf16_bits(out_z), read_rm_bf16_bits(ref_z)) == 0);
        CHECK(count_diff_bits(read_rm_fp32_bits(out_a), read_rm_fp32_bits(ref_a)) == 0);
        CHECK(count_diff_bits(read_rm_fp32_bits(out_b), read_rm_fp32_bits(ref_b)) == 0);

        // Rel L2 against fp64 host matmul (<= 4e-3 bf16 out, <= 1e-3 fp32 out).
        CHECK(rel_l2(read_rm_fp32(out_qkv), host_matmul_fp64(x_host, w_qkv_host, R, K, N_QKV), R, N_QKV) <= 4e-3);
        CHECK(rel_l2(read_rm_fp32(out_z), host_matmul_fp64(x_host, w_z_host, R, K, N_Z), R, N_Z) <= 4e-3);
        CHECK(rel_l2(read_rm_fp32(out_a), host_matmul_fp64(x_host, w_a_host, R, K, N_HEAD), R, N_HEAD) <= 1e-3);
        CHECK(rel_l2(read_rm_fp32(out_b), host_matmul_fp64(x_host, w_b_host, R, K, N_HEAD), R, N_HEAD) <= 1e-3);

        // Check shared packing against the fused interleaved path. Both layouts start at K=0,
        // unlike the fused DsKMajor route above.
        const auto plain_qkv = ttnn::to_memory_config(w_qkv, MemoryConfig{});
        const auto plain_z = ttnn::to_memory_config(w_z, MemoryConfig{});
        const std::vector<GdnProjBlock> plain = {
            {plain_qkv, 0, N_QKV / 32, out_qkv, 0}, {plain_z, 0, N_Z / 32, out_z, 0}, blocks[2], blocks[3]};
        gdn_proj(x, plain, MathFidelity::HiFi4);
        const auto expected_qkv = read_rm_bf16_bits(out_qkv);
        const auto expected_z = read_rm_bf16_bits(out_z);
        const auto share = [&](const Tensor& weight, unsigned n, const Tensor& out) {
            const bool z = n == N_Z;
            DenseStreamConfig cfg;
            cfg.m_live = R;
            cfg.cores_per_bank = z ? 4 : 8;
            cfg.schedule = z ? DenseStreamSchedule::TwoReaders : DenseStreamSchedule::Ascending;
            cfg.accum_k_block = 2;
            cfg.blk_k = z ? 32 : 16;
            cfg.use_trid_ring = !z;
            const auto plan = plan_dense_stream(K, n, dense_stream_device_info(dev), cfg);
            const auto packed = pack_device_weight_nmajor(dev, weight, plan);
            dense_stream(x, packed, out, cfg);
            ttnn::zeros_like(out, std::nullopt, std::nullopt, std::nullopt, std::nullopt, out);
            return packed;
        };
        const auto packed_qkv = share(plain_qkv, N_QKV, out_qkv);
        const auto packed_z = share(plain_z, N_Z, out_z);
        const std::vector<GdnProjBlock> shared = {
            {packed_qkv, 0, N_QKV / 32, out_qkv, 0, std::nullopt, nullptr, GdnProjWeightLayout::BankLocalNMajor},
            {packed_z, 0, N_Z / 32, out_z, 0, std::nullopt, nullptr, GdnProjWeightLayout::BankLocalNMajor},
            blocks[2],
            blocks[3]};
        gdn_proj(x, shared, MathFidelity::HiFi4);
        CHECK(count_diff_bits(read_rm_bf16_bits(out_qkv), expected_qkv) == 0);
        CHECK(count_diff_bits(read_rm_bf16_bits(out_z), expected_z) == 0);
    }

    TEST_CASE("gdn_proj supports bfp8_b and bfp4_b weights, HiFi2/LoFi, and M_live=1..4") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 32;
        constexpr std::uint32_t K = 2048;
        constexpr std::uint32_t N_QKV = 8192;
        constexpr std::uint32_t N_Z = 4096;
        constexpr std::uint32_t N_HEAD = 32;
        const std::uint32_t banks = dev.allocator()->get_num_banks(BufferType::DRAM);
        const std::uint32_t N_AB = (banks + 1) * N_HEAD;

        const auto x_host = make_random_bf16(std::size_t{R} * K, 201);
        const auto w_qkv_host = make_random_bf16(std::size_t{K} * N_QKV, 202);
        const auto w_z_host = make_random_bf16(std::size_t{K} * N_Z, 203);
        const auto w_a_host = make_random_bf16(std::size_t{K} * N_HEAD, 204);
        const auto w_b_host = make_random_bf16(std::size_t{K} * N_HEAD, 205);

        std::vector<bfloat16> w_ab_host(std::size_t{K} * N_AB, bfloat16(0.0F));
        for (std::uint32_t r = 0; r < K; ++r) {
            std::copy_n(w_a_host.begin() + std::size_t{r} * N_HEAD, N_HEAD, w_ab_host.begin() + std::size_t{r} * N_AB);
            std::copy_n(
                w_b_host.begin() + std::size_t{r} * N_HEAD,
                N_HEAD,
                w_ab_host.begin() + std::size_t{r} * N_AB + banks * N_HEAD);
        }

        const auto df = ttiom::dense::ds::device_facts(dev);
        const auto qkv_plan = ttiom::dense::ds::plan(K, N_QKV, 2, 1, df, DataType::BFLOAT16, DataType::BFLOAT8_B);
        const auto z_plan = ttiom::dense::ds::plan(K, N_Z, 2, 1, df, DataType::BFLOAT16, DataType::BFLOAT8_B);

        const Tensor x = upload_bf16_tile(dev, x_host, ttnn::Shape({1, 1, R, K}));
        const Tensor w_qkv_inter = upload_bf16_tile(dev, w_qkv_host, ttnn::Shape({K, N_QKV}));
        const Tensor w_z_inter = upload_bf16_tile(dev, w_z_host, ttnn::Shape({K, N_Z}));
        const Tensor w_qkv_bfp8 =
            convert_weight(w_qkv_inter, DataType::BFLOAT8_B, ttiom::dense::ds::weight_memory_config(qkv_plan, dev));
        const Tensor w_z_bfp8 =
            convert_weight(w_z_inter, DataType::BFLOAT8_B, ttiom::dense::ds::weight_memory_config(z_plan, dev));
        const Tensor w_ab = upload_bf16_tile(dev, w_ab_host, ttnn::Shape({K, N_AB}));

        const Tensor out_qkv =
            ttnn::zeros(ttnn::Shape({1, 1, R, N_QKV}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor out_z = ttnn::zeros(ttnn::Shape({1, 1, R, N_Z}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor out_ab = ttnn::zeros(ttnn::Shape({1, 1, R, N_AB}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor out_a = ttiom::dense::page_view(out_ab, ttnn::Shape({1, 1, R, N_HEAD}), 0);
        const Tensor out_b = ttiom::dense::page_view(out_ab, ttnn::Shape({1, 1, R, N_HEAD}), banks);

        const std::vector<GdnProjBlock> blocks_bfp8 = {
            {w_qkv_bfp8, 0, N_QKV / 32, out_qkv, 0},
            {w_z_bfp8, 0, N_Z / 32, out_z, 0},
            {w_ab, 0, 1, out_a, 0},
            {w_ab, banks, 1, out_b, 0},
        };
        gdn_proj(x, blocks_bfp8, MathFidelity::HiFi4);

        const auto ref_qkv_bfp8_fp64 = host_matmul_fp64_f32w(x_host, read_rm_fp32(w_qkv_bfp8), 4, K, N_QKV);
        const auto ref_z_bfp8_fp64 = host_matmul_fp64_f32w(x_host, read_rm_fp32(w_z_bfp8), 4, K, N_Z);
        const auto ref_a_fp64 = host_matmul_fp64(x_host, w_a_host, 4, K, N_HEAD);
        const auto ref_b_fp64 = host_matmul_fp64(x_host, w_b_host, 4, K, N_HEAD);

        CHECK(rel_l2(read_rm_fp32(out_qkv), ref_qkv_bfp8_fp64, 4, N_QKV) <= 4e-3);
        CHECK(rel_l2(read_rm_fp32(out_z), ref_z_bfp8_fp64, 4, N_Z) <= 4e-3);
        CHECK(rel_l2(read_rm_fp32(out_a), ref_a_fp64, 4, N_HEAD) <= 1e-3);
        CHECK(rel_l2(read_rm_fp32(out_b), ref_b_fp64, 4, N_HEAD) <= 1e-3);

        // M_live = 4 with HiFi2 on bfp8_b: live rows match fp64 reference within HiFi2 fidelity bound.
        gdn_proj(x, blocks_bfp8, MathFidelity::HiFi2, 4);
        CHECK(rel_l2(read_rm_fp32(out_qkv), ref_qkv_bfp8_fp64, 4, N_QKV) <= 1e-2);
        CHECK(rel_l2(read_rm_fp32(out_z), ref_z_bfp8_fp64, 4, N_Z) <= 1e-2);

        // bfp4_b with LoFi and M_live = 1.
        const Tensor w_qkv_bfp4 =
            convert_weight(w_qkv_inter, DataType::BFLOAT4_B, ttiom::dense::ds::weight_memory_config(qkv_plan, dev));
        const Tensor w_z_bfp4 =
            convert_weight(w_z_inter, DataType::BFLOAT4_B, ttiom::dense::ds::weight_memory_config(z_plan, dev));
        const auto ref_qkv_bfp4_fp64 = host_matmul_fp64_f32w(x_host, read_rm_fp32(w_qkv_bfp4), 1, K, N_QKV);
        const auto ref_z_bfp4_fp64 = host_matmul_fp64_f32w(x_host, read_rm_fp32(w_z_bfp4), 1, K, N_Z);
        const std::vector<GdnProjBlock> blocks_bfp4 = {
            {w_qkv_bfp4, 0, N_QKV / 32, out_qkv, 0},
            {w_z_bfp4, 0, N_Z / 32, out_z, 0},
        };
        gdn_proj(x, blocks_bfp4, MathFidelity::LoFi, 1);
        CHECK(rel_l2(read_rm_fp32(out_qkv), ref_qkv_bfp4_fp64, 1, N_QKV) <= 1e-2);
        CHECK(rel_l2(read_rm_fp32(out_z), ref_z_bfp4_fp64, 1, N_Z) <= 1e-2);
    }

    TEST_CASE("gdn_proj supports BankLocalNMajor layout and L1-interleaved output handoff") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t R = 32;
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t N0 = 1024;
        constexpr std::uint32_t N1 = 512;

        const auto x_host = make_random_bf16(std::size_t{R} * K, 301);
        const auto w0_host = make_random_bf16(std::size_t{K} * N0, 302);
        const auto w1_host = make_random_bf16(std::size_t{K} * N1, 303);

        const Tensor x = upload_bf16_tile(dev, x_host, ttnn::Shape({1, 1, R, K}), ttnn::L1_MEMORY_CONFIG);
        const Tensor w0_inter = upload_bf16_tile(dev, w0_host, ttnn::Shape({K, N0}));
        const Tensor w1_inter = upload_bf16_tile(dev, w1_host, ttnn::Shape({K, N1}));

        DenseStreamConfig ds_cfg;
        ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
        const auto p0 =
            plan_dense_stream(K, N0, info, ds_cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        const auto p1 =
            plan_dense_stream(K, N1, info, ds_cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        const Tensor w0_nm = pack_device_weight_nmajor(dev, w0_inter, p0);
        const Tensor w1_nm = pack_device_weight_nmajor(dev, w1_inter, p1);

        const Tensor out0 = ttnn::zeros(
            ttnn::Shape({1, 1, R, N0}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), ttnn::L1_MEMORY_CONFIG);
        const Tensor out1 = ttnn::zeros(
            ttnn::Shape({1, 1, R, N1}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), ttnn::L1_MEMORY_CONFIG);

        const std::vector<GdnProjBlock> blocks = {
            {w0_nm, 0, N0 / 32, out0, 0},
            {w1_nm, 0, N1 / 32, out1, 0},
        };
        gdn_proj(x, blocks, MathFidelity::HiFi4, 1);

        CHECK(rel_l2(read_rm_fp32(out0), host_matmul_fp64(x_host, w0_host, 1, K, N0), 1, N0) <= 4e-3);
        CHECK(rel_l2(read_rm_fp32(out1), host_matmul_fp64(x_host, w1_host, 1, K, N1), 1, N1) <= 4e-3);
    }

    TEST_CASE("gdn_proj disambiguates square-per-bank (nt_per_bank == kt) BankLocalNMajor vs DsKMajor") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t R = 32;
        constexpr std::uint32_t K = 256;
        const std::uint32_t N = info.banks * K;  // nt_per_bank == kt (8 == 8 on 8-bank Blackhole)

        const auto x_host = make_random_bf16(std::size_t{R} * K, 351);
        const auto w_host = make_random_bf16(std::size_t{K} * N, 352);

        const Tensor x = upload_bf16_tile(dev, x_host, ttnn::Shape({1, 1, R, K}));
        const Tensor w_inter = upload_bf16_tile(dev, w_host, ttnn::Shape({K, N}));

        DenseStreamConfig ds_cfg;
        ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
        const auto nm_plan =
            plan_dense_stream(K, N, info, ds_cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        const Tensor w_nm = pack_device_weight_nmajor(dev, w_inter, nm_plan);

        const auto df = ttiom::dense::ds::device_facts(dev);
        const auto dsk_plan = ttiom::dense::ds::plan(K, N, 2, 1, df, DataType::BFLOAT16);
        const Tensor w_ds =
            upload_bf16_tile(dev, w_host, ttnn::Shape({K, N}), ttiom::dense::ds::weight_memory_config(dsk_plan, dev));

        const Tensor out_nm = ttnn::zeros(ttnn::Shape({1, 1, R, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor out_ds = ttnn::zeros(ttnn::Shape({1, 1, R, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));

        // Omitting weight_layout on a square-per-bank WIDTH_SHARDED weight must fail loudly naming block 0.
        try {
            const std::vector<GdnProjBlock> ambig = {{w_nm, 0, N / 32, out_nm, 0}};
            gdn_proj(x, ambig, MathFidelity::HiFi4);
            FAIL("expected std::invalid_argument for ambiguous nt_per_bank == kt layout");
        } catch (const std::invalid_argument& e) {
            CHECK(std::string(e.what()).find("block 0") != std::string::npos);
        }

        // Explicit weight_layout dispatches each layout accurately.
        const std::vector<GdnProjBlock> explicit_blks = {
            {w_nm, 0, N / 32, out_nm, 0, std::nullopt, nullptr, GdnProjWeightLayout::BankLocalNMajor},
            {w_ds, 0, N / 32, out_ds, 0, std::nullopt, nullptr, GdnProjWeightLayout::DsKMajor},
        };
        gdn_proj(x, explicit_blks, MathFidelity::HiFi4);

        const auto ref_fp64 = host_matmul_fp64(x_host, w_host, R, K, N);
        CHECK(rel_l2(read_rm_fp32(out_nm), ref_fp64, R, N) <= 4e-3);
        CHECK(rel_l2(read_rm_fp32(out_ds), ref_fp64, R, N) <= 4e-3);
    }

    TEST_CASE("plain BankLocalNMajor selects exact prefix and padded columns with distinct program cache entries") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        REQUIRE(info.banks == 8);
        constexpr std::uint32_t R = 32;
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t N24 = 24 * 32;
        constexpr std::uint32_t N17 = 17 * 32;
        constexpr std::uint32_t N8 = 8 * 32;

        const auto x_host = make_random_bf16(std::size_t{R} * K, 355);
        const auto w24_host = make_random_bf16(std::size_t{K} * N24, 356);
        const auto w17_host = make_random_bf16(std::size_t{K} * N17, 357);

        auto slice_cols =
            [&](const std::vector<bfloat16>& w, std::uint32_t wn_cols, std::uint32_t first_col, std::uint32_t cols) {
                std::vector<bfloat16> out(std::size_t{K} * cols);
                for (std::uint32_t r = 0; r < K; ++r) {
                    std::copy_n(
                        w.begin() + std::size_t{r} * wn_cols + first_col, cols, out.begin() + std::size_t{r} * cols);
                }
                return out;
            };

        const Tensor x = upload_bf16_tile(dev, x_host, ttnn::Shape({1, 1, R, K}));
        const Tensor w24_inter = upload_bf16_tile(dev, w24_host, ttnn::Shape({K, N24}));
        const Tensor w17_inter = upload_bf16_tile(dev, w17_host, ttnn::Shape({K, N17}));

        DenseStreamConfig ds_cfg;
        ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
        const auto p24 =
            plan_dense_stream(K, N24, info, ds_cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        const auto p17 =
            plan_dense_stream(K, N17, info, ds_cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        const Tensor w24_nm = pack_device_weight_nmajor(dev, w24_inter, p24);
        const Tensor w17_nm = pack_device_weight_nmajor(dev, w17_inter, p17);
        REQUIRE(w24_nm.logical_shape() == w17_nm.logical_shape());

        // 1. 8-tile prefix of a 24-tile plain weight.
        const Tensor out8 = ttnn::zeros(ttnn::Shape({1, 1, R, N8}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const GdnProjBlock blk8[] = {{w24_nm, 0, 8, out8, 0}};
        gdn_proj(x, blk8, MathFidelity::HiFi4);
        const auto ref8 = host_matmul_fp64(x_host, slice_cols(w24_host, N24, 0, N8), R, K, N8);
        CHECK(rel_l2(read_rm_fp32(out8), ref8, R, N8) <= 4e-3);

        // 2 & 3. Consecutive 17-tile prefix of 24-tile weight vs whole padded 17-tile weight
        // (same physical weight shape and same output shape, different bank partitions).
        const Tensor out17 = ttnn::zeros(ttnn::Shape({1, 1, R, N17}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const GdnProjBlock blk17_prefix[] = {{w24_nm, 0, 17, out17, 0}};
        const GdnProjBlock blk17_padded[] = {{w17_nm, 0, 17, out17, 0}};
        const std::uint32_t widths17[] = {17};

        const auto ref17_prefix = host_matmul_fp64(x_host, slice_cols(w24_host, N24, 0, N17), R, K, N17);
        const auto ref17_padded = host_matmul_fp64(x_host, w17_host, R, K, N17);

        dev.clear_program_cache();

        const std::size_t cache0 = dev.num_program_cache_entries();
        gdn_proj(x, blk17_prefix, MathFidelity::HiFi4);
        CHECK(dev.num_program_cache_entries() == cache0 + 1);
        CHECK(rel_l2(read_rm_fp32(out17), ref17_prefix, R, N17) <= 4e-3);

        const std::size_t cache1 = dev.num_program_cache_entries();
        gdn_proj(x, blk17_padded, MathFidelity::HiFi4, 32, widths17);
        CHECK(dev.num_program_cache_entries() == cache1 + 1);
        CHECK(rel_l2(read_rm_fp32(out17), ref17_padded, R, N17) <= 4e-3);

        // Re-running the prefix hits the first cached program and still produces the prefix result.
        const std::size_t cache2 = dev.num_program_cache_entries();
        gdn_proj(x, blk17_prefix, MathFidelity::HiFi4);
        CHECK(dev.num_program_cache_entries() == cache2);
        CHECK(rel_l2(read_rm_fp32(out17), ref17_prefix, R, N17) <= 4e-3);

        // Non-zero first_col slice on a padded plain BankLocalNMajor weight.
        constexpr std::uint32_t FIRST = 2;
        constexpr std::uint32_t COLS = 6;
        const Tensor out_slice =
            ttnn::zeros(ttnn::Shape({1, 1, R, COLS * 32}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const GdnProjBlock blk_slice[] = {{w17_nm, FIRST, COLS, out_slice, 0}};
        gdn_proj(x, blk_slice, MathFidelity::HiFi4, 32, widths17);
        const auto ref_slice =
            host_matmul_fp64(x_host, slice_cols(w17_host, N17, FIRST * 32, COLS * 32), R, K, COLS * 32);
        CHECK(rel_l2(read_rm_fp32(out_slice), ref_slice, R, COLS * 32) <= 4e-3);
    }

    TEST_CASE("gdn_proj supports wide DRAM-interleaved weights (cols > 4, non-zero first_col, non-multiple pass_w)") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 32;
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t W0_N_TILES = 100;
        constexpr std::uint32_t FIRST_COL0 = 7;
        constexpr std::uint32_t COLS0 = 85;  // 85 / 16 -> 6 or 5 cols/core (not a multiple of DS_PASS_W=8)
        constexpr std::uint32_t W1_N_TILES = 40;
        constexpr std::uint32_t FIRST_COL1 = 3;
        constexpr std::uint32_t COLS1 = 29;  // block_idx = 1 -> exercises off1 TensorAccessorArgs dispatch

        const auto x_host = make_random_bf16(std::size_t{R} * K, 361);
        const auto w0_host = make_random_bf16(std::size_t{K} * W0_N_TILES * 32, 362);
        const auto w1_host = make_random_bf16(std::size_t{K} * W1_N_TILES * 32, 363);

        auto slice_cols =
            [&](const std::vector<bfloat16>& w, std::uint32_t wn_tiles, std::uint32_t fc, std::uint32_t c) {
                const std::uint32_t wn = wn_tiles * 32;
                const std::uint32_t cn = c * 32;
                const std::uint32_t f = fc * 32;
                std::vector<bfloat16> out(std::size_t{K} * cn);
                for (std::uint32_t r = 0; r < K; ++r) {
                    std::copy_n(w.begin() + std::size_t{r} * wn + f, cn, out.begin() + std::size_t{r} * cn);
                }
                return out;
            };

        const Tensor x = upload_bf16_tile(dev, x_host, ttnn::Shape({1, 1, R, K}));
        const Tensor w0 = upload_bf16_tile(dev, w0_host, ttnn::Shape({K, W0_N_TILES * 32}));
        const Tensor w1 = upload_bf16_tile(dev, w1_host, ttnn::Shape({K, W1_N_TILES * 32}));

        const Tensor out0 =
            ttnn::zeros(ttnn::Shape({1, 1, R, COLS0 * 32}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor out1 =
            ttnn::zeros(ttnn::Shape({1, 1, R, COLS1 * 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));

        const std::vector<GdnProjBlock> blocks = {
            {w0, FIRST_COL0, COLS0, out0, 0},
            {w1, FIRST_COL1, COLS1, out1, 0},
        };
        gdn_proj(x, blocks, MathFidelity::HiFi4);

        const auto w0_slice = slice_cols(w0_host, W0_N_TILES, FIRST_COL0, COLS0);
        const auto w1_slice = slice_cols(w1_host, W1_N_TILES, FIRST_COL1, COLS1);
        CHECK(rel_l2(read_rm_fp32(out0), host_matmul_fp64(x_host, w0_slice, R, K, COLS0 * 32), R, COLS0 * 32) <= 4e-3);
        CHECK(rel_l2(read_rm_fp32(out1), host_matmul_fp64(x_host, w1_slice, R, K, COLS1 * 32), R, COLS1 * 32) <= 1e-3);
    }

    TEST_CASE("gdn_proj trace replay over 3 layers is bitwise equal, 1 program, 0 allocations") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 32;
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t N_QKV = 1024;
        constexpr std::uint32_t N_Z = 512;
        constexpr std::uint32_t N_HEAD = 32;
        const std::uint32_t banks = dev.allocator()->get_num_banks(BufferType::DRAM);
        const std::uint32_t N_AB = (banks + 1) * N_HEAD;
        const auto df = ttiom::dense::ds::device_facts(dev);
        const auto qkv_plan = ttiom::dense::ds::plan(K, N_QKV, 2, 1, df, DataType::BFLOAT16);
        const auto z_plan = ttiom::dense::ds::plan(K, N_Z, 2, 1, df, DataType::BFLOAT16);

        const Tensor x = upload_bf16_tile(dev, make_random_bf16(std::size_t{R} * K, 400), ttnn::Shape({1, 1, R, K}));

        struct LayerW {
            Tensor qkv, z, ab;
            Tensor o_qkv, o_z, o_ab, o_a, o_b;
        };
        std::vector<LayerW> layers;
        for (std::uint32_t l = 0; l < 3; ++l) {
            LayerW lw;
            lw.qkv = upload_bf16_tile(
                dev,
                make_random_bf16(std::size_t{K} * N_QKV, 410 + l * 10),
                ttnn::Shape({K, N_QKV}),
                ttiom::dense::ds::weight_memory_config(qkv_plan, dev));
            lw.z = upload_bf16_tile(
                dev,
                make_random_bf16(std::size_t{K} * N_Z, 411 + l * 10),
                ttnn::Shape({K, N_Z}),
                ttiom::dense::ds::weight_memory_config(z_plan, dev));
            lw.ab =
                upload_bf16_tile(dev, make_random_bf16(std::size_t{K} * N_AB, 412 + l * 10), ttnn::Shape({K, N_AB}));
            lw.o_qkv = ttnn::zeros(ttnn::Shape({1, 1, R, N_QKV}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            lw.o_z = ttnn::zeros(ttnn::Shape({1, 1, R, N_Z}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            lw.o_ab = ttnn::zeros(ttnn::Shape({1, 1, R, N_AB}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            lw.o_a = ttiom::dense::page_view(lw.o_ab, ttnn::Shape({1, 1, R, N_HEAD}), 0);
            lw.o_b = ttiom::dense::page_view(lw.o_ab, ttnn::Shape({1, 1, R, N_HEAD}), banks);
            layers.push_back(std::move(lw));
        }

        auto run_layer = [&](LayerW& lw) {
            const std::vector<GdnProjBlock> blks = {
                {lw.qkv, 0, N_QKV / 32, lw.o_qkv, 0},
                {lw.z, 0, N_Z / 32, lw.o_z, 0},
                {lw.ab, 0, 1, lw.o_a, 0},
                {lw.ab, banks, 1, lw.o_b, 0},
            };
            gdn_proj(x, blks, MathFidelity::HiFi4);
        };

        // Eager run across all 3 layers: compiles 1 program total.
        dev.clear_program_cache();
        const std::size_t cache_before = dev.num_program_cache_entries();
        for (std::uint32_t l = 0; l < 3; ++l) {
            run_layer(layers[l]);
        }
        CHECK(dev.num_program_cache_entries() - cache_before == 1);

        std::vector<std::vector<std::uint16_t>> eager_qkv(3), eager_z(3);
        std::vector<std::vector<std::uint32_t>> eager_a(3), eager_b(3);
        for (std::uint32_t l = 0; l < 3; ++l) {
            eager_qkv[l] = read_rm_bf16_bits(layers[l].o_qkv);
            eager_z[l] = read_rm_bf16_bits(layers[l].o_z);
            eager_a[l] = read_rm_fp32_bits(layers[l].o_a);
            eager_b[l] = read_rm_fp32_bits(layers[l].o_b);
        }

        // Zero outputs before trace capture/replay.
        for (auto& lw : layers) {
            ttnn::zeros_like(lw.o_qkv, std::nullopt, std::nullopt, std::nullopt, std::nullopt, lw.o_qkv);
            ttnn::zeros_like(lw.o_z, std::nullopt, std::nullopt, std::nullopt, std::nullopt, lw.o_z);
            ttnn::zeros_like(lw.o_ab, std::nullopt, std::nullopt, std::nullopt, std::nullopt, lw.o_ab);
        }
        tt::tt_metal::distributed::Synchronize(dev, std::nullopt);

        const std::size_t cache_before_trace = dev.num_program_cache_entries();
        const std::uint64_t dram_before = dev.allocator()->get_statistics(BufferType::DRAM).total_allocated_bytes;
        const std::uint64_t l1_before = dev.allocator()->get_statistics(BufferType::L1).total_allocated_bytes;

        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        for (std::uint32_t l = 0; l < 3; ++l) {
            run_layer(layers[l]);
        }
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

        const std::uint64_t dram_after_cap = dev.allocator()->get_statistics(BufferType::DRAM).total_allocated_bytes;
        const std::uint64_t l1_after_cap = dev.allocator()->get_statistics(BufferType::L1).total_allocated_bytes;
        CHECK(dram_after_cap == dram_before);
        CHECK(l1_after_cap == l1_before);

        ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
        ttnn::operations::trace::release_trace(&dev, tid);

        CHECK(dev.allocator()->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_before);
        CHECK(dev.allocator()->get_statistics(BufferType::L1).total_allocated_bytes == l1_before);
        CHECK(dev.num_program_cache_entries() == cache_before_trace);

        for (std::uint32_t l = 0; l < 3; ++l) {
            CHECK(count_diff_bits(read_rm_bf16_bits(layers[l].o_qkv), eager_qkv[l]) == 0);
            CHECK(count_diff_bits(read_rm_bf16_bits(layers[l].o_z), eager_z[l]) == 0);
            CHECK(count_diff_bits(read_rm_fp32_bits(layers[l].o_a), eager_a[l]) == 0);
            CHECK(count_diff_bits(read_rm_fp32_bits(layers[l].o_b), eager_b[l]) == 0);
        }
    }

    TEST_CASE("Q8Code reads five columns per core across the ring boundary at K=480") {
        auto& dev = ttiom::test::dense::device();
        constexpr unsigned k = 480, n = 2560;
        auto raw = raw_q8(k, n, 77);
        auto w = make_device_weight(dev, raw, k, n);
        auto vals = make_random_bf16(32 * k, 91);
        std::vector<float> xf(vals.begin(), vals.end());
        auto x = upload_bf16_tile(dev, vals, ttnn::Shape({1, 1, 32, k}));
        auto out = ttnn::zeros(ttnn::Shape({1, 1, 32, n}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const GdnProjBlock blocks[] = {
            {w.code, 0, n / 32, out, 0, WeightFormat::Q8Code, &w.scale, GdnProjWeightLayout::BankLocalNMajor}};
        gdn_proj(x, blocks, MathFidelity::HiFi4);
        const auto ref = ttiom::test::q8::reference_matmul(raw, k, n, xf, 32);
        CHECK(ttiom::test::q8::check_bound(read_rm_fp32(out), ref, 32, n).failures == 0);
    }

    TEST_CASE("Q8Code distinguishes a prefix from a padded whole weight of the same physical shape") {
        auto& dev = ttiom::test::dense::device();
        constexpr unsigned k = 256, cols = 17;
        auto vals = make_random_bf16(32 * k, 93);
        std::vector<float> xf(vals.begin(), vals.end());
        auto x = upload_bf16_tile(dev, vals, ttnn::Shape({1, 1, 32, k}));
        for (unsigned tiles : {24U, cols}) {
            CAPTURE(tiles);
            auto raw = raw_q8(k, tiles * 32, tiles);
            auto w = make_device_weight(dev, raw, k, tiles * 32);
            auto out = ttnn::zeros(ttnn::Shape({1, 1, 32, cols * 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            const GdnProjBlock blocks[] = {
                {w.code, 0, cols, out, 0, WeightFormat::Q8Code, &w.scale, GdnProjWeightLayout::BankLocalNMajor}};
            if (tiles == cols) {
                const unsigned widths[] = {tiles};
                gdn_proj(x, blocks, MathFidelity::HiFi4, 32, widths);
            } else {
                gdn_proj(x, blocks, MathFidelity::HiFi4);
            }
            const auto ref =
                ttiom::test::q8::reference_matmul(std::span(raw).first(cols * k * 34), k, cols * 32, xf, 32);
            CHECK(ttiom::test::q8::check_bound(read_rm_fp32(out), ref, 32, cols * 32).failures == 0);
        }
    }

    TEST_CASE("Q8Code slices follow uneven bank boundaries for compact and full reads") {
        auto& dev = ttiom::test::dense::device();
        constexpr unsigned k = 256, n = 17 * 32, first = 2, cols = 4;
        auto raw = raw_q8(k, n, 19);
        auto w = make_device_weight(dev, raw, k, n);
        auto vals = make_random_bf16(32 * k, 42);
        std::vector<float> xf(vals.begin(), vals.end());
        for (auto mc : {ttnn::DRAM_MEMORY_CONFIG, ttnn::L1_MEMORY_CONFIG}) {
            auto x = upload_bf16_tile(dev, vals, ttnn::Shape({1, 1, 32, k}), mc);
            auto out =
                ttnn::zeros(ttnn::Shape({1, 1, 32, cols * 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev), mc);
            std::vector<GdnProjBlock> blocks = {
                {w.code, first, cols, out, 0, WeightFormat::Q8Code, &w.scale, GdnProjWeightLayout::BankLocalNMajor}};
            const unsigned widths[] = {n / 32};
            for (unsigned rows : {1, 2, 3, 4, 32}) {
                gdn_proj(x, blocks, MathFidelity::HiFi4, rows, widths);
                auto ref = ttiom::test::q8::reference_matmul(
                    std::span(raw).subspan(first * k * 34, cols * k * 34),
                    k,
                    cols * 32,
                    std::span(xf).first(rows * k),
                    rows);
                auto got = read_rm_fp32(out);
                got.resize(rows * cols * 32);
                CHECK(ttiom::test::q8::check_bound(got, ref, rows, cols * 32).failures == 0);
            }
        }
    }

    TEST_CASE("Qwen Q8 projections round once and leave BF16 z and a/b controls unchanged") {
        auto& dev = ttiom::test::dense::device();
        constexpr unsigned k = 2048, q = 8192, z = 4096;
        constexpr auto nm = GdnProjWeightLayout::BankLocalNMajor;
        constexpr auto fmt = WeightFormat::Q8Code;
        auto vals = make_random_bf16(32 * k, 438);
        std::vector<float> xf(vals.begin(), vals.end());
        auto x = upload_bf16_tile(dev, vals, ttnn::Shape({1, 1, 32, k}));
        auto qr = raw_q8(k, q, 1), zr = raw_q8(k, z, 2);
        auto qw = make_device_weight(dev, qr, k, q), zw = make_device_weight(dev, zr, k, z);
        auto ab = upload_bf16_tile(dev, make_random_bf16(k * 64, 13), ttnn::Shape({k, 64}));
        auto bz = upload_bf16_tile(dev, make_random_bf16(k * z, 11), ttnn::Shape({k, z}));
        auto out = [&](unsigned n, DataType dt = DataType::FLOAT32) {
            return ttnn::zeros(ttnn::Shape({1, 1, 32, n}), dt, Layout::TILE, std::ref(dev));
        };
        auto a = out(32), b = out(32), oq = out(q), oz = out(z), rq = out(q, DataType::BFLOAT16),
             rz = out(z, DataType::BFLOAT16);
        std::vector<GdnProjBlock> plain = {{bz, 0, z / 32, rz, 0}, {ab, 0, 1, a, 0}, {ab, 1, 1, b, 0}};
        gdn_proj(x, plain, MathFidelity::HiFi4);
        auto av = read_rm_fp32_bits(a), bv = read_rm_fp32_bits(b);
        auto zv = read_rm_bf16_bits(rz);
        auto run = [&](const Tensor& qo, const Tensor& zo) {
            std::vector<GdnProjBlock> blocks = {
                {qw.code, 0, q / 32, qo, 0, fmt, &qw.scale, nm},
                {zw.code, 0, z / 32, zo, 0, fmt, &zw.scale, nm},
                {ab, 0, 1, a, 0},
                {ab, 1, 1, b, 0}};
            gdn_proj(x, blocks, MathFidelity::HiFi4);
        };
        ttnn::zeros_like(a, std::nullopt, std::nullopt, std::nullopt, std::nullopt, a);
        ttnn::zeros_like(b, std::nullopt, std::nullopt, std::nullopt, std::nullopt, b);
        run(oq, oz);
        CHECK(read_rm_fp32_bits(a) == av);
        CHECK(read_rm_fp32_bits(b) == bv);
        run(rq, rz);
        auto check = [&](const auto& raw, unsigned n, const Tensor& fp, const Tensor& bf) {
            auto ref = ttiom::test::q8::reference_matmul(raw, k, n, xf, 32);
            auto got = read_rm_fp32(fp);
            CHECK(ttiom::test::q8::check_bound(got, ref, 32, n).failures == 0);
            std::vector<bfloat16> rounded(got.begin(), got.end());
            auto bits = read_rm_bf16_bits(bf);
            CHECK(std::memcmp(bits.data(), rounded.data(), bits.size() * 2) == 0);
        };
        check(qr, q, oq, rq);
        check(zr, z, oz, rz);
        std::vector<GdnProjBlock> mixed = {
            {qw.code, 0, q / 32, oq, 0, fmt, &qw.scale, nm}, plain[0], plain[1], plain[2]};
        gdn_proj(x, mixed, MathFidelity::HiFi4);
        CHECK(read_rm_bf16_bits(rz) == zv);
        CHECK(read_rm_fp32_bits(a) == av);
        CHECK(read_rm_fp32_bits(b) == bv);

        // The bank-0 workers emit 15 single tiles before the eight BF16 z tiles.
        auto sliced = out(q - 64, DataType::BFLOAT16);
        const GdnProjBlock prefix_removed[] = {{qw.code, 2, q / 32 - 2, sliced, 0, fmt, &qw.scale, nm}, plain[0]};
        ttnn::zeros_like(rz, std::nullopt, std::nullopt, std::nullopt, std::nullopt, rz);
        gdn_proj(x, prefix_removed, MathFidelity::HiFi4);
        CHECK(read_rm_bf16_bits(rz) == zv);
        const auto full = read_rm_bf16_bits(rq);
        const auto got = read_rm_bf16_bits(sliced);
        for (unsigned row = 0; row < 32; ++row) {
            CHECK(std::equal(
                got.begin() + row * (q - 64), got.begin() + (row + 1) * (q - 64), full.begin() + row * q + 64));
        }
    }

    TEST_CASE("Three cached Q8 projections replay changed inputs, codes and scales without allocation") {
        auto& dev = ttiom::test::dense::device();
        constexpr unsigned k = 256, n = 512;
        struct Layer {
            Tensor x;
            DeviceQ8Weight w;
            Tensor out;
            std::vector<std::byte> raw;
            std::vector<float> vals;
        };
        std::vector<Layer> layers;
        for (unsigned i = 0; i < 7; ++i) {
            auto raw = raw_q8(k, n, i + 17);
            auto vals = make_random_bf16(32 * k, 90 + i);
            layers.push_back(
                {upload_bf16_tile(dev, vals, ttnn::Shape({1, 1, 32, k})),
                 make_device_weight(dev, raw, k, n),
                 ttnn::zeros(ttnn::Shape({1, 1, 32, n}), DataType::FLOAT32, Layout::TILE, std::ref(dev)),
                 raw,
                 std::vector<float>(vals.begin(), vals.end())});
        }
        auto run = [](const Layer& l) {
            std::vector<GdnProjBlock> blocks = {
                {l.w.code,
                 0,
                 n / 32,
                 l.out,
                 0,
                 WeightFormat::Q8Code,
                 &l.w.scale,
                 GdnProjWeightLayout::BankLocalNMajor}};
            gdn_proj(l.x, blocks, MathFidelity::HiFi4);
        };
        dev.clear_program_cache();
        auto& warm = layers[6];
        // Compile the independent copy programs before measuring GDN capture and replay.
        ttnn::copy(layers[1].x, layers[0].x);
        ttnn::copy(layers[1].w.code, layers[0].w.code);
        ttnn::copy(layers[1].w.scale, layers[0].w.scale);
        tt::tt_metal::distributed::Synchronize(dev, std::nullopt);
        std::vector<GdnProjBlock> plain = {
            {warm.w.code, 0, n / 32, warm.out, 0, WeightFormat::Bfp8B, nullptr, GdnProjWeightLayout::BankLocalNMajor}};
        gdn_proj(warm.x, plain, MathFidelity::HiFi4);
        auto count = dev.num_program_cache_entries();
        run(warm);
        REQUIRE(dev.num_program_cache_entries() == count + 1);
        auto bytes = [&](BufferType type) { return dev.allocator()->get_statistics(type).total_allocated_bytes; };
        auto dram = bytes(BufferType::DRAM), l1 = bytes(BufferType::L1);
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        for (unsigned i = 0; i < 3; ++i) {
            run(layers[i]);
        }
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
        CHECK(dev.num_program_cache_entries() == count + 1);
        CHECK(bytes(BufferType::DRAM) == dram);
        CHECK(bytes(BufferType::L1) == l1);
        for (unsigned i = 0; i < 3; ++i) {
            auto& src = layers[i + 3];
            auto& dst = layers[i];
            ttnn::copy(src.x, dst.x);
            ttnn::copy(src.w.code, dst.w.code);
            ttnn::copy(src.w.scale, dst.w.scale);
        }
        count = dev.num_program_cache_entries();
        ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
        ttnn::operations::trace::release_trace(&dev, tid);
        CHECK(dev.num_program_cache_entries() == count);
        CHECK(bytes(BufferType::DRAM) == dram);
        CHECK(bytes(BufferType::L1) == l1);
        for (unsigned i = 0; i < 3; ++i) {
            const auto& src = layers[i + 3];
            const auto ref = ttiom::test::q8::reference_matmul(src.raw, k, n, src.vals, 32);
            CHECK(ttiom::test::q8::check_bound(read_rm_fp32(layers[i].out), ref, 32, n).failures == 0);
        }
    }

    TEST_CASE("gdn_proj rejects invalid calls naming the offending block before enqueue") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 32;
        constexpr std::uint32_t K = 512;
        const std::uint32_t banks = dev.allocator()->get_num_banks(BufferType::DRAM);
        const std::uint32_t N_AB = (banks + 1) * 32;

        const Tensor x = ttnn::zeros(ttnn::Shape({1, 1, R, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor w = ttnn::zeros(ttnn::Shape({K, N_AB}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor out_ab = ttnn::zeros(ttnn::Shape({1, 1, R, N_AB}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor out_a = ttiom::dense::page_view(out_ab, ttnn::Shape({1, 1, R, 32}), 0);
        const Tensor out_b = ttiom::dense::page_view(out_ab, ttnn::Shape({1, 1, R, 32}), banks);

        auto expect_block_err = [&](std::span<const GdnProjBlock> blks, const std::string& substr) {
            try {
                gdn_proj(x, blks, MathFidelity::HiFi4);
                FAIL("expected std::invalid_argument");
            } catch (const std::invalid_argument& e) {
                CHECK(std::string(e.what()).find(substr) != std::string::npos);
            }
        };

        // Empty blocks.
        CHECK_THROWS_AS(gdn_proj(x, {}, MathFidelity::HiFi4), std::invalid_argument);

        // Wrong x dtype (fp32).
        const Tensor x_fp32 = ttnn::zeros(ttnn::Shape({1, 1, R, K}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const std::vector<GdnProjBlock> ok_blks = {{w, 0, 1, out_a, 0}, {w, banks, 1, out_b, 0}};
        CHECK_THROWS_AS(gdn_proj(x_fp32, ok_blks, MathFidelity::HiFi4), std::invalid_argument);

        // Column range past weight (block 1).
        const std::vector<GdnProjBlock> bad_range = {{w, 0, 1, out_a, 0}, {w, banks + 1, 1, out_b, 0}};
        expect_block_err(bad_range, "block 1");

        // Non-dividing in0_block_w (block 0).
        const std::vector<GdnProjBlock> bad_bw = {{w, 0, 1, out_a, 3}};
        expect_block_err(bad_bw, "block 0");

        // Aliasing outputs (same buffer: block 1 aliases block 0).
        const std::vector<GdnProjBlock> alias_same = {{w, 0, 1, out_a, 0}, {w, banks, 1, out_a, 0}};
        expect_block_err(alias_same, "block 1");

        // Aliasing overlapping page views (out_ab overlaps out_b).
        const std::vector<GdnProjBlock> alias_overlap = {{w, 0, banks + 1, out_ab, 0}, {w, banks, 1, out_b, 0}};
        expect_block_err(alias_overlap, "block 1");

        // ROW_MAJOR layout (block 0).
        const Tensor out_rm =
            ttnn::zeros(ttnn::Shape({1, 1, R, 32}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        const std::vector<GdnProjBlock> bad_layout = {{w, 0, 1, out_rm, 0}};
        expect_block_err(bad_layout, "block 0");

        // Wrong out shape (block 0).
        const Tensor out_wide = ttnn::zeros(ttnn::Shape({1, 1, R, 64}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const std::vector<GdnProjBlock> bad_shape = {{w, 0, 1, out_wide, 0}};
        expect_block_err(bad_shape, "block 0");

        constexpr auto nm = GdnProjWeightLayout::BankLocalNMajor;
        const auto pair = make_device_weight(dev, std::vector<std::byte>(34 * K / 32 * 256), K, 256);
        const auto other = make_device_weight(dev, std::vector<std::byte>(34 * K / 32 * 512), K, 512);
        std::vector<GdnProjBlock> q8 = {{pair.code, 0, 1, out_a, 0, WeightFormat::Q8Code, nullptr, nm}};
        expect_block_err(q8, "block 0");
        q8.front().scales = &other.scale;
        expect_block_err(q8, "block 0: invalid Q8Code scale");
        q8.front().scales = &x;
        expect_block_err(q8, "block 0: invalid Q8Code scale");
        q8.front().scales = &pair.scale;
        CHECK_THROWS_AS(gdn_proj(x, q8, MathFidelity::LoFi), std::invalid_argument);
        q8.front().weight_layout.reset();
        expect_block_err(q8, "explicit");
        q8.front().weight_layout = nm;
        q8.front().weight_format = WeightFormat::Bfp8B;
        expect_block_err(q8, "block 0");
        q8.front().weight_format.reset();
        expect_block_err(q8, "block 0");

        // Wrong weight dtype (FLOAT32) with and without explicit weight_format (block 0).
        const Tensor w_fp32 = ttnn::zeros(ttnn::Shape({K, N_AB}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const std::vector<GdnProjBlock> bad_w_dtype = {{w_fp32, 0, 1, out_a, 0}};
        expect_block_err(bad_w_dtype, "block 0");
        const std::vector<GdnProjBlock> bad_w_dtype_fmt = {{w_fp32, 0, 1, out_a, 0, WeightFormat::Bf16}};
        expect_block_err(bad_w_dtype_fmt, "block 0");

        // Wrong output dtype (BFLOAT8_B) (block 0).
        const Tensor out_bfp8 =
            ttnn::zeros(ttnn::Shape({1, 1, R, 32}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev));
        const std::vector<GdnProjBlock> bad_out_dtype = {{w, 0, 1, out_bfp8, 0}};
        expect_block_err(bad_out_dtype, "block 0");

        // Invalid weight memory (L1 interleaved) (block 0).
        const Tensor w_l1 =
            ttnn::zeros(ttnn::Shape({K, 32}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), ttnn::L1_MEMORY_CONFIG);
        const std::vector<GdnProjBlock> bad_w_mem = {{w_l1, 0, 1, out_a, 0}};
        expect_block_err(bad_w_mem, "block 0");

        // Host (mismatched-device) weight and out tensors (block 0).
        const Tensor w_host_t = w.cpu();
        const std::vector<GdnProjBlock> bad_w_dev = {{w_host_t, 0, 1, out_a, 0}};
        expect_block_err(bad_w_dev, "block 0");
        const Tensor out_host_t = out_a.cpu();
        const std::vector<GdnProjBlock> bad_out_dev = {{w, 0, 1, out_host_t, 0}};
        expect_block_err(bad_out_dev, "block 0");

        // Plain BankLocalNMajor logical width validation and non-BankLocalNMajor override rejection.
        auto expect_block_err_widths =
            [&](std::span<const GdnProjBlock> blks, std::span<const std::uint32_t> widths, const std::string& substr) {
                try {
                    gdn_proj(x, blks, MathFidelity::HiFi4, 32, widths);
                    FAIL("expected std::invalid_argument");
                } catch (const std::invalid_argument& e) {
                    CHECK(std::string(e.what()).find(substr) != std::string::npos);
                }
            };

        const auto info = dense_stream_device_info(dev);
        DenseStreamConfig nm_cfg;
        nm_cfg.layout = DenseStreamLayout::BankLocalNMajor;
        const std::uint32_t n24 = 3 * info.banks * 32;
        const auto nm_plan =
            plan_dense_stream(K, n24, info, nm_cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        const Tensor w_nm_inter = ttnn::zeros(ttnn::Shape({K, n24}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor w_nm = pack_device_weight_nmajor(dev, w_nm_inter, nm_plan);
        const Tensor out18 =
            ttnn::zeros(ttnn::Shape({1, 1, R, 18 * 32}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor out8 =
            ttnn::zeros(ttnn::Shape({1, 1, R, 8 * 32}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));

        // Logical width too small (< (nt_per_bank - 1) * banks + 1) and too large (> nt_per_bank * banks).
        const GdnProjBlock nm_blk8[] = {{w_nm, 0, 8, out8, 0}};
        const std::uint32_t too_small[] = {(3U - 1U) * info.banks};
        const std::uint32_t too_large[] = {3U * info.banks + 1U};
        expect_block_err_widths(nm_blk8, too_small, "block 0");
        expect_block_err_widths(nm_blk8, too_large, "block 0");

        // Non-zero logical_tiles on non-BankLocalNMajor block (Interleaved).
        const std::uint32_t inter_width[] = {1U};
        const GdnProjBlock inter_blk[] = {{w, 0, 1, out_a, 0}};
        expect_block_err_widths(inter_blk, inter_width, "block 0");

        // Range past resolved logical width (17).
        const std::uint32_t valid_padded[] = {17U};
        const GdnProjBlock nm_past_cols[] = {{w_nm, 0, 18, out18, 0}};
        const GdnProjBlock nm_past_first[] = {{w_nm, 10, 8, out8, 0}};
        expect_block_err_widths(nm_past_cols, valid_padded, "block 0");
        expect_block_err_widths(nm_past_first, valid_padded, "block 0");
    }

    TEST_CASE("gdn_proj mixed-fidelity single launch and Direct16c L1 x match DRAM bitwise across M_live and formats") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t R = 32;
        constexpr std::uint32_t K = 2048;
        constexpr std::uint32_t N_QKV = 512;
        constexpr std::uint32_t N_Z = 256;
        constexpr std::uint32_t N_HEAD = 32;
        const std::uint32_t banks = info.banks;
        const std::uint32_t N_AB = (banks + 1) * N_HEAD;

        const auto x_host = make_random_bf16(std::size_t{R} * K, 701);
        const auto w_qkv_host = make_random_bf16(std::size_t{K} * N_QKV, 702);
        const auto w_z_host = make_random_bf16(std::size_t{K} * N_Z, 703);
        const auto w_ab_host = make_random_bf16(std::size_t{K} * N_AB, 704);

        const Tensor x_dram = upload_bf16_tile(dev, x_host, ttnn::Shape({1, 1, R, K}));
        const Tensor x_l1 = ttnn::to_memory_config(x_dram, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
        const Tensor w_ab = upload_bf16_tile(dev, w_ab_host, ttnn::Shape({K, N_AB}));

        DenseStreamConfig nm_cfg;
        nm_cfg.layout = DenseStreamLayout::BankLocalNMajor;
        const auto pack_nm = [&](const std::vector<bfloat16>& h, std::uint32_t n, DataType dt) {
            const Tensor w_inter = convert_weight(upload_bf16_tile(dev, h, ttnn::Shape({K, n})), dt, MemoryConfig{});
            const auto plan = plan_dense_stream(K, n, info, nm_cfg, DataType::BFLOAT16, dt, DataType::BFLOAT16);
            return pack_device_weight_nmajor(dev, w_inter, plan);
        };

        const Tensor w_qkv_bf16 = pack_nm(w_qkv_host, N_QKV, DataType::BFLOAT16);
        const Tensor w_z_bf16 = pack_nm(w_z_host, N_Z, DataType::BFLOAT16);
        const Tensor w_qkv_bfp8 = pack_nm(w_qkv_host, N_QKV, DataType::BFLOAT8_B);
        const Tensor w_z_bfp8 = pack_nm(w_z_host, N_Z, DataType::BFLOAT8_B);
        const auto w_qkv_q8 = make_device_weight(dev, raw_q8(K, N_QKV, 705), K, N_QKV);
        const auto w_z_q8 = make_device_weight(dev, raw_q8(K, N_Z, 706), K, N_Z);

        auto alloc_outs = [&]() {
            struct Outs {
                Tensor qkv, z, ab, a, b;
            };
            Tensor qkv = ttnn::zeros(ttnn::Shape({1, 1, R, N_QKV}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            Tensor z = ttnn::zeros(ttnn::Shape({1, 1, R, N_Z}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            Tensor ab = ttnn::zeros(ttnn::Shape({1, 1, R, N_AB}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            Tensor a = ttiom::dense::page_view(ab, ttnn::Shape({1, 1, R, N_HEAD}), 0);
            Tensor b = ttiom::dense::page_view(ab, ttnn::Shape({1, 1, R, N_HEAD}), banks);
            return Outs{std::move(qkv), std::move(z), std::move(ab), std::move(a), std::move(b)};
        };

        auto check_prefix_bf16 = [](const Tensor& got, const Tensor& ref, std::uint32_t m_live, std::uint32_t cols) {
            auto g = read_rm_bf16_bits(got);
            auto r = read_rm_bf16_bits(ref);
            const std::size_t n = std::size_t{m_live} * cols;
            g.resize(n);
            r.resize(n);
            CHECK(count_diff_bits(g, r) == 0);
        };
        auto check_prefix_fp32 = [](const Tensor& got, const Tensor& ref, std::uint32_t m_live, std::uint32_t cols) {
            auto g = read_rm_fp32_bits(got);
            auto r = read_rm_fp32_bits(ref);
            const std::size_t n = std::size_t{m_live} * cols;
            g.resize(n);
            r.resize(n);
            CHECK(count_diff_bits(g, r) == 0);
        };

        // (a) Single-call bfp8_b HiFi2 stream + bf16 HiFi4 ctrl matches two separate calls bitwise.
        {
            const auto sep = alloc_outs();
            const std::array<GdnProjBlock, 2> stream_blks = {{
                {w_qkv_bfp8,
                 0,
                 N_QKV / 32,
                 sep.qkv,
                 0,
                 WeightFormat::Bfp8B,
                 nullptr,
                 GdnProjWeightLayout::BankLocalNMajor},
                {w_z_bfp8, 0, N_Z / 32, sep.z, 0, WeightFormat::Bfp8B, nullptr, GdnProjWeightLayout::BankLocalNMajor},
            }};
            const std::array<GdnProjBlock, 2> ctrl_blks = {{
                {w_ab, 0, 1, sep.a, 0, WeightFormat::Bf16, nullptr, GdnProjWeightLayout::Interleaved},
                {w_ab, banks, 1, sep.b, 0, WeightFormat::Bf16, nullptr, GdnProjWeightLayout::Interleaved},
            }};
            gdn_proj(x_dram, stream_blks, MathFidelity::HiFi2, 1);
            gdn_proj(x_dram, ctrl_blks, MathFidelity::HiFi4, 1);

            const auto fused = alloc_outs();
            const std::array<GdnProjBlock, 4> fused_blks = {{
                {w_qkv_bfp8,
                 0,
                 N_QKV / 32,
                 fused.qkv,
                 0,
                 WeightFormat::Bfp8B,
                 nullptr,
                 GdnProjWeightLayout::BankLocalNMajor,
                 MathFidelity::HiFi2},
                {w_z_bfp8,
                 0,
                 N_Z / 32,
                 fused.z,
                 0,
                 WeightFormat::Bfp8B,
                 nullptr,
                 GdnProjWeightLayout::BankLocalNMajor,
                 MathFidelity::HiFi2},
                {w_ab,
                 0,
                 1,
                 fused.a,
                 0,
                 WeightFormat::Bf16,
                 nullptr,
                 GdnProjWeightLayout::Interleaved,
                 MathFidelity::HiFi4},
                {w_ab,
                 banks,
                 1,
                 fused.b,
                 0,
                 WeightFormat::Bf16,
                 nullptr,
                 GdnProjWeightLayout::Interleaved,
                 MathFidelity::HiFi4},
            }};
            gdn_proj(x_dram, fused_blks, MathFidelity::HiFi4, 1);

            check_prefix_bf16(fused.qkv, sep.qkv, 1, N_QKV);
            check_prefix_bf16(fused.z, sep.z, 1, N_Z);
            check_prefix_fp32(fused.a, sep.a, 1, N_HEAD);
            check_prefix_fp32(fused.b, sep.b, 1, N_HEAD);
        }

        // (b) L1-sharded x matches DRAM x bitwise across M_live = 1..4, 32 and bf16 / bfp8_b / Q8Code.
        struct FmtCase {
            const char* name;
            const Tensor* w_qkv;
            const Tensor* w_z;
            const Tensor* s_qkv;
            const Tensor* s_z;
            WeightFormat fmt;
            MathFidelity stream_fid;
        };
        const std::array<FmtCase, 3> fmt_cases = {{
            {"bf16", &w_qkv_bf16, &w_z_bf16, nullptr, nullptr, WeightFormat::Bf16, MathFidelity::HiFi4},
            {"bfp8_b", &w_qkv_bfp8, &w_z_bfp8, nullptr, nullptr, WeightFormat::Bfp8B, MathFidelity::HiFi2},
            {"q8",
             &w_qkv_q8.code,
             &w_z_q8.code,
             &w_qkv_q8.scale,
             &w_z_q8.scale,
             WeightFormat::Q8Code,
             MathFidelity::HiFi4},
        }};

        for (const auto& fc : fmt_cases) {
            for (const std::uint32_t m_live : {1U, 2U, 3U, 4U, 6U, 8U, 16U, 32U}) {
                CAPTURE(fc.name);
                CAPTURE(m_live);
                const auto ref = alloc_outs();
                const auto got = alloc_outs();
                const auto run_with = [&](const Tensor& x_in, const auto& out) {
                    const std::array<GdnProjBlock, 4> blks = {{
                        {*fc.w_qkv,
                         0,
                         N_QKV / 32,
                         out.qkv,
                         0,
                         fc.fmt,
                         fc.s_qkv,
                         GdnProjWeightLayout::BankLocalNMajor,
                         fc.stream_fid},
                        {*fc.w_z,
                         0,
                         N_Z / 32,
                         out.z,
                         0,
                         fc.fmt,
                         fc.s_z,
                         GdnProjWeightLayout::BankLocalNMajor,
                         fc.stream_fid},
                        {w_ab,
                         0,
                         1,
                         out.a,
                         0,
                         WeightFormat::Bf16,
                         nullptr,
                         GdnProjWeightLayout::Interleaved,
                         MathFidelity::HiFi4},
                        {w_ab,
                         banks,
                         1,
                         out.b,
                         0,
                         WeightFormat::Bf16,
                         nullptr,
                         GdnProjWeightLayout::Interleaved,
                         MathFidelity::HiFi4},
                    }};
                    gdn_proj(x_in, blks, MathFidelity::HiFi4, m_live);
                };
                run_with(x_dram, ref);
                run_with(x_l1, got);

                check_prefix_bf16(got.qkv, ref.qkv, m_live, N_QKV);
                check_prefix_bf16(got.z, ref.z, m_live, N_Z);
                check_prefix_fp32(got.a, ref.a, m_live, N_HEAD);
                check_prefix_fp32(got.b, ref.b, m_live, N_HEAD);
            }
        }
    }
}
