// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_gdn_proj assigns disjoint control and stream cores and exact k_start") {
        const auto dev = p150a_device();
        const auto blocks = qwen_gdn_blocks();
        const GdnProjPlan plan = plan_gdn_proj(2048, blocks, dev);

        REQUIRE(plan.ctrl_cores.size() == 2);
        REQUIRE(plan.stream_cores.size() == 16);
        REQUIRE(plan.all_cores.size() == 18);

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
}

TEST_SUITE("device") {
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

        // Q8Code hook: rejects missing scales and deferred decode naming block 0.
        const Tensor w_bfp8 = ttnn::zeros(ttnn::Shape({K, N_AB}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev));
        const std::vector<GdnProjBlock> q8_no_scales = {{w_bfp8, 0, 1, out_a, 0, WeightFormat::Q8Code, nullptr}};
        expect_block_err(q8_no_scales, "block 0");
        const std::vector<GdnProjBlock> q8_with_scales = {{w_bfp8, 0, 1, out_a, 0, WeightFormat::Q8Code, &x}};
        expect_block_err(q8_with_scales, "block 0");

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
    }
}
