// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "dense/compute_config.hpp"
#include "dense/tensor_helpers.hpp"
#include "device_fixture.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ops/gr_up_mix/plan.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/hc_pre.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

using namespace ttiom::ops;
using namespace ttiom::ops::detail;
using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::HostBuffer;
using tt::tt_metal::Layout;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorMemoryLayout;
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

std::vector<float> make_random_floats(std::size_t n, std::uint32_t seed, float scale = 0.25F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, scale);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

Tensor upload_tile_tensor(
    ttnn::MeshDevice& dev,
    const std::vector<float>& vals,
    std::uint32_t rows,
    std::uint32_t cols,
    DataType dt,
    const MemoryConfig& mc = MemoryConfig{}) {
    const TensorSpec fp32_spec(
        ttnn::Shape({1, 1, rows, cols}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{}));
    Tensor t = Tensor::from_vector(vals, fp32_spec, &dev);
    if (dt != DataType::FLOAT32) {
        t = ttnn::typecast(t, dt);
    }
    if (mc != MemoryConfig{}) {
        t = ttnn::to_memory_config(t, mc);
    }
    return t;
}

Tensor alloc_tile_tensor(
    ttnn::MeshDevice& dev, std::uint32_t rows, std::uint32_t cols, DataType dt, const MemoryConfig& mc) {
    return ttnn::zeros(ttnn::Shape({1, 1, rows, cols}), dt, Layout::TILE, std::ref(dev), mc);
}

std::vector<float> read_row_major_fp32(const Tensor& t) {
    Tensor rm = ttnn::to_layout(ttnn::typecast(t, DataType::FLOAT32), Layout::ROW_MAJOR);
    return rm.to_vector<float>();
}

std::vector<std::uint16_t> read_row_major_bf16_bits(const Tensor& t) {
    Tensor rm = ttnn::to_layout(t, Layout::ROW_MAJOR);
    const auto vals = rm.to_vector<bfloat16>();
    std::vector<std::uint16_t> bits(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bits[i] = std::bit_cast<std::uint16_t>(vals[i]);
    }
    return bits;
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

Tensor pack_w_up_nmajor(ttnn::MeshDevice& dev, const Tensor& w_interleaved) {
    const auto info = dense_stream_device_info(dev);
    DenseStreamConfig ds_cfg;
    ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
    ds_cfg.placement = DenseStreamPlacement::Direct16c;
    const DenseStreamPlan plan = plan_dense_stream(
        kGrUpMixK, kGrUpMixN, info, ds_cfg, DataType::FLOAT32, w_interleaved.dtype(), DataType::FLOAT32);
    const std::size_t tile_bytes = detail::dense_stream_tile_bytes(w_interleaved.dtype());
    std::vector<std::byte> raw = extract_raw_tile_bytes(w_interleaved);
    pack_bank_local_nmajor_inplace(raw, tile_bytes, plan.kt, plan.nt, plan.banks);
    const MemoryConfig w_mc = weight_memory_config(plan, dev);
    const ttnn::Shape packed_shape({1, 1, plan.nt_per_bank * 32U, plan.banks * plan.k});
    return upload_raw_tile_bytes(dev, std::move(raw), packed_shape, w_interleaved.dtype(), w_mc);
}

struct Q8Up {
    Tensor code, scales;
    std::vector<float> weights;
};

Q8Up make_q8_up(ttnn::MeshDevice& dev, unsigned seed, bool invert = false) {
    const auto plan = plan_q8_code_matmul(kGrUpMixK, kGrUpMixN, dense_stream_device_info(dev));
    const auto& g = plan.geometry;
    std::vector<std::byte> raw(g.n * g.kt * kQ8BlockBytes), code(g.padded_code_bytes);
    std::vector<uint16_t> scales(g.padded_scale_bytes / 2);
    std::vector<float> weights(g.k * g.n);
    std::mt19937 rng(seed);
    for (unsigned n = 0; n < g.n; ++n) {
        for (unsigned k = 0; k < g.kt; ++k) {
            auto* block = raw.data() + (n * g.kt + k) * kQ8BlockBytes;
            const unsigned mant = (n * 157 + k * 353 + n / 32 * 83) % 1024;
            const bool neg = ((n + k) % 3 == 0) != invert;
            const uint16_t bits = (neg ? 0x8000 : 0) | (k == 0 ? 0 : 0x1400) | mant;
            std::memcpy(block, &bits, 2);
            const float d = std::ldexp(float(k == 0 ? mant : 1024 + mant), k == 0 ? -24 : -20) * (neg ? -1 : 1);
            for (unsigned j = 0; j < 32; ++j) {
                const int q = int(rng() % 255) - 127;
                block[2 + j] = std::byte(q);
                weights[(32 * k + j) * g.n + n] = d * q;
            }
        }
    }
    REQUIRE_FALSE(
        pack_q8_0_bank_local(raw, g.k, g.n, g.banks, code, std::as_writable_bytes(std::span(scales))).has_value());
    const auto mc = q8_code_scale_memory_config(plan, dev);
    const TensorSpec spec(
        ttnn::Shape({1, 1, 32, 2048}), TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), mc));
    return {
        upload_raw_tile_bytes(
            dev,
            std::move(code),
            ttnn::Shape({1, 1, 1024, 2048}),
            DataType::BFLOAT8_B,
            q8_code_weight_memory_config(plan, dev)),
        Tensor(HostBuffer(std::move(scales)), spec).to_device(&dev, mc),
        std::move(weights)};
}

// Reference composite matching src/model/dense/gr.cpp lines 138-147.
std::pair<Tensor, Tensor> run_composite_ref(
    ttnn::MeshDevice& dev, const Tensor& act_dram, const Tensor& xn_dram, const Tensor& w_up_dram) {
    const auto compute = ttiom::dense::matmul_config(MathFidelity::HiFi4);
    Tensor g = alloc_tile_tensor(dev, 32, 8192, DataType::FLOAT32, MemoryConfig{});
    ttnn::matmul(
        act_dram,
        w_up_dram,
        false,
        false,
        std::nullopt,
        DataType::FLOAT32,
        std::nullopt,
        std::nullopt,
        compute,
        std::nullopt,
        std::nullopt,
        g);
    ttnn::sigmoid(
        g,
        static_cast<int>(ttnn::operations::unary::VecMode::RC),
        ttnn::operations::unary::SigmoidMode::ACCURATE,
        std::nullopt,
        g);
    ttnn::multiply(g, xn_dram, DataType::FLOAT32, std::nullopt, g);

    // Quarter mix tensor for ops::hc_pre: [1, 1, 32, 4 * 32], column 0 of each 32-col tile = 0.25f.
    std::vector<float> q_host(std::size_t{32} * 128, 0.0F);
    for (std::uint32_t r = 0; r < 32; ++r) {
        for (std::uint32_t s = 0; s < 4; ++s) {
            q_host[std::size_t{r} * 128 + s * 32] = 0.25F;
        }
    }
    const Tensor quarter = upload_tile_tensor(dev, q_host, 32, 128, DataType::FLOAT32);
    Tensor x32 = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, MemoryConfig{});
    hc_pre(g, quarter, x32);
    Tensor x16 = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, MemoryConfig{});
    ttnn::typecast(x32, DataType::BFLOAT16, std::nullopt, x16);
    return {x32, x16};
}

// Independent host FP64 reference over rows [0, m_live).
std::vector<float> host_gr_up_mix_fp64(
    const std::vector<float>& act,
    const std::vector<float>& xn,
    const std::vector<float>& w_dequant,
    std::uint32_t m_live) {
    std::vector<float> out(std::size_t{m_live} * kGrUpMixOutCols, 0.0F);
    std::vector<double> dots(kGrUpMixN);
    for (std::uint32_t r = 0; r < m_live; ++r) {
        std::fill(dots.begin(), dots.end(), 0.0);
        const float* act_r = act.data() + std::size_t{r} * kGrUpMixK;
        for (std::uint32_t k = 0; k < kGrUpMixK; ++k) {
            const double a = static_cast<double>(act_r[k]);
            const float* w_k = w_dequant.data() + std::size_t{k} * kGrUpMixN;
            for (std::uint32_t col = 0; col < kGrUpMixN; ++col) {
                dots[col] += a * static_cast<double>(w_k[col]);
            }
        }
        const float* xn_r = xn.data() + std::size_t{r} * kGrUpMixN;
        float* out_r = out.data() + std::size_t{r} * kGrUpMixOutCols;
        for (std::uint32_t c = 0; c < kGrUpMixOutCols; ++c) {
            double acc = 0.0;
            for (std::uint32_t s = 0; s < kGrUpMixStreams; ++s) {
                const std::uint32_t col = s * kGrUpMixOutCols + c;
                const double g = 1.0 / (1.0 + std::exp(-dots[col]));
                acc += 0.25 * g * static_cast<double>(xn_r[col]);
            }
            out_r[c] = static_cast<float>(acc);
        }
    }
    return out;
}

bool bitwise_equal_f32(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

double relative_l2(const std::vector<float>& got, const std::vector<float>& ref, std::uint32_t m_live) {
    const std::size_t n = std::size_t{m_live} * kGrUpMixOutCols;
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        err_sq += d * d;
        ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(err_sq / std::max(ref_sq, 1e-30));
}

MemoryConfig make_width_sharded_l1(std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t shard_w) {
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(
            CoreRangeSet(CoreRange({0, 0}, {grid_x - 1, grid_y - 1})), {32, shard_w}, ShardOrientation::ROW_MAJOR));
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("gr_up_mix_output_l1_memory_config produces Direct16c 16-core [32, 128] L1 WIDTH_SHARDED") {
        const auto dev = p150a_device();
        const auto expected_cores = select_cores(dev, DenseStreamPlacement::Direct16c, 2);

        for (const DataType dt : {DataType::BFLOAT16, DataType::FLOAT32}) {
            const auto mc = gr_up_mix_output_l1_memory_config(dev, dt);
            CHECK(mc.buffer_type() == BufferType::L1);
            CHECK(mc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED);
            REQUIRE(mc.shard_spec().has_value());
            CHECK(mc.shard_spec()->shape[0] == 32);
            CHECK(mc.shard_spec()->shape[1] == 128);
            CHECK(mc.shard_spec()->grid.num_cores() == 16);
            const auto cores = tt::tt_metal::corerange_to_cores(mc.shard_spec()->grid, std::nullopt, true);
            REQUIRE(cores.size() == 16);
            std::set<std::pair<std::size_t, std::size_t>> got;
            std::set<std::pair<std::size_t, std::size_t>> exp;
            for (const auto& c : cores) {
                got.emplace(c.x, c.y);
            }
            for (const auto& c : expected_cores) {
                exp.emplace(c.x, c.y);
            }
            CHECK(got == exp);
        }

        CHECK_THROWS_AS(gr_up_mix_output_l1_memory_config(dev, DataType::BFLOAT8_B), std::invalid_argument);
        CHECK_THROWS_AS(gr_up_mix_output_l1_memory_config(dev, DataType::UINT32), std::invalid_argument);
    }

    TEST_CASE("plan_gr_up_mix maps every (stream, output_tile) pair and combiner output tile bijectively") {
        const auto dev = p150a_device();
        const GrUpMixConfig cfg{};
        const auto p = plan_gr_up_mix(dev, cfg, DataType::BFLOAT16);

        CHECK(p.banks == 8);
        CHECK(p.cores_per_bank == 2);
        CHECK(p.total_cores == 16);
        CHECK(p.kt == 8);
        CHECK(p.nt == 256);
        CHECK(p.nt_per_bank == 32);
        CHECK(p.nt_per_core == 16);
        CHECK(p.out_tiles_per_core == 4);
        CHECK(p.cores.size() == 16);
        CHECK(p.cb_bytes <= dev.l1_available_bytes);
        CHECK(p.cb_bytes <= (384ULL << 10));
        CHECK(p.pack_bf16);
        CHECK_FALSE(p.pack_fp32);

        std::array<std::array<int, 64>, 4> seen_phase1{};
        std::array<int, 64> seen_phase2{};
        for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
            const std::uint32_t b = p.core_bank[cid];
            const std::uint32_t s = p.core_stream[cid];
            const std::uint32_t ns = p.core_n_start[cid];
            const std::uint32_t ne = p.core_n_end[cid];
            REQUIRE(b < 8);
            REQUIRE(s < 4);
            CHECK(ne - ns == 16);
            CHECK(s == b / 2);
            for (std::uint32_t nl = ns; nl < ne; ++nl) {
                const std::uint32_t g = b * 32 + nl;
                CHECK(g / 64 == s);
                const std::uint32_t u = g % 64;
                CHECK(u == p.core_u_start[cid] + (nl - ns));
                seen_phase1[s][u]++;
            }
            for (std::uint32_t lu = 0; lu < p.out_tiles_per_core; ++lu) {
                const std::uint32_t u = p.core_out_u_start[cid] + lu;
                REQUIRE(u < 64);
                seen_phase2[u]++;
            }
        }
        for (std::uint32_t s = 0; s < 4; ++s) {
            for (std::uint32_t u = 0; u < 64; ++u) {
                CHECK(seen_phase1[s][u] == 1);
            }
        }
        for (std::uint32_t u = 0; u < 64; ++u) {
            CHECK(seen_phase2[u] == 1);
        }
    }

    TEST_CASE("plan_gr_up_mix validates output flags, mirror dtype, weight formats, and L1 budget") {
        const auto dev = p150a_device();

        GrUpMixConfig none_cfg;
        none_cfg.emit_bf16 = false;
        none_cfg.emit_fp32 = false;
        CHECK_THROWS_AS(plan_gr_up_mix(dev, none_cfg, DataType::BFLOAT16), std::invalid_argument);

        GrUpMixConfig mirror_fp32_cfg;
        mirror_fp32_cfg.emit_bf16 = true;
        mirror_fp32_cfg.emit_fp32 = false;
        mirror_fp32_cfg.mirror_dram = true;
        const auto pm = plan_gr_up_mix(dev, mirror_fp32_cfg, DataType::BFLOAT16, DataType::FLOAT32);
        CHECK(pm.pack_bf16);
        CHECK(pm.pack_fp32);

        CHECK_THROWS_AS(plan_gr_up_mix(dev, mirror_fp32_cfg, DataType::BFLOAT16, std::nullopt), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_gr_up_mix(dev, mirror_fp32_cfg, DataType::BFLOAT16, DataType::BFLOAT8_B), std::invalid_argument);

        const auto p_bfp8 = plan_gr_up_mix(dev, {}, DataType::BFLOAT8_B);
        CHECK(p_bfp8.weight_format == WeightFormat::Bfp8B);
        const auto p_bfp4 = plan_gr_up_mix(dev, {}, DataType::BFLOAT4_B);
        CHECK(p_bfp4.weight_format == WeightFormat::Bfp4B);

        GrUpMixConfig q8_cfg;
        q8_cfg.weight_format = WeightFormat::Q8Code;
        CHECK_THROWS_AS(plan_gr_up_mix(dev, q8_cfg, DataType::BFLOAT8_B), std::invalid_argument);
        CHECK_THROWS_AS(plan_gr_up_mix(dev, q8_cfg, DataType::BFLOAT16), std::invalid_argument);

        GrUpMixConfig mismatch_cfg;
        mismatch_cfg.weight_format = WeightFormat::Bfp8B;
        CHECK_THROWS_AS(plan_gr_up_mix(dev, mismatch_cfg, DataType::BFLOAT16), std::invalid_argument);

        auto tiny_dev = dev;
        tiny_dev.l1_available_bytes = 64ULL << 10;
        CHECK_THROWS_AS(plan_gr_up_mix(tiny_dev, {}, DataType::BFLOAT16), std::invalid_argument);

        auto bad_banks = dev;
        bad_banks.banks = 4;
        bad_banks.optimal_dram_workers.resize(4);
        CHECK_THROWS_AS(plan_gr_up_mix(bad_banks, {}, DataType::BFLOAT16), std::invalid_argument);
    }

    TEST_CASE("Q8Code requires paired strips, HiFi4 and space for raw and expanded scales") {
        auto dev = p150a_device();
        GrUpMixConfig cfg{.emit_fp32 = true, .weight_format = WeightFormat::Q8Code};
        const ttnn::Shape shape({1, 1, 32, 2048});
        auto plan = [&](unsigned m, const ttnn::Shape& scales) {
            return plan_gr_up_mix(dev, cfg, DataType::BFLOAT8_B, std::nullopt, m, scales);
        };
        for (unsigned m : {1U, 16U}) {
            dev = p150a_device();
            const auto bytes = plan(m, shape).cb_bytes;
            auto plain = cfg;
            plain.weight_format.reset();
            CHECK(
                bytes == plan_gr_up_mix(dev, plain, DataType::BFLOAT8_B, std::nullopt, m).cb_bytes + 8192 + 32 * 4096);
            dev.l1_available_bytes = bytes - 1;
            CHECK_THROWS_AS(plan(m, shape), std::invalid_argument);
        }
        dev = p150a_device();
        CHECK_THROWS_AS(plan(1, ttnn::Shape({1, 1, 64, 1024})), std::invalid_argument);
        cfg.fidelity = MathFidelity::HiFi2;
        CHECK_THROWS_AS(plan(1, shape), std::invalid_argument);
        cfg.fidelity = MathFidelity::HiFi4;
        cfg.weight_format.reset();
        CHECK_THROWS_AS(plan(1, shape), std::invalid_argument);
        cfg.weight_format = WeightFormat::Bfp8B;
        CHECK_THROWS_AS(plan(1, shape), std::invalid_argument);
    }

    TEST_CASE("plan_gr_up_mix multi-row pins full weight slice in L1 and validates m_tiles and L1 budget") {
        const auto dev = p150a_device();
        GrUpMixConfig cfg{.emit_bf16 = true, .emit_fp32 = true};
        const auto p = plan_gr_up_mix(dev, cfg, DataType::BFLOAT16, std::nullopt, 16);
        CHECK(p.m_tiles == 16);
        CHECK(p.cb_bytes <= 680ULL * 1024ULL);
        CHECK(p.cb_bytes <= dev.l1_available_bytes);

        CHECK_THROWS_AS(plan_gr_up_mix(dev, cfg, DataType::BFLOAT16, std::nullopt, 0), std::invalid_argument);

        auto tiny_dev = dev;
        tiny_dev.l1_available_bytes = 400ULL * 1024ULL;
        CHECK_THROWS_AS(plan_gr_up_mix(tiny_dev, cfg, DataType::BFLOAT16, std::nullopt, 2), std::invalid_argument);
    }
}

TEST_SUITE("device") {
    TEST_CASE("bf16/HiFi4 matches composite and FP64 across output modes and L1/DRAM I/O") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        const auto act_host = make_random_floats(std::size_t{32} * kGrUpMixK, 101, 0.35F);
        const auto xn_host = make_random_floats(std::size_t{32} * kGrUpMixN, 202, 0.50F);
        const auto w_host = make_random_floats(std::size_t{kGrUpMixK} * kGrUpMixN, 303, 0.15F);

        const Tensor act_dram = upload_tile_tensor(dev, act_host, 32, kGrUpMixK, DataType::FLOAT32);
        const Tensor xn_dram = upload_tile_tensor(dev, xn_host, 32, kGrUpMixN, DataType::FLOAT32);
        const Tensor w_dram = upload_tile_tensor(dev, w_host, kGrUpMixK, kGrUpMixN, DataType::BFLOAT16);
        const Tensor w_packed = pack_w_up_nmajor(dev, w_dram);

        const auto [ref_x32_t, ref_x16_t] = run_composite_ref(dev, act_dram, xn_dram, w_dram);
        const auto ref_x32 = read_row_major_fp32(ref_x32_t);
        const auto ref_x16_bits = read_row_major_bf16_bits(ref_x16_t);
        const auto w_dequant = read_row_major_fp32(w_dram);
        const auto ref_fp64 = host_gr_up_mix_fp64(act_host, xn_host, w_dequant, 32);

        const MemoryConfig mc_bf16_l1 = gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16);
        const MemoryConfig mc_fp32_l1 = gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32);

        auto check_fp32 = [&](const Tensor& got_t) {
            const auto got = read_row_major_fp32(got_t);
            REQUIRE(got.size() == ref_x32.size());
            const double rl2_fp64 = relative_l2(got, ref_fp64, 32);
            const double rl2_comp = relative_l2(got, ref_x32, 32);
            INFO("fp32 rel_l2_vs_fp64=" << rl2_fp64 << " rel_l2_vs_composite=" << rl2_comp);
            CHECK(rl2_fp64 < 1e-3);
            CHECK(rl2_comp < 1e-5);
        };

        auto check_bf16 = [&](const Tensor& got_t) {
            const auto got_bits = read_row_major_bf16_bits(got_t);
            REQUIRE(got_bits.size() == ref_x16_bits.size());
            const auto got_f = read_row_major_fp32(got_t);
            const double rl2_fp64 = relative_l2(got_f, ref_fp64, 32);
            const double rl2_comp = relative_l2(got_f, ref_x32, 32);
            INFO("bf16 rel_l2_vs_fp64=" << rl2_fp64 << " rel_l2_vs_composite=" << rl2_comp);
            CHECK(rl2_fp64 < 3e-3);
            CHECK(rl2_comp < 3e-3);
        };

        // 1. All valid emit_bf16 / emit_fp32 / mirror_dram combinations on DRAM I/O.
        struct ModeCase {
            bool emit_bf16;
            bool emit_fp32;
            bool mirror_dram;
            DataType mirror_dt;
            bool l1_out;
        };
        const std::vector<ModeCase> cases = {
            {true, false, false, DataType::BFLOAT16, false},
            {false, true, false, DataType::FLOAT32, false},
            {true, true, false, DataType::BFLOAT16, false},
            {true, false, true, DataType::BFLOAT16, true},
            {true, false, true, DataType::FLOAT32, true},
            {false, true, true, DataType::BFLOAT16, true},
            {false, true, true, DataType::FLOAT32, true},
            {true, true, true, DataType::BFLOAT16, true},
            {true, true, true, DataType::FLOAT32, true},
        };

        for (const auto& c : cases) {
            GrUpMixConfig cfg{
                .emit_bf16 = c.emit_bf16,
                .emit_fp32 = c.emit_fp32,
                .mirror_dram = c.mirror_dram,
                .fidelity = MathFidelity::HiFi4,
            };
            std::optional<Tensor> x16;
            std::optional<Tensor> x32;
            std::optional<Tensor> mir;
            if (c.emit_bf16) {
                x16 = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, c.l1_out ? mc_bf16_l1 : MemoryConfig{});
            }
            if (c.emit_fp32) {
                x32 = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, c.l1_out ? mc_fp32_l1 : MemoryConfig{});
            }
            if (c.mirror_dram) {
                mir = alloc_tile_tensor(dev, 32, 2048, c.mirror_dt, MemoryConfig{});
            }
            gr_up_mix(act_dram, xn_dram, w_packed, x16, x32, mir, cfg);
            if (x16) {
                check_bf16(*x16);
            }
            if (x32) {
                check_fp32(*x32);
            }
            if (mir) {
                if (c.mirror_dt == DataType::BFLOAT16) {
                    check_bf16(*mir);
                } else {
                    check_fp32(*mir);
                }
            }
        }

        // 2. L1-sharded inputs: 8c WIDTH_SHARDED act + 64c WIDTH_SHARDED xn -> Direct16c L1 outputs.
        const Tensor act_8c = ttnn::to_memory_config(act_dram, make_width_sharded_l1(8, 1, 32));
        const Tensor xn_64c = ttnn::to_memory_config(xn_dram, make_width_sharded_l1(8, 8, 128));
        {
            Tensor x16 = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, mc_bf16_l1);
            Tensor x32 = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, mc_fp32_l1);
            GrUpMixConfig cfg{.emit_bf16 = true, .emit_fp32 = true, .mirror_dram = false};
            gr_up_mix(act_8c, xn_64c, w_packed, x16, x32, std::nullopt, cfg);
            check_bf16(x16);
            check_fp32(x32);
        }

        // 3. L1-sharded inputs: replicated HEIGHT_SHARDED act + 16c WIDTH_SHARDED xn -> Direct16c L1 output.
        DenseStreamConfig ds_cfg;
        ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
        ds_cfg.placement = DenseStreamPlacement::Direct16c;
        const auto ds_plan = plan_dense_stream(
            kGrUpMixK, kGrUpMixN, info, ds_cfg, DataType::FLOAT32, DataType::BFLOAT16, DataType::FLOAT32);
        std::vector<float> act_rep_host;
        act_rep_host.reserve(std::size_t{16} * 32 * kGrUpMixK);
        for (std::uint32_t i = 0; i < 16; ++i) {
            act_rep_host.insert(act_rep_host.end(), act_host.begin(), act_host.end());
        }
        const Tensor act_rep = upload_tile_tensor(
            dev, act_rep_host, 16 * 32, kGrUpMixK, DataType::FLOAT32, input_l1_memory_config(ds_plan));
        const Tensor xn_16c = ttnn::to_memory_config(xn_dram, make_width_sharded_l1(4, 4, 512));
        {
            Tensor x16 = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, mc_bf16_l1);
            gr_up_mix(act_rep, xn_16c, w_packed, x16, std::nullopt);
            check_bf16(x16);
        }
    }

    TEST_CASE("compact formats bfp8/bfp4 and fidelities match host FP64 dequantized reference") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        const auto act_host = make_random_floats(std::size_t{32} * kGrUpMixK, 404, 0.35F);
        const auto xn_host = make_random_floats(std::size_t{32} * kGrUpMixN, 505, 0.50F);
        const auto w_host = make_random_floats(std::size_t{kGrUpMixK} * kGrUpMixN, 606, 0.15F);

        const Tensor act_dram = upload_tile_tensor(dev, act_host, 32, kGrUpMixK, DataType::FLOAT32);
        const Tensor xn_dram = upload_tile_tensor(dev, xn_host, 32, kGrUpMixN, DataType::FLOAT32);
        const MemoryConfig mc_fp32_l1 = gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32);
        const MemoryConfig mc_bf16_l1 = gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16);

        struct FormatCase {
            DataType w_dt;
            WeightFormat w_fmt;
            MathFidelity fidelity;
            double max_rel_l2_fp32;
            double max_rel_l2_bf16;
        };
        const std::vector<FormatCase> cases = {
            {DataType::BFLOAT8_B, WeightFormat::Bfp8B, MathFidelity::HiFi4, 5e-3, 5e-3},
            {DataType::BFLOAT8_B, WeightFormat::Bfp8B, MathFidelity::HiFi2, 6e-3, 6e-3},
            {DataType::BFLOAT4_B, WeightFormat::Bfp4B, MathFidelity::LoFi, 3.5e-2, 3.5e-2},
        };

        for (const auto& c : cases) {
            const Tensor w_dram = upload_tile_tensor(dev, w_host, kGrUpMixK, kGrUpMixN, c.w_dt);
            const auto w_dequant = read_row_major_fp32(w_dram);
            const auto ref_fp64 = host_gr_up_mix_fp64(act_host, xn_host, w_dequant, 32);
            const Tensor w_packed = pack_w_up_nmajor(dev, w_dram);

            Tensor x16 = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, mc_bf16_l1);
            Tensor x32 = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, mc_fp32_l1);
            GrUpMixConfig cfg{
                .emit_bf16 = true,
                .emit_fp32 = true,
                .mirror_dram = false,
                .fidelity = c.fidelity,
                .weight_format = c.w_fmt,
            };
            gr_up_mix(act_dram, xn_dram, w_packed, x16, x32, std::nullopt, cfg);

            const double rl2_32 = relative_l2(read_row_major_fp32(x32), ref_fp64, 32);
            const double rl2_16 = relative_l2(read_row_major_fp32(x16), ref_fp64, 32);
            INFO("rel_l2_fp32=" << rl2_32 << " rel_l2_bf16=" << rl2_16);
            CHECK(rl2_32 < c.max_rel_l2_fp32);
            CHECK(rl2_16 < c.max_rel_l2_bf16);
        }
    }

    TEST_CASE("Q8 up matches raw signed block reference") {
        auto& dev = ttiom::test::dense::device();
        const auto w = make_q8_up(dev, 45);
        for (unsigned rows : {32U, 64U, 512U}) {
            auto a = make_random_floats(rows * 256, 510, 0.35F);
            for (unsigned r = 0; r < rows; ++r) {
                for (unsigned j = 0; j < 32; ++j) {
                    a[r * 256 + j] *= 32;
                }
            }
            auto x = make_random_floats(rows * 8192, 43);
            auto act = upload_tile_tensor(dev, a, rows, 256, DataType::FLOAT32);
            auto xn = upload_tile_tensor(dev, x, rows, 8192, DataType::FLOAT32);
            auto y = alloc_tile_tensor(dev, rows, 2048, DataType::FLOAT32, {});
            GrUpMixConfig cfg{.emit_bf16 = false, .emit_fp32 = true, .weight_format = WeightFormat::Q8Code};
            auto invoke = [&] {
                gr_up_mix(act, xn, w.code, std::nullopt, y, std::nullopt, cfg, std::nullopt, w.scales);
            };
            invoke();
            const auto ref = host_gr_up_mix_fp64(a, x, w.weights, rows);
            CHECK(relative_l2(read_row_major_fp32(y), ref, rows) < 1e-3);
            cfg.fidelity = MathFidelity::LoFi;
            CHECK_THROWS_AS(invoke(), std::invalid_argument);
            cfg.fidelity = MathFidelity::HiFi4;
            cfg.weight_format.reset();
            CHECK_THROWS_AS(invoke(), std::invalid_argument);
            cfg.weight_format = WeightFormat::Bfp8B;
            CHECK_THROWS_AS(invoke(), std::invalid_argument);
        }
    }

    TEST_CASE("Q8 up live outputs and DRAM mirrors follow the matched pair") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto w = make_q8_up(dev, 12);
        const auto a = make_random_floats(32 * 256, 32);
        const auto x = make_random_floats(32 * 8192, 17);
        const auto ref = host_gr_up_mix_fp64(a, x, w.weights, 4);
        const auto act = upload_tile_tensor(dev, a, 32, 256, DataType::FLOAT32, make_width_sharded_l1(8, 1, 32));
        const auto xn = upload_tile_tensor(dev, x, 32, 8192, DataType::FLOAT32, make_width_sharded_l1(8, 8, 128));
        const TensorSpec spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        for (unsigned m : {1U, 2U, 3U, 4U}) {
            auto live = Tensor::from_vector(std::vector<uint32_t>{m}, spec, &dev);
            GrUpMixConfig cfg{
                .emit_bf16 = m != 2, .emit_fp32 = m != 1, .mirror_dram = true, .weight_format = WeightFormat::Q8Code};
            auto dt = m % 2 ? DataType::BFLOAT16 : DataType::FLOAT32;
            auto mirror = alloc_tile_tensor(dev, 32, 2048, dt, {});
            std::optional<Tensor> bf, fp;
            if (cfg.emit_bf16) {
                bf = alloc_tile_tensor(
                    dev, 32, 2048, DataType::BFLOAT16, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
            }
            if (cfg.emit_fp32) {
                fp = alloc_tile_tensor(
                    dev, 32, 2048, DataType::FLOAT32, gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32));
            }
            gr_up_mix(act, xn, w.code, bf, fp, mirror, cfg, live, w.scales);
            if (bf) {
                CHECK(relative_l2(read_row_major_fp32(*bf), ref, m) < 3e-3);
            }
            if (fp) {
                CHECK(relative_l2(read_row_major_fp32(*fp), ref, m) < 1e-3);
            }
            auto got = read_row_major_fp32(mirror);
            auto expected = read_row_major_fp32(m % 2 ? *bf : *fp);
            expected.resize(m * 2048);
            expected.resize(32 * 2048, 0);
            CHECK(bitwise_equal_f32(got, expected));
        }
    }

    TEST_CASE("Q8 up trace refreshes code and scale addresses on cache hits") {
        auto& dev = ttiom::test::dense::device();
        const TensorSpec spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        auto live = [&](uint32_t m) { return Tensor::from_vector(std::vector<uint32_t>{m}, spec, &dev); };
        auto la = live(1), lb = live(2);
        auto wa = make_q8_up(dev, 47, true), wb = make_q8_up(dev, 12), wc = make_q8_up(dev, 12, true);
        auto a = make_random_floats(32 * 256, 32), x = make_random_floats(32 * 8192, 17);
        auto aa = upload_tile_tensor(dev, a, 32, 256, DataType::FLOAT32);
        auto xa = upload_tile_tensor(dev, x, 32, 8192, DataType::FLOAT32);
        auto ab = upload_tile_tensor(dev, a, 32, 256, DataType::FLOAT32);
        auto xb = upload_tile_tensor(dev, x, 32, 8192, DataType::FLOAT32);
        auto ya = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, {});
        auto yb = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, {});
        GrUpMixConfig cfg{.emit_bf16 = false, .emit_fp32 = true, .weight_format = WeightFormat::Bfp8B};
        gr_up_mix(aa, xa, wa.code, std::nullopt, ya, std::nullopt, cfg, la);
        const auto plain = dev.get_program_cache().num_entries();
        cfg.weight_format = WeightFormat::Q8Code;
        gr_up_mix(aa, xa, wa.code, std::nullopt, ya, std::nullopt, cfg, la, wa.scales);
        CHECK(dev.get_program_cache().num_entries() > plain);
        const auto saved = read_row_major_fp32(ya);
        auto invoke = [&] { gr_up_mix(ab, xb, wb.code, std::nullopt, yb, std::nullopt, cfg, lb, wb.scales); };
        const auto entries = dev.get_program_cache().num_entries();
        ttiom::test::dense::expect_no_allocation(dev, invoke);
        CHECK(dev.get_program_cache().num_entries() == entries);
        CHECK(relative_l2(read_row_major_fp32(yb), host_gr_up_mix_fp64(a, x, wb.weights, 2), 2) < 1e-3);
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        invoke();
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
        a = make_random_floats(32 * 256, 87);
        x = make_random_floats(32 * 8192, 198);
        ttnn::copy(upload_tile_tensor(dev, a, 32, 256, DataType::FLOAT32), ab);
        ttnn::copy(upload_tile_tensor(dev, x, 32, 8192, DataType::FLOAT32), xb);
        ttnn::copy(live(4), lb);
        ttnn::copy(wc.scales, wb.scales);
        ttiom::test::dense::expect_no_allocation(
            dev, [&] { ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true); });
        ttnn::operations::trace::release_trace(&dev, tid);
        CHECK(relative_l2(read_row_major_fp32(yb), host_gr_up_mix_fp64(a, x, wc.weights, 4), 4) < 1e-3);
        CHECK(bitwise_equal_f32(saved, read_row_major_fp32(ya)));
    }

    TEST_CASE("negative validation rejects bad shapes, dtypes, flags, aliasing, and invalid Q8Code") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        const Tensor act = alloc_tile_tensor(dev, 32, kGrUpMixK, DataType::FLOAT32, MemoryConfig{});
        const Tensor xn = alloc_tile_tensor(dev, 32, kGrUpMixN, DataType::FLOAT32, MemoryConfig{});
        const Tensor w_dram = alloc_tile_tensor(dev, kGrUpMixK, kGrUpMixN, DataType::BFLOAT16, MemoryConfig{});
        const Tensor w_packed = pack_w_up_nmajor(dev, w_dram);
        const Tensor x16 = alloc_tile_tensor(
            dev, 32, 2048, DataType::BFLOAT16, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
        const Tensor x32 = alloc_tile_tensor(
            dev, 32, 2048, DataType::FLOAT32, gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32));
        const Tensor mir16 = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, MemoryConfig{});

        // Neither emit_bf16 nor emit_fp32 set.
        {
            GrUpMixConfig cfg{.emit_bf16 = false, .emit_fp32 = false};
            CHECK_THROWS_AS(
                gr_up_mix(act, xn, w_packed, std::nullopt, std::nullopt, std::nullopt, cfg), std::invalid_argument);
        }
        // Missing required output or unexpected output/mirror tensor.
        CHECK_THROWS_AS(gr_up_mix(act, xn, w_packed, std::nullopt, std::nullopt), std::invalid_argument);
        CHECK_THROWS_AS(gr_up_mix(act, xn, w_packed, x16, x32), std::invalid_argument);
        CHECK_THROWS_AS(gr_up_mix(act, xn, w_packed, x16, std::nullopt, mir16), std::invalid_argument);
        {
            GrUpMixConfig cfg{.emit_bf16 = true, .emit_fp32 = false, .mirror_dram = true};
            CHECK_THROWS_AS(gr_up_mix(act, xn, w_packed, x16, std::nullopt, std::nullopt, cfg), std::invalid_argument);
        }

        // Bad shapes and dtypes.
        const Tensor act_bad_shape = alloc_tile_tensor(dev, 32, 128, DataType::FLOAT32, MemoryConfig{});
        CHECK_THROWS_AS(gr_up_mix(act_bad_shape, xn, w_packed, x16, std::nullopt), std::invalid_argument);

        const Tensor act_bf16 = alloc_tile_tensor(dev, 32, kGrUpMixK, DataType::BFLOAT16, MemoryConfig{});
        CHECK_THROWS_AS(gr_up_mix(act_bf16, xn, w_packed, x16, std::nullopt), std::invalid_argument);

        const Tensor xn_bad_shape = alloc_tile_tensor(dev, 32, 4096, DataType::FLOAT32, MemoryConfig{});
        CHECK_THROWS_AS(gr_up_mix(act, xn_bad_shape, w_packed, x16, std::nullopt), std::invalid_argument);

        const Tensor xn_bf16 = alloc_tile_tensor(dev, 32, kGrUpMixN, DataType::BFLOAT16, MemoryConfig{});
        CHECK_THROWS_AS(gr_up_mix(act, xn_bf16, w_packed, x16, std::nullopt), std::invalid_argument);

        // Unpacked DRAM interleaved weight rejected.
        CHECK_THROWS_AS(gr_up_mix(act, xn, w_dram, x16, std::nullopt), std::invalid_argument);

        // Wrong output dtype / shape.
        CHECK_THROWS_AS(gr_up_mix(act, xn, w_packed, x32, std::nullopt), std::invalid_argument);
        const Tensor x16_bad_shape = alloc_tile_tensor(dev, 32, 1024, DataType::BFLOAT16, MemoryConfig{});
        CHECK_THROWS_AS(gr_up_mix(act, xn, w_packed, x16_bad_shape, std::nullopt), std::invalid_argument);

        // Missing and malformed scales.
        const Tensor w_bfp8 =
            pack_w_up_nmajor(dev, alloc_tile_tensor(dev, kGrUpMixK, kGrUpMixN, DataType::BFLOAT8_B, MemoryConfig{}));
        GrUpMixConfig q8_cfg{.emit_bf16 = true, .emit_fp32 = false, .weight_format = WeightFormat::Q8Code};
        CHECK_THROWS_AS(gr_up_mix(act, xn, w_bfp8, x16, std::nullopt, std::nullopt, q8_cfg), std::invalid_argument);
        const Tensor dummy_scales = alloc_tile_tensor(dev, 32, 256, DataType::BFLOAT16, MemoryConfig{});
        CHECK_THROWS_AS(
            gr_up_mix(act, xn, w_bfp8, x16, std::nullopt, std::nullopt, q8_cfg, std::nullopt, dummy_scales),
            std::invalid_argument);

        const ttnn::Shape scale_shape({1, 1, 32, 2048});
        const Tensor interleaved_scales =
            ttnn::zeros(scale_shape, DataType::UINT16, Layout::ROW_MAJOR, std::ref(dev), MemoryConfig{});
        CHECK_THROWS_AS(
            gr_up_mix(act, xn, w_bfp8, x16, std::nullopt, std::nullopt, q8_cfg, std::nullopt, interleaved_scales),
            std::invalid_argument);
    }

    TEST_CASE("Q8 up rejects transposed code tiles") {
        auto& dev = ttiom::test::dense::device();
        const auto w = make_q8_up(dev, 45);
        const auto act = alloc_tile_tensor(dev, 32, kGrUpMixK, DataType::FLOAT32, {});
        const auto xn = alloc_tile_tensor(dev, 32, kGrUpMixN, DataType::FLOAT32, {});
        const auto out = alloc_tile_tensor(dev, 32, kGrUpMixOutCols, DataType::BFLOAT16, {});
        const GrUpMixConfig cfg{.weight_format = WeightFormat::Q8Code};

        const tt::tt_metal::Tile transposed_tile({32, 32}, true);
        const auto mc = w.code.memory_config();
        const TensorSpec spec(
            w.code.logical_shape(), TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE, transposed_tile), mc));
        std::vector<std::uint32_t> zeros(w.code.buffer()->size() / sizeof(std::uint32_t));
        const Tensor transposed = Tensor(HostBuffer(std::move(zeros)), spec).to_device(&dev, mc);
        CHECK_THROWS_AS(
            gr_up_mix(act, xn, transposed, out, std::nullopt, std::nullopt, cfg, std::nullopt, w.scales),
            std::invalid_argument);
    }

    TEST_CASE("dynamic live_rows_table and Metal trace replay without host re-capture") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        const auto act_host_a = make_random_floats(std::size_t{32} * kGrUpMixK, 707, 0.35F);
        const auto xn_host_a = make_random_floats(std::size_t{32} * kGrUpMixN, 808, 0.50F);
        const auto act_host_b = make_random_floats(std::size_t{32} * kGrUpMixK, 909, 0.35F);
        const auto xn_host_b = make_random_floats(std::size_t{32} * kGrUpMixN, 1010, 0.50F);
        const auto w_host = make_random_floats(std::size_t{kGrUpMixK} * kGrUpMixN, 1111, 0.15F);

        const Tensor act_dram = upload_tile_tensor(dev, act_host_a, 32, kGrUpMixK, DataType::FLOAT32);
        const Tensor xn_dram = upload_tile_tensor(dev, xn_host_a, 32, kGrUpMixN, DataType::FLOAT32);
        const Tensor w_dram = upload_tile_tensor(dev, w_host, kGrUpMixK, kGrUpMixN, DataType::BFLOAT16);
        const auto w_dequant = read_row_major_fp32(w_dram);
        const Tensor w_packed = pack_w_up_nmajor(dev, w_dram);

        const auto ref_a = host_gr_up_mix_fp64(act_host_a, xn_host_a, w_dequant, 32);
        const auto ref_b = host_gr_up_mix_fp64(act_host_b, xn_host_b, w_dequant, 32);

        const MemoryConfig mc_bf16_l1 = gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16);
        const MemoryConfig mc_fp32_l1 = gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32);

        const TensorSpec live_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        auto write_live = [&](Tensor& dst, std::uint32_t m_live) {
            const Tensor src = Tensor::from_vector(std::vector<std::uint32_t>{m_live}, live_spec, &dev);
            ttnn::copy(src, dst);
        };
        Tensor live_tbl = Tensor::from_vector(std::vector<std::uint32_t>{1}, live_spec, &dev);

        // 1. Eager sweep across M_live = 1, 2, 3, 4 (live-face fast path), 5, 16, 32 (32-row fallback), and omitted.
        const Tensor act_8c = ttnn::to_memory_config(act_dram, make_width_sharded_l1(8, 1, 32));
        const Tensor xn_64c = ttnn::to_memory_config(xn_dram, make_width_sharded_l1(8, 8, 128));

        // Omitted live_rows_table -> full 32 rows (reference for M_live <= 4 FP32 sigmoid parity).
        std::vector<float> full32_x32;
        {
            Tensor x32 = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, mc_fp32_l1);
            GrUpMixConfig cfg{.emit_bf16 = false, .emit_fp32 = true};
            gr_up_mix(act_8c, xn_64c, w_packed, std::nullopt, x32, std::nullopt, cfg, std::nullopt);
            full32_x32 = read_row_major_fp32(x32);
            CHECK(relative_l2(full32_x32, ref_a, 32) < 1e-3);
        }

        for (const std::uint32_t m : {1U, 2U, 3U, 4U, 5U, 16U, 32U}) {
            write_live(live_tbl, m);
            Tensor x16 = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, mc_bf16_l1);
            Tensor x32 = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, mc_fp32_l1);
            GrUpMixConfig cfg{.emit_bf16 = true, .emit_fp32 = true};
            // Check DRAM interleaved path for M_live.
            gr_up_mix(act_dram, xn_dram, w_packed, x16, x32, std::nullopt, cfg, live_tbl);
            const auto got_dram_x32 = read_row_major_fp32(x32);
            CHECK(relative_l2(got_dram_x32, ref_a, m) < 1e-3);
            CHECK(relative_l2(read_row_major_fp32(x16), ref_a, m) < 3e-3);
            CHECK(relative_l2(got_dram_x32, full32_x32, m) < 1e-6);

            // Check L1-sharded path for M_live.
            gr_up_mix(act_8c, xn_64c, w_packed, x16, x32, std::nullopt, cfg, live_tbl);
            const auto got_l1_x32 = read_row_major_fp32(x32);
            CHECK(relative_l2(got_l1_x32, ref_a, m) < 1e-3);
            CHECK(relative_l2(read_row_major_fp32(x16), ref_a, m) < 3e-3);
            CHECK(relative_l2(got_l1_x32, full32_x32, m) < 1e-6);
        }

        // 2. Metal trace replay: capture once, mutate live_rows_table + inputs in-place, replay without re-capture.
        Tensor trace_act = upload_tile_tensor(dev, act_host_a, 32, kGrUpMixK, DataType::FLOAT32);
        Tensor trace_xn = upload_tile_tensor(dev, xn_host_a, 32, kGrUpMixN, DataType::FLOAT32);
        Tensor trace_x16 = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, mc_bf16_l1);
        Tensor trace_x32 = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, mc_fp32_l1);
        GrUpMixConfig trace_cfg{.emit_bf16 = true, .emit_fp32 = true};

        const Tensor act_b_src = upload_tile_tensor(dev, act_host_b, 32, kGrUpMixK, DataType::FLOAT32);
        const Tensor xn_b_src = upload_tile_tensor(dev, xn_host_b, 32, kGrUpMixN, DataType::FLOAT32);
        const std::vector<std::pair<std::uint32_t, bool>> replay_steps = {
            {1U, false}, {4U, true}, {16U, false}, {32U, true}};
        std::vector<Tensor> live_srcs;
        live_srcs.reserve(replay_steps.size());
        for (const auto& [m, _] : replay_steps) {
            live_srcs.push_back(Tensor::from_vector(std::vector<std::uint32_t>{m}, live_spec, &dev));
        }

        write_live(live_tbl, 1);
        gr_up_mix(trace_act, trace_xn, w_packed, trace_x16, trace_x32, std::nullopt, trace_cfg, live_tbl);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        gr_up_mix(trace_act, trace_xn, w_packed, trace_x16, trace_x32, std::nullopt, trace_cfg, live_tbl);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

        for (std::size_t idx = 0; idx < replay_steps.size(); ++idx) {
            const auto [m, use_b] = replay_steps[idx];
            ttnn::copy(live_srcs[idx], live_tbl);
            ttnn::copy(use_b ? act_b_src : act_dram, trace_act);
            ttnn::copy(use_b ? xn_b_src : xn_dram, trace_xn);
            ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);
            const auto& ref = use_b ? ref_b : ref_a;
            CHECK(relative_l2(read_row_major_fp32(trace_x32), ref, m) < 1e-3);
            CHECK(relative_l2(read_row_major_fp32(trace_x16), ref, m) < 3e-3);
        }

        ttnn::operations::trace::release_trace(&dev, tid);
    }

    TEST_CASE("multi-row: R=64 and R=512 bitwise equal to R/32 single-row calls across modes/formats and zero alloc") {
        auto& dev = ttiom::test::dense::device();

        struct MultiRowCase {
            std::uint32_t R;
            bool emit_bf16;
            bool emit_fp32;
            bool mirror_dram;
            DataType w_dt;
            WeightFormat w_fmt;
            MathFidelity fid;
            std::uint32_t seed;
        };
        const std::vector<MultiRowCase> cases = {
            {64, false, true, false, DataType::BFLOAT16, WeightFormat::Bf16, MathFidelity::HiFi4, 2101},
            {64, true, false, false, DataType::BFLOAT16, WeightFormat::Bf16, MathFidelity::HiFi4, 2102},
            {64, true, true, true, DataType::BFLOAT16, WeightFormat::Bf16, MathFidelity::HiFi4, 2103},
            {512, false, true, false, DataType::BFLOAT16, WeightFormat::Bf16, MathFidelity::HiFi4, 2104},
            {512, true, true, false, DataType::BFLOAT16, WeightFormat::Bf16, MathFidelity::HiFi4, 2105},
            {64, true, true, false, DataType::BFLOAT8_B, WeightFormat::Bfp8B, MathFidelity::HiFi4, 2106},
            {64, true, true, false, DataType::BFLOAT4_B, WeightFormat::Bfp4B, MathFidelity::LoFi, 2107},
        };

        for (const auto& tc : cases) {
            CAPTURE(tc.R);
            CAPTURE(tc.emit_bf16);
            CAPTURE(tc.emit_fp32);
            const std::uint32_t m_tiles = tc.R / 32U;

            const auto act_host = make_random_floats(std::size_t{tc.R} * kGrUpMixK, tc.seed, 0.35F);
            const auto xn_host = make_random_floats(std::size_t{tc.R} * kGrUpMixN, tc.seed + 17U, 0.50F);
            const auto w_host = make_random_floats(std::size_t{kGrUpMixK} * kGrUpMixN, tc.seed + 33U, 0.15F);

            const Tensor act_all = upload_tile_tensor(dev, act_host, tc.R, kGrUpMixK, DataType::FLOAT32);
            const Tensor xn_all = upload_tile_tensor(dev, xn_host, tc.R, kGrUpMixN, DataType::FLOAT32);
            const Tensor w_dram = upload_tile_tensor(dev, w_host, kGrUpMixK, kGrUpMixN, tc.w_dt);
            const Tensor w_packed = pack_w_up_nmajor(dev, w_dram);

            GrUpMixConfig cfg{
                .emit_bf16 = tc.emit_bf16,
                .emit_fp32 = tc.emit_fp32,
                .mirror_dram = tc.mirror_dram,
                .fidelity = tc.fid,
                .weight_format = tc.w_fmt,
            };

            // Reference: m_tiles independent R=32 calls.
            std::vector<std::uint16_t> ref_bf16;
            std::vector<float> ref_fp32;
            if (tc.emit_bf16) {
                ref_bf16.reserve(std::size_t{tc.R} * kGrUpMixOutCols);
            }
            if (tc.emit_fp32) {
                ref_fp32.reserve(std::size_t{tc.R} * kGrUpMixOutCols);
            }
            std::optional<Tensor> x16_32;
            std::optional<Tensor> x32_32;
            std::optional<Tensor> mir_32;
            if (tc.emit_bf16) {
                x16_32 = alloc_tile_tensor(dev, 32, kGrUpMixOutCols, DataType::BFLOAT16, MemoryConfig{});
            }
            if (tc.emit_fp32) {
                x32_32 = alloc_tile_tensor(dev, 32, kGrUpMixOutCols, DataType::FLOAT32, MemoryConfig{});
            }
            if (tc.mirror_dram) {
                mir_32 = alloc_tile_tensor(dev, 32, kGrUpMixOutCols, DataType::BFLOAT16, MemoryConfig{});
            }
            for (std::uint32_t m = 0; m < m_tiles; ++m) {
                const std::vector<float> act_slice(
                    act_host.begin() + static_cast<std::ptrdiff_t>(std::size_t{m} * 32U * kGrUpMixK),
                    act_host.begin() + static_cast<std::ptrdiff_t>(std::size_t{m + 1} * 32U * kGrUpMixK));
                const std::vector<float> xn_slice(
                    xn_host.begin() + static_cast<std::ptrdiff_t>(std::size_t{m} * 32U * kGrUpMixN),
                    xn_host.begin() + static_cast<std::ptrdiff_t>(std::size_t{m + 1} * 32U * kGrUpMixN));
                const Tensor act_32 = upload_tile_tensor(dev, act_slice, 32, kGrUpMixK, DataType::FLOAT32);
                const Tensor xn_32 = upload_tile_tensor(dev, xn_slice, 32, kGrUpMixN, DataType::FLOAT32);
                gr_up_mix(act_32, xn_32, w_packed, x16_32, x32_32, mir_32, cfg);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                if (tc.emit_bf16) {
                    const auto b = read_row_major_bf16_bits(*x16_32);
                    ref_bf16.insert(ref_bf16.end(), b.begin(), b.end());
                }
                if (tc.emit_fp32) {
                    const auto f = read_row_major_fp32(*x32_32);
                    ref_fp32.insert(ref_fp32.end(), f.begin(), f.end());
                }
            }

            // Single multi-row call.
            std::optional<Tensor> x16_out;
            std::optional<Tensor> x32_out;
            std::optional<Tensor> mir_out;
            if (tc.emit_bf16) {
                x16_out = alloc_tile_tensor(dev, tc.R, kGrUpMixOutCols, DataType::BFLOAT16, MemoryConfig{});
            }
            if (tc.emit_fp32) {
                x32_out = alloc_tile_tensor(dev, tc.R, kGrUpMixOutCols, DataType::FLOAT32, MemoryConfig{});
            }
            if (tc.mirror_dram) {
                mir_out = alloc_tile_tensor(dev, tc.R, kGrUpMixOutCols, DataType::BFLOAT16, MemoryConfig{});
            }
            gr_up_mix(act_all, xn_all, w_packed, x16_out, x32_out, mir_out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            if (tc.emit_bf16) {
                CHECK(read_row_major_bf16_bits(*x16_out) == ref_bf16);
            }
            if (tc.emit_fp32) {
                CHECK(bitwise_equal_f32(read_row_major_fp32(*x32_out), ref_fp32));
            }
            if (tc.mirror_dram) {
                CHECK(read_row_major_bf16_bits(*mir_out) == ref_bf16);
            }

            // Back-to-back call with zero dynamic allocation.
            if (tc.R == 512 && tc.emit_bf16 && tc.emit_fp32) {
                ttiom::test::dense::expect_no_allocation(
                    dev, [&] { gr_up_mix(act_all, xn_all, w_packed, x16_out, x32_out, mir_out, cfg); });
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                CHECK(read_row_major_bf16_bits(*x16_out) == ref_bf16);
                CHECK(bitwise_equal_f32(read_row_major_fp32(*x32_out), ref_fp32));
            }
        }
    }

    TEST_CASE("multi-row negative: rejects L1-sharded I/O, live_rows_table, and mismatched shapes") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        const Tensor act_64 = alloc_tile_tensor(dev, 64, kGrUpMixK, DataType::FLOAT32, MemoryConfig{});
        const Tensor xn_64 = alloc_tile_tensor(dev, 64, kGrUpMixN, DataType::FLOAT32, MemoryConfig{});
        const Tensor w_dram = alloc_tile_tensor(dev, kGrUpMixK, kGrUpMixN, DataType::BFLOAT16, MemoryConfig{});
        const Tensor w_packed = pack_w_up_nmajor(dev, w_dram);
        const Tensor x16_64 = alloc_tile_tensor(dev, 64, kGrUpMixOutCols, DataType::BFLOAT16, MemoryConfig{});
        const Tensor x32_64 = alloc_tile_tensor(dev, 64, kGrUpMixOutCols, DataType::FLOAT32, MemoryConfig{});

        // Mismatched row counts.
        const Tensor act_32 = alloc_tile_tensor(dev, 32, kGrUpMixK, DataType::FLOAT32, MemoryConfig{});
        const Tensor x16_32 = alloc_tile_tensor(dev, 32, kGrUpMixOutCols, DataType::BFLOAT16, MemoryConfig{});
        CHECK_THROWS_AS(gr_up_mix(act_32, xn_64, w_packed, x16_64, std::nullopt), std::invalid_argument);
        CHECK_THROWS_AS(gr_up_mix(act_64, xn_64, w_packed, x16_32, std::nullopt), std::invalid_argument);

        // live_rows_table rejected for R > 32.
        const TensorSpec live_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        const Tensor live_tbl = Tensor::from_vector(std::vector<std::uint32_t>{1}, live_spec, &dev);
        CHECK_THROWS_AS(
            gr_up_mix(act_64, xn_64, w_packed, x16_64, std::nullopt, std::nullopt, {}, live_tbl),
            std::invalid_argument);

        // L1-sharded output rejected for R > 32.
        const Tensor x16_l1 = alloc_tile_tensor(
            dev, 32, kGrUpMixOutCols, DataType::BFLOAT16, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
        CHECK_THROWS_AS(gr_up_mix(act_64, xn_64, w_packed, x16_l1, std::nullopt), std::invalid_argument);
    }

    TEST_CASE("fast_live preserves inactive DRAM output rows without leaking stale L1") {
        auto& dev = ttiom::test::dense::device();
        const auto act_host = make_random_floats(std::size_t{32} * kGrUpMixK, 1401, 0.35F);
        const auto xn_host = make_random_floats(std::size_t{32} * kGrUpMixN, 1402, 0.50F);
        const auto w_host = make_random_floats(std::size_t{kGrUpMixK} * kGrUpMixN, 1403, 0.15F);

        const Tensor act_dram = upload_tile_tensor(dev, act_host, 32, kGrUpMixK, DataType::FLOAT32);
        const Tensor xn_dram = upload_tile_tensor(dev, xn_host, 32, kGrUpMixN, DataType::FLOAT32);
        const Tensor w_dram = upload_tile_tensor(dev, w_host, kGrUpMixK, kGrUpMixN, DataType::BFLOAT16);
        const Tensor w_packed = pack_w_up_nmajor(dev, w_dram);

        // Run full-32 reference first (also populates L1 CBs with non-zero rows 1..31).
        Tensor ref_x16 = alloc_tile_tensor(dev, 32, kGrUpMixOutCols, DataType::BFLOAT16, MemoryConfig{});
        Tensor ref_x32 = alloc_tile_tensor(dev, 32, kGrUpMixOutCols, DataType::FLOAT32, MemoryConfig{});
        const GrUpMixConfig cfg{.emit_bf16 = true, .emit_fp32 = true};
        gr_up_mix(act_dram, xn_dram, w_packed, ref_x16, ref_x32, std::nullopt, cfg, std::nullopt);
        const auto ref_bf16_bits = read_row_major_bf16_bits(ref_x16);
        const auto ref_fp32 = read_row_major_fp32(ref_x32);

        const TensorSpec live_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        const Tensor live_1 = Tensor::from_vector(std::vector<std::uint32_t>{1U}, live_spec, &dev);

        // Pre-fill DRAM outputs with a known sentinel; M_live=1 must update row 0 and leave rows 1..31 untouched.
        const std::vector<float> sentinel(std::size_t{32} * kGrUpMixOutCols, 1.25F);
        Tensor out_x16 = upload_tile_tensor(dev, sentinel, 32, kGrUpMixOutCols, DataType::BFLOAT16);
        Tensor out_x32 = upload_tile_tensor(dev, sentinel, 32, kGrUpMixOutCols, DataType::FLOAT32);
        const auto sentinel_bf16_bits = read_row_major_bf16_bits(out_x16);

        gr_up_mix(act_dram, xn_dram, w_packed, out_x16, out_x32, std::nullopt, cfg, live_1);
        const auto got_bf16_bits = read_row_major_bf16_bits(out_x16);
        const auto got_fp32 = read_row_major_fp32(out_x32);

        // Row 0 matches full-32 reference.
        CHECK(relative_l2(got_fp32, ref_fp32, 1U) < 1e-6);
        // Rows 1..31 preserved identically to sentinel (no stale L1 written to DRAM).
        bool fp32_inactive_ok = true;
        bool bf16_inactive_ok = true;
        for (std::size_t idx = kGrUpMixOutCols; idx < std::size_t{32} * kGrUpMixOutCols; ++idx) {
            if (got_fp32[idx] != sentinel[idx]) {
                fp32_inactive_ok = false;
            }
            if (got_bf16_bits[idx] != sentinel_bf16_bits[idx]) {
                bf16_inactive_ok = false;
            }
        }
        CHECK(fp32_inactive_ok);
        CHECK(bf16_inactive_ok);
    }
}
