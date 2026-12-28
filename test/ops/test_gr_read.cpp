// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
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
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ops/gr_read/plan.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/gr_read.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/gr_write_norm.hpp"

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

Tensor make_live_rows_table(ttnn::MeshDevice& dev, std::uint32_t m_live) {
    std::vector<std::uint32_t> vals(1, m_live);
    const TensorSpec spec(
        ttnn::Shape({1, 1, 1, 1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    return Tensor::from_vector(vals, spec, &dev);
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

Tensor pack_w_down(ttnn::MeshDevice& dev, std::uint32_t n_down, DataType dt, std::uint32_t seed) {
    const auto vals = make_random_floats(std::size_t{kGrDownK} * n_down, seed, 0.05F);
    const Tensor w_interleaved = upload_tile_tensor(dev, vals, kGrDownK, n_down, dt);
    std::vector<std::byte> raw = extract_raw_tile_bytes(w_interleaved);
    const std::size_t tile_bytes = detail::dense_stream_tile_bytes(dt);
    const auto info = dense_stream_device_info(dev);
    pack_gr_down_inplace(raw, tile_bytes, kGrDownK / 32U, n_down / 32U, info.banks);
    const MemoryConfig mc = gr_down_weight_memory_config(kGrDownK, n_down, dt, dev);
    return upload_raw_tile_bytes(dev, std::move(raw), ttnn::Shape({1, 1, n_down, kGrDownK}), dt, mc);
}

Tensor pack_w_up(ttnn::MeshDevice& dev, DataType dt, std::uint32_t seed) {
    const auto vals = make_random_floats(std::size_t{kGrUpMixK} * kGrUpMixN, seed, 0.1F);
    const Tensor w_interleaved = upload_tile_tensor(dev, vals, kGrUpMixK, kGrUpMixN, dt);
    const auto info = dense_stream_device_info(dev);
    DenseStreamConfig ds_cfg;
    ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
    ds_cfg.placement = DenseStreamPlacement::Direct16c;
    const DenseStreamPlan plan =
        plan_dense_stream(kGrUpMixK, kGrUpMixN, info, ds_cfg, DataType::FLOAT32, dt, DataType::FLOAT32);
    const std::size_t tile_bytes = detail::dense_stream_tile_bytes(dt);
    std::vector<std::byte> raw = extract_raw_tile_bytes(w_interleaved);
    pack_bank_local_nmajor_inplace(raw, tile_bytes, plan.kt, plan.nt, plan.banks);
    const MemoryConfig w_mc = weight_memory_config(plan, dev);
    const ttnn::Shape packed_shape({1, 1, plan.nt_per_bank * 32U, plan.banks * plan.k});
    return upload_raw_tile_bytes(dev, std::move(raw), packed_shape, dt, w_mc);
}

std::vector<std::uint32_t> read_fp32_bits(const Tensor& t) {
    const Tensor rm = ttnn::to_layout(t, Layout::ROW_MAJOR);
    const auto vals = rm.to_vector<float>();
    std::vector<std::uint32_t> bits(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bits[i] = std::bit_cast<std::uint32_t>(vals[i]);
    }
    return bits;
}

std::vector<std::uint16_t> read_bf16_bits(const Tensor& t) {
    const Tensor rm = ttnn::to_layout(t, Layout::ROW_MAJOR);
    const auto vals = rm.to_vector<bfloat16>();
    std::vector<std::uint16_t> bits(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bits[i] = std::bit_cast<std::uint16_t>(vals[i]);
    }
    return bits;
}

void check_fp32_bitwise_rows(
    const Tensor& got, const Tensor& ref, std::uint32_t live_rows, std::uint32_t cols, std::uint32_t replicas = 1U) {
    const auto g = read_fp32_bits(got);
    const auto r = read_fp32_bits(ref);
    REQUIRE(g.size() == r.size());
    for (std::uint32_t rep = 0; rep < replicas; ++rep) {
        for (std::uint32_t row = 0; row < live_rows; ++row) {
            const std::size_t base = (std::size_t{rep} * 32U + row) * cols;
            for (std::uint32_t c = 0; c < cols; ++c) {
                if (g[base + c] != r[base + c]) {
                    FAIL_CHECK(
                        "fp32 mismatch at rep=" << rep << " row=" << row << " col=" << c << " got=0x" << std::hex
                                                << g[base + c] << " ref=0x" << r[base + c] << std::dec);
                    return;
                }
            }
        }
    }
}

void check_bf16_bitwise_rows(const Tensor& got, const Tensor& ref, std::uint32_t live_rows, std::uint32_t cols) {
    const auto g = read_bf16_bits(got);
    const auto r = read_bf16_bits(ref);
    REQUIRE(g.size() == r.size());
    for (std::uint32_t row = 0; row < live_rows; ++row) {
        const std::size_t base = std::size_t{row} * cols;
        for (std::uint32_t c = 0; c < cols; ++c) {
            if (g[base + c] != r[base + c]) {
                FAIL_CHECK(
                    "bf16 mismatch at row=" << row << " col=" << c << " got=" << g[base + c] << " ref=" << r[base + c]);
                return;
            }
        }
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_gr_read composes GrDownPlan and GrUpMixPlan on Direct16c") {
        const DenseStreamDeviceInfo dev = p150a_device();
        const GrReadConfig cfg{
            .emit_inject = true,
            .emit_bf16 = true,
            .emit_fp32 = false,
            .mirror_dram = false,
            .fidelity = MathFidelity::HiFi4,
        };

        const GrReadPlan p = plan_gr_read(8192, 288, dev, cfg, DataType::BFLOAT8_B, DataType::BFLOAT8_B);
        CHECK(p.down.m_tiles == 1U);
        CHECK(p.up.m_tiles == 1U);
        CHECK(p.down.total_cores == 16U);
        CHECK(p.up.total_cores == 16U);
        CHECK(p.down.cores == p.up.cores);
        CHECK(p.down.emit_inject);
        CHECK(p.up.emit_bf16);
        CHECK_FALSE(p.up.emit_fp32);
        CHECK(p.cb_bytes >= p.down.cb_bytes + p.up.cb_bytes);
        CHECK(p.cb_bytes <= dev.l1_available_bytes);
        CHECK(p.cb_w_up_tiles == 128U);
        CHECK(p.up_blk_n == 4U);
        CHECK(p.cb_up_part_tiles == 16U);
    }

    TEST_CASE("plan_gr_read budgets Grid64c WriteNorm and WriteNormFfnCombine CBs and rejects Direct16c WriteNorm") {
        const DenseStreamDeviceInfo dev = p150a_device();
        for (const GrReadWriteMode mode : {GrReadWriteMode::WriteNorm, GrReadWriteMode::WriteNormFfnCombine}) {
            const GrReadConfig cfg{
                .emit_inject = true,
                .emit_bf16 = true,
                .emit_fp32 = false,
                .mirror_dram = false,
                .fidelity = MathFidelity::HiFi2,
                .write_mode = mode,
                .eps = 1e-6f,
                .zero_centred = true,
                .grid = GrReadGrid::Grid64c,
            };
            const GrReadPlan p_dram = plan_gr_read(
                8192,
                288,
                dev,
                cfg,
                DataType::BFLOAT8_B,
                DataType::BFLOAT8_B,
                std::nullopt,
                std::nullopt,
                false,
                false);
            const GrReadPlan p_l1 = plan_gr_read(
                8192, 288, dev, cfg, DataType::BFLOAT8_B, DataType::BFLOAT8_B, std::nullopt, std::nullopt, true, true);
            CHECK(p_dram.cb_bytes <= dev.l1_available_bytes);
            CHECK(p_l1.cb_bytes < p_dram.cb_bytes);

            const GrReadPlan p_bf16 = plan_gr_read(
                8192, 288, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, std::nullopt, std::nullopt, false, false);
            CHECK(p_bf16.cb_bytes <= dev.l1_available_bytes);

            GrReadConfig d16_cfg = cfg;
            d16_cfg.grid = GrReadGrid::Direct16c;
            CHECK_THROWS_AS(
                plan_gr_read(8192, 288, dev, d16_cfg, DataType::BFLOAT8_B, DataType::BFLOAT8_B), std::invalid_argument);
        }

        GrReadConfig bad_eps;
        bad_eps.write_mode = GrReadWriteMode::WriteNorm;
        bad_eps.grid = GrReadGrid::Grid64c;
        bad_eps.eps = 0.0f;
        CHECK_THROWS_AS(
            plan_gr_read(8192, 288, dev, bad_eps, DataType::BFLOAT8_B, DataType::BFLOAT8_B), std::invalid_argument);
    }

    TEST_CASE("plan_gr_read supports emit_inject=false and independent weight formats including Q8Code") {
        const DenseStreamDeviceInfo dev = p150a_device();
        const ttnn::Shape up_scales({1, 1, 32, 2048});

        // Q8 down + BF16 up, emit_inject=false (final_mix shape).
        {
            const GrReadConfig cfg{
                .emit_inject = false,
                .emit_bf16 = false,
                .emit_fp32 = true,
                .mirror_dram = false,
                .fidelity = MathFidelity::HiFi4,
                .down_weight_format = WeightFormat::Q8Code,
                .up_weight_format = WeightFormat::Bf16,
            };
            const GrReadPlan p = plan_gr_read(8192, 256, dev, cfg, DataType::BFLOAT8_B, DataType::BFLOAT16);
            CHECK(p.down.weight_format == WeightFormat::Q8Code);
            CHECK(p.up.weight_format == WeightFormat::Bf16);
            CHECK_FALSE(p.down.emit_inject);
            CHECK(p.cb_bytes >= p.down.cb_bytes + p.up.cb_bytes);
            CHECK(p.cb_bytes <= dev.l1_available_bytes);
        }

        // Q8 down + Q8 up with mirror_dram.
        {
            const GrReadConfig cfg{
                .emit_inject = true,
                .emit_bf16 = true,
                .emit_fp32 = true,
                .mirror_dram = true,
                .fidelity = MathFidelity::HiFi4,
                .down_weight_format = WeightFormat::Q8Code,
                .up_weight_format = WeightFormat::Q8Code,
            };
            const GrReadPlan p = plan_gr_read(
                8192, 288, dev, cfg, DataType::BFLOAT8_B, DataType::BFLOAT8_B, DataType::BFLOAT16, up_scales);
            CHECK(p.down.weight_format == WeightFormat::Q8Code);
            CHECK(p.up.weight_format == WeightFormat::Q8Code);
            CHECK(p.cb_bytes >= p.down.cb_bytes + p.up.cb_bytes);
            CHECK(p.cb_bytes <= dev.l1_available_bytes);
        }
    }

    TEST_CASE("plan_gr_read rejects invalid K, N, Q8 fidelity, scales, and L1 overflow") {
        const DenseStreamDeviceInfo dev = p150a_device();
        const GrReadConfig base{
            .emit_inject = true,
            .emit_bf16 = true,
            .emit_fp32 = false,
            .mirror_dram = false,
            .fidelity = MathFidelity::HiFi4,
        };

        // Wrong K (must be 8192 to match shared xn across GrDown and GrUpMix).
        CHECK_THROWS_AS(
            plan_gr_read(4096, 288, dev, base, DataType::BFLOAT16, DataType::BFLOAT16), std::invalid_argument);

        // Wrong N for emit_inject.
        CHECK_THROWS_AS(
            plan_gr_read(8192, 256, dev, base, DataType::BFLOAT16, DataType::BFLOAT16), std::invalid_argument);

        // Q8 down requires HiFi4.
        {
            GrReadConfig cfg = base;
            cfg.fidelity = MathFidelity::HiFi2;
            cfg.down_weight_format = WeightFormat::Q8Code;
            CHECK_THROWS_AS(
                plan_gr_read(8192, 288, dev, cfg, DataType::BFLOAT8_B, DataType::BFLOAT16), std::invalid_argument);
        }

        // Q8 up requires HiFi4 and scales.
        {
            GrReadConfig cfg = base;
            cfg.fidelity = MathFidelity::HiFi2;
            cfg.up_weight_format = WeightFormat::Q8Code;
            CHECK_THROWS_AS(
                plan_gr_read(
                    8192,
                    288,
                    dev,
                    cfg,
                    DataType::BFLOAT16,
                    DataType::BFLOAT8_B,
                    std::nullopt,
                    ttnn::Shape({1, 1, 32, 2048})),
                std::invalid_argument);
        }
        {
            GrReadConfig cfg = base;
            cfg.up_weight_format = WeightFormat::Q8Code;
            CHECK_THROWS_AS(
                plan_gr_read(8192, 288, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B), std::invalid_argument);
        }

        // Combined CBs exceeding L1 available bytes.
        {
            DenseStreamDeviceInfo tight = dev;
            const GrReadPlan full = plan_gr_read(8192, 288, dev, base, DataType::BFLOAT16, DataType::BFLOAT16);
            // Set L1 large enough for each sub-plan individually, but too small for combined minimum CBs.
            tight.l1_available_bytes = full.down.cb_bytes + full.up.cb_bytes - 1ULL;
            CHECK_THROWS_AS(
                plan_gr_read(8192, 288, tight, base, DataType::BFLOAT16, DataType::BFLOAT16), std::invalid_argument);
        }
    }
}  // TEST_SUITE("host")

TEST_SUITE("device") {
    TEST_CASE("gr_read bitwise matches gr_down + gr_up_mix across dtypes, fidelities, M_live, and L1/DRAM I/O") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto xn_vals = make_random_floats(32ULL * 8192ULL, 101, 0.5F);
        const Tensor xn_l1 = upload_tile_tensor(
            dev,
            xn_vals,
            32,
            8192,
            DataType::FLOAT32,
            gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c));
        const Tensor xn_dram = upload_tile_tensor(dev, xn_vals, 32, 8192, DataType::FLOAT32, MemoryConfig{});

        // 1. L1 handoff path (xn L1 16c, post L1 4-core, x_bf16 L1 + mirror DRAM), BFP8_b HiFi4 & BF16 HiFi2,
        //    M_live = 1, 2, 3, 4, 32.
        for (const auto& [dt, fid, seed] : {
                 std::tuple{DataType::BFLOAT8_B, MathFidelity::HiFi4, 201U},
                 std::tuple{DataType::BFLOAT16, MathFidelity::HiFi2, 202U},
             }) {
            const Tensor w_down = pack_w_down(dev, 288, dt, seed);
            const Tensor w_up = pack_w_up(dev, dt, seed + 10U);
            const Tensor act_ref =
                alloc_tile_tensor(dev, 32, 256, DataType::FLOAT32, gr_down_act_l1_memory_config(info));
            const Tensor post_ref =
                alloc_tile_tensor(dev, 128, 32, DataType::FLOAT32, gr_down_post_l1_memory_config(info));
            const Tensor post_got =
                alloc_tile_tensor(dev, 128, 32, DataType::FLOAT32, gr_down_post_l1_memory_config(info));
            const Tensor x_bf16_ref = alloc_tile_tensor(
                dev, 32, 2048, DataType::BFLOAT16, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
            const Tensor x_bf16_got = alloc_tile_tensor(
                dev, 32, 2048, DataType::BFLOAT16, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
            const Tensor mirror_ref = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, MemoryConfig{});
            const Tensor mirror_got = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, MemoryConfig{});

            const GrDownConfig dcfg{.emit_inject = true, .fidelity = fid};
            const GrUpMixConfig ucfg{.emit_bf16 = true, .emit_fp32 = false, .mirror_dram = true, .fidelity = fid};
            const GrReadConfig rcfg{
                .emit_inject = true, .emit_bf16 = true, .emit_fp32 = false, .mirror_dram = true, .fidelity = fid};

            for (const std::uint32_t m_live : {1U, 2U, 3U, 4U, 6U, 8U, 16U, 32U}) {
                const Tensor lr = make_live_rows_table(dev, m_live);
                gr_down(xn_l1, w_down, act_ref, post_ref, dcfg, lr);
                gr_up_mix(act_ref, xn_l1, w_up, x_bf16_ref, std::nullopt, mirror_ref, ucfg, lr);
                gr_read(xn_l1, w_down, w_up, post_got, x_bf16_got, std::nullopt, mirror_got, rcfg, lr);

                check_fp32_bitwise_rows(post_got, post_ref, m_live, 32, 4);
                check_bf16_bitwise_rows(x_bf16_got, x_bf16_ref, m_live, 2048);
                check_bf16_bitwise_rows(mirror_got, mirror_ref, m_live, 2048);
            }
        }

        // 2. DRAM I/O + emit_inject=false (final_mix shape) + both BF16 and FP32 outputs, no live_rows_table.
    }

    TEST_CASE("gr_read bitwise matches gr_down + gr_up_mix on DRAM I/O") {
        auto& dev = ttiom::test::dense::device();
        const auto xn_vals = make_random_floats(32ULL * 8192ULL, 101, 0.5F);
        const Tensor xn_dram = upload_tile_tensor(dev, xn_vals, 32, 8192, DataType::FLOAT32, MemoryConfig{});
        const Tensor w_down = pack_w_down(dev, 256, DataType::BFLOAT8_B, 301U);
        const Tensor w_up = pack_w_up(dev, DataType::BFLOAT16, 302U);
        const Tensor act_ref = alloc_tile_tensor(dev, 32, 256, DataType::FLOAT32, MemoryConfig{});
        const Tensor x_bf16_ref = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, MemoryConfig{});
        const Tensor x_bf16_got = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, MemoryConfig{});
        const Tensor x_fp32_ref = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, MemoryConfig{});
        const Tensor x_fp32_got = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, MemoryConfig{});

        const GrDownConfig dcfg{.emit_inject = false, .fidelity = MathFidelity::HiFi4};
        const GrUpMixConfig ucfg{
            .emit_bf16 = true, .emit_fp32 = true, .mirror_dram = false, .fidelity = MathFidelity::HiFi4};
        const GrReadConfig rcfg{
            .emit_inject = false,
            .emit_bf16 = true,
            .emit_fp32 = true,
            .mirror_dram = false,
            .fidelity = MathFidelity::HiFi4};

        gr_down(xn_dram, w_down, act_ref, std::nullopt, dcfg);
        gr_up_mix(act_ref, xn_dram, w_up, x_bf16_ref, x_fp32_ref, std::nullopt, ucfg);
        gr_read(xn_dram, w_down, w_up, std::nullopt, x_bf16_got, x_fp32_got, std::nullopt, rcfg);

        check_bf16_bitwise_rows(x_bf16_got, x_bf16_ref, 32, 2048);
        check_fp32_bitwise_rows(x_fp32_got, x_fp32_ref, 32, 2048);
    }

    TEST_CASE("gr_read bitwise matches gr_down + gr_up_mix on DRAM post and L1 FP32") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto xn_vals = make_random_floats(32ULL * 8192ULL, 101, 0.5F);
        const Tensor xn_dram = upload_tile_tensor(dev, xn_vals, 32, 8192, DataType::FLOAT32, MemoryConfig{});
        // 3. DRAM post_out + L1 FP32 out + DRAM FP32 mirror.
        {
            const Tensor w_down = pack_w_down(dev, 288, DataType::BFLOAT8_B, 401U);
            const Tensor w_up = pack_w_up(dev, DataType::BFLOAT8_B, 402U);
            const Tensor act_ref = alloc_tile_tensor(dev, 32, 256, DataType::FLOAT32, MemoryConfig{});
            const Tensor post_ref = alloc_tile_tensor(dev, 32, 32, DataType::FLOAT32, MemoryConfig{});
            const Tensor post_got = alloc_tile_tensor(dev, 32, 32, DataType::FLOAT32, MemoryConfig{});
            const Tensor x_fp32_ref = alloc_tile_tensor(
                dev, 32, 2048, DataType::FLOAT32, gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32));
            const Tensor x_fp32_got = alloc_tile_tensor(
                dev, 32, 2048, DataType::FLOAT32, gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32));
            const Tensor mirror_ref = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, MemoryConfig{});
            const Tensor mirror_got = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, MemoryConfig{});
            const Tensor lr = make_live_rows_table(dev, 1U);

            const GrDownConfig dcfg{.emit_inject = true, .fidelity = MathFidelity::HiFi4};
            const GrUpMixConfig ucfg{
                .emit_bf16 = false, .emit_fp32 = true, .mirror_dram = true, .fidelity = MathFidelity::HiFi4};
            const GrReadConfig rcfg{
                .emit_inject = true,
                .emit_bf16 = false,
                .emit_fp32 = true,
                .mirror_dram = true,
                .fidelity = MathFidelity::HiFi4};

            gr_down(xn_dram, w_down, act_ref, post_ref, dcfg, lr);
            gr_up_mix(act_ref, xn_dram, w_up, std::nullopt, x_fp32_ref, mirror_ref, ucfg, lr);
            gr_read(xn_dram, w_down, w_up, post_got, std::nullopt, x_fp32_got, mirror_got, rcfg, lr);

            check_fp32_bitwise_rows(post_got, post_ref, 1, 32);
            check_fp32_bitwise_rows(x_fp32_got, x_fp32_ref, 1, 2048);
            check_fp32_bitwise_rows(mirror_got, mirror_ref, 1, 2048);
        }
    }

    TEST_CASE("gr_read supports program cache hits and trace replay") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto xn_vals1 = make_random_floats(32ULL * 8192ULL, 501, 0.5F);
        const auto xn_vals2 = make_random_floats(32ULL * 8192ULL, 502, 0.5F);
        const auto xn_mc = gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c);
        const Tensor xn1 = upload_tile_tensor(dev, xn_vals1, 32, 8192, DataType::FLOAT32, xn_mc);
        const Tensor xn2 = upload_tile_tensor(dev, xn_vals2, 32, 8192, DataType::FLOAT32, xn_mc);
        const Tensor w_down = pack_w_down(dev, 288, DataType::BFLOAT8_B, 503U);
        const Tensor w_up = pack_w_up(dev, DataType::BFLOAT8_B, 504U);
        const Tensor act_ref = alloc_tile_tensor(dev, 32, 256, DataType::FLOAT32, gr_down_act_l1_memory_config(info));
        const Tensor post_ref = alloc_tile_tensor(dev, 128, 32, DataType::FLOAT32, gr_down_post_l1_memory_config(info));
        const Tensor post_got = alloc_tile_tensor(dev, 128, 32, DataType::FLOAT32, gr_down_post_l1_memory_config(info));
        const Tensor x_bf16_ref = alloc_tile_tensor(
            dev, 32, 2048, DataType::BFLOAT16, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
        const Tensor x_bf16_got = alloc_tile_tensor(
            dev, 32, 2048, DataType::BFLOAT16, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
        const Tensor lr = make_live_rows_table(dev, 2U);

        const GrDownConfig dcfg{.emit_inject = true, .fidelity = MathFidelity::HiFi4};
        const GrUpMixConfig ucfg{
            .emit_bf16 = true, .emit_fp32 = false, .mirror_dram = false, .fidelity = MathFidelity::HiFi4};
        const GrReadConfig rcfg{
            .emit_inject = true,
            .emit_bf16 = true,
            .emit_fp32 = false,
            .mirror_dram = false,
            .fidelity = MathFidelity::HiFi4};

        // Warmup compiles program.
        gr_down(xn2, w_down, act_ref, post_ref, dcfg, lr);
        gr_up_mix(act_ref, xn2, w_up, x_bf16_ref, std::nullopt, std::nullopt, ucfg, lr);
        gr_read(xn1, w_down, w_up, post_got, x_bf16_got, std::nullopt, std::nullopt, rcfg, lr);
        const std::size_t entries_after_warmup = dev.num_program_cache_entries();

        // Repeated call with different input buffer hits program cache and stays bitwise exact.
        gr_read(xn2, w_down, w_up, post_got, x_bf16_got, std::nullopt, std::nullopt, rcfg, lr);
        CHECK(dev.num_program_cache_entries() == entries_after_warmup);
        check_fp32_bitwise_rows(post_got, post_ref, 2, 32, 4);
        check_bf16_bitwise_rows(x_bf16_got, x_bf16_ref, 2, 2048);

        // Trace capture + replay.
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        gr_read(xn1, w_down, w_up, post_got, x_bf16_got, std::nullopt, std::nullopt, rcfg, lr);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
        ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);
        ttnn::operations::trace::release_trace(&dev, tid);

        gr_down(xn1, w_down, act_ref, post_ref, dcfg, lr);
        gr_up_mix(act_ref, xn1, w_up, x_bf16_ref, std::nullopt, std::nullopt, ucfg, lr);
        check_fp32_bitwise_rows(post_got, post_ref, 2, 32, 4);
        check_bf16_bitwise_rows(x_bf16_got, x_bf16_ref, 2, 2048);
    }

    TEST_CASE("gr_read Q8Code bitwise matches gr_down + gr_up_mix (Q8+Q8, Q8+BF16, BF16+Q8)") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        auto make_q8_down = [&](std::uint32_t n, unsigned seed) -> std::pair<Tensor, Tensor> {
            constexpr unsigned k = 8192;
            std::vector<std::byte> raw(n * 256 * kQ8BlockBytes);
            std::mt19937 rng(seed);
            for (unsigned col = 0; col < n; ++col) {
                for (unsigned block = 0; block < 256; ++block) {
                    auto* b = raw.data() + (col * 256 + block) * kQ8BlockBytes;
                    const unsigned d = (rng() & 0x83ffU) | 0x1400U;
                    b[0] = std::byte(d & 255);
                    b[1] = std::byte(d >> 8);
                    for (unsigned j = 0; j < 32; ++j) {
                        b[j + 2] = std::byte(int(rng() % 255) - 127);
                    }
                }
            }
            std::vector<std::byte> code((n / 32) * 256 * kQ8CodeTileBytes);
            std::vector<std::uint16_t> scales((n / 32) * k);
            REQUIRE_FALSE(
                pack_q8_0_bank_local(raw, k, n, 1, code, std::as_writable_bytes(std::span(scales))).has_value());
            const auto mc = gr_down_scale_memory_config(k, n, dev);
            const TensorSpec spec(
                ttnn::Shape({1, 1, n / 32, k}), TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), mc));
            return {
                upload_raw_tile_bytes(
                    dev,
                    std::move(code),
                    ttnn::Shape({1, 1, n, k}),
                    DataType::BFLOAT8_B,
                    gr_down_weight_memory_config(k, n, DataType::BFLOAT8_B, dev)),
                Tensor(HostBuffer(std::move(scales)), spec).to_device(&dev, mc)};
        };

        auto make_q8_up = [&](unsigned seed) -> std::pair<Tensor, Tensor> {
            const auto plan = plan_q8_code_matmul(256, 8192, info);
            const auto& g = plan.geometry;
            std::vector<std::byte> raw(g.n * g.kt * kQ8BlockBytes), code(g.padded_code_bytes);
            std::vector<std::uint16_t> scales(g.padded_scale_bytes / 2);
            std::mt19937 rng(seed);
            for (unsigned n = 0; n < g.n; ++n) {
                for (unsigned k = 0; k < g.kt; ++k) {
                    auto* block = raw.data() + (n * g.kt + k) * kQ8BlockBytes;
                    const unsigned mant = (n * 157 + k * 353 + (n / 32) * 83) % 1024;
                    const bool neg = ((n + k) % 3 == 0);
                    const std::uint16_t bits = static_cast<std::uint16_t>((neg ? 0x8000U : 0U) | 0x1400U | mant);
                    std::memcpy(block, &bits, 2);
                    for (unsigned j = 0; j < 32; ++j) {
                        block[2 + j] = std::byte(int(rng() % 255) - 127);
                    }
                }
            }
            REQUIRE_FALSE(pack_q8_0_bank_local(raw, g.k, g.n, g.banks, code, std::as_writable_bytes(std::span(scales)))
                              .has_value());
            const auto mc = q8_code_scale_memory_config(plan, dev);
            const TensorSpec spec(
                ttnn::Shape({1, 1, 32, 2048}), TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), mc));
            DenseStreamConfig ds_cfg;
            ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
            ds_cfg.placement = DenseStreamPlacement::Direct16c;
            ds_cfg.weight_format = WeightFormat::Q8Code;
            const DenseStreamPlan ds_plan =
                plan_dense_stream(256, 8192, info, ds_cfg, DataType::FLOAT32, DataType::BFLOAT8_B, DataType::FLOAT32);
            return {
                upload_raw_tile_bytes(
                    dev,
                    std::move(code),
                    ttnn::Shape({1, 1, 1024, 2048}),
                    DataType::BFLOAT8_B,
                    weight_memory_config(ds_plan, dev)),
                Tensor(HostBuffer(std::move(scales)), spec).to_device(&dev, mc)};
        };

        const auto xn_vals = make_random_floats(32ULL * 8192ULL, 701, 0.35F);
        const Tensor xn_l1 = upload_tile_tensor(
            dev,
            xn_vals,
            32,
            8192,
            DataType::FLOAT32,
            gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c));
        const auto [wd_q8, sd_q8] = make_q8_down(288, 702);
        const auto [wu_q8, su_q8] = make_q8_up(703);
        const Tensor wd_bf16 = pack_w_down(dev, 288, DataType::BFLOAT16, 704);
        const Tensor wu_bf16 = pack_w_up(dev, DataType::BFLOAT16, 705);

        const Tensor act_ref = alloc_tile_tensor(dev, 32, 256, DataType::FLOAT32, gr_down_act_l1_memory_config(info));
        const Tensor post_ref = alloc_tile_tensor(dev, 128, 32, DataType::FLOAT32, gr_down_post_l1_memory_config(info));
        const Tensor post_got = alloc_tile_tensor(dev, 128, 32, DataType::FLOAT32, gr_down_post_l1_memory_config(info));
        const Tensor x_bf16_ref = alloc_tile_tensor(
            dev, 32, 2048, DataType::BFLOAT16, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
        const Tensor x_bf16_got = alloc_tile_tensor(
            dev, 32, 2048, DataType::BFLOAT16, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));

        struct Combo {
            bool dq8;
            bool uq8;
        };
        for (const Combo c : {Combo{true, true}, Combo{true, false}, Combo{false, true}}) {
            const Tensor& wd = c.dq8 ? wd_q8 : wd_bf16;
            const Tensor& wu = c.uq8 ? wu_q8 : wu_bf16;
            const std::optional<Tensor> sd = c.dq8 ? std::optional<Tensor>(sd_q8) : std::nullopt;
            const std::optional<Tensor> su = c.uq8 ? std::optional<Tensor>(su_q8) : std::nullopt;
            const std::optional<WeightFormat> dfmt =
                c.dq8 ? std::optional<WeightFormat>(WeightFormat::Q8Code) : std::nullopt;
            const std::optional<WeightFormat> ufmt =
                c.uq8 ? std::optional<WeightFormat>(WeightFormat::Q8Code) : std::nullopt;

            const GrDownConfig dcfg{.emit_inject = true, .fidelity = MathFidelity::HiFi4, .weight_format = dfmt};
            const GrUpMixConfig ucfg{
                .emit_bf16 = true,
                .emit_fp32 = false,
                .mirror_dram = false,
                .fidelity = MathFidelity::HiFi4,
                .weight_format = ufmt};
            const GrReadConfig rcfg{
                .emit_inject = true,
                .emit_bf16 = true,
                .emit_fp32 = false,
                .mirror_dram = false,
                .fidelity = MathFidelity::HiFi4,
                .down_weight_format = dfmt,
                .up_weight_format = ufmt};

            for (const std::uint32_t m_live : {1U, 4U, 8U, 16U, 32U}) {
                INFO("dq8=" << c.dq8 << " uq8=" << c.uq8 << " m_live=" << m_live);
                const Tensor lr = make_live_rows_table(dev, m_live);
                gr_down(xn_l1, wd, act_ref, post_ref, dcfg, lr, sd);
                gr_up_mix(act_ref, xn_l1, wu, x_bf16_ref, std::nullopt, std::nullopt, ucfg, lr, su);
                gr_read(xn_l1, wd, wu, post_got, x_bf16_got, std::nullopt, std::nullopt, rcfg, lr, sd, su);

                check_fp32_bitwise_rows(post_got, post_ref, m_live, 32, 4);
                check_bf16_bitwise_rows(x_bf16_got, x_bf16_ref, m_live, 2048);
            }
        }

        // Validation: missing scales for Q8Code throws.
        const GrReadConfig q8_cfg{
            .emit_inject = true,
            .emit_bf16 = true,
            .emit_fp32 = false,
            .mirror_dram = false,
            .fidelity = MathFidelity::HiFi4,
            .down_weight_format = WeightFormat::Q8Code,
            .up_weight_format = WeightFormat::Q8Code};
        CHECK_THROWS_AS(
            gr_read(
                xn_l1,
                wd_q8,
                wu_q8,
                post_got,
                x_bf16_got,
                std::nullopt,
                std::nullopt,
                q8_cfg,
                std::nullopt,
                std::nullopt,
                su_q8),
            std::invalid_argument);
        CHECK_THROWS_AS(
            gr_read(
                xn_l1,
                wd_q8,
                wu_q8,
                post_got,
                x_bf16_got,
                std::nullopt,
                std::nullopt,
                q8_cfg,
                std::nullopt,
                sd_q8,
                std::nullopt),
            std::invalid_argument);
    }

    TEST_CASE(
        "gr_read Grid64c standalone and write_norm bitwise matches gr_write_norm + gr_read across modes, M_live, "
        "L1/DRAM, and trace (Exact)") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const MemoryConfig sh64 = gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded64c);
        const MemoryConfig sh16 = gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c);
        const MemoryConfig post_l1_mc = gr_down_post_l1_memory_config(info);
        const MemoryConfig y_l1_fp32_mc = gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32);
        const MemoryConfig x_l1_bf16_mc = gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16);
        const MemoryConfig x_l1_fp32_mc = gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32);

        const Tensor res_dram =
            upload_tile_tensor(dev, make_random_floats(32ULL * 8192ULL, 901, 0.4F), 32, 8192, DataType::FLOAT32);
        const Tensor res_l1_64 = ttnn::to_memory_config(res_dram, sh64);
        const Tensor y_dram =
            upload_tile_tensor(dev, make_random_floats(32ULL * 2048ULL, 902, 0.3F), 32, 2048, DataType::FLOAT32);
        const Tensor y_l1 = ttnn::to_memory_config(y_dram, y_l1_fp32_mc);
        const Tensor sh_dram =
            upload_tile_tensor(dev, make_random_floats(32ULL * 2048ULL, 903, 0.25F), 32, 2048, DataType::FLOAT32);
        const Tensor sh_l1 = ttnn::to_memory_config(sh_dram, y_l1_fp32_mc);
        const Tensor norm_w =
            upload_tile_tensor(dev, make_random_floats(32ULL * 8192ULL, 904, 0.2F), 32, 8192, DataType::BFLOAT16);

        const auto post_vals = make_random_floats(32ULL * 32ULL, 905, 0.5F);
        const Tensor post_in_dram = upload_tile_tensor(dev, post_vals, 32, 32, DataType::FLOAT32);
        std::vector<float> post_rep(128ULL * 32ULL);
        for (std::size_t r = 0; r < 4; ++r) {
            std::copy(
                post_vals.begin(), post_vals.end(), post_rep.begin() + static_cast<std::ptrdiff_t>(r * 32ULL * 32ULL));
        }
        const Tensor post_in_l1 = upload_tile_tensor(dev, post_rep, 128, 32, DataType::FLOAT32, post_l1_mc);

        const Tensor wd_bfp8 = pack_w_down(dev, 288, DataType::BFLOAT8_B, 906);
        const Tensor wd_bfp8_256 = pack_w_down(dev, 256, DataType::BFLOAT8_B, 907);
        const Tensor wu_bfp8 = pack_w_up(dev, DataType::BFLOAT8_B, 908);
        const Tensor wd_bf16 = pack_w_down(dev, 288, DataType::BFLOAT16, 909);
        const Tensor wu_bf16 = pack_w_up(dev, DataType::BFLOAT16, 910);

        const Tensor xn_ref16 = alloc_tile_tensor(dev, 32, 8192, DataType::FLOAT32, sh16);
        const Tensor xn_ref64 = alloc_tile_tensor(dev, 32, 8192, DataType::FLOAT32, sh64);
        const Tensor xn_got64 = alloc_tile_tensor(dev, 32, 8192, DataType::FLOAT32, sh64);
        const Tensor rout_ref = alloc_tile_tensor(dev, 32, 8192, DataType::FLOAT32, MemoryConfig{});
        const Tensor rout_got_dram = alloc_tile_tensor(dev, 32, 8192, DataType::FLOAT32, MemoryConfig{});
        const Tensor rout_got_l1 = alloc_tile_tensor(dev, 32, 8192, DataType::FLOAT32, sh64);
        const Tensor post_ref = alloc_tile_tensor(dev, 128, 32, DataType::FLOAT32, post_l1_mc);
        const Tensor post_got = alloc_tile_tensor(dev, 128, 32, DataType::FLOAT32, post_l1_mc);
        const Tensor x_bf16_ref = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, x_l1_bf16_mc);
        const Tensor x_bf16_got = alloc_tile_tensor(dev, 32, 2048, DataType::BFLOAT16, x_l1_bf16_mc);
        const Tensor x_fp32_ref = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, x_l1_fp32_mc);
        const Tensor x_fp32_got = alloc_tile_tensor(dev, 32, 2048, DataType::FLOAT32, x_l1_fp32_mc);

        constexpr float kEps = 1e-6f;

        // 0. Direct16c rejects write_mode != None on device.
        CHECK_THROWS_AS(
            gr_read(
                xn_ref16,
                wd_bfp8,
                wu_bfp8,
                post_got,
                x_bf16_got,
                std::nullopt,
                std::nullopt,
                GrReadConfig{
                    .emit_inject = true,
                    .emit_bf16 = true,
                    .fidelity = MathFidelity::HiFi2,
                    .write_mode = GrReadWriteMode::WriteNorm,
                    .eps = kEps,
                    .zero_centred = true,
                    .grid = GrReadGrid::Direct16c},
                std::nullopt,
                std::nullopt,
                std::nullopt,
                GrReadWriteArgs{
                    .residual = res_dram,
                    .y = y_dram,
                    .shared_y = std::nullopt,
                    .post_in = post_in_l1,
                    .norm_w = norm_w,
                    .residual_out = rout_got_dram}),
            std::invalid_argument);

        // 1. Standalone Grid64c (write_mode == None) vs Direct16c across BFP8/BF16 and M_live = 1, 4, 32.
        for (const bool bfp8 : {true, false}) {
            const Tensor& wd = bfp8 ? wd_bfp8 : wd_bf16;
            const Tensor& wu = bfp8 ? wu_bfp8 : wu_bf16;
            const MathFidelity fid = bfp8 ? MathFidelity::HiFi2 : MathFidelity::HiFi4;
            for (const std::uint32_t m_live : {1U, 4U, 32U}) {
                INFO("standalone bfp8=" << bfp8 << " m_live=" << m_live);
                const Tensor lr = make_live_rows_table(dev, m_live);
                gr_write_norm(
                    res_dram,
                    y_l1,
                    sh_l1,
                    post_in_l1,
                    norm_w,
                    rout_ref,
                    xn_ref16,
                    GrWriteNormConfig{.mode = GrWriteNormMode::WriteNormFfnCombine, .eps = kEps, .zero_centred = true},
                    lr);
                gr_write_norm(
                    res_dram,
                    y_l1,
                    sh_l1,
                    post_in_l1,
                    norm_w,
                    rout_ref,
                    xn_ref64,
                    GrWriteNormConfig{.mode = GrWriteNormMode::WriteNormFfnCombine, .eps = kEps, .zero_centred = true},
                    lr);
                gr_read(
                    xn_ref16,
                    wd,
                    wu,
                    post_ref,
                    x_bf16_ref,
                    std::nullopt,
                    std::nullopt,
                    GrReadConfig{.emit_inject = true, .emit_bf16 = true, .fidelity = fid},
                    lr);
                gr_read(
                    xn_ref64,
                    wd,
                    wu,
                    post_got,
                    x_bf16_got,
                    std::nullopt,
                    std::nullopt,
                    GrReadConfig{.emit_inject = true, .emit_bf16 = true, .fidelity = fid, .grid = GrReadGrid::Grid64c},
                    lr);
                check_fp32_bitwise_rows(post_got, post_ref, m_live, 32, 4);
                check_bf16_bitwise_rows(x_bf16_got, x_bf16_ref, m_live, 2048);
            }
        }

        // 2. Fused Grid64c WriteNorm + WriteNormFfnCombine across M_live = 1, 2, 4, 32, L1/DRAM I/O, inject/no-inject,
        //    BF16/FP32 output, BFP8/BF16 weights.
        struct Case {
            GrReadWriteMode mode;
            bool bfp8;
            bool emit_inject;
            bool emit_fp32;
            bool res_l1;
            bool y_l1;
            bool post_l1;
        };
        const std::vector<Case> cases = {
            {GrReadWriteMode::WriteNorm, true, true, false, false, false, true},
            {GrReadWriteMode::WriteNorm, true, true, true, true, true, true},
            {GrReadWriteMode::WriteNormFfnCombine, true, true, false, false, true, true},
            {GrReadWriteMode::WriteNormFfnCombine, true, false, true, true, true, false},
            {GrReadWriteMode::WriteNorm, false, true, false, false, false, true},
        };
        for (const Case& c : cases) {
            const bool ffn = (c.mode == GrReadWriteMode::WriteNormFfnCombine);
            const Tensor& wd = c.bfp8 ? (c.emit_inject ? wd_bfp8 : wd_bfp8_256) : wd_bf16;
            const Tensor& wu = c.bfp8 ? wu_bfp8 : wu_bf16;
            const MathFidelity fid = c.bfp8 ? MathFidelity::HiFi2 : MathFidelity::HiFi4;
            const Tensor& y_in = c.y_l1 ? y_l1 : y_dram;
            const std::optional<Tensor> sh_in = ffn ? std::optional<Tensor>(c.y_l1 ? sh_l1 : sh_dram) : std::nullopt;
            const Tensor& pin = c.post_l1 ? post_in_l1 : post_in_dram;

            for (const std::uint32_t m_live : {1U, 2U, 4U, 32U}) {
                INFO(
                    "mode=" << static_cast<int>(c.mode) << " bfp8=" << c.bfp8 << " inject=" << c.emit_inject
                            << " fp32=" << c.emit_fp32 << " res_l1=" << c.res_l1 << " y_l1=" << c.y_l1
                            << " post_l1=" << c.post_l1 << " m_live=" << m_live);
                const Tensor lr = make_live_rows_table(dev, m_live);

                gr_write_norm(
                    res_dram,
                    y_in,
                    sh_in,
                    pin,
                    norm_w,
                    rout_ref,
                    xn_ref16,
                    GrWriteNormConfig{
                        .mode = ffn ? GrWriteNormMode::WriteNormFfnCombine : GrWriteNormMode::WriteNorm,
                        .eps = kEps,
                        .zero_centred = true},
                    lr);
                gr_read(
                    xn_ref16,
                    wd,
                    wu,
                    c.emit_inject ? std::optional<Tensor>(post_ref) : std::nullopt,
                    x_bf16_ref,
                    c.emit_fp32 ? std::optional<Tensor>(x_fp32_ref) : std::nullopt,
                    std::nullopt,
                    GrReadConfig{
                        .emit_inject = c.emit_inject, .emit_bf16 = true, .emit_fp32 = c.emit_fp32, .fidelity = fid},
                    lr);

                const Tensor& res_in = c.res_l1 ? res_l1_64 : res_dram;
                const Tensor& rout_got = c.res_l1 ? rout_got_l1 : rout_got_dram;
                gr_read(
                    xn_got64,
                    wd,
                    wu,
                    c.emit_inject ? std::optional<Tensor>(post_got) : std::nullopt,
                    x_bf16_got,
                    c.emit_fp32 ? std::optional<Tensor>(x_fp32_got) : std::nullopt,
                    std::nullopt,
                    GrReadConfig{
                        .emit_inject = c.emit_inject,
                        .emit_bf16 = true,
                        .emit_fp32 = c.emit_fp32,
                        .fidelity = fid,
                        .write_mode = c.mode,
                        .eps = kEps,
                        .zero_centred = true,
                        .grid = GrReadGrid::Grid64c},
                    lr,
                    std::nullopt,
                    std::nullopt,
                    GrReadWriteArgs{
                        .residual = res_in,
                        .y = y_in,
                        .shared_y = sh_in,
                        .post_in = pin,
                        .norm_w = norm_w,
                        .residual_out = rout_got});

                check_fp32_bitwise_rows(rout_got, rout_ref, m_live, 8192);
                check_fp32_bitwise_rows(xn_got64, xn_ref16, m_live, 8192);
                check_bf16_bitwise_rows(x_bf16_got, x_bf16_ref, m_live, 2048);
                if (c.emit_fp32) {
                    check_fp32_bitwise_rows(x_fp32_got, x_fp32_ref, m_live, 2048);
                }
                if (c.emit_inject) {
                    check_fp32_bitwise_rows(post_got, post_ref, m_live, 32, 4);
                }
            }
        }

        // 3. Metal trace replay parity on Grid64c with dynamic M_live = 1 -> 4 -> 32.
        const Tensor lr_trace = make_live_rows_table(dev, 1U);
        const GrReadConfig trace_cfg{
            .emit_inject = true,
            .emit_bf16 = true,
            .fidelity = MathFidelity::HiFi2,
            .write_mode = GrReadWriteMode::WriteNormFfnCombine,
            .eps = kEps,
            .zero_centred = true,
            .grid = GrReadGrid::Grid64c};
        const GrReadWriteArgs trace_wn{
            .residual = res_l1_64,
            .y = y_l1,
            .shared_y = sh_l1,
            .post_in = post_in_l1,
            .norm_w = norm_w,
            .residual_out = rout_got_l1};
        // Warmup compile before trace capture.
        gr_read(
            xn_got64,
            wd_bfp8,
            wu_bfp8,
            post_got,
            x_bf16_got,
            std::nullopt,
            std::nullopt,
            trace_cfg,
            lr_trace,
            std::nullopt,
            std::nullopt,
            trace_wn);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, std::nullopt);
        gr_read(
            xn_got64,
            wd_bfp8,
            wu_bfp8,
            post_got,
            x_bf16_got,
            std::nullopt,
            std::nullopt,
            trace_cfg,
            lr_trace,
            std::nullopt,
            std::nullopt,
            trace_wn);
        ttnn::operations::trace::end_trace_capture(&dev, tid, std::nullopt);

        for (const std::uint32_t m_live : {1U, 4U, 32U}) {
            const Tensor lr_src = make_live_rows_table(dev, m_live);
            ttnn::copy(lr_src, lr_trace);
            ttnn::operations::trace::execute_trace(&dev, tid, std::nullopt, true);

            gr_write_norm(
                res_dram,
                y_l1,
                sh_l1,
                post_in_l1,
                norm_w,
                rout_ref,
                xn_ref16,
                GrWriteNormConfig{.mode = GrWriteNormMode::WriteNormFfnCombine, .eps = kEps, .zero_centred = true},
                lr_src);
            gr_read(
                xn_ref16,
                wd_bfp8,
                wu_bfp8,
                post_ref,
                x_bf16_ref,
                std::nullopt,
                std::nullopt,
                GrReadConfig{.emit_inject = true, .emit_bf16 = true, .fidelity = MathFidelity::HiFi2},
                lr_src);

            check_fp32_bitwise_rows(rout_got_l1, rout_ref, m_live, 8192);
            check_bf16_bitwise_rows(x_bf16_got, x_bf16_ref, m_live, 2048);
            check_fp32_bitwise_rows(post_got, post_ref, m_live, 32, 4);
        }
        ttnn::operations::trace::release_trace(&dev, tid);
    }
}  // TEST_SUITE("device")
