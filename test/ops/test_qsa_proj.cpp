// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "dense/compute_config.hpp"
#include "device_fixture.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ops/qsa_proj/plan.hpp"
#include "q8_reference.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/qsa_proj.hpp"

using namespace ttiom::ops;
using namespace ttiom::ops::detail;
using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::TensorMemoryLayout;
using ttnn::DataType;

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

std::array<QsaProjBlockInput, 4> default_bf16_blocks() {
    return {{
        {.kind = QsaProjKind::QGate, .w_dtype = DataType::BFLOAT16, .fidelity = MathFidelity::HiFi4},
        {.kind = QsaProjKind::K, .w_dtype = DataType::BFLOAT16, .fidelity = MathFidelity::HiFi4},
        {.kind = QsaProjKind::V, .w_dtype = DataType::BFLOAT16, .fidelity = MathFidelity::HiFi4},
        {.kind = QsaProjKind::IndexQK, .w_dtype = DataType::BFLOAT16, .fidelity = MathFidelity::HiFi4},
    }};
}

std::uint32_t read_u32(const std::vector<std::byte>& buf, std::size_t tile_idx, std::size_t tile_bytes) {
    std::uint32_t v = 0;
    std::memcpy(&v, buf.data() + tile_idx * tile_bytes, sizeof(v));
    return v;
}

void write_u32(std::vector<std::byte>& buf, std::size_t tile_idx, std::size_t tile_bytes, std::uint32_t v) {
    std::memcpy(buf.data() + tile_idx * tile_bytes, &v, sizeof(v));
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("Q8 scales follow their block and consume FP32 slots in both plans") {
        auto dev = p150a_device();
        auto blocks = default_bf16_blocks();
        std::swap(blocks[0], blocks[1]);
        auto& k = blocks[0];
        k.w_dtype = DataType::BFLOAT8_B;
        k.weight_format = WeightFormat::Q8Code;
        const QsaProjConfig cfg{.blk_k = 8, .ring_depth = 3};
        const auto decode = [&] { return plan_qsa_proj_decode(dev, cfg, DataType::FLOAT32, blocks); };
        const auto chunk = [&] { return plan_qsa_proj_prefill(16, dev, cfg, DataType::FLOAT32, blocks); };
        CHECK_THROWS_AS(decode(), std::invalid_argument);
        using namespace tt::tt_metal;
        const MemoryConfig mc(
            TensorMemoryLayout::WIDTH_SHARDED,
            BufferType::DRAM,
            ShardSpec(CoreRangeSet(CoreRange({0, 0}, {7, 0})), {2, 2048}, ShardOrientation::ROW_MAJOR));
        const TensorSpec valid(
            ttnn::Shape({1, 1, 2, 16384}), TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), mc));
        const TensorSpec invalid(
            ttnn::Shape({1, 1, 2, 16384}),
            TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        k.scales = &invalid;
        CHECK_THROWS_AS(chunk(), std::invalid_argument);
        k.scales = &valid;
        CHECK(decode().blocks[1].weight_format == WeightFormat::Q8Code);
        CHECK(decode().cb_bytes == 64 * 4096 + 24 * (2048 + 1088 + 4096) + 4 * 6144);
        CHECK(chunk().cb_bytes == 64 * 4096 + 16 * (2048 + 1088 + 4096) + 2 * 6144);
        k.fidelity = MathFidelity::HiFi2;
        CHECK_THROWS_AS(chunk(), std::invalid_argument);
        k.fidelity = MathFidelity::HiFi4;
        k.weight_format.reset();
        CHECK_THROWS_AS(decode(), std::invalid_argument);
        k.weight_format = WeightFormat::Q8Code;
        dev.l1_available_bytes = chunk().cb_bytes - 1;
        CHECK_THROWS_AS(chunk(), std::invalid_argument);
        CHECK_THROWS_AS(decode(), std::invalid_argument);
    }
    TEST_CASE("pack_qsa_proj_weights_inplace round-trips all 4 kinds, preserves RoPE order, zeroes IndexQK pad") {
        constexpr std::size_t tile_bytes = 32;
        constexpr std::uint32_t banks = 8;
        constexpr std::uint32_t kt = kQsaProjKt;

        const std::array<std::pair<QsaProjKind, std::uint32_t>, 4> kinds{{
            {QsaProjKind::QGate, kQsaProjQGateN},
            {QsaProjKind::K, kQsaProjKN},
            {QsaProjKind::V, kQsaProjVN},
            {QsaProjKind::IndexQK, kQsaProjIndexQKN},
        }};

        for (const auto& [kind, n] : kinds) {
            CAPTURE(n);
            const std::uint32_t nt = n / kQsaProjTile;
            const std::uint32_t nt_per_bank = (nt + banks - 1) / banks;
            const std::size_t total_tiles = std::size_t{kt} * banks * nt_per_bank;

            // Tag every (k, n) tile with a unique non-zero RoPE-sensitive column signature;
            // pre-fill trailing pad slots with 0xDEADBEEF to verify packer zeroes them.
            std::vector<std::byte> orig(total_tiles * tile_bytes, std::byte{0});
            for (std::uint32_t k = 0; k < kt; ++k) {
                for (std::uint32_t col = 0; col < nt; ++col) {
                    const std::uint32_t tag = (k << 12U) | (col + 1U);
                    write_u32(orig, std::size_t{k} * nt + col, tile_bytes, tag);
                }
            }
            std::vector<std::byte> buf = orig;
            for (std::size_t t = std::size_t{kt} * nt; t < total_tiles; ++t) {
                write_u32(buf, t, tile_bytes, 0xDEADBEEFU);
            }

            pack_qsa_proj_weights_inplace(kind, buf, tile_bytes, kQsaProjK, n, banks);

            // Verify every valid (k, col) lands at its exact BankLocalNMajor bank/local offset,
            // preserving exact per-head RoPE column ordering, and every padded bank slot is zeroed.
            const std::size_t row_stride = std::size_t{banks} * kt;
            for (std::uint32_t b = 0; b < banks; ++b) {
                const auto [valid_n, out_base] = bank_n_range(nt, banks, b);
                for (std::uint32_t nl = 0; nl < nt_per_bank; ++nl) {
                    for (std::uint32_t k = 0; k < kt; ++k) {
                        const std::size_t dst = std::size_t{nl} * row_stride + std::size_t{b} * kt + k;
                        if (nl < valid_n) {
                            const std::uint32_t col = out_base + nl;
                            const auto [mapped_b, mapped_nl] = qsa_proj_nmajor_bank_col(col, nt, banks);
                            CHECK(mapped_b == b);
                            CHECK(mapped_nl == nl);
                            CHECK(read_u32(buf, dst, tile_bytes) == ((k << 12U) | (col + 1U)));
                        } else {
                            CHECK(read_u32(buf, dst, tile_bytes) == 0U);
                        }
                    }
                }
            }

            unpack_bank_local_nmajor_inplace(buf, tile_bytes, kt, nt, banks);
            CHECK(buf == orig);
        }

        // Negative shape validation on pack_qsa_proj_weights_inplace.
        std::vector<std::byte> dummy(64);
        CHECK_THROWS_AS(
            pack_qsa_proj_weights_inplace(QsaProjKind::QGate, dummy, 32, 1024, 8192, 8), std::invalid_argument);
        CHECK_THROWS_AS(
            pack_qsa_proj_weights_inplace(QsaProjKind::QGate, dummy, 32, 2048, 4096, 8), std::invalid_argument);
        CHECK_THROWS_AS(
            pack_qsa_proj_weights_inplace(QsaProjKind::IndexQK, dummy, 32, 2048, 1024, 8), std::invalid_argument);
        CHECK_THROWS_AS(pack_qsa_proj_weights_inplace(QsaProjKind::K, dummy, 32, 2048, 512, 0), std::invalid_argument);
    }

    TEST_CASE("qsa_proj_weight_memory_config_from_info matches BankLocalNMajor DRAM WIDTH_SHARDED") {
        const auto dev = p150a_device();
        const std::array<std::tuple<QsaProjKind, std::uint32_t, std::uint32_t>, 4> expected{{
            {QsaProjKind::QGate, 8192, 32 * 32},
            {QsaProjKind::K, 512, 2 * 32},
            {QsaProjKind::V, 512, 2 * 32},
            {QsaProjKind::IndexQK, 640, 3 * 32},
        }};

        for (const auto& [kind, n, shard_h] : expected) {
            const MemoryConfig mc = qsa_proj_weight_memory_config_from_info(kind, kQsaProjK, n, dev);
            CHECK(mc.buffer_type() == BufferType::DRAM);
            CHECK(mc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED);
            REQUIRE(mc.shard_spec().has_value());
            CHECK(mc.shard_spec()->shape[0] == shard_h);
            CHECK(mc.shard_spec()->shape[1] == kQsaProjK);
            CHECK(mc.shard_spec()->grid.num_cores() == dev.banks);
            CHECK(mc.shard_spec()->orientation == ShardOrientation::ROW_MAJOR);
        }

        CHECK_THROWS_AS(
            qsa_proj_weight_memory_config_from_info(QsaProjKind::QGate, 1024, 8192, dev), std::invalid_argument);
        CHECK_THROWS_AS(
            qsa_proj_weight_memory_config_from_info(QsaProjKind::IndexQK, 2048, 1024, dev), std::invalid_argument);
        QsaProjConfig bad_cfg;
        bad_cfg.placement = DenseStreamPlacement::Spread10;
        CHECK_THROWS_AS(
            qsa_proj_weight_memory_config_from_info(QsaProjKind::QGate, 2048, 8192, dev, bad_cfg),
            std::invalid_argument);
    }

    TEST_CASE("qsa_proj_qgate_split maps 16 heads x (8 q | 8 gate) bijectively") {
        std::array<int, kQsaProjHalfQGateNt> q_seen{};
        std::array<int, kQsaProjHalfQGateNt> gate_seen{};
        for (std::uint32_t t = 0; t < kQsaProjQGateNt; ++t) {
            const auto [is_gate, dst] = qsa_proj_qgate_split(t);
            const std::uint32_t head = t / 16U;
            const std::uint32_t local = t % 16U;
            CHECK(is_gate == (local >= 8U));
            CHECK(dst == head * 8U + (local % 8U));
            REQUIRE(dst < kQsaProjHalfQGateNt);
            if (is_gate) {
                gate_seen[dst]++;
            } else {
                q_seen[dst]++;
            }
        }
        for (std::uint32_t i = 0; i < kQsaProjHalfQGateNt; ++i) {
            CHECK(q_seen[i] == 1);
            CHECK(gate_seen[i] == 1);
        }
    }

    TEST_CASE("plan_qsa_proj_decode canonicalizes order, balances all 4 blocks, and excludes IndexQK pad") {
        const auto dev = p150a_device();
        // Deliberately scrambled order + mixed formats & fidelities.
        const std::array<QsaProjBlockInput, 4> scrambled{{
            {.kind = QsaProjKind::IndexQK, .w_dtype = DataType::BFLOAT4_B, .fidelity = MathFidelity::LoFi},
            {.kind = QsaProjKind::V, .w_dtype = DataType::BFLOAT16, .fidelity = MathFidelity::HiFi4},
            {.kind = QsaProjKind::QGate, .w_dtype = DataType::BFLOAT8_B, .fidelity = MathFidelity::HiFi2},
            {.kind = QsaProjKind::K, .w_dtype = DataType::BFLOAT16, .fidelity = MathFidelity::HiFi4},
        }};

        const QsaProjDecodePlan p = plan_qsa_proj_decode(dev, {}, DataType::FLOAT32, scrambled, /*has_live_rows=*/true);
        CHECK(p.total_cores == 16);
        CHECK(p.kt == 64);
        CHECK(p.blk_k == 32);
        CHECK(p.ring_depth == 4);
        CHECK(p.chunks_per_n == 2);
        CHECK(p.has_bf16);
        CHECK(p.has_bfp8);
        CHECK(p.has_bfp4);
        CHECK(p.has_live_rows);
        CHECK(p.cb_bytes <= dev.l1_available_bytes);

        // Canonical order: 0=QGate, 1=K, 2=V, 3=IndexQK.
        CHECK(p.blocks[0].kind == QsaProjKind::QGate);
        CHECK(p.blocks[0].weight_format == WeightFormat::Bfp8B);
        CHECK(p.blocks[0].fidelity == MathFidelity::HiFi2);
        CHECK(p.blocks[1].kind == QsaProjKind::K);
        CHECK(p.blocks[1].weight_format == WeightFormat::Bf16);
        CHECK(p.blocks[2].kind == QsaProjKind::V);
        CHECK(p.blocks[2].weight_format == WeightFormat::Bf16);
        CHECK(p.blocks[3].kind == QsaProjKind::IndexQK);
        CHECK(p.blocks[3].weight_format == WeightFormat::Bfp4B);
        CHECK(p.blocks[3].fidelity == MathFidelity::LoFi);

        // Every valid output tile [0, nt) of every block is owned by exactly one core; zero padded slots read.
        for (std::uint32_t b = 0; b < kQsaProjNumBlocks; ++b) {
            const std::uint32_t nt = p.blocks[b].nt;
            std::vector<int> owned(nt, 0);
            for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                const std::uint32_t bank = p.core_bank[cid];
                const auto [valid_n, out_base] = bank_n_range(nt, dev.banks, bank);
                CHECK(p.core_out_tile_base[b][cid] == out_base);
                CHECK(p.core_n_end[b][cid] <= valid_n);  // never touches padded bank slot!
                for (std::uint32_t nl = p.core_n_start[b][cid]; nl < p.core_n_end[b][cid]; ++nl) {
                    const std::uint32_t g = out_base + nl;
                    REQUIRE(g < nt);
                    owned[g]++;
                }
            }
            for (int c : owned) {
                CHECK(c == 1);
            }
        }
    }

    TEST_CASE("plan_qsa_proj_prefill builds balanced 11-column 28-tile partition and valid M-passes") {
        const auto dev = p150a_device();
        const auto blocks = default_bf16_blocks();

        // R = 64 (M_tiles = 2) -> 2x11 grid, max_rh = 1, 1 pass.
        const auto p64 = plan_qsa_proj_prefill(2, dev, {}, DataType::FLOAT32, blocks);
        CHECK(p64.grid_r == 2);
        CHECK(p64.grid_c == 11);
        CHECK(p64.max_rh == 1);
        CHECK(p64.num_m_passes == 1);
        CHECK(p64.blk_k == 16);
        CHECK(p64.cb_bytes <= dev.l1_available_bytes);

        // R = 96 (M_tiles = 3) -> 3x11 grid, max_rh = 1, 1 pass.
        const auto p96 = plan_qsa_proj_prefill(3, dev, {}, DataType::BFLOAT16, blocks);
        CHECK(p96.grid_r == 3);
        CHECK(p96.grid_c == 11);
        CHECK(p96.max_rh == 1);
        CHECK(p96.num_m_passes == 1);
        CHECK(p96.cb_bytes <= dev.l1_available_bytes);

        // R = 352 (M_tiles = 11) -> 10x11 grid, max_rh = 2, 1 pass with partial + idle rows.
        const auto p352 = plan_qsa_proj_prefill(11, dev, {}, DataType::FLOAT32, blocks);
        CHECK(p352.grid_r == 10);
        CHECK(p352.grid_c == 11);
        CHECK(p352.max_rh == 2);
        CHECK(p352.num_m_passes == 1);
        CHECK(p352.cb_bytes <= dev.l1_available_bytes);

        // R = 512 (M_tiles = 16) -> 8x11 = 88 cores, max_rh = 2, 1 pass.
        const auto p512 = plan_qsa_proj_prefill(16, dev, {}, DataType::FLOAT32, blocks);
        CHECK(p512.grid_r == 8);
        CHECK(p512.grid_c == 11);
        CHECK(p512.max_rh == 2);
        CHECK(p512.num_m_passes == 1);
        CHECK(p512.cb_bytes <= dev.l1_available_bytes);

        // R = 2048 (M_tiles = 64) -> 8x11 = 88 cores, max_rh = 2, 4 passes.
        const auto p2048 = plan_qsa_proj_prefill(64, dev, {}, DataType::FLOAT32, blocks);
        CHECK(p2048.grid_r == 8);
        CHECK(p2048.grid_c == 11);
        CHECK(p2048.max_rh == 2);
        CHECK(p2048.num_m_passes == 4);
        CHECK(p2048.cb_bytes <= dev.l1_available_bytes);

        // Verify exact 28-tile column balance across all 11 columns and full tile coverage per block.
        std::vector<std::uint32_t> col_totals(p512.grid_c, 0);
        for (std::uint32_t b = 0; b < kQsaProjNumBlocks; ++b) {
            const std::uint32_t nt = p512.blocks[b].nt;
            std::vector<int> owned(nt, 0);
            for (std::uint32_t c = 0; c < p512.grid_c; ++c) {
                const std::uint32_t s = p512.col_n_start[b][c];
                const std::uint32_t e = p512.col_n_end[b][c];
                CHECK(s <= e);
                col_totals[c] += (e - s);
                for (std::uint32_t n = s; n < e; ++n) {
                    REQUIRE(n < nt);
                    owned[n]++;
                }
            }
            for (int cnt : owned) {
                CHECK(cnt == 1);
            }
        }
        for (std::uint32_t c = 0; c < p512.grid_c; ++c) {
            CHECK(col_totals[c] == 28U);
        }
    }

    TEST_CASE("plan_qsa_proj_decode and plan_qsa_proj_prefill reject invalid inputs") {
        const auto dev = p150a_device();
        const auto blocks = default_bf16_blocks();

        // Missing or duplicate block kinds.
        CHECK_THROWS_AS(
            plan_qsa_proj_decode(dev, {}, DataType::FLOAT32, std::span(blocks).first(3)), std::invalid_argument);
        auto dup = blocks;
        dup[3].kind = QsaProjKind::QGate;
        CHECK_THROWS_AS(plan_qsa_proj_decode(dev, {}, DataType::FLOAT32, dup), std::invalid_argument);

        // Bad x dtype.
        CHECK_THROWS_AS(plan_qsa_proj_decode(dev, {}, DataType::BFLOAT8_B, blocks), std::invalid_argument);

        // Non-Direct16c placement.
        QsaProjConfig bad_place;
        bad_place.placement = DenseStreamPlacement::Spread10;
        CHECK_THROWS_AS(plan_qsa_proj_decode(dev, bad_place, DataType::FLOAT32, blocks), std::invalid_argument);

        // Bad blk_k / ring_depth.
        QsaProjConfig bad_blk;
        bad_blk.blk_k = 7;
        CHECK_THROWS_AS(plan_qsa_proj_decode(dev, bad_blk, DataType::FLOAT32, blocks), std::invalid_argument);
        QsaProjConfig bad_ring;
        bad_ring.ring_depth = 1;
        CHECK_THROWS_AS(plan_qsa_proj_decode(dev, bad_ring, DataType::FLOAT32, blocks), std::invalid_argument);

        // Mismatched explicit weight_format vs w_dtype.
        auto bad_fmt = blocks;
        bad_fmt[0].weight_format = WeightFormat::Bfp8B;  // w_dtype is BFLOAT16
        CHECK_THROWS_AS(plan_qsa_proj_decode(dev, {}, DataType::FLOAT32, bad_fmt), std::invalid_argument);

        // Q8Code requires BFLOAT8_B storage tiles.
        auto q8_bad = blocks;
        q8_bad[0].weight_format = WeightFormat::Q8Code;  // w_dtype is BFLOAT16
        CHECK_THROWS_AS(plan_qsa_proj_decode(dev, {}, DataType::FLOAT32, q8_bad), std::invalid_argument);

        // L1 overflow.
        auto tiny_dev = dev;
        tiny_dev.l1_available_bytes = 64ULL << 10;
        CHECK_THROWS_AS(plan_qsa_proj_decode(tiny_dev, {}, DataType::FLOAT32, blocks), std::invalid_argument);
        CHECK_THROWS_AS(plan_qsa_proj_prefill(16, tiny_dev, {}, DataType::FLOAT32, blocks), std::invalid_argument);

        // Prefill requires m_tiles >= 2.
        CHECK_THROWS_AS(plan_qsa_proj_prefill(0, dev, {}, DataType::FLOAT32, blocks), std::invalid_argument);
        CHECK_THROWS_AS(plan_qsa_proj_prefill(1, dev, {}, DataType::FLOAT32, blocks), std::invalid_argument);
    }
}

namespace {

using tt::tt_metal::HostBuffer;
using tt::tt_metal::Layout;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;
using ttnn::Tensor;

std::vector<float> make_random_floats(std::size_t n, std::uint32_t seed, float scale = 0.25F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, scale);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

std::vector<float> quantize_bf16(const std::vector<float>& src) {
    std::vector<float> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        out[i] = static_cast<float>(bfloat16(src[i]));
    }
    return out;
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
    ttnn::MeshDevice& dev,
    std::uint32_t rows,
    std::uint32_t cols,
    DataType dt,
    const MemoryConfig& mc = MemoryConfig{}) {
    return ttnn::zeros(ttnn::Shape({1, 1, rows, cols}), dt, Layout::TILE, std::ref(dev), mc);
}

std::vector<float> read_row_major_fp32(const Tensor& t) {
    Tensor inter = t.memory_config().is_sharded() ? ttnn::to_memory_config(t, MemoryConfig{}) : t;
    Tensor fp32 = (inter.dtype() != DataType::FLOAT32) ? ttnn::typecast(inter, DataType::FLOAT32) : inter;
    return ttnn::to_layout(fp32, Layout::ROW_MAJOR).to_vector<float>();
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

struct PackedWeight {
    Tensor dev;
    std::vector<float> deq;
};

PackedWeight pack_qsa_weight_device(
    ttnn::MeshDevice& dev,
    const DenseStreamDeviceInfo& info,
    QsaProjKind kind,
    const std::vector<float>& w_vals,
    DataType dt) {
    const std::uint32_t n = qsa_proj_expected_n(kind);
    const std::uint32_t nt = n / kQsaProjTile;
    const std::uint32_t nt_per_bank = (nt + info.banks - 1U) / info.banks;
    const Tensor w_inter = upload_tile_tensor(dev, w_vals, kQsaProjK, n, dt);
    std::vector<float> deq = read_row_major_fp32(w_inter);
    const std::size_t tile_bytes = dense_stream_tile_bytes(dt);
    std::vector<std::byte> raw = extract_raw_tile_bytes(w_inter);
    raw.resize(std::size_t{kQsaProjKt} * info.banks * nt_per_bank * tile_bytes, std::byte{0});
    pack_qsa_proj_weights_inplace(kind, raw, tile_bytes, kQsaProjK, n, info.banks);
    const MemoryConfig w_mc = qsa_proj_weight_memory_config(kind, kQsaProjK, n, info, dev);
    const ttnn::Shape packed_shape({1, 1, nt_per_bank * kQsaProjTile, info.banks * kQsaProjK});
    return {upload_raw_tile_bytes(dev, std::move(raw), packed_shape, dt, w_mc), std::move(deq)};
}

// Parallel host FP64 reference matmul for selected row indices.
std::vector<float> host_matmul_fp64_rows(
    const std::vector<float>& x,
    const std::vector<float>& w,
    const std::vector<std::uint32_t>& rows,
    std::uint32_t k,
    std::uint32_t n) {
    std::vector<float> y(rows.size() * n, 0.0F);
    const std::uint32_t n_threads = std::min<std::uint32_t>(
        8U, std::max<std::uint32_t>(1U, static_cast<std::uint32_t>(std::thread::hardware_concurrency())));
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (std::uint32_t tid = 0; tid < n_threads; ++tid) {
        pool.emplace_back([&, tid]() {
            std::vector<double> acc(n);
            for (std::size_t ri = tid; ri < rows.size(); ri += n_threads) {
                const std::uint32_t r = rows[ri];
                const float* xr = x.data() + std::size_t{r} * k;
                float* yr = y.data() + ri * n;
                std::fill(acc.begin(), acc.end(), 0.0);
                for (std::uint32_t i = 0; i < k; ++i) {
                    const double xi = static_cast<double>(xr[i]);
                    const float* wi = w.data() + std::size_t{i} * n;
                    for (std::uint32_t c = 0; c < n; ++c) {
                        acc[c] += xi * static_cast<double>(wi[c]);
                    }
                }
                for (std::uint32_t c = 0; c < n; ++c) {
                    yr[c] = static_cast<float>(acc[c]);
                }
            }
        });
    }
    for (auto& th : pool) {
        th.join();
    }
    return y;
}

// Reference head-interleaved split of [R, 8192] into q [R, 4096] and gate [R, 4096]:
// head h in [0, 16) has q at cols [512*h, 512*h + 256) and gate at cols [512*h + 256, 512*h + 512).
std::pair<std::vector<float>, std::vector<float>> split_qgate_ref(
    const std::vector<float>& qg, std::uint32_t num_rows) {
    std::vector<float> q(std::size_t{num_rows} * kQsaProjHalfQGateN);
    std::vector<float> gate(std::size_t{num_rows} * kQsaProjHalfQGateN);
    for (std::uint32_t r = 0; r < num_rows; ++r) {
        for (std::uint32_t h = 0; h < 16U; ++h) {
            const std::size_t src_q = std::size_t{r} * kQsaProjQGateN + std::size_t{h} * 512U;
            const std::size_t src_g = src_q + 256U;
            const std::size_t dst = std::size_t{r} * kQsaProjHalfQGateN + std::size_t{h} * 256U;
            std::memcpy(q.data() + dst, qg.data() + src_q, 256U * sizeof(float));
            std::memcpy(gate.data() + dst, qg.data() + src_g, 256U * sizeof(float));
        }
    }
    return {std::move(q), std::move(gate)};
}

double rel_l2_selected_rows(
    const std::vector<float>& got,
    const std::vector<float>& ref_rows,
    const std::vector<std::uint32_t>& rows,
    std::uint32_t n) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t ri = 0; ri < rows.size(); ++ri) {
        const std::uint32_t r = rows[ri];
        for (std::uint32_t c = 0; c < n; ++c) {
            const double g = static_cast<double>(got[std::size_t{r} * n + c]);
            const double rf = static_cast<double>(ref_rows[ri * n + c]);
            const double d = g - rf;
            num += d * d;
            den += rf * rf;
        }
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

QsaProjOutputs alloc_outputs(ttnn::MeshDevice& dev, std::uint32_t rows) {
    return QsaProjOutputs{
        .q = alloc_tile_tensor(dev, rows, kQsaProjHalfQGateN, DataType::FLOAT32),
        .gate = alloc_tile_tensor(dev, rows, kQsaProjHalfQGateN, DataType::FLOAT32),
        .k = alloc_tile_tensor(dev, rows, kQsaProjKN, DataType::FLOAT32),
        .v = alloc_tile_tensor(dev, rows, kQsaProjVN, DataType::BFLOAT16),
        .ix_qk = alloc_tile_tensor(dev, rows, kQsaProjIndexQKN, DataType::FLOAT32),
    };
}

struct QsaHostWeights {
    std::vector<float> qg;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> ix;
};

const QsaHostWeights& shared_host_weights() {
    static const QsaHostWeights w{
        .qg = quantize_bf16(make_random_floats(std::size_t{kQsaProjK} * kQsaProjQGateN, 101, 0.25F)),
        .k = quantize_bf16(make_random_floats(std::size_t{kQsaProjK} * kQsaProjKN, 202, 0.25F)),
        .v = quantize_bf16(make_random_floats(std::size_t{kQsaProjK} * kQsaProjVN, 303, 0.25F)),
        .ix = quantize_bf16(make_random_floats(std::size_t{kQsaProjK} * kQsaProjIndexQKN, 404, 0.25F)),
    };
    return w;
}

struct Q8Weight {
    Tensor codes;
    Tensor scales;
    std::vector<std::byte> raw;
};

Q8Weight make_q8_weight(ttnn::MeshDevice& dev, QsaProjKind kind, unsigned seed) {
    const auto n = qsa_proj_expected_n(kind);
    const auto info = dense_stream_device_info(dev);
    const auto plan = plan_q8_code_matmul(2048, n, info);
    std::vector<std::byte> raw(n * 64 * 34);
    std::mt19937 rng(seed);
    for (unsigned i = 0; i < n * 64; i++) {
        auto* block = raw.data() + 34 * i;
        // Independent signed scales across columns, heads and K tiles, including subnormals.
        const unsigned d = ((i + seed) % 7 == 0 ? 0x0355U : 0x1C00U + rng() % 1024) | ((rng() % 2) << 15);
        block[0] = std::byte(d);
        block[1] = std::byte(d >> 8);
        for (unsigned j = 2; j < 34; j++) {
            block[j] = std::byte(rng() % 255 - 127);
        }
    }
    std::vector<std::byte> codes(n / 32 * 64 * 1088);
    std::vector<std::uint16_t> scales(n * 64);
    REQUIRE_FALSE(pack_q8_0_bank_local(raw, 2048, n, 8, codes, std::as_writable_bytes(std::span(scales))).has_value());
    const auto mc = q8_code_scale_memory_config(plan, dev);
    const TensorSpec spec(
        ttnn::Shape({1, 1, n / 256, 16384}), TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), mc));
    return {
        upload_raw_tile_bytes(
            dev,
            std::move(codes),
            ttnn::Shape({1, 1, n / 8, 16384}),
            DataType::BFLOAT8_B,
            qsa_proj_weight_memory_config(kind, 2048, n, info, dev)),
        Tensor(HostBuffer(std::move(scales)), spec).to_device(&dev, mc),
        std::move(raw)};
}

void check_scaled_projection(unsigned rows, bool l1) {
    auto& dev = ttiom::test::dense::device();
    const auto info = dense_stream_device_info(dev);
    const auto q = make_q8_weight(dev, QsaProjKind::QGate, 47);
    const auto k = make_q8_weight(dev, QsaProjKind::K, 48);
    const auto v = make_q8_weight(dev, QsaProjKind::V, 49);
    const auto ix =
        pack_qsa_weight_device(dev, info, QsaProjKind::IndexQK, shared_host_weights().ix, DataType::BFLOAT16);
    const auto values = quantize_bf16(make_random_floats(rows * 2048, 331));
    const auto x = upload_tile_tensor(
        dev,
        values,
        rows,
        2048,
        DataType::BFLOAT16,
        l1 ? gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16) : MemoryConfig{});
    const auto baseline = alloc_outputs(dev, rows);
    std::array<QsaProjBlock, 4> blocks{
        {{.kind = QsaProjKind::V, .weight = &v.codes},
         {.kind = QsaProjKind::K, .weight = &k.codes},
         {.kind = QsaProjKind::QGate, .weight = &q.codes},
         {.kind = QsaProjKind::IndexQK, .weight = &ix.dev}}};
    blocks[2].fidelity = MathFidelity::HiFi2;
    qsa_proj(x, blocks, baseline);
    blocks[2].fidelity = MathFidelity::HiFi4;
    const auto original = read_row_major_fp32(baseline.ix_qk);
    blocks[0].scales = v.scales;
    blocks[1].scales = k.scales;
    blocks[2].scales = q.scales;
    CHECK_THROWS_AS(qsa_proj(x, blocks, baseline), std::invalid_argument);
    for (unsigned i = 0; i < 3; i++) {
        blocks[i].weight_format = WeightFormat::Q8Code;
    }
    for (unsigned i = 0; i < 3; i++) {
        auto bad = blocks;
        bad[i].scales.reset();
        CHECK_THROWS_AS(qsa_proj(x, bad, baseline), std::invalid_argument);
    }
    auto bad = blocks;
    bad[1].scales.emplace();
    CHECK_THROWS_AS(qsa_proj(x, bad, baseline), std::invalid_argument);
    bad[1].scales = q.scales;
    CHECK_THROWS_AS(qsa_proj(x, bad, baseline), std::invalid_argument);
    bad = blocks;
    bad[1].fidelity = MathFidelity::HiFi2;
    CHECK_THROWS_AS(qsa_proj(x, bad, baseline), std::invalid_argument);

    const std::vector<unsigned> selected{0, 1, rows - 1};
    std::vector<float> sample;
    for (auto r : selected) {
        sample.insert(sample.end(), values.begin() + r * 2048, values.begin() + (r + 1) * 2048);
    }
    auto reference = [&](const Q8Weight& w, unsigned n) {
        return ttiom::test::q8::reference_matmul(w.raw, 2048, n, sample, selected.size()).y;
    };
    const auto [rq, rg] = split_qgate_ref(reference(q, 8192), selected.size());
    const auto rk = reference(k, 512);
    const auto rv = reference(v, 512);
    const auto out = alloc_outputs(dev, rows);
    qsa_proj(x, blocks, out);
    CHECK(rel_l2_selected_rows(read_row_major_fp32(out.q), rq, selected, 4096) < 1e-3);
    CHECK(rel_l2_selected_rows(read_row_major_fp32(out.gate), rg, selected, 4096) < 1e-3);
    CHECK(rel_l2_selected_rows(read_row_major_fp32(out.k), rk, selected, 512) < 1e-3);
    CHECK(rel_l2_selected_rows(read_row_major_fp32(out.v), rv, selected, 512) < 5e-3);
    {
        const auto got = read_row_major_fp32(out.ix_qk);
        CHECK(std::memcmp(original.data(), got.data(), got.size() * sizeof(float)) == 0);
    }
    blocks[2].scales.reset();
    blocks[2].weight_format.reset();
    blocks[2].fidelity = MathFidelity::HiFi2;
    const auto mixed = alloc_outputs(dev, rows);
    qsa_proj(x, blocks, mixed);
    CHECK(read_row_major_fp32(mixed.q) == read_row_major_fp32(baseline.q));
    CHECK(read_row_major_fp32(mixed.gate) == read_row_major_fp32(baseline.gate));
    CHECK(rel_l2_selected_rows(read_row_major_fp32(mixed.k), rk, selected, 512) < 1e-3);
    {
        const auto got = read_row_major_fp32(mixed.ix_qk);
        CHECK(std::memcmp(original.data(), got.data(), got.size() * sizeof(float)) == 0);
    }
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("Q8 cache hits refresh code and scale addresses and trace replays observe new contents") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto ix =
            pack_qsa_weight_device(dev, info, QsaProjKind::IndexQK, shared_host_weights().ix, DataType::BFLOAT16);
        const auto q = make_q8_weight(dev, QsaProjKind::QGate, 11);
        const auto v = make_q8_weight(dev, QsaProjKind::V, 12);
        const auto a = make_q8_weight(dev, QsaProjKind::K, 13);

        auto blocks = [&](const Q8Weight& k) {
            return std::array<QsaProjBlock, 4>{
                {{.kind = QsaProjKind::QGate,
                  .weight = &q.codes,
                  .weight_format = WeightFormat::Q8Code,
                  .scales = q.scales},
                 {.kind = QsaProjKind::K,
                  .weight = &k.codes,
                  .weight_format = WeightFormat::Q8Code,
                  .scales = k.scales},
                 {.kind = QsaProjKind::V,
                  .weight = &v.codes,
                  .weight_format = WeightFormat::Q8Code,
                  .scales = v.scales},
                 {.kind = QsaProjKind::IndexQK, .weight = &ix.dev}}};
        };
        const auto b = make_q8_weight(dev, QsaProjKind::K, 14);
        auto combined = b.raw;
        for (std::size_t i = 0; i < combined.size(); i += 34) {
            std::memcpy(combined.data() + i, a.raw.data() + i, 2);
        }
        const TensorSpec spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        auto table = [&](unsigned n) { return Tensor::from_vector(std::vector<unsigned>{n}, spec, &dev); };
        for (unsigned rows : {352U, 32U}) {
            auto warm = alloc_outputs(dev, rows);
            auto out = alloc_outputs(dev, rows);
            const auto va = quantize_bf16(make_random_floats(rows * 2048, 70));
            const auto vb = quantize_bf16(make_random_floats(rows * 2048, 71));
            const auto xa = upload_tile_tensor(dev, va, rows, 2048, DataType::BFLOAT16);
            auto xb = upload_tile_tensor(dev, vb, rows, 2048, DataType::BFLOAT16);
            auto current = b.scales;
            // Restore scales changed by the previous replay before warming the next shape.
            if (rows == 32) {
                current = make_q8_weight(dev, QsaProjKind::K, 14).scales;
            }
            auto hit = blocks(b);
            hit[1].scales = current;
            std::optional<Tensor> live, initial;
            if (rows == 32) {
                live = table(1);
                initial = table(4);
            }
            qsa_proj(xa, blocks(a), warm, {}, initial);
            const auto count = dev.get_program_cache().num_entries();
            auto launch = [&] { qsa_proj(xb, hit, out, {}, live); };
            ttiom::test::dense::expect_no_allocation(dev, launch);
            CHECK(dev.get_program_cache().num_entries() == count);
            CHECK(ttiom::test::dense::graph_peak(dev, launch).buffer_allocations == 0);
            const auto ref = ttiom::test::q8::reference_matmul(b.raw, 2048, 512, std::span(vb).first(2048), 1);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.k), ref.y, {0}, 512) < 1e-3);
            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            launch();
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
            ttnn::copy(xa, xb);
            ttnn::copy(a.scales, current);
            const auto replay_ref =
                ttiom::test::q8::reference_matmul(combined, 2048, 512, std::span(va).first(4 * 2048), 4);
            std::vector<unsigned> selected;
            for (unsigned n = 1; n <= 4; n++) {
                if (live) {
                    ttnn::copy(table(n), *live);
                }
                selected.push_back(n - 1);
                ttiom::test::dense::expect_no_allocation(
                    dev, [&] { ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true); });
                CHECK(rel_l2_selected_rows(read_row_major_fp32(out.k), replay_ref.y, selected, 512) < 1e-3);
            }
            ttnn::operations::trace::release_trace(&dev, tid);
        }
    }

    TEST_CASE("Q8 prefill handles a partial last pass") { check_scaled_projection(352, false); }
    TEST_CASE("Q8 decode tracks independent scales through QGate splitting and mixed fidelities") {
        check_scaled_projection(32, true);
        check_scaled_projection(32, false);
    }
    TEST_CASE("decode R=32 BF16/HiFi4 accuracy on Direct16c L1 and DRAM x (FP32 and BF16)") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto& hw = shared_host_weights();

        const auto w_qg = pack_qsa_weight_device(dev, info, QsaProjKind::QGate, hw.qg, DataType::BFLOAT16);
        const auto w_k = pack_qsa_weight_device(dev, info, QsaProjKind::K, hw.k, DataType::BFLOAT16);
        const auto w_v = pack_qsa_weight_device(dev, info, QsaProjKind::V, hw.v, DataType::BFLOAT16);
        const auto w_ix = pack_qsa_weight_device(dev, info, QsaProjKind::IndexQK, hw.ix, DataType::BFLOAT16);

        const std::array<QsaProjBlock, 4> blocks{{
            {.kind = QsaProjKind::QGate, .weight = &w_qg.dev, .fidelity = MathFidelity::HiFi4},
            {.kind = QsaProjKind::K, .weight = &w_k.dev, .fidelity = MathFidelity::HiFi4},
            {.kind = QsaProjKind::V, .weight = &w_v.dev, .fidelity = MathFidelity::HiFi4},
            {.kind = QsaProjKind::IndexQK, .weight = &w_ix.dev, .fidelity = MathFidelity::HiFi4},
        }};

        const std::vector<float> x_fp32 = make_random_floats(32U * kQsaProjK, 505, 0.5F);
        const std::vector<float> x_bf16 = quantize_bf16(x_fp32);
        std::vector<std::uint32_t> all_rows(32);
        for (std::uint32_t r = 0; r < 32U; ++r) {
            all_rows[r] = r;
        }

        for (const DataType x_dt : {DataType::FLOAT32, DataType::BFLOAT16}) {
            const auto& x_ref_in = (x_dt == DataType::FLOAT32) ? x_fp32 : x_bf16;
            const auto ref_qg = host_matmul_fp64_rows(x_ref_in, w_qg.deq, all_rows, kQsaProjK, kQsaProjQGateN);
            const auto [ref_q, ref_gate] = split_qgate_ref(ref_qg, 32U);
            const auto ref_k = host_matmul_fp64_rows(x_ref_in, w_k.deq, all_rows, kQsaProjK, kQsaProjKN);
            const auto ref_v = host_matmul_fp64_rows(x_ref_in, w_v.deq, all_rows, kQsaProjK, kQsaProjVN);
            const auto ref_ix = host_matmul_fp64_rows(x_ref_in, w_ix.deq, all_rows, kQsaProjK, kQsaProjIndexQKN);

            for (const bool x_l1 : {true, false}) {
                CAPTURE(x_dt);
                CAPTURE(x_l1);
                const MemoryConfig x_mc = x_l1 ? gr_up_mix_output_l1_memory_config(info, x_dt) : MemoryConfig{};
                const Tensor x_dev = upload_tile_tensor(dev, x_ref_in, 32U, kQsaProjK, x_dt, x_mc);
                const QsaProjOutputs out = alloc_outputs(dev, 32U);

                qsa_proj(x_dev, blocks, out);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

                const double err_q = rel_l2_selected_rows(read_row_major_fp32(out.q), ref_q, all_rows, 4096U);
                const double err_gate = rel_l2_selected_rows(read_row_major_fp32(out.gate), ref_gate, all_rows, 4096U);
                const double err_k = rel_l2_selected_rows(read_row_major_fp32(out.k), ref_k, all_rows, 512U);
                const double err_v = rel_l2_selected_rows(read_row_major_fp32(out.v), ref_v, all_rows, 512U);
                const double err_ix = rel_l2_selected_rows(read_row_major_fp32(out.ix_qk), ref_ix, all_rows, 640U);

                CHECK(err_q < 1e-3);
                CHECK(err_gate < 1e-3);
                CHECK(err_k < 1e-3);
                CHECK(err_v < 5e-3);
                CHECK(err_ix < 1e-3);
            }
        }
    }

    TEST_CASE("decode R=32 BFP8_B/HiFi2, BFP4_B/LoFi, and mixed-format/mixed-fidelity accuracy") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto& hw = shared_host_weights();

        const std::vector<float> x_vals = make_random_floats(32U * kQsaProjK, 606, 0.5F);
        std::vector<std::uint32_t> all_rows(32);
        for (std::uint32_t r = 0; r < 32U; ++r) {
            all_rows[r] = r;
        }

        const MemoryConfig x_mc = gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32);
        const Tensor x_dev = upload_tile_tensor(dev, x_vals, 32U, kQsaProjK, DataType::FLOAT32, x_mc);
        const std::vector<float> x_bf16_vals = quantize_bf16(x_vals);
        const MemoryConfig x_bf16_mc = gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16);
        const Tensor x_bf16_dev = upload_tile_tensor(dev, x_bf16_vals, 32U, kQsaProjK, DataType::BFLOAT16, x_bf16_mc);

        // 1. Uniform BFP8_B / HiFi2 (both BF16 x and FP32 x).
        {
            const auto w_qg = pack_qsa_weight_device(dev, info, QsaProjKind::QGate, hw.qg, DataType::BFLOAT8_B);
            const auto w_k = pack_qsa_weight_device(dev, info, QsaProjKind::K, hw.k, DataType::BFLOAT8_B);
            const auto w_v = pack_qsa_weight_device(dev, info, QsaProjKind::V, hw.v, DataType::BFLOAT8_B);
            const auto w_ix = pack_qsa_weight_device(dev, info, QsaProjKind::IndexQK, hw.ix, DataType::BFLOAT8_B);

            const std::array<QsaProjBlock, 4> blocks{{
                {.kind = QsaProjKind::QGate, .weight = &w_qg.dev, .fidelity = MathFidelity::HiFi2},
                {.kind = QsaProjKind::K, .weight = &w_k.dev, .fidelity = MathFidelity::HiFi2},
                {.kind = QsaProjKind::V, .weight = &w_v.dev, .fidelity = MathFidelity::HiFi2},
                {.kind = QsaProjKind::IndexQK, .weight = &w_ix.dev, .fidelity = MathFidelity::HiFi2},
            }};

            // Check BF16 x:
            {
                const auto ref_qg = host_matmul_fp64_rows(x_bf16_vals, w_qg.deq, all_rows, kQsaProjK, kQsaProjQGateN);
                const auto [ref_q, ref_gate] = split_qgate_ref(ref_qg, 32U);
                const auto ref_k = host_matmul_fp64_rows(x_bf16_vals, w_k.deq, all_rows, kQsaProjK, kQsaProjKN);
                const auto ref_v = host_matmul_fp64_rows(x_bf16_vals, w_v.deq, all_rows, kQsaProjK, kQsaProjVN);
                const auto ref_ix = host_matmul_fp64_rows(x_bf16_vals, w_ix.deq, all_rows, kQsaProjK, kQsaProjIndexQKN);
                const QsaProjOutputs out = alloc_outputs(dev, 32U);
                qsa_proj(x_bf16_dev, blocks, out);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

                CHECK(rel_l2_selected_rows(read_row_major_fp32(out.q), ref_q, all_rows, 4096U) < 6e-3);
                CHECK(rel_l2_selected_rows(read_row_major_fp32(out.gate), ref_gate, all_rows, 4096U) < 6e-3);
                CHECK(rel_l2_selected_rows(read_row_major_fp32(out.k), ref_k, all_rows, 512U) < 6e-3);
                CHECK(rel_l2_selected_rows(read_row_major_fp32(out.v), ref_v, all_rows, 512U) < 6e-3);
                CHECK(rel_l2_selected_rows(read_row_major_fp32(out.ix_qk), ref_ix, all_rows, 640U) < 6e-3);
            }
            // Also exercise FP32 x on BFP8_B/HiFi2 (HiFi2 uses 2 phases on 10-bit TF32 SrcB, ~6.6e-3 vs FP64).
            {
                const auto ref_k = host_matmul_fp64_rows(x_vals, w_k.deq, all_rows, kQsaProjK, kQsaProjKN);
                const QsaProjOutputs out = alloc_outputs(dev, 32U);
                qsa_proj(x_dev, blocks, out);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue());
                CHECK(rel_l2_selected_rows(read_row_major_fp32(out.k), ref_k, all_rows, 512U) < 8e-3);
            }
        }

        // 2. Uniform BFP4_B / LoFi.
        {
            const auto w_qg = pack_qsa_weight_device(dev, info, QsaProjKind::QGate, hw.qg, DataType::BFLOAT4_B);
            const auto w_k = pack_qsa_weight_device(dev, info, QsaProjKind::K, hw.k, DataType::BFLOAT4_B);
            const auto w_v = pack_qsa_weight_device(dev, info, QsaProjKind::V, hw.v, DataType::BFLOAT4_B);
            const auto w_ix = pack_qsa_weight_device(dev, info, QsaProjKind::IndexQK, hw.ix, DataType::BFLOAT4_B);
            const auto ref_qg = host_matmul_fp64_rows(x_vals, w_qg.deq, all_rows, kQsaProjK, kQsaProjQGateN);
            const auto [ref_q, ref_gate] = split_qgate_ref(ref_qg, 32U);
            const auto ref_k = host_matmul_fp64_rows(x_vals, w_k.deq, all_rows, kQsaProjK, kQsaProjKN);
            const auto ref_v = host_matmul_fp64_rows(x_vals, w_v.deq, all_rows, kQsaProjK, kQsaProjVN);
            const auto ref_ix = host_matmul_fp64_rows(x_vals, w_ix.deq, all_rows, kQsaProjK, kQsaProjIndexQKN);

            const std::array<QsaProjBlock, 4> blocks{{
                {.kind = QsaProjKind::QGate, .weight = &w_qg.dev, .fidelity = MathFidelity::LoFi},
                {.kind = QsaProjKind::K, .weight = &w_k.dev, .fidelity = MathFidelity::LoFi},
                {.kind = QsaProjKind::V, .weight = &w_v.dev, .fidelity = MathFidelity::LoFi},
                {.kind = QsaProjKind::IndexQK, .weight = &w_ix.dev, .fidelity = MathFidelity::LoFi},
            }};
            const QsaProjOutputs out = alloc_outputs(dev, 32U);
            qsa_proj(x_dev, blocks, out);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.q), ref_q, all_rows, 4096U) < 3.5e-2);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.gate), ref_gate, all_rows, 4096U) < 3.5e-2);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.k), ref_k, all_rows, 512U) < 3.5e-2);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.v), ref_v, all_rows, 512U) < 3.5e-2);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.ix_qk), ref_ix, all_rows, 640U) < 3.5e-2);
        }

        // 3. Mixed formats & fidelities in scrambled block order:
        //    QGate BFP8_B/HiFi2 + K/V/IndexQK BF16/HiFi4.
        {
            const auto w_qg = pack_qsa_weight_device(dev, info, QsaProjKind::QGate, hw.qg, DataType::BFLOAT8_B);
            const auto w_k = pack_qsa_weight_device(dev, info, QsaProjKind::K, hw.k, DataType::BFLOAT16);
            const auto w_v = pack_qsa_weight_device(dev, info, QsaProjKind::V, hw.v, DataType::BFLOAT16);
            const auto w_ix = pack_qsa_weight_device(dev, info, QsaProjKind::IndexQK, hw.ix, DataType::BFLOAT16);
            const auto ref_qg = host_matmul_fp64_rows(x_bf16_vals, w_qg.deq, all_rows, kQsaProjK, kQsaProjQGateN);
            const auto [ref_q, ref_gate] = split_qgate_ref(ref_qg, 32U);
            const auto ref_k = host_matmul_fp64_rows(x_bf16_vals, w_k.deq, all_rows, kQsaProjK, kQsaProjKN);
            const auto ref_v = host_matmul_fp64_rows(x_bf16_vals, w_v.deq, all_rows, kQsaProjK, kQsaProjVN);
            const auto ref_ix = host_matmul_fp64_rows(x_bf16_vals, w_ix.deq, all_rows, kQsaProjK, kQsaProjIndexQKN);

            const std::array<QsaProjBlock, 4> scrambled{{
                {.kind = QsaProjKind::IndexQK, .weight = &w_ix.dev, .fidelity = MathFidelity::HiFi4},
                {.kind = QsaProjKind::V, .weight = &w_v.dev, .fidelity = MathFidelity::HiFi4},
                {.kind = QsaProjKind::QGate, .weight = &w_qg.dev, .fidelity = MathFidelity::HiFi2},
                {.kind = QsaProjKind::K, .weight = &w_k.dev, .fidelity = MathFidelity::HiFi4},
            }};
            const QsaProjOutputs out = alloc_outputs(dev, 32U);
            qsa_proj(x_bf16_dev, scrambled, out);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.q), ref_q, all_rows, 4096U) < 6e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.gate), ref_gate, all_rows, 4096U) < 6e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.k), ref_k, all_rows, 512U) < 1e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.v), ref_v, all_rows, 512U) < 5e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.ix_qk), ref_ix, all_rows, 640U) < 1e-3);
        }
    }

    TEST_CASE("live_rows_table trace replay, row independence, zero-alloc, and program cache hit") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto& hw = shared_host_weights();

        const auto w_qg = pack_qsa_weight_device(dev, info, QsaProjKind::QGate, hw.qg, DataType::BFLOAT16);
        const auto w_k = pack_qsa_weight_device(dev, info, QsaProjKind::K, hw.k, DataType::BFLOAT16);
        const auto w_v = pack_qsa_weight_device(dev, info, QsaProjKind::V, hw.v, DataType::BFLOAT16);
        const auto w_ix = pack_qsa_weight_device(dev, info, QsaProjKind::IndexQK, hw.ix, DataType::BFLOAT16);

        const std::array<QsaProjBlock, 4> blocks{{
            {.kind = QsaProjKind::QGate, .weight = &w_qg.dev, .fidelity = MathFidelity::HiFi4},
            {.kind = QsaProjKind::K, .weight = &w_k.dev, .fidelity = MathFidelity::HiFi4},
            {.kind = QsaProjKind::V, .weight = &w_v.dev, .fidelity = MathFidelity::HiFi4},
            {.kind = QsaProjKind::IndexQK, .weight = &w_ix.dev, .fidelity = MathFidelity::HiFi4},
        }};

        const std::vector<float> xa_fp32 = make_random_floats(32U * kQsaProjK, 707, 0.5F);
        const std::vector<float> xb_fp32 = make_random_floats(32U * kQsaProjK, 808, 0.5F);
        const std::vector<float> xa_bf16 = quantize_bf16(xa_fp32);
        const std::vector<float> xb_bf16 = quantize_bf16(xb_fp32);

        std::vector<std::uint32_t> all_rows(32);
        for (std::uint32_t r = 0; r < 32U; ++r) {
            all_rows[r] = r;
        }

        const TensorSpec live_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        Tensor live_tbl = Tensor::from_vector(std::vector<std::uint32_t>{1U}, live_spec, &dev);

        struct ReplayStep {
            std::uint32_t m_live;
            bool use_b;
        };
        const std::vector<ReplayStep> steps{
            {1U, false},
            {2U, true},
            {3U, false},
            {4U, true},
            {5U, false},
            {16U, true},
            {32U, false},
            {0U, true},
        };
        std::vector<Tensor> live_srcs;
        live_srcs.reserve(steps.size());
        for (const auto& st : steps) {
            live_srcs.push_back(Tensor::from_vector(std::vector<std::uint32_t>{st.m_live}, live_spec, &dev));
        }

        // 1. Dynamic live_rows_table across Metal trace replays without re-capture:
        //    exercise both Direct16c L1 FP32 x and DRAM interleaved BF16 x (64B-aligned FACE_STRIDE on M_live=1,3).
        struct TraceCfg {
            DataType x_dt;
            bool x_l1;
        };
        for (const TraceCfg tc : {TraceCfg{DataType::FLOAT32, true}, TraceCfg{DataType::BFLOAT16, false}}) {
            CAPTURE(tc.x_dt);
            CAPTURE(tc.x_l1);
            const auto& xa_ref_in = (tc.x_dt == DataType::FLOAT32) ? xa_fp32 : xa_bf16;
            const auto& xb_ref_in = (tc.x_dt == DataType::FLOAT32) ? xb_fp32 : xb_bf16;

            const auto [ref_qa, ref_ga] =
                split_qgate_ref(host_matmul_fp64_rows(xa_ref_in, w_qg.deq, all_rows, kQsaProjK, kQsaProjQGateN), 32U);
            const auto ref_ka = host_matmul_fp64_rows(xa_ref_in, w_k.deq, all_rows, kQsaProjK, kQsaProjKN);
            const auto ref_va = host_matmul_fp64_rows(xa_ref_in, w_v.deq, all_rows, kQsaProjK, kQsaProjVN);
            const auto ref_ixa = host_matmul_fp64_rows(xa_ref_in, w_ix.deq, all_rows, kQsaProjK, kQsaProjIndexQKN);

            const auto [ref_qb, ref_gb] =
                split_qgate_ref(host_matmul_fp64_rows(xb_ref_in, w_qg.deq, all_rows, kQsaProjK, kQsaProjQGateN), 32U);
            const auto ref_kb = host_matmul_fp64_rows(xb_ref_in, w_k.deq, all_rows, kQsaProjK, kQsaProjKN);
            const auto ref_vb = host_matmul_fp64_rows(xb_ref_in, w_v.deq, all_rows, kQsaProjK, kQsaProjVN);
            const auto ref_ixb = host_matmul_fp64_rows(xb_ref_in, w_ix.deq, all_rows, kQsaProjK, kQsaProjIndexQKN);

            const MemoryConfig x_mc = tc.x_l1 ? gr_up_mix_output_l1_memory_config(info, tc.x_dt) : MemoryConfig{};
            const Tensor xa_dev = upload_tile_tensor(dev, xa_ref_in, 32U, kQsaProjK, tc.x_dt, x_mc);
            const Tensor xb_dev = upload_tile_tensor(dev, xb_ref_in, 32U, kQsaProjK, tc.x_dt, x_mc);
            Tensor tr_x = upload_tile_tensor(dev, xa_ref_in, 32U, kQsaProjK, tc.x_dt, x_mc);
            QsaProjOutputs tr_out = alloc_outputs(dev, 32U);

            // Warm up program cache + verify zero dynamic allocation on eager launch.
            qsa_proj(tr_x, blocks, tr_out, {}, live_tbl);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            const std::size_t cache_after_warm = dev.get_program_cache().num_entries();
            ttiom::test::dense::expect_no_allocation(dev, [&]() { qsa_proj(tr_x, blocks, tr_out, {}, live_tbl); });
            const auto eager_peak =
                ttiom::test::dense::graph_peak(dev, [&]() { qsa_proj(tr_x, blocks, tr_out, {}, live_tbl); });
            CHECK(eager_peak.buffer_allocations == 0);
            CHECK(dev.get_program_cache().num_entries() == cache_after_warm);

            // Capture trace once, then replay across all M_live steps without re-capture.
            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            qsa_proj(tr_x, blocks, tr_out, {}, live_tbl);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

            for (std::size_t idx = 0; idx < steps.size(); ++idx) {
                const auto [m_live, use_b] = steps[idx];
                CAPTURE(idx);
                CAPTURE(m_live);
                CAPTURE(use_b);
                ttnn::copy(live_srcs[idx], live_tbl);
                ttnn::copy(use_b ? xb_dev : xa_dev, tr_x);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

                ttiom::test::dense::expect_no_allocation(dev, [&]() {
                    ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);
                });

                const std::uint32_t eff_rows = (m_live >= 1U && m_live <= 16U) ? m_live : 32U;
                std::vector<std::uint32_t> live_rows(eff_rows);
                for (std::uint32_t r = 0; r < eff_rows; ++r) {
                    live_rows[r] = r;
                }
                const auto& rq = use_b ? ref_qb : ref_qa;
                const auto& rg = use_b ? ref_gb : ref_ga;
                const auto& rk = use_b ? ref_kb : ref_ka;
                const auto& rv = use_b ? ref_vb : ref_va;
                const auto& rix = use_b ? ref_ixb : ref_ixa;

                CHECK(rel_l2_selected_rows(read_row_major_fp32(tr_out.q), rq, live_rows, 4096U) < 1e-3);
                CHECK(rel_l2_selected_rows(read_row_major_fp32(tr_out.gate), rg, live_rows, 4096U) < 1e-3);
                CHECK(rel_l2_selected_rows(read_row_major_fp32(tr_out.k), rk, live_rows, 512U) < 1e-3);
                CHECK(rel_l2_selected_rows(read_row_major_fp32(tr_out.v), rv, live_rows, 512U) < 5e-3);
                CHECK(rel_l2_selected_rows(read_row_major_fp32(tr_out.ix_qk), rix, live_rows, 640U) < 1e-3);
            }
            ttnn::operations::trace::release_trace(&dev, tid);
        }

        // 2. Single program cache hit across completely swapped buffer addresses (x, weights, outputs,
        // live_rows_table).
        {
            const MemoryConfig x_mc = gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32);
            const Tensor x1 = upload_tile_tensor(dev, xa_fp32, 32U, kQsaProjK, DataType::FLOAT32, x_mc);
            const QsaProjOutputs out1 = alloc_outputs(dev, 32U);
            const Tensor lt1 = Tensor::from_vector(std::vector<std::uint32_t>{4U}, live_spec, &dev);

            qsa_proj(x1, blocks, out1, {}, lt1);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());
            const std::size_t entries_before = dev.get_program_cache().num_entries();

            // Allocate a completely fresh set of buffers for all 11 tensors.
            const auto w2_qg = pack_qsa_weight_device(dev, info, QsaProjKind::QGate, hw.qg, DataType::BFLOAT16);
            const auto w2_k = pack_qsa_weight_device(dev, info, QsaProjKind::K, hw.k, DataType::BFLOAT16);
            const auto w2_v = pack_qsa_weight_device(dev, info, QsaProjKind::V, hw.v, DataType::BFLOAT16);
            const auto w2_ix = pack_qsa_weight_device(dev, info, QsaProjKind::IndexQK, hw.ix, DataType::BFLOAT16);
            const std::array<QsaProjBlock, 4> blocks2{{
                {.kind = QsaProjKind::QGate, .weight = &w2_qg.dev, .fidelity = MathFidelity::HiFi4},
                {.kind = QsaProjKind::K, .weight = &w2_k.dev, .fidelity = MathFidelity::HiFi4},
                {.kind = QsaProjKind::V, .weight = &w2_v.dev, .fidelity = MathFidelity::HiFi4},
                {.kind = QsaProjKind::IndexQK, .weight = &w2_ix.dev, .fidelity = MathFidelity::HiFi4},
            }};
            const Tensor x2 = upload_tile_tensor(dev, xb_fp32, 32U, kQsaProjK, DataType::FLOAT32, x_mc);
            const QsaProjOutputs out2 = alloc_outputs(dev, 32U);
            const Tensor lt2 = Tensor::from_vector(std::vector<std::uint32_t>{2U}, live_spec, &dev);

            qsa_proj(x2, blocks2, out2, {}, lt2);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            CHECK(dev.get_program_cache().num_entries() == entries_before);
            const std::vector<std::uint32_t> rows2{0U, 1U};
            const auto ref_k2 = host_matmul_fp64_rows(xb_fp32, w2_k.deq, rows2, kQsaProjK, kQsaProjKN);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out2.k), ref_k2, rows2, 512U) < 1e-3);
        }

        // 3. Bitwise row independence across multi-Session and Verify Window row layouts.
        {
            const MemoryConfig x_mc = gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32);

            // Layout A: 4 sessions in rows [0, 1, 2, 3], adversarial large values in rows [4..31].
            std::vector<float> x_sessions = xa_fp32;
            for (std::uint32_t r = 4U; r < 32U; ++r) {
                for (std::uint32_t k = 0; k < kQsaProjK; ++k) {
                    x_sessions[std::size_t{r} * kQsaProjK + k] = ((r + k) % 2U == 0U) ? 12.5F : -9.75F;
                }
            }
            // Layout B: same 4 sessions permuted into rows [3, 1, 0, 2] + zeros elsewhere (Verify Window / perm).
            std::vector<float> x_perm(32U * kQsaProjK, 0.0F);
            const std::array<std::uint32_t, 4> perm{3U, 1U, 0U, 2U};
            for (std::uint32_t s = 0; s < 4U; ++s) {
                std::memcpy(
                    x_perm.data() + std::size_t{perm[s]} * kQsaProjK,
                    x_sessions.data() + std::size_t{s} * kQsaProjK,
                    kQsaProjK * sizeof(float));
            }
            // Layout C: single session 2 at row 0 (M_live = 1), Verify Window rows 1..31 zeroed.
            std::vector<float> x_single(32U * kQsaProjK, 0.0F);
            std::memcpy(x_single.data(), x_sessions.data() + std::size_t{2U} * kQsaProjK, kQsaProjK * sizeof(float));

            const Tensor xs_dev = upload_tile_tensor(dev, x_sessions, 32U, kQsaProjK, DataType::FLOAT32, x_mc);
            const Tensor xp_dev = upload_tile_tensor(dev, x_perm, 32U, kQsaProjK, DataType::FLOAT32, x_mc);
            const Tensor x1_dev = upload_tile_tensor(dev, x_single, 32U, kQsaProjK, DataType::FLOAT32, x_mc);
            const Tensor lt4 = Tensor::from_vector(std::vector<std::uint32_t>{4U}, live_spec, &dev);
            const Tensor lt1 = Tensor::from_vector(std::vector<std::uint32_t>{1U}, live_spec, &dev);

            const QsaProjOutputs out_s = alloc_outputs(dev, 32U);
            const QsaProjOutputs out_p = alloc_outputs(dev, 32U);
            const QsaProjOutputs out_1 = alloc_outputs(dev, 32U);

            qsa_proj(xs_dev, blocks, out_s, {}, lt4);
            qsa_proj(xp_dev, blocks, out_p, {}, lt4);
            qsa_proj(x1_dev, blocks, out_1, {}, lt1);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            auto check_row_bitwise =
                [](const Tensor& a, std::uint32_t ra, const Tensor& b, std::uint32_t rb, std::uint32_t cols) {
                    const auto va = read_row_major_fp32(a);
                    const auto vb = read_row_major_fp32(b);
                    std::size_t diffs = 0;
                    for (std::uint32_t c = 0; c < cols; ++c) {
                        std::uint32_t ba = 0, bb = 0;
                        std::memcpy(&ba, &va[std::size_t{ra} * cols + c], 4);
                        std::memcpy(&bb, &vb[std::size_t{rb} * cols + c], 4);
                        if (ba != bb) {
                            ++diffs;
                        }
                    }
                    CHECK(diffs == 0);
                };

            for (std::uint32_t s = 0; s < 4U; ++s) {
                check_row_bitwise(out_s.q, s, out_p.q, perm[s], 4096U);
                check_row_bitwise(out_s.gate, s, out_p.gate, perm[s], 4096U);
                check_row_bitwise(out_s.k, s, out_p.k, perm[s], 512U);
                check_row_bitwise(out_s.v, s, out_p.v, perm[s], 512U);
                check_row_bitwise(out_s.ix_qk, s, out_p.ix_qk, perm[s], 640U);
            }
            check_row_bitwise(out_s.q, 2U, out_1.q, 0U, 4096U);
            check_row_bitwise(out_s.gate, 2U, out_1.gate, 0U, 4096U);
            check_row_bitwise(out_s.k, 2U, out_1.k, 0U, 512U);
            check_row_bitwise(out_s.v, 2U, out_1.v, 0U, 512U);
            check_row_bitwise(out_s.ix_qk, 2U, out_1.ix_qk, 0U, 640U);
        }
    }

    TEST_CASE("qsa_proj negative validation throws invalid_argument on all contract violations") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        const MemoryConfig mc_qg = qsa_proj_weight_memory_config(QsaProjKind::QGate, 2048U, 8192U, info, dev);
        const MemoryConfig mc_k = qsa_proj_weight_memory_config(QsaProjKind::K, 2048U, 512U, info, dev);
        const MemoryConfig mc_v = qsa_proj_weight_memory_config(QsaProjKind::V, 2048U, 512U, info, dev);
        const MemoryConfig mc_ix = qsa_proj_weight_memory_config(QsaProjKind::IndexQK, 2048U, 640U, info, dev);

        const Tensor w_qg = alloc_tile_tensor(dev, 32U * 32U, 8U * 2048U, DataType::BFLOAT16, mc_qg);
        const Tensor w_k = alloc_tile_tensor(dev, 2U * 32U, 8U * 2048U, DataType::BFLOAT16, mc_k);
        const Tensor w_v = alloc_tile_tensor(dev, 2U * 32U, 8U * 2048U, DataType::BFLOAT16, mc_v);
        const Tensor w_ix = alloc_tile_tensor(dev, 3U * 32U, 8U * 2048U, DataType::BFLOAT16, mc_ix);
        const Tensor w_qg_bfp8 = alloc_tile_tensor(dev, 32U * 32U, 8U * 2048U, DataType::BFLOAT8_B, mc_qg);

        const std::array<QsaProjBlock, 4> valid_blocks{{
            {.kind = QsaProjKind::QGate, .weight = &w_qg},
            {.kind = QsaProjKind::K, .weight = &w_k},
            {.kind = QsaProjKind::V, .weight = &w_v},
            {.kind = QsaProjKind::IndexQK, .weight = &w_ix},
        }};

        const Tensor x = alloc_tile_tensor(dev, 32U, 2048U, DataType::FLOAT32);
        const QsaProjOutputs out = alloc_outputs(dev, 32U);
        const MemoryConfig l1_inter_mc(TensorMemoryLayout::INTERLEAVED, BufferType::L1);

        // Bad x shape / dtype / layout / memory config / host.
        CHECK_THROWS_AS(qsa_proj(x.cpu(), valid_blocks, out), std::invalid_argument);
        CHECK_THROWS_AS(
            qsa_proj(alloc_tile_tensor(dev, 32U, 1024U, DataType::FLOAT32), valid_blocks, out), std::invalid_argument);
        CHECK_THROWS_AS(
            qsa_proj(
                ttnn::zeros(ttnn::Shape({1, 2, 32U, 2048U}), DataType::FLOAT32, Layout::TILE, std::ref(dev)),
                valid_blocks,
                out),
            std::invalid_argument);
        CHECK_THROWS_AS(
            qsa_proj(alloc_tile_tensor(dev, 32U, 2048U, DataType::BFLOAT8_B), valid_blocks, out),
            std::invalid_argument);
        CHECK_THROWS_AS(
            qsa_proj(
                ttnn::zeros(ttnn::Shape({1, 1, 32U, 2048U}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev)),
                valid_blocks,
                out),
            std::invalid_argument);
        CHECK_THROWS_AS(
            qsa_proj(alloc_tile_tensor(dev, 32U, 2048U, DataType::FLOAT32, l1_inter_mc), valid_blocks, out),
            std::invalid_argument);

        // Bad output shapes / dtypes / layout / memory config / aliasing.
        {
            QsaProjOutputs bad = out;
            bad.q = alloc_tile_tensor(dev, 32U, 4096U, DataType::BFLOAT16);
            CHECK_THROWS_AS(qsa_proj(x, valid_blocks, bad), std::invalid_argument);
        }
        {
            QsaProjOutputs bad = out;
            bad.v = alloc_tile_tensor(dev, 32U, 512U, DataType::FLOAT32);
            CHECK_THROWS_AS(qsa_proj(x, valid_blocks, bad), std::invalid_argument);
        }
        {
            QsaProjOutputs bad = out;
            bad.ix_qk = alloc_tile_tensor(dev, 32U, 1024U, DataType::FLOAT32);
            CHECK_THROWS_AS(qsa_proj(x, valid_blocks, bad), std::invalid_argument);
        }
        {
            QsaProjOutputs bad = out;
            bad.k = alloc_tile_tensor(dev, 64U, 512U, DataType::FLOAT32);
            CHECK_THROWS_AS(qsa_proj(x, valid_blocks, bad), std::invalid_argument);
        }
        {
            QsaProjOutputs bad = out;
            bad.k = ttnn::zeros(ttnn::Shape({1, 1, 32U, 512U}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
            CHECK_THROWS_AS(qsa_proj(x, valid_blocks, bad), std::invalid_argument);
        }
        {
            QsaProjOutputs bad = out;
            bad.k = alloc_tile_tensor(dev, 32U, 512U, DataType::FLOAT32, l1_inter_mc);
            CHECK_THROWS_AS(qsa_proj(x, valid_blocks, bad), std::invalid_argument);
        }
        {
            QsaProjOutputs alias = out;
            alias.gate = alias.q;
            CHECK_THROWS_AS(qsa_proj(x, valid_blocks, alias), std::invalid_argument);
        }

        // Missing / duplicate / null weight / wrong weight layout & memory config.
        CHECK_THROWS_AS(qsa_proj(x, std::span(valid_blocks).first(3), out), std::invalid_argument);
        {
            auto dup = valid_blocks;
            dup[3].kind = QsaProjKind::K;
            CHECK_THROWS_AS(qsa_proj(x, dup, out), std::invalid_argument);
        }
        {
            auto null_w = valid_blocks;
            null_w[0].weight = nullptr;
            CHECK_THROWS_AS(qsa_proj(x, null_w, out), std::invalid_argument);
        }
        {
            const Tensor w_inter = alloc_tile_tensor(dev, 2048U, 512U, DataType::BFLOAT16);
            auto bad_mc = valid_blocks;
            bad_mc[1].weight = &w_inter;
            CHECK_THROWS_AS(qsa_proj(x, bad_mc, out), std::invalid_argument);
        }

        // Missing or malformed Q8Code scales and unexpected scales on non-Q8Code.
        const Tensor dummy_scales = alloc_tile_tensor(dev, 32U, 32U, DataType::BFLOAT16);
        {
            auto q8_no_scales = valid_blocks;
            q8_no_scales[0].weight = &w_qg_bfp8;
            q8_no_scales[0].weight_format = WeightFormat::Q8Code;
            CHECK_THROWS_AS(qsa_proj(x, q8_no_scales, out), std::invalid_argument);

            q8_no_scales[0].scales = dummy_scales;
            CHECK_THROWS_AS(qsa_proj(x, q8_no_scales, out), std::invalid_argument);
        }
        {
            auto unexpected_scales = valid_blocks;
            unexpected_scales[0].scales = dummy_scales;
            CHECK_THROWS_AS(qsa_proj(x, unexpected_scales, out), std::invalid_argument);
        }

        // Invalid live_rows_table contracts.
        const TensorSpec live_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        const Tensor live_cpu = Tensor::from_vector(std::vector<std::uint32_t>{1U}, live_spec);
        const Tensor live_bad_dt = ttnn::zeros(ttnn::Shape({1}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor live_bad_shape = ttnn::zeros(ttnn::Shape({2}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor live_bad_layout =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::UINT32, Layout::TILE, std::ref(dev));
        const Tensor live_l1 =
            ttnn::zeros(ttnn::Shape({1}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), l1_inter_mc);

        CHECK_THROWS_AS(qsa_proj(x, valid_blocks, out, {}, live_cpu), std::invalid_argument);
        CHECK_THROWS_AS(qsa_proj(x, valid_blocks, out, {}, live_bad_dt), std::invalid_argument);
        CHECK_THROWS_AS(qsa_proj(x, valid_blocks, out, {}, live_bad_shape), std::invalid_argument);
        CHECK_THROWS_AS(qsa_proj(x, valid_blocks, out, {}, live_bad_layout), std::invalid_argument);
        CHECK_THROWS_AS(qsa_proj(x, valid_blocks, out, {}, live_l1), std::invalid_argument);

        // Prefill rejects L1-sharded x.
        const Tensor x64_l1 = alloc_tile_tensor(dev, 64U, 2048U, DataType::FLOAT32, l1_inter_mc);
        const QsaProjOutputs out64 = alloc_outputs(dev, 64U);
        CHECK_THROWS_AS(qsa_proj(x64_l1, valid_blocks, out64), std::invalid_argument);
    }

    TEST_CASE("prefill R=64, 96, 352, 512, 2048 BF16/HiFi4 accuracy over single-copy BankLocalNMajor weights") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto& hw = shared_host_weights();

        const auto w_qg = pack_qsa_weight_device(dev, info, QsaProjKind::QGate, hw.qg, DataType::BFLOAT16);
        const auto w_k = pack_qsa_weight_device(dev, info, QsaProjKind::K, hw.k, DataType::BFLOAT16);
        const auto w_v = pack_qsa_weight_device(dev, info, QsaProjKind::V, hw.v, DataType::BFLOAT16);
        const auto w_ix = pack_qsa_weight_device(dev, info, QsaProjKind::IndexQK, hw.ix, DataType::BFLOAT16);

        const std::array<QsaProjBlock, 4> blocks{{
            {.kind = QsaProjKind::QGate, .weight = &w_qg.dev, .fidelity = MathFidelity::HiFi4},
            {.kind = QsaProjKind::K, .weight = &w_k.dev, .fidelity = MathFidelity::HiFi4},
            {.kind = QsaProjKind::V, .weight = &w_v.dev, .fidelity = MathFidelity::HiFi4},
            {.kind = QsaProjKind::IndexQK, .weight = &w_ix.dev, .fidelity = MathFidelity::HiFi4},
        }};

        // live_rows_table with M_live=1 must be ignored for R > 32 (all rows computed).
        const TensorSpec live_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        const Tensor live_tbl = Tensor::from_vector(std::vector<std::uint32_t>{1U}, live_spec, &dev);

        struct PrefillCase {
            std::uint32_t rows;
            DataType x_dt;
            bool pass_live_table;
            std::uint32_t seed;
        };
        const std::vector<PrefillCase> cases{
            {64U, DataType::FLOAT32, true, 1101U},
            {96U, DataType::BFLOAT16, false, 1102U},
            {352U, DataType::FLOAT32, false, 1103U},  // M_tiles=11: partial rh=1 + idle rh=0 rows in same grid
            {512U, DataType::FLOAT32, false, 1104U},
            {2048U, DataType::FLOAT32, false, 1105U},
        };

        for (const auto& tc : cases) {
            CAPTURE(tc.rows);
            CAPTURE(tc.x_dt);
            std::vector<float> x_vals = make_random_floats(std::size_t{tc.rows} * kQsaProjK, tc.seed, 0.5F);
            if (tc.x_dt == DataType::BFLOAT16) {
                x_vals = quantize_bf16(x_vals);
            }

            // Sample deterministic rows spanning every M-tile (full rows for R <= 96, 1-2 rows per M-tile for larger
            // R).
            std::vector<std::uint32_t> check_rows;
            const std::uint32_t m_tiles = tc.rows / 32U;
            if (tc.rows <= 96U) {
                check_rows.resize(tc.rows);
                for (std::uint32_t r = 0; r < tc.rows; ++r) {
                    check_rows[r] = r;
                }
            } else {
                const std::uint32_t per_tile = (m_tiles <= 16U) ? 2U : 1U;
                for (std::uint32_t mt = 0; mt < m_tiles; ++mt) {
                    check_rows.push_back(mt * 32U + (mt * 7U) % 32U);
                    if (per_tile > 1U) {
                        check_rows.push_back(mt * 32U + (mt * 7U + 19U) % 32U);
                    }
                }
            }

            const auto ref_qg = host_matmul_fp64_rows(x_vals, w_qg.deq, check_rows, kQsaProjK, kQsaProjQGateN);
            const auto [ref_q, ref_gate] = split_qgate_ref(ref_qg, static_cast<std::uint32_t>(check_rows.size()));
            const auto ref_k = host_matmul_fp64_rows(x_vals, w_k.deq, check_rows, kQsaProjK, kQsaProjKN);
            const auto ref_v = host_matmul_fp64_rows(x_vals, w_v.deq, check_rows, kQsaProjK, kQsaProjVN);
            const auto ref_ix = host_matmul_fp64_rows(x_vals, w_ix.deq, check_rows, kQsaProjK, kQsaProjIndexQKN);

            const Tensor x_dev = upload_tile_tensor(dev, x_vals, tc.rows, kQsaProjK, tc.x_dt);
            const QsaProjOutputs out = alloc_outputs(dev, tc.rows);

            qsa_proj(x_dev, blocks, out, {}, tc.pass_live_table ? std::optional<Tensor>(live_tbl) : std::nullopt);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.q), ref_q, check_rows, 4096U) < 1e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.gate), ref_gate, check_rows, 4096U) < 1e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.k), ref_k, check_rows, 512U) < 1e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.v), ref_v, check_rows, 512U) < 5e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.ix_qk), ref_ix, check_rows, 640U) < 1e-3);
        }
    }

    TEST_CASE("prefill R=512 BFP8_B/HiFi2, BFP4_B/LoFi, and mixed-format/mixed-fidelity accuracy") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto& hw = shared_host_weights();

        constexpr std::uint32_t R = 512U;
        const std::vector<float> x_vals = quantize_bf16(make_random_floats(std::size_t{R} * kQsaProjK, 1201U, 0.5F));
        std::vector<std::uint32_t> check_rows;
        for (std::uint32_t mt = 0; mt < R / 32U; ++mt) {
            check_rows.push_back(mt * 32U + (mt * 5U) % 32U);
            check_rows.push_back(mt * 32U + (mt * 5U + 17U) % 32U);
        }
        const Tensor x_dev = upload_tile_tensor(dev, x_vals, R, kQsaProjK, DataType::BFLOAT16);

        // 1. Uniform BFP8_B / HiFi2.
        {
            const auto w_qg = pack_qsa_weight_device(dev, info, QsaProjKind::QGate, hw.qg, DataType::BFLOAT8_B);
            const auto w_k = pack_qsa_weight_device(dev, info, QsaProjKind::K, hw.k, DataType::BFLOAT8_B);
            const auto w_v = pack_qsa_weight_device(dev, info, QsaProjKind::V, hw.v, DataType::BFLOAT8_B);
            const auto w_ix = pack_qsa_weight_device(dev, info, QsaProjKind::IndexQK, hw.ix, DataType::BFLOAT8_B);

            const auto [ref_q, ref_gate] = split_qgate_ref(
                host_matmul_fp64_rows(x_vals, w_qg.deq, check_rows, kQsaProjK, kQsaProjQGateN),
                static_cast<std::uint32_t>(check_rows.size()));
            const auto ref_k = host_matmul_fp64_rows(x_vals, w_k.deq, check_rows, kQsaProjK, kQsaProjKN);
            const auto ref_v = host_matmul_fp64_rows(x_vals, w_v.deq, check_rows, kQsaProjK, kQsaProjVN);
            const auto ref_ix = host_matmul_fp64_rows(x_vals, w_ix.deq, check_rows, kQsaProjK, kQsaProjIndexQKN);

            const std::array<QsaProjBlock, 4> blocks{{
                {.kind = QsaProjKind::QGate, .weight = &w_qg.dev, .fidelity = MathFidelity::HiFi2},
                {.kind = QsaProjKind::K, .weight = &w_k.dev, .fidelity = MathFidelity::HiFi2},
                {.kind = QsaProjKind::V, .weight = &w_v.dev, .fidelity = MathFidelity::HiFi2},
                {.kind = QsaProjKind::IndexQK, .weight = &w_ix.dev, .fidelity = MathFidelity::HiFi2},
            }};
            const QsaProjOutputs out = alloc_outputs(dev, R);
            qsa_proj(x_dev, blocks, out);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.q), ref_q, check_rows, 4096U) < 6e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.gate), ref_gate, check_rows, 4096U) < 6e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.k), ref_k, check_rows, 512U) < 6e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.v), ref_v, check_rows, 512U) < 6e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.ix_qk), ref_ix, check_rows, 640U) < 6e-3);
        }

        // 2. Uniform BFP4_B / LoFi.
        {
            const auto w_qg = pack_qsa_weight_device(dev, info, QsaProjKind::QGate, hw.qg, DataType::BFLOAT4_B);
            const auto w_k = pack_qsa_weight_device(dev, info, QsaProjKind::K, hw.k, DataType::BFLOAT4_B);
            const auto w_v = pack_qsa_weight_device(dev, info, QsaProjKind::V, hw.v, DataType::BFLOAT4_B);
            const auto w_ix = pack_qsa_weight_device(dev, info, QsaProjKind::IndexQK, hw.ix, DataType::BFLOAT4_B);

            const auto [ref_q, ref_gate] = split_qgate_ref(
                host_matmul_fp64_rows(x_vals, w_qg.deq, check_rows, kQsaProjK, kQsaProjQGateN),
                static_cast<std::uint32_t>(check_rows.size()));
            const auto ref_k = host_matmul_fp64_rows(x_vals, w_k.deq, check_rows, kQsaProjK, kQsaProjKN);
            const auto ref_v = host_matmul_fp64_rows(x_vals, w_v.deq, check_rows, kQsaProjK, kQsaProjVN);
            const auto ref_ix = host_matmul_fp64_rows(x_vals, w_ix.deq, check_rows, kQsaProjK, kQsaProjIndexQKN);

            const std::array<QsaProjBlock, 4> blocks{{
                {.kind = QsaProjKind::QGate, .weight = &w_qg.dev, .fidelity = MathFidelity::LoFi},
                {.kind = QsaProjKind::K, .weight = &w_k.dev, .fidelity = MathFidelity::LoFi},
                {.kind = QsaProjKind::V, .weight = &w_v.dev, .fidelity = MathFidelity::LoFi},
                {.kind = QsaProjKind::IndexQK, .weight = &w_ix.dev, .fidelity = MathFidelity::LoFi},
            }};
            const QsaProjOutputs out = alloc_outputs(dev, R);
            qsa_proj(x_dev, blocks, out);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.q), ref_q, check_rows, 4096U) < 3.5e-2);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.gate), ref_gate, check_rows, 4096U) < 3.5e-2);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.k), ref_k, check_rows, 512U) < 3.5e-2);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.v), ref_v, check_rows, 512U) < 3.5e-2);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.ix_qk), ref_ix, check_rows, 640U) < 3.5e-2);
        }

        // 3. Mixed formats & fidelities (QGate BFP8_B/HiFi2 + K/V/IndexQK BF16/HiFi4).
        {
            const auto w_qg = pack_qsa_weight_device(dev, info, QsaProjKind::QGate, hw.qg, DataType::BFLOAT8_B);
            const auto w_k = pack_qsa_weight_device(dev, info, QsaProjKind::K, hw.k, DataType::BFLOAT16);
            const auto w_v = pack_qsa_weight_device(dev, info, QsaProjKind::V, hw.v, DataType::BFLOAT16);
            const auto w_ix = pack_qsa_weight_device(dev, info, QsaProjKind::IndexQK, hw.ix, DataType::BFLOAT16);

            const auto [ref_q, ref_gate] = split_qgate_ref(
                host_matmul_fp64_rows(x_vals, w_qg.deq, check_rows, kQsaProjK, kQsaProjQGateN),
                static_cast<std::uint32_t>(check_rows.size()));
            const auto ref_k = host_matmul_fp64_rows(x_vals, w_k.deq, check_rows, kQsaProjK, kQsaProjKN);
            const auto ref_v = host_matmul_fp64_rows(x_vals, w_v.deq, check_rows, kQsaProjK, kQsaProjVN);
            const auto ref_ix = host_matmul_fp64_rows(x_vals, w_ix.deq, check_rows, kQsaProjK, kQsaProjIndexQKN);

            const std::array<QsaProjBlock, 4> mixed{{
                {.kind = QsaProjKind::QGate, .weight = &w_qg.dev, .fidelity = MathFidelity::HiFi2},
                {.kind = QsaProjKind::K, .weight = &w_k.dev, .fidelity = MathFidelity::HiFi4},
                {.kind = QsaProjKind::V, .weight = &w_v.dev, .fidelity = MathFidelity::HiFi4},
                {.kind = QsaProjKind::IndexQK, .weight = &w_ix.dev, .fidelity = MathFidelity::HiFi4},
            }};
            const QsaProjOutputs out = alloc_outputs(dev, R);
            qsa_proj(x_dev, mixed, out);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.q), ref_q, check_rows, 4096U) < 6e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.gate), ref_gate, check_rows, 4096U) < 6e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.k), ref_k, check_rows, 512U) < 1e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.v), ref_v, check_rows, 512U) < 5e-3);
            CHECK(rel_l2_selected_rows(read_row_major_fp32(out.ix_qk), ref_ix, check_rows, 640U) < 1e-3);
        }
    }

    TEST_CASE("decode R=32 Direct16c L1 IndexQK matches sequential matmul within tight FP32 bounds and DRAM bitwise") {
        // Regression guard for 015-QW4-PERF/QSA-FUSED-LONG-L3-OVERLAP: qsa_proj IndexQK (BF16/HiFi4 on FP32
        // Direct16c L1 attn_x32_l1) must match DRAM input bitwise (no L1 handoff error) and match sequential
        // ttnn::matmul (HiFi4 FP32) within tight FP32 K-reduction bounds (observed max_abs 3.34e-6 at L3 pos 8222).
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto& hw = shared_host_weights();

        constexpr std::uint32_t R = 32U;
        const std::vector<float> x_vals = make_random_floats(std::size_t{R} * kQsaProjK, 1301U, 0.5F);
        const Tensor x_dram = upload_tile_tensor(dev, x_vals, R, kQsaProjK, DataType::FLOAT32);
        const Tensor x_l1 = ttnn::to_memory_config(x_dram, gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32));

        const auto w_qg = pack_qsa_weight_device(dev, info, QsaProjKind::QGate, hw.qg, DataType::BFLOAT16);
        const auto w_k = pack_qsa_weight_device(dev, info, QsaProjKind::K, hw.k, DataType::BFLOAT16);
        const auto w_v = pack_qsa_weight_device(dev, info, QsaProjKind::V, hw.v, DataType::BFLOAT16);
        const auto w_ix = pack_qsa_weight_device(dev, info, QsaProjKind::IndexQK, hw.ix, DataType::BFLOAT16);
        const Tensor w_ix_inter = upload_tile_tensor(dev, w_ix.deq, kQsaProjK, kQsaProjIndexQKN, DataType::BFLOAT16);

        const std::array<QsaProjBlock, 4> blocks{{
            {.kind = QsaProjKind::QGate, .weight = &w_qg.dev, .fidelity = MathFidelity::HiFi4},
            {.kind = QsaProjKind::K, .weight = &w_k.dev, .fidelity = MathFidelity::HiFi4},
            {.kind = QsaProjKind::V, .weight = &w_v.dev, .fidelity = MathFidelity::HiFi4},
            {.kind = QsaProjKind::IndexQK, .weight = &w_ix.dev, .fidelity = MathFidelity::HiFi4},
        }};

        const auto mm_cfg = ttiom::dense::matmul_config(MathFidelity::HiFi4);
        const Tensor mm_out = ttnn::matmul(
            x_dram, w_ix_inter, false, false, std::nullopt, DataType::FLOAT32, std::nullopt, std::nullopt, mm_cfg);
        const std::vector<float> ref_mm = read_row_major_fp32(mm_out);

        const QsaProjOutputs out_dram = alloc_outputs(dev, R);
        const QsaProjOutputs out_l1 = alloc_outputs(dev, R);
        qsa_proj(x_dram, blocks, out_dram);
        qsa_proj(x_l1, blocks, out_l1);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

        const std::vector<float> got_dram = read_row_major_fp32(out_dram.ix_qk);
        const std::vector<float> got_l1 = read_row_major_fp32(out_l1.ix_qk);
        REQUIRE(got_dram.size() == ref_mm.size());
        REQUIRE(got_l1.size() == ref_mm.size());

        // Direct16c L1 input must match DRAM input bitwise.
        for (std::size_t i = 0; i < got_dram.size(); ++i) {
            REQUIRE(std::bit_cast<std::uint32_t>(got_l1[i]) == std::bit_cast<std::uint32_t>(got_dram[i]));
        }

        // Tight FP32 K-reduction agreement vs sequential ttnn::matmul (HiFi4 FP32) and FP64 reference.
        double max_abs = 0.0;
        double err_sq = 0.0;
        double ref_sq = 0.0;
        for (std::size_t i = 0; i < got_l1.size(); ++i) {
            const double d = static_cast<double>(got_l1[i]) - static_cast<double>(ref_mm[i]);
            max_abs = std::max(max_abs, std::abs(d));
            err_sq += d * d;
            ref_sq += static_cast<double>(ref_mm[i]) * static_cast<double>(ref_mm[i]);
        }
        const double rel_l2_mm = std::sqrt(err_sq / std::max(ref_sq, 1e-30));
        CHECK(max_abs <= 1e-4);
        CHECK(rel_l2_mm <= 1e-5);

        std::vector<std::uint32_t> check_rows{0U, 1U, 15U, 31U};
        const auto ref_fp64 = host_matmul_fp64_rows(x_vals, w_ix.deq, check_rows, kQsaProjK, kQsaProjIndexQKN);
        CHECK(rel_l2_selected_rows(got_l1, ref_fp64, check_rows, kQsaProjIndexQKN) < 1e-3);
    }
}
