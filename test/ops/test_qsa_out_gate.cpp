// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ops/qsa_out_gate/plan.hpp"
#include "ttiom/ops/qsa_out_gate.hpp"

using namespace ttiom::ops;
using namespace ttiom::ops::detail;
using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::Layout;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::ShardOrientation;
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

std::vector<float> make_random_floats(std::size_t n, std::uint32_t seed, float scale = 2.0F) {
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
    ttnn::MeshDevice& dev,
    std::uint32_t rows,
    std::uint32_t cols,
    DataType dt,
    const MemoryConfig& mc = MemoryConfig{}) {
    return ttnn::zeros(ttnn::Shape({1, 1, rows, cols}), dt, Layout::TILE, std::ref(dev), mc);
}

std::vector<float> read_row_major_fp32(const Tensor& t) {
    Tensor inter = t.memory_config().is_sharded() ? ttnn::to_memory_config(t, MemoryConfig{}) : t;
    Tensor rm = ttnn::to_layout(inter, Layout::ROW_MAJOR);
    if (rm.dtype() != DataType::FLOAT32) {
        rm = ttnn::typecast(rm, DataType::FLOAT32);
    }
    return rm.to_vector<float>();
}

std::vector<std::uint16_t> read_row_major_bf16_bits(const Tensor& t) {
    Tensor inter = t.memory_config().is_sharded() ? ttnn::to_memory_config(t, MemoryConfig{}) : t;
    Tensor rm = ttnn::to_layout(inter, Layout::ROW_MAJOR);
    const auto vals = rm.to_vector<bfloat16>();
    std::vector<std::uint16_t> bits(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bits[i] = std::bit_cast<std::uint16_t>(vals[i]);
    }
    return bits;
}

// Exact 2-op baseline matching src/model/dense/qsa.cpp:553-559 and stage.cpp:37-39.
Tensor run_2op_reference(ttnn::MeshDevice& dev, const Tensor& attn, const Tensor& gate) {
    Tensor sig = alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32);
    ttnn::sigmoid(
        gate,
        static_cast<int>(ttnn::operations::unary::VecMode::RC),
        ttnn::operations::unary::SigmoidMode::ACCURATE,
        std::nullopt,
        sig);
    Tensor out = alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, attn.dtype());
    ttnn::multiply(attn, sig, std::nullopt, std::nullopt, out, {}, {}, {}, /*fast_and_approximate_mode=*/false);
    return out;
}

std::vector<double> host_fp64_reference(const std::vector<float>& attn, const std::vector<float>& gate) {
    std::vector<double> out(attn.size());
    for (std::size_t i = 0; i < attn.size(); ++i) {
        const double g = static_cast<double>(gate[i]);
        const double sig = 1.0 / (1.0 + std::exp(-g));
        out[i] = static_cast<double>(attn[i]) * sig;
    }
    return out;
}

std::uint32_t fp32_ulp_diff(float a, float b) {
    const auto ua = std::bit_cast<std::uint32_t>(a);
    const auto ub = std::bit_cast<std::uint32_t>(b);
    const auto oa =
        (ua & 0x80000000U) != 0U ? -static_cast<std::int64_t>(ua & 0x7FFFFFFFU) : static_cast<std::int64_t>(ua);
    const auto ob =
        (ub & 0x80000000U) != 0U ? -static_cast<std::int64_t>(ub & 0x7FFFFFFFU) : static_cast<std::int64_t>(ub);
    return static_cast<std::uint32_t>(std::abs(oa - ob));
}

std::uint16_t bf16_ulp_diff(std::uint16_t a, std::uint16_t b) {
    const auto oa = (a & 0x8000U) != 0U ? -static_cast<std::int32_t>(a & 0x7FFFU) : static_cast<std::int32_t>(a);
    const auto ob = (b & 0x8000U) != 0U ? -static_cast<std::int32_t>(b & 0x7FFFU) : static_cast<std::int32_t>(b);
    return static_cast<std::uint16_t>(std::abs(oa - ob));
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("qsa_out_gate_l1_memory_config geometry matches Direct16c [32, 256]") {
        const DenseStreamDeviceInfo dev = p150a_device();
        const MemoryConfig mc = qsa_out_gate_l1_memory_config(dev);

        CHECK(mc.buffer_type() == BufferType::L1);
        CHECK(mc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED);
        REQUIRE(mc.shard_spec().has_value());

        const auto& spec = *mc.shard_spec();
        CHECK(spec.shape[0] == 32);
        CHECK(spec.shape[1] == 256);
        CHECK(spec.orientation == ShardOrientation::ROW_MAJOR);
        CHECK(spec.grid.num_cores() == 16);

        const auto direct_cores = select_cores(dev, DenseStreamPlacement::Direct16c, 2);
        const auto shard_cores = tt::tt_metal::corerange_to_cores(spec.grid, std::nullopt, true);
        REQUIRE(shard_cores.size() == 16);

        std::set<std::pair<std::size_t, std::size_t>> direct_set;
        for (const CoreCoord& c : direct_cores) {
            direct_set.emplace(c.x, c.y);
        }
        std::set<std::pair<std::size_t, std::size_t>> shard_set;
        for (const CoreCoord& c : shard_cores) {
            shard_set.emplace(c.x, c.y);
        }
        CHECK(shard_set == direct_set);
    }

    TEST_CASE("plan_qsa_out_gate partitions 128 column tiles in ROW_MAJOR shard order") {
        const DenseStreamDeviceInfo dev = p150a_device();
        const MemoryConfig l1_mc = qsa_out_gate_l1_memory_config(dev);
        const auto expected_l1_cores = tt::tt_metal::corerange_to_cores(l1_mc.shard_spec()->grid, std::nullopt, true);

        for (const DataType dt : {DataType::FLOAT32, DataType::BFLOAT16}) {
            for (const bool out_sharded : {false, true}) {
                const QsaOutGatePlan p = plan_qsa_out_gate(dev, dt, out_sharded);
                const std::uint32_t expected_cores = out_sharded ? 16U : 64U;
                const std::uint32_t expected_tpc = 128U / expected_cores;
                CHECK(p.total_cores == expected_cores);
                CHECK(p.tiles_per_core == expected_tpc);
                CHECK(p.batch_tiles == 2U);
                CHECK(p.cb_tiles == (out_sharded ? 4U : 2U));
                CHECK(p.attn_dtype == dt);
                CHECK(p.out_sharded == out_sharded);
                CHECK(p.cb_bytes > 0);
                CHECK(p.cb_bytes <= dev.l1_available_bytes);
                REQUIRE(p.cores.size() == expected_cores);
                REQUIRE(p.core_tile_start.size() == expected_cores);
                REQUIRE(p.core_tile_count.size() == expected_cores);

                if (out_sharded) {
                    CHECK(p.rect_grid_w == 0U);
                    CHECK(p.worker_grid == l1_mc.shard_spec()->grid);
                } else {
                    CHECK(p.rect_grid_w == 8U);
                    CHECK(p.worker_grid.ranges().size() == 1U);
                }

                std::vector<bool> covered(128, false);
                for (std::uint32_t s = 0; s < expected_cores; ++s) {
                    if (out_sharded) {
                        CHECK(p.cores[s] == expected_l1_cores[s]);
                    }
                    CHECK(p.core_tile_start[s] == s * expected_tpc);
                    CHECK(p.core_tile_count[s] == expected_tpc);
                    for (std::uint32_t t = 0; t < p.core_tile_count[s]; ++t) {
                        const std::uint32_t col_tile = p.core_tile_start[s] + t;
                        CHECK_FALSE(covered[col_tile]);
                        covered[col_tile] = true;
                    }
                }
                for (const bool c : covered) {
                    CHECK(c);
                }
            }
        }
    }

    TEST_CASE("plan_qsa_out_gate rejects invalid device and dtype inputs") {
        const DenseStreamDeviceInfo dev = p150a_device();

        // Invalid bank count.
        DenseStreamDeviceInfo bad_banks = dev;
        bad_banks.banks = 4;
        bad_banks.optimal_dram_workers.resize(4);
        CHECK_THROWS_AS(qsa_out_gate_l1_memory_config(bad_banks), std::invalid_argument);
        CHECK_THROWS_AS(plan_qsa_out_gate(bad_banks, DataType::FLOAT32, true), std::invalid_argument);

        // Unsupported dtype.
        CHECK_THROWS_AS(plan_qsa_out_gate(dev, DataType::BFLOAT8_B, false), std::invalid_argument);
        CHECK_THROWS_AS(plan_qsa_out_gate(dev, DataType::UINT32, true), std::invalid_argument);

        // L1 budget overflow.
        DenseStreamDeviceInfo tiny_l1 = dev;
        tiny_l1.l1_available_bytes = 1024;
        CHECK_THROWS_AS(plan_qsa_out_gate(tiny_l1, DataType::FLOAT32, false), std::invalid_argument);

        // Compute grid too small for the 64-core DRAM rectangular grid.
        DenseStreamDeviceInfo small_grid = dev;
        small_grid.grid_x = 4;
        small_grid.grid_y = 4;
        CHECK_THROWS_AS(plan_qsa_out_gate(small_grid, DataType::FLOAT32, false), std::invalid_argument);
    }
}

TEST_SUITE("device") {
    TEST_CASE("qsa_out_gate dram fp32 and bf16 match 2-op baseline bitwise and host fp64") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::size_t kElems = std::size_t{kQsaOutGateRows} * kQsaOutGateCols;

        const std::vector<float> attn_host = make_random_floats(kElems, 101U, 1.5F);
        const std::vector<float> gate_host = make_random_floats(kElems, 202U, 4.0F);
        const Tensor gate_dev = upload_tile_tensor(dev, gate_host, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32);

        for (const DataType dt : {DataType::FLOAT32, DataType::BFLOAT16}) {
            CAPTURE(dt);
            const Tensor attn_dev = upload_tile_tensor(dev, attn_host, kQsaOutGateRows, kQsaOutGateCols, dt);
            const Tensor ref_dev = run_2op_reference(dev, attn_dev, gate_dev);
            Tensor gated_dev = alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, dt);

            qsa_out_gate(attn_dev, gate_dev, gated_dev);

            const std::vector<float> attn_quant = read_row_major_fp32(attn_dev);
            const std::vector<double> fp64_ref = host_fp64_reference(attn_quant, gate_host);

            if (dt == DataType::FLOAT32) {
                const std::vector<float> got = read_row_major_fp32(gated_dev);
                const std::vector<float> ref = read_row_major_fp32(ref_dev);
                REQUIRE(got.size() == kElems);
                std::size_t differing = 0;
                double max_abs_fp64 = 0.0;
                std::uint32_t max_ulp_2op = 0;
                for (std::size_t i = 0; i < kElems; ++i) {
                    if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(ref[i])) {
                        ++differing;
                        max_ulp_2op = std::max(max_ulp_2op, fp32_ulp_diff(got[i], ref[i]));
                    }
                    max_abs_fp64 = std::max(max_abs_fp64, std::abs(static_cast<double>(got[i]) - fp64_ref[i]));
                }
                CHECK(differing == 0);
                CHECK(max_ulp_2op == 0);
                CHECK(max_abs_fp64 <= 1e-5);
            } else {
                const std::vector<std::uint16_t> got = read_row_major_bf16_bits(gated_dev);
                const std::vector<std::uint16_t> ref = read_row_major_bf16_bits(ref_dev);
                REQUIRE(got.size() == kElems);
                std::size_t differing = 0;
                std::uint16_t max_ulp_2op = 0;
                std::uint16_t max_ulp_fp64 = 0;
                for (std::size_t i = 0; i < kElems; ++i) {
                    if (got[i] != ref[i]) {
                        ++differing;
                        max_ulp_2op = std::max(max_ulp_2op, bf16_ulp_diff(got[i], ref[i]));
                    }
                    const auto exp_bf16 = bfloat16(static_cast<float>(fp64_ref[i]));
                    max_ulp_fp64 =
                        std::max(max_ulp_fp64, bf16_ulp_diff(got[i], std::bit_cast<std::uint16_t>(exp_bf16)));
                }
                CHECK(differing == 0);
                CHECK(max_ulp_2op == 0);
                CHECK(max_ulp_fp64 <= 1);
            }
        }
    }

    TEST_CASE("qsa_out_gate l1 Direct16c output and L1-interleaved inputs match 2-op baseline bitwise") {
        auto& dev = ttiom::test::dense::device();
        const DenseStreamDeviceInfo info = dense_stream_device_info(dev);
        const MemoryConfig l1_out_mc = qsa_out_gate_l1_memory_config(info);
        const MemoryConfig l1_inter_mc(TensorMemoryLayout::INTERLEAVED, BufferType::L1);
        constexpr std::size_t kElems = std::size_t{kQsaOutGateRows} * kQsaOutGateCols;

        // Distinct per-(row, col) signature so any shard/core permutation fails immediately.
        std::vector<float> attn_host(kElems);
        std::vector<float> gate_host(kElems);
        for (std::uint32_t r = 0; r < kQsaOutGateRows; ++r) {
            for (std::uint32_t c = 0; c < kQsaOutGateCols; ++c) {
                const std::size_t idx = std::size_t{r} * kQsaOutGateCols + c;
                const float sign = ((r + c) % 2U == 0U) ? 1.0F : -1.0F;
                attn_host[idx] = sign * (0.25F + 0.001F * static_cast<float>(c) + 0.03F * static_cast<float>(r));
                gate_host[idx] = -6.0F + 12.0F * static_cast<float>((c * 13U + r * 37U) % 4096U) / 4095.0F;
            }
        }

        const Tensor gate_dram =
            upload_tile_tensor(dev, gate_host, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32);
        const Tensor gate_l1 =
            upload_tile_tensor(dev, gate_host, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32, l1_inter_mc);

        for (const DataType dt : {DataType::FLOAT32, DataType::BFLOAT16}) {
            const Tensor attn_dram = upload_tile_tensor(dev, attn_host, kQsaOutGateRows, kQsaOutGateCols, dt);
            const Tensor attn_l1 =
                upload_tile_tensor(dev, attn_host, kQsaOutGateRows, kQsaOutGateCols, dt, l1_inter_mc);
            const Tensor ref_dev = run_2op_reference(dev, attn_dram, gate_dram);

            const std::vector<float> ref_f32 =
                (dt == DataType::FLOAT32) ? read_row_major_fp32(ref_dev) : std::vector<float>{};
            const std::vector<std::uint16_t> ref_bf16 =
                (dt == DataType::BFLOAT16) ? read_row_major_bf16_bits(ref_dev) : std::vector<std::uint16_t>{};

            auto check_bitwise = [&](const Tensor& got_dev, const char* label) {
                CAPTURE(dt);
                CAPTURE(label);
                if (dt == DataType::FLOAT32) {
                    const std::vector<float> got = read_row_major_fp32(got_dev);
                    REQUIRE(got.size() == kElems);
                    std::size_t differing = 0;
                    for (std::size_t i = 0; i < kElems; ++i) {
                        if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(ref_f32[i])) {
                            ++differing;
                        }
                    }
                    CHECK(differing == 0);
                } else {
                    const std::vector<std::uint16_t> got = read_row_major_bf16_bits(got_dev);
                    REQUIRE(got.size() == kElems);
                    std::size_t differing = 0;
                    for (std::size_t i = 0; i < kElems; ++i) {
                        if (got[i] != ref_bf16[i]) {
                            ++differing;
                        }
                    }
                    CHECK(differing == 0);
                }
            };

            // 1. DRAM inputs -> Direct16c L1 sharded output (dual-NoC reader path).
            {
                Tensor gated_l1 = alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, dt, l1_out_mc);
                qsa_out_gate(attn_dram, gate_dram, gated_l1);
                check_bitwise(gated_l1, "dram_in->l1_direct16c_out");
            }
            // 2. L1 interleaved inputs -> DRAM interleaved output.
            {
                Tensor gated_dram = alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, dt);
                qsa_out_gate(attn_l1, gate_l1, gated_dram);
                check_bitwise(gated_dram, "l1_inter_in->dram_out");
            }
            // 3. L1 interleaved inputs -> Direct16c L1 sharded output.
            {
                Tensor gated_l1 = alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, dt, l1_out_mc);
                qsa_out_gate(attn_l1, gate_l1, gated_l1);
                check_bitwise(gated_l1, "l1_inter_in->l1_direct16c_out");
            }
        }
    }

    TEST_CASE("qsa_out_gate edge values match 2-op baseline bitwise") {
        auto& dev = ttiom::test::dense::device();
        const DenseStreamDeviceInfo info = dense_stream_device_info(dev);
        const MemoryConfig l1_out_mc = qsa_out_gate_l1_memory_config(info);
        constexpr std::size_t kElems = std::size_t{kQsaOutGateRows} * kQsaOutGateCols;

        const float inf = std::numeric_limits<float>::infinity();
        const float denorm = std::numeric_limits<float>::denorm_min();
        const std::vector<float> gate_edges = {
            -20.0F, -15.0F, -10.0F, -5.0F, -1.0F, -0.5F, -1e-4F, -denorm, -0.0F,  0.0F,  denorm,  1e-4F,
            0.5F,   1.0F,   5.0F,   10.0F, 15.0F, 20.0F, inf,    -inf,    -80.0F, 80.0F, -1e-39F, 1e-39F,
        };
        const std::vector<float> attn_edges = {
            0.0F,
            -0.0F,
            1.0F,
            -1.0F,
            denorm,
            -denorm,
            1e-39F,
            -1e-39F,
            1e6F,
            -1e6F,
            1e15F,
            -1e15F,
            1e30F,
            -1e30F,
        };

        std::vector<float> attn_host(kElems);
        std::vector<float> gate_host(kElems);
        for (std::size_t i = 0; i < kElems; ++i) {
            if (i < gate_edges.size() * attn_edges.size()) {
                gate_host[i] = gate_edges[i % gate_edges.size()];
                attn_host[i] = attn_edges[i / gate_edges.size()];
            } else {
                // Fine sweep of gate in [-20, +20] across remaining positions.
                const double frac = static_cast<double>(i % 4096U) / 4095.0;
                gate_host[i] = static_cast<float>(-20.0 + 40.0 * frac);
                attn_host[i] = ((i % 3U) == 0U) ? 1e4F : (((i % 3U) == 1U) ? -2.75F : 1e-5F);
            }
        }

        const Tensor gate_dev = upload_tile_tensor(dev, gate_host, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32);
        const TensorSpec live_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        Tensor live_tbl = Tensor::from_vector(std::vector<std::uint32_t>{1U}, live_spec, &dev);
        auto write_live = [&](std::uint32_t m_live) {
            const Tensor src = Tensor::from_vector(std::vector<std::uint32_t>{m_live}, live_spec, &dev);
            ttnn::copy(src, live_tbl);
        };

        for (const DataType dt : {DataType::FLOAT32, DataType::BFLOAT16}) {
            const Tensor attn_dev = upload_tile_tensor(dev, attn_host, kQsaOutGateRows, kQsaOutGateCols, dt);
            const Tensor ref_dev = run_2op_reference(dev, attn_dev, gate_dev);
            const std::vector<float> attn_quant = read_row_major_fp32(attn_dev);
            const std::vector<double> fp64_ref = host_fp64_reference(attn_quant, gate_host);
            const std::vector<float> ref_f32 =
                (dt == DataType::FLOAT32) ? read_row_major_fp32(ref_dev) : std::vector<float>{};
            const std::vector<std::uint16_t> ref_bf16 =
                (dt == DataType::BFLOAT16) ? read_row_major_bf16_bits(ref_dev) : std::vector<std::uint16_t>{};

            for (const bool out_l1 : {false, true}) {
                Tensor gated_dev =
                    alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, dt, out_l1 ? l1_out_mc : MemoryConfig{});

                // Exercise both the full 32-row path (m_live == 0 -> live_rows_table omitted) and the
                // fast_live SFPI path (m_live == 4 and 1, where row 0 holds all 336 edge-value pairs).
                for (const std::uint32_t m_live : {0U, 4U, 1U}) {
                    CAPTURE(dt);
                    CAPTURE(out_l1);
                    CAPTURE(m_live);
                    if (m_live == 0U) {
                        qsa_out_gate(attn_dev, gate_dev, gated_dev);
                    } else {
                        write_live(m_live);
                        qsa_out_gate(attn_dev, gate_dev, gated_dev, {}, live_tbl);
                    }

                    const std::size_t live_elems = (m_live == 0U) ? kElems : (std::size_t{m_live} * kQsaOutGateCols);
                    if (dt == DataType::FLOAT32) {
                        const std::vector<float> got = read_row_major_fp32(gated_dev);
                        std::size_t differing = 0;
                        std::size_t pad_nonzero = 0;
                        double max_abs_fp64 = 0.0;
                        for (std::size_t i = 0; i < live_elems; ++i) {
                            const std::uint32_t gb = std::bit_cast<std::uint32_t>(got[i]);
                            const std::uint32_t rb = std::bit_cast<std::uint32_t>(ref_f32[i]);
                            if (gb != rb && !(std::isnan(got[i]) && std::isnan(ref_f32[i]))) {
                                ++differing;
                            }
                            if (std::isfinite(gate_host[i]) && std::abs(gate_host[i]) <= 20.0F &&
                                std::abs(attn_quant[i]) <= 10.0F) {
                                const double err = std::abs(static_cast<double>(got[i]) - fp64_ref[i]);
                                max_abs_fp64 = std::max(max_abs_fp64, err);
                            }
                        }
                        for (std::size_t i = live_elems; i < kElems; ++i) {
                            if (std::bit_cast<std::uint32_t>(got[i]) != 0U) {
                                ++pad_nonzero;
                            }
                        }
                        CHECK(differing == 0);
                        CHECK(pad_nonzero == 0);
                        CHECK(max_abs_fp64 <= 1e-5);
                    } else {
                        const std::vector<std::uint16_t> got = read_row_major_bf16_bits(gated_dev);
                        std::size_t differing = 0;
                        std::size_t pad_nonzero = 0;
                        std::uint16_t max_ulp_fp64 = 0;
                        for (std::size_t i = 0; i < live_elems; ++i) {
                            const bool g_nan = (got[i] & 0x7FFFU) > 0x7F80U;
                            const bool r_nan = (ref_bf16[i] & 0x7FFFU) > 0x7F80U;
                            if (got[i] != ref_bf16[i] && !(g_nan && r_nan)) {
                                ++differing;
                            }
                            if (std::isfinite(gate_host[i]) && std::abs(gate_host[i]) <= 20.0F &&
                                std::abs(attn_quant[i]) <= 10.0F &&
                                (fp64_ref[i] == 0.0 || std::abs(fp64_ref[i]) >= 1e-30)) {
                                const auto exp_bf16 = bfloat16(static_cast<float>(fp64_ref[i]));
                                max_ulp_fp64 = std::max(
                                    max_ulp_fp64, bf16_ulp_diff(got[i], std::bit_cast<std::uint16_t>(exp_bf16)));
                            }
                        }
                        for (std::size_t i = live_elems; i < kElems; ++i) {
                            if (got[i] != 0U) {
                                ++pad_nonzero;
                            }
                        }
                        CHECK(differing == 0);
                        CHECK(pad_nonzero == 0);
                        CHECK(max_ulp_fp64 <= 1);
                    }
                }
            }
        }
    }

    TEST_CASE("qsa_out_gate live_rows_table, padded-row cleanliness, and trace replay with zero alloc") {
        auto& dev = ttiom::test::dense::device();
        const DenseStreamDeviceInfo info = dense_stream_device_info(dev);
        const MemoryConfig l1_out_mc = qsa_out_gate_l1_memory_config(info);
        constexpr std::size_t kElems = std::size_t{kQsaOutGateRows} * kQsaOutGateCols;

        const std::vector<float> attn_a_clean = make_random_floats(kElems, 303U, 1.5F);
        const std::vector<float> gate_a_clean = make_random_floats(kElems, 404U, 4.0F);
        const std::vector<float> attn_b_clean = make_random_floats(kElems, 505U, 1.5F);
        const std::vector<float> gate_b_clean = make_random_floats(kElems, 606U, 4.0F);
        const std::vector<float> sentinel_host(kElems, -77.25F);

        auto poison_rows = [](std::vector<float> v, std::uint32_t m_live) {
            const float nan_val = std::numeric_limits<float>::quiet_NaN();
            for (std::uint32_t r = m_live; r < kQsaOutGateRows; ++r) {
                for (std::uint32_t c = 0; c < kQsaOutGateCols; ++c) {
                    const std::size_t idx = std::size_t{r} * kQsaOutGateCols + c;
                    v[idx] = ((r + c) % 2U == 0U) ? nan_val : 1e30F;
                }
            }
            return v;
        };

        const TensorSpec live_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        Tensor live_tbl = Tensor::from_vector(std::vector<std::uint32_t>{1U}, live_spec, &dev);
        auto write_live = [&](std::uint32_t m_live) {
            const Tensor src = Tensor::from_vector(std::vector<std::uint32_t>{m_live}, live_spec, &dev);
            ttnn::copy(src, live_tbl);
        };

        // 1. Eager sweep across M_live = 1, 2, 3, 4 (fast_live), 5, 16, 32, 0 (full 32-row), and omitted.
        const Tensor gate_a_dev =
            upload_tile_tensor(dev, gate_a_clean, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32);
        for (const DataType dt : {DataType::FLOAT32, DataType::BFLOAT16}) {
            const Tensor attn_a_dev = upload_tile_tensor(dev, attn_a_clean, kQsaOutGateRows, kQsaOutGateCols, dt);
            const Tensor ref_a_dev = run_2op_reference(dev, attn_a_dev, gate_a_dev);
            const std::vector<float> ref_f32 =
                (dt == DataType::FLOAT32) ? read_row_major_fp32(ref_a_dev) : std::vector<float>{};
            const std::vector<std::uint16_t> ref_bf16 =
                (dt == DataType::BFLOAT16) ? read_row_major_bf16_bits(ref_a_dev) : std::vector<std::uint16_t>{};

            for (const bool out_l1 : {false, true}) {
                const MemoryConfig out_mc = out_l1 ? l1_out_mc : MemoryConfig{};
                Tensor gated_dev = alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, dt, out_mc);
                const Tensor sentinel_dev =
                    upload_tile_tensor(dev, sentinel_host, kQsaOutGateRows, kQsaOutGateCols, dt, out_mc);

                // Sweep M_live = 1, 2, 3, 4 with NaN/sentinel-poisoned padded input rows and non-zero pre-filled
                // output.
                for (const std::uint32_t m : {1U, 2U, 3U, 4U}) {
                    CAPTURE(dt);
                    CAPTURE(out_l1);
                    CAPTURE(m);
                    const Tensor attn_p =
                        upload_tile_tensor(dev, poison_rows(attn_a_clean, m), kQsaOutGateRows, kQsaOutGateCols, dt);
                    const Tensor gate_p = upload_tile_tensor(
                        dev, poison_rows(gate_a_clean, m), kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32);
                    ttnn::copy(sentinel_dev, gated_dev);
                    write_live(m);

                    qsa_out_gate(attn_p, gate_p, gated_dev, {}, live_tbl);

                    const std::size_t live_elems = std::size_t{m} * kQsaOutGateCols;
                    if (dt == DataType::FLOAT32) {
                        const std::vector<float> got = read_row_major_fp32(gated_dev);
                        std::size_t live_diff = 0;
                        std::size_t pad_nonzero = 0;
                        for (std::size_t i = 0; i < live_elems; ++i) {
                            if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(ref_f32[i])) {
                                ++live_diff;
                            }
                        }
                        for (std::size_t i = live_elems; i < kElems; ++i) {
                            if (std::bit_cast<std::uint32_t>(got[i]) != 0U) {
                                ++pad_nonzero;
                            }
                        }
                        CHECK(live_diff == 0);
                        CHECK(pad_nonzero == 0);
                    } else {
                        const std::vector<std::uint16_t> got = read_row_major_bf16_bits(gated_dev);
                        std::size_t live_diff = 0;
                        std::size_t pad_nonzero = 0;
                        for (std::size_t i = 0; i < live_elems; ++i) {
                            if (got[i] != ref_bf16[i]) {
                                ++live_diff;
                            }
                        }
                        for (std::size_t i = live_elems; i < kElems; ++i) {
                            if (got[i] != 0U) {
                                ++pad_nonzero;
                            }
                        }
                        CHECK(live_diff == 0);
                        CHECK(pad_nonzero == 0);
                    }
                }

                // Sweep M_live = 5, 16, 32, 0 (full 32-row path): all 32 rows match bitwise; poisoned padded rows
                // for M_live = 5, 16 cause zero cross-row corruption in live rows [0, M_live).
                for (const std::uint32_t m : {5U, 16U, 32U, 0U}) {
                    CAPTURE(dt);
                    CAPTURE(out_l1);
                    CAPTURE(m);
                    write_live(m);
                    ttnn::copy(sentinel_dev, gated_dev);
                    if (m == 5U || m == 16U) {
                        const Tensor attn_p =
                            upload_tile_tensor(dev, poison_rows(attn_a_clean, m), kQsaOutGateRows, kQsaOutGateCols, dt);
                        const Tensor gate_p = upload_tile_tensor(
                            dev, poison_rows(gate_a_clean, m), kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32);
                        qsa_out_gate(attn_p, gate_p, gated_dev, {}, live_tbl);
                    } else {
                        qsa_out_gate(attn_a_dev, gate_a_dev, gated_dev, {}, live_tbl);
                    }

                    const std::size_t check_elems = (m == 5U || m == 16U) ? (std::size_t{m} * kQsaOutGateCols) : kElems;
                    if (dt == DataType::FLOAT32) {
                        const std::vector<float> got = read_row_major_fp32(gated_dev);
                        std::size_t diff = 0;
                        for (std::size_t i = 0; i < check_elems; ++i) {
                            if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(ref_f32[i])) {
                                ++diff;
                            }
                        }
                        CHECK(diff == 0);
                    } else {
                        const std::vector<std::uint16_t> got = read_row_major_bf16_bits(gated_dev);
                        std::size_t diff = 0;
                        for (std::size_t i = 0; i < check_elems; ++i) {
                            if (got[i] != ref_bf16[i]) {
                                ++diff;
                            }
                        }
                        CHECK(diff == 0);
                    }
                }
            }
        }

        // 2. Metal trace capture + multi-replay updating inputs + live_rows_table (including shrinking M_live),
        //    with zero host re-capture and zero dynamic device allocation.
        const Tensor gate_b_dev =
            upload_tile_tensor(dev, gate_b_clean, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32);
        struct ReplayStep {
            std::uint32_t m_live;
            bool use_b;
        };
        const std::vector<ReplayStep> replay_steps = {
            {4U, false},
            {1U, true},
            {3U, false},
            {16U, true},
            {2U, false},
            {32U, true},
            {1U, false},
        };
        std::vector<Tensor> live_srcs;
        live_srcs.reserve(replay_steps.size());
        for (const auto& st : replay_steps) {
            live_srcs.push_back(Tensor::from_vector(std::vector<std::uint32_t>{st.m_live}, live_spec, &dev));
        }

        for (const DataType dt : {DataType::FLOAT32, DataType::BFLOAT16}) {
            const Tensor attn_a_dev = upload_tile_tensor(dev, attn_a_clean, kQsaOutGateRows, kQsaOutGateCols, dt);
            const Tensor attn_b_dev = upload_tile_tensor(dev, attn_b_clean, kQsaOutGateRows, kQsaOutGateCols, dt);
            const Tensor ref_a_dev = run_2op_reference(dev, attn_a_dev, gate_a_dev);
            const Tensor ref_b_dev = run_2op_reference(dev, attn_b_dev, gate_b_dev);

            const std::vector<float> ref_a_f32 =
                (dt == DataType::FLOAT32) ? read_row_major_fp32(ref_a_dev) : std::vector<float>{};
            const std::vector<float> ref_b_f32 =
                (dt == DataType::FLOAT32) ? read_row_major_fp32(ref_b_dev) : std::vector<float>{};
            const std::vector<std::uint16_t> ref_a_bf16 =
                (dt == DataType::BFLOAT16) ? read_row_major_bf16_bits(ref_a_dev) : std::vector<std::uint16_t>{};
            const std::vector<std::uint16_t> ref_b_bf16 =
                (dt == DataType::BFLOAT16) ? read_row_major_bf16_bits(ref_b_dev) : std::vector<std::uint16_t>{};

            for (const bool out_l1 : {false, true}) {
                CAPTURE(dt);
                CAPTURE(out_l1);
                const MemoryConfig out_mc = out_l1 ? l1_out_mc : MemoryConfig{};
                Tensor tr_attn = upload_tile_tensor(dev, attn_a_clean, kQsaOutGateRows, kQsaOutGateCols, dt);
                Tensor tr_gate =
                    upload_tile_tensor(dev, gate_a_clean, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32);
                Tensor tr_gated = alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, dt, out_mc);

                // Warm up program cache and verify zero dynamic allocation on eager launch.
                write_live(4U);
                qsa_out_gate(tr_attn, tr_gate, tr_gated, {}, live_tbl);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

                ttiom::test::dense::expect_no_allocation(
                    dev, [&]() { qsa_out_gate(tr_attn, tr_gate, tr_gated, {}, live_tbl); });
                const auto eager_peak = ttiom::test::dense::graph_peak(
                    dev, [&]() { qsa_out_gate(tr_attn, tr_gate, tr_gated, {}, live_tbl); });
                CHECK(eager_peak.buffer_allocations == 0);

                // Capture trace once.
                const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
                qsa_out_gate(tr_attn, tr_gate, tr_gated, {}, live_tbl);
                ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

                for (std::size_t idx = 0; idx < replay_steps.size(); ++idx) {
                    const auto [m, use_b] = replay_steps[idx];
                    CAPTURE(idx);
                    CAPTURE(m);
                    CAPTURE(use_b);
                    ttnn::copy(live_srcs[idx], live_tbl);
                    ttnn::copy(use_b ? attn_b_dev : attn_a_dev, tr_attn);
                    ttnn::copy(use_b ? gate_b_dev : gate_a_dev, tr_gate);
                    tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

                    ttiom::test::dense::expect_no_allocation(dev, [&]() {
                        ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);
                    });

                    const std::size_t live_elems = std::size_t{m} * kQsaOutGateCols;
                    if (dt == DataType::FLOAT32) {
                        const auto& ref = use_b ? ref_b_f32 : ref_a_f32;
                        const std::vector<float> got = read_row_major_fp32(tr_gated);
                        std::size_t live_diff = 0;
                        std::size_t pad_nonzero = 0;
                        for (std::size_t i = 0; i < live_elems; ++i) {
                            if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(ref[i])) {
                                ++live_diff;
                            }
                        }
                        if (m <= 4U) {
                            for (std::size_t i = live_elems; i < kElems; ++i) {
                                if (std::bit_cast<std::uint32_t>(got[i]) != 0U) {
                                    ++pad_nonzero;
                                }
                            }
                        }
                        CHECK(live_diff == 0);
                        CHECK(pad_nonzero == 0);
                    } else {
                        const auto& ref = use_b ? ref_b_bf16 : ref_a_bf16;
                        const std::vector<std::uint16_t> got = read_row_major_bf16_bits(tr_gated);
                        std::size_t live_diff = 0;
                        std::size_t pad_nonzero = 0;
                        for (std::size_t i = 0; i < live_elems; ++i) {
                            if (got[i] != ref[i]) {
                                ++live_diff;
                            }
                        }
                        if (m <= 4U) {
                            for (std::size_t i = live_elems; i < kElems; ++i) {
                                if (got[i] != 0U) {
                                    ++pad_nonzero;
                                }
                            }
                        }
                        CHECK(live_diff == 0);
                        CHECK(pad_nonzero == 0);
                    }
                }

                ttnn::operations::trace::release_trace(&dev, tid);
            }
        }
    }

    TEST_CASE("qsa_out_gate negative validation throws invalid_argument naming the bad tensor") {
        auto& dev = ttiom::test::dense::device();
        const DenseStreamDeviceInfo info = dense_stream_device_info(dev);
        const MemoryConfig l1_out_mc = qsa_out_gate_l1_memory_config(info);
        const MemoryConfig l1_inter_mc(TensorMemoryLayout::INTERLEAVED, BufferType::L1);

        const Tensor attn = alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32);
        const Tensor gate = alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32);
        const Tensor gated = alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32);

        auto expect_bad = [](const auto& fn, const char* expected_name) {
            bool threw = false;
            try {
                fn();
            } catch (const std::invalid_argument& e) {
                threw = true;
                CAPTURE(e.what());
                CAPTURE(expected_name);
                CHECK(std::string(e.what()).find(expected_name) != std::string::npos);
            }
            CHECK(threw);
        };

        // Invalid shapes.
        const Tensor bad_rows = alloc_tile_tensor(dev, 64, kQsaOutGateCols, DataType::FLOAT32);
        const Tensor bad_cols = alloc_tile_tensor(dev, kQsaOutGateRows, 2048, DataType::FLOAT32);
        const Tensor bad_batch = ttnn::zeros(
            ttnn::Shape({1, 2, kQsaOutGateRows, kQsaOutGateCols}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        expect_bad([&]() { qsa_out_gate(bad_rows, gate, gated); }, "attn");
        expect_bad([&]() { qsa_out_gate(bad_cols, gate, gated); }, "attn");
        expect_bad([&]() { qsa_out_gate(bad_batch, gate, gated); }, "attn");
        expect_bad([&]() { qsa_out_gate(attn, bad_rows, gated); }, "gate");
        expect_bad([&]() { qsa_out_gate(attn, bad_cols, gated); }, "gate");
        expect_bad([&]() { qsa_out_gate(attn, gate, bad_rows); }, "gated");
        expect_bad([&]() { qsa_out_gate(attn, gate, bad_cols); }, "gated");

        // Non-FLOAT32 gate, unsupported attn dtype, mismatched attn/gated dtype.
        const Tensor bf16_t = alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, DataType::BFLOAT16);
        const Tensor bfp8_t = alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, DataType::BFLOAT8_B);
        expect_bad([&]() { qsa_out_gate(attn, bf16_t, gated); }, "gate");
        expect_bad([&]() { qsa_out_gate(bfp8_t, gate, gated); }, "attn");
        expect_bad([&]() { qsa_out_gate(attn, gate, bf16_t); }, "gated");
        expect_bad([&]() { qsa_out_gate(bf16_t, gate, gated); }, "gated");

        // Unsupported layout (ROW_MAJOR).
        const Tensor rm_t = ttnn::zeros(
            ttnn::Shape({1, 1, kQsaOutGateRows, kQsaOutGateCols}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        expect_bad([&]() { qsa_out_gate(rm_t, gate, gated); }, "attn");
        expect_bad([&]() { qsa_out_gate(attn, rm_t, gated); }, "gate");
        expect_bad([&]() { qsa_out_gate(attn, gate, rm_t); }, "gated");

        // Unsupported memory configs / L1 shard configs.
        const Tensor sharded_in =
            alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32, l1_out_mc);
        const Tensor l1_inter_out =
            alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32, l1_inter_mc);
        const MemoryConfig wrong_l1_shard(
            TensorMemoryLayout::WIDTH_SHARDED,
            BufferType::L1,
            tt::tt_metal::ShardSpec(
                tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {7, 3})),
                {32, 128},
                ShardOrientation::ROW_MAJOR));
        const Tensor wrong_sharded_out =
            alloc_tile_tensor(dev, kQsaOutGateRows, kQsaOutGateCols, DataType::FLOAT32, wrong_l1_shard);
        expect_bad([&]() { qsa_out_gate(sharded_in, gate, gated); }, "attn");
        expect_bad([&]() { qsa_out_gate(attn, sharded_in, gated); }, "gate");
        expect_bad([&]() { qsa_out_gate(attn, gate, l1_inter_out); }, "gated");
        expect_bad([&]() { qsa_out_gate(attn, gate, wrong_sharded_out); }, "gated");

        // Host (non-device / cross-device) tensors.
        const Tensor cpu_t = attn.cpu();
        expect_bad([&]() { qsa_out_gate(cpu_t, gate, gated); }, "attn");
        expect_bad([&]() { qsa_out_gate(attn, cpu_t, gated); }, "gate");
        expect_bad([&]() { qsa_out_gate(attn, gate, cpu_t); }, "gated");

        // Aliasing gated with attn or gate.
        expect_bad([&]() { qsa_out_gate(attn, gate, attn); }, "gated");
        expect_bad([&]() { qsa_out_gate(attn, gate, gate); }, "gated");

        // Invalid live_rows_table contracts.
        const TensorSpec live_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        const Tensor live_cpu = Tensor::from_vector(std::vector<std::uint32_t>{1U}, live_spec);
        const Tensor live_bad_dtype =
            ttnn::zeros(ttnn::Shape({1}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor live_bad_shape = ttnn::zeros(ttnn::Shape({2}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor live_bad_layout =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::UINT32, Layout::TILE, std::ref(dev));
        const Tensor live_l1 =
            ttnn::zeros(ttnn::Shape({1}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), l1_inter_mc);
        expect_bad([&]() { qsa_out_gate(attn, gate, gated, {}, live_cpu); }, "live_rows_table");
        expect_bad([&]() { qsa_out_gate(attn, gate, gated, {}, live_bad_dtype); }, "live_rows_table");
        expect_bad([&]() { qsa_out_gate(attn, gate, gated, {}, live_bad_shape); }, "live_rows_table");
        expect_bad([&]() { qsa_out_gate(attn, gate, gated, {}, live_bad_layout); }, "live_rows_table");
        expect_bad([&]() { qsa_out_gate(attn, gate, gated, {}, live_l1); }, "live_rows_table");
    }
}
