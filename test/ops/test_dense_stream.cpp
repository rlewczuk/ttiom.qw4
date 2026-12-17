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
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/compute_config.hpp"
#include "device_fixture.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ttiom/ops/dense_stream.hpp"

using namespace ttiom::ops;
using tt::tt_metal::CoreCoord;
using ttnn::DataType;

namespace {

// Representative Blackhole P150a 11x10 compute grid and 8 DRAM-optimal NOC_0 workers on 8 distinct rows.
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

std::vector<std::byte> make_tagged_tiles(std::size_t num_tiles, std::size_t tile_bytes) {
    std::vector<std::byte> buf(num_tiles * tile_bytes, std::byte{0});
    for (std::size_t t = 0; t < num_tiles; ++t) {
        const auto tag = static_cast<std::uint32_t>(t + 1);
        std::memcpy(buf.data() + t * tile_bytes, &tag, sizeof(tag));
        const auto tail = static_cast<std::uint32_t>(0xA5000000U ^ tag);
        std::memcpy(buf.data() + (t + 1) * tile_bytes - sizeof(tail), &tail, sizeof(tail));
    }
    return buf;
}

std::uint32_t read_tag(const std::vector<std::byte>& buf, std::size_t tile_idx, std::size_t tile_bytes) {
    std::uint32_t tag = 0;
    std::memcpy(&tag, buf.data() + tile_idx * tile_bytes, sizeof(tag));
    return tag;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("select_cores Direct16c places 2 cores/bank on 8 distinct rows") {
        const auto dev = p150a_device();
        const auto cores = select_cores(dev, DenseStreamPlacement::Direct16c, 2);
        REQUIRE(cores.size() == 16);

        std::set<std::pair<std::size_t, std::size_t>> uniq;
        std::set<std::size_t> rows;
        for (std::size_t i = 0; i < cores.size(); ++i) {
            CHECK(cores[i].x < dev.grid_x);
            CHECK(cores[i].y < dev.grid_y);
            uniq.emplace(cores[i].x, cores[i].y);
            rows.insert(cores[i].y);
            // Each bank's 2 cores stay on that bank's optimal worker row.
            const std::size_t b = i / 2;
            CHECK(cores[i].y == dev.optimal_dram_workers[b].y);
        }
        CHECK(uniq.size() == 16);
        CHECK(rows.size() == 8);
    }

    TEST_CASE("select_cores Spread10 covers all 10 rows and uses West/East edges") {
        const auto dev = p150a_device();
        const auto cores = select_cores(dev, DenseStreamPlacement::Spread10, 3);
        REQUIRE(cores.size() == 24);

        std::set<std::pair<std::size_t, std::size_t>> uniq;
        std::set<std::size_t> rows;
        std::size_t west_or_east = 0;
        for (const auto& c : cores) {
            CHECK(c.x < dev.grid_x);
            CHECK(c.y < dev.grid_y);
            uniq.emplace(c.x, c.y);
            rows.insert(c.y);
            if (c.x == 0 || c.x == dev.grid_x - 1) {
                ++west_or_east;
            }
        }
        CHECK(uniq.size() == 24);
        CHECK(rows.size() == dev.grid_y);  // all 10 rows covered
        CHECK(west_or_east >= 16);         // majority on West/East edges, never a compact 8x8 rectangle
    }

    TEST_CASE("plan_dense_stream computes valid L1 CB budget and balanced non-multiple-of-8 nt") {
        const auto dev = p150a_device();

        // GDN in_proj_qkv: 2048 x 8192 (kt=64, nt=256)
        const auto p_qkv =
            plan_dense_stream(2048, 8192, dev, {}, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        CHECK(p_qkv.kt == 64);
        CHECK(p_qkv.nt == 256);
        CHECK(p_qkv.nt_per_bank == 32);
        CHECK(p_qkv.total_cores == 16);
        CHECK(p_qkv.blk_k > 0);
        CHECK(p_qkv.kt % p_qkv.blk_k == 0);
        CHECK(p_qkv.ring_depth >= 3);
        CHECK(p_qkv.ring_depth <= 6);
        CHECK(p_qkv.cb_bytes <= dev.l1_available_bytes);

        // GR down_inject: 8192 x 288 (kt=256, nt=9, non-multiple-of-8!)
        DenseStreamConfig cfg_gr;
        cfg_gr.fidelity = tt::tt_metal::MathFidelity::HiFi4;
        const auto p_gr =
            plan_dense_stream(8192, 288, dev, cfg_gr, DataType::FLOAT32, DataType::BFLOAT16, DataType::FLOAT32);
        CHECK(p_gr.kt == 256);
        CHECK(p_gr.nt == 9);
        CHECK(p_gr.nt_per_bank == 2);
        CHECK(p_gr.n_padded == 16 * 32);
        CHECK(p_gr.cb_bytes <= dev.l1_available_bytes);
        // Every output tile 0..8 is owned by exactly one core; padded slots are never assigned.
        std::vector<int> owned(9, 0);
        for (std::size_t c = 0; c < p_gr.total_cores; ++c) {
            for (std::uint32_t n = p_gr.core_n_start[c]; n < p_gr.core_n_end[c]; ++n) {
                const std::uint32_t g = p_gr.core_out_tile_base[c] + n;
                REQUIRE(g < 9);
                owned[g]++;
            }
        }
        for (int cnt : owned) {
            CHECK(cnt == 1);
        }
    }

    TEST_CASE("plan_dense_stream validates arguments and Q8Code extension point") {
        const auto dev = p150a_device();
        CHECK_THROWS_AS(plan_dense_stream(2040, 8192, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_dense_stream(2048, 8190, dev), std::invalid_argument);

        DenseStreamConfig bad_m;
        bad_m.m_live = 0;
        CHECK_THROWS_AS(plan_dense_stream(2048, 4096, dev, bad_m), std::invalid_argument);
        bad_m.m_live = 33;
        CHECK_THROWS_AS(plan_dense_stream(2048, 4096, dev, bad_m), std::invalid_argument);

        // Q8Code validates geometry in planner (same 1088 B tile footprint as bfp8_b)
        DenseStreamConfig q8_cfg;
        q8_cfg.weight_format = WeightFormat::Q8Code;
        const auto p_q8 =
            plan_dense_stream(2048, 4096, dev, q8_cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16);
        CHECK(p_q8.weight_format == WeightFormat::Q8Code);
        CHECK(p_q8.cb_bytes <= dev.l1_available_bytes);

        // Adversarial large group_k_tiles must not overflow uint32_t multiplication to 0 before modulo.
        DenseStreamConfig rot_overflow;
        rot_overflow.layout = DenseStreamLayout::RotatingBank;
        rot_overflow.group_k_tiles = 0x20000000U;  // 8 * 0x20000000 == 2^32 (0 in uint32_t)
        CHECK_THROWS_AS(plan_dense_stream(1024, 512, dev, rot_overflow), std::invalid_argument);
        std::vector<std::byte> dummy(64);
        CHECK_THROWS_AS(pack_rotating_bank_inplace(dummy, 64, 32, 16, 8, 0x20000000U, 1), std::invalid_argument);
    }

    TEST_CASE("pack_bank_local_nmajor_inplace round-trip and exact bank/offset mapping") {
        constexpr std::size_t tile_bytes = 64;
        constexpr std::uint32_t kt = 8;
        constexpr std::uint32_t nt = 16;
        constexpr std::uint32_t banks = 8;

        const auto orig = make_tagged_tiles(std::size_t{kt} * nt, tile_bytes);
        auto buf = orig;
        pack_bank_local_nmajor_inplace(buf, tile_bytes, kt, nt, banks);

        // Verify exact mapping: bank b, n_local in [0, 2), k in [0, 8)
        // sits at logical [nt_per_bank=2, banks*kt=64] index: n_local * (banks*kt) + b * kt + k.
        for (std::uint32_t b = 0; b < banks; ++b) {
            for (std::uint32_t nl = 0; nl < 2; ++nl) {
                const std::uint32_t n = b * 2 + nl;
                for (std::uint32_t k = 0; k < kt; ++k) {
                    const std::size_t dst = std::size_t{nl} * (banks * kt) + std::size_t{b} * kt + k;
                    const std::uint32_t expected_tag = k * nt + n + 1;
                    CHECK(read_tag(buf, dst, tile_bytes) == expected_tag);
                }
            }
        }

        unpack_bank_local_nmajor_inplace(buf, tile_bytes, kt, nt, banks);
        CHECK(buf == orig);
    }

    TEST_CASE("pack_bank_local_nmajor_inplace handles non-multiple-of-8 nt=9") {
        constexpr std::size_t tile_bytes = 64;
        constexpr std::uint32_t kt = 4;
        constexpr std::uint32_t nt = 9;
        constexpr std::uint32_t banks = 8;
        constexpr std::uint32_t nt_per_bank = 2;
        constexpr std::size_t total_tiles = std::size_t{kt} * banks * nt_per_bank;

        auto orig = make_tagged_tiles(std::size_t{kt} * nt, tile_bytes);
        orig.resize(total_tiles * tile_bytes, std::byte{0});
        auto buf = orig;
        pack_bank_local_nmajor_inplace(buf, tile_bytes, kt, nt, banks);

        // Bank 0 gets global n=0,1; banks 1..7 get global n=2..8 at n_local=0 and zero at n_local=1.
        for (std::uint32_t k = 0; k < kt; ++k) {
            CHECK(read_tag(buf, 0 * (banks * kt) + 0 * kt + k, tile_bytes) == k * nt + 0 + 1);
            CHECK(read_tag(buf, 1 * (banks * kt) + 0 * kt + k, tile_bytes) == k * nt + 1 + 1);
            for (std::uint32_t b = 1; b < banks; ++b) {
                const std::uint32_t n = 2 + (b - 1);
                CHECK(read_tag(buf, 0 * (banks * kt) + b * kt + k, tile_bytes) == k * nt + n + 1);
                CHECK(read_tag(buf, 1 * (banks * kt) + b * kt + k, tile_bytes) == 0);
            }
        }

        unpack_bank_local_nmajor_inplace(buf, tile_bytes, kt, nt, banks);
        CHECK(buf == orig);
    }

    TEST_CASE("pack_rotating_bank_inplace round-trip and exact bank-rotating mapping") {
        constexpr std::size_t tile_bytes = 64;
        constexpr std::uint32_t kt = 32;
        constexpr std::uint32_t nt = 14;  // last worker has 2 cols when cols_per_worker=4
        constexpr std::uint32_t banks = 8;
        constexpr std::uint32_t group_k = 4;
        constexpr std::uint32_t cols_per_worker = 4;

        const auto orig = make_tagged_tiles(std::size_t{kt} * nt, tile_bytes);
        auto buf = orig;
        pack_rotating_bank_inplace(buf, tile_bytes, kt, nt, banks, group_k, cols_per_worker);

        const std::uint32_t workers = (nt + cols_per_worker - 1) / cols_per_worker;
        const std::uint32_t pages_per_worker_per_bank = (kt / banks) * cols_per_worker;
        for (std::uint32_t w = 0; w < workers; ++w) {
            const std::uint32_t valid_cols = std::min(cols_per_worker, nt - w * cols_per_worker);
            for (std::uint32_t g = 0; g < kt / group_k; ++g) {
                const std::uint32_t bank = (w + g) % banks;
                const std::uint32_t bank_page = w * pages_per_worker_per_bank + (g / banks) * group_k * valid_cols;
                for (std::uint32_t h = 0; h < group_k; ++h) {
                    for (std::uint32_t c = 0; c < valid_cols; ++c) {
                        const std::size_t dst = bank + banks * (bank_page + h * valid_cols + c);
                        const std::uint32_t k = g * group_k + h;
                        const std::uint32_t n = w * cols_per_worker + c;
                        CHECK(read_tag(buf, dst, tile_bytes) == k * nt + n + 1);
                    }
                }
            }
        }

        unpack_rotating_bank_inplace(buf, tile_bytes, kt, nt, banks, group_k, cols_per_worker);
        CHECK(buf == orig);
    }
}

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::HostBuffer;
using tt::tt_metal::Layout;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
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

std::vector<float> read_row_major_fp32(const Tensor& t) {
    Tensor rm = ttnn::to_layout(ttnn::typecast(t, DataType::FLOAT32), Layout::ROW_MAJOR);
    return rm.to_vector<float>();
}

// Extracts raw tile bytes from a device TILE tensor in any dtype (bf16, bfp8_b, bfp4_b).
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

// Uploads raw tile bytes into a device TILE tensor with the given logical shape, dtype, and memory config.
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
    // BFLOAT8_B and BFLOAT4_B store packed uint32_t words.
    std::vector<std::uint32_t> typed(raw_bytes.size() / sizeof(std::uint32_t));
    std::memcpy(typed.data(), raw_bytes.data(), raw_bytes.size());
    return Tensor(HostBuffer(std::move(typed)), spec).to_device(&dev, mc);
}

// Packs an interleaved [K, N] device weight into BankLocalNMajor WIDTH_SHARDED DRAM using the in-place packer.
Tensor pack_device_weight_nmajor(ttnn::MeshDevice& dev, const Tensor& w_interleaved, const DenseStreamPlan& plan) {
    const std::size_t tile_bytes = detail::dense_stream_tile_bytes(w_interleaved.dtype());
    std::vector<std::byte> raw = extract_raw_tile_bytes(w_interleaved);
    const std::size_t target_tiles = std::size_t{plan.kt} * plan.banks * plan.nt_per_bank;
    raw.resize(target_tiles * tile_bytes, std::byte{0});
    pack_bank_local_nmajor_inplace(raw, tile_bytes, plan.kt, plan.nt, plan.banks);
    const MemoryConfig w_mc = weight_memory_config(plan, dev);
    const ttnn::Shape packed_shape({1, 1, plan.nt_per_bank * 32U, plan.banks * plan.k});
    return upload_raw_tile_bytes(dev, std::move(raw), packed_shape, w_interleaved.dtype(), w_mc);
}

// Independent host FP64 matmul reference on rows [0, m_live).
std::vector<float> host_matmul_ref(
    const std::vector<float>& x, const std::vector<float>& w, std::uint32_t m_live, std::uint32_t k, std::uint32_t n) {
    std::vector<float> y(std::size_t{m_live} * n, 0.0F);
    for (std::uint32_t r = 0; r < m_live; ++r) {
        for (std::uint32_t c = 0; c < n; ++c) {
            double acc = 0.0;
            for (std::uint32_t i = 0; i < k; ++i) {
                acc += static_cast<double>(x[std::size_t{r} * k + i]) * static_cast<double>(w[std::size_t{i} * n + c]);
            }
            y[std::size_t{r} * n + c] = static_cast<float>(acc);
        }
    }
    return y;
}

double rel_l2_rows(
    const std::vector<float>& got, const std::vector<float>& ref, std::uint32_t m_live, std::uint32_t n) {
    double num = 0.0;
    double den = 0.0;
    for (std::uint32_t r = 0; r < m_live; ++r) {
        for (std::uint32_t c = 0; c < n; ++c) {
            const std::size_t idx = std::size_t{r} * n + c;
            const double d = static_cast<double>(got[idx]) - static_cast<double>(ref[idx]);
            num += d * d;
            den += static_cast<double>(ref[idx]) * static_cast<double>(ref[idx]);
        }
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("nmajor BF16 HiFi4 matches ttnn::matmul across M_live=1..4") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t N = 512;

        const auto x_vals = make_random_floats(32 * K, 101);
        const auto w_vals = make_random_floats(K * N, 202);
        const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

        DenseStreamConfig cfg;
        cfg.layout = DenseStreamLayout::BankLocalNMajor;
        cfg.placement = DenseStreamPlacement::Direct16c;
        cfg.fidelity = MathFidelity::HiFi4;

        const auto plan =
            plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);

        const Tensor ref_out = ttnn::linear(
            x,
            w_inter,
            std::nullopt,
            false,
            false,
            MemoryConfig{},
            DataType::BFLOAT16,
            std::nullopt,
            std::nullopt,
            ttiom::dense::matmul_config(MathFidelity::HiFi4));
        const auto ref_vals = read_row_major_fp32(ref_out);

        for (const std::uint32_t m_live : {1U, 2U, 3U, 4U}) {
            cfg.m_live = m_live;
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            dense_stream(x, w_packed, out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto got_vals = read_row_major_fp32(out);
            const double err = rel_l2_rows(got_vals, ref_vals, m_live, N);
            CHECK(err < 1e-3);
        }
    }

    TEST_CASE("nmajor bfp8_b and bfp4_b across HiFi4/HiFi2/LoFi match host FP64 dequantized reference") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t N = 512;

        const auto x_vals = make_random_floats(32 * K, 303);
        const auto w_vals = make_random_floats(K * N, 404);
        const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
        const auto x_deq = read_row_major_fp32(x);

        struct FormatCase {
            DataType w_dt;
            MathFidelity fid;
            double max_rel_l2;
        };
        const std::vector<FormatCase> cases = {
            {DataType::BFLOAT8_B, MathFidelity::HiFi4, 5e-3},
            {DataType::BFLOAT8_B, MathFidelity::HiFi2, 6e-3},
            {DataType::BFLOAT8_B, MathFidelity::LoFi, 3e-2},  // 5-bit srcB mantissa in LoFi (~2^-5)
            {DataType::BFLOAT4_B, MathFidelity::HiFi4, 1e-2},
            {DataType::BFLOAT4_B, MathFidelity::LoFi, 3.5e-2},
        };

        for (const auto& tc : cases) {
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, tc.w_dt);
            const auto w_deq = read_row_major_fp32(w_inter);
            const auto ref = host_matmul_ref(x_deq, w_deq, 4, K, N);

            DenseStreamConfig cfg;
            cfg.layout = DenseStreamLayout::BankLocalNMajor;
            cfg.placement = DenseStreamPlacement::Direct16c;
            cfg.fidelity = tc.fid;
            cfg.m_live = 4;

            const auto plan = plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, tc.w_dt, DataType::BFLOAT16);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));

            dense_stream(x, w_packed, out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto got = read_row_major_fp32(out);
            const double err = rel_l2_rows(got, ref, 4, N);
            CHECK(err < tc.max_rel_l2);
        }
    }

    TEST_CASE("nmajor L1-sharded zero-copy I/O, FP32 I/O, non-multiple-of-8 nt=9, and Spread10") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        // 1. L1-sharded zero-copy x and out on Direct16c (K=512, N=512).
        {
            constexpr std::uint32_t K = 512;
            constexpr std::uint32_t N = 512;
            const auto x_vals = make_random_floats(32 * K, 505);
            const auto w_vals = make_random_floats(K * N, 606);
            const Tensor x_inter = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

            DenseStreamConfig cfg;
            cfg.m_live = 1;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);

            // Replicate x across the 16 worker cores in L1 HEIGHT_SHARDED.
            std::vector<float> x_rep;
            x_rep.reserve(plan.total_cores * 32 * K);
            for (std::uint32_t c = 0; c < plan.total_cores; ++c) {
                x_rep.insert(x_rep.end(), x_vals.begin(), x_vals.end());
            }
            const Tensor x_sharded = upload_tile_tensor(
                dev, x_rep, plan.total_cores * 32, K, DataType::BFLOAT16, input_l1_memory_config(plan));
            Tensor out_sharded = ttnn::zeros(
                ttnn::Shape({1, 1, 32, N}),
                DataType::BFLOAT16,
                Layout::TILE,
                std::ref(dev),
                output_l1_memory_config(plan));

            dense_stream(x_sharded, w_packed, out_sharded, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const Tensor out_inter = ttnn::to_memory_config(out_sharded, MemoryConfig{});
            const auto got = read_row_major_fp32(out_inter);
            const auto ref = host_matmul_ref(read_row_major_fp32(x_inter), read_row_major_fp32(w_inter), 1, K, N);
            CHECK(rel_l2_rows(got, ref, 1, N) < 3e-3);  // BF16 output quantization floor (~2^-8 / sqrt(3))
        }

        // 2. Non-multiple-of-8 nt=9 (K=256, N=288), FP32 x and out, Spread10 placement.
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 288;  // nt = 9
            const auto x_vals = make_random_floats(32 * K, 707);
            const auto w_vals = make_random_floats(K * N, 808);
            const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::FLOAT32);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

            DenseStreamConfig cfg;
            cfg.placement = DenseStreamPlacement::Spread10;
            cfg.m_live = 2;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::FLOAT32, DataType::BFLOAT16, DataType::FLOAT32);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));

            dense_stream(x, w_packed, out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto got = read_row_major_fp32(out);
            const auto ref = host_matmul_ref(read_row_major_fp32(x), read_row_major_fp32(w_inter), 2, K, N);
            CHECK(rel_l2_rows(got, ref, 2, N) < 1e-3);
        }
    }

    TEST_CASE("nmajor short-job fresh-L1, repeated program-cache calls, trace replay, and M>32 fallback") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        // Short job K=128 (kt=4), fresh L1 first call + repeated calls + trace capture/replay.
        constexpr std::uint32_t K = 128;
        constexpr std::uint32_t N = 256;
        const auto x_vals = make_random_floats(32 * K, 909);
        const auto w_vals = make_random_floats(K * N, 1010);
        const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT8_B);

        DenseStreamConfig cfg;
        cfg.m_live = 1;
        cfg.use_trid_ring = true;  // planner must safely disable TRID on short job (chunks_per_n < ring_depth)
        const auto plan =
            plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16);
        CHECK_FALSE(plan.use_trid_ring);
        const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
        Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));

        const auto ref = host_matmul_ref(read_row_major_fp32(x), read_row_major_fp32(w_inter), 1, K, N);

        // First call (compile + execute).
        dense_stream(x, w_packed, out, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(rel_l2_rows(read_row_major_fp32(out), ref, 1, N) < 6e-3);

        // Second call (program cache hit) into a new output buffer.
        Tensor out2 = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        dense_stream(x, w_packed, out2, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(rel_l2_rows(read_row_major_fp32(out2), ref, 1, N) < 6e-3);

        // Trace capture + replay.
        Tensor out_tr = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        dense_stream(x, w_packed, out_tr, cfg);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
        ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
        ttnn::operations::trace::release_trace(&dev, tid);
        CHECK(rel_l2_rows(read_row_major_fp32(out_tr), ref, 1, N) < 6e-3);

        // Prefill M=64 (>32): succeeds on unpacked INTERLEAVED weight, throws on packed WIDTH_SHARDED weight.
        const auto x64_vals = make_random_floats(64 * K, 1111);
        const Tensor x64 = upload_tile_tensor(dev, x64_vals, 64, K, DataType::BFLOAT16);
        Tensor out64 = ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(dense_stream(x64, w_packed, out64, cfg), std::invalid_argument);

        dense_stream(x64, w_inter, out64, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const auto ref64 = host_matmul_ref(read_row_major_fp32(x64), read_row_major_fp32(w_inter), 64, K, N);
        CHECK(rel_l2_rows(read_row_major_fp32(out64), ref64, 64, N) < 6e-3);
    }

    TEST_CASE("nmajor active TRID-ring accuracy matches host reference") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        // K=512 (kt=16), blk_k=4, ring_depth=4 -> chunks_per_n=4 >= ring_depth -> TRID-ring active.
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t N = 512;
        const auto x_vals = make_random_floats(32 * K, 1616);
        const auto w_vals = make_random_floats(K * N, 1717);
        const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

        DenseStreamConfig cfg;
        cfg.layout = DenseStreamLayout::BankLocalNMajor;
        cfg.placement = DenseStreamPlacement::Direct16c;
        cfg.fidelity = MathFidelity::HiFi4;
        cfg.m_live = 2;
        cfg.blk_k = 4;
        cfg.ring_depth = 4;
        cfg.use_trid_ring = true;

        const auto plan =
            plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        REQUIRE(plan.use_trid_ring);
        REQUIRE(plan.chunks_per_n == 4);

        const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
        Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        dense_stream(x, w_packed, out, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

        const auto ref = host_matmul_ref(read_row_major_fp32(x), read_row_major_fp32(w_inter), 2, K, N);
        CHECK(rel_l2_rows(read_row_major_fp32(out), ref, 2, N) < 3e-3);

        // Repeat call (program cache hit) into a fresh output buffer.
        Tensor out2 = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        dense_stream(x, w_packed, out2, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(rel_l2_rows(read_row_major_fp32(out2), ref, 2, N) < 3e-3);
    }

    TEST_CASE("rotating bank layout (DST-only and FP32-partial paths) and Q8Code extension contract") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        auto pack_device_weight_rotating = [&](const Tensor& w_inter, const DenseStreamPlan& plan) -> Tensor {
            const std::size_t tile_bytes = detail::dense_stream_tile_bytes(w_inter.dtype());
            std::vector<std::byte> raw = extract_raw_tile_bytes(w_inter);
            pack_rotating_bank_inplace(
                raw, tile_bytes, plan.kt, plan.nt, plan.banks, plan.group_k_tiles, plan.cols_per_worker);
            return upload_raw_tile_bytes(
                dev, std::move(raw), w_inter.logical_shape(), w_inter.dtype(), weight_memory_config(plan, dev));
        };

        // 1. Small RotatingBank (K=1024, N=512 -> kt=32, nt=16, 16 cores -> cols_per_worker=1, USE_PART=0).
        {
            constexpr std::uint32_t K = 1024;
            constexpr std::uint32_t N = 512;
            const auto x_vals = make_random_floats(32 * K, 1212);
            const auto w_vals = make_random_floats(K * N, 1313);
            const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

            DenseStreamConfig cfg;
            cfg.layout = DenseStreamLayout::RotatingBank;
            cfg.placement = DenseStreamPlacement::Direct16c;
            cfg.fidelity = MathFidelity::HiFi4;
            cfg.m_live = 2;

            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
            CHECK(plan.cols_per_worker == 1);
            const Tensor w_rot = pack_device_weight_rotating(w_inter, plan);
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));

            dense_stream(x, w_rot, out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto ref = host_matmul_ref(read_row_major_fp32(x), read_row_major_fp32(w_inter), 2, K, N);
            CHECK(rel_l2_rows(read_row_major_fp32(out), ref, 2, N) < 3e-3);

            // Second call (program cache hit).
            Tensor out2 = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            dense_stream(x, w_rot, out2, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            CHECK(rel_l2_rows(read_row_major_fp32(out2), ref, 2, N) < 3e-3);
        }

        // 2. Wide RotatingBank (K=1024, N=4096 -> kt=32, nt=128, 16 cores -> cols_per_worker=8, USE_PART=1) in bfp8_b.
        {
            constexpr std::uint32_t K = 1024;
            constexpr std::uint32_t N = 4096;
            const auto x_vals = make_random_floats(32 * K, 1414);
            const auto w_vals = make_random_floats(K * N, 1515);
            const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT8_B);

            DenseStreamConfig cfg;
            cfg.layout = DenseStreamLayout::RotatingBank;
            cfg.placement = DenseStreamPlacement::Direct16c;
            cfg.fidelity = MathFidelity::HiFi2;
            cfg.m_live = 1;

            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16);
            CHECK(plan.cols_per_worker == 8);
            const Tensor w_rot = pack_device_weight_rotating(w_inter, plan);
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));

            dense_stream(x, w_rot, out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto ref = host_matmul_ref(read_row_major_fp32(x), read_row_major_fp32(w_inter), 1, K, N);
            CHECK(rel_l2_rows(read_row_major_fp32(out), ref, 1, N) < 6e-3);

            // Q8Code extension contract: validates geometry, rejects missing scales and deferred decode cleanly.
            DenseStreamConfig q8_cfg = cfg;
            q8_cfg.weight_format = WeightFormat::Q8Code;
            CHECK_THROWS_AS(dense_stream(x, w_rot, out, q8_cfg, std::nullopt), std::invalid_argument);
            CHECK_THROWS_AS(dense_stream(x, w_rot, out, q8_cfg, x), std::invalid_argument);
        }
    }

    TEST_CASE("dense_stream rejects invalid ranks, shapes, and sharded memory configs") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t N = 512;

        DenseStreamConfig d16_cfg;
        d16_cfg.layout = DenseStreamLayout::BankLocalNMajor;
        d16_cfg.placement = DenseStreamPlacement::Direct16c;
        d16_cfg.m_live = 1;
        const auto d16_plan =
            plan_dense_stream(K, N, info, d16_cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);

        DenseStreamConfig sp10_cfg = d16_cfg;
        sp10_cfg.placement = DenseStreamPlacement::Spread10;
        const auto sp10_plan =
            plan_dense_stream(K, N, info, sp10_cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);

        const Tensor x = ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor w_ok = ttnn::zeros(
            ttnn::Shape({1, 1, d16_plan.nt_per_bank * 32U, d16_plan.banks * K}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            weight_memory_config(d16_plan, dev));

        // 1. Rank < 2 rejected.
        const Tensor x_1d = ttnn::zeros(ttnn::Shape({K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(dense_stream(x_1d, w_ok, out, d16_cfg), std::invalid_argument);

        // 2. Non-unit leading batch dim rejected.
        const Tensor x_b2 = ttnn::zeros(ttnn::Shape({2, 1, 32, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(dense_stream(x_b2, w_ok, out, d16_cfg), std::invalid_argument);

        // 3. Mismatched out_shape[-2] (64 vs 32) rejected.
        const Tensor out_64 = ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(dense_stream(x, w_ok, out_64, d16_cfg), std::invalid_argument);

        // 4. Mismatched BankLocalNMajor weight shape / shard spec rejected (e.g. packed for N=256 passed for N=512).
        const auto small_plan =
            plan_dense_stream(K, 256, info, d16_cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        const Tensor w_wrong_n = ttnn::zeros(
            ttnn::Shape({1, 1, small_plan.nt_per_bank * 32U, small_plan.banks * K}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            weight_memory_config(small_plan, dev));
        CHECK_THROWS_AS(dense_stream(x, w_wrong_n, out, d16_cfg), std::invalid_argument);

        // 5. Mismatched RotatingBank weight shape rejected.
        DenseStreamConfig rot_cfg;
        rot_cfg.layout = DenseStreamLayout::RotatingBank;
        const Tensor x_rot =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 1024}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor w_rot_wrong =
            ttnn::zeros(ttnn::Shape({1, 1, 1024, 256}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(dense_stream(x_rot, w_rot_wrong, out, rot_cfg), std::invalid_argument);

        // 6. Mismatched x L1 shard grid (Spread10 tensor passed to Direct16c config) rejected.
        const Tensor x_sp10 = ttnn::zeros(
            ttnn::Shape({1, 1, sp10_plan.total_cores * 32U, K}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            input_l1_memory_config(sp10_plan));
        CHECK_THROWS_AS(dense_stream(x_sp10, w_ok, out, d16_cfg), std::invalid_argument);

        // 7. Unsupported sharded layout on x (L1 WIDTH_SHARDED) and out (L1 HEIGHT_SHARDED) rejected.
        const Tensor x_wsharded = ttnn::zeros(
            ttnn::Shape({1, 1, 32, K}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            output_l1_memory_config(d16_plan));
        CHECK_THROWS_AS(dense_stream(x_wsharded, w_ok, out, d16_cfg), std::invalid_argument);

        const Tensor out_hsharded = ttnn::zeros(
            ttnn::Shape({1, 1, d16_plan.total_cores * 32U, N}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            input_l1_memory_config(d16_plan));
        CHECK_THROWS_AS(dense_stream(x, w_ok, out_hsharded, d16_cfg), std::invalid_argument);

        // 8. Mismatched out L1 shard grid (Spread10 config with Direct16c output shard) rejected.
        const Tensor out_d16 = ttnn::zeros(
            ttnn::Shape({1, 1, 32, N}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            output_l1_memory_config(d16_plan));
        CHECK_THROWS_AS(dense_stream(x, w_ok, out_d16, sp10_cfg), std::invalid_argument);
    }
}
