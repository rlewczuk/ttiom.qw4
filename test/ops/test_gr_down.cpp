// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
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
#include <tt-metalium/program_cache.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "dense/compute_config.hpp"
#include "device_fixture.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ops/gr_down/plan.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "q8_reference.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

using namespace ttiom::ops;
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

std::vector<std::byte> make_tagged_tiles(std::size_t num_tiles, std::size_t tile_bytes) {
    std::vector<std::byte> buf(num_tiles * tile_bytes, std::byte{0});
    for (std::size_t t = 0; t < num_tiles; ++t) {
        const auto tag = static_cast<std::uint32_t>(t + 1);
        std::memcpy(buf.data() + t * tile_bytes, &tag, sizeof(tag));
        const auto tail = static_cast<std::uint32_t>(0x5A000000U ^ tag);
        std::memcpy(buf.data() + (t + 1) * tile_bytes - sizeof(tail), &tail, sizeof(tail));
    }
    return buf;
}

std::uint32_t read_tag(const std::vector<std::byte>& buf, std::size_t tile_idx, std::size_t tile_bytes) {
    std::uint32_t tag = 0;
    std::memcpy(&tag, buf.data() + tile_idx * tile_bytes, sizeof(tag));
    return tag;
}

std::uint32_t read_tail(const std::vector<std::byte>& buf, std::size_t tile_idx, std::size_t tile_bytes) {
    std::uint32_t tail = 0;
    std::memcpy(&tail, buf.data() + (tile_idx + 1) * tile_bytes - sizeof(tail), sizeof(tail));
    return tail;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("GR scale strips must match the logical weight format and exact bank grid") {
        using namespace tt::tt_metal;
        const CoreCoord grid{8, 1};
        const auto plan = ttiom::ops::detail::plan_gr_down(
            8192, 288, p150a_device(), GrDownConfig{.weight_format = WeightFormat::Q8Code}, DataType::BFLOAT8_B);
        const MemoryConfig mc(
            TensorMemoryLayout::WIDTH_SHARDED,
            BufferType::DRAM,
            ShardSpec(CoreRangeSet(CoreRange({0, 0}, {7, 0})), {9, 1024}, ShardOrientation::ROW_MAJOR));
        const TensorSpec spec(
            ttnn::Shape({1, 1, 9, 8192}), TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), mc));
        CHECK_NOTHROW(ttiom::ops::detail::validate_gr_down_scales(plan, &spec, grid));
        CHECK_THROWS_AS(ttiom::ops::detail::validate_gr_down_scales(plan, nullptr, grid), std::invalid_argument);
        CHECK_THROWS_AS(
            ttiom::ops::detail::validate_gr_down_scales(plan, &spec, CoreCoord{4, 2}), std::invalid_argument);
        const auto plain = ttiom::ops::detail::plan_gr_down(8192, 288, p150a_device(), {}, DataType::BFLOAT8_B);
        CHECK_THROWS_AS(ttiom::ops::detail::validate_gr_down_scales(plain, &spec, grid), std::invalid_argument);
        const TensorSpec wrong(
            ttnn::Shape({1, 1, 9, 8192}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), mc));
        CHECK_THROWS_AS(ttiom::ops::detail::validate_gr_down_scales(plan, &wrong, grid), std::invalid_argument);
    }

    TEST_CASE("pack_gr_down_inplace and unpack_gr_down_inplace round-trip across nt=9,8 and Bf16/Bfp8B/Bfp4B") {
        constexpr std::uint32_t kt = 256;
        constexpr std::uint32_t banks = 8;
        constexpr std::uint32_t kt_per_bank = kt / banks;

        for (const std::uint32_t nt : {9U, 8U}) {
            for (const std::size_t tile_bytes : {2048U, 1088U, 576U, 64U}) {
                const std::size_t total_tiles = std::size_t{kt} * nt;
                const auto orig = make_tagged_tiles(total_tiles, tile_bytes);
                auto buf = orig;

                // Zero padding past nt: buffer size is exact kt * nt * tile_bytes.
                REQUIRE(buf.size() == total_tiles * tile_bytes);

                pack_gr_down_inplace(buf, tile_bytes, kt, nt, banks);

                // Verify bank-local offset invariants: in [nt, kt] order, bank b owns k in [b*32, (b+1)*32)
                // and for each n in [0, nt), the 32 K-tiles of bank b are contiguous at n * kt + b * 32 + kl.
                for (std::uint32_t b = 0; b < banks; ++b) {
                    for (std::uint32_t n = 0; n < nt; ++n) {
                        for (std::uint32_t kl = 0; kl < kt_per_bank; ++kl) {
                            const std::uint32_t k = b * kt_per_bank + kl;
                            const std::size_t dst = std::size_t{n} * kt + k;
                            const std::uint32_t expected_tag = k * nt + n + 1;
                            CHECK(read_tag(buf, dst, tile_bytes) == expected_tag);
                            CHECK(read_tail(buf, dst, tile_bytes) == (0x5A000000U ^ expected_tag));
                        }
                    }
                }

                unpack_gr_down_inplace(buf, tile_bytes, kt, nt, banks);
                CHECK(buf == orig);
            }
        }
    }

    TEST_CASE("pack_gr_down_inplace rejects invalid dimensions and buffer sizes") {
        std::vector<std::byte> buf(64 * 16);
        CHECK_THROWS_AS(pack_gr_down_inplace(buf, 0, 16, 1, 8), std::invalid_argument);
        CHECK_THROWS_AS(pack_gr_down_inplace(buf, 64, 0, 1, 8), std::invalid_argument);
        CHECK_THROWS_AS(pack_gr_down_inplace(buf, 64, 16, 0, 8), std::invalid_argument);
        CHECK_THROWS_AS(pack_gr_down_inplace(buf, 64, 16, 1, 0), std::invalid_argument);
        CHECK_THROWS_AS(pack_gr_down_inplace(buf, 64, 15, 1, 8), std::invalid_argument);  // kt % banks != 0
        std::vector<std::byte> short_buf(64 * 15);
        CHECK_THROWS_AS(pack_gr_down_inplace(short_buf, 64, 16, 1, 8), std::invalid_argument);
        CHECK_THROWS_AS(unpack_gr_down_inplace(short_buf, 64, 16, 1, 8), std::invalid_argument);
    }

    TEST_CASE("plan_gr_down computes 16-core bank-balanced split-K plan within 268 KiB L1 budget") {
        const auto dev = p150a_device();

        for (const bool emit_inject : {true, false}) {
            const std::uint32_t n = emit_inject ? 288U : 256U;
            GrDownConfig cfg;
            cfg.emit_inject = emit_inject;
            const auto plan = detail::plan_gr_down(8192, n, dev, cfg, DataType::BFLOAT16);

            CHECK(plan.k == 8192);
            CHECK(plan.n == n);
            CHECK(plan.kt == 256);
            CHECK(plan.nt == (emit_inject ? 9U : 8U));
            CHECK(plan.banks == 8);
            CHECK(plan.total_cores == 16);
            CHECK(plan.kt_per_bank == 32);
            CHECK(plan.kt_per_worker == 16);
            CHECK(plan.blk_k == 16);
            CHECK(plan.ring_depth == 4);
            CHECK(plan.cb_bytes <= 268ULL * 1024ULL);
            CHECK(plan.cb_bytes <= dev.l1_available_bytes);
            REQUIRE(plan.cores.size() == 16);
            REQUIRE(plan.reducer_cores.size() == plan.nt);
            REQUIRE(plan.post_cores.size() == 4);

            // Every worker owns a disjoint 16-tile K slice covering [0, 256).
            std::vector<int> k_covered(256, 0);
            for (std::uint32_t cid = 0; cid < 16; ++cid) {
                CHECK(plan.core_bank[cid] == cid / 2);
                CHECK(plan.core_bank_k_start[cid] == (cid % 2) * 16);
                for (std::uint32_t j = 0; j < 16; ++j) {
                    k_covered[plan.core_k_start[cid] + j]++;
                }
            }
            for (int c : k_covered) {
                CHECK(c == 1);
            }

            // Every output tile n in [0, nt) is assigned to exactly one distinct reducer core.
            std::vector<int> r_assigned(plan.nt, 0);
            for (std::uint32_t cid = 0; cid < 16; ++cid) {
                if (plan.core_reduce_n[cid] >= 0) {
                    const auto ni = static_cast<std::uint32_t>(plan.core_reduce_n[cid]);
                    REQUIRE(ni < plan.nt);
                    CHECK(plan.cores[cid] == plan.reducer_cores[ni]);
                    r_assigned[ni]++;
                }
            }
            for (int a : r_assigned) {
                CHECK(a == 1);
            }
        }
    }

    TEST_CASE("plan_gr_down validates arguments, Q8Code hook, and L1 memory configs") {
        const auto dev = p150a_device();

        CHECK_THROWS_AS(detail::plan_gr_down(8190, 288, dev), std::invalid_argument);
        CHECK_THROWS_AS(detail::plan_gr_down(8192, 256, dev, GrDownConfig{.emit_inject = true}), std::invalid_argument);
        CHECK_THROWS_AS(
            detail::plan_gr_down(8192, 288, dev, GrDownConfig{.emit_inject = false}), std::invalid_argument);

        GrDownConfig q8;
        q8.weight_format = WeightFormat::Q8Code;
        CHECK_THROWS_AS(detail::plan_gr_down(8192, 288, dev, q8, DataType::BFLOAT16), std::invalid_argument);
        const auto p_q8 = detail::plan_gr_down(8192, 288, dev, q8, DataType::BFLOAT8_B);
        CHECK(p_q8.weight_format == WeightFormat::Q8Code);
        auto limited = dev;
        limited.l1_available_bytes = 143360U + 2U * (4096U + 1088U) + 64U;
        CHECK(detail::plan_gr_down(8192, 288, limited, q8, DataType::BFLOAT8_B).cb_bytes == limited.l1_available_bytes);
        --limited.l1_available_bytes;
        CHECK_THROWS_AS(detail::plan_gr_down(8192, 288, limited, q8, DataType::BFLOAT8_B), std::invalid_argument);
        limited.l1_available_bytes = 2 * 131072U + 11 * 4096U + 144 * (4096U + 1088U) + 1024U;
        CHECK(
            detail::plan_gr_down(8192, 288, limited, q8, DataType::BFLOAT8_B, 2).cb_bytes ==
            limited.l1_available_bytes);
        --limited.l1_available_bytes;
        CHECK_THROWS_AS(detail::plan_gr_down(8192, 288, limited, q8, DataType::BFLOAT8_B, 2), std::invalid_argument);
        q8.fidelity = tt::tt_metal::MathFidelity::HiFi2;
        CHECK_THROWS_AS(detail::plan_gr_down(8192, 288, dev, q8, DataType::BFLOAT8_B), std::invalid_argument);

        const auto act_mc = gr_down_act_l1_memory_config(dev);
        CHECK(act_mc.buffer_type() == tt::tt_metal::BufferType::L1);
        CHECK(act_mc.memory_layout() == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED);
        REQUIRE(act_mc.shard_spec().has_value());
        CHECK(act_mc.shard_spec()->num_cores() == 8);
        CHECK(act_mc.shard_spec()->shape == std::array<std::uint32_t, 2>{32, 32});

        const auto post_mc = gr_down_post_l1_memory_config(dev);
        CHECK(post_mc.buffer_type() == tt::tt_metal::BufferType::L1);
        CHECK(post_mc.memory_layout() == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED);
        REQUIRE(post_mc.shard_spec().has_value());
        CHECK(post_mc.shard_spec()->num_cores() == 4);
        CHECK(post_mc.shard_spec()->shape == std::array<std::uint32_t, 2>{32, 32});
    }

    TEST_CASE("plan_gr_down multi-row pins full weight slice in L1 and validates m_tiles and L1 budget") {
        const auto dev = p150a_device();

        for (const bool emit_inject : {true, false}) {
            const std::uint32_t n = emit_inject ? 288U : 256U;
            GrDownConfig cfg;
            cfg.emit_inject = emit_inject;
            const auto plan = detail::plan_gr_down(8192, n, dev, cfg, DataType::BFLOAT16, 16);

            CHECK(plan.m_tiles == 16);
            CHECK(plan.kt_per_worker == 16);
            CHECK(plan.blk_k == 16);
            CHECK(plan.cb_bytes <= 600ULL * 1024ULL);
            CHECK(plan.cb_bytes <= dev.l1_available_bytes);
        }

        CHECK_THROWS_AS(detail::plan_gr_down(8192, 288, dev, {}, DataType::BFLOAT16, 0), std::invalid_argument);

        auto tiny_dev = dev;
        tiny_dev.l1_available_bytes = 400ULL * 1024ULL;
        CHECK_THROWS_AS(detail::plan_gr_down(8192, 288, tiny_dev, {}, DataType::BFLOAT16, 2), std::invalid_argument);
    }
}

namespace {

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
using ttnn::Tensor;

std::vector<float> make_random_floats(std::size_t n, std::uint32_t seed, float scale = 0.05F) {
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
    Tensor cur = t;
    if (cur.memory_config().buffer_type() == BufferType::L1) {
        cur = ttnn::to_memory_config(cur, MemoryConfig{});
    }
    Tensor rm = ttnn::to_layout(ttnn::typecast(cur, DataType::FLOAT32), Layout::ROW_MAJOR);
    return rm.to_vector<float>();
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

// Packs an interleaved [K, N] device weight into K-sharded [1, 1, N, K] WIDTH_SHARDED DRAM via pack_gr_down_inplace.
Tensor pack_device_weight_gr_down(
    ttnn::MeshDevice& dev, const Tensor& w_interleaved, std::uint32_t k, std::uint32_t n) {
    const auto info = dense_stream_device_info(dev);
    const std::size_t tile_bytes = detail::dense_stream_tile_bytes(w_interleaved.dtype());
    std::vector<std::byte> raw = extract_raw_tile_bytes(w_interleaved);
    pack_gr_down_inplace(raw, tile_bytes, k / 32U, n / 32U, info.banks);
    const MemoryConfig w_mc = gr_down_weight_memory_config(k, n, w_interleaved.dtype(), dev);
    return upload_raw_tile_bytes(dev, std::move(raw), ttnn::Shape({1, 1, n, k}), w_interleaved.dtype(), w_mc);
}

struct HostGrDownRef {
    std::vector<float> act;   // [m_live, 256]
    std::vector<float> post;  // [m_live, 32] (populated when emit_inject)
};

// Independent host FP64 reference: y = xn @ w_folded; act = SiLU(y[:, 0:256]); post = 2 * sigmoid(y[:, 256:288]).
HostGrDownRef host_gr_down_ref(
    const std::vector<float>& xn,
    const std::vector<float>& w_folded,
    std::uint32_t m_live,
    std::uint32_t k,
    std::uint32_t n,
    bool emit_inject) {
    HostGrDownRef ref;
    ref.act.resize(std::size_t{m_live} * 256U, 0.0F);
    if (emit_inject) {
        ref.post.resize(std::size_t{m_live} * 32U, 0.0F);
    }
    for (std::uint32_t r = 0; r < m_live; ++r) {
        for (std::uint32_t c = 0; c < n; ++c) {
            double acc = 0.0;
            for (std::uint32_t i = 0; i < k; ++i) {
                acc += static_cast<double>(xn[std::size_t{r} * k + i]) *
                       static_cast<double>(w_folded[std::size_t{i} * n + c]);
            }
            const double sig = 1.0 / (1.0 + std::exp(-acc));
            if (c < 256U) {
                ref.act[std::size_t{r} * 256U + c] = static_cast<float>(acc * sig);
            } else if (emit_inject) {
                ref.post[std::size_t{r} * 32U + (c - 256U)] = static_cast<float>(2.0 * sig);
            }
        }
    }
    return ref;
}

double rel_l2_rows(
    const std::vector<float>& got,
    const std::vector<float>& ref,
    std::uint32_t m_live,
    std::uint32_t stride,
    std::uint32_t cols_to_check) {
    double num = 0.0;
    double den = 0.0;
    for (std::uint32_t r = 0; r < m_live; ++r) {
        for (std::uint32_t c = 0; c < cols_to_check; ++c) {
            const std::size_t idx = std::size_t{r} * stride + c;
            const double d = static_cast<double>(got[idx]) - static_cast<double>(ref[idx]);
            num += d * d;
            den += static_cast<double>(ref[idx]) * static_cast<double>(ref[idx]);
        }
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

MemoryConfig make_l1_width_sharded_64c(std::uint32_t k) {
    const CoreRangeSet grid(CoreRange({0, 0}, {7, 7}));
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(grid, {32U, k / 64U}, ShardOrientation::ROW_MAJOR));
}

MemoryConfig make_l1_width_sharded_16c_direct(const DenseStreamDeviceInfo& info, std::uint32_t k) {
    const auto cores = select_cores(info, DenseStreamPlacement::Direct16c, 2);
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(detail::cores_to_range_set(cores), {32U, k / 16U}, ShardOrientation::ROW_MAJOR));
}

struct Q8Pair {
    Tensor code;
    Tensor scales;
    std::vector<std::byte> raw;
};

Q8Pair make_q8_pair(ttnn::MeshDevice& dev, std::uint32_t n, unsigned seed) {
    constexpr unsigned k = 8192;
    std::vector<std::byte> raw(n * 256 * kQ8BlockBytes);
    std::mt19937 rng(seed);
    for (unsigned col = 0; col < std::min(n, 260U); ++col) {
        for (unsigned block = 0; block < 256; ++block) {
            auto* b = raw.data() + (col * 256 + block) * kQ8BlockBytes;
            // Isolate the amplified activation in block zero, with minimum subnormal d.
            const unsigned d = block == 0 ? 1 : ((rng() & 0x83ffU) | 0x1400U);
            b[0] = std::byte(d & 255);
            b[1] = std::byte(d >> 8);
            for (unsigned j = 0; j < 32; ++j) {
                b[j + 2] = std::byte(int(rng() % 255) - 127);
            }
        }
    }
    // A single packing bank yields exactly [nt,kt] without any N padding.
    std::vector<std::byte> code(n / 32 * 256 * kQ8CodeTileBytes);
    std::vector<std::uint16_t> scales(n / 32 * k);
    REQUIRE_FALSE(pack_q8_0_bank_local(raw, k, n, 1, code, std::as_writable_bytes(std::span(scales))).has_value());
    auto mc = gr_down_scale_memory_config(k, n, dev);
    const TensorSpec spec(
        ttnn::Shape({1, 1, n / 32, k}), TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), mc));
    return {
        upload_raw_tile_bytes(
            dev,
            std::move(code),
            ttnn::Shape({1, 1, n, k}),
            DataType::BFLOAT8_B,
            gr_down_weight_memory_config(k, n, DataType::BFLOAT8_B, dev)),
        Tensor(HostBuffer(std::move(scales)), spec).to_device(&dev, mc),
        std::move(raw)};
}

void check_q8(
    const std::vector<std::byte>& raw,
    const std::vector<float>& x,
    unsigned rows,
    const Tensor& act,
    const std::optional<Tensor>& post) {
    const unsigned n = post ? 288 : 256;
    auto ref = ttiom::test::q8::reference_matmul(raw, 8192, n, std::span(x).first(rows * 8192), rows);
    std::vector<float> a, p;
    for (unsigned i = 0; i < rows * n; ++i) {
        double v = ref.y[i] * 0.25;
        if (i % n < 256) {
            a.push_back(v / (1 + std::exp(-v)));
        } else {
            p.push_back(2 / (1 + std::exp(-v)));
        }
    }
    CHECK(rel_l2_rows(read_row_major_fp32(act), a, rows, 256, 256) < 1e-3);
    if (post) {
        auto got = read_row_major_fp32(*post);
        for (unsigned offset = 0; offset < got.size(); offset += rows <= 32 ? 1024 : rows * 32) {
            std::vector<float> replica(got.begin() + offset, got.begin() + offset + rows * 32);
            CHECK(rel_l2_rows(replica, p, rows, 32, 4) < 1e-3);
            CHECK(rel_l2_rows(replica, p, rows, 32, 32) < 1e-3);
        }
    }
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("GR Q8 cache hits refresh paired buffers and trace replay observes new scales and live rows") {
        using namespace ttiom::test::dense;
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const GrDownConfig cfg{.weight_format = WeightFormat::Q8Code};
        for (unsigned rows : {32U, 64U}) {
            const bool decode = rows == 32;
            auto a = make_q8_pair(dev, 288, 300);
            auto b = make_q8_pair(dev, 288, 301);
            const auto ax = make_random_floats(rows * 8192, 302, 0.125F);
            const auto bx = make_random_floats(rows * 8192, 303, 0.25F);
            const auto mc = decode ? make_l1_width_sharded_64c(8192) : MemoryConfig{};
            auto xa = upload_tile_tensor(dev, ax, rows, 8192, DataType::FLOAT32, mc);
            auto xb = upload_tile_tensor(dev, bx, rows, 8192, DataType::FLOAT32, mc);
            auto mk_act = [&] {
                return ttnn::zeros(
                    ttnn::Shape({1, 1, rows, 256}),
                    DataType::FLOAT32,
                    Layout::TILE,
                    std::ref(dev),
                    decode ? gr_down_act_l1_memory_config(info) : MemoryConfig{});
            };
            auto mk_post = [&] {
                return ttnn::zeros(
                    ttnn::Shape({1, 1, decode ? 128U : rows, 32}),
                    DataType::FLOAT32,
                    Layout::TILE,
                    std::ref(dev),
                    decode ? gr_down_post_l1_memory_config(info) : MemoryConfig{});
            };
            auto aa = mk_act(), ba = mk_act(), ap = mk_post(), bp = mk_post();
            const TensorSpec lr_spec(
                ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
            std::optional<Tensor> la, lb;
            if (decode) {
                la = Tensor::from_vector(std::vector<unsigned>{1}, lr_spec, &dev);
                lb = Tensor::from_vector(std::vector<unsigned>{2}, lr_spec, &dev);
            }
            gr_down(xa, a.code, aa, ap, cfg, la, a.scales);
            const auto first = read_row_major_fp32(aa), first_post = read_row_major_fp32(ap);
            const auto entries = dev.get_program_cache().num_entries();
            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            const auto before = alloc_totals(dev);
            gr_down(xb, b.code, ba, bp, cfg, lb, b.scales);
            const auto after = alloc_totals(dev);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
            CHECK(before.dram == after.dram);
            CHECK(before.l1 == after.l1);
            CHECK(entries == dev.get_program_cache().num_entries());
            for (unsigned live : {1U, 2U, 3U, 4U, 32U}) {
                if (!decode && live > 2) {
                    break;
                }
                if (decode) {
                    ttnn::copy_to_device(Tensor::from_vector(std::vector<unsigned>{live}, lr_spec), *lb);
                }
                if (live == 2) {
                    // Change only d at the captured scale address, keeping the code bytes unchanged.
                    ttnn::copy(a.scales, b.scales);
                    for (size_t i = 0; i < b.raw.size(); i += kQ8BlockBytes) {
                        std::copy_n(a.raw.begin() + i, 2, b.raw.begin() + i);
                    }
                }
                const auto count = dev.get_program_cache().num_entries();
                expect_no_allocation(
                    dev, [&] { ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true); });
                CHECK(count == dev.get_program_cache().num_entries());
                check_q8(b.raw, bx, decode ? live : rows, ba, bp);
            }
            ttnn::operations::trace::release_trace(&dev, tid);
            // Inactive rows are unspecified and may contain NaNs. Check that their bits also stayed put.
            CHECK(std::memcmp(first.data(), read_row_major_fp32(aa).data(), first.size() * sizeof(float)) == 0);
            CHECK(
                std::memcmp(first_post.data(), read_row_major_fp32(ap).data(), first_post.size() * sizeof(float)) == 0);
        }
    }

    TEST_CASE("Chunk Step Q8 GR down matches the raw oracle and repeated single tiles") {
        auto& dev = ttiom::test::dense::device();
        for (unsigned n : {256U, 288U}) {
            auto pair = make_q8_pair(dev, n, 103);
            auto x = make_random_floats(64 * 8192, 604, 0.25F);
            auto run = [&](const std::vector<float>& values, unsigned rows) {
                auto in = upload_tile_tensor(dev, values, rows, 8192, DataType::FLOAT32);
                auto act = ttnn::zeros(ttnn::Shape({1, 1, rows, 256}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
                std::optional<Tensor> post;
                if (n == 288) {
                    post = ttnn::zeros(ttnn::Shape({1, 1, rows, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
                }
                gr_down(
                    in,
                    pair.code,
                    act,
                    post,
                    GrDownConfig{.emit_inject = n == 288, .weight_format = WeightFormat::Q8Code},
                    std::nullopt,
                    pair.scales);
                if (rows > 32) {
                    check_q8(pair.raw, values, rows, act, post);
                }
                return HostGrDownRef{
                    read_row_major_fp32(act), post ? read_row_major_fp32(*post) : std::vector<float>{}};
            };
            const auto chunk = run(x, 64);
            for (unsigned i : {0U, 1U}) {
                const auto first = x.begin() + i * 32 * 8192;
                const auto single = run({first, first + 32 * 8192}, 32);
                CHECK(std::equal(single.act.begin(), single.act.end(), chunk.act.begin() + i * 32 * 256));
                if (n == 288) {
                    CHECK(std::equal(single.post.begin(), single.post.end(), chunk.post.begin() + i * 32 * 32));
                }
            }
        }
    }

    TEST_CASE("Q8Code GR down applies original signed d and quarter factor before both epilogues") {
        auto& dev = ttiom::test::dense::device();
        for (unsigned n : {256U, 288U}) {
            const auto pair = make_q8_pair(dev, n, 173);
            auto x = make_random_floats(32 * 8192, 717, 0.25F);
            x[0] = 1048576;
            auto in = upload_tile_tensor(dev, x, 32, 8192, DataType::FLOAT32);
            auto act = ttnn::zeros(ttnn::Shape({1, 1, 32, 256}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            std::optional<Tensor> post;
            if (n == 288) {
                post = ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            }
            GrDownConfig cfg{.emit_inject = n == 288, .weight_format = WeightFormat::Q8Code};
            gr_down(in, pair.code, act, post, cfg, std::nullopt, pair.scales);
            check_q8(pair.raw, x, 32, act, post);
            auto wrong = make_q8_pair(dev, n == 288 ? 256 : 288, 20);
            CHECK_THROWS_AS(gr_down(in, pair.code, act, post, cfg, std::nullopt, wrong.scales), std::invalid_argument);
            cfg.fidelity = MathFidelity::HiFi2;
            CHECK_THROWS_AS(gr_down(in, pair.code, act, post, cfg, std::nullopt, pair.scales), std::invalid_argument);
            cfg.fidelity = MathFidelity::HiFi4;
            cfg.weight_format = WeightFormat::Bfp8B;
            CHECK_THROWS_AS(gr_down(in, pair.code, act, post, cfg, std::nullopt, pair.scales), std::invalid_argument);
            cfg.weight_format.reset();
            CHECK_THROWS_AS(gr_down(in, pair.code, act, post, cfg, std::nullopt, pair.scales), std::invalid_argument);
        }
    }
    TEST_CASE("bf16 HiFi4 emit_inject=true matches FP64 reference and composite chain across DRAM/L1 layouts") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t N = 288;

        const auto xn_vals = make_random_floats(32U * K, 101, 0.25F);
        // Simulate 1/4 pre-folded into weights at load (so raw weight * 0.25).
        auto w_vals = make_random_floats(K * N, 202, 0.1F);
        for (float& v : w_vals) {
            v *= 0.25F;
        }

        const Tensor xn_dram = upload_tile_tensor(dev, xn_vals, 32, K, DataType::FLOAT32);
        const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);
        const auto w_dequant = read_row_major_fp32(w_inter);
        const Tensor w_packed = pack_device_weight_gr_down(dev, w_inter, K, N);

        const auto ref = host_gr_down_ref(xn_vals, w_dequant, 32, K, N, true);

        // Today's composite chain: linear(xn, w_inter) -> slice act + silu, slice inject + 2*sigmoid.
        const Tensor comp_y = ttnn::linear(
            xn_dram,
            w_inter,
            std::nullopt,
            false,
            false,
            MemoryConfig{},
            DataType::FLOAT32,
            std::nullopt,
            std::nullopt,
            ttiom::dense::matmul_config(MathFidelity::HiFi4));
        const Tensor comp_act = ttnn::silu(ttnn::slice(
            comp_y,
            ttsl::SmallVector<std::uint32_t>{0, 0, 0, 0},
            ttsl::SmallVector<std::uint32_t>{1, 1, 32, 256},
            ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1}));
        const Tensor comp_post = ttnn::multiply(
            ttnn::sigmoid(ttnn::slice(
                comp_y,
                ttsl::SmallVector<std::uint32_t>{0, 0, 0, 256},
                ttsl::SmallVector<std::uint32_t>{1, 1, 32, 288},
                ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1})),
            2.0F);
        const auto comp_act_vals = read_row_major_fp32(comp_act);
        const auto comp_post_vals = read_row_major_fp32(comp_post);

        GrDownConfig cfg;
        cfg.emit_inject = true;
        cfg.fidelity = MathFidelity::HiFi4;

        // 1. DRAM xn -> DRAM act_out + DRAM post_out
        {
            Tensor act_out = ttnn::zeros(ttnn::Shape({1, 1, 32, 256}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            Tensor post_out = ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            gr_down(xn_dram, w_packed, act_out, post_out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto got_act = read_row_major_fp32(act_out);
            const auto got_post = read_row_major_fp32(post_out);
            CHECK(rel_l2_rows(got_act, ref.act, 32, 256, 256) < 1e-3);
            CHECK(rel_l2_rows(got_post, ref.post, 32, 32, 4) < 1e-3);
            CHECK(rel_l2_rows(got_act, comp_act_vals, 32, 256, 256) < 1e-3);
            CHECK(rel_l2_rows(got_post, comp_post_vals, 32, 32, 4) < 1e-3);
        }

        // 2. 64c L1 xn -> L1 act_out + 4-core L1-replicated post_out
        {
            const Tensor xn_64c = ttnn::to_memory_config(xn_dram, make_l1_width_sharded_64c(K));
            Tensor act_l1 = ttnn::zeros(
                ttnn::Shape({1, 1, 32, 256}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev),
                gr_down_act_l1_memory_config(info));
            Tensor post_l1 = ttnn::zeros(
                ttnn::Shape({1, 1, 128, 32}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev),
                gr_down_post_l1_memory_config(info));
            gr_down(xn_64c, w_packed, act_l1, post_l1, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto got_act = read_row_major_fp32(act_l1);
            const auto got_post_rep = read_row_major_fp32(post_l1);
            CHECK(rel_l2_rows(got_act, ref.act, 32, 256, 256) < 1e-3);
            REQUIRE(got_post_rep.size() == 128U * 32U);
            // Every replica 0..3 must match reference and be bitwise identical to replica 0.
            for (std::uint32_t rep = 0; rep < 4; ++rep) {
                std::vector<float> slice(
                    got_post_rep.begin() + static_cast<std::ptrdiff_t>(rep * 32U * 32U),
                    got_post_rep.begin() + static_cast<std::ptrdiff_t>((rep + 1) * 32U * 32U));
                CHECK(rel_l2_rows(slice, ref.post, 32, 32, 4) < 1e-3);
                if (rep > 0) {
                    for (std::size_t i = 0; i < 32U * 32U; ++i) {
                        CHECK(slice[i] == got_post_rep[i]);
                    }
                }
            }
        }

        // 3. 16c L1 xn (Direct16c zero-copy) -> L1 act_out + DRAM post_out
        {
            const Tensor xn_16c = ttnn::to_memory_config(xn_dram, make_l1_width_sharded_16c_direct(info, K));
            Tensor act_l1 = ttnn::zeros(
                ttnn::Shape({1, 1, 32, 256}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev),
                gr_down_act_l1_memory_config(info));
            Tensor post_dram = ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            gr_down(xn_16c, w_packed, act_l1, post_dram, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto got_act = read_row_major_fp32(act_l1);
            const auto got_post = read_row_major_fp32(post_dram);
            CHECK(rel_l2_rows(got_act, ref.act, 32, 256, 256) < 1e-3);
            CHECK(rel_l2_rows(got_post, ref.post, 32, 32, 4) < 1e-3);
        }
    }

    TEST_CASE("bf16 HiFi4 emit_inject=false (256 cols) matches FP64 reference") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t N = 256;

        const auto xn_vals = make_random_floats(32U * K, 303, 0.25F);
        auto w_vals = make_random_floats(K * N, 404, 0.1F);
        for (float& v : w_vals) {
            v *= 0.25F;
        }

        const Tensor xn_dram = upload_tile_tensor(dev, xn_vals, 32, K, DataType::FLOAT32);
        const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);
        const auto w_dequant = read_row_major_fp32(w_inter);
        const Tensor w_packed = pack_device_weight_gr_down(dev, w_inter, K, N);

        const auto ref = host_gr_down_ref(xn_vals, w_dequant, 32, K, N, false);

        GrDownConfig cfg;
        cfg.emit_inject = false;
        cfg.fidelity = MathFidelity::HiFi4;

        Tensor act_l1 = ttnn::zeros(
            ttnn::Shape({1, 1, 32, 256}),
            DataType::FLOAT32,
            Layout::TILE,
            std::ref(dev),
            gr_down_act_l1_memory_config(info));
        gr_down(xn_dram, w_packed, act_l1, std::nullopt, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

        const auto got_act = read_row_major_fp32(act_l1);
        CHECK(rel_l2_rows(got_act, ref.act, 32, 256, 256) < 1e-3);
    }

    TEST_CASE("format: bfp8_b (HiFi4/HiFi2) and bfp4_b (LoFi) match FP64 dequantized reference") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t N = 288;

        // Unit-RMS xn (matching gr_write_norm output) and 1/4-folded weights.
        const auto xn_vals = make_random_floats(32U * K, 505, 1.0F);
        auto w_vals = make_random_floats(K * N, 606, 0.1F);
        for (float& v : w_vals) {
            v *= 0.25F;
        }
        const Tensor xn_64c = ttnn::to_memory_config(
            upload_tile_tensor(dev, xn_vals, 32, K, DataType::FLOAT32), make_l1_width_sharded_64c(K));

        struct FormatCase {
            DataType dt;
            WeightFormat fmt;
            MathFidelity fid;
            double act_fp64_tol;
            double post_fp64_tol;
        };
        const std::vector<FormatCase> cases = {
            {DataType::BFLOAT8_B, WeightFormat::Bfp8B, MathFidelity::HiFi4, 5e-3, 5e-3},
            // HiFi2 truncates srcA (7-bit BFP8_B) to 5 bits; on zero-mean SiLU outputs both gr_down and
            // ttnn::linear(HiFi2)+silu have ~7.2e-3 rel_l2 vs FP64 while agreeing with each other to <1e-6.
            {DataType::BFLOAT8_B, WeightFormat::Bfp8B, MathFidelity::HiFi2, 8e-3, 6e-3},
            {DataType::BFLOAT4_B, WeightFormat::Bfp4B, MathFidelity::LoFi, 3.5e-2, 3.5e-2},
        };

        for (const auto& tc : cases) {
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, tc.dt);
            const auto w_dequant = read_row_major_fp32(w_inter);
            const Tensor w_packed = pack_device_weight_gr_down(dev, w_inter, K, N);
            const auto ref = host_gr_down_ref(xn_vals, w_dequant, 32, K, N, true);

            GrDownConfig cfg;
            cfg.emit_inject = true;
            cfg.fidelity = tc.fid;
            cfg.weight_format = tc.fmt;

            Tensor act_l1 = ttnn::zeros(
                ttnn::Shape({1, 1, 32, 256}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev),
                gr_down_act_l1_memory_config(info));
            Tensor post_dram = ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));

            gr_down(xn_64c, w_packed, act_l1, post_dram, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto got_act = read_row_major_fp32(act_l1);
            const auto got_post = read_row_major_fp32(post_dram);
            CHECK(rel_l2_rows(got_act, ref.act, 32, 256, 256) < tc.act_fp64_tol);
            CHECK(rel_l2_rows(got_post, ref.post, 32, 32, 4) < tc.post_fp64_tol);

            if (tc.fid == MathFidelity::HiFi2) {
                const Tensor comp_y = ttnn::linear(
                    upload_tile_tensor(dev, xn_vals, 32, K, DataType::FLOAT32),
                    w_inter,
                    std::nullopt,
                    false,
                    false,
                    MemoryConfig{},
                    DataType::FLOAT32,
                    std::nullopt,
                    std::nullopt,
                    ttiom::dense::matmul_config(MathFidelity::HiFi2));
                const Tensor comp_act = ttnn::silu(ttnn::slice(
                    comp_y,
                    ttsl::SmallVector<std::uint32_t>{0, 0, 0, 0},
                    ttsl::SmallVector<std::uint32_t>{1, 1, 32, 256},
                    ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1}));
                const auto comp_act_vals = read_row_major_fp32(comp_act);
                CHECK(rel_l2_rows(got_act, comp_act_vals, 32, 256, 256) < 1e-3);
            }
        }
    }

    TEST_CASE("Q8Code GR down rejects half-height and transposed code tiles with matching scales") {
        auto& dev = ttiom::test::dense::device();
        constexpr unsigned k = 8192;
        constexpr unsigned n = 288;
        const auto xn = ttnn::zeros(ttnn::Shape({1, 1, 32, k}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const auto act = ttnn::zeros(ttnn::Shape({1, 1, 32, 256}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const auto post = ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const auto scale_mc = gr_down_scale_memory_config(k, n, dev);
        const TensorSpec scale_spec(
            ttnn::Shape({1, 1, n / 32, k}), TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), scale_mc));
        const auto scales =
            Tensor(HostBuffer(std::vector<std::uint16_t>(n / 32 * k)), scale_spec).to_device(&dev, scale_mc);
        const auto code_mc = gr_down_weight_memory_config(k, n, DataType::BFLOAT8_B, dev);
        const GrDownConfig cfg{.weight_format = WeightFormat::Q8Code};
        using tt::tt_metal::Tile;
        for (const auto& tile : {Tile({16, 32}), Tile({32, 32}, true)}) {
            CAPTURE(tile.get_height());
            const TensorSpec code_spec(
                ttnn::Shape({1, 1, n, k}), TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE, tile), code_mc));
            std::vector<std::uint32_t> zeros(code_spec.compute_packed_buffer_size_bytes() / sizeof(std::uint32_t));
            const auto code = Tensor(HostBuffer(std::move(zeros)), code_spec).to_device(&dev, code_mc);
            CHECK_THROWS_AS(gr_down(xn, code, act, post, cfg, std::nullopt, scales), std::invalid_argument);
        }
    }

    TEST_CASE("negative: gr_down validates shapes, dtypes, memory configs, post_out, and Q8Code") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t N = 288;

        const Tensor xn_ok = ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor w_ok = ttnn::zeros(
            ttnn::Shape({1, 1, N, K}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            gr_down_weight_memory_config(K, N, DataType::BFLOAT16, dev));
        const Tensor act_ok = ttnn::zeros(ttnn::Shape({1, 1, 32, 256}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor post_ok = ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));

        // Missing post_out when emit_inject=true
        CHECK_THROWS_AS(
            gr_down(xn_ok, w_ok, act_ok, std::nullopt, GrDownConfig{.emit_inject = true}), std::invalid_argument);
        // Unexpected post_out when emit_inject=false
        const Tensor w_256 = ttnn::zeros(
            ttnn::Shape({1, 1, 256, K}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            gr_down_weight_memory_config(K, 256, DataType::BFLOAT16, dev));
        CHECK_THROWS_AS(
            gr_down(xn_ok, w_256, act_ok, post_ok, GrDownConfig{.emit_inject = false}), std::invalid_argument);

        // Bad xn shape / dtype
        const Tensor xn_bad_k =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 4096}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(gr_down(xn_bad_k, w_ok, act_ok, post_ok), std::invalid_argument);
        const Tensor xn_bf16 = ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(gr_down(xn_bf16, w_ok, act_ok, post_ok), std::invalid_argument);

        // Bad output dtypes
        const Tensor act_bf16 =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 256}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(gr_down(xn_ok, w_ok, act_bf16, post_ok), std::invalid_argument);
        const Tensor post_bf16 =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(gr_down(xn_ok, w_ok, act_ok, post_bf16), std::invalid_argument);

        // Unsharded weight memory config
        const Tensor w_inter = ttnn::zeros(ttnn::Shape({1, 1, N, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(gr_down(xn_ok, w_inter, act_ok, post_ok), std::invalid_argument);

        // WeightFormat mismatch with dtype
        CHECK_THROWS_AS(
            gr_down(xn_ok, w_ok, act_ok, post_ok, GrDownConfig{.weight_format = WeightFormat::Bfp8B}),
            std::invalid_argument);

        // Q8Code without scales and with scales
        const Tensor w_bfp8 = ttnn::zeros(
            ttnn::Shape({1, 1, N, K}),
            DataType::BFLOAT8_B,
            Layout::TILE,
            std::ref(dev),
            gr_down_weight_memory_config(K, N, DataType::BFLOAT8_B, dev));
        GrDownConfig q8_cfg;
        q8_cfg.weight_format = WeightFormat::Q8Code;
        CHECK_THROWS_AS(gr_down(xn_ok, w_bfp8, act_ok, post_ok, q8_cfg), std::invalid_argument);
        const Tensor scales = ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(gr_down(xn_ok, w_bfp8, act_ok, post_ok, q8_cfg, std::nullopt, scales), std::invalid_argument);

        // Bad live_rows_table dtype / shape
        const Tensor lr_fp32 = ttnn::zeros(ttnn::Shape({1}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        CHECK_THROWS_AS(gr_down(xn_ok, w_ok, act_ok, post_ok, {}, lr_fp32), std::invalid_argument);
        const Tensor lr_two = ttnn::zeros(ttnn::Shape({2}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        CHECK_THROWS_AS(gr_down(xn_ok, w_ok, act_ok, post_ok, {}, lr_two), std::invalid_argument);

        // Bad L1 post_out shape (needs [1,1,128,32], not [1,1,32,32])
        const Tensor post_bad_l1 = ttnn::zeros(
            ttnn::Shape({1, 1, 32, 32}),
            DataType::FLOAT32,
            Layout::TILE,
            std::ref(dev),
            gr_down_post_l1_memory_config(info));
        CHECK_THROWS_AS(gr_down(xn_ok, w_ok, act_ok, post_bad_l1), std::invalid_argument);
    }

    TEST_CASE("live_rows and trace: dynamic live_rows_table updates active rows across trace replays") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t N = 288;

        const auto xn_vals = make_random_floats(32U * K, 707, 1.0F);
        auto w_vals = make_random_floats(K * N, 808, 0.1F);
        for (float& v : w_vals) {
            v *= 0.25F;
        }

        const Tensor xn_dram = upload_tile_tensor(dev, xn_vals, 32, K, DataType::FLOAT32);
        const Tensor xn_64c = ttnn::to_memory_config(xn_dram, make_l1_width_sharded_64c(K));
        const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);
        const auto w_dequant = read_row_major_fp32(w_inter);
        const Tensor w_packed = pack_device_weight_gr_down(dev, w_inter, K, N);
        const auto ref = host_gr_down_ref(xn_vals, w_dequant, 32, K, N, true);

        const TensorSpec lr_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        Tensor live_rows = Tensor::from_vector(std::vector<std::uint32_t>{1U}, lr_spec, &dev);

        GrDownConfig cfg;
        cfg.emit_inject = true;
        cfg.fidelity = MathFidelity::HiFi4;

        // Test both DRAM xn (with DRAM outputs) and 64c L1 xn (with L1 outputs) in a single captured trace each.
        for (const bool use_l1 : {false, true}) {
            const Tensor& xn_in = use_l1 ? xn_64c : xn_dram;
            Tensor act_out =
                use_l1 ? ttnn::zeros(
                             ttnn::Shape({1, 1, 32, 256}),
                             DataType::FLOAT32,
                             Layout::TILE,
                             std::ref(dev),
                             gr_down_act_l1_memory_config(info))
                       : ttnn::zeros(ttnn::Shape({1, 1, 32, 256}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            Tensor post_out =
                use_l1 ? ttnn::zeros(
                             ttnn::Shape({1, 1, 128, 32}),
                             DataType::FLOAT32,
                             Layout::TILE,
                             std::ref(dev),
                             gr_down_post_l1_memory_config(info))
                       : ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));

            // Warmup compile before trace capture.
            gr_down(xn_in, w_packed, act_out, post_out, cfg, live_rows);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            gr_down(xn_in, w_packed, act_out, post_out, cfg, live_rows);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

            for (const std::uint32_t m_live : {1U, 2U, 3U, 4U, 5U, 16U, 32U}) {
                const Tensor lr_host = Tensor::from_vector(std::vector<std::uint32_t>{m_live}, lr_spec);
                ttnn::copy_to_device(lr_host, live_rows);
                ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);

                const auto got_act = read_row_major_fp32(act_out);
                const auto got_post = read_row_major_fp32(post_out);
                CHECK(rel_l2_rows(got_act, ref.act, m_live, 256, 256) < 1e-3);
                CHECK(rel_l2_rows(got_post, ref.post, m_live, 32, 4) < 1e-3);
            }

            ttnn::operations::trace::release_trace(&dev, tid);
        }
    }

    TEST_CASE("multi-row: R=64 and R=512 bitwise equal to R/32 single-row calls across formats and zero alloc") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 8192;

        auto bitwise_equal_f32 = [](const std::vector<float>& a, const std::vector<float>& b) {
            if (a.size() != b.size()) {
                return false;
            }
            return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };

        struct MultiRowCase {
            std::uint32_t R;
            bool emit_inject;
            DataType w_dt;
            WeightFormat w_fmt;
            MathFidelity fid;
            std::uint32_t seed;
        };
        const std::vector<MultiRowCase> cases = {
            {64, true, DataType::BFLOAT16, WeightFormat::Bf16, MathFidelity::HiFi4, 1101},
            {64, false, DataType::BFLOAT16, WeightFormat::Bf16, MathFidelity::HiFi4, 1102},
            {512, true, DataType::BFLOAT16, WeightFormat::Bf16, MathFidelity::HiFi4, 1103},
            {512, false, DataType::BFLOAT16, WeightFormat::Bf16, MathFidelity::HiFi4, 1104},
            {64, true, DataType::BFLOAT8_B, WeightFormat::Bfp8B, MathFidelity::HiFi4, 1105},
            {64, true, DataType::BFLOAT4_B, WeightFormat::Bfp4B, MathFidelity::LoFi, 1106},
        };

        for (const auto& tc : cases) {
            CAPTURE(tc.R);
            CAPTURE(tc.emit_inject);
            const std::uint32_t N = tc.emit_inject ? 288U : 256U;
            const std::uint32_t m_tiles = tc.R / 32U;

            const auto xn_vals = make_random_floats(std::size_t{tc.R} * K, tc.seed, 0.25F);
            auto w_vals = make_random_floats(std::size_t{K} * N, tc.seed + 50U, 0.1F);
            for (float& v : w_vals) {
                v *= 0.25F;
            }

            const Tensor xn_all = upload_tile_tensor(dev, xn_vals, tc.R, K, DataType::FLOAT32);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, tc.w_dt);
            const Tensor w_packed = pack_device_weight_gr_down(dev, w_inter, K, N);

            GrDownConfig cfg{
                .emit_inject = tc.emit_inject,
                .fidelity = tc.fid,
                .weight_format = tc.w_fmt,
            };

            // Reference: m_tiles independent R=32 calls.
            std::vector<float> ref_act;
            ref_act.reserve(std::size_t{tc.R} * 256U);
            std::vector<float> ref_post;
            if (tc.emit_inject) {
                ref_post.reserve(std::size_t{tc.R} * 32U);
            }
            Tensor act_32 = ttnn::zeros(ttnn::Shape({1, 1, 32, 256}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            std::optional<Tensor> post_32;
            if (tc.emit_inject) {
                post_32 = ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            }
            for (std::uint32_t m = 0; m < m_tiles; ++m) {
                const std::vector<float> xn_slice(
                    xn_vals.begin() + static_cast<std::ptrdiff_t>(std::size_t{m} * 32U * K),
                    xn_vals.begin() + static_cast<std::ptrdiff_t>(std::size_t{m + 1} * 32U * K));
                const Tensor xn_32 = upload_tile_tensor(dev, xn_slice, 32, K, DataType::FLOAT32);
                gr_down(xn_32, w_packed, act_32, post_32, cfg);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                const auto a = read_row_major_fp32(act_32);
                ref_act.insert(ref_act.end(), a.begin(), a.end());
                if (tc.emit_inject) {
                    const auto p = read_row_major_fp32(*post_32);
                    ref_post.insert(ref_post.end(), p.begin(), p.end());
                }
            }

            // Single multi-row call.
            Tensor act_out =
                ttnn::zeros(ttnn::Shape({1, 1, tc.R, 256}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            std::optional<Tensor> post_out;
            if (tc.emit_inject) {
                post_out = ttnn::zeros(ttnn::Shape({1, 1, tc.R, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            }
            gr_down(xn_all, w_packed, act_out, post_out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto got_act = read_row_major_fp32(act_out);
            CHECK(bitwise_equal_f32(got_act, ref_act));
            if (tc.emit_inject) {
                const auto got_post = read_row_major_fp32(*post_out);
                CHECK(bitwise_equal_f32(got_post, ref_post));
            }

            // Back-to-back call with zero dynamic allocation (verifies sem_ack reset and program cache hit).
            if (tc.R == 512 && tc.emit_inject && tc.w_dt == DataType::BFLOAT16) {
                ttiom::test::dense::expect_no_allocation(
                    dev, [&] { gr_down(xn_all, w_packed, act_out, post_out, cfg); });
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                CHECK(bitwise_equal_f32(read_row_major_fp32(act_out), ref_act));
                CHECK(bitwise_equal_f32(read_row_major_fp32(*post_out), ref_post));
            }
        }
    }

    TEST_CASE("multi-row negative: rejects L1-sharded I/O, live_rows_table, and mismatched shapes") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t N = 288;

        const Tensor xn_64 = ttnn::zeros(ttnn::Shape({1, 1, 64, K}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor w_ok = ttnn::zeros(
            ttnn::Shape({1, 1, N, K}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            gr_down_weight_memory_config(K, N, DataType::BFLOAT16, dev));
        const Tensor act_64 = ttnn::zeros(ttnn::Shape({1, 1, 64, 256}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor post_64 = ttnn::zeros(ttnn::Shape({1, 1, 64, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));

        // Mismatched row counts between xn, act_out, post_out.
        const Tensor act_32 = ttnn::zeros(ttnn::Shape({1, 1, 32, 256}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor post_32 = ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(gr_down(xn_64, w_ok, act_32, post_64), std::invalid_argument);
        CHECK_THROWS_AS(gr_down(xn_64, w_ok, act_64, post_32), std::invalid_argument);

        // live_rows_table rejected for R > 32.
        const TensorSpec lr_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        const Tensor live_rows = Tensor::from_vector(std::vector<std::uint32_t>{1U}, lr_spec, &dev);
        CHECK_THROWS_AS(gr_down(xn_64, w_ok, act_64, post_64, {}, live_rows), std::invalid_argument);

        // L1-sharded outputs rejected for R > 32.
        const Tensor act_l1 = ttnn::zeros(
            ttnn::Shape({1, 1, 32, 256}),
            DataType::FLOAT32,
            Layout::TILE,
            std::ref(dev),
            gr_down_act_l1_memory_config(info));
        CHECK_THROWS_AS(gr_down(xn_64, w_ok, act_l1, post_64), std::invalid_argument);
        const Tensor post_l1 = ttnn::zeros(
            ttnn::Shape({1, 1, 128, 32}),
            DataType::FLOAT32,
            Layout::TILE,
            std::ref(dev),
            gr_down_post_l1_memory_config(info));
        CHECK_THROWS_AS(gr_down(xn_64, w_ok, act_64, post_l1), std::invalid_argument);
    }
}
