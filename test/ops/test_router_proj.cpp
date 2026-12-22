// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/softmax/softmax.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/compute_config.hpp"
#include "dense/routing.hpp"
#include "dense/tilize.hpp"
#include "device_fixture.hpp"
#include "model/golden.hpp"
#include "ops/dense_stream/plan.hpp"
#include "test_paths.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/router_proj.hpp"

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

DenseStreamDeviceInfo four_bank_device() {
    DenseStreamDeviceInfo info;
    info.banks = 4;
    info.grid_x = 8;
    info.grid_y = 8;
    info.l1_available_bytes = 1200ULL << 10;
    info.optimal_dram_workers = {{0, 0}, {0, 2}, {7, 1}, {7, 3}};
    return info;
}

DenseStreamDeviceInfo two_bank_device() {
    DenseStreamDeviceInfo info;
    info.banks = 2;
    info.grid_x = 8;
    info.grid_y = 8;
    info.l1_available_bytes = 1200ULL << 10;
    info.optimal_dram_workers = {{0, 0}, {7, 3}};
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

std::uint32_t read_tail(const std::vector<std::byte>& buf, std::size_t tile_idx, std::size_t tile_bytes) {
    std::uint32_t tail = 0;
    std::memcpy(&tail, buf.data() + (tile_idx + 1) * tile_bytes - sizeof(tail), sizeof(tail));
    return tail;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_router_proj computes dynamic K-sharded Direct16c plans across device geometries") {
        for (const auto& [name, dev, exp_cpb, exp_cores] :
             std::vector<std::tuple<const char*, DenseStreamDeviceInfo, std::uint32_t, std::uint32_t>>{
                 {"p150a-8bank", p150a_device(), 2U, 16U},
                 {"4bank-8x8", four_bank_device(), 4U, 16U},
                 {"2bank-8x8", two_bank_device(), 8U, 16U},
             }) {
            CAPTURE(name);
            for (const DataType w_dt : {DataType::BFLOAT16, DataType::BFLOAT8_B}) {
                const RouterProjConfig cfg{.fidelity = tt::tt_metal::MathFidelity::HiFi4, .m_live = 1};
                const RouterProjPlan plan = plan_router_proj(kRouterProjK, kRouterProjN, dev, cfg, w_dt);

                CHECK(plan.k == kRouterProjK);
                CHECK(plan.n == kRouterProjN);
                CHECK(plan.kt == 64U);
                CHECK(plan.nt == 9U);
                CHECK(plan.banks == dev.banks);
                CHECK(plan.cores_per_bank == exp_cpb);
                CHECK(plan.total_cores == exp_cores);
                CHECK(plan.kt_per_bank == plan.kt / dev.banks);
                CHECK(plan.kt_per_worker == plan.kt / exp_cores);
                CHECK(plan.sbw == 3U);
                CHECK(plan.ns == 3U);
                CHECK(plan.ring_depth >= 1U);
                CHECK(plan.ring_depth <= plan.ns);
                CHECK(plan.cb_bytes > 0U);
                CHECK(plan.cb_bytes <= dev.l1_available_bytes);
                REQUIRE(plan.cores.size() == exp_cores);
                REQUIRE(plan.reducer_cores.size() == 9U);
                REQUIRE(plan.core_reduce_n.size() == exp_cores);

                std::set<std::pair<std::size_t, std::size_t>> uniq;
                for (const auto& c : plan.cores) {
                    CHECK(c.x < dev.grid_x);
                    CHECK(c.y < dev.grid_y);
                    CHECK(uniq.emplace(c.x, c.y).second);
                }

                std::vector<int> k_covered(plan.kt, 0);
                for (std::uint32_t cid = 0; cid < plan.total_cores; ++cid) {
                    CHECK(plan.core_bank[cid] == cid / plan.cores_per_bank);
                    CHECK(plan.core_bank_idx[cid] == cid % plan.cores_per_bank);
                    CHECK(plan.core_bank_tile_base[cid] == plan.core_bank_idx[cid] * plan.nt * plan.kt_per_worker);
                    for (std::uint32_t j = 0; j < plan.kt_per_worker; ++j) {
                        k_covered[plan.core_k_start[cid] + j]++;
                    }
                }
                for (int cnt : k_covered) {
                    CHECK(cnt == 1);
                }

                for (std::uint32_t cid = 0; cid < plan.total_cores; ++cid) {
                    if (cid < 9U) {
                        CHECK(plan.core_reduce_n[cid] == static_cast<std::int32_t>(cid));
                        CHECK(plan.reducer_cores[cid] == plan.cores[cid]);
                    } else {
                        CHECK(plan.core_reduce_n[cid] == -1);
                    }
                }
            }
        }
    }

    TEST_CASE("pack_router_proj_weight_inplace and unpack_router_proj_weight_inplace round-trip bitwise") {
        for (const auto& dev : {p150a_device(), four_bank_device()}) {
            for (const DataType w_dt : {DataType::BFLOAT16, DataType::BFLOAT8_B}) {
                const RouterProjPlan plan = plan_router_proj(kRouterProjK, kRouterProjN, dev, {}, w_dt);
                const std::size_t tile_bytes = detail::dense_stream_tile_bytes(w_dt);
                const std::size_t total_tiles = std::size_t{plan.kt} * plan.nt;
                const auto orig = make_tagged_tiles(total_tiles, tile_bytes);
                auto buf = orig;

                REQUIRE(buf.size() == total_tiles * tile_bytes);
                pack_router_proj_weight_inplace(buf, tile_bytes, plan);

                for (std::uint32_t cid = 0; cid < plan.total_cores; ++cid) {
                    const std::uint32_t b = plan.core_bank[cid];
                    const std::uint32_t base_t = plan.core_bank_tile_base[cid];
                    for (std::uint32_t n = 0; n < plan.nt; ++n) {
                        for (std::uint32_t j = 0; j < plan.kt_per_worker; ++j) {
                            const std::uint32_t t = base_t + n * plan.kt_per_worker + j;
                            const std::uint32_t r_sh = t / plan.kt_per_bank;
                            const std::uint32_t c_sh = t % plan.kt_per_bank;
                            const std::size_t dst = std::size_t{r_sh} * plan.kt + b * plan.kt_per_bank + c_sh;
                            const std::uint32_t k = plan.core_k_start[cid] + j;
                            const std::uint32_t expected_tag = k * plan.nt + n + 1U;
                            CHECK(read_tag(buf, dst, tile_bytes) == expected_tag);
                            CHECK(read_tail(buf, dst, tile_bytes) == (0xA5000000U ^ expected_tag));
                        }
                    }
                }

                unpack_router_proj_weight_inplace(buf, tile_bytes, plan);
                CHECK(buf == orig);
            }
        }
    }

    TEST_CASE("plan_router_proj and packers reject invalid arguments with std::invalid_argument") {
        const auto dev = p150a_device();

        CHECK_THROWS_AS(plan_router_proj(0, 288, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_router_proj(2047, 288, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_router_proj(256, 288, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_router_proj(2048, 256, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_router_proj(2048, 320, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_router_proj(2048, 0, dev), std::invalid_argument);

        CHECK_THROWS_AS(plan_router_proj(2048, 288, dev, {}, DataType::BFLOAT4_B), std::invalid_argument);
        CHECK_THROWS_AS(plan_router_proj(2048, 288, dev, {}, DataType::FLOAT32), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_router_proj(
                2048, 288, dev, RouterProjConfig{.weight_format = WeightFormat::Bfp4B}, DataType::BFLOAT4_B),
            std::invalid_argument);
        CHECK_THROWS_AS(
            plan_router_proj(
                2048, 288, dev, RouterProjConfig{.weight_format = WeightFormat::Q8Code}, DataType::BFLOAT8_B),
            std::invalid_argument);
        CHECK_THROWS_AS(
            plan_router_proj(
                2048, 288, dev, RouterProjConfig{.weight_format = WeightFormat::Bfp8B}, DataType::BFLOAT16),
            std::invalid_argument);

        CHECK_THROWS_AS(
            plan_router_proj(2048, 288, dev, {}, DataType::BFLOAT16, DataType::BFLOAT16), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_router_proj(2048, 288, dev, {}, DataType::BFLOAT8_B, DataType::BFLOAT8_B), std::invalid_argument);

        CHECK_THROWS_AS(plan_router_proj(2048, 288, dev, RouterProjConfig{.m_live = 0}), std::invalid_argument);
        CHECK_THROWS_AS(plan_router_proj(2048, 288, dev, RouterProjConfig{.m_live = 33}), std::invalid_argument);

        auto tiny_l1 = dev;
        tiny_l1.l1_available_bytes = 16ULL << 10;
        CHECK_THROWS_AS(plan_router_proj(2048, 288, tiny_l1), std::invalid_argument);

        auto bad_banks = dev;
        bad_banks.banks = 0;
        bad_banks.optimal_dram_workers.clear();
        CHECK_THROWS_AS(plan_router_proj(2048, 288, bad_banks), std::invalid_argument);

        const RouterProjPlan plan = plan_router_proj(2048, 288, dev);
        std::vector<std::byte> short_buf(64 * 9 * 2048 - 1);
        CHECK_THROWS_AS(pack_router_proj_weight_inplace(short_buf, 2048, plan), std::invalid_argument);
        CHECK_THROWS_AS(unpack_router_proj_weight_inplace(short_buf, 2048, plan), std::invalid_argument);
        std::vector<std::byte> ok_buf(64 * 9 * 2048);
        CHECK_THROWS_AS(pack_router_proj_weight_inplace(ok_buf, 0, plan), std::invalid_argument);
        RouterProjPlan bad_plan;
        CHECK_THROWS_AS(pack_router_proj_weight_inplace(ok_buf, 2048, bad_plan), std::invalid_argument);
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

std::vector<float> make_random_bf16_rounded(std::size_t n, std::uint32_t seed, float stddev) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, stddev);
    std::vector<float> v(n);
    for (float& x : v) {
        x = static_cast<float>(bfloat16(dist(rng)));
    }
    return v;
}

std::vector<float> make_merged_router_weight_host(std::uint32_t seed, float stddev = 0.05F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, stddev);
    std::vector<float> w(std::size_t{kRouterProjK} * kRouterProjN, 0.0F);
    for (std::uint32_t k = 0U; k < kRouterProjK; ++k) {
        for (std::uint32_t c = 0U; c <= kRouterProjExperts; ++c) {
            w[std::size_t{k} * kRouterProjN + c] = static_cast<float>(bfloat16(dist(rng)));
        }
    }
    return w;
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

Tensor make_dirty_fp32_out(ttnn::MeshDevice& dev, std::uint32_t rows, std::uint32_t cols, float fill_val = -77.25F) {
    std::vector<float> vals(std::size_t{rows} * cols, fill_val);
    return upload_tile_tensor(dev, vals, rows, cols, DataType::FLOAT32);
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

Tensor pack_device_weight_router_proj(ttnn::MeshDevice& dev, const Tensor& w_interleaved) {
    const auto info = dense_stream_device_info(dev);
    const RouterProjPlan plan = plan_router_proj(kRouterProjK, kRouterProjN, info, {}, w_interleaved.dtype());
    const std::size_t tile_bytes = detail::dense_stream_tile_bytes(w_interleaved.dtype());
    std::vector<std::byte> raw = extract_raw_tile_bytes(w_interleaved);
    pack_router_proj_weight_inplace(raw, tile_bytes, plan);
    const MemoryConfig w_mc = router_proj_weight_memory_config(plan, dev);
    return upload_raw_tile_bytes(
        dev, std::move(raw), ttnn::Shape({1, 1, kRouterProjN, kRouterProjK}), w_interleaved.dtype(), w_mc);
}

struct HostRouterRef {
    std::vector<float> logits;       // [m_live, 256]
    std::vector<float> probs;        // [m_live, 256]
    std::vector<float> shared_gate;  // [m_live]
};

HostRouterRef host_router_proj_fp64(const std::vector<float>& x, const std::vector<float>& w, std::uint32_t m_live) {
    HostRouterRef ref;
    ref.logits.resize(std::size_t{m_live} * kRouterProjExperts, 0.0F);
    ref.probs.resize(std::size_t{m_live} * kRouterProjExperts, 0.0F);
    ref.shared_gate.resize(m_live, 0.0F);
    for (std::uint32_t r = 0U; r < m_live; ++r) {
        std::vector<double> row(kRouterProjExperts, 0.0);
        double max_v = -1e300;
        for (std::uint32_t c = 0U; c < kRouterProjExperts; ++c) {
            double acc = 0.0;
            for (std::uint32_t k = 0U; k < kRouterProjK; ++k) {
                acc += static_cast<double>(x[std::size_t{r} * kRouterProjK + k]) *
                       static_cast<double>(w[std::size_t{k} * kRouterProjN + c]);
            }
            row[c] = acc;
            ref.logits[std::size_t{r} * kRouterProjExperts + c] = static_cast<float>(acc);
            max_v = std::max(max_v, acc);
        }
        double sum_e = 0.0;
        for (std::uint32_t c = 0U; c < kRouterProjExperts; ++c) {
            row[c] = std::exp(row[c] - max_v);
            sum_e += row[c];
        }
        for (std::uint32_t c = 0U; c < kRouterProjExperts; ++c) {
            ref.probs[std::size_t{r} * kRouterProjExperts + c] = static_cast<float>(row[c] / sum_e);
        }
        double sg = 0.0;
        for (std::uint32_t k = 0U; k < kRouterProjK; ++k) {
            sg += static_cast<double>(x[std::size_t{r} * kRouterProjK + k]) *
                  static_cast<double>(w[std::size_t{k} * kRouterProjN + kRouterProjExperts]);
        }
        ref.shared_gate[r] = static_cast<float>(sg);
    }
    return ref;
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

ErrStats compute_err(const std::vector<float>& got, const std::vector<float>& ref, std::size_t count) {
    double max_abs = 0.0;
    double err2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        max_abs = std::max(max_abs, std::abs(d));
        err2 += d * d;
        ref2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return {max_abs, std::sqrt(err2) / std::max(std::sqrt(ref2), 1e-12)};
}

void check_unused_rows_exact_pos_zero(const std::vector<float>& vals, std::uint32_t m_live, std::uint32_t cols) {
    for (std::uint32_t r = m_live; r < kRouterProjTile; ++r) {
        for (std::uint32_t c = 0U; c < cols; ++c) {
            const std::uint32_t bits = std::bit_cast<std::uint32_t>(vals[std::size_t{r} * cols + c]);
            REQUIRE_MESSAGE(bits == 0x00000000U, "unused row=" << r << " col=" << c << " bits=0x" << std::hex << bits);
        }
    }
}

std::uint64_t fp32_ulp_diff(float a, float b) {
    auto to_ordered = [](float v) -> std::int64_t {
        const auto bits = static_cast<std::int32_t>(std::bit_cast<std::uint32_t>(v));
        return bits < 0 ? (static_cast<std::int64_t>(0x80000000U) - static_cast<std::int64_t>(bits & 0x7FFFFFFF))
                        : (static_cast<std::int64_t>(0x80000000U) + static_cast<std::int64_t>(bits));
    };
    const std::int64_t d = to_ordered(a) - to_ordered(b);
    return static_cast<std::uint64_t>(d < 0 ? -d : d);
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("bf16 HiFi4 across M_live in {1, 2, 4, 16} matches FP64 and Router with exact +0.0f unused rows") {
        auto& dev = ttiom::test::dense::device();
        const auto x_host = make_random_bf16_rounded(std::size_t{kRouterProjTile} * kRouterProjK, 101U, 0.5F);
        const auto w_host = make_merged_router_weight_host(202U, 0.04F);
        const auto ref = host_router_proj_fp64(x_host, w_host, kRouterProjTile);

        const Tensor x_dram = upload_tile_tensor(dev, x_host, kRouterProjTile, kRouterProjK, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_host, kRouterProjK, kRouterProjN, DataType::BFLOAT16);
        const Tensor w_packed = pack_device_weight_router_proj(dev, w_inter);

        // Today's Router baseline: ttnn::matmul (HiFi4 FP32) + ttnn::softmax_in_place (HiFi4).
        const auto mm_cfg = ttiom::dense::matmul_config(MathFidelity::HiFi4);
        const Tensor mm_out = ttnn::matmul(
            x_dram, w_inter, false, false, std::nullopt, DataType::FLOAT32, std::nullopt, std::nullopt, mm_cfg);
        const auto mm_host = mm_out.to_vector<float>();
        std::vector<float> router_logits_host(std::size_t{kRouterProjTile} * kRouterProjExperts, 0.0F);
        std::vector<float> router_sg_host(kRouterProjTile, 0.0F);
        for (std::uint32_t r = 0U; r < kRouterProjTile; ++r) {
            std::copy_n(
                mm_host.begin() + static_cast<std::ptrdiff_t>(r * kRouterProjN),
                kRouterProjExperts,
                router_logits_host.begin() + static_cast<std::ptrdiff_t>(r * kRouterProjExperts));
            router_sg_host[r] = mm_host[std::size_t{r} * kRouterProjN + kRouterProjExperts];
        }
        Tensor router_probs_dev =
            upload_tile_tensor(dev, router_logits_host, kRouterProjTile, kRouterProjExperts, DataType::FLOAT32);
        ttnn::softmax_in_place(router_probs_dev, -1, ttnn::SoftmaxDefaultProgramConfig{}, mm_cfg, true);
        const auto router_probs_host = router_probs_dev.to_vector<float>();

        for (const std::uint32_t m_live : {1U, 2U, 4U, 16U}) {
            CAPTURE(m_live);
            const Tensor probs_out = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);
            const Tensor sg_out = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
            const Tensor logits_out = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);

            router_proj(
                x_dram,
                w_packed,
                probs_out,
                sg_out,
                RouterProjConfig{.fidelity = MathFidelity::HiFi4, .m_live = m_live},
                std::nullopt,
                logits_out);

            const auto got_probs = probs_out.to_vector<float>();
            const auto got_sg = sg_out.to_vector<float>();
            const auto got_logits = logits_out.to_vector<float>();

            const std::size_t live_elems = std::size_t{m_live} * kRouterProjExperts;
            const auto l_err = compute_err(got_logits, ref.logits, live_elems);
            const auto p_err = compute_err(got_probs, ref.probs, live_elems);
            const auto sg_err = compute_err(got_sg, ref.shared_gate, m_live);

            const auto router_p_err = compute_err(got_probs, router_probs_host, live_elems);
            const auto router_sg_err = compute_err(got_sg, router_sg_host, m_live);

            CHECK(l_err.max_abs <= 5e-3);
            CHECK(l_err.rel_l2 <= 1e-3);
            CHECK(p_err.max_abs <= 5e-4);
            CHECK(sg_err.max_abs <= 5e-3);
            CHECK(sg_err.rel_l2 <= 1e-3);
            CHECK(router_p_err.max_abs <= 5e-4);
            CHECK(router_sg_err.max_abs <= 5e-3);

            for (std::uint32_t r = 0U; r < m_live; ++r) {
                double row_sum = 0.0;
                for (std::uint32_t c = 0U; c < kRouterProjExperts; ++c) {
                    row_sum += static_cast<double>(got_probs[std::size_t{r} * kRouterProjExperts + c]);
                }
                CHECK(std::abs(row_sum - 1.0) <= 1e-5);
            }

            check_unused_rows_exact_pos_zero(got_probs, m_live, kRouterProjExperts);
            check_unused_rows_exact_pos_zero(got_sg, m_live, 1U);
            check_unused_rows_exact_pos_zero(got_logits, m_live, kRouterProjExperts);
        }
    }

    TEST_CASE("bfp8_b HiFi4 and HiFi2 across M_live in {1, 2, 4, 16} meet accuracy and row-sum bounds") {
        auto& dev = ttiom::test::dense::device();
        const auto x_host = make_random_bf16_rounded(std::size_t{kRouterProjTile} * kRouterProjK, 303U, 0.5F);
        const auto w_host = make_merged_router_weight_host(404U, 0.04F);
        const auto ref = host_router_proj_fp64(x_host, w_host, kRouterProjTile);

        const Tensor x_dram = upload_tile_tensor(dev, x_host, kRouterProjTile, kRouterProjK, DataType::BFLOAT16);
        const Tensor w_inter_bfp8 = upload_tile_tensor(dev, w_host, kRouterProjK, kRouterProjN, DataType::BFLOAT8_B);
        const Tensor w_packed_bfp8 = pack_device_weight_router_proj(dev, w_inter_bfp8);

        for (const MathFidelity fid : {MathFidelity::HiFi4, MathFidelity::HiFi2}) {
            for (const std::uint32_t m_live : {1U, 2U, 4U, 16U}) {
                CAPTURE(fid);
                CAPTURE(m_live);
                const Tensor probs_out = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);
                const Tensor sg_out = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
                const Tensor logits_out = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);

                router_proj(
                    x_dram,
                    w_packed_bfp8,
                    probs_out,
                    sg_out,
                    RouterProjConfig{.fidelity = fid, .m_live = m_live, .weight_format = WeightFormat::Bfp8B},
                    std::nullopt,
                    logits_out);

                const auto got_probs = probs_out.to_vector<float>();
                const auto got_sg = sg_out.to_vector<float>();
                const auto got_logits = logits_out.to_vector<float>();

                const std::size_t live_elems = std::size_t{m_live} * kRouterProjExperts;
                const auto l_err = compute_err(got_logits, ref.logits, live_elems);
                const auto sg_err = compute_err(got_sg, ref.shared_gate, m_live);

                CHECK(l_err.rel_l2 <= 2e-2);
                CHECK(sg_err.rel_l2 <= 2e-2);

                for (std::uint32_t r = 0U; r < m_live; ++r) {
                    double row_sum = 0.0;
                    for (std::uint32_t c = 0U; c < kRouterProjExperts; ++c) {
                        row_sum += static_cast<double>(got_probs[std::size_t{r} * kRouterProjExperts + c]);
                    }
                    CHECK(std::abs(row_sum - 1.0) <= 1e-5);
                }

                check_unused_rows_exact_pos_zero(got_probs, m_live, kRouterProjExperts);
                check_unused_rows_exact_pos_zero(got_sg, m_live, 1U);
                check_unused_rows_exact_pos_zero(got_logits, m_live, kRouterProjExperts);
            }
        }
    }

    TEST_CASE("Direct16c L1 x and DRAM-interleaved x produce bitwise-identical outputs") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto x_host = make_random_bf16_rounded(std::size_t{kRouterProjTile} * kRouterProjK, 505U, 0.5F);
        const auto w_host = make_merged_router_weight_host(606U, 0.04F);

        const Tensor x_dram = upload_tile_tensor(dev, x_host, kRouterProjTile, kRouterProjK, DataType::BFLOAT16);
        const Tensor x_l1 = ttnn::to_memory_config(x_dram, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));

        for (const DataType w_dt : {DataType::BFLOAT16, DataType::BFLOAT8_B}) {
            const Tensor w_inter = upload_tile_tensor(dev, w_host, kRouterProjK, kRouterProjN, w_dt);
            const Tensor w_packed = pack_device_weight_router_proj(dev, w_inter);

            for (const std::uint32_t m_live : {1U, 2U, 4U, 16U}) {
                CAPTURE(w_dt);
                CAPTURE(m_live);
                const Tensor probs_dram = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);
                const Tensor sg_dram = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
                const Tensor logits_dram = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);

                const Tensor probs_l1 = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);
                const Tensor sg_l1 = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
                const Tensor logits_l1 = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);

                const RouterProjConfig cfg{.fidelity = MathFidelity::HiFi4, .m_live = m_live};
                router_proj(x_dram, w_packed, probs_dram, sg_dram, cfg, std::nullopt, logits_dram);
                router_proj(x_l1, w_packed, probs_l1, sg_l1, cfg, std::nullopt, logits_l1);

                const auto pd = probs_dram.to_vector<float>();
                const auto pl = probs_l1.to_vector<float>();
                const auto sd = sg_dram.to_vector<float>();
                const auto sl = sg_l1.to_vector<float>();
                const auto ld = logits_dram.to_vector<float>();
                const auto ll = logits_l1.to_vector<float>();

                CHECK(std::memcmp(pd.data(), pl.data(), pd.size() * sizeof(float)) == 0);
                CHECK(std::memcmp(sd.data(), sl.data(), sd.size() * sizeof(float)) == 0);
                CHECK(std::memcmp(ld.data(), ll.data(), ld.size() * sizeof(float)) == 0);
            }
        }
    }

    TEST_CASE("Direct16c L1 shared_gate matches sequential matmul within tight FP32 ULP bounds") {
        // Regression guard for 015-QW4-PERF/QSA/FUSED-LONG-COSINE: router_proj's 16-way split-K FP32 reduction on
        // Direct16c L1 ffn_x_l1 must match sequential ttnn::matmul (HiFi4 FP32) within tight FP32 ULP bounds
        // (split-K rounding only, no kernel/L1 error), match FP64 within HiFi4 precision, and write exact +0.0f on
        // unused rows.
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        auto x_host = make_random_bf16_rounded(std::size_t{kRouterProjTile} * kRouterProjK, 1201U, 0.5F);
        auto w_host = make_merged_router_weight_host(1202U, 0.04F);
        // Bias the first 64 elements of rows 0..3 so the O(1) shared_gate dot product sits well away from zero
        // (matching Qwen4's typical [-2.5, -0.5] shared_gate range) and ULP bounds are strictly meaningful.
        for (std::uint32_t r = 0U; r < 4U; ++r) {
            for (std::uint32_t k = 0U; k < 64U; ++k) {
                x_host[std::size_t{r} * kRouterProjK + k] = static_cast<float>(bfloat16(-0.5F));
                w_host[std::size_t{k} * kRouterProjN + kRouterProjExperts] = static_cast<float>(bfloat16(0.0625F));
            }
        }
        const auto ref = host_router_proj_fp64(x_host, w_host, 4U);

        const Tensor x_dram = upload_tile_tensor(dev, x_host, kRouterProjTile, kRouterProjK, DataType::BFLOAT16);
        const Tensor x_l1 = ttnn::to_memory_config(x_dram, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
        const Tensor w_inter = upload_tile_tensor(dev, w_host, kRouterProjK, kRouterProjN, DataType::BFLOAT16);
        const Tensor w_packed = pack_device_weight_router_proj(dev, w_inter);

        const auto mm_cfg = ttiom::dense::matmul_config(MathFidelity::HiFi4);
        const Tensor mm_out = ttnn::matmul(
            x_dram, w_inter, false, false, std::nullopt, DataType::FLOAT32, std::nullopt, std::nullopt, mm_cfg);
        const auto mm_host = mm_out.to_vector<float>();

        for (const std::uint32_t m_live : {1U, 4U}) {
            CAPTURE(m_live);
            const Tensor probs_out = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);
            const Tensor sg_out = make_dirty_fp32_out(dev, kRouterProjTile, 1U);

            router_proj(
                x_l1, w_packed, probs_out, sg_out, RouterProjConfig{.fidelity = MathFidelity::HiFi4, .m_live = m_live});

            const auto got_sg = sg_out.to_vector<float>();
            for (std::uint32_t r = 0U; r < m_live; ++r) {
                CAPTURE(r);
                const float ref_fp64 = ref.shared_gate[r];
                const float ref_mm = mm_host[std::size_t{r} * kRouterProjN + kRouterProjExperts];
                REQUIRE(std::abs(ref_mm) >= 0.5F);
                const double rel_fp64 =
                    std::abs(static_cast<double>(got_sg[r]) - static_cast<double>(ref_fp64)) / std::abs(ref_fp64);
                const double rel_mm =
                    std::abs(static_cast<double>(got_sg[r]) - static_cast<double>(ref_mm)) / std::abs(ref_mm);
                CHECK(fp32_ulp_diff(got_sg[r], ref_mm) <= 16U);
                CHECK(rel_mm <= 1e-5);
                CHECK(rel_fp64 <= 1e-3);
            }
            check_unused_rows_exact_pos_zero(got_sg, m_live, 1U);
        }
    }

    TEST_CASE("trace capture and replay with dynamic live_rows_table matches eager bitwise and hits program cache") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto x_host = make_random_bf16_rounded(std::size_t{kRouterProjTile} * kRouterProjK, 707U, 0.5F);
        const auto w_host = make_merged_router_weight_host(808U, 0.04F);

        const Tensor x_dram = upload_tile_tensor(dev, x_host, kRouterProjTile, kRouterProjK, DataType::BFLOAT16);
        const Tensor x_l1 = ttnn::to_memory_config(x_dram, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
        const Tensor w_inter = upload_tile_tensor(dev, w_host, kRouterProjK, kRouterProjN, DataType::BFLOAT16);
        const Tensor w_packed = pack_device_weight_router_proj(dev, w_inter);

        const TensorSpec lr_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        Tensor live_rows = Tensor::from_vector(std::vector<std::uint32_t>{1U}, lr_spec, &dev);

        Tensor probs_traced = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);
        Tensor sg_traced = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
        Tensor probs_eager = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);
        Tensor sg_eager = make_dirty_fp32_out(dev, kRouterProjTile, 1U);

        // Warmup compile (both with live_rows_table and fallback m_live), then verify program cache hits.
        router_proj(x_l1, w_packed, probs_traced, sg_traced, {}, live_rows);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const std::size_t cache_after_live_warmup = dev.num_program_cache_entries();

        router_proj(x_l1, w_packed, probs_traced, sg_traced, {}, live_rows);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(dev.num_program_cache_entries() == cache_after_live_warmup);

        // Also check fallback_m_live is excluded from compute_program_hash.
        router_proj(x_l1, w_packed, probs_eager, sg_eager, RouterProjConfig{.m_live = 1U});
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const std::size_t cache_after_fallback_warmup = dev.num_program_cache_entries();
        for (const std::uint32_t m_live : {2U, 4U, 16U, 1U}) {
            router_proj(x_l1, w_packed, probs_eager, sg_eager, RouterProjConfig{.m_live = m_live});
        }
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(dev.num_program_cache_entries() == cache_after_fallback_warmup);

        // Capture a single trace segment on Direct16c L1 x with dynamic live_rows_table.
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        router_proj(x_l1, w_packed, probs_traced, sg_traced, {}, live_rows);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

        const std::vector<float> dirty_probs(std::size_t{kRouterProjTile} * kRouterProjExperts, -99.5F);
        const std::vector<float> dirty_sg(kRouterProjTile, -99.5F);
        const Tensor dirty_probs_host = Tensor::from_vector(
            dirty_probs,
            TensorSpec(
                ttnn::Shape({1, 1, kRouterProjTile, kRouterProjExperts}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{})));
        const Tensor dirty_sg_host = Tensor::from_vector(
            dirty_sg,
            TensorSpec(
                ttnn::Shape({1, 1, kRouterProjTile, 1U}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{})));

        for (const std::uint32_t m_live : {1U, 2U, 4U, 1U}) {
            CAPTURE(m_live);
            const Tensor lr_host = Tensor::from_vector(std::vector<std::uint32_t>{m_live}, lr_spec);
            ttnn::copy_to_device(lr_host, live_rows);
            ttnn::copy_to_device(dirty_probs_host, probs_traced);
            ttnn::copy_to_device(dirty_sg_host, sg_traced);
            ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);

            ttnn::copy_to_device(dirty_probs_host, probs_eager);
            ttnn::copy_to_device(dirty_sg_host, sg_eager);
            router_proj(x_l1, w_packed, probs_eager, sg_eager, {}, live_rows);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto pt = probs_traced.to_vector<float>();
            const auto pe = probs_eager.to_vector<float>();
            const auto st = sg_traced.to_vector<float>();
            const auto se = sg_eager.to_vector<float>();

            CHECK(std::memcmp(pt.data(), pe.data(), pt.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(st.data(), se.data(), st.size() * sizeof(float)) == 0);
            check_unused_rows_exact_pos_zero(pt, m_live, kRouterProjExperts);
            check_unused_rows_exact_pos_zero(st, m_live, 1U);
        }

        ttnn::operations::trace::release_trace(&dev, tid);
    }

    TEST_CASE("device validation rejects unsupported dtypes, shapes, aliasing, and live_rows_table") {
        auto& dev = ttiom::test::dense::device();
        const auto x_host = make_random_bf16_rounded(std::size_t{kRouterProjTile} * kRouterProjK, 901U, 0.5F);
        const auto w_host = make_merged_router_weight_host(902U, 0.04F);

        const Tensor x_bf16 = upload_tile_tensor(dev, x_host, kRouterProjTile, kRouterProjK, DataType::BFLOAT16);
        const Tensor x_fp32 = upload_tile_tensor(dev, x_host, kRouterProjTile, kRouterProjK, DataType::FLOAT32);
        const Tensor w_inter = upload_tile_tensor(dev, w_host, kRouterProjK, kRouterProjN, DataType::BFLOAT16);
        const Tensor w_packed = pack_device_weight_router_proj(dev, w_inter);
        const Tensor probs_fp32 = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);
        const Tensor probs_bf16 = upload_tile_tensor(
            dev,
            std::vector<float>(std::size_t{kRouterProjTile} * kRouterProjExperts, 0.0F),
            kRouterProjTile,
            kRouterProjExperts,
            DataType::BFLOAT16);
        const Tensor sg_fp32 = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
        const Tensor sg_bf16 =
            upload_tile_tensor(dev, std::vector<float>(kRouterProjTile, 0.0F), kRouterProjTile, 1U, DataType::BFLOAT16);
        const Tensor sg_wide = make_dirty_fp32_out(dev, kRouterProjTile, 32U);
        const Tensor logits_bf16 = upload_tile_tensor(
            dev,
            std::vector<float>(std::size_t{kRouterProjTile} * kRouterProjExperts, 0.0F),
            kRouterProjTile,
            kRouterProjExperts,
            DataType::BFLOAT16);

        CHECK_THROWS_AS(router_proj(x_fp32, w_packed, probs_fp32, sg_fp32), std::invalid_argument);
        CHECK_THROWS_AS(router_proj(x_bf16, w_inter, probs_fp32, sg_fp32), std::invalid_argument);
        CHECK_THROWS_AS(router_proj(x_bf16, w_packed, probs_bf16, sg_fp32), std::invalid_argument);
        CHECK_THROWS_AS(router_proj(x_bf16, w_packed, probs_fp32, sg_bf16), std::invalid_argument);
        CHECK_THROWS_AS(router_proj(x_bf16, w_packed, probs_fp32, sg_wide), std::invalid_argument);
        CHECK_THROWS_AS(
            router_proj(x_bf16, w_packed, probs_fp32, sg_fp32, {}, std::nullopt, logits_bf16), std::invalid_argument);
        CHECK_THROWS_AS(
            router_proj(x_bf16, w_packed, probs_fp32, sg_fp32, {}, std::nullopt, probs_fp32), std::invalid_argument);
        CHECK_THROWS_AS(
            router_proj(x_bf16, w_packed, probs_fp32, sg_fp32, RouterProjConfig{.m_live = 0U}), std::invalid_argument);
        CHECK_THROWS_AS(
            router_proj(x_bf16, w_packed, probs_fp32, sg_fp32, RouterProjConfig{.m_live = 33U}), std::invalid_argument);

        const Tensor bad_lr = Tensor::from_vector(
            std::vector<std::uint32_t>{1U, 2U},
            TensorSpec(ttnn::Shape({2}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
            &dev);
        CHECK_THROWS_AS(router_proj(x_bf16, w_packed, probs_fp32, sg_fp32, {}, bad_lr), std::invalid_argument);
    }

    TEST_CASE("refdata: s1 and l1 ffn.x bf16 HiFi4 top-8 pick agreement against Router") {
        auto& dev = ttiom::test::dense::device();
        const auto resolve_model_path = []() -> std::filesystem::path {
            if (const char* env = std::getenv("TTIOM_MODEL"); env != nullptr && *env != '\0') {
                return env;
            }
            if (const char* dir = std::getenv("TTIOM_QWEN4_MODEL_DIR"); dir != nullptr && *dir != '\0') {
                std::filesystem::path p(dir);
                if (!p.has_filename()) {
                    p = p.parent_path();
                }
                const auto candidate = p.parent_path() / "qwen4-35b-a3b-gguf" / "qwen4-35b-a3b-mxfp4.gguf";
                if (std::filesystem::is_regular_file(candidate)) {
                    return candidate;
                }
            }
            return ttiom::test::require_path("TTIOM_MODEL");
        };
        const ttiom::GgufSet gguf(resolve_model_path());
        const auto mm_cfg = ttiom::dense::matmul_config(MathFidelity::HiFi4);

        auto load_gguf_f32_rows = [&](const std::string& name, std::uint32_t rows, std::uint32_t cols) {
            const auto found = gguf.find(name);
            REQUIRE_MESSAGE(found.has_value(), "missing GGUF tensor: " << name);
            const ttiom::gguf::TypeTraits tr = ttiom::gguf::traits(found->info->type);
            REQUIRE(cols % tr.block_elems == 0U);
            const std::size_t row_bytes = (std::size_t{cols} / tr.block_elems) * tr.block_bytes;
            ttiom::io::AlignedBuffer io_buf;
            const std::span<const std::byte> raw = gguf.read(
                ttiom::FileRange{
                    .file = found->shard,
                    .offset = found->info->offset,
                    .size = std::uint64_t{rows} * row_bytes,
                },
                io_buf);
            std::vector<float> out(std::size_t{rows} * cols);
            ttiom::dense::dequantize_rows_to_f32(found->info->type, raw, rows, cols, out);
            return out;
        };

        std::array<ttiom::test::qwen4::Golden, 2> goldens{
            ttiom::test::qwen4::Golden::open("s1"),
            ttiom::test::qwen4::Golden::open("l1"),
        };

        struct SetStats {
            std::size_t total_rows = 0;
            std::size_t flipped_set_rows = 0;
            std::size_t flipped_order_rows = 0;
            double worst_logit_margin = 0.0;
            double worst_prob_margin = 0.0;
            double worst_sg_abs = 0.0;
        };
        std::array<SetStats, 2> stats{};

        const Tensor probs_out = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts, 0.0F);
        const Tensor sg_out = make_dirty_fp32_out(dev, kRouterProjTile, 1U, 0.0F);
        const Tensor logits_out = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts, 0.0F);
        const std::array<float, kRouterProjExperts> zero_bias{};

        for (int layer = 0; layer < ttiom::test::qwen4::kLayers; ++layer) {
            const std::string blk = "blk." + std::to_string(layer) + ".";
            const std::vector<float> gate_nk =
                load_gguf_f32_rows(blk + "ffn_gate_inp.weight", kRouterProjExperts, kRouterProjK);
            const std::vector<float> shexp_k = load_gguf_f32_rows(blk + "ffn_gate_inp_shexp.weight", 1U, kRouterProjK);

            std::vector<float> w_kn(std::size_t{kRouterProjK} * kRouterProjN, 0.0F);
            for (std::uint32_t k = 0U; k < kRouterProjK; ++k) {
                for (std::uint32_t e = 0U; e < kRouterProjExperts; ++e) {
                    w_kn[std::size_t{k} * kRouterProjN + e] =
                        static_cast<float>(bfloat16(gate_nk[std::size_t{e} * kRouterProjK + k]));
                }
                w_kn[std::size_t{k} * kRouterProjN + kRouterProjExperts] = static_cast<float>(bfloat16(shexp_k[k]));
            }
            const Tensor w_inter = upload_tile_tensor(dev, w_kn, kRouterProjK, kRouterProjN, DataType::BFLOAT16);
            const Tensor w_packed = pack_device_weight_router_proj(dev, w_inter);

            for (std::size_t si = 0U; si < goldens.size(); ++si) {
                const auto& g = goldens[si];
                std::vector<std::int64_t> positions;
                for (std::int64_t p = 0; p < g.end(); ++p) {
                    if (g.holds(layer, "ffn.x", p, 1)) {
                        positions.push_back(p);
                    }
                }
                if (positions.empty()) {
                    continue;
                }

                for (std::size_t off = 0U; off < positions.size(); off += kRouterProjTile) {
                    const auto batch =
                        static_cast<std::uint32_t>(std::min<std::size_t>(kRouterProjTile, positions.size() - off));
                    std::vector<float> x_batch(std::size_t{kRouterProjTile} * kRouterProjK, 0.0F);
                    for (std::uint32_t r = 0U; r < batch; ++r) {
                        const auto row = g.rows(layer, "ffn.x", positions[off + r], 1);
                        REQUIRE(row.data.size() == kRouterProjK);
                        std::copy(
                            row.data.begin(),
                            row.data.end(),
                            x_batch.begin() + static_cast<std::ptrdiff_t>(r * kRouterProjK));
                    }
                    const Tensor x_dev =
                        upload_tile_tensor(dev, x_batch, kRouterProjTile, kRouterProjK, DataType::BFLOAT16);

                    // Today's Router: ttnn::matmul (HiFi4 FP32) + ttnn::softmax_in_place (HiFi4).
                    const Tensor mm_out = ttnn::matmul(
                        x_dev,
                        w_inter,
                        false,
                        false,
                        std::nullopt,
                        DataType::FLOAT32,
                        std::nullopt,
                        std::nullopt,
                        mm_cfg);
                    const auto mm_host = mm_out.to_vector<float>();
                    std::vector<float> ref_logits(std::size_t{kRouterProjTile} * kRouterProjExperts, 0.0F);
                    std::vector<float> ref_sg(batch, 0.0F);
                    for (std::uint32_t r = 0U; r < batch; ++r) {
                        std::copy_n(
                            mm_host.begin() + static_cast<std::ptrdiff_t>(r * kRouterProjN),
                            kRouterProjExperts,
                            ref_logits.begin() + static_cast<std::ptrdiff_t>(r * kRouterProjExperts));
                        ref_sg[r] = mm_host[std::size_t{r} * kRouterProjN + kRouterProjExperts];
                    }
                    Tensor ref_probs_dev =
                        upload_tile_tensor(dev, ref_logits, kRouterProjTile, kRouterProjExperts, DataType::FLOAT32);
                    ttnn::softmax_in_place(ref_probs_dev, -1, ttnn::SoftmaxDefaultProgramConfig{}, mm_cfg, true);
                    const auto ref_probs = ref_probs_dev.to_vector<float>();

                    // Our fused router_proj (bf16 HiFi4).
                    router_proj(
                        x_dev,
                        w_packed,
                        probs_out,
                        sg_out,
                        RouterProjConfig{.fidelity = MathFidelity::HiFi4, .m_live = batch},
                        std::nullopt,
                        logits_out);
                    const auto got_probs = probs_out.to_vector<float>();
                    const auto got_sg = sg_out.to_vector<float>();

                    std::vector<std::int32_t> ref_picks(std::size_t{batch} * 8U);
                    std::vector<float> ref_weights(std::size_t{batch} * 8U);
                    std::vector<std::int32_t> got_picks(std::size_t{batch} * 8U);
                    std::vector<float> got_weights(std::size_t{batch} * 8U);

                    ttiom::dense::route_rows(
                        std::span<const float>(ref_probs).first(std::size_t{batch} * kRouterProjExperts),
                        static_cast<int>(batch),
                        zero_bias,
                        {.k = 8, .route_scale = 1.0F},
                        ref_picks,
                        ref_weights);
                    ttiom::dense::route_rows(
                        std::span<const float>(got_probs).first(std::size_t{batch} * kRouterProjExperts),
                        static_cast<int>(batch),
                        zero_bias,
                        {.k = 8, .route_scale = 1.0F},
                        got_picks,
                        got_weights);

                    for (std::uint32_t r = 0U; r < batch; ++r) {
                        ++stats[si].total_rows;
                        stats[si].worst_sg_abs = std::max(
                            stats[si].worst_sg_abs,
                            std::abs(static_cast<double>(got_sg[r]) - static_cast<double>(ref_sg[r])));

                        std::array<std::int32_t, 8> rp{};
                        std::array<std::int32_t, 8> gp{};
                        std::copy_n(ref_picks.begin() + static_cast<std::ptrdiff_t>(r * 8U), 8U, rp.begin());
                        std::copy_n(got_picks.begin() + static_cast<std::ptrdiff_t>(r * 8U), 8U, gp.begin());
                        const bool order_diff = (rp != gp);
                        std::sort(rp.begin(), rp.end());
                        std::sort(gp.begin(), gp.end());
                        const bool set_diff = (rp != gp);
                        if (order_diff) {
                            ++stats[si].flipped_order_rows;
                        }
                        if (set_diff) {
                            ++stats[si].flipped_set_rows;
                            std::vector<float> l_sorted(
                                ref_logits.begin() + static_cast<std::ptrdiff_t>(r * kRouterProjExperts),
                                ref_logits.begin() + static_cast<std::ptrdiff_t>((r + 1U) * kRouterProjExperts));
                            std::vector<float> p_sorted(
                                ref_probs.begin() + static_cast<std::ptrdiff_t>(r * kRouterProjExperts),
                                ref_probs.begin() + static_cast<std::ptrdiff_t>((r + 1U) * kRouterProjExperts));
                            std::nth_element(l_sorted.begin(), l_sorted.begin() + 9, l_sorted.end(), std::greater<>{});
                            std::sort(l_sorted.begin(), l_sorted.begin() + 9, std::greater<>{});
                            std::nth_element(p_sorted.begin(), p_sorted.begin() + 9, p_sorted.end(), std::greater<>{});
                            std::sort(p_sorted.begin(), p_sorted.begin() + 9, std::greater<>{});

                            const double l_margin = static_cast<double>(l_sorted[7]) - static_cast<double>(l_sorted[8]);
                            const double p_margin = static_cast<double>(p_sorted[7]) - static_cast<double>(p_sorted[8]);
                            stats[si].worst_logit_margin = std::max(stats[si].worst_logit_margin, l_margin);
                            stats[si].worst_prob_margin = std::max(stats[si].worst_prob_margin, p_margin);

                            CHECK_MESSAGE(
                                l_margin <= 2e-2,
                                g.set() << " L" << layer << " pos=" << positions[off + r]
                                        << " non-near-tie flip: logit_margin=" << l_margin);
                            CHECK_MESSAGE(
                                p_margin <= 1e-3,
                                g.set() << " L" << layer << " pos=" << positions[off + r]
                                        << " non-near-tie flip: prob_margin=" << p_margin);
                        }
                    }
                }
            }
        }

        for (std::size_t si = 0U; si < goldens.size(); ++si) {
            const auto& st = stats[si];
            REQUIRE(st.total_rows >= 40U);
            const double flip_pct =
                100.0 * static_cast<double>(st.flipped_set_rows) / static_cast<double>(st.total_rows);
            MESSAGE(
                "refdata " << goldens[si].set() << ": rows=" << st.total_rows << " set_flips=" << st.flipped_set_rows
                           << " (" << flip_pct << "%) order_diffs=" << st.flipped_order_rows
                           << " worst_logit_margin=" << st.worst_logit_margin
                           << " worst_prob_margin=" << st.worst_prob_margin << " worst_sg_abs=" << st.worst_sg_abs);
            CHECK(st.worst_sg_abs <= 5e-3);
        }
    }
}
