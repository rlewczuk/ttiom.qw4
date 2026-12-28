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

#include "alloc_check.hpp"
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
#include "ttiom/ops/expert_shared.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/route_topk.hpp"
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

        for (const std::uint32_t m_live : {1U, 2U, 4U, 6U, 8U, 16U}) {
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
            for (const std::uint32_t m_live : {1U, 2U, 4U, 6U, 8U, 16U}) {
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

            for (const std::uint32_t m_live : {1U, 2U, 4U, 6U, 8U, 16U}) {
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
        for (std::uint32_t r = 0U; r < 16U; ++r) {
            for (std::uint32_t k = 0U; k < 64U; ++k) {
                x_host[std::size_t{r} * kRouterProjK + k] = static_cast<float>(bfloat16(-0.5F));
                w_host[std::size_t{k} * kRouterProjN + kRouterProjExperts] = static_cast<float>(bfloat16(0.0625F));
            }
        }
        const auto ref = host_router_proj_fp64(x_host, w_host, 16U);

        const Tensor x_dram = upload_tile_tensor(dev, x_host, kRouterProjTile, kRouterProjK, DataType::BFLOAT16);
        const Tensor x_l1 = ttnn::to_memory_config(x_dram, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
        const Tensor w_inter = upload_tile_tensor(dev, w_host, kRouterProjK, kRouterProjN, DataType::BFLOAT16);
        const Tensor w_packed = pack_device_weight_router_proj(dev, w_inter);

        const auto mm_cfg = ttiom::dense::matmul_config(MathFidelity::HiFi4);
        const Tensor mm_out = ttnn::matmul(
            x_dram, w_inter, false, false, std::nullopt, DataType::FLOAT32, std::nullopt, std::nullopt, mm_cfg);
        const auto mm_host = mm_out.to_vector<float>();

        for (const std::uint32_t m_live : {1U, 4U, 6U, 8U, 16U}) {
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

        for (const std::uint32_t m_live : {1U, 2U, 4U, 6U, 8U, 16U, 1U}) {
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

    TEST_CASE(
        "router_proj_topk matches router_proj + route_topk bitwise across configs, gating, cache reuse, and trace") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto x_host_a = make_random_bf16_rounded(std::size_t{kRouterProjTile} * kRouterProjK, 2001U, 0.5F);
        const auto x_host_b = make_random_bf16_rounded(std::size_t{kRouterProjTile} * kRouterProjK, 2002U, 0.5F);
        const auto w_host_a = make_merged_router_weight_host(2003U, 0.04F);
        const auto w_host_b = make_merged_router_weight_host(2004U, 0.04F);

        const Tensor x_dram_a = upload_tile_tensor(dev, x_host_a, kRouterProjTile, kRouterProjK, DataType::BFLOAT16);
        const Tensor x_l1_a =
            ttnn::to_memory_config(x_dram_a, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
        const Tensor x_dram_b = upload_tile_tensor(dev, x_host_b, kRouterProjTile, kRouterProjK, DataType::BFLOAT16);
        const Tensor x_l1_b =
            ttnn::to_memory_config(x_dram_b, gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));

        const Tensor w_bf16_a = pack_device_weight_router_proj(
            dev, upload_tile_tensor(dev, w_host_a, kRouterProjK, kRouterProjN, DataType::BFLOAT16));
        const Tensor w_bf16_b = pack_device_weight_router_proj(
            dev, upload_tile_tensor(dev, w_host_b, kRouterProjK, kRouterProjN, DataType::BFLOAT16));
        const Tensor w_bfp8_a = pack_device_weight_router_proj(
            dev, upload_tile_tensor(dev, w_host_a, kRouterProjK, kRouterProjN, DataType::BFLOAT8_B));

        const auto make_rm_u32 = [&](std::vector<std::uint32_t> vals, std::initializer_list<std::uint32_t> dims) {
            return Tensor::from_vector(
                std::move(vals),
                TensorSpec(
                    ttnn::Shape(dims), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                &dev);
        };
        const auto make_rm_u16 = [&](std::vector<std::uint16_t> vals, std::initializer_list<std::uint32_t> dims) {
            return Tensor::from_vector(
                std::move(vals),
                TensorSpec(
                    ttnn::Shape(dims), TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                &dev);
        };
        const auto make_sentinel_gw = [&](std::uint32_t groups) {
            return Tensor::from_vector(
                std::vector<float>(std::size_t{groups} * kRouterProjTile, -77.25F),
                TensorSpec(
                    ttnn::Shape({1U, groups, kRouterProjTile, 1U}),
                    TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{})),
                &dev);
        };

        // Build slot_map: layer 0..38 distinct permutation, layer 39 has deliberate duplicate slots (e % 32) to
        // exercise __addsf3 duplicate-slot weight accumulation.
        std::vector<std::uint16_t> smap_host(41U * kRouterProjExperts, 0U);
        for (std::uint32_t l = 0U; l < 41U; ++l) {
            for (std::uint32_t e = 0U; e < kRouterProjExperts; ++e) {
                smap_host[l * kRouterProjExperts + e] = (l == 39U)
                                                            ? static_cast<std::uint16_t>(e % 32U)
                                                            : static_cast<std::uint16_t>((e * 17U + l * 3U) % 256U);
            }
        }
        const Tensor slot_map = make_rm_u16(smap_host, {41U, kRouterProjExperts});

        std::vector<std::uint32_t> elig_host(41U, 1U);
        elig_host[5] = 0U;
        const Tensor elig = make_rm_u32(elig_host, {41U});
        const TensorSpec lr_spec(
            ttnn::Shape({1U}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        Tensor live_rows = Tensor::from_vector(std::vector<std::uint32_t>{1U}, lr_spec, &dev);

        auto set_live = [&](std::uint32_t m) {
            ttnn::copy_to_device(Tensor::from_vector(std::vector<std::uint32_t>{m}, lr_spec), live_rows);
        };

        // 1. Bitwise parity across m_live_cap {1, 4, 8, 16}, m_live {1..16}, G {0, 8, 16, 32, 64, 128}, pad/clear
        //    flags, BF16/BFP8_b weights, L1/DRAM x, and duplicate slots (layer 39).
        struct Case {
            const char* name;
            std::uint32_t layer;
            std::uint32_t cap;
            std::uint32_t m_live;
            std::uint32_t groups;
            bool pad_with_last;
            bool clear_unused;
            bool use_l1_x;
            bool use_bfp8;
        };
        const std::vector<Case> cases = {
            {"cap1-m1-g8-l1-bf16", 0U, 1U, 1U, 8U, false, true, true, false},
            {"cap1-m1-g8-pad-dram-bfp8", 3U, 1U, 1U, 8U, true, false, false, true},
            {"cap1-m1-nobtable-l1", 1U, 1U, 1U, 0U, false, false, true, false},
            {"cap1-m1-dupslot-g8", 39U, 1U, 1U, 8U, true, true, true, false},
            {"cap4-m1-g32-l1", 2U, 4U, 1U, 32U, false, true, true, false},
            {"cap4-m2-g16-dram", 4U, 4U, 2U, 16U, true, false, false, false},
            {"cap4-m4-g32-l1-bfp8", 7U, 4U, 4U, 32U, true, true, true, true},
            {"cap4-m4-nobtable-l1", 8U, 4U, 4U, 0U, false, false, true, false},
            {"cap4-m4-elig0", 5U, 4U, 4U, 32U, false, true, true, false},
            {"cap4-m0-gated", 2U, 4U, 0U, 32U, false, true, true, false},
            {"cap4-m5-overcap", 2U, 4U, 5U, 32U, false, true, true, false},
            {"cap8-m6-g64-l1", 9U, 8U, 6U, 64U, false, true, true, false},
            {"cap16-m16-g128-l1", 10U, 16U, 16U, 128U, true, true, true, false},
        };

        for (const auto& tc : cases) {
            CAPTURE(tc.name);
            set_live(tc.m_live);
            const Tensor& x_in = tc.use_l1_x ? x_l1_a : x_dram_a;
            const Tensor& w_in = tc.use_bfp8 ? w_bfp8_a : w_bf16_a;

            // Reference: unfused router_proj + route_topk.
            const Tensor ref_probs = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);
            const Tensor ref_sg = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
            const Tensor ref_picks =
                make_rm_u32(std::vector<std::uint32_t>(41U * tc.cap * 16U, 0xDEADBEEFU), {41U, tc.cap, 16U});
            std::optional<RouteTopkBTable> ref_bt;
            if (tc.groups > 0U) {
                ref_bt = RouteTopkBTable{
                    .idx = make_rm_u16(std::vector<std::uint16_t>(tc.groups, 0xBEEFU), {1U, 1U, 1U, tc.groups}),
                    .group_weights = make_sentinel_gw(tc.groups),
                    .pad_with_last = tc.pad_with_last,
                    .clear_unused_rows = tc.clear_unused,
                };
            }
            const RouteTopkConfig rcfg{.layer = tc.layer, .k = 8U, .m_live_cap = tc.cap};
            router_proj(x_in, w_in, ref_probs, ref_sg, {}, live_rows);
            route_topk(ref_probs, live_rows, slot_map, elig, ref_picks, ref_bt, rcfg);

            // Fused: router_proj_topk.
            const Tensor got_sg = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
            const Tensor got_picks =
                make_rm_u32(std::vector<std::uint32_t>(41U * tc.cap * 16U, 0xDEADBEEFU), {41U, tc.cap, 16U});
            std::optional<RouteTopkBTable> got_bt;
            if (tc.groups > 0U) {
                got_bt = RouteTopkBTable{
                    .idx = make_rm_u16(std::vector<std::uint16_t>(tc.groups, 0xBEEFU), {1U, 1U, 1U, tc.groups}),
                    .group_weights = make_sentinel_gw(tc.groups),
                    .pad_with_last = tc.pad_with_last,
                    .clear_unused_rows = tc.clear_unused,
                };
            }
            router_proj_topk(x_in, w_in, got_sg, live_rows, slot_map, elig, got_picks, got_bt, {}, rcfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto ref_sg_v = ref_sg.to_vector<float>();
            const auto got_sg_v = got_sg.to_vector<float>();
            CHECK(std::memcmp(ref_sg_v.data(), got_sg_v.data(), ref_sg_v.size() * sizeof(float)) == 0);
            CHECK(ref_picks.to_vector<std::uint32_t>() == got_picks.to_vector<std::uint32_t>());
            if (tc.groups > 0U) {
                CHECK(ref_bt->idx.to_vector<std::uint16_t>() == got_bt->idx.to_vector<std::uint16_t>());
                const auto ref_gw_v = ref_bt->group_weights.to_vector<float>();
                const auto got_gw_v = got_bt->group_weights.to_vector<float>();
                CHECK(std::memcmp(ref_gw_v.data(), got_gw_v.data(), ref_gw_v.size() * sizeof(float)) == 0);
            }
        }

        // 2. 2-layer swapped-buffer 1-program cache reuse + zero dynamic allocation.
        set_live(4U);
        const Tensor sg_a = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
        const Tensor sg_b = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
        const Tensor picks_a = make_rm_u32(std::vector<std::uint32_t>(41U * 4U * 16U, 0U), {41U, 4U, 16U});
        const Tensor picks_b = make_rm_u32(std::vector<std::uint32_t>(41U * 4U * 16U, 0U), {41U, 4U, 16U});
        RouteTopkBTable bt_a{
            .idx = make_rm_u16(std::vector<std::uint16_t>(32U, 0xFFFFU), {1U, 1U, 1U, 32U}),
            .group_weights = make_sentinel_gw(32U),
            .pad_with_last = false,
            .clear_unused_rows = true,
        };
        RouteTopkBTable bt_b{
            .idx = make_rm_u16(std::vector<std::uint16_t>(32U, 0xFFFFU), {1U, 1U, 1U, 32U}),
            .group_weights = make_sentinel_gw(32U),
            .pad_with_last = true,
            .clear_unused_rows = false,
        };
        router_proj_topk(
            x_l1_a,
            w_bf16_a,
            sg_a,
            live_rows,
            slot_map,
            elig,
            picks_a,
            bt_a,
            {},
            {.layer = 0U, .k = 8U, .m_live_cap = 4U});
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const std::size_t entries_after_warm = dev.num_program_cache_entries();

        ttiom::test::dense::expect_no_allocation(dev, [&] {
            router_proj_topk(
                x_l1_b,
                w_bf16_b,
                sg_b,
                live_rows,
                slot_map,
                elig,
                picks_b,
                bt_b,
                {},
                {.layer = 1U, .k = 8U, .m_live_cap = 4U});
        });
        CHECK(dev.num_program_cache_entries() == entries_after_warm);

        // Verify layer 1 swapped-buffer outputs against unfused reference.
        const Tensor ref_probs_b = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);
        const Tensor ref_sg_b = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
        const Tensor ref_picks_b = make_rm_u32(std::vector<std::uint32_t>(41U * 4U * 16U, 0U), {41U, 4U, 16U});
        RouteTopkBTable ref_bt_b{
            .idx = make_rm_u16(std::vector<std::uint16_t>(32U, 0xFFFFU), {1U, 1U, 1U, 32U}),
            .group_weights = make_sentinel_gw(32U),
            .pad_with_last = true,
            .clear_unused_rows = false,
        };
        router_proj(x_l1_b, w_bf16_b, ref_probs_b, ref_sg_b, {}, live_rows);
        route_topk(
            ref_probs_b, live_rows, slot_map, elig, ref_picks_b, ref_bt_b, {.layer = 1U, .k = 8U, .m_live_cap = 4U});
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(picks_b.to_vector<std::uint32_t>() == ref_picks_b.to_vector<std::uint32_t>());
        CHECK(bt_b.idx.to_vector<std::uint16_t>() == ref_bt_b.idx.to_vector<std::uint16_t>());
        const auto got_gw_b = bt_b.group_weights.to_vector<float>();
        const auto ref_gw_b = ref_bt_b.group_weights.to_vector<float>();
        CHECK(std::memcmp(got_gw_b.data(), ref_gw_b.data(), got_gw_b.size() * sizeof(float)) == 0);

        // 3. Trace capture + replay across live_rows {1, 4, 0, 5, 2} and elig {1, 0, 1} (verifies zero semaphore leak).
        Tensor elig_dyn = make_rm_u32(elig_host, {41U});
        const TensorSpec elig_spec(
            ttnn::Shape({41U}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        router_proj_topk(
            x_l1_a,
            w_bf16_a,
            sg_a,
            live_rows,
            slot_map,
            elig_dyn,
            picks_a,
            bt_a,
            {},
            {.layer = 0U, .k = 8U, .m_live_cap = 4U});
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

        for (const auto [m, e0] : std::vector<std::pair<std::uint32_t, std::uint32_t>>{
                 {1U, 1U}, {4U, 1U}, {0U, 1U}, {5U, 1U}, {4U, 0U}, {2U, 1U}}) {
            set_live(m);
            std::vector<std::uint32_t> eh(41U, 1U);
            eh[0] = e0;
            ttnn::copy_to_device(Tensor::from_vector(eh, elig_spec), elig_dyn);
            ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
        }
        ttnn::operations::trace::release_trace(&dev, tid);

        // Check final trace replay (m=2, elig=1) matches eager.
        const Tensor eager_sg = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
        const Tensor eager_picks = make_rm_u32(std::vector<std::uint32_t>(41U * 4U * 16U, 0U), {41U, 4U, 16U});
        RouteTopkBTable eager_bt{
            .idx = make_rm_u16(std::vector<std::uint16_t>(32U, 0xFFFFU), {1U, 1U, 1U, 32U}),
            .group_weights = make_sentinel_gw(32U),
            .pad_with_last = false,
            .clear_unused_rows = true,
        };
        router_proj_topk(
            x_l1_a,
            w_bf16_a,
            eager_sg,
            live_rows,
            slot_map,
            elig_dyn,
            eager_picks,
            eager_bt,
            {},
            {.layer = 0U, .k = 8U, .m_live_cap = 4U});
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const auto tr_picks = picks_a.to_vector<std::uint32_t>();
        const auto eg_picks = eager_picks.to_vector<std::uint32_t>();
        CHECK(std::equal(tr_picks.begin(), tr_picks.begin() + 2 * 16, eg_picks.begin()));
        CHECK(bt_a.idx.to_vector<std::uint16_t>() == eager_bt.idx.to_vector<std::uint16_t>());

        // 4. Validation & non-aliasing checks.
        CHECK_THROWS_AS(
            router_proj_topk(
                x_l1_a, w_bf16_a, sg_a, live_rows, slot_map, elig, picks_a, std::nullopt, {}, {.layer = 41U}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            router_proj_topk(x_l1_a, w_bf16_a, sg_a, live_rows, slot_map, elig, picks_a, std::nullopt, {}, {.k = 4U}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            router_proj_topk(
                x_l1_a, w_bf16_a, sg_a, live_rows, slot_map, elig, picks_a, std::nullopt, {}, {.m_live_cap = 0U}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            router_proj_topk(
                x_l1_a, w_bf16_a, sg_a, live_rows, slot_map, elig, picks_a, std::nullopt, {}, {.m_live_cap = 17U}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            router_proj_topk(
                x_l1_a, w_bf16_a, sg_a, live_rows, slot_map, elig, sg_a, std::nullopt, {}, {.m_live_cap = 4U}),
            std::invalid_argument);
    }

    TEST_CASE("router_proj_topk_with_shared matches unfused bitwise across formats, L1/DRAM, cache reuse, and trace") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const MemoryConfig l1_bf16_mc = gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16);
        const MemoryConfig l1_fp32_mc = gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32);

        const auto x_host_a = make_random_bf16_rounded(std::size_t{kRouterProjTile} * kRouterProjK, 3001U, 0.5F);
        const auto x_host_b = make_random_bf16_rounded(std::size_t{kRouterProjTile} * kRouterProjK, 3002U, 0.5F);
        const auto w_host_a = make_merged_router_weight_host(3003U, 0.04F);
        const auto w_host_b = make_merged_router_weight_host(3004U, 0.04F);

        const Tensor x_dram_a = upload_tile_tensor(dev, x_host_a, kRouterProjTile, kRouterProjK, DataType::BFLOAT16);
        const Tensor x_l1_a = ttnn::to_memory_config(x_dram_a, l1_bf16_mc);
        const Tensor x_dram_b = upload_tile_tensor(dev, x_host_b, kRouterProjTile, kRouterProjK, DataType::BFLOAT16);
        const Tensor x_l1_b = ttnn::to_memory_config(x_dram_b, l1_bf16_mc);

        const Tensor w_router_a = pack_device_weight_router_proj(
            dev, upload_tile_tensor(dev, w_host_a, kRouterProjK, kRouterProjN, DataType::BFLOAT16));
        const Tensor w_router_b = pack_device_weight_router_proj(
            dev, upload_tile_tensor(dev, w_host_b, kRouterProjK, kRouterProjN, DataType::BFLOAT16));

        const auto pack_nmajor = [&](const Tensor& w_inter, std::uint32_t k, std::uint32_t n) {
            const DenseStreamPlan plan =
                plan_dense_stream(k, n, info, DenseStreamConfig{}, DataType::BFLOAT16, w_inter.dtype());
            const std::size_t tb = detail::dense_stream_tile_bytes(w_inter.dtype());
            const Tensor cpu_t = w_inter.cpu();
            std::vector<std::byte> raw(std::size_t{plan.kt} * plan.banks * plan.nt_per_bank * tb, std::byte{0});
            if (w_inter.dtype() == DataType::BFLOAT16) {
                const auto span = std::as_bytes(tt::tt_metal::host_buffer::get_as<bfloat16>(cpu_t));
                std::memcpy(raw.data(), span.data(), span.size());
            } else {
                const auto span = std::as_bytes(tt::tt_metal::host_buffer::get_as<std::uint32_t>(cpu_t));
                std::memcpy(raw.data(), span.data(), span.size());
            }
            pack_bank_local_nmajor_inplace(raw, tb, plan.kt, plan.nt, plan.banks);
            const MemoryConfig mc = weight_memory_config(plan, dev);
            const ttnn::Shape shape({1U, 1U, plan.nt_per_bank * 32U, plan.banks * plan.k});
            const TensorSpec spec(shape, TensorLayout(w_inter.dtype(), PageConfig(Layout::TILE), mc));
            if (w_inter.dtype() == DataType::BFLOAT16) {
                std::vector<bfloat16> typed(raw.size() / sizeof(bfloat16));
                std::memcpy(typed.data(), raw.data(), raw.size());
                return Tensor(HostBuffer(std::move(typed)), spec).to_device(&dev, mc);
            }
            std::vector<std::uint32_t> typed(raw.size() / sizeof(std::uint32_t));
            std::memcpy(typed.data(), raw.data(), raw.size());
            return Tensor(HostBuffer(std::move(typed)), spec).to_device(&dev, mc);
        };

        const auto make_shared_set = [&](std::uint32_t seed, DataType dt) {
            const auto wg_h = make_random_bf16_rounded(std::size_t{kExpertSharedK} * kExpertSharedInter, seed, 0.04F);
            const auto wu_h =
                make_random_bf16_rounded(std::size_t{kExpertSharedK} * kExpertSharedInter, seed + 1U, 0.04F);
            const auto wd_h =
                make_random_bf16_rounded(std::size_t{kExpertSharedInter} * kExpertSharedK, seed + 2U, 0.04F);
            return std::tuple{
                pack_nmajor(
                    upload_tile_tensor(dev, wg_h, kExpertSharedK, kExpertSharedInter, dt),
                    kExpertSharedK,
                    kExpertSharedInter),
                pack_nmajor(
                    upload_tile_tensor(dev, wu_h, kExpertSharedK, kExpertSharedInter, dt),
                    kExpertSharedK,
                    kExpertSharedInter),
                pack_nmajor(
                    upload_tile_tensor(dev, wd_h, kExpertSharedInter, kExpertSharedK, dt),
                    kExpertSharedInter,
                    kExpertSharedK),
            };
        };

        const auto make_q8_w = [&](std::uint32_t k, std::uint32_t n, std::uint32_t seed) {
            const Q8CodeMatmulPlan plan = plan_q8_code_matmul(k, n, info);
            const Q8CodeGeometry& g = plan.geometry;
            const std::uint32_t kt = k / 32U;
            std::vector<std::byte> raw(std::size_t{n} * kt * kQ8BlockBytes, std::byte{0});
            std::mt19937 rng(seed);
            for (std::uint32_t col = 0U; col < n; ++col) {
                for (std::uint32_t ki = 0U; ki < kt; ++ki) {
                    std::byte* blk = raw.data() + ((std::size_t{col} * kt + ki) * kQ8BlockBytes);
                    const std::uint16_t d = q8_narrow_binary16_rne(0.002F + static_cast<float>(rng() % 100U) * 0.0001F);
                    blk[0] = static_cast<std::byte>(d & 0xFFU);
                    blk[1] = static_cast<std::byte>((d >> 8U) & 0xFFU);
                    for (std::uint32_t i = 0U; i < 32U; ++i) {
                        const auto q = static_cast<std::int8_t>(static_cast<int>(rng() % 255U) - 127);
                        blk[2U + i] = static_cast<std::byte>(static_cast<std::uint8_t>(q));
                    }
                }
            }
            std::vector<std::byte> code_b(g.padded_code_bytes);
            std::vector<std::byte> scale_b(g.padded_scale_bytes);
            REQUIRE(!pack_q8_0_bank_local(raw, k, n, g.banks, code_b, scale_b).has_value());
            const MemoryConfig code_mc = q8_code_weight_memory_config(plan, dev);
            const TensorSpec code_spec(
                ttnn::Shape({1U, 1U, g.nt_per_bank * 32U, g.banks * k}),
                TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), code_mc));
            std::vector<std::uint32_t> code_u32(code_b.size() / sizeof(std::uint32_t));
            std::memcpy(code_u32.data(), code_b.data(), code_b.size());
            Tensor code_t = Tensor(HostBuffer(std::move(code_u32)), code_spec).to_device(&dev, code_mc);

            const MemoryConfig scale_mc = q8_code_scale_memory_config(plan, dev);
            const TensorSpec scale_spec(
                ttnn::Shape({1U, 1U, g.nt_per_bank, g.banks * g.kt * 32U}),
                TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), scale_mc));
            std::vector<std::uint16_t> scale_u16(scale_b.size() / sizeof(std::uint16_t));
            std::memcpy(scale_u16.data(), scale_b.data(), scale_b.size());
            Tensor scale_t = Tensor(HostBuffer(std::move(scale_u16)), scale_spec).to_device(&dev, scale_mc);
            return std::pair{std::move(code_t), std::move(scale_t)};
        };

        const auto [wg_bf16_a, wu_bf16_a, wd_bf16_a] = make_shared_set(3100U, DataType::BFLOAT16);
        const auto [wg_bf16_b, wu_bf16_b, wd_bf16_b] = make_shared_set(3200U, DataType::BFLOAT16);
        const auto [wg_bfp8_a, wu_bfp8_a, wd_bfp8_a] = make_shared_set(3300U, DataType::BFLOAT8_B);
        const auto [q8g_c, q8g_s] = make_q8_w(kExpertSharedK, kExpertSharedInter, 3400U);
        const auto [q8u_c, q8u_s] = make_q8_w(kExpertSharedK, kExpertSharedInter, 3401U);
        const auto [q8d_c, q8d_s] = make_q8_w(kExpertSharedInter, kExpertSharedK, 3402U);
        const ExpertSharedScales q8_scales{.w_gate_scales = q8g_s, .w_up_scales = q8u_s, .w_down_scales = q8d_s};

        const auto make_rm_u32 = [&](std::vector<std::uint32_t> vals, std::initializer_list<std::uint32_t> dims) {
            return Tensor::from_vector(
                std::move(vals),
                TensorSpec(
                    ttnn::Shape(dims), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                &dev);
        };
        const auto make_rm_u16 = [&](std::vector<std::uint16_t> vals, std::initializer_list<std::uint32_t> dims) {
            return Tensor::from_vector(
                std::move(vals),
                TensorSpec(
                    ttnn::Shape(dims), TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                &dev);
        };
        const auto make_sentinel_gw = [&](std::uint32_t groups) {
            return Tensor::from_vector(
                std::vector<float>(std::size_t{groups} * kRouterProjTile, -55.5F),
                TensorSpec(
                    ttnn::Shape({1U, groups, kRouterProjTile, 1U}),
                    TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{})),
                &dev);
        };
        const auto make_shared_out = [&](bool is_l1) {
            Tensor t = make_dirty_fp32_out(dev, kRouterProjTile, kExpertSharedK);
            return is_l1 ? ttnn::to_memory_config(t, l1_fp32_mc) : t;
        };

        std::vector<std::uint16_t> smap_host(41U * kRouterProjExperts, 0U);
        for (std::uint32_t l = 0U; l < 41U; ++l) {
            for (std::uint32_t e = 0U; e < kRouterProjExperts; ++e) {
                smap_host[l * kRouterProjExperts + e] = static_cast<std::uint16_t>((e * 13U + l * 7U) % 256U);
            }
        }
        const Tensor slot_map = make_rm_u16(smap_host, {41U, kRouterProjExperts});
        std::vector<std::uint32_t> elig_host(41U, 1U);
        elig_host[6] = 0U;
        const Tensor elig = make_rm_u32(elig_host, {41U});
        const TensorSpec lr_spec(
            ttnn::Shape({1U}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        Tensor live_rows = Tensor::from_vector(std::vector<std::uint32_t>{1U}, lr_spec, &dev);
        auto set_live = [&](std::uint32_t m) {
            ttnn::copy_to_device(Tensor::from_vector(std::vector<std::uint32_t>{m}, lr_spec), live_rows);
        };

        // 1. Bitwise parity vs router_proj + route_topk + expert_shared across L1/DRAM, BF16/BFP8_b/Q8Code,
        //    m_live_cap {1, 4, 8, 16}, m_live {1, 2, 4, 6, 16}, G {8, 32, 64, 128}, elig {0, 1}.
        enum class SharedFmt { Bf16, Bfp8, Q8 };
        struct Case {
            const char* name;
            std::uint32_t layer;
            std::uint32_t cap;
            std::uint32_t m_live;
            std::uint32_t groups;
            bool use_l1;
            SharedFmt sfmt;
        };
        const std::vector<Case> cases = {
            {"bf16-l1-cap1-m1-g8", 0U, 1U, 1U, 8U, true, SharedFmt::Bf16},
            {"bf16-dram-cap4-m4-g32", 1U, 4U, 4U, 32U, false, SharedFmt::Bf16},
            {"bfp8-l1-cap4-m2-g32", 2U, 4U, 2U, 32U, true, SharedFmt::Bfp8},
            {"q8-l1-cap1-m1-g8", 3U, 1U, 1U, 8U, true, SharedFmt::Q8},
            {"q8-l1-cap4-m4-g32", 4U, 4U, 4U, 32U, true, SharedFmt::Q8},
            {"bf16-l1-cap4-m4-elig0", 6U, 4U, 4U, 32U, true, SharedFmt::Bf16},
            {"bf16-l1-cap8-m6-g64", 7U, 8U, 6U, 64U, true, SharedFmt::Bf16},
            {"q8-l1-cap16-m16-g128", 8U, 16U, 16U, 128U, true, SharedFmt::Q8},
        };

        for (const auto& tc : cases) {
            CAPTURE(tc.name);
            set_live(tc.m_live);
            const Tensor& x_in = tc.use_l1 ? x_l1_a : x_dram_a;
            const Tensor& wg =
                tc.sfmt == SharedFmt::Bf16 ? wg_bf16_a : (tc.sfmt == SharedFmt::Bfp8 ? wg_bfp8_a : q8g_c);
            const Tensor& wu =
                tc.sfmt == SharedFmt::Bf16 ? wu_bf16_a : (tc.sfmt == SharedFmt::Bfp8 ? wu_bfp8_a : q8u_c);
            const Tensor& wd =
                tc.sfmt == SharedFmt::Bf16 ? wd_bf16_a : (tc.sfmt == SharedFmt::Bfp8 ? wd_bfp8_a : q8d_c);
            const ExpertSharedScales sc = tc.sfmt == SharedFmt::Q8 ? q8_scales : ExpertSharedScales{};
            const ExpertSharedConfig scfg{
                .m_live = tc.m_live,
                .weight_format =
                    tc.sfmt == SharedFmt::Q8 ? std::optional<WeightFormat>(WeightFormat::Q8Code) : std::nullopt,
            };
            const RouteTopkConfig rcfg{.layer = tc.layer, .k = 8U, .m_live_cap = tc.cap};

            // Unfused reference: router_proj + route_topk + expert_shared.
            const Tensor ref_probs = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);
            const Tensor ref_sg = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
            const Tensor ref_picks =
                make_rm_u32(std::vector<std::uint32_t>(41U * tc.cap * 16U, 0xCAFEBABEU), {41U, tc.cap, 16U});
            RouteTopkBTable ref_bt{
                .idx = make_rm_u16(std::vector<std::uint16_t>(tc.groups, 0xBEEFU), {1U, 1U, 1U, tc.groups}),
                .group_weights = make_sentinel_gw(tc.groups),
                .pad_with_last = true,
                .clear_unused_rows = true,
            };
            const Tensor ref_sh = make_shared_out(tc.use_l1);
            router_proj(x_in, w_router_a, ref_probs, ref_sg, {}, live_rows);
            route_topk(ref_probs, live_rows, slot_map, elig, ref_picks, ref_bt, rcfg);
            expert_shared(x_in, wg, wu, wd, ref_sg, ref_sh, scfg, live_rows, sc);

            // Fused 32-core op: router_proj_topk_with_shared.
            const Tensor got_sg = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
            const Tensor got_picks =
                make_rm_u32(std::vector<std::uint32_t>(41U * tc.cap * 16U, 0xCAFEBABEU), {41U, tc.cap, 16U});
            RouteTopkBTable got_bt{
                .idx = make_rm_u16(std::vector<std::uint16_t>(tc.groups, 0xBEEFU), {1U, 1U, 1U, tc.groups}),
                .group_weights = make_sentinel_gw(tc.groups),
                .pad_with_last = true,
                .clear_unused_rows = true,
            };
            const Tensor got_sh = make_shared_out(tc.use_l1);
            router_proj_topk_with_shared(
                x_in,
                w_router_a,
                got_sg,
                live_rows,
                slot_map,
                elig,
                got_picks,
                x_in,
                wg,
                wu,
                wd,
                got_sh,
                got_bt,
                {},
                rcfg,
                scfg,
                sc);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto ref_sg_v = ref_sg.to_vector<float>();
            const auto got_sg_v = got_sg.to_vector<float>();
            CHECK(std::memcmp(ref_sg_v.data(), got_sg_v.data(), ref_sg_v.size() * sizeof(float)) == 0);
            CHECK(ref_picks.to_vector<std::uint32_t>() == got_picks.to_vector<std::uint32_t>());
            CHECK(ref_bt.idx.to_vector<std::uint16_t>() == got_bt.idx.to_vector<std::uint16_t>());
            const auto ref_gw_v = ref_bt.group_weights.to_vector<float>();
            const auto got_gw_v = got_bt.group_weights.to_vector<float>();
            CHECK(std::memcmp(ref_gw_v.data(), got_gw_v.data(), ref_gw_v.size() * sizeof(float)) == 0);
            const auto ref_sh_v = ttnn::to_layout(ref_sh, Layout::ROW_MAJOR).to_vector<float>();
            const auto got_sh_v = ttnn::to_layout(got_sh, Layout::ROW_MAJOR).to_vector<float>();
            CHECK(
                std::memcmp(
                    ref_sh_v.data(), got_sh_v.data(), std::size_t{tc.m_live} * kExpertSharedK * sizeof(float)) == 0);
        }

        // 2. 2-layer swapped-buffer 1-program cache reuse (distinct router weights -> distinct shared_gate,
        //    distinct x_l1, distinct shared weights, distinct shared_out_l1) + zero dynamic allocation.
        set_live(4U);
        const Tensor sg_a = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
        const Tensor sg_b = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
        const Tensor picks_a = make_rm_u32(std::vector<std::uint32_t>(41U * 4U * 16U, 0U), {41U, 4U, 16U});
        const Tensor picks_b = make_rm_u32(std::vector<std::uint32_t>(41U * 4U * 16U, 0U), {41U, 4U, 16U});
        RouteTopkBTable bt_a{
            .idx = make_rm_u16(std::vector<std::uint16_t>(32U, 0xFFFFU), {1U, 1U, 1U, 32U}),
            .group_weights = make_sentinel_gw(32U),
            .pad_with_last = false,
            .clear_unused_rows = true,
        };
        RouteTopkBTable bt_b{
            .idx = make_rm_u16(std::vector<std::uint16_t>(32U, 0xFFFFU), {1U, 1U, 1U, 32U}),
            .group_weights = make_sentinel_gw(32U),
            .pad_with_last = true,
            .clear_unused_rows = true,
        };
        const Tensor sh_a = make_shared_out(true);
        const Tensor sh_b = make_shared_out(true);

        router_proj_topk_with_shared(
            x_l1_a,
            w_router_a,
            sg_a,
            live_rows,
            slot_map,
            elig,
            picks_a,
            x_l1_a,
            wg_bf16_a,
            wu_bf16_a,
            wd_bf16_a,
            sh_a,
            bt_a,
            {},
            {.layer = 0U, .k = 8U, .m_live_cap = 4U},
            {.m_live = 4U});
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const std::size_t entries_after_warm = dev.num_program_cache_entries();

        ttiom::test::dense::expect_no_allocation(dev, [&] {
            router_proj_topk_with_shared(
                x_l1_b,
                w_router_b,
                sg_b,
                live_rows,
                slot_map,
                elig,
                picks_b,
                x_l1_b,
                wg_bf16_b,
                wu_bf16_b,
                wd_bf16_b,
                sh_b,
                bt_b,
                {},
                {.layer = 1U, .k = 8U, .m_live_cap = 4U},
                {.m_live = 4U});
        });
        CHECK(dev.num_program_cache_entries() == entries_after_warm);

        // Verify swapped-buffer layer 1 outputs bitwise against unfused reference.
        const Tensor ref_probs_b = make_dirty_fp32_out(dev, kRouterProjTile, kRouterProjExperts);
        const Tensor ref_sg_b = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
        const Tensor ref_picks_b = make_rm_u32(std::vector<std::uint32_t>(41U * 4U * 16U, 0U), {41U, 4U, 16U});
        RouteTopkBTable ref_bt_b{
            .idx = make_rm_u16(std::vector<std::uint16_t>(32U, 0xFFFFU), {1U, 1U, 1U, 32U}),
            .group_weights = make_sentinel_gw(32U),
            .pad_with_last = true,
            .clear_unused_rows = true,
        };
        const Tensor ref_sh_b = make_shared_out(true);
        router_proj(x_l1_b, w_router_b, ref_probs_b, ref_sg_b, {}, live_rows);
        route_topk(
            ref_probs_b, live_rows, slot_map, elig, ref_picks_b, ref_bt_b, {.layer = 1U, .k = 8U, .m_live_cap = 4U});
        expert_shared(x_l1_b, wg_bf16_b, wu_bf16_b, wd_bf16_b, ref_sg_b, ref_sh_b, {.m_live = 4U}, live_rows);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(picks_b.to_vector<std::uint32_t>() == ref_picks_b.to_vector<std::uint32_t>());
        CHECK(bt_b.idx.to_vector<std::uint16_t>() == ref_bt_b.idx.to_vector<std::uint16_t>());
        const auto got_sh_bv = ttnn::to_layout(sh_b, Layout::ROW_MAJOR).to_vector<float>();
        const auto ref_sh_bv = ttnn::to_layout(ref_sh_b, Layout::ROW_MAJOR).to_vector<float>();
        CHECK(std::memcmp(got_sh_bv.data(), ref_sh_bv.data(), std::size_t{4U} * kExpertSharedK * sizeof(float)) == 0);

        // 3. Trace capture + replay across live_rows {1, 4, 0, 2} and elig {1, 0, 1}.
        Tensor elig_dyn = make_rm_u32(elig_host, {41U});
        const TensorSpec elig_spec(
            ttnn::Shape({41U}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        router_proj_topk_with_shared(
            x_l1_a,
            w_router_a,
            sg_a,
            live_rows,
            slot_map,
            elig_dyn,
            picks_a,
            x_l1_a,
            wg_bf16_a,
            wu_bf16_a,
            wd_bf16_a,
            sh_a,
            bt_a,
            {},
            {.layer = 0U, .k = 8U, .m_live_cap = 4U},
            {.m_live = 4U});
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
        for (const auto [m, e0] :
             std::vector<std::pair<std::uint32_t, std::uint32_t>>{{1U, 1U}, {4U, 1U}, {0U, 1U}, {4U, 0U}, {2U, 1U}}) {
            set_live(m);
            std::vector<std::uint32_t> eh(41U, 1U);
            eh[0] = e0;
            ttnn::copy_to_device(Tensor::from_vector(eh, elig_spec), elig_dyn);
            ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
        }
        ttnn::operations::trace::release_trace(&dev, tid);

        // Verify final trace replay (m=2, elig=1) matches eager bitwise across all outputs.
        const Tensor eager_sg = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
        const Tensor eager_picks = make_rm_u32(std::vector<std::uint32_t>(41U * 4U * 16U, 0U), {41U, 4U, 16U});
        RouteTopkBTable eager_bt{
            .idx = make_rm_u16(std::vector<std::uint16_t>(32U, 0xFFFFU), {1U, 1U, 1U, 32U}),
            .group_weights = make_sentinel_gw(32U),
            .pad_with_last = false,
            .clear_unused_rows = true,
        };
        const Tensor eager_sh = make_shared_out(true);
        router_proj_topk_with_shared(
            x_l1_a,
            w_router_a,
            eager_sg,
            live_rows,
            slot_map,
            elig_dyn,
            eager_picks,
            x_l1_a,
            wg_bf16_a,
            wu_bf16_a,
            wd_bf16_a,
            eager_sh,
            eager_bt,
            {},
            {.layer = 0U, .k = 8U, .m_live_cap = 4U},
            {.m_live = 4U});
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const auto tr_picks = picks_a.to_vector<std::uint32_t>();
        const auto eg_picks = eager_picks.to_vector<std::uint32_t>();
        CHECK(std::equal(tr_picks.begin(), tr_picks.begin() + 2 * 16, eg_picks.begin()));
        CHECK(bt_a.idx.to_vector<std::uint16_t>() == eager_bt.idx.to_vector<std::uint16_t>());
        const auto tr_gw = bt_a.group_weights.to_vector<float>();
        const auto eg_gw = eager_bt.group_weights.to_vector<float>();
        CHECK(std::memcmp(tr_gw.data(), eg_gw.data(), tr_gw.size() * sizeof(float)) == 0);
        const auto tr_sh = ttnn::to_layout(sh_a, Layout::ROW_MAJOR).to_vector<float>();
        const auto eg_sh = ttnn::to_layout(eager_sh, Layout::ROW_MAJOR).to_vector<float>();
        CHECK(std::memcmp(tr_sh.data(), eg_sh.data(), std::size_t{2U} * kExpertSharedK * sizeof(float)) == 0);

        // 4. Cross-op non-aliasing check (shared_out must not alias picks_out or x).
        CHECK_THROWS_AS(
            router_proj_topk_with_shared(
                x_l1_a,
                w_router_a,
                sg_a,
                live_rows,
                slot_map,
                elig,
                picks_a,
                x_l1_a,
                wg_bf16_a,
                wu_bf16_a,
                wd_bf16_a,
                x_l1_a,
                bt_a,
                {},
                {.layer = 0U, .k = 8U, .m_live_cap = 4U},
                {.m_live = 4U}),
            std::invalid_argument);
    }

    TEST_CASE(
        "router_proj_topk_with_gate_up matches sequential bitwise across m_live, elig=0, L1 h_out, shared, trace") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const MemoryConfig l1_bf16_mc = gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16);
        const MemoryConfig l1_fp32_mc = gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32);

        const auto x_host = make_random_bf16_rounded(std::size_t{kRouterProjTile} * kRouterProjK, 4001U, 0.5F);
        const auto w_host = make_merged_router_weight_host(4002U, 0.04F);
        const Tensor x_dram = upload_tile_tensor(dev, x_host, kRouterProjTile, kRouterProjK, DataType::BFLOAT16);
        const Tensor x_l1 = ttnn::to_memory_config(x_dram, l1_bf16_mc);
        const Tensor w_router = pack_device_weight_router_proj(
            dev, upload_tile_tensor(dev, w_host, kRouterProjK, kRouterProjN, DataType::BFLOAT16));

        // 32 small synthetic Bfp4_b slots (K=2048, N=512 -> P = 64*16 = 1024 pages per slot).
        constexpr std::uint32_t kSlots = 32U;
        constexpr std::uint32_t kN = 512U;
        constexpr std::uint32_t kPages = (kRouterProjK / 32U) * (kN / 32U);
        std::mt19937 rng(4003U);
        std::vector<std::uint32_t> wg_words(std::size_t{kSlots} * kPages * kBfp4ExpertGateUpPageWords);
        std::vector<std::uint32_t> wu_words(std::size_t{kSlots} * kPages * kBfp4ExpertGateUpPageWords);
        for (std::uint32_t& w : wg_words) {
            w = (rng() & 0x77777777U) | 0x40404040U;
        }
        for (std::uint32_t& w : wu_words) {
            w = (rng() & 0x77777777U) | 0x40404040U;
        }
        const TensorSpec w_gu_spec(
            ttnn::Shape({1U, kSlots, kPages, kBfp4ExpertGateUpPageWords}),
            TensorLayout(
                DataType::UINT32,
                PageConfig(Layout::ROW_MAJOR),
                MemoryConfig(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, BufferType::DRAM)));
        const Tensor w_routed_gate = Tensor::from_vector(wg_words, w_gu_spec, &dev);
        const Tensor w_routed_up = Tensor::from_vector(wu_words, w_gu_spec, &dev);

        const auto make_rm_u32 = [&](std::vector<std::uint32_t> vals, std::vector<std::uint32_t> shape) {
            return Tensor::from_vector(
                std::move(vals),
                TensorSpec(
                    ttnn::Shape(std::move(shape)),
                    TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                &dev);
        };
        const auto make_rm_u16 = [&](std::vector<std::uint16_t> vals, std::vector<std::uint32_t> shape) {
            return Tensor::from_vector(
                std::move(vals),
                TensorSpec(
                    ttnn::Shape(std::move(shape)),
                    TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                &dev);
        };
        const auto make_gw = [&](std::uint32_t g) {
            return Tensor::from_vector(
                std::vector<float>(std::size_t{g} * 32U, 0.0F),
                TensorSpec(
                    ttnn::Shape({1U, g, 32U, 1U}),
                    TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{})),
                &dev);
        };
        const auto make_h_l1 = [&](std::uint32_t g) {
            const MemoryConfig mc(
                tt::tt_metal::TensorMemoryLayout::BLOCK_SHARDED,
                BufferType::L1,
                tt::tt_metal::ShardSpec(
                    tt::tt_metal::CoreRangeSet(
                        tt::tt_metal::CoreRange(tt::tt_metal::CoreCoord{0, 0}, tt::tt_metal::CoreCoord{7, 7})),
                    {(g / 8U) * 32U, kN / 8U},
                    tt::tt_metal::ShardOrientation::ROW_MAJOR));
            const Tensor h_dram = Tensor::from_vector(
                std::vector<bfloat16>(std::size_t{g} * 32U * kN, bfloat16(-2.5F)),
                TensorSpec(
                    ttnn::Shape({1U, g, 32U, kN}),
                    TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig{})),
                &dev);
            return ttnn::to_memory_config(h_dram, mc);
        };
        const auto read_h_bits = [&](const Tensor& h_l1) {
            const Tensor h_dram = ttnn::to_memory_config(h_l1, MemoryConfig{});
            const auto vals = ttnn::to_layout(h_dram, Layout::ROW_MAJOR).to_vector<bfloat16>();
            std::vector<std::uint16_t> bits(vals.size());
            for (std::size_t i = 0U; i < vals.size(); ++i) {
                bits[i] = std::bit_cast<std::uint16_t>(vals[i]);
            }
            return bits;
        };

        std::vector<std::uint16_t> smap_host(41U * 256U, 0U);
        for (std::uint32_t l = 0U; l < 41U; ++l) {
            for (std::uint32_t e = 0U; e < 256U; ++e) {
                smap_host[l * 256U + e] = static_cast<std::uint16_t>((e + l * 3U) % kSlots);
            }
        }
        const Tensor slot_map = make_rm_u16(smap_host, {41U, 256U});
        const TensorSpec live_spec(
            ttnn::Shape({1U}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        Tensor live_rows = make_rm_u32({1U}, {1U});
        auto set_live = [&](std::uint32_t m) {
            ttnn::copy_to_device(Tensor::from_vector(std::vector<std::uint32_t>{m}, live_spec), live_rows);
        };

        // 1. Schedule A (80c): bitwise parity vs sequential router_proj_topk + bfp4_expert_gate_up across
        // m_live={1,4,16}.
        for (const auto [m_live, m_cap, G] : std::vector<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>>{
                 {1U, 1U, 8U}, {4U, 4U, 32U}, {16U, 16U, 64U}}) {
            set_live(m_live);
            const Tensor elig = make_rm_u32(std::vector<std::uint32_t>(41U, 1U), {41U});

            const Tensor ref_sg = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
            const Tensor ref_picks = make_rm_u32(std::vector<std::uint32_t>(41U * m_cap * 16U, 0U), {41U, m_cap, 16U});
            RouteTopkBTable ref_bt{
                .idx = make_rm_u16(std::vector<std::uint16_t>(G, 0xFFFFU), {1U, 1U, 1U, G}),
                .group_weights = make_gw(G),
                .pad_with_last = false,
                .clear_unused_rows = false,
            };
            const Tensor ref_h = make_h_l1(G);
            router_proj_topk(
                x_l1,
                w_router,
                ref_sg,
                live_rows,
                slot_map,
                elig,
                ref_picks,
                ref_bt,
                {},
                {.layer = 0U, .k = 8U, .m_live_cap = m_cap});
            bfp4_expert_gate_up(
                x_l1, w_routed_gate, w_routed_up, ref_bt.idx, ref_bt.group_weights, ref_h, {}, live_rows);

            const Tensor got_sg = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
            const Tensor got_picks = make_rm_u32(std::vector<std::uint32_t>(41U * m_cap * 16U, 0U), {41U, m_cap, 16U});
            RouteTopkBTable got_bt{
                .idx = make_rm_u16(std::vector<std::uint16_t>(G, 0xFFFFU), {1U, 1U, 1U, G}),
                .group_weights = make_gw(G),
                .pad_with_last = false,
                .clear_unused_rows = false,
            };
            const Tensor got_h = make_h_l1(G);
            router_proj_topk_with_gate_up(
                x_l1,
                w_router,
                got_sg,
                live_rows,
                slot_map,
                elig,
                got_picks,
                got_bt,
                x_l1,
                w_routed_gate,
                w_routed_up,
                got_h,
                {},
                {.layer = 0U, .k = 8U, .m_live_cap = m_cap},
                {});
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            CHECK_MESSAGE(got_picks.to_vector<std::uint32_t>() == ref_picks.to_vector<std::uint32_t>(), "m=" << m_live);
            CHECK_MESSAGE(
                got_bt.idx.to_vector<std::uint16_t>() == ref_bt.idx.to_vector<std::uint16_t>(), "m=" << m_live);
            CHECK_MESSAGE(read_h_bits(got_h) == read_h_bits(ref_h), "m=" << m_live);
        }

        // 2. Schedule B (96c with expert_shared): bitwise parity vs sequential + trace replay with elig=0 / m_live=0.
        const auto pack_nmajor = [&](const Tensor& w_inter, std::uint32_t k, std::uint32_t n) {
            const DenseStreamPlan plan =
                plan_dense_stream(k, n, info, DenseStreamConfig{}, DataType::BFLOAT16, w_inter.dtype());
            const std::size_t tb = detail::dense_stream_tile_bytes(w_inter.dtype());
            const Tensor cpu_t = w_inter.cpu();
            std::vector<std::byte> raw(std::size_t{plan.kt} * plan.banks * plan.nt_per_bank * tb, std::byte{0});
            const auto span = std::as_bytes(tt::tt_metal::host_buffer::get_as<bfloat16>(cpu_t));
            std::memcpy(raw.data(), span.data(), span.size());
            pack_bank_local_nmajor_inplace(raw, tb, plan.kt, plan.nt, plan.banks);
            const MemoryConfig mc = weight_memory_config(plan, dev);
            const ttnn::Shape shape({1U, 1U, plan.nt_per_bank * 32U, plan.banks * plan.k});
            const TensorSpec spec(shape, TensorLayout(w_inter.dtype(), PageConfig(Layout::TILE), mc));
            std::vector<bfloat16> typed(raw.size() / sizeof(bfloat16));
            std::memcpy(typed.data(), raw.data(), raw.size());
            return Tensor(tt::tt_metal::HostBuffer(std::move(typed)), spec).to_device(&dev, mc);
        };
        const Tensor wg_sh = pack_nmajor(
            upload_tile_tensor(
                dev,
                make_random_bf16_rounded(std::size_t{kExpertSharedK} * kExpertSharedInter, 4010U, 0.05F),
                kExpertSharedK,
                kExpertSharedInter,
                DataType::BFLOAT16),
            kExpertSharedK,
            kExpertSharedInter);
        const Tensor wu_sh = pack_nmajor(
            upload_tile_tensor(
                dev,
                make_random_bf16_rounded(std::size_t{kExpertSharedK} * kExpertSharedInter, 4011U, 0.05F),
                kExpertSharedK,
                kExpertSharedInter,
                DataType::BFLOAT16),
            kExpertSharedK,
            kExpertSharedInter);
        const Tensor wd_sh = pack_nmajor(
            upload_tile_tensor(
                dev,
                make_random_bf16_rounded(std::size_t{kExpertSharedInter} * kExpertSharedK, 4012U, 0.05F),
                kExpertSharedInter,
                kExpertSharedK,
                DataType::BFLOAT16),
            kExpertSharedInter,
            kExpertSharedK);

        set_live(1U);
        const TensorSpec elig_spec(
            ttnn::Shape({41U}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        Tensor elig_dyn = make_rm_u32(std::vector<std::uint32_t>(41U, 1U), {41U});

        const Tensor sh_ref = ttnn::to_memory_config(make_dirty_fp32_out(dev, 32U, kExpertSharedK), l1_fp32_mc);
        const Tensor sh_got = ttnn::to_memory_config(make_dirty_fp32_out(dev, 32U, kExpertSharedK), l1_fp32_mc);
        const Tensor sg_ref = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
        const Tensor sg_got = make_dirty_fp32_out(dev, kRouterProjTile, 1U);
        const Tensor picks_ref = make_rm_u32(std::vector<std::uint32_t>(41U * 16U, 0U), {41U, 1U, 16U});
        const Tensor picks_got = make_rm_u32(std::vector<std::uint32_t>(41U * 16U, 0U), {41U, 1U, 16U});
        RouteTopkBTable bt_ref{
            .idx = make_rm_u16(std::vector<std::uint16_t>(8U, 0xFFFFU), {1U, 1U, 1U, 8U}),
            .group_weights = make_gw(8U),
            .pad_with_last = false,
            .clear_unused_rows = false,
        };
        RouteTopkBTable bt_got{
            .idx = make_rm_u16(std::vector<std::uint16_t>(8U, 0xFFFFU), {1U, 1U, 1U, 8U}),
            .group_weights = make_gw(8U),
            .pad_with_last = false,
            .clear_unused_rows = false,
        };
        const Tensor h_ref = make_h_l1(8U);
        const Tensor h_got = make_h_l1(8U);

        router_proj_topk_with_shared(
            x_l1,
            w_router,
            sg_ref,
            live_rows,
            slot_map,
            elig_dyn,
            picks_ref,
            x_l1,
            wg_sh,
            wu_sh,
            wd_sh,
            sh_ref,
            bt_ref,
            {},
            {.layer = 0U, .k = 8U, .m_live_cap = 1U},
            {.m_live = 1U});
        bfp4_expert_gate_up(x_l1, w_routed_gate, w_routed_up, bt_ref.idx, bt_ref.group_weights, h_ref, {}, live_rows);

        const RouterProjSharedInputs sh_in{
            .x = &x_l1, .w_gate = &wg_sh, .w_up = &wu_sh, .w_down = &wd_sh, .out = &sh_got, .cfg = {.m_live = 1U}};
        router_proj_topk_with_gate_up(
            x_l1,
            w_router,
            sg_got,
            live_rows,
            slot_map,
            elig_dyn,
            picks_got,
            bt_got,
            x_l1,
            w_routed_gate,
            w_routed_up,
            h_got,
            {},
            {.layer = 0U, .k = 8U, .m_live_cap = 1U},
            {},
            &sh_in);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

        CHECK(picks_got.to_vector<std::uint32_t>() == picks_ref.to_vector<std::uint32_t>());
        CHECK(bt_got.idx.to_vector<std::uint16_t>() == bt_ref.idx.to_vector<std::uint16_t>());
        CHECK(read_h_bits(h_got) == read_h_bits(h_ref));
        const auto sh_ref_v =
            ttnn::to_layout(ttnn::to_memory_config(sh_ref, MemoryConfig{}), Layout::ROW_MAJOR).to_vector<float>();
        const auto sh_got_v =
            ttnn::to_layout(ttnn::to_memory_config(sh_got, MemoryConfig{}), Layout::ROW_MAJOR).to_vector<float>();
        CHECK(std::memcmp(sh_got_v.data(), sh_ref_v.data(), std::size_t{kExpertSharedK} * sizeof(float)) == 0);

        // 3. Trace capture + replay cycling elig={1, 0, 1} and live_rows={1, 0, 1} (no semaphore leak / deadlock).
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        router_proj_topk_with_gate_up(
            x_l1,
            w_router,
            sg_got,
            live_rows,
            slot_map,
            elig_dyn,
            picks_got,
            bt_got,
            x_l1,
            w_routed_gate,
            w_routed_up,
            h_got,
            {},
            {.layer = 0U, .k = 8U, .m_live_cap = 1U},
            {},
            &sh_in);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
        for (const auto [m, e0] :
             std::vector<std::pair<std::uint32_t, std::uint32_t>>{{1U, 1U}, {1U, 0U}, {0U, 1U}, {1U, 1U}}) {
            set_live(m);
            std::vector<std::uint32_t> eh(41U, 1U);
            eh[0] = e0;
            ttnn::copy_to_device(Tensor::from_vector(eh, elig_spec), elig_dyn);
            ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
        }
        ttnn::operations::trace::release_trace(&dev, tid);
        CHECK(read_h_bits(h_got) == read_h_bits(h_ref));
    }
}
