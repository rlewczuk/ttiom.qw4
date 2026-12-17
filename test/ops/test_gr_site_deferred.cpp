// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "device_fixture.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ops/gr_site_deferred/plan.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/gr_site_deferred.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/gr_write_norm.hpp"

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

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_gr_site_deferred builds valid p150a plan across modes, emit_inject, and formats") {
        const auto dev = p150a_device();

        for (const auto mode :
             {GrSiteDeferredMode::WriteNormDown,
              GrSiteDeferredMode::WriteNormDownFfnCombine,
              GrSiteDeferredMode::NormDownOnly}) {
            for (const bool emit_inject : {true, false}) {
                const std::uint32_t n = emit_inject ? 288U : 256U;
                for (const auto& [dt, fmt] : std::vector<std::pair<DataType, WeightFormat>>{
                         {DataType::BFLOAT16, WeightFormat::Bf16},
                         {DataType::BFLOAT8_B, WeightFormat::Bfp8B},
                         {DataType::BFLOAT4_B, WeightFormat::Bfp4B},
                     }) {
                    GrSiteDeferredConfig cfg;
                    cfg.mode = mode;
                    cfg.emit_inject = emit_inject;
                    cfg.weight_format = fmt;
                    const auto p = detail::plan_gr_site_deferred(8192, n, dev, cfg, dt);

                    CHECK(p.k == 8192);
                    CHECK(p.n == n);
                    CHECK(p.kt == 256);
                    CHECK(p.nt == n / 32);
                    CHECK(p.stream_width == 2048);
                    CHECK(p.banks == 8);
                    CHECK(p.cores_per_bank == 8);
                    CHECK(p.total_cores == 64);
                    CHECK(p.workers_per_stream == 16);
                    CHECK(p.kt_per_bank == 32);
                    CHECK(p.kt_per_worker == 4);
                    CHECK(p.chunks_per_worker == 1);
                    CHECK(p.blk_k == 4);
                    CHECK(p.ring_depth == 9);
                    CHECK(p.cb_bytes <= dev.l1_available_bytes);
                    CHECK(p.cb_bytes < (1024ULL << 10));
                    CHECK(p.cores.size() == 64);
                    CHECK(p.down_reducer_cores.size() == p.nt);
                    for (std::uint32_t s = 0; s < 4; ++s) {
                        CHECK(p.stream_down_reducers[s].size() == p.nt);
                    }
                    CHECK(p.post_cores.size() == 4);

                    for (std::uint32_t cid = 0; cid < 64; ++cid) {
                        CHECK(p.core_bank[cid] == cid / 8);
                        CHECK(p.core_k_start[cid] == cid * 4);
                        CHECK(p.core_bank_k_start[cid] == (cid % 8) * 4);
                        CHECK(p.core_stream[cid] == cid / 16);
                        CHECK(p.core_stream_slot[cid] == cid % 16);
                    }
                    for (std::uint32_t s = 0; s < 4; ++s) {
                        const std::uint32_t sr_cid = s * 16U + p.stream_reducer_slots[s];
                        CHECK(p.stream_reducer_slots[s] < 16U);
                        CHECK(p.stream_reducer_cores[s] == p.cores[sr_cid]);
                        CHECK(p.core_reduce_n[sr_cid] < 0);
                    }

                    std::array<std::set<std::int32_t>, 4> assigned;
                    for (std::uint32_t cid = 0; cid < 64; ++cid) {
                        if (p.core_reduce_n[cid] >= 0) {
                            REQUIRE(p.core_reduce_s[cid] >= 0);
                            REQUIRE(p.core_reduce_s[cid] < 4);
                            assigned[static_cast<std::size_t>(p.core_reduce_s[cid])].insert(p.core_reduce_n[cid]);
                        }
                    }
                    for (std::uint32_t s = 0; s < 4; ++s) {
                        CHECK(assigned[s].size() == p.nt);
                    }
                }
            }
        }
    }

    TEST_CASE("plan_gr_site_deferred validates Q8Code hook, eps, shapes, and L1 budget") {
        const auto dev = p150a_device();

        {
            GrSiteDeferredConfig cfg;
            cfg.weight_format = WeightFormat::Q8Code;
            const auto p = detail::plan_gr_site_deferred(8192, 288, dev, cfg, DataType::BFLOAT8_B);
            CHECK(p.weight_format == WeightFormat::Q8Code);
            CHECK_THROWS_AS(
                detail::plan_gr_site_deferred(8192, 288, dev, cfg, DataType::BFLOAT16), std::invalid_argument);
        }

        CHECK_THROWS_AS(detail::plan_gr_site_deferred(0, 288, dev), std::invalid_argument);
        CHECK_THROWS_AS(detail::plan_gr_site_deferred(8192, 256, dev), std::invalid_argument);
        {
            GrSiteDeferredConfig cfg;
            cfg.emit_inject = false;
            CHECK_THROWS_AS(detail::plan_gr_site_deferred(8192, 288, dev, cfg), std::invalid_argument);
        }
        {
            GrSiteDeferredConfig cfg;
            cfg.eps = 0.0f;
            CHECK_THROWS_AS(detail::plan_gr_site_deferred(8192, 288, dev, cfg), std::invalid_argument);
            cfg.eps = -1e-6f;
            CHECK_THROWS_AS(detail::plan_gr_site_deferred(8192, 288, dev, cfg), std::invalid_argument);
            cfg.eps = std::numeric_limits<float>::quiet_NaN();
            CHECK_THROWS_AS(detail::plan_gr_site_deferred(8192, 288, dev, cfg), std::invalid_argument);
        }

        {
            auto tight = dev;
            tight.l1_available_bytes = 128ULL << 10;
            CHECK_THROWS_AS(detail::plan_gr_site_deferred(8192, 288, tight), std::invalid_argument);
        }

        {
            auto small = dev;
            small.grid_y = 3;
            CHECK_THROWS_AS(detail::plan_gr_site_deferred(8192, 288, small), std::invalid_argument);
        }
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

std::vector<float> make_random_floats(std::size_t n, std::uint32_t seed, float scale = 0.05F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, scale);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

float round_bf16(float x) { return static_cast<float>(bfloat16(x)); }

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

Tensor pack_device_weight_gr_down(
    ttnn::MeshDevice& dev, const Tensor& w_interleaved, std::uint32_t k, std::uint32_t n) {
    const auto info = dense_stream_device_info(dev);
    const std::size_t tile_bytes = detail::dense_stream_tile_bytes(w_interleaved.dtype());
    std::vector<std::byte> raw = extract_raw_tile_bytes(w_interleaved);
    pack_gr_down_inplace(raw, tile_bytes, k / 32U, n / 32U, info.banks);
    const MemoryConfig w_mc = gr_down_weight_memory_config(k, n, w_interleaved.dtype(), dev);
    return upload_raw_tile_bytes(dev, std::move(raw), ttnn::Shape({1, 1, n, k}), w_interleaved.dtype(), w_mc);
}

Tensor make_live_rows_table(ttnn::MeshDevice& dev, std::uint32_t m_live, BufferType buf_type = BufferType::L1) {
    const MemoryConfig mc(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, buf_type);
    const TensorSpec spec(ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), mc));
    return Tensor::from_vector(std::vector<std::uint32_t>{m_live}, spec, &dev);
}

Tensor make_replicated_post_l1(
    ttnn::MeshDevice& dev, const std::vector<float>& post_32x32, const DenseStreamDeviceInfo& info) {
    std::vector<float> rep(4U * 32U * 32U, 0.0F);
    for (std::uint32_t p = 0; p < 4U; ++p) {
        std::copy(post_32x32.begin(), post_32x32.end(), rep.begin() + static_cast<std::ptrdiff_t>(p * 32U * 32U));
    }
    return upload_tile_tensor(dev, rep, 128U, 32U, DataType::FLOAT32, gr_write_norm_post_l1_memory_config(info));
}

struct HostSiteRef {
    std::vector<float> rprime;  // [m_live, 8192]
    std::vector<float> xn;      // [m_live, 8192]
    std::vector<float> act;     // [m_live, 256]
    std::vector<float> post;    // [m_live, 32]
};

HostSiteRef host_gr_site_ref(
    const std::vector<float>& res,
    const std::vector<float>& y,
    const std::vector<float>& shared_y,
    const std::vector<float>& post_in,
    const std::vector<float>& norm_w,
    const std::vector<float>& w_down_folded,
    GrSiteDeferredMode mode,
    bool emit_inject,
    float eps,
    bool zero_centred,
    std::uint32_t m_live) {
    constexpr std::uint32_t K = 8192;
    constexpr std::uint32_t G = 2048;
    const std::uint32_t N = emit_inject ? 288U : 256U;
    const bool has_write = detail::gr_site_deferred_has_write(mode);
    const bool has_combine = detail::gr_site_deferred_has_ffn_combine(mode);

    HostSiteRef out;
    out.rprime.resize(std::size_t{m_live} * K, 0.0F);
    out.xn.resize(std::size_t{m_live} * K, 0.0F);
    out.act.resize(std::size_t{m_live} * 256U, 0.0F);
    if (emit_inject) {
        out.post.resize(std::size_t{m_live} * 32U, 0.0F);
    }

    for (std::uint32_t r = 0; r < m_live; ++r) {
        for (std::uint32_t s = 0; s < 4U; ++s) {
            const double p_s = has_write ? static_cast<double>(post_in[std::size_t{r} * 32U + s]) : 0.0;
            double ss = 0.0;
            for (std::uint32_t j = 0; j < G; ++j) {
                const std::size_t idx = std::size_t{r} * K + s * G + j;
                double rp = static_cast<double>(res[idx]);
                if (has_write) {
                    double yv = static_cast<double>(y[std::size_t{r} * G + j]);
                    if (has_combine) {
                        const float comb = round_bf16(y[std::size_t{r} * G + j] + shared_y[std::size_t{r} * G + j]);
                        yv = static_cast<double>(comb);
                    }
                    rp = p_s * yv + rp;
                }
                out.rprime[idx] = static_cast<float>(rp);
                ss += rp * rp;
            }
            const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(G) + static_cast<double>(eps));
            for (std::uint32_t j = 0; j < G; ++j) {
                const std::size_t idx = std::size_t{r} * K + s * G + j;
                const double w = static_cast<double>(round_bf16(norm_w[s * G + j]));
                const double scale = zero_centred ? (1.0 + w) : w;
                out.xn[idx] = static_cast<float>(static_cast<double>(out.rprime[idx]) * inv_rms * scale);
            }
        }

        for (std::uint32_t c = 0; c < N; ++c) {
            double acc = 0.0;
            for (std::uint32_t i = 0; i < K; ++i) {
                acc += static_cast<double>(out.xn[std::size_t{r} * K + i]) *
                       static_cast<double>(w_down_folded[std::size_t{i} * N + c]);
            }
            const double sig = 1.0 / (1.0 + std::exp(-acc));
            if (c < 256U) {
                out.act[std::size_t{r} * 256U + c] = static_cast<float>(acc * sig);
            } else if (emit_inject) {
                out.post[std::size_t{r} * 32U + (c - 256U)] = static_cast<float>(2.0 * sig);
            }
        }
    }
    return out;
}

double max_abs_diff_rows(
    const std::vector<float>& got,
    const std::vector<float>& ref,
    std::uint32_t m_live,
    std::uint32_t stride,
    std::uint32_t cols) {
    double m = 0.0;
    for (std::uint32_t r = 0; r < m_live; ++r) {
        for (std::uint32_t c = 0; c < cols; ++c) {
            const double g = static_cast<double>(got[std::size_t{r} * stride + c]);
            const double e = static_cast<double>(ref[std::size_t{r} * stride + c]);
            REQUIRE(std::isfinite(g));
            m = std::max(m, std::abs(g - e));
        }
    }
    return m;
}

double rel_l2_rows(
    const std::vector<float>& got,
    const std::vector<float>& ref,
    std::uint32_t m_live,
    std::uint32_t stride,
    std::uint32_t cols) {
    double num = 0.0;
    double den = 0.0;
    for (std::uint32_t r = 0; r < m_live; ++r) {
        for (std::uint32_t c = 0; c < cols; ++c) {
            const double g = static_cast<double>(got[std::size_t{r} * stride + c]);
            const double e = static_cast<double>(ref[std::size_t{r} * stride + c]);
            REQUIRE(std::isfinite(g));
            const double d = g - e;
            num += d * d;
            den += e * e;
        }
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("gr_site_deferred modes and emit_inject match FP64 reference across M_live") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t G = 2048;
        const auto res_host = make_random_floats(32U * K, 101, 0.5F);
        const auto y_host = make_random_floats(32U * G, 102, 0.3F);
        const auto sh_host = make_random_floats(32U * G, 103, 0.2F);
        auto post_in_host = make_random_floats(32U * 32U, 104, 0.5F);
        for (std::uint32_t r = 0; r < 32U; ++r) {
            for (std::uint32_t s = 0; s < 4U; ++s) {
                post_in_host[r * 32U + s] = 0.5F + 0.25F * static_cast<float>(s) + 0.01F * static_cast<float>(r);
            }
        }
        const auto norm_w_host = make_random_floats(32U * K, 105, 0.1F);

        const Tensor res_dev = upload_tile_tensor(dev, res_host, 32U, K, DataType::FLOAT32);
        const Tensor y_dev_l1 = upload_tile_tensor(
            dev, y_host, 32U, G, DataType::FLOAT32, gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32));
        const Tensor sh_dev_l1 = upload_tile_tensor(
            dev, sh_host, 32U, G, DataType::FLOAT32, gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32));
        const Tensor post_in_l1 = make_replicated_post_l1(dev, post_in_host, info);
        const Tensor norm_w_dev = upload_tile_tensor(dev, norm_w_host, 32U, K, DataType::BFLOAT16);

        double worst_rp_abs = 0.0;
        double worst_xn_abs = 0.0;
        double worst_xn_rel = 0.0;
        double worst_act_abs = 0.0;
        double worst_act_rel = 0.0;
        double worst_post_abs = 0.0;
        double worst_post_rel = 0.0;

        for (const bool emit_inject : {true, false}) {
            const std::uint32_t N = emit_inject ? 288U : 256U;
            const auto w_host = make_random_floats(K * N, emit_inject ? 201U : 202U, 0.02F);
            const Tensor w_interleaved = upload_tile_tensor(dev, w_host, K, N, DataType::BFLOAT16);
            const Tensor w_packed = pack_device_weight_gr_down(dev, w_interleaved, K, N);
            const auto w_quant = read_row_major_fp32(w_interleaved);

            for (const auto mode :
                 {GrSiteDeferredMode::WriteNormDown,
                  GrSiteDeferredMode::WriteNormDownFfnCombine,
                  GrSiteDeferredMode::NormDownOnly}) {
                const bool has_write = detail::gr_site_deferred_has_write(mode);
                const bool has_combine = detail::gr_site_deferred_has_ffn_combine(mode);

                for (const std::uint32_t m_live : {1U, 2U, 4U, 32U}) {
                    const Tensor lr = make_live_rows_table(dev, m_live, BufferType::L1);
                    const std::optional<Tensor> res_out =
                        has_write ? std::optional<Tensor>(upload_tile_tensor(
                                        dev, std::vector<float>(32U * K, 0.0F), 32U, K, DataType::FLOAT32))
                                  : std::nullopt;
                    const Tensor xn_out = upload_tile_tensor(
                        dev,
                        std::vector<float>(32U * K, 0.0F),
                        32U,
                        K,
                        DataType::FLOAT32,
                        gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c));
                    const Tensor act_out = upload_tile_tensor(
                        dev,
                        std::vector<float>(32U * 256U, 0.0F),
                        32U,
                        256U,
                        DataType::FLOAT32,
                        gr_down_act_l1_memory_config(info));
                    const std::optional<Tensor> post_out = emit_inject ? std::optional<Tensor>(upload_tile_tensor(
                                                                             dev,
                                                                             std::vector<float>(128U * 32U, 0.0F),
                                                                             128U,
                                                                             32U,
                                                                             DataType::FLOAT32,
                                                                             gr_down_post_l1_memory_config(info)))
                                                                       : std::nullopt;

                    GrSiteDeferredConfig cfg;
                    cfg.mode = mode;
                    cfg.emit_inject = emit_inject;
                    cfg.fidelity = MathFidelity::HiFi4;

                    gr_site_deferred(
                        res_dev,
                        has_write ? std::optional<Tensor>(y_dev_l1) : std::nullopt,
                        has_combine ? std::optional<Tensor>(sh_dev_l1) : std::nullopt,
                        has_write ? std::optional<Tensor>(post_in_l1) : std::nullopt,
                        norm_w_dev,
                        w_packed,
                        res_out,
                        xn_out,
                        act_out,
                        post_out,
                        cfg,
                        lr);

                    const auto ref = host_gr_site_ref(
                        res_host,
                        y_host,
                        sh_host,
                        post_in_host,
                        norm_w_host,
                        w_quant,
                        mode,
                        emit_inject,
                        cfg.eps,
                        cfg.zero_centred,
                        m_live);

                    if (has_write) {
                        const auto got_rp = read_row_major_fp32(*res_out);
                        const double rp_abs = max_abs_diff_rows(got_rp, ref.rprime, m_live, K, K);
                        worst_rp_abs = std::max(worst_rp_abs, rp_abs);
                        CHECK(rp_abs < 1e-5);
                    }

                    const auto got_xn = read_row_major_fp32(xn_out);
                    const double xn_abs = max_abs_diff_rows(got_xn, ref.xn, m_live, K, K);
                    const double xn_rel = rel_l2_rows(got_xn, ref.xn, m_live, K, K);
                    worst_xn_abs = std::max(worst_xn_abs, xn_abs);
                    worst_xn_rel = std::max(worst_xn_rel, xn_rel);
                    CHECK(xn_abs < 1e-4);
                    CHECK(xn_rel < 1e-5);

                    const auto got_act = read_row_major_fp32(act_out);
                    const double act_abs = max_abs_diff_rows(got_act, ref.act, m_live, 256U, 256U);
                    const double act_rel = rel_l2_rows(got_act, ref.act, m_live, 256U, 256U);
                    worst_act_abs = std::max(worst_act_abs, act_abs);
                    worst_act_rel = std::max(worst_act_rel, act_rel);
                    CHECK(act_rel < 5e-3);

                    if (emit_inject) {
                        const auto got_post = read_row_major_fp32(*post_out);
                        // Verify all 4 L1 replicas are bitwise identical on live rows and match FP64 ref.
                        for (std::uint32_t p = 1; p < 4U; ++p) {
                            for (std::uint32_t r = 0; r < m_live; ++r) {
                                for (std::uint32_t c = 0; c < 4U; ++c) {
                                    CHECK(
                                        got_post[std::size_t{p * 32U + r} * 32U + c] ==
                                        got_post[std::size_t{r} * 32U + c]);
                                }
                            }
                        }
                        const double post_abs = max_abs_diff_rows(got_post, ref.post, m_live, 32U, 4U);
                        const double post_rel = rel_l2_rows(got_post, ref.post, m_live, 32U, 4U);
                        worst_post_abs = std::max(worst_post_abs, post_abs);
                        worst_post_rel = std::max(worst_post_rel, post_rel);
                        CHECK(post_abs < 5e-3);
                    }
                }
            }
        }
        MESSAGE(
            "gr_site_deferred vs FP64 ref (bf16/HiFi4, worst across modes/emit_inject/M_live): "
            "r' max_abs="
            << worst_rp_abs << " xn max_abs=" << worst_xn_abs << " rel_l2=" << worst_xn_rel
            << " act max_abs=" << worst_act_abs << " rel_l2=" << worst_act_rel << " post max_abs=" << worst_post_abs
            << " rel_l2=" << worst_post_rel);
    }

    TEST_CASE("bitwise r' vs gr_write_norm and bounded delta vs 2-op gr_write_norm + gr_down chain") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t G = 2048;
        constexpr std::uint32_t N = 288;
        const auto res_host = make_random_floats(32U * K, 301, 0.7F);
        const auto y_host = make_random_floats(32U * G, 302, 0.4F);
        const auto sh_host = make_random_floats(32U * G, 303, 0.3F);
        auto post_in_host = make_random_floats(32U * 32U, 304, 0.5F);
        for (std::uint32_t r = 0; r < 32U; ++r) {
            for (std::uint32_t s = 0; s < 4U; ++s) {
                post_in_host[r * 32U + s] = 0.4F + 0.3F * static_cast<float>(s);
            }
        }
        const auto norm_w_host = make_random_floats(32U * K, 305, 0.15F);
        const auto w_host = make_random_floats(K * N, 306, 0.02F);

        const Tensor res_dev = upload_tile_tensor(dev, res_host, 32U, K, DataType::FLOAT32);
        const Tensor y_dev = upload_tile_tensor(
            dev, y_host, 32U, G, DataType::FLOAT32, gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32));
        const Tensor sh_dev = upload_tile_tensor(
            dev, sh_host, 32U, G, DataType::FLOAT32, gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32));
        const Tensor post_in_dev = make_replicated_post_l1(dev, post_in_host, info);
        const Tensor norm_w_dev = upload_tile_tensor(dev, norm_w_host, 32U, K, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_host, K, N, DataType::BFLOAT16);
        const Tensor w_packed = pack_device_weight_gr_down(dev, w_inter, K, N);

        for (const auto mode : {GrSiteDeferredMode::WriteNormDown, GrSiteDeferredMode::WriteNormDownFfnCombine}) {
            const bool is_comb = (mode == GrSiteDeferredMode::WriteNormDownFfnCombine);
            const auto gwn_mode = is_comb ? GrWriteNormMode::WriteNormFfnCombine : GrWriteNormMode::WriteNorm;

            for (const std::uint32_t m_live : {1U, 32U}) {
                const Tensor lr = make_live_rows_table(dev, m_live, BufferType::L1);

                // 1. Run 2-op chain: gr_write_norm + gr_down.
                const Tensor rp_2op =
                    upload_tile_tensor(dev, std::vector<float>(32U * K, 0.0F), 32U, K, DataType::FLOAT32);
                const Tensor xn_2op = upload_tile_tensor(
                    dev,
                    std::vector<float>(32U * K, 0.0F),
                    32U,
                    K,
                    DataType::FLOAT32,
                    gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c));
                const Tensor act_2op = upload_tile_tensor(
                    dev,
                    std::vector<float>(32U * 256U, 0.0F),
                    32U,
                    256U,
                    DataType::FLOAT32,
                    gr_down_act_l1_memory_config(info));
                const Tensor post_2op = upload_tile_tensor(
                    dev,
                    std::vector<float>(128U * 32U, 0.0F),
                    128U,
                    32U,
                    DataType::FLOAT32,
                    gr_down_post_l1_memory_config(info));

                gr_write_norm(
                    res_dev,
                    y_dev,
                    is_comb ? std::optional<Tensor>(sh_dev) : std::nullopt,
                    post_in_dev,
                    norm_w_dev,
                    rp_2op,
                    xn_2op,
                    GrWriteNormConfig{.mode = gwn_mode, .eps = 1e-6f, .zero_centred = true},
                    lr);
                gr_down(
                    xn_2op,
                    w_packed,
                    act_2op,
                    post_2op,
                    GrDownConfig{.emit_inject = true, .fidelity = MathFidelity::HiFi4},
                    lr);

                // 2. Run 1-op gr_site_deferred.
                const Tensor rp_1op =
                    upload_tile_tensor(dev, std::vector<float>(32U * K, 0.0F), 32U, K, DataType::FLOAT32);
                const Tensor xn_1op = upload_tile_tensor(
                    dev,
                    std::vector<float>(32U * K, 0.0F),
                    32U,
                    K,
                    DataType::FLOAT32,
                    gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c));
                const Tensor act_1op = upload_tile_tensor(
                    dev,
                    std::vector<float>(32U * 256U, 0.0F),
                    32U,
                    256U,
                    DataType::FLOAT32,
                    gr_down_act_l1_memory_config(info));
                const Tensor post_1op = upload_tile_tensor(
                    dev,
                    std::vector<float>(128U * 32U, 0.0F),
                    128U,
                    32U,
                    DataType::FLOAT32,
                    gr_down_post_l1_memory_config(info));

                gr_site_deferred(
                    res_dev,
                    y_dev,
                    is_comb ? std::optional<Tensor>(sh_dev) : std::nullopt,
                    post_in_dev,
                    norm_w_dev,
                    w_packed,
                    rp_1op,
                    xn_1op,
                    act_1op,
                    post_1op,
                    GrSiteDeferredConfig{.mode = mode, .emit_inject = true, .fidelity = MathFidelity::HiFi4},
                    lr);

                // Bitwise identity of r' on all live rows.
                const auto got_rp_1 = read_row_major_fp32(rp_1op);
                const auto got_rp_2 = read_row_major_fp32(rp_2op);
                std::size_t bit_mismatches = 0;
                for (std::uint32_t r = 0; r < m_live; ++r) {
                    for (std::uint32_t c = 0; c < K; ++c) {
                        std::uint32_t b1 = 0;
                        std::uint32_t b2 = 0;
                        std::memcpy(&b1, &got_rp_1[std::size_t{r} * K + c], sizeof(b1));
                        std::memcpy(&b2, &got_rp_2[std::size_t{r} * K + c], sizeof(b2));
                        if (b1 != b2) {
                            ++bit_mismatches;
                        }
                    }
                }
                CHECK(bit_mismatches == 0);

                // Bounded Numeric delta vs 2-op chain (reordered inv_rms past linear projection).
                // Documented Numeric tolerances: xn max_abs < 1e-4 / rel_l2 < 1e-5;
                // act/post vs 2-op chain: max_abs < 5e-3 / rel_l2 < 5e-3.
                const auto got_xn_1 = read_row_major_fp32(xn_1op);
                const auto got_xn_2 = read_row_major_fp32(xn_2op);
                const double xn_abs = max_abs_diff_rows(got_xn_1, got_xn_2, m_live, K, K);
                const double xn_rel = rel_l2_rows(got_xn_1, got_xn_2, m_live, K, K);
                CHECK(xn_abs < 1e-4);
                CHECK(xn_rel < 1e-5);

                const auto got_act_1 = read_row_major_fp32(act_1op);
                const auto got_act_2 = read_row_major_fp32(act_2op);
                const double act_abs = max_abs_diff_rows(got_act_1, got_act_2, m_live, 256U, 256U);
                const double act_rel = rel_l2_rows(got_act_1, got_act_2, m_live, 256U, 256U);
                CHECK(act_abs < 5e-3);
                CHECK(act_rel < 5e-3);

                const auto got_post_1 = read_row_major_fp32(post_1op);
                const auto got_post_2 = read_row_major_fp32(post_2op);
                const double post_abs = max_abs_diff_rows(got_post_1, got_post_2, m_live, 32U, 4U);
                const double post_rel = rel_l2_rows(got_post_1, got_post_2, m_live, 32U, 4U);
                CHECK(post_abs < 5e-3);
                CHECK(post_rel < 5e-3);

                const std::string mode_name = is_comb ? "WriteNormDownFfnCombine" : "WriteNormDown";
                MESSAGE(
                    "gr_site_deferred vs 2-op chain ("
                    << mode_name << ", M_live=" << m_live << "): r' bit_mismatches=" << bit_mismatches
                    << " xn max_abs=" << xn_abs << " rel_l2=" << xn_rel << " act max_abs=" << act_abs
                    << " rel_l2=" << act_rel << " post max_abs=" << post_abs << " rel_l2=" << post_rel);
            }
        }
    }

    TEST_CASE("small (1e-3) and large (1e3) stream magnitudes produce zero NaN/Inf and match FP64") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t N = 288;
        const auto norm_w_host = make_random_floats(32U * K, 401, 0.1F);
        const auto w_host = make_random_floats(K * N, 402, 0.02F);
        const Tensor norm_w_dev = upload_tile_tensor(dev, norm_w_host, 32U, K, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_host, K, N, DataType::BFLOAT16);
        const Tensor w_packed = pack_device_weight_gr_down(dev, w_inter, K, N);
        const auto w_quant = read_row_major_fp32(w_inter);

        for (const float mag : {1e-3F, 1e3F}) {
            const auto res_host = make_random_floats(32U * K, mag < 1.0F ? 403U : 404U, mag);
            const Tensor res_dev = upload_tile_tensor(dev, res_host, 32U, K, DataType::FLOAT32);
            const Tensor lr = make_live_rows_table(dev, 1U, BufferType::L1);

            const Tensor xn_out = upload_tile_tensor(
                dev,
                std::vector<float>(32U * K, 0.0F),
                32U,
                K,
                DataType::FLOAT32,
                gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c));
            const Tensor act_out = upload_tile_tensor(
                dev,
                std::vector<float>(32U * 256U, 0.0F),
                32U,
                256U,
                DataType::FLOAT32,
                gr_down_act_l1_memory_config(info));
            const Tensor post_out = upload_tile_tensor(
                dev,
                std::vector<float>(128U * 32U, 0.0F),
                128U,
                32U,
                DataType::FLOAT32,
                gr_down_post_l1_memory_config(info));

            GrSiteDeferredConfig cfg;
            cfg.mode = GrSiteDeferredMode::NormDownOnly;
            cfg.emit_inject = true;
            cfg.fidelity = MathFidelity::HiFi4;

            gr_site_deferred(
                res_dev,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                norm_w_dev,
                w_packed,
                std::nullopt,
                xn_out,
                act_out,
                post_out,
                cfg,
                lr);

            const auto ref = host_gr_site_ref(
                res_host, {}, {}, {}, norm_w_host, w_quant, cfg.mode, true, cfg.eps, cfg.zero_centred, 1U);

            const auto got_xn = read_row_major_fp32(xn_out);
            const auto got_act = read_row_major_fp32(act_out);
            const auto got_post = read_row_major_fp32(post_out);

            const double xn_abs = max_abs_diff_rows(got_xn, ref.xn, 1U, K, K);
            const double xn_rel = rel_l2_rows(got_xn, ref.xn, 1U, K, K);
            const double act_abs = max_abs_diff_rows(got_act, ref.act, 1U, 256U, 256U);
            const double act_rel = rel_l2_rows(got_act, ref.act, 1U, 256U, 256U);
            const double post_abs = max_abs_diff_rows(got_post, ref.post, 1U, 32U, 4U);
            const double post_rel = rel_l2_rows(got_post, ref.post, 1U, 32U, 4U);
            CHECK(xn_rel < 1e-4);
            CHECK(act_rel < 5e-3);
            CHECK(post_abs < 5e-3);
            MESSAGE(
                "gr_site_deferred extreme mag=" << mag << ": xn max_abs=" << xn_abs << " rel_l2=" << xn_rel
                                                << " act max_abs=" << act_abs << " rel_l2=" << act_rel
                                                << " post max_abs=" << post_abs << " rel_l2=" << post_rel);
        }
    }

    TEST_CASE("WeightFormat and MathFidelity dispatch (Bf16/HiFi4, Bfp8B/HiFi4, Bfp8B/HiFi2, Bfp4B/LoFi)") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t N = 288;
        const auto res_host = make_random_floats(32U * K, 501, 0.5F);
        const auto norm_w_host = make_random_floats(32U * K, 502, 0.1F);
        const auto w_host = make_random_floats(K * N, 503, 0.02F);

        const Tensor res_dev = upload_tile_tensor(dev, res_host, 32U, K, DataType::FLOAT32);
        const Tensor norm_w_dev = upload_tile_tensor(dev, norm_w_host, 32U, K, DataType::BFLOAT16);
        const Tensor lr = make_live_rows_table(dev, 4U, BufferType::L1);

        struct Case {
            DataType dt;
            WeightFormat wf;
            MathFidelity fid;
            double act_tol;
            double post_tol;
        };
        const std::vector<Case> cases = {
            {DataType::BFLOAT16, WeightFormat::Bf16, MathFidelity::HiFi4, 5e-3, 5e-3},
            {DataType::BFLOAT8_B, WeightFormat::Bfp8B, MathFidelity::HiFi4, 1e-2, 1e-2},
            {DataType::BFLOAT8_B, WeightFormat::Bfp8B, MathFidelity::HiFi2, 1.5e-2, 1.5e-2},
            {DataType::BFLOAT4_B, WeightFormat::Bfp4B, MathFidelity::LoFi, 3e-2, 3e-2},
        };

        for (const auto& tc : cases) {
            const Tensor w_inter = upload_tile_tensor(dev, w_host, K, N, tc.dt);
            const auto w_dequant = read_row_major_fp32(w_inter);
            const Tensor w_packed = pack_device_weight_gr_down(dev, w_inter, K, N);

            const Tensor xn_out = upload_tile_tensor(
                dev,
                std::vector<float>(32U * K, 0.0F),
                32U,
                K,
                DataType::FLOAT32,
                gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c));
            const Tensor act_out = upload_tile_tensor(
                dev,
                std::vector<float>(32U * 256U, 0.0F),
                32U,
                256U,
                DataType::FLOAT32,
                gr_down_act_l1_memory_config(info));
            const Tensor post_out = upload_tile_tensor(
                dev,
                std::vector<float>(128U * 32U, 0.0F),
                128U,
                32U,
                DataType::FLOAT32,
                gr_down_post_l1_memory_config(info));

            GrSiteDeferredConfig cfg;
            cfg.mode = GrSiteDeferredMode::NormDownOnly;
            cfg.emit_inject = true;
            cfg.weight_format = tc.wf;
            cfg.fidelity = tc.fid;

            gr_site_deferred(
                res_dev,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                norm_w_dev,
                w_packed,
                std::nullopt,
                xn_out,
                act_out,
                post_out,
                cfg,
                lr);

            const auto ref = host_gr_site_ref(
                res_host, {}, {}, {}, norm_w_host, w_dequant, cfg.mode, true, cfg.eps, cfg.zero_centred, 4U);

            const auto got_act = read_row_major_fp32(act_out);
            const auto got_post = read_row_major_fp32(post_out);
            CHECK(rel_l2_rows(got_act, ref.act, 4U, 256U, 256U) < tc.act_tol);
            CHECK(max_abs_diff_rows(got_post, ref.post, 4U, 32U, 4U) < tc.post_tol);
        }
    }

    TEST_CASE("output placement (DRAM, L1 64c, L1 16c) and gr_up_mix L1 interop") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t G = 2048;
        constexpr std::uint32_t N = 288;
        const auto res_host = make_random_floats(32U * K, 601, 0.5F);
        const auto y_host = make_random_floats(32U * G, 602, 0.3F);
        auto post_in_host = make_random_floats(32U * 32U, 603, 0.5F);
        for (std::uint32_t r = 0; r < 32U; ++r) {
            for (std::uint32_t s = 0; s < 4U; ++s) {
                post_in_host[r * 32U + s] = 0.7F + 0.1F * static_cast<float>(s);
            }
        }
        const auto norm_w_host = make_random_floats(32U * K, 604, 0.1F);
        const auto w_down_host = make_random_floats(K * N, 605, 0.02F);

        const Tensor res_dev = upload_tile_tensor(dev, res_host, 32U, K, DataType::FLOAT32);
        const Tensor y_dram = upload_tile_tensor(dev, y_host, 32U, G, DataType::FLOAT32);
        const Tensor post_in_dram = upload_tile_tensor(dev, post_in_host, 32U, 32U, DataType::FLOAT32);
        const Tensor norm_w_dev = upload_tile_tensor(dev, norm_w_host, 32U, K, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_down_host, K, N, DataType::BFLOAT16);
        const auto w_quant = read_row_major_fp32(w_inter);
        const Tensor w_packed = pack_device_weight_gr_down(dev, w_inter, K, N);

        const auto ref = host_gr_site_ref(
            res_host,
            y_host,
            {},
            post_in_host,
            norm_w_host,
            w_quant,
            GrSiteDeferredMode::WriteNormDown,
            true,
            1e-6f,
            true,
            4U);

        const Tensor lr = make_live_rows_table(dev, 4U, BufferType::DRAM);

        // 1. All DRAM inputs/outputs.
        {
            const Tensor rp_out = upload_tile_tensor(dev, std::vector<float>(32U * K, 0.0F), 32U, K, DataType::FLOAT32);
            const Tensor xn_out = upload_tile_tensor(dev, std::vector<float>(32U * K, 0.0F), 32U, K, DataType::FLOAT32);
            const Tensor act_out =
                upload_tile_tensor(dev, std::vector<float>(32U * 256U, 0.0F), 32U, 256U, DataType::FLOAT32);
            const Tensor post_out =
                upload_tile_tensor(dev, std::vector<float>(32U * 32U, 0.0F), 32U, 32U, DataType::FLOAT32);

            gr_site_deferred(
                res_dev,
                y_dram,
                std::nullopt,
                post_in_dram,
                norm_w_dev,
                w_packed,
                rp_out,
                xn_out,
                act_out,
                post_out,
                GrSiteDeferredConfig{},
                lr);

            CHECK(rel_l2_rows(read_row_major_fp32(xn_out), ref.xn, 4U, K, K) < 1e-5);
            CHECK(rel_l2_rows(read_row_major_fp32(act_out), ref.act, 4U, 256U, 256U) < 5e-3);
            CHECK(max_abs_diff_rows(read_row_major_fp32(post_out), ref.post, 4U, 32U, 4U) < 5e-3);
        }

        // 2. L1 Sharded64c xn_out + L1 act_out + L1 replicated post_out, then feed xn_out & act_out into gr_up_mix.
        {
            const Tensor rp_out = upload_tile_tensor(dev, std::vector<float>(32U * K, 0.0F), 32U, K, DataType::FLOAT32);
            const Tensor xn_64c = upload_tile_tensor(
                dev,
                std::vector<float>(32U * K, 0.0F),
                32U,
                K,
                DataType::FLOAT32,
                gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded64c));
            const Tensor act_l1 = upload_tile_tensor(
                dev,
                std::vector<float>(32U * 256U, 0.0F),
                32U,
                256U,
                DataType::FLOAT32,
                gr_down_act_l1_memory_config(info));
            const Tensor post_l1 = upload_tile_tensor(
                dev,
                std::vector<float>(128U * 32U, 0.0F),
                128U,
                32U,
                DataType::FLOAT32,
                gr_down_post_l1_memory_config(info));

            gr_site_deferred(
                res_dev,
                y_dram,
                std::nullopt,
                post_in_dram,
                norm_w_dev,
                w_packed,
                rp_out,
                xn_64c,
                act_l1,
                post_l1,
                GrSiteDeferredConfig{},
                lr);

            CHECK(rel_l2_rows(read_row_major_fp32(xn_64c), ref.xn, 4U, K, K) < 1e-5);

            // Feed L1 act_l1 + L1 xn_64c directly into gr_up_mix (zero DRAM round-trip).
            const auto w_up_host = make_random_floats(256U * K, 606, 0.05F);
            const Tensor w_up_inter = upload_tile_tensor(dev, w_up_host, 256U, K, DataType::BFLOAT16);
            const auto w_up_quant = read_row_major_fp32(w_up_inter);
            DenseStreamConfig ds_cfg;
            ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
            ds_cfg.placement = DenseStreamPlacement::Direct16c;
            const auto ds_plan =
                plan_dense_stream(256U, K, info, ds_cfg, DataType::FLOAT32, DataType::BFLOAT16, DataType::FLOAT32);
            std::vector<std::byte> w_up_raw = extract_raw_tile_bytes(w_up_inter);
            pack_bank_local_nmajor_inplace(w_up_raw, 2048U, ds_plan.kt, ds_plan.nt, ds_plan.banks);
            const Tensor w_up_packed = upload_raw_tile_bytes(
                dev,
                std::move(w_up_raw),
                ttnn::Shape({1, 1, ds_plan.nt_per_bank * 32U, ds_plan.banks * 256U}),
                DataType::BFLOAT16,
                weight_memory_config(ds_plan, dev));

            const Tensor x_fp32_out = upload_tile_tensor(
                dev,
                std::vector<float>(32U * G, 0.0F),
                32U,
                G,
                DataType::FLOAT32,
                gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32));

            gr_up_mix(
                act_l1,
                xn_64c,
                w_up_packed,
                std::nullopt,
                x_fp32_out,
                std::nullopt,
                GrUpMixConfig{.emit_bf16 = false, .emit_fp32 = true},
                lr);

            // Verify gr_up_mix output against host FP64 reference over ref.act and ref.xn.
            std::vector<float> expected_x(4U * G, 0.0F);
            for (std::uint32_t r = 0; r < 4U; ++r) {
                for (std::uint32_t c = 0; c < G; ++c) {
                    double acc = 0.0;
                    for (std::uint32_t s = 0; s < 4U; ++s) {
                        const std::uint32_t col = s * G + c;
                        double dot = 0.0;
                        for (std::uint32_t k = 0; k < 256U; ++k) {
                            dot += static_cast<double>(ref.act[r * 256U + k]) *
                                   static_cast<double>(w_up_quant[std::size_t{k} * K + col]);
                        }
                        const double g = 1.0 / (1.0 + std::exp(-dot));
                        acc += 0.25 * g * static_cast<double>(ref.xn[r * K + col]);
                    }
                    expected_x[r * G + c] = static_cast<float>(acc);
                }
            }
            CHECK(rel_l2_rows(read_row_major_fp32(x_fp32_out), expected_x, 4U, G, G) < 5e-3);
        }
    }

    TEST_CASE("live_rows_table and single-capture Metal trace replay across M_live = {1, 2, 4, 5, 32}") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t G = 2048;
        constexpr std::uint32_t N = 288;
        const auto res_host = make_random_floats(32U * K, 701, 0.5F);
        const auto y_host = make_random_floats(32U * G, 702, 0.3F);
        auto post_in_host = make_random_floats(32U * 32U, 703, 0.5F);
        for (std::uint32_t r = 0; r < 32U; ++r) {
            for (std::uint32_t s = 0; s < 4U; ++s) {
                post_in_host[r * 32U + s] = 0.6F + 0.15F * static_cast<float>(s);
            }
        }
        const auto norm_w_host = make_random_floats(32U * K, 704, 0.1F);
        const auto w_host = make_random_floats(K * N, 705, 0.02F);

        const Tensor res_dev = upload_tile_tensor(dev, res_host, 32U, K, DataType::FLOAT32);
        const Tensor y_l1 = upload_tile_tensor(
            dev, y_host, 32U, G, DataType::FLOAT32, gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32));
        const Tensor post_in_l1 = make_replicated_post_l1(dev, post_in_host, info);
        const Tensor norm_w_dev = upload_tile_tensor(dev, norm_w_host, 32U, K, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_host, K, N, DataType::BFLOAT16);
        const auto w_quant = read_row_major_fp32(w_inter);
        const Tensor w_packed = pack_device_weight_gr_down(dev, w_inter, K, N);

        const auto ref = host_gr_site_ref(
            res_host,
            y_host,
            {},
            post_in_host,
            norm_w_host,
            w_quant,
            GrSiteDeferredMode::WriteNormDown,
            true,
            1e-6f,
            true,
            32U);

        const TensorSpec lr_spec(
            ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        Tensor live_rows = Tensor::from_vector(std::vector<std::uint32_t>{1U}, lr_spec, &dev);

        const Tensor rp_out = upload_tile_tensor(dev, std::vector<float>(32U * K, 0.0F), 32U, K, DataType::FLOAT32);
        const Tensor xn_out = upload_tile_tensor(
            dev,
            std::vector<float>(32U * K, 0.0F),
            32U,
            K,
            DataType::FLOAT32,
            gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c));
        const Tensor act_out = upload_tile_tensor(
            dev,
            std::vector<float>(32U * 256U, 0.0F),
            32U,
            256U,
            DataType::FLOAT32,
            gr_down_act_l1_memory_config(info));
        const Tensor post_out = upload_tile_tensor(
            dev,
            std::vector<float>(128U * 32U, 0.0F),
            128U,
            32U,
            DataType::FLOAT32,
            gr_down_post_l1_memory_config(info));

        GrSiteDeferredConfig cfg;
        cfg.mode = GrSiteDeferredMode::WriteNormDown;
        cfg.emit_inject = true;
        cfg.fidelity = MathFidelity::HiFi4;

        // Warmup compile before trace capture.
        gr_site_deferred(
            res_dev,
            y_l1,
            std::nullopt,
            post_in_l1,
            norm_w_dev,
            w_packed,
            rp_out,
            xn_out,
            act_out,
            post_out,
            cfg,
            live_rows);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        gr_site_deferred(
            res_dev,
            y_l1,
            std::nullopt,
            post_in_l1,
            norm_w_dev,
            w_packed,
            rp_out,
            xn_out,
            act_out,
            post_out,
            cfg,
            live_rows);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

        for (const std::uint32_t m_live : {1U, 2U, 4U, 5U, 32U}) {
            const Tensor lr_host = Tensor::from_vector(std::vector<std::uint32_t>{m_live}, lr_spec);
            ttnn::copy_to_device(lr_host, live_rows);
            ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);

            CHECK(max_abs_diff_rows(read_row_major_fp32(rp_out), ref.rprime, m_live, K, K) < 1e-5);
            CHECK(rel_l2_rows(read_row_major_fp32(xn_out), ref.xn, m_live, K, K) < 1e-5);
            CHECK(rel_l2_rows(read_row_major_fp32(act_out), ref.act, m_live, 256U, 256U) < 5e-3);
            CHECK(max_abs_diff_rows(read_row_major_fp32(post_out), ref.post, m_live, 32U, 4U) < 5e-3);
        }

        ttnn::operations::trace::release_trace(&dev, tid);
    }

    TEST_CASE("M_live <= 4 epilogue parity vs M_live = 32 (FP32 sigmoid precision)") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t G = 2048;
        constexpr std::uint32_t N = 288;
        const auto res_host = make_random_floats(32U * K, 801, 0.5F);
        const auto y_host = make_random_floats(32U * G, 802, 0.3F);
        auto post_in_host = make_random_floats(32U * 32U, 803, 0.5F);
        for (std::uint32_t r = 0; r < 32U; ++r) {
            for (std::uint32_t s = 0; s < 4U; ++s) {
                post_in_host[r * 32U + s] = 0.5F + 0.25F * static_cast<float>(s) + 0.01F * static_cast<float>(r);
            }
        }
        const auto norm_w_host = make_random_floats(32U * K, 804, 0.1F);
        const auto w_host = make_random_floats(K * N, 805, 0.02F);

        const Tensor res_dev = upload_tile_tensor(dev, res_host, 32U, K, DataType::FLOAT32);
        const Tensor y_l1 = upload_tile_tensor(
            dev, y_host, 32U, G, DataType::FLOAT32, gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32));
        const Tensor post_in_l1 = make_replicated_post_l1(dev, post_in_host, info);
        const Tensor norm_w_dev = upload_tile_tensor(dev, norm_w_host, 32U, K, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_host, K, N, DataType::BFLOAT16);
        const auto w_quant = read_row_major_fp32(w_inter);
        const Tensor w_packed = pack_device_weight_gr_down(dev, w_inter, K, N);

        GrSiteDeferredConfig cfg;
        cfg.mode = GrSiteDeferredMode::WriteNormDown;
        cfg.emit_inject = true;
        cfg.weight_format = WeightFormat::Bf16;
        cfg.fidelity = MathFidelity::HiFi4;

        const auto ref = host_gr_site_ref(
            res_host, y_host, {}, post_in_host, norm_w_host, w_quant, cfg.mode, true, cfg.eps, cfg.zero_centred, 32U);

        auto run_case = [&](std::uint32_t m_live) {
            const Tensor lr = make_live_rows_table(dev, m_live, BufferType::L1);
            const Tensor rp_out = upload_tile_tensor(dev, std::vector<float>(32U * K, 0.0F), 32U, K, DataType::FLOAT32);
            const Tensor xn_out = upload_tile_tensor(
                dev,
                std::vector<float>(32U * K, 0.0F),
                32U,
                K,
                DataType::FLOAT32,
                gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c));
            const Tensor act_out = upload_tile_tensor(
                dev,
                std::vector<float>(32U * 256U, 0.0F),
                32U,
                256U,
                DataType::FLOAT32,
                gr_down_act_l1_memory_config(info));
            const Tensor post_out = upload_tile_tensor(
                dev,
                std::vector<float>(128U * 32U, 0.0F),
                128U,
                32U,
                DataType::FLOAT32,
                gr_down_post_l1_memory_config(info));

            gr_site_deferred(
                res_dev,
                y_l1,
                std::nullopt,
                post_in_l1,
                norm_w_dev,
                w_packed,
                rp_out,
                xn_out,
                act_out,
                post_out,
                cfg,
                lr);

            return std::pair{read_row_major_fp32(act_out), read_row_major_fp32(post_out)};
        };

        const auto [act_32, post_32] = run_case(32U);
        CHECK(rel_l2_rows(act_32, ref.act, 32U, 256U, 256U) < 5e-3);
        CHECK(max_abs_diff_rows(post_32, ref.post, 32U, 32U, 4U) < 5e-3);

        for (const std::uint32_t m_live : {1U, 2U, 3U, 4U}) {
            const auto [got_act, got_post] = run_case(m_live);
            const double act_rel_32 = rel_l2_rows(got_act, act_32, m_live, 256U, 256U);
            const double post_rel_32 = rel_l2_rows(got_post, post_32, m_live, 32U, 4U);
            MESSAGE(
                "gr_site_deferred M_live=" << m_live << " vs M_live=32: act rel_l2=" << act_rel_32
                                           << " post rel_l2=" << post_rel_32);
            CHECK(act_rel_32 < 1e-6);
            CHECK(post_rel_32 < 1e-6);
            CHECK(rel_l2_rows(got_act, ref.act, m_live, 256U, 256U) < 5e-3);
            CHECK(max_abs_diff_rows(got_post, ref.post, m_live, 32U, 4U) < 5e-3);
        }
    }

    TEST_CASE("negative: gr_site_deferred validates optionals, shapes, dtypes, aliasing, and Q8Code hook") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t G = 2048;
        constexpr std::uint32_t N = 288;

        const Tensor res = ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor y = ttnn::zeros(ttnn::Shape({1, 1, 32, G}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor post_in = ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor norm_w = ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor w_288 = ttnn::zeros(
            ttnn::Shape({1, 1, N, K}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            gr_down_weight_memory_config(K, N, DataType::BFLOAT16, dev));
        const Tensor rp_out = ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor xn_out = ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor act_out =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 256}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor post_out =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::FLOAT32, Layout::TILE, std::ref(dev));

        // Missing y / post_in / residual_out in WriteNormDown.
        CHECK_THROWS_AS(
            gr_site_deferred(
                res, std::nullopt, std::nullopt, post_in, norm_w, w_288, rp_out, xn_out, act_out, post_out),
            std::invalid_argument);
        // Unexpected y in NormDownOnly.
        CHECK_THROWS_AS(
            gr_site_deferred(
                res,
                y,
                std::nullopt,
                std::nullopt,
                norm_w,
                w_288,
                std::nullopt,
                xn_out,
                act_out,
                post_out,
                GrSiteDeferredConfig{.mode = GrSiteDeferredMode::NormDownOnly}),
            std::invalid_argument);
        // Missing shared_y in WriteNormDownFfnCombine.
        CHECK_THROWS_AS(
            gr_site_deferred(
                res,
                y,
                std::nullopt,
                post_in,
                norm_w,
                w_288,
                rp_out,
                xn_out,
                act_out,
                post_out,
                GrSiteDeferredConfig{.mode = GrSiteDeferredMode::WriteNormDownFfnCombine}),
            std::invalid_argument);
        // Missing post_out when emit_inject=true.
        CHECK_THROWS_AS(
            gr_site_deferred(
                res,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                norm_w,
                w_288,
                std::nullopt,
                xn_out,
                act_out,
                std::nullopt,
                GrSiteDeferredConfig{.mode = GrSiteDeferredMode::NormDownOnly, .emit_inject = true}),
            std::invalid_argument);
        // Aliasing residual_out with residual.
        CHECK_THROWS_AS(
            gr_site_deferred(res, y, std::nullopt, post_in, norm_w, w_288, res, xn_out, act_out, post_out),
            std::invalid_argument);
        // Q8Code hook (without scales and with scales).
        const Tensor w_bfp8 = ttnn::zeros(
            ttnn::Shape({1, 1, N, K}),
            DataType::BFLOAT8_B,
            Layout::TILE,
            std::ref(dev),
            gr_down_weight_memory_config(K, N, DataType::BFLOAT8_B, dev));
        const Tensor scales = ttnn::zeros(ttnn::Shape({1, 1, 32, 32}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        GrSiteDeferredConfig q8_cfg;
        q8_cfg.mode = GrSiteDeferredMode::NormDownOnly;
        q8_cfg.weight_format = WeightFormat::Q8Code;
        CHECK_THROWS_AS(
            gr_site_deferred(
                res,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                norm_w,
                w_bfp8,
                std::nullopt,
                xn_out,
                act_out,
                post_out,
                q8_cfg),
            std::invalid_argument);
        CHECK_THROWS_AS(
            gr_site_deferred(
                res,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                norm_w,
                w_bfp8,
                std::nullopt,
                xn_out,
                act_out,
                post_out,
                q8_cfg,
                std::nullopt,
                scales),
            std::invalid_argument);
    }
}
