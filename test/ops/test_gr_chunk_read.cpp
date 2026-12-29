// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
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
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ops/gr_chunk_read/plan.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/gr_chunk_read.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

using namespace ttiom::ops;
using namespace ttiom::ops::detail;
using tt::tt_metal::CoreCoord;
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
    ttnn::MeshDevice& dev,
    std::uint32_t rows,
    std::uint32_t cols,
    DataType dt,
    const MemoryConfig& mc = MemoryConfig{}) {
    return ttnn::zeros(ttnn::Shape({1, 1, rows, cols}), dt, Layout::TILE, std::ref(dev), mc);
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

struct PackedWeights {
    Tensor w_down;
    Tensor w_up;
    std::vector<float> w_down_ref;  // [8192, n_down] row-major dequantized from device tile format
    std::vector<float> w_up_ref;    // [256, 8192] row-major dequantized from device tile format
};

PackedWeights make_non_q8_weights(
    ttnn::MeshDevice& dev, std::uint32_t n_down, DataType down_dt, DataType up_dt, std::uint32_t seed) {
    PackedWeights out;
    const auto info = dense_stream_device_info(dev);

    // w_down: [8192, n_down] with 1/4 pre-folded (Qwen4 scale ~0.012 * 0.25 = 0.003) and columns 260..287 zeroed.
    auto wd_vals = make_random_floats(std::size_t{kGrChunkReadWide} * n_down, seed, 0.003F);
    if (n_down > 260U) {
        for (std::uint32_t r = 0; r < kGrChunkReadWide; ++r) {
            for (std::uint32_t c = 260U; c < n_down; ++c) {
                wd_vals[std::size_t{r} * n_down + c] = 0.0F;
            }
        }
    }
    const Tensor wd_interleaved = upload_tile_tensor(dev, wd_vals, kGrChunkReadWide, n_down, down_dt);
    out.w_down_ref =
        ttnn::to_layout(ttnn::typecast(wd_interleaved, DataType::FLOAT32), Layout::ROW_MAJOR).to_vector<float>();
    std::vector<std::byte> wd_raw = extract_raw_tile_bytes(wd_interleaved);
    pack_gr_down_inplace(
        wd_raw, detail::dense_stream_tile_bytes(down_dt), kGrChunkReadWide / 32U, n_down / 32U, info.banks);
    const MemoryConfig wd_mc = gr_down_weight_memory_config(kGrChunkReadWide, n_down, down_dt, dev);
    out.w_down =
        upload_raw_tile_bytes(dev, std::move(wd_raw), ttnn::Shape({1, 1, n_down, kGrChunkReadWide}), down_dt, wd_mc);

    // w_up: [256, 8192] packed BankLocalNMajor (Qwen4 scale ~0.02).
    const auto wu_vals = make_random_floats(std::size_t{kGrChunkReadLowrank} * kGrChunkReadWide, seed + 1U, 0.02F);
    const Tensor wu_interleaved = upload_tile_tensor(dev, wu_vals, kGrChunkReadLowrank, kGrChunkReadWide, up_dt);
    out.w_up_ref =
        ttnn::to_layout(ttnn::typecast(wu_interleaved, DataType::FLOAT32), Layout::ROW_MAJOR).to_vector<float>();
    DenseStreamConfig ds_cfg;
    ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
    ds_cfg.placement = DenseStreamPlacement::Direct16c;
    const DenseStreamPlan ds_plan = plan_dense_stream(
        kGrChunkReadLowrank, kGrChunkReadWide, info, ds_cfg, DataType::FLOAT32, up_dt, DataType::FLOAT32);
    std::vector<std::byte> wu_raw = extract_raw_tile_bytes(wu_interleaved);
    pack_bank_local_nmajor_inplace(
        wu_raw, detail::dense_stream_tile_bytes(up_dt), ds_plan.kt, ds_plan.nt, ds_plan.banks);
    const MemoryConfig wu_mc = weight_memory_config(ds_plan, dev);
    const ttnn::Shape wu_shape({1, 1, ds_plan.nt_per_bank * 32U, ds_plan.banks * ds_plan.k});
    out.w_up = upload_raw_tile_bytes(dev, std::move(wu_raw), wu_shape, up_dt, wu_mc);

    return out;
}

std::vector<float> read_fp32(const Tensor& t) { return ttnn::to_layout(t, Layout::ROW_MAJOR).to_vector<float>(); }

std::vector<std::uint16_t> read_bf16_bits(const Tensor& t) {
    const auto vals = ttnn::to_layout(t, Layout::ROW_MAJOR).to_vector<bfloat16>();
    std::vector<std::uint16_t> bits(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bits[i] = std::bit_cast<std::uint16_t>(vals[i]);
    }
    return bits;
}

std::vector<float> bf16_bits_to_float(const std::vector<std::uint16_t>& bits) {
    std::vector<float> out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        out[i] = std::bit_cast<float>(static_cast<std::uint32_t>(bits[i]) << 16U);
    }
    return out;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

double bf16_within_1ulp_fraction(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
    REQUIRE(a.size() == b.size());
    std::size_t ok = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto to_ordered = [](std::uint16_t u) -> std::int32_t {
            if ((u & 0x7FFFU) == 0U) {
                return 0;
            }
            return (u & 0x8000U) ? -static_cast<std::int32_t>(u & 0x7FFFU) : static_cast<std::int32_t>(u & 0x7FFFU);
        };
        if (std::abs(to_ordered(a[i]) - to_ordered(b[i])) <= 1) {
            ++ok;
        }
    }
    return static_cast<double>(ok) / static_cast<double>(a.size());
}

struct HostRefOut {
    std::vector<float> x;     // [sample_rows, 2048]
    std::vector<float> post;  // [sample_rows, 4]
};

HostRefOut run_fp64_reference(
    const std::vector<float>& streams,
    const std::vector<float>& norm_w,
    const std::vector<float>& w_down,
    const std::vector<float>& w_up,
    const std::vector<std::uint32_t>& row_indices,
    std::uint32_t n_down,
    float eps,
    bool zero_centred) {
    HostRefOut out;
    out.x.resize(row_indices.size() * kGrChunkReadHidden);
    out.post.resize(row_indices.size() * 4U);

    std::vector<double> xn(kGrChunkReadWide);
    std::vector<double> act(kGrChunkReadLowrank);

    for (std::size_t ri = 0; ri < row_indices.size(); ++ri) {
        const std::uint32_t r = row_indices[ri];
        const float* s_row = streams.data() + std::size_t{r} * kGrChunkReadWide;

        // 1. BlockNorm (group = 2048).
        for (std::uint32_t s = 0; s < 4U; ++s) {
            double sum_sq = 0.0;
            for (std::uint32_t c = 0; c < kGrChunkReadHidden; ++c) {
                const double v = static_cast<double>(s_row[s * kGrChunkReadHidden + c]);
                sum_sq += v * v;
            }
            const double scale = 1.0 / std::sqrt(sum_sq / static_cast<double>(kGrChunkReadHidden) + eps);
            for (std::uint32_t c = 0; c < kGrChunkReadHidden; ++c) {
                const std::uint32_t col = s * kGrChunkReadHidden + c;
                const double w =
                    zero_centred ? (1.0 + static_cast<double>(norm_w[col])) : static_cast<double>(norm_w[col]);
                xn[col] = static_cast<double>(s_row[col]) * scale * w;
            }
        }

        // 2. GrDown: act = SiLU(xn @ w_down[:, :256]), post = 2*sigmoid(xn @ w_down[:, 256:260]).
        std::array<double, 260> down_acc{};
        const std::uint32_t down_cols = (n_down > kGrChunkReadLowrank) ? 260U : kGrChunkReadLowrank;
        for (std::uint32_t k = 0; k < kGrChunkReadWide; ++k) {
            const double xk = xn[k];
            const float* wd_row = w_down.data() + std::size_t{k} * n_down;
            for (std::uint32_t n = 0; n < down_cols; ++n) {
                down_acc[n] += xk * static_cast<double>(wd_row[n]);
            }
        }
        for (std::uint32_t n = 0; n < kGrChunkReadLowrank; ++n) {
            act[n] = down_acc[n] / (1.0 + std::exp(-down_acc[n]));
        }
        if (n_down > kGrChunkReadLowrank) {
            for (std::uint32_t p = 0; p < 4U; ++p) {
                out.post[ri * 4U + p] = static_cast<float>(2.0 / (1.0 + std::exp(-down_acc[kGrChunkReadLowrank + p])));
            }
        }

        // 3. GrUpMix: g = sigmoid(act @ w_up), x = 0.25 * sum_{s=0..3} g_s * xn_s.
        std::array<double, kGrChunkReadWide> up_acc{};
        for (std::uint32_t k = 0; k < kGrChunkReadLowrank; ++k) {
            const double ak = act[k];
            const float* wu_row = w_up.data() + std::size_t{k} * kGrChunkReadWide;
            for (std::uint32_t col = 0; col < kGrChunkReadWide; ++col) {
                up_acc[col] += ak * static_cast<double>(wu_row[col]);
            }
        }
        for (std::uint32_t c = 0; c < kGrChunkReadHidden; ++c) {
            double sum = 0.0;
            for (std::uint32_t s = 0; s < 4U; ++s) {
                const std::uint32_t col = s * kGrChunkReadHidden + c;
                const double g = 1.0 / (1.0 + std::exp(-up_acc[col]));
                sum += g * xn[col];
            }
            out.x[ri * kGrChunkReadHidden + c] = static_cast<float>(0.25 * sum);
        }
    }
    return out;
}

std::vector<float> dequant_q8_raw_to_kn(
    const std::vector<std::byte>& raw, std::uint32_t k, std::uint32_t n, float extra_scale = 1.0F) {
    const std::uint32_t kt = k / 32U;
    std::vector<float> out(std::size_t{k} * n, 0.0F);
    auto f16_to_f32 = [](std::uint16_t h) -> float {
        const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
        const std::uint32_t exp = (h >> 10U) & 0x1FU;
        const std::uint32_t frac = h & 0x3FFU;
        if (exp == 0U) {
            if (frac == 0U) {
                return std::bit_cast<float>(sign);
            }
            const float v = std::ldexp(static_cast<float>(frac), -24);
            return (h & 0x8000U) ? -v : v;
        }
        return std::bit_cast<float>(sign | ((exp + 112U) << 23U) | (frac << 13U));
    };
    for (std::uint32_t col = 0; col < n; ++col) {
        for (std::uint32_t blk = 0; blk < kt; ++blk) {
            const std::byte* b = raw.data() + (std::size_t{col} * kt + blk) * kQ8BlockBytes;
            std::uint16_t d_bits = 0;
            std::memcpy(&d_bits, b, 2);
            const float d = f16_to_f32(d_bits) * extra_scale;
            for (std::uint32_t j = 0; j < 32U; ++j) {
                const auto q = static_cast<std::int8_t>(std::to_integer<std::uint8_t>(b[2 + j]));
                out[std::size_t{blk * 32U + j} * n + col] = d * static_cast<float>(q);
            }
        }
    }
    return out;
}

struct Q8WeightSet {
    Tensor code;
    Tensor scales;
    std::vector<float> ref_kn;
};

Q8WeightSet make_q8_down_weights(ttnn::MeshDevice& dev, std::uint32_t n_down, std::uint32_t seed) {
    constexpr std::uint32_t k = kGrChunkReadWide;
    const std::uint32_t kt = k / 32U;
    std::vector<std::byte> raw(std::size_t{n_down} * kt * kQ8BlockBytes, std::byte{0});
    std::mt19937 rng(seed);
    for (std::uint32_t col = 0; col < std::min(n_down, 260U); ++col) {
        for (std::uint32_t blk = 0; blk < kt; ++blk) {
            std::byte* b = raw.data() + (std::size_t{col} * kt + blk) * kQ8BlockBytes;
            // Small binary16 d (~2^-14..2^-13) so Q8 w_down * 0.25 stays in realistic Qwen4 range.
            const std::uint16_t d = static_cast<std::uint16_t>((rng() & 0x83FFU) | 0x0400U);
            std::memcpy(b, &d, 2);
            for (std::uint32_t j = 0; j < 32U; ++j) {
                b[2 + j] = std::byte(static_cast<std::uint8_t>(static_cast<std::int8_t>(int(rng() % 255) - 127)));
            }
        }
    }
    std::vector<std::byte> code(std::size_t{n_down / 32U} * kt * kQ8CodeTileBytes);
    std::vector<std::uint16_t> scales(std::size_t{n_down / 32U} * k);
    REQUIRE_FALSE(pack_q8_0_bank_local(raw, k, n_down, 1, code, std::as_writable_bytes(std::span(scales))).has_value());
    const MemoryConfig sc_mc = gr_down_scale_memory_config(k, n_down, dev);
    const TensorSpec sc_spec(
        ttnn::Shape({1, 1, n_down / 32U, k}), TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), sc_mc));
    return {
        upload_raw_tile_bytes(
            dev,
            std::move(code),
            ttnn::Shape({1, 1, n_down, k}),
            DataType::BFLOAT8_B,
            gr_down_weight_memory_config(k, n_down, DataType::BFLOAT8_B, dev)),
        Tensor(HostBuffer(std::move(scales)), sc_spec).to_device(&dev, sc_mc),
        dequant_q8_raw_to_kn(raw, k, n_down, 0.25F),
    };
}

Q8WeightSet make_q8_up_weights(ttnn::MeshDevice& dev, std::uint32_t seed) {
    const auto info = dense_stream_device_info(dev);
    const auto plan = plan_q8_code_matmul(kGrChunkReadLowrank, kGrChunkReadWide, info);
    const auto& g = plan.geometry;
    std::vector<std::byte> raw(std::size_t{g.n} * g.kt * kQ8BlockBytes, std::byte{0});
    std::vector<std::byte> code(g.padded_code_bytes);
    std::vector<std::uint16_t> scales(g.padded_scale_bytes / 2U);
    std::mt19937 rng(seed);
    for (std::uint32_t n = 0; n < g.n; ++n) {
        for (std::uint32_t k = 0; k < g.kt; ++k) {
            std::byte* b = raw.data() + (std::size_t{n} * g.kt + k) * kQ8BlockBytes;
            const std::uint16_t d = static_cast<std::uint16_t>((rng() & 0x83FFU) | 0x0C00U);
            std::memcpy(b, &d, 2);
            for (std::uint32_t j = 0; j < 32U; ++j) {
                b[2 + j] = std::byte(static_cast<std::uint8_t>(static_cast<std::int8_t>(int(rng() % 255) - 127)));
            }
        }
    }
    REQUIRE_FALSE(
        pack_q8_0_bank_local(raw, g.k, g.n, g.banks, code, std::as_writable_bytes(std::span(scales))).has_value());
    const MemoryConfig sc_mc = q8_code_scale_memory_config(plan, dev);
    const TensorSpec sc_spec(
        ttnn::Shape({1, 1, 32, 2048}), TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), sc_mc));
    DenseStreamConfig ds_cfg;
    ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
    ds_cfg.placement = DenseStreamPlacement::Direct16c;
    ds_cfg.weight_format = WeightFormat::Q8Code;
    const DenseStreamPlan ds_plan = plan_dense_stream(
        kGrChunkReadLowrank, kGrChunkReadWide, info, ds_cfg, DataType::FLOAT32, DataType::BFLOAT8_B, DataType::FLOAT32);
    return {
        upload_raw_tile_bytes(
            dev,
            std::move(code),
            ttnn::Shape({1, 1, 1024, 2048}),
            DataType::BFLOAT8_B,
            weight_memory_config(ds_plan, dev)),
        Tensor(HostBuffer(std::move(scales)), sc_spec).to_device(&dev, sc_mc),
        dequant_q8_raw_to_kn(raw, kGrChunkReadLowrank, kGrChunkReadWide, 1.0F),
    };
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_gr_chunk_read builds disjoint 6-group partition and exact core mappings") {
        const auto dev = p150a_device();
        GrChunkReadConfig cfg;
        cfg.emit_inject = true;
        cfg.emit_bf16 = true;
        cfg.emit_fp32 = true;

        const GrChunkReadPlan p =
            plan_gr_chunk_read(2048, 288, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT8_B);

        CHECK(p.rows == 2048);
        CHECK(p.m_tiles == 64);
        CHECK(p.n_down == 288);
        CHECK(p.nt_down == 9);
        CHECK(p.num_groups == 6);
        CHECK(p.groups.size() == 6);
        CHECK(p.cb_bytes <= dev.l1_available_bytes);

        std::set<std::pair<std::uint32_t, std::uint32_t>> seen;
        for (const auto& grp : p.groups) {
            REQUIRE(grp.size() == 16);
            for (const CoreCoord& c : grp) {
                CHECK(c.x < dev.grid_x);
                CHECK(c.y < dev.grid_y);
                CHECK(seen.emplace(c.x, c.y).second);
            }
        }
        CHECK(seen.size() == 96);

        std::uint32_t covered = 0;
        for (std::uint32_t g = 0; g < p.num_groups; ++g) {
            CHECK(p.group_m_start[g] == covered);
            CHECK(p.group_m_count[g] > 0);
            covered += p.group_m_count[g];
        }
        CHECK(covered == 64);

        for (std::uint32_t cid = 0; cid < 16; ++cid) {
            CHECK(p.core_bank[cid] == cid / 2);
            CHECK(p.core_stream[cid] == cid / 4);
            CHECK(p.core_k_start[cid] == cid * 16);
            CHECK(p.core_bank_k_start[cid] == (cid % 2) * 16);
            CHECK(p.core_u_start[cid] == (cid % 4) * 16);
            CHECK(p.core_out_u_start[cid] == cid * 4);
            CHECK(p.core_reduce_n[cid] == (cid < 9 ? static_cast<std::int32_t>(cid) : -1));
        }

        const GrChunkReadPlan p64 =
            plan_gr_chunk_read(64, 288, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT8_B);
        CHECK(p64.num_groups == 2);
        CHECK(p64.group_m_count[0] == 1);
        CHECK(p64.group_m_count[1] == 1);
    }

    TEST_CASE("plan_gr_chunk_read L1 budget fits all weight format combinations on P150a") {
        const auto dev = p150a_device();
        const std::vector<std::pair<WeightFormat, DataType>> fmts = {
            {WeightFormat::Bf16, DataType::BFLOAT16},
            {WeightFormat::Bfp8B, DataType::BFLOAT8_B},
            {WeightFormat::Bfp4B, DataType::BFLOAT4_B},
            {WeightFormat::Q8Code, DataType::BFLOAT8_B},
        };
        for (const auto& [df, ddt] : fmts) {
            for (const auto& [uf, udt] : fmts) {
                GrChunkReadConfig cfg;
                cfg.emit_inject = true;
                cfg.emit_bf16 = true;
                cfg.emit_fp32 = true;
                cfg.down_weight_format = df;
                cfg.up_weight_format = uf;
                const std::optional<ttnn::Shape> ds = (df == WeightFormat::Q8Code)
                                                          ? std::optional<ttnn::Shape>(ttnn::Shape({1, 1, 9, 8192}))
                                                          : std::nullopt;
                const std::optional<ttnn::Shape> us = (uf == WeightFormat::Q8Code)
                                                          ? std::optional<ttnn::Shape>(ttnn::Shape({1, 1, 32, 2048}))
                                                          : std::nullopt;
                const GrChunkReadPlan p = plan_gr_chunk_read(2048, 288, dev, cfg, DataType::BFLOAT16, ddt, udt, ds, us);
                CHECK(p.cb_bytes <= dev.l1_available_bytes);
            }
        }

        auto tiny_dev = dev;
        tiny_dev.l1_available_bytes = 512ULL << 10;
        GrChunkReadConfig cfg;
        CHECK_THROWS_AS(
            plan_gr_chunk_read(2048, 288, tiny_dev, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT8_B),
            std::invalid_argument);
    }

    TEST_CASE("plan_gr_chunk_read BF16+BF16 fits persistent L1 ceiling and adapts streams_bufs") {
        auto dev = p150a_device();
        GrChunkReadConfig cfg;
        cfg.emit_inject = true;
        cfg.emit_bf16 = true;
        cfg.emit_fp32 = true;

        // Blackhole headroom when persistent L1 buffers occupy down to 1,232,896 B (base 112,000 B).
        dev.l1_available_bytes = 1120896ULL;
        const GrChunkReadPlan p2 =
            plan_gr_chunk_read(2048, 288, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        CHECK(p2.streams_bufs == 2U);
        CHECK(p2.cb_bytes == 1089536ULL);
        CHECK(p2.cb_bytes <= dev.l1_available_bytes);

        // Tighter L1 below double-buffered streams_bufs=2 falls back to streams_bufs=1 (-64 KiB).
        dev.l1_available_bytes = 1089535ULL;
        const GrChunkReadPlan p1 =
            plan_gr_chunk_read(2048, 288, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        CHECK(p1.streams_bufs == 1U);
        CHECK(p1.cb_bytes == 1024000ULL);
        CHECK(p1.cb_bytes <= dev.l1_available_bytes);

        // Exact boundary for streams_bufs=1 succeeds; 1 byte less throws with byte totals.
        dev.l1_available_bytes = 1024000ULL;
        const GrChunkReadPlan p1_exact =
            plan_gr_chunk_read(2048, 288, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        CHECK(p1_exact.streams_bufs == 1U);

        dev.l1_available_bytes = 1023999ULL;
        CHECK_THROWS_WITH_AS(
            plan_gr_chunk_read(2048, 288, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16),
            doctest::Contains("1024000"),
            std::invalid_argument);
    }

    TEST_CASE("plan_gr_chunk_read rejects invalid R, config, formats, and Q8 scales") {
        const auto dev = p150a_device();
        GrChunkReadConfig cfg;

        CHECK_THROWS_AS(
            plan_gr_chunk_read(0, 288, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT8_B),
            std::invalid_argument);
        CHECK_THROWS_AS(
            plan_gr_chunk_read(32, 288, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT8_B),
            std::invalid_argument);
        CHECK_THROWS_AS(
            plan_gr_chunk_read(48, 288, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT8_B),
            std::invalid_argument);

        auto no_out = cfg;
        no_out.emit_bf16 = false;
        no_out.emit_fp32 = false;
        CHECK_THROWS_AS(
            plan_gr_chunk_read(64, 288, dev, no_out, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT8_B),
            std::invalid_argument);

        auto bad_eps = cfg;
        bad_eps.eps = -1e-6f;
        CHECK_THROWS_AS(
            plan_gr_chunk_read(64, 288, dev, bad_eps, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT8_B),
            std::invalid_argument);
        bad_eps.eps = std::numeric_limits<float>::quiet_NaN();
        CHECK_THROWS_AS(
            plan_gr_chunk_read(64, 288, dev, bad_eps, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT8_B),
            std::invalid_argument);

        CHECK_THROWS_AS(
            plan_gr_chunk_read(64, 256, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT8_B),
            std::invalid_argument);
        auto no_inj = cfg;
        no_inj.emit_inject = false;
        CHECK_THROWS_AS(
            plan_gr_chunk_read(64, 288, dev, no_inj, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT8_B),
            std::invalid_argument);

        CHECK_THROWS_AS(
            plan_gr_chunk_read(64, 288, dev, cfg, DataType::BFLOAT8_B, DataType::BFLOAT8_B, DataType::BFLOAT8_B),
            std::invalid_argument);

        auto q8_down = cfg;
        q8_down.down_weight_format = WeightFormat::Q8Code;
        CHECK_THROWS_AS(
            plan_gr_chunk_read(64, 288, dev, q8_down, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT8_B),
            std::invalid_argument);
        q8_down.fidelity = MathFidelity::HiFi2;
        CHECK_THROWS_AS(
            plan_gr_chunk_read(
                64,
                288,
                dev,
                q8_down,
                DataType::BFLOAT16,
                DataType::BFLOAT8_B,
                DataType::BFLOAT8_B,
                ttnn::Shape({1, 1, 9, 8192})),
            std::invalid_argument);

        CHECK_THROWS_AS(
            plan_gr_chunk_read(
                64,
                288,
                dev,
                cfg,
                DataType::BFLOAT16,
                DataType::BFLOAT8_B,
                DataType::BFLOAT8_B,
                ttnn::Shape({1, 1, 9, 8192})),
            std::invalid_argument);
        CHECK_THROWS_AS(
            plan_gr_chunk_read(
                64,
                288,
                dev,
                cfg,
                DataType::BFLOAT16,
                DataType::BFLOAT8_B,
                DataType::BFLOAT8_B,
                std::nullopt,
                ttnn::Shape({1, 1, 32, 2048})),
            std::invalid_argument);
    }

}  // TEST_SUITE("host")

TEST_SUITE("device") {
    TEST_CASE("gr_chunk_read non_q8 R=64 accuracy vs FP64 and unfused chain") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 64;
        const auto streams_vals = make_random_floats(std::size_t{R} * kGrChunkReadWide, 101, 0.5F);
        const auto norm_w_vals = make_random_floats(kGrChunkReadWide, 102, 0.1F);

        const Tensor streams = upload_tile_tensor(dev, streams_vals, R, kGrChunkReadWide, DataType::FLOAT32);
        const Tensor norm_w_bf16 = upload_tile_tensor(dev, norm_w_vals, 1, kGrChunkReadWide, DataType::BFLOAT16);
        const auto norm_w_bf16_ref =
            ttnn::to_layout(ttnn::typecast(norm_w_bf16, DataType::FLOAT32), Layout::ROW_MAJOR).to_vector<float>();

        std::vector<std::uint32_t> all_rows(R);
        for (std::uint32_t r = 0; r < R; ++r) {
            all_rows[r] = r;
        }

        struct CaseSpec {
            DataType down_dt;
            DataType up_dt;
            bool emit_inject;
            bool emit_bf16;
            bool emit_fp32;
            bool zero_centred;
            std::uint32_t seed;
        };

        const std::vector<CaseSpec> cases = {
            {DataType::BFLOAT16, DataType::BFLOAT16, true, true, true, true, 201},
            {DataType::BFLOAT8_B, DataType::BFLOAT8_B, true, true, true, true, 202},
            {DataType::BFLOAT4_B, DataType::BFLOAT4_B, false, true, true, false, 203},
            {DataType::BFLOAT8_B, DataType::BFLOAT16, true, true, false, true, 204},
            {DataType::BFLOAT8_B, DataType::BFLOAT8_B, false, false, true, true, 205},
        };

        for (const auto& tc : cases) {
            const std::uint32_t n_down = tc.emit_inject ? 288U : 256U;
            const auto w = make_non_q8_weights(dev, n_down, tc.down_dt, tc.up_dt, tc.seed);

            std::optional<Tensor> post_out =
                tc.emit_inject ? std::optional(alloc_tile_tensor(dev, R, 32, DataType::FLOAT32)) : std::nullopt;
            std::optional<Tensor> x_bf16 =
                tc.emit_bf16 ? std::optional(alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::BFLOAT16))
                             : std::nullopt;
            std::optional<Tensor> x_fp32 =
                tc.emit_fp32 ? std::optional(alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32))
                             : std::nullopt;

            GrChunkReadConfig cfg;
            cfg.eps = 1e-6f;
            cfg.zero_centred = tc.zero_centred;
            cfg.emit_inject = tc.emit_inject;
            cfg.emit_bf16 = tc.emit_bf16;
            cfg.emit_fp32 = tc.emit_fp32;

            gr_chunk_read(streams, norm_w_bf16, w.w_down, w.w_up, post_out, x_bf16, x_fp32, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            // Unfused reference: block_norm -> gr_down -> gr_up_mix.
            const Tensor xn_unfused = alloc_tile_tensor(dev, R, kGrChunkReadWide, DataType::FLOAT32);
            block_norm(streams, norm_w_bf16, cfg.eps, xn_unfused, kGrChunkReadHidden, cfg.zero_centred);
            const Tensor act_unfused = alloc_tile_tensor(dev, R, kGrChunkReadLowrank, DataType::FLOAT32);
            std::optional<Tensor> post_unfused =
                tc.emit_inject ? std::optional(alloc_tile_tensor(dev, R, 32, DataType::FLOAT32)) : std::nullopt;
            GrDownConfig down_cfg;
            down_cfg.emit_inject = tc.emit_inject;
            gr_down(xn_unfused, w.w_down, act_unfused, post_unfused, down_cfg);

            std::optional<Tensor> x_bf16_unfused =
                tc.emit_bf16 ? std::optional(alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::BFLOAT16))
                             : std::nullopt;
            std::optional<Tensor> x_fp32_unfused =
                tc.emit_fp32 ? std::optional(alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32))
                             : std::nullopt;
            GrUpMixConfig up_cfg;
            up_cfg.emit_bf16 = tc.emit_bf16;
            up_cfg.emit_fp32 = tc.emit_fp32;
            gr_up_mix(act_unfused, xn_unfused, w.w_up, x_bf16_unfused, x_fp32_unfused, std::nullopt, up_cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto fp64_ref = run_fp64_reference(
                streams_vals, norm_w_bf16_ref, w.w_down_ref, w.w_up_ref, all_rows, n_down, cfg.eps, cfg.zero_centred);

            if (tc.emit_fp32) {
                const auto got_fp32 = read_fp32(*x_fp32);
                const auto unf_fp32 = read_fp32(*x_fp32_unfused);
                CHECK(rel_l2(got_fp32, fp64_ref.x) <= 1e-4);
                CHECK(rel_l2(got_fp32, unf_fp32) <= 5e-5);
            }
            if (tc.emit_bf16) {
                const auto got_bf16_bits = read_bf16_bits(*x_bf16);
                const auto got_bf16_f32 = bf16_bits_to_float(got_bf16_bits);
                CHECK(rel_l2(got_bf16_f32, fp64_ref.x) <= 2e-3);
                if (tc.emit_fp32) {
                    const auto cast_bits = read_bf16_bits(ttnn::typecast(*x_fp32, DataType::BFLOAT16));
                    CHECK(bf16_within_1ulp_fraction(got_bf16_bits, cast_bits) >= 0.999);
                }
            }
            if (tc.emit_inject) {
                const auto got_post_full = read_fp32(*post_out);
                std::vector<float> got_post(R * 4U);
                for (std::uint32_t r = 0; r < R; ++r) {
                    for (std::uint32_t c = 0; c < 4U; ++c) {
                        got_post[r * 4U + c] = got_post_full[r * 32U + c];
                    }
                }
                CHECK(rel_l2(got_post, fp64_ref.post) <= 1e-4);
            }
        }
    }

    TEST_CASE("gr_chunk_read q8 R=64 accuracy for Q8+Q8, Q8+Bfp8B, and Bf16+Q8") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 64;
        const auto streams_vals = make_random_floats(std::size_t{R} * kGrChunkReadWide, 301, 0.5F);
        const auto norm_w_vals = make_random_floats(kGrChunkReadWide, 302, 0.1F);

        const Tensor streams = upload_tile_tensor(dev, streams_vals, R, kGrChunkReadWide, DataType::FLOAT32);
        const Tensor norm_w = upload_tile_tensor(dev, norm_w_vals, 1, kGrChunkReadWide, DataType::BFLOAT16);
        const auto norm_w_ref =
            ttnn::to_layout(ttnn::typecast(norm_w, DataType::FLOAT32), Layout::ROW_MAJOR).to_vector<float>();

        const auto wd_q8 = make_q8_down_weights(dev, 288, 303);
        const auto wu_q8 = make_q8_up_weights(dev, 304);
        const auto non_q8_bfp8 = make_non_q8_weights(dev, 288, DataType::BFLOAT8_B, DataType::BFLOAT8_B, 305);
        const auto non_q8_bf16 = make_non_q8_weights(dev, 288, DataType::BFLOAT16, DataType::BFLOAT16, 306);

        std::vector<std::uint32_t> all_rows(R);
        for (std::uint32_t r = 0; r < R; ++r) {
            all_rows[r] = r;
        }

        struct Q8Case {
            bool down_q8;
            bool up_q8;
            bool use_bf16_non_q8;
        };
        for (const Q8Case tc : {Q8Case{true, true, false}, Q8Case{true, false, false}, Q8Case{false, true, true}}) {
            const Tensor& wd = tc.down_q8 ? wd_q8.code : (tc.use_bf16_non_q8 ? non_q8_bf16.w_down : non_q8_bfp8.w_down);
            const Tensor& wu = tc.up_q8 ? wu_q8.code : (tc.use_bf16_non_q8 ? non_q8_bf16.w_up : non_q8_bfp8.w_up);
            const auto& wd_ref =
                tc.down_q8 ? wd_q8.ref_kn : (tc.use_bf16_non_q8 ? non_q8_bf16.w_down_ref : non_q8_bfp8.w_down_ref);
            const auto& wu_ref =
                tc.up_q8 ? wu_q8.ref_kn : (tc.use_bf16_non_q8 ? non_q8_bf16.w_up_ref : non_q8_bfp8.w_up_ref);
            const std::optional<Tensor> ds = tc.down_q8 ? std::optional(wd_q8.scales) : std::nullopt;
            const std::optional<Tensor> us = tc.up_q8 ? std::optional(wu_q8.scales) : std::nullopt;

            GrChunkReadConfig cfg;
            cfg.emit_inject = true;
            cfg.emit_bf16 = true;
            cfg.emit_fp32 = true;
            cfg.down_weight_format = tc.down_q8 ? std::optional(WeightFormat::Q8Code) : std::nullopt;
            cfg.up_weight_format = tc.up_q8 ? std::optional(WeightFormat::Q8Code) : std::nullopt;

            const Tensor post_out = alloc_tile_tensor(dev, R, 32, DataType::FLOAT32);
            const Tensor x_bf16 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::BFLOAT16);
            const Tensor x_fp32 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32);
            gr_chunk_read(streams, norm_w, wd, wu, post_out, x_bf16, x_fp32, cfg, ds, us);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            // Unfused chain reference.
            const Tensor xn_unf = alloc_tile_tensor(dev, R, kGrChunkReadWide, DataType::FLOAT32);
            block_norm(streams, norm_w, cfg.eps, xn_unf, kGrChunkReadHidden, cfg.zero_centred);
            const Tensor act_unf = alloc_tile_tensor(dev, R, kGrChunkReadLowrank, DataType::FLOAT32);
            const Tensor post_unf = alloc_tile_tensor(dev, R, 32, DataType::FLOAT32);
            GrDownConfig dcfg{
                .emit_inject = true, .fidelity = MathFidelity::HiFi4, .weight_format = cfg.down_weight_format};
            gr_down(xn_unf, wd, act_unf, post_unf, dcfg, std::nullopt, ds);
            const Tensor x_bf16_unf = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::BFLOAT16);
            const Tensor x_fp32_unf = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32);
            GrUpMixConfig ucfg{
                .emit_bf16 = true,
                .emit_fp32 = true,
                .mirror_dram = false,
                .fidelity = MathFidelity::HiFi4,
                .weight_format = cfg.up_weight_format};
            gr_up_mix(act_unf, xn_unf, wu, x_bf16_unf, x_fp32_unf, std::nullopt, ucfg, std::nullopt, us);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto fp64_ref =
                run_fp64_reference(streams_vals, norm_w_ref, wd_ref, wu_ref, all_rows, 288, cfg.eps, cfg.zero_centred);
            const auto got_fp32 = read_fp32(x_fp32);
            const auto unf_fp32 = read_fp32(x_fp32_unf);
            CHECK(rel_l2(got_fp32, fp64_ref.x) <= 1e-4);
            CHECK(rel_l2(got_fp32, unf_fp32) <= 5e-5);

            const auto got_bf16_bits = read_bf16_bits(x_bf16);
            const auto cast_bits = read_bf16_bits(ttnn::typecast(x_fp32, DataType::BFLOAT16));
            CHECK(rel_l2(bf16_bits_to_float(got_bf16_bits), fp64_ref.x) <= 2e-3);
            CHECK(bf16_within_1ulp_fraction(got_bf16_bits, cast_bits) >= 0.999);

            const auto got_post_full = read_fp32(post_out);
            std::vector<float> got_post(R * 4U);
            for (std::uint32_t r = 0; r < R; ++r) {
                for (std::uint32_t c = 0; c < 4U; ++c) {
                    got_post[r * 4U + c] = got_post_full[r * 32U + c];
                }
            }
            CHECK(rel_l2(got_post, fp64_ref.post) <= 1e-4);
        }
    }

    TEST_CASE("gr_chunk_read large R=128, 2048, 4096 accuracy and FP32 norm_weight") {
        auto& dev = ttiom::test::dense::device();
        const auto w = make_non_q8_weights(dev, 288, DataType::BFLOAT8_B, DataType::BFLOAT8_B, 401);
        const auto norm_w_vals = make_random_floats(kGrChunkReadWide, 402, 0.1F);
        const Tensor norm_w_bf16 = upload_tile_tensor(dev, norm_w_vals, 1, kGrChunkReadWide, DataType::BFLOAT16);
        const auto norm_w_bf16_ref =
            ttnn::to_layout(ttnn::typecast(norm_w_bf16, DataType::FLOAT32), Layout::ROW_MAJOR).to_vector<float>();
        // Also test FP32 [1, 1, 32, 8192] norm_weight (only row 0 is read).
        std::vector<float> norm_w_32(32U * kGrChunkReadWide, 0.0F);
        std::copy(norm_w_vals.begin(), norm_w_vals.end(), norm_w_32.begin());
        const Tensor norm_w_fp32 = upload_tile_tensor(dev, norm_w_32, 32, kGrChunkReadWide, DataType::FLOAT32);

        for (const std::uint32_t R : {128U, 2048U, 4096U}) {
            const auto streams_vals = make_random_floats(std::size_t{R} * kGrChunkReadWide, 410U + R, 0.5F);
            const Tensor streams = upload_tile_tensor(dev, streams_vals, R, kGrChunkReadWide, DataType::FLOAT32);
            const Tensor post_out = alloc_tile_tensor(dev, R, 32, DataType::FLOAT32);
            const Tensor x_bf16 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::BFLOAT16);
            const Tensor x_fp32 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32);

            GrChunkReadConfig cfg;
            cfg.emit_inject = true;
            cfg.emit_bf16 = true;
            cfg.emit_fp32 = true;

            const bool use_fp32_nw = (R == 128U);
            const Tensor& nw = use_fp32_nw ? norm_w_fp32 : norm_w_bf16;
            const auto& nw_ref = use_fp32_nw ? norm_w_vals : norm_w_bf16_ref;

            gr_chunk_read(streams, nw, w.w_down, w.w_up, post_out, x_bf16, x_fp32, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            // Sample 12 rows spanning all 6 groups and multiple within-tile row positions for fast FP64 oracle check.
            std::vector<std::uint32_t> sample_rows;
            const std::uint32_t step = R / 12U;
            for (std::uint32_t i = 0; i < 12U; ++i) {
                sample_rows.push_back((i * step + (i % 32U)) % R);
            }
            const auto fp64_ref = run_fp64_reference(
                streams_vals, nw_ref, w.w_down_ref, w.w_up_ref, sample_rows, 288, cfg.eps, cfg.zero_centred);

            const auto got_fp32_all = read_fp32(x_fp32);
            const auto got_bf16_bits_all = read_bf16_bits(x_bf16);
            const auto cast_bits_all = read_bf16_bits(ttnn::typecast(x_fp32, DataType::BFLOAT16));
            const auto got_post_all = read_fp32(post_out);

            std::vector<float> got_fp32_s(sample_rows.size() * kGrChunkReadHidden);
            std::vector<std::uint16_t> got_bf16_s(sample_rows.size() * kGrChunkReadHidden);
            std::vector<float> got_post_s(sample_rows.size() * 4U);
            for (std::size_t i = 0; i < sample_rows.size(); ++i) {
                const std::uint32_t r = sample_rows[i];
                std::copy_n(
                    got_fp32_all.data() + std::size_t{r} * kGrChunkReadHidden,
                    kGrChunkReadHidden,
                    got_fp32_s.data() + i * kGrChunkReadHidden);
                std::copy_n(
                    got_bf16_bits_all.data() + std::size_t{r} * kGrChunkReadHidden,
                    kGrChunkReadHidden,
                    got_bf16_s.data() + i * kGrChunkReadHidden);
                std::copy_n(got_post_all.data() + std::size_t{r} * 32U, 4U, got_post_s.data() + i * 4U);
            }

            CHECK(rel_l2(got_fp32_s, fp64_ref.x) <= 1e-4);
            CHECK(rel_l2(bf16_bits_to_float(got_bf16_s), fp64_ref.x) <= 2e-3);
            CHECK(bf16_within_1ulp_fraction(got_bf16_bits_all, cast_bits_all) >= 0.999);
            CHECK(rel_l2(got_post_s, fp64_ref.post) <= 1e-4);

            // Also compare against unfused chain for BF16 norm_weight (block_norm requires BF16 weight).
            if (!use_fp32_nw && R == 2048U) {
                const Tensor xn_unf = alloc_tile_tensor(dev, R, kGrChunkReadWide, DataType::FLOAT32);
                block_norm(streams, norm_w_bf16, cfg.eps, xn_unf, kGrChunkReadHidden, cfg.zero_centred);
                const Tensor act_unf = alloc_tile_tensor(dev, R, kGrChunkReadLowrank, DataType::FLOAT32);
                const Tensor post_unf = alloc_tile_tensor(dev, R, 32, DataType::FLOAT32);
                gr_down(xn_unf, w.w_down, act_unf, post_unf, GrDownConfig{.emit_inject = true});
                const Tensor x_fp32_unf = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32);
                gr_up_mix(
                    act_unf,
                    xn_unf,
                    w.w_up,
                    std::nullopt,
                    x_fp32_unf,
                    std::nullopt,
                    GrUpMixConfig{.emit_bf16 = false, .emit_fp32 = true});
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                CHECK(rel_l2(got_fp32_all, read_fp32(x_fp32_unf)) <= 5e-5);
            }
        }
    }

    TEST_CASE("gr_chunk_read row invariance is bitwise-identical between R=64 and R=2048") {
        auto& dev = ttiom::test::dense::device();
        const auto w = make_non_q8_weights(dev, 288, DataType::BFLOAT8_B, DataType::BFLOAT8_B, 501);
        const auto norm_w_vals = make_random_floats(kGrChunkReadWide, 502, 0.1F);
        const Tensor norm_w = upload_tile_tensor(dev, norm_w_vals, 1, kGrChunkReadWide, DataType::BFLOAT16);

        const auto probe_row = make_random_floats(kGrChunkReadWide, 503, 0.5F);
        auto s64 = make_random_floats(64ULL * kGrChunkReadWide, 504, 0.5F);
        auto s2048 = make_random_floats(2048ULL * kGrChunkReadWide, 505, 0.5F);

        // Place the exact same row at different tile/intra-tile positions in R=64 and R=2048.
        const std::uint32_t pos64_a = 3;
        const std::uint32_t pos64_b = 57;
        const std::uint32_t pos2048_a = 0;
        const std::uint32_t pos2048_b = 719;
        const std::uint32_t pos2048_c = 2047;
        std::copy(probe_row.begin(), probe_row.end(), s64.begin() + std::size_t{pos64_a} * kGrChunkReadWide);
        std::copy(probe_row.begin(), probe_row.end(), s64.begin() + std::size_t{pos64_b} * kGrChunkReadWide);
        std::copy(probe_row.begin(), probe_row.end(), s2048.begin() + std::size_t{pos2048_a} * kGrChunkReadWide);
        std::copy(probe_row.begin(), probe_row.end(), s2048.begin() + std::size_t{pos2048_b} * kGrChunkReadWide);
        std::copy(probe_row.begin(), probe_row.end(), s2048.begin() + std::size_t{pos2048_c} * kGrChunkReadWide);

        GrChunkReadConfig cfg;
        cfg.emit_inject = true;
        cfg.emit_bf16 = false;
        cfg.emit_fp32 = true;

        const Tensor t64 = upload_tile_tensor(dev, s64, 64, kGrChunkReadWide, DataType::FLOAT32);
        const Tensor post64 = alloc_tile_tensor(dev, 64, 32, DataType::FLOAT32);
        const Tensor out64 = alloc_tile_tensor(dev, 64, kGrChunkReadHidden, DataType::FLOAT32);
        gr_chunk_read(t64, norm_w, w.w_down, w.w_up, post64, std::nullopt, out64, cfg);

        const Tensor t2048 = upload_tile_tensor(dev, s2048, 2048, kGrChunkReadWide, DataType::FLOAT32);
        const Tensor post2048 = alloc_tile_tensor(dev, 2048, 32, DataType::FLOAT32);
        const Tensor out2048 = alloc_tile_tensor(dev, 2048, kGrChunkReadHidden, DataType::FLOAT32);
        gr_chunk_read(t2048, norm_w, w.w_down, w.w_up, post2048, std::nullopt, out2048, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

        const auto x64 = read_fp32(out64);
        const auto x2048 = read_fp32(out2048);
        const auto p64 = read_fp32(post64);
        const auto p2048 = read_fp32(post2048);

        auto check_row_eq = [](const std::vector<float>& a,
                               std::uint32_t ra,
                               const std::vector<float>& b,
                               std::uint32_t rb,
                               std::uint32_t stride,
                               std::uint32_t cols) {
            CHECK(
                std::memcmp(
                    a.data() + std::size_t{ra} * stride, b.data() + std::size_t{rb} * stride, cols * sizeof(float)) ==
                0);
        };
        check_row_eq(x64, pos64_a, x64, pos64_b, kGrChunkReadHidden, kGrChunkReadHidden);
        check_row_eq(x64, pos64_a, x2048, pos2048_a, kGrChunkReadHidden, kGrChunkReadHidden);
        check_row_eq(x64, pos64_a, x2048, pos2048_b, kGrChunkReadHidden, kGrChunkReadHidden);
        check_row_eq(x64, pos64_a, x2048, pos2048_c, kGrChunkReadHidden, kGrChunkReadHidden);
        check_row_eq(p64, pos64_a, p2048, pos2048_b, 32U, 4U);
        check_row_eq(p64, pos64_a, p2048, pos2048_c, 32U, 4U);
    }

    TEST_CASE("gr_chunk_read program cache hit, zero allocations, and trace replay") {
        using namespace ttiom::test::dense;
        auto& dev = device();
        constexpr std::uint32_t R = 64;

        const auto w_a = make_non_q8_weights(dev, 288, DataType::BFLOAT8_B, DataType::BFLOAT8_B, 601);
        const auto w_b = make_non_q8_weights(dev, 288, DataType::BFLOAT8_B, DataType::BFLOAT8_B, 602);
        const Tensor nw_a = upload_tile_tensor(
            dev, make_random_floats(kGrChunkReadWide, 603, 0.1F), 1, kGrChunkReadWide, DataType::BFLOAT16);
        const Tensor nw_b = upload_tile_tensor(
            dev, make_random_floats(kGrChunkReadWide, 604, 0.1F), 1, kGrChunkReadWide, DataType::BFLOAT16);
        const Tensor s_a = upload_tile_tensor(
            dev,
            make_random_floats(std::size_t{R} * kGrChunkReadWide, 605, 0.5F),
            R,
            kGrChunkReadWide,
            DataType::FLOAT32);
        const Tensor s_b = upload_tile_tensor(
            dev,
            make_random_floats(std::size_t{R} * kGrChunkReadWide, 606, 0.5F),
            R,
            kGrChunkReadWide,
            DataType::FLOAT32);

        const Tensor post_a = alloc_tile_tensor(dev, R, 32, DataType::FLOAT32);
        const Tensor bf16_a = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::BFLOAT16);
        const Tensor fp32_a = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32);
        const Tensor post_b = alloc_tile_tensor(dev, R, 32, DataType::FLOAT32);
        const Tensor bf16_b = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::BFLOAT16);
        const Tensor fp32_b = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32);

        GrChunkReadConfig cfg;
        cfg.emit_inject = true;
        cfg.emit_bf16 = true;
        cfg.emit_fp32 = true;

        // Warmup call populates program cache.
        gr_chunk_read(s_a, nw_a, w_a.w_down, w_a.w_up, post_a, bf16_a, fp32_a, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const auto cache_before = dev.get_program_cache().num_entries();

        // Swapped buffers must hit program cache with zero device allocations.
        expect_no_allocation(dev, [&] { gr_chunk_read(s_b, nw_b, w_b.w_down, w_b.w_up, post_b, bf16_b, fp32_b, cfg); });
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(dev.get_program_cache().num_entries() == cache_before);
        const auto eager_fp32 = read_fp32(fp32_b);

        // Metal trace capture & replay on distinct output buffers.
        const Tensor post_t = alloc_tile_tensor(dev, R, 32, DataType::FLOAT32);
        const Tensor bf16_t = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::BFLOAT16);
        const Tensor fp32_t = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32);
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        const auto before = alloc_totals(dev);
        gr_chunk_read(s_b, nw_b, w_b.w_down, w_b.w_up, post_t, bf16_t, fp32_t, cfg);
        const auto after = alloc_totals(dev);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
        CHECK(before.dram == after.dram);
        CHECK(before.l1 == after.l1);
        CHECK(dev.get_program_cache().num_entries() == cache_before);

        expect_no_allocation(dev, [&] { ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true); });
        ttnn::operations::trace::release_trace(&dev, tid);
        const auto trace_fp32 = read_fp32(fp32_t);
        CHECK(std::memcmp(eager_fp32.data(), trace_fp32.data(), eager_fp32.size() * sizeof(float)) == 0);
    }

    TEST_CASE("gr_chunk_read device validation rejects bad R, shapes, dtypes, aliasing, and scales") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 64;
        const auto w = make_non_q8_weights(dev, 288, DataType::BFLOAT8_B, DataType::BFLOAT8_B, 701);
        const Tensor nw = upload_tile_tensor(
            dev, make_random_floats(kGrChunkReadWide, 702, 0.1F), 1, kGrChunkReadWide, DataType::BFLOAT16);
        const Tensor streams = alloc_tile_tensor(dev, R, kGrChunkReadWide, DataType::FLOAT32);
        const Tensor post = alloc_tile_tensor(dev, R, 32, DataType::FLOAT32);
        const Tensor x_bf16 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::BFLOAT16);
        const Tensor x_fp32 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32);

        GrChunkReadConfig cfg;
        cfg.emit_inject = true;
        cfg.emit_bf16 = true;
        cfg.emit_fp32 = true;

        // R == 32 rejected.
        const Tensor s32 = alloc_tile_tensor(dev, 32, kGrChunkReadWide, DataType::FLOAT32);
        const Tensor p32 = alloc_tile_tensor(dev, 32, 32, DataType::FLOAT32);
        const Tensor b32 = alloc_tile_tensor(dev, 32, kGrChunkReadHidden, DataType::BFLOAT16);
        const Tensor f32 = alloc_tile_tensor(dev, 32, kGrChunkReadHidden, DataType::FLOAT32);
        CHECK_THROWS_AS(gr_chunk_read(s32, nw, w.w_down, w.w_up, p32, b32, f32, cfg), std::invalid_argument);

        // Neither output enabled.
        auto no_out = cfg;
        no_out.emit_bf16 = false;
        no_out.emit_fp32 = false;
        CHECK_THROWS_AS(
            gr_chunk_read(streams, nw, w.w_down, w.w_up, post, std::nullopt, std::nullopt, no_out),
            std::invalid_argument);

        // Missing / unexpected optional outputs.
        CHECK_THROWS_AS(
            gr_chunk_read(streams, nw, w.w_down, w.w_up, std::nullopt, x_bf16, x_fp32, cfg), std::invalid_argument);
        CHECK_THROWS_AS(
            gr_chunk_read(streams, nw, w.w_down, w.w_up, post, std::nullopt, x_fp32, cfg), std::invalid_argument);
        CHECK_THROWS_AS(
            gr_chunk_read(streams, nw, w.w_down, w.w_up, post, x_bf16, std::nullopt, cfg), std::invalid_argument);

        // Wrong streams dtype (BF16).
        const Tensor streams_bf16 = alloc_tile_tensor(dev, R, kGrChunkReadWide, DataType::BFLOAT16);
        CHECK_THROWS_AS(
            gr_chunk_read(streams_bf16, nw, w.w_down, w.w_up, post, x_bf16, x_fp32, cfg), std::invalid_argument);

        // Wrong output shape.
        const Tensor bad_out = alloc_tile_tensor(dev, 128, kGrChunkReadHidden, DataType::FLOAT32);
        CHECK_THROWS_AS(
            gr_chunk_read(streams, nw, w.w_down, w.w_up, post, x_bf16, bad_out, cfg), std::invalid_argument);

        // Wrong input layout (ROW_MAJOR).
        const Tensor streams_rm =
            ttnn::zeros(ttnn::Shape({1, 1, R, kGrChunkReadWide}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        CHECK_THROWS_WITH_AS(
            gr_chunk_read(streams_rm, nw, w.w_down, w.w_up, post, x_bf16, x_fp32, cfg),
            doctest::Contains("TILE layout"),
            std::invalid_argument);

        // Wrong input memory config (L1 instead of DRAM INTERLEAVED).
        const Tensor streams_l1 =
            alloc_tile_tensor(dev, R, kGrChunkReadWide, DataType::FLOAT32, ttnn::L1_MEMORY_CONFIG);
        CHECK_THROWS_WITH_AS(
            gr_chunk_read(streams_l1, nw, w.w_down, w.w_up, post, x_bf16, x_fp32, cfg),
            doctest::Contains("DRAM INTERLEAVED"),
            std::invalid_argument);

        // Aliased buffers (matching dtype/layout/memcfg so the aliasing guards are reached).
        CHECK_THROWS_WITH_AS(
            gr_chunk_read(streams, nw, w.w_down, w.w_up, post, x_bf16, streams, cfg),
            doctest::Contains("alias"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            gr_chunk_read(streams, nw, w.w_down, w.w_up, streams, x_bf16, x_fp32, cfg),
            doctest::Contains("alias"),
            std::invalid_argument);

        // Missing Q8 scales.
        auto q8_cfg = cfg;
        q8_cfg.down_weight_format = WeightFormat::Q8Code;
        CHECK_THROWS_AS(
            gr_chunk_read(streams, nw, w.w_down, w.w_up, post, x_bf16, x_fp32, q8_cfg), std::invalid_argument);
    }

    TEST_CASE("gr_chunk_read large negative pre-activations stay finite without NaN") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t R = 64;
        constexpr std::uint32_t n_down = 288;

        // streams = 1.0, norm_w = 0.0 (zero_centred = true) => xn = 1.0 everywhere.
        const std::vector<float> streams_vals(std::size_t{R} * kGrChunkReadWide, 1.0F);
        const std::vector<float> norm_w_vals(kGrChunkReadWide, 0.0F);

        // w_down: cols 0..127 = -0.125 (dot = -1024 <= -100, tests silu_deg4_rows),
        // cols 128..255 = +0.125 (act = +1024), cols 256..259 = -0.125 (post_out dot = -1024), cols 260..287 = 0.
        std::vector<float> wd_vals(std::size_t{kGrChunkReadWide} * n_down, 0.0F);
        for (std::uint32_t r = 0; r < kGrChunkReadWide; ++r) {
            for (std::uint32_t c = 0; c < 128U; ++c) {
                wd_vals[std::size_t{r} * n_down + c] = -0.125F;
            }
            for (std::uint32_t c = 128U; c < 256U; ++c) {
                wd_vals[std::size_t{r} * n_down + c] = 0.125F;
            }
            for (std::uint32_t c = 256U; c < 260U; ++c) {
                wd_vals[std::size_t{r} * n_down + c] = -0.125F;
            }
        }
        const Tensor wd_interleaved = upload_tile_tensor(dev, wd_vals, kGrChunkReadWide, n_down, DataType::BFLOAT16);
        std::vector<std::byte> wd_raw = extract_raw_tile_bytes(wd_interleaved);
        pack_gr_down_inplace(
            wd_raw,
            detail::dense_stream_tile_bytes(DataType::BFLOAT16),
            kGrChunkReadWide / 32U,
            n_down / 32U,
            info.banks);
        const MemoryConfig wd_mc = gr_down_weight_memory_config(kGrChunkReadWide, n_down, DataType::BFLOAT16, dev);
        const Tensor w_down = upload_raw_tile_bytes(
            dev, std::move(wd_raw), ttnn::Shape({1, 1, n_down, kGrChunkReadWide}), DataType::BFLOAT16, wd_mc);

        // w_up: rows 128..255 = -0.015625 => act @ w_up = 128 * 1024 * (-1/64) = -2048 <= -100 (tests
        // sigmoid_mul_pair_rows).
        std::vector<float> wu_vals(std::size_t{kGrChunkReadLowrank} * kGrChunkReadWide, 0.0F);
        for (std::uint32_t r = 128U; r < kGrChunkReadLowrank; ++r) {
            for (std::uint32_t c = 0; c < kGrChunkReadWide; ++c) {
                wu_vals[std::size_t{r} * kGrChunkReadWide + c] = -0.015625F;
            }
        }
        const Tensor wu_interleaved =
            upload_tile_tensor(dev, wu_vals, kGrChunkReadLowrank, kGrChunkReadWide, DataType::BFLOAT16);
        DenseStreamConfig ds_cfg;
        ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
        ds_cfg.placement = DenseStreamPlacement::Direct16c;
        const DenseStreamPlan ds_plan = plan_dense_stream(
            kGrChunkReadLowrank,
            kGrChunkReadWide,
            info,
            ds_cfg,
            DataType::FLOAT32,
            DataType::BFLOAT16,
            DataType::FLOAT32);
        std::vector<std::byte> wu_raw = extract_raw_tile_bytes(wu_interleaved);
        pack_bank_local_nmajor_inplace(
            wu_raw, detail::dense_stream_tile_bytes(DataType::BFLOAT16), ds_plan.kt, ds_plan.nt, ds_plan.banks);
        const MemoryConfig wu_mc = weight_memory_config(ds_plan, dev);
        const ttnn::Shape wu_shape({1, 1, ds_plan.nt_per_bank * 32U, ds_plan.banks * ds_plan.k});
        const Tensor w_up = upload_raw_tile_bytes(dev, std::move(wu_raw), wu_shape, DataType::BFLOAT16, wu_mc);

        const Tensor streams = upload_tile_tensor(dev, streams_vals, R, kGrChunkReadWide, DataType::FLOAT32);
        const Tensor nw = upload_tile_tensor(dev, norm_w_vals, 1, kGrChunkReadWide, DataType::BFLOAT16);
        const Tensor post = alloc_tile_tensor(dev, R, 32, DataType::FLOAT32);
        const Tensor x_bf16 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::BFLOAT16);
        const Tensor x_fp32 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32);

        GrChunkReadConfig cfg;
        cfg.emit_inject = true;
        cfg.emit_bf16 = true;
        cfg.emit_fp32 = true;

        gr_chunk_read(streams, nw, w_down, w_up, post, x_bf16, x_fp32, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

        const auto got_fp32 = read_fp32(x_fp32);
        const auto got_bf16 = bf16_bits_to_float(read_bf16_bits(x_bf16));
        const auto got_post = read_fp32(post);

        std::size_t non_finite_fp32 = 0;
        float max_abs_fp32 = 0.0F;
        for (float v : got_fp32) {
            if (!std::isfinite(v)) {
                ++non_finite_fp32;
            } else {
                max_abs_fp32 = std::max(max_abs_fp32, std::abs(v));
            }
        }
        CHECK(non_finite_fp32 == 0U);
        CHECK(max_abs_fp32 <= 1e-6F);

        std::size_t non_finite_bf16 = 0;
        float max_abs_bf16 = 0.0F;
        for (float v : got_bf16) {
            if (!std::isfinite(v)) {
                ++non_finite_bf16;
            } else {
                max_abs_bf16 = std::max(max_abs_bf16, std::abs(v));
            }
        }
        CHECK(non_finite_bf16 == 0U);
        CHECK(max_abs_bf16 <= 1e-6F);

        std::size_t non_finite_post = 0;
        float max_abs_post = 0.0F;
        for (std::uint32_t r = 0; r < R; ++r) {
            for (std::uint32_t c = 0; c < 4U; ++c) {
                const float v = got_post[std::size_t{r} * 32U + c];
                if (!std::isfinite(v)) {
                    ++non_finite_post;
                } else {
                    max_abs_post = std::max(max_abs_post, std::abs(v));
                }
            }
        }
        CHECK(non_finite_post == 0U);
        CHECK(max_abs_post <= 1e-6F);
    }

    TEST_CASE("gr_chunk_read BF16 succeeds under persistent L1 ceiling <= 1232896 B and streams_bufs=1 fallback") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 64;
        constexpr std::uint32_t n_down = 288;

        const auto streams_vals = make_random_floats(std::size_t{R} * kGrChunkReadWide, 901, 0.5F);
        const auto norm_w_vals = make_random_floats(kGrChunkReadWide, 902, 0.1F);
        const Tensor streams = upload_tile_tensor(dev, streams_vals, R, kGrChunkReadWide, DataType::FLOAT32);
        const Tensor norm_w = upload_tile_tensor(dev, norm_w_vals, 1, kGrChunkReadWide, DataType::BFLOAT16);
        const auto norm_w_ref =
            ttnn::to_layout(ttnn::typecast(norm_w, DataType::FLOAT32), Layout::ROW_MAJOR).to_vector<float>();
        const auto w = make_non_q8_weights(dev, n_down, DataType::BFLOAT16, DataType::BFLOAT16, 903);

        std::vector<std::uint32_t> all_rows(R);
        for (std::uint32_t r = 0; r < R; ++r) {
            all_rows[r] = r;
        }
        const auto fp64_ref =
            run_fp64_reference(streams_vals, norm_w_ref, w.w_down_ref, w.w_up_ref, all_rows, n_down, 1e-6f, true);

        const std::uint64_t l1_base = dev.allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
        const std::uint64_t l1_top_default = l1_base + dev.allocator()->get_bank_size(tt::tt_metal::BufferType::L1);
        const auto alloc_l1_pin_core0 = [&](std::uint64_t target_top) -> Tensor {
            const std::uint64_t cur_top = dev.lowest_occupied_compute_l1_address().value_or(l1_top_default);
            REQUIRE(cur_top > target_top);
            const std::uint64_t bytes = cur_top - target_top;
            const std::uint32_t n_tiles = static_cast<std::uint32_t>((bytes + 4095ULL) / 4096ULL);
            const tt::tt_metal::CoreRangeSet core0(tt::tt_metal::CoreRange({0, 0}, {0, 0}));
            const tt::tt_metal::ShardSpec shard(core0, {n_tiles * 32U, 32U}, tt::tt_metal::ShardOrientation::ROW_MAJOR);
            const MemoryConfig mc(
                tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED, tt::tt_metal::BufferType::L1, shard);
            return alloc_tile_tensor(dev, n_tiles * 32U, 32U, DataType::FLOAT32, mc);
        };

        GrChunkReadConfig cfg;
        cfg.eps = 1e-6f;
        cfg.zero_centred = true;
        cfg.emit_inject = true;
        cfg.emit_bf16 = true;
        cfg.emit_fp32 = true;

        auto check_outputs = [&](const Tensor& post_out, const Tensor& x_bf16, const Tensor& x_fp32) {
            const auto got_fp32 = read_fp32(x_fp32);
            const auto got_bf16_bits = read_bf16_bits(x_bf16);
            const auto cast_bits = read_bf16_bits(ttnn::typecast(x_fp32, DataType::BFLOAT16));
            CHECK(rel_l2(got_fp32, fp64_ref.x) <= 1e-4);
            CHECK(rel_l2(bf16_bits_to_float(got_bf16_bits), fp64_ref.x) <= 2e-3);
            CHECK(bf16_within_1ulp_fraction(got_bf16_bits, cast_bits) >= 0.999);
            const auto got_post_full = read_fp32(post_out);
            std::vector<float> got_post(R * 4U);
            for (std::uint32_t r = 0; r < R; ++r) {
                for (std::uint32_t c = 0; c < 4U; ++c) {
                    got_post[r * 4U + c] = got_post_full[r * 32U + c];
                }
            }
            CHECK(rel_l2(got_post, fp64_ref.post) <= 1e-4);
        };

        // 1. Push persistent L1 down to <= 1,232,896 B (reproducing C3-GPTQ-v1 + external BF16 drafter).
        //    BF16 gr_chunk_read must succeed at full double-buffered speed (streams_bufs = 2).
        const Tensor pin_ceiling = alloc_l1_pin_core0(1228800ULL);
        const auto occ_1 = dev.lowest_occupied_compute_l1_address();
        REQUIRE(occ_1.has_value());
        REQUIRE(*occ_1 <= 1232896ULL);
        REQUIRE(*occ_1 >= l1_base + 1089536ULL);

        const Tensor post_1 = alloc_tile_tensor(dev, R, 32, DataType::FLOAT32);
        const Tensor bf16_1 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::BFLOAT16);
        const Tensor fp32_1 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32);
        gr_chunk_read(streams, norm_w, w.w_down, w.w_up, post_1, bf16_1, fp32_1, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        check_outputs(post_1, bf16_1, fp32_1);
        const auto cache_after_buf2 = dev.get_program_cache().num_entries();

        // 2. Push persistent L1 below the streams_bufs=2 ceiling to exercise streams_bufs=1 fallback
        //    and program cache re-keying without hitting the stale streams_bufs=2 program.
        const Tensor pin_fallback = alloc_l1_pin_core0(l1_base + 1056768ULL);
        const auto occ_2 = dev.lowest_occupied_compute_l1_address();
        REQUIRE(occ_2.has_value());
        REQUIRE(*occ_2 < l1_base + 1089536ULL);
        REQUIRE(*occ_2 >= l1_base + 1024000ULL);

        const Tensor post_2 = alloc_tile_tensor(dev, R, 32, DataType::FLOAT32);
        const Tensor bf16_2 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::BFLOAT16);
        const Tensor fp32_2 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32);
        gr_chunk_read(streams, norm_w, w.w_down, w.w_up, post_2, bf16_2, fp32_2, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(dev.get_program_cache().num_entries() == cache_after_buf2 + 1U);
        check_outputs(post_2, bf16_2, fp32_2);

        // 3. Pushing below the streams_bufs=1 floor throws std::invalid_argument cleanly.
        const Tensor pin_overflow = alloc_l1_pin_core0(l1_base + 983040ULL);
        const auto occ_3 = dev.lowest_occupied_compute_l1_address();
        REQUIRE(occ_3.has_value());
        REQUIRE(*occ_3 < l1_base + 1024000ULL);
        CHECK_THROWS_WITH_AS(
            gr_chunk_read(streams, norm_w, w.w_down, w.w_up, post_2, bf16_2, fp32_2, cfg),
            doctest::Contains("1024000"),
            std::invalid_argument);
        (void)pin_ceiling;
        (void)pin_fallback;
        (void)pin_overflow;
    }

}  // TEST_SUITE("device")

TEST_SUITE("long") {
    TEST_CASE("gr_chunk_read bench R=2048 Bfp8B HiFi4 vs unfused chain") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t R = 2048;
        constexpr int kWarmup = 5;
        constexpr int kIters = 30;

        const auto w = make_non_q8_weights(dev, 288, DataType::BFLOAT8_B, DataType::BFLOAT8_B, 801);
        const Tensor nw = upload_tile_tensor(
            dev, make_random_floats(kGrChunkReadWide, 802, 0.1F), 1, kGrChunkReadWide, DataType::BFLOAT16);
        const Tensor streams = upload_tile_tensor(
            dev,
            make_random_floats(std::size_t{R} * kGrChunkReadWide, 803, 0.5F),
            R,
            kGrChunkReadWide,
            DataType::FLOAT32);

        const Tensor post = alloc_tile_tensor(dev, R, 32, DataType::FLOAT32);
        const Tensor x_bf16 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::BFLOAT16);
        const Tensor x_fp32 = alloc_tile_tensor(dev, R, kGrChunkReadHidden, DataType::FLOAT32);
        const Tensor xn_unf = alloc_tile_tensor(dev, R, kGrChunkReadWide, DataType::FLOAT32);
        const Tensor act_unf = alloc_tile_tensor(dev, R, kGrChunkReadLowrank, DataType::FLOAT32);

        GrChunkReadConfig cfg;
        cfg.emit_inject = true;
        cfg.emit_bf16 = true;
        cfg.emit_fp32 = true;
        cfg.fidelity = MathFidelity::HiFi4;

        // Warmup both paths.
        for (int i = 0; i < kWarmup; ++i) {
            gr_chunk_read(streams, nw, w.w_down, w.w_up, post, x_bf16, x_fp32, cfg);
            block_norm(streams, nw, cfg.eps, xn_unf, kGrChunkReadHidden, cfg.zero_centred);
            gr_down(xn_unf, w.w_down, act_unf, post, GrDownConfig{.emit_inject = true});
            gr_up_mix(
                act_unf,
                xn_unf,
                w.w_up,
                x_bf16,
                x_fp32,
                std::nullopt,
                GrUpMixConfig{.emit_bf16 = true, .emit_fp32 = true});
        }
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

        // Trace-captured fused benchmark.
        const auto tid_fused = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        gr_chunk_read(streams, nw, w.w_down, w.w_up, post, x_bf16, x_fp32, cfg);
        ttnn::operations::trace::end_trace_capture(&dev, tid_fused, ttnn::QueueId(0));
        ttnn::operations::trace::execute_trace(&dev, tid_fused, ttnn::QueueId(0), true);

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
            ttnn::operations::trace::execute_trace(&dev, tid_fused, ttnn::QueueId(0), false);
        }
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const auto t1 = std::chrono::steady_clock::now();
        ttnn::operations::trace::release_trace(&dev, tid_fused);
        const double fused_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;

        // Trace-captured unfused benchmark.
        const auto tid_unf = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        block_norm(streams, nw, cfg.eps, xn_unf, kGrChunkReadHidden, cfg.zero_centred);
        gr_down(xn_unf, w.w_down, act_unf, post, GrDownConfig{.emit_inject = true});
        gr_up_mix(
            act_unf, xn_unf, w.w_up, x_bf16, x_fp32, std::nullopt, GrUpMixConfig{.emit_bf16 = true, .emit_fp32 = true});
        ttnn::operations::trace::end_trace_capture(&dev, tid_unf, ttnn::QueueId(0));
        ttnn::operations::trace::execute_trace(&dev, tid_unf, ttnn::QueueId(0), true);

        const auto u0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
            ttnn::operations::trace::execute_trace(&dev, tid_unf, ttnn::QueueId(0), false);
        }
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const auto u1 = std::chrono::steady_clock::now();
        ttnn::operations::trace::release_trace(&dev, tid_unf);
        const double unfused_ms = std::chrono::duration<double, std::milli>(u1 - u0).count() / kIters;
        const double speedup = unfused_ms / fused_ms;

        std::cout << "[gr_chunk_read bench R=2048 Bfp8B HiFi4] fused=" << fused_ms << " ms/call (" << (fused_ms * 80.0)
                  << " ms/80 sites), unfused=" << unfused_ms << " ms/call (" << (unfused_ms * 80.0)
                  << " ms/80 sites), speedup=" << speedup << "x\n";

        CHECK(fused_ms <= 0.70);
        CHECK(speedup >= 2.2);
    }

}  // TEST_SUITE("long")
