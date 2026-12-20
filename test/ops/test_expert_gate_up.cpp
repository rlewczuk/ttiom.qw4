// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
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
#include "devexp/coded.hpp"
#include "device_fixture.hpp"
#include "ttiom/ops/expert_gate_up.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"

using namespace ttiom::ops;
using tt::tt_metal::BufferType;
using tt::tt_metal::Layout;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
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

TensorSpec dram_spec(DataType dt, Layout lay, std::vector<std::uint32_t> shape) {
    return TensorSpec(
        ttnn::Shape(std::move(shape)),
        TensorLayout(dt, PageConfig(lay), MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM)));
}

Tensor make_filled_bf16(ttnn::MeshDevice& dev, std::uint32_t G, std::uint32_t N, float val) {
    return Tensor::from_vector(
        std::vector<bfloat16>(std::size_t{G} * 32U * N, bfloat16(val)),
        dram_spec(DataType::BFLOAT16, Layout::TILE, {1U, G, 32U, N}),
        &dev);
}

Tensor upload_idx(ttnn::MeshDevice& dev, std::span<const std::uint16_t> idx_vals) {
    return Tensor::from_vector(
        std::vector<std::uint16_t>(idx_vals.begin(), idx_vals.end()),
        dram_spec(DataType::UINT16, Layout::ROW_MAJOR, {1U, 1U, 1U, static_cast<std::uint32_t>(idx_vals.size())}),
        &dev);
}

Tensor upload_group_weights(ttnn::MeshDevice& dev, std::span<const float> weights_g32, std::uint32_t G) {
    REQUIRE(weights_g32.size() == std::size_t{G} * 32U);
    return Tensor::from_vector(
        std::vector<float>(weights_g32.begin(), weights_g32.end()),
        dram_spec(DataType::FLOAT32, Layout::TILE, {1U, G, 32U, 1U}),
        &dev);
}

Tensor upload_live_rows(ttnn::MeshDevice& dev, std::uint32_t m_live) {
    return Tensor::from_vector(
        std::vector<std::uint32_t>{m_live}, dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U}), &dev);
}

Tensor make_buffer_view(const Tensor& base, const TensorSpec& view_spec, std::uint64_t offset = 0U) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    auto config = std::get<tt::tt_metal::distributed::ReplicatedBufferConfig>(buffer.global_config());
    config.size = view_spec.compute_packed_buffer_size_bytes();
    auto local = buffer.device_local_config();
    local.page_size = view_spec.compute_page_size_bytes();
    auto part =
        tt::tt_metal::distributed::MeshBuffer::create(config, local, buffer.device(), buffer.address() + offset);
    return Tensor(ttnn::DeviceStorage(
        base.device_storage(),
        tt::tt_metal::mesh_tensor_from_buffer_with_topology(std::move(*part), view_spec, base.tensor_topology())));
}

std::vector<std::uint16_t> read_bf16_bits(const Tensor& t) {
    const Tensor rm = ttnn::to_layout(t.cpu(), Layout::ROW_MAJOR);
    const auto vals = rm.to_vector<bfloat16>();
    std::vector<std::uint16_t> bits(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bits[i] = std::bit_cast<std::uint16_t>(vals[i]);
    }
    return bits;
}

Tensor make_zero_coded_slots(ttnn::MeshDevice& dev, std::uint32_t S, std::uint32_t K, std::uint32_t N) {
    const std::uint32_t P = (K / 64U) * (N / 32U);
    return Tensor::from_vector(
        std::vector<std::uint32_t>(std::size_t{S} * P * kExpertGateUpPageWords, 0U),
        dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, S, P, kExpertGateUpPageWords}),
        &dev);
}

struct CodedSlots {
    Tensor w_gate;
    Tensor w_up;
    std::vector<std::vector<float>> gate_dec;  // [S][N * K]
    std::vector<std::vector<float>> up_dec;    // [S][N * K]
};

CodedSlots make_coded_slots(
    ttnn::MeshDevice& dev, std::uint32_t S, std::uint32_t K, std::uint32_t N, std::uint64_t seed) {
    const std::uint32_t P = (K / 64U) * (N / 32U);
    const std::size_t slot_bytes = std::size_t{P} * kExpertGateUpPageBytes;
    std::vector<std::uint32_t> gate_all(std::size_t{S} * P * kExpertGateUpPageWords);
    std::vector<std::uint32_t> up_all(std::size_t{S} * P * kExpertGateUpPageWords);
    std::vector<std::vector<float>> gate_dec(S);
    std::vector<std::vector<float>> up_dec(S);
    for (std::uint32_t s = 0; s < S; ++s) {
        const auto gp =
            ttiom::test::devexp::make_coded_pages(static_cast<int>(N), static_cast<int>(K), seed + (2ULL * s));
        const auto up =
            ttiom::test::devexp::make_coded_pages(static_cast<int>(N), static_cast<int>(K), seed + (2ULL * s) + 1ULL);
        REQUIRE(gp.size() == slot_bytes);
        REQUIRE(up.size() == slot_bytes);
        std::memcpy(gate_all.data() + (std::size_t{s} * P * kExpertGateUpPageWords), gp.data(), slot_bytes);
        std::memcpy(up_all.data() + (std::size_t{s} * P * kExpertGateUpPageWords), up.data(), slot_bytes);
        gate_dec[s] = *ttiom::test::devexp::decode_coded(gp, static_cast<int>(N), static_cast<int>(K)).data;
        up_dec[s] = *ttiom::test::devexp::decode_coded(up, static_cast<int>(N), static_cast<int>(K)).data;
    }
    const auto w_spec = dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, S, P, kExpertGateUpPageWords});
    return {
        .w_gate = Tensor::from_vector(gate_all, w_spec, &dev),
        .w_up = Tensor::from_vector(up_all, w_spec, &dev),
        .gate_dec = std::move(gate_dec),
        .up_dec = std::move(up_dec),
    };
}

// Host-side cache of synthetic Qwen4 (K=2048, I=512, S=8) Coded Form pages and decoded FP32 weights;
// device tensors are uploaded per test case so no device Tensor ever outlives MeshDevice at exit.
CodedSlots make_qwen4_slots(ttnn::MeshDevice& dev) {
    constexpr std::uint32_t S = 8U;
    constexpr std::uint32_t K = 2048U;
    constexpr std::uint32_t N = 512U;
    constexpr std::uint32_t P = (K / 64U) * (N / 32U);
    struct HostCache {
        std::vector<std::uint32_t> gate_all;
        std::vector<std::uint32_t> up_all;
        std::vector<std::vector<float>> gate_dec;
        std::vector<std::vector<float>> up_dec;
    };
    static const HostCache cache = []() {
        const std::size_t slot_bytes = std::size_t{P} * kExpertGateUpPageBytes;
        HostCache c;
        c.gate_all.resize(std::size_t{S} * P * kExpertGateUpPageWords);
        c.up_all.resize(std::size_t{S} * P * kExpertGateUpPageWords);
        c.gate_dec.resize(S);
        c.up_dec.resize(S);
        for (std::uint32_t s = 0; s < S; ++s) {
            const auto gp =
                ttiom::test::devexp::make_coded_pages(static_cast<int>(N), static_cast<int>(K), 2026ULL + (2ULL * s));
            const auto up = ttiom::test::devexp::make_coded_pages(
                static_cast<int>(N), static_cast<int>(K), 2026ULL + (2ULL * s) + 1ULL);
            std::memcpy(c.gate_all.data() + (std::size_t{s} * P * kExpertGateUpPageWords), gp.data(), slot_bytes);
            std::memcpy(c.up_all.data() + (std::size_t{s} * P * kExpertGateUpPageWords), up.data(), slot_bytes);
            c.gate_dec[s] = *ttiom::test::devexp::decode_coded(gp, static_cast<int>(N), static_cast<int>(K)).data;
            c.up_dec[s] = *ttiom::test::devexp::decode_coded(up, static_cast<int>(N), static_cast<int>(K)).data;
        }
        return c;
    }();
    const auto w_spec = dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, S, P, kExpertGateUpPageWords});
    return {
        .w_gate = Tensor::from_vector(cache.gate_all, w_spec, &dev),
        .w_up = Tensor::from_vector(cache.up_all, w_spec, &dev),
        .gate_dec = cache.gate_dec,
        .up_dec = cache.up_dec,
    };
}

Tensor upload_bf16_x(ttnn::MeshDevice& dev, std::span<const float> x_rm, std::uint32_t K, std::vector<float>& x_bf16) {
    x_bf16.resize(x_rm.size());
    std::vector<bfloat16> x_b(x_rm.size());
    for (std::size_t i = 0; i < x_rm.size(); ++i) {
        x_b[i] = bfloat16(x_rm[i]);
        x_bf16[i] = static_cast<float>(x_b[i]);
    }
    return Tensor::from_vector(x_b, dram_spec(DataType::BFLOAT16, Layout::TILE, {1U, 1U, 32U, K}), &dev);
}

std::vector<float> bits_to_floats(std::span<const std::uint16_t> bits) {
    std::vector<float> out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        out[i] = static_cast<float>(std::bit_cast<bfloat16>(bits[i]));
    }
    return out;
}

float round_bf16(float v) { return static_cast<float>(bfloat16(v)); }

struct AccuracyStats {
    double pcc = 0.0;
    double rel_l2 = 0.0;
};

AccuracyStats compare_vectors(std::span<const float> got, std::span<const float> ref) {
    REQUIRE(got.size() == ref.size());
    double mean_g = 0.0;
    double mean_r = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        mean_g += static_cast<double>(got[i]);
        mean_r += static_cast<double>(ref[i]);
    }
    mean_g /= static_cast<double>(got.size());
    mean_r /= static_cast<double>(got.size());
    double cov = 0.0;
    double vg = 0.0;
    double vr = 0.0;
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        const double dg = g - mean_g;
        const double dr = r - mean_r;
        cov += dg * dr;
        vg += dg * dg;
        vr += dr * dr;
        const double d = g - r;
        num += d * d;
        den += r * r;
    }
    const double pcc = (vg > 0.0 && vr > 0.0) ? (cov / std::sqrt(vg * vr)) : 1.0;
    const double rl2 = std::sqrt(num / std::max(den, 1e-30));
    return {.pcc = pcc, .rel_l2 = rl2};
}

// Independent FP64 host oracle: decode_coded -> FP64 gate/up -> FP32 SwiGLU * routing weight -> BF16.
std::vector<float> host_fp64_oracle(
    std::span<const float> x_bf16,
    const CodedSlots& slots,
    std::span<const std::uint16_t> idx,
    std::span<const float> weights_g32,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t m_live,
    float swiglu_limit) {
    const auto G = static_cast<std::uint32_t>(idx.size());
    std::vector<float> out(std::size_t{G} * 32U * N, 0.0f);
    for (std::uint32_t g = 0; g < G; ++g) {
        if (idx[g] == kExpertGateUpPad) {
            continue;
        }
        const std::uint32_t s = idx[g];
        const auto& wg = slots.gate_dec[s];
        const auto& wu = slots.up_dec[s];
        for (std::uint32_t r = 0; r < m_live; ++r) {
            const float wf = weights_g32[(std::size_t{g} * 32U) + r];
            if (wf == 0.0f) {
                continue;
            }
            for (std::uint32_t n = 0; n < N; ++n) {
                double gv = 0.0;
                double uv = 0.0;
                const std::size_t w_off = std::size_t{n} * K;
                const std::size_t x_off = std::size_t{r} * K;
                for (std::uint32_t k = 0; k < K; ++k) {
                    const double xv = static_cast<double>(x_bf16[x_off + k]);
                    gv += xv * static_cast<double>(wg[w_off + k]);
                    uv += xv * static_cast<double>(wu[w_off + k]);
                }
                float gf = static_cast<float>(gv);
                float uf = static_cast<float>(uv);
                if (swiglu_limit > 0.0f) {
                    gf = std::min(gf, swiglu_limit);
                    uf = std::clamp(uf, -swiglu_limit, swiglu_limit);
                }
                const float sig = 1.0f / (1.0f + std::exp(-gf));
                const float hv = (gf * sig * uf) * wf;
                out[(((std::size_t{g} * 32U) + r) * N) + n] = round_bf16(hv);
            }
        }
    }
    return out;
}

// Baseline LoFi mxfp4_matmul chain: gate + up (mxfp4_matmul -> FP32) -> SiLU(gate)*up*group_weights -> BF16.
std::vector<float> lofi_mxfp4_chain(
    ttnn::MeshDevice& dev,
    const Tensor& x,
    const CodedSlots& slots,
    const Tensor& idx,
    const Tensor& wgt,
    std::uint32_t G,
    std::uint32_t N) {
    const MemoryConfig dram(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
    Tensor gate32 = ttnn::zeros(ttnn::Shape({1U, G, 32U, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev), dram);
    Tensor up32 = ttnn::zeros(ttnn::Shape({1U, G, 32U, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev), dram);
    Tensor out_h = ttnn::zeros(ttnn::Shape({1U, G, 32U, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), dram);
    mxfp4_matmul(Mxfp4Mode::grouped, x, slots.w_gate, idx, gate32);
    mxfp4_matmul(Mxfp4Mode::grouped, x, slots.w_up, idx, up32);
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    const EltwiseUnaryWithParam gate_acts[] = {{UnaryOpType::SILU}};
    ttnn::multiply(gate32, up32, DataType::FLOAT32, std::nullopt, gate32, {}, gate_acts, {});
    ttnn::multiply(gate32, wgt, DataType::FLOAT32, std::nullopt, gate32);
    ttnn::typecast(gate32, DataType::BFLOAT16, std::nullopt, out_h);
    tt::tt_metal::distributed::Synchronize(dev, std::nullopt);
    return bits_to_floats(read_bf16_bits(out_h));
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_expert_gate_up selects minimal-max-items smallest-area grid for Qwen4 buckets") {
        const auto dev = p150a_device();

        const auto p8 = plan_expert_gate_up(8U, 2048U, 512U, dev);
        CHECK(p8.kt == 64U);
        CHECK(p8.kp == 32U);
        CHECK(p8.nt == 16U);
        CHECK(p8.nso == 2U);
        CHECK(p8.pb > 0U);
        CHECK(p8.kp % p8.pb == 0U);
        CHECK(p8.nb == p8.kp / p8.pb);
        CHECK(p8.a_slots == 4U);
        CHECK(p8.rect_w == 8U);
        CHECK(p8.rect_h == 8U);
        CHECK(p8.total_cores == 64U);
        CHECK(p8.cb_bytes <= dev.l1_available_bytes);

        const auto p16 = plan_expert_gate_up(16U, 2048U, 512U, dev);
        CHECK((256U + p16.total_cores - 1U) / p16.total_cores == 3U);
        CHECK(p16.total_cores == 88U);
        CHECK(p16.a_slots == 4U);
        CHECK(p16.cb_bytes <= dev.l1_available_bytes);

        for (const std::uint32_t g : {32U, 64U, 128U}) {
            const auto p = plan_expert_gate_up(g, 2048U, 512U, dev);
            const std::uint32_t total = g * 16U;
            const std::uint32_t min_per_core = (total + 109U) / 110U;
            CHECK((total + p.total_cores - 1U) / p.total_cores == min_per_core);
            CHECK(p.total_cores == 110U);
            CHECK(p.a_slots == 4U);
            CHECK(p.cb_bytes <= dev.l1_available_bytes);
        }
    }

    TEST_CASE("plan_expert_gate_up handles non-multiple-of-32 KT and small grids") {
        const auto dev = p150a_device();

        const auto p64 = plan_expert_gate_up(8U, 64U, 32U, dev);
        CHECK(p64.kt == 2U);
        CHECK(p64.kp == 1U);
        CHECK(p64.nt == 1U);
        CHECK(p64.nso == 1U);
        CHECK(p64.pb == 1U);
        CHECK(p64.nb == 1U);
        CHECK(p64.total_cores == 8U);
        CHECK(p64.rect_w == 4U);
        CHECK(p64.rect_h == 2U);

        const auto p192 = plan_expert_gate_up(8U, 192U, 64U, dev);
        CHECK(p192.kt == 6U);
        CHECK(p192.kp == 3U);
        CHECK(p192.nso == 1U);
        CHECK(p192.kp % p192.pb == 0U);
        CHECK(p192.nb * p192.pb == p192.kp);

        const auto p1280 = plan_expert_gate_up(16U, 1280U, 128U, dev);
        CHECK(p1280.kt == 40U);
        CHECK(p1280.kp == 20U);
        CHECK(p1280.nso == 2U);
        CHECK(p1280.kp % p1280.pb == 0U);
        CHECK(p1280.a_slots == 4U);

        auto tight = dev;
        tight.l1_available_bytes = 600ULL << 10;
        const auto pt = plan_expert_gate_up(8U, 2048U, 512U, tight);
        CHECK(pt.a_slots >= 1U);
        CHECK(pt.a_slots < 4U);
        CHECK(pt.cb_bytes <= tight.l1_available_bytes);
    }

    TEST_CASE("plan_expert_gate_up rejects invalid configs, shapes, and L1 overflow") {
        const auto dev = p150a_device();

        CHECK_THROWS_AS(plan_expert_gate_up(0U, 2048U, 512U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_expert_gate_up(4U, 2048U, 512U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_expert_gate_up(24U, 2048U, 512U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_expert_gate_up(256U, 2048U, 512U, dev), std::invalid_argument);

        CHECK_THROWS_AS(plan_expert_gate_up(8U, 0U, 512U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_expert_gate_up(8U, 32U, 512U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_expert_gate_up(8U, 96U, 512U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_expert_gate_up(8U, 2048U, 0U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_expert_gate_up(8U, 2048U, 16U, dev), std::invalid_argument);

        CHECK_THROWS_AS(
            plan_expert_gate_up(8U, 2048U, 512U, dev, ExpertGateUpConfig{.swiglu_limit = -1.0f}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            plan_expert_gate_up(
                8U, 2048U, 512U, dev, ExpertGateUpConfig{.swiglu_limit = std::numeric_limits<float>::quiet_NaN()}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            plan_expert_gate_up(
                8U, 2048U, 512U, dev, ExpertGateUpConfig{.swiglu_limit = std::numeric_limits<float>::infinity()}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            plan_expert_gate_up(8U, 2048U, 512U, dev, ExpertGateUpConfig{.m_live = 0U}), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_expert_gate_up(8U, 2048U, 512U, dev, ExpertGateUpConfig{.m_live = 33U}), std::invalid_argument);

        auto bad_dev = dev;
        bad_dev.banks = 0U;
        CHECK_THROWS_AS(plan_expert_gate_up(8U, 2048U, 512U, bad_dev), std::invalid_argument);
        bad_dev = dev;
        bad_dev.grid_x = 0U;
        CHECK_THROWS_AS(plan_expert_gate_up(8U, 2048U, 512U, bad_dev), std::invalid_argument);
        bad_dev = dev;
        bad_dev.l1_available_bytes = 1024U;
        CHECK_THROWS_AS(plan_expert_gate_up(8U, 2048U, 512U, bad_dev), std::invalid_argument);
    }

    TEST_CASE("expert_gate_up_item_range partitions items contiguously and evenly") {
        for (const std::uint32_t cores : {1U, 8U, 64U, 88U, 110U}) {
            for (const std::uint32_t total : {0U, 1U, 7U, 64U, 128U, 256U, 512U, 2048U}) {
                std::uint32_t cursor = 0U;
                std::uint32_t min_c = std::numeric_limits<std::uint32_t>::max();
                std::uint32_t max_c = 0U;
                for (std::uint32_t c = 0U; c < cores; ++c) {
                    const auto r = expert_gate_up_item_range(total, cores, c);
                    CHECK(r.start == cursor);
                    cursor += r.count;
                    min_c = std::min(min_c, r.count);
                    max_c = std::max(max_c, r.count);
                }
                CHECK(cursor == total);
                CHECK(max_c - min_c <= 1U);
            }
        }
        const auto oob = expert_gate_up_item_range(128U, 64U, 64U);
        CHECK(oob.count == 0U);
        const auto zero_cores = expert_gate_up_item_range(128U, 0U, 0U);
        CHECK(zero_cores.count == 0U);
    }

}  // TEST_SUITE("host")

TEST_SUITE("device") {
    // Must run FIRST in the device suite to test a partial-slot first call on fresh L1 (detects stale-L1 barrier bugs).
    TEST_CASE("expert_gate_up fresh-L1 partial-slot first call, trace replay, program-cache hit, and zero-alloc") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t G = 8U;
        constexpr std::uint32_t K = 2048U;
        constexpr std::uint32_t N = 512U;

        const auto slots = make_qwen4_slots(dev);
        std::mt19937 gen(9001U);
        std::normal_distribution<float> xdist(0.0f, 0.35f);
        std::vector<float> x_rm(32U * K, 0.0f);
        for (std::uint32_t r = 0; r < 4U; ++r) {
            for (std::uint32_t k = 0; k < K; ++k) {
                x_rm[(r * K) + k] = xdist(gen);
            }
        }
        std::vector<float> x_bf16;
        const Tensor x_dram = upload_bf16_x(dev, x_rm, K, x_bf16);
        const DenseStreamDeviceInfo dev_info = dense_stream_device_info(dev);
        const Tensor x_l1 =
            ttnn::to_memory_config(x_dram, gr_up_mix_output_l1_memory_config(dev_info, DataType::BFLOAT16));
        const Tensor x_l1_alt =
            ttnn::to_memory_config(x_dram, gr_up_mix_output_l1_memory_config(dev_info, DataType::BFLOAT16));
        REQUIRE(x_l1.buffer()->address() != x_l1_alt.buffer()->address());

        // Partial-slot idx: only 2 active groups out of 8 (32 items across 64 cores -> 32 idle cores on fresh L1!).
        const std::vector<std::uint16_t> idx_partial = {
            kExpertGateUpPad,
            3U,
            kExpertGateUpPad,
            kExpertGateUpPad,
            6U,
            kExpertGateUpPad,
            kExpertGateUpPad,
            kExpertGateUpPad};
        const std::vector<std::uint16_t> idx_mixed = {0U, kExpertGateUpPad, 5U, 2U, 7U, kExpertGateUpPad, 1U, 4U};
        const std::vector<std::uint16_t> idx_all_pad(G, kExpertGateUpPad);

        std::vector<float> w_partial(std::size_t{G} * 32U, 0.0f);
        std::vector<float> w_mixed(std::size_t{G} * 32U, 0.0f);
        for (std::uint32_t g = 0; g < G; ++g) {
            for (std::uint32_t r = 0; r < 4U; ++r) {
                w_partial[(std::size_t{g} * 32U) + r] =
                    (idx_partial[g] == kExpertGateUpPad) ? 0.0f : (0.18f + 0.04f * static_cast<float>(r + g));
                w_mixed[(std::size_t{g} * 32U) + r] =
                    (idx_mixed[g] == kExpertGateUpPad) ? 0.0f : (0.12f + 0.03f * static_cast<float>(r + (g % 3U)));
            }
        }

        const Tensor idx_partial_dev = upload_idx(dev, idx_partial);
        const Tensor idx_mixed_dev = upload_idx(dev, idx_mixed);
        const Tensor idx_pad_dev = upload_idx(dev, idx_all_pad);
        const Tensor wgt_partial_dev = upload_group_weights(dev, w_partial, G);
        const Tensor wgt_mixed_dev = upload_group_weights(dev, w_mixed, G);
        const Tensor live_1 = upload_live_rows(dev, 1U);
        const Tensor live_2 = upload_live_rows(dev, 2U);
        const Tensor live_4 = upload_live_rows(dev, 4U);

        // 1. Fresh-L1 partial-slot first call (M_live=1) on Direct16c L1 x.
        Tensor out_first = make_filled_bf16(dev, G, N, -9.0f);
        expert_gate_up(x_l1, slots.w_gate, slots.w_up, idx_partial_dev, wgt_partial_dev, out_first, {}, live_1);
        tt::tt_metal::distributed::Synchronize(dev, std::nullopt);
        {
            const auto bits = read_bf16_bits(out_first);
            const auto got = bits_to_floats(bits);
            const auto ref = host_fp64_oracle(x_bf16, slots, idx_partial, w_partial, K, N, 1U, 0.0f);
            const auto stats = compare_vectors(got, ref);
            MESSAGE("fresh-L1 partial-slot first call: PCC=", stats.pcc, " rel_l2=", stats.rel_l2);
            CHECK(stats.pcc >= 0.9999);
            for (std::uint32_t g = 0; g < G; ++g) {
                for (std::uint32_t r = 0; r < 32U; ++r) {
                    if (idx_partial[g] == kExpertGateUpPad || r >= 1U) {
                        for (std::uint32_t n = 0; n < N; ++n) {
                            REQUIRE(bits[(((std::size_t{g} * 32U) + r) * N) + n] == 0x0000U);
                        }
                    }
                }
            }
        }

        // 2. Program-cache hit check across distinct buffer addresses & table values + zero allocation.
        const std::size_t cache_after_first = dev.num_program_cache_entries();
        Tensor tr_idx = upload_idx(dev, idx_partial);
        Tensor tr_wgt = upload_group_weights(dev, w_partial, G);
        Tensor tr_live = upload_live_rows(dev, 1U);
        Tensor tr_out = make_filled_bf16(dev, G, N, -4.0f);
        REQUIRE(tr_idx.buffer()->address() != idx_partial_dev.buffer()->address());
        REQUIRE(tr_wgt.buffer()->address() != wgt_partial_dev.buffer()->address());
        REQUIRE(tr_live.buffer()->address() != live_1.buffer()->address());
        REQUIRE(tr_out.buffer()->address() != out_first.buffer()->address());

        ttiom::test::dense::expect_no_allocation(
            dev, [&]() { expert_gate_up(x_l1_alt, slots.w_gate, slots.w_up, tr_idx, tr_wgt, tr_out, {}, tr_live); });
        ttiom::test::dense::expect_no_allocation(dev, [&]() {
            expert_gate_up(x_l1_alt, slots.w_gate, slots.w_up, idx_mixed_dev, wgt_mixed_dev, tr_out, {}, live_4);
        });
        const auto peak = ttiom::test::dense::graph_peak(dev, [&]() {
            expert_gate_up(x_l1_alt, slots.w_gate, slots.w_up, idx_mixed_dev, wgt_mixed_dev, tr_out, {}, live_4);
        });
        CHECK(peak.buffer_allocations == 0);
        CHECK(dev.num_program_cache_entries() == cache_after_first);

        // 3. Trace capture + replay with mutated idx, group_weights, and live_rows_table (1 -> 4 -> 2 -> all-pad).
        Tensor eager_out = make_filled_bf16(dev, G, N, -3.0f);
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        expert_gate_up(x_l1, slots.w_gate, slots.w_up, tr_idx, tr_wgt, tr_out, {}, tr_live);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

        struct ReplayStep {
            const Tensor* idx_src;
            const Tensor* wgt_src;
            const Tensor* live_src;
            std::uint32_t m_live;
        };
        const std::array<ReplayStep, 4> steps = {{
            {&idx_partial_dev, &wgt_partial_dev, &live_1, 1U},
            {&idx_mixed_dev, &wgt_mixed_dev, &live_4, 4U},
            {&idx_mixed_dev, &wgt_mixed_dev, &live_2, 2U},
            {&idx_pad_dev, &wgt_mixed_dev, &live_1, 1U},
        }};
        for (const ReplayStep& st : steps) {
            ttnn::copy(*st.idx_src, tr_idx);
            ttnn::copy(*st.wgt_src, tr_wgt);
            ttnn::copy(*st.live_src, tr_live);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            ttiom::test::dense::expect_no_allocation(
                dev, [&]() { ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true); });

            expert_gate_up(
                x_l1,
                slots.w_gate,
                slots.w_up,
                *st.idx_src,
                *st.wgt_src,
                eager_out,
                ExpertGateUpConfig{.swiglu_limit = 0.0f, .m_live = st.m_live});
            tt::tt_metal::distributed::Synchronize(dev, std::nullopt);

            const auto traced_bits = read_bf16_bits(tr_out);
            const auto eager_bits = read_bf16_bits(eager_out);
            CHECK(std::memcmp(traced_bits.data(), eager_bits.data(), traced_bits.size() * sizeof(std::uint16_t)) == 0);
        }
        ttnn::operations::trace::release_trace(&dev, tid);
    }

    TEST_CASE(
        "expert_gate_up Qwen4 M_live 1/2/4 and all-live (32) beat LoFi mxfp4_matmul and match Direct16c L1 bitwise") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t G = 8U;
        constexpr std::uint32_t K = 2048U;
        constexpr std::uint32_t N = 512U;

        const auto slots = make_qwen4_slots(dev);
        std::mt19937 gen(4242U);
        std::normal_distribution<float> xdist(0.0f, 0.35f);
        std::vector<float> x_rm(32U * K);
        for (float& v : x_rm) {
            v = xdist(gen);
        }
        std::vector<float> x_bf16;
        const Tensor x_dram = upload_bf16_x(dev, x_rm, K, x_bf16);
        const DenseStreamDeviceInfo dev_info = dense_stream_device_info(dev);
        const Tensor x_l1 =
            ttnn::to_memory_config(x_dram, gr_up_mix_output_l1_memory_config(dev_info, DataType::BFLOAT16));

        const std::vector<std::uint16_t> idx_vals = {0U, 1U, kExpertGateUpPad, 3U, 4U, 5U, 6U, 7U};
        const Tensor idx = upload_idx(dev, idx_vals);

        for (const std::uint32_t m_live : {1U, 2U, 4U, 32U}) {
            std::vector<float> wgts(std::size_t{G} * 32U, 0.0f);
            for (std::uint32_t g = 0; g < G; ++g) {
                if (idx_vals[g] == kExpertGateUpPad) {
                    continue;
                }
                for (std::uint32_t r = 0; r < m_live; ++r) {
                    wgts[(std::size_t{g} * 32U) + r] =
                        ((g + r) % 5U == 0U) ? 0.0f : (0.10f + 0.03f * static_cast<float>((g + r) % 7U));
                }
            }
            const Tensor wgt = upload_group_weights(dev, wgts, G);
            Tensor out_dram = make_filled_bf16(dev, G, N, -5.0f);
            Tensor out_l1 = make_filled_bf16(dev, G, N, -6.0f);

            if (m_live == 32U) {
                // Default all-live path (live_rows_table omitted -> chunked cb_a fallback for m_live=32).
                expert_gate_up(x_dram, slots.w_gate, slots.w_up, idx, wgt, out_dram);
                expert_gate_up(x_l1, slots.w_gate, slots.w_up, idx, wgt, out_l1);
            } else {
                const Tensor live = upload_live_rows(dev, m_live);
                expert_gate_up(x_dram, slots.w_gate, slots.w_up, idx, wgt, out_dram, {}, live);
                expert_gate_up(x_l1, slots.w_gate, slots.w_up, idx, wgt, out_l1, {}, live);
            }
            tt::tt_metal::distributed::Synchronize(dev, std::nullopt);

            const auto bits_dram = read_bf16_bits(out_dram);
            const auto bits_l1 = read_bf16_bits(out_l1);
            CHECK(std::memcmp(bits_dram.data(), bits_l1.data(), bits_dram.size() * sizeof(std::uint16_t)) == 0);

            for (std::uint32_t g = 0; g < G; ++g) {
                const bool is_pad = (idx_vals[g] == kExpertGateUpPad);
                for (std::uint32_t r = 0; r < 32U; ++r) {
                    if (is_pad || r >= m_live || wgts[(std::size_t{g} * 32U) + r] == 0.0f) {
                        for (std::uint32_t n = 0; n < N; ++n) {
                            REQUIRE(bits_dram[(((std::size_t{g} * 32U) + r) * N) + n] == 0x0000U);
                        }
                    }
                }
            }

            const auto got = bits_to_floats(bits_dram);
            const auto ref = host_fp64_oracle(x_bf16, slots, idx_vals, wgts, K, N, m_live, 0.0f);
            const auto stats = compare_vectors(got, ref);

            // Compare against today's LoFi mxfp4_matmul chain on the exact same Coded Form slots.
            const auto lofi_got = lofi_mxfp4_chain(dev, x_dram, slots, idx, wgt, G, N);
            const auto lofi_stats = compare_vectors(lofi_got, ref);
            MESSAGE(
                "Qwen4 M_live=",
                m_live,
                ": HiFi2 PCC=",
                stats.pcc,
                " rel_l2=",
                stats.rel_l2,
                " vs LoFi mxfp4_matmul rel_l2=",
                lofi_stats.rel_l2);
            CHECK(stats.pcc >= 0.9999);
            CHECK(stats.rel_l2 <= lofi_stats.rel_l2);
        }
    }

    TEST_CASE("expert_gate_up covers all compact buckets G in {8, 16, 32, 64, 128} at Qwen4 shape") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 2048U;
        constexpr std::uint32_t N = 512U;
        constexpr std::uint32_t S = 8U;

        const auto slots = make_qwen4_slots(dev);
        std::mt19937 gen(7777U);
        std::normal_distribution<float> xdist(0.0f, 0.35f);
        std::vector<float> x_rm(32U * K, 0.0f);
        for (std::uint32_t r = 0; r < 2U; ++r) {
            for (std::uint32_t k = 0; k < K; ++k) {
                x_rm[(r * K) + k] = xdist(gen);
            }
        }
        // Inject NaN in inactive rows 2..31 to prove M_live=2 never touches inactive rows.
        for (std::uint32_t r = 2U; r < 32U; ++r) {
            for (std::uint32_t k = 0; k < K; ++k) {
                x_rm[(r * K) + k] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        std::vector<float> x_bf16;
        const Tensor x_dram = upload_bf16_x(dev, x_rm, K, x_bf16);
        const DenseStreamDeviceInfo dev_info = dense_stream_device_info(dev);
        const Tensor x_l1 =
            ttnn::to_memory_config(x_dram, gr_up_mix_output_l1_memory_config(dev_info, DataType::BFLOAT16));
        const Tensor live_2 = upload_live_rows(dev, 2U);

        // Precompute FP64 gate/up once for the S=8 slots x 2 live rows so all 5 G buckets verify in milliseconds!
        std::vector<std::vector<float>> slot_gate(S, std::vector<float>(2U * N, 0.0f));
        std::vector<std::vector<float>> slot_up(S, std::vector<float>(2U * N, 0.0f));
        for (std::uint32_t s = 0; s < S; ++s) {
            const auto& wg = slots.gate_dec[s];
            const auto& wu = slots.up_dec[s];
            for (std::uint32_t r = 0; r < 2U; ++r) {
                for (std::uint32_t n = 0; n < N; ++n) {
                    double gv = 0.0;
                    double uv = 0.0;
                    const std::size_t w_off = std::size_t{n} * K;
                    const std::size_t x_off = std::size_t{r} * K;
                    for (std::uint32_t k = 0; k < K; ++k) {
                        const double xv = static_cast<double>(x_bf16[x_off + k]);
                        gv += xv * static_cast<double>(wg[w_off + k]);
                        uv += xv * static_cast<double>(wu[w_off + k]);
                    }
                    slot_gate[s][(r * N) + n] = static_cast<float>(gv);
                    slot_up[s][(r * N) + n] = static_cast<float>(uv);
                }
            }
        }

        for (const std::uint32_t G : {8U, 16U, 32U, 64U, 128U}) {
            std::vector<std::uint16_t> idx_vals(G);
            std::vector<float> wgts(std::size_t{G} * 32U, 0.0f);
            for (std::uint32_t g = 0; g < G; ++g) {
                if (g % 5U == 2U) {
                    idx_vals[g] = kExpertGateUpPad;
                } else {
                    idx_vals[g] = static_cast<std::uint16_t>((g * 3U) % S);
                    wgts[(std::size_t{g} * 32U) + 0U] = 0.15f + 0.01f * static_cast<float>(g % 9U);
                    wgts[(std::size_t{g} * 32U) + 1U] = 0.20f + 0.02f * static_cast<float>(g % 7U);
                }
            }
            const Tensor idx = upload_idx(dev, idx_vals);
            const Tensor wgt = upload_group_weights(dev, wgts, G);
            Tensor out_h = make_filled_bf16(dev, G, N, -2.0f);

            expert_gate_up(x_l1, slots.w_gate, slots.w_up, idx, wgt, out_h, {}, live_2);
            tt::tt_metal::distributed::Synchronize(dev, std::nullopt);

            const auto bits = read_bf16_bits(out_h);
            std::vector<float> ref(std::size_t{G} * 32U * N, 0.0f);
            for (std::uint32_t g = 0; g < G; ++g) {
                const bool is_pad = (idx_vals[g] == kExpertGateUpPad);
                for (std::uint32_t r = 0; r < 32U; ++r) {
                    if (is_pad || r >= 2U) {
                        for (std::uint32_t n = 0; n < N; ++n) {
                            REQUIRE(bits[(((std::size_t{g} * 32U) + r) * N) + n] == 0x0000U);
                        }
                        continue;
                    }
                    const std::uint32_t s = idx_vals[g];
                    const float wf = wgts[(std::size_t{g} * 32U) + r];
                    for (std::uint32_t n = 0; n < N; ++n) {
                        const float gf = slot_gate[s][(r * N) + n];
                        const float uf = slot_up[s][(r * N) + n];
                        const float sig = 1.0f / (1.0f + std::exp(-gf));
                        ref[(((std::size_t{g} * 32U) + r) * N) + n] = round_bf16((gf * sig * uf) * wf);
                    }
                }
            }
            const auto got = bits_to_floats(bits);
            const auto stats = compare_vectors(got, ref);
            MESSAGE("Bucket G=", G, " (M_live=2, L1 x): PCC=", stats.pcc, " rel_l2=", stats.rel_l2);
            CHECK(stats.pcc >= 0.9999);
            CHECK(stats.rel_l2 <= 0.005);
        }
    }

    TEST_CASE("expert_gate_up validation rejects bad shapes, dtypes, layouts, memory, and aliasing") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t G = 8U;
        constexpr std::uint32_t S = 4U;
        constexpr std::uint32_t K = 128U;
        constexpr std::uint32_t N = 64U;

        const Tensor x = Tensor::from_vector(
            std::vector<bfloat16>(32U * K, bfloat16(0.0f)),
            dram_spec(DataType::BFLOAT16, Layout::TILE, {1U, 1U, 32U, K}),
            &dev);
        const Tensor w_gate = make_zero_coded_slots(dev, S, K, N);
        const Tensor w_up = make_zero_coded_slots(dev, S, K, N);
        const std::vector<std::uint16_t> pad_idx(G, kExpertGateUpPad);
        const Tensor idx = upload_idx(dev, pad_idx);
        const Tensor wgt = upload_group_weights(dev, std::vector<float>(std::size_t{G} * 32U, 1.0f), G);
        const Tensor out_h = make_filled_bf16(dev, G, N, 1.0f);
        const Tensor live = upload_live_rows(dev, 1U);

        const Tensor x_host = Tensor::from_vector(
            std::vector<bfloat16>(32U * K, bfloat16(0.0f)),
            dram_spec(DataType::BFLOAT16, Layout::TILE, {1U, 1U, 32U, K}));
        CHECK_THROWS_AS(expert_gate_up(x_host, w_gate, w_up, idx, wgt, out_h), std::invalid_argument);

        const Tensor x_fp32 = Tensor::from_vector(
            std::vector<float>(32U * K, 0.0f), dram_spec(DataType::FLOAT32, Layout::TILE, {1U, 1U, 32U, K}), &dev);
        CHECK_THROWS_AS(expert_gate_up(x_fp32, w_gate, w_up, idx, wgt, out_h), std::invalid_argument);
        const Tensor x_rm = Tensor::from_vector(
            std::vector<bfloat16>(32U * K, bfloat16(0.0f)),
            dram_spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1U, 1U, 32U, K}),
            &dev);
        CHECK_THROWS_AS(expert_gate_up(x_rm, w_gate, w_up, idx, wgt, out_h), std::invalid_argument);

        const Tensor x_k32 = Tensor::from_vector(
            std::vector<bfloat16>(32U * 32U, bfloat16(0.0f)),
            dram_spec(DataType::BFLOAT16, Layout::TILE, {1U, 1U, 32U, 32U}),
            &dev);
        CHECK_THROWS_AS(expert_gate_up(x_k32, w_gate, w_up, idx, wgt, out_h), std::invalid_argument);

        const Tensor w_bad_w = Tensor::from_vector(
            std::vector<std::uint32_t>(std::size_t{S} * 4U * 144U, 0U),
            dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, S, 4U, 144U}),
            &dev);
        CHECK_THROWS_AS(expert_gate_up(x, w_bad_w, w_up, idx, wgt, out_h), std::invalid_argument);
        CHECK_THROWS_AS(expert_gate_up(x, w_gate, w_bad_w, idx, wgt, out_h), std::invalid_argument);

        const Tensor w_up_s2 = make_zero_coded_slots(dev, 2U, K, N);
        CHECK_THROWS_AS(expert_gate_up(x, w_gate, w_up_s2, idx, wgt, out_h), std::invalid_argument);

        const Tensor idx_u32 = Tensor::from_vector(
            std::vector<std::uint32_t>(G, 0U), dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, G}), &dev);
        CHECK_THROWS_AS(expert_gate_up(x, w_gate, w_up, idx_u32, wgt, out_h), std::invalid_argument);
        const Tensor idx_g4 = upload_idx(dev, std::vector<std::uint16_t>(4U, kExpertGateUpPad));
        CHECK_THROWS_AS(expert_gate_up(x, w_gate, w_up, idx_g4, wgt, out_h), std::invalid_argument);

        const Tensor wgt_bf16 = Tensor::from_vector(
            std::vector<bfloat16>(std::size_t{G} * 32U, bfloat16(1.0f)),
            dram_spec(DataType::BFLOAT16, Layout::TILE, {1U, G, 32U, 1U}),
            &dev);
        CHECK_THROWS_AS(expert_gate_up(x, w_gate, w_up, idx, wgt_bf16, out_h), std::invalid_argument);
        const Tensor wgt_g16 = upload_group_weights(dev, std::vector<float>(16U * 32U, 1.0f), 16U);
        CHECK_THROWS_AS(expert_gate_up(x, w_gate, w_up, idx, wgt_g16, out_h), std::invalid_argument);

        const Tensor out_fp32 = Tensor::from_vector(
            std::vector<float>(std::size_t{G} * 32U * N, 0.0f),
            dram_spec(DataType::FLOAT32, Layout::TILE, {1U, G, 32U, N}),
            &dev);
        CHECK_THROWS_AS(expert_gate_up(x, w_gate, w_up, idx, wgt, out_fp32), std::invalid_argument);

        // Invalid memory configs: L1 out_h, L1 interleaved x, malformed x L1 shard specs.
        const MemoryConfig l1_interleaved(TensorMemoryLayout::INTERLEAVED, BufferType::L1);
        const Tensor out_l1 = Tensor::from_vector(
            std::vector<bfloat16>(std::size_t{G} * 32U * N, bfloat16(0.0f)),
            TensorSpec(
                ttnn::Shape({1U, G, 32U, N}),
                TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), l1_interleaved)),
            &dev);
        CHECK_THROWS_WITH_AS(
            expert_gate_up(x, w_gate, w_up, idx, wgt, out_l1), doctest::Contains("out_h"), std::invalid_argument);

        const Tensor x_l1_interleaved = Tensor::from_vector(
            std::vector<bfloat16>(32U * K, bfloat16(0.0f)),
            TensorSpec(
                ttnn::Shape({1U, 1U, 32U, K}),
                TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), l1_interleaved)),
            &dev);
        CHECK_THROWS_WITH_AS(
            expert_gate_up(x_l1_interleaved, w_gate, w_up, idx, wgt, out_h),
            doctest::Contains("WIDTH_SHARDED"),
            std::invalid_argument);

        const MemoryConfig x_bad_shard_width(
            TensorMemoryLayout::WIDTH_SHARDED,
            BufferType::L1,
            tt::tt_metal::ShardSpec(
                tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {1, 0})),
                {32U, 96U},
                tt::tt_metal::ShardOrientation::ROW_MAJOR));
        const Tensor x_bad_shard = ttnn::create_device_tensor(
            TensorSpec(
                ttnn::Shape({1U, 1U, 32U, K}),
                TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), x_bad_shard_width)),
            &dev);
        CHECK_THROWS_WITH_AS(
            expert_gate_up(x_bad_shard, w_gate, w_up, idx, wgt, out_h),
            doctest::Contains("shard width"),
            std::invalid_argument);

        const MemoryConfig x_bad_shard_cores_cfg(
            TensorMemoryLayout::WIDTH_SHARDED,
            BufferType::L1,
            tt::tt_metal::ShardSpec(
                tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {2, 0})),
                {32U, 64U},
                tt::tt_metal::ShardOrientation::ROW_MAJOR));
        const Tensor x_bad_cores = ttnn::create_device_tensor(
            TensorSpec(
                ttnn::Shape({1U, 1U, 32U, K}),
                TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), x_bad_shard_cores_cfg)),
            &dev);
        CHECK_THROWS_WITH_AS(
            expert_gate_up(x_bad_cores, w_gate, w_up, idx, wgt, out_h),
            doctest::Contains("shard core count"),
            std::invalid_argument);

        // Output aliasing with valid [1, G, 32, N] BFLOAT16 TILE views overlapping each input buffer.
        const TensorSpec out_alias_spec = dram_spec(DataType::BFLOAT16, Layout::TILE, {1U, G, 32U, N});
        CHECK_THROWS_WITH_AS(
            expert_gate_up(x, w_gate, w_up, idx, wgt, make_buffer_view(x, out_alias_spec)),
            doctest::Contains("alias"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            expert_gate_up(x, w_gate, w_up, idx, wgt, make_buffer_view(w_gate, out_alias_spec)),
            doctest::Contains("alias"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            expert_gate_up(x, w_gate, w_up, idx, wgt, make_buffer_view(w_up, out_alias_spec)),
            doctest::Contains("alias"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            expert_gate_up(x, w_gate, w_up, idx, wgt, make_buffer_view(idx, out_alias_spec)),
            doctest::Contains("alias"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            expert_gate_up(x, w_gate, w_up, idx, wgt, make_buffer_view(wgt, out_alias_spec)),
            doctest::Contains("alias"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            expert_gate_up(x, w_gate, w_up, idx, wgt, make_buffer_view(live, out_alias_spec), {}, live),
            doctest::Contains("alias"),
            std::invalid_argument);

        // Deallocated device tensor rejected instead of null-dereferencing buffer().
        Tensor out_dealloc = make_filled_bf16(dev, G, N, 0.0f);
        out_dealloc.deallocate(/*force=*/true);
        CHECK_THROWS_AS(expert_gate_up(x, w_gate, w_up, idx, wgt, out_dealloc), std::invalid_argument);
        Tensor live_dealloc = upload_live_rows(dev, 1U);
        live_dealloc.deallocate(/*force=*/true);
        CHECK_THROWS_AS(expert_gate_up(x, w_gate, w_up, idx, wgt, out_h, {}, live_dealloc), std::invalid_argument);

        const Tensor live_u16 = Tensor::from_vector(
            std::vector<std::uint16_t>{1U}, dram_spec(DataType::UINT16, Layout::ROW_MAJOR, {1U, 1U, 1U, 1U}), &dev);
        CHECK_THROWS_AS(expert_gate_up(x, w_gate, w_up, idx, wgt, out_h, {}, live_u16), std::invalid_argument);
        const Tensor live_v2 = Tensor::from_vector(
            std::vector<std::uint32_t>{1U, 2U}, dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, 2U}), &dev);
        CHECK_THROWS_AS(expert_gate_up(x, w_gate, w_up, idx, wgt, out_h, {}, live_v2), std::invalid_argument);

        CHECK_THROWS_AS(
            expert_gate_up(x, w_gate, w_up, idx, wgt, out_h, ExpertGateUpConfig{.swiglu_limit = -0.5f}, live),
            std::invalid_argument);
        CHECK_THROWS_AS(
            expert_gate_up(x, w_gate, w_up, idx, wgt, out_h, ExpertGateUpConfig{.m_live = 0U}), std::invalid_argument);
    }

    TEST_CASE("expert_gate_up all_pad writes exact canonical +0.0 BF16") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t G = 8U;
        constexpr std::uint32_t S = 2U;
        constexpr std::uint32_t K = 128U;
        constexpr std::uint32_t N = 64U;

        const Tensor x = Tensor::from_vector(
            std::vector<bfloat16>(32U * K, bfloat16(1.5f)),
            dram_spec(DataType::BFLOAT16, Layout::TILE, {1U, 1U, 32U, K}),
            &dev);
        const Tensor w_gate = make_zero_coded_slots(dev, S, K, N);
        const Tensor w_up = make_zero_coded_slots(dev, S, K, N);
        const std::vector<std::uint16_t> pad_idx(G, kExpertGateUpPad);
        const Tensor idx = upload_idx(dev, pad_idx);
        const Tensor wgt = upload_group_weights(dev, std::vector<float>(std::size_t{G} * 32U, 0.75f), G);
        const Tensor out_h = make_filled_bf16(dev, G, N, -3.5f);
        const Tensor live = upload_live_rows(dev, 1U);

        expert_gate_up(x, w_gate, w_up, idx, wgt, out_h, {}, live);
        tt::tt_metal::distributed::Synchronize(dev, std::nullopt);

        const auto bits = read_bf16_bits(out_h);
        REQUIRE(bits.size() == std::size_t{G} * 32U * N);
        for (std::size_t i = 0; i < bits.size(); ++i) {
            REQUIRE_MESSAGE(bits[i] == 0x0000U, "non-zero BF16 bits at index ", i, ": ", bits[i]);
        }
    }

    TEST_CASE("expert_gate_up m1 non-multiple-of-32 KT and Qwen4 shape match FP64 oracle") {
        auto& dev = ttiom::test::dense::device();

        struct CaseSpec {
            std::uint32_t G;
            std::uint32_t S;
            std::uint32_t K;
            std::uint32_t N;
            std::uint64_t seed;
        };
        const CaseSpec cases[] = {
            {8U, 4U, 192U, 64U, 101ULL},    // KT=6 (partial S^T, batch 4+2 in D2)
            {8U, 8U, 2048U, 512U, 202ULL},  // Qwen4 shape (KT=64, KP=32, NSO=2, 8x8 grid)
        };

        for (const CaseSpec& cs : cases) {
            const auto slots = make_coded_slots(dev, cs.S, cs.K, cs.N, cs.seed);
            std::mt19937 gen(static_cast<std::uint32_t>(cs.seed + 77U));
            std::normal_distribution<float> xdist(0.0f, 0.5f);
            std::vector<float> x_rm(32U * cs.K, 0.0f);
            for (std::uint32_t k = 0; k < cs.K; ++k) {
                x_rm[k] = xdist(gen);
            }
            std::vector<float> x_bf16;
            const Tensor x = upload_bf16_x(dev, x_rm, cs.K, x_bf16);

            std::vector<std::uint16_t> idx_vals(cs.G);
            for (std::uint32_t g = 0; g < cs.G; ++g) {
                idx_vals[g] = static_cast<std::uint16_t>(g % cs.S);
            }
            const Tensor idx = upload_idx(dev, idx_vals);

            std::vector<float> wgts(std::size_t{cs.G} * 32U, 0.0f);
            for (std::uint32_t g = 0; g < cs.G; ++g) {
                wgts[std::size_t{g} * 32U] = 0.08f + (0.04f * static_cast<float>(g));
            }
            const Tensor wgt = upload_group_weights(dev, wgts, cs.G);
            const Tensor out_h = make_filled_bf16(dev, cs.G, cs.N, -7.0f);
            const Tensor live = upload_live_rows(dev, 1U);

            expert_gate_up(x, slots.w_gate, slots.w_up, idx, wgt, out_h, {}, live);
            tt::tt_metal::distributed::Synchronize(dev, std::nullopt);

            const auto bits = read_bf16_bits(out_h);
            const auto got = bits_to_floats(bits);
            const auto ref = host_fp64_oracle(x_bf16, slots, idx_vals, wgts, cs.K, cs.N, 1U, 0.0f);

            for (std::uint32_t g = 0; g < cs.G; ++g) {
                for (std::uint32_t r = 1; r < 32U; ++r) {
                    for (std::uint32_t n = 0; n < cs.N; ++n) {
                        const std::size_t off = (((std::size_t{g} * 32U) + r) * cs.N) + n;
                        REQUIRE_MESSAGE(bits[off] == 0x0000U, "non-zero inactive row at g=", g, " r=", r, " n=", n);
                    }
                }
            }

            const auto stats = compare_vectors(got, ref);
            MESSAGE("K=", cs.K, " N=", cs.N, " M_live=1: PCC=", stats.pcc, " rel_l2=", stats.rel_l2);
            CHECK(stats.pcc >= 0.9999);
            CHECK(stats.rel_l2 <= 0.005);
        }
    }

    TEST_CASE("expert_gate_up swiglu_limit clamps gate and up accurately") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t G = 8U;
        constexpr std::uint32_t S = 4U;
        constexpr std::uint32_t K = 256U;
        constexpr std::uint32_t N = 64U;
        constexpr float kLimit = 2.0f;

        const auto slots = make_coded_slots(dev, S, K, N, 303ULL);
        std::mt19937 gen(303U);
        std::normal_distribution<float> xdist(0.0f, 3.0f);
        std::vector<float> x_rm(32U * K, 0.0f);
        for (std::uint32_t k = 0; k < K; ++k) {
            x_rm[k] = xdist(gen);
        }
        std::vector<float> x_bf16;
        const Tensor x = upload_bf16_x(dev, x_rm, K, x_bf16);

        const std::vector<std::uint16_t> idx_vals = {0, 1, 2, 3, kExpertGateUpPad, 1, kExpertGateUpPad, 0};
        const Tensor idx = upload_idx(dev, idx_vals);
        std::vector<float> wgts(std::size_t{G} * 32U, 0.0f);
        for (std::uint32_t g = 0; g < G; ++g) {
            wgts[std::size_t{g} * 32U] = (g == 5U) ? 0.0f : (0.15f + (0.03f * static_cast<float>(g)));
        }
        const Tensor wgt = upload_group_weights(dev, wgts, G);
        const Tensor out_h = make_filled_bf16(dev, G, N, 5.0f);
        const Tensor live = upload_live_rows(dev, 1U);

        expert_gate_up(x, slots.w_gate, slots.w_up, idx, wgt, out_h, ExpertGateUpConfig{.swiglu_limit = kLimit}, live);
        tt::tt_metal::distributed::Synchronize(dev, std::nullopt);

        const auto bits = read_bf16_bits(out_h);
        const auto got = bits_to_floats(bits);
        const auto ref = host_fp64_oracle(x_bf16, slots, idx_vals, wgts, K, N, 1U, kLimit);
        const auto ref_unclamped = host_fp64_oracle(x_bf16, slots, idx_vals, wgts, K, N, 1U, 0.0f);

        CHECK(compare_vectors(ref, ref_unclamped).rel_l2 > 0.05);

        for (const std::uint32_t g : {4U, 5U, 6U}) {
            for (std::uint32_t n = 0; n < N; ++n) {
                const std::size_t off = (std::size_t{g} * 32U * N) + n;
                REQUIRE_MESSAGE(bits[off] == 0x0000U, "expected +0.0 at g=", g, " n=", n);
            }
        }

        const auto stats = compare_vectors(got, ref);
        MESSAGE("swiglu_limit=", kLimit, ": PCC=", stats.pcc, " rel_l2=", stats.rel_l2);
        CHECK(stats.pcc >= 0.9999);
        CHECK(stats.rel_l2 <= 0.005);
    }

}  // TEST_SUITE("device")
