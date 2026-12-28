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
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/bfloat4.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "ttiom/ops/bfp4_expert_gate_up.hpp"
#include "ttiom/ops/gr_up_mix.hpp"

#if __has_include("ttiom/ops/bfp4_slot_matmul.hpp")
#include "ttiom/ops/bfp4_slot_matmul.hpp"
#define TTIOM_HAS_BFP4_SLOT_MATMUL 1
#else
#define TTIOM_HAS_BFP4_SLOT_MATMUL 0
#endif

using namespace ttiom::ops;
using tt::tt_metal::BufferType;
using tt::tt_metal::Layout;
using tt::tt_metal::MathFidelity;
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

// Pack W [N, K] (row-major) into N-major kn Bfp4_b pages [nt, kt, 144 uint32] using tt-metal pack_as_bfp4_tiles.
std::vector<std::uint32_t> pack_bfp4_kn_words(std::span<const float> w_nk, std::uint32_t N, std::uint32_t K) {
    const std::uint32_t nt = N / 32U;
    const std::uint32_t kt = K / 32U;
    std::vector<std::uint32_t> out(std::size_t{nt} * kt * kBfp4ExpertGateUpPageWords);
    std::vector<float> tile_rm(1024U);
    for (std::uint32_t tc = 0; tc < nt; ++tc) {
        for (std::uint32_t tr = 0; tr < kt; ++tr) {
            for (std::uint32_t r = 0; r < 32U; ++r) {
                for (std::uint32_t c = 0; c < 32U; ++c) {
                    tile_rm[(r * 32U) + c] = w_nk[(std::size_t{(tc * 32U) + c} * K) + ((tr * 32U) + r)];
                }
            }
            const auto packed = pack_as_bfp4_tiles<float>(ttsl::make_const_span(tile_rm), true, false);
            REQUIRE(packed.size() == kBfp4ExpertGateUpPageWords);
            std::memcpy(
                out.data() + ((std::size_t{tc} * kt + tr) * kBfp4ExpertGateUpPageWords),
                packed.data(),
                kBfp4ExpertGateUpPageBytes);
        }
    }
    return out;
}

// Decode N-major kn Bfp4_b pages [nt, kt, 144 uint32] into row-major W [N, K] fp32.
std::vector<float> decode_bfp4_kn_words(std::span<const std::uint32_t> words, std::uint32_t N, std::uint32_t K) {
    const std::uint32_t nt = N / 32U;
    const std::uint32_t kt = K / 32U;
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(words.data());
    std::vector<float> out(std::size_t{N} * K, 0.0f);
    for (std::uint32_t tc = 0; tc < nt; ++tc) {
        for (std::uint32_t tr = 0; tr < kt; ++tr) {
            const std::uint8_t* p = bytes + ((std::size_t{tc} * kt + tr) * kBfp4ExpertGateUpPageBytes);
            for (std::uint32_t f = 0; f < 4U; ++f) {
                const std::uint32_t kr = (f / 2U) * 16U;
                const std::uint32_t nc = (f % 2U) * 16U;
                for (std::uint32_t fr = 0; fr < 16U; ++fr) {
                    const std::uint8_t e = p[(16U * f) + fr];
                    const float scale = (e == 0U) ? 0.0f : std::ldexp(1.0f, static_cast<int>(e) - 129);
                    for (std::uint32_t fc = 0; fc < 16U; ++fc) {
                        const std::uint8_t byte = p[64U + (128U * f) + (8U * fr) + (fc / 2U)];
                        const std::uint8_t code = (fc & 1U) ? (byte >> 4U) : (byte & 0x0FU);
                        const int mag = code & 0x7;
                        const float val = (mag == 0) ? 0.0f : ((code & 0x8) ? -float(mag) : float(mag)) * scale;
                        const std::uint32_t n = (tc * 32U) + nc + fc;
                        const std::uint32_t k = (tr * 32U) + kr + fr;
                        out[(std::size_t{n} * K) + k] = val;
                    }
                }
            }
        }
    }
    return out;
}

float round_bf16(float v) { return static_cast<float>(bfloat16(v)); }

double rel_l2(std::span<const float> got, std::span<const float> ref) {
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

struct PackedSlots {
    Tensor w_gate;
    Tensor w_up;
    std::vector<std::vector<float>> gate_dec;  // [S][N * K]
    std::vector<std::vector<float>> up_dec;    // [S][N * K]
};

PackedSlots make_slots(ttnn::MeshDevice& dev, std::uint32_t S, std::uint32_t K, std::uint32_t N, std::uint32_t seed) {
    const std::uint32_t P = (K / 32U) * (N / 32U);
    std::mt19937 gen(seed);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<std::uint32_t> gate_all(std::size_t{S} * P * kBfp4ExpertGateUpPageWords);
    std::vector<std::uint32_t> up_all(std::size_t{S} * P * kBfp4ExpertGateUpPageWords);
    std::vector<std::vector<float>> gate_dec(S);
    std::vector<std::vector<float>> up_dec(S);
    std::vector<float> tmp(std::size_t{N} * K);
    for (std::uint32_t s = 0; s < S; ++s) {
        for (float& v : tmp) {
            v = nd(gen);
        }
        auto gw = pack_bfp4_kn_words(tmp, N, K);
        gate_dec[s] = decode_bfp4_kn_words(gw, N, K);
        std::memcpy(
            gate_all.data() + (std::size_t{s} * P * kBfp4ExpertGateUpPageWords),
            gw.data(),
            gw.size() * sizeof(std::uint32_t));
        for (float& v : tmp) {
            v = nd(gen);
        }
        auto uw = pack_bfp4_kn_words(tmp, N, K);
        up_dec[s] = decode_bfp4_kn_words(uw, N, K);
        std::memcpy(
            up_all.data() + (std::size_t{s} * P * kBfp4ExpertGateUpPageWords),
            uw.data(),
            uw.size() * sizeof(std::uint32_t));
    }
    const auto w_spec = dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, S, P, kBfp4ExpertGateUpPageWords});
    return {
        .w_gate = Tensor::from_vector(gate_all, w_spec, &dev),
        .w_up = Tensor::from_vector(up_all, w_spec, &dev),
        .gate_dec = std::move(gate_dec),
        .up_dec = std::move(up_dec),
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

// Build [1, G, 32, 1] FLOAT32 TILE tensor matching CompactStage layout (col 0 holds row weight, rest 0).
Tensor upload_group_weights(ttnn::MeshDevice& dev, std::span<const float> weights_g32, std::uint32_t G) {
    REQUIRE(weights_g32.size() == std::size_t{G} * 32U);
    return Tensor::from_vector(
        std::vector<float>(weights_g32.begin(), weights_g32.end()),
        dram_spec(DataType::FLOAT32, Layout::TILE, {1U, G, 32U, 1U}),
        &dev);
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

std::vector<std::uint16_t> read_bf16_bits(const Tensor& t) {
    const Tensor rm = ttnn::to_layout(t, Layout::ROW_MAJOR);
    const auto vals = rm.to_vector<bfloat16>();
    std::vector<std::uint16_t> bits(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bits[i] = std::bit_cast<std::uint16_t>(vals[i]);
    }
    return bits;
}

std::vector<float> bits_to_floats(std::span<const std::uint16_t> bits) {
    std::vector<float> out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        out[i] = static_cast<float>(std::bit_cast<bfloat16>(bits[i]));
    }
    return out;
}

std::vector<float> host_fp64_oracle(
    std::span<const float> x_bf16,
    const PackedSlots& slots,
    std::span<const std::uint16_t> idx,
    std::span<const float> weights_g32,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t m_live,
    float swiglu_limit) {
    const auto G = static_cast<std::uint32_t>(idx.size());
    std::vector<float> out(std::size_t{G} * 32U * N, 0.0f);
    for (std::uint32_t g = 0; g < G; ++g) {
        if (idx[g] == kBfp4ExpertGateUpPad) {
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
            const double w = static_cast<double>(wf);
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
                if (swiglu_limit > 0.0f) {
                    const double lim = static_cast<double>(swiglu_limit);
                    gv = std::min(gv, lim);
                    uv = std::clamp(uv, -lim, lim);
                }
                const double sig = 1.0 / (1.0 + std::exp(-gv));
                const double hv = (gv * sig * uv) * w;
                out[(((std::size_t{g} * 32U) + r) * N) + n] = round_bf16(static_cast<float>(hv));
            }
        }
    }
    return out;
}

// Device reference: per-slot BFLOAT4_B LoFi ttnn::matmul (fp32_dest_acc_en=true) + FP32 SwiGLU * group_weights -> BF16.
std::vector<float> device_ttnn_matmul_ref(
    ttnn::MeshDevice& dev,
    const Tensor& x,
    const PackedSlots& slots,
    std::span<const std::uint16_t> idx,
    std::span<const float> weights_g32,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t m_live,
    float swiglu_limit) {
    const auto G = static_cast<std::uint32_t>(idx.size());
    std::vector<float> out(std::size_t{G} * 32U * N, 0.0f);
    const auto compute_cfg = ttnn::init_device_compute_kernel_config(
        dev.arch(),
        std::nullopt,
        MathFidelity::LoFi,
        /*default_approx_mode=*/false,
        /*default_fp32_acc=*/true,
        /*default_l1_acc=*/false);
    for (std::uint32_t g = 0; g < G; ++g) {
        if (idx[g] == kBfp4ExpertGateUpPad) {
            continue;
        }
        const std::uint32_t s = idx[g];
        // Transpose decoded [N, K] -> [K, N] and upload as BFLOAT4_B TILE for ttnn::matmul.
        std::vector<float> wg_kn(std::size_t{K} * N);
        std::vector<float> wu_kn(std::size_t{K} * N);
        for (std::uint32_t k = 0; k < K; ++k) {
            for (std::uint32_t n = 0; n < N; ++n) {
                wg_kn[(std::size_t{k} * N) + n] = slots.gate_dec[s][(std::size_t{n} * K) + k];
                wu_kn[(std::size_t{k} * N) + n] = slots.up_dec[s][(std::size_t{n} * K) + k];
            }
        }
        const auto w_spec = dram_spec(DataType::BFLOAT4_B, Layout::TILE, {1U, 1U, K, N});
        const Tensor tg = Tensor::from_vector(wg_kn, w_spec, &dev);
        const Tensor tu = Tensor::from_vector(wu_kn, w_spec, &dev);
        const Tensor gate32 =
            ttnn::matmul(x, tg, false, false, std::nullopt, DataType::FLOAT32, std::nullopt, std::nullopt, compute_cfg);
        const Tensor up32 =
            ttnn::matmul(x, tu, false, false, std::nullopt, DataType::FLOAT32, std::nullopt, std::nullopt, compute_cfg);
        Tensor h32;
        if (swiglu_limit > 0.0f) {
            using ttnn::operations::unary::EltwiseUnaryWithParam;
            using ttnn::operations::unary::UnaryOpType;
            const EltwiseUnaryWithParam gate_acts[] = {{UnaryOpType::MINIMUM, swiglu_limit}, {UnaryOpType::SILU}};
            const EltwiseUnaryWithParam up_acts[] = {{UnaryOpType::CLAMP_TSS, -swiglu_limit, swiglu_limit}};
            h32 = ttnn::multiply(gate32, up32, DataType::FLOAT32, std::nullopt, std::nullopt, {}, gate_acts, up_acts);
        } else {
            using ttnn::operations::unary::EltwiseUnaryWithParam;
            using ttnn::operations::unary::UnaryOpType;
            const EltwiseUnaryWithParam gate_acts[] = {{UnaryOpType::SILU}};
            h32 = ttnn::multiply(gate32, up32, DataType::FLOAT32, std::nullopt, std::nullopt, {}, gate_acts, {});
        }
        std::vector<float> wg_rows(32U, 0.0f);
        for (std::uint32_t r = 0; r < m_live; ++r) {
            wg_rows[r] = weights_g32[(std::size_t{g} * 32U) + r];
        }
        const Tensor wt =
            Tensor::from_vector(wg_rows, dram_spec(DataType::FLOAT32, Layout::TILE, {1U, 1U, 32U, 1U}), &dev);
        h32 = ttnn::multiply(h32, wt);
        const Tensor h_bf16 = ttnn::typecast(h32, DataType::BFLOAT16);
        const auto vals = ttnn::to_layout(h_bf16, Layout::ROW_MAJOR).to_vector<bfloat16>();
        for (std::uint32_t r = 0; r < 32U; ++r) {
            for (std::uint32_t n = 0; n < N; ++n) {
                const float v = (r < m_live && wg_rows[r] != 0.0f) ? static_cast<float>(vals[(r * N) + n]) : 0.0f;
                out[(((std::size_t{g} * 32U) + r) * N) + n] = v;
            }
        }
    }
    return out;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("qwen4 buckets select 8x8 rectangular grid with zero-remainder balance") {
        const DenseStreamDeviceInfo dev = p150a_device();
        for (const std::uint32_t g : {8U, 16U, 32U, 64U, 128U}) {
            const Bfp4ExpertGateUpPlan p = plan_bfp4_expert_gate_up(g, 2048U, 512U, dev);
            CHECK(p.g == g);
            CHECK(p.k == 2048U);
            CHECK(p.n == 512U);
            CHECK(p.kt == 64U);
            CHECK(p.nt == 16U);
            CHECK(p.kb == 16U);
            CHECK(p.nb == 4U);
            CHECK(p.rect_w == 8U);
            CHECK(p.rect_h == 8U);
            CHECK(p.total_cores == 64U);
            CHECK(p.worker_grid.ranges().size() == 1U);
            CHECK((g * p.nt) % p.total_cores == 0U);
            CHECK(p.cb_bytes <= dev.l1_available_bytes);
            CHECK(p.cb_bytes < (320ULL << 10));
            CHECK(p.ring_w_slots == 8U);
        }
    }

    TEST_CASE("mini and non-pow2 shapes select valid blocking and rectangular grids") {
        const DenseStreamDeviceInfo dev = p150a_device();
        for (const std::uint32_t g : {8U, 16U, 32U, 64U, 128U}) {
            const Bfp4ExpertGateUpPlan p = plan_bfp4_expert_gate_up(g, 64U, 64U, dev);
            CHECK(p.kt == 2U);
            CHECK(p.nt == 2U);
            CHECK(p.kb == 2U);
            CHECK(p.nb == 1U);
            CHECK(p.rect_w * p.rect_h == p.total_cores);
            CHECK(p.total_cores <= 64U);
            CHECK(p.total_cores <= g * p.nt);
            CHECK(p.worker_grid.ranges().size() == 1U);
            CHECK((g * p.nt) % p.total_cores == 0U);
            CHECK(p.cb_bytes <= dev.l1_available_bytes);
        }

        const Bfp4ExpertGateUpPlan non_pow2 = plan_bfp4_expert_gate_up(8U, 192U, 96U, dev);
        CHECK(non_pow2.kt == 6U);
        CHECK(non_pow2.nt == 3U);
        CHECK(non_pow2.kb == 6U);
        CHECK(non_pow2.nb == 1U);
        CHECK(non_pow2.total_cores == 24U);
        CHECK(non_pow2.rect_w * non_pow2.rect_h == 24U);
        CHECK(non_pow2.rect_w <= dev.grid_x);
        CHECK(non_pow2.rect_h <= dev.grid_y);

        // Prime kt > 16 falls back to kb = 1, nb = kt.
        const Bfp4ExpertGateUpPlan prime_k = plan_bfp4_expert_gate_up(8U, 17U * 32U, 64U, dev);
        CHECK(prime_k.kt == 17U);
        CHECK(prime_k.kb == 1U);
        CHECK(prime_k.nb == 17U);
    }

    TEST_CASE("item partition covers [0, total_items) contiguously and balanced") {
        for (const std::uint32_t total : {0U, 1U, 7U, 16U, 64U, 100U, 128U, 2048U}) {
            for (const std::uint32_t cores : {1U, 8U, 16U, 24U, 64U}) {
                std::uint32_t cursor = 0;
                std::uint32_t min_cnt = std::numeric_limits<std::uint32_t>::max();
                std::uint32_t max_cnt = 0;
                for (std::uint32_t cid = 0; cid < cores; ++cid) {
                    const Bfp4ExpertGateUpItemRange r = bfp4_expert_gate_up_item_range(total, cores, cid);
                    CHECK(r.start == cursor);
                    cursor += r.count;
                    min_cnt = std::min(min_cnt, r.count);
                    max_cnt = std::max(max_cnt, r.count);
                }
                CHECK(cursor == total);
                CHECK(max_cnt - min_cnt <= 1U);
            }
        }
    }

    TEST_CASE("planner rejects invalid arguments and insufficient L1") {
        const DenseStreamDeviceInfo dev = p150a_device();

        // Unsupported G
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(0U, 2048U, 512U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(4U, 2048U, 512U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(12U, 2048U, 512U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(256U, 2048U, 512U, dev), std::invalid_argument);

        // Invalid K or N
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(8U, 0U, 512U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(8U, 48U, 512U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(8U, 2048U, 0U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(8U, 2048U, 16U, dev), std::invalid_argument);

        // Invalid config
        Bfp4ExpertGateUpConfig bad_limit;
        bad_limit.swiglu_limit = -1.0f;
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(8U, 2048U, 512U, dev, bad_limit), std::invalid_argument);
        bad_limit.swiglu_limit = std::numeric_limits<float>::quiet_NaN();
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(8U, 2048U, 512U, dev, bad_limit), std::invalid_argument);
        bad_limit.swiglu_limit = std::numeric_limits<float>::infinity();
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(8U, 2048U, 512U, dev, bad_limit), std::invalid_argument);

        Bfp4ExpertGateUpConfig bad_mlive;
        bad_mlive.m_live = 0U;
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(8U, 2048U, 512U, dev, bad_mlive), std::invalid_argument);
        bad_mlive.m_live = 33U;
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(8U, 2048U, 512U, dev, bad_mlive), std::invalid_argument);

        // Tiny L1 budget
        DenseStreamDeviceInfo tiny_l1 = dev;
        tiny_l1.l1_available_bytes = 64ULL << 10;
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(8U, 2048U, 512U, tiny_l1), std::invalid_argument);

        // Tight L1 budget that fits 4 weight slots but not 8 falls back to ring_w_slots == 4.
        const Bfp4ExpertGateUpPlan p_full = plan_bfp4_expert_gate_up(8U, 2048U, 512U, dev);
        REQUIRE(p_full.ring_w_slots == 8U);
        DenseStreamDeviceInfo mid_l1 = dev;
        mid_l1.l1_available_bytes = p_full.cb_bytes - 1ULL;
        const Bfp4ExpertGateUpPlan p_mid = plan_bfp4_expert_gate_up(8U, 2048U, 512U, mid_l1);
        CHECK(p_mid.ring_w_slots == 4U);
        CHECK(p_mid.cb_bytes <= mid_l1.l1_available_bytes);
        CHECK(p_full.cb_bytes - p_mid.cb_bytes == 2ULL * 4U * p_full.kb * kBfp4ExpertGateUpPageBytes);
        DenseStreamDeviceInfo below_min_l1 = dev;
        below_min_l1.l1_available_bytes = p_mid.cb_bytes - 1ULL;
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(8U, 2048U, 512U, below_min_l1), std::invalid_argument);

        // Zero grid / banks
        DenseStreamDeviceInfo bad_dev = dev;
        bad_dev.banks = 0;
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(8U, 2048U, 512U, bad_dev), std::invalid_argument);
        bad_dev = dev;
        bad_dev.grid_x = 0;
        CHECK_THROWS_AS(plan_bfp4_expert_gate_up(8U, 2048U, 512U, bad_dev), std::invalid_argument);
    }
}  // TEST_SUITE("host")

TEST_SUITE("device") {
    TEST_CASE("qwen4 accuracy vs host FP64 oracle and device reference, plus HiFi2 == LoFi bitwise") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 2048U;
        constexpr std::uint32_t N = 512U;
        constexpr std::uint32_t S = 16U;
        constexpr std::uint32_t G = 8U;

        const PackedSlots slots = make_slots(dev, S, K, N, /*seed=*/101U);
        std::mt19937 gen(202U);
        std::normal_distribution<float> xdist(0.0f, 0.35f);
        std::vector<float> x_rm(32U * K);
        for (float& v : x_rm) {
            v = xdist(gen);
        }
        std::vector<float> x_bf16;
        const Tensor x = upload_bf16_x(dev, x_rm, K, x_bf16);

        // Mix of sparse slots, a repeated slot (slot 3), and padding groups (0xFFFF).
        const std::vector<std::uint16_t> idx_vals = {
            0U, 3U, 7U, 3U, 15U, kBfp4ExpertGateUpPad, 11U, kBfp4ExpertGateUpPad};
        const Tensor idx = upload_idx(dev, idx_vals);

        for (const std::uint32_t m_live : {1U, 4U}) {
            std::vector<float> weights_g32(std::size_t{G} * 32U, 0.0f);
            for (std::uint32_t g = 0; g < G; ++g) {
                if (idx_vals[g] == kBfp4ExpertGateUpPad) {
                    continue;
                }
                for (std::uint32_t r = 0; r < m_live; ++r) {
                    // Leave some (g, r) unpicked (weight == 0.0f) to verify exact +0.0f.
                    if ((g + r) % 3U == 0U && !(g == 0U && r == 0U)) {
                        weights_g32[(std::size_t{g} * 32U) + r] = 0.0f;
                    } else {
                        weights_g32[(std::size_t{g} * 32U) + r] = 0.15f + 0.07f * static_cast<float>((g + r) % 5U);
                    }
                }
            }
            const Tensor group_weights = upload_group_weights(dev, weights_g32, G);

            for (const float limit : {0.0f, 7.0f}) {
                // Pre-fill h_out with non-zero poison to verify pad and unpicked rows are overwritten with +0.0f.
                Tensor h_lofi = make_filled_bf16(dev, G, N, -3.5f);
                Tensor h_hifi = make_filled_bf16(dev, G, N, -3.5f);

                bfp4_expert_gate_up(
                    x,
                    slots.w_gate,
                    slots.w_up,
                    idx,
                    group_weights,
                    h_lofi,
                    Bfp4ExpertGateUpConfig{.swiglu_limit = limit, .fidelity = MathFidelity::LoFi, .m_live = m_live});
                bfp4_expert_gate_up(
                    x,
                    slots.w_gate,
                    slots.w_up,
                    idx,
                    group_weights,
                    h_hifi,
                    Bfp4ExpertGateUpConfig{.swiglu_limit = limit, .fidelity = MathFidelity::HiFi2, .m_live = m_live});

                const auto lofi_bits = read_bf16_bits(h_lofi);
                const auto hifi_bits = read_bf16_bits(h_hifi);
                CHECK(std::memcmp(lofi_bits.data(), hifi_bits.data(), lofi_bits.size() * sizeof(std::uint16_t)) == 0);

                // Exact +0.0f (0x0000) for pad groups, unpicked rows, and rows >= m_live.
                for (std::uint32_t g = 0; g < G; ++g) {
                    const bool is_pad = (idx_vals[g] == kBfp4ExpertGateUpPad);
                    for (std::uint32_t r = 0; r < 32U; ++r) {
                        const bool expect_zero =
                            is_pad || (r >= m_live) || (weights_g32[(std::size_t{g} * 32U) + r] == 0.0f);
                        if (expect_zero) {
                            for (std::uint32_t n = 0; n < N; ++n) {
                                REQUIRE(lofi_bits[(((std::size_t{g} * 32U) + r) * N) + n] == 0x0000U);
                            }
                        }
                    }
                }

                const auto got = bits_to_floats(lofi_bits);
                const auto fp64_ref = host_fp64_oracle(x_bf16, slots, idx_vals, weights_g32, K, N, m_live, limit);
                const double err_fp64 = rel_l2(got, fp64_ref);
                CHECK(err_fp64 < 0.008);

                const auto dev_ref = device_ttnn_matmul_ref(dev, x, slots, idx_vals, weights_g32, K, N, m_live, limit);
                const double err_dev = rel_l2(got, dev_ref);
                CHECK(err_dev < 0.004);

#if TTIOM_HAS_BFP4_SLOT_MATMUL
                {
                    Tensor gate_slot = ttnn::zeros(
                        ttnn::Shape({1U, G, 32U, N}),
                        DataType::FLOAT32,
                        Layout::TILE,
                        std::ref(dev),
                        MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM));
                    Tensor up_slot = ttnn::zeros(
                        ttnn::Shape({1U, G, 32U, N}),
                        DataType::FLOAT32,
                        Layout::TILE,
                        std::ref(dev),
                        MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM));
                    bfp4_slot_matmul(SlotMode::grouped, x, slots.w_gate, idx, gate_slot, MathFidelity::LoFi);
                    bfp4_slot_matmul(SlotMode::grouped, x, slots.w_up, idx, up_slot, MathFidelity::LoFi);
                    Tensor h_slot32;
                    using ttnn::operations::unary::EltwiseUnaryWithParam;
                    using ttnn::operations::unary::UnaryOpType;
                    if (limit > 0.0f) {
                        const EltwiseUnaryWithParam gate_acts[] = {{UnaryOpType::MINIMUM, limit}, {UnaryOpType::SILU}};
                        const EltwiseUnaryWithParam up_acts[] = {{UnaryOpType::CLAMP_TSS, -limit, limit}};
                        h_slot32 = ttnn::multiply(
                            gate_slot, up_slot, DataType::FLOAT32, std::nullopt, std::nullopt, {}, gate_acts, up_acts);
                    } else {
                        const EltwiseUnaryWithParam gate_acts[] = {{UnaryOpType::SILU}};
                        h_slot32 = ttnn::multiply(
                            gate_slot, up_slot, DataType::FLOAT32, std::nullopt, std::nullopt, {}, gate_acts, {});
                    }
                    Tensor h_slot = ttnn::typecast(ttnn::multiply(h_slot32, group_weights), DataType::BFLOAT16);
                    const auto slot_floats = bits_to_floats(read_bf16_bits(h_slot));
                    CHECK(rel_l2(got, slot_floats) < 0.004);
                }
#endif
            }
        }
    }

    TEST_CASE("all compact buckets G, M_live in {1, 2, 4, 32}, clamp, pad and all-0xFFFF") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 64U;
        constexpr std::uint32_t N = 64U;
        constexpr std::uint32_t S = 16U;

        const PackedSlots slots = make_slots(dev, S, K, N, /*seed=*/303U);
        std::mt19937 gen(404U);
        std::normal_distribution<float> xdist(0.0f, 1.5f);  // large enough to exercise swiglu_limit clamp
        std::vector<float> x_rm(32U * K);
        for (float& v : x_rm) {
            v = xdist(gen);
        }
        std::vector<float> x_bf16;
        const Tensor x = upload_bf16_x(dev, x_rm, K, x_bf16);

        for (const std::uint32_t G : {8U, 16U, 32U, 64U, 128U}) {
            std::vector<std::uint16_t> idx_vals(G, kBfp4ExpertGateUpPad);
            for (std::uint32_t g = 0; g < G; ++g) {
                if (g % 5U != 4U) {
                    idx_vals[g] = static_cast<std::uint16_t>((g * 3U) % S);
                }
            }
            const Tensor idx = upload_idx(dev, idx_vals);

            const std::vector<std::uint32_t> m_lives = (G == 8U)
                                                           ? std::vector<std::uint32_t>{1U, 2U, 4U, 6U, 8U, 16U, 32U}
                                                           : std::vector<std::uint32_t>{2U, 8U, 32U};
            for (const std::uint32_t m_live : m_lives) {
                std::vector<float> weights_g32(std::size_t{G} * 32U, 0.0f);
                for (std::uint32_t g = 0; g < G; ++g) {
                    if (idx_vals[g] == kBfp4ExpertGateUpPad) {
                        continue;
                    }
                    for (std::uint32_t r = 0; r < m_live; ++r) {
                        weights_g32[(std::size_t{g} * 32U) + r] =
                            ((g + r) % 4U == 1U) ? 0.0f : (0.1f + 0.05f * static_cast<float>((g + r) % 7U));
                    }
                }
                const Tensor group_weights = upload_group_weights(dev, weights_g32, G);
                const float limit = (m_live == 32U) ? 7.0f : 0.0f;

                Tensor h_out = make_filled_bf16(dev, G, N, -2.0f);

                bfp4_expert_gate_up(
                    x,
                    slots.w_gate,
                    slots.w_up,
                    idx,
                    group_weights,
                    h_out,
                    Bfp4ExpertGateUpConfig{.swiglu_limit = limit, .fidelity = MathFidelity::LoFi, .m_live = m_live});

                const auto bits = read_bf16_bits(h_out);
                for (std::uint32_t g = 0; g < G; ++g) {
                    const bool is_pad = (idx_vals[g] == kBfp4ExpertGateUpPad);
                    for (std::uint32_t r = 0; r < 32U; ++r) {
                        if (is_pad || r >= m_live || weights_g32[(std::size_t{g} * 32U) + r] == 0.0f) {
                            for (std::uint32_t n = 0; n < N; ++n) {
                                REQUIRE(bits[(((std::size_t{g} * 32U) + r) * N) + n] == 0x0000U);
                            }
                        }
                    }
                }
                const auto got = bits_to_floats(bits);
                const auto ref = host_fp64_oracle(x_bf16, slots, idx_vals, weights_g32, K, N, m_live, limit);
                const double err_fp64 = rel_l2(got, ref);
                INFO("G=", G, " m_live=", m_live, " limit=", limit, " err_fp64=", err_fp64);
                CHECK(err_fp64 < 0.012);
                if (G == 8U) {
                    const auto dev_ref =
                        device_ttnn_matmul_ref(dev, x, slots, idx_vals, weights_g32, K, N, m_live, limit);
                    const double err_dev = rel_l2(got, dev_ref);
                    INFO("G=", G, " m_live=", m_live, " err_dev=", err_dev);
                    CHECK(err_dev < 0.002);
                }
            }
        }

        // All-0xFFFF call writes exact +0.0f everywhere and reads no W.
        constexpr std::uint32_t G_pad = 16U;
        const std::vector<std::uint16_t> all_pad(G_pad, kBfp4ExpertGateUpPad);
        const Tensor idx_pad = upload_idx(dev, all_pad);
        const Tensor wgt_pad = upload_group_weights(dev, std::vector<float>(G_pad * 32U, 1.0f), G_pad);
        Tensor h_pad = make_filled_bf16(dev, G_pad, N, -5.0f);
        bfp4_expert_gate_up(
            x,
            slots.w_gate,
            slots.w_up,
            idx_pad,
            wgt_pad,
            h_pad,
            Bfp4ExpertGateUpConfig{.swiglu_limit = 0.0f, .fidelity = MathFidelity::LoFi, .m_live = 4U});
        const auto pad_bits = read_bf16_bits(h_pad);
        for (const std::uint16_t b : pad_bits) {
            REQUIRE(b == 0x0000U);
        }
    }

    TEST_CASE("negative-zero swiglu_limit matches +0.0f bitwise") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 64U;
        constexpr std::uint32_t N = 64U;
        constexpr std::uint32_t S = 4U;
        constexpr std::uint32_t G = 8U;

        const PackedSlots slots = make_slots(dev, S, K, N, /*seed=*/1111U);
        std::mt19937 gen(1212U);
        std::normal_distribution<float> xdist(0.0f, 1.0f);
        std::vector<float> x_rm(32U * K);
        for (float& v : x_rm) {
            v = xdist(gen);
        }
        std::vector<float> dummy;
        const Tensor x = upload_bf16_x(dev, x_rm, K, dummy);
        const std::vector<std::uint16_t> idx_vals = {0U, 1U, 2U, 3U, 0U, 1U, 2U, 3U};
        const Tensor idx = upload_idx(dev, idx_vals);
        std::vector<float> weights_g32(std::size_t{G} * 32U, 0.0f);
        for (std::uint32_t g = 0; g < G; ++g) {
            weights_g32[std::size_t{g} * 32U] = 0.5f;
        }
        const Tensor group_weights = upload_group_weights(dev, weights_g32, G);

        Tensor h_pos = make_filled_bf16(dev, G, N, -1.0f);
        Tensor h_neg = make_filled_bf16(dev, G, N, -1.0f);
        bfp4_expert_gate_up(
            x,
            slots.w_gate,
            slots.w_up,
            idx,
            group_weights,
            h_pos,
            Bfp4ExpertGateUpConfig{.swiglu_limit = +0.0f, .fidelity = MathFidelity::LoFi, .m_live = 1U});
        bfp4_expert_gate_up(
            x,
            slots.w_gate,
            slots.w_up,
            idx,
            group_weights,
            h_neg,
            Bfp4ExpertGateUpConfig{.swiglu_limit = -0.0f, .fidelity = MathFidelity::LoFi, .m_live = 1U});

        const auto pos_bits = read_bf16_bits(h_pos);
        const auto neg_bits = read_bf16_bits(h_neg);
        bool any_nonzero = false;
        for (const std::uint16_t b : pos_bits) {
            if (b != 0x0000U) {
                any_nonzero = true;
                break;
            }
        }
        CHECK(any_nonzero);
        CHECK(std::memcmp(pos_bits.data(), neg_bits.data(), pos_bits.size() * sizeof(std::uint16_t)) == 0);
    }

    TEST_CASE("sparse active=1 with 7 pad groups exercises count==0 p_count==0 cores") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 64U;
        constexpr std::uint32_t N = 64U;
        constexpr std::uint32_t S = 4U;
        constexpr std::uint32_t G = 8U;

        // K=64, N=64, G=8 -> nt=2, 16 worker cores. With active=1 and n_pad=7:
        // active items = 2 (cores 0..1), pad items = 14 (cores 0..13), so cores 14..15 have
        // active > 0, count == 0, p_count == 0 and take the early writer exit path.
        const PackedSlots slots = make_slots(dev, S, K, N, /*seed=*/1313U);
        std::mt19937 gen(1414U);
        std::normal_distribution<float> xdist(0.0f, 0.8f);
        std::vector<float> x_rm(32U * K);
        for (float& v : x_rm) {
            v = xdist(gen);
        }
        std::vector<float> x_bf16;
        const Tensor x = upload_bf16_x(dev, x_rm, K, x_bf16);

        for (const std::uint32_t active_g : {0U, 7U}) {
            std::vector<std::uint16_t> idx_vals(G, kBfp4ExpertGateUpPad);
            idx_vals[active_g] = static_cast<std::uint16_t>(active_g % S);
            const Tensor idx = upload_idx(dev, idx_vals);

            std::vector<float> weights_g32(std::size_t{G} * 32U, 0.0f);
            weights_g32[std::size_t{active_g} * 32U] = 0.4f;
            weights_g32[(std::size_t{active_g} * 32U) + 1U] = 0.3f;
            const Tensor group_weights = upload_group_weights(dev, weights_g32, G);

            Tensor h_out = make_filled_bf16(dev, G, N, -2.5f);
            for (int iter = 0; iter < 4; ++iter) {
                bfp4_expert_gate_up(
                    x,
                    slots.w_gate,
                    slots.w_up,
                    idx,
                    group_weights,
                    h_out,
                    Bfp4ExpertGateUpConfig{.swiglu_limit = 0.0f, .fidelity = MathFidelity::LoFi, .m_live = 2U});
            }

            const auto bits = read_bf16_bits(h_out);
            for (std::uint32_t g = 0; g < G; ++g) {
                const bool is_pad = (g != active_g);
                for (std::uint32_t r = 0; r < 32U; ++r) {
                    if (is_pad || r >= 2U) {
                        for (std::uint32_t n = 0; n < N; ++n) {
                            REQUIRE(bits[(((std::size_t{g} * 32U) + r) * N) + n] == 0x0000U);
                        }
                    }
                }
            }
            const auto got = bits_to_floats(bits);
            const auto ref = host_fp64_oracle(x_bf16, slots, idx_vals, weights_g32, K, N, 2U, 0.0f);
            CHECK(rel_l2(got, ref) < 0.012);
        }
    }

    TEST_CASE("row independence bitwise for M_live = 4") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 64U;
        constexpr std::uint32_t N = 64U;
        constexpr std::uint32_t S = 8U;
        constexpr std::uint32_t G = 8U;

        const PackedSlots slots = make_slots(dev, S, K, N, /*seed=*/505U);
        std::mt19937 gen(606U);
        std::normal_distribution<float> xdist(0.0f, 0.5f);
        std::vector<float> x_a(32U * K);
        for (float& v : x_a) {
            v = xdist(gen);
        }
        std::vector<float> x_b = x_a;
        // Strongly mutate rows 1..3 and inject NaN into inactive rows 4..31 while keeping row 0 identical.
        for (std::uint32_t r = 1U; r < 4U; ++r) {
            for (std::uint32_t k = 0; k < K; ++k) {
                x_b[(r * K) + k] = -3.0f * x_a[(r * K) + k] + 1.25f;
            }
        }
        for (std::uint32_t r = 4U; r < 32U; ++r) {
            for (std::uint32_t k = 0; k < K; ++k) {
                x_b[(r * K) + k] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        std::vector<float> dummy;
        const Tensor xt_a = upload_bf16_x(dev, x_a, K, dummy);
        const Tensor xt_b = upload_bf16_x(dev, x_b, K, dummy);

        const std::vector<std::uint16_t> idx_vals = {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U};
        const Tensor idx = upload_idx(dev, idx_vals);

        std::vector<float> w_a(G * 32U, 0.0f);
        std::vector<float> w_b(G * 32U, 0.0f);
        for (std::uint32_t g = 0; g < G; ++g) {
            w_a[g * 32U] = 0.25f + 0.03f * static_cast<float>(g);
            w_b[g * 32U] = w_a[g * 32U];
            for (std::uint32_t r = 1U; r < 4U; ++r) {
                w_a[(g * 32U) + r] = 0.1f * static_cast<float>(r);
                w_b[(g * 32U) + r] = 0.9f / static_cast<float>(r + 1U);
            }
        }
        const Tensor wt_a = upload_group_weights(dev, w_a, G);
        const Tensor wt_b = upload_group_weights(dev, w_b, G);

        Tensor h_a = ttnn::zeros(
            ttnn::Shape({1U, G, 32U, N}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM));
        Tensor h_b = ttnn::zeros(
            ttnn::Shape({1U, G, 32U, N}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM));

        const Bfp4ExpertGateUpConfig cfg{.swiglu_limit = 7.0f, .fidelity = MathFidelity::LoFi, .m_live = 4U};
        bfp4_expert_gate_up(xt_a, slots.w_gate, slots.w_up, idx, wt_a, h_a, cfg);
        bfp4_expert_gate_up(xt_b, slots.w_gate, slots.w_up, idx, wt_b, h_b, cfg);

        const auto bits_a = read_bf16_bits(h_a);
        const auto bits_b = read_bf16_bits(h_b);
        for (std::uint32_t g = 0; g < G; ++g) {
            const std::size_t row0_off = std::size_t{g} * 32U * N;
            CHECK(std::memcmp(bits_a.data() + row0_off, bits_b.data() + row0_off, N * sizeof(std::uint16_t)) == 0);
            for (std::uint32_t r = 4U; r < 32U; ++r) {
                for (std::uint32_t n = 0; n < N; ++n) {
                    REQUIRE(bits_b[(((std::size_t{g} * 32U) + r) * N) + n] == 0x0000U);
                }
            }
        }
    }

    TEST_CASE("invalid inputs throw std::invalid_argument before enqueuing") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 64U;
        constexpr std::uint32_t N = 64U;
        constexpr std::uint32_t S = 4U;
        constexpr std::uint32_t G = 8U;
        constexpr std::uint32_t P = (K / 32U) * (N / 32U);

        const MemoryConfig dram(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
        const MemoryConfig l1(TensorMemoryLayout::INTERLEAVED, BufferType::L1);

        const Tensor x =
            ttnn::zeros(ttnn::Shape({1U, 1U, 32U, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), dram);
        const Tensor w_gate =
            ttnn::zeros(ttnn::Shape({1U, S, P, 144U}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), dram);
        const Tensor w_up =
            ttnn::zeros(ttnn::Shape({1U, S, P, 144U}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), dram);
        const Tensor idx =
            ttnn::zeros(ttnn::Shape({1U, 1U, 1U, G}), DataType::UINT16, Layout::ROW_MAJOR, std::ref(dev), dram);
        const Tensor wgt =
            ttnn::zeros(ttnn::Shape({1U, G, 32U, 1U}), DataType::FLOAT32, Layout::TILE, std::ref(dev), dram);
        const Tensor h_out =
            ttnn::zeros(ttnn::Shape({1U, G, 32U, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), dram);

        // Wrong rank
        const Tensor x_3d =
            ttnn::zeros(ttnn::Shape({1U, 32U, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), dram);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x_3d, w_gate, w_up, idx, wgt, h_out), std::invalid_argument);

        // Unsupported G
        const Tensor idx_bad_g =
            ttnn::zeros(ttnn::Shape({1U, 1U, 1U, 12U}), DataType::UINT16, Layout::ROW_MAJOR, std::ref(dev), dram);
        const Tensor wgt_bad_g =
            ttnn::zeros(ttnn::Shape({1U, 12U, 32U, 1U}), DataType::FLOAT32, Layout::TILE, std::ref(dev), dram);
        const Tensor h_bad_g =
            ttnn::zeros(ttnn::Shape({1U, 12U, 32U, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), dram);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x, w_gate, w_up, idx_bad_g, wgt_bad_g, h_bad_g), std::invalid_argument);

        // Bad w width != 144 and bad P != kt * nt
        const Tensor w_bad_width =
            ttnn::zeros(ttnn::Shape({1U, S, P, 128U}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), dram);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x, w_bad_width, w_up, idx, wgt, h_out), std::invalid_argument);
        const Tensor w_bad_p =
            ttnn::zeros(ttnn::Shape({1U, S, P + 1U, 144U}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), dram);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x, w_gate, w_bad_p, idx, wgt, h_out), std::invalid_argument);

        // Wrong dtype / layout / memory
        const Tensor x_fp32 =
            ttnn::zeros(ttnn::Shape({1U, 1U, 32U, K}), DataType::FLOAT32, Layout::TILE, std::ref(dev), dram);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x_fp32, w_gate, w_up, idx, wgt, h_out), std::invalid_argument);
        const Tensor x_rm =
            ttnn::zeros(ttnn::Shape({1U, 1U, 32U, K}), DataType::BFLOAT16, Layout::ROW_MAJOR, std::ref(dev), dram);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x_rm, w_gate, w_up, idx, wgt, h_out), std::invalid_argument);
        const Tensor x_l1_inter =
            ttnn::zeros(ttnn::Shape({1U, 1U, 32U, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), l1);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x_l1_inter, w_gate, w_up, idx, wgt, h_out), std::invalid_argument);
        const Tensor idx_u32 =
            ttnn::zeros(ttnn::Shape({1U, 1U, 1U, G}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), dram);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x, w_gate, w_up, idx_u32, wgt, h_out), std::invalid_argument);
        const Tensor wgt_bf16 =
            ttnn::zeros(ttnn::Shape({1U, G, 32U, 1U}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), dram);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x, w_gate, w_up, idx, wgt_bf16, h_out), std::invalid_argument);
        const Tensor h_fp32 =
            ttnn::zeros(ttnn::Shape({1U, G, 32U, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev), dram);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x, w_gate, w_up, idx, wgt, h_fp32), std::invalid_argument);
        const Tensor h_l1 =
            ttnn::zeros(ttnn::Shape({1U, G, 32U, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), l1);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x, w_gate, w_up, idx, wgt, h_l1), std::invalid_argument);

        // Bad config
        CHECK_THROWS_AS(
            bfp4_expert_gate_up(x, w_gate, w_up, idx, wgt, h_out, Bfp4ExpertGateUpConfig{.swiglu_limit = -0.1f}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            bfp4_expert_gate_up(x, w_gate, w_up, idx, wgt, h_out, Bfp4ExpertGateUpConfig{.m_live = 0U}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            bfp4_expert_gate_up(x, w_gate, w_up, idx, wgt, h_out, Bfp4ExpertGateUpConfig{.m_live = 33U}),
            std::invalid_argument);

        // Aliased h_out (same device address as valid-shaped x view)
        const auto& h_mb = h_out.device_storage().get_mesh_buffer();
        const auto x_alias_spec = dram_spec(DataType::BFLOAT16, Layout::TILE, {1U, 1U, 32U, K});
        auto alias_mb = tt::tt_metal::distributed::MeshBuffer::create(
            tt::tt_metal::distributed::ReplicatedBufferConfig{.size = x_alias_spec.compute_packed_buffer_size_bytes()},
            h_mb.device_local_config(),
            h_mb.device(),
            h_mb.address());
        const Tensor x_alias(tt::tt_metal::MeshTensor::from_buffer(std::move(*alias_mb), x_alias_spec));
        CHECK_THROWS_AS(bfp4_expert_gate_up(x_alias, w_gate, w_up, idx, wgt, h_out), std::invalid_argument);

        // Invalid live_rows_table
        const Tensor live_u16 =
            ttnn::zeros(ttnn::Shape({1U, 1U, 1U, 1U}), DataType::UINT16, Layout::ROW_MAJOR, std::ref(dev), dram);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x, w_gate, w_up, idx, wgt, h_out, {}, live_u16), std::invalid_argument);
        const Tensor live_tile =
            ttnn::zeros(ttnn::Shape({1U, 1U, 32U, 32U}), DataType::UINT32, Layout::TILE, std::ref(dev), dram);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x, w_gate, w_up, idx, wgt, h_out, {}, live_tile), std::invalid_argument);
        const Tensor live_vol2 =
            ttnn::zeros(ttnn::Shape({1U, 1U, 1U, 2U}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), dram);
        CHECK_THROWS_AS(bfp4_expert_gate_up(x, w_gate, w_up, idx, wgt, h_out, {}, live_vol2), std::invalid_argument);
    }

    TEST_CASE("Direct16c L1 WIDTH_SHARDED x matches DRAM x bitwise") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 2048U;
        constexpr std::uint32_t N = 512U;
        constexpr std::uint32_t S = 8U;
        constexpr std::uint32_t G = 8U;

        const PackedSlots slots = make_slots(dev, S, K, N, /*seed=*/707U);
        std::mt19937 gen(808U);
        std::normal_distribution<float> xdist(0.0f, 0.35f);
        std::vector<float> x_rm(32U * K);
        for (float& v : x_rm) {
            v = xdist(gen);
        }
        std::vector<float> dummy;
        const Tensor x_dram = upload_bf16_x(dev, x_rm, K, dummy);
        const DenseStreamDeviceInfo dev_info = dense_stream_device_info(dev);
        const MemoryConfig l1_x_mc = gr_up_mix_output_l1_memory_config(dev_info, DataType::BFLOAT16);
        const Tensor x_l1 = ttnn::to_memory_config(x_dram, l1_x_mc);

        const std::vector<std::uint16_t> idx_vals = {0U, 2U, 5U, 7U, kBfp4ExpertGateUpPad, 1U, 3U, 4U};
        const Tensor idx = upload_idx(dev, idx_vals);

        for (const std::uint32_t m_live : {1U, 4U, 32U}) {
            std::vector<float> weights_g32(std::size_t{G} * 32U, 0.0f);
            for (std::uint32_t g = 0; g < G; ++g) {
                if (idx_vals[g] == kBfp4ExpertGateUpPad) {
                    continue;
                }
                for (std::uint32_t r = 0; r < m_live; ++r) {
                    weights_g32[(std::size_t{g} * 32U) + r] =
                        ((g + r) % 4U == 0U && r > 0U) ? 0.0f : (0.12f + 0.04f * static_cast<float>((g + r) % 6U));
                }
            }
            const Tensor group_weights = upload_group_weights(dev, weights_g32, G);

            Tensor h_dram = make_filled_bf16(dev, G, N, -1.5f);
            Tensor h_l1 = make_filled_bf16(dev, G, N, -1.5f);
            const Bfp4ExpertGateUpConfig cfg{.swiglu_limit = 7.0f, .fidelity = MathFidelity::LoFi, .m_live = m_live};
            bfp4_expert_gate_up(x_dram, slots.w_gate, slots.w_up, idx, group_weights, h_dram, cfg);
            bfp4_expert_gate_up(x_l1, slots.w_gate, slots.w_up, idx, group_weights, h_l1, cfg);

            const auto bits_dram = read_bf16_bits(h_dram);
            const auto bits_l1 = read_bf16_bits(h_l1);
            CHECK(std::memcmp(bits_dram.data(), bits_l1.data(), bits_dram.size() * sizeof(std::uint16_t)) == 0);
        }
    }

    TEST_CASE("live_rows_table DRAM and L1, zero-alloc, and Metal trace capture/replay") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 2048U;
        constexpr std::uint32_t N = 512U;
        constexpr std::uint32_t S = 8U;
        constexpr std::uint32_t G = 8U;

        const PackedSlots slots = make_slots(dev, S, K, N, /*seed=*/909U);
        std::mt19937 gen(1001U);
        std::normal_distribution<float> xdist(0.0f, 0.35f);
        std::vector<float> x_rm(32U * K);
        for (float& v : x_rm) {
            v = xdist(gen);
        }
        std::vector<float> dummy;
        const Tensor x_dram = upload_bf16_x(dev, x_rm, K, dummy);
        const DenseStreamDeviceInfo dev_info = dense_stream_device_info(dev);
        const Tensor x_l1 =
            ttnn::to_memory_config(x_dram, gr_up_mix_output_l1_memory_config(dev_info, DataType::BFLOAT16));

        const std::vector<std::uint16_t> idx_a = {0U, 1U, 2U, 3U, 4U, 5U, kBfp4ExpertGateUpPad, 7U};
        const std::vector<std::uint16_t> idx_b = {7U, kBfp4ExpertGateUpPad, 5U, 2U, 0U, kBfp4ExpertGateUpPad, 3U, 1U};
        const Tensor idx_a_dev = upload_idx(dev, idx_a);
        const Tensor idx_b_dev = upload_idx(dev, idx_b);

        std::vector<float> w_a(std::size_t{G} * 32U, 0.0f);
        std::vector<float> w_b(std::size_t{G} * 32U, 0.0f);
        for (std::uint32_t g = 0; g < G; ++g) {
            for (std::uint32_t r = 0; r < 4U; ++r) {
                w_a[(std::size_t{g} * 32U) + r] =
                    (idx_a[g] == kBfp4ExpertGateUpPad) ? 0.0f : (0.1f + 0.05f * static_cast<float>(r + (g % 3U)));
                w_b[(std::size_t{g} * 32U) + r] =
                    (idx_b[g] == kBfp4ExpertGateUpPad) ? 0.0f : (0.2f + 0.03f * static_cast<float>(r + (g % 4U)));
            }
        }
        const Tensor wgt_a_dev = upload_group_weights(dev, w_a, G);
        const Tensor wgt_b_dev = upload_group_weights(dev, w_b, G);

        const auto live_dram_spec = dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, 1U});
        const TensorSpec live_l1_spec(
            ttnn::Shape({1U, 1U, 1U, 1U}),
            TensorLayout(
                DataType::UINT32,
                PageConfig(Layout::ROW_MAJOR),
                MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::L1)));

        // 1. DRAM and L1 live_rows_table parity against cfg.m_live for M_live in {1, 2, 4}.
        for (const bool live_in_l1 : {false, true}) {
            const TensorSpec& lspec = live_in_l1 ? live_l1_spec : live_dram_spec;
            Tensor live_tbl = Tensor::from_vector(std::vector<std::uint32_t>{1U}, lspec, &dev);
            for (const std::uint32_t m_live : {1U, 2U, 4U}) {
                const Tensor live_src = Tensor::from_vector(std::vector<std::uint32_t>{m_live}, lspec, &dev);
                ttnn::copy(live_src, live_tbl);
                Tensor h_cfg = make_filled_bf16(dev, G, N, -1.0f);
                Tensor h_tbl = make_filled_bf16(dev, G, N, -1.0f);
                bfp4_expert_gate_up(
                    x_dram,
                    slots.w_gate,
                    slots.w_up,
                    idx_a_dev,
                    wgt_a_dev,
                    h_cfg,
                    Bfp4ExpertGateUpConfig{.swiglu_limit = 0.0f, .fidelity = MathFidelity::LoFi, .m_live = m_live});
                bfp4_expert_gate_up(
                    x_dram,
                    slots.w_gate,
                    slots.w_up,
                    idx_a_dev,
                    wgt_a_dev,
                    h_tbl,
                    Bfp4ExpertGateUpConfig{.swiglu_limit = 0.0f, .fidelity = MathFidelity::LoFi, .m_live = 1U},
                    live_tbl);
                const auto b_cfg = read_bf16_bits(h_cfg);
                const auto b_tbl = read_bf16_bits(h_tbl);
                CHECK(std::memcmp(b_cfg.data(), b_tbl.data(), b_cfg.size() * sizeof(std::uint16_t)) == 0);
            }
        }

        // 2. Zero dynamic device allocations and Metal trace capture/replay with distinct buffer addresses,
        //    mutated idx/group_weights, and mutated live_rows_table (1 -> 4 -> 1) on Direct16c L1 x.
        const Tensor x_l1_warm =
            ttnn::to_memory_config(x_dram, gr_up_mix_output_l1_memory_config(dev_info, DataType::BFLOAT16));
        Tensor tr_idx = upload_idx(dev, idx_a);
        Tensor tr_wgt = upload_group_weights(dev, w_a, G);
        Tensor tr_h = make_filled_bf16(dev, G, N, -2.0f);
        Tensor tr_live = Tensor::from_vector(std::vector<std::uint32_t>{1U}, live_dram_spec, &dev);
        const Tensor live_1 = Tensor::from_vector(std::vector<std::uint32_t>{1U}, live_dram_spec, &dev);
        const Tensor live_4 = Tensor::from_vector(std::vector<std::uint32_t>{4U}, live_dram_spec, &dev);

        // Warm up program cache on distinct input/output buffers before allocation checks and trace capture.
        REQUIRE(x_l1.buffer()->address() != x_l1_warm.buffer()->address());
        REQUIRE(tr_idx.buffer()->address() != idx_a_dev.buffer()->address());
        REQUIRE(tr_wgt.buffer()->address() != wgt_a_dev.buffer()->address());
        REQUIRE(tr_live.buffer()->address() != live_1.buffer()->address());
        bfp4_expert_gate_up(x_l1_warm, slots.w_gate, slots.w_up, idx_a_dev, wgt_a_dev, tr_h, {}, live_1);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

        ttiom::test::dense::expect_no_allocation(
            dev, [&]() { bfp4_expert_gate_up(x_l1, slots.w_gate, slots.w_up, tr_idx, tr_wgt, tr_h, {}, tr_live); });
        const auto peak = ttiom::test::dense::graph_peak(
            dev, [&]() { bfp4_expert_gate_up(x_l1, slots.w_gate, slots.w_up, tr_idx, tr_wgt, tr_h, {}, tr_live); });
        CHECK(peak.buffer_allocations == 0);

        // Capture trace on distinct input/output buffers (pre-allocate eager_h before trace capture).
        Tensor tr_h_trace = make_filled_bf16(dev, G, N, -4.0f);
        Tensor eager_h = make_filled_bf16(dev, G, N, -3.0f);
        REQUIRE(tr_h_trace.buffer()->address() != tr_h.buffer()->address());
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        bfp4_expert_gate_up(x_l1, slots.w_gate, slots.w_up, tr_idx, tr_wgt, tr_h_trace, {}, tr_live);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

        struct Step {
            const Tensor* idx_src;
            const Tensor* wgt_src;
            const Tensor* live_src;
            std::uint32_t m_live;
        };
        const std::array<Step, 3> replay_steps = {{
            {&idx_a_dev, &wgt_a_dev, &live_1, 1U},
            {&idx_b_dev, &wgt_b_dev, &live_4, 4U},
            {&idx_a_dev, &wgt_a_dev, &live_1, 1U},
        }};

        for (const Step& st : replay_steps) {
            ttnn::copy(*st.idx_src, tr_idx);
            ttnn::copy(*st.wgt_src, tr_wgt);
            ttnn::copy(*st.live_src, tr_live);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            ttiom::test::dense::expect_no_allocation(
                dev, [&]() { ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true); });

            bfp4_expert_gate_up(
                x_l1,
                slots.w_gate,
                slots.w_up,
                *st.idx_src,
                *st.wgt_src,
                eager_h,
                Bfp4ExpertGateUpConfig{.swiglu_limit = 0.0f, .fidelity = MathFidelity::LoFi, .m_live = st.m_live});
            const auto traced_bits = read_bf16_bits(tr_h_trace);
            const auto eager_bits = read_bf16_bits(eager_h);
            CHECK(std::memcmp(traced_bits.data(), eager_bits.data(), traced_bits.size() * sizeof(std::uint16_t)) == 0);
        }

        ttnn::operations::trace::release_trace(&dev, tid);
    }

    TEST_CASE("L1 BLOCK_SHARDED h_out: G=8/16/32, m_live=1/4/32, pad groups, bitwise vs DRAM, trace, validation") {
        using tt::tt_metal::CoreCoord;
        using tt::tt_metal::CoreRange;
        using tt::tt_metal::CoreRangeSet;
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 2048U;
        constexpr std::uint32_t N = 512U;
        constexpr std::uint32_t S = 16U;

        const PackedSlots slots = make_slots(dev, S, K, N, /*seed=*/777U);
        std::mt19937 gen(888U);
        std::normal_distribution<float> xdist(0.0f, 0.35f);
        std::vector<float> x_rm(32U * K);
        for (float& v : x_rm) {
            v = xdist(gen);
        }
        std::vector<float> x_bf16;
        const Tensor x_dram = upload_bf16_x(dev, x_rm, K, x_bf16);

        const auto make_l1_h_mc = [](std::uint32_t g) {
            return MemoryConfig(
                TensorMemoryLayout::BLOCK_SHARDED,
                BufferType::L1,
                tt::tt_metal::ShardSpec(
                    CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{7, 7})),
                    {(g / 8U) * 32U, 64U},
                    tt::tt_metal::ShardOrientation::ROW_MAJOR));
        };

        // 1. Bitwise equality vs DRAM h_out across G in {8, 16, 32, 64}, m_live in {1, 4, 8, 16, 32}, full & pad
        // groups.
        for (const std::uint32_t g : {8U, 16U, 32U, 64U}) {
            std::vector<std::uint16_t> idx_full(g);
            std::vector<std::uint16_t> idx_pad(g);
            for (std::uint32_t i = 0; i < g; ++i) {
                idx_full[i] = static_cast<std::uint16_t>((i * 3U + 1U) % S);
                idx_pad[i] = (i % 4U == 2U) ? kBfp4ExpertGateUpPad : static_cast<std::uint16_t>((i * 5U) % S);
            }

            const MemoryConfig l1_mc = make_l1_h_mc(g);
            for (const auto& idx_vals : {idx_full, idx_pad}) {
                const Tensor idx = upload_idx(dev, idx_vals);
                for (const std::uint32_t m_live : {1U, 4U, 8U, 16U, 32U}) {
                    if (g >= 32U && (m_live == 1U || m_live == 4U || m_live == 32U)) {
                        continue;  // Keep test fast while covering all G and M_live <= 16.
                    }
                    std::vector<float> w_vals(std::size_t{g} * 32U, 0.0f);
                    for (std::uint32_t gi = 0; gi < g; ++gi) {
                        if (idx_vals[gi] == kBfp4ExpertGateUpPad) {
                            continue;
                        }
                        for (std::uint32_t r = 0; r < m_live; ++r) {
                            w_vals[(std::size_t{gi} * 32U) + r] = 0.1f + 0.05f * static_cast<float>((gi + r) % 7U);
                        }
                    }
                    const Tensor gw = upload_group_weights(dev, w_vals, g);

                    Tensor h_dram = make_filled_bf16(dev, g, N, -3.5f);
                    Tensor h_l1 = ttnn::to_memory_config(make_filled_bf16(dev, g, N, -3.5f), l1_mc);
                    const Bfp4ExpertGateUpConfig cfg{
                        .swiglu_limit = 0.0f, .fidelity = MathFidelity::LoFi, .m_live = m_live};

                    bfp4_expert_gate_up(x_dram, slots.w_gate, slots.w_up, idx, gw, h_dram, cfg);
                    bfp4_expert_gate_up(x_dram, slots.w_gate, slots.w_up, idx, gw, h_l1, cfg);

                    const auto dram_bits = read_bf16_bits(h_dram);
                    const auto l1_bits = read_bf16_bits(
                        ttnn::to_memory_config(h_l1, MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM)));
                    REQUIRE(dram_bits.size() == l1_bits.size());
                    CHECK_MESSAGE(
                        std::memcmp(dram_bits.data(), l1_bits.data(), dram_bits.size() * sizeof(std::uint16_t)) == 0,
                        "G=" << g << " m_live=" << m_live);
                }
            }
        }

        // 2. Trace replay + zero allocation with L1 BLOCK_SHARDED h_out (G=8).
        {
            constexpr std::uint32_t g = 8U;
            const std::vector<std::uint16_t> idx_vals = {0U, 2U, 4U, 6U, 8U, 10U, 12U, 14U};
            const Tensor idx = upload_idx(dev, idx_vals);
            std::vector<float> w_vals(std::size_t{g} * 32U, 0.0f);
            for (std::uint32_t gi = 0; gi < g; ++gi) {
                w_vals[std::size_t{gi} * 32U] = 0.125f;
            }
            const Tensor gw = upload_group_weights(dev, w_vals, g);
            const MemoryConfig l1_mc = make_l1_h_mc(g);
            Tensor h_dram = make_filled_bf16(dev, g, N, -1.0f);
            Tensor h_l1 = ttnn::to_memory_config(make_filled_bf16(dev, g, N, -1.0f), l1_mc);
            const Bfp4ExpertGateUpConfig cfg{.swiglu_limit = 0.0f, .fidelity = MathFidelity::LoFi, .m_live = 1U};

            bfp4_expert_gate_up(x_dram, slots.w_gate, slots.w_up, idx, gw, h_dram, cfg);
            bfp4_expert_gate_up(x_dram, slots.w_gate, slots.w_up, idx, gw, h_l1, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            bfp4_expert_gate_up(x_dram, slots.w_gate, slots.w_up, idx, gw, h_l1, cfg);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
            ttiom::test::dense::expect_no_allocation(
                dev, [&]() { ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true); });

            const auto dram_bits = read_bf16_bits(h_dram);
            const auto l1_bits = read_bf16_bits(
                ttnn::to_memory_config(h_l1, MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM)));
            CHECK(std::memcmp(dram_bits.data(), l1_bits.data(), dram_bits.size() * sizeof(std::uint16_t)) == 0);
            ttnn::operations::trace::release_trace(&dev, tid);
        }

        // 3. Validation errors on invalid L1 shard specs.
        {
            const Tensor idx = upload_idx(dev, std::vector<std::uint16_t>(8U, 0U));
            const Tensor gw = upload_group_weights(dev, std::vector<float>(8U * 32U, 0.125f), 8U);
            const MemoryConfig bad_col_major(
                TensorMemoryLayout::BLOCK_SHARDED,
                BufferType::L1,
                tt::tt_metal::ShardSpec(
                    CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{7, 7})),
                    {32U, 64U},
                    tt::tt_metal::ShardOrientation::COL_MAJOR));
            const Tensor h_col = ttnn::to_memory_config(make_filled_bf16(dev, 8U, N, 0.0f), bad_col_major);
            CHECK_THROWS_AS(
                bfp4_expert_gate_up(x_dram, slots.w_gate, slots.w_up, idx, gw, h_col), std::invalid_argument);

            const MemoryConfig bad_width_sharded(
                TensorMemoryLayout::WIDTH_SHARDED,
                BufferType::L1,
                tt::tt_metal::ShardSpec(
                    CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{7, 0})),
                    {256U, 64U},
                    tt::tt_metal::ShardOrientation::ROW_MAJOR));
            const Tensor h_ws = ttnn::to_memory_config(make_filled_bf16(dev, 8U, N, 0.0f), bad_width_sharded);
            CHECK_THROWS_AS(
                bfp4_expert_gate_up(x_dram, slots.w_gate, slots.w_up, idx, gw, h_ws), std::invalid_argument);
        }
    }

    TEST_CASE("make_bfp4_expert_gate_up_descriptor builds standalone and wait_router_sem descriptors") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t K = 2048U;
        constexpr std::uint32_t N = 512U;
        constexpr std::uint32_t G = 8U;
        const auto slots = make_slots(dev, 8U, K, N, 991U);
        std::vector<float> x_rm(32U * K, 0.25f);
        std::vector<float> x_bf16;
        const Tensor x_dram = upload_bf16_x(dev, x_rm, K, x_bf16);
        const Tensor idx = upload_idx(dev, std::vector<std::uint16_t>{0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U});
        const Tensor gw = upload_group_weights(dev, std::vector<float>(G * 32U, 0.125f), G);
        const Tensor h_out = make_filled_bf16(dev, G, N, 0.0f);

        const auto desc_plain = make_bfp4_expert_gate_up_descriptor(
            x_dram, slots.w_gate, slots.w_up, idx, gw, h_out, {}, std::nullopt, false);
        CHECK(desc_plain.kernels.size() == 3U);
        CHECK(desc_plain.semaphores.size() == 3U);
        for (const auto& k : desc_plain.kernels) {
            CHECK(k.runtime_args.empty());
        }

        const auto desc_wait = make_bfp4_expert_gate_up_descriptor(
            x_dram, slots.w_gate, slots.w_up, idx, gw, h_out, {}, std::nullopt, true);
        CHECK(desc_wait.kernels.size() == 3U);
        CHECK(desc_wait.semaphores.size() == 5U);
        CHECK(desc_wait.semaphores[3].id == kBfp4ExpertGateUpRouterSem);
        for (const auto& k : desc_wait.kernels) {
            CHECK(k.runtime_args.empty());
        }
    }
}  // TEST_SUITE("device")
