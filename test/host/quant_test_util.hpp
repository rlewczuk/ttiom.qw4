// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared synthetic block generators and gguf::dequantize_row FP32 reference helpers for the
// test_quant_{legacy,k,i,ista} suites.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <span>
#include <unordered_map>
#include <vector>

#include "host/gguf_host_form.hpp"
#include "host_test.hpp"
#include "synthetic.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/quant_registry.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_dequant.hpp"
#include "ttiom/moe/moe_shape.hpp"

namespace ttiom::test::host {

struct AlignedScratch {
    std::byte* ptr = nullptr;
    std::size_t bytes = 0;

    explicit AlignedScratch(std::size_t n) : bytes(n) {
        if (n > 0) {
            ptr = static_cast<std::byte*>(::operator new(n, std::align_val_t{64}));
        }
    }
    ~AlignedScratch() {
        if (ptr != nullptr) {
            ::operator delete(ptr, std::align_val_t{64});
        }
    }
    AlignedScratch(const AlignedScratch&) = delete;
    AlignedScratch& operator=(const AlignedScratch&) = delete;
};

inline double rel_l2(const float* got, const double* ref, std::size_t n) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double diff = static_cast<double>(got[i]) - ref[i];
        num += diff * diff;
        den += ref[i] * ref[i];
    }
    if (den == 0.0) {
        return std::sqrt(num);
    }
    return std::sqrt(num / den);
}

inline void fill_synthetic_gguf_blocks(gguf::Type type, std::byte* dst, std::size_t n_blocks, std::uint64_t seed) {
    const auto tr = gguf::traits(type);
    Rng rng(seed);
    // Finite small FP16 scale values (~0.0156 to ~0.125, positive/negative).
    constexpr std::uint16_t kScales[8] = {0x2400U, 0x2800U, 0x2C00U, 0x3000U, 0xA400U, 0xA800U, 0xAC00U, 0xB000U};
    // Smaller FP16 scales (~0.00195 to ~0.00781) for K-quants with large sub-block scale multipliers (Q4_K/Q5_K/Q6_K).
    constexpr std::uint16_t kSmallScales[8] = {0x1800U, 0x1A00U, 0x1C00U, 0x2000U, 0x9800U, 0x9A00U, 0x9C00U, 0xA000U};
    if (type == gguf::Type::BF16 || type == gguf::Type::F16) {
        constexpr std::uint16_t kSmallBf16[4] = {0x3C80U, 0x3D00U, 0xBC80U, 0xBD00U};
        for (std::size_t b = 0; b < n_blocks; ++b) {
            const std::uint16_t v = type == gguf::Type::BF16 ? kSmallBf16[rng.below(4)] : kScales[rng.below(8)];
            std::memcpy(dst + b * tr.block_bytes, &v, sizeof(v));
        }
        return;
    }

    for (std::size_t b = 0; b < n_blocks; ++b) {
        std::byte* blk = dst + b * tr.block_bytes;
        for (std::size_t j = 0; j < tr.block_bytes; ++j) {
            blk[j] = static_cast<std::byte>(rng.below(256));
        }
        const std::uint16_t d16 = kScales[rng.below(8)];
        switch (type) {
            case gguf::Type::MXFP4: blk[0] = static_cast<std::byte>(117 + rng.below(11)); break;
            case gguf::Type::IQ1_M: {
                std::uint16_t sc[4];
                std::memcpy(sc, blk + 48, sizeof(sc));
                sc[0] = static_cast<std::uint16_t>((sc[0] & 0x0FFFU) | ((d16 & 0x000FU) << 12U));
                sc[1] = static_cast<std::uint16_t>((sc[1] & 0x0FFFU) | ((d16 & 0x00F0U) << 8U));
                sc[2] = static_cast<std::uint16_t>((sc[2] & 0x0FFFU) | ((d16 & 0x0F00U) << 4U));
                sc[3] = static_cast<std::uint16_t>((sc[3] & 0x0FFFU) | (d16 & 0xF000U));
                std::memcpy(blk + 48, sc, sizeof(sc));
                break;
            }
            case gguf::Type::Q2_K: {
                const std::uint16_t d_k = kSmallScales[rng.below(8)];
                const std::uint16_t dmin_k = kSmallScales[rng.below(8)];
                std::memcpy(blk + 80, &d_k, sizeof(d_k));
                std::memcpy(blk + 82, &dmin_k, sizeof(dmin_k));
                break;
            }
            case gguf::Type::Q3_K: std::memcpy(blk + 108, &d16, sizeof(d16)); break;
            case gguf::Type::Q4_1:
            case gguf::Type::Q5_1: {
                const std::uint16_t m16 = kScales[rng.below(8)];
                std::memcpy(blk + 0, &d16, sizeof(d16));
                std::memcpy(blk + 2, &m16, sizeof(m16));
                break;
            }
            case gguf::Type::Q4_K:
            case gguf::Type::Q5_K: {
                const std::uint16_t d_k = kSmallScales[rng.below(8)];
                const std::uint16_t dmin_k = kSmallScales[rng.below(8)];
                std::memcpy(blk + 0, &d_k, sizeof(d_k));
                std::memcpy(blk + 2, &dmin_k, sizeof(dmin_k));
                break;
            }
            case gguf::Type::Q6_K: {
                const std::uint16_t d_k = kSmallScales[rng.below(8)];
                std::memcpy(blk + 208, &d_k, sizeof(d_k));
                break;
            }
            default: std::memcpy(blk, &d16, sizeof(d16)); break;
        }
    }
}

inline std::vector<std::byte> make_weight_matrix(gguf::Type type, int n_cols, int n_k, std::uint64_t seed) {
    const auto tr = gguf::traits(type);
    const std::size_t blocks_per_row = static_cast<std::size_t>(n_k) / tr.block_elems;
    const std::size_t total_blocks = static_cast<std::size_t>(n_cols) * blocks_per_row;
    std::vector<std::byte> buf(total_blocks * tr.block_bytes);
    fill_synthetic_gguf_blocks(type, buf.data(), total_blocks, seed);
    return buf;
}

inline std::vector<std::byte> make_expert_record(
    const std::array<gguf::Type, 3>& types, int dim, int inter, std::uint64_t seed) {
    auto g = make_weight_matrix(types[0], inter, dim, seed);
    auto u = make_weight_matrix(types[1], inter, dim, seed + 1);
    auto d = make_weight_matrix(types[2], dim, inter, seed + 2);
    std::vector<std::byte> rec;
    rec.reserve(g.size() + u.size() + d.size());
    rec.insert(rec.end(), g.begin(), g.end());
    rec.insert(rec.end(), u.begin(), u.end());
    rec.insert(rec.end(), d.begin(), d.end());
    return rec;
}

// Reference matmul y[r][c - c0] = sum_k dequant(W[c, k]) * x[r, k] using gguf::dequantize_row.
inline std::vector<double> ref_matmul_fp32(
    gguf::Type type,
    const std::byte* weights,
    std::size_t row_bytes,
    int n_k,
    int c0,
    int c1,
    const float* x,
    int n_rows) {
    const int cols = c1 - c0;
    std::vector<double> out(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(cols), 0.0);
    std::vector<float> w_row(static_cast<std::size_t>(n_k));
    for (int c = c0; c < c1; ++c) {
        const std::span<const std::byte> src(weights + static_cast<std::size_t>(c) * row_bytes, row_bytes);
        gguf::dequantize_row(type, src, w_row, static_cast<std::size_t>(n_k));
        for (int r = 0; r < n_rows; ++r) {
            const float* xr = x + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_k);
            double acc = 0.0;
            for (int k = 0; k < n_k; ++k) {
                acc += static_cast<double>(w_row[static_cast<std::size_t>(k)]) *
                       static_cast<double>(xr[static_cast<std::size_t>(k)]);
            }
            out[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c - c0)] = acc;
        }
    }
    return out;
}

// Reference FFN using gguf::dequantize_row (dequantizes each distinct expert record once).
inline std::vector<double> ref_ffn_fp32(
    const std::array<gguf::Type, 3>& types,
    const moe::MoeShape& shape,
    std::span<const float> x,
    int n_rows,
    std::span<const ttiom::host::ColdPick> picks) {
    const auto trg = gguf::traits(types[0]);
    const auto tru = gguf::traits(types[1]);
    const auto trd = gguf::traits(types[2]);
    const std::size_t g_row_bytes = static_cast<std::size_t>(shape.dim) / trg.block_elems * trg.block_bytes;
    const std::size_t u_row_bytes = static_cast<std::size_t>(shape.dim) / tru.block_elems * tru.block_bytes;
    const std::size_t d_row_bytes = static_cast<std::size_t>(shape.inter) / trd.block_elems * trd.block_bytes;
    const std::size_t g_slice = static_cast<std::size_t>(shape.inter) * g_row_bytes;
    const std::size_t u_slice = static_cast<std::size_t>(shape.inter) * u_row_bytes;

    struct DequantExpert {
        std::vector<float> gate;
        std::vector<float> up;
        std::vector<float> down;
    };
    std::unordered_map<const std::byte*, DequantExpert> cache;

    auto get_expert = [&](const std::byte* rec) -> const DequantExpert& {
        auto it = cache.find(rec);
        if (it != cache.end()) {
            return it->second;
        }
        DequantExpert ex;
        ex.gate.resize(static_cast<std::size_t>(shape.inter) * static_cast<std::size_t>(shape.dim));
        ex.up.resize(static_cast<std::size_t>(shape.inter) * static_cast<std::size_t>(shape.dim));
        ex.down.resize(static_cast<std::size_t>(shape.dim) * static_cast<std::size_t>(shape.inter));
        for (int c = 0; c < shape.inter; ++c) {
            gguf::dequantize_row(
                types[0],
                {rec + static_cast<std::size_t>(c) * g_row_bytes, g_row_bytes},
                {ex.gate.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(shape.dim),
                 static_cast<std::size_t>(shape.dim)},
                static_cast<std::size_t>(shape.dim));
            gguf::dequantize_row(
                types[1],
                {rec + g_slice + static_cast<std::size_t>(c) * u_row_bytes, u_row_bytes},
                {ex.up.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(shape.dim),
                 static_cast<std::size_t>(shape.dim)},
                static_cast<std::size_t>(shape.dim));
        }
        for (int c = 0; c < shape.dim; ++c) {
            gguf::dequantize_row(
                types[2],
                {rec + g_slice + u_slice + static_cast<std::size_t>(c) * d_row_bytes, d_row_bytes},
                {ex.down.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(shape.inter),
                 static_cast<std::size_t>(shape.inter)},
                static_cast<std::size_t>(shape.inter));
        }
        return cache.emplace(rec, std::move(ex)).first->second;
    };

    std::vector<double> y(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(shape.dim), 0.0);
    std::vector<double> h(static_cast<std::size_t>(shape.inter));

    for (const auto& p : picks) {
        const DequantExpert& ex = get_expert(p.record);
        const float* xr = x.data() + static_cast<std::size_t>(p.row) * static_cast<std::size_t>(shape.dim);
        for (int c = 0; c < shape.inter; ++c) {
            const float* gw = ex.gate.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(shape.dim);
            const float* uw = ex.up.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(shape.dim);
            double gv = 0.0;
            double uv = 0.0;
            for (int k = 0; k < shape.dim; ++k) {
                const double xk = static_cast<double>(xr[static_cast<std::size_t>(k)]);
                gv += static_cast<double>(gw[static_cast<std::size_t>(k)]) * xk;
                uv += static_cast<double>(uw[static_cast<std::size_t>(k)]) * xk;
            }
            if (shape.swiglu_limit > 0.0F) {
                gv = std::min(gv, static_cast<double>(shape.swiglu_limit));
                uv = std::clamp(uv, -static_cast<double>(shape.swiglu_limit), static_cast<double>(shape.swiglu_limit));
            }
            const double silu = gv / (1.0 + std::exp(-gv));
            h[static_cast<std::size_t>(c)] = static_cast<double>(p.weight) * silu * uv;
        }
        double* yr = y.data() + static_cast<std::size_t>(p.row) * static_cast<std::size_t>(shape.dim);
        for (int c = 0; c < shape.dim; ++c) {
            const float* dw = ex.down.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(shape.inter);
            double acc = 0.0;
            for (int k = 0; k < shape.inter; ++k) {
                acc += static_cast<double>(dw[static_cast<std::size_t>(k)]) * h[static_cast<std::size_t>(k)];
            }
            yr[static_cast<std::size_t>(c)] += acc;
        }
    }
    return y;
}

#ifdef DOCTEST_LIBRARY_INCLUDED

inline void check_matmul_rows(std::span<const gguf::Type> types, std::uint64_t seed_base) {
    const auto& reg = ttiom::host::QuantRegistry::instance();
    constexpr int n_cols = 96;
    constexpr int c0 = 32;
    constexpr int c1 = 80;
    constexpr int slice = c1 - c0;
    constexpr int n_k = 512;
    constexpr int n_rows = 4;
    constexpr int guard = 8;
    constexpr float kSentinel = -12345.5F;
    constexpr float kInit = 3.25F;

    for (const gguf::Type type : types) {
        CAPTURE(gguf::type_name(type));
        const ttiom::host::QuantKernel& kern = reg.require(type);
        const auto tr = gguf::traits(type);
        const std::size_t row_bytes = static_cast<std::size_t>(n_k) / tr.block_elems * tr.block_bytes;
        const auto weights = make_weight_matrix(type, n_cols, n_k, seed_base + static_cast<std::uint64_t>(type));
        AlignedScratch ws(kern.workspace_bytes);

        Rng rng(seed_base + 0x1000ULL + static_cast<std::uint64_t>(type));
        std::vector<float> x_fp32(static_cast<std::size_t>(n_rows) * n_k);
        for (float& v : x_fp32) {
            v = static_cast<float>(rng.normal());
        }

        const std::size_t x_row_b = ttiom::host::act_bytes(kern.act_format, n_k);
        std::vector<std::byte> x_q(static_cast<std::size_t>(n_rows) * x_row_b);
        std::vector<const void*> x_ptrs(static_cast<std::size_t>(n_rows));
        for (int r = 0; r < n_rows; ++r) {
            std::byte* dst = x_q.data() + static_cast<std::size_t>(r) * x_row_b;
            ttiom::host::quantize_act_row(kern.act_format, x_fp32.data() + static_cast<std::size_t>(r) * n_k, n_k, dst);
            x_ptrs[static_cast<std::size_t>(r)] = dst;
        }

        const auto want = ref_matmul_fp32(type, weights.data(), row_bytes, n_k, c0, c1, x_fp32.data(), n_rows);

        for (const bool accumulate : {false, true}) {
            CAPTURE(accumulate);
            const std::size_t stride = static_cast<std::size_t>(slice + 2 * guard);
            std::vector<float> y_buf(static_cast<std::size_t>(n_rows) * stride, kSentinel);
            std::vector<float*> y_ptrs(static_cast<std::size_t>(n_rows));
            for (int r = 0; r < n_rows; ++r) {
                float* row = y_buf.data() + static_cast<std::size_t>(r) * stride + guard;
                std::fill_n(row, slice, kInit);
                y_ptrs[static_cast<std::size_t>(r)] = row;
            }

            kern.matmul_rows({
                .weights = weights.data(),
                .row_bytes = row_bytes,
                .n_k = n_k,
                .c0 = c0,
                .c1 = c1,
                .n_rows = n_rows,
                .x = x_ptrs.data(),
                .y = y_ptrs.data(),
                .accumulate = accumulate,
                .workspace = ws.ptr,
            });

            std::vector<float> got(static_cast<std::size_t>(n_rows) * slice);
            std::vector<double> expected = want;
            for (int r = 0; r < n_rows; ++r) {
                const float* base = y_buf.data() + static_cast<std::size_t>(r) * stride;
                for (int g = 0; g < guard; ++g) {
                    CHECK(base[g] == kSentinel);
                    CHECK(base[guard + slice + g] == kSentinel);
                }
                for (int j = 0; j < slice; ++j) {
                    const std::size_t idx = static_cast<std::size_t>(r) * slice + static_cast<std::size_t>(j);
                    got[idx] = base[guard + j];
                    if (accumulate) {
                        expected[idx] += static_cast<double>(kInit);
                    }
                }
            }
            CHECK(rel_l2(got.data(), expected.data(), got.size()) <= 2e-2);
        }
    }
}

inline void check_ffn_qwen4_with_pool(
    ttiom::host::ThreadPool& pool,
    const moe::MoeShape& shape,
    std::span<const float> x,
    int n_rows,
    const std::array<gguf::Type, 3>& types,
    std::uint64_t rec_seed,
    float w0,
    float w1) {
    const bool uniform = types[0] == types[1] && types[1] == types[2];
    const std::array<std::array<gguf::Type, 3>, 1> layer_types = {{types}};
    auto kern = uniform ? ttiom::host::detail::make_uniform_gguf_kernel(types[0], shape, pool, n_rows)
                        : ttiom::host::detail::make_gguf_kernel(layer_types, shape, pool, n_rows);

    std::vector<std::vector<std::byte>> recs;
    recs.reserve(static_cast<std::size_t>(shape.experts));
    for (int e = 0; e < shape.experts; ++e) {
        recs.push_back(make_expert_record(types, shape.dim, shape.inter, rec_seed + static_cast<std::uint64_t>(e) * 4));
    }

    std::vector<ttiom::host::ColdPick> picks;
    for (int r = 0; r < n_rows; ++r) {
        const int e0 = r % shape.experts;
        const int e1 = (r + 1) % shape.experts;
        picks.push_back({r, e0, w0, 0, recs[static_cast<std::size_t>(e0)].data(), nullptr});
        picks.push_back({r, e1, w1, 0, recs[static_cast<std::size_t>(e1)].data(), nullptr});
    }

    std::vector<float> y_batch(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(shape.dim), 0.0F);
    kern->start(0, x, n_rows, picks, y_batch, -1, {});
    kern->wait();

    const auto y_ref = ref_ffn_fp32(types, shape, x, n_rows, picks);
    CHECK(rel_l2(y_batch.data(), y_ref.data(), y_batch.size()) <= 2e-2);

    // Single-row decode (n_rows = 1) must be bitwise identical to the same row in n_rows = 16.
    for (const int r : {0, 7, 15}) {
        const std::span<const float> xr(
            x.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(shape.dim),
            static_cast<std::size_t>(shape.dim));
        const int e0 = r % shape.experts;
        const int e1 = (r + 1) % shape.experts;
        const std::array<ttiom::host::ColdPick, 2> row_picks = {{
            {0, e0, w0, 0, recs[static_cast<std::size_t>(e0)].data(), nullptr},
            {0, e1, w1, 0, recs[static_cast<std::size_t>(e1)].data(), nullptr},
        }};
        std::vector<float> y_single(static_cast<std::size_t>(shape.dim), -99.0F);
        kern->start(0, xr, 1, row_picks, y_single, -1, {});
        kern->wait();

        const std::span<const float> batch_row(
            y_batch.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(shape.dim),
            static_cast<std::size_t>(shape.dim));
        CHECK(same_bits(y_single, batch_row));
    }
}

inline void check_ffn_qwen4(std::span<const gguf::Type> types, std::uint64_t seed_base) {
    constexpr int dim = 2048;
    constexpr int inter = 512;
    constexpr int experts = 4;
    constexpr int n_rows = 16;
    const moe::MoeShape shape{
        .backbone_layers = 1, .experts = experts, .k = 2, .dim = dim, .inter = inter, .swiglu_limit = 0.0F};

    Rng rng(seed_base);
    const float x_scale = 1.0F / std::sqrt(static_cast<float>(dim));
    std::vector<float> x(static_cast<std::size_t>(n_rows) * dim);
    for (float& v : x) {
        v = static_cast<float>(rng.normal()) * x_scale;
    }

    ttiom::host::ThreadPool pool(pool_options(4));
    for (const gguf::Type type : types) {
        CAPTURE(gguf::type_name(type));
        check_ffn_qwen4_with_pool(
            pool,
            shape,
            x,
            n_rows,
            {type, type, type},
            seed_base + 0x1000ULL + static_cast<std::uint64_t>(type) * 16,
            0.4F,
            0.6F);
    }
}

inline void check_ffn_qwen4(
    const std::array<gguf::Type, 3>& types, std::uint64_t seed_base, float w0 = 0.35F, float w1 = 0.65F) {
    constexpr int dim = 2048;
    constexpr int inter = 512;
    constexpr int experts = 4;
    constexpr int n_rows = 16;
    const moe::MoeShape shape{
        .backbone_layers = 1, .experts = experts, .k = 2, .dim = dim, .inter = inter, .swiglu_limit = 0.0F};

    Rng rng(seed_base);
    const float x_scale = 1.0F / std::sqrt(static_cast<float>(dim));
    std::vector<float> x(static_cast<std::size_t>(n_rows) * dim);
    for (float& v : x) {
        v = static_cast<float>(rng.normal()) * x_scale;
    }

    ttiom::host::ThreadPool pool(pool_options(4));
    check_ffn_qwen4_with_pool(pool, shape, x, n_rows, types, seed_base + 0x100ULL, w0, w1);
}

#endif  // DOCTEST_LIBRARY_INCLUDED

}  // namespace ttiom::test::host
