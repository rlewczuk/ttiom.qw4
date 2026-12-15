// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml/ref_mxfp4.h"
#include "host/cpu_features.hpp"
#include "host/mxfp4_kernels.hpp"
#include "host_test.hpp"
#include "synthetic.hpp"
#include "ttiom/host/quant_registry.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/gguf_dequant.hpp"

namespace {

using namespace ttiom;
using namespace ttiom::host;
namespace th = ttiom::test::host;

constexpr std::size_t kBlockBytes = 17;

// Independent FP32 reference via gguf::dequantize_row dotted with fp32 activations.
float ref_mxfp4_dot(const std::byte* row_ptr, std::size_t row_bytes, int k, const float* act) {
    std::vector<float> w(static_cast<std::size_t>(k));
    gguf::dequantize_row(gguf::Type::MXFP4, {row_ptr, row_bytes}, w, static_cast<std::size_t>(k));
    double acc = 0.0;
    for (int i = 0; i < k; ++i) {
        acc += static_cast<double>(w[static_cast<std::size_t>(i)]) * static_cast<double>(act[i]);
    }
    return static_cast<float>(acc);
}

std::vector<std::byte> make_random_mxfp4(int n, int k, std::uint64_t seed) {
    th::Rng rng(seed);
    const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * kBlockBytes;
    std::vector<std::byte> w(static_cast<std::size_t>(n) * row_bytes);
    for (int r = 0; r < n; ++r) {
        for (int b = 0; b < k / 32; ++b) {
            auto* blk = reinterpret_cast<std::uint8_t*>(
                w.data() + static_cast<std::size_t>(r) * row_bytes + static_cast<std::size_t>(b) * kBlockBytes);
            // Scales in [2^-12, 2^-4] -> e in [115, 123]
            blk[0] = static_cast<std::uint8_t>(115 + rng.below(9));
            for (int j = 0; j < 16; ++j) {
                blk[1 + j] = static_cast<std::uint8_t>(rng.below(256));
            }
        }
    }
    return w;
}

std::vector<float> make_random_x(int n_rows, int k, double scale, std::uint64_t seed) {
    th::Rng rng(seed);
    std::vector<float> x(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(k));
    for (float& v : x) {
        v = static_cast<float>(rng.uniform(-scale, scale));
    }
    return x;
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

float max_abs(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    float m = 0.0F;
    for (std::size_t i = 0; i < got.size(); ++i) {
        m = std::max(m, std::fabs(got[i] - ref[i]));
    }
    return m;
}

TEST_SUITE("block_mxfp4") {
    TEST_CASE("exact single-block decode covers all 16 E2M1 codes, nibble split, and e=0/127/128") {
        constexpr int n = 16;
        constexpr int k = 32;
        std::vector<std::byte> w(static_cast<std::size_t>(n) * kBlockBytes);
        for (int c = 0; c < n; ++c) {
            auto* blk = reinterpret_cast<std::uint8_t*>(w.data() + static_cast<std::size_t>(c) * kBlockBytes);
            blk[0] = (c == 0) ? 0 : (c == 1 ? 128 : 127);
            const auto lo = static_cast<std::uint8_t>(c & 0x0F);
            const auto hi = static_cast<std::uint8_t>((15 - c) & 0x0F);
            for (int j = 0; j < 16; ++j) {
                blk[1 + j] = static_cast<std::uint8_t>(lo | (hi << 4U));
            }
        }

        std::array<float, k> x_f32{};
        for (int j = 0; j < 16; ++j) {
            x_f32[static_cast<std::size_t>(j)] = 1.0F;
            x_f32[static_cast<std::size_t>(16 + j)] = 2.0F;
        }
        std::vector<std::byte> x_q(act_bytes(ActFormat::bf16, k));
        quantize_act_row(ActFormat::bf16, x_f32.data(), k, x_q.data());

        std::vector<float> y(n, -999.0F);
        const void* xp[1] = {x_q.data()};
        float* yp[1] = {y.data()};
        const QuantKernel& kern = QuantRegistry::instance().require(gguf::Type::MXFP4);
        kern.matmul_rows(QuantMatmulArgs{
            .weights = w.data(),
            .row_bytes = kBlockBytes,
            .n_k = k,
            .c0 = 0,
            .c1 = n,
            .n_rows = 1,
            .x = xp,
            .y = yp,
            .accumulate = false,
            .workspace = nullptr,
        });

        for (int c = 0; c < n; ++c) {
            const float expected =
                ref_mxfp4_dot(w.data() + static_cast<std::size_t>(c) * kBlockBytes, kBlockBytes, k, x_f32.data());
            CHECK(y[static_cast<std::size_t>(c)] == doctest::Approx(expected).epsilon(1e-5));
        }
    }

    TEST_CASE("matches gguf::dequantize_row FP32 reference at Qwen4 dims (2048, 512) and small dims") {
        struct ShapeCase {
            int n;
            int k;
            int n_rows;
        };
        const std::array<ShapeCase, 3> cases = {{
            {.n = 64, .k = 128, .n_rows = 1},
            {.n = 512, .k = 2048, .n_rows = 1},
            {.n = 512, .k = 2048, .n_rows = 16},
        }};

        const QuantKernel& kern = QuantRegistry::instance().require(gguf::Type::MXFP4);
        for (const auto& sc : cases) {
            const std::size_t row_bytes = static_cast<std::size_t>(sc.k / 32) * kBlockBytes;
            const auto w = make_random_mxfp4(sc.n, sc.k, 42 + static_cast<std::uint64_t>(sc.n_rows));
            // Unit-variance scale: uniform(-sqrt(3)/sqrt(K), +sqrt(3)/sqrt(K)) -> var = 1/K
            const double scale = std::sqrt(3.0 / static_cast<double>(sc.k));
            const auto x_f32 = make_random_x(sc.n_rows, sc.k, scale, 100);

            const std::size_t ab = act_bytes(ActFormat::bf16, sc.k);
            std::vector<std::byte> x_q(static_cast<std::size_t>(sc.n_rows) * ab);
            std::vector<const void*> xp(static_cast<std::size_t>(sc.n_rows));
            for (int r = 0; r < sc.n_rows; ++r) {
                quantize_act_row(
                    ActFormat::bf16,
                    x_f32.data() + static_cast<std::size_t>(r) * sc.k,
                    sc.k,
                    x_q.data() + static_cast<std::size_t>(r) * ab);
                xp[static_cast<std::size_t>(r)] = x_q.data() + static_cast<std::size_t>(r) * ab;
            }

            std::vector<float> y(static_cast<std::size_t>(sc.n_rows) * sc.n, 0.0F);
            std::vector<float*> yp(static_cast<std::size_t>(sc.n_rows));
            for (int r = 0; r < sc.n_rows; ++r) {
                yp[static_cast<std::size_t>(r)] = y.data() + static_cast<std::size_t>(r) * sc.n;
            }

            kern.matmul_rows({w.data(), row_bytes, sc.k, 0, sc.n, sc.n_rows, xp.data(), yp.data(), false, nullptr});

            // Spot-check all cols for small case, and 64 strided cols for Qwen4 dims to stay fast.
            const int col_step = sc.n > 64 ? sc.n / 64 : 1;
            std::vector<float> got_sub;
            std::vector<float> ref_sub;
            for (int r = 0; r < sc.n_rows; ++r) {
                for (int c = 0; c < sc.n; c += col_step) {
                    got_sub.push_back(y[static_cast<std::size_t>(r) * sc.n + static_cast<std::size_t>(c)]);
                    ref_sub.push_back(ref_mxfp4_dot(
                        w.data() + static_cast<std::size_t>(c) * row_bytes,
                        row_bytes,
                        sc.k,
                        x_f32.data() + static_cast<std::size_t>(r) * sc.k));
                }
            }
            CHECK(rel_l2(got_sub, ref_sub) <= 1e-2);
            CHECK(max_abs(got_sub, ref_sub) <= 2e-2F);
        }
    }

    TEST_CASE("accumulate flag and partial [c0, c1) with non-multiple-of-4 tail") {
        constexpr int n = 39;
        constexpr int k = 128;
        const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * kBlockBytes;
        const auto w = make_random_mxfp4(n, k, 7);
        const auto x_f32 = make_random_x(2, k, 0.1, 8);
        const std::size_t ab = act_bytes(ActFormat::bf16, k);
        std::vector<std::byte> x_q(2 * ab);
        quantize_act_row(ActFormat::bf16, x_f32.data(), k, x_q.data());
        quantize_act_row(ActFormat::bf16, x_f32.data() + k, k, x_q.data() + ab);
        const void* xp[2] = {x_q.data(), x_q.data() + ab};

        constexpr int c0 = 5;
        constexpr int c1 = 38;
        constexpr int cols = c1 - c0;
        std::vector<float> y_store(2 * cols, 99.0F);
        std::vector<float> y_acc(2 * cols, 3.5F);
        float* yp_store[2] = {y_store.data(), y_store.data() + cols};
        float* yp_acc[2] = {y_acc.data(), y_acc.data() + cols};

        const QuantKernel& kern = QuantRegistry::instance().require(gguf::Type::MXFP4);
        kern.matmul_rows({w.data(), row_bytes, k, c0, c1, 2, xp, yp_store, false, nullptr});
        kern.matmul_rows({w.data(), row_bytes, k, c0, c1, 2, xp, yp_acc, true, nullptr});

        for (std::size_t i = 0; i < y_store.size(); ++i) {
            CHECK(y_acc[i] == doctest::Approx(y_store[i] + 3.5F).epsilon(1e-6));
        }
    }

    TEST_CASE("bit-for-bit identical across batch sizes (1 vs 16) and thread counts (1 vs 16)") {
        constexpr int n = 512;
        constexpr int k = 2048;
        constexpr int n_rows = 16;
        const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * kBlockBytes;
        const auto w = make_random_mxfp4(n, k, 99);
        const auto x_f32 = make_random_x(n_rows, k, 0.05, 101);
        const std::size_t ab = act_bytes(ActFormat::bf16, k);
        std::vector<std::byte> x_q(static_cast<std::size_t>(n_rows) * ab);
        std::vector<const void*> xp(n_rows);
        for (int r = 0; r < n_rows; ++r) {
            quantize_act_row(
                ActFormat::bf16,
                x_f32.data() + static_cast<std::size_t>(r) * k,
                k,
                x_q.data() + static_cast<std::size_t>(r) * ab);
            xp[static_cast<std::size_t>(r)] = x_q.data() + static_cast<std::size_t>(r) * ab;
        }

        const QuantKernel& kern = QuantRegistry::instance().require(gguf::Type::MXFP4);

        std::vector<float> y_batched(static_cast<std::size_t>(n_rows) * n, 0.0F);
        std::vector<float*> yp(n_rows);
        for (int r = 0; r < n_rows; ++r) {
            yp[static_cast<std::size_t>(r)] = y_batched.data() + static_cast<std::size_t>(r) * n;
        }
        kern.matmul_rows({w.data(), row_bytes, k, 0, n, n_rows, xp.data(), yp.data(), false, nullptr});

        std::vector<float> y_single(static_cast<std::size_t>(n_rows) * n, 0.0F);
        for (int r = 0; r < n_rows; ++r) {
            const void* x1[1] = {xp[static_cast<std::size_t>(r)]};
            float* y1[1] = {y_single.data() + static_cast<std::size_t>(r) * n};
            kern.matmul_rows({w.data(), row_bytes, k, 0, n, 1, x1, y1, false, nullptr});
        }
        CHECK(std::memcmp(y_batched.data(), y_single.data(), y_batched.size() * sizeof(float)) == 0);

        auto run_threaded = [&](std::size_t threads) {
            ThreadPool pool(th::pool_options(threads));
            std::vector<float> out(static_cast<std::size_t>(n_rows) * n, 0.0F);
            pool.run(static_cast<std::size_t>(n / 32), [&](std::size_t task, int /*worker*/) {
                const int c0 = static_cast<int>(task) * 32;
                float* y_blk[n_rows];
                for (int r = 0; r < n_rows; ++r) {
                    y_blk[r] = out.data() + static_cast<std::size_t>(r) * n + c0;
                }
                kern.matmul_rows({w.data(), row_bytes, k, c0, c0 + 32, n_rows, xp.data(), y_blk, false, nullptr});
            });
            return out;
        };
        const auto y_1t = run_threaded(1);
        const auto y_16t = run_threaded(16);
        CHECK(std::memcmp(y_1t.data(), y_16t.data(), y_1t.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(y_1t.data(), y_batched.data(), y_1t.size() * sizeof(float)) == 0);
    }
}

}  // namespace
