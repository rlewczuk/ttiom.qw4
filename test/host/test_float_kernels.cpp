// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "host_test.hpp"
#include "synthetic.hpp"
#include "ttiom/host/quant_registry.hpp"
#include "ttiom/loader/gguf_dequant.hpp"

namespace {

using namespace ttiom;
using namespace ttiom::host;
namespace th = ttiom::test::host;

std::uint16_t fp32_to_bf16(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const std::uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(u >> 16U);
}

std::uint16_t fp32_to_fp16(float f) {
    constexpr float scale_to_inf = 0x1.0p+112F;
    constexpr float scale_to_zero = 0x1.0p-110F;
    float base = (std::fabs(f) * scale_to_inf) * scale_to_zero;

    std::uint32_t w = 0;
    std::memcpy(&w, &f, sizeof(w));
    const std::uint32_t shl1_w = w + w;
    const std::uint32_t sign = w & 0x80000000U;
    std::uint32_t bias = shl1_w & 0xFF000000U;
    if (bias < 0x71000000U) {
        bias = 0x71000000U;
    }

    const std::uint32_t shifted = (bias >> 1U) + 0x07800000U;
    float shifted_f = 0.0F;
    std::memcpy(&shifted_f, &shifted, sizeof(shifted_f));
    base = shifted_f + base;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &base, sizeof(bits));
    const std::uint32_t exp_bits = (bits >> 13U) & 0x00007C00U;
    const std::uint32_t mantissa_bits = bits & 0x00000FFFU;
    const std::uint32_t nonsign = exp_bits + mantissa_bits;
    return static_cast<std::uint16_t>((sign >> 16U) | (shl1_w > 0xFF000000U ? 0x7E00U : nonsign));
}

std::vector<std::byte> make_random_weights(gguf::Type type, int n, int k, double scale, std::uint64_t seed) {
    th::Rng rng(seed);
    const std::size_t row_bytes = static_cast<std::size_t>(k) * 2;
    std::vector<std::byte> buf(static_cast<std::size_t>(n) * row_bytes);
    for (int r = 0; r < n; ++r) {
        auto* dst = reinterpret_cast<std::uint16_t*>(buf.data() + static_cast<std::size_t>(r) * row_bytes);
        for (int c = 0; c < k; ++c) {
            const auto v = static_cast<float>(rng.uniform(-scale, scale));
            dst[c] = (type == gguf::Type::BF16) ? fp32_to_bf16(v) : fp32_to_fp16(v);
        }
    }
    return buf;
}

std::vector<float> make_random_x(int n_rows, int k, double scale, std::uint64_t seed) {
    th::Rng rng(seed);
    std::vector<float> x(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(k));
    for (float& v : x) {
        v = static_cast<float>(rng.uniform(-scale, scale));
    }
    return x;
}

float ref_dot(gguf::Type type, const std::byte* row_ptr, std::size_t row_bytes, int k, const float* act) {
    std::vector<float> w(static_cast<std::size_t>(k));
    gguf::dequantize_row(type, {row_ptr, row_bytes}, w, static_cast<std::size_t>(k));
    double acc = 0.0;
    for (int i = 0; i < k; ++i) {
        acc += static_cast<double>(w[static_cast<std::size_t>(i)]) * static_cast<double>(act[i]);
    }
    return static_cast<float>(acc);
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

void check_float_kernel(gguf::Type type, double max_rel, float max_abs_bound) {
    struct ShapeCase {
        int n;
        int k;
        int n_rows;
    };
    const std::array<ShapeCase, 3> cases = {{
        {.n = 39, .k = 128, .n_rows = 1},
        {.n = 512, .k = 2048, .n_rows = 1},
        {.n = 512, .k = 2048, .n_rows = 16},
    }};

    const QuantKernel& kern = QuantRegistry::instance().require(type);
    for (const auto& sc : cases) {
        const std::size_t row_bytes = static_cast<std::size_t>(sc.k) * 2;
        const double w_scale = 0.5;
        const double x_scale = std::sqrt(3.0 / static_cast<double>(sc.k));
        const auto w = make_random_weights(type, sc.n, sc.k, w_scale, 200 + static_cast<std::uint64_t>(sc.n_rows));
        const auto x_f32 = make_random_x(sc.n_rows, sc.k, x_scale, 300);

        const std::size_t ab = act_bytes(kern.act_format, sc.k);
        std::vector<std::byte> x_q(static_cast<std::size_t>(sc.n_rows) * ab);
        std::vector<const void*> xp(static_cast<std::size_t>(sc.n_rows));
        for (int r = 0; r < sc.n_rows; ++r) {
            quantize_act_row(
                kern.act_format,
                x_f32.data() + static_cast<std::size_t>(r) * sc.k,
                sc.k,
                x_q.data() + static_cast<std::size_t>(r) * ab);
            xp[static_cast<std::size_t>(r)] = x_q.data() + static_cast<std::size_t>(r) * ab;
        }

        std::vector<float> y(static_cast<std::size_t>(sc.n_rows) * sc.n, -77.0F);
        std::vector<float*> yp(static_cast<std::size_t>(sc.n_rows));
        for (int r = 0; r < sc.n_rows; ++r) {
            yp[static_cast<std::size_t>(r)] = y.data() + static_cast<std::size_t>(r) * sc.n;
        }

        kern.matmul_rows({w.data(), row_bytes, sc.k, 0, sc.n, sc.n_rows, xp.data(), yp.data(), false, nullptr});

        const int col_step = sc.n > 64 ? sc.n / 64 : 1;
        std::vector<float> got_sub;
        std::vector<float> ref_sub;
        for (int r = 0; r < sc.n_rows; ++r) {
            for (int c = 0; c < sc.n; c += col_step) {
                got_sub.push_back(y[static_cast<std::size_t>(r) * sc.n + static_cast<std::size_t>(c)]);
                ref_sub.push_back(ref_dot(
                    type,
                    w.data() + static_cast<std::size_t>(c) * row_bytes,
                    row_bytes,
                    sc.k,
                    x_f32.data() + static_cast<std::size_t>(r) * sc.k));
            }
        }
        CHECK(rel_l2(got_sub, ref_sub) <= max_rel);
        if (max_abs_bound > 0.0F) {
            CHECK(max_abs(got_sub, ref_sub) <= max_abs_bound);
        }

        // Bitwise identical for n_rows = 1 vs n_rows = 16.
        if (sc.n_rows == 16) {
            std::vector<float> y_single(static_cast<std::size_t>(sc.n_rows) * sc.n, 0.0F);
            for (int r = 0; r < sc.n_rows; ++r) {
                const void* x1[1] = {xp[static_cast<std::size_t>(r)]};
                float* y1[1] = {y_single.data() + static_cast<std::size_t>(r) * sc.n};
                kern.matmul_rows({w.data(), row_bytes, sc.k, 0, sc.n, 1, x1, y1, false, nullptr});
            }
            CHECK(std::memcmp(y.data(), y_single.data(), y.size() * sizeof(float)) == 0);
        }
    }

    // accumulate = false overwrites, accumulate = true adds, with non-multiple-of-4 tail.
    constexpr int n = 39;
    constexpr int k = 128;
    const std::size_t row_bytes = static_cast<std::size_t>(k) * 2;
    const auto w = make_random_weights(type, n, k, 0.5, 400);
    const auto x_f32 = make_random_x(2, k, 0.1, 401);
    const std::size_t ab = act_bytes(kern.act_format, k);
    std::vector<std::byte> x_q(2 * ab);
    quantize_act_row(kern.act_format, x_f32.data(), k, x_q.data());
    quantize_act_row(kern.act_format, x_f32.data() + k, k, x_q.data() + ab);
    const void* xp[2] = {x_q.data(), x_q.data() + ab};

    constexpr int c0 = 5;
    constexpr int c1 = 38;
    constexpr int cols = c1 - c0;
    std::vector<float> y_store(2 * cols, 99.0F);
    std::vector<float> y_acc(2 * cols, 2.25F);
    float* yp_store[2] = {y_store.data(), y_store.data() + cols};
    float* yp_acc[2] = {y_acc.data(), y_acc.data() + cols};

    kern.matmul_rows({w.data(), row_bytes, k, c0, c1, 2, xp, yp_store, false, nullptr});
    kern.matmul_rows({w.data(), row_bytes, k, c0, c1, 2, xp, yp_acc, true, nullptr});
    for (std::size_t i = 0; i < y_store.size(); ++i) {
        CHECK(y_acc[i] == doctest::Approx(y_store[i] + 2.25F).epsilon(1e-6));
    }
}

TEST_SUITE("float_kernels") {
    TEST_CASE("BF16 kernel matches FP32 reference, accumulate, and is batch-deterministic") {
        check_float_kernel(gguf::Type::BF16, 1e-2, 2e-2F);
    }

    TEST_CASE("F16 kernel matches FP32 reference within 1e-5, accumulate, and is batch-deterministic") {
        check_float_kernel(gguf::Type::F16, 1e-5, 0.0F);
    }
}

}  // namespace
