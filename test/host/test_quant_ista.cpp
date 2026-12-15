// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "host/kernels.hpp"
#include "host_test.hpp"
#include "quant_test_util.hpp"
#include "synthetic.hpp"
#include "ttiom/host/quant_registry.hpp"
#include "ttiom/loader/gguf.hpp"

namespace {

using namespace ttiom;
using namespace ttiom::host;
namespace th = ttiom::test::host;

constexpr std::array<gguf::Type, 4> kIstaQuantTypes = {
    gguf::Type::IQ2_XXS,
    gguf::Type::IQ2_XS,
    gguf::Type::IQ2_S,
    gguf::Type::IQ3_XXS,
};

struct ForceGgmlGuard {
    explicit ForceGgmlGuard(bool on) { detail::force_ggml_vec_dots(on); }
    ~ForceGgmlGuard() { detail::force_ggml_vec_dots(false); }
    ForceGgmlGuard(const ForceGgmlGuard&) = delete;
    ForceGgmlGuard& operator=(const ForceGgmlGuard&) = delete;
};

struct ForcePathGuard {
    explicit ForcePathGuard(detail::Path p) { detail::force_path(p); }
    ~ForcePathGuard() { detail::force_path(detail::Path::by_rows); }
    ForcePathGuard(const ForcePathGuard&) = delete;
    ForcePathGuard& operator=(const ForcePathGuard&) = delete;
};

TEST_SUITE("quant_ista") {
    TEST_CASE("matmul_rows: iq_avx512 matches ggml bit-for-bit, tiled <= 1e-4, and FP32 ref <= 2e-2") {
        const auto& reg = QuantRegistry::instance();
        constexpr int n_cols = 128;
        constexpr int c0 = 64;
        constexpr int c1 = 128;
        constexpr int slice = c1 - c0;
        constexpr int n_k = 512;
        constexpr int n_rows = 4;
        constexpr int guard = 8;
        constexpr float kSentinel = -12345.5F;
        constexpr float kInit = 3.25F;

        for (const gguf::Type type : kIstaQuantTypes) {
            CAPTURE(gguf::type_name(type));
            const QuantKernel& kern = reg.require(type);
            const auto tr = gguf::traits(type);
            const std::size_t row_bytes = static_cast<std::size_t>(n_k) / tr.block_elems * tr.block_bytes;
            const auto weights =
                th::make_weight_matrix(type, n_cols, n_k, 0xE100ULL + static_cast<std::uint64_t>(type));
            th::AlignedScratch ws(kern.workspace_bytes);

            th::Rng rng(0xF100ULL + static_cast<std::uint64_t>(type));
            std::vector<float> x_fp32(static_cast<std::size_t>(n_rows) * n_k);
            for (float& v : x_fp32) {
                v = static_cast<float>(rng.normal());
            }

            const std::size_t x_row_b = act_bytes(kern.act_format, n_k);
            std::vector<std::byte> x_q(static_cast<std::size_t>(n_rows) * x_row_b);
            std::vector<const void*> x_ptrs(static_cast<std::size_t>(n_rows));
            for (int r = 0; r < n_rows; ++r) {
                std::byte* dst = x_q.data() + static_cast<std::size_t>(r) * x_row_b;
                quantize_act_row(kern.act_format, x_fp32.data() + static_cast<std::size_t>(r) * n_k, n_k, dst);
                x_ptrs[static_cast<std::size_t>(r)] = dst;
            }

            const auto want = th::ref_matmul_fp32(type, weights.data(), row_bytes, n_k, c0, c1, x_fp32.data(), n_rows);

            auto run_slice = [&](bool accumulate) {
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
                for (int r = 0; r < n_rows; ++r) {
                    const float* base = y_buf.data() + static_cast<std::size_t>(r) * stride;
                    for (int g = 0; g < guard; ++g) {
                        CHECK(base[g] == kSentinel);
                        CHECK(base[guard + slice + g] == kSentinel);
                    }
                    for (int j = 0; j < slice; ++j) {
                        got[static_cast<std::size_t>(r) * slice + static_cast<std::size_t>(j)] = base[guard + j];
                    }
                }
                return got;
            };

            for (const bool accumulate : {false, true}) {
                CAPTURE(accumulate);
                const std::vector<float> y_avx512 = run_slice(accumulate);

                std::vector<float> y_ggml;
                {
                    ForceGgmlGuard ggml_guard(true);
                    y_ggml = run_slice(accumulate);
                }
                CHECK(th::same_bits(y_avx512, y_ggml));

                std::vector<float> y_tiled;
                {
                    ForcePathGuard path_guard(detail::Path::tiled);
                    y_tiled = run_slice(accumulate);
                }
                std::vector<double> avx512_d(y_avx512.begin(), y_avx512.end());
                CHECK(th::rel_l2(y_tiled.data(), avx512_d.data(), y_tiled.size()) <= 1e-4);

                std::vector<double> expected = want;
                if (accumulate) {
                    for (double& v : expected) {
                        v += static_cast<double>(kInit);
                    }
                }
                CHECK(th::rel_l2(y_avx512.data(), expected.data(), y_avx512.size()) <= 2e-2);
            }
        }
    }

    TEST_CASE("GgufHostKernel FFN at Qwen4 dims: n_rows=1 vs n_rows=16 accuracy and bit determinism") {
        th::check_ffn_qwen4(kIstaQuantTypes, 0x157A0001ULL);
    }
}

}  // namespace
