// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <array>

#include "quant_test_util.hpp"
#include "ttiom/loader/gguf.hpp"

namespace {

using namespace ttiom;
namespace th = ttiom::test::host;

constexpr std::array<gguf::Type, 5> kKQuantTypes = {
    gguf::Type::Q2_K,
    gguf::Type::Q3_K,
    gguf::Type::Q4_K,
    gguf::Type::Q5_K,
    gguf::Type::Q6_K,
};

TEST_SUITE("quant_k") {
    TEST_CASE("matmul_rows accumulate false/true and column slice match gguf::dequantize_row FP32 reference") {
        th::check_matmul_rows(kKQuantTypes, 0x5100ULL);
    }

    TEST_CASE("GgufHostKernel FFN at Qwen4 dims: n_rows=1 vs n_rows=16 accuracy and bit determinism") {
        th::check_ffn_qwen4(kKQuantTypes, 0x7100ULL);
    }

    TEST_CASE("mixed-quant GgufHostKernel combining q8_k, q8_0, and q8_1 matches FP32 reference") {
        // gate = Q4_K (q8_k), up = Q8_0 (q8_0), down = Q4_1 (q8_1)
        th::check_ffn_qwen4({gguf::Type::Q4_K, gguf::Type::Q8_0, gguf::Type::Q4_1}, 0x9100ULL);
    }
}

}  // namespace
