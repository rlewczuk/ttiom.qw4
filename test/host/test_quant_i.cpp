// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <array>

#include "quant_test_util.hpp"
#include "ttiom/loader/gguf.hpp"

namespace {

using namespace ttiom;
namespace th = ttiom::test::host;

constexpr std::array<gguf::Type, 5> kIQuantTypes = {
    gguf::Type::IQ1_S,
    gguf::Type::IQ1_M,
    gguf::Type::IQ3_S,
    gguf::Type::IQ4_XS,
    gguf::Type::IQ4_NL,
};

TEST_SUITE("quant_i") {
    TEST_CASE("matmul_rows accumulate false/true and column slice match gguf::dequantize_row FP32 reference") {
        th::check_matmul_rows(kIQuantTypes, 0xA100ULL);
    }

    TEST_CASE("GgufHostKernel FFN at Qwen4 dims: n_rows=1 vs n_rows=16 accuracy and bit determinism") {
        th::check_ffn_qwen4(kIQuantTypes, 0xC100ULL);
    }
}

}  // namespace
