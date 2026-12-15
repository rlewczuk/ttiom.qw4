// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <array>

#include "quant_test_util.hpp"
#include "ttiom/loader/gguf.hpp"

namespace {

using namespace ttiom;
namespace th = ttiom::test::host;

constexpr std::array<gguf::Type, 5> kLegacyQuantTypes = {
    gguf::Type::Q4_0,
    gguf::Type::Q4_1,
    gguf::Type::Q5_0,
    gguf::Type::Q5_1,
    gguf::Type::Q8_0,
};

TEST_SUITE("quant_legacy") {
    TEST_CASE("matmul_rows accumulate false/true and column slice match gguf::dequantize_row FP32 reference") {
        th::check_matmul_rows(kLegacyQuantTypes, 0x1100ULL);
    }

    TEST_CASE("GgufHostKernel FFN at Qwen4 dims: n_rows=1 vs n_rows=16 accuracy and bit determinism") {
        th::check_ffn_qwen4(kLegacyQuantTypes, 0x3100ULL);
    }
}

}  // namespace
