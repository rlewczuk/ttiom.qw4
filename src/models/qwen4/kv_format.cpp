// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/kv_format.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

#include "ttiom/dense/step.hpp"
#include "ttiom/engine/config.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::string_view kKey = "qwen4.kv_format";

KvFormat parse(std::string_view value) {
    if (value == "bfp8_b") {
        return {.dtype = ttnn::DataType::BFLOAT8_B, .format = 2};
    }
    if (value == "bf16") {
        return {.dtype = ttnn::DataType::BFLOAT16, .format = 3};
    }
    throw std::invalid_argument(std::string(kKey) + ": \"" + std::string(value) + "\" is not bfp8_b or bf16");
}

}  // namespace

KvFormat kv_format(const dense::Config& config) { return parse(config.kv_format); }

KvFormat kv_format(const engine::Config& config) { return parse(config.get_string(kKey)); }

}  // namespace ttiom::models::qwen4
