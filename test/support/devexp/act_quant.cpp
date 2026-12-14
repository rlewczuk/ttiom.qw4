// SPDX-License-Identifier: Apache-2.0

#include "act_quant.hpp"

#include <bit>

namespace ttiom::test::devexp {

float bf16_to_float(std::uint16_t bits) { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16); }

std::uint16_t float_to_bf16(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t rounding = 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>((bits + rounding) >> 16);
}

float round_bf16(float value) { return bf16_to_float(float_to_bf16(value)); }

}  // namespace ttiom::test::devexp
