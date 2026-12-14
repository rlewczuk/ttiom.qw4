// SPDX-License-Identifier: Apache-2.0

// Host bf16 conversion and rounding helpers for DEVEXP, MOE, and ops tests.

#pragma once

#include <cstdint>

namespace ttiom::test::devexp {

float bf16_to_float(std::uint16_t bits);
// Round to nearest even (NaN is outside the contract).
std::uint16_t float_to_bf16(float value);
float round_bf16(float value);

}  // namespace ttiom::test::devexp
