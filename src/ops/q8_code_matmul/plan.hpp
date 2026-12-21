// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ttiom/ops/q8_code_matmul.hpp"

namespace ttiom::ops::detail {

constexpr std::uint32_t kQ8ScaleCbTileBytes = 4096;  // FP32 scale tile in the compute CB

}  // namespace ttiom::ops::detail
