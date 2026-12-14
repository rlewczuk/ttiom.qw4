// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "ttiom/engram/policy.hpp"

namespace ttiom::engram {

namespace {

constexpr std::size_t kBlock = 32;  // values per Q8_0 block

// fp32 → bf16, round to nearest even; NaN stays a (quiet) NaN, which the plain carry could turn into infinity.
bfloat16 bf16_rne(float v) {
    const auto u = std::bit_cast<std::uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return std::bit_cast<bfloat16>(static_cast<std::uint16_t>((u >> 16) | 0x0040u));
    }
    return std::bit_cast<bfloat16>(static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16));
}

// IEEE fp16 bits → fp32, exact: subnormals, ±0, infinities and NaNs included.
float fp16_to_fp32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0) {
        const float v = std::ldexp(static_cast<float>(m), -24);  // m · 2^-24, exact
        return sign ? -v : v;
    }
    if (e == 31) {
        return std::bit_cast<float>(sign | 0x7F800000u | (m << 13));
    }
    return std::bit_cast<float>(sign | ((e + 112) << 23) | (m << 13));
}

}  // namespace

void dequantize_q8_0(std::span<const std::byte> row, std::span<bfloat16> out) {
    constexpr std::size_t block_bytes = 2 + kBlock;
    const std::size_t n = out.size();
    if (n % kBlock != 0 || row.size() != n / kBlock * block_bytes) {
        throw std::invalid_argument(
            "dequantize_q8_0: " + std::to_string(row.size()) + " B into " + std::to_string(n) +
            " values, not a multiple of 32 values in blocks of 34 B");
    }
    for (std::size_t b = 0; b < n / kBlock; ++b) {
        const std::byte* block = row.data() + b * block_bytes;
        const float d = fp16_to_fp32(
            static_cast<std::uint16_t>(std::to_integer<unsigned>(block[0]) | std::to_integer<unsigned>(block[1]) << 8));
        for (std::size_t i = 0; i < kBlock; ++i) {
            const auto q = static_cast<std::int8_t>(std::to_integer<std::uint8_t>(block[2 + i]));
            out[b * kBlock + i] = bf16_rne(static_cast<float>(q) * d);
        }
    }
}

}  // namespace ttiom::engram
