// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "engram/gguf_table.hpp"
#include "ttiom/engram/policy.hpp"
#include "ttiom/loader/gguf_dequant.hpp"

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

namespace detail {

void decode_row(
    gguf::Type type,
    float scale,
    bool has_scale,
    std::span<const std::byte> raw,
    std::span<float, static_cast<std::size_t>(kRowValues)> scratch,
    std::span<bfloat16> out) {
    constexpr std::size_t n = static_cast<std::size_t>(kRowValues);
    if (out.size() != n) {
        throw std::invalid_argument(
            "decode_row: output has " + std::to_string(out.size()) + " values, expected " + std::to_string(n));
    }
    if (type == gguf::Type::Q8_0) {
        dequantize_q8_0(raw, out);
        return;
    }
    if (type == gguf::Type::BF16) {
        if (raw.size() != n * sizeof(bfloat16)) {
            throw std::invalid_argument(
                "decode_row: BF16 row has " + std::to_string(raw.size()) + " B, expected " +
                std::to_string(n * sizeof(bfloat16)));
        }
        std::memcpy(out.data(), raw.data(), raw.size());
        return;
    }
    gguf::dequantize_row(type, raw, scratch, n);
    if (type == gguf::Type::F8_E4M3 && has_scale) {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = bf16_rne(scratch[i] * scale);
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = bf16_rne(scratch[i]);
        }
    }
}

}  // namespace detail

}  // namespace ttiom::engram
