// SPDX-License-Identifier: Apache-2.0

#pragma once

// Synthetic inputs shared by the dense bfp8_b host and device tests (test_dense_gguf_host,
// test_dense_gguf_upload) so both oracles pack the same edge values.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "ttiom/loader/gguf.hpp"

namespace ttiom::test::dense {

inline std::uint16_t fixture_f32_to_f16(float v) {
    if (v == 0.0f) {
        return 0U;
    }
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    const std::uint16_t sign = static_cast<std::uint16_t>((b >> 16) & 0x8000U);
    const int exp = static_cast<int>((b >> 23) & 0xFFU) - 127 + 15;
    const std::uint32_t mant = (b >> 13) & 0x3FFU;
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | mant);
}

inline std::uint16_t fixture_f32_to_bf16(float v) {
    if (v == 0.0f) {
        return 0U;
    }
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    const std::uint16_t h = static_cast<std::uint16_t>((b + 0x7FFFU + ((b >> 16) & 1U)) >> 16);
    return h == 0x8000U ? std::uint16_t{0} : h;
}

// Asymmetric multi-tile FP32 rows [valid_n, K]: zero, subnormal, saturation, ties (even and odd q),
// signed values, exponent boundaries and mixed magnitudes.
inline std::vector<float> make_asymmetric_rows(std::uint32_t K, std::uint32_t valid_n) {
    std::vector<float> rows(std::size_t{valid_n} * K, 0.0f);
    for (std::uint32_t n = 0; n < valid_n; ++n) {
        for (std::uint32_t k = 0; k < K; ++k) {
            rows[std::size_t{n} * K + k] =
                static_cast<float>(static_cast<int>((n * 17U + k * 29U) % 127U) - 63) * 0.0625f;
        }
    }
    const auto set = [&](std::uint32_t n, std::uint32_t k, float v) {
        if (n < valid_n && k < K) {
            rows[std::size_t{n} * K + k] = v;
        }
    };
    const auto set_bits = [&](std::uint32_t n, std::uint32_t k, std::uint32_t bits) {
        set(n, k, std::bit_cast<float>(bits));
    };
    // k=0: a whole zero group (face 0, column half 0).
    for (std::uint32_t n = 0; n < 16U; ++n) {
        set(n, 0U, 0.0f);
    }
    // k=1: minimum normal exponent shared; one subnormal lane is flushed to code 0.
    for (std::uint32_t n = 0; n < 16U; ++n) {
        set_bits(n, 1U, n == 7U ? 0x00080000U : 0x00800000U);
    }
    // k=2: maximum finite exponent overflows the 7-bit magnitude and saturates at 127.
    for (std::uint32_t n = 0; n < 16U; ++n) {
        set_bits(n, 2U, 0x7F7FFFFFU);
    }
    // k=3: ties at the 7-bit boundary round to even; a value above the tie rounds up; sign is kept.
    for (std::uint32_t n = 0; n < 16U; ++n) {
        const std::uint32_t phase = n % 4U;
        if (phase == 0U) {
            set(n, 3U, 1.0f);
        } else if (phase == 1U) {
            set(n, 3U, 1.0078125f);
        } else if (phase == 2U) {
            set(n, 3U, -1.0078125f);
        } else {
            set_bits(n, 3U, 0x3F810001U);
        }
    }
    // k=4: mixed magnitudes with exponent differences past 32 (flushed) and signed values.
    for (std::uint32_t n = 0; n < 16U; ++n) {
        switch (n % 6U) {
            case 0: set(n, 4U, 1.0f); break;
            case 1: set_bits(n, 4U, 0x71800000U); break;                    // 2^100
            case 2: set(n, 4U, -std::bit_cast<float>(0x30800000U)); break;  // -2^-30
            case 3: set(n, 4U, 0.0f); break;
            case 4: set(n, 4U, -0.0f); break;
            default: set_bits(n, 4U, 0x28800000U); break;  // 2^-46
        }
    }
    // k=5: all subnormal/zero group (shared exponent 0, every code 0).
    for (std::uint32_t n = 0; n < 16U; ++n) {
        set_bits(n, 5U, n % 2U == 0U ? 0x00080000U : 0x80000000U);
    }
    // k=6: ties at an odd quantum (q = 65 -> round to even 66) with sign kept, positive and negative.
    for (std::uint32_t n = 0; n < 16U; ++n) {
        set(n, 6U, n % 2U == 0U ? 1.0234375f : -1.0234375f);  // 0x3F830000 / 0xBF830000: q = 65.5
    }
    return rows;
}

// Encodes valid zero-free / finite payloads for representative quant types (width must be 256).
inline std::vector<std::byte> make_quant_payload(ttiom::gguf::Type type, std::uint32_t vocab, std::uint32_t width) {
    using ttiom::gguf::Type;
    const auto tr = ttiom::gguf::traits(type);
    const std::size_t row_bytes = (width / tr.block_elems) * tr.block_bytes;
    std::vector<std::byte> buf(std::size_t{vocab} * row_bytes, std::byte{0});
    if (type == Type::MXFP4) {
        // E8M0 scale = 127 (2^0 = 1.0), nibbles = 0x21 (elements 1.0, 2.0) etc.
        for (std::size_t b = 0; b < buf.size(); b += 17) {
            buf[b] = static_cast<std::byte>(127);
            for (std::size_t j = 1; j < 17; ++j) {
                buf[b + j] = static_cast<std::byte>(((b + j) & 0x7U) | ((((b + j + 1) & 0x7U)) << 4));
            }
        }
    } else if (type == Type::Q8_0) {
        // f16 scale = 0.25f (0x3400), followed by 32 int8 quants.
        const std::uint16_t d = fixture_f32_to_f16(0.25f);
        for (std::size_t b = 0; b < buf.size(); b += 34) {
            std::memcpy(buf.data() + b, &d, 2);
            for (std::size_t j = 0; j < 32; ++j) {
                buf[b + 2 + j] = static_cast<std::byte>(static_cast<std::int8_t>(static_cast<int>(j) - 16));
            }
        }
    } else if (type == Type::BF16) {
        for (std::size_t i = 0; i < buf.size() / 2; ++i) {
            const std::uint16_t h =
                fixture_f32_to_bf16(static_cast<float>(static_cast<int>((i * 37U) % 65U) - 32) * 0.125f);
            std::memcpy(buf.data() + (i * 2), &h, 2);
        }
    } else if (type == Type::Q4_K) {
        // f16 d = 0.5f, f16 dmin = 0.125f, scales & qs non-zero.
        const std::uint16_t d = fixture_f32_to_f16(0.5f);
        const std::uint16_t dmin = fixture_f32_to_f16(0.125f);
        for (std::size_t b = 0; b < buf.size(); b += 144) {
            std::memcpy(buf.data() + b, &d, 2);
            std::memcpy(buf.data() + b + 2, &dmin, 2);
            for (std::size_t j = 4; j < 144; ++j) {
                buf[b + j] = static_cast<std::byte>((b + j) & 0x3FU);
            }
        }
    } else if (type == Type::Q5_K) {
        // f16 d = 0.5f, f16 dmin = 0.125f, 12 scale bytes, 32 qh bytes, 128 qs bytes.
        const std::uint16_t d = fixture_f32_to_f16(0.5f);
        const std::uint16_t dmin = fixture_f32_to_f16(0.125f);
        for (std::size_t b = 0; b < buf.size(); b += 176) {
            std::memcpy(buf.data() + b, &d, 2);
            std::memcpy(buf.data() + b + 2, &dmin, 2);
            for (std::size_t j = 4; j < 176; ++j) {
                buf[b + j] = static_cast<std::byte>((b + j * 3U) & 0xFFU);
            }
        }
    } else if (type == Type::Q6_K) {
        // 128 ql, 64 qh, 16 scales (int8), 2 f16 d at offset 208.
        const std::uint16_t d = fixture_f32_to_f16(0.125f);
        for (std::size_t b = 0; b < buf.size(); b += 210) {
            for (std::size_t j = 0; j < 192; ++j) {
                buf[b + j] = static_cast<std::byte>((b + j * 7) & 0xFFU);
            }
            for (std::size_t j = 192; j < 208; ++j) {
                buf[b + j] = static_cast<std::byte>(static_cast<std::int8_t>(2));
            }
            std::memcpy(buf.data() + b + 208, &d, 2);
        }
    }
    return buf;
}

}  // namespace ttiom::test::dense
