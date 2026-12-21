// SPDX-License-Identifier: Apache-2.0

#include "ops/q8_code_matmul/plan.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

#include "ops/dense_stream/plan.hpp"

namespace ttiom::ops {

namespace {

std::uint16_t read_u16_le(const std::byte* p) {
    return static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[0])) |
           static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[1]) << 8U);
}

void write_u16_le(std::byte* p, std::uint16_t v) {
    p[0] = static_cast<std::byte>(v & 0xFFU);
    p[1] = static_cast<std::byte>((v >> 8U) & 0xFFU);
}

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
    float f = 0.0F;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool is_finite_bf16(std::uint16_t bits) { return (bits & 0x7F80U) != 0x7F80U; }

std::optional<Q8CodeError> validate_code_group(const std::int8_t* q16) {
    bool has_min = false;
    for (int k = 0; k < 16; ++k) {
        if (q16[k] == -128) {
            has_min = true;
            break;
        }
    }
    if (!has_min) {
        return std::nullopt;
    }
    for (int k = 0; k < 16; ++k) {
        if ((static_cast<unsigned>(static_cast<int>(q16[k])) & 1U) != 0U) {
            return Q8CodeError::NonRepresentableGroup;
        }
    }
    return std::nullopt;
}

// Encodes a logical 32x32 int8 tile (i = K local, j = N local, row-major) into one 1,088 B bfp8_b kn tile.
std::optional<Q8CodeError> encode_code_tile(const std::int8_t* codes, std::byte* tile) {
    std::memset(tile, 0, kQ8CodeTileBytes);
    for (std::uint32_t f = 0; f < 4; ++f) {
        const std::uint32_t j_base = 16U * (f & 1U);
        for (std::uint32_t fr = 0; fr < 16; ++fr) {
            const std::uint32_t i = 16U * (f >> 1U) + fr;
            std::int8_t group[16];
            bool all_zero = true;
            bool has_min = false;
            for (std::uint32_t fc = 0; fc < 16; ++fc) {
                const std::int8_t q = codes[i * 32U + j_base + fc];
                group[fc] = q;
                all_zero = all_zero && q == 0;
                has_min = has_min || q == -128;
            }
            if (has_min) {
                if (const auto err = validate_code_group(group)) {
                    return err;
                }
            }
            const std::uint8_t exp = all_zero ? 0U : (has_min ? kQ8CodeExponentTwo : kQ8CodeExponentOne);
            tile[16U * f + fr] = static_cast<std::byte>(exp);
            if (all_zero) {
                continue;
            }
            for (std::uint32_t fc = 0; fc < 16; ++fc) {
                const int q = group[fc];
                int mag = q < 0 ? -q : q;
                if (has_min) {
                    mag >>= 1;
                }
                const std::uint8_t byte = static_cast<std::uint8_t>((q < 0 ? 0x80U : 0U) | (mag & 0x7FU));
                tile[64U + 256U * f + 16U * fr + fc] = static_cast<std::byte>(byte);
            }
        }
    }
    return std::nullopt;
}

}  // namespace

void pack_q8_code_scales_bank_local_inplace(
    std::span<std::byte> strips, std::uint32_t kt, std::uint32_t nt, std::uint32_t banks) {
    pack_bank_local_nmajor_inplace(strips, kQ8ScaleStripBytes, kt, nt, banks);
}

std::optional<Q8CodeError> pack_q8_0_bank_local(
    std::span<const std::byte> raw_blocks,
    std::uint32_t k,
    std::uint32_t n,
    std::uint32_t banks,
    std::span<std::byte> code,
    std::span<std::byte> scale) {
    if (k == 0 || n == 0 || k % kQ8CodeTile != 0 || n % kQ8CodeTile != 0 || banks == 0) {
        return Q8CodeError::BadSize;
    }
    const Q8CodeGeometry geom = q8_code_geometry(k, n, banks);
    if (raw_blocks.size() != std::size_t{n} * geom.kt * kQ8BlockBytes || code.size() != geom.padded_code_bytes ||
        scale.size() != geom.padded_scale_bytes) {
        return Q8CodeError::BadSize;
    }

    // Validation pass: every face-row group with -128 must have all-even codes.
    for (std::uint32_t kt_i = 0; kt_i < geom.kt; ++kt_i) {
        for (std::uint32_t nt_i = 0; nt_i < geom.nt; ++nt_i) {
            for (std::uint32_t f = 0; f < 4; ++f) {
                const std::uint32_t j_base = nt_i * 32U + 16U * (f & 1U);
                for (std::uint32_t fr = 0; fr < 16; ++fr) {
                    const std::uint32_t i = 16U * (f >> 1U) + fr;
                    std::int8_t group[16];
                    bool has_min = false;
                    for (std::uint32_t fc = 0; fc < 16; ++fc) {
                        const std::size_t block_idx = std::size_t{j_base + fc} * geom.kt + kt_i;
                        const std::byte* block = raw_blocks.data() + block_idx * kQ8BlockBytes;
                        const std::int8_t q = std::bit_cast<std::int8_t>(static_cast<std::uint8_t>(block[2U + i]));
                        group[fc] = q;
                        has_min = has_min || q == -128;
                    }
                    if (has_min) {
                        if (const auto err = validate_code_group(group)) {
                            return err;
                        }
                    }
                }
            }
        }
    }

    std::memset(
        code.data() + std::size_t{geom.useful_tiles} * kQ8CodeTileBytes,
        0,
        (geom.padded_tiles - geom.useful_tiles) * kQ8CodeTileBytes);
    std::memset(
        scale.data() + std::size_t{geom.useful_tiles} * kQ8ScaleStripBytes,
        0,
        (geom.padded_tiles - geom.useful_tiles) * kQ8ScaleStripBytes);

    for (std::uint32_t kt_i = 0; kt_i < geom.kt; ++kt_i) {
        for (std::uint32_t nt_i = 0; nt_i < geom.nt; ++nt_i) {
            const std::size_t tile_idx = std::size_t{kt_i} * geom.nt + nt_i;
            std::int8_t codes_j[1024];
            std::byte* strip = scale.data() + tile_idx * kQ8ScaleStripBytes;
            for (std::uint32_t j = 0; j < 32; ++j) {
                const std::size_t block_idx = std::size_t{nt_i * 32U + j} * geom.kt + kt_i;
                const std::byte* block = raw_blocks.data() + block_idx * kQ8BlockBytes;
                write_u16_le(strip + j * 2U, read_u16_le(block));
                std::memcpy(&codes_j[j * 32U], block + 2, 32);
            }
            // Transpose from [j (N), i (K)] to the tile's [i (K), j (N)] order.
            std::int8_t codes_ij[1024];
            for (std::uint32_t j = 0; j < 32; ++j) {
                for (std::uint32_t i = 0; i < 32; ++i) {
                    codes_ij[i * 32U + j] = codes_j[j * 32U + i];
                }
            }
            const auto err = encode_code_tile(codes_ij, code.data() + tile_idx * kQ8CodeTileBytes);
            if (err) {
                return err;  // unreachable after validation, kept for safety
            }
        }
    }

    pack_bank_local_nmajor_inplace(code, kQ8CodeTileBytes, geom.kt, geom.nt, geom.banks);
    pack_q8_code_scales_bank_local_inplace(scale, geom.kt, geom.nt, geom.banks);
    return std::nullopt;
}

std::optional<Q8CodeError> pack_bf16_bank_local(
    std::span<const std::uint16_t> bf16_kn,
    std::uint32_t k,
    std::uint32_t n,
    std::uint32_t banks,
    std::span<std::byte> code,
    std::span<std::byte> scale) {
    if (k == 0 || n == 0 || k % kQ8CodeTile != 0 || n % kQ8CodeTile != 0 || banks == 0) {
        return Q8CodeError::BadSize;
    }
    const Q8CodeGeometry geom = q8_code_geometry(k, n, banks);
    if (bf16_kn.size() != std::size_t{k} * n || code.size() != geom.padded_code_bytes ||
        scale.size() != geom.padded_scale_bytes) {
        return Q8CodeError::BadSize;
    }

    std::vector<std::uint16_t> d_bits(std::size_t{geom.useful_tiles} * 32U, 0U);
    for (std::uint32_t kt_i = 0; kt_i < geom.kt; ++kt_i) {
        for (std::uint32_t nt_i = 0; nt_i < geom.nt; ++nt_i) {
            const std::size_t tile_idx = std::size_t{kt_i} * geom.nt + nt_i;
            for (std::uint32_t j = 0; j < 32; ++j) {
                const std::uint32_t n_glob = nt_i * 32U + j;
                float amax = 0.0F;
                for (std::uint32_t i = 0; i < 32; ++i) {
                    const std::uint16_t h = bf16_kn[std::size_t{kt_i * 32U + i} * n + n_glob];
                    if (!is_finite_bf16(h)) {
                        return Q8CodeError::NonFinite;
                    }
                    const float v = bf16_to_float(h);
                    const float av = std::fabs(v);
                    if (av > amax) {
                        amax = av;
                    }
                }
                if (amax == 0.0F) {
                    d_bits[tile_idx * 32U + j] = 0U;
                    continue;
                }
                const float d = amax / 127.0F;
                const std::uint16_t bits = q8_narrow_binary16_rne(d);
                if ((bits & 0x7FFFU) >= 0x7C00U) {
                    return Q8CodeError::ScaleOverflow;
                }
                if ((bits & 0x7FFFU) == 0U) {
                    return Q8CodeError::ScaleUnderflow;
                }
                d_bits[tile_idx * 32U + j] = bits;
            }
        }
    }

    std::memset(
        code.data() + std::size_t{geom.useful_tiles} * kQ8CodeTileBytes,
        0,
        (geom.padded_tiles - geom.useful_tiles) * kQ8CodeTileBytes);
    std::memset(
        scale.data() + std::size_t{geom.useful_tiles} * kQ8ScaleStripBytes,
        0,
        (geom.padded_tiles - geom.useful_tiles) * kQ8ScaleStripBytes);

    for (std::uint32_t kt_i = 0; kt_i < geom.kt; ++kt_i) {
        for (std::uint32_t nt_i = 0; nt_i < geom.nt; ++nt_i) {
            const std::size_t tile_idx = std::size_t{kt_i} * geom.nt + nt_i;
            std::int8_t codes_ij[1024];
            std::byte* strip = scale.data() + tile_idx * kQ8ScaleStripBytes;
            for (std::uint32_t j = 0; j < 32; ++j) {
                const std::uint32_t n_glob = nt_i * 32U + j;
                const std::uint16_t bits = d_bits[tile_idx * 32U + j];
                write_u16_le(strip + j * 2U, bits);
                const float d = bits == 0U ? 0.0F : q8_widen_binary16(bits);
                for (std::uint32_t i = 0; i < 32; ++i) {
                    const float v = bf16_to_float(bf16_kn[std::size_t{kt_i * 32U + i} * n + n_glob]);
                    int q = 0;
                    if (bits != 0U) {
                        const float qf = v / d;
                        if (qf >= 127.0F) {
                            q = 127;
                        } else if (qf <= -127.0F) {
                            q = -127;
                        } else {
                            q = static_cast<int>(std::rintf(qf));
                        }
                    }
                    codes_ij[i * 32U + j] = static_cast<std::int8_t>(q);
                }
            }
            const auto err = encode_code_tile(codes_ij, code.data() + tile_idx * kQ8CodeTileBytes);
            if (err) {
                return err;
            }
        }
    }

    pack_bank_local_nmajor_inplace(code, kQ8CodeTileBytes, geom.kt, geom.nt, geom.banks);
    pack_q8_code_scales_bank_local_inplace(scale, geom.kt, geom.nt, geom.banks);
    return std::nullopt;
}

std::int8_t q8_read_code(std::span<const std::byte> tile, std::uint32_t i, std::uint32_t j) {
    if (tile.size() != kQ8CodeTileBytes) {
        throw std::invalid_argument("q8_read_code: tile must be exactly 1,088 bytes");
    }
    if (i >= 32U || j >= 32U) {
        throw std::invalid_argument("q8_read_code: index out of range");
    }
    const std::uint32_t f = 2U * (i / 16U) + (j / 16U);
    const std::uint32_t fr = i % 16U;
    const std::uint32_t fc = j % 16U;
    const std::uint8_t exp = std::to_integer<std::uint8_t>(tile[16U * f + fr]);
    const std::uint8_t byte = std::to_integer<std::uint8_t>(tile[64U + 256U * f + 16U * fr + fc]);
    const int mag = byte & 0x7F;
    if (exp == 0U) {
        return 0;
    }
    if (mag == 0) {
        return 0;
    }
    int value = 0;
    if (exp == kQ8CodeExponentOne) {
        value = mag;
    } else if (exp == kQ8CodeExponentTwo) {
        if (mag > 64) {
            throw std::invalid_argument("q8_read_code: exponent 134 magnitude exceeds 64");
        }
        value = mag * 2;
    } else {
        throw std::invalid_argument("q8_read_code: non-integer code exponent");
    }
    const bool neg = (byte & 0x80U) != 0U;
    if (!neg && value > 127) {
        throw std::invalid_argument("q8_read_code: positive code exceeds 127");
    }
    return static_cast<std::int8_t>(neg ? -value : value);
}

void q8_decode_tile(std::span<const std::byte> tile, std::span<std::int8_t> out_32x32) {
    if (out_32x32.size() != 1024) {
        throw std::invalid_argument("q8_decode_tile: output must be 1,024 codes");
    }
    for (std::uint32_t i = 0; i < 32; ++i) {
        for (std::uint32_t j = 0; j < 32; ++j) {
            out_32x32[i * 32U + j] = q8_read_code(tile, i, j);
        }
    }
}

std::uint16_t q8_read_scale_word(std::span<const std::byte> scale_bytes, std::uint64_t strip_index, std::uint32_t j) {
    if (scale_bytes.size() % kQ8ScaleStripBytes != 0) {
        throw std::invalid_argument("q8_read_scale_word: scale bytes must be whole 64-byte strips");
    }
    if (strip_index >= scale_bytes.size() / kQ8ScaleStripBytes || j >= 32U) {
        throw std::invalid_argument("q8_read_scale_word: index out of range");
    }
    return read_u16_le(scale_bytes.data() + strip_index * kQ8ScaleStripBytes + j * 2U);
}

Q8CodeReader::Q8CodeReader(
    std::span<const std::byte> code_bytes, std::span<const std::byte> scale_bytes, Q8CodeGeometry geometry) :
    code_(code_bytes), scale_(scale_bytes), geom_(geometry) {
    if (code_.size() != geom_.padded_code_bytes || scale_.size() != geom_.padded_scale_bytes) {
        throw std::invalid_argument("Q8CodeReader: payload size does not match geometry");
    }
}

std::int8_t Q8CodeReader::code(std::uint32_t k_tile, std::uint32_t n_tile, std::uint32_t i, std::uint32_t j) const {
    const std::uint64_t idx = q8_code_packed_tile_index(k_tile, n_tile, geom_);
    return q8_read_code(code_.subspan(idx * kQ8CodeTileBytes, kQ8CodeTileBytes), i, j);
}

std::uint16_t Q8CodeReader::scale_bits(std::uint32_t k_tile, std::uint32_t n_tile, std::uint32_t j) const {
    const std::uint64_t idx = q8_code_packed_tile_index(k_tile, n_tile, geom_);
    return q8_read_scale_word(scale_, idx, j);
}

float Q8CodeReader::scale(std::uint32_t k_tile, std::uint32_t n_tile, std::uint32_t j) const {
    return q8_widen_binary16(scale_bits(k_tile, n_tile, j));
}

void Q8CodeReader::decode_code_tile(
    std::uint32_t k_tile, std::uint32_t n_tile, std::span<std::int8_t> out_32x32) const {
    const std::uint64_t idx = q8_code_packed_tile_index(k_tile, n_tile, geom_);
    q8_decode_tile(code_.subspan(idx * kQ8CodeTileBytes, kQ8CodeTileBytes), out_32x32);
}

std::vector<float> Q8CodeReader::dequantize() const {
    std::vector<float> w(std::size_t{geom_.k} * geom_.n, 0.0F);
    for (std::uint32_t kt_i = 0; kt_i < geom_.kt; ++kt_i) {
        for (std::uint32_t nt_i = 0; nt_i < geom_.nt; ++nt_i) {
            const std::uint64_t idx = q8_code_packed_tile_index(kt_i, nt_i, geom_);
            const auto tile = code_.subspan(idx * kQ8CodeTileBytes, kQ8CodeTileBytes);
            std::int8_t codes[1024];
            q8_decode_tile(tile, codes);
            const std::byte* strip = scale_.data() + idx * kQ8ScaleStripBytes;
            for (std::uint32_t j = 0; j < 32; ++j) {
                const float d = q8_widen_binary16(read_u16_le(strip + j * 2U));
                const std::uint32_t n_glob = nt_i * 32U + j;
                for (std::uint32_t i = 0; i < 32; ++i) {
                    const std::uint32_t k_glob = kt_i * 32U + i;
                    w[std::size_t{k_glob} * geom_.n + n_glob] = d * static_cast<float>(codes[i * 32U + j]);
                }
            }
        }
    }
    return w;
}

}  // namespace ttiom::ops
