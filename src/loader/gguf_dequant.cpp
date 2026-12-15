// SPDX-License-Identifier: Apache-2.0
//
// Ports dequantize_row_* from llama.cpp ggml/src/ggml-quants.c and
// ggml_e8m0_to_fp32_half / ggml_f8_e4m3_to_fp32 from ggml/src/ggml-impl.h
// (commit 8642541b255bfb5dc39cd351a178be09013a55d6, MIT, Copyright (c) 2023-2026
// The ggml authors). See THIRD_PARTY_NOTICES.md.

#include "ttiom/loader/gguf_dequant.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-shim.h"

namespace ttiom::gguf {

namespace {

template <class Block>
Block load_block(const std::byte* src, std::size_t index) {
    Block blk{};
    std::memcpy(&blk, src + index * sizeof(Block), sizeof(Block));
    return blk;
}

float e8m0_to_fp32_half(std::uint8_t x) {
    const std::uint32_t bits = x < 2U ? (std::uint32_t{0x00200000U} << x) : (static_cast<std::uint32_t>(x - 1U) << 23);
    return std::bit_cast<float>(bits);
}

float f8_e4m3_to_fp32(std::uint8_t x) {
    const std::uint8_t ax = static_cast<std::uint8_t>(x & 0x7FU);
    if (ax == 0x7FU) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const std::uint32_t exp = (ax >> 3) & 0xFU;
    const std::uint32_t man = ax & 0x7U;
    const float value = exp == 0U ? static_cast<float>(man) * (1.0F / 512.0F)
                                  : std::bit_cast<float>(((exp + 120U) << 23) | (man << 20));
    return std::bit_cast<float>(std::bit_cast<std::uint32_t>(value) | (static_cast<std::uint32_t>(x & 0x80U) << 24));
}

void get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t& d, std::uint8_t& m) {
    if (j < 4) {
        d = static_cast<std::uint8_t>(q[j] & 63U);
        m = static_cast<std::uint8_t>(q[j + 4] & 63U);
    } else {
        d = static_cast<std::uint8_t>((q[j + 4] & 0xFU) | ((q[j - 4] >> 6) << 4));
        m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void dequant_f32(const std::byte* src, float* dst, std::size_t n) { std::memcpy(dst, src, n * sizeof(float)); }

void dequant_f16(const std::byte* src, float* dst, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        std::uint16_t h = 0;
        std::memcpy(&h, src + i * 2, 2);
        dst[i] = ggml_shim_fp16_to_fp32(h);
    }
}

void dequant_bf16(const std::byte* src, float* dst, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        std::uint16_t b = 0;
        std::memcpy(&b, src + i * 2, 2);
        dst[i] = std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
    }
}

void dequant_f8_e4m3(const std::byte* src, float* dst, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = f8_e4m3_to_fp32(static_cast<std::uint8_t>(src[i]));
    }
}

void dequant_mxfp4(const std::byte* src, float* dst, std::size_t nb) {
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_mxfp4>(src, i);
        const float d = e8m0_to_fp32_half(blk.e);
        float* y = dst + i * QK_MXFP4;
        for (int j = 0; j < QK_MXFP4 / 2; ++j) {
            const std::int8_t x0 = kvalues_mxfp4[blk.qs[j] & 0x0FU];
            const std::int8_t x1 = kvalues_mxfp4[blk.qs[j] >> 4];
            y[j] = static_cast<float>(x0) * d;
            y[j + QK_MXFP4 / 2] = static_cast<float>(x1) * d;
        }
    }
}

void dequant_q4_0(const std::byte* src, float* dst, std::size_t nb) {
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_q4_0>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.d);
        float* y = dst + i * QK4_0;
        for (int j = 0; j < QK4_0 / 2; ++j) {
            const int x0 = static_cast<int>(blk.qs[j] & 0x0FU) - 8;
            const int x1 = static_cast<int>(blk.qs[j] >> 4) - 8;
            y[j] = static_cast<float>(x0) * d;
            y[j + QK4_0 / 2] = static_cast<float>(x1) * d;
        }
    }
}

void dequant_q4_1(const std::byte* src, float* dst, std::size_t nb) {
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_q4_1>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.data.data.d);
        const float m = ggml_shim_fp16_to_fp32(blk.data.data.m);
        float* y = dst + i * QK4_1;
        for (int j = 0; j < QK4_1 / 2; ++j) {
            const int x0 = static_cast<int>(blk.qs[j] & 0x0FU);
            const int x1 = static_cast<int>(blk.qs[j] >> 4);
            y[j] = static_cast<float>(x0) * d + m;
            y[j + QK4_1 / 2] = static_cast<float>(x1) * d + m;
        }
    }
}

void dequant_q5_0(const std::byte* src, float* dst, std::size_t nb) {
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_q5_0>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.d);
        std::uint32_t qh = 0;
        std::memcpy(&qh, blk.qh, sizeof(qh));
        float* y = dst + i * QK5_0;
        for (int j = 0; j < QK5_0 / 2; ++j) {
            const std::uint8_t xh0 = static_cast<std::uint8_t>(((qh >> j) << 4) & 0x10U);
            const std::uint8_t xh1 = static_cast<std::uint8_t>((qh >> (j + 12)) & 0x10U);
            const std::int32_t x0 = static_cast<std::int32_t>((blk.qs[j] & 0x0FU) | xh0) - 16;
            const std::int32_t x1 = static_cast<std::int32_t>((blk.qs[j] >> 4) | xh1) - 16;
            y[j] = static_cast<float>(x0) * d;
            y[j + QK5_0 / 2] = static_cast<float>(x1) * d;
        }
    }
}

void dequant_q5_1(const std::byte* src, float* dst, std::size_t nb) {
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_q5_1>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.data.data.d);
        const float m = ggml_shim_fp16_to_fp32(blk.data.data.m);
        std::uint32_t qh = 0;
        std::memcpy(&qh, blk.qh, sizeof(qh));
        float* y = dst + i * QK5_1;
        for (int j = 0; j < QK5_1 / 2; ++j) {
            const std::uint8_t xh0 = static_cast<std::uint8_t>(((qh >> j) << 4) & 0x10U);
            const std::uint8_t xh1 = static_cast<std::uint8_t>((qh >> (j + 12)) & 0x10U);
            const int x0 = static_cast<int>((blk.qs[j] & 0x0FU) | xh0);
            const int x1 = static_cast<int>((blk.qs[j] >> 4) | xh1);
            y[j] = static_cast<float>(x0) * d + m;
            y[j + QK5_1 / 2] = static_cast<float>(x1) * d + m;
        }
    }
}

void dequant_q8_0(const std::byte* src, float* dst, std::size_t nb) {
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_q8_0>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.d);
        float* y = dst + i * QK8_0;
        for (int j = 0; j < QK8_0; ++j) {
            y[j] = static_cast<float>(blk.qs[j]) * d;
        }
    }
}

void dequant_q2_k(const std::byte* src, float* dst, std::size_t nb) {
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_q2_K>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.data.data.d);
        const float min = ggml_shim_fp16_to_fp32(blk.data.data.dmin);
        const std::uint8_t* q = blk.qs;
        int is = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                std::uint8_t sc = blk.scales[is++];
                float dl = d * static_cast<float>(sc & 0xFU);
                float ml = min * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * static_cast<float>(static_cast<std::int8_t>((q[l] >> shift) & 3U)) - ml;
                }
                sc = blk.scales[is++];
                dl = d * static_cast<float>(sc & 0xFU);
                ml = min * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * static_cast<float>(static_cast<std::int8_t>((q[l + 16] >> shift) & 3U)) - ml;
                }
                shift += 2;
            }
            q += 32;
        }
    }
}

void dequant_q3_k(const std::byte* src, float* dst, std::size_t nb) {
    constexpr std::uint32_t kmask1 = 0x03030303U;
    constexpr std::uint32_t kmask2 = 0x0F0F0F0FU;
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_q3_K>(src, i);
        const float d_all = ggml_shim_fp16_to_fp32(blk.d);
        const std::uint8_t* q = blk.qs;
        const std::uint8_t* hm = blk.hmask;
        std::uint8_t m = 1;

        std::uint32_t aux[4]{};
        std::memcpy(aux, blk.scales, 12);
        const std::uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        std::int8_t scales[16]{};
        std::memcpy(scales, aux, 16);

        int is = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * static_cast<float>(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    const int qv =
                        static_cast<int>(static_cast<std::int8_t>((q[l] >> shift) & 3U)) - ((hm[l] & m) != 0 ? 0 : 4);
                    *y++ = dl * static_cast<float>(qv);
                }
                dl = d_all * static_cast<float>(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    const int qv = static_cast<int>(static_cast<std::int8_t>((q[l + 16] >> shift) & 3U)) -
                                   ((hm[l + 16] & m) != 0 ? 0 : 4);
                    *y++ = dl * static_cast<float>(qv);
                }
                shift += 2;
                m = static_cast<std::uint8_t>(m << 1);
            }
            q += 32;
        }
    }
}

void dequant_q4_k(const std::byte* src, float* dst, std::size_t nb) {
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_q4_K>(src, i);
        const std::uint8_t* q = blk.qs;
        const float d = ggml_shim_fp16_to_fp32(blk.data.data.d);
        const float min = ggml_shim_fp16_to_fp32(blk.data.data.dmin);
        int is = 0;
        std::uint8_t sc = 0;
        std::uint8_t m = 0;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, blk.scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = min * static_cast<float>(m);
            get_scale_min_k4(is + 1, blk.scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = min * static_cast<float>(m);
            for (int l = 0; l < 32; ++l) {
                *y++ = d1 * static_cast<float>(q[l] & 0xFU) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                *y++ = d2 * static_cast<float>(q[l] >> 4) - m2;
            }
            q += 32;
            is += 2;
        }
    }
}

void dequant_q5_k(const std::byte* src, float* dst, std::size_t nb) {
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_q5_K>(src, i);
        const std::uint8_t* ql = blk.qs;
        const std::uint8_t* qh = blk.qh;
        const float d = ggml_shim_fp16_to_fp32(blk.data.data.d);
        const float min = ggml_shim_fp16_to_fp32(blk.data.data.dmin);
        int is = 0;
        std::uint8_t sc = 0;
        std::uint8_t m = 0;
        std::uint8_t u1 = 1;
        std::uint8_t u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, blk.scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = min * static_cast<float>(m);
            get_scale_min_k4(is + 1, blk.scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = min * static_cast<float>(m);
            for (int l = 0; l < 32; ++l) {
                const int qv = static_cast<int>(ql[l] & 0xFU) + ((qh[l] & u1) != 0 ? 16 : 0);
                *y++ = d1 * static_cast<float>(qv) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                const int qv = static_cast<int>(ql[l] >> 4) + ((qh[l] & u2) != 0 ? 16 : 0);
                *y++ = d2 * static_cast<float>(qv) - m2;
            }
            ql += 32;
            is += 2;
            u1 = static_cast<std::uint8_t>(u1 << 2);
            u2 = static_cast<std::uint8_t>(u2 << 2);
        }
    }
}

void dequant_q6_k(const std::byte* src, float* dst, std::size_t nb) {
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_q6_K>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.d);
        const std::uint8_t* ql = blk.ql;
        const std::uint8_t* qh = blk.qh;
        const std::int8_t* sc = blk.scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const auto q1 =
                    static_cast<std::int8_t>(static_cast<int>((ql[l + 0] & 0xFU) | (((qh[l] >> 0) & 3U) << 4)) - 32);
                const auto q2 =
                    static_cast<std::int8_t>(static_cast<int>((ql[l + 32] & 0xFU) | (((qh[l] >> 2) & 3U) << 4)) - 32);
                const auto q3 =
                    static_cast<std::int8_t>(static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3U) << 4)) - 32);
                const auto q4 =
                    static_cast<std::int8_t>(static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3U) << 4)) - 32);
                y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dequant_iq2_xxs(const std::byte* src, float* dst, std::size_t nb) {
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_iq2_xxs>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.d);
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            std::uint32_t aux32[2]{};
            std::memcpy(aux32, blk.qs + 4 * ib32, 2 * sizeof(std::uint32_t));
            std::uint8_t aux8[4]{};
            std::memcpy(aux8, &aux32[0], 4);
            const float db = d * (0.5F + static_cast<float>(aux32[1] >> 28)) * 0.25F;
            for (int l = 0; l < 4; ++l) {
                std::uint8_t grid[8]{};
                std::memcpy(grid, &iq2xxs_grid[aux8[l]], 8);
                const std::uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127U];
                for (int j = 0; j < 8; ++j) {
                    y[j] = db * static_cast<float>(grid[j]) * ((signs & kmask_iq2xs[j]) != 0 ? -1.0F : 1.0F);
                }
                y += 8;
            }
        }
    }
}

void dequant_iq2_xs(const std::byte* src, float* dst, std::size_t nb) {
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_iq2_xs>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.d);
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const float db[2]{
                d * (0.5F + static_cast<float>(blk.scales[ib32] & 0xFU)) * 0.25F,
                d * (0.5F + static_cast<float>(blk.scales[ib32] >> 4)) * 0.25F,
            };
            for (int l = 0; l < 4; ++l) {
                std::uint8_t grid[8]{};
                std::memcpy(grid, &iq2xs_grid[blk.qs[4 * ib32 + l] & 511U], 8);
                const std::uint8_t signs = ksigns_iq2xs[blk.qs[4 * ib32 + l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    y[j] = db[l / 2] * static_cast<float>(grid[j]) * ((signs & kmask_iq2xs[j]) != 0 ? -1.0F : 1.0F);
                }
                y += 8;
            }
        }
    }
}

void dequant_iq2_s(const std::byte* src, float* dst, std::size_t nb) {
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_iq2_s>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.d);
        const std::uint8_t* qs = blk.qs;
        const std::uint8_t* qh = blk.qh;
        const std::uint8_t* signs = qs + QK_K / 8;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const float db[2]{
                d * (0.5F + static_cast<float>(blk.scales[ib32] & 0xFU)) * 0.25F,
                d * (0.5F + static_cast<float>(blk.scales[ib32] >> 4)) * 0.25F,
            };
            for (int l = 0; l < 4; ++l) {
                const float dl = db[l / 2];
                const unsigned idx =
                    static_cast<unsigned>(qs[l]) | ((static_cast<unsigned>(qh[ib32]) << (8 - 2 * l)) & 0x300U);
                std::uint8_t grid[8]{};
                std::memcpy(grid, &iq2s_grid[idx], 8);
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl * static_cast<float>(grid[j]) * ((signs[l] & kmask_iq2xs[j]) != 0 ? -1.0F : 1.0F);
                }
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

void dequant_iq3_xxs(const std::byte* src, float* dst, std::size_t nb) {
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_iq3_xxs>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.d);
        const std::uint8_t* qs = blk.qs;
        const std::uint8_t* scales_and_signs = qs + QK_K / 4;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            std::uint32_t aux32 = 0;
            std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(aux32));
            const float db = d * (0.5F + static_cast<float>(aux32 >> 28)) * 0.5F;
            for (int l = 0; l < 4; ++l) {
                const std::uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127U];
                std::uint8_t grid1[4]{};
                std::uint8_t grid2[4]{};
                std::memcpy(grid1, &iq3xxs_grid[qs[2 * l + 0]], 4);
                std::memcpy(grid2, &iq3xxs_grid[qs[2 * l + 1]], 4);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * static_cast<float>(grid1[j]) * ((signs & kmask_iq2xs[j + 0]) != 0 ? -1.0F : 1.0F);
                    y[j + 4] = db * static_cast<float>(grid2[j]) * ((signs & kmask_iq2xs[j + 4]) != 0 ? -1.0F : 1.0F);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

void dequant_iq3_s(const std::byte* src, float* dst, std::size_t nb) {
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_iq3_s>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.d);
        const std::uint8_t* qs = blk.qs;
        const std::uint8_t* qh = blk.qh;
        const std::uint8_t* signs = blk.signs;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const float db1 = d * static_cast<float>(1 + 2 * static_cast<int>(blk.scales[ib32 / 2] & 0xFU));
            const float db2 = d * static_cast<float>(1 + 2 * static_cast<int>(blk.scales[ib32 / 2] >> 4));
            for (int l = 0; l < 4; ++l) {
                const unsigned idx1 =
                    static_cast<unsigned>(qs[2 * l + 0]) | ((static_cast<unsigned>(qh[0]) << (8 - 2 * l)) & 256U);
                const unsigned idx2 =
                    static_cast<unsigned>(qs[2 * l + 1]) | ((static_cast<unsigned>(qh[0]) << (7 - 2 * l)) & 256U);
                std::uint8_t grid1[4]{};
                std::uint8_t grid2[4]{};
                std::memcpy(grid1, &iq3s_grid[idx1], 4);
                std::memcpy(grid2, &iq3s_grid[idx2], 4);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] =
                        db1 * static_cast<float>(grid1[j]) * ((signs[l] & kmask_iq2xs[j + 0]) != 0 ? -1.0F : 1.0F);
                    y[j + 4] =
                        db1 * static_cast<float>(grid2[j]) * ((signs[l] & kmask_iq2xs[j + 4]) != 0 ? -1.0F : 1.0F);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
            for (int l = 0; l < 4; ++l) {
                const unsigned idx1 =
                    static_cast<unsigned>(qs[2 * l + 0]) | ((static_cast<unsigned>(qh[1]) << (8 - 2 * l)) & 256U);
                const unsigned idx2 =
                    static_cast<unsigned>(qs[2 * l + 1]) | ((static_cast<unsigned>(qh[1]) << (7 - 2 * l)) & 256U);
                std::uint8_t grid1[4]{};
                std::uint8_t grid2[4]{};
                std::memcpy(grid1, &iq3s_grid[idx1], 4);
                std::memcpy(grid2, &iq3s_grid[idx2], 4);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] =
                        db2 * static_cast<float>(grid1[j]) * ((signs[l] & kmask_iq2xs[j + 0]) != 0 ? -1.0F : 1.0F);
                    y[j + 4] =
                        db2 * static_cast<float>(grid2[j]) * ((signs[l] & kmask_iq2xs[j + 4]) != 0 ? -1.0F : 1.0F);
                }
                y += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }
}

void dequant_iq1_s(const std::byte* src, float* dst, std::size_t nb) {
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_iq1_s>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.d);
        const std::uint8_t* qs = blk.qs;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl = d * static_cast<float>(2 * ((blk.qh[ib] >> 12) & 7U) + 1U);
            const float delta = (blk.qh[ib] & 0x8000U) != 0 ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; ++l) {
                const unsigned idx =
                    static_cast<unsigned>(qs[l]) | ((static_cast<unsigned>(blk.qh[ib] >> (3 * l)) & 7U) << 8);
                std::int8_t grid[8]{};
                std::memcpy(grid, &iq1s_grid[idx], 8);
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl * (static_cast<float>(grid[j]) + delta);
                }
                y += 8;
            }
            qs += 4;
        }
    }
}

void dequant_iq1_m(const std::byte* src, float* dst, std::size_t nb) {
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_iq1_m>(src, i);
        std::uint16_t sc[4]{};
        std::memcpy(sc, blk.scales, sizeof(sc));
        const auto scale_f16 = static_cast<std::uint16_t>(
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0U) | ((sc[2] >> 4) & 0x0F00U) | (sc[3] & 0xF000U));
        const float d = ggml_shim_fp16_to_fp32(scale_f16);
        const std::uint8_t* qs = blk.qs;
        const std::uint8_t* qh = blk.qh;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl1 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7U) + 1U);
            const float dl2 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7U) + 1U);
            const unsigned idx[4]{
                static_cast<unsigned>(qs[0]) | ((static_cast<unsigned>(qh[0]) << 8) & 0x700U),
                static_cast<unsigned>(qs[1]) | ((static_cast<unsigned>(qh[0]) << 4) & 0x700U),
                static_cast<unsigned>(qs[2]) | ((static_cast<unsigned>(qh[1]) << 8) & 0x700U),
                static_cast<unsigned>(qs[3]) | ((static_cast<unsigned>(qh[1]) << 4) & 0x700U),
            };
            const float delta[4]{
                (qh[0] & 0x08U) != 0 ? -IQ1S_DELTA : IQ1S_DELTA,
                (qh[0] & 0x80U) != 0 ? -IQ1S_DELTA : IQ1S_DELTA,
                (qh[1] & 0x08U) != 0 ? -IQ1S_DELTA : IQ1S_DELTA,
                (qh[1] & 0x80U) != 0 ? -IQ1S_DELTA : IQ1S_DELTA,
            };
            for (int l = 0; l < 2; ++l) {
                std::int8_t grid[8]{};
                std::memcpy(grid, &iq1s_grid[idx[l]], 8);
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl1 * (static_cast<float>(grid[j]) + delta[l]);
                }
                y += 8;
            }
            for (int l = 2; l < 4; ++l) {
                std::int8_t grid[8]{};
                std::memcpy(grid, &iq1s_grid[idx[l]], 8);
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl2 * (static_cast<float>(grid[j]) + delta[l]);
                }
                y += 8;
            }
            qs += 4;
            qh += 2;
        }
    }
}

void dequant_iq4_nl(const std::byte* src, float* dst, std::size_t nb) {
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_iq4_nl>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.d);
        for (int j = 0; j < QK4_NL / 2; ++j) {
            y[j + 0] = d * static_cast<float>(kvalues_iq4nl[blk.qs[j] & 0xFU]);
            y[j + QK4_NL / 2] = d * static_cast<float>(kvalues_iq4nl[blk.qs[j] >> 4]);
        }
        y += QK4_NL;
    }
}

void dequant_iq4_xs(const std::byte* src, float* dst, std::size_t nb) {
    float* y = dst;
    for (std::size_t i = 0; i < nb; ++i) {
        const auto blk = load_block<block_iq4_xs>(src, i);
        const float d = ggml_shim_fp16_to_fp32(blk.d);
        const std::uint8_t* qs = blk.qs;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const int ls = static_cast<int>((blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xFU) |
                           static_cast<int>(((blk.scales_h >> (2 * ib)) & 3U) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j + 0] = dl * static_cast<float>(kvalues_iq4nl[qs[j] & 0xFU]);
                y[j + 16] = dl * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
            }
            y += 32;
            qs += 16;
        }
    }
}

}  // namespace

void dequantize_row(Type type, std::span<const std::byte> src, std::span<float> dst, std::size_t n) {
    if (type == Type::I8 || type == Type::I32 || type == Type::I64) {
        throw std::invalid_argument("gguf::dequantize_row: unsupported integer type " + std::string(type_name(type)));
    }
    const TypeTraits tr = traits(type);  // throws std::invalid_argument for unknown types
    if (n % tr.block_elems != 0) {
        throw std::invalid_argument(
            "gguf::dequantize_row: length " + std::to_string(n) + " is not a multiple of " +
            std::string(type_name(type)) + " block size " + std::to_string(tr.block_elems));
    }
    const std::size_t nb = n / tr.block_elems;
    const std::size_t need_bytes = nb * tr.block_bytes;
    if (src.size() < need_bytes) {
        throw std::invalid_argument(
            "gguf::dequantize_row: src has " + std::to_string(src.size()) + " bytes, need " +
            std::to_string(need_bytes));
    }
    if (dst.size() < n) {
        throw std::invalid_argument(
            "gguf::dequantize_row: dst has " + std::to_string(dst.size()) + " floats, need " + std::to_string(n));
    }
    if (n == 0) {
        return;
    }

    switch (type) {
        case Type::F32: dequant_f32(src.data(), dst.data(), n); return;
        case Type::F16: dequant_f16(src.data(), dst.data(), n); return;
        case Type::BF16: dequant_bf16(src.data(), dst.data(), n); return;
        case Type::F8_E4M3: dequant_f8_e4m3(src.data(), dst.data(), n); return;
        case Type::MXFP4: dequant_mxfp4(src.data(), dst.data(), nb); return;
        case Type::Q4_0: dequant_q4_0(src.data(), dst.data(), nb); return;
        case Type::Q4_1: dequant_q4_1(src.data(), dst.data(), nb); return;
        case Type::Q5_0: dequant_q5_0(src.data(), dst.data(), nb); return;
        case Type::Q5_1: dequant_q5_1(src.data(), dst.data(), nb); return;
        case Type::Q8_0: dequant_q8_0(src.data(), dst.data(), nb); return;
        case Type::Q2_K: dequant_q2_k(src.data(), dst.data(), nb); return;
        case Type::Q3_K: dequant_q3_k(src.data(), dst.data(), nb); return;
        case Type::Q4_K: dequant_q4_k(src.data(), dst.data(), nb); return;
        case Type::Q5_K: dequant_q5_k(src.data(), dst.data(), nb); return;
        case Type::Q6_K: dequant_q6_k(src.data(), dst.data(), nb); return;
        case Type::IQ2_XXS: dequant_iq2_xxs(src.data(), dst.data(), nb); return;
        case Type::IQ2_XS: dequant_iq2_xs(src.data(), dst.data(), nb); return;
        case Type::IQ2_S: dequant_iq2_s(src.data(), dst.data(), nb); return;
        case Type::IQ3_XXS: dequant_iq3_xxs(src.data(), dst.data(), nb); return;
        case Type::IQ3_S: dequant_iq3_s(src.data(), dst.data(), nb); return;
        case Type::IQ1_S: dequant_iq1_s(src.data(), dst.data(), nb); return;
        case Type::IQ1_M: dequant_iq1_m(src.data(), dst.data(), nb); return;
        case Type::IQ4_NL: dequant_iq4_nl(src.data(), dst.data(), nb); return;
        case Type::IQ4_XS: dequant_iq4_xs(src.data(), dst.data(), nb); return;
        case Type::I8:
        case Type::I32:
        case Type::I64: break;
    }
    throw std::invalid_argument("gguf::dequantize_row: unsupported type");
}

}  // namespace ttiom::gguf
