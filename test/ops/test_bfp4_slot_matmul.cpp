// SPDX-License-Identifier: Apache-2.0

// bfp4_slot_matmul and bfp4_coded tests.
// host: bfp4_kn_strips_from_gguf bit-for-bit parity against committed tt-metal pack_as_bfp4_tiles<float>
// reference tiles and an independent pure-CPU reference packer (without touching MetalContext/UMD),
// edge values (-0.0f, ties-to-even, clamping, all-zero face rows, NaN/Inf), empty spans, validation throws,
// and host page decoder verification.
// device: live pack_as_bfp4_tiles<float> parity across all fixtures/static tiles, plus ttiom::ops::bfp4_slot_matmul.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <limits>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/bfloat4.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/program_cache.hpp>
#include <tt-metalium/tensor/tensor_apis.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "cache/bfp4_coded.hpp"
#include "device_fixture.hpp"
#include "ops/bfp8_slot_matmul/partition.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_dequant.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/ops/bfp4_slot_matmul.hpp"

// The 5-arg overload binds directly to ttiom::moe::HotKernel without wrapper glue.
inline constexpr ttiom::moe::HotKernel kBfp4HotKernel = &ttiom::ops::bfp4_slot_matmul;
// GCC 13 -fsanitize=undefined makes a function-pointer comparison with nullptr non-constant.
static_assert(kBfp4HotKernel == static_cast<ttiom::moe::HotKernel>(&ttiom::ops::bfp4_slot_matmul));

using namespace tt::tt_metal;
using ttiom::cache::detail::bfp4_kn_strips_from_gguf;
using ttiom::cache::detail::bfp4_strip_bytes;
using ttiom::cache::detail::Bfp4ConvertError;
using ttiom::cache::detail::kBfp4PageBytes;
using ttiom::ops::bfp4_slot_matmul;
using ttiom::ops::kBfp4Pad;
using ttiom::ops::kBfp4PageWords;
using ttiom::ops::SlotMode;

namespace {

// Decode N-major kn Bfp4_b pages [nt, kt, 576] into row-major W [N, K] fp32.
std::vector<float> decode_bfp4_kn_pages(std::span<const std::byte> pages, std::uint32_t N, std::uint32_t K) {
    const std::uint32_t nt = N / 32;
    const std::uint32_t kt = K / 32;
    std::vector<float> out(std::size_t{N} * K, 0.0f);
    for (std::uint32_t tc = 0; tc < nt; ++tc) {
        for (std::uint32_t tr = 0; tr < kt; ++tr) {
            const auto* p =
                reinterpret_cast<const std::uint8_t*>(pages.data() + (((std::size_t{tc} * kt) + tr) * kBfp4PageBytes));
            for (std::uint32_t f = 0; f < 4; ++f) {
                const std::uint32_t kr = (f / 2) * 16;
                const std::uint32_t nc = (f % 2) * 16;
                for (std::uint32_t fr = 0; fr < 16; ++fr) {
                    const std::uint8_t e = p[(16 * f) + fr];
                    const float scale = (e == 0) ? 0.0f : std::ldexp(1.0f, static_cast<int>(e) - 129);
                    for (std::uint32_t fc = 0; fc < 16; ++fc) {
                        const std::uint8_t byte = p[64 + (128 * f) + (8 * fr) + (fc / 2)];
                        const std::uint8_t code = (fc & 1U) != 0U ? (byte >> 4U) : (byte & 0x0FU);
                        const int mag = code & 0x7;
                        const float val = (mag == 0) ? 0.0f : ((code & 0x8) != 0 ? -float(mag) : float(mag)) * scale;
                        const std::uint32_t n = (tc * 32) + nc + fc;
                        const std::uint32_t k = (tr * 32) + kr + fr;
                        out[(std::size_t{n} * K) + k] = val;
                    }
                }
            }
        }
    }
    return out;
}

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

float next_f32(std::uint64_t& state) {
    const std::uint32_t sign = (splitmix64(state) & 1U) != 0U ? 0x80000000U : 0U;
    const auto exp = static_cast<std::uint32_t>(118U + (splitmix64(state) % 14U));  // 2^-9 .. 2^4
    const auto man = static_cast<std::uint32_t>(splitmix64(state) & 0x7FFFFFU);
    return std::bit_cast<float>(sign | (exp << 23U) | man);
}

// Pure-CPU reference kn Bfp4_b packer matching tt::tt_metal::pack_as_bfp4_tiles<float>(..., true, false)
// without opening MetalContext/UMD. Verified bit-for-bit against live pack_as_bfp4_tiles in TEST_SUITE("device").
std::vector<std::byte> reference_pack_bfp4_kn(std::span<const float> w_nk, std::uint32_t N, std::uint32_t K) {
    const std::uint32_t nt = N / 32;
    const std::uint32_t kt = K / 32;
    std::vector<std::byte> out(std::size_t{nt} * kt * kBfp4PageBytes, std::byte{0});
    for (std::uint32_t tc = 0; tc < nt; ++tc) {
        for (std::uint32_t tr = 0; tr < kt; ++tr) {
            auto* page = reinterpret_cast<std::uint8_t*>(out.data() + (((std::size_t{tc} * kt) + tr) * kBfp4PageBytes));
            for (std::uint32_t f = 0; f < 4; ++f) {
                const std::uint32_t k0 = (tr * 32) + ((f / 2) * 16);
                const std::uint32_t n0 = (tc * 32) + ((f % 2) * 16);
                for (std::uint32_t fr = 0; fr < 16; ++fr) {
                    std::uint32_t bits[16];
                    std::uint32_t shared = 0;
                    for (std::uint32_t fc = 0; fc < 16; ++fc) {
                        bits[fc] = std::bit_cast<std::uint32_t>(w_nk[(std::size_t{n0 + fc} * K) + k0 + fr]);
                        shared = std::max(shared, (bits[fc] >> 23U) & 255U);
                    }
                    std::uint8_t nibs[16]{};
                    bool any_nz = false;
                    for (std::uint32_t fc = 0; fc < 16; ++fc) {
                        const std::uint32_t exp = (bits[fc] >> 23U) & 255U;
                        const std::uint32_t diff = shared - exp;
                        std::uint32_t man = (bits[fc] & 0x7FFFFFU) | 0x800000U;
                        man = diff >= 32U ? 0U : (man >> diff);
                        man = (man + ((1U << 20U) - 1U) + ((man >> 21U) & 1U)) >> 21U;
                        man = exp != 0U ? std::min(man, 7U) : 0U;
                        if (man != 0U) {
                            any_nz = true;
                            nibs[fc] = static_cast<std::uint8_t>(man | ((bits[fc] >> 31U) << 3U));
                        }
                    }
                    page[(16 * f) + fr] = any_nz ? static_cast<std::uint8_t>(shared) : 0U;
                    for (std::uint32_t b = 0; b < 8; ++b) {
                        page[64 + (128 * f) + (8 * fr) + b] =
                            static_cast<std::uint8_t>(nibs[2 * b] | (nibs[(2 * b) + 1] << 4U));
                    }
                }
            }
        }
    }
    return out;
}

struct F32Fixture {
    static constexpr std::uint32_t kN = 64, kK = 96;
    std::vector<float> w_nk;
};

F32Fixture make_f32_edge_fixture() {
    F32Fixture fx;
    fx.w_nk.resize(std::size_t{F32Fixture::kN} * F32Fixture::kK);
    std::uint64_t state = 42ULL;
    for (float& v : fx.w_nk) {
        v = next_f32(state);
    }
    // Face row (tc=0, tr=0, f=0, fr=0): all -0.0f -> exponent 0 and all nibbles 0x00.
    for (std::uint32_t n = 0; n < 16; ++n) {
        fx.w_nk[(std::size_t{n} * F32Fixture::kK) + 0] = -0.0f;
    }
    // Face row (tc=0, tr=0, f=0, fr=1): mixed non-zero with -0.0f entries -> -0.0f nibble is 0x0.
    for (std::uint32_t n = 0; n < 16; ++n) {
        fx.w_nk[(std::size_t{n} * F32Fixture::kK) + 1] = (n % 2 == 0) ? -0.0f : (n == 1 ? 1.5f : -0.75f);
    }
    // Face row (tc=0, tr=0, f=0, fr=2): ties-to-even rounding, clamping at 7, and negative underflow -> 0x0.
    constexpr std::array<float, 16> kTieVals = {
        1.0f,
        0.125f,
        0.375f,
        0.625f,
        0.875f,
        1.125f,
        1.375f,
        1.625f,
        1.875f,
        -0.125f,
        -0.375f,
        -0.625f,
        -0.875f,
        -1.625f,
        -1.875f,
        -1.0e-10f,
    };
    for (std::uint32_t n = 0; n < 16; ++n) {
        fx.w_nk[(std::size_t{n} * F32Fixture::kK) + 2] = kTieVals[n];
    }
    // Face row (tc=1, tr=2, f=3, fr=15): all +0.0f -> exponent 0 and all nibbles 0x00.
    for (std::uint32_t n = 48; n < 64; ++n) {
        fx.w_nk[(std::size_t{n} * F32Fixture::kK) + 95] = 0.0f;
    }
    return fx;
}

struct Bf16Fixture {
    static constexpr std::uint32_t kN = 64, kK = 64;
    std::vector<std::uint16_t> bf16_raw;
    std::vector<float> w_nk;
};

Bf16Fixture make_bf16_fixture() {
    Bf16Fixture fx;
    const std::size_t n_elems = std::size_t{Bf16Fixture::kN} * Bf16Fixture::kK;
    fx.bf16_raw.resize(n_elems);
    fx.w_nk.resize(n_elems);
    std::uint64_t state = 101ULL;
    for (std::size_t i = 0; i < n_elems; ++i) {
        const std::uint16_t sign = (splitmix64(state) & 1U) != 0U ? 0x8000U : 0x0000U;
        const auto exp = static_cast<std::uint16_t>(118U + (splitmix64(state) % 14U));
        const auto man = static_cast<std::uint16_t>(splitmix64(state) & 0x7FU);
        const auto bits = static_cast<std::uint16_t>(sign | (exp << 7U) | man);
        fx.bf16_raw[i] = bits;
        fx.w_nk[i] = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
    }
    // All -0.0f bf16 (0x8000) in face row (n=16..31, k=0)
    for (std::uint32_t n = 16; n < 32; ++n) {
        fx.bf16_raw[(std::size_t{n} * Bf16Fixture::kK) + 0] = 0x8000U;
        fx.w_nk[(std::size_t{n} * Bf16Fixture::kK) + 0] = -0.0f;
    }
    return fx;
}

struct Mxfp4Fixture {
    static constexpr std::uint32_t kN = 64, kK = 64;
    std::vector<std::byte> raw;
    std::vector<float> w_nk;
};

Mxfp4Fixture make_mxfp4_fixture() {
    Mxfp4Fixture fx;
    const auto tr = ttiom::gguf::traits(ttiom::gguf::Type::MXFP4);
    REQUIRE(tr.block_elems == 32);
    REQUIRE(tr.block_bytes == 17);
    const std::size_t row_bytes = (Mxfp4Fixture::kK / tr.block_elems) * tr.block_bytes;
    fx.raw.resize(std::size_t{Mxfp4Fixture::kN} * row_bytes);
    std::uint64_t state = 202ULL;
    for (std::size_t n = 0; n < Mxfp4Fixture::kN; ++n) {
        for (std::size_t blk = 0; blk < Mxfp4Fixture::kK / 32; ++blk) {
            std::byte* p = fx.raw.data() + (n * row_bytes) + (blk * 17);
            // Valid E8M0 scale byte in [115, 135], or all-zero block for n < 16 & blk == 0.
            if (n < 16 && blk == 0) {
                std::memset(p, 0, 17);
            } else {
                p[0] = static_cast<std::byte>(115U + (splitmix64(state) % 21U));
                for (std::size_t b = 1; b < 17; ++b) {
                    p[b] = static_cast<std::byte>(splitmix64(state) & 0xFFU);
                }
            }
        }
    }
    fx.w_nk.resize(std::size_t{Mxfp4Fixture::kN} * Mxfp4Fixture::kK);
    for (std::size_t n = 0; n < Mxfp4Fixture::kN; ++n) {
        ttiom::gguf::dequantize_row(
            ttiom::gguf::Type::MXFP4,
            std::span<const std::byte>(fx.raw.data() + (n * row_bytes), row_bytes),
            std::span<float>(fx.w_nk.data() + (n * Mxfp4Fixture::kK), Mxfp4Fixture::kK),
            Mxfp4Fixture::kK);
    }
    return fx;
}

// Static page (tc=0, tr=0) golden words matching tt::tt_metal::pack_as_bfp4_tiles<float>(..., true, false)
// for the F32, BF16, and MXFP4 fixtures above. Cross-checked live against pack_as_bfp4_tiles in TEST_SUITE("device").
constexpr std::array<std::uint32_t, kBfp4PageWords> kTtMetalRefTileF32 = {{
    0x837F7F00U, 0x82838382U, 0x83838283U, 0x83838380U, 0x83838383U, 0x83828183U, 0x83838283U, 0x83838281U, 0x82838283U,
    0x82838383U, 0x83828383U, 0x83828283U, 0x8383837FU, 0x81818383U, 0x82838382U, 0x82838183U, 0x00000000U, 0x00000000U,
    0xB0B0B060U, 0xB0B0B0B0U, 0x66442204U, 0x0FECAA07U, 0xB9EDFC00U, 0x01900000U, 0x00200604U, 0x0002B500U, 0x00900010U,
    0x00990050U, 0x00000100U, 0x00E00A00U, 0x00000340U, 0x05300909U, 0xA0D00000U, 0x00200070U, 0x00109020U, 0x0000000FU,
    0x20C0006BU, 0xB00A0006U, 0xD0070007U, 0x000A900AU, 0x97209000U, 0x03400000U, 0xF0005000U, 0x00003940U, 0x00000042U,
    0x00000002U, 0x02000001U, 0x000F1F00U, 0x10000000U, 0x0F200000U, 0x00001009U, 0x00090070U, 0x00000000U, 0x00601A39U,
    0x000016A0U, 0x00005007U, 0x040000C0U, 0x00010000U, 0x00000000U, 0x001D050FU, 0x02202000U, 0x700290A5U, 0x00000610U,
    0x00000A0FU, 0x00000A01U, 0x00F00011U, 0x0040A909U, 0x01920207U, 0x00000000U, 0x00007060U, 0x00013025U, 0x000B000FU,
    0x40000000U, 0x000AA1B0U, 0x00010F00U, 0x00900000U, 0x11300000U, 0x10D00F00U, 0x00000010U, 0x00100050U, 0x00000120U,
    0x99000C1FU, 0x00000000U, 0x0000010FU, 0x0006000AU, 0x00000000U, 0x00A05000U, 0xA000F100U, 0x0000AE00U, 0x0000A0ABU,
    0x000090B0U, 0x10A91E00U, 0x00000001U, 0x000090F9U, 0x00000E00U, 0x0002B400U, 0x00F100E0U, 0x0A010990U, 0x20B4000CU,
    0x00070000U, 0x06000000U, 0x00900002U, 0x00009000U, 0x0E1B0000U, 0x0000D000U, 0x00000000U, 0x0070A500U, 0x03020090U,
    0x00C19200U, 0x0109F0E0U, 0x90070000U, 0x00B00200U, 0x00000100U, 0x00117060U, 0x7C950A01U, 0x05050000U, 0x05900000U,
    0x10000BC0U, 0x00E900B0U, 0x000000C9U, 0x0000100DU, 0x00000E00U, 0x000A0A09U, 0x04000E00U, 0x3200BC00U, 0x1FE00300U,
    0x09000000U, 0x00003007U, 0xC0A40000U, 0x09000004U, 0x020000E0U, 0x000C0000U, 0x000000C0U, 0x9A002090U, 0x0A910070U,
    0x06090903U, 0x00090A0FU, 0x00000000U, 0x00000C60U, 0x00000B00U, 0x0300910FU, 0x00000100U, 0x0E000000U, 0x40000200U,
}};

constexpr std::array<std::uint32_t, kBfp4PageWords> kTtMetalRefTileBf16 = {{
    0x83838383U, 0x83838383U, 0x83838383U, 0x83838382U, 0x82828300U, 0x83838283U, 0x83838381U, 0x83828282U, 0x83838383U,
    0x83838383U, 0x83828382U, 0x83838382U, 0x83828383U, 0x83838283U, 0x83828383U, 0x83838383U, 0x0000000FU, 0x00000000U,
    0x00020050U, 0x0090F030U, 0xC09F1000U, 0x01900000U, 0x000E0002U, 0xF0000040U, 0x0000000DU, 0x02000000U, 0x09900007U,
    0x00000000U, 0xA0090000U, 0x07C20000U, 0x0D00E0E0U, 0x00000D00U, 0x00000000U, 0x1000BC00U, 0x0020020EU, 0x00006000U,
    0x01900400U, 0x0900F00AU, 0x01000030U, 0x09A060E0U, 0x00002400U, 0x04DD00C0U, 0x7B000000U, 0x000100D0U, 0x00060940U,
    0x09000000U, 0x000AE0B0U, 0x00000100U, 0x00000000U, 0x00000000U, 0x0B0A0E00U, 0x09BA0000U, 0x91000010U, 0x79090902U,
    0x701F0009U, 0x00000000U, 0x05FEA200U, 0x00000000U, 0xE0000104U, 0x200B0009U, 0x2004300AU, 0x03F00000U, 0x09400060U,
    0x00000000U, 0x5EA0E001U, 0x40201100U, 0x00000327U, 0x6000E000U, 0x01D100A0U, 0x00A00600U, 0x002D0000U, 0x00010000U,
    0x0FD00000U, 0x0090000CU, 0x19005000U, 0x90590000U, 0x13F09007U, 0xC01B0110U, 0x01F00072U, 0x00000000U, 0x00302010U,
    0x50000630U, 0x00BE0009U, 0x0000A900U, 0x09900700U, 0x00000000U, 0x000A0AF0U, 0x00000010U, 0xB0060000U, 0x00002200U,
    0x09000C00U, 0x29740000U, 0x0A0000D0U, 0x10EF902BU, 0x60A0B00DU, 0x00003100U, 0x10000061U, 0x00090400U, 0x0FC09930U,
    0x00B74091U, 0x7009F000U, 0x0000C000U, 0x0000712EU, 0x00000009U, 0x70900DE2U, 0x0000000AU, 0x00000A00U, 0x96000BC0U,
    0x90000901U, 0x00C07000U, 0x00000700U, 0x00210920U, 0x0000E001U, 0x0C0040E0U, 0x00070000U, 0x030F0001U, 0x0009E000U,
    0xA000000BU, 0x11300000U, 0xF27000B0U, 0x0000FEC0U, 0xE00090A0U, 0x007079A0U, 0x00009010U, 0x001001E1U, 0x300B0000U,
    0xB0AE45A0U, 0x00000010U, 0x10030500U, 0x00030009U, 0x91B0000EU, 0x000009E0U, 0x00000A00U, 0x01F0000BU, 0x0107706AU,
    0x92B01000U, 0x00009900U, 0x00F09F00U, 0x020009E0U, 0x00909000U, 0x10090E19U, 0x10090000U, 0x00000003U, 0xF6000000U,
}};

constexpr std::array<std::uint32_t, kBfp4PageWords> kTtMetalRefTileMxfp4 = {{
    0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x86898688U, 0x87898887U, 0x87898388U, 0x87888489U, 0x00000000U,
    0x00000000U, 0x00000000U, 0x00000000U, 0x87898889U, 0x87878889U, 0x88898888U, 0x87888788U, 0x00000000U, 0x00000000U,
    0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U,
    0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U,
    0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U,
    0x00000000U, 0x00000000U, 0x00000000U, 0x0C020000U, 0x00000000U, 0x0C0C0200U, 0x00000000U, 0x0A040000U, 0x00000000U,
    0x04040900U, 0x00000000U, 0x01060900U, 0x00000000U, 0x0E0B0000U, 0x00000000U, 0x000E0000U, 0x00000000U, 0x000C0000U,
    0x00000000U, 0x06040000U, 0x00000000U, 0x0000B049U, 0x00000000U, 0x000E0000U, 0x00000000U, 0x00040000U, 0x00000000U,
    0x02040000U, 0x00000000U, 0x00000C30U, 0x00090000U, 0x00060000U, 0x00000000U, 0x010E0000U, 0x00000000U, 0x00000000U,
    0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U,
    0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U,
    0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U,
    0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x000C0000U, 0x00000000U, 0x0A0E0000U, 0x00000000U, 0x020E0000U,
    0x00000000U, 0x04060000U, 0x00000000U, 0x09060000U, 0x00000000U, 0x0C060000U, 0x00000000U, 0x040C0000U, 0x00000000U,
    0x02040000U, 0x00000000U, 0x020E0000U, 0x00000000U, 0x0C000000U, 0x00000000U, 0x000C0000U, 0x00000000U, 0x0C090000U,
    0x00000000U, 0x000C0000U, 0x00000000U, 0x04040000U, 0x00000000U, 0x0A060000U, 0x00000000U, 0x0C020000U, 0x00000000U,
}};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("bfp4_strip_bytes computes 576 B per K-tile") {
        CHECK(bfp4_strip_bytes(0) == 0);
        CHECK(bfp4_strip_bytes(32) == 576);
        CHECK(bfp4_strip_bytes(512) == 16 * 576);
        CHECK(bfp4_strip_bytes(2048) == 64 * 576);
    }

    TEST_CASE("bfp4_coded matches tt-metal reference tile and pure-CPU reference bit-for-bit on F32") {
        const auto fx = make_f32_edge_fixture();
        std::vector<std::byte> dst((F32Fixture::kN / 32) * bfp4_strip_bytes(F32Fixture::kK), std::byte{0xAA});
        const auto err = bfp4_kn_strips_from_gguf(
            ttiom::gguf::Type::F32, std::as_bytes(std::span<const float>(fx.w_nk)), dst, F32Fixture::kK);
        REQUIRE(!err.has_value());

        const auto ref = reference_pack_bfp4_kn(fx.w_nk, F32Fixture::kN, F32Fixture::kK);
        REQUIRE(dst.size() == ref.size());
        CHECK(std::memcmp(dst.data(), ref.data(), dst.size()) == 0);
        CHECK(std::memcmp(dst.data(), kTtMetalRefTileF32.data(), kBfp4PageBytes) == 0);

        // Explicitly verify -0.0f canonicalization, ties-to-even rounding, and all-zero face-row exponent == 0.
        const auto* p0 = reinterpret_cast<const std::uint8_t*>(dst.data());
        CHECK(p0[0] == 0U);
        for (int b = 0; b < 8; ++b) {
            CHECK(p0[64 + b] == 0x00U);
        }
        // In fr=1, even n indices are -0.0f (low nibble of each byte must be 0x0, not 0x8).
        for (int b = 0; b < 8; ++b) {
            CHECK((p0[64 + 8 + b] & 0x0FU) == 0x00U);
        }
        // Page (tc=1, tr=2) face 3 row 15: all zeros -> exp == 0.
        const auto* p_last = reinterpret_cast<const std::uint8_t*>(dst.data() + (((1U * 3U) + 2U) * kBfp4PageBytes));
        CHECK(p_last[(16 * 3) + 15] == 0U);
        for (int b = 0; b < 8; ++b) {
            CHECK(p_last[64 + (128 * 3) + (8 * 15) + b] == 0x00U);
        }
    }

    TEST_CASE("bfp4_coded matches tt-metal reference tile and pure-CPU reference bit-for-bit on BF16") {
        const auto fx = make_bf16_fixture();
        std::vector<std::byte> dst((Bf16Fixture::kN / 32) * bfp4_strip_bytes(Bf16Fixture::kK));
        const auto err = bfp4_kn_strips_from_gguf(
            ttiom::gguf::Type::BF16, std::as_bytes(std::span<const std::uint16_t>(fx.bf16_raw)), dst, Bf16Fixture::kK);
        REQUIRE(!err.has_value());

        const auto ref = reference_pack_bfp4_kn(fx.w_nk, Bf16Fixture::kN, Bf16Fixture::kK);
        REQUIRE(dst.size() == ref.size());
        CHECK(std::memcmp(dst.data(), ref.data(), dst.size()) == 0);
        CHECK(std::memcmp(dst.data(), kTtMetalRefTileBf16.data(), kBfp4PageBytes) == 0);

        // Verify face 1 row 0 exponent is 0 and nibbles are 0.
        const auto* p0 = reinterpret_cast<const std::uint8_t*>(dst.data());
        CHECK(p0[16] == 0U);
        for (int b = 0; b < 8; ++b) {
            CHECK(p0[64 + 128 + b] == 0x00U);
        }
    }

    TEST_CASE("bfp4_coded matches tt-metal reference tile and pure-CPU reference bit-for-bit on MXFP4") {
        const auto fx = make_mxfp4_fixture();
        std::vector<std::byte> dst((Mxfp4Fixture::kN / 32) * bfp4_strip_bytes(Mxfp4Fixture::kK));
        const auto err = bfp4_kn_strips_from_gguf(ttiom::gguf::Type::MXFP4, fx.raw, dst, Mxfp4Fixture::kK);
        REQUIRE(!err.has_value());

        const auto ref = reference_pack_bfp4_kn(fx.w_nk, Mxfp4Fixture::kN, Mxfp4Fixture::kK);
        REQUIRE(dst.size() == ref.size());
        CHECK(std::memcmp(dst.data(), ref.data(), dst.size()) == 0);
        CHECK(std::memcmp(dst.data(), kTtMetalRefTileMxfp4.data(), kBfp4PageBytes) == 0);
    }

    TEST_CASE("bfp4_coded returns Bfp4ConvertError exp=255 on NaN and Inf") {
        constexpr std::uint32_t N = 32, K = 64;
        for (const float bad :
             {std::numeric_limits<float>::quiet_NaN(),
              std::numeric_limits<float>::infinity(),
              -std::numeric_limits<float>::infinity()}) {
            std::vector<float> w_nk(std::size_t{N} * K, 0.25f);
            w_nk[(std::size_t{19} * K) + 41] = bad;  // n_face=16, k=41
            std::vector<std::byte> dst(bfp4_strip_bytes(K));
            const auto err =
                bfp4_kn_strips_from_gguf(ttiom::gguf::Type::F32, std::as_bytes(std::span<const float>(w_nk)), dst, K);
            REQUIRE(err.has_value());
            CHECK(err->exp == 255U);
            CHECK(err->row == 16U);
            CHECK(err->col == 41U);
        }
    }

    TEST_CASE("bfp4_coded accepts empty spans and rejects invalid arguments") {
        CHECK(!bfp4_kn_strips_from_gguf(ttiom::gguf::Type::F32, {}, {}, 64).has_value());

        const std::vector<std::byte> one_f32_strip(32U * 64U * 4U, std::byte{0});
        std::vector<std::byte> one_out_strip(bfp4_strip_bytes(64));

        // Unsupported GGUF types
        CHECK_THROWS_AS(bfp4_kn_strips_from_gguf(ttiom::gguf::Type::I8, {}, {}, 64), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_kn_strips_from_gguf(ttiom::gguf::Type::I32, {}, {}, 64), std::invalid_argument);
        CHECK_THROWS_AS(
            bfp4_kn_strips_from_gguf(static_cast<ttiom::gguf::Type>(9999U), {}, {}, 64), std::invalid_argument);

        // Bad cols (0, non-multiple of 32, non-multiple of Q4_K block_elems=256)
        CHECK_THROWS_AS(bfp4_kn_strips_from_gguf(ttiom::gguf::Type::F32, {}, {}, 0), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_kn_strips_from_gguf(ttiom::gguf::Type::F32, {}, {}, 48), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_kn_strips_from_gguf(ttiom::gguf::Type::Q4_K, {}, {}, 64), std::invalid_argument);

        // Buffer size mismatches
        CHECK_THROWS_AS(
            bfp4_kn_strips_from_gguf(
                ttiom::gguf::Type::F32, std::span(one_f32_strip).subspan(0, 100), one_out_strip, 64),
            std::invalid_argument);
        CHECK_THROWS_AS(
            bfp4_kn_strips_from_gguf(
                ttiom::gguf::Type::F32, one_f32_strip, std::span(one_out_strip).subspan(0, 100), 64),
            std::invalid_argument);
        CHECK_THROWS_AS(bfp4_kn_strips_from_gguf(ttiom::gguf::Type::F32, {}, one_out_strip, 64), std::invalid_argument);
        std::vector<std::byte> two_out_strips(2 * bfp4_strip_bytes(64));
        CHECK_THROWS_AS(
            bfp4_kn_strips_from_gguf(ttiom::gguf::Type::F32, one_f32_strip, two_out_strips, 64), std::invalid_argument);
    }

    TEST_CASE("decode_bfp4_kn_pages decodes hand-built 576 B page accurately") {
        // Single 32x32 tile (N=32, K=32).
        // Face 0 row 0 (k=0, n=0..15): exp=129 (scale=1.0), n=0 code=0x3 (+3.0), n=1 code=0xF (-7.0).
        // Face 3 row 15 (k=31, n=16..31): exp=130 (scale=2.0), n=31 (fc=15) code=0x5 (+10.0).
        std::vector<std::byte> page(kBfp4PageBytes, std::byte{0});
        page[0] = std::byte{129};
        page[64 + 0] = std::byte{0xF3};  // low nibble fc=0 -> 0x3 (+3), high nibble fc=1 -> 0xF (-7)
        page[(16 * 3) + 15] = std::byte{130};
        page[64 + (128 * 3) + (8 * 15) + 7] = std::byte{0x50};  // high nibble fc=15 -> 0x5 (+5 * 2 = +10)

        const auto w = decode_bfp4_kn_pages(page, 32, 32);
        CHECK(w[(0U * 32U) + 0U] == 3.0f);
        CHECK(w[(1U * 32U) + 0U] == -7.0f);
        CHECK(w[(31U * 32U) + 31U] == 10.0f);
        std::size_t nz = 0;
        for (float v : w) {
            nz += static_cast<std::size_t>(v != 0.0f);
        }
        CHECK(nz == 3U);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// device: live pack_as_bfp4_tiles<float> parity (calls MetalContext::hal -> requires device lock) and
// ttiom::ops::bfp4_slot_matmul through its public header.

namespace {

using ttiom::test::dense::device;

// Compare N-major kn Bfp4_b pages against tt-metal's pack_as_bfp4_tiles<float>(..., true, false)
// built from row-major W [N, K] fp32 values. Must only be called under device.lock because
// pack_as_bfp4_tiles queries MetalContext::instance().hal().get_alignment(L1), opening UMD.
void check_pages_match_tt_metal(
    std::span<const std::byte> pages,
    std::span<const float> w_nk,
    std::uint32_t N,
    std::uint32_t K,
    std::span<const std::uint32_t, kBfp4PageWords> expected_tile0) {
    const std::uint32_t kt = K / 32;
    const std::uint32_t nt = N / 32;
    REQUIRE(pages.size() == std::size_t{nt} * kt * kBfp4PageBytes);
    REQUIRE(w_nk.size() == std::size_t{N} * K);
    std::vector<float> tile_rm(1024);
    for (std::uint32_t tc = 0; tc < nt; ++tc) {
        for (std::uint32_t tr = 0; tr < kt; ++tr) {
            for (std::uint32_t r = 0; r < 32; ++r) {
                for (std::uint32_t c = 0; c < 32; ++c) {
                    const std::uint32_t k = (tr * 32) + r;
                    const std::uint32_t n = (tc * 32) + c;
                    tile_rm[(r * 32) + c] = w_nk[(std::size_t{n} * K) + k];
                }
            }
            const auto tt_packed = pack_as_bfp4_tiles<float>(ttsl::make_const_span(tile_rm), true, false);
            REQUIRE(tt_packed.size() == kBfp4PageWords);
            const auto* got = pages.data() + (((std::size_t{tc} * kt) + tr) * kBfp4PageBytes);
            CHECK(std::memcmp(got, tt_packed.data(), kBfp4PageBytes) == 0);
            if (tc == 0U && tr == 0U) {
                CHECK(std::memcmp(expected_tile0.data(), tt_packed.data(), kBfp4PageBytes) == 0);
            }
        }
    }
}

std::uint32_t bits_of(float f) { return std::bit_cast<std::uint32_t>(f); }

bool all_pos_zero(std::span<const float> v) {
    return std::all_of(v.begin(), v.end(), [](float f) { return bits_of(f) == 0U; });
}

TensorSpec dram_spec(DataType dt, Layout lay, std::vector<std::uint32_t> shape) {
    return TensorSpec(
        ttnn::Shape(std::move(shape)),
        TensorLayout(dt, PageConfig(lay), MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM)));
}

std::vector<std::byte> pack_f32_to_bfp4_pages(const std::vector<float>& w_nk, std::uint32_t N, std::uint32_t K) {
    const auto src = std::as_bytes(std::span<const float>(w_nk));
    std::vector<std::byte> dst((std::size_t{N} / 32) * (std::size_t{K} / 32) * kBfp4PageBytes);
    const auto err = bfp4_kn_strips_from_gguf(ttiom::gguf::Type::F32, src, dst, K);
    REQUIRE(!err.has_value());
    return dst;
}

std::vector<float> bf16_rows(std::size_t rows, std::size_t cols, std::uint32_t seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(rows * cols);
    for (float& v : x) {
        v = static_cast<float>(bfloat16(nd(gen)));
    }
    return x;
}

ttnn::Tensor tile_tensor(const std::vector<float>& v, DataType dt, std::vector<std::uint32_t> shape) {
    return ttnn::Tensor::from_vector(v, dram_spec(dt, Layout::TILE, std::move(shape)), &device());
}

ttnn::Tensor filled(DataType dt, std::vector<std::uint32_t> shape, float value = -3.0f) {
    std::size_t n = 1;
    for (const std::uint32_t d : shape) {
        n *= d;
    }
    return tile_tensor(std::vector<float>(n, value), dt, std::move(shape));
}

ttnn::Tensor mask_tensor(const std::vector<float>& m) {
    return ttnn::Tensor::from_vector(
        m,
        dram_spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1, 1, 1, static_cast<std::uint32_t>(m.size())}),
        &device());
}

ttnn::Tensor index_tensor(const std::vector<std::uint16_t>& g) {
    return ttnn::Tensor::from_vector(
        g, dram_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, static_cast<std::uint32_t>(g.size())}), &device());
}

std::vector<float> read_out_f32(const ttnn::Tensor& t) {
    if (t.dtype() == DataType::BFLOAT16) {
        const auto bv = t.to_vector<bfloat16>();
        std::vector<float> fv(bv.size());
        for (std::size_t i = 0; i < bv.size(); ++i) {
            fv[i] = static_cast<float>(bv[i]);
        }
        return fv;
    }
    return t.to_vector<float>();
}

double rel_l2(std::span<const float> got, std::span<const float> ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

// Threaded FP64 host matmul: out[r, n] = sum_k x[r, k] * w[n, k] for x [rows, K] and row-major w [N, K].
std::vector<float> host_mm(
    std::span<const float> x, std::size_t rows, std::span<const float> w_nk, std::size_t N, std::size_t K) {
    std::vector<float> out(rows * N);
    const std::size_t threads = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 16);
    std::vector<std::future<void>> jobs;
    jobs.reserve(threads);
    for (std::size_t t = 0; t < threads; ++t) {
        jobs.push_back(std::async(std::launch::async, [&, t] {
            for (std::size_t n = t; n < N; n += threads) {
                const float* wr = w_nk.data() + (n * K);
                for (std::size_t r = 0; r < rows; ++r) {
                    double acc = 0.0;
                    const float* xr = x.data() + (r * K);
                    for (std::size_t k = 0; k < K; ++k) {
                        acc += double(xr[k]) * double(wr[k]);
                    }
                    out[(r * N) + n] = static_cast<float>(acc);
                }
            }
        }));
    }
    for (auto& j : jobs) {
        j.get();
    }
    return out;
}

struct MatShape {
    const char* name;
    std::uint32_t n, k;
};

constexpr MatShape kGate{"gate", 512, 2048};
constexpr MatShape kDown{"down", 2048, 512};
constexpr MatShape kSmall{"small", 96, 96};
constexpr MatShape kLongK{"longk", 1024, 6144};
constexpr std::uint32_t kSlots = 4;

struct SlotFixture {
    std::vector<std::uint32_t> words;
    std::vector<std::vector<float>> decoded;
    std::uint32_t pages_per_slot = 0;
};

const SlotFixture& slot_fixture(const MatShape& m, std::uint32_t slots = kSlots) {
    static std::map<std::tuple<std::string, std::uint32_t>, SlotFixture> cache;
    const auto key = std::tuple(std::string(m.name), slots);
    auto it = cache.find(key);
    if (it == cache.end()) {
        const std::uint32_t P = (m.k / 32) * (m.n / 32);
        SlotFixture fx;
        fx.pages_per_slot = P;
        fx.words.resize(std::size_t{slots} * P * kBfp4PageWords);
        fx.decoded.resize(slots);
        std::mt19937 gen((m.n * 17U) + m.k);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        for (std::uint32_t s = 0; s < slots; ++s) {
            std::vector<float> w_nk(std::size_t{m.n} * m.k);
            for (float& v : w_nk) {
                v = nd(gen);
            }
            const auto pages = pack_f32_to_bfp4_pages(w_nk, m.n, m.k);
            std::memcpy(fx.words.data() + (std::size_t{s} * P * kBfp4PageWords), pages.data(), pages.size());
            fx.decoded[s] = decode_bfp4_kn_pages(pages, m.n, m.k);
        }
        it = cache.emplace(key, std::move(fx)).first;
    }
    return it->second;
}

ttnn::Tensor slot_tensor_of(const MatShape& m, std::uint32_t slots = kSlots) {
    const auto& fx = slot_fixture(m, slots);
    return ttnn::Tensor::from_vector(
        fx.words,
        dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, slots, fx.pages_per_slot, kBfp4PageWords}),
        &device());
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("device: bfp4_coded and static host reference tiles match live tt-metal pack_as_bfp4_tiles") {
        // F32 (including -0.0f, ties-to-even, clamping, and all-zero face rows)
        {
            const auto fx = make_f32_edge_fixture();
            std::vector<std::byte> dst((F32Fixture::kN / 32) * bfp4_strip_bytes(F32Fixture::kK));
            REQUIRE(!bfp4_kn_strips_from_gguf(
                         ttiom::gguf::Type::F32, std::as_bytes(std::span<const float>(fx.w_nk)), dst, F32Fixture::kK)
                         .has_value());
            check_pages_match_tt_metal(dst, fx.w_nk, F32Fixture::kN, F32Fixture::kK, kTtMetalRefTileF32);
        }
        // BF16 (including all -0.0f face row)
        {
            const auto fx = make_bf16_fixture();
            std::vector<std::byte> dst((Bf16Fixture::kN / 32) * bfp4_strip_bytes(Bf16Fixture::kK));
            REQUIRE(!bfp4_kn_strips_from_gguf(
                         ttiom::gguf::Type::BF16,
                         std::as_bytes(std::span<const std::uint16_t>(fx.bf16_raw)),
                         dst,
                         Bf16Fixture::kK)
                         .has_value());
            check_pages_match_tt_metal(dst, fx.w_nk, Bf16Fixture::kN, Bf16Fixture::kK, kTtMetalRefTileBf16);
        }
        // MXFP4 (including all-zero block)
        {
            const auto fx = make_mxfp4_fixture();
            std::vector<std::byte> dst((Mxfp4Fixture::kN / 32) * bfp4_strip_bytes(Mxfp4Fixture::kK));
            REQUIRE(!bfp4_kn_strips_from_gguf(ttiom::gguf::Type::MXFP4, fx.raw, dst, Mxfp4Fixture::kK).has_value());
            check_pages_match_tt_metal(dst, fx.w_nk, Mxfp4Fixture::kN, Mxfp4Fixture::kK, kTtMetalRefTileMxfp4);
        }
    }

    TEST_CASE("device: invalid calls throw std::invalid_argument naming the tensor") {
        using Has = doctest::Contains;
        constexpr MatShape kTiny{"tiny", 32, 64};
        const ttnn::Tensor w = slot_tensor_of(kTiny, 2);
        const ttnn::Tensor mask = mask_tensor({1.0f, 0.0f});
        const ttnn::Tensor idx = index_tensor({1, 0});
        const ttnn::Tensor x = filled(DataType::BFLOAT16, {1, 1, 32, 64}, 1.0f);
        const ttnn::Tensor xg = filled(DataType::BFLOAT16, {1, 2, 32, 64}, 1.0f);
        const ttnn::Tensor out = filled(DataType::FLOAT32, {1, 2, 32, 32});

        // Wrong storage (host/CPU)
        CHECK_THROWS_WITH_AS(bfp4_slot_matmul(SlotMode::scan, x.cpu(), w, mask, out), Has("x"), std::invalid_argument);
        // Wrong memory (L1 instead of DRAM)
        const auto l1_spec = TensorSpec(
            ttnn::Shape({1, 1, 32, 64}),
            TensorLayout(
                DataType::BFLOAT16,
                PageConfig(Layout::TILE),
                MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::L1)));
        const ttnn::Tensor x_l1 = ttnn::Tensor::from_vector(std::vector<float>(32U * 64U, 1.0f), l1_spec, &device());
        CHECK_THROWS_WITH_AS(bfp4_slot_matmul(SlotMode::scan, x_l1, w, mask, out), Has("x"), std::invalid_argument);

        // Wrong rank (rank 3) and dim0 != 1
        const ttnn::Tensor x_r3 = ttnn::Tensor::from_vector(
            std::vector<float>(32U * 64U, 1.0f), dram_spec(DataType::BFLOAT16, Layout::TILE, {1, 32, 64}), &device());
        CHECK_THROWS_WITH_AS(bfp4_slot_matmul(SlotMode::scan, x_r3, w, mask, out), Has("x"), std::invalid_argument);
        const ttnn::Tensor x_d0 = filled(DataType::BFLOAT16, {2, 1, 32, 64}, 1.0f);
        CHECK_THROWS_WITH_AS(bfp4_slot_matmul(SlotMode::scan, x_d0, w, mask, out), Has("x"), std::invalid_argument);

        // Wrong dtypes and layouts
        CHECK_THROWS_WITH_AS(
            bfp4_slot_matmul(SlotMode::scan, filled(DataType::FLOAT32, {1, 1, 32, 64}), w, mask, out),
            Has("x"),
            std::invalid_argument);
        const ttnn::Tensor w_tile = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>(std::size_t{2} * 32 * 160),
            dram_spec(DataType::UINT32, Layout::TILE, {1, 2, 32, 160}),
            &device());
        CHECK_THROWS_WITH_AS(bfp4_slot_matmul(SlotMode::scan, x, w_tile, mask, out), Has("w"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(bfp4_slot_matmul(SlotMode::scan, x, w, idx, out), Has("select"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            bfp4_slot_matmul(SlotMode::grouped, xg, w, mask, out), Has("select"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            bfp4_slot_matmul(SlotMode::scan, x, w, mask, filled(DataType::BFLOAT8_B, {1, 2, 32, 32})),
            Has("out"),
            std::invalid_argument);

        // Bad w width (!= 144) and bad P (!= kt * nt)
        const ttnn::Tensor w_bad_width = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>(std::size_t{2} * 2 * 140),
            dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 2, 2, 140}),
            &device());
        CHECK_THROWS_WITH_AS(
            bfp4_slot_matmul(SlotMode::scan, x, w_bad_width, mask, out), Has("w"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            bfp4_slot_matmul(SlotMode::scan, filled(DataType::BFLOAT16, {1, 1, 32, 96}), w, mask, out),
            Has("w"),
            std::invalid_argument);

        // Bad K/N multiples of 32
        const ttnn::Tensor x_k48 = ttnn::Tensor::from_vector(
            std::vector<float>(32U * 48U), dram_spec(DataType::BFLOAT16, Layout::TILE, {1, 1, 32, 48}), &device());
        CHECK_THROWS_WITH_AS(bfp4_slot_matmul(SlotMode::scan, x_k48, w, mask, out), Has("x"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            bfp4_slot_matmul(SlotMode::scan, x, w, mask, filled(DataType::FLOAT32, {1, 2, 32, 48})),
            Has("out"),
            std::invalid_argument);

        // Invalid Mg (96) and grouped shared x with Mg != 32
        CHECK_THROWS_WITH_AS(
            bfp4_slot_matmul(
                SlotMode::grouped,
                filled(DataType::BFLOAT16, {1, 2, 96, 64}),
                w,
                idx,
                filled(DataType::FLOAT32, {1, 2, 96, 32})),
            Has("x"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            bfp4_slot_matmul(
                SlotMode::grouped,
                filled(DataType::BFLOAT16, {1, 1, 64, 64}),
                w,
                idx,
                filled(DataType::FLOAT32, {1, 2, 64, 32})),
            Has("x"),
            std::invalid_argument);

        // Aliased out buffer
        const ttnn::Tensor xo = filled(DataType::BFLOAT16, {1, 2, 32, 64});
        CHECK_THROWS_WITH_AS(bfp4_slot_matmul(SlotMode::grouped, xo, w, idx, xo), Has("out"), std::invalid_argument);

        // Unknown SlotMode and MathFidelity
        CHECK_THROWS_AS(bfp4_slot_matmul(static_cast<SlotMode>(99), x, w, mask, out), std::invalid_argument);
        CHECK_THROWS_AS(
            bfp4_slot_matmul(SlotMode::scan, x, w, mask, out, static_cast<MathFidelity>(99)), std::invalid_argument);
    }

    TEST_CASE("device: Qwen4 gate and down accuracy, HiFi2 == LoFi bitwise, 5-arg == LoFi bitwise") {
        struct CaseCfg {
            MatShape shape;
            DataType out_dt;
            bool x_shared;
        };
        const CaseCfg cases[] = {
            {kGate, DataType::BFLOAT16, true},
            {kGate, DataType::FLOAT32, true},
            {kDown, DataType::FLOAT32, false},
        };
        for (const CaseCfg& cfg : cases) {
            CAPTURE(cfg.shape.name);
            CAPTURE(cfg.out_dt == DataType::FLOAT32);
            const auto& fx = slot_fixture(cfg.shape);
            const ttnn::Tensor w_t = slot_tensor_of(cfg.shape);
            const std::uint32_t G = 4;
            const std::vector<std::uint16_t> sel = {2, 0, kBfp4Pad, 3};
            const ttnn::Tensor sel_t = index_tensor(sel);
            const std::uint32_t x_groups = cfg.x_shared ? 1U : G;
            const auto x_vals = bf16_rows(std::size_t{x_groups} * 32, cfg.shape.k, 17U + cfg.shape.n);
            const ttnn::Tensor x_t = tile_tensor(x_vals, DataType::BFLOAT16, {1, x_groups, 32, cfg.shape.k});

            // Compute independent FP64 host references once per active group.
            std::vector<std::vector<float>> refs(G);
            for (std::uint32_t g = 0; g < G; ++g) {
                if (sel[g] == kBfp4Pad) {
                    continue;
                }
                const std::size_t xoff = cfg.x_shared ? 0 : (std::size_t{g} * 32 * cfg.shape.k);
                refs[g] = host_mm(
                    std::span<const float>(x_vals.data() + xoff, std::size_t{32} * cfg.shape.k),
                    32,
                    fx.decoded[sel[g]],
                    cfg.shape.n,
                    cfg.shape.k);
            }

            std::vector<float> got_lofi, got_hifi2, got_5arg;
            for (const auto fid : {MathFidelity::HiFi4, MathFidelity::HiFi2, MathFidelity::LoFi}) {
                const ttnn::Tensor out_t = filled(cfg.out_dt, {1, G, 32, cfg.shape.n});
                bfp4_slot_matmul(SlotMode::grouped, x_t, w_t, sel_t, out_t, fid);
                const auto got = read_out_f32(out_t);
                for (std::uint32_t g = 0; g < G; ++g) {
                    const auto slice = std::span<const float>(
                        got.data() + (std::size_t{g} * 32 * cfg.shape.n), std::size_t{32} * cfg.shape.n);
                    if (sel[g] == kBfp4Pad) {
                        CHECK(all_pos_zero(slice));
                        continue;
                    }
                    const double err = rel_l2(slice, refs[g]);
                    CAPTURE(g);
                    CAPTURE(err);
                    CHECK(err < (fid == MathFidelity::HiFi4 ? 0.003 : 0.008));
                }
                if (fid == MathFidelity::LoFi) {
                    got_lofi = got;
                } else if (fid == MathFidelity::HiFi2) {
                    got_hifi2 = got;
                }
            }

            // 5-arg overload (also via HotKernel function pointer) matches 6-arg LoFi bitwise.
            const ttnn::Tensor out_5arg = filled(cfg.out_dt, {1, G, 32, cfg.shape.n});
            kBfp4HotKernel(SlotMode::grouped, x_t, w_t, sel_t, out_5arg);
            got_5arg = read_out_f32(out_5arg);

            REQUIRE(got_hifi2.size() == got_lofi.size());
            REQUIRE(got_5arg.size() == got_lofi.size());
            CHECK(std::memcmp(got_hifi2.data(), got_lofi.data(), got_lofi.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(got_5arg.data(), got_lofi.data(), got_lofi.size() * sizeof(float)) == 0);
        }
    }

    TEST_CASE("device: scan mode shared-x and per-slot x including -0.0 and all-inactive") {
        struct ScanCfg {
            MatShape shape;
            bool per_slot;
            DataType out_dt;
        };
        const ScanCfg cfgs[] = {
            {kGate, false, DataType::BFLOAT16},
            {kDown, true, DataType::FLOAT32},
        };
        for (const ScanCfg& cfg : cfgs) {
            CAPTURE(cfg.shape.name);
            CAPTURE(cfg.per_slot);
            const auto& fx = slot_fixture(cfg.shape);
            const ttnn::Tensor w_t = slot_tensor_of(cfg.shape);
            const std::uint32_t xs = cfg.per_slot ? kSlots : 1U;
            const auto x_vals = bf16_rows(std::size_t{xs} * 32, cfg.shape.k, 31U + cfg.shape.n);
            const ttnn::Tensor x_t = tile_tensor(x_vals, DataType::BFLOAT16, {1, xs, 32, cfg.shape.k});
            std::vector<std::vector<float>> refs(kSlots);
            for (std::uint32_t s = 0; s < kSlots; ++s) {
                const std::size_t xoff = cfg.per_slot ? (std::size_t{s} * 32 * cfg.shape.k) : 0U;
                refs[s] = host_mm(
                    std::span<const float>(x_vals.data() + xoff, std::size_t{32} * cfg.shape.k),
                    32,
                    fx.decoded[s],
                    cfg.shape.n,
                    cfg.shape.k);
            }
            // Masks: all-inactive (+0 and -0), single active, mixed with -0.0f inactive, and all-active.
            const std::vector<std::vector<float>> masks = {
                {0.0f, -0.0f, 0.0f, -0.0f},
                {0.0f, 1.0f, 0.0f, 0.0f},
                {1.0f, -0.0f, 1.0f, 0.0f},
                {1.0f, 1.0f, 1.0f, 1.0f},
            };
            for (const auto& mask : masks) {
                const ttnn::Tensor out_t = filled(cfg.out_dt, {1, kSlots, 32, cfg.shape.n});
                bfp4_slot_matmul(SlotMode::scan, x_t, w_t, mask_tensor(mask), out_t);
                const auto got = read_out_f32(out_t);
                for (std::uint32_t s = 0; s < kSlots; ++s) {
                    const auto slice = std::span<const float>(
                        got.data() + (std::size_t{s} * 32 * cfg.shape.n), std::size_t{32} * cfg.shape.n);
                    if (mask[s] != 0.0f) {
                        CHECK(rel_l2(slice, refs[s]) < 0.008);
                    } else {
                        CHECK(all_pos_zero(slice));
                    }
                }
            }
        }
    }

    TEST_CASE("device: grouped mode Mg 32/64/128, repeated slots, padding, all-pad, and cyclic nb > 1") {
        const std::vector<std::uint16_t> idx = {2, 0, 2, kBfp4Pad};
        const std::vector<std::uint16_t> all_pad = {kBfp4Pad, kBfp4Pad, kBfp4Pad};
        const auto G = static_cast<std::uint32_t>(idx.size());

        for (const auto& [m, out_dt] : {std::pair{kGate, DataType::BFLOAT16}, std::pair{kDown, DataType::FLOAT32}}) {
            CAPTURE(m.name);
            const auto& fx = slot_fixture(m);
            const ttnn::Tensor w_t = slot_tensor_of(m);

            // Grouped shared-x (Mg = 32) with repeated slot + pad, and all-pad.
            {
                const auto x_vals = bf16_rows(32, m.k, 43U + m.n);
                const ttnn::Tensor x_t = tile_tensor(x_vals, DataType::BFLOAT16, {1, 1, 32, m.k});
                const ttnn::Tensor out_t = filled(out_dt, {1, G, 32, m.n});
                bfp4_slot_matmul(SlotMode::grouped, x_t, w_t, index_tensor(idx), out_t);
                const auto got = read_out_f32(out_t);
                for (std::uint32_t g = 0; g < G; ++g) {
                    const auto slice =
                        std::span<const float>(got.data() + (std::size_t{g} * 32 * m.n), std::size_t{32} * m.n);
                    if (idx[g] == kBfp4Pad) {
                        CHECK(all_pos_zero(slice));
                    } else {
                        const auto ref = host_mm(x_vals, 32, fx.decoded[idx[g]], m.n, m.k);
                        CHECK(rel_l2(slice, ref) < 0.008);
                    }
                }
                const ttnn::Tensor out_pad = filled(out_dt, {1, 3, 32, m.n});
                bfp4_slot_matmul(SlotMode::grouped, x_t, w_t, index_tensor(all_pad), out_pad);
                CHECK(all_pos_zero(read_out_f32(out_pad)));
            }

            // Per-group Mg in {32, 64, 128} (gate at Mg = 128 exercises group_parallel nb = 2 > 1).
            for (const std::uint32_t mg : {32U, 64U, 128U}) {
                CAPTURE(mg);
                if (m.k == kGate.k && mg == 128U) {
                    CHECK((m.k / 32) / ttiom::ops::detail::bfp8_block_k(m.k / 32, mg / 32) > 1U);
                }
                const auto x_vals = bf16_rows(std::size_t{G} * mg, m.k, 53U + mg + m.n);
                const ttnn::Tensor x_t = tile_tensor(x_vals, DataType::BFLOAT16, {1, G, mg, m.k});
                const ttnn::Tensor out_t = filled(out_dt, {1, G, mg, m.n});
                bfp4_slot_matmul(SlotMode::grouped, x_t, w_t, index_tensor(idx), out_t);
                const auto got = read_out_f32(out_t);
                for (std::uint32_t g = 0; g < G; ++g) {
                    const auto slice =
                        std::span<const float>(got.data() + (std::size_t{g} * mg * m.n), std::size_t{mg} * m.n);
                    if (idx[g] == kBfp4Pad) {
                        CHECK(all_pos_zero(slice));
                    } else {
                        const auto ref = host_mm(
                            std::span<const float>(x_vals.data() + (std::size_t{g} * mg * m.k), std::size_t{mg} * m.k),
                            mg,
                            fx.decoded[idx[g]],
                            m.n,
                            m.k);
                        CHECK(rel_l2(slice, ref) < 0.008);
                    }
                }
            }
            // All-pad at Mg = 64.
            {
                const ttnn::Tensor x_t = filled(DataType::BFLOAT16, {1, 3, 64, m.k}, 1.0f);
                const ttnn::Tensor out_t = filled(out_dt, {1, 3, 64, m.n});
                bfp4_slot_matmul(SlotMode::grouped, x_t, w_t, index_tensor(all_pad), out_t);
                CHECK(all_pos_zero(read_out_f32(out_t)));
            }
        }
    }

    TEST_CASE("device: multi-K-block K=6144 shared-x and group-parallel") {
        // K = 6144 (kt = 192 -> kb = 96, nb = 2 > 1), N = 1024 (nt = 32), G = 4 -> 128 items on 110 cores
        // (exercises multi-item cb_part in both cyclic shared-x and group-parallel paths).
        CHECK((kLongK.k / 32) / ttiom::ops::detail::bfp8_block_k(kLongK.k / 32, 1) > 1U);
        constexpr std::uint32_t S = 2;
        const auto& fx = slot_fixture(kLongK, S);
        const ttnn::Tensor w_t = slot_tensor_of(kLongK, S);
        const std::vector<std::uint16_t> idx = {1, 0, 1, 0};
        constexpr std::uint32_t G = 4;
        const ttnn::Tensor idx_t = index_tensor(idx);

        for (const bool x_shared : {true, false}) {
            CAPTURE(x_shared);
            const std::uint32_t xs = x_shared ? 1U : G;
            const auto x_vals = bf16_rows(std::size_t{xs} * 32, kLongK.k, x_shared ? 71U : 73U);
            const ttnn::Tensor x_t = tile_tensor(x_vals, DataType::BFLOAT16, {1, xs, 32, kLongK.k});
            const ttnn::Tensor out_t = filled(DataType::FLOAT32, {1, G, 32, kLongK.n});
            bfp4_slot_matmul(SlotMode::grouped, x_t, w_t, idx_t, out_t);
            const auto got = read_out_f32(out_t);
            for (std::uint32_t g = 0; g < G; ++g) {
                const std::size_t xoff = x_shared ? 0U : (std::size_t{g} * 32 * kLongK.k);
                const auto ref = host_mm(
                    std::span<const float>(x_vals.data() + xoff, std::size_t{32} * kLongK.k),
                    32,
                    fx.decoded[idx[g]],
                    kLongK.n,
                    kLongK.k);
                const auto slice =
                    std::span<const float>(got.data() + (std::size_t{g} * 32 * kLongK.n), std::size_t{32} * kLongK.n);
                CHECK(rel_l2(slice, ref) < 0.008);
            }
        }
    }

    TEST_CASE("device: odd kt shape [96, 96] in scan and grouped modes") {
        const auto& fx = slot_fixture(kSmall);
        const ttnn::Tensor w_t = slot_tensor_of(kSmall);
        const auto x_vals = bf16_rows(std::size_t{kSlots} * 32, kSmall.k, 83U);
        const ttnn::Tensor x_scan = tile_tensor(x_vals, DataType::BFLOAT16, {1, kSlots, 32, kSmall.k});
        const ttnn::Tensor out_scan = filled(DataType::FLOAT32, {1, kSlots, 32, kSmall.n});
        bfp4_slot_matmul(SlotMode::scan, x_scan, w_t, mask_tensor({1.0f, 0.0f, 1.0f, -0.0f}), out_scan);
        const auto got_scan = read_out_f32(out_scan);
        for (std::uint32_t s = 0; s < kSlots; ++s) {
            const auto slice =
                std::span<const float>(got_scan.data() + (std::size_t{s} * 32 * kSmall.n), std::size_t{32} * kSmall.n);
            if (s == 0U || s == 2U) {
                const auto ref = host_mm(
                    std::span<const float>(
                        x_vals.data() + (std::size_t{s} * 32 * kSmall.k), std::size_t{32} * kSmall.k),
                    32,
                    fx.decoded[s],
                    kSmall.n,
                    kSmall.k);
                CHECK(rel_l2(slice, ref) < 0.008);
            } else {
                CHECK(all_pos_zero(slice));
            }
        }
        const ttnn::Tensor out_grp = filled(DataType::BFLOAT16, {1, 2, 64, kSmall.n});
        const auto xg_vals = bf16_rows(128, kSmall.k, 89U);
        bfp4_slot_matmul(
            SlotMode::grouped,
            tile_tensor(xg_vals, DataType::BFLOAT16, {1, 2, 64, kSmall.k}),
            w_t,
            index_tensor({3, 1}),
            out_grp);
        const auto got_grp = read_out_f32(out_grp);
        const std::uint16_t gslots[2] = {3, 1};
        for (std::uint32_t g = 0; g < 2; ++g) {
            const auto ref = host_mm(
                std::span<const float>(xg_vals.data() + (std::size_t{g} * 64 * kSmall.k), std::size_t{64} * kSmall.k),
                64,
                fx.decoded[gslots[g]],
                kSmall.n,
                kSmall.k);
            const auto slice =
                std::span<const float>(got_grp.data() + (std::size_t{g} * 64 * kSmall.n), std::size_t{64} * kSmall.n);
            CHECK(rel_l2(slice, ref) < 0.008);
        }
    }

    TEST_CASE("device: cross-mode bitwise parity (scan == grouped shared-x == grouped per-group)") {
        constexpr std::uint32_t kSlot = 1;
        for (const auto& [m, out_dt] :
             {std::pair{kGate, DataType::BFLOAT16},
              std::pair{kGate, DataType::FLOAT32},
              std::pair{kDown, DataType::FLOAT32}}) {
            CAPTURE(m.name);
            CAPTURE(out_dt == DataType::FLOAT32);
            const ttnn::Tensor w_t = slot_tensor_of(m);
            const auto x128 = bf16_rows(128, m.k, 97U + m.n);
            const std::vector<float> x32(x128.begin(), x128.begin() + (std::ptrdiff_t{32} * m.k));

            // 1. Scan shared-x
            std::vector<float> mask(kSlots, 0.0f);
            mask[kSlot] = 1.0f;
            const ttnn::Tensor scan_shared_out = filled(out_dt, {1, kSlots, 32, m.n});
            bfp4_slot_matmul(
                SlotMode::scan,
                tile_tensor(x32, DataType::BFLOAT16, {1, 1, 32, m.k}),
                w_t,
                mask_tensor(mask),
                scan_shared_out);
            const auto v_scan_shared = read_out_f32(scan_shared_out);
            const std::size_t slot_off = std::size_t{kSlot} * 32 * m.n;
            const std::size_t slice_bytes = std::size_t{32} * m.n * sizeof(float);

            // 2. Scan per-slot x
            std::vector<float> x_perslot(std::size_t{kSlots} * 32 * m.k, 0.0f);
            std::copy(x32.begin(), x32.end(), x_perslot.begin() + (std::ptrdiff_t{kSlot} * 32 * m.k));
            const ttnn::Tensor scan_perslot_out = filled(out_dt, {1, kSlots, 32, m.n});
            bfp4_slot_matmul(
                SlotMode::scan,
                tile_tensor(x_perslot, DataType::BFLOAT16, {1, kSlots, 32, m.k}),
                w_t,
                mask_tensor(mask),
                scan_perslot_out);
            const auto v_scan_perslot = read_out_f32(scan_perslot_out);
            CHECK(std::memcmp(v_scan_perslot.data() + slot_off, v_scan_shared.data() + slot_off, slice_bytes) == 0);

            // 3. Grouped shared-x (G = 2, group 1 picks kSlot)
            const ttnn::Tensor grp_shared_out = filled(out_dt, {1, 2, 32, m.n});
            bfp4_slot_matmul(
                SlotMode::grouped,
                tile_tensor(x32, DataType::BFLOAT16, {1, 1, 32, m.k}),
                w_t,
                index_tensor({0, kSlot}),
                grp_shared_out);
            const auto v_grp_shared = read_out_f32(grp_shared_out);
            CHECK(
                std::memcmp(
                    v_grp_shared.data() + (std::size_t{32} * m.n), v_scan_shared.data() + slot_off, slice_bytes) == 0);

            // 4. Grouped per-group (G = 2, Mg = 32, group 1 has x32 and picks kSlot)
            std::vector<float> x_g2(std::size_t{2} * 32 * m.k, 0.0f);
            std::copy(x32.begin(), x32.end(), x_g2.begin() + (std::ptrdiff_t{32} * m.k));
            const ttnn::Tensor grp_per_out = filled(out_dt, {1, 2, 32, m.n});
            bfp4_slot_matmul(
                SlotMode::grouped,
                tile_tensor(x_g2, DataType::BFLOAT16, {1, 2, 32, m.k}),
                w_t,
                index_tensor({0, kSlot}),
                grp_per_out);
            const auto v_grp_per = read_out_f32(grp_per_out);
            CHECK(
                std::memcmp(v_grp_per.data() + (std::size_t{32} * m.n), v_scan_shared.data() + slot_off, slice_bytes) ==
                0);

            // 5. Grouped per-group Mg = 128 (first 32 rows == x32; exercises nb = 2 on gate vs nb = 1)
            const ttnn::Tensor grp_mg128_out = filled(out_dt, {1, 1, 128, m.n});
            bfp4_slot_matmul(
                SlotMode::grouped,
                tile_tensor(x128, DataType::BFLOAT16, {1, 1, 128, m.k}),
                w_t,
                index_tensor({kSlot}),
                grp_mg128_out);
            const auto v_grp_mg128 = read_out_f32(grp_mg128_out);
            CHECK(std::memcmp(v_grp_mg128.data(), v_scan_shared.data() + slot_off, slice_bytes) == 0);
        }
    }

    TEST_CASE("device: Metal trace capture/replay across mutated select and distinct buffer addresses") {
        ttnn::MeshDevice* mesh = &device();
        auto& cache = device().get_program_cache();

        // 1. Scan mode trace (gate, shared x, BF16 out)
        {
            const ttnn::Tensor w = slot_tensor_of(kGate);
            const ttnn::Tensor x = tile_tensor(bf16_rows(32, kGate.k, 111U), DataType::BFLOAT16, {1, 1, 32, kGate.k});
            ttnn::Tensor mask = mask_tensor({1.0f, 1.0f, 1.0f, 1.0f});
            const ttnn::Tensor out = filled(DataType::BFLOAT16, {1, kSlots, 32, kGate.n});
            const ttnn::Tensor eager = filled(DataType::BFLOAT16, {1, kSlots, 32, kGate.n});

            bfp4_slot_matmul(SlotMode::scan, x, w, mask, out);  // warm program cache
            const std::size_t entries = cache.num_entries();

            const auto id = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
            bfp4_slot_matmul(SlotMode::scan, x, w, mask, out);
            ttnn::operations::trace::end_trace_capture(mesh, id, ttnn::QueueId(0));

            for (const std::vector<float>& m :
                 {std::vector<float>{0.0f, 1.0f, -0.0f, 0.0f}, {1.0f, 0.0f, 1.0f, 1.0f}, {0.0f, -0.0f, 0.0f, 0.0f}}) {
                ttnn::copy_to_device(ttnn::Tensor::from_vector(m, mask.tensor_spec()), mask, ttnn::QueueId(0));
                ttnn::operations::trace::execute_trace(mesh, id, ttnn::QueueId(0), true);
                const auto replayed = read_out_f32(out);
                bfp4_slot_matmul(SlotMode::scan, x, w, mask, eager);
                const auto want = read_out_f32(eager);
                REQUIRE(replayed.size() == want.size());
                CHECK(std::memcmp(replayed.data(), want.data(), want.size() * sizeof(float)) == 0);
                CHECK(cache.num_entries() == entries);
            }
            ttnn::operations::trace::release_trace(mesh, id);

            // Distinct buffer addresses with identical specs must hit the program cache.
            const ttnn::Tensor w2 = slot_tensor_of(kGate);
            const ttnn::Tensor x2 = tile_tensor(bf16_rows(32, kGate.k, 112U), DataType::BFLOAT16, {1, 1, 32, kGate.k});
            const ttnn::Tensor mask2 = mask_tensor({1.0f, 0.0f, 1.0f, 0.0f});
            const ttnn::Tensor out2 = filled(DataType::BFLOAT16, {1, kSlots, 32, kGate.n});
            const ttnn::Tensor eager2 = filled(DataType::BFLOAT16, {1, kSlots, 32, kGate.n});
            const auto id2 = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
            bfp4_slot_matmul(SlotMode::scan, x2, w2, mask2, out2);
            ttnn::operations::trace::end_trace_capture(mesh, id2, ttnn::QueueId(0));
            ttnn::operations::trace::execute_trace(mesh, id2, ttnn::QueueId(0), true);
            bfp4_slot_matmul(SlotMode::scan, x2, w2, mask2, eager2);
            const auto r2 = read_out_f32(out2), e2 = read_out_f32(eager2);
            CHECK(std::memcmp(r2.data(), e2.data(), e2.size() * sizeof(float)) == 0);
            CHECK(cache.num_entries() == entries);
            ttnn::operations::trace::release_trace(mesh, id2);
        }

        // 2. Grouped mode trace (down, per-group x, FP32 out)
        {
            constexpr std::uint32_t G = 4;
            const ttnn::Tensor w = slot_tensor_of(kDown);
            const ttnn::Tensor x =
                tile_tensor(bf16_rows(std::size_t{G} * 32, kDown.k, 121U), DataType::BFLOAT16, {1, G, 32, kDown.k});
            ttnn::Tensor idx = index_tensor({0, 1, 2, 3});
            const ttnn::Tensor out = filled(DataType::FLOAT32, {1, G, 32, kDown.n});
            const ttnn::Tensor eager = filled(DataType::FLOAT32, {1, G, 32, kDown.n});

            bfp4_slot_matmul(SlotMode::grouped, x, w, idx, out);  // warm program cache
            const std::size_t entries = cache.num_entries();

            const auto id = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
            bfp4_slot_matmul(SlotMode::grouped, x, w, idx, out);
            ttnn::operations::trace::end_trace_capture(mesh, id, ttnn::QueueId(0));

            for (const std::vector<std::uint16_t>& sel :
                 {std::vector<std::uint16_t>{3, kBfp4Pad, 1, 1},
                  {kBfp4Pad, kBfp4Pad, kBfp4Pad, kBfp4Pad},
                  {2, 0, 3, kBfp4Pad}}) {
                ttnn::copy_to_device(ttnn::Tensor::from_vector(sel, idx.tensor_spec()), idx, ttnn::QueueId(0));
                ttnn::operations::trace::execute_trace(mesh, id, ttnn::QueueId(0), true);
                const auto replayed = read_out_f32(out);
                bfp4_slot_matmul(SlotMode::grouped, x, w, idx, eager);
                const auto want = read_out_f32(eager);
                REQUIRE(replayed.size() == want.size());
                CHECK(std::memcmp(replayed.data(), want.data(), want.size() * sizeof(float)) == 0);
                CHECK(cache.num_entries() == entries);
            }
            ttnn::operations::trace::release_trace(mesh, id);
        }
    }

    TEST_CASE("device: grouped Mg 64/128 group_parallel bitwise parity, all-pad, and G=256 L1 validation") {
        // 16 groups: 13 active + 3 kBfp4Pad -> units * nt > 110 cores on both kGate (208) and kDown (832).
        const std::vector<std::uint16_t> sel16 = {0, 1, kBfp4Pad, 2, 3, 1, 0, kBfp4Pad, 3, 2, 0, 1, 2, kBfp4Pad, 3, 1};
        const auto G16 = static_cast<std::uint32_t>(sel16.size());
        const ttnn::Tensor sel16_t = index_tensor(sel16);
        const ttnn::Tensor sel_all_slots_t = index_tensor({0, 1, 2, 3});
        const ttnn::Tensor all_pad4_t = index_tensor({kBfp4Pad, kBfp4Pad, kBfp4Pad, kBfp4Pad});
        constexpr std::uint32_t kPool = 4;

        for (const MatShape& m : {kGate, kDown}) {
            CAPTURE(m.name);
            const ttnn::Tensor w_t = slot_tensor_of(m);

            // Build kPool distinct 32-row BF16 tiles so every (g, m) tile has a distinct input neighbor.
            std::array<std::vector<float>, kPool> x_pool;
            std::array<ttnn::Tensor, kPool> x_pool_t;
            for (std::uint32_t p = 0; p < kPool; ++p) {
                x_pool[p] = bf16_rows(32, m.k, 211U + (p * 37U) + m.n);
                x_pool_t[p] = tile_tensor(x_pool[p], DataType::BFLOAT16, {1, 1, 32, m.k});
            }

            for (const DataType out_dt : {DataType::BFLOAT16, DataType::FLOAT32}) {
                CAPTURE(out_dt == DataType::FLOAT32);

                // Bitwise oracle via x_shared = true (group_parallel = false) for all kSlots slots per pool tile.
                std::array<std::vector<float>, kPool> ref_pool;
                const ttnn::Tensor ref_out_t = filled(out_dt, {1, kSlots, 32, m.n});
                for (std::uint32_t p = 0; p < kPool; ++p) {
                    bfp4_slot_matmul(SlotMode::grouped, x_pool_t[p], w_t, sel_all_slots_t, ref_out_t);
                    ref_pool[p] = read_out_f32(ref_out_t);
                }

                const std::size_t tile_row_elems = std::size_t{32} * m.n;
                const std::size_t tile_row_bytes = tile_row_elems * sizeof(float);

                for (const std::uint32_t mg : {64U, 128U}) {
                    CAPTURE(mg);
                    const std::uint32_t mt = mg / 32U;
                    const std::uint32_t kt = m.k / 32U;
                    const std::uint32_t nb = kt / ttiom::ops::detail::bfp8_block_k(kt, mt);
                    if (m.k == kGate.k && mg == 128U) {
                        CHECK(nb == 2U);
                    } else {
                        CHECK(nb == 1U);
                    }

                    std::vector<float> x_vals(std::size_t{G16} * mg * m.k);
                    for (std::uint32_t g = 0; g < G16; ++g) {
                        for (std::uint32_t r = 0; r < mt; ++r) {
                            const auto& src = x_pool[(g + r) % kPool];
                            std::copy(
                                src.begin(),
                                src.end(),
                                x_vals.begin() + static_cast<std::ptrdiff_t>(((std::size_t{g} * mt) + r) * 32 * m.k));
                        }
                    }
                    const ttnn::Tensor x_t = tile_tensor(x_vals, DataType::BFLOAT16, {1, G16, mg, m.k});
                    const ttnn::Tensor out_t = filled(out_dt, {1, G16, mg, m.n});
                    bfp4_slot_matmul(SlotMode::grouped, x_t, w_t, sel16_t, out_t);
                    const auto got = read_out_f32(out_t);
                    for (std::uint32_t g = 0; g < G16; ++g) {
                        if (sel16[g] == kBfp4Pad) {
                            const auto gslice =
                                std::span<const float>(got.data() + (std::size_t{g} * mg * m.n), std::size_t{mg} * m.n);
                            CHECK(all_pos_zero(gslice));
                            continue;
                        }
                        for (std::uint32_t r = 0; r < mt; ++r) {
                            const float* got_p = got.data() + (((std::size_t{g} * mt) + r) * tile_row_elems);
                            const float* ref_p =
                                ref_pool[(g + r) % kPool].data() + (std::size_t{sel16[g]} * tile_row_elems);
                            CHECK(std::memcmp(got_p, ref_p, tile_row_bytes) == 0);
                        }
                    }

                    // All-padding (units == 0) at Mg = 64 and Mg = 128 produces +0.0f.
                    const ttnn::Tensor x_pad_t = filled(DataType::BFLOAT16, {1, 4, mg, m.k}, 1.0f);
                    const ttnn::Tensor out_pad_t = filled(out_dt, {1, 4, mg, m.n});
                    bfp4_slot_matmul(SlotMode::grouped, x_pad_t, w_t, all_pad4_t, out_pad_t);
                    CHECK(all_pos_zero(read_out_f32(out_pad_t)));
                }

                // Exercise span > max_part_cols (= 8) clamping at nb = 2, mt = 4 (kGate, Mg = 128, G = 64:
                // 60 active * 16 nt = 960 items across 110 cores -> 8..9 items/core).
                if (m.k == kGate.k && out_dt == DataType::BFLOAT16) {
                    constexpr std::uint32_t G64 = 64;
                    std::vector<std::uint16_t> sel64(G64);
                    for (std::uint32_t g = 0; g < G64; ++g) {
                        sel64[g] = (g % 16 == 15) ? kBfp4Pad : static_cast<std::uint16_t>(g % kSlots);
                    }
                    std::vector<float> x64(std::size_t{G64} * 128 * m.k);
                    for (std::uint32_t g = 0; g < G64; ++g) {
                        for (std::uint32_t r = 0; r < 4; ++r) {
                            const auto& src = x_pool[(g + r) % kPool];
                            std::copy(
                                src.begin(),
                                src.end(),
                                x64.begin() + static_cast<std::ptrdiff_t>(((std::size_t{g} * 4) + r) * 32 * m.k));
                        }
                    }
                    const ttnn::Tensor x64_t = tile_tensor(x64, DataType::BFLOAT16, {1, G64, 128, m.k});
                    const ttnn::Tensor out64_t = filled(out_dt, {1, G64, 128, m.n});
                    bfp4_slot_matmul(SlotMode::grouped, x64_t, w_t, index_tensor(sel64), out64_t);
                    const auto got64 = read_out_f32(out64_t);
                    for (std::uint32_t g = 0; g < G64; ++g) {
                        if (sel64[g] == kBfp4Pad) {
                            const auto gslice = std::span<const float>(
                                got64.data() + (std::size_t{g} * 128 * m.n), std::size_t{128} * m.n);
                            CHECK(all_pos_zero(gslice));
                            continue;
                        }
                        for (std::uint32_t r = 0; r < 4; ++r) {
                            const float* got_p = got64.data() + (((std::size_t{g} * 4) + r) * tile_row_elems);
                            const float* ref_p =
                                ref_pool[(g + r) % kPool].data() + (std::size_t{sel64[g]} * tile_row_elems);
                            CHECK(std::memcmp(got_p, ref_p, tile_row_bytes) == 0);
                        }
                    }
                }
            }

            // G = 256 L1 CB validation smoke for Mg in {32, 64, 128} (all-pad select so runtime stays < 1 s).
            const ttnn::Tensor all_pad256_t = index_tensor(std::vector<std::uint16_t>(256, kBfp4Pad));
            for (const std::uint32_t mg : {32U, 64U, 128U}) {
                CAPTURE(mg);
                const ttnn::Tensor x256_t = ttnn::create_device_tensor(
                    dram_spec(DataType::BFLOAT16, Layout::TILE, {1, 256, mg, m.k}), &device());
                const ttnn::Tensor out256_t = ttnn::create_device_tensor(
                    dram_spec(DataType::BFLOAT16, Layout::TILE, {1, 256, mg, m.n}), &device());
                CHECK_NOTHROW(bfp4_slot_matmul(SlotMode::grouped, x256_t, w_t, all_pad256_t, out256_t));
            }
        }
    }

    TEST_CASE("device: calls allocate no device memory") {
        constexpr MatShape kAllocShape{"alloc", 64, 128};
        const ttnn::Tensor w = slot_tensor_of(kAllocShape, 2);
        const ttnn::Tensor x = filled(DataType::BFLOAT16, {1, 2, 32, 128}, 1.0f);
        const ttnn::Tensor mask = mask_tensor({1.0f, 0.0f});
        const ttnn::Tensor idx = index_tensor({1, 0});
        const ttnn::Tensor out = filled(DataType::FLOAT32, {1, 2, 32, 64});
        bfp4_slot_matmul(SlotMode::scan, x, w, mask, out);
        bfp4_slot_matmul(SlotMode::grouped, x, w, idx, out);
        bfp4_slot_matmul(SlotMode::grouped, x, w, idx, out, MathFidelity::HiFi4);
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const auto& allocator = device().allocator();
        const std::size_t dram = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
        const std::size_t l1 = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
        for (int i = 0; i < 3; ++i) {
            bfp4_slot_matmul(SlotMode::scan, x, w, mask, out);
            bfp4_slot_matmul(SlotMode::grouped, x, w, idx, out);
            bfp4_slot_matmul(SlotMode::grouped, x, w, idx, out, MathFidelity::HiFi4);
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram);
        CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1);
    }
}
