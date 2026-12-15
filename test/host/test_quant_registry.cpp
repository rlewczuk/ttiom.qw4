// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml/ref_mxfp4.h"
#include "host/cpu_features.hpp"
#include "host/kernels.hpp"
#include "ttiom/host/quant_registry.hpp"

namespace {

using namespace ttiom;
using namespace ttiom::host;

void dummy_matmul(const QuantMatmulArgs& /*args*/) {}

const char* require_fake_avx512bf16(const detail::CpuFeatures& f) { return f.avx512bf16 ? nullptr : "AVX512_BF16"; }

const char* require_no_features(const detail::CpuFeatures& /*f*/) { return nullptr; }

float fp16_to_fp32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h >> 15U) << 31U;
    const std::uint32_t exp = (h >> 10U) & 0x1FU;
    const std::uint32_t mant = h & 0x3FFU;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            const float v = std::ldexp(static_cast<float>(mant), -24);
            return sign != 0 ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13U);
    } else {
        bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
    }
    float out = 0.0F;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float bf16_to_fp32(std::uint16_t b) {
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16U;
    float out = 0.0F;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

TEST_SUITE("quant_registry") {
    TEST_CASE("register, find, require, unregister, and ScopedRegistration") {
        auto& reg = QuantRegistry::instance();
        CHECK(reg.find(gguf::Type::F32) == nullptr);

        QuantKernel k1{
            .type = gguf::Type::F32,
            .act_format = ActFormat::q8_k,
            .col_block = 32,
            .min_k_multiple = 256,
            .workspace_bytes = 0,
            .missing_cpu_feature = &require_no_features,
            .matmul_rows = &dummy_matmul,
        };
        {
            ScopedRegistration guard(k1);
            const QuantKernel* found = reg.find(gguf::Type::F32);
            REQUIRE(found != nullptr);
            CHECK(found->type == gguf::Type::F32);
            CHECK(found->act_format == ActFormat::q8_k);
            CHECK(found->col_block == 32);
            CHECK(found->min_k_multiple == 256);

            const QuantKernel& req = reg.require(gguf::Type::F32);
            CHECK(req.matmul_rows == &dummy_matmul);

            CHECK_THROWS_AS(reg.register_kernel(k1), std::logic_error);

            QuantKernel k2 = k1;
            k2.col_block = 64;
            {
                ScopedRegistration inner(k2);
                CHECK(reg.require(gguf::Type::F32).col_block == 64);
            }
            CHECK(reg.require(gguf::Type::F32).col_block == 32);
        }
        CHECK(reg.find(gguf::Type::F32) == nullptr);
    }

    TEST_CASE("invalid kernel descriptors are rejected") {
        auto& reg = QuantRegistry::instance();
        QuantKernel bad{
            .type = gguf::Type::F32,
            .act_format = ActFormat::q8_k,
            .col_block = 32,
            .min_k_multiple = 256,
            .workspace_bytes = 0,
            .missing_cpu_feature = nullptr,
            .matmul_rows = nullptr,
        };
        CHECK_THROWS_AS(reg.register_kernel(bad), std::invalid_argument);
        bad.matmul_rows = &dummy_matmul;
        bad.col_block = 0;
        CHECK_THROWS_AS(reg.register_kernel(bad), std::invalid_argument);
        bad.col_block = 32;
        bad.min_k_multiple = 0;
        CHECK_THROWS_AS(reg.register_kernel(bad), std::invalid_argument);
    }

    TEST_CASE("require throws naming unregistered type") {
        auto& reg = QuantRegistry::instance();
        try {
            (void)reg.require(gguf::Type::F32);
            FAIL("expected std::runtime_error");
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            CHECK(msg.find("F32") != std::string::npos);
        }
    }

    TEST_CASE("require throws naming missing CPU feature under ScopedCpuFeatures") {
        QuantKernel k{
            .type = gguf::Type::F32,
            .act_format = ActFormat::q8_k,
            .col_block = 32,
            .min_k_multiple = 256,
            .workspace_bytes = 0,
            .missing_cpu_feature = &require_fake_avx512bf16,
            .matmul_rows = &dummy_matmul,
        };
        ScopedRegistration guard(k);

        detail::CpuFeatures no_bf16{};
        no_bf16.avx512f = true;
        no_bf16.avx512bf16 = false;
        detail::ScopedCpuFeatures fake(no_bf16);

        try {
            (void)QuantRegistry::instance().require(gguf::Type::F32);
            FAIL("expected std::runtime_error");
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            CHECK(msg.find("AVX512_BF16") != std::string::npos);
            CHECK(msg.find("F32") != std::string::npos);
        }

        detail::CpuFeatures has_bf16{};
        has_bf16.avx512bf16 = true;
        detail::ScopedCpuFeatures fake_ok(has_bf16);
        CHECK(QuantRegistry::instance().require(gguf::Type::F32).type == gguf::Type::F32);
    }

    TEST_CASE("act_bytes and act_block_elems cover all 5 ActFormats") {
        CHECK(kActFormats == 5);
        CHECK(act_block_elems(ActFormat::bf16) == 32);
        CHECK(act_block_elems(ActFormat::fp32) == 32);
        CHECK(act_block_elems(ActFormat::q8_k) == 256);
        CHECK(act_block_elems(ActFormat::q8_0) == 32);
        CHECK(act_block_elems(ActFormat::q8_1) == 32);

        CHECK(act_bytes(ActFormat::bf16, 256) == 512);
        CHECK(act_bytes(ActFormat::fp32, 256) == 1024);
        CHECK(act_bytes(ActFormat::q8_k, 512) == 584);
        CHECK(act_bytes(ActFormat::q8_0, 64) == 68);
        CHECK(act_bytes(ActFormat::q8_1, 64) == 72);

        CHECK(act_bytes(ActFormat::bf16, 0) == 0);
        CHECK(act_bytes(ActFormat::fp32, 0) == 0);
        CHECK(act_bytes(ActFormat::q8_k, 0) == 0);

        CHECK_THROWS_AS(act_bytes(ActFormat::bf16, -32), std::invalid_argument);
        CHECK_THROWS_AS(act_bytes(ActFormat::bf16, 16), std::invalid_argument);
        CHECK_THROWS_AS(act_bytes(ActFormat::fp32, -32), std::invalid_argument);
        CHECK_THROWS_AS(act_bytes(ActFormat::fp32, 16), std::invalid_argument);
        CHECK_THROWS_AS(act_bytes(ActFormat::q8_k, 128), std::invalid_argument);
        CHECK_THROWS_AS(act_bytes(ActFormat::q8_0, 10), std::invalid_argument);
        CHECK_THROWS_AS(act_bytes(ActFormat::q8_1, 10), std::invalid_argument);

        std::array<float, 32> dummy{};
        std::array<std::byte, 128> out{};
        CHECK_THROWS_AS(quantize_act_row(ActFormat::bf16, dummy.data(), -32, out.data()), std::invalid_argument);
        CHECK_THROWS_AS(quantize_act_row(ActFormat::fp32, dummy.data(), 16, out.data()), std::invalid_argument);
        CHECK_THROWS_AS(quantize_act_row(ActFormat::q8_k, dummy.data(), 128, out.data()), std::invalid_argument);
        CHECK_THROWS_AS(quantize_act_row(ActFormat::q8_0, dummy.data(), 10, out.data()), std::invalid_argument);
        CHECK_THROWS_AS(quantize_act_row(ActFormat::q8_1, dummy.data(), 10, out.data()), std::invalid_argument);
    }

    TEST_CASE("quantize_act_row bf16 and fp32") {
        std::array<float, 32> x{};
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = static_cast<float>(static_cast<int>(i) - 16) * 0.375F + 0.01F;
        }
        if (detail::missing_mxfp4_cpu_feature(detail::detect_cpu_features()) == nullptr) {
            std::vector<std::byte> bf16_buf(act_bytes(ActFormat::bf16, 32));
            quantize_act_row(ActFormat::bf16, x.data(), 32, bf16_buf.data());
            for (std::size_t i = 0; i < x.size(); ++i) {
                std::uint16_t raw = 0;
                std::memcpy(&raw, bf16_buf.data() + i * 2, 2);
                CHECK(bf16_to_fp32(raw) == doctest::Approx(x[i]).epsilon(1e-2));
            }
        }

        std::vector<std::byte> fp32_buf(act_bytes(ActFormat::fp32, 32));
        quantize_act_row(ActFormat::fp32, x.data(), 32, fp32_buf.data());
        std::array<float, 32> roundtrip{};
        std::memcpy(roundtrip.data(), fp32_buf.data(), fp32_buf.size());
        CHECK(roundtrip == x);
    }

    TEST_CASE("quantize_act_row q8_k computes d, qs, and bsums accurately") {
        if (detail::missing_cpu_feature(detail::detect_cpu_features()) != nullptr) {
            return;
        }
        // Worked example: 256 elements, x[i] = 1.0 for i < 255, x[255] = 2.0.
        // max = 2.0 -> iscale = -127 / 2.0 = -63.5 -> d = -2.0 / 127.0.
        // qs[0..254] = round(-63.5) = -64, qs[255] = -127.
        // bsums[0..14] = 16 * (-64) = -1024; bsums[15] = 15 * (-64) + (-127) = -1087.
        std::array<float, 256> x{};
        x.fill(1.0F);
        x[255] = 2.0F;
        std::vector<std::byte> buf(act_bytes(ActFormat::q8_k, 256));
        quantize_act_row(ActFormat::q8_k, x.data(), 256, buf.data());

        float d = 0.0F;
        std::memcpy(&d, buf.data(), sizeof(d));
        CHECK(d == doctest::Approx(-2.0F / 127.0F).epsilon(1e-6));

        for (int i = 0; i < 256; ++i) {
            const auto q = static_cast<std::int8_t>(buf[4 + static_cast<std::size_t>(i)]);
            CHECK(static_cast<float>(q) * d == doctest::Approx(x[static_cast<std::size_t>(i)]).epsilon(2e-2));
        }
        for (int g = 0; g < 16; ++g) {
            std::int16_t bsum = 0;
            std::memcpy(&bsum, buf.data() + 4 + 256 + static_cast<std::size_t>(g) * 2, sizeof(bsum));
            std::int32_t expected_sum = 0;
            for (int j = 0; j < 16; ++j) {
                expected_sum += static_cast<std::int8_t>(buf[4 + static_cast<std::size_t>(g * 16 + j)]);
            }
            CHECK(bsum == expected_sum);
        }

        // All-zero block produces zero d and qs (ggml's quantize_row_q8_K_ref leaves bsums untouched since d == 0).
        std::array<float, 256> zeros{};
        std::vector<std::byte> zbuf(act_bytes(ActFormat::q8_k, 256), std::byte{0xFF});
        quantize_act_row(ActFormat::q8_k, zeros.data(), 256, zbuf.data());
        for (std::size_t i = 0; i < sizeof(float) + 256; ++i) {
            CHECK(zbuf[i] == std::byte{0});
        }
    }

    TEST_CASE("quantize_act_row q8_0 matches ggml reference") {
        std::array<float, 64> x{};
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = static_cast<float>(static_cast<int>(i) - 31) * 0.25F;
        }
        std::vector<std::byte> got(act_bytes(ActFormat::q8_0, 64));
        std::vector<std::byte> ref(act_bytes(ActFormat::q8_0, 64));
        quantize_act_row(ActFormat::q8_0, x.data(), 64, got.data());
        quantize_row_q8_0_ref(x.data(), ref.data(), 64);
        CHECK(got == ref);
    }

    TEST_CASE("quantize_act_row q8_1 computes d, s, and qs accurately") {
        std::array<float, 32> x{};
        x.fill(1.0F);
        x[31] = 2.0F;
        std::vector<std::byte> buf(act_bytes(ActFormat::q8_1, 32));
        quantize_act_row(ActFormat::q8_1, x.data(), 32, buf.data());

        std::uint16_t d_bits = 0, s_bits = 0;
        std::memcpy(&d_bits, buf.data(), 2);
        std::memcpy(&s_bits, buf.data() + 2, 2);
        const float d = fp16_to_fp32(d_bits);
        const float s = fp16_to_fp32(s_bits);

        const float expected_d = 2.0F / 127.0F;
        CHECK(d == doctest::Approx(expected_d).epsilon(1e-3));
        std::int32_t sum_q = 0;
        for (int j = 0; j < 32; ++j) {
            const auto q = static_cast<std::int8_t>(buf[4 + static_cast<std::size_t>(j)]);
            CHECK(q == (j == 31 ? 127 : 64));
            sum_q += q;
        }
        CHECK(s == doctest::Approx(d * static_cast<float>(sum_q)).epsilon(1e-3));
    }

    TEST_CASE("default registry registers MXFP4, BF16, and F16 with ISA gating") {
        const auto& reg = QuantRegistry::instance();

        const QuantKernel* mxfp4 = reg.find(gguf::Type::MXFP4);
        REQUIRE(mxfp4 != nullptr);
        CHECK(mxfp4->act_format == ActFormat::bf16);
        CHECK(mxfp4->col_block == 32);
        CHECK(mxfp4->min_k_multiple == 32);
        CHECK(mxfp4->workspace_bytes == 0);
        CHECK(mxfp4->missing_cpu_feature != nullptr);
        CHECK(mxfp4->matmul_rows != nullptr);

        const QuantKernel* bf16 = reg.find(gguf::Type::BF16);
        REQUIRE(bf16 != nullptr);
        CHECK(bf16->act_format == ActFormat::bf16);
        CHECK(bf16->col_block == 32);
        CHECK(bf16->min_k_multiple == 32);
        CHECK(bf16->workspace_bytes == 0);
        CHECK(bf16->missing_cpu_feature != nullptr);
        CHECK(bf16->matmul_rows != nullptr);

        const QuantKernel* f16 = reg.find(gguf::Type::F16);
        REQUIRE(f16 != nullptr);
        CHECK(f16->act_format == ActFormat::fp32);
        CHECK(f16->col_block == 32);
        CHECK(f16->min_k_multiple == 32);
        CHECK(f16->workspace_bytes == 0);
        CHECK(f16->missing_cpu_feature != nullptr);
        CHECK(f16->matmul_rows != nullptr);

        // Missing AVX512_BF16 rejects MXFP4 and BF16, but still allows F16.
        detail::CpuFeatures f16_only{};
        f16_only.avx512f = true;
        f16_only.f16c = true;
        f16_only.fma = true;
        f16_only.avx512bw = true;
        f16_only.avx512dq = true;
        f16_only.avx512vl = true;
        f16_only.avx512bf16 = false;
        {
            detail::ScopedCpuFeatures fake(f16_only);
            for (const gguf::Type t : {gguf::Type::MXFP4, gguf::Type::BF16}) {
                try {
                    (void)reg.require(t);
                    FAIL("expected std::runtime_error");
                } catch (const std::runtime_error& e) {
                    const std::string msg = e.what();
                    CHECK(msg.find(gguf::type_name(t)) != std::string::npos);
                    CHECK(msg.find("AVX512_BF16") != std::string::npos);
                }
            }
            CHECK(reg.require(gguf::Type::F16).type == gguf::Type::F16);
        }

        // Missing F16C rejects F16 naming F16 and F16C.
        detail::CpuFeatures no_f16c = f16_only;
        no_f16c.f16c = false;
        {
            detail::ScopedCpuFeatures fake(no_f16c);
            try {
                (void)reg.require(gguf::Type::F16);
                FAIL("expected std::runtime_error");
            } catch (const std::runtime_error& e) {
                const std::string msg = e.what();
                CHECK(msg.find("F16") != std::string::npos);
                CHECK(msg.find("F16C") != std::string::npos);
            }
        }
    }

    TEST_CASE("default registry registers all 19 GGML quant kernels with ISA gating") {
        const auto& reg = QuantRegistry::instance();

        struct Expected {
            gguf::Type type;
            ActFormat act_format;
            int col_block;
            int min_k_multiple;
            std::size_t workspace_bytes;
        };

        const std::size_t ista_ws = detail::matmul_workspace_bytes();
        CHECK(ista_ws > 0);

        const std::array<Expected, 19> expected = {{
            {gguf::Type::Q4_0, ActFormat::q8_0, 32, 32, 0},
            {gguf::Type::Q4_1, ActFormat::q8_1, 32, 32, 0},
            {gguf::Type::Q5_0, ActFormat::q8_0, 32, 32, 0},
            {gguf::Type::Q5_1, ActFormat::q8_1, 32, 32, 0},
            {gguf::Type::Q8_0, ActFormat::q8_0, 32, 32, 0},
            {gguf::Type::Q2_K, ActFormat::q8_k, 32, 256, 0},
            {gguf::Type::Q3_K, ActFormat::q8_k, 32, 256, 0},
            {gguf::Type::Q4_K, ActFormat::q8_k, 32, 256, 0},
            {gguf::Type::Q5_K, ActFormat::q8_k, 32, 256, 0},
            {gguf::Type::Q6_K, ActFormat::q8_k, 32, 256, 0},
            {gguf::Type::IQ1_S, ActFormat::q8_k, 32, 256, 0},
            {gguf::Type::IQ1_M, ActFormat::q8_k, 32, 256, 0},
            {gguf::Type::IQ3_S, ActFormat::q8_k, 32, 256, 0},
            {gguf::Type::IQ4_XS, ActFormat::q8_k, 32, 256, 0},
            {gguf::Type::IQ4_NL, ActFormat::q8_0, 32, 32, 0},
            {gguf::Type::IQ2_XXS, ActFormat::q8_k, 64, 256, ista_ws},
            {gguf::Type::IQ2_XS, ActFormat::q8_k, 64, 256, ista_ws},
            {gguf::Type::IQ2_S, ActFormat::q8_k, 64, 256, ista_ws},
            {gguf::Type::IQ3_XXS, ActFormat::q8_k, 64, 256, ista_ws},
        }};

        detail::CpuFeatures all_ok{};
        all_ok.avx2 = true;
        all_ok.fma = true;
        all_ok.f16c = true;
        all_ok.avx512f = true;
        all_ok.avx512bw = true;
        all_ok.avx512dq = true;
        all_ok.avx512vl = true;
        all_ok.avx512vnni = true;
        all_ok.avx512vpopcntdq = true;

        for (const Expected& e : expected) {
            CAPTURE(gguf::type_name(e.type));
            const QuantKernel* k = reg.find(e.type);
            REQUIRE(k != nullptr);
            CHECK(k->type == e.type);
            CHECK(k->act_format == e.act_format);
            CHECK(k->col_block == e.col_block);
            CHECK(k->min_k_multiple == e.min_k_multiple);
            CHECK(k->workspace_bytes == e.workspace_bytes);
            CHECK(k->missing_cpu_feature != nullptr);
            CHECK(k->matmul_rows != nullptr);

            {
                detail::ScopedCpuFeatures fake(all_ok);
                CHECK(reg.require(e.type).type == e.type);
            }
            {
                detail::CpuFeatures no_vnni = all_ok;
                no_vnni.avx512vnni = false;
                detail::ScopedCpuFeatures fake(no_vnni);
                try {
                    (void)reg.require(e.type);
                    FAIL("expected std::runtime_error for missing AVX512_VNNI");
                } catch (const std::runtime_error& ex) {
                    const std::string msg = ex.what();
                    CHECK(msg.find(gguf::type_name(e.type)) != std::string::npos);
                    CHECK(msg.find("AVX512_VNNI") != std::string::npos);
                }
            }
            {
                detail::CpuFeatures no_vpopcnt = all_ok;
                no_vpopcnt.avx512vpopcntdq = false;
                detail::ScopedCpuFeatures fake(no_vpopcnt);
                try {
                    (void)reg.require(e.type);
                    FAIL("expected std::runtime_error for missing AVX512_VPOPCNTDQ");
                } catch (const std::runtime_error& ex) {
                    const std::string msg = ex.what();
                    CHECK(msg.find(gguf::type_name(e.type)) != std::string::npos);
                    CHECK(msg.find("AVX512_VPOPCNTDQ") != std::string::npos);
                }
            }
        }
    }
}

}  // namespace
