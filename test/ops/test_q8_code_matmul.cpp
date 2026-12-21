// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <string_view>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ops/q8_code_matmul/plan.hpp"
#include "q8_reference.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

using namespace ttiom::ops;
using tt::tt_metal::HostBuffer;
using tt::tt_metal::Layout;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;
using ttnn::Tensor;

namespace {

constexpr std::size_t kTileBytes = kQ8CodeTileBytes;
constexpr std::size_t kStripBytes = kQ8ScaleStripBytes;

// Representative Blackhole P150a 11x10 compute grid and 8 DRAM-optimal NOC_0 workers on 8 distinct rows.
DenseStreamDeviceInfo p150a_device() {
    DenseStreamDeviceInfo info;
    info.banks = 8;
    info.grid_x = 11;
    info.grid_y = 10;
    info.l1_available_bytes = 1350ULL << 10;
    info.optimal_dram_workers = {{0, 0}, {0, 2}, {0, 4}, {0, 6}, {10, 1}, {10, 3}, {10, 5}, {10, 7}};
    return info;
}

std::uint16_t rd_u16(const std::byte* p) {
    return static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[0])) |
           static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[1]) << 8U);
}

void wr_u16(std::byte* p, std::uint16_t v) {
    p[0] = static_cast<std::byte>(v & 0xFFU);
    p[1] = static_cast<std::byte>((v >> 8U) & 0xFFU);
}

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
    float f = 0.0F;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::uint16_t float_to_bf16_rne(float v) {
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t rb = 0x7FFFU + ((b >> 16U) & 1U);
    return static_cast<std::uint16_t>((b + rb) >> 16U);
}

float tf32_truncate(float v) {
    std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    b &= ~0x1FFFU;
    return std::bit_cast<float>(b);
}

std::uint64_t mix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// Deterministic Q8_0 blocks for output rows [row_offset, row_offset + n) of a [N, K] matrix. Mixes normal scales,
// binary16 subnormal scales (~0.6 %), zero groups (~0.1 %) and both signs of |q| <= 127 (no -128, as real weights).
std::vector<std::byte> make_raw_q8_blocks(
    std::uint32_t n, std::uint32_t k, std::uint64_t seed, std::uint64_t row_offset = 0) {
    const std::uint32_t kt = k / 32U;
    std::vector<std::byte> out(std::size_t{n} * kt * kQ8BlockBytes);
    for (std::uint32_t col = 0; col < n; ++col) {
        const std::uint64_t gcol = row_offset + col;
        for (std::uint32_t kt_i = 0; kt_i < kt; ++kt_i) {
            std::byte* block = out.data() + (std::size_t{col} * kt + kt_i) * kQ8BlockBytes;
            const std::uint64_t h =
                mix64(seed ^ (gcol * 0x9E3779B97F4A7C15ULL) ^ (std::uint64_t{kt_i} * 0xD1B54A32D192ED03ULL));
            const std::uint32_t mode = static_cast<std::uint32_t>(h % 1024U);
            std::uint16_t d_bits = 0;
            if (mode != 0U) {
                if (mode <= 6U) {
                    d_bits = static_cast<std::uint16_t>(1U + ((h >> 16U) % 0x3FFU));
                } else {
                    const float d = 0.001F + static_cast<float>((h >> 24U) % 2000U) * 0.00005F;
                    d_bits = q8_narrow_binary16_rne(d);
                }
            }
            wr_u16(block, d_bits);
            for (std::uint32_t i = 0; i < 32; ++i) {
                int q = 0;
                if (d_bits != 0U) {
                    const std::uint64_t hq = mix64(h + (std::uint64_t{i} + 1U) * 0x9E3779B97F4A7C15ULL);
                    q = static_cast<int>(hq % 255U) - 127;
                }
                block[2 + i] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
            }
        }
    }
    return out;
}

std::vector<float> make_x_values(std::uint32_t rows, std::uint32_t k, std::uint32_t seed, float scale = 0.25F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, scale);
    std::vector<float> v(std::size_t{rows} * k);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

// Student-t with df = 3: z / sqrt(chi2_3 / 3).
std::vector<float> make_heavy_tail_values(std::uint32_t rows, std::uint32_t k, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> v(std::size_t{rows} * k);
    for (float& x : v) {
        const float z = dist(rng);
        const float c = dist(rng) * dist(rng) + dist(rng) * dist(rng) + dist(rng) * dist(rng);
        x = 0.5F * z / std::sqrt(std::max(c, 1e-6F) / 3.0F);
    }
    return v;
}

struct RealQ8Fixture {
    std::uint32_t k = 0;
    std::uint32_t n = 0;
    std::uint64_t tensor_row = 0;
    std::uint64_t orig_n = 0;
    std::vector<std::byte> raw;
};

// test/data/q8/blk0_ssm_beta_alpha_r17.bin: 32 output rows (row 17..48) of
// Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf `blk.0.ssm_beta_alpha.weight`
// [K=2048, N=64] Q8_0, file byte offset 17,740,640, sha256
// a4ff3a75df65fd1f57cfce8fa47abc13a83e67fc9471eafa38d0d2bc29b7d4f6. Header: 8-byte magic "TTIOMQ8\0", u32 K, u32 N, u64
// tensor row offset, u64 original N; then raw Q8_0 blocks [N, K].
RealQ8Fixture load_real_q8_fixture() {
    const std::string path = std::string(TTIOM_SOURCE_DIR) + "/test/data/q8/blk0_ssm_beta_alpha_r17.bin";
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) {
        throw std::runtime_error("cannot open real Q8 fixture");
    }
    const std::vector<char> chars((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<std::byte> bytes(chars.size());
    std::memcpy(bytes.data(), chars.data(), chars.size());
    if (bytes.size() <= 32 ||
        std::string_view(reinterpret_cast<const char*>(bytes.data()), 8) != std::string_view("TTIOMQ8\0", 8)) {
        throw std::runtime_error("bad real Q8 fixture header");
    }
    const auto rd_u32 = [](const std::byte* p) {
        return static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[0])) |
               (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[1])) << 8U) |
               (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[2])) << 16U) |
               (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[3])) << 24U);
    };
    const auto rd_u64 = [&](const std::byte* p) {
        return std::uint64_t{rd_u32(p)} | (std::uint64_t{rd_u32(p + 4)} << 32U);
    };
    const std::byte* head = bytes.data() + 8;
    RealQ8Fixture out;
    out.k = rd_u32(head);
    out.n = rd_u32(head + 4);
    out.tensor_row = rd_u64(head + 8);
    out.orig_n = rd_u64(head + 16);
    out.raw.assign(bytes.begin() + 32, bytes.end());
    return out;
}

Tensor upload_tile_fp32(
    ttnn::MeshDevice& dev,
    const std::vector<float>& vals,
    std::uint32_t rows,
    std::uint32_t cols,
    DataType dt,
    const MemoryConfig& mc = MemoryConfig{}) {
    const TensorSpec fp32_spec(
        ttnn::Shape({1, 1, rows, cols}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{}));
    Tensor t = Tensor::from_vector(vals, fp32_spec, &dev);
    if (dt != DataType::FLOAT32) {
        t = ttnn::typecast(t, dt);
    }
    if (mc != MemoryConfig{}) {
        t = ttnn::to_memory_config(t, mc);
    }
    return t;
}

std::vector<float> read_row_major_fp32(const Tensor& t) {
    Tensor rm = ttnn::to_layout(ttnn::typecast(t, DataType::FLOAT32), Layout::ROW_MAJOR);
    return rm.to_vector<float>();
}

Q8CodeMatmulPlan plan_for(
    ttnn::MeshDevice& dev,
    std::uint32_t k,
    std::uint32_t n,
    const Q8CodeMatmulConfig& cfg = {},
    DataType x_dt = DataType::BFLOAT16,
    DataType out_dt = DataType::BFLOAT16) {
    return plan_q8_code_matmul(k, n, dense_stream_device_info(dev), cfg, x_dt, out_dt);
}

struct DeviceQ8Weight {
    Tensor code;
    Tensor scale;
};

DeviceQ8Weight make_device_weight(
    ttnn::MeshDevice& dev,
    std::span<const std::byte> raw,
    std::uint32_t k,
    std::uint32_t n,
    const Q8CodeMatmulConfig& cfg = {}) {
    const Q8CodeMatmulPlan plan = plan_for(dev, k, n, cfg);
    const Q8CodeGeometry& geom = plan.geometry;
    std::vector<std::byte> code_h(geom.padded_code_bytes);
    std::vector<std::byte> scale_h(geom.padded_scale_bytes);
    const auto err = pack_q8_0_bank_local(raw, k, n, geom.banks, code_h, scale_h);
    if (err.has_value()) {
        throw std::runtime_error("test weight pack failed: " + std::to_string(static_cast<int>(*err)));
    }
    const MemoryConfig w_mc = q8_code_weight_memory_config(plan, dev);
    std::vector<std::uint32_t> code_words(code_h.size() / 4U);
    std::memcpy(code_words.data(), code_h.data(), code_h.size());
    const TensorSpec code_spec(
        ttnn::Shape({1, 1, geom.nt_per_bank * 32U, geom.banks * k}),
        TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), w_mc));
    Tensor code = Tensor(HostBuffer(std::move(code_words)), code_spec).to_device(&dev, w_mc);

    const MemoryConfig s_mc = q8_code_scale_memory_config(plan, dev);
    std::vector<std::uint16_t> scale_words(scale_h.size() / 2U);
    for (std::size_t i = 0; i < scale_words.size(); ++i) {
        scale_words[i] = rd_u16(scale_h.data() + i * 2U);
    }
    const TensorSpec scale_spec(
        ttnn::Shape({1, 1, geom.nt_per_bank, geom.banks * geom.kt * 32U}),
        TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), s_mc));
    Tensor scale = Tensor(HostBuffer(std::move(scale_words)), scale_spec).to_device(&dev, s_mc);
    return DeviceQ8Weight{std::move(code), std::move(scale)};
}

void run_q8(
    ttnn::MeshDevice& dev,
    const Tensor& x,
    const DeviceQ8Weight& w,
    const Tensor& out,
    const Q8CodeMatmulConfig& cfg = {}) {
    q8_code_matmul(x, w.code, w.scale, out, cfg);
    tt::tt_metal::distributed::Finish(dev.mesh_command_queue());
}

void check_rows_bound(
    std::span<const float> got, const ttiom::test::q8::Reference& ref, std::uint32_t rows, std::uint32_t n) {
    const auto check = ttiom::test::q8::check_bound(got, ref, rows, n);
    CAPTURE(check.failures);
    CAPTURE(check.max_ratio);
    CAPTURE(check.first_row);
    CAPTURE(check.first_col);
    CHECK(check.failures == 0);
    CHECK(check.max_ratio <= 1.0);
}

// Spacing of the BF16 grid at a magnitude: BF16 has 7 mantissa bits, normal spacing is 2^(e - 7), subnormal 2^-133.
double bf16_spacing(double magnitude) {
    if (!(magnitude > 0.0)) {
        return std::ldexp(1.0, -133);
    }
    const int e = std::max(std::ilogb(magnitude), -126);
    return std::ldexp(1.0, e - 7);
}

// Checks a BF16 output read back as float against the FP32 oracle: the device rounds its FP32 result (which is
// within abs_bound of ref.y) to BF16 RNE, so |got - bf16_rne(ref.y)| <= abs_bound + one BF16 spacing.
void check_rows_bf16_bound(
    std::span<const float> got, const ttiom::test::q8::Reference& ref, std::uint32_t rows, std::uint32_t n) {
    ttiom::test::q8::Reference rounded = ref;
    for (std::size_t i = 0; i < ref.y.size(); ++i) {
        rounded.y[i] = bf16_to_float(float_to_bf16_rne(ref.y[i]));
        const double bound = ref.abs_bound[i];
        rounded.abs_bound[i] =
            bound == 0.0 ? 0.0 : bound + bf16_spacing(std::fabs(static_cast<double>(ref.y[i])) + bound);
    }
    check_rows_bound(got, rounded, rows, n);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("q8 geometry, checked bytes, 9.0 bpw useful and nt=9 padding") {
        const Q8CodeGeometry g = q8_code_geometry(2048, 8192, 8);
        CHECK(g.kt == 64);
        CHECK(g.nt == 256);
        CHECK(g.nt_per_bank == 32);
        CHECK(g.n_padded == 8192);
        CHECK(g.useful_tiles == 16384);
        CHECK(g.padded_tiles == 16384);
        CHECK(g.useful_code_bytes == 16384ULL * 1088ULL);
        CHECK(g.useful_scale_bytes == 16384ULL * 64ULL);
        CHECK(g.useful_bytes == 16384ULL * 1152ULL);
        CHECK(g.useful_bytes * 8ULL == 9ULL * 2048ULL * 8192ULL);
        CHECK(g.padded_bytes == g.useful_bytes);

        const Q8CodeGeometry g9 = q8_code_geometry(256, 288, 8);
        CHECK(g9.kt == 8);
        CHECK(g9.nt == 9);
        CHECK(g9.nt_per_bank == 2);
        CHECK(g9.n_padded == 512);
        CHECK(g9.useful_tiles == 72);
        CHECK(g9.padded_tiles == 128);
        CHECK(g9.useful_bytes == 72ULL * 1152ULL);
        CHECK(g9.padded_code_bytes == 128ULL * 1088ULL);
        CHECK(g9.padded_scale_bytes == 128ULL * 64ULL);
        CHECK(g9.padded_bytes == 128ULL * 1152ULL);

        const Q8CodeGeometry checked = q8_code_checked_bytes(256, 288, 8, g9.padded_code_bytes, g9.padded_scale_bytes);
        CHECK(checked.padded_tiles == 128);
        CHECK_THROWS_AS(
            q8_code_checked_bytes(256, 288, 8, g9.padded_code_bytes - 1, g9.padded_scale_bytes), std::invalid_argument);
        CHECK_THROWS_AS(
            q8_code_checked_bytes(256, 288, 8, g9.padded_code_bytes, g9.padded_scale_bytes + 1), std::invalid_argument);
        CHECK_THROWS_AS(q8_code_geometry(2040, 8192, 8), std::invalid_argument);
        CHECK_THROWS_AS(q8_code_geometry(2048, 8190, 8), std::invalid_argument);
        CHECK_THROWS_AS(q8_code_geometry(2048, 8192, 0), std::invalid_argument);
    }

    TEST_CASE("q8 planner fits the FP32 scale CB and rejects invalid configs") {
        const auto dev = p150a_device();
        const Q8CodeMatmulPlan p = plan_q8_code_matmul(2048, 8192, dev);
        CHECK(p.dense.weight_format == WeightFormat::Q8Code);
        CHECK(p.dense.layout == DenseStreamLayout::BankLocalNMajor);
        CHECK(p.dense.fidelity == MathFidelity::HiFi4);
        CHECK(p.dense.blk_k > 0);
        CHECK(p.dense.kt % p.dense.blk_k == 0);
        CHECK(p.l1_bytes <= dev.l1_available_bytes);
        CHECK(p.code_ring_bytes == p.dense.ring_depth * p.dense.blk_k * 1088ULL);
        CHECK(p.scale_ring_bytes == p.dense.ring_depth * p.dense.blk_k * 4096ULL);
        CHECK(p.l1_bytes == p.dense.cb_bytes + p.scale_ring_bytes + p.dense.blk_k * 64ULL);

        // K=8192 FP32 x and FP32 out: the scale CB must be included in the blk_k / ring_depth search.
        const Q8CodeMatmulPlan pf = plan_q8_code_matmul(8192, 2048, dev, {}, DataType::FLOAT32, DataType::FLOAT32);
        CHECK(pf.dense.blk_k > 0);
        CHECK(pf.dense.kt % pf.dense.blk_k == 0);
        CHECK(pf.l1_bytes <= dev.l1_available_bytes);

        const Q8CodeMatmulPlan p9 = plan_q8_code_matmul(256, 288, dev);
        CHECK(p9.geometry.nt == 9);
        CHECK(p9.dense.nt_per_bank == 2);
        CHECK(p9.geometry.n_padded == 512);

        Q8CodeMatmulConfig rot;
        rot.layout = DenseStreamLayout::RotatingBank;
        CHECK_THROWS_AS(plan_q8_code_matmul(256, 256, dev, rot), std::invalid_argument);
        Q8CodeMatmulConfig h2;
        h2.fidelity = MathFidelity::HiFi2;
        CHECK_THROWS_AS(plan_q8_code_matmul(256, 256, dev, h2), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_q8_code_matmul(256, 256, dev, {}, DataType::BFLOAT8_B, DataType::BFLOAT16), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_q8_code_matmul(256, 256, dev, {}, DataType::BFLOAT16, DataType::UINT16), std::invalid_argument);
        CHECK_THROWS_AS(plan_q8_code_matmul(256, 255, dev), std::invalid_argument);
        Q8CodeMatmulConfig bad_k;
        bad_k.blk_k = 3;
        CHECK_THROWS_AS(plan_q8_code_matmul(256, 256, dev, bad_k), std::invalid_argument);
        Q8CodeMatmulConfig bad_r;
        bad_r.ring_depth = 9;
        CHECK_THROWS_AS(plan_q8_code_matmul(256, 256, dev, bad_r), std::invalid_argument);
    }

    TEST_CASE("q8_widen_binary16 is exact for all 65536 binary16 patterns") {
        for (std::uint32_t h = 0; h < 65536U; ++h) {
            const float got = q8_widen_binary16(static_cast<std::uint16_t>(h));
            const std::uint32_t sign = (h & 0x8000U) << 16U;
            const std::uint32_t exp = (h >> 10U) & 0x1FU;
            const std::uint32_t frac = h & 0x3FFU;
            std::uint32_t expected = 0;
            if (exp == 0U) {
                if (frac == 0U) {
                    expected = sign;
                } else {
                    // Independent formula through double; a binary16 subnormal is a normal binary32 value exactly.
                    const double d = std::ldexp(static_cast<double>(frac), -24);
                    const float f = static_cast<float>((sign != 0U) ? -d : d);
                    expected = std::bit_cast<std::uint32_t>(f);
                }
            } else if (exp == 31U) {
                expected = sign | (0xFFU << 23U) | (frac << 13U);
            } else {
                const double d = std::ldexp(static_cast<double>(1024U + frac), static_cast<int>(exp) - 25);
                const float f = static_cast<float>((sign != 0U) ? -d : d);
                expected = std::bit_cast<std::uint32_t>(f);
            }
            if (std::bit_cast<std::uint32_t>(got) != expected) {
                CAPTURE(h);
                CAPTURE(std::bit_cast<std::uint32_t>(got));
                CAPTURE(expected);
                CHECK(false);
                break;
            }
        }
    }

    TEST_CASE("q8_narrow_binary16_rne matches hand-computed RNE examples") {
        struct Case {
            float v;
            std::uint16_t bits;
        };
        const Case cases[] = {
            {0.0F, 0x0000},
            {-0.0F, 0x8000},
            {1.0F, 0x3C00},
            {-2.0F, 0xC000},
            {0.5F, 0x3800},
            {65504.0F, 0x7BFF},
            {65519.0F, 0x7BFF},
            {65520.0F, 0x7C00},  // tie between 65504 and 65536 -> even mantissa 65536 -> inf
            {65536.0F, 0x7C00},
            {std::ldexp(1.0F, -24), 0x0001},
            {std::ldexp(1.0F, -25), 0x0000},         // tie between 0 and 1 -> even 0
            {3.0F * std::ldexp(1.0F, -25), 0x0002},  // tie between 1 and 2 -> even 2
            {5.0F * std::ldexp(1.0F, -25), 0x0002},  // tie between 2 and 3 -> even 2
            {1.0F + std::ldexp(1.0F, -11), 0x3C00},  // tie between 0x3C00 and 0x3C01 -> even 0x3C00
            {1.0F + 3.0F * std::ldexp(1.0F, -11), 0x3C02},
        };
        for (const Case& c : cases) {
            CHECK(q8_narrow_binary16_rne(c.v) == c.bits);
        }
        const std::uint16_t nan_bits = q8_narrow_binary16_rne(std::numeric_limits<float>::quiet_NaN());
        CHECK((nan_bits & 0x7C00U) == 0x7C00U);
        CHECK((nan_bits & 0x3FFU) != 0U);
        CHECK(q8_narrow_binary16_rne(std::numeric_limits<float>::infinity()) == 0x7C00U);
        CHECK(q8_narrow_binary16_rne(-std::numeric_limits<float>::infinity()) == 0xFC00U);
    }

    TEST_CASE("Q8_0 packer round-trips codes/scales, nt=9 padding and preserves scale bits") {
        constexpr std::uint32_t K = 64;
        constexpr std::uint32_t N = 288;  // nt = 9, nt_per_bank = 2
        constexpr std::uint32_t banks = 8;
        const Q8CodeGeometry geom = q8_code_geometry(K, N, banks);
        const std::uint32_t kt = K / 32U;

        std::vector<std::byte> raw(std::size_t{N} * kt * kQ8BlockBytes);
        auto block_of = [&](std::uint32_t col, std::uint32_t kt_i) -> std::byte* {
            return raw.data() + (std::size_t{col} * kt + kt_i) * kQ8BlockBytes;
        };
        for (std::uint32_t col = 0; col < N; ++col) {
            for (std::uint32_t kt_i = 0; kt_i < kt; ++kt_i) {
                std::byte* block = block_of(col, kt_i);
                std::uint16_t d_bits = 0;
                if (col % 13U == 0U && kt_i == 1U) {
                    d_bits = 0;  // +0.0
                } else if (col == 5U && kt_i == 0U) {
                    d_bits = 0x8000U;  // -0.0
                } else if (col == 9U && kt_i == 0U) {
                    d_bits = 0xBD40U;  // negative normal (-1.3125)
                } else if (col % 11U == 4U) {
                    d_bits = static_cast<std::uint16_t>(0x8001U | ((col * 37U) % 0x3FFU));  // negative subnormal
                } else if (col % 7U == 3U) {
                    d_bits = static_cast<std::uint16_t>(1U + (col % 0x3FFU));  // positive subnormal
                } else {
                    d_bits = static_cast<std::uint16_t>(0x3C00U + ((col * 7U + kt_i) % 0x200U));
                }
                wr_u16(block, d_bits);
                for (std::uint32_t i = 0; i < 32; ++i) {
                    int q = 0;
                    if (d_bits != 0U) {
                        q = static_cast<int>((col * 31U + kt_i * 17U + i * 11U) % 255U) - 127;
                    }
                    block[2 + i] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
                }
            }
        }
        std::size_t neg_normal = 0;
        std::size_t neg_subnormal = 0;
        std::size_t neg_zero = 0;
        for (std::uint32_t col = 0; col < N; ++col) {
            for (std::uint32_t kt_i = 0; kt_i < kt; ++kt_i) {
                const std::uint16_t d = rd_u16(block_of(col, kt_i));
                if ((d & 0x8000U) == 0U) {
                    continue;
                }
                const std::uint16_t exp = static_cast<std::uint16_t>((d >> 10U) & 0x1FU);
                const std::uint16_t frac = static_cast<std::uint16_t>(d & 0x3FFU);
                if (exp == 0U) {
                    ++((frac == 0U) ? neg_zero : neg_subnormal);
                } else {
                    ++neg_normal;
                }
            }
        }
        CHECK(neg_normal > 0);
        CHECK(neg_subnormal > 0);
        CHECK(neg_zero == 1);

        std::vector<std::byte> code(geom.padded_code_bytes, std::byte{0xAA});
        std::vector<std::byte> scale(geom.padded_scale_bytes, std::byte{0xAA});
        const auto err = pack_q8_0_bank_local(raw, K, N, banks, code, scale);
        REQUIRE_FALSE(err.has_value());

        // Unpack to logical [kt, nt] tile order and check trailing padding is zero.
        std::vector<std::byte> code_u = code;
        std::vector<std::byte> scale_u = scale;
        unpack_bank_local_nmajor_inplace(code_u, kTileBytes, geom.kt, geom.nt, geom.banks);
        unpack_bank_local_nmajor_inplace(scale_u, kStripBytes, geom.kt, geom.nt, geom.banks);
        for (std::uint64_t t = geom.useful_tiles; t < geom.padded_tiles; ++t) {
            for (std::size_t b = 0; b < kTileBytes; ++b) {
                REQUIRE(code_u[t * kTileBytes + b] == std::byte{0});
            }
            for (std::size_t b = 0; b < kStripBytes; ++b) {
                REQUIRE(scale_u[t * kStripBytes + b] == std::byte{0});
            }
        }
        for (std::uint32_t kt_i = 0; kt_i < kt; ++kt_i) {
            for (std::uint32_t nt_i = 0; nt_i < geom.nt; ++nt_i) {
                const std::uint64_t idx = std::uint64_t{kt_i} * geom.nt + nt_i;
                std::int8_t codes[1024];
                q8_decode_tile(std::span<const std::byte>(code_u.data() + idx * kTileBytes, kTileBytes), codes);
                for (std::uint32_t j = 0; j < 32; ++j) {
                    const std::uint32_t col = nt_i * 32U + j;
                    const std::byte* block = block_of(col, kt_i);
                    for (std::uint32_t i = 0; i < 32; ++i) {
                        const int q = static_cast<std::int8_t>(std::to_integer<std::uint8_t>(block[2 + i]));
                        REQUIRE(static_cast<int>(codes[i * 32U + j]) == q);
                    }
                    REQUIRE(q8_read_scale_word(scale_u, idx, j) == rd_u16(block));
                }
            }
        }

        // Shared reader matches the raw dequantization over the whole chunk.
        const Q8CodeReader reader(code, scale, geom);
        const std::vector<float> w = reader.dequantize();
        for (std::size_t k_i = 0; k_i < K; ++k_i) {
            for (std::size_t col = 0; col < N; ++col) {
                const std::uint32_t kt_i = static_cast<std::uint32_t>(k_i / 32U);
                const std::uint32_t i = static_cast<std::uint32_t>(k_i % 32U);
                const std::byte* block = block_of(static_cast<std::uint32_t>(col), kt_i);
                const float d = q8_widen_binary16(rd_u16(block));
                const int q = static_cast<std::int8_t>(std::to_integer<std::uint8_t>(block[2 + i]));
                REQUIRE(w[k_i * N + col] == d * static_cast<float>(q));
            }
        }
        const Q8CodeGeometry checked = q8_code_checked_bytes(K, N, banks, code.size(), scale.size());
        CHECK(checked.padded_tiles == geom.padded_tiles);
    }

    TEST_CASE("Q8_0 packer representable -128 group, rejection and untouched outputs") {
        constexpr std::uint32_t K = 32;
        constexpr std::uint32_t N = 32;
        constexpr std::uint32_t banks = 1;
        const Q8CodeGeometry geom = q8_code_geometry(K, N, banks);

        auto build_raw = [&](std::vector<std::int8_t> q0_by_output) {
            std::vector<std::byte> raw(std::size_t{N} * kQ8BlockBytes);
            for (std::uint32_t col = 0; col < N; ++col) {
                std::byte* block = raw.data() + col * kQ8BlockBytes;
                wr_u16(block, 0x3C00U);
                for (int i = 0; i < 32; ++i) {
                    block[2 + i] = std::byte{0};
                }
                block[2] =
                    static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q0_by_output[col])));
            }
            return raw;
        };

        // Face-row group f=0, fr=0 holds K=i=0 and outputs j=0..15; all even including -128 -> exponent 134.
        std::vector<std::int8_t> q0(N, 0);
        q0[0] = -128;
        q0[1] = 126;
        q0[2] = -2;
        q0[3] = 4;
        q0[16] = 1;  // other face-row group (j=16..31): odd is fine, no -128 there
        std::vector<std::byte> raw = build_raw(q0);
        std::vector<std::byte> code(geom.padded_code_bytes, std::byte{0});
        std::vector<std::byte> scale(geom.padded_scale_bytes, std::byte{0});
        REQUIRE_FALSE(pack_q8_0_bank_local(raw, K, N, banks, code, scale).has_value());

        std::int8_t decoded[1024];
        q8_decode_tile(std::span<const std::byte>(code.data(), kTileBytes), decoded);
        CHECK(decoded[0 * 32 + 0] == -128);
        CHECK(decoded[0 * 32 + 1] == 126);
        CHECK(decoded[0 * 32 + 2] == -2);
        CHECK(decoded[0 * 32 + 3] == 4);
        CHECK(decoded[0 * 32 + 16] == 1);
        CHECK(std::to_integer<unsigned>(code[16 * 0 + 0]) == 134U);
        CHECK(std::to_integer<unsigned>(code[16 * 1 + 0]) == 133U);
        CHECK(std::to_integer<unsigned>(code[16 * 0 + 1]) == 0U);  // zero exponent for all-zero group

        // Non-representable: -128 next to an odd code in the same face-row group.
        q0[0] = -128;
        q0[1] = 1;
        raw = build_raw(q0);
        std::vector<std::byte> code_sent(kQ8CodeTileBytes, std::byte{0xA5});
        std::vector<std::byte> scale_sent(kStripBytes, std::byte{0x5A});
        const auto err = pack_q8_0_bank_local(raw, K, N, banks, code_sent, scale_sent);
        REQUIRE(err.has_value());
        CHECK(*err == Q8CodeError::NonRepresentableGroup);
        CHECK(code_sent == std::vector<std::byte>(kQ8CodeTileBytes, std::byte{0xA5}));
        CHECK(scale_sent == std::vector<std::byte>(kStripBytes, std::byte{0x5A}));

        // Odd code in a different group is fine.
        q0.assign(N, 0);
        q0[0] = -128;
        q0[1] = 2;
        q0[17] = 1;
        raw = build_raw(q0);
        CHECK_FALSE(pack_q8_0_bank_local(raw, K, N, banks, code, scale).has_value());

        // Size mismatches leave outputs untouched.
        std::vector<std::byte> raw_short(raw.begin(), raw.end() - 1);
        const auto bad = pack_q8_0_bank_local(raw_short, K, N, banks, code_sent, scale_sent);
        REQUIRE(bad.has_value());
        CHECK(*bad == Q8CodeError::BadSize);
        CHECK(code_sent.front() == std::byte{0xA5});
        CHECK(
            pack_q8_0_bank_local(raw, K, N, banks, std::span<std::byte>(code_sent.data(), 16), scale_sent) ==
            Q8CodeError::BadSize);
        CHECK(
            pack_q8_0_bank_local(raw, K, N, banks, code_sent, std::span<std::byte>(scale_sent.data(), 16)) ==
            Q8CodeError::BadSize);
    }

    TEST_CASE("q8_code_scales_bank_local_inplace follows the bank-local N-major tile mapping") {
        constexpr std::uint32_t kt = 2;
        constexpr std::uint32_t nt = 3;
        constexpr std::uint32_t banks = 2;
        const Q8CodeGeometry geom = q8_code_geometry(kt * kQ8CodeTile, nt * kQ8CodeTile, banks);
        REQUIRE(geom.nt_per_bank == 2);
        const std::size_t padded_tiles = std::size_t{geom.kt} * geom.banks * geom.nt_per_bank;
        REQUIRE(padded_tiles == 8U);

        std::vector<std::byte> strips(padded_tiles * kStripBytes, std::byte{0});
        for (std::uint32_t k = 0; k < kt; ++k) {
            for (std::uint32_t n = 0; n < nt; ++n) {
                std::byte* strip = strips.data() + (std::size_t{k} * nt + n) * kStripBytes;
                for (std::size_t j = 0; j < kStripBytes; ++j) {
                    strip[j] = static_cast<std::byte>((k * 16U + n) * 7U + j);
                }
            }
        }
        const std::vector<std::byte> logical = strips;
        pack_q8_code_scales_bank_local_inplace(strips, kt, nt, banks);

        // Hand-computed for kt=2, nt=3, banks=2: logical n=0 -> bank 0 slot 0 (idx k), n=1 -> bank 0 slot 1
        // (idx 4 + k), n=2 -> bank 1 slot 0 (idx 2 + k); slots 6..7 are the zeroed padding tiles.
        const std::uint64_t expected_idx[kt][nt] = {{0, 4, 2}, {1, 5, 3}};
        for (std::uint32_t k = 0; k < kt; ++k) {
            for (std::uint32_t n = 0; n < nt; ++n) {
                const std::uint64_t dst = q8_code_packed_tile_index(k, n, geom);
                CHECK(dst == expected_idx[k][n]);
                CAPTURE(k);
                CAPTURE(n);
                const std::span<const std::byte> got(strips.data() + dst * kStripBytes, kStripBytes);
                const std::span<const std::byte> want(
                    logical.data() + (std::size_t{k} * nt + n) * kStripBytes, kStripBytes);
                CHECK(std::equal(got.begin(), got.end(), want.begin()));
            }
        }
        for (const std::uint64_t idx : {std::uint64_t{6}, std::uint64_t{7}}) {
            const std::span<const std::byte> got(strips.data() + idx * kStripBytes, kStripBytes);
            CHECK(std::all_of(got.begin(), got.end(), [](std::byte b) { return b == std::byte{0}; }));
        }
    }

    TEST_CASE("BF16 packer matches hand-computed RNE scales/codes and rejects non-finite/overflow/underflow") {
        constexpr std::uint32_t K = 32;
        constexpr std::uint32_t N = 32;
        constexpr std::uint32_t banks = 1;
        const Q8CodeGeometry geom = q8_code_geometry(K, N, banks);

        std::vector<std::uint16_t> bf(std::size_t{K} * N, 0);
        auto set = [&](std::uint32_t i, std::uint32_t j, std::uint16_t bits) { bf[std::size_t{i} * N + j] = bits; };
        // Output 0: amax 127 -> d = 1.0 (0x3C00), codes 127 and -127.
        set(0, 0, float_to_bf16_rne(127.0F));
        set(1, 0, float_to_bf16_rne(-127.0F));
        // Output 1: amax 63.5 -> d = 0.5 (0x3800); RNE ties: -63.5 -> -64, 0.5 -> 0, 1.5 -> 2, 2.5 -> 2.
        set(0, 1, float_to_bf16_rne(63.5F));
        set(1, 1, float_to_bf16_rne(-31.75F));
        set(2, 1, float_to_bf16_rne(0.25F));
        set(3, 1, float_to_bf16_rne(0.75F));
        set(4, 1, float_to_bf16_rne(1.25F));
        // Output 2: all zero -> d = 0, codes 0.
        // Output 3: subnormal scale 2^-24 (0x0001); 1.06e-5 / 127 rounds to 2^-24, so max code clamps to 127.
        set(0, 3, 0x3732U);

        std::vector<std::byte> code(geom.padded_code_bytes, std::byte{0});
        std::vector<std::byte> scale(geom.padded_scale_bytes, std::byte{0});
        REQUIRE_FALSE(pack_bf16_bank_local(bf, K, N, banks, code, scale).has_value());
        const Q8CodeReader reader(code, scale, geom);
        std::int8_t dec[1024];
        reader.decode_code_tile(0, 0, dec);
        auto code_at = [&](std::uint32_t i, std::uint32_t j) { return static_cast<int>(dec[i * 32U + j]); };

        CHECK(reader.scale_bits(0, 0, 0) == 0x3C00U);
        CHECK(code_at(0, 0) == 127);
        CHECK(code_at(1, 0) == -127);
        CHECK(code_at(2, 0) == 0);

        CHECK(reader.scale_bits(0, 0, 1) == 0x3800U);
        CHECK(code_at(0, 1) == 127);
        CHECK(code_at(1, 1) == -64);
        CHECK(code_at(2, 1) == 0);
        CHECK(code_at(3, 1) == 2);
        CHECK(code_at(4, 1) == 2);
        CHECK(code_at(5, 1) == 0);

        CHECK(reader.scale_bits(0, 0, 2) == 0x0000U);
        for (std::uint32_t i = 0; i < 32; ++i) {
            CHECK(code_at(i, 2) == 0);
        }

        CHECK(reader.scale_bits(0, 0, 3) == 0x0001U);
        CHECK(code_at(0, 3) == 127);
        CHECK(code_at(1, 3) == 0);

        // Error cases leave both outputs untouched.
        auto expect_error = [&](std::uint16_t bad_bits, Q8CodeError want) {
            std::vector<std::uint16_t> bad(std::size_t{K} * N, 0);
            bad[0] = bad_bits;
            std::vector<std::byte> c_sent(kTileBytes, std::byte{0xA5});
            std::vector<std::byte> s_sent(kStripBytes, std::byte{0x5A});
            const auto err = pack_bf16_bank_local(bad, K, N, banks, c_sent, s_sent);
            REQUIRE(err.has_value());
            CHECK(*err == want);
            CHECK(c_sent == std::vector<std::byte>(kTileBytes, std::byte{0xA5}));
            CHECK(s_sent == std::vector<std::byte>(kStripBytes, std::byte{0x5A}));
        };
        expect_error(0x7F80U, Q8CodeError::NonFinite);
        expect_error(0x7FC0U, Q8CodeError::NonFinite);
        expect_error(0x7F7FU, Q8CodeError::ScaleOverflow);   // max bf16 / 127 overflows binary16
        expect_error(0x0001U, Q8CodeError::ScaleUnderflow);  // min bf16 subnormal / 127 rounds to zero

        std::vector<std::byte> c_sent(kTileBytes, std::byte{0xA5});
        std::vector<std::byte> s_sent(kStripBytes, std::byte{0x5A});
        CHECK(
            pack_bf16_bank_local(std::span<const std::uint16_t>(bf.data(), 16), K, N, banks, c_sent, s_sent) ==
            Q8CodeError::BadSize);
        CHECK(c_sent.front() == std::byte{0xA5});
    }

    TEST_CASE("q8_reference oracle matches hand-computed blocks and the bound check catches errors") {
        constexpr std::uint32_t K = 32;
        constexpr std::uint32_t N = 4;
        constexpr std::uint32_t rows = 1;
        std::vector<std::byte> raw(std::size_t{N} * kQ8BlockBytes, std::byte{0});
        auto block = [&](std::uint32_t col) { return raw.data() + col * kQ8BlockBytes; };
        // col 0: d = 1.0, q = 1 -> y = sum x
        wr_u16(block(0), 0x3C00U);
        for (int i = 0; i < 32; ++i) {
            block(0)[2 + i] = std::byte{1};
        }
        // col 1: d = 0.5, q = 2 -> same y
        wr_u16(block(1), 0x3800U);
        for (int i = 0; i < 32; ++i) {
            block(1)[2 + i] = std::byte{2};
        }
        // col 2: d = 0 -> zero bound
        wr_u16(block(2), 0x0000U);
        for (int i = 0; i < 32; ++i) {
            block(2)[2 + i] = std::byte{5};
        }
        // col 3: d = 1.0, q = 0 -> zero bound
        wr_u16(block(3), 0x3C00U);

        std::vector<float> x(K);
        float xsum = 0.0F;
        for (std::uint32_t i = 0; i < K; ++i) {
            x[i] = static_cast<float>(i + 1);
            xsum += x[i];
        }
        const auto ref = ttiom::test::q8::reference_matmul(raw, K, N, x, rows);
        REQUIRE(ref.y.size() == N);
        CHECK(ref.y[0] == xsum);
        CHECK(ref.y[1] == xsum);
        CHECK(ref.y[2] == 0.0F);
        CHECK(ref.y[3] == 0.0F);
        const double ku = static_cast<double>(K) / 16777216.0;
        const double factor = ku / (1.0 - ku) + 1.0 / 128.0;  // gamma_K + Blackhole HiFi4 lane allowance
        CHECK(ref.abs_bound[0] == doctest::Approx(factor * xsum).epsilon(1e-12));
        CHECK(ref.abs_bound[1] == doctest::Approx(factor * xsum).epsilon(1e-12));
        CHECK(ref.abs_bound[2] == 0.0);
        CHECK(ref.abs_bound[3] == 0.0);

        CHECK(ttiom::test::q8::check_bound(ref.y, ref, rows, N).failures == 0);
        std::vector<float> perturbed = ref.y;
        perturbed[2] = 1e-30F;  // violates the zero bound
        const auto bad = ttiom::test::q8::check_bound(perturbed, ref, rows, N);
        CHECK(bad.failures == 1);
        CHECK(bad.first_col == 2);
        std::vector<float> nan_out = ref.y;
        nan_out[0] = std::numeric_limits<float>::quiet_NaN();  // must fail even though bound > 0
        const auto bad_nan = ttiom::test::q8::check_bound(nan_out, ref, rows, N);
        CHECK(bad_nan.failures == 1);
        CHECK(bad_nan.first_col == 0);
    }

    TEST_CASE("real Q8_0 fixture packs, round-trips and keeps its subnormal/zero scales") {
        const RealQ8Fixture fixture = load_real_q8_fixture();
        const std::uint32_t K = fixture.k;
        const std::uint32_t N = fixture.n;
        CHECK(K == 2048U);
        CHECK(N == 32U);
        CHECK(fixture.tensor_row == 17U);
        CHECK(fixture.orig_n == 64U);
        const std::span<const std::byte> raw = fixture.raw;
        REQUIRE(raw.size() == std::size_t{N} * (K / 32U) * kQ8BlockBytes);

        constexpr std::uint32_t banks = 8;
        const Q8CodeGeometry geom = q8_code_geometry(K, N, banks);
        std::vector<std::byte> code(geom.padded_code_bytes);
        std::vector<std::byte> scale(geom.padded_scale_bytes);
        REQUIRE_FALSE(pack_q8_0_bank_local(raw, K, N, banks, code, scale).has_value());
        std::size_t subnormals = 0;
        std::size_t zeros = 0;
        for (std::uint32_t col = 0; col < N; ++col) {
            for (std::uint32_t kt_i = 0; kt_i < K / 32U; ++kt_i) {
                const std::uint16_t d = rd_u16(raw.data() + (std::size_t{col} * (K / 32U) + kt_i) * kQ8BlockBytes);
                if ((d & 0x7C00U) == 0U) {
                    if ((d & 0x3FFU) != 0U) {
                        ++subnormals;
                    } else {
                        ++zeros;
                    }
                }
            }
        }
        CHECK(subnormals > 0);
        CHECK(zeros > 0);
        const Q8CodeReader reader(code, scale, geom);
        const std::vector<float> w = reader.dequantize();
        for (std::uint32_t col = 0; col < N; ++col) {
            for (std::uint32_t kt_i = 0; kt_i < K / 32U; ++kt_i) {
                const std::byte* block = raw.data() + (std::size_t{col} * (K / 32U) + kt_i) * kQ8BlockBytes;
                const float d = q8_widen_binary16(rd_u16(block));
                for (std::uint32_t i = 0; i < 32; ++i) {
                    const int q = static_cast<std::int8_t>(std::to_integer<std::uint8_t>(block[2 + i]));
                    REQUIRE(w[std::size_t{kt_i * 32U + i} * N + col] == d * static_cast<float>(q));
                }
            }
        }
    }
}

namespace {

using ttiom::test::dense::device;
using ttiom::test::dense::expect_no_allocation;

Tensor make_out(
    ttnn::MeshDevice& dev, std::uint32_t rows, std::uint32_t n, DataType dt, const MemoryConfig& mc = MemoryConfig{}) {
    if (mc == MemoryConfig{}) {
        return ttnn::zeros(ttnn::Shape({1, 1, rows, n}), dt, Layout::TILE, std::ref(dev));
    }
    return ttnn::zeros(ttnn::Shape({1, 1, rows, n}), dt, Layout::TILE, std::ref(dev), mc);
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("q8 exact binary16 widening of all 65536 scale patterns") {
        auto& dev = device();
        constexpr std::uint32_t K = 32;
        constexpr std::uint32_t N = 65536;
        const std::uint32_t kt = K / 32U;
        // Raw Q8_0 blocks: output r has d bits = r and q[0] = 1, all other codes 0.
        std::vector<std::byte> raw(std::size_t{N} * kt * kQ8BlockBytes, std::byte{0});
        for (std::uint32_t r = 0; r < N; ++r) {
            std::byte* block = raw.data() + r * kQ8BlockBytes;
            wr_u16(block, static_cast<std::uint16_t>(r));
            block[2] = std::byte{1};
        }
        const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);

        std::vector<float> x_vals(std::size_t{32} * K, 0.0F);
        x_vals[0] = 1.0F;  // row 0, K = 0
        const Tensor x = upload_tile_fp32(dev, x_vals, 32, K, DataType::BFLOAT16);
        const Tensor out = make_out(dev, 32, N, DataType::FLOAT32);
        Q8CodeMatmulConfig cfg;
        cfg.m_live = 1;
        run_q8(dev, x, w, out, cfg);

        const std::vector<float> got = read_row_major_fp32(out);
        REQUIRE(got.size() == std::size_t{32} * N);
        std::size_t mismatches = 0;
        std::size_t first_bad = 0;
        for (std::uint32_t r = 0; r < N; ++r) {
            const float expected = q8_widen_binary16(static_cast<std::uint16_t>(r));
            const float g = got[r];
            bool ok = false;
            if (std::isnan(expected)) {
                ok = std::isnan(g);
            } else if (expected == 0.0F) {
                // Accumulation starts from +0, so the sign of a zero scale is not observable at the output.
                ok = (g == 0.0F);
            } else {
                ok = std::bit_cast<std::uint32_t>(g) == std::bit_cast<std::uint32_t>(expected);
            }
            if (!ok) {
                if (mismatches == 0) {
                    first_bad = r;
                }
                ++mismatches;
            }
        }
        CAPTURE(mismatches);
        CAPTURE(first_bad);
        CHECK(mismatches == 0);
    }

    TEST_CASE("q8 rejects malformed tensors and configs") {
        auto& dev = device();
        constexpr std::uint32_t K = 256;
        constexpr std::uint32_t N = 512;
        const std::vector<std::byte> raw = make_raw_q8_blocks(N, K, 7);
        const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);
        const Tensor x = upload_tile_fp32(dev, make_x_values(32, K, 1), 32, K, DataType::BFLOAT16);
        Tensor out = make_out(dev, 32, N, DataType::FLOAT32);
        const Q8CodeMatmulConfig cfg;

        Q8CodeMatmulConfig hi2;
        hi2.fidelity = MathFidelity::HiFi2;
        CHECK_THROWS_AS(q8_code_matmul(x, w.code, w.scale, out, hi2), std::invalid_argument);
        Q8CodeMatmulConfig rot;
        rot.layout = DenseStreamLayout::RotatingBank;
        CHECK_THROWS_AS(q8_code_matmul(x, w.code, w.scale, out, rot), std::invalid_argument);
        Q8CodeMatmulConfig bad_m;
        bad_m.m_live = 0;
        CHECK_THROWS_AS(q8_code_matmul(x, w.code, w.scale, out, bad_m), std::invalid_argument);

        // x/out/code/scale dtype and layout contracts.
        const Tensor x_bad_dt = upload_tile_fp32(dev, make_x_values(32, K, 2), 32, K, DataType::BFLOAT8_B);
        CHECK_THROWS_AS(q8_code_matmul(x_bad_dt, w.code, w.scale, out, cfg), std::invalid_argument);
        Tensor out_bad_dt = make_out(dev, 32, N, DataType::BFLOAT4_B);
        CHECK_THROWS_AS(q8_code_matmul(x, w.code, w.scale, out_bad_dt, cfg), std::invalid_argument);

        const auto plan = plan_for(dev, K, N);
        const auto& geom = plan.geometry;
        const MemoryConfig w_mc = q8_code_weight_memory_config(plan, dev);
        const MemoryConfig s_mc = q8_code_scale_memory_config(plan, dev);
        const std::size_t code_elems = std::size_t{geom.nt_per_bank} * 32U * geom.banks * K;
        const Tensor code_bad_dt = Tensor(
                                       HostBuffer(std::vector<std::uint32_t>(code_elems * 2U / 4U, 0U)),
                                       TensorSpec(
                                           ttnn::Shape({1, 1, geom.nt_per_bank * 32U, geom.banks * K}),
                                           TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), w_mc)))
                                       .to_device(&dev, w_mc);
        CHECK_THROWS_AS(q8_code_matmul(x, code_bad_dt, w.scale, out, cfg), std::invalid_argument);

        Tensor scale_bad_dt =
            Tensor(
                HostBuffer(std::vector<float>(std::size_t{geom.nt_per_bank} * geom.banks * geom.kt * 32U, 0.0F)),
                TensorSpec(
                    ttnn::Shape({1, 1, geom.nt_per_bank, geom.banks * geom.kt * 32U}),
                    TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), s_mc)))
                .to_device(&dev, s_mc);
        CHECK_THROWS_AS(q8_code_matmul(x, w.code, scale_bad_dt, out, cfg), std::invalid_argument);

        Tensor scale_bad_shape =
            Tensor(
                HostBuffer(std::vector<std::uint16_t>(std::size_t{geom.nt_per_bank} * geom.banks * geom.kt * 16U, 0U)),
                TensorSpec(
                    ttnn::Shape({1, 1, geom.nt_per_bank, geom.banks * geom.kt * 16U}),
                    TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), s_mc)))
                .to_device(&dev, s_mc);
        CHECK_THROWS_AS(q8_code_matmul(x, w.code, scale_bad_shape, out, cfg), std::invalid_argument);

        Tensor scale_bad_mc =
            Tensor(
                HostBuffer(std::vector<std::uint16_t>(std::size_t{geom.nt_per_bank} * geom.banks * geom.kt * 32U, 0U)),
                TensorSpec(
                    ttnn::Shape({1, 1, geom.nt_per_bank, geom.banks * geom.kt * 32U}),
                    TensorLayout(DataType::UINT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})))
                .to_device(&dev, MemoryConfig{});
        CHECK_THROWS_AS(q8_code_matmul(x, w.code, scale_bad_mc, out, cfg), std::invalid_argument);

        Tensor code_bad_mc = Tensor(
                                 HostBuffer(std::vector<std::uint32_t>(geom.padded_code_bytes / 4U, 0U)),
                                 TensorSpec(
                                     ttnn::Shape({1, 1, geom.nt_per_bank * 32U, geom.banks * K}),
                                     TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), MemoryConfig{})))
                                 .to_device(&dev, MemoryConfig{});
        CHECK_THROWS_AS(q8_code_matmul(x, code_bad_mc, w.scale, out, cfg), std::invalid_argument);

        // Shape mismatches and leading batch dims.
        const Tensor x_bad_k = upload_tile_fp32(dev, make_x_values(32, K - 32, 3), 32, K - 32, DataType::BFLOAT16);
        CHECK_THROWS_AS(q8_code_matmul(x_bad_k, w.code, w.scale, out, cfg), std::invalid_argument);
        const Tensor out_bad_n = make_out(dev, 32, N / 2U, DataType::FLOAT32);
        CHECK_THROWS_AS(q8_code_matmul(x, w.code, w.scale, out_bad_n, cfg), std::invalid_argument);
        const Tensor x_b2 = ttnn::zeros(ttnn::Shape({2, 1, 32, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(q8_code_matmul(x_b2, w.code, w.scale, out, cfg), std::invalid_argument);
        const Tensor out_64 = make_out(dev, 64, N, DataType::FLOAT32);
        // 32-row x with 64-row out: row mismatch is rejected; matching R > 32 chunking is covered further below.
        CHECK_THROWS_AS(q8_code_matmul(x, w.code, w.scale, out_64, cfg), std::invalid_argument);

        // R > 32 must be a multiple of 32.
        const Tensor x40 = ttnn::zeros(ttnn::Shape({1, 1, 40, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(q8_code_matmul(x40, w.code, w.scale, out_64, cfg), std::invalid_argument);
    }

    TEST_CASE("q8 small numeric bound, zero bound, cancellation, live rows and nt=9 padding") {
        auto& dev = device();

        // 1. K=256, N=288 (nt=9, padded): seeded Gaussian x, m_live = 1..4 and 32.
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 288;
            const std::vector<std::byte> raw = make_raw_q8_blocks(N, K, 11);
            const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);
            const std::vector<float> x_vals = make_x_values(32, K, 12);
            const Tensor x = upload_tile_fp32(dev, x_vals, 32, K, DataType::BFLOAT16);
            const std::vector<float> x_host = read_row_major_fp32(x);
            for (const std::uint32_t m_live : {1U, 2U, 3U, 4U, 32U}) {
                CAPTURE(m_live);
                const Tensor out = make_out(dev, 32, N, DataType::FLOAT32);
                Q8CodeMatmulConfig cfg;
                cfg.m_live = m_live;
                run_q8(dev, x, w, out, cfg);
                const std::vector<float> got = read_row_major_fp32(out);
                const std::uint32_t rows = m_live;
                const auto ref = ttiom::test::q8::reference_matmul(
                    raw, K, N, std::span<const float>(x_host.data(), std::size_t{rows} * K), rows);
                check_rows_bound(std::span<const float>(got.data(), std::size_t{rows} * N), ref, rows, N);
            }
        }

        // 2. Zero bound and cancellation at K=64, N=64 with x all ones.
        {
            constexpr std::uint32_t K = 64;
            constexpr std::uint32_t N = 64;
            const std::uint32_t kt = K / 32U;
            std::vector<std::byte> raw(std::size_t{N} * kt * kQ8BlockBytes, std::byte{0});
            auto block = [&](std::uint32_t col, std::uint32_t k) {
                return raw.data() + (std::size_t{col} * kt + k) * kQ8BlockBytes;
            };
            // col 0: d=1, q=0 -> zero codes; col 1: d=0, q=1 -> zero scale; col 2: alternating +/-1 -> cancels.
            for (std::uint32_t k = 0; k < kt; ++k) {
                wr_u16(block(0, k), 0x3C00U);
                wr_u16(block(1, k), 0x0000U);
                wr_u16(block(2, k), 0x3C00U);
                wr_u16(block(3, k), 0x3C00U);
                for (int i = 0; i < 32; ++i) {
                    block(1, k)[2 + i] = std::byte{1};
                    block(2, k)[2 + i] = static_cast<std::byte>((i % 2 == 0) ? 1 : -1);
                    block(3, k)[2 + i] = std::byte{1};
                }
            }
            const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);
            std::vector<float> x_vals(std::size_t{32} * K, 1.0F);
            const Tensor x = upload_tile_fp32(dev, x_vals, 32, K, DataType::BFLOAT16);
            const Tensor out = make_out(dev, 32, N, DataType::FLOAT32);
            Q8CodeMatmulConfig cfg;
            cfg.m_live = 4;
            run_q8(dev, x, w, out, cfg);
            const std::vector<float> got = read_row_major_fp32(out);
            const auto ref =
                ttiom::test::q8::reference_matmul(raw, K, N, std::span<const float>(x_vals.data(), 4U * K), 4);
            check_rows_bound(std::span<const float>(got.data(), 4U * N), ref, 4, N);
            for (std::uint32_t r = 0; r < 4; ++r) {
                CHECK(got[r * N + 0] == 0.0F);
                CHECK(got[r * N + 1] == 0.0F);
                CHECK(got[r * N + 2] == 0.0F);
                CHECK(got[r * N + 3] == static_cast<float>(K));
            }
        }
    }

    TEST_CASE("q8 HiFi4 lane probe stays within the (gamma_K + 2^-7) bound and zero input is exact zero") {
        auto& dev = device();
        constexpr std::uint32_t K = 32;
        constexpr std::uint32_t N = 32;
        std::vector<std::byte> raw(std::size_t{N} * kQ8BlockBytes, std::byte{0});
        for (std::uint32_t col = 0; col < N; ++col) {
            std::byte* block = raw.data() + col * kQ8BlockBytes;
            wr_u16(block, 0x3C00U);  // d = 1.0
            for (std::uint32_t i = 0; i < 32; ++i) {
                block[2 + i] = std::byte{1};  // code q = 1
            }
        }
        const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);
        // Blackhole MVMUL lane probe: one large product 2^20 and 31 small products 0.9375 in one K-tile. The ISA
        // lane arithmetic (two 8-product lanes with 10 fractional bits) drops the small products sharing the
        // large term's lane, giving 1048598.5 on p150a rather than exact 1048605.0625; that is the documented
        // reason AC 3 carries the +2^-7 allowance instead of an IEEE FP32 bound.
        std::vector<float> x_vals(std::size_t{32} * K, 0.0F);
        x_vals[0] = 1048576.0F;  // 2^20
        for (std::uint32_t i = 1; i < 32; ++i) {
            x_vals[i] = 0.9375F;
        }
        const Tensor x = upload_tile_fp32(dev, x_vals, 32, K, DataType::BFLOAT16);
        const std::vector<float> x_host = read_row_major_fp32(x);
        const Tensor out = make_out(dev, 32, N, DataType::FLOAT32);
        Q8CodeMatmulConfig cfg;
        cfg.m_live = 1;
        run_q8(dev, x, w, out, cfg);
        const std::vector<float> got = read_row_major_fp32(out);
        const auto ref = ttiom::test::q8::reference_matmul(raw, K, N, std::span<const float>(x_host.data(), K), 1);
        CAPTURE(got[0]);
        CAPTURE(ref.y[0]);
        CHECK(got[0] == 1048598.5F);
        check_rows_bound(std::span<const float>(got.data(), N), ref, 1, N);

        // Zero input has the exact zero bound and must produce exact zero output.
        const std::vector<float> x_zero(std::size_t{32} * K, 0.0F);
        const Tensor xz = upload_tile_fp32(dev, x_zero, 32, K, DataType::BFLOAT16);
        const Tensor outz = make_out(dev, 32, N, DataType::FLOAT32);
        run_q8(dev, xz, w, outz, cfg);
        const std::vector<float> gotz = read_row_major_fp32(outz);
        for (std::uint32_t i = 0; i < N; ++i) {
            CHECK(gotz[i] == 0.0F);
        }
    }

    TEST_CASE("q8 real Q8_0 fixture matches the raw-block oracle on device") {
        auto& dev = device();
        const RealQ8Fixture fixture = load_real_q8_fixture();
        const std::uint32_t K = fixture.k;
        const std::uint32_t N = fixture.n;
        const DeviceQ8Weight w = make_device_weight(dev, fixture.raw, K, N);
        const Tensor x = upload_tile_fp32(dev, make_x_values(32, K, 401), 32, K, DataType::BFLOAT16);
        const std::vector<float> x_host = read_row_major_fp32(x);
        const Tensor out = make_out(dev, 32, N, DataType::FLOAT32);
        Q8CodeMatmulConfig cfg;
        cfg.m_live = 4;
        run_q8(dev, x, w, out, cfg);
        const std::vector<float> got = read_row_major_fp32(out);
        const auto ref =
            ttiom::test::q8::reference_matmul(fixture.raw, K, N, std::span<const float>(x_host.data(), 4U * K), 4);
        check_rows_bound(std::span<const float>(got.data(), 4U * N), ref, 4, N);
    }

    TEST_CASE("q8 BF16 vs FP32 x paths, L1-sharded I/O and R > 32 row batches") {
        auto& dev = device();

        // 1. BF16 and FP32 x separately (FP32 x is TF32-unpacked by HiFi4).
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 512;
            const std::vector<std::byte> raw = make_raw_q8_blocks(N, K, 21);
            const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);
            const std::vector<float> x_vals = make_x_values(32, K, 22);
            Q8CodeMatmulConfig cfg;
            cfg.m_live = 2;

            const Tensor x_bf16 = upload_tile_fp32(dev, x_vals, 32, K, DataType::BFLOAT16);
            const std::vector<float> x_bf16_host = read_row_major_fp32(x_bf16);
            const Tensor out_bf16 = make_out(dev, 32, N, DataType::FLOAT32);
            run_q8(dev, x_bf16, w, out_bf16, cfg);
            const std::vector<float> got_bf16 = read_row_major_fp32(out_bf16);
            const auto ref_bf16 =
                ttiom::test::q8::reference_matmul(raw, K, N, std::span<const float>(x_bf16_host.data(), 2U * K), 2);
            check_rows_bound(std::span<const float>(got_bf16.data(), 2U * N), ref_bf16, 2, N);

            const Tensor x_fp32 = upload_tile_fp32(dev, x_vals, 32, K, DataType::FLOAT32);
            const Tensor out_fp32 = make_out(dev, 32, N, DataType::FLOAT32);
            run_q8(dev, x_fp32, w, out_fp32, cfg);
            const std::vector<float> got_fp32 = read_row_major_fp32(out_fp32);
            std::vector<float> x_tf32(x_vals.begin(), x_vals.begin() + 2U * K);
            for (float& v : x_tf32) {
                v = tf32_truncate(v);
            }
            const auto ref_tf32 = ttiom::test::q8::reference_matmul(raw, K, N, x_tf32, 2);
            check_rows_bound(std::span<const float>(got_fp32.data(), 2U * N), ref_tf32, 2, N);

            const auto ref_full =
                ttiom::test::q8::reference_matmul(raw, K, N, std::span<const float>(x_vals.data(), 2U * K), 2);
            double num = 0.0;
            double den = 0.0;
            for (std::size_t i = 0; i < 2U * N; ++i) {
                const double d = static_cast<double>(got_fp32[i]) - static_cast<double>(ref_full.y[i]);
                num += d * d;
                den += static_cast<double>(ref_full.y[i]) * static_cast<double>(ref_full.y[i]);
            }
            CHECK(std::sqrt(num / std::max(den, 1e-30)) < 5e-3);
        }

        // 2. L1-sharded x and out (nt=16, total_cores=16 -> one output tile per core).
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 512;
            const std::vector<std::byte> raw = make_raw_q8_blocks(N, K, 31);
            const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);
            Q8CodeMatmulConfig cfg;
            cfg.m_live = 1;
            const Q8CodeMatmulPlan plan = plan_for(dev, K, N, cfg, DataType::BFLOAT16, DataType::FLOAT32);
            REQUIRE(plan.dense.nt % plan.dense.total_cores == 0);
            const std::vector<float> x_block = make_x_values(32, K, 32);
            std::vector<float> x_rep;
            x_rep.reserve(std::size_t{plan.dense.total_cores} * 32U * K);
            for (std::uint32_t c = 0; c < plan.dense.total_cores; ++c) {
                x_rep.insert(x_rep.end(), x_block.begin(), x_block.end());
            }
            const Tensor x_sharded = upload_tile_fp32(
                dev, x_rep, plan.dense.total_cores * 32U, K, DataType::BFLOAT16, input_l1_memory_config(plan.dense));
            const Tensor out_sharded = make_out(dev, 32, N, DataType::FLOAT32, output_l1_memory_config(plan.dense));
            run_q8(dev, x_sharded, w, out_sharded, cfg);
            const Tensor out_inter = ttnn::to_memory_config(out_sharded, MemoryConfig{});
            const std::vector<float> got = read_row_major_fp32(out_inter);
            const auto ref = ttiom::test::q8::reference_matmul(raw, K, N, std::span<const float>(x_block.data(), K), 1);
            check_rows_bound(std::span<const float>(got.data(), N), ref, 1, N);
        }

        // 3. R = 64 chunk rows (two 32-row batches) with nt=9 padding.
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 288;
            constexpr std::uint32_t R = 64;
            const std::vector<std::byte> raw = make_raw_q8_blocks(N, K, 41);
            const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);
            const std::vector<float> x_vals = make_x_values(R, K, 42);
            const Tensor x = upload_tile_fp32(dev, x_vals, R, K, DataType::BFLOAT16);
            const std::vector<float> x_host = read_row_major_fp32(x);
            const Tensor out = make_out(dev, R, N, DataType::FLOAT32);
            Q8CodeMatmulConfig cfg;
            cfg.m_live = 4;
            run_q8(dev, x, w, out, cfg);
            const std::vector<float> got = read_row_major_fp32(out);
            const auto ref = ttiom::test::q8::reference_matmul(raw, K, N, x_host, R);
            check_rows_bound(got, ref, R, N);
        }
    }

    TEST_CASE("q8 BF16 output matches the oracle, exact RNE ties, live rows and R > 32") {
        auto& dev = device();

        // Exact FP32 results at BF16 RNE ties: one 32-product K-tile with d=1 and q=1 at K=0,1, rest zero.
        {
            constexpr std::uint32_t K = 32;
            constexpr std::uint32_t N = 32;
            std::vector<std::byte> raw(std::size_t{N} * kQ8BlockBytes, std::byte{0});
            for (std::uint32_t col = 0; col < N; ++col) {
                std::byte* block = raw.data() + col * kQ8BlockBytes;
                wr_u16(block, 0x3C00U);  // d = 1.0
                block[2 + 0] = std::byte{1};
                block[2 + 1] = std::byte{1};
            }
            const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);
            std::vector<float> x_vals(std::size_t{32} * K, 0.0F);
            // Row 0: 1 + 2^-8 -> tie to even 1.0 (0x3F80).
            // Row 1: 1 + 3*2^-8 -> tie to even 1 + 2*2^-7 (0x3F82).
            // Row 2: -(1 + 2^-8) -> tie to even -1.0 (0xBF80).
            // Row 3: 1 + 2^-7 -> exact (0x3F81).
            x_vals[0 * K + 0] = 1.0F;
            x_vals[0 * K + 1] = std::ldexp(1.0F, -8);
            x_vals[1 * K + 0] = 1.0F;
            x_vals[1 * K + 1] = 3.0F * std::ldexp(1.0F, -8);
            x_vals[2 * K + 0] = -1.0F;
            x_vals[2 * K + 1] = -std::ldexp(1.0F, -8);
            x_vals[3 * K + 0] = 1.0F;
            x_vals[3 * K + 1] = std::ldexp(1.0F, -7);
            const Tensor x = upload_tile_fp32(dev, x_vals, 32, K, DataType::BFLOAT16);
            const std::vector<float> x_host = read_row_major_fp32(x);
            const Tensor out = make_out(dev, 32, N, DataType::BFLOAT16);
            Q8CodeMatmulConfig cfg;
            cfg.m_live = 4;
            run_q8(dev, x, w, out, cfg);
            const std::vector<float> got = read_row_major_fp32(out);
            const std::uint16_t expected_bits[4] = {0x3F80U, 0x3F82U, 0xBF80U, 0x3F81U};
            for (std::uint32_t r = 0; r < 4; ++r) {
                const float expected = bf16_to_float(expected_bits[r]);
                for (std::uint32_t c = 0; c < N; ++c) {
                    CAPTURE(r);
                    CAPTURE(c);
                    CHECK(got[std::size_t{r} * N + c] == expected);
                }
            }
            const auto ref =
                ttiom::test::q8::reference_matmul(raw, K, N, std::span<const float>(x_host.data(), 4U * K), 4);
            check_rows_bf16_bound(std::span<const float>(got.data(), 4U * N), ref, 4, N);
        }

        // BF16 x / BF16 out on nt=9-padded N, m_live = 4.
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 288;
            const std::vector<std::byte> raw = make_raw_q8_blocks(N, K, 51);
            const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);
            const Tensor x = upload_tile_fp32(dev, make_x_values(32, K, 52), 32, K, DataType::BFLOAT16);
            const std::vector<float> x_host = read_row_major_fp32(x);
            const Tensor out = make_out(dev, 32, N, DataType::BFLOAT16);
            Q8CodeMatmulConfig cfg;
            cfg.m_live = 4;
            run_q8(dev, x, w, out, cfg);
            const std::vector<float> got = read_row_major_fp32(out);
            const auto ref =
                ttiom::test::q8::reference_matmul(raw, K, N, std::span<const float>(x_host.data(), 4U * K), 4);
            check_rows_bf16_bound(std::span<const float>(got.data(), 4U * N), ref, 4, N);
        }

        // FP32 x / BF16 out, m_live = 2 (HiFi4 truncates FP32 x to TF32).
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 512;
            const std::vector<std::byte> raw = make_raw_q8_blocks(N, K, 53);
            const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);
            const std::vector<float> x_vals = make_x_values(32, K, 54);
            const Tensor x = upload_tile_fp32(dev, x_vals, 32, K, DataType::FLOAT32);
            const Tensor out = make_out(dev, 32, N, DataType::BFLOAT16);
            Q8CodeMatmulConfig cfg;
            cfg.m_live = 2;
            run_q8(dev, x, w, out, cfg);
            const std::vector<float> got = read_row_major_fp32(out);
            std::vector<float> x_tf32(x_vals.begin(), x_vals.begin() + 2U * K);
            for (float& v : x_tf32) {
                v = tf32_truncate(v);
            }
            const auto ref = ttiom::test::q8::reference_matmul(raw, K, N, x_tf32, 2);
            check_rows_bf16_bound(std::span<const float>(got.data(), 2U * N), ref, 2, N);
        }

        // R = 64 chunk rows, BF16 x / BF16 out, m_live = 4.
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 288;
            constexpr std::uint32_t R = 64;
            const std::vector<std::byte> raw = make_raw_q8_blocks(N, K, 55);
            const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);
            const std::vector<float> x_vals = make_x_values(R, K, 56);
            const Tensor x = upload_tile_fp32(dev, x_vals, R, K, DataType::BFLOAT16);
            const std::vector<float> x_host = read_row_major_fp32(x);
            const Tensor out = make_out(dev, R, N, DataType::BFLOAT16);
            Q8CodeMatmulConfig cfg;
            cfg.m_live = 4;
            run_q8(dev, x, w, out, cfg);
            const std::vector<float> got = read_row_major_fp32(out);
            const auto ref = ttiom::test::q8::reference_matmul(raw, K, N, x_host, R);
            check_rows_bf16_bound(got, ref, R, N);
        }
    }

    TEST_CASE("q8 GDN 2048x12288 and GR 256x8192 accuracy against the raw-block oracle") {
        auto& dev = device();

        // GDN qkv+z (2048 x 12288), BF16 x (Gaussian), FP32 out, m_live = 4.
        {
            constexpr std::uint32_t K = 2048;
            constexpr std::uint32_t N = 12288;
            const std::vector<std::byte> raw = make_raw_q8_blocks(N, K, 100);
            const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);
            const Tensor x = upload_tile_fp32(dev, make_x_values(32, K, 101), 32, K, DataType::BFLOAT16);
            const std::vector<float> x_host = read_row_major_fp32(x);
            const Tensor out = make_out(dev, 32, N, DataType::FLOAT32);
            Q8CodeMatmulConfig cfg;
            cfg.m_live = 4;
            run_q8(dev, x, w, out, cfg);
            const std::vector<float> got = read_row_major_fp32(out);
            const auto ref =
                ttiom::test::q8::reference_matmul(raw, K, N, std::span<const float>(x_host.data(), 4U * K), 4);
            check_rows_bound(std::span<const float>(got.data(), 4U * N), ref, 4, N);
        }

        // GR up (256 x 8192), BF16 x (Student-t df=3 heavy tails), FP32 out, m_live = 4.
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 8192;
            const std::vector<std::byte> raw = make_raw_q8_blocks(N, K, 110);
            const DeviceQ8Weight w = make_device_weight(dev, raw, K, N);
            const Tensor x = upload_tile_fp32(dev, make_heavy_tail_values(32, K, 111), 32, K, DataType::BFLOAT16);
            const std::vector<float> x_host = read_row_major_fp32(x);
            const Tensor out = make_out(dev, 32, N, DataType::FLOAT32);
            Q8CodeMatmulConfig cfg;
            cfg.m_live = 4;
            run_q8(dev, x, w, out, cfg);
            const std::vector<float> got = read_row_major_fp32(out);
            const auto ref =
                ttiom::test::q8::reference_matmul(raw, K, N, std::span<const float>(x_host.data(), 4U * K), 4);
            check_rows_bound(std::span<const float>(got.data(), 4U * N), ref, 4, N);
        }
    }

    TEST_CASE("q8 program-cache hit on new buffers, trace replay with changed contents, no allocation") {
        auto& dev = device();
        constexpr std::uint32_t K = 256;
        constexpr std::uint32_t N = 512;
        const std::vector<std::byte> raw_a = make_raw_q8_blocks(N, K, 201);
        const DeviceQ8Weight w_a = make_device_weight(dev, raw_a, K, N);
        const std::vector<float> xa_vals = make_x_values(32, K, 202);
        const Tensor x_a = upload_tile_fp32(dev, xa_vals, 32, K, DataType::BFLOAT16);
        const std::vector<float> xa_host = read_row_major_fp32(x_a);
        const Tensor out_a = make_out(dev, 32, N, DataType::FLOAT32);
        // Warm the independent ttnn::copy program used later so its program-cache entry is already counted.
        const Tensor x_copy_warm = upload_tile_fp32(dev, xa_vals, 32, K, DataType::BFLOAT16);
        ttnn::copy(x_copy_warm, x_a);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue());
        Q8CodeMatmulConfig cfg;
        cfg.m_live = 1;

        run_q8(dev, x_a, w_a, out_a, cfg);
        const auto ref_a = ttiom::test::q8::reference_matmul(raw_a, K, N, std::span<const float>(xa_host.data(), K), 1);
        check_rows_bound(std::span<const float>(read_row_major_fp32(out_a).data(), N), ref_a, 1, N);
        // Snapshot after the first readback so its independent typecast/to_layout programs are already counted.
        const std::size_t entries = dev.get_program_cache().num_entries();

        // Zero allocation and no new cache entry on repeat calls.
        expect_no_allocation(dev, [&] { q8_code_matmul(x_a, w_a.code, w_a.scale, out_a, cfg); });
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue());
        CHECK(dev.get_program_cache().num_entries() == entries);

        // Program-cache hit with fresh buffers holding distinct contents: a cached program that kept the old
        // x/code/scale addresses would neither match ref_b nor separate from ref_a.
        const std::vector<std::byte> raw_b = make_raw_q8_blocks(N, K, 204);
        const DeviceQ8Weight w_b = make_device_weight(dev, raw_b, K, N);
        const std::vector<float> xb_vals = make_x_values(32, K, 205);
        const Tensor x_b = upload_tile_fp32(dev, xb_vals, 32, K, DataType::BFLOAT16);
        const std::vector<float> xb_host = read_row_major_fp32(x_b);
        const Tensor out_b = make_out(dev, 32, N, DataType::FLOAT32);
        REQUIRE(w_b.code.buffer()->address() != w_a.code.buffer()->address());
        REQUIRE(w_b.scale.buffer()->address() != w_a.scale.buffer()->address());
        REQUIRE(x_b.buffer()->address() != x_a.buffer()->address());
        REQUIRE(out_b.buffer()->address() != out_a.buffer()->address());
        run_q8(dev, x_b, w_b, out_b, cfg);
        CHECK(dev.get_program_cache().num_entries() == entries);
        const std::vector<float> got_b = read_row_major_fp32(out_b);
        const auto ref_b = ttiom::test::q8::reference_matmul(raw_b, K, N, std::span<const float>(xb_host.data(), K), 1);
        check_rows_bound(std::span<const float>(got_b.data(), N), ref_b, 1, N);
        double dist_b = 0.0;
        double dist_a = 0.0;
        for (std::uint32_t i = 0; i < N; ++i) {
            dist_b += std::fabs(static_cast<double>(got_b[i]) - static_cast<double>(ref_b.y[i]));
            dist_a += std::fabs(static_cast<double>(got_b[i]) - static_cast<double>(ref_a.y[i]));
        }
        CHECK(dist_b < dist_a);

        // Trace capture with the fresh weight/input addresses, then replay after replacing both x and weight
        // contents at the captured addresses with a third distinct set.
        Tensor tr_out = make_out(dev, 32, N, DataType::FLOAT32);
        const std::size_t entries_before_trace = dev.get_program_cache().num_entries();
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        q8_code_matmul(x_b, w_b.code, w_b.scale, tr_out, cfg);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
        CHECK(dev.get_program_cache().num_entries() == entries_before_trace);

        const std::vector<std::byte> raw_c = make_raw_q8_blocks(N, K, 206);
        const DeviceQ8Weight w_c = make_device_weight(dev, raw_c, K, N);
        const std::vector<float> xc_vals = make_x_values(32, K, 207);
        const Tensor x_c = upload_tile_fp32(dev, xc_vals, 32, K, DataType::BFLOAT16);
        const std::vector<float> xc_host = read_row_major_fp32(x_c);
        ttnn::copy(x_c, x_b);
        ttnn::copy(w_c.code, w_b.code);
        ttnn::copy(w_c.scale, w_b.scale);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue());
        const std::size_t entries_before_replay = dev.get_program_cache().num_entries();
        expect_no_allocation(dev, [&] { ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true); });
        const std::vector<float> tr_got = read_row_major_fp32(tr_out);
        ttnn::operations::trace::release_trace(&dev, tid);
        const auto ref_c = ttiom::test::q8::reference_matmul(raw_c, K, N, std::span<const float>(xc_host.data(), K), 1);
        check_rows_bound(std::span<const float>(tr_got.data(), N), ref_c, 1, N);
        double dist_c = 0.0;
        double dist_trace_b = 0.0;
        for (std::uint32_t i = 0; i < N; ++i) {
            dist_c += std::fabs(static_cast<double>(tr_got[i]) - static_cast<double>(ref_c.y[i]));
            dist_trace_b += std::fabs(static_cast<double>(tr_got[i]) - static_cast<double>(ref_b.y[i]));
        }
        CHECK(dist_c < dist_trace_b);
        CHECK(dev.get_program_cache().num_entries() == entries_before_replay);
    }
}

TEST_SUITE("long") {
    TEST_CASE("q8 full LM head 2048x248320 in 7 uneven tile-aligned chunks") {
        auto& dev = device();
        constexpr std::uint32_t K = 2048;
        // 7 uneven, tile-aligned chunks (in 32-column tiles) summing to 248320 / 32 = 7760 tiles.
        const std::uint32_t chunk_tiles[7] = {1112U, 1110U, 1108U, 1110U, 1112U, 1104U, 1104U};
        constexpr std::uint32_t rows = 4;
        const Tensor x = upload_tile_fp32(dev, make_x_values(32, K, 301), 32, K, DataType::BFLOAT16);
        const std::vector<float> x_host = read_row_major_fp32(x);
        const std::span<const float> x_rows(x_host.data(), rows * K);
        Q8CodeMatmulConfig cfg;
        cfg.m_live = rows;

        std::uint32_t global_n = 0;
        double max_ratio = 0.0;
        for (const std::uint32_t ct : chunk_tiles) {
            CAPTURE(global_n);
            CAPTURE(ct);
            const std::uint32_t n = ct * 32U;
            const std::vector<std::byte> raw = make_raw_q8_blocks(n, K, 302, global_n);
            const DeviceQ8Weight w = make_device_weight(dev, raw, K, n);
            const Tensor out = make_out(dev, 32, n, DataType::FLOAT32);
            run_q8(dev, x, w, out, cfg);
            const std::vector<float> got = read_row_major_fp32(out);
            const auto ref = ttiom::test::q8::reference_matmul(raw, K, n, x_rows, rows);
            const auto check =
                ttiom::test::q8::check_bound(std::span<const float>(got.data(), std::size_t{rows} * n), ref, rows, n);
            CAPTURE(check.failures);
            CAPTURE(check.max_ratio);
            CAPTURE(check.first_row);
            CAPTURE(check.first_col);
            CHECK(check.failures == 0);
            max_ratio = std::max(max_ratio, check.max_ratio);
            global_n += n;
        }
        CHECK(global_n == 248320U);
        CHECK(max_ratio <= 1.0);
    }
}
