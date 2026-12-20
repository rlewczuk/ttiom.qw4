// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "coded.hpp"
#include "device_fixture.hpp"
#include "ops/expert_down/plan.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/expert_down.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"
#include "ttiom/ops/slot_sum.hpp"

using ttiom::ops::DenseStreamDeviceInfo;
using ttiom::ops::expert_down;
using ttiom::ops::ExpertDownConfig;
using ttiom::ops::ExpertDownPlan;
using ttiom::ops::is_supported_expert_down_g;
using ttiom::ops::kExpertDownCodedPageBytes;
using ttiom::ops::kExpertDownCodedPageWords;
using ttiom::ops::kExpertDownPad;
using ttiom::ops::plan_expert_down;

namespace {

using tt::tt_metal::CoreCoord;

DenseStreamDeviceInfo make_blackhole_dev(bool with_dram_workers = true, std::uint64_t l1_bytes = 1200ULL << 10) {
    DenseStreamDeviceInfo dev{
        .banks = 8,
        .grid_x = 11,
        .grid_y = 10,
        .l1_available_bytes = l1_bytes,
        .optimal_dram_workers = {},
    };
    if (with_dram_workers) {
        // Blackhole P150a 8 DRAM-optimal logical workers (spread across rows).
        dev.optimal_dram_workers = {
            CoreCoord{0, 0},
            CoreCoord{0, 1},
            CoreCoord{0, 2},
            CoreCoord{0, 3},
            CoreCoord{0, 5},
            CoreCoord{0, 6},
            CoreCoord{0, 7},
            CoreCoord{0, 8},
        };
    }
    return dev;
}

void check_partition_invariants(const ExpertDownPlan& p, const DenseStreamDeviceInfo& dev) {
    CHECK(p.total_cores >= 1U);
    CHECK(std::uint64_t{p.total_cores} <= std::uint64_t{dev.grid_x} * dev.grid_y);
    CHECK(p.cores.size() == p.total_cores);
    CHECK(p.core_col_start.size() == p.total_cores);
    CHECK(p.core_col_count.size() == p.total_cores);
    CHECK(p.core_bank_phase.size() == p.total_cores);
    CHECK(p.worker_grid.num_cores() == p.total_cores);
    CHECK(p.kb == std::min(p.kt, 16U));
    CHECK(p.nso == (p.kt + 15U) / 16U);
    CHECK(p.slot_pages == p.nt * (p.kt / 2U));
    CHECK(p.ring_w_slots >= 1U);
    CHECK(p.ring_a_slots >= 1U);
    CHECK(p.ring_h_slots >= 2U);
    CHECK(p.cb_bytes <= dev.l1_available_bytes);

    std::set<std::pair<std::size_t, std::size_t>> uniq_cores;
    std::uint32_t expected_col = 0U;
    std::uint32_t max_cols = 0U;
    for (std::uint32_t cid = 0U; cid < p.total_cores; ++cid) {
        CHECK(p.cores[cid].x < dev.grid_x);
        CHECK(p.cores[cid].y < dev.grid_y);
        CHECK(uniq_cores.emplace(p.cores[cid].x, p.cores[cid].y).second);
        CHECK(p.core_col_start[cid] == expected_col);
        CHECK(p.core_col_count[cid] >= 1U);
        expected_col += p.core_col_count[cid];
        max_cols = std::max(max_cols, p.core_col_count[cid]);
    }
    CHECK(expected_col == p.nt);
    CHECK(max_cols == p.max_cols_per_core);
}

// Host model of Blackhole's SFPLUTFP32 (6-entry FP16 table, breakpoints {0.5, 1.0, 1.5, 2.0, 3.0}, strict '<',
// sign retained) applied to forced-exponent unpack |x| = q / 2 for Coded Form's 5 <-> 6 remapped nibbles.
float sfplutfp32_coded_nibble(std::uint8_t nib) {
    const bool neg = (nib & 0x8U) != 0U;
    const std::uint8_t q = nib & 0x7U;
    // Coded Form canonicalizes -0 (0x8) to +0 (0x0).
    REQUIRE(nib != 0x8U);
    const float a = 0.5f * static_cast<float>(q);
    constexpr std::array<float, 5> kBp = {0.5f, 1.0f, 1.5f, 2.0f, 3.0f};
    constexpr std::array<float, 6> kSlope = {1.0f, 1.0f, 1.0f, 1.0f, 4.0f, 6.0f};
    constexpr std::array<float, 6> kIntercept = {0.0f, 0.0f, 0.0f, 0.0f, -6.0f, -15.0f};
    std::size_t seg = 5;
    for (std::size_t i = 0; i < kBp.size(); ++i) {
        if (a < kBp[i]) {
            seg = i;
            break;
        }
    }
    const float mag = (kSlope[seg] * a) + kIntercept[seg];
    return neg ? -mag : mag;
}

float bf16_e8m0_scale(std::uint8_t exp_byte) {
    const std::uint16_t bf16_bits = (exp_byte == 0U) ? 0U : static_cast<std::uint16_t>((exp_byte - 1U) << 7U);
    const std::uint32_t f32_bits = static_cast<std::uint32_t>(bf16_bits) << 16U;
    return std::bit_cast<float>(f32_bits);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_expert_down: Qwen4 shape uses 64 Spread10 cores across all 10 rows") {
        const DenseStreamDeviceInfo dev = make_blackhole_dev(true);
        for (const std::uint32_t g : {8U, 16U, 32U, 64U, 128U}) {
            CAPTURE(g);
            CHECK(is_supported_expert_down_g(g));
            const ExpertDownPlan p = plan_expert_down(g, 512, 2048, dev);
            check_partition_invariants(p, dev);
            CHECK(p.used_spread10);
            CHECK(p.cores_per_bank == 8U);
            CHECK(p.total_cores == 64U);
            CHECK(p.max_cols_per_core == 1U);
            CHECK(p.kb == 16U);
            CHECK(p.nso == 1U);
            CHECK(p.slot_pages == 512U);
            CHECK(p.m_live == 32U);
            // Spread10 covers all 10 compute rows on Blackhole 11x10.
            std::set<std::size_t> rows;
            for (const CoreCoord& c : p.cores) {
                rows.insert(c.y);
            }
            CHECK(rows.size() == dev.grid_y);
        }
    }

    TEST_CASE("plan_expert_down: small, multi-chunk, large, and fallback shapes") {
        const DenseStreamDeviceInfo dev = make_blackhole_dev(true);

        // Minimal valid shape: K = 64, N = 32 (nt = 1 < banks -> fallback 1 core).
        {
            const ExpertDownPlan p = plan_expert_down(8, 64, 32, dev, {.m_live = 1});
            check_partition_invariants(p, dev);
            CHECK(!p.used_spread10);
            CHECK(p.total_cores == 1U);
            CHECK(p.kb == 2U);
            CHECK(p.nso == 1U);
            CHECK(p.slot_pages == 1U);
            CHECK(p.m_live == 1U);
        }
        // Small N < banks: N = 128 (nt = 4).
        {
            const ExpertDownPlan p = plan_expert_down(16, 128, 128, dev);
            check_partition_invariants(p, dev);
            CHECK(p.total_cores == 4U);
            CHECK(p.max_cols_per_core == 1U);
            CHECK(p.kb == 4U);
            CHECK(p.nso == 1U);
        }
        // Non-multiple-of-8 nt >= banks: N = 384 (nt = 12, Spread10 8 cores -> max_cols = 2).
        {
            const ExpertDownPlan p = plan_expert_down(8, 192, 384, dev);
            check_partition_invariants(p, dev);
            CHECK(p.used_spread10);
            CHECK(p.total_cores == 8U);
            CHECK(p.max_cols_per_core == 2U);
            CHECK(p.kb == 6U);
            CHECK(p.nso == 1U);
        }
        // Multi-chunk K > 512: K = 1024 (nso = 2) and K = 576 (kt = 18, nso = 2, uneven tail).
        {
            const ExpertDownPlan p1024 = plan_expert_down(8, 1024, 2048, dev);
            check_partition_invariants(p1024, dev);
            CHECK(p1024.kb == 16U);
            CHECK(p1024.nso == 2U);
            CHECK(p1024.slot_pages == 1024U);

            const ExpertDownPlan p576 = plan_expert_down(8, 576, 2048, dev);
            check_partition_invariants(p576, dev);
            CHECK(p576.kb == 16U);
            CHECK(p576.nso == 2U);
            CHECK(p576.slot_pages == 576U);
        }
        // Large N > grid cores: N = 4096 (nt = 128 -> Spread10 13*8 = 104 cores, max_cols = 2).
        {
            const ExpertDownPlan p = plan_expert_down(8, 512, 4096, dev);
            check_partition_invariants(p, dev);
            CHECK(p.used_spread10);
            CHECK(p.total_cores == 104U);
            CHECK(p.max_cols_per_core == 2U);
        }
        // Fallback when optimal_dram_workers is empty.
        {
            const DenseStreamDeviceInfo dev_no_opt = make_blackhole_dev(false);
            const ExpertDownPlan p = plan_expert_down(8, 512, 2048, dev_no_opt);
            check_partition_invariants(p, dev_no_opt);
            CHECK(!p.used_spread10);
            CHECK(p.total_cores == 64U);
            CHECK(p.max_cols_per_core == 1U);
        }
    }

    TEST_CASE("plan_expert_down: rejects invalid shapes, configs, and tight L1") {
        const DenseStreamDeviceInfo dev = make_blackhole_dev(true);
        for (const std::uint32_t bad_g : {0U, 1U, 7U, 9U, 24U, 256U}) {
            CHECK(!is_supported_expert_down_g(bad_g));
            CHECK_THROWS_AS(plan_expert_down(bad_g, 512, 2048, dev), std::invalid_argument);
        }
        CHECK_THROWS_AS(plan_expert_down(8, 0, 2048, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_expert_down(8, 32, 2048, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_expert_down(8, 96, 2048, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_expert_down(8, 512, 0, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_expert_down(8, 512, 48, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_expert_down(8, 512, 2048, dev, {.m_live = 0}), std::invalid_argument);
        CHECK_THROWS_AS(plan_expert_down(8, 512, 2048, dev, {.m_live = 33}), std::invalid_argument);

        DenseStreamDeviceInfo bad_dev = dev;
        bad_dev.banks = 0;
        CHECK_THROWS_AS(plan_expert_down(8, 512, 2048, bad_dev), std::invalid_argument);
        bad_dev = dev;
        bad_dev.l1_available_bytes = 16ULL << 10;  // too small for any CB configuration
        CHECK_THROWS_AS(plan_expert_down(8, 512, 2048, bad_dev), std::invalid_argument);

        // Tight L1 keeps double-buffered cb_h_stg (ring_h_slots == 2) by shrinking ring_a/ring_w first,
        // and rejects L1 budgets below the ring_h_slots == 2 minimum (~172 KiB for kb = 16).
        DenseStreamDeviceInfo tight_dev = dev;
        tight_dev.l1_available_bytes = 210ULL << 10;
        const ExpertDownPlan tight_plan = plan_expert_down(8, 512, 2048, tight_dev);
        check_partition_invariants(tight_plan, tight_dev);
        CHECK(tight_plan.ring_h_slots == 2U);
        CHECK(tight_plan.ring_a_slots == 1U);

        tight_dev.l1_available_bytes = 160ULL << 10;
        CHECK_THROWS_AS(plan_expert_down(8, 512, 2048, tight_dev), std::invalid_argument);

        // Large synthetic grid dimensions whose 32-bit product wraps to 0 must not overflow or divide by zero.
        DenseStreamDeviceInfo huge_grid = make_blackhole_dev(false);
        huge_grid.grid_x = 65536U;
        huge_grid.grid_y = 65536U;
        const ExpertDownPlan huge_plan = plan_expert_down(8, 512, 2048, huge_grid);
        check_partition_invariants(huge_plan, huge_grid);
        CHECK(huge_plan.total_cores == 64U);
        CHECK(huge_plan.max_cols_per_core == 1U);
    }

    TEST_CASE("coded_form: SFPLUTFP32 LUT and BF16 E8M0 scale match decode_coded bitwise") {
        // Test every valid nibble (0..7, 9..15) and every valid scale byte s in [3, 252] on Coded Form pages.
        constexpr int kRows = 64;
        constexpr int kCols = 256;
        const std::vector<std::byte> pages = ttiom::test::devexp::make_coded_pages(kRows, kCols, 0xE2D0C0DEULL);
        const ttiom::test::devexp::Matrix ref = ttiom::test::devexp::decode_coded(pages, kRows, kCols);

        const auto* bytes = reinterpret_cast<const std::uint8_t*>(pages.data());
        const int nt = kRows / 32;
        const int kt = kCols / 32;
        for (int tr = 0; tr < nt; ++tr) {
            for (int pair = 0; pair < kt / 2; ++pair) {
                const std::uint8_t* page =
                    bytes + (static_cast<std::size_t>(tr * (kt / 2) + pair) * kExpertDownCodedPageBytes);
                for (int half = 0; half < 2; ++half) {
                    const std::uint8_t* codes = page + (half != 0 ? 576 : 0);
                    const std::uint8_t* exps = page + (half != 0 ? 544 : 512);
                    const int tc = 2 * pair + half;
                    for (int n = 0; n < 32; ++n) {
                        const float sc = bf16_e8m0_scale(exps[n]);
                        for (int k = 0; k < 32; ++k) {
                            const int f = 2 * (n / 16) + (k / 16);
                            const int fr = n & 15;
                            const int fc = k & 15;
                            const std::uint8_t byte = codes[(128 * f) + (8 * fr) + (fc / 2)];
                            const std::uint8_t nib = ((fc & 1) != 0) ? (byte >> 4U) : (byte & 0x0FU);
                            const float got = sfplutfp32_coded_nibble(nib) * sc;
                            const float want = ref.row(tr * 32 + n)[tc * 32 + k];
                            REQUIRE(std::bit_cast<std::uint32_t>(got) == std::bit_cast<std::uint32_t>(want));
                        }
                    }
                }
            }
        }

        // Also explicitly check extreme valid scale bounds s = 3 (e = 4) and s = 252 (e = 253) across all 15 nibbles.
        for (const std::uint8_t s : {std::uint8_t{3}, std::uint8_t{127}, std::uint8_t{252}}) {
            const float expected_scale = std::ldexp(1.0f, static_cast<int>(s) - 127);
            const auto got_bits = std::bit_cast<std::uint32_t>(bf16_e8m0_scale(static_cast<std::uint8_t>(s + 1U)));
            CHECK(got_bits == std::bit_cast<std::uint32_t>(expected_scale));
        }
        // Check exact LUT outputs for all 15 Coded Form nibbles (5 <-> 6 swapped).
        constexpr std::array<float, 8> kCodedMag = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 4.0f, 3.0f, 6.0f};
        for (std::uint8_t q = 0; q < 8; ++q) {
            CHECK(sfplutfp32_coded_nibble(q) == kCodedMag[q]);
            if (q > 0) {
                CHECK(sfplutfp32_coded_nibble(static_cast<std::uint8_t>(q | 0x8U)) == -kCodedMag[q]);
            }
        }
    }
}

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;
using ttnn::Layout;
using ttnn::Tensor;

const MemoryConfig kDram{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
const MemoryConfig kL1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

TensorSpec make_spec(
    DataType dt, std::vector<std::uint32_t> shape, Layout lay = Layout::TILE, const MemoryConfig& mem = kDram) {
    return TensorSpec(ttnn::Shape(std::move(shape)), TensorLayout(dt, PageConfig(lay), mem));
}

Tensor make_empty_dev(
    ttnn::MeshDevice& dev,
    DataType dt,
    std::vector<std::uint32_t> shape,
    Layout lay = Layout::TILE,
    const MemoryConfig& mem = kDram) {
    return ttnn::create_device_tensor(make_spec(dt, std::move(shape), lay, mem), &dev);
}

Tensor make_buffer_view(const Tensor& base, const TensorSpec& view_spec, std::uint64_t offset) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    auto config = std::get<tt::tt_metal::distributed::ReplicatedBufferConfig>(buffer.global_config());
    config.size = view_spec.compute_packed_buffer_size_bytes();
    auto local = buffer.device_local_config();
    local.page_size = view_spec.compute_page_size_bytes();
    auto part =
        tt::tt_metal::distributed::MeshBuffer::create(config, local, buffer.device(), buffer.address() + offset);
    return Tensor(ttnn::DeviceStorage(
        base.device_storage(),
        tt::tt_metal::mesh_tensor_from_buffer_with_topology(std::move(*part), view_spec, base.tensor_topology())));
}

// Uploads row-major BF16 h [G, 32, K] as [1, G, 32, K] BFLOAT16 TILE DRAM interleaved.
Tensor upload_h_bf16(ttnn::MeshDevice& dev, std::span<const float> h_rm, std::uint32_t g, std::uint32_t k) {
    std::vector<bfloat16> h_bf16(h_rm.size());
    for (std::size_t i = 0; i < h_rm.size(); ++i) {
        h_bf16[i] = bfloat16(h_rm[i]);
    }
    const Tensor host = Tensor(
        tt::tt_metal::HostBuffer(std::move(h_bf16)), make_spec(DataType::BFLOAT16, {1, g, 32, k}, Layout::ROW_MAJOR));
    return ttnn::to_layout(host.to_device(&dev, kDram), Layout::TILE);
}

// Builds Coded Form slot tensor [1, S, P, 272] UINT32 ROW_MAJOR DRAM interleaved and its exact FP32 decoded matrices.
struct CodedSlotBank {
    Tensor w_dev;
    std::vector<ttiom::test::devexp::Matrix> decoded;  // each [N, K]
};

CodedSlotBank make_coded_slot_bank(
    ttnn::MeshDevice& dev, std::uint32_t s, std::uint32_t n, std::uint32_t k, std::uint64_t seed) {
    const std::uint32_t p = (n / 32U) * (k / 64U);
    const std::size_t slot_words = std::size_t{p} * kExpertDownCodedPageWords;
    std::vector<std::uint32_t> words(std::size_t{s} * slot_words);
    std::vector<ttiom::test::devexp::Matrix> decoded;
    decoded.reserve(s);
    for (std::uint32_t slot = 0U; slot < s; ++slot) {
        const std::vector<std::byte> pages =
            ttiom::test::devexp::make_coded_pages(static_cast<int>(n), static_cast<int>(k), seed + (slot * 1009ULL));
        REQUIRE(pages.size() == slot_words * sizeof(std::uint32_t));
        std::memcpy(words.data() + (std::size_t{slot} * slot_words), pages.data(), pages.size());
        decoded.push_back(ttiom::test::devexp::decode_coded(pages, static_cast<int>(n), static_cast<int>(k)));
    }
    Tensor w_dev = Tensor(
                       tt::tt_metal::HostBuffer(std::move(words)),
                       make_spec(DataType::UINT32, {1, s, p, kExpertDownCodedPageWords}, Layout::ROW_MAJOR))
                       .to_device(&dev, kDram);
    return CodedSlotBank{.w_dev = std::move(w_dev), .decoded = std::move(decoded)};
}

Tensor upload_idx(ttnn::MeshDevice& dev, std::span<const std::uint16_t> idx_vals) {
    std::vector<std::uint16_t> v(idx_vals.begin(), idx_vals.end());
    return Tensor(
               tt::tt_metal::HostBuffer(std::move(v)),
               make_spec(DataType::UINT16, {1, 1, 1, static_cast<std::uint32_t>(idx_vals.size())}, Layout::ROW_MAJOR))
        .to_device(&dev, kDram);
}

Tensor upload_live_rows(ttnn::MeshDevice& dev, std::uint32_t m_live) {
    return Tensor(
               tt::tt_metal::HostBuffer(std::vector<std::uint32_t>{m_live}),
               make_spec(DataType::UINT32, {1}, Layout::ROW_MAJOR))
        .to_device(&dev, kDram);
}

std::vector<float> read_out_rm(const Tensor& out_dev) { return out_dev.to_vector<float>(); }

// Independent exact FP64 host reference: decode_coded -> per-expert FP64 matmul -> ascending FP32 sum from +0.0f.
std::vector<float> host_fp64_reference(
    std::span<const float> h_rm,
    const std::vector<ttiom::test::devexp::Matrix>& decoded_slots,
    std::span<const std::uint16_t> idx_vals,
    std::uint32_t m_live,
    std::uint32_t k,
    std::uint32_t n) {
    // Round h to BF16 as stored in device h tensor.
    std::vector<float> acc(std::size_t{m_live} * n, 0.0f);
    for (std::uint32_t g = 0U; g < idx_vals.size(); ++g) {
        if (idx_vals[g] == kExpertDownPad) {
            continue;
        }
        const auto& w = decoded_slots[idx_vals[g]];
        const std::size_t h_base = std::size_t{g} * 32U * k;
        for (std::uint32_t r = 0U; r < m_live; ++r) {
            for (std::uint32_t c = 0U; c < n; ++c) {
                const float* w_row = w.row(static_cast<int>(c));
                double dot = 0.0;
                for (std::uint32_t j = 0U; j < k; ++j) {
                    const float hj = static_cast<float>(bfloat16(h_rm[h_base + (std::size_t{r} * k) + j]));
                    dot += static_cast<double>(hj) * static_cast<double>(w_row[j]);
                }
                acc[(std::size_t{r} * n) + c] = acc[(std::size_t{r} * n) + c] + static_cast<float>(dot);
            }
        }
    }
    return acc;
}

double compute_pcc(std::span<const float> got, std::span<const float> ref) {
    REQUIRE(got.size() == ref.size());
    double mean_g = 0.0;
    double mean_r = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        mean_g += static_cast<double>(got[i]);
        mean_r += static_cast<double>(ref[i]);
    }
    mean_g /= static_cast<double>(got.size());
    mean_r /= static_cast<double>(ref.size());
    double num = 0.0;
    double dg = 0.0;
    double dr = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double x = static_cast<double>(got[i]) - mean_g;
        const double y = static_cast<double>(ref[i]) - mean_r;
        num += x * y;
        dg += x * x;
        dr += y * y;
    }
    if (dg == 0.0 && dr == 0.0) {
        return 1.0;
    }
    return num / std::sqrt(dg * dr);
}

double compute_rel_l2(std::span<const float> got, std::span<const float> ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

std::vector<float> make_random_h(std::uint32_t g, std::uint32_t k, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> h(std::size_t{g} * 32U * k);
    for (float& v : h) {
        v = static_cast<float>(bfloat16(dist(rng)));
    }
    return h;
}

}  // namespace

TEST_SUITE("device") {
    // Runs first on fresh L1 to catch stale-L1 bugs on partial-slot first calls (bsfp4 S30 / short-job barrier bug).
    TEST_CASE(
        "fresh_l1_and_trace: partial-slot first call, Direct16c L1==DRAM bitwise, cache hit, alloc, trace replay") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kG = 8;
        constexpr std::uint32_t kK = 512;
        constexpr std::uint32_t kN = 2048;
        constexpr std::uint32_t kS = 10;

        const CodedSlotBank bank_a = make_coded_slot_bank(dev, kS, kN, kK, 0xF0010001ULL);
        const CodedSlotBank bank_b = make_coded_slot_bank(dev, kS, kN, kK, 0xF0020002ULL);
        const std::vector<float> h_a_rm = make_random_h(kG, kK, 0xF0030003ULL);
        const std::vector<float> h_b_rm = make_random_h(kG, kK, 0xF0040004ULL);
        const Tensor h_a = upload_h_bf16(dev, h_a_rm, kG, kK);
        const Tensor h_b = upload_h_bf16(dev, h_b_rm, kG, kK);

        const std::vector<std::uint16_t> idx_partial = {
            kExpertDownPad, 2, kExpertDownPad, kExpertDownPad, 7, kExpertDownPad, kExpertDownPad, kExpertDownPad};
        const std::vector<std::uint16_t> idx_full = {0, 1, 2, 3, 4, 5, 6, 7};
        const std::vector<std::uint16_t> idx_alt = {9, kExpertDownPad, 5, 1, kExpertDownPad, 8, 3, 0};
        const std::vector<std::uint16_t> idx_all_pad(kG, kExpertDownPad);

        Tensor idx_a = upload_idx(dev, idx_partial);
        Tensor idx_b = upload_idx(dev, idx_alt);
        Tensor live_dram = upload_live_rows(dev, 1U);
        Tensor live_l1 = upload_live_rows(dev, 1U);

        const MemoryConfig l1_16c =
            ttiom::ops::gr_up_mix_output_l1_memory_config(ttiom::ops::dense_stream_device_info(dev), DataType::FLOAT32);
        Tensor out_dram = make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, kDram);
        Tensor out_l1 = make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, l1_16c);

        // 1. Fresh-L1 partial-slot first call (2 active, 6 pad, m_live = 1) on DRAM and Direct16c L1.
        expert_down(h_a, bank_a.w_dev, idx_a, out_dram, {}, live_dram);
        expert_down(h_a, bank_a.w_dev, idx_a, out_l1, {}, live_l1);
        const std::vector<float> got_first_dram = read_out_rm(out_dram);
        const std::vector<float> got_first_l1 = read_out_rm(out_l1);
        CHECK(std::memcmp(got_first_dram.data(), got_first_l1.data(), got_first_dram.size() * sizeof(float)) == 0);
        const std::vector<float> ref_first = host_fp64_reference(h_a_rm, bank_a.decoded, idx_partial, 1U, kK, kN);
        CHECK(compute_pcc(std::span<const float>(got_first_dram.data(), kN), ref_first) >= 0.9999);

        // 2. Program-cache hit across changing buffer addresses & table values + zero dynamic device allocations.
        const std::size_t entries_before = dev.num_program_cache_entries();
        ttiom::test::dense::expect_no_allocation(dev, [&] {
            expert_down(h_b, bank_b.w_dev, idx_b, out_dram, {}, live_dram);
            expert_down(h_b, bank_b.w_dev, idx_b, out_l1, {}, live_l1);
        });
        CHECK(dev.num_program_cache_entries() == entries_before);
        const std::vector<float> got_b_dram = read_out_rm(out_dram);
        const std::vector<float> got_b_l1 = read_out_rm(out_l1);
        CHECK(std::memcmp(got_b_dram.data(), got_b_l1.data(), got_b_dram.size() * sizeof(float)) == 0);
        const std::vector<float> ref_b = host_fp64_reference(h_b_rm, bank_b.decoded, idx_alt, 1U, kK, kN);
        CHECK(compute_pcc(std::span<const float>(got_b_dram.data(), kN), ref_b) >= 0.9999);

        // 3. Trace capture + replay with updated idx and live_rows_table (crossing m_live = 1, 2, 4, 32, and all-pad).
        Tensor eager_dram = make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, kDram);
        Tensor eager_l1 = make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, l1_16c);

        const auto trace = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        expert_down(h_a, bank_a.w_dev, idx_a, out_dram, {}, live_dram);
        expert_down(h_b, bank_b.w_dev, idx_b, out_l1, {}, live_l1);
        ttnn::operations::trace::end_trace_capture(&dev, trace, ttnn::QueueId(0));

        struct ReplayStep {
            std::uint32_t m_a;
            std::uint32_t m_b;
            const std::vector<std::uint16_t>* ia;
            const std::vector<std::uint16_t>* ib;
        };
        const ReplayStep steps[] = {
            {1U, 2U, &idx_partial, &idx_full},
            {4U, 4U, &idx_full, &idx_alt},
            {2U, 1U, &idx_all_pad, &idx_partial},
            {32U, 4U, &idx_alt, &idx_all_pad},
            {1U, 1U, &idx_full, &idx_full},
        };
        for (const ReplayStep& st : steps) {
            CAPTURE(st.m_a);
            CAPTURE(st.m_b);
            ttnn::copy_to_device(
                Tensor::from_vector(*st.ia, make_spec(DataType::UINT16, {1, 1, 1, kG}, Layout::ROW_MAJOR)),
                idx_a,
                ttnn::QueueId(0));
            ttnn::copy_to_device(
                Tensor::from_vector(*st.ib, make_spec(DataType::UINT16, {1, 1, 1, kG}, Layout::ROW_MAJOR)),
                idx_b,
                ttnn::QueueId(0));
            ttnn::copy_to_device(
                Tensor::from_vector(
                    std::vector<std::uint32_t>{st.m_a}, make_spec(DataType::UINT32, {1}, Layout::ROW_MAJOR)),
                live_dram,
                ttnn::QueueId(0));
            ttnn::copy_to_device(
                Tensor::from_vector(
                    std::vector<std::uint32_t>{st.m_b}, make_spec(DataType::UINT32, {1}, Layout::ROW_MAJOR)),
                live_l1,
                ttnn::QueueId(0));

            ttnn::operations::trace::execute_trace(&dev, trace, ttnn::QueueId(0), false);
            const std::vector<float> tr_dram = read_out_rm(out_dram);
            const std::vector<float> tr_l1 = read_out_rm(out_l1);

            expert_down(h_a, bank_a.w_dev, idx_a, eager_dram, {.m_live = st.m_a});
            expert_down(h_b, bank_b.w_dev, idx_b, eager_l1, {.m_live = st.m_b});
            const std::vector<float> eg_dram = read_out_rm(eager_dram);
            const std::vector<float> eg_l1 = read_out_rm(eager_l1);

            CHECK(std::memcmp(tr_dram.data(), eg_dram.data(), tr_dram.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(tr_l1.data(), eg_l1.data(), tr_l1.size() * sizeof(float)) == 0);
            if (st.ia == &idx_all_pad) {
                for (const float v : tr_dram) {
                    REQUIRE(std::bit_cast<std::uint32_t>(v) == 0x00000000U);
                }
            }
            if (st.ib == &idx_all_pad) {
                for (const float v : tr_l1) {
                    REQUIRE(std::bit_cast<std::uint32_t>(v) == 0x00000000U);
                }
            }
        }
        ttnn::operations::trace::release_trace(&dev, trace);
    }

    TEST_CASE("validation: invalid shapes, dtypes, layouts, memory, and aliasing throw std::invalid_argument") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kG = 8;
        constexpr std::uint32_t kK = 128;
        constexpr std::uint32_t kN = 256;
        constexpr std::uint32_t kS = 4;
        constexpr std::uint32_t kP = (kN / 32U) * (kK / 64U);

        const Tensor h = make_empty_dev(dev, DataType::BFLOAT16, {1, kG, 32, kK});
        const Tensor w =
            make_empty_dev(dev, DataType::UINT32, {1, kS, kP, kExpertDownCodedPageWords}, Layout::ROW_MAJOR);
        const Tensor idx = make_empty_dev(dev, DataType::UINT16, {1, 1, 1, kG}, Layout::ROW_MAJOR);
        const Tensor out = make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN});
        const Tensor live = make_empty_dev(dev, DataType::UINT32, {1}, Layout::ROW_MAJOR);

        // Wrong dtypes / layouts / memory configs.
        CHECK_THROWS_AS(
            expert_down(make_empty_dev(dev, DataType::FLOAT32, {1, kG, 32, kK}), w, idx, out), std::invalid_argument);
        CHECK_THROWS_AS(
            expert_down(make_empty_dev(dev, DataType::BFLOAT16, {1, kG, 32, kK}, Layout::ROW_MAJOR), w, idx, out),
            std::invalid_argument);
        CHECK_THROWS_AS(
            expert_down(make_empty_dev(dev, DataType::BFLOAT16, {1, kG, 32, kK}, Layout::TILE, kL1), w, idx, out),
            std::invalid_argument);
        CHECK_THROWS_AS(
            expert_down(
                h,
                make_empty_dev(dev, DataType::UINT16, {1, kS, kP, kExpertDownCodedPageWords}, Layout::ROW_MAJOR),
                idx,
                out),
            std::invalid_argument);
        CHECK_THROWS_AS(
            expert_down(h, w, make_empty_dev(dev, DataType::UINT32, {1, 1, 1, kG}, Layout::ROW_MAJOR), out),
            std::invalid_argument);
        CHECK_THROWS_AS(
            expert_down(h, w, idx, make_empty_dev(dev, DataType::BFLOAT16, {1, 1, 32, kN})), std::invalid_argument);
        CHECK_THROWS_AS(
            expert_down(h, w, idx, make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN}, Layout::ROW_MAJOR)),
            std::invalid_argument);
        CHECK_THROWS_AS(
            expert_down(h, w, idx, make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, kL1)),
            std::invalid_argument);

        // Wrong shapes: unsupported G, K not multiple of 64, mismatched P, mismatched idx G, wrong out rank/rows.
        CHECK_THROWS_AS(
            expert_down(
                make_empty_dev(dev, DataType::BFLOAT16, {1, 12, 32, kK}),
                w,
                make_empty_dev(dev, DataType::UINT16, {1, 1, 1, 12}, Layout::ROW_MAJOR),
                out),
            std::invalid_argument);
        CHECK_THROWS_AS(
            expert_down(make_empty_dev(dev, DataType::BFLOAT16, {1, kG, 32, 32}), w, idx, out), std::invalid_argument);
        CHECK_THROWS_AS(
            expert_down(
                h,
                make_empty_dev(dev, DataType::UINT32, {1, kS, kP + 1U, kExpertDownCodedPageWords}, Layout::ROW_MAJOR),
                idx,
                out),
            std::invalid_argument);
        CHECK_THROWS_AS(
            expert_down(h, make_empty_dev(dev, DataType::UINT32, {1, kS, kP, 144}, Layout::ROW_MAJOR), idx, out),
            std::invalid_argument);
        CHECK_THROWS_AS(
            expert_down(h, w, make_empty_dev(dev, DataType::UINT16, {1, 1, 1, 16}, Layout::ROW_MAJOR), out),
            std::invalid_argument);
        CHECK_THROWS_AS(
            expert_down(h, w, idx, make_empty_dev(dev, DataType::FLOAT32, {1, 1, 64, kN})), std::invalid_argument);

        // Bad live_rows_table dtype/layout/volume.
        CHECK_THROWS_AS(
            expert_down(h, w, idx, out, {}, make_empty_dev(dev, DataType::UINT16, {1}, Layout::ROW_MAJOR)),
            std::invalid_argument);
        CHECK_THROWS_AS(
            expert_down(h, w, idx, out, {}, make_empty_dev(dev, DataType::UINT32, {2}, Layout::ROW_MAJOR)),
            std::invalid_argument);

        // Bad config m_live.
        CHECK_THROWS_AS(expert_down(h, w, idx, out, {.m_live = 0}, live), std::invalid_argument);
        CHECK_THROWS_AS(expert_down(h, w, idx, out, {.m_live = 33}, live), std::invalid_argument);

        // Host tensor rejected.
        const Tensor h_host = Tensor(
            tt::tt_metal::HostBuffer(std::vector<bfloat16>(std::size_t{kG} * 32 * kK)),
            make_spec(DataType::BFLOAT16, {1, kG, 32, kK}));
        CHECK_THROWS_AS(expert_down(h_host, w, idx, out), std::invalid_argument);

        // Output aliasing with h, w_down, idx, or live_rows_table (valid out spec overlapping input buffer).
        const TensorSpec out_spec = make_spec(DataType::FLOAT32, {1, 1, 32, kN});
        CHECK_THROWS_AS(expert_down(h, w, idx, make_buffer_view(h, out_spec, 0)), std::invalid_argument);
        CHECK_THROWS_AS(expert_down(h, w, idx, make_buffer_view(w, out_spec, 0)), std::invalid_argument);
        CHECK_THROWS_AS(expert_down(h, w, idx, make_buffer_view(idx, out_spec, 0)), std::invalid_argument);
        CHECK_THROWS_AS(expert_down(h, w, idx, make_buffer_view(live, out_spec, 0), {}, live), std::invalid_argument);
    }

    TEST_CASE("correctness: Qwen4 shape vs FP64 reference and mxfp4_matmul + slot_sum") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kG = 8;
        constexpr std::uint32_t kK = 512;
        constexpr std::uint32_t kN = 2048;
        constexpr std::uint32_t kS = 12;

        const CodedSlotBank bank = make_coded_slot_bank(dev, kS, kN, kK, 0x11112222ULL);
        const std::vector<float> h_rm = make_random_h(kG, kK, 0x33334444ULL);
        const Tensor h_dev = upload_h_bf16(dev, h_rm, kG, kK);
        const std::vector<std::uint16_t> idx_vals = {0, 2, 3, 5, 7, 8, 10, 11};
        const Tensor idx_dev = upload_idx(dev, idx_vals);

        // Baseline: mxfp4_matmul + ops::slot_sum on the same Coded Form weights.
        const Tensor y_mxfp4 = make_empty_dev(dev, DataType::FLOAT32, {1, kG, 32, kN});
        const Tensor out_mxfp4 = make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN});
        ttiom::ops::mxfp4_matmul(ttiom::ops::Mxfp4Mode::grouped, h_dev, bank.w_dev, idx_dev, y_mxfp4);
        ttiom::ops::slot_sum(y_mxfp4, out_mxfp4);
        const std::vector<float> base_rm = read_out_rm(out_mxfp4);

        for (const std::uint32_t m_live : {1U, 2U, 4U, 32U}) {
            CAPTURE(m_live);
            const Tensor out_dev = make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN});
            if (m_live == 32U) {
                // Omitted live_rows_table defaults to all 32 rows live.
                expert_down(h_dev, bank.w_dev, idx_dev, out_dev);
            } else {
                const Tensor live_dev = upload_live_rows(dev, m_live);
                expert_down(h_dev, bank.w_dev, idx_dev, out_dev, {}, live_dev);
            }
            const std::vector<float> got_all = read_out_rm(out_dev);

            const std::size_t live_elems = std::size_t{m_live} * kN;
            const std::span<const float> got(got_all.data(), live_elems);
            const std::span<const float> base(base_rm.data(), live_elems);
            const std::vector<float> ref = host_fp64_reference(h_rm, bank.decoded, idx_vals, m_live, kK, kN);

            const double pcc = compute_pcc(got, ref);
            const double err = compute_rel_l2(got, ref);
            const double base_err = compute_rel_l2(base, ref);
            INFO("m_live=" << m_live << " pcc=" << pcc << " err=" << err << " base_err=" << base_err);
            CHECK(pcc >= 0.9999);
            CHECK(err <= base_err);
        }
    }

    TEST_CASE("correctness: strict ascending-slot FP32 accumulation order (cancellation)") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kG = 8;
        constexpr std::uint32_t kK = 64;
        constexpr std::uint32_t kN = 32;
        constexpr std::uint32_t kS = 3;
        constexpr std::uint32_t kP = (kN / 32U) * (kK / 64U);

        // Build 3 exact Coded Form experts whose first-element weight produces dot products +2^24, -2^24, and +1.0
        // when h[g, row, 0] == 1.0f (all other entries 0).
        const auto pack_single_col = [&](float val) {
            std::vector<float> w(std::size_t{kN} * kK, 0.0f);
            for (std::uint32_t r = 0U; r < kN; ++r) {
                w[std::size_t{r} * kK] = val;
            }
            return ttiom::test::devexp::pack_coded(w, static_cast<int>(kN), static_cast<int>(kK));
        };
        const std::vector<std::byte> p_pos = pack_single_col(16777216.0f);   // +2^24
        const std::vector<std::byte> p_neg = pack_single_col(-16777216.0f);  // -2^24
        const std::vector<std::byte> p_one = pack_single_col(1.0f);          // +1.0

        const std::size_t slot_words = std::size_t{kP} * kExpertDownCodedPageWords;
        std::vector<std::uint32_t> words(std::size_t{kS} * slot_words);
        std::memcpy(words.data() + (0 * slot_words), p_pos.data(), p_pos.size());
        std::memcpy(words.data() + (1 * slot_words), p_neg.data(), p_neg.size());
        std::memcpy(words.data() + (2 * slot_words), p_one.data(), p_one.size());
        const Tensor w_dev = Tensor(
                                 tt::tt_metal::HostBuffer(std::move(words)),
                                 make_spec(DataType::UINT32, {1, kS, kP, kExpertDownCodedPageWords}, Layout::ROW_MAJOR))
                                 .to_device(&dev, kDram);

        std::vector<float> h_rm(std::size_t{kG} * 32U * kK, 0.0f);
        for (std::uint32_t g = 0U; g < kG; ++g) {
            for (std::uint32_t r = 0U; r < 4U; ++r) {
                h_rm[(std::size_t{g} * 32U * kK) + (std::size_t{r} * kK)] = 1.0f;
            }
        }
        const Tensor h_dev = upload_h_bf16(dev, h_rm, kG, kK);
        const Tensor live_dev = upload_live_rows(dev, 4U);
        const Tensor out_dev = make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN});

        // Order [+2^24, -2^24, +1.0]: ((+0.0f + 2^24) + (-2^24)) + 1.0f == 1.0f.
        const std::vector<std::uint16_t> idx_cancel_first = {
            0, 1, 2, kExpertDownPad, kExpertDownPad, kExpertDownPad, kExpertDownPad, kExpertDownPad};
        expert_down(h_dev, w_dev, upload_idx(dev, idx_cancel_first), out_dev, {}, live_dev);
        const std::vector<float> got1 = read_out_rm(out_dev);
        for (std::uint32_t r = 0U; r < 4U; ++r) {
            for (std::uint32_t c = 0U; c < kN; ++c) {
                REQUIRE(
                    std::bit_cast<std::uint32_t>(got1[(std::size_t{r} * kN) + c]) ==
                    std::bit_cast<std::uint32_t>(1.0f));
            }
        }

        // Order [+2^24, +1.0, -2^24]: ((+0.0f + 2^24) + 1.0f) + (-2^24) == 0.0f (1.0f rounded away in FP32).
        const std::vector<std::uint16_t> idx_swallow = {
            0, 2, 1, kExpertDownPad, kExpertDownPad, kExpertDownPad, kExpertDownPad, kExpertDownPad};
        expert_down(h_dev, w_dev, upload_idx(dev, idx_swallow), out_dev, {}, live_dev);
        const std::vector<float> got2 = read_out_rm(out_dev);
        for (std::uint32_t r = 0U; r < 4U; ++r) {
            for (std::uint32_t c = 0U; c < kN; ++c) {
                REQUIRE(std::bit_cast<std::uint32_t>(got2[(std::size_t{r} * kN) + c]) == 0x00000000U);
            }
        }
    }

    TEST_CASE("correctness: full compact buckets G in {8, 16, 32, 64, 128} and Direct16c L1 == DRAM bitwise") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kK = 512;
        constexpr std::uint32_t kN = 2048;
        constexpr std::uint32_t kS = 16;

        const CodedSlotBank bank = make_coded_slot_bank(dev, kS, kN, kK, 0xB0C4E700ULL);
        const MemoryConfig l1_16c =
            ttiom::ops::gr_up_mix_output_l1_memory_config(ttiom::ops::dense_stream_device_info(dev), DataType::FLOAT32);
        const Tensor out_dram = make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, kDram);
        const Tensor out_l1 = make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, l1_16c);

        for (const std::uint32_t g : {8U, 16U, 32U, 64U, 128U}) {
            CAPTURE(g);
            const std::uint32_t m_live = (g == 8U) ? 1U : ((g == 16U) ? 2U : 4U);
            const std::vector<float> h_rm = make_random_h(g, kK, 0xB0C4E700ULL + g);
            const Tensor h_dev = upload_h_bf16(dev, h_rm, g, kK);
            std::vector<std::uint16_t> idx_vals(g, kExpertDownPad);
            for (std::uint32_t i = 0U; i < g; ++i) {
                if ((i % 3U) != 2U) {
                    idx_vals[i] = static_cast<std::uint16_t>((i * 5U) % kS);
                }
            }
            const Tensor idx_dev = upload_idx(dev, idx_vals);
            const Tensor live_dev = upload_live_rows(dev, m_live);

            expert_down(h_dev, bank.w_dev, idx_dev, out_dram, {}, live_dev);
            expert_down(h_dev, bank.w_dev, idx_dev, out_l1, {}, live_dev);
            const std::vector<float> got_dram = read_out_rm(out_dram);
            const std::vector<float> got_l1 = read_out_rm(out_l1);
            CHECK(std::memcmp(got_dram.data(), got_l1.data(), got_dram.size() * sizeof(float)) == 0);

            const std::size_t live_elems = std::size_t{m_live} * kN;
            const std::span<const float> got(got_dram.data(), live_elems);
            const std::vector<float> ref = host_fp64_reference(h_rm, bank.decoded, idx_vals, m_live, kK, kN);

            const Tensor y_mxfp4 = make_empty_dev(dev, DataType::FLOAT32, {1, g, 32, kN});
            const Tensor out_mxfp4 = make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN});
            ttiom::ops::mxfp4_matmul(ttiom::ops::Mxfp4Mode::grouped, h_dev, bank.w_dev, idx_dev, y_mxfp4);
            ttiom::ops::slot_sum(y_mxfp4, out_mxfp4);
            const std::vector<float> base_rm = read_out_rm(out_mxfp4);
            const std::span<const float> base(base_rm.data(), live_elems);

            const double pcc = compute_pcc(got, ref);
            const double err = compute_rel_l2(got, ref);
            const double base_err = compute_rel_l2(base, ref);
            INFO("g=" << g << " m_live=" << m_live << " pcc=" << pcc << " err=" << err << " base_err=" << base_err);
            CHECK(pcc >= 0.9999);
            CHECK(err <= base_err);
        }
    }

    TEST_CASE("correctness: all-pad emits exact +0.0f (0x00000000) and mixed pad skips 0xFFFF") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kG = 8;
        constexpr std::uint32_t kK = 512;
        constexpr std::uint32_t kN = 2048;
        constexpr std::uint32_t kS = 6;

        const CodedSlotBank bank = make_coded_slot_bank(dev, kS, kN, kK, 0x55556666ULL);
        const std::vector<float> h_rm = make_random_h(kG, kK, 0x77778888ULL);
        const Tensor h_dev = upload_h_bf16(dev, h_rm, kG, kK);

        // Pre-fill out with non-zero poison (-1.0f) to verify all-pad overwrites with exact +0.0f (0x00000000).
        const Tensor out_dev = ttnn::to_layout(
            Tensor(
                tt::tt_metal::HostBuffer(std::vector<float>(std::size_t{32} * kN, -1.0f)),
                make_spec(DataType::FLOAT32, {1, 1, 32, kN}, Layout::ROW_MAJOR))
                .to_device(&dev, kDram),
            Layout::TILE);
        const std::vector<std::uint16_t> all_pad(kG, kExpertDownPad);
        const Tensor idx_pad = upload_idx(dev, all_pad);
        const Tensor live_dev = upload_live_rows(dev, 4U);
        expert_down(h_dev, bank.w_dev, idx_pad, out_dev, {}, live_dev);
        const std::vector<float> got_pad = read_out_rm(out_dev);
        for (std::size_t i = 0; i < got_pad.size(); ++i) {
            REQUIRE(std::bit_cast<std::uint32_t>(got_pad[i]) == 0x00000000U);
        }

        // Mixed non-contiguous active + 0xFFFF pad slots.
        const std::vector<std::uint16_t> mixed_idx = {
            kExpertDownPad, 1, kExpertDownPad, 4, 0, kExpertDownPad, 5, kExpertDownPad};
        const Tensor idx_mixed = upload_idx(dev, mixed_idx);
        expert_down(h_dev, bank.w_dev, idx_mixed, out_dev, {}, live_dev);
        const std::vector<float> got_mixed_all = read_out_rm(out_dev);
        const std::span<const float> got_mixed(got_mixed_all.data(), std::size_t{4} * kN);
        const std::vector<float> ref_mixed = host_fp64_reference(h_rm, bank.decoded, mixed_idx, 4U, kK, kN);
        CHECK(compute_pcc(got_mixed, ref_mixed) >= 0.9999);
    }

    TEST_CASE("correctness: small K=64 (batch=2) and multi-chunk K=576/1024 (NSO=2)") {
        auto& dev = ttiom::test::dense::device();
        for (const std::uint32_t k : {64U, 576U, 1024U}) {
            CAPTURE(k);
            constexpr std::uint32_t kG = 8;
            constexpr std::uint32_t kN = 256;
            constexpr std::uint32_t kS = 4;

            const CodedSlotBank bank = make_coded_slot_bank(dev, kS, kN, k, 0x99990000ULL + k);
            const std::vector<float> h_rm = make_random_h(kG, k, 0xAAAA0000ULL + k);
            const Tensor h_dev = upload_h_bf16(dev, h_rm, kG, k);
            const std::vector<std::uint16_t> idx_vals = {0, 1, 2, 3, kExpertDownPad, 2, 0, kExpertDownPad};
            const Tensor idx_dev = upload_idx(dev, idx_vals);
            const Tensor live_dev = upload_live_rows(dev, 3U);
            const Tensor out_dev = make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN});

            expert_down(h_dev, bank.w_dev, idx_dev, out_dev, {}, live_dev);
            const std::vector<float> got_all = read_out_rm(out_dev);
            const std::span<const float> got(got_all.data(), std::size_t{3} * kN);
            const std::vector<float> ref = host_fp64_reference(h_rm, bank.decoded, idx_vals, 3U, k, kN);
            CHECK(compute_pcc(got, ref) >= 0.9999);
        }
    }

    TEST_CASE("correctness: uneven multi-column-per-core fanout (N=384, K=64, G=8)") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kG = 8;
        constexpr std::uint32_t kK = 64;
        constexpr std::uint32_t kN = 384;  // nt = 12 across 8 Spread10 cores: cores 0..3 get 2 cols, 4..7 get 1 col
        constexpr std::uint32_t kS = 8;

        const CodedSlotBank bank = make_coded_slot_bank(dev, kS, kN, kK, 0xCAFE0384ULL);
        const std::vector<float> h_rm = make_random_h(kG, kK, 0xBEEF0384ULL);
        const Tensor h_dev = upload_h_bf16(dev, h_rm, kG, kK);
        const std::vector<std::uint16_t> idx_vals = {0, 1, 2, 3, 4, 5, 6, 7};
        const Tensor idx_dev = upload_idx(dev, idx_vals);
        const Tensor out_dev = make_empty_dev(dev, DataType::FLOAT32, {1, 1, 32, kN});

        // Exercise both compact-ring (m_live=3) and full-tile double-buffered ring wrap (m_live=32, 16 steps).
        for (const std::uint32_t m_live : {3U, 32U}) {
            CAPTURE(m_live);
            const Tensor live_dev = upload_live_rows(dev, m_live);
            expert_down(h_dev, bank.w_dev, idx_dev, out_dev, {}, live_dev);
            const std::vector<float> got_all = read_out_rm(out_dev);
            const std::span<const float> got(got_all.data(), std::size_t{m_live} * kN);
            const std::vector<float> ref = host_fp64_reference(h_rm, bank.decoded, idx_vals, m_live, kK, kN);
            CHECK(compute_pcc(got, ref) >= 0.9999);
        }
    }
}
