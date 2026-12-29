// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::route_prefill unit tests: pure-host planner & metadata validation.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/storage.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "alloc_check.hpp"
#include "dense/routing.hpp"
#include "device_fixture.hpp"
#include "ops/route_prefill/plan.hpp"
#include "ttiom/ops/route_prefill.hpp"

namespace {

using ttiom::ops::RoutePrefillConfig;
using ttiom::ops::detail::kRoutePrefillEligibilityBytes;
using ttiom::ops::detail::kRoutePrefillFp32TileBytes;
using ttiom::ops::detail::kRoutePrefillNumExperts;
using ttiom::ops::detail::kRoutePrefillNumLayers;
using ttiom::ops::detail::kRoutePrefillPicksBytes;
using ttiom::ops::detail::kRoutePrefillPicksWords;
using ttiom::ops::detail::kRoutePrefillSlotMapRowBytes;
using ttiom::ops::detail::kRoutePrefillTopK;
using ttiom::ops::detail::plan_route_prefill;
using ttiom::ops::detail::RoutePrefillDtype;
using ttiom::ops::detail::RoutePrefillLayout;
using ttiom::ops::detail::RoutePrefillMeta;
using ttiom::ops::detail::RoutePrefillPlan;
using ttiom::ops::detail::RoutePrefillTensorMeta;
using ttiom::ops::detail::validate_route_prefill_meta;

RoutePrefillMeta make_valid_meta(std::uint32_t rows = 2048U) {
    RoutePrefillMeta m;
    std::uint64_t next_addr = 0x100000ULL;
    auto alloc = [&](std::uint64_t bytes) -> std::uint64_t {
        const std::uint64_t addr = next_addr;
        next_addr += ((bytes + 4095ULL) / 4096ULL) * 4096ULL;
        return addr;
    };

    const std::uint32_t picks_len = kRoutePrefillTopK * rows;
    const std::uint32_t picks_bytes = picks_len * sizeof(std::uint32_t);

    m.probs = RoutePrefillTensorMeta{
        .dtype = RoutePrefillDtype::Float32,
        .layout = RoutePrefillLayout::Tile,
        .logical_shape = {1U, 1U, rows, kRoutePrefillNumExperts},
        .padded_shape = {1U, 1U, rows, kRoutePrefillNumExperts},
        .page_size = kRoutePrefillFp32TileBytes,
        .buf_size = static_cast<std::uint64_t>(rows) * kRoutePrefillNumExperts * 4ULL,
    };
    m.probs.buf_addr = alloc(m.probs.buf_size);

    m.live_rows = RoutePrefillTensorMeta{
        .dtype = RoutePrefillDtype::Uint32,
        .layout = RoutePrefillLayout::RowMajor,
        .logical_shape = {1U},
        .padded_shape = {1U},
        .page_size = 4U,
        .buf_size = 64ULL,
    };
    m.live_rows.buf_addr = alloc(m.live_rows.buf_size);

    m.slot_map = RoutePrefillTensorMeta{
        .dtype = RoutePrefillDtype::Uint16,
        .layout = RoutePrefillLayout::RowMajor,
        .logical_shape = {kRoutePrefillNumLayers, kRoutePrefillNumExperts},
        .padded_shape = {kRoutePrefillNumLayers, kRoutePrefillNumExperts},
        .page_size = kRoutePrefillSlotMapRowBytes,
        .buf_size = static_cast<std::uint64_t>(kRoutePrefillNumLayers) * kRoutePrefillSlotMapRowBytes,
    };
    m.slot_map.buf_addr = alloc(m.slot_map.buf_size);

    m.eligibility = RoutePrefillTensorMeta{
        .dtype = RoutePrefillDtype::Uint32,
        .layout = RoutePrefillLayout::RowMajor,
        .logical_shape = {kRoutePrefillNumLayers},
        .padded_shape = {kRoutePrefillNumLayers},
        .page_size = kRoutePrefillEligibilityBytes,
        .buf_size = 256ULL,
    };
    m.eligibility.buf_addr = alloc(m.eligibility.buf_size);

    m.slot_counts = RoutePrefillTensorMeta{
        .dtype = RoutePrefillDtype::Uint32,
        .layout = RoutePrefillLayout::RowMajor,
        .logical_shape = {1U, 1U, 1U, kRoutePrefillNumExperts},
        .padded_shape = {1U, 1U, 1U, kRoutePrefillNumExperts},
        .page_size = kRoutePrefillNumExperts * 4U,
        .buf_size = 1024ULL,
    };
    m.slot_counts.buf_addr = alloc(m.slot_counts.buf_size);

    m.slot_offsets = RoutePrefillTensorMeta{
        .dtype = RoutePrefillDtype::Uint32,
        .layout = RoutePrefillLayout::RowMajor,
        .logical_shape = {1U, 1U, 1U, kRoutePrefillNumExperts + 1U},
        .padded_shape = {1U, 1U, 1U, kRoutePrefillNumExperts + 1U},
        .page_size = (kRoutePrefillNumExperts + 1U) * 4U,
        .buf_size = 1088ULL,
    };
    m.slot_offsets.buf_addr = alloc(m.slot_offsets.buf_size);

    m.gather_rows = RoutePrefillTensorMeta{
        .dtype = RoutePrefillDtype::Uint32,
        .layout = RoutePrefillLayout::RowMajor,
        .logical_shape = {1U, 1U, 1U, picks_len},
        .padded_shape = {1U, 1U, 1U, picks_len},
        .page_size = picks_bytes,
        .buf_size = picks_bytes,
    };
    m.gather_rows.buf_addr = alloc(m.gather_rows.buf_size);

    m.gather_weights = RoutePrefillTensorMeta{
        .dtype = RoutePrefillDtype::Float32,
        .layout = RoutePrefillLayout::RowMajor,
        .logical_shape = {1U, 1U, 1U, picks_len},
        .padded_shape = {1U, 1U, 1U, picks_len},
        .page_size = picks_bytes,
        .buf_size = picks_bytes,
    };
    m.gather_weights.buf_addr = alloc(m.gather_weights.buf_size);

    m.target_planes = RoutePrefillTensorMeta{
        .dtype = RoutePrefillDtype::Uint32,
        .layout = RoutePrefillLayout::RowMajor,
        .logical_shape = {1U, 1U, 1U, picks_len},
        .padded_shape = {1U, 1U, 1U, picks_len},
        .page_size = picks_bytes,
        .buf_size = picks_bytes,
    };
    m.target_planes.buf_addr = alloc(m.target_planes.buf_size);

    m.picks_out = RoutePrefillTensorMeta{
        .dtype = RoutePrefillDtype::Uint32,
        .layout = RoutePrefillLayout::RowMajor,
        .logical_shape = {kRoutePrefillNumLayers, rows, kRoutePrefillPicksWords},
        .padded_shape = {kRoutePrefillNumLayers, rows, kRoutePrefillPicksWords},
        .page_size = kRoutePrefillPicksBytes,
        .buf_size = static_cast<std::uint64_t>(kRoutePrefillNumLayers) * rows * kRoutePrefillPicksBytes,
    };
    m.picks_out.buf_addr = alloc(m.picks_out.buf_size);

    return m;
}

void check_invalid_contains(const auto& fn, const std::string& needle) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument& ex) {
        threw = true;
        INFO("exception: " << ex.what());
        CHECK(std::string(ex.what()).find(needle) != std::string::npos);
    }
    CHECK(threw);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_route_prefill partitions tile rows and budgets L1") {
        constexpr std::uint64_t kBhL1 = 1400ULL << 10;

        // R = 64 -> 2 tile rows -> 2 cores, 1 tile row each.
        const RoutePrefillPlan p64 = plan_route_prefill(64U, 8U, 110U, kBhL1, 64U);
        CHECK(p64.rows == 64U);
        CHECK(p64.tile_rows == 2U);
        CHECK(p64.num_cores == 2U);
        REQUIRE(p64.core_tile_ranges.size() == 2U);
        CHECK(p64.core_tile_ranges[0] == std::pair<std::uint32_t, std::uint32_t>{0U, 1U});
        CHECK(p64.core_tile_ranges[1] == std::pair<std::uint32_t, std::uint32_t>{1U, 2U});
        CHECK(p64.total_l1_bytes == static_cast<std::uint64_t>(p64.cb_worker_bytes) + p64.cb_merge_bytes);
        CHECK(p64.total_l1_bytes <= kBhL1);

        // R = 2048 -> 64 tile rows -> 64 cores on 110-core grid, 1 tile row each.
        const RoutePrefillPlan p2k = plan_route_prefill(2048U, 8U, 110U, kBhL1, 64U);
        CHECK(p2k.num_cores == 64U);
        CHECK(p2k.core_tile_ranges.size() == 64U);
        CHECK(p2k.core_tile_ranges.front() == std::pair<std::uint32_t, std::uint32_t>{0U, 1U});
        CHECK(p2k.core_tile_ranges.back() == std::pair<std::uint32_t, std::uint32_t>{63U, 64U});
        CHECK(p2k.total_l1_bytes <= kBhL1);

        // R = 4096 -> 128 tile rows on 110-core grid -> 110 cores, balanced partition (18 get 2, 92 get 1).
        const RoutePrefillPlan p4k = plan_route_prefill(4096U, 8U, 110U, kBhL1, 64U);
        CHECK(p4k.num_cores == 110U);
        REQUIRE(p4k.core_tile_ranges.size() == 110U);
        std::uint32_t cursor = 0U;
        for (std::uint32_t c = 0U; c < 110U; ++c) {
            const auto [b, e] = p4k.core_tile_ranges[c];
            CHECK(b == cursor);
            const std::uint32_t want = (c < 18U) ? 2U : 1U;
            CHECK(e - b == want);
            cursor = e;
        }
        CHECK(cursor == 128U);
        CHECK(p4k.total_l1_bytes <= kBhL1);

        // R = 8192 fits in Blackhole 1.4 MiB L1.
        const RoutePrefillPlan p8k = plan_route_prefill(8192U, 8U, 110U, kBhL1, 64U);
        CHECK(p8k.num_cores == 110U);
        CHECK(p8k.total_l1_bytes <= kBhL1);
    }

    TEST_CASE("plan_route_prefill rejects bad R, k, grid_cores, align, and L1 overflow") {
        constexpr std::uint64_t kBhL1 = 1400ULL << 10;

        check_invalid_contains([&] { (void)plan_route_prefill(0U, 8U, 110U, kBhL1); }, "R");
        check_invalid_contains([&] { (void)plan_route_prefill(32U, 8U, 110U, kBhL1); }, "R");
        check_invalid_contains([&] { (void)plan_route_prefill(48U, 8U, 110U, kBhL1); }, "R");
        check_invalid_contains([&] { (void)plan_route_prefill(65U, 8U, 110U, kBhL1); }, "R");
        check_invalid_contains([&] { (void)plan_route_prefill(2048U, 4U, 110U, kBhL1); }, "k");
        check_invalid_contains([&] { (void)plan_route_prefill(2048U, 0U, 110U, kBhL1); }, "k");
        check_invalid_contains([&] { (void)plan_route_prefill(2048U, 8U, 0U, kBhL1); }, "grid");
        check_invalid_contains([&] { (void)plan_route_prefill(2048U, 8U, 110U, kBhL1, 0U); }, "align");
        check_invalid_contains([&] { (void)plan_route_prefill(2048U, 8U, 110U, kBhL1, 48U); }, "align");
        check_invalid_contains([&] { (void)plan_route_prefill(2048U, 8U, 110U, 64ULL << 10); }, "L1");
        // 32-bit overflow in rows * 48, k * rows * 4, or 2 * align must not bypass L1 / u32 checks.
        check_invalid_contains([&] { (void)plan_route_prefill(0x10000000U, 8U, 110U, kBhL1); }, "L1");
        check_invalid_contains([&] { (void)plan_route_prefill(0x10000000U, 8U, 110U, UINT64_MAX); }, "L1");
        check_invalid_contains([&] { (void)plan_route_prefill(2048U, 8U, 110U, UINT64_MAX, 1U << 31); }, "L1");
    }

    TEST_CASE("validate_route_prefill_meta accepts valid metadata and rejects invalid inputs") {
        const RoutePrefillMeta valid = make_valid_meta(2048U);
        CHECK(validate_route_prefill_meta(valid, RoutePrefillConfig{.layer = 0U, .k = 8U}) == 2048U);
        CHECK(validate_route_prefill_meta(valid, RoutePrefillConfig{.layer = 40U, .k = 8U}) == 2048U);

        // Bad config fields.
        check_invalid_contains(
            [&] { (void)validate_route_prefill_meta(valid, RoutePrefillConfig{.layer = 41U, .k = 8U}); }, "layer");
        check_invalid_contains(
            [&] { (void)validate_route_prefill_meta(valid, RoutePrefillConfig{.layer = 0U, .k = 4U}); }, "k");

        // Bad R (<= 32 or non-multiple of 32).
        for (std::uint32_t bad_r : {0U, 32U, 48U, 100U}) {
            RoutePrefillMeta m = make_valid_meta(bad_r);
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "probs");
        }
        // Overflowing R (k * R * 4 > UINT32_MAX) must be rejected before 32-bit page-size arithmetic wraps.
        {
            RoutePrefillMeta m = make_valid_meta(0x10000000U);
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "probs");
        }

        // Device / DRAM / Interleaved checks.
        {
            RoutePrefillMeta m = valid;
            m.probs.is_device = false;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "probs");
        }
        {
            RoutePrefillMeta m = valid;
            m.live_rows.same_device = false;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "live_rows");
        }
        {
            RoutePrefillMeta m = valid;
            m.slot_counts.is_dram = false;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "slot_counts");
        }
        {
            RoutePrefillMeta m = valid;
            m.gather_rows.is_interleaved = false;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "gather_rows");
        }

        // Dtype / layout / tile / shape mismatches across tensors.
        {
            RoutePrefillMeta m = valid;
            m.probs.dtype = RoutePrefillDtype::Other;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "probs");
        }
        {
            RoutePrefillMeta m = valid;
            m.probs.layout = RoutePrefillLayout::RowMajor;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "probs");
        }
        {
            RoutePrefillMeta m = valid;
            m.probs.face_h = 8U;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "probs");
        }
        {
            RoutePrefillMeta m = valid;
            m.probs.logical_shape = {1U, 1U, 2048U, 128U};
            m.probs.padded_shape = m.probs.logical_shape;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "probs");
        }
        {
            RoutePrefillMeta m = valid;
            m.live_rows.logical_shape = {2U};
            m.live_rows.padded_shape = {2U};
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "live_rows");
        }
        {
            RoutePrefillMeta m = valid;
            m.slot_map.dtype = RoutePrefillDtype::Uint32;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "slot_map");
        }
        {
            RoutePrefillMeta m = valid;
            m.eligibility.logical_shape = {40U};
            m.eligibility.padded_shape = {40U};
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "eligibility");
        }
        {
            RoutePrefillMeta m = valid;
            m.slot_counts.logical_shape = {1U, 1U, 1U, 128U};
            m.slot_counts.padded_shape = m.slot_counts.logical_shape;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "slot_counts");
        }
        {
            RoutePrefillMeta m = valid;
            m.slot_offsets.logical_shape = {1U, 1U, 1U, 256U};
            m.slot_offsets.padded_shape = m.slot_offsets.logical_shape;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "slot_offsets");
        }
        {
            RoutePrefillMeta m = valid;
            m.gather_rows.logical_shape = {1U, 1U, 1U, 4096U};
            m.gather_rows.padded_shape = m.gather_rows.logical_shape;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "gather_rows");
        }
        {
            RoutePrefillMeta m = valid;
            m.gather_weights.dtype = RoutePrefillDtype::Uint32;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "gather_weights");
        }
        {
            RoutePrefillMeta m = valid;
            m.target_planes.layout = RoutePrefillLayout::Tile;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "target_planes");
        }
        {
            RoutePrefillMeta m = valid;
            m.picks_out.logical_shape = {41U, 1024U, 16U};
            m.picks_out.padded_shape = m.picks_out.logical_shape;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "picks_out");
        }

        // Output-vs-input and output-vs-output buffer aliasing / overlap.
        {
            RoutePrefillMeta m = valid;
            m.gather_rows.buf_addr = m.probs.buf_addr + 64ULL;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "gather_rows");
        }
        {
            RoutePrefillMeta m = valid;
            m.target_planes.buf_addr = m.gather_rows.buf_addr;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "target_planes");
        }
        {
            RoutePrefillMeta m = valid;
            m.picks_out.buf_addr = m.slot_map.buf_addr;
            check_invalid_contains([&] { (void)validate_route_prefill_meta(m, {}); }, "picks_out");
        }
    }
}

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttiom::ops::route_prefill;
using ttiom::ops::RoutePrefillTables;
using ttiom::test::dense::device;
using ttnn::DataType;
using ttnn::Layout;

const MemoryConfig kDram{};
const MemoryConfig kL1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

TensorSpec make_spec(
    DataType dtype,
    const std::vector<std::uint32_t>& shape,
    Layout layout = Layout::ROW_MAJOR,
    const MemoryConfig& memory = kDram) {
    return TensorSpec(ttnn::Shape(shape), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), memory));
}

ttnn::Tensor make_device_tensor(
    DataType dtype,
    const std::vector<std::uint32_t>& shape,
    Layout layout = Layout::ROW_MAJOR,
    const MemoryConfig& memory = kDram) {
    return ttnn::create_device_tensor(make_spec(dtype, shape, layout, memory), &device());
}

RoutePrefillTables make_tables(std::uint32_t rows, std::uint32_t sentinel_u32 = 0xCAFEBABEU) {
    const std::uint32_t picks_len = kRoutePrefillTopK * rows;
    const float sentinel_f32 = std::bit_cast<float>(sentinel_u32);
    return RoutePrefillTables{
        .slot_counts = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>(kRoutePrefillNumExperts, sentinel_u32),
            make_spec(DataType::UINT32, {1U, 1U, 1U, kRoutePrefillNumExperts}),
            &device()),
        .slot_offsets = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>(kRoutePrefillNumExperts + 1U, sentinel_u32),
            make_spec(DataType::UINT32, {1U, 1U, 1U, kRoutePrefillNumExperts + 1U}),
            &device()),
        .gather_rows = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>(picks_len, sentinel_u32),
            make_spec(DataType::UINT32, {1U, 1U, 1U, picks_len}),
            &device()),
        .gather_weights = ttnn::Tensor::from_vector(
            std::vector<float>(picks_len, sentinel_f32),
            make_spec(DataType::FLOAT32, {1U, 1U, 1U, picks_len}),
            &device()),
        .target_planes = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>(picks_len, sentinel_u32),
            make_spec(DataType::UINT32, {1U, 1U, 1U, picks_len}),
            &device()),
        .picks_out = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>(kRoutePrefillNumLayers * rows * kRoutePrefillPicksWords, sentinel_u32),
            make_spec(DataType::UINT32, {kRoutePrefillNumLayers, rows, kRoutePrefillPicksWords}),
            &device()),
    };
}

struct HostRefTables {
    std::vector<std::uint32_t> slot_counts;
    std::vector<std::uint32_t> slot_offsets;
    std::vector<std::uint32_t> gather_rows;
    std::vector<std::uint32_t> gather_weight_bits;
    std::vector<std::uint32_t> target_planes;
    std::vector<std::uint32_t> picks_out_layer;
};

HostRefTables reference_route_prefill(
    const std::vector<float>& probs_rm,
    std::uint32_t rows,
    std::uint32_t m_live,
    const std::vector<std::uint16_t>& slot_map_all,
    std::uint32_t layer) {
    // Canonicalize -0.0f -> +0.0f before calling route_rows (matching route_topk and device kernel).
    std::vector<float> clean(static_cast<std::size_t>(m_live) * kRoutePrefillNumExperts);
    for (std::size_t i = 0; i < clean.size(); ++i) {
        const float v = probs_rm[i];
        clean[i] = (std::bit_cast<std::uint32_t>(v) == 0x80000000U) ? 0.0F : v;
    }
    const std::vector<float> zero_bias(kRoutePrefillNumExperts, 0.0F);
    const ttiom::dense::RouterParams params{.k = static_cast<int>(kRoutePrefillTopK), .route_scale = 1.0F};
    std::vector<std::int32_t> picks(static_cast<std::size_t>(m_live) * kRoutePrefillTopK);
    std::vector<float> weights(static_cast<std::size_t>(m_live) * kRoutePrefillTopK);
    ttiom::dense::route_rows(clean, static_cast<int>(m_live), zero_bias, params, picks, weights);

    HostRefTables ref;
    ref.slot_counts.assign(kRoutePrefillNumExperts, 0U);
    ref.slot_offsets.assign(kRoutePrefillNumExperts + 1U, 0U);
    ref.picks_out_layer.assign(static_cast<std::size_t>(m_live) * kRoutePrefillPicksWords, 0U);

    struct RowPick {
        std::uint16_t slot;
        std::uint32_t w_bits;
    };
    std::vector<std::array<RowPick, kRoutePrefillTopK>> sorted_rows(m_live);
    const std::uint16_t* smap = slot_map_all.data() + static_cast<std::size_t>(layer) * kRoutePrefillNumExperts;

    for (std::uint32_t r = 0U; r < m_live; ++r) {
        std::uint32_t* p_out = ref.picks_out_layer.data() + static_cast<std::size_t>(r) * kRoutePrefillPicksWords;
        std::array<std::uint16_t, kRoutePrefillTopK> ids{};
        std::array<std::uint16_t, kRoutePrefillTopK> slots{};
        std::array<std::uint32_t, kRoutePrefillTopK> wb{};
        for (std::uint32_t j = 0U; j < kRoutePrefillTopK; ++j) {
            ids[j] = static_cast<std::uint16_t>(picks[r * kRoutePrefillTopK + j]);
            slots[j] = smap[ids[j]];
            wb[j] = std::bit_cast<std::uint32_t>(weights[r * kRoutePrefillTopK + j]);
            sorted_rows[r][j] = RowPick{.slot = slots[j], .w_bits = wb[j]};
        }
        for (std::uint32_t j = 0U; j < 4U; ++j) {
            p_out[j] = static_cast<std::uint32_t>(ids[2U * j]) | (static_cast<std::uint32_t>(ids[2U * j + 1U]) << 16U);
            p_out[4U + j] =
                static_cast<std::uint32_t>(slots[2U * j]) | (static_cast<std::uint32_t>(slots[2U * j + 1U]) << 16U);
        }
        for (std::uint32_t j = 0U; j < kRoutePrefillTopK; ++j) {
            p_out[8U + j] = wb[j];
        }
        std::stable_sort(sorted_rows[r].begin(), sorted_rows[r].end(), [](const RowPick& a, const RowPick& b) {
            return a.slot < b.slot;
        });
        for (std::uint32_t q = 0U; q < kRoutePrefillTopK; ++q) {
            ++ref.slot_counts[sorted_rows[r][q].slot];
        }
    }

    std::uint32_t running = 0U;
    for (std::uint32_t s = 0U; s < kRoutePrefillNumExperts; ++s) {
        ref.slot_offsets[s] = running;
        running += ref.slot_counts[s];
    }
    ref.slot_offsets[kRoutePrefillNumExperts] = running;

    ref.gather_rows.resize(running);
    ref.gather_weight_bits.resize(running);
    ref.target_planes.resize(running);
    std::vector<std::uint32_t> cursor(ref.slot_offsets.begin(), ref.slot_offsets.begin() + kRoutePrefillNumExperts);
    for (std::uint32_t r = 0U; r < m_live; ++r) {
        for (std::uint32_t q = 0U; q < kRoutePrefillTopK; ++q) {
            const std::uint32_t s = sorted_rows[r][q].slot;
            const std::uint32_t pos = cursor[s]++;
            ref.gather_rows[pos] = r;
            ref.gather_weight_bits[pos] = sorted_rows[r][q].w_bits;
            ref.target_planes[pos] = q * rows + r;
        }
    }
    return ref;
}

std::vector<std::uint16_t> make_permuted_slot_map(std::uint32_t seed) {
    std::vector<std::uint16_t> smap(kRoutePrefillNumLayers * kRoutePrefillNumExperts);
    std::mt19937 rng(seed);
    for (std::uint32_t l = 0U; l < kRoutePrefillNumLayers; ++l) {
        auto* row = smap.data() + static_cast<std::size_t>(l) * kRoutePrefillNumExperts;
        std::iota(row, row + kRoutePrefillNumExperts, std::uint16_t{0});
        if (l < 40U) {
            std::shuffle(row, row + kRoutePrefillNumExperts, rng);
        }
    }
    return smap;
}

std::vector<float> make_random_probs(std::uint32_t rows, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> out(static_cast<std::size_t>(rows) * kRoutePrefillNumExperts);
    for (float& v : out) {
        v = dist(rng);
    }
    return out;
}

void run_and_verify_exact(
    const std::vector<float>& probs_rm,
    std::uint32_t rows,
    std::uint32_t m_live,
    const std::vector<std::uint16_t>& slot_map_all,
    std::uint32_t layer,
    const char* label) {
    INFO("case: " << label << " R=" << rows << " M_live=" << m_live << " layer=" << layer);
    const ttnn::Tensor probs = ttnn::Tensor::from_vector(
        probs_rm, make_spec(DataType::FLOAT32, {1U, 1U, rows, kRoutePrefillNumExperts}, Layout::TILE), &device());
    const ttnn::Tensor live_rows =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{m_live}, make_spec(DataType::UINT32, {1U}), &device());
    const ttnn::Tensor slot_map = ttnn::Tensor::from_vector(
        slot_map_all, make_spec(DataType::UINT16, {kRoutePrefillNumLayers, kRoutePrefillNumExperts}), &device());
    const ttnn::Tensor eligibility = ttnn::Tensor::from_vector(
        std::vector<std::uint32_t>(kRoutePrefillNumLayers, 1U),
        make_spec(DataType::UINT32, {kRoutePrefillNumLayers}),
        &device());
    const RoutePrefillTables tables = make_tables(rows);

    route_prefill(probs, live_rows, slot_map, eligibility, tables, RoutePrefillConfig{.layer = layer, .k = 8U});

    const HostRefTables ref = reference_route_prefill(probs_rm, rows, m_live, slot_map_all, layer);
    const auto got_sc = tables.slot_counts.to_vector<std::uint32_t>();
    const auto got_so = tables.slot_offsets.to_vector<std::uint32_t>();
    const auto got_gr = tables.gather_rows.to_vector<std::uint32_t>();
    const auto got_gw = tables.gather_weights.to_vector<float>();
    const auto got_tp = tables.target_planes.to_vector<std::uint32_t>();
    const auto got_picks = tables.picks_out.to_vector<std::uint32_t>();

    CHECK(got_sc == ref.slot_counts);
    CHECK(got_so == ref.slot_offsets);
    REQUIRE(got_so[kRoutePrefillNumExperts] == kRoutePrefillTopK * m_live);

    const std::size_t total = static_cast<std::size_t>(kRoutePrefillTopK) * m_live;
    for (std::size_t i = 0; i < total; ++i) {
        if (got_gr[i] != ref.gather_rows[i]) {
            INFO("gather_rows mismatch at i=" << i);
            CHECK(got_gr[i] == ref.gather_rows[i]);
            break;
        }
        const std::uint32_t gw_bits = std::bit_cast<std::uint32_t>(got_gw[i]);
        if (gw_bits != ref.gather_weight_bits[i]) {
            INFO("gather_weights mismatch at i=" << i);
            CHECK(gw_bits == ref.gather_weight_bits[i]);
            break;
        }
        if (got_tp[i] != ref.target_planes[i]) {
            INFO("target_planes mismatch at i=" << i);
            CHECK(got_tp[i] == ref.target_planes[i]);
            break;
        }
    }

    // Verify strictly ascending row order within each slot.
    for (std::uint32_t s = 0U; s < kRoutePrefillNumExperts; ++s) {
        const std::uint32_t lo = got_so[s];
        const std::uint32_t hi = got_so[s + 1U];
        for (std::uint32_t idx = lo + 1U; idx < hi; ++idx) {
            CHECK(got_gr[idx] > got_gr[idx - 1U]);
        }
    }

    // Verify picks_out for [layer, 0..m_live, 0..15] bitwise.
    const std::size_t layer_off = static_cast<std::size_t>(layer) * rows * kRoutePrefillPicksWords;
    for (std::size_t i = 0; i < ref.picks_out_layer.size(); ++i) {
        if (got_picks[layer_off + i] != ref.picks_out_layer[i]) {
            INFO("picks_out mismatch at word=" << i);
            CHECK(got_picks[layer_off + i] == ref.picks_out_layer[i]);
            break;
        }
    }
}

ttnn::Tensor make_buffer_view(const ttnn::Tensor& base, const TensorSpec& view_spec, std::uint64_t offset) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    auto config = std::get<tt::tt_metal::distributed::ReplicatedBufferConfig>(buffer.global_config());
    config.size = view_spec.compute_packed_buffer_size_bytes();
    auto local = buffer.device_local_config();
    local.page_size = view_spec.compute_page_size_bytes();
    auto part =
        tt::tt_metal::distributed::MeshBuffer::create(config, local, buffer.device(), buffer.address() + offset);
    return ttnn::Tensor(ttnn::DeviceStorage(
        base.device_storage(),
        tt::tt_metal::mesh_tensor_from_buffer_with_topology(std::move(*part), view_spec, base.tensor_topology())));
}

void check_tables_equal_sentinel(const RoutePrefillTables& tables, std::uint32_t sentinel_u32) {
    const auto sc = tables.slot_counts.to_vector<std::uint32_t>();
    const auto so = tables.slot_offsets.to_vector<std::uint32_t>();
    const auto gr = tables.gather_rows.to_vector<std::uint32_t>();
    const auto gw = tables.gather_weights.to_vector<float>();
    const auto tp = tables.target_planes.to_vector<std::uint32_t>();
    const auto pk = tables.picks_out.to_vector<std::uint32_t>();

    CHECK(std::all_of(sc.begin(), sc.end(), [&](std::uint32_t v) { return v == sentinel_u32; }));
    CHECK(std::all_of(so.begin(), so.end(), [&](std::uint32_t v) { return v == sentinel_u32; }));
    CHECK(std::all_of(gr.begin(), gr.end(), [&](std::uint32_t v) { return v == sentinel_u32; }));
    CHECK(std::all_of(gw.begin(), gw.end(), [&](float v) { return std::bit_cast<std::uint32_t>(v) == sentinel_u32; }));
    CHECK(std::all_of(tp.begin(), tp.end(), [&](std::uint32_t v) { return v == sentinel_u32; }));
    CHECK(std::all_of(pk.begin(), pk.end(), [&](std::uint32_t v) { return v == sentinel_u32; }));
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("smoke: R=64 full and partial M_live=37 match host reference bit-for-bit") {
        const auto smap = make_permuted_slot_map(42U);
        const auto probs = make_random_probs(64U, 1001U);
        run_and_verify_exact(probs, 64U, 64U, smap, 0U, "smoke_full_64");
        run_and_verify_exact(probs, 64U, 37U, smap, 7U, "smoke_partial_37");
    }

    TEST_CASE("device_validation: invalid device tensors and aliased buffer views throw std::invalid_argument") {
        constexpr std::uint32_t kR = 64U;
        constexpr std::uint32_t kSentinel = 0xDEADBEEFU;
        const ttnn::Tensor probs = make_device_tensor(DataType::FLOAT32, {1U, 1U, kR, 256U}, Layout::TILE);
        const ttnn::Tensor live_rows =
            ttnn::Tensor::from_vector(std::vector<std::uint32_t>{kR}, make_spec(DataType::UINT32, {1U}), &device());
        const ttnn::Tensor slot_map = make_device_tensor(DataType::UINT16, {41U, 256U});
        const ttnn::Tensor eligibility = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>(41U, 1U), make_spec(DataType::UINT32, {41U}), &device());
        const RoutePrefillTables tables = make_tables(kR, kSentinel);

        // Bad cfg.
        CHECK_THROWS_AS(
            route_prefill(probs, live_rows, slot_map, eligibility, tables, RoutePrefillConfig{.layer = 41U}),
            std::invalid_argument);
        CHECK_THROWS_AS(
            route_prefill(probs, live_rows, slot_map, eligibility, tables, RoutePrefillConfig{.k = 4U}),
            std::invalid_argument);

        // R == 32 rejected (belongs to route_topk).
        const ttnn::Tensor probs_32 = make_device_tensor(DataType::FLOAT32, {1U, 1U, 32U, 256U}, Layout::TILE);
        CHECK_THROWS_AS(route_prefill(probs_32, live_rows, slot_map, eligibility, tables), std::invalid_argument);

        // Host tensor rejected.
        const ttnn::Tensor host_probs = ttnn::Tensor::from_vector(
            std::vector<float>(kR * 256U, 0.0F), make_spec(DataType::FLOAT32, {1U, 1U, kR, 256U}, Layout::TILE));
        CHECK_THROWS_AS(route_prefill(host_probs, live_rows, slot_map, eligibility, tables), std::invalid_argument);

        // L1 tensor rejected.
        const ttnn::Tensor probs_l1 = make_device_tensor(DataType::FLOAT32, {1U, 1U, kR, 256U}, Layout::TILE, kL1);
        CHECK_THROWS_AS(route_prefill(probs_l1, live_rows, slot_map, eligibility, tables), std::invalid_argument);

        // Wrong dtype / layout / shape.
        CHECK_THROWS_AS(
            route_prefill(
                make_device_tensor(DataType::BFLOAT16, {1U, 1U, kR, 256U}, Layout::TILE),
                live_rows,
                slot_map,
                eligibility,
                tables),
            std::invalid_argument);
        CHECK_THROWS_AS(
            route_prefill(
                make_device_tensor(DataType::FLOAT32, {1U, 1U, kR, 256U}, Layout::ROW_MAJOR),
                live_rows,
                slot_map,
                eligibility,
                tables),
            std::invalid_argument);

        // Output aliasing output (gather_rows == target_planes).
        {
            RoutePrefillTables aliased = tables;
            aliased.target_planes = tables.gather_rows;
            CHECK_THROWS_AS(route_prefill(probs, live_rows, slot_map, eligibility, aliased), std::invalid_argument);
        }

        // Output buffer-view overlapping input (slot_counts inside probs buffer).
        {
            RoutePrefillTables aliased = tables;
            aliased.slot_counts =
                make_buffer_view(probs, make_spec(DataType::UINT32, {1U, 1U, 1U, 256U}), /*offset=*/0U);
            CHECK_THROWS_AS(route_prefill(probs, live_rows, slot_map, eligibility, aliased), std::invalid_argument);
        }

        // Rejected calls must not have modified output sentinels.
        check_tables_equal_sentinel(tables, kSentinel);
    }

    TEST_CASE("exactness: ties, -0.0f, uniform, near-zero, multi-layer, R in {64, 128, 2048, 4096}") {
        const auto smap = make_permuted_slot_map(20261229U);

        // 1. Crafted edge cases at R = 64.
        {
            std::vector<float> crafted = make_random_probs(64U, 777U);
            auto row = [&](std::uint32_t r) { return crafted.data() + static_cast<std::size_t>(r) * 256U; };

            // Row 0: all equal uniform (0.00390625f) -> must pick experts 0..7 in ascending order.
            std::fill(row(0U), row(0U) + 256U, 1.0F / 256.0F);
            // Row 1: all +0.0f -> zero-sum handling, must pick experts 0..7 with +0.0f weights.
            std::fill(row(1U), row(1U) + 256U, 0.0F);
            // Row 2: all -0.0f -> canonicalized to +0.0f, picks experts 0..7.
            std::fill(row(2U), row(2U) + 256U, -0.0F);
            // Row 3: -0.0f mixed with tiny positive subnormals and exact ties at high indices.
            std::fill(row(3U), row(3U) + 256U, -0.0F);
            row(3U)[15] = 1.0e-38F;
            row(3U)[16] = 1.0e-38F;
            row(3U)[31] = 1.0e-38F;
            row(3U)[32] = 1.0e-38F;
            row(3U)[255] = 1.0e-38F;
            // Row 16 (first NCRISC row): exact ties spanning the top-8 boundary (12 experts at 0.25f).
            std::fill(row(16U), row(16U) + 256U, 0.01F);
            for (std::uint32_t e : {3U, 15U, 16U, 31U, 32U, 63U, 64U, 127U, 128U, 200U, 240U, 255U}) {
                row(16U)[e] = 0.25F;
            }
            // Row 31 (last NCRISC row of tile-row 0): negative synthetic values + ties.
            for (std::uint32_t e = 0U; e < 256U; ++e) {
                row(31U)[e] = -1.0F - static_cast<float>(e % 7U) * 0.125F;
            }
            // Row 33 (core 1): near-zero values around 1e-22f where sum + 1e-20f matters.
            for (std::uint32_t e = 0U; e < 256U; ++e) {
                row(33U)[e] = static_cast<float>((e * 37U) % 256U) * 1.0e-22F;
            }

            run_and_verify_exact(crafted, 64U, 64U, smap, 0U, "crafted_64_full");
            run_and_verify_exact(crafted, 64U, 1U, smap, 19U, "crafted_64_mlive1");
        }

        // 2. R = 128: full and partial M_live = 37 across Backbone (layer 19) and Drafter (layer 40).
        {
            const auto probs128 = make_random_probs(128U, 1280U);
            run_and_verify_exact(probs128, 128U, 128U, smap, 19U, "r128_full_l19");
            run_and_verify_exact(probs128, 128U, 37U, smap, 40U, "r128_partial37_l40");
        }

        // 3. R = 2048: full and partial M_live = 1025 across layers 39 and 0.
        {
            const auto probs2k = make_random_probs(2048U, 20480U);
            run_and_verify_exact(probs2k, 2048U, 2048U, smap, 39U, "r2048_full_l39");
            run_and_verify_exact(probs2k, 2048U, 1025U, smap, 0U, "r2048_partial1025_l0");
        }

        // 4. R = 4096: full and partial M_live = 1025 across layers 19 and 40 (multi-tile-row per core).
        {
            const auto probs4k = make_random_probs(4096U, 40960U);
            run_and_verify_exact(probs4k, 4096U, 4096U, smap, 19U, "r4096_full_l19");
            run_and_verify_exact(probs4k, 4096U, 1025U, smap, 40U, "r4096_partial1025_l40");
        }
    }

    TEST_CASE("eligibility_gate: eligibility[layer]==0 and invalid live_rows leave outputs untouched") {
        constexpr std::uint32_t kSentinel = 0xA5A55A5AU;
        const auto smap = make_permuted_slot_map(99U);

        for (std::uint32_t rows : {64U, 2048U}) {
            const auto probs_rm = make_random_probs(rows, 500U + rows);
            const ttnn::Tensor probs = ttnn::Tensor::from_vector(
                probs_rm, make_spec(DataType::FLOAT32, {1U, 1U, rows, 256U}, Layout::TILE), &device());
            const ttnn::Tensor live_rows = ttnn::Tensor::from_vector(
                std::vector<std::uint32_t>{rows}, make_spec(DataType::UINT32, {1U}), &device());
            const ttnn::Tensor slot_map =
                ttnn::Tensor::from_vector(smap, make_spec(DataType::UINT16, {41U, 256U}), &device());
            std::vector<std::uint32_t> elig_vec(41U, 1U);
            elig_vec[0] = 0U;
            elig_vec[39] = 0U;
            const ttnn::Tensor eligibility =
                ttnn::Tensor::from_vector(elig_vec, make_spec(DataType::UINT32, {41U}), &device());

            const RoutePrefillTables tables = make_tables(rows, kSentinel);
            route_prefill(probs, live_rows, slot_map, eligibility, tables, RoutePrefillConfig{.layer = 0U});
            route_prefill(probs, live_rows, slot_map, eligibility, tables, RoutePrefillConfig{.layer = 39U});
            check_tables_equal_sentinel(tables, kSentinel);

            // Runtime live_rows == 0 and live_rows > R also no-op cleanly.
            const ttnn::Tensor live_zero =
                ttnn::Tensor::from_vector(std::vector<std::uint32_t>{0U}, make_spec(DataType::UINT32, {1U}), &device());
            const ttnn::Tensor live_over = ttnn::Tensor::from_vector(
                std::vector<std::uint32_t>{rows + 1U}, make_spec(DataType::UINT32, {1U}), &device());
            route_prefill(probs, live_zero, slot_map, eligibility, tables, RoutePrefillConfig{.layer = 1U});
            route_prefill(probs, live_over, slot_map, eligibility, tables, RoutePrefillConfig{.layer = 1U});
            check_tables_equal_sentinel(tables, kSentinel);
        }
    }

    TEST_CASE("cache_zero_alloc_and_trace: 40-layer buffer-swapped cache reuse, zero alloc, and Metal trace") {
        constexpr std::uint32_t kR = 2048U;
        auto& mesh = device();
        const auto smap = make_permuted_slot_map(31415U);
        const auto probs_a_rm = make_random_probs(kR, 111U);
        const auto probs_b_rm = make_random_probs(kR, 222U);

        const ttnn::Tensor probs_a = ttnn::Tensor::from_vector(
            probs_a_rm, make_spec(DataType::FLOAT32, {1U, 1U, kR, 256U}, Layout::TILE), &mesh);
        const ttnn::Tensor probs_b = ttnn::Tensor::from_vector(
            probs_b_rm, make_spec(DataType::FLOAT32, {1U, 1U, kR, 256U}, Layout::TILE), &mesh);
        const ttnn::Tensor live_rows =
            ttnn::Tensor::from_vector(std::vector<std::uint32_t>{kR}, make_spec(DataType::UINT32, {1U}), &mesh);
        const ttnn::Tensor slot_map = ttnn::Tensor::from_vector(smap, make_spec(DataType::UINT16, {41U, 256U}), &mesh);
        const ttnn::Tensor eligibility =
            ttnn::Tensor::from_vector(std::vector<std::uint32_t>(41U, 1U), make_spec(DataType::UINT32, {41U}), &mesh);
        const RoutePrefillTables tables_a = make_tables(kR);
        const RoutePrefillTables tables_b = make_tables(kR);

        // Warm program cache once for R = 2048.
        route_prefill(probs_a, live_rows, slot_map, eligibility, tables_a, RoutePrefillConfig{.layer = 0U});
        tt::tt_metal::distributed::Finish(mesh.mesh_command_queue());

        const std::size_t cache_before = mesh.get_program_cache().num_entries();
        auto run_40_layers = [&] {
            for (std::uint32_t layer = 0U; layer < 40U; ++layer) {
                const bool odd = (layer & 1U) != 0U;
                route_prefill(
                    odd ? probs_b : probs_a,
                    live_rows,
                    slot_map,
                    eligibility,
                    odd ? tables_b : tables_a,
                    RoutePrefillConfig{.layer = layer});
            }
        };

        ttiom::test::dense::expect_no_allocation(mesh, run_40_layers);
        const auto peak = ttiom::test::dense::graph_peak(mesh, run_40_layers);
        CHECK(peak.buffer_allocations == 0);
        CHECK(mesh.get_program_cache().num_entries() == cache_before);

        // Metal trace capture & replay: replay 3 times and compare bit-for-bit against host reference.
        const RoutePrefillTables trace_tables = make_tables(kR);
        const auto trace = ttnn::operations::trace::begin_trace_capture(&mesh, ttnn::QueueId(0));
        route_prefill(probs_a, live_rows, slot_map, eligibility, trace_tables, RoutePrefillConfig{.layer = 19U});
        ttnn::operations::trace::end_trace_capture(&mesh, trace, ttnn::QueueId(0));

        for (int rep = 0; rep < 3; ++rep) {
            ttnn::operations::trace::execute_trace(&mesh, trace, ttnn::QueueId(0), /*blocking=*/true);
        }
        ttnn::operations::trace::release_trace(&mesh, trace);

        const HostRefTables ref = reference_route_prefill(probs_a_rm, kR, kR, smap, 19U);
        CHECK(trace_tables.slot_counts.to_vector<std::uint32_t>() == ref.slot_counts);
        CHECK(trace_tables.slot_offsets.to_vector<std::uint32_t>() == ref.slot_offsets);
        CHECK(trace_tables.gather_rows.to_vector<std::uint32_t>() == ref.gather_rows);
        CHECK(trace_tables.target_planes.to_vector<std::uint32_t>() == ref.target_planes);
        const auto got_gw = trace_tables.gather_weights.to_vector<float>();
        REQUIRE(got_gw.size() == ref.gather_weight_bits.size());
        for (std::size_t i = 0; i < got_gw.size(); ++i) {
            if (std::bit_cast<std::uint32_t>(got_gw[i]) != ref.gather_weight_bits[i]) {
                CHECK(std::bit_cast<std::uint32_t>(got_gw[i]) == ref.gather_weight_bits[i]);
                break;
            }
        }
    }
}

TEST_SUITE("long") {
    TEST_CASE("bench: R=2048 warm trace-replay median <= 0.50 ms/call") {
        constexpr std::uint32_t kR = 2048U;
        constexpr std::uint32_t kLayersPerReplay = 40U;
        constexpr int kWarmup = 2;
        constexpr int kIters = 7;

        auto& mesh = device();
        const auto smap = make_permuted_slot_map(2048U);
        const ttnn::Tensor probs = ttnn::Tensor::from_vector(
            make_random_probs(kR, 2048U), make_spec(DataType::FLOAT32, {1U, 1U, kR, 256U}, Layout::TILE), &mesh);
        const ttnn::Tensor live_rows =
            ttnn::Tensor::from_vector(std::vector<std::uint32_t>{kR}, make_spec(DataType::UINT32, {1U}), &mesh);
        const ttnn::Tensor slot_map = ttnn::Tensor::from_vector(smap, make_spec(DataType::UINT16, {41U, 256U}), &mesh);
        const ttnn::Tensor eligibility =
            ttnn::Tensor::from_vector(std::vector<std::uint32_t>(41U, 1U), make_spec(DataType::UINT32, {41U}), &mesh);
        const RoutePrefillTables tables = make_tables(kR);

        // Warm program cache.
        route_prefill(probs, live_rows, slot_map, eligibility, tables, RoutePrefillConfig{.layer = 0U});
        tt::tt_metal::distributed::Finish(mesh.mesh_command_queue());

        const auto trace = ttnn::operations::trace::begin_trace_capture(&mesh, ttnn::QueueId(0));
        for (std::uint32_t layer = 0U; layer < kLayersPerReplay; ++layer) {
            route_prefill(probs, live_rows, slot_map, eligibility, tables, RoutePrefillConfig{.layer = layer});
        }
        ttnn::operations::trace::end_trace_capture(&mesh, trace, ttnn::QueueId(0));

        for (int i = 0; i < kWarmup; ++i) {
            ttnn::operations::trace::execute_trace(&mesh, trace, ttnn::QueueId(0), /*blocking=*/true);
        }

        std::vector<double> per_call_ms;
        per_call_ms.reserve(kIters);
        for (int i = 0; i < kIters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ttnn::operations::trace::execute_trace(&mesh, trace, ttnn::QueueId(0), /*blocking=*/true);
            const auto t1 = std::chrono::steady_clock::now();
            const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            per_call_ms.push_back(total_ms / static_cast<double>(kLayersPerReplay));
        }
        ttnn::operations::trace::release_trace(&mesh, trace);

        std::sort(per_call_ms.begin(), per_call_ms.end());
        const double median_ms = per_call_ms[per_call_ms.size() / 2U];
        MESSAGE(
            "route_prefill R=2048 warm trace-replay median: " << median_ms << " ms/call (" << (median_ms * 40.0)
                                                              << " ms / 40 layers)");
        CHECK(median_ms <= 0.50);
    }
}
