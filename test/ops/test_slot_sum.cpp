// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::slot_sum on the device: input validation, bitwise accuracy against both an
// independent host FP32 ascending-order sum from +0.0f and the ttnn::add loop, program-cache
// reuse, zero dynamic allocation, and Metal trace capture/replay + size checks.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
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
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/storage.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "ttiom/ops/slot_sum.hpp"

using ttiom::ops::slot_sum;
using ttiom::test::dense::device;

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;
using ttnn::Layout;

const MemoryConfig kDram{};
const MemoryConfig kL1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

TensorSpec make_spec(
    DataType dtype,
    const std::vector<std::uint32_t>& shape,
    Layout layout = Layout::TILE,
    const MemoryConfig& memory = kDram) {
    return TensorSpec(ttnn::Shape(shape), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), memory));
}

ttnn::Tensor make_device_tensor(
    DataType dtype,
    const std::vector<std::uint32_t>& shape,
    Layout layout = Layout::TILE,
    const MemoryConfig& memory = kDram) {
    return ttnn::create_device_tensor(make_spec(dtype, shape, layout, memory), &device());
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

}  // namespace

TEST_CASE("validation: invalid inputs throw std::invalid_argument before device work") {
    const std::vector<float> sentinel(std::size_t{32} * 64, std::bit_cast<float>(0x4123'4567U));
    const ttnn::Tensor src = make_device_tensor(DataType::FLOAT32, {1, 4, 32, 64});
    const ttnn::Tensor out =
        ttnn::Tensor::from_vector(sentinel, make_spec(DataType::FLOAT32, {1, 1, 32, 64}), &device());

    // Host tensor (not on DEVICE).
    const ttnn::Tensor host_src = ttnn::Tensor::from_vector(
        std::vector<float>(std::size_t{32} * 64, 1.0F), make_spec(DataType::FLOAT32, {1, 1, 32, 64}));
    const ttnn::Tensor host_out = ttnn::Tensor::from_vector(sentinel, make_spec(DataType::FLOAT32, {1, 1, 32, 64}));
    CHECK_THROWS_AS(slot_sum(host_src, out), std::invalid_argument);
    CHECK_THROWS_AS(slot_sum(src, host_out), std::invalid_argument);

    // Wrong rank.
    const ttnn::Tensor src_rank3 = make_device_tensor(DataType::FLOAT32, {4, 32, 64});
    const ttnn::Tensor out_rank3 = make_device_tensor(DataType::FLOAT32, {1, 32, 64});
    CHECK_THROWS_AS(slot_sum(src_rank3, out), std::invalid_argument);
    CHECK_THROWS_AS(slot_sum(src, out_rank3), std::invalid_argument);

    // Shape mismatches, batch != 1, S == 0, non-tile-multiple R/W.
    const ttnn::Tensor src_b2 = make_device_tensor(DataType::FLOAT32, {2, 4, 32, 64});
    const ttnn::Tensor src_s0 = make_device_tensor(DataType::FLOAT32, {1, 0, 32, 64});
    const ttnn::Tensor src_r16 = make_device_tensor(DataType::FLOAT32, {1, 4, 16, 64});
    const ttnn::Tensor src_w48 = make_device_tensor(DataType::FLOAT32, {1, 4, 32, 48});
    const ttnn::Tensor out_s2 = make_device_tensor(DataType::FLOAT32, {1, 2, 32, 64});
    const ttnn::Tensor out_r64 = make_device_tensor(DataType::FLOAT32, {1, 1, 64, 64});
    const ttnn::Tensor out_w128 = make_device_tensor(DataType::FLOAT32, {1, 1, 32, 128});
    CHECK_THROWS_AS(slot_sum(src_b2, out), std::invalid_argument);
    CHECK_THROWS_AS(slot_sum(src_s0, out), std::invalid_argument);
    CHECK_THROWS_AS(slot_sum(src_r16, out), std::invalid_argument);
    CHECK_THROWS_AS(slot_sum(src_w48, out), std::invalid_argument);
    CHECK_THROWS_AS(slot_sum(src, out_s2), std::invalid_argument);
    CHECK_THROWS_AS(slot_sum(src, out_r64), std::invalid_argument);
    CHECK_THROWS_AS(slot_sum(src, out_w128), std::invalid_argument);

    // Non-FP32 dtype.
    const ttnn::Tensor src_bf16 = make_device_tensor(DataType::BFLOAT16, {1, 4, 32, 64});
    const ttnn::Tensor out_bf16 = make_device_tensor(DataType::BFLOAT16, {1, 1, 32, 64});
    CHECK_THROWS_AS(slot_sum(src_bf16, out), std::invalid_argument);
    CHECK_THROWS_AS(slot_sum(src, out_bf16), std::invalid_argument);

    // Non-TILE layout.
    const ttnn::Tensor src_rm = make_device_tensor(DataType::FLOAT32, {1, 4, 32, 64}, Layout::ROW_MAJOR);
    const ttnn::Tensor out_rm = make_device_tensor(DataType::FLOAT32, {1, 1, 32, 64}, Layout::ROW_MAJOR);
    CHECK_THROWS_AS(slot_sum(src_rm, out), std::invalid_argument);
    CHECK_THROWS_AS(slot_sum(src, out_rm), std::invalid_argument);

    // Non-DRAM (L1) and non-interleaved (sharded) memory configs.
    const ttnn::Tensor src_l1 = make_device_tensor(DataType::FLOAT32, {1, 4, 32, 64}, Layout::TILE, kL1);
    const ttnn::Tensor out_l1 = make_device_tensor(DataType::FLOAT32, {1, 1, 32, 64}, Layout::TILE, kL1);
    CHECK_THROWS_AS(slot_sum(src_l1, out), std::invalid_argument);
    CHECK_THROWS_AS(slot_sum(src, out_l1), std::invalid_argument);
    const MemoryConfig sharded(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        tt::tt_metal::ShardSpec(
            CoreRangeSet(CoreRange({0, 0}, {1, 0})), {32, 32}, tt::tt_metal::ShardOrientation::ROW_MAJOR));
    const ttnn::Tensor out_sharded = make_device_tensor(DataType::FLOAT32, {1, 1, 32, 64}, Layout::TILE, sharded);
    CHECK_THROWS_AS(slot_sum(src, out_sharded), std::invalid_argument);

    // Aliased buffers: same tensor, offset-0 view, and non-zero offset view inside src.
    const ttnn::Tensor src_s1 = make_device_tensor(DataType::FLOAT32, {1, 1, 32, 64});
    CHECK_THROWS_AS(slot_sum(src_s1, src_s1), std::invalid_argument);
    const ttnn::Tensor view_off0 = make_buffer_view(src, make_spec(DataType::FLOAT32, {1, 1, 32, 64}), 0);
    CHECK_THROWS_AS(slot_sum(src, view_off0), std::invalid_argument);
    // W = 384 (12 tiles) aligns with 12 DRAM banks on Blackhole; offset = 4096 B is slot 1 inside src_wide.
    const ttnn::Tensor src_wide = make_device_tensor(DataType::FLOAT32, {1, 4, 32, 384});
    const ttnn::Tensor view_off1 = make_buffer_view(src_wide, make_spec(DataType::FLOAT32, {1, 1, 32, 384}), 4096);
    CHECK_THROWS_AS(slot_sum(src_wide, view_off1), std::invalid_argument);

    // Empty and out-of-grid sub_core_grids.
    const CoreRangeSet empty_grid;
    CHECK_THROWS_AS(slot_sum(src, out, empty_grid), std::invalid_argument);
    const CoreCoord grid = device().compute_with_storage_grid_size();
    const CoreRangeSet oob_x(CoreRange({0, 0}, {grid.x, 0}));
    const CoreRangeSet oob_y(CoreRange({0, 0}, {0, grid.y}));
    CHECK_THROWS_AS(slot_sum(src, out, oob_x), std::invalid_argument);
    CHECK_THROWS_AS(slot_sum(src, out, oob_y), std::invalid_argument);

    // Confirm none of the rejected calls touched out on the device.
    const std::vector<float> got = out.to_vector<float>();
    REQUIRE(got.size() == sentinel.size());
    CHECK(std::memcmp(got.data(), sentinel.data(), sentinel.size() * sizeof(float)) == 0);
}

namespace {

struct SplitMix64 {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    // Full 23-bit mantissa FP32 in [-2, 2], exercising bits below TF32 precision.
    float next_fp32() {
        const std::uint32_t u = static_cast<std::uint32_t>(next());
        const float unit = static_cast<float>(u & 0x00FF'FFFFU) / static_cast<float>(1U << 23);  // [0, 2)
        return (u & 0x8000'0000U) != 0 ? -unit : unit;
    }
};

// Independent host FP32 ascending-order sum from +0.0f:
//   out[r, c] = (((+0.0f + src[0, r, c]) + src[1, r, c]) + ... + src[S-1, r, c]).
std::vector<float> host_slot_sum(const std::vector<float>& src, std::uint32_t S, std::uint32_t R, std::uint32_t W) {
    const std::size_t plane = std::size_t{R} * W;
    std::vector<float> out(plane, +0.0F);
    for (std::uint32_t s = 0; s < S; ++s) {
        const float* slot = src.data() + std::size_t{s} * plane;
        for (std::size_t i = 0; i < plane; ++i) {
            out[i] = out[i] + slot[i];
        }
    }
    return out;
}

// Reference ttnn::add loop matching HotExpertFfn::slot_sum:
//   ttnn::add(slot_0, +0.0f) then ttnn::add(out, slot_s) for s = 1 .. S - 1.
std::vector<float> ttnn_add_loop_slot_sum(
    const ttnn::Tensor& src,
    std::uint32_t S,
    std::uint32_t R,
    std::uint32_t W,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    const ttnn::Tensor out = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});
    const ttnn::Tensor slot_tmp = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});
    auto slice_slot = [&](std::uint32_t s) -> const ttnn::Tensor& {
        ttnn::slice(
            src,
            ttsl::SmallVector<std::uint32_t>{0, s, 0, 0},
            ttsl::SmallVector<std::uint32_t>{1, s + 1, R, W},
            ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1},
            std::nullopt,
            slot_tmp);
        return slot_tmp;
    };
    ttnn::add(slice_slot(0), 0.0F, std::nullopt, std::nullopt, out, {}, {}, {}, std::nullopt, sub_core_grids);
    for (std::uint32_t s = 1; s < S; ++s) {
        ttnn::add(out, slice_slot(s), std::nullopt, std::nullopt, out, {}, {}, {}, std::nullopt, sub_core_grids);
    }
    return out.to_vector<float>();
}

std::vector<float> make_random_slots(
    std::uint32_t S, std::uint32_t R, std::uint32_t W, std::uint32_t m_live, std::uint64_t seed) {
    SplitMix64 rng{seed};
    const std::size_t plane = std::size_t{R} * W;
    std::vector<float> data(std::size_t{S} * plane, 0.0F);
    for (std::uint32_t s = 0; s < S; ++s) {
        for (std::uint32_t r = 0; r < m_live; ++r) {
            float* row = data.data() + std::size_t{s} * plane + std::size_t{r} * W;
            for (std::uint32_t c = 0; c < W; ++c) {
                row[c] = rng.next_fp32();
            }
        }
    }
    return data;
}

void check_bitwise_equal(const std::vector<float>& got, const std::vector<float>& expected, const std::string& label) {
    REQUIRE(got.size() == expected.size());
    if (std::memcmp(got.data(), expected.data(), got.size() * sizeof(float)) == 0) {
        CHECK(true);
        return;
    }
    std::size_t diffs = 0;
    std::size_t first_idx = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(expected[i])) {
            if (diffs == 0) {
                first_idx = i;
            }
            ++diffs;
        }
    }
    FAIL_CHECK(
        label << ": " << diffs << " elements differ; first at index " << first_idx << " got=0x" << std::hex
              << std::bit_cast<std::uint32_t>(got[first_idx]) << " expected=0x"
              << std::bit_cast<std::uint32_t>(expected[first_idx]) << std::dec);
}

void verify_slot_sum(
    const std::vector<float>& host_src,
    std::uint32_t S,
    std::uint32_t R,
    std::uint32_t W,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::string& label,
    bool check_ttnn_loop = true) {
    const ttnn::Tensor src = ttnn::Tensor::from_vector(host_src, make_spec(DataType::FLOAT32, {1, S, R, W}), &device());
    // Pre-fill out with a non-zero sentinel pattern to prove every output element is overwritten.
    const std::vector<float> sentinel(std::size_t{R} * W, std::bit_cast<float>(0xDEADBEEFU));
    const ttnn::Tensor out = ttnn::Tensor::from_vector(sentinel, make_spec(DataType::FLOAT32, {1, 1, R, W}), &device());

    slot_sum(src, out, sub_core_grids);
    const std::vector<float> got = out.to_vector<float>();
    const std::vector<float> host_ref = host_slot_sum(host_src, S, R, W);
    check_bitwise_equal(got, host_ref, label + " vs host FP32");

    if (check_ttnn_loop) {
        const std::vector<float> loop_ref = ttnn_add_loop_slot_sum(src, S, R, W, sub_core_grids);
        check_bitwise_equal(got, loop_ref, label + " vs ttnn::add loop");
    }
}

}  // namespace

TEST_CASE("accuracy: Qwen4 width W=2048 across all S, M_live, and grid configs") {
    constexpr std::uint32_t R = 32;
    constexpr std::uint32_t W = 2048;
    const CoreRangeSet grid_8x4(CoreRange({0, 0}, {7, 3}));
    const std::uint32_t s_values[] = {1U, 3U, 8U, 16U, 32U, 64U, 128U, 256U};
    const std::uint32_t m_live_values[] = {1U, 4U, 16U, 32U};

    for (std::size_t idx = 0; idx < std::size(s_values); ++idx) {
        const std::uint32_t S = s_values[idx];
        const std::uint32_t m_live = m_live_values[idx % std::size(m_live_values)];
        const std::vector<float> host_src = make_random_slots(S, R, W, m_live, 0x1000ULL + S * 17ULL);
        // Full grid (sub_core_grids unset).
        verify_slot_sum(
            host_src,
            S,
            R,
            W,
            std::nullopt,
            "W=2048 full S=" + std::to_string(S) + " M_live=" + std::to_string(m_live),
            /*check_ttnn_loop=*/true);
        // 8x4 sub-grid.
        verify_slot_sum(
            host_src,
            S,
            R,
            W,
            grid_8x4,
            "W=2048 8x4 S=" + std::to_string(S) + " M_live=" + std::to_string(m_live),
            /*check_ttnn_loop=*/(S <= 32U || S == 256U));
    }
}

TEST_CASE("accuracy: unaligned-bank W=64, wide W=5120, multi-tile-row R=64, and non-origin multi-range grid") {
    const CoreRangeSet grid_8x4(CoreRange({0, 0}, {7, 3}));
    const CoreRangeSet multi_range(std::vector<CoreRange>{CoreRange({1, 1}, {2, 2}), CoreRange({4, 0}, {5, 1})});

    // Mini-shape W=64 (2 tiles, not a multiple of 12 DRAM banks), S=4.
    {
        const auto data = make_random_slots(4, 32, 64, 32, 0x2001ULL);
        verify_slot_sum(data, 4, 32, 64, std::nullopt, "W=64 S=4 full");
        verify_slot_sum(data, 4, 32, 64, grid_8x4, "W=64 S=4 8x4");
        verify_slot_sum(data, 4, 32, 64, multi_range, "W=64 S=4 multi-range");
    }

    // Wide W=5120 (160 tiles > 110 full-grid cores: tests uneven group1/group2 split), S=8.
    {
        const auto data = make_random_slots(8, 32, 5120, 32, 0x2002ULL);
        verify_slot_sum(data, 8, 32, 5120, std::nullopt, "W=5120 S=8 full");
        verify_slot_sum(data, 8, 32, 5120, grid_8x4, "W=5120 S=8 8x4");
    }

    // Multi-tile-row R=64, W=128 (8 tiles), S=5 on non-origin multi-range grid (8 cores).
    {
        const auto data = make_random_slots(5, 64, 128, 48, 0x2003ULL);
        verify_slot_sum(data, 5, 64, 128, multi_range, "R=64 W=128 S=5 multi-range");
    }
}

TEST_CASE("accuracy: strict ascending order (non-associative cancellation) and -0.0f canonicalization") {
    constexpr std::uint32_t R = 32;
    constexpr std::uint32_t W = 64;
    const std::size_t plane = std::size_t{R} * W;

    // 1. Cancellation order test (S = 3):
    //    Even cols: [1e20f, -1e20f, 1.0f] -> (((+0 + 1e20) + -1e20) + 1.0) = 1.0f (reverse order gives 0.0f).
    //    Odd cols:  [1.0f, 1e20f, -1e20f] -> (((+0 + 1.0) + 1e20) + -1e20) = 0.0f (reverse order gives 1.0f).
    {
        std::vector<float> data(3 * plane, 0.0F);
        for (std::size_t i = 0; i < plane; ++i) {
            if ((i & 1U) == 0U) {
                data[0 * plane + i] = 1.0e20F;
                data[1 * plane + i] = -1.0e20F;
                data[2 * plane + i] = 1.0F;
            } else {
                data[0 * plane + i] = 1.0F;
                data[1 * plane + i] = 1.0e20F;
                data[2 * plane + i] = -1.0e20F;
            }
        }
        verify_slot_sum(data, 3, R, W, std::nullopt, "cancellation S=3");
    }

    // 2. ULP absorption test (S = 9): crosses READ_BATCH = 8 boundary AND sub-batch = 3 boundary.
    //    slot 0 = 1.0f, slots 1..8 = 2^-24f (half ULP of 1.0f):
    //    Strict ascending order from +0.0f: every addition rounds back to 1.0f (result == 1.0f).
    //    Any pairwise/tree reduction merges pairs into 2^-23f and produces > 1.0f!
    {
        std::vector<float> data(9 * plane, std::ldexp(1.0F, -24));
        std::fill_n(data.begin(), plane, 1.0F);
        verify_slot_sum(data, 9, R, W, std::nullopt, "ULP absorption S=9");
    }

    // 3. -0.0f canonicalization at S = 1 and all -0.0f at S = 8: result must be +0.0f (signbit == false).
    for (const std::uint32_t S : {1U, 8U}) {
        const std::vector<float> neg_zeros(std::size_t{S} * plane, -0.0F);
        const ttnn::Tensor src =
            ttnn::Tensor::from_vector(neg_zeros, make_spec(DataType::FLOAT32, {1, S, R, W}), &device());
        const ttnn::Tensor out = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});
        slot_sum(src, out);
        const std::vector<float> got = out.to_vector<float>();
        REQUIRE(got.size() == plane);
        for (std::size_t i = 0; i < plane; ++i) {
            REQUIRE_MESSAGE(
                std::bit_cast<std::uint32_t>(got[i]) == 0x0000'0000U,
                "S=" << S << " index=" << i << " expected +0.0f (0x0), got 0x" << std::hex
                     << std::bit_cast<std::uint32_t>(got[i]));
            CHECK_FALSE(std::signbit(got[i]));
        }
        const std::vector<float> loop_ref = ttnn_add_loop_slot_sum(src, S, R, W, std::nullopt);
        check_bitwise_equal(got, loop_ref, "-0.0f canonicalization S=" + std::to_string(S) + " vs ttnn::add loop");
    }
}

TEST_CASE("program cache reuse across distinct buffers and S values") {
    constexpr std::uint32_t R = 32;
    constexpr std::uint32_t W = 2048;
    const CoreRangeSet grid_8x4(CoreRange({0, 0}, {7, 3}));

    for (const auto& grid_opt : {std::optional<CoreRangeSet>{std::nullopt}, std::optional<CoreRangeSet>{grid_8x4}}) {
        const std::string tag = grid_opt.has_value() ? "8x4" : "full";
        // Warm cache with S = 8.
        {
            const auto data = make_random_slots(8, R, W, 16, 0x3000ULL);
            const ttnn::Tensor src =
                ttnn::Tensor::from_vector(data, make_spec(DataType::FLOAT32, {1, 8, R, W}), &device());
            const ttnn::Tensor out = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});
            slot_sum(src, out, grid_opt);
            check_bitwise_equal(out.to_vector<float>(), host_slot_sum(data, 8, R, W), "cache warm " + tag);
        }

        const std::size_t entries_after_warm = device().get_program_cache().num_entries();

        // Distinct buffer addresses and different S values must reuse the single cached program.
        for (const std::uint32_t S : {1U, 3U, 16U, 64U, 256U}) {
            const auto data = make_random_slots(S, R, W, 32, 0x3100ULL + S);
            const ttnn::Tensor src =
                ttnn::Tensor::from_vector(data, make_spec(DataType::FLOAT32, {1, S, R, W}), &device());
            const ttnn::Tensor out = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});
            slot_sum(src, out, grid_opt);
            check_bitwise_equal(
                out.to_vector<float>(), host_slot_sum(data, S, R, W), "cache hit " + tag + " S=" + std::to_string(S));
            CHECK(device().get_program_cache().num_entries() == entries_after_warm);
        }
    }
}

TEST_CASE("zero dynamic device allocation in DRAM and L1 across repeated calls") {
    constexpr std::uint32_t R = 32;
    constexpr std::uint32_t W = 2048;
    const CoreRangeSet grid_8x4(CoreRange({0, 0}, {7, 3}));

    const ttnn::Tensor src_256 = make_device_tensor(DataType::FLOAT32, {1, 256, R, W});
    const ttnn::Tensor src_13 = make_device_tensor(DataType::FLOAT32, {1, 13, R, W});
    const ttnn::Tensor out_a = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});
    const ttnn::Tensor out_b = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});

    // Warm program cache for both full grid and 8x4 sub-grid.
    slot_sum(src_256, out_a);
    slot_sum(src_256, out_a, grid_8x4);

    ttiom::test::dense::expect_no_allocation(device(), [&] {
        for (int i = 0; i < 3; ++i) {
            slot_sum(src_256, out_a);
            slot_sum(src_13, out_b);
            slot_sum(src_256, out_a, grid_8x4);
            slot_sum(src_13, out_b, grid_8x4);
        }
    });
}

TEST_CASE("trace capture and replay with distinct buffers and S values, plus single-call size budget") {
    ttnn::MeshDevice* mesh = &device();
    constexpr std::uint32_t R = 32;
    constexpr std::uint32_t W = 2048;
    const CoreRangeSet grid_8x4(CoreRange({0, 0}, {7, 3}));

    // 1. Multi-call capture and replay: distinct buffers, distinct S values (8 and 19) sharing one cached program,
    //    plus a third call on 8x4 sub-grid (S = 11).
    {
        constexpr std::uint32_t S_a = 8;
        constexpr std::uint32_t S_b = 19;
        constexpr std::uint32_t S_c = 11;
        ttnn::Tensor src_a = make_device_tensor(DataType::FLOAT32, {1, S_a, R, W});
        ttnn::Tensor out_a = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});
        ttnn::Tensor src_b = make_device_tensor(DataType::FLOAT32, {1, S_b, R, W});
        ttnn::Tensor out_b = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});
        ttnn::Tensor src_c = make_device_tensor(DataType::FLOAT32, {1, S_c, R, W});
        ttnn::Tensor out_c = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});
        // Preallocate eager reference outputs before trace capture so no device allocation happens while trace lives.
        const ttnn::Tensor eager_a = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});
        const ttnn::Tensor eager_b = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});
        const ttnn::Tensor eager_c = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});

        // Warm programs before capture.
        slot_sum(src_a, out_a);
        slot_sum(src_b, out_b);
        slot_sum(src_c, out_c, grid_8x4);

        const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
        slot_sum(src_a, out_a);
        slot_sum(src_b, out_b);
        slot_sum(src_c, out_c, grid_8x4);
        ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));

        for (const std::uint64_t seed : {0x4001ULL, 0x4002ULL}) {
            const auto data_a = make_random_slots(S_a, R, W, 4, seed);
            const auto data_b = make_random_slots(S_b, R, W, 32, seed + 10);
            const auto data_c = make_random_slots(S_c, R, W, 16, seed + 20);

            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(data_a, make_spec(DataType::FLOAT32, {1, S_a, R, W})),
                src_a,
                ttnn::QueueId(0));
            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(data_b, make_spec(DataType::FLOAT32, {1, S_b, R, W})),
                src_b,
                ttnn::QueueId(0));
            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(data_c, make_spec(DataType::FLOAT32, {1, S_c, R, W})),
                src_c,
                ttnn::QueueId(0));

            ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), false);
            const std::vector<float> got_a = out_a.to_vector<float>();
            const std::vector<float> got_b = out_b.to_vector<float>();
            const std::vector<float> got_c = out_c.to_vector<float>();

            // Compare bitwise against eager execution AND independent host FP32 reference.
            slot_sum(src_a, eager_a);
            slot_sum(src_b, eager_b);
            slot_sum(src_c, eager_c, grid_8x4);
            check_bitwise_equal(got_a, eager_a.to_vector<float>(), "trace vs eager S=8 seed=" + std::to_string(seed));
            check_bitwise_equal(got_b, eager_b.to_vector<float>(), "trace vs eager S=19 seed=" + std::to_string(seed));
            check_bitwise_equal(
                got_c, eager_c.to_vector<float>(), "trace vs eager S=11 8x4 seed=" + std::to_string(seed));
            check_bitwise_equal(got_a, host_slot_sum(data_a, S_a, R, W), "trace vs host S=8");
            check_bitwise_equal(got_b, host_slot_sum(data_b, S_b, R, W), "trace vs host S=19");
            check_bitwise_equal(got_c, host_slot_sum(data_c, S_c, R, W), "trace vs host S=11 8x4");
        }
        ttnn::operations::trace::release_trace(mesh, trace);
    }

    // 2. Single-call trace size budget: <= 24 KiB at W = 2048, S = 256 (both full grid and 8x4 sub-grid).
    {
        const ttnn::Tensor src_256 = make_device_tensor(DataType::FLOAT32, {1, 256, R, W});
        const ttnn::Tensor out_256 = make_device_tensor(DataType::FLOAT32, {1, 1, R, W});
        for (const auto& grid_opt :
             {std::optional<CoreRangeSet>{std::nullopt}, std::optional<CoreRangeSet>{grid_8x4}}) {
            const std::string tag = grid_opt.has_value() ? "8x4" : "full";
            slot_sum(src_256, out_256, grid_opt);  // warm program cache
            const std::size_t before = mesh->get_trace_buffers_size();
            const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
            slot_sum(src_256, out_256, grid_opt);
            ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
            const std::size_t delta = mesh->get_trace_buffers_size() - before;
            ttnn::operations::trace::release_trace(mesh, trace);
            MESSAGE("slot_sum single-call trace bytes (W=2048, S=256, " << tag << "): " << delta);
            CHECK(delta > 0);
            CHECK(delta <= 24U * 1024U);
        }
    }
}
