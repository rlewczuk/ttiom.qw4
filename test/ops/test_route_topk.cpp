// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::route_topk device unit tests: host validation, exact top-8 selection and renormalization,
// slot translation, picks_out, compact b_tables, refdata s1/l1 bitwise parity, gating, trace replay,
// zero dynamic allocation, and program-cache reuse.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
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
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/storage.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "alloc_check.hpp"
#include "dense/routing.hpp"
#include "devexp/tables.hpp"
#include "device_fixture.hpp"
#include "model/golden.hpp"
#include "ttiom/ops/route_topk.hpp"

using ttiom::ops::route_topk;
using ttiom::ops::RouteTopkBTable;
using ttiom::ops::RouteTopkConfig;
using ttiom::test::dense::device;

namespace {

using tt::tt_metal::BufferType;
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

TEST_CASE("validation: invalid cfg, shapes, dtypes, layouts, memory, and aliasing throw std::invalid_argument") {
    const std::vector<std::uint32_t> picks_sentinel(41U * 16U, 0xCAFEBABEU);
    const std::vector<std::uint16_t> idx_sentinel(8U, 0xBEEFU);
    const std::vector<float> gw_sentinel(8U * 32U, std::bit_cast<float>(0x41234567U));

    const ttnn::Tensor probs = make_device_tensor(DataType::FLOAT32, {1, 1, 32, 256}, Layout::TILE);
    const ttnn::Tensor live_rows =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{1U}, make_spec(DataType::UINT32, {1}), &device());
    const ttnn::Tensor slot_map = make_device_tensor(DataType::UINT16, {41, 256}, Layout::ROW_MAJOR);
    const ttnn::Tensor eligibility =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>(41U, 1U), make_spec(DataType::UINT32, {41}), &device());
    const ttnn::Tensor picks_out =
        ttnn::Tensor::from_vector(picks_sentinel, make_spec(DataType::UINT32, {41, 1, 16}), &device());
    const ttnn::Tensor active_row =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{0U}, make_spec(DataType::UINT32, {1}), &device());
    const ttnn::Tensor idx =
        ttnn::Tensor::from_vector(idx_sentinel, make_spec(DataType::UINT16, {1, 1, 1, 8}), &device());
    const ttnn::Tensor gw =
        ttnn::Tensor::from_vector(gw_sentinel, make_spec(DataType::FLOAT32, {1, 8, 32, 1}, Layout::TILE), &device());
    const RouteTopkBTable bt{.idx = idx, .group_weights = gw};

    // Invalid cfg fields.
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.layer = 41}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.k = 4}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.k = 0}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.m_live_cap = 0}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.m_live_cap = 2}),
        std::invalid_argument);

    // Host tensors rejected.
    const ttnn::Tensor host_probs = ttnn::Tensor::from_vector(
        std::vector<float>(32U * 256U, 0.0F), make_spec(DataType::FLOAT32, {1, 1, 32, 256}, Layout::TILE));
    const ttnn::Tensor host_picks = ttnn::Tensor::from_vector(picks_sentinel, make_spec(DataType::UINT32, {41, 1, 16}));
    CHECK_THROWS_AS(route_topk(host_probs, live_rows, slot_map, eligibility, picks_out), std::invalid_argument);
    CHECK_THROWS_AS(route_topk(probs, live_rows, slot_map, eligibility, host_picks), std::invalid_argument);

    // Non-DRAM (L1) and sharded memory configs rejected.
    const ttnn::Tensor probs_l1 = make_device_tensor(DataType::FLOAT32, {1, 1, 32, 256}, Layout::TILE, kL1);
    const ttnn::Tensor live_l1 = make_device_tensor(DataType::UINT32, {1}, Layout::ROW_MAJOR, kL1);
    const ttnn::Tensor picks_l1 = make_device_tensor(DataType::UINT32, {41, 1, 16}, Layout::ROW_MAJOR, kL1);
    CHECK_THROWS_AS(route_topk(probs_l1, live_rows, slot_map, eligibility, picks_out), std::invalid_argument);
    CHECK_THROWS_AS(route_topk(probs, live_l1, slot_map, eligibility, picks_out), std::invalid_argument);
    CHECK_THROWS_AS(route_topk(probs, live_rows, slot_map, eligibility, picks_l1), std::invalid_argument);

    const MemoryConfig sharded(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        tt::tt_metal::ShardSpec(
            CoreRangeSet(CoreRange({0, 0}, {1, 0})), {32, 128}, tt::tt_metal::ShardOrientation::ROW_MAJOR));
    const ttnn::Tensor probs_sharded = make_device_tensor(DataType::FLOAT32, {1, 1, 32, 256}, Layout::TILE, sharded);
    CHECK_THROWS_AS(route_topk(probs_sharded, live_rows, slot_map, eligibility, picks_out), std::invalid_argument);

    // Wrong dtypes / layouts / shapes for core tensors.
    CHECK_THROWS_AS(
        route_topk(
            make_device_tensor(DataType::BFLOAT16, {1, 1, 32, 256}, Layout::TILE),
            live_rows,
            slot_map,
            eligibility,
            picks_out),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(
            make_device_tensor(DataType::FLOAT32, {1, 1, 32, 256}, Layout::ROW_MAJOR),
            live_rows,
            slot_map,
            eligibility,
            picks_out),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(
            make_device_tensor(DataType::FLOAT32, {1, 1, 32, 128}, Layout::TILE),
            live_rows,
            slot_map,
            eligibility,
            picks_out),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(
            make_device_tensor(DataType::FLOAT32, {1, 1, 64, 256}, Layout::TILE),
            live_rows,
            slot_map,
            eligibility,
            picks_out),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, make_device_tensor(DataType::UINT32, {2}), slot_map, eligibility, picks_out),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, make_device_tensor(DataType::UINT16, {1}), slot_map, eligibility, picks_out),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, make_device_tensor(DataType::UINT32, {41, 256}), eligibility, picks_out),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, make_device_tensor(DataType::UINT16, {40, 256}), eligibility, picks_out),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, slot_map, make_device_tensor(DataType::UINT32, {40}), picks_out),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, slot_map, make_device_tensor(DataType::UINT16, {41}), picks_out),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, slot_map, eligibility, make_device_tensor(DataType::UINT32, {41, 2, 16})),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, slot_map, eligibility, make_device_tensor(DataType::UINT32, {41, 1, 8})),
        std::invalid_argument);

    // Invalid active_row.
    CHECK_THROWS_AS(
        route_topk(
            probs,
            live_rows,
            slot_map,
            eligibility,
            picks_out,
            std::nullopt,
            {},
            make_device_tensor(DataType::UINT32, {2})),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(
            probs,
            live_rows,
            slot_map,
            eligibility,
            picks_out,
            std::nullopt,
            {},
            make_device_tensor(DataType::UINT16, {1})),
        std::invalid_argument);

    // Invalid b_tables: G not in {8, 16, 32, 64, 128}, mismatched G, wrong dtype/layout/shape.
    const ttnn::Tensor idx_g4 = make_device_tensor(DataType::UINT16, {1, 1, 1, 4});
    const ttnn::Tensor gw_g4 = make_device_tensor(DataType::FLOAT32, {1, 4, 32, 1}, Layout::TILE);
    CHECK_THROWS_AS(
        route_topk(
            probs, live_rows, slot_map, eligibility, picks_out, RouteTopkBTable{.idx = idx_g4, .group_weights = gw_g4}),
        std::invalid_argument);

    const ttnn::Tensor gw_g16 = make_device_tensor(DataType::FLOAT32, {1, 16, 32, 1}, Layout::TILE);
    CHECK_THROWS_AS(
        route_topk(
            probs, live_rows, slot_map, eligibility, picks_out, RouteTopkBTable{.idx = idx, .group_weights = gw_g16}),
        std::invalid_argument);

    const ttnn::Tensor idx_u32 = make_device_tensor(DataType::UINT32, {1, 1, 1, 8});
    CHECK_THROWS_AS(
        route_topk(
            probs, live_rows, slot_map, eligibility, picks_out, RouteTopkBTable{.idx = idx_u32, .group_weights = gw}),
        std::invalid_argument);

    const ttnn::Tensor gw_rm = make_device_tensor(DataType::FLOAT32, {1, 8, 32, 1}, Layout::ROW_MAJOR);
    CHECK_THROWS_AS(
        route_topk(
            probs, live_rows, slot_map, eligibility, picks_out, RouteTopkBTable{.idx = idx, .group_weights = gw_rm}),
        std::invalid_argument);

    const ttnn::Tensor gw_w2 = make_device_tensor(DataType::FLOAT32, {1, 8, 32, 2}, Layout::TILE);
    CHECK_THROWS_AS(
        route_topk(
            probs, live_rows, slot_map, eligibility, picks_out, RouteTopkBTable{.idx = idx, .group_weights = gw_w2}),
        std::invalid_argument);

    // Aliased buffers (same buffer or overlapping view).
    const ttnn::Tensor picks_view_of_elig = make_buffer_view(eligibility, make_spec(DataType::UINT32, {41, 1, 16}), 0);
    CHECK_THROWS_AS(route_topk(probs, live_rows, slot_map, eligibility, picks_view_of_elig), std::invalid_argument);
    const ttnn::Tensor idx_view_of_picks = make_buffer_view(picks_out, make_spec(DataType::UINT16, {1, 1, 1, 8}), 0);
    CHECK_THROWS_AS(
        route_topk(
            probs,
            live_rows,
            slot_map,
            eligibility,
            picks_out,
            RouteTopkBTable{.idx = idx_view_of_picks, .group_weights = gw}),
        std::invalid_argument);
    const ttnn::Tensor gw_view_of_probs =
        make_buffer_view(probs, make_spec(DataType::FLOAT32, {1, 8, 32, 1}, Layout::TILE), 0);
    CHECK_THROWS_AS(
        route_topk(
            probs,
            live_rows,
            slot_map,
            eligibility,
            picks_out,
            RouteTopkBTable{.idx = idx, .group_weights = gw_view_of_probs}),
        std::invalid_argument);

    // Confirm none of the rejected calls touched any output buffer on the device.
    CHECK(picks_out.to_vector<std::uint32_t>() == picks_sentinel);
    CHECK(idx.to_vector<std::uint16_t>() == idx_sentinel);
    const std::vector<float> got_gw = gw.to_vector<float>();
    REQUIRE(got_gw.size() == gw_sentinel.size());
    CHECK(std::memcmp(got_gw.data(), gw_sentinel.data(), gw_sentinel.size() * sizeof(float)) == 0);

    // Sanity: a valid call with active_row passes validation without throwing.
    CHECK_NOTHROW(
        route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.layer = 40}, active_row));
}

namespace {

constexpr std::uint32_t kLayers = 41;
constexpr std::uint32_t kExperts = 256;
constexpr std::uint32_t kTopK = 8;
constexpr std::uint32_t kPicksWords = 16;

struct SplitMix64 {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float next_prob() {
        // Non-negative finite FP32 with full 23-bit mantissa variation.
        const std::uint32_t u = static_cast<std::uint32_t>(next());
        const float mant = static_cast<float>((u & 0x007FFFFFU) | 1U) / static_cast<float>(1U << 23);
        const int exp = -static_cast<int>((u >> 23) & 0xFU);  // 2^-15 .. 1
        return std::ldexp(mant, exp);
    }
};

struct HostPicksRecord {
    std::array<std::uint16_t, kTopK> expert_id{};
    std::array<std::uint16_t, kTopK> slot{};
    std::array<float, kTopK> weight{};
};

HostPicksRecord host_route_row(const std::vector<float>& row_probs, const std::vector<std::uint16_t>& layer_slot_map) {
    REQUIRE(row_probs.size() == kExperts);
    REQUIRE(layer_slot_map.size() == kExperts);
    // Canonicalize -0.0f to +0.0f before passing to route_rows (matching spec: softmax probs are non-negative).
    std::vector<float> clean(kExperts);
    for (std::size_t i = 0; i < kExperts; ++i) {
        clean[i] = (std::bit_cast<std::uint32_t>(row_probs[i]) == 0x80000000U) ? 0.0F : row_probs[i];
    }
    const std::vector<float> zero_bias(kExperts, 0.0F);
    std::array<std::int32_t, kTopK> picks{};
    std::array<float, kTopK> weights{};
    ttiom::dense::route_rows(
        clean,
        1,
        zero_bias,
        ttiom::dense::RouterParams{.k = static_cast<int>(kTopK), .route_scale = 1.0F},
        picks,
        weights);
    HostPicksRecord rec;
    for (std::size_t j = 0; j < kTopK; ++j) {
        rec.expert_id[j] = static_cast<std::uint16_t>(picks[j]);
        rec.slot[j] = layer_slot_map[static_cast<std::size_t>(picks[j])];
        rec.weight[j] = weights[j];
    }
    return rec;
}

HostPicksRecord decode_picks_words(const std::vector<std::uint32_t>& picks_all, std::uint32_t layer) {
    const std::size_t base = std::size_t{layer} * kPicksWords;
    HostPicksRecord rec;
    for (std::size_t j = 0; j < kTopK; ++j) {
        const std::uint32_t ew = picks_all[base + (j / 2U)];
        const std::uint32_t sw = picks_all[base + 4U + (j / 2U)];
        rec.expert_id[j] = static_cast<std::uint16_t>((ew >> ((j & 1U) * 16U)) & 0xFFFFU);
        rec.slot[j] = static_cast<std::uint16_t>((sw >> ((j & 1U) * 16U)) & 0xFFFFU);
        rec.weight[j] = std::bit_cast<float>(picks_all[base + 8U + j]);
    }
    return rec;
}

void check_picks_bitwise(const HostPicksRecord& got, const HostPicksRecord& expected, const std::string& label) {
    for (std::size_t j = 0; j < kTopK; ++j) {
        REQUIRE_MESSAGE(
            got.expert_id[j] == expected.expert_id[j],
            label << " rank " << j << " expert_id: got " << got.expert_id[j] << " expected " << expected.expert_id[j]);
        REQUIRE_MESSAGE(
            got.slot[j] == expected.slot[j],
            label << " rank " << j << " slot: got " << got.slot[j] << " expected " << expected.slot[j]);
        const std::uint32_t gb = std::bit_cast<std::uint32_t>(got.weight[j]);
        const std::uint32_t eb = std::bit_cast<std::uint32_t>(expected.weight[j]);
        REQUIRE_MESSAGE(
            gb == eb,
            label << " rank " << j << " weight bits: got 0x" << std::hex << gb << " expected 0x" << eb << std::dec);
    }
}

std::vector<std::uint16_t> make_permuted_slot_map(std::uint64_t seed) {
    SplitMix64 rng{seed};
    std::vector<std::uint16_t> map(std::size_t{kLayers} * kExperts);
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        std::uint16_t* row = map.data() + std::size_t{l} * kExperts;
        std::iota(row, row + kExperts, std::uint16_t{0});
        if (l < 40U) {
            for (std::uint32_t i = kExperts - 1U; i > 0U; --i) {
                const std::uint32_t j = static_cast<std::uint32_t>(rng.next() % (i + 1U));
                std::swap(row[i], row[j]);
            }
        }
    }
    return map;
}

std::vector<float> make_probs_matrix_with_row(
    std::uint32_t active_r, const std::vector<float>& active_row_probs, std::uint64_t bg_seed) {
    REQUIRE(active_r < 32U);
    REQUIRE(active_row_probs.size() == kExperts);
    SplitMix64 rng{bg_seed};
    std::vector<float> mat(std::size_t{32} * kExperts);
    for (std::uint32_t r = 0; r < 32U; ++r) {
        float* dst = mat.data() + std::size_t{r} * kExperts;
        if (r == active_r) {
            std::copy(active_row_probs.begin(), active_row_probs.end(), dst);
        } else {
            for (std::uint32_t c = 0; c < kExperts; ++c) {
                dst[c] = rng.next_prob();
            }
        }
    }
    return mat;
}

void run_and_check_picks_only(
    const std::vector<float>& row_probs,
    const std::vector<std::uint16_t>& slot_map_host,
    std::uint32_t layer,
    std::optional<std::uint32_t> active_r,
    const std::string& label) {
    const std::uint32_t eff_r = active_r.value_or(0U);
    const std::vector<float> mat = make_probs_matrix_with_row(eff_r, row_probs, 0x9900ULL + layer * 31ULL + eff_r);
    const ttnn::Tensor probs =
        ttnn::Tensor::from_vector(mat, make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE), &device());
    const ttnn::Tensor live_rows =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{1U}, make_spec(DataType::UINT32, {1}), &device());
    const ttnn::Tensor slot_map =
        ttnn::Tensor::from_vector(slot_map_host, make_spec(DataType::UINT16, {kLayers, kExperts}), &device());
    std::vector<std::uint32_t> elig_host(kLayers, 0U);
    elig_host[layer] = 1U;
    const ttnn::Tensor eligibility =
        ttnn::Tensor::from_vector(elig_host, make_spec(DataType::UINT32, {kLayers}), &device());

    const std::vector<std::uint32_t> sentinel(std::size_t{kLayers} * kPicksWords, 0xA5A55A5AU);
    const ttnn::Tensor picks_out =
        ttnn::Tensor::from_vector(sentinel, make_spec(DataType::UINT32, {kLayers, 1, kPicksWords}), &device());

    std::optional<ttnn::Tensor> active_row_tensor;
    if (active_r.has_value()) {
        active_row_tensor = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>{*active_r}, make_spec(DataType::UINT32, {1}), &device());
    }

    route_topk(
        probs,
        live_rows,
        slot_map,
        eligibility,
        picks_out,
        std::nullopt,
        RouteTopkConfig{.layer = layer},
        active_row_tensor);

    const std::vector<std::uint32_t> got_all = picks_out.to_vector<std::uint32_t>();
    REQUIRE(got_all.size() == sentinel.size());

    // Untouched layers must keep sentinel intact.
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        if (l == layer) {
            continue;
        }
        for (std::uint32_t w = 0; w < kPicksWords; ++w) {
            REQUIRE_MESSAGE(
                got_all[std::size_t{l} * kPicksWords + w] == 0xA5A55A5AU,
                label << ": layer " << l << " word " << w << " was overwritten");
        }
    }

    const std::vector<std::uint16_t> layer_smap(
        slot_map_host.begin() + std::ptrdiff_t(layer * kExperts),
        slot_map_host.begin() + std::ptrdiff_t((layer + 1U) * kExperts));
    const HostPicksRecord expected = host_route_row(row_probs, layer_smap);
    const HostPicksRecord got = decode_picks_words(got_all, layer);
    check_picks_bitwise(got, expected, label);
}

}  // namespace

TEST_CASE("picks_out: synthetic, crafted ties, edge cases, non-identity slot_map, active_row, and gating") {
    const std::vector<std::uint16_t> slot_map_host = make_permuted_slot_map(0x12345678ULL);

    // 1. Random probability vectors across layers 0, 17, 40 (including active_row = nullopt, 0, 3, 17).
    {
        SplitMix64 rng{0xABCD0001ULL};
        std::vector<float> p(kExperts);
        for (float& v : p) {
            v = rng.next_prob();
        }
        run_and_check_picks_only(p, slot_map_host, 0, std::nullopt, "random L0 default_row");
        run_and_check_picks_only(p, slot_map_host, 17, 0U, "random L17 row0");
        run_and_check_picks_only(p, slot_map_host, 39, 3U, "random L39 row3");
        run_and_check_picks_only(p, slot_map_host, 40, 17U, "random L40 row17");
    }

    // 2. Crafted ties: adjacent IDs 0..15 equal.
    {
        std::vector<float> p(kExperts, 0.001F);
        for (std::size_t i = 0; i < 16; ++i) {
            p[i] = 0.25F;
        }
        run_and_check_picks_only(p, slot_map_host, 5, std::nullopt, "tie adjacent 0..15");
    }

    // 3. Crafted ties: distant IDs (3, 127, 255) equal and above rest.
    {
        std::vector<float> p(kExperts, 0.0001F);
        p[3] = 0.5F;
        p[127] = 0.5F;
        p[255] = 0.5F;
        p[10] = 0.4F;
        p[200] = 0.4F;
        p[50] = 0.3F;
        p[150] = 0.3F;
        p[250] = 0.2F;
        p[251] = 0.2F;
        run_and_check_picks_only(p, slot_map_host, 12, 3U, "tie distant 3/127/255");
    }

    // 4. Crafted tie across top-8 boundary (rank 8 vs rank 9 strictly goes to lower ID).
    {
        std::vector<float> p(kExperts, 0.0F);
        p[100] = 0.9F;
        p[200] = 0.8F;
        p[50] = 0.7F;
        p[150] = 0.6F;
        p[25] = 0.5F;
        p[175] = 0.4F;
        p[75] = 0.3F;
        // Boundary tie at 0.2f across IDs 19, 88, 240 -> rank 8 must pick 19, excluding 88 and 240.
        p[19] = 0.2F;
        p[88] = 0.2F;
        p[240] = 0.2F;
        run_and_check_picks_only(p, slot_map_host, 21, 17U, "tie rank8 vs rank9");
    }

    // 5. All-zero probs (verifies sum + 1e-20f -> no NaN/Inf, picks 0..7 with +0.0f weights).
    {
        const std::vector<float> p(kExperts, 0.0F);
        run_and_check_picks_only(p, slot_map_host, 2, std::nullopt, "all-zero");
    }

    // 6. -0.0f canonicalization (all -0.0f, and -0.0f mixed with tiny positive values).
    {
        const std::vector<float> all_neg_zero(kExperts, -0.0F);
        run_and_check_picks_only(all_neg_zero, slot_map_host, 3, std::nullopt, "all -0.0f");

        std::vector<float> mixed(kExperts, -0.0F);
        mixed[42] = std::numeric_limits<float>::denorm_min();
        mixed[200] = 1.0e-30F;
        run_and_check_picks_only(mixed, slot_map_host, 4, std::nullopt, "mixed -0.0f and tiny positives");
    }

    // 7. Subnormal FP32 probabilities.
    {
        std::vector<float> p(kExperts, 0.0F);
        const float dmin = std::numeric_limits<float>::denorm_min();
        for (std::size_t i = 0; i < kExperts; ++i) {
            p[i] = dmin * static_cast<float>((i * 37U + 13U) % 256U);
        }
        run_and_check_picks_only(p, slot_map_host, 6, 3U, "subnormals");
    }

    // 8. All-equal probabilities (1/256).
    {
        const std::vector<float> p(kExperts, 1.0F / 256.0F);
        run_and_check_picks_only(p, slot_map_host, 7, 17U, "all-equal 1/256");
    }

    // 9. Flag gating: eligibility[layer] == 0, live_rows == 0, live_rows > 1, active_row >= 32 keep sentinels
    // untouched.
    {
        const std::vector<float> mat(std::size_t{32} * kExperts, 1.0F / 256.0F);
        const ttnn::Tensor probs =
            ttnn::Tensor::from_vector(mat, make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE), &device());
        const ttnn::Tensor slot_map =
            ttnn::Tensor::from_vector(slot_map_host, make_spec(DataType::UINT16, {kLayers, kExperts}), &device());
        const std::vector<std::uint32_t> sentinel(std::size_t{kLayers} * kPicksWords, 0xDEADBEEFU);

        auto check_noop = [&](std::uint32_t elig_val,
                              std::uint32_t live_val,
                              std::optional<std::uint32_t> arow_val,
                              std::uint32_t layer,
                              const char* tag) {
            std::vector<std::uint32_t> elig_host(kLayers, 1U);
            elig_host[layer] = elig_val;
            const ttnn::Tensor eligibility =
                ttnn::Tensor::from_vector(elig_host, make_spec(DataType::UINT32, {kLayers}), &device());
            const ttnn::Tensor live_rows = ttnn::Tensor::from_vector(
                std::vector<std::uint32_t>{live_val}, make_spec(DataType::UINT32, {1}), &device());
            const ttnn::Tensor picks_out =
                ttnn::Tensor::from_vector(sentinel, make_spec(DataType::UINT32, {kLayers, 1, kPicksWords}), &device());
            std::optional<ttnn::Tensor> arow_t;
            if (arow_val.has_value()) {
                arow_t = ttnn::Tensor::from_vector(
                    std::vector<std::uint32_t>{*arow_val}, make_spec(DataType::UINT32, {1}), &device());
            }
            route_topk(
                probs,
                live_rows,
                slot_map,
                eligibility,
                picks_out,
                std::nullopt,
                RouteTopkConfig{.layer = layer},
                arow_t);
            const auto got = picks_out.to_vector<std::uint32_t>();
            REQUIRE_MESSAGE(got == sentinel, tag << ": picks_out sentinel was modified");
        };

        check_noop(0U, 1U, std::nullopt, 0U, "eligibility==0 L0");
        check_noop(0U, 1U, std::nullopt, 39U, "eligibility==0 L39");
        check_noop(0U, 1U, 17U, 40U, "eligibility==0 L40");
        check_noop(1U, 0U, std::nullopt, 10U, "live_rows==0");
        check_noop(1U, 2U, std::nullopt, 10U, "live_rows==2");
        check_noop(1U, 1U, 32U, 10U, "active_row==32");
    }
}

namespace {

void check_b_tables_vs_compact_stage(
    const std::vector<float>& row_probs,
    const std::vector<std::uint16_t>& slot_map_host,
    std::uint32_t layer,
    std::uint32_t G,
    bool pad_with_last,
    bool clear_unused_rows,
    std::optional<std::uint32_t> active_r,
    const std::string& label) {
    const std::uint32_t eff_r = active_r.value_or(0U);
    const std::vector<float> mat = make_probs_matrix_with_row(eff_r, row_probs, 0x5500ULL + layer * 17ULL + G + eff_r);
    const ttnn::Tensor probs =
        ttnn::Tensor::from_vector(mat, make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE), &device());
    const ttnn::Tensor live_rows =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{1U}, make_spec(DataType::UINT32, {1}), &device());
    const ttnn::Tensor slot_map =
        ttnn::Tensor::from_vector(slot_map_host, make_spec(DataType::UINT16, {kLayers, kExperts}), &device());
    std::vector<std::uint32_t> elig_host(kLayers, 0U);
    elig_host[layer] = 1U;
    const ttnn::Tensor eligibility =
        ttnn::Tensor::from_vector(elig_host, make_spec(DataType::UINT32, {kLayers}), &device());
    const ttnn::Tensor picks_out = ttnn::Tensor::from_vector(
        std::vector<std::uint32_t>(std::size_t{kLayers} * kPicksWords, 0xA5A55A5AU),
        make_spec(DataType::UINT32, {kLayers, 1, kPicksWords}),
        &device());

    // Pre-dirty idx and group_weights to prove every expected location is written/cleared.
    const std::vector<std::uint16_t> idx_init(G, 0xBEEFU);
    const ttnn::Tensor idx = ttnn::Tensor::from_vector(idx_init, make_spec(DataType::UINT16, {1, 1, 1, G}), &device());

    const float dirty_val = std::bit_cast<float>(0x41234567U);
    std::vector<float> gw_init(std::size_t{G} * 32U, clear_unused_rows ? dirty_val : 0.0F);
    if (!clear_unused_rows) {
        // Pre-dirty row 0 and active row eff_r across all G groups so we verify they are overwritten/zeroed.
        for (std::uint32_t g = 0; g < G; ++g) {
            gw_init[std::size_t{g} * 32U + 0U] = dirty_val;
            gw_init[std::size_t{g} * 32U + eff_r] = dirty_val;
        }
    }
    const ttnn::Tensor gw =
        ttnn::Tensor::from_vector(gw_init, make_spec(DataType::FLOAT32, {1, G, 32, 1}, Layout::TILE), &device());

    std::optional<ttnn::Tensor> arow_t;
    if (active_r.has_value()) {
        arow_t = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>{*active_r}, make_spec(DataType::UINT32, {1}), &device());
    }

    const RouteTopkBTable bt{
        .idx = idx,
        .group_weights = gw,
        .pad_with_last = pad_with_last,
        .clear_unused_rows = clear_unused_rows,
    };
    route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.layer = layer}, arow_t);

    // Independent host reference: route_rows + CompactStage::update (pad_index = !pad_with_last).
    const std::vector<std::uint16_t> layer_smap(
        slot_map_host.begin() + std::ptrdiff_t(layer * kExperts),
        slot_map_host.begin() + std::ptrdiff_t((layer + 1U) * kExperts));
    const HostPicksRecord expected_picks = host_route_row(row_probs, layer_smap);
    check_picks_bitwise(decode_picks_words(picks_out.to_vector<std::uint32_t>(), layer), expected_picks, label);

    std::vector<ttiom::HotPick> hot_picks;
    hot_picks.reserve(kTopK);
    for (std::size_t j = 0; j < kTopK; ++j) {
        hot_picks.push_back(ttiom::HotPick{
            .row = static_cast<int>(eff_r),
            .slot = static_cast<std::int16_t>(expected_picks.slot[j]),
            .weight = expected_picks.weight[j],
        });
    }
    ttiom::devexp::CompactStage stage(
        /*slots=*/static_cast<int>(kExperts), static_cast<int>(G), /*pad_index=*/!pad_with_last);
    stage.update(hot_picks);

    const std::vector<std::uint16_t> got_idx = idx.to_vector<std::uint16_t>();
    REQUIRE_MESSAGE(got_idx == stage.idx(), label << ": b_tables.idx mismatch");

    const std::vector<float> got_gw = gw.to_vector<float>();
    REQUIRE(got_gw.size() == std::size_t{G} * 32U);
    const std::vector<float>& ref_tiles = stage.weight_tiles();
    for (std::uint32_t g = 0; g < G; ++g) {
        for (std::uint32_t r = 0; r < 32U; ++r) {
            const std::size_t tile_elem = std::size_t{g} * 1024U + (r < 16U ? 0U : 512U) + std::size_t{r % 16U} * 16U;
            const std::uint32_t gb = std::bit_cast<std::uint32_t>(got_gw[std::size_t{g} * 32U + r]);
            const std::uint32_t eb = std::bit_cast<std::uint32_t>(ref_tiles[tile_elem]);
            REQUIRE_MESSAGE(
                gb == eb,
                label << " group_weights[g=" << g << ", r=" << r << "]: got 0x" << std::hex << gb << " expected 0x"
                      << eb << std::dec);
        }
    }
}

}  // namespace

TEST_CASE("b_tables: G in {8,16,32,64,128}, pad_with_last, active_row, clear_unused_rows, and gating") {
    const std::vector<std::uint16_t> slot_map_host = make_permuted_slot_map(0xCAFE1234ULL);
    SplitMix64 rng{0xBEEF7777ULL};
    std::vector<float> p(kExperts);
    for (float& v : p) {
        v = rng.next_prob();
    }

    // 1. All G buckets {8, 16, 32, 64, 128} x pad_with_last {false, true} x clear_unused_rows {false, true}.
    for (const std::uint32_t G : {8U, 16U, 32U, 64U, 128U}) {
        check_b_tables_vs_compact_stage(
            p,
            slot_map_host,
            0U,
            G,
            /*pad_with_last=*/false,
            /*clear_unused_rows=*/false,
            std::nullopt,
            "G=" + std::to_string(G) + " pad=FFFF clear=0 r=default");
        check_b_tables_vs_compact_stage(
            p,
            slot_map_host,
            19U,
            G,
            /*pad_with_last=*/true,
            /*clear_unused_rows=*/true,
            3U,
            "G=" + std::to_string(G) + " pad=last clear=1 r=3");
    }

    // 2. Active row in face 2/3 (r = 17) for both clear_unused_rows = false and true, and Drafter layer 40.
    check_b_tables_vs_compact_stage(
        p, slot_map_host, 40U, 8U, /*pad_with_last=*/false, /*clear_unused_rows=*/false, 17U, "L40 G=8 clear=0 r=17");
    check_b_tables_vs_compact_stage(
        p, slot_map_host, 40U, 16U, /*pad_with_last=*/true, /*clear_unused_rows=*/true, 17U, "L40 G=16 clear=1 r=17");
    check_b_tables_vs_compact_stage(
        p, slot_map_host, 11U, 32U, /*pad_with_last=*/false, /*clear_unused_rows=*/true, 0U, "L11 G=32 clear=1 r=0");

    // 3. Flag gating with b_tables populated: all three outputs (picks_out, idx, group_weights) stay untouched.
    {
        const std::vector<float> mat(std::size_t{32} * kExperts, 1.0F / 256.0F);
        const ttnn::Tensor probs =
            ttnn::Tensor::from_vector(mat, make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE), &device());
        const ttnn::Tensor slot_map =
            ttnn::Tensor::from_vector(slot_map_host, make_spec(DataType::UINT16, {kLayers, kExperts}), &device());
        const std::vector<std::uint32_t> picks_sentinel(std::size_t{kLayers} * kPicksWords, 0xDEADBEEFU);
        const std::vector<std::uint16_t> idx_sentinel(16U, 0xCAFEU);
        const std::vector<float> gw_sentinel(16U * 32U, std::bit_cast<float>(0x41234567U));

        for (const auto& [elig_v, live_v, tag] :
             {std::tuple{0U, 1U, "elig==0"}, std::tuple{1U, 0U, "live==0"}, std::tuple{1U, 2U, "live==2"}}) {
            std::vector<std::uint32_t> elig_host(kLayers, 1U);
            elig_host[5] = elig_v;
            const ttnn::Tensor eligibility =
                ttnn::Tensor::from_vector(elig_host, make_spec(DataType::UINT32, {kLayers}), &device());
            const ttnn::Tensor live_rows = ttnn::Tensor::from_vector(
                std::vector<std::uint32_t>{live_v}, make_spec(DataType::UINT32, {1}), &device());
            const ttnn::Tensor picks_out = ttnn::Tensor::from_vector(
                picks_sentinel, make_spec(DataType::UINT32, {kLayers, 1, kPicksWords}), &device());
            const ttnn::Tensor idx =
                ttnn::Tensor::from_vector(idx_sentinel, make_spec(DataType::UINT16, {1, 1, 1, 16}), &device());
            const ttnn::Tensor gw = ttnn::Tensor::from_vector(
                gw_sentinel, make_spec(DataType::FLOAT32, {1, 16, 32, 1}, Layout::TILE), &device());
            const RouteTopkBTable bt{
                .idx = idx, .group_weights = gw, .pad_with_last = false, .clear_unused_rows = true};

            route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.layer = 5});

            REQUIRE_MESSAGE(picks_out.to_vector<std::uint32_t>() == picks_sentinel, tag << ": picks_out modified");
            REQUIRE_MESSAGE(idx.to_vector<std::uint16_t>() == idx_sentinel, tag << ": idx modified");
            const std::vector<float> got_gw = gw.to_vector<float>();
            REQUIRE_MESSAGE(
                std::memcmp(got_gw.data(), gw_sentinel.data(), gw_sentinel.size() * sizeof(float)) == 0,
                tag << ": group_weights modified");
        }
    }
}

TEST_CASE("refdata: s1 and l1 router_probs bitwise parity across all 40 layers") {
    const std::vector<std::uint16_t> slot_map_host = make_permuted_slot_map(0x20261220ULL);
    const ttnn::Tensor slot_map =
        ttnn::Tensor::from_vector(slot_map_host, make_spec(DataType::UINT16, {kLayers, kExperts}), &device());
    const ttnn::Tensor live_rows =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{1U}, make_spec(DataType::UINT32, {1}), &device());
    const ttnn::Tensor eligibility = ttnn::Tensor::from_vector(
        std::vector<std::uint32_t>(kLayers, 1U), make_spec(DataType::UINT32, {kLayers}), &device());
    const ttnn::Tensor picks_out = make_device_tensor(DataType::UINT32, {kLayers, 1, kPicksWords});
    const ttnn::Tensor idx = make_device_tensor(DataType::UINT16, {1, 1, 1, 8});
    const ttnn::Tensor gw = ttnn::Tensor::from_vector(
        std::vector<float>(8U * 32U, 0.0F), make_spec(DataType::FLOAT32, {1, 8, 32, 1}, Layout::TILE), &device());
    ttnn::Tensor probs_dev = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE);

    const std::vector<float> zero_pad(std::size_t{31} * kExperts, 0.0F);
    std::vector<float> mat(std::size_t{32} * kExperts, 0.0F);

    for (const char* set_name : {"s1", "l1"}) {
        const ttiom::test::qwen4::Golden g = ttiom::test::qwen4::Golden::open(set_name);
        // Gather candidate positions: first held prefill position, last prefill position, and up to 2 decode positions.
        std::vector<std::int64_t> positions;
        for (const std::int64_t p : {std::int64_t{0}, g.n_tokens() - 1, g.n_tokens(), g.end() - 1}) {
            if (p >= 0 && p < g.end() && g.holds(0, "router.logits", p, 1) &&
                std::find(positions.begin(), positions.end(), p) == positions.end()) {
                positions.push_back(p);
            }
        }
        REQUIRE_MESSAGE(!positions.empty(), "refdata " << set_name << ": no held router.logits positions");

        std::size_t checked_rows = 0;
        for (const std::int64_t pos : positions) {
            std::array<HostPicksRecord, 40> expected_per_layer{};
            for (std::uint32_t layer = 0; layer < 40U; ++layer) {
                if (!g.holds(static_cast<int>(layer), "router.logits", pos, 1)) {
                    continue;
                }
                const auto rp = g.router_probs(static_cast<int>(layer), pos, 1);
                REQUIRE(rp.data.size() == kExperts);
                std::copy(rp.data.begin(), rp.data.end(), mat.begin());
                std::copy(zero_pad.begin(), zero_pad.end(), mat.begin() + std::ptrdiff_t(kExperts));
                ttnn::copy_to_device(
                    ttnn::Tensor::from_vector(mat, make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE)),
                    probs_dev,
                    ttnn::QueueId(0));

                const std::vector<std::uint16_t> layer_smap(
                    slot_map_host.begin() + std::ptrdiff_t(layer * kExperts),
                    slot_map_host.begin() + std::ptrdiff_t((layer + 1U) * kExperts));
                expected_per_layer[layer] = host_route_row(rp.data, layer_smap);

                const bool check_bt = (pos == positions.back()) && ((layer % 4U) == 0U);
                if (check_bt) {
                    const bool pad_last = ((layer / 4U) & 1U) != 0U;
                    const RouteTopkBTable bt{
                        .idx = idx,
                        .group_weights = gw,
                        .pad_with_last = pad_last,
                        .clear_unused_rows = true,
                    };
                    route_topk(
                        probs_dev, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.layer = layer});

                    std::vector<ttiom::HotPick> hot_picks;
                    hot_picks.reserve(kTopK);
                    for (std::size_t j = 0; j < kTopK; ++j) {
                        hot_picks.push_back(ttiom::HotPick{
                            .row = 0,
                            .slot = static_cast<std::int16_t>(expected_per_layer[layer].slot[j]),
                            .weight = expected_per_layer[layer].weight[j],
                        });
                    }
                    ttiom::devexp::CompactStage stage(static_cast<int>(kExperts), 8, /*pad_index=*/!pad_last);
                    stage.update(hot_picks);

                    const std::string tag =
                        std::string(set_name) + " pos=" + std::to_string(pos) + " L" + std::to_string(layer);
                    REQUIRE_MESSAGE(idx.to_vector<std::uint16_t>() == stage.idx(), tag << ": idx mismatch");
                    const std::vector<float> got_gw = gw.to_vector<float>();
                    for (std::uint32_t grp = 0; grp < 8U; ++grp) {
                        for (std::uint32_t r = 0; r < 32U; ++r) {
                            const std::size_t elem =
                                std::size_t{grp} * 1024U + (r < 16U ? 0U : 512U) + std::size_t{r % 16U} * 16U;
                            const std::uint32_t gb = std::bit_cast<std::uint32_t>(got_gw[std::size_t{grp} * 32U + r]);
                            const std::uint32_t eb = std::bit_cast<std::uint32_t>(stage.weight_tiles()[elem]);
                            REQUIRE_MESSAGE(
                                gb == eb,
                                tag << " gw[g=" << grp << ", r=" << r << "] got 0x" << std::hex << gb << " expected 0x"
                                    << eb << std::dec);
                        }
                    }
                } else {
                    route_topk(
                        probs_dev,
                        live_rows,
                        slot_map,
                        eligibility,
                        picks_out,
                        std::nullopt,
                        RouteTopkConfig{.layer = layer});
                }
                ++checked_rows;
            }

            // Batch readback of all 40 layers' picks_out records for this position.
            const std::vector<std::uint32_t> got_all = picks_out.to_vector<std::uint32_t>();
            for (std::uint32_t layer = 0; layer < 40U; ++layer) {
                if (!g.holds(static_cast<int>(layer), "router.logits", pos, 1)) {
                    continue;
                }
                const std::string tag =
                    std::string(set_name) + " pos=" + std::to_string(pos) + " L" + std::to_string(layer);
                check_picks_bitwise(decode_picks_words(got_all, layer), expected_per_layer[layer], tag);
            }
        }
        MESSAGE(
            "refdata " << std::string(set_name) << ": verified " << checked_rows
                       << " (layer, pos) rows with 0 bit mismatches");
        REQUIRE(checked_rows >= 40U);
    }
}

TEST_CASE("program cache reuse and zero dynamic device allocation across layers and flags") {
    const std::vector<std::uint16_t> smap_host = make_permuted_slot_map(0x7777ULL);
    const ttnn::Tensor probs_a = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE);
    const ttnn::Tensor probs_b = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE);
    const ttnn::Tensor live_rows =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{1U}, make_spec(DataType::UINT32, {1}), &device());
    const ttnn::Tensor slot_map =
        ttnn::Tensor::from_vector(smap_host, make_spec(DataType::UINT16, {kLayers, kExperts}), &device());
    const ttnn::Tensor eligibility = ttnn::Tensor::from_vector(
        std::vector<std::uint32_t>(kLayers, 1U), make_spec(DataType::UINT32, {kLayers}), &device());
    const ttnn::Tensor picks_a = make_device_tensor(DataType::UINT32, {kLayers, 1, kPicksWords});
    const ttnn::Tensor picks_b = make_device_tensor(DataType::UINT32, {kLayers, 1, kPicksWords});
    const ttnn::Tensor arow =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{3U}, make_spec(DataType::UINT32, {1}), &device());
    const ttnn::Tensor idx_a = make_device_tensor(DataType::UINT16, {1, 1, 1, 8});
    const ttnn::Tensor idx_b = make_device_tensor(DataType::UINT16, {1, 1, 1, 8});
    const ttnn::Tensor gw_a = make_device_tensor(DataType::FLOAT32, {1, 8, 32, 1}, Layout::TILE);
    const ttnn::Tensor gw_b = make_device_tensor(DataType::FLOAT32, {1, 8, 32, 1}, Layout::TILE);

    // Warm picks-only program and confirm reuse across layers, active_row, and distinct buffers.
    route_topk(probs_a, live_rows, slot_map, eligibility, picks_a, std::nullopt, RouteTopkConfig{.layer = 0});
    const std::size_t entries_picks = device().get_program_cache().num_entries();
    for (const std::uint32_t layer : {1U, 15U, 39U, 40U}) {
        route_topk(
            probs_b, live_rows, slot_map, eligibility, picks_b, std::nullopt, RouteTopkConfig{.layer = layer}, arow);
        CHECK(device().get_program_cache().num_entries() == entries_picks);
    }

    // Warm G=8 b_tables program and confirm reuse across layers, pad_with_last, clear_unused_rows, active_row, buffers.
    route_topk(
        probs_a,
        live_rows,
        slot_map,
        eligibility,
        picks_a,
        RouteTopkBTable{.idx = idx_a, .group_weights = gw_a, .pad_with_last = false, .clear_unused_rows = false},
        RouteTopkConfig{.layer = 0});
    const std::size_t entries_bt = device().get_program_cache().num_entries();
    for (const std::uint32_t layer : {0U, 17U, 39U, 40U}) {
        route_topk(
            probs_b,
            live_rows,
            slot_map,
            eligibility,
            picks_b,
            RouteTopkBTable{
                .idx = idx_b,
                .group_weights = gw_b,
                .pad_with_last = (layer & 1U) != 0U,
                .clear_unused_rows = (layer >= 17U),
            },
            RouteTopkConfig{.layer = layer},
            (layer == 40U) ? std::optional<ttnn::Tensor>{arow} : std::nullopt);
        CHECK(device().get_program_cache().num_entries() == entries_bt);
    }

    // Zero dynamic device allocation across repeated warm calls.
    ttiom::test::dense::expect_no_allocation(device(), [&] {
        for (int iter = 0; iter < 3; ++iter) {
            route_topk(probs_a, live_rows, slot_map, eligibility, picks_a, std::nullopt, RouteTopkConfig{.layer = 5});
            route_topk(
                probs_b,
                live_rows,
                slot_map,
                eligibility,
                picks_b,
                RouteTopkBTable{
                    .idx = idx_b, .group_weights = gw_b, .pad_with_last = false, .clear_unused_rows = false},
                RouteTopkConfig{.layer = 12});
            route_topk(
                probs_a,
                live_rows,
                slot_map,
                eligibility,
                picks_a,
                RouteTopkBTable{.idx = idx_a, .group_weights = gw_a, .pad_with_last = true, .clear_unused_rows = true},
                RouteTopkConfig{.layer = 40},
                arow);
        }
    });
}

TEST_CASE("trace capture and replay across changing probs, slot_map, and eligibility (0 -> 1 -> 0)") {
    ttnn::MeshDevice* const mesh = &device();
    constexpr std::uint32_t kLayerBt = 5;
    constexpr std::uint32_t kLayerPicks = 40;
    constexpr std::uint32_t kDrafterRow = 17;

    ttnn::Tensor probs_bt = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE);
    ttnn::Tensor probs_dr = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE);
    ttnn::Tensor live_rows =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{1U}, make_spec(DataType::UINT32, {1}), mesh);
    ttnn::Tensor slot_map = make_device_tensor(DataType::UINT16, {kLayers, kExperts});
    ttnn::Tensor eligibility = ttnn::Tensor::from_vector(
        std::vector<std::uint32_t>(kLayers, 0U), make_spec(DataType::UINT32, {kLayers}), mesh);
    ttnn::Tensor picks_out = make_device_tensor(DataType::UINT32, {kLayers, 1, kPicksWords});
    ttnn::Tensor arow_dr =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{kDrafterRow}, make_spec(DataType::UINT32, {1}), mesh);
    ttnn::Tensor idx = make_device_tensor(DataType::UINT16, {1, 1, 1, 8});
    ttnn::Tensor gw = make_device_tensor(DataType::FLOAT32, {1, 8, 32, 1}, Layout::TILE);

    const RouteTopkBTable bt{.idx = idx, .group_weights = gw, .pad_with_last = false, .clear_unused_rows = true};

    // Warm program cache before trace capture.
    route_topk(probs_bt, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.layer = kLayerBt});
    route_topk(
        probs_dr,
        live_rows,
        slot_map,
        eligibility,
        picks_out,
        std::nullopt,
        RouteTopkConfig{.layer = kLayerPicks},
        arow_dr);

    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    route_topk(probs_bt, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.layer = kLayerBt});
    route_topk(
        probs_dr,
        live_rows,
        slot_map,
        eligibility,
        picks_out,
        std::nullopt,
        RouteTopkConfig{.layer = kLayerPicks},
        arow_dr);
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));

    const std::vector<std::uint32_t> picks_sentinel(std::size_t{kLayers} * kPicksWords, 0xCAFEBABEU);
    const std::vector<std::uint16_t> idx_sentinel(8U, 0xBEEFU);
    const std::vector<float> gw_sentinel(8U * 32U, std::bit_cast<float>(0x41234567U));

    auto write_sentinels = [&] {
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(picks_sentinel, make_spec(DataType::UINT32, {kLayers, 1, kPicksWords})),
            picks_out,
            ttnn::QueueId(0));
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(idx_sentinel, make_spec(DataType::UINT16, {1, 1, 1, 8})), idx, ttnn::QueueId(0));
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(gw_sentinel, make_spec(DataType::FLOAT32, {1, 8, 32, 1}, Layout::TILE)),
            gw,
            ttnn::QueueId(0));
    };

    auto make_random_row = [](std::uint64_t seed) {
        SplitMix64 rng{seed};
        std::vector<float> row(kExperts);
        for (float& v : row) {
            v = rng.next_prob();
        }
        return row;
    };

    // Replay sequence: elig = 0 -> 1 (data A) -> 1 (data B) -> 0 (data C).
    struct ReplayStep {
        std::uint32_t elig;
        std::uint64_t seed;
        const char* label;
    };
    const std::array<ReplayStep, 4> steps = {{
        {.elig = 0U, .seed = 0x1001ULL, .label = "replay 0 (elig=0)"},
        {.elig = 1U, .seed = 0x2002ULL, .label = "replay 1 (elig=1, data A)"},
        {.elig = 1U, .seed = 0x3003ULL, .label = "replay 2 (elig=1, data B)"},
        {.elig = 0U, .seed = 0x4004ULL, .label = "replay 3 (elig=0, data C)"},
    }};

    for (const ReplayStep& st : steps) {
        write_sentinels();
        const std::vector<float> row_bt = make_random_row(st.seed);
        const std::vector<float> row_dr = make_random_row(st.seed + 99ULL);
        const std::vector<std::uint16_t> smap_host = make_permuted_slot_map(st.seed + 777ULL);
        std::vector<std::uint32_t> elig_host(kLayers, 0U);
        elig_host[kLayerBt] = st.elig;
        elig_host[kLayerPicks] = st.elig;

        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(
                make_probs_matrix_with_row(0U, row_bt, st.seed + 1U),
                make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE)),
            probs_bt,
            ttnn::QueueId(0));
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(
                make_probs_matrix_with_row(kDrafterRow, row_dr, st.seed + 2U),
                make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE)),
            probs_dr,
            ttnn::QueueId(0));
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(smap_host, make_spec(DataType::UINT16, {kLayers, kExperts})),
            slot_map,
            ttnn::QueueId(0));
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(elig_host, make_spec(DataType::UINT32, {kLayers})),
            eligibility,
            ttnn::QueueId(0));

        // Zero per-replay device allocations.
        ttiom::test::dense::expect_no_allocation(
            *mesh, [&] { ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), false); });

        const std::vector<std::uint32_t> got_picks = picks_out.to_vector<std::uint32_t>();
        const std::vector<std::uint16_t> got_idx = idx.to_vector<std::uint16_t>();
        const std::vector<float> got_gw = gw.to_vector<float>();

        if (st.elig == 0U) {
            REQUIRE_MESSAGE(got_picks == picks_sentinel, st.label << ": picks_out sentinel modified");
            REQUIRE_MESSAGE(got_idx == idx_sentinel, st.label << ": idx sentinel modified");
            REQUIRE_MESSAGE(
                std::memcmp(got_gw.data(), gw_sentinel.data(), gw_sentinel.size() * sizeof(float)) == 0,
                st.label << ": group_weights sentinel modified");
        } else {
            const std::vector<std::uint16_t> smap_bt(
                smap_host.begin() + std::ptrdiff_t(kLayerBt * kExperts),
                smap_host.begin() + std::ptrdiff_t((kLayerBt + 1U) * kExperts));
            const std::vector<std::uint16_t> smap_dr(
                smap_host.begin() + std::ptrdiff_t(kLayerPicks * kExperts),
                smap_host.begin() + std::ptrdiff_t((kLayerPicks + 1U) * kExperts));

            const HostPicksRecord exp_bt = host_route_row(row_bt, smap_bt);
            const HostPicksRecord exp_dr = host_route_row(row_dr, smap_dr);
            check_picks_bitwise(decode_picks_words(got_picks, kLayerBt), exp_bt, std::string(st.label) + " L5");
            check_picks_bitwise(decode_picks_words(got_picks, kLayerPicks), exp_dr, std::string(st.label) + " L40");

            std::vector<ttiom::HotPick> hot_picks;
            hot_picks.reserve(kTopK);
            for (std::size_t j = 0; j < kTopK; ++j) {
                hot_picks.push_back(ttiom::HotPick{
                    .row = 0,
                    .slot = static_cast<std::int16_t>(exp_bt.slot[j]),
                    .weight = exp_bt.weight[j],
                });
            }
            ttiom::devexp::CompactStage stage(static_cast<int>(kExperts), 8, /*pad_index=*/true);
            stage.update(hot_picks);
            REQUIRE_MESSAGE(got_idx == stage.idx(), st.label << ": idx mismatch");
            for (std::uint32_t grp = 0; grp < 8U; ++grp) {
                for (std::uint32_t r = 0; r < 32U; ++r) {
                    const std::size_t elem =
                        std::size_t{grp} * 1024U + (r < 16U ? 0U : 512U) + std::size_t{r % 16U} * 16U;
                    const std::uint32_t gb = std::bit_cast<std::uint32_t>(got_gw[std::size_t{grp} * 32U + r]);
                    const std::uint32_t eb = std::bit_cast<std::uint32_t>(stage.weight_tiles()[elem]);
                    REQUIRE_MESSAGE(
                        gb == eb,
                        st.label << " gw[g=" << grp << ", r=" << r << "] got 0x" << std::hex << gb << " expected 0x"
                                 << eb << std::dec);
                }
            }
        }
    }

    ttnn::operations::trace::release_trace(mesh, trace);
}
