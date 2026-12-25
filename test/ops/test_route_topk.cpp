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

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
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
#include "ops/dense_stream/plan.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/expert_shared.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/route_topk.hpp"

using ttiom::ops::route_topk;
using ttiom::ops::route_topk_with_shared;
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
        route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.m_live_cap = 17}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.m_live_cap = 32}),
        std::invalid_argument);

    // m_live_cap > 1 rejects active_row and mismatched picks_out.
    const ttnn::Tensor picks_cap4 = make_device_tensor(DataType::UINT32, {41, 4, 16});
    CHECK_THROWS_AS(
        route_topk(
            probs,
            live_rows,
            slot_map,
            eligibility,
            picks_cap4,
            std::nullopt,
            RouteTopkConfig{.m_live_cap = 4},
            active_row),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, slot_map, eligibility, picks_out, std::nullopt, RouteTopkConfig{.m_live_cap = 4}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        route_topk(probs, live_rows, slot_map, eligibility, picks_cap4, std::nullopt, RouteTopkConfig{.m_live_cap = 2}),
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

    // Sanity: valid calls pass validation without throwing (m_live_cap in [1, 16], G in {8, 16, 32, 64, 128}).
    CHECK_NOTHROW(
        route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, RouteTopkConfig{.layer = 40}, active_row));

    const ttnn::Tensor elig_zero =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>(41U, 0U), make_spec(DataType::UINT32, {41}), &device());
    for (const auto& [cap, g] : std::array<std::pair<std::uint32_t, std::uint32_t>, 5>{
             {{1U, 8U}, {2U, 16U}, {4U, 32U}, {8U, 64U}, {16U, 128U}}}) {
        const ttnn::Tensor picks_cap = make_device_tensor(DataType::UINT32, {41, cap, 16});
        const ttnn::Tensor idx_g = make_device_tensor(DataType::UINT16, {1, 1, 1, g});
        const ttnn::Tensor gw_g = make_device_tensor(DataType::FLOAT32, {1, g, 32, 1}, Layout::TILE);
        const RouteTopkBTable bt_g{.idx = idx_g, .group_weights = gw_g};
        CHECK_NOTHROW(route_topk(
            probs, live_rows, slot_map, elig_zero, picks_cap, bt_g, RouteTopkConfig{.layer = 5, .m_live_cap = cap}));
    }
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

HostPicksRecord decode_picks_words_row(
    const std::vector<std::uint32_t>& picks_all, std::uint32_t layer, std::uint32_t m_live_cap, std::uint32_t row) {
    const std::size_t base = (std::size_t{layer} * m_live_cap + row) * kPicksWords;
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

HostPicksRecord decode_picks_words(const std::vector<std::uint32_t>& picks_all, std::uint32_t layer) {
    return decode_picks_words_row(picks_all, layer, 1U, 0U);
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

void check_b_tables_bitwise(
    const std::vector<std::uint16_t>& got_idx,
    const std::vector<float>& got_gw,
    const std::vector<ttiom::HotPick>& hot_picks,
    std::uint32_t G,
    bool pad_with_last,
    const std::string& label,
    int slots = static_cast<int>(kExperts)) {
    ttiom::devexp::CompactStage stage(slots, static_cast<int>(G), /*pad_index=*/!pad_with_last);
    stage.update(hot_picks);

    REQUIRE_MESSAGE(got_idx == stage.idx(), label << ": b_tables.idx mismatch");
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
    check_b_tables_bitwise(idx.to_vector<std::uint16_t>(), gw.to_vector<float>(), hot_picks, G, pad_with_last, label);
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
                    const std::string tag =
                        std::string(set_name) + " pos=" + std::to_string(pos) + " L" + std::to_string(layer);
                    check_b_tables_bitwise(
                        idx.to_vector<std::uint16_t>(), gw.to_vector<float>(), hot_picks, 8U, pad_last, tag);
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

    // Multi-row program cache reuse across layers, flags, and distinct buffers (m_live_cap = 4 and 16).
    const ttnn::Tensor live4 =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{4U}, make_spec(DataType::UINT32, {1}), &device());
    const ttnn::Tensor picks4_a = make_device_tensor(DataType::UINT32, {kLayers, 4, kPicksWords});
    const ttnn::Tensor picks4_b = make_device_tensor(DataType::UINT32, {kLayers, 4, kPicksWords});
    const ttnn::Tensor idx32_a = make_device_tensor(DataType::UINT16, {1, 1, 1, 32});
    const ttnn::Tensor idx32_b = make_device_tensor(DataType::UINT16, {1, 1, 1, 32});
    const ttnn::Tensor gw32_a = make_device_tensor(DataType::FLOAT32, {1, 32, 32, 1}, Layout::TILE);
    const ttnn::Tensor gw32_b = make_device_tensor(DataType::FLOAT32, {1, 32, 32, 1}, Layout::TILE);

    route_topk(
        probs_a,
        live4,
        slot_map,
        eligibility,
        picks4_a,
        RouteTopkBTable{.idx = idx32_a, .group_weights = gw32_a, .pad_with_last = false, .clear_unused_rows = false},
        RouteTopkConfig{.layer = 0, .m_live_cap = 4});
    const std::size_t entries_bt4 = device().get_program_cache().num_entries();
    for (const std::uint32_t layer : {1U, 17U, 39U, 40U}) {
        route_topk(
            probs_b,
            live4,
            slot_map,
            eligibility,
            picks4_b,
            RouteTopkBTable{
                .idx = idx32_b,
                .group_weights = gw32_b,
                .pad_with_last = (layer & 1U) != 0U,
                .clear_unused_rows = (layer >= 17U),
            },
            RouteTopkConfig{.layer = layer, .m_live_cap = 4});
        CHECK(device().get_program_cache().num_entries() == entries_bt4);
    }

    // Zero dynamic device allocation across repeated warm calls (1-row and multi-row).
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
            route_topk(
                probs_a,
                live4,
                slot_map,
                eligibility,
                picks4_a,
                RouteTopkBTable{
                    .idx = idx32_a, .group_weights = gw32_a, .pad_with_last = false, .clear_unused_rows = false},
                RouteTopkConfig{.layer = 7, .m_live_cap = 4});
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
            check_b_tables_bitwise(got_idx, got_gw, hot_picks, 8U, /*pad_with_last=*/false, st.label);
        }
    }

    ttnn::operations::trace::release_trace(mesh, trace);
}

TEST_CASE("multi picks_out: M_live 1..16, crafted ties, inactive rows untouched, and gating") {
    const std::vector<std::uint16_t> slot_map_host = make_permuted_slot_map(0x88776655ULL);
    const ttnn::Tensor slot_map =
        ttnn::Tensor::from_vector(slot_map_host, make_spec(DataType::UINT16, {kLayers, kExperts}), &device());

    auto run_multi_picks = [&](const std::vector<float>& probs_mat,
                               std::uint32_t layer,
                               std::uint32_t m_live_cap,
                               std::uint32_t m_live,
                               const std::string& label) {
        REQUIRE(probs_mat.size() == std::size_t{32} * kExperts);
        const ttnn::Tensor probs = ttnn::Tensor::from_vector(
            probs_mat, make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE), &device());
        const ttnn::Tensor live_rows =
            ttnn::Tensor::from_vector(std::vector<std::uint32_t>{m_live}, make_spec(DataType::UINT32, {1}), &device());
        std::vector<std::uint32_t> elig_host(kLayers, 0U);
        elig_host[layer] = 1U;
        const ttnn::Tensor eligibility =
            ttnn::Tensor::from_vector(elig_host, make_spec(DataType::UINT32, {kLayers}), &device());

        const std::vector<std::uint32_t> sentinel(std::size_t{kLayers} * m_live_cap * kPicksWords, 0xA5A55A5AU);
        const ttnn::Tensor picks_out = ttnn::Tensor::from_vector(
            sentinel, make_spec(DataType::UINT32, {kLayers, m_live_cap, kPicksWords}), &device());

        route_topk(
            probs,
            live_rows,
            slot_map,
            eligibility,
            picks_out,
            std::nullopt,
            RouteTopkConfig{.layer = layer, .m_live_cap = m_live_cap});

        const std::vector<std::uint32_t> got_all = picks_out.to_vector<std::uint32_t>();
        REQUIRE(got_all.size() == sentinel.size());

        const std::vector<std::uint16_t> layer_smap(
            slot_map_host.begin() + std::ptrdiff_t(layer * kExperts),
            slot_map_host.begin() + std::ptrdiff_t((layer + 1U) * kExperts));

        for (std::uint32_t l = 0; l < kLayers; ++l) {
            for (std::uint32_t r = 0; r < m_live_cap; ++r) {
                if (l == layer && r < m_live) {
                    const std::vector<float> row_probs(
                        probs_mat.begin() + std::ptrdiff_t(r * kExperts),
                        probs_mat.begin() + std::ptrdiff_t((r + 1U) * kExperts));
                    const HostPicksRecord expected = host_route_row(row_probs, layer_smap);
                    const HostPicksRecord got = decode_picks_words_row(got_all, l, m_live_cap, r);
                    check_picks_bitwise(got, expected, label + " r=" + std::to_string(r));
                } else {
                    const std::size_t base = (std::size_t{l} * m_live_cap + r) * kPicksWords;
                    for (std::uint32_t w = 0; w < kPicksWords; ++w) {
                        REQUIRE_MESSAGE(
                            got_all[base + w] == 0xA5A55A5AU,
                            label << ": untouched slot (l=" << l << ", r=" << r << ", w=" << w << ") overwritten");
                    }
                }
            }
        }
    };

    // 1. Random matrices across M_live in {1, 2, 4, 8, 16} and caps {2, 4, 8, 16}.
    {
        SplitMix64 rng{0xF00D1234ULL};
        std::vector<float> mat(std::size_t{32} * kExperts);
        for (float& v : mat) {
            v = rng.next_prob();
        }
        for (const auto& [cap, m_live, layer] : std::array<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>, 8>{
                 {{2U, 1U, 0U},
                  {2U, 2U, 1U},
                  {4U, 1U, 3U},
                  {4U, 2U, 7U},
                  {4U, 4U, 12U},
                  {8U, 8U, 20U},
                  {16U, 4U, 31U},
                  {16U, 16U, 39U}}}) {
            run_multi_picks(mat, layer, cap, m_live, "cap=" + std::to_string(cap) + " M=" + std::to_string(m_live));
        }
    }

    // 2. Crafted multi-row exact FP32 ties, -0.0f canonicalization, subnormals, and all-equal rows.
    {
        std::vector<float> mat(std::size_t{32} * kExperts, 0.001F);
        // Row 0: adjacent ties 0..15 equal.
        for (std::size_t i = 0; i < 16; ++i) {
            mat[i] = 0.25F;
        }
        // Row 1: distant ties + boundary tie rank 8 vs rank 9.
        float* r1 = mat.data() + kExperts;
        std::fill(r1, r1 + kExperts, 0.0F);
        r1[100] = 0.9F;
        r1[200] = 0.8F;
        r1[50] = 0.7F;
        r1[150] = 0.6F;
        r1[25] = 0.5F;
        r1[175] = 0.4F;
        r1[75] = 0.3F;
        r1[19] = 0.2F;
        r1[88] = 0.2F;
        r1[240] = 0.2F;
        // Row 2: -0.0f canonicalization mixed with tiny positives.
        float* r2 = mat.data() + 2U * kExperts;
        std::fill(r2, r2 + kExperts, -0.0F);
        r2[42] = std::numeric_limits<float>::denorm_min();
        r2[200] = 1.0e-30F;
        // Row 3: all-equal 1/256.
        float* r3 = mat.data() + 3U * kExperts;
        std::fill(r3, r3 + kExperts, 1.0F / 256.0F);

        run_multi_picks(mat, 14U, 4U, 4U, "crafted multi-row ties");
    }

    // 3. Flag gating: eligibility == 0, live_rows == 0, live_rows > m_live_cap keep sentinels untouched.
    {
        const std::vector<float> mat(std::size_t{32} * kExperts, 1.0F / 256.0F);
        const ttnn::Tensor probs =
            ttnn::Tensor::from_vector(mat, make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE), &device());

        for (const auto& [cap, elig_v, live_v, tag] :
             std::array<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, const char*>, 6>{
                 {{4U, 0U, 4U, "cap4 elig==0"},
                  {4U, 1U, 0U, "cap4 live==0"},
                  {4U, 1U, 5U, "cap4 live==5"},
                  {16U, 0U, 16U, "cap16 elig==0"},
                  {16U, 1U, 0U, "cap16 live==0"},
                  {16U, 1U, 17U, "cap16 live==17"}}}) {
            std::vector<std::uint32_t> elig_host(kLayers, 1U);
            elig_host[9] = elig_v;
            const ttnn::Tensor eligibility =
                ttnn::Tensor::from_vector(elig_host, make_spec(DataType::UINT32, {kLayers}), &device());
            const ttnn::Tensor live_rows = ttnn::Tensor::from_vector(
                std::vector<std::uint32_t>{live_v}, make_spec(DataType::UINT32, {1}), &device());
            const std::vector<std::uint32_t> sentinel(std::size_t{kLayers} * cap * kPicksWords, 0xDEADBEEFU);
            const ttnn::Tensor picks_out = ttnn::Tensor::from_vector(
                sentinel, make_spec(DataType::UINT32, {kLayers, cap, kPicksWords}), &device());
            route_topk(
                probs,
                live_rows,
                slot_map,
                eligibility,
                picks_out,
                std::nullopt,
                RouteTopkConfig{.layer = 9U, .m_live_cap = cap});
            REQUIRE_MESSAGE(picks_out.to_vector<std::uint32_t>() == sentinel, tag << ": picks_out modified");
        }
    }
}

namespace {

void run_and_check_multi_b_tables(
    const std::vector<float>& probs_mat,
    const std::vector<std::uint16_t>& slot_map_host,
    std::uint32_t layer,
    std::uint32_t m_live_cap,
    std::uint32_t m_live,
    std::uint32_t G,
    bool pad_with_last,
    bool clear_unused_rows,
    const std::string& label,
    int slots_cap = static_cast<int>(kExperts)) {
    REQUIRE(probs_mat.size() == std::size_t{32} * kExperts);
    const ttnn::Tensor probs = ttnn::Tensor::from_vector(
        probs_mat, make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE), &device());
    const ttnn::Tensor live_rows =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{m_live}, make_spec(DataType::UINT32, {1}), &device());
    const ttnn::Tensor slot_map =
        ttnn::Tensor::from_vector(slot_map_host, make_spec(DataType::UINT16, {kLayers, kExperts}), &device());
    std::vector<std::uint32_t> elig_host(kLayers, 0U);
    elig_host[layer] = 1U;
    const ttnn::Tensor eligibility =
        ttnn::Tensor::from_vector(elig_host, make_spec(DataType::UINT32, {kLayers}), &device());

    const std::vector<std::uint32_t> picks_sentinel(std::size_t{kLayers} * m_live_cap * kPicksWords, 0xA5A55A5AU);
    const ttnn::Tensor picks_out = ttnn::Tensor::from_vector(
        picks_sentinel, make_spec(DataType::UINT32, {kLayers, m_live_cap, kPicksWords}), &device());
    const ttnn::Tensor idx = ttnn::Tensor::from_vector(
        std::vector<std::uint16_t>(G, 0xBEEFU), make_spec(DataType::UINT16, {1, 1, 1, G}), &device());

    const float dirty_val = std::bit_cast<float>(0x41234567U);
    std::vector<float> gw_init(std::size_t{G} * 32U, clear_unused_rows ? dirty_val : 0.0F);
    if (!clear_unused_rows) {
        for (std::uint32_t g = 0; g < G; ++g) {
            for (std::uint32_t r = 0; r < m_live_cap; ++r) {
                gw_init[std::size_t{g} * 32U + r] = dirty_val;
            }
        }
    }
    const ttnn::Tensor gw =
        ttnn::Tensor::from_vector(gw_init, make_spec(DataType::FLOAT32, {1, G, 32, 1}, Layout::TILE), &device());

    const RouteTopkBTable bt{
        .idx = idx,
        .group_weights = gw,
        .pad_with_last = pad_with_last,
        .clear_unused_rows = clear_unused_rows,
    };
    route_topk(
        probs,
        live_rows,
        slot_map,
        eligibility,
        picks_out,
        bt,
        RouteTopkConfig{.layer = layer, .m_live_cap = m_live_cap});

    const std::vector<std::uint32_t> got_picks = picks_out.to_vector<std::uint32_t>();
    const std::vector<std::uint16_t> layer_smap(
        slot_map_host.begin() + std::ptrdiff_t(layer * kExperts),
        slot_map_host.begin() + std::ptrdiff_t((layer + 1U) * kExperts));

    std::vector<ttiom::HotPick> hot_picks;
    hot_picks.reserve(std::size_t{m_live} * kTopK);
    for (std::uint32_t r = 0; r < m_live; ++r) {
        const std::vector<float> row_probs(
            probs_mat.begin() + std::ptrdiff_t(r * kExperts), probs_mat.begin() + std::ptrdiff_t((r + 1U) * kExperts));
        const HostPicksRecord expected = host_route_row(row_probs, layer_smap);
        check_picks_bitwise(
            decode_picks_words_row(got_picks, layer, m_live_cap, r), expected, label + " r=" + std::to_string(r));
        for (std::size_t j = 0; j < kTopK; ++j) {
            hot_picks.push_back(ttiom::HotPick{
                .row = static_cast<int>(r),
                .slot = static_cast<std::int16_t>(expected.slot[j]),
                .weight = expected.weight[j],
            });
        }
    }
    check_b_tables_bitwise(
        idx.to_vector<std::uint16_t>(), gw.to_vector<float>(), hot_picks, G, pad_with_last, label, slots_cap);
}

}  // namespace

TEST_CASE("multi b_tables: union, overlaps, worst-case 128, pad_with_last, slot>=256, OOB guard, gating, and refdata") {
    const std::vector<std::uint16_t> slot_map_host = make_permuted_slot_map(0x2468ACE0ULL);

    // 1. M_live in {1, 2, 4, 8, 16} with matching buckets G in {8, 16, 32, 64, 128} and both pad/clear modes.
    {
        SplitMix64 rng{0x13579BDFULL};
        std::vector<float> mat(std::size_t{32} * kExperts);
        for (float& v : mat) {
            v = rng.next_prob();
        }
        for (const auto& [cap, m_live, G] : std::array<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>, 6>{
                 {{1U, 1U, 8U}, {2U, 2U, 16U}, {4U, 4U, 32U}, {8U, 8U, 64U}, {16U, 16U, 128U}, {16U, 1U, 128U}}}) {
            for (const bool pad_last : {false, true}) {
                const bool clear = pad_last;
                run_and_check_multi_b_tables(
                    mat,
                    slot_map_host,
                    /*layer=*/(cap + G) % 40U,
                    cap,
                    m_live,
                    G,
                    pad_last,
                    clear,
                    "random cap=" + std::to_string(cap) + " M=" + std::to_string(m_live) + " G=" + std::to_string(G) +
                        " pad=" + std::to_string(pad_last));
            }
        }
    }

    // 2. Full overlap (all rows pick identical 8 experts -> |U| == 8 padded to G) & partial overlap.
    {
        SplitMix64 rng{0xAAAA5555ULL};
        std::vector<float> base_row(kExperts);
        for (float& v : base_row) {
            v = rng.next_prob();
        }
        std::vector<float> same_mat(std::size_t{32} * kExperts, 0.0F);
        for (std::uint32_t r = 0; r < 16U; ++r) {
            // Scale each row slightly differently so weights differ while top-8 IDs match identically.
            const float scale = 1.0F + 0.03F * static_cast<float>(r);
            for (std::uint32_t c = 0; c < kExperts; ++c) {
                same_mat[std::size_t{r} * kExperts + c] = base_row[c] * scale;
            }
        }
        for (const bool pad_last : {false, true}) {
            run_and_check_multi_b_tables(
                same_mat,
                slot_map_host,
                5U,
                4U,
                4U,
                32U,
                pad_last,
                /*clear_unused_rows=*/false,
                "full-overlap M=4 G=32 pad=" + std::to_string(pad_last));
            run_and_check_multi_b_tables(
                same_mat,
                slot_map_host,
                6U,
                16U,
                16U,
                128U,
                pad_last,
                /*clear_unused_rows=*/true,
                "full-overlap M=16 G=128 pad=" + std::to_string(pad_last));
        }

        // Partial overlap: 4 rows share experts 0..3 and pick disjoint 4 experts each -> |U| == 20.
        std::vector<float> partial_mat(std::size_t{32} * kExperts, 1e-4F);
        for (std::uint32_t r = 0; r < 4U; ++r) {
            float* row = partial_mat.data() + std::size_t{r} * kExperts;
            for (std::uint32_t j = 0; j < 4U; ++j) {
                row[j] = 0.9F - 0.05F * static_cast<float>(j) + 0.001F * static_cast<float>(r);
                row[10U + r * 4U + j] = 0.5F - 0.05F * static_cast<float>(j);
            }
        }
        run_and_check_multi_b_tables(
            partial_mat,
            slot_map_host,
            7U,
            4U,
            4U,
            32U,
            /*pad_with_last=*/false,
            /*clear_unused_rows=*/false,
            "partial-overlap M=4 |U|=20 G=32");
    }

    // 3. Worst-case min(128, 8 * M_live) distinct experts across rows, including M_live=16, |U|=128, G=128.
    {
        std::vector<float> disjoint_mat(std::size_t{32} * kExperts, 1e-6F);
        for (std::uint32_t r = 0; r < 16U; ++r) {
            float* row = disjoint_mat.data() + std::size_t{r} * kExperts;
            for (std::uint32_t j = 0; j < 8U; ++j) {
                row[r * 8U + j] = 1.0F - 0.04F * static_cast<float>(j) - 0.001F * static_cast<float>(r);
            }
        }
        for (const auto& [m_live, G] :
             std::array<std::pair<std::uint32_t, std::uint32_t>, 4>{{{2U, 16U}, {4U, 32U}, {8U, 64U}, {16U, 128U}}}) {
            run_and_check_multi_b_tables(
                disjoint_mat,
                slot_map_host,
                15U,
                m_live,
                m_live,
                G,
                /*pad_with_last=*/false,
                /*clear_unused_rows=*/false,
                "worst-case M=" + std::to_string(m_live) + " |U|=" + std::to_string(G) + " G=" + std::to_string(G));
        }
        run_and_check_multi_b_tables(
            disjoint_mat,
            slot_map_host,
            16U,
            16U,
            16U,
            128U,
            /*pad_with_last=*/true,
            /*clear_unused_rows=*/true,
            "worst-case M=16 |U|=128 G=128 pad=last clear=1");

        // 4. |U| > G OOB guard: M_live=4 picks 32 distinct slots with G=16 -> first 16 ascending slots only, no OOB.
        {
            constexpr std::uint32_t kLayer = 17U;
            constexpr std::uint32_t kCap = 4U;
            constexpr std::uint32_t kG = 16U;
            const ttnn::Tensor probs = ttnn::Tensor::from_vector(
                disjoint_mat, make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE), &device());
            const ttnn::Tensor live_rows = ttnn::Tensor::from_vector(
                std::vector<std::uint32_t>{kCap}, make_spec(DataType::UINT32, {1}), &device());
            const ttnn::Tensor slot_map =
                ttnn::Tensor::from_vector(slot_map_host, make_spec(DataType::UINT16, {kLayers, kExperts}), &device());
            std::vector<std::uint32_t> elig_host(kLayers, 0U);
            elig_host[kLayer] = 1U;
            const ttnn::Tensor eligibility =
                ttnn::Tensor::from_vector(elig_host, make_spec(DataType::UINT32, {kLayers}), &device());
            const ttnn::Tensor picks_out = make_device_tensor(DataType::UINT32, {kLayers, kCap, kPicksWords});
            const ttnn::Tensor idx = ttnn::Tensor::from_vector(
                std::vector<std::uint16_t>(kG, 0xBEEFU), make_spec(DataType::UINT16, {1, 1, 1, kG}), &device());
            const ttnn::Tensor gw = ttnn::Tensor::from_vector(
                std::vector<float>(std::size_t{kG} * 32U, 0.0F),
                make_spec(DataType::FLOAT32, {1, kG, 32, 1}, Layout::TILE),
                &device());
            route_topk(
                probs,
                live_rows,
                slot_map,
                eligibility,
                picks_out,
                RouteTopkBTable{.idx = idx, .group_weights = gw, .pad_with_last = false, .clear_unused_rows = true},
                RouteTopkConfig{.layer = kLayer, .m_live_cap = kCap});

            const std::vector<std::uint16_t> layer_smap(
                slot_map_host.begin() + std::ptrdiff_t(kLayer * kExperts),
                slot_map_host.begin() + std::ptrdiff_t((kLayer + 1U) * kExperts));
            std::vector<std::uint16_t> all_slots;
            std::vector<std::tuple<std::uint32_t, std::uint16_t, float>> all_picks;
            for (std::uint32_t r = 0; r < kCap; ++r) {
                const std::vector<float> rp(
                    disjoint_mat.begin() + std::ptrdiff_t(r * kExperts),
                    disjoint_mat.begin() + std::ptrdiff_t((r + 1U) * kExperts));
                const HostPicksRecord exp = host_route_row(rp, layer_smap);
                for (std::size_t j = 0; j < kTopK; ++j) {
                    all_slots.push_back(exp.slot[j]);
                    all_picks.emplace_back(r, exp.slot[j], exp.weight[j]);
                }
            }
            std::sort(all_slots.begin(), all_slots.end());
            all_slots.erase(std::unique(all_slots.begin(), all_slots.end()), all_slots.end());
            REQUIRE(all_slots.size() == 32U);
            const std::vector<std::uint16_t> exp_idx(all_slots.begin(), all_slots.begin() + kG);
            REQUIRE(idx.to_vector<std::uint16_t>() == exp_idx);

            std::vector<float> exp_gw(std::size_t{kG} * 32U, 0.0F);
            for (const auto& [r, s, w] : all_picks) {
                const auto it = std::lower_bound(exp_idx.begin(), exp_idx.end(), s);
                if (it != exp_idx.end() && *it == s) {
                    const std::size_t g = static_cast<std::size_t>(it - exp_idx.begin());
                    exp_gw[g * 32U + r] = w;
                }
            }
            const std::vector<float> got_gw = gw.to_vector<float>();
            REQUIRE(got_gw.size() == exp_gw.size());
            REQUIRE(std::memcmp(got_gw.data(), exp_gw.data(), exp_gw.size() * sizeof(float)) == 0);
        }
    }

    // 5. General fallback path (slot >= 256) with exact CompactStage parity.
    {
        std::vector<std::uint16_t> hi_smap(std::size_t{kLayers} * kExperts);
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            for (std::uint32_t e = 0; e < kExperts; ++e) {
                hi_smap[std::size_t{l} * kExperts + e] = static_cast<std::uint16_t>(300U + ((e * 17U + l) % kExperts));
            }
        }
        SplitMix64 rng{0x51075107ULL};
        std::vector<float> mat(std::size_t{32} * kExperts);
        for (float& v : mat) {
            v = rng.next_prob();
        }
        for (const bool pad_last : {false, true}) {
            run_and_check_multi_b_tables(
                mat,
                hi_smap,
                4U,
                4U,
                4U,
                32U,
                pad_last,
                /*clear_unused_rows=*/true,
                "slot>=256 fallback pad=" + std::to_string(pad_last),
                /*slots_cap=*/600);
        }
    }

    // 6. Crafted exact FP32 ties across multiple rows with b_tables.
    {
        std::vector<float> mat(std::size_t{32} * kExperts, 0.001F);
        for (std::uint32_t r = 0; r < 4U; ++r) {
            float* row = mat.data() + std::size_t{r} * kExperts;
            for (std::size_t i = 0; i < 12; ++i) {
                row[r * 4U + i] = 0.25F;
            }
        }
        run_and_check_multi_b_tables(
            mat,
            slot_map_host,
            22U,
            4U,
            4U,
            32U,
            /*pad_with_last=*/false,
            /*clear_unused_rows=*/false,
            "multi-row ties b_tables");
    }

    // 7. Flag gating with b_tables populated across M_live in {4, 16}.
    {
        const std::vector<float> mat(std::size_t{32} * kExperts, 1.0F / 256.0F);
        const ttnn::Tensor probs =
            ttnn::Tensor::from_vector(mat, make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE), &device());
        const ttnn::Tensor slot_map =
            ttnn::Tensor::from_vector(slot_map_host, make_spec(DataType::UINT16, {kLayers, kExperts}), &device());

        for (const auto& [cap, G, elig_v, live_v, tag] :
             std::array<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, const char*>, 4>{
                 {{4U, 32U, 0U, 4U, "cap4 elig==0"},
                  {16U, 128U, 0U, 16U, "cap16 elig==0"},
                  {4U, 32U, 1U, 0U, "cap4 live==0"},
                  {16U, 128U, 1U, 17U, "cap16 live==17"}}}) {
            std::vector<std::uint32_t> elig_host(kLayers, 1U);
            elig_host[8] = elig_v;
            const ttnn::Tensor eligibility =
                ttnn::Tensor::from_vector(elig_host, make_spec(DataType::UINT32, {kLayers}), &device());
            const ttnn::Tensor live_rows = ttnn::Tensor::from_vector(
                std::vector<std::uint32_t>{live_v}, make_spec(DataType::UINT32, {1}), &device());
            const std::vector<std::uint32_t> picks_sentinel(std::size_t{kLayers} * cap * kPicksWords, 0xDEADBEEFU);
            const std::vector<std::uint16_t> idx_sentinel(G, 0xCAFEU);
            const std::vector<float> gw_sentinel(std::size_t{G} * 32U, std::bit_cast<float>(0x41234567U));
            const ttnn::Tensor picks_out = ttnn::Tensor::from_vector(
                picks_sentinel, make_spec(DataType::UINT32, {kLayers, cap, kPicksWords}), &device());
            const ttnn::Tensor idx =
                ttnn::Tensor::from_vector(idx_sentinel, make_spec(DataType::UINT16, {1, 1, 1, G}), &device());
            const ttnn::Tensor gw = ttnn::Tensor::from_vector(
                gw_sentinel, make_spec(DataType::FLOAT32, {1, G, 32, 1}, Layout::TILE), &device());
            route_topk(
                probs,
                live_rows,
                slot_map,
                eligibility,
                picks_out,
                RouteTopkBTable{.idx = idx, .group_weights = gw, .pad_with_last = false, .clear_unused_rows = true},
                RouteTopkConfig{.layer = 8U, .m_live_cap = cap});
            REQUIRE_MESSAGE(picks_out.to_vector<std::uint32_t>() == picks_sentinel, tag << ": picks_out modified");
            REQUIRE_MESSAGE(idx.to_vector<std::uint16_t>() == idx_sentinel, tag << ": idx modified");
            const std::vector<float> got_gw = gw.to_vector<float>();
            REQUIRE_MESSAGE(
                std::memcmp(got_gw.data(), gw_sentinel.data(), gw_sentinel.size() * sizeof(float)) == 0,
                tag << ": group_weights modified");
        }
    }

    // 8. Multi-row refdata check on s1 and l1 router_probs packed across rows 0..3.
    for (const char* set_name : {"s1", "l1"}) {
        const ttiom::test::qwen4::Golden g = ttiom::test::qwen4::Golden::open(set_name);
        std::vector<std::int64_t> positions;
        for (std::int64_t p = 0; p < g.end() && positions.size() < 4U; ++p) {
            if (g.holds(0, "router.logits", p, 1)) {
                positions.push_back(p);
            }
        }
        REQUIRE(positions.size() >= 2U);
        const auto m_live = static_cast<std::uint32_t>(positions.size());
        for (const std::uint32_t layer : {0U, 19U, 39U}) {
            std::vector<float> mat(std::size_t{32} * kExperts, 0.0F);
            for (std::uint32_t r = 0; r < m_live; ++r) {
                const auto rp = g.router_probs(static_cast<int>(layer), positions[r], 1);
                REQUIRE(rp.data.size() == kExperts);
                std::copy(rp.data.begin(), rp.data.end(), mat.begin() + std::ptrdiff_t(r * kExperts));
            }
            run_and_check_multi_b_tables(
                mat,
                slot_map_host,
                layer,
                4U,
                m_live,
                32U,
                /*pad_with_last=*/(layer == 19U),
                /*clear_unused_rows=*/true,
                std::string("refdata-") + set_name + " L" + std::to_string(layer));
        }
    }
}

TEST_CASE("stale-row safety: >16 to <=16 transition clears face-2 rows [16, 32) when clear_unused_rows=true") {
    const std::vector<std::uint16_t> slot_map_host = make_permuted_slot_map(0x98765432ULL);
    SplitMix64 rng{0x57A1E000ULL};
    std::vector<float> mat(std::size_t{32} * kExperts);
    for (float& v : mat) {
        v = rng.next_prob();
    }

    const ttnn::Tensor probs =
        ttnn::Tensor::from_vector(mat, make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE), &device());
    const ttnn::Tensor slot_map =
        ttnn::Tensor::from_vector(slot_map_host, make_spec(DataType::UINT16, {kLayers, kExperts}), &device());
    const ttnn::Tensor eligibility = ttnn::Tensor::from_vector(
        std::vector<std::uint32_t>(kLayers, 1U), make_spec(DataType::UINT32, {kLayers}), &device());

    const float dirty_val = std::bit_cast<float>(0x41234567U);
    for (const auto& [cap, m_live, G] : std::array<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>, 5>{
             {{1U, 1U, 8U}, {4U, 4U, 32U}, {16U, 16U, 128U}, {16U, 4U, 128U}, {4U, 1U, 32U}}}) {
        const ttnn::Tensor live_rows =
            ttnn::Tensor::from_vector(std::vector<std::uint32_t>{m_live}, make_spec(DataType::UINT32, {1}), &device());
        const ttnn::Tensor picks_out = make_device_tensor(DataType::UINT32, {kLayers, cap, kPicksWords});
        const ttnn::Tensor idx = make_device_tensor(DataType::UINT16, {1, 1, 1, G});
        const ttnn::Tensor gw = ttnn::Tensor::from_vector(
            std::vector<float>(std::size_t{G} * 32U, dirty_val),
            make_spec(DataType::FLOAT32, {1, G, 32, 1}, Layout::TILE),
            &device());

        const std::uint32_t layer = 3U;
        route_topk(
            probs,
            live_rows,
            slot_map,
            eligibility,
            picks_out,
            RouteTopkBTable{.idx = idx, .group_weights = gw, .pad_with_last = false, .clear_unused_rows = true},
            RouteTopkConfig{.layer = layer, .m_live_cap = cap});

        const std::vector<float> got_gw = gw.to_vector<float>();
        REQUIRE(got_gw.size() == std::size_t{G} * 32U);
        // Every unused row [M_live, 32) including face-2 rows [16, 32) must be exact +0.0f (0x00000000).
        for (std::uint32_t g = 0; g < G; ++g) {
            for (std::uint32_t r = m_live; r < 32U; ++r) {
                const std::uint32_t bits = std::bit_cast<std::uint32_t>(got_gw[std::size_t{g} * 32U + r]);
                REQUIRE_MESSAGE(
                    bits == 0x00000000U,
                    "cap=" << cap << " M=" << m_live << " G=" << G << " stale row (g=" << g << ", r=" << r
                           << ") bits=0x" << std::hex << bits << std::dec);
            }
        }

        const std::vector<std::uint16_t> layer_smap(
            slot_map_host.begin() + std::ptrdiff_t(layer * kExperts),
            slot_map_host.begin() + std::ptrdiff_t((layer + 1U) * kExperts));
        std::vector<ttiom::HotPick> hot_picks;
        for (std::uint32_t r = 0; r < m_live; ++r) {
            const std::vector<float> rp(
                mat.begin() + std::ptrdiff_t(r * kExperts), mat.begin() + std::ptrdiff_t((r + 1U) * kExperts));
            const HostPicksRecord exp = host_route_row(rp, layer_smap);
            for (std::size_t j = 0; j < kTopK; ++j) {
                hot_picks.push_back(ttiom::HotPick{
                    .row = static_cast<int>(r),
                    .slot = static_cast<std::int16_t>(exp.slot[j]),
                    .weight = exp.weight[j],
                });
            }
        }
        check_b_tables_bitwise(
            idx.to_vector<std::uint16_t>(),
            got_gw,
            hot_picks,
            G,
            /*pad_with_last=*/false,
            "stale clear=1 cap=" + std::to_string(cap) + " M=" + std::to_string(m_live));
    }

    // Also verify clear_unused_rows = false zeroes [0, m_live_cap) while leaving [m_live_cap, 32) untouched.
    {
        constexpr std::uint32_t kCap = 4U;
        constexpr std::uint32_t kMLive = 2U;
        constexpr std::uint32_t kG = 32U;
        const float keep_marker = std::bit_cast<float>(0x3F800000U);
        std::vector<float> gw_init(std::size_t{kG} * 32U, keep_marker);
        for (std::uint32_t g = 0; g < kG; ++g) {
            for (std::uint32_t r = 0; r < kCap; ++r) {
                gw_init[std::size_t{g} * 32U + r] = dirty_val;
            }
        }
        const ttnn::Tensor live_rows =
            ttnn::Tensor::from_vector(std::vector<std::uint32_t>{kMLive}, make_spec(DataType::UINT32, {1}), &device());
        const ttnn::Tensor picks_out = make_device_tensor(DataType::UINT32, {kLayers, kCap, kPicksWords});
        const ttnn::Tensor idx = make_device_tensor(DataType::UINT16, {1, 1, 1, kG});
        const ttnn::Tensor gw =
            ttnn::Tensor::from_vector(gw_init, make_spec(DataType::FLOAT32, {1, kG, 32, 1}, Layout::TILE), &device());
        route_topk(
            probs,
            live_rows,
            slot_map,
            eligibility,
            picks_out,
            RouteTopkBTable{.idx = idx, .group_weights = gw, .pad_with_last = false, .clear_unused_rows = false},
            RouteTopkConfig{.layer = 3U, .m_live_cap = kCap});
        const std::vector<float> got_gw = gw.to_vector<float>();
        for (std::uint32_t g = 0; g < kG; ++g) {
            for (std::uint32_t r = kMLive; r < kCap; ++r) {
                REQUIRE(std::bit_cast<std::uint32_t>(got_gw[std::size_t{g} * 32U + r]) == 0x00000000U);
            }
            for (std::uint32_t r = kCap; r < 32U; ++r) {
                REQUIRE(std::bit_cast<std::uint32_t>(got_gw[std::size_t{g} * 32U + r]) == 0x3F800000U);
            }
        }
    }
}

TEST_CASE("multi-row trace capture and replay with dynamic live_rows transitions") {
    ttnn::MeshDevice* const mesh = &device();
    constexpr std::uint32_t kLayer = 11U;

    struct DynStep {
        std::uint32_t m_live;
        std::uint32_t elig;
        std::uint64_t seed;
        bool pre_dirty_face2;
        const char* label;
    };

    auto run_trace_seq = [&](std::uint32_t cap,
                             std::uint32_t G,
                             bool clear_unused_rows,
                             const std::vector<DynStep>& steps) {
        ttnn::Tensor probs = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE);
        ttnn::Tensor live_rows =
            ttnn::Tensor::from_vector(std::vector<std::uint32_t>{1U}, make_spec(DataType::UINT32, {1}), mesh);
        ttnn::Tensor slot_map = make_device_tensor(DataType::UINT16, {kLayers, kExperts});
        ttnn::Tensor eligibility = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>(kLayers, 0U), make_spec(DataType::UINT32, {kLayers}), mesh);
        ttnn::Tensor picks_out = make_device_tensor(DataType::UINT32, {kLayers, cap, kPicksWords});
        ttnn::Tensor idx = make_device_tensor(DataType::UINT16, {1, 1, 1, G});
        ttnn::Tensor gw = ttnn::Tensor::from_vector(
            std::vector<float>(std::size_t{G} * 32U, 0.0F),
            make_spec(DataType::FLOAT32, {1, G, 32, 1}, Layout::TILE),
            mesh);

        // Separate eager outputs to confirm trace replay == eager == host reference bitwise.
        ttnn::Tensor eager_picks = make_device_tensor(DataType::UINT32, {kLayers, cap, kPicksWords});
        ttnn::Tensor eager_idx = make_device_tensor(DataType::UINT16, {1, 1, 1, G});
        ttnn::Tensor eager_gw = ttnn::Tensor::from_vector(
            std::vector<float>(std::size_t{G} * 32U, 0.0F),
            make_spec(DataType::FLOAT32, {1, G, 32, 1}, Layout::TILE),
            mesh);

        const RouteTopkBTable bt{
            .idx = idx, .group_weights = gw, .pad_with_last = false, .clear_unused_rows = clear_unused_rows};
        const RouteTopkBTable eager_bt{
            .idx = eager_idx,
            .group_weights = eager_gw,
            .pad_with_last = false,
            .clear_unused_rows = clear_unused_rows};
        const RouteTopkConfig cfg{.layer = kLayer, .m_live_cap = cap};

        // Warm program cache before trace capture.
        route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, cfg);

        const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
        route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, cfg);
        ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));

        const std::vector<std::uint32_t> picks_sentinel(std::size_t{kLayers} * cap * kPicksWords, 0xCAFEBABEU);
        const std::vector<std::uint16_t> idx_sentinel(G, 0xBEEFU);
        const std::vector<float> gw_sentinel(std::size_t{G} * 32U, std::bit_cast<float>(0x41234567U));

        for (const DynStep& st : steps) {
            SplitMix64 rng{st.seed};
            std::vector<float> mat(std::size_t{32} * kExperts);
            for (float& v : mat) {
                v = rng.next_prob();
            }
            const std::vector<std::uint16_t> smap_host = make_permuted_slot_map(st.seed + 555ULL);
            std::vector<std::uint32_t> elig_host(kLayers, 0U);
            elig_host[kLayer] = st.elig;

            if (st.elig == 0U || st.pre_dirty_face2) {
                ttnn::copy_to_device(
                    ttnn::Tensor::from_vector(gw_sentinel, make_spec(DataType::FLOAT32, {1, G, 32, 1}, Layout::TILE)),
                    gw,
                    ttnn::QueueId(0));
                ttnn::copy_to_device(
                    ttnn::Tensor::from_vector(gw_sentinel, make_spec(DataType::FLOAT32, {1, G, 32, 1}, Layout::TILE)),
                    eager_gw,
                    ttnn::QueueId(0));
            }
            if (st.elig == 0U) {
                ttnn::copy_to_device(
                    ttnn::Tensor::from_vector(picks_sentinel, make_spec(DataType::UINT32, {kLayers, cap, kPicksWords})),
                    picks_out,
                    ttnn::QueueId(0));
                ttnn::copy_to_device(
                    ttnn::Tensor::from_vector(idx_sentinel, make_spec(DataType::UINT16, {1, 1, 1, G})),
                    idx,
                    ttnn::QueueId(0));
            }

            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(mat, make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE)),
                probs,
                ttnn::QueueId(0));
            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(std::vector<std::uint32_t>{st.m_live}, make_spec(DataType::UINT32, {1})),
                live_rows,
                ttnn::QueueId(0));
            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(smap_host, make_spec(DataType::UINT16, {kLayers, kExperts})),
                slot_map,
                ttnn::QueueId(0));
            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(elig_host, make_spec(DataType::UINT32, {kLayers})),
                eligibility,
                ttnn::QueueId(0));

            ttiom::test::dense::expect_no_allocation(
                *mesh, [&] { ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), false); });

            const std::vector<std::uint32_t> got_picks = picks_out.to_vector<std::uint32_t>();
            const std::vector<std::uint16_t> got_idx = idx.to_vector<std::uint16_t>();
            const std::vector<float> got_gw = gw.to_vector<float>();

            if (st.elig == 0U) {
                REQUIRE_MESSAGE(got_picks == picks_sentinel, st.label << ": picks_out modified");
                REQUIRE_MESSAGE(got_idx == idx_sentinel, st.label << ": idx modified");
                REQUIRE_MESSAGE(
                    std::memcmp(got_gw.data(), gw_sentinel.data(), gw_sentinel.size() * sizeof(float)) == 0,
                    st.label << ": gw modified");
                // Restore zero gw for subsequent clear_unused_rows=false active steps.
                if (!clear_unused_rows) {
                    ttnn::copy_to_device(
                        ttnn::Tensor::from_vector(
                            std::vector<float>(std::size_t{G} * 32U, 0.0F),
                            make_spec(DataType::FLOAT32, {1, G, 32, 1}, Layout::TILE)),
                        gw,
                        ttnn::QueueId(0));
                    ttnn::copy_to_device(
                        ttnn::Tensor::from_vector(
                            std::vector<float>(std::size_t{G} * 32U, 0.0F),
                            make_spec(DataType::FLOAT32, {1, G, 32, 1}, Layout::TILE)),
                        eager_gw,
                        ttnn::QueueId(0));
                }
            } else {
                // Compare bitwise against eager execution AND independent host reference.
                route_topk(probs, live_rows, slot_map, eligibility, eager_picks, eager_bt, cfg);
                const std::vector<std::uint32_t> exp_eager_picks = eager_picks.to_vector<std::uint32_t>();
                const std::vector<std::uint16_t> exp_eager_idx = eager_idx.to_vector<std::uint16_t>();
                const std::vector<float> exp_eager_gw = eager_gw.to_vector<float>();

                REQUIRE_MESSAGE(got_idx == exp_eager_idx, st.label << ": trace idx != eager idx");
                REQUIRE_MESSAGE(
                    std::memcmp(got_gw.data(), exp_eager_gw.data(), got_gw.size() * sizeof(float)) == 0,
                    st.label << ": trace gw != eager gw");

                const std::vector<std::uint16_t> layer_smap(
                    smap_host.begin() + std::ptrdiff_t(kLayer * kExperts),
                    smap_host.begin() + std::ptrdiff_t((kLayer + 1U) * kExperts));
                std::vector<ttiom::HotPick> hot_picks;
                hot_picks.reserve(std::size_t{st.m_live} * kTopK);
                for (std::uint32_t r = 0; r < st.m_live; ++r) {
                    const std::size_t base = (std::size_t{kLayer} * cap + r) * kPicksWords;
                    for (std::uint32_t w = 0; w < kPicksWords; ++w) {
                        REQUIRE_MESSAGE(
                            got_picks[base + w] == exp_eager_picks[base + w],
                            st.label << " r=" << r << " w=" << w << ": trace picks != eager picks");
                    }
                    const std::vector<float> rp(
                        mat.begin() + std::ptrdiff_t(r * kExperts), mat.begin() + std::ptrdiff_t((r + 1U) * kExperts));
                    const HostPicksRecord exp = host_route_row(rp, layer_smap);
                    check_picks_bitwise(
                        decode_picks_words_row(got_picks, kLayer, cap, r),
                        exp,
                        std::string(st.label) + " r=" + std::to_string(r));
                    for (std::size_t j = 0; j < kTopK; ++j) {
                        hot_picks.push_back(ttiom::HotPick{
                            .row = static_cast<int>(r),
                            .slot = static_cast<std::int16_t>(exp.slot[j]),
                            .weight = exp.weight[j],
                        });
                    }
                }
                check_b_tables_bitwise(got_idx, got_gw, hot_picks, G, /*pad_with_last=*/false, st.label);
            }
        }

        ttnn::operations::trace::release_trace(mesh, trace);
    };

    // 1. m_live_cap = 4, G = 32: 1 -> 4 -> 2 -> 1 (plus elig = 0 -> 3), without clearing rows [4, 32).
    run_trace_seq(
        4U,
        32U,
        /*clear_unused_rows=*/false,
        {
            {.m_live = 1U, .elig = 1U, .seed = 0x101ULL, .pre_dirty_face2 = false, .label = "cap4 M=1"},
            {.m_live = 4U, .elig = 1U, .seed = 0x202ULL, .pre_dirty_face2 = false, .label = "cap4 M=4"},
            {.m_live = 2U, .elig = 1U, .seed = 0x303ULL, .pre_dirty_face2 = false, .label = "cap4 M=2"},
            {.m_live = 1U, .elig = 1U, .seed = 0x404ULL, .pre_dirty_face2 = false, .label = "cap4 M=1 again"},
            {.m_live = 4U, .elig = 0U, .seed = 0x505ULL, .pre_dirty_face2 = false, .label = "cap4 elig=0"},
            {.m_live = 3U, .elig = 1U, .seed = 0x606ULL, .pre_dirty_face2 = false, .label = "cap4 M=3"},
        });

    // 2. m_live_cap = 16, G = 128: 1 -> 8 -> 16 -> 4 (plus elig = 0 -> 1), with clear_unused_rows = true.
    run_trace_seq(
        16U,
        128U,
        /*clear_unused_rows=*/true,
        {
            {.m_live = 1U, .elig = 1U, .seed = 0x707ULL, .pre_dirty_face2 = true, .label = "cap16 M=1"},
            {.m_live = 8U, .elig = 1U, .seed = 0x808ULL, .pre_dirty_face2 = false, .label = "cap16 M=8"},
            {.m_live = 16U, .elig = 1U, .seed = 0x909ULL, .pre_dirty_face2 = false, .label = "cap16 M=16"},
            {.m_live = 4U, .elig = 1U, .seed = 0xA0AULL, .pre_dirty_face2 = true, .label = "cap16 M=4"},
            {.m_live = 16U, .elig = 0U, .seed = 0xB0BULL, .pre_dirty_face2 = false, .label = "cap16 elig=0"},
            {.m_live = 1U, .elig = 1U, .seed = 0xC0CULL, .pre_dirty_face2 = true, .label = "cap16 M=1 end"},
        });
}

namespace {

std::vector<float> make_deterministic_floats(std::size_t n, std::uint64_t seed, float scale = 0.08F) {
    SplitMix64 rng{seed};
    std::vector<float> v(n);
    for (float& x : v) {
        const std::uint32_t u = static_cast<std::uint32_t>(rng.next() & 0xFFFFU);
        x = (static_cast<float>(u) / 32768.0F - 1.0F) * scale;
    }
    return v;
}

ttnn::Tensor make_tile_tensor(
    const std::vector<float>& vals,
    std::uint32_t rows,
    std::uint32_t cols,
    DataType dt,
    const MemoryConfig& mc = kDram) {
    ttnn::Tensor t = ttnn::Tensor::from_vector(
        vals, make_spec(DataType::FLOAT32, {1U, 1U, rows, cols}, Layout::TILE, kDram), &device());
    if (dt != DataType::FLOAT32) {
        t = ttnn::typecast(t, dt);
    }
    if (mc != kDram) {
        t = ttnn::to_memory_config(t, mc);
    }
    return t;
}

std::vector<std::byte> extract_raw_tile_bytes(const ttnn::Tensor& t) {
    const ttnn::Tensor cpu_t = t.cpu();
    if (t.dtype() == DataType::BFLOAT16) {
        const auto span = tt::tt_metal::host_buffer::get_as<bfloat16>(cpu_t);
        const auto bytes = std::as_bytes(span);
        return std::vector<std::byte>(bytes.begin(), bytes.end());
    }
    const auto span = tt::tt_metal::host_buffer::get_as<std::uint32_t>(cpu_t);
    const auto bytes = std::as_bytes(span);
    return std::vector<std::byte>(bytes.begin(), bytes.end());
}

ttnn::Tensor upload_raw_tile_bytes(
    std::vector<std::byte> raw_bytes, const ttnn::Shape& shape, DataType dt, const MemoryConfig& mc) {
    const TensorSpec spec(shape, tt::tt_metal::TensorLayout(dt, tt::tt_metal::PageConfig(Layout::TILE), mc));
    if (dt == DataType::BFLOAT16) {
        std::vector<bfloat16> typed(raw_bytes.size() / sizeof(bfloat16));
        std::memcpy(typed.data(), raw_bytes.data(), raw_bytes.size());
        return ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(typed)), spec).to_device(&device(), mc);
    }
    std::vector<std::uint32_t> typed(raw_bytes.size() / sizeof(std::uint32_t));
    std::memcpy(typed.data(), raw_bytes.data(), raw_bytes.size());
    return ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(typed)), spec).to_device(&device(), mc);
}

ttnn::Tensor pack_shared_nmajor(std::uint32_t k, std::uint32_t n, DataType dt, std::uint64_t seed) {
    auto& dev = device();
    const ttnn::Tensor w = make_tile_tensor(make_deterministic_floats(std::size_t{k} * n, seed), k, n, dt);
    const ttiom::ops::DenseStreamDeviceInfo info = ttiom::ops::dense_stream_device_info(dev);
    const ttiom::ops::DenseStreamPlan plan =
        ttiom::ops::plan_dense_stream(k, n, info, ttiom::ops::DenseStreamConfig{}, DataType::BFLOAT16, w.dtype());
    const std::size_t tile_bytes = ttiom::ops::detail::dense_stream_tile_bytes(w.dtype());
    std::vector<std::byte> raw = extract_raw_tile_bytes(w);
    raw.resize(std::size_t{plan.kt} * plan.banks * plan.nt_per_bank * tile_bytes, std::byte{0});
    ttiom::ops::pack_bank_local_nmajor_inplace(raw, tile_bytes, plan.kt, plan.nt, plan.banks);
    const MemoryConfig w_mc = ttiom::ops::weight_memory_config(plan, dev);
    const ttnn::Shape packed_shape({1U, 1U, plan.nt_per_bank * 32U, plan.banks * plan.k});
    return upload_raw_tile_bytes(std::move(raw), packed_shape, w.dtype(), w_mc);
}

struct PackedQ8SharedWeight {
    ttnn::Tensor code;
    ttnn::Tensor scale;
};

PackedQ8SharedWeight make_q8_shared_weight(std::uint32_t k, std::uint32_t n, std::uint64_t seed) {
    auto& dev = device();
    const ttiom::ops::DenseStreamDeviceInfo info = ttiom::ops::dense_stream_device_info(dev);
    const ttiom::ops::Q8CodeMatmulPlan plan = ttiom::ops::plan_q8_code_matmul(k, n, info);
    const ttiom::ops::Q8CodeGeometry& g = plan.geometry;
    const std::uint32_t kt = k / 32U;
    std::vector<std::byte> raw(std::size_t{n} * kt * ttiom::ops::kQ8BlockBytes);
    SplitMix64 rng{seed};
    for (std::uint32_t col = 0; col < n; ++col) {
        for (std::uint32_t ki = 0; ki < kt; ++ki) {
            std::byte* blk = raw.data() + ((std::size_t{col} * kt + ki) * ttiom::ops::kQ8BlockBytes);
            const std::uint64_t h = rng.next();
            const float d = 0.001F + static_cast<float>((h >> 24U) % 500U) * 0.00002F;
            const std::uint16_t d_bits = ttiom::ops::q8_narrow_binary16_rne(d);
            blk[0] = static_cast<std::byte>(d_bits & 0xFFU);
            blk[1] = static_cast<std::byte>((d_bits >> 8U) & 0xFFU);
            for (std::uint32_t i = 0; i < 32U; ++i) {
                const int q = static_cast<int>(rng.next() % 255U) - 127;
                blk[2U + i] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
            }
        }
    }
    std::vector<std::byte> code_bytes(g.padded_code_bytes);
    std::vector<std::byte> scale_bytes(g.padded_scale_bytes);
    REQUIRE(!ttiom::ops::pack_q8_0_bank_local(raw, k, n, g.banks, code_bytes, scale_bytes).has_value());

    const MemoryConfig code_mc = ttiom::ops::q8_code_weight_memory_config(plan, dev);
    const ttnn::Shape code_shape({1U, 1U, g.nt_per_bank * 32U, g.banks * k});
    ttnn::Tensor code = upload_raw_tile_bytes(std::move(code_bytes), code_shape, DataType::BFLOAT8_B, code_mc);

    const MemoryConfig scale_mc = ttiom::ops::q8_code_scale_memory_config(plan, dev);
    const ttnn::Shape scale_shape({1U, 1U, g.nt_per_bank, g.banks * kt * 32U});
    std::vector<std::uint16_t> scale_u16(scale_bytes.size() / sizeof(std::uint16_t));
    std::memcpy(scale_u16.data(), scale_bytes.data(), scale_bytes.size());
    const TensorSpec scale_spec(
        scale_shape,
        tt::tt_metal::TensorLayout(DataType::UINT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), scale_mc));
    ttnn::Tensor scale =
        ttnn::Tensor(tt::tt_metal::HostBuffer(std::move(scale_u16)), scale_spec).to_device(&dev, scale_mc);
    return {.code = std::move(code), .scale = std::move(scale)};
}

MemoryConfig make_l1_16c_mem_config(const std::vector<tt::tt_metal::CoreCoord>& cores) {
    const CoreRangeSet crs = ttiom::ops::detail::cores_to_range_set(cores).merge_ranges();
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        tt::tt_metal::ShardSpec(crs, {32U, 128U}, tt::tt_metal::ShardOrientation::ROW_MAJOR));
}

}  // namespace

TEST_CASE("route_topk_with_shared: validation, bitwise parity, program-cache reuse, and trace replay") {
    auto& dev = device();
    constexpr std::uint32_t kH = ttiom::ops::kExpertSharedK;
    constexpr std::uint32_t kI = ttiom::ops::kExpertSharedInter;

    const ttiom::ops::DenseStreamDeviceInfo dev_info = ttiom::ops::dense_stream_device_info(dev);
    const std::vector<tt::tt_metal::CoreCoord> direct16_cores = ttiom::ops::select_cores(
        dev_info, ttiom::ops::DenseStreamPlacement::Direct16c, ttiom::ops::kExpertSharedCoresPerBank);
    const MemoryConfig l1_direct16 = make_l1_16c_mem_config(direct16_cores);

    // Pack two distinct BF16 shared-expert weight sets + one Q8Code set.
    const ttnn::Tensor wg_a = pack_shared_nmajor(kH, kI, DataType::BFLOAT16, 0xA101ULL);
    const ttnn::Tensor wu_a = pack_shared_nmajor(kH, kI, DataType::BFLOAT16, 0xA102ULL);
    const ttnn::Tensor wd_a = pack_shared_nmajor(kI, kH, DataType::BFLOAT16, 0xA103ULL);

    const ttnn::Tensor wg_b = pack_shared_nmajor(kH, kI, DataType::BFLOAT16, 0xB201ULL);
    const ttnn::Tensor wu_b = pack_shared_nmajor(kH, kI, DataType::BFLOAT16, 0xB202ULL);
    const ttnn::Tensor wd_b = pack_shared_nmajor(kI, kH, DataType::BFLOAT16, 0xB203ULL);

    const ttnn::Tensor wg_bfp8 = pack_shared_nmajor(kH, kI, DataType::BFLOAT8_B, 0xC301ULL);
    const ttnn::Tensor wu_bfp8 = pack_shared_nmajor(kH, kI, DataType::BFLOAT8_B, 0xC302ULL);
    const ttnn::Tensor wd_bfp8 = pack_shared_nmajor(kI, kH, DataType::BFLOAT8_B, 0xC303ULL);

    const PackedQ8SharedWeight q8_g = make_q8_shared_weight(kH, kI, 0xD401ULL);
    const PackedQ8SharedWeight q8_u = make_q8_shared_weight(kH, kI, 0xD402ULL);
    const PackedQ8SharedWeight q8_d = make_q8_shared_weight(kI, kH, 0xD403ULL);

    const ttnn::Tensor x_dram =
        make_tile_tensor(make_deterministic_floats(32U * kH, 0x111ULL, 0.5F), 32U, kH, DataType::BFLOAT16);
    const ttnn::Tensor x_l1 = ttnn::to_memory_config(x_dram, l1_direct16);
    const ttnn::Tensor sg_a =
        make_tile_tensor(make_deterministic_floats(32U * 32U, 0x222ULL, 1.0F), 32U, 32U, DataType::FLOAT32);
    const ttnn::Tensor sg_b =
        make_tile_tensor(make_deterministic_floats(32U * 32U, 0x333ULL, 1.0F), 32U, 32U, DataType::FLOAT32);

    // Prepare routing inputs.
    auto make_probs = [&](std::uint64_t seed) {
        SplitMix64 rng{seed};
        std::vector<float> mat(std::size_t{32} * kExperts);
        for (float& v : mat) {
            v = rng.next_prob();
        }
        return ttnn::Tensor::from_vector(mat, make_spec(DataType::FLOAT32, {1, 1, 32, kExperts}, Layout::TILE), &dev);
    };
    const ttnn::Tensor probs_a = make_probs(0x444ULL);
    const ttnn::Tensor probs_b = make_probs(0x555ULL);
    const ttnn::Tensor live_1 =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{1U}, make_spec(DataType::UINT32, {1}), &dev);
    const ttnn::Tensor live_4 =
        ttnn::Tensor::from_vector(std::vector<std::uint32_t>{4U}, make_spec(DataType::UINT32, {1}), &dev);
    const ttnn::Tensor smap = ttnn::Tensor::from_vector(
        make_permuted_slot_map(0x666ULL), make_spec(DataType::UINT16, {kLayers, kExperts}), &dev);
    const ttnn::Tensor elig_all = ttnn::Tensor::from_vector(
        std::vector<std::uint32_t>(kLayers, 1U), make_spec(DataType::UINT32, {kLayers}), &dev);

    // 1. Cross-op aliasing validation throws std::invalid_argument.
    {
        const ttnn::Tensor picks = make_device_tensor(DataType::UINT32, {kLayers, 1, kPicksWords});
        const ttnn::Tensor shared_out = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE);
        const ttnn::Tensor idx = make_device_tensor(DataType::UINT16, {1, 1, 1, 8});
        const ttnn::Tensor gw = make_device_tensor(DataType::FLOAT32, {1, 8, 32, 1}, Layout::TILE);
        const RouteTopkBTable bt{.idx = idx, .group_weights = gw};

        const ttnn::Tensor picks_alias_shared =
            make_buffer_view(shared_out, make_spec(DataType::UINT32, {kLayers, 1, kPicksWords}), 0);
        CHECK_THROWS_AS(
            route_topk_with_shared(
                probs_a, live_1, smap, elig_all, picks_alias_shared, x_dram, wg_a, wu_a, wd_a, sg_a, shared_out, bt),
            std::invalid_argument);
        const ttnn::Tensor shared_alias_probs =
            make_buffer_view(probs_a, make_spec(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE), 0);
        CHECK_THROWS_AS(
            route_topk_with_shared(
                probs_a, live_1, smap, elig_all, picks, x_dram, wg_a, wu_a, wd_a, sg_a, shared_alias_probs, bt),
            std::invalid_argument);
    }

    auto check_bitwise_f32 = [](const ttnn::Tensor& got_t, const ttnn::Tensor& ref_t, const std::string& label) {
        const std::vector<float> got = got_t.to_vector<float>();
        const std::vector<float> ref = ref_t.to_vector<float>();
        REQUIRE_MESSAGE(got.size() == ref.size(), label);
        CHECK_MESSAGE(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0, label);
    };

    // 2. SingleCore (m_live_cap=1) + L1 Direct16c x/out (out_mode=1, zero-copy dynamic CB) + 40-layer 1-program cache
    // reuse across distinct buffers.
    {
        const ttnn::Tensor picks_ref = make_device_tensor(DataType::UINT32, {kLayers, 1, kPicksWords});
        const ttnn::Tensor idx_ref = make_device_tensor(DataType::UINT16, {1, 1, 1, 8});
        const ttnn::Tensor gw_ref = make_device_tensor(DataType::FLOAT32, {1, 8, 32, 1}, Layout::TILE);
        const ttnn::Tensor y_ref_a = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE, l1_direct16);
        const ttnn::Tensor y_ref_b = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE, l1_direct16);

        const ttnn::Tensor picks_got = make_device_tensor(DataType::UINT32, {kLayers, 1, kPicksWords});
        const ttnn::Tensor idx_got = make_device_tensor(DataType::UINT16, {1, 1, 1, 8});
        const ttnn::Tensor gw_got = make_device_tensor(DataType::FLOAT32, {1, 8, 32, 1}, Layout::TILE);
        const ttnn::Tensor y_got_a = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE, l1_direct16);
        const ttnn::Tensor y_got_b = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE, l1_direct16);

        const RouteTopkBTable bt_ref{.idx = idx_ref, .group_weights = gw_ref, .clear_unused_rows = true};
        const RouteTopkBTable bt_got{.idx = idx_got, .group_weights = gw_got, .clear_unused_rows = true};

        // Standalone baselines for layer 3 (set A) and layer 19 (set B).
        route_topk(probs_a, live_1, smap, elig_all, picks_ref, bt_ref, RouteTopkConfig{.layer = 3, .m_live_cap = 1});
        ttiom::ops::expert_shared(x_l1, wg_a, wu_a, wd_a, sg_a, y_ref_a, {.m_live = 1U}, live_1);
        const auto ref_picks_a = picks_ref.to_vector<std::uint32_t>();
        const auto ref_idx_a = idx_ref.to_vector<std::uint16_t>();
        const auto ref_gw_a = gw_ref.to_vector<float>();

        route_topk(probs_b, live_1, smap, elig_all, picks_ref, bt_ref, RouteTopkConfig{.layer = 19, .m_live_cap = 1});
        ttiom::ops::expert_shared(x_l1, wg_b, wu_b, wd_b, sg_b, y_ref_b, {.m_live = 1U}, live_1);
        const auto ref_picks_b = picks_ref.to_vector<std::uint32_t>();
        const auto ref_idx_b = idx_ref.to_vector<std::uint16_t>();
        const auto ref_gw_b = gw_ref.to_vector<float>();

        // First merged call compiles 1 program; subsequent 39 layers + swapped weight/out buffers must reuse it.
        const std::size_t before = dev.num_program_cache_entries();
        route_topk_with_shared(
            probs_a,
            live_1,
            smap,
            elig_all,
            picks_got,
            x_l1,
            wg_a,
            wu_a,
            wd_a,
            sg_a,
            y_got_a,
            bt_got,
            RouteTopkConfig{.layer = 3, .m_live_cap = 1},
            {.m_live = 1U},
            std::nullopt,
            live_1);
        const std::size_t after_first = dev.num_program_cache_entries();
        CHECK(after_first == before + 1U);
        CHECK(idx_got.to_vector<std::uint16_t>() == ref_idx_a);
        const auto got_gw_a = gw_got.to_vector<float>();
        CHECK(std::memcmp(got_gw_a.data(), ref_gw_a.data(), ref_gw_a.size() * sizeof(float)) == 0);
        check_bitwise_f32(y_got_a, y_ref_a, "SingleCore out_mode=1 set A shared_out");

        // Second call with completely different weights, probs, shared_gate, shared_out, and layer=19.
        route_topk_with_shared(
            probs_b,
            live_1,
            smap,
            elig_all,
            picks_got,
            x_l1,
            wg_b,
            wu_b,
            wd_b,
            sg_b,
            y_got_b,
            bt_got,
            RouteTopkConfig{.layer = 19, .m_live_cap = 1},
            {.m_live = 1U},
            std::nullopt,
            live_1);
        CHECK(dev.num_program_cache_entries() == after_first);
        CHECK(idx_got.to_vector<std::uint16_t>() == ref_idx_b);
        const auto got_gw_b = gw_got.to_vector<float>();
        CHECK(std::memcmp(got_gw_b.data(), ref_gw_b.data(), ref_gw_b.size() * sizeof(float)) == 0);
        check_bitwise_f32(y_got_b, y_ref_b, "SingleCore out_mode=1 set B shared_out (dynamic CB updated)");
        // Verify layer 3 picks and layer 19 picks in picks_got.
        const auto got_picks = picks_got.to_vector<std::uint32_t>();
        for (std::uint32_t w = 0; w < kPicksWords; ++w) {
            CHECK(got_picks[3U * kPicksWords + w] == ref_picks_a[3U * kPicksWords + w]);
            CHECK(got_picks[19U * kPicksWords + w] == ref_picks_b[19U * kPicksWords + w]);
        }
    }

    // 3. SingleCore with out_mode == 2 (shared_out sharded on non-Direct16c cores, remote L1 write) + cache reuse
    // across two out buffers.
    {
        const CoreRangeSet single_route_crs(CoreRange({0, 0}, {0, 0}));
        const std::vector<tt::tt_metal::CoreCoord> disjoint_cores =
            ttiom::ops::select_disjoint_expert_shared_cores(dev_info, single_route_crs);
        const MemoryConfig l1_disjoint = make_l1_16c_mem_config(disjoint_cores);

        const ttnn::Tensor picks = make_device_tensor(DataType::UINT32, {kLayers, 1, kPicksWords});
        const ttnn::Tensor y_ref_a = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE, l1_disjoint);
        const ttnn::Tensor y_ref_b = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE, l1_disjoint);
        const ttnn::Tensor y_got_a = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE, l1_disjoint);
        const ttnn::Tensor y_got_b = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE, l1_disjoint);

        ttiom::ops::expert_shared(x_l1, wg_a, wu_a, wd_a, sg_a, y_ref_a, {.m_live = 1U}, live_1);
        ttiom::ops::expert_shared(x_l1, wg_b, wu_b, wd_b, sg_b, y_ref_b, {.m_live = 1U}, live_1);

        const std::size_t before = dev.num_program_cache_entries();
        route_topk_with_shared(
            probs_a,
            live_1,
            smap,
            elig_all,
            picks,
            x_l1,
            wg_a,
            wu_a,
            wd_a,
            sg_a,
            y_got_a,
            std::nullopt,
            {.layer = 0},
            {.m_live = 1U},
            std::nullopt,
            live_1);
        const std::size_t after_first = dev.num_program_cache_entries();
        CHECK(after_first == before + 1U);
        route_topk_with_shared(
            probs_b,
            live_1,
            smap,
            elig_all,
            picks,
            x_l1,
            wg_b,
            wu_b,
            wd_b,
            sg_b,
            y_got_b,
            std::nullopt,
            {.layer = 1},
            {.m_live = 1U},
            std::nullopt,
            live_1);
        CHECK(dev.num_program_cache_entries() == after_first);
        check_bitwise_f32(y_got_a, y_ref_a, "out_mode=2 set A");
        check_bitwise_f32(y_got_b, y_ref_b, "out_mode=2 set B (remote L1 write)");
    }

    // 4. MultiCore (m_live_cap=4, G=32) with BFP8_B and Q8Code shared weights + trace replay + zero allocation.
    {
        const ttnn::Tensor picks_ref = make_device_tensor(DataType::UINT32, {kLayers, 4, kPicksWords});
        const ttnn::Tensor idx_ref = make_device_tensor(DataType::UINT16, {1, 1, 1, 32});
        const ttnn::Tensor gw_ref = make_device_tensor(DataType::FLOAT32, {1, 32, 32, 1}, Layout::TILE);
        const ttnn::Tensor y_ref = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE);

        const ttnn::Tensor picks_got = make_device_tensor(DataType::UINT32, {kLayers, 4, kPicksWords});
        const ttnn::Tensor idx_got = make_device_tensor(DataType::UINT16, {1, 1, 1, 32});
        const ttnn::Tensor gw_got = make_device_tensor(DataType::FLOAT32, {1, 32, 32, 1}, Layout::TILE);
        const ttnn::Tensor y_got = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE);

        const RouteTopkBTable bt_ref{.idx = idx_ref, .group_weights = gw_ref, .clear_unused_rows = true};
        const RouteTopkBTable bt_got{.idx = idx_got, .group_weights = gw_got, .clear_unused_rows = true};
        const RouteTopkConfig rcfg{.layer = 7, .m_live_cap = 4};

        // BF16 MultiCore cache reuse across swapped probs, weights, shared_gate, shared_out, and layer.
        {
            const ttnn::Tensor y_ref_b = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE);
            const ttnn::Tensor y_got_b = make_device_tensor(DataType::FLOAT32, {1, 1, 32, kH}, Layout::TILE);
            const RouteTopkConfig rcfg_b{.layer = 19, .m_live_cap = 4};

            route_topk(probs_a, live_4, smap, elig_all, picks_ref, bt_ref, rcfg);
            ttiom::ops::expert_shared(x_dram, wg_a, wu_a, wd_a, sg_a, y_ref, {.m_live = 4U}, live_4);
            const auto ref_idx_a = idx_ref.to_vector<std::uint16_t>();
            const auto ref_gw_a = gw_ref.to_vector<float>();

            route_topk(probs_b, live_4, smap, elig_all, picks_ref, bt_ref, rcfg_b);
            ttiom::ops::expert_shared(x_dram, wg_b, wu_b, wd_b, sg_b, y_ref_b, {.m_live = 4U}, live_4);
            const auto ref_idx_b = idx_ref.to_vector<std::uint16_t>();
            const auto ref_gw_b = gw_ref.to_vector<float>();
            const auto ref_picks = picks_ref.to_vector<std::uint32_t>();

            const std::size_t before = dev.num_program_cache_entries();
            route_topk_with_shared(
                probs_a,
                live_4,
                smap,
                elig_all,
                picks_got,
                x_dram,
                wg_a,
                wu_a,
                wd_a,
                sg_a,
                y_got,
                bt_got,
                rcfg,
                {.m_live = 4U},
                std::nullopt,
                live_4);
            const std::size_t after_first = dev.num_program_cache_entries();
            CHECK(after_first == before + 1U);
            CHECK(idx_got.to_vector<std::uint16_t>() == ref_idx_a);
            const auto got_gw_a = gw_got.to_vector<float>();
            CHECK(std::memcmp(got_gw_a.data(), ref_gw_a.data(), ref_gw_a.size() * sizeof(float)) == 0);
            check_bitwise_f32(y_got, y_ref, "MultiCore cap=4 BF16 set A");

            route_topk_with_shared(
                probs_b,
                live_4,
                smap,
                elig_all,
                picks_got,
                x_dram,
                wg_b,
                wu_b,
                wd_b,
                sg_b,
                y_got_b,
                bt_got,
                rcfg_b,
                {.m_live = 4U},
                std::nullopt,
                live_4);
            CHECK(dev.num_program_cache_entries() == after_first);
            CHECK(idx_got.to_vector<std::uint16_t>() == ref_idx_b);
            const auto got_gw_b = gw_got.to_vector<float>();
            CHECK(std::memcmp(got_gw_b.data(), ref_gw_b.data(), ref_gw_b.size() * sizeof(float)) == 0);
            check_bitwise_f32(y_got_b, y_ref_b, "MultiCore cap=4 BF16 set B (override_runtime_arguments)");
            const auto got_picks = picks_got.to_vector<std::uint32_t>();
            for (std::uint32_t r = 0; r < 4U; ++r) {
                for (std::uint32_t w = 0; w < kPicksWords; ++w) {
                    CHECK(got_picks[(7U * 4U + r) * kPicksWords + w] == ref_picks[(7U * 4U + r) * kPicksWords + w]);
                    CHECK(got_picks[(19U * 4U + r) * kPicksWords + w] == ref_picks[(19U * 4U + r) * kPicksWords + w]);
                }
            }
        }

        // BFP8_B parity.
        route_topk(probs_a, live_4, smap, elig_all, picks_ref, bt_ref, rcfg);
        ttiom::ops::expert_shared(x_dram, wg_bfp8, wu_bfp8, wd_bfp8, sg_a, y_ref, {.m_live = 4U}, live_4);
        route_topk_with_shared(
            probs_a,
            live_4,
            smap,
            elig_all,
            picks_got,
            x_dram,
            wg_bfp8,
            wu_bfp8,
            wd_bfp8,
            sg_a,
            y_got,
            bt_got,
            rcfg,
            {.m_live = 4U},
            std::nullopt,
            live_4);
        CHECK(idx_got.to_vector<std::uint16_t>() == idx_ref.to_vector<std::uint16_t>());
        check_bitwise_f32(y_got, y_ref, "MultiCore cap=4 BFP8_B shared_out");

        // Q8Code parity + trace replay + zero dynamic allocation.
        const ttiom::ops::ExpertSharedConfig q8_cfg{.m_live = 4U, .weight_format = ttiom::ops::WeightFormat::Q8Code};
        const ttiom::ops::ExpertSharedScales q8_scales{
            .w_gate_scales = q8_g.scale, .w_up_scales = q8_u.scale, .w_down_scales = q8_d.scale};
        ttiom::ops::expert_shared(x_dram, q8_g.code, q8_u.code, q8_d.code, sg_b, y_ref, q8_cfg, live_4, q8_scales);

        // Warm program cache before trace capture.
        route_topk_with_shared(
            probs_b,
            live_4,
            smap,
            elig_all,
            picks_got,
            x_dram,
            q8_g.code,
            q8_u.code,
            q8_d.code,
            sg_b,
            y_got,
            bt_got,
            rcfg,
            q8_cfg,
            std::nullopt,
            live_4,
            q8_scales);
        route_topk(probs_b, live_4, smap, elig_all, picks_ref, bt_ref, rcfg);
        CHECK(idx_got.to_vector<std::uint16_t>() == idx_ref.to_vector<std::uint16_t>());
        check_bitwise_f32(y_got, y_ref, "MultiCore cap=4 Q8Code eager");

        auto* mesh = &dev;
        const auto tid = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
        route_topk_with_shared(
            probs_b,
            live_4,
            smap,
            elig_all,
            picks_got,
            x_dram,
            q8_g.code,
            q8_u.code,
            q8_d.code,
            sg_b,
            y_got,
            bt_got,
            rcfg,
            q8_cfg,
            std::nullopt,
            live_4,
            q8_scales);
        ttnn::operations::trace::end_trace_capture(mesh, tid, ttnn::QueueId(0));

        ttiom::test::dense::expect_no_allocation(
            *mesh, [&] { ttnn::operations::trace::execute_trace(mesh, tid, ttnn::QueueId(0), false); });
        CHECK(idx_got.to_vector<std::uint16_t>() == idx_ref.to_vector<std::uint16_t>());
        check_bitwise_f32(y_got, y_ref, "MultiCore cap=4 Q8Code trace replay");
        ttnn::operations::trace::release_trace(mesh, tid);
    }
}
