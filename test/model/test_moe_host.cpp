// SPDX-License-Identifier: Apache-2.0

// MOE/STAGES' host half (src/model/dense/): the open refusals of hidden_act and norm_topk_prob on the committed
// copy of the real config.json (real_config.hpp), and the router's host pick (pick_rows) on staging rows built from
// the committed golden-tiny set's router_probs, against its router.picks and router.weights and an independent sort.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "dense/metrics.hpp"
#include "model/dense/args.hpp"
#include "model/dense/ffn_stages.hpp"
#include "model/dense/router_weight.hpp"
#include "model/model.hpp"
#include "model/golden.hpp"
#include "ops/dense_stream/plan.hpp"
#include "real_config.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/ops/router_proj.hpp"

namespace {

using json = nlohmann::json;
using ttiom::models::qwen4::Qwen4Args;
namespace t = ttiom::test::qwen4;

json copy() { return json::parse(ttiom::test::qwen4::kConfigJson); }

// The std::invalid_argument of parsing j and checking it at open ("" when neither throws).
std::string refusal(const json& j) {
    try {
        const Qwen4Args args = Qwen4Args::parse(j.dump());
        ttiom::models::qwen4::check_args(args, ttiom::dense::Config{});
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

json with(const char* key, const json& value) {
    json j = copy();
    j["text_config"][key] = value;
    return j;
}

// The ids of a row by probability, descending, ties to the lower id: a plain stable sort, not route_rows.
std::vector<std::int32_t> ranked(std::span<const float> p) {
    std::vector<std::int32_t> ids(p.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](std::int32_t a, std::int32_t b) { return p[a] > p[b]; });
    return ids;
}

bool within(float got, float want, double rel) {
    return std::abs(static_cast<double>(got) - want) <= rel * std::abs(static_cast<double>(want));
}

ttiom::ops::DenseStreamDeviceInfo p150a_device() {
    ttiom::ops::DenseStreamDeviceInfo info;
    info.banks = 8;
    info.grid_x = 11;
    info.grid_y = 10;
    info.l1_available_bytes = 1350ULL << 10;
    info.optimal_dram_workers = {{0, 0}, {0, 2}, {0, 4}, {0, 6}, {10, 1}, {10, 3}, {10, 5}, {10, 7}};
    return info;
}

std::vector<std::byte> tagged_tiles(std::size_t count, std::size_t tile_bytes, std::uint32_t base_tag) {
    std::vector<std::byte> out(count * tile_bytes, std::byte{0});
    for (std::size_t t = 0; t < count; ++t) {
        const std::uint32_t tag = base_tag + static_cast<std::uint32_t>(t);
        std::memcpy(out.data() + t * tile_bytes, &tag, sizeof(tag));
        const std::uint32_t tail = 0xA5000000U ^ tag;
        std::memcpy(out.data() + (t + 1) * tile_bytes - sizeof(tail), &tail, sizeof(tail));
    }
    return out;
}

std::pair<std::uint32_t, std::uint32_t> tile_tag(
    const std::vector<std::byte>& buf, std::size_t tile_index, std::size_t tile_bytes) {
    std::uint32_t tag = 0, tail = 0;
    std::memcpy(&tag, buf.data() + tile_index * tile_bytes, sizeof(tag));
    std::memcpy(&tail, buf.data() + (tile_index + 1) * tile_bytes - sizeof(tail), sizeof(tail));
    return {tag, tail};
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("check_args: hidden_act other than silu and norm_topk_prob false are refused naming key and value") {
        CHECK(refusal(copy()) == "");
        CHECK(
            refusal(with("hidden_act", "gelu")) ==
            "qwen4: the Device Pack's hidden_act is gelu, MOE's Shared Expert needs silu");
        CHECK(
            refusal(with("norm_topk_prob", false)) ==
            "qwen4: the Device Pack's norm_topk_prob is false, MOE's router needs true");
    }

    TEST_CASE("Qwen4Args: hidden_act is required, norm_topk_prob optional (absent: true, as HF's default)") {
        json absent = copy();
        absent["text_config"].erase("hidden_act");
        CHECK(refusal(absent) == "qwen4 config: missing text_config.hidden_act");
        CHECK(refusal(with("hidden_act", 1)) == "qwen4 config: text_config.hidden_act has the wrong type");

        REQUIRE_FALSE(copy()["text_config"].contains("norm_topk_prob"));  // as the real config.json
        CHECK(Qwen4Args::parse(copy().dump()).norm_topk_prob);
        const json present = with("norm_topk_prob", true);
        CHECK(Qwen4Args::parse(present.dump()).norm_topk_prob);
        CHECK(refusal(present) == "");
        CHECK(refusal(with("norm_topk_prob", "true")) == "qwen4 config: text_config.norm_topk_prob has the wrong type");
    }

    TEST_CASE("pick_rows: golden-tiny's router picks, weights and two alternates from its router_probs") {
        const t::Golden g = t::Golden::open("tiny", TTIOM_QWEN4_GOLDEN_TINY);
        constexpr int kAlternates = 2;
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            const std::int64_t n = g.end();
            const t::HostTensor<float> probs = g.router_probs(layer, 0, n);
            const t::HostTensor<std::int64_t> golden_picks = g.index_rows(layer, "router.picks", 0, n);
            const t::HostTensor<float> golden_weights = g.rows(layer, "router.weights", 0, n);
            const auto experts = static_cast<int>(probs.row_size());
            const auto k = static_cast<int>(golden_picks.row_size());
            const auto half = static_cast<std::size_t>(g.rows(layer, "ffn.x", 0, 1).row_size() / 2);
            REQUIRE(k + kAlternates <= experts);
            const auto rows = static_cast<int>(n);
            const std::size_t width = half + static_cast<std::size_t>(experts);

            // x's columns hold values the pick must ignore.
            std::vector<float> staging(static_cast<std::size_t>(rows) * width, 1e30f);
            for (int r = 0; r < rows; ++r) {
                const auto row = probs.row(r);
                std::copy(row.begin(), row.end(), staging.begin() + (r * width) + half);
            }
            std::vector<std::int32_t> picks(static_cast<std::size_t>(rows * k)), alternates(rows * kAlternates);
            std::vector<float> weights(picks.size()), alternate_weights(alternates.size());
            ttiom::models::qwen4::pick_rows(experts, k, staging, rows, picks, weights, alternates, alternate_weights);

            const t::HostTensor<std::int64_t> ours{
                .shape = {rows, k}, .data = std::vector<std::int64_t>(picks.begin(), picks.end())};
            const ttiom::test::dense::SetRows sets =
                ttiom::test::dense::compare_topk_sets(golden_picks, ours, probs, 0);
            CHECK(sets.stats().untied == 0);
            for (int r = 0; r < rows; ++r) {
                CAPTURE(r);
                const auto p = probs.row(r);
                const std::vector<std::int32_t> order = ranked(p);
                float sum = 0.0f;
                for (int i = 0; i < k; ++i) {
                    const std::int32_t id = picks[(r * k) + i];
                    CHECK(id == order[i]);
                    sum += p[id];
                }
                for (int i = 0; i < kAlternates; ++i) {
                    const std::int32_t id = alternates[(r * kAlternates) + i];
                    CHECK(id == order[k + i]);
                    CHECK(within(alternate_weights[(r * kAlternates) + i], p[id] / (sum + 1e-20f), 1e-6));
                }
                if (sets.unequal[r]) {
                    continue;  // tied: the weights of other ids
                }
                for (int i = 0; i < k; ++i) {
                    const std::int64_t id = golden_picks.data[(r * k) + i];
                    const auto at = std::find(picks.begin() + (r * k), picks.begin() + ((r + 1) * k), id);
                    REQUIRE(at != picks.begin() + ((r + 1) * k));
                    CHECK(within(weights[at - picks.begin()], golden_weights.data[(r * k) + i], 1e-6));
                }
            }
        }
    }

    TEST_CASE("merge_router_weight_tile_bytes merges and packs BF16 and BFP8_b tiles exactly") {
        for (const ttnn::DataType dtype : {ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT8_B}) {
            CAPTURE(dtype);
            const auto plan = ttiom::ops::plan_router_proj(2048, 288, p150a_device(), {}, dtype);
            const std::size_t tile_bytes = ttiom::ops::router_proj_weight_tile_bytes(plan.weight_format);
            const std::size_t kt = plan.kt;
            const auto router = tagged_tiles(kt * 8, tile_bytes, 1000U);
            const auto gate = tagged_tiles(kt, tile_bytes, 5000U);
            const auto packed = ttiom::models::qwen4::merge_router_weight_tile_bytes(router, gate, dtype, plan);
            REQUIRE(packed.size() == kt * 9 * tile_bytes);

            // Independent expectation: destination tile (bank, worker, n, j) holds logical tile (k, n).
            for (std::uint32_t cid = 0; cid < plan.total_cores; ++cid) {
                const std::uint32_t b = plan.core_bank[cid];
                const std::uint32_t base_t = plan.core_bank_tile_base[cid];
                for (std::uint32_t n = 0; n < plan.nt; ++n) {
                    for (std::uint32_t j = 0; j < plan.kt_per_worker; ++j) {
                        const std::uint32_t t = base_t + n * plan.kt_per_worker + j;
                        const std::uint32_t r_sh = t / plan.kt_per_bank;
                        const std::uint32_t c_sh = t % plan.kt_per_bank;
                        const std::size_t dst = std::size_t{r_sh} * plan.kt + b * plan.kt_per_bank + c_sh;
                        const std::uint32_t k = plan.core_k_start[cid] + j;
                        const std::uint32_t want_tag = n < 8U ? 1000U + k * 8U + n : 5000U + k;
                        const auto [tag, tail] = tile_tag(packed, dst, tile_bytes);
                        CHECK(tag == want_tag);
                        CHECK(tail == (0xA5000000U ^ want_tag));
                    }
                }
            }

            // In-place unpack recovers the logical [kt, 9] row-major merge.
            auto unpacked = packed;
            ttiom::ops::unpack_router_proj_weight_inplace(unpacked, tile_bytes, plan);
            for (std::uint32_t k = 0; k < kt; ++k) {
                for (std::uint32_t n = 0; n < 9U; ++n) {
                    const std::uint32_t want_tag = n < 8U ? 1000U + k * 8U + n : 5000U + k;
                    const auto [tag, tail] = tile_tag(unpacked, std::size_t{k} * 9U + n, tile_bytes);
                    CHECK(tag == want_tag);
                    CHECK(tail == (0xA5000000U ^ want_tag));
                }
            }
        }
    }

    TEST_CASE("merge_router_weight_tile_bytes rejects invalid dtype, plan and byte sizes") {
        const auto plan = ttiom::ops::plan_router_proj(2048, 288, p150a_device());
        const std::size_t bf16_tile = ttiom::ops::router_proj_weight_tile_bytes(plan.weight_format);
        const std::size_t kt = plan.kt;
        const auto router = tagged_tiles(kt * 8, bf16_tile, 1U);
        const auto gate = tagged_tiles(kt, bf16_tile, 9000U);

        CHECK_THROWS_AS(
            ttiom::models::qwen4::merge_router_weight_tile_bytes(router, gate, ttnn::DataType::FLOAT32, plan),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ttiom::models::qwen4::merge_router_weight_tile_bytes(router, gate, ttnn::DataType::BFLOAT4_B, plan),
            std::invalid_argument);
        CHECK_THROWS_AS(
            ttiom::models::qwen4::merge_router_weight_tile_bytes(router, gate, ttnn::DataType::BFLOAT8_B, plan),
            std::invalid_argument);
        auto short_router = router;
        short_router.resize(short_router.size() - bf16_tile);
        CHECK_THROWS_AS(
            ttiom::models::qwen4::merge_router_weight_tile_bytes(short_router, gate, ttnn::DataType::BFLOAT16, plan),
            std::invalid_argument);
        auto short_gate = gate;
        short_gate.resize(short_gate.size() - 4);
        CHECK_THROWS_AS(
            ttiom::models::qwen4::merge_router_weight_tile_bytes(router, short_gate, ttnn::DataType::BFLOAT16, plan),
            std::invalid_argument);
        const ttiom::ops::RouterProjPlan empty{};
        CHECK_THROWS_AS(
            ttiom::models::qwen4::merge_router_weight_tile_bytes(router, gate, ttnn::DataType::BFLOAT16, empty),
            std::invalid_argument);
    }

    TEST_CASE("pick_rows refuses an expert count outside [0, 256]") {
        // A row wide enough for 257 experts, so route_rows' own width check would pass: only pick_rows' guard,
        // with its message, can make the checks pass.
        const std::vector<float> staging(512, 0.0f);
        std::vector<std::int32_t> picks(2), alternates(0);
        std::vector<float> weights(2), alternate_weights(0);
        for (const int experts : {257, -1}) {
            CAPTURE(experts);
            CHECK_THROWS_WITH_AS(
                ttiom::models::qwen4::pick_rows(experts, 2, staging, 1, picks, weights, alternates, alternate_weights),
                doctest::Contains("at most 256"),
                std::invalid_argument);
        }
    }
}
