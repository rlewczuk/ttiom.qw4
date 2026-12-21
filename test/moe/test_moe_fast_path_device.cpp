// SPDX-License-Identifier: Apache-2.0

// Device integration test for MoeStep's Fast-path Layer contract (015-QW4-PERF/MOE/FAST-PATH) on a ~1.2 MiB synthetic
// 2-layer x 16-expert MXFP4 GGUF: picks_out allocation, fast_path_bindings gating (eligible layer 0 vs partial layer
// 1), route_topk parity against dense::route_rows and CompactStage through the returned bindings, CompactStage
// invalidation on device_routed, and clearing a dirty cold staging row exactly once.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <ttnn/operations/data_movement/copy/copy.hpp>

#include "devexp/tables.hpp"
#include "device_fixture.hpp"
#include "dense/routing.hpp"
#include "mini_gguf.hpp"
#include "mini_moe_rig.hpp"
#include "moe_step_kit.hpp"
#include "temp_dir.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/ops/route_topk.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace {

using ttiom::GgufSet;
using ttiom::MoeStep;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using ttiom::test::dense::device;
using ttiom::test::moe::finish;
using ttiom::test::moe::kColdSlot;
using ttiom::test::moe::kDim;
using ttiom::test::moe::kExperts;
using ttiom::test::moe::kInter;
using ttiom::test::moe::kK;
using ttiom::test::moe::kLayers;
using ttiom::test::moe::kPicksWords;
using ttiom::test::moe::kSlotMapExperts;
using ttiom::test::moe::kSlotMapLayers;
using ttiom::test::moe::make_probs;
using ttiom::test::moe::MiniMoeDeviceRig;

}  // namespace

TEST_CASE("FAST-PATH device: picks_out, bindings gating, route_topk parity, invalidation, cold clear") {
    const ttiom::test::TempDir tmp;
    const std::filesystem::path gguf_path = ttiom::test::engine::write_mini_gguf(
        tmp.path("fast-path-mini.gguf"),
        {.layers = kLayers, .experts = kExperts, .hidden = kDim, .intermediate = kInter});
    const std::filesystem::path profile_path =
        ttiom::test::moe::write_uniform_profile(tmp.path("usage-profile.shipped"), kLayers, kExperts, kK);
    const GgufSet gguf(gguf_path);

    const std::array<std::int32_t, 1> tok{1};
    const Step decode_step{.mode = Mode::Decode, .tokens = tok, .start_pos = 0, .logits = Logits::None};

    SUBCASE("picks_out allocation and zero init; bindings gated by fast_path, residency and variant count") {
        MiniMoeDeviceRig rig(gguf, profile_path, {.fast_path = true});
        const ttnn::Tensor* po = rig.step->picks_out_tensor();
        REQUIRE(po != nullptr);
        CHECK(po->dtype() == ttnn::DataType::UINT32);
        CHECK(po->layout() == ttnn::Layout::ROW_MAJOR);
        CHECK(po->logical_shape() == ttnn::Shape({kSlotMapLayers, 1, kPicksWords}));
        CHECK(po->buffer()->page_size() == static_cast<std::uint32_t>(kPicksWords * sizeof(std::uint32_t)));
        finish();
        const std::vector<std::uint32_t> zero = po->to_vector<std::uint32_t>();
        CHECK(zero.size() == static_cast<std::size_t>(kSlotMapLayers) * kPicksWords);
        CHECK(std::all_of(zero.begin(), zero.end(), [](std::uint32_t v) { return v == 0U; }));

        REQUIRE(rig.step->variants(0) > 1);
        const std::optional<ttiom::dense::FastPathBindings> b0 = rig.step->fast_path_bindings(0);
        REQUIRE(b0.has_value());
        CHECK(b0->slot_map == rig.step->slot_map_tensor());
        CHECK(b0->eligibility == rig.step->eligibility_tensor());
        CHECK(b0->picks_out == rig.step->picks_out_tensor());
        REQUIRE(b0->b_table.has_value());
        CHECK_FALSE(b0->b_table->pad_with_last);
        CHECK_FALSE(b0->b_table->clear_unused_rows);
        CHECK(b0->b_table->idx.logical_shape() == ttnn::Shape({1, 1, 1, 8}));
        CHECK(b0->b_table->group_weights.logical_shape() == ttnn::Shape({1, 8, 32, 1}));

        // Layer 1 is partial (placement 11 slots != 16 experts) -> no bindings.
        CHECK_FALSE(rig.step->fast_path_bindings(1).has_value());
        CHECK_THROWS_AS((void)rig.step->fast_path_bindings(-1), std::out_of_range);
        CHECK_THROWS_AS((void)rig.step->fast_path_bindings(kLayers), std::out_of_range);
    }

    SUBCASE("fast_path=false leaves fast_path_bindings empty while picks_out remains allocated") {
        MiniMoeDeviceRig rig(gguf, profile_path, {.fast_path = false});
        CHECK(rig.step->picks_out_tensor() != nullptr);
        CHECK_FALSE(rig.step->fast_path_bindings(0).has_value());
        rig.step->begin(decode_step);
        CHECK_FALSE(rig.step->is_fast_path(0));
        CHECK_FALSE(rig.step->is_fast_path(1));
        rig.step->end(decode_step);
    }

    SUBCASE("route_topk through the returned bindings matches route_rows and CompactStage") {
        MiniMoeDeviceRig rig(gguf, profile_path, {.fast_path = true});
        rig.step->begin(decode_step);

        // Layer 0's slot map from the real ExpertCache residency.
        const std::span<const int> res = rig.step->cache().residency(0);
        REQUIRE(res.size() == static_cast<std::size_t>(kExperts));
        std::array<std::uint16_t, kSlotMapExperts> smap_row{};
        smap_row.fill(kColdSlot);
        for (int e = 0; e < kExperts; ++e) {
            if (res[static_cast<std::size_t>(e)] >= 0) {
                smap_row[static_cast<std::size_t>(e)] = static_cast<std::uint16_t>(res[static_cast<std::size_t>(e)]);
            }
        }

        // Synthetic row probabilities: experts 0..15 increasing, so top 8 are 15..8 (all resident, distinct slots).
        std::vector<float> row(kSlotMapExperts, 0.0F);
        for (int e = 0; e < kExperts; ++e) {
            row[static_cast<std::size_t>(e)] = static_cast<float>(e + 1);
        }
        const ttnn::Tensor probs = make_probs(row);
        const ttnn::Tensor live_rows = ttnn::Tensor::from_vector(
            std::vector<std::uint32_t>{1U},
            tt::tt_metal::TensorSpec(
                ttnn::Shape({1}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::UINT32,
                    tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                    tt::tt_metal::MemoryConfig{})),
            &device());

        const auto b = rig.step->fast_path_bindings(0);
        REQUIRE(b.has_value());
        REQUIRE(b->b_table.has_value());
        auto bt = b->b_table;
        bt->clear_unused_rows = true;
        ttiom::ops::route_topk(
            probs, live_rows, *b->slot_map, *b->eligibility, *b->picks_out, bt, {.layer = 0, .k = 8, .m_live_cap = 1});
        finish();

        // Host reference: dense::route_rows on the same row with zero bias and route_scale 1.
        std::array<float, 256> zero_bias{};
        std::array<std::int32_t, 8> host_picks{};
        std::array<float, 8> host_weights{};
        ttiom::dense::route_rows(
            std::span<const float>(row), 1, zero_bias, {.k = 8, .route_scale = 1.0F}, host_picks, host_weights);

        const std::vector<std::uint32_t> picks_all = b->picks_out->to_vector<std::uint32_t>();
        REQUIRE(picks_all.size() == static_cast<std::size_t>(kSlotMapLayers) * kPicksWords);
        for (std::uint32_t j = 0; j < 8U; ++j) {
            CAPTURE(j);
            const std::uint32_t expert = static_cast<std::uint32_t>(host_picks[j]);
            const std::uint32_t slot = smap_row[expert];
            const std::uint32_t word_expert = (picks_all[j / 2U] >> ((j & 1U) * 16U)) & 0xFFFFU;
            const std::uint32_t word_slot = (picks_all[4U + (j / 2U)] >> ((j & 1U) * 16U)) & 0xFFFFU;
            CHECK(word_expert == expert);
            CHECK(word_slot == slot);
            CHECK(picks_all[8U + j] == std::bit_cast<std::uint32_t>(host_weights[j]));
        }
        for (std::uint32_t l = 1; l < kSlotMapLayers; ++l) {
            for (std::uint32_t w = 0; w < kPicksWords; ++w) {
                CHECK(picks_all[(l * kPicksWords) + w] == 0U);
            }
        }

        // Compact G=8 tables match CompactStage(16, 8, pad_index=true); unused rows 1..31 are zeroed.
        std::vector<ttiom::HotPick> hot_picks;
        for (std::uint32_t j = 0; j < 8U; ++j) {
            const std::uint32_t expert = static_cast<std::uint32_t>(host_picks[j]);
            hot_picks.push_back(ttiom::HotPick{
                .row = 0,
                .expert = static_cast<std::int16_t>(expert),
                .slot = static_cast<std::int16_t>(smap_row[expert]),
                .weight = host_weights[j]});
        }
        ttiom::devexp::CompactStage stage(kExperts, 8, /*pad_index=*/true);
        stage.update(hot_picks);
        CHECK(bt->idx.to_vector<std::uint16_t>() == stage.idx());
        const std::vector<float> gw = bt->group_weights.to_vector<float>();
        REQUIRE(gw.size() == 8U * 32U);
        const std::vector<float>& ref = stage.weight_tiles();
        for (std::uint32_t g = 0; g < 8U; ++g) {
            CHECK(
                std::bit_cast<std::uint32_t>(gw[g * 32U]) ==
                std::bit_cast<std::uint32_t>(ref[(std::size_t{g} * 1024U)]));
            for (std::uint32_t r = 1; r < 32U; ++r) {
                CHECK(std::bit_cast<std::uint32_t>(gw[(g * 32U) + r]) == 0U);
            }
        }
        rig.step->end(decode_step);
    }

    SUBCASE("device_routed invalidates CompactStage so an identical host route rewrites both L2 tables") {
        MiniMoeDeviceRig rig(gguf, profile_path, {.fast_path = true});
        rig.step->begin(decode_step);

        const std::array<std::int32_t, kK> picks{kExperts - 1, kExperts - 2};  // Hot on layer 0
        const std::array<float, kK> weights{0.6F, 0.4F};
        const std::vector<bfloat16> x(static_cast<std::size_t>(kDim), bfloat16(1.0F));
        const ttiom::dense::MoeInput in{
            .step = decode_step, .layer = 0, .rows = 1, .k = kK, .picks = picks, .weights = weights, .x_host = [&x] {
                return std::span<const bfloat16>(x);
            }};

        auto l2_writes = [&] {
            const ttiom::perf::Totals t = rig.bd.totals();
            return t.class_writes[static_cast<std::size_t>(ttiom::perf::Write::l2)];
        };
        auto l3_writes = [&] {
            const ttiom::perf::Totals t = rig.bd.totals();
            return t.class_writes[static_cast<std::size_t>(ttiom::perf::Write::l3)];
        };

        const auto l2_0 = l2_writes();
        (void)rig.step->route(in);
        CHECK(l2_writes() - l2_0 == 2U);
        (void)rig.step->route(in);
        CHECK(l2_writes() - l2_0 == 2U);  // unchanged picks: CompactStage skips both tables

        rig.step->device_routed(0);
        (void)rig.step->route(in);
        CHECK(l2_writes() - l2_0 == 4U);  // invalidated: both idx and group_weights rewritten
        rig.step->end(decode_step);
    }

    SUBCASE("device_routed zeroes a dirty cold staging row once, then writes nothing") {
        MiniMoeDeviceRig rig(gguf, profile_path, {.fast_path = true});
        rig.step->begin(decode_step);

        // Layer 1 is partial: experts 10 and 11 are Cold, so cold() writes row 0 of the 32-row staging.
        const std::array<std::int32_t, kK> picks{10, 11};
        const std::array<float, kK> weights{0.5F, 0.5F};
        const std::vector<bfloat16> x(static_cast<std::size_t>(kDim), bfloat16(1.0F));
        const ttiom::dense::MoeInput in{
            .step = decode_step, .layer = 1, .rows = 1, .k = kK, .picks = picks, .weights = weights, .x_host = [&x] {
                return std::span<const bfloat16>(x);
            }};
        (void)rig.step->route(in);
        rig.step->cold(in);

        const auto l3_writes = [&] {
            const ttiom::perf::Totals t = rig.bd.totals();
            return t.class_writes[static_cast<std::size_t>(ttiom::perf::Write::l3)];
        };
        const auto l3_bytes = [&] {
            const ttiom::perf::Totals t = rig.bd.totals();
            return t.write_bytes;
        };
        const std::uint64_t before_writes = l3_writes();
        const std::uint64_t before_bytes = l3_bytes();
        rig.step->device_routed(0);
        CHECK(l3_writes() - before_writes == 1U);
        CHECK(l3_bytes() - before_bytes == static_cast<std::uint64_t>(kDim) * sizeof(float));
        rig.step->device_routed(0);
        CHECK(l3_writes() - before_writes == 1U);  // clean now: no further zero write
        rig.step->end(decode_step);
    }
}
