// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "../engine/support/mini_gguf.hpp"
#include "fakes.hpp"
#include "temp_dir.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace {

using namespace ttiom::test::moe;
using ttiom::HotPick;
using ttiom::MoeOptions;
using ttiom::MoeStep;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::MoeDeviceInput;
using ttiom::dense::MoeInput;
using ttiom::dense::Step;
using ttiom::test::TempDir;

ttiom::placement::UsageProfile drafter_profile() {
    return ttiom::placement::UsageProfile::load({.layers = kLayers, .experts = 384, .k = kK, .drafter_layers = 1});
}

}  // namespace

TEST_CASE("MOE drafter: route/variants/hot on layer 40 use drafter_hot, count row 40, leave heat unchanged") {
    TempDir tmp;
    const ttiom::GgufSet drafter(ttiom::test::engine::write_mini_gguf(
        tmp.path("drafter.gguf"), {.layers = 40, .experts = 4, .hidden = 64, .intermediate = 64, .drafter = true}));
    World world;
    world.drafter_hot_variants = 3;
    world.drafter_hot_variant = 2;
    auto profile = drafter_profile();
    auto policy = std::make_unique<RecordingPolicy>(
        world, std::vector<placement::CardPlacement>{{.slots = std::vector<std::uint16_t>(kLayers, 4)}});
    RecordingPolicy* policy_ptr = policy.get();
    auto shape = kShape;
    shape.drafter_layers = 1;
    MoeOptions options;
    options.drafter = &drafter;

    auto step = ttiom::moe::testing::make(make_backend(world), shape, std::move(policy), profile, nullptr, options);
    ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);

    CHECK(step->variants(kLayers) == 3);

    // Snapshot row 40 and layer 0 counts before routing.
    std::vector<std::uint64_t> before40(profile.counts(kLayers).begin(), profile.counts(kLayers).end());
    std::vector<std::uint64_t> before0(profile.counts(0).begin(), profile.counts(0).end());

    const std::vector<std::int32_t> tokens{1, 2};
    const Step s{.mode = Mode::Decode, .tokens = tokens, .start_pos = 0, .logits = Logits::None};
    const std::vector<std::int32_t> active_rows{3, 7};
    const std::vector<std::int32_t> picks{1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15};
    const std::vector<float> weights(12, 0.25f);
    const MoeInput in{
        .step = s,
        .layer = kLayers,
        .rows = 2,
        .k = kK,
        .picks = picks,
        .weights = weights,
        .x_host = {},
        .active_rows = active_rows};

    const int variant = step->route(in);
    CHECK(variant == 2);
    REQUIRE(world.drafter_write_picks.size() == 1);
    CHECK(world.drafter_write_picks[0].layer == 0);
    CHECK(world.drafter_write_picks[0].R == kDecodeRows);
    REQUIRE(world.drafter_write_picks[0].picks.size() == 12);
    CHECK(world.drafter_write_picks[0].picks[0].row == 3);
    CHECK(world.drafter_write_picks[0].picks[0].expert == 1);
    CHECK(world.drafter_write_picks[0].picks[0].slot == 1);
    CHECK(world.drafter_write_picks[0].picks[6].row == 7);
    CHECK(world.drafter_write_picks[0].picks[6].expert == 10);
    CHECK(world.drafter_write_picks[0].picks[6].slot == 10);

    // Usage Profile row 40 increased by +1 per pick; Backbone row 0 and Policy untouched.
    const auto after40 = profile.counts(kLayers);
    std::uint64_t delta40 = 0;
    for (std::size_t e = 0; e < after40.size(); ++e) {
        delta40 += after40[e] - before40[e];
    }
    CHECK(delta40 == 12);
    for (std::int32_t e : picks) {
        CHECK(after40[static_cast<std::size_t>(e)] == before40[static_cast<std::size_t>(e)] + 1);
    }
    const auto after0 = profile.counts(0);
    CHECK(std::vector<std::uint64_t>(after0.begin(), after0.end()) == before0);
    CHECK(policy_ptr->observed.empty());
    CHECK(policy_ptr->ticks.empty());
    CHECK(world.cold_runs.empty());
}

TEST_CASE("MOE drafter: route on layer 40 without drafter_layers throws invalid_argument") {
    World world;
    auto profile = ttiom::placement::UsageProfile::load({.layers = kLayers, .experts = 384, .k = kK});
    auto policy = std::make_unique<RecordingPolicy>(
        world, std::vector<placement::CardPlacement>{{.slots = std::vector<std::uint16_t>(kLayers, 4)}});
    auto step = ttiom::moe::testing::make(make_backend(world), kShape, std::move(policy), profile, nullptr, {});
    ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);

    const std::vector<std::int32_t> tokens{1};
    const Step s{.mode = Mode::Decode, .tokens = tokens, .start_pos = 0, .logits = Logits::None};
    const std::vector<std::int32_t> picks(kK, 0);
    const std::vector<float> weights(kK, 0.25f);
    const MoeInput in{.step = s, .layer = kLayers, .rows = 1, .k = kK, .picks = picks, .weights = weights};
    CHECK_THROWS_AS((void)step->route(in), std::invalid_argument);
}
