// SPDX-License-Identifier: Apache-2.0

// Host tests for the MoeHook fast-path interface and MoeStep's entry points (015-QW4-PERF/MOE/FAST-PATH): hook
// defaults, is_fast_path == fast_layer, fast_path_bindings / picks_out_tensor gating on fakes, device_routed's
// CompactStage invalidation and cold-staging clearing, and out-of-range layer rejection.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "fakes.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace {

using ttiom::MoeOptions;
using ttiom::MoeStep;
using ttiom::dense::Mode;
using ttiom::placement::CardPlacement;
using ttiom::test::moe::Driver;
using ttiom::test::moe::kChunk;
using ttiom::test::moe::kDecodeRows;
using ttiom::test::moe::kLayers;
using ttiom::test::moe::load_profile;
using ttiom::test::moe::make_backend;
using ttiom::test::moe::RecordingPolicy;
using ttiom::test::moe::uniform;
using ttiom::test::moe::World;

constexpr int kExperts256 = 256;

int pick256(int layer, std::int64_t pos, int j) {
    return static_cast<int>(((pos * 7) + (std::int64_t{j} * 17) + (std::int64_t{layer} * 13)) % kExperts256);
}

constexpr ttiom::moe::MoeShape kShape256{
    .backbone_layers = kLayers,
    .experts = kExperts256,
    .k = ttiom::test::moe::kK,
    .dim = 5120,
    .inter = 2304,
    .swiglu_limit = 10.0F};

struct FastRig {
    World world;
    ttiom::placement::UsageProfile profile = load_profile(kExperts256);
    RecordingPolicy* policy = nullptr;
    std::unique_ptr<MoeStep> step;

    FastRig(
        CardPlacement p,
        MoeOptions options = {},
        int hot_variants = 2,
        std::function<int(int layer, int expert)> slot_fn = [](int, int e) { return e; }) {
        world.experts = kExperts256;
        world.cache_bytes = 10'000'000;
        world.hot_variants = hot_variants;
        world.hot_variant = hot_variants > 1 ? 1 : 0;
        world.commit_results = false;
        world.decide = [](std::size_t) { return ttiom::placement::Decisions{}; };
        world.slot = std::move(slot_fn);
        auto pol = std::make_unique<RecordingPolicy>(world, std::vector<CardPlacement>{std::move(p)});
        policy = pol.get();
        step = ttiom::moe::testing::make(
            make_backend(world), kShape256, std::move(pol), profile, nullptr, std::move(options));
        ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);
    }

    Driver driver(ttiom::test::moe::Picks picks = pick256) {
        return Driver{.step = *step, .world = &world, .picks = std::move(picks)};
    }
};

}  // namespace

TEST_CASE("FAST-PATH: MoeHook defaults leave a hook non-fast and allocation-free") {
    struct Hook final : ttiom::dense::MoeHook {
        int route(const ttiom::dense::MoeInput&) override { return 0; }
        void hot(const ttiom::dense::MoeDeviceInput&) override {}
        void cold(const ttiom::dense::MoeInput&) override {}
        void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor&) override {}
    } hook;
    for (const int l : {0, 17, 39}) {
        CHECK_FALSE(hook.is_fast_path(l));
        CHECK_NOTHROW(hook.device_routed(l));
        CHECK_FALSE(hook.fast_path_bindings(l).has_value());
    }
    CHECK(hook.picks_out_tensor() == nullptr);
    CHECK_NOTHROW(hook.enqueue_picks(0));
    CHECK_NOTHROW(hook.enqueue_picks((std::uint64_t{1} << 39) | 1U));
    CHECK_NOTHROW(hook.cq0_finished());
    CHECK_NOTHROW(hook.drain_pending());
    CHECK_FALSE(hook.drafter_step_begin(true));
    CHECK_FALSE(hook.drafter_step_begin(false));
    CHECK_NOTHROW(hook.drafter_enqueue_picks(0, 0));
}

TEST_CASE("FAST-PATH: is_fast_path mirrors fast_layer; bindings and picks_out are gated off on fakes or disabled") {
    SUBCASE("fast_path=true") {
        MoeOptions opts;
        opts.fast_path = true;
        FastRig rig(uniform(kExperts256), opts);

        CHECK(rig.step->picks_out_tensor() == nullptr);
        CHECK_FALSE(rig.step->fast_path_bindings(0).has_value());
        CHECK_THROWS_AS((void)rig.step->fast_path_bindings(-1), std::out_of_range);
        CHECK_THROWS_AS((void)rig.step->fast_path_bindings(kLayers), std::out_of_range);

        Driver d = rig.driver();
        d.run(Mode::Decode, 0, 1);
        for (int l = 0; l < kLayers; ++l) {
            CHECK(rig.step->fast_layer(l));
            CHECK(rig.step->is_fast_path(l));
            CHECK_FALSE(rig.step->fast_path_bindings(l).has_value());  // host FakeDeviceWork has no tensors
        }
        CHECK_FALSE(rig.step->fast_layer(40));
        CHECK_FALSE(rig.step->is_fast_path(40));

        // Multi-row steps are not fast-path eligible.
        rig.world.eligibility_writes.clear();
        d.run(Mode::Decode, 1, 2);
        for (int l = 0; l < kLayers; ++l) {
            CHECK_FALSE(rig.step->fast_layer(l));
            CHECK_FALSE(rig.step->is_fast_path(l));
        }
    }

    SUBCASE("fast_path=false") {
        MoeOptions opts;
        opts.fast_path = false;
        FastRig rig(uniform(kExperts256), opts);
        Driver d = rig.driver();
        d.run(Mode::Decode, 0, 1);
        for (int l = 0; l < kLayers; ++l) {
            CHECK_FALSE(rig.step->fast_layer(l));
            CHECK_FALSE(rig.step->is_fast_path(l));
            CHECK_FALSE(rig.step->fast_path_bindings(l).has_value());
        }
        CHECK(rig.step->picks_out_tensor() == nullptr);
    }
}

TEST_CASE("FAST-PATH: device_routed invalidates compact tables and clears a dirty cold staging row once") {
    MoeOptions opts;
    opts.fast_path = true;
    opts.breakdown = nullptr;

    SUBCASE("dirty cold staging from a host-routed layer is zeroed once") {
        FastRig rig(uniform(kExperts256), opts, 2, [](int, int e) { return e == 5 ? -1 : e; });
        Driver d =
            rig.driver([](int /*layer*/, std::int64_t /*pos*/, int j) { return j == 0 ? 5 : (j + 1) % kExperts256; });
        d.run(Mode::Decode, 0, 1);
        // Layer 0 had Cold picks, so its cold() wrote staging row 0.
        REQUIRE(rig.world.cold_writes.size() == static_cast<std::size_t>(kLayers));
        CHECK_FALSE(rig.world.cold_writes.front().zero);
        CHECK(rig.world.cold_writes.front().rows == 1);

        rig.world.cold_writes.clear();
        rig.world.invalidated_compact.clear();

        rig.step->device_routed(0);
        CHECK(rig.world.invalidated_compact == std::vector<int>{0});
        REQUIRE(rig.world.cold_writes.size() == 1);
        CHECK(rig.world.cold_writes[0].R == kDecodeRows);
        CHECK(rig.world.cold_writes[0].first_row == 0);
        CHECK(rig.world.cold_writes[0].rows == 1);
        CHECK(rig.world.cold_writes[0].zero);
        const std::vector<float>& staging = rig.world.staging.at(kDecodeRows);
        CHECK(std::all_of(staging.begin(), staging.begin() + 5120, [](float v) { return v == 0.0F; }));

        rig.world.cold_writes.clear();
        rig.step->device_routed(0);
        CHECK(rig.world.invalidated_compact == std::vector<int>{0, 0});
        CHECK(rig.world.cold_writes.empty());
    }

    SUBCASE("clean cold staging: no writes") {
        FastRig rig(uniform(kExperts256), opts);
        Driver d = rig.driver();
        d.run(Mode::Decode, 0, 1);
        rig.world.cold_writes.clear();
        rig.world.invalidated_compact.clear();
        rig.step->device_routed(7);
        CHECK(rig.world.invalidated_compact == std::vector<int>{7});
        CHECK(rig.world.cold_writes.empty());
    }

    SUBCASE("bounds and unprepared checks") {
        FastRig rig(uniform(kExperts256), opts);
        CHECK_THROWS_AS(rig.step->device_routed(-1), std::out_of_range);
        CHECK_THROWS_AS(rig.step->device_routed(kLayers), std::out_of_range);

        // A MoeStep over fakes before prepare() rejects device_routed with std::logic_error.
        World world;
        world.experts = kExperts256;
        auto profile = load_profile(kExperts256);
        auto pol = std::make_unique<RecordingPolicy>(world, std::vector<CardPlacement>{uniform(kExperts256)});
        auto fresh = ttiom::moe::testing::make(make_backend(world), kShape256, std::move(pol), profile, nullptr, opts);
        CHECK_THROWS_AS(fresh->device_routed(0), std::logic_error);
        CHECK_FALSE(fresh->fast_path_bindings(0).has_value());
    }
}
