// SPDX-License-Identifier: Apache-2.0

// Host unit tests for MoeStep's device slot map, per-layer generation counter, Fast-path Layer eligibility flags,
// CQ0 dirty-checking write sizes, and perf::Breakdown fast_layers counter (015-QW4-PERF/MOE/SLOT-MAP).

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "fakes.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace {

using ttiom::MoeOptions;
using ttiom::MoeStep;
using ttiom::SkipCandidates;
using ttiom::dense::Mode;
using ttiom::placement::CardPlacement;
using ttiom::placement::Decisions;
using ttiom::placement::Eviction;
using ttiom::placement::Promotion;
using ttiom::placement::Result;
using ttiom::test::moe::Driver;
using ttiom::test::moe::kChunk;
using ttiom::test::moe::kDecodeRows;
using ttiom::test::moe::kK;
using ttiom::test::moe::kLayers;
using ttiom::test::moe::load_profile;
using ttiom::test::moe::make_backend;
using ttiom::test::moe::placement_of;
using ttiom::test::moe::RecordingPolicy;
using ttiom::test::moe::Row;
using ttiom::test::moe::uniform;
using ttiom::test::moe::World;

constexpr int kExperts256 = 256;
constexpr std::uint16_t kColdSlot = 0xFFFF;
constexpr std::uint64_t kSlotMapRowBytes = 512;
constexpr std::uint64_t kEligibilityBytes = 164;

constexpr ttiom::moe::MoeShape kShape256{
    .backbone_layers = kLayers, .experts = kExperts256, .k = kK, .dim = 5120, .inter = 2304, .swiglu_limit = 10.0F};

int pick256(int layer, std::int64_t pos, int j) {
    return static_cast<int>(((pos * 7) + (std::int64_t{j} * 17) + (std::int64_t{layer} * 13)) % kExperts256);
}

struct SlotMapRig {
    World world;
    ttiom::placement::UsageProfile profile = load_profile(kExperts256);
    RecordingPolicy* policy = nullptr;
    std::unique_ptr<MoeStep> step;

    SlotMapRig(
        CardPlacement p,
        MoeOptions options = {},
        int hot_variants = 2,
        std::function<int(int layer, int expert)> slot_fn = [](int, int e) { return e; }) {
        world.experts = kExperts256;
        world.cache_bytes = 10'000'000;
        world.hot_variants = hot_variants;
        world.hot_variant = hot_variants > 1 ? 1 : 0;
        world.commit_results = false;
        world.decide = [](std::size_t) { return Decisions{}; };
        world.slot = std::move(slot_fn);
        auto pol = std::make_unique<RecordingPolicy>(world, std::vector<CardPlacement>{std::move(p)});
        policy = pol.get();
        step = ttiom::moe::testing::make(
            make_backend(world), kShape256, std::move(pol), profile, nullptr, std::move(options));
        ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);
    }

    Driver driver() { return Driver{.step = *step, .world = &world, .picks = pick256}; }
};

}  // namespace

TEST_CASE("SLOT-MAP: accessors, bounds checks, and initial sync on host fakes") {
    ttiom::perf::Breakdown bd;
    MoeOptions opts;
    opts.fast_path = false;
    opts.breakdown = &bd;
    SlotMapRig rig(uniform(kExperts256), opts);

    // Host fakes expose null device tensor pointers.
    CHECK(rig.step->slot_map_tensor() == nullptr);
    CHECK(rig.step->eligibility_tensor() == nullptr);

    // Before the first begin(): layer_gen starts at 1, eligibility starts at 0.
    for (int l = 0; l < kLayers; ++l) {
        CHECK(rig.step->layer_generation(l) == 1);
        CHECK_FALSE(rig.step->fast_layer(l));
    }
    CHECK_FALSE(rig.step->fast_layer(40));

    // Bounds checks.
    CHECK_THROWS_AS((void)rig.step->layer_generation(-1), std::out_of_range);
    CHECK_THROWS_AS((void)rig.step->layer_generation(40), std::out_of_range);
    CHECK_THROWS_AS((void)rig.step->fast_layer(-1), std::out_of_range);
    CHECK_THROWS_AS((void)rig.step->fast_layer(41), std::out_of_range);

    // First begin() syncs all 40 Backbone rows (512 B each), 0 eligibility writes (still all 0).
    Driver d = rig.driver();
    const auto before1 = bd.totals();
    d.run(Mode::Decode, 0, 1);
    const auto step1 = bd.totals() - before1;
    CHECK(rig.world.slot_map_writes.size() == static_cast<std::size_t>(kLayers));
    CHECK(rig.world.eligibility_writes.empty());
    CHECK(step1.class_writes[static_cast<std::size_t>(ttiom::perf::Write::p)] == static_cast<std::uint64_t>(kLayers));
    CHECK(step1.fast_steps == 1);
    CHECK(step1.fast_layers_sum == 0);
    CHECK(step1.fast_layers_min == 0);
    for (int l = 0; l < kLayers; ++l) {
        CHECK(rig.world.slot_map_writes[static_cast<std::size_t>(l)].layer == l);
        for (int e = 0; e < kExperts256; ++e) {
            CHECK(rig.world.slot_map_writes[static_cast<std::size_t>(l)].row[static_cast<std::size_t>(e)] == e);
        }
    }

    // Second unchanged step: 0 slot_map writes and 0 eligibility writes.
    rig.world.slot_map_writes.clear();
    const auto before2 = bd.totals();
    d.run(Mode::Decode, 1, 1);
    const auto step2 = bd.totals() - before2;
    CHECK(rig.world.slot_map_writes.empty());
    CHECK(rig.world.eligibility_writes.empty());
    CHECK(step2.class_writes[static_cast<std::size_t>(ttiom::perf::Write::p)] == 0);
}

TEST_CASE("SLOT-MAP: layer_gen increments on initial load, done Promotions, and Evictions (not non-done)") {
    ttiom::perf::Breakdown bd;
    MoeOptions opts;
    opts.fast_path = true;
    opts.breakdown = &bd;

    std::array<std::array<int, kExperts256>, kLayers> map{};
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts256; ++e) {
            map[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)] = e;
        }
    }
    SlotMapRig rig(uniform(kExperts256), opts, 2, [&](int l, int e) {
        return map[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)];
    });

    // Blocking initial load increments layer_gen for every Backbone layer immediately.
    rig.step->load_initial_experts(true);
    for (int l = 0; l < kLayers; ++l) {
        CHECK(rig.step->layer_generation(l) == 2);
    }

    Driver d = rig.driver();
    // Step 1 syncs all 40 rows once, and schedules:
    //  - Promotion id=10 on layer 3 (will finish done)
    //  - Promotion id=11 on layer 5 (will finish failed)
    //  - Promotion id=12 on layer 7 (will finish cancelled)
    rig.world.decide = [](std::size_t n) {
        Decisions dec;
        if (n == 1) {
            dec.promote = {
                Promotion{.id = 10, .layer = 3, .expert = 9, .replaces = 2},
                Promotion{.id = 11, .layer = 5, .expert = 4, .replaces = 1},
                Promotion{.id = 12, .layer = 7, .expert = 8, .replaces = 0},
            };
        } else if (n == 2) {
            dec.evict = {Eviction{.layer = 11, .expert = 6}};
        }
        return dec;
    };
    d.run(Mode::Decode, 0, 1);
    REQUIRE(rig.world.slot_map_writes.size() == static_cast<std::size_t>(kLayers));
    REQUIRE(rig.world.eligibility_writes.size() == 1);  // 0 -> all 1s

    // Before step 2: commit results for 10 (done), 11 (failed), 12 (cancelled), and update layer 3's residency.
    rig.world.slot_map_writes.clear();
    rig.world.eligibility_writes.clear();
    map[3][2] = -1;
    map[3][9] = 42;
    rig.world.cache_commit_results.push_back({
        Result{.id = 10, .status = Result::Status::done, .bytes = 1, .queue_ms = 0, .read_ms = 0, .upload_ms = 0},
        Result{.id = 11, .status = Result::Status::failed, .bytes = 0, .queue_ms = 0, .read_ms = 0, .upload_ms = 0},
        Result{.id = 12, .status = Result::Status::cancelled, .bytes = 0, .queue_ms = 0, .read_ms = 0, .upload_ms = 0},
    });

    const auto before2 = bd.totals();
    d.run(Mode::Decode, 1, 1);
    const auto step2 = bd.totals() - before2;

    // Only layer 3 bumped (2 -> 3); layers 5, 7, and all others stayed at 2.
    CHECK(rig.step->layer_generation(3) == 3);
    CHECK(rig.step->layer_generation(5) == 2);
    CHECK(rig.step->layer_generation(7) == 2);
    CHECK(rig.step->layer_generation(0) == 2);

    // Exactly 1 slot_map row written (layer 3, 512 B), plus 1 eligibility write (164 B because layer 3 became cold).
    REQUIRE(rig.world.slot_map_writes.size() == 1);
    CHECK(rig.world.slot_map_writes[0].layer == 3);
    CHECK(rig.world.slot_map_writes[0].row[2] == kColdSlot);
    CHECK(rig.world.slot_map_writes[0].row[9] == 42);
    REQUIRE(rig.world.eligibility_writes.size() == 1);
    CHECK(rig.world.eligibility_writes[0][3] == 0U);
    CHECK(rig.world.eligibility_writes[0][0] == 1U);
    CHECK(step2.class_writes[static_cast<std::size_t>(ttiom::perf::Write::p)] == 2);
    CHECK(step2.fast_layers_sum == 39);
    CHECK(step2.fast_layers_min == 39);

    // Step 3: standalone Eviction on layer 11 (scheduled in step 2 tick) dirties only layer 11.
    rig.world.slot_map_writes.clear();
    rig.world.eligibility_writes.clear();
    map[11][6] = -1;
    const auto before3 = bd.totals();
    d.run(Mode::Decode, 2, 1);
    const auto step3 = bd.totals() - before3;
    CHECK(rig.step->layer_generation(11) == 3);
    CHECK(rig.step->layer_generation(3) == 3);
    REQUIRE(rig.world.slot_map_writes.size() == 1);
    CHECK(rig.world.slot_map_writes[0].layer == 11);
    CHECK(rig.world.slot_map_writes[0].row[6] == kColdSlot);
    REQUIRE(rig.world.eligibility_writes.size() == 1);
    CHECK(rig.world.eligibility_writes[0][11] == 0U);
    CHECK(step3.fast_layers_sum == 38);

    // Step 4: unchanged -> 0 slot_map writes, 0 eligibility writes, 0 Write::p.
    rig.world.slot_map_writes.clear();
    rig.world.eligibility_writes.clear();
    const auto before4 = bd.totals();
    d.run(Mode::Decode, 3, 1);
    const auto step4 = bd.totals() - before4;
    CHECK(rig.world.slot_map_writes.empty());
    CHECK(rig.world.eligibility_writes.empty());
    CHECK(step4.class_writes[static_cast<std::size_t>(ttiom::perf::Write::p)] == 0);
    CHECK(step4.fast_layers_sum == 38);
}

TEST_CASE("SLOT-MAP: async load_initial_experts callback dirties all layers on next begin()") {
    MoeOptions opts;
    opts.fast_path = true;
    SlotMapRig rig(uniform(kExperts256), opts);
    Driver d = rig.driver();

    // First step runs before async initial load finishes.
    d.run(Mode::Decode, 0, 1);
    CHECK(rig.step->layer_generation(0) == 1);
    rig.world.slot_map_writes.clear();

    bool user_cb_ran = false;
    rig.step->load_initial_experts(false, [&](const ttiom::InitialLoadReport&) { user_cb_ran = true; });
    REQUIRE(rig.world.initial_load_done);

    // Simulate CACHE's thread firing the completion callback.
    std::thread cache_thread([&] { rig.world.initial_load_done(ttiom::InitialLoadReport{}); });
    cache_thread.join();
    CHECK(user_cb_ran);
    // Callback never mutates layer_gen off the Step Thread.
    CHECK(rig.step->layer_generation(0) == 1);

    // Next begin() on Step Thread consumes the atomic flag, bumps layer_gen, and resyncs all 40 rows.
    d.run(Mode::Decode, 1, 1);
    CHECK(rig.step->layer_generation(0) == 2);
    CHECK(rig.step->layer_generation(39) == 2);
    CHECK(rig.world.slot_map_writes.size() == static_cast<std::size_t>(kLayers));
}

TEST_CASE("SLOT-MAP: eligibility predicates and dirty-checked 164 B writes") {
    SUBCASE("mixed layers: slots, all_mapped, variants, Drafter row 40, mode, and row count") {
        ttiom::perf::Breakdown bd;
        MoeOptions opts;
        opts.fast_path = true;
        opts.breakdown = &bd;

        // Layer 0..36: 256 slots, all mapped, variants=2 -> eligible (37 layers)
        // Layer 37: 255 slots -> ineligible
        // Layer 38: 256 slots, expert 17 cold (-1) -> ineligible
        // Layer 39: 256 slots, all mapped, variants=1 -> ineligible
        std::vector<std::uint16_t> slots(kLayers, kExperts256);
        slots[37] = 255;
        SlotMapRig rig(placement_of(slots), opts, 2, [](int l, int e) {
            if (l == 37 && e == 255) {
                return -1;
            }
            if (l == 38 && e == 17) {
                return -1;
            }
            return e;
        });
        rig.world.hot_variants_of = [](int l) { return l == 39 ? 1 : 2; };
        Driver d = rig.driver();

        // Step 1: 1-row Decode -> 37 fast layers, 1 eligibility write (164 B).
        const auto b1 = bd.totals();
        d.run(Mode::Decode, 0, 1);
        const auto t1 = bd.totals() - b1;
        CHECK(t1.fast_steps == 1);
        CHECK(t1.fast_layers_sum == 37);
        CHECK(t1.fast_layers_min == 37);
        REQUIRE(rig.world.eligibility_writes.size() == 1);
        for (int l = 0; l < 37; ++l) {
            CHECK(rig.step->fast_layer(l));
            CHECK(rig.world.eligibility_writes[0][static_cast<std::size_t>(l)] == 1U);
        }
        CHECK_FALSE(rig.step->fast_layer(37));
        CHECK_FALSE(rig.step->fast_layer(38));
        CHECK_FALSE(rig.step->fast_layer(39));
        CHECK_FALSE(rig.step->fast_layer(40));
        CHECK(rig.world.eligibility_writes[0][37] == 0U);
        CHECK(rig.world.eligibility_writes[0][38] == 0U);
        CHECK(rig.world.eligibility_writes[0][39] == 0U);
        CHECK(rig.world.eligibility_writes[0][40] == 0U);
        // Step 1 Write::p = 40 slot_map rows (512 B each) + 1 eligibility (164 B).
        CHECK(t1.class_writes[static_cast<std::size_t>(ttiom::perf::Write::p)] == 41);

        // Step 2: identical 1-row Decode -> 0 eligibility writes, 0 Write::p.
        rig.world.eligibility_writes.clear();
        const auto b2 = bd.totals();
        d.run(Mode::Decode, 1, 1);
        const auto t2 = bd.totals() - b2;
        CHECK(rig.world.eligibility_writes.empty());
        CHECK(t2.class_writes[static_cast<std::size_t>(ttiom::perf::Write::p)] == 0);
        CHECK(t2.fast_layers_sum == 37);

        // Step 3: 2-row Decode with hot_variants == 2 (only G=8, needs G=16 -> variant 2) -> ineligible (164 B).
        const auto b3 = bd.totals();
        d.run(Mode::Decode, 2, 2);
        const auto t3 = bd.totals() - b3;
        REQUIRE(rig.world.eligibility_writes.size() == 1);
        CHECK(rig.world.eligibility_writes[0] == std::array<std::uint32_t, 41>{});
        CHECK_FALSE(rig.step->fast_layer(0));
        CHECK(t3.class_writes[static_cast<std::size_t>(ttiom::perf::Write::p)] == 1);
        CHECK(t3.fast_layers_sum == 0);
        // Write bytes for that step include 164 B for eligibility on top of L2/L3.
        CHECK(t3.write_bytes >= kEligibilityBytes);

        // Step 4: 1-row Prefill (already all 0s) -> 0 eligibility writes.
        rig.world.eligibility_writes.clear();
        d.run(Mode::Prefill, 4, 1);
        CHECK(rig.world.eligibility_writes.empty());
        CHECK_FALSE(rig.step->fast_layer(0));

        // Step 5: 1-row Score (already all 0s) -> 0 eligibility writes.
        d.run(Mode::Score, 5, 1);
        CHECK(rig.world.eligibility_writes.empty());

        // Step 6: 1-row Verify via per-row modes -> eligible (flips to 37 fast layers, 1 write of 164 B).
        d.run_rows({Row{.session = 0, .pos = 6, .mode = Mode::Verify}});
        rig.step->commit(0, 1);
        REQUIRE(rig.world.eligibility_writes.size() == 1);
        CHECK(rig.step->fast_layer(0));

        // Step 7: 1-row Decode via per-row modes -> already 37 fast layers (0 eligibility writes).
        rig.world.eligibility_writes.clear();
        d.run_rows({Row{.session = 0, .pos = 7, .mode = Mode::Decode}});
        CHECK(rig.world.eligibility_writes.empty());
        CHECK(rig.step->fast_layer(0));
    }

    SUBCASE("MULTI-ROW: 1..16 Decode/Verify eligible with variant gating; >16, Prefill, Score, mixed ineligible") {
        ttiom::perf::Breakdown bd;
        MoeOptions opts;
        opts.fast_path = true;
        opts.breakdown = &bd;
        // All 40 layers have 256 slots; layers 0..38 have all 5 compact buckets (variants=6), layer 39 has 3 (G=8,16).
        SlotMapRig rig(uniform(kExperts256), opts, 6);
        rig.world.hot_variants_of = [](int l) { return l == 39 ? 3 : 6; };
        Driver d = rig.driver();

        // 2-row Decode (variant 2, G=16): all 40 layers have variants > 2.
        d.run(Mode::Decode, 0, 2);
        CHECK(rig.step->fast_layer(0));
        CHECK(rig.step->fast_layer(39));

        // 4-row Verify (variant 3, G=32): layers 0..38 have variants > 3, layer 39 (variants=3) is ineligible.
        d.run_rows({
            Row{.session = 0, .pos = 2, .mode = Mode::Verify},
            Row{.session = 0, .pos = 3, .mode = Mode::Verify},
            Row{.session = 0, .pos = 4, .mode = Mode::Verify},
            Row{.session = 0, .pos = 5, .mode = Mode::Verify},
        });
        rig.step->commit(0, 2);
        CHECK(rig.step->fast_layer(0));
        CHECK(rig.step->fast_layer(38));
        CHECK_FALSE(rig.step->fast_layer(39));

        // 16-row Decode (variant 5, G=128): layers 0..38 eligible, layer 39 ineligible.
        d.run(Mode::Decode, 6, 16);
        CHECK(rig.step->fast_layer(0));
        CHECK(rig.step->fast_layer(38));
        CHECK_FALSE(rig.step->fast_layer(39));

        // 17-row Decode (> 16): all layers ineligible.
        d.run(Mode::Decode, 22, 17);
        CHECK_FALSE(rig.step->fast_layer(0));

        // Mixed Decode + Verify (<= 16): eligible.
        d.run_rows({
            Row{.session = 0, .pos = 39, .mode = Mode::Decode},
            Row{.session = 1, .pos = 1, .mode = Mode::Verify},
            Row{.session = 1, .pos = 2, .mode = Mode::Verify},
        });
        rig.step->commit(1, 1);
        CHECK(rig.step->fast_layer(0));

        // Mixed Decode + Prefill: ineligible.
        d.run_rows({
            Row{.session = 0, .pos = 40, .mode = Mode::Decode},
            Row{.session = 1, .pos = 3, .mode = Mode::Prefill},
        });
        CHECK_FALSE(rig.step->fast_layer(0));

        // Mixed Decode + Score: ineligible.
        d.run_rows({
            Row{.session = 0, .pos = 41, .mode = Mode::Decode},
            Row{.session = 1, .pos = 4, .mode = Mode::Score},
        });
        CHECK_FALSE(rig.step->fast_layer(0));
    }

    SUBCASE("all_cold (moe.reproducible_tier=host) forces eligibility 0 and fast_layers 0") {
        ttiom::perf::Breakdown bd;
        MoeOptions opts;
        opts.fast_path = true;
        opts.reproducible = true;
        opts.all_cold = true;
        opts.breakdown = &bd;
        SlotMapRig rig(uniform(kExperts256), opts);
        Driver d = rig.driver();
        d.run(Mode::Decode, 0, 1);
        for (int l = 0; l < kLayers; ++l) {
            CHECK_FALSE(rig.step->fast_layer(l));
        }
        CHECK(rig.world.eligibility_writes.empty());
        CHECK(bd.totals().fast_steps == 1);
        CHECK(bd.totals().fast_layers_sum == 0);
        CHECK(bd.totals().fast_layers_min == 0);
    }

    SUBCASE("moe.skip.candidates != off forces eligibility 0 and fast_layers 0") {
        for (const SkipCandidates cand : {SkipCandidates::offline, SkipCandidates::cold}) {
            CAPTURE(static_cast<int>(cand));
            ttiom::perf::Breakdown bd;
            MoeOptions opts;
            opts.fast_path = true;
            opts.skip.candidates = cand;
            opts.breakdown = &bd;
            SlotMapRig rig(uniform(kExperts256), opts);
            Driver d = rig.driver();
            d.run(Mode::Decode, 0, 1);
            CHECK_FALSE(rig.step->fast_layer(0));
            CHECK(rig.world.eligibility_writes.empty());
            CHECK(bd.totals().fast_layers_sum == 0);
        }
    }

    SUBCASE("exact CQ0 byte accounting in begin(): 512 B per dirty slot_map row and 164 B per eligibility write") {
        ttiom::perf::Breakdown bd;
        MoeOptions opts;
        opts.fast_path = true;
        opts.breakdown = &bd;
        SlotMapRig rig(uniform(kExperts256), opts);
        const std::array<std::int32_t, 1> tok1{1};
        const std::array<std::int32_t, 2> tok2{1, 2};
        const ttiom::dense::Step dec1{
            .mode = Mode::Decode, .tokens = tok1, .start_pos = 0, .logits = ttiom::dense::Logits::None};
        const ttiom::dense::Step dec2{
            .mode = Mode::Decode, .tokens = tok2, .start_pos = 1, .logits = ttiom::dense::Logits::None};

        // First begin(): 40 dirty slot_map rows (40 * 512 B) + 1 eligibility write (164 B).
        const auto b0 = bd.totals();
        rig.step->begin(dec1);
        const auto t0 = bd.totals() - b0;
        CHECK(t0.writes == 41);
        CHECK(t0.write_bytes == (40 * kSlotMapRowBytes) + kEligibilityBytes);
        rig.step->end(dec1);

        // Unchanged begin(): 0 writes, 0 bytes.
        const auto b1 = bd.totals();
        rig.step->begin(dec1);
        const auto t1 = bd.totals() - b1;
        CHECK(t1.writes == 0);
        CHECK(t1.write_bytes == 0);
        rig.step->end(dec1);

        // Mode/rows change begin(): 0 slot_map writes, 1 eligibility write (164 B).
        const auto b2 = bd.totals();
        rig.step->begin(dec2);
        const auto t2 = bd.totals() - b2;
        CHECK(t2.writes == 1);
        CHECK(t2.write_bytes == kEligibilityBytes);
        rig.step->end(dec2);
    }
}
