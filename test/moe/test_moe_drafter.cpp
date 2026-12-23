// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "../engine/support/mini_gguf.hpp"
#include "fakes.hpp"
#include "temp_dir.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/perf/breakdown.hpp"
#include "ttiom/placement/trace.hpp"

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

constexpr int kDrafterLayer = 40;
constexpr int kFastExperts = 256;
constexpr int kFastPicks = 8;

// Built once per process and opened read-only; avoids rewriting ~1.5 MiB on every SUBCASE re-entry.
const ttiom::GgufSet& shared_mini_drafter_gguf() {
    struct Shared {
        TempDir tmp;
        ttiom::GgufSet gguf;
        Shared() :
            gguf(ttiom::test::engine::write_mini_gguf(
                tmp.path("drafter.gguf"),
                {.layers = 40, .experts = 4, .hidden = 64, .intermediate = 64, .drafter = true})) {}
    };
    static const Shared fixture;
    return fixture.gguf;
}

struct DrafterFastRig {
    World world;
    ttiom::placement::UsageProfile profile;
    std::filesystem::path trace_path;
    std::unique_ptr<ttiom::placement::TraceRecorder> trace;
    RecordingPolicy* policy = nullptr;
    std::unique_ptr<MoeStep> step;

    DrafterFastRig(
        int experts = kFastExperts,
        int picks = kFastPicks,
        bool fast_path = true,
        bool all_cold = false,
        bool device_tensors = true,
        int drafter_hot_variants = 2,
        bool with_trace = false,
        bool picks_dma = true,
        ttiom::perf::Breakdown* breakdown = nullptr) :
        profile(ttiom::placement::UsageProfile::load(
            {.layers = kLayers,
             .experts = static_cast<std::uint16_t>(experts),
             .k = static_cast<std::uint32_t>(picks),
             .drafter_layers = 1})) {
        world.experts = static_cast<std::uint16_t>(experts);
        world.picks = picks;
        world.device_tensors = device_tensors;
        world.picks_dma = picks_dma;
        world.drafter_hot_variants = drafter_hot_variants;
        world.cache_bytes = 10'000'000;
        world.commit_results = false;
        world.decide = [](std::size_t) { return ttiom::placement::Decisions{}; };
        world.slot = [](int, int e) { return e; };
        if (with_trace) {
            static int next_id = 0;
            ttiom::placement::Config cfg;
            trace_path = scratch_dir() / ("drafter-fast-" + std::to_string(next_id++) + ".trace");
            cfg.trace = trace_path;
            trace = ttiom::placement::open_trace(
                cfg,
                ttiom::placement::TraceDims{
                    .layers = static_cast<std::uint16_t>(kLayers),
                    .experts = static_cast<std::uint16_t>(experts),
                    .picks = static_cast<std::uint16_t>(picks)});
            REQUIRE(trace != nullptr);
        }
        auto pol = std::make_unique<RecordingPolicy>(
            world, std::vector<placement::CardPlacement>{uniform(static_cast<std::uint16_t>(experts))});
        policy = pol.get();
        MoeOptions opts;
        opts.fast_path = fast_path;
        opts.drafter = &shared_mini_drafter_gguf();
        opts.breakdown = breakdown;
        if (all_cold) {
            opts.reproducible = true;
            opts.all_cold = true;
        }
        auto shape = kShape;
        shape.experts = static_cast<std::uint16_t>(experts);
        shape.k = picks;
        shape.drafter_layers = 1;
        step = ttiom::moe::testing::make(make_backend(world), shape, std::move(pol), profile, trace.get(), opts);
        ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);
    }

    Driver driver() {
        return Driver{
            .step = *step, .world = &world, .picks = [experts = world.experts](int layer, std::int64_t pos, int j) {
                return static_cast<int>(((pos * 7) + (std::int64_t{j} * 17) + (std::int64_t{layer} * 13)) % experts);
            }};
    }

    // A zero-layer Backbone step assigns Session 0 request number 1 without routing.
    void begin_session() {
        Driver d = driver();
        d.layers = 0;
        d.run(Mode::Decode, 0, 1);
    }
};

void set_drafter_record(World& world, std::span<const std::uint16_t> ids, std::span<const std::uint32_t> bits) {
    REQUIRE(ids.size() <= 8);
    REQUIRE(bits.size() == ids.size());
    std::fill(world.drafter_picks_out.begin(), world.drafter_picks_out.end(), std::byte{0});
    std::memcpy(world.drafter_picks_out.data(), ids.data(), ids.size() * sizeof(std::uint16_t));
    std::memcpy(world.drafter_picks_out.data() + 32, bits.data(), bits.size() * sizeof(std::uint32_t));
}

std::uint32_t float_bits(float v) { return std::bit_cast<std::uint32_t>(v); }

std::vector<ttiom::placement::StepRecord> read_step_records(const std::filesystem::path& path) {
    ttiom::placement::TraceReader reader(path);
    std::vector<ttiom::placement::StepRecord> out;
    while (auto r = reader.next()) {
        if (const auto* s = std::get_if<ttiom::placement::StepRecord>(&*r)) {
            out.push_back(*s);
        }
    }
    return out;
}

}  // namespace

TEST_CASE("MOE drafter: route/variants/hot on layer 40 use drafter_hot, count row 40, leave heat unchanged") {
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
    options.drafter = &shared_mini_drafter_gguf();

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

TEST_CASE("DRAFTER-FAST: fast_path_bindings(40) gates on fast_path, picks, experts, variants and device tensors") {
    SUBCASE("positive") {
        DrafterFastRig rig;
        const auto bindings = rig.step->fast_path_bindings(kDrafterLayer);
        REQUIRE(bindings.has_value());
        CHECK(bindings->slot_map == rig.step->slot_map_tensor());
        CHECK(bindings->eligibility == rig.step->eligibility_tensor());
        CHECK(bindings->picks_out == rig.step->picks_out_tensor());
        REQUIRE(bindings->b_table.has_value());
        CHECK_THROWS_AS((void)rig.step->fast_path_bindings(-1), std::out_of_range);
        CHECK_THROWS_AS((void)rig.step->fast_path_bindings(kDrafterLayer + 1), std::out_of_range);
    }
    SUBCASE("fast_path=false") {
        DrafterFastRig rig(kFastExperts, kFastPicks, /*fast_path=*/false);
        CHECK_FALSE(rig.step->fast_path_bindings(kDrafterLayer).has_value());
    }
    SUBCASE("picks != 8") {
        DrafterFastRig rig(kFastExperts, kK);
        CHECK_FALSE(rig.step->fast_path_bindings(kDrafterLayer).has_value());
    }
    SUBCASE("experts != 256") {
        DrafterFastRig rig(384, kFastPicks);
        CHECK_FALSE(rig.step->fast_path_bindings(kDrafterLayer).has_value());
    }
    SUBCASE("drafter hot has no compact variant") {
        DrafterFastRig rig(kFastExperts, kFastPicks, true, false, true, /*drafter_hot_variants=*/1);
        CHECK_FALSE(rig.step->fast_path_bindings(kDrafterLayer).has_value());
    }
    SUBCASE("fakes without device tensors") {
        DrafterFastRig rig(kFastExperts, kFastPicks, true, false, /*device_tensors=*/false);
        CHECK_FALSE(rig.step->fast_path_bindings(kDrafterLayer).has_value());
    }
}

TEST_CASE("DRAFTER-FAST: drafter_step_begin dirty-writes eligibility[40] and invalidates compact on switches") {
    ttiom::perf::Breakdown bd;
    DrafterFastRig rig(kFastExperts, kFastPicks, true, false, true, 2, /*with_trace=*/false, /*picks_dma=*/true, &bd);
    CHECK_FALSE(rig.step->fast_layer(kDrafterLayer));

    const auto before = bd.totals();
    CHECK(rig.step->drafter_step_begin(true));
    const auto step1 = bd.totals() - before;
    CHECK(rig.step->fast_layer(kDrafterLayer));
    REQUIRE(rig.world.eligibility_writes.size() == 1);
    CHECK(rig.world.eligibility_writes[0][kDrafterLayer] == 1U);
    CHECK(step1.class_writes[static_cast<std::size_t>(ttiom::perf::Write::p)] == 1);
    CHECK(step1.write_bytes == 164);
    CHECK(rig.world.drafter_invalidated_compact == std::vector<int>{0});

    // The same step again writes nothing and switches no path.
    CHECK(rig.step->drafter_step_begin(true));
    CHECK(rig.world.eligibility_writes.size() == 1);
    CHECK(rig.world.drafter_invalidated_compact == std::vector<int>{0});

    // A host step writes eligibility[40] = 0 and invalidates the compact tables.
    CHECK_FALSE(rig.step->drafter_step_begin(false));
    REQUIRE(rig.world.eligibility_writes.size() == 2);
    CHECK(rig.world.eligibility_writes[1][kDrafterLayer] == 0U);
    CHECK_FALSE(rig.step->fast_layer(kDrafterLayer));
    CHECK(rig.world.drafter_invalidated_compact == std::vector<int>{0, 0});

    CHECK_FALSE(rig.step->drafter_step_begin(false));
    CHECK(rig.world.eligibility_writes.size() == 2);
    CHECK(rig.world.drafter_invalidated_compact == std::vector<int>{0, 0});

    // A Backbone begin resets eligibility[40] to 0; the next Drafter step writes 1 again.
    Driver d = rig.driver();
    d.layers = 0;
    d.run(Mode::Decode, 0, 1);
    CHECK_FALSE(rig.step->fast_layer(kDrafterLayer));
    const std::size_t writes_before = rig.world.eligibility_writes.size();
    CHECK(rig.step->drafter_step_begin(true));
    CHECK(rig.step->fast_layer(kDrafterLayer));
    CHECK(rig.world.eligibility_writes.size() == writes_before + 1);
    CHECK(rig.world.eligibility_writes.back()[kDrafterLayer] == 1U);
    CHECK(rig.world.drafter_invalidated_compact == std::vector<int>{0, 0, 0});
}

TEST_CASE("DRAFTER-FAST: drafter_step_begin keeps the host path when want, all_cold or bindings gate it off") {
    SUBCASE("want=false") {
        DrafterFastRig rig;
        CHECK_FALSE(rig.step->drafter_step_begin(false));
        CHECK_FALSE(rig.step->fast_layer(kDrafterLayer));
    }
    SUBCASE("all_cold") {
        DrafterFastRig rig(kFastExperts, kFastPicks, true, /*all_cold=*/true);
        CHECK_FALSE(rig.step->drafter_step_begin(true));
        CHECK_FALSE(rig.step->fast_layer(kDrafterLayer));
        CHECK(rig.world.drafter_invalidated_compact.empty());
    }
    SUBCASE("fast_path=false") {
        DrafterFastRig rig(kFastExperts, kFastPicks, /*fast_path=*/false);
        CHECK_FALSE(rig.step->drafter_step_begin(true));
        CHECK_FALSE(rig.step->fast_layer(kDrafterLayer));
    }
    SUBCASE("picks != 8") {
        DrafterFastRig rig(kFastExperts, kK);
        CHECK_FALSE(rig.step->drafter_step_begin(true));
        CHECK_FALSE(rig.step->fast_layer(kDrafterLayer));
    }
    SUBCASE("no device tensors") {
        DrafterFastRig rig(kFastExperts, kFastPicks, true, false, /*device_tensors=*/false);
        CHECK_FALSE(rig.step->drafter_step_begin(true));
        CHECK_FALSE(rig.step->fast_layer(kDrafterLayer));
    }
}

TEST_CASE("DRAFTER-FAST: drafter_enqueue_picks lands once into UsageProfile row 40 and trace") {
    DrafterFastRig rig(kFastExperts, kFastPicks, true, false, true, 2, /*with_trace=*/true);
    rig.begin_session();
    const std::array<std::uint16_t, 8> ids{5, 9, 17, 33, 65, 129, 200, 255};
    std::array<std::uint32_t, 8> bits{};
    for (std::size_t j = 0; j < bits.size(); ++j) {
        bits[j] = float_bits(0.125F * static_cast<float>(j + 1));
    }
    set_drafter_record(rig.world, ids, bits);
    const std::vector<std::uint64_t> before(
        rig.profile.counts(kDrafterLayer).begin(), rig.profile.counts(kDrafterLayer).end());

    CHECK(rig.step->drafter_step_begin(true));
    CHECK(rig.world.count("copy_drafter_picks_out") == 0);
    rig.step->drafter_enqueue_picks(0, 5);
    CHECK(rig.world.count("copy_drafter_picks_out") == 1);
    CHECK(rig.world.drafter_picks_copy_hosts.size() == 1);

    // Not yet consumed: no profile count, no observe, no trace, no wait.
    CHECK(
        std::vector<std::uint64_t>(
            rig.profile.counts(kDrafterLayer).begin(), rig.profile.counts(kDrafterLayer).end()) == before);
    CHECK(rig.policy->observed.empty());
    rig.trace->flush();
    CHECK(read_step_records(rig.trace_path).empty());
    CHECK(rig.world.count("wait_device") == 0);

    // counters() drops the pending layer-40 picks (Spec Scope): row 40 and the trace update, the Session/Backbone
    // counters do not, and an unlanded record waits once. A second counters(int) call consumes nothing more.
    CHECK(rig.step->counters().routed_picks == 0);
    CHECK(rig.step->counters(0).hot_picks == 0);
    CHECK(rig.world.count("wait_device") == 1);
    const auto after = rig.profile.counts(kDrafterLayer);
    for (std::size_t j = 0; j < ids.size(); ++j) {
        CHECK(after[ids[j]] == before[ids[j]] + 1);
    }
    CHECK(rig.policy->observed.empty());
    CHECK(rig.step->counters().routed_picks == 0);
    CHECK(rig.step->counters().hot_picks == 0);

    rig.trace->flush();
    const auto records = read_step_records(rig.trace_path);
    REQUIRE(records.size() == 1);
    const ttiom::placement::StepRecord& rec = records[0];
    CHECK(rec.layer == kDrafterLayer);
    CHECK(rec.session == 1);
    CHECK(rec.phase == ttiom::placement::Phase::decode);
    CHECK(rec.pos == 5);
    CHECK(rec.tokens == 1);
    REQUIRE(rec.experts.size() == ids.size());
    REQUIRE(rec.weights.size() == bits.size());
    REQUIRE(rec.on_device.size() == ids.size());
    REQUIRE(rec.tiers.size() == ids.size());
    for (std::size_t j = 0; j < ids.size(); ++j) {
        CHECK(rec.experts[j] == static_cast<ttiom::placement::Expert>(ids[j]));
        CHECK(float_bits(rec.weights[j]) == bits[j]);
        CHECK(rec.on_device[j] == 1U);
        CHECK(rec.tiers[j] == ttiom::placement::Tier::device);
    }

    // No double count on cq0_finished, a second step, or drain.
    rig.step->cq0_finished();
    CHECK(rig.step->drafter_step_begin(true));
    rig.step->drain_pending();
    CHECK(rig.profile.counts(kDrafterLayer)[ids[0]] == before[ids[0]] + 1);
    CHECK(rig.world.count("wait_device") == 1);
    rig.trace->flush();
    CHECK(read_step_records(rig.trace_path).size() == 1);

    // A landed record drained by counters() waits nothing more and counts once.
    const std::vector<std::uint64_t> before2(
        rig.profile.counts(kDrafterLayer).begin(), rig.profile.counts(kDrafterLayer).end());
    CHECK(rig.step->drafter_step_begin(true));
    rig.step->drafter_enqueue_picks(0, 6);
    rig.step->cq0_finished();
    CHECK(rig.step->counters(0).routed_picks == 0);
    CHECK(rig.profile.counts(kDrafterLayer)[ids[0]] == before2[ids[0]] + 1);
    CHECK(rig.world.count("wait_device") == 1);
    rig.trace->flush();
    CHECK(read_step_records(rig.trace_path).size() == 2);
}

TEST_CASE("DRAFTER-FAST: Drafter pending drains on wait, Backbone begin, reset, end_prompt and backlog buffers") {
    SUBCASE("unlanded: one wait_device") {
        DrafterFastRig rig;
        rig.begin_session();
        const std::array<std::uint16_t, 8> ids{1, 2, 3, 4, 5, 6, 7, 8};
        const std::array<std::uint32_t, 8> bits{};
        set_drafter_record(rig.world, ids, bits);
        CHECK(rig.step->drafter_step_begin(true));
        rig.step->drafter_enqueue_picks(0, 1);
        const std::uint64_t before = rig.profile.counts(kDrafterLayer)[ids[0]];
        CHECK_FALSE(rig.step->drafter_step_begin(false));
        CHECK(rig.world.count("wait_device") == 1);
        CHECK(rig.profile.counts(kDrafterLayer)[ids[0]] == before + 1);
    }
    SUBCASE("Backbone begin consumes landed picks") {
        DrafterFastRig rig;
        rig.begin_session();
        const std::array<std::uint16_t, 8> ids{1, 2, 3, 4, 5, 6, 7, 8};
        const std::array<std::uint32_t, 8> bits{};
        set_drafter_record(rig.world, ids, bits);
        CHECK(rig.step->drafter_step_begin(true));
        rig.step->drafter_enqueue_picks(0, 2);
        rig.step->cq0_finished();
        const std::uint64_t before = rig.profile.counts(kDrafterLayer)[ids[0]];
        Driver d = rig.driver();
        d.layers = 0;
        d.run(Mode::Decode, 1, 1);
        CHECK(rig.world.count("wait_device") == 0);
        CHECK(rig.profile.counts(kDrafterLayer)[ids[0]] == before + 1);
    }
    SUBCASE("reset and end_prompt drain pending picks") {
        DrafterFastRig rig;
        rig.begin_session();
        const std::array<std::uint16_t, 8> ids{1, 2, 3, 4, 5, 6, 7, 8};
        const std::array<std::uint32_t, 8> bits{};
        set_drafter_record(rig.world, ids, bits);
        CHECK(rig.step->drafter_step_begin(true));
        rig.step->drafter_enqueue_picks(0, 3);
        std::uint64_t before = rig.profile.counts(kDrafterLayer)[ids[0]];
        rig.step->reset(0);
        CHECK(rig.world.count("wait_device") == 1);
        CHECK(rig.profile.counts(kDrafterLayer)[ids[0]] == before + 1);

        rig.step->drafter_enqueue_picks(0, 4);
        rig.step->cq0_finished();
        before = rig.profile.counts(kDrafterLayer)[ids[0]];
        rig.step->end_prompt(0);
        CHECK(rig.world.count("wait_device") == 1);
        CHECK(rig.profile.counts(kDrafterLayer)[ids[0]] == before + 1);
    }
    SUBCASE("backlog: a second enqueue consumes the first from the other landing buffer") {
        DrafterFastRig rig(kFastExperts, kFastPicks, true, false, true, 2, /*with_trace=*/true);
        rig.begin_session();
        const std::array<std::uint16_t, 8> a{1, 2, 3, 4, 5, 6, 7, 8};
        const std::array<std::uint16_t, 8> b{9, 10, 11, 12, 13, 14, 15, 16};
        const std::array<std::uint32_t, 8> bits{};
        set_drafter_record(rig.world, a, bits);
        CHECK(rig.step->drafter_step_begin(true));
        rig.step->drafter_enqueue_picks(0, 5);
        const std::uint64_t a_before = rig.profile.counts(kDrafterLayer)[a[0]];
        const std::uint64_t b_before = rig.profile.counts(kDrafterLayer)[b[0]];
        set_drafter_record(rig.world, b, bits);
        rig.step->drafter_enqueue_picks(0, 6);
        REQUIRE(rig.world.drafter_picks_copy_hosts.size() == 2);
        CHECK(rig.world.drafter_picks_copy_hosts[0] != rig.world.drafter_picks_copy_hosts[1]);
        CHECK(rig.world.count("wait_device") == 1);
        CHECK(rig.profile.counts(kDrafterLayer)[a[0]] == a_before + 1);
        CHECK(rig.profile.counts(kDrafterLayer)[b[0]] == b_before);

        rig.step->cq0_finished();
        CHECK(rig.step->drafter_step_begin(true));
        CHECK(rig.world.count("wait_device") == 1);
        CHECK(rig.profile.counts(kDrafterLayer)[a[0]] == a_before + 1);
        CHECK(rig.profile.counts(kDrafterLayer)[b[0]] == b_before + 1);
        rig.trace->flush();
        const auto records = read_step_records(rig.trace_path);
        REQUIRE(records.size() == 2);
        CHECK(records[0].pos == 5);
        CHECK(records[1].pos == 6);
    }
    SUBCASE("session bounds and missing DMA") {
        DrafterFastRig rig(kFastExperts, kFastPicks, true, false, true, 2, false, /*picks_dma=*/false);
        rig.begin_session();
        CHECK_THROWS_AS(rig.step->drafter_enqueue_picks(-1, 0), std::out_of_range);
        CHECK_THROWS_AS(rig.step->drafter_enqueue_picks(32, 0), std::out_of_range);
        CHECK(rig.step->drafter_step_begin(true));
        CHECK_THROWS_AS(rig.step->drafter_enqueue_picks(0, 0), std::logic_error);
    }
    SUBCASE("no Drafter layer: bindings(40) is out of range and the step stays on the host path") {
        World world;
        world.experts = kFastExperts;
        world.picks = kFastPicks;
        world.device_tensors = true;
        world.commit_results = false;
        world.decide = [](std::size_t) { return ttiom::placement::Decisions{}; };
        auto profile =
            ttiom::placement::UsageProfile::load({.layers = kLayers, .experts = kFastExperts, .k = kFastPicks});
        auto pol =
            std::make_unique<RecordingPolicy>(world, std::vector<placement::CardPlacement>{uniform(kFastExperts)});
        auto shape = kShape;
        shape.experts = kFastExperts;
        shape.k = kFastPicks;
        MoeOptions opts;
        opts.fast_path = true;
        auto step = ttiom::moe::testing::make(make_backend(world), shape, std::move(pol), profile, nullptr, opts);
        ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);
        CHECK_THROWS_AS((void)step->fast_path_bindings(kDrafterLayer), std::out_of_range);
        CHECK_FALSE(step->drafter_step_begin(true));
        CHECK_FALSE(step->fast_layer(kDrafterLayer));
    }
}

TEST_CASE("DRAFTER-FAST: host route_drafter counts its L2 writes into Write::l2") {
    ttiom::perf::Breakdown bd;
    DrafterFastRig rig(kFastExperts, kFastPicks, true, false, true, 2, false, true, &bd);
    const std::vector<std::int32_t> tokens{1};
    const Step s{.mode = Mode::Decode, .tokens = tokens, .start_pos = 0, .logits = Logits::None};
    const std::vector<std::int32_t> active_rows{3};
    const std::vector<std::int32_t> picks{1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<float> weights(kFastPicks, 0.125f);
    const MoeInput in{
        .step = s,
        .layer = kDrafterLayer,
        .rows = 1,
        .k = kFastPicks,
        .picks = picks,
        .weights = weights,
        .active_rows = active_rows};
    const auto before = bd.totals();
    const int variant = rig.step->route(in);
    const auto after = bd.totals() - before;
    CHECK(variant == 1);
    CHECK(after.class_writes[static_cast<std::size_t>(ttiom::perf::Write::l2)] == 2);
    CHECK(after.write_bytes == 128);
    REQUIRE(rig.world.drafter_write_picks.size() == 1);
    CHECK(rig.world.drafter_write_picks[0].picks[0].row == 3);
}
