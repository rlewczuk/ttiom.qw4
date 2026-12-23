// SPDX-License-Identifier: Apache-2.0

// Host tests for 1-step-lag Fast-path pick accounting (015-QW4-PERF/MOE/PICK-ACCOUNTING): the non-blocking picks
// D2H seam on FakeDeviceWork, consumption into observe/UsageProfile/counters/trace, conditional wait_device, the
// 1-step-late Swap Tick and its deferred boundary drains.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "fakes.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/placement/trace.hpp"

namespace {

using ttiom::MoeOptions;
using ttiom::MoeStep;
using ttiom::dense::Mode;
using ttiom::placement::CardPlacement;
using ttiom::placement::Tier;
using ttiom::test::moe::Driver;
using ttiom::test::moe::kChunk;
using ttiom::test::moe::kDecodeRows;
using ttiom::test::moe::kK;
using ttiom::test::moe::kLayers;
using ttiom::test::moe::load_profile;
using ttiom::test::moe::make_backend;
using ttiom::test::moe::RecordingPolicy;
using ttiom::test::moe::scratch_dir;
using ttiom::test::moe::uniform;
using ttiom::test::moe::World;

constexpr int kExperts256 = 256;

constexpr ttiom::moe::MoeShape kShape256{
    .backbone_layers = kLayers, .experts = kExperts256, .k = kK, .dim = 5120, .inter = 2304, .swiglu_limit = 10.0F};

constexpr std::size_t kRecordBytes = 64;

// Writes one 64 B picks_out record: u16 expert_id[8] then u16 slot[8] (unused here) and fp32 weight bits[8].
void set_record(
    std::vector<std::byte>& buf, int layer, std::span<const std::uint16_t> ids, std::span<const std::uint32_t> bits) {
    REQUIRE(ids.size() <= 8);
    REQUIRE(bits.size() == ids.size());
    std::byte* rec = buf.data() + (static_cast<std::size_t>(layer) * kRecordBytes);
    std::fill(rec, rec + kRecordBytes, std::byte{0});
    std::memcpy(rec, ids.data(), ids.size() * sizeof(std::uint16_t));
    std::memcpy(rec + 32, bits.data(), bits.size() * sizeof(std::uint32_t));
}

std::uint32_t float_bits(float v) { return std::bit_cast<std::uint32_t>(v); }

// A prepared MoeStep over the fakes, with picks DMA on, plus an optional trace recorder that outlives the step.
struct PickRig {
    World world;
    ttiom::placement::UsageProfile profile;
    RecordingPolicy* policy = nullptr;
    std::filesystem::path trace_path;
    std::unique_ptr<ttiom::placement::TraceRecorder> trace;
    std::unique_ptr<MoeStep> step;

    explicit PickRig(bool with_trace = false, bool picks_dma = true) : profile(load_profile(kExperts256)) {
        world.experts = kExperts256;
        world.cache_bytes = 10'000'000;
        world.hot_variants = 2;
        world.hot_variant = 1;
        world.commit_results = false;
        world.picks_dma = picks_dma;
        world.picks_out.assign(40 * kRecordBytes, std::byte{0});
        world.decide = [](std::size_t) { return ttiom::placement::Decisions{}; };
        world.slot = [](int, int e) { return e; };
        if (with_trace) {
            static int next_id = 0;
            ttiom::placement::Config cfg;
            trace_path = scratch_dir() / ("pick-accounting-" + std::to_string(next_id++) + ".trace");
            cfg.trace = trace_path;
            trace = ttiom::placement::open_trace(
                cfg, ttiom::placement::TraceDims{.layers = kLayers, .experts = kExperts256, .picks = kK});
            REQUIRE(trace != nullptr);
        }
        auto pol = std::make_unique<RecordingPolicy>(world, std::vector<CardPlacement>{uniform(kExperts256)});
        policy = pol.get();
        MoeOptions opts;
        opts.fast_path = true;
        step = ttiom::moe::testing::make(
            make_backend(world), kShape256, std::move(pol), profile, trace.get(), std::move(opts));
        ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);
    }

    Driver driver() {
        return Driver{.step = *step, .world = &world, .picks = [](int layer, std::int64_t pos, int j) {
                          return static_cast<int>(((pos * 7) + (j * 17) + (layer * 13)) % kExperts256);
                      }};
    }
};

struct Picks {
    std::array<std::uint16_t, kK> ids{};
    std::array<std::uint32_t, kK> bits{};
};

Picks make_picks(int layer, std::int64_t pos) {
    Picks p;
    for (int j = 0; j < kK; ++j) {
        p.ids[static_cast<std::size_t>(j)] =
            static_cast<std::uint16_t>((layer * 29 + static_cast<int>(pos) * 7 + j * 11) % kExperts256);
        const float w = (static_cast<float>(layer + 1) * 0.125F) + (static_cast<float>(pos) * 0.03125F) +
                        (static_cast<float>(j) * 0.0078125F) - 0.5F;
        p.bits[static_cast<std::size_t>(j)] = float_bits(w);
    }
    return p;
}

void write_picks(World& world, int layer, const Picks& p) {
    set_record(world.picks_out, layer, std::span<const std::uint16_t>(p.ids), std::span<const std::uint32_t>(p.bits));
}

std::size_t log_index(const World& world, const std::string& event) {
    const auto it = std::find(world.log.begin(), world.log.end(), event);
    REQUIRE(it != world.log.end());
    return static_cast<std::size_t>(it - world.log.begin());
}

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

TEST_CASE("PICK-ACCOUNTING: enqueue consumes unpacked picks once into observe, profile, counters and trace") {
    PickRig rig(/*with_trace=*/true);
    Picks p0 = make_picks(0, 0);
    Picks p1 = make_picks(1, 0);
    write_picks(rig.world, 0, p0);
    write_picks(rig.world, 1, p1);
    const std::vector<std::uint64_t> before0(rig.profile.counts(0).begin(), rig.profile.counts(0).end());
    const std::vector<std::uint64_t> before1(rig.profile.counts(1).begin(), rig.profile.counts(1).end());

    Driver d = rig.driver();
    d.layers = 2;
    d.fast_mask = 0x3;
    d.run(Mode::Decode, 0, 1);

    // Enqueued, not yet consumed: no observe/accounting yet.
    CHECK(rig.policy->observed.empty());
    CHECK(rig.world.count("copy_picks_out") == 1);
    CHECK(rig.world.count("wait_device") == 0);
    CHECK(rig.policy->ticks.size() == 1);

    const ttiom::MoeCounters total = rig.step->counters();
    const ttiom::MoeCounters session = rig.step->counters(0);
    CHECK(rig.world.count("wait_device") == 1);  // cq0_finished was not called
    const std::uint64_t k = static_cast<std::uint64_t>(kK);
    CHECK(total.routed_picks == 2 * k);
    CHECK(total.hot_picks == 2 * k);
    CHECK(total.host_picks == 0);
    CHECK(total.offline_picks == 0);
    CHECK(session.routed_picks == 2 * k);
    CHECK(session.hot_picks == 2 * k);
    CHECK(rig.policy->ticks.size() == 1);  // counters() consumed without a Swap Tick

    REQUIRE(rig.policy->observed.size() == 2);
    for (int layer = 0; layer < 2; ++layer) {
        CAPTURE(layer);
        const auto& o = rig.policy->observed[static_cast<std::size_t>(layer)];
        const Picks& p = layer == 0 ? p0 : p1;
        CHECK(o.layer == layer);
        CHECK(o.session == 1);
        CHECK(o.phase == ttiom::placement::Phase::decode);
        CHECK(o.pos == 0);
        CHECK(o.tokens == 1);
        REQUIRE(o.experts.size() == kK);
        REQUIRE(o.weights.size() == kK);
        REQUIRE(o.on_device.size() == kK);
        REQUIRE(o.tiers.size() == kK);
        for (int j = 0; j < kK; ++j) {
            const auto uj = static_cast<std::size_t>(j);
            CHECK(o.experts[uj] == static_cast<ttiom::placement::Expert>(p.ids[uj]));
            CHECK(float_bits(o.weights[uj]) == p.bits[uj]);
            CHECK(o.on_device[uj] == 1);
            CHECK(o.tiers[uj] == Tier::device);
        }
        // UsageProfile::count added 1 per pick.
        const std::vector<std::uint64_t>& before = layer == 0 ? before0 : before1;
        const std::span<const std::uint64_t> after = rig.profile.counts(static_cast<std::uint16_t>(layer));
        for (int j = 0; j < kK; ++j) {
            const auto e = static_cast<std::size_t>(p.ids[static_cast<std::size_t>(j)]);
            CHECK(after[e] == before[e] + 1);
        }
    }

    // Trace records carry the exact experts, FP32 weight bits and tiers, with zero timings.
    rig.trace->flush();
    const auto records = read_step_records(rig.trace_path);
    REQUIRE(records.size() == 2);
    for (int layer = 0; layer < 2; ++layer) {
        CAPTURE(layer);
        const ttiom::placement::StepRecord& rec = records[static_cast<std::size_t>(layer)];
        CHECK(rec.layer == layer);
        CHECK(rec.session == 1);
        CHECK(rec.phase == ttiom::placement::Phase::decode);
        CHECK(rec.pos == 0);
        CHECK(rec.tokens == 1);
        CHECK(rec.timing.cpu_ms == 0.0F);
        CHECK(rec.timing.device_ms == 0.0F);
        CHECK(rec.timing.layer_ms == 0.0F);
        const Picks& p = layer == 0 ? p0 : p1;
        REQUIRE(rec.experts.size() == kK);
        REQUIRE(rec.weights.size() == kK);
        REQUIRE(rec.on_device.size() == kK);
        REQUIRE(rec.tiers.size() == kK);
        for (int j = 0; j < kK; ++j) {
            const auto uj = static_cast<std::size_t>(j);
            CHECK(rec.experts[uj] == static_cast<ttiom::placement::Expert>(p.ids[uj]));
            CHECK(float_bits(rec.weights[uj]) == p.bits[uj]);
            CHECK(rec.on_device[uj] == 1);
            CHECK(rec.tiers[uj] == Tier::device);
        }
    }

    // A second read consumes nothing and adds no trace record; drain_pending runs the deferred tick once.
    const ttiom::MoeCounters again = rig.step->counters();
    CHECK(again.routed_picks == total.routed_picks);
    CHECK(again.hot_picks == total.hot_picks);
    CHECK(rig.world.count("wait_device") == 1);
    rig.step->drain_pending();
    CHECK(rig.policy->ticks.size() == 2);
    CHECK(rig.policy->ticks.back().phase == ttiom::placement::Phase::decode);
    CHECK(rig.policy->ticks.back().tokens == 0);  // deferred tick: no new step elapsed
    rig.step->drain_pending();
    CHECK(rig.policy->ticks.size() == 2);
    CHECK(rig.policy->observed.size() == 2);
    rig.trace->flush();
    CHECK(read_step_records(rig.trace_path).size() == 2);
}

TEST_CASE("PICK-ACCOUNTING: wait_device only when cq0_finished was not called") {
    SUBCASE("landed: no wait") {
        PickRig rig;
        write_picks(rig.world, 0, make_picks(0, 0));
        Driver d = rig.driver();
        d.layers = 1;
        d.fast_mask = 0x1;
        d.run(Mode::Decode, 0, 1);
        rig.step->cq0_finished();
        const ttiom::MoeCounters c = rig.step->counters();
        CHECK(rig.world.count("wait_device") == 0);
        CHECK(c.routed_picks == static_cast<std::uint64_t>(kK));
        CHECK(rig.policy->observed.size() == 1);
    }
    SUBCASE("unlanded: one wait") {
        PickRig rig;
        write_picks(rig.world, 0, make_picks(0, 0));
        Driver d = rig.driver();
        d.layers = 1;
        d.fast_mask = 0x1;
        d.run(Mode::Decode, 0, 1);
        const ttiom::MoeCounters c = rig.step->counters();
        CHECK(rig.world.count("wait_device") == 1);
        CHECK(c.routed_picks == static_cast<std::uint64_t>(kK));
        CHECK(rig.policy->observed.size() == 1);
    }
}

TEST_CASE("PICK-ACCOUNTING: pending created only for a non-zero mask and supported DMA") {
    SUBCASE("no DMA support") {
        PickRig rig(/*with_trace=*/false, /*picks_dma=*/false);
        write_picks(rig.world, 0, make_picks(0, 0));
        Driver d = rig.driver();
        d.fast_mask = 0x1;
        d.run(Mode::Decode, 0, 1);
        CHECK(rig.world.count("copy_picks_out") == 0);
        const ttiom::MoeCounters c = rig.step->counters();
        CHECK(rig.world.count("wait_device") == 0);
        CHECK(c.routed_picks == static_cast<std::uint64_t>(kLayers - 1) * static_cast<std::uint64_t>(kK));
        CHECK(rig.policy->observed.size() == static_cast<std::size_t>(kLayers - 1));
    }
    SUBCASE("zero mask") {
        PickRig rig;
        Driver d = rig.driver();
        d.fast_mask = 0;
        d.run(Mode::Decode, 0, 1);
        CHECK(rig.world.count("copy_picks_out") == 0);
        CHECK(rig.world.count("wait_device") == 0);
        CHECK(rig.policy->observed.size() == static_cast<std::size_t>(kLayers));
        rig.step->drain_pending();
        CHECK(rig.policy->ticks.size() == 1);
    }
}

TEST_CASE("PICK-ACCOUNTING: end(N) tick runs before step N's picks are observed and step N's picks before end(N+1)") {
    PickRig rig;
    write_picks(rig.world, 0, make_picks(0, 0));
    write_picks(rig.world, 1, make_picks(1, 0));
    Driver d = rig.driver();
    d.layers = 2;
    d.fast_mask = 0x3;

    d.run(Mode::Decode, 0, 1);
    CHECK(rig.policy->ticks.size() == 1);
    CHECK(rig.policy->observed.empty());  // step 1's picks are not yet observed at its own tick

    rig.world.log.clear();
    write_picks(rig.world, 0, make_picks(0, 1));
    write_picks(rig.world, 1, make_picks(1, 1));
    d.run(Mode::Decode, 1, 1);
    CHECK(rig.policy->ticks.size() == 2);
    REQUIRE(rig.policy->observed.size() == 2);
    CHECK(rig.policy->observed[0].pos == 0);
    CHECK(rig.policy->observed[1].pos == 0);
    const std::size_t tick2 = log_index(rig.world, "tick");
    const std::size_t obs0 = log_index(rig.world, "observe 0");
    const std::size_t obs1 = log_index(rig.world, "observe 1");
    CHECK(obs0 < tick2);
    CHECK(obs1 < tick2);

    // Step 2's picks are still pending; the boundary drain observes them and runs their deferred tick.
    rig.step->drain_pending();
    REQUIRE(rig.policy->observed.size() == 4);
    CHECK(rig.policy->observed[2].pos == 1);
    CHECK(rig.policy->observed[3].pos == 1);
    CHECK(rig.policy->ticks.size() == 3);
    CHECK(rig.policy->ticks.back().phase == ttiom::placement::Phase::decode);
    CHECK(rig.policy->ticks.back().tokens == 0);
}

TEST_CASE("PICK-ACCOUNTING: mixed fast and host step has no double count") {
    PickRig rig;
    write_picks(rig.world, 0, make_picks(0, 0));
    Driver d = rig.driver();
    d.fast_mask = 0x1;  // layer 0 device-routed; layers 1..39 host-routed
    d.run(Mode::Decode, 0, 1);

    const ttiom::MoeCounters total = rig.step->counters();
    const ttiom::MoeCounters session = rig.step->counters(0);
    const std::uint64_t k = static_cast<std::uint64_t>(kK);
    CHECK(total.routed_picks == static_cast<std::uint64_t>(kLayers) * k);
    CHECK(total.hot_picks == static_cast<std::uint64_t>(kLayers) * k);
    CHECK(total.host_picks == 0);
    CHECK(total.offline_picks == 0);
    CHECK(session.routed_picks == total.routed_picks);
    CHECK(session.hot_picks == total.hot_picks);
    REQUIRE(rig.policy->observed.size() == static_cast<std::size_t>(kLayers));
    std::size_t layer0 = 0;
    for (const auto& o : rig.policy->observed) {
        if (o.layer == 0) {
            ++layer0;
            CHECK(o.pos == 0);
            for (const auto tier : o.tiers) {
                CHECK(tier == Tier::device);
            }
        }
    }
    CHECK(layer0 == 1);
}

TEST_CASE("PICK-ACCOUNTING: deferred tick runs at boundary drains, never inside counters()") {
    SUBCASE("reset") {
        PickRig rig;
        write_picks(rig.world, 0, make_picks(0, 0));
        Driver d = rig.driver();
        d.layers = 1;
        d.fast_mask = 0x1;
        d.run(Mode::Decode, 0, 1);
        CHECK(rig.policy->ticks.size() == 1);
        CHECK(rig.policy->observed.empty());  // pending is still active at the boundary
        rig.step->reset(0);
        CHECK(rig.world.count("wait_device") == 1);  // reset drains the pending picks itself
        REQUIRE(rig.policy->observed.size() == 1);
        CHECK(rig.policy->observed[0].layer == 0);
        CHECK(rig.policy->ticks.size() == 2);
        CHECK(rig.policy->ticks.back().phase == ttiom::placement::Phase::decode);
        CHECK(rig.policy->ticks.back().tokens == 0);
        CHECK(rig.step->counters(0).routed_picks == 0);  // reset_session cleared the Session
        CHECK(rig.step->counters().routed_picks == static_cast<std::uint64_t>(kK));  // the total remains
        rig.step->reset(0);
        CHECK(rig.policy->ticks.size() == 2);  // nothing owed any more
    }
    SUBCASE("end_prompt") {
        PickRig rig;
        write_picks(rig.world, 0, make_picks(0, 0));
        Driver d = rig.driver();
        d.layers = 1;
        d.fast_mask = 0x1;
        d.run(Mode::Decode, 0, 1);
        CHECK(rig.policy->observed.empty());
        CHECK(rig.policy->ticks.size() == 1);
        rig.step->end_prompt(0);
        CHECK(rig.world.count("wait_device") == 1);
        REQUIRE(rig.policy->observed.size() == 1);
        REQUIRE(rig.policy->ticks.size() == 3);
        CHECK(rig.policy->ticks[1].phase == ttiom::placement::Phase::decode);
        CHECK(rig.policy->ticks[1].tokens == 0);
        CHECK(rig.policy->ticks[2].phase == ttiom::placement::Phase::prefill);
        CHECK(rig.policy->ticks[2].tokens == 0);
    }
    SUBCASE("destructor") {
        int tick_calls = 0;
        {
            PickRig rig;
            rig.world.decide = [&tick_calls](std::size_t) {
                ++tick_calls;
                return ttiom::placement::Decisions{};
            };
            write_picks(rig.world, 0, make_picks(0, 0));
            Driver d = rig.driver();
            d.layers = 1;
            d.fast_mask = 0x1;
            d.run(Mode::Decode, 0, 1);
            CHECK(rig.policy->observed.empty());
            CHECK(tick_calls == 1);
        }
        CHECK(tick_calls == 2);  // the destructor drain consumed pending picks and ran their deferred tick
    }
    SUBCASE("idempotent no-pending drains") {
        PickRig rig;
        rig.step->drain_pending();
        rig.step->drain_pending();
        CHECK(rig.world.count("tick") == 0);
        CHECK(rig.world.count("wait_device") == 0);
        CHECK(rig.policy->observed.empty());
    }
}

TEST_CASE("PICK-ACCOUNTING: prepare-less calls and out-of-range bounds") {
    World world;
    world.experts = kExperts256;
    world.picks_dma = true;
    auto profile = load_profile(kExperts256);
    auto pol = std::make_unique<RecordingPolicy>(world, std::vector<CardPlacement>{uniform(kExperts256)});
    auto fresh =
        ttiom::moe::testing::make(make_backend(world), kShape256, std::move(pol), profile, nullptr, MoeOptions{});
    CHECK_NOTHROW(fresh->enqueue_picks(0x1));
    CHECK_NOTHROW(fresh->cq0_finished());
    CHECK_NOTHROW(fresh->drain_pending());
    CHECK(fresh->counters().routed_picks == 0);
    CHECK(fresh->counters(0).routed_picks == 0);
    CHECK_THROWS_AS(fresh->counters(-1), std::out_of_range);
    CHECK_THROWS_AS(fresh->counters(32), std::out_of_range);
    CHECK_THROWS_AS(fresh->reset(-1), std::out_of_range);
    CHECK_THROWS_AS(fresh->reset(32), std::out_of_range);

    // A mask with no in-range layer: the copy happens, but nothing is observed, counted or ticked.
    PickRig rig;
    const std::array<std::int32_t, 1> tok{1};
    const ttiom::dense::Step decode_step{
        .mode = Mode::Decode, .tokens = tok, .start_pos = 0, .logits = ttiom::dense::Logits::None};
    rig.step->begin(decode_step);
    rig.step->enqueue_picks(std::uint64_t{1} << 40);
    const ttiom::MoeCounters c = rig.step->counters();
    CHECK(c.routed_picks == 0);
    CHECK(c.hot_picks == 0);
    CHECK(rig.policy->observed.empty());
    CHECK(rig.policy->ticks.empty());
}

TEST_CASE("PICK-ACCOUNTING: counters(session) is a first drain of a pending step") {
    PickRig rig(/*with_trace=*/true);
    write_picks(rig.world, 0, make_picks(0, 0));
    Driver d = rig.driver();
    d.layers = 1;
    d.fast_mask = 0x1;
    d.run(Mode::Decode, 0, 1);
    REQUIRE(rig.policy->observed.empty());
    REQUIRE(rig.policy->ticks.size() == 1);

    const ttiom::MoeCounters session = rig.step->counters(0);  // first consumer, not counters()
    CHECK(rig.world.count("wait_device") == 1);
    CHECK(session.routed_picks == static_cast<std::uint64_t>(kK));
    CHECK(session.hot_picks == static_cast<std::uint64_t>(kK));
    CHECK(session.host_picks == 0);
    REQUIRE(rig.policy->observed.size() == 1);
    CHECK(rig.policy->observed[0].layer == 0);
    CHECK(rig.policy->ticks.size() == 1);  // consume-only, no deferred Swap Tick

    rig.trace->flush();
    REQUIRE(read_step_records(rig.trace_path).size() == 1);

    const ttiom::MoeCounters total = rig.step->counters();
    CHECK(total.routed_picks == session.routed_picks);
    CHECK(rig.world.count("wait_device") == 1);  // pending was already cleared
    CHECK(rig.policy->observed.size() == 1);
    rig.step->drain_pending();
    CHECK(rig.policy->ticks.size() == 2);
    CHECK(rig.policy->ticks.back().tokens == 0);
}

TEST_CASE("PICK-ACCOUNTING: enqueue with a still-active pending consumes it before copying the next") {
    PickRig rig;
    Driver d = rig.driver();
    d.layers = 1;
    d.fast_mask = 0x1;
    write_picks(rig.world, 0, make_picks(0, 0));
    d.run(Mode::Decode, 0, 1);  // enqueues step A; its picks are still pending
    REQUIRE(rig.policy->observed.empty());
    REQUIRE(rig.world.count("copy_picks_out") == 1);
    REQUIRE(rig.world.picks_copy_hosts.size() == 1);
    rig.world.log.clear();

    write_picks(rig.world, 0, make_picks(0, 1));
    rig.step->enqueue_picks(0x1);  // consumes A before copying B into the other buffer
    CHECK(rig.world.count("copy_picks_out") == 1);
    REQUIRE(rig.policy->observed.size() == 1);
    const Picks a = make_picks(0, 0);
    for (int j = 0; j < kK; ++j) {
        CHECK(
            rig.policy->observed[0].experts[static_cast<std::size_t>(j)] ==
            static_cast<ttiom::placement::Expert>(a.ids[static_cast<std::size_t>(j)]));
    }
    const std::size_t obs_a = log_index(rig.world, "observe 0");
    const std::size_t copy_b = log_index(rig.world, "copy_picks_out");
    CHECK(obs_a < copy_b);
    REQUIRE(rig.world.picks_copy_hosts.size() == 2);
    CHECK(rig.world.picks_copy_hosts[0] != rig.world.picks_copy_hosts[1]);

    const ttiom::MoeCounters total = rig.step->counters();
    CHECK(total.routed_picks == 2 * static_cast<std::uint64_t>(kK));
    CHECK(total.hot_picks == 2 * static_cast<std::uint64_t>(kK));
    REQUIRE(rig.policy->observed.size() == 2);
    const Picks b = make_picks(0, 1);
    for (int j = 0; j < kK; ++j) {
        CHECK(
            rig.policy->observed[1].experts[static_cast<std::size_t>(j)] ==
            static_cast<ttiom::placement::Expert>(b.ids[static_cast<std::size_t>(j)]));
    }
    CHECK(rig.policy->ticks.size() == 1);  // counters() consumed B without a tick
    rig.step->drain_pending();
    CHECK(rig.policy->ticks.size() == 2);
    CHECK(rig.policy->ticks.back().tokens == 0);
}

TEST_CASE("PICK-ACCOUNTING: invalid begin does not consume pending picks; multi-row enqueue throws") {
    SUBCASE("invalid begin") {
        PickRig rig;
        write_picks(rig.world, 0, make_picks(0, 0));
        Driver d = rig.driver();
        d.layers = 1;
        d.fast_mask = 0x1;
        d.run(Mode::Decode, 0, 1);
        REQUIRE(rig.policy->observed.empty());
        const std::array<std::int32_t, 1> tok{1};
        const std::array<std::int32_t, 2> bad_sessions{0, 1};
        const ttiom::dense::Step bad{
            .mode = Mode::Decode,
            .tokens = tok,
            .start_pos = 1,
            .logits = ttiom::dense::Logits::None,
            .sessions = bad_sessions};
        CHECK_THROWS_AS(rig.step->begin(bad), std::invalid_argument);
        CHECK(rig.policy->observed.empty());
        CHECK(rig.world.count("wait_device") == 0);
        CHECK(rig.policy->ticks.size() == 1);
        // The pending picks from the valid step were left intact for the next consumer.
        CHECK(rig.step->counters().routed_picks == static_cast<std::uint64_t>(kK));
        CHECK(rig.world.count("wait_device") == 1);
    }
    SUBCASE("rows > 16 enqueue throws") {
        PickRig rig;
        Driver d = rig.driver();
        d.fast_mask = 0;
        d.run(Mode::Decode, 0, 17);  // >16 rows: Fast-path picks are 1..16 rows only
        CHECK_THROWS_AS(rig.step->enqueue_picks(0x1), std::logic_error);
        CHECK(rig.world.count("copy_picks_out") == 0);
        CHECK(rig.policy->observed.size() == static_cast<std::size_t>(kLayers));
    }
}

TEST_CASE("MULTI-ROW: multi-Session decode unpacks all live rows into per-Session counters, observe, profile, trace") {
    PickRig rig(/*with_trace=*/true);
    rig.world.hot_variants = 6;
    constexpr int kCap = 4;  // 4-row step -> variant 3 (G=32, cap=4)
    rig.world.picks_out.assign(40 * kCap * kRecordBytes, std::byte{0});

    // Write distinct picks for layers 0..1, rows 0..3 (stride = kCap).
    std::array<std::array<Picks, 4>, 2> expected{};
    for (int l = 0; l < 2; ++l) {
        for (int r = 0; r < 4; ++r) {
            expected[static_cast<std::size_t>(l)][static_cast<std::size_t>(r)] = make_picks(l, r + 10);
            set_record(
                rig.world.picks_out,
                (l * kCap) + r,
                std::span<const std::uint16_t>(expected[static_cast<std::size_t>(l)][static_cast<std::size_t>(r)].ids),
                std::span<const std::uint32_t>(
                    expected[static_cast<std::size_t>(l)][static_cast<std::size_t>(r)].bits));
        }
    }

    Driver d = rig.driver();
    d.layers = 2;
    d.fast_mask = 0x3;
    d.run_rows({
        ttiom::test::moe::Row{.session = 0, .pos = 10, .mode = Mode::Decode},
        ttiom::test::moe::Row{.session = 1, .pos = 20, .mode = Mode::Decode},
        ttiom::test::moe::Row{.session = 2, .pos = 30, .mode = Mode::Decode},
        ttiom::test::moe::Row{.session = 3, .pos = 40, .mode = Mode::Decode},
    });
    rig.step->cq0_finished();

    const ttiom::MoeCounters total = rig.step->counters();
    CHECK(rig.world.count("wait_device") == 0);
    CHECK(total.routed_picks == 2U * 4U * static_cast<std::uint64_t>(kK));
    CHECK(total.hot_picks == total.routed_picks);
    for (int s = 0; s < 4; ++s) {
        const ttiom::MoeCounters sc = rig.step->counters(s);
        CHECK(sc.routed_picks == 2U * static_cast<std::uint64_t>(kK));
        CHECK(sc.hot_picks == sc.routed_picks);
    }

    REQUIRE(rig.policy->observed.size() == 2);
    for (int l = 0; l < 2; ++l) {
        const auto& o = rig.policy->observed[static_cast<std::size_t>(l)];
        CHECK(o.layer == l);
        CHECK(o.tokens == 4);
        REQUIRE(o.sessions.size() == 4);
        REQUIRE(o.positions.size() == 4);
        CHECK(o.positions[0] == 10);
        CHECK(o.positions[1] == 20);
        CHECK(o.positions[2] == 30);
        CHECK(o.positions[3] == 40);
        REQUIRE(o.experts.size() == 4U * kK);
        for (int r = 0; r < 4; ++r) {
            const Picks& ep = expected[static_cast<std::size_t>(l)][static_cast<std::size_t>(r)];
            for (int j = 0; j < kK; ++j) {
                const std::size_t idx = (static_cast<std::size_t>(r) * kK) + static_cast<std::size_t>(j);
                CHECK(o.experts[idx] == static_cast<ttiom::placement::Expert>(ep.ids[static_cast<std::size_t>(j)]));
                CHECK(float_bits(o.weights[idx]) == ep.bits[static_cast<std::size_t>(j)]);
            }
        }
    }

    rig.trace->flush();
    const auto recs = read_step_records(rig.trace_path);
    REQUIRE(recs.size() == 2);
    CHECK(recs[0].tokens == 4);
    CHECK(recs[1].tokens == 4);
}

TEST_CASE("MULTI-ROW: Verify Window commit_verify counts only kept rows and matches host path") {
    SUBCASE("single-session 4-row Verify with 2 kept rows") {
        PickRig rig(/*with_trace=*/true);
        constexpr int kCap = 4;
        rig.world.picks_out.assign(40 * kCap * kRecordBytes, std::byte{0});
        std::array<Picks, 4> l0_picks{};
        for (int r = 0; r < 4; ++r) {
            l0_picks[static_cast<std::size_t>(r)] = make_picks(0, r + 100);
            set_record(
                rig.world.picks_out,
                r,
                std::span<const std::uint16_t>(l0_picks[static_cast<std::size_t>(r)].ids),
                std::span<const std::uint32_t>(l0_picks[static_cast<std::size_t>(r)].bits));
        }
        const std::vector<std::uint64_t> prof_before(rig.profile.counts(0).begin(), rig.profile.counts(0).end());

        Driver d = rig.driver();
        d.layers = 1;
        d.fast_mask = 0x1;
        d.run_rows({
            ttiom::test::moe::Row{.session = 0, .pos = 10, .mode = Mode::Verify},
            ttiom::test::moe::Row{.session = 0, .pos = 11, .mode = Mode::Verify},
            ttiom::test::moe::Row{.session = 0, .pos = 12, .mode = Mode::Verify},
            ttiom::test::moe::Row{.session = 0, .pos = 13, .mode = Mode::Verify},
        });
        rig.step->cq0_finished();

        // Before commit: no Verify rows counted, no observe, no tick.
        CHECK(rig.step->counters().routed_picks == 0);
        CHECK(rig.policy->observed.empty());
        CHECK(rig.policy->ticks.empty());

        // Commit 2 of 4 rows: only rows 0..1 are counted, observed, profiled, traced, and ticked.
        rig.step->commit(0, 2);
        CHECK(rig.step->counters().routed_picks == 2U * static_cast<std::uint64_t>(kK));
        CHECK(rig.step->counters(0).routed_picks == 2U * static_cast<std::uint64_t>(kK));
        REQUIRE(rig.policy->observed.size() == 1);
        CHECK(rig.policy->observed[0].tokens == 2);
        CHECK(rig.policy->observed[0].pos == 10);
        REQUIRE(rig.policy->observed[0].experts.size() == 2U * kK);
        for (int r = 0; r < 2; ++r) {
            for (int j = 0; j < kK; ++j) {
                const std::size_t idx = (static_cast<std::size_t>(r) * kK) + static_cast<std::size_t>(j);
                CHECK(
                    rig.policy->observed[0].experts[idx] ==
                    static_cast<ttiom::placement::Expert>(
                        l0_picks[static_cast<std::size_t>(r)].ids[static_cast<std::size_t>(j)]));
            }
        }
        REQUIRE(rig.policy->ticks.size() == 1);
        CHECK(rig.policy->ticks[0].tokens == 2);
        // UsageProfile reflects only the 2 kept rows.
        std::uint64_t prof_delta = 0;
        const auto prof_after = rig.profile.counts(0);
        for (std::size_t e = 0; e < prof_after.size(); ++e) {
            prof_delta += prof_after[e] - prof_before[e];
        }
        CHECK(prof_delta == 2U * static_cast<std::uint64_t>(kK));
        // drain_pending adds no extra tick.
        rig.step->drain_pending();
        CHECK(rig.policy->ticks.size() == 1);
        rig.trace->flush();
        const auto recs = read_step_records(rig.trace_path);
        REQUIRE(recs.size() == 1);
        CHECK(recs[0].tokens == 2);
    }

    SUBCASE("mixed Verify + Decode batch and mixed residency (layer 0 fast, layer 1 host)") {
        PickRig rig;
        constexpr int kCap = 4;  // 3 rows -> cap=4
        rig.world.picks_out.assign(40 * kCap * kRecordBytes, std::byte{0});
        for (int r = 0; r < 3; ++r) {
            const Picks p = make_picks(0, r + 50);
            set_record(
                rig.world.picks_out, r, std::span<const std::uint16_t>(p.ids), std::span<const std::uint32_t>(p.bits));
        }
        Driver d = rig.driver();
        d.layers = 2;
        d.fast_mask = 0x1;  // layer 0 device-routed, layer 1 host-routed
        d.run_rows({
            ttiom::test::moe::Row{.session = 0, .pos = 5, .mode = Mode::Decode},
            ttiom::test::moe::Row{.session = 1, .pos = 10, .mode = Mode::Verify},
            ttiom::test::moe::Row{.session = 1, .pos = 11, .mode = Mode::Verify},
        });
        rig.step->cq0_finished();

        // Reading counters before commit materializes non-verify row 0 (layer 0) without counting Verify rows.
        CHECK(rig.step->counters(0).routed_picks == 2U * static_cast<std::uint64_t>(kK));
        CHECK(rig.step->counters(1).routed_picks == 0);
        CHECK(rig.policy->ticks.empty());

        // Commit 1 of 2 Verify rows for session 1: both layers commit 1 kept row, single tick with 1 + 1 = 2 tokens.
        rig.step->commit(1, 1);
        CHECK(rig.step->counters(1).routed_picks == 2U * static_cast<std::uint64_t>(kK));
        CHECK(rig.step->counters().routed_picks == 4U * static_cast<std::uint64_t>(kK));
        REQUIRE(rig.policy->ticks.size() == 1);
        CHECK(rig.policy->ticks[0].tokens == 2);
    }

    SUBCASE("drain_pending and reset before commit_verify do not count rejected Verify rows") {
        PickRig rig;
        constexpr int kCap = 4;
        rig.world.picks_out.assign(40 * kCap * kRecordBytes, std::byte{0});
        for (int r = 0; r < 4; ++r) {
            const Picks p = make_picks(0, r + 200);
            set_record(
                rig.world.picks_out, r, std::span<const std::uint16_t>(p.ids), std::span<const std::uint32_t>(p.bits));
        }
        Driver d = rig.driver();
        d.layers = 1;
        d.fast_mask = 0x1;
        d.run_rows({
            ttiom::test::moe::Row{.session = 0, .pos = 10, .mode = Mode::Verify},
            ttiom::test::moe::Row{.session = 0, .pos = 11, .mode = Mode::Verify},
            ttiom::test::moe::Row{.session = 0, .pos = 12, .mode = Mode::Verify},
            ttiom::test::moe::Row{.session = 0, .pos = 13, .mode = Mode::Verify},
        });
        rig.step->cq0_finished();
        rig.step->drain_pending();
        CHECK(rig.step->counters().routed_picks == 0);
        CHECK(rig.policy->observed.empty());
        rig.step->reset(0);
        CHECK(rig.step->counters().routed_picks == 0);
        CHECK(rig.policy->observed.empty());
        CHECK(rig.policy->ticks.empty());
    }
}
