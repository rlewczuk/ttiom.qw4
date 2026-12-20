// SPDX-License-Identifier: Apache-2.0

// Device unit test for MoeStep's device slot_map [41, 256] UINT16 ROW_MAJOR DRAM, eligibility [41] UINT32 ROW_MAJOR
// DRAM, Promotion/Eviction single-row updates, constant Drafter identity row 40, and fast_layers telemetry
// (015-QW4-PERF/MOE/SLOT-MAP).

#include <doctest/doctest.h>
#include <sched.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>

#include "device_fixture.hpp"
#include "mini_gguf.hpp"
#include "moe/adapters.hpp"
#include "moe/testing.hpp"
#include "moe_step_kit.hpp"
#include "open_device_listener.hpp"
#include "temp_dir.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/dense/layer_recipe.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/moe/moe_shape.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/perf/breakdown.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/usage_profile.hpp"
#include "ttiom/reader/reader.hpp"
#include "ttiom/reader/replicas.hpp"

namespace {

using ttiom::ExpertCacheConfig;
using ttiom::GgufSet;
using ttiom::HostCacheConfig;
using ttiom::MoeOptions;
using ttiom::MoeStep;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using ttiom::placement::Budgets;
using ttiom::placement::CardPlacement;
using ttiom::placement::Decisions;
using ttiom::placement::Eviction;
using ttiom::placement::LayerStep;
using ttiom::placement::Placement;
using ttiom::placement::Policy;
using ttiom::placement::Promotion;
using ttiom::placement::Tick;
using ttiom::placement::UsageProfile;
using ttiom::test::dense::device;

constexpr int kLayers = 2;
constexpr int kExperts = 16;
constexpr int kK = 2;
constexpr int kDim = 256;  // dim / 32 = 8 (aligned to 8 DRAM banks -> compact bucket G=8 -> variants(L) == 2 > 1)
constexpr int kInter = 64;
constexpr int kDecodeRows = 32;
constexpr int kChunkTokens = 32;
constexpr int kSlotMapLayers = 41;
constexpr int kBackboneLayers = 40;
constexpr int kSlotMapExperts = 256;
constexpr std::uint16_t kColdSlot = 0xFFFF;

constexpr ttiom::moe::MoeShape kShape{
    .backbone_layers = kLayers,
    .drafter_layers = 1,
    .experts = kExperts,
    .k = kK,
    .dim = kDim,
    .inter = kInter,
    .swiglu_limit = 0.0F};

std::vector<int> available_cpus(int max_count) {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) {
        throw std::runtime_error("test_moe_slot_map_device: sched_getaffinity failed");
    }
    std::vector<int> cpus;
    for (int c = 0; c < CPU_SETSIZE && static_cast<int>(cpus.size()) < max_count; ++c) {
        if (CPU_ISSET(c, &set)) {
            cpus.push_back(c);
        }
    }
    if (cpus.empty()) {
        throw std::runtime_error("test_moe_slot_map_device: no CPUs in affinity mask");
    }
    return cpus;
}

class ScriptedPolicy final : public Policy {
public:
    explicit ScriptedPolicy(CardPlacement initial_placement) : initial_(std::move(initial_placement)) {}
    std::string_view name() const override { return "scripted"; }
    Placement initial(const Budgets&, const UsageProfile&) override { return {.cards = {initial_}, .host_loads = {}}; }
    void observe(const LayerStep&) override {}
    Decisions tick(const Tick& t) override {
        Decisions d = on_tick ? on_tick(t) : Decisions{};
        if (d.admit.empty() && d.release.empty()) {
            d.release.assign(t.transients.begin(), t.transients.end());
        }
        return d;
    }

    std::function<Decisions(const Tick&)> on_tick{};

private:
    CardPlacement initial_;
};

CardPlacement make_initial_placement() {
    CardPlacement p;
    // Layer 0: all 16 slots resident (fast-path eligible).
    // Layer 1: 11 slots with 1 spare so atomic replacement Promotions have a free upload slot (10 resident, 6 Cold).
    p.slots = {static_cast<std::uint16_t>(kExperts), 11U};
    p.spare = {0U, 1U};
    std::uint32_t next_id = 1;
    // Layer 0: load all 16 experts in reverse order so slot != expert (proves true ExpertCache::residency readback).
    for (int e = kExperts - 1; e >= 0; --e) {
        p.loads.push_back(
            Promotion{.id = next_id++, .layer = 0, .expert = static_cast<ttiom::placement::Expert>(e), .replaces = -1});
    }
    // Layer 1: load 10 of 16 experts (experts 0..9 resident, 10..15 Cold).
    for (int e = 0; e < 10; ++e) {
        p.loads.push_back(
            Promotion{.id = next_id++, .layer = 1, .expert = static_cast<ttiom::placement::Expert>(e), .replaces = -1});
    }
    return p;
}

void verify_slot_map_and_eligibility(MoeStep& step, std::span<const std::uint32_t> expected_elig) {
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    const ttnn::Tensor* sm_ptr = step.slot_map_tensor();
    const ttnn::Tensor* el_ptr = step.eligibility_tensor();
    REQUIRE(sm_ptr != nullptr);
    REQUIRE(el_ptr != nullptr);

    // Exact route_topk.cpp contract checks.
    CHECK(sm_ptr->dtype() == ttnn::DataType::UINT16);
    CHECK(sm_ptr->layout() == ttnn::Layout::ROW_MAJOR);
    CHECK(sm_ptr->logical_shape() == ttnn::Shape({kSlotMapLayers, kSlotMapExperts}));
    CHECK(sm_ptr->buffer()->page_size() == static_cast<std::uint32_t>(kSlotMapExperts * sizeof(std::uint16_t)));

    CHECK(el_ptr->dtype() == ttnn::DataType::UINT32);
    CHECK(el_ptr->layout() == ttnn::Layout::ROW_MAJOR);
    CHECK(el_ptr->logical_shape() == ttnn::Shape({kSlotMapLayers}));
    CHECK(el_ptr->buffer()->page_size() == static_cast<std::uint32_t>(kSlotMapLayers * sizeof(std::uint32_t)));

    const std::vector<std::uint16_t> sm = sm_ptr->to_vector<std::uint16_t>();
    const std::vector<std::uint32_t> el = el_ptr->to_vector<std::uint32_t>();
    REQUIRE(sm.size() == static_cast<std::size_t>(kSlotMapLayers) * static_cast<std::size_t>(kSlotMapExperts));
    REQUIRE(el.size() == static_cast<std::size_t>(kSlotMapLayers));

    // Backbone rows 0..1 match ExpertCache::residency(L) exactly, with 0xFFFF for Cold and trailing experts.
    for (int l = 0; l < kLayers; ++l) {
        const std::span<const int> res = step.cache().residency(l);
        REQUIRE(res.size() == static_cast<std::size_t>(kExperts));
        const std::size_t base = static_cast<std::size_t>(l) * static_cast<std::size_t>(kSlotMapExperts);
        for (int e = 0; e < kExperts; ++e) {
            const std::uint16_t want = res[static_cast<std::size_t>(e)] >= 0
                                           ? static_cast<std::uint16_t>(res[static_cast<std::size_t>(e)])
                                           : kColdSlot;
            CHECK(sm[base + static_cast<std::size_t>(e)] == want);
        }
        for (int e = kExperts; e < kSlotMapExperts; ++e) {
            CHECK(sm[base + static_cast<std::size_t>(e)] == kColdSlot);
        }
    }
    // Unused Backbone rows 2..39 remain 0xFFFF.
    for (int l = kLayers; l < kBackboneLayers; ++l) {
        const std::size_t base = static_cast<std::size_t>(l) * static_cast<std::size_t>(kSlotMapExperts);
        for (int e = 0; e < kSlotMapExperts; ++e) {
            CHECK(sm[base + static_cast<std::size_t>(e)] == kColdSlot);
        }
    }
    // Drafter row 40 holds constant identity 0..255.
    const std::size_t drafter_base =
        static_cast<std::size_t>(kBackboneLayers) * static_cast<std::size_t>(kSlotMapExperts);
    for (int e = 0; e < kSlotMapExperts; ++e) {
        CHECK(sm[drafter_base + static_cast<std::size_t>(e)] == static_cast<std::uint16_t>(e));
    }

    // Eligibility matches both host fast_layer(L) and expected values.
    REQUIRE(expected_elig.size() == static_cast<std::size_t>(kSlotMapLayers));
    for (int l = 0; l < kSlotMapLayers; ++l) {
        CHECK(el[static_cast<std::size_t>(l)] == expected_elig[static_cast<std::size_t>(l)]);
        CHECK(step.fast_layer(l) == (expected_elig[static_cast<std::size_t>(l)] == 1U));
    }
}

struct DeviceRig {
    ttiom::host::ThreadPool pool;
    UsageProfile profile;
    ttiom::moe::DeviceForm device_form;
    ttiom::reader::Reader reader;
    std::unique_ptr<ttiom::host::HostForm> form;
    ttiom::placement::HostBudget host_budget;
    ExpertCacheConfig cache_cfg;
    HostCacheConfig host_cfg;
    ttiom::perf::Breakdown bd;
    ScriptedPolicy* policy = nullptr;
    std::unique_ptr<MoeStep> step;

    DeviceRig(const GgufSet& gguf, const std::filesystem::path& profile_path, bool fast_path) :
        pool(ttiom::host::ThreadPoolOptions{.cpus = available_cpus(2)}),
        profile(UsageProfile::load(
            {.shipped = profile_path,
             .learned = profile_path.parent_path() / "unused.learned",
             .read_only = true,
             .shipped_only = true,
             .layers = static_cast<std::uint16_t>(kLayers),
             .experts = static_cast<std::uint16_t>(kExperts),
             .drafter_layers = 1})),
        device_form(ttiom::moe::make_device_form(gguf)),
        reader(ttiom::reader::Replicas::open(gguf, {}).files(), ttiom::reader::ReaderConfig{}),
        form(ttiom::host::make_host_form(gguf, kShape)),
        host_budget([&] {
            std::vector<std::uint64_t> sb;
            sb.reserve(static_cast<std::size_t>(kLayers) * static_cast<std::size_t>(kExperts));
            for (int l = 0; l < kLayers; ++l) {
                for (int e = 0; e < kExperts; ++e) {
                    sb.push_back(form->slot_bytes(l, e));
                }
            }
            const ttiom::reader::Pack pack = ttiom::reader::file_pack(form->locate(0, 0).file);
            const auto floor = static_cast<std::uint32_t>(reader.lanes(pack)) + static_cast<std::uint32_t>(pool.size());
            return ttiom::placement::host_classes(std::uint64_t{16} << 20, sb, floor, profile);
        }()),
        cache_cfg{},
        host_cfg{
            .layers = static_cast<std::uint16_t>(kLayers),
            .experts = static_cast<std::uint16_t>(kExperts),
            .lock = false} {
        auto pol = std::make_unique<ScriptedPolicy>(make_initial_placement());
        policy = pol.get();
        MoeOptions opts;
        opts.fast_path = fast_path;
        opts.host_fill = false;
        opts.drafter = &gguf;
        opts.breakdown = &bd;
        auto backend = ttiom::moe::make_backend(kShape, *form, gguf, device_form, pool, cache_cfg, reader, host_cfg);
        step = ttiom::moe::testing::make(
            std::move(backend), kShape, std::move(pol), profile, nullptr, std::move(opts), host_budget);
        const ttiom::dense::Context ctx{
            .device = device(),
            .decode_rows = kDecodeRows,
            .chunk_tokens = kChunkTokens,
            .sweep_tokens = kChunkTokens,
            .gguf = &gguf};
        step->prepare(ctx);
        step->load_initial_experts(true);
    }
};

}  // namespace

TEST_CASE(
    "SLOT-MAP device: slot_map and eligibility readback, Promotion/Eviction updates, row 40 identity, fast_layers") {
    const ttiom::test::TempDir tmp;
    const std::filesystem::path gguf_path = ttiom::test::engine::write_mini_gguf(
        tmp.path("slot-map-mini.gguf"),
        {.layers = kLayers, .experts = kExperts, .hidden = kDim, .intermediate = kInter, .drafter = true});
    const std::filesystem::path profile_path =
        ttiom::test::moe::write_uniform_profile(tmp.path("usage-profile.shipped"), kLayers, kExperts, kK);
    const GgufSet gguf(gguf_path);

    const std::array<std::int32_t, 1> tok{1};
    auto decode_step = [&](std::int64_t pos) {
        return Step{.mode = Mode::Decode, .tokens = tok, .start_pos = pos, .logits = Logits::None};
    };

    SUBCASE("fast_path=true: initial sync, Promotion on layer 1, Eviction on layer 0") {
        DeviceRig rig(gguf, profile_path, /*fast_path=*/true);
        REQUIRE(rig.step->variants(0) > 1);
        REQUIRE(rig.step->variants(1) > 1);

        // Step 1: initial sync after blocking load_initial_experts.
        bool scheduled_promo = false;
        rig.policy->on_tick = [&](const Tick&) {
            Decisions d;
            if (!scheduled_promo) {
                scheduled_promo = true;
                // Replace resident expert 3 in layer 1 with Cold expert 12.
                d.promote.push_back(Promotion{.id = 100, .layer = 1, .expert = 12, .replaces = 3});
            }
            return d;
        };

        const auto b1 = rig.bd.totals();
        rig.step->begin(decode_step(0));
        const auto t1 = rig.bd.totals() - b1;
        CHECK(t1.fast_steps == 1);
        CHECK(t1.fast_layers_sum == 1);
        CHECK(t1.fast_layers_min == 1);

        std::array<std::uint32_t, kSlotMapLayers> want_elig{};
        want_elig[0] = 1U;
        verify_slot_map_and_eligibility(*rig.step, want_elig);

        const int old_slot_e3 = rig.step->cache().slot(1, 3);
        REQUIRE(old_slot_e3 >= 0);
        REQUIRE(rig.step->cache().slot(1, 12) == -1);
        const std::uint64_t gen0_before = rig.step->layer_generation(0);
        const std::uint64_t gen1_before = rig.step->layer_generation(1);

        rig.step->end(decode_step(0));

        // Wait until Promotion id=100 finishes on CACHE's thread and commits in begin().
        std::int64_t pos = 1;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (rig.step->layer_generation(1) == gen1_before && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            const Step s = decode_step(pos++);
            rig.step->begin(s);
            if (rig.step->layer_generation(1) > gen1_before) {
                break;
            }
            rig.step->end(s);
        }
        REQUIRE(rig.step->layer_generation(1) > gen1_before);
        CHECK(rig.step->layer_generation(0) == gen0_before);
        CHECK(rig.step->cache().slot(1, 3) == -1);
        CHECK(rig.step->cache().slot(1, 12) >= 0);
        CHECK(rig.step->cache().slot(1, 12) != old_slot_e3);

        // Verify Promotion updated layer 1 row while leaving layer 0 and row 40 intact.
        verify_slot_map_and_eligibility(*rig.step, want_elig);

        // Schedule a standalone Eviction on layer 0 (expert 5) on this step's end().
        bool scheduled_evict = false;
        rig.policy->on_tick = [&](const Tick&) {
            Decisions d;
            if (!scheduled_evict) {
                scheduled_evict = true;
                d.evict.push_back(Eviction{.layer = 0, .expert = 5});
            }
            return d;
        };
        rig.step->end(decode_step(pos - 1));

        // Next begin(): Eviction commits -> layer 0 gen bumps, expert 5 becomes 0xFFFF, eligibility[0] flips 1 -> 0.
        const auto b_ev = rig.bd.totals();
        const Step s_ev = decode_step(pos++);
        rig.step->begin(s_ev);
        const auto t_ev = rig.bd.totals() - b_ev;

        CHECK(rig.step->layer_generation(0) == gen0_before + 1);
        CHECK(rig.step->cache().slot(0, 5) == -1);
        CHECK(t_ev.fast_steps == 1);
        CHECK(t_ev.fast_layers_sum == 0);
        CHECK(t_ev.fast_layers_min == 0);

        want_elig[0] = 0U;
        verify_slot_map_and_eligibility(*rig.step, want_elig);
        rig.step->end(s_ev);
    }

    SUBCASE("fast_path=false: slot_map populated, eligibility all 0, fast_layers 0") {
        DeviceRig rig(gguf, profile_path, /*fast_path=*/false);
        const auto b = rig.bd.totals();
        const Step s = decode_step(0);
        rig.step->begin(s);
        const auto t = rig.bd.totals() - b;

        CHECK(t.fast_steps == 1);
        CHECK(t.fast_layers_sum == 0);
        CHECK(t.fast_layers_min == 0);

        const std::array<std::uint32_t, kSlotMapLayers> all_zero{};
        verify_slot_map_and_eligibility(*rig.step, all_zero);
        rig.step->end(s);
    }
}
