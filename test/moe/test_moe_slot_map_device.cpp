// SPDX-License-Identifier: Apache-2.0

// Device unit test for MoeStep's device slot_map [41, 256] UINT16 ROW_MAJOR DRAM, eligibility [41] UINT32 ROW_MAJOR
// DRAM, Promotion/Eviction single-row updates, constant Drafter identity row 40, and fast_layers telemetry
// (015-QW4-PERF/MOE/SLOT-MAP).

#include <doctest/doctest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>

#include "device_fixture.hpp"
#include "mini_gguf.hpp"
#include "mini_moe_rig.hpp"
#include "moe_step_kit.hpp"
#include "temp_dir.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/perf/breakdown.hpp"
#include "ttiom/placement/policy.hpp"

namespace {

using ttiom::GgufSet;
using ttiom::MoeStep;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using ttiom::placement::Decisions;
using ttiom::placement::Eviction;
using ttiom::placement::Promotion;
using ttiom::placement::Tick;
using ttiom::test::dense::device;
using ttiom::test::moe::kBackboneLayers;
using ttiom::test::moe::kColdSlot;
using ttiom::test::moe::kDim;
using ttiom::test::moe::kExperts;
using ttiom::test::moe::kInter;
using ttiom::test::moe::kK;
using ttiom::test::moe::kLayers;
using ttiom::test::moe::kSlotMapExperts;
using ttiom::test::moe::kSlotMapLayers;
using ttiom::test::moe::MiniMoeDeviceRig;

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
        MiniMoeDeviceRig rig(gguf, profile_path, {.fast_path = true, .drafter = true});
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
        MiniMoeDeviceRig rig(gguf, profile_path, {.fast_path = false, .drafter = true});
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
