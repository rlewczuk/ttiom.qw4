// SPDX-License-Identifier: Apache-2.0

// Shared mini-GGUF MoeStep device rig (015-QW4-PERF/MOE/SLOT-MAP and .../FAST-PATH): a ~1.2 MiB synthetic 2-layer
// x 16-expert MXFP4 GGUF with a scripted placement (layer 0 all 16 slots resident, layer 1 10 of 16 experts
// partial), its MoeStep, and the small device-tensor helpers the device tests share. Device tests only, on the
// thread that opened device().

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string_view>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/perf/breakdown.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/placement/usage_profile.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom {
class GgufSet;
}  // namespace ttiom

namespace ttiom::test::moe {

inline constexpr int kLayers = 2;
inline constexpr int kExperts = 16;
inline constexpr int kK = 2;
inline constexpr int kDim = 256;  // dim / 32 = 8 whole DRAM bank rows -> compact bucket G=8 -> variants(0) == 2
inline constexpr int kInter = 64;
inline constexpr int kDecodeRows = 32;
inline constexpr int kChunkTokens = 32;
inline constexpr int kSlotMapLayers = 41;
inline constexpr int kBackboneLayers = 40;
inline constexpr int kSlotMapExperts = 256;
inline constexpr int kPicksWords = 16;
inline constexpr std::uint16_t kColdSlot = 0xFFFF;

struct MiniMoeRigOptions {
    bool fast_path = false;
    bool drafter = false;        // the mini-GGUF's Drafter layer blk.2, MoeOptions::drafter, and drafter_layers 1
    bool learn_profile = false;  // keep read_only but not shipped_only, so UsageProfile::count records in memory
    placement::TraceRecorder* trace = nullptr;  // optional routing trace; outlives the rig
};

class ScriptedPolicy final : public placement::Policy {
public:
    explicit ScriptedPolicy(placement::CardPlacement initial_placement) : initial_(std::move(initial_placement)) {}
    std::string_view name() const override { return "scripted"; }
    placement::Placement initial(const placement::Budgets&, const placement::UsageProfile&) override {
        return {.cards = {initial_}, .host_loads = {}};
    }
    void observe(const placement::LayerStep&) override {}
    placement::Decisions tick(const placement::Tick& t) override {
        placement::Decisions d = on_tick ? on_tick(t) : placement::Decisions{};
        if (d.admit.empty() && d.release.empty()) {
            d.release.assign(t.transients.begin(), t.transients.end());
        }
        return d;
    }

    std::function<placement::Decisions(const placement::Tick&)> on_tick{};

private:
    placement::CardPlacement initial_;
};

std::vector<int> available_cpus(int max_count);

// Layer 0: all 16 slots resident (fast-path eligible). Layer 1: 11 slots with 1 spare so atomic replacement
// Promotions have a free upload slot (10 resident experts, 6 Cold; partial -> ineligible). Layer 0's experts load in
// reverse order so slot != expert (proves the true ExpertCache::residency readback).
placement::CardPlacement make_initial_placement();

// [1,1,32,256] FLOAT32 TILE probs whose row 0 holds the given 256 values (other rows zero).
ttnn::Tensor make_probs(const std::vector<float>& row);

void finish();

// The rig's MoeStep and everything it refers to: pool, shipped Usage Profile, DeviceForm, Reader, HostForm, Host
// Budget, Host Cache and Expert Cache configs, Breakdown, Scripted Policy (via policy) and the prepared MoeStep with
// its initial experts loaded.
struct MiniMoeDeviceRig {
    ttiom::host::ThreadPool pool;
    placement::UsageProfile profile;
    ttiom::moe::DeviceForm device_form;
    ttiom::reader::Reader reader;
    std::unique_ptr<ttiom::host::HostForm> form;
    placement::HostBudget host_budget;
    ExpertCacheConfig cache_cfg;
    HostCacheConfig host_cfg;
    ttiom::perf::Breakdown bd;
    ScriptedPolicy* policy = nullptr;
    std::unique_ptr<MoeStep> step;

    MiniMoeDeviceRig(const GgufSet& gguf, const std::filesystem::path& profile_path, const MiniMoeRigOptions& o);
};

}  // namespace ttiom::test::moe
