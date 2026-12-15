// SPDX-License-Identifier: Apache-2.0

// Model-free MOE test kit (002-ENGINE/MOE/DEVICE): a MoeStep built from a Model Directory at the caller's MoeShape and
// Host Form kind, plus pool clamping, forced placements, and the uniform Usage Profile writer. Everything runs on the
// thread that opened the device.

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/moe/moe_shape.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/placement/usage_profile.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom {
class GgufSet;
}  // namespace ttiom

namespace ttiom::test::moe {

namespace placement = ::ttiom::placement;  // not ttiom::test::placement

// The kit's Host Cache: small, 8 GiB with no fill (the model tests' miss path); full, every record plus the floors
// with the fill on (≈ 150 GB of anonymous region, unlocked: only for tests with the ram lock), and MoeStack waits for
// host_cache_loaded before its initial load.
enum class KitHost : std::uint8_t { small, full };

// The Model-specific part of a kit: the Model's MoeShape (its layers and experts those of the directory's Coded
// Pack) and the Host Form kind its Cold Experts run in.
struct KitForm {
    ttiom::moe::MoeShape shape;
    host::FormKind kind;
};

struct MoeStepOptions {
    placement::Config
        placement{};   // profile.shipped_only and read_only are forced on; empty shipped: the Model Directory's
    MoeOptions moe{};  // STEP; host_fill is forced false
    ExpertCacheConfig cache{};  // its form is forced: the kit always runs Coded Form; empty cpus: CPU 1, as ENGINE's
    int pool_size = 8;          // the pool's CPUs: the first pool_size CPUs of the affinity other than 0 and 1
    placement::TraceRecorder* trace = nullptr;  // outlives the kit
    KitHost host = KitHost::small;
};

// A MoeStep and what it refers to (members in this order): the pool, the shipped Usage Profile, the KitForm's
// DeviceForm, the Reader of the Expert Cache's Promotions and the Host Cache's reads (on CPU 1, ENGINE's service CPU;
// its Pack::coded the DeviceForm's pack), the KitForm's Host Form and a
// real Host Cache of 8 GiB (unlocked, fill thread on CPU 1) with no fill (MoeOptions::host_fill forced false), so
// every non-Hot expert is Offline until a step reads it. Not opened on a stack.
class MoeStepKit {
public:
    MoeStepKit(const MoeStepKit&) = delete;
    MoeStepKit& operator=(const MoeStepKit&) = delete;
    ~MoeStepKit();

    MoeStep& step();
    host::ThreadPool& pool();
    placement::UsageProfile& profile();
    const host::HostForm& form();
    const ttiom::moe::DeviceForm& device_form() const;
    KitHost host() const;
    void wait_host_cache_loaded();  // MoeOptions::host_cache_loaded's call, once prepare() started the fill
    // The expert's record: mapped read-only from the Coded Pack, or cached contiguous [gate | up | down] from GgufSet.
    const std::byte* record(int layer, int expert);

private:
    struct MappedPack;
    friend std::unique_ptr<MoeStepKit> make_moe_step(const ModelDir&, const KitForm&, const MoeStepOptions&);
    friend std::unique_ptr<MoeStepKit> make_moe_step(
        const GgufSet&, const ttiom::moe::MoeShape&, const MoeStepOptions&);
    MoeStepKit(const ModelDir&, const KitForm&, const MoeStepOptions&, std::vector<int> cpus);
    MoeStepKit(const GgufSet&, const ttiom::moe::MoeShape&, const MoeStepOptions&, std::vector<int> cpus);

    ttiom::moe::MoeShape shape_;
    // MoeStep keeps references to both configs (src/moe/adapters.cpp), so the kit owns copies.
    ExpertCacheConfig cache_;
    placement::Config placement_;
    std::unique_ptr<host::ThreadPool> pool_;
    placement::UsageProfile profile_;
    ttiom::moe::DeviceForm device_form_;  // the KitForm's kind's: the Hot kernel and the reader's Pack::coded
    reader::Reader reader_;
    HostCacheConfig host_config_;
    std::unique_ptr<host::HostForm> form_;
    KitHost host_;
    std::shared_ptr<std::promise<void>> loaded_ = std::make_shared<std::promise<void>>();
    std::shared_future<void> loaded_future_ = loaded_->get_future().share();
    placement::HostBudget host_budget_;
    std::unique_ptr<MappedPack> map_;  // record()'s, made on first use
    const GgufSet* gguf_ = nullptr;
    std::map<std::pair<int, int>, std::vector<std::byte>> gguf_records_;
    std::unique_ptr<MoeStep> step_;
};

// The CPUs of the process's affinity besides 0 and 1: the most a pool of the kit can have.
int pool_cpus_available();

// The wanted pool sizes, in order, each clamped to `available`; a size the clamp makes a duplicate, or any size at
// available 0, is dropped. Each change appends a line to notes ("pool 16 clamped to 14: …", "pool 16 skipped: …").
std::vector<int> clamp_pools(const std::vector<int>& wanted, int available, std::vector<std::string>* notes);

// std::invalid_argument when the affinity, without CPUs 0 and 1, has fewer than pool_size CPUs (callers skip with a
// message); std::logic_error when form.shape's layers or experts are not the directory's Coded Pack's (a caller's
// mistake, never a skip).
std::unique_ptr<MoeStepKit> make_moe_step(const ModelDir&, const KitForm&, const MoeStepOptions&);
std::unique_ptr<MoeStepKit> make_moe_step(const GgufSet&, const ttiom::moe::MoeShape&, const MoeStepOptions&);
// make_moe_step, with std::invalid_argument (too few CPUs) turned into ctest's skip: a message and std::exit(77).
std::unique_ptr<MoeStepKit> kit_or_skip(const ModelDir& dir, const KitForm& form, const MoeStepOptions& o);
std::unique_ptr<MoeStepKit> kit_or_skip(
    const GgufSet& model, const ttiom::moe::MoeShape& shape, const MoeStepOptions& o);

// For MoeOptions::forced: layer l's slots hold hot[l] in load order (load i → slot i), no spare, Promotion ids from 1.
// std::invalid_argument unless hot has shape.layers entries, each of distinct experts in 0..shape.experts-1.
placement::CardPlacement forced_placement(const ttiom::moe::MoeShape& shape, const std::vector<std::vector<int>>& hot);

// A uniform Usage Profile (every count 1) of layers × experts at k written to `path` (source "uniform", model
// "synthetic"), loadable as placement::Config's profile.shipped; returns path. A few KiB at Qwen's 40 × 256.
std::filesystem::path write_uniform_profile(const std::filesystem::path& path, int layers, int experts, int k);

}  // namespace ttiom::test::moe
