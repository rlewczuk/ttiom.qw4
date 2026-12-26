// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/dense/device.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/moe/device_form.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/usage_profile.hpp"
#include "ttiom/reader/reader.hpp"
#include "ttiom/reader/replicas.hpp"

namespace ttiom {
class GgufSet;
}

// The device backend's parameters (002-ENGINE/ENGINE/DEVICE spec § Key mapping): every component's, from the
// config. make_device_backend (backend.hpp) reads the config only through device_params and the Model's KV factories
// (Model::kv_policy, reach_rule).
namespace ttiom::engine {

class Config;
struct LedgerInputs;                  // src/engine/memory_ledger.hpp
struct MemoryLedger;                  // src/engine/memory_ledger.hpp
enum class CapSource : std::uint8_t;  // src/engine/memory_ledger.hpp

struct DeviceParams {
    std::filesystem::path model;
    std::filesystem::path drafter;  // the drafter key: the Drafter layer's GGUF; empty: --model's own, if any
    int spec = 0;                   // the spec key: Draft Length k; 0: speculation off
    int sessions = 1;               // the sessions key: Requests run at once
    dense::Config dense;            // sessions: the KV sets (kv_sets); context_length (per set), prefill.chunk_tokens
    dense::DeviceConfig device;     // device.*, threads.aux_cpus; command_queues 2
    int step_cpu = 0;               // threads.step_cpu (PROCESS pins the Step Thread)
    host::ThreadPoolOptions pool;   // host.*
    engram::Config engram;          // engram.*
    HostCacheConfig host_cache;     // lock: memory.lock_host_variants; fill_cpus: reader.cpus; the rest set at open
    std::optional<std::uint64_t> cap_mib;  // memory.cap_mib; nullopt: "auto"
    std::optional<int> stream_slots;       // prefill.stream_slots; nullopt: "auto" (moe.stream_slots set at open)
    std::optional<int> sweep_tokens;       // prefill.sweep_tokens; nullopt: "auto" (dense.sweep_tokens set at open)
    ExpertCacheConfig cache;               // cache.*; warn left empty
    reader::ReaderConfig reader;           // reader.*; warn left empty
    placement::Config placement;           // profile paths resolved
    placement::ProfileOptions profile;
    MoeOptions moe;                                 // reproducible; overlap
    bool debug = false;                             // log.level debug: the close and DRAM diag events
    bool info_diag = true;                          // log.level != warning: info-level diag events (device_memory)
    bool breakdown = true;                          // perf.breakdown
    bool sync_segments = false;                     // perf.sync_segments
    bool layer_events = false;                      // perf.layer_events
    bool prompt_cache = false;                      // prompt_cache_wanted: step memory adds the host Tier's entry
    std::optional<std::uint64_t> prompt_cache_mib;  // prompt_cache.host.mib; nullopt: "auto"
    std::vector<SsdDirKey> prompt_cache_ssd_dirs;   // prompt_cache.ssd.dirs while prompt_cache; prepared at step reader
    // dense.breakdown, engram.breakdown and moe.breakdown stay null here: the backend points them at its own.
};

// Pure: touches no file. A finished, non-fake Config.
DeviceParams device_params(const Config&);

// Whether a Prefill Sweep may run: not in Reproducible Mode at more than one running session (the KV sets beyond
// sessions do not count). Pure.
bool sweeps_run(const DeviceParams&);

// DeviceBackend::sample's entry for `r` at step row `row`, at every sessions count: the draw's index is r.step, the
// Request's generated-token index (docs/adr/014-qw4-mtp.md decision 2), never the Session's position; the settings
// and mask pass unchanged; the penalty counts are copied into `store` (cleared first), which the entry's counts view.
// Pure.
dense::RowSample dense_row_sample(const SampleRow& r, int row, std::vector<dense::TokenCount>& store);

// prefill.stream_slots (docs/architecture.md § 10.7): the explicit value, or "auto" (nullopt) = reader lanes (of the
// Host Form's pack) + Cold Expert workers (host.cpus), at least 2. Pure.
int resolve_stream_slots(std::optional<int> explicit_slots, int lanes, int workers);

// The host memory ledger's inputs (docs/architecture.md § 10.8) from the params, the GgufSet, the Host Form (slot
// bytes, scratch at prefill.chunk_tokens, sweep row scratch, copies_feed_promotions) and the reader: reserve floor =
// max(the lanes of Pack::coded + host.cpus, the resolved prefill.stream_slots). No sweep: resolve_sweep sets it.
LedgerInputs ledger_inputs(
    const DeviceParams&, std::uint64_t cap, CapSource, const GgufSet&, const host::HostForm&, const reader::Reader&);

// Step host_form: GgufHostForm (host::make_host_form) at the Model's MoeShape, validating all per-layer quant types
// and CPU ISA features; DeviceError "host_form: …" when it fails.
std::unique_ptr<host::HostForm> open_host_form(const GgufSet&, const moe::MoeShape&);

// Step usage profile: resolves default <dir-of-model>/usage-profile.shipped when opts.shipped is empty, emitting a
// usage_profile diag and falling back to uniform heat when absent; an explicit missing path throws DeviceError.
std::unique_ptr<placement::UsageProfile> open_usage_profile(
    placement::ProfileOptions opts,
    const GgufSet& main,
    const moe::MoeShape& shape,
    const std::function<void(const nlohmann::json&)>& on_diag = {});

// Step drafter (MTP-LOAD): a --drafter file must describe the Model's Drafter. Its qwen4exp embedding_length,
// vocabulary size (vocab_size, else the tokenizer's token count), attention.* (incl. indexer), rope.*,
// hyper_connection.* and expert_* keys must equal --model's (a per-layer array over the Backbone's layers only), and
// its Drafter layer must be --model's Backbone layer count. A key --model lacks, or the Drafter file lacks, is not
// compared (the MTP-only layout has no vocab_size; ple.* and ssm.* are the Backbone's). std::runtime_error
// "<key>: <value>, model has <value>" at the first difference.
void check_drafter_keys(const GgufSet& model, const GgufSet& drafter);

inline constexpr std::uint32_t kSlotFloorPerLayer = 2;  // docs/architecture.md § 8.1.1

// The slot floor's verdict on a Placement's slots per layer: std::nullopt when it may start, else the startup_failed
// message. Only the "auto" budget (nullopt) is checked: an explicit one, 0 included, is the user's choice. The KV is
// that of `sessions` + `extra_sets` sets (prompt_cache.device.sessions).
std::optional<std::string> slot_floor_failure(
    const std::optional<std::uint64_t>& budget_mib,
    int sessions,
    int extra_sets,
    std::int64_t context_length,
    double kv_mib,
    std::span<const std::uint32_t> slots_per_layer);

// The Cold Expert pool, built on the Step Thread: ThreadPool takes only CPUs in its caller's mask, and PROCESS has
// pinned that thread to threads.step_cpu, so the caller holds the pool's CPUs while it builds it, then its own.
std::unique_ptr<host::ThreadPool> make_cold_pool(const host::ThreadPoolOptions&);

// Step reader's diag (docs/engine.md § Startup): {"reader": {"choice", "drives": [{disk, model, depth, rate_bps,
// card_links, packs, engram, copies, cache}]}} over every drive, the cache-only ones last; a drive's copies are the
// Replicas' copies on its disk, its cache the cache_dirs (the reader's) read on it.
nlohmann::json reader_diag(
    const reader::Reader&,
    const reader::Replicas&,
    bool round_robin,
    std::span<const std::filesystem::path> cache_dirs = {});

// What the KV depends on (006-CACHE/ENGINE-SAVE spec § Namespace, 014-QW4-MTP/CACHE-DRAFTER § Format): sorted
// `shard:<filename>:<size>:<header_xxh3_128>` lines over all shards of the GgufSet, plus
// `device_form=<bfp4_b|bfp8_b>`, optional Drafter identity when `drafter` is non-null (`drafter=model` when
// `drafter == &main`, else sorted `drafter:<filename>:<size>:<header_xxh3_128>` lines), `fp32=<canonical qwen4.fp32
// subset>` (sorted as hc,qsa,indexer,router; always present, `fp32=` for the empty subset), `gr_fused=<0|1>`,
// `gr_deferred_norm=<0|1>`, `qsa_fused=<0|1>`, `qsa_score_fp32=<0|1>`, optional `qsa_topk_desc=1` (omitted when
// false), optional `gdn_fuse=<non-exact parts>` (omitted when no non-Exact GDN part is enabled), `router_fused=<0|1>`,
// `shared_expert_layout=<off|fused|concurrent>`, `engram_fused=<0|1>`, `moe_fused_experts=<0|1>`, and, when
// `dense_plan` is non-empty, `dense_plan=<hex>` (the loaded dense matrices' XXH3-128 digest), joined by '\n'.
std::string kv_identity(
    const GgufSet& main,
    moe::DeviceMode mode,
    const GgufSet* drafter = nullptr,
    bool gr_fused = false,
    bool gr_deferred_norm = false,
    bool qsa_fused = false,
    std::string_view gdn_fuse = "",
    bool moe_fused_experts = false,
    std::string_view fp32 = "",
    std::string_view dense_plan = "",
    bool qsa_score_fp32 = false,
    bool router_fused = false,
    std::string_view shared_expert_layout = "off",
    bool engram_fused = false,
    bool qsa_topk_desc = false);

}  // namespace ttiom::engine
