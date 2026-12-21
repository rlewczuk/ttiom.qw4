// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace ttiom::dense {

struct DensePlan;  // src/dense/weights.hpp: the loaded matrices' immutable plans and digest

// What LayerStack::open allocated, by class: DRAM + L1 allocated bytes taken around each step of the open.
// kv: every KV byte but the index keys' TILE copies, kv_tile; kv_session: one Session's bytes, computed from the
// layout (docs/architecture.md § 8.1.1); kv_shared: the rest of kv_all() (the chunk ring, the step and copy buffers,
// the TILE copies' zero rows, the bank rounding). sweep_store: the Prefill Sweep's extra per-chunk tensor sets
// (docs/architecture.md § 4.4), 0 without sweeps.
struct MemoryReport {
    std::size_t weights = 0, kv = 0, kv_tile = 0, kv_session = 0, kv_shared = 0, activations = 0, sweep_store = 0,
                trace_region = 0, free_dram = 0;
    std::size_t drafter_weights = 0;  // the Drafter's dense weights, a part of `weights`
    std::size_t drafter_fill = 0;     // chunk-shape Drafter prefill scratch, part of `activations`
    std::size_t gr_down_bytes_per_site = 0, gr_final_down_bytes = 0, gr_up_bytes_per_site = 0;
    std::vector<std::pair<std::string, std::size_t>> hooks;  // "engram", "moe"
    // Loaded dense matrices' effective plans (Backbone and active Drafter), and their canonical XXH3-128 digest.
    std::shared_ptr<const DensePlan> dense_plan;
    std::string dense_plan_digest;
    std::size_t kv_all() const { return kv + kv_tile; }
    void print(std::ostream&) const;  // one line per class, in bytes and MiB
};

}  // namespace ttiom::dense
