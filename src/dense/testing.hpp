// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <vector>

#include <ttnn/device.hpp>

#include "dense/memory_report.hpp"
#include "dense/points.hpp"
#include "dense/trace.hpp"
#include "ttiom/dense/layer_stack.hpp"

// The LayerStack's internals for DENSE's tests and test-only modes, defined in layer_stack.cpp; a Model's own
// accessors are in its testing.hpp.
namespace ttiom::dense::testing {

const MemoryReport& memory_report(const LayerStack&);
void set_point_sink(LayerStack&, PointSink*);       // null: no points
void set_breakdown(LayerStack&, perf::Breakdown*);  // Config::breakdown after open; null: none
void set_replay(LayerStack&, bool);  // on (the default): steps at R = 32 replay; off: every step runs eagerly
void warm_kv_io(LayerStack&);        // open's kv_io warm-up again: a row read and write-back, a retile of Session 0
const TraceStats& trace_stats(const LayerStack&);                    // the captures of open
const std::vector<ttnn::MeshTraceId>& trace_ids(const LayerStack&);  // in capture_order (trace_stats().bytes)
bool has_trace(const LayerStack&, SegmentId);                        // whether `id` was captured
ttnn::MeshTraceId trace_id(const LayerStack&, SegmentId);            // any captured segment's; std::out_of_range else
// The last step's ordered segment names (dense::name) and Engram upload markers "engram.upload(<layer>)".
const std::vector<std::string>& last_step_sequence(const LayerStack&);
// Called right before segment_b_shared(layer) on chunk steps that overlap shared_expert with routing; null: none.
void set_segment_b_hook(LayerStack&, std::function<void(int)>);
// Test-only: called around each Runtime::segment(s, id) during open()'s trace capture (begin=true before, false after).
void set_capture_observer(std::function<void(SegmentId, bool begin)>);
// Reads back one row (0..31) of the Drafter's last logits_rm into out (size >= drafter_head_vocab()).
void read_drafter_logits(LayerStack&, int row, std::span<float> out);
// Vocabulary width scored by the Drafter's head (full vocab when prefix is off, else prefix chunks' width).
std::size_t drafter_head_vocab(LayerStack&);
// Test-only: when non-empty, Drafter::draft step i (i >= 2) feeds tokens[i - 2] as the chain input token (for
// single-Session free runs comparing against MTP goldens, where the ceiling report feeds drafts.json).
void set_drafter_chain_tokens(LayerStack&, std::span<const std::int32_t> tokens);
// Config::moe_fast_path_verify: Fast-path Layers verified against host picks since open.
std::uint64_t fast_path_verified_layers(const LayerStack&);
// DEMB state and direct device readbacks for focused DEMB/Q4_DPOS tests.
bool demb_enabled(const LayerStack&);
const std::string& demb_fallback_reason(const LayerStack&);
std::vector<std::uint32_t> read_device_positions(LayerStack&);
std::vector<std::uint32_t> read_device_dpos_counter(LayerStack&);
std::vector<std::byte> read_device_e0(LayerStack&);

}  // namespace ttiom::dense::testing
