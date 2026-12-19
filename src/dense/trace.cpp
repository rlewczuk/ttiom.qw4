// SPDX-License-Identifier: Apache-2.0

#include "dense/trace.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <format>
#include <stdexcept>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "dense/memory_report.hpp"

namespace ttiom::dense {

namespace {

const ttnn::QueueId kCq0{0};

double mib(std::size_t bytes) { return static_cast<double>(bytes) / 1048576.0; }

std::size_t index(SegmentId id) {
    switch (id.kind) {
        case SegmentId::Kind::A: return std::size_t{2} * static_cast<std::size_t>(id.layer);
        case SegmentId::Kind::B: return (std::size_t{2} * static_cast<std::size_t>(id.layer)) + 1;
        case SegmentId::Kind::H: return std::size_t{2} * static_cast<std::size_t>(id.layer);  // layer: the count
    }
    return 0;
}

}  // namespace

std::string name(SegmentId id) {
    switch (id.kind) {
        case SegmentId::Kind::A: return "A_" + std::to_string(id.layer);
        case SegmentId::Kind::B:
            return "B_" + std::to_string(id.layer) + (id.variant == 0 ? "" : "v" + std::to_string(id.variant));
        case SegmentId::Kind::H: return id.variant == 0 ? "H" : "Hv" + std::to_string(id.variant);
        case SegmentId::Kind::D_A: return "D_A";
        case SegmentId::Kind::D_B: return "D_B" + (id.variant == 0 ? std::string() : "v" + std::to_string(id.variant));
        case SegmentId::Kind::D_H: return "D_H";
        case SegmentId::Kind::D_F: return "D_F";
    }
    return {};
}

std::vector<SegmentId> segment_order(int layers) {
    std::vector<SegmentId> order(static_cast<std::size_t>((2 * layers) + 1));
    for (int L = 0; L < layers; ++L) {
        order[index({.kind = SegmentId::Kind::A, .layer = L})] = {.kind = SegmentId::Kind::A, .layer = L};
        order[index({.kind = SegmentId::Kind::B, .layer = L})] = {.kind = SegmentId::Kind::B, .layer = L};
    }
    order[index({.kind = SegmentId::Kind::H, .layer = layers})] = {.kind = SegmentId::Kind::H, .layer = layers};
    return order;
}

bool replays(int R, bool replay_on, bool eager_set) { return R == kDecodeRows && replay_on && !eager_set; }

void TraceStats::add(SegmentId id, std::size_t n) {
    bytes.emplace_back(id, n);
    total_bytes += n;
}

void TraceStats::print(std::ostream& out) const {
    for (const auto& [id, n] : bytes) {
        out << std::format("dense trace: {:<6} {:>12} B {:>9.3f} MiB\n", name(id), n, mib(n));
    }
    out << std::format("dense trace: {:<6} {:>12} B {:>9.3f} MiB\n", "total", total_bytes, mib(total_bytes));
    out << std::format("dense trace: {:<6} {:>12} B {:>9.3f} MiB\n", "region", region_bytes, mib(region_bytes));
}

void TraceStats::print_summary(std::ostream& out) const {
    const auto largest =
        std::max_element(bytes.begin(), bytes.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    out << std::format(
        "dense traces: {} segments, total {} B ({:.1f} MiB), region {} B ({:.1f} MiB)",
        bytes.size(),
        total_bytes,
        mib(total_bytes),
        region_bytes,
        mib(region_bytes));
    if (largest != bytes.end()) {
        out << std::format(", largest {} {} B", name(largest->first), largest->second);
    }
    out << '\n';
}

Traces::~Traces() { release_all(); }

void Traces::release_all() noexcept {
    const std::vector<ttnn::MeshTraceId> all = all_ids();
    variant_ids_.clear();
    h_logits_.reset();
    drafter_a_.reset();
    drafter_b_.clear();
    drafter_h_.reset();
    drafter_f_.reset();
    if (all.empty()) {
        return;
    }
    // No non-blocking replay may be in flight when its trace buffer goes.
    try {
        tt::tt_metal::distributed::Finish(device_.mesh_command_queue(0));
    } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): a destructor; the device is reset after
    }
    for (const ttnn::MeshTraceId id : all) {
        try {
            ttnn::operations::trace::release_trace(&device_, id);
        } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): release what can be released
        }
    }
    ids_.clear();
}

void Traces::capture(
    const std::function<void(SegmentId)>& run,
    const std::function<int(int layer)>& variants,
    int drafter_b_variants,
    bool drafter_fill,
    int h_variants) {
    namespace trace = ttnn::operations::trace;
    release_all();
    stats_ = TraceStats{.bytes = {}, .total_bytes = 0, .region_bytes = trace_region_bytes(device_)};
    std::vector<SegmentId> order = segment_order(layers_);
    ids_.reserve(order.size());
    variant_ids_.assign(static_cast<std::size_t>(layers_), {});
    for (int L = 0; L < layers_ && variants; ++L) {
        for (int v = 1; v < variants(L); ++v) {
            order.push_back({.kind = SegmentId::Kind::B, .layer = L, .variant = v});
        }
    }
    if (h_variants > 1) {
        order.push_back({.kind = SegmentId::Kind::H, .layer = layers_, .variant = 1});
    }
    if (drafter_b_variants > 0) {
        order.push_back({.kind = SegmentId::Kind::D_A, .layer = layers_});
        for (int v = 0; v < drafter_b_variants; ++v) {
            order.push_back({.kind = SegmentId::Kind::D_B, .layer = layers_, .variant = v});
        }
        order.push_back({.kind = SegmentId::Kind::D_H, .layer = layers_});
        if (drafter_fill) {
            order.push_back({.kind = SegmentId::Kind::D_F, .layer = layers_});
        }
    }
    // Every segment's programs are compiled before the first capture: a program first made after a capture
    // would be allocated after it, and a bottom-up buffer it owns would lie in that capture's transients.
    for (const SegmentId id : order) {
        run(id);
    }
    for (const SegmentId id : order) {
        const std::size_t before = device_.get_trace_buffers_size();
        const std::size_t allocated_before = trace_allocated_bytes(device_);
        const ttnn::MeshTraceId trace_id = trace::begin_trace_capture(&device_, kCq0);
        try {
            run(id);
        } catch (...) {
            // Leave capture mode if tt-metal still can; the original error is what matters.
            try {
                trace::end_trace_capture(&device_, trace_id, kCq0);
            } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): rethrown below
            }
            keep(id, trace_id);
            release_all();
            throw;
        }
        try {
            trace::end_trace_capture(&device_, trace_id, kCq0);
        } catch (const std::exception& e) {
            // tt-metal ends the recording and counts the capture in get_trace_buffers_size() before it checks the
            // count against the region and then allocates the trace buffer. The count undercounts the region's use
            // (each bank holds whole pages), so the allocation can fail with the count within the region; either
            // failure leaves no buffer (the region's allocated bytes unchanged), and tt-metal never takes the failed
            // capture off the count, so it is restored here.
            const std::size_t total = device_.get_trace_buffers_size();
            const bool overflow = total > before && trace_allocated_bytes(device_) == allocated_before;
            if (overflow) {
                device_.set_trace_buffers_size(static_cast<std::uint32_t>(before));
            }
            keep(id, trace_id);
            release_all();
            if (!overflow) {
                throw;  // not the region: tt-metal's own error
            }
            throw std::runtime_error(std::format(
                "LayerStack: the trace of segment {} ({} B) does not fit the trace region of {} B ({} B in use by the "
                "captures before it); raise device.trace_region_mib ({})",
                name(id),
                total - before,
                stats_.region_bytes,
                allocated_before,
                e.what()));
        }
        keep(id, trace_id);
        stats_.add(id, device_.get_trace_buffers_size() - before);
    }
}

void Traces::keep(SegmentId id, ttnn::MeshTraceId trace_id) {
    switch (id.kind) {
        case SegmentId::Kind::H:
            if (id.variant == 1) {
                h_logits_ = trace_id;
                return;
            }
            break;
        case SegmentId::Kind::D_A: drafter_a_ = trace_id; return;
        case SegmentId::Kind::D_B: drafter_b_.push_back(trace_id); return;
        case SegmentId::Kind::D_H: drafter_h_ = trace_id; return;
        case SegmentId::Kind::D_F: drafter_f_ = trace_id; return;
        default: break;
    }
    if (id.variant == 0) {
        ids_.push_back(trace_id);
    } else {
        variant_ids_.at(static_cast<std::size_t>(id.layer)).push_back(trace_id);
    }
}

std::vector<ttnn::MeshTraceId> Traces::all_ids() const {
    std::vector<ttnn::MeshTraceId> all = ids_;
    for (const auto& layer : variant_ids_) {
        all.insert(all.end(), layer.begin(), layer.end());
    }
    if (h_logits_) {
        all.push_back(*h_logits_);
    }
    if (drafter_a_) {
        all.push_back(*drafter_a_);
    }
    all.insert(all.end(), drafter_b_.begin(), drafter_b_.end());
    if (drafter_h_) {
        all.push_back(*drafter_h_);
    }
    if (drafter_f_) {
        all.push_back(*drafter_f_);
    }
    return all;
}

ttnn::MeshTraceId Traces::id(SegmentId id) const {
    switch (id.kind) {
        case SegmentId::Kind::H:
            if (id.variant > 0) {
                if (id.variant == 1 && h_logits_) {
                    return *h_logits_;
                }
                throw std::out_of_range("Traces: " + name(id) + " not captured");
            }
            break;
        case SegmentId::Kind::D_A:
            if (!drafter_a_) {
                throw std::out_of_range("Traces: D_A not captured");
            }
            return *drafter_a_;
        case SegmentId::Kind::D_B: return drafter_b_.at(static_cast<std::size_t>(id.variant));
        case SegmentId::Kind::D_H:
            if (!drafter_h_) {
                throw std::out_of_range("Traces: D_H not captured");
            }
            return *drafter_h_;
        case SegmentId::Kind::D_F:
            if (!drafter_f_) {
                throw std::out_of_range("Traces: D_F not captured");
            }
            return *drafter_f_;
        default: break;
    }
    return id.variant == 0
               ? ids_.at(index(id))
               : variant_ids_.at(static_cast<std::size_t>(id.layer)).at(static_cast<std::size_t>(id.variant - 1));
}

void Traces::replay(SegmentId id) {
    ttnn::operations::trace::execute_trace(&device_, this->id(id), kCq0, /*blocking=*/false);
}

}  // namespace ttiom::dense
