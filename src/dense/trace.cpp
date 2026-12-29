// SPDX-License-Identifier: Apache-2.0

#include "dense/trace.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <format>
#include <optional>
#include <stdexcept>
#include <utility>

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
        case SegmentId::Kind::AB:
        case SegmentId::Kind::U: return 0;
    }
    return 0;
}

// tt-metal ends the recording and counts the capture in get_trace_buffers_size() before it checks the count against
// the region and then allocates the trace buffer. The count undercounts the region's use (each bank holds whole
// pages), so the allocation can fail with the count within the region; either failure leaves no buffer (the region's
// allocated bytes unchanged), and tt-metal never takes the failed capture off the count, so it is restored here.
std::optional<std::size_t> restore_if_overflow(
    ttnn::MeshDevice& device, std::size_t before, std::size_t allocated_before) {
    const std::size_t total = device.get_trace_buffers_size();
    if (total > before && trace_allocated_bytes(device) == allocated_before) {
        device.set_trace_buffers_size(static_cast<std::uint32_t>(before));
        return total;
    }
    return std::nullopt;
}

}  // namespace

std::string name(SegmentId id) {
    switch (id.kind) {
        case SegmentId::Kind::A: return "A_" + std::to_string(id.layer);
        case SegmentId::Kind::B:
            return "B_" + std::to_string(id.layer) + (id.variant == 0 ? "" : "v" + std::to_string(id.variant));
        case SegmentId::Kind::H: return id.variant == 0 ? "H" : "Hv" + std::to_string(id.variant);
        case SegmentId::Kind::AB:
            return "AB_" + std::to_string(id.layer) + (id.variant <= 1 ? "" : "v" + std::to_string(id.variant));
        case SegmentId::Kind::U: return id.variant == 0 ? "U" : "Uv" + std::to_string(id.variant);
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

std::vector<SegmentId> capture_order(
    int layers,
    const std::function<std::vector<int>(int layer)>& b_variants,
    const std::vector<int>& drafter_b_variants,
    bool drafter_fill,
    int h_variants,
    const std::function<std::vector<int>(int layer)>& ab_variants,
    const std::vector<int>& unified_variants) {
    if (layers < 0) {
        throw std::invalid_argument("capture_order: layers must be non-negative");
    }
    if (h_variants < 1 || h_variants > 2) {
        throw std::invalid_argument("capture_order: h_variants must be 1 or 2");
    }
    const auto check_variants = [](const std::vector<int>& vs, const char* what, int min_v = 0, int max_v = -1) {
        for (std::size_t i = 0; i < vs.size(); ++i) {
            if (vs[i] < min_v || (max_v >= 0 && vs[i] > max_v)) {
                throw std::invalid_argument(std::string("capture_order: invalid ") + what + " variant");
            }
            for (std::size_t j = 0; j < i; ++j) {
                if (vs[j] == vs[i]) {
                    throw std::invalid_argument(std::string("capture_order: duplicate ") + what + " variant");
                }
            }
        }
    };
    std::vector<std::vector<int>> per_layer(static_cast<std::size_t>(layers));
    for (int L = 0; L < layers; ++L) {
        std::vector<int> vs = b_variants ? b_variants(L) : std::vector<int>{0};
        check_variants(vs, "B");
        per_layer[static_cast<std::size_t>(L)] = std::move(vs);
    }
    check_variants(drafter_b_variants, "D_B");
    std::vector<std::vector<int>> ab_per_layer(static_cast<std::size_t>(layers));
    if (ab_variants) {
        for (int L = 0; L < layers; ++L) {
            std::vector<int> vs = ab_variants(L);
            check_variants(vs, "AB", /*min_v=*/1);
            ab_per_layer[static_cast<std::size_t>(L)] = std::move(vs);
        }
    }
    check_variants(unified_variants, "U", /*min_v=*/1, /*max_v=*/kMaxUnifiedFastVariants);

    std::vector<SegmentId> order;
    for (int L = 0; L < layers; ++L) {
        order.push_back({.kind = SegmentId::Kind::A, .layer = L});
        const auto& vs = per_layer[static_cast<std::size_t>(L)];
        if (std::find(vs.begin(), vs.end(), 0) != vs.end()) {
            order.push_back({.kind = SegmentId::Kind::B, .layer = L, .variant = 0});
        }
    }
    order.push_back({.kind = SegmentId::Kind::H, .layer = layers, .variant = 0});
    for (int L = 0; L < layers; ++L) {
        for (const int v : per_layer[static_cast<std::size_t>(L)]) {
            if (v > 0) {
                order.push_back({.kind = SegmentId::Kind::B, .layer = L, .variant = v});
            }
        }
    }
    if (h_variants > 1) {
        order.push_back({.kind = SegmentId::Kind::H, .layer = layers, .variant = 1});
    }
    if (ab_variants) {
        for (int L = 0; L < layers; ++L) {
            for (const int v : ab_per_layer[static_cast<std::size_t>(L)]) {
                order.push_back({.kind = SegmentId::Kind::AB, .layer = L, .variant = v});
            }
        }
    }
    for (const int fv : unified_variants) {
        order.push_back({.kind = SegmentId::Kind::U, .layer = layers, .variant = unified_variant(fv, 0)});
        if (h_variants > 1) {
            order.push_back({.kind = SegmentId::Kind::U, .layer = layers, .variant = unified_variant(fv, 1)});
        }
    }
    if (!drafter_b_variants.empty()) {
        order.push_back({.kind = SegmentId::Kind::D_A, .layer = layers});
        for (const int v : drafter_b_variants) {
            order.push_back({.kind = SegmentId::Kind::D_B, .layer = layers, .variant = v});
        }
        order.push_back({.kind = SegmentId::Kind::D_H, .layer = layers});
        if (drafter_fill) {
            order.push_back({.kind = SegmentId::Kind::D_F, .layer = layers});
        }
    }
    return order;
}

std::vector<SegmentId> capture_order(
    int layers,
    const std::function<std::vector<int>(int layer)>& b_variants,
    const std::vector<int>& drafter_b_variants,
    bool drafter_fill,
    int h_variants,
    const std::function<std::vector<int>(int layer)>& ab_variants,
    bool unified) {
    return capture_order(
        layers,
        b_variants,
        drafter_b_variants,
        drafter_fill,
        h_variants,
        ab_variants,
        unified ? std::vector<int>{1} : std::vector<int>{});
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
    const std::vector<ttnn::MeshTraceId> all = std::exchange(captured_ids_, {});
    a_ids_.clear();
    b_ids_.clear();
    h_ids_ = {};
    ab_ids_.clear();
    u_ids_ = {};
    drafter_a_.reset();
    drafter_b_.clear();
    drafter_h_.reset();
    drafter_f_.reset();
    stats_.bytes.clear();
    stats_.total_bytes = 0;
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
}

void Traces::capture(
    const std::function<void(SegmentId)>& run,
    const std::function<std::vector<int>(int layer)>& b_variants,
    const std::vector<int>& drafter_b_variants,
    bool drafter_fill,
    int h_variants,
    const std::function<std::vector<int>(int layer)>& ab_variants,
    const std::vector<int>& unified_variants) {
    namespace trace = ttnn::operations::trace;
    const std::vector<SegmentId> order =
        capture_order(layers_, b_variants, drafter_b_variants, drafter_fill, h_variants, ab_variants, unified_variants);
    release_all();
    stats_ = TraceStats{.bytes = {}, .total_bytes = 0, .region_bytes = trace_region_bytes(device_)};
    captured_ids_.reserve(order.size());
    a_ids_.assign(static_cast<std::size_t>(layers_), std::nullopt);
    b_ids_.assign(static_cast<std::size_t>(layers_), {});
    ab_ids_.assign(static_cast<std::size_t>(layers_), {});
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
                try {
                    (void)restore_if_overflow(device_, before, allocated_before);
                } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): rethrown below
                }
            }
            keep(id, trace_id);
            release_all();
            throw;
        }
        try {
            trace::end_trace_capture(&device_, trace_id, kCq0);
        } catch (const std::exception& e) {
            const std::optional<std::size_t> total = restore_if_overflow(device_, before, allocated_before);
            keep(id, trace_id);
            release_all();
            if (!total) {
                throw;  // not the region: tt-metal's own error
            }
            throw std::runtime_error(std::format(
                "LayerStack: the trace of segment {} ({} B) does not fit the trace region of {} B ({} B in use by the "
                "captures before it); raise device.trace_region_mib ({})",
                name(id),
                *total - before,
                stats_.region_bytes,
                allocated_before,
                e.what()));
        }
        keep(id, trace_id);
        stats_.add(id, device_.get_trace_buffers_size() - before);
    }
}

void Traces::capture(
    const std::function<void(SegmentId)>& run,
    const std::function<std::vector<int>(int layer)>& b_variants,
    const std::vector<int>& drafter_b_variants,
    bool drafter_fill,
    int h_variants,
    const std::function<std::vector<int>(int layer)>& ab_variants,
    bool unified) {
    capture(
        run,
        b_variants,
        drafter_b_variants,
        drafter_fill,
        h_variants,
        ab_variants,
        unified ? std::vector<int>{1} : std::vector<int>{});
}

void Traces::keep(SegmentId id, ttnn::MeshTraceId trace_id) {
    captured_ids_.push_back(trace_id);
    switch (id.kind) {
        case SegmentId::Kind::A: a_ids_.at(static_cast<std::size_t>(id.layer)) = trace_id; return;
        case SegmentId::Kind::B: {
            auto& slots = b_ids_.at(static_cast<std::size_t>(id.layer));
            const auto v = static_cast<std::size_t>(id.variant);
            if (v >= slots.size()) {
                slots.resize(v + 1, std::nullopt);
            }
            slots[v] = trace_id;
            return;
        }
        case SegmentId::Kind::H: h_ids_.at(static_cast<std::size_t>(id.variant)) = trace_id; return;
        case SegmentId::Kind::AB: {
            auto& slots = ab_ids_.at(static_cast<std::size_t>(id.layer));
            const auto v = static_cast<std::size_t>(id.variant);
            if (v >= slots.size()) {
                slots.resize(v + 1, std::nullopt);
            }
            slots[v] = trace_id;
            return;
        }
        case SegmentId::Kind::U: u_ids_.at(static_cast<std::size_t>(id.variant)) = trace_id; return;
        case SegmentId::Kind::D_A: drafter_a_ = trace_id; return;
        case SegmentId::Kind::D_B: {
            const auto v = static_cast<std::size_t>(id.variant);
            if (v >= drafter_b_.size()) {
                drafter_b_.resize(v + 1, std::nullopt);
            }
            drafter_b_[v] = trace_id;
            return;
        }
        case SegmentId::Kind::D_H: drafter_h_ = trace_id; return;
        case SegmentId::Kind::D_F: drafter_f_ = trace_id; return;
    }
}

std::optional<ttnn::MeshTraceId> Traces::lookup(SegmentId id) const {
    switch (id.kind) {
        case SegmentId::Kind::A:
            if (id.variant == 0 && id.layer >= 0 && static_cast<std::size_t>(id.layer) < a_ids_.size()) {
                return a_ids_[static_cast<std::size_t>(id.layer)];
            }
            return std::nullopt;
        case SegmentId::Kind::B:
            if (id.layer >= 0 && static_cast<std::size_t>(id.layer) < b_ids_.size() && id.variant >= 0) {
                const auto& slots = b_ids_[static_cast<std::size_t>(id.layer)];
                if (static_cast<std::size_t>(id.variant) < slots.size()) {
                    return slots[static_cast<std::size_t>(id.variant)];
                }
            }
            return std::nullopt;
        case SegmentId::Kind::H:
            if (id.layer == layers_ && id.variant >= 0 && static_cast<std::size_t>(id.variant) < h_ids_.size()) {
                return h_ids_[static_cast<std::size_t>(id.variant)];
            }
            return std::nullopt;
        case SegmentId::Kind::AB:
            if (id.layer >= 0 && static_cast<std::size_t>(id.layer) < ab_ids_.size() && id.variant >= 1) {
                const auto& slots = ab_ids_[static_cast<std::size_t>(id.layer)];
                if (static_cast<std::size_t>(id.variant) < slots.size()) {
                    return slots[static_cast<std::size_t>(id.variant)];
                }
            }
            return std::nullopt;
        case SegmentId::Kind::U:
            if (id.layer == layers_ && id.variant >= 0 && static_cast<std::size_t>(id.variant) < u_ids_.size()) {
                return u_ids_[static_cast<std::size_t>(id.variant)];
            }
            return std::nullopt;
        case SegmentId::Kind::D_A: return id.variant == 0 ? drafter_a_ : std::nullopt;
        case SegmentId::Kind::D_B:
            if (id.variant >= 0 && static_cast<std::size_t>(id.variant) < drafter_b_.size()) {
                return drafter_b_[static_cast<std::size_t>(id.variant)];
            }
            return std::nullopt;
        case SegmentId::Kind::D_H: return id.variant == 0 ? drafter_h_ : std::nullopt;
        case SegmentId::Kind::D_F: return id.variant == 0 ? drafter_f_ : std::nullopt;
    }
    return std::nullopt;
}

bool Traces::has(SegmentId id) const { return lookup(id).has_value(); }

ttnn::MeshTraceId Traces::id(SegmentId id) const {
    if (const auto found = lookup(id)) {
        return *found;
    }
    throw std::out_of_range("Traces: " + name(id) + " not captured");
}

void Traces::replay(SegmentId id) {
    ttnn::operations::trace::execute_trace(&device_, this->id(id), kCq0, /*blocking=*/false);
}

}  // namespace ttiom::dense
