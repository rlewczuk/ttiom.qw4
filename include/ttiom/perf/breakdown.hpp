// SPDX-License-Identifier: Apache-2.0

// The engine's per-component host timers (docs/PERF.md § Breakdown): exclusive steady_clock scopes on the Step
// Thread summed per component, the steps' transfer and replay counts, under perf.sync_segments each step's
// per-segment device times, and under perf.layer_events each step's Step Thread events per layer. Step Thread only.
// Modules take a Breakdown*; null means no timing and no counting.

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace ttiom::perf {

enum class Part : std::uint8_t {
    device_a,
    device_b,
    device_h,
    dispatch,
    cold,
    promotion,
    engram,
    sync,
    routing,
    sampling,
    drafter,
    verify
};
inline constexpr std::size_t kParts = 12;
// The `final` event's field names, by Part; other_ms (the remainder) is the engine's.
inline constexpr std::array<std::string_view, kParts> kPartNames{
    "device_a_ms",
    "device_b_ms",
    "device_h_ms",
    "dispatch_ms",
    "cold_ms",
    "promotion_ms",
    "engram_ms",
    "sync_ms",
    "routing_ms",
    "sampling_ms",
    "drafter_ms",
    "verify_ms"};

constexpr std::uint32_t part_bit(Part p) { return std::uint32_t{1} << static_cast<unsigned>(p); }
inline constexpr std::uint32_t kAllParts = ~std::uint32_t{0};

// The classes of host → device writes (docs/architecture.md § 3.5), counted beside the total for the perf_writes diag.
enum class Write : std::uint8_t { p, l2, l3, e0, e };
inline constexpr std::size_t kWrites = 5;
inline constexpr std::array<std::string_view, kWrites> kWriteNames{"p", "l2", "l3", "e0", "e"};

// Head bounded-sampling fallback reasons (015-QW4-PERF/HEAD).
enum class HeadFallback : std::uint8_t { unbounded, mask, penalty, non_finite, no_hint };
inline constexpr std::size_t kHeadFallbacks = 5;
inline constexpr std::array<std::string_view, kHeadFallbacks> kHeadFallbackNames{
    "unbounded", "mask", "penalty", "non_finite", "no_hint"};

// Sub-terms of engram, sync and routing, timed exclusively alongside Part for the perf_subterms diag.
enum class SubPart : std::uint8_t {
    engram_hash,
    engram_issue,
    engram_wait,
    sync_p_compute,
    sync_p_write,
    sync_e0,
    sync_e,
    sync_l2,
    sync_l3,
    sync_head_read,
    sync_l1_read,
    routing_pick,
    routing_split,
    routing_observe,
    routing_count,
    routing_tick,
    routing_trace
};
inline constexpr std::size_t kSubParts = 17;
inline constexpr std::array<std::string_view, kSubParts> kSubPartNames{
    "engram_hash_ms",
    "engram_issue_ms",
    "engram_wait_ms",
    "sync_p_compute_ms",
    "sync_p_write_ms",
    "sync_e0_ms",
    "sync_e_ms",
    "sync_l2_ms",
    "sync_l3_ms",
    "sync_head_read_ms",
    "sync_l1_read_ms",
    "routing_pick_ms",
    "routing_split_ms",
    "routing_observe_ms",
    "routing_count_ms",
    "routing_tick_ms",
    "routing_trace_ms"};

// Demand latencies in ms, log-spaced bins; summable, like Totals' other fields. Bin 0 holds values below kMinMs
// (NaN and negatives too), the last bin those at or above kMaxMs, bin i in between [kMinMs·2^((i−1)/32),
// kMinMs·2^(i/32)). p50 reports the bin's geometric midpoint: within 2^(1/64) (±1.1 %) of the true median.
struct LatencyHistogram {
    static constexpr int kPerOctave = 32;                       // bin width 2^(1/32), ≈ 2.2 %
    static constexpr double kMinMs = 1.0 / 16, kMaxMs = 65536;  // 20 octaves
    static constexpr int kInner = 20 * kPerOctave;              // bins 1 .. kInner
    std::array<std::uint64_t, kInner + 2> bins{};               // [0]: < kMinMs; [last]: ≥ kMaxMs

    void add(double ms) {
        std::size_t i = 0;
        if (!(ms >= kMinMs)) {
            i = 0;
        } else if (ms >= kMaxMs) {
            i = kInner + 1;
        } else {
            const double k = std::floor(kPerOctave * std::log2(ms / kMinMs));
            i = 1 + static_cast<std::size_t>(std::clamp(k, 0.0, static_cast<double>(kInner - 1)));
        }
        ++bins[i];
    }
    std::uint64_t count() const {
        std::uint64_t n = 0;
        for (const std::uint64_t b : bins) {
            n += b;
        }
        return n;
    }
    // The geometric midpoint of the bin holding sample ⌈n/2⌉ (1-based); the end bins give their bounds.
    std::optional<double> p50() const {
        const std::uint64_t n = count();
        if (n == 0) {
            return std::nullopt;
        }
        const std::uint64_t rank = (n + 1) / 2;
        std::uint64_t seen = 0;
        std::size_t i = 0;
        for (; i < bins.size(); ++i) {
            seen += bins[i];
            if (seen >= rank) {
                break;
            }
        }
        if (i == 0) {
            return kMinMs;
        }
        if (i == bins.size() - 1) {
            return kMaxMs;
        }
        return kMinMs * std::exp2((static_cast<double>(i) - 0.5) / kPerOctave);
    }
};

inline LatencyHistogram operator+(const LatencyHistogram& a, const LatencyHistogram& b) {
    LatencyHistogram s;
    for (std::size_t i = 0; i < s.bins.size(); ++i) {
        s.bins[i] = a.bins[i] + b.bins[i];
    }
    return s;
}

inline LatencyHistogram operator-(const LatencyHistogram& a, const LatencyHistogram& b) {
    LatencyHistogram d;
    for (std::size_t i = 0; i < d.bins.size(); ++i) {
        d.bins[i] = a.bins[i] - b.bins[i];
    }
    return d;
}

// Per-step Engram wait latencies in ms, microsecond-resolution log-spaced bins from 1/1024 ms (~0.98 us) to 1024 ms
// (20 octaves, 32 bins/octave, +/-1.1%); summable across steps and phases.
struct EngramWaitHistogram {
    static constexpr int kPerOctave = 32;                        // bin width 2^(1/32), ≈ 2.2 %
    static constexpr double kMinMs = 1.0 / 1024, kMaxMs = 1024;  // 20 octaves (~0.98 us .. 1.024 s)
    static constexpr int kInner = 20 * kPerOctave;               // bins 1 .. kInner
    std::array<std::uint64_t, kInner + 2> bins{};                // [0]: < kMinMs; [last]: ≥ kMaxMs

    void add(double ms) {
        std::size_t i = 0;
        if (!(ms >= kMinMs)) {
            i = 0;
        } else if (ms >= kMaxMs) {
            i = kInner + 1;
        } else {
            const double k = std::floor(kPerOctave * std::log2(ms / kMinMs));
            i = 1 + static_cast<std::size_t>(std::clamp(k, 0.0, static_cast<double>(kInner - 1)));
        }
        ++bins[i];
    }
    std::uint64_t count() const {
        std::uint64_t n = 0;
        for (const std::uint64_t b : bins) {
            n += b;
        }
        return n;
    }
    std::optional<double> percentile(double q) const {
        const std::uint64_t n = count();
        if (n == 0) {
            return std::nullopt;
        }
        const auto raw_rank = static_cast<std::uint64_t>(std::ceil(static_cast<double>(n) * q));
        const std::uint64_t rank = std::clamp<std::uint64_t>(raw_rank, 1, n);
        std::uint64_t seen = 0;
        std::size_t i = 0;
        for (; i < bins.size(); ++i) {
            seen += bins[i];
            if (seen >= rank) {
                break;
            }
        }
        if (i == 0) {
            return kMinMs;
        }
        if (i == bins.size() - 1) {
            return kMaxMs;
        }
        return kMinMs * std::exp2((static_cast<double>(i) - 0.5) / kPerOctave);
    }
    std::optional<double> p50() const { return percentile(0.50); }
    std::optional<double> p99() const { return percentile(0.99); }
};

inline EngramWaitHistogram operator+(const EngramWaitHistogram& a, const EngramWaitHistogram& b) {
    EngramWaitHistogram s;
    for (std::size_t i = 0; i < s.bins.size(); ++i) {
        s.bins[i] = a.bins[i] + b.bins[i];
    }
    return s;
}

inline EngramWaitHistogram operator-(const EngramWaitHistogram& a, const EngramWaitHistogram& b) {
    EngramWaitHistogram d;
    for (std::size_t i = 0; i < d.bins.size(); ++i) {
        d.bins[i] = a.bins[i] - b.bins[i];
    }
    return d;
}

// Totals since construction; the engine takes deltas around each phase.
struct Totals {
    std::array<double, kParts> ms{};         // by Part
    std::array<double, kSubParts> sub_ms{};  // by SubPart (subdivisions of engram, sync, routing)
    std::uint64_t steps = 0;                 // LayerStack::run calls (prefill chunks, decode and score windows)
    std::uint64_t writes = 0;                // host → device writes
    std::uint64_t write_bytes = 0;           // host → device write bytes
    std::array<std::uint64_t, kWrites> class_writes{};  // the same, by Write
    std::uint64_t readbacks = 0;                        // blocking device → host reads
    std::uint64_t readback_bytes = 0;                   // blocking device → host read bytes
    std::uint64_t replays = 0;                          // trace replays
    // Expert Cache residency at MoeStep::begin, per step.
    std::uint64_t resident_layers_sum = 0;  // Σ over steps of layers with all experts resident
    std::uint64_t residency_steps = 0;      // steps that reported residency
    std::uint64_t resident_layers_min = 0;  // min over steps (valid when residency_steps > 0)
    std::uint64_t resident_experts = 0;     // resident experts at the last step
    // Fast-path Layer eligibility at MoeStep::begin, per step.
    std::uint64_t fast_layers_sum = 0;  // Σ over steps of eligible Fast-path Layers
    std::uint64_t fast_steps = 0;       // steps that reported fast_layers
    std::uint64_t fast_layers_min = 0;  // min over steps (valid when fast_steps > 0)
    // MOE's miss path. stall_ms lies within cold_ms, so it is not in ms[] nor in sum_ms().
    double stall_ms = 0;                   // Σ per layer: the Cold wait past the job's resident work
    std::uint64_t demand_reads = 0;        // demand reads of leased Host Cache slots
    std::uint64_t demand_bytes = 0;        // their bytes
    double demand_queue_ms = 0;            // Σ their reader::ReadResult::queue_ms
    double demand_read_ms = 0;             // Σ their read_ms
    LatencyHistogram demand_ms;            // their latencies, queue_ms + read_ms each
    LatencyHistogram demand_ms_uploading;  // the same, of the reads submitted during an upload (SHARED-LINK)
    EngramWaitHistogram engram_wait_ms;    // per-step engram_wait latencies (us resolution, p50/p99)
    // Steps of at most decode_rows rows: Σ per layer the distinct Offline Experts' records, in whole 4 KiB pages.
    std::uint64_t demand_offline_bytes = 0;
    // Chunk steps' stream (PREFILL-STREAM, docs/architecture.md § 10.7); its reads are in demand_* too.
    std::uint64_t stream_reads = 0;  // stream reads
    std::uint64_t stream_bytes = 0;  // their bytes
    std::uint64_t stream_offline_bytes =
        0;                           // the distinct Offline Experts' records the chunk steps streamed (4 KiB pages)
    std::uint64_t stream_joins = 0;  // loading Host experts a chunk step joined
    double stream_stall_ms = 0;      // Σ per layer: every Cold worker idle with units left (JobTimes::starved)
    double stream_span_ms = 0;       // Σ per layer: first stream read sent → last one landed
    // Head bounded-sampling counters (015-QW4-PERF/HEAD).
    std::uint64_t head_bounded_rows = 0;
    std::array<std::uint64_t, kHeadFallbacks> head_fallback_rows{};
    std::uint64_t head_logits_passes = 0;

    double& operator[](Part p) { return ms[static_cast<std::size_t>(p)]; }
    double operator[](Part p) const { return ms[static_cast<std::size_t>(p)]; }
    double& operator[](SubPart p) { return sub_ms[static_cast<std::size_t>(p)]; }
    double operator[](SubPart p) const { return sub_ms[static_cast<std::size_t>(p)]; }
    double sum_ms() const {
        double s = 0;
        for (const double v : ms) {
            s += v;
        }
        return s;
    }
};

// Step delta a - b. resident_layers_min is exact only for single-step deltas (residency_steps <= 1);
// multi-step ranges must be combined via operator+.
inline Totals operator-(const Totals& a, const Totals& b) {
    Totals d;
    for (std::size_t i = 0; i < kParts; ++i) {
        d.ms[i] = a.ms[i] - b.ms[i];
    }
    for (std::size_t i = 0; i < kSubParts; ++i) {
        d.sub_ms[i] = a.sub_ms[i] - b.sub_ms[i];
    }
    d.steps = a.steps - b.steps;
    d.writes = a.writes - b.writes;
    d.write_bytes = a.write_bytes - b.write_bytes;
    for (std::size_t i = 0; i < kWrites; ++i) {
        d.class_writes[i] = a.class_writes[i] - b.class_writes[i];
    }
    d.readbacks = a.readbacks - b.readbacks;
    d.readback_bytes = a.readback_bytes - b.readback_bytes;
    d.replays = a.replays - b.replays;
    d.resident_layers_sum = a.resident_layers_sum - b.resident_layers_sum;
    d.residency_steps = a.residency_steps - b.residency_steps;
    if (d.residency_steps == 1) {
        d.resident_layers_min = d.resident_layers_sum;
    } else if (d.residency_steps > 1) {
        d.resident_layers_min = a.resident_layers_min;
    } else {
        d.resident_layers_min = 0;
    }
    d.resident_experts = d.residency_steps > 0 ? a.resident_experts : 0;
    d.fast_layers_sum = a.fast_layers_sum - b.fast_layers_sum;
    d.fast_steps = a.fast_steps - b.fast_steps;
    if (d.fast_steps == 1) {
        d.fast_layers_min = d.fast_layers_sum;
    } else if (d.fast_steps > 1) {
        d.fast_layers_min = a.fast_layers_min;
    } else {
        d.fast_layers_min = 0;
    }
    d.stall_ms = a.stall_ms - b.stall_ms;
    d.demand_reads = a.demand_reads - b.demand_reads;
    d.demand_bytes = a.demand_bytes - b.demand_bytes;
    d.demand_queue_ms = a.demand_queue_ms - b.demand_queue_ms;
    d.demand_read_ms = a.demand_read_ms - b.demand_read_ms;
    d.demand_ms = a.demand_ms - b.demand_ms;
    d.demand_ms_uploading = a.demand_ms_uploading - b.demand_ms_uploading;
    d.engram_wait_ms = a.engram_wait_ms - b.engram_wait_ms;
    d.demand_offline_bytes = a.demand_offline_bytes - b.demand_offline_bytes;
    d.stream_reads = a.stream_reads - b.stream_reads;
    d.stream_bytes = a.stream_bytes - b.stream_bytes;
    d.stream_offline_bytes = a.stream_offline_bytes - b.stream_offline_bytes;
    d.stream_joins = a.stream_joins - b.stream_joins;
    d.stream_stall_ms = a.stream_stall_ms - b.stream_stall_ms;
    d.stream_span_ms = a.stream_span_ms - b.stream_span_ms;
    d.head_bounded_rows = a.head_bounded_rows - b.head_bounded_rows;
    for (std::size_t i = 0; i < kHeadFallbacks; ++i) {
        d.head_fallback_rows[i] = a.head_fallback_rows[i] - b.head_fallback_rows[i];
    }
    d.head_logits_passes = a.head_logits_passes - b.head_logits_passes;
    return d;
}

inline Totals operator+(const Totals& a, const Totals& b) {
    Totals s;
    for (std::size_t i = 0; i < kParts; ++i) {
        s.ms[i] = a.ms[i] + b.ms[i];
    }
    for (std::size_t i = 0; i < kSubParts; ++i) {
        s.sub_ms[i] = a.sub_ms[i] + b.sub_ms[i];
    }
    s.steps = a.steps + b.steps;
    s.writes = a.writes + b.writes;
    s.write_bytes = a.write_bytes + b.write_bytes;
    for (std::size_t i = 0; i < kWrites; ++i) {
        s.class_writes[i] = a.class_writes[i] + b.class_writes[i];
    }
    s.readbacks = a.readbacks + b.readbacks;
    s.readback_bytes = a.readback_bytes + b.readback_bytes;
    s.replays = a.replays + b.replays;
    s.resident_layers_sum = a.resident_layers_sum + b.resident_layers_sum;
    s.residency_steps = a.residency_steps + b.residency_steps;
    if (a.residency_steps > 0 && b.residency_steps > 0) {
        s.resident_layers_min = std::min(a.resident_layers_min, b.resident_layers_min);
    } else if (a.residency_steps > 0) {
        s.resident_layers_min = a.resident_layers_min;
    } else if (b.residency_steps > 0) {
        s.resident_layers_min = b.resident_layers_min;
    } else {
        s.resident_layers_min = 0;
    }
    s.resident_experts = b.residency_steps > 0 ? b.resident_experts : a.resident_experts;
    s.fast_layers_sum = a.fast_layers_sum + b.fast_layers_sum;
    s.fast_steps = a.fast_steps + b.fast_steps;
    if (a.fast_steps > 0 && b.fast_steps > 0) {
        s.fast_layers_min = std::min(a.fast_layers_min, b.fast_layers_min);
    } else if (a.fast_steps > 0) {
        s.fast_layers_min = a.fast_layers_min;
    } else if (b.fast_steps > 0) {
        s.fast_layers_min = b.fast_layers_min;
    } else {
        s.fast_layers_min = 0;
    }
    s.stall_ms = a.stall_ms + b.stall_ms;
    s.demand_reads = a.demand_reads + b.demand_reads;
    s.demand_bytes = a.demand_bytes + b.demand_bytes;
    s.demand_queue_ms = a.demand_queue_ms + b.demand_queue_ms;
    s.demand_read_ms = a.demand_read_ms + b.demand_read_ms;
    s.demand_ms = a.demand_ms + b.demand_ms;
    s.demand_ms_uploading = a.demand_ms_uploading + b.demand_ms_uploading;
    s.engram_wait_ms = a.engram_wait_ms + b.engram_wait_ms;
    s.demand_offline_bytes = a.demand_offline_bytes + b.demand_offline_bytes;
    s.stream_reads = a.stream_reads + b.stream_reads;
    s.stream_bytes = a.stream_bytes + b.stream_bytes;
    s.stream_offline_bytes = a.stream_offline_bytes + b.stream_offline_bytes;
    s.stream_joins = a.stream_joins + b.stream_joins;
    s.stream_stall_ms = a.stream_stall_ms + b.stream_stall_ms;
    s.stream_span_ms = a.stream_span_ms + b.stream_span_ms;
    s.head_bounded_rows = a.head_bounded_rows + b.head_bounded_rows;
    for (std::size_t i = 0; i < kHeadFallbacks; ++i) {
        s.head_fallback_rows[i] = a.head_fallback_rows[i] + b.head_fallback_rows[i];
    }
    s.head_logits_passes = a.head_logits_passes + b.head_logits_passes;
    return s;
}

// The Step Thread's events in a layer (docs/PERF.md § Overlap gap), perf.layer_events only. pool_first_task and
// pool_done are the pool's clock reads.
enum class Event : std::uint8_t {
    picks,            // the router's picks are on the host
    split,            // MOE's Hot/Cold split
    pool_start,       // the Cold job's start call
    l2_written,       // the Hot pick tables (L2)
    b_enqueued,       // B_L's replay or dispatch returned
    wait_entered,     // MOE waits for the Cold job
    pool_first_task,  // the Cold job's first task was claimed
    pool_done,        // its last task ended
    wait_returned,    // the wait returned
    l3_written,       // the Cold sum (L3)
    a_next_enqueued   // A_{L+1}'s (or H's) replay or dispatch returned
};
inline constexpr std::size_t kEvents = 11;
inline constexpr std::array<std::string_view, kEvents> kEventNames{
    "picks",
    "split",
    "pool_start",
    "l2_written",
    "b_enqueued",
    "wait_entered",
    "pool_first_task",
    "pool_done",
    "wait_returned",
    "l3_written",
    "a_next_enqueued"};

// One step's record, made by step() under perf.sync_segments or perf.layer_events, with one entry per layer of
// the Model (Options::layers).
struct SegmentTimes {
    explicit SegmentTimes(int layers) : a_ms(not_run(layers)), b_ms(not_run(layers)), events(no_events(layers)) {}

    // perf.sync_segments: device ms per segment (enqueue start to the end of its Finish). A_L holds layer L−1's
    // combine at its head; H the last combine and the head. NaN: the segment did not run in the step (a layer-skip
    // chunk's segments past its source's A).
    std::vector<double> a_ms, b_ms;
    double h_ms = std::numeric_limits<double>::quiet_NaN();
    // perf.layer_events: per layer and Event, ms after the layer's L1 readback returned; NaN: not reached.
    std::vector<std::array<float, kEvents>> events;

    static std::vector<double> not_run(int layers) {
        return std::vector<double>(static_cast<std::size_t>(layers), std::numeric_limits<double>::quiet_NaN());
    }
    static std::vector<std::array<float, kEvents>> no_events(int layers) {
        std::array<float, kEvents> none{};
        none.fill(std::numeric_limits<float>::quiet_NaN());
        return std::vector<std::array<float, kEvents>>(static_cast<std::size_t>(layers), none);
    }
};

class Breakdown {
public:
    using Clock = std::chrono::steady_clock;
    using Now = Clock::time_point (*)();
    struct Options {
        bool timed = true;           // perf.breakdown; false: scopes and add() charge nothing, counts still count
        bool sync_segments = false;  // perf.sync_segments
        bool layer_events = false;   // perf.layer_events
        int layers = 0;              // the Model's layer count; required (≥ 1) under sync_segments or layer_events
        Now now = &Clock::now;       // a test's fake clock
    };

    Breakdown() : Breakdown(Options{}) {}
    explicit Breakdown(Options options) : options_(options) {
        if ((options_.sync_segments || options_.layer_events) && options_.layers < 1) {
            throw std::invalid_argument("Breakdown: sync_segments and layer_events need Options::layers >= 1");
        }
        landed_.resize(options_.layer_events ? static_cast<std::size_t>(options_.layers) : 0);
    }
    Breakdown(const Breakdown&) = delete;
    Breakdown& operator=(const Breakdown&) = delete;

    bool timed() const { return options_.timed; }
    bool sync_segments() const { return options_.sync_segments; }
    bool layer_events() const { return options_.layer_events; }
    Clock::time_point now() const { return options_.now(); }
    const Totals& totals() const { return totals_; }

    // A step starts: steps + 1, and under sync_segments or layer_events a new SegmentTimes for it.
    void step() {
        ++totals_.steps;
        if (options_.sync_segments || options_.layer_events) {
            segments_.emplace_back(options_.layers);
        }
    }
    // layer_events only (else no-ops): layer L's L1 readback returned, the origin of its events; an event of L.
    void landed(int layer) {
        if (options_.layer_events) {
            landed_.at(static_cast<std::size_t>(layer)) = now();
        }
    }
    void mark(int layer, Event e) {
        if (options_.layer_events) {
            mark(layer, e, now());
        }
    }
    void mark(int layer, Event e, Clock::time_point t) {
        if (options_.layer_events && !segments_.empty()) {
            const auto l = static_cast<std::size_t>(layer);
            segments_.back().events.at(l)[static_cast<std::size_t>(e)] =
                std::chrono::duration<float, std::milli>(t - landed_.at(l)).count();
        }
    }
    void writes(Write w, std::uint64_t n, std::uint64_t bytes = 0) {
        totals_.writes += n;
        totals_.write_bytes += bytes;
        totals_.class_writes[static_cast<std::size_t>(w)] += n;
    }
    void readback(std::uint64_t bytes = 0) {
        ++totals_.readbacks;
        totals_.readback_bytes += bytes;
    }
    void replay() { ++totals_.replays; }
    void residency(std::uint64_t full_layers, std::uint64_t total_experts) {
        totals_.resident_layers_sum += full_layers;
        totals_.resident_layers_min =
            totals_.residency_steps == 0 ? full_layers : std::min(totals_.resident_layers_min, full_layers);
        ++totals_.residency_steps;
        totals_.resident_experts = total_experts;
    }
    void fast_layers(std::uint64_t eligible_layers) {
        totals_.fast_layers_sum += eligible_layers;
        totals_.fast_layers_min =
            totals_.fast_steps == 0 ? eligible_layers : std::min(totals_.fast_layers_min, eligible_layers);
        ++totals_.fast_steps;
    }
    // MOE's counts, timed or not (they are counts, not scopes).
    void stall(double ms) { totals_.stall_ms += ms; }
    // during_upload: reader::ReadResult::during_upload.
    void demand_read(std::uint64_t bytes, double queue_ms, double read_ms, bool during_upload = false) {
        ++totals_.demand_reads;
        totals_.demand_bytes += bytes;
        totals_.demand_queue_ms += queue_ms;
        totals_.demand_read_ms += read_ms;
        totals_.demand_ms.add(queue_ms + read_ms);
        if (during_upload) {
            totals_.demand_ms_uploading.add(queue_ms + read_ms);
        }
    }
    // One layer's distinct Offline Experts of a step of at most decode_rows rows, in whole pages.
    void demand_offline(std::uint64_t bytes) { totals_.demand_offline_bytes += bytes; }
    // One chunk-step layer's stream.
    struct StreamLayer {
        std::uint64_t reads = 0, bytes = 0, offline_bytes = 0, joins = 0;
        double stall_ms = 0, span_ms = 0;
    };
    void stream(const StreamLayer& s) {
        totals_.stream_reads += s.reads;
        totals_.stream_bytes += s.bytes;
        totals_.stream_offline_bytes += s.offline_bytes;
        totals_.stream_joins += s.joins;
        totals_.stream_stall_ms += s.stall_ms;
        totals_.stream_span_ms += s.span_ms;
    }
    void head_bounded(std::uint64_t n = 1) { totals_.head_bounded_rows += n; }
    void head_fallback(HeadFallback r, std::uint64_t n = 1) {
        totals_.head_fallback_rows[static_cast<std::size_t>(r)] += n;
    }
    void head_logits_pass(std::uint64_t n = 1) { totals_.head_logits_passes += n; }
    // An interval timed outside a scope (the engine's score rows): charged as is when timed.
    void add(Part p, double ms) {
        if (options_.timed) {
            totals_[p] += ms;
        }
    }
    // The current step's; sync_segments only, after step().
    SegmentTimes& segments() {
        if (segments_.empty()) {
            throw std::logic_error("Breakdown::segments: no step under sync_segments");
        }
        return segments_.back();
    }
    std::vector<SegmentTimes> take_segments() { return std::exchange(segments_, {}); }
    // sync_segments: one segment's device ms (kind device_a, device_b or device_h) added to the current step's
    // record, so a Prefill Sweep's W segments of a layer sum (docs/architecture.md § 10.7 Counters).
    void add_segment(Part kind, int layer, double ms) {
        SegmentTimes& t = segments();
        const auto l = static_cast<std::size_t>(layer);
        const auto add = [ms](double& to) { to = std::isnan(to) ? ms : to + ms; };
        switch (kind) {
            case Part::device_a: add(t.a_ms.at(l)); break;
            case Part::device_b: add(t.b_ms.at(l)); break;
            case Part::device_h: add(t.h_ms); break;
            default: throw std::invalid_argument("Breakdown::add_segment: not a device segment part");
        }
    }

    // Charges its interval to `part`, pausing the enclosing scope's part: no interval counts twice. Time outside
    // every scope is charged to nothing (the engine's other_ms). When inside a TopScope whose allow_mask excludes
    // `part`, this scope is absorbed into the enclosing scope.
    class Scope {
    public:
        Scope(Breakdown* b, Part part, std::optional<SubPart> sub = std::nullopt) :
            b_(b != nullptr && b->timed() && (b->allow_mask_ & part_bit(part)) != 0 ? b : nullptr) {
            if (b_ != nullptr) {
                b_->charge(b_->now());
                outer_ = b_->current_;
                outer_sub_ = b_->current_sub_;
                b_->current_ = static_cast<int>(part);
                b_->current_sub_ = sub ? static_cast<int>(*sub) : -1;
                if (sub && *sub == SubPart::engram_wait) {
                    record_engram_wait_ = true;
                    start_engram_wait_ms_ = b_->totals_[SubPart::engram_wait];
                }
            }
        }
        ~Scope() {
            if (b_ != nullptr) {
                b_->charge(b_->now());
                if (record_engram_wait_) {
                    b_->totals_.engram_wait_ms.add(b_->totals_[SubPart::engram_wait] - start_engram_wait_ms_);
                }
                b_->current_ = outer_;
                b_->current_sub_ = outer_sub_;
            }
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        Breakdown* b_;
        int outer_ = -1;
        int outer_sub_ = -1;
        bool record_engram_wait_ = false;
        double start_engram_wait_ms_ = 0.0;
    };

    // Top-level absorbing scope: charges its interval to `part` and absorbs any inner Scope whose part bit is not in
    // `allow_mask` (0 absorbs everything; e.g. Part::verify allows sync and sampling).
    class TopScope {
    public:
        TopScope(Breakdown* b, Part part, std::uint32_t allow_mask = 0) :
            b_(b != nullptr && b->timed() && (b->allow_mask_ & part_bit(part)) != 0 ? b : nullptr) {
            if (b_ != nullptr) {
                b_->charge(b_->now());
                outer_ = b_->current_;
                outer_sub_ = b_->current_sub_;
                outer_allow_ = b_->allow_mask_;
                b_->current_ = static_cast<int>(part);
                b_->current_sub_ = -1;
                b_->allow_mask_ = allow_mask;
            }
        }
        ~TopScope() {
            if (b_ != nullptr) {
                b_->charge(b_->now());
                b_->current_ = outer_;
                b_->current_sub_ = outer_sub_;
                b_->allow_mask_ = outer_allow_;
            }
        }
        TopScope(const TopScope&) = delete;
        TopScope& operator=(const TopScope&) = delete;

    private:
        Breakdown* b_;
        int outer_ = -1;
        int outer_sub_ = -1;
        std::uint32_t outer_allow_ = kAllParts;
    };

private:
    void charge(Clock::time_point t) {
        const double dt = std::chrono::duration<double, std::milli>(t - since_).count();
        if (current_ >= 0) {
            totals_.ms[static_cast<std::size_t>(current_)] += dt;
        }
        if (current_sub_ >= 0) {
            totals_.sub_ms[static_cast<std::size_t>(current_sub_)] += dt;
        }
        since_ = t;
    }

    Options options_;
    Totals totals_;
    int current_ = -1;      // the Part being charged; -1: none
    int current_sub_ = -1;  // the SubPart being charged; -1: none
    std::uint32_t allow_mask_ = kAllParts;
    Clock::time_point since_{};
    std::vector<SegmentTimes> segments_;
    std::vector<Clock::time_point> landed_;  // layer_events: per layer, its L1 readback's time
};

using Scope = Breakdown::Scope;
using TopScope = Breakdown::TopScope;

// The counts for a module's Breakdown*, which may be null.
inline void count_writes(Breakdown* b, Write w, std::uint64_t n, std::uint64_t bytes = 0) {
    if (b != nullptr) {
        b->writes(w, n, bytes);
    }
}
inline void count_readback(Breakdown* b, std::uint64_t bytes = 0) {
    if (b != nullptr) {
        b->readback(bytes);
    }
}
inline void count_replay(Breakdown* b) {
    if (b != nullptr) {
        b->replay();
    }
}
inline void count_residency(Breakdown* b, std::uint64_t full_layers, std::uint64_t total_experts) {
    if (b != nullptr) {
        b->residency(full_layers, total_experts);
    }
}
inline void count_fast_layers(Breakdown* b, std::uint64_t eligible_layers) {
    if (b != nullptr) {
        b->fast_layers(eligible_layers);
    }
}
inline void count_stall(Breakdown* b, double ms) {
    if (b != nullptr) {
        b->stall(ms);
    }
}
inline void count_demand_read(
    Breakdown* b, std::uint64_t bytes, double queue_ms, double read_ms, bool during_upload = false) {
    if (b != nullptr) {
        b->demand_read(bytes, queue_ms, read_ms, during_upload);
    }
}
inline void count_demand_offline(Breakdown* b, std::uint64_t bytes) {
    if (b != nullptr) {
        b->demand_offline(bytes);
    }
}
inline void count_stream(Breakdown* b, const Breakdown::StreamLayer& s) {
    if (b != nullptr) {
        b->stream(s);
    }
}
inline void count_head_bounded(Breakdown* b, std::uint64_t n = 1) {
    if (b != nullptr) {
        b->head_bounded(n);
    }
}
inline void count_head_fallback(Breakdown* b, HeadFallback r, std::uint64_t n = 1) {
    if (b != nullptr) {
        b->head_fallback(r, n);
    }
}
inline void count_head_logits_pass(Breakdown* b, std::uint64_t n = 1) {
    if (b != nullptr) {
        b->head_logits_pass(n);
    }
}
inline void landed(Breakdown* b, int layer) {
    if (b != nullptr) {
        b->landed(layer);
    }
}
inline void mark(Breakdown* b, int layer, Event e) {
    if (b != nullptr) {
        b->mark(layer, e);
    }
}
inline void mark(Breakdown* b, int layer, Event e, Breakdown::Clock::time_point t) {
    if (b != nullptr) {
        b->mark(layer, e, t);
    }
}

}  // namespace ttiom::perf
