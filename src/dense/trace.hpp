// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/operations/trace.hpp>

namespace ttiom::dense {

// One Traced Segment of the 32-row step (docs/architecture.md § 6.1): A_L and B_L per layer, then H, plus the
// fused Fast-path captures AB_L (layer L, variant >= 1; AB_L for v=1, AB_Lv<v> for v>1), the unified decode trace
// U (layer = the count; variant = 2 * (fast_v - 1) + h_variant: "U"/"Uv1" for v=1, "Uv2".."Uv9" for v=2..5), and
// optional Drafter segments D_A, D_B (variants 0..n-1), D_H, and (with drafter_fill) D_F.
struct SegmentId {
    enum class Kind : std::uint8_t { A, B, H, AB, U, D_A, D_B, D_H, D_F } kind;
    int layer;        // H / U / D_*: the backbone layer count
    int variant = 0;  // B, H, AB (>= 1), U (0..9), and D_B only
};

inline constexpr int kDecodeRows = 32;  // the step shape the segments are traced and replayed at
inline constexpr int kMaxUnifiedFastVariants = 5;
inline constexpr int kMaxUnifiedVariants = 2 * kMaxUnifiedFastVariants;

inline constexpr int unified_variant(int fast_v, int h_variant) { return (2 * (fast_v - 1)) + h_variant; }
inline constexpr int unified_fast_variant(int u_variant) { return (u_variant / 2) + 1; }
inline constexpr int unified_head_variant(int u_variant) { return u_variant % 2; }

std::string name(SegmentId);  // "A_0", "B_0", …, "B_39", "H"; "B_3v1" for B_3's variant 1
// A_0, B_0, A_1, …, B_{layers−1}, H: the step order, 2 · layers + 1 segments (two per backbone layer, then H).
std::vector<SegmentId> segment_order(int layers);

// The exact sequence of segments warm-up and Traces::capture run: A_L (and B_L variant 0 if present in b_variants(L))
// per layer, H (variant 0), then B_L variants > 0 by layer, H variant 1 (when h_variants > 1), the fused captures
// AB_L (for each variant >= 1 in ab_variants(L)), U (v0, and v1 when h_variants > 1) when `unified` is
// true, and (when drafter_b_variants is non-empty) D_A, D_B for each listed variant, D_H, and (when drafter_fill) D_F.
// An empty b_variants defaults to {0} for every layer, preserving segment_order(layers) followed by Hv1; an empty
// ab_variants and unified false add no fused captures.
std::vector<SegmentId> capture_order(
    int layers,
    const std::function<std::vector<int>(int layer)>& b_variants,
    const std::vector<int>& drafter_b_variants,
    bool drafter_fill,
    int h_variants,
    const std::function<std::vector<int>(int layer)>& ab_variants,
    const std::vector<int>& unified_variants);

std::vector<SegmentId> capture_order(
    int layers,
    const std::function<std::vector<int>(int layer)>& b_variants = {},
    const std::vector<int>& drafter_b_variants = {},
    bool drafter_fill = false,
    int h_variants = 1,
    const std::function<std::vector<int>(int layer)>& ab_variants = {},
    bool unified = false);

// Whether a step of shape R replays its segments: R == 32, replay on and no eager mode set.
bool replays(int R, bool replay_on, bool eager_set);

struct TraceStats {
    // capture size per segment, in capture_order(...)
    std::vector<std::pair<SegmentId, std::size_t>> bytes;
    std::size_t total_bytes = 0, region_bytes = 0;

    void add(SegmentId, std::size_t bytes);   // appends and adds to total_bytes
    void print(std::ostream&) const;          // one line per segment, then the total and the region
    void print_summary(std::ostream&) const;  // open's line: count, total, region, the largest segment
};

// The Traced Segments of a LayerStack, made once by capture() and released by the destructor.
class Traces {
public:
    Traces(ttnn::MeshDevice& device, int layers) : device_(device), layers_(layers) {}
    Traces(const Traces&) = delete;
    Traces& operator=(const Traces&) = delete;
    ~Traces();  // waits for CQ0, then releases each capture

    // run(id) eagerly for every segment in capture_order(layers, b_variants, drafter_b_variants, drafter_fill,
    // h_variants, ab_variants, unified), then again for each inside a capture on CQ0 (all warm-ups before the first
    // capture: docs/architecture.md § 4.3 item 5).
    void capture(
        const std::function<void(SegmentId)>& run,
        const std::function<std::vector<int>(int layer)>& b_variants,
        const std::vector<int>& drafter_b_variants,
        bool drafter_fill,
        int h_variants,
        const std::function<std::vector<int>(int layer)>& ab_variants,
        const std::vector<int>& unified_variants);

    void capture(
        const std::function<void(SegmentId)>& run,
        const std::function<std::vector<int>(int layer)>& b_variants = {},
        const std::vector<int>& drafter_b_variants = {},
        bool drafter_fill = false,
        int h_variants = 1,
        const std::function<std::vector<int>(int layer)>& ab_variants = {},
        bool unified = false);
    // Whether `id` has a captured trace.
    bool has(SegmentId) const;
    // execute_trace on CQ0, non-blocking; throws std::out_of_range before capture() and for a segment not captured
    void replay(SegmentId);
    const TraceStats& stats() const { return stats_; }
    const std::vector<ttnn::MeshTraceId>& ids() const { return captured_ids_; }  // in capture_order (stats_.bytes)
    ttnn::MeshTraceId id(SegmentId) const;  // any captured segment's; std::out_of_range as replay

private:
    void release_all() noexcept;
    void keep(SegmentId, ttnn::MeshTraceId);
    std::optional<ttnn::MeshTraceId> lookup(SegmentId) const;

    ttnn::MeshDevice& device_;
    int layers_;
    std::vector<ttnn::MeshTraceId> captured_ids_;
    std::vector<std::optional<ttnn::MeshTraceId>> a_ids_;                        // [layers_]
    std::vector<std::vector<std::optional<ttnn::MeshTraceId>>> b_ids_;           // [layers_][variant]
    std::array<std::optional<ttnn::MeshTraceId>, 2> h_ids_{};                    // H (0), Hv1 (1)
    std::vector<std::vector<std::optional<ttnn::MeshTraceId>>> ab_ids_;          // [layers_][variant] (variant >= 1)
    std::array<std::optional<ttnn::MeshTraceId>, kMaxUnifiedVariants> u_ids_{};  // U (0) .. Uv9 (9)
    std::optional<ttnn::MeshTraceId> drafter_a_;
    std::vector<std::optional<ttnn::MeshTraceId>> drafter_b_;  // [variant]
    std::optional<ttnn::MeshTraceId> drafter_h_;
    std::optional<ttnn::MeshTraceId> drafter_f_;
    TraceStats stats_;
};

}  // namespace ttiom::dense
