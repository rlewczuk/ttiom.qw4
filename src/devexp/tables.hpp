// SPDX-License-Identifier: Apache-2.0

// The host side of HotExpertFfn's pick tables: checks and table contents, without the device.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "ttiom/devexp/hot_expert_ffn.hpp"

namespace ttiom::devexp {

inline constexpr int kScanRows = 32;

// Throws std::invalid_argument unless every pick has 0 <= row < R and 0 <= slot < slots, a finite weight, and each
// (row, slot) appears once.
void check_picks(int slots, int R, std::span<const HotPick> picks);

// The 32-row shape's tables of a layer with `slots` slots (ARCH § 3.4): the slot mask, 1 where a pick uses the slot,
// else 0, and per (slot, row) the weight of the row's pick in the slot, else 0, as [slots, 32] (the weight tensor
// [1, slots, 32, 1] broadcasts it over the columns). Checks the picks first.
struct ScanTables {
    std::vector<float> mask;     // [slots]
    std::vector<float> weights;  // [slots, 32]
};
ScanTables scan_tables(int slots, std::span<const HotPick> picks);

// One layer's scan tables as the device holds them, for HotExpertFfn's writes: the mask as bf16 bits, the weights as
// the bytes of the [1, slots, 32, 1] fp32 TILE tensor (per slot one 32 x 32 tile of 16 x 16 faces, the rows'
// weights in column 0, the rest 0). They start as the zero-filled allocation. update() stages the picks' tables and
// says which of the two differ, bit for bit, from what was staged before: only those need a write.
class ScanStage {
public:
    struct Changed {
        bool mask = false, weights = false;
        bool operator==(const Changed&) const = default;
    };
    explicit ScanStage(int slots);
    Changed update(std::span<const HotPick> picks);  // checks the picks first (scan_tables)
    const std::vector<std::uint16_t>& mask_bits() const { return mask_bits_; }
    const std::vector<float>& weight_tiles() const { return tiles_; }

private:
    ScanTables last_;
    std::vector<std::uint16_t> mask_bits_;
    std::vector<float> tiles_;
};

// The 32-row shape's compact variants (ARCH § 5.4): the Hot kernel's grouped mode over G ∈ kCompactBuckets groups,
// group g on the g-th picked slot in ascending order, padding groups at weight 0 (mxfp4_matmul: the padding index,
// which reads no W and gives +0; bfp8_slot_matmul: the last picked slot repeated), so the slot sum adds the scan's
// non-zero terms in the scan's order: the same bits. A layer has every bucket G with slots > G when dim / 32 pages are
// whole DRAM bank rows; more than kMaxCompactGroups distinct slots (or 0) take the scan.
inline constexpr std::array<int, 5> kCompactBuckets = {8, 16, 32, 64, 128};
inline constexpr int kMaxCompactGroups = kCompactBuckets.back();
inline constexpr std::uint16_t kCompactPad = 0xFFFF;  // mxfp4_matmul's padding index (ops::kMxfp4Pad)

// Number of compact buckets a layer with `slots` exposes (0 when !dim_pages_aligned, else count of G ∈ kCompactBuckets
// with slots > G), and the largest such bucket (0 when none).
int compact_bucket_count(int slots, bool dim_pages_aligned);
int max_compact_groups(int slots, bool dim_pages_aligned);

// The compact variant (1 .. compact_bucket_count, or 0 for the scan) and bucket size G (or 0 for the scan) for a
// 32-row call that picks `distinct` slots of a layer with `slots`: the smallest bucket G ∈ kCompactBuckets with
// G >= distinct and slots > G when dim_pages_aligned and distinct >= 1; else 0, the scan.
int compact_variant(int distinct, int slots, bool dim_pages_aligned);
int compact_groups(int distinct, int slots, bool dim_pages_aligned);
int distinct_slots(std::span<const HotPick> picks);  // distinct pick slots, counted up to kMaxCompactGroups + 1

// The B_L / D_B variants reachable for distinct ∈ [1, max_distinct_slots] out of `total_variants` (0 = scan,
// 1..kCompactBuckets.size() = compact buckets in ascending order). Includes variant 0 only when total_variants == 1,
// force_scan is true, or the layer's largest available compact bucket is strictly smaller than max_distinct_slots.
std::vector<int> reachable_variants(int total_variants, int max_distinct_slots, bool force_scan = false);

// One layer's compact tables for one bucket G as the device holds them, as ScanStage: the G slot indices (u16,
// [1, 1, 1, G] ROW_MAJOR) and the bytes of the [1, G, 32, 1] fp32 TILE weights (per group the rows' weights in its
// slot, 0 for rows without a pick there and in padding groups). Padding groups take kCompactPad when pad_index, else
// the last picked slot. They start as the allocation: weights 0, idx kCompactPad (pad_index) or 0, so before any pick
// the variant reads no W under pad_index. update() stages picks of 1 to G distinct slots without heap allocation and
// says which of the two differ, bit for bit, from what was staged before.
class CompactStage {
public:
    struct Changed {
        bool idx = false, weights = false;
        bool operator==(const Changed&) const = default;
    };
    CompactStage(int slots, int groups, bool pad_index = false);
    // Checks the picks (check_picks) and their distinct slots (1 to groups; std::invalid_argument) first.
    Changed update(std::span<const HotPick> picks);
    int groups() const { return groups_; }
    const std::vector<std::uint16_t>& idx() const { return idx_; }
    const std::vector<float>& weight_tiles() const { return tiles_; }
    void invalidate() {
        std::fill(idx_.begin(), idx_.end(), std::uint16_t{0xFFFE});
        std::fill(tiles_.begin(), tiles_.end(), std::numeric_limits<float>::quiet_NaN());
    }

private:
    int slots_;
    int groups_;
    bool pad_index_;
    std::vector<std::uint16_t> idx_;
    std::vector<float> tiles_;
    std::vector<std::uint16_t> used_;
    std::vector<std::uint16_t> next_idx_;
    std::vector<float> next_tiles_;
};

// The prefill shape's grouped rows (ARCH § 5.2), in groups of Mg ∈ {32, 64, 128} rows:
// - Pieces: a slot's c picks, rows ascending, give c / 128 groups of 128, then the remainder r > 0 one group of its
//   size class: r <= 32 a 32, r <= 64 a 64, 64 < r <= 96 a 64 and a 32, else a 128. So each slot pads < 32 rows.
// - Buckets: the groups by Mg, 128 first, each in ascending slot order (the order is free: see targets below).
// - Passes, per bucket: full passes of cap = min(slots, 2R / Mg) groups, then the tail of t < cap groups: one pass of
//   n' = min(pow2_ceil(t), cap) when its padding groups cost less than one more pass, else the largest power of two
//   <= t split off as a pass of its own, and again (the costs in tables.cpp, kRowUs and kPassUs). So a pass holds at
//   most ARCH's 2R grouped rows, n' is a power of two <= cap or cap itself, and the distinct pass shapes [n', Mg] per
//   (slots, R) are at most 3 × (log2(cap) + 2), the programs compiled on first use.
// mxfp4_matmul's grouped mode takes any group count but reads group g from slot select[g], which must be below
// `slots` (higher indices read outside the slot range): padding groups repeat the pass's first group's slot, with
// zero rows and weights. The n' <= slots bound is kept as the grouping rule, not required by the op.
inline constexpr int kMaxGroupRows = 128;

struct PrefillPass {
    int groups = 0;      // n', padding groups included
    int group_rows = 0;  // Mg
    // Per grouped row (n' x Mg, group by group): the x row it gathers (0 for padding rows) and its routing weight
    // (0 for padding rows, so their outputs are exactly 0).
    std::vector<std::uint32_t> gather;
    std::vector<float> weights;
    std::vector<std::uint16_t> slots;  // per group; padding groups repeat group 0's slot
    // Per grouped row, its row of the [k·R, dim] combine buffer: q·R + r for a pick of row r at rank q, its index
    // among r's picks by ascending slot over the whole call (not this pass), else ops::skip_row. The planes depend on
    // the picks only, so passes may be regrouped or reordered; adding planes 0, 1, ... adds each row's picks in
    // ascending slot order, as the 32-row path does.
    std::vector<std::uint32_t> targets;

    int rows() const { return groups * group_rows; }
};
// Checks the picks first, and throws std::invalid_argument for a row with more than k picks (MoeShape::k: the most
// picks per row in the prefill shape, which the tables hold).
std::vector<PrefillPass> prefill_passes(int slots, int R, int k, std::span<const HotPick> picks);

// One pass descriptor written by PrefillPlanner::pack into flat host tables.
struct PackedPass {
    int groups = 0;                 // n', padding groups included
    int group_rows = 0;             // Mg
    std::size_t gather_offset = 0;  // elements into gather / target
    std::size_t weight_offset = 0;  // rows into weight_tiles (multiple of weight_align; tile = weight_offset / 32)
    std::size_t index_offset = 0;   // elements into index (pass_index * index_stride)

    int rows() const { return groups * group_rows; }
};

struct PackTargets {
    std::span<std::uint32_t> gather;
    std::span<std::uint32_t> target;
    std::span<std::uint16_t> index;
    std::span<float> weight_tiles;  // flat [weight_rows / 32, 32, 32] fp32 tiles (non-col-0 stays 0)
    std::size_t pass_cap = 0;
    std::size_t index_stride = 0;  // u16 elements between passes in index
    std::size_t weight_align = 0;  // rows (positive multiple of 32) between passes in weight_tiles
};

struct PackResult {
    std::span<const PackedPass> passes;
    std::size_t gather_rows = 0;  // total rows written into gather and target
    std::size_t weight_rows = 0;  // total aligned rows spanning weight_tiles
};

struct CsrTargets {
    std::span<std::uint32_t> slot_counts;    // [slots]
    std::span<std::uint32_t> slot_offsets;   // [slots + 1]
    std::span<std::uint32_t> gather_rows;    // >= picks.size()
    std::span<float> gather_weights;         // >= picks.size()
    std::span<std::uint32_t> target_planes;  // >= picks.size()
};

// prefill_passes() for a layer loop: the same passes, by counting sorts over scratch and into pass storage that it
// keeps, so a call allocates nothing once its storage has grown to the largest call's. It runs on the prefill's
// critical path, between A_L's readback and B_L's enqueue, where the device idles. The passes stay valid until the
// next plan() or pack().
class PrefillPlanner {
public:
    std::span<const PrefillPass> plan(int slots, int R, int k, std::span<const HotPick> picks);
    // Packs directly into HotExpertFfn's flat host tables (gather, target, index, and col 0 of weight_tiles),
    // skipping per-pass vector copies. Throws std::invalid_argument on bad picks and std::logic_error if the passes
    // exceed dst's capacity, before writing into dst.
    PackResult pack(int slots, int R, int k, std::span<const HotPick> picks, const PackTargets& dst);
    // Packs CSR per-slot binned routing tables (matching OP-ROUTE-PREFILL: ascending row per slot, ascending slot
    // rank per row) directly into dst, returning picks.size(). Throws std::invalid_argument on bad/duplicate/>k
    // picks and std::logic_error if dst is undersized, before mutating dst.
    std::size_t pack_csr(int slots, int R, int k, std::span<const HotPick> picks, const CsrTargets& dst);

private:
    struct Piece {
        std::uint16_t slot;
        std::uint32_t first, count;  // in by_slot_
    };
    void sort_picks(int slots, int R, int k, std::span<const HotPick> picks);
    void prepare_buckets(int slots, int R, int k, std::span<const HotPick> picks);

    std::vector<std::uint32_t> row_start_, slot_start_;  // counting sorts' offsets: R + 1, slots + 1
    std::vector<std::uint32_t> by_row_;                  // pick indices by row, each row's by ascending slot
    std::vector<std::uint32_t> by_slot_;                 // pick indices by slot, each slot's by ascending row
    std::vector<std::uint32_t> rank_;                    // per pick: its index among its row's picks
    std::vector<std::uint32_t> next_;                    // a counting sort's next place per row or slot
    std::array<std::vector<Piece>, 3> buckets_;          // Mg 128, 64, 32
    std::vector<int> sizes_;
    std::array<std::vector<int>, 3> bucket_sizes_;  // pass sizes per bucket for pack()
    std::vector<PrefillPass> passes_;               // the first used_ are plan()'s
    std::vector<PackedPass> packed_;                // pack()'s descriptors
    std::size_t used_ = 0;
};
// The most grouped rows prefill_passes() returns over all passes for R rows of at most k picks each: the table
// capacity (the pieces pad < 32 rows a slot, and a pass's n' < 2n for its n real groups: 2 * (kR + 32 * slots)).
std::size_t max_prefill_rows(int slots, int R, int k);
// The most passes prefill_passes() returns for R rows of at most k picks each: every pass holds a real group, and a
// slot of c rows gives at most c / 128 + 2 groups.
std::size_t max_prefill_passes(int slots, int R, int k);

}  // namespace ttiom::devexp
