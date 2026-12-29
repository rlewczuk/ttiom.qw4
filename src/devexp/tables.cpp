// SPDX-License-Identifier: Apache-2.0

#include "devexp/tables.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "ttiom/ops/row_write.hpp"

namespace ttiom::devexp {

namespace {

void check_pick(int slots, int R, const HotPick& p) {
    if (p.row < 0 || p.row >= R) {
        throw std::invalid_argument(
            "HotExpertFfn: pick row " + std::to_string(p.row) + " outside [0, " + std::to_string(R) + ")");
    }
    if (p.slot < 0 || p.slot >= slots) {
        throw std::invalid_argument(
            "HotExpertFfn: pick slot " + std::to_string(p.slot) + " outside [0, " + std::to_string(slots) + ")");
    }
    if (!std::isfinite(p.weight)) {
        throw std::invalid_argument("HotExpertFfn: a pick weight is not finite");
    }
}

[[noreturn]] void duplicate(std::int32_t row, std::int16_t slot) {
    throw std::invalid_argument(
        "HotExpertFfn: row " + std::to_string(row) + " picks slot " + std::to_string(slot) + " twice");
}

}  // namespace

void check_picks(int slots, int R, std::span<const HotPick> picks) {
    // Sorted (row, slot) keys find a duplicate; a 32-row step's picks (at most 32 x k) sort on the stack, as
    // check_picks runs for every layer of every decode step.
    constexpr std::size_t kInline = 512;
    std::array<std::uint64_t, kInline> inline_keys{};
    std::vector<std::uint64_t> heap_keys;
    if (picks.size() > kInline) {
        heap_keys.resize(picks.size());
    }
    const std::span<std::uint64_t> keys =
        picks.size() > kInline ? std::span(heap_keys) : std::span(inline_keys).first(picks.size());
    for (std::size_t i = 0; i < picks.size(); ++i) {
        check_pick(slots, R, picks[i]);
        keys[i] = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(picks[i].row)) << 16) |
                  static_cast<std::uint16_t>(picks[i].slot);
    }
    std::sort(keys.begin(), keys.end());
    const auto dup = std::adjacent_find(keys.begin(), keys.end());
    if (dup != keys.end()) {
        duplicate(static_cast<std::int32_t>(*dup >> 16), static_cast<std::int16_t>(*dup & 0xFFFF));
    }
}

ScanTables scan_tables(int slots, std::span<const HotPick> picks) {
    check_picks(slots, kScanRows, picks);
    ScanTables t{
        std::vector<float>(slots, 0.0F), std::vector<float>(static_cast<std::size_t>(slots) * kScanRows, 0.0F)};
    for (const HotPick& p : picks) {
        t.mask[p.slot] = 1.0F;
        t.weights[static_cast<std::size_t>(p.slot) * kScanRows + p.row] = p.weight;
    }
    return t;
}

namespace {

constexpr std::size_t kTileElems = std::size_t{32} * 32;

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

}  // namespace

ScanStage::ScanStage(int slots) :
    last_(scan_tables(slots, {})),
    mask_bits_(static_cast<std::size_t>(slots), 0),
    tiles_(static_cast<std::size_t>(slots) * kTileElems, 0.0F) {}

ScanStage::Changed ScanStage::update(std::span<const HotPick> picks) {
    ScanTables next = scan_tables(static_cast<int>(mask_bits_.size()), picks);
    const Changed c{.mask = !same_bits(last_.mask, next.mask), .weights = !same_bits(last_.weights, next.weights)};
    if (c.mask) {
        for (std::size_t s = 0; s < mask_bits_.size(); ++s) {
            mask_bits_[s] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(next.mask[s]) >> 16);  // 0 or 1
        }
    }
    if (c.weights) {
        for (std::size_t s = 0; s < mask_bits_.size(); ++s) {
            for (std::size_t r = 0; r < std::size_t{kScanRows}; ++r) {
                // Rows 0-15 in face 0, 16-31 in face 2 (below it), 16 entries per face row.
                const std::size_t at = (s * kTileElems) + (r < 16 ? 0 : 512) + ((r % 16) * 16);
                tiles_[at] = next.weights[(s * kScanRows) + r];
            }
        }
    }
    last_ = std::move(next);
    return c;
}

int compact_bucket_count(int slots, bool dim_pages_aligned) {
    if (!dim_pages_aligned) {
        return 0;
    }
    int count = 0;
    for (const int g : kCompactBuckets) {
        if (slots > g) {
            ++count;
        }
    }
    return count;
}

int max_compact_groups(int slots, bool dim_pages_aligned) {
    const int count = compact_bucket_count(slots, dim_pages_aligned);
    return count > 0 ? kCompactBuckets[static_cast<std::size_t>(count - 1)] : 0;
}

int compact_variant(int distinct, int slots, bool dim_pages_aligned) {
    if (!dim_pages_aligned || distinct < 1) {
        return 0;
    }
    for (std::size_t i = 0; i < kCompactBuckets.size(); ++i) {
        const int g = kCompactBuckets[i];
        if (slots <= g) {
            return 0;
        }
        if (distinct <= g) {
            return static_cast<int>(i) + 1;
        }
    }
    return 0;
}

int compact_groups(int distinct, int slots, bool dim_pages_aligned) {
    const int v = compact_variant(distinct, slots, dim_pages_aligned);
    return v > 0 ? kCompactBuckets[static_cast<std::size_t>(v - 1)] : 0;
}

int distinct_slots(std::span<const HotPick> picks) {
    // O(picks), zero allocation, early exit at kMaxCompactGroups + 1: runs in route's host phase for every layer of
    // every 32-row step, where 32 Sessions' 256 picks through a std::set cost ~12 us a layer.
    std::array<std::uint64_t, 8> bits{};
    std::array<std::int16_t, kMaxCompactGroups + 1> extra{};
    int n = 0;
    int extra_n = 0;
    for (const HotPick& p : picks) {
        const auto u = static_cast<unsigned>(static_cast<int>(p.slot));
        if (u < 512U) {
            const std::uint64_t bit = std::uint64_t{1} << (u & 63U);
            if ((bits[u >> 6] & bit) == 0) {
                bits[u >> 6] |= bit;
                if (++n > kMaxCompactGroups) {
                    return n;
                }
            }
        } else if (std::find(extra.begin(), extra.begin() + extra_n, p.slot) == extra.begin() + extra_n) {
            extra[static_cast<std::size_t>(extra_n++)] = p.slot;
            if (++n > kMaxCompactGroups) {
                return n;
            }
        }
    }
    return n;
}

std::vector<int> reachable_variants(int total_variants, int max_distinct_slots, bool force_scan) {
    if (total_variants <= 0) {
        return {};
    }
    const int compact_count = std::clamp(total_variants - 1, 0, static_cast<int>(kCompactBuckets.size()));
    std::vector<int> out;
    out.reserve(static_cast<std::size_t>(compact_count + 1));
    const bool need_scan = compact_count == 0 || force_scan ||
                           kCompactBuckets[static_cast<std::size_t>(compact_count - 1)] < max_distinct_slots;
    if (need_scan) {
        out.push_back(0);
    }
    for (int i = 0; i < compact_count; ++i) {
        const int prev = i == 0 ? 0 : kCompactBuckets[static_cast<std::size_t>(i - 1)];
        if (max_distinct_slots > prev) {
            out.push_back(i + 1);
        }
    }
    return out;
}

CompactStage::CompactStage(int slots, int groups, bool pad_index) :
    slots_(slots),
    groups_(groups),
    pad_index_(pad_index),
    idx_(groups > 0 ? static_cast<std::size_t>(groups) : 0, pad_index ? kCompactPad : 0),
    tiles_(groups > 0 ? static_cast<std::size_t>(groups) * kTileElems : 0, 0.0F),
    next_idx_(idx_.size(), 0),
    next_tiles_(tiles_.size(), 0.0F) {
    if (groups < 1) {
        throw std::invalid_argument("HotExpertFfn: CompactStage groups must be at least 1");
    }
    used_.reserve(static_cast<std::size_t>(groups) + 1);
}

CompactStage::Changed CompactStage::update(std::span<const HotPick> picks) {
    check_picks(slots_, kScanRows, picks);
    used_.clear();
    std::array<std::uint64_t, 8> seen_bits{};
    for (const HotPick& p : picks) {
        const auto s = static_cast<std::uint16_t>(p.slot);
        bool fresh = false;
        if (s < 512U) {
            const std::uint64_t bit = std::uint64_t{1} << (s & 63U);
            if ((seen_bits[s >> 6] & bit) == 0) {
                seen_bits[s >> 6] |= bit;
                fresh = true;
            }
        } else if (std::find(used_.begin(), used_.end(), s) == used_.end()) {
            fresh = true;
        }
        if (fresh) {
            if (used_.size() == static_cast<std::size_t>(groups_)) {
                throw std::invalid_argument(
                    "HotExpertFfn: the compact tables take 1 to " + std::to_string(groups_) +
                    " picked slots, not more");
            }
            used_.push_back(s);
        }
    }
    if (used_.empty()) {
        throw std::invalid_argument(
            "HotExpertFfn: the compact tables take 1 to " + std::to_string(groups_) + " picked slots, not 0");
    }
    std::sort(used_.begin(), used_.end());
    std::fill(next_idx_.begin(), next_idx_.end(), pad_index_ ? kCompactPad : used_.back());
    std::copy(used_.begin(), used_.end(), next_idx_.begin());
    std::fill(next_tiles_.begin(), next_tiles_.end(), 0.0F);
    for (const HotPick& p : picks) {
        const auto g = static_cast<std::size_t>(
            std::lower_bound(used_.begin(), used_.end(), static_cast<std::uint16_t>(p.slot)) - used_.begin());
        const auto r = static_cast<std::size_t>(p.row);
        // Rows 0-15 in face 0, 16-31 in face 2 (below it), 16 entries per face row.
        next_tiles_[(g * kTileElems) + (r < 16 ? 0 : 512) + ((r % 16) * 16)] = p.weight;
    }
    const Changed c{.idx = next_idx_ != idx_, .weights = !same_bits(next_tiles_, tiles_)};
    idx_.swap(next_idx_);
    tiles_.swap(next_tiles_);
    return c;
}

namespace {

int pow2_ceil(int v) { return static_cast<int>(std::bit_ceil(static_cast<unsigned>(v))); }
int pow2_floor(int v) { return static_cast<int>(std::bit_floor(static_cast<unsigned>(v))); }

int group_cap(int slots, int R, int group_rows) { return std::min(slots, 2 * R / group_rows); }

// The tail rule's costs (device µs): a padded row through a pass's 11 programs (the gather, the three grouped GEMMs,
// the typecasts and multiplies, y's untilize and row write), and a pass's fixed cost. A least-squares fit of the pass
// device time against its rows, dev = 65.6 + 0.672 · rows, over the 1,520 passes of the base's (c30cd186) profiled
// Qwen chunks at P = 0 (segment_profile_qwen4 --mode prefill --chunks 4; Mg 32 to 128, 32 to 4,096 rows a pass).
constexpr double kRowUs = 0.672;
constexpr double kPassUs = 65.6;

// The pass sizes n' for t groups of Mg rows (cap groups a pass at most): full passes first, then the tail as one
// pass of pow2_ceil(t) (capped) when its padding groups cost less than one more pass, else the largest power of two
// <= t split off as a pass of its own, and again.
void pass_sizes(int t, int group_rows, int cap, std::vector<int>& sizes) {
    sizes.clear();
    while (t > 0) {
        if (t >= cap) {
            sizes.push_back(cap);
            t -= cap;
            continue;
        }
        const int padded = std::min(pow2_ceil(t), cap);
        if (static_cast<double>(padded - t) * group_rows * kRowUs <= kPassUs) {
            sizes.push_back(padded);
            break;
        }
        sizes.push_back(pow2_floor(t));
        t -= pow2_floor(t);
    }
}

}  // namespace

std::vector<PrefillPass> prefill_passes(int slots, int R, int k, std::span<const HotPick> picks) {
    PrefillPlanner planner;
    const std::span<const PrefillPass> passes = planner.plan(slots, R, k, picks);
    return {passes.begin(), passes.end()};
}

void PrefillPlanner::sort_picks(int slots, int R, int k, std::span<const HotPick> picks) {
    const std::size_t n = picks.size();
    // By row: a counting sort (stable, so each row's picks in input order), then each row's <= k picks by slot.
    row_start_.assign(static_cast<std::size_t>(R) + 1, 0);
    for (const HotPick& p : picks) {
        check_pick(slots, R, p);
        ++row_start_[static_cast<std::size_t>(p.row) + 1];
    }
    for (std::size_t r = 0; r < static_cast<std::size_t>(R); ++r) {
        row_start_[r + 1] += row_start_[r];
    }
    by_row_.resize(n);
    rank_.resize(n);
    slot_start_.assign(static_cast<std::size_t>(slots) + 1, 0);
    next_.assign(row_start_.begin(), row_start_.end() - 1);
    for (std::size_t i = 0; i < n; ++i) {
        by_row_[next_[static_cast<std::size_t>(picks[i].row)]++] = static_cast<std::uint32_t>(i);
    }
    for (std::size_t r = 0; r < static_cast<std::size_t>(R); ++r) {
        const auto first = by_row_.begin() + row_start_[r], last = by_row_.begin() + row_start_[r + 1];
        for (auto at = first + 1; at < last; ++at) {  // insertion sort: a row has few picks
            const std::uint32_t v = *at;
            auto to = at;
            for (; to > first && picks[*(to - 1)].slot > picks[v].slot; --to) {
                *to = *(to - 1);
            }
            *to = v;
        }
        for (auto at = first; at < last; ++at) {
            if (at > first && picks[*at].slot == picks[*(at - 1)].slot) {
                duplicate(static_cast<std::int32_t>(r), picks[*at].slot);
            }
            rank_[*at] = static_cast<std::uint32_t>(at - first);
            ++slot_start_[static_cast<std::size_t>(picks[*at].slot) + 1];
        }
        if (last - first > k) {
            throw std::invalid_argument(
                "HotExpertFfn: row " + std::to_string(r) + " has more than " + std::to_string(k) +
                " picks in the prefill shape");
        }
    }
    // By slot: a stable counting sort of the by-row order, so each slot's rows ascend.
    for (std::size_t s = 0; s < static_cast<std::size_t>(slots); ++s) {
        slot_start_[s + 1] += slot_start_[s];
    }
    by_slot_.resize(n);
    next_.assign(slot_start_.begin(), slot_start_.end() - 1);
    for (const std::uint32_t i : by_row_) {
        by_slot_[next_[static_cast<std::size_t>(picks[i].slot)]++] = i;
    }
}

void PrefillPlanner::prepare_buckets(int slots, int R, int k, std::span<const HotPick> picks) {
    sort_picks(slots, R, k, picks);
    // The pieces, bucketed by Mg (kBuckets[b]), each bucket in ascending slot order.
    constexpr std::array<int, 3> kBuckets{128, 64, 32};
    for (std::vector<Piece>& b : buckets_) {
        b.clear();
    }
    const auto add = [&](std::uint16_t slot, std::uint32_t first, std::uint32_t count, int mg) {
        const auto b = static_cast<std::size_t>(std::find(kBuckets.begin(), kBuckets.end(), mg) - kBuckets.begin());
        buckets_[b].push_back({slot, first, count});
    };
    for (std::size_t s = 0; s < static_cast<std::size_t>(slots); ++s) {
        const auto slot = static_cast<std::uint16_t>(s);
        const std::uint32_t c = slot_start_[s + 1] - slot_start_[s];
        std::uint32_t at = slot_start_[s];
        for (std::uint32_t i = 0; i < c / kMaxGroupRows; ++i, at += kMaxGroupRows) {
            add(slot, at, kMaxGroupRows, kMaxGroupRows);
        }
        const std::uint32_t r = c % kMaxGroupRows;
        if (r == 0) {
            continue;
        }
        if (r <= 32) {
            add(slot, at, r, 32);
        } else if (r <= 64) {
            add(slot, at, r, 64);
        } else if (r <= 96) {
            add(slot, at, 64, 64);
            add(slot, at + 64, r - 64, 32);
        } else {
            add(slot, at, r, 128);
        }
    }
}

std::span<const PrefillPass> PrefillPlanner::plan(int slots, int R, int k, std::span<const HotPick> picks) {
    used_ = 0;
    prepare_buckets(slots, R, k, picks);
    constexpr std::array<int, 3> kBuckets{128, 64, 32};
    for (std::size_t b = 0; b < kBuckets.size(); ++b) {
        const std::vector<Piece>& groups = buckets_[b];
        const int mg = kBuckets[b];
        pass_sizes(static_cast<int>(groups.size()), mg, group_cap(slots, R, mg), sizes_);
        std::size_t at = 0;
        for (const int padded : sizes_) {
            const std::size_t count = std::min(static_cast<std::size_t>(padded), groups.size() - at);
            if (used_ == passes_.size()) {
                passes_.emplace_back();
            }
            PrefillPass& p = passes_[used_++];
            p.group_rows = mg;
            p.groups = padded;
            const auto rows = static_cast<std::size_t>(p.rows());
            p.gather.assign(rows, 0);
            p.weights.assign(rows, 0.0F);
            p.slots.assign(static_cast<std::size_t>(p.groups), groups[at].slot);
            p.targets.assign(rows, ops::skip_row);
            for (std::size_t g = 0; g < count; ++g) {
                const Piece& piece = groups[at + g];
                p.slots[g] = piece.slot;
                for (std::uint32_t i = 0; i < piece.count; ++i) {
                    const std::uint32_t pick = by_slot_[piece.first + i];
                    const HotPick& hp = picks[pick];
                    const std::size_t to = (g * static_cast<std::size_t>(mg)) + i;
                    p.gather[to] = static_cast<std::uint32_t>(hp.row);
                    p.weights[to] = hp.weight;
                    p.targets[to] = (rank_[pick] * static_cast<std::uint32_t>(R)) + static_cast<std::uint32_t>(hp.row);
                }
            }
            at += count;
        }
    }
    return std::span<const PrefillPass>(passes_).first(used_);
}

PackResult PrefillPlanner::pack(int slots, int R, int k, std::span<const HotPick> picks, const PackTargets& dst) {
    constexpr std::size_t kTile = 32;
    if (dst.weight_align == 0 || dst.weight_align % kTile != 0) {
        throw std::invalid_argument("HotExpertFfn: weight_align must be a positive multiple of 32");
    }
    prepare_buckets(slots, R, k, picks);
    constexpr std::array<int, 3> kBuckets{128, 64, 32};
    std::size_t n_passes = 0;
    std::size_t all_rows = 0;
    std::size_t all_weights = 0;
    std::size_t max_groups = 0;
    for (std::size_t b = 0; b < kBuckets.size(); ++b) {
        const int mg = kBuckets[b];
        pass_sizes(static_cast<int>(buckets_[b].size()), mg, group_cap(slots, R, mg), bucket_sizes_[b]);
        for (const int padded : bucket_sizes_[b]) {
            const auto padded_u = static_cast<std::size_t>(padded);
            const auto rows = padded_u * static_cast<std::size_t>(mg);
            ++n_passes;
            all_rows += rows;
            all_weights += ((rows + dst.weight_align - 1) / dst.weight_align) * dst.weight_align;
            max_groups = std::max(max_groups, padded_u);
        }
    }
    if (n_passes > dst.pass_cap || all_rows > dst.gather.size() || all_rows > dst.target.size() ||
        max_groups > dst.index_stride || n_passes * dst.index_stride > dst.index.size() ||
        all_weights * kTile > dst.weight_tiles.size()) {
        throw std::logic_error("HotExpertFfn: the prefill passes exceed their tables");
    }
    packed_.clear();
    packed_.reserve(n_passes);
    const auto set_weight = [&](std::size_t row, float w) {
        const std::size_t in_tile = row % kTile;
        dst.weight_tiles[(row / kTile * kTileElems) + (in_tile < 16 ? in_tile * 16 : 512 + ((in_tile - 16) * 16))] = w;
    };
    const auto zero_weight_tiles = [&](std::size_t row_begin, std::size_t n_rows) {
        float* tile = dst.weight_tiles.data() + ((row_begin / kTile) * kTileElems);
        const std::size_t n_tiles = n_rows / kTile;
        for (std::size_t t = 0; t < n_tiles; ++t, tile += kTileElems) {
            for (std::size_t r = 0; r < 16; ++r) {
                tile[r * 16] = 0.0F;
                tile[512 + (r * 16)] = 0.0F;
            }
        }
    };
    std::size_t pass_idx = 0;
    std::size_t gather_at = 0;
    std::size_t weight_at = 0;
    for (std::size_t b = 0; b < kBuckets.size(); ++b) {
        const std::vector<Piece>& groups = buckets_[b];
        const int mg = kBuckets[b];
        const auto mg_u = static_cast<std::size_t>(mg);
        std::size_t at = 0;
        for (const int padded : bucket_sizes_[b]) {
            const auto padded_u = static_cast<std::size_t>(padded);
            const std::size_t count = std::min(padded_u, groups.size() - at);
            const std::size_t rows = padded_u * mg_u;
            const std::size_t idx_off = pass_idx * dst.index_stride;
            packed_.push_back(PackedPass{
                .groups = padded,
                .group_rows = mg,
                .gather_offset = gather_at,
                .weight_offset = weight_at,
                .index_offset = idx_off});
            const std::uint16_t pad_slot = groups[at].slot;
            for (std::size_t g = 0; g < count; ++g) {
                const Piece& piece = groups[at + g];
                dst.index[idx_off + g] = piece.slot;
                const std::size_t base_g = gather_at + (g * mg_u);
                const std::size_t base_w = weight_at + (g * mg_u);
                for (std::uint32_t i = 0; i < piece.count; ++i) {
                    const std::uint32_t pick = by_slot_[piece.first + i];
                    const HotPick& hp = picks[pick];
                    dst.gather[base_g + i] = static_cast<std::uint32_t>(hp.row);
                    dst.target[base_g + i] =
                        (rank_[pick] * static_cast<std::uint32_t>(R)) + static_cast<std::uint32_t>(hp.row);
                    set_weight(base_w + i, hp.weight);
                }
                if (piece.count < mg_u) {
                    std::fill_n(dst.gather.data() + base_g + piece.count, mg_u - piece.count, 0U);
                    std::fill_n(dst.target.data() + base_g + piece.count, mg_u - piece.count, ops::skip_row);
                    for (std::size_t i = piece.count; i < mg_u; ++i) {
                        set_weight(base_w + i, 0.0F);
                    }
                }
            }
            if (count < padded_u) {
                std::fill_n(dst.index.data() + idx_off + count, padded_u - count, pad_slot);
                const std::size_t pad_rows = (padded_u - count) * mg_u;
                std::fill_n(dst.gather.data() + gather_at + (count * mg_u), pad_rows, 0U);
                std::fill_n(dst.target.data() + gather_at + (count * mg_u), pad_rows, ops::skip_row);
                zero_weight_tiles(weight_at + (count * mg_u), pad_rows);
            }
            ++pass_idx;
            at += count;
            gather_at += rows;
            weight_at += ((rows + dst.weight_align - 1) / dst.weight_align) * dst.weight_align;
        }
    }
    return PackResult{.passes = packed_, .gather_rows = gather_at, .weight_rows = weight_at};
}

std::size_t PrefillPlanner::pack_csr(int slots, int R, int k, std::span<const HotPick> picks, const CsrTargets& dst) {
    sort_picks(slots, R, k, picks);
    const auto s_u = static_cast<std::size_t>(slots);
    const std::size_t n = picks.size();
    if (dst.slot_counts.size() < s_u || dst.slot_offsets.size() < s_u + 1 || dst.gather_rows.size() < n ||
        dst.gather_weights.size() < n || dst.target_planes.size() < n) {
        throw std::logic_error("HotExpertFfn: the prefill CSR picks exceed their tables");
    }
    for (std::size_t s = 0; s < s_u; ++s) {
        dst.slot_counts[s] = slot_start_[s + 1] - slot_start_[s];
        dst.slot_offsets[s] = slot_start_[s];
    }
    dst.slot_offsets[s_u] = slot_start_[s_u];
    const auto r_u = static_cast<std::uint32_t>(R);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t pick = by_slot_[i];
        const HotPick& hp = picks[pick];
        dst.gather_rows[i] = static_cast<std::uint32_t>(hp.row);
        dst.gather_weights[i] = hp.weight;
        dst.target_planes[i] = (rank_[pick] * r_u) + static_cast<std::uint32_t>(hp.row);
    }
    return n;
}

std::size_t max_prefill_rows(int slots, int R, int k) {
    return std::size_t{2} * ((static_cast<std::size_t>(k) * static_cast<std::size_t>(R)) +
                             (std::size_t{32} * static_cast<std::size_t>(slots)));
}

std::size_t max_prefill_passes(int slots, int R, int k) {
    return (static_cast<std::size_t>(k) * static_cast<std::size_t>(R) / kMaxGroupRows) +
           (std::size_t{2} * static_cast<std::size_t>(slots));
}

}  // namespace ttiom::devexp
