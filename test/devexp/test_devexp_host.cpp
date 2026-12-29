// SPDX-License-Identifier: Apache-2.0

// DEVEXP's host cases: bf16 rounding, pick tables, and the emulation against a direct fp32 reference on tiny
// synthetic slots.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ttnn/tensor/host_buffer/functions.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "act_quant.hpp"
#include "coded.hpp"
#include "devexp/tables.hpp"
#include "emulation.hpp"
#include "ttiom/ops/row_write.hpp"

using namespace ttiom::test::devexp;

namespace {

// E2M1 values {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6} times 2^e per 32 consecutive columns (one scale block along K),
// e in [-8, -5], the first of the 32 ±4 or ±6: the block's scale is then exactly 2^e, so pack_coded stores every
// value exactly, and the products with small FP8-grid x sum exactly in fp32.
std::vector<float> exact_weights(int rows, int cols, std::mt19937& rng) {
    constexpr float grid[] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    std::uniform_int_distribution<int> value(0, 7);
    std::uniform_int_distribution<int> large(6, 7);
    std::bernoulli_distribution negative(0.5);
    std::uniform_int_distribution<int> exponent(-8, -5);
    const auto sign = [&](float v) { return negative(rng) ? -v : v; };
    std::vector<float> w(static_cast<std::size_t>(rows) * cols);
    for (std::size_t i = 0; i < w.size(); i += 32) {
        const int e = exponent(rng);
        w[i] = std::ldexp(sign(grid[large(rng)]), e);
        for (std::size_t j = i + 1; j < i + 32; ++j) {
            w[j] = std::ldexp(sign(grid[value(rng)]), e);
        }
    }
    return w;
}

// Integers in [-32, 32] / 8: on the FP8 grid.
std::vector<float> small_x(int rows, int dim, std::mt19937& rng) {
    std::uniform_int_distribution<int> value(-32, 32);
    std::vector<float> x(static_cast<std::size_t>(rows) * dim);
    for (float& v : x) {
        v = static_cast<float>(value(rng)) / 8.0F;
    }
    return x;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& want) {
    double num = 0;
    double den = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        num += (static_cast<double>(got[i]) - want[i]) * (static_cast<double>(got[i]) - want[i]);
        den += static_cast<double>(want[i]) * want[i];
    }
    return std::sqrt(num / den);
}

// The Numerics of the Spec, written out directly: one row, one pick, sequential fp32 sums.
std::vector<float> reference(
    const std::vector<float>& x,
    const std::vector<float>& w1,
    const std::vector<float>& w3,
    const std::vector<float>& w2,
    int dim,
    int inter,
    float weight) {
    std::vector<float> h(inter);
    for (int n = 0; n < inter; ++n) {
        float g = 0;
        float u = 0;
        for (int k = 0; k < dim; ++k) {
            g += x[k] * w1[static_cast<std::size_t>(n) * dim + k];
            u += x[k] * w3[static_cast<std::size_t>(n) * dim + k];
        }
        g = std::fmin(round_bf16(g), 10.0F);
        u = std::fmax(std::fmin(round_bf16(u), 10.0F), -10.0F);
        h[n] = round_bf16(weight * (g / (1.0F + std::exp(-g)) * u));
    }
    std::vector<float> y(dim);
    for (int n = 0; n < dim; ++n) {
        float s = 0;
        for (int k = 0; k < inter; ++k) {
            s += h[k] * w2[static_cast<std::size_t>(n) * inter + k];
        }
        y[n] = s;
    }
    return y;
}

// A seeded routing of R rows over `slots` slots, k distinct picks a row: "uniform" (each row's slots uniform),
// "skewed" (slots 0 and 1 in every row, the rest Zipf-like, weight 1 / (s + 1)), or "one pick" (the open's warm-up:
// row 0, slot 0).
std::vector<ttiom::HotPick> model_routing(int slots, int k, int R, const std::string& kind) {
    std::vector<ttiom::HotPick> picks;
    if (kind == "one pick") {
        picks.push_back({0, 0, 0, 0.5F});
        return picks;
    }
    std::mt19937 rng(static_cast<unsigned>((slots * 131) + R + k));
    std::vector<double> w(static_cast<std::size_t>(slots), 1.0);
    if (kind == "skewed") {
        for (int s = 0; s < slots; ++s) {
            w[static_cast<std::size_t>(s)] = 1.0 / (s + 1);
        }
    }
    std::discrete_distribution<int> pick(w.begin(), w.end());
    std::uniform_real_distribution<float> weight(0.01F, 1.0F);
    for (int r = 0; r < R; ++r) {
        std::vector<int> used;
        if (kind == "skewed") {
            used = {0, 1};
        }
        while (static_cast<int>(used.size()) < k) {
            const int s = pick(rng);
            if (std::find(used.begin(), used.end(), s) == used.end()) {
                used.push_back(s);
            }
        }
        for (const int s : used) {
            picks.push_back({r, static_cast<std::int16_t>(s), static_cast<std::int16_t>(s), weight(rng)});
        }
    }
    return picks;
}

// check_picks and prefill_passes as they were before ROUTE-OVERLAP (std::set, std::map), frozen: the reference the
// PrefillPlanner must equal field by field.
namespace legacy {

using ttiom::HotPick;
using ttiom::devexp::PrefillPass;

void check_picks(int slots, int R, std::span<const HotPick> picks) {
    std::set<std::pair<std::int32_t, std::int16_t>> seen;
    for (const HotPick& p : picks) {
        if (p.row < 0 || p.row >= R || p.slot < 0 || p.slot >= slots || !std::isfinite(p.weight) ||
            !seen.emplace(p.row, p.slot).second) {
            throw std::invalid_argument("reference check_picks");
        }
    }
}

struct Group {
    std::uint16_t slot;
    std::vector<const HotPick*> picks;
    int rows;
};

std::vector<int> pass_sizes(int t, int group_rows, int cap) {
    std::vector<int> sizes;
    while (t > 0) {
        if (t >= cap) {
            sizes.push_back(cap);
            t -= cap;
            continue;
        }
        const int padded = std::min(static_cast<int>(std::bit_ceil(static_cast<unsigned>(t))), cap);
        if (static_cast<double>(padded - t) * group_rows * 0.672 <= 65.6) {
            sizes.push_back(padded);
            break;
        }
        const int floor = static_cast<int>(std::bit_floor(static_cast<unsigned>(t)));
        sizes.push_back(floor);
        t -= floor;
    }
    return sizes;
}

PrefillPass make_pass(
    int R,
    std::span<const Group> groups,
    int padded,
    int group_rows,
    const HotPick* first,
    const std::vector<std::uint32_t>& rank) {
    PrefillPass p;
    p.group_rows = group_rows;
    p.groups = padded;
    const auto rows = static_cast<std::size_t>(p.rows());
    p.gather.assign(rows, 0);
    p.weights.assign(rows, 0.0F);
    p.slots.assign(static_cast<std::size_t>(p.groups), groups.front().slot);
    p.targets.assign(rows, ttiom::ops::skip_row);
    for (std::size_t g = 0; g < groups.size(); ++g) {
        p.slots[g] = groups[g].slot;
        for (std::size_t i = 0; i < groups[g].picks.size(); ++i) {
            const HotPick& pick = *groups[g].picks[i];
            const std::size_t at = (g * static_cast<std::size_t>(group_rows)) + i;
            p.gather[at] = static_cast<std::uint32_t>(pick.row);
            p.weights[at] = pick.weight;
            p.targets[at] = (rank[static_cast<std::size_t>(&pick - first)] * static_cast<std::uint32_t>(R)) +
                            static_cast<std::uint32_t>(pick.row);
        }
    }
    return p;
}

std::vector<PrefillPass> prefill_passes(int slots, int R, int k, std::span<const HotPick> picks) {
    check_picks(slots, R, picks);
    std::map<std::int16_t, std::vector<const HotPick*>> by_slot;
    std::map<std::int32_t, std::vector<const HotPick*>> by_row;
    for (const HotPick& p : picks) {
        std::vector<const HotPick*>& row = by_row[p.row];
        if (static_cast<int>(row.size()) == k) {
            throw std::invalid_argument("reference prefill_passes");
        }
        row.push_back(&p);
        by_slot[p.slot].push_back(&p);
    }
    std::vector<std::uint32_t> rank(picks.size());
    for (auto& [row, list] : by_row) {
        std::sort(list.begin(), list.end(), [](const HotPick* a, const HotPick* b) { return a->slot < b->slot; });
        for (std::size_t q = 0; q < list.size(); ++q) {
            rank[static_cast<std::size_t>(list[q] - picks.data())] = static_cast<std::uint32_t>(q);
        }
    }
    constexpr std::array<int, 3> kBuckets{128, 64, 32};
    std::array<std::vector<Group>, 3> buckets;
    const auto add = [&](std::uint16_t slot, auto first, auto last, int mg) {
        const auto b = static_cast<std::size_t>(std::find(kBuckets.begin(), kBuckets.end(), mg) - kBuckets.begin());
        buckets[b].push_back({slot, {first, last}, mg});
    };
    for (auto& [slot, list] : by_slot) {
        std::sort(list.begin(), list.end(), [](const HotPick* a, const HotPick* b) { return a->row < b->row; });
        const auto s = static_cast<std::uint16_t>(slot);
        const int c = static_cast<int>(list.size());
        auto at = list.begin();
        for (int i = 0; i < c / 128; ++i, at += 128) {
            add(s, at, at + 128, 128);
        }
        const int r = c % 128;
        if (r == 0) {
            continue;
        }
        if (r <= 32) {
            add(s, at, list.end(), 32);
        } else if (r <= 64) {
            add(s, at, list.end(), 64);
        } else if (r <= 96) {
            add(s, at, at + 64, 64);
            add(s, at + 64, list.end(), 32);
        } else {
            add(s, at, list.end(), 128);
        }
    }
    std::vector<PrefillPass> passes;
    for (std::size_t b = 0; b < kBuckets.size(); ++b) {
        const std::vector<Group>& groups = buckets[b];
        const int mg = kBuckets[b];
        std::size_t at = 0;
        for (const int padded : pass_sizes(static_cast<int>(groups.size()), mg, std::min(slots, 2 * R / mg))) {
            const std::size_t n = std::min(static_cast<std::size_t>(padded), groups.size() - at);
            passes.push_back(make_pass(R, std::span(groups).subspan(at, n), padded, mg, picks.data(), rank));
            at += n;
        }
    }
    return passes;
}

}  // namespace legacy

bool same_pass(const ttiom::devexp::PrefillPass& a, const ttiom::devexp::PrefillPass& b) {
    return a.groups == b.groups && a.group_rows == b.group_rows && a.gather == b.gather && a.slots == b.slots &&
           a.targets == b.targets && a.weights.size() == b.weights.size() &&
           std::memcmp(a.weights.data(), b.weights.data(), a.weights.size() * sizeof(float)) == 0;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("bf16 rounds to nearest even") {
        CHECK(float_to_bf16(1.0F) == 0x3F80);
        CHECK(float_to_bf16(std::bit_cast<float>(0x3F808000U)) == 0x3F80);  // tie, even below
        CHECK(float_to_bf16(std::bit_cast<float>(0x3F818000U)) == 0x3F82);  // tie, even above
        CHECK(float_to_bf16(std::bit_cast<float>(0x3F808001U)) == 0x3F81);
        CHECK(float_to_bf16(-0.0F) == 0x8000);
    }

    TEST_CASE("emulation against a direct fp32 reference on tiny slots") {
        const int dim = 64;
        const int inter = 64;
        std::mt19937 rng(2);
        // Scaled so that gate and up reach past the clamp at 10 for some outputs.
        auto scaled = [&](int rows, int cols, float by) {
            std::vector<float> w = exact_weights(rows, cols, rng);
            for (float& v : w) {
                v *= by;
            }
            return w;
        };
        const std::vector<float> w1 = scaled(inter, dim, 64.0F);
        const std::vector<float> w3 = scaled(inter, dim, 64.0F);
        const std::vector<float> w2 = scaled(dim, inter, 1.0F);
        const std::vector<float> x = small_x(3, dim, rng);
        {
            // The experts from their Coded Form pages, as the device reads them.
            const Expert e{
                decode_coded(pack_coded(w1, inter, dim), inter, dim),
                decode_coded(pack_coded(w3, inter, dim), inter, dim),
                decode_coded(pack_coded(w2, dim, inter), dim, inter)};
            // Expert 3 rotated by 32 rows of gate, up and down: another expert.
            const Expert other{e.gate.shifted(32), e.up.shifted(32), e.down.shifted(32)};
            const std::vector<Pick> picks{{2, 9, 0.5F, &other}, {0, 3, 0.25F, &e}, {2, 3, 1.5F, &e}};
            const std::vector<float> got = pick_outputs(x, picks, dim);
            REQUIRE(got.size() == 3 * static_cast<std::size_t>(dim));

            auto rotated = [&](const std::vector<float>& w, int rows, int cols) {
                std::vector<float> r(w.size());
                for (int n = 0; n < rows; ++n) {
                    std::copy_n(
                        &w[static_cast<std::size_t>((n + 32) % rows) * cols],
                        cols,
                        &r[static_cast<std::size_t>(n) * cols]);
                }
                return r;
            };
            std::vector<std::vector<float>> want;
            for (const Pick& p : picks) {
                const std::vector<float> xr(
                    x.begin() + static_cast<std::ptrdiff_t>(p.row) * dim,
                    x.begin() + static_cast<std::ptrdiff_t>(p.row + 1) * dim);
                want.push_back(
                    p.ffn == &e ? reference(xr, w1, w3, w2, dim, inter, p.weight)
                                : reference(
                                      xr,
                                      rotated(w1, inter, dim),
                                      rotated(w3, inter, dim),
                                      rotated(w2, dim, inter),
                                      dim,
                                      inter,
                                      p.weight));
            }
            for (std::size_t i = 0; i < picks.size(); ++i) {
                const auto at = static_cast<std::ptrdiff_t>(i) * dim;
                const std::vector<float> g(got.begin() + at, got.begin() + at + dim);
                CHECK(rel_l2(g, want[i]) < 1e-6);
            }
            // Row 2 adds expert 3 before expert 9; row 1 has no picks.
            const std::vector<float> sums = row_sums(3, picks, got, dim);
            for (int n = 0; n < dim; ++n) {
                CHECK(sums[dim + n] == 0.0F);
                CHECK(sums[n] == 0.0F + got[dim + n]);
                CHECK(sums[2 * dim + n] == (0.0F + got[2 * dim + n]) + got[n]);
            }
        }
    }

    TEST_CASE("scan tables: the mask and the per (slot, row) weights") {
        const std::vector<ttiom::HotPick> picks{{0, 40, 3, 0.25F}, {5, 7, 1, 0.5F}, {0, 7, 1, 1.5F}};
        const auto t = ttiom::devexp::scan_tables(4, picks);
        CHECK(t.mask == std::vector<float>{0.0F, 1.0F, 0.0F, 1.0F});
        REQUIRE(t.weights.size() == 4 * 32);
        CHECK(t.weights[3 * 32 + 0] == 0.25F);
        CHECK(t.weights[1 * 32 + 5] == 0.5F);
        CHECK(t.weights[1 * 32 + 0] == 1.5F);
        CHECK(std::count(t.weights.begin(), t.weights.end(), 0.0F) == 4 * 32 - 3);
        const auto none = ttiom::devexp::scan_tables(4, {});
        CHECK(none.mask == std::vector<float>(4, 0.0F));
        CHECK(ttiom::devexp::scan_tables(0, {}).mask.empty());
    }

    TEST_CASE("scan stage: only changed tables are written; an unchanged layer, and one without picks, writes none") {
        using ttiom::HotPick;
        using ttiom::devexp::ScanStage;
        ScanStage stage(4);
        // The device tables start zero-filled: no picks is no change.
        CHECK(stage.update({}) == ScanStage::Changed{.mask = false, .weights = false});
        CHECK(stage.mask_bits() == std::vector<std::uint16_t>(4, 0));
        const std::vector<HotPick> picks{{0, 40, 3, 0.25F}, {5, 7, 1, 0.5F}};
        CHECK(stage.update(picks) == ScanStage::Changed{.mask = true, .weights = true});
        CHECK(stage.mask_bits() == std::vector<std::uint16_t>{0, 0x3F80, 0, 0x3F80});  // bf16 1.0
        CHECK(stage.update(picks) == ScanStage::Changed{.mask = false, .weights = false});
        // The same slots with another weight: the mask stays.
        const std::vector<HotPick> reweighted{{0, 40, 3, 0.75F}, {5, 7, 1, 0.5F}};
        CHECK(stage.update(reweighted) == ScanStage::Changed{.mask = false, .weights = true});
        // Back to no picks: both tables return to zero, the tiles included.
        CHECK(stage.update({}) == ScanStage::Changed{.mask = true, .weights = true});
        CHECK(std::all_of(stage.weight_tiles().begin(), stage.weight_tiles().end(), [](float w) { return w == 0.0F; }));
        // A weight of -0 differs from +0 by its bits.
        CHECK(stage.update(std::vector<HotPick>{{2, 1, 0, -0.0F}}).weights);
        CHECK_THROWS_AS(stage.update(std::vector<HotPick>{{0, 1, 4, 1.0F}}), std::invalid_argument);
        CHECK(ScanStage(0).update({}) == ScanStage::Changed{.mask = false, .weights = false});
    }

    TEST_CASE("scan stage: the weight tiles are the bytes TTNN's [1, S, 32, 1] fp32 TILE tensor holds") {
        using ttiom::HotPick;
        namespace mt = tt::tt_metal;
        constexpr int S = 3;
        std::vector<HotPick> picks;
        picks.reserve(32);
        for (int r = 0; r < 32; ++r) {
            picks.push_back({r, 1, static_cast<std::int16_t>(r % S), 0.5F + static_cast<float>(r)});
        }
        ttiom::devexp::ScanStage stage(S);
        stage.update(picks);
        const auto table = ttiom::devexp::scan_tables(S, picks);
        const mt::TensorSpec spec(
            ttnn::Shape({1, S, 32, 1}),
            mt::TensorLayout(ttnn::DataType::FLOAT32, mt::PageConfig(ttnn::Layout::TILE), mt::MemoryConfig{}));
        const ttnn::Tensor host = ttnn::Tensor::from_vector(table.weights, spec);
        const auto bytes = mt::host_buffer::get_as<float>(host);
        REQUIRE(bytes.size() == stage.weight_tiles().size());
        CHECK(std::equal(bytes.begin(), bytes.end(), stage.weight_tiles().begin()));
    }

    TEST_CASE("compact groups: smallest bucket >= distinct where the layer has it, else the scan") {
        using ttiom::devexp::compact_bucket_count;
        using ttiom::devexp::compact_groups;
        using ttiom::devexp::compact_variant;
        using ttiom::devexp::kCompactBuckets;
        using ttiom::devexp::kMaxCompactGroups;
        using ttiom::devexp::max_compact_groups;
        CHECK(kCompactBuckets == std::array<int, 5>{8, 16, 32, 64, 128});
        CHECK(kMaxCompactGroups == 128);

        // Bucket count and largest bucket by layer slot count.
        CHECK(compact_bucket_count(0, true) == 0);
        CHECK(compact_bucket_count(8, true) == 0);
        CHECK(compact_bucket_count(9, true) == 1);
        CHECK(compact_bucket_count(16, true) == 1);
        CHECK(compact_bucket_count(17, true) == 2);
        CHECK(compact_bucket_count(32, true) == 2);
        CHECK(compact_bucket_count(33, true) == 3);
        CHECK(compact_bucket_count(64, true) == 3);
        CHECK(compact_bucket_count(65, true) == 4);
        CHECK(compact_bucket_count(128, true) == 4);
        CHECK(compact_bucket_count(129, true) == 5);
        CHECK(compact_bucket_count(256, true) == 5);
        CHECK(compact_bucket_count(256, false) == 0);

        CHECK(max_compact_groups(8, true) == 0);
        CHECK(max_compact_groups(9, true) == 8);
        CHECK(max_compact_groups(17, true) == 16);
        CHECK(max_compact_groups(33, true) == 32);
        CHECK(max_compact_groups(65, true) == 64);
        CHECK(max_compact_groups(129, true) == 128);
        CHECK(max_compact_groups(256, true) == 128);
        CHECK(max_compact_groups(256, false) == 0);

        // Smallest bucket >= distinct for 1 .. 128 on a 256-slot layer.
        int prev = 0;
        for (std::size_t i = 0; i < kCompactBuckets.size(); ++i) {
            const int G = kCompactBuckets[i];
            for (int distinct = prev + 1; distinct <= G; ++distinct) {
                CAPTURE(G);
                CAPTURE(distinct);
                CHECK(compact_groups(distinct, 256, true) == G);
                CHECK(compact_variant(distinct, 256, true) == static_cast<int>(i) + 1);
                CHECK(compact_groups(distinct, G + 1, true) == G);
                CHECK(compact_variant(distinct, G + 1, true) == static_cast<int>(i) + 1);
                // slots <= G: this bucket does not exist for the layer, and no larger bucket fits either.
                CHECK(compact_groups(distinct, G, true) == 0);
                CHECK(compact_variant(distinct, G, true) == 0);
                CHECK(compact_groups(distinct, 256, false) == 0);
                CHECK(compact_variant(distinct, 256, false) == 0);
            }
            prev = G;
        }
        CHECK(compact_groups(0, 256, true) == 0);  // no Hot pick: no picked slot to pad with
        CHECK(compact_variant(0, 256, true) == 0);
        CHECK(compact_groups(129, 256, true) == 0);  // more than kMaxCompactGroups distinct slots
        CHECK(compact_variant(129, 256, true) == 0);
        CHECK(compact_groups(256, 256, true) == 0);
        CHECK(compact_groups(4, 0, true) == 0);

        // distinct_slots: exact up to kMaxCompactGroups, capped at kMaxCompactGroups + 1.
        CHECK(ttiom::devexp::distinct_slots({}) == 0);
        CHECK(
            ttiom::devexp::distinct_slots(
                std::vector<ttiom::HotPick>{{0, 1, 5, 1.0F}, {3, 1, 5, 1.0F}, {3, 2, 2, 1.0F}}) == 2);
        std::vector<ttiom::HotPick> many;
        for (int s = 0; s < 200; ++s) {
            many.push_back({s % 32, static_cast<std::int16_t>(s), static_cast<std::int16_t>(199 - s), 1.0F});
            many.push_back({(s + 1) % 32, static_cast<std::int16_t>(s), static_cast<std::int16_t>(199 - s), 0.5F});
        }
        CHECK(ttiom::devexp::distinct_slots(many) == kMaxCompactGroups + 1);
        for (const int n : {1, 8, 9, 16, 32, 64, 128, 129}) {
            std::vector<ttiom::HotPick> exact;
            for (int s = 0; s < n; ++s) {
                exact.push_back({s % 32, 1, static_cast<std::int16_t>(s * 2), 1.0F});
                exact.push_back({(s + 1) % 32, 1, static_cast<std::int16_t>(s * 2), 0.5F});
            }
            CHECK(ttiom::devexp::distinct_slots(exact) == std::min(n, kMaxCompactGroups + 1));
        }
        // Fallback path for slots >= 512.
        std::vector<ttiom::HotPick> high_slots;
        for (int s = 0; s < 140; ++s) {
            high_slots.push_back({s % 32, 1, static_cast<std::int16_t>(600 + s), 1.0F});
        }
        CHECK(ttiom::devexp::distinct_slots(high_slots) == kMaxCompactGroups + 1);
        high_slots.resize(20);
        high_slots.push_back({0, 1, 605, 0.5F});  // duplicate
        CHECK(ttiom::devexp::distinct_slots(high_slots) == 20);
    }

    TEST_CASE("compact stage: idx are the picked slots ascending, padded with the last; weights per (group, row)") {
        using ttiom::HotPick;
        using ttiom::devexp::CompactStage;
        for (const int G : ttiom::devexp::kCompactBuckets) {
            CAPTURE(G);
            const int slots = G + 8;
            CompactStage stage(slots, G);
            CHECK(stage.groups() == G);
            CHECK(stage.idx() == std::vector<std::uint16_t>(static_cast<std::size_t>(G), 0));  // as allocated
            REQUIRE(stage.weight_tiles().size() == static_cast<std::size_t>(G) * 32 * 32);
            const std::vector<HotPick> picks{{0, 40, 11, 0.25F}, {5, 7, 3, 0.5F}, {0, 7, 3, 1.5F}, {17, 9, 6, 2.0F}};
            CHECK(stage.update(picks) == CompactStage::Changed{.idx = true, .weights = true});
            std::vector<std::uint16_t> want_idx(static_cast<std::size_t>(G), 11);
            want_idx[0] = 3;
            want_idx[1] = 6;
            want_idx[2] = 11;
            CHECK(stage.idx() == want_idx);
            const auto at = [&](std::size_t g, std::size_t r) {
                return stage.weight_tiles()[(g * 32 * 32) + (r < 16 ? r * 16 : 512 + ((r - 16) * 16))];
            };
            CHECK(at(0, 5) == 0.5F);
            CHECK(at(0, 0) == 1.5F);
            CHECK(at(1, 17) == 2.0F);
            CHECK(at(2, 0) == 0.25F);
            CHECK(
                std::count(stage.weight_tiles().begin(), stage.weight_tiles().end(), 0.0F) ==
                static_cast<std::ptrdiff_t>(stage.weight_tiles().size()) - 4);
            CHECK(stage.update(picks) == CompactStage::Changed{.idx = false, .weights = false});
            // The same slots, another row: the weights only.
            const std::vector<HotPick> moved{{1, 40, 11, 0.25F}, {5, 7, 3, 0.5F}, {0, 7, 3, 1.5F}, {17, 9, 6, 2.0F}};
            CHECK(stage.update(moved) == CompactStage::Changed{.idx = false, .weights = true});
            CHECK(at(2, 0) == 0.0F);
            CHECK(at(2, 1) == 0.25F);
            // Exactly G slots: no padding.
            std::vector<HotPick> full;
            std::vector<std::uint16_t> full_idx;
            for (int s = 0; s < G; ++s) {
                full.push_back({s % 32, 1, static_cast<std::int16_t>(slots - 1 - s), 1.0F});
                full_idx.push_back(static_cast<std::uint16_t>(slots - G + s));
            }
            CHECK(stage.update(full).idx);
            CHECK(stage.idx() == full_idx);
        }
    }

    TEST_CASE("compact stage with the padding index: padding groups and the allocation take 0xFFFF") {
        using ttiom::HotPick;
        using ttiom::devexp::CompactStage;
        constexpr std::uint16_t kPad = ttiom::devexp::kCompactPad;
        for (const int G : ttiom::devexp::kCompactBuckets) {
            CAPTURE(G);
            const int slots = G + 8;
            CompactStage stage(slots, G, true);
            CHECK(stage.idx() == std::vector<std::uint16_t>(static_cast<std::size_t>(G), kPad));
            const std::vector<HotPick> picks{{0, 40, 11, 0.25F}, {5, 7, 3, 0.5F}, {17, 9, 6, 2.0F}};
            CHECK(stage.update(picks) == CompactStage::Changed{.idx = true, .weights = true});
            std::vector<std::uint16_t> want_idx(static_cast<std::size_t>(G), kPad);
            want_idx[0] = 3;
            want_idx[1] = 6;
            want_idx[2] = 11;
            CHECK(stage.idx() == want_idx);
            std::vector<HotPick> full;
            std::vector<std::uint16_t> full_idx;
            for (int s = 0; s < G; ++s) {
                full.push_back({s % 32, 1, static_cast<std::int16_t>(s), 1.0F});
                full_idx.push_back(static_cast<std::uint16_t>(s));
            }
            CHECK(stage.update(full).idx);
            CHECK(stage.idx() == full_idx);
        }
    }

    TEST_CASE("compact stage refuses 0 or more than G distinct slots and bad picks, before any change") {
        using ttiom::HotPick;
        using ttiom::devexp::CompactStage;
        CHECK_THROWS_AS(CompactStage(16, 0), std::invalid_argument);
        for (const int G : ttiom::devexp::kCompactBuckets) {
            CAPTURE(G);
            const int slots = G + 8;
            CompactStage stage(slots, G);
            const std::vector<HotPick> one{{2, 1, 4, 1.0F}};
            stage.update(one);
            std::vector<HotPick> too_many;
            for (int s = 0; s < G + 1; ++s) {
                too_many.push_back({s % 32, 1, static_cast<std::int16_t>(s), 1.0F});
            }
            CHECK_THROWS_AS(stage.update(too_many), std::invalid_argument);
            CHECK_THROWS_AS(stage.update({}), std::invalid_argument);
            CHECK_THROWS_AS(
                stage.update(std::vector<HotPick>{{0, 1, static_cast<std::int16_t>(slots), 1.0F}}),
                std::invalid_argument);
            CHECK_THROWS_AS(stage.update(std::vector<HotPick>{{32, 1, 1, 1.0F}}), std::invalid_argument);
            CHECK(stage.idx() == std::vector<std::uint16_t>(static_cast<std::size_t>(G), 4));
            CHECK(stage.update(one) == CompactStage::Changed{.idx = false, .weights = false});
        }
    }

    TEST_CASE("compact stage: the weight tiles are the bytes TTNN's [1, G, 32, 1] fp32 TILE tensor holds") {
        using ttiom::HotPick;
        namespace mt = tt::tt_metal;
        for (const int G : ttiom::devexp::kCompactBuckets) {
            CAPTURE(G);
            const int used_count = std::max(1, G - 3);
            std::vector<HotPick> picks;
            std::vector<float> want(static_cast<std::size_t>(G) * 32, 0.0F);  // [group, row]
            for (int g = 0; g < used_count; ++g) {
                const int r = g % 32;
                const float w = 0.5F + static_cast<float>(g);
                picks.push_back({r, 1, static_cast<std::int16_t>(2 * g + 1), w});
                want[(static_cast<std::size_t>(g) * 32) + static_cast<std::size_t>(r)] = w;
            }
            ttiom::devexp::CompactStage stage(2 * used_count + 4, G);
            stage.update(picks);
            const mt::TensorSpec spec(
                ttnn::Shape({1, static_cast<std::uint32_t>(G), 32, 1}),
                mt::TensorLayout(ttnn::DataType::FLOAT32, mt::PageConfig(ttnn::Layout::TILE), mt::MemoryConfig{}));
            const ttnn::Tensor host = ttnn::Tensor::from_vector(want, spec);
            const auto bytes = mt::host_buffer::get_as<float>(host);
            REQUIRE(bytes.size() == stage.weight_tiles().size());
            CHECK(std::equal(bytes.begin(), bytes.end(), stage.weight_tiles().begin()));
        }
    }

    TEST_CASE("CompactStage::invalidate forces the next identical update to rewrite idx and weights") {
        using ttiom::HotPick;
        using ttiom::devexp::CompactStage;
        for (const bool pad_index : {false, true}) {
            for (const int G : ttiom::devexp::kCompactBuckets) {
                CAPTURE(pad_index);
                CAPTURE(G);
                CompactStage stage(G + 8, G, pad_index);
                const std::vector<HotPick> picks{{0, 40, 11, 0.25F}, {5, 7, 3, 0.5F}, {0, 7, 3, 1.5F}};
                REQUIRE(stage.update(picks) == CompactStage::Changed{.idx = true, .weights = true});
                REQUIRE(stage.update(picks) == CompactStage::Changed{.idx = false, .weights = false});
                stage.invalidate();
                CHECK(stage.update(picks) == CompactStage::Changed{.idx = true, .weights = true});
                CHECK(stage.update(picks) == CompactStage::Changed{.idx = false, .weights = false});
            }
        }
    }

    TEST_CASE("picks outside the contract are refused") {
        using ttiom::HotPick;
        auto refused = [](const std::vector<HotPick>& picks) {
            try {
                ttiom::devexp::check_picks(4, 32, picks);
            } catch (const std::invalid_argument&) {
                return true;
            }
            return false;
        };
        CHECK(refused({{32, 1, 0, 1.0F}}));
        CHECK(refused({{-1, 1, 0, 1.0F}}));
        CHECK(refused({{0, 1, 4, 1.0F}}));
        CHECK(refused({{0, 1, -1, 1.0F}}));
        CHECK(refused({{0, 1, 2, 1.0F}, {0, 9, 2, 1.0F}}));
        CHECK(refused({{0, 1, 2, std::nanf("")}}));
        CHECK_FALSE(refused({{0, 1, 2, 1.0F}, {1, 1, 2, 1.0F}, {31, 5, 3, 0.0F}}));
    }

    TEST_CASE("pack_coded round trip: decode_coded gives the packed FP4 values bitwise, -0 as +0") {
        for (const auto [rows, cols] : {std::pair{kInter, kDim}, std::pair{kDim, kInter}}) {
            CAPTURE(rows);
            std::mt19937 rng(static_cast<unsigned>(rows));
            std::normal_distribution<float> normal(0.0F, 0.02F);
            std::vector<float> w(static_cast<std::size_t>(rows) * cols);
            for (float& v : w) {
                v = normal(rng);
            }
            round_fp4_per32(w);
            w[1] = -0.0F;
            std::fill_n(w.begin() + 64, 32, 0.0F);  // an all-zero block
            const Matrix got = decode_coded(pack_coded(w, rows, cols), rows, cols);
            std::size_t differ = 0;
            for (std::size_t i = 0; i < w.size(); ++i) {
                const float want = w[i] == 0.0F ? 0.0F : w[i];
                differ += std::bit_cast<std::uint32_t>((*got.data)[i]) != std::bit_cast<std::uint32_t>(want);
            }
            CHECK(differ == 0);
        }
    }

    TEST_CASE("pack_coded is the inverse of decode_coded on make_coded_pages' pages") {
        // An independent writer. Its blocks whose largest magnitude is below 4 (stored codes without 4 or 6) would
        // repack at another scale; at this shape and seed every block has one (probability ~(11/15)^32 per block).
        constexpr int kRows = 64, kCols = 128;
        const std::vector<std::byte> pages = make_coded_pages(kRows, kCols, 3);
        CHECK(pack_coded(*decode_coded(pages, kRows, kCols).data, kRows, kCols) == pages);
    }

    TEST_CASE("pack_coded refuses off-grid values and scales outside 3-252") {
        std::vector<float> w(std::size_t{64} * 32, 0.0F);
        w[0] = 6.0F;
        w[1] = 0.75F;  // the block's scale is 1: 0.75 is not E2M1
        CHECK_THROWS_AS(pack_coded(w, 32, 64), std::invalid_argument);
        w[1] = 0.5F;
        CHECK_NOTHROW(pack_coded(w, 32, 64));
        w[0] = 0x1p-124F * 6.0F;  // scale 2^-124: byte 3
        w[1] = 0.0F;
        CHECK_NOTHROW(pack_coded(w, 32, 64));
        w[0] = 0x1p-125F * 6.0F;  // byte 2
        CHECK_THROWS_AS(pack_coded(w, 32, 64), std::invalid_argument);
        w[0] = 0x1p125F * 6.0F;  // byte 252, the largest a finite fp32 block reaches
        CHECK_NOTHROW(pack_coded(w, 32, 64));
        w[0] = std::numeric_limits<float>::infinity();
        CHECK_THROWS_AS(pack_coded(w, 32, 64), std::invalid_argument);
        CHECK_THROWS_AS(pack_coded(w, 32, 32), std::invalid_argument);
    }

    TEST_CASE("prefill passes: groups, padding and the one target table") {
        using ttiom::HotPick;
        using ttiom::ops::skip_row;
        const std::vector<HotPick> picks{{5, 70, 2, 0.5F}, {1, 70, 2, 0.25F}, {1, 9, 0, 0.75F}};
        const auto passes = ttiom::devexp::prefill_passes(4, 128, 6, picks);
        REQUIRE(passes.size() == 1);
        const auto& p = passes[0];
        CHECK(p.groups == 2);
        CHECK(p.group_rows == 32);
        CHECK(p.slots == std::vector<std::uint16_t>{0, 2});
        CHECK(p.gather[0] == 1);
        CHECK(p.gather[32] == 1);
        CHECK(p.gather[33] == 5);
        CHECK(p.weights[0] == 0.75F);
        CHECK(p.weights[32] == 0.25F);
        CHECK(p.weights[33] == 0.5F);
        CHECK(std::count(p.weights.begin(), p.weights.end(), 0.0F) == 64 - 3);
        // One target a grouped row, q·R + row: row 1's slot 0 is its rank 0, its slot 2 its rank 1.
        REQUIRE(p.targets.size() == 64);
        CHECK(p.targets[0] == 1);
        CHECK(p.targets[32] == 128 + 1);
        CHECK(p.targets[33] == 5);
        CHECK(std::count(p.targets.begin(), p.targets.end(), skip_row) == 64 - 3);
        CHECK(ttiom::devexp::prefill_passes(4, 128, 6, {}).empty());
    }

    TEST_CASE("prefill passes refuse a row with more than 6 picks: the tables hold 6 per row") {
        std::vector<ttiom::HotPick> picks;
        picks.reserve(6);
        for (std::int16_t s = 0; s < 6; ++s) {
            picks.push_back({3, s, s, 0.1F});
        }
        CHECK(ttiom::devexp::prefill_passes(8, 128, 6, picks).size() == 1);
        picks.push_back({3, 6, 6, 0.1F});
        CHECK_THROWS_AS(ttiom::devexp::prefill_passes(8, 128, 6, picks), std::invalid_argument);
    }

    TEST_CASE("prefill passes: a slot's rows become 128-row pieces and one remainder of its size class") {
        using ttiom::HotPick;
        std::vector<HotPick> picks;
        picks.reserve(400);
        for (int r = 0; r < 300; ++r) {
            picks.push_back({r, 1, 1, 1.0F});  // slot 1: 128 + 128 + 44 rows → two 128 pieces and a 64
        }
        picks.push_back({7, 2, 0, 1.0F});  // slot 0: one row → a 32
        for (int r = 0; r < 70; ++r) {
            picks.push_back({r, 3, 2, 1.0F});  // slot 2: 70 rows → a 64 and a 32
        }
        const int R = 320;
        const auto passes = ttiom::devexp::prefill_passes(3, R, 6, picks);
        // Buckets by Mg, the largest first, each in ascending slot order; at most min(slots, 2R / Mg) = 3 groups a
        // pass.
        REQUIRE(passes.size() == 3);
        CHECK(passes[0].group_rows == 128);
        CHECK(passes[0].slots == std::vector<std::uint16_t>{1, 1});
        CHECK(passes[1].group_rows == 64);
        CHECK(passes[1].slots == std::vector<std::uint16_t>{1, 2});
        CHECK(passes[2].group_rows == 32);
        CHECK(passes[2].slots == std::vector<std::uint16_t>{0, 2});
        for (const auto& p : passes) {
            CHECK(p.rows() <= 2 * R);
        }
        CHECK(passes[1].gather[43] == 299);      // slot 1's remainder: rows 256 .. 299
        CHECK(passes[1].weights[44] == 0.0F);    // padding
        CHECK(passes[1].gather[64 + 63] == 63);  // slot 2's first 64 rows, then rows 64 .. 69 at Mg 32
        CHECK(passes[2].gather[32 + 5] == 69);
        CHECK(passes[2].targets[32 + 6] == ttiom::ops::skip_row);
        // Row 7 is slot 0's rank 0 (pass 2) and slot 1's rank 1 (pass 0), slot 2's rank 2 (pass 1).
        CHECK(passes[2].targets[0] == 7);
        CHECK(passes[0].targets[7] == R + 7);
        CHECK(passes[1].targets[64 + 7] == (2 * R) + 7);
        // A pass of 2R = 128 rows at Mg 128 holds one group.
        const auto narrow =
            ttiom::devexp::prefill_passes(8, 64, 6, std::vector<HotPick>{{0, 1, 1, 1.0F}, {0, 2, 2, 1.0F}});
        CHECK(narrow.size() == 1);  // two 1-row groups at Mg 32: 4 groups fit
        std::vector<HotPick> full;  // three 64-row groups: two fill 2R = 128 rows
        for (int r = 0; r < 64; ++r) {
            for (std::int16_t slot = 1; slot <= 3; ++slot) {
                full.push_back({r, slot, slot, 1.0F});
            }
        }
        const auto split = ttiom::devexp::prefill_passes(8, 64, 6, full);
        REQUIRE(split.size() == 2);
        CHECK(split[0].group_rows == 64);
        CHECK(split[0].groups == 2);
        CHECK(split[1].groups == 1);
        CHECK(split[1].targets[0] == 2 * 64 + 0);  // the rows' third pick, in pass 1, is their rank 2
    }

    TEST_CASE("prefill passes: size classes at their edges") {
        using ttiom::HotPick;
        // Per slot s its rows, and the Mg of the groups it should give.
        const std::vector<std::pair<int, std::vector<int>>> cases{
            {1, {32}},
            {32, {32}},
            {33, {64}},
            {64, {64}},
            {65, {64, 32}},
            {96, {64, 32}},
            {97, {128}},
            {128, {128}},
            {129, {128, 32}},
            {256, {128, 128}},
            {300, {128, 128, 64}}};
        for (const auto& [count, want] : cases) {
            CAPTURE(count);
            std::vector<HotPick> picks;
            for (int r = 0; r < count; ++r) {
                picks.push_back({r, 0, 0, 1.0F});
            }
            std::vector<int> got;
            for (const auto& p : ttiom::devexp::prefill_passes(1, 2048, 8, picks)) {
                for (int g = 0; g < p.groups; ++g) {
                    got.push_back(p.group_rows);
                }
            }
            CHECK(got == want);
        }
    }

    TEST_CASE("prefill passes: a bucket's tail is one padded pass or splits off powers of two, by the cost rule") {
        using ttiom::HotPick;
        // t one-row slots of a 256-slot layer at R 2,048: all Mg 32, cap min(256, 4096 / 32) = 128.
        const auto sizes = [](int t) {
            std::vector<HotPick> picks;
            for (int s = 0; s < t; ++s) {
                picks.push_back({s, static_cast<std::int16_t>(s), static_cast<std::int16_t>(s), 1.0F});
            }
            std::vector<int> n;
            for (const auto& p : ttiom::devexp::prefill_passes(256, 2048, 8, picks)) {
                CHECK(p.group_rows == 32);
                n.push_back(p.groups);
            }
            return n;
        };
        CHECK(sizes(3) == std::vector<int>{4});            // one padding group (32 rows) costs less than a pass
        CHECK(sizes(100) == std::vector<int>{64, 32, 4});  // 28 padding groups would cost more than a pass
        CHECK(sizes(128) == std::vector<int>{128});
        CHECK(sizes(200) == std::vector<int>{128, 64, 8});
    }

    TEST_CASE("prefill passes stay within max_prefill_rows") {
        std::mt19937 rng(9);
        for (const auto [slots, R] : {std::pair{8, 128}, std::pair{33, 2048}, std::pair{1, 2048}, std::pair{14, 256}}) {
            CAPTURE(slots);
            CAPTURE(R);
            for (int trial = 0; trial < 5; ++trial) {
                std::vector<ttiom::HotPick> picks;
                std::uniform_int_distribution<int> slot(0, slots - 1);
                std::uniform_int_distribution<int> count(0, std::min(6, slots));
                for (int r = 0; r < R; ++r) {
                    std::vector<int> used;
                    const int k = trial == 0 ? std::min(6, slots) : count(rng);
                    while (static_cast<int>(used.size()) < k) {
                        const int s = slot(rng);
                        if (std::find(used.begin(), used.end(), s) == used.end()) {
                            used.push_back(s);
                            picks.push_back({r, static_cast<std::int16_t>(s), static_cast<std::int16_t>(s), 1.0F});
                        }
                    }
                }
                std::size_t rows = 0;
                std::size_t grouped = 0;
                const auto passes = ttiom::devexp::prefill_passes(slots, R, 6, picks);
                for (const auto& p : passes) {
                    rows += p.rows();
                    grouped += p.targets.size() - std::count(p.targets.begin(), p.targets.end(), ttiom::ops::skip_row);
                }
                CHECK(grouped == picks.size());
                CHECK(rows <= ttiom::devexp::max_prefill_rows(slots, R, 6));
                CHECK(passes.size() <= ttiom::devexp::max_prefill_passes(slots, R, 6));
            }
        }
    }

    TEST_CASE("prefill passes at the Models' shapes: coverage, the shape family, the bounds and the padding") {
        struct Shape {
            const char* model;
            int slots, k;
            // Padded / valid grouped rows at most (uniform, skewed). Qwen: Spec § Tests' bound, set from the real
            // chunk (runs-log.md step 1: 2.30 before). 26-slot k=6 shape on the same seeded routings, computed
            // once with the base's (c30cd186) prefill_passes: uniform 1.0859 / 1.0365, skewed 1.1667 / 1.0365 at
            // R 2,048 / 8,192 (Qwen's then: 2.0 / 1.25, 1.5 / 1.25).
            double uniform_2k, skewed_2k, uniform_8k, skewed_8k;
        };
        for (const Shape& m :
             {Shape{"qwen4", 256, 8, 1.35, 1.35, 1.35, 1.35}, Shape{"e26-k6", 26, 6, 1.0859, 1.1667, 1.0365, 1.0365}}) {
            for (const int R : {2048, 8192}) {
                for (const char* routing : {"uniform", "skewed", "one pick"}) {
                    CAPTURE(m.model);
                    CAPTURE(R);
                    CAPTURE(routing);
                    const std::vector<ttiom::HotPick> picks = model_routing(m.slots, m.k, R, routing);
                    const auto passes = ttiom::devexp::prefill_passes(m.slots, R, m.k, picks);
                    std::set<std::pair<int, int>> covered;  // (row, slot)
                    std::size_t rows = 0;
                    for (const auto& p : passes) {
                        const int cap = std::min(m.slots, 2 * R / p.group_rows);
                        CHECK((p.group_rows == 32 || p.group_rows == 64 || p.group_rows == 128));
                        CHECK(p.groups <= cap);
                        CHECK((std::has_single_bit(static_cast<unsigned>(p.groups)) || p.groups == cap));
                        CHECK(p.rows() <= 2 * R);
                        std::set<std::uint16_t> real_slots;
                        std::vector<int> padding_groups;
                        for (int g = 0; g < p.groups; ++g) {
                            int used = 0;
                            for (int i = 0; i < p.group_rows; ++i) {
                                const auto at = static_cast<std::size_t>((g * p.group_rows) + i);
                                if (p.targets[at] == ttiom::ops::skip_row) {
                                    CHECK(p.weights[at] == 0.0F);
                                    CHECK(p.gather[at] == 0);
                                    continue;
                                }
                                CHECK(i == used);  // a group's picks first, then its padding
                                ++used;
                                CHECK(covered.emplace(static_cast<int>(p.gather[at]), p.slots[g]).second);
                            }
                            // A piece of its size class: at most 31 padding rows.
                            CHECK((used == 0 || p.group_rows - used < 32));
                            if (used > 0) {
                                real_slots.insert(p.slots[g]);
                            } else {
                                padding_groups.push_back(p.slots[g]);
                            }
                        }
                        for (const int s : padding_groups) {
                            CHECK(real_slots.contains(static_cast<std::uint16_t>(s)));
                        }
                        rows += static_cast<std::size_t>(p.rows());
                    }
                    CHECK(covered.size() == picks.size());
                    CHECK(rows <= ttiom::devexp::max_prefill_rows(m.slots, R, m.k));
                    CHECK(passes.size() <= ttiom::devexp::max_prefill_passes(m.slots, R, m.k));
                    const double ratio = static_cast<double>(rows) / static_cast<double>(picks.size());
                    MESSAGE(
                        std::string(m.model) << " R " << R << " " << std::string(routing) << ": " << passes.size()
                                             << " passes, padded/valid " << ratio);
                    if (std::string(routing) == "uniform") {
                        CHECK(ratio <= (R == 2048 ? m.uniform_2k : m.uniform_8k));
                    } else if (std::string(routing) == "skewed") {
                        CHECK(ratio <= (R == 2048 ? m.skewed_2k : m.skewed_8k));
                    }
                }
            }
        }
    }

    // The combine's planes (007-QWEN4-35B/QWEN-PERF/FIXES/PREFILL-MOE-COMBINE): a pick of row r at rank q (its index
    // among r's picks by ascending slot, over all passes) targets row q·R + r of the [k·R, dim] combine buffer.
    TEST_CASE("prefill passes: each pick targets q·R + r, q its rank by ascending slot in its row") {
        std::mt19937 rng(17);
        const int slots = 14, R = 256, k = 6;
        std::vector<ttiom::HotPick> picks;
        std::map<int, std::vector<int>> row_slots;
        std::uniform_int_distribution<int> slot(0, slots - 1);
        for (int r = 0; r < R; ++r) {
            std::vector<int>& used = row_slots[r];
            while (static_cast<int>(used.size()) < k - (r % 3)) {
                const int s = slot(rng);
                if (std::find(used.begin(), used.end(), s) == used.end()) {
                    used.push_back(s);
                    picks.push_back({r, static_cast<std::int16_t>(s), static_cast<std::int16_t>(s), 0.5F});
                }
            }
            std::sort(used.begin(), used.end());
        }
        std::shuffle(picks.begin(), picks.end(), rng);
        const auto passes = ttiom::devexp::prefill_passes(slots, R, k, picks);
        REQUIRE(passes.size() > 1);
        std::size_t targeted = 0;
        for (const auto& p : passes) {
            REQUIRE(p.targets.size() == static_cast<std::size_t>(p.rows()));
            for (std::size_t j = 0; j < p.targets.size(); ++j) {
                if (p.targets[j] == ttiom::ops::skip_row) {
                    continue;
                }
                ++targeted;
                const int row = static_cast<int>(p.gather[j]);
                const int s = p.slots[j / static_cast<std::size_t>(p.group_rows)];
                const std::vector<int>& used = row_slots[row];
                const auto q = std::find(used.begin(), used.end(), s) - used.begin();
                REQUIRE(q < static_cast<std::ptrdiff_t>(used.size()));
                CHECK(p.targets[j] == static_cast<std::uint32_t>((q * R) + row));
            }
        }
        CHECK(targeted == picks.size());
    }

    TEST_CASE("prefill passes: a row's targets are distinct, padding rows are skip_row") {
        std::mt19937 rng(23);
        const int slots = 8, R = 128, k = 6;
        std::vector<ttiom::HotPick> picks;
        std::uniform_int_distribution<int> slot(0, slots - 1);
        for (int r = 0; r < R; ++r) {
            std::vector<int> used;
            while (static_cast<int>(used.size()) < 1 + (r % k)) {
                const int s = slot(rng);
                if (std::find(used.begin(), used.end(), s) == used.end()) {
                    used.push_back(s);
                    picks.push_back({r, static_cast<std::int16_t>(s), static_cast<std::int16_t>(s), 0.25F});
                }
            }
        }
        std::set<std::uint32_t> seen;
        for (const auto& p : ttiom::devexp::prefill_passes(slots, R, k, picks)) {
            for (std::size_t j = 0; j < p.targets.size(); ++j) {
                if (p.weights[j] == 0.0F) {  // padding: no pick has weight 0 here
                    CHECK(p.targets[j] == ttiom::ops::skip_row);
                } else {
                    CHECK(p.targets[j] < static_cast<std::uint32_t>(k * R));
                    CHECK(seen.insert(p.targets[j]).second);
                }
            }
        }
        CHECK(seen.size() == picks.size());
    }

    TEST_CASE("prefill passes: a row's picks over several passes take ranks 0, 1, ... by ascending slot") {
        // 64 rows on slots 5, 1, 3, 2 (given in that order): 64-row groups, two a pass (2R = 128): passes {1, 2} and
        // {3, 5}.
        const int R = 64;
        std::vector<ttiom::HotPick> picks;
        for (const std::int16_t s : {5, 1, 3, 2}) {
            for (int r = 0; r < R; ++r) {
                picks.push_back({r, s, s, 1.0F});
            }
        }
        const auto passes = ttiom::devexp::prefill_passes(8, R, 6, picks);
        REQUIRE(passes.size() == 2);
        CHECK(passes[0].slots == std::vector<std::uint16_t>{1, 2});
        CHECK(passes[1].slots == std::vector<std::uint16_t>{3, 5});
        for (const int r : {0, 10, 63}) {
            CAPTURE(r);
            const auto at = static_cast<std::size_t>(r);
            CHECK(passes[0].targets[at] == static_cast<std::uint32_t>(r));           // slot 1: rank 0
            CHECK(passes[0].targets[64 + at] == static_cast<std::uint32_t>(R + r));  // slot 2: rank 1
            CHECK(passes[1].targets[at] == static_cast<std::uint32_t>((2 * R) + r));
            CHECK(passes[1].targets[64 + at] == static_cast<std::uint32_t>((3 * R) + r));
        }
    }

    TEST_CASE("prefill passes: a row with fewer than k picks leaves its higher planes unwritten") {
        const int R = 128, k = 6;
        // Row 3: 2 picks; row 4: 6; row 9: none.
        std::vector<ttiom::HotPick> picks{{3, 6, 6, 1.0F}, {3, 2, 2, 1.0F}};
        for (std::int16_t s = 0; s < 6; ++s) {
            picks.push_back({4, s, s, 1.0F});
        }
        std::map<int, std::set<std::uint32_t>> planes;  // row -> ranks written
        for (const auto& p : ttiom::devexp::prefill_passes(8, R, k, picks)) {
            for (const std::uint32_t t : p.targets) {
                if (t != ttiom::ops::skip_row) {
                    planes[static_cast<int>(t % R)].insert(t / R);
                }
            }
        }
        CHECK(planes[3] == std::set<std::uint32_t>{0, 1});
        CHECK(planes[4] == std::set<std::uint32_t>{0, 1, 2, 3, 4, 5});
        CHECK(!planes.contains(9));
    }

    // ROUTE-OVERLAP: the planner (counting sorts, retained storage) gives today's passes bit for bit, one planner
    // over every call (stale scratch from a larger call must not leak into a smaller one).
    TEST_CASE("the planner's passes equal today's prefill_passes field by field") {
        using ttiom::HotPick;
        ttiom::devexp::PrefillPlanner planner;
        const auto same = [&](int slots, int R, int k, const std::vector<HotPick>& picks) {
            const std::vector<ttiom::devexp::PrefillPass> want = legacy::prefill_passes(slots, R, k, picks);
            const std::span<const ttiom::devexp::PrefillPass> got = planner.plan(slots, R, k, picks);
            REQUIRE(got.size() == want.size());
            for (std::size_t i = 0; i < want.size(); ++i) {
                CAPTURE(i);
                CHECK(same_pass(got[i], want[i]));
            }
            const auto wrapped = ttiom::devexp::prefill_passes(slots, R, k, picks);
            REQUIRE(wrapped.size() == want.size());
            for (std::size_t i = 0; i < want.size(); ++i) {
                CHECK(same_pass(wrapped[i], want[i]));
            }
        };
        struct Shape {
            const char* model;
            int slots, k;
            std::vector<int> rows;
        };
        for (const Shape& m : {Shape{"qwen4", 256, 8, {2048, 512}}, Shape{"e26-k6", 26, 6, {8192, 2048, 64}}}) {
            for (const int R : m.rows) {
                for (const char* routing : {"uniform", "skewed", "one pick"}) {
                    CAPTURE(m.model);
                    CAPTURE(R);
                    CAPTURE(routing);
                    std::vector<HotPick> picks = model_routing(m.slots, m.k, R, routing);
                    same(m.slots, R, m.k, picks);
                    // Rows with fewer picks (the Cold ones taken out), and the picks out of row order.
                    std::mt19937 rng(static_cast<unsigned>(R + m.slots));
                    std::bernoulli_distribution drop(0.3);
                    std::vector<HotPick> fewer;
                    for (const HotPick& p : picks) {
                        if (!drop(rng)) {
                            fewer.push_back(p);
                        }
                    }
                    same(m.slots, R, m.k, fewer);
                    std::shuffle(fewer.begin(), fewer.end(), rng);
                    same(m.slots, R, m.k, fewer);
                }
            }
        }
        same(256, 2048, 8, {});
    }

    TEST_CASE("the planner refuses what prefill_passes refuses, then plans again") {
        using ttiom::HotPick;
        ttiom::devexp::PrefillPlanner planner;
        const std::vector<HotPick> good{{0, 1, 1, 0.5F}, {3, 2, 2, 0.25F}};
        const std::vector<std::vector<HotPick>> bad{
            {{128, 1, 1, 0.5F}},                                   // row out of range
            {{-1, 1, 1, 0.5F}},                                    // negative row
            {{0, 1, 8, 0.5F}},                                     // slot out of range
            {{0, 1, -1, 0.5F}},                                    // negative slot
            {{0, 1, 1, std::nanf("")}},                            // non-finite weight
            {{0, 1, 1, std::numeric_limits<float>::infinity()}},   // non-finite weight
            {{0, 1, 1, 0.5F}, {2, 1, 1, 0.5F}, {0, 1, 1, 0.25F}},  // a duplicate
            {{0, 0, 0, 0.1F}, {0, 1, 1, 0.1F}, {0, 2, 2, 0.1F}},   // more than k = 2 picks a row
        };
        for (const auto& picks : bad) {
            CHECK_THROWS_AS((void)legacy::prefill_passes(8, 128, 2, picks), std::invalid_argument);
            CHECK_THROWS_AS((void)planner.plan(8, 128, 2, picks), std::invalid_argument);
            const auto got = planner.plan(8, 128, 2, good);
            const auto want = legacy::prefill_passes(8, 128, 2, good);
            REQUIRE(got.size() == want.size());
            CHECK(same_pass(got[0], want[0]));
        }
    }

    TEST_CASE("PrefillPlanner::pack writes flat tables and tiled weights bit for bit as prefill_passes") {
        using ttiom::HotPick;
        constexpr std::size_t kTile = 32;
        constexpr std::size_t kWeightAlign = 8 * kTile;  // 8 DRAM banks × 32 rows
        constexpr std::size_t kAlignment = 64;
        ttiom::devexp::PrefillPlanner planner;

        const auto check_pack = [&](int slots, int R, int k, const std::vector<HotPick>& picks) {
            const std::size_t table_rows = ttiom::devexp::max_prefill_rows(slots, R, k);
            const std::size_t pass_cap = ttiom::devexp::max_prefill_passes(slots, R, k);
            const std::size_t index_stride =
                ((static_cast<std::size_t>(slots) * 2 + kAlignment - 1) / kAlignment) * kAlignment / 2;
            const std::size_t weight_rows_cap = table_rows + (pass_cap * kWeightAlign);

            // Seed with non-zero sentinels in writable regions (non-col-0 of weight tiles stay 0.0F as allocated).
            std::vector<std::uint32_t> gather(table_rows, 0xDEADBEEFU);
            std::vector<std::uint32_t> target(table_rows, 0xCAFEBABEU);
            std::vector<std::uint16_t> index(pass_cap * index_stride, 0xBEEFU);
            std::vector<float> weights(weight_rows_cap / kTile * kTile * kTile, 0.0F);
            for (std::size_t row = 0; row < std::min<std::size_t>(weight_rows_cap, 4096); ++row) {
                const std::size_t in_tile = row % kTile;
                weights[(row / kTile * kTile * kTile) + (in_tile < 16 ? in_tile * 16 : 512 + ((in_tile - 16) * 16))] =
                    -99.0F;
            }

            const ttiom::devexp::PackTargets dst{
                .gather = gather,
                .target = target,
                .index = index,
                .weight_tiles = weights,
                .pass_cap = pass_cap,
                .index_stride = index_stride,
                .weight_align = kWeightAlign};
            const ttiom::devexp::PackResult got = planner.pack(slots, R, k, picks, dst);

            // Reference: prefill_passes() + HotExpertFfn::write_prefill's original packing.
            const std::vector<ttiom::devexp::PrefillPass> want = ttiom::devexp::prefill_passes(slots, R, k, picks);
            REQUIRE(got.passes.size() == want.size());
            std::size_t gather_at = 0;
            std::size_t weight_at = 0;
            for (std::size_t i = 0; i < want.size(); ++i) {
                const auto& w = want[i];
                const auto& g = got.passes[i];
                const auto rows = static_cast<std::size_t>(w.rows());
                CHECK(g.groups == w.groups);
                CHECK(g.group_rows == w.group_rows);
                CHECK(g.gather_offset == gather_at);
                CHECK(g.weight_offset == weight_at);
                CHECK(g.index_offset == i * index_stride);
                CHECK(std::equal(
                    w.gather.begin(), w.gather.end(), gather.begin() + static_cast<std::ptrdiff_t>(gather_at)));
                CHECK(std::equal(
                    w.targets.begin(), w.targets.end(), target.begin() + static_cast<std::ptrdiff_t>(gather_at)));
                CHECK(std::equal(
                    w.slots.begin(), w.slots.end(), index.begin() + static_cast<std::ptrdiff_t>(i * index_stride)));
                for (std::size_t j = 0; j < rows; ++j) {
                    const std::size_t row = weight_at + j;
                    const std::size_t in_tile = row % kTile;
                    const std::size_t at =
                        (row / kTile * kTile * kTile) + (in_tile < 16 ? in_tile * 16 : 512 + ((in_tile - 16) * 16));
                    CHECK(std::bit_cast<std::uint32_t>(weights[at]) == std::bit_cast<std::uint32_t>(w.weights[j]));
                }
                gather_at += rows;
                weight_at += ((rows + kWeightAlign - 1) / kWeightAlign) * kWeightAlign;
            }
            CHECK(got.gather_rows == gather_at);
            CHECK(got.weight_rows == weight_at);
        };

        for (const char* routing : {"uniform", "skewed", "one pick"}) {
            CAPTURE(routing);
            std::vector<HotPick> picks = model_routing(256, 8, 2048, routing);
            check_pack(256, 2048, 8, picks);
            // Partial rows (Cold picks removed) and shuffled order, reusing the same planner.
            std::mt19937 rng(20261214);
            std::bernoulli_distribution drop(0.35);
            std::vector<HotPick> partial;
            for (const HotPick& p : picks) {
                if (!drop(rng)) {
                    partial.push_back(p);
                }
            }
            std::shuffle(partial.begin(), partial.end(), rng);
            check_pack(256, 2048, 8, partial);
        }
        check_pack(256, 2048, 8, {});

        // Refusal cases: invalid picks and undersized target buffers leave destination untouched.
        std::vector<std::uint32_t> g(64, 7U), t(64, 8U);
        std::vector<std::uint16_t> idx(64, 9U);
        std::vector<float> wt(kWeightAlign / kTile * kTile * kTile, 0.0F);
        const ttiom::devexp::PackTargets small{
            .gather = g,
            .target = t,
            .index = idx,
            .weight_tiles = wt,
            .pass_cap = 1,
            .index_stride = 32,
            .weight_align = kWeightAlign};
        CHECK_THROWS_AS(
            (void)planner.pack(8, 128, 2, std::vector<HotPick>{{128, 1, 1, 0.5F}}, small), std::invalid_argument);
        // 3 slots of 1 row at R=128 → 4 groups × 32 = 128 rows > 64 capacity in `small`.
        const std::vector<HotPick> overflow{{0, 0, 0, 1.0F}, {0, 1, 1, 1.0F}, {1, 2, 2, 1.0F}};
        CHECK_THROWS_AS((void)planner.pack(8, 128, 2, overflow, small), std::logic_error);
        CHECK(g == std::vector<std::uint32_t>(64, 7U));
        CHECK(t == std::vector<std::uint32_t>(64, 8U));
        CHECK(idx == std::vector<std::uint16_t>(64, 9U));

        // index_stride smaller than a pass's padded group count (4 > 2) even though n_passes * index_stride <=
        // idx.size().
        std::vector<std::uint32_t> g2(128, 7U), t2(128, 8U);
        const ttiom::devexp::PackTargets narrow_stride{
            .gather = g2,
            .target = t2,
            .index = idx,
            .weight_tiles = wt,
            .pass_cap = 1,
            .index_stride = 2,
            .weight_align = kWeightAlign};
        CHECK_THROWS_AS((void)planner.pack(8, 128, 2, overflow, narrow_stride), std::logic_error);
        CHECK(g2 == std::vector<std::uint32_t>(128, 7U));
        CHECK(t2 == std::vector<std::uint32_t>(128, 8U));
        CHECK(idx == std::vector<std::uint16_t>(64, 9U));
    }

    TEST_CASE("reachable_variants: gates B_L / D_B buckets across sessions x spec, partial residency, and force_scan") {
        using ttiom::devexp::reachable_variants;
        using V = std::vector<int>;

        // Non-positive total_variants yields empty.
        CHECK(reachable_variants(0, 8) == V{});
        CHECK(reachable_variants(-1, 8) == V{});

        // total_variants == 1 (ZeroMoe / slots <= 8): scan only, regardless of max_distinct_slots.
        for (const int m : {0, 1, 8, 32, 256}) {
            CAPTURE(m);
            CHECK(reachable_variants(1, m, false) == V{0});
            CHECK(reachable_variants(1, m, true) == V{0});
        }

        // Full 6-variant layer (scan + {8, 16, 32, 64, 128}) across all sessions x spec boundaries.
        CHECK(reachable_variants(6, 8) == V{1});                   // 1 session, spec 0
        CHECK(reachable_variants(6, 16) == V{1, 2});               // 2 sessions or spec 1
        CHECK(reachable_variants(6, 24) == V{1, 2, 3});            // 3 sessions or spec 2
        CHECK(reachable_variants(6, 32) == V{1, 2, 3});            // 4 sessions or 1 x spec 3
        CHECK(reachable_variants(6, 64) == V{1, 2, 3, 4});         // 8 sessions or 2 x spec 3
        CHECK(reachable_variants(6, 128) == V{1, 2, 3, 4, 5});     // 16 sessions or 4 x spec 3
        CHECK(reachable_variants(6, 129) == V{0, 1, 2, 3, 4, 5});  // > 128 needs scan
        CHECK(reachable_variants(6, 256) == V{0, 1, 2, 3, 4, 5});  // 32 sessions

        // force_scan always includes v0 alongside reachable compact buckets.
        CHECK(reachable_variants(6, 8, true) == V{0, 1});
        CHECK(reachable_variants(6, 32, true) == V{0, 1, 2, 3});
        CHECK(reachable_variants(6, 128, true) == V{0, 1, 2, 3, 4, 5});

        // Partial-residency total_variants in {2, 3, 4, 5} (and Drafter with total_variants == 2, G=8).
        CHECK(reachable_variants(2, 8) == V{1});      // Drafter at 1 session
        CHECK(reachable_variants(2, 9) == V{0, 1});   // > G=8 falls back to scan
        CHECK(reachable_variants(2, 16) == V{0, 1});  // Drafter at 2 sessions
        CHECK(reachable_variants(3, 8) == V{1});
        CHECK(reachable_variants(3, 16) == V{1, 2});
        CHECK(reachable_variants(3, 17) == V{0, 1, 2});
        CHECK(reachable_variants(4, 32) == V{1, 2, 3});
        CHECK(reachable_variants(4, 33) == V{0, 1, 2, 3});
        CHECK(reachable_variants(5, 64) == V{1, 2, 3, 4});
        CHECK(reachable_variants(5, 65) == V{0, 1, 2, 3, 4});
    }

    TEST_CASE("PrefillPlanner::pack_csr produces CSR slot tables matching OP-ROUTE-PREFILL invariants") {
        using ttiom::HotPick;
        ttiom::devexp::PrefillPlanner planner;

        // 1. Hand-worked example: 4 slots, R=64, k=4, empty slot 1, partial rows (!every_plane), unsorted picks.
        {
            const int slots = 4, R = 64, k = 4;
            const std::vector<HotPick> picks{
                {5, 70, 2, 0.5F},
                {1, 70, 2, 0.25F},
                {1, 9, 0, 0.75F},
                {1, 80, 3, 0.125F},
                {0, 80, 3, 0.625F},
            };
            std::vector<std::uint32_t> slot_counts(slots, 99U);
            std::vector<std::uint32_t> slot_offsets(slots + 1, 99U);
            std::vector<std::uint32_t> gather_rows(k * R, 99U);
            std::vector<float> gather_weights(k * R, -1.0F);
            std::vector<std::uint32_t> target_planes(k * R, 99U);

            const ttiom::devexp::CsrTargets dst{
                .slot_counts = slot_counts,
                .slot_offsets = slot_offsets,
                .gather_rows = gather_rows,
                .gather_weights = gather_weights,
                .target_planes = target_planes,
            };
            const std::size_t n = planner.pack_csr(slots, R, k, picks, dst);
            REQUIRE(n == picks.size());
            CHECK(slot_counts == std::vector<std::uint32_t>{1, 0, 2, 2});
            CHECK(slot_offsets == std::vector<std::uint32_t>{0, 1, 1, 3, 5});

            // Slot 0: row 1 (rank 0 -> 0*64 + 1 = 1)
            CHECK(gather_rows[0] == 1U);
            CHECK(gather_weights[0] == 0.75F);
            CHECK(target_planes[0] == 1U);
            // Slot 2: row 1 (rank 1 -> 1*64 + 1 = 65), row 5 (rank 0 -> 0*64 + 5 = 5)
            CHECK(gather_rows[1] == 1U);
            CHECK(gather_weights[1] == 0.25F);
            CHECK(target_planes[1] == 65U);
            CHECK(gather_rows[2] == 5U);
            CHECK(gather_weights[2] == 0.5F);
            CHECK(target_planes[2] == 5U);
            // Slot 3: row 0 (rank 0 -> 0), row 1 (rank 2 -> 2*64 + 1 = 129)
            CHECK(gather_rows[3] == 0U);
            CHECK(gather_weights[3] == 0.625F);
            CHECK(target_planes[3] == 0U);
            CHECK(gather_rows[4] == 1U);
            CHECK(gather_weights[4] == 0.125F);
            CHECK(target_planes[4] == 129U);
        }

        // 2. Full k*R, partial (!every_plane), skewed (0, <32, >128 picks/slot), and empty picks reusing planner.
        const auto check_csr = [&](int slots, int R, int k, const std::vector<HotPick>& picks) {
            std::vector<std::uint32_t> slot_counts(static_cast<std::size_t>(slots), 0xDEADU);
            std::vector<std::uint32_t> slot_offsets(static_cast<std::size_t>(slots) + 1, 0xDEADU);
            std::vector<std::uint32_t> gather_rows(static_cast<std::size_t>(k) * R, 0xDEADU);
            std::vector<float> gather_weights(static_cast<std::size_t>(k) * R, -99.0F);
            std::vector<std::uint32_t> target_planes(static_cast<std::size_t>(k) * R, 0xDEADU);

            const ttiom::devexp::CsrTargets dst{
                .slot_counts = slot_counts,
                .slot_offsets = slot_offsets,
                .gather_rows = gather_rows,
                .gather_weights = gather_weights,
                .target_planes = target_planes,
            };
            const std::size_t n = planner.pack_csr(slots, R, k, picks, dst);
            REQUIRE(n == picks.size());
            CHECK(slot_offsets[0] == 0U);
            for (int s = 0; s < slots; ++s) {
                CHECK(
                    slot_offsets[static_cast<std::size_t>(s) + 1] ==
                    slot_offsets[static_cast<std::size_t>(s)] + slot_counts[static_cast<std::size_t>(s)]);
            }
            CHECK(slot_offsets[static_cast<std::size_t>(slots)] == static_cast<std::uint32_t>(picks.size()));

            // Build independent reference map: per row -> sorted (slot, weight).
            std::map<int, std::vector<std::pair<int, float>>> by_row;
            for (const HotPick& p : picks) {
                by_row[p.row].emplace_back(p.slot, p.weight);
            }
            for (auto& [r, vec] : by_row) {
                std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            }

            std::size_t seen = 0;
            for (int s = 0; s < slots; ++s) {
                const std::uint32_t off = slot_offsets[static_cast<std::size_t>(s)];
                const std::uint32_t cnt = slot_counts[static_cast<std::size_t>(s)];
                for (std::uint32_t i = 0; i < cnt; ++i) {
                    const std::uint32_t idx = off + i;
                    const std::uint32_t row = gather_rows[idx];
                    if (i > 0) {
                        CHECK(gather_rows[idx - 1] < row);  // strictly ascending row per slot
                    }
                    const auto& row_vec = by_row.at(static_cast<int>(row));
                    const auto it =
                        std::find_if(row_vec.begin(), row_vec.end(), [&](const auto& pair) { return pair.first == s; });
                    REQUIRE(it != row_vec.end());
                    const auto rank = static_cast<std::uint32_t>(it - row_vec.begin());
                    CHECK(
                        std::bit_cast<std::uint32_t>(gather_weights[idx]) == std::bit_cast<std::uint32_t>(it->second));
                    CHECK(target_planes[idx] == rank * static_cast<std::uint32_t>(R) + row);
                    ++seen;
                }
            }
            CHECK(seen == picks.size());
        };

        for (const char* routing : {"uniform", "skewed", "one pick"}) {
            CAPTURE(routing);
            std::vector<HotPick> picks = model_routing(256, 8, 2048, routing);
            check_csr(256, 2048, 8, picks);
            // Partial planes (!every_plane) and shuffled order.
            std::mt19937 rng(20261229);
            std::bernoulli_distribution drop(0.35);
            std::vector<HotPick> partial;
            for (const HotPick& p : picks) {
                if (!drop(rng)) {
                    partial.push_back(p);
                }
            }
            std::shuffle(partial.begin(), partial.end(), rng);
            check_csr(256, 2048, 8, partial);
        }
        // Empty picks (both slots > 0 and slots == 0).
        check_csr(256, 2048, 8, {});
        check_csr(0, 2048, 8, {});

        // 3. Invalid, duplicate, > k picks, and undersized dst throw without mutating dst.
        std::vector<std::uint32_t> sc(8, 11U), so(9, 22U), gr(16, 33U), tp(16, 44U);
        std::vector<float> gw(16, 5.5F);
        const ttiom::devexp::CsrTargets dst{
            .slot_counts = sc, .slot_offsets = so, .gather_rows = gr, .gather_weights = gw, .target_planes = tp};
        const std::vector<std::vector<HotPick>> bad{
            {{128, 1, 1, 0.5F}},
            {{-1, 1, 1, 0.5F}},
            {{0, 1, 8, 0.5F}},
            {{0, 1, -1, 0.5F}},
            {{0, 1, 1, std::nanf("")}},
            {{0, 1, 1, 0.5F}, {2, 1, 1, 0.5F}, {0, 1, 1, 0.25F}},
            {{0, 0, 0, 0.1F}, {0, 1, 1, 0.1F}, {0, 2, 2, 0.1F}},  // > k = 2
        };
        for (const auto& picks : bad) {
            CHECK_THROWS_AS((void)planner.pack_csr(8, 128, 2, picks, dst), std::invalid_argument);
        }
        // Undersized dst throws std::logic_error before mutating.
        std::vector<std::uint32_t> sc_small(4, 11U);
        const ttiom::devexp::CsrTargets small_dst{
            .slot_counts = sc_small, .slot_offsets = so, .gather_rows = gr, .gather_weights = gw, .target_planes = tp};
        CHECK_THROWS_AS(
            (void)planner.pack_csr(8, 128, 2, std::vector<HotPick>{{0, 0, 0, 1.0F}}, small_dst), std::logic_error);
        CHECK(sc == std::vector<std::uint32_t>(8, 11U));
        CHECK(sc_small == std::vector<std::uint32_t>(4, 11U));
        CHECK(so == std::vector<std::uint32_t>(9, 22U));
        CHECK(gr == std::vector<std::uint32_t>(16, 33U));
        CHECK(gw == std::vector<float>(16, 5.5F));
        CHECK(tp == std::vector<std::uint32_t>(16, 44U));
    }
}
