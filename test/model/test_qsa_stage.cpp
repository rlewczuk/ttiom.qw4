// SPDX-License-Identifier: Apache-2.0

// QSA/STAGE: Qwen's QSA stage (src/model/dense/qsa.cpp) on the stage-test driver (support/driver.hpp), run
// directly (program.slots().qsa->run), fed golden attn.x and, through the driver's index_overrides, golden
// indexer.topk as the picks the list reads. Every point against golden per shape bucket (golden q/k points RoPE-
// permuted first, support/rope_permutation.hpp), the stage's own picks against golden's blocks as sets modulo ties of
// its own scores, and the set's state read back (support/qsa_state_io.hpp) against state/{R}: pooled keys, tail
// slots, K and V. Points are those the golden set holds at the layer over the schedule's range: s1 holds the full QSA
// points only at layers 3, 7 and 39, and attn.y, K and V elsewhere; there no picks are fed, and the own picks must be
// every visible block (golden's answer while ⌊(p + 1)/4⌋ ≤ 512). l1 holds every point at all 10 QSA layers from 2,048.
// Suite `stage`: s1 layer 3 in F2 (Rows32 [0, 64) + Score16 [64, 96) + Decode) and F1 (Chunk [0, 96) + Decode);
// padded rows and set independence on 3 sets at C 4,096 through the fixture option context_length (QSA/BREADTH: state
// bytes before and after a step, tile_row_bytes cutting a row out of a page).
// Suite `full`: QSA/BREADTH's sweep, every QSA layer × {s1 F1, s1 F2, l1 from state/2048} × {bfp8_b, bf16} at
// C 131,072 with the worst rel L2 per point printed; layer 3 F1 at Precision{} (printed only, all finite); and the
// row-block scoring (B 64 < R at N 8 sets) against the whole-R one.
// Every number is printed with its c (bounds.hpp); no bound is loosened.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "dense/compute_config.hpp"
#include "dense/points.hpp"
#include "dense/tensor_helpers.hpp"
#include "dense/tilize.hpp"
#include "device_fixture.hpp"
#include "bfp8_ref.hpp"
#include "driver.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/gguf_weights.hpp"
#include "model/dense/program.hpp"
#include "model/dense/qsa.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/qsa_tables.hpp"
#include "qsa_picks.hpp"
#include "qsa_state_io.hpp"
#include "qsa_topk_ref.hpp"
#include "rope_permutation.hpp"
#include "stage_calls.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/qsa_proj.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_write.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
namespace td = ttiom::test::dense;
using ttiom::test::dense::device;

constexpr int kRot = 64;

// Compared by the driver, golden as it is.
const std::vector<std::string> kCompare = {"qsa.gate", "qsa.attn", "qsa.gated", "attn.y"};
// Captured, compared by the case with golden RoPE-permuted per head of `d`.
const std::vector<std::pair<std::string, int>> kPermuted = {
    {"qsa.q_normed", 256}, {"qsa.k_normed", 256}, {"qsa.q", 256}, {"indexer.qk", 128}, {"indexer.q_normed", 128}};

t::Fixture& fixture(
    std::vector<int> layers,
    std::optional<q::Precision> precision = std::nullopt,
    int sessions = 1,
    std::int64_t context_length = 4096) {
    return t::Fixture::get(
        {.layers = std::move(layers),
         .precision = precision,
         .top = false,
         .sessions = sessions,
         .context_length = context_length});
}

q::QsaState& state(t::Fixture& f) {
    auto* s = dynamic_cast<q::QsaState*>(f.recipe().session_state().qsa.get());
    REQUIRE(s != nullptr);
    return *s;
}

const t::Schedule& schedule(std::string_view set, int i) {  // qwen4-fast's: s1 0 F1, 1 F2; l1 0 from 2,048
    for (const t::Run& r : t::qwen4_fast().runs) {
        if (r.set == set) {
            return r.schedules.at(static_cast<std::size_t>(i));
        }
    }
    throw std::logic_error("qwen4-fast has no run of " + std::string(set));
}

std::string_view shape_name(t::Shape s) {
    switch (s) {
        case t::Shape::Chunk: return "Chunk";
        case t::Shape::Rows32: return "Rows32";
        case t::Shape::Score16: return "Score16";
        case t::Shape::Decode: return "Decode";
    }
    return "?";
}

// The own picks and scores of one row (set 0: scores column j is block j).
struct OwnRow {
    std::int64_t position;
    std::vector<std::int32_t> picks;  // kQsaPicks lanes, −1 = skip_row
    std::vector<float> scores;
};

// The worst number per point over a sweep, with where it was and its c: printed at the sweep's end (QSA/BREADTH's
// report and docs). Rel L2 for float points and state reads, the untied fraction for the own indexer.topk.
class Worst {
public:
    void add(const std::string& point, double value, std::optional<double> c, std::string where) {
        const auto it = worst_.find(point);
        if (it == worst_.end() || !(value <= it->second.value)) {
            worst_[point] = {.value = value, .c = c, .where = std::move(where)};
        }
    }
    void add(const t::BucketResult& b, int layer, const std::string& set, const std::string& prefix = {}) {
        add(prefix + b.point,
            b.metrics.rel_l2,
            b.c ? std::optional(b.c->rel_l2) : std::nullopt,
            set + " L" + std::to_string(layer) + " " + std::string(shape_name(b.shape)));
    }
    void print(const std::string& format) const {
        for (const auto& [point, w] : worst_) {
            MESSAGE(
                format << " worst " << point << ": " << w.value << " at " << w.where << " | ceiling "
                       << (w.c ? std::to_string(*w.c) : std::string("—")));
        }
    }

private:
    struct At {
        double value;
        std::optional<double> c;
        std::string where;
    };
    std::map<std::string, At> worst_;
};

// A bucket's result: printed, and a miss fails the case when bounded.
void report(const std::string& line, bool miss, bool bounded) {
    const std::string mark = !miss ? "" : bounded ? "  MISS" : "  (over the bound; reported only)";
    MESSAGE((line + mark));
    if (bounded) {
        CHECK_FALSE(miss);
    }
}

// The own indexer.topk per bucket: own picks (set 0: base 0) against golden's blocks as sets modulo ties of the own
// scores (columns past a row's ⌊(p + 1)/4⌋ blocks −inf, ties within kTieTol); untied fraction ≤ untied_bound.
void check_own_topk(
    const t::Driver& d, const t::Schedule& s, const std::vector<OwnRow>& own, bool bounded, Worst* worst) {
    const int layer = d.layer();
    std::vector<t::Shape> order;
    std::map<t::Shape, std::vector<const OwnRow*>> buckets;
    for (const OwnRow& r : own) {
        const t::Shape shape = s.shape_at(r.position);
        if (!buckets.contains(shape)) {
            order.push_back(shape);
        }
        buckets[shape].push_back(&r);
    }
    for (const t::Shape shape : order) {
        const std::vector<const OwnRow*>& rows = buckets[shape];
        const auto n = static_cast<std::int64_t>(rows.size());
        std::int64_t width = 1;
        for (const OwnRow* r : rows) {
            width = std::max(width, (r->position + 1) / 4);
        }
        td::HostTensor<std::int64_t> golden{.shape = {n, t::kQsaPicks}, .data = {}}, ours = golden;
        td::HostTensor<float> scores{.shape = {n, width}, .data = {}};
        for (const OwnRow* r : rows) {
            const t::HostTensor<std::int64_t> g = d.golden().index_rows(layer, "indexer.topk", r->position, 1);
            for (const std::int32_t b : t::golden_block_picks(g.data, 0)) {
                golden.data.push_back(b);
            }
            ours.data.insert(ours.data.end(), r->picks.begin(), r->picks.end());
            const std::int64_t visible = (r->position + 1) / 4;
            REQUIRE(static_cast<std::int64_t>(r->scores.size()) >= visible);
            for (std::int64_t j = 0; j < width; ++j) {
                scores.data.push_back(
                    j < visible ? r->scores[static_cast<std::size_t>(j)] : -std::numeric_limits<float>::infinity());
            }
        }
        const td::SetStats stats = td::compare_topk_sets(golden, ours, scores, td::kTieTol).stats();
        const t::Phase phase = shape == t::Shape::Decode ? t::Phase::Decode : t::Phase::Prefill;
        const auto c = phase == t::Phase::Prefill
                           ? d.report().sets(t::Mode::PerLayer, std::nullopt, layer, "indexer.topk")
                           : d.report().sets_decode_max(t::Mode::PerLayer, layer, "indexer.topk");
        const double fraction = static_cast<double>(stats.untied) / static_cast<double>(stats.rows);
        const double bound = t::untied_bound(d.report(), phase, layer, "indexer.topk");
        std::string line = d.report().set() + " L" + std::to_string(layer) + " own indexer.topk " +
                           std::string(shape_name(shape)) + " (" + std::to_string(stats.rows) + " rows): unequal " +
                           std::to_string(stats.unequal) + " untied " + std::to_string(stats.untied) + " fraction " +
                           std::to_string(fraction) + " gap " + std::to_string(stats.gap);
        line += c ? " | ceiling untied " + std::to_string(c->untied) + " of " + std::to_string(c->rows)
                  : std::string(" | ceiling —");
        line += " | bound " + std::to_string(bound);
        report(line, !(fraction <= bound), bounded);
        if (worst != nullptr) {
            worst->add(
                "own indexer.topk untied fraction",
                fraction,
                c && c->rows > 0 ? std::optional(static_cast<double>(c->untied) / static_cast<double>(c->rows))
                                 : std::nullopt,
                d.report().set() + " L" + std::to_string(layer) + " " + std::string(shape_name(shape)));
        }
    }
}

// Where golden holds no indexer.topk (s1 at layers 11–35) the own picks are checked exactly: per row, as a set, every
// visible block 0 … ⌊(p + 1)/4⌋ − 1 (set 0: base 0), the rest −1; what golden's top-k is while every block fits.
void check_own_all_blocks(const t::Driver& d, const std::vector<OwnRow>& own) {
    std::int64_t unequal = 0;
    for (const OwnRow& r : own) {
        const std::int64_t visible = (r.position + 1) / 4;
        REQUIRE(visible <= t::kQsaPicks);
        std::vector<std::int32_t> got;
        for (const std::int32_t b : r.picks) {
            if (b != -1) {
                got.push_back(b);
            }
        }
        std::sort(got.begin(), got.end());
        std::vector<std::int32_t> want(static_cast<std::size_t>(visible));
        for (std::size_t j = 0; j < want.size(); ++j) {
            want[j] = static_cast<std::int32_t>(j);
        }
        if (got != want) {
            ++unequal;
            CAPTURE(r.position);
            CHECK(got == want);
        }
    }
    MESSAGE(
        d.golden().set() << " L" << d.layer() << " own picks (no golden indexer.topk here): " << unequal << " of "
                         << own.size() << " rows not every visible block");
}

// The captured permuted points against golden permuted.
void check_permuted(
    const t::Driver& d,
    const t::Schedule& s,
    const std::map<std::string, t::Captured>& got,
    const std::vector<std::pair<std::string, int>>& permuted,
    bool bounded,
    Worst* worst) {
    for (const auto& [name, dim] : permuted) {
        const t::Captured& device = got.at(name);
        t::Captured want{.positions = device.positions, .values = {}, .width = device.width};
        for (const std::int64_t p : device.positions) {
            std::vector<float> row = d.golden().rows(d.layer(), name, p, 1).data;
            t::permute_rows(row, dim, kRot);
            want.values.insert(want.values.end(), row.begin(), row.end());
        }
        REQUIRE(want.values.size() == device.values.size());
        for (const t::BucketResult& b : t::compare_buckets(d.report(), s, d.layer(), name, device, want)) {
            report(b.line + " (golden permuted)", b.miss, bounded);
            if (worst != nullptr) {
                worst->add(b, d.layer(), d.golden().set());
            }
        }
    }
}

// The set's state at `end` read back: pooled keys [0, end/4) against indexer.keys where the set holds a state at
// `end`, the valid tail slots printed, all against the floor ("ceiling —", no c for state points); where golden
// holds indexer.qk at the tail's positions, the valid tail slots against its raw-key columns. At the schedule's last
// end: K and V of rows [from_state, end) per bucket against golden kv. Returns whether K/V were compared.
bool check_state(t::Driver& d, t::Fixture& f, const t::Schedule& s, std::int64_t end, bool bounded, Worst* worst) {
    const int layer = d.layer();
    const t::Golden& g = d.golden();
    const t::QsaRows got = t::read_qsa_rows(state(f), q::qsa_index(f.recipe().args(), layer), 0, end);
    const std::string where = g.set() + " L" + std::to_string(layer) + " state at " + std::to_string(end);
    const std::string at = where + ": ";
    const auto floor_check = [&](const std::string& point,
                                 const std::string& what,
                                 std::span<const float> dev,
                                 std::span<const float> want) {
        const td::Metrics m = td::compare(dev, want);
        const std::optional<double> bound = t::point_bound("indexer.keys", 0);
        REQUIRE(bound.has_value());
        report(t::report_line(at + what, m, std::nullopt, bound), !(m.rel_l2 <= *bound) || !m.nonfinite_equal, bounded);
        if (worst != nullptr) {
            worst->add(point, m.rel_l2, std::nullopt, where);
        }
    };
    MESSAGE(at << "valid tail slots " << end % 4);
    const auto& states = g.state_at();
    if (std::find(states.begin(), states.end(), end) != states.end()) {
        const std::size_t n = got.pooled.size();
        const std::vector<float> keys = g.state(end, layer, "indexer.keys").data;
        REQUIRE(keys.size() >= n);
        floor_check(
            "state pooled keys",
            "pooled keys [0, " + std::to_string(end / 4) + ") (indexer.keys)",
            got.pooled,
            std::span(keys).first(n));
    }
    const auto slots = end % 4;
    if (slots != 0 && g.holds(layer, "indexer.qk", end - slots, slots)) {
        const t::HostTensor<float> qk = g.rows(layer, "indexer.qk", end - slots, slots);
        std::vector<float> raw;
        for (std::size_t j = 0; j < static_cast<std::size_t>(slots); ++j) {
            const auto row = qk.data.begin() + static_cast<std::ptrdiff_t>(j * 640);
            raw.insert(raw.end(), row + 512, row + 640);
        }
        floor_check(
            "state tail slots",
            "tail slots 0–" + std::to_string(slots - 1) + " (indexer.qk raw-key columns)",
            std::span(got.tail).first(raw.size()),
            raw);
    }
    if (end != s.segments.back().end) {
        return false;
    }
    const std::int64_t from = s.from_state;
    for (const auto& [name, dev] : {std::pair{"qsa.k", &got.k}, std::pair{"qsa.v", &got.v}}) {
        t::Captured device{
            .positions = {},
            .values = {dev->begin() + static_cast<std::ptrdiff_t>(from * 512), dev->end()},
            .width = 512};
        for (std::int64_t p = from; p < end; ++p) {
            device.positions.push_back(p);
        }
        t::Captured want{
            .positions = device.positions, .values = g.kv(layer, name, from, end - from).data, .width = 512};
        for (const t::BucketResult& b : t::compare_buckets(d.report(), s, layer, name, device, want)) {
            report(at + b.line + " (read back from the set)", b.miss, bounded);
            if (worst != nullptr) {
                worst->add(b, layer, g.set(), "state ");
            }
        }
    }
    return true;
}

// What a case captured: every point (Driver::run's) and the own rows.
struct CaseResult {
    std::map<std::string, t::Captured> got;
    std::vector<OwnRow> own;
};

// `set` at `layer` on schedule `s` in set 0 (from_state > 0: state/{from_state} and kv rows [0, from_state) loaded
// first): every point the golden set holds at the layer over the schedule's range, golden picks fed where it holds
// indexer.topk (else own picks, checked as every visible block), the own top-k, the state at the step ends of
// `state_ends`. bounded false: every number printed, every captured value finite. Each number goes to `worst` too.
CaseResult qsa_case(
    t::Fixture& f,
    std::string_view set,
    int layer,
    const t::Schedule& s,
    const std::vector<std::int64_t>& state_ends,
    bool bounded,
    Worst* worst = nullptr) {
    t::Driver d(f, set, layer);
    const t::Golden& g = d.golden();
    q::QsaState& st = state(f);
    const std::int64_t first = s.from_state, last = s.segments.back().end;
    const auto held = [&](const std::string& point) { return g.holds(layer, point, first, last - first); };
    std::vector<std::string> compare;
    std::vector<std::pair<std::string, int>> permuted;
    std::copy_if(kCompare.begin(), kCompare.end(), std::back_inserter(compare), held);
    std::copy_if(
        kPermuted.begin(), kPermuted.end(), std::back_inserter(permuted), [&](const auto& p) { return held(p.first); });
    const bool fed = held("indexer.topk");
    // What the set must hold (header above), so a point golden lacks fails here instead of being dropped:
    // l1 and s1 at layers 3, 7 and 39 every point with golden picks fed; s1 elsewhere at least attn.y.
    const bool full_points = set == "l1" || layer == 3 || layer == 7 || layer == 39;
    CHECK(held("attn.y"));
    if (full_points) {
        CHECK(compare.size() == kCompare.size());
        CHECK(permuted.size() == kPermuted.size());
        CHECK(fed);
    }
    std::string points;
    for (const std::string& p : compare) {
        points += " " + p;
    }
    for (const auto& [p, dim] : permuted) {
        points += " " + p;
    }
    MESSAGE(
        g.set() << " L" << layer << " [" << first << ", " << last << "): points" << points << "; "
                << (fed ? "golden picks fed" : "own picks (no golden indexer.topk)"));
    if (fed) {
        t::use_golden_picks(d, layer);
    }
    const int i = q::qsa_index(f.recipe().args(), layer);
    d.on_start_state = [&](std::int64_t R) { t::load_qsa_rows(st, i, 0, t::golden_qsa_rows(g, layer, R)); };
    std::vector<OwnRow> own;
    std::vector<std::int64_t> checked;
    bool kv = false;
    const auto call = [&](t::StepContext& c) {
        t::qsa_call(d, c, true);
        const std::span<const std::int32_t> picks = d.eager().probed_indices(q::kQsaOwnPicks, layer);
        const std::span<const float> scores = d.eager().probed(q::kQsaOwnScores, layer);
        REQUIRE(picks.size() == static_cast<std::size_t>(c.rows) * t::kQsaPicks);
        REQUIRE(scores.size() % static_cast<std::size_t>(c.rows) == 0);
        const std::size_t w = scores.size() / static_cast<std::size_t>(c.rows);
        for (int r = 0; r < c.rows; ++r) {
            const auto i = static_cast<std::size_t>(r);
            own.push_back(
                {.position = c.first + r,
                 .picks =
                     {picks.begin() + static_cast<std::ptrdiff_t>(i * t::kQsaPicks),
                      picks.begin() + static_cast<std::ptrdiff_t>((i + 1) * t::kQsaPicks)},
                 .scores = {
                     scores.begin() + static_cast<std::ptrdiff_t>(i * w),
                     scores.begin() + static_cast<std::ptrdiff_t>((i + 1) * w)}});
        }
        const std::int64_t end = c.first + c.rows;
        if (std::find(state_ends.begin(), state_ends.end(), end) != state_ends.end()) {
            kv = check_state(d, f, s, end, bounded, worst) || kv;
            checked.push_back(end);
        }
    };
    std::vector<std::string> capture;
    for (const auto& [name, dim] : permuted) {
        capture.push_back(name);
    }
    if (!bounded) {
        capture.insert(capture.end(), compare.begin(), compare.end());
    }
    const auto got = d.run(s, bounded ? compare : std::vector<std::string>{}, call, capture);
    CHECK(checked == state_ends);
    CHECK(kv);
    check_permuted(d, s, got, permuted, bounded, worst);
    if (fed) {
        check_own_topk(d, s, own, bounded, worst);
    } else {
        check_own_all_blocks(d, own);
    }
    if (bounded) {
        t::expect_compared(d, got, s, compare);
        t::expect_compared(d, got, s, capture);  // the permuted points, captured at every position
    }
    if (!bounded || worst != nullptr) {
        // Driver::run compared and printed the bounded ones; here the reported-only lines, and the worst numbers.
        for (const std::string& name : compare) {
            const t::Captured& dev = got.at(name);
            t::Captured want{.positions = dev.positions, .values = {}, .width = dev.width};
            for (const std::int64_t p : dev.positions) {
                const std::vector<float> row = g.rows(layer, name, p, 1).data;
                want.values.insert(want.values.end(), row.begin(), row.end());
            }
            for (const t::BucketResult& b : t::compare_buckets(d.report(), s, layer, name, dev, want)) {
                if (!bounded) {
                    report(b.line, b.miss, false);
                }
                if (worst != nullptr) {
                    worst->add(b, layer, g.set());
                }
            }
        }
    }
    if (!bounded) {
        for (const auto& [name, c] : got) {
            CAPTURE(name);
            CHECK(std::all_of(c.values.begin(), c.values.end(), [](float v) { return std::isfinite(v); }));
        }
    }
    return {.got = got, .own = std::move(own)};
}

// ---- QSA/BREADTH: hand-made steps on 3 sets at C 4,096 (padded rows, set independence)

constexpr int kSets = 3;
constexpr std::int64_t kSmallC = 4096;
constexpr int kLayer = 3;

t::Fixture& small_fixture() {
    return t::Fixture::get({.layers = {kLayer}, .top = false, .sessions = kSets, .context_length = kSmallC});
}

// A hand-made step's rows (per-row fields set), s1's ids.
struct StepRows {
    std::vector<std::int32_t> ids, sessions;
    std::vector<std::int64_t> positions;
    std::vector<ttiom::dense::Mode> modes;

    void add(const t::Golden& g, int set, std::int64_t p, ttiom::dense::Mode mode) {
        ids.push_back(g.tokens().at(static_cast<std::size_t>(p)));
        sessions.push_back(set);
        positions.push_back(p);
        modes.push_back(mode);
    }
    ttiom::dense::Step step() const {
        return {
            .mode = modes.front(),
            .tokens = ids,
            .start_pos = positions.front(),
            .logits = ttiom::dense::Logits::Last,
            .sessions = sessions,
            .positions = positions,
            .modes = modes};
    }
};

// One step of QSA at kDecodeR: attn_x and attn_x32 [32, 2,048], the valid rows golden attn.x at their positions, the
// padded rows golden attn.x of s1's positions 0, 1, … (non-zero, not the driver's zeros); own picks (no feed),
// captured with attn.y.
struct StepOut {
    std::map<std::string, t::Captured> got;
    std::vector<std::int32_t> picks;  // [rows, kQsaPicks]
};
StepOut qsa_step(t::Driver& d, const StepRows& rows) {
    std::vector<std::int32_t> picks;
    const auto got = d.run_step(rows.step(), t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) {
        q::Buffers& b = c.program.buffers();
        t::HostTensor<float> x = c.golden("attn.x");
        const t::HostTensor<float> pad = d.golden().rows(kLayer, "attn.x", 0, t::kDecodeR - c.rows);
        x.data.insert(x.data.end(), pad.data.begin(), pad.data.end());
        x.shape[0] = t::kDecodeR;
        c.write(b.attn_x, x);
        c.write(b.attn_x32, x);
        if (b.handoff.qsa_reads_l1 && b.attn_x32_l1.has_value()) {
            ttnn::to_memory_config(b.attn_x32, b.attn_x32_l1->memory_config(), std::nullopt, *b.attn_x32_l1);
        }
        d.eager().probe(q::kQsaOwnPicks, kLayer);
        c.program.slots().qsa->run(kLayer);
        c.point("attn.y", b.attn_y);
        const std::span<const std::int32_t> p = d.eager().probed_indices(q::kQsaOwnPicks, kLayer);
        picks.assign(p.begin(), p.end());
    });
    return {.got = got, .picks = std::move(picks)};
}

void load_golden(t::Fixture& f, const t::Golden& g, int set, std::int64_t R) {
    t::load_qsa_rows(state(f), q::qsa_index(f.recipe().args(), kLayer), set, t::golden_qsa_rows(g, kLayer, R));
}

// Bytes of `a` and `b` that differ, outside the byte ranges `allowed` (offset, size); the first printed.
std::size_t differing(
    std::span<const std::byte> a,
    std::span<const std::byte> b,
    const std::vector<std::pair<std::size_t, std::size_t>>& allowed,
    const std::string& what) {
    REQUIRE(a.size() == b.size());
    std::vector<bool> skip(a.size(), false);
    for (const auto& [at, n] : allowed) {
        std::fill_n(skip.begin() + static_cast<std::ptrdiff_t>(at), n, true);
    }
    std::size_t count = 0;
    for (std::size_t j = 0; j < a.size(); ++j) {
        if (!skip[j] && a[j] != b[j]) {
            if (count == 0) {
                MESSAGE(what << ": first differing byte at " << j);
            }
            ++count;
        }
    }
    return count;
}

// The byte ranges of row r of every page of K's or V's read_qsa_bytes at R = S (head 0's pages, then head 1's).
std::vector<std::pair<std::size_t, std::size_t>> kv_row_bytes(const q::QsaState& s, std::int64_t r) {
    const std::size_t page = t::tile_page_bytes(s.format().dtype);
    const std::int64_t pages_per_head = s.S() / 32 * 8;
    std::vector<std::pair<std::size_t, std::size_t>> out;
    for (std::int64_t g = 0; g < 2; ++g) {
        for (std::int64_t tc = 0; tc < 8; ++tc) {
            const auto p = static_cast<std::size_t>((g * pages_per_head) + ((r / 32) * 8) + tc);
            for (const auto& [at, n] : t::tile_row_bytes(s.format().dtype, static_cast<int>(r % 32))) {
                out.emplace_back((p * page) + at, n);
            }
        }
    }
    return out;
}

// The bytes of rows [from, to) of the pooled pages read_qsa_bytes gives (tile row 0 … , 4 column tiles each).
std::vector<std::byte> pooled_rows(const q::QsaState& s, const std::vector<std::byte>& pooled, int from, int to) {
    const std::size_t page = t::tile_page_bytes(s.format().dtype);
    std::vector<std::byte> out;
    for (int r = from; r < to; ++r) {
        for (int tc = 0; tc < 4; ++tc) {
            const std::size_t p = static_cast<std::size_t>(((r / 32) * 4) + tc) * page;
            for (const auto& [at, n] : t::tile_row_bytes(s.format().dtype, r % 32)) {
                out.insert(
                    out.end(),
                    pooled.begin() + static_cast<std::ptrdiff_t>(p + at),
                    pooled.begin() + static_cast<std::ptrdiff_t>(p + at + n));
            }
        }
    }
    return out;
}

// ---- QSA/BREADTH: the sweep

// Every QSA layer of `layers` × {s1 F1, s1 F2, l1 from state/2048} on one fixture at C 131,072 in `format`: its
// QsaState in `dtype` (Prompt Cache format `pc`), load_report().kv printed against QsaState::bytes_for, every point
// bounded, the worst numbers printed at the end.
void breadth(const std::vector<int>& layers, const std::string& format, ttnn::DataType dtype, std::uint32_t pc) {
    t::Fixture& f = t::Fixture::get({.layers = layers, .top = false, .kv_format = format});
    q::QsaState& st = state(f);
    CHECK(st.format().dtype == dtype);
    CHECK(st.format().format == pc);
    for (int i = 0; i < q::kQsaLayers; ++i) {
        CAPTURE(i);
        CHECK(st.k(i).dtype() == dtype);
        CHECK(st.v(i).dtype() == dtype);
        CHECK(st.pooled(i).dtype() == dtype);
    }
    const std::size_t formula =
        q::QsaState::bytes_for({.context_length = f.config().context_length, .format = st.format()});
    const std::size_t kv = f.load_report().kv;
    MESSAGE(
        format << " at C " << f.config().context_length << ", N 1: load_report().kv " << kv
               << " B; QsaState::bytes_for " << formula << " B; difference " << static_cast<std::int64_t>(kv - formula)
               << " B");
    CHECK(kv >= formula);
    Worst worst;
    for (const int layer : layers) {
        MESSAGE(format << " s1 L" << layer << " F1: Chunk [0, 96) + Decode");
        qsa_case(f, "s1", layer, schedule("s1", 0), {96, 99, 104}, true, &worst);
        MESSAGE(format << " s1 L" << layer << " F2: Rows32 [0, 64) + Score16 [64, 96) + Decode");
        qsa_case(f, "s1", layer, schedule("s1", 1), {64, 96, 99, 104}, true, &worst);
        MESSAGE(format << " l1 L" << layer << ": state/2048, Chunk [2048, 2560) + Decode");
        qsa_case(f, "l1", layer, schedule("l1", 0), {2560, 2563, 2568}, true, &worst);
    }
    worst.print(format);
}

std::vector<int> qsa_layers() { return {t::kQsaLayers.begin(), t::kQsaLayers.end()}; }

t::Fixture& fused_stage_fixture(bool qsa_fused, std::optional<bool> qsa_score_fp32 = std::nullopt) {
    return t::Fixture::get(
        {.layers = {kLayer},
         .top = false,
         .sessions = 1,
         .context_length = kSmallC,
         .qsa_fused = qsa_fused,
         .qsa_score_fp32 = qsa_fused ? qsa_score_fp32 : std::nullopt});
}

class OpDispatchLog final : public tt::tt_metal::IGraphProcessor {
public:
    bool is_capture_processor() const override { return false; }

    void track_function_start(std::string_view name, std::span<tt::tt_metal::TrackedArgument>) override {
        ops_.emplace_back(name);
    }

    std::size_t count(std::string_view needle) const {
        return static_cast<std::size_t>(std::count_if(
            ops_.begin(), ops_.end(), [&](const std::string& op) { return op.find(needle) != std::string::npos; }));
    }

private:
    std::vector<std::string> ops_{};
};

struct ScopedOpDispatchLog {
    std::shared_ptr<OpDispatchLog> log = std::make_shared<OpDispatchLog>();

    ScopedOpDispatchLog() { tt::tt_metal::GraphTracker::instance().push_processor(log); }
    ~ScopedOpDispatchLog() { tt::tt_metal::GraphTracker::instance().pop_processor(); }

    ScopedOpDispatchLog(const ScopedOpDispatchLog&) = delete;
    ScopedOpDispatchLog& operator=(const ScopedOpDispatchLog&) = delete;
};

}  // namespace

TEST_SUITE("stage") {
    // rope32's x·T at R 32 over H > 2 heads runs on the flat [1,1,H·32,64] page view of the same pages (qsa.cpp): each
    // output tile is the same K = 2 tile dot product as the batched [1,H,32,64] call's, so the two are bitwise equal,
    // for the fp32 x_lo and the bf16 x_hi, at 16 heads (q) and 4 (the indexer's q).
    TEST_CASE("qsa rope32: the flat view's x·T equals the batched [1,H,32,64] matmul bitwise at H 16 and 4") {
        ttnn::MeshDevice& d = td::device();
        std::vector<bfloat16> swap(64 * 64, bfloat16(0.0f));  // a pair swap with a sign, as trans_matrix64's kind
        for (std::size_t i = 0; i < 64; i += 2) {
            swap[(i * 64) + i + 1] = bfloat16(1.0f);
            swap[((i + 1) * 64) + i] = bfloat16(-1.0f);
        }
        const auto spec = [](ttnn::Shape shape, ttnn::DataType dtype) {
            return tt::tt_metal::TensorSpec(
                std::move(shape),
                tt::tt_metal::TensorLayout(
                    dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
        };
        const ttnn::Tensor trans =
            ttnn::Tensor::from_vector(swap, spec(ttnn::Shape({1, 1, 64, 64}), ttnn::DataType::BFLOAT16), &d);
        const ttnn::ComputeKernelConfig config = ttiom::dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4);
        std::mt19937 gen(7);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (const std::uint32_t H : {16U, 4U}) {
            for (const ttnn::DataType dtype : {ttnn::DataType::FLOAT32, ttnn::DataType::BFLOAT16}) {
                CAPTURE(H);
                std::vector<float> v(std::size_t{H} * 32 * 64);
                for (float& x : v) {
                    x = dist(gen);
                }
                const ttnn::Tensor x = ttnn::typecast(
                    ttnn::Tensor::from_vector(v, spec(ttnn::Shape({1, H, 32, 64}), ttnn::DataType::FLOAT32), &d),
                    dtype);
                const auto call = [&](const ttnn::Tensor& a, const ttnn::Tensor& out) {
                    ttnn::matmul(
                        a,
                        trans,
                        false,
                        false,
                        std::nullopt,
                        ttnn::DataType::FLOAT32,
                        std::nullopt,
                        std::nullopt,
                        config,
                        std::nullopt,
                        std::nullopt,
                        out);
                };
                const ttnn::Tensor batched = ttnn::zeros(
                    ttnn::Shape({1, H, 32, 64}),
                    ttnn::DataType::FLOAT32,
                    ttnn::Layout::TILE,
                    std::ref(d),
                    tt::tt_metal::MemoryConfig{});
                const ttnn::Tensor flat = ttnn::zeros(
                    ttnn::Shape({1, H, 32, 64}),
                    ttnn::DataType::FLOAT32,
                    ttnn::Layout::TILE,
                    std::ref(d),
                    tt::tt_metal::MemoryConfig{});
                const ttnn::Shape view({1, 1, H * 32, 64});
                call(x, batched);
                call(ttiom::dense::page_view(x, view), ttiom::dense::page_view(flat, view));
                const std::vector<float> a = t::read_floats(batched), b = t::read_floats(flat);
                REQUIRE(a.size() == b.size());
                CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
            }
        }
    }

    TEST_CASE("qsa: s1 layer 3 F2, golden picks fed: every point, own top-k, state at 64, 96, 99, 104") {
        qsa_case(fixture({3}), "s1", 3, schedule("s1", 1), {64, 96, 99, 104}, true);
    }

    TEST_CASE(
        "qsa: s1 layer 3 F1 (the R 512 chunk shape), golden picks fed: every point, own top-k, state at 96, 99, "
        "104") {
        qsa_case(fixture({3}), "s1", 3, schedule("s1", 0), {96, 99, 104}, true);
    }

    // QSA/BREADTH: a set at P = 66 (P mod 4 = 2, state/64 then decode of 64, 65), then one valid row and 31 padded
    // rows of non-zero inputs. Every set's K, V and pooled keys and the whole tail tensor (sets 0–2) read back
    // bitwise as before but the row's own targets: K/V row 66 of set 1 (both heads; tile row 2's bytes of the row)
    // and its tail slot 3·1 + 2. Then the targets hold the step's row. The fixture's options (C 4,096, 3 sets).
    TEST_CASE("qsa: padded rows: one valid row (set 1 at 66) and 31 padded rows write only the row's own targets") {
        t::Fixture& f = small_fixture();
        q::QsaState& st = state(f);
        CHECK(f.config().context_length == kSmallC);
        REQUIRE(st.S() == kSmallC);
        REQUIRE(st.sets() == kSets);
        CHECK(st.format().dtype == ttnn::DataType::BFLOAT8_B);  // kv_format unset: the key's default
        const int i = q::qsa_index(f.recipe().args(), kLayer);
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        load_golden(f, g, 1, 64);
        for (const std::int64_t p : {64, 65}) {
            StepRows r;
            r.add(g, 1, p, ttiom::dense::Mode::Decode);
            qsa_step(d, r);
        }
        std::vector<t::QsaBytes> before;
        for (int u = 0; u < kSets; ++u) {
            before.push_back(t::read_qsa_bytes(st, i, u, st.S()));
        }
        StepRows row;
        row.add(g, 1, 66, ttiom::dense::Mode::Prefill);
        qsa_step(d, row);
        constexpr std::size_t kTailRow = 128 * sizeof(float);
        for (int u = 0; u < kSets; ++u) {
            CAPTURE(u);
            const t::QsaBytes after = t::read_qsa_bytes(st, i, u, st.S());
            const auto own = [&](auto ranges) { return u == 1 ? ranges : decltype(ranges){}; };
            const std::string set = "set " + std::to_string(u);
            const std::size_t k = differing(after.k, before[u].k, own(kv_row_bytes(st, 66)), set + " K");
            const std::size_t v = differing(after.v, before[u].v, own(kv_row_bytes(st, 66)), set + " V");
            const std::size_t pooled = differing(after.pooled, before[u].pooled, {}, set + " pooled keys");
            const std::size_t tail = differing(
                after.tail,
                before[u].tail,
                own(std::vector<std::pair<std::size_t, std::size_t>>{{2 * kTailRow, kTailRow}}),
                set + " tail");
            MESSAGE(
                "padded rows: " << set << " bytes changed outside the valid row's targets: K " << k << " V " << v
                                << " pooled " << pooled << " tail " << tail);
            CHECK(k == 0);
            CHECK(v == 0);
            CHECK(pooled == 0);
            CHECK(tail == 0);
            if (u == 1) {
                CHECK(differing(after.k, before[u].k, {}, "set 1 K row 66") > 0);
                CHECK(differing(after.v, before[u].v, {}, "set 1 V row 66") > 0);
            }
        }
        // The targets hold the step's row: K/V row 66 against golden kv, tail slot 2 against indexer.qk's raw keys.
        const t::QsaRows rows = t::read_qsa_rows(st, i, 1, 67);
        const std::optional<double> bound = t::point_bound("indexer.keys", 0);
        REQUIRE(bound.has_value());
        const auto check = [&](const std::string& what, std::span<const float> dev, std::span<const float> want) {
            const td::Metrics m = td::compare(dev, want);
            report(t::report_line("s1 L3 set 1 " + what, m, std::nullopt, bound), !(m.rel_l2 <= *bound), true);
        };
        check("K row 66", std::span(rows.k).subspan(66 * 512, 512), g.kv(kLayer, "qsa.k", 66, 1).data);
        check("V row 66", std::span(rows.v).subspan(66 * 512, 512), g.kv(kLayer, "qsa.v", 66, 1).data);
        const std::vector<float> qk = g.rows(kLayer, "indexer.qk", 66, 1).data;
        check("tail slot 2", std::span(rows.tail).subspan(2 * 128, 128), std::span(qk).subspan(512, 128));
    }

    // QSA/BREADTH: s1 [64, 96) as two Score16 steps from state/64, (a) in set 0 at rows 0–15 beside padded rows, (b)
    // in set 2 at rows 0–15 beside a decode row of set 1 (positions 0, 1: set 1 reads only rows it wrote) and padded
    // rows; non-zero inputs everywhere, own picks (windows and list entries at u ≠ 0). attn.y rows, own picks less
    // u·S/4, K/V pages of rows [0, 96), pooled keys [0, 24) bitwise equal; 0 valid tail slots at 96.
    TEST_CASE("qsa: set independence: s1 [64, 96) as Score16 in set 0 and in set 2 beside set 1: bitwise equal") {
        t::Fixture& f = small_fixture();
        q::QsaState& st = state(f);
        const int i = q::qsa_index(f.recipe().args(), kLayer);
        const std::int64_t quarter = st.S() / 4;
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        load_golden(f, g, 0, 64);
        load_golden(f, g, 2, 64);
        std::vector<StepOut> a, b;
        for (int k = 0; k < 2; ++k) {
            StepRows r;
            for (std::int64_t p = 64 + (16 * k); p < 80 + (16 * k); ++p) {
                r.add(g, 0, p, ttiom::dense::Mode::Score);
            }
            a.push_back(qsa_step(d, r));
        }
        const t::QsaBytes sa = t::read_qsa_bytes(st, i, 0, 96);
        for (int k = 0; k < 2; ++k) {
            StepRows r;
            for (std::int64_t p = 64 + (16 * k); p < 80 + (16 * k); ++p) {
                r.add(g, 2, p, ttiom::dense::Mode::Score);
            }
            r.add(g, 1, k, ttiom::dense::Mode::Decode);
            b.push_back(qsa_step(d, r));
        }
        const t::QsaBytes sb = t::read_qsa_bytes(st, i, 2, 96);
        for (std::size_t k = 0; k < 2; ++k) {
            CAPTURE(k);
            const t::Captured& ya = a[k].got.at("attn.y");
            const t::Captured& yb = b[k].got.at("attn.y");
            const auto w = static_cast<std::size_t>(ya.width);
            REQUIRE(yb.width == ya.width);
            REQUIRE(ya.values.size() == 16 * w);
            REQUIRE(yb.values.size() == 17 * w);
            const bool y_equal = std::memcmp(ya.values.data(), yb.values.data(), 16 * w * sizeof(float)) == 0;
            const td::Metrics m = td::compare(std::span(yb.values).first(16 * w), ya.values);
            MESSAGE(
                "set independence: step " << k << " attn.y rows 0–15 "
                                          << std::string(y_equal ? "bitwise equal" : "DIFFER") << " (max_abs "
                                          << m.max_abs << ")");
            CHECK(y_equal);
            REQUIRE(a[k].picks.size() == 16 * static_cast<std::size_t>(t::kQsaPicks));
            REQUIRE(b[k].picks.size() == 17 * static_cast<std::size_t>(t::kQsaPicks));
            std::vector<std::int32_t> pb(b[k].picks.begin(), b[k].picks.begin() + (16 * t::kQsaPicks));
            for (std::int32_t& x : pb) {
                x = x == -1 ? -1 : static_cast<std::int32_t>(x - (2 * quarter));
            }
            CHECK(pb == a[k].picks);
        }
        const bool k_equal = sa.k == sb.k, v_equal = sa.v == sb.v;
        const bool pooled_equal = pooled_rows(st, sa.pooled, 0, 24) == pooled_rows(st, sb.pooled, 0, 24);
        MESSAGE(
            "set independence: set 0 against set 2 at 96: K rows [0, 96) "
            << std::string(k_equal ? "equal" : "DIFFER") << ", V " << std::string(v_equal ? "equal" : "DIFFER")
            << ", pooled keys [0, 24) " << std::string(pooled_equal ? "equal" : "DIFFER") << "; valid tail slots "
            << 96 % 4);
        CHECK(k_equal);
        CHECK(v_equal);
        CHECK(pooled_equal);
    }

    TEST_CASE("qsa: Verify Window + partial commit + next window equals sequential decode bitwise") {
        t::Fixture& f = t::Fixture::get(
            {.layers = {kLayer},
             .precision = std::nullopt,
             .top = false,
             .sessions = 2,
             .context_length = kSmallC,
             .verify_rows = 4});
        q::QsaState& st = state(f);
        REQUIRE(st.tail_slots() == 8);
        const int i = q::qsa_index(f.recipe().args(), kLayer);
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();

        // Sequential reference on set 0: 1-row Decode steps at 64, 65, 66, 67, 68, 69.
        load_golden(f, g, 0, 64);
        std::vector<std::vector<float>> ref_y(6);
        for (int k = 0; k < 6; ++k) {
            StepRows r;
            r.add(g, 0, 64 + k, ttiom::dense::Mode::Decode);
            ref_y[static_cast<std::size_t>(k)] = qsa_step(d, r).got.at("attn.y").values;
        }
        const t::QsaRows ref_rows = t::read_qsa_rows(st, i, 0, 70);

        // Verify on set 1: Window 1 [64, 65, 66, 67] (commits 2: 64, 65; exercises p0 = 4 mod 8, k = 3, rows = 2),
        // then Window 2 [66, 67, 68, 69] (commits 4: completes block 16 from ring slots 0, 1 + rows 0, 1).
        load_golden(f, g, 1, 64);
        StepRows w1;
        for (int k = 0; k < 4; ++k) {
            w1.add(g, 1, 64 + k, ttiom::dense::Mode::Verify);
        }
        const StepOut o1 = qsa_step(d, w1);
        const auto width = static_cast<std::size_t>(o1.got.at("attn.y").width);
        const auto& y1 = o1.got.at("attn.y").values;
        for (int k = 0; k < 2; ++k) {
            CAPTURE(k);
            CHECK(
                std::memcmp(
                    y1.data() + (static_cast<std::size_t>(k) * width),
                    ref_y[static_cast<std::size_t>(k)].data(),
                    width * sizeof(float)) == 0);
        }

        StepRows w2;
        for (int k = 0; k < 4; ++k) {
            w2.add(g, 1, 66 + k, ttiom::dense::Mode::Verify);
        }
        const StepOut o2 = qsa_step(d, w2);
        const auto& y2 = o2.got.at("attn.y").values;
        for (int k = 0; k < 4; ++k) {
            CAPTURE(k);
            CHECK(
                std::memcmp(
                    y2.data() + (static_cast<std::size_t>(k) * width),
                    ref_y[static_cast<std::size_t>(2 + k)].data(),
                    width * sizeof(float)) == 0);
        }
        const t::QsaRows got_rows = t::read_qsa_rows(st, i, 1, 70);
        CHECK(std::memcmp(got_rows.k.data(), ref_rows.k.data(), ref_rows.k.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(got_rows.v.data(), ref_rows.v.data(), ref_rows.v.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(got_rows.pooled.data(), ref_rows.pooled.data(), ref_rows.pooled.size() * sizeof(float)) == 0);
    }

    TEST_CASE(
        "qsa: fused 4C+4D op dispatch uses qsa_scan + qsa_topk + qsa_attention_groups + qsa_out_gate on Backbone "
        "decode only") {
        struct DispatchOutcome {
            std::shared_ptr<OpDispatchLog> log;
            q::QsaSelectDispatchStats stats;
            std::optional<ttnn::DataType> probed_scores_dtype;
        };
        class ScoresDtypeSink final : public ttiom::dense::PointSink {
        public:
            explicit ScoresDtypeSink(ttiom::dense::PointSink& inner) : inner_(inner) {}
            void step_begin(const ttiom::dense::Step& s) override { inner_.step_begin(s); }
            bool runs_layer(int layer) const override { return inner_.runs_layer(layer); }
            void step_end() override { inner_.step_end(); }
            bool preserves_fused_path() const override { return inner_.preserves_fused_path(); }
            bool wants(std::string_view name) const override { return name == q::kQsaOwnScores || inner_.wants(name); }
            void at_point(
                std::string_view name,
                int layer,
                ttnn::Tensor& t,
                int rows,
                const ttiom::dense::PointMap* map) override {
                if (name == q::kQsaOwnScores) {
                    scores_dtype = t.dtype();
                }
                inner_.at_point(name, layer, t, rows, map);
            }
            std::optional<ttnn::DataType> scores_dtype;

        private:
            ttiom::dense::PointSink& inner_;
        };
        const auto record_dispatch = [](bool qsa_fused, int R, bool score_fp32) -> DispatchOutcome {
            t::Fixture& f = fused_stage_fixture(qsa_fused, score_fp32);
            t::Driver d(f, "s1", kLayer);
            const t::Golden& g = d.golden();
            load_golden(f, g, 0, 64);
            q::Stage& qsa_stage = *d.program(R).slots().qsa;
            q::enable_qsa_select_telemetry(qsa_stage, true);
            q::reset_qsa_select_dispatch_stats(qsa_stage);
            StepRows row;
            row.add(g, 0, 64, R == t::kDecodeR ? ttiom::dense::Mode::Decode : ttiom::dense::Mode::Prefill);
            std::shared_ptr<OpDispatchLog> recorded;
            std::optional<ttnn::DataType> scores_dtype;
            d.run_step(row.step(), R, {"attn.y"}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                const t::HostTensor<float> x = c.golden_padded("attn.x");
                c.write(b.attn_x, x);
                c.write(b.attn_x32, x);
                if (b.handoff.qsa_reads_l1 && b.attn_x32_l1.has_value()) {
                    ttnn::to_memory_config(b.attn_x32, b.attn_x32_l1->memory_config(), std::nullopt, *b.attn_x32_l1);
                }
                ttiom::dense::PointSink* const prev = d.env(R).points;
                ScoresDtypeSink sink(*prev);
                d.env(R).points = &sink;
                {
                    ScopedOpDispatchLog scope;
                    c.program.slots().qsa->run(kLayer);
                    recorded = scope.log;
                }
                d.env(R).points = prev;
                scores_dtype = sink.scores_dtype;
                c.point("attn.y", b.attn_y);
            });
            const q::QsaSelectDispatchStats stats = q::qsa_select_dispatch_stats(qsa_stage);
            q::enable_qsa_select_telemetry(qsa_stage, false);
            REQUIRE(recorded != nullptr);
            return {.log = std::move(recorded), .stats = stats, .probed_scores_dtype = scores_dtype};
        };

        // Fused Backbone decode (R == 32): scan + topk + group gather + output gate, no legacy ops, for both score
        // dtypes. Driver::run_step attaches EagerMode (probing=true, wants()=true), so qsa_proj runs while 4A+4B prep
        // takes the eager internal-point fallback, and qsa_scan runs with qsa_topk taking the shortcut row.
        for (const bool score_fp32 : {false, true}) {
            CAPTURE(score_fp32);
            const DispatchOutcome out = record_dispatch(true, t::kDecodeR, score_fp32);
            CHECK(out.log->count("QsaProjDeviceOperation") == 1U);
            CHECK(out.log->count("QsaScanDeviceOperation") == 1U);
            CHECK(out.log->count("QsaTopkDeviceOperation") == 1U);
            CHECK(out.log->count("QsaAttentionGroupsDeviceOperation") == 1U);
            CHECK(out.log->count("QsaOutGateDeviceOperation") == 1U);
            CHECK(out.log->count("QsaIndexListDeviceOperation") == 0U);
            CHECK(out.log->count("QsaAttentionDeviceOperation") == 0U);
            CHECK(out.stats.last_scorer == q::QsaScorerPath::QsaScan);
            CHECK(out.stats.topk_path == q::QsaTopkPath::FusedRadix);
            CHECK(out.stats.qsa_scan_steps == 1U);
            CHECK(out.stats.scorer_skipped_steps == 0U);
            CHECK(out.stats.legacy_scorer_steps == 0U);
            CHECK(out.stats.topk_telemetry_enabled);
            // Default qsa_topk_desc=true uses FusedBf16 (shortcut enabled) for BF16 scores and DescendingScore
            // (always ranks, no shortcut) for FP32 scores.
            CHECK(out.stats.topk_shortcut_rows == (score_fp32 ? 0U : 1U));
            CHECK(out.stats.topk_radix_rows == (score_fp32 ? 1U : 0U));
            REQUIRE(out.probed_scores_dtype.has_value());
            CHECK(*out.probed_scores_dtype == (score_fp32 ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16));
        }

        // Unfused Backbone decode (R == 32): legacy scorer/topk + index_list + qsa_attention only (bf16 scores).
        {
            const DispatchOutcome out = record_dispatch(false, t::kDecodeR, false);
            CHECK(out.log->count("QsaProjDeviceOperation") == 0U);
            CHECK(out.log->count("QsaPrepDeviceOperation") == 0U);
            CHECK(out.log->count("QsaIndexPrepDeviceOperation") == 0U);
            CHECK(out.log->count("QsaScanDeviceOperation") == 0U);
            CHECK(out.log->count("QsaTopkDeviceOperation") == 0U);
            CHECK(out.log->count("QsaIndexListDeviceOperation") == 1U);
            CHECK(out.log->count("QsaAttentionDeviceOperation") == 1U);
            CHECK(out.log->count("QsaAttentionGroupsDeviceOperation") == 0U);
            CHECK(out.log->count("QsaOutGateDeviceOperation") == 0U);
            CHECK(out.stats.last_scorer == q::QsaScorerPath::IndexerScoreDsa);
            CHECK(out.stats.topk_path == q::QsaTopkPath::LegacyTopkLarge);
            CHECK(out.stats.legacy_scorer_steps == 1U);
            CHECK_FALSE(out.stats.topk_telemetry_enabled);
            REQUIRE(out.probed_scores_dtype.has_value());
            CHECK(*out.probed_scores_dtype == ttnn::DataType::BFLOAT16);
        }

        // Prefill chunk (R == 512) with qsa_fused=true: uses qsa_proj prefill over single-copy packed weights, and
        // falls back to unfused prep + legacy scorer/topk + index_list + qsa_attention (bf16 scores either setting).
        for (const bool score_fp32 : {false, true}) {
            CAPTURE(score_fp32);
            const DispatchOutcome out = record_dispatch(true, t::kChunkR, score_fp32);
            CHECK(out.log->count("QsaProjDeviceOperation") == 1U);
            CHECK(out.log->count("QsaPrepDeviceOperation") == 0U);
            CHECK(out.log->count("QsaIndexPrepDeviceOperation") == 0U);
            CHECK(out.log->count("QsaScanDeviceOperation") == 0U);
            CHECK(out.log->count("QsaTopkDeviceOperation") == 0U);
            CHECK(out.log->count("QsaIndexListDeviceOperation") == 1U);
            CHECK(out.log->count("QsaAttentionDeviceOperation") == 1U);
            CHECK(out.log->count("QsaAttentionGroupsDeviceOperation") == 0U);
            CHECK(out.log->count("QsaOutGateDeviceOperation") == 0U);
            CHECK(out.stats.last_scorer == q::QsaScorerPath::IndexerScoreDsa);
            CHECK(out.stats.topk_path == q::QsaTopkPath::LegacyTopkLarge);
            CHECK(out.stats.legacy_scorer_steps == 1U);
            CHECK_FALSE(out.stats.topk_telemetry_enabled);
            REQUIRE(out.probed_scores_dtype.has_value());
            CHECK(*out.probed_scores_dtype == ttnn::DataType::BFLOAT16);
        }
    }

    TEST_CASE("qsa: fused 4C+4D DRAM omits list_ and weights_ and preallocates scores_ on Backbone decode only") {
        ttnn::MeshDevice& dev = device();
        const auto dram_banks =
            static_cast<std::uint64_t>(dev.allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM));
        REQUIRE(dram_banks > 0U);

        const auto measure_tensor_dram = [&](ttnn::Shape shape, ttnn::DataType dtype, ttnn::Layout layout) {
            const std::uint64_t before = td::alloc_totals(dev).dram;
            ttnn::Tensor tmp =
                ttnn::zeros(std::move(shape), dtype, layout, std::ref(dev), tt::tt_metal::MemoryConfig{});
            const std::uint64_t after = td::alloc_totals(dev).dram;
            REQUIRE(after >= before);
            return (after - before) * dram_banks;
        };

        const auto measure_backbone_dram = [&](bool qsa_fused, int R, bool score_fp32) {
            t::Fixture& f = fused_stage_fixture(qsa_fused, score_fp32);
            t::Driver d(f, "s1", kLayer);
            q::StageEnv& env = d.program(R).env();
            const std::uint64_t before = td::alloc_totals(dev).dram;
            auto stage = q::make_qsa(env);
            const std::uint64_t after = td::alloc_totals(dev).dram;
            REQUIRE(after >= before);
            return (after - before) * dram_banks;
        };

        const std::uint32_t T = state(fused_stage_fixture(true)).pooled(0).logical_shape()[2];
        const std::uint64_t list_dram =
            measure_tensor_dram(ttnn::Shape({1, 1, 32, 2052}), ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR);
        const std::uint64_t weights_dram =
            measure_tensor_dram(ttnn::Shape({1, 1, 32, 4}), ttnn::DataType::BFLOAT16, ttnn::Layout::TILE);
        const std::uint64_t scores_dram =
            measure_tensor_dram(ttnn::Shape({1, 1, 32, T}), ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR);
        const std::uint64_t scores_fp32_dram =
            measure_tensor_dram(ttnn::Shape({1, 1, 32, T}), ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR);
        CHECK(scores_fp32_dram > scores_dram);

        const std::uint64_t fused_32_bf16 = measure_backbone_dram(true, t::kDecodeR, false);
        const std::uint64_t fused_32_fp32 = measure_backbone_dram(true, t::kDecodeR, true);
        const std::uint64_t unfused_32 = measure_backbone_dram(false, t::kDecodeR, false);
        CHECK_FALSE(fused_stage_fixture(true, false).recipe().qsa_score_fp32());
        CHECK(fused_stage_fixture(true, true).recipe().qsa_score_fp32());
        CHECK(unfused_32 + scores_dram >= fused_32_bf16 + list_dram + weights_dram);
        CHECK(fused_32_fp32 >= fused_32_bf16 + (scores_fp32_dram - scores_dram));

        // Prefill chunk (R == 512) still allocates list_ (and omits qp_/qk_pad_ when qsa_packed_ is active); scores_ is
        // not allocated, so score_fp32 does not change its footprint.
        const std::uint64_t fused_512 = measure_backbone_dram(true, t::kChunkR, false);
        const std::uint64_t unfused_512 = measure_backbone_dram(false, t::kChunkR, false);
        CHECK(fused_512 <= unfused_512);
        CHECK(measure_backbone_dram(true, t::kChunkR, true) == fused_512);

        // Drafter QSA at R == 32 uses unpacked Drafter weights (Recipe forces qsa_fused=false for Drafter), keeps
        // list_ and weights_, and omits scores_ even when env.qsa_fused == true.
        t::Fixture& drafter_weights_fixture = fused_stage_fixture(false, false);
        const auto measure_drafter_dram = [&](bool qsa_fused) {
            t::Fixture& f = fused_stage_fixture(qsa_fused, false);
            t::Driver d(f, "s1", kLayer);
            q::StageEnv& base = d.program(t::kDecodeR).env();
            q::SessionState drafter_state;
            drafter_state.qsa = std::make_unique<q::QsaState>(
                base.args, dev, q::QsaShape{.context_length = 128, .format = state(f).format(), .drafter = true}, 1);
            q::StageEnv env{
                .device = base.device,
                .args = base.args,
                .weights = drafter_weights_fixture.recipe().weights(),
                .options = base.options,
                .buffers = base.buffers,
                .tables = base.tables,
                .R = base.R,
                .precision = base.precision,
                .shape = base.shape,
                .state = drafter_state,
                .gr_fused = base.gr_fused,
                .gr_deferred_norm = base.gr_deferred_norm,
                .qsa_fused = base.qsa_fused,
                .qsa_score_fp32 = false,
                .host_head_bf16 = base.host_head_bf16};
            const std::uint64_t before = td::alloc_totals(dev).dram;
            auto stage = q::make_drafter_qsa(env, kLayer, false);
            const std::uint64_t after = td::alloc_totals(dev).dram;
            REQUIRE(after >= before);
            return (after - before) * dram_banks;
        };
        const std::uint64_t drafter_fused_32 = measure_drafter_dram(true);
        const std::uint64_t drafter_unfused_32 = measure_drafter_dram(false);
        CHECK(drafter_fused_32 == drafter_unfused_32);
        CHECK(drafter_fused_32 + scores_dram >= fused_32_bf16 + list_dram + weights_dram);
    }

    TEST_CASE("qsa: fused 4D s1 layer 3 F2 passes bounds with index_overrides and matches unfused within Reordered") {
        const t::Schedule& s = schedule("s1", 1);
        const CaseResult unfused = qsa_case(fused_stage_fixture(false), "s1", kLayer, s, {64, 96, 99, 104}, true);
        const CaseResult fused = qsa_case(fused_stage_fixture(true), "s1", kLayer, s, {64, 96, 99, 104}, true);
        for (const std::string& point : {"qsa.attn", "qsa.gated", "attn.y"}) {
            CAPTURE(point);
            const t::Captured& a = unfused.got.at(point);
            const t::Captured& b = fused.got.at(point);
            REQUIRE(a.positions == b.positions);
            REQUIRE(a.values.size() == b.values.size());
            const td::Metrics m = td::compare(b.values, a.values);
            CHECK(m.rel_l2 < 1e-3);
            CHECK(m.pcc > 0.99999);
        }
    }

    TEST_CASE("qsa fused R=32: GR-HANDOFF qsa_reads_l1 opt-in matrix, packed weight config, and DRAM-poison proof") {
        t::Fixture& fused_gr = t::Fixture::get(
            {.layers = {kLayer}, .top = false, .context_length = kSmallC, .gr_fused = true, .qsa_fused = true});
        t::Fixture& unfused_gr = t::Fixture::get(
            {.layers = {kLayer}, .top = false, .context_length = kSmallC, .gr_fused = true, .qsa_fused = false});
        t::Fixture& fused_nogr = t::Fixture::get(
            {.layers = {kLayer}, .top = false, .context_length = kSmallC, .gr_fused = false, .qsa_fused = true});

        REQUIRE(fused_gr.recipe().qsa_fused());
        REQUIRE_FALSE(unfused_gr.recipe().qsa_fused());
        REQUIRE(fused_nogr.recipe().qsa_fused());

        // Packed device weights match qsa_proj_weight_memory_config on fused Backbone.
        const ttiom::ops::DenseStreamDeviceInfo info = ttiom::ops::dense_stream_device_info(device());
        struct WeightCheck {
            const char* name;
            ttiom::ops::QsaProjKind kind;
            std::uint32_t n;
        };
        for (const WeightCheck& wc : std::array<WeightCheck, 4>{{
                 {"self_attn.q_proj.weight", ttiom::ops::QsaProjKind::QGate, 8192U},
                 {"self_attn.k_proj.weight", ttiom::ops::QsaProjKind::K, 512U},
                 {"self_attn.v_proj.weight", ttiom::ops::QsaProjKind::V, 512U},
                 {"self_attn.indexer.index_qk_proj.weight", ttiom::ops::QsaProjKind::IndexQK, 640U},
             }}) {
            CAPTURE(wc.name);
            const ttnn::Tensor& w = fused_gr.recipe().weights().at(kLayer, wc.name);
            const auto expected_mc = ttiom::ops::qsa_proj_weight_memory_config(wc.kind, 2048U, wc.n, info, device());
            CHECK(w.memory_config() == expected_mc);
        }

        t::Driver d_fg(fused_gr, "s1", kLayer);
        t::Driver d_ug(unfused_gr, "s1", kLayer);
        t::Driver d_fn(fused_nogr, "s1", kLayer);

        // Opt-in matrix: qsa_reads_l1 is true only when qsa_fused && gr_fused && R == 32.
        q::Program& p_fg32 = d_fg.program(t::kDecodeR);
        CHECK(p_fg32.buffers().attn_x32_l1.has_value());
        CHECK(p_fg32.buffers().handoff.qsa_reads_l1);
        CHECK_FALSE(d_fg.program(t::kChunkR).buffers().handoff.qsa_reads_l1);
        CHECK_FALSE(d_ug.program(t::kDecodeR).buffers().handoff.qsa_reads_l1);
        CHECK_FALSE(d_fn.program(t::kDecodeR).buffers().handoff.qsa_reads_l1);

        // Poisoned-DRAM proof on fused 4A+4B (points == nullptr): poisoning DRAM attn_x32 leaves attn_y and state
        // bitwise identical, proving ops::qsa_proj reads *b.attn_x32_l1 directly.
        q::QsaState& st = state(fused_gr);
        const int qi = q::qsa_index(fused_gr.recipe().args(), kLayer);
        const t::Golden& g = d_fg.golden();
        auto* saved_points = d_fg.env(t::kDecodeR).points;
        d_fg.env(t::kDecodeR).points = nullptr;
        struct RestorePoints {
            ttiom::dense::PointSink*& slot;
            ttiom::dense::PointSink* prev;
            ~RestorePoints() { slot = prev; }
        } restore_pts{d_fg.env(t::kDecodeR).points, saved_points};

        const std::vector<std::int32_t> tok{g.tokens()[64]};
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Decode, .tokens = tok, .start_pos = 64, .logits = ttiom::dense::Logits::Last};
        p_fg32.tables({&step, 1});
        p_fg32.write_tables(0);

        t::StepContext ctx{.driver = d_fg, .program = p_fg32, .step = step, .layer = kLayer, .first = 64, .rows = 1};
        const t::HostTensor<float> x_clean = ctx.golden_padded("attn.x");
        const t::HostTensor<float> x_poison{
            {t::kDecodeR, t::kDim}, std::vector<float>(static_cast<std::size_t>(t::kDecodeR) * t::kDim, 777.0f)};

        auto run_once = [&](bool poison_dram) {
            load_golden(fused_gr, g, 0, 64);
            q::Buffers& b = p_fg32.buffers();
            ctx.write(b.attn_x32, x_clean);
            ttnn::to_memory_config(b.attn_x32, b.attn_x32_l1->memory_config(), std::nullopt, *b.attn_x32_l1);
            if (poison_dram) {
                ctx.write(b.attn_x32, x_poison);
            }
            p_fg32.slots().qsa->run(kLayer);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            return std::pair{t::read_floats(b.attn_y), t::read_qsa_bytes(st, qi, 0, 65)};
        };

        const auto [y_clean, s_clean] = run_once(false);
        const auto [y_poison, s_poison] = run_once(true);
        const std::size_t row_bytes = static_cast<std::size_t>(t::kDim) * sizeof(float);
        CHECK(std::memcmp(y_clean.data(), y_poison.data(), row_bytes) == 0);
        CHECK(s_clean.k == s_poison.k);
        CHECK(s_clean.v == s_poison.v);
        CHECK(s_clean.pooled == s_poison.pooled);
        CHECK(s_clean.tail == s_poison.tail);
    }

    TEST_CASE("qsa fused R=32: redundant decode scratch is omitted from Program DRAM allocation") {
        t::Fixture& fused_f = t::Fixture::get(
            {.layers = {kLayer}, .top = false, .context_length = kSmallC, .gr_fused = true, .qsa_fused = true});
        t::Fixture& unfused_f = t::Fixture::get(
            {.layers = {kLayer}, .top = false, .context_length = kSmallC, .gr_fused = true, .qsa_fused = false});
        const std::uint64_t dram_banks =
            static_cast<std::uint64_t>(device().dram_grid_size().x) * device().dram_grid_size().y;
        const auto measure_program_dram = [&](t::Fixture& f) {
            ttiom::dense::ShapeEnv senv{.device = device(), .R = t::kDecodeR, .config = f.config(), .points = nullptr};
            const std::uint64_t before =
                device().allocator()->get_statistics(tt::tt_metal::BufferType::DRAM).total_allocated_bytes;
            auto prog = f.recipe().program(senv);
            const std::uint64_t after =
                device().allocator()->get_statistics(tt::tt_metal::BufferType::DRAM).total_allocated_bytes;
            prog.reset();
            return (after - before) * dram_banks;
        };
        const std::uint64_t unfused_bytes = measure_program_dram(unfused_f);
        const std::uint64_t fused_bytes = measure_program_dram(fused_f);
        MESSAGE(
            "QSA decode Program(R=32) DRAM: unfused "
            << unfused_bytes << " B, fused " << fused_bytes << " B (saved "
            << (static_cast<std::int64_t>(unfused_bytes) - static_cast<std::int64_t>(fused_bytes)) << " B)");
        CHECK(fused_bytes + (std::uint64_t{2} << 20) <= unfused_bytes);
    }

    TEST_CASE("qsa fused: s1 layer 3 F2 and F1 eager internal-point golden run passes all bounds") {
        t::Fixture& f = fused_stage_fixture(true);
        REQUIRE(f.recipe().qsa_fused());
        qsa_case(f, "s1", kLayer, schedule("s1", 1), {64, 96, 99, 104}, true);
        qsa_case(f, "s1", kLayer, schedule("s1", 0), {96, 99, 104}, true);
    }

    TEST_CASE("qsa fused R=32: fused 4A+4B dispatches fused ops and matches unfused on newly written slices") {
        t::Fixture& uf = t::Fixture::get(
            {.layers = {kLayer}, .top = false, .context_length = kSmallC, .gr_fused = true, .qsa_fused = false});
        t::Fixture& ff = t::Fixture::get(
            {.layers = {kLayer}, .top = false, .context_length = kSmallC, .gr_fused = true, .qsa_fused = true});
        const int qi = q::qsa_index(uf.recipe().args(), kLayer);
        t::Driver du(uf, "s1", kLayer);
        t::Driver df(ff, "s1", kLayer);
        const t::Golden& g = du.golden();

        class ScoreOnlySink final : public ttiom::dense::PointSink {
        public:
            void step_begin(const ttiom::dense::Step&) override {}
            bool runs_layer(int) const override { return true; }
            void step_end() override {}
            bool preserves_fused_path() const override { return true; }
            bool wants(std::string_view name) const override {
                return name == q::kQsaOwnPicks || name == q::kQsaOwnScores;
            }
            void at_point(std::string_view, int, ttnn::Tensor&, int, const ttiom::dense::PointMap*) override {}
        };

        auto check_fused_4ab_dispatch = [](const OpDispatchLog& log) {
            CHECK(log.count("QsaProjDeviceOperation") == 1U);
            CHECK(log.count("QsaPrepDeviceOperation") == 1U);
            CHECK(log.count("QsaIndexPrepDeviceOperation") == 0U);
            CHECK(log.count("BlockNormDeviceOperation") == 0U);
            CHECK(log.count("TileRowWriteDeviceOperation") == 0U);
            CHECK(log.count("RowWriteDeviceOperation") == 0U);
        };

        auto run_4 = [&](t::Fixture& f, t::Driver& d, ttiom::dense::PointSink* sink, bool check_dispatch) {
            q::Program& p = d.program(t::kDecodeR);
            auto* saved = d.env(t::kDecodeR).points;
            d.env(t::kDecodeR).points = sink;
            struct Guard {
                ttiom::dense::PointSink*& slot;
                ttiom::dense::PointSink* prev;
                ~Guard() { slot = prev; }
            } guard{d.env(t::kDecodeR).points, saved};

            load_golden(f, g, 0, 64);
            std::vector<std::vector<float>> ys;
            for (std::int64_t pos = 64; pos < 68; ++pos) {
                const std::vector<std::int32_t> tok{g.tokens()[static_cast<std::size_t>(pos)]};
                const ttiom::dense::Step step{
                    .mode = ttiom::dense::Mode::Decode,
                    .tokens = tok,
                    .start_pos = pos,
                    .logits = ttiom::dense::Logits::Last};
                p.tables({&step, 1});
                p.write_tables(0);
                t::StepContext ctx{.driver = d, .program = p, .step = step, .layer = kLayer, .first = pos, .rows = 1};
                const t::HostTensor<float> x = ctx.golden_padded("attn.x");
                q::Buffers& b = p.buffers();
                ctx.write(b.attn_x, x);
                ctx.write(b.attn_x32, x);
                if (b.handoff.qsa_reads_l1 && b.attn_x32_l1.has_value()) {
                    ttnn::to_memory_config(b.attn_x32, b.attn_x32_l1->memory_config(), std::nullopt, *b.attn_x32_l1);
                }
                if (check_dispatch && pos == 64) {
                    ScopedOpDispatchLog scope;
                    p.slots().qsa->run(kLayer);
                    check_fused_4ab_dispatch(*scope.log);
                } else {
                    p.slots().qsa->run(kLayer);
                }
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
                std::vector<float> y = t::read_floats(b.attn_y);
                y.resize(static_cast<std::size_t>(t::kDim));
                ys.push_back(std::move(y));
            }
            return std::pair{std::move(ys), t::read_qsa_rows(state(f), qi, 0, 68)};
        };

        const auto [yu, ru] = run_4(uf, du, nullptr, false);
        const auto [yf, rf] = run_4(ff, df, nullptr, true);
        // Also prove a PointSink whose wants() returns false for internal points dispatches fused 4A+4B.
        ScoreOnlySink score_sink;
        (void)run_4(ff, df, &score_sink, true);

        for (std::size_t k = 0; k < 4; ++k) {
            const td::Metrics m = td::compare(yf[k], yu[k]);
            MESSAGE(
                "fused vs unfused L3 pos " << (64 + k) << " attn.y: rel_l2 " << m.rel_l2 << " max_abs " << m.max_abs
                                           << " pcc " << m.pcc);
            CHECK(m.rel_l2 < 1e-3);
        }
        // Compare only the newly written rows (K/V rows [64, 68) and pooled row [16, 17)), not the 64 pre-loaded rows.
        constexpr std::size_t kKvRowElems = 2U * 256U;
        constexpr std::size_t kPoolRowElems = 128U;
        const auto slice = [](const std::vector<float>& v, std::size_t first_row, std::size_t rows, std::size_t w) {
            REQUIRE(v.size() >= (first_row + rows) * w);
            return std::span<const float>(v).subspan(first_row * w, rows * w);
        };
        const td::Metrics mk = td::compare(slice(rf.k, 64, 4, kKvRowElems), slice(ru.k, 64, 4, kKvRowElems));
        const td::Metrics mv = td::compare(slice(rf.v, 64, 4, kKvRowElems), slice(ru.v, 64, 4, kKvRowElems));
        const td::Metrics mp =
            td::compare(slice(rf.pooled, 16, 1, kPoolRowElems), slice(ru.pooled, 16, 1, kPoolRowElems));
        MESSAGE(
            "fused vs unfused L3 new rows [64..68)/[16]: K rel_l2="
            << mk.rel_l2 << " max_abs=" << mk.max_abs << " | V rel_l2=" << mv.rel_l2 << " max_abs=" << mv.max_abs
            << " | pooled rel_l2=" << mp.rel_l2 << " max_abs=" << mp.max_abs);
        CHECK(mk.rel_l2 < 1e-3);
        CHECK(mv.rel_l2 < 1e-3);
        CHECK(mp.rel_l2 < 1e-3);
    }

    TEST_CASE("qsa: dense_stream o_proj BankOrder bitwise equal to legacy across QSA modes, 1-4/16 rows and R=2048") {
        constexpr int kL = 3;
        const auto equal_bits = [](std::span<const float> a, std::span<const float> b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        for (const bool qsa_fused : {false, true}) {
            CAPTURE(qsa_fused);
            t::Fixture& f_stream = t::Fixture::get(
                {.layers = {kL},
                 .top = false,
                 .sessions = 1,
                 .context_length = kSmallC,
                 .qsa_fused = qsa_fused,
                 .dense_stream = true,
                 .dense_reordered = false});
            t::Fixture& f_legacy = t::Fixture::get(
                {.layers = {kL},
                 .top = false,
                 .sessions = 1,
                 .context_length = kSmallC,
                 .qsa_fused = qsa_fused,
                 .dense_stream = false,
                 .dense_reordered = false});
            CHECK(
                f_stream.recipe().weights().plan("layers.3.self_attn.o_proj.weight").layout.kind ==
                ttiom::dense::LayoutKind::BankOrder);
            CHECK(
                f_legacy.recipe().weights().plan("layers.3.self_attn.o_proj.weight").layout.kind ==
                ttiom::dense::LayoutKind::WidthSharded);

            t::Driver ds(f_stream, "s1", kL);
            t::Driver dl(f_legacy, "s1", kL);
            const t::Golden& g = ds.golden();

            // 1, 4, and 16 live rows at R=32.
            for (const int n_rows : {1, 4, 16}) {
                CAPTURE(n_rows);
                std::vector<std::int32_t> ids;
                std::vector<std::int32_t> sess(static_cast<std::size_t>(n_rows), 0);
                std::vector<std::int64_t> pos;
                std::vector<ttiom::dense::Mode> modes(
                    static_cast<std::size_t>(n_rows),
                    n_rows == 16 ? ttiom::dense::Mode::Score : ttiom::dense::Mode::Decode);
                for (int i = 0; i < n_rows; ++i) {
                    ids.push_back(g.tokens().at(static_cast<std::size_t>(64 + i)));
                    pos.push_back(64 + i);
                }
                const ttiom::dense::Step step{
                    .mode = modes[0],
                    .tokens = ids,
                    .start_pos = 64,
                    .logits = ttiom::dense::Logits::Last,
                    .sessions = sess,
                    .positions = pos,
                    .modes = modes};
                load_golden(f_stream, g, 0, 64);
                const auto cap_s = ds.run_step(step, t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) {
                    c.write(c.program.buffers().attn_x, "attn.x");
                    c.write(c.program.buffers().attn_x32, "attn.x");
                    c.program.slots().qsa->run(kL);
                    c.program.env().point("attn.y", kL, c.program.buffers().attn_y);
                });
                load_golden(f_legacy, g, 0, 64);
                const auto cap_l = dl.run_step(step, t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) {
                    c.write(c.program.buffers().attn_x, "attn.x");
                    c.write(c.program.buffers().attn_x32, "attn.x");
                    c.program.slots().qsa->run(kL);
                    c.program.env().point("attn.y", kL, c.program.buffers().attn_y);
                });
                CHECK(equal_bits(cap_s.at("attn.y").values, cap_l.at("attn.y").values));
            }

            // R=2048 Chunk Step (unfused QSA).
            if (!qsa_fused) {
                ds.chunk_R = 2048;
                dl.chunk_R = 2048;
                std::vector<std::int32_t> ids(64);
                std::vector<std::int32_t> sess(64, 0);
                for (int i = 0; i < 64; ++i) {
                    ids[static_cast<std::size_t>(i)] = g.tokens().at(static_cast<std::size_t>(i));
                }
                const ttiom::dense::Step step{
                    .mode = ttiom::dense::Mode::Prefill,
                    .tokens = ids,
                    .start_pos = 0,
                    .logits = ttiom::dense::Logits::Last,
                    .sessions = sess};
                const auto cap_s = ds.run_step(step, 2048, {"attn.y"}, [&](t::StepContext& c) {
                    c.write(c.program.buffers().attn_x, "attn.x");
                    c.write(c.program.buffers().attn_x32, "attn.x");
                    c.program.slots().qsa->run(kL);
                    c.program.env().point("attn.y", kL, c.program.buffers().attn_y);
                });
                const auto cap_l = dl.run_step(step, 2048, {"attn.y"}, [&](t::StepContext& c) {
                    c.write(c.program.buffers().attn_x, "attn.x");
                    c.write(c.program.buffers().attn_x32, "attn.x");
                    c.program.slots().qsa->run(kL);
                    c.program.env().point("attn.y", kL, c.program.buffers().attn_y);
                });
                CHECK(equal_bits(cap_s.at("attn.y").values, cap_l.at("attn.y").values));
            }
        }
    }

    TEST_CASE("qsa: STREAM-REST q_proj BankOrder Reordered (L1 repeat) across 1-4/16 rows, R=2048, trace == eager") {
        constexpr int kL = 3;
        const auto equal_bits = [](std::span<const float> a, std::span<const float> b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        t::Fixture& f_reord = t::Fixture::get({
            .layers = {kL},
            .top = false,
            .sessions = 1,
            .context_length = kSmallC,
            .qsa_fused = false,
            .dense_stream = true,
            .dense_reordered = true,
        });
        t::Fixture& f_exact = t::Fixture::get({
            .layers = {kL},
            .top = false,
            .sessions = 1,
            .context_length = kSmallC,
            .qsa_fused = false,
            .dense_stream = true,
            .dense_reordered = false,
        });
        t::Fixture& f_legacy = t::Fixture::get({
            .layers = {kL},
            .top = false,
            .sessions = 1,
            .context_length = kSmallC,
            .qsa_fused = false,
            .dense_stream = false,
            .dense_reordered = false,
        });
        CHECK(
            f_reord.recipe().weights().plan("layers.3.self_attn.q_proj.weight").layout.kind ==
            ttiom::dense::LayoutKind::BankOrder);
        CHECK(
            f_reord.recipe().weights().plan("layers.3.self_attn.q_proj.weight").layout.k_order ==
            ttiom::dense::KOrder::Reordered);
        CHECK(
            f_reord.recipe().weights().plan("layers.3.self_attn.k_proj.weight").layout.kind ==
            ttiom::dense::LayoutKind::WidthSharded);
        CHECK(
            f_reord.recipe().weights().plan("layers.3.self_attn.v_proj.weight").layout.kind ==
            ttiom::dense::LayoutKind::WidthSharded);
        CHECK(
            f_reord.recipe().weights().plan("layers.3.self_attn.indexer.index_qk_proj.weight").layout.kind ==
            ttiom::dense::LayoutKind::WidthSharded);
        CHECK(
            f_exact.recipe().weights().plan("layers.3.self_attn.q_proj.weight").layout.kind ==
            ttiom::dense::LayoutKind::Interleaved);

        t::Driver dr(f_reord, "s1", kL);
        t::Driver de(f_exact, "s1", kL);
        t::Driver dl(f_legacy, "s1", kL);
        const t::Golden& g = dr.golden();

        for (const int n_rows : {1, 2, 4, 16}) {
            CAPTURE(n_rows);
            std::vector<std::int32_t> ids;
            std::vector<std::int32_t> sess(static_cast<std::size_t>(n_rows), 0);
            std::vector<std::int64_t> pos;
            std::vector<ttiom::dense::Mode> modes(
                static_cast<std::size_t>(n_rows),
                n_rows == 16 ? ttiom::dense::Mode::Score : ttiom::dense::Mode::Decode);
            for (int i = 0; i < n_rows; ++i) {
                ids.push_back(g.tokens().at(static_cast<std::size_t>(64 + i)));
                pos.push_back(64 + i);
            }
            const ttiom::dense::Step step{
                .mode = modes[0],
                .tokens = ids,
                .start_pos = 64,
                .logits = ttiom::dense::Logits::Last,
                .sessions = sess,
                .positions = pos,
                .modes = modes};
            const auto run_one = [&](t::Fixture& f, t::Driver& d) {
                load_golden(f, g, 0, 64);
                return d
                    .run_step(
                        step,
                        t::kDecodeR,
                        {"attn.y"},
                        [&](t::StepContext& c) {
                            c.write(c.program.buffers().attn_x, "attn.x");
                            c.write(c.program.buffers().attn_x32, "attn.x");
                            c.program.slots().qsa->run(kL);
                            c.program.env().point("attn.y", kL, c.program.buffers().attn_y);
                        })
                    .at("attn.y")
                    .values;
            };
            const std::vector<float> yr = run_one(f_reord, dr);
            const std::vector<float> ye = run_one(f_exact, de);
            const std::vector<float> yl = run_one(f_legacy, dl);
            CHECK(equal_bits(ye, yl));
            const auto m = ttiom::test::dense::compare(yr, yl);
            CHECK(m.rel_l2 < 1e-4);
        }

        // R=2048 Chunk Step with BankOrder q_proj unpack.
        {
            dr.chunk_R = 2048;
            dl.chunk_R = 2048;
            std::vector<std::int32_t> ids(64);
            std::vector<std::int32_t> sess(64, 0);
            for (int i = 0; i < 64; ++i) {
                ids[static_cast<std::size_t>(i)] = g.tokens().at(static_cast<std::size_t>(i));
            }
            const ttiom::dense::Step step{
                .mode = ttiom::dense::Mode::Prefill,
                .tokens = ids,
                .start_pos = 0,
                .logits = ttiom::dense::Logits::Last,
                .sessions = sess};
            const auto yr = dr.run_step(
                                  step,
                                  2048,
                                  {"attn.y"},
                                  [&](t::StepContext& c) {
                                      c.write(c.program.buffers().attn_x, "attn.x");
                                      c.write(c.program.buffers().attn_x32, "attn.x");
                                      c.program.slots().qsa->run(kL);
                                      c.program.env().point("attn.y", kL, c.program.buffers().attn_y);
                                  })
                                .at("attn.y")
                                .values;
            const auto yl = dl.run_step(
                                  step,
                                  2048,
                                  {"attn.y"},
                                  [&](t::StepContext& c) {
                                      c.write(c.program.buffers().attn_x, "attn.x");
                                      c.write(c.program.buffers().attn_x32, "attn.x");
                                      c.program.slots().qsa->run(kL);
                                      c.program.env().point("attn.y", kL, c.program.buffers().attn_y);
                                  })
                                .at("attn.y")
                                .values;
            CHECK(ttiom::test::dense::compare(yr, yl).rel_l2 < 1e-4);
        }

        // Metal trace capture + replay == eager with BankOrder Reordered q_proj (L1 repeat).
        {
            q::Program& p = dr.program(t::kDecodeR);
            q::Buffers& b = p.buffers();
            dr.env(t::kDecodeR).points = nullptr;
            const std::span<const std::int32_t> toks(g.tokens());
            const std::vector<std::int32_t> sess{0, 0};
            const std::vector<std::int64_t> pos{64, 65};
            const std::vector<ttiom::dense::Mode> modes{ttiom::dense::Mode::Decode, ttiom::dense::Mode::Decode};
            const ttiom::dense::Step step{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = toks.subspan(64, 2),
                .start_pos = 64,
                .logits = ttiom::dense::Logits::Last,
                .sessions = sess,
                .positions = pos,
                .modes = modes};
            p.tables({&step, 1});
            p.write_tables(0);
            t::StepContext ctx{.driver = dr, .program = p, .step = step, .layer = kL, .first = 64, .rows = 2};
            load_golden(f_reord, g, 0, 64);
            ctx.write(b.attn_x, "attn.x");
            ctx.write(b.attn_x32, "attn.x");
            p.slots().qsa->run(kL);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            const std::vector<float> eager = t::read_floats(b.attn_y);

            namespace trace = ttnn::operations::trace;
            load_golden(f_reord, g, 0, 64);
            ctx.write(b.attn_x, "attn.x");
            ctx.write(b.attn_x32, "attn.x");
            const ttnn::MeshTraceId tid = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
            p.slots().qsa->run(kL);
            trace::end_trace_capture(&device(), tid, ttnn::QueueId(0));

            load_golden(f_reord, g, 0, 64);
            ctx.write(b.attn_x, "attn.x");
            ctx.write(b.attn_x32, "attn.x");
            trace::execute_trace(&device(), tid, ttnn::QueueId(0), true);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            CHECK(equal_bits(t::read_floats(b.attn_y), eager));
            trace::release_trace(&device(), tid);
        }
    }
    TEST_CASE("qsa Q8Code: fused, standalone, Drafter/kv_only, mixed blocks/layers, decode/prefill and trace") {
        namespace trace = ttnn::operations::trace;
        const ttiom::GgufSet& dummy_set = small_fixture().gguf();
        const q::Qwen4Args args = q::Qwen4Args::from_gguf(dummy_set);
        const int drafter_layer = args.num_hidden_layers;  // 40
        static constexpr std::uint32_t kHidden = 2048U;
        static constexpr std::uint32_t kQGate = 8192U;
        static constexpr std::uint32_t kKv = 512U;
        static constexpr std::uint32_t kIxQk = 640U;
        static constexpr std::uint32_t kOIn = 4096U;
        static constexpr std::uint32_t kBanks = 8U;

        const auto make_q8_raw = [](std::uint32_t k, std::uint32_t n, std::uint32_t seed) {
            const std::uint32_t kt = k / 32U;
            std::vector<std::byte> raw(std::size_t{n} * kt * ttiom::ops::kQ8BlockBytes, std::byte{0});
            for (std::uint32_t col = 0; col < n; ++col) {
                for (std::uint32_t b = 0; b < kt; ++b) {
                    const std::size_t idx = (std::size_t{col} * kt) + b;
                    std::byte* blk = raw.data() + (idx * ttiom::ops::kQ8BlockBytes);
                    // Distinct per-block scales so any scale misbinding fails immediately.
                    const float d_val = 0.001953125f * static_cast<float>(1U + (((col * 5U) + (b * 7U) + seed) % 17U));
                    const std::uint16_t d_bits = ttiom::ops::q8_narrow_binary16_rne(d_val);
                    blk[0] = static_cast<std::byte>(d_bits & 0xFFU);
                    blk[1] = static_cast<std::byte>((d_bits >> 8U) & 0xFFU);
                    for (std::uint32_t i = 0; i < 32U; ++i) {
                        const int qv = static_cast<int>(((idx * 11U) + (i * 3U) + (seed * 13U)) % 255U) - 127;
                        blk[2U + i] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(qv)));
                    }
                }
            }
            return raw;
        };

        const auto dequant_q8_bf16 = [](std::span<const std::byte> raw, std::uint32_t k, std::uint32_t n) {
            const std::uint32_t kt = k / 32U;
            std::vector<std::byte> out(std::size_t{n} * k * 2U);
            for (std::uint32_t col = 0; col < n; ++col) {
                for (std::uint32_t b = 0; b < kt; ++b) {
                    const std::byte* blk = raw.data() + (((std::size_t{col} * kt) + b) * ttiom::ops::kQ8BlockBytes);
                    const std::uint16_t d_bits =
                        static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(blk[0])) |
                        (static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(blk[1])) << 8U);
                    const float d = ttiom::ops::q8_widen_binary16(d_bits);
                    for (std::uint32_t i = 0; i < 32U; ++i) {
                        const int qv = static_cast<std::int8_t>(std::to_integer<std::uint8_t>(blk[2U + i]));
                        const std::uint16_t h = std::bit_cast<std::uint16_t>(bfloat16(d * static_cast<float>(qv)));
                        std::memcpy(out.data() + (((std::size_t{col} * k) + (b * 32U) + i) * 2U), &h, 2U);
                    }
                }
            }
            return out;
        };

        const std::vector<std::byte> raw_q = make_q8_raw(kHidden, kQGate, 1U);
        const std::vector<std::byte> raw_k = make_q8_raw(kHidden, kKv, 3U);
        const std::vector<std::byte> raw_v = make_q8_raw(kHidden, kKv, 5U);
        const std::vector<std::byte> raw_o = make_q8_raw(kOIn, kHidden, 7U);
        const std::vector<std::byte> bf16_q = dequant_q8_bf16(raw_q, kHidden, kQGate);
        const std::vector<std::byte> bf16_k = dequant_q8_bf16(raw_k, kHidden, kKv);
        const std::vector<std::byte> bf16_v = dequant_q8_bf16(raw_v, kHidden, kKv);
        const std::vector<std::byte> bf16_o = dequant_q8_bf16(raw_o, kOIn, kHidden);
        const std::vector<std::byte> bf16_ix = dequant_q8_bf16(make_q8_raw(kHidden, kIxQk, 11U), kHidden, kIxQk);

        const auto make_norm_bf16 = [](std::uint32_t cols, float base) {
            std::vector<std::byte> v(std::size_t{cols} * 2U);
            for (std::uint32_t i = 0; i < cols; ++i) {
                const std::uint16_t h =
                    std::bit_cast<std::uint16_t>(bfloat16(base + (0.03125f * static_cast<float>(i % 7U))));
                std::memcpy(v.data() + (std::size_t{i} * 2U), &h, 2U);
            }
            return v;
        };
        const std::vector<std::byte> norm_256 = make_norm_bf16(256U, 0.0625f);
        const std::vector<std::byte> norm_128 = make_norm_bf16(128U, 0.03125f);

        const auto table = q::dram_sharded_table(ttnn::DataType::BFLOAT16);

        enum class ProjMode : std::uint8_t { Bf16FromBf16, Bf16FromQ8Off, Bfp8FromKQuant, Q8Code };

        struct LayerQ8Flags {
            ProjMode q = ProjMode::Bf16FromBf16;
            ProjMode k = ProjMode::Bf16FromBf16;
            ProjMode v = ProjMode::Bf16FromBf16;
            ProjMode o = ProjMode::Bf16FromBf16;
        };

        const auto build_weights = [&](bool qsa_fused_pack,
                                       const LayerQ8Flags& f3,
                                       const LayerQ8Flags& f7,
                                       const LayerQ8Flags& fd) {
            ttiom::dense::GgufUploadPlan up;
            const auto add_norm =
                [&](int layer, std::string suffix, const std::vector<std::byte>& raw, std::uint32_t c) {
                    const std::string full = "layers." + std::to_string(layer) + "." + suffix;
                    ttiom::dense::MatrixRequest req;
                    req.internal_name = full;
                    req.family = "norm";
                    req.rows = 1U;
                    req.cols = c;
                    req.stage_dtype = ttnn::DataType::BFLOAT16;
                    req.layout = ttiom::dense::LayoutKind::Interleaved;
                    ttiom::dense::GgufTensorSpec s;
                    s.internal_name = full;
                    s.layer = layer;
                    s.rows = 1U;
                    s.cols = c;
                    s.dtype = ttnn::DataType::BFLOAT16;
                    s.plan = ttiom::dense::resolve_matrix_plan(req, ttiom::dense::DensePolicy{}, {});
                    s.produce_pages =
                        [&raw, c](const ttiom::GgufSet&, std::uint32_t, std::uint32_t, std::vector<std::byte>& out) {
                            ttiom::dense::tilize_nk_bf16(raw, 1U, c, out);
                        };
                    up.tensors.push_back(std::move(s));
                };

            const auto add_proj = [&](int layer,
                                      std::string suffix,
                                      std::string family,
                                      std::uint32_t k,
                                      std::uint32_t n,
                                      bool packed_block,
                                      std::optional<ttiom::ops::QsaProjKind> proj_kind,
                                      ProjMode mode,
                                      const std::vector<std::byte>* q8_raw,
                                      const std::vector<std::byte>& bf16_raw) {
                const std::string full = "layers." + std::to_string(layer) + "." + suffix;
                const bool use_q8 = mode == ProjMode::Q8Code;
                const bool use_bfp8 = mode == ProjMode::Bfp8FromKQuant;
                ttiom::dense::MatrixRequest req;
                req.internal_name = full;
                req.family = family;
                req.rows = k;
                req.cols = n;
                req.stage_dtype = use_bfp8 ? ttnn::DataType::BFLOAT8_B : ttnn::DataType::BFLOAT16;
                req.fidelity = ttiom::dense::Fidelity::HiFi4;
                req.qsa_fused = packed_block;
                req.stream_eligible = true;
                const ttiom::gguf::Type src_type = (mode == ProjMode::Bf16FromBf16)
                                                       ? ttiom::gguf::Type::BF16
                                                       : (use_bfp8 ? ttiom::gguf::Type::Q4_K : ttiom::gguf::Type::Q8_0);
                req.sources = {{.type = src_type, .dims = {k, n}}};

                ttiom::dense::MatrixConstraints c;
                c.dram_banks = kBanks;
                c.dram_cores = 110;
                if (packed_block) {
                    req.layout = ttiom::dense::LayoutKind::BankOrder;
                } else if (const auto* e = ttiom::dense::ds::entry(table, suffix); e != nullptr && e->readers > 0U) {
                    c.readers = e->readers;
                    c.chunks = e->chunks;
                    c.out = e->out;
                    c.pads = e->pads;
                    req.layout = ttiom::dense::LayoutKind::WidthSharded;
                } else {
                    req.layout = ttiom::dense::LayoutKind::Interleaved;
                }

                const ttiom::dense::DensePolicy pol =
                    (mode == ProjMode::Bf16FromBf16)
                        ? ttiom::dense::DensePolicy{}
                        : ttiom::dense::parse_dense_policy(
                              false, false, false, /*q8_codes=*/use_q8 || use_bfp8, "", "");
                ttiom::dense::GgufTensorSpec s;
                s.internal_name = full;
                s.layer = layer;
                s.rows = k;
                s.cols = n;
                s.plan = ttiom::dense::resolve_matrix_plan(req, pol, c);

                auto dense_prod = [&bf16_raw, k, n, packed_block, proj_kind, use_bfp8](
                                      const ttiom::GgufSet&,
                                      std::uint32_t first_col,
                                      std::uint32_t padded_cols,
                                      std::vector<std::byte>& out) {
                    const std::size_t rb = std::size_t{k} * 2U;
                    const std::uint32_t valid_n = std::min(n - first_col, padded_cols);
                    if (use_bfp8) {
                        std::vector<float> f32(std::size_t{valid_n} * k);
                        const std::byte* base = bf16_raw.data() + (std::size_t{first_col} * rb);
                        for (std::size_t i = 0; i < f32.size(); ++i) {
                            std::uint16_t h = 0;
                            std::memcpy(&h, base + (i * 2U), 2U);
                            f32[i] = static_cast<float>(std::bit_cast<bfloat16>(h));
                        }
                        ttiom::dense::tilize_kn_f32_to_bfp8(f32, k, valid_n, padded_cols, out);
                    } else {
                        ttiom::dense::tilize_kn_bf16(
                            std::span<const std::byte>(
                                bf16_raw.data() + (std::size_t{first_col} * rb), std::size_t{valid_n} * rb),
                            k,
                            valid_n,
                            padded_cols,
                            out);
                    }
                    if (packed_block && proj_kind) {
                        const std::size_t tile_bytes =
                            use_bfp8 ? ttiom::dense::kBfp8TileBytes : ttiom::dense::kBf16TileBytes;
                        const std::uint32_t nt = n / 32U;
                        const std::uint32_t nt_per_bank = (nt + kBanks - 1U) / kBanks;
                        const std::size_t total_bytes = std::size_t{k / 32U} * kBanks * nt_per_bank * tile_bytes;
                        out.resize(total_bytes, std::byte{0});
                        ttiom::ops::pack_qsa_proj_weights_inplace(*proj_kind, out, tile_bytes, k, n, kBanks);
                    }
                };

                if (use_q8) {
                    REQUIRE(q8_raw != nullptr);
                    REQUIRE(s.plan.logical == ttiom::dense::LogicalFormat::Q8Code);
                    REQUIRE(s.plan.storage == ttnn::DataType::BFLOAT8_B);
                    s.dtype = ttnn::DataType::BFLOAT8_B;
                    ttiom::dense::Q8PageSpec q8s;
                    q8s.produce = [q8_raw, k, n](
                                      const ttiom::GgufSet&,
                                      std::uint32_t,
                                      std::uint32_t,
                                      std::vector<std::byte>& code,
                                      std::vector<std::byte>& scale) -> std::optional<ttiom::ops::Q8CodeError> {
                        const auto geom = ttiom::ops::q8_code_geometry(k, n, kBanks);
                        code.assign(geom.padded_code_bytes, std::byte{0});
                        scale.assign(geom.padded_scale_bytes, std::byte{0});
                        return ttiom::ops::pack_q8_0_bank_local(*q8_raw, k, n, kBanks, code, scale);
                    };
                    q8s.code_device_spec = [k, n](ttnn::MeshDevice& dev) {
                        const auto info = ttiom::ops::dense_stream_device_info(dev);
                        const auto p = ttiom::ops::plan_q8_code_matmul(k, n, info);
                        return tt::tt_metal::TensorSpec(
                            ttnn::Shape({1U, 1U, p.geometry.nt_per_bank * 32U, p.geometry.banks * p.geometry.k}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::BFLOAT8_B,
                                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                                ttiom::ops::q8_code_weight_memory_config(p, dev)));
                    };
                    q8s.scale_device_spec = [k, n](ttnn::MeshDevice& dev) {
                        const auto info = ttiom::ops::dense_stream_device_info(dev);
                        const auto p = ttiom::ops::plan_q8_code_matmul(k, n, info);
                        return tt::tt_metal::TensorSpec(
                            ttnn::Shape({1U, 1U, p.geometry.nt_per_bank, p.geometry.banks * p.geometry.k}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::UINT16,
                                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                                ttiom::ops::q8_code_scale_memory_config(p, dev)));
                    };
                    q8s.fallback_produce_pages = dense_prod;
                    q8s.fallback_plan = ttiom::dense::resolve_matrix_plan(req, ttiom::dense::DensePolicy{}, c);
                    s.q8 = std::move(q8s);
                } else {
                    if (use_bfp8) {
                        REQUIRE(s.plan.logical == ttiom::dense::LogicalFormat::Bfp8B);
                        REQUIRE(s.plan.storage == ttnn::DataType::BFLOAT8_B);
                    } else {
                        REQUIRE(s.plan.logical == ttiom::dense::LogicalFormat::Bf16);
                        REQUIRE(s.plan.storage == ttnn::DataType::BFLOAT16);
                    }
                    const ttnn::DataType w_dtype = use_bfp8 ? ttnn::DataType::BFLOAT8_B : ttnn::DataType::BFLOAT16;
                    s.dtype = w_dtype;
                    s.produce_pages = dense_prod;
                    if (packed_block && proj_kind) {
                        s.device_spec = [k, n, kind = *proj_kind, w_dtype](ttnn::MeshDevice& dev) {
                            const auto info = ttiom::ops::dense_stream_device_info(dev);
                            const std::uint32_t nt = n / 32U;
                            const std::uint32_t nt_per_bank = (nt + info.banks - 1U) / info.banks;
                            return tt::tt_metal::TensorSpec(
                                ttnn::Shape({1U, 1U, nt_per_bank * 32U, info.banks * k}),
                                tt::tt_metal::TensorLayout(
                                    w_dtype,
                                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                                    ttiom::ops::qsa_proj_weight_memory_config(kind, k, n, info, dev)));
                        };
                    }
                }
                up.tensors.push_back(std::move(s));
            };

            const auto add_layer = [&](int layer, bool packed_block, const LayerQ8Flags& fl) {
                add_proj(
                    layer,
                    "self_attn.q_proj.weight",
                    "qsa_q",
                    kHidden,
                    kQGate,
                    packed_block,
                    ttiom::ops::QsaProjKind::QGate,
                    fl.q,
                    &raw_q,
                    bf16_q);
                add_proj(
                    layer,
                    "self_attn.k_proj.weight",
                    "qsa_k",
                    kHidden,
                    kKv,
                    packed_block,
                    ttiom::ops::QsaProjKind::K,
                    fl.k,
                    &raw_k,
                    bf16_k);
                add_proj(
                    layer,
                    "self_attn.v_proj.weight",
                    "qsa_v",
                    kHidden,
                    kKv,
                    packed_block,
                    ttiom::ops::QsaProjKind::V,
                    fl.v,
                    &raw_v,
                    bf16_v);
                add_proj(
                    layer,
                    "self_attn.indexer.index_qk_proj.weight",
                    "qsa_indexer",
                    kHidden,
                    kIxQk,
                    packed_block,
                    ttiom::ops::QsaProjKind::IndexQK,
                    ProjMode::Bf16FromBf16,
                    nullptr,
                    bf16_ix);
                add_proj(
                    layer,
                    "self_attn.o_proj.weight",
                    "qsa_o",
                    kOIn,
                    kHidden,
                    false,
                    std::nullopt,
                    fl.o,
                    &raw_o,
                    bf16_o);
                add_norm(layer, "self_attn.q_norm.weight", norm_256, 256U);
                add_norm(layer, "self_attn.k_norm.weight", norm_256, 256U);
                add_norm(layer, "self_attn.indexer.q_layernorm.weight", norm_128, 128U);
                add_norm(layer, "self_attn.indexer.k_layernorm.weight", norm_128, 128U);
            };

            add_layer(3, qsa_fused_pack, f3);
            add_layer(7, qsa_fused_pack, f7);
            add_layer(drafter_layer, false, fd);  // Drafter is always standalone (!qsa_packed_)
            return ttiom::dense::Weights(device(), dummy_set, table, up, std::vector<int>{3, 7, drafter_layer}, false);
        };

        const auto make_x = [](std::uint32_t rows, std::uint32_t seed) {
            std::vector<float> v(std::size_t{rows} * kHidden);
            for (std::uint32_t r = 0; r < rows; ++r) {
                for (std::uint32_t c = 0; c < kHidden; ++c) {
                    const float x =
                        static_cast<float>(static_cast<int>(((r * 17U) + (c * 11U) + seed) % 31U) - 15) * 0.03125f;
                    v[(std::size_t{r} * kHidden) + c] = static_cast<float>(bfloat16(x));
                }
            }
            return v;
        };

        const auto upload_f32 = [](const std::vector<float>& vals, std::uint32_t rows, std::uint32_t cols) {
            return ttnn::Tensor::from_vector(
                vals,
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1U, 1U, rows, cols}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::FLOAT32,
                        tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                        tt::tt_metal::MemoryConfig{})),
                &device());
        };

        const auto rel_l2 = [](std::span<const float> got, std::span<const float> ref) {
            double num = 0.0;
            double den = 0.0;
            for (std::size_t i = 0; i < got.size(); ++i) {
                const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
                num += d * d;
                den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            }
            return std::sqrt(num / std::max(den, 1e-12));
        };

        // Layer 3 mixes Q8Code (QGate, V, O) with K-quant Bfp8B (K, also BFLOAT8_B storage) and protected IndexQK.
        const LayerQ8Flags mixed_l3{
            .q = ProjMode::Q8Code, .k = ProjMode::Bfp8FromKQuant, .v = ProjMode::Q8Code, .o = ProjMode::Q8Code};
        const LayerQ8Flags all_q8{
            .q = ProjMode::Q8Code, .k = ProjMode::Q8Code, .v = ProjMode::Q8Code, .o = ProjMode::Q8Code};
        const LayerQ8Flags all_bf16{};
        const LayerQ8Flags all_q8_off{
            .q = ProjMode::Bf16FromQ8Off,
            .k = ProjMode::Bf16FromQ8Off,
            .v = ProjMode::Bf16FromQ8Off,
            .o = ProjMode::Bf16FromQ8Off};

        const ttiom::dense::Weights w_fused_q8 = build_weights(true, mixed_l3, all_q8, all_q8);
        const ttiom::dense::Weights w_fused_bf16 = build_weights(true, all_bf16, all_bf16, all_bf16);
        const ttiom::dense::Weights w_fused_q8_off = build_weights(true, all_q8_off, all_q8_off, all_q8_off);
        const ttiom::dense::Weights w_unfused_q8 = build_weights(false, mixed_l3, all_q8, all_q8);
        const ttiom::dense::Weights w_unfused_bf16 = build_weights(false, all_bf16, all_bf16, all_bf16);

        const std::vector<float> x32_v = make_x(32U, 1U);
        const std::vector<float> x64_v = make_x(64U, 2U);
        const ttiom::dense::Config dummy_cfg{};
        const q::Precision prec{.hc = true, .qsa = true, .indexer = true, .router = true};

        struct QsaOut {
            std::vector<float> l3_y;
            std::vector<float> l7_y;
        };

        const auto run_qsa =
            [&](const ttiom::dense::Weights& weights, bool qsa_fused, int R, int live_rows, bool with_trace) {
                q::RecipeOptions opts;
                opts.layers = {3, 7, drafter_layer};
                opts.top = false;
                opts.allocate_state = false;
                q::SessionState state;
                state.qsa = std::make_unique<q::QsaState>(
                    args,
                    device(),
                    q::QsaShape{.context_length = 2048, .format = q::kv_format(dummy_cfg), .drafter = true},
                    1);
                q::Buffers bufs(device(), R, false);
                q::StepTables tables(device(), 1);
                tables.add("live_rows", {1U});
                tables.host("live_rows", 0)[0] = static_cast<std::uint32_t>(live_rows);
                ttiom::dense::ShapeEnv shape_env{.device = device(), .config = dummy_cfg, .rows = live_rows};
                q::StageEnv env{
                    .device = device(),
                    .args = args,
                    .weights = weights,
                    .options = opts,
                    .buffers = bufs,
                    .tables = tables,
                    .R = R,
                    .precision = prec,
                    .shape = shape_env,
                    .state = state,
                    .gr_fused = false,
                    .gr_deferred_norm = false,
                    .qsa_fused = qsa_fused,
                    .qsa_score_fp32 = false};

                auto stage = q::make_qsa(env);
                std::vector<std::int32_t> toks(static_cast<std::size_t>(live_rows), 1);
                std::vector<std::int32_t> sess(static_cast<std::size_t>(live_rows), 0);
                std::vector<std::int64_t> pos(static_cast<std::size_t>(live_rows));
                std::vector<ttiom::dense::Mode> modes(
                    static_cast<std::size_t>(live_rows),
                    live_rows > 4 ? ttiom::dense::Mode::Prefill : ttiom::dense::Mode::Decode);
                for (int r = 0; r < live_rows; ++r) {
                    pos[static_cast<std::size_t>(r)] = r;
                }
                const ttiom::dense::Step step{
                    .mode = live_rows > 4 ? ttiom::dense::Mode::Prefill : ttiom::dense::Mode::Decode,
                    .tokens = toks,
                    .start_pos = 0,
                    .logits = ttiom::dense::Logits::Last,
                    .sessions = sess,
                    .positions = pos,
                    .modes = modes};
                stage->tables(step, 0, tables);
                tables.write(0);

                const ttnn::Tensor x_in = upload_f32(R == 32 ? x32_v : x64_v, static_cast<std::uint32_t>(R), kHidden);
                ttnn::copy(x_in, bufs.attn_x32);
                stage->run(3);
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
                const std::vector<float> l3_y = t::read_floats(bufs.attn_y);

                stage->run(7);
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
                const std::vector<float> l7_y = t::read_floats(bufs.attn_y);

                if (with_trace) {
                    const auto tid = trace::begin_trace_capture(&device(), ttnn::QueueId{0});
                    stage->run(3);
                    stage->run(7);
                    trace::end_trace_capture(&device(), tid, ttnn::QueueId{0});
                    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

                    ttnn::copy(x_in, bufs.attn_x32);
                    td::expect_no_allocation(
                        device(), [&] { trace::execute_trace(&device(), tid, ttnn::QueueId{0}, true); });
                    const std::vector<float> traced_l7 = t::read_floats(bufs.attn_y);
                    trace::release_trace(&device(), tid);
                    const auto n = static_cast<std::size_t>(live_rows) * kHidden;
                    CHECK(std::memcmp(traced_l7.data(), l7_y.data(), n * sizeof(float)) == 0);
                }

                return QsaOut{.l3_y = l3_y, .l7_y = l7_y};
            };

        // 1. Fused QSA decode R=32 (live rows 1..4, Score 16): mixed Q8Code+Bfp8B L3 & all-Q8 L7 vs BF16 ref.
        for (const int live_rows : {1, 2, 3, 4, 16}) {
            CAPTURE(live_rows);
            const QsaOut ref = run_qsa(w_fused_bf16, true, 32, live_rows, false);
            const QsaOut got = run_qsa(w_fused_q8, true, 32, live_rows, false);
            const auto n = static_cast<std::size_t>(live_rows) * kHidden;
            CHECK(rel_l2(std::span<const float>(got.l3_y).first(n), std::span<const float>(ref.l3_y).first(n)) < 2e-2);
            CHECK(rel_l2(std::span<const float>(got.l7_y).first(n), std::span<const float>(ref.l7_y).first(n)) < 2e-2);
        }

        // 1b. Single captured fused QSA trace replayed across changing live_rows 1..4 (zero allocation, bitwise).
        {
            q::RecipeOptions opts;
            opts.layers = {3, 7, drafter_layer};
            opts.top = false;
            opts.allocate_state = false;
            q::SessionState state;
            state.qsa = std::make_unique<q::QsaState>(
                args,
                device(),
                q::QsaShape{.context_length = 2048, .format = q::kv_format(dummy_cfg), .drafter = true},
                1);
            q::Buffers bufs(device(), 32, false);
            q::StepTables tables(device(), 1);
            tables.add("live_rows", {1U});
            tables.host("live_rows", 0)[0] = 4U;
            ttiom::dense::ShapeEnv shape_env{.device = device(), .config = dummy_cfg, .rows = 4};
            q::StageEnv env{
                .device = device(),
                .args = args,
                .weights = w_fused_q8,
                .options = opts,
                .buffers = bufs,
                .tables = tables,
                .R = 32,
                .precision = prec,
                .shape = shape_env,
                .state = state,
                .gr_fused = false,
                .gr_deferred_norm = false,
                .qsa_fused = true,
                .qsa_score_fp32 = false};
            auto stage = q::make_qsa(env);
            const ttnn::Tensor x_in = upload_f32(x32_v, 32U, kHidden);

            const auto load_step = [&](int live_rows) {
                tables.host("live_rows", 0)[0] = static_cast<std::uint32_t>(live_rows);
                std::vector<std::int32_t> toks(static_cast<std::size_t>(live_rows), 1);
                std::vector<std::int32_t> sess(static_cast<std::size_t>(live_rows), 0);
                std::vector<std::int64_t> pos(static_cast<std::size_t>(live_rows));
                std::vector<ttiom::dense::Mode> modes(static_cast<std::size_t>(live_rows), ttiom::dense::Mode::Decode);
                for (int r = 0; r < live_rows; ++r) {
                    pos[static_cast<std::size_t>(r)] = r;
                }
                const ttiom::dense::Step step{
                    .mode = ttiom::dense::Mode::Decode,
                    .tokens = toks,
                    .start_pos = 0,
                    .logits = ttiom::dense::Logits::Last,
                    .sessions = sess,
                    .positions = pos,
                    .modes = modes};
                stage->tables(step, 0, tables);
                tables.write(0);
            };

            // Warmup & capture one trace.
            load_step(4);
            ttnn::copy(x_in, bufs.attn_x32);
            stage->run(3);
            stage->run(7);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

            const auto tid = trace::begin_trace_capture(&device(), ttnn::QueueId{0});
            stage->run(3);
            stage->run(7);
            trace::end_trace_capture(&device(), tid, ttnn::QueueId{0});
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

            for (const int live_rows : {1, 2, 3, 4}) {
                CAPTURE(live_rows);
                load_step(live_rows);
                ttnn::copy(x_in, bufs.attn_x32);
                stage->run(3);
                stage->run(7);
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
                const std::vector<float> eager_l7 = t::read_floats(bufs.attn_y);

                ttnn::copy(x_in, bufs.attn_x32);
                td::expect_no_allocation(
                    device(), [&] { trace::execute_trace(&device(), tid, ttnn::QueueId{0}, true); });
                const std::vector<float> replayed_l7 = t::read_floats(bufs.attn_y);
                const auto n = static_cast<std::size_t>(live_rows) * kHidden;
                CHECK(std::memcmp(replayed_l7.data(), eager_l7.data(), n * sizeof(float)) == 0);
            }
            trace::release_trace(&device(), tid);
        }

        // 2. Fused QSA prefill Chunk Step R=64: mixed L3 & all-Q8 L7 vs BF16 ref.
        {
            const QsaOut ref64 = run_qsa(w_fused_bf16, true, 64, 64, false);
            const QsaOut got64 = run_qsa(w_fused_q8, true, 64, 64, false);
            CHECK(rel_l2(got64.l3_y, ref64.l3_y) < 2e-2);
            CHECK(rel_l2(got64.l7_y, ref64.l7_y) < 2e-2);
        }

        // 3. Standalone QSA (!qsa_packed_) at R=32 and R=64: matches fused BF16 ref.
        {
            const QsaOut ref32 = run_qsa(w_fused_bf16, true, 32, 4, false);
            const QsaOut got32 = run_qsa(w_unfused_q8, false, 32, 4, false);
            const auto n = std::size_t{4U} * kHidden;
            CHECK(
                rel_l2(std::span<const float>(got32.l3_y).first(n), std::span<const float>(ref32.l3_y).first(n)) <
                2e-2);
            CHECK(
                rel_l2(std::span<const float>(got32.l7_y).first(n), std::span<const float>(ref32.l7_y).first(n)) <
                2e-2);

            const QsaOut ref64 = run_qsa(w_fused_bf16, true, 64, 64, false);
            const QsaOut got64 = run_qsa(w_unfused_q8, false, 64, 64, false);
            CHECK(rel_l2(got64.l3_y, ref64.l3_y) < 2e-2);
            CHECK(rel_l2(got64.l7_y, ref64.l7_y) < 2e-2);
        }

        // 4. Drafter QSA (full & kv_only) on Q8Code weights vs BF16 ref.
        {
            const auto run_drafter = [&](const ttiom::dense::Weights& weights, bool kv_only) {
                q::RecipeOptions opts;
                opts.layers = {3, 7, drafter_layer};
                opts.top = false;
                opts.allocate_state = false;
                q::SessionState state;
                state.qsa = std::make_unique<q::QsaState>(
                    args,
                    device(),
                    q::QsaShape{.context_length = 2048, .format = q::kv_format(dummy_cfg), .drafter = true},
                    1);
                q::Buffers bufs(device(), 32, false);
                q::StepTables tables(device(), 1);
                ttiom::dense::ShapeEnv shape_env{.device = device(), .config = dummy_cfg, .rows = 4};
                q::StageEnv env{
                    .device = device(),
                    .args = args,
                    .weights = weights,
                    .options = opts,
                    .buffers = bufs,
                    .tables = tables,
                    .R = 32,
                    .precision = prec,
                    .shape = shape_env,
                    .state = state,
                    .qsa_fused = true};
                auto stage = q::make_drafter_qsa(env, drafter_layer, kv_only);
                const std::vector<std::int32_t> toks{1, 2, 3, 4};
                const std::vector<std::int32_t> sess{0, 0, 0, 0};
                const std::vector<std::int64_t> pos{0, 1, 2, 3};
                const std::vector<ttiom::dense::Mode> modes(4, ttiom::dense::Mode::Decode);
                const ttiom::dense::Step step{
                    .mode = ttiom::dense::Mode::Decode,
                    .tokens = toks,
                    .start_pos = 0,
                    .logits = ttiom::dense::Logits::Last,
                    .sessions = sess,
                    .positions = pos,
                    .modes = modes};
                stage->tables(step, 0, tables);
                tables.write(0);
                ttnn::copy(upload_f32(x32_v, 32U, kHidden), bufs.attn_x32);
                if (kv_only) {
                    q::qsa_run_kv_only(*stage, drafter_layer);
                } else {
                    stage->run(drafter_layer);
                }
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
                if (kv_only) {
                    const auto& qst = dynamic_cast<const q::QsaState&>(*state.qsa);
                    return t::read_qsa_rows(qst, q::kDrafterQsa, 0, 4).k;
                }
                return t::read_floats(bufs.attn_y);
            };
            const std::vector<float> ref_d = run_drafter(w_unfused_bf16, false);
            const std::vector<float> got_d = run_drafter(w_unfused_q8, false);
            CHECK(
                rel_l2(
                    std::span<const float>(got_d).first(4U * kHidden),
                    std::span<const float>(ref_d).first(4U * kHidden)) < 2e-2);

            const std::vector<float> ref_kv = run_drafter(w_unfused_bf16, true);
            const std::vector<float> got_kv = run_drafter(w_unfused_q8, true);
            CHECK(rel_l2(got_kv, ref_kv) < 2e-2);
        }

        // 5. dense_q8_codes=false on Q8_0 source gives bitwise identical outputs to BF16-source weights.
        {
            const QsaOut q8_off = run_qsa(w_fused_q8_off, true, 32, 4, false);
            const QsaOut bf16_src = run_qsa(w_fused_bf16, true, 32, 4, false);
            CHECK(std::memcmp(q8_off.l3_y.data(), bf16_src.l3_y.data(), 4U * kHidden * sizeof(float)) == 0);
            CHECK(std::memcmp(q8_off.l7_y.data(), bf16_src.l7_y.data(), 4U * kHidden * sizeof(float)) == 0);
        }
    }

    TEST_CASE("qsa: Bfp8B fused/standalone Q/K/V/O (indexer BF16), decode + Chunk Step, trace replay, DRAM") {
        namespace trace = ttnn::operations::trace;
        constexpr int kL = kLayer;
        t::Fixture& base_f = t::Fixture::get(
            {.layers = {kL}, .top = false, .context_length = kSmallC, .gr_fused = true, .qsa_fused = true});
        const ttiom::GgufSet& gguf = base_f.gguf();
        const t::Golden g = t::Golden::open("s1");
        const std::span<const std::int32_t> ids(g.tokens());

        auto write_padded = [](ttnn::Tensor& dst, const t::HostTensor<float>& src) {
            const auto& sh = dst.logical_shape();
            const std::size_t elems = static_cast<std::size_t>(sh[-2]) * sh[-1];
            if (dst.dtype() == ttnn::DataType::BFLOAT16) {
                std::vector<bfloat16> v(elems, bfloat16(0.0f));
                for (std::size_t i = 0; i < std::min(elems, src.data.size()); ++i) {
                    v[i] = bfloat16(src.data[i]);
                }
                ttnn::copy_to_device(ttnn::Tensor::from_vector(v, q::spec(sh, ttnn::DataType::BFLOAT16), nullptr), dst);
            } else {
                std::vector<float> v(elems, 0.0f);
                std::copy_n(src.data.data(), std::min(elems, src.data.size()), v.data());
                ttnn::copy_to_device(ttnn::Tensor::from_vector(v, q::spec(sh, ttnn::DataType::FLOAT32), nullptr), dst);
            }
        };

        auto make_override = [](ttiom::dense::MatrixRole,
                                std::string_view name) -> std::optional<ttiom::dense::MatrixOverride> {
            using ttiom::dense::Fidelity;
            using ttiom::dense::LogicalFormat;
            using ttiom::dense::MatrixOverride;
            if (name == "layers.3.self_attn.k_proj.weight") {
                return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi2};
            }
            if (name == "layers.3.self_attn.q_proj.weight" || name == "layers.3.self_attn.v_proj.weight" ||
                name == "layers.3.self_attn.o_proj.weight") {
                return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi4};
            }
            return std::nullopt;
        };

        // Independent packed-weight BFP8_B host references (unpacked from standalone GgufTensorSpec::produce_pages).
        namespace bref = ttiom::test::qwen4::bfp8_ref;
        const q::Qwen4Args qargs = q::Qwen4Args::from_gguf(gguf);
        q::GgufPlanOptions plan_opts;
        plan_opts.dram_banks = device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        plan_opts.qsa_fused = false;
        plan_opts.dense_override_for = make_override;
        const ttiom::dense::GgufUploadPlan bfp8_plan = q::qwen4_gguf_plan(gguf, qargs, false, plan_opts);
        const std::vector<float> w_q_full =
            bref::unpack_spec_bfp8(gguf, bref::find_spec(bfp8_plan, "layers.3.self_attn.q_proj.weight"));
        // Split interleaved [Q_h (256), Gate_h (256)] per head (16 heads) into [2048, 4096] Q and [2048, 4096] Gate.
        std::vector<float> w_q_only(std::size_t{2048U} * 4096U);
        std::vector<float> w_q_gate(std::size_t{2048U} * 4096U);
        for (std::uint32_t k = 0; k < 2048U; ++k) {
            for (std::uint32_t h = 0; h < 16U; ++h) {
                const float* src = w_q_full.data() + std::size_t{k} * 8192U + std::size_t{h} * 512U;
                std::copy_n(src, 256U, w_q_only.data() + std::size_t{k} * 4096U + std::size_t{h} * 256U);
                std::copy_n(src + 256U, 256U, w_q_gate.data() + std::size_t{k} * 4096U + std::size_t{h} * 256U);
            }
        }
        const std::vector<float> w_k_bfp8 =
            bref::unpack_spec_bfp8(gguf, bref::find_spec(bfp8_plan, "layers.3.self_attn.k_proj.weight"));
        const std::vector<float> w_v_bfp8 =
            bref::unpack_spec_bfp8(gguf, bref::find_spec(bfp8_plan, "layers.3.self_attn.v_proj.weight"));
        const std::vector<float> w_o_bfp8 =
            bref::unpack_spec_bfp8(gguf, bref::find_spec(bfp8_plan, "layers.3.self_attn.o_proj.weight"));

        for (const bool qsa_fused : {true, false}) {
            CAPTURE(qsa_fused);
            ttiom::dense::Config cfg;
            cfg.context_length = kSmallC;
            cfg.chunk_tokens = 128;
            cfg.sessions = 1;
            cfg.kv_format = "bf16";
            cfg.gr_fused = true;
            cfg.qsa_fused = qsa_fused;
            cfg.dense_stream = true;

            auto load_rec = [&](bool compact) {
                q::RecipeOptions ropts;
                ropts.layers = std::vector<int>{kL};
                ropts.top = false;
                ropts.allocate_state = true;
                if (compact) {
                    ropts.dense_override_for = make_override;
                }
                auto rec =
                    std::make_unique<q::Recipe>(gguf, cfg, q::Precision{true, true, true, true}, std::move(ropts));
                ttiom::dense::MemoryReport rep;
                const ttiom::dense::Context ctx{.device = device(), .gguf = &gguf};
                rec->load(ctx, rep);
                return std::pair{std::move(rec), std::move(rep)};
            };

            q::GgufPlanOptions bf16_plan_opts;
            bf16_plan_opts.dram_banks = device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
            bf16_plan_opts.gr_fused = true;
            bf16_plan_opts.qsa_fused = qsa_fused;
            const ttiom::dense::GgufUploadPlan bf16_plan = q::qwen4_gguf_plan(gguf, qargs, false, bf16_plan_opts);
            std::uint64_t ref_layer_bytes = 0;
            for (const auto& sp : bf16_plan.tensors) {
                if (sp.layer == kL) {
                    ref_layer_bytes += sp.plan.padded_bytes;
                }
            }

            const auto [rec, rep] = load_rec(true);
            const ttiom::dense::Weights& w = rec->weights();
            for (const char* suf :
                 {"self_attn.q_proj.weight",
                  "self_attn.k_proj.weight",
                  "self_attn.v_proj.weight",
                  "self_attn.o_proj.weight"}) {
                const auto& mp = w.plan("layers.3." + std::string(suf));
                CHECK(mp.logical == ttiom::dense::LogicalFormat::Bfp8B);
                CHECK(w.at(kL, suf).buffer()->size() == mp.padded_bytes);
            }
            CHECK(
                w.plan("layers.3.self_attn.indexer.index_qk_proj.weight").logical == ttiom::dense::LogicalFormat::Bf16);
            CHECK(rep.weights < ref_layer_bytes);
            std::vector<float> q_norm_w = t::read_floats(w.at(kL, "self_attn.q_norm.weight"));
            q_norm_w.resize(256U);
            for (float& v : q_norm_w) {
                v += 1.0f;
            }
            std::vector<float> k_norm_w = t::read_floats(w.at(kL, "self_attn.k_norm.weight"));
            k_norm_w.resize(256U);
            for (float& v : k_norm_w) {
                v += 1.0f;
            }

            struct QsaCapture {
                std::vector<float> y;
                std::vector<float> gate;
                std::vector<float> q_normed;
                std::vector<float> k_normed;
                std::vector<float> gated;
                std::vector<float> v_cache;
                std::vector<float> x_in;
            };

            auto run_step = [&](q::Recipe& r, int R, std::int64_t pos, int n_rows) {
                ttiom::dense::ShapeEnv senv{.device = device(), .R = R, .config = cfg, .rows = n_rows, .step = 1};
                auto prog = r.program(senv);
                const ttiom::dense::Step step{
                    .mode = n_rows == 1 ? ttiom::dense::Mode::Decode : ttiom::dense::Mode::Prefill,
                    .tokens = ids.subspan(static_cast<std::size_t>(pos), static_cast<std::size_t>(n_rows)),
                    .start_pos = pos,
                    .logits = ttiom::dense::Logits::None};
                prog->tables({&step, 1});
                prog->write_tables(0);
                const t::HostTensor<float> x = g.rows(kL, "attn.x", pos, n_rows);
                write_padded(prog->buffers().attn_x, x);
                write_padded(prog->buffers().attn_x32, x);
                if (prog->buffers().handoff.qsa_reads_l1 && prog->buffers().attn_x32_l1.has_value()) {
                    ttnn::to_memory_config(
                        prog->buffers().attn_x32,
                        prog->buffers().attn_x32_l1->memory_config(),
                        std::nullopt,
                        *prog->buffers().attn_x32_l1);
                }

                QsaCapture cap;
                cap.x_in = x.data;
                struct PtSink final : ttiom::dense::PointSink {
                    explicit PtSink(QsaCapture* c_in) : c(c_in) {}
                    QsaCapture* c;
                    void step_begin(const ttiom::dense::Step&) override {}
                    bool runs_layer(int) const override { return true; }
                    bool wants(std::string_view name) const override {
                        return name == "qsa.gate" || name == "qsa.q_normed" || name == "qsa.k_normed" ||
                               name == "qsa.gated";
                    }
                    void at_point(
                        std::string_view name,
                        int,
                        ttnn::Tensor& ten,
                        int rows,
                        const ttiom::dense::PointMap*) override {
                        auto grab = [&](std::vector<float>& dst, std::size_t cols) {
                            dst = t::read_floats(ten);
                            dst.resize(static_cast<std::size_t>(rows) * cols);
                        };
                        if (name == "qsa.gate") {
                            grab(c->gate, 4096U);
                        } else if (name == "qsa.q_normed") {
                            grab(c->q_normed, 4096U);
                        } else if (name == "qsa.k_normed") {
                            grab(c->k_normed, 512U);
                        } else if (name == "qsa.gated") {
                            grab(c->gated, 4096U);
                        }
                    }
                    void step_end() override {}
                } sink(&cap);
                senv.points = &sink;
                prog->slots().qsa->run(kL);
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
                cap.y = t::read_floats(prog->buffers().attn_y);
                cap.y.resize(static_cast<std::size_t>(n_rows) * t::kDim);
                const auto& qsa_st = dynamic_cast<const q::QsaState&>(*r.session_state().qsa);
                const t::QsaRows kv = t::read_qsa_rows(qsa_st, q::qsa_index(qargs, kL), 0, pos + n_rows);
                cap.v_cache.assign(
                    kv.v.begin() + static_cast<std::ptrdiff_t>(pos * 512),
                    kv.v.begin() + static_cast<std::ptrdiff_t>((pos + n_rows) * 512));
                return cap;
            };

            const auto check_against_bfp8_ref = [&](const QsaCapture& cap, std::span<const std::uint32_t> row_ids) {
                const auto ref_gate = bref::matmul_rows_fp64(cap.x_in, w_q_gate, row_ids, 2048U, 4096U);
                const auto ref_q_raw = bref::matmul_rows_fp64(cap.x_in, w_q_only, row_ids, 2048U, 4096U);
                const auto ref_q_norm = bref::rmsnorm_groups_fp64(
                    ref_q_raw, q_norm_w, static_cast<std::uint32_t>(row_ids.size()), 16U, 256U, qargs.rms_norm_eps);
                const auto ref_k_raw = bref::matmul_rows_fp64(cap.x_in, w_k_bfp8, row_ids, 2048U, 512U);
                const auto ref_k_norm = bref::rmsnorm_groups_fp64(
                    ref_k_raw, k_norm_w, static_cast<std::uint32_t>(row_ids.size()), 2U, 256U, qargs.rms_norm_eps);
                const auto ref_v = bref::matmul_rows_fp64(cap.x_in, w_v_bfp8, row_ids, 2048U, 512U);
                const auto ref_o = bref::matmul_rows_fp64(cap.gated, w_o_bfp8, row_ids, 4096U, 2048U);
                // Op test bounds: test_qsa_proj.cpp (< 6e-3 for Bfp8B HiFi4/HiFi2) & test_dense_stream.cpp (< 5e-3).
                CHECK(bref::rel_l2(bref::gather_rows(cap.gate, row_ids, 4096U, 4096U), ref_gate) < 6e-3);
                CHECK(bref::rel_l2(bref::gather_rows(cap.q_normed, row_ids, 4096U, 4096U), ref_q_norm) < 6e-3);
                CHECK(bref::rel_l2(bref::gather_rows(cap.k_normed, row_ids, 512U, 512U), ref_k_norm) < 6e-3);
                CHECK(bref::rel_l2(bref::gather_rows(cap.v_cache, row_ids, 512U, 512U), ref_v) < 6e-3);
                CHECK(bref::rel_l2(bref::gather_rows(cap.y, row_ids, 2048U, 2048U), ref_o) < 5e-3);
            };

            // Chunk Step (R=64) populates KV at [0..64), then Decode (R=32) at pos=64.
            const QsaCapture got_c = run_step(*rec, 64, 0, 64);
            const std::array<std::uint32_t, 4> c_rows{0U, 1U, 31U, 63U};
            check_against_bfp8_ref(got_c, c_rows);

            const QsaCapture got_d = run_step(*rec, t::kDecodeR, 64, 1);
            const std::array<std::uint32_t, 1> d_rows{0U};
            check_against_bfp8_ref(got_d, d_rows);

            // Eager == trace replay bitwise on fused QSA decode with zero replay allocations.
            if (qsa_fused) {
                ttiom::dense::ShapeEnv senv{.device = device(), .R = t::kDecodeR, .config = cfg, .rows = 1, .step = 1};
                auto prog = rec->program(senv);
                const ttiom::dense::Step step{
                    .mode = ttiom::dense::Mode::Decode,
                    .tokens = ids.subspan(64, 1),
                    .start_pos = 64,
                    .logits = ttiom::dense::Logits::None};
                prog->tables({&step, 1});
                prog->write_tables(0);
                const t::HostTensor<float> x = g.rows(kL, "attn.x", 64, 1);
                write_padded(prog->buffers().attn_x, x);
                write_padded(prog->buffers().attn_x32, x);
                if (prog->buffers().handoff.qsa_reads_l1 && prog->buffers().attn_x32_l1.has_value()) {
                    ttnn::to_memory_config(
                        prog->buffers().attn_x32,
                        prog->buffers().attn_x32_l1->memory_config(),
                        std::nullopt,
                        *prog->buffers().attn_x32_l1);
                }
                prog->slots().qsa->run(kL);  // warm-up
                prog->slots().qsa->run(kL);
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
                const std::vector<float> eager = t::read_floats(prog->buffers().attn_y);
                const ttnn::MeshTraceId tid = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
                prog->slots().qsa->run(kL);
                trace::end_trace_capture(&device(), tid, ttnn::QueueId(0));
                const auto replay =
                    td::graph_peak(device(), [&] { trace::execute_trace(&device(), tid, ttnn::QueueId(0), false); });
                CHECK(replay.buffer_allocations == 0);
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
                const std::vector<float> rep_y = t::read_floats(prog->buffers().attn_y);
                REQUIRE(rep_y.size() == eager.size());
                CHECK(std::memcmp(rep_y.data(), eager.data(), eager.size() * sizeof(float)) == 0);
                trace::release_trace(&device(), tid);
            }
        }
    }

    TEST_CASE("qsa: qwen4.dense_lossy dispatches Bfp8B HiFi4 vs HiFi2 on BankOrder while keeping qsa_v/indexer BF16") {
        constexpr int kL = 3;
        const ttiom::GgufSet& gguf = fixture({kL}).gguf();
        const t::Golden g = t::Golden::open("s1");
        const std::span<const std::int32_t> ids(g.tokens());

        auto run_qsa = [&](const std::string& lossy, const std::string& fid) {
            ttiom::dense::Config cfg;
            cfg.context_length = 4096;
            cfg.chunk_tokens = 128;
            cfg.sessions = 1;
            cfg.qsa_fused = true;
            cfg.dense_stream = true;
            cfg.dense_lossy = lossy;
            cfg.dense_lossy_fidelity = fid;
            q::RecipeOptions ropts;
            ropts.layers = std::vector<int>{kL};
            ropts.top = false;
            ropts.allocate_state = true;
            q::Recipe rec(gguf, cfg, q::Precision{true, true, true, true}, std::move(ropts));
            ttiom::dense::MemoryReport rep;
            const ttiom::dense::Context ctx{.device = device(), .gguf = &gguf};
            rec.load(ctx, rep);

            const auto& w = rec.weights();
            CHECK(w.plan("layers.3.self_attn.v_proj.weight").logical == ttiom::dense::LogicalFormat::Bf16);
            CHECK(
                w.plan("layers.3.self_attn.indexer.index_qk_proj.weight").logical == ttiom::dense::LogicalFormat::Bf16);
            CHECK(w.plan("layers.3.self_attn.o_proj.weight").layout.kind == ttiom::dense::LayoutKind::BankOrder);

            ttiom::dense::ShapeEnv senv{.device = device(), .R = t::kDecodeR, .config = cfg, .rows = 1, .step = 1};
            auto prog = rec.program(senv);
            const ttiom::dense::Step step{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = ids.subspan(0, 1),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::None};
            prog->tables({&step, 1});
            prog->write_tables(0);
            const auto& sh = prog->buffers().attn_x32.logical_shape();
            const auto src = g.rows(kL, "attn.x", 64, 1);
            std::vector<float> v(static_cast<std::size_t>(sh[-2]) * sh[-1], 0.0f);
            std::copy_n(src.data.data(), std::min(v.size(), src.data.size()), v.data());
            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(v, q::spec(sh, ttnn::DataType::FLOAT32), nullptr), prog->buffers().attn_x32);
            if (prog->buffers().attn_x32_l1.has_value()) {
                ttnn::to_memory_config(
                    prog->buffers().attn_x32,
                    prog->buffers().attn_x32_l1->memory_config(),
                    std::nullopt,
                    *prog->buffers().attn_x32_l1);
            }
            prog->slots().qsa->run(kL);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            struct Out {
                std::vector<float> y;
                ttiom::dense::MatrixPlan q, k, o;
            };
            return Out{
                .y = t::read_floats(prog->buffers().attn_y),
                .q = w.plan("layers.3.self_attn.q_proj.weight"),
                .k = w.plan("layers.3.self_attn.k_proj.weight"),
                .o = w.plan("layers.3.self_attn.o_proj.weight")};
        };

        const auto ord = run_qsa("qsa_q,qsa_k,qsa_o", "");
        const auto low = run_qsa("qsa_q,qsa_k,qsa_o", "qsa_q=hifi2,qsa_k=hifi2,qsa_o=hifi2");
        CHECK(ord.q.logical == ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(ord.q.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(ord.k.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(ord.o.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(low.q.fidelity == ttiom::dense::Fidelity::HiFi2);
        CHECK(low.k.fidelity == ttiom::dense::Fidelity::HiFi2);
        CHECK(low.o.fidelity == ttiom::dense::Fidelity::HiFi2);
        CHECK(std::memcmp(ord.y.data(), low.y.data(), ord.y.size() * sizeof(float)) != 0);
    }

    TEST_CASE("qsa: qsa_topk_desc selects FusedBf16 / DescendingScore order with exact top-512 set parity") {
        constexpr std::int64_t kPos = 2560;  // l1 decode position: 640 visible blocks (> 512)
        constexpr std::int64_t kC = 4096;

        class ProbeSink final : public ttiom::dense::PointSink {
        public:
            void step_begin(const ttiom::dense::Step&) override {}
            bool runs_layer(int) const override { return true; }
            void step_end() override {}
            bool preserves_fused_path() const override { return true; }
            bool wants(std::string_view name) const override {
                return name == q::kQsaOwnPicks || name == q::kQsaOwnScores;
            }
            void at_point(
                std::string_view name,
                int layer,
                ttnn::Tensor& tensor,
                int nrows,
                const ttiom::dense::PointMap*) override {
                if (layer != kLayer) {
                    return;
                }
                const std::size_t width = tensor.logical_shape()[-1];
                const std::size_t count = static_cast<std::size_t>(nrows) * width;
                if (name == q::kQsaOwnPicks) {
                    const auto raw = tensor.to_vector<std::uint32_t>();
                    REQUIRE(raw.size() >= count);
                    picks.assign(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(count));
                } else if (name == q::kQsaOwnScores) {
                    if (tensor.dtype() == ttnn::DataType::FLOAT32) {
                        const auto raw = tensor.to_vector<float>();
                        REQUIRE(raw.size() >= count);
                        scores.assign(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(count));
                        scores_fp32 = true;
                    } else {
                        REQUIRE(tensor.dtype() == ttnn::DataType::BFLOAT16);
                        const auto raw = tensor.to_vector<bfloat16>();
                        REQUIRE(raw.size() >= count);
                        scores.resize(count);
                        for (std::size_t k = 0; k < count; ++k) {
                            scores[k] = static_cast<float>(raw[k]);
                        }
                        scores_fp32 = false;
                    }
                    score_w = static_cast<std::uint32_t>(width);
                }
            }
            std::vector<std::uint32_t> picks;
            std::vector<float> scores;
            std::uint32_t score_w = 0;
            bool scores_fp32 = false;
        };

        const auto run_one = [&](bool score_fp32, bool topk_desc) -> ProbeSink {
            t::Fixture& f = t::Fixture::get(
                {.layers = {kLayer},
                 .top = false,
                 .sessions = 1,
                 .context_length = kC,
                 .qsa_fused = true,
                 .qsa_score_fp32 = score_fp32,
                 .qsa_topk_desc = topk_desc});
            CHECK(f.recipe().qsa_fused());
            CHECK(f.recipe().qsa_score_fp32() == score_fp32);
            CHECK(f.recipe().qsa_topk_desc() == topk_desc);

            t::Driver d(f, "l1", kLayer);
            load_golden(f, d.golden(), 0, kPos);

            StepRows rows;
            rows.add(d.golden(), 0, kPos, ttiom::dense::Mode::Decode);
            const ttiom::dense::Step step = rows.step();

            q::Program& prog = d.program(t::kDecodeR);
            const t::HostTensor<float> x_row = d.golden().rows(kLayer, "attn.x", kPos, 1);
            t::HostTensor<float> x{.shape = {t::kDecodeR, x_row.shape[1]}, .data = {}};
            x.data.assign(static_cast<std::size_t>(t::kDecodeR) * static_cast<std::size_t>(x_row.shape[1]), 0.0F);
            std::copy(x_row.data.begin(), x_row.data.end(), x.data.begin());

            const auto upload = [&](ttnn::Tensor& dst) {
                const auto dt = dst.dtype();
                const tt::tt_metal::TensorSpec sp(
                    dst.logical_shape(),
                    tt::tt_metal::TensorLayout(
                        dt, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
                ttnn::Tensor host = (dt == ttnn::DataType::FLOAT32)
                                        ? ttnn::Tensor::from_vector(x.data, sp)
                                        : ttnn::Tensor::from_vector(
                                              [&] {
                                                  std::vector<bfloat16> bf(x.data.size());
                                                  for (std::size_t k = 0; k < x.data.size(); ++k) {
                                                      bf[k] = bfloat16(x.data[k]);
                                                  }
                                                  return bf;
                                              }(),
                                              sp);
                ttnn::copy_to_device(host, dst, ttnn::QueueId(0));
            };
            upload(prog.buffers().attn_x);
            upload(prog.buffers().attn_x32);
            if (prog.buffers().handoff.qsa_reads_l1 && prog.buffers().attn_x32_l1.has_value()) {
                ttnn::to_memory_config(
                    prog.buffers().attn_x32,
                    prog.buffers().attn_x32_l1->memory_config(),
                    std::nullopt,
                    *prog.buffers().attn_x32_l1);
            }

            ProbeSink sink;
            ttiom::dense::PointSink* const prev = d.env(t::kDecodeR).points;
            d.env(t::kDecodeR).points = &sink;
            struct Guard {
                ttiom::dense::PointSink*& slot;
                ttiom::dense::PointSink* prev;
                ~Guard() { slot = prev; }
            } guard{d.env(t::kDecodeR).points, prev};
            d.env(t::kDecodeR).rows = 1;
            d.env(t::kDecodeR).chunk = 0;
            prog.tables(std::span<const ttiom::dense::Step>(&step, 1));
            prog.write_tables(0);
            prog.slots().qsa->run(kLayer);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            return sink;
        };

        for (const bool score_fp32 : {false, true}) {
            CAPTURE(score_fp32);
            const ProbeSink asc = run_one(score_fp32, false);
            const ProbeSink desc = run_one(score_fp32, true);
            REQUIRE(asc.picks.size() == t::kTopkK);
            REQUIRE(desc.picks.size() == t::kTopkK);
            CHECK(asc.scores_fp32 == score_fp32);
            CHECK(desc.scores_fp32 == score_fp32);

            const std::vector<std::uint32_t> win{0U, static_cast<std::uint32_t>((kPos + 1) / 4)};
            const t::TopkCheckResult chk_asc = t::verify_topk_exact_set(
                asc.scores, win, 1U, asc.score_w, asc.picks, t::kTopkK, !score_fp32, t::TopkOrder::AscendingId);
            INFO(chk_asc.error);
            CHECK(chk_asc.ok);

            const t::TopkOrder want_desc = score_fp32 ? t::TopkOrder::DescendingScore : t::TopkOrder::FusedBf16;
            const t::TopkCheckResult chk_desc = t::verify_topk_exact_set(
                desc.scores, win, 1U, desc.score_w, desc.picks, t::kTopkK, !score_fp32, want_desc);
            INFO(chk_desc.error);
            CHECK(chk_desc.ok);

            CHECK(asc.picks != desc.picks);
            std::vector<std::uint32_t> asc_sorted = asc.picks;
            std::vector<std::uint32_t> desc_sorted = desc.picks;
            std::sort(asc_sorted.begin(), asc_sorted.end());
            std::sort(desc_sorted.begin(), desc_sorted.end());
            CHECK(asc_sorted == desc_sorted);
        }
    }

    TEST_CASE(
        "qsa: prefill causal FlashAttention matches ops::qsa_attention, keeps state bitwise identical, and leaks no "
        "DRAM") {
        constexpr int kFlashR = 2048;
        constexpr int kWidth = 4096;
        constexpr double kMinCosine = 0.99999;
        constexpr double kMaxAbsAttn = 4e-2;  // BF16 SDPA output/out_im: ~2.5 BF16 ULPs at max|ref| ≈ 3.37
        constexpr double kMaxAbsGated = 2e-2;
        constexpr double kMaxRelL2 = 5e-3;

        t::Fixture& f = t::Fixture::get(
            {.layers = {kLayer}, .top = false, .sessions = 1, .context_length = kSmallC, .kv_format = "bf16"});
        q::QsaState& st = state(f);
        const int qi = q::qsa_index(f.recipe().args(), kLayer);
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        const t::HostTensor<float> base_x = g.rows(kLayer, "attn.x", 0, 96);
        const std::size_t x_w = static_cast<std::size_t>(base_x.shape[1]);

        const auto make_x = [&](int R, int valid_rows, std::int64_t start_pos) {
            t::HostTensor<float> out{.shape = {R, static_cast<std::int64_t>(x_w)}, .data = {}};
            out.data.resize(static_cast<std::size_t>(R) * x_w, 0.0F);
            for (int r = 0; r < valid_rows; ++r) {
                const std::int64_t pos = start_pos + r;
                const std::size_t src_row = pos == 0 ? 0U : 1U + static_cast<std::size_t>((pos - 1) % 95);
                std::copy_n(
                    base_x.data.data() + (src_row * x_w), x_w, out.data.data() + (static_cast<std::size_t>(r) * x_w));
            }
            return out;
        };

        const auto make_step = [&](std::int64_t start_pos, int n) {
            std::vector<std::int32_t> tokens(static_cast<std::size_t>(n), 7);
            return ttiom::dense::Step{
                .mode = ttiom::dense::Mode::Prefill,
                .tokens = std::move(tokens),
                .start_pos = start_pos,
                .logits = ttiom::dense::Logits::None};
        };

        const auto zero_state = [&]() {
            const auto zero_tensor = [&](const ttnn::Tensor& t) {
                const ttnn::Tensor z = ttnn::zeros(
                    t.logical_shape(), t.dtype(), t.layout(), std::ref(device()), tt::tt_metal::MemoryConfig{});
                ttnn::copy(z, t);
            };
            zero_tensor(st.k(qi));
            zero_tensor(st.v(qi));
            zero_tensor(st.pooled(qi));
            zero_tensor(st.tail(qi));
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        };

        struct RunOut {
            std::vector<float> attn;
            std::vector<float> gated;
            q::QsaSelectDispatchStats stats;
            t::QsaBytes state_bytes;
        };

        const auto run_chunk = [&](int R, std::int64_t start_pos, int n, bool force_sparse) -> RunOut {
            q::Program& prog = d.program(R);
            q::Stage& stg = *prog.slots().qsa;
            const ttiom::dense::Step step = make_step(start_pos, n);

            d.eager().clear();
            d.eager().probe("qsa.attn", kLayer);
            d.eager().probe("qsa.gated", kLayer);
            if (force_sparse) {
                d.eager().probe(q::kQsaOwnPicks, kLayer);
            }
            d.eager().step_begin(step);

            q::reset_qsa_select_dispatch_stats(stg);
            prog.tables(std::span<const ttiom::dense::Step>(&step, 1));
            prog.write_tables(0);
            d.env(R).rows = n;
            ++d.env(R).step;

            const t::HostTensor<float> x = make_x(R, n, start_pos);
            q::Buffers& b = prog.buffers();
            const auto write_x = [&](ttnn::Tensor& dst) {
                const tt::tt_metal::TensorSpec sp(
                    dst.logical_shape(),
                    tt::tt_metal::TensorLayout(
                        dst.dtype(), tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
                if (dst.dtype() == ttnn::DataType::BFLOAT16) {
                    std::vector<bfloat16> bf(x.data.size());
                    for (std::size_t i = 0; i < x.data.size(); ++i) {
                        bf[i] = bfloat16(x.data[i]);
                    }
                    ttnn::copy_to_device(ttnn::Tensor::from_vector(std::move(bf), sp), dst);
                } else {
                    ttnn::copy_to_device(ttnn::Tensor::from_vector(x.data, sp), dst);
                }
            };
            write_x(b.attn_x);
            write_x(b.attn_x32);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

            stg.run(kLayer);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            d.eager().step_end();

            const std::span<const float> attn_s = d.eager().probed("qsa.attn", kLayer);
            const std::span<const float> gated_s = d.eager().probed("qsa.gated", kLayer);
            REQUIRE(attn_s.size() == static_cast<std::size_t>(n) * kWidth);
            REQUIRE(gated_s.size() == static_cast<std::size_t>(n) * kWidth);

            return {
                .attn = {attn_s.begin(), attn_s.end()},
                .gated = {gated_s.begin(), gated_s.end()},
                .stats = q::qsa_select_dispatch_stats(stg),
                .state_bytes = t::read_qsa_bytes(st, qi, 0, start_pos + n)};
        };

        const auto check_close = [&](std::string_view label,
                                     const std::vector<float>& got,
                                     const std::vector<float>& ref,
                                     double max_abs_bound) {
            const td::Metrics m = td::compare(got, ref);
            double dot = 0.0, na = 0.0, nb = 0.0, max_ref = 0.0;
            for (std::size_t idx = 0; idx < got.size(); ++idx) {
                const double a = got[idx];
                const double b = ref[idx];
                dot += a * b;
                na += a * a;
                nb += b * b;
                max_ref = std::max(max_ref, std::abs(b));
            }
            const double cosine = dot / (std::sqrt(na) * std::sqrt(nb));
            MESSAGE(
                label << ": cosine=" << cosine << " pcc=" << m.pcc << " max_abs=" << m.max_abs << " max_ref=" << max_ref
                      << " rel_l2=" << m.rel_l2);
            CHECK(m.nonfinite_equal);
            CHECK(cosine >= kMinCosine);
            CHECK(m.max_abs <= max_abs_bound);
            CHECK(m.rel_l2 <= kMaxRelL2);
        };

        // 1. Full chunk: R = 2048, P = 0, n = 2048.
        {
            zero_state();
            const RunOut flash = run_chunk(kFlashR, 0, 2048, false);
            CHECK(flash.stats.flash_prefill_steps == 1U);
            CHECK(flash.stats.last_scorer == q::QsaScorerPath::Skipped);
            CHECK(flash.stats.topk_path == q::QsaTopkPath::None);

            zero_state();
            const RunOut ref = run_chunk(kFlashR, 0, 2048, true);
            CHECK(ref.stats.flash_prefill_steps == 0U);
            CHECK(ref.stats.legacy_scorer_steps == 1U);

            check_close("flash P=0 n=2048 qsa.attn", flash.attn, ref.attn, kMaxAbsAttn);
            check_close("flash P=0 n=2048 qsa.gated", flash.gated, ref.gated, kMaxAbsGated);
            CHECK(flash.state_bytes == ref.state_bytes);
        }

        // 2. Partial chunk: R = 2048, P = 0, n = 700 (n < R).
        {
            zero_state();
            const RunOut flash = run_chunk(kFlashR, 0, 700, false);
            CHECK(flash.stats.flash_prefill_steps == 1U);

            zero_state();
            const RunOut ref = run_chunk(kFlashR, 0, 700, true);
            CHECK(ref.stats.flash_prefill_steps == 0U);

            check_close("flash P=0 n=700 qsa.attn", flash.attn, ref.attn, kMaxAbsAttn);
            check_close("flash P=0 n=700 qsa.gated", flash.gated, ref.gated, kMaxAbsGated);
            CHECK(flash.state_bytes == ref.state_bytes);
        }

        // 3. Non-zero P: prime [0, 512), then run R = 2048, P = 512, n = 512 (P + n = 1024 <= 2048).
        {
            zero_state();
            (void)run_chunk(kFlashR, 0, 512, false);
            const RunOut flash = run_chunk(kFlashR, 512, 512, false);
            CHECK(flash.stats.flash_prefill_steps == 1U);

            zero_state();
            (void)run_chunk(kFlashR, 0, 512, true);
            const RunOut ref = run_chunk(kFlashR, 512, 512, true);
            CHECK(ref.stats.flash_prefill_steps == 0U);

            check_close("flash P=512 n=512 qsa.attn", flash.attn, ref.attn, kMaxAbsAttn);
            check_close("flash P=512 n=512 qsa.gated", flash.gated, ref.gated, kMaxAbsGated);
            CHECK(flash.state_bytes == ref.state_bytes);
        }

        // 4. Fallback verification: P = 2048, n = 64 (P + n > 2048) and R = 32 do not increment flash_prefill_steps.
        {
            const RunOut past = run_chunk(kFlashR, 2048, 64, false);
            CHECK(past.stats.flash_prefill_steps == 0U);
            CHECK(past.stats.legacy_scorer_steps == 1U);

            const RunOut dec = run_chunk(t::kDecodeR, 0, 1, false);
            CHECK(dec.stats.flash_prefill_steps == 0U);
        }

        // 5. DRAM allocation hygiene across repeated FlashAttention runs (P = 0 and P = 512).
        {
            q::Program& prog = d.program(kFlashR);
            q::Stage& stg = *prog.slots().qsa;
            ttiom::dense::PointSink* const saved = d.env(kFlashR).points;
            d.env(kFlashR).points = nullptr;
            const auto run_silent_flash = [&](std::int64_t start_pos, int n) {
                const ttiom::dense::Step step = make_step(start_pos, n);
                prog.tables(std::span<const ttiom::dense::Step>(&step, 1));
                prog.write_tables(0);
                d.env(kFlashR).rows = n;
                ++d.env(kFlashR).step;
                stg.run(kLayer);
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            };
            // Warm up both P = 0 and P = 512 program cache entries, then verify zero net DRAM/L1 leak.
            run_silent_flash(0, 2048);
            run_silent_flash(512, 512);
            td::expect_no_allocation(device(), [&] { run_silent_flash(0, 2048); });
            td::expect_no_allocation(device(), [&] { run_silent_flash(512, 512); });
            d.env(kFlashR).points = saved;
        }
    }
}  // TEST_SUITE

TEST_SUITE("full") {
    // QSA/STAGE review R1-3 and R2-1: at N 8 sets (S 131,072) the chunk shape scores in blocks of 64 rows
    // (qsa_score_rows), the path a multi-Session prefill takes, and F1's chunk rows 64–95 fall in block 1; set 0 then
    // holds what N 1's does, so every point and the own picks equal the whole-R run's (B = R at N 1).
    TEST_CASE("qsa: row-block scoring (B < R): s1 layer 3 F1 at N 8 sets against N 1, bitwise, rows in block 1") {
        constexpr int kManySets = 8;
        constexpr std::int64_t kFullC = 131'072;
        t::Fixture& one = fixture({3}, std::nullopt, 1, kFullC);
        t::Fixture& many = fixture({3}, std::nullopt, kManySets, kFullC);
        const auto T = [&](t::Fixture& f) { return static_cast<std::uint64_t>(state(f).pooled(0).logical_shape()[2]); };
        REQUIRE(state(one).S() == kFullC);
        REQUIRE(state(many).S() == kFullC);
        REQUIRE(state(many).sets() == kManySets);
        const std::uint32_t whole_rows = q::qsa_score_rows(t::kChunkR, T(one));
        const std::uint32_t B = q::qsa_score_rows(t::kChunkR, T(many));
        REQUIRE(whole_rows == t::kChunkR);
        MESSAGE("s1 L3 F1 at N 1: B " << whole_rows << "; at N " << kManySets << ": B " << B);
        const t::Schedule& s = schedule("s1", 0);
        const CaseResult whole = qsa_case(one, "s1", 3, s, {96, 99, 104}, true);
        const CaseResult blocks = qsa_case(many, "s1", 3, s, {96, 99, 104}, true);
        // The chunk's valid rows (one chunk step from from_state): some must lie at or past B, in block ≥ 1.
        std::int64_t chunk_rows = 0;
        for (const OwnRow& r : whole.own) {
            chunk_rows += s.shape_at(r.position) == t::Shape::Chunk ? 1 : 0;
        }
        CAPTURE(chunk_rows);
        REQUIRE(chunk_rows <= t::kChunkR);
        REQUIRE(chunk_rows > static_cast<std::int64_t>(B));
        REQUIRE(blocks.own.size() == whole.own.size());
        for (std::size_t i = 0; i < whole.own.size(); ++i) {
            CAPTURE(whole.own[i].position);
            CHECK(blocks.own[i].position == whole.own[i].position);
            CHECK(blocks.own[i].picks == whole.own[i].picks);
        }
        REQUIRE(blocks.got.size() == whole.got.size());
        for (const auto& [name, w] : whole.got) {
            CAPTURE(name);
            const t::Captured& b = blocks.got.at(name);
            CHECK(b.positions == w.positions);
            const td::Metrics m = td::compare(b.values, w.values);
            MESSAGE("s1 L3 F1 " << name << ": N " << kManySets << " (row blocks) against N 1: max_abs " << m.max_abs);
            CHECK(b.values == w.values);
        }
    }

    TEST_CASE("qsa: s1 layer 3 F1 at Precision{} (bf16 activations): printed only, every value finite") {
        qsa_case(fixture({3}, q::Precision{}, 1, 131'072), "s1", 3, schedule("s1", 0), {96, 99, 104}, false);
    }

    // QSA/BREADTH: every QSA layer × {s1 F1, s1 F2, l1 from state/2048}, one fixture per KV format at C 131,072.
    TEST_CASE("qsa: breadth bfp8_b: every QSA layer, s1 F1 and F2, l1 from state/2048; worst numbers printed") {
        breadth(qsa_layers(), "bfp8_b", ttnn::DataType::BFLOAT8_B, 2);
    }

    TEST_CASE("qsa: breadth bf16: every QSA layer, s1 F1 and F2, l1 from state/2048; worst numbers printed") {
        breadth(qsa_layers(), "bf16", ttnn::DataType::BFLOAT16, 3);
    }

    // ---- 015-QW4-PERF/QSA/QSA-WIRE-SELECT: Basalt dispatch-threshold tests (2,051 vs 2,052, mixed-session straddling
    // 2,052, and last partial 32-block page [992, 1024) bordering the 32 pad rows of T = 2,080), eager + Metal trace.
    TEST_CASE(
        "qsa: Basalt dispatch thresholds: 2,051 vs 2,052, mixed-session straddling 2,052, and last partial page") {
        namespace trace = ttnn::operations::trace;
        constexpr int kThreshSets = 2;
        constexpr std::int64_t kThreshC = 4'096;
        constexpr std::uint32_t kQuarter = static_cast<std::uint32_t>(kThreshC / 4);  // 1,024
        constexpr std::uint32_t kPad = 32U;
        constexpr std::uint32_t kTotalT = (kThreshSets * kQuarter) + kPad;  // 2,080
        constexpr std::uint32_t kIxDim = 128U;

        t::Fixture& f_fused = t::Fixture::get(
            {.layers = {kLayer}, .top = false, .sessions = kThreshSets, .context_length = kThreshC, .qsa_fused = true});
        t::Fixture& f_unfused = t::Fixture::get(
            {.layers = {kLayer},
             .top = false,
             .sessions = kThreshSets,
             .context_length = kThreshC,
             .qsa_fused = false});
        q::QsaState& st_fused = state(f_fused);
        q::QsaState& st_unfused = state(f_unfused);
        const int qi = q::qsa_index(f_fused.recipe().args(), kLayer);
        REQUIRE(st_fused.S() == kThreshC);
        REQUIRE(st_fused.sets() == kThreshSets);
        REQUIRE(st_fused.pooled(qi).logical_shape()[2] == kTotalT);

        t::Driver d_fused(f_fused, "s1", kLayer);
        t::Driver d_unfused(f_unfused, "s1", kLayer);
        const t::Golden& g = d_fused.golden();

        // Extract a unit direction along the unrotated dims [0..63] of indexer.q_normed at golden pos 0 so
        // dot(ix_q[h], amp * dir) is strictly positive and invariant to RoPE position p for every p.
        const t::HostTensor<float> x_row0 = g.rows(kLayer, "attn.x", 0, 1);
        std::vector<float> q_dir(kIxDim, 0.0F);
        {
            std::vector<float> qn = g.rows(kLayer, "indexer.q_normed", 0, 1).data;
            REQUIRE(qn.size() == 4U * kIxDim);
            t::permute_rows(qn, static_cast<int>(kIxDim), kRot);
            double norm2 = 0.0;
            for (std::uint32_t d = 0; d < 64U; ++d) {
                q_dir[d] = qn[d];  // head 0 unrotated dims [0..63]
                norm2 += static_cast<double>(q_dir[d]) * static_cast<double>(q_dir[d]);
            }
            REQUIRE(norm2 > 1e-6);
            const float inv = static_cast<float>(1.0 / std::sqrt(norm2));
            for (std::uint32_t d = 0; d < 64U; ++d) {
                q_dir[d] *= inv;
            }
        }

        // Plant distinct synthetic K/V rows in both sessions so attn_y reflects which blocks were picked.
        const auto seed_kv = [&](q::QsaState& st) {
            std::mt19937 rng(0xB45A'1701U);
            std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
            t::QsaRows init{.R = kThreshC};
            init.k.resize(static_cast<std::size_t>(kThreshC) * 512U);
            init.v.resize(init.k.size());
            init.pooled.assign(static_cast<std::size_t>(kQuarter) * kIxDim, 0.0F);
            for (float& v : init.k) {
                v = dist(rng);
            }
            for (float& v : init.v) {
                v = dist(rng);
            }
            for (int u = 0; u < kThreshSets; ++u) {
                t::load_qsa_rows(st, qi, u, init);
            }
        };
        seed_kv(st_fused);

        // Plant pooled keys [0, kTotalT) directly (including the 32 pad rows [2048, 2080)) using per-block amplitudes.
        const auto plant_pooled = [&](q::QsaState& st, const std::vector<float>& amps) {
            REQUIRE(amps.size() == kTotalT);
            std::vector<bfloat16> rows_bf(static_cast<std::size_t>(kTotalT) * kIxDim, bfloat16(0.0F));
            for (std::uint32_t b = 0; b < kTotalT; ++b) {
                const float a = amps[b];
                if (a == 0.0F) {
                    continue;
                }
                const std::size_t off = std::size_t{b} * kIxDim;
                for (std::uint32_t d = 0; d < 64U; ++d) {
                    rows_bf[off + d] = bfloat16(a * q_dir[d]);
                }
            }
            const auto spec_rm = [](ttnn::DataType dt, ttnn::Shape shape) {
                return tt::tt_metal::TensorSpec(
                    std::move(shape),
                    tt::tt_metal::TensorLayout(
                        dt, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
            };
            ttnn::MeshDevice& dev = device();
            const ttnn::Tensor src = ttnn::Tensor::from_vector(
                rows_bf, spec_rm(ttnn::DataType::BFLOAT16, ttnn::Shape({1, 1, kTotalT, kIxDim})), &dev);
            std::vector<std::uint32_t> targets(kTotalT);
            std::iota(targets.begin(), targets.end(), 0U);
            const ttnn::Tensor idx =
                ttnn::Tensor::from_vector(targets, spec_rm(ttnn::DataType::UINT32, ttnn::Shape({kTotalT})), &dev);
            ttiom::ops::write_tile_rows(src, idx, st.pooled(qi));
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        };

        // Helper: build owning StepRows for (session, pos) pairs using golden token 0.
        const auto make_decode_rows = [&](const std::vector<std::pair<int, std::int64_t>>& sp) {
            StepRows rows;
            for (const auto& [u, p] : sp) {
                rows.ids.push_back(g.tokens().at(0));
                rows.sessions.push_back(u);
                rows.positions.push_back(p);
                rows.modes.push_back(ttiom::dense::Mode::Decode);
            }
            return rows;
        };

        // Helper: write x_row0 into every active row of attn_x and attn_x32 on prog.
        const auto write_x_rows = [&](q::Program& prog, int nrows) {
            t::HostTensor<float> x{.shape = {t::kDecodeR, x_row0.shape[1]}, .data = {}};
            x.data.assign(static_cast<std::size_t>(t::kDecodeR) * static_cast<std::size_t>(x_row0.shape[1]), 0.0F);
            for (int r = 0; r < nrows; ++r) {
                std::copy(
                    x_row0.data.begin(),
                    x_row0.data.end(),
                    x.data.begin() + (static_cast<std::ptrdiff_t>(r) * x_row0.shape[1]));
            }
            const auto upload = [&](ttnn::Tensor& dst) {
                const auto dt = dst.dtype();
                const auto shape = dst.logical_shape();
                const tt::tt_metal::TensorSpec sp(
                    shape,
                    tt::tt_metal::TensorLayout(
                        dt, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
                ttnn::Tensor host = (dt == ttnn::DataType::FLOAT32)
                                        ? ttnn::Tensor::from_vector(x.data, sp)
                                        : ttnn::Tensor::from_vector(
                                              [&] {
                                                  std::vector<bfloat16> bf(x.data.size());
                                                  for (std::size_t k = 0; k < x.data.size(); ++k) {
                                                      bf[k] = bfloat16(x.data[k]);
                                                  }
                                                  return bf;
                                              }(),
                                              sp);
                ttnn::copy_to_device(host, dst, ttnn::QueueId(0));
            };
            upload(prog.buffers().attn_x);
            upload(prog.buffers().attn_x32);
            if (prog.buffers().handoff.qsa_reads_l1 && prog.buffers().attn_x32_l1.has_value()) {
                ttnn::to_memory_config(
                    prog.buffers().attn_x32,
                    prog.buffers().attn_x32_l1->memory_config(),
                    std::nullopt,
                    *prog.buffers().attn_x32_l1);
            }
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        };

        struct ProbedRun {
            std::vector<std::uint32_t> picks;  // [rows, 512]
            std::vector<float> scores;         // [rows, score_w]
            std::uint32_t score_w = 0;
            std::uint32_t score_lo = 0;
            bool scores_fp32 = false;
            std::vector<float> attn_y;  // [rows, 2048]
            q::QsaSelectDispatchStats stats;
        };

        class BasaltProbeSink final : public ttiom::dense::PointSink {
        public:
            void step_begin(const ttiom::dense::Step&) override {}
            bool runs_layer(int) const override { return true; }
            void step_end() override {}
            bool preserves_fused_path() const override { return true; }
            bool wants(std::string_view name) const override {
                return name == q::kQsaOwnPicks || name == q::kQsaOwnScores;
            }
            void at_point(
                std::string_view name,
                int layer,
                ttnn::Tensor& tensor,
                int nrows,
                const ttiom::dense::PointMap*) override {
                if (layer != kLayer) {
                    return;
                }
                const std::size_t width = tensor.logical_shape()[-1];
                const std::size_t count = static_cast<std::size_t>(nrows) * width;
                if (name == q::kQsaOwnPicks) {
                    const auto raw = tensor.to_vector<std::uint32_t>();
                    REQUIRE(raw.size() >= count);
                    picks.assign(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(count));
                } else if (name == q::kQsaOwnScores) {
                    if (tensor.dtype() == ttnn::DataType::FLOAT32) {
                        const auto raw = tensor.to_vector<float>();
                        REQUIRE(raw.size() >= count);
                        scores.assign(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(count));
                        scores_fp32 = true;
                    } else {
                        REQUIRE(tensor.dtype() == ttnn::DataType::BFLOAT16);
                        const auto raw = tensor.to_vector<bfloat16>();
                        REQUIRE(raw.size() >= count);
                        scores.resize(count);
                        for (std::size_t k = 0; k < count; ++k) {
                            scores[k] = static_cast<float>(raw[k]);
                        }
                        scores_fp32 = false;
                    }
                    score_w = static_cast<std::uint32_t>(width);
                }
            }
            std::vector<std::uint32_t> picks;
            std::vector<float> scores;
            std::uint32_t score_w = 0;
            bool scores_fp32 = false;
        };

        const auto run_probed = [&](t::Driver& d, const std::vector<std::pair<int, std::int64_t>>& sp) -> ProbedRun {
            const StepRows rows = make_decode_rows(sp);
            const ttiom::dense::Step step = rows.step();
            q::Program& prog = d.program(t::kDecodeR);
            q::Stage& qsa_stage = *prog.slots().qsa;
            q::enable_qsa_select_telemetry(qsa_stage, true);
            q::reset_qsa_select_dispatch_stats(qsa_stage);
            BasaltProbeSink sink;
            ttiom::dense::PointSink* const prev = d.env(t::kDecodeR).points;
            d.env(t::kDecodeR).points = &sink;
            struct Guard {
                ttiom::dense::PointSink*& slot;
                ttiom::dense::PointSink* prev;
                ~Guard() { slot = prev; }
            } guard{d.env(t::kDecodeR).points, prev};
            d.env(t::kDecodeR).rows = static_cast<int>(sp.size());
            d.env(t::kDecodeR).chunk = 0;
            write_x_rows(prog, static_cast<int>(sp.size()));
            prog.tables(std::span<const ttiom::dense::Step>(&step, 1));
            prog.write_tables(0);
            qsa_stage.run(kLayer);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            const std::vector<float> full_y = t::read_floats(prog.buffers().attn_y);
            const std::size_t row_w = static_cast<std::size_t>(x_row0.shape[1]);
            ProbedRun out;
            out.picks = std::move(sink.picks);
            out.scores = std::move(sink.scores);
            out.score_w = sink.score_w;
            out.scores_fp32 = sink.scores_fp32;
            int min_u = sp.front().first;
            for (const auto& [u, p] : sp) {
                min_u = std::min(min_u, u);
            }
            out.score_lo = (static_cast<std::uint32_t>(min_u) * kQuarter) / 32U * 32U;
            out.attn_y.assign(full_y.begin(), full_y.begin() + static_cast<std::ptrdiff_t>(sp.size() * row_w));
            out.stats = q::qsa_select_dispatch_stats(qsa_stage);
            return out;
        };

        // Helper: verify probed picks against QSA-HARNESS full-sort reference (`verify_topk_exact_set`).
        const auto verify_probed =
            [&](const ProbedRun& r, const std::vector<std::pair<int, std::int64_t>>& sp, t::TopkOrder order) {
                const auto nrows = static_cast<std::uint32_t>(sp.size());
                std::vector<std::uint32_t> local_win(2U * nrows, 0U);
                for (std::uint32_t row = 0; row < nrows; ++row) {
                    const std::uint32_t start = static_cast<std::uint32_t>(sp[row].first) * kQuarter;
                    const std::uint32_t len = static_cast<std::uint32_t>((sp[row].second + 1) / 4);
                    local_win[2U * row] = start - r.score_lo;
                    local_win[(2U * row) + 1U] = len;
                }
                std::vector<std::uint32_t> local_picks = r.picks;
                for (std::uint32_t& id : local_picks) {
                    if (id != t::kTopkSkipRow) {
                        REQUIRE(id >= r.score_lo);
                        id -= r.score_lo;
                    }
                }
                const t::TopkCheckResult chk = t::verify_topk_exact_set(
                    r.scores, local_win, nrows, r.score_w, local_picks, t::kTopkK, !r.scores_fp32, order);
                INFO(chk.error);
                CHECK(chk.ok);
            };

        const auto row_has_pick = [](const std::vector<std::uint32_t>& picks, std::uint32_t row, std::uint32_t id) {
            const auto first = picks.begin() + static_cast<std::ptrdiff_t>(std::size_t{row} * t::kTopkK);
            return std::find(first, first + t::kTopkK, id) != first + t::kTopkK;
        };

        // Capture ONE Metal trace for fused Qsa::run(kLayer) from a 0-row dummy step (as Runtime::capture() does),
        // with telemetry enabled beforehand so stats_out is bound at its fixed DRAM address inside the trace.
        q::Program& prog_f = d_fused.program(t::kDecodeR);
        q::Stage& qsa_f = *prog_f.slots().qsa;
        q::enable_qsa_select_telemetry(qsa_f, true);
        ttiom::dense::PointSink* const saved_sink_f = d_fused.env(t::kDecodeR).points;
        std::optional<ttnn::MeshTraceId> trace_id;
        struct CleanupGuard {
            t::Driver& drv;
            q::Stage& stg;
            ttiom::dense::PointSink* sink;
            std::optional<ttnn::MeshTraceId>& tid;
            ~CleanupGuard() {
                if (tid.has_value()) {
                    trace::release_trace(&device(), *tid);
                }
                drv.env(t::kDecodeR).points = sink;
                q::enable_qsa_select_telemetry(stg, false);
            }
        } cleanup{d_fused, qsa_f, saved_sink_f, trace_id};

        // Warm-up on a 1-row step (compiling/caching programs), then capture from 0-row dummy step (live_rows=0,
        // kv_len=0).
        {
            d_fused.env(t::kDecodeR).points = nullptr;
            const StepRows warm_rows = make_decode_rows({{0, 2050}});
            const ttiom::dense::Step warm = warm_rows.step();
            write_x_rows(prog_f, 1);
            prog_f.tables(std::span<const ttiom::dense::Step>(&warm, 1));
            prog_f.write_tables(0);
            qsa_f.run(kLayer);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

            const ttiom::dense::Step empty{.mode = ttiom::dense::Mode::Decode, .logits = ttiom::dense::Logits::None};
            prog_f.tables(std::span<const ttiom::dense::Step>(&empty, 1));
            prog_f.write_tables(0);
            trace_id = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
            qsa_f.run(kLayer);
            trace::end_trace_capture(&device(), *trace_id, ttnn::QueueId(0));
            d_fused.env(t::kDecodeR).points = saved_sink_f;
        }

        struct SilentRun {
            std::vector<float> attn_y;
            q::QsaSelectDispatchStats stats;
            std::uint32_t host_kv_len = 0;
        };
        const auto run_silent = [&](q::Program& prog,
                                    t::Driver& d,
                                    const std::vector<std::pair<int, std::int64_t>>& sp,
                                    bool use_trace) -> SilentRun {
            ttiom::dense::PointSink* const prev = d.env(t::kDecodeR).points;
            d.env(t::kDecodeR).points = nullptr;
            q::Stage& stg = *prog.slots().qsa;
            q::reset_qsa_select_dispatch_stats(stg);
            const StepRows rows = make_decode_rows(sp);
            const ttiom::dense::Step step = rows.step();
            write_x_rows(prog, static_cast<int>(sp.size()));
            prog.tables(std::span<const ttiom::dense::Step>(&step, 1));
            const std::uint32_t host_kv_len = prog.env().tables.host("qsa.kv_len", 0)[0];
            prog.write_tables(0);
            if (use_trace) {
                REQUIRE(trace_id.has_value());
                const td::GraphPeak peak = td::graph_peak(
                    device(), [&] { trace::execute_trace(&device(), *trace_id, ttnn::QueueId(0), false); });
                CHECK(peak.buffer_allocations == 0);
            } else {
                stg.run(kLayer);
            }
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            const std::vector<float> full_y = t::read_floats(prog.buffers().attn_y);
            const std::size_t row_w = static_cast<std::size_t>(x_row0.shape[1]);
            std::vector<float> y(full_y.begin(), full_y.begin() + static_cast<std::ptrdiff_t>(sp.size() * row_w));
            const q::QsaSelectDispatchStats stats = q::qsa_select_dispatch_stats(stg);
            d.env(t::kDecodeR).points = prev;
            return {.attn_y = std::move(y), .stats = stats, .host_kv_len = host_kv_len};
        };

        // ---- 1. 2,051 vs 2,052 visible positions (p = 2,050 visible=512 vs p = 2,051 visible=513 & p = 2,052)
        {
            std::vector<float> amps(kTotalT, 8.0F);  // traps everywhere outside active window, incl. pad [2048, 2080)
            for (std::uint32_t b = 0; b < 511U; ++b) {
                amps[b] = 0.5F + (0.002F * static_cast<float>(b));
            }
            amps[511U] = 0.0F;  // lowest in [0..511]: included at visible=512, displaced by block 512 at visible=513
            amps[512U] = 4.0F;  // highest in-window at p=2,052 (and freshly pooled at p=2,051)
            plant_pooled(st_fused, amps);

            // Seed tail slots 0..2 of Session 0 with q_dir so closing block 512 at p=2,051 produces a strong score.
            {
                std::vector<float> tail_v(3U * kIxDim, 0.0F);
                for (std::size_t s = 0; s < 3U; ++s) {
                    std::copy(q_dir.begin(), q_dir.end(), tail_v.begin() + static_cast<std::ptrdiff_t>(s * kIxDim));
                }
                const ttnn::Tensor src = ttnn::Tensor::from_vector(
                    tail_v,
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, 1, 3, kIxDim}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::FLOAT32,
                            tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                            tt::tt_metal::MemoryConfig{})),
                    &device());
                const ttnn::Tensor ids = ttnn::Tensor::from_vector(
                    std::vector<std::uint32_t>{0U, 1U, 2U},
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({3}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::UINT32,
                            tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                            tt::tt_metal::MemoryConfig{})),
                    &device());
                ttiom::ops::write_rows(src, ids, st_fused.tail(qi), 0U);
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            }

            // (a) p = 2,050 (2,051 visible positions, visible = 512): shortcut path.
            const ProbedRun p2050 = run_probed(d_fused, {{0, 2050}});
            verify_probed(p2050, {{0, 2050}}, t::TopkOrder::FusedBf16);
            CHECK(row_has_pick(p2050.picks, 0, 511U));
            CHECK_FALSE(row_has_pick(p2050.picks, 0, 512U));
            CHECK(p2050.stats.last_scorer == q::QsaScorerPath::QsaScan);  // probing=true keeps scores alive
            CHECK(p2050.stats.topk_path == q::QsaTopkPath::FusedRadix);
            CHECK(p2050.stats.topk_shortcut_rows == 1U);
            CHECK(p2050.stats.topk_radix_rows == 0U);

            for (const bool traced : {false, true}) {
                CAPTURE(traced);
                const SilentRun s2050 = run_silent(prog_f, d_fused, {{0, 2050}}, traced);
                CHECK(s2050.host_kv_len == 0U);
                CHECK(s2050.stats.last_kv_len == 0U);
                CHECK(s2050.stats.last_scorer == q::QsaScorerPath::Skipped);
                CHECK(s2050.stats.scorer_skipped_steps == 1U);
                CHECK(s2050.stats.qsa_scan_steps == 0U);
                CHECK(s2050.stats.topk_path == q::QsaTopkPath::FusedRadix);
                CHECK(s2050.stats.topk_shortcut_rows == 1U);
                CHECK(s2050.stats.topk_radix_rows == 0U);
                CHECK(std::memcmp(s2050.attn_y.data(), p2050.attn_y.data(), p2050.attn_y.size() * sizeof(float)) == 0);
            }

            // (b) p = 2,051 (2,052 visible positions, visible = 513, closes block 512): full radix top-k path.
            const ProbedRun p2051 = run_probed(d_fused, {{0, 2051}});
            verify_probed(p2051, {{0, 2051}}, t::TopkOrder::FusedBf16);
            CHECK(row_has_pick(p2051.picks, 0, 512U));
            CHECK_FALSE(row_has_pick(p2051.picks, 0, 513U));
            CHECK(p2051.stats.last_scorer == q::QsaScorerPath::QsaScan);
            CHECK(p2051.stats.topk_path == q::QsaTopkPath::FusedRadix);
            CHECK(p2051.stats.topk_shortcut_rows == 0U);
            CHECK(p2051.stats.topk_radix_rows == 1U);

            for (const bool traced : {false, true}) {
                CAPTURE(traced);
                const SilentRun s2051 = run_silent(prog_f, d_fused, {{0, 2051}}, traced);
                CHECK(s2051.host_kv_len == 513U);
                CHECK(s2051.stats.last_kv_len == 513U);
                CHECK(s2051.stats.last_scorer == q::QsaScorerPath::QsaScan);
                CHECK(s2051.stats.qsa_scan_steps == 1U);
                CHECK(s2051.stats.scorer_skipped_steps == 0U);
                CHECK(s2051.stats.topk_shortcut_rows == 0U);
                CHECK(s2051.stats.topk_radix_rows == 1U);
                CHECK(std::memcmp(s2051.attn_y.data(), p2051.attn_y.data(), p2051.attn_y.size() * sizeof(float)) == 0);
            }

            // (c) Unfused contrast at p = 2,050: shortcut OFF, legacy indexer_score_dsa + topk_large_indices runs.
            q::Program& prog_u = d_unfused.program(t::kDecodeR);
            const SilentRun u2050 = run_silent(prog_u, d_unfused, {{0, 2050}}, false);
            CHECK(u2050.host_kv_len == 512U);
            CHECK(u2050.stats.last_scorer == q::QsaScorerPath::IndexerScoreDsa);
            CHECK(u2050.stats.topk_path == q::QsaTopkPath::LegacyTopkLarge);
            CHECK(u2050.stats.legacy_scorer_steps == 1U);
            CHECK(u2050.stats.scorer_skipped_steps == 0U);

            // (d) Pooled key & raw-key ring still update unconditionally during shortcut on group-closing step p =
            // 2,047.
            plant_pooled(st_fused, amps);
            plant_pooled(st_unfused, amps);
            seed_kv(st_unfused);
            // Zero tail slots on both fixtures so p=2,047 pools identically from known tail slots 0..2 + row 0.
            {
                const ttnn::Tensor z_tail = ttnn::zeros(
                    st_fused.tail(qi).logical_shape(),
                    st_fused.tail(qi).dtype(),
                    st_fused.tail(qi).layout(),
                    std::ref(device()),
                    tt::tt_metal::MemoryConfig{});
                ttnn::copy(z_tail, st_fused.tail(qi));
                ttnn::copy(z_tail, st_unfused.tail(qi));
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            }
            const t::QsaBytes before_2047 = t::read_qsa_bytes(st_fused, qi, 0, 2048);
            const SilentRun f2047 = run_silent(prog_f, d_fused, {{0, 2047}}, false);
            const SilentRun u2047 = run_silent(prog_u, d_unfused, {{0, 2047}}, false);
            CHECK(f2047.stats.last_scorer == q::QsaScorerPath::Skipped);
            CHECK(f2047.host_kv_len == 0U);
            CHECK(u2047.stats.last_scorer == q::QsaScorerPath::IndexerScoreDsa);
            const t::QsaBytes after_f2047 = t::read_qsa_bytes(st_fused, qi, 0, 2048);
            const t::QsaBytes after_u2047 = t::read_qsa_bytes(st_unfused, qi, 0, 2048);
            CHECK(
                pooled_rows(st_fused, after_f2047.pooled, 511, 512) !=
                pooled_rows(st_fused, before_2047.pooled, 511, 512));
            CHECK(after_f2047.tail != before_2047.tail);
            // Fused 4A+4B (ops::qsa_proj + ops::qsa_index_prep) is Reordered vs unfused qk_mm_ + pool().
            const t::QsaRows rows_f2047 = t::read_qsa_rows(st_fused, qi, 0, 2048);
            const t::QsaRows rows_u2047 = t::read_qsa_rows(st_unfused, qi, 0, 2048);
            const auto pool_row_511 = [](const std::vector<float>& v) {
                return std::span<const float>(v).subspan(std::size_t{511} * kIxDim, kIxDim);
            };
            CHECK(td::compare(pool_row_511(rows_f2047.pooled), pool_row_511(rows_u2047.pooled)).rel_l2 < 1e-3);
            CHECK(td::compare(rows_f2047.tail, rows_u2047.tail).rel_l2 < 1e-3);
        }

        // ---- 2. Mixed-session batch straddling 2,052: Session 0 at 2,050 (visible=512), Session 1 at 2,052
        // (visible=513)
        {
            std::vector<float> amps(kTotalT, 8.0F);
            for (std::uint32_t b = 0; b < 512U; ++b) {
                amps[b] = 0.5F + (0.002F * static_cast<float>(b));
                amps[kQuarter + b] = 0.5F + (0.002F * static_cast<float>(b));
            }
            amps[kQuarter + 511U] = 0.0F;
            amps[kQuarter + 512U] = 4.0F;  // highest visible block in Session 1 (p = 2,052 -> p % 4 == 0, untouched)
            plant_pooled(st_fused, amps);

            const std::vector<std::pair<int, std::int64_t>> mixed{{0, 2050}, {1, 2052}};
            const ProbedRun pm = run_probed(d_fused, mixed);
            verify_probed(pm, mixed, t::TopkOrder::FusedBf16);
            CHECK(row_has_pick(pm.picks, 0, 511U));
            CHECK_FALSE(row_has_pick(pm.picks, 0, 512U));
            CHECK(row_has_pick(pm.picks, 1, kQuarter + 512U));
            CHECK_FALSE(row_has_pick(pm.picks, 1, kQuarter + 513U));
            CHECK(pm.stats.last_scorer == q::QsaScorerPath::QsaScan);
            CHECK(pm.stats.topk_shortcut_rows == 1U);
            CHECK(pm.stats.topk_radix_rows == 1U);

            for (const bool traced : {false, true}) {
                CAPTURE(traced);
                const SilentRun sm = run_silent(prog_f, d_fused, mixed, traced);
                CHECK(sm.host_kv_len == kQuarter + 513U);
                CHECK(sm.stats.last_scorer == q::QsaScorerPath::QsaScan);
                CHECK(sm.stats.qsa_scan_steps == 1U);
                CHECK(sm.stats.scorer_skipped_steps == 0U);
                CHECK(sm.stats.topk_shortcut_rows == 1U);
                CHECK(sm.stats.topk_radix_rows == 1U);
                CHECK(std::memcmp(sm.attn_y.data(), pm.attn_y.data(), pm.attn_y.size() * sizeof(float)) == 0);
            }
        }

        // ---- 3. Last partial 32-block page [992, 1024) of Session 1 bordering the 32 pad rows [2048, 2080) of T =
        // 2,080
        {
            // Edge A: visible = 992 (p = 3,968) vs visible = 993 (p = 3,972) — boundary into final 32-block page.
            std::vector<float> amps(kTotalT, 8.0F);  // traps on out-of-window blocks and all 32 pad rows [2048, 2080)
            for (std::uint32_t b = 0; b < 992U; ++b) {
                amps[kQuarter + b] = 0.25F + (0.001F * static_cast<float>(b));
            }
            amps[kQuarter + 992U] = 4.0F;  // trap when visible=992, highest valid block when visible=993
            plant_pooled(st_fused, amps);

            const ProbedRun p992 = run_probed(d_fused, {{1, 3968}});
            verify_probed(p992, {{1, 3968}}, t::TopkOrder::FusedBf16);
            CHECK_FALSE(row_has_pick(p992.picks, 0, kQuarter + 992U));
            CHECK(p992.stats.last_scorer == q::QsaScorerPath::QsaScan);
            CHECK(p992.stats.topk_shortcut_rows == 0U);
            CHECK(p992.stats.topk_radix_rows == 1U);

            const ProbedRun p993 = run_probed(d_fused, {{1, 3972}});
            verify_probed(p993, {{1, 3972}}, t::TopkOrder::FusedBf16);
            CHECK(row_has_pick(p993.picks, 0, kQuarter + 992U));
            CHECK_FALSE(row_has_pick(p993.picks, 0, kQuarter + 993U));
            const SilentRun t993 = run_silent(prog_f, d_fused, {{1, 3972}}, true);
            CHECK(t993.stats.last_scorer == q::QsaScorerPath::QsaScan);
            CHECK(t993.stats.topk_shortcut_rows == 0U);
            CHECK(t993.stats.topk_radix_rows == 1U);
            CHECK(std::memcmp(t993.attn_y.data(), p993.attn_y.data(), p993.attn_y.size() * sizeof(float)) == 0);

            // Edge B: visible = 1,023 (p = 4,092) vs visible = 1,024 (p = 4,095) — last block before pad [2048, 2080).
            std::fill(amps.begin(), amps.end(), 8.0F);  // all 32 pad rows [2048, 2080) hold 8.0 trap
            for (std::uint32_t b = 0; b < 1022U; ++b) {
                amps[kQuarter + b] = 0.25F + (0.001F * static_cast<float>(b));
            }
            amps[kQuarter + 1022U] = 4.0F;  // highest valid at visible=1,023
            amps[kQuarter + 1023U] = 8.0F;  // out-of-window trap at visible=1,023
            plant_pooled(st_fused, amps);

            const ProbedRun p1023 = run_probed(d_fused, {{1, 4092}});
            verify_probed(p1023, {{1, 4092}}, t::TopkOrder::FusedBf16);
            CHECK(row_has_pick(p1023.picks, 0, kQuarter + 1022U));
            CHECK_FALSE(row_has_pick(p1023.picks, 0, kQuarter + 1023U));
            for (std::uint32_t pad = 2U * kQuarter; pad < kTotalT; ++pad) {
                CHECK_FALSE(row_has_pick(p1023.picks, 0, pad));
            }
            const SilentRun t1023 = run_silent(prog_f, d_fused, {{1, 4092}}, true);
            CHECK(t1023.stats.last_scorer == q::QsaScorerPath::QsaScan);
            CHECK(t1023.stats.topk_shortcut_rows == 0U);
            CHECK(t1023.stats.topk_radix_rows == 1U);
            CHECK(std::memcmp(t1023.attn_y.data(), p1023.attn_y.data(), p1023.attn_y.size() * sizeof(float)) == 0);

            // At p = 4,095 (visible = 1,024, closes block 1,023): lower background so newly pooled block 1,023 wins,
            // while pad rows [2048, 2080) still hold 8.0 traps and must never leak.
            for (std::uint32_t b = 0; b < 1023U; ++b) {
                amps[kQuarter + b] = 0.05F + (0.0001F * static_cast<float>(b));
            }
            plant_pooled(st_fused, amps);
            {
                std::vector<float> tail_v(3U * kIxDim, 0.0F);
                for (std::size_t s = 0; s < 3U; ++s) {
                    std::copy(q_dir.begin(), q_dir.end(), tail_v.begin() + static_cast<std::ptrdiff_t>(s * kIxDim));
                }
                const ttnn::Tensor src = ttnn::Tensor::from_vector(
                    tail_v,
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, 1, 3, kIxDim}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::FLOAT32,
                            tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                            tt::tt_metal::MemoryConfig{})),
                    &device());
                const ttnn::Tensor ids = ttnn::Tensor::from_vector(
                    std::vector<std::uint32_t>{0U, 1U, 2U},
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({3}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::UINT32,
                            tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                            tt::tt_metal::MemoryConfig{})),
                    &device());
                ttiom::ops::write_rows(src, ids, st_fused.tail(qi), static_cast<std::uint32_t>(st_fused.tail_slots()));
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            }
            const ProbedRun p1024 = run_probed(d_fused, {{1, 4095}});
            verify_probed(p1024, {{1, 4095}}, t::TopkOrder::FusedBf16);
            CHECK(row_has_pick(p1024.picks, 0, kQuarter + 1023U));
            for (std::uint32_t pad = 2U * kQuarter; pad < kTotalT; ++pad) {
                CHECK_FALSE(row_has_pick(p1024.picks, 0, pad));
            }
            const SilentRun t1024 = run_silent(prog_f, d_fused, {{1, 4095}}, true);
            CHECK(t1024.stats.last_scorer == q::QsaScorerPath::QsaScan);
            CHECK(t1024.stats.topk_shortcut_rows == 0U);
            CHECK(t1024.stats.topk_radix_rows == 1U);
            CHECK(std::memcmp(t1024.attn_y.data(), p1024.attn_y.data(), p1024.attn_y.size() * sizeof(float)) == 0);
        }
    }
}  // TEST_SUITE
