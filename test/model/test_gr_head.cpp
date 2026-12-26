// SPDX-License-Identifier: Apache-2.0

// Qwen's final mix and head (GR/HEAD; src/model/dense/head.cpp) on the stage-test driver, fed golden `out` of
// layer 39 and golden final.x at qwen4-fast's schedules: final.x against bounds.hpp's bounds, the logits per shape
// bucket by the per-layer logits' chained bound (mean KL, confident top-1) and rel L2 ≤ the floor, the device argmax
// against the host's, logits() of Last, All and marked rows, allocation; the segment skeleton (A_1–B_3, A_39, B_39,
// H chained, stand-ins in the sibling slots). Suite `full`: the same at qwen4-full's schedules, hc set and unset.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat8.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>
#include <ttnn/operations/trace.hpp>

#include "alloc_check.hpp"
#include "dense/sampling.hpp"
#include "dense/tilize.hpp"
#include "device_fixture.hpp"
#include "bfp8_ref.hpp"
#include "driver.hpp"
#include "gr_cases.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/gguf_weights.hpp"
#include "model/dense/head.hpp"
#include "model/dense/program.hpp"
#include "model/dense/testing.hpp"
#include "q8_reference.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/row_write.hpp"

namespace {

namespace dense = ttiom::dense;
namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
namespace m = ttiom::test::dense;
using t::gr::bitwise_equal;
using t::gr::fast;
using t::gr::fast_run;
using t::gr::kBoundaryPoints;
using t::gr::kGrPoints;

// What the head's host methods returned in a run, by position.
struct HeadReads {
    std::map<std::int64_t, std::vector<float>> kept;  // logits(step)'s rows
    std::map<std::int64_t, std::int32_t> sampled;     // a greedy sample of the head row
};

// The captured logits row of a position.
std::span<const float> row_of(const t::Captured& c, std::int64_t position) {
    const auto it = std::find(c.positions.begin(), c.positions.end(), position);
    REQUIRE(it != c.positions.end());
    const auto w = static_cast<std::size_t>(c.width);
    return std::span<const float>(c.values).subspan(static_cast<std::size_t>(it - c.positions.begin()) * w, w);
}

// logits(step) by position (Last: the head row; All: every row, or the marked ones) and the greedy sample of the
// head row, which reads the device argmax.
void read_head(t::StepContext& c, HeadReads& out) {
    dense::HeadStage& head = c.program.head();
    const auto vocab = static_cast<std::size_t>(t::kVocab);
    const std::span<const float> got = head.logits(c.step);
    std::vector<std::int64_t> positions;
    for (int r = 0; r < c.rows; ++r) {
        const bool marked = c.step.logit_rows.empty() || c.step.logit_rows[static_cast<std::size_t>(r)] != 0;
        if (c.step.logits == dense::Logits::All ? marked : r == c.rows - 1) {
            positions.push_back(c.step.positions.empty() ? c.first + r : c.step.positions[static_cast<std::size_t>(r)]);
        }
    }
    REQUIRE(got.size() == positions.size() * vocab);
    for (std::size_t i = 0; i < positions.size(); ++i) {
        out.kept[positions[i]].assign(
            got.begin() + static_cast<std::ptrdiff_t>(i * vocab),
            got.begin() + static_cast<std::ptrdiff_t>((i + 1) * vocab));
    }
    const int R = c.program.env().R;
    const std::int64_t last = c.step.positions.empty() ? c.first + c.rows - 1 : c.step.positions.back();
    const std::vector<dense::RowSample> entries{
        {.row = c.rows - 1, .sampling = {.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0}, .index = last}};
    const dense::SampleReads reads = dense::plan_sample_reads(entries, c.rows, c.program.head_row(), R > t::kDecodeR);
    std::int32_t id = -1;
    head.sample(entries, reads, std::span(&id, 1));
    out.sampled[last] = id;
}

// Golden out of layer 39 into the streams, then the final mix and the head (final.x overridden with golden by the
// driver after its probe).
void final_and_head(t::StepContext& c, HeadReads* reads) {
    q::Buffers& b = c.program.buffers();
    c.write(b.streams, c.golden_at(39, "out"));
    c.program.slots().final_mix->run(q::kTopLayer);
    c.program.head().run(q::kTopLayer);
    if (reads != nullptr) {
        read_head(c, *reads);
    }
}

std::string number_line(const std::string& what, double v, double c, double bound) {
    char buf[160];
    std::snprintf(buf, sizeof buf, ": %.3e | ceiling %.3e | bound %.3e", v, c, bound);
    return what + buf;
}

// The logits per Schedule::shape_at bucket on the rows the set holds: mean KL(golden ‖ device) and the top-1
// disagreement on the confident positions against chained_bound of the per-layer logits entry, rel L2 against the
// floor; each line printed with c. Then logits() rows bitwise the probe's, and each sampled id the host argmax of
// the probe's head row.
void check_logits(t::Driver& d, const t::Schedule& schedule, const t::Captured& got, const HeadReads* reads) {
    const t::Golden& g = d.golden();
    const t::CeilingReport& report = d.report();
    const auto vocab = static_cast<std::size_t>(t::kVocab);
    REQUIRE(got.width == t::kVocab);
    std::map<t::Shape, std::vector<std::int64_t>> buckets;
    std::vector<t::Shape> order;
    for (const std::int64_t p : got.positions) {
        if (!g.holds(t::kTop, "logits", p, 1)) {
            continue;
        }
        const t::Shape s = schedule.shape_at(p);
        if (!buckets.contains(s)) {
            order.push_back(s);
        }
        buckets[s].push_back(p);
    }
    REQUIRE_FALSE(order.empty());
    std::string misses;
    for (const t::Shape s : order) {
        const std::vector<std::int64_t>& positions = buckets[s];
        const t::Phase phase = s == t::Shape::Decode ? t::Phase::Decode : t::Phase::Prefill;
        const std::optional<t::CeilingLogits> c = report.logits(t::Mode::PerLayer, phase);
        REQUIRE(c.has_value());
        const t::ChainedBound bound = t::chained_bound(*c);
        std::vector<float> dev, want, dev_top, want_top;
        for (const std::int64_t p : positions) {
            const std::span<const float> r = row_of(got, p);
            const t::HostTensor<float> w = g.rows(t::kTop, "logits", p, 1);
            dev.insert(dev.end(), r.begin(), r.end());
            want.insert(want.end(), w.data.begin(), w.data.end());
            if (std::find(bound.top1_positions.begin(), bound.top1_positions.end(), p) != bound.top1_positions.end()) {
                dev_top.insert(dev_top.end(), r.begin(), r.end());
                want_top.insert(want_top.end(), w.data.begin(), w.data.end());
            }
        }
        const std::vector<double> kl = m::kl_full_vocab(want, dev, t::kVocab);
        const double mean_kl = std::accumulate(kl.begin(), kl.end(), 0.0) / static_cast<double>(kl.size());
        const std::string what = report.set() + " top logits " +
                                 (s == t::Shape::Chunk     ? "Chunk"
                                  : s == t::Shape::Rows32  ? "Rows32"
                                  : s == t::Shape::Score16 ? "Score16"
                                                           : "Decode") +
                                 " (" + std::to_string(positions.size()) + " rows)";
        std::vector<std::string> lines;
        std::vector<bool> missed;
        lines.push_back(number_line(what + " mean KL", mean_kl, c->mean_kl, bound.mean_kl));
        missed.push_back(!(mean_kl <= bound.mean_kl));
        if (!dev_top.empty()) {
            const double dis = 1 - m::top1_agreement(want_top, dev_top, t::kVocab);
            lines.push_back(number_line(
                what + " top-1 disagreement on " + std::to_string(dev_top.size() / vocab) + " confident rows",
                dis,
                1 - c->confident_top1,
                bound.top1_disagreement));
            missed.push_back(!(dis <= bound.top1_disagreement));
        }
        const m::Metrics rel = m::compare(dev, want);
        lines.push_back(t::report_line(what, rel, std::nullopt, t::kPointFloor));
        missed.push_back(!(rel.rel_l2 <= t::kPointFloor) || !rel.nonfinite_equal);
        for (std::size_t i = 0; i < lines.size(); ++i) {
            const std::string line = lines[i] + (missed[i] ? "  MISS" : "");
            MESSAGE(line);
            if (missed[i]) {
                misses += "\n  " + lines[i];
            }
        }
    }
    if (!misses.empty()) {
        FAIL("logits bounds missed (no bound is loosened; QWEN-GOLDEN owns them):" << misses);
    }
    if (reads == nullptr) {
        return;
    }
    for (const auto& [p, row] : reads->kept) {
        CAPTURE(p);
        CHECK(bitwise_equal(row, row_of(got, p)));
    }
    for (const auto& [p, id] : reads->sampled) {
        CAPTURE(p);
        CHECK(id == m::argmax(row_of(got, p)));
    }
}

// The final mix and head over a run's schedules (golden out of 39, final.x overridden), final.x compared and the
// logits checked.
void head_case(t::Fixture& f, const std::string& set, const std::vector<t::Schedule>& schedules) {
    t::Driver d(f, set, t::kTop);
    d.golden_overrides = {{"final.x", t::kTop}};
    for (const t::Schedule& s : schedules) {
        HeadReads reads;
        const auto got = d.run(s, {"final.x"}, [&](t::StepContext& c) { final_and_head(c, &reads); }, {"logits"});
        REQUIRE(reads.sampled.size() == s.steps(t::kChunkR).size());
        check_logits(d, s, got.at("logits"), &reads);
    }
}

// The Engram term's stand-in: golden engram.out of its layer added into the streams.
class GoldenEngram final : public q::EngramStage {
public:
    GoldenEngram(t::Driver& d, int R) :
        d_(d),
        out_(ttnn::zeros(
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), t::kHc * t::kDim}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::TILE,
            std::ref(ttiom::test::dense::device()),
            tt::tt_metal::MemoryConfig{})) {}
    void run(int layer, const ttnn::Tensor&) override {
        const t::StepContext& c = d_.current();
        c.write(out_, c.golden_at(layer, "engram.out"));
        ttnn::Tensor& streams = c.program.buffers().streams;
        ttnn::add(streams, out_, std::nullopt, std::nullopt, streams);
    }

private:
    t::Driver& d_;
    ttnn::Tensor out_;
};

// An Engram hook whose rows are any tensor of the shape: GoldenEngram does not read them.
class AnyRows final : public dense::EngramHook {
public:
    explicit AnyRows(t::Driver& d) : d_(d) {}
    void upload(const dense::Step&, int) override {}
    const ttnn::Tensor& rows(int, int R) override { return d_.program(R).e0(); }

private:
    t::Driver& d_;
};

// A driver at `layer` whose programs at R 32 and 512 have every sibling slot a stand-in, the Engram slot
// GoldenEngram, and SegmentHooks with an Engram hook.
struct Chain {
    t::Driver d;
    AnyRows engram{d};
    std::map<int, std::unique_ptr<dense::SegmentHooks>> hooks;

    Chain(t::Fixture& f, const std::string& set, int layer) : d(f, set, layer) {
        for (const int R : {t::kDecodeR, t::kChunkR}) {
            t::stand_ins(d, R);
            q::testing::set_slot(d.program(R), "engram", std::make_unique<GoldenEngram>(d, R));
            hooks[R] = std::make_unique<dense::SegmentHooks>(
                d.test_hooks(), &engram, d.env(R), d.program(R), f.engram_layers());
        }
    }
    dense::SegmentHooks& at(const t::StepContext& c) { return *hooks.at(c.program.env().R); }
};

}  // namespace

TEST_CASE("final mix and head: s1, both schedules") { head_case(fast(), "s1", fast_run("s1").schedules); }

TEST_CASE("final mix and head: l1 from 2,048") { head_case(fast(), "l1", fast_run("l1").schedules); }

TEST_CASE("head: logits() of marked rows") {
    t::Driver d(fast(), "s1", t::kTop);
    d.golden_overrides = {{"final.x", t::kTop}};
    const std::span<const std::int32_t> ids(d.golden().tokens());
    std::vector<std::uint8_t> marked(16, 0);
    marked[0] = marked[5] = marked[15] = 1;
    const dense::Step step{
        .mode = dense::Mode::Score,
        .tokens = ids.subspan(64, 16),
        .start_pos = 64,
        .logits = dense::Logits::All,
        .logit_rows = marked};
    std::vector<float> kept;
    const auto got = d.run_step(step, t::kDecodeR, {"logits"}, [&](t::StepContext& c) {
        final_and_head(c, nullptr);
        const std::span<const float> l = c.program.head().logits(c.step);
        kept.assign(l.begin(), l.end());
    });
    const t::Captured& logits = got.at("logits");
    REQUIRE(logits.positions.size() == 16);
    const auto vocab = static_cast<std::size_t>(t::kVocab);
    REQUIRE(kept.size() == 3 * vocab);
    const std::vector<std::int64_t> rows{0, 5, 15};
    for (std::size_t i = 0; i < rows.size(); ++i) {
        CAPTURE(rows[i]);
        CHECK(bitwise_equal(std::span<const float>(kept).subspan(i * vocab, vocab), row_of(logits, 64 + rows[i])));
    }
}

TEST_CASE("head: records greedy ids match host argmax on every valid row; overridden logits reach unbounded reads") {
    // A 2-row step at R 32: head_topk writes records for both valid rows in one fused op (no intermediate logits
    // before records), so greedy ids from records match host argmax of the real logits on every row, and overriding
    // point "logits" reaches logits() / unbounded sampling with no stale fill across iterations.
    t::Driver d(fast(), "s1", t::kTop);
    const auto vocab = static_cast<std::size_t>(t::kVocab);
    const std::span<const std::int32_t> ids(d.golden().tokens());
    const dense::Sampling greedy{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0};
    const std::vector<std::uint64_t> all_ones((vocab + 63) / 64, ~std::uint64_t{0});
    {
        const dense::Step step{
            .mode = dense::Mode::Prefill, .tokens = ids.subspan(64, 2), .start_pos = 64, .logits = dense::Logits::All};
        d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
            final_and_head(c, nullptr);
            const std::span<const float> all = c.program.head().logits(c.step);
            REQUIRE(all.size() == 2 * vocab);
            const auto host_argmax = [&](int row) {
                const auto r = all.subspan(static_cast<std::size_t>(row) * vocab, vocab);
                return static_cast<std::int32_t>(std::max_element(r.begin(), r.end()) - r.begin());
            };
            const std::int32_t want0 = host_argmax(0);
            const std::int32_t want1 = host_argmax(1);
            const std::vector<std::vector<dense::RowSample>> lists{
                {{.row = 1, .sampling = greedy, .index = 65}},
                {{.row = 0, .sampling = greedy, .index = 64}, {.row = 1, .sampling = greedy, .index = 65}},
                {{.row = 0, .sampling = greedy, .index = 64, .allowed = all_ones}}};
            std::vector<std::vector<std::int32_t>> got;
            for (const std::vector<dense::RowSample>& entries : lists) {
                const dense::SampleReads reads = dense::plan_sample_reads(entries, c.rows, c.program.head_row(), false);
                std::vector<std::int32_t> out(entries.size(), -1);
                c.program.head().sample(entries, reads, out);
                got.push_back(out);
            }
            CHECK(got == std::vector<std::vector<std::int32_t>>{{want1}, {want0, want1}, {want0}});
        });
    }
    struct Tie {
        std::int32_t low, high, decoy;
    };
    const dense::Sampling unbounded{.temperature = 0.01f, .top_p = 1.0f, .top_k = 0, .seed = 0};
    for (const Tie tie : {Tie{3, t::kVocab - 1, 500}, Tie{70'000, 70'001, 600}}) {
        CAPTURE(tie.low);
        std::vector<float> logits(2 * vocab, -10.0f);
        logits[static_cast<std::size_t>(tie.decoy)] = 20.0f;
        logits[vocab + static_cast<std::size_t>(tie.low)] = logits[vocab + static_cast<std::size_t>(tie.high)] = 10.0f;
        d.value_overrides = {{"logits", t::kTop, [&](const dense::Step&) { return logits; }}};
        const dense::Step step{
            .mode = dense::Mode::Prefill, .tokens = ids.subspan(64, 2), .start_pos = 64, .logits = dense::Logits::None};
        std::int32_t got_decoy = -1;
        d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
            final_and_head(c, nullptr);
            const std::vector<dense::RowSample> entries{{.row = 0, .sampling = unbounded, .index = 64}};
            const dense::SampleReads reads = dense::plan_sample_reads(entries, c.rows, c.program.head_row(), false);
            c.program.head().sample(entries, reads, std::span(&got_decoy, 1));
        });
        CHECK(got_decoy == tie.decoy);
    }
}

TEST_CASE("head: H_ids skips logits write; H_logits avoids eager pass; second run allocates nothing") {
    t::Driver d(fast(), "s1", t::kTop);
    q::Program& p = d.program(t::kDecodeR);
    dense::ShapeEnv& env = d.env(t::kDecodeR);
    const std::span<const std::int32_t> ids(d.golden().tokens());
    const dense::Step step{
        .mode = dense::Mode::Decode, .tokens = ids.subspan(64, 1), .start_pos = 64, .logits = dense::Logits::None};
    p.tables(std::span(&step, 1));
    p.write_tables(0);
    env.rows = 1;
    env.points = nullptr;
    ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.timed = false});
    env.breakdown = &bd;

    const dense::Sampling greedy{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0};
    const dense::Sampling bounded{.temperature = 0.7f, .top_p = 0.95f, .top_k = 20, .seed = 7};
    const dense::Sampling unbounded{.temperature = 0.7f, .top_p = 0.95f, .top_k = 0, .seed = 7};
    const std::vector<dense::RowSample> g_ent{{.row = 0, .sampling = greedy, .index = 64}};
    const std::vector<dense::RowSample> b_ent{{.row = 0, .sampling = bounded, .index = 64}};
    const std::vector<dense::RowSample> u_ent{{.row = 0, .sampling = unbounded, .index = 64}};
    const dense::SampleReads g_reads = dense::plan_sample_reads(g_ent, 1, 0, false);
    const dense::SampleReads b_reads = dense::plan_sample_reads(b_ent, 1, 0, false);
    const dense::SampleReads u_reads = dense::plan_sample_reads(u_ent, 1, 0, false);
    std::int32_t id = -1;

    // 1. H_ids: greedy + bounded sample do zero eager logits passes and allocate nothing on a second run.
    const auto run_h_ids = [&] {
        env.variant = 0;
        env.h_logits = false;
        ++env.step;
        p.head().run(q::kTopLayer);
        p.head().sample(g_ent, g_reads, std::span(&id, 1));
        p.head().sample(b_ent, b_reads, std::span(&id, 1));
    };
    run_h_ids();
    CHECK(bd.totals().head_logits_passes == 0);
    CHECK(bd.totals().head_bounded_rows == 1);
    ttiom::test::dense::expect_no_allocation(ttiom::test::dense::device(), run_h_ids);
    CHECK(bd.totals().head_logits_passes == 0);

    // 2. H_ids followed by unbounded sample triggers exactly 1 eager logits pass and counts no_hint.
    env.variant = 0;
    env.h_logits = false;
    ++env.step;
    p.head().run(q::kTopLayer);
    const auto before_fb = bd.totals();
    p.head().sample(u_ent, u_reads, std::span(&id, 1));
    const auto d_fb = bd.totals() - before_fb;
    CHECK(d_fb.head_logits_passes == 1);
    CHECK(d_fb.head_fallback_rows[static_cast<std::size_t>(ttiom::perf::HeadFallback::no_hint)] == 1);

    // 3. H_logits followed by unbounded sample runs 0 eager logits passes and allocates nothing on a second run.
    const auto run_h_logits = [&] {
        env.variant = 1;
        env.h_logits = true;
        ++env.step;
        p.head().run(q::kTopLayer);
        p.head().sample(u_ent, u_reads, std::span(&id, 1));
    };
    const auto before_hl = bd.totals();
    run_h_logits();
    const auto d_hl = bd.totals() - before_hl;
    CHECK(d_hl.head_logits_passes == 0);
    CHECK(d_hl.head_fallback_rows[static_cast<std::size_t>(ttiom::perf::HeadFallback::no_hint)] == 0);
    ttiom::test::dense::expect_no_allocation(ttiom::test::dense::device(), run_h_logits);
    env.breakdown = nullptr;
    env.variant = 0;
    env.h_logits = false;
}

TEST_CASE("head: 1-row decode and 4-row Verify Window bounded grid equals eager logits pass and ttnn::argmax") {
    t::Driver d(fast(), "s1", t::kTop);
    const auto vocab = static_cast<std::size_t>(t::kVocab);
    const std::size_t mask_words = (vocab + 63) / 64;
    const std::span<const std::int32_t> ids(d.golden().tokens());

    // Build masks: none, 1 id, 50 ids, 90% of ids.
    std::vector<std::uint64_t> mask_90(mask_words, 0);
    for (std::size_t i = 0; i < vocab; ++i) {
        if ((i % 10) != 0) {
            mask_90[i / 64] |= std::uint64_t{1} << (i % 64);
        }
    }

    constexpr std::array<float, 2> kTemps{0.0f, 0.7f};
    constexpr std::array<std::int32_t, 3> kTopKs{1, 20, 64};
    constexpr std::array<float, 3> kTopPs{1.0f, 0.95f, 0.8f};
    constexpr std::array<float, 5> kPens{-2.0f, -0.5f, 0.5f, 1.5f, 2.0f};

    for (const int n_rows : {1, 4}) {
        CAPTURE(n_rows);
        const dense::Step step{
            .mode = n_rows == 1 ? dense::Mode::Decode : dense::Mode::Score,
            .tokens = ids.subspan(64, static_cast<std::size_t>(n_rows)),
            .start_pos = 64,
            .logits = dense::Logits::All};
        d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
            q::Program& p = c.program;
            dense::ShapeEnv& env = d.env(t::kDecodeR);
            c.write(p.buffers().streams, c.golden_at(39, "out"));
            env.points = nullptr;
            env.variant = 0;
            env.h_logits = false;
            p.slots().final_mix->run(q::kTopLayer);
            p.head().run(q::kTopLayer);

            // 1. Greedy ids of all valid rows via H_ids records.
            std::vector<dense::RowSample> greedy_entries;
            for (int r = 0; r < n_rows; ++r) {
                greedy_entries.push_back({.row = r, .sampling = {.temperature = 0.0f}, .index = 64 + r});
            }
            const dense::SampleReads g_reads = dense::plan_sample_reads(greedy_entries, n_rows, n_rows - 1, false);
            std::vector<std::int32_t> greedy_ids(static_cast<std::size_t>(n_rows), -1);
            p.head().sample(greedy_entries, g_reads, greedy_ids);

            // 2. Force eager logits pass and verify greedy ids equal ttnn::argmax over eager pass's logits.
            const std::span<const float> eager_span = p.head().logits(step);
            REQUIRE(eager_span.size() == static_cast<std::size_t>(n_rows) * vocab);
            std::vector<float> eager_logits(eager_span.begin(), eager_span.end());
            ttnn::Tensor eager_dev = ttnn::Tensor::from_vector(
                eager_logits,
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1, 1, static_cast<std::uint32_t>(n_rows), static_cast<std::uint32_t>(vocab)}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::FLOAT32,
                        tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                        tt::tt_metal::MemoryConfig{})),
                &ttiom::test::dense::device());
            ttnn::Tensor am_dev = ttnn::argmax(eager_dev, -1, true);
            const std::vector<std::uint32_t> am_host = am_dev.to_vector<std::uint32_t>();
            REQUIRE(am_host.size() == static_cast<std::size_t>(n_rows));
            for (int r = 0; r < n_rows; ++r) {
                CHECK(
                    greedy_ids[static_cast<std::size_t>(r)] ==
                    static_cast<std::int32_t>(am_host[static_cast<std::size_t>(r)]));
            }

            // 3. Re-run H_ids and check the full sampling grid (temp, top_k, top_p, masks, penalties) matches
            // eager_logits.
            ++env.step;
            p.head().run(q::kTopLayer);
            std::vector<std::uint64_t> mask_1(mask_words, 0);
            mask_1[static_cast<std::size_t>(greedy_ids[0]) / 64] |= std::uint64_t{1}
                                                                    << (static_cast<std::size_t>(greedy_ids[0]) % 64);
            std::vector<std::uint64_t> mask_50(mask_words, 0);
            for (int j = 0; j < 50; ++j) {
                const std::size_t id =
                    (static_cast<std::size_t>(greedy_ids[0]) + static_cast<std::size_t>(j) * 7) % vocab;
                mask_50[id / 64] |= std::uint64_t{1} << (id % 64);
            }
            const std::array<std::span<const std::uint64_t>, 4> masks{{{}, mask_1, mask_50, mask_90}};
            std::vector<dense::TokenCount> counts;
            for (int r = 0; r < n_rows; ++r) {
                counts.push_back({greedy_ids[static_cast<std::size_t>(r)], 2});
            }
            std::sort(counts.begin(), counts.end(), [](const auto& a, const auto& b) { return a.id < b.id; });
            counts.erase(
                std::unique(counts.begin(), counts.end(), [](const auto& a, const auto& b) { return a.id == b.id; }),
                counts.end());

            int grid_idx = 0;
            for (const float temp : kTemps) {
                for (const std::int32_t top_k : kTopKs) {
                    for (const float top_p : kTopPs) {
                        const dense::Sampling samp{
                            .temperature = temp,
                            .top_p = top_p,
                            .top_k = temp == 0.0f ? 0 : top_k,
                            .seed = static_cast<std::uint64_t>(100 + grid_idx)};
                        const auto mask = masks[static_cast<std::size_t>(grid_idx) % masks.size()];
                        const float pres =
                            (grid_idx % 3 == 0) ? 0.0f : kPens[static_cast<std::size_t>(grid_idx) % kPens.size()];
                        const float freq =
                            (grid_idx % 4 == 0) ? 0.0f : kPens[(static_cast<std::size_t>(grid_idx) / 2) % kPens.size()];
                        const dense::Penalties pen{
                            .presence = pres,
                            .frequency = freq,
                            .counts = (pres != 0.0f || freq != 0.0f) ? std::span<const dense::TokenCount>(counts)
                                                                     : std::span<const dense::TokenCount>{}};
                        std::vector<dense::RowSample> entries;
                        for (int r = 0; r < n_rows; ++r) {
                            entries.push_back(
                                {.row = r,
                                 .sampling = samp,
                                 .index = 64 + grid_idx + r,
                                 .allowed = mask,
                                 .penalties = pen});
                        }
                        const dense::SampleReads reads = dense::plan_sample_reads(entries, n_rows, n_rows - 1, false);
                        std::vector<std::int32_t> got(static_cast<std::size_t>(n_rows), -1);
                        p.head().sample(entries, reads, got);
                        for (int r = 0; r < n_rows; ++r) {
                            const auto row = std::span<const float>(eager_logits)
                                                 .subspan(static_cast<std::size_t>(r) * vocab, vocab);
                            const std::int32_t want = dense::sample_logits(row, samp, 64 + grid_idx + r, mask, pen);
                            CHECK(got[static_cast<std::size_t>(r)] == want);
                        }
                        ++grid_idx;
                    }
                }
            }
        });
    }
}

TEST_CASE("final mix and head: a second run allocates nothing (R 32 and 512), nor the fill outside H") {
    t::Driver d(fast(), "s1", t::kTop);
    for (const int R : {t::kDecodeR, t::kChunkR}) {
        CAPTURE(R);
        q::Program& p = d.program(R);
        d.env(R).points = nullptr;
        for (const std::function<void()>& run : std::vector<std::function<void()>>{
                 [&] { p.slots().final_mix->run(q::kTopLayer); }, [&] { p.head().run(q::kTopLayer); }}) {
            run();
            ttiom::test::dense::expect_no_allocation(ttiom::test::dense::device(), run);
        }
    }
    // R 32: the fill of logits_rm outside H, by logits() of every row, then the rows argmax of a 2-entry sample.
    q::Program& p = d.program(t::kDecodeR);
    dense::ShapeEnv& env = d.env(t::kDecodeR);
    const std::span<const std::int32_t> ids(d.golden().tokens());
    const dense::Step all{
        .mode = dense::Mode::Score, .tokens = ids.subspan(64, 32), .start_pos = 64, .logits = dense::Logits::All};
    const dense::Sampling greedy{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0};
    const std::vector<dense::RowSample> entries{
        {.row = 0, .sampling = greedy, .index = 64}, {.row = 31, .sampling = greedy, .index = 95}};
    const dense::SampleReads reads = dense::plan_sample_reads(entries, 32, 31, false);
    REQUIRE(reads.ids_from == dense::SampleReads::From::records);
    std::vector<std::int32_t> out(entries.size());
    env.rows = 32;
    const std::function<void()> read = [&] {
        p.head().run(q::kTopLayer);
        ++env.step;
        CHECK(p.head().logits(all).size() == 32 * static_cast<std::size_t>(t::kVocab));
        p.head().sample(entries, reads, out);
    };
    read();
    ttiom::test::dense::expect_no_allocation(ttiom::test::dense::device(), read);
}

TEST_CASE("head § 6C shortlist + exact FP32 CPU rescore (bfp8 and bfp4) model smoke test") {
    // Standalone final_mix (without gr_write_ffn(39)) needs points != nullptr so FusedGrRead runs hc_norm on streams.
    struct NormPointSink final : dense::PointSink {
        void step_begin(const dense::Step&) override {}
        bool runs_layer(int) const override { return true; }
        void at_point(std::string_view, int, ttnn::Tensor&, int, const dense::PointMap*) override {}
        void step_end() override {}
    } norm_sink;

    t::Driver d(fast(), "s1", t::kTop);
    const auto vocab = static_cast<std::size_t>(t::kVocab);
    const std::span<const std::int32_t> ids(d.golden().tokens());

    // Reference exact BF16 greedy ids for 1-row decode and 4-row Verify Window on golden layer-39 output.
    std::map<int, std::vector<std::int32_t>> ref_greedy;
    for (const int n_rows : {1, 4}) {
        const dense::Step step{
            .mode = n_rows == 1 ? dense::Mode::Decode : dense::Mode::Score,
            .tokens = ids.subspan(64, static_cast<std::size_t>(n_rows)),
            .start_pos = 64,
            .logits = dense::Logits::None};
        d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
            dense::ShapeEnv& env = d.env(t::kDecodeR);
            c.write(c.program.buffers().streams, c.golden_at(39, "out"));
            env.variant = 0;
            env.h_logits = false;
            env.points = &norm_sink;
            c.program.slots().final_mix->run(q::kTopLayer);
            env.points = nullptr;
            c.program.head().run(q::kTopLayer);
            std::vector<dense::RowSample> entries;
            for (int r = 0; r < n_rows; ++r) {
                entries.push_back({.row = r, .sampling = {.temperature = 0.0f}, .index = 64 + r});
            }
            const dense::SampleReads reads = dense::plan_sample_reads(entries, n_rows, n_rows - 1, false);
            std::vector<std::int32_t> out(static_cast<std::size_t>(n_rows), -1);
            c.program.head().sample(entries, reads, out);
            ref_greedy[n_rows] = std::move(out);
        });
    }

    for (const char* mode : {"bfp8", "bfp4"}) {
        CAPTURE(mode);
        dense::Config cfg;
        cfg.context_length = 4'096;
        cfg.chunk_tokens = 2048;
        cfg.sessions = 1;
        cfg.gr_fused = true;
        cfg.head_shortlist_rescore = mode;
        q::Recipe recipe(
            fast().gguf(),
            cfg,
            q::Precision{},
            q::RecipeOptions{.layers = std::vector<int>{}, .top = true, .allocate_state = false});
        dense::MemoryReport report;
        const dense::Context ctx{.device = ttiom::test::dense::device(), .gguf = &fast().gguf()};
        recipe.load(ctx, report);
        REQUIRE(recipe.host_head_bf16().size() == vocab * static_cast<std::size_t>(recipe.args().hidden_size));
        CHECK(report.weights > 0);

        // Coexistence regression test (run once on bfp8; L1 layout is independent of bfp8 vs bfp4): R = 32 decode
        // Program holds FusedGrScratch L1 buffers while R = 2048 chunk Program runs head_only()
        // (ds::Linear::run_sharded), as in Runtime::capture() under qwen4.gr.fused=true.
        dense::ShapeEnv env{.device = ttiom::test::dense::device(), .R = t::kDecodeR, .config = cfg};
        auto prog = recipe.program(env);
        prog->head().warm();
        if (std::string_view(mode) == "bfp8") {
            dense::ShapeEnv chunk_env{.device = ttiom::test::dense::device(), .R = cfg.chunk_tokens, .config = cfg};
            auto chunk_prog = recipe.program(chunk_env);
            const dense::Step chunk_step{
                .mode = dense::Mode::Score,
                .tokens = ids.subspan(0, 64),
                .start_pos = 0,
                .logits = dense::Logits::Last};
            chunk_prog->tables(std::span(&chunk_step, 1));
            chunk_prog->write_tables(0);
            chunk_env.rows = 64;
            ++chunk_env.step;
            chunk_prog->head_only();
            const std::span<const float> chunk_logits = chunk_prog->head().logits(chunk_step);
            CHECK(chunk_logits.size() == vocab);
        }

        for (const int n_rows : {1, 4}) {
            CAPTURE(n_rows);
            const dense::Step step{
                .mode = n_rows == 1 ? dense::Mode::Decode : dense::Mode::Score,
                .tokens = ids.subspan(64, static_cast<std::size_t>(n_rows)),
                .start_pos = 64,
                .logits = dense::Logits::None};
            prog->tables(std::span(&step, 1));
            prog->write_tables(0);
            env.rows = n_rows;
            env.variant = 0;
            env.h_logits = false;
            ++env.step;
            // Write golden layer-39 output into streams via the driver's helper on the same device.
            d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
                c.write(prog->buffers().streams, c.golden_at(39, "out"));
            });
            ttiom::perf::Breakdown bd;
            env.breakdown = &bd;
            env.points = &norm_sink;
            prog->slots().final_mix->run(q::kTopLayer);
            env.points = nullptr;
            prog->head().run(q::kTopLayer);

            // Greedy: shortlist + exact FP32 CPU rescore matches exact BF16 greedy ids.
            std::vector<dense::RowSample> greedy_entries;
            for (int r = 0; r < n_rows; ++r) {
                greedy_entries.push_back({.row = r, .sampling = {.temperature = 0.0f}, .index = 64 + r});
            }
            const dense::SampleReads g_reads = dense::plan_sample_reads(greedy_entries, n_rows, n_rows - 1, false);
            std::vector<std::int32_t> got_greedy(static_cast<std::size_t>(n_rows), -1);
            prog->head().sample(greedy_entries, g_reads, got_greedy);
            CHECK(got_greedy == ref_greedy.at(n_rows));

            // Sampled (top_k = 20): bounded path succeeds with 0 eager logits passes.
            std::vector<dense::RowSample> samp_entries;
            for (int r = 0; r < n_rows; ++r) {
                samp_entries.push_back(
                    {.row = r,
                     .sampling = {.temperature = 0.7f, .top_p = 0.95f, .top_k = 20, .seed = 42},
                     .index = 64 + r});
            }
            const dense::SampleReads s_reads = dense::plan_sample_reads(samp_entries, n_rows, n_rows - 1, false);
            std::vector<std::int32_t> got_samp(static_cast<std::size_t>(n_rows), -1);
            prog->head().sample(samp_entries, s_reads, got_samp);
            for (int r = 0; r < n_rows; ++r) {
                CHECK(got_samp[static_cast<std::size_t>(r)] >= 0);
                CHECK(static_cast<std::size_t>(got_samp[static_cast<std::size_t>(r)]) < vocab);
            }
            CHECK(bd.totals().head_bounded_rows >= static_cast<std::uint64_t>(n_rows));
            CHECK(bd.totals().head_logits_passes == 0);
            env.breakdown = nullptr;
        }
    }
}

TEST_CASE("segments A_1–B_3 chained with stand-ins") {
    for (const int layer : {1, 2, 3}) {
        CAPTURE(layer);
        Chain chain(fast(), "s1", layer);
        chain.d.golden_overrides = {{"in", 1}};
        std::vector<std::string> points = fast().recipe().gr_fused() ? kBoundaryPoints : kGrPoints;
        if (layer == 3) {
            std::erase(points, "out");  // emitted in segment A_4
        }
        for (const t::Schedule& s : fast_run("s1").schedules) {
            chain.d.run(s, points, [&](t::StepContext& c) {
                dense::SegmentHooks& h = chain.at(c);
                for (int l = 1; l <= 3; ++l) {
                    c.program.segment_a(l, h);
                    c.program.segment_b(l, h);
                }
            });
        }
    }
}

TEST_CASE("segments A_39, B_39 and H chained with stand-ins") {
    for (const int layer : {39, t::kTop}) {
        CAPTURE(layer);
        Chain chain(fast(), "s1", layer);
        chain.d.golden_overrides = {{"in", 39}};
        const std::vector<std::string>& layer_points = fast().recipe().gr_fused() ? kBoundaryPoints : kGrPoints;
        const std::vector<std::string> points = layer == 39 ? layer_points : std::vector<std::string>{"final.x"};
        for (const t::Schedule& s : fast_run("s1").schedules) {
            const auto got = chain.d.run(
                s,
                points,
                [&](t::StepContext& c) {
                    dense::SegmentHooks& h = chain.at(c);
                    c.program.segment_a(39, h);
                    c.program.segment_b(39, h);
                    c.program.segment_h(h);
                },
                layer == t::kTop ? std::vector<std::string>{"logits"} : std::vector<std::string>{});
            if (layer == t::kTop) {
                check_logits(chain.d, s, got.at("logits"), nullptr);
            }
        }
    }
}

// qwen4-full's one per-layer run of `set` at every layer: s1's (both schedules), l1's from 2,496 (the logits are held
// from there).
t::Run every_layer_run(const std::string& set) {
    std::vector<t::Run> found;
    for (const t::Run& r : t::gr::full_per_layer_runs()) {
        if (r.set == set && static_cast<int>(r.layers.size()) == t::kLayers) {
            found.push_back(r);
        }
    }
    REQUIRE(found.size() == 1);
    return found.front();
}

void head_full(bool hc) {
    t::Fixture& f = t::gr::full(hc);
    for (const std::string set : {"s1", "l1"}) {
        CAPTURE(set);
        const t::Run run = every_layer_run(set);
        head_case(f, run.set, run.schedules);
    }
}

TEST_CASE(
    "head: Q8Code chunks, H_ids/H_logits/ensure_logits, ties, vocab tail, Chunk Step, Drafter, trace and fallback") {
    namespace trace = ttnn::operations::trace;
    using m::device;
    const ttiom::GgufSet& dummy_set = fast().gguf();
    static constexpr std::uint32_t K = 2048U;
    static constexpr std::uint32_t banks = 8U;
    static constexpr std::uint32_t chunks = 7U;
    static constexpr std::uint32_t chunk_tiles = 16U;  // 512 cols per chunk, 3584 padded total
    static constexpr std::uint32_t chunk_n = chunk_tiles * 32U;
    static constexpr std::uint32_t vocab = 3424U;  // partial last chunk (107*32 < 3584, like Qwen4's 248320 < 250880)
    static constexpr std::uint32_t tie_id_a = 17U;
    static constexpr std::uint32_t tie_id_b = chunk_n + 17U;  // identical row in chunk 1

    const std::uint32_t kt = K / 32U;
    std::vector<std::byte> raw_head(std::size_t{vocab} * kt * ttiom::ops::kQ8BlockBytes, std::byte{0});
    for (std::uint32_t v = 0; v < vocab; ++v) {
        const std::uint32_t c = v / chunk_n;
        const float chunk_scale = 0.00390625f * (1.0f + 0.35f * static_cast<float>(c));
        for (std::uint32_t b = 0; b < kt; ++b) {
            const std::size_t idx = std::size_t{v} * kt + b;
            std::byte* blk = raw_head.data() + idx * ttiom::ops::kQ8BlockBytes;
            const float d_val = chunk_scale * static_cast<float>(1U + ((v * 5U + b * 3U) % 7U));
            const std::uint16_t d_bits = ttiom::ops::q8_narrow_binary16_rne(d_val);
            blk[0] = static_cast<std::byte>(d_bits & 0xFFU);
            blk[1] = static_cast<std::byte>((d_bits >> 8U) & 0xFFU);
            for (std::uint32_t i = 0; i < 32U; ++i) {
                const int q = static_cast<int>((idx * 11U + i * 7U) % 255U) - 127;
                blk[2U + i] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
            }
        }
    }
    // Craft an exact maximum tie between tie_id_a (chunk 0) and tie_id_b (chunk 1), and a high logit near vocab tail.
    const auto set_strong_row = [&](std::uint32_t row_id, float scale, std::int8_t code) {
        const std::uint16_t d_bits = ttiom::ops::q8_narrow_binary16_rne(scale);
        for (std::uint32_t b = 0; b < kt; ++b) {
            std::byte* blk = raw_head.data() + (std::size_t{row_id} * kt + b) * ttiom::ops::kQ8BlockBytes;
            blk[0] = static_cast<std::byte>(d_bits & 0xFFU);
            blk[1] = static_cast<std::byte>((d_bits >> 8U) & 0xFFU);
            for (std::uint32_t i = 0; i < 32U; ++i) {
                blk[2U + i] = static_cast<std::byte>(static_cast<std::uint8_t>(code));
            }
        }
    };
    set_strong_row(tie_id_a, 0.0625f, 100);
    set_strong_row(tie_id_b, 0.0625f, 100);
    set_strong_row(vocab - 1U, 0.03125f, 90);  // strong valid tail token

    const auto make_head_weights = [&](bool use_q8, ttnn::DataType shortlist_dt = ttnn::DataType::BFLOAT16) {
        const auto table = q::dram_sharded_table(shortlist_dt);
        dense::MatrixRequest req;
        req.internal_name = "lm_head.weight";
        req.family = "lm_head";
        req.rows = K;
        req.cols = vocab;
        req.stage_dtype = shortlist_dt;
        req.layout = dense::LayoutKind::WidthSharded;
        req.stream_eligible = true;
        req.q8_head_shortlist = (shortlist_dt != ttnn::DataType::BFLOAT16);
        req.sources = {{.type = ttiom::gguf::Type::Q8_0, .dims = {K, vocab}}};
        dense::MatrixConstraints c;
        c.dram_banks = banks;
        c.dram_cores = 110;
        const auto* e = dense::ds::entry(table, "lm_head.weight");
        REQUIRE(e != nullptr);
        c.readers = e->readers;
        c.chunks = e->chunks;
        c.out = e->out;
        c.pads = e->pads;
        const dense::DensePolicy pol = dense::parse_dense_policy(false, false, false, use_q8, "", "");

        dense::GgufTensorSpec s;
        s.internal_name = "lm_head.weight";
        s.layer = -1;
        s.rows = K;
        s.cols = vocab;
        s.plan = dense::resolve_matrix_plan(req, pol, c);

        const auto dequant_chunk_bf16 = [&raw_head, kt](std::uint32_t first_col, std::uint32_t padded_cols) {
            std::vector<std::byte> bf(std::size_t{padded_cols} * K * 2U, std::byte{0});
            const std::uint32_t valid = first_col < vocab ? std::min(vocab - first_col, padded_cols) : 0U;
            for (std::uint32_t col = 0; col < valid; ++col) {
                for (std::uint32_t b = 0; b < kt; ++b) {
                    const std::byte* blk =
                        raw_head.data() + (std::size_t{first_col + col} * kt + b) * ttiom::ops::kQ8BlockBytes;
                    const std::uint16_t d_bits =
                        static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(blk[0])) |
                        (static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(blk[1])) << 8U);
                    const float d = ttiom::ops::q8_widen_binary16(d_bits);
                    for (std::uint32_t i = 0; i < 32U; ++i) {
                        const int q = static_cast<std::int8_t>(std::to_integer<std::uint8_t>(blk[2U + i]));
                        const bfloat16 val(d * static_cast<float>(q));
                        const std::uint16_t h = std::bit_cast<std::uint16_t>(val);
                        std::memcpy(bf.data() + ((std::size_t{col} * K + b * 32U + i) * 2U), &h, 2U);
                    }
                }
            }
            return bf;
        };

        auto legacy_prod = [dequant_chunk_bf16, shortlist_dt](
                               const ttiom::GgufSet&,
                               std::uint32_t first_col,
                               std::uint32_t padded_cols,
                               std::vector<std::byte>& out) {
            const std::vector<std::byte> bf = dequant_chunk_bf16(first_col, padded_cols);
            if (shortlist_dt == ttnn::DataType::BFLOAT8_B) {
                std::vector<std::byte> bf16_tiles;
                dense::tilize_kn_bf16(bf, K, padded_cols, padded_cols, bf16_tiles);
                const std::size_t n_tiles = bf16_tiles.size() / dense::kBf16TileBytes;
                out.resize(n_tiles * 1088U);
                std::array<float, 1024> tile_f32{};
                for (std::size_t ti = 0; ti < n_tiles; ++ti) {
                    const std::byte* src = bf16_tiles.data() + ti * dense::kBf16TileBytes;
                    for (std::size_t i = 0; i < 1024U; ++i) {
                        std::uint16_t bits = 0;
                        std::memcpy(&bits, src + i * 2U, 2U);
                        tile_f32[i] = std::bit_cast<float>(std::uint32_t{bits} << 16U);
                    }
                    const std::vector<std::uint32_t> packed =
                        pack_as_bfp8_tiles<float>(ttsl::make_const_span(tile_f32), false, false);
                    std::memcpy(out.data() + ti * 1088U, packed.data(), 1088U);
                }
            } else {
                dense::tilize_kn_bf16(bf, K, padded_cols, padded_cols, out);
            }
        };

        if (s.plan.logical == dense::LogicalFormat::Q8Code) {
            s.dtype = ttnn::DataType::BFLOAT8_B;
            dense::Q8PageSpec q8s;
            q8s.produce = [&raw_head, kt](
                              const ttiom::GgufSet&,
                              std::uint32_t first_col,
                              std::uint32_t padded_cols,
                              std::vector<std::byte>& code,
                              std::vector<std::byte>& scale) -> std::optional<ttiom::ops::Q8CodeError> {
                const auto geom = ttiom::ops::q8_code_geometry(K, padded_cols, banks);
                code.assign(geom.padded_code_bytes, std::byte{0});
                scale.assign(geom.padded_scale_bytes, std::byte{0});
                std::vector<std::byte> chunk_raw(
                    std::size_t{padded_cols} * kt * ttiom::ops::kQ8BlockBytes, std::byte{0});
                const std::uint32_t valid = first_col < vocab ? std::min(vocab - first_col, padded_cols) : 0U;
                if (valid > 0U) {
                    std::memcpy(
                        chunk_raw.data(),
                        raw_head.data() + std::size_t{first_col} * kt * ttiom::ops::kQ8BlockBytes,
                        std::size_t{valid} * kt * ttiom::ops::kQ8BlockBytes);
                }
                return ttiom::ops::pack_q8_0_bank_local(chunk_raw, K, padded_cols, banks, code, scale);
            };
            const std::uint32_t cn = s.plan.layout.chunk_tiles * 32U;
            q8s.code_device_spec = [cn](ttnn::MeshDevice& dev) {
                const auto info = ttiom::ops::dense_stream_device_info(dev);
                const auto plan = ttiom::ops::plan_q8_code_matmul(K, cn, info);
                return tt::tt_metal::TensorSpec(
                    ttnn::Shape({plan.geometry.nt_per_bank * 32U, plan.geometry.banks * plan.geometry.k}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::BFLOAT8_B,
                        tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                        ttiom::ops::q8_code_weight_memory_config(plan, dev)));
            };
            q8s.scale_device_spec = [cn](ttnn::MeshDevice& dev) {
                const auto info = ttiom::ops::dense_stream_device_info(dev);
                const auto plan = ttiom::ops::plan_q8_code_matmul(K, cn, info);
                return tt::tt_metal::TensorSpec(
                    ttnn::Shape({1U, 1U, plan.geometry.nt_per_bank, plan.geometry.banks * plan.geometry.k}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::UINT16,
                        tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                        ttiom::ops::q8_code_scale_memory_config(plan, dev)));
            };
            q8s.fallback_produce_pages = legacy_prod;
            q8s.fallback_plan = dense::resolve_matrix_plan(req, dense::DensePolicy{}, c);
            s.q8 = std::move(q8s);
        } else {
            s.dtype = shortlist_dt;
            s.produce_pages = legacy_prod;
        }
        dense::GgufUploadPlan up;
        up.tensors.push_back(std::move(s));
        up.top.push_back("lm_head.weight");
        return dense::Weights(device(), dummy_set, table, up, std::vector<int>{}, true);
    };

    const dense::Weights w_q8 = make_head_weights(true);
    const dense::Weights w_bf16 = make_head_weights(false);
    const dense::Weights w_shortlist = make_head_weights(true, ttnn::DataType::BFLOAT8_B);
    CHECK(w_q8.plan("lm_head.weight").logical == dense::LogicalFormat::Q8Code);
    CHECK(w_bf16.plan("lm_head.weight").logical == dense::LogicalFormat::Bf16);
    CHECK(w_shortlist.plan("lm_head.weight").logical == dense::LogicalFormat::Bfp8B);

    q::Qwen4Args args;
    args.hidden_size = static_cast<int>(K);
    args.vocab_size = static_cast<int>(vocab);
    q::Precision prec{true, true, true, true};
    const dense::Config dense_cfg;

    // Positive x rows so crafted tie_id_a / tie_id_b (both +100) achieve the exact maximum tie.
    std::vector<bfloat16> x32_bf16(32U * K);
    std::vector<float> x32_f32(32U * K);
    for (std::size_t r = 0; r < 32U; ++r) {
        for (std::size_t k = 0; k < K; ++k) {
            const float v = 0.03125f * static_cast<float>(1U + ((r * 7U + k * 3U) % 9U));
            x32_bf16[r * K + k] = bfloat16(v);
            x32_f32[r * K + k] = static_cast<float>(x32_bf16[r * K + k]);
        }
    }
    const auto ref32 = ttiom::test::q8::reference_matmul(raw_head, K, vocab, x32_f32, 32U);

    // 1. R=32: H_ids, eager ensure_logits() fallback, H_logits parity, ties, vocab tail, rows 1-4 & 16, trace.
    {
        q::RecipeOptions ropts;
        ropts.layers = std::vector<int>{};
        ropts.top = true;
        ropts.drafter = &dummy_set;
        ropts.drafter_head_vocab = 900;  // 2 of 7 chunks = 1024 ids
        q::Buffers bufs(device(), 32);
        q::StepTables tables(device(), 32);
        tables.add("head_rows", {32U});
        tables.chunks(1);
        q::SessionState state;
        dense::ShapeEnv shape_env{.device = device(), .R = 32, .config = dense_cfg};
        q::StageEnv env{
            .device = device(),
            .args = args,
            .weights = w_q8,
            .options = ropts,
            .buffers = bufs,
            .tables = tables,
            .R = 32,
            .precision = prec,
            .shape = shape_env,
            .state = state};
        auto head = q::make_head(env);
        REQUIRE(head->input() != nullptr);
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(x32_bf16, q::spec(ttnn::Shape({1, 1, 32, K}), ttnn::DataType::BFLOAT16)),
            *head->input());

        std::uint64_t step_num = 1;
        for (const int n_rows : {1, 2, 3, 4, 16}) {
            CAPTURE(n_rows);
            auto& hr = tables.host("head_rows", 0);
            std::fill(hr.begin(), hr.end(), ttiom::ops::skip_row);
            for (int r = 0; r < n_rows; ++r) {
                hr[static_cast<std::size_t>(r)] = static_cast<std::uint32_t>(r);
            }
            tables.write(0);
            shape_env.rows = n_rows;

            // H_ids followed by greedy sample() and eager ensure_logits() fallback.
            shape_env.step = step_num++;
            shape_env.variant = 0;
            shape_env.h_logits = false;
            head->run(q::kTopLayer);

            std::vector<dense::RowSample> entries;
            for (int r = 0; r < n_rows; ++r) {
                entries.push_back(
                    {.row = r, .sampling = {.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0}, .index = r});
            }
            const dense::SampleReads reads = dense::plan_sample_reads(entries, n_rows, n_rows - 1, false);
            std::vector<std::int32_t> sampled(static_cast<std::size_t>(n_rows), -1);
            head->sample(entries, reads, sampled);

            // Bounded top-k = 64 sample() and masked greedy (masking both tied maxima so vocab - 1U wins)
            // directly from H_ids records before eager ensure_logits() fallback.
            ttiom::perf::Breakdown bd;
            shape_env.breakdown = &bd;
            const dense::Sampling topk_samp{.temperature = 0.8f, .top_p = 0.95f, .top_k = 64, .seed = 42};
            std::vector<dense::RowSample> topk_entries;
            for (int r = 0; r < n_rows; ++r) {
                topk_entries.push_back({.row = r, .sampling = topk_samp, .index = 100 + r});
            }
            const dense::SampleReads topk_reads = dense::plan_sample_reads(topk_entries, n_rows, n_rows - 1, false);
            std::vector<std::int32_t> sampled_topk(static_cast<std::size_t>(n_rows), -1);
            head->sample(topk_entries, topk_reads, sampled_topk);

            std::vector<std::uint64_t> tail_mask((vocab + 63U) / 64U, ~std::uint64_t{0});
            tail_mask[tie_id_a / 64U] &= ~(std::uint64_t{1} << (tie_id_a % 64U));
            tail_mask[tie_id_b / 64U] &= ~(std::uint64_t{1} << (tie_id_b % 64U));
            const dense::Sampling greedy_samp{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0};
            std::vector<dense::RowSample> tail_entries;
            for (int r = 0; r < n_rows; ++r) {
                tail_entries.push_back({.row = r, .sampling = greedy_samp, .index = 200 + r, .allowed = tail_mask});
            }
            const dense::SampleReads tail_reads = dense::plan_sample_reads(tail_entries, n_rows, n_rows - 1, false);
            std::vector<std::int32_t> sampled_tail(static_cast<std::size_t>(n_rows), -1);
            head->sample(tail_entries, tail_reads, sampled_tail);
            CHECK(bd.totals().head_bounded_rows == static_cast<std::uint64_t>(2 * n_rows));
            CHECK(bd.totals().head_logits_passes == 0U);
            shape_env.breakdown = nullptr;

            std::vector<std::int32_t> toks(static_cast<std::size_t>(n_rows), 1);
            dense::Step st{.mode = dense::Mode::Decode, .tokens = toks, .logits = dense::Logits::All};
            const std::span<const float> fallback_logits = head->logits(st);
            REQUIRE(fallback_logits.size() == static_cast<std::size_t>(n_rows) * vocab);
            const std::vector<float> fb_copy(fallback_logits.begin(), fallback_logits.end());

            // Check FP32 oracle bound and exact tie-breaking (tie_id_a < tie_id_b) + agreement with emitted logits.
            const auto nrows_u = static_cast<std::uint32_t>(n_rows);
            const auto chk = ttiom::test::q8::check_bound(
                fb_copy,
                ttiom::test::q8::Reference{
                    .y = {ref32.y.begin(), ref32.y.begin() + static_cast<std::ptrdiff_t>(nrows_u * vocab)},
                    .abs_bound =
                        {ref32.abs_bound.begin(),
                         ref32.abs_bound.begin() + static_cast<std::ptrdiff_t>(nrows_u * vocab)}},
                nrows_u,
                vocab);
            CHECK(chk.failures == 0U);
            for (int r = 0; r < n_rows; ++r) {
                const auto row_span =
                    std::span<const float>(fb_copy).subspan(static_cast<std::size_t>(r) * vocab, vocab);
                CHECK(row_span[tie_id_a] == row_span[tie_id_b]);
                CHECK(sampled[static_cast<std::size_t>(r)] == static_cast<std::int32_t>(tie_id_a));
                CHECK(sampled[static_cast<std::size_t>(r)] == m::argmax(row_span));
                CHECK(sampled_topk[static_cast<std::size_t>(r)] == dense::sample_logits(row_span, topk_samp, 100 + r));
                CHECK(sampled_tail[static_cast<std::size_t>(r)] == static_cast<std::int32_t>(vocab - 1U));
                CHECK(
                    sampled_tail[static_cast<std::size_t>(r)] ==
                    dense::sample_logits(row_span, greedy_samp, 200 + r, tail_mask));
            }

            // H_logits (variant = 1) must be bitwise identical to eager ensure_logits() fallback.
            shape_env.step = step_num++;
            shape_env.variant = 1;
            shape_env.h_logits = true;
            head->run(q::kTopLayer);
            const std::span<const float> h_logits = head->logits(st);
            CHECK(bitwise_equal(h_logits, fb_copy));
        }

        // Trace capture & replay for H_ids and H_logits (0 buffer allocations, bitwise equal to eager).
        {
            auto& hr = tables.host("head_rows", 0);
            std::fill(hr.begin(), hr.end(), ttiom::ops::skip_row);
            hr[0] = 0U;
            tables.write(0);
            shape_env.rows = 1;
            std::vector<std::int32_t> tok1{1};
            dense::Step st1{.mode = dense::Mode::Decode, .tokens = tok1, .logits = dense::Logits::Last};
            for (const int var : {0, 1}) {
                CAPTURE(var);
                shape_env.variant = var;
                shape_env.h_logits = (var == 1);
                shape_env.step = step_num++;
                head->run(q::kTopLayer);
                const std::vector<float> eager_logits(head->logits(st1).begin(), head->logits(st1).end());

                const ttnn::MeshTraceId tid = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
                head->run(q::kTopLayer);
                trace::end_trace_capture(&device(), tid, ttnn::QueueId(0));

                shape_env.step = step_num++;
                const auto peak =
                    m::graph_peak(device(), [&] { trace::execute_trace(&device(), tid, ttnn::QueueId(0), false); });
                CHECK(peak.buffer_allocations == 0U);
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
                const std::span<const float> replay_logits = head->logits(st1);
                CHECK(bitwise_equal(replay_logits, eager_logits));
                trace::release_trace(&device(), tid);
            }
        }

        // run_drafter with prefix drafter_head_vocab (2 of 7 chunks = 1024 ids).
        {
            CHECK(head->drafter_vocab() == 2U * chunk_n);
            auto& hr = tables.host("head_rows", 0);
            std::fill(hr.begin(), hr.end(), ttiom::ops::skip_row);
            hr[0] = 0U;
            hr[1] = 1U;
            tables.write(0);
            shape_env.rows = 2;
            head->run_drafter(q::kTopLayer, *head->input(), tables.tensor("head_rows"), 2);
            std::array<std::uint32_t, 2> am{};
            head->read_drafter_argmax(am);
            std::vector<float> dlog(head->drafter_vocab());
            for (int r = 0; r < 2; ++r) {
                head->read_drafter_logits(r, dlog);
                CHECK(am[static_cast<std::size_t>(r)] == tie_id_a);
                CHECK(static_cast<std::int32_t>(am[static_cast<std::size_t>(r)]) == m::argmax(dlog));
            }
        }
    }

    // 2. Chunk Step (R = 64) over the same resident Q8 chunks.
    {
        constexpr int chunk_R = 64;
        q::RecipeOptions ropts;
        ropts.layers = std::vector<int>{};
        ropts.top = true;
        q::Buffers bufs64(device(), chunk_R);
        q::StepTables tables64(device(), chunk_R);
        tables64.add("head_row", {static_cast<std::uint32_t>(chunk_R)});
        tables64.chunks(1);
        auto& hrow = tables64.host("head_row", 0);
        std::fill(hrow.begin(), hrow.end(), ttiom::ops::skip_row);
        hrow[chunk_R - 1] = 0U;  // last row of chunk -> row 0 of head_x_
        tables64.write(0);
        q::SessionState state64;
        dense::ShapeEnv shape64{.device = device(), .R = chunk_R, .config = dense_cfg};
        shape64.rows = chunk_R;
        shape64.step = 1;
        q::StageEnv env64{
            .device = device(),
            .args = args,
            .weights = w_q8,
            .options = ropts,
            .buffers = bufs64,
            .tables = tables64,
            .R = chunk_R,
            .precision = prec,
            .shape = shape64,
            .state = state64};
        auto head64 = q::make_head(env64);
        std::vector<bfloat16> x64(static_cast<std::size_t>(chunk_R) * K, bfloat16(0.0f));
        std::copy_n(x32_bf16.begin(), K, x64.begin() + 63U * K);  // row 63 = row 0 of x32
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(x64, q::spec(ttnn::Shape({1, 1, chunk_R, K}), ttnn::DataType::BFLOAT16)),
            bufs64.attn_x);
        head64->run(q::kTopLayer);
        std::vector<std::int32_t> toks64(chunk_R, 1);
        dense::Step st64{.mode = dense::Mode::Prefill, .tokens = toks64, .logits = dense::Logits::Last};
        const std::span<const float> chunk_logits = head64->logits(st64);
        REQUIRE(chunk_logits.size() == vocab);
        const auto chk = ttiom::test::q8::check_bound(
            chunk_logits,
            ttiom::test::q8::Reference{
                .y = {ref32.y.begin(), ref32.y.begin() + static_cast<std::ptrdiff_t>(vocab)},
                .abs_bound = {ref32.abs_bound.begin(), ref32.abs_bound.begin() + static_cast<std::ptrdiff_t>(vocab)}},
            1U,
            vocab);
        CHECK(chk.failures == 0U);
        const std::vector<dense::RowSample> ent{
            {.row = chunk_R - 1, .sampling = {.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0}, .index = 0}};
        const dense::SampleReads sr = dense::plan_sample_reads(ent, chunk_R, chunk_R - 1, true);
        std::int32_t id64 = -1;
        head64->sample(ent, sr, std::span(&id64, 1));
        CHECK(id64 == static_cast<std::int32_t>(tie_id_a));
    }

    // 3. Shortlist BFP8_B head (physical BFLOAT8_B dtype, logical Bfp8B) and BF16 head (dense_q8_codes=false) both run
    //    without mis-dispatching to Q8Code.
    for (const dense::Weights* w_ptr : {&w_bf16, &w_shortlist}) {
        q::RecipeOptions ropts;
        ropts.layers = std::vector<int>{};
        ropts.top = true;
        q::Buffers bufs(device(), 32);
        q::StepTables tables(device(), 32);
        tables.add("head_rows", {32U});
        tables.chunks(1);
        auto& hr = tables.host("head_rows", 0);
        std::fill(hr.begin(), hr.end(), ttiom::ops::skip_row);
        hr[0] = 0U;
        tables.write(0);
        q::SessionState state;
        dense::ShapeEnv shape_env{.device = device(), .R = 32, .config = dense_cfg};
        shape_env.rows = 1;
        shape_env.step = 1;
        q::StageEnv env{
            .device = device(),
            .args = args,
            .weights = *w_ptr,
            .options = ropts,
            .buffers = bufs,
            .tables = tables,
            .R = 32,
            .precision = prec,
            .shape = shape_env,
            .state = state};
        auto head = q::make_head(env);
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(x32_bf16, q::spec(ttnn::Shape({1, 1, 32, K}), ttnn::DataType::BFLOAT16)),
            *head->input());
        head->run(q::kTopLayer);
        std::vector<std::int32_t> tok1{1};
        dense::Step st1{.mode = dense::Mode::Decode, .tokens = tok1, .logits = dense::Logits::Last};
        const std::span<const float> logits = head->logits(st1);
        REQUIRE(logits.size() == vocab);
        CHECK(m::argmax(logits) == static_cast<std::int32_t>(tie_id_a));
    }
}

namespace {

// Shared top-only ordinary Bfp8B (HiFi4) recipe for gr_hc + lm_head, reused across the ordinary Bfp8B head case and
// the dense_lossy ordinary-vs-LoFi case to avoid a second 1 GiB lm_head.weight read/quantize/upload.
struct SharedBfp8Top {
    dense::Config config;
    std::unique_ptr<q::Recipe> recipe;
    dense::MemoryReport report;
};

SharedBfp8Top& shared_bfp8_top() {
    static SharedBfp8Top* p = [] {
        const ttiom::GgufSet& gguf = fast().gguf();
        auto* s = new SharedBfp8Top{};
        s->config.context_length = 4096;
        s->config.chunk_tokens = 128;
        s->config.sessions = 1;
        s->config.gr_fused = true;
        s->config.head_shortlist_rescore = "off";
        s->config.dense_lossy = "gr_hc,lm_head";
        q::RecipeOptions ropts;
        ropts.layers = std::vector<int>{};
        ropts.top = true;
        ropts.allocate_state = false;
        s->recipe =
            std::make_unique<q::Recipe>(gguf, s->config, q::Precision{true, true, true, true}, std::move(ropts));
        const dense::Context ctx{.device = ttiom::test::dense::device(), .gguf = &gguf};
        s->recipe->load(ctx, s->report);
        ttiom::test::dense::before_device_close([s] { delete s; });
        return s;
    }();
    return *p;
}

}  // namespace

TEST_CASE("head: ordinary Bfp8B lm_head without host rescoring (full logits, head_topk, Chunk Step, trace replay)") {
    namespace trace = ttnn::operations::trace;
    const ttiom::GgufSet& gguf = fast().gguf();
    const t::Golden g = t::Golden::open("s1");
    const std::span<const std::int32_t> ids(g.tokens());
    const auto vocab = static_cast<std::size_t>(t::kVocab);

    SharedBfp8Top& top = shared_bfp8_top();
    const dense::Config& cfg = top.config;
    const auto& rec = top.recipe;
    const dense::MemoryReport& rep = top.report;
    (void)rep;
    // Ordinary Bfp8B head must NOT allocate host_head_bf16_ (~970 MiB) or use CPU rescoring.
    CHECK(rec->host_head_bf16().empty());
    const dense::MatrixPlan& hp = rec->weights().plan("lm_head.weight");
    CHECK(hp.logical == dense::LogicalFormat::Bfp8B);
    CHECK(hp.fidelity == dense::Fidelity::HiFi4);
    std::uint64_t head_buf_bytes = 0;
    for (const ttnn::Tensor& chunk : rec->weights().top_chunks("lm_head.weight")) {
        head_buf_bytes += chunk.buffer()->size();
    }
    CHECK(head_buf_bytes == hp.padded_bytes);
    // Compact BFP8_B lm_head is strictly smaller than BF16 (2048 * 248320 * 2 B = ~970 MiB).
    CHECK(hp.padded_bytes < std::uint64_t{2048U} * vocab * 2U);

    struct NormSink final : dense::PointSink {
        void step_begin(const dense::Step&) override {}
        bool runs_layer(int) const override { return true; }
        void at_point(std::string_view, int, ttnn::Tensor&, int, const dense::PointMap*) override {}
        void step_end() override {}
    } norm_sink;

    auto write_streams = [](ttnn::Tensor& dst, const t::HostTensor<float>& src) {
        const auto& sh = dst.logical_shape();
        std::vector<float> v(static_cast<std::size_t>(sh[-2]) * sh[-1], 0.0f);
        std::copy_n(src.data.data(), std::min(v.size(), src.data.size()), v.data());
        ttnn::copy_to_device(ttnn::Tensor::from_vector(v, q::spec(sh, ttnn::DataType::FLOAT32), nullptr), dst);
    };

    auto run_decode_head = [&](q::Recipe& r) {
        dense::ShapeEnv env{
            .device = ttiom::test::dense::device(), .R = t::kDecodeR, .config = cfg, .rows = 1, .step = 1};
        auto prog = r.program(env);
        const dense::Step step{
            .mode = dense::Mode::Decode, .tokens = ids.subspan(64, 1), .start_pos = 64, .logits = dense::Logits::Last};
        prog->tables({&step, 1});
        prog->write_tables(0);
        write_streams(prog->buffers().streams, g.rows(39, "out", 64, 1));
        env.variant = 1;
        env.h_logits = true;
        env.points = &norm_sink;
        prog->slots().final_mix->run(q::kTopLayer);
        env.points = nullptr;
        std::vector<float> head_in = t::read_floats(*prog->head().input());
        head_in.resize(2048U);
        prog->head().run(q::kTopLayer);
        const std::span<const float> logits = prog->head().logits(step);
        REQUIRE(logits.size() == vocab);
        std::vector<float> out(logits.begin(), logits.end());
        return std::pair{std::move(out), std::move(head_in)};
    };

    namespace bref = ttiom::test::qwen4::bfp8_ref;
    const q::Qwen4Args qargs = q::Qwen4Args::from_gguf(gguf);
    q::GgufPlanOptions plan_opts;
    plan_opts.dram_banks = ttiom::test::dense::device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    plan_opts.dense_override_for = [](ttiom::dense::MatrixRole,
                                      std::string_view name) -> std::optional<ttiom::dense::MatrixOverride> {
        using ttiom::dense::Fidelity;
        using ttiom::dense::LogicalFormat;
        using ttiom::dense::MatrixOverride;
        if (name == "lm_head.weight") {
            return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi4};
        }
        return std::nullopt;
    };
    const dense::GgufUploadPlan bfp8_plan = q::qwen4_gguf_plan(gguf, qargs, false, plan_opts);
    const auto& head_spec = bref::find_spec(bfp8_plan, "lm_head.weight");

    const auto [got_logits, decode_head_in] = run_decode_head(*rec);

    // Chunk Step (R=64) full logits via final_mix + head_only().
    std::vector<float> got_chunk_logits;
    std::vector<float> chunk_last_in;
    {
        dense::ShapeEnv cenv{.device = ttiom::test::dense::device(), .R = 64, .config = cfg, .rows = 64, .step = 1};
        auto cprog = rec->program(cenv);
        const dense::Step cstep{
            .mode = dense::Mode::Score, .tokens = ids.subspan(0, 64), .start_pos = 0, .logits = dense::Logits::Last};
        cprog->tables({&cstep, 1});
        cprog->write_tables(0);
        write_streams(cprog->buffers().streams, g.rows(39, "out", 0, 64));
        std::vector<float> chunk_head_in;
        struct FinalXSink final : dense::PointSink {
            explicit FinalXSink(std::vector<float>* dst_in) : dst(dst_in) {}
            std::vector<float>* dst;
            void step_begin(const dense::Step&) override {}
            bool runs_layer(int) const override { return true; }
            void at_point(std::string_view name, int, ttnn::Tensor& ten, int rows, const dense::PointMap*) override {
                if (name == "final.x") {
                    *dst = t::read_floats(ten);
                    dst->resize(static_cast<std::size_t>(rows) * 2048U);
                }
            }
            void step_end() override {}
        } fx_sink(&chunk_head_in);
        cenv.points = &fx_sink;
        cprog->slots().final_mix->run(q::kTopLayer);
        cenv.points = nullptr;
        REQUIRE(chunk_head_in.size() == 64U * 2048U);
        chunk_last_in.assign(chunk_head_in.begin() + 63 * 2048, chunk_head_in.end());
        cprog->head_only();
        const std::span<const float> clogits = cprog->head().logits(cstep);
        REQUIRE(clogits.size() == vocab);
        got_chunk_logits.assign(clogits.begin(), clogits.end());
    }

    // Check first slice [0, 8192) and tail slice [vocab - 8192, vocab) against independent packed-weight FP64 ref.
    std::vector<float> both_in;
    both_in.reserve(2U * 2048U);
    both_in.insert(both_in.end(), decode_head_in.begin(), decode_head_in.end());
    both_in.insert(both_in.end(), chunk_last_in.begin(), chunk_last_in.end());
    const std::array<std::uint32_t, 2> both_rows{0U, 1U};
    constexpr std::uint32_t kSliceCols = 8192U;
    const std::uint32_t tail_begin = static_cast<std::uint32_t>(vocab) - kSliceCols;
    for (const std::uint32_t c0 : {std::uint32_t{0U}, tail_begin}) {
        CAPTURE(c0);
        const std::vector<float> ref_both =
            bref::matmul_chunked_bfp8_spec_fp64(gguf, head_spec, both_in, both_rows, kSliceCols, c0);
        const std::span<const float> ref_bfp8_logits(ref_both.data(), kSliceCols);
        const std::span<const float> ref_chunk_logits(ref_both.data() + kSliceCols, kSliceCols);
        const std::span<const float> got_d_slice(got_logits.data() + c0, kSliceCols);
        const std::span<const float> got_c_slice(got_chunk_logits.data() + c0, kSliceCols);
        // Op test bounds: test_head_topk.cpp (cos_sim >= 0.9995) & test_dense_stream.cpp (Bfp8B HiFi4 < 5e-3).
        CHECK(bref::rel_l2(got_d_slice, ref_bfp8_logits) < 5e-3);
        CHECK(bref::cos_sim(got_d_slice, ref_bfp8_logits) >= 0.9995);
        CHECK(bref::rel_l2(got_c_slice, ref_chunk_logits) < 5e-3);
        CHECK(bref::cos_sim(got_c_slice, ref_chunk_logits) >= 0.9995);
    }

    // Eager == trace replay bitwise on compact head_topk with zero replay allocations.
    {
        dense::ShapeEnv env{
            .device = ttiom::test::dense::device(), .R = t::kDecodeR, .config = cfg, .rows = 1, .step = 1};
        auto prog = rec->program(env);
        const dense::Step step{
            .mode = dense::Mode::Decode, .tokens = ids.subspan(64, 1), .start_pos = 64, .logits = dense::Logits::Last};
        prog->tables({&step, 1});
        prog->write_tables(0);
        write_streams(prog->buffers().streams, g.rows(39, "out", 64, 1));
        env.variant = 1;
        env.h_logits = true;
        env.points = &norm_sink;
        prog->slots().final_mix->run(q::kTopLayer);
        env.points = nullptr;
        prog->head().run(q::kTopLayer);  // warm-up
        ++env.step;
        prog->head().run(q::kTopLayer);
        const std::vector<float> eager(prog->head().logits(step).begin(), prog->head().logits(step).end());

        const ttnn::MeshTraceId tid = trace::begin_trace_capture(&ttiom::test::dense::device(), ttnn::QueueId(0));
        prog->head().run(q::kTopLayer);
        trace::end_trace_capture(&ttiom::test::dense::device(), tid, ttnn::QueueId(0));

        ++env.step;
        const auto replay = ttiom::test::dense::graph_peak(ttiom::test::dense::device(), [&] {
            trace::execute_trace(&ttiom::test::dense::device(), tid, ttnn::QueueId(0), false);
        });
        CHECK(replay.buffer_allocations == 0);
        const std::span<const float> rep_logits = prog->head().logits(step);
        REQUIRE(rep_logits.size() == eager.size());
        CHECK(std::memcmp(rep_logits.data(), eager.data(), eager.size() * sizeof(float)) == 0);
        trace::release_trace(&ttiom::test::dense::device(), tid);
    }
}

TEST_CASE("head + gr: qwen4.dense_lossy default/explicit-off bitwise logits and ordinary vs LoFi fidelity dispatch") {
    auto& fx = fast();
    const ttiom::GgufSet& gguf = fx.gguf();
    const t::Golden g = t::Golden::open("s1");
    const std::span<const std::int32_t> ids(g.tokens());
    const auto vocab = static_cast<std::size_t>(t::kVocab);

    struct Result {
        std::vector<float> logits;
        std::string digest;
        dense::MatrixPlan head_plan;
        dense::MatrixPlan down_plan;
        dense::MatrixPlan norm_plan;
    };

    auto top_digest = [](std::span<const dense::MatrixPlan> plans) {
        std::vector<dense::MatrixPlan> top;
        for (const dense::MatrixPlan& p : plans) {
            if (!p.internal_name.starts_with("layers.")) {
                top.push_back(p);
            }
        }
        std::sort(top.begin(), top.end(), [](const dense::MatrixPlan& a, const dense::MatrixPlan& b) {
            return a.internal_name < b.internal_name;
        });
        return dense::dense_plan_digest(top).hex();
    };

    auto eval_top = [&](q::Recipe& rec, const dense::Config& cfg, std::string digest) {
        dense::ShapeEnv env{
            .device = ttiom::test::dense::device(), .R = t::kDecodeR, .config = cfg, .rows = 1, .step = 1};
        auto prog = rec.program(env);
        const dense::Step step{
            .mode = dense::Mode::Decode, .tokens = ids.subspan(64, 1), .start_pos = 64, .logits = dense::Logits::Last};
        prog->tables({&step, 1});
        prog->write_tables(0);
        const auto& sh = prog->buffers().streams.logical_shape();
        const auto src = g.rows(39, "out", 64, 1);
        std::vector<float> v(static_cast<std::size_t>(sh[-2]) * sh[-1], 0.0f);
        std::copy_n(src.data.data(), std::min(v.size(), src.data.size()), v.data());
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(v, q::spec(sh, ttnn::DataType::FLOAT32), nullptr), prog->buffers().streams);
        struct NormSink final : dense::PointSink {
            void step_begin(const dense::Step&) override {}
            bool runs_layer(int) const override { return true; }
            void at_point(std::string_view, int, ttnn::Tensor&, int, const dense::PointMap*) override {}
            void step_end() override {}
        } norm_sink;
        env.variant = 1;
        env.h_logits = true;
        env.points = &norm_sink;
        prog->slots().final_mix->run(q::kTopLayer);
        env.points = nullptr;
        prog->head().run(q::kTopLayer);
        const std::span<const float> logits = prog->head().logits(step);
        REQUIRE(logits.size() == vocab);
        return Result{
            .logits = std::vector<float>(logits.begin(), logits.end()),
            .digest = std::move(digest),
            .head_plan = rec.weights().plan("lm_head.weight"),
            .down_plan = rec.weights().plan("hyper_connection_mixer.input_mix_weight_down.weight"),
            .norm_plan = rec.weights().plan("hyper_connection_mixer.hc_norm.weight")};
    };

    auto run_top = [&](std::string lossy, std::string fid, bool set_explicit) {
        dense::Config cfg;
        cfg.context_length = 4096;
        cfg.chunk_tokens = 128;
        cfg.sessions = 1;
        cfg.gr_fused = true;
        cfg.head_shortlist_rescore = "off";
        if (set_explicit) {
            cfg.dense_lossy = std::move(lossy);
            cfg.dense_lossy_fidelity = std::move(fid);
        }
        q::RecipeOptions ropts;
        ropts.layers = std::vector<int>{};
        ropts.top = true;
        ropts.allocate_state = false;
        q::Recipe rec(gguf, cfg, q::Precision{true, true, true, true}, std::move(ropts));
        dense::MemoryReport rep;
        const dense::Context ctx{.device = ttiom::test::dense::device(), .gguf = &gguf};
        rec.load(ctx, rep);
        return eval_top(rec, cfg, rep.dense_plan->digest);
    };

    // Reuse fast()'s already-uploaded default BF16 top weights for r_def, and verify default vs explicit-off plan
    // digest equality on host via qwen4_gguf_plan to avoid two redundant 1 GiB lm_head.weight uploads.
    REQUIRE(fx.config().dense_lossy.empty());
    REQUIRE(fx.config().dense_lossy_fidelity.empty());
    REQUIRE(fx.config().gr_fused);
    REQUIRE(fx.config().head_shortlist_rescore == "off");
    const auto r_def = eval_top(fx.recipe(), fx.config(), top_digest(fx.recipe().weights().plans()));
    CHECK(r_def.head_plan.logical == dense::LogicalFormat::Bf16);

    const q::Qwen4Args args = q::Qwen4Args::from_gguf(gguf);
    const dense::ds::Device facts = dense::ds::device_facts(ttiom::test::dense::device());
    auto host_top_digest = [&](bool set_explicit) {
        dense::Config cfg;
        cfg.gr_fused = true;
        cfg.head_shortlist_rescore = "off";
        if (set_explicit) {
            cfg.dense_lossy = "";
            cfg.dense_lossy_fidelity = "";
        }
        q::GgufPlanOptions opts;
        opts.gr_fused = cfg.gr_fused;
        opts.dram_banks = facts.banks;
        opts.dram_cores = facts.cores;
        opts.dense_stream_device = ttiom::ops::dense_stream_device_info(ttiom::test::dense::device());
        opts.policy = dense::parse_dense_policy(
            cfg.dense_stream,
            cfg.dense_reordered,
            cfg.dense_auto_bfp8,
            cfg.dense_q8_codes,
            cfg.dense_lossy,
            cfg.dense_lossy_fidelity);
        opts.precision = q::Precision{true, true, true, true};
        const dense::GgufUploadPlan plan = q::qwen4_gguf_plan(gguf, args, /*engram=*/false, opts);
        std::vector<dense::MatrixPlan> top;
        for (const auto& t : plan.tensors) {
            if (t.layer < 0) {
                top.push_back(t.plan);
            }
        }
        return top_digest(top);
    };
    const std::string host_def_digest = host_top_digest(false);
    const std::string host_off_digest = host_top_digest(true);
    CHECK(host_def_digest == r_def.digest);
    CHECK(host_def_digest == host_off_digest);

    // Ordinary vs lower-fidelity lossy sets dispatch different fidelities on identical BFLOAT8_B tiles.
    SharedBfp8Top& ord_top = shared_bfp8_top();
    const auto r_ord = eval_top(*ord_top.recipe, ord_top.config, ord_top.report.dense_plan->digest);
    const auto r_low = run_top("gr_hc,lm_head", "gr_hc=hifi2,lm_head=lofi", true);
    CHECK(r_ord.head_plan.logical == dense::LogicalFormat::Bfp8B);
    CHECK(r_ord.head_plan.fidelity == dense::Fidelity::HiFi4);
    CHECK(r_ord.down_plan.logical == dense::LogicalFormat::Bfp8B);
    CHECK(r_ord.down_plan.fidelity == dense::Fidelity::HiFi4);
    CHECK(r_ord.norm_plan.logical == dense::LogicalFormat::Bf16);
    CHECK(r_low.head_plan.logical == dense::LogicalFormat::Bfp8B);
    CHECK(r_low.head_plan.fidelity == dense::Fidelity::LoFi);
    CHECK(r_low.down_plan.logical == dense::LogicalFormat::Bfp8B);
    CHECK(r_low.down_plan.fidelity == dense::Fidelity::HiFi2);
    CHECK(r_low.norm_plan.logical == dense::LogicalFormat::Bf16);
    CHECK(r_def.digest != r_ord.digest);
    CHECK(r_ord.digest != r_low.digest);
    CHECK(std::memcmp(r_def.logits.data(), r_ord.logits.data(), vocab * sizeof(float)) != 0);
    CHECK(std::memcmp(r_ord.logits.data(), r_low.logits.data(), vocab * sizeof(float)) != 0);
}

TEST_SUITE("full") {
    TEST_CASE("full: final mix and head, hc set") { head_full(true); }
    TEST_CASE("full: final mix and head, hc unset") { head_full(false); }
}

TEST_SUITE("model") {
    TEST_CASE("model: real Q8_0 2048x248320 LM head FP32 oracle bound and top-k/top-1 agreement") {
        using m::device;
        const char* env_path = std::getenv("TTIOM_Q8_HEAD_MODEL");
        const std::filesystem::path model_path =
            (env_path != nullptr && *env_path != '\0')
                ? std::filesystem::path(env_path)
                : std::filesystem::path(
                      "/nfs/s01/qwen4-35b-a3b/unsloth/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/"
                      "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf");
        REQUIRE(std::filesystem::exists(model_path));
        const ttiom::GgufSet set(model_path);
        const q::Qwen4Args args = q::Qwen4Args::from_gguf(set);
        REQUIRE(args.hidden_size == 2048);
        REQUIRE(args.vocab_size == 248320);

        q::GgufPlanOptions opts;
        opts.dram_banks = device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        opts.policy = dense::parse_dense_policy(false, false, false, true, "", "");
        const dense::GgufUploadPlan up = q::qwen4_gguf_plan(set, args, false, opts);
        const auto table = q::dram_sharded_table(ttnn::DataType::BFLOAT16);
        const dense::Weights w_q8(device(), set, table, up, std::vector<int>{}, true);
        REQUIRE(w_q8.plan("lm_head.weight").logical == dense::LogicalFormat::Q8Code);

        // Read raw Q8_0 output.weight [248320, 2048] directly from GGUF.
        constexpr std::uint32_t K = 2048U;
        constexpr std::uint32_t vocab = 248320U;
        const auto st = set.find("output.weight");
        REQUIRE(st.has_value());
        REQUIRE(st->info->type == ttiom::gguf::Type::Q8_0);
        const std::size_t head_bytes = std::size_t{vocab} * (K / 32U) * ttiom::ops::kQ8BlockBytes;
        ttiom::io::AlignedBuffer head_buf;
        const std::span<const std::byte> raw_head =
            set.read(ttiom::FileRange{st->shard, st->info->offset, head_bytes}, head_buf);

        q::RecipeOptions ropts;
        ropts.layers = std::vector<int>{};
        ropts.top = true;
        q::Precision prec{true, true, true, true};
        const dense::Config dense_cfg;
        q::Buffers bufs(device(), 32);
        q::StepTables tables(device(), 32);
        tables.add("head_rows", {32U});
        tables.chunks(1);
        auto& hr = tables.host("head_rows", 0);
        std::fill(hr.begin(), hr.end(), ttiom::ops::skip_row);
        hr[0] = 0U;
        tables.write(0);
        q::SessionState state;
        dense::ShapeEnv shape_env{.device = device(), .R = 32, .config = dense_cfg};
        shape_env.rows = 1;
        shape_env.step = 1;
        shape_env.variant = 0;
        shape_env.h_logits = false;
        q::StageEnv env{
            .device = device(),
            .args = args,
            .weights = w_q8,
            .options = ropts,
            .buffers = bufs,
            .tables = tables,
            .R = 32,
            .precision = prec,
            .shape = shape_env,
            .state = state};
        auto head = q::make_head(env);

        std::vector<bfloat16> x32_bf16(32U * K, bfloat16(0.0f));
        std::vector<float> x1_f32(K);
        for (std::size_t k = 0; k < K; ++k) {
            const float v = static_cast<float>((static_cast<int>((k * 13U + 5U) % 31U) - 15)) * 0.03125f;
            x32_bf16[k] = bfloat16(v);
            x1_f32[k] = static_cast<float>(x32_bf16[k]);
        }
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(x32_bf16, q::spec(ttnn::Shape({1, 1, 32, K}), ttnn::DataType::BFLOAT16)),
            *head->input());

        // H_ids -> greedy top-1, bounded top-k=64, masked runner-up, and eager ensure_logits() fallback.
        head->run(q::kTopLayer);
        const std::vector<dense::RowSample> ent{
            {.row = 0, .sampling = {.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0}, .index = 0}};
        const dense::SampleReads sr = dense::plan_sample_reads(ent, 1, 0, false);
        std::int32_t top1_id = -1;
        head->sample(ent, sr, std::span(&top1_id, 1));

        ttiom::perf::Breakdown bd;
        shape_env.breakdown = &bd;
        const dense::Sampling topk_samp{.temperature = 0.8f, .top_p = 0.95f, .top_k = 64, .seed = 42};
        const std::vector<dense::RowSample> topk_ent{{.row = 0, .sampling = topk_samp, .index = 1}};
        const dense::SampleReads topk_sr = dense::plan_sample_reads(topk_ent, 1, 0, false);
        std::int32_t topk_id = -1;
        head->sample(topk_ent, topk_sr, std::span(&topk_id, 1));

        std::vector<std::uint64_t> mask_top1((vocab + 63U) / 64U, ~std::uint64_t{0});
        REQUIRE(top1_id >= 0);
        REQUIRE(static_cast<std::uint32_t>(top1_id) < vocab);
        mask_top1[static_cast<std::size_t>(top1_id) / 64U] &=
            ~(std::uint64_t{1} << (static_cast<std::size_t>(top1_id) % 64U));
        const dense::Sampling greedy_samp{.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0};
        const std::vector<dense::RowSample> runner_ent{
            {.row = 0, .sampling = greedy_samp, .index = 2, .allowed = mask_top1}};
        const dense::SampleReads runner_sr = dense::plan_sample_reads(runner_ent, 1, 0, false);
        std::int32_t runner_up_id = -1;
        head->sample(runner_ent, runner_sr, std::span(&runner_up_id, 1));
        CHECK(bd.totals().head_bounded_rows == 2U);
        CHECK(bd.totals().head_logits_passes == 0U);
        shape_env.breakdown = nullptr;

        std::vector<std::int32_t> tok1{1};
        dense::Step st1{.mode = dense::Mode::Decode, .tokens = tok1, .logits = dense::Logits::Last};
        const std::span<const float> got = head->logits(st1);
        REQUIRE(got.size() == vocab);

        const auto ref = ttiom::test::q8::reference_matmul(raw_head, K, vocab, x1_f32, 1U);
        const auto chk = ttiom::test::q8::check_bound(got, ref, 1U, vocab);
        MESSAGE(
            "Real Q8_0 LM head (2048x248320) FP32 logits: failures="
            << chk.failures << " max_ratio=" << chk.max_ratio << " max_abs=" << chk.max_abs << " top1=" << top1_id);
        CHECK(chk.failures == 0U);
        CHECK(top1_id == m::argmax(got));
        CHECK(topk_id == dense::sample_logits(got, topk_samp, 1));
        CHECK(runner_up_id == dense::sample_logits(got, greedy_samp, 2, mask_top1));
    }
}
