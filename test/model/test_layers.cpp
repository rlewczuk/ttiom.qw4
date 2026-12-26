// SPDX-License-Identifier: Apache-2.0

// 007-QWEN4-35B/QWEN-STACK/RUNTIME/LAYERS: Qwen's per-layer and free drivers over the 40-layer LayerStack
// (support/layer_drivers.hpp), QWEN-GOLDEN's qwen4-fast and qwen4-full run through them.
// Suite `host`: the drivers' host pieces (step plans, golden pick weights, set comparison, the worst table) on
// synthetic inputs and golden-tiny's ceiling report.
// Suites `fast`, `fast_kv_bf16`, `fast_fp32_none`: qwen4-fast's two per-layer Runs, Routed Experts zeroed (golden
// routed.out fed), at the defaults, qwen4.kv_format bf16 and qwen4.fp32 ""; the last also the "differs" case.
// Suite `full`: qwen4-full's five Runs with real Routed Experts (an MXFP4 MoeStep).
// Each device suite is one case: one 40-layer open shared by the entry's Runs. Reported only, not bounded (user, LAYERS
// rounds 1-3): the own router.picks and indexer.topk untied fractions in per-layer runs (near-ties flip on the
// device's own inputs). The free mean KL is bounded on max(c, h), h the same Coded Pack's host reference (FREE-KL-GAP;
// c has no MXFP4 Routed Experts). Every float point, the free confident top-1 and the precision and format checks keep
// their bounds. Every number is printed beside its c and bound; no bound is loosened (a miss fails the case and is
// reported).

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/trace_allocation_tracker.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/runtime.hpp"
#include "dense/testing.hpp"
#include "dense/trace.hpp"
#include "devexp/testing.hpp"
#include "device_fixture.hpp"
#include "full_stack.hpp"
#include "layer_drivers.hpp"
#include "model/dense/kv_io.hpp"
#include "model/dense/program.hpp"
#include "model/dense/session_state.hpp"
#include "model/fp32.hpp"
#include "moe_step_kit.hpp"
#include "profile_target.hpp"
#include "router_parity.hpp"
#include "temp_dir.hpp"
#include "test_paths.hpp"
#include "transients.hpp"
#include "ttiom/dense/device.hpp"

namespace {

namespace t = ttiom::test::qwen4;
namespace q = ttiom::models::qwen4;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::test::dense::device;

// ---- host

std::vector<std::int32_t> ids(std::int64_t n) {
    std::vector<std::int32_t> v(static_cast<std::size_t>(n));
    std::iota(v.begin(), v.end(), 1'000);
    return v;
}

struct Want {
    t::Shape shape;
    Mode mode;
    std::int64_t start, rows;
    Logits logits;
};

void check_plan(const std::vector<t::PlanStep>& got, const std::vector<Want>& want, std::span<const std::int32_t> v) {
    REQUIRE(got.size() == want.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        CAPTURE(i);
        const t::PlanStep& g = got[i];
        CHECK(g.shape == want[i].shape);
        CHECK(g.step.mode == want[i].mode);
        CHECK(g.step.start_pos == want[i].start);
        CHECK(static_cast<std::int64_t>(g.step.tokens.size()) == want[i].rows);
        CHECK(g.step.logits == want[i].logits);
        CHECK(g.step.tokens.data() == v.data() + want[i].start);  // the ids at the step's positions
        CHECK(g.step.positions.empty());
    }
}

std::vector<Want> decodes(std::int64_t from, int n) {
    std::vector<Want> out;
    for (int i = 0; i < n; ++i) {
        out.push_back({t::Shape::Decode, Mode::Decode, from + i, 1, Logits::Last});
    }
    return out;
}

std::vector<Want> operator+(std::vector<Want> a, const std::vector<Want>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

const t::CeilingReport& tiny_report() {
    static const t::CeilingReport r = t::CeilingReport::open("tiny", TTIOM_QWEN4_GOLDEN_TINY);
    return r;
}

// ---- device

// The fast layers' out after s1's first Chunk step [0, 96) on Session 0 from empty, nothing fed.
std::map<int, std::vector<float>> first_chunk_out(t::LayersStack& ls) {
    const t::Golden g = t::Golden::open("s1");
    ls.start_at(g, 0);
    ls.picks().feed(nullptr, {});
    const t::Schedule s{0, {{t::Shape::Chunk, 0, 96}}};
    const std::vector<t::PlanStep> steps = t::to_steps(g.tokens(), g.n_tokens(), s, 2'048);
    REQUIRE(steps.size() == 1);
    const std::vector<int> layers = t::qwen4_fast().runs.front().layers;
    ttiom::dense::EagerMode& m = ls.eager();
    m.clear();
    for (const int L : layers) {
        m.probe("out", L);
    }
    ls.stack().run(steps.front().step);
    std::map<int, std::vector<float>> out;
    for (const int L : layers) {
        const std::span<const float> v = m.probed("out", L);
        out[L].assign(v.begin(), v.end());
    }
    m.clear();
    return out;
}

void report(const std::string& entry, const std::vector<std::string>& misses, const t::WorstTable& worst) {
    std::cout << entry << " worst ratio number / bound per kind:\n" << worst.str() << std::flush;
    std::string all;
    for (const std::string& m : misses) {
        all += "\n  " + m;
    }
    CHECK_MESSAGE(misses.empty(), entry << ": bounds missed (no bound is loosened; QWEN-GOLDEN owns them):" << all);
}

// qwen4-fast's per-layer Runs on the stack, its precision and KV format checked.
void fast_entry(const std::string& entry, t::LayersStack& stack, const std::string& precision, std::uint32_t format) {
    CHECK(stack.recipe().precision().str() == precision);
    CHECK(stack.recipe().session_state().kv_io().format() == format);
    std::vector<std::string> misses;
    t::WorstTable worst;
    for (const t::Run& run : t::qwen4_fast().runs) {
        REQUIRE(run.mode == t::Mode::PerLayer);
        const t::PerLayerResult r = t::per_layer(stack, run);
        CHECK_FALSE(r.buckets.empty());
        CHECK_FALSE(r.sets.empty());
        misses.insert(misses.end(), r.misses.begin(), r.misses.end());
        worst.merge(r.worst);
    }
    report(entry, misses, worst);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("to_steps: step mapping over qwen4-fast's schedules") {
        const std::vector<std::int32_t> s1 = ids(104), l1 = ids(2'568);
        const t::Run& fs1 = t::qwen4_fast().runs.at(0);
        const t::Run& fl1 = t::qwen4_fast().runs.at(1);
        REQUIRE(fs1.set == "s1");
        REQUIRE(fl1.set == "l1");
        check_plan(
            t::to_steps(s1, 96, fs1.schedules.at(0), 2'048),
            std::vector<Want>{{t::Shape::Chunk, Mode::Prefill, 0, 96, Logits::Last}} + decodes(96, 8),
            s1);
        check_plan(
            t::to_steps(s1, 96, fs1.schedules.at(1), 2'048),
            std::vector<Want>{
                {t::Shape::Rows32, Mode::Prefill, 0, 32, Logits::None},
                {t::Shape::Rows32, Mode::Prefill, 32, 32, Logits::None},
                {t::Shape::Score16, Mode::Score, 64, 16, Logits::All},
                {t::Shape::Score16, Mode::Score, 80, 16, Logits::All}} +
                decodes(96, 8),
            s1);
        check_plan(
            t::to_steps(l1, 2'560, fl1.schedules.at(0), 2'048),
            std::vector<Want>{{t::Shape::Chunk, Mode::Prefill, 2'048, 512, Logits::Last}} + decodes(2'560, 8),
            l1);
        // A chunk of 256 cuts l1's [2,048, 2,560) in two; only the second reaches the last prompt position.
        check_plan(
            t::to_steps(l1, 2'560, fl1.schedules.at(0), 256),
            std::vector<Want>{
                {t::Shape::Chunk, Mode::Prefill, 2'048, 256, Logits::None},
                {t::Shape::Chunk, Mode::Prefill, 2'304, 256, Logits::Last}} +
                decodes(2'560, 8),
            l1);
        CHECK_THROWS_AS(t::to_steps(ids(100), 96, fs1.schedules.at(0), 2'048), std::out_of_range);
    }

    TEST_CASE("free_steps: chunks to the first report position, then Rows32 with Logits::All, then the decodes") {
        const std::vector<std::int32_t> s1 = ids(104), l1 = ids(2'568);
        const t::Schedule fs1 = t::qwen4_full().runs.at(3).schedules.at(0);
        const t::Schedule fl1 = t::qwen4_full().runs.at(4).schedules.at(0);
        REQUIRE(t::qwen4_full().runs.at(3).mode == t::Mode::Free);
        REQUIRE(t::qwen4_full().runs.at(4).set == "l1");
        check_plan(
            t::free_steps(s1, 96, fs1, 0, 2'048),
            std::vector<Want>{
                {t::Shape::Rows32, Mode::Prefill, 0, 32, Logits::All},
                {t::Shape::Rows32, Mode::Prefill, 32, 32, Logits::All},
                {t::Shape::Rows32, Mode::Prefill, 64, 32, Logits::All}} +
                decodes(96, 8),
            s1);
        check_plan(
            t::free_steps(l1, 2'560, fl1, 2'496, 2'048),
            std::vector<Want>{
                {t::Shape::Chunk, Mode::Prefill, 0, 2'048, Logits::None},
                {t::Shape::Chunk, Mode::Prefill, 2'048, 448, Logits::None},
                {t::Shape::Rows32, Mode::Prefill, 2'496, 32, Logits::All},
                {t::Shape::Rows32, Mode::Prefill, 2'528, 32, Logits::All}} +
                decodes(2'560, 8),
            l1);
        // A first position off the 32-row grid: the last Rows32 step is short.
        check_plan(
            t::free_steps(s1, 96, fs1, 50, 2'048),
            std::vector<Want>{
                {t::Shape::Chunk, Mode::Prefill, 0, 50, Logits::None},
                {t::Shape::Rows32, Mode::Prefill, 50, 32, Logits::All},
                {t::Shape::Rows32, Mode::Prefill, 82, 14, Logits::All}} +
                decodes(96, 8),
            s1);
        CHECK_THROWS_AS(t::free_steps(s1, 96, fs1, 97, 2'048), std::invalid_argument);
        CHECK_THROWS_AS(t::free_steps(s1, 96, fs1, -1, 2'048), std::invalid_argument);
    }

    TEST_CASE("golden_pick_weights: the own probabilities at the picks, renormalized") {
        const std::vector<float> probs = {0.1F, 0.2F, 0.3F, 0.4F};
        const std::vector<float> w = t::golden_pick_weights(probs, std::vector<std::int32_t>{3, 1});
        REQUIRE(w.size() == 2);
        CHECK(w[0] == doctest::Approx(0.4 / 0.6).epsilon(1e-6));
        CHECK(w[1] == doctest::Approx(0.2 / 0.6).epsilon(1e-6));
        CHECK(w[0] + w[1] == doctest::Approx(1.0).epsilon(1e-6));
        CHECK_THROWS_AS(t::golden_pick_weights(probs, std::vector<std::int32_t>{4}), std::invalid_argument);
        CHECK_THROWS_AS(t::golden_pick_weights(probs, std::vector<std::int32_t>{-1}), std::invalid_argument);
    }

    TEST_CASE("compare_set_buckets: per bucket, ties of the own scores, the untied fraction beside untied_bound") {
        const t::CeilingReport& report = tiny_report();
        const t::Schedule s{0, {{t::Shape::Chunk, 0, 48}, {t::Shape::Decode, 48, 51}}};
        const std::vector<t::SetRow> rows = {
            {.position = 0, .golden = {0, 1}, .own = {0, 1}, .scores = {0.4F, 0.3F, 0.2F, 0.1F}},   // equal
            {.position = 1, .golden = {0, 1}, .own = {0, 2}, .scores = {0.4F, 0.3F, 0.3F, 0.0F}},   // tied
            {.position = 2, .golden = {0, 1}, .own = {0, 3}, .scores = {0.4F, 0.3F, 0.2F, 0.1F}},   // untied
            {.position = 3, .golden = {0, 1}, .own = {1, 0}, .scores = {0.4F, 0.3F, 0.2F, 0.1F}},   // order only
            {.position = 48, .golden = {2, 3}, .own = {3, 2}, .scores = {0.1F, 0.2F, 0.3F, 0.4F}},  // decode, equal
        };
        const std::vector<t::SetResult> got = t::compare_set_buckets(report, s, 0, "router.picks", rows, 0);
        REQUIRE(got.size() == 2);
        CHECK(got[0].shape == t::Shape::Chunk);
        CHECK(got[0].phase == t::Phase::Prefill);
        CHECK(got[0].stats.rows == 4);
        CHECK(got[0].stats.unequal == 2);
        CHECK(got[0].stats.untied == 1);
        CHECK(got[0].fraction == doctest::Approx(0.25));
        CHECK(got[0].bound == doctest::Approx(t::kUntiedFloor));  // c 0 of 48
        CHECK(got[0].line.find("tiny L0 own router.picks Chunk (4 rows): unequal 2 untied 1") == 0);
        CHECK(got[0].line.find("| ceiling untied 0 of 48 | bound") != std::string::npos);
        CHECK(got[0].line.ends_with(" | bound " + std::to_string(t::kUntiedFloor)));
        CHECK(got[1].shape == t::Shape::Decode);
        CHECK(got[1].phase == t::Phase::Decode);
        CHECK(got[1].stats.rows == 1);
        CHECK(got[1].fraction == 0);

        // Rows of different score widths are padded with −inf; ties within the tolerance.
        const std::vector<t::SetRow> topk = {
            {.position = 4, .golden = {1}, .own = {0, -1}, .scores = {0.995F, 1.0F}},
            {.position = 5, .golden = {2}, .own = {2, -1}, .scores = {0.1F, 0.2F, 0.3F}},
        };
        const std::vector<t::SetResult> tk = t::compare_set_buckets(report, s, 3, "indexer.topk", topk, 1e-2);
        REQUIRE(tk.size() == 1);
        CHECK(tk[0].stats.rows == 2);
        CHECK(tk[0].stats.unequal == 1);
        CHECK(tk[0].stats.untied == 0);

        // No c (layer 5 of the 4-layer tiny set): a NaN bound.
        const std::vector<t::SetResult> none = t::compare_set_buckets(report, s, 5, "router.picks", {rows[0]}, 0);
        REQUIRE(none.size() == 1);
        CHECK(std::isnan(none[0].bound));
    }

    TEST_CASE("WorstTable: the worst ratio per kind, NaN the worst, merged") {
        t::WorstTable a;
        a.add(t::WorstTable::kOutMid, 0.01, 0.1, "x");
        a.add(t::WorstTable::kOutMid, 0.02, 0.1, "y");
        a.add(t::WorstTable::kOutMid, 0.015, 0.1, "z");
        a.add(t::WorstTable::kFreeKl, 0.1, 0.2, "kl");
        CHECK(a.entries().at(t::WorstTable::kOutMid).where == "y");
        CHECK(a.entries().at(t::WorstTable::kOutMid).ratio == doctest::Approx(0.2));
        t::WorstTable b;
        b.add(t::WorstTable::kOutMid, std::numeric_limits<double>::quiet_NaN(), 0.1, "nan");
        b.add(t::WorstTable::kFreeKl, 0.05, 0.2, "less");
        a.merge(b);
        CHECK(a.entries().at(t::WorstTable::kOutMid).where == "nan");
        CHECK(a.entries().at(t::WorstTable::kFreeKl).where == "kl");
        a.add(t::WorstTable::kOutMid, 1.0, 0.1, "after nan");
        CHECK(a.entries().at(t::WorstTable::kOutMid).where == "nan");
        CHECK(a.str().find("free KL: ratio 0.500 (1.000e-01 / bound 2.000e-01) at kl\n") != std::string::npos);
    }

    TEST_CASE(
        "free_kl_bound: max(kKlFloor, kChainedFactor max(c, h)), NaN kept; h per set and phase; pack and c checked") {
        CHECK(t::free_kl_bound(0.1, 0.3) == doctest::Approx(0.6));
        CHECK(t::free_kl_bound(0.3, 0.1) == doctest::Approx(0.6));  // never tighter than the chained bound on c
        CHECK(t::free_kl_bound(0.01, 0.02) == doctest::Approx(t::kKlFloor));
        constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
        CHECK(std::isnan(t::free_kl_bound(kNan, 0.3)));  // never the floor (REFDATA: a NaN c gives a NaN bound)
        CHECK(std::isnan(t::free_kl_bound(kNan, 0)));
        CHECK(std::isnan(t::free_kl_bound(0.3, kNan)));
        for (const char* set : {"s1", "l1"}) {
            for (const t::Phase phase : {t::Phase::Prefill, t::Phase::Decode}) {
                const double h = t::free_ref_kl(set, phase);
                CHECK(h > 0);
                CHECK(h < 2);
            }
        }
        CHECK_THROWS_WITH_AS(
            t::free_ref_kl("x9", t::Phase::Decode), doctest::Contains("x9 decode"), std::runtime_error);
        // h holds beside the c it was measured with: the ceiling report's s1 prefill c, and any other
        CHECK_FALSE(t::free_ref_c_miss("s1", t::Phase::Prefill, 0.16559826272005362));
        const std::optional<std::string> stale = t::free_ref_c_miss("s1", t::Phase::Prefill, 0.1656);
        REQUIRE(stale);
        CHECK(stale->find("s1 prefill") != std::string::npos);
        CHECK(stale->find("free_mxfp4_ref.py") != std::string::npos);
        CHECK_FALSE(t::free_ref_pack_miss(t::kFreeRefPack));
        const std::optional<std::string> miss = t::free_ref_pack_miss("rtn");
        REQUIRE(miss);
        CHECK(miss->find("\"rtn\"") != std::string::npos);
        CHECK(miss->find(t::kFreeRefPack) != std::string::npos);
        CHECK(miss->find("free_mxfp4_ref.py") != std::string::npos);
    }
}

TEST_SUITE("fast") {
    TEST_CASE("qwen4_layers_fast: qwen4-fast per-layer at the defaults (Routed Experts zeroed)") {
        fast_entry("qwen4_layers_fast", *t::LayersStack::open({}), "hc,qsa,indexer,router", 2);
    }
}

TEST_SUITE("fast_kv_bf16") {
    TEST_CASE("qwen4_layers_fast_kv_bf16: qwen4-fast per-layer at qwen4.kv_format bf16") {
        fast_entry(
            "qwen4_layers_fast_kv_bf16", *t::LayersStack::open({.kv_format = "bf16"}), "hc,qsa,indexer,router", 3);
    }
}

TEST_SUITE("fast_fp32_none") {
    TEST_CASE("qwen4_layers_fast_fp32_none: qwen4-fast per-layer at qwen4.fp32 \"\"; out differs from the default's") {
        const std::string fallback = q::fp32(ttiom::dense::Config{}).str();
        std::map<int, std::vector<float>> none;
        {
            const std::unique_ptr<t::LayersStack> ls = t::LayersStack::open({.fp32 = ""});
            fast_entry("qwen4_layers_fast_fp32_none", *ls, "", 2);
            if (fallback.empty()) {
                std::cout << "qwen4.fp32's registry default is \"\": the differs case is skipped\n";
                return;
            }
            none = first_chunk_out(*ls);
        }
        const std::unique_ptr<t::LayersStack> ls = t::LayersStack::open({});
        CHECK(ls->recipe().precision().str() == fallback);
        const std::map<int, std::vector<float>> def = first_chunk_out(*ls);
        int differ = 0;
        for (const auto& [L, v] : none) {
            const std::vector<float>& d = def.at(L);
            REQUIRE(d.size() == v.size());
            bool same = true;
            for (std::size_t i = 0; i < v.size() && same; ++i) {
                same = std::bit_cast<std::uint32_t>(v[i]) == std::bit_cast<std::uint32_t>(d[i]);
            }
            std::cout << "s1 Chunk [0, 96) L" << L << " out: \"\" and " << fallback
                      << (same ? " bitwise equal" : " differ") << "\n";
            differ += same ? 0 : 1;
        }
        CHECK(differ > 0);
    }
}

// docs/architecture.md § 4.3 item 5, on the open with the MoeStep (ops without an output allocate transients in the
// captures from A_1 on, among them the MoeStep's combine, which tilizes the Cold rows in A_{L+1} and H; tt-metal warns
// at the first allocation once a trace exists): what was allocated while a capture was open is freed within it (printed
// by segment kind, type and size per bank); nothing alive and allocated after a capture lies in its transients; and
// every buffer tt-metal's tracker (under TT_METAL_TRACE_ALLOC_TRACKING=1, an independent source) lists as unsafe for a
// capture was allocated outside the captures, printed with its context: the kernel binaries of programs first compiled
// after them (load_initial_experts' Promotions), which § 4.3 accepts and the transients check bounds by address.
void check_capture_allocations(const ttiom::test::dense::AllocationLog& log, const ttiom::dense::LayerStack& stack) {
    using ttiom::test::dense::AllocationRecord;
    const std::vector<AllocationRecord> records = log.records();
    const auto& ids = ttiom::dense::testing::trace_ids(stack);
    const auto& stats = ttiom::dense::testing::trace_stats(stack);
    REQUIRE(ids.size() == stats.bytes.size());
    std::map<std::uint32_t, char> kind;  // trace id -> 'A', 'B', 'H', 'D'
    for (std::size_t i = 0; i < ids.size(); ++i) {
        kind[*ids[i]] = ttiom::dense::name(stats.bytes[i].first)[0];
    }
    std::map<std::tuple<char, std::string, std::uint64_t>, int> during;  // (kind, type, size per bank) -> count
    int alive = 0;
    for (const AllocationRecord& r : records) {
        if (r.trace && kind.contains(*r.trace)) {
            ++during[{kind.at(*r.trace), r.type == tt::tt_metal::BufferType::DRAM ? "DRAM" : "L1", r.size_per_bank}];
            alive += r.alive ? 1 : 0;
        }
    }
    for (const auto& [key, count] : during) {
        std::cout << "allocated during a capture: " << std::get<0>(key) << " segments, " << count << " x "
                  << std::get<1>(key) << " " << std::get<2>(key) << " B per bank\n";
    }
    CHECK(alive == 0);
    ttiom::test::dense::expect_no_buffer_in_transients(device(), log, ids, stats);
    if (!tt::tt_metal::trace_allocation_tracking_enabled()) {
        std::cout << "tracker check skipped: needs TT_METAL_TRACE_ALLOC_TRACKING=1\n";
        return;
    }
    std::map<std::size_t, const AllocationRecord*> by_uid;
    for (const AllocationRecord& r : records) {
        by_uid[r.uid] = &r;
    }
    std::map<std::size_t, std::pair<std::string, int>> unsafe;  // uid -> (context, captures it is unsafe for)
    for (const auto& id : ids) {
        for (const auto& [uid, context] :
             tt::tt_metal::distributed::trace_allocation_tracker::get_unsafe_tracked_ids(&device(), id)) {
            auto& u = unsafe[uid];
            u.first = context;
            ++u.second;
        }
    }
    for (const auto& [uid, u] : unsafe) {
        CAPTURE(uid);
        CAPTURE(u.first);
        const auto it = by_uid.find(uid);
        REQUIRE(it != by_uid.end());
        const AllocationRecord& r = *it->second;
        CHECK_FALSE(r.trace.has_value());
        std::cout << "tracker: unsafe for " << u.second << " captures: uid " << uid << ", "
                  << (r.type == tt::tt_metal::BufferType::DRAM ? "DRAM" : "L1") << " at " << r.address << ", "
                  << r.size_per_bank << " B per bank, " << (r.after_open ? "after open" : "in open") << ", "
                  << (r.alive ? "alive" : "freed") << "; " << u.first << "\n";
    }
}

void finish_device(const ttnn::Tensor& tensor) {
    tt::tt_metal::distributed::Finish(tensor.device()->mesh_command_queue(0));
}

// Writes one row of values (bf16 rounding as the model's activations) into row 0 of a [1,1,R,W] tensor.
void write_tensor_row(ttnn::Tensor& tensor, std::span<const float> row) {
    const auto shape = tensor.logical_shape();
    const auto R = static_cast<std::size_t>(shape[-2]), cols = static_cast<std::size_t>(shape[-1]);
    REQUIRE(row.size() == cols);
    std::vector<float> host(R * cols, 0.0f);
    std::copy(row.begin(), row.end(), host.begin());
    std::vector<bfloat16> values(host.begin(), host.end());
    ttnn::Tensor h = ttnn::Tensor::from_vector(std::move(values), tensor.tensor_spec());
    ttnn::copy_to_device(h, tensor);
    finish_device(tensor);
}

// The router's probs and logits for every Backbone layer on one recorded ffn_x row each (a 1-row decode), in the
// stack's configured router mode (fused or not).
t::RouterPickSink::Inputs eval_router_rows(
    ttiom::dense::LayerStack& stack, int layers, const std::map<int, std::vector<float>>& rows) {
    std::vector<std::int32_t> tok(1, 0);
    const ttiom::dense::Step step{
        ttiom::dense::Mode::Decode, std::span<const std::int32_t>(tok), 0, ttiom::dense::Logits::None};
    q::Program& program = ttiom::dense::detail::program(stack, 32);
    program.tables(std::span<const ttiom::dense::Step>(&step, 1));
    program.write_tables(0);
    t::RouterPickSink sink;
    sink.recording = true;
    ttiom::dense::ShapeEnv& shape_env = const_cast<ttiom::dense::ShapeEnv&>(program.env().shape);
    const int saved_rows = shape_env.rows;
    ttiom::dense::PointSink* saved_points = shape_env.points;
    shape_env.rows = 1;
    shape_env.points = &sink;
    q::Buffers& b = program.buffers();
    for (int layer = 0; layer < layers; ++layer) {
        write_tensor_row(b.ffn_x, rows.at(layer));
        if (b.ffn_x_l1.has_value()) {
            ttnn::to_memory_config(b.ffn_x, b.ffn_x_l1->memory_config(), std::nullopt, *b.ffn_x_l1);
            finish_device(b.ffn_x);
        }
        program.slots().router->run(layer);
        finish_device(b.ffn_x);
    }
    shape_env.rows = saved_rows;
    shape_env.points = saved_points;
    return std::move(sink.out);
}

TEST_SUITE("router_picks_8k") {
    TEST_CASE("qwen4_router_picks_8k: fused vs unfused top-8 router picks on recorded 8K decode rows") {
        // The unfused model prefills a real 8K prompt and decodes one token; the router's 40 input rows (ffn_x) and
        // probs/logits are recorded. The fused router then runs on the same 40 recorded rows, so the comparison is
        // router arithmetic on identical inputs (as the refdata s1/l1 parity cases).
        const ttiom::test::TempDir tmp;
        const std::filesystem::path model = ttiom::test::require_path("TTIOM_MODEL");
        constexpr std::int64_t kPos = 8'192, kChunk = 2'048;
        t::RouterPickSink::Inputs ref;
        int layers = 0;
        {
            ttiom::test::perf::TargetOptions opts;
            opts.context = 16'384;
            opts.out = tmp.path("");
            opts.router_fused = false;
            ttiom::test::perf::ForwardingMoe moe;
            ttiom::test::perf::Qwen4Target target(model, opts);
            ttiom::dense::LayerStack& stack = target.open(opts, moe);
            layers = target.layers();
            const std::vector<std::int32_t> ids = target.tokens(kPos + 1);
            for (std::int64_t at = 0; at < kPos; at += kChunk) {
                const ttiom::dense::Step step{
                    ttiom::dense::Mode::Prefill,
                    std::span<const std::int32_t>(ids).subspan(static_cast<std::size_t>(at), kChunk),
                    at,
                    ttiom::dense::Logits::None};
                stack.run(step);
            }
            t::RouterPickSink sink;
            q::Program* program = &ttiom::dense::detail::program(stack, 32);
            stack.set_point_sink(&sink);
            sink.capture_row = [&](int) {
                std::vector<float> x = t::read_floats(program->buffers().ffn_x);
                REQUIRE(x.size() >= q::kWidth);
                x.resize(q::kWidth);
                return x;
            };
            sink.recording = true;
            const ttiom::dense::Step decode{
                ttiom::dense::Mode::Decode,
                std::span<const std::int32_t>(ids).subspan(static_cast<std::size_t>(kPos), 1),
                kPos,
                ttiom::dense::Logits::None};
            stack.run(decode);
            sink.recording = false;
            stack.set_point_sink(nullptr);
            ref = std::move(sink.out);
            // The stage harness on the recorded rows reproduces the unfused decode's router bitwise.
            const t::RouterPickSink::Inputs again = eval_router_rows(stack, layers, ref.rows);
            REQUIRE(again.probs.size() == static_cast<std::size_t>(layers));
            for (int layer = 0; layer < layers; ++layer) {
                REQUIRE(again.probs.contains(layer));
                REQUIRE(again.logits.contains(layer));
                CHECK((again.probs.at(layer) == ref.probs.at(layer)));
                CHECK((again.logits.at(layer) == ref.logits.at(layer)));
            }
        }
        ttiom::test::qwen4::FullStackOptions full_opts;
        full_opts.context_length = 16'384;
        full_opts.router_fused = true;
        ttiom::test::qwen4::FullStack fused(full_opts);
        const t::RouterPickSink::Inputs got = eval_router_rows(fused.stack(), layers, ref.rows);
        REQUIRE(ref.rows.size() == static_cast<std::size_t>(layers));
        REQUIRE(got.probs.size() == static_cast<std::size_t>(layers));
        REQUIRE(got.logits.size() == static_cast<std::size_t>(layers));
        t::RouterPickParity stats;
        for (int layer = 0; layer < layers; ++layer) {
            REQUIRE(ref.probs.contains(layer));
            REQUIRE(ref.logits.contains(layer));
            REQUIRE(got.probs.contains(layer));
            REQUIRE(got.logits.contains(layer));
            double sum = 0.0;
            for (const float v : ref.probs.at(layer)) {
                sum += v;
            }
            CHECK(sum > 0.99);
            CHECK(sum < 1.01);
            t::accumulate_router_pick_parity(
                stats, got.logits.at(layer), got.probs.at(layer), ref.logits.at(layer), ref.probs.at(layer), 1);
        }
        const std::string line = t::router_pick_parity_line(stats, "8K decode fused vs unfused");
        std::cout << line << '\n';
        MESSAGE(line);
        CHECK(stats.non_near_tie_flips == 0);
        CHECK(stats.max_prob_diff <= 1e-3);
        CHECK(stats.max_logit_diff <= 5e-2);
    }
}

TEST_SUITE("full") {
    TEST_CASE("qwen4_layers_full: qwen4-full's five Runs with real Routed Experts (MXFP4 MoeStep)") {
        // Open at DeviceConfig's trace region, as DeviceBackend opens: the MoeStep's 81 captures with all experts Hot
        // (S = 256 a layer, the most) must fit it by the 1.5 x rule (RUNTIME/MOE-TRACE-SIZE). Replay stays off; open
        // captures anyway.
        const std::shared_ptr<ttiom::test::dense::AllocationLog> log =
            ttiom::test::dense::AllocationLog::install(device());
        const std::unique_ptr<t::LayersStack> ls = t::LayersStack::open({.routed = t::Routed::real});
        log->mark_open_done();
        const ttiom::dense::TraceStats& traces = ls->full().traces();
        traces.print_summary(std::cout);
        CHECK(traces.region_bytes == ttiom::dense::DeviceConfig{}.trace_region_bytes);
        CHECK(3 * traces.total_bytes <= 2 * traces.region_bytes);
        check_capture_allocations(*log, ls->stack());
        CHECK(ls->recipe().precision().str() == "hc,qsa,indexer,router");
        std::vector<std::string> misses;
        t::WorstTable worst;
        for (const t::Run& run : t::qwen4_full().runs) {
            if (run.mode == t::Mode::PerLayer) {
                const t::PerLayerResult r = t::per_layer(*ls, run);
                CHECK_FALSE(r.buckets.empty());
                CHECK_FALSE(r.sets.empty());
                misses.insert(misses.end(), r.misses.begin(), r.misses.end());
                worst.merge(r.worst);
            } else {
                const t::FreeResult r = t::free(*ls, run);
                CHECK_FALSE(r.phases.empty());
                misses.insert(misses.end(), r.misses.begin(), r.misses.end());
                worst.merge(r.worst);
            }
        }
        report("qwen4_layers_full", misses, worst);
    }

    TEST_CASE("qwen4_jump: --position-fill jump zeroes the Session's QSA rows and a fused-router decode is finite") {
        // A jump computes nothing below P, but the QSA rows it leaves for the attention must be zeros, not device
        // memory: 0xFF bits in those rows read as non-finite values (the attention output and the next GDN layer go
        // non-finite and HotExpertFfn rejects the picks).
        const ttiom::test::TempDir tmp;
        ttiom::test::perf::TargetOptions opts;
        opts.context = 8'192;
        opts.out = tmp.path("");
        opts.router_fused = true;
        ttiom::test::perf::ForwardingMoe moe;
        ttiom::test::perf::Qwen4Target target(ttiom::test::require_path("TTIOM_MODEL"), opts);
        ttiom::dense::LayerStack& stack = target.open(opts, moe);
        constexpr std::int64_t P = 32;
        const std::vector<std::int32_t> ids = target.tokens(P + 1);
        const std::size_t bytes = target.rows_bytes(0, P);
        stack.write_rows(0, 0, P, std::vector<std::byte>(bytes, std::byte{0xFF}));
        target.jump(0, P, std::span<const std::int32_t>(ids).first(P));
        std::vector<std::byte> rows(bytes);
        stack.read_rows(0, 0, P, rows);
        CHECK(std::all_of(rows.begin(), rows.end(), [](std::byte b) { return b == std::byte{0}; }));
        const ttiom::dense::Step step{
            ttiom::dense::Mode::Decode,
            std::span<const std::int32_t>(ids).subspan(P, 1),
            P,
            ttiom::dense::Logits::Last};
        stack.run(step);
        const std::span<const float> logits = stack.logits();
        REQUIRE_FALSE(logits.empty());
        CHECK(std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }));
    }
}

namespace {

class VariantRecorder final : public ttiom::dense::MoeHook {
public:
    explicit VariantRecorder(ttiom::dense::MoeHook& inner) : inner_(inner) {}

    struct LayerRecord {
        int distinct = 0;
        int variant = 0;
    };

    void clear() { records_.clear(); }
    const std::map<int, LayerRecord>& records() const { return records_; }

    void prepare(const ttiom::dense::Context& c) override { inner_.prepare(c); }
    void begin(const ttiom::dense::Step& s) override { inner_.begin(s); }
    void end(const ttiom::dense::Step& s) override { inner_.end(s); }
    int variants(int layer) const override { return inner_.variants(layer); }
    bool fused_l1_in() const override { return inner_.fused_l1_in(); }
    bool fused_l1_out() const override { return inner_.fused_l1_out(); }
    bool supports_concurrent_shared(int layer, int variant) const override {
        return inner_.supports_concurrent_shared(layer, variant);
    }
    bool prefers_route_topk_shared(int layer, int variant) const override {
        return inner_.prefers_route_topk_shared(layer, variant);
    }
    int route(const ttiom::dense::MoeInput& in) override {
        std::set<std::int32_t> uniq(in.picks.begin(), in.picks.end());
        const int v = inner_.route(in);
        records_[in.layer] = LayerRecord{.distinct = static_cast<int>(uniq.size()), .variant = v};
        return v;
    }
    void hot(const ttiom::dense::MoeDeviceInput& in) override { inner_.hot(in); }
    void cold(const ttiom::dense::MoeInput& in) override { inner_.cold(in); }
    void cold_sum(const ttiom::dense::MoeInput& in) override { inner_.cold_sum(in); }
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override { inner_.combine(in, out); }
    void copy_hot(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override { inner_.copy_hot(in, out); }
    bool is_fast_path(int layer) const override { return inner_.is_fast_path(layer); }
    void device_routed(int layer) override { inner_.device_routed(layer); }
    const ttnn::Tensor* picks_out_tensor() const override { return inner_.picks_out_tensor(); }
    std::optional<ttiom::dense::FastPathBindings> fast_path_bindings(int layer, int variant = 1) const override {
        return inner_.fast_path_bindings(layer, variant);
    }
    void enqueue_picks(std::uint64_t mask) override { inner_.enqueue_picks(mask); }
    void cq0_finished() override { inner_.cq0_finished(); }
    void drain_pending() override { inner_.drain_pending(); }
    bool drafter_step_begin(bool want) override { return inner_.drafter_step_begin(want); }
    void drafter_enqueue_picks(int session, std::uint64_t pos) override { inner_.drafter_enqueue_picks(session, pos); }
    std::optional<ttiom::dense::ExpertCacheCapacity> expert_cache_capacity() const override {
        return inner_.expert_cache_capacity();
    }

private:
    ttiom::dense::MoeHook& inner_;
    std::map<int, LayerRecord> records_;
};

}  // namespace

TEST_SUITE("wide_compact") {
    TEST_CASE("qwen4_moe_wide_compact: 1x4 Score Window and 4x4 step use compact buckets and equal scan bitwise") {
        // Real Qwen4 weights, all 10,240 experts Hot, traced replay on, 4 Sessions at DeviceConfig's 256 MiB trace
        // region: 1x4 Score Window and 4x4 step report bucket variants (> 1 where distinct > 8) and produce logits
        // bitwise equal to the same step forced onto the scan.
        std::unique_ptr<ttiom::test::TempDir> tmp;
        std::unique_ptr<ttiom::test::moe::MoeStepKit> kit;
        std::unique_ptr<VariantRecorder> recorder;
        t::FullStackOptions fo{
            .sessions = 4,
            .context_length = 4'096,
            .chunk_tokens = 2'048,
            .replay = true,
        };
        fo.moe = [&](const ttiom::GgufSet& model) -> ttiom::dense::MoeHook& {
            const ttiom::dense::Config shape_cfg{};
            const ttiom::moe::MoeShape shape =
                ttiom::models::qwen4::Recipe(model, shape_cfg, ttiom::models::qwen4::Precision::parse(shape_cfg.fp32))
                    .moe_shape();
            tmp = std::make_unique<ttiom::test::TempDir>();
            ttiom::test::moe::MoeStepOptions mo;
            // Asserts bitwise equality against LoFi ScopedForceScan (legacy path only).
            mo.moe.fused_experts = false;
            mo.placement.profile.shipped = ttiom::test::moe::write_uniform_profile(
                tmp->path("WIDE-COMPACT-uniform.profile"), shape.backbone_layers, shape.experts, shape.k);
            kit = ttiom::test::moe::kit_or_skip(model, shape, mo);
            recorder = std::make_unique<VariantRecorder>(kit->step());
            return *recorder;
        };
        t::FullStack fs(fo);
        kit->step().load_initial_experts(true);

        const ttiom::dense::TraceStats& traces = fs.traces();
        traces.print_summary(std::cout);
        CHECK(traces.bytes.size() == 162);
        CHECK(traces.region_bytes == ttiom::dense::DeviceConfig{}.trace_region_bytes);
        CHECK(3 * traces.total_bytes <= 2 * traces.region_bytes);

        const auto check_step = [&](const char* label, const ttiom::dense::Step& step) {
            CAPTURE(label);
            t::clear_sessions(fs);
            recorder->clear();
            fs.stack().run(step);
            const std::map<int, VariantRecorder::LayerRecord> bucket_rec = recorder->records();
            const std::vector<float> bucket_logits(fs.stack().logits().begin(), fs.stack().logits().end());

            REQUIRE(bucket_rec.size() == 40);
            int min_distinct = 1000, max_distinct = 0, gt1 = 0;
            std::map<int, int> variant_hist;
            for (const auto& [layer, rec] : bucket_rec) {
                CAPTURE(layer);
                CAPTURE(rec.distinct);
                CAPTURE(rec.variant);
                min_distinct = std::min(min_distinct, rec.distinct);
                max_distinct = std::max(max_distinct, rec.distinct);
                ++variant_hist[rec.variant];
                CHECK(rec.variant >= 1);
                if (rec.distinct > 8) {
                    CHECK(rec.variant > 1);
                    ++gt1;
                }
            }
            CHECK(gt1 > 0);
            std::cout << "wide_compact " << label << ": distinct [" << min_distinct << ", " << max_distinct
                      << "], variants:";
            for (const auto& [v, c] : variant_hist) {
                std::cout << " v" << v << "=" << c;
            }
            std::cout << "\n";

            t::clear_sessions(fs);
            recorder->clear();
            {
                ttiom::devexp::testing::ScopedForceScan force;
                fs.stack().run(step);
            }
            const std::map<int, VariantRecorder::LayerRecord> scan_rec = recorder->records();
            const std::vector<float> scan_logits(fs.stack().logits().begin(), fs.stack().logits().end());
            REQUIRE(scan_rec.size() == 40);
            for (const auto& [layer, rec] : scan_rec) {
                CAPTURE(layer);
                CHECK(rec.variant == 0);
            }
            REQUIRE(bucket_logits.size() == scan_logits.size());
            // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact logits wanted
            CHECK(std::memcmp(bucket_logits.data(), scan_logits.data(), bucket_logits.size() * sizeof(float)) == 0);
        };

        // 1. Score Window of 1 Session x 4 rows.
        {
            std::vector<std::int32_t> toks;
            for (int i = 0; i < 4; ++i) {
                toks.push_back(t::token(1, i));
            }
            ttiom::dense::Step s{};
            s.mode = ttiom::dense::Mode::Score;
            s.tokens = toks;
            s.start_pos = 0;
            s.logits = ttiom::dense::Logits::All;
            check_step("1x4 Score Window", s);
        }

        // 2. 32-row step of 4 Sessions x 4 rows.
        {
            std::vector<std::int32_t> toks;
            std::vector<std::int32_t> sessions;
            std::vector<std::int64_t> positions;
            std::vector<ttiom::dense::Mode> modes;
            for (int sess = 0; sess < 4; ++sess) {
                for (int i = 0; i < 4; ++i) {
                    toks.push_back(t::token(sess + 1, i));
                    sessions.push_back(sess);
                    positions.push_back(i);
                    modes.push_back(ttiom::dense::Mode::Score);
                }
            }
            ttiom::dense::Step s{};
            s.mode = ttiom::dense::Mode::Score;
            s.tokens = toks;
            s.start_pos = 0;
            s.logits = ttiom::dense::Logits::All;
            s.sessions = sessions;
            s.positions = positions;
            s.modes = modes;
            check_step("4x4 multi-Session", s);
        }
    }
}
