// SPDX-License-Identifier: Apache-2.0

// Qwen's Engram device stage and conv history (ENGRAM/STAGE; src/model/dense/engram_add.cpp,
// engram_history.cpp) on the stage-test driver (support/driver.hpp) at layer 1: the stage run directly
// (program.slots().engram->run) on rows from a shared engram::EngramStage hook over GoldenEngramSource (or the
// production Lookup), fed golden `in`, in qwen4-fast's two s1 schedules; the history at the call ends against
// state/{R}, a restore from state/64, padding, two Sessions in one step, allocation, the production hook, and the
// stage without the Engram loaded (the hook and the call: support/stage_calls.hpp). Every number is printed with its
// c (bounds.hpp); no bound is loosened.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "conv_history.hpp"
#include "dense/runtime.hpp"
#include "device_fixture.hpp"
#include "driver.hpp"
#include "golden_engram_source.hpp"
#include "model/dense/engram_add.hpp"
#include "model/dense/engram_history.hpp"
#include "model/dense/program.hpp"
#include "model/model.hpp"
#include "stage_calls.hpp"
#include "ttiom/engram/engram.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
using ttiom::test::dense::device;
using ttiom::test::dense::expect_no_allocation;

constexpr int kLayer = t::kEngramLayer;
constexpr int kWide = q::EngramHistory::kWidth;
constexpr int kSlots = q::EngramHistory::kSlots;

const std::vector<std::string> kPoints = {
    "engram.key", "engram.query", "engram.value", "engram.gated", "engram.conv_in", "engram.out"};

// Layer 1 with the Engram weights and a history of 2 sets; and without the Engram (as qwen4_gr loads).
t::Fixture& engram_fixture() {
    return t::Fixture::get(
        {.layers = {kLayer}, .precision = std::nullopt, .top = false, .engram = true, .sessions = 2});
}
t::Fixture& plain_fixture() { return t::Fixture::get({.layers = {kLayer}, .precision = std::nullopt, .top = false}); }

q::EngramHistory& history(t::Fixture& f) {
    auto* h = dynamic_cast<q::EngramHistory*>(f.recipe().session_state().engram.get());
    REQUIRE(h != nullptr);
    return *h;
}

const std::vector<t::Schedule>& s1_schedules() {
    for (const t::Run& r : t::qwen4_fast().runs) {
        if (r.set == "s1") {
            return r.schedules;
        }
    }
    throw std::logic_error("qwen4-fast has no run of s1");
}

void finish() { tt::tt_metal::distributed::Finish(device().mesh_command_queue(0)); }

std::vector<float> read_history(t::Fixture& f) {
    finish();
    return t::read_floats(history(f).tensor());
}

void write_history(t::Fixture& f, std::vector<float> values) {
    ttnn::Tensor& h = history(f).tensor();
    ttnn::copy_to_device(ttnn::Tensor::from_vector(std::move(values), h.tensor_spec()), h);
    finish();
}

std::span<float> set_rows(std::vector<float>& all, int set) {
    return std::span(all).subspan(static_cast<std::size_t>(set) * kSlots * kWide, std::size_t{kSlots} * kWide);
}

// state/{R}'s engram.conv ([8192, 9], HF's order) into `set` in slot order; the other set's rows unchanged.
void restore_set(t::Fixture& f, const t::Golden& g, int set, std::int64_t R) {
    const t::HostTensor<float> hf = g.state(R, kLayer, "engram.conv");
    const std::vector<float> slots = t::hf_to_slots(hf.data, R, kWide);
    std::vector<float> all = read_history(f);
    std::copy(slots.begin(), slots.end(), set_rows(all, set).begin());
    write_history(f, std::move(all));
}

// The streams after the stage against golden in + engram.out, bounded by engram.out's c.
void check_streams(t::Driver& d, const t::Schedule& s, const std::map<std::string, t::Captured>& got) {
    const t::Captured& device_rows = got.at("attn.gr.in");
    const std::int64_t first = s.from_state, n = s.segments.back().end - first;
    t::HostTensor<float> in = d.golden().rows(kLayer, "in", first, n);
    const t::HostTensor<float> out = d.golden().rows(kLayer, "engram.out", first, n);
    for (std::size_t i = 0; i < in.data.size(); ++i) {
        in.data[i] += out.data[i];
    }
    std::vector<std::int64_t> positions(static_cast<std::size_t>(n));
    std::iota(positions.begin(), positions.end(), first);
    const t::Captured golden{.positions = positions, .values = in.data, .width = device_rows.width};
    for (const t::BucketResult& b : t::compare_buckets(d.report(), s, kLayer, "engram.out", device_rows, golden)) {
        MESSAGE("streams after the stage vs in + " << b.line);
        CHECK_FALSE(b.miss);
    }
}

// A set's history in HF's order at R against state/{R}'s engram.conv (no c in the report: the floor).
void check_history(t::Fixture& f, const t::Golden& g, int set, std::int64_t R) {
    std::vector<float> all = read_history(f);
    const std::span<float> rows = set_rows(all, set);
    const std::vector<float> hf = t::slots_to_hf(rows, R, kWide);
    const t::HostTensor<float> want = g.state(R, kLayer, "engram.conv");
    const ttiom::test::dense::Metrics m = ttiom::test::dense::compare(hf, want.data);
    const std::string line = t::report_line(
        "s1 L1 engram.conv set " + std::to_string(set) + " at R " + std::to_string(R), m, std::nullopt, t::kPointFloor);
    MESSAGE(line);
    CHECK(m.nonfinite_equal);
    CHECK(m.rel_l2 <= t::kPointFloor);
}

// The history rows of positions [R − 9, R) against golden engram.conv_in, in slot order; c is the report's prefill
// engram.conv_in (printed only: the bound is the floor).
void check_history_conv_in(t::Driver& d, t::Fixture& f, int set, std::int64_t R, const std::string& what) {
    const t::Golden& g = d.golden();
    std::vector<float> all = read_history(f);
    const std::span<float> rows = set_rows(all, set);
    std::vector<float> want(rows.size());
    for (std::int64_t p = R - kSlots; p < R; ++p) {
        const t::HostTensor<float> r = g.rows(kLayer, "engram.conv_in", p, 1);
        std::copy(r.data.begin(), r.data.end(), want.begin() + ((p % kSlots) * kWide));
    }
    const ttiom::test::dense::Metrics m =
        ttiom::test::dense::compare(std::vector<float>(rows.begin(), rows.end()), want);
    MESSAGE(t::report_line(
        what + " history vs conv_in [" + std::to_string(R - kSlots) + ", " + std::to_string(R) + ")",
        m,
        d.report().point(t::Mode::PerLayer, std::nullopt, kLayer, "engram.conv_in"),
        t::kPointFloor));
    CHECK(m.rel_l2 <= t::kPointFloor);
}

bool bitwise_equal(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<float> random_values(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

void schedule_case(std::size_t index, const std::vector<std::int64_t>& history_at) {
    t::Fixture& f = engram_fixture();
    t::Driver d(f, "s1", kLayer);
    t::GoldenEngramSource source;
    t::EngramHook hook(f, t::golden_engram_stage(source, d.golden()));
    const t::Schedule& s = s1_schedules().at(index);
    history(f).reset(0);
    const std::vector<std::int64_t>& state_at = d.golden().state_at();
    std::vector<std::int64_t> checked;
    const auto got = d.run(
        s,
        kPoints,
        [&](t::StepContext& c) {
            t::engram_call(hook, c);
            const std::int64_t end = c.first + c.rows;
            if (std::find(state_at.begin(), state_at.end(), end) != state_at.end()) {
                check_history(f, d.golden(), 0, end);
                checked.push_back(end);
            }
        },
        {"attn.gr.in"});
    CHECK(checked == history_at);
    t::expect_compared(d, got, s, kPoints);
    check_streams(d, s, got);
}

}  // namespace

TEST_CASE("engram: without the Engram loaded the stage allocates nothing and run throws") {
    t::Fixture& f = plain_fixture();
    CHECK(f.recipe().session_state().engram == nullptr);
    t::Driver d(f, "s1", kLayer);
    q::Program& program = d.program(t::kDecodeR);
    std::unique_ptr<q::EngramStage> stage;
    const std::size_t bytes =
        ttiom::dense::detail::measure(device(), [&] { stage = q::make_engram_add(program.env()); });
    CHECK(bytes == 0);
    const ttnn::Tensor& rows = program.buffers().e0;
    CHECK_THROWS_AS(stage->run(kLayer, rows), std::logic_error);
    const std::vector<std::int32_t> ids(4, 0);
    const ttiom::dense::Step step{
        .mode = ttiom::dense::Mode::Prefill, .tokens = ids, .start_pos = 0, .logits = ttiom::dense::Logits::Last};
    CHECK_NOTHROW(stage->tables(step, 0, program.env().tables));
    CHECK_THROWS_AS((void)program.env().tables.tensor("engram.tap1"), std::out_of_range);
}

TEST_CASE("engram: the history's sets, rows and reset") {
    t::Fixture& f = engram_fixture();
    q::EngramHistory& h = history(f);
    CHECK(h.sets() == 2);
    CHECK(h.first_row(1) == 9);
    CHECK(h.bytes_per_session() == 294912);
    CHECK(f.load_report().kv >= 2 * h.bytes_per_session());
    CHECK(h.tensor().logical_shape() == ttnn::Shape({1, 1, 18, 8192}));
    const std::vector<float> before = random_values(std::size_t{2} * kSlots * kWide, 7);
    write_history(f, before);
    h.reset(1);
    std::vector<float> after = read_history(f);
    std::vector<float> b = before;
    CHECK(bitwise_equal(set_rows(after, 0), set_rows(b, 0)));
    const std::span<float> one = set_rows(after, 1);
    CHECK(std::all_of(one.begin(), one.end(), [](float x) { return x == 0.0f; }));
    CHECK_THROWS_AS(h.reset(2), std::invalid_argument);
}

TEST_CASE("engram: s1 Chunk [0, 96) + Decode, golden rows") { schedule_case(0, {96, 104}); }
TEST_CASE("engram: s1 Rows32 [0, 64) + Score16 + Decode, golden rows") { schedule_case(1, {64, 96, 104}); }

TEST_CASE("engram: a restore from state/64 continues [64, 96) + Decode (GR/STAGES R1-2)") {
    t::Fixture& f = engram_fixture();
    const std::vector<t::Schedule> schedules = {
        {64, {{t::Shape::Chunk, 64, 96}, {t::Shape::Decode, 96, 104}}},
        {64, {{t::Shape::Score16, 64, 96}, {t::Shape::Decode, 96, 104}}}};
    for (const t::Schedule& s : schedules) {
        MESSAGE(
            "restore run: " << std::string(s.segments.front().shape == t::Shape::Chunk ? "Chunk" : "Score16")
                            << " [64, 96) + Decode [96, 104)");
        t::Driver d(f, "s1", kLayer);
        t::GoldenEngramSource source;
        t::EngramHook hook(f, t::golden_engram_stage(source, d.golden()));
        std::vector<std::int64_t> started;
        int steps = 0, steps_at_start = -1;
        d.on_start_state = [&](std::int64_t R) {
            started.push_back(R);
            steps_at_start = steps;
            history(f).reset(0);
            restore_set(f, d.golden(), 0, R);
        };
        d.before_step = [&](const ttiom::dense::Step&) { ++steps; };
        std::vector<std::int64_t> checked;
        const auto got = d.run(
            s,
            kPoints,
            [&](t::StepContext& c) {
                t::engram_call(hook, c);
                const std::int64_t end = c.first + c.rows;
                if (end == 96 || end == 104) {
                    check_history(f, d.golden(), 0, end);
                    checked.push_back(end);
                }
            },
            {"attn.gr.in"});
        CHECK(checked == std::vector<std::int64_t>{96, 104});
        CHECK(started == std::vector<std::int64_t>{64});
        CHECK(steps_at_start == 0);
        CHECK(steps == static_cast<int>(s.steps(t::kChunkR).size()));
        t::expect_compared(d, got, s, kPoints);
        check_streams(d, s, got);
    }
}

TEST_CASE("engram: a padded 32-row step changes only its own Session's slot") {
    t::Fixture& f = engram_fixture();
    t::Driver d(f, "s1", kLayer);
    t::GoldenEngramSource source;
    t::EngramHook hook(f, t::golden_engram_stage(source, d.golden()));
    const std::vector<float> before = random_values(std::size_t{2} * kSlots * kWide, 11);
    write_history(f, before);
    const std::vector<std::int32_t> ids = {d.golden().tokens().at(70)};
    const std::vector<std::int32_t> sessions = {1};
    const std::vector<std::int64_t> positions = {70};
    const ttiom::dense::Step step{
        .mode = ttiom::dense::Mode::Decode,
        .tokens = ids,
        .start_pos = 70,
        .logits = ttiom::dense::Logits::Last,
        .sessions = sessions,
        .positions = positions};
    d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) { t::engram_call(hook, c); });
    std::vector<float> after = read_history(f);
    std::vector<float> b = before;
    CHECK(bitwise_equal(set_rows(after, 0), set_rows(b, 0)));
    const int changed = kSlots + (70 % kSlots);
    for (int r = kSlots; r < 2 * kSlots; ++r) {
        CAPTURE(r);
        const auto row = [&](std::vector<float>& v) { return std::span(v).subspan(std::size_t(r) * kWide, kWide); };
        CHECK(bitwise_equal(row(after), row(b)) == (r != changed));
    }
}

TEST_CASE("engram: two Sessions in one 32-row step, a decode row and a score window") {
    t::Fixture& f = engram_fixture();
    t::Driver d(f, "s1", kLayer);
    t::GoldenEngramSource source;
    t::EngramHook hook(f, t::golden_engram_stage(source, d.golden()));
    const std::vector<std::int32_t>& all_ids = d.golden().tokens();
    // Session A (set 0): Decode at 96 from state/96. Session B (set 1): Score [64, 80) from state/64.
    std::vector<std::int32_t> ids = {all_ids.at(96)};
    std::vector<std::int32_t> sessions = {0};
    std::vector<std::int64_t> positions = {96};
    std::vector<ttiom::dense::Mode> modes = {ttiom::dense::Mode::Decode};
    for (std::int64_t p = 64; p < 80; ++p) {
        ids.push_back(all_ids.at(static_cast<std::size_t>(p)));
        sessions.push_back(1);
        positions.push_back(p);
        modes.push_back(ttiom::dense::Mode::Score);
    }
    history(f).reset(0);
    history(f).reset(1);
    restore_set(f, d.golden(), 0, 96);
    restore_set(f, d.golden(), 1, 64);
    const ttiom::dense::Step step{
        .mode = ttiom::dense::Mode::Decode,
        .tokens = ids,
        .start_pos = 96,
        .logits = ttiom::dense::Logits::Last,
        .sessions = sessions,
        .positions = positions,
        .modes = modes};
    const auto got = d.run_step(step, t::kDecodeR, {"engram.out"}, [&](t::StepContext& c) { t::engram_call(hook, c); });
    const t::Captured& out = got.at("engram.out");
    REQUIRE(out.positions == positions);
    const auto w = static_cast<std::size_t>(out.width);
    struct Part {
        const char* what;
        std::size_t first, rows;
        std::int64_t pos;
        t::Phase phase;
    };
    for (const Part& part :
         {Part{"Session A decode 96", 0, 1, 96, t::Phase::Decode},
          Part{"Session B score [64, 80)", 1, 16, 64, t::Phase::Prefill}}) {
        const std::span<const float> dev = std::span(out.values).subspan(part.first * w, part.rows * w);
        const t::HostTensor<float> g =
            d.golden().rows(kLayer, "engram.out", part.pos, static_cast<std::int64_t>(part.rows));
        const ttiom::test::dense::Metrics m = ttiom::test::dense::compare(dev, g.data);
        const std::optional<double> bound = t::point_bound(d.report(), part.phase, kLayer, "engram.out");
        const std::optional<t::CeilingPoint> c =
            part.phase == t::Phase::Prefill ? d.report().point(t::Mode::PerLayer, std::nullopt, kLayer, "engram.out")
                                            : d.report().decode_max(t::Mode::PerLayer, kLayer, "engram.out");
        MESSAGE(t::report_line(std::string("s1 L1 engram.out ") + part.what, m, c, bound));
        REQUIRE(bound.has_value());
        CHECK(m.rel_l2 <= *bound);
    }
    check_history_conv_in(d, f, 0, 97, "Session A");
    check_history_conv_in(d, f, 1, 80, "Session B");
}

TEST_CASE("engram: a chunk step and a 32-row step allocate nothing after the warm-up; the memory report") {
    t::Fixture& with = engram_fixture();
    t::Driver d(with, "s1", kLayer);
    t::GoldenEngramSource source;
    t::EngramHook hook(with, t::golden_engram_stage(source, d.golden()));
    history(with).reset(0);
    const std::span<const std::int32_t> ids(d.golden().tokens());
    for (const int R : {t::kChunkR, t::kDecodeR}) {
        CAPTURE(R);
        const int n = R == t::kChunkR ? 64 : 32;
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Prefill,
            .tokens = ids.subspan(0, static_cast<std::size_t>(n)),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::Last};
        q::Program& program = d.program(R);
        program.tables({&step, 1});
        program.write_tables(0);
        ttiom::dense::ShapeEnv& env = d.env(R);
        env.rows = n;
        ttiom::dense::PointSink* sink = env.points;
        env.points = nullptr;
        const ttnn::Tensor& rows = hook.rows(step, R);
        program.slots().engram->run(kLayer, rows);  // warm-up: compiles the programs
        expect_no_allocation(device(), [&] { program.slots().engram->run(kLayer, rows); });
        env.points = sink;
    }
    // The stage's scratch shows in program construction: with engram_fused=true (default), kv_out_ is [R, 10240]
    // fp32 (40,960 B/row) at R=32 (no X_/value_/A_/C_/tap_/gate_/conv_) and kv_out_ + X_ + value_ (81,920 B/row) at
    // R>32 — strictly smaller than the unfused scratch (139,264 B/row).
    t::Fixture& without = plain_fixture();
    for (const int R : {t::kDecodeR, t::kChunkR}) {
        CAPTURE(R);
        std::size_t bytes[2] = {0, 0};
        int i = 0;
        for (t::Fixture* f : {&with, &without}) {
            ttiom::dense::ShapeEnv env{.device = device(), .R = R, .config = f->config()};
            std::unique_ptr<q::Program> p;
            bytes[i++] = ttiom::dense::detail::measure(device(), [&] { p = f->recipe().program(env); });
        }
        MESSAGE(
            "program construction at R " << R << ": " << bytes[0] << " B with the Engram, " << bytes[1]
                                         << " B without");
        const std::size_t per_row = R == t::kDecodeR ? std::size_t{40960} : std::size_t{81920};
        CHECK(bytes[0] >= bytes[1] + (per_row * static_cast<std::size_t>(R)));
        CHECK(bytes[0] < bytes[1] + (std::size_t{139264} * static_cast<std::size_t>(R)));
    }
    MESSAGE("load report kv: " << with.load_report().kv << " B");
    CHECK(with.load_report().kv >= std::size_t{2} * history(with).bytes_per_session());
    // Layer 1 is GDN: the fixture without the Engram holds GdnState's sets, and no history.
    CHECK(without.recipe().session_state().engram == nullptr);
}

TEST_CASE("engram: the production hook over GgufSet and engram_policy, s1 Chunk [0, 64)") {
    t::Fixture& f = engram_fixture();
    t::Driver d(f, "s1", kLayer);
    const std::unique_ptr<ttiom::engram::HashPolicy> policy = q::engram_policy(f.gguf());
    REQUIRE(policy != nullptr);
    t::EngramHook hook(f, std::make_unique<ttiom::engram::EngramStage>(f.gguf(), *policy, ttiom::engram::Config{}));
    hook.stage().reset(0);
    history(f).reset(0);
    const t::Schedule s{0, {{t::Shape::Chunk, 0, 64}}};
    const auto got = d.run(s, {"engram.out"}, [&](t::StepContext& c) { t::engram_call(hook, c); });
    t::expect_compared(d, got, s, {"engram.out"});
}

TEST_CASE("engram: Verify Window + commit + hash seed + next step equals sequential decode bitwise") {
    t::Fixture& f = t::Fixture::get(
        {.layers = {kLayer}, .precision = std::nullopt, .top = false, .engram = true, .sessions = 2, .verify_rows = 4});
    REQUIRE(history(f).slots() == 12);
    t::Driver d(f, "s1", kLayer);
    const t::Golden& g = d.golden();
    const std::unique_ptr<ttiom::engram::HashPolicy> policy = q::engram_policy(f.gguf());
    REQUIRE(policy != nullptr);
    t::EngramHook hook(f, std::make_unique<ttiom::engram::EngramStage>(f.gguf(), *policy, ttiom::engram::Config{}));

    // Warm up both Sessions through [0, 12) sequentially on Session 0 and Session 1.
    const std::span<const std::int32_t> all = g.tokens();
    for (int s = 0; s < 2; ++s) {
        hook.stage().reset(s);
        history(f).reset(s);
        const std::vector<std::int32_t> sess(12, s);
        std::vector<std::int64_t> pos(12);
        std::vector<ttiom::dense::Mode> modes(12, ttiom::dense::Mode::Prefill);
        for (int i = 0; i < 12; ++i) {
            pos[static_cast<std::size_t>(i)] = i;
        }
        const ttiom::dense::Step pre{
            .mode = ttiom::dense::Mode::Prefill,
            .tokens = all.subspan(0, 12),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::Last,
            .sessions = sess,
            .positions = pos,
            .modes = modes};
        (void)d.run_step(pre, t::kDecodeR, {}, [&](t::StepContext& c) { t::engram_call(hook, c); });
    }

    // Sequential reference on Session 0: 1-row Decode at positions 12, 13, 14, 15, 16.
    std::vector<std::vector<float>> ref_out(5);
    for (int k = 0; k < 5; ++k) {
        const std::int64_t p = 12 + k;
        const std::vector<std::int32_t> id{all[static_cast<std::size_t>(p)]};
        const std::vector<std::int32_t> sess{0};
        const std::vector<std::int64_t> pos{p};
        const std::vector<ttiom::dense::Mode> modes{ttiom::dense::Mode::Decode};
        const ttiom::dense::Step dec{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = id,
            .start_pos = p,
            .logits = ttiom::dense::Logits::Last,
            .sessions = sess,
            .positions = pos,
            .modes = modes};
        ref_out[static_cast<std::size_t>(k)] =
            d.run_step(dec, t::kDecodeR, {"engram.out"}, [&](t::StepContext& c) { t::engram_call(hook, c); })
                .at("engram.out")
                .values;
    }

    // Session 1: Verify Window [12, 13, 14, 15] with wrong drafts at 14, 15; commit 2 (12, 13 kept) + seed hash
    // history; then Verify Window [14, 15, 16, 17] with wrong draft at 17; commit 3 (14, 15, 16 kept).
    {
        const std::vector<std::int32_t> toks{all[12], all[13], 999, 888};
        const std::vector<std::int32_t> sess{1, 1, 1, 1};
        const std::vector<std::int64_t> pos{12, 13, 14, 15};
        const std::vector<ttiom::dense::Mode> modes(4, ttiom::dense::Mode::Verify);
        const ttiom::dense::Step v1{
            .mode = ttiom::dense::Mode::Verify,
            .tokens = toks,
            .start_pos = 12,
            .logits = ttiom::dense::Logits::All,
            .sessions = sess,
            .positions = pos,
            .modes = modes};
        const t::Captured out = d.run_step(v1, t::kDecodeR, {"engram.out"}, [&](t::StepContext& c) {
                                     t::engram_call(hook, c);
                                 }).at("engram.out");
        const auto w = static_cast<std::size_t>(out.width);
        CHECK(bitwise_equal(std::span<const float>(out.values).subspan(0, w), ref_out[0]));
        CHECK(bitwise_equal(std::span<const float>(out.values).subspan(w, w), ref_out[1]));
        const std::array<std::int32_t, 2> tail{all[12], all[13]};
        hook.stage().seed(1, 14, tail);
    }
    {
        const std::vector<std::int32_t> toks{all[14], all[15], all[16], 777};
        const std::vector<std::int32_t> sess{1, 1, 1, 1};
        const std::vector<std::int64_t> pos{14, 15, 16, 17};
        const std::vector<ttiom::dense::Mode> modes(4, ttiom::dense::Mode::Verify);
        const ttiom::dense::Step v2{
            .mode = ttiom::dense::Mode::Verify,
            .tokens = toks,
            .start_pos = 14,
            .logits = ttiom::dense::Logits::All,
            .sessions = sess,
            .positions = pos,
            .modes = modes};
        const t::Captured out = d.run_step(v2, t::kDecodeR, {"engram.out"}, [&](t::StepContext& c) {
                                     t::engram_call(hook, c);
                                 }).at("engram.out");
        const auto w = static_cast<std::size_t>(out.width);
        CHECK(bitwise_equal(std::span<const float>(out.values).subspan(0, w), ref_out[2]));
        CHECK(bitwise_equal(std::span<const float>(out.values).subspan(w, w), ref_out[3]));
        CHECK(bitwise_equal(std::span<const float>(out.values).subspan(2 * w, w), ref_out[4]));
    }
}

TEST_CASE("engram: STREAM-REST BankOrder Reordered passes golden bounds, trace replay == eager, exact off is bitwise") {
    t::Fixture& f_reord = t::Fixture::get({
        .layers = {kLayer},
        .precision = std::nullopt,
        .top = false,
        .engram = true,
        .dense_stream = true,
        .dense_reordered = true,
    });
    t::Fixture& f_exact = t::Fixture::get({
        .layers = {kLayer},
        .precision = std::nullopt,
        .top = false,
        .engram = true,
        .dense_stream = true,
        .dense_reordered = false,
    });
    t::Fixture& f_legacy = t::Fixture::get({
        .layers = {kLayer},
        .precision = std::nullopt,
        .top = false,
        .engram = true,
        .dense_stream = false,
        .dense_reordered = false,
    });

    for (const char* w : {"layers.1.ple.kv_proj.weight"}) {
        CAPTURE(w);
        CHECK(f_reord.recipe().weights().plan(w).layout.kind == ttiom::dense::LayoutKind::BankOrder);
        CHECK(f_reord.recipe().weights().plan(w).layout.k_order == ttiom::dense::KOrder::Reordered);
        CHECK(f_exact.recipe().weights().plan(w).layout.kind == ttiom::dense::LayoutKind::Interleaved);
        CHECK(f_legacy.recipe().weights().plan(w).layout.kind == ttiom::dense::LayoutKind::Interleaved);
    }

    // 1. Golden bounds with BankOrder Reordered across Chunk, Score16 and Decode.
    {
        t::Driver d(f_reord, "s1", kLayer);
        const std::unique_ptr<ttiom::engram::HashPolicy> policy = q::engram_policy(f_reord.gguf());
        REQUIRE(policy != nullptr);
        t::EngramHook hook(
            f_reord, std::make_unique<ttiom::engram::EngramStage>(f_reord.gguf(), *policy, ttiom::engram::Config{}));
        hook.stage().reset(0);
        history(f_reord).reset(0);
        const t::Schedule s{0, {{t::Shape::Chunk, 0, 64}}};
        const auto got = d.run(s, {"engram.out"}, [&](t::StepContext& c) { t::engram_call(hook, c); });
        t::expect_compared(d, got, s, {"engram.out"});
    }

    // 2. dense_reordered=false matches dense_stream=false bitwise.
    {
        t::Driver de(f_exact, "s1", kLayer);
        t::Driver dl(f_legacy, "s1", kLayer);
        const auto run_one = [](t::Fixture& f, t::Driver& d) {
            const std::unique_ptr<ttiom::engram::HashPolicy> policy = q::engram_policy(f.gguf());
            REQUIRE(policy != nullptr);
            t::EngramHook hook(
                f, std::make_unique<ttiom::engram::EngramStage>(f.gguf(), *policy, ttiom::engram::Config{}));
            hook.stage().reset(0);
            history(f).reset(0);
            const std::span<const std::int32_t> toks(d.golden().tokens());
            const std::vector<std::int32_t> sess(4, 0);
            const std::vector<std::int64_t> pos{0, 1, 2, 3};
            const std::vector<ttiom::dense::Mode> modes(4, ttiom::dense::Mode::Decode);
            const ttiom::dense::Step step{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = toks.subspan(0, 4),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::Last,
                .sessions = sess,
                .positions = pos,
                .modes = modes};
            return d.run_step(step, t::kDecodeR, {"engram.out"}, [&](t::StepContext& c) { t::engram_call(hook, c); })
                .at("engram.out")
                .values;
        };
        CHECK(bitwise_equal(run_one(f_exact, de), run_one(f_legacy, dl)));
    }

    // 3. Metal trace capture + replay == eager with BankOrder Reordered at R=32.
    {
        t::Driver d(f_reord, "s1", kLayer);
        q::Program& p = d.program(t::kDecodeR);
        q::Buffers& b = p.buffers();
        d.env(t::kDecodeR).points = nullptr;
        const std::unique_ptr<ttiom::engram::HashPolicy> policy = q::engram_policy(f_reord.gguf());
        REQUIRE(policy != nullptr);
        t::EngramHook hook(
            f_reord, std::make_unique<ttiom::engram::EngramStage>(f_reord.gguf(), *policy, ttiom::engram::Config{}));
        const std::span<const std::int32_t> toks(d.golden().tokens());
        const std::vector<std::int32_t> sess(4, 0);
        const std::vector<std::int64_t> pos{0, 1, 2, 3};
        const std::vector<ttiom::dense::Mode> modes(4, ttiom::dense::Mode::Decode);
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = toks.subspan(0, 4),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::Last,
            .sessions = sess,
            .positions = pos,
            .modes = modes};
        p.tables({&step, 1});
        p.write_tables(0);
        hook.stage().reset(0);
        history(f_reord).reset(0);
        const ttnn::Tensor& rows = hook.rows(step, t::kDecodeR);
        t::StepContext ctx{.driver = d, .program = p, .step = step, .layer = kLayer, .first = 0, .rows = 4};
        ctx.write(b.streams, "in");
        p.slots().engram->run(kLayer, rows);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        const std::vector<float> eager = t::read_floats(b.streams);

        namespace trace = ttnn::operations::trace;
        history(f_reord).reset(0);
        ctx.write(b.streams, "in");
        const ttnn::MeshTraceId tid = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
        p.slots().engram->run(kLayer, rows);
        trace::end_trace_capture(&device(), tid, ttnn::QueueId(0));

        history(f_reord).reset(0);
        ctx.write(b.streams, "in");
        trace::execute_trace(&device(), tid, ttnn::QueueId(0), true);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        CHECK(bitwise_equal(t::read_floats(b.streams), eager));
        trace::release_trace(&device(), tid);
    }
}

TEST_CASE("engram: fused path (ops::engram_add + paired kv_proj) vs unfused parity, memory <= 1 MiB, trace == eager") {
    t::Fixture& f_fused = t::Fixture::get({
        .layers = {kLayer},
        .precision = std::nullopt,
        .top = false,
        .engram = true,
        .sessions = 1,
        .engram_fused = true,
    });
    t::Fixture& f_unfused = t::Fixture::get({
        .layers = {kLayer},
        .precision = std::nullopt,
        .top = false,
        .engram = true,
        .sessions = 1,
        .engram_fused = false,
    });

    // Weight memory growth <= 1 MiB (in fact 0 B: [2048, 10240] == [2048, 8192] + [2048, 2048]).
    const std::size_t w_fused = f_fused.load_report().weights;
    const std::size_t w_unfused = f_unfused.load_report().weights;
    MESSAGE("weights DRAM: fused=" << w_fused << " B, unfused=" << w_unfused << " B");
    CHECK(w_fused <= w_unfused + (std::size_t{1} << 20));
    CHECK_NOTHROW((void)f_fused.recipe().weights().plan("layers.1.ple.kv_proj.weight"));
    CHECK_THROWS_AS((void)f_fused.recipe().weights().plan("layers.1.ple.key_proj.weight"), std::out_of_range);
    CHECK_NOTHROW((void)f_unfused.recipe().weights().plan("layers.1.ple.key_proj.weight"));
    CHECK_NOTHROW((void)f_unfused.recipe().weights().plan("layers.1.ple.value_proj.weight"));

    // Run both fused (points == nullptr -> ops::engram_add) and unfused on R=32 (M_live=1 and M_live=4) and R=kChunkR.
    const auto run_no_points = [](t::Fixture& f, int R, int n_rows) {
        t::Driver d(f, "s1", kLayer);
        q::Program& p = d.program(R);
        q::Buffers& b = p.buffers();
        ttiom::dense::PointSink* saved = d.env(R).points;
        d.env(R).points = nullptr;
        const std::unique_ptr<ttiom::engram::HashPolicy> policy = q::engram_policy(f.gguf());
        REQUIRE(policy != nullptr);
        t::EngramHook hook(f, std::make_unique<ttiom::engram::EngramStage>(f.gguf(), *policy, ttiom::engram::Config{}));
        hook.stage().reset(0);
        history(f).reset(0);
        const std::span<const std::int32_t> toks(d.golden().tokens());
        const ttiom::dense::Step step{
            .mode = R == t::kDecodeR ? ttiom::dense::Mode::Decode : ttiom::dense::Mode::Prefill,
            .tokens = toks.subspan(0, static_cast<std::size_t>(n_rows)),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::Last};
        p.tables({&step, 1});
        p.write_tables(0);
        d.env(R).rows = n_rows;
        const ttnn::Tensor& rows = hook.rows(step, R);
        t::StepContext ctx{.driver = d, .program = p, .step = step, .layer = kLayer, .first = 0, .rows = n_rows};
        ctx.write(b.streams, "in");
        p.slots().engram->run(kLayer, rows);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        std::vector<float> out = t::read_floats(b.streams);
        out.resize(static_cast<std::size_t>(n_rows) * kWide);
        std::vector<float> hist = read_history(f);
        d.env(R).points = saved;
        return std::pair{std::move(out), std::move(hist)};
    };

    for (const auto& [R, n_rows] :
         std::vector<std::pair<int, int>>{{t::kDecodeR, 1}, {t::kDecodeR, 4}, {t::kChunkR, 64}}) {
        CAPTURE(R);
        CAPTURE(n_rows);
        const auto [out_f, hist_f] = run_no_points(f_fused, R, n_rows);
        const auto [out_u, hist_u] = run_no_points(f_unfused, R, n_rows);
        const ttiom::test::dense::Metrics mo = ttiom::test::dense::compare(out_f, out_u);
        const ttiom::test::dense::Metrics mh = ttiom::test::dense::compare(hist_f, hist_u);
        MESSAGE(
            "fused vs unfused R=" << R << " n=" << n_rows << " out rel_l2=" << mo.rel_l2
                                  << " hist rel_l2=" << mh.rel_l2);
        CHECK(mo.nonfinite_equal);
        CHECK(mo.rel_l2 <= 1e-5);
        CHECK(mh.nonfinite_equal);
        CHECK(mh.rel_l2 <= 1e-5);
    }

    // Metal trace capture + replay == eager on fused ops::engram_add at R=32 (M_live=1).
    {
        t::Driver d(f_fused, "s1", kLayer);
        q::Program& p = d.program(t::kDecodeR);
        q::Buffers& b = p.buffers();
        ttiom::dense::PointSink* saved = d.env(t::kDecodeR).points;
        d.env(t::kDecodeR).points = nullptr;
        const std::unique_ptr<ttiom::engram::HashPolicy> policy = q::engram_policy(f_fused.gguf());
        REQUIRE(policy != nullptr);
        t::EngramHook hook(
            f_fused, std::make_unique<ttiom::engram::EngramStage>(f_fused.gguf(), *policy, ttiom::engram::Config{}));
        const std::span<const std::int32_t> toks(d.golden().tokens());
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = toks.subspan(0, 1),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::Last};
        p.tables({&step, 1});
        p.write_tables(0);
        d.env(t::kDecodeR).rows = 1;
        hook.stage().reset(0);
        history(f_fused).reset(0);
        const ttnn::Tensor& rows = hook.rows(step, t::kDecodeR);
        t::StepContext ctx{.driver = d, .program = p, .step = step, .layer = kLayer, .first = 0, .rows = 1};
        ctx.write(b.streams, "in");
        p.slots().engram->run(kLayer, rows);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        const std::vector<float> eager = t::read_floats(b.streams);

        namespace trace = ttnn::operations::trace;
        history(f_fused).reset(0);
        ctx.write(b.streams, "in");
        const ttnn::MeshTraceId tid = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
        p.slots().engram->run(kLayer, rows);
        trace::end_trace_capture(&device(), tid, ttnn::QueueId(0));

        history(f_fused).reset(0);
        ctx.write(b.streams, "in");
        trace::execute_trace(&device(), tid, ttnn::QueueId(0), true);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        CHECK(bitwise_equal(t::read_floats(b.streams), eager));
        trace::release_trace(&device(), tid);
        d.env(t::kDecodeR).points = saved;
    }

    // 2-session batch (row 0 = Session 0, row 1 = Session 1, identical inputs & history): row 0 == row 1 bitwise.
    {
        t::Fixture& f2 = t::Fixture::get({
            .layers = {kLayer},
            .precision = std::nullopt,
            .top = false,
            .engram = true,
            .sessions = 2,
            .engram_fused = true,
        });
        t::Driver d(f2, "s1", kLayer);
        q::Program& p = d.program(t::kDecodeR);
        q::Buffers& b = p.buffers();
        ttiom::dense::PointSink* saved = d.env(t::kDecodeR).points;
        d.env(t::kDecodeR).points = nullptr;
        const std::unique_ptr<ttiom::engram::HashPolicy> policy = q::engram_policy(f2.gguf());
        REQUIRE(policy != nullptr);
        t::EngramHook hook(
            f2, std::make_unique<ttiom::engram::EngramStage>(f2.gguf(), *policy, ttiom::engram::Config{}));
        hook.stage().reset(0);
        hook.stage().reset(1);
        history(f2).reset(0);
        history(f2).reset(1);
        restore_set(f2, d.golden(), 0, 64);
        restore_set(f2, d.golden(), 1, 64);
        const std::span<const std::int32_t> toks(d.golden().tokens());
        const std::array<std::int32_t, 2> tail{toks[62], toks[63]};
        hook.stage().seed(0, 64, tail);
        hook.stage().seed(1, 64, tail);

        const std::vector<std::int32_t> step_toks{toks[64], toks[64]};
        const std::vector<std::int32_t> sess{0, 1};
        const std::vector<std::int64_t> pos{64, 64};
        const std::vector<ttiom::dense::Mode> modes{ttiom::dense::Mode::Decode, ttiom::dense::Mode::Decode};
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = step_toks,
            .start_pos = 64,
            .logits = ttiom::dense::Logits::Last,
            .sessions = sess,
            .positions = pos,
            .modes = modes};
        p.tables({&step, 1});
        p.write_tables(0);
        d.env(t::kDecodeR).rows = 2;
        const ttnn::Tensor& rows = hook.rows(step, t::kDecodeR);
        t::HostTensor<float> in_row = d.golden().rows(kLayer, "in", 64, 1);
        t::HostTensor<float> in2;
        in2.shape = {2, kWide};
        in2.data.reserve(static_cast<std::size_t>(2) * kWide);
        in2.data.insert(in2.data.end(), in_row.data.begin(), in_row.data.end());
        in2.data.insert(in2.data.end(), in_row.data.begin(), in_row.data.end());
        t::StepContext ctx{.driver = d, .program = p, .step = step, .layer = kLayer, .first = 64, .rows = 2};
        ctx.write(b.streams, in2);
        p.slots().engram->run(kLayer, rows);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        const std::vector<float> out = t::read_floats(b.streams);
        CHECK(bitwise_equal(
            std::span<const float>(out).subspan(0, kWide), std::span<const float>(out).subspan(kWide, kWide)));
        std::vector<float> hist = read_history(f2);
        CHECK(bitwise_equal(set_rows(hist, 0), set_rows(hist, 1)));
        d.env(t::kDecodeR).points = saved;
    }
}
