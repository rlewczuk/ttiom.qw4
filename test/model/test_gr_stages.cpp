// SPDX-License-Identifier: Apache-2.0

// GR's reads and writes (GR/STAGES; src/model/dense/gr.cpp) on the stage-test driver (support/driver.hpp),
// fed refdata-qwen4's golden inputs at qwen4-fast's layers and schedules, against bounds.hpp's bounds with c printed;
// the embedding through segment A_0 with stand-ins; padding, allocation and chunk sets; the driver's own hazards
// (stand-ins' padding, widths, bucket misses). It uses what a sibling's cases use: the driver's public interface,
// Qwen's program.hpp (Buffers, Slots), and the dense test support's device() and expect_no_allocation.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "alloc_check.hpp"
#include "dense/metrics.hpp"
#include "dense/sampling.hpp"  // SampleReads, for head.sample
#include "device_fixture.hpp"
#include "driver.hpp"
#include "gr_cases.hpp"
#include "model/dense/program.hpp"
#include "model/bounds.hpp"
#include "model/ceiling_report.hpp"
#include "model/golden.hpp"
#include "temp_dir.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
using ttiom::test::dense::device;
using ttiom::test::dense::expect_no_allocation;

using ttiom::test::qwen4::gr::bitwise_equal;
using ttiom::test::qwen4::gr::fast;
using ttiom::test::qwen4::gr::fast_gr_points;
using ttiom::test::qwen4::gr::fast_run;
using ttiom::test::qwen4::gr::gr_points;
using ttiom::test::qwen4::gr::kBoundaryPoints;
using ttiom::test::qwen4::gr::kGrPoints;

// The four GR stages one after the other, each on golden inputs: the attention read from `in` (+ `engram.out` at the
// Engram layer), the attention write from `in`, `attn.y`, `attn.post`, the FFN read from `mid`, the FFN write from
// `mid`, `ffn.y`, `ffn.post`.
void gr_stages(t::StepContext& c) {
    q::Buffers& b = c.program.buffers();
    q::Slots& s = c.program.slots();
    const int L = c.layer;
    t::HostTensor<float> in = c.golden_padded("in");
    if (L == t::kEngramLayer) {
        const t::HostTensor<float> engram = c.golden_padded("engram.out");
        for (std::size_t i = 0; i < in.data.size(); ++i) {
            in.data[i] += engram.data[i];
        }
    }
    c.write(b.streams, in);
    s.gr_read_attn->run(L);
    c.write(b.attn_y, "attn.y");
    c.write(b.attn_post, "attn.post", t::post_map());
    s.gr_write_attn->run(L);
    c.point("mid", b.mid);
    c.write(b.mid, "mid");
    s.gr_read_ffn->run(L);
    c.write(b.ffn_y, "ffn.y");
    c.write(b.ffn_post, "ffn.post", t::post_map());
    s.gr_write_ffn->run(L);
    c.point("out", b.streams);
}

// `points` empty: the points the set selects at the layer (suite `full`'s layers outside qwen4-fast).
void gr_case(
    t::Fixture& f,
    const std::string& set,
    int layer,
    const std::vector<t::Schedule>& schedules,
    const std::vector<std::string>& points) {
    t::Driver d(f, set, layer);
    const std::vector<std::string> compared =
        points.empty() ? gr_points(d.golden(), layer, f.recipe().gr_fused()) : points;
    for (const t::Schedule& s : schedules) {
        d.run(s, compared, gr_stages);
    }
}

void gr_case(t::Fixture& f, const std::string& set, int layer) {
    gr_case(f, set, layer, fast_run(set).schedules, fast_gr_points(set, f.recipe().gr_fused()));
}

// qwen4-full's per-layer runs through gr_case.
void gr_full(bool hc) {
    t::Fixture& f = ttiom::test::qwen4::gr::full(hc);
    for (const t::Run& r : ttiom::test::qwen4::gr::full_per_layer_runs()) {
        for (const int layer : r.layers) {
            CAPTURE(r.set);
            CAPTURE(layer);
            gr_case(f, r.set, layer, r.schedules, {});
        }
    }
}

// 104 positions of 8 values each: the golden of the host bucket cases.
t::Captured decode_rows_golden() {
    t::Captured golden{.positions = {}, .values = {}, .width = 8};
    for (std::int64_t p = 0; p < 104; ++p) {
        golden.positions.push_back(p);
        for (int i = 0; i < 8; ++i) {
            golden.values.push_back(static_cast<float>(((p * 8 + i) % 13) - 6) + 0.5f);
        }
    }
    return golden;
}

// The Decode rows scaled by 1 + 2·b (b layer 0's Decode bound of attn.x, so the rel L2 is 2·b whatever c is), the
// Prefill rows exact: attn.x misses its bound in the Decode bucket only.
void decode_miss_only(const t::CeilingReport& report, const t::Schedule& schedule) {
    const std::optional<double> b = t::point_bound(report, t::Phase::Decode, 0, "attn.x");
    REQUIRE(b.has_value());
    const auto scale = static_cast<float>(1.0 + (2.0 * *b));
    const t::Captured golden = decode_rows_golden();
    t::Captured device = golden;
    for (std::size_t i = 0; i < device.positions.size(); ++i) {
        if (schedule.shape_at(device.positions[i]) == t::Shape::Decode) {
            for (std::size_t k = 0; k < 8; ++k) {
                device.values[(i * 8) + k] *= scale;
            }
        }
    }
    const std::vector<t::BucketResult> r = t::compare_buckets(report, schedule, 0, "attn.x", device, golden);
    REQUIRE(r.size() == 3);
    for (const t::BucketResult& b : r) {
        CAPTURE(b.line);
        REQUIRE(b.bound.has_value());
        CHECK(b.miss == (b.shape == t::Shape::Decode));
        CHECK(b.line.find("ceiling rel_l2") != std::string::npos);
    }
}

}  // namespace

TEST_CASE("driver: golden stand-ins round-trip through writes, pitch maps, probes and buckets") {
    t::Driver d(fast(), "s1", 0);
    const t::Schedule& schedule = fast_run("s1").schedules.at(1);  // Rows32, Score16, Decode at R 32
    q::Buffers& b = d.program(t::kDecodeR).buffers();
    auto post = t::golden_stage(d, "attn.post", b.attn_post, t::post_map());
    auto in = t::golden_stage(d, "in", b.streams);
    const auto got = d.run(
        schedule,
        {"attn.post"},
        [&](t::StepContext& c) {
            post->run(0);
            c.point("attn.post", b.attn_post, t::post_map());
            in->run(0);
            c.point("in", b.streams);
        },
        {"in"});
    for (const std::string point : {"attn.post", "in"}) {
        CAPTURE(point);
        const t::Captured& c = got.at(point);
        const std::int64_t first = c.positions.front();
        const auto n = static_cast<std::int64_t>(c.positions.size());
        const t::HostTensor<float> g = d.golden().rows(0, point, first, n);
        CHECK(c.positions.back() == first + n - 1);
        CHECK(bitwise_equal(c.values, g.data));
    }
}

TEST_CASE("driver: a value off golden in one bucket misses its bound there only (host)") {
    const t::CeilingReport report = t::CeilingReport::open("s1");
    const t::Schedule& schedule = fast_run("s1").schedules.at(1);
    SUBCASE("s1's report") { decode_miss_only(report, schedule); }
    SUBCASE("a report of c >= 0.025") {
        // STAGES review R1-7: a trimmed copy of s1's report, layer 0's attn.x only, one decode step's c at 0.03.
        const ttiom::test::TempDir tmp;
        const std::filesystem::path dir = tmp.path("reports/ceiling");
        std::filesystem::create_directories(dir);
        const std::filesystem::path real = t::refdata_qwen4_dir() / "reports" / "ceiling";
        std::filesystem::copy_file(real / "manifest.json", dir / "manifest.json");
        const nlohmann::json full = nlohmann::json::parse(std::ifstream(real / "s1.json"));
        nlohmann::json points = nlohmann::json::object();
        for (const auto& [phase, layers] : full.at("modes").at("per-layer").at("points").items()) {
            points[phase]["0"]["attn.x"] = layers.at("0").at("attn.x");
        }
        points.at("decode/03").at("0").at("attn.x").at("rel_l2") = 0.03;
        const nlohmann::json trimmed{
            {"set", "s1"}, {"modes", {{"per-layer", {{"points", points}}}, {"free", nlohmann::json::object()}}}};
        std::ofstream(dir / "s1.json") << trimmed.dump();
        decode_miss_only(t::CeilingReport::open("s1", tmp.path("")), schedule);
    }
    // A reported-only point is printed, never a miss.
    t::Captured golden = decode_rows_golden();
    const auto routed = t::compare_buckets(report, schedule, 0, "routed.out", golden, golden);
    CHECK_FALSE(routed.back().bound.has_value());
    CHECK_FALSE(routed.back().miss);
    CHECK(t::ceiling_precision("bf16") == q::Precision{});
    CHECK(t::ceiling_precision("bf16+fp32:hc,router") == q::Precision::parse("hc,router"));
    CHECK_THROWS_AS(t::ceiling_precision("fp32"), std::invalid_argument);
}

TEST_CASE("driver: a compare point the set does not hold is refused before any step") {
    const auto no_step = [](t::StepContext&) { FAIL("a step ran"); };
    t::Driver s1(fast(), "s1", 0);
    CHECK_THROWS_AS(s1.run(fast_run("s1").schedules.at(0), {"attn.gr.nope"}, no_step), std::invalid_argument);
    t::Driver l1(fast(), "l1", 3);
    CHECK_THROWS_AS(l1.run(fast_run("l1").schedules.at(0), {"attn.gr.norm"}, no_step), std::invalid_argument);
}

TEST_CASE("driver: a golden override reaches the buffer") {
    t::Driver d(fast(), "s1", 0);
    d.golden_overrides = {{"in", 0}};
    const t::Schedule& schedule = fast_run("s1").schedules.at(1);  // Rows32, Score16, Decode at R 32
    const auto got = d.run(
        schedule,
        {},
        [](t::StepContext& c) {
            q::Buffers& b = c.program.buffers();
            const std::size_t zeros = static_cast<std::size_t>(c.rows) * t::kHc * t::kDim;
            c.write(b.streams, t::HostTensor<float>{{c.rows, t::kHc * t::kDim}, std::vector<float>(zeros, 0.0f)});
            c.point("in", b.streams);  // the override writes golden in there
            c.point("out", b.streams);
        },
        {"out"});
    const t::Captured& out = got.at("out");
    const auto n = static_cast<std::int64_t>(out.positions.size());
    CHECK(n == 104);
    CHECK(bitwise_equal(out.values, d.golden().rows(0, "in", 0, n).data));
}

TEST_CASE("GR read and write: s1 layer 0") { gr_case(fast(), "s1", 0); }
TEST_CASE("GR read and write: s1 layer 1 (the read on in + engram.out)") { gr_case(fast(), "s1", 1); }
TEST_CASE("GR read and write: s1 layer 2") { gr_case(fast(), "s1", 2); }
TEST_CASE("GR read and write: s1 layer 3") { gr_case(fast(), "s1", 3); }
TEST_CASE("GR read and write: s1 layer 39") { gr_case(fast(), "s1", 39); }
TEST_CASE("GR read and write: l1 layer 3") { gr_case(fast(), "l1", 3); }
TEST_CASE("GR read and write: l1 layer 39") { gr_case(fast(), "l1", 39); }

TEST_CASE("GR fused R=32: s1 layer 0 boundary points, M_live=1..4, zero alloc, trace replay == eager") {
    t::Fixture& f = t::Fixture::get({.layers = {0}, .precision = std::nullopt, .top = true, .gr_fused = true});
    t::Driver d(f, "s1", 0);
    // 1. Observable boundary points on s1's R=32 schedule (Rows32 + Score16 + Decode).
    const std::vector<std::string> boundary_points = {"attn.x", "attn.post", "mid", "ffn.x", "ffn.post", "out"};
    d.run(fast_run("s1").schedules.at(1), boundary_points, gr_stages);

    // 2. Normal (points == nullptr) fused path at M_live = 1..4: zero dynamic allocation and trace replay == eager.
    q::Program& p = d.program(t::kDecodeR);
    q::Buffers& b = p.buffers();
    q::Slots& s = p.slots();
    d.env(t::kDecodeR).points = nullptr;
    const std::span<const std::int32_t> ids(d.golden().tokens());

    const auto run_fused_chain = [&] {
        s.gr_read_attn->run(0);
        s.gr_write_attn->run(0);
        s.gr_read_ffn->run(0);
        s.final_mix->run(q::kTopLayer);
    };

    // Warm up program caches before trace capture and alloc check.
    const ttiom::dense::Step warm_step{
        .mode = ttiom::dense::Mode::Decode,
        .tokens = ids.first(1),
        .start_pos = 0,
        .logits = ttiom::dense::Logits::Last};
    p.tables({&warm_step, 1});
    p.write_tables(0);
    run_fused_chain();
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

    expect_no_allocation(device(), [&] { run_fused_chain(); });
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

    // Capture one Metal trace and replay it across M_live = 1..4 without re-capturing.
    namespace trace = ttnn::operations::trace;
    const ttnn::MeshTraceId tid = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
    run_fused_chain();
    trace::end_trace_capture(&device(), tid, ttnn::QueueId(0));

    for (std::size_t m = 1; m <= 4; ++m) {
        CAPTURE(m);
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = ids.subspan(10, m),
            .start_pos = 10,
            .logits = ttiom::dense::Logits::Last};
        p.tables({&step, 1});
        p.write_tables(0);

        // Seed deterministic golden inputs for this step.
        t::StepContext ctx{
            .driver = d, .program = p, .step = step, .layer = 0, .first = 10, .rows = static_cast<int>(m)};
        ctx.write(b.streams, "in");
        ctx.write(b.attn_y, "attn.y");

        run_fused_chain();
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        const std::vector<float> eager_mid = t::read_floats(b.mid);
        const std::vector<float> eager_ffn_x = t::read_floats(b.ffn_x);
        const std::vector<float> eager_ffn_x32 = t::read_floats(b.ffn_x32);
        const std::vector<float> eager_ffn_post = t::read_floats(b.ffn_post);
        const std::vector<float> eager_final_x = t::read_floats(b.attn_x32);

        // Replay the same trace (only live_rows table changed, no host scalar in trace).
        ctx.write(b.streams, "in");
        ctx.write(b.attn_y, "attn.y");
        trace::execute_trace(&device(), tid, ttnn::QueueId(0), true);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

        const auto first_m = [&](const std::vector<float>& v, std::size_t width) {
            return std::span<const float>(v).first(m * width);
        };
        CHECK(bitwise_equal(first_m(t::read_floats(b.mid), t::kHc * t::kDim), first_m(eager_mid, t::kHc * t::kDim)));
        CHECK(bitwise_equal(first_m(t::read_floats(b.ffn_x), t::kDim), first_m(eager_ffn_x, t::kDim)));
        CHECK(bitwise_equal(first_m(t::read_floats(b.ffn_x32), t::kDim), first_m(eager_ffn_x32, t::kDim)));
        CHECK(bitwise_equal(first_m(t::read_floats(b.ffn_post), 128), first_m(eager_ffn_post, 128)));
        CHECK(bitwise_equal(first_m(t::read_floats(b.attn_x32), t::kDim), first_m(eager_final_x, t::kDim)));
    }
    trace::release_trace(&device(), tid);
}

TEST_CASE(
    "GR fused R=32: all 4 Backbone site classes, M_live=1..4, zero alloc, trace replay == eager, ffn.y fallback") {
    t::Fixture& f = fast();
    REQUIRE(f.recipe().gr_fused());
    const auto make_shared_y = [](const t::Golden& golden, int layer, std::int64_t first, int rows) {
        const t::HostTensor<float> out = golden.rows(layer, "shared.out", first, rows);
        const t::HostTensor<float> gate = golden.rows(layer, "shared.gate", first, rows);
        t::HostTensor<float> sy = out;
        for (int r = 0; r < rows; ++r) {
            const float g = 1.0f / (1.0f + std::exp(-gate.data[static_cast<std::size_t>(r)]));
            for (int c = 0; c < t::kDim; ++c) {
                sy.data[static_cast<std::size_t>((r * t::kDim) + c)] *= g;
            }
        }
        return sy;
    };

    const auto first_m = [](const std::vector<float>& v, std::size_t m, std::size_t width) {
        return std::span<const float>(v).first(m * width);
    };

    const auto check_close =
        [](std::string_view label, std::span<const float> got, const t::HostTensor<float>& want, double max_rel_l2) {
            CAPTURE(label);
            const ttiom::test::dense::Metrics met = ttiom::test::dense::compare(got, want.data);
            CAPTURE(met.rel_l2);
            CAPTURE(met.max_abs);
            CHECK(met.nonfinite_equal);
            CHECK(met.rel_l2 <= max_rel_l2);
        };

    // 1. All 4 decode-shape fused site classes with points == nullptr at M_live = 1..4:
    //    - Layer 0: NormOnly -> gr_down -> gr_up_mix
    //    - Layer 0 FFN -> Layer 1 Engram: WriteOnlyFfnCombine -> DRAM streams (+ engram) -> gr_read_attn(1) NormOnly
    //    - Layer 1 FFN -> Layer 2 attn: WriteNormFfnCombine -> gr_read_attn(2) (skips NormOnly)
    //    - Layer 39 FFN -> Segment H final_mix: WriteNormFfnCombine -> final_mix (skips NormOnly)
    {
        t::Driver d(f, "s1", 0);
        q::Program& p = d.program(t::kDecodeR);
        q::Buffers& b = p.buffers();
        q::Slots& s = p.slots();
        const std::span<const std::int32_t> ids(d.golden().tokens());
        d.env(t::kDecodeR).points = nullptr;

        // Helper: run all 4 fused site classes across M_live = 1..4 and verify against golden, zero alloc, and trace ==
        // eager.
        const auto run_l0_l1_engram = [&] {
            s.gr_read_attn->run(0);
            s.gr_write_attn->run(0);
            s.gr_read_ffn->run(0);
            s.gr_write_ffn->run(0);  // WriteOnlyFfnCombine -> DRAM streams
        };
        const auto run_l1_to_l2 = [&] {
            s.gr_read_attn->run(1);   // NormOnly on DRAM streams (+ engram)
            s.gr_write_attn->run(1);  // WriteNorm -> mid, L1 xn
            s.gr_read_ffn->run(1);    // skips NormOnly -> post_l1
            s.gr_write_ffn->run(1);   // WriteNormFfnCombine -> DRAM streams, L1 xn (L2 attn_norm)
            s.gr_read_attn->run(2);   // skips NormOnly -> attn_x32
        };
        const auto run_l39_to_final = [&] {
            // Seed L39 mid and L1 xn via gr_write_attn(39) with attn_y = 0, then gr_read_ffn(39) -> post_l1.
            s.gr_write_attn->run(39);
            s.gr_read_ffn->run(39);
            s.gr_write_ffn->run(39);         // WriteNormFfnCombine -> DRAM streams, L1 xn (top hc_norm)
            s.final_mix->run(q::kTopLayer);  // skips NormOnly -> attn_x32
        };

        // Warm up caches before alloc check and trace capture.
        const ttiom::dense::Step warm_step{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = ids.first(1),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::Last};
        p.tables({&warm_step, 1});
        p.write_tables(0);
        run_l0_l1_engram();
        run_l1_to_l2();
        run_l39_to_final();
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

        expect_no_allocation(device(), [&] {
            run_l0_l1_engram();
            run_l1_to_l2();
            run_l39_to_final();
        });
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

        // Capture one trace per site chain and replay across M_live = 1..4 without re-capturing.
        namespace trace = ttnn::operations::trace;
        const ttnn::MeshTraceId tid_l0 = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
        run_l0_l1_engram();
        trace::end_trace_capture(&device(), tid_l0, ttnn::QueueId(0));

        const ttnn::MeshTraceId tid_l12 = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
        run_l1_to_l2();
        trace::end_trace_capture(&device(), tid_l12, ttnn::QueueId(0));

        const ttnn::MeshTraceId tid_l39 = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
        run_l39_to_final();
        trace::end_trace_capture(&device(), tid_l39, ttnn::QueueId(0));

        for (std::size_t m = 1; m <= 4; ++m) {
            CAPTURE(m);
            const auto rows = static_cast<int>(m);
            const ttiom::dense::Step step{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = ids.subspan(10, m),
                .start_pos = 10,
                .logits = ttiom::dense::Logits::Last};
            p.tables({&step, 1});
            p.write_tables(0);

            // Site 1 & 2: Layer 0 -> WriteOnlyFfnCombine DRAM streams (matching golden L0 out).
            t::StepContext ctx0{.driver = d, .program = p, .step = step, .layer = 0, .first = 10, .rows = rows};
            const t::HostTensor<float> sy0 = make_shared_y(d.golden(), 0, 10, rows);
            const auto seed_l0 = [&] {
                ctx0.write(b.streams, "in");
                ctx0.write(b.attn_y, "attn.y");
                ctx0.write(b.routed, "routed.out");
                ctx0.write(b.shared_y, sy0);
            };
            seed_l0();
            run_l0_l1_engram();
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            const std::vector<float> eager_l0_out = t::read_floats(b.streams);
            check_close(
                "L0 out (WriteOnlyFfnCombine)",
                first_m(eager_l0_out, m, t::kHc * t::kDim),
                d.golden().rows(0, "out", 10, rows),
                1e-2);

            seed_l0();
            trace::execute_trace(&device(), tid_l0, ttnn::QueueId(0), true);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            CHECK(bitwise_equal(
                first_m(t::read_floats(b.streams), m, t::kHc * t::kDim), first_m(eager_l0_out, m, t::kHc * t::kDim)));

            // Site 3: Layer 1 (after Engram) -> WriteNormFfnCombine -> Layer 2 gr_read_attn (skipping NormOnly).
            t::StepContext ctx1{.driver = d, .program = p, .step = step, .layer = 1, .first = 10, .rows = rows};
            t::HostTensor<float> l1_in = d.golden().rows(1, "in", 10, rows);
            const t::HostTensor<float> l1_eng = d.golden().rows(1, "engram.out", 10, rows);
            for (std::size_t i = 0; i < l1_in.data.size(); ++i) {
                l1_in.data[i] += l1_eng.data[i];
            }
            const t::HostTensor<float> sy1 = make_shared_y(d.golden(), 1, 10, rows);
            const auto seed_l12 = [&] {
                ctx1.write(b.streams, l1_in);
                ctx1.write(b.attn_y, "attn.y");
                ctx1.write(b.routed, "routed.out");
                ctx1.write(b.shared_y, sy1);
            };
            seed_l12();
            run_l1_to_l2();
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            const std::vector<float> eager_l1_out = t::read_floats(b.streams);
            const std::vector<float> eager_l2_x32 = t::read_floats(b.attn_x32);
            check_close(
                "L1 out (WriteNormFfnCombine)",
                first_m(eager_l1_out, m, t::kHc * t::kDim),
                d.golden().rows(1, "out", 10, rows),
                1e-2);
            check_close(
                "L2 attn.x (skip NormOnly)",
                first_m(eager_l2_x32, m, t::kDim),
                d.golden().rows(2, "attn.x", 10, rows),
                1e-2);

            seed_l12();
            trace::execute_trace(&device(), tid_l12, ttnn::QueueId(0), true);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            CHECK(bitwise_equal(
                first_m(t::read_floats(b.streams), m, t::kHc * t::kDim), first_m(eager_l1_out, m, t::kHc * t::kDim)));
            CHECK(bitwise_equal(first_m(t::read_floats(b.attn_x32), m, t::kDim), first_m(eager_l2_x32, m, t::kDim)));

            // Site 4: Layer 39 FFN -> WriteNormFfnCombine -> DRAM streams + final_mix (skipping NormOnly).
            t::StepContext ctx39{.driver = d, .program = p, .step = step, .layer = 39, .first = 10, .rows = rows};
            const t::HostTensor<float> sy39 = make_shared_y(d.golden(), 39, 10, rows);
            const t::HostTensor<float> zero_y{{rows, t::kDim}, std::vector<float>(m * t::kDim, 0.0f)};
            const auto seed_l39 = [&] {
                ctx39.write(b.streams, "mid");
                ctx39.write(b.attn_y, zero_y);
                ctx39.write(b.routed, "routed.out");
                ctx39.write(b.shared_y, sy39);
            };
            seed_l39();
            run_l39_to_final();
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            const std::vector<float> eager_l39_out = t::read_floats(b.streams);
            const std::vector<float> eager_final_x = t::read_floats(b.attn_x32);
            check_close(
                "L39 out (WriteNormFfnCombine)",
                first_m(eager_l39_out, m, t::kHc * t::kDim),
                d.golden().rows(39, "out", 10, rows),
                1e-2);
            check_close(
                "final.x (skip NormOnly)",
                first_m(eager_final_x, m, t::kDim),
                d.golden().rows(t::kTop, "final.x", 10, rows),
                1e-2);

            seed_l39();
            trace::execute_trace(&device(), tid_l39, ttnn::QueueId(0), true);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            CHECK(bitwise_equal(
                first_m(t::read_floats(b.streams), m, t::kHc * t::kDim), first_m(eager_l39_out, m, t::kHc * t::kDim)));
            CHECK(bitwise_equal(first_m(t::read_floats(b.attn_x32), m, t::kDim), first_m(eager_final_x, m, t::kDim)));
        }
        trace::release_trace(&device(), tid_l0);
        trace::release_trace(&device(), tid_l12);
        trace::release_trace(&device(), tid_l39);
    }

    // 2. Program::ffn_tail skips ffn_combine when points == nullptr and captures ffn.y when points != nullptr.
    {
        t::Driver d39_nopoints(f, "s1", 39);
        const std::span<const std::int32_t> ids(d39_nopoints.golden().tokens());
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = ids.subspan(10, 2),
            .start_pos = 10,
            .logits = ttiom::dense::Logits::Last};
        const t::HostTensor<float> zero_y{{2, t::kDim}, std::vector<float>(2 * t::kDim, 0.0f)};
        const t::HostTensor<float> sy39 = make_shared_y(d39_nopoints.golden(), 39, 10, 2);

        // With points == nullptr: ffn_combine is skipped so b.ffn_y stays zero while b.streams and final.x match
        // golden.
        d39_nopoints.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
            q::Buffers& bb = c.program.buffers();
            q::Slots& ss = c.program.slots();
            auto* saved_points = c.driver.env(t::kDecodeR).points;
            c.driver.env(t::kDecodeR).points = nullptr;
            c.write(bb.streams, "mid");
            c.write(bb.attn_y, zero_y);
            ss.gr_write_attn->run(39);
            ss.gr_read_ffn->run(39);
            c.write(bb.shared_y, sy39);
            c.write(bb.ffn_y, zero_y);
            c.program.segment_h(c.driver.hooks(t::kDecodeR));
            c.driver.env(t::kDecodeR).points = saved_points;
        });
        q::Buffers& bb = d39_nopoints.program(t::kDecodeR).buffers();
        const std::vector<float> ffn_y_after = t::read_floats(bb.ffn_y);
        const auto ffn_y_rows = first_m(ffn_y_after, 2, t::kDim);
        CHECK(std::all_of(ffn_y_rows.begin(), ffn_y_rows.end(), [](float v) { return v == 0.0f; }));
        check_close(
            "segment_h L39 out",
            first_m(t::read_floats(bb.streams), 2, t::kHc * t::kDim),
            d39_nopoints.golden().rows(39, "out", 10, 2),
            1e-2);
        check_close(
            "segment_h final.x",
            first_m(t::read_floats(bb.attn_x32), 2, t::kDim),
            d39_nopoints.golden().rows(t::kTop, "final.x", 10, 2),
            1e-2);
    }
    {
        // With points != nullptr: ffn_combine runs and ffn.y + out are captured cleanly.
        t::Driver d39(f, "s1", 39);
        const std::span<const std::int32_t> ids(d39.golden().tokens());
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = ids.subspan(10, 2),
            .start_pos = 10,
            .logits = ttiom::dense::Logits::Last};
        const t::HostTensor<float> sy39 = make_shared_y(d39.golden(), 39, 10, 2);
        const auto got = d39.run_step(step, t::kDecodeR, {"ffn.y", "out"}, [&](t::StepContext& c) {
            q::Buffers& bb = c.program.buffers();
            c.write(bb.mid, "mid");
            c.write(bb.ffn_post, "ffn.post", t::post_map());
            c.write(bb.shared_y, sy39);
            c.program.ffn_tail_last(c.driver.hooks(t::kDecodeR));
        });
        check_close("ffn.y fallback", got.at("ffn.y").values, d39.golden().rows(39, "ffn.y", 10, 2), 1e-2);
        check_close("out fallback", got.at("out").values, d39.golden().rows(39, "out", 10, 2), 1e-2);
    }
}

TEST_CASE("GR fused R=512 and R=32: s1 layer 0 and l1 layer 3 boundary points, zero alloc") {
    t::Fixture& f = t::Fixture::get({.layers = {0, 3}, .precision = std::nullopt, .top = true, .gr_fused = true});
    gr_case(f, "s1", 0);
    gr_case(f, "l1", 3);

    t::Driver d(f, "s1", 0);
    q::Slots& s = d.program(t::kChunkR).slots();
    d.env(t::kChunkR).points = nullptr;
    for (q::Stage* stage :
         {s.gr_read_attn.get(), s.gr_write_attn.get(), s.gr_read_ffn.get(), s.gr_write_ffn.get(), s.final_mix.get()}) {
        const int layer = (stage == s.final_mix.get()) ? q::kTopLayer : 0;
        stage->run(layer);
        expect_no_allocation(device(), [&] { stage->run(layer); });
    }
}

TEST_CASE("GR unfused (gr_fused=false): internal .gr. points on s1 layer 0") {
    t::Fixture& f = t::Fixture::get({.layers = {0}, .precision = std::nullopt, .top = true, .gr_fused = false});
    REQUIRE_FALSE(f.recipe().gr_fused());
    gr_case(f, "s1", 0, fast_run("s1").schedules, kGrPoints);
}

TEST_CASE("GR read and write at Precision{} (hc off): s1 layer 0; the head without the top throws") {
    t::Fixture& f = t::Fixture::get({.layers = {0}, .precision = q::Precision{}, .top = false});
    t::Driver d(f, "s1", 0);
    d.run(fast_run("s1").schedules.at(0), kGrPoints, gr_stages);

    // This fixture leaves the top out: each head method throws naming the weight, at both shapes.
    const std::span<const std::int32_t> ids(d.golden().tokens());
    const ttiom::dense::Step step{
        .mode = ttiom::dense::Mode::Prefill,
        .tokens = ids.first(1),
        .start_pos = 0,
        .logits = ttiom::dense::Logits::Last};
    for (const int R : {t::kDecodeR, t::kChunkR}) {
        CAPTURE(R);
        ttiom::dense::HeadStage& head = d.program(R).head();
        const auto names_top = [](const std::function<void()>& call) {
            try {
                call();
                FAIL("the head did not throw");
            } catch (const std::logic_error& e) {
                const std::string what = e.what();
                CHECK(what.find("lm_head.weight") != std::string::npos);
                CHECK(what.find("top") != std::string::npos);
            }
        };
        names_top([&] { head.run(q::kTopLayer); });
        names_top([&] { (void)head.logits(step); });
        names_top([&] { head.sample({}, {}, {}); });
        names_top([&] { head.warm(); });
    }
}

TEST_CASE("GR: a valid row's points do not depend on the padded rows") {
    for (const int layer : {0, 39}) {
        CAPTURE(layer);
        t::Driver d(fast(), "s1", layer);
        const std::span<const std::int32_t> ids(d.golden().tokens());
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Prefill,
            .tokens = ids.subspan(40, 5),
            .start_pos = 40,
            .logits = ttiom::dense::Logits::Last};
        const auto& pts = fast().recipe().gr_fused() ? kBoundaryPoints : kGrPoints;
        const auto zeros = d.run_step(step, t::kDecodeR, pts, gr_stages, t::Padding::zeros);
        const auto others = d.run_step(step, t::kDecodeR, pts, gr_stages, t::Padding::golden_rows);
        for (const std::string& p : pts) {
            CAPTURE(p);
            CHECK(zeros.at(p).positions == others.at(p).positions);
            CHECK(bitwise_equal(zeros.at(p).values, others.at(p).values));
        }
    }
}

// GR/STAGES review R1-8: the stand-ins pad as the step's Padding says, with the rows of their own layer.
TEST_CASE("driver: stand-ins pad with golden rows under Padding::golden_rows, zeros under Padding::zeros") {
    t::Driver d(fast(), "s1", 0);
    const std::span<const std::int32_t> ids(d.golden().tokens());
    constexpr int kRows = 5;
    constexpr std::int64_t kFirst = 40;
    constexpr int kPad = t::kDecodeR - kRows;
    const ttiom::dense::Step step{
        .mode = ttiom::dense::Mode::Prefill,
        .tokens = ids.subspan(static_cast<std::size_t>(kFirst), kRows),
        .start_pos = kFirst,
        .logits = ttiom::dense::Logits::Last};
    q::Buffers& b = d.program(t::kDecodeR).buffers();
    auto ffn_y = t::golden_stage(d, "ffn.y", b.ffn_y);
    const auto stand_ins = [&](t::StepContext& c) {
        ffn_y->run(c.layer);
        d.test_hooks().combine({.layer = c.layer, .x = b.ffn_x}, b.routed);
    };
    for (const std::string point : {"ffn.y", "routed.out"}) {
        REQUIRE(d.golden().holds(0, point, kFirst + kRows, kPad));
    }
    // fp32 buffers: the rows come back exactly.
    const auto padded = [&](const ttnn::Tensor& t) {
        const std::vector<float> v = t::read_floats(t);
        const std::size_t w = v.size() / t::kDecodeR;
        return std::vector<float>(v.begin() + static_cast<std::ptrdiff_t>(kRows * w), v.end());
    };
    d.run_step(step, t::kDecodeR, {}, stand_ins, t::Padding::golden_rows);
    CHECK(bitwise_equal(padded(b.ffn_y), d.golden().rows(0, "ffn.y", kFirst + kRows, kPad).data));
    CHECK(bitwise_equal(padded(b.routed), d.golden().rows(0, "routed.out", kFirst + kRows, kPad).data));
    d.run_step(step, t::kDecodeR, {}, stand_ins, t::Padding::zeros);
    for (const ttnn::Tensor* t : {&b.ffn_y, &b.routed}) {
        const std::vector<float> v = padded(*t);
        CHECK(std::all_of(v.begin(), v.end(), [](float x) { return x == 0.0f; }));
    }
}

// GR/HEAD review R1-6: a one-row point no position holds keeps the width EagerMode read (no guess from the step's
// rows).
TEST_CASE("driver: a one-row point no position holds comes back as one row of its width") {
    t::Driver d(fast(), "s1", 0);
    constexpr int kRows = 32;
    constexpr int kWidth = 64;
    const std::span<const std::int32_t> ids(d.golden().tokens());
    const ttiom::dense::Step step{
        .mode = ttiom::dense::Mode::Prefill,
        .tokens = ids.first(kRows),
        .start_pos = 0,
        .logits = ttiom::dense::Logits::Last};
    REQUIRE_FALSE(d.golden().holds(0, "driver.one_row", 0, 1));
    ttnn::Tensor one = ttnn::zeros(
        ttnn::Shape({1, 1, kRows, kWidth}),
        ttnn::DataType::BFLOAT16,
        ttnn::Layout::TILE,
        std::ref(device()),
        tt::tt_metal::MemoryConfig{});
    std::vector<float> values;
    for (int i = 0; i < kRows * kWidth; ++i) {
        values.push_back(static_cast<float>((i % 37) - 18) * 0.5f);  // bf16-exact
    }
    const auto got = d.run_step(step, t::kDecodeR, {"driver.one_row"}, [&](t::StepContext& c) {
        c.write(one, t::HostTensor<float>{{kRows, kWidth}, values});
        c.driver.env(t::kDecodeR).points->at_point("driver.one_row", c.layer, one, 1, nullptr);
    });
    const t::Captured& row = got.at("driver.one_row");
    CHECK(row.positions == std::vector<std::int64_t>{kRows - 1});
    CHECK(row.width == kWidth);
    CHECK(bitwise_equal(row.values, std::span<const float>(values).first(kWidth)));
}

TEST_CASE("GR: a second run of each stage allocates nothing (R 32 and 512)") {
    t::Driver d(fast(), "s1", 0);
    for (const int R : {t::kDecodeR, t::kChunkR}) {
        CAPTURE(R);
        q::Slots& s = d.program(R).slots();
        d.env(R).points = nullptr;
        for (q::Stage* stage :
             {s.gr_read_attn.get(), s.gr_write_attn.get(), s.gr_read_ffn.get(), s.gr_write_ffn.get()}) {
            stage->run(0);
            expect_no_allocation(device(), [&] { stage->run(0); });
        }
    }
}

TEST_CASE("GR: with chunk set 1 bound, the stages write set 1's mid, ffn_x, ffn_x32, ffn_post; set 0 keeps its own") {
    t::Driver d(fast(), "s1", 0);
    q::Program& program = d.program(t::kChunkR);
    q::Buffers& b = program.buffers();
    const std::span<const std::int32_t> ids(d.golden().tokens());
    const auto step_at = [&](std::int64_t first) {
        return ttiom::dense::Step{
            .mode = ttiom::dense::Mode::Prefill,
            .tokens = ids.subspan(static_cast<std::size_t>(first), 32),
            .start_pos = first,
            .logits = ttiom::dense::Logits::Last};
    };
    const auto run = [&](std::int64_t first) {
        const ttiom::dense::Step step = step_at(first);
        d.run_step(step, t::kChunkR, {}, [](t::StepContext& c) {
            q::Buffers& bb = c.program.buffers();
            q::Slots& s = c.program.slots();
            c.write(bb.streams, "in");
            c.write(bb.attn_y, "attn.y");
            c.write(bb.attn_post, "attn.post", t::post_map());
            s.gr_write_attn->run(c.layer);
            s.gr_read_ffn->run(c.layer);
        });
        return std::vector<std::vector<float>>{
            t::read_floats(b.mid), t::read_floats(b.ffn_x), t::read_floats(b.ffn_x32), t::read_floats(b.ffn_post)};
    };
    const auto sb = run(0);
    const auto sa = run(32);
    REQUIRE(sa != sb);
    program.add_chunk_sets(1);
    program.bind_chunk(1);
    CHECK(run(0) == sb);
    program.bind_chunk(0);
    const std::vector<std::vector<float>> set0{
        t::read_floats(b.mid), t::read_floats(b.ffn_x), t::read_floats(b.ffn_x32), t::read_floats(b.ffn_post)};
    CHECK(set0 == sa);
}

TEST_CASE("A_0, B_0 and A_1's FFN tail with stand-ins: E0 into in bitwise, layer 0's GR points within bounds") {
    t::Driver d(fast(), "s1", 0);
    t::stand_ins(d, t::kDecodeR);
    t::stand_ins(d, t::kChunkR);
    const auto segments = [](t::StepContext& c) {
        ttiom::dense::SegmentHooks& hooks = c.driver.hooks(c.program.env().R);
        c.write_e0();
        c.program.segment_a(0, hooks);
        c.program.segment_b(0, hooks);
        c.program.segment_a(1, hooks);  // layer 0's FFN tail: routed.out and ffn.y golden, gr_write_ffn
    };
    for (const t::Schedule& s : fast_run("s1").schedules) {
        const auto got = d.run(s, {"attn.x", "attn.post", "mid", "ffn.x", "ffn.post", "out"}, segments, {"in"});
        const t::Captured& in = got.at("in");
        const auto n = static_cast<std::int64_t>(in.positions.size());
        const t::HostTensor<float> embed = d.golden().rows(t::kTop, "embed", in.positions.front(), n);
        std::vector<float> want;
        for (std::int64_t r = 0; r < n; ++r) {
            for (int s4 = 0; s4 < t::kHc; ++s4) {
                const auto row = embed.row(r);
                want.insert(want.end(), row.begin(), row.end());
            }
        }
        CHECK(bitwise_equal(in.values, want));
    }
}

TEST_SUITE("full") {
    TEST_CASE("full: GR read and write, hc set") { gr_full(true); }
    TEST_CASE("full: GR read and write, hc unset") { gr_full(false); }
}
