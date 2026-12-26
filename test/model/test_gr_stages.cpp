// SPDX-License-Identifier: Apache-2.0

// GR's reads and writes (GR/STAGES; src/model/dense/gr.cpp) on the stage-test driver (support/driver.hpp),
// fed refdata-qwen4's golden inputs at qwen4-fast's layers and schedules, against bounds.hpp's bounds with c printed;
// the embedding through segment A_0 with stand-ins; padding, allocation and chunk sets; the driver's own hazards
// (stand-ins' padding, widths, bucket misses). It uses what a sibling's cases use: the driver's public interface,
// Qwen's program.hpp (Buffers, Slots), and the dense test support's device() and expect_no_allocation.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "alloc_check.hpp"
#include "dense/metrics.hpp"
#include "dense/sampling.hpp"  // SampleReads, for head.sample
#include "dense/tilize.hpp"
#include "device_fixture.hpp"
#include "bfp8_ref.hpp"
#include "driver.hpp"
#include "gr_cases.hpp"
#include "model/bounds.hpp"
#include "model/ceiling_report.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/gguf_weights.hpp"
#include "model/dense/gr.hpp"
#include "model/dense/program.hpp"
#include "model/golden.hpp"
#include "q8_reference.hpp"
#include "temp_dir.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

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
    t::Fixture& f = fast();
    REQUIRE(f.recipe().gr_fused());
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
        const ttnn::Tensor& final_x = p.head().input() != nullptr ? *p.head().input() : b.attn_x;
        const std::vector<float> eager_mid = t::read_floats(b.mid);
        const std::vector<float> eager_ffn_x = t::read_floats(b.ffn_x);
        const std::vector<float> eager_ffn_post = t::read_floats(b.ffn_post);
        const std::vector<float> eager_final_x = t::read_floats(final_x);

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
        CHECK(bitwise_equal(first_m(t::read_floats(b.ffn_post), 128), first_m(eager_ffn_post, 128)));
        CHECK(bitwise_equal(first_m(t::read_floats(final_x), t::kDim), first_m(eager_final_x, t::kDim)));
    }
    trace::release_trace(&device(), tid);
}

TEST_CASE(
    "GR unfused STREAM-REST: input_mix_weight_up BankOrder Reordered golden, trace replay == eager, exact bitwise") {
    t::Fixture& f_reord = t::Fixture::get({
        .layers = {0},
        .precision = std::nullopt,
        .top = true,
        .context_length = 4096,
        .gr_fused = false,
        .dense_stream = true,
        .dense_reordered = true,
    });
    t::Fixture& f_exact = t::Fixture::get({
        .layers = {0},
        .precision = std::nullopt,
        .top = false,
        .context_length = 4096,
        .gr_fused = false,
        .dense_reordered = false,
    });
    REQUIRE(f_exact.config().dense_stream);
    REQUIRE_FALSE(f_exact.config().dense_reordered);
    t::Fixture& f_legacy = t::Fixture::get({
        .layers = {0},
        .precision = std::nullopt,
        .top = false,
        .context_length = 4096,
        .gr_fused = false,
        .dense_stream = false,
        .dense_reordered = false,
    });

    for (const char* w :
         {"layers.0.attn_hyper_connection.input_mix_weight_up.weight",
          "layers.0.mlp_hyper_connection.input_mix_weight_up.weight"}) {
        CAPTURE(w);
        CHECK(f_reord.recipe().weights().plan(w).layout.kind == ttiom::dense::LayoutKind::BankOrder);
        CHECK(f_reord.recipe().weights().plan(w).layout.k_order == ttiom::dense::KOrder::Reordered);
        CHECK(f_exact.recipe().weights().plan(w).layout.kind == ttiom::dense::LayoutKind::Interleaved);
        CHECK(f_legacy.recipe().weights().plan(w).layout.kind == ttiom::dense::LayoutKind::Interleaved);
    }
    CHECK(
        f_reord.recipe().weights().plan("hyper_connection_mixer.input_mix_weight_up.weight").layout.kind ==
        ttiom::dense::LayoutKind::BankOrder);
    CHECK(
        f_reord.recipe().weights().plan("hyper_connection_mixer.input_mix_weight_up.weight").layout.k_order ==
        ttiom::dense::KOrder::Reordered);
    for (t::Fixture* fx : {&f_exact, &f_legacy}) {
        const auto& cfg = fx->config();
        const ttiom::dense::ds::Device facts = ttiom::dense::ds::device_facts(device());
        q::GgufPlanOptions opts;
        opts.gr_fused = false;
        opts.dram_banks = facts.banks;
        opts.dram_cores = facts.cores;
        opts.dense_stream_device = ttiom::ops::dense_stream_device_info(device());
        opts.policy = ttiom::dense::parse_dense_policy(
            cfg.dense_stream,
            cfg.dense_reordered,
            cfg.dense_auto_bfp8,
            cfg.dense_q8_codes,
            cfg.dense_lossy,
            cfg.dense_lossy_fidelity);
        opts.precision = q::Precision{true, true, true, true};
        const auto plan = q::qwen4_gguf_plan(fx->gguf(), fx->recipe().args(), /*engram=*/false, opts);
        const auto it = std::find_if(plan.tensors.begin(), plan.tensors.end(), [](const auto& t) {
            return t.internal_name == "hyper_connection_mixer.input_mix_weight_up.weight";
        });
        REQUIRE(it != plan.tensors.end());
        CHECK(it->plan.layout.kind == ttiom::dense::LayoutKind::Interleaved);
    }
    // Unfused down_inject and final down stay WidthSharded (padded tails preserved).
    CHECK(
        f_reord.recipe().weights().plan("layers.0.attn_hyper_connection.down_inject.weight").layout.kind ==
        ttiom::dense::LayoutKind::WidthSharded);
    CHECK(
        f_reord.recipe().weights().plan("hyper_connection_mixer.input_mix_weight_down.weight").layout.kind ==
        ttiom::dense::LayoutKind::WidthSharded);

    // 1. Golden bounds with BankOrder Reordered across Chunk + R=32 schedules.
    gr_case(f_reord, "s1", 0);

    // 2. dense_reordered=false matches dense_stream=false bitwise.
    {
        t::Driver de(f_exact, "s1", 0);
        t::Driver dl(f_legacy, "s1", 0);
        const std::span<const std::int32_t> toks(de.golden().tokens());
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = toks.subspan(10, 4),
            .start_pos = 10,
            .logits = ttiom::dense::Logits::Last};
        const auto ce = de.run_step(step, t::kDecodeR, {"attn.x", "ffn.x"}, gr_stages);
        const auto cl = dl.run_step(step, t::kDecodeR, {"attn.x", "ffn.x"}, gr_stages);
        CHECK(bitwise_equal(ce.at("attn.x").values, cl.at("attn.x").values));
        CHECK(bitwise_equal(ce.at("ffn.x").values, cl.at("ffn.x").values));
    }

    // 3. Trace capture + replay == eager across M_live = 1..4 on unfused GR with BankOrder Reordered up.
    {
        t::Driver d(f_reord, "s1", 0);
        q::Program& p = d.program(t::kDecodeR);
        q::Buffers& b = p.buffers();
        q::Slots& s = p.slots();
        d.env(t::kDecodeR).points = nullptr;
        const std::span<const std::int32_t> ids(d.golden().tokens());
        const auto run_chain = [&] {
            s.gr_read_attn->run(0);
            s.gr_write_attn->run(0);
            s.gr_read_ffn->run(0);
            s.final_mix->run(q::kTopLayer);
        };
        const ttiom::dense::Step warm{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = ids.first(1),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::Last};
        p.tables({&warm, 1});
        p.write_tables(0);
        run_chain();
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

        namespace trace = ttnn::operations::trace;
        const ttnn::MeshTraceId tid = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
        run_chain();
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
            t::StepContext ctx{
                .driver = d, .program = p, .step = step, .layer = 0, .first = 10, .rows = static_cast<int>(m)};
            ctx.write(b.streams, "in");
            ctx.write(b.attn_y, "attn.y");
            run_chain();
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            const std::vector<float> eager_ffn_x = t::read_floats(b.ffn_x);

            ctx.write(b.streams, "in");
            ctx.write(b.attn_y, "attn.y");
            trace::execute_trace(&device(), tid, ttnn::QueueId(0), true);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            CHECK(bitwise_equal(
                std::span<const float>(t::read_floats(b.ffn_x)).first(m * t::kDim),
                std::span<const float>(eager_ffn_x).first(m * t::kDim)));
        }
        trace::release_trace(&device(), tid);
    }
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

    const auto write_shared_y = [](t::StepContext& ctx, q::Buffers& buf, const t::HostTensor<float>& sy) {
        ctx.write(buf.shared_y, sy);
        if (buf.shared_y_l1.has_value() && buf.handoff.shared_y_writes_l1) {
            ttnn::to_memory_config(buf.shared_y, buf.shared_y_l1->memory_config(), std::nullopt, *buf.shared_y_l1);
        }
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
                write_shared_y(ctx0, b, sy0);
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
                write_shared_y(ctx1, b, sy1);
            };
            seed_l12();
            run_l1_to_l2();
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            const auto read_attn_x = [&] {
                if (b.handoff.gdn_reads_l1 && b.attn_x_l1.has_value()) {
                    return t::read_floats(ttnn::to_memory_config(*b.attn_x_l1, ttnn::DRAM_MEMORY_CONFIG));
                }
                return t::read_floats(b.attn_x);
            };
            const std::vector<float> eager_l1_out = t::read_floats(b.streams);
            const std::vector<float> eager_l2_x = read_attn_x();
            check_close(
                "L1 out (WriteNormFfnCombine)",
                first_m(eager_l1_out, m, t::kHc * t::kDim),
                d.golden().rows(1, "out", 10, rows),
                1e-2);
            check_close(
                "L2 attn.x (skip NormOnly)",
                first_m(eager_l2_x, m, t::kDim),
                d.golden().rows(2, "attn.x", 10, rows),
                1e-2);

            seed_l12();
            trace::execute_trace(&device(), tid_l12, ttnn::QueueId(0), true);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            CHECK(bitwise_equal(
                first_m(t::read_floats(b.streams), m, t::kHc * t::kDim), first_m(eager_l1_out, m, t::kHc * t::kDim)));
            CHECK(bitwise_equal(first_m(read_attn_x(), m, t::kDim), first_m(eager_l2_x, m, t::kDim)));

            // Site 4: Layer 39 FFN -> WriteNormFfnCombine -> DRAM streams + final_mix (skipping NormOnly).
            t::StepContext ctx39{.driver = d, .program = p, .step = step, .layer = 39, .first = 10, .rows = rows};
            const t::HostTensor<float> sy39 = make_shared_y(d.golden(), 39, 10, rows);
            const t::HostTensor<float> zero_y{{rows, t::kDim}, std::vector<float>(m * t::kDim, 0.0f)};
            const auto seed_l39 = [&] {
                ctx39.write(b.streams, "mid");
                ctx39.write(b.attn_y, zero_y);
                ctx39.write(b.routed, "routed.out");
                write_shared_y(ctx39, b, sy39);
            };
            seed_l39();
            run_l39_to_final();
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            const ttnn::Tensor& final_x = p.head().input() != nullptr ? *p.head().input() : b.attn_x;
            const std::vector<float> eager_l39_out = t::read_floats(b.streams);
            const std::vector<float> eager_final_x = t::read_floats(final_x);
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
            CHECK(bitwise_equal(first_m(t::read_floats(final_x), m, t::kDim), first_m(eager_final_x, m, t::kDim)));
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
            write_shared_y(c, bb, sy39);
            c.write(bb.ffn_y, zero_y);
            c.program.segment_h(c.driver.hooks(t::kDecodeR));
            c.driver.env(t::kDecodeR).points = saved_points;
        });
        q::Program& p39 = d39_nopoints.program(t::kDecodeR);
        q::Buffers& bb = p39.buffers();
        const ttnn::Tensor& final_x39 = p39.head().input() != nullptr ? *p39.head().input() : bb.attn_x;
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
            first_m(t::read_floats(final_x39), 2, t::kDim),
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
            write_shared_y(c, bb, sy39);
            c.program.ffn_tail_last(c.driver.hooks(t::kDecodeR));
        });
        check_close("ffn.y fallback", got.at("ffn.y").values, d39.golden().rows(39, "ffn.y", 10, 2), 1e-2);
        check_close("out fallback", got.at("out").values, d39.golden().rows(39, "out", 10, 2), 1e-2);
    }
}

TEST_CASE("GR fused R=512 and R=32: s1 layer 0 and l1 layer 3 boundary points, zero alloc") {
    t::Fixture& f = fast();
    REQUIRE(f.recipe().gr_fused());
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
    t::Fixture& f = t::Fixture::get(
        {.layers = {0}, .precision = std::nullopt, .top = false, .context_length = 4096, .gr_fused = false});
    REQUIRE_FALSE(f.recipe().gr_fused());
    gr_case(f, "s1", 0, fast_run("s1").schedules, kGrPoints);
}

TEST_CASE("GR read and write at Precision{} (hc off): s1 layer 0; the head without the top throws") {
    t::Fixture& f = t::Fixture::get({.layers = {0}, .precision = q::Precision{}, .top = false, .context_length = 4096});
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

TEST_CASE("GR handoff: Buffers L1 allocation, aliasing, shard geometry, and R=512/gr_fused=false guard") {
    t::Fixture& f_fused = fast();
    REQUIRE(f_fused.recipe().gr_fused());
    t::Driver d_fused(f_fused, "s1", 0);

    // R == 32, gr_fused == true: 3 physical Direct16c WIDTH_SHARDED L1 buffers aliased across 6 handles.
    q::Buffers& b32 = d_fused.program(t::kDecodeR).buffers();
    REQUIRE(b32.attn_x_l1.has_value());
    REQUIRE(b32.attn_x32_l1.has_value());
    REQUIRE(b32.attn_y_l1.has_value());
    REQUIRE(b32.ffn_x_l1.has_value());
    REQUIRE(b32.routed_l1.has_value());
    REQUIRE(b32.shared_y_l1.has_value());

    CHECK(b32.attn_x_l1->buffer() == b32.ffn_x_l1->buffer());
    CHECK(b32.attn_x32_l1->buffer() == b32.routed_l1->buffer());
    CHECK(b32.attn_y_l1->buffer() == b32.shared_y_l1->buffer());
    CHECK(b32.routed_l1->buffer() != b32.shared_y_l1->buffer());
    CHECK(b32.attn_x_l1->buffer() != b32.attn_x32_l1->buffer());
    CHECK(b32.attn_x_l1->buffer() != b32.attn_y_l1->buffer());

    const auto dev_info = ttiom::ops::dense_stream_device_info(device());
    const auto bf16_mc = ttiom::ops::gr_up_mix_output_l1_memory_config(dev_info, ttnn::DataType::BFLOAT16);
    const auto fp32_mc = ttiom::ops::gr_up_mix_output_l1_memory_config(dev_info, ttnn::DataType::FLOAT32);
    CHECK(b32.attn_x_l1->dtype() == ttnn::DataType::BFLOAT16);
    CHECK(b32.attn_x_l1->memory_config() == bf16_mc);
    CHECK(b32.attn_x32_l1->dtype() == ttnn::DataType::FLOAT32);
    CHECK(b32.attn_x32_l1->memory_config() == fp32_mc);
    CHECK(b32.attn_y_l1->dtype() == ttnn::DataType::FLOAT32);
    CHECK(b32.attn_y_l1->memory_config() == fp32_mc);

    // L1 per-core budget check: 8 + 16 + 16 = 40 KiB/core for Buffers handoff tensors;
    // combined with FusedGrScratch (xn 64 KiB + act 4 KiB + post 4 KiB = 72 KiB/core) => 112 KiB/core <= 112 KiB/core.
    const auto shard_bytes_per_core = [](const ttnn::Tensor& t) -> std::size_t {
        const auto& spec = *t.memory_config().shard_spec();
        const std::size_t elem_bytes = (t.dtype() == ttnn::DataType::BFLOAT16) ? 2U : 4U;
        return static_cast<std::size_t>(spec.shape[0]) * static_cast<std::size_t>(spec.shape[1]) * elem_bytes;
    };
    const std::size_t handoff_bytes = shard_bytes_per_core(*b32.attn_x_l1) + shard_bytes_per_core(*b32.attn_x32_l1) +
                                      shard_bytes_per_core(*b32.attn_y_l1);
    CHECK(handoff_bytes == 40U * 1024U);
    constexpr std::size_t kIntraGrBytesPerCore = (64U + 4U + 4U) * 1024U;
    constexpr std::size_t kMaxProgramCbBytesPerCore = 300U * 1024U;
    CHECK(kIntraGrBytesPerCore + handoff_bytes <= 112U * 1024U);
    CHECK(kIntraGrBytesPerCore + handoff_bytes + kMaxProgramCbBytesPerCore <= 412U * 1024U);

    // Default handoff opt-in flags: fused GDN, QSA, router, and Shared Expert read/write L1 on Backbone; the rest are
    // false.
    CHECK(b32.handoff.gdn_reads_l1);
    CHECK_FALSE(b32.handoff.gdn_writes_l1);
    CHECK_FALSE(b32.handoff.gdn_needs_x32);
    CHECK(b32.handoff.qsa_reads_l1);
    CHECK_FALSE(b32.handoff.qsa_writes_l1);
    CHECK(b32.handoff.router_reads_l1);
    CHECK(b32.handoff.shared_expert_reads_l1);
    CHECK_FALSE(b32.handoff.moe_hot_reads_l1);
    CHECK_FALSE(b32.handoff.routed_writes_l1);
    CHECK(b32.handoff.shared_y_writes_l1);

    // Toggle-off (shared_expert_layout=off) disables shared_expert_reads_l1 and shared_y_writes_l1.
    {
        t::Fixture& f_off = t::Fixture::get({.layers = {0}, .context_length = 4096, .shared_expert_layout = "off"});
        t::Driver d_off(f_off, "s1", 0);
        const q::Buffers& b_off = d_off.program(t::kDecodeR).buffers();
        CHECK_FALSE(b_off.handoff.shared_expert_reads_l1);
        CHECK_FALSE(b_off.handoff.shared_y_writes_l1);
    }

    // Drafter share constructor shares L1 tensor handles without copying backbone's handoff flags.
    b32.handoff.gdn_reads_l1 = true;
    b32.handoff.qsa_reads_l1 = true;
    {
        q::Buffers drafter_b(b32, device());
        REQUIRE(drafter_b.attn_x_l1.has_value());
        CHECK(drafter_b.attn_x_l1->buffer() == b32.attn_x_l1->buffer());
        CHECK(drafter_b.attn_x32_l1->buffer() == b32.attn_x32_l1->buffer());
        CHECK(drafter_b.attn_y_l1->buffer() == b32.attn_y_l1->buffer());
        CHECK_FALSE(drafter_b.handoff.gdn_reads_l1);
        CHECK_FALSE(drafter_b.handoff.qsa_reads_l1);
    }
    b32.handoff = {};

    // R == 512, gr_fused == true: no L1 handoff buffers allocated.
    const q::Buffers& b512 = d_fused.program(t::kChunkR).buffers();
    CHECK_FALSE(b512.attn_x_l1.has_value());
    CHECK_FALSE(b512.attn_x32_l1.has_value());
    CHECK_FALSE(b512.attn_y_l1.has_value());
    CHECK_FALSE(b512.ffn_x_l1.has_value());
    CHECK_FALSE(b512.routed_l1.has_value());
    CHECK_FALSE(b512.shared_y_l1.has_value());
    CHECK_FALSE(b512.handoff.router_reads_l1);

    // R == 32, gr_fused == false: no L1 handoff buffers allocated.
    t::Fixture& f_unfused = t::Fixture::get(
        {.layers = {0}, .precision = std::nullopt, .top = false, .context_length = 4096, .gr_fused = false});
    t::Driver d_unfused(f_unfused, "s1", 0);
    const q::Buffers& b_unfused = d_unfused.program(t::kDecodeR).buffers();
    CHECK_FALSE(b_unfused.attn_x_l1.has_value());
    CHECK_FALSE(b_unfused.attn_x32_l1.has_value());
    CHECK_FALSE(b_unfused.attn_y_l1.has_value());
    CHECK_FALSE(b_unfused.ffn_x_l1.has_value());
    CHECK_FALSE(b_unfused.routed_l1.has_value());
    CHECK_FALSE(b_unfused.shared_y_l1.has_value());

    // R == 32, gr_fused == true, qwen4.router.fused=false: the unfused merged router does not read L1.
    t::Fixture& f_router_unfused = t::Fixture::get({.layers = {0}, .context_length = 4096, .router_fused = false});
    t::Driver d_router_unfused(f_router_unfused, "s1", 0);
    const q::Buffers& b32_router_unfused = d_router_unfused.program(t::kDecodeR).buffers();
    REQUIRE(b32_router_unfused.ffn_x_l1.has_value());
    CHECK_FALSE(b32_router_unfused.handoff.router_reads_l1);
}

TEST_CASE("GR handoff: FusedGrRead L1 emission, mirror_dram fallback, and dead-output elision") {
    t::Fixture& f = fast();
    REQUIRE(f.recipe().gr_fused());
    t::Driver d(f, "s1", 0);
    q::Program& p = d.program(t::kDecodeR);
    q::Buffers& b = p.buffers();
    q::Slots& s = p.slots();
    const std::span<const std::int32_t> ids(d.golden().tokens());
    d.env(t::kDecodeR).points = nullptr;

    const auto read_l1 = [](const ttnn::Tensor& l1_t) {
        return t::read_floats(ttnn::to_memory_config(l1_t, tt::tt_metal::MemoryConfig{}));
    };
    const auto first_m = [](const std::vector<float>& v, std::size_t m, std::size_t width) {
        return std::span<const float>(v).first(m * width);
    };
    constexpr float kSentinel = 123.5f;  // exact in both BF16 and FP32
    const t::HostTensor<float> sentinel_2048{
        {t::kDecodeR, t::kDim}, std::vector<float>(std::size_t{t::kDecodeR} * t::kDim, kSentinel)};
    const auto all_sentinel = [](std::span<const float> v) {
        return std::all_of(v.begin(), v.end(), [](float x) { return x == kSentinel; });
    };

    const ttiom::dense::Step step{
        .mode = ttiom::dense::Mode::Decode,
        .tokens = ids.subspan(10, 2),
        .start_pos = 10,
        .logits = ttiom::dense::Logits::Last};
    p.tables({&step, 1});
    p.write_tables(0);

    t::StepContext ctx0{.driver = d, .program = p, .step = step, .layer = 0, .first = 10, .rows = 2};

    // 1. GR-ATTN -> GDN (layer 0, GdnVariant::A): emits BF16 attn_x_l1, elides attn_x32, mirrors attn_x iff
    // !gdn_reads_l1.
    b.handoff = {};
    ctx0.write(b.streams, "in");
    ctx0.write(b.attn_x, sentinel_2048);
    ctx0.write(b.attn_x32, sentinel_2048);
    s.gr_read_attn->run(0);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    const std::vector<float> gdn_l1_dram_fb = read_l1(*b.attn_x_l1);
    const std::vector<float> gdn_dram_mirror = t::read_floats(b.attn_x);
    CHECK(bitwise_equal(first_m(gdn_l1_dram_fb, 2, t::kDim), first_m(gdn_dram_mirror, 2, t::kDim)));
    CHECK_FALSE(all_sentinel(first_m(gdn_dram_mirror, 2, t::kDim)));
    CHECK(all_sentinel(first_m(t::read_floats(b.attn_x32), 2, t::kDim)));  // dead-output elision

    b.handoff.gdn_reads_l1 = true;
    ctx0.write(b.attn_x, sentinel_2048);
    ctx0.write(b.attn_x32, sentinel_2048);
    s.gr_read_attn->run(0);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    CHECK(bitwise_equal(first_m(read_l1(*b.attn_x_l1), 2, t::kDim), first_m(gdn_l1_dram_fb, 2, t::kDim)));
    CHECK(all_sentinel(first_m(t::read_floats(b.attn_x), 2, t::kDim)));    // no DRAM mirror
    CHECK(all_sentinel(first_m(t::read_floats(b.attn_x32), 2, t::kDim)));  // dead-output elision

    // 2. GR-ATTN -> QSA (layer 3, qsa32 && ix32): emits FP32 attn_x32_l1, elides BF16 attn_x, mirrors attn_x32 iff
    // !qsa_reads_l1. Layer 3 skips NormOnly in production, so seed L1 xn via gr_write_attn(3) on golden in (with zero
    // attn_y) or use layer 3 with streams->gr_write_ffn(2). Even simpler: run gr_write_ffn(2) with zero routed/shared_y
    // and mid = golden L3 in so s.xn holds L3's normalized streams.
    t::StepContext ctx3{.driver = d, .program = p, .step = step, .layer = 3, .first = 10, .rows = 2};
    const t::HostTensor<float> zero_2048{{2, t::kDim}, std::vector<float>(2U * t::kDim, 0.0f)};
    b.handoff = {};
    ctx3.write(b.mid, "in");
    ctx3.write(b.routed, zero_2048);
    ctx3.write(b.shared_y, zero_2048);
    s.gr_write_ffn->run(2);  // writes streams = mid and L1 xn = norm(L3 attn_hyper_connection)
    ctx3.write(b.attn_x, sentinel_2048);
    ctx3.write(b.attn_x32, sentinel_2048);
    s.gr_read_attn->run(3);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    const std::vector<float> qsa_l1_dram_fb = read_l1(*b.attn_x32_l1);
    const std::vector<float> qsa_dram_mirror = t::read_floats(b.attn_x32);
    CHECK(bitwise_equal(first_m(qsa_l1_dram_fb, 2, t::kDim), first_m(qsa_dram_mirror, 2, t::kDim)));
    CHECK_FALSE(all_sentinel(first_m(qsa_dram_mirror, 2, t::kDim)));
    CHECK(all_sentinel(first_m(t::read_floats(b.attn_x), 2, t::kDim)));  // dead-output elision

    b.handoff.qsa_reads_l1 = true;
    ctx3.write(b.attn_x, sentinel_2048);
    ctx3.write(b.attn_x32, sentinel_2048);
    s.gr_read_attn->run(3);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    CHECK(bitwise_equal(first_m(read_l1(*b.attn_x32_l1), 2, t::kDim), first_m(qsa_l1_dram_fb, 2, t::kDim)));
    CHECK(all_sentinel(first_m(t::read_floats(b.attn_x), 2, t::kDim)));    // dead-output elision
    CHECK(all_sentinel(first_m(t::read_floats(b.attn_x32), 2, t::kDim)));  // no DRAM mirror

    // 3. GR-FFN -> Router/MoE (layer 0): emits BF16 ffn_x_l1, elides ffn_x32, mirrors ffn_x iff any consumer reads
    // DRAM.
    b.handoff = {};
    ctx0.write(b.streams, "in");
    ctx0.write(b.attn_y, "attn.y");
    s.gr_read_attn->run(0);
    s.gr_write_attn->run(0);  // produces L1 xn for L0 FFN
    ctx0.write(b.ffn_x, sentinel_2048);
    ctx0.write(b.ffn_x32, sentinel_2048);
    s.gr_read_ffn->run(0);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    const std::vector<float> ffn_l1_dram_fb = read_l1(*b.ffn_x_l1);
    const std::vector<float> ffn_dram_mirror = t::read_floats(b.ffn_x);
    CHECK(bitwise_equal(first_m(ffn_l1_dram_fb, 2, t::kDim), first_m(ffn_dram_mirror, 2, t::kDim)));
    CHECK_FALSE(all_sentinel(first_m(ffn_dram_mirror, 2, t::kDim)));
    CHECK(all_sentinel(first_m(t::read_floats(b.ffn_x32), 2, t::kDim)));  // dead-output elision

    // Partial L1 consumers: still mirrors to DRAM ffn_x.
    b.handoff.router_reads_l1 = true;
    ctx0.write(b.ffn_x, sentinel_2048);
    s.gr_read_ffn->run(0);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    CHECK(bitwise_equal(first_m(t::read_floats(b.ffn_x), 2, t::kDim), first_m(ffn_dram_mirror, 2, t::kDim)));

    // All three FFN consumers on L1: no DRAM mirror.
    b.handoff.shared_expert_reads_l1 = true;
    b.handoff.moe_hot_reads_l1 = true;
    ctx0.write(b.ffn_x, sentinel_2048);
    ctx0.write(b.ffn_x32, sentinel_2048);
    s.gr_read_ffn->run(0);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    CHECK(bitwise_equal(first_m(read_l1(*b.ffn_x_l1), 2, t::kDim), first_m(ffn_l1_dram_fb, 2, t::kDim)));
    CHECK(all_sentinel(first_m(t::read_floats(b.ffn_x), 2, t::kDim)));
    CHECK(all_sentinel(first_m(t::read_floats(b.ffn_x32), 2, t::kDim)));
    b.handoff = {};
}

TEST_CASE("GR handoff: FusedGrWriteAttn and FusedGrWriteFfn L1 input selection") {
    t::Fixture& f = fast();
    REQUIRE(f.recipe().gr_fused());
    t::Driver d(f, "s1", 0);
    q::Program& p = d.program(t::kDecodeR);
    q::Buffers& b = p.buffers();
    q::Slots& s = p.slots();
    const std::span<const std::int32_t> ids(d.golden().tokens());
    d.env(t::kDecodeR).points = nullptr;

    const auto first_m = [](const std::vector<float>& v, std::size_t m, std::size_t width) {
        return std::span<const float>(v).first(m * width);
    };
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

    const ttiom::dense::Step step{
        .mode = ttiom::dense::Mode::Decode,
        .tokens = ids.subspan(10, 2),
        .start_pos = 10,
        .logits = ttiom::dense::Logits::Last};
    p.tables({&step, 1});
    p.write_tables(0);
    const t::HostTensor<float> zero_2048{{2, t::kDim}, std::vector<float>(2U * t::kDim, 0.0f)};

    // 1. Direction 2: GDN (layer 0) and QSA (layer 3) -> gr_write_attn (L1 vs DRAM fallback).
    for (const int layer : {0, 3}) {
        CAPTURE(layer);
        t::StepContext ctx{.driver = d, .program = p, .step = step, .layer = layer, .first = 10, .rows = 2};
        b.handoff = {};
        if (layer == 3) {
            // Seed L1 xn for L3 via gr_write_ffn(2) so gr_read_attn(3) produces valid post_attn_l1.
            ctx.write(b.mid, "in");
            ctx.write(b.routed, zero_2048);
            ctx.write(b.shared_y, zero_2048);
            s.gr_write_ffn->run(2);
        } else {
            ctx.write(b.streams, "in");
        }
        s.gr_read_attn->run(layer);
        ctx.write(b.attn_y, "attn.y");
        s.gr_write_attn->run(layer);
        s.gr_read_ffn->run(layer);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        const std::vector<float> ref_mid = t::read_floats(b.mid);
        const std::vector<float> ref_ffn_x = t::read_floats(b.ffn_x);

        // Now populate attn_y_l1, zero DRAM attn_y, enable L1 write flag, re-run gr_read_attn (to restore
        // post_attn_l1, which aliases post_ffn_l1 when !gr_deferred_norm), and compare bitwise.
        if (layer == 3) {
            ctx.write(b.mid, "in");
            ctx.write(b.routed, zero_2048);
            ctx.write(b.shared_y, zero_2048);
            s.gr_write_ffn->run(2);
        } else {
            ctx.write(b.streams, "in");
        }
        s.gr_read_attn->run(layer);
        ctx.write(b.attn_y, "attn.y");
        ttnn::to_memory_config(b.attn_y, b.attn_y_l1->memory_config(), std::nullopt, *b.attn_y_l1);
        ctx.write(b.attn_y, zero_2048);
        if (layer == 0) {
            b.handoff.gdn_writes_l1 = true;
        } else {
            b.handoff.qsa_writes_l1 = true;
        }
        s.gr_write_attn->run(layer);
        s.gr_read_ffn->run(layer);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        CHECK(
            bitwise_equal(first_m(t::read_floats(b.mid), 2, t::kHc * t::kDim), first_m(ref_mid, 2, t::kHc * t::kDim)));
        CHECK(bitwise_equal(first_m(t::read_floats(b.ffn_x), 2, t::kDim), first_m(ref_ffn_x, 2, t::kDim)));
        b.handoff = {};
    }

    // 2. Direction 4: MoE (routed, shared_y) -> gr_write_ffn (WriteOnlyFfnCombine on L0, WriteNormFfnCombine on L1).
    for (const int layer : {0, 1}) {
        CAPTURE(layer);
        t::StepContext ctx{.driver = d, .program = p, .step = step, .layer = layer, .first = 10, .rows = 2};
        const t::HostTensor<float> sy = make_shared_y(d.golden(), layer, 10, 2);
        const auto seed_ffn_post = [&] {
            b.handoff = {};
            ctx.write(b.streams, "in");
            ctx.write(b.attn_y, "attn.y");
            s.gr_read_attn->run(layer);
            s.gr_write_attn->run(layer);
            s.gr_read_ffn->run(layer);
        };
        seed_ffn_post();
        ctx.write(b.routed, "routed.out");
        ctx.write(b.shared_y, sy);
        s.gr_write_ffn->run(layer);
        if (layer == 1) {
            s.gr_read_attn->run(2);
        }
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        const std::vector<float> ref_streams = t::read_floats(b.streams);
        const std::vector<float> ref_l2_x = (layer == 1) ? t::read_floats(b.attn_x) : std::vector<float>{};

        // Test both-L1, routed-L1/shared-DRAM, routed-DRAM/shared-L1.
        for (const auto [r_l1, s_l1] : {std::pair{true, true}, std::pair{true, false}, std::pair{false, true}}) {
            CAPTURE(r_l1);
            CAPTURE(s_l1);
            seed_ffn_post();
            b.handoff.routed_writes_l1 = r_l1;
            b.handoff.shared_y_writes_l1 = s_l1;
            ctx.write(b.routed, "routed.out");
            ctx.write(b.shared_y, sy);
            if (r_l1) {
                ttnn::to_memory_config(b.routed, b.routed_l1->memory_config(), std::nullopt, *b.routed_l1);
                ctx.write(b.routed, zero_2048);
            }
            if (s_l1) {
                ttnn::to_memory_config(b.shared_y, b.shared_y_l1->memory_config(), std::nullopt, *b.shared_y_l1);
                ctx.write(b.shared_y, zero_2048);
            }
            s.gr_write_ffn->run(layer);
            if (layer == 1) {
                s.gr_read_attn->run(2);
            }
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            CHECK(bitwise_equal(
                first_m(t::read_floats(b.streams), 2, t::kHc * t::kDim), first_m(ref_streams, 2, t::kHc * t::kDim)));
            if (layer == 1) {
                CHECK(bitwise_equal(first_m(t::read_floats(b.attn_x), 2, t::kDim), first_m(ref_l2_x, 2, t::kDim)));
            }
        }
        b.handoff = {};
    }
}

TEST_CASE("GR handoff: M_live=1..4 all-L1 vs DRAM-fallback, zero alloc, and points!=nullptr capture/override") {
    t::Fixture& f = fast();
    REQUIRE(f.recipe().gr_fused());
    t::Driver d(f, "s1", 0);
    q::Program& p = d.program(t::kDecodeR);
    q::Buffers& b = p.buffers();
    q::Slots& s = p.slots();
    const std::span<const std::int32_t> ids(d.golden().tokens());

    const auto read_l1 = [](const ttnn::Tensor& l1_t) {
        return t::read_floats(ttnn::to_memory_config(l1_t, tt::tt_metal::MemoryConfig{}));
    };
    const auto first_m = [](const std::vector<float>& v, std::size_t m, std::size_t width) {
        return std::span<const float>(v).first(m * width);
    };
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

    // 1. M_live = 1..4: full 4-direction all-L1 chain matches DRAM-fallback bitwise with zero dynamic allocations.
    auto* saved_points = d.env(t::kDecodeR).points;
    d.env(t::kDecodeR).points = nullptr;
    const auto enable_all_l1 = [&] {
        b.handoff = {};
        b.handoff.gdn_reads_l1 = true;
        b.handoff.gdn_writes_l1 = true;
        b.handoff.qsa_reads_l1 = true;
        b.handoff.qsa_writes_l1 = true;
        b.handoff.router_reads_l1 = true;
        b.handoff.shared_expert_reads_l1 = true;
        b.handoff.moe_hot_reads_l1 = true;
        b.handoff.routed_writes_l1 = true;
        b.handoff.shared_y_writes_l1 = true;
    };

    // Warm up L1-active op cache and verify zero dynamic allocation on steady-state all-L1 chain.
    {
        const ttiom::dense::Step warm{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = ids.first(1),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::Last};
        p.tables({&warm, 1});
        p.write_tables(0);
        enable_all_l1();
        const auto run_all_l1 = [&] {
            s.gr_read_attn->run(0);
            s.gr_write_attn->run(0);
            s.gr_read_ffn->run(0);
            s.gr_write_ffn->run(0);
            s.gr_read_attn->run(3);
            s.gr_write_attn->run(3);
        };
        run_all_l1();
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        expect_no_allocation(device(), run_all_l1);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        b.handoff = {};
    }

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
        t::StepContext ctx0{.driver = d, .program = p, .step = step, .layer = 0, .first = 10, .rows = rows};
        const t::HostTensor<float> sy0 = make_shared_y(d.golden(), 0, 10, rows);
        const t::HostTensor<float> zero_m{{rows, t::kDim}, std::vector<float>(m * t::kDim, 0.0f)};

        // DRAM-fallback reference.
        b.handoff = {};
        ctx0.write(b.streams, "in");
        s.gr_read_attn->run(0);
        const std::vector<float> ref_attn_x = t::read_floats(b.attn_x);
        ctx0.write(b.attn_y, "attn.y");
        s.gr_write_attn->run(0);
        const std::vector<float> ref_mid = t::read_floats(b.mid);
        s.gr_read_ffn->run(0);
        const std::vector<float> ref_ffn_x = t::read_floats(b.ffn_x);
        ctx0.write(b.routed, "routed.out");
        ctx0.write(b.shared_y, sy0);
        s.gr_write_ffn->run(0);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        const std::vector<float> ref_streams = t::read_floats(b.streams);

        // All-L1 run (zeroing DRAM attn_y, routed, shared_y after populating L1).
        enable_all_l1();
        ctx0.write(b.streams, "in");
        s.gr_read_attn->run(0);
        const std::vector<float> l1_attn_x = read_l1(*b.attn_x_l1);
        ctx0.write(b.attn_y, "attn.y");
        ttnn::to_memory_config(b.attn_y, b.attn_y_l1->memory_config(), std::nullopt, *b.attn_y_l1);
        ctx0.write(b.attn_y, zero_m);
        s.gr_write_attn->run(0);
        const std::vector<float> l1_mid = t::read_floats(b.mid);
        s.gr_read_ffn->run(0);
        const std::vector<float> l1_ffn_x = read_l1(*b.ffn_x_l1);
        ctx0.write(b.routed, "routed.out");
        ctx0.write(b.shared_y, sy0);
        ttnn::to_memory_config(b.routed, b.routed_l1->memory_config(), std::nullopt, *b.routed_l1);
        ttnn::to_memory_config(b.shared_y, b.shared_y_l1->memory_config(), std::nullopt, *b.shared_y_l1);
        ctx0.write(b.routed, zero_m);
        ctx0.write(b.shared_y, zero_m);
        s.gr_write_ffn->run(0);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        const std::vector<float> l1_streams = t::read_floats(b.streams);

        CHECK(bitwise_equal(first_m(l1_attn_x, m, t::kDim), first_m(ref_attn_x, m, t::kDim)));
        CHECK(bitwise_equal(first_m(l1_mid, m, t::kHc * t::kDim), first_m(ref_mid, m, t::kHc * t::kDim)));
        CHECK(bitwise_equal(first_m(l1_ffn_x, m, t::kDim), first_m(ref_ffn_x, m, t::kDim)));
        CHECK(bitwise_equal(first_m(l1_streams, m, t::kHc * t::kDim), first_m(ref_streams, m, t::kHc * t::kDim)));
        b.handoff = {};
    }

    // 2. Point capture (env_.shape.points != nullptr): identical probes in L1-active vs DRAM-fallback modes,
    //    and L1 buffers receive post-probe values when consumers opt in.
    d.env(t::kDecodeR).points = saved_points;
    {
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = ids.subspan(10, 2),
            .start_pos = 10,
            .logits = ttiom::dense::Logits::Last};
        const std::vector<std::string> pts = {"attn.x", "mid", "ffn.x", "out"};

        b.handoff = {};
        const auto got_dram = d.run_step(step, t::kDecodeR, pts, gr_stages);

        enable_all_l1();
        const auto got_l1 = d.run_step(step, t::kDecodeR, pts, gr_stages);
        const std::vector<float> l1_ffn_after_probe = read_l1(*b.ffn_x_l1);
        const std::vector<float> dram_ffn_after_probe = t::read_floats(b.ffn_x);
        b.handoff = {};

        for (const std::string& pt : pts) {
            CAPTURE(pt);
            CHECK(bitwise_equal(got_l1.at(pt).values, got_dram.at(pt).values));
        }
        CHECK(bitwise_equal(first_m(l1_ffn_after_probe, 2, t::kDim), first_m(dram_ffn_after_probe, 2, t::kDim)));
    }
}

TEST_CASE("GR fused R=32: PointSink::preserves_fused_path preserves fused GR, L1 handoff, and segment_h") {
    struct DefaultSink final : ttiom::dense::PointSink {
        void step_begin(const ttiom::dense::Step&) override {}
        bool runs_layer(int) const override { return true; }
        void at_point(std::string_view, int, ttnn::Tensor&, int, const ttiom::dense::PointMap*) override {}
        void step_end() override {}
    };
    struct ReadOnlyFusedSink final : ttiom::dense::PointSink {
        void step_begin(const ttiom::dense::Step&) override {}
        bool runs_layer(int) const override { return true; }
        void at_point(std::string_view name, int, ttnn::Tensor&, int, const ttiom::dense::PointMap*) override {
            if (name == "ffn.y") {
                saw_ffn_y = true;
            }
        }
        void step_end() override {}
        bool preserves_fused_path() const override { return true; }
        bool saw_ffn_y = false;
    };

    t::Fixture& f = fast();
    REQUIRE(f.recipe().gr_fused());
    t::Driver d(f, "s1", 0);
    q::Program& p = d.program(t::kDecodeR);
    q::Buffers& b = p.buffers();
    q::Slots& s = p.slots();
    const std::span<const std::int32_t> ids(d.golden().tokens());

    DefaultSink default_sink;
    ReadOnlyFusedSink fused_sink;
    CHECK_FALSE(default_sink.preserves_fused_path());
    CHECK(fused_sink.preserves_fused_path());

    auto* saved_points = d.env(t::kDecodeR).points;
    d.env(t::kDecodeR).points = nullptr;
    CHECK_FALSE(p.env().gr_points_active());
    d.env(t::kDecodeR).points = &default_sink;
    CHECK(p.env().gr_points_active());
    d.env(t::kDecodeR).points = &fused_sink;
    CHECK_FALSE(p.env().gr_points_active());

    const auto read_l1 = [](const ttnn::Tensor& l1_t) {
        return t::read_floats(ttnn::to_memory_config(l1_t, tt::tt_metal::MemoryConfig{}));
    };
    const auto first_m = [](const std::vector<float>& v, std::size_t m, std::size_t width) {
        return std::span<const float>(v).first(m * width);
    };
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
    const auto enable_all_l1 = [&] {
        b.handoff = {};
        b.handoff.gdn_reads_l1 = true;
        b.handoff.gdn_writes_l1 = true;
        b.handoff.qsa_reads_l1 = true;
        b.handoff.qsa_writes_l1 = true;
        b.handoff.router_reads_l1 = true;
        b.handoff.shared_expert_reads_l1 = true;
        b.handoff.moe_hot_reads_l1 = true;
        b.handoff.routed_writes_l1 = true;
        b.handoff.shared_y_writes_l1 = true;
    };

    constexpr std::size_t kM = 2;
    constexpr float kSentinel = 123.5f;
    const t::HostTensor<float> sentinel_2048{
        {t::kDecodeR, t::kDim}, std::vector<float>(std::size_t{t::kDecodeR} * t::kDim, kSentinel)};
    const t::HostTensor<float> zero_2048{{static_cast<int>(kM), t::kDim}, std::vector<float>(kM * t::kDim, 0.0f)};
    const auto all_sentinel = [](std::span<const float> v) {
        return std::all_of(v.begin(), v.end(), [](float x) { return x == kSentinel; });
    };

    const ttiom::dense::Step step{
        .mode = ttiom::dense::Mode::Decode,
        .tokens = ids.subspan(10, kM),
        .start_pos = 10,
        .logits = ttiom::dense::Logits::Last};
    p.tables({&step, 1});
    p.write_tables(0);

    // 1. All-L1 fused GR chain (L0) with preserves_fused_path() == true matches points == nullptr bitwise,
    //    elides DRAM mirrors when L1 consumers opt in, and reads routed_l1/shared_y_l1 rather than DRAM ffn_y.
    t::StepContext ctx0{.driver = d, .program = p, .step = step, .layer = 0, .first = 10, .rows = static_cast<int>(kM)};
    const t::HostTensor<float> sy0 = make_shared_y(d.golden(), 0, 10, static_cast<int>(kM));
    const auto run_all_l1_chain = [&](ttiom::dense::PointSink* sink) {
        d.env(t::kDecodeR).points = sink;
        enable_all_l1();
        ctx0.write(b.streams, "in");
        ctx0.write(b.attn_x, sentinel_2048);
        ctx0.write(b.ffn_x, sentinel_2048);
        ctx0.write(b.ffn_y, zero_2048);
        s.gr_read_attn->run(0);
        const std::vector<float> attn_x_l1 = read_l1(*b.attn_x_l1);
        const std::vector<float> attn_x_dram = t::read_floats(b.attn_x);
        ctx0.write(b.attn_y, "attn.y");
        ttnn::to_memory_config(b.attn_y, b.attn_y_l1->memory_config(), std::nullopt, *b.attn_y_l1);
        ctx0.write(b.attn_y, zero_2048);
        s.gr_write_attn->run(0);
        const std::vector<float> mid = t::read_floats(b.mid);
        s.gr_read_ffn->run(0);
        const std::vector<float> ffn_x_l1 = read_l1(*b.ffn_x_l1);
        const std::vector<float> ffn_x_dram = t::read_floats(b.ffn_x);
        ctx0.write(b.routed, "routed.out");
        ctx0.write(b.shared_y, sy0);
        ttnn::to_memory_config(b.routed, b.routed_l1->memory_config(), std::nullopt, *b.routed_l1);
        ttnn::to_memory_config(b.shared_y, b.shared_y_l1->memory_config(), std::nullopt, *b.shared_y_l1);
        ctx0.write(b.routed, zero_2048);
        ctx0.write(b.shared_y, zero_2048);
        s.gr_write_ffn->run(0);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        b.handoff = {};
        return std::tuple{attn_x_l1, attn_x_dram, mid, ffn_x_l1, ffn_x_dram, t::read_floats(b.streams)};
    };

    const auto [ref_ax, ref_ax_dram, ref_mid, ref_fx, ref_fx_dram, ref_streams] = run_all_l1_chain(nullptr);
    const auto [got_ax, got_ax_dram, got_mid, got_fx, got_fx_dram, got_streams] = run_all_l1_chain(&fused_sink);

    CHECK(all_sentinel(first_m(ref_ax_dram, kM, t::kDim)));
    CHECK(all_sentinel(first_m(got_ax_dram, kM, t::kDim)));
    CHECK(all_sentinel(first_m(ref_fx_dram, kM, t::kDim)));
    CHECK(all_sentinel(first_m(got_fx_dram, kM, t::kDim)));
    CHECK(bitwise_equal(first_m(got_ax, kM, t::kDim), first_m(ref_ax, kM, t::kDim)));
    CHECK(bitwise_equal(first_m(got_mid, kM, t::kHc * t::kDim), first_m(ref_mid, kM, t::kHc * t::kDim)));
    CHECK(bitwise_equal(first_m(got_fx, kM, t::kDim), first_m(ref_fx, kM, t::kDim)));
    CHECK(bitwise_equal(first_m(got_streams, kM, t::kHc * t::kDim), first_m(ref_streams, kM, t::kHc * t::kDim)));

    // 2. Program::ffn_tail / segment_h at L39 skips ffn_combine under preserves_fused_path() == true and matches
    //    points == nullptr bitwise.
    {
        t::Driver d39(f, "s1", 39);
        const t::HostTensor<float> sy39 = make_shared_y(d39.golden(), 39, 10, static_cast<int>(kM));
        const auto run_seg_h = [&](ttiom::dense::PointSink* sink) {
            d39.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
                q::Buffers& bb = c.program.buffers();
                q::Slots& ss = c.program.slots();
                auto* prev = c.driver.env(t::kDecodeR).points;
                c.driver.env(t::kDecodeR).points = sink;
                c.write(bb.streams, "mid");
                c.write(bb.attn_y, zero_2048);
                ss.gr_write_attn->run(39);
                ss.gr_read_ffn->run(39);
                c.write(bb.shared_y, sy39);
                c.write(bb.ffn_y, zero_2048);
                c.program.segment_h(c.driver.hooks(t::kDecodeR));
                c.driver.env(t::kDecodeR).points = prev;
            });
            q::Buffers& bb = d39.program(t::kDecodeR).buffers();
            return std::tuple{t::read_floats(bb.ffn_y), t::read_floats(bb.streams), t::read_floats(bb.attn_x)};
        };
        fused_sink.saw_ffn_y = false;
        const auto [ref_ffn_y, ref_l39_out, ref_final_x] = run_seg_h(nullptr);
        const auto [got_ffn_y, got_l39_out, got_final_x] = run_seg_h(&fused_sink);
        CHECK_FALSE(fused_sink.saw_ffn_y);
        const auto ffn_y_rows = first_m(got_ffn_y, kM, t::kDim);
        CHECK(std::all_of(ffn_y_rows.begin(), ffn_y_rows.end(), [](float v) { return v == 0.0f; }));
        CHECK(bitwise_equal(first_m(got_l39_out, kM, t::kHc * t::kDim), first_m(ref_l39_out, kM, t::kHc * t::kDim)));
        CHECK(bitwise_equal(first_m(got_final_x, kM, t::kDim), first_m(ref_final_x, kM, t::kDim)));
    }

    d.env(t::kDecodeR).points = saved_points;
}

TEST_CASE("GR handoff: shared_expert_layout=fused opts in shared_expert_reads_l1 and shared_y_writes_l1") {
    t::Fixture& f_fused = t::Fixture::get({.layers = {0}, .context_length = 4096, .shared_expert_layout = "fused"});
    t::Driver d(f_fused, "s1", 0);
    q::Program& p = d.program(t::kDecodeR);
    q::Buffers& b = p.buffers();
    CHECK(b.handoff.router_reads_l1);
    CHECK(b.handoff.shared_expert_reads_l1);
    CHECK(b.handoff.shared_y_writes_l1);

    // When moe_hot_reads_l1 is also set, FusedGrRead drops mirror_dram (DRAM ffn_x stays sentinel)
    // and FusedGrWriteFfn consumes *shared_y_l1 directly.
    const bool saved_moe_in = b.handoff.moe_hot_reads_l1;
    auto* saved_points = d.env(t::kDecodeR).points;
    struct Restore {
        q::Buffers& b;
        bool moe_in;
        ttiom::dense::ShapeEnv& env;
        ttiom::dense::PointSink* points;
        ~Restore() {
            b.handoff.moe_hot_reads_l1 = moe_in;
            env.points = points;
        }
    } restore{b, saved_moe_in, d.env(t::kDecodeR), saved_points};

    b.handoff.moe_hot_reads_l1 = true;
    d.env(t::kDecodeR).points = nullptr;

    constexpr float kSentinel = 123.5f;
    const t::HostTensor<float> sentinel{
        {t::kDecodeR, t::kDim}, std::vector<float>(std::size_t{t::kDecodeR} * t::kDim, kSentinel)};
    const std::span<const std::int32_t> ids = d.golden().tokens();
    const ttiom::dense::Step step{
        .mode = ttiom::dense::Mode::Decode,
        .tokens = ids.subspan(10, 1),
        .start_pos = 10,
        .logits = ttiom::dense::Logits::Last};
    p.tables({&step, 1});
    p.write_tables(0);
    t::StepContext ctx{.driver = d, .program = p, .step = step, .layer = 0, .first = 10, .rows = 1};
    ctx.write(b.mid, "mid");
    ctx.write(b.ffn_x, sentinel);
    ctx.write(b.shared_y, sentinel);
    ctx.write(b.routed, "routed.out");
    p.slots().gr_read_ffn->run(0);
    p.slots().router->run_fast(0);
    p.slots().shared_expert->run(0);
    p.slots().gr_write_ffn->run(0);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

    const std::vector<float> ffn_x_dram = t::read_floats(b.ffn_x);
    const std::vector<float> shared_y_dram = t::read_floats(b.shared_y);
    CHECK(std::all_of(ffn_x_dram.begin(), ffn_x_dram.begin() + t::kDim, [](float v) { return v == kSentinel; }));
    CHECK(std::all_of(shared_y_dram.begin(), shared_y_dram.begin() + t::kDim, [](float v) { return v == kSentinel; }));
}

TEST_CASE("GR Q8Code: fused, standalone, deferred fallback, mixed layers, 256x8192 oracle, modes and trace") {
    namespace trace = ttnn::operations::trace;
    const ttiom::GgufSet& dummy_set = fast().gguf();
    q::Qwen4Args args = q::Qwen4Args::from_gguf(dummy_set);
    args.num_hidden_layers = 2;
    args.engram_layers.clear();  // layer 1 is non-Engram so FusedGrWriteFfn(0) chains directly to layer 1
    args.qsa_layers = {1};

    static constexpr std::uint32_t kHidden = 2048U;
    static constexpr std::uint32_t kStreams = 4U;
    static constexpr std::uint32_t kHc = kHidden * kStreams;  // 8192
    static constexpr std::uint32_t kLow = 256U;
    static constexpr std::uint32_t kFusedDiN = 288U;
    static constexpr std::uint32_t kUnfusedDiN = kLow + (kStreams * 32U);  // 384
    static constexpr std::uint32_t kBanks = 8U;
    const ttiom::dense::Config dummy_cfg{};

    const auto make_q8_raw = [](std::uint32_t k, std::uint32_t n, std::uint32_t seed) {
        const std::uint32_t kt = k / 32U;
        std::vector<std::byte> raw(std::size_t{n} * kt * ttiom::ops::kQ8BlockBytes, std::byte{0});
        for (std::uint32_t col = 0; col < n; ++col) {
            for (std::uint32_t b = 0; b < kt; ++b) {
                const std::size_t idx = (std::size_t{col} * kt) + b;
                std::byte* blk = raw.data() + (idx * ttiom::ops::kQ8BlockBytes);
                // Distinct per-block scales so any scale misbinding fails immediately.
                const float d_val = 0.001953125f * static_cast<float>(1U + (((col * 7U) + (b * 3U) + seed) % 17U));
                const std::uint16_t d_bits = ttiom::ops::q8_narrow_binary16_rne(d_val);
                blk[0] = static_cast<std::byte>(d_bits & 0xFFU);
                blk[1] = static_cast<std::byte>((d_bits >> 8U) & 0xFFU);
                for (std::uint32_t i = 0; i < 32U; ++i) {
                    const int qv = static_cast<int>(((idx * 13U) + (i * 5U) + (seed * 11U)) % 255U) - 127;
                    blk[2U + i] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(qv)));
                }
            }
        }
        return raw;
    };

    const auto dequant_q8_f32 = [](std::span<const std::byte> raw, std::uint32_t k, std::uint32_t n) {
        const std::uint32_t kt = k / 32U;
        std::vector<float> out(std::size_t{n} * k);
        for (std::uint32_t col = 0; col < n; ++col) {
            for (std::uint32_t b = 0; b < kt; ++b) {
                const std::byte* blk = raw.data() + (((std::size_t{col} * kt) + b) * ttiom::ops::kQ8BlockBytes);
                const std::uint16_t d_bits = static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(blk[0])) |
                                             (static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(blk[1])) << 8U);
                const float d = ttiom::ops::q8_widen_binary16(d_bits);
                for (std::uint32_t i = 0; i < 32U; ++i) {
                    const int qv = static_cast<std::int8_t>(std::to_integer<std::uint8_t>(blk[2U + i]));
                    out[(std::size_t{col} * k) + (b * 32U) + i] = d * static_cast<float>(qv);
                }
            }
        }
        return out;
    };

    // Expand [lowrank + 4] raw Q8 blocks to either fused [288] (0..259 valid, 260..287 zero)
    // or unfused [384] (0..255 down, 256+32*s inject, rest zero).
    const auto expand_di_q8 = [&](std::span<const std::byte> compact, bool fused_layout) {
        const std::size_t rb = std::size_t{kHc / 32U} * ttiom::ops::kQ8BlockBytes;
        const std::uint32_t n_out = fused_layout ? kFusedDiN : kUnfusedDiN;
        std::vector<std::byte> out(std::size_t{n_out} * rb, std::byte{0});
        std::memcpy(out.data(), compact.data(), std::size_t{kLow} * rb);
        for (std::uint32_t s = 0; s < kStreams; ++s) {
            const std::uint32_t dst_col = fused_layout ? (kLow + s) : (kLow + (s * 32U));
            std::memcpy(out.data() + (std::size_t{dst_col} * rb), compact.data() + (std::size_t{kLow + s} * rb), rb);
        }
        return out;
    };

    const std::vector<std::byte> raw_l0_attn_di = make_q8_raw(kHc, kLow + kStreams, 1U);
    const std::vector<std::byte> raw_l0_attn_up = make_q8_raw(kLow, kHc, 3U);
    const std::vector<std::byte> raw_l0_mlp_di = make_q8_raw(kHc, kLow + kStreams, 5U);
    const std::vector<std::byte> raw_l0_mlp_up = make_q8_raw(kLow, kHc, 7U);
    const std::vector<std::byte> raw_l1_attn_di = make_q8_raw(kHc, kLow + kStreams, 11U);
    const std::vector<std::byte> raw_l1_attn_up = make_q8_raw(kLow, kHc, 13U);
    const std::vector<std::byte> raw_l1_mlp_di = make_q8_raw(kHc, kLow + kStreams, 17U);
    const std::vector<std::byte> raw_l1_mlp_up = make_q8_raw(kLow, kHc, 19U);
    const std::vector<std::byte> raw_final_down = make_q8_raw(kHc, kLow, 23U);
    const std::vector<std::byte> raw_final_up = make_q8_raw(kLow, kHc, 29U);

    const std::vector<std::byte> norm_bf16 = [&] {
        std::vector<std::byte> v(std::size_t{kHc} * 2U);
        for (std::uint32_t i = 0; i < kHc; ++i) {
            const float val = 0.0625f * static_cast<float>((i % 7U));  // zero-centred norm weight
            const std::uint16_t h = std::bit_cast<std::uint16_t>(bfloat16(val));
            std::memcpy(v.data() + (std::size_t{i} * 2U), &h, 2U);
        }
        return v;
    }();

    const auto table = q::dram_sharded_table(ttnn::DataType::BFLOAT16);

    enum class LayerMode : std::uint8_t { Bf16FromBf16, Bf16FromQ8Off, Bfp8FromKQuant, Q8Code };

    const auto build_weights = [&](bool gr_fused, LayerMode l0_mode, LayerMode l1_mode, LayerMode top_mode) {
        ttiom::dense::GgufUploadPlan up;

        const auto add_norm = [&](int layer, std::string suffix) {
            const std::string full = layer < 0 ? suffix : ("layers." + std::to_string(layer) + "." + suffix);
            ttiom::dense::MatrixRequest req;
            req.internal_name = full;
            req.family = "norm";
            req.rows = 1U;
            req.cols = kHc;
            req.stage_dtype = ttnn::DataType::BFLOAT16;
            req.layout = ttiom::dense::LayoutKind::Interleaved;
            ttiom::dense::GgufTensorSpec s;
            s.internal_name = full;
            s.layer = layer;
            s.rows = 1U;
            s.cols = kHc;
            s.dtype = ttnn::DataType::BFLOAT16;
            s.plan = ttiom::dense::resolve_matrix_plan(req, ttiom::dense::DensePolicy{}, {});
            s.produce_pages = [&norm_bf16](
                                  const ttiom::GgufSet&, std::uint32_t, std::uint32_t, std::vector<std::byte>& out) {
                ttiom::dense::tilize_nk_bf16(norm_bf16, 1U, kHc, out);
            };
            up.tensors.push_back(std::move(s));
        };

        const auto add_gr_down = [&](int layer,
                                     std::string suffix,
                                     const std::vector<std::byte>& compact_raw,
                                     bool has_post,
                                     LayerMode mode) {
            const std::string full = layer < 0 ? suffix : ("layers." + std::to_string(layer) + "." + suffix);
            const std::uint32_t n_cols = has_post ? (gr_fused ? kFusedDiN : kUnfusedDiN) : kLow;
            const std::vector<std::byte> expanded_q8 = has_post ? expand_di_q8(compact_raw, gr_fused) : compact_raw;
            const std::vector<float> expanded_f32 = dequant_q8_f32(expanded_q8, kHc, n_cols);
            const bool use_q8 = mode == LayerMode::Q8Code;
            const bool use_bfp8 = mode == LayerMode::Bfp8FromKQuant;

            ttiom::dense::MatrixRequest req;
            req.internal_name = full;
            req.family = "gr_hc";
            req.rows = kHc;
            req.cols = n_cols;
            req.stage_dtype = use_bfp8 ? ttnn::DataType::BFLOAT8_B : ttnn::DataType::BFLOAT16;
            req.fidelity = ttiom::dense::Fidelity::HiFi4;
            req.gr_fused = gr_fused;
            req.stream_eligible = true;
            const ttiom::gguf::Type src_type = (mode == LayerMode::Bf16FromBf16)
                                                   ? ttiom::gguf::Type::BF16
                                                   : (use_bfp8 ? ttiom::gguf::Type::Q4_K : ttiom::gguf::Type::Q8_0);
            req.sources = {{.type = src_type, .dims = {kHc, n_cols}}};

            ttiom::dense::MatrixConstraints c;
            c.dram_banks = kBanks;
            c.dram_cores = 110;
            if (gr_fused) {
                req.layout = ttiom::dense::LayoutKind::FusedGrDown;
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
                (mode == LayerMode::Bf16FromBf16)
                    ? ttiom::dense::DensePolicy{}
                    : ttiom::dense::parse_dense_policy(false, false, false, /*q8_codes=*/use_bfp8 || use_q8, "", "");
            ttiom::dense::GgufTensorSpec s;
            s.internal_name = full;
            s.layer = layer;
            s.rows = kHc;
            s.cols = n_cols;
            s.plan = ttiom::dense::resolve_matrix_plan(req, pol, c);

            auto dense_prod = [expanded_f32, gr_fused, n_cols, use_bfp8](
                                  const ttiom::GgufSet&,
                                  std::uint32_t first_col,
                                  std::uint32_t padded_cols,
                                  std::vector<std::byte>& out) {
                std::vector<float> scaled = expanded_f32;
                if (gr_fused) {
                    for (float& v : scaled) {
                        v *= 0.25f;  // ordinary fused gr_down folds 1/4 at load
                    }
                }
                const std::uint32_t valid_n = std::min(n_cols - first_col, padded_cols);
                const std::span<const float> slice(
                    scaled.data() + (std::size_t{first_col} * kHc), std::size_t{valid_n} * kHc);
                if (use_bfp8) {
                    ttiom::dense::tilize_kn_f32_to_bfp8(slice, kHc, valid_n, padded_cols, out);
                } else {
                    ttiom::dense::tilize_kn_f32_to_bf16(slice, kHc, valid_n, padded_cols, out);
                }
                if (gr_fused) {
                    ttiom::ops::pack_gr_down_inplace(
                        out,
                        use_bfp8 ? ttiom::dense::kBfp8TileBytes : ttiom::dense::kBf16TileBytes,
                        kHc / 32U,
                        n_cols / 32U,
                        kBanks);
                }
            };

            if (use_q8) {
                REQUIRE(s.plan.logical == ttiom::dense::LogicalFormat::Q8Code);
                REQUIRE(s.plan.storage == ttnn::DataType::BFLOAT8_B);
                s.dtype = ttnn::DataType::BFLOAT8_B;
                ttiom::dense::Q8PageSpec q8s;
                if (gr_fused) {
                    q8s.produce = [expanded_q8, n_cols](
                                      const ttiom::GgufSet&,
                                      std::uint32_t,
                                      std::uint32_t,
                                      std::vector<std::byte>& code,
                                      std::vector<std::byte>& scale) -> std::optional<ttiom::ops::Q8CodeError> {
                        const auto geom = ttiom::ops::q8_code_geometry(kHc, n_cols, 1U);
                        code.assign(geom.padded_code_bytes, std::byte{0});
                        scale.assign(geom.padded_scale_bytes, std::byte{0});
                        return ttiom::ops::pack_q8_0_bank_local(expanded_q8, kHc, n_cols, 1U, code, scale);
                    };
                    q8s.code_device_spec = [n_cols](ttnn::MeshDevice& dev) {
                        return tt::tt_metal::TensorSpec(
                            ttnn::Shape({1U, 1U, n_cols, kHc}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::BFLOAT8_B,
                                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                                ttiom::ops::gr_down_weight_memory_config(kHc, n_cols, ttnn::DataType::BFLOAT8_B, dev)));
                    };
                    q8s.scale_device_spec = [n_cols](ttnn::MeshDevice& dev) {
                        return tt::tt_metal::TensorSpec(
                            ttnn::Shape({1U, 1U, n_cols / 32U, kHc}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::UINT16,
                                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                                ttiom::ops::gr_down_scale_memory_config(kHc, n_cols, dev)));
                    };
                } else {
                    q8s.produce = [expanded_q8, n_cols](
                                      const ttiom::GgufSet&,
                                      std::uint32_t,
                                      std::uint32_t,
                                      std::vector<std::byte>& code,
                                      std::vector<std::byte>& scale) -> std::optional<ttiom::ops::Q8CodeError> {
                        const auto geom = ttiom::ops::q8_code_geometry(kHc, n_cols, kBanks);
                        code.assign(geom.padded_code_bytes, std::byte{0});
                        scale.assign(geom.padded_scale_bytes, std::byte{0});
                        return ttiom::ops::pack_q8_0_bank_local(expanded_q8, kHc, n_cols, kBanks, code, scale);
                    };
                    q8s.code_device_spec = [n_cols](ttnn::MeshDevice& dev) {
                        const auto info = ttiom::ops::dense_stream_device_info(dev);
                        const auto p = ttiom::ops::plan_q8_code_matmul(kHc, n_cols, info);
                        return tt::tt_metal::TensorSpec(
                            ttnn::Shape({1U, 1U, p.geometry.nt_per_bank * 32U, p.geometry.banks * p.geometry.k}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::BFLOAT8_B,
                                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                                ttiom::ops::q8_code_weight_memory_config(p, dev)));
                    };
                    q8s.scale_device_spec = [n_cols](ttnn::MeshDevice& dev) {
                        const auto info = ttiom::ops::dense_stream_device_info(dev);
                        const auto p = ttiom::ops::plan_q8_code_matmul(kHc, n_cols, info);
                        return tt::tt_metal::TensorSpec(
                            ttnn::Shape({1U, 1U, p.geometry.nt_per_bank, p.geometry.banks * p.geometry.k}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::UINT16,
                                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                                ttiom::ops::q8_code_scale_memory_config(p, dev)));
                    };
                }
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
                if (gr_fused) {
                    s.device_spec = [n_cols, w_dtype](ttnn::MeshDevice& dev) {
                        return tt::tt_metal::TensorSpec(
                            ttnn::Shape({1U, 1U, n_cols, kHc}),
                            tt::tt_metal::TensorLayout(
                                w_dtype,
                                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                                ttiom::ops::gr_down_weight_memory_config(kHc, n_cols, w_dtype, dev)));
                    };
                }
            }
            up.tensors.push_back(std::move(s));
        };

        const auto add_gr_up =
            [&](int layer, std::string suffix, const std::vector<std::byte>& raw_up, LayerMode mode) {
                const std::string full = layer < 0 ? suffix : ("layers." + std::to_string(layer) + "." + suffix);
                const std::vector<float> f32_up = dequant_q8_f32(raw_up, kLow, kHc);
                const bool use_q8 = mode == LayerMode::Q8Code;
                const bool use_bfp8 = mode == LayerMode::Bfp8FromKQuant;

                ttiom::dense::MatrixRequest req;
                req.internal_name = full;
                req.family = "gr_hc";
                req.rows = kLow;
                req.cols = kHc;
                req.stage_dtype = use_bfp8 ? ttnn::DataType::BFLOAT8_B : ttnn::DataType::BFLOAT16;
                req.fidelity = ttiom::dense::Fidelity::HiFi4;
                req.gr_fused = gr_fused;
                req.stream_eligible = true;
                req.layout = gr_fused ? ttiom::dense::LayoutKind::BankOrder : ttiom::dense::LayoutKind::Interleaved;
                const ttiom::gguf::Type src_type = (mode == LayerMode::Bf16FromBf16)
                                                       ? ttiom::gguf::Type::BF16
                                                       : (use_bfp8 ? ttiom::gguf::Type::Q4_K : ttiom::gguf::Type::Q8_0);
                req.sources = {{.type = src_type, .dims = {kLow, kHc}}};

                ttiom::dense::MatrixConstraints c;
                c.dram_banks = kBanks;
                c.dram_cores = 110;
                const ttiom::dense::DensePolicy pol =
                    (mode == LayerMode::Bf16FromBf16)
                        ? ttiom::dense::DensePolicy{}
                        : ttiom::dense::parse_dense_policy(
                              false, false, false, /*q8_codes=*/use_bfp8 || use_q8, "", "");

                ttiom::dense::GgufTensorSpec s;
                s.internal_name = full;
                s.layer = layer;
                s.rows = kLow;
                s.cols = kHc;
                s.plan = ttiom::dense::resolve_matrix_plan(req, pol, c);

                auto dense_prod = [f32_up, gr_fused, use_bfp8](
                                      const ttiom::GgufSet&,
                                      std::uint32_t first_col,
                                      std::uint32_t padded_cols,
                                      std::vector<std::byte>& out) {
                    const std::uint32_t valid_n = std::min(kHc - first_col, padded_cols);
                    const std::span<const float> slice(
                        f32_up.data() + (std::size_t{first_col} * kLow), std::size_t{valid_n} * kLow);
                    if (use_bfp8) {
                        ttiom::dense::tilize_kn_f32_to_bfp8(slice, kLow, valid_n, padded_cols, out);
                    } else {
                        ttiom::dense::tilize_kn_f32_to_bf16(slice, kLow, valid_n, padded_cols, out);
                    }
                    if (gr_fused) {
                        ttiom::ops::pack_bank_local_nmajor_inplace(
                            out,
                            use_bfp8 ? ttiom::dense::kBfp8TileBytes : ttiom::dense::kBf16TileBytes,
                            kLow / 32U,
                            kHc / 32U,
                            kBanks);
                    }
                };

                if (use_q8) {
                    REQUIRE(s.plan.logical == ttiom::dense::LogicalFormat::Q8Code);
                    REQUIRE(s.plan.storage == ttnn::DataType::BFLOAT8_B);
                    s.dtype = ttnn::DataType::BFLOAT8_B;
                    ttiom::dense::Q8PageSpec q8s;
                    q8s.produce = [raw_up](
                                      const ttiom::GgufSet&,
                                      std::uint32_t,
                                      std::uint32_t,
                                      std::vector<std::byte>& code,
                                      std::vector<std::byte>& scale) -> std::optional<ttiom::ops::Q8CodeError> {
                        const auto geom = ttiom::ops::q8_code_geometry(kLow, kHc, kBanks);
                        code.assign(geom.padded_code_bytes, std::byte{0});
                        scale.assign(geom.padded_scale_bytes, std::byte{0});
                        return ttiom::ops::pack_q8_0_bank_local(raw_up, kLow, kHc, kBanks, code, scale);
                    };
                    q8s.code_device_spec = [](ttnn::MeshDevice& dev) {
                        const auto info = ttiom::ops::dense_stream_device_info(dev);
                        const auto p = ttiom::ops::plan_q8_code_matmul(kLow, kHc, info);
                        return tt::tt_metal::TensorSpec(
                            ttnn::Shape({1U, 1U, p.geometry.nt_per_bank * 32U, p.geometry.banks * p.geometry.k}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::BFLOAT8_B,
                                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                                ttiom::ops::q8_code_weight_memory_config(p, dev)));
                    };
                    q8s.scale_device_spec = [](ttnn::MeshDevice& dev) {
                        const auto info = ttiom::ops::dense_stream_device_info(dev);
                        const auto p = ttiom::ops::plan_q8_code_matmul(kLow, kHc, info);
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
                    if (gr_fused) {
                        s.device_spec = [w_dtype](ttnn::MeshDevice& dev) {
                            const auto dg = dev.dram_grid_size();
                            const tt::tt_metal::CoreRangeSet dram_grid(
                                tt::tt_metal::CoreRange({0, 0}, {dg.x - 1, dg.y - 1}));
                            const std::uint32_t nt_per_bank = (kHc / 32U) / kBanks;
                            const tt::tt_metal::MemoryConfig mc(
                                tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED,
                                tt::tt_metal::BufferType::DRAM,
                                tt::tt_metal::ShardSpec(
                                    dram_grid, {nt_per_bank * 32U, kLow}, tt::tt_metal::ShardOrientation::ROW_MAJOR));
                            return tt::tt_metal::TensorSpec(
                                ttnn::Shape({1U, 1U, nt_per_bank * 32U, kBanks * kLow}),
                                tt::tt_metal::TensorLayout(w_dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
                        };
                    }
                }
                up.tensors.push_back(std::move(s));
            };

        // Layer 0, Layer 1, Top final mix.
        add_norm(0, "attn_hyper_connection.hc_norm.weight");
        add_gr_down(0, "attn_hyper_connection.down_inject.weight", raw_l0_attn_di, true, l0_mode);
        add_gr_up(0, "attn_hyper_connection.input_mix_weight_up.weight", raw_l0_attn_up, l0_mode);
        add_norm(0, "mlp_hyper_connection.hc_norm.weight");
        add_gr_down(0, "mlp_hyper_connection.down_inject.weight", raw_l0_mlp_di, true, l0_mode);
        add_gr_up(0, "mlp_hyper_connection.input_mix_weight_up.weight", raw_l0_mlp_up, l0_mode);

        add_norm(1, "attn_hyper_connection.hc_norm.weight");
        add_gr_down(1, "attn_hyper_connection.down_inject.weight", raw_l1_attn_di, true, l1_mode);
        add_gr_up(1, "attn_hyper_connection.input_mix_weight_up.weight", raw_l1_attn_up, l1_mode);
        add_norm(1, "mlp_hyper_connection.hc_norm.weight");
        add_gr_down(1, "mlp_hyper_connection.down_inject.weight", raw_l1_mlp_di, true, l1_mode);
        add_gr_up(1, "mlp_hyper_connection.input_mix_weight_up.weight", raw_l1_mlp_up, l1_mode);

        add_norm(q::kTopLayer, "hyper_connection_mixer.hc_norm.weight");
        add_gr_down(
            q::kTopLayer, "hyper_connection_mixer.input_mix_weight_down.weight", raw_final_down, false, top_mode);
        add_gr_up(q::kTopLayer, "hyper_connection_mixer.input_mix_weight_up.weight", raw_final_up, top_mode);

        return ttiom::dense::Weights(device(), dummy_set, table, up, std::vector<int>{0, 1}, true);
    };

    const auto make_input = [](std::uint32_t rows, std::uint32_t cols, std::uint32_t seed) {
        std::vector<float> v(std::size_t{rows} * cols);
        for (std::uint32_t r = 0; r < rows; ++r) {
            for (std::uint32_t c = 0; c < cols; ++c) {
                const float x =
                    static_cast<float>(static_cast<int>(((r * 19U) + (c * 7U) + seed) % 33U) - 16) * 0.0625f;
                v[(std::size_t{r} * cols) + c] = static_cast<float>(bfloat16(x));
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

    // 1. Standalone GR (gr_fused=false): mixed Q8 layer 0 (N=384) + WidthSharded BF16 layer 1 (sharded_width_=512)
    //    + Q8 final mix. Also verifies 256x8192 GR up with BF16 inputs against FP32 dequantized-block oracle
    //    within per-output gamma_K * sum|d*q*x|, and 1/4 applied once on down & post.
    const std::vector<float> in_32 = make_input(32U, kHc, 1U);
    std::vector<float> standalone_l0_x32;
    std::vector<float> standalone_l0_post;
    std::vector<float> standalone_final_x32;
    {
        const ttiom::dense::Weights w_mixed =
            build_weights(/*gr_fused=*/false, LayerMode::Q8Code, LayerMode::Bfp8FromKQuant, LayerMode::Q8Code);
        const q::Precision prec{.hc = true, .qsa = true, .indexer = true, .router = true};
        q::RecipeOptions opts;
        opts.layers = {0, 1};
        opts.top = true;
        opts.allocate_state = false;
        q::SessionState state;
        q::Buffers bufs(device(), 32, false);
        q::StepTables tables(device(), 1);
        ttiom::dense::ShapeEnv shape_env{.device = device(), .config = dummy_cfg, .rows = 4};
        q::StageEnv env{
            .device = device(),
            .args = args,
            .weights = w_mixed,
            .options = opts,
            .buffers = bufs,
            .tables = tables,
            .R = 32,
            .precision = prec,
            .shape = shape_env,
            .state = state,
            .gr_fused = false,
            .gr_deferred_norm = false};
        auto read_attn = q::make_gr_read(env, q::Sublayer::attn);
        auto read_final = q::make_gr_read(
            env,
            q::GrReadSpec{
                .points = "final",
                .weights = "hyper_connection_mixer.",
                .top = true,
                .in = bufs.streams,
                .x = nullptr,
                .x32 = bufs.attn_x32,
                .post = nullptr,
                .share = read_attn.get(),
                .fused_norm = q::FusedNorm::Always,
                .post_to_l1 = false});

        // Capture attn.gr.up with BF16-rounded act input to check exact 256x8192 FP32 oracle bound.
        struct UpCapture final : ttiom::dense::PointSink {
            std::vector<float> down_val;
            std::vector<float> up_val;
            void step_begin(const ttiom::dense::Step&) override {}
            bool runs_layer(int) const override { return true; }
            void at_point(std::string_view name, int, ttnn::Tensor& t, int, const ttiom::dense::PointMap*) override {
                if (name == "attn.gr.down") {
                    down_val = t::read_floats(t);
                } else if (name == "attn.gr.up") {
                    up_val = t::read_floats(t);
                }
            }
            void step_end() override {}
        } cap;
        shape_env.points = &cap;

        ttnn::copy(upload_f32(in_32, 32U, kHc), bufs.streams);
        read_attn->run(0);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        standalone_l0_x32 = t::read_floats(bufs.attn_x32);
        standalone_l0_post = t::read_floats(bufs.attn_post);

        // Build BF16-rounded act = bf16(silu(down / 4)) and check 256x8192 q8_code_matmul directly against oracle.
        REQUIRE(cap.down_val.size() == std::size_t{32U} * kLow);
        std::vector<float> act_bf16_f32(std::size_t{4U} * kLow);
        for (std::size_t i = 0; i < act_bf16_f32.size(); ++i) {
            const float x = cap.down_val[i] * 0.25f;
            const float s = x / (1.0f + std::exp(-x));
            act_bf16_f32[i] = static_cast<float>(bfloat16(s));
        }
        const ttiom::test::q8::Reference up_ref =
            ttiom::test::q8::reference_matmul(raw_l0_attn_up, kLow, kHc, act_bf16_f32, 4U);
        // Also run ops::q8_code_matmul directly with BF16 inputs (AC 2 exact BF16-input 256x8192 check).
        std::vector<bfloat16> act_bf16_pad(std::size_t{32U} * kLow, bfloat16(0.0f));
        for (std::size_t i = 0; i < act_bf16_f32.size(); ++i) {
            act_bf16_pad[i] = bfloat16(act_bf16_f32[i]);
        }
        const ttnn::Tensor act_t = ttnn::Tensor::from_vector(
            act_bf16_pad,
            tt::tt_metal::TensorSpec(
                ttnn::Shape({1U, 1U, 32U, kLow}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::BFLOAT16,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{})),
            &device());
        ttnn::Tensor up_out = ttnn::zeros(
            ttnn::Shape({1U, 1U, 32U, kHc}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::TILE,
            std::ref(device()),
            tt::tt_metal::MemoryConfig{});
        ttiom::ops::Q8CodeMatmulConfig up_cfg;
        up_cfg.m_live = 4U;
        up_cfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
        ttiom::ops::q8_code_matmul(
            act_t,
            w_mixed.at(0, "attn_hyper_connection.input_mix_weight_up.weight"),
            w_mixed.scale_at(0, "attn_hyper_connection.input_mix_weight_up.weight"),
            up_out,
            up_cfg);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        const std::vector<float> got_up = t::read_floats(up_out);
        const auto up_chk =
            ttiom::test::q8::check_bound(std::span<const float>(got_up).first(4U * kHc), up_ref, 4U, kHc);
        CHECK(up_chk.failures == 0U);

        // Layer 1 (WidthSharded BF16, sharded_width_=512) and Top (Q8 final mix) both run cleanly in the same stage.
        shape_env.points = nullptr;
        read_attn->run(1);
        read_final->run(q::kTopLayer);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        standalone_final_x32 = t::read_floats(bufs.attn_x32);
    }

    // 2. Fused GR (gr_fused=true, R=32): mixed Q8 layer 0 + K-quant Bfp8B layer 1 (both BFLOAT8_B storage) + Q8 final
    //    mix, live rows 1..4 / Score(16) / Verify(4), single-trace replay across changing live_rows 1..4, and
    //    gr_deferred_norm=true per-site fallback.
    const ttiom::dense::Weights w_fused_mixed =
        build_weights(/*gr_fused=*/true, LayerMode::Q8Code, LayerMode::Bfp8FromKQuant, LayerMode::Q8Code);
    const ttiom::dense::Weights w_fused_bf16 =
        build_weights(/*gr_fused=*/true, LayerMode::Bf16FromBf16, LayerMode::Bf16FromBf16, LayerMode::Bf16FromBf16);
    const std::vector<float> attn_y_32 = make_input(32U, kHidden, 41U);
    const std::vector<float> routed_32 = make_input(32U, kHidden, 43U);
    const std::vector<float> shared_32 = make_input(32U, kHidden, 47U);

    const auto run_fused_chain = [&](bool deferred, int live_rows, bool with_trace) {
        const q::Precision prec{.hc = true, .qsa = true, .indexer = true, .router = true};
        q::RecipeOptions opts;
        opts.layers = {0, 1};
        opts.top = true;
        opts.allocate_state = false;
        q::SessionState state;
        q::Buffers bufs(device(), 32, true);
        q::StepTables tables(device(), 1);
        tables.add("live_rows", {1U, 1U});
        tables.host("live_rows", 0)[0] = static_cast<std::uint32_t>(live_rows);
        tables.write(0);
        ttiom::dense::ShapeEnv shape_env{.device = device(), .config = dummy_cfg, .rows = live_rows};
        q::StageEnv env{
            .device = device(),
            .args = args,
            .weights = w_fused_mixed,
            .options = opts,
            .buffers = bufs,
            .tables = tables,
            .R = 32,
            .precision = prec,
            .shape = shape_env,
            .state = state,
            .gr_fused = true,
            .gr_deferred_norm = deferred};

        auto read_attn = q::make_gr_read(env, q::Sublayer::attn);
        auto write_attn = q::make_gr_write(env, q::Sublayer::attn, read_attn.get());
        auto read_ffn = q::make_gr_read(env, q::Sublayer::ffn, read_attn.get());
        auto write_ffn = q::make_gr_write(env, q::Sublayer::ffn, read_attn.get());
        auto read_final = q::make_gr_read(
            env,
            q::GrReadSpec{
                .points = "final",
                .weights = "hyper_connection_mixer.",
                .top = true,
                .in = bufs.streams,
                .x = nullptr,
                .x32 = bufs.attn_x32,
                .post = nullptr,
                .share = read_attn.get(),
                .fused_norm = q::FusedNorm::Skip,
                .post_to_l1 = false});

        const auto seed_inputs = [&] {
            ttnn::copy(upload_f32(in_32, 32U, kHc), bufs.streams);
            ttnn::copy(upload_f32(attn_y_32, 32U, kHidden), bufs.attn_y);
            ttnn::copy(upload_f32(routed_32, 32U, kHidden), bufs.routed);
            ttnn::copy(upload_f32(shared_32, 32U, kHidden), bufs.shared_y);
        };
        const auto body = [&] {
            read_attn->run(0);              // Q8 layer 0 attn
            write_attn->run(0);             // Q8 layer 0 ffn (deferred fallback)
            read_ffn->run(0);               // Q8 layer 0 ffn up
            write_ffn->run(0);              // BF16 layer 1 attn (deferred native!)
            read_attn->run(1);              // BF16 layer 1 attn up
            write_attn->run(1);             // BF16 layer 1 ffn (deferred native!)
            read_ffn->run(1);               // BF16 layer 1 ffn up
            write_ffn->run(1);              // Q8 final mix down (deferred fallback)
            read_final->run(q::kTopLayer);  // Q8 final mix up
        };

        seed_inputs();
        body();
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        const std::vector<float> eager_final = t::read_floats(bufs.attn_x32);

        if (with_trace) {
            const auto tid = trace::begin_trace_capture(&device(), ttnn::QueueId{0});
            body();
            trace::end_trace_capture(&device(), tid, ttnn::QueueId{0});
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

            seed_inputs();
            expect_no_allocation(device(), [&] { trace::execute_trace(&device(), tid, ttnn::QueueId{0}, true); });
            const std::vector<float> traced_final = t::read_floats(bufs.attn_x32);
            trace::release_trace(&device(), tid);
            const auto n = static_cast<std::size_t>(live_rows) * kHidden;
            CHECK(bitwise_equal(
                std::span<const float>(traced_final).first(n), std::span<const float>(eager_final).first(n)));
        }
        return eager_final;
    };

    // Non-deferred vs deferred (Q8 per-site fallback + K-quant Bfp8B native deferred): live rows 1..4 & 16 + trace.
    for (const int live_rows : {1, 2, 3, 4, 16}) {
        CAPTURE(live_rows);
        const std::vector<float> ref_non_def = run_fused_chain(/*deferred=*/false, live_rows, /*with_trace=*/false);
        const std::vector<float> got_def = run_fused_chain(/*deferred=*/true, live_rows, /*with_trace=*/live_rows == 2);
        const auto n = static_cast<std::size_t>(live_rows) * kHidden;
        // Layer 1 is Bfp8B and runs native ops::gr_site_deferred (Numeric class vs gr_write_norm+gr_down).
        CHECK(rel_l2(std::span<const float>(got_def).first(n), std::span<const float>(ref_non_def).first(n)) < 1e-2);
    }

    // Single captured trace replayed across changing live_rows 1..4 (device table update, zero allocation, bitwise).
    {
        const q::Precision prec{.hc = true, .qsa = true, .indexer = true, .router = true};
        q::RecipeOptions opts;
        opts.layers = {0, 1};
        opts.top = true;
        opts.allocate_state = false;
        q::SessionState state;
        q::Buffers bufs(device(), 32, true);
        q::StepTables tables(device(), 1);
        tables.add("live_rows", {1U, 1U});
        tables.host("live_rows", 0)[0] = 4U;
        tables.write(0);
        ttiom::dense::ShapeEnv shape_env{.device = device(), .config = dummy_cfg, .rows = 4};
        q::StageEnv env{
            .device = device(),
            .args = args,
            .weights = w_fused_mixed,
            .options = opts,
            .buffers = bufs,
            .tables = tables,
            .R = 32,
            .precision = prec,
            .shape = shape_env,
            .state = state,
            .gr_fused = true,
            .gr_deferred_norm = false};
        auto read_attn = q::make_gr_read(env, q::Sublayer::attn);
        auto write_attn = q::make_gr_write(env, q::Sublayer::attn, read_attn.get());
        auto read_ffn = q::make_gr_read(env, q::Sublayer::ffn, read_attn.get());
        auto write_ffn = q::make_gr_write(env, q::Sublayer::ffn, read_attn.get());
        auto read_final = q::make_gr_read(
            env,
            q::GrReadSpec{
                .points = "final",
                .weights = "hyper_connection_mixer.",
                .top = true,
                .in = bufs.streams,
                .x = nullptr,
                .x32 = bufs.attn_x32,
                .post = nullptr,
                .share = read_attn.get(),
                .fused_norm = q::FusedNorm::Skip,
                .post_to_l1 = false});
        const auto seed_inputs = [&] {
            ttnn::copy(upload_f32(in_32, 32U, kHc), bufs.streams);
            ttnn::copy(upload_f32(attn_y_32, 32U, kHidden), bufs.attn_y);
            ttnn::copy(upload_f32(routed_32, 32U, kHidden), bufs.routed);
            ttnn::copy(upload_f32(shared_32, 32U, kHidden), bufs.shared_y);
        };
        const auto body = [&] {
            read_attn->run(0);
            write_attn->run(0);
            read_ffn->run(0);
            write_ffn->run(0);
            read_attn->run(1);
            write_attn->run(1);
            read_ffn->run(1);
            write_ffn->run(1);
            read_final->run(q::kTopLayer);
        };
        // Warmup & capture one trace.
        seed_inputs();
        body();
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        const auto tid = trace::begin_trace_capture(&device(), ttnn::QueueId{0});
        body();
        trace::end_trace_capture(&device(), tid, ttnn::QueueId{0});
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

        for (const int live_rows : {1, 2, 3, 4}) {
            CAPTURE(live_rows);
            tables.host("live_rows", 0)[0] = static_cast<std::uint32_t>(live_rows);
            tables.write(0);
            seed_inputs();
            body();
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            const std::vector<float> eager = t::read_floats(bufs.attn_x32);

            seed_inputs();
            expect_no_allocation(device(), [&] { trace::execute_trace(&device(), tid, ttnn::QueueId{0}, true); });
            const std::vector<float> replayed = t::read_floats(bufs.attn_x32);
            const auto n = static_cast<std::size_t>(live_rows) * kHidden;
            CHECK(bitwise_equal(std::span<const float>(replayed).first(n), std::span<const float>(eager).first(n)));
        }
        trace::release_trace(&device(), tid);
    }

    // Pure-Q8 layer 0 sites with gr_deferred_norm=true fall back to gr_write_norm + gr_down(Q8Code): bitwise equal.
    {
        const auto run_l0_only = [&](bool deferred) {
            const q::Precision prec{.hc = true, .qsa = true, .indexer = true, .router = true};
            q::RecipeOptions opts;
            opts.layers = {0, 1};
            opts.top = true;
            opts.allocate_state = false;
            q::SessionState state;
            q::Buffers bufs(device(), 32, true);
            q::StepTables tables(device(), 1);
            tables.add("live_rows", {1U, 1U});
            tables.host("live_rows", 0)[0] = 4U;
            tables.write(0);
            ttiom::dense::ShapeEnv shape_env{.device = device(), .config = dummy_cfg, .rows = 4};
            q::StageEnv env{
                .device = device(),
                .args = args,
                .weights = w_fused_mixed,
                .options = opts,
                .buffers = bufs,
                .tables = tables,
                .R = 32,
                .precision = prec,
                .shape = shape_env,
                .state = state,
                .gr_fused = true,
                .gr_deferred_norm = deferred};
            auto read_attn = q::make_gr_read(env, q::Sublayer::attn);
            auto write_attn = q::make_gr_write(env, q::Sublayer::attn, read_attn.get());
            auto read_ffn = q::make_gr_read(env, q::Sublayer::ffn, read_attn.get());
            ttnn::copy(upload_f32(in_32, 32U, kHc), bufs.streams);
            ttnn::copy(upload_f32(attn_y_32, 32U, kHidden), bufs.attn_y);
            read_attn->run(0);
            write_attn->run(0);
            read_ffn->run(0);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            return t::read_floats(bufs.ffn_x);
        };
        const std::vector<float> ref_l0 = run_l0_only(false);
        const std::vector<float> def_l0 = run_l0_only(true);
        CHECK(bitwise_equal(
            std::span<const float>(def_l0).first(4U * kHidden), std::span<const float>(ref_l0).first(4U * kHidden)));
    }

    // Verify fused Q8 GR agrees closely with standalone Q8 GR on layer 0 attn (confirms 1/4 applied once on both).
    {
        const q::Precision prec{.hc = true, .qsa = true, .indexer = true, .router = true};
        q::RecipeOptions opts;
        opts.layers = {0, 1};
        opts.top = true;
        opts.allocate_state = false;
        q::SessionState state;
        q::Buffers bufs(device(), 32, false);  // DRAM branch of FusedGrRead
        q::StepTables tables(device(), 1);
        tables.add("live_rows", {1U, 1U});
        tables.host("live_rows", 0)[0] = 4U;
        tables.write(0);
        ttiom::dense::ShapeEnv shape_env{.device = device(), .config = dummy_cfg, .rows = 4};
        q::StageEnv env{
            .device = device(),
            .args = args,
            .weights = w_fused_mixed,
            .options = opts,
            .buffers = bufs,
            .tables = tables,
            .R = 32,
            .precision = prec,
            .shape = shape_env,
            .state = state,
            .gr_fused = true,
            .gr_deferred_norm = false};
        auto read_attn = q::make_gr_read(
            env,
            q::GrReadSpec{
                .points = "attn",
                .weights = "attn_hyper_connection.",
                .top = false,
                .in = bufs.streams,
                .x = &bufs.attn_x,
                .x32 = bufs.attn_x32,
                .post = &bufs.attn_post,
                .share = nullptr,
                .fused_norm = q::FusedNorm::Always,
                .post_to_l1 = false});
        auto read_final = q::make_gr_read(
            env,
            q::GrReadSpec{
                .points = "final",
                .weights = "hyper_connection_mixer.",
                .top = true,
                .in = bufs.streams,
                .x = nullptr,
                .x32 = bufs.attn_x32,
                .post = nullptr,
                .share = read_attn.get(),
                .fused_norm = q::FusedNorm::Always,
                .post_to_l1 = false});
        ttnn::copy(upload_f32(in_32, 32U, kHc), bufs.streams);
        read_attn->run(0);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        const std::vector<float> fused_x32 = t::read_floats(bufs.attn_x32);
        const std::vector<float> fused_post = t::read_floats(bufs.attn_post);
        const auto active_post = [](const std::vector<float>& post_128, std::uint32_t rows) {
            std::vector<float> v;
            v.reserve(std::size_t{rows} * kStreams);
            for (std::uint32_t r = 0; r < rows; ++r) {
                for (std::uint32_t s = 0; s < kStreams; ++s) {
                    v.push_back(post_128[(std::size_t{r} * 128U) + (s * 32U)]);
                }
            }
            return v;
        };
        CHECK(
            rel_l2(
                std::span<const float>(fused_x32).first(4U * kHidden),
                std::span<const float>(standalone_l0_x32).first(4U * kHidden)) < 1e-2);
        CHECK(rel_l2(active_post(fused_post, 4U), active_post(standalone_l0_post, 4U)) < 1e-2);

        read_final->run(q::kTopLayer);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        const std::vector<float> fused_final = t::read_floats(bufs.attn_x32);
        CHECK(
            rel_l2(
                std::span<const float>(fused_final).first(4U * kHidden),
                std::span<const float>(standalone_final_x32).first(4U * kHidden)) < 1e-2);
    }

    // 3. Fused Chunk GR (R=64): Q8 layer 0, K-quant Bfp8B layer 1, Q8 final mix vs BF16 reference.
    {
        const std::vector<float> in_64 = make_input(64U, kHc, 53U);
        struct ChunkOut {
            std::vector<float> l0;
            std::vector<float> l1;
            std::vector<float> final_out;
        };
        const auto run_chunk64 = [&](const ttiom::dense::Weights& w) {
            const q::Precision prec{.hc = true, .qsa = true, .indexer = true, .router = true};
            q::RecipeOptions opts;
            opts.layers = {0, 1};
            opts.top = true;
            opts.allocate_state = false;
            q::SessionState state;
            q::Buffers bufs(device(), 64, false);
            q::StepTables tables(device(), 1);
            ttiom::dense::ShapeEnv shape_env{.device = device(), .config = dummy_cfg, .rows = 64};
            q::StageEnv env{
                .device = device(),
                .args = args,
                .weights = w,
                .options = opts,
                .buffers = bufs,
                .tables = tables,
                .R = 64,
                .precision = prec,
                .shape = shape_env,
                .state = state,
                .gr_fused = true,
                .gr_deferred_norm = false};
            auto read_attn = q::make_gr_read(env, q::Sublayer::attn);
            auto read_final = q::make_gr_read(
                env,
                q::GrReadSpec{
                    .points = "final",
                    .weights = "hyper_connection_mixer.",
                    .top = true,
                    .in = bufs.streams,
                    .x = nullptr,
                    .x32 = bufs.attn_x32,
                    .post = nullptr,
                    .share = read_attn.get(),
                    .fused_norm = q::FusedNorm::Always,
                    .post_to_l1 = false});
            ttnn::copy(upload_f32(in_64, 64U, kHc), bufs.streams);
            read_attn->run(0);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            ChunkOut out;
            out.l0 = t::read_floats(bufs.attn_x32);
            read_attn->run(1);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            out.l1 = t::read_floats(bufs.attn_x32);
            read_final->run(q::kTopLayer);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            out.final_out = t::read_floats(bufs.attn_x32);
            return out;
        };
        const ChunkOut ref_chunk = run_chunk64(w_fused_bf16);
        const ChunkOut got_chunk = run_chunk64(w_fused_mixed);
        CHECK(rel_l2(got_chunk.l0, ref_chunk.l0) < 2e-2);
        CHECK(rel_l2(got_chunk.l1, ref_chunk.l1) <= t::kPointFloor);
        CHECK(rel_l2(got_chunk.final_out, ref_chunk.final_out) < 2e-2);
    }

    // 4. dense_q8_codes=false on Q8_0 source gives bitwise identical outputs to BF16-source weights.
    {
        const ttiom::dense::Weights w_q8_off = build_weights(
            /*gr_fused=*/true, LayerMode::Bf16FromQ8Off, LayerMode::Bf16FromQ8Off, LayerMode::Bf16FromQ8Off);
        const auto run_off = [&](const ttiom::dense::Weights& w) {
            const q::Precision prec{.hc = true, .qsa = true, .indexer = true, .router = true};
            q::RecipeOptions opts;
            opts.layers = {0, 1};
            opts.top = true;
            opts.allocate_state = false;
            q::SessionState state;
            q::Buffers bufs(device(), 32, false);
            q::StepTables tables(device(), 1);
            tables.add("live_rows", {1U, 1U});
            tables.host("live_rows", 0)[0] = 4U;
            tables.write(0);
            ttiom::dense::ShapeEnv shape_env{.device = device(), .config = dummy_cfg, .rows = 4};
            q::StageEnv env{
                .device = device(),
                .args = args,
                .weights = w,
                .options = opts,
                .buffers = bufs,
                .tables = tables,
                .R = 32,
                .precision = prec,
                .shape = shape_env,
                .state = state,
                .gr_fused = true,
                .gr_deferred_norm = false};
            auto read_attn = q::make_gr_read(env, q::Sublayer::attn);
            ttnn::copy(upload_f32(in_32, 32U, kHc), bufs.streams);
            read_attn->run(0);
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            return t::read_floats(bufs.attn_x32);
        };
        CHECK(bitwise_equal(run_off(w_q8_off), run_off(w_fused_bf16)));
    }
}

TEST_CASE("gr: Bfp8B fused (deferred and non-deferred) and standalone, decode + Chunk Step, trace replay, DRAM") {
    namespace trace = ttnn::operations::trace;
    constexpr int kL = 0;
    const ttiom::GgufSet& gguf = fast().gguf();
    const t::Golden g = t::Golden::open("s1");
    const std::span<const std::int32_t> ids(g.tokens());

    auto write_padded = [](ttnn::Tensor& dst, const t::HostTensor<float>& src) {
        const auto& sh = dst.logical_shape();
        const std::size_t elems = static_cast<std::size_t>(sh[-2]) * sh[-1];
        std::vector<float> v(elems, 0.0f);
        std::copy_n(src.data.data(), std::min(elems, src.data.size()), v.data());
        ttnn::copy_to_device(ttnn::Tensor::from_vector(v, q::spec(sh, ttnn::DataType::FLOAT32), nullptr), dst);
    };

    auto make_override = [](ttiom::dense::MatrixRole,
                            std::string_view name) -> std::optional<ttiom::dense::MatrixOverride> {
        using ttiom::dense::Fidelity;
        using ttiom::dense::LogicalFormat;
        using ttiom::dense::MatrixOverride;
        if (name == "layers.0.attn_hyper_connection.down_inject.weight" ||
            name == "layers.0.mlp_hyper_connection.down_inject.weight") {
            return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi2};
        }
        if (name == "layers.0.attn_hyper_connection.input_mix_weight_up.weight" ||
            name == "layers.0.mlp_hyper_connection.input_mix_weight_up.weight") {
            return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi4};
        }
        return std::nullopt;
    };

    namespace bref = ttiom::test::qwen4::bfp8_ref;
    const q::Qwen4Args qargs = q::Qwen4Args::from_gguf(gguf);
    // Unpack logical [K, N] BFP8_B GR weights once (standalone plan emits logical tiles; fused x0.25 is an exact
    // exponent shift -2 in BFP8_B).
    q::GgufPlanOptions ref_plan_opts;
    ref_plan_opts.dram_banks = ttiom::test::dense::device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    ref_plan_opts.gr_fused = false;
    ref_plan_opts.dense_override_for = make_override;
    const ttiom::dense::GgufUploadPlan bfp8_plan = q::qwen4_gguf_plan(gguf, qargs, false, ref_plan_opts);
    const auto& down_sp = bref::find_spec(bfp8_plan, "layers.0.attn_hyper_connection.down_inject.weight");
    const auto& up_sp = bref::find_spec(bfp8_plan, "layers.0.attn_hyper_connection.input_mix_weight_up.weight");
    const std::vector<float> w_down_bfp8 = bref::unpack_spec_bfp8(gguf, down_sp);
    const std::vector<float> w_up_bfp8 = bref::unpack_spec_bfp8(gguf, up_sp);

    struct Mode {
        bool gr_fused;
        bool gr_deferred_norm;
    };
    for (const Mode mode : {Mode{true, false}, Mode{true, true}, Mode{false, false}}) {
        CAPTURE(mode.gr_fused);
        CAPTURE(mode.gr_deferred_norm);
        ttiom::dense::Config cfg;
        cfg.context_length = 4096;
        cfg.chunk_tokens = 128;
        cfg.sessions = 1;
        cfg.gr_fused = mode.gr_fused;
        cfg.gr_deferred_norm = mode.gr_deferred_norm;
        cfg.dense_stream = true;

        auto load_rec = [&](bool compact) {
            q::RecipeOptions ropts;
            ropts.layers = std::vector<int>{kL};
            ropts.top = false;
            ropts.allocate_state = false;
            if (compact) {
                ropts.dense_override_for = make_override;
            }
            auto rec = std::make_unique<q::Recipe>(gguf, cfg, q::Precision{true, true, true, true}, std::move(ropts));
            ttiom::dense::MemoryReport rep;
            const ttiom::dense::Context ctx{.device = ttiom::test::dense::device(), .gguf = &gguf};
            rec->load(ctx, rep);
            return std::pair{std::move(rec), std::move(rep)};
        };

        q::GgufPlanOptions bf16_plan_opts;
        bf16_plan_opts.dram_banks =
            ttiom::test::dense::device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        bf16_plan_opts.gr_fused = mode.gr_fused;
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
             {"attn_hyper_connection.down_inject.weight",
              "attn_hyper_connection.input_mix_weight_up.weight",
              "mlp_hyper_connection.down_inject.weight",
              "mlp_hyper_connection.input_mix_weight_up.weight"}) {
            const auto& mp = w.plan("layers.0." + std::string(suf));
            CHECK(mp.logical == ttiom::dense::LogicalFormat::Bfp8B);
            CHECK(w.at(kL, suf).buffer()->size() == mp.padded_bytes);
        }
        CHECK(rep.weights < ref_layer_bytes);
        if (mode.gr_fused) {
            CHECK(
                rep.gr_down_bytes_per_site == w.plan("layers.0.attn_hyper_connection.down_inject.weight").padded_bytes);
            CHECK(
                rep.gr_up_bytes_per_site ==
                w.plan("layers.0.attn_hyper_connection.input_mix_weight_up.weight").padded_bytes);
        }

        auto host_gr_bfp8_ref = [&](const t::HostTensor<float>& streams, std::span<const std::uint32_t> row_ids) {
            std::vector<float> hc_norm_w = t::read_floats(w.at(kL, "attn_hyper_connection.hc_norm.weight"));
            hc_norm_w.resize(8192U);
            for (float& v : hc_norm_w) {
                v += 1.0f;
            }
            const std::vector<float> s_sel = bref::gather_rows(streams.data, row_ids, 8192U, 8192U);
            const std::uint32_t m = static_cast<std::uint32_t>(row_ids.size());
            const std::vector<float> xn = bref::rmsnorm_groups_fp64(
                s_sel, hc_norm_w, m, 4U, 2048U, qargs.rms_norm_eps, /*weight_per_group=*/true);
            std::vector<std::uint32_t> seq(m);
            std::iota(seq.begin(), seq.end(), 0U);
            const std::vector<float> down_raw =
                bref::matmul_rows_fp64(xn, w_down_bfp8, seq, 8192U, down_sp.cols, 0U, 256U);
            std::vector<float> act(std::size_t{m} * 256U);
            for (std::size_t i = 0; i < act.size(); ++i) {
                const double v = static_cast<double>(down_raw[i]) * 0.25;
                act[i] = static_cast<float>(v / (1.0 + std::exp(-v)));
            }
            const std::vector<float> up_raw = bref::matmul_rows_fp64(act, w_up_bfp8, seq, 256U, 8192U);
            std::vector<float> out(std::size_t{m} * 2048U, 0.0f);
            for (std::uint32_t r = 0; r < m; ++r) {
                for (std::uint32_t c = 0; c < 2048U; ++c) {
                    double acc = 0.0;
                    for (std::uint32_t s = 0; s < 4U; ++s) {
                        const std::size_t idx = std::size_t{r} * 8192U + std::size_t{s} * 2048U + c;
                        const double g_val = 1.0 / (1.0 + std::exp(-static_cast<double>(up_raw[idx])));
                        acc += 0.25 * g_val * static_cast<double>(xn[idx]);
                    }
                    out[std::size_t{r} * 2048U + c] = static_cast<float>(acc);
                }
            }
            return out;
        };

        auto run_gr = [&](q::Recipe& r, int R, int n_rows) {
            ttiom::dense::ShapeEnv senv{
                .device = ttiom::test::dense::device(), .R = R, .config = cfg, .rows = n_rows, .step = 1};
            auto prog = r.program(senv);
            const ttiom::dense::Step step{
                .mode = n_rows == 1 ? ttiom::dense::Mode::Decode : ttiom::dense::Mode::Prefill,
                .tokens = ids.subspan(0, static_cast<std::size_t>(n_rows)),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::None};
            prog->tables({&step, 1});
            prog->write_tables(0);
            const t::HostTensor<float> streams = g.rows(kL, "in", 0, n_rows);
            write_padded(prog->buffers().streams, streams);
            prog->slots().gr_read_attn->run(kL);
            tt::tt_metal::distributed::Finish(ttiom::test::dense::device().mesh_command_queue(0));
            std::vector<float> ax = t::read_floats(prog->buffers().attn_x);
            ax.resize(static_cast<std::size_t>(n_rows) * t::kDim);
            return std::pair{std::move(ax), streams};
        };

        // Op test bounds: test_gr_down.cpp (Bfp8B HiFi2 < 8e-3) & test_gr_up_mix.cpp (Bfp8B HiFi4 < 5e-3).
        {
            const auto [got_dx, d_streams] = run_gr(*rec, t::kDecodeR, 1);
            const std::array<std::uint32_t, 1> d_rows{0U};
            const std::vector<float> ref_dx = host_gr_bfp8_ref(d_streams, d_rows);
            CHECK(bref::rel_l2(got_dx, ref_dx) < 8e-3);
        }

        if (!mode.gr_deferred_norm) {
            const auto [got_cx, c_streams] = run_gr(*rec, 64, 64);
            const std::array<std::uint32_t, 4> c_rows{0U, 1U, 31U, 63U};
            const std::vector<float> ref_cx = host_gr_bfp8_ref(c_streams, c_rows);
            CHECK(bref::rel_l2(bref::gather_rows(got_cx, c_rows, 2048U, 2048U), ref_cx) < 8e-3);
        }

        if (mode.gr_fused && mode.gr_deferred_norm) {
            ttiom::dense::ShapeEnv senv{
                .device = ttiom::test::dense::device(), .R = t::kDecodeR, .config = cfg, .rows = 1, .step = 1};
            auto prog = rec->program(senv);
            const ttiom::dense::Step step{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = ids.subspan(0, 1),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::None};
            prog->tables({&step, 1});
            prog->write_tables(0);
            const t::HostTensor<float> streams = g.rows(kL, "in", 0, 1);
            write_padded(prog->buffers().streams, streams);
            prog->slots().gr_read_attn->run(kL);  // warm-up
            prog->slots().gr_read_attn->run(kL);
            tt::tt_metal::distributed::Finish(ttiom::test::dense::device().mesh_command_queue(0));
            const std::vector<float> eager = t::read_floats(prog->buffers().attn_x);
            const ttnn::MeshTraceId tid = trace::begin_trace_capture(&ttiom::test::dense::device(), ttnn::QueueId(0));
            prog->slots().gr_read_attn->run(kL);
            trace::end_trace_capture(&ttiom::test::dense::device(), tid, ttnn::QueueId(0));
            const auto replay = ttiom::test::dense::graph_peak(ttiom::test::dense::device(), [&] {
                trace::execute_trace(&ttiom::test::dense::device(), tid, ttnn::QueueId(0), false);
            });
            CHECK(replay.buffer_allocations == 0);
            tt::tt_metal::distributed::Finish(ttiom::test::dense::device().mesh_command_queue(0));
            CHECK(bitwise_equal(t::read_floats(prog->buffers().attn_x), eager));
            trace::release_trace(&ttiom::test::dense::device(), tid);
        }
    }
}

TEST_SUITE("full") {
    TEST_CASE("full: GR read and write, hc set") { gr_full(true); }
    TEST_CASE("full: GR read and write, hc unset") { gr_full(false); }
}

TEST_SUITE("model") {
    TEST_CASE("model: real three-GGUF Q8-WIRE selection, GR 256x8192 FP32 oracle and Q8-off parity") {
        namespace fs = std::filesystem;
        const std::array<std::pair<std::string_view, const char*>, 3> files{{
            {"UD-Q4_K_XL",
             "/nfs/s01/qwen4-35b-a3b/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/"
             "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"},
            {"UD-Q8_K_XL",
             "/nfs/s01/qwen4-35b-a3b/unsloth/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/"
             "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"},
            {"ggml-org Q8_0",
             "/nfs/s01/qwen4-35b-a3b/ggml-org/Qwen4-35B-A3B-GGUF/"
             "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"},
        }};

        const std::uint32_t banks = device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        int checked_files = 0;

        for (const auto& [label, path_str] : files) {
            const fs::path path(path_str);
            if (!fs::exists(path)) {
                MESSAGE("skipping missing file " << label << ": " << path_str);
                continue;
            }
            ++checked_files;
            CAPTURE(label);
            const ttiom::GgufSet set(path);
            const q::Qwen4Args args = q::Qwen4Args::from_gguf(set);

            q::GgufPlanOptions opts;
            opts.gr_fused = true;
            opts.qsa_fused = true;
            opts.dram_banks = banks;
            opts.policy = ttiom::dense::parse_dense_policy(false, false, false, true, "", "");
            const ttiom::dense::GgufUploadPlan plan = q::qwen4_gguf_plan(set, args, false, opts);

            std::size_t q8_count = 0;
            std::size_t fallback_count = 0;
            for (const auto& sp : plan.tensors) {
                CAPTURE(sp.internal_name);
                if (sp.plan.logical == ttiom::dense::LogicalFormat::Q8Code) {
                    ++q8_count;
                    CHECK(sp.q8.has_value());
                    CHECK(sp.plan.storage == ttnn::DataType::BFLOAT8_B);
                    CHECK(sp.plan.fidelity == ttiom::dense::Fidelity::HiFi4);
                    CHECK(sp.plan.fallback_reason.empty());
                } else {
                    // Never plain BFP8_B interpretation when dense_q8_codes=true and other controls are off.
                    CHECK(sp.plan.storage != ttnn::DataType::BFLOAT8_B);
                    if (sp.plan.fallback_reason.find("qwen4.dense_q8_codes") != std::string::npos) {
                        ++fallback_count;
                    }
                }
            }
            MESSAGE(label << ": q8_selected=" << q8_count << " q8_fallbacks=" << fallback_count);
            CHECK(q8_count > 0U);
            CHECK(fallback_count == 0U);

            // Q8-off parity: dense_q8_codes=false matches default DensePolicy{} plan bitwise with zero Q8Code/BFP8_B.
            q::GgufPlanOptions off_opts = opts;
            off_opts.policy = ttiom::dense::parse_dense_policy(false, false, false, false, "", "");
            q::GgufPlanOptions default_opts = opts;
            default_opts.policy = ttiom::dense::DensePolicy{};
            const ttiom::dense::GgufUploadPlan off_plan = q::qwen4_gguf_plan(set, args, false, off_opts);
            const ttiom::dense::GgufUploadPlan def_plan = q::qwen4_gguf_plan(set, args, false, default_opts);
            REQUIRE(off_plan.tensors.size() == def_plan.tensors.size());
            std::vector<ttiom::dense::MatrixPlan> off_plans, def_plans;
            off_plans.reserve(off_plan.tensors.size());
            def_plans.reserve(def_plan.tensors.size());
            for (std::size_t i = 0; i < off_plan.tensors.size(); ++i) {
                CHECK_FALSE(off_plan.tensors[i].q8.has_value());
                CHECK(off_plan.tensors[i].plan.logical != ttiom::dense::LogicalFormat::Q8Code);
                CHECK(off_plan.tensors[i].plan.storage != ttnn::DataType::BFLOAT8_B);
                off_plans.push_back(off_plan.tensors[i].plan);
                def_plans.push_back(def_plan.tensors[i].plan);
            }
            CHECK(ttiom::dense::dense_plan_digest(off_plans) == ttiom::dense::dense_plan_digest(def_plans));

            // Real GR 256x8192 up projection FP32 oracle check (with BF16 inputs) on layer 0 attn GR up.
            const auto st = set.find("blk.0.hc_attn_up.weight");
            if (st && st->info->type == ttiom::gguf::Type::Q8_0) {
                constexpr std::uint32_t K = 256U;
                constexpr std::uint32_t N = 8192U;
                const auto table = q::dram_sharded_table(ttnn::DataType::BFLOAT16);
                const ttiom::dense::Weights w_q8(device(), set, table, plan, std::vector<int>{0}, false);
                REQUIRE(
                    w_q8.plan("layers.0.attn_hyper_connection.input_mix_weight_up.weight").logical ==
                    ttiom::dense::LogicalFormat::Q8Code);

                const std::size_t raw_bytes = std::size_t{N} * (K / 32U) * ttiom::ops::kQ8BlockBytes;
                ttiom::io::AlignedBuffer io_buf;
                const std::span<const std::byte> raw_w =
                    set.read(ttiom::FileRange{st->shard, st->info->offset, raw_bytes}, io_buf);

                std::vector<bfloat16> x32_bf16(32U * K, bfloat16(0.0f));
                std::vector<float> x4_f32(4U * K);
                for (std::size_t i = 0; i < 4U * K; ++i) {
                    const float v = static_cast<float>(static_cast<int>(((i * 17U) + 3U) % 31U) - 15) * 0.03125f;
                    x32_bf16[i] = bfloat16(v);
                    x4_f32[i] = static_cast<float>(x32_bf16[i]);
                }
                const ttnn::Tensor x_t = ttnn::Tensor::from_vector(
                    x32_bf16,
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1U, 1U, 32U, K}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::BFLOAT16,
                            tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                            tt::tt_metal::MemoryConfig{})),
                    &device());
                ttnn::Tensor out_t = ttnn::zeros(
                    ttnn::Shape({1U, 1U, 32U, N}),
                    ttnn::DataType::FLOAT32,
                    ttnn::Layout::TILE,
                    std::ref(device()),
                    tt::tt_metal::MemoryConfig{});
                ttiom::ops::Q8CodeMatmulConfig cfg;
                cfg.m_live = 4U;
                cfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
                ttiom::ops::q8_code_matmul(
                    x_t,
                    w_q8.at(0, "attn_hyper_connection.input_mix_weight_up.weight"),
                    w_q8.scale_at(0, "attn_hyper_connection.input_mix_weight_up.weight"),
                    out_t,
                    cfg);
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
                const std::vector<float> got = t::read_floats(out_t);
                const auto ref = ttiom::test::q8::reference_matmul(raw_w, K, N, x4_f32, 4U);
                const auto chk = ttiom::test::q8::check_bound(std::span<const float>(got).first(4U * N), ref, 4U, N);
                MESSAGE(
                    label << " GR 256x8192 FP32 oracle: failures=" << chk.failures << " max_ratio=" << chk.max_ratio
                          << " max_abs=" << chk.max_abs);
                CHECK(chk.failures == 0U);
            }
        }
        REQUIRE(checked_files > 0);
    }
}
