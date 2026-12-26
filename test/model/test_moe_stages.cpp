// SPDX-License-Identifier: Apache-2.0

// Qwen's router, Shared Expert and ffn_combine stages (MOE/STAGES; src/model/dense/router.cpp,
// shared_expert.cpp, ffn_combine.cpp) on the stage-test driver (support/driver.hpp), fed golden ffn.x of
// refdata-qwen4's s1 and l1 at the ceiling precision: router.logits, shared.out and shared.gate per shape bucket, the
// staging layout, the host pick against golden router.picks as sets modulo ties of the device's probabilities and
// router.weights at the rows with equal sets; ffn_combine bit for bit against a host bf16(routed + shared_y) of the
// same device tensors; allocation, chunk sets, padding. Every number is printed with its c (bounds.hpp); no bound is
// loosened. Suite `device`: s1 at layer 0, the ffn_combine case and the driver's moe_hook; suite `full`: the other
// layers, l1 and the precision and padding cases.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/host_buffer/functions.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "dense/compute_config.hpp"
#include "dense/tilize.hpp"
#include "device_fixture.hpp"
#include "bfp8_ref.hpp"
#include "driver.hpp"
#include "devexp/tables.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/ffn_stages.hpp"
#include "model/dense/gguf_weights.hpp"
#include "model/dense/program.hpp"
#include "model/dense/router_weight.hpp"
#include "router_parity.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/router_proj.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
namespace dense = ttiom::test::dense;
using ttiom::test::dense::device;

const std::vector<std::string> kPoints = {"router.logits", "shared.out", "shared.gate"};
constexpr int kStagingWidth = (q::kWidth / 2) + q::kExperts;

void finish() { tt::tt_metal::distributed::Finish(device().mesh_command_queue(0)); }

const std::vector<t::Schedule>& schedules(const std::string& set) {
    for (const t::Run& r : t::qwen4_fast().runs) {
        if (r.set == set) {
            return r.schedules;
        }
    }
    throw std::logic_error("qwen4-fast has no run of " + set);
}

t::Fixture& layer0() { return t::Fixture::get({.layers = {0}}); }
t::Fixture& fast() { return t::Fixture::get({.layers = {0, 1, 2, 3, 39}}); }

std::string shape_name(t::Shape s) {
    switch (s) {
        case t::Shape::Chunk: return "Chunk";
        case t::Shape::Rows32: return "Rows32";
        case t::Shape::Score16: return "Score16";
        case t::Shape::Decode: return "Decode";
    }
    return "?";
}

// The device's picks and weights of a run, by position.
struct Picks {
    std::vector<std::int64_t> positions;
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
};

// Golden ffn.x in; the router; staging's x columns bitwise ffn_x; the host pick on the valid rows; the Shared
// Expert.
void stages_call(t::StepContext& c, Picks& picks) {
    q::Buffers& b = c.program.buffers();
    const int layer = c.layer, k = c.driver.fixture().recipe().args().num_experts_per_tok;
    c.write(b.ffn_x, c.golden_padded("ffn.x"));
    c.program.slots().router->run(layer);
    finish();
    const std::vector<float> staging = t::read_floats(b.staging);
    const std::vector<float> x = t::read_floats(b.ffn_x);
    const int R = b.R();
    REQUIRE(staging.size() == static_cast<std::size_t>(R) * kStagingWidth);
    bool x_equal = true;
    for (int r = 0; r < R && x_equal; ++r) {
        std::vector<std::uint16_t> bits(q::kWidth);
        std::memcpy(bits.data(), staging.data() + (static_cast<std::size_t>(r) * kStagingWidth), q::kWidth * 2);
        for (int i = 0; i < q::kWidth; ++i) {
            const auto want = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(x[(r * q::kWidth) + i]) >> 16);
            x_equal = x_equal && bits[i] == want;
        }
    }
    CHECK_MESSAGE(x_equal, "staging's x columns are not ffn_x's bf16 rows at the step at " << c.first);
    const std::size_t n = static_cast<std::size_t>(c.rows) * static_cast<std::size_t>(k);
    std::vector<std::int32_t> ids(n);
    std::vector<float> weights(n);
    c.program.router(layer).pick(
        layer,
        std::span(staging).first(static_cast<std::size_t>(c.rows) * kStagingWidth),
        c.rows,
        ids,
        weights,
        {},
        {});
    for (int r = 0; r < c.rows; ++r) {
        picks.positions.push_back(c.step.positions.empty() ? c.first + r : c.step.positions[r]);
    }
    picks.ids.insert(picks.ids.end(), ids.begin(), ids.end());
    picks.weights.insert(picks.weights.end(), weights.begin(), weights.end());
    c.program.slots().shared_expert->run(layer);
}

// Per shape bucket: the picks against golden router.picks as sets modulo ties of the device's router.probs (tie
// tolerance 0, the ceiling report's for router.picks), the untied fraction against untied_bound with c; at the rows
// with equal sets, the weights in golden's id order against router.weights (compare_buckets). bounded false: printed
// only.
void check_picks(const t::Driver& d, const t::Schedule& s, const Picks& picks, const t::Captured& probs, bool bounded) {
    const int layer = d.layer();
    const auto k = static_cast<std::int64_t>(picks.ids.size() / picks.positions.size());
    REQUIRE(probs.positions == picks.positions);
    std::vector<t::Shape> order;
    std::map<t::Shape, std::vector<std::size_t>> rows;
    for (std::size_t i = 0; i < picks.positions.size(); ++i) {
        const t::Shape shape = s.shape_at(picks.positions[i]);
        if (!rows.contains(shape)) {
            order.push_back(shape);
        }
        rows[shape].push_back(i);
    }
    t::Captured device_w{.positions = {}, .values = {}, .width = k}, golden_w = device_w;
    for (const t::Shape shape : order) {
        const std::vector<std::size_t>& at = rows[shape];
        const auto n = static_cast<std::int64_t>(at.size());
        dense::HostTensor<std::int64_t> golden{.shape = {n, k}, .data = {}}, ours = golden;
        dense::HostTensor<float> p{.shape = {n, probs.width}, .data = {}};
        std::vector<float> golden_weights;
        for (const std::size_t i : at) {
            const std::int64_t pos = picks.positions[i];
            const dense::HostTensor<std::int64_t> g = d.golden().index_rows(layer, "router.picks", pos, 1);
            golden.data.insert(golden.data.end(), g.data.begin(), g.data.end());
            const dense::HostTensor<float> gw = d.golden().rows(layer, "router.weights", pos, 1);
            golden_weights.insert(golden_weights.end(), gw.data.begin(), gw.data.end());
            for (std::int64_t j = 0; j < k; ++j) {
                ours.data.push_back(picks.ids[(i * k) + j]);
            }
            const auto from = probs.values.begin() + static_cast<std::ptrdiff_t>(i * probs.width);
            p.data.insert(p.data.end(), from, from + probs.width);
        }
        const dense::SetRows sets = dense::compare_topk_sets(golden, ours, p, 0);
        const dense::SetStats stats = sets.stats();
        const t::Phase phase = shape == t::Shape::Decode ? t::Phase::Decode : t::Phase::Prefill;
        const auto c = phase == t::Phase::Prefill
                           ? d.report().sets(t::Mode::PerLayer, std::nullopt, layer, "router.picks")
                           : d.report().sets_decode_max(t::Mode::PerLayer, layer, "router.picks");
        const double fraction = static_cast<double>(stats.untied) / static_cast<double>(stats.rows);
        const double bound = t::untied_bound(d.report(), phase, layer, "router.picks");
        const bool miss = bounded && !(fraction <= bound);
        std::string line = d.report().set() + " L" + std::to_string(layer) + " router.picks " + shape_name(shape) +
                           " (" + std::to_string(stats.rows) + " rows): unequal " + std::to_string(stats.unequal) +
                           " untied " + std::to_string(stats.untied) + " fraction " + std::to_string(fraction) +
                           " gap " + std::to_string(stats.gap);
        if (c) {
            line += " | ceiling untied " + std::to_string(c->untied) + " of " + std::to_string(c->rows);
        } else {
            line += " | ceiling —";
        }
        line += bounded ? " | bound " + std::to_string(bound) : std::string(" | reported only");
        line += miss ? "  MISS" : "";
        MESSAGE(line);
        CHECK_FALSE(miss);
        for (std::size_t r = 0; r < at.size(); ++r) {
            if (sets.unequal[r]) {
                continue;
            }
            const std::size_t i = at[r];
            device_w.positions.push_back(picks.positions[i]);
            golden_w.positions.push_back(picks.positions[i]);
            for (std::int64_t j = 0; j < k; ++j) {
                const std::int64_t id = golden.data[(r * k) + j];
                const auto first = picks.ids.begin() + static_cast<std::ptrdiff_t>(i * k);
                const auto it = std::find(first, first + k, id);
                device_w.values.push_back(picks.weights[it - picks.ids.begin()]);
                golden_w.values.push_back(golden_weights[(r * k) + j]);
            }
        }
    }
    for (const t::BucketResult& b : t::compare_buckets(d.report(), s, layer, "router.weights", device_w, golden_w)) {
        MESSAGE(b.line);
        CHECK_FALSE(b.miss);
    }
}

// The router and Shared Expert on a schedule of `set` at `layer`, every point and the picks checked.
void schedule_case(t::Fixture& f, const std::string& set, int layer, const t::Schedule& s, bool picks_bounded = true) {
    t::Driver d(f, set, layer);
    Picks picks;
    const auto got = d.run(s, kPoints, [&](t::StepContext& c) { stages_call(c, picks); }, {"router.probs"});
    t::expect_compared(d, got, s, kPoints);
    check_picks(d, s, picks, got.at("router.probs"), picks_bounded);
}

void both_s1_schedules(t::Fixture& f, int layer) {
    for (const t::Schedule& s : schedules("s1")) {
        MESSAGE(
            "s1 L" << layer << ": " << shape_name(s.segments.front().shape) << " [" << s.from_state << ", "
                   << s.segments.back().end << ")");
        schedule_case(f, "s1", layer, s);
    }
}

// Host: bf16 round to nearest even of an fp32 value (finite), as the packer's.
std::uint32_t bf16_rne(float v) {
    const auto bits = std::bit_cast<std::uint32_t>(v);
    return (bits + 0x7FFFU + ((bits >> 16) & 1U)) & 0xFFFF0000U;
}

// The valid rows of shared_y against a host sigmoid(g) · out on the stage's own shared.out and shared.gate (read back
// at their points), in double. The device's ACCURATE sigmoid and fp32 multiply leave a few fp32 ulps, so rel L2
// ≤ 1e-5 (and max |Δ| / max |ref| ≤ 1e-5) catches a wrong sigmoid mode, a broadcast along the wrong axis or g's padded
// columns read (each an error of 1e-2 or more) without the golden ceiling's noise.
void check_shared_y(const std::map<std::string, t::Captured>& got, const std::vector<float>& shared_y, int rows) {
    const t::Captured &out = got.at("shared.out"), &gate = got.at("shared.gate");
    REQUIRE(out.width == q::kWidth);
    REQUIRE(gate.width == 1);
    REQUIRE(out.values.size() == static_cast<std::size_t>(rows) * q::kWidth);
    std::vector<float> want(out.values.size());
    for (int r = 0; r < rows; ++r) {
        const double s = 1.0 / (1.0 + std::exp(-static_cast<double>(gate.values[r])));
        for (int c = 0; c < q::kWidth; ++c) {
            const std::size_t i = (static_cast<std::size_t>(r) * q::kWidth) + c;
            want[i] = static_cast<float>(s * out.values[i]);
        }
    }
    const std::vector<float> device_rows(shared_y.begin(), shared_y.begin() + static_cast<std::ptrdiff_t>(want.size()));
    const dense::Metrics m = dense::compare(device_rows, want);
    double peak = 0;
    for (const float v : want) {
        peak = std::max(peak, static_cast<double>(std::abs(v)));
    }
    MESSAGE(
        "shared_y vs host sigmoid(shared.gate) · shared.out, " << rows << " rows: rel_l2 " << m.rel_l2 << " max_abs "
                                                               << m.max_abs << " (max |ref| " << peak << ")");
    CHECK(peak > 0);
    CHECK(m.nonfinite_equal);
    CHECK(m.rel_l2 <= 1e-5);
    CHECK(m.max_abs <= 1e-5 * peak);
}

struct RouterStepProbs {
    int rows = 0;
    std::vector<float> staging;     // R * kStagingWidth fp32 ROW_MAJOR
    std::vector<float> probs;       // rows * 256, from staging
    std::vector<float> logits;      // rows * 256 when a preserving sink ran
    std::vector<float> sink_probs;  // rows * 256 from the preserving sink, when present
    int logits_layer = -1;
    bool has_logits = false;
};

std::vector<float> staging_row_probs(const std::vector<float>& staging, int row) {
    const auto from = staging.begin() + static_cast<std::ptrdiff_t>((row * kStagingWidth) + (q::kWidth / 2));
    return {from, from + q::kExperts};
}

std::vector<float> staging_probs(const std::vector<float>& staging, int rows) {
    std::vector<float> out;
    out.reserve(static_cast<std::size_t>(rows) * q::kExperts);
    for (int r = 0; r < rows; ++r) {
        const std::vector<float> row = staging_row_probs(staging, r);
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

// Runs Router::run for one step with a chosen PointSink. `preserve_sink`: a preserving RouterPickSink;
// otherwise points == nullptr (the fused decode path, or the unfused literal path when router_fused=false).
RouterStepProbs run_router_step(
    t::Driver& d,
    const ttiom::dense::Step& step,
    int R,
    bool use_l1,
    bool preserve_sink,
    bool sentinel_x,
    bool want_logits = true) {
    RouterStepProbs out;
    (void)d.run_step(step, R, {}, [&](t::StepContext& c) {
        q::Buffers& b = c.program.buffers();
        constexpr float kSentinel = 123.5f;
        c.write(b.ffn_x, c.golden_padded("ffn.x"));
        if (use_l1) {
            REQUIRE(b.ffn_x_l1.has_value());
            ttnn::to_memory_config(b.ffn_x, b.ffn_x_l1->memory_config(), std::nullopt, *b.ffn_x_l1);
            finish();
        }
        if (sentinel_x) {
            const t::HostTensor<float> sentinel{
                {R, q::kWidth}, std::vector<float>(static_cast<std::size_t>(R) * q::kWidth, kSentinel)};
            c.write(b.ffn_x, sentinel);
        }
        ttiom::dense::ShapeEnv& shape_env = c.driver.env(c.program.env().R);
        ttiom::dense::PointSink* old = shape_env.points;
        t::RouterPickSink sink;
        sink.recording = true;
        sink.want_logits = want_logits;
        shape_env.points = preserve_sink ? static_cast<ttiom::dense::PointSink*>(&sink) : nullptr;
        c.program.slots().router->run(c.layer);
        shape_env.points = old;
        finish();
        const std::vector<float> staging = t::read_floats(b.staging);
        out.rows = c.rows;
        out.staging = staging;
        out.probs = staging_probs(staging, c.rows);
        if (preserve_sink && want_logits && sink.out.logits.contains(c.layer)) {
            out.logits = sink.out.logits.at(c.layer);
            out.logits_layer = c.layer;
            out.has_logits = !out.logits.empty();
        }
        if (sink.out.probs.contains(c.layer)) {
            out.sink_probs = sink.out.probs.at(c.layer);
        }
    });
    return out;
}

struct RouterScheduleRows {
    std::vector<std::vector<float>> logits, probs;  // one row each, 256 values
    int skipped_non_fused_rows = 0;                 // R != 32 rows where the fused router does not run
};

// Runs every planned R == 32 step of schedule `s` through Router::run with a preserving sink (fused path when
// configured); steps at other shapes (Chunk R = 512) are skipped: the fused router only runs at R == 32.
RouterScheduleRows run_router_schedule(t::Driver& d, const t::Schedule& s, bool use_l1) {
    RouterScheduleRows out;
    (void)d.run(s, {}, [&](t::StepContext& c) {
        if (c.program.env().R != t::kDecodeR) {
            out.skipped_non_fused_rows += c.rows;
            return;
        }
        q::Buffers& b = c.program.buffers();
        c.write(b.ffn_x, c.golden_padded("ffn.x"));
        if (use_l1 && b.ffn_x_l1.has_value()) {
            ttnn::to_memory_config(b.ffn_x, b.ffn_x_l1->memory_config(), std::nullopt, *b.ffn_x_l1);
            finish();
        }
        ttiom::dense::ShapeEnv& shape_env = c.driver.env(c.program.env().R);
        ttiom::dense::PointSink* old = shape_env.points;
        t::RouterPickSink sink;
        sink.recording = true;
        shape_env.points = &sink;
        c.program.slots().router->run(c.layer);
        shape_env.points = old;
        finish();
        REQUIRE(sink.out.logits.contains(c.layer));
        REQUIRE(sink.out.probs.contains(c.layer));
        const std::vector<float>& logits = sink.out.logits.at(c.layer);
        const std::vector<float>& probs = sink.out.probs.at(c.layer);
        REQUIRE(logits.size() == static_cast<std::size_t>(c.rows) * q::kExperts);
        REQUIRE(probs.size() == static_cast<std::size_t>(c.rows) * q::kExperts);
        for (int r = 0; r < c.rows; ++r) {
            const auto off = static_cast<std::ptrdiff_t>(r * q::kExperts);
            out.logits.emplace_back(logits.begin() + off, logits.begin() + off + q::kExperts);
            out.probs.emplace_back(probs.begin() + off, probs.begin() + off + q::kExperts);
        }
    });
    return out;
}

std::vector<float> synthetic_weight_values(std::size_t n, std::uint32_t seed) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto x = static_cast<std::uint32_t>(i * 2654435761U + seed * 1013904223U);
        v[i] = static_cast<float>(static_cast<int>(x % 2001U) - 1000) * 0.0001F;
    }
    return v;
}

ttnn::Tensor dense_weight_tensor(
    ttnn::MeshDevice& dev, int rows, int cols, std::vector<float> values, ttnn::DataType dtype) {
    const tt::tt_metal::TensorSpec fp32_spec(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(cols)}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    ttnn::Tensor t = ttnn::Tensor::from_vector(values, fp32_spec, &dev);
    if (dtype != ttnn::DataType::FLOAT32) {
        t = ttnn::typecast(t, dtype);
    }
    return t;
}

std::vector<std::byte> raw_padded_tile_bytes(const ttnn::Tensor& t) {
    const ttnn::Tensor cpu = t.cpu();
    if (t.dtype() == ttnn::DataType::BFLOAT16) {
        const auto span = tt::tt_metal::host_buffer::get_as<bfloat16>(cpu);
        const auto bytes = std::as_bytes(span);
        return {bytes.begin(), bytes.end()};
    }
    const auto span = tt::tt_metal::host_buffer::get_as<std::uint32_t>(cpu);
    const auto bytes = std::as_bytes(span);
    return {bytes.begin(), bytes.end()};
}

// A MoeHook recording hot's calls, and writing kRecorded into combine's out.
constexpr float kRecorded = 3.5F;
class RecordingMoe final : public ttiom::dense::MoeHook {
public:
    explicit RecordingMoe(t::Driver& d) : d_(d) {}
    int route(const ttiom::dense::MoeInput&) override { return 0; }
    void hot(const ttiom::dense::MoeDeviceInput& in) override {
        hot_layers.push_back(in.layer);
        hot_x.push_back(in.x.buffer()->address());
    }
    void cold(const ttiom::dense::MoeInput&) override {}
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override {
        combine_layers.push_back(in.layer);
        write_recorded(out);
    }
    void copy_hot(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override {
        copy_hot_layers.push_back(in.layer);
        write_recorded(out);
    }
    std::vector<int> hot_layers, combine_layers, copy_hot_layers;
    std::vector<std::uint64_t> hot_x;

private:
    void write_recorded(ttnn::Tensor& out) {
        const auto R = static_cast<std::int64_t>(out.logical_shape()[-2]);
        d_.current().write(
            out,
            dense::HostTensor<float>{
                .shape = {R, q::kWidth},
                .data = std::vector<float>(static_cast<std::size_t>(R) * q::kWidth, kRecorded)});
    }
    t::Driver& d_;
};

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("MOE stages: s1 layer 0, both schedules") { both_s1_schedules(layer0(), 0); }

    TEST_CASE("MOE stages: s1 layer 0, both schedules, qwen4.router.fused=false") {
        t::Fixture& f = t::Fixture::get({.layers = {0}, .router_fused = false});
        both_s1_schedules(f, 0);
    }

    TEST_CASE("router: logits and the SE gate of the merged matmul at R 32 equal the separate matmuls bitwise") {
        for (const bool router_fused : {true, false}) {
            CAPTURE(router_fused);
            t::Fixture& f = t::Fixture::get({.layers = {0}, .router_fused = router_fused});
            t::Driver d(f, "s1", 0);
            const std::vector<std::int32_t>& tokens = d.golden().tokens();
            constexpr int kRows = 20;
            const ttiom::dense::Step step{
                .mode = ttiom::dense::Mode::Prefill,
                .tokens = std::span(tokens).first(kRows),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::Last};
            std::vector<float> want_logits, want_g;
            const auto got = d.run_step(step, t::kDecodeR, {"router.logits", "shared.gate"}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                REQUIRE(b.shared_gate.has_value());  // the ceiling precision sets router: the merge is on
                c.write(b.ffn_x, c.golden_padded("ffn.x"));
                c.program.slots().router->run(0);
                c.program.slots().shared_expert->run(0);
                // The separate calls as the chunk shape makes them (router.cpp, shared_expert.cpp), on the same ffn_x.
                const auto separate = [&](const char* name, std::size_t width) {
                    const ttnn::Tensor out = ttnn::matmul(
                        b.ffn_x,
                        f.recipe().weights().at(0, name),
                        false,
                        false,
                        std::nullopt,
                        ttnn::DataType::FLOAT32,
                        std::nullopt,
                        std::nullopt,
                        ttiom::dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4));
                    std::vector<float> v = t::read_floats(out);
                    v.resize(kRows * width);  // the step's valid rows
                    return v;
                };
                want_logits = separate("mlp.gate.weight", q::kExperts);
                want_g = separate("mlp.shared_expert_gate.weight", 1);
            });
            const auto bitwise = [](const std::vector<float>& a, const std::vector<float>& b) {
                return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
            };
            CHECK(bitwise(got.at("router.logits").values, want_logits));
            CHECK(bitwise(got.at("shared.gate").values, want_g));
        }
    }

    TEST_CASE("router fused: L1 input and DRAM staging sentinel, probs and picks match unfused near-ties only") {
        t::Fixture& f_fused = t::Fixture::get({.layers = {0}});
        t::Fixture& f_unfused = t::Fixture::get({.layers = {0}, .router_fused = false});
        t::Driver d_fused(f_fused, "s1", 0);
        t::Driver d_unfused(f_unfused, "s1", 0);
        const std::vector<std::int32_t>& tokens = d_fused.golden().tokens();
        constexpr float kSentinel = 123.5f;
        const auto sentinel_bits = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(kSentinel) >> 16);
        for (const int rows : {1, 20}) {
            CAPTURE(rows);
            const ttiom::dense::Step step{
                .mode = rows == 1 ? ttiom::dense::Mode::Decode : ttiom::dense::Mode::Prefill,
                .tokens = std::span(tokens).first(static_cast<std::size_t>(rows)),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::Last};
            const RouterStepProbs fused = run_router_step(d_fused, step, t::kDecodeR, true, false, true);
            const RouterStepProbs unfused = run_router_step(d_unfused, step, t::kDecodeR, false, false, false);
            REQUIRE(fused.rows == rows);
            REQUIRE(unfused.rows == rows);
            REQUIRE(fused.probs.size() == static_cast<std::size_t>(rows) * q::kExperts);
            REQUIRE(unfused.probs.size() == static_cast<std::size_t>(rows) * q::kExperts);

            // Staging's x columns hold the DRAM sentinel (the fused op read ffn_x_l1), while probs come from L1 x.
            bool x_is_sentinel = true;
            for (int r = 0; r < rows && x_is_sentinel; ++r) {
                std::vector<std::uint16_t> bits(q::kWidth);
                std::memcpy(
                    bits.data(),
                    fused.staging.data() + static_cast<std::ptrdiff_t>(r * kStagingWidth),
                    q::kWidth * sizeof(std::uint16_t));
                for (const std::uint16_t b : bits) {
                    if (b != sentinel_bits) {
                        x_is_sentinel = false;
                    }
                }
            }
            CHECK(x_is_sentinel);

            t::RouterPickParity stats;
            t::accumulate_router_pick_parity(stats, {}, fused.probs, {}, unfused.probs, rows);
            t::check_router_pick_parity(stats, "s1 L0 fused vs unfused");
        }
    }

    TEST_CASE(
        "router fused: when moe_hot_reads_l1 elides DRAM ffn_x, Router::run stages L1 ffn_x_l1 for cold experts") {
        t::Fixture& f_fused = t::Fixture::get({.layers = {0}});
        t::Driver d_fused(f_fused, "s1", 0);
        const std::vector<std::int32_t>& tokens = d_fused.golden().tokens();
        constexpr float kSentinel = 123.5f;
        for (const int rows : {1, 4}) {
            CAPTURE(rows);
            const ttiom::dense::Step step{
                .mode = rows == 1 ? ttiom::dense::Mode::Decode : ttiom::dense::Mode::Prefill,
                .tokens = std::span(tokens).first(static_cast<std::size_t>(rows)),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::Last};
            (void)d_fused.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                REQUIRE(b.ffn_x_l1.has_value());
                REQUIRE(b.handoff.router_reads_l1);
                REQUIRE(b.handoff.shared_expert_reads_l1);
                const bool saved_moe_in = b.handoff.moe_hot_reads_l1;
                struct Restore {
                    bool& flag;
                    bool prev;
                    ~Restore() { flag = prev; }
                } restore{b.handoff.moe_hot_reads_l1, saved_moe_in};
                b.handoff.moe_hot_reads_l1 = true;

                // Populate ffn_x_l1 from golden ffn.x, then overwrite DRAM ffn_x with a sentinel to model
                // FusedGrRead eliding mirror_dram when all FFN L1 consumers opt in.
                c.write(b.ffn_x, c.golden_padded("ffn.x"));
                ttnn::to_memory_config(b.ffn_x, b.ffn_x_l1->memory_config(), std::nullopt, *b.ffn_x_l1);
                finish();
                const std::vector<bfloat16> expected_x = b.ffn_x.to_vector<bfloat16>();
                const t::HostTensor<float> sentinel{
                    {t::kDecodeR, q::kWidth},
                    std::vector<float>(static_cast<std::size_t>(t::kDecodeR) * q::kWidth, kSentinel)};
                c.write(b.ffn_x, sentinel);

                ttiom::dense::ShapeEnv& shape_env = c.driver.env(c.program.env().R);
                ttiom::dense::PointSink* old = shape_env.points;
                shape_env.points = nullptr;
                c.program.slots().router->run(c.layer);
                shape_env.points = old;
                finish();

                const std::vector<float> staging = t::read_floats(b.staging);
                const std::vector<bfloat16> dram_x = b.ffn_x.to_vector<bfloat16>();
                for (int r = 0; r < rows; ++r) {
                    std::vector<bfloat16> staged_row(q::kWidth);
                    std::memcpy(
                        staged_row.data(),
                        staging.data() + static_cast<std::ptrdiff_t>(r * kStagingWidth),
                        q::kWidth * sizeof(bfloat16));
                    for (int col = 0; col < q::kWidth; ++col) {
                        const std::size_t idx = static_cast<std::size_t>(r) * q::kWidth + static_cast<std::size_t>(col);
                        REQUIRE(
                            std::bit_cast<std::uint16_t>(staged_row[static_cast<std::size_t>(col)]) ==
                            std::bit_cast<std::uint16_t>(expected_x[idx]));
                        REQUIRE(
                            std::bit_cast<std::uint16_t>(dram_x[idx]) == std::bit_cast<std::uint16_t>(expected_x[idx]));
                    }
                }
            });
        }
    }

    TEST_CASE("router fused: preserving PointSink captures logits_out_ and probs, and omits logits when unwanted") {
        t::Fixture& f_fused = t::Fixture::get({.layers = {0}});
        t::Fixture& f_unfused = t::Fixture::get({.layers = {0}, .router_fused = false});
        t::Driver d_fused(f_fused, "s1", 0);
        t::Driver d_unfused(f_unfused, "s1", 0);
        const std::vector<std::int32_t>& tokens = d_fused.golden().tokens();
        constexpr int kRows = 20;
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Prefill,
            .tokens = std::span(tokens).first(kRows),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::Last};
        const RouterStepProbs fused = run_router_step(d_fused, step, t::kDecodeR, true, true, false, true);
        const RouterStepProbs unfused = run_router_step(d_unfused, step, t::kDecodeR, false, true, false, true);
        REQUIRE(fused.rows == kRows);
        REQUIRE(fused.has_logits);
        REQUIRE(unfused.has_logits);
        CHECK(fused.logits_layer == 0);
        REQUIRE(fused.logits.size() == static_cast<std::size_t>(kRows) * q::kExperts);
        REQUIRE(fused.sink_probs.size() == static_cast<std::size_t>(kRows) * q::kExperts);
        CHECK(std::memcmp(fused.probs.data(), fused.sink_probs.data(), fused.probs.size() * sizeof(float)) == 0);

        t::RouterPickParity stats;
        t::accumulate_router_pick_parity(stats, fused.logits, fused.probs, unfused.logits, unfused.probs, kRows);
        t::check_router_pick_parity(stats, "s1 L0 preserving sink");

        const RouterStepProbs no_logits = run_router_step(d_fused, step, t::kDecodeR, true, true, false, false);
        CHECK_FALSE(no_logits.has_logits);
        REQUIRE(no_logits.sink_probs.size() == static_cast<std::size_t>(kRows) * q::kExperts);
        CHECK(std::memcmp(no_logits.probs.data(), fused.probs.data(), fused.probs.size() * sizeof(float)) == 0);
    }

    TEST_CASE("build_router_proj_weight uses the router_proj memory config for BF16 and BFP8_b; rejects bad specs") {
        ttnn::MeshDevice& dev = device();
        const auto info = ttiom::ops::dense_stream_device_info(dev);
        for (const ttnn::DataType dtype : {ttnn::DataType::BFLOAT16, ttnn::DataType::BFLOAT8_B}) {
            CAPTURE(dtype);
            const auto plan = ttiom::ops::plan_router_proj(2048, 288, info, {}, dtype);
            const ttnn::Tensor router_w =
                dense_weight_tensor(dev, 2048, 256, synthetic_weight_values(std::size_t{2048} * 256, 11U), dtype);
            const ttnn::Tensor gate_w = dense_weight_tensor(dev, 2048, 1, synthetic_weight_values(2048U, 23U), dtype);
            const ttnn::Tensor packed = q::build_router_proj_weight(dev, router_w, gate_w, plan);
            CHECK(packed.dtype() == dtype);
            CHECK(packed.logical_shape() == ttnn::Shape({1, 1, 288, 2048}));
            CHECK(packed.memory_config() == ttiom::ops::router_proj_weight_memory_config(plan, dev));
            const auto raw_r = raw_padded_tile_bytes(router_w);
            const auto raw_g = raw_padded_tile_bytes(gate_w);
            const auto want = q::merge_router_weight_tile_bytes(raw_r, raw_g, dtype, plan);
            const auto got = raw_padded_tile_bytes(packed);
            REQUIRE(got.size() == want.size());
            CHECK(std::memcmp(got.data(), want.data(), want.size()) == 0);
        }

        const auto plan = ttiom::ops::plan_router_proj(2048, 288, info, {}, ttnn::DataType::BFLOAT16);
        const ttnn::Tensor rw = dense_weight_tensor(
            dev, 2048, 256, synthetic_weight_values(std::size_t{2048} * 256, 7U), ttnn::DataType::BFLOAT16);
        const ttnn::Tensor gw =
            dense_weight_tensor(dev, 2048, 1, synthetic_weight_values(2048U, 9U), ttnn::DataType::BFLOAT16);
        const ttnn::Tensor rw_f32 = dense_weight_tensor(
            dev, 2048, 256, synthetic_weight_values(std::size_t{2048} * 256, 7U), ttnn::DataType::FLOAT32);
        const ttnn::Tensor gw_bfp8 =
            dense_weight_tensor(dev, 2048, 1, synthetic_weight_values(2048U, 9U), ttnn::DataType::BFLOAT8_B);
        const ttnn::Tensor rw_bad_cols = dense_weight_tensor(
            dev, 2048, 288, synthetic_weight_values(std::size_t{2048} * 288, 7U), ttnn::DataType::BFLOAT16);
        const ttnn::Tensor gw_bad_cols = dense_weight_tensor(
            dev, 2048, 16, synthetic_weight_values(std::size_t{2048} * 16, 9U), ttnn::DataType::BFLOAT16);
        CHECK_THROWS_AS(q::build_router_proj_weight(dev, rw_f32, gw, plan), std::invalid_argument);
        CHECK_THROWS_AS(q::build_router_proj_weight(dev, rw, gw_bfp8, plan), std::invalid_argument);
        CHECK_THROWS_AS(q::build_router_proj_weight(dev, rw_bad_cols, gw, plan), std::invalid_argument);
        CHECK_THROWS_AS(q::build_router_proj_weight(dev, rw, gw_bad_cols, plan), std::invalid_argument);
    }

    TEST_CASE("ffn_combine: ffn_y = bf16(routed + shared_y) bit for bit; no allocation on a second run; carried") {
        t::Fixture& f = layer0();
        t::Driver d(f, "s1", 0);
        const std::vector<std::int32_t>& tokens = d.golden().tokens();
        for (const auto [R, rows] : {std::pair{t::kDecodeR, 5}, std::pair{t::kChunkR, 100}}) {
            CAPTURE(R);
            const ttiom::dense::Step step{
                .mode = ttiom::dense::Mode::Prefill,
                .tokens = std::span(tokens).first(static_cast<std::size_t>(rows)),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::Last};
            q::Slots* slots = nullptr;
            std::vector<float> shared_y;
            const auto got = d.run_step(step, R, {"shared.out", "shared.gate"}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                slots = &c.program.slots();
                c.write(b.ffn_x, c.golden_padded("ffn.x"));
                slots->router->run(0);  // at R 32 it computes the Shared Expert's g (router.cpp)
                slots->shared_expert->run(0);
                c.write(b.routed, c.golden_padded("routed.out"));
                slots->ffn_combine->run(0);
                finish();
                const std::vector<float> routed = t::read_floats(b.routed), shared = t::read_floats(b.shared_y),
                                         y = t::read_floats(b.ffn_y);
                REQUIRE(y.size() == static_cast<std::size_t>(R) * q::kWidth);
                std::size_t differ = 0, first = y.size();
                for (std::size_t i = 0; i < y.size(); ++i) {
                    if (std::bit_cast<std::uint32_t>(y[i]) != bf16_rne(routed[i] + shared[i])) {
                        first = differ++ == 0 ? i : first;
                    }
                }
                if (differ > 0) {
                    MESSAGE(
                        differ << " values differ; the first at " << first << ": routed " << routed[first]
                               << " shared_y " << shared[first] << " ffn_y " << y[first] << " host "
                               << std::bit_cast<float>(bf16_rne(routed[first] + shared[first])));
                }
                CHECK(differ == 0);
                shared_y = shared;
            });
            REQUIRE(slots != nullptr);
            check_shared_y(got, shared_y, rows);
            ttiom::dense::ShapeEnv& env = d.env(R);
            ttiom::dense::PointSink* points = env.points;
            env.points = nullptr;
            const auto run_fused = [&] {
                slots->router->run(0);
                slots->shared_expert->run(0);
                slots->ffn_combine->run(0);
            };
            run_fused();  // warm up the fused (points == nullptr) path once before checking the second run
            dense::expect_no_allocation(device(), run_fused);
            env.points = points;
        }
        q::Program& p = d.program(t::kChunkR);
        q::Buffers& b = p.buffers();
        const auto address = [](const ttnn::Tensor& x) { return x.buffer()->address(); };
        const auto shared = address(b.shared_y), routed = address(b.routed), y = address(b.ffn_y);
        p.add_chunk_sets(1);
        p.bind_chunk(1);
        CHECK(address(b.shared_y) != shared);
        CHECK(address(b.routed) == routed);
        CHECK(address(b.ffn_y) == y);
        p.bind_chunk(0);
        CHECK(address(b.shared_y) == shared);
    }
}

TEST_SUITE("device") {
    TEST_CASE("moe_hook: hooks(R) reach the driver's moe_hook when set, golden routed.out when reset") {
        t::Fixture& f = layer0();
        t::Driver d(f, "s1", 0);
        RecordingMoe rec(d);
        const std::vector<std::int32_t>& tokens = d.golden().tokens();
        constexpr int kRows = 5;
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Prefill,
            .tokens = std::span(tokens).first(kRows),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::Last};
        (void)d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
            q::Buffers& b = c.program.buffers();
            c.write(b.ffn_x, c.golden_padded("ffn.x"));
            d.moe_hook = &rec;
            c.program.segment_b(0, d.hooks(t::kDecodeR));
            d.hooks(t::kDecodeR).moe_combine(0, b.routed);
            finish();
            const std::vector<float> set = t::read_floats(b.routed);
            CHECK(std::all_of(set.begin(), set.end(), [](float v) { return v == kRecorded; }));
            d.moe_hook = nullptr;
            d.hooks(t::kDecodeR).moe_combine(0, b.routed);
            finish();
            const std::vector<float> reset = t::read_floats(b.routed);
            const std::vector<float> golden = c.golden("routed.out").data;
            REQUIRE(golden.size() == static_cast<std::size_t>(kRows) * q::kWidth);
            CHECK(std::memcmp(reset.data(), golden.data(), golden.size() * sizeof(float)) == 0);
            CHECK(rec.hot_x == std::vector<std::uint64_t>{c.program.moe_x().buffer()->address()});
        });
        CHECK(rec.hot_layers == std::vector<int>{0});
        CHECK(rec.combine_layers == std::vector<int>{0});
    }

    TEST_CASE("fast_path: Router::run wires route_topk from StageEnv::moe and clears stale group_weights rows") {
        namespace dense_t = ttiom::dense;
        constexpr std::uint32_t kLayers = 41, kExperts = 256, kWords = 16;
        const auto spec = [](ttnn::DataType dtype, ttnn::Layout layout, ttnn::Shape shape) {
            return tt::tt_metal::TensorSpec(
                shape,
                tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{}));
        };
        struct Stub final : dense_t::MoeHook {
            int route(const dense_t::MoeInput&) override { return 0; }
            void hot(const dense_t::MoeDeviceInput&) override {}
            void cold(const dense_t::MoeInput&) override {}
            void combine(const dense_t::MoeDeviceInput&, ttnn::Tensor&) override {}
            const ttnn::Tensor* picks_out_tensor() const override { return &picks_out; }
            std::optional<dense_t::FastPathBindings> fast_path_bindings(int layer, int /*variant*/ = 1) const override {
                if (!enabled || layer != 0) {
                    return std::nullopt;
                }
                return dense_t::FastPathBindings{
                    .slot_map = &slot_map, .eligibility = &eligibility, .picks_out = &picks_out, .b_table = b_table};
            }
            bool enabled = true;
            ttnn::Tensor slot_map, eligibility, picks_out, idx, gw;
            std::optional<ttiom::ops::RouteTopkBTable> b_table;
        };
        const auto make_stub = [&]() {
            auto s = std::make_unique<Stub>();
            std::vector<std::uint16_t> smap(kLayers * kExperts);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                for (std::uint32_t e = 0; e < kExperts; ++e) {
                    smap[l * kExperts + e] =
                        static_cast<std::uint16_t>(l == 0 ? ((e * 37U) + 11U) % kExperts : (l == 40 ? e : e));
                }
            }
            std::vector<std::uint32_t> elig(kLayers, 0U);
            elig[0] = 1U;
            s->slot_map = ttnn::Tensor::from_vector(
                smap,
                spec(ttnn::DataType::UINT16, ttnn::Layout::ROW_MAJOR, ttnn::Shape({kLayers, kExperts})),
                &device());
            s->eligibility = ttnn::Tensor::from_vector(
                elig, spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({kLayers})), &device());
            s->picks_out = ttnn::Tensor::from_vector(
                std::vector<std::uint32_t>(kLayers * kWords, 0xA5A55A5AU),
                spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({kLayers, 1, kWords})),
                &device());
            s->idx = ttnn::Tensor::from_vector(
                std::vector<std::uint16_t>(8U, 0xBEEFU),
                spec(ttnn::DataType::UINT16, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1, 1, 1, 8})),
                &device());
            const float dirty = std::bit_cast<float>(0x41234567U);
            s->gw = ttnn::Tensor::from_vector(
                std::vector<float>(8U * 32U, dirty),
                spec(ttnn::DataType::FLOAT32, ttnn::Layout::TILE, ttnn::Shape({1, 8, 32, 1})),
                &device());
            s->b_table = ttiom::ops::RouteTopkBTable{
                .idx = s->idx, .group_weights = s->gw, .pad_with_last = false, .clear_unused_rows = false};
            return s;
        };

        t::Fixture& f = t::Fixture::get({.layers = {0}, .moe_fast_path = true});
        const auto make_step = [](const t::Driver& d) {
            return ttiom::dense::Step{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = std::span(d.golden().tokens()).first(1),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::None};
        };

        SUBCASE("hook with bindings and moe_fast_path=true writes picks_out and the G=8 tables") {
            t::Driver d(f, "s1", 0);
            const ttiom::dense::Step step = make_step(d);
            auto stub = make_stub();
            std::vector<std::int32_t> host_ids(8);
            std::vector<float> host_weights(8);
            (void)d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                c.write(b.ffn_x, c.golden_padded("ffn.x"));
                c.program.env().moe = stub.get();
                c.program.slots().router->run(0);
                finish();
                const std::vector<float> staging = t::read_floats(b.staging);
                REQUIRE(staging.size() == static_cast<std::size_t>(t::kDecodeR) * kStagingWidth);
                q::pick_rows(
                    q::kExperts, 8, std::span(staging).first(kStagingWidth), 1, host_ids, host_weights, {}, {});
            });

            const std::vector<std::uint16_t> smap = stub->slot_map.to_vector<std::uint16_t>();
            const std::vector<std::uint32_t> got = stub->picks_out.to_vector<std::uint32_t>();
            REQUIRE(got.size() == static_cast<std::size_t>(kLayers) * kWords);
            for (std::uint32_t j = 0; j < 8U; ++j) {
                CAPTURE(j);
                const std::uint32_t expert = static_cast<std::uint32_t>(host_ids[j]);
                const std::uint32_t slot = smap[expert];
                const std::uint32_t word_expert = (got[j / 2] >> ((j & 1U) * 16U)) & 0xFFFFU;
                const std::uint32_t word_slot = (got[4U + (j / 2)] >> ((j & 1U) * 16U)) & 0xFFFFU;
                CHECK(word_expert == expert);
                CHECK(word_slot == slot);
                CHECK(got[8U + j] == std::bit_cast<std::uint32_t>(host_weights[j]));
            }
            for (std::uint32_t l = 1; l < kLayers; ++l) {
                for (std::uint32_t w = 0; w < kWords; ++w) {
                    CHECK(got[l * kWords + w] == 0xA5A55A5AU);
                }
            }

            // The compact tables match CompactStage on the host picks, and stale rows 1..31 are zeroed.
            std::vector<ttiom::HotPick> picks;
            for (std::uint32_t j = 0; j < 8U; ++j) {
                picks.push_back(ttiom::HotPick{
                    .row = 0,
                    .expert = static_cast<std::int16_t>(host_ids[j]),
                    .slot = static_cast<std::int16_t>(smap[static_cast<std::size_t>(host_ids[j])]),
                    .weight = host_weights[j]});
            }
            ttiom::devexp::CompactStage ref_stage(kExperts, 8, /*pad_index=*/true);
            ref_stage.update(picks);
            CHECK(stub->idx.to_vector<std::uint16_t>() == ref_stage.idx());
            const std::vector<float> gw = stub->gw.to_vector<float>();
            REQUIRE(gw.size() == 8U * 32U);
            const std::vector<float>& ref = ref_stage.weight_tiles();
            for (std::uint32_t g = 0; g < 8U; ++g) {
                const std::size_t row0 = (std::size_t{g} * 1024U);
                CHECK(std::bit_cast<std::uint32_t>(gw[g * 32U]) == std::bit_cast<std::uint32_t>(ref[row0]));
                for (std::uint32_t r = 1; r < 32U; ++r) {
                    CHECK(std::bit_cast<std::uint32_t>(gw[(g * 32U) + r]) == 0U);
                }
            }
        }

        SUBCASE("moe_fast_path=false leaves picks_out and the compact tables untouched") {
            t::Driver d(f, "s1", 0);
            const ttiom::dense::Step step = make_step(d);
            auto stub = make_stub();
            (void)d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                c.write(b.ffn_x, c.golden_padded("ffn.x"));
                c.program.env().moe_fast_path = false;
                c.program.env().moe = stub.get();
                c.program.slots().router->run(0);
                finish();
            });
            const std::vector<std::uint32_t> got = stub->picks_out.to_vector<std::uint32_t>();
            CHECK(std::all_of(got.begin(), got.end(), [](std::uint32_t v) { return v == 0xA5A55A5AU; }));
            const std::vector<std::uint16_t> idx = stub->idx.to_vector<std::uint16_t>();
            CHECK(std::all_of(idx.begin(), idx.end(), [](std::uint16_t v) { return v == 0xBEEFU; }));
            const std::vector<float> gw = stub->gw.to_vector<float>();
            CHECK(std::all_of(
                gw.begin(), gw.end(), [](float v) { return std::bit_cast<std::uint32_t>(v) == 0x41234567U; }));
        }

        SUBCASE("a null StageEnv::moe leaves picks_out and the compact tables untouched") {
            t::Driver d(f, "s1", 0);
            const ttiom::dense::Step step = make_step(d);
            auto stub = make_stub();
            (void)d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                c.write(b.ffn_x, c.golden_padded("ffn.x"));
                c.program.env().moe = nullptr;
                c.program.slots().router->run(0);
                finish();
            });
            const std::vector<std::uint32_t> got = stub->picks_out.to_vector<std::uint32_t>();
            CHECK(std::all_of(got.begin(), got.end(), [](std::uint32_t v) { return v == 0xA5A55A5AU; }));
        }
    }
}

TEST_SUITE("full") {
    TEST_CASE("MOE stages: s1 layers 1, 2, 3 and 39, both schedules") {
        for (const int layer : {1, 2, 3, 39}) {
            both_s1_schedules(fast(), layer);
        }
    }

    TEST_CASE("MOE stages: l1 layers 3 and 39 from state 2048") {
        for (const int layer : {3, 39}) {
            for (const t::Schedule& s : schedules("l1")) {
                MESSAGE("l1 L" << layer << " from " << s.from_state);
                schedule_case(fast(), "l1", layer, s);
            }
        }
    }

    TEST_CASE("MOE stages: Precision{} (router off), s1 layer 0: logits and Shared Expert bounded, picks printed") {
        // bf16 logits flip near-ties the ceiling's fp32 logits keep, so c's untied fraction does not apply to them.
        t::Fixture& f = t::Fixture::get({.layers = {0}, .precision = q::Precision{}});
        schedule_case(f, "s1", 0, schedules("s1").front(), false);
    }

    TEST_CASE("router fused: refdata l1 layers 3 and 39 pick parity report") {
        t::Fixture& f_true = fast();
        t::Fixture& f_false = t::Fixture::get({.layers = {3, 39}, .router_fused = false});
        for (const int layer : {3, 39}) {
            CAPTURE(layer);
            t::Driver d_true(f_true, "l1", layer);
            t::Driver d_false(f_false, "l1", layer);
            for (const t::Schedule& s : schedules("l1")) {
                const RouterScheduleRows rt = run_router_schedule(d_true, s, true);
                const RouterScheduleRows ru = run_router_schedule(d_false, s, false);
                REQUIRE(rt.logits.size() == ru.logits.size());
                REQUIRE(rt.skipped_non_fused_rows == ru.skipped_non_fused_rows);
                if (rt.skipped_non_fused_rows > 0) {
                    MESSAGE(
                        "l1 L" << layer << ": " << rt.skipped_non_fused_rows
                               << " rows skipped (R != 32; the fused router does not run)");
                }
                t::RouterPickParity stats;
                for (std::size_t i = 0; i < rt.logits.size(); ++i) {
                    t::accumulate_router_pick_parity(stats, rt.logits[i], rt.probs[i], ru.logits[i], ru.probs[i], 1);
                }
                t::check_router_pick_parity(stats, ("l1 L" + std::to_string(layer)).c_str());
            }
        }
    }

    TEST_CASE("MOE stages: the valid rows do not depend on the padded rows") {
        t::Fixture& f = layer0();
        t::Driver d(f, "s1", 0);
        const std::vector<std::int32_t>& tokens = d.golden().tokens();
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = std::span(tokens).subspan(40, 5),
            .start_pos = 40,
            .logits = ttiom::dense::Logits::Last};
        const std::vector<std::string> points = {"router.logits", "router.probs", "shared.out", "shared.gate"};
        std::map<t::Padding, Picks> picks;
        std::map<t::Padding, std::map<std::string, t::Captured>> got;
        for (const t::Padding padding : {t::Padding::zeros, t::Padding::golden_rows}) {
            got[padding] = d.run_step(
                step, t::kDecodeR, points, [&](t::StepContext& c) { stages_call(c, picks[padding]); }, padding);
        }
        for (const std::string& p : points) {
            CAPTURE(p);
            const t::Captured &a = got[t::Padding::zeros].at(p), &b = got[t::Padding::golden_rows].at(p);
            REQUIRE(a.values.size() == b.values.size());
            CHECK(std::memcmp(a.values.data(), b.values.data(), a.values.size() * sizeof(float)) == 0);
        }
        CHECK(picks[t::Padding::zeros].ids == picks[t::Padding::golden_rows].ids);
        const std::vector<float>&wz = picks[t::Padding::zeros].weights, &wg = picks[t::Padding::golden_rows].weights;
        CHECK(std::memcmp(wz.data(), wg.data(), wz.size() * sizeof(float)) == 0);
    }
}

TEST_SUITE("device") {
    TEST_CASE("fast router: staging untouched, probs and picks bitwise equal to the ordinary router") {
        namespace dense_t = ttiom::dense;
        constexpr std::uint32_t kLayers = 41, kExperts = 256, kWords = 16;
        const auto spec = [](ttnn::DataType dtype, ttnn::Layout layout, ttnn::Shape shape) {
            return tt::tt_metal::TensorSpec(
                shape,
                tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{}));
        };
        struct Stub final : dense_t::MoeHook {
            int route(const dense_t::MoeInput&) override { return 0; }
            void hot(const dense_t::MoeDeviceInput&) override {}
            void cold(const dense_t::MoeInput&) override {}
            void combine(const dense_t::MoeDeviceInput&, ttnn::Tensor&) override {}
            std::optional<dense_t::FastPathBindings> fast_path_bindings(int layer, int /*variant*/ = 1) const override {
                if (layer != 0) {
                    return std::nullopt;
                }
                return dense_t::FastPathBindings{
                    .slot_map = &slot_map, .eligibility = &eligibility, .picks_out = &picks_out, .b_table = b_table};
            }
            ttnn::Tensor slot_map, eligibility, picks_out, idx, gw;
            std::optional<ttiom::ops::RouteTopkBTable> b_table;
        };
        const auto make_stub = [&]() {
            auto s = std::make_unique<Stub>();
            std::vector<std::uint16_t> smap(kLayers * kExperts);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                for (std::uint32_t e = 0; e < kExperts; ++e) {
                    smap[l * kExperts + e] = static_cast<std::uint16_t>(l == 0 ? ((e * 37U) + 11U) % kExperts : e);
                }
            }
            std::vector<std::uint32_t> elig(kLayers, 0U);
            elig[0] = 1U;
            s->slot_map = ttnn::Tensor::from_vector(
                smap,
                spec(ttnn::DataType::UINT16, ttnn::Layout::ROW_MAJOR, ttnn::Shape({kLayers, kExperts})),
                &device());
            s->eligibility = ttnn::Tensor::from_vector(
                elig, spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({kLayers})), &device());
            s->picks_out = ttnn::Tensor::from_vector(
                std::vector<std::uint32_t>(kLayers * kWords, 0xA5A55A5AU),
                spec(ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, ttnn::Shape({kLayers, 1, kWords})),
                &device());
            s->idx = ttnn::Tensor::from_vector(
                std::vector<std::uint16_t>(8U, 0xBEEFU),
                spec(ttnn::DataType::UINT16, ttnn::Layout::ROW_MAJOR, ttnn::Shape({1, 1, 1, 8})),
                &device());
            s->gw = ttnn::Tensor::from_vector(
                std::vector<float>(8U * 32U, 1.0f),
                spec(ttnn::DataType::FLOAT32, ttnn::Layout::TILE, ttnn::Shape({1, 8, 32, 1})),
                &device());
            s->b_table = ttiom::ops::RouteTopkBTable{
                .idx = s->idx, .group_weights = s->gw, .pad_with_last = false, .clear_unused_rows = false};
            return s;
        };
        t::Fixture& f = t::Fixture::get({.layers = {0}, .moe_fast_path = true});
        t::Driver d(f, "s1", 0);
        const ttiom::dense::Step step{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = std::span(d.golden().tokens()).first(1),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::None};
        auto normal = make_stub();
        std::vector<std::uint32_t> picks_run, picks_fast;
        std::vector<std::uint16_t> idx_run, idx_fast;
        std::vector<float> gw_run, gw_fast, staging_sentinel(std::size_t{t::kDecodeR} * kStagingWidth);
        for (std::size_t i = 0; i < staging_sentinel.size(); ++i) {
            staging_sentinel[i] = static_cast<float>(i) * 0.125f + 7.0f;
        }
        std::vector<float> staging_after_fast;
        const auto probs_run = d.run_step(step, t::kDecodeR, {"router.probs"}, [&](t::StepContext& c) {
            q::Buffers& b = c.program.buffers();
            c.write(b.ffn_x, c.golden_padded("ffn.x"));
            c.program.env().moe = normal.get();
            c.program.slots().router->run(0);
            finish();
            picks_run = normal->picks_out.to_vector<std::uint32_t>();
            idx_run = normal->idx.to_vector<std::uint16_t>();
            gw_run = normal->gw.to_vector<float>();
        });
        auto fast = make_stub();
        const auto probs_fast = d.run_step(step, t::kDecodeR, {"router.probs"}, [&](t::StepContext& c) {
            q::Buffers& b = c.program.buffers();
            c.write(b.ffn_x, c.golden_padded("ffn.x"));
            c.write(
                b.staging, dense::HostTensor<float>{.shape = {t::kDecodeR, kStagingWidth}, .data = staging_sentinel});
            c.program.env().moe = fast.get();
            c.program.slots().router->run_fast(0);
            finish();
            picks_fast = fast->picks_out.to_vector<std::uint32_t>();
            idx_fast = fast->idx.to_vector<std::uint16_t>();
            gw_fast = fast->gw.to_vector<float>();
            staging_after_fast = t::read_floats(b.staging);
        });
        REQUIRE(probs_run.at("router.probs").values.size() == probs_fast.at("router.probs").values.size());
        CHECK(
            std::memcmp(
                probs_run.at("router.probs").values.data(),
                probs_fast.at("router.probs").values.data(),
                probs_run.at("router.probs").values.size() * sizeof(float)) == 0);
        CHECK(picks_fast == picks_run);
        CHECK(idx_fast == idx_run);
        CHECK(std::memcmp(gw_fast.data(), gw_run.data(), gw_run.size() * sizeof(float)) == 0);
        REQUIRE(staging_after_fast.size() == staging_sentinel.size());
        CHECK(
            std::memcmp(staging_after_fast.data(), staging_sentinel.data(), staging_sentinel.size() * sizeof(float)) ==
            0);
    }

    TEST_CASE("fast FFN tail: bitwise equal to the ordinary tail, zero Cold combine, both handoff modes") {
        t::Fixture& f = t::Fixture::get({.layers = {}, .top = true, .moe_fast_path = true});
        for (const bool handoff : {false, true}) {
            CAPTURE(handoff);
            t::Driver d(f, "s1", 0);
            const std::vector<std::int32_t>& tokens = d.golden().tokens();
            const ttiom::dense::Step step{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = std::span(tokens).first(1),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::Last};
            RecordingMoe rec(d);
            std::vector<float> normal_streams, fast_streams;
            std::vector<int> normal_combine, normal_copy_hot, fast_combine, fast_copy_hot;
            const auto fill = [](int R, int width, float base) {
                dense::HostTensor<float> h{
                    .shape = {R, width}, .data = std::vector<float>(static_cast<std::size_t>(R) * width)};
                for (std::size_t i = 0; i < h.data.size(); ++i) {
                    h.data[i] = base + static_cast<float>(i % 997U) * 0.003f;
                }
                return h;
            };
            (void)d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                ttiom::dense::ShapeEnv& senv = c.driver.env(t::kDecodeR);
                const auto saved_points = senv.points;
                const bool saved_routed_writes = b.handoff.routed_writes_l1;
                struct Restore {
                    ttiom::dense::ShapeEnv& senv;
                    ttiom::dense::PointSink* saved_points;
                    q::Buffers& b;
                    bool saved_routed_writes;
                    ~Restore() {
                        b.handoff.routed_writes_l1 = saved_routed_writes;
                        senv.points = saved_points;
                    }
                } restore{senv, saved_points, b, saved_routed_writes};
                senv.points = nullptr;
                const auto write_inputs = [&] {
                    c.write(b.mid, fill(t::kDecodeR, q::kStreams * q::kWidth, 0.25f));
                    c.write(b.shared_y, fill(t::kDecodeR, q::kWidth, -0.5f));
                    if (handoff) {
                        c.write(b.routed, fill(t::kDecodeR, q::kWidth, 0.75f));
                        ttnn::to_memory_config(b.routed, b.routed_l1->memory_config(), std::nullopt, *b.routed_l1);
                        finish();
                        b.handoff.routed_writes_l1 = true;
                    }
                };
                c.driver.moe_hook = &rec;
                write_inputs();
                c.program.ffn_tail_last(c.driver.hooks(t::kDecodeR));
                finish();
                normal_streams = t::read_floats(b.streams);
                normal_combine = rec.combine_layers;
                normal_copy_hot = rec.copy_hot_layers;
                rec.combine_layers.clear();
                rec.copy_hot_layers.clear();
                write_inputs();
                c.program.ffn_tail_fast_last(c.driver.hooks(t::kDecodeR));
                finish();
                fast_streams = t::read_floats(b.streams);
                fast_combine = rec.combine_layers;
                fast_copy_hot = rec.copy_hot_layers;
                c.driver.moe_hook = nullptr;
            });
            REQUIRE(normal_streams.size() == fast_streams.size());
            CHECK(std::memcmp(normal_streams.data(), fast_streams.data(), normal_streams.size() * sizeof(float)) == 0);
            if (handoff) {
                CHECK(normal_combine.empty());
                CHECK(normal_copy_hot.empty());
                CHECK(fast_combine.empty());
                CHECK(fast_copy_hot.empty());
            } else {
                CHECK(normal_combine == std::vector<int>{39});
                CHECK(normal_copy_hot.empty());
                CHECK(fast_combine.empty());
                CHECK(fast_copy_hot == std::vector<int>{39});
            }
        }
    }

    TEST_CASE("SharedExpert: mixed-layer Q8Code + WidthSharded dispatches layer binding") {
        // Layer 0 (first_loaded) uses Q8Code (BankOrder); layer 1 falls back to WidthSharded with identical weights.
        // SharedExpert::run(1) must dispatch gate/up via layer 1's WidthSharded binding, not default_binding() (L0).
        constexpr std::uint32_t W = q::kWidth;
        constexpr std::uint32_t H = 512;
        constexpr std::uint32_t banks = 8;
        const ttiom::GgufSet& dummy_set = layer0().gguf();

        struct RawMatrix {
            std::vector<std::byte> nk;
            std::vector<std::uint16_t> kn;
        };
        const auto make_raw = [](std::uint32_t k_dim, std::uint32_t n_dim, std::uint32_t seed) {
            RawMatrix m;
            m.nk.resize(std::size_t{k_dim} * n_dim * 2U);
            m.kn.resize(std::size_t{k_dim} * n_dim);
            for (std::uint32_t n = 0; n < n_dim; ++n) {
                for (std::uint32_t k = 0; k < k_dim; ++k) {
                    const float v =
                        static_cast<float>((static_cast<int>((n * 7U + k * 3U + seed) % 17U) - 8)) * 0.03125f;
                    const std::uint16_t bits = std::bit_cast<std::uint16_t>(bfloat16(v));
                    std::memcpy(m.nk.data() + ((std::size_t{n} * k_dim + k) * 2U), &bits, 2U);
                    m.kn[std::size_t{k} * n_dim + n] = bits;
                }
            }
            return m;
        };
        const RawMatrix raw_gate = make_raw(W, H, 1U);
        const RawMatrix raw_up = make_raw(W, H, 5U);
        const RawMatrix raw_down = make_raw(H, W, 9U);
        const RawMatrix raw_sg = make_raw(W, 1U, 13U);

        const ttiom::dense::DensePolicy lossy_shared =
            ttiom::dense::parse_dense_policy(false, false, false, false, "shared", "");

        const auto make_spec = [&](int layer,
                                   const char* suffix,
                                   std::uint32_t k_dim,
                                   std::uint32_t n_dim,
                                   bool use_q8,
                                   bool width_sharded,
                                   const RawMatrix& raw) {
            const std::string name = "layers." + std::to_string(layer) + "." + suffix;
            ttiom::dense::MatrixRequest req;
            req.internal_name = name;
            req.family = "shared";
            req.rows = k_dim;
            req.cols = n_dim;
            req.stage_dtype = ttnn::DataType::BFLOAT16;
            req.layout = width_sharded ? ttiom::dense::LayoutKind::WidthSharded : ttiom::dense::LayoutKind::Interleaved;
            req.stream_eligible = use_q8;
            req.sources = {{.type = ttiom::gguf::Type::BF16, .dims = {k_dim, n_dim}}};
            ttiom::dense::MatrixConstraints c;
            c.dram_banks = banks;
            c.dram_cores = 110;
            if (width_sharded) {
                c.readers = 2;
                c.chunks = 1;
                c.out = ttnn::DataType::BFLOAT16;
            }
            ttiom::dense::GgufTensorSpec s;
            s.internal_name = name;
            s.layer = layer;
            s.rows = k_dim;
            s.cols = n_dim;
            const auto fallback_plan = ttiom::dense::resolve_matrix_plan(req, ttiom::dense::DensePolicy{}, c);
            if (use_q8) {
                s.dtype = ttnn::DataType::BFLOAT8_B;
                s.plan = ttiom::dense::resolve_matrix_plan(req, lossy_shared, c);
                REQUIRE(s.plan.logical == ttiom::dense::LogicalFormat::Q8Code);
                ttiom::dense::Q8PageSpec q8s;
                q8s.produce = [&raw, k_dim, n_dim, banks](
                                  const ttiom::GgufSet&,
                                  std::uint32_t,
                                  std::uint32_t,
                                  std::vector<std::byte>& code,
                                  std::vector<std::byte>& scale) -> std::optional<ttiom::ops::Q8CodeError> {
                    const auto geom = ttiom::ops::q8_code_geometry(k_dim, n_dim, banks);
                    code.assign(geom.padded_code_bytes, std::byte{0});
                    scale.assign(geom.padded_scale_bytes, std::byte{0});
                    return ttiom::ops::pack_bf16_bank_local(raw.kn, k_dim, n_dim, banks, code, scale);
                };
                q8s.code_device_spec = [k_dim, n_dim](ttnn::MeshDevice& dev) {
                    const auto info = ttiom::ops::dense_stream_device_info(dev);
                    const auto p = ttiom::ops::plan_q8_code_matmul(k_dim, n_dim, info);
                    return tt::tt_metal::TensorSpec(
                        ttnn::Shape({1U, 1U, p.geometry.nt_per_bank * 32U, p.geometry.banks * p.geometry.k}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::BFLOAT8_B,
                            tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                            ttiom::ops::q8_code_weight_memory_config(p, dev)));
                };
                q8s.scale_device_spec = [k_dim, n_dim](ttnn::MeshDevice& dev) {
                    const auto info = ttiom::ops::dense_stream_device_info(dev);
                    const auto p = ttiom::ops::plan_q8_code_matmul(k_dim, n_dim, info);
                    return tt::tt_metal::TensorSpec(
                        ttnn::Shape({1U, 1U, p.geometry.nt_per_bank, p.geometry.banks * p.geometry.k}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::UINT16,
                            tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                            ttiom::ops::q8_code_scale_memory_config(p, dev)));
                };
                q8s.fallback_produce_pages =
                    [](const ttiom::GgufSet&, std::uint32_t, std::uint32_t, std::vector<std::byte>&) {};
                q8s.fallback_plan = fallback_plan;
                s.q8 = std::move(q8s);
            } else {
                s.dtype = ttnn::DataType::BFLOAT16;
                s.plan = fallback_plan;
                s.produce_pages = [&raw, k_dim, n_dim](
                                      const ttiom::GgufSet&,
                                      std::uint32_t first_col,
                                      std::uint32_t padded_cols,
                                      std::vector<std::byte>& out) {
                    const std::size_t row_bytes = std::size_t{k_dim} * 2U;
                    const std::uint32_t valid_n = std::min(n_dim - first_col, padded_cols);
                    ttiom::dense::tilize_kn_bf16(
                        std::span<const std::byte>(
                            raw.nk.data() + std::size_t{first_col} * row_bytes, std::size_t{valid_n} * row_bytes),
                        k_dim,
                        valid_n,
                        padded_cols,
                        out);
                };
            }
            return s;
        };

        ttiom::dense::GgufUploadPlan plan;
        for (const int layer : {0, 1}) {
            const bool use_q8 = layer == 0;
            plan.tensors.push_back(
                make_spec(layer, "mlp.shared_expert.gate_proj.weight", W, H, use_q8, true, raw_gate));
            plan.tensors.push_back(make_spec(layer, "mlp.shared_expert.up_proj.weight", W, H, use_q8, true, raw_up));
            plan.tensors.push_back(
                make_spec(layer, "mlp.shared_expert.down_proj.weight", H, W, use_q8, true, raw_down));
            plan.tensors.push_back(make_spec(layer, "mlp.shared_expert_gate.weight", W, 1U, false, false, raw_sg));
        }

        const auto table = q::dram_sharded_table(ttnn::DataType::BFLOAT16);
        const ttiom::dense::Weights weights(device(), dummy_set, table, plan, std::vector<int>{0, 1}, false);
        q::Qwen4Args args;
        args.num_hidden_layers = 2;
        args.shared_expert_intermediate_size = static_cast<int>(H);
        args.layer_types = {"full_attention", "full_attention"};
        q::RecipeOptions ropts;
        ropts.layers = std::vector<int>{0, 1};
        ropts.top = false;
        q::Precision prec{true, true, true, true};
        q::Buffers bufs(device(), 32);
        q::StepTables tables(device(), 1);
        const ttiom::dense::Config dense_cfg;
        ttiom::dense::ShapeEnv shape_env{.device = device(), .R = 32, .config = dense_cfg, .rows = 4};
        q::SessionState state;
        q::StageEnv env{
            .device = device(),
            .args = args,
            .weights = weights,
            .options = ropts,
            .buffers = bufs,
            .tables = tables,
            .R = 32,
            .precision = prec,
            .shape = shape_env,
            .state = state};

        std::vector<bfloat16> x_vals(std::size_t{32} * W);
        for (std::size_t i = 0; i < x_vals.size(); ++i) {
            x_vals[i] = bfloat16(static_cast<float>((static_cast<int>(i % 19U) - 9)) * 0.0625f);
        }
        ttnn::copy_to_device(
            ttnn::Tensor::from_vector(x_vals, q::spec(ttnn::Shape({1, 1, 32, W}), ttnn::DataType::BFLOAT16), nullptr),
            bufs.ffn_x);
        finish();

        auto shared = q::make_shared_expert(env);
        shared->run(0);
        finish();
        const std::vector<float> y0 = t::read_floats(bufs.shared_y);

        shared->run(1);
        finish();
        const std::vector<float> y1 = t::read_floats(bufs.shared_y);

        const dense::Metrics m = dense::compare(
            std::span<const float>(y1).first(std::size_t{4} * W), std::span<const float>(y0).first(std::size_t{4} * W));
        CHECK(m.nonfinite_equal);
        CHECK(m.rel_l2 <= 1e-2);
    }

    TEST_CASE("shared_expert fused: L1 handoff, live_rows, DRAM sentinel, gr_points_active fallback, concurrent") {
        t::Fixture& f_off = t::Fixture::get({.layers = {0}, .shared_expert_layout = "off"});
        t::Fixture& f_fused = t::Fixture::get({.layers = {0}, .shared_expert_layout = "fused"});
        t::Fixture& f_conc = t::Fixture::get({.layers = {0}, .shared_expert_layout = "concurrent"});

        t::Driver d_off(f_off, "s1", 0);
        t::Driver d_fused(f_fused, "s1", 0);
        t::Driver d_conc(f_conc, "s1", 0);

        q::Buffers& b_off = d_off.program(t::kDecodeR).buffers();
        q::Buffers& b_fused = d_fused.program(t::kDecodeR).buffers();
        q::Buffers& b_conc = d_conc.program(t::kDecodeR).buffers();

        CHECK_FALSE(b_off.handoff.shared_expert_reads_l1);
        CHECK_FALSE(b_off.handoff.shared_y_writes_l1);
        CHECK(b_fused.handoff.shared_expert_reads_l1);
        CHECK(b_fused.handoff.shared_y_writes_l1);
        CHECK(b_conc.handoff.shared_expert_reads_l1);
        CHECK(b_conc.handoff.shared_y_writes_l1);

        // concurrent_shared() returns value only for "concurrent" when !gr_points_active().
        {
            ttiom::dense::ShapeEnv& env_off = d_off.env(t::kDecodeR);
            ttiom::dense::ShapeEnv& env_fused = d_fused.env(t::kDecodeR);
            ttiom::dense::ShapeEnv& env_conc = d_conc.env(t::kDecodeR);
            auto* saved_off = env_off.points;
            auto* saved_fused = env_fused.points;
            auto* saved_conc = env_conc.points;
            env_off.points = nullptr;
            env_fused.points = nullptr;
            env_conc.points = nullptr;
            CHECK_FALSE(d_off.program(t::kDecodeR).slots().shared_expert->concurrent_shared(0).has_value());
            CHECK_FALSE(d_fused.program(t::kDecodeR).slots().shared_expert->concurrent_shared(0).has_value());
            const auto sh = d_conc.program(t::kDecodeR).slots().shared_expert->concurrent_shared(0);
            REQUIRE(sh.has_value());
            CHECK(sh->x == &*b_conc.ffn_x_l1);
            CHECK(sh->out == &*b_conc.shared_y_l1);
            CHECK(sh->shared_gate == &*b_conc.shared_gate);
            env_off.points = saved_off;
            env_fused.points = saved_fused;
            env_conc.points = saved_conc;
            // With EagerMode (gr_points_active() == true), concurrent_shared() returns nullopt.
            CHECK_FALSE(d_conc.program(t::kDecodeR).slots().shared_expert->concurrent_shared(0).has_value());
        }

        // Run fused Layout 1 with L1 ffn_x_l1 and DRAM sentinels on ffn_x / shared_y, compare against off.
        const std::vector<std::int32_t>& tokens = d_off.golden().tokens();
        constexpr float kSentinel = 123.5f;
        for (const int rows : {1, 5}) {
            CAPTURE(rows);
            const ttiom::dense::Step step{
                .mode = rows == 1 ? ttiom::dense::Mode::Decode : ttiom::dense::Mode::Prefill,
                .tokens = std::span(tokens).first(static_cast<std::size_t>(rows)),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::Last};
            std::vector<float> ref_y, fused_y_l1, fused_y_dram;
            (void)d_off.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                auto* saved = c.driver.env(t::kDecodeR).points;
                c.driver.env(t::kDecodeR).points = nullptr;
                c.write(b.ffn_x, c.golden_padded("ffn.x"));
                ttnn::to_memory_config(b.ffn_x, b.ffn_x_l1->memory_config(), std::nullopt, *b.ffn_x_l1);
                c.program.slots().router->run(0);
                c.program.slots().shared_expert->run(0);
                c.driver.env(t::kDecodeR).points = saved;
                finish();
                ref_y = t::read_floats(b.shared_y);
            });
            (void)d_fused.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                auto* saved = c.driver.env(t::kDecodeR).points;
                c.driver.env(t::kDecodeR).points = nullptr;
                c.write(b.ffn_x, c.golden_padded("ffn.x"));
                ttnn::to_memory_config(b.ffn_x, b.ffn_x_l1->memory_config(), std::nullopt, *b.ffn_x_l1);
                const t::HostTensor<float> sentinel{
                    {t::kDecodeR, q::kWidth},
                    std::vector<float>(static_cast<std::size_t>(t::kDecodeR) * q::kWidth, kSentinel)};
                c.write(b.ffn_x, sentinel);
                c.write(b.shared_y, sentinel);
                c.program.slots().router->run(0);
                c.program.slots().shared_expert->run(0);
                // No allocation on a second call.
                dense::expect_no_allocation(device(), [&] { c.program.slots().shared_expert->run(0); });
                c.driver.env(t::kDecodeR).points = saved;
                finish();
                const ttnn::Tensor y_dram_copy = ttnn::to_memory_config(*b.shared_y_l1, tt::tt_metal::MemoryConfig{});
                fused_y_l1 = t::read_floats(y_dram_copy);
                fused_y_dram = t::read_floats(b.shared_y);
            });
            // DRAM shared_y remained untouched sentinel.
            CHECK(std::all_of(fused_y_dram.begin(), fused_y_dram.end(), [](float v) { return v == kSentinel; }));
            const std::size_t n = static_cast<std::size_t>(rows) * q::kWidth;
            const dense::Metrics m = dense::compare(std::span(fused_y_l1).first(n), std::span(ref_y).first(n));
            MESSAGE(
                "shared_expert fused vs off (" << rows << " rows): rel_l2=" << m.rel_l2 << " max_abs=" << m.max_abs);
            CHECK(m.nonfinite_equal);
            CHECK(m.rel_l2 <= 5e-3);
        }

        // Prefill chunk (R = 512) with shared_expert_layout=fused runs via WeightMatmul BankOrder fallback.
        {
            const ttiom::dense::Step chunk_step{
                .mode = ttiom::dense::Mode::Prefill,
                .tokens = std::span(tokens).first(64),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::Last};
            std::vector<float> ref_chunk, fused_chunk;
            (void)d_off.run_step(chunk_step, t::kChunkR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                c.write(b.ffn_x, c.golden_padded("ffn.x"));
                c.program.slots().shared_expert->run(0);
                finish();
                ref_chunk = t::read_floats(b.shared_y);
            });
            (void)d_fused.run_step(chunk_step, t::kChunkR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                c.write(b.ffn_x, c.golden_padded("ffn.x"));
                c.program.slots().shared_expert->run(0);
                finish();
                fused_chunk = t::read_floats(b.shared_y);
            });
            const std::size_t n = 64U * q::kWidth;
            const dense::Metrics m = dense::compare(std::span(fused_chunk).first(n), std::span(ref_chunk).first(n));
            CHECK(m.nonfinite_equal);
            CHECK(m.rel_l2 <= 1e-4);
        }
    }

    TEST_CASE("SharedExpert Q8Code: Q8_0 source, BF16 dense_lossy carrier, live rows 1-4, Chunk Step R=64 and trace") {
        namespace trace = ttnn::operations::trace;
        static constexpr std::uint32_t W = q::kWidth;
        static constexpr std::uint32_t H = 512U;
        static constexpr std::uint32_t kBanks = 8U;
        const ttiom::GgufSet& dummy_set = layer0().gguf();

        const auto make_q8_raw = [](std::uint32_t k, std::uint32_t n, std::uint32_t seed) {
            const std::uint32_t kt = k / 32U;
            std::vector<std::byte> raw(std::size_t{n} * kt * ttiom::ops::kQ8BlockBytes, std::byte{0});
            for (std::uint32_t col = 0; col < n; ++col) {
                for (std::uint32_t b = 0; b < kt; ++b) {
                    const std::size_t idx = (std::size_t{col} * kt) + b;
                    std::byte* blk = raw.data() + (idx * ttiom::ops::kQ8BlockBytes);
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
            std::vector<std::byte> nk(std::size_t{n} * k * 2U);
            std::vector<std::uint16_t> kn(std::size_t{k} * n);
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
                        const std::uint32_t k_idx = (b * 32U) + i;
                        std::memcpy(nk.data() + (((std::size_t{col} * k) + k_idx) * 2U), &h, 2U);
                        kn[(std::size_t{k_idx} * n) + col] = h;
                    }
                }
            }
            return std::pair{std::move(nk), std::move(kn)};
        };

        const std::vector<std::byte> raw_gate = make_q8_raw(W, H, 1U);
        const std::vector<std::byte> raw_up = make_q8_raw(W, H, 5U);
        const std::vector<std::byte> raw_down = make_q8_raw(H, W, 9U);
        const auto [bf16_gate_nk, bf16_gate_kn] = dequant_q8_bf16(raw_gate, W, H);
        const auto [bf16_up_nk, bf16_up_kn] = dequant_q8_bf16(raw_up, W, H);
        const auto [bf16_down_nk, bf16_down_kn] = dequant_q8_bf16(raw_down, H, W);
        std::vector<std::byte> raw_sg(std::size_t{W} * 2U);
        for (std::uint32_t k = 0; k < W; ++k) {
            const std::uint16_t h =
                std::bit_cast<std::uint16_t>(bfloat16(static_cast<float>((static_cast<int>(k % 15U) - 7)) * 0.03125f));
            std::memcpy(raw_sg.data() + (std::size_t{k} * 2U), &h, 2U);
        }

        const auto table = q::dram_sharded_table(ttnn::DataType::BFLOAT16);
        const auto build_weights = [&](bool bf16_carrier) {
            // Layer 0: Q8Code (either Q8_0 source with dense_q8_codes=true or BF16 carrier with dense_lossy=shared).
            // Layer 1: BF16 WidthSharded reference with identical weights.
            const ttiom::dense::DensePolicy pol =
                bf16_carrier ? ttiom::dense::parse_dense_policy(false, false, false, false, "shared", "")
                             : ttiom::dense::parse_dense_policy(false, false, false, true, "", "");
            ttiom::dense::GgufUploadPlan plan;
            const auto add = [&](int layer,
                                 const char* suffix,
                                 std::uint32_t k_dim,
                                 std::uint32_t n_dim,
                                 bool use_q8,
                                 bool width_sharded,
                                 const std::vector<std::byte>* q8_raw,
                                 const std::vector<std::byte>& bf16_nk,
                                 const std::vector<std::uint16_t>* bf16_kn) {
                const std::string name = "layers." + std::to_string(layer) + "." + suffix;
                ttiom::dense::MatrixRequest req;
                req.internal_name = name;
                req.family = width_sharded ? "shared" : "router";
                req.rows = k_dim;
                req.cols = n_dim;
                req.stage_dtype = ttnn::DataType::BFLOAT16;
                req.layout =
                    width_sharded ? ttiom::dense::LayoutKind::WidthSharded : ttiom::dense::LayoutKind::Interleaved;
                req.stream_eligible = use_q8;
                req.sources = {
                    {.type = (!use_q8 || bf16_carrier) ? ttiom::gguf::Type::BF16 : ttiom::gguf::Type::Q8_0,
                     .dims = {k_dim, n_dim}}};
                ttiom::dense::MatrixConstraints c;
                c.dram_banks = kBanks;
                c.dram_cores = 110;
                if (width_sharded) {
                    c.readers = 2;
                    c.chunks = 1;
                    c.out = ttnn::DataType::BFLOAT16;
                }
                ttiom::dense::GgufTensorSpec s;
                s.internal_name = name;
                s.layer = layer;
                s.rows = k_dim;
                s.cols = n_dim;
                const auto fb_plan = ttiom::dense::resolve_matrix_plan(req, ttiom::dense::DensePolicy{}, c);
                auto bf16_prod = [&bf16_nk, k_dim, n_dim](
                                     const ttiom::GgufSet&,
                                     std::uint32_t first_col,
                                     std::uint32_t padded_cols,
                                     std::vector<std::byte>& out) {
                    const std::size_t rb = std::size_t{k_dim} * 2U;
                    const std::uint32_t valid_n = std::min(n_dim - first_col, padded_cols);
                    ttiom::dense::tilize_kn_bf16(
                        std::span<const std::byte>(
                            bf16_nk.data() + (std::size_t{first_col} * rb), std::size_t{valid_n} * rb),
                        k_dim,
                        valid_n,
                        padded_cols,
                        out);
                };
                if (use_q8) {
                    s.dtype = ttnn::DataType::BFLOAT8_B;
                    s.plan = ttiom::dense::resolve_matrix_plan(req, pol, c);
                    REQUIRE(s.plan.logical == ttiom::dense::LogicalFormat::Q8Code);
                    ttiom::dense::Q8PageSpec q8s;
                    q8s.produce = [bf16_carrier, q8_raw, bf16_kn, k_dim, n_dim](
                                      const ttiom::GgufSet&,
                                      std::uint32_t,
                                      std::uint32_t,
                                      std::vector<std::byte>& code,
                                      std::vector<std::byte>& scale) -> std::optional<ttiom::ops::Q8CodeError> {
                        const auto geom = ttiom::ops::q8_code_geometry(k_dim, n_dim, kBanks);
                        code.assign(geom.padded_code_bytes, std::byte{0});
                        scale.assign(geom.padded_scale_bytes, std::byte{0});
                        if (bf16_carrier) {
                            return ttiom::ops::pack_bf16_bank_local(*bf16_kn, k_dim, n_dim, kBanks, code, scale);
                        }
                        return ttiom::ops::pack_q8_0_bank_local(*q8_raw, k_dim, n_dim, kBanks, code, scale);
                    };
                    q8s.code_device_spec = [k_dim, n_dim](ttnn::MeshDevice& dev) {
                        const auto info = ttiom::ops::dense_stream_device_info(dev);
                        const auto p = ttiom::ops::plan_q8_code_matmul(k_dim, n_dim, info);
                        return tt::tt_metal::TensorSpec(
                            ttnn::Shape({1U, 1U, p.geometry.nt_per_bank * 32U, p.geometry.banks * p.geometry.k}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::BFLOAT8_B,
                                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                                ttiom::ops::q8_code_weight_memory_config(p, dev)));
                    };
                    q8s.scale_device_spec = [k_dim, n_dim](ttnn::MeshDevice& dev) {
                        const auto info = ttiom::ops::dense_stream_device_info(dev);
                        const auto p = ttiom::ops::plan_q8_code_matmul(k_dim, n_dim, info);
                        return tt::tt_metal::TensorSpec(
                            ttnn::Shape({1U, 1U, p.geometry.nt_per_bank, p.geometry.banks * p.geometry.k}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::UINT16,
                                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                                ttiom::ops::q8_code_scale_memory_config(p, dev)));
                    };
                    q8s.fallback_produce_pages = bf16_prod;
                    q8s.fallback_plan = fb_plan;
                    s.q8 = std::move(q8s);
                } else {
                    s.dtype = ttnn::DataType::BFLOAT16;
                    s.plan = fb_plan;
                    s.produce_pages = bf16_prod;
                }
                plan.tensors.push_back(std::move(s));
            };

            for (const int layer : {0, 1}) {
                const bool use_q8 = layer == 0;
                add(layer,
                    "mlp.shared_expert.gate_proj.weight",
                    W,
                    H,
                    use_q8,
                    true,
                    &raw_gate,
                    bf16_gate_nk,
                    &bf16_gate_kn);
                add(layer, "mlp.shared_expert.up_proj.weight", W, H, use_q8, true, &raw_up, bf16_up_nk, &bf16_up_kn);
                add(layer,
                    "mlp.shared_expert.down_proj.weight",
                    H,
                    W,
                    use_q8,
                    true,
                    &raw_down,
                    bf16_down_nk,
                    &bf16_down_kn);
                add(layer, "mlp.shared_expert_gate.weight", W, 1U, false, false, nullptr, raw_sg, nullptr);
            }
            return ttiom::dense::Weights(device(), dummy_set, table, plan, std::vector<int>{0, 1}, false);
        };

        q::Qwen4Args args;
        args.num_hidden_layers = 2;
        args.shared_expert_intermediate_size = static_cast<int>(H);
        args.layer_types = {"full_attention", "full_attention"};
        q::RecipeOptions ropts;
        ropts.layers = std::vector<int>{0, 1};
        ropts.top = false;
        const q::Precision prec{true, true, true, true};
        const ttiom::dense::Config dense_cfg;

        for (const bool bf16_carrier : {false, true}) {
            CAPTURE(bf16_carrier);
            const ttiom::dense::Weights weights = build_weights(bf16_carrier);

            // Decode R=32: live rows 1..4 & 16 + trace capture/replay.
            for (const int live_rows : {1, 2, 3, 4, 16}) {
                CAPTURE(live_rows);
                q::Buffers bufs(device(), 32);
                q::StepTables tables(device(), 1);
                ttiom::dense::ShapeEnv shape_env{.device = device(), .R = 32, .config = dense_cfg, .rows = live_rows};
                q::SessionState state;
                q::StageEnv env{
                    .device = device(),
                    .args = args,
                    .weights = weights,
                    .options = ropts,
                    .buffers = bufs,
                    .tables = tables,
                    .R = 32,
                    .precision = prec,
                    .shape = shape_env,
                    .state = state};
                std::vector<bfloat16> x_vals(std::size_t{32} * W);
                for (std::size_t i = 0; i < x_vals.size(); ++i) {
                    x_vals[i] =
                        bfloat16(static_cast<float>((static_cast<int>((i * 7U + live_rows) % 19U) - 9)) * 0.0625f);
                }
                const ttnn::Tensor x_host = ttnn::Tensor::from_vector(
                    x_vals, q::spec(ttnn::Shape({1, 1, 32, W}), ttnn::DataType::BFLOAT16), nullptr);
                ttnn::copy_to_device(x_host, bufs.ffn_x);
                finish();

                auto shared = q::make_shared_expert(env);
                shared->run(0);
                finish();
                const std::vector<float> y0 = t::read_floats(bufs.shared_y);

                shared->run(1);
                finish();
                const std::vector<float> y1 = t::read_floats(bufs.shared_y);

                const auto n = static_cast<std::size_t>(live_rows) * W;
                const dense::Metrics m =
                    dense::compare(std::span<const float>(y0).first(n), std::span<const float>(y1).first(n));
                CHECK(m.nonfinite_equal);
                CHECK(m.rel_l2 <= 5e-2);  // existing shared.out stage bound (shared_expert.cpp)

                if (live_rows == 2) {
                    const auto tid = trace::begin_trace_capture(&device(), ttnn::QueueId{0});
                    shared->run(0);
                    trace::end_trace_capture(&device(), tid, ttnn::QueueId{0});
                    finish();
                    ttnn::copy_to_device(x_host, bufs.ffn_x);
                    finish();
                    ttiom::test::dense::expect_no_allocation(
                        device(), [&] { trace::execute_trace(&device(), tid, ttnn::QueueId{0}, true); });
                    const std::vector<float> y0_traced = t::read_floats(bufs.shared_y);
                    trace::release_trace(&device(), tid);
                    CHECK(std::memcmp(y0_traced.data(), y0.data(), n * sizeof(float)) == 0);
                }
            }

            // Chunk Step R=64.
            {
                q::Buffers bufs(device(), 64);
                q::StepTables tables(device(), 1);
                ttiom::dense::ShapeEnv shape_env{.device = device(), .R = 64, .config = dense_cfg, .rows = 64};
                q::SessionState state;
                q::StageEnv env{
                    .device = device(),
                    .args = args,
                    .weights = weights,
                    .options = ropts,
                    .buffers = bufs,
                    .tables = tables,
                    .R = 64,
                    .precision = prec,
                    .shape = shape_env,
                    .state = state};
                std::vector<bfloat16> x_vals(std::size_t{64} * W);
                for (std::size_t i = 0; i < x_vals.size(); ++i) {
                    x_vals[i] = bfloat16(static_cast<float>((static_cast<int>((i * 11U) % 19U) - 9)) * 0.0625f);
                }
                ttnn::copy_to_device(
                    ttnn::Tensor::from_vector(
                        x_vals, q::spec(ttnn::Shape({1, 1, 64, W}), ttnn::DataType::BFLOAT16), nullptr),
                    bufs.ffn_x);
                finish();

                auto shared = q::make_shared_expert(env);
                shared->run(0);
                finish();
                const std::vector<float> y0 = t::read_floats(bufs.shared_y);
                shared->run(1);
                finish();
                const std::vector<float> y1 = t::read_floats(bufs.shared_y);
                const dense::Metrics m = dense::compare(y0, y1);
                CHECK(m.nonfinite_equal);
                CHECK(m.rel_l2 <= 5e-2);  // existing shared.out stage bound (shared_expert.cpp)
            }
        }
    }

    TEST_CASE("SharedExpert: Bfp8B mixed-layer + mixed-fidelity gate/up/down, decode + Chunk Step, DRAM accounting") {
        const ttiom::GgufSet& gguf = layer0().gguf();
        const t::Golden g = t::Golden::open("s1");

        ttiom::dense::Config cfg;
        cfg.context_length = 4096;
        cfg.chunk_tokens = 128;
        cfg.sessions = 1;
        cfg.dense_stream = true;
        cfg.shared_expert_layout = "off";

        auto make_override = [](ttiom::dense::MatrixRole,
                                std::string_view name) -> std::optional<ttiom::dense::MatrixOverride> {
            using ttiom::dense::Fidelity;
            using ttiom::dense::LogicalFormat;
            using ttiom::dense::MatrixOverride;
            if (name == "layers.0.mlp.shared_expert.gate_proj.weight") {
                return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi2};
            }
            if (name == "layers.0.mlp.shared_expert.up_proj.weight" ||
                name == "layers.0.mlp.shared_expert.down_proj.weight") {
                return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi4};
            }
            return std::nullopt;
        };

        auto load_rec = [&](bool compact) {
            q::RecipeOptions ropts;
            ropts.layers = std::vector<int>{0, 1};
            ropts.top = false;
            ropts.allocate_state = false;
            if (compact) {
                ropts.dense_override_for = make_override;
            }
            auto rec = std::make_unique<q::Recipe>(gguf, cfg, q::Precision{true, true, true, true}, std::move(ropts));
            ttiom::dense::MemoryReport rep;
            const ttiom::dense::Context ctx{.device = device(), .gguf = &gguf};
            rec->load(ctx, rep);
            return std::pair{std::move(rec), std::move(rep)};
        };

        namespace bref = ttiom::test::qwen4::bfp8_ref;
        const q::Qwen4Args qargs = q::Qwen4Args::from_gguf(gguf);
        q::GgufPlanOptions plan_opts;
        plan_opts.dram_banks = device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        plan_opts.dense_override_for = make_override;
        const ttiom::dense::GgufUploadPlan bfp8_plan = q::qwen4_gguf_plan(gguf, qargs, false, plan_opts);
        const std::vector<float> w_gate_bfp8 =
            bref::unpack_spec_bfp8(gguf, bref::find_spec(bfp8_plan, "layers.0.mlp.shared_expert.gate_proj.weight"));
        const std::vector<float> w_up_bfp8 =
            bref::unpack_spec_bfp8(gguf, bref::find_spec(bfp8_plan, "layers.0.mlp.shared_expert.up_proj.weight"));
        const std::vector<float> w_down_bfp8 =
            bref::unpack_spec_bfp8(gguf, bref::find_spec(bfp8_plan, "layers.0.mlp.shared_expert.down_proj.weight"));
        const std::vector<float> w_sgate = bref::dequant_gguf_f32(gguf, "blk.0.ffn_gate_inp_shexp.weight");
        REQUIRE(w_sgate.size() == 2048U);

        const auto [ref_rec, ref_rep] = load_rec(false);
        const auto [rec, rep] = load_rec(true);
        const ttiom::dense::Weights& w = rec->weights();
        CHECK(w.plan("layers.0.mlp.shared_expert.gate_proj.weight").logical == ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(w.plan("layers.0.mlp.shared_expert.gate_proj.weight").fidelity == ttiom::dense::Fidelity::HiFi2);
        CHECK(w.plan("layers.0.mlp.shared_expert.up_proj.weight").fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(w.plan("layers.0.mlp.shared_expert_gate.weight").logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(w.plan("layers.1.mlp.shared_expert.gate_proj.weight").logical == ttiom::dense::LogicalFormat::Bf16);
        for (const char* suf :
             {"mlp.shared_expert.gate_proj.weight",
              "mlp.shared_expert.up_proj.weight",
              "mlp.shared_expert.down_proj.weight"}) {
            CHECK(w.at(0, suf).buffer()->size() == w.plan("layers.0." + std::string(suf)).padded_bytes);
        }
        CHECK(rep.weights < ref_rep.weights);

        auto run_se = [&](q::Recipe& r, int layer, int R, int n_rows) {
            ttiom::dense::ShapeEnv senv{.device = device(), .R = R, .config = cfg, .rows = n_rows, .step = 1};
            auto prog = r.program(senv);
            const t::HostTensor<float> x = g.rows(layer, "ffn.x", 0, n_rows);
            const auto& sh = prog->buffers().ffn_x.logical_shape();
            std::vector<bfloat16> xv(static_cast<std::size_t>(sh[-2]) * sh[-1], bfloat16(0.0f));
            for (std::size_t i = 0; i < std::min(xv.size(), x.data.size()); ++i) {
                xv[i] = bfloat16(x.data[i]);
            }
            const std::span<const std::int32_t> ids(g.tokens());
            const ttiom::dense::Step step{
                .mode = R == 32 ? ttiom::dense::Mode::Decode : ttiom::dense::Mode::Prefill,
                .tokens = ids.subspan(0, static_cast<std::size_t>(n_rows)),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::None};
            prog->tables({&step, 1});
            prog->write_tables(0);
            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(xv, q::spec(sh, ttnn::DataType::BFLOAT16), nullptr), prog->buffers().ffn_x);
            if (prog->buffers().shared_gate.has_value()) {
                if (prog->buffers().handoff.router_reads_l1 && prog->buffers().ffn_x_l1.has_value()) {
                    ttnn::to_memory_config(
                        prog->buffers().ffn_x,
                        prog->buffers().ffn_x_l1->memory_config(),
                        std::nullopt,
                        *prog->buffers().ffn_x_l1);
                }
                prog->slots().router->run(layer);
            }
            prog->slots().shared_expert->run(layer);
            finish();
            std::vector<float> y = t::read_floats(prog->buffers().shared_y);
            y.resize(static_cast<std::size_t>(n_rows) * t::kDim);
            return y;
        };

        auto host_se_bfp8_ref = [&](int n_rows, std::span<const std::uint32_t> row_ids) {
            const t::HostTensor<float> x = g.rows(0, "ffn.x", 0, n_rows);
            std::vector<float> x_bf16(static_cast<std::size_t>(n_rows) * 2048U);
            for (std::size_t i = 0; i < x_bf16.size(); ++i) {
                x_bf16[i] = static_cast<float>(bfloat16(x.data[i]));
            }
            const auto gate = bref::matmul_rows_fp64(x_bf16, w_gate_bfp8, row_ids, 2048U, 512U);
            const auto up = bref::matmul_rows_fp64(x_bf16, w_up_bfp8, row_ids, 2048U, 512U);
            std::vector<float> act(row_ids.size() * 512U);
            for (std::size_t i = 0; i < act.size(); ++i) {
                const double gv = static_cast<double>(gate[i]);
                act[i] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * static_cast<double>(up[i]));
            }
            std::vector<std::uint32_t> seq(row_ids.size());
            std::iota(seq.begin(), seq.end(), 0U);
            auto y = bref::matmul_rows_fp64(act, w_down_bfp8, seq, 512U, 2048U);
            for (std::size_t ri = 0; ri < row_ids.size(); ++ri) {
                double sg = 0.0;
                const float* xr = x_bf16.data() + std::size_t{row_ids[ri]} * 2048U;
                for (std::uint32_t k = 0; k < 2048U; ++k) {
                    sg += static_cast<double>(xr[k]) * static_cast<double>(w_sgate[k]);
                }
                const double scale = 1.0 / (1.0 + std::exp(-sg));
                for (std::uint32_t c = 0; c < 2048U; ++c) {
                    y[ri * 2048U + c] = static_cast<float>(static_cast<double>(y[ri * 2048U + c]) * scale);
                }
            }
            return y;
        };

        // Decode (R=32) and Chunk Step (R=64): layer 0 Bfp8B within test_expert_shared.cpp bounds; layer 1 bitwise.
        for (const auto [R, n_rows] : {std::pair{32, 4}, std::pair{64, 64}}) {
            const std::vector<float> got0 = run_se(*rec, 0, R, n_rows);
            const std::vector<std::uint32_t> row_ids =
                n_rows == 4 ? std::vector<std::uint32_t>{0U, 1U, 2U, 3U} : std::vector<std::uint32_t>{0U, 1U, 31U, 63U};
            const std::vector<float> ref0_bfp8 = host_se_bfp8_ref(n_rows, row_ids);
            const std::vector<float> got0_sel = bref::gather_rows(got0, row_ids, 2048U, 2048U);
            CHECK(bref::pearson_pcc(got0_sel, ref0_bfp8) >= 0.9999);
            CHECK(bref::rel_l2(got0_sel, ref0_bfp8) <= 1.5e-2);

            const std::vector<float> ref1 = run_se(*ref_rec, 1, R, n_rows);
            const std::vector<float> got1 = run_se(*rec, 1, R, n_rows);
            CHECK(ref1.size() == got1.size());
            CHECK(std::memcmp(ref1.data(), got1.data(), ref1.size() * sizeof(float)) == 0);
        }
    }

    TEST_CASE("SharedExpert: Bfp8B fused/concurrent planned fidelity (HiFi4 vs HiFi2) and BankOrder Chunk Step") {
        const ttiom::GgufSet& gguf = layer0().gguf();
        const t::Golden g = t::Golden::open("s1");

        ttiom::dense::Config cfg;
        cfg.context_length = 4096;
        cfg.chunk_tokens = 128;
        cfg.sessions = 1;
        cfg.dense_stream = true;
        // Default shared_expert_layout is "concurrent".
        REQUIRE(cfg.shared_expert_layout == "concurrent");

        auto make_uniform_override = [](ttiom::dense::Fidelity fid) {
            using ttiom::dense::LogicalFormat;
            using ttiom::dense::MatrixOverride;
            return [fid](ttiom::dense::MatrixRole, std::string_view name) -> std::optional<MatrixOverride> {
                if (name == "layers.0.mlp.shared_expert.gate_proj.weight" ||
                    name == "layers.0.mlp.shared_expert.up_proj.weight" ||
                    name == "layers.0.mlp.shared_expert.down_proj.weight") {
                    return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = fid};
                }
                return std::nullopt;
            };
        };

        auto make_mixed_override = [](ttiom::dense::MatrixRole,
                                      std::string_view name) -> std::optional<ttiom::dense::MatrixOverride> {
            using ttiom::dense::Fidelity;
            using ttiom::dense::LogicalFormat;
            using ttiom::dense::MatrixOverride;
            if (name == "layers.0.mlp.shared_expert.gate_proj.weight") {
                return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi2};
            }
            if (name == "layers.0.mlp.shared_expert.up_proj.weight" ||
                name == "layers.0.mlp.shared_expert.down_proj.weight") {
                return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi4};
            }
            return std::nullopt;
        };

        auto load_rec = [&](auto ov_fn) {
            q::RecipeOptions ropts;
            ropts.layers = std::vector<int>{0, 1};
            ropts.top = false;
            ropts.allocate_state = false;
            ropts.dense_override_for = std::move(ov_fn);
            auto rec = std::make_unique<q::Recipe>(gguf, cfg, q::Precision{true, true, true, true}, std::move(ropts));
            ttiom::dense::MemoryReport rep;
            const ttiom::dense::Context ctx{.device = device(), .gguf = &gguf};
            rec->load(ctx, rep);
            return rec;
        };

        namespace bref = ttiom::test::qwen4::bfp8_ref;
        const q::Qwen4Args qargs = q::Qwen4Args::from_gguf(gguf);
        q::GgufPlanOptions plan_opts;
        plan_opts.dram_banks = device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        plan_opts.shared_expert_bank_order = false;
        plan_opts.dense_override_for = make_uniform_override(ttiom::dense::Fidelity::HiFi4);
        const ttiom::dense::GgufUploadPlan bfp8_plan = q::qwen4_gguf_plan(gguf, qargs, false, plan_opts);
        const std::vector<float> w_gate_bfp8 =
            bref::unpack_spec_bfp8(gguf, bref::find_spec(bfp8_plan, "layers.0.mlp.shared_expert.gate_proj.weight"));
        const std::vector<float> w_up_bfp8 =
            bref::unpack_spec_bfp8(gguf, bref::find_spec(bfp8_plan, "layers.0.mlp.shared_expert.up_proj.weight"));
        const std::vector<float> w_down_bfp8 =
            bref::unpack_spec_bfp8(gguf, bref::find_spec(bfp8_plan, "layers.0.mlp.shared_expert.down_proj.weight"));
        const std::vector<float> w_sgate = bref::dequant_gguf_f32(gguf, "blk.0.ffn_gate_inp_shexp.weight");
        REQUIRE(w_sgate.size() == 2048U);

        const auto rec_hifi4 = load_rec(make_uniform_override(ttiom::dense::Fidelity::HiFi4));
        const auto rec_hifi2 = load_rec(make_uniform_override(ttiom::dense::Fidelity::HiFi2));
        const auto rec_mixed = load_rec(make_mixed_override);

        for (const auto* r : {rec_hifi4.get(), rec_hifi2.get(), rec_mixed.get()}) {
            const ttiom::dense::Weights& w = r->weights();
            for (const char* suf :
                 {"mlp.shared_expert.gate_proj.weight",
                  "mlp.shared_expert.up_proj.weight",
                  "mlp.shared_expert.down_proj.weight"}) {
                const auto& p = w.plan("layers.0." + std::string(suf));
                CHECK(p.logical == ttiom::dense::LogicalFormat::Bfp8B);
                CHECK(p.layout.kind == ttiom::dense::LayoutKind::BankOrder);
                CHECK(w.at(0, suf).buffer()->size() == p.padded_bytes);
            }
        }

        auto host_se_bfp8_ref = [&](int n_rows, std::span<const std::uint32_t> row_ids) {
            const t::HostTensor<float> x = g.rows(0, "ffn.x", 0, n_rows);
            std::vector<float> x_bf16(static_cast<std::size_t>(n_rows) * 2048U);
            for (std::size_t i = 0; i < x_bf16.size(); ++i) {
                x_bf16[i] = static_cast<float>(bfloat16(x.data[i]));
            }
            const auto gate = bref::matmul_rows_fp64(x_bf16, w_gate_bfp8, row_ids, 2048U, 512U);
            const auto up = bref::matmul_rows_fp64(x_bf16, w_up_bfp8, row_ids, 2048U, 512U);
            std::vector<float> act(row_ids.size() * 512U);
            for (std::size_t i = 0; i < act.size(); ++i) {
                const double gv = static_cast<double>(gate[i]);
                act[i] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * static_cast<double>(up[i]));
            }
            std::vector<std::uint32_t> seq(row_ids.size());
            std::iota(seq.begin(), seq.end(), 0U);
            auto y = bref::matmul_rows_fp64(act, w_down_bfp8, seq, 512U, 2048U);
            for (std::size_t ri = 0; ri < row_ids.size(); ++ri) {
                double sg = 0.0;
                const float* xr = x_bf16.data() + std::size_t{row_ids[ri]} * 2048U;
                for (std::uint32_t k = 0; k < 2048U; ++k) {
                    sg += static_cast<double>(xr[k]) * static_cast<double>(w_sgate[k]);
                }
                const double scale = 1.0 / (1.0 + std::exp(-sg));
                for (std::uint32_t c = 0; c < 2048U; ++c) {
                    y[ri * 2048U + c] = static_cast<float>(static_cast<double>(y[ri * 2048U + c]) * scale);
                }
            }
            return y;
        };

        struct SeRun {
            std::vector<float> y;
            std::optional<ttiom::dense::ConcurrentSharedExpert> sh0;
            std::optional<ttiom::dense::ConcurrentSharedExpert> sh1;
        };
        auto run_se = [&](q::Recipe& r, int layer, int R, int n_rows) {
            ttiom::dense::ShapeEnv senv{.device = device(), .R = R, .config = cfg, .rows = n_rows, .step = 1};
            auto prog = r.program(senv);
            const t::HostTensor<float> x = g.rows(layer, "ffn.x", 0, n_rows);
            q::Buffers& b = prog->buffers();
            const auto& sh = b.ffn_x.logical_shape();
            std::vector<bfloat16> xv(static_cast<std::size_t>(sh[-2]) * sh[-1], bfloat16(0.0f));
            for (std::size_t i = 0; i < std::min(xv.size(), x.data.size()); ++i) {
                xv[i] = bfloat16(x.data[i]);
            }
            const std::span<const std::int32_t> ids(g.tokens());
            const ttiom::dense::Step step{
                .mode = R == 32 ? ttiom::dense::Mode::Decode : ttiom::dense::Mode::Prefill,
                .tokens = ids.subspan(0, static_cast<std::size_t>(n_rows)),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::None};
            prog->tables({&step, 1});
            prog->write_tables(0);
            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(xv, q::spec(sh, ttnn::DataType::BFLOAT16), nullptr), b.ffn_x);
            if (b.ffn_x_l1.has_value() && (b.handoff.router_reads_l1 || b.handoff.shared_expert_reads_l1)) {
                ttnn::to_memory_config(b.ffn_x, b.ffn_x_l1->memory_config(), std::nullopt, *b.ffn_x_l1);
            }
            if (b.shared_gate.has_value()) {
                prog->slots().router->run(layer);
            }
            prog->slots().shared_expert->run(layer);
            finish();
            std::vector<float> y =
                (b.handoff.shared_y_writes_l1 && b.shared_y_l1.has_value())
                    ? t::read_floats(ttnn::to_memory_config(*b.shared_y_l1, tt::tt_metal::MemoryConfig{}))
                    : t::read_floats(b.shared_y);
            y.resize(static_cast<std::size_t>(n_rows) * t::kDim);
            return SeRun{
                .y = std::move(y),
                .sh0 = prog->slots().shared_expert->concurrent_shared(0),
                .sh1 = prog->slots().shared_expert->concurrent_shared(1)};
        };

        // Decode (R=32): concurrent_shared carries explicit planned fidelity + weight_format, and HiFi4 != HiFi2.
        {
            const SeRun r4 = run_se(*rec_hifi4, 0, 32, 4);
            const SeRun r2 = run_se(*rec_hifi2, 0, 32, 4);
            const SeRun rm = run_se(*rec_mixed, 0, 32, 4);

            REQUIRE(r4.sh0.has_value());
            CHECK(r4.sh0->fidelity == tt::tt_metal::MathFidelity::HiFi4);
            CHECK(r4.sh0->weight_format == ttiom::ops::WeightFormat::Bfp8B);
            REQUIRE(r4.sh1.has_value());
            CHECK(r4.sh1->fidelity == tt::tt_metal::MathFidelity::HiFi4);
            CHECK(r4.sh1->weight_format == ttiom::ops::WeightFormat::Bf16);

            REQUIRE(r2.sh0.has_value());
            CHECK(r2.sh0->fidelity == tt::tt_metal::MathFidelity::HiFi2);
            CHECK(r2.sh0->weight_format == ttiom::ops::WeightFormat::Bfp8B);
            REQUIRE(r2.sh1.has_value());
            CHECK(r2.sh1->fidelity == tt::tt_metal::MathFidelity::HiFi4);
            CHECK(r2.sh1->weight_format == ttiom::ops::WeightFormat::Bf16);

            // Mixed per-layer fidelity falls back to WeightMatmul BankOrder decode path.
            CHECK_FALSE(rm.sh0.has_value());

            const std::vector<std::uint32_t> row_ids{0U, 1U, 2U, 3U};
            const std::vector<float> ref = host_se_bfp8_ref(4, row_ids);
            for (const auto* got : {&r4.y, &r2.y, &rm.y}) {
                CHECK(bref::pearson_pcc(*got, ref) >= 0.9999);
                CHECK(bref::rel_l2(*got, ref) <= 1.5e-2);
            }
            CHECK(std::memcmp(r4.y.data(), r2.y.data(), r4.y.size() * sizeof(float)) != 0);
            CHECK(std::memcmp(r4.y.data(), rm.y.data(), r4.y.size() * sizeof(float)) != 0);
        }

        // Chunk Step (R=64): BankOrder WeightMatmul honors planned fidelity (HiFi4 != HiFi2).
        {
            const SeRun r4 = run_se(*rec_hifi4, 0, 64, 64);
            const SeRun r2 = run_se(*rec_hifi2, 0, 64, 64);
            const std::vector<std::uint32_t> row_ids{0U, 1U, 31U, 63U};
            const std::vector<float> ref = host_se_bfp8_ref(64, row_ids);
            const std::vector<float> y4_sel = bref::gather_rows(r4.y, row_ids, 2048U, 2048U);
            const std::vector<float> y2_sel = bref::gather_rows(r2.y, row_ids, 2048U, 2048U);
            CHECK(bref::pearson_pcc(y4_sel, ref) >= 0.9999);
            CHECK(bref::rel_l2(y4_sel, ref) <= 1.5e-2);
            CHECK(bref::pearson_pcc(y2_sel, ref) >= 0.9999);
            CHECK(bref::rel_l2(y2_sel, ref) <= 1.5e-2);
            CHECK(std::memcmp(r4.y.data(), r2.y.data(), r4.y.size() * sizeof(float)) != 0);
        }
    }

    TEST_CASE("shared_expert: qwen4.dense_lossy=shared uses Q8Code HiFi4 with dense_q8_codes=false, scalar gate BF16") {
        constexpr int kL = 0;
        const ttiom::GgufSet& gguf = layer0().gguf();
        const t::Golden g = t::Golden::open("s1");
        const std::span<const std::int32_t> ids(g.tokens());

        ttiom::dense::Config cfg;
        cfg.context_length = 4096;
        cfg.chunk_tokens = 128;
        cfg.sessions = 1;
        cfg.dense_q8_codes = false;
        cfg.dense_lossy = "shared";
        cfg.dense_lossy_fidelity = "";
        q::RecipeOptions ropts;
        ropts.layers = std::vector<int>{kL};
        ropts.top = false;
        ropts.allocate_state = false;
        q::Recipe rec(gguf, cfg, q::Precision{true, true, true, true}, std::move(ropts));
        ttiom::dense::MemoryReport rep;
        const ttiom::dense::Context ctx{.device = device(), .gguf = &gguf};
        rec.load(ctx, rep);

        const auto& w = rec.weights();
        for (const char* suf :
             {"mlp.shared_expert.gate_proj.weight",
              "mlp.shared_expert.up_proj.weight",
              "mlp.shared_expert.down_proj.weight"}) {
            const auto& mp = w.plan("layers.0." + std::string(suf));
            CHECK(mp.logical == ttiom::dense::LogicalFormat::Q8Code);
            CHECK(mp.storage == ttnn::DataType::BFLOAT8_B);
            CHECK(mp.fidelity == ttiom::dense::Fidelity::HiFi4);
            CHECK(mp.layout.kind == ttiom::dense::LayoutKind::BankOrder);
            CHECK_NOTHROW((void)w.scale_at(kL, suf));
        }
        const auto& sg = w.plan("layers.0.mlp.shared_expert_gate.weight");
        CHECK(sg.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(sg.storage == ttnn::DataType::BFLOAT16);

        const auto run_layout = [&](const std::string& layout) {
            ttiom::dense::Config run_cfg = cfg;
            run_cfg.shared_expert_layout = layout;
            q::RecipeOptions run_ropts;
            run_ropts.layers = std::vector<int>{kL};
            run_ropts.top = false;
            run_ropts.allocate_state = false;
            q::Recipe run_rec(gguf, run_cfg, q::Precision{true, true, true, true}, std::move(run_ropts));
            ttiom::dense::MemoryReport run_rep;
            run_rec.load(ctx, run_rep);
            ttiom::dense::ShapeEnv senv{.device = device(), .R = t::kDecodeR, .config = run_cfg, .rows = 1, .step = 1};
            auto prog = run_rec.program(senv);
            const ttiom::dense::Step step{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = ids.subspan(0, 1),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::None};
            prog->tables({&step, 1});
            prog->write_tables(0);
            q::Buffers& b = prog->buffers();
            const auto& sh = b.ffn_x.logical_shape();
            const auto src = g.rows(kL, "ffn.x", 0, 1);
            std::vector<bfloat16> v(static_cast<std::size_t>(sh[-2]) * sh[-1], bfloat16(0.0f));
            for (std::size_t i = 0; i < std::min(v.size(), src.data.size()); ++i) {
                v[i] = bfloat16(src.data[i]);
            }
            ttnn::copy_to_device(ttnn::Tensor::from_vector(v, q::spec(sh, ttnn::DataType::BFLOAT16), nullptr), b.ffn_x);
            if (b.ffn_x_l1.has_value() && (b.handoff.router_reads_l1 || b.handoff.shared_expert_reads_l1)) {
                ttnn::to_memory_config(b.ffn_x, b.ffn_x_l1->memory_config(), std::nullopt, *b.ffn_x_l1);
            }
            if (b.shared_gate.has_value()) {
                prog->slots().router->run(kL);
            }
            const auto conc = prog->slots().shared_expert->concurrent_shared(kL);
            const bool scales_match =
                conc.has_value() &&
                conc->w_gate_scales == &run_rec.weights().scale_at(kL, "mlp.shared_expert.gate_proj.weight") &&
                conc->w_up_scales == &run_rec.weights().scale_at(kL, "mlp.shared_expert.up_proj.weight") &&
                conc->w_down_scales == &run_rec.weights().scale_at(kL, "mlp.shared_expert.down_proj.weight");
            const bool reads_l1 = b.handoff.shared_expert_reads_l1;
            const bool writes_l1 = b.handoff.shared_y_writes_l1;
            prog->slots().shared_expert->run(kL);
            finish();
            std::vector<float> y =
                (writes_l1 && b.shared_y_l1.has_value())
                    ? t::read_floats(ttnn::to_memory_config(*b.shared_y_l1, tt::tt_metal::MemoryConfig{}))
                    : t::read_floats(b.shared_y);
            y.resize(2048U);
            return std::tuple{std::move(y), conc, scales_match, reads_l1, writes_l1};
        };

        const auto [y_off, conc_off, scales_off, reads_l1_off, writes_l1_off] = run_layout("off");
        const auto [y_fused, conc_fused, scales_fused, reads_l1_fused, writes_l1_fused] = run_layout("fused");
        const auto [y_conc, conc_conc, scales_conc, reads_l1_conc, writes_l1_conc] = run_layout("concurrent");

        // layout=off falls back to standalone q8_code_matmul (no concurrent descriptor, DRAM I/O).
        CHECK_FALSE(conc_off.has_value());
        CHECK_FALSE(scales_off);
        CHECK_FALSE(reads_l1_off);
        CHECK_FALSE(writes_l1_off);

        // layout=fused dispatches through ops::expert_shared (L1 handoff, no concurrent descriptor).
        CHECK_FALSE(conc_fused.has_value());
        CHECK_FALSE(scales_fused);
        CHECK(reads_l1_fused);
        CHECK(writes_l1_fused);

        // layout=concurrent populates ConcurrentSharedExpert with Q8Code + HiFi4 + all 3 scale pointers.
        REQUIRE(conc_conc.has_value());
        CHECK(conc_conc->weight_format == ttiom::ops::WeightFormat::Q8Code);
        CHECK(conc_conc->fidelity == tt::tt_metal::MathFidelity::HiFi4);
        CHECK(scales_conc);
        CHECK(reads_l1_conc);
        CHECK(writes_l1_conc);

        // Fused Q8Code output matches standalone q8_code_matmul baseline closely and is finite/non-zero.
        bool any_nonzero = false;
        for (std::size_t i = 0; i < 2048U; ++i) {
            CHECK(std::isfinite(y_fused[i]));
            any_nonzero = any_nonzero || (y_fused[i] != 0.0f);
        }
        CHECK(any_nonzero);
        namespace bref = ttiom::test::qwen4::bfp8_ref;
        CHECK(bref::pearson_pcc(y_fused, y_off) >= 0.9999);
        CHECK(bref::rel_l2(y_fused, y_off) <= 5e-3);
        CHECK(std::memcmp(y_fused.data(), y_conc.data(), y_fused.size() * sizeof(float)) == 0);
    }

    TEST_CASE(
        "segment_ab: prefers_route_topk_shared overlaps shared_expert with route_topk bitwise; MXFP4 keeps "
        "down_with_shared") {
        t::Fixture& f = t::Fixture::get({.layers = {0}, .top = false, .sessions = 2, .moe_fast_path = true});
        t::Driver d(f, "s1", 0);
        const std::int32_t sess0 = 0;
        const std::int32_t sess1 = 1;
        const std::int64_t pos0 = 0;
        const ttiom::dense::Mode mode0 = ttiom::dense::Mode::Decode;
        const ttiom::dense::Step step0{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = std::span(d.golden().tokens()).first(1),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::None,
            .sessions = {&sess0, 1},
            .positions = {&pos0, 1},
            .modes = {&mode0, 1}};
        const ttiom::dense::Step step1{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = std::span(d.golden().tokens()).first(1),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::None,
            .sessions = {&sess1, 1},
            .positions = {&pos0, 1},
            .modes = {&mode0, 1}};

        struct OverlapProbeMoe final : ttiom::dense::MoeHook {
            bool prefer_route = false;
            bool support_down = true;
            int hot_calls = 0;
            int hot_with_shared = 0;
            ttnn::Tensor slot_map, eligibility, picks_out, idx, gw;

            OverlapProbeMoe() {
                auto& dev = device();
                std::vector<std::uint16_t> sm(41U * 256U);
                for (std::size_t i = 0; i < sm.size(); ++i) {
                    sm[i] = static_cast<std::uint16_t>(i % 256U);
                }
                const auto rm_spec = [](ttnn::DataType dt, std::vector<std::uint32_t> s) {
                    return tt::tt_metal::TensorSpec(
                        ttnn::Shape(std::move(s)),
                        tt::tt_metal::TensorLayout(
                            dt, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
                };
                slot_map = ttnn::Tensor::from_vector(sm, rm_spec(ttnn::DataType::UINT16, {41, 256}), &dev);
                eligibility = ttnn::Tensor::from_vector(
                    std::vector<std::uint32_t>(41U, 1U), rm_spec(ttnn::DataType::UINT32, {41}), &dev);
                picks_out = ttnn::Tensor::from_vector(
                    std::vector<std::uint32_t>(41U * 16U, 0U), rm_spec(ttnn::DataType::UINT32, {41, 1, 16}), &dev);
                idx = ttnn::Tensor::from_vector(
                    std::vector<std::uint16_t>(8U, 0xFFFFU), rm_spec(ttnn::DataType::UINT16, {1, 1, 1, 8}), &dev);
                gw = ttnn::Tensor::from_vector(
                    std::vector<float>(8U * 32U, 0.0f),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, 8, 32, 1}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::FLOAT32,
                            tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                            tt::tt_metal::MemoryConfig{})),
                    &dev);
            }

            int route(const ttiom::dense::MoeInput&) override { return 1; }
            int variants(int) const override { return 2; }
            bool supports_concurrent_shared(int, int v) const override { return support_down && v > 0; }
            bool prefers_route_topk_shared(int, int v) const override { return prefer_route && v > 0; }
            std::optional<ttiom::dense::FastPathBindings> fast_path_bindings(int, int) const override {
                return ttiom::dense::FastPathBindings{
                    .slot_map = &slot_map,
                    .eligibility = &eligibility,
                    .picks_out = &picks_out,
                    .b_table = ttiom::ops::RouteTopkBTable{.idx = idx, .group_weights = gw},
                };
            }
            void hot(const ttiom::dense::MoeDeviceInput& in) override {
                ++hot_calls;
                if (in.shared_expert != nullptr) {
                    ++hot_with_shared;
                }
            }
            void cold(const ttiom::dense::MoeInput&) override {}
            void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor&) override {}
        };

        std::vector<std::uint32_t> picks_ref, picks_ov;
        std::vector<std::uint16_t> idx_ref, idx_ov;
        std::vector<float> gw_ref, gw_ov, y_ref, y_ov;

        // 1. Baseline: run_fast(0, nullptr) + shared_expert->run(0), plus MXFP4 segment_ab check.
        OverlapProbeMoe mxfp4_moe;
        mxfp4_moe.prefer_route = false;
        mxfp4_moe.support_down = true;
        {
            t::Driver d1(f, "s1", 0);
            (void)d1.run_step(step0, t::kDecodeR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                auto& senv = c.driver.env(t::kDecodeR);
                const auto saved_pts = senv.points;
                senv.points = nullptr;
                c.program.env().moe = &mxfp4_moe;
                c.driver.moe_hook = &mxfp4_moe;
                c.write(b.e0, c.golden_padded("ffn.x"));
                c.program.segment_ab(0, c.driver.hooks(t::kDecodeR), /*variant=*/1);
                c.program.slots().shared_expert->run(0);
                finish();
                picks_ref = mxfp4_moe.picks_out.to_vector<std::uint32_t>();
                idx_ref = mxfp4_moe.idx.to_vector<std::uint16_t>();
                gw_ref = mxfp4_moe.gw.to_vector<float>();
                y_ref = (b.handoff.shared_y_writes_l1 && b.shared_y_l1.has_value())
                            ? t::read_floats(ttnn::to_memory_config(*b.shared_y_l1, tt::tt_metal::MemoryConfig{}))
                            : t::read_floats(b.shared_y);
                senv.points = saved_pts;
            });
        }
        CHECK(mxfp4_moe.hot_calls == 1);
        CHECK(mxfp4_moe.hot_with_shared == 1);

        // 2. bfp4_native overlap: prefers_route_topk_shared = true -> route_topk_with_shared runs shared_expert,
        //    and hot() receives shared_expert == nullptr.
        OverlapProbeMoe bfp4_moe;
        bfp4_moe.prefer_route = true;
        bfp4_moe.support_down = true;
        {
            t::Driver d2(f, "s1", 0);
            (void)d2.run_step(step1, t::kDecodeR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                auto& senv = c.driver.env(t::kDecodeR);
                const auto saved_pts = senv.points;
                senv.points = nullptr;
                c.program.env().moe = &bfp4_moe;
                c.driver.moe_hook = &bfp4_moe;
                c.write(b.e0, c.golden_padded("ffn.x"));
                c.program.segment_ab(0, c.driver.hooks(t::kDecodeR), /*variant=*/1);
                finish();
                picks_ov = bfp4_moe.picks_out.to_vector<std::uint32_t>();
                idx_ov = bfp4_moe.idx.to_vector<std::uint16_t>();
                gw_ov = bfp4_moe.gw.to_vector<float>();
                y_ov = (b.handoff.shared_y_writes_l1 && b.shared_y_l1.has_value())
                           ? t::read_floats(ttnn::to_memory_config(*b.shared_y_l1, tt::tt_metal::MemoryConfig{}))
                           : t::read_floats(b.shared_y);
                senv.points = saved_pts;
            });
        }
        CHECK(bfp4_moe.hot_calls == 1);
        CHECK(bfp4_moe.hot_with_shared == 0);
        CHECK(picks_ov == picks_ref);
        CHECK(idx_ov == idx_ref);
        CHECK(std::memcmp(gw_ov.data(), gw_ref.data(), gw_ref.size() * sizeof(float)) == 0);
        REQUIRE(y_ov.size() == y_ref.size());
        CHECK(std::memcmp(y_ov.data(), y_ref.data(), 2048U * sizeof(float)) == 0);
    }

    TEST_CASE("segment_ab: fused router_proj_topk[_with_shared] matches point-capture fallback bitwise at M_live=4") {
        t::Fixture& f = t::Fixture::get({.layers = {0}, .top = false, .sessions = 12, .moe_fast_path = true});
        t::Driver d(f, "s1", 0);
        const std::array<std::int32_t, 4> sess_a = {0, 1, 2, 3};
        const std::array<std::int32_t, 4> sess_b = {4, 5, 6, 7};
        const std::array<std::int32_t, 4> sess_c = {8, 9, 10, 11};
        const std::array<std::int64_t, 4> pos = {0, 0, 0, 0};
        const std::array<ttiom::dense::Mode, 4> modes = {
            ttiom::dense::Mode::Decode,
            ttiom::dense::Mode::Decode,
            ttiom::dense::Mode::Decode,
            ttiom::dense::Mode::Decode};
        const auto make_step = [&](const std::array<std::int32_t, 4>& s) {
            return ttiom::dense::Step{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = std::span(d.golden().tokens()).first(4),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::None,
                .sessions = s,
                .positions = pos,
                .modes = modes};
        };
        const ttiom::dense::Step step_a = make_step(sess_a);
        const ttiom::dense::Step step_b = make_step(sess_b);
        const ttiom::dense::Step step_c = make_step(sess_c);

        struct MultiRowProbeMoe final : ttiom::dense::MoeHook {
            bool prefer_route = true;
            int hot_calls = 0;
            int hot_with_shared = 0;
            ttnn::Tensor slot_map, eligibility, picks_out, idx, gw;

            MultiRowProbeMoe() {
                auto& dev = device();
                std::vector<std::uint16_t> sm(41U * 256U);
                for (std::size_t i = 0; i < sm.size(); ++i) {
                    sm[i] = static_cast<std::uint16_t>((i * 7U) % 256U);
                }
                const auto rm_spec = [](ttnn::DataType dt, std::vector<std::uint32_t> s) {
                    return tt::tt_metal::TensorSpec(
                        ttnn::Shape(std::move(s)),
                        tt::tt_metal::TensorLayout(
                            dt, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
                };
                slot_map = ttnn::Tensor::from_vector(sm, rm_spec(ttnn::DataType::UINT16, {41, 256}), &dev);
                eligibility = ttnn::Tensor::from_vector(
                    std::vector<std::uint32_t>(41U, 1U), rm_spec(ttnn::DataType::UINT32, {41}), &dev);
                picks_out = ttnn::Tensor::from_vector(
                    std::vector<std::uint32_t>(41U * 4U * 16U, 0U), rm_spec(ttnn::DataType::UINT32, {41, 4, 16}), &dev);
                idx = ttnn::Tensor::from_vector(
                    std::vector<std::uint16_t>(32U, 0xFFFFU), rm_spec(ttnn::DataType::UINT16, {1, 1, 1, 32}), &dev);
                gw = ttnn::Tensor::from_vector(
                    std::vector<float>(32U * 32U, 0.0f),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, 32, 32, 1}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::FLOAT32,
                            tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                            tt::tt_metal::MemoryConfig{})),
                    &dev);
            }

            int route(const ttiom::dense::MoeInput&) override { return 3; }
            int variants(int) const override { return 4; }
            bool supports_concurrent_shared(int, int v) const override { return v > 0; }
            bool prefers_route_topk_shared(int, int v) const override { return prefer_route && v > 0; }
            std::optional<ttiom::dense::FastPathBindings> fast_path_bindings(int, int) const override {
                return ttiom::dense::FastPathBindings{
                    .slot_map = &slot_map,
                    .eligibility = &eligibility,
                    .picks_out = &picks_out,
                    .b_table = ttiom::ops::RouteTopkBTable{.idx = idx, .group_weights = gw},
                };
            }
            void hot(const ttiom::dense::MoeDeviceInput& in) override {
                ++hot_calls;
                if (in.shared_expert != nullptr) {
                    ++hot_with_shared;
                }
            }
            void cold(const ttiom::dense::MoeInput&) override {}
            void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor&) override {}
        };

        struct ProbsCaptureSink final : ttiom::dense::PointSink {
            int probs_captured = 0;
            void step_begin(const ttiom::dense::Step&) override {}
            bool runs_layer(int) const override { return true; }
            bool preserves_fused_path() const override { return true; }
            bool wants(std::string_view name) const override { return name == "router.probs"; }
            void at_point(std::string_view name, int, ttnn::Tensor&, int, const ttiom::dense::PointMap*) override {
                if (name == "router.probs") {
                    ++probs_captured;
                }
            }
            void step_end() override {}
        };

        std::vector<std::uint32_t> picks_fb, picks_fused32, picks_fused16;
        std::vector<std::uint16_t> idx_fb, idx_fused32, idx_fused16;
        std::vector<float> gw_fb, gw_fused32, gw_fused16, y_fb, y_fused32, y_fused16;

        // 1. Point-capture fallback (wants router.probs): router_proj + route_topk_with_shared.
        MultiRowProbeMoe fb_moe;
        ProbsCaptureSink sink;
        {
            t::Driver d1(f, "s1", 0);
            (void)d1.run_step(step_a, t::kDecodeR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                auto& senv = c.driver.env(t::kDecodeR);
                const auto saved_pts = senv.points;
                senv.points = &sink;
                c.program.env().moe = &fb_moe;
                c.driver.moe_hook = &fb_moe;
                c.write(b.e0, c.golden_padded("ffn.x"));
                c.program.segment_ab(0, c.driver.hooks(t::kDecodeR), /*variant=*/3);
                finish();
                picks_fb = fb_moe.picks_out.to_vector<std::uint32_t>();
                idx_fb = fb_moe.idx.to_vector<std::uint16_t>();
                gw_fb = fb_moe.gw.to_vector<float>();
                y_fb = (b.handoff.shared_y_writes_l1 && b.shared_y_l1.has_value())
                           ? t::read_floats(ttnn::to_memory_config(*b.shared_y_l1, tt::tt_metal::MemoryConfig{}))
                           : t::read_floats(b.shared_y);
                senv.points = saved_pts;
            });
        }
        CHECK(sink.probs_captured == 1);
        CHECK(fb_moe.hot_with_shared == 0);

        // 2. Fused 32-core router_proj_topk_with_shared (points == nullptr, prefer_route = true).
        MultiRowProbeMoe fused32_moe;
        {
            t::Driver d2(f, "s1", 0);
            (void)d2.run_step(step_b, t::kDecodeR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                auto& senv = c.driver.env(t::kDecodeR);
                const auto saved_pts = senv.points;
                senv.points = nullptr;
                c.program.env().moe = &fused32_moe;
                c.driver.moe_hook = &fused32_moe;
                c.write(b.e0, c.golden_padded("ffn.x"));
                c.program.segment_ab(0, c.driver.hooks(t::kDecodeR), /*variant=*/3);
                finish();
                picks_fused32 = fused32_moe.picks_out.to_vector<std::uint32_t>();
                idx_fused32 = fused32_moe.idx.to_vector<std::uint16_t>();
                gw_fused32 = fused32_moe.gw.to_vector<float>();
                y_fused32 = (b.handoff.shared_y_writes_l1 && b.shared_y_l1.has_value())
                                ? t::read_floats(ttnn::to_memory_config(*b.shared_y_l1, tt::tt_metal::MemoryConfig{}))
                                : t::read_floats(b.shared_y);
                senv.points = saved_pts;
            });
        }
        CHECK(fused32_moe.hot_with_shared == 0);

        // 3. Fused 16-core router_proj_topk + standalone shared_expert (MXFP4 mode: prefer_route = false).
        MultiRowProbeMoe fused16_moe;
        fused16_moe.prefer_route = false;
        {
            t::Driver d3(f, "s1", 0);
            (void)d3.run_step(step_c, t::kDecodeR, {}, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                auto& senv = c.driver.env(t::kDecodeR);
                const auto saved_pts = senv.points;
                senv.points = nullptr;
                c.program.env().moe = &fused16_moe;
                c.driver.moe_hook = &fused16_moe;
                c.write(b.e0, c.golden_padded("ffn.x"));
                c.program.segment_ab(0, c.driver.hooks(t::kDecodeR), /*variant=*/3);
                c.program.slots().shared_expert->run(0);
                finish();
                picks_fused16 = fused16_moe.picks_out.to_vector<std::uint32_t>();
                idx_fused16 = fused16_moe.idx.to_vector<std::uint16_t>();
                gw_fused16 = fused16_moe.gw.to_vector<float>();
                y_fused16 = (b.handoff.shared_y_writes_l1 && b.shared_y_l1.has_value())
                                ? t::read_floats(ttnn::to_memory_config(*b.shared_y_l1, tt::tt_metal::MemoryConfig{}))
                                : t::read_floats(b.shared_y);
                senv.points = saved_pts;
            });
        }
        CHECK(fused16_moe.hot_with_shared == 1);

        CHECK(picks_fused32 == picks_fb);
        CHECK(idx_fused32 == idx_fb);
        CHECK(std::memcmp(gw_fused32.data(), gw_fb.data(), gw_fb.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(y_fused32.data(), y_fb.data(), 4U * 2048U * sizeof(float)) == 0);

        CHECK(picks_fused16 == picks_fb);
        CHECK(idx_fused16 == idx_fb);
        CHECK(std::memcmp(gw_fused16.data(), gw_fb.data(), gw_fb.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(y_fused16.data(), y_fb.data(), 4U * 2048U * sizeof(float)) == 0);
    }
}
