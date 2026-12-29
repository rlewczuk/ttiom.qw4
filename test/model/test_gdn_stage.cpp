// SPDX-License-Identifier: Apache-2.0

// GDN/ROWS32, GDN/CHUNK and GDN/BREADTH: Qwen's GDN stage in its 32-row and chunk shapes
// (src/model/dense/gdn.cpp) on the stage-test driver (support/driver.hpp), run directly
// (program.slots().gdn->run), fed golden attn.x. Suite `stage` (layer 0, 3 sets): s1's F2 schedule (Rows32 [0, 64) +
// Score16 [64, 96) + Decode) and F1 schedule (Chunk [0, 96) + Decode) in variant A, both states at the call ends
// against state/{64,96,104}; two parts against one; the stage without a GdnState and the refused chunk options; chunk
// padding invariance, the n = 2 handover, determinism and the program cache; replay = eager and no allocation. Suite
// `full` (the 30 GDN layers, 1 set): s1 at layers 0, 1, 2, 38 in F1, F2 and F3 (Rows32 [0, 64) + Chunk [64, 96) +
// Decode) and F1 at chunk R 1,024; l1 at all 30 GDN layers from state/2496, Chunk [2496, 2560) at R 2,048 + 8 decode
// steps; both variants everywhere, and in every chunk call the fused config against the phased one bitwise (the
// config rule); the transient peak and times of one layer at R 2,048 and 32 rows. Every number is printed with its c
// (bounds.hpp); no bound is loosened.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>

#include "alloc_check.hpp"
#include "dense/compute_config.hpp"
#include "dense/points.hpp"
#include "dense/runtime.hpp"
#include "dense/tilize.hpp"
#include "device_fixture.hpp"
#include "bfp8_ref.hpp"
#include "driver.hpp"
#include "model/dense/gguf_weights.hpp"
#include "q8_reference.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/ops/gdn_proj.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/qsa_out_gate.hpp"
#include "model/dense/dense_stream_table.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/gdn.hpp"
#include "model/dense/gdn_state.hpp"
#include "model/dense/program.hpp"
#include "model/dense/testing.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "conv_history.hpp"
#include "stage_calls.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
using ttiom::test::dense::device;

constexpr int kLayer = 0;
constexpr std::size_t kChannels = 8192, kRecurrent = std::size_t{32} * 128 * 128, kConv = 3 * kChannels;

std::vector<std::string> stage_points(const q::GdnFuse& fuse) {
    std::vector<std::string> pts = {"gdn.qkv", "gdn.z", "gdn.a", "gdn.b"};
    if (!fuse.gates) {
        pts.emplace_back("gdn.g");
        pts.emplace_back("gdn.beta");
    }
    if (!fuse.norm) {
        pts.emplace_back("gdn.core");
    }
    pts.emplace_back("gdn.normed");
    pts.emplace_back("attn.y");
    return pts;
}

std::vector<std::string> chunk_extra_points(const q::GdnFuse& fuse) {
    std::vector<std::string> pts = {"gdn.q", "gdn.k", "gdn.v"};
    if (fuse.gates) {
        pts.emplace_back("gdn.g");
        pts.emplace_back("gdn.beta");
    }
    if (fuse.norm) {
        pts.emplace_back("gdn.core");
    }
    return pts;
}

// Layer 0 and 3 state sets: one recipe per gdn_fuse setting for every default case.
t::Fixture& fixture(std::optional<std::string> gdn_fuse = std::nullopt) {
    return t::Fixture::get(
        {.layers = {kLayer}, .precision = std::nullopt, .top = false, .sessions = 3, .gdn_fuse = std::move(gdn_fuse)});
}

// The 30 GDN layers (every layer but QSA's) and 1 state set: the breadth cases' recipe (suite `full`).
std::vector<int> gdn_layers() {
    std::vector<int> layers;
    for (int layer = 0; layer < t::kLayers; ++layer) {
        if (std::find(t::kQsaLayers.begin(), t::kQsaLayers.end(), layer) == t::kQsaLayers.end()) {
            layers.push_back(layer);
        }
    }
    return layers;
}
t::Fixture& breadth() {
    return t::Fixture::get({.layers = gdn_layers(), .precision = std::nullopt, .top = false, .sessions = 1});
}
// s1's GDN layers with gdn.* points; l1's chunk R.
constexpr std::array<int, 4> kS1Layers = {0, 1, 2, 38};
constexpr int kLongR = 2048;

q::GdnState& state(t::Fixture& f) {
    auto* s = dynamic_cast<q::GdnState*>(f.recipe().session_state().gdn.get());
    REQUIRE(s != nullptr);
    return *s;
}

void finish() { tt::tt_metal::distributed::Finish(device().mesh_command_queue(0)); }

void mirror_attn_x_l1(q::Buffers& b) {
    if (b.handoff.gdn_reads_l1 && b.attn_x_l1.has_value()) {
        ttnn::to_memory_config(b.attn_x, b.attn_x_l1->memory_config(), std::nullopt, *b.attn_x_l1);
    }
}

// HF's conv state [8192, 4] → the device's history [3, 8192] (support/conv_history.hpp).
std::vector<float> hf_history(const t::HostTensor<float>& conv) { return t::gdn_hf_history(conv.data); }

// state/{R} of `layer` into `set`.
void restore(t::Fixture& f, const t::Golden& g, int set, std::int64_t R, int layer = kLayer) {
    const t::HostTensor<float> s = g.state(R, layer, "gdn.state");
    state(f).write(set, layer, s.data, hf_history(g.state(R, layer, "gdn.conv")));
}

struct States {
    std::vector<float> recurrent = std::vector<float>(kRecurrent), conv = std::vector<float>(kConv);
};

States read_states(t::Fixture& f, int set, int layer = kLayer) {
    finish();
    States s;
    state(f).read(set, layer, s.recurrent, s.conv);
    return s;
}

std::optional<t::CeilingPoint> ceiling(
    const t::CeilingReport& r, t::Phase phase, const std::string& point, int layer = kLayer) {
    return phase == t::Phase::Prefill ? r.point(t::Mode::PerLayer, std::nullopt, layer, point)
                                      : r.decode_max(t::Mode::PerLayer, layer, point);
}

// Set `set`'s Recurrent State and conv state at the driver's layer at R against state/{R}: the Recurrent State
// bounded by gdn.core's bound and c, the conv state by gdn.qkv's. A report without that point at the layer (l1's
// holds no gdn.* point) gives c = 0, so the bound is the 5e-2 floor, printed with "ceiling —".
void check_states(t::Driver& d, t::Fixture& f, int set, std::int64_t R, t::Phase phase, const std::string& what) {
    const int layer = d.layer();
    const States got = read_states(f, set, layer);
    const t::Golden& g = d.golden();
    struct Item {
        const char* name;
        const std::vector<float>& device;
        std::vector<float> golden;
        const char* point;
    };
    for (const Item& item :
         {Item{"Recurrent State", got.recurrent, g.state(R, layer, "gdn.state").data, "gdn.core"},
          Item{"conv state", got.conv, hf_history(g.state(R, layer, "gdn.conv")), "gdn.qkv"}}) {
        const ttiom::test::dense::Metrics m = ttiom::test::dense::compare(item.device, item.golden);
        const std::optional<t::CeilingPoint> c = ceiling(d.report(), phase, item.point, layer);
        const std::optional<double> bound =
            c ? t::point_bound(d.report(), phase, layer, item.point) : t::point_bound(item.point, 0.0);
        MESSAGE(t::report_line(
            what + " L" + std::to_string(layer) + " " + item.name + " at " + std::to_string(R) +
                " (c, bound: " + item.point + ")",
            m,
            c,
            bound));
        REQUIRE(bound.has_value());
        CHECK(m.nonfinite_equal);
        CHECK(m.rel_l2 <= *bound);
    }
}

std::string name(q::GdnVariant variant) { return variant == q::GdnVariant::A ? "A" : "B"; }

// Records gdn.core (o, token-major [R, 4096]: a pure permute of o) of the stage runs it sees.
class CoreSink : public ttiom::dense::PointSink {
public:
    std::vector<float> core;
    void step_begin(const ttiom::dense::Step&) override {}
    bool runs_layer(int /*layer*/) const override { return true; }
    void at_point(
        std::string_view n, int /*layer*/, ttnn::Tensor& t, int /*rows*/, const ttiom::dense::PointMap*) override {
        if (n == "gdn.core") {
            core = t::read_floats(t);
        }
    }
    void step_end() override {}
};

// The elements of a and b whose bits differ, and their largest absolute difference.
struct Diff {
    std::size_t differing = 0;
    double max_abs = 0;
};
Diff diff(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    Diff d;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            ++d.differing;
            d.max_abs = std::max(d.max_abs, static_cast<double>(std::abs(a[i] - b[i])));
        }
    }
    return d;
}

// The config checks of a case: chunk calls, and those bitwise equal.
struct Tally {
    int calls = 0, equal = 0;

    // The summary line; with the fused config the factory's default, every call must have been equal.
    void finish(const std::string& what) const {
        MESSAGE("config check " << what << ": " << equal << " of " << calls << " chunk calls bitwise equal");
        CHECK(calls > 0);
        if (std::holds_alternative<ttnn::transformer::ChunkGdnFusedProgramConfig>(q::GdnChunkOptions{}.config)) {
            CHECK(equal == calls);
        }
    }
};

// GDN's config rule (spec § Reproducible Mode): in every chunk call, before the slot's golden run, the fused and
// the phased program config (forward substitution both) run from the set's state, and their o (gdn.core, all R
// rows) and final Recurrent State are compared bitwise; the state is put back after each. Two stages per program
// and variant, made on first use over the program's env; every run is on set 0, so they need no tables() call (their
// set list defaults to {0}). Declare it after its Driver (it holds stages over the driver's programs).
class ConfigCheck {
public:
    ConfigCheck(t::Fixture& f, Tally& tally) : f_(f), tally_(tally) {}

    void run(t::StepContext& c, q::GdnVariant variant, const std::string& what) {
        namespace tr = ttnn::transformer;
        Stages& s = stages_[{&c.program, variant}];
        if (!s.fused) {
            s.fused = q::make_gdn(c.program.env(), variant, {.config = tr::ChunkGdnFusedProgramConfig{}});
            s.phased = q::make_gdn(c.program.env(), variant, {.config = tr::ChunkGdnPhasedProgramConfig{}});
        }
        const int layer = c.layer;
        const States s0 = read_states(f_, 0, layer);
        const auto one = [&](q::Stage& stage, std::vector<float>& core) {
            ttiom::dense::ShapeEnv& env = c.driver.env(c.program.env().R);
            ttiom::dense::PointSink* points = env.points;
            CoreSink sink;
            env.points = &sink;
            stage.run(layer);
            env.points = points;
            core = std::move(sink.core);
            const States after = read_states(f_, 0, layer);
            state(f_).write(0, layer, s0.recurrent, s0.conv);
            return after.recurrent;
        };
        std::vector<float> core_fused, core_phased;
        const std::vector<float> state_fused = one(*s.fused, core_fused);
        const std::vector<float> state_phased = one(*s.phased, core_phased);
        REQUIRE(!core_fused.empty());
        const Diff o = diff(core_fused, core_phased), st = diff(state_fused, state_phased);
        const bool equal = o.differing == 0 && st.differing == 0;
        ++tally_.calls;
        tally_.equal += equal ? 1 : 0;
        MESSAGE(
            "config check " << what << " L" << layer << " variant " << name(variant) << " chunk [" << c.first << ", "
                            << c.first + c.rows << ") at R " << c.program.env().R << ": fused vs phased "
                            << std::string(equal ? "bitwise equal" : "DIFFER") << " (o: " << o.differing << " of "
                            << core_fused.size() << " differ, max abs " << o.max_abs
                            << "; Recurrent State: " << st.differing << " of " << state_fused.size()
                            << " differ, max abs " << st.max_abs << ")");
    }

private:
    struct Stages {
        std::unique_ptr<q::Stage> fused, phased;
    };
    t::Fixture& f_;
    Tally& tally_;
    std::map<std::pair<const q::Program*, q::GdnVariant>, Stages> stages_;
};

// The shared GDN call (support/stage_calls.hpp) in the variant's inputs, with the config check in a chunk call (when
// given); at the driver's layer.
void gdn_call(t::StepContext& c, q::GdnVariant variant, ConfigCheck* check = nullptr, const std::string& what = {}) {
    std::function<void()> before;
    if (check != nullptr && c.program.env().R != t::kDecodeR) {
        before = [&] { check->run(c, variant, what); };
    }
    t::gdn_call(c, variant == q::GdnVariant::B, before);
}

// The schedule of qwen4-fast's s1 run: 0 = F1 (Chunk [0, 96) + Decode [96, 104)), 1 = F2 (Rows32 [0, 64) + Score16
// [64, 96) + Decode).
const t::Schedule& fast_s1(std::size_t i) {
    for (const t::Run& r : t::qwen4_fast().runs) {
        if (r.set == "s1") {
            return r.schedules.at(i);
        }
    }
    throw std::logic_error("qwen4-fast has no run of s1");
}
const t::Schedule& f1() { return fast_s1(0); }
const t::Schedule& f2() { return fast_s1(1); }
// GDN's F3: Rows32 [0, 64) + Chunk [64, 96) + Decode [96, 104), the handover from gdn_step into the chunk.
const t::Schedule& f3() {
    static const t::Schedule s{
        .from_state = 0,
        .segments = {{t::Shape::Rows32, 0, 64}, {t::Shape::Chunk, 64, 96}, {t::Shape::Decode, 96, 104}}};
    return s;
}

// The variant's stage in the driver's programs at R 32 and its chunk R (A is the programs' own).
void use_variant(t::Driver& d, q::GdnVariant variant) {
    if (variant == q::GdnVariant::B) {
        for (const int R : {t::kDecodeR, d.chunk_R}) {
            q::Program& program = d.program(R);
            q::testing::set_slot(program, "gdn", q::make_gdn(program.env(), variant));
        }
    }
}

// s1 at the driver's layer in a schedule from a fresh set 0, one run per segment (the driver needs every captured
// point emitted in every step; the chunk's run also compares chunk_extra_points), both states at every call end the
// set's state_at holds, which must be `ends`. The driver's stage is the variant's already (use_variant).
void golden_s1(
    t::Driver& d,
    t::Fixture& f,
    const t::Schedule& s,
    const std::vector<std::int64_t>& ends,
    q::GdnVariant variant,
    const std::string& what,
    ConfigCheck* check = nullptr) {
    REQUIRE(s.from_state == 0);
    state(f).reset(0);
    const std::vector<std::int64_t>& state_at = d.golden().state_at();
    std::vector<std::int64_t> checked;
    const auto call = [&](t::StepContext& c) {
        gdn_call(c, variant, check, what);
        const std::int64_t end = c.first + c.rows;
        if (std::find(state_at.begin(), state_at.end(), end) != state_at.end()) {
            const t::Phase phase = c.step.mode == ttiom::dense::Mode::Decode ? t::Phase::Decode : t::Phase::Prefill;
            check_states(d, f, 0, end, phase, what + " variant " + name(variant));
            checked.push_back(end);
        }
    };
    const q::GdnFuse& fuse = f.recipe().gdn_fuse();
    (void)t::run_segments(d, s, stage_points(fuse), call, chunk_extra_points(fuse));
    CHECK(checked == ends);
}

const std::vector<std::int64_t> kEndsChunk = {96, 104};   // F1: the chunk ends at 96
const std::vector<std::int64_t> kEnds32 = {64, 96, 104};  // F2, F3

void golden_f2(q::GdnVariant variant, std::optional<std::string> gdn_fuse = std::nullopt) {
    t::Fixture& f = fixture(std::move(gdn_fuse));
    t::Driver d(f, "s1", kLayer);
    use_variant(d, variant);
    golden_s1(d, f, f2(), kEnds32, variant, "s1 F2 [" + f.recipe().gdn_fuse().str() + "]");
}

void golden_f1(q::GdnVariant variant, std::optional<std::string> gdn_fuse = std::nullopt) {
    t::Fixture& f = fixture(std::move(gdn_fuse));
    t::Driver d(f, "s1", kLayer);
    use_variant(d, variant);
    golden_s1(d, f, f1(), kEndsChunk, variant, "s1 F1 [" + f.recipe().gdn_fuse().str() + "]");
}

bool bitwise(std::span<const float> a, std::span<const float> b) {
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

// A step of Session 0's Score rows [64, 80), then `extra`: (Session, position, mode) rows.
struct StepRows {
    std::vector<std::int32_t> ids, sessions;
    std::vector<std::int64_t> positions;
    std::vector<ttiom::dense::Mode> modes;

    ttiom::dense::Step step() const {
        return {
            .mode = ttiom::dense::Mode::Decode,
            .tokens = ids,
            .start_pos = positions.front(),
            .logits = ttiom::dense::Logits::Last,
            .sessions = sessions,
            .positions = positions,
            .modes = modes};
    }
};

StepRows score_rows(const t::Golden& g) {
    StepRows r;
    for (std::int64_t p = 64; p < 80; ++p) {
        r.ids.push_back(g.tokens().at(static_cast<std::size_t>(p)));
        r.sessions.push_back(0);
        r.positions.push_back(p);
        r.modes.push_back(ttiom::dense::Mode::Score);
    }
    return r;
}

// A Prefill step of one Session's positions [first, first + n) at the chunk R; ids from the golden set, or 0 past it.
struct ChunkRows {
    std::vector<std::int32_t> ids, sessions;
    std::int64_t first;

    ChunkRows(const t::Golden& g, int session, std::int64_t first_, int n) :
        sessions(static_cast<std::size_t>(n), session), first(first_) {
        for (std::int64_t p = first; p < first + n; ++p) {
            ids.push_back(
                p < static_cast<std::int64_t>(g.tokens().size()) ? g.tokens()[static_cast<std::size_t>(p)] : 0);
        }
    }

    ttiom::dense::Step step() const {
        return {
            .mode = ttiom::dense::Mode::Prefill,
            .tokens = ids,
            .start_pos = first,
            .logits = ttiom::dense::Logits::Last,
            .sessions = sessions};
    }
};

// One chunk step: golden attn.x (zero padding) into the stage, then the stage.
std::map<std::string, t::Captured> run_chunk(
    t::Driver& d, const ChunkRows& rows, const std::vector<std::string>& capture = {}) {
    return d.run_step(rows.step(), t::kChunkR, capture, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });
}

}  // namespace

TEST_SUITE("stage") {
    TEST_CASE(
        "gdn: s1 layer 0 F2 variant A at default, qkv layout at \"\" and default, points, and states at 64, 96, 104") {
        {
            t::Fixture& f = fixture(std::string(""));
            CHECK(
                f.recipe().weights().plan("layers.0.linear_attn.in_proj_qkv.weight").layout.kind ==
                ttiom::dense::LayoutKind::BankOrder);
            CHECK(
                f.recipe().weights().plan("layers.0.linear_attn.in_proj_z.weight").layout.kind ==
                ttiom::dense::LayoutKind::BankOrder);
            CHECK(
                f.recipe().weights().plan("layers.0.linear_attn.out_proj.weight").layout.kind ==
                ttiom::dense::LayoutKind::WidthSharded);
        }
        {
            t::Fixture& f = fixture();
            CHECK(f.recipe().gdn_fuse().proj);
            CHECK(f.recipe().gdn_fuse().norm);
            CHECK(
                f.recipe().weights().plan("layers.0.linear_attn.in_proj_qkv.weight").layout.kind ==
                ttiom::dense::LayoutKind::WidthSharded);
            CHECK(
                f.recipe().weights().plan("layers.0.linear_attn.in_proj_z.weight").layout.kind ==
                ttiom::dense::LayoutKind::WidthSharded);
            CHECK(
                f.recipe().weights().plan("layers.0.linear_attn.out_proj.weight").layout.kind ==
                ttiom::dense::LayoutKind::BankOrder);
            golden_f2(q::GdnVariant::A);
        }
    }

    TEST_CASE("gdn: s1 layer 0 F1 variant A at default, all emitted points and both states at 96 and 104") {
        golden_f1(q::GdnVariant::A);
    }

    TEST_CASE("gdn: Exact part (gates) bitwise equal to \"\"; proj matches z/a/b bitwise and qkv within 1-ULP") {
        const auto run_setting = [&](const std::string& setting) {
            t::Fixture& f = fixture(setting);
            t::Driver d(f, "s1", kLayer);
            const t::Golden& g = d.golden();
            const StepRows rows = score_rows(g);
            restore(f, g, 0, 64);
            const std::vector<std::string> shared = {
                "gdn.qkv", "gdn.z", "gdn.a", "gdn.b", "gdn.core", "gdn.normed", "attn.y"};
            auto cap =
                d.run_step(rows.step(), t::kDecodeR, shared, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });
            return std::pair{std::move(cap), read_states(f, 0)};
        };
        const auto [ref_cap, ref_st] = run_setting("");
        // gates alone is Exact: bitwise equal at every shared point and both states.
        {
            const auto [got_cap, got_st] = run_setting("gates");
            for (const char* pt : {"gdn.qkv", "gdn.z", "gdn.a", "gdn.b", "gdn.core", "gdn.normed", "attn.y"}) {
                const Diff d = diff(got_cap.at(pt).values, ref_cap.at(pt).values);
                MESSAGE(
                    "gdn_fuse=gates vs \"\" " << std::string(pt) << ": differing=" << d.differing
                                              << " max_abs=" << d.max_abs);
                CHECK(d.differing == 0);
            }
            CHECK(diff(got_st.recurrent, ref_st.recurrent).differing == 0);
            CHECK(diff(got_st.conv, ref_st.conv).differing == 0);
        }
        // proj (and proj,gates): z, a, b bitwise equal to ""; qkv is Reordered vs "" (ds::Linear Exact).
        {
            const auto [proj_cap, proj_st] = run_setting("proj");
            const auto [pg_cap, pg_st] = run_setting("proj,gates");
            for (const char* pt : {"gdn.z", "gdn.a", "gdn.b"}) {
                CHECK(diff(proj_cap.at(pt).values, ref_cap.at(pt).values).differing == 0);
            }
            // gates on top of proj is Exact: proj,gates == proj bitwise everywhere.
            for (const char* pt : {"gdn.qkv", "gdn.z", "gdn.a", "gdn.b", "gdn.core", "gdn.normed", "attn.y"}) {
                CHECK(diff(pg_cap.at(pt).values, proj_cap.at(pt).values).differing == 0);
            }
            CHECK(diff(pg_st.recurrent, proj_st.recurrent).differing == 0);
            CHECK(diff(pg_st.conv, proj_st.conv).differing == 0);
            const ttiom::test::dense::Metrics qkv_m =
                ttiom::test::dense::compare(proj_cap.at("gdn.qkv").values, ref_cap.at("gdn.qkv").values);
            CHECK(qkv_m.nonfinite_equal);
            CHECK(qkv_m.rel_l2 < 1e-3);
        }
    }

    TEST_CASE("gdn: make_gdn refuses GdnVariant::B with proj before any allocation") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        q::Program& program = d.program(t::kDecodeR);
        REQUIRE(program.env().gdn_fuse.proj);
        std::unique_ptr<q::Stage> refused;
        const std::size_t bytes = ttiom::dense::detail::measure(device(), [&] {
            CHECK_THROWS_AS(refused = q::make_gdn(program.env(), q::GdnVariant::B), std::invalid_argument);
        });
        CHECK(bytes == 0);
    }

    TEST_CASE("gdn: two parts against one, a third set unchanged") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();

        // Run 1: A alone, Session 0's Score [64, 80) from state/64.
        const StepRows alone = score_rows(g);
        restore(f, g, 0, 64);
        const auto one = d.run_step(
            alone.step(), t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });
        const States a1 = read_states(f, 0);

        // Run 2: the same rows, then Session 1's decode row at 96 from state/96; set 2 seeded.
        StepRows both = score_rows(g);
        both.ids.push_back(g.tokens().at(96));
        both.sessions.push_back(1);
        both.positions.push_back(96);
        both.modes.push_back(ttiom::dense::Mode::Decode);
        restore(f, g, 0, 64);
        restore(f, g, 1, 96);
        const std::vector<float> r2 = random_values(kRecurrent, 21), c2 = random_values(kConv, 22);
        state(f).write(2, kLayer, r2, c2);
        const auto two =
            d.run_step(both.step(), t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });

        const t::Captured& y1 = one.at("attn.y");
        const t::Captured& y2 = two.at("attn.y");
        const auto w = static_cast<std::size_t>(y1.width);
        REQUIRE(y2.width == y1.width);
        CHECK(bitwise(std::span(y2.values).first(16 * w), y1.values));
        const States a2 = read_states(f, 0);
        CHECK(bitwise(a2.recurrent, a1.recurrent));
        CHECK(bitwise(a2.conv, a1.conv));
        const States s2 = read_states(f, 2);
        CHECK(bitwise(s2.recurrent, r2));
        CHECK(bitwise(s2.conv, c2));

        // B's row against golden, as a sanity check of its part.
        const ttiom::test::dense::Metrics m =
            ttiom::test::dense::compare(std::span(y2.values).subspan(16 * w, w), g.rows(kLayer, "attn.y", 96, 1).data);
        const std::optional<double> bound = t::point_bound(d.report(), t::Phase::Decode, kLayer, "attn.y");
        MESSAGE(t::report_line(
            "s1 L0 attn.y Session 1 decode 96 beside Session 0",
            m,
            ceiling(d.report(), t::Phase::Decode, "attn.y"),
            bound));
        REQUIRE(bound.has_value());
        CHECK(m.rel_l2 <= *bound);
    }

    TEST_CASE(
        "gdn: without a GdnState the stage allocates nothing and run throws, at R 32 and the chunk R; AUTO and "
        "mono refused") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        q::Program& program = d.program(t::kDecodeR);
        q::StageEnv chunk = program.env();
        chunk.R = t::kChunkR;
        q::SessionState& ss = f.recipe().session_state();
        std::unique_ptr<q::StatePart> saved = std::move(ss.gdn);
        for (q::StageEnv* env : {&program.env(), &chunk}) {
            CAPTURE(env->R);
            std::unique_ptr<q::Stage> stage;
            const std::size_t bytes = ttiom::dense::detail::measure(device(), [&] { stage = q::make_gdn(*env); });
            CHECK(bytes == 0);
            CHECK_THROWS_AS(stage->run(kLayer), std::logic_error);
        }
        ss.gdn = std::move(saved);

        // Never AUTO, never the mono program (it refuses flat q/k/v): refused before anything is allocated.
        namespace tr = ttnn::transformer;
        std::unique_ptr<q::Stage> refused;
        const std::size_t bytes = ttiom::dense::detail::measure(device(), [&] {
            CHECK_THROWS_AS(
                refused = q::make_gdn(chunk, q::GdnVariant::A, {.wy_inverse = tr::ChunkGdnWyInverse::AUTO}),
                std::invalid_argument);
            CHECK_THROWS_AS(
                refused = q::make_gdn(chunk, q::GdnVariant::A, {.config = tr::ChunkGdnMonoProgramConfig{}}),
                std::invalid_argument);
        });
        CHECK(bytes == 0);
    }

    TEST_CASE("gdn: chunk padding rows change nothing; sets not in the call unchanged") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        // Session 1's Chunk [64, 90) from state/64: a non-zero set, a partial tile, a non-zero history.
        constexpr int kSession = 1, kRows = 26;
        const ChunkRows rows(g, kSession, 64, kRows);
        const std::vector<float> r0 = random_values(kRecurrent, 31), c0 = random_values(kConv, 32);
        const std::vector<float> r2 = random_values(kRecurrent, 33), c2 = random_values(kConv, 34);
        const auto prepare = [&] {
            restore(f, g, kSession, 64);
            state(f).write(0, kLayer, r0, c0);
            state(f).write(2, kLayer, r2, c2);
        };

        prepare();
        const auto zero = run_chunk(d, rows, {"attn.y"});
        const States s1 = read_states(f, kSession);

        // The same valid rows with finite non-zero padding rows (±2), written by the case.
        prepare();
        const auto noisy = d.run_step(rows.step(), t::kChunkR, {"attn.y"}, [&](t::StepContext& c) {
            t::HostTensor<float> x = c.golden("attn.x");
            const auto w = static_cast<std::size_t>(x.row_size());
            const std::vector<float> pad = random_values((t::kChunkR - kRows) * w, 35);
            x.data.insert(x.data.end(), pad.begin(), pad.end());
            x.shape[0] = t::kChunkR;
            c.write(c.program.buffers().attn_x, x);
            c.program.slots().gdn->run(kLayer);
            c.point("attn.y", c.program.buffers().attn_y);
        });
        const States s1n = read_states(f, kSession);
        CHECK(bitwise(noisy.at("attn.y").values, zero.at("attn.y").values));
        CHECK(bitwise(s1n.recurrent, s1.recurrent));
        CHECK(bitwise(s1n.conv, s1.conv));
        for (const auto& [set, r, c] : {std::tuple{0, &r0, &c0}, std::tuple{2, &r2, &c2}}) {
            CAPTURE(set);
            const States other = read_states(f, set);
            CHECK(bitwise(other.recurrent, *r));
            CHECK(bitwise(other.conv, *c));
        }

        // Set 1's addressing: attn.y against golden [64, 90).
        const ttiom::test::dense::Metrics m =
            ttiom::test::dense::compare(zero.at("attn.y").values, g.rows(kLayer, "attn.y", 64, kRows).data);
        const std::optional<double> bound = t::point_bound(d.report(), t::Phase::Prefill, kLayer, "attn.y");
        MESSAGE(t::report_line(
            "s1 L0 attn.y Session 1 Chunk [64, 90)", m, ceiling(d.report(), t::Phase::Prefill, "attn.y"), bound));
        REQUIRE(bound.has_value());
        CHECK(m.rel_l2 <= *bound);
    }

    TEST_CASE("gdn: chunk handover, Chunk [0, 94) then [94, 96) gives the history of Chunk [0, 96)") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        state(f).reset(0);
        run_chunk(d, ChunkRows(g, 0, 0, 96));
        const States whole = read_states(f, 0);
        state(f).reset(0);
        run_chunk(d, ChunkRows(g, 0, 0, 94));
        run_chunk(d, ChunkRows(g, 0, 94, 2));
        const States split = read_states(f, 0);
        CHECK(std::any_of(whole.conv.begin(), whole.conv.end(), [](float v) { return v != 0.0f; }));
        CHECK(bitwise(split.conv, whole.conv));
    }

    TEST_CASE("gdn: Variant A 64-row handover window is bit-exact across tile boundaries and R=2048; B non-regressed") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();

        // Check exact conv handover for n in {1, 2, 3, 4, 31, 32, 33, 34, 64} from a seeded non-zero history.
        const std::vector<float> seed_rec(kRecurrent, 0.0f);
        const std::vector<float> seed_conv = random_values(kConv, 77);
        for (const int n : {1, 2, 3, 4, 31, 32, 33, 34, 64}) {
            CAPTURE(n);
            state(f).write(0, kLayer, seed_rec, seed_conv);
            const auto cap = run_chunk(d, ChunkRows(g, 0, 0, n), {"gdn.qkv"});
            const States got = read_states(f, 0);
            const auto& qkv = cap.at("gdn.qkv").values;
            REQUIRE(qkv.size() == static_cast<std::size_t>(n) * kChannels);
            // Expected conv history: last 3 rows of [seed_conv(0..2) || qkv(0..n-1)].
            std::vector<float> want_conv(kConv);
            for (int j = 0; j < 3; ++j) {
                const int logical = n + j;  // in [history(0..2) || qkv(0..n-1)]
                const float* src = logical < 3 ? seed_conv.data() + static_cast<std::size_t>(logical) * kChannels
                                               : qkv.data() + static_cast<std::size_t>(logical - 3) * kChannels;
                std::memcpy(want_conv.data() + static_cast<std::size_t>(j) * kChannels, src, kChannels * sizeof(float));
            }
            CHECK(bitwise(got.conv, want_conv));
        }

        // Multi-chunk handover across tile-boundary straddles: [0,33) + [33,65) + [65,96) matches [0,96) bitwise
        // for conv outputs (q, k, v) and final conv history.
        state(f).reset(0);
        const auto whole_cap = run_chunk(d, ChunkRows(g, 0, 0, 96), {"gdn.q", "gdn.k", "gdn.v"});
        const States whole = read_states(f, 0);
        state(f).reset(0);
        const auto p1 = run_chunk(d, ChunkRows(g, 0, 0, 33), {"gdn.q", "gdn.k", "gdn.v"});
        const auto p2 = run_chunk(d, ChunkRows(g, 0, 33, 32), {"gdn.q", "gdn.k", "gdn.v"});
        const auto p3 = run_chunk(d, ChunkRows(g, 0, 65, 31), {"gdn.q", "gdn.k", "gdn.v"});
        const States split = read_states(f, 0);
        CHECK(bitwise(split.conv, whole.conv));
        for (const char* pt : {"gdn.q", "gdn.k", "gdn.v"}) {
            CAPTURE(pt);
            const auto& w = whole_cap.at(pt).values;
            std::vector<float> cat;
            cat.reserve(w.size());
            for (const auto* part : {&p1, &p2, &p3}) {
                const auto& v = part->at(pt).values;
                cat.insert(cat.end(), v.begin(), v.end());
            }
            CHECK(bitwise(cat, w));
        }

        // Full R = 2048 handover: n = 2048 reads window starting at tile 62 (rows 1984..2047).
        {
            state(f).write(0, kLayer, seed_rec, seed_conv);
            t::HostTensor<float> x2k;
            x2k.shape = {kLongR, 2048};
            x2k.data = random_values(std::size_t{kLongR} * 2048, 88);
            const auto cap = d.run_step(ChunkRows(g, 0, 0, kLongR).step(), kLongR, {"gdn.qkv"}, [&](t::StepContext& c) {
                c.write(c.program.buffers().attn_x, x2k);
                c.program.slots().gdn->run(kLayer);
            });
            const States got = read_states(f, 0);
            const auto& qkv = cap.at("gdn.qkv").values;
            REQUIRE(qkv.size() == static_cast<std::size_t>(kLongR) * kChannels);
            std::vector<float> want_conv(kConv);
            std::memcpy(
                want_conv.data(), qkv.data() + static_cast<std::size_t>(kLongR - 3) * kChannels, kConv * sizeof(float));
            CHECK(bitwise(got.conv, want_conv));
        }

        // GdnVariant::B chunk non-regression (uses gdn.history_out, coexists with Variant A's gdn.history_out_win).
        {
            t::Fixture& fb = t::Fixture::get(
                {.layers = {kLayer},
                 .precision = std::nullopt,
                 .top = false,
                 .sessions = 1,
                 .gdn_fuse = std::string(""),
                 .dense_stream = false});
            t::Driver db(fb, "s1", kLayer);
            q::Program& prog_b = db.program(t::kChunkR);
            q::testing::set_slot(prog_b, "gdn", q::make_gdn(prog_b.env(), q::GdnVariant::B));
            state(fb).write(0, kLayer, seed_rec, seed_conv);
            const auto cap_b =
                db.run_step(ChunkRows(g, 0, 0, 96).step(), t::kChunkR, {"gdn.qkv"}, [&](t::StepContext& c) {
                    gdn_call(c, q::GdnVariant::B);
                });
            const States got_b = read_states(fb, 0);
            const auto& qkv_b = cap_b.at("gdn.qkv").values;
            REQUIRE(qkv_b.size() == std::size_t{96} * kChannels);
            std::vector<float> want_b(kConv);
            std::memcpy(want_b.data(), qkv_b.data() + static_cast<std::size_t>(93) * kChannels, kConv * sizeof(float));
            CHECK(bitwise(got_b.conv, want_b));
        }
    }

    TEST_CASE("gdn: the same chunk twice is bitwise equal; other n and sets add no program") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        q::Program& program = d.program(t::kChunkR);
        ttiom::dense::ShapeEnv& env = d.env(t::kChunkR);
        // Points off, as in a normal run (gdn.core's permute runs only with points).
        const auto quiet = [&](const ChunkRows& rows, bool write_x) {
            d.run_step(rows.step(), t::kChunkR, {}, [&](t::StepContext& c) {
                if (write_x) {
                    c.write(program.buffers().attn_x, "attn.x");
                }
                ttiom::dense::PointSink* sink = env.points;
                env.points = nullptr;
                program.slots().gdn->run(kLayer);
                env.points = sink;
            });
        };
        const ChunkRows rows(g, 0, 64, 32);
        std::vector<float> y[2];
        States s[2];
        for (int i = 0; i < 2; ++i) {
            restore(f, g, 0, 64);
            quiet(rows, true);
            finish();
            y[i] = t::read_floats(program.buffers().attn_y);
            s[i] = read_states(f, 0);
        }
        CHECK(bitwise(y[1], y[0]));
        CHECK(bitwise(s[1].recurrent, s[0].recurrent));
        CHECK(bitwise(s[1].conv, s[0].conv));

        // attn_x keeps the warm-up's rows; the values do not matter here.
        const std::size_t entries = device().get_program_cache().num_entries();
        for (const int set : {0, 1}) {
            for (const int n : {2, 64, t::kChunkR}) {
                CAPTURE(set);
                CAPTURE(n);
                quiet(ChunkRows(g, set, 0, n), false);
                CHECK(device().get_program_cache().num_entries() == entries);
            }
        }
    }

    TEST_CASE("gdn: a and b of the merged a ‖ b matmul at R 32 equal the two Pack-weight matmuls bitwise") {
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        const StepRows rows = score_rows(d.golden());
        q::Program& program = d.program(t::kDecodeR);
        std::vector<float> want_a, want_b;
        const auto got = d.run_step(rows.step(), t::kDecodeR, {"gdn.a", "gdn.b"}, [&](t::StepContext& c) {
            c.write(program.buffers().attn_x, "attn.x");
            mirror_attn_x_l1(program.buffers());
            restore(f, d.golden(), 0, 64);
            program.slots().gdn->run(kLayer);
            // The separate calls on the same attn_x, as main makes them: the merge changes no bit.
            const auto separate = [&](const char* name) {
                const ttnn::Tensor out = ttnn::matmul(
                    program.buffers().attn_x,
                    f.recipe().weights().at(kLayer, std::string("linear_attn.") + name),
                    false,
                    false,
                    std::nullopt,
                    ttnn::DataType::FLOAT32,
                    std::nullopt,
                    std::nullopt,
                    ttiom::dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4));
                std::vector<float> v = t::read_floats(out);
                v.resize(rows.ids.size() * 32);  // the step's valid rows
                return v;
            };
            want_a = separate("in_proj_a.weight");
            want_b = separate("in_proj_b.weight");
        });
        CHECK(bitwise(got.at("gdn.a").values, want_a));
        CHECK(bitwise(got.at("gdn.b").values, want_b));
    }

    TEST_CASE("gdn: Verify Window + commit + next step equals sequential decode bitwise") {
        t::Fixture& f = t::Fixture::get(
            {.layers = {kLayer}, .precision = std::nullopt, .top = false, .sessions = 2, .verify_rows = 4});
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        q::GdnState& st = state(f);

        // Sequential reference on Session 0: 1-row Decode steps at positions 64, 65, 66, 67.
        st.reset(0);
        restore(f, g, st.live_set(0), 64);
        std::vector<std::vector<float>> ref_y(4);
        std::vector<States> ref_s(4);
        for (int i = 0; i < 4; ++i) {
            const std::int64_t p = 64 + i;
            const std::vector<std::int32_t> id{g.tokens().at(static_cast<std::size_t>(p))};
            const ttiom::dense::Step dec{
                .mode = ttiom::dense::Mode::Decode, .tokens = id, .start_pos = p, .logits = ttiom::dense::Logits::Last};
            const auto cap =
                d.run_step(dec, t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });
            ref_y[static_cast<std::size_t>(i)] = cap.at("attn.y").values;
            ref_s[static_cast<std::size_t>(i)] = read_states(f, st.live_set(0));
        }

        // Verify Window 1: 4 rows [64..67], commit 2 (live_set -> slot 1).
        st.reset(0);
        restore(f, g, st.live_set(0), 64);
        auto make_verify = [&](std::int64_t p0) {
            StepRows r;
            for (int i = 0; i < 4; ++i) {
                const std::int64_t p = p0 + i;
                r.ids.push_back(g.tokens().at(static_cast<std::size_t>(p)));
                r.sessions.push_back(0);
                r.positions.push_back(p);
                r.modes.push_back(ttiom::dense::Mode::Verify);
            }
            return r;
        };
        {
            const StepRows w1 = make_verify(64);
            ttiom::dense::Step s1 = w1.step();
            s1.mode = ttiom::dense::Mode::Verify;
            const auto cap =
                d.run_step(s1, t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });
            st.commit_verify(0, 2);
            CHECK(st.live_set(0) == 1);
            const auto w = static_cast<std::size_t>(cap.at("attn.y").width);
            const auto& y = cap.at("attn.y").values;
            CHECK(bitwise(std::vector<float>(y.begin(), y.begin() + w), ref_y[0]));
            CHECK(bitwise(std::vector<float>(y.begin() + w, y.begin() + (2 * w)), ref_y[1]));
            const States got_s = read_states(f, st.live_set(0));
            CHECK(bitwise(got_s.recurrent, ref_s[1].recurrent));
            CHECK(bitwise(got_s.conv, ref_s[1].conv));
        }

        // Verify Window 2: 4 rows [66..69] reading live_set 1 in place, commit 1 (live_set -> slot 0).
        {
            const StepRows w2 = make_verify(66);
            ttiom::dense::Step s2 = w2.step();
            s2.mode = ttiom::dense::Mode::Verify;
            const auto cap =
                d.run_step(s2, t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });
            st.commit_verify(0, 1);
            CHECK(st.live_set(0) == 0);
            const auto w = static_cast<std::size_t>(cap.at("attn.y").width);
            const auto& y = cap.at("attn.y").values;
            CHECK(bitwise(std::vector<float>(y.begin(), y.begin() + w), ref_y[2]));
            const States got_s = read_states(f, st.live_set(0));
            CHECK(bitwise(got_s.recurrent, ref_s[2].recurrent));
            CHECK(bitwise(got_s.conv, ref_s[2].conv));
        }

        // Follow-up Decode at 67 reads live_set 0 and matches sequential 67 bitwise.
        {
            const std::vector<std::int32_t> id{g.tokens().at(67)};
            const ttiom::dense::Step dec{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = id,
                .start_pos = 67,
                .logits = ttiom::dense::Logits::Last};
            const auto cap =
                d.run_step(dec, t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });
            CHECK(bitwise(cap.at("attn.y").values, ref_y[3]));
            const States got_s = read_states(f, st.live_set(0));
            CHECK(bitwise(got_s.recurrent, ref_s[3].recurrent));
            CHECK(bitwise(got_s.conv, ref_s[3].conv));
        }
    }

    TEST_CASE("gdn: replay equals eager bitwise, no allocation") {
        namespace trace = ttnn::operations::trace;
        t::Fixture& f = fixture();
        t::Driver d(f, "s1", kLayer);
        const t::Golden& g = d.golden();
        const StepRows rows = score_rows(g);
        q::Program& program = d.program(t::kDecodeR);
        ttiom::dense::ShapeEnv& env = d.env(t::kDecodeR);
        d.run_step(rows.step(), t::kDecodeR, {}, [&](t::StepContext& c) {
            c.write(program.buffers().attn_x, "attn.x");
            mirror_attn_x_l1(program.buffers());
            ttiom::dense::PointSink* sink = env.points;
            env.points = nullptr;
            const auto run = [&] { program.slots().gdn->run(kLayer); };
            restore(f, g, 0, 64);
            run();  // warm-up: compiles the programs
            ttiom::test::dense::expect_no_allocation(device(), run);
            const ttiom::test::dense::GraphPeak eager = ttiom::test::dense::graph_peak(device(), run);
            MESSAGE(
                "eager run: " << eager.buffer_allocations << " buffer allocations, L1 peak " << eager.l1_peak_bytes
                              << " B, DRAM peak " << eager.dram_peak_bytes << " B");
            // The gated norm's bf16 output, and per DRAM-sharded matmul (in_proj_z, out_proj: ds::Linear) x's L1
            // shard and the L1 output, all freed within the run.
            CHECK(eager.buffer_allocations <= 5);

            restore(f, g, 0, 64);
            run();
            finish();
            const std::vector<float> y = t::read_floats(program.buffers().attn_y);
            const States s = read_states(f, 0);

            restore(f, g, 0, 64);
            const ttnn::MeshTraceId id = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
            run();
            trace::end_trace_capture(&device(), id, ttnn::QueueId(0));
            restore(f, g, 0, 64);  // in case the capture ran the ops
            const ttiom::test::dense::GraphPeak replay = ttiom::test::dense::graph_peak(
                device(), [&] { trace::execute_trace(&device(), id, ttnn::QueueId(0), false); });
            CHECK(replay.buffer_allocations == 0);
            finish();
            CHECK(bitwise(t::read_floats(program.buffers().attn_y), y));
            const States r = read_states(f, 0);
            CHECK(bitwise(r.recurrent, s.recurrent));
            CHECK(bitwise(r.conv, s.conv));
            trace::release_trace(&device(), id);
            env.points = sink;
        });
    }

    TEST_CASE("WeightMatmul: mixed layer plans, partial loads, Q8Code and unsupported shape guards") {
        // Synthetic 3-layer mixed plan for self_attn.o_proj.weight [4096, 2048] FP32->FP32:
        //   layer 0 (first_loaded): Interleaved
        //   layer 1:                WidthSharded (ds::Linear)
        //   layer 2:                BankOrder (BankLocalNMajor via dense_stream)
        // Verifies mixed per-layer dispatch, partial loads, and that unsupported/Q8 BankOrder weights never reach
        // ordinary matmul or ds::Linear.
        constexpr std::uint32_t K = 4096;
        constexpr std::uint32_t N = 2048;
        constexpr std::uint32_t banks = 8;
        const ttiom::GgufSet& dummy_set = fixture().gguf();

        // Deterministic BF16 weight values [N, K] row-major (same logical matrix across all 3 layers).
        std::vector<std::byte> raw_bf16(std::size_t{K} * N * 2U);
        for (std::uint32_t n = 0; n < N; ++n) {
            for (std::uint32_t k = 0; k < K; ++k) {
                const float v = static_cast<float>((static_cast<int>((n * 7U + k * 3U) % 17U) - 8)) * 0.03125f;
                const bfloat16 b(v);
                const std::uint16_t bits = std::bit_cast<std::uint16_t>(b);
                std::memcpy(raw_bf16.data() + ((std::size_t{n} * K + k) * 2U), &bits, 2U);
            }
        }

        const auto dev_info = ttiom::ops::dense_stream_device_info(device());
        const auto o_site = q::mixer_dense_stream_site("self_attn.o_proj.weight", false, true, true);
        REQUIRE(o_site.has_value());
        const auto choice = q::select_dense_stream_choice(
            dev_info,
            K,
            N,
            ttiom::ops::WeightFormat::Bf16,
            ttnn::DataType::FLOAT32,
            ttnn::DataType::FLOAT32,
            tt::tt_metal::MathFidelity::HiFi4,
            *o_site,
            1U,
            q::DenseStreamRowRegime::Decode,
            false);
        REQUIRE(choice.has_value());

        const auto make_spec = [&](int layer, ttiom::dense::LayoutKind kind, std::uint32_t k_dim, std::uint32_t n_dim) {
            const std::string name = "layers." + std::to_string(layer) + ".self_attn.o_proj.weight";
            ttiom::dense::MatrixRequest req;
            req.internal_name = name;
            req.family = "qsa_o";
            req.rows = k_dim;
            req.cols = n_dim;
            req.stage_dtype = ttnn::DataType::BFLOAT16;
            req.layout = kind;
            req.stream_eligible = true;
            ttiom::dense::MatrixConstraints c;
            c.dram_banks = banks;
            c.dram_cores = 110;
            if (kind == ttiom::dense::LayoutKind::WidthSharded) {
                c.readers = 2;
                c.chunks = 1;
                c.out = ttnn::DataType::FLOAT32;
            }
            ttiom::dense::MatrixPlan mp = ttiom::dense::resolve_matrix_plan(req, ttiom::dense::DensePolicy{}, c);
            ttiom::dense::GgufTensorSpec s;
            s.internal_name = name;
            s.layer = layer;
            s.rows = k_dim;
            s.cols = n_dim;
            s.dtype = ttnn::DataType::BFLOAT16;
            s.plan = std::move(mp);
            if (kind == ttiom::dense::LayoutKind::BankOrder) {
                const std::uint32_t kt = k_dim / 32U;
                const std::uint32_t nt = n_dim / 32U;
                const std::uint32_t nt_per_bank = (nt + banks - 1U) / banks;
                const std::size_t packed = std::size_t{kt} * banks * nt_per_bank * ttiom::dense::kBf16TileBytes;
                s.produce_pages =
                    [&raw_bf16, k_dim, n_dim, kt, nt, packed](
                        const ttiom::GgufSet&, std::uint32_t, std::uint32_t, std::vector<std::byte>& out) {
                        ttiom::dense::tilize_kn_bf16(
                            std::span<const std::byte>(raw_bf16.data(), std::size_t{k_dim} * n_dim * 2U),
                            k_dim,
                            n_dim,
                            n_dim,
                            out);
                        out.resize(packed, std::byte{0});
                        ttiom::ops::pack_bank_local_nmajor_inplace(out, ttiom::dense::kBf16TileBytes, kt, nt, 8U);
                    };
                s.device_spec = [k_dim, n_dim, cfg = choice->config](ttnn::MeshDevice& dev) {
                    const auto info = ttiom::ops::dense_stream_device_info(dev);
                    ttiom::ops::DenseStreamConfig c_use = cfg;
                    if (k_dim != K || n_dim != N) {
                        c_use = ttiom::ops::DenseStreamConfig{};
                        c_use.layout = ttiom::ops::DenseStreamLayout::BankLocalNMajor;
                    }
                    const auto ds_plan = ttiom::ops::plan_dense_stream(
                        k_dim,
                        n_dim,
                        info,
                        c_use,
                        ttnn::DataType::FLOAT32,
                        ttnn::DataType::BFLOAT16,
                        ttnn::DataType::FLOAT32,
                        1U);
                    return tt::tt_metal::TensorSpec(
                        ttnn::Shape({ds_plan.nt_per_bank * 32U, ds_plan.banks * ds_plan.k}),
                        tt::tt_metal::TensorLayout(
                            ttnn::DataType::BFLOAT16,
                            tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                            ttiom::ops::weight_memory_config(ds_plan, dev)));
                };
            } else {
                s.produce_pages = [&raw_bf16, k_dim, n_dim](
                                      const ttiom::GgufSet&,
                                      std::uint32_t first_col,
                                      std::uint32_t padded_cols,
                                      std::vector<std::byte>& out) {
                    const std::size_t row_bytes = std::size_t{k_dim} * 2U;
                    const std::uint32_t valid_n = std::min(n_dim - first_col, padded_cols);
                    ttiom::dense::tilize_kn_bf16(
                        std::span<const std::byte>(
                            raw_bf16.data() + std::size_t{first_col} * row_bytes, std::size_t{valid_n} * row_bytes),
                        k_dim,
                        valid_n,
                        padded_cols,
                        out);
                };
            }
            return s;
        };

        // 1a. Mixed plan (L0 WidthSharded = first_loaded, L1 BankOrder) in one dense::Weights.
        ttiom::dense::GgufUploadPlan ws_bank_plan;
        ws_bank_plan.tensors.push_back(make_spec(0, ttiom::dense::LayoutKind::WidthSharded, K, N));
        ws_bank_plan.tensors.push_back(make_spec(1, ttiom::dense::LayoutKind::BankOrder, K, N));

        const auto table = q::dram_sharded_table(ttnn::DataType::BFLOAT16);
        const ttiom::dense::Weights weights(device(), dummy_set, table, ws_bank_plan, std::vector<int>{0, 1}, false);

        q::Qwen4Args args;
        args.num_hidden_layers = 2;
        args.layer_types = {"full_attention", "full_attention"};
        q::RecipeOptions ropts;
        ropts.layers = std::vector<int>{0, 1};
        ropts.top = false;
        q::Precision prec{true, true, true, true};
        q::Buffers bufs(device(), 32);
        q::StepTables tables(device(), 1);
        const ttiom::dense::Config dense_cfg;
        ttiom::dense::ShapeEnv shape_env{.device = device(), .R = 32, .config = dense_cfg};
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

        // first_loaded is layer 0 (WidthSharded), yet WeightMatmul binds both WidthSharded and BankOrder.
        const q::WeightMatmul mm(
            env,
            "self_attn.o_proj.weight",
            env.first_loaded("self_attn.o_proj.weight"),
            tt::tt_metal::MathFidelity::HiFi4,
            ttnn::DataType::FLOAT32,
            ttnn::DataType::FLOAT32);
        CHECK(mm.binding_count() == 2U);
        CHECK(mm.layout_for(0) == ttiom::dense::LayoutKind::WidthSharded);
        CHECK(mm.layout_for(1) == ttiom::dense::LayoutKind::BankOrder);

        std::vector<float> x_vals(std::size_t{32} * K);
        for (std::size_t i = 0; i < x_vals.size(); ++i) {
            x_vals[i] = static_cast<float>((static_cast<int>(i % 19U) - 9)) * 0.0625f;
        }
        const ttnn::Tensor x =
            ttnn::Tensor::from_vector(x_vals, q::spec(ttnn::Shape({1, 1, 32, K}), ttnn::DataType::FLOAT32), &device());
        const ttnn::Tensor out0 = q::scratch(env, static_cast<int>(N), ttnn::DataType::FLOAT32);
        const ttnn::Tensor out1 = q::scratch(env, static_cast<int>(N), ttnn::DataType::FLOAT32);
        for (const int live_rows : {0, 1, 4, 16, 32}) {
            CAPTURE(live_rows);
            shape_env.rows = live_rows;
            mm.run(0, x, weights.at(0, "self_attn.o_proj.weight"), out0);
            mm.run(1, x, weights.at(1, "self_attn.o_proj.weight"), out1);
            finish();
            const std::vector<float> v0 = t::read_floats(out0);
            const std::vector<float> v1 = t::read_floats(out1);
            const std::size_t check_rows = live_rows == 0 ? 32U : static_cast<std::size_t>(live_rows);
            CHECK(bitwise(
                std::span<const float>(v1.data(), check_rows * N), std::span<const float>(v0.data(), check_rows * N)));
        }

        // 1b. Mixed plan (L0 Interleaved = first_loaded, L1 BankOrder) with runtime guard against sharded bytes.
        ttiom::dense::GgufUploadPlan inter_bank_plan;
        inter_bank_plan.tensors.push_back(make_spec(0, ttiom::dense::LayoutKind::Interleaved, K, N));
        inter_bank_plan.tensors.push_back(make_spec(1, ttiom::dense::LayoutKind::BankOrder, K, N));
        const ttiom::dense::Weights inter_weights(
            device(),
            dummy_set,
            std::span<const ttiom::dense::ds::Entry>{},
            inter_bank_plan,
            std::vector<int>{0, 1},
            false);
        q::StageEnv inter_env{
            .device = device(),
            .args = args,
            .weights = inter_weights,
            .options = ropts,
            .buffers = bufs,
            .tables = tables,
            .R = 32,
            .precision = prec,
            .shape = shape_env,
            .state = state};
        const q::WeightMatmul inter_mm(
            inter_env,
            "self_attn.o_proj.weight",
            inter_env.first_loaded("self_attn.o_proj.weight"),
            tt::tt_metal::MathFidelity::HiFi4,
            ttnn::DataType::FLOAT32,
            ttnn::DataType::FLOAT32);
        CHECK(inter_mm.binding_count() == 2U);
        CHECK(inter_mm.layout_for(0) == ttiom::dense::LayoutKind::Interleaved);
        CHECK(inter_mm.layout_for(1) == ttiom::dense::LayoutKind::BankOrder);
        // Runtime guard: passing a BankOrder/sharded weight to an Interleaved layer throws std::invalid_argument.
        CHECK_THROWS_AS(
            inter_mm.run(0, x, inter_weights.at(1, "self_attn.o_proj.weight"), out1), std::invalid_argument);

        // 2. Partial load: only layer 1 (BankOrder) loaded.
        const ttiom::dense::Weights partial_weights(
            device(), dummy_set, table, ws_bank_plan, std::vector<int>{1}, false);
        q::RecipeOptions partial_ropts = ropts;
        partial_ropts.layers = std::vector<int>{1};
        q::StageEnv partial_env{
            .device = device(),
            .args = args,
            .weights = partial_weights,
            .options = partial_ropts,
            .buffers = bufs,
            .tables = tables,
            .R = 32,
            .precision = prec,
            .shape = shape_env,
            .state = state};
        const q::WeightMatmul partial_mm(
            partial_env,
            "self_attn.o_proj.weight",
            partial_env.first_loaded("self_attn.o_proj.weight"),
            tt::tt_metal::MathFidelity::HiFi4,
            ttnn::DataType::FLOAT32,
            ttnn::DataType::FLOAT32);
        CHECK(partial_mm.binding_count() == 1U);
        CHECK(partial_mm.layout_for(1) == ttiom::dense::LayoutKind::BankOrder);

        // 3. Unsupported BankOrder shape [256, 256]: WeightMatmul rejects rather than calling ttnn::matmul.
        ttiom::dense::GgufUploadPlan bad_shape_plan;
        bad_shape_plan.tensors.push_back(make_spec(0, ttiom::dense::LayoutKind::BankOrder, 256U, 256U));
        const ttiom::dense::Weights bad_weights(device(), dummy_set, table, bad_shape_plan, std::vector<int>{0}, false);
        q::RecipeOptions bad_ropts = ropts;
        bad_ropts.layers = std::vector<int>{0};
        q::StageEnv bad_env{
            .device = device(),
            .args = args,
            .weights = bad_weights,
            .options = bad_ropts,
            .buffers = bufs,
            .tables = tables,
            .R = 32,
            .precision = prec,
            .shape = shape_env,
            .state = state};
        CHECK_THROWS_AS(
            (void)q::WeightMatmul(
                bad_env,
                "self_attn.o_proj.weight",
                bad_env.first_loaded("self_attn.o_proj.weight"),
                tt::tt_metal::MathFidelity::HiFi4,
                ttnn::DataType::FLOAT32,
                ttnn::DataType::FLOAT32),
            std::invalid_argument);
    }

    TEST_CASE("WeightMatmul: Q8Code dispatch, mixed layers, live rows 1-4/16/32, Chunk Step and guards") {
        const ttiom::GgufSet& dummy_set = fixture().gguf();

        constexpr std::uint32_t K = 512U;
        constexpr std::uint32_t N = 512U;
        constexpr std::uint32_t banks = 8U;

        const auto make_q8_raw = [&](std::uint32_t seed, float scale_mult) {
            const std::uint32_t kt = K / 32U;
            std::vector<std::byte> raw(std::size_t{N} * kt * ttiom::ops::kQ8BlockBytes, std::byte{0});
            for (std::uint32_t n = 0; n < N; ++n) {
                for (std::uint32_t b = 0; b < kt; ++b) {
                    const std::size_t idx = std::size_t{n} * kt + b;
                    std::byte* blk = raw.data() + idx * ttiom::ops::kQ8BlockBytes;
                    const float d_val = scale_mult * (0.015625f + static_cast<float>((idx + seed) % 13U) * 0.0078125f);
                    const std::uint16_t d_bits = ttiom::ops::q8_narrow_binary16_rne(d_val);
                    blk[0] = static_cast<std::byte>(d_bits & 0xFFU);
                    blk[1] = static_cast<std::byte>((d_bits >> 8U) & 0xFFU);
                    for (std::uint32_t i = 0; i < 32U; ++i) {
                        const int q = static_cast<int>((idx * 17U + i * 5U + seed * 11U) % 255U) - 127;
                        blk[2U + i] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
                    }
                }
            }
            return raw;
        };

        const std::vector<std::byte> raw_l0 = make_q8_raw(1U, 1.0f);
        const std::vector<std::byte> raw_l1 = make_q8_raw(7U, 2.25f);

        const auto make_q8_spec = [&](int layer, const std::vector<std::byte>& raw) {
            const std::string name = "layers." + std::to_string(layer) + ".linear_attn.out_proj.weight";
            ttiom::dense::MatrixRequest req;
            req.internal_name = name;
            req.family = "gdn_out";
            req.rows = K;
            req.cols = N;
            req.stage_dtype = ttnn::DataType::BFLOAT16;
            req.layout = ttiom::dense::LayoutKind::WidthSharded;
            req.stream_eligible = true;
            req.sources = {{.type = ttiom::gguf::Type::Q8_0, .dims = {K, N}}};
            const ttiom::dense::DensePolicy q8_pol =
                ttiom::dense::parse_dense_policy(false, false, false, true, "", "");
            ttiom::dense::MatrixConstraints c;
            c.dram_banks = banks;
            c.dram_cores = 110;
            c.readers = 2;
            c.chunks = 1;
            ttiom::dense::MatrixPlan mp = ttiom::dense::resolve_matrix_plan(req, q8_pol, c);
            REQUIRE(mp.logical == ttiom::dense::LogicalFormat::Q8Code);

            ttiom::dense::GgufTensorSpec s;
            s.internal_name = name;
            s.layer = layer;
            s.rows = K;
            s.cols = N;
            s.dtype = ttnn::DataType::BFLOAT8_B;
            s.plan = mp;
            ttiom::dense::Q8PageSpec q8s;
            q8s.produce = [&raw, K, N, banks](
                              const ttiom::GgufSet&,
                              std::uint32_t,
                              std::uint32_t,
                              std::vector<std::byte>& code,
                              std::vector<std::byte>& scale) -> std::optional<ttiom::ops::Q8CodeError> {
                const auto geom = ttiom::ops::q8_code_geometry(K, N, banks);
                code.assign(geom.padded_code_bytes, std::byte{0});
                scale.assign(geom.padded_scale_bytes, std::byte{0});
                return ttiom::ops::pack_q8_0_bank_local(raw, K, N, banks, code, scale);
            };
            q8s.code_device_spec = [K, N](ttnn::MeshDevice& dev) {
                const auto info = ttiom::ops::dense_stream_device_info(dev);
                const auto plan = ttiom::ops::plan_q8_code_matmul(K, N, info);
                return tt::tt_metal::TensorSpec(
                    ttnn::Shape({1U, 1U, plan.geometry.nt_per_bank * 32U, plan.geometry.banks * plan.geometry.k}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::BFLOAT8_B,
                        tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                        ttiom::ops::q8_code_weight_memory_config(plan, dev)));
            };
            q8s.scale_device_spec = [K, N](ttnn::MeshDevice& dev) {
                const auto info = ttiom::ops::dense_stream_device_info(dev);
                const auto plan = ttiom::ops::plan_q8_code_matmul(K, N, info);
                return tt::tt_metal::TensorSpec(
                    ttnn::Shape({1U, 1U, plan.geometry.nt_per_bank, plan.geometry.banks * plan.geometry.k}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::UINT16,
                        tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                        ttiom::ops::q8_code_scale_memory_config(plan, dev)));
            };
            q8s.fallback_produce_pages =
                [](const ttiom::GgufSet&, std::uint32_t, std::uint32_t, std::vector<std::byte>&) {};
            q8s.fallback_plan = ttiom::dense::resolve_matrix_plan(req, ttiom::dense::DensePolicy{}, c);
            s.q8 = std::move(q8s);
            return s;
        };

        // 1. Pure Q8Code two-layer WeightMatmul (distinct scales per layer, x_mc_ unset).
        ttiom::dense::GgufUploadPlan q8_plan;
        q8_plan.tensors.push_back(make_q8_spec(0, raw_l0));
        q8_plan.tensors.push_back(make_q8_spec(1, raw_l1));
        const auto table = q::dram_sharded_table(ttnn::DataType::BFLOAT16);
        const ttiom::dense::Weights weights(device(), dummy_set, table, q8_plan, std::vector<int>{0, 1}, false);

        q::Qwen4Args args;
        args.num_hidden_layers = 2;
        args.layer_types = {"linear_attention", "linear_attention"};
        q::RecipeOptions ropts;
        ropts.layers = std::vector<int>{0, 1};
        ropts.top = false;
        q::Precision prec{true, true, true, true};
        q::Buffers bufs(device(), 32);
        q::StepTables tables(device(), 1);
        const ttiom::dense::Config dense_cfg;
        ttiom::dense::ShapeEnv shape_env{.device = device(), .R = 32, .config = dense_cfg};
        shape_env.rows = 1;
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

        // StageEnv::scale accessors.
        CHECK(env.scale(0, "linear_attn.out_proj.weight").dtype() == ttnn::DataType::UINT16);
        CHECK(env.scale(1, "linear_attn.out_proj.weight").dtype() == ttnn::DataType::UINT16);
        CHECK_THROWS_AS((void)env.scale(2, "linear_attn.out_proj.weight"), std::logic_error);
        CHECK_THROWS_AS((void)env.scale_top("lm_head.weight"), std::logic_error);
        CHECK_THROWS_AS((void)env.top_scale_chunks("lm_head.weight"), std::logic_error);

        const q::WeightMatmul mm(
            env,
            "linear_attn.out_proj.weight",
            env.first_loaded("linear_attn.out_proj.weight"),
            tt::tt_metal::MathFidelity::HiFi4,
            ttnn::DataType::FLOAT32,
            ttnn::DataType::BFLOAT16);
        CHECK_FALSE(mm.is_sharded());
        CHECK(mm.binding_count() == 1U);
        CHECK(mm.layout_for(0) == ttiom::dense::LayoutKind::BankOrder);
        CHECK(mm.layout_for(1) == ttiom::dense::LayoutKind::BankOrder);

        std::vector<bfloat16> x_bf16(32U * K);
        std::vector<float> x_f32(32U * K);
        for (std::size_t i = 0; i < x_bf16.size(); ++i) {
            const float v = static_cast<float>((static_cast<int>((i * 23U + 5U) % 31U) - 15)) * 0.0625f;
            x_bf16[i] = bfloat16(v);
            x_f32[i] = static_cast<float>(x_bf16[i]);
        }
        const ttnn::Tensor x_t =
            ttnn::Tensor::from_vector(x_bf16, q::spec(ttnn::Shape({1, 1, 32, K}), ttnn::DataType::BFLOAT16), &device());
        const ttnn::Tensor out0 = q::scratch(env, static_cast<int>(N), ttnn::DataType::FLOAT32);
        const ttnn::Tensor out1 = q::scratch(env, static_cast<int>(N), ttnn::DataType::FLOAT32);

        const auto ref0 = ttiom::test::q8::reference_matmul(raw_l0, K, N, x_f32, 32U);
        const auto ref1 = ttiom::test::q8::reference_matmul(raw_l1, K, N, x_f32, 32U);
        for (const int live_rows : {1, 2, 3, 4, 16, 32}) {
            CAPTURE(live_rows);
            shape_env.rows = live_rows;
            mm.run(0, x_t, weights.at(0, "linear_attn.out_proj.weight"), out0);
            mm.run(1, x_t, weights.at(1, "linear_attn.out_proj.weight"), out1);
            const std::vector<float> y0 = out0.to_vector<float>();
            const std::vector<float> y1 = out1.to_vector<float>();
            const auto n_el = static_cast<std::size_t>(live_rows) * N;
            const auto chk0 = ttiom::test::q8::check_bound(
                std::span<const float>(y0).first(n_el),
                ttiom::test::q8::Reference{
                    .y = {ref0.y.begin(), ref0.y.begin() + static_cast<std::ptrdiff_t>(n_el)},
                    .abs_bound = {ref0.abs_bound.begin(), ref0.abs_bound.begin() + static_cast<std::ptrdiff_t>(n_el)}},
                static_cast<std::uint32_t>(live_rows),
                N);
            const auto chk1 = ttiom::test::q8::check_bound(
                std::span<const float>(y1).first(n_el),
                ttiom::test::q8::Reference{
                    .y = {ref1.y.begin(), ref1.y.begin() + static_cast<std::ptrdiff_t>(n_el)},
                    .abs_bound = {ref1.abs_bound.begin(), ref1.abs_bound.begin() + static_cast<std::ptrdiff_t>(n_el)}},
                static_cast<std::uint32_t>(live_rows),
                N);
            CHECK(chk0.failures == 0U);
            CHECK(chk1.failures == 0U);
            // Distinct layer scales must produce distinct outputs.
            CHECK(diff(std::span<const float>(y0).first(n_el), std::span<const float>(y1).first(n_el)).differing > 0U);
        }

        // 2. Chunk Step (R = 64).
        {
            q::Buffers bufs64(device(), 64);
            q::StageEnv env64{
                .device = device(),
                .args = args,
                .weights = weights,
                .options = ropts,
                .buffers = bufs64,
                .tables = tables,
                .R = 64,
                .precision = prec,
                .shape = shape_env,
                .state = state};
            const q::WeightMatmul mm64(
                env64,
                "linear_attn.out_proj.weight",
                env64.first_loaded("linear_attn.out_proj.weight"),
                tt::tt_metal::MathFidelity::HiFi4,
                ttnn::DataType::FLOAT32,
                ttnn::DataType::BFLOAT16);
            std::vector<bfloat16> x64_bf16(64U * K);
            std::vector<float> x64_f32(64U * K);
            for (std::size_t i = 0; i < x64_bf16.size(); ++i) {
                const float v = static_cast<float>((static_cast<int>((i * 13U + 3U) % 29U) - 14)) * 0.0625f;
                x64_bf16[i] = bfloat16(v);
                x64_f32[i] = static_cast<float>(x64_bf16[i]);
            }
            const ttnn::Tensor x64_t = ttnn::Tensor::from_vector(
                x64_bf16, q::spec(ttnn::Shape({1, 1, 64, K}), ttnn::DataType::BFLOAT16), &device());
            const ttnn::Tensor out64 = q::scratch(env64, static_cast<int>(N), ttnn::DataType::FLOAT32);
            mm64.run(1, x64_t, weights.at(1, "linear_attn.out_proj.weight"), out64);
            const std::vector<float> y64 = out64.to_vector<float>();
            const auto ref64 = ttiom::test::q8::reference_matmul(raw_l1, K, N, x64_f32, 64U);
            CHECK(ttiom::test::q8::check_bound(y64, ref64, 64U, N).failures == 0U);
        }

        // 3. Mixed plan (L0 WidthSharded BF16 + L1 Q8Code): is_sharded() is true and run_sharded works for both.
        {
            std::vector<std::byte> raw_bf16(std::size_t{K} * N * 2U);
            for (std::uint32_t n = 0; n < N; ++n) {
                for (std::uint32_t k = 0; k < K; ++k) {
                    const bfloat16 b(static_cast<float>((static_cast<int>((n * 5U + k * 3U) % 15U) - 7)) * 0.03125f);
                    const std::uint16_t bits = std::bit_cast<std::uint16_t>(b);
                    std::memcpy(raw_bf16.data() + ((std::size_t{n} * K + k) * 2U), &bits, 2U);
                }
            }
            ttiom::dense::MatrixRequest req0;
            req0.internal_name = "layers.0.linear_attn.out_proj.weight";
            req0.family = "gdn_out";
            req0.rows = K;
            req0.cols = N;
            req0.stage_dtype = ttnn::DataType::BFLOAT16;
            req0.layout = ttiom::dense::LayoutKind::WidthSharded;
            ttiom::dense::MatrixConstraints c0;
            c0.dram_banks = banks;
            c0.dram_cores = 110;
            c0.readers = 2;
            c0.chunks = 1;
            ttiom::dense::GgufTensorSpec s0;
            s0.internal_name = req0.internal_name;
            s0.layer = 0;
            s0.rows = K;
            s0.cols = N;
            s0.dtype = ttnn::DataType::BFLOAT16;
            s0.plan = ttiom::dense::resolve_matrix_plan(req0, ttiom::dense::DensePolicy{}, c0);
            s0.produce_pages = [&raw_bf16, K, N](
                                   const ttiom::GgufSet&,
                                   std::uint32_t first_col,
                                   std::uint32_t padded_cols,
                                   std::vector<std::byte>& out) {
                const std::size_t row_bytes = std::size_t{K} * 2U;
                const std::uint32_t valid_n = std::min(N - first_col, padded_cols);
                ttiom::dense::tilize_kn_bf16(
                    std::span<const std::byte>(
                        raw_bf16.data() + std::size_t{first_col} * row_bytes, std::size_t{valid_n} * row_bytes),
                    K,
                    valid_n,
                    padded_cols,
                    out);
            };
            ttiom::dense::GgufUploadPlan mix_plan;
            mix_plan.tensors.push_back(std::move(s0));
            mix_plan.tensors.push_back(make_q8_spec(1, raw_l1));
            const ttiom::dense::Weights mix_weights(
                device(), dummy_set, table, mix_plan, std::vector<int>{0, 1}, false);
            q::StageEnv mix_env{
                .device = device(),
                .args = args,
                .weights = mix_weights,
                .options = ropts,
                .buffers = bufs,
                .tables = tables,
                .R = 32,
                .precision = prec,
                .shape = shape_env,
                .state = state};
            const q::WeightMatmul mix_mm(
                mix_env,
                "linear_attn.out_proj.weight",
                mix_env.first_loaded("linear_attn.out_proj.weight"),
                tt::tt_metal::MathFidelity::HiFi4,
                ttnn::DataType::FLOAT32,
                ttnn::DataType::BFLOAT16);
            CHECK(mix_mm.is_sharded());
            CHECK(mix_mm.binding_count() == 2U);
            shape_env.rows = 4;
            const ttnn::Tensor xs = ttnn::to_memory_config(x_t, mix_mm.x_memory_config());
            mix_mm.run_sharded(0, xs, mix_weights.at(0, "linear_attn.out_proj.weight"), out0);
            mix_mm.run_sharded(1, xs, mix_weights.at(1, "linear_attn.out_proj.weight"), out1);
            const std::vector<float> y1 = out1.to_vector<float>();
            const auto n_el = std::size_t{4U} * N;
            CHECK(
                ttiom::test::q8::check_bound(
                    std::span<const float>(y1).first(n_el),
                    ttiom::test::q8::Reference{
                        .y = {ref1.y.begin(), ref1.y.begin() + static_cast<std::ptrdiff_t>(n_el)},
                        .abs_bound =
                            {ref1.abs_bound.begin(), ref1.abs_bound.begin() + static_cast<std::ptrdiff_t>(n_el)}},
                    4U,
                    N)
                    .failures == 0U);
        }

        // 4. Invalid-Q8 guards: non-HiFi4 fidelity rejected at construction; non-layer dispatch on multi-layer Q8
        //    WeightMatmul rejected instead of silently reusing layer 0's scale.
        CHECK_THROWS_AS(
            (void)q::WeightMatmul(
                env,
                "linear_attn.out_proj.weight",
                env.first_loaded("linear_attn.out_proj.weight"),
                tt::tt_metal::MathFidelity::HiFi2,
                ttnn::DataType::FLOAT32,
                ttnn::DataType::BFLOAT16),
            std::invalid_argument);
        CHECK_THROWS_AS(mm.run(x_t, weights.at(0, "linear_attn.out_proj.weight"), out0), std::invalid_argument);
    }

    TEST_CASE("gdn: Q8Code fused/unfused/mixed, Variant A/B, live rows 1-4/Score/Verify/Chunk and trace") {
        namespace trace = ttnn::operations::trace;
        const ttiom::GgufSet& dummy_set = fixture().gguf();
        const q::Qwen4Args args = q::Qwen4Args::from_gguf(dummy_set);
        constexpr std::uint32_t K_in = 2048U;
        constexpr std::uint32_t N_qkv = 8192U;
        constexpr std::uint32_t N_z = 4096U;
        constexpr std::uint32_t K_out = 4096U;
        constexpr std::uint32_t N_out = 2048U;
        constexpr std::uint32_t banks = 8U;

        const auto make_q8_raw = [&](std::uint32_t k, std::uint32_t n, std::uint32_t seed) {
            const std::uint32_t kt = k / 32U;
            std::vector<std::byte> raw(std::size_t{n} * kt * ttiom::ops::kQ8BlockBytes, std::byte{0});
            for (std::uint32_t col = 0; col < n; ++col) {
                for (std::uint32_t b = 0; b < kt; ++b) {
                    const std::size_t idx = std::size_t{col} * kt + b;
                    std::byte* blk = raw.data() + idx * ttiom::ops::kQ8BlockBytes;
                    // Distinct per-block scales so any scale misbinding fails immediately.
                    const float d_val = 0.00390625f * static_cast<float>(1U + ((col * 7U + b * 3U + seed) % 19U));
                    const std::uint16_t d_bits = ttiom::ops::q8_narrow_binary16_rne(d_val);
                    blk[0] = static_cast<std::byte>(d_bits & 0xFFU);
                    blk[1] = static_cast<std::byte>((d_bits >> 8U) & 0xFFU);
                    for (std::uint32_t i = 0; i < 32U; ++i) {
                        const int q = static_cast<int>((idx * 13U + i * 5U + seed * 11U) % 255U) - 127;
                        blk[2U + i] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
                    }
                }
            }
            return raw;
        };

        const auto dequant_q8_to_bf16 = [](std::span<const std::byte> raw, std::uint32_t k, std::uint32_t n) {
            const std::uint32_t kt = k / 32U;
            std::vector<std::byte> out(std::size_t{n} * k * 2U);
            for (std::uint32_t col = 0; col < n; ++col) {
                for (std::uint32_t b = 0; b < kt; ++b) {
                    const std::byte* blk = raw.data() + (std::size_t{col} * kt + b) * ttiom::ops::kQ8BlockBytes;
                    const std::uint16_t d_bits =
                        static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(blk[0])) |
                        (static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(blk[1])) << 8U);
                    const float d = ttiom::ops::q8_widen_binary16(d_bits);
                    for (std::uint32_t i = 0; i < 32U; ++i) {
                        const int q = static_cast<std::int8_t>(std::to_integer<std::uint8_t>(blk[2U + i]));
                        const bfloat16 v(d * static_cast<float>(q));
                        const std::uint16_t h = std::bit_cast<std::uint16_t>(v);
                        std::memcpy(out.data() + ((std::size_t{col} * k + b * 32U + i) * 2U), &h, 2U);
                    }
                }
            }
            return out;
        };

        const std::vector<std::byte> raw_qkv = make_q8_raw(K_in, N_qkv, 1U);
        const std::vector<std::byte> raw_z = make_q8_raw(K_in, N_z, 5U);
        const std::vector<std::byte> raw_out = make_q8_raw(K_out, N_out, 9U);
        const std::vector<std::byte> bf16_qkv = dequant_q8_to_bf16(raw_qkv, K_in, N_qkv);
        const std::vector<std::byte> bf16_z = dequant_q8_to_bf16(raw_z, K_in, N_z);
        const std::vector<std::byte> bf16_out = dequant_q8_to_bf16(raw_out, K_out, N_out);

        const auto bf16_const_bytes = [](std::size_t count, float val) {
            std::vector<std::byte> out(count * 2U);
            const std::uint16_t h = std::bit_cast<std::uint16_t>(bfloat16(val));
            for (std::size_t i = 0; i < count; ++i) {
                std::memcpy(out.data() + i * 2U, &h, 2U);
            }
            return out;
        };
        const std::vector<std::byte> raw_a = bf16_const_bytes(std::size_t{K_in} * 32U, 0.015625f);
        const std::vector<std::byte> raw_b = bf16_const_bytes(std::size_t{K_in} * 32U, -0.015625f);
        const std::vector<std::byte> raw_dt = bf16_const_bytes(32U, 0.0f);
        const std::vector<std::byte> raw_alog = bf16_const_bytes(32U, -2.0f);
        const std::vector<std::byte> raw_conv = bf16_const_bytes(std::size_t{4U} * N_qkv, 0.25f);
        const std::vector<std::byte> raw_norm = bf16_const_bytes(128U, 1.0f);

        const auto table = q::dram_sharded_table(ttnn::DataType::BFLOAT16);
        const auto build_weights = [&](bool q8_qkv, bool q8_z, bool q8_out) {
            ttiom::dense::GgufUploadPlan up;
            const auto add_mat = [&](std::string suffix,
                                     std::string family,
                                     std::uint32_t k,
                                     std::uint32_t n,
                                     bool use_q8,
                                     const std::vector<std::byte>& q8_raw,
                                     const std::vector<std::byte>& bf16_raw) {
                const std::string full = "layers.0." + suffix;
                ttiom::dense::MatrixRequest req;
                req.internal_name = full;
                req.family = family;
                req.rows = k;
                req.cols = n;
                req.stage_dtype = ttnn::DataType::BFLOAT16;
                req.stream_eligible = true;
                req.sources = {{.type = ttiom::gguf::Type::Q8_0, .dims = {k, n}}};
                ttiom::dense::MatrixConstraints c;
                c.dram_banks = banks;
                c.dram_cores = 110;
                if (const auto* e = ttiom::dense::ds::entry(table, suffix); e != nullptr && e->readers > 0U) {
                    c.readers = e->readers;
                    c.chunks = e->chunks;
                    c.out = e->out;
                    c.pads = e->pads;
                    req.layout = ttiom::dense::LayoutKind::WidthSharded;
                } else {
                    req.layout = ttiom::dense::LayoutKind::Interleaved;
                }
                const ttiom::dense::DensePolicy pol =
                    ttiom::dense::parse_dense_policy(false, false, false, use_q8, "", "");
                ttiom::dense::GgufTensorSpec s;
                s.internal_name = full;
                s.layer = 0;
                s.rows = k;
                s.cols = n;
                s.plan = ttiom::dense::resolve_matrix_plan(req, pol, c);
                auto bf16_prod = [&bf16_raw, k, n](
                                     const ttiom::GgufSet&,
                                     std::uint32_t first_col,
                                     std::uint32_t padded_cols,
                                     std::vector<std::byte>& out) {
                    const std::size_t row_bytes = std::size_t{k} * 2U;
                    const std::uint32_t valid_n = std::min(n - first_col, padded_cols);
                    ttiom::dense::tilize_kn_bf16(
                        std::span<const std::byte>(
                            bf16_raw.data() + std::size_t{first_col} * row_bytes, std::size_t{valid_n} * row_bytes),
                        k,
                        valid_n,
                        padded_cols,
                        out);
                };
                if (use_q8) {
                    REQUIRE(s.plan.logical == ttiom::dense::LogicalFormat::Q8Code);
                    s.dtype = ttnn::DataType::BFLOAT8_B;
                    ttiom::dense::Q8PageSpec q8s;
                    q8s.produce = [&q8_raw, k, n, banks](
                                      const ttiom::GgufSet&,
                                      std::uint32_t,
                                      std::uint32_t,
                                      std::vector<std::byte>& code,
                                      std::vector<std::byte>& scale) -> std::optional<ttiom::ops::Q8CodeError> {
                        const auto geom = ttiom::ops::q8_code_geometry(k, n, banks);
                        code.assign(geom.padded_code_bytes, std::byte{0});
                        scale.assign(geom.padded_scale_bytes, std::byte{0});
                        return ttiom::ops::pack_q8_0_bank_local(q8_raw, k, n, banks, code, scale);
                    };
                    q8s.code_device_spec = [k, n](ttnn::MeshDevice& dev) {
                        const auto info = ttiom::ops::dense_stream_device_info(dev);
                        const auto plan = ttiom::ops::plan_q8_code_matmul(k, n, info);
                        return tt::tt_metal::TensorSpec(
                            ttnn::Shape({plan.geometry.nt_per_bank * 32U, plan.geometry.banks * plan.geometry.k}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::BFLOAT8_B,
                                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                                ttiom::ops::q8_code_weight_memory_config(plan, dev)));
                    };
                    q8s.scale_device_spec = [k, n](ttnn::MeshDevice& dev) {
                        const auto info = ttiom::ops::dense_stream_device_info(dev);
                        const auto plan = ttiom::ops::plan_q8_code_matmul(k, n, info);
                        return tt::tt_metal::TensorSpec(
                            ttnn::Shape({1U, 1U, plan.geometry.nt_per_bank, plan.geometry.banks * plan.geometry.k}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::UINT16,
                                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                                ttiom::ops::q8_code_scale_memory_config(plan, dev)));
                    };
                    q8s.fallback_produce_pages = bf16_prod;
                    q8s.fallback_plan = ttiom::dense::resolve_matrix_plan(req, ttiom::dense::DensePolicy{}, c);
                    s.q8 = std::move(q8s);
                } else {
                    s.dtype = ttnn::DataType::BFLOAT16;
                    s.produce_pages = bf16_prod;
                }
                up.tensors.push_back(std::move(s));
            };

            const auto add_interleaved_bf16 =
                [&](std::string suffix, std::uint32_t rows, std::uint32_t cols, const std::vector<std::byte>& raw) {
                    const std::string full = "layers.0." + suffix;
                    ttiom::dense::MatrixRequest req;
                    req.internal_name = full;
                    req.family = "gdn_ab";
                    req.rows = rows;
                    req.cols = cols;
                    req.stage_dtype = ttnn::DataType::BFLOAT16;
                    req.layout = ttiom::dense::LayoutKind::Interleaved;
                    ttiom::dense::GgufTensorSpec s;
                    s.internal_name = full;
                    s.layer = 0;
                    s.rows = rows;
                    s.cols = cols;
                    s.dtype = ttnn::DataType::BFLOAT16;
                    s.plan = ttiom::dense::resolve_matrix_plan(req, ttiom::dense::DensePolicy{}, {});
                    s.produce_pages =
                        [&raw, rows, cols](
                            const ttiom::GgufSet&, std::uint32_t, std::uint32_t, std::vector<std::byte>& out) {
                            ttiom::dense::tilize_nk_bf16(raw, rows, cols, out);
                        };
                    up.tensors.push_back(std::move(s));
                };

            add_mat("linear_attn.in_proj_qkv.weight", "gdn_qkv", K_in, N_qkv, q8_qkv, raw_qkv, bf16_qkv);
            add_mat("linear_attn.in_proj_z.weight", "gdn_z", K_in, N_z, q8_z, raw_z, bf16_z);
            add_mat("linear_attn.out_proj.weight", "gdn_out", K_out, N_out, q8_out, raw_out, bf16_out);
            add_interleaved_bf16("linear_attn.in_proj_a.weight", K_in, 32U, raw_a);
            add_interleaved_bf16("linear_attn.in_proj_b.weight", K_in, 32U, raw_b);
            add_interleaved_bf16("linear_attn.dt_bias", 1U, 32U, raw_dt);
            add_interleaved_bf16("linear_attn.A_log", 1U, 32U, raw_alog);
            add_interleaved_bf16("linear_attn.conv1d.weight", 4U, N_qkv, raw_conv);
            add_interleaved_bf16("linear_attn.norm.weight", 1U, 128U, raw_norm);
            return ttiom::dense::Weights(device(), dummy_set, table, up, std::vector<int>{0}, false);
        };

        const auto bf16_spacing = [](double v) -> double {
            const float f = static_cast<float>(std::fabs(v));
            if (f == 0.0f) {
                return static_cast<double>(std::ldexp(1.0f, -133));
            }
            int exp = 0;
            (void)std::frexp(f, &exp);
            return std::ldexp(1.0, exp - 8);
        };
        const auto check_bf16_bound = [&](std::span<const float> got,
                                          const ttiom::test::q8::Reference& ref,
                                          std::uint32_t rows,
                                          std::uint32_t n) {
            ttiom::test::q8::Reference rounded = ref;
            for (std::size_t i = 0; i < ref.y.size(); ++i) {
                const double b = ref.abs_bound[i];
                rounded.abs_bound[i] = b == 0.0 ? 0.0 : b + bf16_spacing(std::fabs(static_cast<double>(ref.y[i])) + b);
            }
            return ttiom::test::q8::check_bound(got, rounded, rows, n);
        };

        struct CaptureSink final : ttiom::dense::PointSink {
            std::map<std::string, std::vector<float>> captured;
            void step_begin(const ttiom::dense::Step&) override {}
            bool runs_layer(int) const override { return true; }
            void at_point(
                std::string_view name, int, ttnn::Tensor& tensor, int rows, const ttiom::dense::PointMap*) override {
                const auto w = static_cast<std::size_t>(tensor.logical_shape()[-1]);
                std::vector<float> vals = t::read_floats(tensor);
                vals.resize(static_cast<std::size_t>(rows) * w);
                captured[std::string(name)] = std::move(vals);
            }
            void step_end() override {}
            bool preserves_fused_path() const override { return true; }
        };

        const ttiom::dense::Weights w_q8 = build_weights(true, true, true);
        const ttiom::dense::Weights w_mixed = build_weights(true, false, true);
        const ttiom::dense::Weights w_bf16 = build_weights(false, false, false);

        std::vector<bfloat16> x32_bf16(32U * K_in);
        std::vector<float> x32_f32(32U * K_in);
        for (std::size_t i = 0; i < x32_bf16.size(); ++i) {
            const float v = static_cast<float>((static_cast<int>((i * 19U + 7U) % 29U) - 14)) * 0.03125f;
            x32_bf16[i] = bfloat16(v);
            x32_f32[i] = static_cast<float>(x32_bf16[i]);
        }

        q::RecipeOptions ropts;
        ropts.layers = std::vector<int>{0};
        ropts.top = false;
        q::Precision prec{true, true, true, true};
        const ttiom::dense::Config dense_cfg;

        // 1. Variant B (unfused, FP32 qkv) + Variant A (fused proj,gates,norm & unfused "" & mixed Q8/BF16 blocks):
        //    check FP32 qkv and out_proj within gamma_K sum|d*q*x|, BF16 boundary conversion separately, and a/b
        //    unchanged vs BF16 upload.
        {
            q::Buffers bufs(device(), 32);
            q::StepTables tables(device(), 32);
            q::SessionState state;
            state.gdn = std::make_unique<q::GdnState>(args, device(), 1, 4);
            ttiom::dense::ShapeEnv shape_env{.device = device(), .R = 32, .config = dense_cfg};

            // Variant B unfused: FP32 qkv (2048x8192) and FP32 out_proj (4096x2048).
            CaptureSink sink_b;
            shape_env.points = &sink_b;
            shape_env.rows = 4;
            q::StageEnv env_b{
                .device = device(),
                .args = args,
                .weights = w_q8,
                .options = ropts,
                .buffers = bufs,
                .tables = tables,
                .R = 32,
                .precision = prec,
                .shape = shape_env,
                .state = state,
                .gdn_fuse = q::GdnFuse{}};
            auto stage_b = q::make_gdn(env_b, q::GdnVariant::B);
            const std::vector<std::int32_t> ids4{1, 2, 3, 4};
            const std::vector<int> sess4{0, 0, 0, 0};
            const std::vector<std::int64_t> pos4{0, 1, 2, 3};
            const std::vector<ttiom::dense::Mode> modes4(4, ttiom::dense::Mode::Decode);
            ttiom::dense::Step step4{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = ids4,
                .sessions = sess4,
                .positions = pos4,
                .modes = modes4};
            tables.chunks(1);
            stage_b->tables(step4, 0, tables);
            tables.write(0);
            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(x32_bf16, q::spec(ttnn::Shape({1, 1, 32, K_in}), ttnn::DataType::BFLOAT16)),
                bufs.attn_x);
            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(x32_f32, q::spec(ttnn::Shape({1, 1, 32, K_in}), ttnn::DataType::FLOAT32)),
                bufs.attn_x32);
            state.gdn->reset(0);
            stage_b->run(0);
            const auto ref_qkv4 =
                ttiom::test::q8::reference_matmul(raw_qkv, K_in, N_qkv, std::span(x32_f32).first(4U * K_in), 4U);
            CHECK(ttiom::test::q8::check_bound(sink_b.captured.at("gdn.qkv"), ref_qkv4, 4U, N_qkv).failures == 0U);
            const auto ref_out4 =
                ttiom::test::q8::reference_matmul(raw_out, K_out, N_out, sink_b.captured.at("gdn.normed"), 4U);
            const std::vector<float> y_b = t::read_floats(bufs.attn_y);
            CHECK(ttiom::test::q8::check_bound(std::span(y_b).first(4U * N_out), ref_out4, 4U, N_out).failures == 0U);

            // Variant A fused (proj,gates,norm) across live rows 1, 2, 3, 4, Verify (4), Score (16).
            CaptureSink sink_a;
            shape_env.points = &sink_a;
            q::StageEnv env_a = env_b;
            env_a.gdn_fuse = q::GdnFuse{.proj = true, .gates = true, .norm = true};
            auto stage_a = q::make_gdn(env_a, q::GdnVariant::A);

            for (const int n_rows : {1, 2, 3, 4, 16}) {
                CAPTURE(n_rows);
                shape_env.rows = n_rows;
                std::vector<std::int32_t> ids(static_cast<std::size_t>(n_rows), 1);
                std::vector<int> sess(static_cast<std::size_t>(n_rows), 0);
                std::vector<std::int64_t> pos(static_cast<std::size_t>(n_rows));
                for (int i = 0; i < n_rows; ++i) {
                    pos[static_cast<std::size_t>(i)] = i;
                }
                std::vector<ttiom::dense::Mode> modes(
                    static_cast<std::size_t>(n_rows),
                    n_rows == 16 ? ttiom::dense::Mode::Score : ttiom::dense::Mode::Decode);
                ttiom::dense::Step st{
                    .mode = n_rows == 16 ? ttiom::dense::Mode::Score : ttiom::dense::Mode::Decode,
                    .tokens = ids,
                    .sessions = sess,
                    .positions = pos,
                    .modes = modes};
                stage_a->tables(st, 0, tables);
                tables.write(0);
                state.gdn->reset(0);
                sink_a.captured.clear();
                stage_a->run(0);
                const auto nrows_u = static_cast<std::uint32_t>(n_rows);
                const auto ref_qkv = ttiom::test::q8::reference_matmul(
                    raw_qkv, K_in, N_qkv, std::span(x32_f32).first(nrows_u * K_in), nrows_u);
                const auto ref_z = ttiom::test::q8::reference_matmul(
                    raw_z, K_in, N_z, std::span(x32_f32).first(nrows_u * K_in), nrows_u);
                CHECK(check_bf16_bound(sink_a.captured.at("gdn.qkv"), ref_qkv, nrows_u, N_qkv).failures == 0U);
                CHECK(check_bf16_bound(sink_a.captured.at("gdn.z"), ref_z, nrows_u, N_z).failures == 0U);
                const auto ref_out =
                    ttiom::test::q8::reference_matmul(raw_out, K_out, N_out, sink_a.captured.at("gdn.normed"), nrows_u);
                const std::vector<float> y_a = t::read_floats(bufs.attn_y);
                CHECK(
                    ttiom::test::q8::check_bound(std::span(y_a).first(nrows_u * N_out), ref_out, nrows_u, N_out)
                        .failures == 0U);
            }

            // Mixed Q8/BF16 blocks in fused gdn_proj (qkv Q8, z BF16) + a/b bitwise unchanged vs BF16 upload.
            {
                CaptureSink sink_mix;
                CaptureSink sink_bf16;
                shape_env.rows = 2;
                const std::vector<std::int32_t> ids2{1, 2};
                const std::vector<int> sess2{0, 0};
                const std::vector<std::int64_t> pos2{0, 1};
                const std::vector<ttiom::dense::Mode> modes2(2, ttiom::dense::Mode::Decode);
                ttiom::dense::Step st2{
                    .mode = ttiom::dense::Mode::Decode,
                    .tokens = ids2,
                    .sessions = sess2,
                    .positions = pos2,
                    .modes = modes2};

                shape_env.points = &sink_mix;
                q::StageEnv env_mix{
                    .device = device(),
                    .args = args,
                    .weights = w_mixed,
                    .options = ropts,
                    .buffers = bufs,
                    .tables = tables,
                    .R = 32,
                    .precision = prec,
                    .shape = shape_env,
                    .state = state,
                    .gdn_fuse = q::GdnFuse{.proj = true, .gates = true, .norm = true}};
                auto stage_mix = q::make_gdn(env_mix, q::GdnVariant::A);
                stage_mix->tables(st2, 0, tables);
                tables.write(0);
                state.gdn->reset(0);
                stage_mix->run(0);

                shape_env.points = &sink_bf16;
                q::StageEnv env_bf16_real{
                    .device = device(),
                    .args = args,
                    .weights = w_bf16,
                    .options = ropts,
                    .buffers = bufs,
                    .tables = tables,
                    .R = 32,
                    .precision = prec,
                    .shape = shape_env,
                    .state = state,
                    .gdn_fuse = q::GdnFuse{.proj = true, .gates = true, .norm = true}};
                auto stage_bf16 = q::make_gdn(env_bf16_real, q::GdnVariant::A);
                stage_bf16->tables(st2, 0, tables);
                tables.write(0);
                state.gdn->reset(0);
                stage_bf16->run(0);
                // a/b are untouched by Q8Code.
                CHECK(diff(sink_mix.captured.at("gdn.a"), sink_bf16.captured.at("gdn.a")).differing == 0U);
                CHECK(diff(sink_mix.captured.at("gdn.b"), sink_bf16.captured.at("gdn.b")).differing == 0U);
                // z is BF16 in w_mixed, so bitwise identical to w_bf16.
                CHECK(diff(sink_mix.captured.at("gdn.z"), sink_bf16.captured.at("gdn.z")).differing == 0U);
            }

            // Trace capture and replay: zero buffer allocations and bitwise equal to eager.
            {
                shape_env.points = nullptr;
                shape_env.rows = 1;
                const std::vector<std::int32_t> ids1{1};
                const std::vector<int> sess1{0};
                const std::vector<std::int64_t> pos1{0};
                const std::vector<ttiom::dense::Mode> modes1{ttiom::dense::Mode::Decode};
                ttiom::dense::Step st1{
                    .mode = ttiom::dense::Mode::Decode,
                    .tokens = ids1,
                    .sessions = sess1,
                    .positions = pos1,
                    .modes = modes1};
                stage_a->tables(st1, 0, tables);
                tables.write(0);
                state.gdn->reset(0);
                stage_a->run(0);
                const std::vector<float> eager_y = t::read_floats(bufs.attn_y);

                state.gdn->reset(0);
                const ttnn::MeshTraceId tid = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
                stage_a->run(0);
                trace::end_trace_capture(&device(), tid, ttnn::QueueId(0));

                state.gdn->reset(0);
                const ttiom::test::dense::GraphPeak peak = ttiom::test::dense::graph_peak(
                    device(), [&] { trace::execute_trace(&device(), tid, ttnn::QueueId(0), false); });
                CHECK(peak.buffer_allocations == 0U);
                tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
                const std::vector<float> replay_y = t::read_floats(bufs.attn_y);
                CHECK(diff(replay_y, eager_y).differing == 0U);
                trace::release_trace(&device(), tid);
            }
        }

        // 2. Chunk Step (R = 64) over the same resident Q8 weights.
        {
            constexpr int chunk_R = 64;
            q::Buffers bufs64(device(), chunk_R);
            q::StepTables tables64(device(), chunk_R);
            q::SessionState state64;
            state64.gdn = std::make_unique<q::GdnState>(args, device(), 1, 0);
            ttiom::dense::ShapeEnv shape64{.device = device(), .R = chunk_R, .config = dense_cfg};
            CaptureSink sink64;
            shape64.points = &sink64;
            shape64.rows = chunk_R;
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
            auto stage64 = q::make_gdn(env64, q::GdnVariant::A);
            std::vector<bfloat16> x64_bf16(static_cast<std::size_t>(chunk_R) * K_in);
            std::vector<float> x64_f32(static_cast<std::size_t>(chunk_R) * K_in);
            for (std::size_t i = 0; i < x64_bf16.size(); ++i) {
                const float v = static_cast<float>((static_cast<int>((i * 11U + 3U) % 25U) - 12)) * 0.03125f;
                x64_bf16[i] = bfloat16(v);
                x64_f32[i] = static_cast<float>(x64_bf16[i]);
            }
            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(
                    x64_bf16, q::spec(ttnn::Shape({1, 1, chunk_R, K_in}), ttnn::DataType::BFLOAT16)),
                bufs64.attn_x);
            std::vector<std::int32_t> ids64(chunk_R, 1);
            std::vector<int> sess64(chunk_R, 0);
            ttiom::dense::Step st64{
                .mode = ttiom::dense::Mode::Prefill, .tokens = ids64, .start_pos = 0, .sessions = sess64};
            tables64.chunks(1);
            stage64->tables(st64, 0, tables64);
            tables64.write(0);
            state64.gdn->reset(0);
            stage64->run(0);
            const auto ref_out64 = ttiom::test::q8::reference_matmul(
                raw_out, K_out, N_out, sink64.captured.at("gdn.normed"), static_cast<std::uint32_t>(chunk_R));
            const std::vector<float> y64 = t::read_floats(bufs64.attn_y);
            CHECK(
                ttiom::test::q8::check_bound(y64, ref_out64, static_cast<std::uint32_t>(chunk_R), N_out).failures ==
                0U);
        }
    }

    TEST_CASE("gdn: dense_stream Exact bitwise equal to legacy across proj/norm modes, 1-4/16 rows, R=2048 and trace") {
        namespace trace = ttnn::operations::trace;
        // Exercise gates,norm (!proj + norm: all 3 qkv, z, out_proj are BankOrder) and default proj,gates,norm
        // (out_proj is BankOrder) against dense_stream=false bitwise across 1, 4, 16 live rows, R=2048 Chunk Step,
        // and Metal trace replay.
        for (const std::string mode : {"gates,norm", "proj,gates,norm"}) {
            CAPTURE(mode);
            t::Fixture& f_stream = t::Fixture::get(
                {.layers = {kLayer},
                 .top = false,
                 .sessions = 1,
                 .gdn_fuse = mode,
                 .dense_stream = true,
                 .dense_reordered = false});
            t::Fixture& f_legacy = t::Fixture::get(
                {.layers = {kLayer}, .top = false, .sessions = 1, .gdn_fuse = mode, .dense_stream = false});

            const auto& sw = f_stream.recipe().weights();
            const bool standalone = (mode == "gates,norm");
            CHECK(
                sw.plan("layers.0.linear_attn.in_proj_qkv.weight").layout.kind ==
                (standalone ? ttiom::dense::LayoutKind::BankOrder : ttiom::dense::LayoutKind::WidthSharded));
            CHECK(
                sw.plan("layers.0.linear_attn.in_proj_z.weight").layout.kind ==
                (standalone ? ttiom::dense::LayoutKind::BankOrder : ttiom::dense::LayoutKind::WidthSharded));
            CHECK(sw.plan("layers.0.linear_attn.out_proj.weight").layout.kind == ttiom::dense::LayoutKind::BankOrder);

            t::Driver ds(f_stream, "s1", kLayer);
            t::Driver dl(f_legacy, "s1", kLayer);
            const t::Golden& g = ds.golden();

            // 1, 4, and 16 live rows at R=32.
            for (const int n_rows : {1, 4, 16}) {
                CAPTURE(n_rows);
                StepRows r;
                for (int i = 0; i < n_rows; ++i) {
                    const std::int64_t pos = 64 + i;
                    r.ids.push_back(g.tokens().at(static_cast<std::size_t>(pos)));
                    r.sessions.push_back(0);
                    r.positions.push_back(pos);
                    r.modes.push_back(n_rows == 16 ? ttiom::dense::Mode::Score : ttiom::dense::Mode::Decode);
                }
                restore(f_stream, g, 0, 64);
                const auto cap_s = ds.run_step(
                    r.step(), t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });
                restore(f_legacy, g, 0, 64);
                const auto cap_l = dl.run_step(
                    r.step(), t::kDecodeR, {"attn.y"}, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });
                CHECK(diff(cap_s.at("attn.y").values, cap_l.at("attn.y").values).differing == 0);
            }

            // R=2048 Chunk Step.
            {
                ds.chunk_R = 2048;
                dl.chunk_R = 2048;
                const ChunkRows cr(g, 0, 64, 32);
                restore(f_stream, g, 0, 64);
                const auto cap_s =
                    ds.run_step(cr.step(), 2048, {"attn.y"}, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });
                restore(f_legacy, g, 0, 64);
                const auto cap_l =
                    dl.run_step(cr.step(), 2048, {"attn.y"}, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });
                CHECK(diff(cap_s.at("attn.y").values, cap_l.at("attn.y").values).differing == 0);
            }

            // Trace replay = eager (0 allocations) for standalone BankOrder (gates,norm).
            if (standalone) {
                StepRows r1;
                r1.ids.push_back(g.tokens().at(64));
                r1.sessions.push_back(0);
                r1.positions.push_back(64);
                r1.modes.push_back(ttiom::dense::Mode::Decode);
                q::Program& prog = ds.program(t::kDecodeR);
                ttiom::dense::ShapeEnv& senv = ds.env(t::kDecodeR);
                ds.run_step(r1.step(), t::kDecodeR, {}, [&](t::StepContext& c) {
                    c.write(prog.buffers().attn_x, "attn.x");
                    ttiom::dense::PointSink* sink = senv.points;
                    senv.points = nullptr;
                    const auto run = [&] { prog.slots().gdn->run(kLayer); };
                    restore(f_stream, g, 0, 64);
                    run();  // warm-up
                    restore(f_stream, g, 0, 64);
                    run();
                    finish();
                    const std::vector<float> eager_y = t::read_floats(prog.buffers().attn_y);
                    restore(f_stream, g, 0, 64);
                    const ttnn::MeshTraceId tid = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
                    run();
                    trace::end_trace_capture(&device(), tid, ttnn::QueueId(0));
                    restore(f_stream, g, 0, 64);
                    const auto replay = ttiom::test::dense::graph_peak(
                        device(), [&] { trace::execute_trace(&device(), tid, ttnn::QueueId(0), false); });
                    CHECK(replay.buffer_allocations == 0);
                    finish();
                    CHECK(bitwise(t::read_floats(prog.buffers().attn_y), eager_y));
                    trace::release_trace(&device(), tid);
                    senv.points = sink;
                });
            }
        }
    }

    TEST_CASE(
        "gdn: Bfp8B fused/standalone, mixed-fidelity qkv/z with unchanged a/b, decode + Chunk Step, trace replay, "
        "DRAM") {
        namespace trace = ttnn::operations::trace;
        constexpr int kL = 0;
        const ttiom::GgufSet& gguf = fixture().gguf();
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
            if (name == "layers.0.linear_attn.in_proj_qkv.weight") {
                return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi2};
            }
            if (name == "layers.0.linear_attn.in_proj_z.weight" || name == "layers.0.linear_attn.out_proj.weight") {
                return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi4};
            }
            return std::nullopt;
        };

        auto load_recipe = [&](const std::string& gdn_fuse, bool compact) {
            ttiom::dense::Config cfg;
            cfg.context_length = 4096;
            cfg.chunk_tokens = 128;
            cfg.sessions = 1;
            cfg.gdn_fuse = gdn_fuse;
            cfg.dense_stream = true;
            q::RecipeOptions ropts;
            ropts.layers = std::vector<int>{kL};
            ropts.top = false;
            ropts.allocate_state = true;
            if (compact) {
                ropts.dense_override_for = make_override;
            }
            auto rec = std::make_unique<q::Recipe>(gguf, cfg, q::Precision{true, true, true, true}, std::move(ropts));
            ttiom::dense::MemoryReport rep;
            const ttiom::dense::Context ctx{.device = device(), .gguf = &gguf};
            rec->load(ctx, rep);
            return std::pair{std::move(rec), std::move(rep)};
        };

        // Independent packed-weight BFP8_B host references (unpacked from GgufTensorSpec::produce_pages).
        namespace bref = ttiom::test::qwen4::bfp8_ref;
        const q::Qwen4Args qargs = q::Qwen4Args::from_gguf(gguf);
        q::GgufPlanOptions plan_opts;
        plan_opts.dram_banks = device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        plan_opts.dense_override_for = make_override;
        const ttiom::dense::GgufUploadPlan bfp8_plan = q::qwen4_gguf_plan(gguf, qargs, false, plan_opts);
        const std::vector<float> w_qkv_bfp8 =
            bref::unpack_spec_bfp8(gguf, bref::find_spec(bfp8_plan, "layers.0.linear_attn.in_proj_qkv.weight"));
        const std::vector<float> w_z_bfp8 =
            bref::unpack_spec_bfp8(gguf, bref::find_spec(bfp8_plan, "layers.0.linear_attn.in_proj_z.weight"));
        const std::vector<float> w_out_bfp8 =
            bref::unpack_spec_bfp8(gguf, bref::find_spec(bfp8_plan, "layers.0.linear_attn.out_proj.weight"));

        const auto [ref_rec, ref_rep] = load_recipe("proj,gates,norm", false);
        for (const std::string& fuse_mode : {std::string("proj,gates,norm"), std::string("")}) {
            CAPTURE(fuse_mode);
            const auto [rec, rep] = load_recipe(fuse_mode, true);
            const ttiom::dense::Weights& w = rec->weights();
            for (const char* suf :
                 {"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight"}) {
                const std::string full = "layers.0." + std::string(suf);
                const auto& mp = w.plan(full);
                CHECK(mp.logical == ttiom::dense::LogicalFormat::Bfp8B);
                CHECK(w.at(kL, suf).buffer()->size() == mp.padded_bytes);
            }
            CHECK(w.plan("layers.0.linear_attn.in_proj_qkv.weight").fidelity == ttiom::dense::Fidelity::HiFi2);
            CHECK(w.plan("layers.0.linear_attn.in_proj_z.weight").fidelity == ttiom::dense::Fidelity::HiFi4);
            CHECK(w.plan("layers.0.linear_attn.in_proj_a.weight").logical == ttiom::dense::LogicalFormat::Bf16);
            CHECK(w.plan("layers.0.linear_attn.in_proj_b.weight").logical == ttiom::dense::LogicalFormat::Bf16);
            CHECK(rep.weights < ref_rep.weights);

            // Decode (R=32) and Chunk Step (R=64) with mixed-fidelity qkv (HiFi2) + z (HiFi4) and unchanged a/b.
            ttiom::dense::Config cfg;
            cfg.context_length = 4096;
            cfg.chunk_tokens = 128;
            cfg.sessions = 1;
            cfg.gdn_fuse = fuse_mode;
            cfg.dense_stream = true;

            struct GdnCapture {
                std::vector<float> y;
                std::vector<float> qkv;
                std::vector<float> z;
                std::vector<float> a;
                std::vector<float> b;
                std::vector<float> normed;
                std::vector<float> x_bf16;
            };

            auto run_step = [&](q::Recipe& r, int R, std::int64_t pos, int n_rows, bool capture_pts) {
                ttiom::dense::ShapeEnv senv{.device = device(), .R = R, .config = cfg, .rows = n_rows, .step = 1};
                auto prog = r.program(senv);
                const ttiom::dense::Step step{
                    .mode = n_rows == 1 ? ttiom::dense::Mode::Decode : ttiom::dense::Mode::Prefill,
                    .tokens = ids.subspan(static_cast<std::size_t>(pos), static_cast<std::size_t>(n_rows)),
                    .start_pos = pos,
                    .logits = ttiom::dense::Logits::None};
                prog->tables({&step, 1});
                prog->write_tables(0);
                r.session_state().gdn->reset(0);
                const t::HostTensor<float> x = g.rows(kL, "attn.x", pos, n_rows);
                write_padded(prog->buffers().attn_x, x);
                mirror_attn_x_l1(prog->buffers());
                write_padded(prog->buffers().attn_x32, x);

                GdnCapture cap;
                cap.x_bf16.resize(static_cast<std::size_t>(n_rows) * t::kDim);
                for (std::size_t i = 0; i < cap.x_bf16.size(); ++i) {
                    cap.x_bf16[i] = static_cast<float>(bfloat16(x.data[i]));
                }
                struct PtSink final : ttiom::dense::PointSink {
                    explicit PtSink(GdnCapture* c_in) : c(c_in) {}
                    GdnCapture* c;
                    void step_begin(const ttiom::dense::Step&) override {}
                    bool runs_layer(int) const override { return true; }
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
                        if (name == "gdn.qkv") {
                            grab(c->qkv, 8192U);
                        } else if (name == "gdn.z") {
                            grab(c->z, 4096U);
                        } else if (name == "gdn.a") {
                            grab(c->a, 32U);
                        } else if (name == "gdn.b") {
                            grab(c->b, 32U);
                        } else if (name == "gdn.normed") {
                            grab(c->normed, 4096U);
                        }
                    }
                    void step_end() override {}
                } sink(&cap);
                if (capture_pts) {
                    senv.points = &sink;
                }
                prog->slots().gdn->run(kL);
                finish();
                cap.y = t::read_floats(prog->buffers().attn_y);
                cap.y.resize(static_cast<std::size_t>(n_rows) * t::kDim);
                return cap;
            };

            const auto check_against_bfp8_ref = [&](const GdnCapture& cap, std::span<const std::uint32_t> row_ids) {
                const auto ref_qkv = bref::matmul_rows_fp64(cap.x_bf16, w_qkv_bfp8, row_ids, 2048U, 8192U);
                const auto ref_z = bref::matmul_rows_fp64(cap.x_bf16, w_z_bfp8, row_ids, 2048U, 4096U);
                const auto ref_out = bref::matmul_rows_fp64(cap.normed, w_out_bfp8, row_ids, 4096U, 2048U);
                // Op test bounds: test_gdn_proj.cpp (Bfp8B HiFi2 <= 1e-2, HiFi4 <= 4e-3) & test_dense_stream.cpp (<
                // 5e-3).
                CHECK(bref::rel_l2(bref::gather_rows(cap.qkv, row_ids, 8192U, 8192U), ref_qkv) <= 1e-2);
                CHECK(bref::rel_l2(bref::gather_rows(cap.z, row_ids, 4096U, 4096U), ref_z) <= 4e-3);
                CHECK(bref::rel_l2(bref::gather_rows(cap.y, row_ids, 2048U, 2048U), ref_out) <= 5e-3);
            };

            const GdnCapture ref_d = run_step(*ref_rec, t::kDecodeR, 64, 1, true);
            const GdnCapture got_d = run_step(*rec, t::kDecodeR, 64, 1, true);
            const std::array<std::uint32_t, 1> d_rows{0U};
            check_against_bfp8_ref(got_d, d_rows);
            // Mixed-fidelity GDN must leave a/b outputs bitwise identical to BF16 HiFi4!
            REQUIRE(got_d.a.size() == 32U);
            REQUIRE(ref_d.a.size() == 32U);
            CHECK(bitwise(got_d.a, ref_d.a));
            CHECK(bitwise(got_d.b, ref_d.b));

            // Chunk Step (R=64): verify rows across tile boundaries against independent packed-weight FP64 ref.
            const GdnCapture got_c = run_step(*rec, 64, 0, 64, true);
            const std::array<std::uint32_t, 4> c_rows{0U, 1U, 31U, 63U};
            check_against_bfp8_ref(got_c, c_rows);

            // Eager == trace replay bitwise with zero replay allocations on fused decode.
            if (fuse_mode == "proj,gates,norm") {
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
                mirror_attn_x_l1(prog->buffers());
                rec->session_state().gdn->reset(0);
                prog->slots().gdn->run(kL);  // warm-up
                rec->session_state().gdn->reset(0);
                prog->slots().gdn->run(kL);
                finish();
                const std::vector<float> eager = t::read_floats(prog->buffers().attn_y);
                rec->session_state().gdn->reset(0);
                const ttnn::MeshTraceId tid = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
                prog->slots().gdn->run(kL);
                trace::end_trace_capture(&device(), tid, ttnn::QueueId(0));
                rec->session_state().gdn->reset(0);
                const auto replay = ttiom::test::dense::graph_peak(
                    device(), [&] { trace::execute_trace(&device(), tid, ttnn::QueueId(0), false); });
                CHECK(replay.buffer_allocations == 0);
                finish();
                CHECK(bitwise(t::read_floats(prog->buffers().attn_y), eager));
                trace::release_trace(&device(), tid);
            }
        }
    }

    TEST_CASE("gdn: qwen4.dense_lossy dispatches mixed fidelity on BankOrder without altering a/b or unselected z") {
        constexpr int kL = 0;
        const ttiom::GgufSet& gguf = fixture().gguf();
        const t::Golden g = t::Golden::open("s1");
        const std::span<const std::int32_t> ids(g.tokens());

        auto run_gdn = [&](const std::string& lossy, const std::string& fid) {
            ttiom::dense::Config cfg;
            cfg.context_length = 4096;
            cfg.chunk_tokens = 128;
            cfg.sessions = 1;
            cfg.gdn_fuse = "proj,gates,norm";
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
            CHECK(w.plan("layers.0.linear_attn.in_proj_a.weight").logical == ttiom::dense::LogicalFormat::Bf16);
            CHECK(w.plan("layers.0.linear_attn.in_proj_b.weight").logical == ttiom::dense::LogicalFormat::Bf16);
            CHECK(w.plan("layers.0.linear_attn.out_proj.weight").layout.kind == ttiom::dense::LayoutKind::BankOrder);

            ttiom::dense::ShapeEnv senv{.device = device(), .R = t::kDecodeR, .config = cfg, .rows = 1, .step = 1};
            auto prog = rec.program(senv);
            const ttiom::dense::Step step{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = ids.subspan(0, 1),
                .start_pos = 0,
                .logits = ttiom::dense::Logits::None};
            prog->tables({&step, 1});
            prog->write_tables(0);
            rec.session_state().gdn->reset(0);
            const auto& sh = prog->buffers().attn_x.logical_shape();
            const auto src = g.rows(kL, "attn.x", 64, 1);
            std::vector<bfloat16> v(static_cast<std::size_t>(sh[-2]) * sh[-1], bfloat16(0.0f));
            for (std::size_t i = 0; i < std::min(v.size(), src.data.size()); ++i) {
                v[i] = bfloat16(src.data[i]);
            }
            ttnn::copy_to_device(
                ttnn::Tensor::from_vector(v, q::spec(sh, ttnn::DataType::BFLOAT16), nullptr), prog->buffers().attn_x);
            mirror_attn_x_l1(prog->buffers());
            prog->slots().gdn->run(kL);
            finish();
            struct Out {
                std::vector<float> y;
                ttiom::dense::MatrixPlan qkv, z, out;
            };
            return Out{
                .y = t::read_floats(prog->buffers().attn_y),
                .qkv = w.plan("layers.0.linear_attn.in_proj_qkv.weight"),
                .z = w.plan("layers.0.linear_attn.in_proj_z.weight"),
                .out = w.plan("layers.0.linear_attn.out_proj.weight")};
        };

        const auto ord = run_gdn("gdn_qkv,gdn_z,gdn_out", "");
        const auto mix = run_gdn("gdn_qkv,gdn_z,gdn_out", "gdn_qkv=hifi2,gdn_out=hifi2");
        CHECK(ord.qkv.logical == ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(ord.qkv.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(ord.z.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(ord.out.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(mix.qkv.fidelity == ttiom::dense::Fidelity::HiFi2);
        CHECK(mix.z.fidelity == ttiom::dense::Fidelity::HiFi4);
        CHECK(mix.out.fidelity == ttiom::dense::Fidelity::HiFi2);
        CHECK_FALSE(bitwise(ord.y, mix.y));
    }

    TEST_CASE("gdn: gdn_reads_l1 opt-in matrix, DRAM-poison proof, and mixed-fidelity single-call bitwise Exact") {
        // 1. Opt-in matrix: gdn_reads_l1 is true iff R == 32 && gr_fused && fuse_.proj.
        {
            t::Fixture& f_def = fixture();
            t::Driver d_def(f_def, "s1", kLayer);
            CHECK(d_def.program(t::kDecodeR).buffers().handoff.gdn_reads_l1);
            CHECK_FALSE(d_def.program(t::kChunkR).buffers().handoff.gdn_reads_l1);

            t::Fixture& f_noproj = fixture(std::string("gates,norm"));
            t::Driver d_noproj(f_noproj, "s1", kLayer);
            CHECK_FALSE(d_noproj.program(t::kDecodeR).buffers().handoff.gdn_reads_l1);

            t::Fixture& f_unfused =
                t::Fixture::get({.layers = {kLayer}, .precision = std::nullopt, .top = false, .gr_fused = false});
            t::Driver d_unfused(f_unfused, "s1", kLayer);
            CHECK_FALSE(d_unfused.program(t::kDecodeR).buffers().handoff.gdn_reads_l1);

            // 2. DRAM-poison proof: with gdn_reads_l1 == true, poisoning DRAM attn_x does not alter any GDN output.
            const t::Golden& g = d_def.golden();
            const std::vector<std::int32_t> id1{g.tokens().at(64)};
            const ttiom::dense::Step dec1{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = id1,
                .start_pos = 64,
                .logits = ttiom::dense::Logits::Last};
            const std::vector<std::string> pts = {"gdn.qkv", "gdn.z", "gdn.a", "gdn.b", "attn.y"};

            restore(f_unfused, g, 0, 64);
            const auto ref_cap =
                d_unfused.run_step(dec1, t::kDecodeR, pts, [&](t::StepContext& c) { gdn_call(c, q::GdnVariant::A); });

            restore(f_def, g, 0, 64);
            const t::HostTensor<float> poison{{1, t::kDim}, std::vector<float>(t::kDim, -999.0f)};
            const auto l1_cap = d_def.run_step(dec1, t::kDecodeR, pts, [&](t::StepContext& c) {
                q::Buffers& b = c.program.buffers();
                REQUIRE(b.handoff.gdn_reads_l1);
                REQUIRE(b.attn_x_l1.has_value());
                c.write(b.attn_x, "attn.x");
                mirror_attn_x_l1(b);
                c.write(b.attn_x, poison);  // poison DRAM attn_x after mirroring to L1
                c.program.slots().gdn->run(c.layer);
                c.point("attn.y", b.attn_y);
            });

            for (const std::string& pt : pts) {
                CAPTURE(pt);
                CHECK(bitwise(l1_cap.at(pt).values, ref_cap.at(pt).values));
            }
        }

        // 3. Mixed-fidelity single-call (qkv=hifi2, z=hifi2, a/b=bf16 hifi4): L1 path matches DRAM path bitwise.
        {
            const ttiom::GgufSet& gguf = fixture().gguf();
            const t::Golden g = t::Golden::open("s1");
            const std::span<const std::int32_t> ids(g.tokens());

            auto run_mix = [&](bool gr_fused) {
                ttiom::dense::Config cfg;
                cfg.context_length = 4096;
                cfg.chunk_tokens = 128;
                cfg.sessions = 1;
                cfg.gdn_fuse = "proj,gates,norm";
                cfg.gr_fused = gr_fused;
                cfg.dense_stream = true;
                cfg.dense_lossy = "gdn_qkv,gdn_z,gdn_out";
                cfg.dense_lossy_fidelity = "gdn_qkv=hifi2,gdn_z=hifi2,gdn_out=hifi2";
                q::RecipeOptions ropts;
                ropts.layers = std::vector<int>{kLayer};
                ropts.top = false;
                ropts.allocate_state = true;
                q::Recipe rec(gguf, cfg, q::Precision{true, true, true, true}, std::move(ropts));
                ttiom::dense::MemoryReport rep;
                const ttiom::dense::Context ctx{.device = device(), .gguf = &gguf};
                rec.load(ctx, rep);

                ttiom::dense::ShapeEnv senv{.device = device(), .R = t::kDecodeR, .config = cfg, .rows = 1, .step = 1};
                auto prog = rec.program(senv);
                CHECK(prog->buffers().handoff.gdn_reads_l1 == gr_fused);
                const ttiom::dense::Step step{
                    .mode = ttiom::dense::Mode::Decode,
                    .tokens = ids.subspan(64, 1),
                    .start_pos = 64,
                    .logits = ttiom::dense::Logits::None};
                prog->tables({&step, 1});
                prog->write_tables(0);
                rec.session_state().gdn->reset(0);

                const auto& sh = prog->buffers().attn_x.logical_shape();
                const auto src = g.rows(kLayer, "attn.x", 64, 1);
                std::vector<bfloat16> v(static_cast<std::size_t>(sh[-2]) * sh[-1], bfloat16(0.0f));
                for (std::size_t i = 0; i < std::min(v.size(), src.data.size()); ++i) {
                    v[i] = bfloat16(src.data[i]);
                }
                ttnn::copy_to_device(
                    ttnn::Tensor::from_vector(v, q::spec(sh, ttnn::DataType::BFLOAT16), nullptr),
                    prog->buffers().attn_x);
                mirror_attn_x_l1(prog->buffers());

                std::map<std::string, std::vector<float>> out;
                struct Sink final : ttiom::dense::PointSink {
                    explicit Sink(std::map<std::string, std::vector<float>>* d) : dst(d) {}
                    std::map<std::string, std::vector<float>>* dst;
                    void step_begin(const ttiom::dense::Step&) override {}
                    bool runs_layer(int) const override { return true; }
                    void at_point(
                        std::string_view name,
                        int,
                        ttnn::Tensor& ten,
                        int rows,
                        const ttiom::dense::PointMap*) override {
                        auto vals = t::read_floats(ten);
                        const std::size_t cols = vals.size() / 32U;
                        vals.resize(static_cast<std::size_t>(rows) * cols);
                        (*dst)[std::string(name)] = std::move(vals);
                    }
                    void step_end() override {}
                } sink{&out};
                senv.points = &sink;
                prog->slots().gdn->run(kLayer);
                finish();
                auto y = t::read_floats(prog->buffers().attn_y);
                y.resize(t::kDim);
                out["attn.y"] = std::move(y);
                return out;
            };

            const auto dram_out = run_mix(false);
            const auto l1_out = run_mix(true);
            for (const char* pt : {"gdn.qkv", "gdn.z", "gdn.a", "gdn.b", "attn.y"}) {
                CAPTURE(pt);
                CHECK(bitwise(l1_out.at(pt), dram_out.at(pt)));
            }
        }
    }

    TEST_CASE(
        "WeightMatmul: BankOrder bfp8_b Direct16c exposes WIDTH_SHARDED L1 x_memory_config and run_sharded parity") {
        const ttiom::GgufSet& gguf = fixture().gguf();
        const auto info = ttiom::ops::dense_stream_device_info(device());
        const auto expected_mc = ttiom::ops::qsa_out_gate_l1_memory_config(info);

        ttiom::dense::Config cfg;
        cfg.context_length = 4096;
        cfg.chunk_tokens = 128;
        cfg.sessions = 1;
        cfg.gdn_fuse = "proj,gates,norm";
        cfg.qsa_fused = true;
        cfg.dense_stream = true;
        cfg.dense_lossy = "gdn_out,qsa_o";
        cfg.dense_lossy_fidelity = "gdn_out=hifi2,qsa_o=hifi2";
        q::RecipeOptions ropts;
        ropts.layers = std::vector<int>{0, 3};  // layer 0 = GDN, layer 3 = QSA
        ropts.top = false;
        ropts.allocate_state = false;
        q::Recipe rec(gguf, cfg, q::Precision{true, true, true, true}, std::move(ropts));
        ttiom::dense::MemoryReport rep;
        const ttiom::dense::Context ctx{.device = device(), .gguf = &gguf};
        rec.load(ctx, rep);

        ttiom::dense::ShapeEnv senv{.device = device(), .R = t::kDecodeR, .config = cfg, .rows = 1, .step = 1};
        auto prog = rec.program(senv);
        q::StepTables tables(device(), t::kDecodeR);
        q::StageEnv env{
            .device = device(),
            .args = rec.args(),
            .weights = rec.weights(),
            .options = rec.options(),
            .buffers = prog->buffers(),
            .tables = tables,
            .R = t::kDecodeR,
            .precision = rec.precision(),
            .shape = senv,
            .state = rec.session_state(),
            .gr_fused = true,
            .qsa_fused = true,
            .gdn_fuse = q::GdnFuse{.proj = true, .gates = true, .norm = true}};

        const q::WeightMatmul gdn_out_mm(
            env,
            "linear_attn.out_proj.weight",
            &env.weight(0, "linear_attn.out_proj.weight"),
            tt::tt_metal::MathFidelity::HiFi4,
            ttnn::DataType::FLOAT32,
            ttnn::DataType::BFLOAT16);
        REQUIRE(gdn_out_mm.is_sharded());
        CHECK(gdn_out_mm.x_memory_config() == expected_mc);

        const q::WeightMatmul qsa_o_mm(
            env,
            "self_attn.o_proj.weight",
            &env.weight(3, "self_attn.o_proj.weight"),
            tt::tt_metal::MathFidelity::HiFi4,
            ttnn::DataType::FLOAT32,
            ttnn::DataType::FLOAT32);
        REQUIRE(qsa_o_mm.is_sharded());
        CHECK(qsa_o_mm.x_memory_config() == expected_mc);

        // Verify bitwise parity between run (DRAM) and run_sharded (L1 WIDTH_SHARDED) across M_live = 1..4.
        std::mt19937 rng(4600);
        std::normal_distribution<float> dist(0.0f, 0.25f);
        std::vector<float> x_vals(32U * 4096U);
        std::vector<bfloat16> x_bf16_vals(32U * 4096U);
        for (std::size_t i = 0; i < x_vals.size(); ++i) {
            x_vals[i] = dist(rng);
            x_bf16_vals[i] = bfloat16(x_vals[i]);
        }
        const ttnn::Tensor x_f32_dram = ttnn::Tensor::from_vector(
            x_vals, q::spec(ttnn::Shape({1, 1, 32, 4096}), ttnn::DataType::FLOAT32), &device());
        const ttnn::Tensor x_bf16_dram = ttnn::Tensor::from_vector(
            x_bf16_vals, q::spec(ttnn::Shape({1, 1, 32, 4096}), ttnn::DataType::BFLOAT16), &device());
        const ttnn::Tensor x_f32_l1 = ttnn::to_memory_config(x_f32_dram, expected_mc);
        const ttnn::Tensor x_bf16_l1 = ttnn::to_memory_config(x_bf16_dram, expected_mc);

        for (const int m : {1, 2, 3, 4}) {
            senv.rows = m;
            ttnn::Tensor y_ref = q::scratch(env, 2048, ttnn::DataType::FLOAT32);
            ttnn::Tensor y_l1 = q::scratch(env, 2048, ttnn::DataType::FLOAT32);
            gdn_out_mm.run(0, x_bf16_dram, env.weight(0, "linear_attn.out_proj.weight"), y_ref);
            gdn_out_mm.run_sharded(0, x_bf16_l1, env.weight(0, "linear_attn.out_proj.weight"), y_l1);
            finish();
            auto ref_v = t::read_floats(y_ref);
            auto l1_v = t::read_floats(y_l1);
            ref_v.resize(static_cast<std::size_t>(m) * 2048U);
            l1_v.resize(static_cast<std::size_t>(m) * 2048U);
            CHECK(bitwise(l1_v, ref_v));

            qsa_o_mm.run(3, x_f32_dram, env.weight(3, "self_attn.o_proj.weight"), y_ref);
            qsa_o_mm.run_sharded(3, x_f32_l1, env.weight(3, "self_attn.o_proj.weight"), y_l1);
            finish();
            ref_v = t::read_floats(y_ref);
            l1_v = t::read_floats(y_l1);
            ref_v.resize(static_cast<std::size_t>(m) * 2048U);
            l1_v.resize(static_cast<std::size_t>(m) * 2048U);
            CHECK(bitwise(l1_v, ref_v));
        }
    }
}  // TEST_SUITE

TEST_SUITE("full") {
    TEST_CASE("gdn: s1 layer 0 F1 and F2 variant A at \"\" (unfused legacy gdn_fuse)") {
        golden_f2(q::GdnVariant::A, std::string(""));
        golden_f1(q::GdnVariant::A, std::string(""));
    }

    TEST_CASE(
        "gdn: breadth s1 layers 0 1 2 38 in F1 F2 F3, variants A (and B when !proj), every point and both states; "
        "fused against phased in each chunk call") {
        t::Fixture& f = breadth();
        const std::vector<q::GdnVariant> variants =
            (f.recipe().gdn_fuse().proj || f.config().dense_stream)
                ? std::vector<q::GdnVariant>{q::GdnVariant::A}
                : std::vector<q::GdnVariant>{q::GdnVariant::A, q::GdnVariant::B};
        Tally tally;
        for (const int layer : kS1Layers) {
            for (const q::GdnVariant variant : variants) {
                CAPTURE(layer);
                const std::string variant_name = name(variant);
                CAPTURE(variant_name);
                t::Driver d(f, "s1", layer);
                use_variant(d, variant);
                ConfigCheck check(f, tally);
                golden_s1(d, f, f1(), kEndsChunk, variant, "s1 F1", &check);
                golden_s1(d, f, f2(), kEnds32, variant, "s1 F2", &check);
                golden_s1(d, f, f3(), kEnds32, variant, "s1 F3", &check);
            }
        }
        tally.finish("s1 F1 and F3");
    }

    TEST_CASE("gdn: breadth s1 layer 0 F1 at chunk R 1024, variants A (and B when !proj); fused against phased") {
        t::Fixture& f = breadth();
        const std::vector<q::GdnVariant> variants =
            (f.recipe().gdn_fuse().proj || f.config().dense_stream)
                ? std::vector<q::GdnVariant>{q::GdnVariant::A}
                : std::vector<q::GdnVariant>{q::GdnVariant::A, q::GdnVariant::B};
        Tally tally;
        for (const q::GdnVariant variant : variants) {
            const std::string variant_name = name(variant);
            CAPTURE(variant_name);
            t::Driver d(f, "s1", kLayer);
            d.chunk_R = 1024;
            use_variant(d, variant);
            ConfigCheck check(f, tally);
            golden_s1(d, f, f1(), kEndsChunk, variant, "s1 F1 R 1024", &check);
        }
        tally.finish("s1 F1 at R 1024");
    }

    TEST_CASE(
        "gdn: breadth l1 all 30 GDN layers from state 2496, Chunk at R 2048 and 8 decode steps, variants A (and B "
        "when !proj); fused against phased") {
        t::Fixture& f = breadth();
        const std::vector<q::GdnVariant> variants =
            (f.recipe().gdn_fuse().proj || f.config().dense_stream)
                ? std::vector<q::GdnVariant>{q::GdnVariant::A}
                : std::vector<q::GdnVariant>{q::GdnVariant::A, q::GdnVariant::B};
        Tally tally;
        const t::Schedule s{
            .from_state = 2496, .segments = {{t::Shape::Chunk, 2496, 2560}, {t::Shape::Decode, 2560, 2568}}};
        const std::vector<std::string> compare = {"attn.y"};
        for (const q::GdnVariant variant : variants) {
            for (const int layer : gdn_layers()) {
                CAPTURE(layer);
                const std::string variant_name = name(variant);
                CAPTURE(variant_name);
                t::Driver d(f, "l1", layer);
                d.chunk_R = kLongR;
                use_variant(d, variant);
                ConfigCheck check(f, tally);
                const t::Golden& g = d.golden();
                d.on_start_state = [&](std::int64_t R) { restore(f, g, 0, R, layer); };
                std::vector<std::int64_t> checked;
                const auto got = d.run(s, compare, [&](t::StepContext& c) {
                    gdn_call(c, variant, &check, "l1");
                    const std::int64_t end = c.first + c.rows;
                    if (end == 2560 || end == 2568) {
                        const t::Phase phase =
                            c.step.mode == ttiom::dense::Mode::Decode ? t::Phase::Decode : t::Phase::Prefill;
                        check_states(d, f, 0, end, phase, std::string("l1 variant ") + name(variant));
                        checked.push_back(end);
                    }
                });
                CHECK(checked == std::vector<std::int64_t>{2560, 2568});
                t::expect_compared(d, got, s, compare);
            }
        }
        tally.finish("l1 at R 2048");
    }

    TEST_CASE("gdn: one layer at R 2048: transient peak below the reserve; times at 2048 and 32 rows") {
        namespace tr = ttnn::transformer;
        namespace trace = ttnn::operations::trace;
        using Clock = std::chrono::steady_clock;
        t::Fixture& f = breadth();
        t::Driver d(f, "l1", kLayer);
        const t::Golden& g = d.golden();
        const auto median_ms = [](const std::function<void()>& prepare, const std::function<void()>& timed) {
            std::vector<double> ms;
            for (int i = 0; i < 5; ++i) {
                prepare();
                finish();
                const Clock::time_point t0 = Clock::now();
                timed();
                finish();
                ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
            std::sort(ms.begin(), ms.end());
            return ms[2];
        };

        // The chunk shape, points off: l1 Chunk [2496, 2560) from state/2496 (64 valid rows, 1,984 padding rows).
        q::Program& chunk = d.program(kLongR);
        ttiom::dense::ShapeEnv& chunk_env = d.env(kLongR);
        d.run_step(ChunkRows(g, 0, 2496, 64).step(), kLongR, {}, [&](t::StepContext& c) {
            c.write(chunk.buffers().attn_x, "attn.x");
            ttiom::dense::PointSink* sink = chunk_env.points;
            chunk_env.points = nullptr;
            const auto prepare = [&] { restore(f, g, 0, 2496); };
            const auto run = [&] { chunk.slots().gdn->run(kLayer); };
            prepare();
            run();  // warm-up: compiles the programs
            prepare();
            finish();
            const ttiom::test::dense::GraphPeak peak = ttiom::test::dense::graph_peak(device(), run);
            constexpr long long kReserve = 600LL << 20;  // cache.reserve_mib's default (arch § 4.3)
            MESSAGE(
                "GDN layer 0 chunk at R " << kLongR << " (the default stage): transient DRAM peak "
                                          << peak.dram_peak_bytes << " B (" << peak.dram_peak_bytes / double(1 << 20)
                                          << " MiB; reserve " << kReserve << " B), " << peak.buffer_allocations
                                          << " buffer allocations, L1 peak " << peak.l1_peak_bytes << " B");
            CHECK(peak.dram_peak_bytes < kReserve);
            for (const auto& [config_name, config] :
                 {std::pair<std::string, tr::ChunkGdnProgramConfig>{"phased", tr::ChunkGdnPhasedProgramConfig{}},
                  {"fused", tr::ChunkGdnFusedProgramConfig{}}}) {
                std::unique_ptr<q::Stage> stage = q::make_gdn(chunk.env(), q::GdnVariant::A, {.config = config});
                prepare();
                stage->run(kLayer);  // warm-up
                const double ms = median_ms(prepare, [&] { stage->run(kLayer); });
                MESSAGE(
                    "GDN layer 0 chunk at R " << kLongR << ", variant A, " << config_name
                                              << " config, eager: median of 5 " << ms << " ms");
            }
            chunk_env.points = sink;
        });

        // The 32-row shape, points off, by trace replay: a 32-row step of one Session and a 1-row decode.
        q::Program& rows32 = d.program(t::kDecodeR);
        ttiom::dense::ShapeEnv& rows32_env = d.env(t::kDecodeR);
        const ChunkRows rows32_step(g, 0, 2496, 32);  // owns the step's ids and Sessions
        const std::vector<std::int32_t> one_id = {g.tokens().at(2496)};
        const ttiom::dense::Step decode{
            .mode = ttiom::dense::Mode::Decode,
            .tokens = one_id,
            .start_pos = 2496,
            .logits = ttiom::dense::Logits::Last};
        for (const auto& [what, step] :
             {std::pair<std::string, ttiom::dense::Step>{"32-row Prefill step", rows32_step.step()},
              {"1-row decode", decode}}) {
            d.run_step(step, t::kDecodeR, {}, [&](t::StepContext& c) {
                c.write(rows32.buffers().attn_x, "attn.x");
                mirror_attn_x_l1(rows32.buffers());
                ttiom::dense::PointSink* sink = rows32_env.points;
                rows32_env.points = nullptr;
                const auto prepare = [&] { restore(f, g, 0, 2496); };
                const auto run = [&] { rows32.slots().gdn->run(kLayer); };
                prepare();
                run();  // warm-up
                const ttnn::MeshTraceId id = trace::begin_trace_capture(&device(), ttnn::QueueId(0));
                run();
                trace::end_trace_capture(&device(), id, ttnn::QueueId(0));
                const double ms =
                    median_ms(prepare, [&] { trace::execute_trace(&device(), id, ttnn::QueueId(0), false); });
                trace::release_trace(&device(), id);
                MESSAGE("GDN layer 0 32-row shape, " << what << ", trace replay: median of 5 " << ms << " ms");
                rows32_env.points = sink;
            });
        }
    }
}  // TEST_SUITE

TEST_SUITE("model") {
    TEST_CASE("model: real UD-Q4_K_XL GDN 2048x12288 qkv+z FP32 oracle bound and BF16 boundary conversion") {
        const char* env_path = std::getenv("TTIOM_Q8_GDN_MODEL");
        const std::filesystem::path model_path =
            (env_path != nullptr && *env_path != '\0')
                ? std::filesystem::path(env_path)
                : std::filesystem::path(
                      "/nfs/s01/qwen4-35b-a3b/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/"
                      "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
        REQUIRE(std::filesystem::exists(model_path));
        const ttiom::GgufSet set(model_path);
        const q::Qwen4Args args = q::Qwen4Args::from_gguf(set);

        q::GgufPlanOptions opts;
        opts.dram_banks = device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        opts.policy = ttiom::dense::parse_dense_policy(false, false, false, true, "", "");
        const ttiom::dense::GgufUploadPlan up = q::qwen4_gguf_plan(set, args, false, opts);
        const auto table = q::dram_sharded_table(ttnn::DataType::BFLOAT16);
        const ttiom::dense::Weights w_q8(device(), set, table, up, std::vector<int>{0}, false);
        REQUIRE(w_q8.plan("layers.0.linear_attn.in_proj_qkv.weight").logical == ttiom::dense::LogicalFormat::Q8Code);
        REQUIRE(w_q8.plan("layers.0.linear_attn.in_proj_z.weight").logical == ttiom::dense::LogicalFormat::Q8Code);

        // Read raw Q8_0 blocks directly from GGUF and apply V-head un-reorder to V (rows 4096..8191 of qkv) and z.
        constexpr std::uint32_t K = 2048U;
        constexpr std::uint32_t N_qkv = 8192U;
        constexpr std::uint32_t N_z = 4096U;
        constexpr std::uint32_t kt = K / 32U;
        constexpr std::size_t row_bytes = std::size_t{kt} * ttiom::ops::kQ8BlockBytes;
        const auto read_raw_rows = [&](std::string_view name, std::uint32_t row_begin, std::uint32_t row_count) {
            const auto st = set.find(name);
            REQUIRE(st.has_value());
            REQUIRE(st->info->type == ttiom::gguf::Type::Q8_0);
            const std::size_t n_bytes = std::size_t{row_count} * row_bytes;
            ttiom::io::AlignedBuffer buf;
            const std::span<const std::byte> view = set.read(
                ttiom::FileRange{st->shard, st->info->offset + std::uint64_t{row_begin} * row_bytes, n_bytes}, buf);
            return std::vector<std::byte>(view.begin(), view.end());
        };
        const auto unreorder_v_rows = [](std::span<const std::byte> src, std::byte* dst) {
            constexpr std::uint32_t nk = 16U;
            constexpr std::uint32_t nv = 32U;
            constexpr std::uint32_t r = nv / nk;
            constexpr std::size_t head_bytes = std::size_t{128U} * row_bytes;
            for (std::uint32_t h = 0; h < nv; ++h) {
                const std::uint32_t g = (h % r) * nk + (h / r);
                std::memcpy(dst + std::size_t{h} * head_bytes, src.data() + std::size_t{g} * head_bytes, head_bytes);
            }
        };
        const bool fused_qkvz = set.find("blk.0.attn_qkv_gate.weight").has_value();
        std::vector<std::byte> raw_qkv =
            read_raw_rows(fused_qkvz ? "blk.0.attn_qkv_gate.weight" : "blk.0.attn_qkv.weight", 0U, N_qkv);
        std::vector<std::byte> raw_qkv_v(std::size_t{4096U} * row_bytes);
        unreorder_v_rows(std::span<const std::byte>(raw_qkv).subspan(std::size_t{4096U} * row_bytes), raw_qkv_v.data());
        std::memcpy(raw_qkv.data() + std::size_t{4096U} * row_bytes, raw_qkv_v.data(), raw_qkv_v.size());

        std::vector<std::byte> raw_z_src = fused_qkvz ? read_raw_rows("blk.0.attn_qkv_gate.weight", N_qkv, N_z)
                                                      : read_raw_rows("blk.0.attn_gate.weight", 0U, N_z);
        std::vector<std::byte> raw_z(std::size_t{N_z} * row_bytes);
        unreorder_v_rows(raw_z_src, raw_z.data());

        // Deterministic BF16 input x [4, 2048] (4 live rows).
        std::vector<bfloat16> x32_bf16(32U * K, bfloat16(0.0f));
        std::vector<float> x4_f32(4U * K);
        for (std::size_t r = 0; r < 4U; ++r) {
            for (std::size_t k = 0; k < K; ++k) {
                const float v = static_cast<float>((static_cast<int>((r * 29U + k * 7U) % 31U) - 15)) * 0.03125f;
                x32_bf16[r * K + k] = bfloat16(v);
                x4_f32[r * K + k] = static_cast<float>(x32_bf16[r * K + k]);
            }
        }
        const ttnn::Tensor x_t = ttnn::Tensor::from_vector(
            x32_bf16, q::spec(ttnn::Shape({1, 1, 32, K}), ttnn::DataType::BFLOAT16), &device());
        const ttnn::Tensor qkv_fp32 = ttnn::zeros(
            ttnn::Shape({1, 1, 32, N_qkv}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::TILE,
            std::ref(device()),
            tt::tt_metal::MemoryConfig{});
        const ttnn::Tensor z_fp32 = ttnn::zeros(
            ttnn::Shape({1, 1, 32, N_z}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::TILE,
            std::ref(device()),
            tt::tt_metal::MemoryConfig{});

        // 1. FP32 outputs for combined 2048x12288 qkv+z against independent raw-Q8_0 dequantized FP32 reference.
        ttiom::ops::Q8CodeMatmulConfig cfg;
        cfg.m_live = 4U;
        cfg.fidelity = tt::tt_metal::MathFidelity::HiFi4;
        ttiom::ops::q8_code_matmul(
            x_t,
            w_q8.at(0, "linear_attn.in_proj_qkv.weight"),
            w_q8.scale_at(0, "linear_attn.in_proj_qkv.weight"),
            qkv_fp32,
            cfg);
        ttiom::ops::q8_code_matmul(
            x_t,
            w_q8.at(0, "linear_attn.in_proj_z.weight"),
            w_q8.scale_at(0, "linear_attn.in_proj_z.weight"),
            z_fp32,
            cfg);
        const std::vector<float> got_qkv = t::read_floats(qkv_fp32);
        const std::vector<float> got_z = t::read_floats(z_fp32);
        const auto ref_qkv = ttiom::test::q8::reference_matmul(raw_qkv, K, N_qkv, x4_f32, 4U);
        const auto ref_z = ttiom::test::q8::reference_matmul(raw_z, K, N_z, x4_f32, 4U);
        const auto chk_qkv = ttiom::test::q8::check_bound(std::span(got_qkv).first(4U * N_qkv), ref_qkv, 4U, N_qkv);
        const auto chk_z = ttiom::test::q8::check_bound(std::span(got_z).first(4U * N_z), ref_z, 4U, N_z);
        MESSAGE(
            "Real UD-Q4_K_XL GDN layer 0 FP32 qkv (2048x8192): failures="
            << chk_qkv.failures << " max_ratio=" << chk_qkv.max_ratio << " max_abs=" << chk_qkv.max_abs);
        MESSAGE(
            "Real UD-Q4_K_XL GDN layer 0 FP32 z (2048x4096):   failures="
            << chk_z.failures << " max_ratio=" << chk_z.max_ratio << " max_abs=" << chk_z.max_abs);
        CHECK(chk_qkv.failures == 0U);
        CHECK(chk_z.failures == 0U);

        // 2. Verify model BF16 boundary conversion separately via fused ops::gdn_proj.
        const ttnn::Tensor qkv_bf16 = ttnn::zeros(
            ttnn::Shape({1, 1, 32, N_qkv}),
            ttnn::DataType::BFLOAT16,
            ttnn::Layout::TILE,
            std::ref(device()),
            tt::tt_metal::MemoryConfig{});
        const ttnn::Tensor z_bf16 = ttnn::zeros(
            ttnn::Shape({1, 1, 32, N_z}),
            ttnn::DataType::BFLOAT16,
            ttnn::Layout::TILE,
            std::ref(device()),
            tt::tt_metal::MemoryConfig{});
        const std::array<ttiom::ops::GdnProjBlock, 2> blocks{{
            {.weight = w_q8.at(0, "linear_attn.in_proj_qkv.weight"),
             .first_col = 0,
             .cols = N_qkv / 32U,
             .out = qkv_bf16,
             .in0_block_w = 0,
             .weight_format = ttiom::ops::WeightFormat::Q8Code,
             .scales = &w_q8.scale_at(0, "linear_attn.in_proj_qkv.weight"),
             .weight_layout = ttiom::ops::GdnProjWeightLayout::BankLocalNMajor},
            {.weight = w_q8.at(0, "linear_attn.in_proj_z.weight"),
             .first_col = 0,
             .cols = N_z / 32U,
             .out = z_bf16,
             .in0_block_w = 0,
             .weight_format = ttiom::ops::WeightFormat::Q8Code,
             .scales = &w_q8.scale_at(0, "linear_attn.in_proj_z.weight"),
             .weight_layout = ttiom::ops::GdnProjWeightLayout::BankLocalNMajor},
        }};
        const std::array<std::uint32_t, 2> ltiles{N_qkv / 32U, N_z / 32U};
        ttiom::ops::gdn_proj(x_t, blocks, tt::tt_metal::MathFidelity::HiFi4, 4U, ltiles);
        const std::vector<float> got_qkv_bf16 = t::read_floats(qkv_bf16);
        const std::vector<float> got_z_bf16 = t::read_floats(z_bf16);
        std::size_t qkv_bf16_diffs = 0;
        for (std::size_t i = 0; i < 4U * N_qkv; ++i) {
            if (static_cast<float>(bfloat16(got_qkv[i])) != got_qkv_bf16[i]) {
                ++qkv_bf16_diffs;
            }
        }
        std::size_t z_bf16_diffs = 0;
        for (std::size_t i = 0; i < 4U * N_z; ++i) {
            if (static_cast<float>(bfloat16(got_z[i])) != got_z_bf16[i]) {
                ++z_bf16_diffs;
            }
        }
        MESSAGE(
            "Real UD-Q4_K_XL GDN BF16 boundary conversion diffs vs bf16(fp32): qkv=" << qkv_bf16_diffs
                                                                                     << " z=" << z_bf16_diffs);
        CHECK(qkv_bf16_diffs == 0U);
        CHECK(z_bf16_diffs == 0U);
    }
}  // TEST_SUITE("model")
