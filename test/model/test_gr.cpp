// SPDX-License-Identifier: Apache-2.0

// Qwen's recipe and program skeleton (GR/SKELETON; src/model/dense/) on $TTIOM_MODEL: a Recipe of
// layers {0, 3} (one GDN, one QSA layer) and the top, loaded once; its weights and memory report, the empty
// SessionState, every slot's placeholder, GR's step tables at R 32 and 512, the chunk sets and StageEnv's weight
// check. GR's stages: test_gr_stages.cpp; the final mix and head: test_gr_head.cpp.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "dense/dram_sharded.hpp"
#include "dense/tilize.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "model/dense/gdn_state.hpp"
#include "model/dense/gguf_weights.hpp"
#include "model/dense/gr.hpp"
#include "model/dense/program.hpp"
#include "model/dense/recipe.hpp"
#include "model/dense/testing.hpp"
#include "model/model.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/memory_report.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/gr_chunk_read.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/row_write.hpp"

namespace {

namespace dense = ttiom::dense;
namespace qwen4 = ttiom::models::qwen4;
using ttiom::test::dense::before_device_close;
using ttiom::test::dense::device;

constexpr int kMissingLayer = 1;

// The recipe of layers {0, 3} and the top, loaded once with no Engram layers, 3 state sets (the R 32 tables case's
// Sessions); released before the device closes.
struct Gr {
    ttiom::GgufSet gguf;
    dense::Config config;
    std::unique_ptr<qwen4::Recipe> recipe;
    dense::MemoryReport report;
};

Gr& gr() {
    static Gr* g = [] {
        auto* s = new Gr{
            .gguf = ttiom::GgufSet(ttiom::test::require_path("TTIOM_MODEL")),
            .config = {},
            .recipe = nullptr,
            .report = {}};
        s->config.sessions = 3;
        s->recipe = std::make_unique<qwen4::Recipe>(
            s->gguf,
            s->config,
            qwen4::Precision{},
            qwen4::RecipeOptions{.layers = std::vector<int>{0, 3}, .top = true});
        const dense::Context ctx{
            .device = device(),
            .decode_rows = 32,
            .chunk_tokens = s->config.chunk_tokens,
            .upload = {},
            .upload_sharded = {},
            .gguf = &s->gguf};
        s->recipe->load(ctx, s->report);
        before_device_close([s] { delete s; });
        return s;
    }();
    return *g;
}

// One shape's program over the shared recipe.
struct Shape {
    dense::ShapeEnv env;
    std::unique_ptr<qwen4::Program> program;

    explicit Shape(int R) :
        env{.device = device(), .R = R, .config = gr().config}, program(gr().recipe->program(env)) {}
    qwen4::Program& qwen() { return *program; }
};

std::string logic_error_of(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::logic_error& e) {
        return e.what();
    }
    return "";
}

std::vector<std::uint32_t> read(const ttnn::Tensor& t) { return t.to_vector<std::uint32_t>(); }

// positions: start + i for rows rows (or the given ones), then zeros; head_row: 0 at the last row, skip elsewhere;
// live_rows: the step's valid row count.
void check_tables(Shape& s, int chunk, const std::vector<std::uint32_t>& want_positions) {
    qwen4::StepTables& t = s.qwen().env().tables;
    std::vector<std::uint32_t> positions(static_cast<std::size_t>(s.env.R), 0);
    std::copy(want_positions.begin(), want_positions.end(), positions.begin());
    std::vector<std::uint32_t> head(static_cast<std::size_t>(s.env.R), ttiom::ops::skip_row);
    head[want_positions.size() - 1] = 0;
    const std::vector<std::uint32_t> live{static_cast<std::uint32_t>(want_positions.size())};
    CAPTURE(chunk);
    CHECK(read(t.tensor("positions")) == positions);
    CHECK(read(t.tensor("head_row")) == head);
    CHECK(read(t.tensor("live_rows")) == live);
}

std::vector<std::uint32_t> iota(std::uint32_t first, std::uint32_t n) {
    std::vector<std::uint32_t> v(n);
    std::iota(v.begin(), v.end(), first);
    return v;
}

}  // namespace

TEST_CASE("load: layers {0, 3} but their Engram projections, the mixer and lm_head in chunks; no token_embd.weight") {
    const Gr& g = gr();
    const dense::Weights& w = g.recipe->weights();
    const dense::ds::Device facts = dense::ds::device_facts(device());
    const bool shared_bank_order = g.recipe->shared_expert_layout() != "off" && g.recipe->args().hidden_size == 2048 &&
                                   g.recipe->args().shared_expert_intermediate_size == 512 && facts.banks == 8U;
    qwen4::GgufPlanOptions plan_opts;
    plan_opts.gr_fused = g.recipe->gr_fused();
    plan_opts.qsa_fused = g.recipe->qsa_fused();
    plan_opts.gdn_proj = g.recipe->gdn_fuse().proj;
    plan_opts.gdn_norm = g.recipe->gdn_fuse().norm;
    plan_opts.dram_banks = facts.banks;
    plan_opts.dram_cores = facts.cores;
    plan_opts.dense_stream_device = ttiom::ops::dense_stream_device_info(device());
    plan_opts.precision = g.recipe->precision();
    plan_opts.policy.stream = g.config.dense_stream;
    plan_opts.shared_expert_bank_order = shared_bank_order;
    const dense::GgufUploadPlan plan = qwen4::qwen4_gguf_plan(g.gguf, g.recipe->args(), false, plan_opts);
    std::size_t uploaded = 0, bytes = 0;
    const auto table = qwen4::dram_sharded_table_for(
        ttnn::DataType::BFLOAT16,
        g.recipe->gr_fused(),
        g.recipe->gdn_fuse().proj,
        g.recipe->qsa_fused(),
        shared_bank_order);
    const auto tile_bytes = [](ttnn::DataType dtype) -> std::size_t {
        return dtype == ttnn::DataType::FLOAT32 ? 4096U : 2048U;
    };
    // A table weight's bytes as loaded: N padded to the plan's (one chunk); it is width-sharded in DRAM.
    const auto loaded_bytes = [&](const dense::GgufTensorSpec& spec, std::string_view key, const ttnn::Tensor& d) {
        if (spec.device_spec) {
            const tt::tt_metal::TensorSpec expected_spec = spec.device_spec(device());
            CHECK(d.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM);
            CHECK(d.logical_shape() == expected_spec.logical_shape());
            return static_cast<std::size_t>(spec.plan.padded_bytes);
        }
        const std::size_t r_tiles = (spec.rows + 31U) / 32U;
        const std::size_t c_tiles = (spec.cols + 31U) / 32U;
        const dense::ds::Entry* e = dense::ds::entry(table, key);
        if (e == nullptr) {
            CHECK_FALSE(d.memory_config().is_sharded());
            return r_tiles * c_tiles * tile_bytes(spec.dtype);
        }
        const dense::ds::Plan p = dense::ds::plan(*e, spec.rows, spec.cols, facts, spec.dtype);
        CHECK(d.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED);
        CHECK(d.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM);
        CHECK(d.logical_shape()[-1] == p.chunk_tiles * 32);
        return r_tiles * (std::size_t{p.chunk_tiles} * p.chunks) * tile_bytes(spec.dtype);
    };
    std::size_t sharded = 0;
    for (const dense::GgufTensorSpec& spec : plan.tensors) {
        CAPTURE(spec.internal_name);
        if (const auto layer = dense::pack_layer(spec.internal_name)) {
            const bool want = (layer->first == 0 || layer->first == 3);
            if (want) {
                REQUIRE_NOTHROW((void)w.at(layer->first, layer->second));
                ++uploaded;
                bytes += loaded_bytes(spec, layer->second, w.at(layer->first, layer->second));
                sharded += dense::ds::entry(table, layer->second) != nullptr ? 1 : 0;
            } else {
                CHECK_THROWS_AS((void)w.at(layer->first, layer->second), std::out_of_range);
            }
        } else if (spec.internal_name.starts_with("hyper_connection_mixer.")) {
            REQUIRE_NOTHROW((void)w.top(spec.internal_name));
            ++uploaded;
            bytes += loaded_bytes(spec, spec.internal_name, w.top(spec.internal_name));
            sharded += dense::ds::entry(table, spec.internal_name) != nullptr ? 1 : 0;
        } else if (spec.internal_name == "lm_head.weight") {
            const dense::ds::Entry* e = dense::ds::entry(table, spec.internal_name);
            REQUIRE(e != nullptr);
            const dense::ds::Plan p = dense::ds::plan(*e, spec.rows, spec.cols, facts, spec.dtype);
            const auto chunks = w.top_chunks(spec.internal_name);
            REQUIRE(chunks.size() == e->chunks);
            CHECK(chunks.size() == qwen4::head_chunks(ttnn::DataType::BFLOAT16));
            for (const ttnn::Tensor& c : chunks) {
                CHECK(c.dtype() == spec.dtype);
                CHECK(c.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED);
                CHECK(c.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM);
                CHECK(c.logical_shape()[-1] == p.chunk_tiles * 32);
            }
            ++uploaded;
            bytes += ((spec.rows + 31U) / 32U) * (std::size_t{p.chunk_tiles} * p.chunks) * tile_bytes(spec.dtype);
        } else {
            FAIL("unexpected plan tensor: " << spec.internal_name);
        }
    }
    CHECK_THROWS_AS((void)w.top("token_embd.weight"), std::out_of_range);
    CHECK_THROWS_AS((void)w.top("embed.weight"), std::out_of_range);
    CHECK(w.size() == uploaded);
    // Layer 0 (GDN): GR down ×2, in_proj_qkv (when gdn_fuse.proj), out_proj, in_proj_z, plus the Shared Expert's 3
    // when not packed in bank-local order; layer 3 (QSA): GR down ×2, o, k, v, the indexer, plus the Shared Expert's 3
    // when not packed in bank-local order; the mixer's down. Every table Entry but lm_head.
    const int shared_sharded = shared_bank_order ? 0 : 3;
    const int gdn_sharded = (g.recipe->gdn_fuse().proj ? 5 : 4) + shared_sharded;
    const int qsa_sharded = 6 + shared_sharded;
    CHECK(sharded == gdn_sharded + qsa_sharded + 1);
    CHECK(w.has_layer(0));
    CHECK(w.has_layer(3));
    CHECK_FALSE(w.has_layer(kMissingLayer));
    CHECK(w.has_top());
    CAPTURE(bytes);
    CHECK(std::abs(static_cast<double>(g.report.weights) - static_cast<double>(bytes)) <= bytes * 0.001);
}

TEST_CASE("SessionState: the GDN and QSA parts; without the Engram, KV I/O throws naming it") {
    qwen4::SessionState& s = gr().recipe->session_state();
    // Layer 0 is GDN: GdnState of all 30 layers; layer 3 is QSA: QsaState of all 10 at the fixture's C 131,072 and the
    // key's default bfp8_b (QSA/STATE's host bytes form, T = 4 tail slots); no Engram.
    constexpr std::size_t kQsaBytes = 1'470'648'320;
    CHECK(s.gdn != nullptr);
    CHECK(s.engram == nullptr);
    REQUIRE(s.qsa != nullptr);
    CHECK(s.qsa->bytes_per_session() == kQsaBytes);
    CHECK(s.bytes_per_session() == qwen4::GdnState::kBytesPerSet + kQsaBytes);
    // The sets' bytes plus GDN's reset sources (2.3 MB allocated) and, at 3 sets, each GDN layer's 9 conv rows rounded
    // up to two rows in each of the 8 DRAM banks (30 × 7 rows of 32 KiB): 9,290,240 B over 3 × kBytesPerSet
    // (2026-12-09); QSA adds its shared pooled pad rows and its tails' bank rounding.
    const auto sets = static_cast<std::size_t>(gr().config.sessions);
    const std::size_t per_set = qwen4::GdnState::kBytesPerSet + kQsaBytes;
    MESSAGE("load report kv: " << gr().report.kv << " B");
    CHECK(gr().report.kv >= per_set * sets);
    CHECK(gr().report.kv <= (per_set * sets) + (std::size_t{10} << 20));
    s.reset(0);
    s.warm();  // partial parts: nothing built, no error
    std::vector<std::byte> buf(16);
    // KV-POLICY's KV I/O needs all three parts; this recipe loads no Engram hook (std::logic_error naming it).
    const std::string id = "no Engram hook";
    CHECK(logic_error_of([&] { s.read_rows(0, 0, 1, buf); }).find(id) != std::string::npos);
    CHECK(logic_error_of([&] { s.write_rows(0, 0, 1, buf); }).find(id) != std::string::npos);
    CHECK(logic_error_of([&] { s.read_point(0, 1, buf, 0); }).find(id) != std::string::npos);
    CHECK(logic_error_of([&] { s.restore(0, 1, 1, buf, 0); }).find(id) != std::string::npos);
}

TEST_CASE("slots: every slot built, each refusing a layer it cannot run; set_slot by name") {
    Shape s(32);
    qwen4::Slots& slots = s.qwen().slots();
    // QSA/STAGE built the qsa stage in both shapes (test_qsa_stage.cpp); a GDN layer is refused naming it.
    CHECK(logic_error_of([&] { slots.qsa->run(0); }) == "qwen4 qsa: layer 0 is not a QSA layer");
    // GDN/ROWS32 and GDN/CHUNK built the gdn stage in both shapes (test_gdn_stage.cpp).
    // ENGRAM/STAGE built the engram slot: without the Engram loaded (this recipe's) its run throws naming the cause.
    CHECK(logic_error_of([&] { slots.engram->run(1, s.qwen().e0()); }).find("loaded no Engram") != std::string::npos);
    // MOE/STAGES built router, shared_expert and ffn_combine (test_moe_stages.cpp); GR/HEAD built final_mix and
    // head (test_gr_head.cpp).
    // Every segment throws until the siblings merge (segment_a, b and h need SegmentHooks: the Runtime's).

    // set_slot: by name and interface.
    struct Probe final : qwen4::Stage {
        int runs = 0;
        void run(int) override { ++runs; }
    };
    auto probe = std::make_unique<Probe>();
    Probe* p = probe.get();
    qwen4::testing::set_slot(s.qwen(), "gr_read_attn", std::move(probe));
    slots.gr_read_attn->run(0);
    CHECK(p->runs == 1);
    CHECK_THROWS_WITH_AS(
        qwen4::testing::set_slot(s.qwen(), "nope", std::make_unique<Probe>()),
        "qwen4 testing: no slot nope",
        std::invalid_argument);
    CHECK_THROWS_WITH_AS(
        qwen4::testing::set_slot(s.qwen(), "head", std::make_unique<Probe>()),
        "qwen4 testing: slot head is not a Stage slot",
        std::invalid_argument);
}

TEST_CASE("tables at R 32: positions and the head row of a v1 step and of 3 Sessions; unchanged bytes write nothing") {
    Shape s(32);
    const std::vector<std::int32_t> five(5, 7);
    const dense::Step v1{.mode = dense::Mode::Decode, .tokens = five, .start_pos = 100, .logits = dense::Logits::Last};
    s.program->tables({&v1, 1});
    CHECK(s.program->head_row() == 4);
    CHECK(s.qwen().env().tables.contains("gdn.parts"));
    CHECK(s.qwen().env().tables.contains("qsa.positions"));
    // positions, head_row, live_rows, head_rows, the GDN stage's gdn.parts and the QSA stage's 12 qsa.* tables but
    // qsa.kv_start (0 at set 0, as the fresh table).
    CHECK(s.qwen().env().gr_fused == gr().recipe->gr_fused());
    CHECK(s.qwen().env().tables.contains("live_rows"));
    CHECK(s.qwen().env().tables.contains("head_rows"));
    CHECK(s.program->write_tables(0) == 1);
    check_tables(s, 0, iota(100, 5));
    CHECK(read(s.qwen().env().tables.tensor("qsa.windows")) == s.qwen().env().tables.host("qsa.windows", 0));
    CHECK(read(s.qwen().env().tables.tensor("qsa.list_tails")) == s.qwen().env().tables.host("qsa.list_tails", 0));

    const std::vector<std::int32_t> six(6, 7), sessions{0, 0, 1, 1, 2, 2};
    const std::vector<std::int64_t> positions{10, 11, 0, 1, 500, 501};
    const std::vector<dense::Mode> modes(6, dense::Mode::Decode);
    const dense::Step rows{
        .mode = dense::Mode::Decode,
        .tokens = six,
        .start_pos = 10,
        .logits = dense::Logits::All,
        .sessions = sessions,
        .positions = positions,
        .modes = modes};
    s.program->tables({&rows, 1});
    CHECK(s.program->head_row() == 5);
    CHECK(s.program->write_tables(0) == 1);
    check_tables(s, 0, {10, 11, 0, 1, 500, 501});
    CHECK(read(s.qwen().env().tables.tensor("qsa.windows")) == s.qwen().env().tables.host("qsa.windows", 0));
    CHECK(read(s.qwen().env().tables.tensor("qsa.list_tails")) == s.qwen().env().tables.host("qsa.list_tails", 0));

    // The same step again: no table written, nothing allocated.
    ttiom::test::dense::expect_no_allocation(device(), [&] {
        s.program->tables({&rows, 1});
        CHECK(s.program->write_tables(0) == 0);
    });

    // M_live = 1..4: live_rows updates when row count changes, and writes nothing when the step repeats.
    for (std::uint32_t m = 1; m <= 4; ++m) {
        const std::vector<std::int32_t> toks(m, 7);
        const dense::Step step{
            .mode = dense::Mode::Decode, .tokens = toks, .start_pos = 200, .logits = dense::Logits::Last};
        s.program->tables({&step, 1});
        CHECK(s.program->write_tables(0) > 0);
        check_tables(s, 0, iota(200, m));

        s.program->tables({&step, 1});
        CHECK(s.program->write_tables(0) == 0);
        check_tables(s, 0, iota(200, m));
    }

    // The capture's step of 0 rows: no head row, live_rows = 0.
    const dense::Step none{.mode = dense::Mode::Decode, .tokens = {}, .start_pos = 0, .logits = dense::Logits::None};
    s.program->tables({&none, 1});
    CHECK(s.program->head_row() == 32);
    CHECK(s.program->write_tables(0) > 0);
    CHECK(read(s.qwen().env().tables.tensor("live_rows")) == std::vector<std::uint32_t>{0});
}

TEST_CASE("tables at R 512: a 300-row chunk and a 2-chunk sweep") {
    Shape s(512);
    const std::vector<std::int32_t> tokens(512, 7);
    const dense::Step chunk{
        .mode = dense::Mode::Prefill,
        .tokens = std::span(tokens).first(300),
        .start_pos = 0,
        .logits = dense::Logits::Last};
    s.program->tables({&chunk, 1});
    CHECK(s.program->head_row() == 299);
    // positions, head_row, live_rows, the GDN stage's gdn.mask, gdn.history_in (set 0's rows) and gdn.history_out, and
    // the QSA stage's 12 qsa.* tables but qsa.kv_start (0 at set 0) — all collapsed into 1 contiguous slab write.
    CHECK(s.program->write_tables(0) == 1);
    check_tables(s, 0, iota(0, 300));
    CHECK(read(s.qwen().env().tables.tensor("gdn.mask")) == s.qwen().env().tables.host("gdn.mask", 0));

    const std::vector<dense::Step> sweep{
        {.mode = dense::Mode::Prefill, .tokens = tokens, .start_pos = 0, .logits = dense::Logits::None},
        {.mode = dense::Mode::Prefill,
         .tokens = std::span(tokens).first(100),
         .start_pos = 512,
         .logits = dense::Logits::Last}};
    s.program->tables(sweep);
    CHECK(s.program->head_row() == 99);
    // Each chunk's dirty tables collapse into 1 contiguous slab write.
    CHECK(s.program->write_tables(0) == 1);
    check_tables(s, 0, iota(0, 512));
    CHECK(read(s.qwen().env().tables.tensor("gdn.mask")) == s.qwen().env().tables.host("gdn.mask", 0));
    CHECK(s.program->write_tables(1) == 1);
    check_tables(s, 1, iota(512, 100));
    CHECK(read(s.qwen().env().tables.tensor("gdn.mask")) == s.qwen().env().tables.host("gdn.mask", 1));
    ttiom::test::dense::expect_no_allocation(device(), [&] {
        s.program->tables(sweep);
        CHECK(s.program->write_tables(0) == 1);  // the tables hold chunk 1's
        CHECK(s.program->write_tables(1) == 1);
        CHECK(s.program->write_tables(1) == 0);
    });
}

TEST_CASE("chunk sets: bind_chunk switches mid, ffn_x, ffn_x32 and ffn_post") {
    Shape s(512);
    qwen4::Buffers& b = s.qwen().buffers();
    const auto addresses = [&] {
        return std::vector<std::uint64_t>{
            b.mid.buffer()->address(),
            b.ffn_x.buffer()->address(),
            b.ffn_x32.buffer()->address(),
            b.ffn_post.buffer()->address()};
    };
    const std::uint64_t streams = b.streams.buffer()->address();
    const std::vector<std::uint64_t> set0 = addresses();
    s.program->add_chunk_sets(1);
    CHECK(s.program->chunk_sets() == 2);
    s.program->bind_chunk(1);
    const std::vector<std::uint64_t> set1 = addresses();
    for (std::size_t i = 0; i < set0.size(); ++i) {
        CAPTURE(i);
        CHECK(set1[i] != set0[i]);
    }
    CHECK(b.streams.buffer()->address() == streams);
    s.program->bind_chunk(0);
    CHECK(addresses() == set0);
    CHECK_THROWS_AS(s.program->bind_chunk(2), std::out_of_range);
}

TEST_CASE("StageEnv: a weight of a layer RecipeOptions left out is a logic_error naming the layer") {
    Shape s(32);
    const qwen4::StageEnv& env = s.qwen().env();
    const std::string name = "attn_hyper_connection.hc_norm.weight";
    CHECK_NOTHROW((void)env.weight(0, name));
    CHECK_NOTHROW((void)env.weight(3, name));
    CHECK(logic_error_of([&] { (void)env.weight(kMissingLayer, name); }).find("layer 1") != std::string::npos);
    CHECK_NOTHROW((void)env.top("hyper_connection_mixer.hc_norm.weight"));
    CHECK(env.top_chunks("lm_head.weight").size() == qwen4::head_chunks(ttnn::DataType::BFLOAT16));
}

// Shared hc=true recipes (layers {0, 1, 2, 39} + top, no KV state) reused by gr_pack_288, gr_read, and
// gr_deferred_norm to avoid repeated 1 GiB lm_head uploads; released before the device closes.
struct GrHcRecipe {
    dense::Config config;
    std::unique_ptr<qwen4::Recipe> recipe;
    dense::MemoryReport report;
};

struct GrHcPair {
    GrHcRecipe unfused;
    GrHcRecipe fused;
};

const GrHcPair& gr_hc_pair() {
    static GrHcPair* p = [] {
        const ttiom::GgufSet& gguf = gr().gguf;
        const std::vector<int> layers{0, 1, 2, 39};
        const auto load_one = [&](bool gr_fused) {
            GrHcRecipe out;
            out.config.gr_fused = gr_fused;
            out.config.gr_deferred_norm = false;
            qwen4::Precision prec;
            prec.hc = true;
            out.recipe = std::make_unique<qwen4::Recipe>(
                gguf, out.config, prec, qwen4::RecipeOptions{.layers = layers, .top = true, .allocate_state = false});
            const dense::Context ctx{
                .device = device(),
                .decode_rows = 32,
                .chunk_tokens = out.config.chunk_tokens,
                .upload = {},
                .upload_sharded = {},
                .gguf = &gguf};
            out.recipe->load(ctx, out.report);
            return out;
        };
        auto* s = new GrHcPair{.unfused = load_one(false), .fused = load_one(true)};
        before_device_close([s] { delete s; });
        return s;
    }();
    return *p;
}

TEST_CASE("gr_pack_288: in-place 288-col pack, exact bitwise gr_down/gr_up_mix, DRAM bytes, hc fallback") {
    constexpr std::uint32_t kK = 8192U;
    constexpr std::uint32_t kDownN = 288U;
    constexpr std::uint32_t kFinalDownN = 256U;
    constexpr std::size_t kExpectedDownBytes = 4718592U;       // 8192 * 288 * 2
    constexpr std::size_t kExpectedFinalDownBytes = 4194304U;  // 8192 * 256 * 2
    constexpr std::size_t kExpectedUpBytes = 4194304U;         // 256 * 8192 * 2
    constexpr std::size_t kUnfusedDownBytes = 8388608U;        // 8192 * 512 * 2 (384 padded to 512)

    ttnn::MeshDevice& dev = device();

    // 1. Unfused fallback when gr_fused=true but hc is absent from qwen4.fp32 (already loaded by gr()).
    {
        const Gr& no_hc = gr();
        CHECK(no_hc.config.gr_fused);
        CHECK_FALSE(no_hc.recipe->gr_fused());
        CHECK(
            no_hc.recipe->weights().at(0, "attn_hyper_connection.down_inject.weight").buffer()->size() ==
            kUnfusedDownBytes);
        CHECK_FALSE(no_hc.recipe->weights()
                        .at(0, "attn_hyper_connection.input_mix_weight_up.weight")
                        .memory_config()
                        .is_sharded());
        CHECK(no_hc.report.gr_down_bytes_per_site == kUnfusedDownBytes);
    }

    // 2. Compare shared unfused (gr_fused=false, hc=true) and fused (gr_fused=true, hc=true) over layers {0,1,2,39}.
    const GrHcPair& hc = gr_hc_pair();
    const auto& unfused_recipe = hc.unfused.recipe;
    const auto& unfused_report = hc.unfused.report;
    const auto& fused_recipe = hc.fused.recipe;
    const auto& fused_report = hc.fused.report;

    CHECK_FALSE(unfused_recipe->gr_fused());
    CHECK(fused_recipe->gr_fused());

    const dense::Weights& uw = unfused_recipe->weights();
    const dense::Weights& fw = fused_recipe->weights();

    // Zero second copy: identical tensor count and exact DRAM delta for the 4 layers' 8 down_inject weights.
    CHECK(fw.size() == uw.size());
    CHECK(unfused_report.weights > fused_report.weights);
    CHECK(unfused_report.weights - fused_report.weights == 8U * (kUnfusedDownBytes - kExpectedDownBytes));

    const ttnn::Tensor& f_attn_down = fw.at(0, "attn_hyper_connection.down_inject.weight");
    const ttnn::Tensor& f_mlp_down = fw.at(0, "mlp_hyper_connection.down_inject.weight");
    const ttnn::Tensor& f_final_down = fw.top("hyper_connection_mixer.input_mix_weight_down.weight");
    const ttnn::Tensor& f_attn_up = fw.at(0, "attn_hyper_connection.input_mix_weight_up.weight");
    const ttnn::Tensor& f_mlp_up = fw.at(0, "mlp_hyper_connection.input_mix_weight_up.weight");
    const ttnn::Tensor& f_final_up = fw.top("hyper_connection_mixer.input_mix_weight_up.weight");

    CHECK(f_attn_down.buffer()->size() == kExpectedDownBytes);
    CHECK(f_mlp_down.buffer()->size() == kExpectedDownBytes);
    CHECK(f_final_down.buffer()->size() == kExpectedFinalDownBytes);
    CHECK(f_attn_up.buffer()->size() == kExpectedUpBytes);
    CHECK(f_mlp_up.buffer()->size() == kExpectedUpBytes);
    CHECK(f_final_up.buffer()->size() == kExpectedUpBytes);

    CHECK(fused_report.gr_down_bytes_per_site == kExpectedDownBytes);
    CHECK(fused_report.gr_final_down_bytes == kExpectedFinalDownBytes);
    CHECK(fused_report.gr_up_bytes_per_site == kExpectedUpBytes);

    std::cout << "gr_pack_288 DRAM bytes/site: down_inject=" << fused_report.gr_down_bytes_per_site
              << " B (unfused=" << unfused_report.gr_down_bytes_per_site
              << " B), final_down=" << fused_report.gr_final_down_bytes
              << " B, up=" << fused_report.gr_up_bytes_per_site << " B\n";

    // 3. Exact bitwise OP-GR-DOWN check: 288-col loader pack vs 384-col unfused pack re-packed through pack_gr_down.
    const std::uint32_t banks = static_cast<std::uint32_t>(dev.dram_grid_size().x * dev.dram_grid_size().y);
    auto& queue = dev.mesh_command_queue(0);
    const auto upload_packed_down = [&](std::span<const std::byte> pages, std::uint32_t n_cols) {
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({n_cols, kK}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                ttiom::ops::gr_down_weight_memory_config(kK, n_cols, ttnn::DataType::BFLOAT16, dev)));
        ttnn::Tensor t = ttnn::create_device_tensor(spec, &dev);
        ttnn::copy_to_device(queue, pages.data(), t, std::nullopt);
        tt::tt_metal::distributed::Finish(queue);
        return t;
    };

    // Build deterministic FP32 xn [1, 1, 32, 8192].
    std::vector<float> xn_host(std::size_t{32U} * kK, 0.0f);
    for (std::uint32_t r = 0; r < 4U; ++r) {
        for (std::uint32_t k = 0; k < kK; ++k) {
            const int v = static_cast<int>(((r * 37U) + (k * 13U)) % 29U) - 14;
            xn_host[(std::size_t{r} * kK) + k] = static_cast<float>(v) * 0.03125f;
        }
    }
    const ttnn::Tensor xn = ttnn::Tensor::from_vector(
        xn_host,
        tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, 32, kK}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::MemoryConfig{})),
        &dev);

    const auto alloc_fp32 = [&](std::uint32_t rows, std::uint32_t cols) {
        return ttnn::create_device_tensor(
            tt::tt_metal::TensorSpec(
                ttnn::Shape({1, 1, rows, cols}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::MemoryConfig{})),
            &dev);
    };

    const auto check_bitwise_f32 = [](const ttnn::Tensor& a, const ttnn::Tensor& b) {
        const auto va = a.to_vector<float>();
        const auto vb = b.to_vector<float>();
        REQUIRE(va.size() == vb.size());
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < va.size(); ++i) {
            if (std::bit_cast<std::uint32_t>(va[i]) != std::bit_cast<std::uint32_t>(vb[i])) {
                ++mismatches;
            }
        }
        CHECK(mismatches == 0U);
    };

    // 3a. Layer 0 attn down_inject (288 cols, emit_inject=true).
    {
        const auto u_vec = uw.at(0, "attn_hyper_connection.down_inject.weight").to_vector<bfloat16>();
        REQUIRE(u_vec.size() == std::size_t{kK} * 512U);
        std::vector<float> ref_rows(std::size_t{260U} * kK);
        for (std::uint32_t n = 0; n < 256U; ++n) {
            for (std::uint32_t k = 0; k < kK; ++k) {
                ref_rows[(std::size_t{n} * kK) + k] = static_cast<float>(u_vec[(std::size_t{k} * 512U) + n]) * 0.25f;
            }
        }
        for (std::uint32_t s = 0; s < 4U; ++s) {
            const std::uint32_t src_col = 256U + (32U * s);
            for (std::uint32_t k = 0; k < kK; ++k) {
                ref_rows[(std::size_t{256U + s} * kK) + k] =
                    static_cast<float>(u_vec[(std::size_t{k} * 512U) + src_col]) * 0.25f;
            }
        }
        std::vector<std::byte> ref_pages;
        dense::tilize_kn_f32_to_bf16(ref_rows, kK, 260U, kDownN, ref_pages);
        ttiom::ops::pack_gr_down_inplace(ref_pages, dense::kBf16TileBytes, kK / 32U, kDownN / 32U, banks);
        const ttnn::Tensor ref_w = upload_packed_down(ref_pages, kDownN);

        const ttnn::Tensor act_fused = alloc_fp32(32U, 256U);
        const ttnn::Tensor post_fused = alloc_fp32(32U, 32U);
        const ttnn::Tensor act_ref = alloc_fp32(32U, 256U);
        const ttnn::Tensor post_ref = alloc_fp32(32U, 32U);

        ttiom::ops::GrDownConfig cfg{.emit_inject = true};
        ttiom::ops::gr_down(xn, f_attn_down, act_fused, post_fused, cfg);
        ttiom::ops::gr_down(xn, ref_w, act_ref, post_ref, cfg);

        check_bitwise_f32(act_fused, act_ref);
        check_bitwise_f32(post_fused, post_ref);

        // 4. Verify fused up weight executes cleanly through OP-GR-UP-MIX.
        const ttnn::Tensor x_bf16_out = ttnn::create_device_tensor(
            tt::tt_metal::TensorSpec(
                ttnn::Shape({1, 1, 32, 2048}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::MemoryConfig{})),
            &dev);
        ttiom::ops::gr_up_mix(act_fused, xn, f_attn_up, x_bf16_out, std::nullopt);
        const auto x_vec = x_bf16_out.to_vector<bfloat16>();
        REQUIRE(x_vec.size() == std::size_t{32U} * 2048U);
        bool any_nonzero = false;
        for (std::size_t i = 0; i < 2048U; ++i) {
            const float v = static_cast<float>(x_vec[i]);
            REQUIRE(std::isfinite(v));
            if (v != 0.0f) {
                any_nonzero = true;
            }
        }
        CHECK(any_nonzero);
    }

    // 3b. Final mix output_hc_down (256 cols, emit_inject=false).
    {
        const auto u_vec = uw.top("hyper_connection_mixer.input_mix_weight_down.weight").to_vector<bfloat16>();
        REQUIRE(u_vec.size() == std::size_t{kK} * kFinalDownN);
        std::vector<float> ref_rows(std::size_t{kFinalDownN} * kK);
        for (std::uint32_t n = 0; n < kFinalDownN; ++n) {
            for (std::uint32_t k = 0; k < kK; ++k) {
                ref_rows[(std::size_t{n} * kK) + k] =
                    static_cast<float>(u_vec[(std::size_t{k} * kFinalDownN) + n]) * 0.25f;
            }
        }
        std::vector<std::byte> ref_pages;
        dense::tilize_kn_f32_to_bf16(ref_rows, kK, kFinalDownN, kFinalDownN, ref_pages);
        ttiom::ops::pack_gr_down_inplace(ref_pages, dense::kBf16TileBytes, kK / 32U, kFinalDownN / 32U, banks);
        const ttnn::Tensor ref_w = upload_packed_down(ref_pages, kFinalDownN);

        const ttnn::Tensor act_fused = alloc_fp32(32U, 256U);
        const ttnn::Tensor act_ref = alloc_fp32(32U, 256U);

        ttiom::ops::GrDownConfig cfg{.emit_inject = false};
        ttiom::ops::gr_down(xn, f_final_down, act_fused, std::nullopt, cfg);
        ttiom::ops::gr_down(xn, ref_w, act_ref, std::nullopt, cfg);

        check_bitwise_f32(act_fused, act_ref);
    }
}

TEST_CASE("gr_read: FusedChunkGrRead drops xn/act scratch and shares scratch; GrRead reuses in as g") {
    constexpr int kR = 64;
    constexpr std::uint32_t kK = 8192U;
    constexpr std::uint32_t kHidden = 2048U;
    constexpr std::uint32_t kPostCols = 128U;
    constexpr std::size_t kXnBytes = std::size_t{kR} * kK * sizeof(float);  // 2 MiB

    ttnn::MeshDevice& dev = device();
    const GrHcPair& hc = gr_hc_pair();
    const auto& fused_recipe = hc.fused.recipe;
    const auto& fused_cfg = hc.fused.config;
    const auto& unfused_recipe = hc.unfused.recipe;
    const auto& unfused_cfg = hc.unfused.config;
    REQUIRE(fused_recipe->gr_fused());
    REQUIRE_FALSE(unfused_recipe->gr_fused());

    dense::ShapeEnv fused_shape{.device = dev, .R = kR, .config = fused_cfg};
    dense::ShapeEnv unfused_shape{.device = dev, .R = kR, .config = unfused_cfg};
    auto fused_prog = fused_recipe->program(fused_shape);
    auto unfused_prog = unfused_recipe->program(unfused_shape);

    // Deterministic FP32 input [1, 1, 64, 8192].
    std::vector<float> in_host(std::size_t{kR} * kK, 0.0f);
    for (int r = 0; r < kR; ++r) {
        for (std::uint32_t k = 0; k < kK; ++k) {
            const int v = static_cast<int>(((static_cast<std::uint32_t>(r) * 37U) + (k * 13U)) % 29U) - 14;
            in_host[(static_cast<std::size_t>(r) * kK) + k] = static_cast<float>(v) * 0.03125f;
        }
    }
    const auto make_in = [&] {
        return ttnn::Tensor::from_vector(
            in_host,
            tt::tt_metal::TensorSpec(
                ttnn::Shape({1, 1, static_cast<std::uint32_t>(kR), kK}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::MemoryConfig{})),
            &dev);
    };
    const auto make_zeros = [&](std::uint32_t cols, ttnn::DataType dtype) {
        return ttnn::create_device_tensor(
            tt::tt_metal::TensorSpec(
                ttnn::Shape({1, 1, static_cast<std::uint32_t>(kR), cols}),
                tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::MemoryConfig{})),
            &dev);
    };

    // 1. FusedChunkGrRead must allocate only post_all (8 KiB at R=64; no xn, act, scatter_post, or scatter_sc),
    //    and sharing allocates 0 extra DRAM.
    ttnn::Tensor in_fused = make_in();
    ttnn::Tensor x_fused = make_zeros(kHidden, ttnn::DataType::BFLOAT16);
    ttnn::Tensor x32_fused = make_zeros(kHidden, ttnn::DataType::FLOAT32);
    ttnn::Tensor post_fused = make_zeros(kPostCols, ttnn::DataType::FLOAT32);

    const auto fused_dram_before = ttiom::test::dense::alloc_totals(dev).dram;
    auto fused_read = qwen4::make_gr_read(
        fused_prog->env(),
        qwen4::GrReadSpec{
            .points = "attn",
            .weights = "attn_hyper_connection.",
            .top = false,
            .in = in_fused,
            .x = &x_fused,
            .x32 = x32_fused,
            .post = &post_fused,
            .share = nullptr});
    const auto fused_dram_after = ttiom::test::dense::alloc_totals(dev).dram;
    CHECK(fused_dram_after >= fused_dram_before);
    CHECK(fused_dram_after - fused_dram_before <= 16U * 1024U);

    const auto fused_share_before = ttiom::test::dense::alloc_totals(dev).dram;
    auto fused_read_shared = qwen4::make_gr_read(
        fused_prog->env(),
        qwen4::GrReadSpec{
            .points = "attn",
            .weights = "attn_hyper_connection.",
            .top = false,
            .in = in_fused,
            .x = &x_fused,
            .x32 = x32_fused,
            .post = &post_fused,
            .share = fused_read.get()});
    const auto fused_share_after = ttiom::test::dense::alloc_totals(dev).dram;
    CHECK(fused_share_after == fused_share_before);

    // 2. Unfused GrRead with reuse_in_as_g=true shares scratch without allocating g (2 MiB).
    ttnn::Tensor in_shared = make_in();
    ttnn::Tensor x_shared = make_zeros(kHidden, ttnn::DataType::BFLOAT16);
    ttnn::Tensor x32_shared = make_zeros(kHidden, ttnn::DataType::FLOAT32);
    ttnn::Tensor post_shared = make_zeros(kPostCols, ttnn::DataType::FLOAT32);

    const auto dram_before = ttiom::test::dense::alloc_totals(dev).dram;
    auto shared_read = qwen4::make_gr_read(
        unfused_prog->env(),
        qwen4::GrReadSpec{
            .points = "attn",
            .weights = "attn_hyper_connection.",
            .top = false,
            .in = in_shared,
            .x = &x_shared,
            .x32 = x32_shared,
            .post = &post_shared,
            .share = unfused_prog->slots().gr_read_attn.get(),
            .reuse_in_as_g = true});
    const auto dram_after = ttiom::test::dense::alloc_totals(dev).dram;
    CHECK(dram_after >= dram_before);
    CHECK(dram_after - dram_before < kXnBytes);

    // Reference unshared GrRead on identical input.
    ttnn::Tensor in_ref = make_in();
    ttnn::Tensor x_ref = make_zeros(kHidden, ttnn::DataType::BFLOAT16);
    ttnn::Tensor x32_ref = make_zeros(kHidden, ttnn::DataType::FLOAT32);
    ttnn::Tensor post_ref = make_zeros(kPostCols, ttnn::DataType::FLOAT32);
    auto ref_read = qwen4::make_gr_read(
        unfused_prog->env(),
        qwen4::GrReadSpec{
            .points = "attn",
            .weights = "attn_hyper_connection.",
            .top = false,
            .in = in_ref,
            .x = &x_ref,
            .x32 = x32_ref,
            .post = &post_ref,
            .share = nullptr,
            .reuse_in_as_g = false});

    fused_read->run(0);
    shared_read->run(0);
    ref_read->run(0);

    const auto check_bitwise_f32 = [](const ttnn::Tensor& a, const ttnn::Tensor& b) {
        const auto va = a.to_vector<float>();
        const auto vb = b.to_vector<float>();
        REQUIRE(va.size() == vb.size());
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < va.size(); ++i) {
            if (std::bit_cast<std::uint32_t>(va[i]) != std::bit_cast<std::uint32_t>(vb[i])) {
                ++mismatches;
            }
        }
        CHECK(mismatches == 0U);
    };
    const auto check_bitwise_bf16 = [](const ttnn::Tensor& a, const ttnn::Tensor& b) {
        const auto va = a.to_vector<bfloat16>();
        const auto vb = b.to_vector<bfloat16>();
        REQUIRE(va.size() == vb.size());
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < va.size(); ++i) {
            if (std::bit_cast<std::uint16_t>(va[i]) != std::bit_cast<std::uint16_t>(vb[i])) {
                ++mismatches;
            }
        }
        CHECK(mismatches == 0U);
    };
    const auto check_rel_l2_f32 = [](const ttnn::Tensor& a, const ttnn::Tensor& b, double tol) {
        const auto va = a.to_vector<float>();
        const auto vb = b.to_vector<float>();
        REQUIRE(va.size() == vb.size());
        double num = 0.0;
        double den = 0.0;
        for (std::size_t i = 0; i < va.size(); ++i) {
            REQUIRE(std::isfinite(va[i]));
            const double d = static_cast<double>(va[i]) - static_cast<double>(vb[i]);
            num += d * d;
            den += static_cast<double>(vb[i]) * static_cast<double>(vb[i]);
        }
        CHECK(std::sqrt(num / std::max(den, 1e-30)) <= tol);
    };

    check_bitwise_f32(x32_shared, x32_ref);
    check_bitwise_bf16(x_shared, x_ref);
    check_bitwise_f32(post_shared, post_ref);
    check_rel_l2_f32(x32_fused, x32_ref, 1e-3);
    {
        const auto pf = post_fused.to_vector<float>();
        const auto pr = post_ref.to_vector<float>();
        REQUIRE(pf.size() == std::size_t{kR} * kPostCols);
        REQUIRE(pr.size() == pf.size());
        double num = 0.0;
        double den = 0.0;
        for (int r = 0; r < kR; ++r) {
            for (int s = 0; s < qwen4::kStreams; ++s) {
                const std::size_t idx = (static_cast<std::size_t>(r) * kPostCols) + (static_cast<std::size_t>(s) * 32U);
                REQUIRE(std::isfinite(pf[idx]));
                const double d = static_cast<double>(pf[idx]) - static_cast<double>(pr[idx]);
                num += d * d;
                den += static_cast<double>(pr[idx]) * static_cast<double>(pr[idx]);
            }
        }
        CHECK(std::sqrt(num / std::max(den, 1e-30)) <= 1e-3);

        // Bit-exact scatter check: post_fused columns {0, 32, 64, 96} must match gr_chunk_read's post_all
        // columns {0, 1, 2, 3} bit-for-bit, with exact 0.0f (+0.0f) in all other columns.
        ttnn::Tensor direct_post_all = make_zeros(32U, ttnn::DataType::FLOAT32);
        ttnn::Tensor direct_x32 = make_zeros(kHidden, ttnn::DataType::FLOAT32);
        const qwen4::StageEnv& fenv = fused_prog->env();
        ttiom::ops::gr_chunk_read(
            in_fused,
            fenv.weight(0, "attn_hyper_connection.hc_norm.weight"),
            fenv.weight(0, "attn_hyper_connection.down_inject.weight"),
            fenv.weight(0, "attn_hyper_connection.input_mix_weight_up.weight"),
            direct_post_all,
            std::nullopt,
            direct_x32,
            ttiom::ops::GrChunkReadConfig{
                .eps = static_cast<float>(fenv.args.rms_norm_eps),
                .zero_centred = true,
                .emit_inject = true,
                .emit_bf16 = false,
                .emit_fp32 = true,
                .fidelity = tt::tt_metal::MathFidelity::HiFi4});
        const auto pa = direct_post_all.to_vector<float>();
        REQUIRE(pa.size() == std::size_t{kR} * 32U);
        std::vector<float> expected_post(std::size_t{kR} * kPostCols, 0.0f);
        for (int r = 0; r < kR; ++r) {
            for (int s = 0; s < qwen4::kStreams; ++s) {
                expected_post[(static_cast<std::size_t>(r) * kPostCols) + (static_cast<std::size_t>(s) * 32U)] =
                    pa[(static_cast<std::size_t>(r) * 32U) + static_cast<std::size_t>(s)];
            }
        }
        CHECK(std::memcmp(pf.data(), expected_post.data(), expected_post.size() * sizeof(float)) == 0);
    }

    // Repeated FusedChunkGrRead::run must leak zero DRAM/L1 allocations and write in-place into post_fused's buffer.
    const std::uint64_t post_fused_addr = post_fused.buffer()->address();
    ttiom::test::dense::expect_no_allocation(dev, [&] { fused_read->run(0); });
    CHECK(post_fused.buffer()->address() == post_fused_addr);

    // Sharing a non-GrRead stage (including FusedChunkGrRead) still throws std::invalid_argument.
    struct DummyStage final : qwen4::Stage {
        void run(int) override {}
    };
    DummyStage dummy;
    for (const qwen4::Stage* bad_share :
         {static_cast<const qwen4::Stage*>(&dummy),
          static_cast<const qwen4::Stage*>(fused_prog->slots().gr_read_attn.get())}) {
        CHECK_THROWS_WITH_AS(
            qwen4::make_gr_read(
                unfused_prog->env(),
                qwen4::GrReadSpec{
                    .points = "attn",
                    .weights = "attn_hyper_connection.",
                    .top = false,
                    .in = in_ref,
                    .x = &x_ref,
                    .x32 = x32_ref,
                    .post = &post_ref,
                    .share = bad_share,
                    .reuse_in_as_g = true}),
            "qwen4 gr: a read shares the scratch of a stage that is no GR read",
            std::invalid_argument);
    }
}

TEST_CASE("gr_deferred_norm: 5 site patterns, zero second weight copy, precision.hc=false fallback, and M_live=1..4") {
    constexpr int kR = 32;
    constexpr std::uint32_t kK = 8192U;
    constexpr std::uint32_t kHidden = 2048U;

    ttnn::MeshDevice& dev = device();
    const ttiom::GgufSet& gguf = gr().gguf;
    const std::vector<int> layers{0, 1, 2, 39};

    const auto load_recipe = [&](bool gr_deferred_norm, bool hc_fp32) {
        dense::Config cfg;
        cfg.gr_fused = true;
        cfg.gr_deferred_norm = gr_deferred_norm;
        qwen4::Precision prec;
        prec.hc = hc_fp32;
        auto recipe = std::make_unique<qwen4::Recipe>(
            gguf, cfg, prec, qwen4::RecipeOptions{.layers = layers, .top = true, .allocate_state = false});
        const dense::Context ctx{
            .device = dev,
            .decode_rows = kR,
            .chunk_tokens = cfg.chunk_tokens,
            .upload = {},
            .upload_sharded = {},
            .gguf = &gguf};
        dense::MemoryReport report;
        recipe->load(ctx, report);
        return std::tuple{std::move(recipe), cfg, report};
    };

    // 1. precision.hc=false fallback disables both gr_fused and gr_deferred_norm.
    {
        dense::Config cfg;
        cfg.gr_fused = true;
        cfg.gr_deferred_norm = true;
        qwen4::Precision prec;
        prec.hc = false;
        qwen4::Recipe fallback(
            gguf,
            cfg,
            prec,
            qwen4::RecipeOptions{.layers = std::vector<int>{0}, .top = false, .allocate_state = false});
        CHECK_FALSE(fallback.gr_fused());
        CHECK_FALSE(fallback.gr_deferred_norm());
    }

    // 2. Zero second weight copy: identical DRAM weight bytes for deferred_norm=false vs true.
    const GrHcPair& hc = gr_hc_pair();
    const auto& fused_recipe = hc.fused.recipe;
    const auto& fused_cfg = hc.fused.config;
    const auto& fused_report = hc.fused.report;
    auto [def_recipe, def_cfg, def_report] = load_recipe(/*gr_deferred_norm=*/true, /*hc_fp32=*/true);
    REQUIRE(fused_recipe->gr_fused());
    REQUIRE_FALSE(fused_recipe->gr_deferred_norm());
    REQUIRE(def_recipe->gr_fused());
    REQUIRE(def_recipe->gr_deferred_norm());
    CHECK(def_report.weights == fused_report.weights);
    CHECK(def_report.gr_down_bytes_per_site == fused_report.gr_down_bytes_per_site);
    CHECK(def_report.gr_up_bytes_per_site == fused_report.gr_up_bytes_per_site);
    CHECK(def_report.gr_final_down_bytes == fused_report.gr_final_down_bytes);

    // 3. All 5 site patterns across M_live = 1..4:
    //    (a) L=0 gr_read_attn (NormDownOnly + gr_up_mix)
    //    (b) L=0 Attn->FFN (WriteNormDown + gr_up_mix)
    //    (c) L=0->1 Engram boundary (WriteOnlyFfnCombine -> NormDownOnly + gr_up_mix)
    //    (d) L=1->2 FFN->Attn (WriteNormDownFfnCombine emit_inject=true -> gr_up_mix)
    //    (e) L=39->final_mix (WriteNormDownFfnCombine emit_inject=false -> gr_up_mix)
    dense::ShapeEnv fused_shape{.device = dev, .R = kR, .config = fused_cfg};
    dense::ShapeEnv def_shape{.device = dev, .R = kR, .config = def_cfg};
    auto fused_prog = fused_recipe->program(fused_shape);
    auto def_prog = def_recipe->program(def_shape);

    const auto make_pattern = [](std::size_t rows, std::size_t cols, std::uint32_t seed) {
        std::vector<float> v(rows * cols, 0.0f);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                const std::uint32_t idx =
                    (static_cast<std::uint32_t>(r) * 37U) + (static_cast<std::uint32_t>(c) * 13U) + seed;
                const int q = static_cast<int>(idx % 29U) - 14;
                v[(r * cols) + c] = static_cast<float>(q) * 0.03125f;
            }
        }
        return v;
    };
    const auto upload_f32 = [&](const std::vector<float>& host, std::uint32_t cols, ttnn::Tensor& dst) {
        const auto src = ttnn::Tensor::from_vector(
            host,
            tt::tt_metal::TensorSpec(
                ttnn::Shape({1, 1, static_cast<std::uint32_t>(kR), cols}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), ttnn::MemoryConfig{})),
            &dev);
        ttnn::copy(src, dst);
    };
    const auto rel_l2_live = [](const ttnn::Tensor& a, const ttnn::Tensor& b, int live_rows, std::size_t cols) {
        const auto va = a.to_vector<float>();
        const auto vb = b.to_vector<float>();
        REQUIRE(va.size() == vb.size());
        double num = 0.0;
        double den = 0.0;
        const std::size_t n = static_cast<std::size_t>(live_rows) * cols;
        for (std::size_t i = 0; i < n; ++i) {
            REQUIRE(std::isfinite(va[i]));
            REQUIRE(std::isfinite(vb[i]));
            const double d = static_cast<double>(va[i]) - static_cast<double>(vb[i]);
            num += d * d;
            den += static_cast<double>(vb[i]) * static_cast<double>(vb[i]);
        }
        return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    };

    const std::vector<float> streams_in = make_pattern(kR, kK, 1U);
    const std::vector<float> attn_y_in = make_pattern(kR, kHidden, 2U);
    const std::vector<float> routed_in = make_pattern(kR, kHidden, 3U);
    const std::vector<float> shared_in = make_pattern(kR, kHidden, 4U);

    for (const int m_live : {1, 2, 3, 4}) {
        CAPTURE(m_live);
        std::vector<std::int32_t> toks(static_cast<std::size_t>(m_live), 100);
        dense::Step step{.mode = dense::Mode::Decode, .tokens = toks, .start_pos = 0};
        const std::array<dense::Step, 1> chunks{step};
        fused_prog->tables(chunks);
        fused_prog->write_tables(0);
        def_prog->tables(chunks);
        def_prog->write_tables(0);

        const auto read_bf16_as_f32 = [](const ttnn::Tensor& t) {
            const auto bf = t.to_vector<bfloat16>();
            std::vector<float> out(bf.size());
            for (std::size_t i = 0; i < bf.size(); ++i) {
                out[i] = static_cast<float>(bf[i]);
            }
            return out;
        };

        const auto run_sites = [&](qwen4::Program& prog) {
            qwen4::Buffers& b = prog.buffers();
            qwen4::Slots& s = prog.slots();
            upload_f32(streams_in, kK, b.streams);
            upload_f32(attn_y_in, kHidden, b.attn_y);
            upload_f32(routed_in, kHidden, b.routed);
            upload_f32(shared_in, kHidden, b.shared_y);

            // (a) L=0 read, (b) L=0 Attn->FFN, (c) L=0->1 Engram boundary
            s.gr_read_attn->run(0);
            const auto l0_attn_x = read_bf16_as_f32(b.attn_x);
            s.gr_write_attn->run(0);
            s.gr_read_ffn->run(0);
            const auto l0_ffn_x = read_bf16_as_f32(b.ffn_x);
            s.gr_write_ffn->run(0);

            // (c)+(d) L=1 (Engram) -> L=2
            s.gr_read_attn->run(1);
            s.gr_write_attn->run(1);
            s.gr_read_ffn->run(1);
            s.gr_write_ffn->run(1);
            s.gr_read_attn->run(2);
            const auto l2_attn_x = read_bf16_as_f32(b.attn_x);

            // (e) L=39 -> final_mix (Segment H)
            s.gr_write_attn->run(39);
            s.gr_read_ffn->run(39);
            s.gr_write_ffn->run(39);
            s.final_mix->run(qwen4::kTopLayer);
            return std::tuple{l0_attn_x, l0_ffn_x, l2_attn_x};
        };

        const auto [f_l0_attn, f_l0_ffn, f_l2_attn] = run_sites(*fused_prog);
        const auto [d_l0_attn, d_l0_ffn, d_l2_attn] = run_sites(*def_prog);

        const auto vec_rel_l2 = [&](const std::vector<float>& a, const std::vector<float>& b) {
            double num = 0.0;
            double den = 0.0;
            const std::size_t n = static_cast<std::size_t>(m_live) * kHidden;
            for (std::size_t i = 0; i < n; ++i) {
                REQUIRE(std::isfinite(a[i]));
                REQUIRE(std::isfinite(b[i]));
                const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                num += diff * diff;
                den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
            }
            return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
        };

        CHECK(vec_rel_l2(d_l0_attn, f_l0_attn) < 1e-2);
        CHECK(vec_rel_l2(d_l0_ffn, f_l0_ffn) < 1e-2);
        CHECK(vec_rel_l2(d_l2_attn, f_l2_attn) < 1e-2);
        CHECK(rel_l2_live(def_prog->buffers().streams, fused_prog->buffers().streams, m_live, kK) < 1e-2);
        CHECK(
            vec_rel_l2(read_bf16_as_f32(def_prog->buffers().attn_x), read_bf16_as_f32(fused_prog->buffers().attn_x)) <
            1e-2);

        if (m_live == 2) {
            struct ReadOnlyFusedSink final : dense::PointSink {
                void step_begin(const dense::Step&) override {}
                bool runs_layer(int) const override { return true; }
                void at_point(std::string_view, int, ttnn::Tensor&, int, const dense::PointMap*) override {}
                void step_end() override {}
                bool preserves_fused_path() const override { return true; }
            };
            ReadOnlyFusedSink fused_sink;
            const std::vector<float> ref_streams = def_prog->buffers().streams.to_vector<float>();
            const std::vector<float> ref_final_x = read_bf16_as_f32(def_prog->buffers().attn_x);

            // Zero ffn_y so any fallback to WriteOnly diverges immediately.
            upload_f32(std::vector<float>(std::size_t{kR} * kHidden, 0.0f), kHidden, def_prog->buffers().ffn_y);
            def_shape.points = &fused_sink;
            const auto [p_l0_attn, p_l0_ffn, p_l2_attn] = run_sites(*def_prog);
            def_shape.points = nullptr;
            const std::vector<float> got_streams = def_prog->buffers().streams.to_vector<float>();
            const std::vector<float> got_final_x = read_bf16_as_f32(def_prog->buffers().attn_x);

            const auto check_bitwise_vec = [](const std::vector<float>& a, const std::vector<float>& b, std::size_t n) {
                REQUIRE(a.size() >= n);
                REQUIRE(b.size() >= n);
                std::size_t mismatches = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) {
                        ++mismatches;
                    }
                }
                CHECK(mismatches == 0U);
            };
            const std::size_t hidden_n = static_cast<std::size_t>(m_live) * kHidden;
            const std::size_t streams_n = static_cast<std::size_t>(m_live) * kK;
            check_bitwise_vec(p_l0_attn, d_l0_attn, hidden_n);
            check_bitwise_vec(p_l0_ffn, d_l0_ffn, hidden_n);
            check_bitwise_vec(p_l2_attn, d_l2_attn, hidden_n);
            check_bitwise_vec(got_streams, ref_streams, streams_n);
            check_bitwise_vec(got_final_x, ref_final_x, hidden_n);
        }
    }
}

TEST_CASE("StepTables skip/invalidate and Program Q4_DPOS counter progression (eager and trace)") {
    Shape s(32);
    qwen4::StepTables& t = s.qwen().env().tables;
    CHECK(t.contains("token_ids"));
    CHECK(t.contains("dpos.counter"));

    // Standalone write_tables still skips token_ids and dpos.counter by default, collapsing all active tables into 1.
    const std::vector<std::int32_t> tok1{42};
    const dense::Step step0{
        .mode = dense::Mode::Decode, .tokens = tok1, .start_pos = 100, .logits = dense::Logits::Last};
    s.program->tables({&step0, 1});
    std::uint64_t bytes = 0;
    CHECK(s.program->write_tables(0, &bytes) == 1);
    CHECK(bytes > 0);
    check_tables(s, 0, {100});

    // Seed DPOS at 100: positions is skipped (invalidated), dpos.counter is written (128 B).
    const std::uint64_t pos_addr = t.tensor("positions").buffer()->address();
    const std::uint64_t cnt_addr = t.tensor("dpos.counter").buffer()->address();
    s.program->prepare_step_inputs({.use_demb = false, .use_dpos = true, .seed_dpos = true, .dpos_seed = 100});
    bytes = 0;
    CHECK(s.program->write_tables(0, &bytes) == 1);
    CHECK(bytes == 32U * sizeof(std::uint32_t));

    // Eager run_dpos: publishes 100 to positions and advances counter to 101, keeping padding zero.
    s.program->run_dpos();
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    CHECK(t.tensor("positions").buffer()->address() == pos_addr);
    CHECK(t.tensor("dpos.counter").buffer()->address() == cnt_addr);
    std::vector<std::uint32_t> want(32, 0U);
    want[0] = 100U;
    CHECK(read(t.tensor("positions")) == want);
    want[0] = 101U;
    CHECK(read(t.tensor("dpos.counter")) == want);

    // Consecutive DPOS step without seeding: 0 H2D writes to positions/counter!
    s.program->prepare_step_inputs({.use_demb = false, .use_dpos = true, .seed_dpos = false});
    bytes = 0;
    CHECK(s.program->write_tables(0, &bytes) == 0);
    CHECK(bytes == 0);
    s.program->run_dpos();
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    want[0] = 101U;
    CHECK(read(t.tensor("positions")) == want);
    want[0] = 102U;
    CHECK(read(t.tensor("dpos.counter")) == want);

    // Forced re-seed with the SAME value (100) as last host seed still writes because invalidate() set dirty.
    s.program->prepare_step_inputs({.use_demb = false, .use_dpos = true, .seed_dpos = true, .dpos_seed = 100});
    bytes = 0;
    CHECK(s.program->write_tables(0, &bytes) == 1);
    CHECK(bytes == 32U * sizeof(std::uint32_t));
    s.program->run_dpos();
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    want[0] = 100U;
    CHECK(read(t.tensor("positions")) == want);
    want[0] = 101U;
    CHECK(read(t.tensor("dpos.counter")) == want);

    // Next host-driven step with position 100 (matching old host written cache) MUST still write because device
    // updated positions (positions was invalidated).
    s.program->tables({&step0, 1});
    s.program->prepare_step_inputs({.use_demb = false, .use_dpos = false});
    bytes = 0;
    CHECK(s.program->write_tables(0, &bytes) == 1);
    CHECK(bytes == 32U * sizeof(std::uint32_t));
    want[0] = 100U;
    CHECK(read(t.tensor("positions")) == want);

    // Trace capture + replay of run_dpos advances positions/counter identically without reallocating.
    const ttnn::MeshTraceId tid = ttnn::operations::trace::begin_trace_capture(&device(), ttnn::QueueId(0));
    s.program->run_dpos();
    ttnn::operations::trace::end_trace_capture(&device(), tid, ttnn::QueueId(0));
    s.program->prepare_step_inputs({.use_demb = false, .use_dpos = true, .seed_dpos = true, .dpos_seed = 500});
    CHECK(s.program->write_tables(0) == 1);
    ttnn::operations::trace::execute_trace(&device(), tid, ttnn::QueueId(0), false);
    ttnn::operations::trace::execute_trace(&device(), tid, ttnn::QueueId(0), false);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    want[0] = 501U;
    CHECK(read(t.tensor("positions")) == want);
    want[0] = 502U;
    CHECK(read(t.tensor("dpos.counter")) == want);
    ttnn::operations::trace::release_trace(&device(), tid);
}

TEST_CASE("StepTables batched: 1 H2D write across M_live=1/4 and (use_dpos, use_demb), no clobber, no alloc, trace") {
    Shape s(32);
    qwen4::StepTables& t = s.qwen().env().tables;

    // 1. Steady-state decode across M_live = 1 and M_live = 4 (--spec 3) and all 4 (use_dpos, use_demb) combinations:
    // every step issues exactly 1 contiguous H2D write, with zero per-step allocations, and never clobbers device
    // positions/dpos.counter when use_dpos=true.
    for (const bool use_dpos : {false, true}) {
        for (const bool use_demb : {false, true}) {
            for (const std::size_t m_live : {std::size_t{1}, std::size_t{4}}) {
                CAPTURE(use_dpos);
                CAPTURE(use_demb);
                CAPTURE(m_live);
                // Seed dpos when use_dpos=true so device holds 300 in positions and 301 in dpos.counter.
                if (use_dpos) {
                    s.program->prepare_step_inputs(
                        {.use_demb = false, .use_dpos = true, .seed_dpos = true, .dpos_seed = 300});
                    s.program->write_tables(0);
                    s.program->run_dpos();
                    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
                }

                // Warm step (populates any cached slab slice view) followed by steady-state step with changing tables.
                std::vector<std::int32_t> toks_a(m_live);
                std::vector<std::int32_t> toks_b(m_live);
                for (std::size_t i = 0; i < m_live; ++i) {
                    toks_a[i] = static_cast<std::int32_t>(100 + i);
                    toks_b[i] = static_cast<std::int32_t>(200 + i);
                }
                const dense::Step step_a{
                    .mode = dense::Mode::Decode, .tokens = toks_a, .start_pos = 120, .logits = dense::Logits::Last};
                const dense::Step step_b{
                    .mode = dense::Mode::Decode, .tokens = toks_b, .start_pos = 124, .logits = dense::Logits::Last};

                s.program->tables({&step_a, 1});
                s.program->prepare_step_inputs(
                    {.use_demb = use_demb, .use_dpos = use_dpos, .tokens = toks_a, .pad_token_id = 0U});
                CHECK(s.program->write_tables(0) == 1);

                ttiom::test::dense::expect_no_allocation(device(), [&] {
                    s.program->tables({&step_b, 1});
                    s.program->prepare_step_inputs(
                        {.use_demb = use_demb, .use_dpos = use_dpos, .tokens = toks_b, .pad_token_id = 0U});
                    CHECK(s.program->write_tables(0) == 1);
                });

                // Verify device contents of 1-page and multi-page tables match host, and skipped positions/dpos.counter
                // were not clobbered by the batched slab write.
                if (use_dpos) {
                    std::vector<std::uint32_t> want_pos(32, 0U);
                    want_pos[0] = 300U;
                    std::vector<std::uint32_t> want_cnt(32, 0U);
                    want_cnt[0] = 301U;
                    CHECK(read(t.tensor("positions")) == want_pos);
                    CHECK(read(t.tensor("dpos.counter")) == want_cnt);
                } else {
                    CHECK(read(t.tensor("positions")) == t.host("positions", 0));
                }
                CHECK(read(t.tensor("head_row")) == t.host("head_row", 0));
                CHECK(read(t.tensor("live_rows")) == t.host("live_rows", 0));
                CHECK(read(t.tensor("head_rows")) == t.host("head_rows", 0));
                CHECK(read(t.tensor("gdn.parts")) == t.host("gdn.parts", 0));
                CHECK(read(t.tensor("qsa.positions")) == t.host("qsa.positions", 0));
                CHECK(read(t.tensor("qsa.windows")) == t.host("qsa.windows", 0));
                CHECK(read(t.tensor("qsa.list_tails")) == t.host("qsa.list_tails", 0));
                if (use_demb) {
                    CHECK(read(t.tensor("token_ids")) == t.host("token_ids", 0));
                }
            }
        }
    }

    // 2. Metal trace capture + replay across multiple steps with changing table contents (1-page and multi-page
    // tables): trace reads fixed slab-view addresses and produces bitwise-identical outputs across steps.
    const auto make_dst = [&](const ttnn::Shape& sh) {
        const tt::tt_metal::TensorSpec spec(
            sh,
            tt::tt_metal::TensorLayout(
                ttnn::DataType::UINT32,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{}));
        return ttnn::Tensor::from_vector(std::vector<std::uint32_t>(sh.volume(), 0U), spec, &device());
    };
    ttnn::Tensor pos_out = make_dst(ttnn::Shape({1, 1, 1, 32}));
    ttnn::Tensor win_out = make_dst(ttnn::Shape({1, 1, 32, 2}));
    ttnn::Tensor tail_out = make_dst(ttnn::Shape({1, 1, 32, 2}));

    auto copy_tables = [&] {
        ttnn::copy(ttnn::reshape(t.tensor("positions"), ttnn::Shape({1, 1, 1, 32})), pos_out);
        ttnn::copy(ttnn::reshape(t.tensor("qsa.windows"), ttnn::Shape({1, 1, 32, 2})), win_out);
        ttnn::copy(t.tensor("qsa.list_tails"), tail_out);
    };
    // Warm up program cache before trace capture.
    copy_tables();
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));

    const ttnn::MeshTraceId tid = ttnn::operations::trace::begin_trace_capture(&device(), ttnn::QueueId(0));
    copy_tables();
    ttnn::operations::trace::end_trace_capture(&device(), tid, ttnn::QueueId(0));

    for (std::uint32_t step_idx = 0; step_idx < 3U; ++step_idx) {
        const std::vector<std::int32_t> toks{static_cast<std::int32_t>(10 + step_idx), 20, 30, 40};
        const dense::Step step{
            .mode = dense::Mode::Decode,
            .tokens = toks,
            .start_pos = static_cast<std::int64_t>(400U + (step_idx * 17U)),
            .logits = dense::Logits::Last};
        s.program->tables({&step, 1});
        s.program->prepare_step_inputs({.use_demb = true, .use_dpos = false, .tokens = toks, .pad_token_id = 0U});
        CHECK(s.program->write_tables(0) == 1);
        ttnn::operations::trace::execute_trace(&device(), tid, ttnn::QueueId(0), false);
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
        CHECK(read(pos_out) == t.host("positions", 0));
        CHECK(read(win_out) == t.host("qsa.windows", 0));
        CHECK(read(tail_out) == t.host("qsa.list_tails", 0));
    }
    ttnn::operations::trace::release_trace(&device(), tid);
}
