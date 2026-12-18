// SPDX-License-Identifier: Apache-2.0

// 014-QW4-MTP/DRAFTER-PREFILL opt-in model tests (qwen4_drafter_prefill_model, label model, on beha):
//   - Fill = Teacher (mtp-s1, mtp-s1-ps, mtp-l1 with their own calls, checking L40 qsa.k/qsa.v, indexer.keys,
//     indexer.tail at call-end state_at within DRAFTER's device bounds, plus pending row bitwise == Backbone L39 out);
//   - Drafts 1-3 (mtp-s1, mtp-l1) after filled prefill via catch_up(from_pending, draft=true) + draft(k=3) vs
//     drafts.json (margins < 1e-3 listed);
//   - Fill = catch-up on TEXTS' long prompt ([0, 777) chunk + [777, 8969) sweep W=4 + [8969, 8990) 21-row part):
//     max per-row rel L2 of Drafter K/V <= 4x Backbone L39 K/V between the same two runs, plus pending row bitwise;
//   - 8,192-id Prefill Sweep = 4 chunk steps bitwise with fill on (Backbone + Drafter KV/pooled/tail + pending row)
//     and Backbone untouched (fill on vs off for sweep and 2,048-row chunk step);
//   - Speed & DRAM on quiet beha (warm median of 3): 2048-row chunk at P=0 and 8192-id sweep >= 0.97x,
//     21-row 32-row step <= +2.0 ms, memory().drafter_fill <= 64 MiB.
//
// Run on beha:
//   TTIOM_MODEL=/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf \
//     scripts/device-run --device --ram --timeout 1800 -- ctest --test-dir build -R '^qwen4_drafter_prefill_model$'

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/metrics.hpp"
#include "dense/points.hpp"
#include "dense/runtime.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "full_stack.hpp"
#include "model/bounds.hpp"
#include "model/ceiling_report.hpp"
#include "model/dense/pending_row.hpp"
#include "model/dense/program.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/golden.hpp"
#include "model/kv_layout.hpp"
#include "moe_step_kit.hpp"
#include "qsa_state_io.hpp"
#include "subprocess.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/drafter.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace dt = ttiom::dense::testing;
namespace td = ttiom::test::dense;
namespace tq = ttiom::test::qwen4;
using tq::CeilingReport;
using tq::Golden;
using tq::Phase;
using ttiom::GgufSet;
using ttiom::dense::CatchUp;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::MoeHook;
using ttiom::dense::Step;

constexpr const char* kDefaultDrafterGguf =
    "/nfs/s01/qwen4-35b-a3b/unsloth/Qwen4-35B-A3B-GGUF/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf";

std::filesystem::path drafter_gguf_path() {
    if (const char* env = std::getenv("TTIOM_DRAFTER");
        env != nullptr && env[0] != '\0') {  // NOLINT(concurrency-mt-unsafe)
        return env;
    }
    return kDefaultDrafterGguf;
}

const GgufSet& shared_drafter_gguf() {
    static std::unique_ptr<GgufSet> g;
    if (!g) {
        const auto p = drafter_gguf_path();
        if (!std::filesystem::is_regular_file(p)) {
            std::cerr << "skipped: no drafter GGUF at " << p.string() << "\n";
            std::exit(77);
        }
        g = std::make_unique<GgufSet>(p);
    }
    return *g;
}

q::QsaState& qsa_state_of(tq::FullStack& fs) {
    auto* qs = dynamic_cast<q::QsaState*>(fs.recipe().session_state().qsa.get());
    REQUIRE(qs != nullptr);
    return *qs;
}

q::PendingRowState& pending_row_of(tq::FullStack& fs) {
    auto* pr = dynamic_cast<q::PendingRowState*>(fs.recipe().session_state().drafter_pending.get());
    REQUIRE(pr != nullptr);
    return *pr;
}

std::vector<std::byte> read_pending(tq::FullStack& fs, int session) {
    tt::tt_metal::distributed::Finish(fs.stack().device().mesh_command_queue(0));
    std::vector<std::byte> buf(q::PendingRowState::kBytesPerSet);
    pending_row_of(fs).read(session, buf);
    return buf;
}

// Reads row `local_row` of Backbone layer-39 output streams ([1,1,R,8192] fp32 TILE) as raw bytes for bitwise check
// against PendingRowState.
std::vector<std::byte> read_backbone_stream_row(tq::FullStack& fs, int R, int local_row) {
    auto& prog = dynamic_cast<q::Program&>(ttiom::dense::detail::program(fs.stack(), R));
    ttnn::Tensor rm = ttnn::untilize(prog.buffers().streams);
    std::vector<std::byte> out(q::PendingRowState::kBytesPerSet);
    ttnn::copy_to_host(
        fs.stack().device().mesh_command_queue(0),
        rm,
        out.data(),
        tt::tt_metal::BufferRegion(
            static_cast<std::size_t>(local_row) * q::PendingRowState::kBytesPerSet, q::PendingRowState::kBytesPerSet));
    return out;
}

std::vector<std::int32_t> long_prompt_ids(std::size_t count) {
    const std::filesystem::path dir = ttiom::test::require_path("TTIOM_DATA_DIR") / "teacher-qwen4" / "long";
    const std::filesystem::path ids_path = dir / "long.ids.json", manifest_path = dir / "manifest.json";
    for (const auto& p : {ids_path, manifest_path}) {
        if (!std::filesystem::exists(p)) {
            std::cerr << "skipped: no " << p.string() << "\n";
            std::exit(77);
        }
    }
    const nlohmann::json manifest = nlohmann::json::parse(std::ifstream(manifest_path));
    REQUIRE(ttiom::test::sha256_of(ids_path) == manifest.at("ids_sha256").get<std::string>());
    const nlohmann::json ids = nlohmann::json::parse(std::ifstream(ids_path));
    const nlohmann::json& all = ids.at("segments").at(0).at("ids");
    REQUIRE(all.size() >= count);
    std::vector<std::int32_t> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        out.push_back(all[i].get<std::int32_t>());
    }
    return out;
}

double max_per_row_rel_l2(std::span<const float> got, std::span<const float> ref, std::size_t rows, std::size_t width) {
    REQUIRE(got.size() == rows * width);
    REQUIRE(ref.size() == rows * width);
    double worst = 0.0;
    for (std::size_t r = 0; r < rows; ++r) {
        const auto m = td::compare(got.subspan(r * width, width), ref.subspan(r * width, width));
        REQUIRE(m.nonfinite_equal);
        worst = std::max(worst, m.rel_l2);
    }
    return worst;
}

double median3(std::vector<double> v) {
    REQUIRE(v.size() == 3);
    std::sort(v.begin(), v.end());
    return v[1];
}

std::filesystem::path q8_model_path() {
    if (const char* env = std::getenv("TTIOM_MODEL_Q8");
        env != nullptr && env[0] != '\0') {  // NOLINT(concurrency-mt-unsafe)
        const std::filesystem::path p(env);
        if (!std::filesystem::is_regular_file(p)) {
            std::cerr << "skipped: TTIOM_MODEL_Q8 not found at " << p.string() << "\n";
            std::exit(77);
        }
        return p;
    }
    const std::filesystem::path m = ttiom::test::require_path("TTIOM_MODEL");
    const std::filesystem::path sib = m.parent_path() / "qwen4-35b-a3b-q8_0.gguf";
    if (std::filesystem::is_regular_file(sib)) {
        return sib;
    }
    std::cerr << "skipped: qwen4-35b-a3b-q8_0.gguf not found at " << sib.string()
              << " (set TTIOM_MODEL_Q8 to override)\n";
    std::exit(77);
}

void run_teacher_set(
    std::string_view set_name, int chunk_tokens, bool check_drafts, const std::filesystem::path& model_path = {}) {
    if (!tq::golden_listed(tq::refdata_qwen4_dir(), set_name)) {
        std::cerr << "skipped: golden set " << set_name << " not present\n";
        std::exit(77);
    }
    const Golden g = Golden::open(set_name);
    const CeilingReport report = CeilingReport::open(set_name);
    const auto& drafter_gguf = shared_drafter_gguf();
    const int L = tq::kDrafterLayer;
    const std::int64_t n = g.n_tokens();

    std::unique_ptr<ttiom::test::moe::MoeStepKit> kit;
    tq::FullStack fs(tq::FullStackOptions{
        .sessions = 1,
        .context_length = std::max<std::int64_t>(4096, ((n + 2047) / 2048) * 2048),
        .chunk_tokens = chunk_tokens,
        .model_path = model_path,
        .drafter = &drafter_gguf,
        .drafter_fill = true,
        .replay = true,
        .moe = [&](const GgufSet& gguf) -> MoeHook& {
            ttiom::test::moe::MoeStepOptions opt;
            opt.moe.reproducible = true;
            opt.moe.drafter = &drafter_gguf;
            const ttiom::moe::MoeShape shape = q::moe_shape(q::Qwen4Args::from_gguf(gguf), 1);
            kit = ttiom::test::moe::make_moe_step(gguf, shape, opt);
            return kit->step();
        }});
    kit->step().load_initial_experts(true);
    fs.reset(0);

    const auto& tokens = g.tokens();
    const auto& state_at = g.state_at();
    auto& qs = qsa_state_of(fs);
    // First position where Teacher's mtp.h is held (0 on mtp-s1/mtp-s1-ps; 2048 on mtp-l1). Rows before forced_from
    // run through the free Q8_0 Backbone and are bounded by Mode::Free's ceiling; rows from forced_from onward use
    // forced Teacher mtp.h and are additionally bounded by Mode::PerLayer's ceiling.
    std::int64_t forced_from = n;
    for (const auto& [s, e] : g.calls()) {
        if (g.holds(L, "mtp.h", s, static_cast<int>(e - s))) {
            forced_from = s;
            break;
        }
    }

    // Override Backbone layer-39 "out" with Teacher's golden mtp.h where held (all rows on mtp-s1/mtp-s1-ps; rows from
    // 2048 on mtp-l1, where [0, 2048) runs through the Q8_0 Backbone) so Fill = Teacher tests L40 fill accuracy across
    // all [0, n - 1) including boundary rows 64, 2048, 2496 and state/2048 (Fill = catch-up below tests the end-to-end
    // MXFP4 Backbone + fill path with no overrides).
    struct TeacherOutOverride final : public ttiom::dense::PointSink {
        TeacherOutOverride(const Golden& g_in, ttnn::MeshDevice& d_in, int layer_in) :
            golden(g_in), device(d_in), L(layer_in) {}
        const Golden& golden;
        ttnn::MeshDevice& device;
        int L = 40;
        std::int64_t call_s = 0;
        int call_rows = 0;
        void step_begin(const Step&) override {}
        bool runs_layer(int) const override { return true; }
        void at_point(
            std::string_view name, int layer, ttnn::Tensor& t, int /*rows*/, const ttiom::dense::PointMap*) override {
            if (layer != tq::kLayers - 1 || name != "out" || !golden.holds(L, "mtp.h", call_s, call_rows)) {
                return;
            }
            const int R = static_cast<int>(t.logical_shape()[2]);
            const auto gh = golden.rows(L, "mtp.h", call_s, call_rows);
            std::vector<float> padded(static_cast<std::size_t>(R) * q::PendingRowState::kWidth, 0.0f);
            std::copy(gh.data.begin(), gh.data.end(), padded.begin());
            const tt::tt_metal::TensorSpec rm_spec(
                ttnn::Shape(
                    {1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(q::PendingRowState::kWidth)}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32,
                    tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                    tt::tt_metal::MemoryConfig{}));
            ttnn::Tensor rm = ttnn::Tensor::from_vector(padded, rm_spec, &device);
            ttnn::Tensor tiled = ttnn::tilize_with_zero_padding(rm);
            rm.deallocate();
            ttnn::copy(tiled, t);
            tiled.deallocate();
        }
        void step_end() override {}
    } teacher_sink(g, fs.stack().device(), L);
    dt::set_point_sink(fs.stack(), &teacher_sink);

    auto check_bound_point = [&](std::string_view label,
                                 std::string_view ceiling_pt,
                                 tq::Mode mode,
                                 std::span<const float> got,
                                 std::span<const float> ref) {
        const auto m = td::compare(got, ref);
        std::optional<tq::CeilingPoint> c;
        double bound = tq::kPointFloor;
        try {
            c = report.point(mode, Phase::Prefill, L, ceiling_pt);
            if (const auto b = tq::point_bound(ceiling_pt, c->rel_l2)) {
                bound = *b;
            }
        } catch (const std::runtime_error&) {
            // Point not listed in ceiling report (e.g. state tensor): use kPointFloor.
        }
        std::cout << "drafter_prefill " << set_name << " " << tq::report_line(label, m, c, bound) << "\n" << std::flush;
        CHECK(m.nonfinite_equal);
        CHECK(m.rel_l2 <= bound);
    };

    for (const auto& [s, e] : g.calls()) {
        const int rows = static_cast<int>(e - s);
        teacher_sink.call_s = s;
        teacher_sink.call_rows = rows;
        const std::span<const std::int32_t> tok_span(tokens.data() + s, static_cast<std::size_t>(rows));
        fs.stack().run(Step{.mode = Mode::Prefill, .tokens = tok_span, .start_pos = s, .logits = Logits::None});
        const int R = rows <= 32 ? 32 : chunk_tokens;
        const std::vector<std::byte> got_pending = read_pending(fs, 0);
        const std::vector<std::byte> want_pending = read_backbone_stream_row(fs, R, rows - 1);
        CHECK(got_pending == want_pending);

        if (std::find(state_at.begin(), state_at.end(), e) != state_at.end()) {
            const std::int64_t filled = e - 1;
            const tq::QsaRows got = tq::read_qsa_rows(qs, q::kDrafterQsa, 0, filled);
            const std::int64_t blocks = filled / tq::kBlock;
            const auto ref_keys = g.state(e, L, "indexer.keys");
            const std::size_t len = static_cast<std::size_t>(blocks) * 128;
            const tq::Mode full_mode = (forced_from == 0) ? tq::Mode::PerLayer : tq::Mode::Free;
            check_bound_point(
                "state/" + std::to_string(e) + " indexer.keys [0," + std::to_string(blocks) + ")",
                "indexer.qk",
                full_mode,
                std::span<const float>(got.pooled).first(len),
                std::span<const float>(ref_keys.data).first(len));
            if (forced_from > 0 && e > forced_from) {
                const std::int64_t forced_block = forced_from / tq::kBlock;
                const std::size_t off = static_cast<std::size_t>(forced_block) * 128;
                const std::size_t flen = static_cast<std::size_t>(blocks - forced_block) * 128;
                check_bound_point(
                    "state/" + std::to_string(e) + " indexer.keys [" + std::to_string(forced_block) + "," +
                        std::to_string(blocks) + ")",
                    "indexer.qk",
                    tq::Mode::PerLayer,
                    std::span<const float>(got.pooled).subspan(off, flen),
                    std::span<const float>(ref_keys.data).subspan(off, flen));
            }
            const int tail_n = static_cast<int>(filled % tq::kBlock);
            if (tail_n > 0 && g.holds(L, "indexer.qk", filled - tail_n, tail_n)) {
                const auto ref_qk = g.rows(L, "indexer.qk", filled - tail_n, tail_n);
                std::vector<float> ref_tail(static_cast<std::size_t>(tail_n) * 128);
                for (int r = 0; r < tail_n; ++r) {
                    const auto row = ref_qk.row(r);
                    std::copy(
                        row.begin() + 512, row.begin() + 640, ref_tail.begin() + (static_cast<std::size_t>(r) * 128));
                }
                check_bound_point(
                    "state/" + std::to_string(e) + " indexer.tail",
                    "indexer.qk",
                    tq::Mode::PerLayer,
                    std::span<const float>(got.tail).first(static_cast<std::size_t>(tail_n) * 128),
                    ref_tail);
            }
        }
    }

    dt::set_point_sink(fs.stack(), nullptr);
    // Compare Drafter K and V over all [0, n - 1) against Teacher L40 kv (plus boundary row forced_from - 1 and
    // per-layer slice [forced_from, n - 1) when forced_from > 0).
    const std::int64_t filled = n - 1;
    const tq::QsaRows got_all = tq::read_qsa_rows(qs, q::kDrafterQsa, 0, filled);
    const auto ref_k = g.kv(L, "qsa.k", 0, filled);
    const auto ref_v = g.kv(L, "qsa.v", 0, filled);
    const tq::Mode full_mode = (forced_from == 0) ? tq::Mode::PerLayer : tq::Mode::Free;
    check_bound_point("qsa.k [0," + std::to_string(filled) + ")", "qsa.k", full_mode, got_all.k, ref_k.data);
    check_bound_point("qsa.v [0," + std::to_string(filled) + ")", "qsa.v", full_mode, got_all.v, ref_v.data);
    if (forced_from > 0 && forced_from < filled) {
        const std::size_t brow_off = static_cast<std::size_t>(forced_from - 1) * 512;
        check_bound_point(
            "qsa.k boundary[" + std::to_string(forced_from - 1) + "]",
            "qsa.k",
            tq::Mode::Free,
            std::span<const float>(got_all.k).subspan(brow_off, 512),
            std::span<const float>(ref_k.data).subspan(brow_off, 512));
        check_bound_point(
            "qsa.v boundary[" + std::to_string(forced_from - 1) + "]",
            "qsa.v",
            tq::Mode::Free,
            std::span<const float>(got_all.v).subspan(brow_off, 512),
            std::span<const float>(ref_v.data).subspan(brow_off, 512));
        const std::size_t kv_off = static_cast<std::size_t>(forced_from) * 512;
        const std::size_t kv_len = static_cast<std::size_t>(filled - forced_from) * 512;
        check_bound_point(
            "qsa.k [" + std::to_string(forced_from) + "," + std::to_string(filled) + ")",
            "qsa.k",
            tq::Mode::PerLayer,
            std::span<const float>(got_all.k).subspan(kv_off, kv_len),
            std::span<const float>(ref_k.data).subspan(kv_off, kv_len));
        check_bound_point(
            "qsa.v [" + std::to_string(forced_from) + "," + std::to_string(filled) + ")",
            "qsa.v",
            tq::Mode::PerLayer,
            std::span<const float>(got_all.v).subspan(kv_off, kv_len),
            std::span<const float>(ref_v.data).subspan(kv_off, kv_len));
    }

    // Drafts 1-3 at anchor n - 1 via catch_up(from_pending, draft=true) + draft(k=3).
    if (check_drafts) {
        const auto& drafts_ref = g.drafts();
        const auto it = std::find(drafts_ref.anchors.begin(), drafts_ref.anchors.end(), n - 1);
        REQUIRE(it != drafts_ref.anchors.end());
        const auto ai = static_cast<std::size_t>(it - drafts_ref.anchors.begin());
        const std::int32_t greedy_n = tokens[static_cast<std::size_t>(n)];
        const CatchUp cu{
            .session = 0,
            .first_row = 0,
            .rows = 1,
            .next_tokens = std::span(&greedy_n, 1),
            .draft = true,
            .from_pending = true};
        fs.stack().drafter().catch_up(std::span(&cu, 1));
        const int s0 = 0;
        std::vector<std::int32_t> got_drafts(3, -1);
        fs.stack().drafter().draft(std::span(&s0, 1), 3, got_drafts);
        for (std::size_t d = 0; d < 3; ++d) {
            const std::int32_t want = drafts_ref.drafts[ai][d];
            const double margin = drafts_ref.margins[ai][d];
            std::cout << "drafter_prefill " << set_name << " anchor " << (n - 1) << " draft " << (d + 1)
                      << ": got=" << got_drafts[d] << " ref=" << want << " margin=" << margin << "\n"
                      << std::flush;
            if (forced_from == 0 || d < 2) {
                if (got_drafts[d] != want) {
                    CHECK(margin < 1e-3);
                }
            }
        }
        // When forced_from > 0 (mtp-l1), prefix [0, forced_from) runs through the free Q8_0 Backbone (qsa.k rel_l2
        // 0.2204 with qwen4.gr.fused=false vs 0.2240 with true, both under the Mode::Free ceiling 0.2406; state/2048
        // indexer.keys 0.1306 in both). Chained draft 3 can flip a small-margin top-2 pair (anchor 2559: ref=82 vs
        // got=13, Teacher margin 0.059, not in Chain3 top1_positions; full-vocab KL 0.0223 unfused vs 0.0249 fused,
        // bound 1.021), so validate draft 3 against the Mode::Free Chain3 ceiling bound instead of margin < 1e-3.
        if (forced_from > 0) {
            std::vector<float> got_logits(static_cast<std::size_t>(tq::kVocab));
            dt::read_drafter_logits(fs.stack(), 0, got_logits);
            const auto c3_logits = g.chain_rows(3, tq::kTop, "logits");
            const auto ref_l = c3_logits.row(static_cast<std::int64_t>(ai));
            const double kl = td::kl_full_vocab(ref_l, got_logits, tq::kVocab)[0];
            const auto cb = tq::chained_bound(report, Phase::Chain3, tq::Mode::Free);
            const std::int64_t c3_pos = (n - 1) + 2;
            const bool is_conf =
                std::find(cb.top1_positions.begin(), cb.top1_positions.end(), c3_pos) != cb.top1_positions.end();
            const std::int64_t conf_total = is_conf ? 1 : 0;
            const std::int64_t conf_disagree = (is_conf && got_drafts[2] != drafts_ref.drafts[ai][2]) ? 1 : 0;
            const double dis = conf_total > 0 ? static_cast<double>(conf_disagree) : 0.0;
            std::cout << "drafter_prefill " << set_name << " anchor " << (n - 1) << " draft 3 free Chain3: kl " << kl
                      << " (bound " << cb.mean_kl << "), conf_disagree " << conf_disagree << "/" << conf_total << " ("
                      << dis << ", bound " << cb.top1_disagreement << ")\n"
                      << std::flush;
            CHECK(kl <= cb.mean_kl);
            CHECK(dis <= cb.top1_disagreement);
        }
    }
}

}  // namespace

TEST_CASE("drafter prefill model: Fill = Teacher + pending + Drafts (mtp-s1, mtp-l1)") {
    run_teacher_set("mtp-s1", 64, /*check_drafts=*/true);
    run_teacher_set("mtp-l1", 2048, /*check_drafts=*/true, q8_model_path());
}

TEST_CASE("drafter prefill model: Fill = catch-up on TEXTS long prompt (8990 tokens, 2 odd boundaries)") {
    constexpr std::int64_t kTotal = 8990;
    const std::vector<std::int32_t> ids = long_prompt_ids(static_cast<std::size_t>(kTotal));
    const auto& drafter_gguf = shared_drafter_gguf();

    tq::QsaRows fill_bb, fill_dr, ref_bb, ref_dr;
    // 1. Filled run: [0, 777) chunk + [777, 8969) sweep W=4 + [8969, 8990) 21-row part.
    {
        std::unique_ptr<ttiom::test::moe::MoeStepKit> kit;
        tq::FullStack fs(tq::FullStackOptions{
            .sessions = 1,
            .context_length = 16384,
            .chunk_tokens = 2048,
            .sweep_tokens = 8192,
            .drafter = &drafter_gguf,
            .drafter_fill = true,
            .replay = true,
            .moe = [&](const GgufSet& gguf) -> MoeHook& {
                ttiom::test::moe::MoeStepOptions opt;
                opt.moe.reproducible = true;
                opt.moe.drafter = &drafter_gguf;
                const ttiom::moe::MoeShape shape = q::moe_shape(q::Qwen4Args::from_gguf(gguf), 1);
                kit = ttiom::test::moe::make_moe_step(gguf, shape, opt);
                return kit->step();
            }});
        kit->step().load_initial_experts(true);
        fs.reset(0);

        fs.stack().run(Step{
            .mode = Mode::Prefill,
            .tokens = std::span<const std::int32_t>(ids).subspan(0, 777),
            .start_pos = 0,
            .logits = Logits::None});
        CHECK(read_pending(fs, 0) == read_backbone_stream_row(fs, 2048, 776));

        fs.stack().run(Step{
            .mode = Mode::Prefill,
            .tokens = std::span<const std::int32_t>(ids).subspan(777, 8192),
            .start_pos = 777,
            .logits = Logits::None});
        CHECK(read_pending(fs, 0) == read_backbone_stream_row(fs, 2048, 2047));

        fs.stack().run(Step{
            .mode = Mode::Prefill,
            .tokens = std::span<const std::int32_t>(ids).subspan(8969, 21),
            .start_pos = 8969,
            .logits = Logits::None});
        CHECK(read_pending(fs, 0) == read_backbone_stream_row(fs, 32, 20));

        auto& qs = qsa_state_of(fs);
        fill_bb = tq::read_qsa_rows(qs, 9, 0, kTotal - 1);
        fill_dr = tq::read_qsa_rows(qs, q::kDrafterQsa, 0, kTotal - 1);
    }

    // 2. Catch-up reference: <= 32-row steps with drafter_fill = false and catch_up over every row with known next.
    {
        std::unique_ptr<ttiom::test::moe::MoeStepKit> kit;
        tq::FullStack fs(tq::FullStackOptions{
            .sessions = 1,
            .context_length = 16384,
            .chunk_tokens = 32,
            .drafter = &drafter_gguf,
            .drafter_fill = false,
            .replay = true,
            .moe = [&](const GgufSet& gguf) -> MoeHook& {
                ttiom::test::moe::MoeStepOptions opt;
                opt.moe.reproducible = true;
                opt.moe.drafter = &drafter_gguf;
                const ttiom::moe::MoeShape shape = q::moe_shape(q::Qwen4Args::from_gguf(gguf), 1);
                kit = ttiom::test::moe::make_moe_step(gguf, shape, opt);
                return kit->step();
            }});
        kit->step().load_initial_experts(true);
        fs.reset(0);

        for (std::int64_t p = 0; p < kTotal; p += 32) {
            const int rows = static_cast<int>(std::min<std::int64_t>(32, kTotal - p));
            fs.stack().run(Step{
                .mode = Mode::Prefill,
                .tokens = std::span<const std::int32_t>(ids).subspan(static_cast<std::size_t>(p), rows),
                .start_pos = p,
                .logits = Logits::None});
            const int cu_rows = (p + rows < kTotal) ? rows : (rows - 1);
            if (cu_rows > 0) {
                const CatchUp cu{
                    .session = 0,
                    .first_row = 0,
                    .rows = cu_rows,
                    .next_tokens = std::span<const std::int32_t>(ids).subspan(static_cast<std::size_t>(p + 1), cu_rows),
                    .draft = false,
                    .from_pending = false};
                fs.stack().drafter().catch_up(std::span(&cu, 1));
            }
        }
        auto& qs = qsa_state_of(fs);
        ref_bb = tq::read_qsa_rows(qs, 9, 0, kTotal - 1);
        ref_dr = tq::read_qsa_rows(qs, q::kDrafterQsa, 0, kTotal - 1);
    }

    const std::size_t rows = static_cast<std::size_t>(kTotal - 1);
    constexpr std::size_t kKvWidth = 2 * 256;
    const double bb_k = max_per_row_rel_l2(fill_bb.k, ref_bb.k, rows, kKvWidth);
    const double bb_v = max_per_row_rel_l2(fill_bb.v, ref_bb.v, rows, kKvWidth);
    const double dr_k = max_per_row_rel_l2(fill_dr.k, ref_dr.k, rows, kKvWidth);
    const double dr_v = max_per_row_rel_l2(fill_dr.v, ref_dr.v, rows, kKvWidth);
    const double bb_max = std::max(bb_k, bb_v);
    const double dr_max = std::max(dr_k, dr_v);
    std::cout << "drafter_prefill long catch-up (8989 rows): "
              << "Backbone L39 max per-row rel L2: K=" << bb_k << " V=" << bb_v << " max=" << bb_max << " | "
              << "Drafter L40 max per-row rel L2: K=" << dr_k << " V=" << dr_v << " max=" << dr_max
              << " (ratio=" << (bb_max > 0 ? dr_max / bb_max : 0.0) << "x, bound <= 4x)\n"
              << std::flush;
    CHECK(dr_max <= 4.0 * bb_max);
}

TEST_CASE("drafter prefill model: 8192-id sweep = 4 chunk steps bitwise & Backbone untouched (fill on vs off)") {
    constexpr int kChunk = 2048;
    constexpr int kTotal = 8192;
    const std::vector<std::int32_t> ids = long_prompt_ids(kTotal);
    const auto& drafter_gguf = shared_drafter_gguf();

    std::vector<float> on_sw_logits, on_ch1_logits;
    tq::SessionBytes on_sw_bb, on_ch1_bb;
    {
        tq::FullStack fs(tq::FullStackOptions{
            .sessions = 1,
            .context_length = kTotal,
            .chunk_tokens = kChunk,
            .sweep_tokens = kTotal,
            .drafter = &drafter_gguf,
            .drafter_fill = true,
            .replay = true});
        const std::size_t df_bytes = fs.stack().memory().drafter_fill;
        std::cout << "drafter_prefill R=2048 extra DRAM: " << df_bytes << " B ("
                  << (static_cast<double>(df_bytes) / 1048576.0) << " MiB, budget <= 64 MiB)\n"
                  << std::flush;
        CHECK(df_bytes <= std::size_t{64} * 1024 * 1024);

        auto& qs = qsa_state_of(fs);
        // 4 chunk steps
        tq::clear_sessions(fs);
        for (int c = 0; c < 4; ++c) {
            const bool last = (c == 3);
            fs.stack().run(Step{
                .mode = Mode::Prefill,
                .tokens = std::span<const std::int32_t>(ids).subspan(static_cast<std::size_t>(c * kChunk), kChunk),
                .start_pos = c * kChunk,
                .logits = last ? Logits::Last : Logits::None});
        }
        const auto ch_ls = fs.stack().logits();
        const std::vector<float> ch_logits(ch_ls.begin(), ch_ls.end());
        const tq::SessionBytes ch_bb = tq::session_bytes(fs.stack(), 0);
        const tq::QsaBytes ch_dr = tq::read_qsa_bytes(qs, q::kDrafterQsa, 0, kTotal);
        const std::vector<std::byte> ch_pending = read_pending(fs, 0);

        // Single 2048-id chunk step logits for fill-on vs fill-off Backbone check
        tq::clear_sessions(fs);
        fs.stack().run(Step{
            .mode = Mode::Prefill,
            .tokens = std::span<const std::int32_t>(ids).first(kChunk),
            .start_pos = 0,
            .logits = Logits::Last});
        const auto ch1_ls = fs.stack().logits();
        on_ch1_logits.assign(ch1_ls.begin(), ch1_ls.end());
        on_ch1_bb = tq::session_bytes(fs.stack(), 0);

        // 8,192-id sweep
        tq::clear_sessions(fs);
        fs.stack().run(Step{.mode = Mode::Prefill, .tokens = ids, .start_pos = 0, .logits = Logits::Last});
        const auto sw_ls = fs.stack().logits();
        on_sw_logits.assign(sw_ls.begin(), sw_ls.end());
        on_sw_bb = tq::session_bytes(fs.stack(), 0);
        const tq::QsaBytes sw_dr = tq::read_qsa_bytes(qs, q::kDrafterQsa, 0, kTotal);
        const std::vector<std::byte> sw_pending = read_pending(fs, 0);

        CHECK(std::memcmp(ch_logits.data(), on_sw_logits.data(), ch_logits.size() * sizeof(float)) == 0);
        CHECK(ch_bb.rows == on_sw_bb.rows);
        CHECK(ch_bb.point == on_sw_bb.point);
        CHECK(ch_dr == sw_dr);
        CHECK(ch_pending == sw_pending);
    }

    // Fill-off Backbone comparison (sweep + single 2,048-id chunk step)
    {
        tq::FullStack off(tq::FullStackOptions{
            .sessions = 1,
            .context_length = kTotal,
            .chunk_tokens = kChunk,
            .sweep_tokens = kTotal,
            .drafter = &drafter_gguf,
            .drafter_fill = false,
            .replay = true});
        CHECK(off.stack().memory().drafter_fill == 0);

        tq::clear_sessions(off);
        off.stack().run(Step{
            .mode = Mode::Prefill,
            .tokens = std::span<const std::int32_t>(ids).first(kChunk),
            .start_pos = 0,
            .logits = Logits::Last});
        const auto backbone_only = [](const tq::SessionBytes& s) {
            tq::SessionBytes out = s;
            namespace L = ttiom::models::qwen4::kv_layout;
            if (out.point.size() == L::kPointBytesDrafter) {
                out.point.resize(L::kPointBytes);
                out.rows.resize((out.rows.size() / L::kDrafterQsaLayers) * L::kQsaLayers);
            }
            return out;
        };

        const auto off_ch1_ls = off.stack().logits();
        const std::vector<float> off_ch1_logits(off_ch1_ls.begin(), off_ch1_ls.end());
        const tq::SessionBytes off_ch1_bb = tq::session_bytes(off.stack(), 0);
        const tq::SessionBytes on_ch1_bb_only = backbone_only(on_ch1_bb);
        CHECK(std::memcmp(on_ch1_logits.data(), off_ch1_logits.data(), on_ch1_logits.size() * sizeof(float)) == 0);
        CHECK(on_ch1_bb_only.rows == off_ch1_bb.rows);
        CHECK(on_ch1_bb_only.point == off_ch1_bb.point);

        tq::clear_sessions(off);
        off.stack().run(Step{.mode = Mode::Prefill, .tokens = ids, .start_pos = 0, .logits = Logits::Last});
        const auto off_sw_ls = off.stack().logits();
        const std::vector<float> off_sw_logits(off_sw_ls.begin(), off_sw_ls.end());
        const tq::SessionBytes off_sw_bb = tq::session_bytes(off.stack(), 0);
        const tq::SessionBytes on_sw_bb_only = backbone_only(on_sw_bb);
        CHECK(std::memcmp(on_sw_logits.data(), off_sw_logits.data(), on_sw_logits.size() * sizeof(float)) == 0);
        CHECK(on_sw_bb_only.rows == off_sw_bb.rows);
        CHECK(on_sw_bb_only.point == off_sw_bb.point);
    }
}

TEST_CASE("drafter prefill model: speed and DRAM on beha (warm median of 3)") {
    constexpr int kChunk = 2048;
    constexpr int kSweep = 8192;
    const std::vector<std::int32_t> ids = long_prompt_ids(kSweep);
    const auto& drafter_gguf = shared_drafter_gguf();

    struct Speed {
        double chunk_ms = 0.0;
        double sweep_ms = 0.0;
        double step21_ms = 0.0;
        std::size_t drafter_fill_bytes = 0;
    };

    auto measure_speed = [&](bool fill_on) -> Speed {
        std::unique_ptr<ttiom::test::moe::MoeStepKit> kit;
        tq::FullStack fs(tq::FullStackOptions{
            .sessions = 1,
            .context_length = 16384,
            .chunk_tokens = kChunk,
            .sweep_tokens = kSweep,
            .drafter = &drafter_gguf,
            .drafter_fill = fill_on,
            .replay = true,
            .moe = [&](const GgufSet& gguf) -> MoeHook& {
                ttiom::test::moe::MoeStepOptions opt;
                opt.moe.reproducible = true;
                opt.moe.drafter = &drafter_gguf;
                const ttiom::moe::MoeShape shape = q::moe_shape(q::Qwen4Args::from_gguf(gguf), 1);
                kit = ttiom::test::moe::make_moe_step(gguf, shape, opt);
                return kit->step();
            }});
        kit->step().load_initial_experts(true);
        auto& cq0 = fs.stack().device().mesh_command_queue(0);

        Speed out;
        out.drafter_fill_bytes = fs.stack().memory().drafter_fill;

        // 1. 2,048-row chunk step at P = 0 (1 warm-up + 3 timed reps).
        std::vector<double> chunk_times;
        for (int rep = 0; rep < 4; ++rep) {
            fs.reset(0);
            tt::tt_metal::distributed::Finish(cq0);
            const auto t0 = std::chrono::steady_clock::now();
            fs.stack().run(Step{
                .mode = Mode::Prefill,
                .tokens = std::span<const std::int32_t>(ids).first(kChunk),
                .start_pos = 0,
                .logits = Logits::Last});
            tt::tt_metal::distributed::Finish(cq0);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (rep >= 1) {
                chunk_times.push_back(ms);
            }
        }
        out.chunk_ms = median3(chunk_times);

        // 2. 8,192-id Prefill Sweep (1 warm-up + 3 timed reps).
        std::vector<double> sweep_times;
        for (int rep = 0; rep < 4; ++rep) {
            fs.reset(0);
            tt::tt_metal::distributed::Finish(cq0);
            const auto t0 = std::chrono::steady_clock::now();
            fs.stack().run(Step{.mode = Mode::Prefill, .tokens = ids, .start_pos = 0, .logits = Logits::Last});
            tt::tt_metal::distributed::Finish(cq0);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (rep >= 1) {
                sweep_times.push_back(ms);
            }
        }
        out.sweep_ms = median3(sweep_times);

        // 3. 21-row prompt part at 32-row shape (5 warm-up + 3 timed reps).
        std::vector<double> step21_times;
        for (int rep = 0; rep < 8; ++rep) {
            fs.reset(0);
            tt::tt_metal::distributed::Finish(cq0);
            const auto t0 = std::chrono::steady_clock::now();
            fs.stack().run(Step{
                .mode = Mode::Prefill,
                .tokens = std::span<const std::int32_t>(ids).first(21),
                .start_pos = 0,
                .logits = Logits::Last});
            tt::tt_metal::distributed::Finish(cq0);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (rep >= 5) {
                step21_times.push_back(ms);
            }
        }
        out.step21_ms = median3(step21_times);
        return out;
    };

    std::cout << "drafter_prefill speed start: " << tq::machine_state() << "\n" << std::flush;
    const Speed off = measure_speed(false);
    const Speed on = measure_speed(true);
    std::cout << "drafter_prefill speed end:   " << tq::machine_state() << "\n" << std::flush;

    const double chunk_off_tps = kChunk * 1000.0 / off.chunk_ms;
    const double chunk_on_tps = kChunk * 1000.0 / on.chunk_ms;
    const double sweep_off_tps = kSweep * 1000.0 / off.sweep_ms;
    const double sweep_on_tps = kSweep * 1000.0 / on.sweep_ms;
    const double chunk_ratio = chunk_on_tps / chunk_off_tps;
    const double sweep_ratio = sweep_on_tps / sweep_off_tps;
    const double step21_delta = on.step21_ms - off.step21_ms;

    std::cout << "drafter_prefill speed (warm median of 3):\n"
              << "  2048-row chunk P=0: off=" << off.chunk_ms << " ms (" << chunk_off_tps
              << " tok/s), on=" << on.chunk_ms << " ms (" << chunk_on_tps << " tok/s), ratio=" << chunk_ratio
              << " (budget >= 0.97)\n"
              << "  8192-id sweep W=4:  off=" << off.sweep_ms << " ms (" << sweep_off_tps
              << " tok/s), on=" << on.sweep_ms << " ms (" << sweep_on_tps << " tok/s), ratio=" << sweep_ratio
              << " (budget >= 0.97)\n"
              << "  21-row 32-row step: off=" << off.step21_ms << " ms, on=" << on.step21_ms
              << " ms, delta=" << step21_delta << " ms (budget <= +2.0 ms)\n"
              << "  drafter_fill DRAM:  " << on.drafter_fill_bytes << " B ("
              << (static_cast<double>(on.drafter_fill_bytes) / 1048576.0) << " MiB, budget <= 64 MiB)\n"
              << std::flush;

    CHECK(on.drafter_fill_bytes <= std::size_t{64} * 1024 * 1024);
    CHECK(chunk_ratio >= 0.97);
    CHECK(sweep_ratio >= 0.97);
    CHECK(step21_delta <= 2.0);
}
