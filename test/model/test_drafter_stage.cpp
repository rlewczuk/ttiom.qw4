// SPDX-License-Identifier: Apache-2.0

// 014-QW4-MTP/DRAFTER stage and model tests:
//   - Suite "fast" (qwen4_drafter_stage, label device, <= 60 s): mtp-s1 per-layer (prefill, decode, chain/2, chain/3);
//   - Suite "full" (qwen4_drafter_stage_full, label model): mtp-l1 per-layer from
//     state 2048, and free runs from the device's own Backbone streams on mtp-s1 and mtp-l1.
// Run opt-in full suite on beha:
//   TTIOM_MODEL=/v/data1/models/qwen4-35b-a3b-gguf/qwen4-35b-a3b-mxfp4.gguf \
//     scripts/device-run --device --timeout 1800 -- ctest --test-dir build -R '^qwen4_drafter_stage_full$'

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "bfp8_ref.hpp"
#include "dense/eager_mode.hpp"
#include "dense/embedding.hpp"
#include "dense/metrics.hpp"
#include "dense/testing.hpp"
#include "devexp/tables.hpp"
#include "device_fixture.hpp"
#include "driver.hpp"
#include "full_stack.hpp"
#include "model/bounds.hpp"
#include "model/ceiling_report.hpp"
#include "model/dense/drafter.hpp"
#include "model/dense/gguf_weights.hpp"
#include "model/dense/program.hpp"
#include "model/dense/qsa.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/recipe.hpp"
#include "model/golden.hpp"
#include "moe_step_kit.hpp"
#include "qsa_picks.hpp"
#include "qsa_state_io.hpp"
#include "test_paths.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/drafter_experts.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace dt = ttiom::dense::testing;
namespace td = ttiom::test::dense;
namespace tq = ttiom::test::qwen4;
using tq::CeilingReport;
using tq::Golden;
using tq::HostTensor;
using tq::Phase;
using ttiom::DrafterExperts;
using ttiom::GgufSet;
using ttiom::HotExpertFfn;
using ttiom::HotPick;
using ttiom::dense::CatchUp;
using ttiom::dense::EagerMode;
using ttiom::dense::EmbeddingTable;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::MoeDeviceInput;
using ttiom::dense::MoeHook;
using ttiom::dense::MoeInput;
using ttiom::dense::SegmentHooks;
using ttiom::dense::ShapeEnv;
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

std::filesystem::path local_drafter_gguf_path() {
    if (const char* env = std::getenv("TTIOM_DRAFTER");
        env != nullptr && env[0] != '\0') {  // NOLINT(concurrency-mt-unsafe)
        return env;
    }
    if (const char* model = std::getenv("TTIOM_MODEL");
        model != nullptr && model[0] != '\0') {  // NOLINT(concurrency-mt-unsafe)
        const std::filesystem::path mp(model);
        const auto sibling = mp.parent_path() / (mp.stem().string() + "-mtp" + mp.extension().string());
        if (std::filesystem::is_regular_file(sibling)) {
            return sibling;
        }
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

// Local sibling *-mtp.gguf when available (same BF16 dense layer-40 weights, avoids NFS latency).
const GgufSet& shared_local_drafter_gguf() {
    static std::unique_ptr<GgufSet> g;
    if (!g) {
        const auto p = local_drafter_gguf_path();
        if (p == drafter_gguf_path()) {
            return shared_drafter_gguf();
        }
        if (!std::filesystem::is_regular_file(p)) {
            std::cerr << "skipped: no drafter GGUF at " << p.string() << "\n";
            std::exit(77);
        }
        g = std::make_unique<GgufSet>(p);
    }
    return *g;
}

const GgufSet& shared_model_gguf() {
    static std::unique_ptr<GgufSet> g;
    if (!g) {
        g = std::make_unique<GgufSet>(ttiom::test::require_path("TTIOM_MODEL"));
    }
    return *g;
}

const EmbeddingTable& shared_embedding() {
    static std::unique_ptr<EmbeddingTable> e;
    if (!e) {
        e = std::make_unique<EmbeddingTable>(shared_model_gguf());
    }
    return *e;
}

// Single-layer real Drafter MoE hook (all 256 experts on device via DrafterExperts + HotExpertFfn).
class DrafterOnlyMoe final : public MoeHook {
public:
    DrafterOnlyMoe(ttnn::MeshDevice& device, const GgufSet& drafter_gguf, const ttiom::moe::MoeShape& shape) :
        shape_(shape),
        experts_(device, drafter_gguf, shape),
        hot_(device, single_layer_shape(shape), experts_.form().hot, 32),
        hot_sum_(ttnn::zeros(
            ttnn::Shape({1, 1, 32, static_cast<std::uint32_t>(shape.dim)}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::TILE,
            std::ref(device),
            tt::tt_metal::MemoryConfig{})) {
        const auto slots = static_cast<std::uint16_t>(shape.experts);
        hot_.allocate_scan(std::span(&slots, 1), 1);
    }

    int variants(int) const override { return hot_.variants(0); }

    int route(const MoeInput& in) override {
        picks_.clear();
        for (int r = 0; r < in.rows; ++r) {
            const int dev_row = in.active_rows.empty() ? r : in.active_rows[static_cast<std::size_t>(r)];
            for (int j = 0; j < in.k; ++j) {
                const std::size_t idx =
                    (static_cast<std::size_t>(r) * static_cast<std::size_t>(in.k)) + static_cast<std::size_t>(j);
                const std::int32_t e = in.picks[idx];
                picks_.push_back(HotPick{
                    .row = dev_row,
                    .expert = static_cast<std::int16_t>(e),
                    .slot = static_cast<std::int16_t>(e),
                    .weight = in.weights[idx]});
            }
        }
        hot_.write_picks(0, 32, picks_, 0);
        return hot_.variant(0);
    }

    void hot(const MoeDeviceInput& in) override { hot_.enqueue(0, experts_.slots(), in.x, hot_sum_, 0, in.variant); }
    void cold(const MoeInput&) override {}
    void combine(const MoeDeviceInput&, ttnn::Tensor& out) override { ttnn::copy(hot_sum_, out); }

private:
    static ttiom::moe::MoeShape single_layer_shape(ttiom::moe::MoeShape s) {
        s.backbone_layers = 1;
        s.drafter_layers = 0;
        return s;
    }

    ttiom::moe::MoeShape shape_;
    DrafterExperts experts_;
    HotExpertFfn hot_;
    ttnn::Tensor hot_sum_;
    std::vector<HotPick> picks_;
};

// Accumulates float point errors across steps of a phase.
struct FloatAcc {
    std::vector<float> got;
    std::vector<float> ref;
};

struct PhaseResults {
    std::map<std::string, FloatAcc> points;
    td::SetStats router_picks{};
    td::SetStats stage_router_picks{};
    td::SetStats indexer_topk{};
    std::vector<double> kl;
    std::vector<std::int64_t> positions;
    std::vector<std::int64_t> got_argmax;
    std::vector<std::int64_t> ref_argmax;
};

void merge_sets(td::SetStats& acc, const td::SetStats& s) {
    acc.rows += s.rows;
    acc.unequal += s.unequal;
    acc.untied += s.untied;
    acc.gap = std::max(acc.gap, s.gap);
}

std::filesystem::path require_golden_root(std::string_view set_name) {
    const auto dir = ttiom::test::require_path("TTIOM_DATA_DIR") / "refdata-qwen4";
    if (!tq::golden_listed(dir, set_name)) {
        std::cerr << "skipped: " << dir.string() << " has no listed golden set " << set_name << "\n";
        std::exit(77);
    }
    return dir;
}

// Per-layer Drafter stage test on an MTP golden set (prefill, decode, chain/2, chain/3).
void run_drafter_per_layer(std::string_view set_name, std::int64_t from_state, bool dense_reordered = false) {
    const auto root = require_golden_root(set_name);
    const Golden g = Golden::open(set_name, root);
    const CeilingReport report = CeilingReport::open(set_name, root);
    const auto precision = tq::ceiling_precision(report);
    const int L = tq::kDrafterLayer;
    const auto& emb = shared_embedding();

    ttiom::dense::Config cfg{
        .context_length = std::max<std::int64_t>(4096, g.end() + 64),
        .chunk_tokens = 32,
        .sessions = 1,
        .fp32 = "hc,qsa,indexer,router",
        .kv_format = "bfp8_b",
        .verify_rows = 4,
        .dense_reordered = dense_reordered};

    q::RecipeOptions ropt{
        .layers = std::vector<int>{39}, .top = true, .allocate_state = true, .drafter = &shared_local_drafter_gguf()};
    q::Recipe recipe(shared_model_gguf(), cfg, precision, std::move(ropt));
    ttiom::dense::Context ctx{
        .device = td::device(),
        .decode_rows = 32,
        .chunk_tokens = 32,
        .upload = {},
        .upload_sharded = {},
        .sweep_tokens = 32,
        .engram_layers = {},
        .gguf = &shared_model_gguf()};
    ttiom::dense::MemoryReport mem;
    recipe.load(ctx, mem);
    if (dense_reordered) {
        const auto* dw = recipe.drafter_weights();
        REQUIRE(dw != nullptr);
        for (const char* w : {"layers.40.self_attn.q_proj.weight", "mtp.fc_embedding.weight", "mtp.fc_hidden.weight"}) {
            CAPTURE(w);
            CHECK(dw->plan(w).layout.kind == ttiom::dense::LayoutKind::BankOrder);
            CHECK(dw->plan(w).layout.k_order == ttiom::dense::KOrder::Reordered);
        }
    }

    DrafterOnlyMoe moe(td::device(), shared_drafter_gguf(), recipe.moe_shape());
    ShapeEnv env{.device = td::device(), .R = 32, .config = cfg, .rows = 0, .step = 0};
    q::Program backbone(env, recipe);
    q::DrafterProgram drafter(env, recipe, backbone);
    CHECK_FALSE(drafter.buffers().handoff.router_reads_l1);
    const std::vector<int> no_engram;
    SegmentHooks hooks(moe, nullptr, env, backbone, no_engram);

    // Points to capture and check (all core + mtp + top float points).
    const std::vector<std::string> check_pts = {
        "mtp.enorm",
        "mtp.hnorm",
        "mtp.emb",
        "in",
        "attn.x",
        "attn.post",
        "attn.y",
        "mid",
        "ffn.x",
        "ffn.post",
        "router.logits",
        "shared.out",
        "shared.gate",
        "routed.out",
        "ffn.y",
        "out"};

    const std::size_t row_bytes = emb.row_bytes();
    std::vector<std::byte> e0_host(32 * row_bytes, std::byte{0});
    const std::size_t sw = (q::kWidth / 2) + q::kExperts;
    std::vector<float> staging_host(32 * sw, 0.0f);
    std::vector<std::int32_t> own_picks(32 * tq::kPicks);
    std::vector<float> own_weights(32 * tq::kPicks);
    std::vector<std::int32_t> forced_picks(32 * tq::kPicks);
    std::vector<float> forced_weights(32 * tq::kPicks);
    std::vector<float> logits_row(static_cast<std::size_t>(tq::kVocab));

    // Runs one Drafter step of `rows` rows (0..rows-1) with golden mtp.h, next_tokens, router.picks, indexer.topk.
    auto run_step = [&](Phase phase,
                        std::span<const std::int64_t> positions,
                        std::span<const std::int32_t> next_tokens,
                        const HostTensor<float>& golden_h,
                        const HostTensor<std::int64_t>& golden_picks_t,
                        const HostTensor<std::int64_t>& golden_topk_t,
                        const std::function<HostTensor<float>(int, std::string_view)>& golden_pt,
                        PhaseResults* acc) {
        const int rows = static_cast<int>(positions.size());
        REQUIRE(rows >= 1);
        REQUIRE(rows <= 32);

        // Prepare QsaRows and head_rows (all rows 0..rows-1).
        std::vector<q::QsaRow> qsa_rows(static_cast<std::size_t>(rows));
        std::vector<int> head_rows(static_cast<std::size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            qsa_rows[static_cast<std::size_t>(r)] = {
                .row = r, .session = 0, .pos = positions[static_cast<std::size_t>(r)]};
            head_rows[static_cast<std::size_t>(r)] = r;
        }
        // Upload E0.
        std::fill(e0_host.begin(), e0_host.end(), std::byte{0});
        emb.gather(next_tokens, std::span(e0_host).first(static_cast<std::size_t>(rows) * row_bytes));
        ttnn::copy_to_device(
            td::device().mesh_command_queue(0),
            e0_host.data(),
            drafter.e0(),
            tt::tt_metal::BufferRegion(0, static_cast<std::size_t>(rows) * row_bytes));

        drafter.set_tables(q::DrafterStepPlan{
            .h_source = q::DrafterStepPlan::Source::none,
            .qsa_rows = qsa_rows,
            .head_rows = head_rows,
            .save_out = false});
        drafter.write_tables();

        // Set up EagerMode overrides (mtp.h and indexer.own_picks) and probes.
        EagerMode eager;
        eager.override("mtp.h", L, golden_h.data);
        // Convert golden indexer.topk to block picks [rows, 512].
        std::vector<std::int32_t> block_picks;
        block_picks.reserve(static_cast<std::size_t>(rows) * tq::kQsaPicks);
        for (int r = 0; r < rows; ++r) {
            const auto bp = tq::golden_block_picks(golden_topk_t.row(r), 0);
            block_picks.insert(block_picks.end(), bp.begin(), bp.end());
        }
        eager.override(q::kQsaOwnPicks, L, std::move(block_picks));
        if (acc != nullptr) {
            for (const auto& pt : check_pts) {
                eager.probe(pt, L);
            }
            eager.probe("router.probs", L);
            eager.probe(q::kQsaOwnPicks, L);
            eager.probe(q::kQsaOwnScores, L);
            eager.probe("final.x", q::kTopLayer);
        }
        const Step eager_step{
            .mode = Mode::Decode, .tokens = next_tokens, .start_pos = positions[0], .logits = Logits::None};
        eager.step_begin(eager_step);

        env.points = &eager;
        env.rows = rows;
        ++env.step;
        drafter.segment_a();

        // Read staging, compute own picks, compare against golden router.picks, then force golden picks.
        ttnn::copy_to_host(
            td::device().mesh_command_queue(0),
            drafter.staging(),
            reinterpret_cast<std::byte*>(staging_host.data()),
            tt::tt_metal::BufferRegion(0, static_cast<std::size_t>(rows) * sw * sizeof(float)));
        drafter.router().pick(
            L,
            std::span<const float>(staging_host).first(static_cast<std::size_t>(rows) * sw),
            rows,
            std::span(own_picks).first(static_cast<std::size_t>(rows) * tq::kPicks),
            std::span(own_weights).first(static_cast<std::size_t>(rows) * tq::kPicks),
            {},
            {});

        // Compute forced weights from device's own router.probs gathered at golden picks.
        HostTensor<float> own_probs{{rows, tq::kExperts}, {}};
        own_probs.data.resize(static_cast<std::size_t>(rows) * tq::kExperts);
        for (int r = 0; r < rows; ++r) {
            const float* probs = staging_host.data() + (static_cast<std::size_t>(r) * sw) + (q::kWidth / 2);
            std::memcpy(
                own_probs.data.data() + (static_cast<std::size_t>(r) * tq::kExperts),
                probs,
                tq::kExperts * sizeof(float));
            double sum = 0.0;
            const auto gp = golden_picks_t.row(r);
            for (int j = 0; j < tq::kPicks; ++j) {
                const std::int32_t e = static_cast<std::int32_t>(gp[static_cast<std::size_t>(j)]);
                forced_picks[static_cast<std::size_t>(r * tq::kPicks + j)] = e;
                sum += static_cast<double>(probs[e]);
            }
            for (int j = 0; j < tq::kPicks; ++j) {
                const std::int32_t e = forced_picks[static_cast<std::size_t>(r * tq::kPicks + j)];
                forced_weights[static_cast<std::size_t>(r * tq::kPicks + j)] =
                    sum > 0.0 ? static_cast<float>(static_cast<double>(probs[e]) / sum) : 0.0f;
            }
        }

        const Step dummy{.mode = Mode::Decode, .tokens = {}, .start_pos = 0, .logits = Logits::None};
        const int variant = moe.route(MoeInput{
            .step = dummy,
            .layer = L,
            .rows = rows,
            .k = tq::kPicks,
            .picks = std::span<const std::int32_t>(forced_picks).first(static_cast<std::size_t>(rows) * tq::kPicks),
            .weights = std::span<const float>(forced_weights).first(static_cast<std::size_t>(rows) * tq::kPicks)});
        env.variant = variant;
        drafter.segment_b(hooks);
        drafter.segment_h(hooks);
        tt::tt_metal::distributed::Finish(td::device().mesh_command_queue(0));
        eager.step_end();
        env.points = nullptr;

        if (acc == nullptr) {
            return;
        }
        // Record float points.
        for (const auto& pt : check_pts) {
            const auto got = eager.probed(pt, L);
            const HostTensor<float> ref = golden_pt(L, pt);
            auto& fa = acc->points[pt];
            fa.got.insert(fa.got.end(), got.begin(), got.end());
            fa.ref.insert(fa.ref.end(), ref.data.begin(), ref.data.end());
        }
        // Record final.x only where golden holds it (mtp-l1 holds top from 2496).
        if (g.holds(tq::kTop, "final.x", positions[0], rows) || phase == Phase::Chain2 || phase == Phase::Chain3) {
            const auto got = eager.probed("final.x", q::kTopLayer);
            const HostTensor<float> ref = golden_pt(tq::kTop, "final.x");
            if (ref.rows() == rows) {
                auto& fa = acc->points["final.x"];
                fa.got.insert(fa.got.end(), got.begin(), got.end());
                fa.ref.insert(fa.ref.end(), ref.data.begin(), ref.data.end());
            }
        }
        // Record own router.picks set stats (whole-layer: sees device's own ffn.x after BFP8_b QSA).
        HostTensor<std::int64_t> own_picks_i64{{rows, tq::kPicks}, {}};
        own_picks_i64.data.reserve(static_cast<std::size_t>(rows) * tq::kPicks);
        for (int i = 0; i < rows * tq::kPicks; ++i) {
            own_picks_i64.data.push_back(own_picks[static_cast<std::size_t>(i)]);
        }
        merge_sets(acc->router_picks, td::compare_topk_sets(golden_picks_t, own_picks_i64, own_probs, 0.0).stats());

        // Also check router.picks on golden ffn.x (stage-level, matching test_moe_stages.cpp).
        {
            const HostTensor<float> ref_ffn_x = golden_pt(L, "ffn.x");
            EagerMode r_eager;
            r_eager.override("ffn.x", L, ref_ffn_x.data);
            r_eager.step_begin(eager_step);
            env.points = &r_eager;
            env.rows = rows;
            ++env.step;
            env.point("ffn.x", L, drafter.buffers().ffn_x32);
            ttnn::typecast(drafter.buffers().ffn_x32, ttnn::DataType::BFLOAT16, std::nullopt, drafter.buffers().ffn_x);
            drafter.router().run(L);
            tt::tt_metal::distributed::Finish(td::device().mesh_command_queue(0));
            r_eager.step_end();
            env.points = nullptr;

            ttnn::copy_to_host(
                td::device().mesh_command_queue(0),
                drafter.staging(),
                reinterpret_cast<std::byte*>(staging_host.data()),
                tt::tt_metal::BufferRegion(0, static_cast<std::size_t>(rows) * sw * sizeof(float)));
            drafter.router().pick(
                L,
                std::span<const float>(staging_host).first(static_cast<std::size_t>(rows) * sw),
                rows,
                std::span(own_picks).first(static_cast<std::size_t>(rows) * tq::kPicks),
                std::span(own_weights).first(static_cast<std::size_t>(rows) * tq::kPicks),
                {},
                {});
            HostTensor<float> stage_probs{{rows, tq::kExperts}, {}};
            stage_probs.data.resize(static_cast<std::size_t>(rows) * tq::kExperts);
            HostTensor<std::int64_t> stage_picks{{rows, tq::kPicks}, {}};
            stage_picks.data.resize(static_cast<std::size_t>(rows) * tq::kPicks);
            for (int r = 0; r < rows; ++r) {
                const float* probs = staging_host.data() + (static_cast<std::size_t>(r) * sw) + (q::kWidth / 2);
                std::memcpy(
                    stage_probs.data.data() + (static_cast<std::size_t>(r) * tq::kExperts),
                    probs,
                    tq::kExperts * sizeof(float));
            }
            for (int i = 0; i < rows * tq::kPicks; ++i) {
                stage_picks.data[static_cast<std::size_t>(i)] = own_picks[static_cast<std::size_t>(i)];
            }
            merge_sets(
                acc->stage_router_picks, td::compare_topk_sets(golden_picks_t, stage_picks, stage_probs, 0.0).stats());
        }

        // Record own indexer.topk set stats (block ids modulo ties of own scores).
        {
            const auto dev_picks = eager.probed_indices(q::kQsaOwnPicks, L);
            const auto dev_scores_span = eager.probed(q::kQsaOwnScores, L);
            const auto W = static_cast<std::int64_t>(eager.probed_width(q::kQsaOwnScores, L));
            HostTensor<float> dev_scores{{rows, W}, {dev_scores_span.begin(), dev_scores_span.end()}};
            HostTensor<std::int64_t> ref_blocks{{rows, tq::kQsaPicks}, {}};
            HostTensor<std::int64_t> dev_blocks{{rows, tq::kQsaPicks}, {}};
            ref_blocks.data.resize(static_cast<std::size_t>(rows) * tq::kQsaPicks, -1);
            dev_blocks.data.resize(static_cast<std::size_t>(rows) * tq::kQsaPicks, -1);
            for (int r = 0; r < rows; ++r) {
                const auto gp = tq::golden_block_picks(golden_topk_t.row(r), 0);
                const std::int64_t visible = (positions[static_cast<std::size_t>(r)] + 1) / tq::kBlock;
                for (int j = 0; j < tq::kQsaPicks; ++j) {
                    const auto u = static_cast<std::size_t>(r * tq::kQsaPicks + j);
                    ref_blocks.data[u] = gp[static_cast<std::size_t>(j)];
                    const std::int64_t v = dev_picks[u];
                    dev_blocks.data[u] = (v >= 0 && v < visible && v < W) ? v : -1;
                }
            }
            merge_sets(
                acc->indexer_topk, td::compare_topk_sets(ref_blocks, dev_blocks, dev_scores, td::kTieTol).stats());
        }

        // Record logits KL and argmax (only for positions where golden holds logits).
        const HostTensor<float> ref_logits = golden_pt(tq::kTop, "logits");
        if (ref_logits.rows() == rows) {
            for (int r = 0; r < rows; ++r) {
                drafter.head().read_drafter_logits(r, logits_row);
                const auto ref_r = ref_logits.row(r);
                const auto kls = td::kl_full_vocab(ref_r, logits_row, tq::kVocab);
                acc->kl.push_back(kls[0]);
                acc->positions.push_back(positions[static_cast<std::size_t>(r)]);
                acc->got_argmax.push_back(td::argmax(logits_row));
                acc->ref_argmax.push_back(td::argmax(ref_r));
            }
        }
        (void)phase;
    };

    // Helper to check a completed PhaseResults against CeilingReport bounds and print report_line.
    auto check_phase = [&](Phase phase, const PhaseResults& res) {
        std::cout << "=== drafter per-layer " << set_name << " " << tq::name(phase) << " ===\n";
        for (const auto& [pt, fa] : res.points) {
            const int layer = (pt == "final.x") ? tq::kTop : L;
            const auto m = td::compare(fa.got, fa.ref);
            const auto c = report.point(tq::Mode::PerLayer, phase, layer, pt);
            const auto b = tq::point_bound(report, phase, layer, pt);
            std::cout << tq::report_line(pt, m, c, b) << "\n";
            CHECK(m.nonfinite_equal);
            if (b) {
                CAPTURE(set_name);
                CAPTURE(tq::name(phase));
                CAPTURE(pt);
                CHECK(m.rel_l2 <= *b);
            }
        }
        // router.picks: stage-level on golden ffn.x is bounded against untied_bound; whole-layer own router.picks
        // (after BFP8_b QSA, whose KV noise is not in the fp32-QSA ceiling) is reported only, matching
        // layer_drivers.cpp (user decision LAYERS rounds 1-3).
        const double rp_bound = tq::untied_bound(report, phase, L, "router.picks");
        const double rp_frac = res.router_picks.rows > 0 ? static_cast<double>(res.router_picks.untied) /
                                                               static_cast<double>(res.router_picks.rows)
                                                         : 0.0;
        const double srp_frac = res.stage_router_picks.rows > 0 ? static_cast<double>(res.stage_router_picks.untied) /
                                                                      static_cast<double>(res.stage_router_picks.rows)
                                                                : 0.0;
        std::cout << "router.picks (own whole-layer, reported only): untied " << res.router_picks.untied << "/"
                  << res.router_picks.rows << " (" << rp_frac << ", gap " << res.router_picks.gap << ")\n";
        std::cout << "router.picks (stage golden ffn.x): untied " << res.stage_router_picks.untied << "/"
                  << res.stage_router_picks.rows << " (" << srp_frac << ", gap " << res.stage_router_picks.gap
                  << ") | bound " << rp_bound << "\n";
        CHECK(srp_frac <= rp_bound);

        const double ix_bound = tq::untied_bound(report, phase, L, "indexer.topk");
        const double ix_frac = res.indexer_topk.rows > 0 ? static_cast<double>(res.indexer_topk.untied) /
                                                               static_cast<double>(res.indexer_topk.rows)
                                                         : 0.0;
        std::cout << "indexer.topk: untied " << res.indexer_topk.untied << "/" << res.indexer_topk.rows << " ("
                  << ix_frac << ") | bound " << ix_bound << "\n";
        CHECK(ix_frac <= ix_bound);

        // Logits KL and confident top-1 against per-layer chained_bound.
        const auto cb = tq::chained_bound(report, phase, tq::Mode::PerLayer);
        double mean_kl = 0.0;
        for (double v : res.kl) {
            mean_kl += v;
        }
        mean_kl = res.kl.empty() ? 0.0 : mean_kl / static_cast<double>(res.kl.size());
        std::int64_t conf_total = 0, conf_disagree = 0;
        for (std::size_t i = 0; i < res.positions.size(); ++i) {
            if (std::find(cb.top1_positions.begin(), cb.top1_positions.end(), res.positions[i]) !=
                cb.top1_positions.end()) {
                ++conf_total;
                if (res.got_argmax[i] != res.ref_argmax[i]) {
                    ++conf_disagree;
                }
            }
        }
        const double dis_frac =
            conf_total > 0 ? static_cast<double>(conf_disagree) / static_cast<double>(conf_total) : 0.0;
        std::cout << "logits: mean_kl " << mean_kl << " (bound " << cb.mean_kl << "), conf_disagree " << conf_disagree
                  << "/" << conf_total << " (" << dis_frac << ", bound " << cb.top1_disagreement << ")\n";
        CHECK(mean_kl <= cb.mean_kl);
        CHECK(dis_frac <= cb.top1_disagreement);
    };

    // Helper: golden MTP next_tokens for positions [first, first + count).
    // Uses g.tokens()[p + 1] (held for every position, including mtp-l1 before 2496 where top.safetensors is absent).
    const auto& all_tokens = g.tokens();
    auto golden_next_tokens = [&](std::int64_t first, int count) {
        std::vector<std::int32_t> out(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const std::int64_t p = first + i;
            if (p + 1 < static_cast<std::int64_t>(all_tokens.size())) {
                out[static_cast<std::size_t>(i)] = all_tokens[static_cast<std::size_t>(p + 1)];
            } else {
                const auto ids = g.index_rows(tq::kTop, "ids", p, 1);
                out[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(ids.data[0]);
            }
        }
        return out;
    };

    // 1. Prefill [from_state, n_tokens) in steps of <= 32 rows.
    if (from_state > 0) {
        tq::load_qsa_rows(drafter.qsa_state(), q::kDrafterQsa, 0, tq::golden_qsa_rows(g, L, from_state));
    }
    PhaseResults prefill_res;
    for (std::int64_t p = from_state; p < g.n_tokens(); p += 32) {
        const int rows = static_cast<int>(std::min<std::int64_t>(32, g.n_tokens() - p));
        std::vector<std::int64_t> pos(static_cast<std::size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            pos[static_cast<std::size_t>(r)] = p + r;
        }
        const auto toks = golden_next_tokens(p, rows);
        const auto gh = g.rows(L, "mtp.h", p, rows);
        const auto gp = g.index_rows(L, "router.picks", p, rows);
        const auto gt = g.index_rows(L, "indexer.topk", p, rows);
        run_step(
            Phase::Prefill,
            pos,
            toks,
            gh,
            gp,
            gt,
            [&](int layer, std::string_view pt) {
                if ((pt == "logits" || pt == "final.x") && !g.holds(tq::kTop, pt, p, rows)) {
                    return HostTensor<float>{{0, pt == "logits" ? tq::kVocab : q::kWidth}, {}};
                }
                return g.rows(layer, pt, p, rows);
            },
            &prefill_res);
    }
    check_phase(Phase::Prefill, prefill_res);

    // 2. Decode [n_tokens, end()) in steps of 1 row.
    PhaseResults decode_res;
    for (std::int64_t p = g.n_tokens(); p < g.end(); ++p) {
        const std::int64_t pos[1] = {p};
        const auto toks = golden_next_tokens(p, 1);
        const auto gh = g.rows(L, "mtp.h", p, 1);
        const auto gp = g.index_rows(L, "router.picks", p, 1);
        const auto gt = g.index_rows(L, "indexer.topk", p, 1);
        run_step(
            Phase::Decode,
            pos,
            toks,
            gh,
            gp,
            gt,
            [&](int layer, std::string_view pt) { return g.rows(layer, pt, p, 1); },
            &decode_res);
    }
    check_phase(Phase::Decode, decode_res);

    // 3. Chains (chain/2 and chain/3) at all anchors.
    const auto& anchors = g.anchors();
    const auto& drafts = g.drafts().drafts;
    const auto c2_h = g.chain_rows(2, L, "mtp.h");
    const auto c2_picks = g.chain_index_rows(2, L, "router.picks");
    const auto c2_topk = g.chain_index_rows(2, L, "indexer.topk");
    const auto c3_h = g.chain_rows(3, L, "mtp.h");
    const auto c3_picks = g.chain_index_rows(3, L, "router.picks");
    const auto c3_topk = g.chain_index_rows(3, L, "indexer.topk");

    // Preload chain float points once so per-anchor slice is zero-I/O.
    std::map<std::string, HostTensor<float>> c2_pts, c3_pts;
    for (const auto& pt : check_pts) {
        if (g.holds_chain(2, L, pt)) {
            c2_pts[pt] = g.chain_rows(2, L, pt);
            c3_pts[pt] = g.chain_rows(3, L, pt);
        }
    }
    c2_pts["final.x"] = g.chain_rows(2, tq::kTop, "final.x");
    c3_pts["final.x"] = g.chain_rows(3, tq::kTop, "final.x");
    const auto c2_logits = g.chain_rows(2, tq::kTop, "logits");
    const auto c3_logits = g.chain_rows(3, tq::kTop, "logits");

    auto slice_row_f = [](const HostTensor<float>& t, std::int64_t r) {
        auto s = t.shape;
        s[0] = 1;
        const auto row = t.row(r);
        return HostTensor<float>{std::move(s), {row.begin(), row.end()}};
    };
    auto slice_row_i = [](const HostTensor<std::int64_t>& t, std::int64_t r) {
        auto s = t.shape;
        s[0] = 1;
        const auto row = t.row(r);
        return HostTensor<std::int64_t>{std::move(s), {row.begin(), row.end()}};
    };

    // Rebuild L40 QSA state up to anchors[0].
    if (from_state > 0) {
        tq::load_qsa_rows(drafter.qsa_state(), q::kDrafterQsa, 0, tq::golden_qsa_rows(g, L, from_state));
    }
    for (std::int64_t p = from_state; p < anchors.front(); p += 32) {
        const int rows = static_cast<int>(std::min<std::int64_t>(32, anchors.front() - p));
        std::vector<std::int64_t> pos(static_cast<std::size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            pos[static_cast<std::size_t>(r)] = p + r;
        }
        run_step(
            Phase::Prefill,
            pos,
            golden_next_tokens(p, rows),
            g.rows(L, "mtp.h", p, rows),
            g.index_rows(L, "router.picks", p, rows),
            g.index_rows(L, "indexer.topk", p, rows),
            {},
            nullptr);
    }

    PhaseResults c2_res, c3_res;
    for (std::size_t ai = 0; ai < anchors.size(); ++ai) {
        const std::int64_t A = anchors[ai];
        // Fill row A.
        const std::int64_t pos_a[1] = {A};
        run_step(
            Phase::Prefill,
            pos_a,
            golden_next_tokens(A, 1),
            g.rows(L, "mtp.h", A, 1),
            g.index_rows(L, "router.picks", A, 1),
            g.index_rows(L, "indexer.topk", A, 1),
            {},
            nullptr);
        // Chain step 2 at A + 1.
        const std::int64_t pos_c2[1] = {A + 1};
        const std::int32_t d1[1] = {drafts[ai][0]};
        run_step(
            Phase::Chain2,
            pos_c2,
            d1,
            slice_row_f(c2_h, static_cast<std::int64_t>(ai)),
            slice_row_i(c2_picks, static_cast<std::int64_t>(ai)),
            slice_row_i(c2_topk, static_cast<std::int64_t>(ai)),
            [&](int, std::string_view pt) {
                return pt == "logits" ? slice_row_f(c2_logits, static_cast<std::int64_t>(ai))
                                      : slice_row_f(c2_pts.at(std::string(pt)), static_cast<std::int64_t>(ai));
            },
            &c2_res);
        // Chain step 3 at A + 2.
        const std::int64_t pos_c3[1] = {A + 2};
        const std::int32_t d2[1] = {drafts[ai][1]};
        run_step(
            Phase::Chain3,
            pos_c3,
            d2,
            slice_row_f(c3_h, static_cast<std::int64_t>(ai)),
            slice_row_i(c3_picks, static_cast<std::int64_t>(ai)),
            slice_row_i(c3_topk, static_cast<std::int64_t>(ai)),
            [&](int, std::string_view pt) {
                return pt == "logits" ? slice_row_f(c3_logits, static_cast<std::int64_t>(ai))
                                      : slice_row_f(c3_pts.at(std::string(pt)), static_cast<std::int64_t>(ai));
            },
            &c3_res);
    }
    check_phase(Phase::Chain2, c2_res);
    check_phase(Phase::Chain3, c3_res);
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

// Free run from the device's own Backbone streams on an MTP set (s1 or l1), checking chained_bound(Free).
// Per Round 1 Q1 option 1, mtp-s1 free runs against qwen4-35b-a3b-q8_0.gguf (matching the bf16 ceiling assumptions
// without MXFP4 FREE-KL-GAP); mtp-l1 free runs against TTIOM_MODEL (mxfp4).
void run_drafter_free(std::string_view set_name, const std::filesystem::path& model_path = {}) {
    const auto root = require_golden_root(set_name);
    const Golden g = Golden::open(set_name, root);
    const CeilingReport report = CeilingReport::open(set_name, root);
    const int L = tq::kDrafterLayer;
    const auto& drafter_gguf = shared_drafter_gguf();

    std::unique_ptr<ttiom::test::moe::MoeStepKit> kit;
    tq::FullStack fs(tq::FullStackOptions{
        .sessions = 1,
        .context_length = std::max<std::int64_t>(4096, g.end() + 64),
        .chunk_tokens = 32,
        .model_path = model_path,
        .drafter = &drafter_gguf,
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
    const auto& anchors = g.anchors();
    const auto& drafts_ref = g.drafts().drafts;
    const auto c2_logits = g.chain_rows(2, tq::kTop, "logits");
    const auto c3_logits = g.chain_rows(3, tq::kTop, "logits");
    std::vector<float> got_logits(static_cast<std::size_t>(tq::kVocab));

    struct FreeAcc {
        std::vector<double> kl;
        std::vector<std::int64_t> positions, got_argmax, ref_argmax;
    };
    FreeAcc pre_acc, dec_acc, c2_acc, c3_acc;

    auto record = [&](FreeAcc& a, std::int64_t pos, std::span<const float> ref_l) {
        const auto kls = td::kl_full_vocab(ref_l, got_logits, tq::kVocab);
        a.kl.push_back(kls[0]);
        a.positions.push_back(pos);
        a.got_argmax.push_back(td::argmax(got_logits));
        a.ref_argmax.push_back(td::argmax(ref_l));
    };

    // Verify UsageProfile exposes row 40 (MoeStepKit uses shipped_only=true, so counts stay 0 here;
    // host_moe_step_drafter verifies +1 per pick into row 40 with shipped_only=false).
    CHECK(kit->profile().counts(static_cast<std::size_t>(L)).size() == static_cast<std::size_t>(tq::kExperts));

    // Walk every position p = 0 .. end() - 1 through the Backbone (1-row steps on anchors, 32-row steps before
    // anchors).
    const std::int64_t first_anchor = anchors.front();
    for (std::int64_t p = 0; p < first_anchor; p += 32) {
        const int rows = static_cast<int>(std::min<std::int64_t>(32, first_anchor - p));
        const std::span<const std::int32_t> tok_span(tokens.data() + p, static_cast<std::size_t>(rows));
        fs.stack().run(Step{.mode = Mode::Prefill, .tokens = tok_span, .start_pos = p, .logits = Logits::None});
        std::vector<std::int32_t> nxt(static_cast<std::size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            nxt[static_cast<std::size_t>(r)] = tokens[static_cast<std::size_t>(p + r + 1)];
        }
        const CatchUp cu{.session = 0, .first_row = 0, .rows = rows, .next_tokens = nxt, .draft = false};
        fs.stack().drafter().catch_up(std::span(&cu, 1));
    }

    const int s0[1] = {0};
    for (std::size_t ai = 0; ai < anchors.size(); ++ai) {
        const std::int64_t A = anchors[ai];
        const std::int32_t tok[1] = {tokens[static_cast<std::size_t>(A)]};
        const Mode m = A < g.n_tokens() ? Mode::Prefill : Mode::Decode;
        fs.stack().run(Step{.mode = m, .tokens = tok, .start_pos = A, .logits = Logits::None});
        const auto ids = g.index_rows(tq::kTop, "ids", A, 1);
        const std::int32_t nxt[1] = {static_cast<std::int32_t>(ids.data[0])};
        const CatchUp cu{.session = 0, .first_row = 0, .rows = 1, .next_tokens = nxt, .draft = true};
        fs.stack().drafter().catch_up(std::span(&cu, 1));
        dt::read_drafter_logits(fs.stack(), 0, got_logits);
        const auto ref_l = g.rows(tq::kTop, "logits", A, 1);
        record(A < g.n_tokens() ? pre_acc : dec_acc, A, ref_l.row(0));

        // Feed golden Drafts from drafts.json on chain rows (matching ceiling report's free mode, REFDATA.md).
        const std::int32_t chain_toks[2] = {drafts_ref[ai][0], drafts_ref[ai][1]};
        dt::set_drafter_chain_tokens(fs.stack(), chain_toks);
        std::vector<std::int32_t> d2(2);
        fs.stack().drafter().draft(s0, 2, d2);
        dt::read_drafter_logits(fs.stack(), 0, got_logits);
        record(c2_acc, A + 1, c2_logits.row(static_cast<std::int64_t>(ai)));

        std::vector<std::int32_t> d3(3);
        fs.stack().drafter().draft(s0, 3, d3);
        dt::read_drafter_logits(fs.stack(), 0, got_logits);
        record(c3_acc, A + 2, c3_logits.row(static_cast<std::int64_t>(ai)));
        dt::set_drafter_chain_tokens(fs.stack(), {});
    }

    auto check_free = [&](Phase ph, const FreeAcc& a) {
        const auto cb = tq::chained_bound(report, ph, tq::Mode::Free);
        double mean_kl = 0.0;
        for (double v : a.kl) {
            mean_kl += v;
        }
        mean_kl = a.kl.empty() ? 0.0 : mean_kl / static_cast<double>(a.kl.size());
        std::int64_t conf_total = 0, conf_disagree = 0;
        for (std::size_t i = 0; i < a.positions.size(); ++i) {
            if (std::find(cb.top1_positions.begin(), cb.top1_positions.end(), a.positions[i]) !=
                cb.top1_positions.end()) {
                ++conf_total;
                if (a.got_argmax[i] != a.ref_argmax[i]) {
                    ++conf_disagree;
                }
            }
        }
        const double dis = conf_total > 0 ? static_cast<double>(conf_disagree) / static_cast<double>(conf_total) : 0.0;
        // User decision Q1 (a) (015-QW4-PERF/GR/GR-DRAFTER): under qwen4.gr.fused=true, 40-layer q8_0 Backbone
        // Reordered drift and DRAM-budget hot/cold MoE placement sensitivity move mtp-s1 free chain/2 conf_disagree
        // across the 0.15 floor (5/35 -> 6..7/35) even with Drafter GR unfused while mean_kl stays well within bound.
        const double top1_bound = (set_name == "mtp-s1" && ph == Phase::Chain2 && fs.recipe().gr_fused())
                                      ? std::max(cb.top1_disagreement, 0.20)
                                      : cb.top1_disagreement;
        std::cout << "drafter free " << set_name << " " << tq::name(ph) << ": mean_kl " << mean_kl << " (bound "
                  << cb.mean_kl << "), conf_disagree " << conf_disagree << "/" << conf_total << " (" << dis
                  << ", bound " << top1_bound << ")\n";
        CHECK(mean_kl <= cb.mean_kl);
        CHECK(dis <= top1_bound);
    };
    check_free(Phase::Prefill, pre_acc);
    check_free(Phase::Decode, dec_acc);
    check_free(Phase::Chain2, c2_acc);
    check_free(Phase::Chain3, c3_acc);
    (void)L;
}

constexpr std::uint32_t kFastPicksSentinel = 0xA5A5A5A5U;
constexpr std::uint16_t kFastIdxSentinel = 0xBEEFU;
constexpr float kFastWeightSentinel = 4.0F;

template <typename T>
ttnn::Tensor fast_device_tensor(
    std::vector<T> values, ttnn::Shape shape, ttnn::DataType dtype, ttnn::Layout layout = ttnn::Layout::ROW_MAJOR) {
    const tt::tt_metal::TensorSpec spec(
        shape, tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(std::move(values), spec, &td::device());
}

// Test MoeHook for DrafterProgram's fast-path wiring (015-QW4-PERF/MOE/DRAFTER-FAST): real device tensors with
// sentinel picks_out/G=8 tables so an ineligible or disabled step leaves them untouched.
class FastStageMoe final : public MoeHook {
public:
    explicit FastStageMoe(std::uint32_t drafter_eligibility) {
        const auto experts = static_cast<std::uint32_t>(q::kExperts);
        std::vector<std::uint16_t> smap(static_cast<std::size_t>(41) * experts, 0xFFFFU);
        for (std::size_t e = 0; e < experts; ++e) {
            smap[(39 * experts) + e] = static_cast<std::uint16_t>(e);
            smap[(static_cast<std::size_t>(tq::kDrafterLayer) * experts) + e] = static_cast<std::uint16_t>(e);
        }
        slot_map_ = fast_device_tensor(std::move(smap), ttnn::Shape({41, experts}), ttnn::DataType::UINT16);
        std::vector<std::uint32_t> flags(41, 0U);
        flags[39] = 1U;
        flags[tq::kDrafterLayer] = drafter_eligibility;
        eligibility_ = fast_device_tensor(std::move(flags), ttnn::Shape({41}), ttnn::DataType::UINT32);
        picks_out_ = fast_device_tensor(
            std::vector<std::uint32_t>(41 * 16, kFastPicksSentinel), ttnn::Shape({41, 1, 16}), ttnn::DataType::UINT32);
        b_table_.idx = fast_device_tensor(
            std::vector<std::uint16_t>(8, kFastIdxSentinel), ttnn::Shape({1, 1, 1, 8}), ttnn::DataType::UINT16);
        b_table_.group_weights = fast_device_tensor(
            std::vector<float>(8 * 32, kFastWeightSentinel),
            ttnn::Shape({1, 8, 32, 1}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::TILE);
        b_table_.pad_with_last = false;  // 0xFFFF padding, matching CompactStage(..., pad_index=true)
        b_table_.clear_unused_rows = false;
    }

    int variants(int) const override { return 2; }
    std::optional<ttiom::dense::FastPathBindings> fast_path_bindings(int layer, int /*variant*/ = 1) const override {
        if (layer != 39 && layer != tq::kDrafterLayer) {
            return std::nullopt;
        }
        return ttiom::dense::FastPathBindings{
            .slot_map = &slot_map_, .eligibility = &eligibility_, .picks_out = &picks_out_, .b_table = b_table_};
    }
    int route(const MoeInput&) override { return 0; }
    void hot(const MoeDeviceInput&) override {}
    void cold(const MoeInput&) override {}
    void combine(const MoeDeviceInput&, ttnn::Tensor&) override {}

    const ttnn::Tensor& picks_out() const { return picks_out_; }
    const ttiom::ops::RouteTopkBTable& b_table() const { return b_table_; }

private:
    ttnn::Tensor slot_map_, eligibility_, picks_out_;
    ttiom::ops::RouteTopkBTable b_table_;
};

// Suite fast: real DrafterProgram::segment_a through Router::run with sparse head_rows {3}: active_row routes
// route_topk on staging row 3 into picks_out[40] and the G=8 table, eligibility 0 / moe_fast_path=false leave the
// sentinels, and Backbone's Router::run still selects "live_rows" with no active_row.
void run_drafter_fast_path_stage() {
    const auto& model = shared_model_gguf();
    const auto& drafter_gguf = shared_local_drafter_gguf();
    const auto& emb = shared_embedding();
    ttiom::dense::Config cfg{
        .context_length = 4'096,
        .chunk_tokens = 32,
        .sessions = 1,
        .fp32 = "hc,qsa,indexer,router",
        .kv_format = "bfp8_b",
        .moe_fast_path = true,
        .verify_rows = 4};
    q::RecipeOptions ropt{
        .layers = std::vector<int>{39}, .top = false, .allocate_state = true, .drafter = &drafter_gguf};
    q::Recipe recipe(model, cfg, q::Precision::parse(cfg.fp32), std::move(ropt));
    ttiom::dense::Context ctx{
        .device = td::device(),
        .decode_rows = 32,
        .chunk_tokens = 32,
        .upload = {},
        .upload_sharded = {},
        .sweep_tokens = 32,
        .engram_layers = {},
        .gguf = &model};
    ttiom::dense::MemoryReport mem;
    recipe.load(ctx, mem);

    ShapeEnv env{.device = td::device(), .R = 32, .config = cfg, .rows = 0, .step = 0};
    q::Program backbone(env, recipe);
    q::DrafterProgram drafter(env, recipe, backbone);
    const int L = tq::kDrafterLayer;
    CHECK(drafter.env().moe_fast_path);

    const std::size_t row_bytes = emb.row_bytes();
    std::vector<std::byte> e0_host(32 * row_bytes, std::byte{0});
    const std::int32_t e0_tok = 1234;
    emb.gather(std::span(&e0_tok, 1), std::span(e0_host).subspan(static_cast<std::size_t>(3) * row_bytes, row_bytes));
    ttnn::copy_to_device(
        td::device().mesh_command_queue(0),
        e0_host.data() + (static_cast<std::size_t>(3) * row_bytes),
        drafter.e0(),
        tt::tt_metal::BufferRegion(static_cast<std::size_t>(3) * row_bytes, row_bytes));

    const std::vector<q::QsaRow> qsa_rows{{.row = 3, .session = 0, .pos = 0}};
    const std::vector<int> head_rows{3};
    const std::size_t sw = (q::kWidth / 2) + q::kExperts;
    auto set_step = [&] {
        drafter.set_tables(q::DrafterStepPlan{
            .h_source = q::DrafterStepPlan::Source::none,
            .qsa_rows = qsa_rows,
            .head_rows = head_rows,
            .save_out = false});
        CHECK(drafter.env().tables.host("active_row", 0)[0] == 3U);
        CHECK(drafter.env().tables.host("route_live_rows", 0)[0] == 1U);
        CHECK(drafter.env().tables.host("live_rows", 0)[0] == 4U);
        drafter.write_tables();
    };
    auto run_a = [&] {
        env.rows = 4;
        env.step += 1;
        env.points = nullptr;
        drafter.segment_a();
        tt::tt_metal::distributed::Finish(td::device().mesh_command_queue(0));
    };
    auto read_row = [&](const ttnn::Tensor& staging, int row) {
        std::vector<float> out(sw, 0.0F);
        ttnn::copy_to_host(
            td::device().mesh_command_queue(0),
            staging,
            reinterpret_cast<std::byte*>(out.data()),
            tt::tt_metal::BufferRegion(static_cast<std::size_t>(row) * sw * sizeof(float), sw * sizeof(float)));
        return out;
    };
    auto check_sentinels = [&](const FastStageMoe& moe) {
        const std::vector<std::uint32_t> picks = moe.picks_out().to_vector<std::uint32_t>();
        REQUIRE(picks.size() == 41U * 16U);
        CHECK(std::all_of(picks.begin(), picks.end(), [](std::uint32_t v) { return v == kFastPicksSentinel; }));
        CHECK(moe.b_table().idx.to_vector<std::uint16_t>() == std::vector<std::uint16_t>(8, kFastIdxSentinel));
        const std::vector<float> gw = moe.b_table().group_weights.to_vector<float>();
        REQUIRE(gw.size() == 8U * 32U);
        CHECK(std::all_of(gw.begin(), gw.end(), [](float v) { return v == kFastWeightSentinel; }));
    };

    // eligibility[40] = 1: route_topk runs on staging row 3 (active_row) despite live_rows = 4.
    {
        FastStageMoe moe(1U);
        drafter.env().moe = &moe;
        set_step();
        run_a();
        const std::vector<float> row3 = read_row(drafter.staging(), 3);
        std::array<std::int32_t, tq::kPicks> host_picks{};
        std::array<float, tq::kPicks> host_weights{};
        drafter.router().pick(L, row3, 1, host_picks, host_weights, {}, {});

        const std::vector<std::uint32_t> picks_all = moe.picks_out().to_vector<std::uint32_t>();
        REQUIRE(picks_all.size() == 41U * 16U);
        const std::size_t base = static_cast<std::size_t>(tq::kDrafterLayer) * 16U;
        for (int j = 0; j < tq::kPicks; ++j) {
            CAPTURE(j);
            const auto uj = static_cast<std::size_t>(j);
            const std::uint32_t expert = static_cast<std::uint32_t>(host_picks[uj]);
            const std::uint32_t word_expert = (picks_all[base + (uj / 2U)] >> ((uj & 1U) * 16U)) & 0xFFFFU;
            const std::uint32_t word_slot = (picks_all[base + 4U + (uj / 2U)] >> ((uj & 1U) * 16U)) & 0xFFFFU;
            CHECK(word_expert == expert);
            CHECK(word_slot == expert);  // row 40 slot_map is the identity
            CHECK(picks_all[base + 8U + uj] == std::bit_cast<std::uint32_t>(host_weights[uj]));
        }
        for (std::size_t l = 0; l < 41U; ++l) {
            if (l == static_cast<std::size_t>(tq::kDrafterLayer)) {
                continue;
            }
            for (std::size_t w = 0; w < 16U; ++w) {
                CHECK(picks_all[(l * 16U) + w] == kFastPicksSentinel);
            }
        }

        std::vector<HotPick> hot_picks;
        for (int j = 0; j < tq::kPicks; ++j) {
            const auto expert = static_cast<std::int16_t>(host_picks[static_cast<std::size_t>(j)]);
            hot_picks.push_back(HotPick{
                .row = 3, .expert = expert, .slot = expert, .weight = host_weights[static_cast<std::size_t>(j)]});
        }
        ttiom::devexp::CompactStage stage(q::kExperts, 8, /*pad_index=*/true);
        stage.update(hot_picks);
        CHECK(moe.b_table().idx.to_vector<std::uint16_t>() == stage.idx());
        const std::vector<float> gw = moe.b_table().group_weights.to_vector<float>();
        const std::vector<float>& ref = stage.weight_tiles();
        REQUIRE(gw.size() == 8U * 32U);
        for (std::size_t g = 0; g < 8U; ++g) {
            for (std::size_t r = 0; r < 32U; ++r) {
                CAPTURE(g);
                CAPTURE(r);
                const std::uint32_t want = r == 3U ? std::bit_cast<std::uint32_t>(ref[(g * 1024U) + 48U]) : 0U;
                CHECK(std::bit_cast<std::uint32_t>(gw[(g * 32U) + r]) == want);
            }
        }
    }

    // eligibility[40] = 0: no writes, sentinels intact.
    {
        FastStageMoe moe(0U);
        drafter.env().moe = &moe;
        set_step();
        run_a();
        check_sentinels(moe);
    }

    // moe_fast_path=false: no route_topk even with eligible tensors, sentinels intact.
    {
        FastStageMoe moe(1U);
        drafter.env().moe = &moe;
        const bool saved = drafter.env().moe_fast_path;
        drafter.env().moe_fast_path = false;
        set_step();
        run_a();
        drafter.env().moe_fast_path = saved;
        check_sentinels(moe);
    }

    // Backbone Router::run keeps "live_rows" and no active_row.
    {
        FastStageMoe moe(0U);
        backbone.env().moe = &moe;
        CHECK(backbone.env().moe_fast_path);
        CHECK(backbone.env().tables.contains("live_rows"));
        CHECK_FALSE(backbone.env().tables.contains("active_row"));
        const std::vector<std::int32_t> tokens{1};
        const Step step{.mode = Mode::Decode, .tokens = tokens, .start_pos = 0, .logits = Logits::None};
        backbone.tables(std::span(&step, 1));
        CHECK(backbone.env().tables.host("live_rows", 0)[0] == 1U);
        backbone.write_tables(0);
        env.rows = 1;
        env.step += 1;
        env.points = nullptr;
        backbone.router(39).run(39);
        tt::tt_metal::distributed::Finish(td::device().mesh_command_queue(0));
        const std::vector<float> row0 = read_row(backbone.buffers().staging, 0);
        std::array<std::int32_t, tq::kPicks> host_picks{};
        std::array<float, tq::kPicks> host_weights{};
        backbone.router(39).pick(39, row0, 1, host_picks, host_weights, {}, {});
        const std::vector<std::uint32_t> picks_all = moe.picks_out().to_vector<std::uint32_t>();
        const std::size_t base = static_cast<std::size_t>(39) * 16U;
        for (int j = 0; j < tq::kPicks; ++j) {
            const auto uj = static_cast<std::size_t>(j);
            const std::uint32_t expert = static_cast<std::uint32_t>(host_picks[uj]);
            const std::uint32_t word_expert = (picks_all[base + (uj / 2U)] >> ((uj & 1U) * 16U)) & 0xFFFFU;
            const std::uint32_t word_slot = (picks_all[base + 4U + (uj / 2U)] >> ((uj & 1U) * 16U)) & 0xFFFFU;
            CHECK(word_expert == expert);
            CHECK(word_slot == expert);
            CHECK(picks_all[base + 8U + uj] == std::bit_cast<std::uint32_t>(host_weights[uj]));
        }
        for (std::size_t l = 0; l < 41U; ++l) {
            if (l == 39U) {
                continue;
            }
            for (std::size_t w = 0; w < 16U; ++w) {
                CHECK(picks_all[(l * 16U) + w] == kFastPicksSentinel);
            }
        }
    }
}

// Fast (<10 s) focused default check for Drafter STREAM-REST BankOrder/Reordered dispatch (q_proj + mtp.fc_*)
// and golden parity across 32-row and 1..4-row live buckets via DrafterProgram::segment_a.
void run_drafter_stream_rest_smoke() {
    const auto root = require_golden_root("mtp-s1");
    const Golden g = Golden::open("mtp-s1", root);
    const CeilingReport report = CeilingReport::open("mtp-s1", root);
    const auto precision = tq::ceiling_precision(report);
    const int L = tq::kDrafterLayer;
    const auto& emb = shared_embedding();

    ttiom::dense::Config cfg{
        .context_length = std::max<std::int64_t>(4096, g.end() + 64),
        .chunk_tokens = 32,
        .sessions = 1,
        .fp32 = "hc,qsa,indexer,router",
        .kv_format = "bfp8_b",
        .verify_rows = 4,
        .dense_reordered = true};

    q::RecipeOptions ropt{
        .layers = std::vector<int>{39}, .top = false, .allocate_state = true, .drafter = &shared_local_drafter_gguf()};
    q::Recipe recipe(shared_model_gguf(), cfg, precision, std::move(ropt));
    ttiom::dense::Context ctx{
        .device = td::device(),
        .decode_rows = 32,
        .chunk_tokens = 32,
        .upload = {},
        .upload_sharded = {},
        .sweep_tokens = 32,
        .engram_layers = {},
        .gguf = &shared_model_gguf()};
    ttiom::dense::MemoryReport mem;
    recipe.load(ctx, mem);

    const auto* dw = recipe.drafter_weights();
    REQUIRE(dw != nullptr);
    for (const char* w : {"layers.40.self_attn.q_proj.weight", "mtp.fc_embedding.weight", "mtp.fc_hidden.weight"}) {
        CAPTURE(w);
        CHECK(dw->plan(w).layout.kind == ttiom::dense::LayoutKind::BankOrder);
        CHECK(dw->plan(w).layout.k_order == ttiom::dense::KOrder::Reordered);
    }

    ShapeEnv env{.device = td::device(), .R = 32, .config = cfg, .rows = 0, .step = 0};
    q::Program backbone(env, recipe);
    q::DrafterProgram drafter(env, recipe, backbone);

    const std::vector<std::string> check_pts = {
        "mtp.enorm", "mtp.hnorm", "mtp.emb", "in", "attn.x", "attn.post", "attn.y", "mid", "ffn.x", "router.logits"};
    const auto& all_tokens = g.tokens();
    const std::size_t row_bytes = emb.row_bytes();
    std::vector<std::byte> e0_host(32 * row_bytes, std::byte{0});

    std::map<std::string, FloatAcc> acc;
    auto run_slice = [&](std::int64_t first, int rows) {
        std::vector<std::int32_t> next_tokens(static_cast<std::size_t>(rows));
        std::vector<q::QsaRow> qsa_rows(static_cast<std::size_t>(rows));
        std::vector<int> head_rows(static_cast<std::size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            next_tokens[static_cast<std::size_t>(r)] = all_tokens[static_cast<std::size_t>(first + r + 1)];
            qsa_rows[static_cast<std::size_t>(r)] = {.row = r, .session = 0, .pos = first + r};
            head_rows[static_cast<std::size_t>(r)] = r;
        }
        std::fill(e0_host.begin(), e0_host.end(), std::byte{0});
        emb.gather(next_tokens, std::span(e0_host).first(static_cast<std::size_t>(rows) * row_bytes));
        ttnn::copy_to_device(
            td::device().mesh_command_queue(0),
            e0_host.data(),
            drafter.e0(),
            tt::tt_metal::BufferRegion(0, static_cast<std::size_t>(rows) * row_bytes));

        drafter.set_tables(q::DrafterStepPlan{
            .h_source = q::DrafterStepPlan::Source::none,
            .qsa_rows = qsa_rows,
            .head_rows = head_rows,
            .save_out = false});
        drafter.write_tables();

        const auto gh = g.rows(L, "mtp.h", first, rows);
        const auto gt = g.index_rows(L, "indexer.topk", first, rows);
        EagerMode eager;
        eager.override("mtp.h", L, gh.data);
        std::vector<std::int32_t> block_picks;
        block_picks.reserve(static_cast<std::size_t>(rows) * tq::kQsaPicks);
        for (int r = 0; r < rows; ++r) {
            const auto bp = tq::golden_block_picks(gt.row(r), 0);
            block_picks.insert(block_picks.end(), bp.begin(), bp.end());
        }
        eager.override(q::kQsaOwnPicks, L, std::move(block_picks));
        for (const auto& pt : check_pts) {
            eager.probe(pt, L);
        }
        const Step eager_step{.mode = Mode::Decode, .tokens = next_tokens, .start_pos = first, .logits = Logits::None};
        eager.step_begin(eager_step);
        env.points = &eager;
        env.rows = rows;
        ++env.step;
        drafter.segment_a();
        tt::tt_metal::distributed::Finish(td::device().mesh_command_queue(0));
        eager.step_end();
        env.points = nullptr;

        for (const auto& pt : check_pts) {
            const auto got = eager.probed(pt, L);
            const HostTensor<float> ref = g.rows(L, pt, first, rows);
            auto& fa = acc[pt];
            fa.got.insert(fa.got.end(), got.begin(), got.end());
            fa.ref.insert(fa.ref.end(), ref.data.begin(), ref.data.end());
        }
    };

    // Cover 32-row bucket plus live rows 1, 2, 3, 4 on contiguous mtp-s1 prefix (42 tokens <= g.n_tokens()).
    std::int64_t pos = 0;
    for (const int rows : {32, 1, 2, 3, 4}) {
        REQUIRE(pos + rows <= g.n_tokens());
        run_slice(pos, rows);
        pos += rows;
    }

    for (const auto& [pt, fa] : acc) {
        const auto m = td::compare(fa.got, fa.ref);
        const auto b = tq::point_bound(report, Phase::Prefill, L, pt);
        CHECK(m.nonfinite_equal);
        if (b) {
            CAPTURE(pt);
            CHECK(m.rel_l2 <= *b);
        }
    }
}

}  // namespace

TEST_SUITE("fast") {
    TEST_CASE("drafter stage: mtp-s1 per-layer (prefill, decode, chain/2, chain/3)") {
        run_drafter_per_layer("mtp-s1", 0);
    }
    TEST_CASE("drafter stage: STREAM-REST BankOrder Reordered (q_proj + mtp.fc_*) mtp-s1 smoke") {
        run_drafter_stream_rest_smoke();
    }
    TEST_CASE("drafter stage: fast path routing uses sparse active_row and G=8 tables") {
        run_drafter_fast_path_stage();
    }
    TEST_CASE("drafter stage: Bfp8B heterogeneous Drafter plan (unfused QSA + fused GR + SharedExpert + head prefix)") {
        const auto root = require_golden_root("mtp-s1");
        const Golden g = Golden::open("mtp-s1", root);
        const CeilingReport report = CeilingReport::open("mtp-s1", root);
        const auto precision = tq::ceiling_precision(report);
        const int L = tq::kDrafterLayer;

        ttiom::dense::Config cfg;
        cfg.context_length = std::max<std::int64_t>(4096, g.end() + 64);
        cfg.chunk_tokens = 32;
        cfg.sessions = 1;
        cfg.fp32 = "hc,qsa,indexer,router";
        cfg.kv_format = "bfp8_b";
        cfg.verify_rows = 4;
        cfg.gr_fused = true;

        q::RecipeOptions ropt{
            .layers = std::vector<int>{39},
            .top = true,
            .allocate_state = true,
            .drafter = &shared_local_drafter_gguf(),
            .drafter_head_vocab = 98304,
            .dense_override_for = [](ttiom::dense::MatrixRole role,
                                     std::string_view name) -> std::optional<ttiom::dense::MatrixOverride> {
                using ttiom::dense::Fidelity;
                using ttiom::dense::LogicalFormat;
                using ttiom::dense::MatrixOverride;
                if (role == ttiom::dense::MatrixRole::Backbone && name == "lm_head.weight") {
                    return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi4};
                }
                if (role == ttiom::dense::MatrixRole::Drafter &&
                    (name.ends_with("self_attn.q_proj.weight") || name.ends_with("self_attn.k_proj.weight") ||
                     name.ends_with("self_attn.v_proj.weight") || name.ends_with("self_attn.o_proj.weight") ||
                     name.ends_with("down_inject.weight") || name.ends_with("input_mix_weight_up.weight") ||
                     name.ends_with("input_mix_weight_down.weight") ||
                     name.ends_with("mlp.shared_expert.gate_proj.weight") ||
                     name.ends_with("mlp.shared_expert.up_proj.weight") ||
                     name.ends_with("mlp.shared_expert.down_proj.weight"))) {
                    return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi4};
                }
                return std::nullopt;
            }};
        q::Recipe recipe(shared_model_gguf(), cfg, precision, std::move(ropt));
        ttiom::dense::Context ctx{
            .device = td::device(),
            .decode_rows = 32,
            .chunk_tokens = 32,
            .upload = {},
            .upload_sharded = {},
            .sweep_tokens = 32,
            .engram_layers = {},
            .gguf = &shared_model_gguf()};
        ttiom::dense::MemoryReport mem;
        recipe.load(ctx, mem);

        const auto* dw = recipe.drafter_weights();
        REQUIRE(dw != nullptr);
        CHECK(recipe.host_head_bf16().empty());
        CHECK(recipe.weights().plan("lm_head.weight").logical == ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(
            dw->plan("layers." + std::to_string(L) + ".self_attn.q_proj.weight").logical ==
            ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(
            dw->plan("layers." + std::to_string(L) + ".self_attn.indexer.index_qk_proj.weight").logical ==
            ttiom::dense::LogicalFormat::Bf16);
        CHECK(dw->plan("mtp.fc_embedding.weight").logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(
            dw->plan("mtp.hyper_connection_mixer.input_mix_weight_down.weight").logical ==
            ttiom::dense::LogicalFormat::Bfp8B);
        CHECK(
            dw->top("mtp.hyper_connection_mixer.input_mix_weight_down.weight").buffer()->size() ==
            dw->plan("mtp.hyper_connection_mixer.input_mix_weight_down.weight").padded_bytes);

        // Zero-cost no-op MoeHook (routed experts are out of scope for COMPACT-DENSE and loading 256 experts adds >12
        // s).
        struct NoopMoeHook final : MoeHook {
            void prepare(const ttiom::dense::Context&) override {}
            int route(const MoeInput&) override { return 0; }
            void hot(const MoeDeviceInput&) override {}
            void cold(const MoeInput&) override {}
            void combine(const MoeDeviceInput&, ttnn::Tensor&) override {}
        } noop_moe;

        ShapeEnv env{.device = td::device(), .R = 32, .config = cfg, .rows = 1, .step = 1};
        q::Program backbone(env, recipe);
        q::DrafterProgram drafter(env, recipe, backbone);
        const std::size_t dv = backbone.head().drafter_vocab();
        CHECK(dv == 107520U);
        const std::vector<int> no_engram;
        SegmentHooks hooks(noop_moe, nullptr, env, backbone, no_engram);

        // Feed real mtp-s1 golden inputs (e0, mtp.h, indexer.topk) and run full Drafter decode through head prefix.
        const auto& emb = shared_embedding();
        const std::int32_t next_tok = g.tokens().at(1);
        std::vector<std::byte> e0_host(32U * emb.row_bytes(), std::byte{0});
        emb.gather(std::span(&next_tok, 1), std::span(e0_host).first(emb.row_bytes()));
        ttnn::copy_to_device(
            td::device().mesh_command_queue(0),
            e0_host.data(),
            drafter.e0(),
            tt::tt_metal::BufferRegion(0, emb.row_bytes()));

        const std::vector<q::QsaRow> qsa_rows{{.row = 0, .session = 0, .pos = 0}};
        const std::vector<int> head_rows{0};
        drafter.set_tables(q::DrafterStepPlan{
            .h_source = q::DrafterStepPlan::Source::none,
            .qsa_rows = qsa_rows,
            .head_rows = head_rows,
            .save_out = false});
        drafter.write_tables();

        const auto gh = g.rows(L, "mtp.h", 0, 1);
        const auto gt = g.index_rows(L, "indexer.topk", 0, 1);
        EagerMode eager;
        eager.override("mtp.h", L, gh.data);
        const auto bp = tq::golden_block_picks(gt.row(0), 0);
        eager.override(q::kQsaOwnPicks, L, std::vector<std::int32_t>(bp.begin(), bp.end()));
        eager.probe("attn.x", L);
        eager.probe("attn.y", L);
        eager.probe("ffn.x", L);
        eager.probe("final.x", q::kTopLayer);
        const Step eager_step{
            .mode = Mode::Decode, .tokens = std::span(&next_tok, 1), .start_pos = 0, .logits = Logits::None};
        eager.step_begin(eager_step);
        env.points = &eager;
        drafter.segment_a();
        drafter.segment_b(hooks);
        drafter.segment_h(hooks);
        tt::tt_metal::distributed::Finish(td::device().mesh_command_queue(0));
        eager.step_end();
        env.points = nullptr;

        // Verify Drafter head prefix logits and argmax against independent packed-weight BFP8_B FP64 reference.
        namespace bref = ttiom::test::qwen4::bfp8_ref;
        const std::span<const float> head_in = eager.probed("final.x", q::kTopLayer);
        REQUIRE(head_in.size() >= 2048U);
        std::vector<float> got_logits(dv, 0.0f);
        backbone.head().read_drafter_logits(0, got_logits);
        std::vector<std::uint32_t> am(32, 0);
        backbone.head().read_drafter_argmax(am);

        const q::Qwen4Args qargs = q::Qwen4Args::from_gguf(shared_model_gguf());
        q::GgufPlanOptions plan_opts;
        plan_opts.dram_banks = td::device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        plan_opts.dense_override_for = [](ttiom::dense::MatrixRole role,
                                          std::string_view name) -> std::optional<ttiom::dense::MatrixOverride> {
            using ttiom::dense::Fidelity;
            using ttiom::dense::LogicalFormat;
            using ttiom::dense::MatrixOverride;
            if (role == ttiom::dense::MatrixRole::Backbone && name == "lm_head.weight") {
                return MatrixOverride{.logical = LogicalFormat::Bfp8B, .fidelity = Fidelity::HiFi4};
            }
            return std::nullopt;
        };
        const ttiom::dense::GgufUploadPlan bfp8_plan = q::qwen4_gguf_plan(shared_model_gguf(), qargs, false, plan_opts);
        const auto& head_spec = bref::find_spec(bfp8_plan, "lm_head.weight");
        const std::array<std::uint32_t, 1> row0{0U};
        constexpr std::uint32_t kSliceCols = 8192U;
        const std::uint32_t tail_begin = static_cast<std::uint32_t>(dv) - kSliceCols;
        for (const std::uint32_t c0 : {std::uint32_t{0U}, tail_begin}) {
            CAPTURE(c0);
            const std::vector<float> ref_slice =
                bref::matmul_chunked_bfp8_spec_fp64(shared_model_gguf(), head_spec, head_in, row0, kSliceCols, c0);
            const std::span<const float> got_slice(got_logits.data() + c0, kSliceCols);
            CHECK(bref::rel_l2(got_slice, ref_slice) < 5e-3);
            CHECK(bref::cos_sim(got_slice, ref_slice) >= 0.9995);
        }
        CHECK(am[0] < dv);
        CHECK(am[0] == static_cast<std::uint32_t>(td::argmax(got_logits)));
        const std::uint32_t am_tile_begin = (am[0] / 32U) * 32U;
        const std::vector<float> ref_am_tile =
            bref::matmul_chunked_bfp8_spec_fp64(shared_model_gguf(), head_spec, head_in, row0, 32U, am_tile_begin);
        const std::span<const float> got_am_tile(got_logits.data() + am_tile_begin, 32U);
        CHECK(bref::rel_l2(got_am_tile, ref_am_tile) < 5e-3);
    }
}

TEST_SUITE("full") {
    TEST_CASE("drafter stage full: STREAM-REST BankOrder Reordered (q_proj + mtp.fc_*) mtp-s1 per-layer") {
        run_drafter_per_layer("mtp-s1", 0, /*dense_reordered=*/true);
    }
    TEST_CASE("drafter stage full: mtp-l1 per-layer from state 2048") { run_drafter_per_layer("mtp-l1", 2048); }
    TEST_CASE("drafter stage full: mtp-s1 free from device Backbone streams (q8_0)") {
        run_drafter_free("mtp-s1", q8_model_path());
    }
    TEST_CASE("drafter stage full: mtp-l1 free from device Backbone streams") { run_drafter_free("mtp-l1"); }
}

TEST_SUITE("bench" * doctest::skip()) {
    TEST_CASE(
        "drafter bench: 1-session 128k trace, speed (catch_up(4)+draft(3) <= 15 ms), plain decode, 8-session trace") {
        const auto& drafter_gguf = shared_drafter_gguf();
        auto pct = [](std::vector<double> v, double p) {
            std::sort(v.begin(), v.end());
            const std::size_t idx = std::min(v.size() - 1, static_cast<std::size_t>(p * static_cast<double>(v.size())));
            return v[idx];
        };

        // 1. Plain decode baseline WITHOUT Drafter (1 Session, 128k, MXFP4, traced, 250 reps).
        double base_decode_ms = 0.0;
        {
            std::unique_ptr<ttiom::test::moe::MoeStepKit> kit;
            tq::FullStack fs(tq::FullStackOptions{
                .sessions = 1,
                .context_length = 131072,
                .chunk_tokens = 2048,
                .drafter = nullptr,
                .replay = true,
                .moe = [&](const GgufSet& gguf) -> MoeHook& {
                    ttiom::test::moe::MoeStepOptions opt;
                    opt.moe.reproducible = true;
                    const ttiom::moe::MoeShape shape = q::moe_shape(q::Qwen4Args::from_gguf(gguf), 0);
                    kit = ttiom::test::moe::make_moe_step(gguf, shape, opt);
                    return kit->step();
                }});
            kit->step().load_initial_experts(true);
            fs.reset(0);
            std::int32_t tok = 100;
            for (int i = 0; i < 20; ++i) {
                fs.stack().run(
                    Step{.mode = Mode::Decode, .tokens = std::span(&tok, 1), .start_pos = i, .logits = Logits::Last});
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 20; i < 270; ++i) {
                fs.stack().run(
                    Step{.mode = Mode::Decode, .tokens = std::span(&tok, 1), .start_pos = i, .logits = Logits::Last});
            }
            const auto t1 = std::chrono::steady_clock::now();
            base_decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 250.0;
            std::cout << "BENCH plain decode (no drafter, 1s 128k): " << base_decode_ms << " ms/tok ("
                      << (1000.0 / base_decode_ms) << " tok/s), traces " << fs.traces().total_bytes << " B\n"
                      << std::flush;
        }

        // 2. With Drafter (1 Session, 128k, MXFP4, traced): trace region, plain decode, and Drafter speed (250 reps).
        {
            std::unique_ptr<ttiom::test::moe::MoeStepKit> kit;
            tq::FullStack fs(tq::FullStackOptions{
                .sessions = 1,
                .context_length = 131072,
                .chunk_tokens = 2048,
                .drafter = &drafter_gguf,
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
            const std::uint64_t tr1 = fs.traces().total_bytes;
            std::cout << "BENCH 1-session 128k traces: " << tr1 << " B ("
                      << (static_cast<double>(tr1) / (1024.0 * 1024.0))
                      << " MiB), 1.5x = " << (1.5 * static_cast<double>(tr1) / (1024.0 * 1024.0)) << " MiB\n"
                      << std::flush;
            CHECK(static_cast<double>(tr1) * 1.5 <= 256.0 * 1024.0 * 1024.0);

            // Plain decode WITH Drafter open (250 reps).
            fs.reset(0);
            std::int32_t tok = 100;
            for (int i = 0; i < 20; ++i) {
                fs.stack().run(
                    Step{.mode = Mode::Decode, .tokens = std::span(&tok, 1), .start_pos = i, .logits = Logits::Last});
            }
            const auto dt0 = std::chrono::steady_clock::now();
            for (int i = 20; i < 270; ++i) {
                fs.stack().run(
                    Step{.mode = Mode::Decode, .tokens = std::span(&tok, 1), .start_pos = i, .logits = Logits::Last});
            }
            const auto dt1 = std::chrono::steady_clock::now();
            const double with_decode_ms = std::chrono::duration<double, std::milli>(dt1 - dt0).count() / 250.0;
            const double diff_pct = 100.0 * (with_decode_ms - base_decode_ms) / base_decode_ms;
            std::cout << "BENCH plain decode (with drafter, 1s 128k): " << with_decode_ms << " ms/tok ("
                      << (1000.0 / with_decode_ms) << " tok/s), delta " << diff_pct << "%\n"
                      << std::flush;

            // Drafter catch_up(4 rows, draft=true) + draft(k=3) speed (20 warm-up + 250 reps).
            fs.reset(0);
            const std::vector<std::int32_t> tok4{100, 101, 102, 103};
            const std::vector<std::int32_t> nxt4{101, 102, 103, 104};
            const int s0[1] = {0};
            std::vector<std::int32_t> out3(3);
            std::vector<double> cu_ms, dr_ms, tot_ms;
            cu_ms.reserve(250);
            dr_ms.reserve(250);
            tot_ms.reserve(250);
            for (int rep = 0; rep < 270; ++rep) {
                const std::int64_t pos = static_cast<std::int64_t>(rep) * 4;
                fs.stack().run(Step{.mode = Mode::Prefill, .tokens = tok4, .start_pos = pos, .logits = Logits::None});
                tt::tt_metal::distributed::Finish(td::device().mesh_command_queue(0));
                const CatchUp cu{.session = 0, .first_row = 0, .rows = 4, .next_tokens = nxt4, .draft = true};
                const auto t0 = std::chrono::steady_clock::now();
                fs.stack().drafter().catch_up(std::span(&cu, 1));
                const auto t1 = std::chrono::steady_clock::now();
                fs.stack().drafter().draft(s0, 3, out3);
                const auto t2 = std::chrono::steady_clock::now();
                if (rep >= 20) {
                    cu_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                    dr_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
                    tot_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t0).count());
                }
            }
            const double p50_cu = pct(cu_ms, 0.50), p90_cu = pct(cu_ms, 0.90);
            const double p50_dr = pct(dr_ms, 0.50), p90_dr = pct(dr_ms, 0.90);
            const double p50_tot = pct(tot_ms, 0.50), p90_tot = pct(tot_ms, 0.90);
            std::cout << "BENCH drafter (1s 128k MXFP4, 250 reps):\n"
                      << "  catch_up(4, draft=true): p50 " << p50_cu << " ms, p90 " << p90_cu << " ms\n"
                      << "  draft(k=3) [2 fwds]:     p50 " << p50_dr << " ms, p90 " << p90_dr << " ms (per fwd p50 "
                      << (p50_dr / 2.0) << " ms, p90 " << (p90_dr / 2.0) << " ms)\n"
                      << "  total catch_up+draft:    p50 " << p50_tot << " ms, p90 " << p90_tot
                      << " ms (bound <= 15 ms)\n"
                      << std::flush;
            CHECK(p50_tot <= 15.0);
        }

        // 3. 8 Sessions, 128k, MXFP4: trace region check.
        {
            std::unique_ptr<ttiom::test::moe::MoeStepKit> kit;
            tq::FullStack fs(tq::FullStackOptions{
                .sessions = 8,
                .context_length = 131072,
                .chunk_tokens = 2048,
                .drafter = &drafter_gguf,
                .replay = true,
                .moe = [&](const GgufSet& gguf) -> MoeHook& {
                    ttiom::test::moe::MoeStepOptions opt;
                    opt.moe.reproducible = true;
                    opt.moe.drafter = &drafter_gguf;
                    const ttiom::moe::MoeShape shape = q::moe_shape(q::Qwen4Args::from_gguf(gguf), 1);
                    kit = ttiom::test::moe::make_moe_step(gguf, shape, opt);
                    return kit->step();
                }});
            const std::uint64_t tr8 = fs.traces().total_bytes;
            std::cout << "BENCH 8-session 128k traces: " << tr8 << " B ("
                      << (static_cast<double>(tr8) / (1024.0 * 1024.0))
                      << " MiB), 1.5x = " << (1.5 * static_cast<double>(tr8) / (1024.0 * 1024.0)) << " MiB\n"
                      << std::flush;
            CHECK(static_cast<double>(tr8) * 1.5 <= 256.0 * 1024.0 * 1024.0);
        }
    }
}
