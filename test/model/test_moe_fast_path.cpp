// SPDX-License-Identifier: Apache-2.0

// Model verification tests for Fast-path Layers (015-QW4-PERF/MOE/FAST-PATH): pick parity through
// moe_fast_path_verify (route_topk picks_out/slot_map against host route_rows), bitwise greedy logits over 256
// tokens and 1,000 decode steps at 8K and 256K, mixed residency (20 layers of 256 slots + 20 of 224), and the
// all-partial UD-Q4_K_XL no-op path. Run alone: see each case's command and writes beside its registration in
// test/model/CMakeLists.txt.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dense/testing.hpp"
#include "full_stack.hpp"
#include "model/dense/kv_io.hpp"
#include "model/dense/recipe.hpp"
#include "model/dense/session_state.hpp"
#include "model/model.hpp"
#include "moe_step_kit.hpp"
#include "temp_dir.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engine/kv_policy.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace {

namespace moe = ttiom::test::moe;
namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;

constexpr int kLayers = 40;
constexpr int kExperts = 256;
constexpr int kChunk = 2048;
constexpr int kVocab = 248'320;
constexpr int kGreedyTokens = 256;
constexpr int kDecodeSteps = 1000;
constexpr int kPrompt8k = 8192;
constexpr int kPrompt256k = 260'096;  // 127 chunks of 2,048

enum class PlacementKind { all_hot, mixed, ud };

constexpr const char* kDefaultDrafterGguf =
    "/nfs/s01/qwen4-35b-a3b/unsloth/Qwen4-35B-A3B-GGUF/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf";

std::filesystem::path drafter_gguf_path() {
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

struct StackSpec {
    std::optional<std::filesystem::path> model_path{};
    PlacementKind kind = PlacementKind::all_hot;
    std::int64_t context_length = 131'072;
    int chunk_tokens = kChunk;
    int sessions = 1;
    int verify_rows = 0;
    bool fast_path = false;
    bool verify = false;
    std::optional<bool> fused_experts{};
    std::optional<bool> router_fused = false;  // hold Reordered router_fused off for Exact parity (ADR 015)
    std::optional<std::string> shared_expert_layout = "off";  // hold Reordered shared_expert off for Exact parity
    std::optional<std::string> kv_format{};
    std::optional<std::uint64_t> cache_reserve_mib{};
    bool head_none_last = false;
    bool drafter = false;       // spec 3: open the Drafter GgufSet alongside the Backbone
    bool drafter_fill = false;  // dense::Config::drafter_fill (D_F capture)
};

struct FastStack {
    std::unique_ptr<ttiom::test::TempDir> tmp;
    std::unique_ptr<ttiom::GgufSet> drafter_gguf;  // outlives FullStack and MoeStepKit
    std::unique_ptr<moe::MoeStepKit> kit;
    std::unique_ptr<t::FullStack> full;
};

std::unique_ptr<FastStack> open_stack(const StackSpec& spec) {
    auto fs = std::make_unique<FastStack>();
    fs->tmp = std::make_unique<ttiom::test::TempDir>();
    if (spec.drafter) {
        const std::filesystem::path p = drafter_gguf_path();
        if (!std::filesystem::is_regular_file(p)) {
            std::cerr << "skipped: no drafter GGUF at " << p.string() << "\n";
            std::exit(77);
        }
        fs->drafter_gguf = std::make_unique<ttiom::GgufSet>(p);
    }
    auto* raw = fs.get();
    t::FullStackOptions fo{
        .sessions = spec.sessions,
        .context_length = spec.context_length,
        .chunk_tokens = spec.chunk_tokens,
        .verify_rows = spec.verify_rows,
        .replay = true,
    };
    if (spec.model_path.has_value()) {
        fo.model_path = *spec.model_path;
    }
    fo.moe_fast_path = spec.fast_path;
    fo.moe_fast_path_verify = spec.verify;
    fo.moe_fused_experts = spec.fused_experts;
    fo.router_fused = spec.router_fused;
    fo.shared_expert_layout = spec.shared_expert_layout;
    fo.kv_format = spec.kv_format;
    fo.drafter = fs->drafter_gguf.get();
    fo.drafter_fill = spec.drafter_fill;
    fo.moe = [raw, spec](const ttiom::GgufSet& model) -> ttiom::dense::MoeHook& {
        const ttiom::moe::MoeShape shape =
            q::moe_shape(q::Qwen4Args::from_gguf(model), raw->drafter_gguf != nullptr ? 1 : 0);
        moe::MoeStepOptions mo;
        if (spec.kind == PlacementKind::all_hot) {
            mo.placement.profile.shipped = moe::write_uniform_profile(
                raw->tmp->path("fast-path-uniform.profile"), shape.backbone_layers, shape.experts, shape.k);
        } else if (spec.kind == PlacementKind::mixed) {
            mo.placement.profile.shipped = moe::write_uniform_profile(
                raw->tmp->path("fast-path-mixed.profile"), shape.backbone_layers, shape.experts, shape.k);
            // Consecutive Fast-path Layers (256 slots) 2..4 and 6..7 between partial host layers (224 slots): both
            // transitions (host->fast at 2 and 6, fast->host at 5), consecutive AB_L (3, 4, 7), and nonzero Cold
            // picks on the partial layers.
            std::vector<std::vector<int>> hot(static_cast<std::size_t>(shape.backbone_layers));
            for (int l = 0; l < shape.backbone_layers; ++l) {
                const bool fast = l >= 2 && l <= 4 || l == 6 || l == 7;
                const int slots = fast ? shape.experts : 224;
                hot[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(slots));
                for (int e = 0; e < slots; ++e) {
                    hot[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)] = e;
                }
            }
            mo.moe.forced = moe::forced_placement(shape, hot);
        } else {  // ud: default placement (or uniform when the model dir has no shipped profile), kit Host Cache
            // Pin the dynamic placement and Host Cache state so two sequential opens repeat bitwise: reproducible
            // selects StaticPolicy, a blocking initial load, and freezes the tiers (the small Host Cache has no
            // asynchronous fill). The default card placement stays all-partial at 8K.
            mo.host = moe::KitHost::small;
            mo.moe.reproducible = true;
            const std::filesystem::path shipped = model.shard_paths()[0].parent_path() / "usage-profile.shipped";
            if (!std::filesystem::is_regular_file(shipped)) {
                mo.placement.profile.shipped = moe::write_uniform_profile(
                    raw->tmp->path("fast-path-ud.profile"), shape.backbone_layers, shape.experts, shape.k);
            }
        }
        mo.moe.fast_path = spec.fast_path;
        mo.moe.drafter = raw->drafter_gguf.get();
        if (spec.fused_experts.has_value()) {
            mo.moe.fused_experts = *spec.fused_experts;
        }
        if (spec.cache_reserve_mib.has_value()) {
            mo.cache.reserve_mib = *spec.cache_reserve_mib;
        }
        mo.learn_profile = true;
        raw->kit = moe::kit_or_skip(model, shape, mo);
        return raw->kit->step();
    };
    fs->full = std::make_unique<t::FullStack>(fo);
    if (fs->kit == nullptr) {
        throw std::logic_error("fast-path test: the MoE hook factory was not called");
    }
    fs->kit->step().load_initial_experts(true);
    const ttiom::dense::TraceStats& stats = fs->full->traces();
    if (spec.fast_path) {
        stats.print(std::cout);
        std::cout << (spec.kind == PlacementKind::mixed ? "mixed"
                      : spec.kind == PlacementKind::ud  ? "ud"
                                                        : "all-hot")
                  << " captures: " << stats.bytes.size() << " segments, total " << stats.total_bytes << " B, region "
                  << stats.region_bytes << " B\n";
        if (spec.kind == PlacementKind::mixed) {
            CHECK(stats.bytes.size() == 85);
        } else if (spec.kind == PlacementKind::all_hot && spec.sessions == 1 && spec.verify_rows == 0) {
            // Spec 3 (Drafter with drafter_fill) adds D_A, D_Bv1, D_H and D_F to the 124 backbone/fallback captures.
            const std::size_t drafter_segments = spec.drafter ? (spec.drafter_fill ? 4U : 3U) : 0U;
            CHECK(stats.bytes.size() == 124 + drafter_segments);
        }
        // AC6: 1.5x allocated is at most 90 MiB at spec 0 and 150 MiB at spec 3 (within the 256 MiB region).
        if (spec.kind == PlacementKind::all_hot && spec.sessions == 1 && spec.verify_rows == 0) {
            const double budget_mib = spec.drafter ? 150.0 : 90.0;
            CHECK(static_cast<double>(stats.total_bytes) * 1.5 <= budget_mib * 1024.0 * 1024.0);
        }
    }
    CHECK(3 * stats.total_bytes <= 2 * stats.region_bytes);
    return fs;
}

std::uint64_t fnv1a(const void* data, std::size_t bytes) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t h = 1469598103934665603ULL;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::int32_t argmax_logits(std::span<const float> logits) {
    REQUIRE(!logits.empty());
    std::size_t best = 0;
    for (std::size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return static_cast<std::int32_t>(best);
}

std::uint64_t hash_logits(std::span<const float> logits, std::int32_t top1) {
    std::uint64_t h = fnv1a(logits.data(), logits.size() * sizeof(float));
    const std::uint32_t tb = static_cast<std::uint32_t>(top1);
    const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(&tb);
    for (int i = 0; i < 4; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void prefill_chunks(t::FullStack& fs, const std::vector<std::int32_t>& prompt, int chunk_tokens) {
    for (std::size_t off = 0; off < prompt.size(); off += static_cast<std::size_t>(chunk_tokens)) {
        const std::size_t n = std::min(static_cast<std::size_t>(chunk_tokens), prompt.size() - off);
        fs.stack().run(Step{
            .mode = Mode::Prefill,
            .tokens = std::span(prompt).subspan(off, n),
            .start_pos = static_cast<std::int64_t>(off),
            .logits = Logits::None});
    }
}

struct DecodeRecord {
    std::vector<std::int32_t> fed;
    std::vector<std::int32_t> sampled;
    std::vector<std::uint64_t> hashes;
    ttiom::MoeCounters total{};
    ttiom::MoeCounters session{};
    std::vector<std::vector<std::uint64_t>> profile;  // per layer, experts()
};

void check_counters_equal(const ttiom::MoeCounters& got, const ttiom::MoeCounters& want, bool compare_stall) {
    CHECK(got.routed_picks == want.routed_picks);
    CHECK(got.hot_picks == want.hot_picks);
    CHECK(got.host_picks == want.host_picks);
    CHECK(got.offline_picks == want.offline_picks);
    CHECK(got.skipped_picks == want.skipped_picks);
    CHECK(got.substituted_picks == want.substituted_picks);
    if (compare_stall) {
        CHECK(got.stall_ms == want.stall_ms);
    }
}

// Reference or fast decode run over `steps` steps; the first `greedy` steps are generated greedily and feed the next
// step's token, the remaining steps are fed `t::token(2, i)` (or `fed` when given by the reference run).
DecodeRecord run_decode(
    const StackSpec& spec,
    const std::vector<std::int32_t>& prompt,
    int steps,
    int greedy,
    const DecodeRecord* feed = nullptr) {
    auto fs = open_stack(spec);
    prefill_chunks(*fs->full, prompt, spec.chunk_tokens);
    fs->kit->step().end_prompt(0);
    auto& stack = fs->full->stack();
    DecodeRecord rec;
    rec.fed.resize(static_cast<std::size_t>(steps));
    rec.sampled.resize(static_cast<std::size_t>(steps));
    rec.hashes.resize(static_cast<std::size_t>(steps));
    const std::int64_t base_pos = static_cast<std::int64_t>(prompt.size());
    const std::int32_t start = t::token(2, 0);
    for (int i = 0; i < steps; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        std::int32_t tok;
        if (feed != nullptr) {
            tok = (*feed).fed[ui];
        } else if (i == 0) {
            tok = start;
        } else if (i < greedy) {
            tok = rec.sampled[ui - 1];
        } else {
            tok = t::token(2, i);
        }
        rec.fed[ui] = tok;
        const std::array<std::int32_t, 1> tokens{tok};
        const bool last_none = spec.head_none_last && i == steps - 1;
        ttiom::perf::Breakdown greedy_bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
        if (last_none && spec.fast_path && !spec.verify && spec.kind == PlacementKind::all_hot) {
            ttiom::dense::testing::set_breakdown(stack, &greedy_bd);
        }
        stack.run(Step{
            .mode = Mode::Decode,
            .tokens = tokens,
            .start_pos = base_pos + i,
            .logits = last_none ? Logits::None : Logits::Last});
        if (spec.fast_path && !spec.verify && spec.kind == PlacementKind::all_hot) {
            CHECK(ttiom::dense::testing::demb_enabled(stack));
            CHECK(
                ttiom::dense::testing::last_step_sequence(stack) ==
                (last_none ? std::vector<std::string>{"engram.upload(1)", "U"}
                           : std::vector<std::string>{"engram.upload(1)", "Uv1"}));
            if (i == 0 || i == steps - 1) {
                std::vector<std::uint32_t> want_pos(32, 0U);
                want_pos[0] = static_cast<std::uint32_t>(base_pos + i);
                CHECK(ttiom::dense::testing::read_device_positions(stack) == want_pos);
            }
        }
        if (last_none) {
            if (spec.fast_path && !spec.verify && spec.kind == PlacementKind::all_hot) {
                (void)stack.sample(ttiom::dense::Sampling{.temperature = 0.0F}, i);
                const ttiom::perf::Totals tot = greedy_bd.totals();
                CHECK(tot.class_writes[static_cast<std::size_t>(ttiom::perf::Write::e0)] == 0U);
                CHECK(tot.class_writes[static_cast<std::size_t>(ttiom::perf::Write::l2)] == 0U);
                CHECK(tot.replays == 1U);
                CHECK(tot.readbacks == 1U);  // 1 blocking token readback, 0 staging readbacks
                ttiom::dense::testing::set_breakdown(stack, nullptr);
            }
            continue;
        }
        const std::span<const float> logits = stack.logits();
        REQUIRE(logits.size() == static_cast<std::size_t>(kVocab));
        const std::int32_t top1 = argmax_logits(logits);
        rec.hashes[ui] = hash_logits(logits, top1);
        rec.sampled[ui] = stack.sample(ttiom::dense::Sampling{.temperature = 0.0F}, i);
    }
    if (spec.verify) {
        CHECK(
            ttiom::dense::testing::fast_path_verified_layers(stack) ==
            static_cast<std::uint64_t>(steps) * static_cast<std::uint64_t>(kLayers));
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            CHECK(fs->kit->step().fast_layer(l));
            CHECK(fs->kit->step().is_fast_path(l));
        }
    } else {
        CHECK(ttiom::dense::testing::fast_path_verified_layers(stack) == 0U);
    }
    rec.total = fs->kit->step().counters();
    rec.session = fs->kit->step().counters(0);
    for (int l = 0; l < kLayers; ++l) {
        const std::span<const std::uint64_t> c = fs->kit->profile().counts(static_cast<std::uint16_t>(l));
        rec.profile.emplace_back(c.begin(), c.end());
    }
    return rec;
}

std::vector<std::int32_t> prompt_tokens(int stream, int count) {
    std::vector<std::int32_t> p(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        p[static_cast<std::size_t>(i)] = t::token(stream, i);
    }
    return p;
}

}  // namespace

TEST_CASE("qwen4_fast_path_8k") {
    const std::vector<std::int32_t> prompt = prompt_tokens(1, kPrompt8k);
    const StackSpec ref_spec{.context_length = 131'072, .chunk_tokens = kChunk, .fast_path = false, .verify = false};
    const DecodeRecord ref = run_decode(ref_spec, prompt, kDecodeSteps, kGreedyTokens);
    const StackSpec fast_spec{.context_length = 131'072, .chunk_tokens = kChunk, .fast_path = true, .verify = true};
    const DecodeRecord got = run_decode(fast_spec, prompt, kDecodeSteps, kGreedyTokens, &ref);
    for (int i = 0; i < kDecodeSteps; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        CAPTURE(i);
        CHECK(got.hashes[ui] == ref.hashes[ui]);
        if (i < kGreedyTokens) {
            CHECK(got.sampled[ui] == ref.sampled[ui]);
        }
    }
    // 1,000-token accounting parity: every MoeCounters field (all-Hot: stall_ms 0) and all 40 x 256 profile counts.
    check_counters_equal(got.total, ref.total, /*compare_stall=*/true);
    check_counters_equal(got.session, ref.session, /*compare_stall=*/true);
    CHECK(got.total.stall_ms == 0.0);
    REQUIRE(got.profile.size() == static_cast<std::size_t>(kLayers));
    REQUIRE(ref.profile.size() == static_cast<std::size_t>(kLayers));
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        REQUIRE(got.profile[static_cast<std::size_t>(l)].size() == static_cast<std::size_t>(kExperts));
        CHECK(got.profile[static_cast<std::size_t>(l)] == ref.profile[static_cast<std::size_t>(l)]);
    }
    // Non-verify unified decode: 256 greedy tokens bitwise, single Uv1 trace, L1 handoff.
    const StackSpec unver_spec{
        .context_length = 131'072, .chunk_tokens = kChunk, .fast_path = true, .verify = false, .head_none_last = true};
    const DecodeRecord unver = run_decode(unver_spec, prompt, kGreedyTokens + 1, kGreedyTokens, &ref);
    for (int i = 0; i < kGreedyTokens; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        CAPTURE(i);
        CHECK(unver.hashes[ui] == ref.hashes[ui]);
        CHECK(unver.sampled[ui] == ref.sampled[ui]);
    }
}

TEST_CASE("qwen4_fast_path_256k") {
    const std::vector<std::int32_t> prompt = prompt_tokens(1, kPrompt256k);
    const StackSpec ref_spec{.context_length = 262'144, .chunk_tokens = kChunk, .fast_path = false, .verify = false};
    const DecodeRecord ref = run_decode(ref_spec, prompt, kDecodeSteps, kGreedyTokens);
    const StackSpec fast_spec{.context_length = 262'144, .chunk_tokens = kChunk, .fast_path = true, .verify = true};
    const DecodeRecord got = run_decode(fast_spec, prompt, kDecodeSteps, kGreedyTokens, &ref);
    for (int i = 0; i < kDecodeSteps; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        CAPTURE(i);
        CHECK(got.hashes[ui] == ref.hashes[ui]);
        if (i < kGreedyTokens) {
            CHECK(got.sampled[ui] == ref.sampled[ui]);
        }
    }
    // Non-verify unified decode: 256 greedy tokens bitwise at 256K, single Uv1 trace.
    const StackSpec unver_spec{
        .context_length = 262'144, .chunk_tokens = kChunk, .fast_path = true, .verify = false, .head_none_last = true};
    const DecodeRecord unver = run_decode(unver_spec, prompt, kGreedyTokens + 1, kGreedyTokens, &ref);
    for (int i = 0; i < kGreedyTokens; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        CAPTURE(i);
        CHECK(unver.hashes[ui] == ref.hashes[ui]);
        CHECK(unver.sampled[ui] == ref.sampled[ui]);
    }
}

TEST_CASE("qwen4_fast_path_mixed") {
    const StackSpec ref_spec{
        .kind = PlacementKind::mixed,
        .context_length = 8'192,
        .chunk_tokens = kChunk,
        .fast_path = false,
        .verify = false};
    const StackSpec fast_spec{
        .kind = PlacementKind::mixed,
        .context_length = 8'192,
        .chunk_tokens = kChunk,
        .fast_path = true,
        .verify = true};

    struct Run {
        std::vector<std::vector<float>> logits;
        ttiom::MoeCounters total{};
        ttiom::MoeCounters session{};
        std::vector<std::vector<std::uint64_t>> profile;
    };
    const auto run_sequence = [&](const StackSpec& spec, bool fast) {
        auto fs = open_stack(spec);
        auto& stack = fs->full->stack();
        Run out;
        const auto snap = [&] {
            const std::span<const float> l = stack.logits();
            out.logits.emplace_back(l.begin(), l.end());
        };
        std::vector<std::int32_t> pre = prompt_tokens(5, 16);
        stack.run(Step{.mode = Mode::Prefill, .tokens = pre, .start_pos = 0, .logits = Logits::Last});
        snap();
        std::vector<std::int32_t> score = prompt_tokens(6, 4);
        stack.run(Step{.mode = Mode::Score, .tokens = score, .start_pos = 16, .logits = Logits::All});
        snap();
        for (int i = 0; i < 8; ++i) {
            const std::array<std::int32_t, 1> tok{t::token(7, i)};
            stack.run(Step{.mode = Mode::Decode, .tokens = tok, .start_pos = 20 + i, .logits = Logits::Last});
            snap();
            if (fast) {
                int fast_layers = 0;
                for (int l = 0; l < kLayers; ++l) {
                    CAPTURE(l);
                    const bool is_fast = fs->kit->step().fast_layer(l);
                    const bool want = (l >= 2 && l <= 4) || l == 6 || l == 7;
                    CHECK(is_fast == want);
                    fast_layers += is_fast ? 1 : 0;
                }
                CHECK(fast_layers == 5);
                if (spec.verify) {
                    CHECK(
                        ttiom::dense::testing::fast_path_verified_layers(stack) ==
                        static_cast<std::uint64_t>(5 * (i + 1)));
                } else {
                    const auto& seq = ttiom::dense::testing::last_step_sequence(stack);
                    const auto pos = [&](const std::string& name) { return std::find(seq.begin(), seq.end(), name); };
                    CHECK(pos("AB_3") != seq.end());
                    CHECK(pos("AB_4") != seq.end());
                    CHECK(pos("AB_7") != seq.end());
                    CHECK(pos("AB_2") == seq.end());
                    CHECK(pos("AB_6") == seq.end());
                    CHECK(pos("U") == seq.end());
                    CHECK(pos("A_2") < pos("B_2v1"));
                    CHECK(pos("B_2v1") < pos("AB_3"));
                    CHECK(pos("AB_4") < pos("A_5"));
                    CHECK(pos("A_6") < pos("B_6v1"));
                    CHECK(pos("B_6v1") < pos("AB_7"));
                    CHECK(ttiom::dense::testing::has_trace(
                        stack, {.kind = ttiom::dense::SegmentId::Kind::AB, .layer = 3, .variant = 1}));
                    CHECK_FALSE(ttiom::dense::testing::has_trace(
                        stack, {.kind = ttiom::dense::SegmentId::Kind::AB, .layer = 2, .variant = 1}));
                    CHECK_FALSE(ttiom::dense::testing::has_trace(
                        stack, {.kind = ttiom::dense::SegmentId::Kind::U, .layer = kLayers}));
                }
            }
        }
        out.total = fs->kit->step().counters();
        out.session = fs->kit->step().counters(0);
        for (int l = 0; l < kLayers; ++l) {
            const std::span<const std::uint64_t> c = fs->kit->profile().counts(static_cast<std::uint16_t>(l));
            out.profile.emplace_back(c.begin(), c.end());
        }
        return out;
    };
    const Run ref = run_sequence(ref_spec, false);
    const Run got = run_sequence(fast_spec, true);
    REQUIRE(got.logits.size() == ref.logits.size());
    for (std::size_t i = 0; i < ref.logits.size(); ++i) {
        CAPTURE(i);
        REQUIRE(got.logits[i].size() == ref.logits[i].size());
        CHECK(std::memcmp(got.logits[i].data(), ref.logits[i].data(), ref.logits[i].size() * sizeof(float)) == 0);
    }
    // Mixed-residency accounting parity: counts and profile counts (stall_ms is wall time, skipped).
    check_counters_equal(got.total, ref.total, /*compare_stall=*/false);
    check_counters_equal(got.session, ref.session, /*compare_stall=*/false);
    REQUIRE(got.profile.size() == static_cast<std::size_t>(kLayers));
    REQUIRE(ref.profile.size() == static_cast<std::size_t>(kLayers));
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        REQUIRE(got.profile[static_cast<std::size_t>(l)].size() == static_cast<std::size_t>(kExperts));
        CHECK(got.profile[static_cast<std::size_t>(l)] == ref.profile[static_cast<std::size_t>(l)]);
    }
    // Non-verify fused transitions with nonzero Cold picks, both handoff modes (fused_experts true/false): AB_L and
    // A_L selections, no stale Cold reuse, logits bitwise against host routing.
    for (const bool fused : {true, false}) {
        CAPTURE(fused);
        const StackSpec host_spec{
            .kind = PlacementKind::mixed,
            .context_length = 8'192,
            .chunk_tokens = kChunk,
            .fast_path = false,
            .verify = false,
            .fused_experts = fused};
        const StackSpec trace_spec{
            .kind = PlacementKind::mixed,
            .context_length = 8'192,
            .chunk_tokens = kChunk,
            .fast_path = true,
            .verify = false,
            .fused_experts = fused};
        const Run host = run_sequence(host_spec, false);
        const Run fused_run = run_sequence(trace_spec, true);
        REQUIRE(fused_run.logits.size() == host.logits.size());
        for (std::size_t i = 0; i < host.logits.size(); ++i) {
            CAPTURE(i);
            REQUIRE(fused_run.logits[i].size() == host.logits[i].size());
            CHECK(
                std::memcmp(fused_run.logits[i].data(), host.logits[i].data(), host.logits[i].size() * sizeof(float)) ==
                0);
        }
        CHECK(fused_run.total.host_picks + fused_run.total.offline_picks > 0);
        check_counters_equal(fused_run.total, host.total, /*compare_stall=*/false);
        check_counters_equal(fused_run.session, host.session, /*compare_stall=*/false);
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            CHECK(fused_run.profile[static_cast<std::size_t>(l)] == host.profile[static_cast<std::size_t>(l)]);
        }
    }
}

TEST_CASE("qwen4_fast_path_drafter") {
    // Plan step 5 / AC6: spec 3 (Drafter with drafter_fill) + moe.fast_path=true captures the full inventory:
    // 124 backbone/fallback segments + Drafter D_A, D_Bv1, D_H, D_F = 128, with 1.5x allocated <= 150 MiB within the
    // 256 MiB region. open_stack prints the inventory and asserts the count and both bounds.
    const StackSpec spec{.fast_path = true, .drafter = true, .drafter_fill = true};
    auto fs = open_stack(spec);
    const ttiom::dense::TraceStats& stats = fs->full->traces();
    CHECK(stats.region_bytes == (std::size_t{256} << 20));
    CHECK(stats.bytes.size() == 128);
    std::size_t ab = 0, unified = 0, drafter = 0;
    for (const auto& [id, bytes] : stats.bytes) {
        CHECK(bytes > 0);
        switch (id.kind) {
            case ttiom::dense::SegmentId::Kind::AB: ++ab; break;
            case ttiom::dense::SegmentId::Kind::U: ++unified; break;
            case ttiom::dense::SegmentId::Kind::D_A:
            case ttiom::dense::SegmentId::Kind::D_B:
            case ttiom::dense::SegmentId::Kind::D_H:
            case ttiom::dense::SegmentId::Kind::D_F: ++drafter; break;
            default: break;
        }
    }
    CHECK(ab == 40);
    CHECK(unified == 2);
    CHECK(drafter == 4);
    CHECK(3 * stats.total_bytes <= 2 * stats.region_bytes);
}

TEST_CASE("qwen4_fast_path_ud") {
    const std::filesystem::path dir = ttiom::test::require_path("TTIOM_QWEN4_UNSLOTH_DIR");
    const std::filesystem::path ud = dir / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    REQUIRE_MESSAGE(std::filesystem::is_regular_file(ud), "missing Unsloth UD-Q4_K_XL shard " << ud.string());

    const std::vector<std::int32_t> prompt = prompt_tokens(11, 128);
    const StackSpec ref_spec{
        .model_path = ud,
        .kind = PlacementKind::ud,
        .context_length = 8'192,
        .chunk_tokens = kChunk,
        .fast_path = false,
        .verify = false};
    const StackSpec fast_spec{
        .model_path = ud,
        .kind = PlacementKind::ud,
        .context_length = 8'192,
        .chunk_tokens = kChunk,
        .fast_path = true,
        .verify = false};

    std::vector<std::int32_t> fed;
    std::vector<std::uint64_t> ref_hashes;
    std::vector<std::int32_t> ref_sampled;
    {
        auto fs = open_stack(ref_spec);
        prefill_chunks(*fs->full, prompt, ref_spec.chunk_tokens);
        fs->kit->step().end_prompt(0);
        auto& stack = fs->full->stack();
        fed.resize(64);
        ref_hashes.resize(64);
        ref_sampled.resize(64);
        for (int i = 0; i < 64; ++i) {
            const std::int32_t tok = i == 0 ? t::token(12, 0) : ref_sampled[static_cast<std::size_t>(i - 1)];
            fed[static_cast<std::size_t>(i)] = tok;
            const std::array<std::int32_t, 1> tk{tok};
            stack.run(Step{
                .mode = Mode::Decode,
                .tokens = tk,
                .start_pos = static_cast<std::int64_t>(prompt.size()) + i,
                .logits = Logits::Last});
            const std::span<const float> logits = stack.logits();
            REQUIRE(logits.size() == static_cast<std::size_t>(kVocab));
            const std::int32_t top1 = argmax_logits(logits);
            ref_hashes[static_cast<std::size_t>(i)] = hash_logits(logits, top1);
            ref_sampled[static_cast<std::size_t>(i)] = stack.sample(ttiom::dense::Sampling{.temperature = 0.0F}, i);
        }
    }
    {
        auto fs = open_stack(fast_spec);
        prefill_chunks(*fs->full, prompt, fast_spec.chunk_tokens);
        fs->kit->step().end_prompt(0);
        auto& stack = fs->full->stack();
        CHECK_FALSE(ttiom::dense::testing::demb_enabled(stack));
        CHECK_FALSE(ttiom::dense::testing::demb_fallback_reason(stack).empty());
        for (int i = 0; i < 64; ++i) {
            const std::array<std::int32_t, 1> tk{fed[static_cast<std::size_t>(i)]};
            stack.run(Step{
                .mode = Mode::Decode,
                .tokens = tk,
                .start_pos = static_cast<std::int64_t>(prompt.size()) + i,
                .logits = Logits::Last});
            const std::span<const float> logits = stack.logits();
            REQUIRE(logits.size() == static_cast<std::size_t>(kVocab));
            const std::int32_t top1 = argmax_logits(logits);
            CAPTURE(i);
            CHECK(hash_logits(logits, top1) == ref_hashes[static_cast<std::size_t>(i)]);
            CHECK(
                stack.sample(ttiom::dense::Sampling{.temperature = 0.0F}, i) ==
                ref_sampled[static_cast<std::size_t>(i)]);
            for (int l = 0; l < kLayers; ++l) {
                CAPTURE(l);
                CHECK_FALSE(fs->kit->step().fast_layer(l));
                CHECK_FALSE(fs->kit->step().fast_path_bindings(l).has_value());
            }
            CHECK(ttiom::dense::testing::fast_path_verified_layers(stack) == 0U);
        }
    }
}

TEST_CASE("qwen4_fast_path_demb_dpos") {
    // 1. Constrained DRAM reserve triggers DEMB host fallback with 0 displaced Expert Cache slots, while Q4_DPOS stays
    //    active on U.
    {
        const StackSpec spec{
            .context_length = 8'192,
            .chunk_tokens = kChunk,
            .fast_path = true,
            .verify = false,
            .cache_reserve_mib = 9'000};
        auto fs = open_stack(spec);
        auto& stack = fs->full->stack();
        const auto cap = fs->kit->step().expert_cache_capacity();
        REQUIRE(cap.has_value());
        CHECK(cap->all_backbone_resident);  // 0 displaced Expert Cache slots
        CHECK_FALSE(ttiom::dense::testing::demb_enabled(stack));
        CHECK_FALSE(ttiom::dense::testing::demb_fallback_reason(stack).empty());
        const std::vector<std::int32_t> prompt = prompt_tokens(3, 16);
        stack.run(Step{.mode = Mode::Prefill, .tokens = prompt, .start_pos = 0, .logits = Logits::None});
        fs->kit->step().end_prompt(0);
        const std::array<std::int32_t, 1> tok{t::token(4, 0)};
        stack.run(Step{.mode = Mode::Decode, .tokens = tok, .start_pos = 16, .logits = Logits::None});
        CHECK(ttiom::dense::testing::last_step_sequence(stack) == std::vector<std::string>{"engram.upload(1)", "U"});
        std::vector<std::uint32_t> want_pos(32, 0U);
        want_pos[0] = 16U;
        CHECK(ttiom::dense::testing::read_device_positions(stack) == want_pos);
    }

    // 2. Full-model Q4_DPOS + DEMB lifecycle parity (fast_path=true vs false): consecutive decode, Session switches,
    //    Prompt Cache Restore Point, Verify Window rollback, reset, and repeated seed.
    struct LifecycleRun {
        std::vector<std::uint64_t> hashes;
        std::vector<std::vector<std::uint32_t>> positions;
    };
    const auto run_lifecycle = [](bool fast_path) {
        const StackSpec spec{
            .context_length = 8'192,
            .chunk_tokens = kChunk,
            .sessions = 2,
            .verify_rows = 4,
            .fast_path = fast_path,
            .verify = false};
        auto fs = open_stack(spec);
        auto& stack = fs->full->stack();
        if (fast_path) {
            CHECK(ttiom::dense::testing::demb_enabled(stack));
        }
        LifecycleRun out;
        const auto record = [&] {
            const std::span<const float> l = stack.logits();
            REQUIRE(l.size() >= static_cast<std::size_t>(kVocab));
            const std::span<const float> last = l.last(static_cast<std::size_t>(kVocab));
            out.hashes.push_back(hash_logits(last, argmax_logits(last)));
            out.positions.push_back(ttiom::dense::testing::read_device_positions(stack));
        };
        const auto decode_one = [&](int session, std::int64_t pos, std::int32_t tok) {
            const std::array<std::int32_t, 1> toks{tok};
            const std::array<std::int32_t, 1> sess{session};
            const std::array<std::int64_t, 1> poss{pos};
            const std::array<Mode, 1> modes{Mode::Decode};
            stack.run(Step{
                .mode = Mode::Decode,
                .tokens = toks,
                .start_pos = pos,
                .logits = Logits::Last,
                .sessions = sess,
                .positions = poss,
                .modes = modes});
            record();
        };

        // Session 0 prefill 16 tokens + 2 consecutive decode steps (pos 16, 17).
        const std::vector<std::int32_t> p0 = prompt_tokens(5, 16);
        stack.run(Step{.mode = Mode::Prefill, .tokens = p0, .start_pos = 0, .logits = Logits::None});
        fs->kit->step().end_prompt(0);
        decode_one(0, 16, t::token(6, 0));
        decode_one(0, 17, t::token(6, 1));

        // Capture Prompt Cache Restore Point at R = 18.
        const ttiom::engine::KvPolicy policy =
            ttiom::engine::KvPolicy::device(fs->full->recipe().session_state().kv_io().format());
        std::vector<std::byte> point(policy.point_bytes(18));
        stack.read_point(0, 18, point, 0);

        // Switch to Session 1: prefill 8 tokens + 2 decode steps (pos 8, 9).
        const std::vector<std::int32_t> p1 = prompt_tokens(7, 8);
        const std::vector<std::int32_t> s1_8(8, 1);
        std::vector<std::int64_t> pos1_8(8);
        for (int i = 0; i < 8; ++i) {
            pos1_8[static_cast<std::size_t>(i)] = i;
        }
        const std::vector<Mode> m_pre8(8, Mode::Prefill);
        stack.run(Step{
            .mode = Mode::Prefill,
            .tokens = p1,
            .start_pos = 0,
            .logits = Logits::None,
            .sessions = s1_8,
            .positions = pos1_8,
            .modes = m_pre8});
        fs->kit->step().end_prompt(1);
        decode_one(1, 8, t::token(8, 0));
        decode_one(1, 9, t::token(8, 1));

        // Back to Session 0: Verify Window of 3 rows at pos 18, commit 1 row (rollback to 19), then decode at 19.
        const std::vector<std::int32_t> ver = prompt_tokens(9, 3);
        const std::vector<std::int32_t> s0_3(3, 0);
        const std::vector<std::int64_t> pos_ver{18, 19, 20};
        const std::vector<Mode> m_ver(3, Mode::Verify);
        stack.run(Step{
            .mode = Mode::Verify,
            .tokens = ver,
            .start_pos = 18,
            .logits = Logits::All,
            .sessions = s0_3,
            .positions = pos_ver,
            .modes = m_ver});
        record();
        stack.commit(0, 1);
        decode_one(0, 19, t::token(9, 3));

        // Prompt Cache restore Session 0 back to R = 18, seed Engram history tail [pos 16, pos 17], then decode 18, 19.
        stack.restore(0, 18, point, 0);
        const std::array<std::int32_t, 2> tail_18{t::token(6, 0), t::token(6, 1)};
        fs->full->engram().seed(0, 18, tail_18);
        decode_one(0, 18, t::token(9, 0));
        decode_one(0, 19, t::token(9, 4));

        // Reset Session 0 and decode at pos 0 twice via a second reset (repeated seed 0).
        stack.reset(0);
        fs->kit->step().reset(0);
        decode_one(0, 0, t::token(10, 0));
        stack.reset(0);
        fs->kit->step().reset(0);
        decode_one(0, 0, t::token(10, 0));
        return out;
    };

    const LifecycleRun ref = run_lifecycle(false);
    const LifecycleRun fast = run_lifecycle(true);
    REQUIRE(fast.hashes.size() == ref.hashes.size());
    REQUIRE(fast.positions.size() == ref.positions.size());
    for (std::size_t i = 0; i < ref.hashes.size(); ++i) {
        CAPTURE(i);
        CHECK(fast.hashes[i] == ref.hashes[i]);
        CHECK(fast.positions[i] == ref.positions[i]);
    }
}

TEST_CASE("qwen4_fast_path_multi_row") {
    // 1. --spec 3 Verify Windows (4 rows, G=32, AB_Lv3) + >16-row host step -> <=16-row Fast-path stale-row transition:
    //    bitwise identical logits and exact kept-row MoeCounters & UsageProfile parity with moe.fast_path=false
    //    (moe.fused_experts=false, qwen4.router.fused=false).
    struct VerifyRun {
        std::vector<std::uint64_t> hashes;
        ttiom::MoeCounters total{};
        ttiom::MoeCounters s0{};
        std::vector<std::uint64_t> profile_counts;
        std::uint64_t fast_layers_min = 0;
        std::uint64_t verify_readbacks = 0;
        std::uint64_t verify_l2_writes = 0;
    };
    const auto run_verify = [](bool fast_path) {
        const StackSpec spec{
            .context_length = 8'192,
            .chunk_tokens = kChunk,
            .sessions = 1,
            .verify_rows = 4,
            .fast_path = fast_path,
            .verify = false,
            .fused_experts = false,
            .router_fused = false};
        auto fs = open_stack(spec);
        auto& stack = fs->full->stack();
        ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
        ttiom::dense::testing::set_breakdown(stack, &bd);
        VerifyRun out;

        // Prefill 20 tokens (> 16 rows, host path) so group_weights rows [0, 20) are populated before Fast-path.
        const std::vector<std::int32_t> prompt = prompt_tokens(11, 20);
        stack.run(Step{.mode = Mode::Prefill, .tokens = prompt, .start_pos = 0, .logits = Logits::None});
        fs->kit->step().end_prompt(0);
        if (fast_path) {
            for (int l = 0; l < kLayers; ++l) {
                CHECK_FALSE(fs->kit->step().fast_layer(l));  // 20-row Prefill took host path
            }
        }

        // Run 3 Verify Windows of 4 rows with partial acceptance (kept_rows = 2, 1, 3 < 4), checking >16 -> <=16
        // stale-row transition on the very first Verify Window.
        const std::array<int, 3> kept_plan{2, 1, 3};
        std::int64_t pos = 20;
        for (int step_i = 0; step_i < 3; ++step_i) {
            const std::vector<std::int32_t> ver = prompt_tokens(20 + step_i, 4);
            const std::array<std::int32_t, 4> s0_4{0, 0, 0, 0};
            const std::array<std::int64_t, 4> p4{pos, pos + 1, pos + 2, pos + 3};
            const std::array<Mode, 4> m4{Mode::Verify, Mode::Verify, Mode::Verify, Mode::Verify};
            const auto before = bd.totals();
            stack.run(Step{
                .mode = Mode::Verify,
                .tokens = ver,
                .start_pos = pos,
                .logits = Logits::All,
                .sessions = s0_4,
                .positions = p4,
                .modes = m4});
            const auto delta = bd.totals() - before;
            if (fast_path) {
                int fast_cnt = 0;
                for (int l = 0; l < kLayers; ++l) {
                    fast_cnt += fs->kit->step().fast_layer(l) ? 1 : 0;
                }
                CHECK(fast_cnt == kLayers);
                CHECK(delta.readbacks == 0);
                CHECK(delta.class_writes[static_cast<std::size_t>(ttiom::perf::Write::l2)] == 0);
                const auto& seq = ttiom::dense::testing::last_step_sequence(stack);
                REQUIRE(!seq.empty());
                CHECK(seq.back() == "Uv5");
                CHECK(delta.replays == 1U);
            }
            const std::span<const float> logits = stack.logits();
            REQUIRE(logits.size() == static_cast<std::size_t>(4) * static_cast<std::size_t>(kVocab));
            for (int r = 0; r < 4; ++r) {
                const auto row_l = logits.subspan(
                    static_cast<std::size_t>(r) * static_cast<std::size_t>(kVocab), static_cast<std::size_t>(kVocab));
                out.hashes.push_back(hash_logits(row_l, argmax_logits(row_l)));
            }
            stack.commit(0, kept_plan[static_cast<std::size_t>(step_i)]);
            pos += kept_plan[static_cast<std::size_t>(step_i)];
        }
        fs->kit->step().drain_pending();
        out.total = fs->kit->step().counters();
        out.s0 = fs->kit->step().counters(0);
        for (int l = 0; l < kLayers; ++l) {
            const auto c = fs->kit->profile().counts(static_cast<std::uint16_t>(l));
            out.profile_counts.insert(out.profile_counts.end(), c.begin(), c.end());
        }
        ttiom::dense::testing::set_breakdown(stack, nullptr);
        return out;
    };

    const VerifyRun ver_ref = run_verify(false);
    const VerifyRun ver_fast = run_verify(true);
    CHECK(ver_fast.hashes == ver_ref.hashes);
    CHECK(ver_fast.total.routed_picks == ver_ref.total.routed_picks);
    CHECK(ver_fast.total.hot_picks == ver_ref.total.hot_picks);
    CHECK(ver_fast.s0.routed_picks == ver_ref.s0.routed_picks);
    CHECK(ver_fast.s0.hot_picks == ver_ref.s0.hot_picks);
    CHECK(ver_fast.profile_counts == ver_ref.profile_counts);

    // 2. 2-Session (G=16, AB_Lv2) and 4-Session (G=32, AB_Lv3) decode: bitwise identical logits, 0 readbacks, 0 L2
    //    writes, fast_layers == 40, and exact per-Session counters & UsageProfile parity vs moe.fast_path=false.
    struct BatchRun {
        std::vector<std::uint64_t> hashes;
        ttiom::MoeCounters total{};
        std::array<ttiom::MoeCounters, 4> per_sess{};
        std::vector<std::uint64_t> profile_counts;
    };
    const auto run_batch = [](bool fast_path) {
        const StackSpec spec{
            .context_length = 8'192,
            .chunk_tokens = kChunk,
            .sessions = 4,
            .verify_rows = 0,
            .fast_path = fast_path,
            .verify = false,
            .fused_experts = false,
            .router_fused = false};
        auto fs = open_stack(spec);
        auto& stack = fs->full->stack();
        ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
        ttiom::dense::testing::set_breakdown(stack, &bd);
        BatchRun out;

        // Prefill 4 sessions (8 tokens each).
        for (int s = 0; s < 4; ++s) {
            const std::vector<std::int32_t> p = prompt_tokens(30 + s, 8);
            const std::vector<std::int32_t> ss(8, s);
            std::vector<std::int64_t> pp(8);
            for (int i = 0; i < 8; ++i) {
                pp[static_cast<std::size_t>(i)] = i;
            }
            const std::vector<Mode> mm(8, Mode::Prefill);
            stack.run(Step{
                .mode = Mode::Prefill,
                .tokens = p,
                .start_pos = 0,
                .logits = Logits::None,
                .sessions = ss,
                .positions = pp,
                .modes = mm});
            fs->kit->step().end_prompt(s);
        }

        // 2-Session decode (G=16, AB_Lv2).
        {
            const std::array<std::int32_t, 2> toks{t::token(40, 0), t::token(40, 1)};
            const std::array<std::int32_t, 2> ss{0, 1};
            const std::array<std::int64_t, 2> pp{8, 8};
            const std::array<Mode, 2> mm{Mode::Decode, Mode::Decode};
            const auto before = bd.totals();
            stack.run(Step{
                .mode = Mode::Decode,
                .tokens = toks,
                .start_pos = 8,
                .logits = Logits::All,
                .sessions = ss,
                .positions = pp,
                .modes = mm});
            const auto delta = bd.totals() - before;
            if (fast_path) {
                int fast_cnt = 0;
                for (int l = 0; l < kLayers; ++l) {
                    fast_cnt += fs->kit->step().fast_layer(l) ? 1 : 0;
                }
                CHECK(fast_cnt == kLayers);
                CHECK(delta.readbacks == 0);
                CHECK(delta.class_writes[static_cast<std::size_t>(ttiom::perf::Write::l2)] == 0);
                CHECK(ttiom::dense::testing::last_step_sequence(stack).back() == "Uv3");
                CHECK(delta.replays == 1U);
            }
            const std::span<const float> logits = stack.logits();
            for (int r = 0; r < 2; ++r) {
                const auto row_l = logits.subspan(
                    static_cast<std::size_t>(r) * static_cast<std::size_t>(kVocab), static_cast<std::size_t>(kVocab));
                out.hashes.push_back(hash_logits(row_l, argmax_logits(row_l)));
            }
        }

        // 4-Session decode (G=32, AB_Lv3) for 2 steps.
        for (int step_i = 0; step_i < 2; ++step_i) {
            const std::array<std::int32_t, 4> toks{
                t::token(50 + step_i, 0), t::token(50 + step_i, 1), t::token(50 + step_i, 2), t::token(50 + step_i, 3)};
            const std::array<std::int32_t, 4> ss{0, 1, 2, 3};
            const std::array<std::int64_t, 4> pp{9 + step_i, 9 + step_i, 8 + step_i, 8 + step_i};
            const std::array<Mode, 4> mm{Mode::Decode, Mode::Decode, Mode::Decode, Mode::Decode};
            const auto before = bd.totals();
            stack.run(Step{
                .mode = Mode::Decode,
                .tokens = toks,
                .start_pos = 9 + step_i,
                .logits = Logits::All,
                .sessions = ss,
                .positions = pp,
                .modes = mm});
            const auto delta = bd.totals() - before;
            if (fast_path) {
                int fast_cnt = 0;
                for (int l = 0; l < kLayers; ++l) {
                    fast_cnt += fs->kit->step().fast_layer(l) ? 1 : 0;
                }
                CHECK(fast_cnt == kLayers);
                CHECK(delta.readbacks == 0);
                CHECK(delta.class_writes[static_cast<std::size_t>(ttiom::perf::Write::l2)] == 0);
                CHECK(ttiom::dense::testing::last_step_sequence(stack).back() == "Uv5");
                CHECK(delta.replays == 1U);
            }
            const std::span<const float> logits = stack.logits();
            for (int r = 0; r < 4; ++r) {
                const auto row_l = logits.subspan(
                    static_cast<std::size_t>(r) * static_cast<std::size_t>(kVocab), static_cast<std::size_t>(kVocab));
                out.hashes.push_back(hash_logits(row_l, argmax_logits(row_l)));
            }
        }

        fs->kit->step().drain_pending();
        out.total = fs->kit->step().counters();
        for (int s = 0; s < 4; ++s) {
            out.per_sess[static_cast<std::size_t>(s)] = fs->kit->step().counters(s);
        }
        for (int l = 0; l < kLayers; ++l) {
            const auto c = fs->kit->profile().counts(static_cast<std::uint16_t>(l));
            out.profile_counts.insert(out.profile_counts.end(), c.begin(), c.end());
        }
        ttiom::dense::testing::set_breakdown(stack, nullptr);
        return out;
    };

    const BatchRun batch_ref = run_batch(false);
    const BatchRun batch_fast = run_batch(true);
    CHECK(batch_fast.hashes == batch_ref.hashes);
    CHECK(batch_fast.total.routed_picks == batch_ref.total.routed_picks);
    CHECK(batch_fast.total.hot_picks == batch_ref.total.hot_picks);
    for (int s = 0; s < 4; ++s) {
        CHECK(
            batch_fast.per_sess[static_cast<std::size_t>(s)].routed_picks ==
            batch_ref.per_sess[static_cast<std::size_t>(s)].routed_picks);
        CHECK(
            batch_fast.per_sess[static_cast<std::size_t>(s)].hot_picks ==
            batch_ref.per_sess[static_cast<std::size_t>(s)].hot_picks);
    }
    CHECK(batch_fast.profile_counts == batch_ref.profile_counts);
}

TEST_CASE("qwen4_fast_path_512k_spec3") {
    // AC6: context_length=524288 with BFP8_b KV and --spec 3 (verify_rows=4, Drafter + drafter_fill):
    // all captures fit <= 256 MiB, all 10,240 experts remain resident (resident_layers == 40, 0 Cold picks),
    // and 1-row Decode + 4-row Verify Window complete cleanly.
    const StackSpec spec{
        .context_length = 524'288,
        .chunk_tokens = kChunk,
        .sessions = 1,
        .verify_rows = 4,
        .fast_path = true,
        .verify = false,
        .router_fused = true,
        .shared_expert_layout = std::string("concurrent"),
        .kv_format = std::string("bfp8_b"),
        .drafter = true,
        .drafter_fill = true};
    auto fs = open_stack(spec);
    auto& stack = fs->full->stack();
    const auto& stats = fs->full->traces();
    CHECK(stats.region_bytes <= std::size_t{256} * 1024U * 1024U);
    CHECK(stats.total_bytes <= stats.region_bytes);
    const auto cap = fs->kit->step().expert_cache_capacity();
    REQUIRE(cap.has_value());
    CHECK(cap->all_backbone_resident);

    ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
    ttiom::dense::testing::set_breakdown(stack, &bd);
    const std::vector<std::int32_t> prompt = prompt_tokens(60, 16);
    stack.run(Step{.mode = Mode::Prefill, .tokens = prompt, .start_pos = 0, .logits = Logits::None});
    fs->kit->step().end_prompt(0);

    // 1-row Decode + 4-row Verify Window: 40 resident layers, 40 fast layers, 0 Cold picks.
    const std::array<std::int32_t, 1> tok1{t::token(61, 0)};
    stack.run(Step{.mode = Mode::Decode, .tokens = tok1, .start_pos = 16, .logits = Logits::None});
    const std::vector<std::int32_t> ver = prompt_tokens(62, 4);
    const std::array<std::int32_t, 4> s0_4{0, 0, 0, 0};
    const std::array<std::int64_t, 4> p4{17, 18, 19, 20};
    const std::array<Mode, 4> m4{Mode::Verify, Mode::Verify, Mode::Verify, Mode::Verify};
    const auto before = bd.totals();
    stack.run(Step{
        .mode = Mode::Verify,
        .tokens = ver,
        .start_pos = 17,
        .logits = Logits::All,
        .sessions = s0_4,
        .positions = p4,
        .modes = m4});
    const auto delta = bd.totals() - before;
    int fast_cnt = 0;
    for (int l = 0; l < kLayers; ++l) {
        fast_cnt += fs->kit->step().fast_layer(l) ? 1 : 0;
    }
    CHECK(fast_cnt == kLayers);
    CHECK(delta.readbacks == 0);
    stack.commit(0, 2);
    fs->kit->step().drain_pending();
    const ttiom::MoeCounters c = fs->kit->step().counters();
    CHECK(c.host_picks == 0);
    CHECK(c.offline_picks == 0);
    ttiom::dense::testing::set_breakdown(stack, nullptr);
}

TEST_CASE("qwen4_shared_expert_fused_vs_concurrent_bitwise") {
    const auto run_layout = [](const char* layout) {
        const StackSpec spec{
            .context_length = 8'192,
            .chunk_tokens = kChunk,
            .sessions = 1,
            .verify_rows = 0,
            .fast_path = true,
            .verify = false,
            .fused_experts = true,
            .router_fused = true,
            .shared_expert_layout = std::string(layout)};
        auto fs = open_stack(spec);
        auto& stack = fs->full->stack();
        const std::vector<std::int32_t> prompt = prompt_tokens(77, 16);
        stack.run(Step{.mode = Mode::Prefill, .tokens = prompt, .start_pos = 0, .logits = Logits::Last});
        fs->kit->step().end_prompt(0);
        std::vector<std::vector<float>> all_logits;
        std::vector<std::int32_t> tokens;
        const auto record = [&] {
            const std::span<const float> lg = stack.logits();
            all_logits.emplace_back(lg.begin(), lg.end());
            const std::int32_t tok = stack.sample(ttiom::dense::Sampling{.temperature = 0.0f}, 0);
            tokens.push_back(tok);
            return tok;
        };
        std::int32_t tok = record();
        for (int s = 0; s < 8; ++s) {
            const std::array<std::int32_t, 1> in{tok};
            stack.run(Step{.mode = Mode::Decode, .tokens = in, .start_pos = 16 + s, .logits = Logits::Last});
            tok = record();
        }
        return std::pair{std::move(all_logits), std::move(tokens)};
    };

    const auto [fused_logits, fused_tokens] = run_layout("fused");
    const auto [conc_logits, conc_tokens] = run_layout("concurrent");
    REQUIRE(fused_tokens == conc_tokens);
    REQUIRE(fused_logits.size() == conc_logits.size());
    float max_abs = 0.0f;
    for (std::size_t s = 0; s < fused_logits.size(); ++s) {
        REQUIRE(fused_logits[s].size() == conc_logits[s].size());
        for (std::size_t i = 0; i < fused_logits[s].size(); ++i) {
            max_abs = std::max(max_abs, std::abs(fused_logits[s][i] - conc_logits[s][i]));
        }
        // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact Layout 1 vs Layout 2b parity wanted
        CHECK(std::memcmp(fused_logits[s].data(), conc_logits[s].data(), fused_logits[s].size() * sizeof(float)) == 0);
    }
    MESSAGE("fused vs concurrent greedy logits max_abs=" << max_abs << " over " << fused_logits.size() << " steps");
    CHECK(max_abs == 0.0f);
}
