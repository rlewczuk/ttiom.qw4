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
#include "model/dense/recipe.hpp"
#include "model/model.hpp"
#include "moe_step_kit.hpp"
#include "temp_dir.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/loader/gguf_set.hpp"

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
    return kDefaultDrafterGguf;
}

struct StackSpec {
    std::optional<std::filesystem::path> model_path{};
    PlacementKind kind = PlacementKind::all_hot;
    std::int64_t context_length = 131'072;
    int chunk_tokens = kChunk;
    bool fast_path = false;
    bool verify = false;
    std::optional<bool> fused_experts{};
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
        .sessions = 1,
        .context_length = spec.context_length,
        .chunk_tokens = spec.chunk_tokens,
        .replay = true,
    };
    if (spec.model_path.has_value()) {
        fo.model_path = *spec.model_path;
    }
    fo.moe_fast_path = spec.fast_path;
    fo.moe_fast_path_verify = spec.verify;
    fo.moe_fused_experts = spec.fused_experts;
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
        } else if (spec.kind == PlacementKind::all_hot) {
            // Spec 3 (Drafter with drafter_fill) adds D_A, D_Bv1, D_H and D_F to the 125 backbone/fallback captures.
            const std::size_t drafter_segments = spec.drafter ? (spec.drafter_fill ? 4U : 3U) : 0U;
            CHECK(stats.bytes.size() == 125 + drafter_segments);
        }
        // AC6: 1.5x allocated is at most 90 MiB at spec 0 and 150 MiB at spec 3 (within the 256 MiB region).
        if (spec.kind == PlacementKind::all_hot) {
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
        stack.run(Step{
            .mode = Mode::Decode,
            .tokens = tokens,
            .start_pos = base_pos + i,
            .logits = last_none ? Logits::None : Logits::Last});
        if (spec.fast_path && !spec.verify && spec.kind == PlacementKind::all_hot) {
            CHECK(
                ttiom::dense::testing::last_step_sequence(stack) ==
                (last_none ? std::vector<std::string>{"U_L0", "engram.upload(1)", "U_rest"}
                           : std::vector<std::string>{"U_L0", "engram.upload(1)", "U_restv1"}));
        }
        if (last_none) {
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
    // Non-verify unified decode: 256 greedy tokens bitwise, U_L0 / U_restv1 sequence, L1 handoff.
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
    // Non-verify unified decode: 256 greedy tokens bitwise at 256K, sequence U_L0 / U_restv1.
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
                    CHECK(pos("U_L0") == seq.end());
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
                        stack, {.kind = ttiom::dense::SegmentId::Kind::U_L0, .layer = 0}));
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
    // 125 backbone/fallback segments + Drafter D_A, D_Bv1, D_H, D_F = 129, with 1.5x allocated <= 150 MiB within the
    // 256 MiB region. open_stack prints the inventory and asserts the count and both bounds.
    const StackSpec spec{.fast_path = true, .drafter = true, .drafter_fill = true};
    auto fs = open_stack(spec);
    const ttiom::dense::TraceStats& stats = fs->full->traces();
    CHECK(stats.region_bytes == (std::size_t{256} << 20));
    CHECK(stats.bytes.size() == 129);
    std::size_t ab = 0, unified = 0, drafter = 0;
    for (const auto& [id, bytes] : stats.bytes) {
        CHECK(bytes > 0);
        switch (id.kind) {
            case ttiom::dense::SegmentId::Kind::AB: ++ab; break;
            case ttiom::dense::SegmentId::Kind::U_L0:
            case ttiom::dense::SegmentId::Kind::U_rest: ++unified; break;
            case ttiom::dense::SegmentId::Kind::D_A:
            case ttiom::dense::SegmentId::Kind::D_B:
            case ttiom::dense::SegmentId::Kind::D_H:
            case ttiom::dense::SegmentId::Kind::D_F: ++drafter; break;
            default: break;
        }
    }
    CHECK(ab == 40);
    CHECK(unified == 3);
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
