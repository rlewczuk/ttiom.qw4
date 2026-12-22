// SPDX-License-Identifier: Apache-2.0

// RUNTIME on the host: the embedding gather on an in-process synthetic GGUF, the E0 region plan, Config validation
// (dense::detail::check_config) and the hook defaults.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "dense/embedding.hpp"
#include "dense/points.hpp"
#include "dense/runtime.hpp"
#include "dense/step_checks.hpp"
#include "support/gguf_writer.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"

using ttiom::GgufSet;
using ttiom::dense::Config;
using ttiom::dense::e0_regions;
using ttiom::dense::E0Region;
using ttiom::dense::EmbeddingTable;
using ttiom::dense::detail::check_config;
using ttiom::gguf::Type;
using ttiom::test::GgufWriter;

namespace {

namespace fs = std::filesystem;

constexpr int kExperts = 256;
constexpr int kTopK = 8;

fs::path temp_dir() {
    if (const char* d = std::getenv("TTIOM_TEST_TMP_DIR"); d != nullptr && *d != '\0') {
        return fs::path(d);
    }
    return fs::temp_directory_path();
}

struct ScopedFile {
    fs::path path;
    ~ScopedFile() { fs::remove(path); }
};

void add_min_qwen4_header(GgufWriter& w, std::uint32_t hidden = 256, std::uint32_t inter = 256) {
    w.set_alignment(4096);
    w.add_string("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", 1);
    w.add_u32("qwen4exp.expert_count", 1);
    w.add_u32("qwen4exp.embedding_length", hidden);
    w.add_u32("qwen4exp.expert_feed_forward_length", inter);
    w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {hidden, inter, 1});
    w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {hidden, inter, 1});
    w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {inter, hidden, 1});
}

}  // namespace

TEST_CASE("EmbeddingTable::gather returns each token's row of the GGUF") {
    constexpr std::uint32_t kWidth = 32;
    constexpr std::uint32_t kVocab = 64;
    constexpr std::size_t kRow = std::size_t{kWidth} * 2;
    std::vector<std::byte> payload(std::size_t{kVocab} * kRow);
    for (std::size_t i = 0; i < std::size_t{kVocab} * kWidth; ++i) {
        // Distinct finite positive normal BF16 values (never -0.0 or NaN/Inf).
        const std::uint16_t h = static_cast<std::uint16_t>(0x3C00U + ((i * 7U) % 0x0700U));
        std::memcpy(payload.data() + (i * 2), &h, 2);
    }

    const ScopedFile file{temp_dir() / "test_dense_runtime_host_emb.gguf"};
    {
        GgufWriter w;
        add_min_qwen4_header(w);
        w.add_tensor("token_embd.weight", Type::BF16, {kWidth, kVocab}, payload);
        w.write(file.path);
    }

    const GgufSet set(file.path);
    const EmbeddingTable table = EmbeddingTable::load(set);
    CHECK(table.vocab() == static_cast<int>(kVocab));
    CHECK(table.width() == static_cast<int>(kWidth));

    const int vocab = static_cast<int>(kVocab);
    const std::vector<std::int32_t> tokens{0, 7, vocab - 1, 7, 33};
    std::vector<std::byte> out(tokens.size() * kRow);
    table.gather(tokens, out);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        CAPTURE(i);
        const std::byte* expected = payload.data() + (static_cast<std::size_t>(tokens[i]) * kRow);
        CHECK(std::memcmp(out.data() + (i * kRow), expected, kRow) == 0);
    }

    CHECK_THROWS_AS(table.gather(std::vector<std::int32_t>{vocab}, std::span(out).first(kRow)), std::out_of_range);
    CHECK_THROWS_AS(table.gather(std::vector<std::int32_t>{-1}, std::span(out).first(kRow)), std::out_of_range);
    CHECK_THROWS_AS(table.gather(tokens, std::span(out).first(kRow)), std::out_of_range);
}

TEST_CASE("The E0 region plan zeroes the rows that turned into padding") {
    CHECK(e0_regions(16, 1) == std::vector<E0Region>{{0, 1, false}, {1, 15, true}});
    CHECK(e0_regions(1, 16) == std::vector<E0Region>{{0, 16, false}});
    CHECK(e0_regions(20, 20) == std::vector<E0Region>{{0, 20, false}});
    CHECK(e0_regions(0, 1) == std::vector<E0Region>{{0, 1, false}});
}

TEST_CASE("check_config refuses a Config the Runtime does not run") {
    CHECK_NOTHROW(check_config(Config{}, kExperts, kTopK));
    for (const int chunk : {32, 224, 256, 512, 1'024, 4'096}) {
        CAPTURE(chunk);
        CHECK_NOTHROW(check_config(Config{.context_length = 1, .chunk_tokens = chunk}, kExperts, kTopK));
    }
    for (const Config& c : {
             Config{.chunk_tokens = 48},
             Config{.chunk_tokens = 0},
             Config{.chunk_tokens = 16},
             Config{.context_length = 0},
             Config{.context_length = -1},
             Config{.alternates = -1},
             Config{.alternates = kExperts - kTopK + 1},
         }) {
        CAPTURE(c.context_length);
        CAPTURE(c.chunk_tokens);
        CAPTURE(c.alternates);
        CHECK_THROWS_AS(check_config(c, kExperts, kTopK), std::invalid_argument);
    }
    CHECK_NOTHROW(check_config(Config{.alternates = kExperts - kTopK}, kExperts, kTopK));
}

TEST_CASE("check_config: sweep_tokens 0 or a multiple of chunk_tokens, above it only past 32-row chunks") {
    CHECK(Config{}.sweep_tokens == 0);
    CHECK(ttiom::dense::sweep_rows(Config{}) == 2'048);
    CHECK(ttiom::dense::sweep_rows(Config{.chunk_tokens = 128, .sweep_tokens = 512}) == 512);
    for (const Config& c : {
             Config{.chunk_tokens = 128, .sweep_tokens = 128},
             Config{.chunk_tokens = 128, .sweep_tokens = 512},
             Config{.chunk_tokens = 2'048, .sweep_tokens = 32'768},
             Config{.context_length = 16, .chunk_tokens = 32, .sweep_tokens = 32},
         }) {
        CAPTURE(c.chunk_tokens);
        CAPTURE(c.sweep_tokens);
        CHECK_NOTHROW(check_config(c, kExperts, kTopK));
    }
    for (const Config& c : {
             Config{.chunk_tokens = 128, .sweep_tokens = 64},                          // below the chunk
             Config{.chunk_tokens = 128, .sweep_tokens = 320},                         // not a multiple
             Config{.chunk_tokens = 128, .sweep_tokens = -128},                        // negative
             Config{.chunk_tokens = 32, .sweep_tokens = 64},                           // a sweep needs the chunk shape
             Config{.context_length = 256, .chunk_tokens = 128, .sweep_tokens = 512},  // past the context
         }) {
        CAPTURE(c.chunk_tokens);
        CAPTURE(c.sweep_tokens);
        CHECK_THROWS_AS(check_config(c, kExperts, kTopK), std::invalid_argument);
    }
}

namespace {

// Hooks that override only what a chunk-step hook overrides.
struct PlainMoe : ttiom::dense::MoeHook {
    int route(const ttiom::dense::MoeInput&) override { return 0; }
    void hot(const ttiom::dense::MoeDeviceInput&) override {}
    void cold(const ttiom::dense::MoeInput&) override {}
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor&) override {}
};
struct PlainEngram : ttiom::dense::EngramHook {
    std::vector<std::pair<std::size_t, int>> uploads;  // (Step rows, layer)
    void upload(const ttiom::dense::Step& step, int layer) override { uploads.emplace_back(step.tokens.size(), layer); }
    const ttnn::Tensor& rows(int, int) override {
        static const ttnn::Tensor kNone;
        return kNone;
    }
};

}  // namespace

TEST_CASE("Hook defaults: cold_sum throws, the row-range upload forwards a whole Step and throws for a part") {
    using ttiom::dense::Mode;
    using ttiom::dense::MoeInput;
    using ttiom::dense::Step;
    const std::vector<std::int32_t> tokens(300, 7);
    const Step step{.mode = Mode::Prefill, .tokens = tokens, .start_pos = 0, .logits = ttiom::dense::Logits::None};
    PlainMoe moe;
    const MoeInput in{
        .step = step,
        .layer = 3,
        .rows = 128,
        .k = kTopK,
        .picks = {},
        .weights = {},
        .x_host = {},
        .chunk = 1,
        .chunks = 3,
        .first_row = 128};
    CHECK(
        MoeInput{.step = step, .layer = 0, .rows = 1, .k = kTopK, .picks = {}, .weights = {}, .x_host = {}}.chunks ==
        1);
    CHECK_THROWS_AS(moe.cold_sum(in), std::logic_error);
    PlainEngram plain;
    ttiom::dense::EngramHook& engram = plain;  // as DENSE calls it: PlainEngram's upload hides the overload
    engram.upload(step, 1, 0, 300);
    CHECK(plain.uploads == std::vector<std::pair<std::size_t, int>>{{300, 1}});
    CHECK_THROWS_AS(engram.upload(step, 14, 128, 128), std::logic_error);
    CHECK_THROWS_AS(engram.upload(step, 14, 0, 128), std::logic_error);
    CHECK(plain.uploads.size() == 1);
}

TEST_CASE("Hook defaults: MoeHook fast-path methods are non-fast and null") {
    PlainMoe moe;
    for (const int l : {0, 39, 40}) {
        CHECK_FALSE(moe.is_fast_path(l));
        CHECK_NOTHROW(moe.device_routed(l));
        CHECK_FALSE(moe.fast_path_bindings(l).has_value());
    }
    CHECK(moe.picks_out_tensor() == nullptr);
    CHECK_NOTHROW(moe.enqueue_picks(0));
    CHECK_NOTHROW(moe.enqueue_picks((std::uint64_t{1} << 39) | 1U));
    CHECK_NOTHROW(moe.cq0_finished());
    CHECK_NOTHROW(moe.drain_pending());
    CHECK_FALSE(moe.drafter_step_begin(true));
    CHECK_FALSE(moe.drafter_step_begin(false));
    CHECK_NOTHROW(moe.drafter_enqueue_picks(0, 0));
}

TEST_CASE("check_config: sessions outside [1, 32] throw, 2 to 32 pass") {
    CHECK(Config{}.sessions == 1);
    for (const int sessions : {1, 2, 32}) {
        CAPTURE(sessions);
        CHECK_NOTHROW(check_config(Config{.sessions = sessions}, kExperts, kTopK));
    }
    for (const int sessions : {0, -1, 33}) {
        CAPTURE(sessions);
        CHECK_THROWS_AS(check_config(Config{.sessions = sessions}, kExperts, kTopK), std::invalid_argument);
    }
}

TEST_CASE("check_config: verify_rows 0 or [2, 32] pass; others throw") {
    CHECK(Config{}.verify_rows == 0);
    for (const int v : {0, 2, 4, 16, 32}) {
        CAPTURE(v);
        CHECK_NOTHROW(check_config(Config{.verify_rows = v}, kExperts, kTopK));
    }
    for (const int v : {-1, 1, 33}) {
        CAPTURE(v);
        CHECK_THROWS_AS(check_config(Config{.verify_rows = v}, kExperts, kTopK), std::invalid_argument);
    }
}

TEST_CASE("check_config: active_sessions 0 or [1, sessions] pass; others throw") {
    CHECK(Config{}.active_sessions == 0);
    CHECK(ttiom::dense::max_active_sessions(Config{.sessions = 6}) == 6);
    CHECK(ttiom::dense::max_active_sessions(Config{.sessions = 6, .active_sessions = 2}) == 2);
    for (const int a : {0, 1, 2, 6}) {
        CAPTURE(a);
        CHECK_NOTHROW(check_config(Config{.sessions = 6, .active_sessions = a}, kExperts, kTopK));
    }
    for (const int a : {-1, 7}) {
        CAPTURE(a);
        CHECK_THROWS_AS(
            check_config(Config{.sessions = 6, .active_sessions = a}, kExperts, kTopK), std::invalid_argument);
    }
}

TEST_CASE("check_step: Verify rules (uniform and per-row) and advance_positions") {
    using ttiom::dense::advance_positions;
    using ttiom::dense::check_step;
    using ttiom::dense::Logits;
    using ttiom::dense::Mode;
    using ttiom::dense::Step;

    constexpr int kVocab = 100;
    const Config disabled{.context_length = 64, .sessions = 2, .verify_rows = 0};
    const Config cfg{.context_length = 64, .sessions = 2, .verify_rows = 4};
    const std::vector<std::int32_t> toks4{1, 2, 3, 4};
    const std::vector<std::int32_t> toks1{1};
    const std::vector<std::int32_t> toks5{1, 2, 3, 4, 5};

    // Uniform Verify step
    CHECK_THROWS_AS(
        check_step(
            Step{.mode = Mode::Verify, .tokens = toks4, .start_pos = 5, .logits = Logits::All},
            std::array<std::int64_t, 2>{5, 0},
            disabled,
            kVocab),
        std::invalid_argument);
    CHECK_THROWS_AS(
        check_step(
            Step{.mode = Mode::Verify, .tokens = toks1, .start_pos = 5, .logits = Logits::All},
            std::array<std::int64_t, 2>{5, 0},
            cfg,
            kVocab),
        std::invalid_argument);
    CHECK_THROWS_AS(
        check_step(
            Step{.mode = Mode::Verify, .tokens = toks5, .start_pos = 5, .logits = Logits::All},
            std::array<std::int64_t, 2>{5, 0},
            cfg,
            kVocab),
        std::invalid_argument);
    CHECK_THROWS_AS(
        check_step(
            Step{.mode = Mode::Verify, .tokens = toks4, .start_pos = 0, .logits = Logits::All},
            std::array<std::int64_t, 2>{0, 0},
            cfg,
            kVocab),
        std::invalid_argument);
    CHECK_THROWS_AS(
        check_step(
            Step{.mode = Mode::Verify, .tokens = toks4, .start_pos = 4, .logits = Logits::All},
            std::array<std::int64_t, 2>{5, 0},
            cfg,
            kVocab),
        std::invalid_argument);

    const Step valid_uniform{.mode = Mode::Verify, .tokens = toks4, .start_pos = 5, .logits = Logits::All};
    CHECK(check_step(valid_uniform, std::array<std::int64_t, 2>{5, 0}, cfg, kVocab) == 32);
    std::array<std::int64_t, 2> pos{5, 10};
    advance_positions(valid_uniform, pos);
    CHECK(pos[0] == 5);
    CHECK(pos[1] == 10);

    // Per-row Verify beside Decode
    const std::vector<std::int32_t> mix_toks{10, 11, 12, 13, 14};
    const std::vector<std::int32_t> mix_sess{0, 1, 1, 1, 1};
    const std::vector<std::int64_t> mix_pos{3, 7, 8, 9, 10};
    const std::vector<Mode> mix_modes{Mode::Decode, Mode::Verify, Mode::Verify, Mode::Verify, Mode::Verify};
    const std::vector<std::uint8_t> mix_logits{1, 1, 1, 1, 1};
    const Step mixed{
        .mode = Mode::Decode,
        .tokens = mix_toks,
        .start_pos = 3,
        .logits = Logits::All,
        .sessions = mix_sess,
        .positions = mix_pos,
        .modes = mix_modes,
        .logit_rows = mix_logits};
    CHECK(check_step(mixed, std::array<std::int64_t, 2>{3, 7}, cfg, kVocab) == 32);
    pos = {3, 7};
    advance_positions(mixed, pos);
    CHECK(pos[0] == 4);
    CHECK(pos[1] == 7);

    // Per-row Verify at position 0 or mismatched position throws
    const std::vector<std::int64_t> zero_pos{3, 0, 1, 2, 3};
    Step bad_zero = mixed;
    bad_zero.positions = zero_pos;
    CHECK_THROWS_AS(check_step(bad_zero, std::array<std::int64_t, 2>{3, 0}, cfg, kVocab), std::invalid_argument);
    CHECK_THROWS_AS(check_step(mixed, std::array<std::int64_t, 2>{3, 6}, cfg, kVocab), std::invalid_argument);
    CHECK_THROWS_AS(check_step(mixed, std::array<std::int64_t, 2>{3, 7}, disabled, kVocab), std::invalid_argument);
}

TEST_CASE("VerifyTracker: commit lifecycle, guards, discard, and 2-token tail") {
    using ttiom::dense::Logits;
    using ttiom::dense::Mode;
    using ttiom::dense::Step;
    using ttiom::dense::VerifyTracker;

    VerifyTracker tracker(2);
    CHECK_NOTHROW(tracker.check_can_run());
    CHECK_NOTHROW(tracker.check_committed(0, "read_rows"));
    CHECK_THROWS_AS(tracker.commit(0, 1, {}), std::logic_error);
    CHECK_THROWS_AS(tracker.commit(-1, 1, {}), std::invalid_argument);
    CHECK_THROWS_AS(tracker.commit(2, 1, {}), std::invalid_argument);

    // Prefill session 0 with 3 tokens [10, 20, 30]
    const std::vector<std::int32_t> p0{10, 20, 30};
    tracker.record_step(Step{.mode = Mode::Prefill, .tokens = p0, .start_pos = 0, .logits = Logits::Last});
    CHECK_NOTHROW(tracker.check_can_run());

    // Verify 4 rows on session 0 at pos 3: [31, 32, 33, 34]
    const std::vector<std::int32_t> v0{31, 32, 33, 34};
    tracker.record_step(Step{.mode = Mode::Verify, .tokens = v0, .start_pos = 3, .logits = Logits::All});
    CHECK(tracker.pending(0));
    CHECK_FALSE(tracker.pending(1));
    CHECK_THROWS_AS(tracker.check_can_run(), std::logic_error);
    CHECK_THROWS_AS(tracker.check_committed(0, "read_point"), std::logic_error);
    CHECK_NOTHROW(tracker.check_committed(1, "read_point"));
    CHECK_THROWS_AS(tracker.commit(1, 1, v0), std::logic_error);
    CHECK_THROWS_AS(tracker.commit(0, 0, v0), std::invalid_argument);
    CHECK_THROWS_AS(tracker.commit(0, 5, v0), std::invalid_argument);

    // Commit 1 row (31): new_pos = 4, tail = [30, 31]
    const auto c1 = tracker.commit(0, 1, v0);
    CHECK(c1.new_pos == 4);
    CHECK(c1.tail_len == 2);
    CHECK(c1.tail[0] == 30);
    CHECK(c1.tail[1] == 31);
    CHECK_FALSE(tracker.pending(0));
    CHECK_NOTHROW(tracker.check_can_run());
    CHECK_THROWS_AS(tracker.commit(0, 1, v0), std::logic_error);

    // Another Verify 4 rows [40, 41, 42, 43], commit 3 rows: tail = [41, 42]
    const std::vector<std::int32_t> v1{40, 41, 42, 43};
    tracker.record_step(Step{.mode = Mode::Verify, .tokens = v1, .start_pos = 4, .logits = Logits::All});
    const auto c2 = tracker.commit(0, 3, v1);
    CHECK(c2.new_pos == 7);
    CHECK(c2.tail_len == 2);
    CHECK(c2.tail[0] == 41);
    CHECK(c2.tail[1] == 42);

    // Discard on reset
    tracker.record_step(Step{.mode = Mode::Verify, .tokens = v1, .start_pos = 7, .logits = Logits::All});
    CHECK(tracker.discard(0));
    CHECK_FALSE(tracker.discard(0));
    CHECK_NOTHROW(tracker.check_can_run());
}

TEST_CASE("Hook defaults: MoeHook::commit and EngramHook::seed are no-ops") {
    PlainMoe moe;
    CHECK_NOTHROW(moe.commit(0, 2));
    PlainEngram engram;
    const std::array<std::int32_t, 2> tail{1, 2};
    CHECK_NOTHROW(engram.seed(0, 2, tail));
}

TEST_CASE("PointSink::wants defaults to true for every point") {
    struct DefaultSink final : ttiom::dense::PointSink {
        void step_begin(const ttiom::dense::Step&) override {}
        bool runs_layer(int) const override { return true; }
        void at_point(std::string_view, int, ttnn::Tensor&, int, const ttiom::dense::PointMap*) override {}
        void step_end() override {}
    };
    DefaultSink sink;
    const ttiom::dense::PointSink& base = sink;
    CHECK_FALSE(base.preserves_fused_path());
    CHECK(base.wants("qsa.q_normed"));
    CHECK(base.wants("qsa.k_normed"));
    CHECK(base.wants("indexer.q_normed"));
    CHECK(base.wants("indexer.own_picks"));
    CHECK(base.wants("anything.else"));
}

TEST_CASE("DEMB capacity guard: bank-rounded bytes, exact headroom boundary, and fallback reasons") {
    using ttiom::dense::check_token_ids;
    using ttiom::dense::demb_capacity_check;
    using ttiom::dense::demb_required_bytes;
    using ttiom::dense::DembCapacityInput;

    // 248,320 + 1 = 248,321 rows across 8 banks -> ceil(248321/8) = 31,041 rows/bank * 8 = 248,328 rows.
    // Width 2,048 BF16 -> 4,096 B/row (multiple of 64 B alignment) -> 248,328 * 4,096 = 1,017,151,488 B.
    const std::uint64_t qwen_req = demb_required_bytes(248'320, 2'048, 8, 64);
    CHECK(qwen_req == std::uint64_t{248'328} * 4'096);

    // Non-aligned row width rounds up to alignment.
    // 5 + 1 = 6 rows across 4 banks -> ceil(6/4) = 2 rows/bank * 4 = 8 rows; width 17 -> 34 B -> 64 B aligned.
    CHECK(demb_required_bytes(5, 17, 4, 64, 128) == (8ULL * 64ULL) + 128ULL);

    CHECK_THROWS_AS(demb_required_bytes(0, 2'048, 8, 64), std::invalid_argument);
    CHECK_THROWS_AS(demb_required_bytes(10, 0, 8, 64), std::invalid_argument);
    CHECK_THROWS_AS(demb_required_bytes(10, 32, 0, 64), std::invalid_argument);
    CHECK_THROWS_AS(demb_required_bytes(10, 32, 8, 0), std::invalid_argument);

    const std::uint64_t reserve = std::uint64_t{512} << 20;
    const DembCapacityInput ok{
        .moe_fast_path = true,
        .layer0_fast_struct = true,
        .capacity_known = true,
        .all_backbone_resident = true,
        .free_dram_bytes = reserve + qwen_req,
        .reserve_bytes = reserve,
        .required_bytes = qwen_req,
    };
    const auto exact = demb_capacity_check(ok);
    CHECK(exact.enabled);
    CHECK(exact.reason.empty());

    // Immediately below required headroom: disabled with reason.
    DembCapacityInput below = ok;
    below.free_dram_bytes = reserve + qwen_req - 1;
    const auto below_dec = demb_capacity_check(below);
    CHECK_FALSE(below_dec.enabled);
    CHECK_FALSE(below_dec.reason.empty());

    // Unknown capacity or partial residency must safely fall back.
    DembCapacityInput unknown = ok;
    unknown.capacity_known = false;
    CHECK_FALSE(demb_capacity_check(unknown).enabled);
    CHECK_FALSE(demb_capacity_check(unknown).reason.empty());

    DembCapacityInput partial = ok;
    partial.all_backbone_resident = false;
    CHECK_FALSE(demb_capacity_check(partial).enabled);
    CHECK_FALSE(demb_capacity_check(partial).reason.empty());

    // Overflow in reserve + required must not wrap around and falsely enable.
    DembCapacityInput overflow = ok;
    overflow.reserve_bytes = std::numeric_limits<std::uint64_t>::max() - 16;
    overflow.required_bytes = 64;
    overflow.free_dram_bytes = 1'000'000;
    CHECK_FALSE(demb_capacity_check(overflow).enabled);

    // Gating off moe_fast_path or layer0_fast_struct disables DEMB.
    DembCapacityInput no_fp = ok;
    no_fp.moe_fast_path = false;
    CHECK_FALSE(demb_capacity_check(no_fp).enabled);

    DembCapacityInput no_l0 = ok;
    no_l0.layer0_fast_struct = false;
    CHECK_FALSE(demb_capacity_check(no_l0).enabled);

    // Live token bounds validation against original vocab (not vocab + 1).
    const std::array<std::int32_t, 3> valid_tokens{0, 17, 63};
    CHECK_NOTHROW(check_token_ids(valid_tokens, 64));
    const std::array<std::int32_t, 1> at_vocab{64};
    CHECK_THROWS_AS(check_token_ids(at_vocab, 64), std::out_of_range);
    const std::array<std::int32_t, 1> negative{-1};
    CHECK_THROWS_AS(check_token_ids(negative, 64), std::out_of_range);
}

TEST_CASE("DposState tracks contiguous single-session decode and invalidates on transitions") {
    ttiom::dense::detail::DposState s;
    CHECK_FALSE(s.can_reuse(0, 0));

    s.record(0, 10);
    CHECK(s.can_reuse(0, 11));
    CHECK_FALSE(s.can_reuse(0, 10));  // repeated pos is not contiguous
    CHECK_FALSE(s.can_reuse(0, 12));  // jump is not contiguous
    CHECK_FALSE(s.can_reuse(1, 11));  // different session

    s.record(0, 11);
    CHECK(s.can_reuse(0, 12));

    s.invalidate();
    CHECK_FALSE(s.can_reuse(0, 12));
}
