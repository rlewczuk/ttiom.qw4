// SPDX-License-Identifier: Apache-2.0

// 014-QW4-MTP/DRAFTER-PREFILL default device tests (qwen4_drafter_prefill_device, label device):
//   - config error when drafter_fill is true without a Drafter;
//   - sweep = 2 chunk steps bitwise (Backbone + Drafter K/V/pooled/tail + pending row);
//   - boundary row at s > 0 (odd positions) and s == 0 (incl. 1-row prefill);
//   - nothing written past e - 1, other sets, or padding rows (chunk & 32-row shapes);
//   - Score Window untouched;
//   - keep_pending, CatchUp::from_pending (after chunk, sweep, and another Session) + draft(k=3), reset zeroes pending;
//   - no allocation / no buffer in trace transients on 32-row D_F, keep_pending, and catch_up(from_pending);
//   - mixed 32-row step (Session 0 21-row prompt + Session 1 decode row) leaves Session 1 bitwise equal to standalone
//     decode;
//   - fill-off open (sessions=1, drafter_fill=false) allocates 0 drafter_fill bytes and captures no D_F trace.
// Opt-in long suite (qwen4_drafter_prefill_device_long, label long):
//   - 40-layer fill-on vs fill-off bitwise Backbone isolation (chunk, sweep, and mixed 32-row step).

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include <tt-metalium/distributed.hpp>

#include "alloc_check.hpp"
#include "dense/metrics.hpp"
#include "dense/testing.hpp"
#include "dense/trace.hpp"
#include "device_fixture.hpp"
#include "full_stack.hpp"
#include "model/dense/pending_row.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/recipe.hpp"
#include "model/kv_layout.hpp"
#include "qsa_state_io.hpp"
#include "test_paths.hpp"
#include "transients.hpp"
#include "ttiom/dense/drafter.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace td = ttiom::test::dense;
namespace tq = ttiom::test::qwen4;
using ttiom::GgufSet;
using ttiom::dense::CatchUp;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::SegmentId;
using ttiom::dense::Step;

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

bool is_all_zero(std::span<const std::byte> b) {
    return std::all_of(b.begin(), b.end(), [](std::byte v) { return v == std::byte{0}; });
}

bool has_df_trace(const ttiom::dense::TraceStats& stats) {
    for (const auto& [id, bytes] : stats.bytes) {
        if (id.kind == SegmentId::Kind::D_F) {
            return true;
        }
    }
    return false;
}

bool has_df_trace(const tq::FullStack& fs) { return has_df_trace(fs.traces()); }

// Masks out rows [first_row, end_row) inside K/V tile bytes ([2 heads, ceil(R/32) tile rows, 8 tile cols, page_bytes])
// so two QsaBytes snapshots can be compared bitwise on all rows outside [first_row, end_row).
void zero_kv_rows(std::vector<std::byte>& kv, ttnn::DataType dt, int total_rows, int first_row, int end_row) {
    const std::size_t pb = tq::tile_page_bytes(dt);
    const int tile_rows = (total_rows + 31) / 32;
    constexpr int kTileCols = 8;  // 256 / 32
    for (int h = 0; h < 2; ++h) {
        for (int r = first_row; r < end_row && r < total_rows; ++r) {
            const int tr = r / 32;
            const auto ranges = tq::tile_row_bytes(dt, r % 32);
            for (int tc = 0; tc < kTileCols; ++tc) {
                const std::size_t page_off = static_cast<std::size_t>(((h * tile_rows + tr) * kTileCols) + tc) * pb;
                for (const auto& [off, len] : ranges) {
                    std::memset(kv.data() + page_off + off, 0, len);
                }
            }
        }
    }
}

// Masks out pooled blocks [first_block, end_block) inside pooled tile bytes ([ceil(B/32) tile rows, 4 tile cols,
// page_bytes]) so two QsaBytes snapshots can be compared bitwise on all blocks outside [first_block, end_block).
void zero_pooled_rows(
    std::vector<std::byte>& pooled, ttnn::DataType dt, int total_blocks, int first_block, int end_block) {
    const std::size_t pb = tq::tile_page_bytes(dt);
    constexpr int kTileCols = 4;  // 128 / 32
    for (int b = first_block; b < end_block && b < total_blocks; ++b) {
        const int tr = b / 32;
        const auto ranges = tq::tile_row_bytes(dt, b % 32);
        for (int tc = 0; tc < kTileCols; ++tc) {
            const std::size_t page_off = static_cast<std::size_t>((tr * kTileCols) + tc) * pb;
            for (const auto& [off, len] : ranges) {
                std::memset(pooled.data() + page_off + off, 0, len);
            }
        }
    }
}

std::vector<std::int32_t> make_tokens(int n, int seed = 100) {
    std::vector<std::int32_t> toks(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        toks[static_cast<std::size_t>(i)] = 100 + ((seed + i * 37) % 5000);
    }
    return toks;
}

constexpr int kContextLength = 2048;
constexpr int kChunkTokens = 64;
constexpr int kSweepChunks = 2;
constexpr int kSweepTokens = kChunkTokens * kSweepChunks;

struct SharedFillStack {
    std::shared_ptr<td::AllocationLog> log;
    std::size_t log_start = 0;
    std::unique_ptr<tq::FullStack> fs;

    SharedFillStack() {
        log = td::AllocationLog::install(td::device());
        log_start = log->records().size();
        fs = std::make_unique<tq::FullStack>(tq::FullStackOptions{
            .sessions = 2,
            .context_length = kContextLength,
            .chunk_tokens = kChunkTokens,
            .sweep_tokens = kSweepTokens,
            .drafter = &shared_drafter_gguf(),
            .drafter_fill = true,
            .replay = true});
        log->mark_open_done();
    }
};

std::unique_ptr<SharedFillStack>& shared_fill_slot() {
    static std::unique_ptr<SharedFillStack> s;
    static bool hook_registered = false;
    if (!hook_registered) {
        hook_registered = true;
        td::before_device_close([] { s.reset(); });
    }
    return s;
}

SharedFillStack& shared_fill() {
    auto& s = shared_fill_slot();
    if (!s) {
        s = std::make_unique<SharedFillStack>();
    }
    return *s;
}

void release_shared_fill() { shared_fill_slot().reset(); }

}  // namespace

TEST_CASE("drafter prefill device: drafter_fill true without Drafter throws invalid_argument") {
    const GgufSet gguf(ttiom::test::require_path("TTIOM_MODEL"));
    ttiom::dense::Config cfg;
    cfg.sessions = 1;
    cfg.context_length = 1024;
    cfg.chunk_tokens = 64;
    cfg.drafter_fill = true;
    auto recipe = std::make_unique<q::Recipe>(
        gguf,
        cfg,
        q::Precision{},
        q::RecipeOptions{.layers = std::vector<int>{}, .top = false, .allocate_state = false});
    tq::ZeroMoe moe;
    CHECK_THROWS_AS(
        ttiom::dense::LayerStack::open(td::device(), gguf, cfg, std::move(recipe), moe, nullptr),
        std::invalid_argument);
}

TEST_CASE("drafter prefill device: sweep equals 2 chunk steps bitwise (Backbone, Drafter KV/pooled/tail, pending)") {
    auto& s = shared_fill();
    auto& fs = *s.fs;
    auto& stack = fs.stack();
    auto& qs = qsa_state_of(fs);

    CHECK(has_df_trace(fs));
    CHECK(stack.memory().drafter_fill > 0);
    CHECK(stack.memory().drafter_fill <= std::size_t{64} * 1024 * 1024);

    const std::vector<std::int32_t> toks = make_tokens(kSweepTokens, 7);

    // 1. 2 sequential 64-id chunk steps FIRST, then 128-id Prefill Sweep SECOND.
    fs.reset(0);
    CHECK(is_all_zero(read_pending(fs, 0)));
    for (int c = 0; c < kSweepChunks; ++c) {
        const auto sub =
            std::span<const std::int32_t>(toks).subspan(static_cast<std::size_t>(c * kChunkTokens), kChunkTokens);
        stack.run(Step{.mode = Mode::Prefill, .tokens = sub, .start_pos = c * kChunkTokens, .logits = Logits::Last});
    }
    const auto chunk_logits_span = stack.logits();
    const std::vector<float> chunk_logits(chunk_logits_span.begin(), chunk_logits_span.end());
    const tq::SessionBytes chunk_bb = tq::session_bytes(stack, 0);
    const tq::QsaBytes chunk_drafter = tq::read_qsa_bytes(qs, q::kDrafterQsa, 0, kSweepTokens);
    const std::vector<std::byte> chunk_pending = read_pending(fs, 0);
    CHECK_FALSE(is_all_zero(chunk_pending));

    // 2. Reset zeroes pending row, then single 128-id Prefill Sweep (W = 2 chunks of 64).
    fs.reset(0);
    CHECK(is_all_zero(read_pending(fs, 0)));
    stack.run(Step{.mode = Mode::Prefill, .tokens = toks, .start_pos = 0, .logits = Logits::Last});
    const auto sweep_logits_span = stack.logits();
    const std::vector<float> sweep_logits(sweep_logits_span.begin(), sweep_logits_span.end());
    const tq::SessionBytes sweep_bb = tq::session_bytes(stack, 0);
    const tq::QsaBytes sweep_drafter = tq::read_qsa_bytes(qs, q::kDrafterQsa, 0, kSweepTokens);
    const std::vector<std::byte> sweep_pending = read_pending(fs, 0);

    CHECK(sweep_logits.size() == chunk_logits.size());
    CHECK(std::memcmp(sweep_logits.data(), chunk_logits.data(), sweep_logits.size() * sizeof(float)) == 0);
    if (sweep_bb.rows != chunk_bb.rows || sweep_bb.point != chunk_bb.point) {
        const auto diff = tq::first_difference(sweep_bb, chunk_bb, ttiom::models::qwen4::kv_layout::kBfp8);
        MESSAGE("first_difference(sweep_bb, chunk_bb): " << (diff ? *diff : "none"));
    }
    CHECK(sweep_bb.rows == chunk_bb.rows);
    CHECK(sweep_bb.point == chunk_bb.point);
    CHECK(sweep_drafter == chunk_drafter);
    CHECK(sweep_pending == chunk_pending);
}

TEST_CASE(
    "drafter prefill device: boundary row at s=0 (1-row) and odd s>0, plus nothing written past e-1 / other set") {
    auto& s = shared_fill();
    auto& fs = *s.fs;
    auto& stack = fs.stack();
    auto& qs = qsa_state_of(fs);
    const ttnn::DataType kv_dt = qs.k(q::kDrafterQsa).dtype();

    // Populate both sessions so rows >= e-1 and session 1 hold non-zero data.
    const std::vector<std::int32_t> seed0 = make_tokens(128, 31);
    const std::vector<std::int32_t> seed1 = make_tokens(64, 97);
    fs.reset(0);
    fs.reset(1);
    stack.run(Step{.mode = Mode::Prefill, .tokens = seed0, .start_pos = 0, .logits = Logits::None});
    {
        const std::vector<std::int32_t> sess1(64, 1);
        std::vector<std::int64_t> pos1(64);
        for (int i = 0; i < 64; ++i) {
            pos1[static_cast<std::size_t>(i)] = i;
        }
        const std::vector<Mode> modes1(64, Mode::Prefill);
        stack.run(Step{
            .mode = Mode::Prefill,
            .tokens = seed1,
            .start_pos = 0,
            .logits = Logits::None,
            .sessions = sess1,
            .positions = pos1,
            .modes = modes1});
    }
    const tq::QsaBytes s1_before = tq::read_qsa_bytes(qs, q::kDrafterQsa, 1, 128);
    const std::vector<std::byte> s1_pending_before = read_pending(fs, 1);

    // Reset session 0 (KV bytes remain populated, pending row becomes 0).
    fs.reset(0);
    const tq::QsaBytes s0_before_1row = tq::read_qsa_bytes(qs, q::kDrafterQsa, 0, 128);

    // 1-row prefill at s = 0: must write NO Drafter rows (not -1, not 0), must update pending row.
    const std::vector<std::int32_t> toks = make_tokens(110, 53);
    stack.run(Step{
        .mode = Mode::Prefill,
        .tokens = std::span<const std::int32_t>(toks).first(1),
        .start_pos = 0,
        .logits = Logits::None});
    const tq::QsaBytes s0_after_1row = tq::read_qsa_bytes(qs, q::kDrafterQsa, 0, 128);
    CHECK(s0_after_1row == s0_before_1row);
    CHECK_FALSE(is_all_zero(read_pending(fs, 0)));

    // [1, 17): 16-row 32-row step at odd s = 1 -> writes Drafter rows [0, 16) (pooled blocks [0, 4)); rows [16, 128)
    // and pooled blocks [4, 32) untouched.
    stack.run(Step{
        .mode = Mode::Prefill,
        .tokens = std::span<const std::int32_t>(toks).subspan(1, 16),
        .start_pos = 1,
        .logits = Logits::None});
    {
        tq::QsaBytes before_masked = s0_before_1row;
        tq::QsaBytes after_masked = tq::read_qsa_bytes(qs, q::kDrafterQsa, 0, 128);
        zero_kv_rows(before_masked.k, kv_dt, 128, 0, 16);
        zero_kv_rows(after_masked.k, kv_dt, 128, 0, 16);
        zero_kv_rows(before_masked.v, kv_dt, 128, 0, 16);
        zero_kv_rows(after_masked.v, kv_dt, 128, 0, 16);
        zero_pooled_rows(before_masked.pooled, kv_dt, 32, 0, 4);
        zero_pooled_rows(after_masked.pooled, kv_dt, 32, 0, 4);
        CHECK(before_masked.k == after_masked.k);
        CHECK(before_masked.v == after_masked.v);
        CHECK(before_masked.pooled == after_masked.pooled);
    }

    // [17, 67): 50-row chunk step at odd s = 17 (rows 50..63 are padding!) -> writes [16, 66) (pooled blocks [4, 16));
    // rows [66, 128) and pooled blocks outside [4, 16) untouched.
    const tq::QsaBytes s0_before_chunk = tq::read_qsa_bytes(qs, q::kDrafterQsa, 0, 128);
    stack.run(Step{
        .mode = Mode::Prefill,
        .tokens = std::span<const std::int32_t>(toks).subspan(17, 50),
        .start_pos = 17,
        .logits = Logits::None});
    {
        tq::QsaBytes before_masked = s0_before_chunk;
        tq::QsaBytes after_masked = tq::read_qsa_bytes(qs, q::kDrafterQsa, 0, 128);
        zero_kv_rows(before_masked.k, kv_dt, 128, 16, 66);
        zero_kv_rows(after_masked.k, kv_dt, 128, 16, 66);
        zero_kv_rows(before_masked.v, kv_dt, 128, 16, 66);
        zero_kv_rows(after_masked.v, kv_dt, 128, 16, 66);
        zero_pooled_rows(before_masked.pooled, kv_dt, 32, 4, 16);
        zero_pooled_rows(after_masked.pooled, kv_dt, 32, 4, 16);
        CHECK(before_masked.k == after_masked.k);
        CHECK(before_masked.v == after_masked.v);
        CHECK(before_masked.pooled == after_masked.pooled);
    }

    // Score Window on session 0 leaves Drafter KV, tail, and pending row bitwise untouched.
    const tq::QsaBytes s0_before_score = tq::read_qsa_bytes(qs, q::kDrafterQsa, 0, 128);
    const std::vector<std::byte> s0_pending_before_score = read_pending(fs, 0);
    stack.run(Step{
        .mode = Mode::Score,
        .tokens = std::span<const std::int32_t>(toks).subspan(67, 8),
        .start_pos = 67,
        .logits = Logits::All});
    CHECK(tq::read_qsa_bytes(qs, q::kDrafterQsa, 0, 128) == s0_before_score);
    CHECK(read_pending(fs, 0) == s0_pending_before_score);

    // Verify boundary rows 0 and 16 were rewritten to match a contiguous [0, 67) fill (within BFP8_B / R=32 vs R=64
    // shape tolerance across 40 Backbone layers).
    const tq::QsaRows split_rows = tq::read_qsa_rows(qs, q::kDrafterQsa, 0, 66);
    fs.reset(0);
    stack.run(Step{
        .mode = Mode::Prefill,
        .tokens = std::span<const std::int32_t>(toks).first(67),
        .start_pos = 0,
        .logits = Logits::None});
    const tq::QsaRows contig_rows = tq::read_qsa_rows(qs, q::kDrafterQsa, 0, 66);
    CHECK(td::compare(split_rows.k, contig_rows.k).rel_l2 < 5e-2);
    CHECK(td::compare(split_rows.v, contig_rows.v).rel_l2 < 5e-2);
    CHECK(td::compare(split_rows.pooled, contig_rows.pooled).rel_l2 < 5e-2);
    // Boundary rows 0 and 16 specifically must match contiguous fill (and differ from the overwritten seed0 rows).
    // Row 0 (pos=0, tok=153) amplifies Reordered FP32/BFP8_B accumulation drift across 40 Backbone layers between R=32
    // (FusedGr*) and R=64 (FusedChunkGrRead/GrWrite): measured deterministic rel_l2 is 0.0539 under qwen4.gr.fused=true
    // (identical at live_rows=1 and live_rows=5) vs 0.0185 under qwen4.gr.fused=false, while rows 1..65 stay ~0.010.
    CHECK(
        td::compare(std::span<const float>(split_rows.k).first(512), std::span<const float>(contig_rows.k).first(512))
            .rel_l2 < 7e-2);
    CHECK(
        td::compare(
            std::span<const float>(split_rows.k).subspan(16 * 512, 512),
            std::span<const float>(contig_rows.k).subspan(16 * 512, 512))
            .rel_l2 < 5e-2);

    // Session 1's Drafter rows and pending row are completely untouched throughout.
    CHECK(tq::read_qsa_bytes(qs, q::kDrafterQsa, 1, 128) == s1_before);
    CHECK(read_pending(fs, 1) == s1_pending_before);
}

TEST_CASE("drafter prefill device: from_pending after chunk/sweep/other-session and keep_pending + no-alloc") {
    auto& s = shared_fill();
    auto& fs = *s.fs;
    auto& stack = fs.stack();
    const std::vector<std::int32_t> toks = make_tokens(129, 41);
    const std::int32_t next_tok = toks[128];

    // 1. Run 128-id sweep on Session 0, then catch_up(from_pending, draft=true) + draft(k=3).
    fs.reset(0);
    fs.reset(1);
    stack.run(Step{
        .mode = Mode::Prefill,
        .tokens = std::span<const std::int32_t>(toks).first(128),
        .start_pos = 0,
        .logits = Logits::None});
    std::vector<std::int32_t> d_sweep(3, -1);
    {
        const CatchUp cu{
            .session = 0,
            .first_row = 999,
            .rows = 1,
            .next_tokens = std::span(&next_tok, 1),
            .draft = true,
            .from_pending = true};
        stack.drafter().catch_up(std::span(&cu, 1));
        const int sess = 0;
        stack.drafter().draft(std::span(&sess, 1), 3, d_sweep);
    }

    // 2. Run 2 x 64-id chunks on Session 0, then a step on Session 1 (overwriting streams!), then from_pending -> same!
    fs.reset(0);
    stack.run(Step{
        .mode = Mode::Prefill,
        .tokens = std::span<const std::int32_t>(toks).first(64),
        .start_pos = 0,
        .logits = Logits::None});
    stack.run(Step{
        .mode = Mode::Prefill,
        .tokens = std::span<const std::int32_t>(toks).subspan(64, 64),
        .start_pos = 64,
        .logits = Logits::None});
    {
        const std::int32_t s1_tok = 777;
        const std::int32_t s1_id = 1;
        const std::int64_t s1_pos = 0;
        const Mode s1_mode = Mode::Decode;
        stack.run(Step{
            .mode = Mode::Decode,
            .tokens = std::span(&s1_tok, 1),
            .start_pos = 0,
            .logits = Logits::None,
            .sessions = std::span(&s1_id, 1),
            .positions = std::span(&s1_pos, 1),
            .modes = std::span(&s1_mode, 1)});
    }
    std::vector<std::int32_t> d_after_other(3, -1);
    {
        const CatchUp cu{
            .session = 0,
            .first_row = -1,
            .rows = 1,
            .next_tokens = std::span(&next_tok, 1),
            .draft = true,
            .from_pending = true};
        stack.drafter().catch_up(std::span(&cu, 1));
        const int sess = 0;
        stack.drafter().draft(std::span(&sess, 1), 3, d_after_other);
    }
    CHECK(d_after_other == d_sweep);

    // 3. keep_pending on a Decode step: compare from_pending after another Session's step vs direct backbone catch_up.
    fs.reset(0);
    fs.reset(1);
    const std::vector<std::int32_t> p10 = make_tokens(10, 19);
    stack.run(Step{.mode = Mode::Prefill, .tokens = p10, .start_pos = 0, .logits = Logits::None});
    const std::int32_t dec_tok = 333;
    const std::int32_t next_after_dec = 444;
    // First run: catch_up(from_pending) on row 9 with dec_tok, then decode step at 10, then direct catch_up at 10.
    {
        const CatchUp cu{
            .session = 0,
            .first_row = 0,
            .rows = 1,
            .next_tokens = std::span(&dec_tok, 1),
            .draft = false,
            .from_pending = true};
        stack.drafter().catch_up(std::span(&cu, 1));
    }
    stack.run(Step{.mode = Mode::Decode, .tokens = std::span(&dec_tok, 1), .start_pos = 10, .logits = Logits::None});
    std::vector<std::int32_t> d_direct(3, -1);
    {
        const CatchUp cu{
            .session = 0,
            .first_row = 0,
            .rows = 1,
            .next_tokens = std::span(&next_after_dec, 1),
            .draft = true,
            .from_pending = false};
        stack.drafter().catch_up(std::span(&cu, 1));
        const int sess = 0;
        stack.drafter().draft(std::span(&sess, 1), 3, d_direct);
    }
    // Second run: same, but keep_pending(0, 0), overwrite streams with Session 1, then catch_up(from_pending = true).
    fs.reset(0);
    stack.run(Step{.mode = Mode::Prefill, .tokens = p10, .start_pos = 0, .logits = Logits::None});
    {
        const CatchUp cu{
            .session = 0,
            .first_row = 0,
            .rows = 1,
            .next_tokens = std::span(&dec_tok, 1),
            .draft = false,
            .from_pending = true};
        stack.drafter().catch_up(std::span(&cu, 1));
    }
    stack.run(Step{.mode = Mode::Decode, .tokens = std::span(&dec_tok, 1), .start_pos = 10, .logits = Logits::None});
    stack.keep_pending(0, 0);
    {
        const std::int32_t s1_tok = 888;
        const std::int32_t s1_id = 1;
        const std::int64_t s1_pos = 0;
        const Mode s1_mode = Mode::Decode;
        stack.run(Step{
            .mode = Mode::Decode,
            .tokens = std::span(&s1_tok, 1),
            .start_pos = 0,
            .logits = Logits::None,
            .sessions = std::span(&s1_id, 1),
            .positions = std::span(&s1_pos, 1),
            .modes = std::span(&s1_mode, 1)});
    }
    std::vector<std::int32_t> d_kept(3, -1);
    {
        const CatchUp cu{
            .session = 0,
            .first_row = 0,
            .rows = 1,
            .next_tokens = std::span(&next_after_dec, 1),
            .draft = true,
            .from_pending = true};
        stack.drafter().catch_up(std::span(&cu, 1));
        const int sess = 0;
        stack.drafter().draft(std::span(&sess, 1), 3, d_kept);
    }
    CHECK(d_kept == d_direct);

    // 4. Error checks on keep_pending.
    CHECK_THROWS_AS(stack.keep_pending(-1, 0), std::invalid_argument);
    CHECK_THROWS_AS(stack.keep_pending(2, 0), std::invalid_argument);
    CHECK_THROWS_AS(stack.keep_pending(0, -1), std::invalid_argument);
    CHECK_THROWS_AS(stack.keep_pending(0, 1), std::invalid_argument);

    // 5. No allocation / trace-transient check on 32-row D_F fill, keep_pending, and catch_up(from_pending).
    fs.reset(0);
    td::expect_no_allocation(td::device(), [&] {
        stack.run(Step{.mode = Mode::Prefill, .tokens = p10, .start_pos = 0, .logits = Logits::None});
        stack.keep_pending(0, 9);
        const CatchUp cu{
            .session = 0,
            .first_row = 0,
            .rows = 1,
            .next_tokens = std::span(&dec_tok, 1),
            .draft = true,
            .from_pending = true};
        stack.drafter().catch_up(std::span(&cu, 1));
    });
    fs.reset(0);
    const td::GraphPeak pk = td::graph_peak(td::device(), [&] {
        stack.run(Step{.mode = Mode::Prefill, .tokens = p10, .start_pos = 0, .logits = Logits::None});
        stack.keep_pending(0, 9);
        const CatchUp cu{
            .session = 0,
            .first_row = 0,
            .rows = 1,
            .next_tokens = std::span(&dec_tok, 1),
            .draft = true,
            .from_pending = true};
        stack.drafter().catch_up(std::span(&cu, 1));
    });
    CHECK(pk.buffer_allocations == 0);
    if (s.log_start == 0) {
        td::expect_no_buffer_in_transients(
            td::device(), *s.log, ttiom::dense::testing::trace_ids(stack), ttiom::dense::testing::trace_stats(stack));
    } else {
        const auto recs = s.log->records();
        CHECK(td::buffers_in_transients(std::span(recs).subspan(s.log_start)).empty());
    }
}

TEST_CASE("drafter prefill device: mixed 32-row step leaves decode session bitwise equal to standalone decode") {
    const std::vector<std::int32_t> toks21 = make_tokens(21, 71);
    const std::int32_t s1_seed_tok = 501;
    const std::int32_t s1_dec_tok = 502;
    auto& fs = *shared_fill().fs;
    auto& stack = fs.stack();

    const auto run_s1_seed = [&] {
        const std::int32_t s1_id = 1;
        const std::int64_t s1_pos = 0;
        const Mode s1_mode = Mode::Decode;
        stack.run(Step{
            .mode = Mode::Decode,
            .tokens = std::span(&s1_seed_tok, 1),
            .start_pos = 0,
            .logits = Logits::None,
            .sessions = std::span(&s1_id, 1),
            .positions = std::span(&s1_pos, 1),
            .modes = std::span(&s1_mode, 1)});
    };

    // 1. Standalone Session 1 decode at position 1.
    fs.reset(0);
    fs.reset(1);
    run_s1_seed();
    {
        const std::int32_t s1_id = 1;
        const std::int64_t s1_pos = 1;
        const Mode s1_mode = Mode::Decode;
        stack.run(Step{
            .mode = Mode::Decode,
            .tokens = std::span(&s1_dec_tok, 1),
            .start_pos = 1,
            .logits = Logits::Last,
            .sessions = std::span(&s1_id, 1),
            .positions = std::span(&s1_pos, 1),
            .modes = std::span(&s1_mode, 1)});
    }
    const auto solo_ls = stack.logits();
    const std::vector<float> solo_s1_logits(solo_ls.begin(), solo_ls.end());
    const tq::SessionBytes solo_s1_bb = tq::session_bytes(stack, 1);

    // 2. Mixed 32-row step: Session 0 21-row Prefill (with DrafterFill) + Session 1 Decode at position 1.
    fs.reset(0);
    fs.reset(1);
    run_s1_seed();
    std::vector<std::int32_t> mix_toks = toks21;
    mix_toks.push_back(s1_dec_tok);
    std::vector<std::int32_t> mix_sess(22, 0);
    mix_sess[21] = 1;
    std::vector<std::int64_t> mix_pos(22, 0);
    for (int i = 0; i < 21; ++i) {
        mix_pos[static_cast<std::size_t>(i)] = i;
    }
    mix_pos[21] = 1;
    std::vector<Mode> mix_modes(22, Mode::Prefill);
    mix_modes[21] = Mode::Decode;
    std::vector<std::uint8_t> mix_lrows(22, 0);
    mix_lrows[21] = 1;
    stack.run(Step{
        .mode = Mode::Prefill,
        .tokens = mix_toks,
        .start_pos = 0,
        .logits = Logits::All,
        .sessions = mix_sess,
        .positions = mix_pos,
        .modes = mix_modes,
        .logit_rows = mix_lrows});
    const auto mix_ls = stack.logits();
    const std::vector<float> mix_s1_logits(mix_ls.begin(), mix_ls.end());
    const tq::SessionBytes mix_s1_bb = tq::session_bytes(stack, 1);

    CHECK(mix_s1_logits.size() == solo_s1_logits.size());
    CHECK(std::memcmp(mix_s1_logits.data(), solo_s1_logits.data(), mix_s1_logits.size() * sizeof(float)) == 0);
    CHECK(mix_s1_bb.rows == solo_s1_bb.rows);
    CHECK(mix_s1_bb.point == solo_s1_bb.point);
}

TEST_CASE("drafter prefill device: fill-off allocates 0 drafter_fill bytes and captures no D_F trace") {
    const auto has_df_id = [](const std::vector<SegmentId>& ids) {
        return std::any_of(ids.begin(), ids.end(), [](SegmentId id) { return id.kind == SegmentId::Kind::D_F; });
    };
    CHECK_FALSE(has_df_id(ttiom::dense::capture_order(40, {}, {0}, /*drafter_fill=*/false)));
    CHECK(has_df_id(ttiom::dense::capture_order(40, {}, {0}, /*drafter_fill=*/true)));

    release_shared_fill();
    tq::FullStack off(tq::FullStackOptions{
        .sessions = 1,
        .context_length = kContextLength,
        .chunk_tokens = kChunkTokens,
        .sweep_tokens = kSweepTokens,
        .drafter = &shared_drafter_gguf(),
        .drafter_fill = false,
        .replay = true});
    CHECK_FALSE(has_df_trace(off));
    CHECK(off.stack().memory().drafter_fill == 0);
}

TEST_SUITE("long") {
    TEST_CASE("drafter prefill device: fill-off isolation and mixed 32-row step") {
        const std::vector<std::int32_t> toks64 = make_tokens(64, 13);
        const std::vector<std::int32_t> toks21 = make_tokens(21, 71);
        const std::int32_t s1_seed_tok = 501;
        const std::int32_t s1_dec_tok = 502;

        // Run on shared fill-on stack first.
        std::vector<float> on_chunk_logits, on_mix_s1_logits;
        tq::SessionBytes on_chunk_bb, on_mix_s1_bb, on_sw_bb, on_ch_bb;
        {
            auto& sf = shared_fill();
            auto& fs = *sf.fs;
            auto& stack = fs.stack();
            fs.reset(0);
            fs.reset(1);
            stack.run(Step{.mode = Mode::Prefill, .tokens = toks64, .start_pos = 0, .logits = Logits::Last});
            const auto ls = stack.logits();
            on_chunk_logits.assign(ls.begin(), ls.end());
            on_chunk_bb = tq::session_bytes(stack, 0);

            const std::vector<std::int32_t> toks_sw = make_tokens(kSweepTokens, 7);
            fs.reset(0);
            stack.run(Step{.mode = Mode::Prefill, .tokens = toks_sw, .start_pos = 0, .logits = Logits::Last});
            on_sw_bb = tq::session_bytes(stack, 0);
            fs.reset(0);
            for (int c = 0; c < kSweepChunks; ++c) {
                const auto sub = std::span<const std::int32_t>(toks_sw).subspan(
                    static_cast<std::size_t>(c * kChunkTokens), kChunkTokens);
                stack.run(
                    Step{.mode = Mode::Prefill, .tokens = sub, .start_pos = c * kChunkTokens, .logits = Logits::Last});
            }
            on_ch_bb = tq::session_bytes(stack, 0);

            // Prepare Session 1 at position 1, then run mixed 32-row step: Session 0 21-row Prefill + Session 1 Decode.
            fs.reset(0);
            fs.reset(1);
            {
                const std::int32_t s1_id = 1;
                const std::int64_t s1_pos = 0;
                const Mode s1_mode = Mode::Decode;
                stack.run(Step{
                    .mode = Mode::Decode,
                    .tokens = std::span(&s1_seed_tok, 1),
                    .start_pos = 0,
                    .logits = Logits::None,
                    .sessions = std::span(&s1_id, 1),
                    .positions = std::span(&s1_pos, 1),
                    .modes = std::span(&s1_mode, 1)});
            }
            std::vector<std::int32_t> mix_toks = toks21;
            mix_toks.push_back(s1_dec_tok);
            std::vector<std::int32_t> mix_sess(22, 0);
            mix_sess[21] = 1;
            std::vector<std::int64_t> mix_pos(22, 0);
            for (int i = 0; i < 21; ++i) {
                mix_pos[static_cast<std::size_t>(i)] = i;
            }
            mix_pos[21] = 1;
            std::vector<Mode> mix_modes(22, Mode::Prefill);
            mix_modes[21] = Mode::Decode;
            std::vector<std::uint8_t> mix_lrows(22, 0);
            mix_lrows[21] = 1;
            stack.run(Step{
                .mode = Mode::Prefill,
                .tokens = mix_toks,
                .start_pos = 0,
                .logits = Logits::All,
                .sessions = mix_sess,
                .positions = mix_pos,
                .modes = mix_modes,
                .logit_rows = mix_lrows});
            const auto mls = stack.logits();
            on_mix_s1_logits.assign(mls.begin(), mls.end());
            on_mix_s1_bb = tq::session_bytes(stack, 1);
        }

        // LayerStack::open requires no other LayerStack alive on the device, so release shared_fill before opening off.
        release_shared_fill();

        tq::FullStack off(tq::FullStackOptions{
            .sessions = 2,
            .context_length = kContextLength,
            .chunk_tokens = kChunkTokens,
            .sweep_tokens = kSweepTokens,
            .drafter = &shared_drafter_gguf(),
            .drafter_fill = false,
            .replay = true});
        CHECK_FALSE(has_df_trace(off));
        CHECK(off.stack().memory().drafter_fill == 0);

        off.reset(0);
        off.stack().run(Step{.mode = Mode::Prefill, .tokens = toks64, .start_pos = 0, .logits = Logits::Last});
        const auto off_chunk_ls = off.stack().logits();
        const std::vector<float> off_chunk_logits(off_chunk_ls.begin(), off_chunk_ls.end());
        const tq::SessionBytes off_chunk_bb = tq::session_bytes(off.stack(), 0);
        const auto backbone_only = [](const tq::SessionBytes& s) {
            tq::SessionBytes out = s;
            namespace L = ttiom::models::qwen4::kv_layout;
            if (out.point.size() == L::kPointBytesDrafter) {
                out.point.resize(L::kPointBytes);
                out.rows.resize((out.rows.size() / L::kDrafterQsaLayers) * L::kQsaLayers);
            }
            return out;
        };
        const tq::SessionBytes on_chunk_bb_only = backbone_only(on_chunk_bb);
        CHECK(
            std::memcmp(on_chunk_logits.data(), off_chunk_logits.data(), on_chunk_logits.size() * sizeof(float)) == 0);
        CHECK(on_chunk_bb_only.rows == off_chunk_bb.rows);
        CHECK(on_chunk_bb_only.point == off_chunk_bb.point);

        // Check sweep == 2 chunks with drafter_fill = false too.
        {
            const std::vector<std::int32_t> toks_sw = make_tokens(kSweepTokens, 7);
            off.reset(0);
            off.stack().run(Step{.mode = Mode::Prefill, .tokens = toks_sw, .start_pos = 0, .logits = Logits::Last});
            const tq::SessionBytes sw_bb = tq::session_bytes(off.stack(), 0);
            off.reset(0);
            for (int c = 0; c < kSweepChunks; ++c) {
                const auto sub = std::span<const std::int32_t>(toks_sw).subspan(
                    static_cast<std::size_t>(c * kChunkTokens), kChunkTokens);
                off.stack().run(
                    Step{.mode = Mode::Prefill, .tokens = sub, .start_pos = c * kChunkTokens, .logits = Logits::Last});
            }
            const tq::SessionBytes ch_bb = tq::session_bytes(off.stack(), 0);
            const tq::SessionBytes on_sw_only = backbone_only(on_sw_bb);
            const tq::SessionBytes on_ch_only = backbone_only(on_ch_bb);
            if (const auto diff = tq::first_difference(sw_bb, ch_bb, ttiom::models::qwen4::kv_layout::kBfp8)) {
                MESSAGE("fill-off first_difference(sw_bb, ch_bb): " << *diff);
            }
            if (const auto diff = tq::first_difference(on_sw_only, sw_bb, ttiom::models::qwen4::kv_layout::kBfp8)) {
                MESSAGE("on_sw vs off_sw: " << *diff);
            }
            if (const auto diff = tq::first_difference(on_ch_only, ch_bb, ttiom::models::qwen4::kv_layout::kBfp8)) {
                MESSAGE("on_ch vs off_ch: " << *diff);
            }
            CHECK(sw_bb.rows == ch_bb.rows);
            CHECK(sw_bb.point == ch_bb.point);
            CHECK(on_sw_only.rows == sw_bb.rows);
            CHECK(on_ch_only.rows == ch_bb.rows);
        }

        off.reset(0);
        off.reset(1);
        {
            const std::int32_t s1_id = 1;
            const std::int64_t s1_pos = 0;
            const Mode s1_mode = Mode::Decode;
            off.stack().run(Step{
                .mode = Mode::Decode,
                .tokens = std::span(&s1_seed_tok, 1),
                .start_pos = 0,
                .logits = Logits::None,
                .sessions = std::span(&s1_id, 1),
                .positions = std::span(&s1_pos, 1),
                .modes = std::span(&s1_mode, 1)});
        }
        std::vector<std::int32_t> mix_toks = toks21;
        mix_toks.push_back(s1_dec_tok);
        std::vector<std::int32_t> mix_sess(22, 0);
        mix_sess[21] = 1;
        std::vector<std::int64_t> mix_pos(22, 0);
        for (int i = 0; i < 21; ++i) {
            mix_pos[static_cast<std::size_t>(i)] = i;
        }
        mix_pos[21] = 1;
        std::vector<Mode> mix_modes(22, Mode::Prefill);
        mix_modes[21] = Mode::Decode;
        std::vector<std::uint8_t> mix_lrows(22, 0);
        mix_lrows[21] = 1;
        off.stack().run(Step{
            .mode = Mode::Prefill,
            .tokens = mix_toks,
            .start_pos = 0,
            .logits = Logits::All,
            .sessions = mix_sess,
            .positions = mix_pos,
            .modes = mix_modes,
            .logit_rows = mix_lrows});
        const auto off_mls = off.stack().logits();
        const std::vector<float> off_mix_s1_logits(off_mls.begin(), off_mls.end());
        const tq::SessionBytes off_mix_s1_bb = tq::session_bytes(off.stack(), 1);
        const tq::SessionBytes on_mix_s1_only = backbone_only(on_mix_s1_bb);
        CHECK(
            std::memcmp(on_mix_s1_logits.data(), off_mix_s1_logits.data(), on_mix_s1_logits.size() * sizeof(float)) ==
            0);
        CHECK(on_mix_s1_only.rows == off_mix_s1_bb.rows);
        CHECK(on_mix_s1_only.point == off_mix_s1_bb.point);
    }

}  // TEST_SUITE("long")
