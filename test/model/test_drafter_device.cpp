// SPDX-License-Identifier: Apache-2.0

// 014-QW4-MTP/DRAFTER device tests (qwen4_drafter_device, label device):
//   - no-Drafter recipe isolation (throws logic_error, 0 drafter bytes, no D_* captures);
//   - bitwise (a) traced == eager, (b) 4-Session row independence, (c) split catch_up equivalence,
//     (d) tail save/restore across draft(k=3) + catch_up;
//   - no allocation / no buffer in trace transients over catch_up and draft at 1 and 4 Sessions;
//   - real MoeStep Usage Profile row 40 (+8 per MoE-running Drafter row, 0 heat change).

#include <doctest/doctest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <ttnn/graph/graph_consts.hpp>
#include <ttnn/graph/graph_processor.hpp>

#include "alloc_check.hpp"
#include "dense/points.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "full_stack.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/model.hpp"
#include "moe/testing.hpp"
#include "qsa_state_io.hpp"
#include "transients.hpp"
#include "ttiom/dense/drafter.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace dt = ttiom::dense::testing;
namespace td = ttiom::test::dense;
namespace tq = ttiom::test::qwen4;
using ttiom::GgufSet;
using ttiom::dense::CatchUp;
using ttiom::dense::Drafter;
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

bool bytes_equal(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<float> read_logits(ttiom::dense::LayerStack& stack, int row, int vocab) {
    std::vector<float> out(static_cast<std::size_t>(vocab));
    dt::read_drafter_logits(stack, row, out);
    return out;
}

q::QsaState& qsa_state_of(tq::FullStack& fs) {
    auto* qs = dynamic_cast<q::QsaState*>(fs.recipe().session_state().qsa.get());
    REQUIRE(qs != nullptr);
    return *qs;
}

// One 4-session FullStack with Drafter shared across the bitwise and allocation cases.
struct SharedDrafter {
    std::shared_ptr<td::AllocationLog> log;
    std::unique_ptr<tq::FullStack> fs;

    SharedDrafter() {
        log = td::AllocationLog::install(td::device());
        fs = std::make_unique<tq::FullStack>(tq::FullStackOptions{
            .sessions = 4,
            .context_length = 4096,
            .chunk_tokens = 32,
            .verify_rows = 4,
            .drafter = &shared_drafter_gguf(),
            .replay = true});
        log->mark_open_done();
    }
};

std::unique_ptr<SharedDrafter>& shared_drafter_slot() {
    static std::unique_ptr<SharedDrafter> s;
    static const bool registered = [] {
        td::before_device_close([] { shared_drafter_slot().reset(); });
        return true;
    }();
    (void)registered;
    return s;
}

SharedDrafter& shared_drafter() {
    auto& s = shared_drafter_slot();
    if (!s) {
        s = std::make_unique<SharedDrafter>();
    }
    return *s;
}

void reset_shared_drafter() { shared_drafter_slot().reset(); }

}  // namespace

TEST_CASE("drafter device: bitwise (a) traced replay equals eager for Drafts and logits") {
    auto& sd = shared_drafter();
    auto& fs = *sd.fs;
    const int vocab = fs.recipe().args().vocab_size;

    const std::vector<std::int32_t> prompt{100, 200, 300, 400};
    const std::vector<std::int32_t> next_tok{200, 300, 400, 500};
    const Step step{.mode = Mode::Prefill, .tokens = prompt, .start_pos = 0, .logits = Logits::None};
    const CatchUp cu{.session = 0, .first_row = 0, .rows = 4, .next_tokens = next_tok, .draft = true};
    const std::vector<int> sess{0};

    // Traced run.
    fs.reset(0);
    dt::set_replay(fs.stack(), true);
    fs.stack().run(step);
    fs.stack().drafter().catch_up(std::span(&cu, 1));
    const std::vector<float> logits_t1 = read_logits(fs.stack(), 0, vocab);
    std::vector<std::int32_t> drafts_t(3);
    fs.stack().drafter().draft(sess, 3, drafts_t);
    const std::vector<float> logits_t3 = read_logits(fs.stack(), 0, vocab);

    // Eager run.
    fs.reset(0);
    dt::set_replay(fs.stack(), false);
    fs.stack().run(step);
    fs.stack().drafter().catch_up(std::span(&cu, 1));
    const std::vector<float> logits_e1 = read_logits(fs.stack(), 0, vocab);
    std::vector<std::int32_t> drafts_e(3);
    fs.stack().drafter().draft(sess, 3, drafts_e);
    const std::vector<float> logits_e3 = read_logits(fs.stack(), 0, vocab);

    dt::set_replay(fs.stack(), true);
    CHECK(drafts_t == drafts_e);
    CHECK(bytes_equal(logits_t1, logits_e1));
    CHECK(bytes_equal(logits_t3, logits_e3));
}

TEST_CASE("drafter device: bitwise (b) 4-Session draft equals single-Session alone") {
    auto& sd = shared_drafter();
    auto& fs = *sd.fs;
    const int vocab = fs.recipe().args().vocab_size;

    const std::vector<std::int32_t> p2{701, 702, 703};
    const std::vector<std::int32_t> n2{702, 703, 704};

    // Session 2 alone.
    for (int s = 0; s < 4; ++s) {
        fs.reset(s);
    }
    const std::vector<std::int32_t> alone_s(3, 2);
    const std::vector<std::int64_t> alone_pos{0, 1, 2};
    const std::vector<Mode> alone_m(3, Mode::Prefill);
    fs.stack().run(Step{
        .mode = Mode::Prefill,
        .tokens = p2,
        .start_pos = 0,
        .logits = Logits::None,
        .sessions = alone_s,
        .positions = alone_pos,
        .modes = alone_m});
    const CatchUp cu_alone{.session = 2, .first_row = 0, .rows = 3, .next_tokens = n2, .draft = true};
    fs.stack().drafter().catch_up(std::span(&cu_alone, 1));
    std::vector<std::int32_t> d_alone(3);
    const std::vector<int> s2{2};
    fs.stack().drafter().draft(s2, 3, d_alone);
    const std::vector<float> logits_alone = read_logits(fs.stack(), 0, vocab);

    // 4 Sessions packed in one Backbone step: S0 (2 rows), S1 (1 row), S2 (3 rows at 3..5), S3 (2 rows).
    for (int s = 0; s < 4; ++s) {
        fs.reset(s);
    }
    const std::vector<std::int32_t> all_tok{10, 11, 20, 701, 702, 703, 40, 41};
    const std::vector<std::int32_t> all_sess{0, 0, 1, 2, 2, 2, 3, 3};
    const std::vector<std::int64_t> all_pos{0, 1, 0, 0, 1, 2, 0, 1};
    const std::vector<Mode> all_mode(8, Mode::Prefill);
    fs.stack().run(Step{
        .mode = Mode::Prefill,
        .tokens = all_tok,
        .start_pos = 0,
        .logits = Logits::None,
        .sessions = all_sess,
        .positions = all_pos,
        .modes = all_mode});
    const std::vector<std::int32_t> n0{11, 12}, n1{21}, n3{41, 42};
    const std::vector<CatchUp> parts{
        {.session = 0, .first_row = 0, .rows = 2, .next_tokens = n0, .draft = true},
        {.session = 1, .first_row = 2, .rows = 1, .next_tokens = n1, .draft = true},
        {.session = 2, .first_row = 3, .rows = 3, .next_tokens = n2, .draft = true},
        {.session = 3, .first_row = 6, .rows = 2, .next_tokens = n3, .draft = true}};
    fs.stack().drafter().catch_up(parts);
    const std::vector<int> all4{0, 1, 2, 3};
    std::vector<std::int32_t> d_all(12);
    fs.stack().drafter().draft(all4, 3, d_all);
    const std::vector<float> logits_batched = read_logits(fs.stack(), 2, vocab);

    const std::vector<std::int32_t> d_batched_s2(d_all.begin() + 6, d_all.begin() + 9);
    CHECK(d_batched_s2 == d_alone);
    CHECK(bytes_equal(logits_batched, logits_alone));
}

TEST_CASE("drafter device: bitwise (c) split catch_up equals single catch_up including QsaState") {
    auto& sd = shared_drafter();
    auto& fs = *sd.fs;
    const int vocab = fs.recipe().args().vocab_size;

    const std::vector<std::int32_t> tok{50, 51, 52, 53, 54, 55};
    const std::vector<std::int32_t> nxt{51, 52, 53, 54, 55, 56};
    const Step step{.mode = Mode::Prefill, .tokens = tok, .start_pos = 0, .logits = Logits::None};

    // Single call [0, 6).
    fs.reset(0);
    fs.stack().run(step);
    const CatchUp whole{.session = 0, .first_row = 0, .rows = 6, .next_tokens = nxt, .draft = true};
    fs.stack().drafter().catch_up(std::span(&whole, 1));
    std::vector<std::int32_t> d_whole(1);
    const std::vector<int> s0{0};
    fs.stack().drafter().draft(s0, 1, d_whole);
    const std::vector<float> logits_whole = read_logits(fs.stack(), 0, vocab);
    const auto kv_whole = tq::read_qsa_bytes(qsa_state_of(fs), q::kDrafterQsa, 0, 6);

    // Split into [0, 2) then [2, 6).
    fs.reset(0);
    fs.stack().run(step);
    const std::span<const std::int32_t> nxt_a(nxt.data(), 2);
    const std::span<const std::int32_t> nxt_b(nxt.data() + 2, 4);
    const CatchUp part_a{.session = 0, .first_row = 0, .rows = 2, .next_tokens = nxt_a, .draft = false};
    const CatchUp part_b{.session = 0, .first_row = 2, .rows = 4, .next_tokens = nxt_b, .draft = true};
    fs.stack().drafter().catch_up(std::span(&part_a, 1));
    fs.stack().drafter().catch_up(std::span(&part_b, 1));
    std::vector<std::int32_t> d_split(1);
    fs.stack().drafter().draft(s0, 1, d_split);
    const std::vector<float> logits_split = read_logits(fs.stack(), 0, vocab);
    const auto kv_split = tq::read_qsa_bytes(qsa_state_of(fs), q::kDrafterQsa, 0, 6);

    CHECK(d_split == d_whole);
    CHECK(bytes_equal(logits_split, logits_whole));
    CHECK(kv_split.k == kv_whole.k);
    CHECK(kv_split.v == kv_whole.v);
    CHECK(kv_split.pooled == kv_whole.pooled);
    CHECK(kv_split.tail == kv_whole.tail);
}

TEST_CASE("drafter device: bitwise (d) ring invariance across draft(k=3) + catch_up at verify_rows=4") {
    auto& sd = shared_drafter();
    auto& fs = *sd.fs;
    const int vocab = fs.recipe().args().vocab_size;
    const int T = qsa_state_of(fs).tail_slots();
    REQUIRE(T == 8);
    constexpr std::size_t kTailRowBytes = 128 * sizeof(float);

    // 7 rows (pos 0..6, last_pos % 4 == 2 so unpooled tail holds 4, 5, 6), then 3 rows (pos 7..9, closes block 1).
    const std::vector<std::int32_t> tok1{10, 11, 12, 13, 14, 15, 16};
    const std::vector<std::int32_t> nxt1{11, 12, 13, 14, 15, 16, 17};
    const std::vector<std::int32_t> tok2{17, 18, 19};
    const std::vector<std::int32_t> nxt2{18, 19, 20};
    const Step step1{.mode = Mode::Prefill, .tokens = tok1, .start_pos = 0, .logits = Logits::None};
    const Step step2{.mode = Mode::Prefill, .tokens = tok2, .start_pos = 7, .logits = Logits::None};
    const std::vector<int> s0{0};

    // Reference: never drafted.
    fs.reset(0);
    fs.stack().run(step1);
    const CatchUp cu1_ref{.session = 0, .first_row = 0, .rows = 7, .next_tokens = nxt1, .draft = false};
    fs.stack().drafter().catch_up(std::span(&cu1_ref, 1));
    fs.stack().run(step2);
    const CatchUp cu2{.session = 0, .first_row = 0, .rows = 3, .next_tokens = nxt2, .draft = true};
    fs.stack().drafter().catch_up(std::span(&cu2, 1));
    std::vector<std::int32_t> d_ref(1);
    fs.stack().drafter().draft(s0, 1, d_ref);
    const std::vector<float> logits_ref = read_logits(fs.stack(), 0, vocab);
    const auto kv_ref = tq::read_qsa_bytes(qsa_state_of(fs), q::kDrafterQsa, 0, 10);

    // With draft(k=3) in between (chain rows write scratch positions 7, 8 -> ring slots 7, 0; tail 4, 5, 6 untouched).
    fs.reset(0);
    fs.stack().run(step1);
    const CatchUp cu1_dft{.session = 0, .first_row = 0, .rows = 7, .next_tokens = nxt1, .draft = true};
    fs.stack().drafter().catch_up(std::span(&cu1_dft, 1));
    std::vector<std::int32_t> scratch_drafts(3);
    fs.stack().drafter().draft(s0, 3, scratch_drafts);
    fs.stack().run(step2);
    fs.stack().drafter().catch_up(std::span(&cu2, 1));
    std::vector<std::int32_t> d_after(1);
    fs.stack().drafter().draft(s0, 1, d_after);
    const std::vector<float> logits_after = read_logits(fs.stack(), 0, vocab);
    const auto kv_after = tq::read_qsa_bytes(qsa_state_of(fs), q::kDrafterQsa, 0, 10);

    CHECK(d_after == d_ref);
    CHECK(bytes_equal(logits_after, logits_ref));
    CHECK(kv_after.k == kv_ref.k);
    CHECK(kv_after.v == kv_ref.v);
    CHECK(kv_after.pooled == kv_ref.pooled);
    // Every true position in the ring window [10 - T, 10) has its ring slot p % T bitwise equal.
    for (int p = 10 - T; p < 10; ++p) {
        const std::size_t off = static_cast<std::size_t>(p % T) * kTailRowBytes;
        CHECK(std::memcmp(kv_after.tail.data() + off, kv_ref.tail.data() + off, kTailRowBytes) == 0);
    }
}

TEST_CASE("drafter device: no allocation or trace-transient overlap over catch_up and draft at 1 and 4 Sessions") {
    auto& sd = shared_drafter();
    auto& fs = *sd.fs;

    // 1 Session.
    fs.reset(0);
    const std::vector<std::int32_t> tok{100, 101, 102, 103};
    const std::vector<std::int32_t> nxt{101, 102, 103, 104};
    fs.stack().run(Step{.mode = Mode::Prefill, .tokens = tok, .start_pos = 0, .logits = Logits::None});
    const CatchUp cu{.session = 0, .first_row = 0, .rows = 4, .next_tokens = nxt, .draft = true};
    const std::vector<int> s0{0};
    std::vector<std::int32_t> out(3);
    td::expect_no_allocation(td::device(), [&] {
        fs.stack().drafter().catch_up(std::span(&cu, 1));
        fs.stack().drafter().draft(s0, 3, out);
    });
    const td::GraphPeak pk1 = td::graph_peak(td::device(), [&] {
        fs.stack().drafter().catch_up(std::span(&cu, 1));
        fs.stack().drafter().draft(s0, 3, out);
    });
    CHECK(pk1.buffer_allocations == 0);

    // 4 Sessions.
    for (int s = 0; s < 4; ++s) {
        fs.reset(s);
    }
    const std::vector<std::int32_t> all_tok{10, 20, 30, 40};
    const std::vector<std::int32_t> all_sess{0, 1, 2, 3};
    const std::vector<std::int64_t> all_pos{0, 0, 0, 0};
    const std::vector<Mode> all_m(4, Mode::Prefill);
    fs.stack().run(Step{
        .mode = Mode::Prefill,
        .tokens = all_tok,
        .start_pos = 0,
        .logits = Logits::None,
        .sessions = all_sess,
        .positions = all_pos,
        .modes = all_m});
    const std::vector<std::int32_t> n0{11}, n1{21}, n2{31}, n3{41};
    const std::vector<CatchUp> parts{
        {.session = 0, .first_row = 0, .rows = 1, .next_tokens = n0, .draft = true},
        {.session = 1, .first_row = 1, .rows = 1, .next_tokens = n1, .draft = true},
        {.session = 2, .first_row = 2, .rows = 1, .next_tokens = n2, .draft = true},
        {.session = 3, .first_row = 3, .rows = 1, .next_tokens = n3, .draft = true}};
    const std::vector<int> all4{0, 1, 2, 3};
    std::vector<std::int32_t> out4(12);
    td::expect_no_allocation(td::device(), [&] {
        fs.stack().drafter().catch_up(parts);
        fs.stack().drafter().draft(all4, 3, out4);
    });
    const td::GraphPeak pk4 = td::graph_peak(td::device(), [&] {
        fs.stack().drafter().catch_up(parts);
        fs.stack().drafter().draft(all4, 3, out4);
    });
    CHECK(pk4.buffer_allocations == 0);
    td::expect_no_buffer_in_transients(td::device(), *sd.log, dt::trace_ids(fs.stack()), dt::trace_stats(fs.stack()));
}

TEST_CASE("drafter device: bitwise (d) ring invariance across draft(k=15) + catch_up at verify_rows=16") {
    reset_shared_drafter();
    tq::FullStack fs(tq::FullStackOptions{
        .sessions = 1,
        .context_length = 4096,
        .chunk_tokens = 32,
        .verify_rows = 16,
        .drafter = &shared_drafter_gguf(),
        .replay = true});
    const int vocab = fs.recipe().args().vocab_size;
    const int T = qsa_state_of(fs).tail_slots();
    REQUIRE(T == 32);
    constexpr std::size_t kTailRowBytes = 128 * sizeof(float);

    // 7 rows (pos 0..6, last_pos % 4 == 2), draft(k=15) writes chain positions 7..20 (ring slots 7..20),
    // then step2 (pos 7..9, closing block 1 using preserved tail 4..6) and step3 (pos 10..20, covering all scratch).
    const std::vector<std::int32_t> tok1{10, 11, 12, 13, 14, 15, 16};
    const std::vector<std::int32_t> nxt1{11, 12, 13, 14, 15, 16, 17};
    const std::vector<std::int32_t> tok2{17, 18, 19};
    const std::vector<std::int32_t> nxt2{18, 19, 20};
    const std::vector<std::int32_t> tok3{20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30};
    const std::vector<std::int32_t> nxt3{21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
    const Step step1{.mode = Mode::Prefill, .tokens = tok1, .start_pos = 0, .logits = Logits::None};
    const Step step2{.mode = Mode::Prefill, .tokens = tok2, .start_pos = 7, .logits = Logits::None};
    const Step step3{.mode = Mode::Prefill, .tokens = tok3, .start_pos = 10, .logits = Logits::None};
    const std::vector<int> s0{0};

    fs.reset(0);
    fs.stack().run(step1);
    const CatchUp cu1_ref{.session = 0, .first_row = 0, .rows = 7, .next_tokens = nxt1, .draft = false};
    fs.stack().drafter().catch_up(std::span(&cu1_ref, 1));
    fs.stack().run(step2);
    const CatchUp cu2{.session = 0, .first_row = 0, .rows = 3, .next_tokens = nxt2, .draft = true};
    fs.stack().drafter().catch_up(std::span(&cu2, 1));
    std::vector<std::int32_t> d2_ref(1);
    fs.stack().drafter().draft(s0, 1, d2_ref);
    const std::vector<float> logits2_ref = read_logits(fs.stack(), 0, vocab);
    const auto kv2_ref = tq::read_qsa_bytes(qsa_state_of(fs), q::kDrafterQsa, 0, 10);
    fs.stack().run(step3);
    const CatchUp cu3{.session = 0, .first_row = 0, .rows = 11, .next_tokens = nxt3, .draft = true};
    fs.stack().drafter().catch_up(std::span(&cu3, 1));
    std::vector<std::int32_t> d3_ref(1);
    fs.stack().drafter().draft(s0, 1, d3_ref);
    const std::vector<float> logits3_ref = read_logits(fs.stack(), 0, vocab);
    const auto kv3_ref = tq::read_qsa_bytes(qsa_state_of(fs), q::kDrafterQsa, 0, 21);

    fs.reset(0);
    fs.stack().run(step1);
    const CatchUp cu1_dft{.session = 0, .first_row = 0, .rows = 7, .next_tokens = nxt1, .draft = true};
    fs.stack().drafter().catch_up(std::span(&cu1_dft, 1));
    std::vector<std::int32_t> scratch_drafts(15);
    fs.stack().drafter().draft(s0, 15, scratch_drafts);
    fs.stack().run(step2);
    fs.stack().drafter().catch_up(std::span(&cu2, 1));
    std::vector<std::int32_t> d2_after(1);
    fs.stack().drafter().draft(s0, 1, d2_after);
    const std::vector<float> logits2_after = read_logits(fs.stack(), 0, vocab);
    const auto kv2_after = tq::read_qsa_bytes(qsa_state_of(fs), q::kDrafterQsa, 0, 10);

    CHECK(d2_after == d2_ref);
    CHECK(bytes_equal(logits2_after, logits2_ref));
    for (int p = 0; p < 10; ++p) {
        const std::size_t off = static_cast<std::size_t>(p % T) * kTailRowBytes;
        CHECK(std::memcmp(kv2_after.tail.data() + off, kv2_ref.tail.data() + off, kTailRowBytes) == 0);
    }

    fs.stack().run(step3);
    fs.stack().drafter().catch_up(std::span(&cu3, 1));
    std::vector<std::int32_t> d3_after(1);
    fs.stack().drafter().draft(s0, 1, d3_after);
    const std::vector<float> logits3_after = read_logits(fs.stack(), 0, vocab);
    const auto kv3_after = tq::read_qsa_bytes(qsa_state_of(fs), q::kDrafterQsa, 0, 21);

    CHECK(d3_after == d3_ref);
    CHECK(bytes_equal(logits3_after, logits3_ref));
    CHECK(kv3_after.k == kv3_ref.k);
    CHECK(kv3_after.v == kv3_ref.v);
    CHECK(kv3_after.pooled == kv3_ref.pooled);
    for (int p = 0; p < 21; ++p) {
        const std::size_t off = static_cast<std::size_t>(p % T) * kTailRowBytes;
        CHECK(std::memcmp(kv3_after.tail.data() + off, kv3_ref.tail.data() + off, kTailRowBytes) == 0);
    }
}

TEST_CASE("drafter device: recipe without Drafter throws logic_error, allocates no Drafter buffer, captures no D_*") {
    tq::FullStack fs(tq::FullStackOptions{
        .sessions = 1,
        .context_length = 4096,
        .chunk_tokens = 32,
        .drafter_head_vocab = 98304,
        .drafter = nullptr,
        .replay = true});
    CHECK_THROWS_AS((void)fs.stack().drafter(), std::logic_error);
    CHECK(fs.stack().memory().drafter_weights == 0);
    CHECK(dt::drafter_head_vocab(fs.stack()) == static_cast<std::size_t>(fs.recipe().args().vocab_size));
    for (const auto& [id, bytes] : fs.traces().bytes) {
        CHECK(id.kind != SegmentId::Kind::D_A);
        CHECK(id.kind != SegmentId::Kind::D_B);
        CHECK(id.kind != SegmentId::Kind::D_H);
    }
}

namespace {

// Minimal all-Hot moe::Backend stub so MoeStep runs its real route / UsageProfile / Placement Policy logic
// alongside ZeroMoe without uploading 10,240 experts onto the device.
class StubHot final : public ttiom::moe::HotSeam {
public:
    std::uint64_t scan_bytes(int) const override { return 0; }
    std::uint64_t table_bytes(int) const override { return 0; }
    void allocate_scan(std::span<const std::uint16_t>, int) override {}
    int write_picks(int, int, std::span<const ttiom::HotPick>, int, std::uint64_t* = nullptr) override { return 0; }
    int variants(int) const override { return 1; }
    int variant(int) const override { return 0; }
    void enqueue(
        int, const ttiom::SlotTensors&, const ttnn::Tensor&, ttnn::Tensor&, int, int, const ttnn::Tensor*) override {}
};

class StubCold final : public ttiom::moe::ColdSeam {
public:
    void start(
        int,
        std::span<const float>,
        int,
        std::span<const ttiom::host::ColdPick>,
        std::span<float>,
        int,
        const ttiom::host::WaveReads&) override {}
    ttiom::host::JobTimes wait() override { return {}; }
};

class StubCache final : public ttiom::moe::CacheSeam {
public:
    int slot(int, int expert) const override { return expert; }
    const ttiom::SlotTensors& slots(int) const override { return empty_; }
    std::vector<ttiom::placement::Result> commit() override { return {}; }
    void apply(const ttiom::placement::Decisions&, std::span<const ttiom::cache::HostCopy>) override {}
    void pause_writes() override {}
    void resume_writes() override {}
    void start_initial_load(std::function<void(const ttiom::InitialLoadReport&)> done) override {
        if (done) {
            done({});
        }
    }
    void wait_initial_load() override {}
    void freeze() override {}
    ttiom::ExpertCache* real() override { return nullptr; }

private:
    ttiom::SlotTensors empty_;
};

class StubHost final : public ttiom::moe::HostSeam {
public:
    std::optional<ttiom::HostSlot> find(int, int) const override { return std::nullopt; }
    ttiom::HostCache::State state(const ttiom::HostSlot&) const override { return ttiom::HostCache::State::resident; }
    std::uint8_t flags(const ttiom::HostSlot&) const override { return 0; }
    bool failed(const ttiom::HostSlot&) const override { return false; }
    const std::atomic<bool>& landed(const ttiom::HostSlot&) const override { return landed_; }
    void demand(const ttiom::HostSlot&) override {}
    void set_hot(int, int, bool) override {}
    std::vector<ttiom::placement::Result> commit() override { return {}; }
    void set_heat(std::span<const float>) override {}
    void start_fill(
        std::span<const ttiom::placement::Prefetch>,
        std::function<void(const ttiom::HostCacheLoadReport&)> done) override {
        if (done) {
            done({});
        }
    }
    void wait_fill() override {}
    std::uint64_t offset(int, int) const override { return 0; }
    std::uint64_t size(int, int) const override { return 0; }
    void pin(const ttiom::HostSlot&) override {}
    void unpin(const ttiom::HostSlot&) override {}
    void touch(const ttiom::HostSlot&) override {}
    std::optional<ttiom::HostSlot> lease(int, int) override { return std::nullopt; }
    std::optional<ttiom::HostSlot> stream_slot(std::uint8_t) override { return std::nullopt; }
    void stream_head(const ttiom::HostSlot&) override {}
    ttiom::HostCache::Digest resident_digest() const override { return {}; }
    void end_stream(std::span<const ttiom::HostSlot>) override {}
    ttiom::reader::ReadRequest wave_read(const ttiom::HostSlot&, int, int) const override { return {}; }
    void end_waves(std::span<const std::pair<ttiom::HostSlot, ttiom::placement::ExpertRef>>) override {}
    std::span<const ttiom::placement::ExpertRef> transients() const override { return {}; }
    void check(const ttiom::placement::Decisions&) const override {}
    void apply(const ttiom::placement::Decisions&) override {}
    std::optional<ttiom::reader::ReadResult> demand_result(const ttiom::HostSlot&) override { return std::nullopt; }

private:
    std::atomic<bool> landed_{true};
};

class StubReader final : public ttiom::moe::ReaderSeam {
public:
    ttiom::reader::Ticket submit(ttiom::reader::ReadRequest) override { return {}; }
};

class StubDeviceWork final : public ttiom::moe::DeviceWork {
public:
    ttnn::Tensor& hot_sum(int, int) override { return empty_; }
    void zero_hot(int, int) override {}
    void write_cold(int, int, int, std::span<const float>) override {}
    void combine(int, int, ttnn::Tensor&) override {}
    void wait_device() override {}
    const ttnn::Tensor* slot_map() const override { return nullptr; }
    const ttnn::Tensor* eligibility() const override { return nullptr; }
    const ttnn::Tensor* picks_out() const override { return nullptr; }
    void write_slot_map_row(int, std::span<const std::uint16_t>) override {}
    void write_eligibility(std::span<const std::uint32_t>) override {}

private:
    ttnn::Tensor empty_;
};

class AllHotStubBackend final : public ttiom::moe::Backend {
public:
    explicit AllHotStubBackend(const ttiom::moe::MoeShape& shape) : shape_(shape) {}
    ttiom::placement::TraceDims dims() const override {
        return {
            .layers = static_cast<std::uint16_t>(shape_.backbone_layers),
            .experts = static_cast<std::uint16_t>(shape_.experts),
            .picks = static_cast<std::uint16_t>(shape_.k)};
    }
    std::unique_ptr<ttiom::moe::HotSeam> make_hot(int) override { return std::make_unique<StubHot>(); }
    std::unique_ptr<ttiom::moe::ColdSeam> make_cold(int) override { return std::make_unique<StubCold>(); }
    std::unique_ptr<ttiom::moe::DeviceWork> make_device_work(int, int, int) override {
        return std::make_unique<StubDeviceWork>();
    }
    ttiom::placement::CardBudget budgets() override {
        const std::uint64_t slot_b = 100;
        const std::uint64_t total =
            slot_b * static_cast<std::uint64_t>(shape_.backbone_layers) * static_cast<std::uint64_t>(shape_.experts);
        return {
            .cache_bytes = total,
            .slot_bytes = std::vector<std::uint64_t>(static_cast<std::size_t>(shape_.backbone_layers), slot_b)};
    }
    std::vector<ttiom::placement::Drive> drives() const override { return {}; }
    ttiom::placement::IoSnapshot io() override { return {}; }
    std::unique_ptr<ttiom::moe::CacheSeam> make_cache(const ttiom::placement::CardPlacement&) override {
        return std::make_unique<StubCache>();
    }
    std::unique_ptr<ttiom::DrafterExperts> make_drafter(const GgufSet&) override { return nullptr; }
    std::unique_ptr<ttiom::moe::ReaderSeam> make_reader() override { return std::make_unique<StubReader>(); }
    std::unique_ptr<ttiom::moe::HostSeam> make_host(const ttiom::placement::HostBudget&) override {
        return std::make_unique<StubHost>();
    }

private:
    ttiom::moe::MoeShape shape_;
};

class AccountingMoeHook final : public ttiom::dense::MoeHook {
public:
    AccountingMoeHook(const ttiom::moe::MoeShape& shape, const GgufSet& drafter) :
        profile_(ttiom::placement::UsageProfile::load(
            {.read_only = true,
             .shipped_only = false,
             .layers = static_cast<std::uint16_t>(shape.backbone_layers),
             .experts = static_cast<std::uint16_t>(shape.experts),
             .k = static_cast<std::uint32_t>(shape.k),
             .drafter_layers = 1})) {
        auto policy = ttiom::placement::make_policy(ttiom::placement::Config{});
        policy_ = policy.get();
        ttiom::MoeOptions opt;
        opt.drafter = &drafter;
        step_ = ttiom::moe::testing::make(
            std::make_unique<AllHotStubBackend>(shape), shape, std::move(policy), profile_, nullptr, opt);
    }

    void prepare(const ttiom::dense::Context& ctx) override {
        zero_.prepare(ctx);
        ttiom::moe::testing::prepare(*step_, 32, 32);
    }
    int variants(int layer) const override { return step_->variants(layer); }
    void begin(const Step& s) override { step_->begin(s); }
    int route(const ttiom::dense::MoeInput& in) override { return step_->route(in); }
    void hot(const ttiom::dense::MoeDeviceInput&) override {}
    void cold(const ttiom::dense::MoeInput&) override {}
    void cold_sum(const ttiom::dense::MoeInput&) override {}
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override { zero_.combine(in, out); }
    void end(const Step& s) override { step_->end(s); }

    const ttiom::placement::UsageProfile& profile() const { return profile_; }
    const ttiom::placement::Policy& policy() const { return *policy_; }

private:
    tq::ZeroMoe zero_;
    ttiom::placement::UsageProfile profile_;
    const ttiom::placement::Policy* policy_ = nullptr;
    std::unique_ptr<ttiom::MoeStep> step_;
};

std::uint64_t sum_u64(std::span<const std::uint64_t> s) {
    return std::accumulate(s.begin(), s.end(), std::uint64_t{0});
}

std::vector<std::uint64_t> snapshot_backbone_counts(const ttiom::placement::UsageProfile& p) {
    std::vector<std::uint64_t> out;
    out.reserve(static_cast<std::size_t>(p.layers()) * static_cast<std::size_t>(p.experts()));
    for (std::uint16_t l = 0; l < p.layers(); ++l) {
        const auto c = p.counts(l);
        out.insert(out.end(), c.begin(), c.end());
    }
    return out;
}

}  // namespace

TEST_CASE(
    "drafter device: Usage Profile row 40 increases by 8 per MoE-running row; Backbone & Placement heat unchanged") {
    reset_shared_drafter();
    std::unique_ptr<AccountingMoeHook> hook;
    tq::FullStack fs(tq::FullStackOptions{
        .sessions = 1,
        .context_length = 4096,
        .chunk_tokens = 32,
        .drafter = &shared_drafter_gguf(),
        .replay = true,
        .moe = [&](const GgufSet& gguf) -> ttiom::dense::MoeHook& {
            const ttiom::moe::MoeShape shape = q::moe_shape(q::Qwen4Args::from_gguf(gguf), 1);
            hook = std::make_unique<AccountingMoeHook>(shape, shared_drafter_gguf());
            return *hook;
        }});

    fs.reset(0);
    const std::vector<std::int32_t> tok{100, 101, 102, 103, 104};
    const std::vector<std::int32_t> nxt{101, 102, 103, 104, 105};
    fs.stack().run(Step{.mode = Mode::Prefill, .tokens = tok, .start_pos = 0, .logits = Logits::None});

    const auto& prof = hook->profile();
    const auto& pol = hook->policy();
    const auto drafter_layer = prof.layers();  // 40
    REQUIRE(drafter_layer == 40);
    const std::vector<float> heat_before(pol.heat().begin(), pol.heat().end());
    REQUIRE(!heat_before.empty());
    const std::vector<std::uint64_t> backbone_before = snapshot_backbone_counts(prof);
    const std::uint64_t base40 = sum_u64(prof.counts(drafter_layer));

    // 1) Multi-row catch_up with draft = false: zero MoE rows -> +0 on row 40, Backbone & heat unchanged.
    const std::span<const std::int32_t> nxt_a(nxt.data(), 2);
    const CatchUp cu_nodraft{.session = 0, .first_row = 0, .rows = 2, .next_tokens = nxt_a, .draft = false};
    fs.stack().drafter().catch_up(std::span(&cu_nodraft, 1));
    CHECK(sum_u64(prof.counts(drafter_layer)) - base40 == 0);
    CHECK(snapshot_backbone_counts(prof) == backbone_before);
    CHECK(bytes_equal(pol.heat(), heat_before));

    // 2) Multi-row catch_up with draft = true (3 rows): only last row runs MoE -> +8 on row 40.
    const std::span<const std::int32_t> nxt_b(nxt.data() + 2, 3);
    const CatchUp cu_draft{.session = 0, .first_row = 2, .rows = 3, .next_tokens = nxt_b, .draft = true};
    fs.stack().drafter().catch_up(std::span(&cu_draft, 1));
    CHECK(sum_u64(prof.counts(drafter_layer)) - base40 == 8);
    CHECK(snapshot_backbone_counts(prof) == backbone_before);
    CHECK(bytes_equal(pol.heat(), heat_before));

    // 3) draft(k = 3): 2 chain rows (steps 2 and 3) -> +16 on row 40 (total +24).
    const std::vector<int> s0{0};
    std::vector<std::int32_t> drafts(3);
    fs.stack().drafter().draft(s0, 3, drafts);
    CHECK(sum_u64(prof.counts(drafter_layer)) - base40 == 24);
    CHECK(snapshot_backbone_counts(prof) == backbone_before);
    CHECK(bytes_equal(pol.heat(), heat_before));
}

TEST_CASE("drafter device: prefix head matches full-head argmax over prefix chunks bitwise") {
    const auto host_argmax = [](std::span<const float> logits) -> std::int32_t {
        std::size_t best = 0;
        for (std::size_t i = 1; i < logits.size(); ++i) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        return static_cast<std::int32_t>(best);
    };

    const std::vector<std::int32_t> prompt{100, 200, 300, 400};
    const std::vector<std::int32_t> next_tok{200, 300, 400, 500};
    const Step step{.mode = Mode::Prefill, .tokens = prompt, .start_pos = 0, .logits = Logits::None};
    const CatchUp cu{.session = 0, .first_row = 0, .rows = 4, .next_tokens = next_tok, .draft = true};
    const std::vector<int> s0{0};
    constexpr int kPrefixVocab = 98304;

    std::size_t dv = 0;
    std::vector<float> pref_logits_0;
    std::vector<float> pref_logits_2;
    std::vector<std::int32_t> pref_drafts(3);

    {
        reset_shared_drafter();
        tq::FullStack pf(tq::FullStackOptions{
            .sessions = 1,
            .context_length = 4096,
            .chunk_tokens = 32,
            .verify_rows = 4,
            .drafter_head_vocab = kPrefixVocab,
            .drafter = &shared_drafter_gguf(),
            .replay = true});
        const int vocab = pf.recipe().args().vocab_size;
        dv = dt::drafter_head_vocab(pf.stack());
        REQUIRE(dv >= static_cast<std::size_t>(kPrefixVocab));
        REQUIRE(dv < static_cast<std::size_t>(vocab));

        pf.reset(0);
        pf.stack().run(step);
        pf.stack().drafter().catch_up(std::span(&cu, 1));
        pref_logits_0 = read_logits(pf.stack(), 0, static_cast<int>(dv));

        pf.stack().drafter().draft(s0, 3, pref_drafts);
        pref_logits_2 = read_logits(pf.stack(), 0, static_cast<int>(dv));

        for (const std::int32_t tok : pref_drafts) {
            CHECK(tok >= 0);
            CHECK(static_cast<std::size_t>(tok) < dv);
        }

        // Zero step-time allocations with prefix active.
        td::expect_no_allocation(td::device(), [&] {
            pf.stack().drafter().catch_up(std::span(&cu, 1));
            pf.stack().drafter().draft(s0, 3, pref_drafts);
        });
    }

    // Reuse shared_drafter() (drafter_head_vocab = 0) as the full-head reference. Run eagerly because
    // prior FullStack destructors (including pf above) call device.clear_program_cache(), invalidating
    // shared_drafter()'s captured traces (bitwise (a) already verified eager == traced).
    auto& full = *shared_drafter().fs;
    const int vocab = full.recipe().args().vocab_size;
    CHECK(dt::drafter_head_vocab(full.stack()) == static_cast<std::size_t>(vocab));
    dt::set_replay(full.stack(), false);

    full.reset(0);
    full.stack().run(step);
    full.stack().drafter().catch_up(std::span(&cu, 1));
    const std::vector<float> full_logits_0 = read_logits(full.stack(), 0, vocab);

    CHECK(bytes_equal(pref_logits_0, std::span(full_logits_0).first(dv)));
    CHECK(pref_drafts[0] == host_argmax(std::span(full_logits_0).first(dv)));

    // Feed pref_drafts[0..1] into the full-head stack to verify chained Draft 2 logits and argmax bitwise.
    const std::vector<std::int32_t> chain{pref_drafts[0], pref_drafts[1]};
    full.reset(0);
    full.stack().run(step);
    full.stack().drafter().catch_up(std::span(&cu, 1));
    dt::set_drafter_chain_tokens(full.stack(), chain);
    std::vector<std::int32_t> full_chained(3);
    full.stack().drafter().draft(s0, 3, full_chained);
    dt::set_drafter_chain_tokens(full.stack(), {});
    const std::vector<float> full_logits_2 = read_logits(full.stack(), 0, vocab);
    dt::set_replay(full.stack(), true);

    CHECK(bytes_equal(pref_logits_2, std::span(full_logits_2).first(dv)));
    CHECK(pref_drafts[2] == host_argmax(std::span(full_logits_2).first(dv)));
}

TEST_CASE("drafter device: fused GR invariants (288/256-col weights, <=4 ops/site, M_live, unfused fallback)") {
    namespace graph = ttnn::graph;
    const auto count_ops = [&](const std::function<void()>& fn) {
        struct Counts {
            int gr_write_norm = 0;
            int gr_down = 0;
            int gr_up_mix = 0;
            int hc_pre = 0;
            int hc_post = 0;
        } c{};
        nlohmann::json trace;
        {
            graph::ScopedGraphCapture capture(graph::GraphProcessor::RunMode::NORMAL);
            fn();
            tt::tt_metal::distributed::Finish(td::device().mesh_command_queue(0));
            trace = capture.end_graph_capture();
        }
        for (const auto& node : trace) {
            if (!node.contains(graph::kNodeType) || node[graph::kNodeType] != graph::kNodeFunctionStart) {
                continue;
            }
            const auto& params = node[graph::kParams];
            if (!params.contains(graph::kName) || !params[graph::kName].is_string()) {
                continue;
            }
            const std::string name = params[graph::kName].get<std::string>();
            if (name.find("GrWriteNorm") != std::string::npos) {
                ++c.gr_write_norm;
            } else if (name.find("GrDown") != std::string::npos) {
                ++c.gr_down;
            } else if (name.find("GrUpMix") != std::string::npos) {
                ++c.gr_up_mix;
            } else if (name.find("HcPre") != std::string::npos) {
                ++c.hc_pre;
            } else if (name.find("HcPost") != std::string::npos) {
                ++c.hc_post;
            }
        }
        return c;
    };

    auto& sd = shared_drafter();
    auto& fs = *sd.fs;
    REQUIRE(fs.recipe().gr_fused());
    const int vocab = fs.recipe().args().vocab_size;
    const int D = fs.recipe().args().num_hidden_layers;

    // (b) Drafter GR weight buffer sizes (288-col blk.40, 256-col mtp hc_head, bank-order up).
    const ttiom::dense::Weights* fdw = fs.recipe().drafter_weights();
    REQUIRE(fdw != nullptr);
    constexpr std::size_t kK = 8192U;
    constexpr std::size_t kDown288Bytes = kK * 288U * 2U;
    constexpr std::size_t kDown256Bytes = kK * 256U * 2U;
    constexpr std::size_t kUpBytes = 256U * kK * 2U;
    CHECK(fdw->at(D, "attn_hyper_connection.down_inject.weight").buffer()->size() == kDown288Bytes);
    CHECK(fdw->at(D, "mlp_hyper_connection.down_inject.weight").buffer()->size() == kDown288Bytes);
    CHECK(fdw->at(D, "attn_hyper_connection.input_mix_weight_up.weight").buffer()->size() == kUpBytes);
    CHECK(fdw->at(D, "mlp_hyper_connection.input_mix_weight_up.weight").buffer()->size() == kUpBytes);
    CHECK(fdw->top("mtp.hyper_connection_mixer.input_mix_weight_down.weight").buffer()->size() == kDown256Bytes);
    CHECK(fdw->top("mtp.hyper_connection_mixer.input_mix_weight_up.weight").buffer()->size() == kUpBytes);

    // (a) Fused Drafter GR op counts on eager catch_up (D_A attn + D_A ffn + D_H ffn+hc_head = 3 sites * 3 ops).
    dt::set_replay(fs.stack(), false);
    const std::vector<std::int32_t> prompt{100, 200, 300, 400};
    const std::vector<std::int32_t> next_tok{200, 300, 400, 500};
    const Step step4{.mode = Mode::Prefill, .tokens = prompt, .start_pos = 0, .logits = Logits::None};
    const CatchUp cu4{.session = 0, .first_row = 0, .rows = 4, .next_tokens = next_tok, .draft = true};
    fs.reset(0);
    fs.stack().run(step4);
    const auto fused_cu_ops = count_ops([&] { fs.stack().drafter().catch_up(std::span(&cu4, 1)); });
    const std::vector<float> logits_cu4_ref = read_logits(fs.stack(), 0, vocab);
    CHECK(fused_cu_ops.gr_write_norm == 3);
    CHECK(fused_cu_ops.gr_down == 3);
    CHECK(fused_cu_ops.gr_up_mix == 3);
    CHECK(fused_cu_ops.hc_pre == 0);
    CHECK(fused_cu_ops.hc_post == 0);

    // (a2) Read-only PointSink with preserves_fused_path() == true keeps DrafterProgram::segment_h fused
    //      (3 gr_write_norm ops, no ffn_combine) and produces bitwise-identical logits to points == nullptr.
    {
        struct ReadOnlyFusedSink final : ttiom::dense::PointSink {
            void step_begin(const Step&) override {}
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
        struct SinkGuard {
            ttiom::dense::LayerStack& stack;
            SinkGuard(ttiom::dense::LayerStack& s, ttiom::dense::PointSink* p) : stack(s) { stack.set_point_sink(p); }
            ~SinkGuard() { stack.set_point_sink(nullptr); }
        };
        ReadOnlyFusedSink fused_sink;
        fs.reset(0);
        fs.stack().run(step4);
        const auto probed_cu_ops = [&] {
            const SinkGuard guard(fs.stack(), &fused_sink);
            return count_ops([&] { fs.stack().drafter().catch_up(std::span(&cu4, 1)); });
        }();
        const std::vector<float> logits_cu4_probed = read_logits(fs.stack(), 0, vocab);
        CHECK(probed_cu_ops.gr_write_norm == 3);
        CHECK(probed_cu_ops.gr_down == 3);
        CHECK(probed_cu_ops.gr_up_mix == 3);
        CHECK(probed_cu_ops.hc_pre == 0);
        CHECK(probed_cu_ops.hc_post == 0);
        CHECK_FALSE(fused_sink.saw_ffn_y);
        CHECK(bytes_equal(logits_cu4_probed, logits_cu4_ref));
    }

    // (c) M_live = 1 vs M_live = 4 vs M_live = 6 (> 4 fallback, shifted first_row): bitwise identical live-row logits.
    const std::vector<std::int32_t> tok1{100};
    const std::vector<std::int32_t> nxt1{200};
    fs.reset(0);
    fs.stack().run(Step{.mode = Mode::Prefill, .tokens = tok1, .start_pos = 0, .logits = Logits::None});
    const CatchUp cu1{.session = 0, .first_row = 0, .rows = 1, .next_tokens = nxt1, .draft = true};
    fs.stack().drafter().catch_up(std::span(&cu1, 1));
    const std::vector<float> logits_m1 = read_logits(fs.stack(), 0, vocab);

    // Pack session 0 at row 0 (M_live = 4: 4 sessions, 1 row each) and at row 5 (M_live = 6 > 4, shifted first_row).
    for (int s = 0; s < 4; ++s) {
        fs.reset(s);
    }
    const std::vector<std::int32_t> tok_m4{100, 11, 21, 31};
    const std::vector<std::int32_t> sess_m4{0, 1, 2, 3};
    const std::vector<std::int64_t> pos_m4{0, 0, 0, 0};
    const std::vector<Mode> mode_m4(4, Mode::Prefill);
    fs.stack().run(Step{
        .mode = Mode::Prefill,
        .tokens = tok_m4,
        .start_pos = 0,
        .logits = Logits::None,
        .sessions = sess_m4,
        .positions = pos_m4,
        .modes = mode_m4});
    const std::vector<std::int32_t> nxt_a{12}, nxt_b{22}, nxt_c{32};
    const std::vector<CatchUp> parts_m4{
        {.session = 0, .first_row = 0, .rows = 1, .next_tokens = nxt1, .draft = true},
        {.session = 1, .first_row = 1, .rows = 1, .next_tokens = nxt_a, .draft = true},
        {.session = 2, .first_row = 2, .rows = 1, .next_tokens = nxt_b, .draft = true},
        {.session = 3, .first_row = 3, .rows = 1, .next_tokens = nxt_c, .draft = true}};
    fs.stack().drafter().catch_up(parts_m4);
    const std::vector<float> logits_m4 = read_logits(fs.stack(), 0, vocab);
    CHECK(bytes_equal(logits_m4, logits_m1));

    for (int s = 0; s < 4; ++s) {
        fs.reset(s);
    }
    const std::vector<std::int32_t> tok_m6{11, 12, 13, 14, 15, 100};
    const std::vector<std::int32_t> sess_m6{1, 1, 1, 1, 1, 0};
    const std::vector<std::int64_t> pos_m6{0, 1, 2, 3, 4, 0};
    const std::vector<Mode> mode_m6(6, Mode::Prefill);
    fs.stack().run(Step{
        .mode = Mode::Prefill,
        .tokens = tok_m6,
        .start_pos = 0,
        .logits = Logits::None,
        .sessions = sess_m6,
        .positions = pos_m6,
        .modes = mode_m6});
    const CatchUp cu_shifted{.session = 0, .first_row = 5, .rows = 1, .next_tokens = nxt1, .draft = true};
    fs.stack().drafter().catch_up(std::span(&cu_shifted, 1));
    const std::vector<float> logits_m6 = read_logits(fs.stack(), 0, vocab);
    CHECK(bytes_equal(logits_m6, logits_m1));

    // (d) Unfused fallback (qwen4.gr.fused = false): zero second copy vs fused, runs unfused GR stages cleanly.
    const std::size_t fused_dw_count = fdw->size();
    {
        tq::FullStack unfused(tq::FullStackOptions{
            .sessions = 1,
            .context_length = 4096,
            .chunk_tokens = 32,
            .verify_rows = 4,
            .gr_fused = false,
            .drafter = &shared_drafter_gguf(),
            .replay = false});
        REQUIRE_FALSE(unfused.recipe().gr_fused());
        const ttiom::dense::Weights* udw = unfused.recipe().drafter_weights();
        REQUIRE(udw != nullptr);
        CHECK(udw->size() == fused_dw_count);
        CHECK(udw->at(D, "attn_hyper_connection.down_inject.weight").buffer()->size() > kDown288Bytes);

        unfused.reset(0);
        unfused.stack().run(step4);
        const auto unfused_cu_ops = count_ops([&] { unfused.stack().drafter().catch_up(std::span(&cu4, 1)); });
        CHECK(unfused_cu_ops.gr_write_norm == 0);
        CHECK(unfused_cu_ops.gr_down == 0);
        CHECK(unfused_cu_ops.gr_up_mix == 0);
        CHECK(unfused_cu_ops.hc_pre == 3);
        CHECK(unfused_cu_ops.hc_post == 2);

        const std::vector<int> s0{0};
        std::vector<std::int32_t> drafts_u(3);
        unfused.stack().drafter().draft(s0, 3, drafts_u);
        for (const std::int32_t tok : drafts_u) {
            CHECK(tok >= 0);
            CHECK(tok < vocab);
        }
    }
    dt::set_replay(fs.stack(), true);
}
