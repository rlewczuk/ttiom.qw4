// SPDX-License-Identifier: Apache-2.0

// 014-QW4-MTP/DRAFTER device tests (qwen4_drafter_device, label device):
//   - no-Drafter recipe isolation (throws logic_error, 0 drafter bytes, no D_* captures);
//   - bitwise (a) traced == eager, (b) 4-Session row independence, (c) split catch_up equivalence,
//     (d) tail save/restore across draft(k=3) + catch_up;
//   - no allocation / no buffer in trace transients over catch_up and draft at 1 and 4 Sessions;
//   - real MoeStep Usage Profile row 40 (+8 per MoE-running Drafter row, 0 heat change).

#include <doctest/doctest.h>

#include <array>
#include <bit>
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
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "dense/points.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "full_stack.hpp"
#include "model/dense/drafter.hpp"
#include "model/dense/head.hpp"
#include "model/dense/program.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/model.hpp"
#include "moe/testing.hpp"
#include "qsa_state_io.hpp"
#include "test_paths.hpp"
#include "transients.hpp"
#include "ttiom/dense/drafter.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/moe/drafter_experts.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/ops/bfp8_slot_matmul.hpp"
#include "ttiom/perf/breakdown.hpp"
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

// Defined beside the fast-path fixture below; keeps the two full-stack fixtures mutually exclusive.
void reset_fast_drafter();

// One 4-session FullStack with Drafter (verify_rows = 16, T = 32) shared across the bitwise and allocation cases.
struct SharedDrafter {
    std::shared_ptr<td::AllocationLog> log;
    std::unique_ptr<tq::FullStack> fs;

    SharedDrafter() {
        log = td::AllocationLog::install(td::device());
        fs = std::make_unique<tq::FullStack>(tq::FullStackOptions{
            .sessions = 4,
            .context_length = 4096,
            .chunk_tokens = 32,
            .verify_rows = 16,
            .drafter = &shared_drafter_gguf(),
            .replay = true});
        log->mark_open_done();
    }
};

struct GrOpCounts {
    int gr_write_norm = 0;
    int gr_read = 0;
    int gr_down = 0;
    int gr_up_mix = 0;
    int hc_pre = 0;
    int hc_post = 0;
};

GrOpCounts count_gr_ops(const std::function<void()>& fn) {
    namespace graph = ttnn::graph;
    GrOpCounts c{};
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
        } else if (name.find("GrRead") != std::string::npos) {
            ++c.gr_read;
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
}

std::size_t& recorded_fused_drafter_weight_count() {
    static std::size_t n = 0;
    return n;
}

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
        reset_fast_drafter();
        s = std::make_unique<SharedDrafter>();
    }
    return *s;
}

void reset_shared_drafter() { shared_drafter_slot().reset(); }

}  // namespace

// No-Drafter 40-layer FullStack isolation (throws logic_error, 0 drafter_weights, vocab_size head, no D_A/D_B/D_H)
// is checked on qwen4_trace's already-open no-Drafter FullStack ("Capture: no-Drafter stack...").
TEST_CASE("drafter device: fill-off allocates 0 drafter_fill bytes and captures no D_F trace") {
    auto& sd = shared_drafter();
    auto& fs = *sd.fs;
    CHECK(fs.stack().memory().drafter_fill == 0);
    for (const auto& [id, bytes] : fs.traces().bytes) {
        CHECK(id.kind != SegmentId::Kind::D_F);
    }
}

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

TEST_CASE("drafter device: bitwise (d) ring invariance across draft(k=15) + catch_up at verify_rows=16") {
    auto& sd = shared_drafter();
    auto& fs = *sd.fs;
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

TEST_CASE("drafter device: fused GR invariants (288/256-col weights, <=4 ops/site, M_live)") {
    auto& sd = shared_drafter();
    auto& fs = *sd.fs;
    REQUIRE(fs.recipe().gr_fused());
    const int vocab = fs.recipe().args().vocab_size;
    const int D = fs.recipe().args().num_hidden_layers;

    // (b) Drafter GR weight buffer sizes (288-col blk.40, 256-col mtp hc_head, bank-order up).
    const ttiom::dense::Weights* fdw = fs.recipe().drafter_weights();
    REQUIRE(fdw != nullptr);
    recorded_fused_drafter_weight_count() = fdw->size();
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

    // (a) Fused Drafter GR op counts on eager catch_up (D_A attn NormOnly + D_A fused write_attn+read_ffn +
    //     D_H ffn write + hc_head read = 2 gr_write_norm + 3 gr_read).
    dt::set_replay(fs.stack(), false);
    const std::vector<std::int32_t> prompt{100, 200, 300, 400};
    const std::vector<std::int32_t> next_tok{200, 300, 400, 500};
    const Step step4{.mode = Mode::Prefill, .tokens = prompt, .start_pos = 0, .logits = Logits::None};
    const CatchUp cu4{.session = 0, .first_row = 0, .rows = 4, .next_tokens = next_tok, .draft = true};
    fs.reset(0);
    fs.stack().run(step4);
    const auto fused_cu_ops = count_gr_ops([&] { fs.stack().drafter().catch_up(std::span(&cu4, 1)); });
    const std::vector<float> logits_cu4_ref = read_logits(fs.stack(), 0, vocab);
    CHECK(fused_cu_ops.gr_write_norm == 2);
    CHECK(fused_cu_ops.gr_read == 3);
    CHECK(fused_cu_ops.gr_down == 0);
    CHECK(fused_cu_ops.gr_up_mix == 0);
    CHECK(fused_cu_ops.hc_pre == 0);
    CHECK(fused_cu_ops.hc_post == 0);

    // (a2) Read-only PointSink with preserves_fused_path() == true keeps DrafterProgram::segment_h fused
    //      (2 gr_write_norm ops, no ffn_combine) and produces bitwise-identical logits to points == nullptr.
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
            return count_gr_ops([&] { fs.stack().drafter().catch_up(std::span(&cu4, 1)); });
        }();
        const std::vector<float> logits_cu4_probed = read_logits(fs.stack(), 0, vocab);
        CHECK(probed_cu_ops.gr_write_norm == 2);
        CHECK(probed_cu_ops.gr_read == 3);
        CHECK(probed_cu_ops.gr_down == 0);
        CHECK(probed_cu_ops.gr_up_mix == 0);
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
    dt::set_replay(fs.stack(), true);
}

TEST_CASE("drafter device: prefix head chunk sizing matches lm_head chunks") {
    auto& full = *shared_drafter().fs;
    const int vocab = full.recipe().args().vocab_size;
    CHECK(dt::drafter_head_vocab(full.stack()) == static_cast<std::size_t>(vocab));

    const auto head_chunks = full.recipe().weights().top_chunks("lm_head.weight");
    REQUIRE(!head_chunks.empty());
    const std::size_t chunk_vocab = head_chunks.front().padded_shape()[-1];
    constexpr int kPrefixVocab = 98304;
    const std::size_t pref_chunks = q::drafter_head_chunks(kPrefixVocab, head_chunks.size(), chunk_vocab);
    const std::size_t dv_expected = pref_chunks == head_chunks.size()
                                        ? static_cast<std::size_t>(vocab)
                                        : std::min(static_cast<std::size_t>(vocab), pref_chunks * chunk_vocab);
    CHECK(pref_chunks < head_chunks.size());
    CHECK(dv_expected >= static_cast<std::size_t>(kPrefixVocab));
    CHECK(dv_expected < static_cast<std::size_t>(vocab));
}

TEST_CASE("drafter device: unfused GR fallback (qwen4.gr.fused = false) runs cleanly with zero second copy") {
    // Uses a 1-layer Recipe + Program + DrafterProgram instead of a 40-layer FullStack to avoid 39 redundant layers.
    reset_shared_drafter();
    reset_fast_drafter();
    const GgufSet model_gguf(ttiom::test::require_path("TTIOM_MODEL"));
    const q::Qwen4Args args = q::Qwen4Args::from_gguf(model_gguf);
    const int vocab = args.vocab_size;
    const int D = args.num_hidden_layers;
    constexpr std::size_t kK = 8192U;
    constexpr std::size_t kDown288Bytes = kK * 288U * 2U;

    ttiom::dense::Config cfg{
        .context_length = 4096,
        .chunk_tokens = 32,
        .sessions = 1,
        .fp32 = "hc,qsa,indexer,router",
        .kv_format = "bfp8_b",
        .gr_fused = false,
        .verify_rows = 4};
    q::RecipeOptions ropt{
        .layers = std::vector<int>{39}, .top = true, .allocate_state = true, .drafter = &shared_drafter_gguf()};
    q::Recipe recipe(model_gguf, cfg, q::Precision::parse(cfg.fp32), std::move(ropt));
    ttiom::dense::Context ctx{
        .device = td::device(),
        .decode_rows = 32,
        .chunk_tokens = 32,
        .upload = {},
        .upload_sharded = {},
        .sweep_tokens = 32,
        .engram_layers = {},
        .gguf = &model_gguf};
    ttiom::dense::MemoryReport mem;
    recipe.load(ctx, mem);

    REQUIRE_FALSE(recipe.gr_fused());
    const ttiom::dense::Weights* udw = recipe.drafter_weights();
    REQUIRE(udw != nullptr);
    CHECK(udw->size() > 0);
    if (recorded_fused_drafter_weight_count() > 0) {
        CHECK(udw->size() == recorded_fused_drafter_weight_count());
    }
    CHECK(udw->at(D, "attn_hyper_connection.down_inject.weight").buffer()->size() > kDown288Bytes);

    tq::ZeroMoe zero_moe;
    zero_moe.prepare(ctx);
    ttiom::dense::ShapeEnv env{.device = td::device(), .R = 32, .config = cfg, .rows = 4, .step = 1};
    q::Program backbone(env, recipe);
    q::DrafterProgram drafter(env, recipe, backbone);
    ttiom::dense::SegmentHooks hooks(zero_moe, nullptr, env, backbone, recipe.engram_layers());

    // Zero-fill e0 and backbone.streams so Drafter reads deterministic finite inputs.
    ttnn::copy(
        ttnn::zeros(
            drafter.e0().logical_shape(),
            drafter.e0().dtype(),
            drafter.e0().layout(),
            std::ref(td::device()),
            tt::tt_metal::MemoryConfig{}),
        drafter.e0());
    ttnn::copy(
        ttnn::zeros(
            backbone.buffers().streams.logical_shape(),
            backbone.buffers().streams.dtype(),
            backbone.buffers().streams.layout(),
            std::ref(td::device()),
            tt::tt_metal::MemoryConfig{}),
        backbone.buffers().streams);

    const std::vector<q::QsaRow> cu_qsa{
        {.row = 0, .session = 0, .pos = 0},
        {.row = 1, .session = 0, .pos = 1},
        {.row = 2, .session = 0, .pos = 2},
        {.row = 3, .session = 0, .pos = 3}};
    const std::vector<int> cu_head{3};
    drafter.set_tables(q::DrafterStepPlan{
        .h_source = q::DrafterStepPlan::Source::backbone, .qsa_rows = cu_qsa, .head_rows = cu_head, .save_out = true});
    drafter.write_tables();

    const auto unfused_cu_ops = count_gr_ops([&] {
        drafter.segment_a();
        drafter.segment_b(hooks);
        drafter.segment_h(hooks);
        tt::tt_metal::distributed::Finish(td::device().mesh_command_queue(0));
    });
    CHECK(unfused_cu_ops.gr_write_norm == 0);
    CHECK(unfused_cu_ops.gr_down == 0);
    CHECK(unfused_cu_ops.gr_up_mix == 0);
    CHECK(unfused_cu_ops.hc_pre == 3);
    CHECK(unfused_cu_ops.hc_post == 2);

    std::vector<std::uint32_t> argmax(static_cast<std::size_t>(drafter.head_slots()));
    const std::vector<int> draft_head{0};
    for (int d = 0; d < 3; ++d) {
        const std::vector<q::QsaRow> dq{{.row = 0, .session = 0, .pos = 4 + d}};
        drafter.set_tables(q::DrafterStepPlan{
            .h_source = d == 0 ? q::DrafterStepPlan::Source::pending : q::DrafterStepPlan::Source::streams,
            .qsa_rows = dq,
            .head_rows = draft_head,
            .save_out = false});
        drafter.write_tables();
        env.rows = 1;
        ++env.step;
        drafter.segment_a();
        drafter.segment_b(hooks);
        drafter.segment_h(hooks);
        tt::tt_metal::distributed::Finish(td::device().mesh_command_queue(0));
        drafter.head().read_drafter_argmax(argmax);
        const auto tok = static_cast<std::int32_t>(argmax[0]);
        CHECK(tok >= 0);
        CHECK(tok < vocab);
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
        int,
        const ttiom::SlotTensors&,
        const ttnn::Tensor&,
        ttnn::Tensor&,
        int,
        int,
        const ttnn::Tensor*,
        const ttiom::HotExpertFfn::SharedExpertInput*) override {}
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

// Fast-path Drafter device fixture (015-QW4-PERF/MOE/DRAFTER-FAST): a real MoeStep over a backend whose DeviceWork
// holds real device slot_map/eligibility/picks_out/hot_sum tensors with a non-blocking 64 B picks D2H, and whose
// drafter_hot is a real HotExpertFfn (max_compact_buckets 1) over real DrafterExperts.
struct FastCounters {
    std::uint64_t write_picks = 0;
    std::uint64_t invalidate_compact = 0;
    std::uint64_t wait_device = 0;
    std::uint64_t copy_drafter = 0;
    std::uint64_t cq0_finished = 0;
};

FastCounters counter_delta(const FastCounters& a, const FastCounters& b) {
    return {
        .write_picks = a.write_picks - b.write_picks,
        .invalidate_compact = a.invalidate_compact - b.invalidate_compact,
        .wait_device = a.wait_device - b.wait_device,
        .copy_drafter = a.copy_drafter - b.copy_drafter,
        .cq0_finished = a.cq0_finished - b.cq0_finished};
}

template <typename T>
ttnn::Tensor fast_dev_tensor(
    std::vector<T> values, ttnn::Shape shape, ttnn::DataType dtype, ttnn::Layout layout = ttnn::Layout::ROW_MAJOR) {
    const tt::tt_metal::TensorSpec spec(
        shape, tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(std::move(values), spec, &td::device());
}

class FastDeviceWork final : public ttiom::moe::DeviceWork {
public:
    FastDeviceWork(ttnn::MeshDevice& device, int decode_rows, int dim, FastCounters* counters) :
        device_(device), counters_(counters) {
        hot_sum_ = ttnn::zeros(
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(decode_rows), static_cast<std::uint32_t>(dim)}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::TILE,
            std::ref(device_),
            tt::tt_metal::MemoryConfig{});
        std::vector<std::uint16_t> smap(41U * 256U, 0xFFFFU);
        for (std::size_t e = 0; e < 256U; ++e) {
            smap[(40U * 256U) + e] = static_cast<std::uint16_t>(e);
        }
        slot_map_ = fast_dev_tensor(std::move(smap), ttnn::Shape({41, 256}), ttnn::DataType::UINT16);
        eligibility_ = fast_dev_tensor(std::vector<std::uint32_t>(41U, 0U), ttnn::Shape({41}), ttnn::DataType::UINT32);
        picks_out_ = fast_dev_tensor(
            std::vector<std::uint32_t>(41U * 16U, 0U), ttnn::Shape({41, 1, 16}), ttnn::DataType::UINT32);
    }
    ttnn::Tensor& hot_sum(int /*R*/, int /*chunk*/) override { return hot_sum_; }
    void zero_hot(int /*R*/, int /*chunk*/) override {}
    void write_cold(int /*R*/, int /*first_row*/, int /*rows*/, std::span<const float>) override {}
    void combine(int /*R*/, int /*chunk*/, ttnn::Tensor&) override {}
    void copy_hot(int /*R*/, int /*chunk*/, ttnn::Tensor& out) override { ttnn::copy(hot_sum_, out); }
    void wait_device() override {
        ++counters_->wait_device;
        tt::tt_metal::distributed::Finish(device_.mesh_command_queue(0));
    }
    const ttnn::Tensor* slot_map() const override { return &slot_map_; }
    const ttnn::Tensor* eligibility() const override { return &eligibility_; }
    const ttnn::Tensor* picks_out(int /*m_live_cap*/ = 1) const override { return &picks_out_; }
    bool copy_drafter_picks_out(std::span<std::byte> host) override {
        ++counters_->copy_drafter;
        constexpr std::size_t kRecordBytes = 16U * sizeof(std::uint32_t);
        if (host.size() != kRecordBytes) {
            throw std::invalid_argument("FastDeviceWork::copy_drafter_picks_out: invalid host buffer size");
        }
        ttnn::copy_to_host(
            device_.mesh_command_queue(0),
            picks_out_,
            host.data(),
            tt::tt_metal::BufferRegion(40U * kRecordBytes, kRecordBytes),
            /*blocking=*/false);
        return true;
    }
    void write_slot_map_row(int layer, std::span<const std::uint16_t> row) override {
        if (layer < 0 || layer >= 40 || row.size() != 256U) {
            throw std::invalid_argument("FastDeviceWork::write_slot_map_row: invalid layer or row size");
        }
        ttnn::copy_to_device(
            device_.mesh_command_queue(0),
            reinterpret_cast<const std::byte*>(row.data()),
            slot_map_,
            tt::tt_metal::BufferRegion(static_cast<std::size_t>(layer) * 512U, 512U));
    }
    void write_eligibility(std::span<const std::uint32_t> flags) override {
        if (flags.size() != 41U) {
            throw std::invalid_argument("FastDeviceWork::write_eligibility: invalid flags size");
        }
        ttnn::copy_to_device(
            device_.mesh_command_queue(0), reinterpret_cast<const std::byte*>(flags.data()), eligibility_);
    }

private:
    ttnn::MeshDevice& device_;
    FastCounters* counters_;
    ttnn::Tensor hot_sum_, slot_map_, eligibility_, picks_out_;
};

ttiom::SlotTensors make_synthetic_drafter_slots(ttnn::MeshDevice& device, const ttiom::moe::MoeShape& shape) {
    constexpr std::uint32_t kWordsPerPage = 272U;  // 1,088 B bfp8_b coded page / 4
    constexpr std::uint32_t kExpWords = 16U;       // 64 B exponent header (64 face rows)
    const auto count = static_cast<std::uint32_t>(shape.experts);
    const auto pages = static_cast<std::uint32_t>((std::uint64_t{shape.dim} * shape.inter) / 1024U);
    const tt::tt_metal::TensorLayout layout(
        tt::tt_metal::DataType::UINT32,
        tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
        tt::tt_metal::MemoryConfig{});
    const tt::tt_metal::TensorSpec spec(ttnn::Shape({1, count, pages, kWordsPerPage}), layout);

    ttiom::SlotTensors slots;
    slots.count = static_cast<std::uint16_t>(count);
    slots.gate = ttnn::create_device_tensor(spec, &device);
    slots.up = ttnn::create_device_tensor(spec, &device);
    slots.down = ttnn::create_device_tensor(spec, &device);

    const std::size_t slot_words = std::size_t{pages} * kWordsPerPage;
    auto host = std::make_unique_for_overwrite<std::uint32_t[]>(std::size_t{count} * slot_words);
    auto& queue = device.mesh_command_queue(0);
    ttnn::Tensor* const mats[3] = {&slots.gate, &slots.up, &slots.down};
    std::array<std::uint32_t, 2U * kWordsPerPage> pair{};
    for (std::uint32_t m = 0; m < 3U; ++m) {
        for (std::uint32_t e = 0; e < count; ++e) {
            // Valid bfp8_b exponent in [123, 126] (small finite magnitude, distinct per expert/matrix).
            const std::uint32_t exp_byte = 123U + ((e + m) & 3U);
            const std::uint32_t exp_word = exp_byte * 0x01010101U;
            // Deterministic signed-magnitude mantissa bytes (magnitude 8..39, alternating signs).
            const std::uint32_t mag0 = 8U + (((e * 37U) + (m * 17U)) & 0x1FU);
            const std::uint32_t mag1 = 8U + (((e * 53U) + (m * 29U) + 11U) & 0x1FU);
            const std::uint32_t mant_word = mag0 | ((0x80U | mag1) << 8U) | (mag1 << 16U) | ((0x80U | mag0) << 24U);
            std::fill_n(pair.data(), kExpWords, exp_word);
            std::fill_n(pair.data() + kExpWords, kWordsPerPage - kExpWords, mant_word);
            std::fill_n(pair.data() + kWordsPerPage, kExpWords, exp_word);
            std::fill_n(pair.data() + kWordsPerPage + kExpWords, kWordsPerPage - kExpWords, mant_word ^ 0x80808080U);
            std::uint32_t* dst = host.get() + (std::size_t{e} * slot_words);
            std::uint32_t p = 0;
            for (; p + 1U < pages; p += 2U) {
                std::memcpy(dst, pair.data(), sizeof(pair));
                dst += 2U * kWordsPerPage;
            }
            if (p < pages) {
                std::memcpy(dst, pair.data(), kWordsPerPage * sizeof(std::uint32_t));
            }
        }
        ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(host.get()), *mats[m], std::nullopt);
        tt::tt_metal::distributed::Finish(queue);
    }
    return slots;
}

class FastDrafterHot final : public ttiom::moe::HotSeam {
public:
    FastDrafterHot(
        ttnn::MeshDevice& device,
        ttiom::moe::MoeShape shape,
        ttiom::moe::HotKernel hot,
        int max_rows,
        FastCounters* counters) :
        counters_(counters), slots_(make_synthetic_drafter_slots(device, shape)), ffn_(device, shape, hot, max_rows) {}
    std::uint64_t scan_bytes(int) const override { return 0; }
    std::uint64_t table_bytes(int) const override { return 0; }
    void allocate_scan(std::span<const std::uint16_t> slots, int sets) override {
        ffn_.allocate_scan(slots, sets, /*max_compact_buckets=*/1);
    }
    int write_picks(
        int layer, int R, std::span<const ttiom::HotPick> picks, int set, std::uint64_t* bytes = nullptr) override {
        ++counters_->write_picks;
        return ffn_.write_picks(layer, R, picks, set, bytes);
    }
    int variants(int layer) const override { return ffn_.variants(layer); }
    int variant(int layer) const override { return ffn_.variant(layer); }
    void invalidate_compact(int layer) override {
        ++counters_->invalidate_compact;
        ffn_.invalidate_compact(layer);
    }
    std::optional<ttiom::ops::RouteTopkBTable> compact_table(int layer, int variant) const override {
        if (variant < 1 || variant >= ffn_.variants(layer)) {
            return std::nullopt;
        }
        return ffn_.compact_table(layer, variant);
    }
    void enqueue(
        int layer,
        const ttiom::SlotTensors&,
        const ttnn::Tensor& x,
        ttnn::Tensor& out,
        int set,
        int variant,
        const ttnn::Tensor* live_rows = nullptr,
        const ttiom::HotExpertFfn::SharedExpertInput* shared = nullptr) override {
        ffn_.enqueue(layer, slots_, x, out, set, variant, live_rows, shared);
    }

private:
    FastCounters* counters_;
    ttiom::SlotTensors slots_;
    ttiom::HotExpertFfn ffn_;
};

class FastBackend final : public ttiom::moe::Backend {
public:
    FastBackend(const ttiom::moe::MoeShape& shape, FastCounters* counters) : shape_(shape), counters_(counters) {}
    void bind(ttnn::MeshDevice& device) override { device_ = &device; }
    ttiom::placement::TraceDims dims() const override {
        return {
            .layers = static_cast<std::uint16_t>(shape_.backbone_layers),
            .experts = static_cast<std::uint16_t>(shape_.experts),
            .picks = static_cast<std::uint16_t>(shape_.k)};
    }
    std::unique_ptr<ttiom::moe::HotSeam> make_hot(int) override { return std::make_unique<StubHot>(); }
    std::unique_ptr<ttiom::moe::ColdSeam> make_cold(int) override { return std::make_unique<StubCold>(); }
    std::unique_ptr<ttiom::moe::DeviceWork> make_device_work(int decode_rows, int, int) override {
        return std::make_unique<FastDeviceWork>(*device_, decode_rows, shape_.dim, counters_);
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
    std::unique_ptr<ttiom::moe::HotSeam> make_drafter_hot(int decode_rows, const ttiom::DrafterExperts*) override {
        ttiom::moe::MoeShape single = shape_;
        single.backbone_layers = 1;
        single.drafter_layers = 0;
        return std::make_unique<FastDrafterHot>(
            *device_, single, &ttiom::ops::bfp8_slot_matmul, decode_rows, counters_);
    }
    std::unique_ptr<ttiom::moe::ReaderSeam> make_reader() override { return std::make_unique<StubReader>(); }
    std::unique_ptr<ttiom::moe::HostSeam> make_host(const ttiom::placement::HostBudget&) override {
        return std::make_unique<StubHost>();
    }

private:
    ttiom::moe::MoeShape shape_;
    FastCounters* counters_;
    ttnn::MeshDevice* device_ = nullptr;
};

class FastDrafterMoE final : public ttiom::dense::MoeHook {
public:
    FastDrafterMoE(const ttiom::moe::MoeShape& shape, const GgufSet& drafter, ttiom::perf::Breakdown* bd = nullptr) :
        shape_(shape),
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
        opt.fast_path = true;
        opt.breakdown = bd;
        step_ = ttiom::moe::testing::make(
            std::make_unique<FastBackend>(shape, &counters_), shape, std::move(policy), profile_, nullptr, opt);
    }
    void prepare(const ttiom::dense::Context& ctx) override {
        zero_.prepare(ctx);
        step_->prepare(ctx);
    }
    int variants(int layer) const override { return step_->variants(layer); }
    bool is_fast_path(int layer) const override { return step_->is_fast_path(layer); }
    std::optional<ttiom::dense::FastPathBindings> fast_path_bindings(int layer, int variant = 1) const override {
        return step_->fast_path_bindings(layer, variant);
    }
    const ttnn::Tensor* picks_out_tensor() const override { return step_->picks_out_tensor(); }
    void begin(const ttiom::dense::Step& s) override { step_->begin(s); }
    int route(const ttiom::dense::MoeInput& in) override { return step_->route(in); }
    void hot(const ttiom::dense::MoeDeviceInput& in) override {
        if (in.layer == shape_.backbone_layers) {
            step_->hot(in);
        }
    }
    void cold(const ttiom::dense::MoeInput&) override {}
    void cold_sum(const ttiom::dense::MoeInput&) override {}
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override {
        if (in.layer == shape_.backbone_layers) {
            step_->combine(in, out);
        } else {
            zero_.combine(in, out);
        }
    }
    void end(const ttiom::dense::Step& s) override { step_->end(s); }
    void commit(int session, int rows) override { step_->commit(session, rows); }
    bool drafter_step_begin(bool want) override { return step_->drafter_step_begin(want && !force_host); }
    void drafter_enqueue_picks(int session, std::uint64_t pos) override { step_->drafter_enqueue_picks(session, pos); }
    void enqueue_picks(std::uint64_t mask) override { step_->enqueue_picks(mask); }
    void cq0_finished() override {
        ++counters_.cq0_finished;
        step_->cq0_finished();
    }
    void drain_pending() override { step_->drain_pending(); }

    bool force_host = false;
    const FastCounters& counters() const { return counters_; }
    const ttiom::placement::UsageProfile& profile() const { return profile_; }
    const ttiom::placement::Policy& policy() const { return *policy_; }
    bool drafter_fast_layer() const { return step_->fast_layer(shape_.backbone_layers); }

private:
    ttiom::moe::MoeShape shape_;
    tq::ZeroMoe zero_;
    ttiom::placement::UsageProfile profile_;
    const ttiom::placement::Policy* policy_ = nullptr;
    FastCounters counters_;
    std::unique_ptr<ttiom::MoeStep> step_;
};

std::vector<std::uint64_t> fast_row40(const ttiom::placement::UsageProfile& p) {
    const auto c = p.counts(p.layers());
    return {c.begin(), c.end()};
}

std::vector<std::uint64_t> u64_delta(const std::vector<std::uint64_t>& a, const std::vector<std::uint64_t>& b) {
    std::vector<std::uint64_t> d(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        d[i] = a[i] - b[i];
    }
    return d;
}

std::vector<float> read_logits_slot(ttiom::dense::LayerStack& stack, int slot, int vocab) {
    std::vector<float> out(static_cast<std::size_t>(vocab));
    dt::read_drafter_logits(stack, slot, out);
    return out;
}

bool qsa_bytes_equal(const tq::QsaBytes& a, const tq::QsaBytes& b) {
    return a.k == b.k && a.v == b.v && a.pooled == b.pooled && a.tail == b.tail;
}

struct FastSequenceResult {
    std::vector<std::int32_t> drafts;
    std::vector<float> logits;
    tq::QsaBytes qsa0;
    tq::QsaBytes qsa1;
    std::vector<std::uint64_t> row40_delta;
};

// The alternating sequence: single-Session sparse dev_row = 3 (device path), two-Session Drafter heads (host path,
// fast -> host switch), then single-Session again (host -> fast switch).
FastSequenceResult run_fast_sequence(tq::FullStack& fs, FastDrafterMoE& moe) {
    auto& stack = fs.stack();
    const int vocab = fs.recipe().args().vocab_size;
    tq::clear_sessions(fs);
    const std::vector<std::uint64_t> row40_before = fast_row40(moe.profile());
    FastSequenceResult out;
    auto append_logits = [&](int slots) {
        for (int i = 0; i < slots; ++i) {
            const std::vector<float> l = read_logits_slot(stack, i, vocab);
            out.logits.insert(out.logits.end(), l.begin(), l.end());
        }
    };

    const std::vector<std::int32_t> tok1{100, 101, 102, 103};
    stack.run(Step{.mode = Mode::Prefill, .tokens = tok1, .start_pos = 0, .logits = Logits::None});
    const std::vector<std::int32_t> nxt1{102, 103, 104};
    const CatchUp cu1{.session = 0, .first_row = 1, .rows = 3, .next_tokens = nxt1, .draft = true};
    stack.drafter().catch_up(std::span(&cu1, 1));
    append_logits(1);
    const std::vector<int> s0{0};
    std::vector<std::int32_t> d1(3);
    stack.drafter().draft(s0, 3, d1);
    out.drafts.insert(out.drafts.end(), d1.begin(), d1.end());
    append_logits(1);

    const std::vector<std::int32_t> tok2{200, 201, 104};
    const std::vector<std::int32_t> sess2{1, 1, 0};
    const std::vector<std::int64_t> pos2{0, 1, 4};
    const std::vector<Mode> mode2{Mode::Prefill, Mode::Prefill, Mode::Decode};
    stack.run(Step{
        .mode = Mode::Prefill,
        .tokens = tok2,
        .start_pos = 0,
        .logits = Logits::None,
        .sessions = sess2,
        .positions = pos2,
        .modes = mode2});
    const std::vector<std::int32_t> nxt_s1{201, 202};
    const std::vector<std::int32_t> nxt_s0{105};
    const CatchUp cu2a{.session = 1, .first_row = 0, .rows = 2, .next_tokens = nxt_s1, .draft = true};
    const CatchUp cu2b{.session = 0, .first_row = 2, .rows = 1, .next_tokens = nxt_s0, .draft = true};
    const std::vector<CatchUp> parts2{cu2a, cu2b};
    stack.drafter().catch_up(parts2);
    append_logits(2);
    const std::vector<int> s01{0, 1};
    std::vector<std::int32_t> d2(6);
    stack.drafter().draft(s01, 3, d2);
    out.drafts.insert(out.drafts.end(), d2.begin(), d2.end());
    append_logits(2);

    const std::vector<std::int32_t> tok3{105};
    stack.run(Step{.mode = Mode::Decode, .tokens = tok3, .start_pos = 5, .logits = Logits::None});
    const std::vector<std::int32_t> nxt3{106};
    const CatchUp cu3{.session = 0, .first_row = 0, .rows = 1, .next_tokens = nxt3, .draft = true};
    stack.drafter().catch_up(std::span(&cu3, 1));
    append_logits(1);
    std::vector<std::int32_t> d3(3);
    stack.drafter().draft(s0, 3, d3);
    out.drafts.insert(out.drafts.end(), d3.begin(), d3.end());
    append_logits(1);

    out.qsa0 = tq::read_qsa_bytes(qsa_state_of(fs), q::kDrafterQsa, 0, 8);
    out.qsa1 = tq::read_qsa_bytes(qsa_state_of(fs), q::kDrafterQsa, 1, 4);
    fs.reset(0);
    fs.reset(1);
    out.row40_delta = u64_delta(fast_row40(moe.profile()), row40_before);
    return out;
}

struct FastDrafterFixture {
    ttiom::perf::Breakdown bd;
    std::unique_ptr<FastDrafterMoE> moe;
    std::unique_ptr<tq::FullStack> fs;
};

std::unique_ptr<FastDrafterFixture>& fast_drafter_slot() {
    static std::unique_ptr<FastDrafterFixture> s;
    static const bool registered = [] {
        td::before_device_close([] { fast_drafter_slot().reset(); });
        return true;
    }();
    (void)registered;
    return s;
}

void reset_fast_drafter() { fast_drafter_slot().reset(); }

FastDrafterFixture& fast_drafter() {
    auto& s = fast_drafter_slot();
    if (!s) {
        reset_shared_drafter();
        s = std::make_unique<FastDrafterFixture>();
        s->fs = std::make_unique<tq::FullStack>(tq::FullStackOptions{
            .sessions = 2,
            .context_length = 4096,
            .chunk_tokens = 32,
            .verify_rows = 4,
            .moe_fast_path = true,
            .breakdown = &s->bd,
            .drafter = &shared_drafter_gguf(),
            .replay = true,
            .moe = [raw = s.get()](const GgufSet& gguf) -> ttiom::dense::MoeHook& {
                const ttiom::moe::MoeShape shape = q::moe_shape(q::Qwen4Args::from_gguf(gguf), 1);
                raw->moe = std::make_unique<FastDrafterMoE>(shape, shared_drafter_gguf(), &raw->bd);
                return *raw->moe;
            }});
    }
    return *s;
}

}  // namespace

TEST_CASE("drafter device: fast path sequences match host bitwise with sparse dev_row and path switches") {
    FastDrafterFixture& f = fast_drafter();
    auto& moe = *f.moe;
    auto& fs = *f.fs;

    const FastCounters c0 = moe.counters();
    moe.force_host = false;
    const FastSequenceResult dev = run_fast_sequence(fs, moe);
    const FastCounters dev_delta = counter_delta(moe.counters(), c0);

    const FastCounters c1 = moe.counters();
    moe.force_host = true;
    const FastSequenceResult host = run_fast_sequence(fs, moe);
    const FastCounters host_delta = counter_delta(moe.counters(), c1);

    CHECK(dev.drafts == host.drafts);
    CHECK(dev.logits.size() == host.logits.size());
    CHECK(bytes_equal(dev.logits, host.logits));
    CHECK(qsa_bytes_equal(dev.qsa0, host.qsa0));
    CHECK(qsa_bytes_equal(dev.qsa1, host.qsa1));
    CHECK(dev.row40_delta == host.row40_delta);
    CHECK(sum_u64(dev.row40_delta) > 0);

    // Device-enabled run: 6 single-head fast steps, 3 two-head host steps; one cq0_finished per Drafter step.
    CHECK(dev_delta.copy_drafter == 6);
    CHECK(dev_delta.wait_device == 0);
    CHECK(dev_delta.cq0_finished == 9);
    CHECK(dev_delta.write_picks == 3);
    CHECK(dev_delta.invalidate_compact >= 3);

    // Host-only run: every Drafter step routes through route_drafter and write_picks.
    CHECK(host_delta.copy_drafter == 0);
    CHECK(host_delta.wait_device == 0);
    CHECK(host_delta.cq0_finished == 9);
    CHECK(host_delta.write_picks == 9);
    CHECK(host_delta.invalidate_compact >= 1);
    CHECK_FALSE(moe.drafter_fast_layer());
}

TEST_CASE("drafter device: fast path skips staging readbacks, L2 writes and waits, one cq0_finished per step") {
    FastDrafterFixture& f = fast_drafter();
    auto& moe = *f.moe;
    auto& fs = *f.fs;
    auto& stack = fs.stack();

    // Put the Drafter on the host path first so the measured device run switches host -> fast.
    moe.force_host = true;
    tq::clear_sessions(fs);
    const std::vector<std::int32_t> pre_tok{100};
    stack.run(Step{.mode = Mode::Prefill, .tokens = pre_tok, .start_pos = 0, .logits = Logits::None});
    const std::vector<std::int32_t> pre_nxt{101};
    const CatchUp pre_cu{.session = 0, .first_row = 0, .rows = 1, .next_tokens = pre_nxt, .draft = true};
    stack.drafter().catch_up(std::span(&pre_cu, 1));
    const std::vector<int> s0{0};
    std::vector<std::int32_t> pre_drafts(3);
    stack.drafter().draft(s0, 3, pre_drafts);
    fs.reset(0);
    fs.reset(1);
    CHECK_FALSE(moe.drafter_fast_layer());

    // Device run: sparse dev_row = 3 after a 4-row Backbone step.
    moe.force_host = false;
    tq::clear_sessions(fs);
    const std::vector<std::uint64_t> row40_before = fast_row40(moe.profile());
    const std::vector<std::int32_t> tok1{100, 101, 102, 103};
    stack.run(Step{.mode = Mode::Prefill, .tokens = tok1, .start_pos = 0, .logits = Logits::None});
    const auto bd_before = f.bd.totals();
    const FastCounters counters_before = moe.counters();
    const std::vector<std::int32_t> nxt1{102, 103, 104};
    const CatchUp cu1{.session = 0, .first_row = 1, .rows = 3, .next_tokens = nxt1, .draft = true};
    stack.drafter().catch_up(std::span(&cu1, 1));
    CHECK(moe.drafter_fast_layer());
    std::vector<std::int32_t> drafts(3);
    stack.drafter().draft(s0, 3, drafts);
    CHECK(moe.drafter_fast_layer());
    const auto bd_device = f.bd.totals() - bd_before;
    const FastCounters dev_delta = counter_delta(moe.counters(), counters_before);
    CHECK(bd_device.readbacks == 0);
    CHECK(bd_device.readback_bytes == 0);
    CHECK(bd_device.class_writes[static_cast<std::size_t>(ttiom::perf::Write::l2)] == 0);
    CHECK(dev_delta.copy_drafter == 3);
    CHECK(dev_delta.wait_device == 0);
    CHECK(dev_delta.write_picks == 0);
    CHECK(dev_delta.invalidate_compact == 1);
    CHECK(dev_delta.cq0_finished == 3);
    fs.reset(0);
    fs.reset(1);
    const std::vector<std::uint64_t> dev_row40 = u64_delta(fast_row40(moe.profile()), row40_before);
    CHECK(sum_u64(dev_row40) == 24);

    // Host-only same sequence: staging readbacks and L2 writes present, profile row 40 identical.
    moe.force_host = true;
    tq::clear_sessions(fs);
    const std::vector<std::uint64_t> host_row40_before = fast_row40(moe.profile());
    stack.run(Step{.mode = Mode::Prefill, .tokens = tok1, .start_pos = 0, .logits = Logits::None});
    const auto hbd_before = f.bd.totals();
    const FastCounters hc_before = moe.counters();
    stack.drafter().catch_up(std::span(&cu1, 1));
    CHECK_FALSE(moe.drafter_fast_layer());
    stack.drafter().draft(s0, 3, drafts);
    CHECK_FALSE(moe.drafter_fast_layer());
    const auto bd_host = f.bd.totals() - hbd_before;
    const FastCounters host_delta = counter_delta(moe.counters(), hc_before);
    CHECK(bd_host.readbacks > 0);
    CHECK(bd_host.readback_bytes > 0);
    CHECK(bd_host.class_writes[static_cast<std::size_t>(ttiom::perf::Write::l2)] > 0);
    CHECK(host_delta.write_picks == 3);
    CHECK(host_delta.copy_drafter == 0);
    CHECK(host_delta.wait_device == 0);
    CHECK(host_delta.cq0_finished == 3);
    fs.reset(0);
    fs.reset(1);
    const std::vector<std::uint64_t> host_row40 = u64_delta(fast_row40(moe.profile()), host_row40_before);
    CHECK(host_row40 == dev_row40);
}

TEST_CASE(
    "drafter device: fast path keeps multi-head and draft=false steps on the host path with eligibility[40] = 0") {
    FastDrafterFixture& f = fast_drafter();
    auto& moe = *f.moe;
    auto& fs = *f.fs;
    auto& stack = fs.stack();

    moe.force_host = false;
    tq::clear_sessions(fs);
    const std::vector<std::int32_t> tok2{200, 201, 100};
    const std::vector<std::int32_t> sess2{1, 1, 0};
    const std::vector<std::int64_t> pos2{0, 1, 0};
    const std::vector<Mode> mode2{Mode::Prefill, Mode::Prefill, Mode::Prefill};
    stack.run(Step{
        .mode = Mode::Prefill,
        .tokens = tok2,
        .start_pos = 0,
        .logits = Logits::None,
        .sessions = sess2,
        .positions = pos2,
        .modes = mode2});

    // draft=false: no head rows, so the Drafter step only writes eligibility[40] = 0.
    const std::vector<std::uint64_t> row40_before = fast_row40(moe.profile());
    const FastCounters c0 = moe.counters();
    const std::vector<std::int32_t> nxt_s1{201, 202};
    const CatchUp no_draft{.session = 1, .first_row = 0, .rows = 2, .next_tokens = nxt_s1, .draft = false};
    stack.drafter().catch_up(std::span(&no_draft, 1));
    CHECK_FALSE(moe.drafter_fast_layer());
    const FastCounters d0 = counter_delta(moe.counters(), c0);
    CHECK(d0.copy_drafter == 0);
    CHECK(d0.write_picks == 0);
    CHECK(d0.cq0_finished == 0);
    CHECK(fast_row40(moe.profile()) == row40_before);

    // Two-head catch_up + draft: host path even with force_host=false.
    const FastCounters c1 = moe.counters();
    const std::vector<std::int32_t> nxt_s0{105};
    const CatchUp cu_a{.session = 1, .first_row = 0, .rows = 2, .next_tokens = nxt_s1, .draft = true};
    const CatchUp cu_b{.session = 0, .first_row = 2, .rows = 1, .next_tokens = nxt_s0, .draft = true};
    const std::vector<CatchUp> parts{cu_a, cu_b};
    stack.drafter().catch_up(parts);
    CHECK_FALSE(moe.drafter_fast_layer());
    const FastCounters d1 = counter_delta(moe.counters(), c1);
    CHECK(d1.copy_drafter == 0);
    CHECK(d1.write_picks == 1);
    CHECK(d1.cq0_finished == 1);

    const FastCounters c2 = moe.counters();
    const std::vector<int> s01{0, 1};
    std::vector<std::int32_t> drafts(6);
    stack.drafter().draft(s01, 3, drafts);
    CHECK_FALSE(moe.drafter_fast_layer());
    const FastCounters d2 = counter_delta(moe.counters(), c2);
    CHECK(d2.copy_drafter == 0);
    CHECK(d2.write_picks == 2);
    CHECK(d2.cq0_finished == 2);
    CHECK(fast_row40(moe.profile()) != row40_before);

    fs.reset(0);
    fs.reset(1);
}

TEST_CASE(
    "drafter device: Usage Profile row 40 increases by 8 per MoE-running row; Backbone & Placement heat unchanged") {
    FastDrafterFixture& f = fast_drafter();
    auto& moe = *f.moe;
    auto& fs = *f.fs;

    moe.force_host = true;
    fs.reset(0);
    fs.reset(1);
    const std::vector<std::int32_t> tok{100, 101, 102, 103, 104};
    const std::vector<std::int32_t> nxt{101, 102, 103, 104, 105};
    fs.stack().run(Step{.mode = Mode::Prefill, .tokens = tok, .start_pos = 0, .logits = Logits::None});

    const auto& prof = moe.profile();
    const auto& pol = moe.policy();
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

    fs.reset(0);
    fs.reset(1);
    moe.force_host = false;
}

TEST_CASE("drafter device: bitwise (d) ring invariance across draft(k=3) + catch_up at verify_rows=4") {
    FastDrafterFixture& f = fast_drafter();
    auto& moe = *f.moe;
    auto& fs = *f.fs;
    moe.force_host = false;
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
    fs.reset(0);
}

TEST_SUITE("long") {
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

        std::size_t dv_expected = 0;
        std::vector<float> full_logits_0;
        std::vector<float> full_logits_2;
        std::int32_t expected_d0 = -1;
        std::int32_t expected_d1 = -1;
        std::int32_t expected_d2 = -1;
        {
            auto& full = *shared_drafter().fs;
            const int vocab = full.recipe().args().vocab_size;
            CHECK(dt::drafter_head_vocab(full.stack()) == static_cast<std::size_t>(vocab));

            const auto head_chunks = full.recipe().weights().top_chunks("lm_head.weight");
            REQUIRE(!head_chunks.empty());
            const std::size_t chunk_vocab = head_chunks.front().padded_shape()[-1];
            const std::size_t pref_chunks = q::drafter_head_chunks(kPrefixVocab, head_chunks.size(), chunk_vocab);
            dv_expected = pref_chunks == head_chunks.size()
                              ? static_cast<std::size_t>(vocab)
                              : std::min(static_cast<std::size_t>(vocab), pref_chunks * chunk_vocab);
            REQUIRE(dv_expected >= static_cast<std::size_t>(kPrefixVocab));
            REQUIRE(dv_expected < static_cast<std::size_t>(vocab));

            dt::set_replay(full.stack(), false);
            full.reset(0);
            full.stack().run(step);
            full.stack().drafter().catch_up(std::span(&cu, 1));
            full_logits_0 = read_logits(full.stack(), 0, vocab);
            expected_d0 = host_argmax(std::span(full_logits_0).first(dv_expected));

            full.reset(0);
            full.stack().run(step);
            full.stack().drafter().catch_up(std::span(&cu, 1));
            dt::set_drafter_chain_tokens(full.stack(), std::vector<std::int32_t>{expected_d0});
            std::vector<std::int32_t> full_chained(3);
            full.stack().drafter().draft(s0, 2, std::span(full_chained).first(2));
            const std::vector<float> full_logits_1 = read_logits(full.stack(), 0, vocab);
            expected_d1 = host_argmax(std::span(full_logits_1).first(dv_expected));

            full.reset(0);
            full.stack().run(step);
            full.stack().drafter().catch_up(std::span(&cu, 1));
            dt::set_drafter_chain_tokens(full.stack(), std::vector<std::int32_t>{expected_d0, expected_d1});
            full.stack().drafter().draft(s0, 3, full_chained);
            dt::set_drafter_chain_tokens(full.stack(), {});
            full_logits_2 = read_logits(full.stack(), 0, vocab);
            dt::set_replay(full.stack(), true);
            expected_d2 = host_argmax(std::span(full_logits_2).first(dv_expected));
        }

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
        const std::size_t dv = dt::drafter_head_vocab(pf.stack());
        REQUIRE(dv == dv_expected);
        REQUIRE(dv >= static_cast<std::size_t>(kPrefixVocab));
        REQUIRE(dv < static_cast<std::size_t>(vocab));

        pf.reset(0);
        pf.stack().run(step);
        pf.stack().drafter().catch_up(std::span(&cu, 1));
        const std::vector<float> pref_logits_0 = read_logits(pf.stack(), 0, static_cast<int>(dv));

        std::vector<std::int32_t> pref_drafts(3);
        pf.stack().drafter().draft(s0, 3, pref_drafts);
        const std::vector<float> pref_logits_2 = read_logits(pf.stack(), 0, static_cast<int>(dv));

        for (const std::int32_t tok : pref_drafts) {
            CHECK(tok >= 0);
            CHECK(static_cast<std::size_t>(tok) < dv);
        }
        CHECK(bytes_equal(pref_logits_0, std::span(full_logits_0).first(dv)));
        CHECK(pref_drafts[0] == expected_d0);
        CHECK(pref_drafts[1] == expected_d1);
        CHECK(bytes_equal(pref_logits_2, std::span(full_logits_2).first(dv)));
        CHECK(pref_drafts[2] == expected_d2);

        // Zero step-time allocations with prefix active.
        td::expect_no_allocation(td::device(), [&] {
            pf.stack().drafter().catch_up(std::span(&cu, 1));
            pf.stack().drafter().draft(s0, 3, pref_drafts);
        });
    }
}
