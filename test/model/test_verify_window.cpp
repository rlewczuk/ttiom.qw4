// SPDX-License-Identifier: Apache-2.0

// VERIFY-WINDOW (014-QW4-MTP/VERIFY-WINDOW): 40-layer FullStack tests for Mode::Verify and LayerStack::commit.
// Suite `long`: ZeroMoe + real EngramStage, verify_rows 4 (rows = 1, 2, 3, 4; 4 Sessions side by side beside A's
// decode row; idle Session untouched), verify_rows 16 (windows of 2, 9, 12, 16 rows), and 8 Sessions × verify_rows 4
// open checking State Slot bytes and trace region 1.5× rule.
// Suite `model`: full MXFP4 model with real MoeStep (all Hot, and reproducible_tier host / all Cold).

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "full_stack.hpp"
#include "model/dense/gdn_state.hpp"
#include "model/dense/kv_io.hpp"
#include "model/dense/qsa_state.hpp"
#include "moe_step_kit.hpp"
#include "qsa_state_io.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engine/kv_policy.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
namespace dense = ttiom::dense;
namespace moe = ttiom::test::moe;

bool bitwise_floats(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<std::byte> read_point(t::FullStack& full, int session, std::int64_t R) {
    const auto policy = ttiom::engine::KvPolicy::device(full.recipe().session_state().kv_io().format());
    std::vector<std::byte> out(policy.point_bytes(R));
    full.stack().read_point(session, R, out, 0);
    return out;
}

std::vector<float> decode_one(dense::LayerStack& stack, int session, std::int64_t pos, std::int32_t tok) {
    const std::vector<std::int32_t> tokens{tok};
    const std::vector<std::int32_t> sessions{session};
    const std::vector<std::int64_t> positions{pos};
    const std::vector<dense::Mode> modes{dense::Mode::Decode};
    const std::vector<std::uint8_t> logit_rows{1};
    stack.run(dense::Step{
        .mode = dense::Mode::Decode,
        .tokens = tokens,
        .start_pos = pos,
        .logits = dense::Logits::All,
        .sessions = sessions,
        .positions = positions,
        .modes = modes,
        .logit_rows = logit_rows});
    const std::span<const float> l = stack.logits();
    return {l.begin(), l.end()};
}

void prefill_tokens(dense::LayerStack& stack, int session, std::span<const std::int32_t> toks) {
    const std::vector<std::int32_t> sessions(toks.size(), session);
    std::vector<std::int64_t> positions(toks.size());
    for (std::size_t i = 0; i < toks.size(); ++i) {
        positions[i] = static_cast<std::int64_t>(i);
    }
    const std::vector<dense::Mode> modes(toks.size(), dense::Mode::Prefill);
    stack.run(dense::Step{
        .mode = dense::Mode::Prefill,
        .tokens = toks,
        .start_pos = 0,
        .logits = dense::Logits::None,
        .sessions = sessions,
        .positions = positions,
        .modes = modes});
}

// Reference sequential decode on Session 0 from pos0 for n tokens: returns logits[i] and point[i] after each token.
struct SeqRef {
    std::vector<std::vector<float>> logits;
    std::vector<std::vector<std::byte>> points;
    std::vector<std::vector<t::QsaRows>> qsa;  // [i][qsa_layer]
};

SeqRef run_sequential(t::FullStack& full, int session, std::int64_t pos0, std::span<const std::int32_t> toks) {
    SeqRef ref;
    const auto& qsa = dynamic_cast<const q::QsaState&>(*full.recipe().session_state().qsa);
    for (std::size_t i = 0; i < toks.size(); ++i) {
        const std::int64_t p = pos0 + static_cast<std::int64_t>(i);
        ref.logits.push_back(decode_one(full.stack(), session, p, toks[i]));
        ref.points.push_back(read_point(full, session, p + 1));
        std::vector<t::QsaRows> layers;
        layers.reserve(static_cast<std::size_t>(qsa.layers()));
        for (int l = 0; l < qsa.layers(); ++l) {
            layers.push_back(t::read_qsa_rows(qsa, l, session, p + 1));
        }
        ref.qsa.push_back(std::move(layers));
    }
    return ref;
}

void check_against_ref(
    t::FullStack& full,
    int session,
    std::int64_t pos0,
    std::int64_t committed_pos,
    const SeqRef& ref,
    std::span<const float> window_logits,
    int kept_rows,
    int row_offset = 0) {
    const int vocab = full.recipe().args().vocab_size;
    const auto idx_first = static_cast<std::size_t>(committed_pos - kept_rows - pos0);
    for (int r = 0; r < kept_rows; ++r) {
        CAPTURE(r);
        const std::span<const float> got = window_logits.subspan(
            static_cast<std::size_t>(row_offset + r) * static_cast<std::size_t>(vocab),
            static_cast<std::size_t>(vocab));
        CHECK(bitwise_floats(got, ref.logits[idx_first + static_cast<std::size_t>(r)]));
    }
    const std::size_t end_idx = static_cast<std::size_t>(committed_pos - 1 - pos0);
    const std::vector<std::byte> got_pt = read_point(full, session, committed_pos);
    CHECK(got_pt == ref.points[end_idx]);
    const auto& qsa = dynamic_cast<const q::QsaState&>(*full.recipe().session_state().qsa);
    for (int l = 0; l < qsa.layers(); ++l) {
        CAPTURE(l);
        const t::QsaRows got_q = t::read_qsa_rows(qsa, l, session, committed_pos);
        CHECK(bitwise_floats(got_q.k, ref.qsa[end_idx][static_cast<std::size_t>(l)].k));
        CHECK(bitwise_floats(got_q.v, ref.qsa[end_idx][static_cast<std::size_t>(l)].v));
        CHECK(bitwise_floats(got_q.pooled, ref.qsa[end_idx][static_cast<std::size_t>(l)].pooled));
    }
}

void run_moe_verify_case(bool all_cold) {
    std::unique_ptr<moe::MoeStepKit> kit;
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / (all_cold ? "qwen4_verify_cold.profile" : "qwen4_verify_hot.profile");
    t::FullStackOptions fo{.sessions = 2, .context_length = 4'096, .verify_rows = 4};
    fo.moe = [&](const ttiom::GgufSet& model) -> dense::MoeHook& {
        const dense::Config shape_cfg{};
        const ttiom::moe::MoeShape shape = q::Recipe(model, shape_cfg, q::Precision::parse(shape_cfg.fp32)).moe_shape();
        moe::MoeStepOptions mo;
        mo.placement.profile.shipped = moe::write_uniform_profile(tmp, shape.backbone_layers, shape.experts, shape.k);
        mo.moe.reproducible = true;
        mo.moe.all_cold = all_cold;
        kit = moe::kit_or_skip(model, shape, mo);
        return kit->step();
    };
    fo.pool = [&] { return &kit->pool(); };
    t::FullStack full(fo);
    kit->step().load_initial_experts(true);

    constexpr int kPre = 8, kGen = 12;
    std::vector<std::int32_t> pre(kPre), gen(kGen);
    for (int i = 0; i < kPre; ++i) {
        pre[static_cast<std::size_t>(i)] = t::token(7, i);
    }
    for (int i = 0; i < kGen; ++i) {
        gen[static_cast<std::size_t>(i)] = t::token(7, kPre + i);
    }

    t::clear_sessions(full);
    kit->step().reset(0);
    kit->step().reset(1);
    prefill_tokens(full.stack(), 0, pre);
    prefill_tokens(full.stack(), 1, pre);

    // Sequential reference on Session 0.
    const SeqRef ref = run_sequential(full, 0, kPre, gen);

    // Verify Windows on Session 1 with commits 1, 2, 3, 4, 2 (total 12 tokens).
    std::int64_t pos = kPre;
    for (const int accept : {1, 2, 3, 4, 2}) {
        CAPTURE(accept);
        const int win = 4;
        std::vector<std::int32_t> toks(static_cast<std::size_t>(win));
        std::vector<std::int32_t> sess(static_cast<std::size_t>(win), 1);
        std::vector<std::int64_t> positions(static_cast<std::size_t>(win));
        std::vector<dense::Mode> modes(static_cast<std::size_t>(win), dense::Mode::Verify);
        for (int r = 0; r < win; ++r) {
            positions[static_cast<std::size_t>(r)] = pos + r;
            const std::int64_t gi = pos - kPre + r;
            if (r < accept && gi < kGen) {
                toks[static_cast<std::size_t>(r)] = gen[static_cast<std::size_t>(gi)];
            } else {
                toks[static_cast<std::size_t>(r)] = t::token(99, pos + r);  // wrong draft
            }
        }
        full.stack().run(dense::Step{
            .mode = dense::Mode::Verify,
            .tokens = toks,
            .start_pos = pos,
            .logits = dense::Logits::All,
            .sessions = sess,
            .positions = positions,
            .modes = modes});
        const std::span<const float> logits = full.stack().logits();
        const std::vector<float> lcopy(logits.begin(), logits.end());
        full.stack().commit(1, accept);
        pos += accept;
        check_against_ref(full, 1, kPre, pos, ref, lcopy, accept);
    }
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

}  // namespace

TEST_SUITE("long") {
    TEST_CASE("verify_window: 40-layer FullStack verify_rows=4 (rows 1..4, 4 Sessions side by side, idle untouched)") {
        // 6 Sessions: 0 = sequential A, 1..4 = concurrent Verify B..E, 5 = idle.
        t::FullStack full({.sessions = 6, .context_length = 4'096, .verify_rows = 4});
        t::clear_sessions(full);

        constexpr int kPre = 12, kGen = 16;
        std::vector<std::int32_t> pre(kPre), gen(kGen), idle_pre(4);
        for (int i = 0; i < kPre; ++i) {
            pre[static_cast<std::size_t>(i)] = t::token(1, i);
        }
        for (int i = 0; i < kGen; ++i) {
            gen[static_cast<std::size_t>(i)] = t::token(1, kPre + i);
        }
        for (int i = 0; i < 4; ++i) {
            idle_pre[static_cast<std::size_t>(i)] = t::token(42, i);
        }

        // Prefill idle Session 5 and snapshot its state.
        prefill_tokens(full.stack(), 5, idle_pre);
        const t::SessionBytes idle_before = t::session_bytes(full.stack(), 5);

        // Prefill Session 0 and run sequential reference.
        prefill_tokens(full.stack(), 0, pre);
        const SeqRef ref = run_sequential(full, 0, kPre, gen);

        // Part 1: Single Session 1 runs 4-row Verify Windows with commits 1, 2, 3, 4, 1, 3, 2 (sum 16).
        prefill_tokens(full.stack(), 1, pre);
        std::int64_t pos1 = kPre;
        for (const int accept : {1, 2, 3, 4, 1, 3, 2}) {
            CAPTURE(accept);
            std::vector<std::int32_t> toks(4);
            std::vector<std::int32_t> sess(4, 1);
            std::vector<std::int64_t> positions(4);
            std::vector<dense::Mode> modes(4, dense::Mode::Verify);
            for (int r = 0; r < 4; ++r) {
                positions[static_cast<std::size_t>(r)] = pos1 + r;
                const std::int64_t gi = pos1 - kPre + r;
                toks[static_cast<std::size_t>(r)] =
                    (r < accept && gi < kGen) ? gen[static_cast<std::size_t>(gi)] : t::token(88, pos1 + r);
            }
            full.stack().run(dense::Step{
                .mode = dense::Mode::Verify,
                .tokens = toks,
                .start_pos = pos1,
                .logits = dense::Logits::All,
                .sessions = sess,
                .positions = positions,
                .modes = modes});
            CHECK(full.stack().position(1) == pos1);  // unchanged until commit
            const std::span<const float> logits = full.stack().logits();
            const std::vector<float> lcopy(logits.begin(), logits.end());
            full.stack().commit(1, accept);
            pos1 += accept;
            check_against_ref(full, 1, kPre, pos1, ref, lcopy, accept);
        }

        // Part 2: 4 Sessions (1..4) each running a 4-row Verify Window side by side beside Session 0's decode row in
        // one 32-row step (1 + 16 = 17 rows), committed with rows = 1, 2, 3, 4 respectively.
        for (int s = 0; s <= 4; ++s) {
            full.reset(s);
            prefill_tokens(full.stack(), s, pre);
        }
        std::vector<std::int32_t> toks, sess;
        std::vector<std::int64_t> positions;
        std::vector<dense::Mode> modes;
        // Session 0: 1 Decode row at kPre
        toks.push_back(gen[0]);
        sess.push_back(0);
        positions.push_back(kPre);
        modes.push_back(dense::Mode::Decode);
        // Sessions 1..4: 4-row Verify Windows at kPre, with drafts matching up to s (1, 2, 3, 4)
        for (int s = 1; s <= 4; ++s) {
            for (int r = 0; r < 4; ++r) {
                toks.push_back(r < s ? gen[static_cast<std::size_t>(r)] : t::token(77 + s, kPre + r));
                sess.push_back(s);
                positions.push_back(kPre + r);
                modes.push_back(dense::Mode::Verify);
            }
        }
        full.stack().run(dense::Step{
            .mode = dense::Mode::Decode,
            .tokens = toks,
            .start_pos = kPre,
            .logits = dense::Logits::All,
            .sessions = sess,
            .positions = positions,
            .modes = modes});
        const std::span<const float> mix_logits = full.stack().logits();
        const std::vector<float> mlcopy(mix_logits.begin(), mix_logits.end());
        CHECK(full.stack().position(0) == kPre + 1);
        for (int s = 1; s <= 4; ++s) {
            CHECK(full.stack().position(s) == kPre);
        }
        for (int s = 1; s <= 4; ++s) {
            full.stack().commit(s, s);
            check_against_ref(full, s, kPre, kPre + s, ref, mlcopy, s, 1 + (4 * (s - 1)));
        }
        // Session 0's decode row also matches ref[0].
        check_against_ref(full, 0, kPre, kPre + 1, ref, mlcopy, 1, 0);

        // Idle Session 5 untouched bitwise.
        const t::SessionBytes idle_after = t::session_bytes(full.stack(), 5);
        CHECK(idle_after.R == idle_before.R);
        CHECK(idle_after.rows == idle_before.rows);
        CHECK(idle_after.point == idle_before.point);
    }

    TEST_CASE("verify_window: 40-layer FullStack verify_rows=16 (windows of 2, 9, 12, 16 rows)") {
        t::FullStack full({.sessions = 2, .context_length = 4'096, .verify_rows = 16});
        t::clear_sessions(full);

        constexpr int kPre = 12, kGen = 36;
        std::vector<std::int32_t> pre(kPre), gen(kGen);
        for (int i = 0; i < kPre; ++i) {
            pre[static_cast<std::size_t>(i)] = t::token(2, i);
        }
        for (int i = 0; i < kGen; ++i) {
            gen[static_cast<std::size_t>(i)] = t::token(2, kPre + i);
        }

        prefill_tokens(full.stack(), 0, pre);
        const SeqRef ref = run_sequential(full, 0, kPre, gen);

        prefill_tokens(full.stack(), 1, pre);
        std::int64_t pos = kPre;
        // Windows of 2, 9, 12, 16, 16 rows committed with 1, 5, 9, 11, 10 (sum = 36).
        for (const auto& [win, accept] :
             {std::pair{2, 1}, std::pair{9, 5}, std::pair{12, 9}, std::pair{16, 11}, std::pair{16, 10}}) {
            CAPTURE(win);
            CAPTURE(accept);
            std::vector<std::int32_t> toks(static_cast<std::size_t>(win));
            std::vector<std::int32_t> sess(static_cast<std::size_t>(win), 1);
            std::vector<std::int64_t> positions(static_cast<std::size_t>(win));
            std::vector<dense::Mode> modes(static_cast<std::size_t>(win), dense::Mode::Verify);
            for (int r = 0; r < win; ++r) {
                positions[static_cast<std::size_t>(r)] = pos + r;
                const std::int64_t gi = pos - kPre + r;
                toks[static_cast<std::size_t>(r)] =
                    (r < accept && gi < kGen) ? gen[static_cast<std::size_t>(gi)] : t::token(66, pos + r);
            }
            full.stack().run(dense::Step{
                .mode = dense::Mode::Verify,
                .tokens = toks,
                .start_pos = pos,
                .logits = dense::Logits::All,
                .sessions = sess,
                .positions = positions,
                .modes = modes});
            const std::span<const float> logits = full.stack().logits();
            const std::vector<float> lcopy(logits.begin(), logits.end());
            full.stack().commit(1, accept);
            pos += accept;
            check_against_ref(full, 1, kPre, pos, ref, lcopy, accept);
        }
    }

    TEST_CASE("verify_window: 8 Sessions x verify_rows=4 open, State Slot bytes and trace region 1.5x rule") {
        t::FullStack full({.sessions = 8, .context_length = 8'192, .verify_rows = 4});
        const dense::MemoryReport& mem = full.stack().memory();
        const std::size_t extra_slot_bytes = std::size_t{8} * 3 * q::GdnState::kBytesPerSet;
        std::cout << "verify_window 8x4: kv_session=" << mem.kv_session
                  << " B, extra_gdn_slot_bytes=" << extra_slot_bytes << " B ("
                  << (static_cast<double>(extra_slot_bytes) / (1024.0 * 1024.0))
                  << " MiB), trace_bytes=" << full.traces().total_bytes << " B, trace_region=" << mem.trace_region
                  << " B\n"
                  << std::flush;
        CHECK(mem.kv_session >= 4 * q::GdnState::kBytesPerSet);
        CHECK(full.traces().total_bytes * 3 <= mem.trace_region * 2);  // 1.5x rule
    }
}

TEST_SUITE("model") {
    TEST_CASE("verify_window: real Routed Experts (all Hot) equals sequential decode bitwise") {
        run_moe_verify_case(false);
    }

    TEST_CASE("verify_window: real Routed Experts (reproducible_tier host / all Cold) equals sequential bitwise") {
        run_moe_verify_case(true);
    }
}
