// SPDX-License-Identifier: Apache-2.0

// Unified 1-trace Engram model test (015-QW4-PERF/INTEGRATION/UNIFIED-TRACE-RETUNE): verifies on a full 40-layer
// LayerStack with moe_fast_path=true and engram_fused=true that layer-1 Engram rows are uploaded before the single
// unified decode trace U (`{"engram.upload(1)", "U"}`, `replays == 1`) and that 1-trace greedy outputs match eager
// execution bitwise across 16 decode steps.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <vector>

#include "dense/testing.hpp"
#include "full_stack.hpp"
#include "model/dense/args.hpp"
#include "model/dense/recipe.hpp"
#include "model/model.hpp"
#include "moe_step_kit.hpp"
#include "temp_dir.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace {

namespace dense_testing = ttiom::dense::testing;
namespace moe = ttiom::test::moe;
namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;

using Clock = std::chrono::steady_clock;

double median_of(std::vector<double> v) {
    REQUIRE(!v.empty());
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[(n / 2) - 1] + v[n / 2]);
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("engram unified 1-trace: upload before U, replays == 1, and bitwise greedy parity with eager") {
        constexpr int kParitySteps = 16;
        constexpr int kWarmupSteps = 4;
        constexpr int kMeasureSteps = 32;

        ttiom::test::TempDir tmp;
        std::unique_ptr<moe::MoeStepKit> kit;

        t::FullStackOptions fo{
            .sessions = 1,
            .context_length = 8'192,
            .chunk_tokens = 2'048,
            .engram_fused = true,
            .moe_fast_path = true,
            .replay = true,
        };
        fo.moe = [&](const ttiom::GgufSet& model) -> ttiom::dense::MoeHook& {
            const ttiom::moe::MoeShape shape = q::moe_shape(q::Qwen4Args::from_gguf(model), 0);
            moe::MoeStepOptions mo;
            mo.placement.profile.shipped = moe::write_uniform_profile(
                tmp.path("engram-overlap-uniform.profile"), shape.backbone_layers, shape.experts, shape.k);
            mo.moe.fast_path = true;
            mo.learn_profile = true;
            kit = moe::kit_or_skip(model, shape, mo);
            return kit->step();
        };

        t::FullStack full(fo);
        REQUIRE(kit != nullptr);
        kit->step().load_initial_experts(true);

        constexpr int kLayers = 40;
        const ttiom::dense::SegmentId u_seg{.kind = ttiom::dense::SegmentId::Kind::U, .layer = kLayers};
        REQUIRE(dense_testing::has_trace(full.stack(), u_seg));

        const auto run_parity = [&](bool replay_on) {
            dense_testing::set_replay(full.stack(), replay_on);
            full.reset(0);
            std::int32_t tok = 1234;
            const ttiom::dense::Sampling greedy{.temperature = 0.0f};
            std::vector<std::int32_t> out;
            out.reserve(kParitySteps);
            ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layers = kLayers});
            dense_testing::set_breakdown(full.stack(), &bd);
            for (int i = 0; i < kParitySteps; ++i) {
                const std::array<std::int32_t, 1> toks{tok};
                const auto before = bd.totals();
                full.stack().run(ttiom::dense::Step{
                    .mode = ttiom::dense::Mode::Decode,
                    .tokens = toks,
                    .start_pos = i,
                    .logits = ttiom::dense::Logits::None});
                const std::int32_t next = full.stack().sample(greedy, i);
                const auto delta = bd.totals() - before;
                if (replay_on) {
                    CHECK(
                        dense_testing::last_step_sequence(full.stack()) ==
                        std::vector<std::string>{"engram.upload(1)", "U"});
                    CHECK(delta.replays == 1U);
                    CHECK(delta.readbacks == 1U);
                }
                out.push_back(next);
                tok = next;
            }
            dense_testing::set_breakdown(full.stack(), nullptr);
            return out;
        };

        const std::vector<std::int32_t> eager_tokens = run_parity(false);
        const std::vector<std::int32_t> unified_tokens = run_parity(true);
        CHECK(unified_tokens == eager_tokens);

        // Measure warm 1-trace step wall with real Engram upload before U.
        dense_testing::set_replay(full.stack(), true);
        full.reset(0);
        std::int32_t tok = 1234;
        const ttiom::dense::Sampling greedy{.temperature = 0.0f};
        std::vector<double> step_ms;
        step_ms.reserve(kMeasureSteps);
        for (int i = 0; i < kWarmupSteps + kMeasureSteps; ++i) {
            const std::array<std::int32_t, 1> toks{tok};
            const auto t0 = Clock::now();
            full.stack().run(ttiom::dense::Step{
                .mode = ttiom::dense::Mode::Decode,
                .tokens = toks,
                .start_pos = i,
                .logits = ttiom::dense::Logits::None});
            tok = full.stack().sample(greedy, i);
            const auto t1 = Clock::now();
            if (i >= kWarmupSteps) {
                step_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
        }
        std::cout << "engram_unified_1trace: median_step_ms=" << median_of(std::move(step_ms)) << " ms\n" << std::flush;
    }
}
