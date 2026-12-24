// SPDX-License-Identifier: Apache-2.0

// Delayed-RowSource overlap model test (015-QW4-PERF/OVERLAP/ENGRAM-WIRE): wraps RowSource with a 300 us deadline
// from begin() enforced in wait(1) on a full 40-layer LayerStack with moe_fast_path=true and engram_fused=true.
// Measures and prints layer 0's device time (U_L0 + Finish), asserts 300 us < layer0_us, and checks that median
// step wall over 64 decode steps stays within 2% of the undelayed run.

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

#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/trace.hpp>

#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "full_stack.hpp"
#include "model/dense/args.hpp"
#include "model/dense/recipe.hpp"
#include "model/model.hpp"
#include "moe_step_kit.hpp"
#include "temp_dir.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/engram/lookup.hpp"

namespace {

namespace dense_testing = ttiom::dense::testing;
namespace moe = ttiom::test::moe;
namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;

using Clock = std::chrono::steady_clock;

class DelayedRowSource final : public ttiom::engram::RowSource {
public:
    DelayedRowSource(const ttiom::GgufSet& gguf, const ttiom::engram::HashPolicy& policy) :
        lookup_(gguf, policy, ttiom::engram::Config{}) {}

    void set_delay_us(int us) { delay_us_ = us; }
    void reset(int session) { lookup_.reset(session); }

    void begin(const ttiom::dense::Step& step) override {
        deadline_ = Clock::now() + std::chrono::microseconds(delay_us_);
        lookup_.begin(step);
    }

    std::span<const bfloat16> wait(int layer) override {
        const std::span<const bfloat16> rows = lookup_.wait(layer);
        if (delay_us_ > 0) {
            while (Clock::now() < deadline_) {
            }
        }
        return rows;
    }

private:
    ttiom::engram::Lookup lookup_;
    int delay_us_ = 0;
    Clock::time_point deadline_{};
};

double median_of(std::vector<double> v) {
    REQUIRE(!v.empty());
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[(n / 2) - 1] + v[n / 2]);
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("engram overlap: 300 us delayed RowSource keeps 64-step decode median wall within 2% of undelayed") {
        constexpr int kWarmupSteps = 8;
        constexpr int kMeasureSteps = 64;
        constexpr int kDelayUs = 300;

        ttiom::test::TempDir tmp;
        std::unique_ptr<moe::MoeStepKit> kit;
        std::unique_ptr<DelayedRowSource> source;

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
        fo.engram = [&](const ttiom::GgufSet& model, const ttiom::engram::HashPolicy& policy) {
            source = std::make_unique<DelayedRowSource>(model, policy);
            return std::make_unique<ttiom::engram::EngramStage>(*source, q::kWidth);
        };

        t::FullStack full(fo);
        REQUIRE(kit != nullptr);
        REQUIRE(source != nullptr);
        kit->step().load_initial_experts(true);

        const ttiom::dense::SegmentId u_l0{.kind = ttiom::dense::SegmentId::Kind::U_L0, .layer = 0};
        REQUIRE(dense_testing::has_trace(full.stack(), u_l0));
        const ttnn::MeshTraceId u_l0_id = dense_testing::trace_id(full.stack(), u_l0);

        const auto run_steps = [&](int delay_us, int warmup, int count) {
            source->set_delay_us(delay_us);
            full.reset(0);
            source->reset(0);
            std::int32_t tok = 1234;
            const ttiom::dense::Sampling greedy{.temperature = 0.0f};
            std::vector<double> step_ms;
            step_ms.reserve(static_cast<std::size_t>(count));
            for (int i = 0; i < warmup + count; ++i) {
                const std::array<std::int32_t, 1> toks{tok};
                const ttiom::dense::Step step{
                    .mode = ttiom::dense::Mode::Decode,
                    .tokens = toks,
                    .start_pos = i,
                    .logits = ttiom::dense::Logits::None};
                const auto t0 = Clock::now();
                full.stack().run(step);
                const std::int32_t out_tok = full.stack().sample(greedy, i);
                const auto t1 = Clock::now();
                tok = out_tok;
                if (i == warmup) {
                    const auto& seq = dense_testing::last_step_sequence(full.stack());
                    CHECK(seq == std::vector<std::string>{"U_L0", "engram.upload(1)", "U_rest"});
                }
                if (i >= warmup) {
                    step_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
            }
            return median_of(std::move(step_ms));
        };

        // Measure layer 0's device time directly (U_L0 replay + Finish).
        (void)run_steps(0, 2, 2);
        auto& cq0 = ttiom::test::dense::device().mesh_command_queue(0);
        tt::tt_metal::distributed::Finish(cq0);
        std::vector<double> l0_us_samples;
        l0_us_samples.reserve(16);
        for (int i = 0; i < 16; ++i) {
            const auto t0 = Clock::now();
            ttnn::operations::trace::execute_trace(&ttiom::test::dense::device(), u_l0_id, ttnn::QueueId(0), true);
            tt::tt_metal::distributed::Finish(cq0);
            const auto t1 = Clock::now();
            l0_us_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        const double layer0_us = median_of(std::move(l0_us_samples));

        const double undelayed_ms = run_steps(0, kWarmupSteps, kMeasureSteps);
        const double delayed_ms = run_steps(kDelayUs, kWarmupSteps, kMeasureSteps);
        const double pct = ((delayed_ms - undelayed_ms) / undelayed_ms) * 100.0;

        std::cout << "engram_overlap: layer0_device_us=" << layer0_us << " us, delay_us=" << kDelayUs
                  << " us, undelayed_median_ms=" << undelayed_ms << " ms, delayed_median_ms=" << delayed_ms
                  << " ms, delta=" << pct << "%\n"
                  << std::flush;

        CHECK(static_cast<double>(kDelayUs) < layer0_us);
        CHECK(delayed_ms <= undelayed_ms * 1.02);
    }
}
