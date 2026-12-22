// SPDX-License-Identifier: Apache-2.0

// Shared router pick-parity helpers for the MOE stage tests (test_moe_stages.cpp) and the 8K model pick test
// (test_layers.cpp): a preserving PointSink capturing router.probs / router.logits, and the top-8 parity
// accumulator. Both suites judge the same acceptance: rows where the fused router actually ran (R == 32), top-8
// sets and ordered picks, the margin of the experts actually crossed by each flip (not the 8th-vs-9th boundary),
// and near-tie classification under both plan bounds (2e-2 logit and 1e-3 prob).

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "dense/points.hpp"
#include "ttiom/dense/step.hpp"

namespace ttiom::test::qwen4 {

// A preserving (fused-path) PointSink capturing router.probs / router.logits for every layer of the run (valid rows
// only). Off until recording = true; want_logits = false keeps router.logits out of wants() so the fused router pays
// no logits_out_ write. capture_row is the test-specific input-row hook (layers 8K picks records ffn_x row 0).
class RouterPickSink final : public ttiom::dense::PointSink {
public:
    struct Inputs {
        std::map<int, std::vector<float>> probs, logits;
        std::map<int, std::vector<float>> rows;  // capture_row output, by layer
    };

    bool recording = false;
    bool want_logits = true;
    std::function<std::vector<float>(int layer)> capture_row;
    Inputs out;

    void step_begin(const ttiom::dense::Step&) override {}
    bool runs_layer(int) const override { return true; }
    void at_point(
        std::string_view name, int layer, ttnn::Tensor& tensor, int rows, const ttiom::dense::PointMap*) override;
    void step_end() override {}
    bool preserves_fused_path() const override { return true; }
    bool wants(std::string_view name) const override;
};

// Top-8 parity between a fused-router run (got) and an unfused one (ref) over `rows` rows of R == 32 input. `flips`
// counts ordered top-8 differences (including intra-top-8 swaps); `set_changes` counts top-8 set differences; both
// report the worst margin between the experts actually crossed (min over crossed pairs, max over rows). A flip or set
// change is non-near-tie when either near-tie bound is exceeded (prob > 1e-3 or logit > 2e-2).
struct RouterPickParity {
    int rows = 0;
    int flips = 0;
    int set_changes = 0;
    int non_near_tie_flips = 0;  // rows with any non-near-tie flip or set change
    double worst_ordered_prob_margin = 0.0;
    double worst_ordered_logit_margin = 0.0;
    double worst_set_prob_margin = 0.0;
    double worst_set_logit_margin = 0.0;
    double max_prob_diff = 0.0;
    double max_logit_diff = 0.0;
    bool has_logits = false;
};

inline constexpr double kRouterNearTieProbBound = 1e-3;
inline constexpr double kRouterNearTieLogitBound = 2e-2;

// Accumulates `rows` rows of [rows, 256] probs (and logits when both logit vectors are non-empty; empty on one side
// only is std::invalid_argument).
void accumulate_router_pick_parity(
    RouterPickParity& stats,
    const std::vector<float>& got_logits,
    const std::vector<float>& got_probs,
    const std::vector<float>& ref_logits,
    const std::vector<float>& ref_probs,
    int rows);

std::string router_pick_parity_line(const RouterPickParity& stats, std::string_view tag);

// Prints the line with MESSAGE and checks: non_near_tie_flips == 0, max |Δ| prob <= 1e-3, and max |Δ| logit <= 5e-2
// when logits were compared.
void check_router_pick_parity(const RouterPickParity& stats, const char* tag);

}  // namespace ttiom::test::qwen4
