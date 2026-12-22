// SPDX-License-Identifier: Apache-2.0

#include "router_parity.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "driver.hpp"
#include "model/dense/buffers.hpp"

namespace ttiom::test::qwen4 {

namespace {

namespace q = ttiom::models::qwen4;

std::vector<std::int32_t> rank_desc(const float* vals) {
    std::vector<std::int32_t> ids(q::kExperts);
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](std::int32_t a, std::int32_t b) { return vals[a] > vals[b]; });
    return ids;
}

const float* row_or_null(const std::vector<float>& v, std::size_t row) {
    return v.empty() ? nullptr : v.data() + static_cast<std::ptrdiff_t>(row * q::kExperts);
}

}  // namespace

void RouterPickSink::at_point(
    std::string_view name, int layer, ttnn::Tensor& tensor, int rows, const ttiom::dense::PointMap*) {
    if (!recording) {
        return;
    }
    if (name == "router.logits") {
        if (!want_logits) {
            return;
        }
    } else if (name != "router.probs") {
        return;
    }
    std::vector<float> v = read_floats(tensor);
    const auto n = static_cast<std::size_t>(rows) * q::kExperts;
    REQUIRE(v.size() >= n);
    v.resize(n);
    if (name == "router.probs") {
        out.probs[layer] = std::move(v);
        if (capture_row) {
            out.rows[layer] = capture_row(layer);
        }
    } else {
        out.logits[layer] = std::move(v);
    }
}

bool RouterPickSink::wants(std::string_view name) const {
    return recording && (name == "router.probs" || (want_logits && name == "router.logits"));
}

void accumulate_router_pick_parity(
    RouterPickParity& stats,
    const std::vector<float>& got_logits,
    const std::vector<float>& got_probs,
    const std::vector<float>& ref_logits,
    const std::vector<float>& ref_probs,
    int rows) {
    if (got_logits.empty() != ref_logits.empty()) {
        throw std::invalid_argument("router parity: logits must be present on both sides or neither");
    }
    const bool has_logits = !got_logits.empty();
    stats.has_logits = stats.has_logits || has_logits;
    for (int r = 0; r < rows; ++r) {
        const float* gp = row_or_null(got_probs, static_cast<std::size_t>(r));
        const float* rp = row_or_null(ref_probs, static_cast<std::size_t>(r));
        if (gp == nullptr || rp == nullptr) {
            throw std::invalid_argument("router parity: probs are required on both sides");
        }
        const float* gl = has_logits ? row_or_null(got_logits, static_cast<std::size_t>(r)) : nullptr;
        const float* rl = has_logits ? row_or_null(ref_logits, static_cast<std::size_t>(r)) : nullptr;
        if (has_logits && (gl == nullptr || rl == nullptr)) {
            throw std::invalid_argument("router parity: logits row missing");
        }
        for (int c = 0; c < q::kExperts; ++c) {
            stats.max_prob_diff = std::max(stats.max_prob_diff, static_cast<double>(std::abs(gp[c] - rp[c])));
            if (has_logits) {
                stats.max_logit_diff = std::max(stats.max_logit_diff, static_cast<double>(std::abs(gl[c] - rl[c])));
            }
        }
        const std::vector<std::int32_t> got_ids = rank_desc(gp);
        const std::vector<std::int32_t> ref_ids = rank_desc(rp);
        ++stats.rows;
        bool row_bad = false;

        bool ordered_same = true;
        for (int i = 0; i < 8; ++i) {
            ordered_same = ordered_same && got_ids[static_cast<std::size_t>(i)] == ref_ids[static_cast<std::size_t>(i)];
        }
        if (!ordered_same) {
            ++stats.flips;
            double prob_margin = std::numeric_limits<double>::infinity();
            double logit_margin = std::numeric_limits<double>::infinity();
            for (int i = 0; i < 8; ++i) {
                const std::int32_t g = got_ids[static_cast<std::size_t>(i)];
                const std::int32_t ref = ref_ids[static_cast<std::size_t>(i)];
                if (g == ref) {
                    continue;
                }
                prob_margin =
                    std::min(prob_margin, std::abs(static_cast<double>(rp[ref]) - static_cast<double>(rp[g])));
                if (has_logits) {
                    logit_margin =
                        std::min(logit_margin, std::abs(static_cast<double>(rl[ref]) - static_cast<double>(rl[g])));
                }
            }
            stats.worst_ordered_prob_margin = std::max(stats.worst_ordered_prob_margin, prob_margin);
            if (has_logits) {
                stats.worst_ordered_logit_margin = std::max(stats.worst_ordered_logit_margin, logit_margin);
            }
            const bool near_tie =
                prob_margin <= kRouterNearTieProbBound && (!has_logits || logit_margin <= kRouterNearTieLogitBound);
            row_bad = row_bad || !near_tie;
        }

        std::array<bool, q::kExperts> in_got{};
        std::array<bool, q::kExperts> in_ref{};
        for (int i = 0; i < 8; ++i) {
            in_got[static_cast<std::size_t>(got_ids[static_cast<std::size_t>(i)])] = true;
            in_ref[static_cast<std::size_t>(ref_ids[static_cast<std::size_t>(i)])] = true;
        }
        bool set_same = true;
        for (int i = 0; i < 8; ++i) {
            set_same = set_same && in_got[static_cast<std::size_t>(ref_ids[static_cast<std::size_t>(i)])];
        }
        if (!set_same) {
            ++stats.set_changes;
            // The crossed experts are the dropped reference top-8 entries and the added ones: the reference gap
            // between the lowest-scored dropped expert and the highest-scored added expert is the boundary the flip
            // had to cross.
            double dropped_prob = std::numeric_limits<double>::infinity();
            double added_prob = -std::numeric_limits<double>::infinity();
            double dropped_logit = std::numeric_limits<double>::infinity();
            double added_logit = -std::numeric_limits<double>::infinity();
            for (int i = 0; i < 8; ++i) {
                const std::int32_t ref = ref_ids[static_cast<std::size_t>(i)];
                if (!in_got[static_cast<std::size_t>(ref)]) {
                    dropped_prob = std::min(dropped_prob, static_cast<double>(rp[ref]));
                    if (has_logits) {
                        dropped_logit = std::min(dropped_logit, static_cast<double>(rl[ref]));
                    }
                }
                const std::int32_t got = got_ids[static_cast<std::size_t>(i)];
                if (!in_ref[static_cast<std::size_t>(got)]) {
                    added_prob = std::max(added_prob, static_cast<double>(rp[got]));
                    if (has_logits) {
                        added_logit = std::max(added_logit, static_cast<double>(rl[got]));
                    }
                }
            }
            const double prob_margin = dropped_prob - added_prob;
            const double logit_margin = has_logits ? dropped_logit - added_logit : 0.0;
            stats.worst_set_prob_margin = std::max(stats.worst_set_prob_margin, prob_margin);
            if (has_logits) {
                stats.worst_set_logit_margin = std::max(stats.worst_set_logit_margin, logit_margin);
            }
            const bool near_tie =
                prob_margin <= kRouterNearTieProbBound && (!has_logits || logit_margin <= kRouterNearTieLogitBound);
            row_bad = row_bad || !near_tie;
        }
        if (row_bad) {
            ++stats.non_near_tie_flips;
        }
    }
}

std::string router_pick_parity_line(const RouterPickParity& stats, std::string_view tag) {
    const auto rate = [&](int n) {
        return stats.rows > 0 ? static_cast<double>(n) / static_cast<double>(stats.rows) : 0.0;
    };
    const auto num = [](double v) {
        std::ostringstream out;
        out << std::scientific << std::setprecision(3) << v;
        return out.str();
    };
    const auto with_logits = [&](double v) { return stats.has_logits ? num(v) : std::string("n/a"); };
    return std::string(tag) + ": rows " + std::to_string(stats.rows) + " flips " + std::to_string(stats.flips) +
           " (rate " + std::to_string(rate(stats.flips)) + ") set_changes " + std::to_string(stats.set_changes) +
           " (rate " + std::to_string(rate(stats.set_changes)) + ") non_near_tie " +
           std::to_string(stats.non_near_tie_flips) + " worst ordered margin prob " +
           num(stats.worst_ordered_prob_margin) + " logit " + with_logits(stats.worst_ordered_logit_margin) +
           " | worst set margin prob " + num(stats.worst_set_prob_margin) + " logit " +
           with_logits(stats.worst_set_logit_margin) + " | max |Δ| prob " + num(stats.max_prob_diff) + " logit " +
           with_logits(stats.max_logit_diff);
}

void check_router_pick_parity(const RouterPickParity& stats, const char* tag) {
    MESSAGE(router_pick_parity_line(stats, tag));
    CHECK(stats.rows > 0);
    CHECK(stats.non_near_tie_flips == 0);
    CHECK(stats.max_prob_diff <= 1e-3);
    if (stats.has_logits) {
        CHECK(stats.max_logit_diff <= 5e-2);
    }
}

}  // namespace ttiom::test::qwen4
