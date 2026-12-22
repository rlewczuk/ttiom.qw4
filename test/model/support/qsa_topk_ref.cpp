// SPDX-License-Identifier: Apache-2.0

#include "qsa_topk_ref.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ttiom::test::qwen4 {

namespace {

bool is_neg_inf(float x) { return std::isinf(x) && x < 0.0F; }

float effective_score(float x, bool bf16_scores) { return bf16_scores ? round_to_bf16(x) : x; }

TopkCheckResult fail(std::string msg) { return {.ok = false, .error = std::move(msg)}; }

TopkCase build_threshold_case(
    std::string name, std::uint32_t rows, std::uint32_t T, std::uint32_t len, std::uint32_t k) {
    TopkCase tc;
    tc.name = std::move(name);
    tc.rows = rows;
    tc.T = T;
    tc.k = k;
    tc.scores.assign(std::size_t{rows} * T, 100.0F);
    tc.windows.assign(std::size_t{rows} * 2, 0U);
    tc.windows[0] = 0U;
    tc.windows[1] = len;

    for (std::uint32_t col = 0; col < len; ++col) {
        tc.scores[col] = 1.0F;
    }
    if (len > 0U) {
        if (len > k) {
            const std::uint32_t hi = std::min(len - 1U, k / 4U);
            for (std::uint32_t col = 0; col < hi; ++col) {
                tc.scores[col] = 8.0F;
            }
            const std::uint32_t tie_end = std::min(len - 1U, hi + k);
            for (std::uint32_t col = hi; col < tie_end; ++col) {
                tc.scores[col] = 4.0F;
            }
        } else {
            for (std::uint32_t col = 0; col + 1U < len; ++col) {
                tc.scores[col] = (col % 2U == 0U) ? 4.0F : 2.0F;
            }
        }
        // Highest score at the boundary index len - 1 catches any off-by-one window truncation.
        tc.scores[len - 1U] = 16.0F;
    }
    return tc;
}

}  // namespace

std::uint16_t float_to_bf16_bits(float x) {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    if (std::isnan(x)) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    if (std::isinf(x)) {
        return static_cast<std::uint16_t>(bits >> 16);
    }
    const std::uint32_t rounding = 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>((bits + rounding) >> 16);
}

float bf16_bits_to_float(std::uint16_t bits) { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16); }

float round_to_bf16(float x) { return bf16_bits_to_float(float_to_bf16_bits(x)); }

std::vector<std::uint32_t> full_sort_topk(
    std::span<const float> scores,
    std::span<const std::uint32_t> windows,
    std::uint32_t rows,
    std::uint32_t T,
    std::uint32_t k,
    bool bf16_scores,
    TopkOrder order) {
    if (k == 0U) {
        throw std::invalid_argument("full_sort_topk: k must be positive");
    }
    if (scores.size() != std::size_t{rows} * T) {
        throw std::invalid_argument("full_sort_topk: scores size mismatch");
    }
    if (windows.size() != std::size_t{rows} * 2) {
        throw std::invalid_argument("full_sort_topk: windows size mismatch");
    }

    std::vector<std::uint32_t> out(std::size_t{rows} * k, kTopkSkipRow);
    std::vector<std::pair<float, std::uint32_t>> eligible;
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint32_t start = windows[std::size_t{2} * r];
        const std::uint32_t len = windows[(std::size_t{2} * r) + 1];
        if (start > T || len > T - start) {
            throw std::invalid_argument("full_sort_topk: window out of range at row " + std::to_string(r));
        }
        eligible.clear();
        eligible.reserve(len);
        const std::size_t row_off = std::size_t{r} * T;
        for (std::uint32_t col = start; col < start + len; ++col) {
            const float s = effective_score(scores[row_off + col], bf16_scores);
            if (std::isnan(s)) {
                throw std::invalid_argument(
                    "full_sort_topk: NaN score at row " + std::to_string(r) + " col " + std::to_string(col));
            }
            if (!is_neg_inf(s)) {
                eligible.emplace_back(s, col);
            }
        }
        std::sort(eligible.begin(), eligible.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            return a.second < b.second;
        });
        const std::size_t n = std::min<std::size_t>(k, eligible.size());
        const std::size_t out_off = std::size_t{r} * k;
        for (std::size_t j = 0; j < n; ++j) {
            out[out_off + j] = eligible[j].second;
        }
        if ((order == TopkOrder::AscendingId || (order == TopkOrder::FusedBf16 && len <= k)) && n > 1U) {
            std::sort(
                out.begin() + static_cast<std::ptrdiff_t>(out_off),
                out.begin() + static_cast<std::ptrdiff_t>(out_off + n));
        }
    }
    return out;
}

std::vector<std::uint32_t> full_sort_topk(const TopkCase& tc, bool bf16_scores, TopkOrder order) {
    return full_sort_topk(tc.scores, tc.windows, tc.rows, tc.T, tc.k, bf16_scores, order);
}

TopkCheckResult verify_topk_exact_set(
    std::span<const float> scores,
    std::span<const std::uint32_t> windows,
    std::uint32_t rows,
    std::uint32_t T,
    std::span<const std::uint32_t> picks,
    std::uint32_t k,
    bool bf16_scores,
    TopkOrder order) {
    if (k == 0U) {
        return fail("verify_topk_exact_set: k must be positive");
    }
    if (scores.size() != std::size_t{rows} * T) {
        return fail("verify_topk_exact_set: scores size mismatch");
    }
    if (windows.size() != std::size_t{rows} * 2) {
        return fail("verify_topk_exact_set: windows size mismatch");
    }
    if (picks.size() != std::size_t{rows} * k) {
        return fail("verify_topk_exact_set: picks size mismatch");
    }

    if (order == TopkOrder::FusedBf16) {
        const auto expected = full_sort_topk(scores, windows, rows, T, k, bf16_scores, order);
        if (!std::equal(expected.begin(), expected.end(), picks.begin())) {
            return fail("fused BF16 picks differ from full-sort reference");
        }
    }
    std::vector<float> eligible_scores;
    std::unordered_set<std::uint32_t> seen;
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint32_t start = windows[std::size_t{2} * r];
        const std::uint32_t len = windows[(std::size_t{2} * r) + 1];
        if (start > T || len > T - start) {
            return fail("row " + std::to_string(r) + ": window out of range");
        }
        eligible_scores.clear();
        eligible_scores.reserve(len);
        const std::size_t row_off = std::size_t{r} * T;
        for (std::uint32_t col = start; col < start + len; ++col) {
            const float s = effective_score(scores[row_off + col], bf16_scores);
            if (std::isnan(s)) {
                return fail("row " + std::to_string(r) + ": NaN score at col " + std::to_string(col));
            }
            if (!is_neg_inf(s)) {
                eligible_scores.push_back(s);
            }
        }

        const std::size_t expected_valid = std::min<std::size_t>(k, eligible_scores.size());
        const std::span<const std::uint32_t> row_picks = picks.subspan(std::size_t{r} * k, k);

        // Trailing sentinels (and all k sentinels when expected_valid == 0).
        for (std::size_t j = expected_valid; j < k; ++j) {
            if (row_picks[j] != kTopkSkipRow) {
                std::ostringstream os;
                os << "row " << r << " lane " << j
                   << ": expected sentinel 0xFFFFFFFF (expected_valid=" << expected_valid << "), got " << row_picks[j];
                return fail(os.str());
            }
        }
        if (expected_valid == 0U) {
            continue;
        }

        std::sort(eligible_scores.begin(), eligible_scores.end(), std::greater<float>{});
        const float cutoff = eligible_scores[expected_valid - 1U];
        std::size_t ref_gt = 0;
        for (std::size_t j = 0; j < expected_valid; ++j) {
            if (eligible_scores[j] > cutoff) {
                ++ref_gt;
            }
        }
        const std::size_t ref_eq = expected_valid - ref_gt;

        seen.clear();
        seen.reserve(expected_valid);
        std::size_t got_gt = 0;
        std::size_t got_eq = 0;
        float prev_score = std::numeric_limits<float>::infinity();
        std::uint32_t prev_id = 0;

        for (std::size_t j = 0; j < expected_valid; ++j) {
            const std::uint32_t id = row_picks[j];
            if (id == kTopkSkipRow) {
                std::ostringstream os;
                os << "row " << r << " lane " << j << ": premature sentinel (expected_valid=" << expected_valid << ")";
                return fail(os.str());
            }
            if (id < start || id >= start + len) {
                std::ostringstream os;
                os << "row " << r << " lane " << j << ": pick " << id << " outside window [" << start << ", "
                   << (start + len) << ")";
                return fail(os.str());
            }
            if (!seen.insert(id).second) {
                std::ostringstream os;
                os << "row " << r << " lane " << j << ": duplicate pick " << id;
                return fail(os.str());
            }
            const float s = effective_score(scores[row_off + id], bf16_scores);
            if (is_neg_inf(s)) {
                std::ostringstream os;
                os << "row " << r << " lane " << j << ": pick " << id << " has masked score -inf";
                return fail(os.str());
            }
            if (s < cutoff) {
                std::ostringstream os;
                os << "row " << r << " lane " << j << ": pick " << id << " score " << s << " < cutoff " << cutoff;
                return fail(os.str());
            }
            if (s > cutoff) {
                ++got_gt;
            } else {
                ++got_eq;
            }
            if (j > 0U) {
                if (order == TopkOrder::AscendingId && id <= prev_id) {
                    std::ostringstream os;
                    os << "row " << r << " lane " << j << ": AscendingId violated (" << prev_id << " then " << id
                       << ")";
                    return fail(os.str());
                }
                if (order == TopkOrder::DescendingScore && s > prev_score) {
                    std::ostringstream os;
                    os << "row " << r << " lane " << j << ": DescendingScore violated (" << prev_score << " then " << s
                       << ")";
                    return fail(os.str());
                }
            }
            prev_score = s;
            prev_id = id;
        }

        if (got_gt != ref_gt || got_eq != ref_eq) {
            std::ostringstream os;
            os << "row " << r << ": cutoff=" << cutoff << " got (gt=" << got_gt << ", eq=" << got_eq
               << "), expected (gt=" << ref_gt << ", eq=" << ref_eq << ")";
            return fail(os.str());
        }
    }
    return {.ok = true, .error = {}};
}

TopkCheckResult verify_topk_exact_set(
    const TopkCase& tc, std::span<const std::uint32_t> picks, bool bf16_scores, TopkOrder order) {
    return verify_topk_exact_set(tc.scores, tc.windows, tc.rows, tc.T, picks, tc.k, bf16_scores, order);
}

TopkCase make_topk_tie_case(std::uint32_t rows, std::uint32_t T, std::uint32_t k) {
    if (rows < 4U || T < 4096U || k == 0U || k > 512U) {
        throw std::invalid_argument("make_topk_tie_case: requires rows >= 4, T >= 4096, 1 <= k <= 512");
    }
    TopkCase tc;
    tc.name = "ties_straddling_k";
    tc.rows = rows;
    tc.T = T;
    tc.k = k;
    tc.scores.assign(std::size_t{rows} * T, 100.0F);
    tc.windows.assign(std::size_t{rows} * 2, 0U);

    const auto set_win = [&](std::uint32_t r, std::uint32_t start, std::uint32_t len) {
        tc.windows[std::size_t{2} * r] = start;
        tc.windows[(std::size_t{2} * r) + 1] = len;
    };

    // Row 0: window (0, k + 1), tie at 1.0 straddles rank k.
    {
        const std::uint32_t len = k + 1U;
        set_win(0, 0U, len);
        for (std::uint32_t col = 0; col < len; ++col) {
            tc.scores[col] = (col % 4U == 0U) ? 3.0F : 1.0F;
        }
    }
    // Row 1: shifted start=64, len=2048, positive tie at 2.0 straddles rank k.
    {
        const std::uint32_t start = 64U;
        const std::uint32_t len = std::min<std::uint32_t>(T - start, 2048U);
        set_win(1, start, len);
        const std::size_t off = std::size_t{1} * T;
        for (std::uint32_t i = 0; i < len; ++i) {
            float v = 0.5F;
            if (i % 10U == 0U) {
                v = 4.0F;  // ~205 entries
            } else if (i % 3U == 1U) {
                v = 2.0F;  // ~614 entries -> straddles k=512
            }
            tc.scores[off + start + i] = v;
        }
    }
    // Row 2: shifted start=512, len=3500, negative scores with tie at -1.0 straddling rank k.
    {
        const std::uint32_t start = 512U;
        const std::uint32_t len = std::min<std::uint32_t>(T - start, 3500U);
        set_win(2, start, len);
        const std::size_t off = std::size_t{2} * T;
        for (std::uint32_t i = 0; i < len; ++i) {
            float v = -2.0F;
            if (i < 120U) {
                v = -0.5F;
            } else if (i < 120U + 700U) {
                v = -1.0F;  // straddles k=512
            }
            tc.scores[off + start + i] = v;
        }
    }
    // Row 3: all equal (1.5) over (0, 1024).
    {
        const std::uint32_t len = std::min<std::uint32_t>(T, 1024U);
        set_win(3, 0U, len);
        const std::size_t off = std::size_t{3} * T;
        for (std::uint32_t i = 0; i < len; ++i) {
            tc.scores[off + i] = 1.5F;
        }
    }
    return tc;
}

TopkCase make_topk_masked_and_sentinel_case(std::uint32_t rows, std::uint32_t T, std::uint32_t k) {
    if (rows < 10U || T < 1024U || k < 8U || k > 512U) {
        throw std::invalid_argument(
            "make_topk_masked_and_sentinel_case: requires rows >= 10, T >= 1024, 8 <= k <= 512");
    }
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    TopkCase tc;
    tc.name = "masked_and_sentinels";
    tc.rows = rows;
    tc.T = T;
    tc.k = k;
    tc.scores.assign(std::size_t{rows} * T, 50.0F);
    tc.windows.assign(std::size_t{rows} * 2, 0U);

    const auto set_win = [&](std::uint32_t r, std::uint32_t start, std::uint32_t len) {
        tc.windows[std::size_t{2} * r] = start;
        tc.windows[(std::size_t{2} * r) + 1] = len;
    };

    // Row 0: len == 0 -> all sentinels.
    set_win(0, 0U, 0U);

    // Row 1: len == 600 (> k), all -inf -> all sentinels.
    set_win(1, 0U, 600U);
    for (std::uint32_t i = 0; i < 600U; ++i) {
        tc.scores[(std::size_t{1} * T) + i] = kNegInf;
    }

    // Row 2: len == 17 (< k), all -inf -> all sentinels.
    set_win(2, 0U, 17U);
    for (std::uint32_t i = 0; i < 17U; ++i) {
        tc.scores[(std::size_t{2} * T) + i] = kNegInf;
    }

    // Row 3: len == 1, finite -> 1 pick + (k - 1) sentinels.
    set_win(3, 0U, 1U);
    tc.scores[std::size_t{3} * T] = 2.0F;

    // Row 4: len == 7, finite with ties -> 7 picks + (k - 7) sentinels.
    set_win(4, 0U, 7U);
    for (std::uint32_t i = 0; i < 7U; ++i) {
        tc.scores[(std::size_t{4} * T) + i] = (i % 2U == 0U) ? 2.0F : 1.0F;
    }

    // Row 5: len == k - 1 -> (k - 1) picks + 1 sentinel.
    set_win(5, 0U, k - 1U);
    for (std::uint32_t i = 0; i < k - 1U; ++i) {
        tc.scores[(std::size_t{5} * T) + i] = static_cast<float>(i % 7U) - 3.0F;
    }

    // Row 6: len == k -> k picks, 0 sentinels.
    set_win(6, 0U, k);
    for (std::uint32_t i = 0; i < k; ++i) {
        tc.scores[(std::size_t{6} * T) + i] = 1.0F;
    }

    // Row 7: len == 700, 300 finite (< k when k == 512) + 400 -inf -> min(k, 300) picks + sentinels.
    set_win(7, 0U, 700U);
    for (std::uint32_t i = 0; i < 700U; ++i) {
        tc.scores[(std::size_t{7} * T) + i] = (i < 300U) ? (1.0F + static_cast<float>(i % 5U)) : kNegInf;
    }

    // Row 8: len == 700, 600 finite (> k, tie straddling k) + 100 -inf -> k picks, 0 sentinels.
    set_win(8, 0U, 700U);
    for (std::uint32_t i = 0; i < 700U; ++i) {
        if (i % 7U == 0U) {
            tc.scores[(std::size_t{8} * T) + i] = kNegInf;  // 100 masked
        } else if (i < 150U) {
            tc.scores[(std::size_t{8} * T) + i] = 4.0F;
        } else {
            tc.scores[(std::size_t{8} * T) + i] = 2.0F;  // tie straddling k
        }
    }

    // Row 9: shifted start == 128, len == 256 (< k when k == 512) with +50.0 traps outside window.
    set_win(9, 128U, 256U);
    for (std::uint32_t i = 0; i < 256U; ++i) {
        tc.scores[(std::size_t{9} * T) + 128U + i] = (i % 4U == 0U) ? 3.0F : 1.0F;
    }

    return tc;
}

TopkCase make_topk_exit_3521_case(std::uint32_t rows, std::uint32_t T, std::uint32_t k) {
    if (rows < 2U || T < 3552U || k < 64U || k > 512U) {
        throw std::invalid_argument("make_topk_exit_3521_case: requires rows >= 2, T >= 3552, 64 <= k <= 512");
    }
    TopkCase tc;
    tc.name = "exit_3521_groups";
    tc.rows = rows;
    tc.T = T;
    tc.k = k;
    tc.scores.assign(std::size_t{rows} * T, 100.0F);
    tc.windows.assign(std::size_t{rows} * 2, 0U);

    // Row 0: window (0, 3521) — blocks 0..31 and 3,520 hold the highest BF16 scores (> all other blocks),
    // with remaining top-k filled from lower-scoring groups including a tie group straddling rank k.
    tc.windows[0] = 0U;
    tc.windows[1] = 3521U;
    for (std::uint32_t col = 0; col < 3521U; ++col) {
        tc.scores[col] = 1.0F;
    }
    for (std::uint32_t col = 0; col < 32U; ++col) {
        tc.scores[col] = 16.0F;
    }
    tc.scores[3520U] = 16.0F;
    for (std::uint32_t col = 100U; col < 300U; ++col) {
        tc.scores[col] = 8.0F;
    }
    for (std::uint32_t col = 500U; col < 1100U; ++col) {
        tc.scores[col] = 4.0F;  // 33 + 200 = 233 < 512 < 833 -> tie straddling rank 512
    }

    // Row 1: window (0, 3521) — block 3,520 uniquely highest (32.0), blocks 0..31 second (16.0), negative ties.
    tc.windows[2] = 0U;
    tc.windows[3] = 3521U;
    const std::size_t off1 = std::size_t{1} * T;
    for (std::uint32_t col = 0; col < 3521U; ++col) {
        tc.scores[off1 + col] = -4.0F;
    }
    for (std::uint32_t col = 0; col < 32U; ++col) {
        tc.scores[off1 + col] = 16.0F;
    }
    tc.scores[off1 + 3520U] = 32.0F;
    for (std::uint32_t col = 64U; col < 164U; ++col) {
        tc.scores[off1 + col] = -1.0F;
    }
    for (std::uint32_t col = 200U; col < 900U; ++col) {
        tc.scores[off1 + col] = -2.0F;  // straddles rank 512
    }

    return tc;
}

TopkCheckResult check_dispatch_threshold(
    std::uint32_t threshold_len,
    std::uint32_t rows,
    std::uint32_t T,
    std::string_view expected_below,
    std::string_view expected_above,
    const std::function<TopkDispatchOutcome(const TopkCase&)>& eval,
    std::uint32_t k,
    bool bf16_scores,
    TopkOrder order) {
    if (threshold_len == 0U || threshold_len > T || rows == 0U || k == 0U) {
        return fail("check_dispatch_threshold: invalid threshold/rows/T/k");
    }

    const TopkCase below = build_threshold_case("threshold_below", rows, T, threshold_len - 1U, k);
    const TopkDispatchOutcome out_below = eval(below);
    if (out_below.kernel_tag != expected_below) {
        return fail(
            "threshold T-1 (" + std::to_string(threshold_len - 1U) + "): expected kernel_tag '" +
            std::string(expected_below) + "', got '" + out_below.kernel_tag + "'");
    }
    if (const TopkCheckResult r = verify_topk_exact_set(below, out_below.picks, bf16_scores, order); !r.ok) {
        return fail("threshold T-1 (" + std::to_string(threshold_len - 1U) + "): " + r.error);
    }

    const TopkCase above = build_threshold_case("threshold_above", rows, T, threshold_len, k);
    const TopkDispatchOutcome out_above = eval(above);
    if (out_above.kernel_tag != expected_above) {
        return fail(
            "threshold T (" + std::to_string(threshold_len) + "): expected kernel_tag '" + std::string(expected_above) +
            "', got '" + out_above.kernel_tag + "'");
    }
    if (const TopkCheckResult r = verify_topk_exact_set(above, out_above.picks, bf16_scores, order); !r.ok) {
        return fail("threshold T (" + std::to_string(threshold_len) + "): " + r.error);
    }

    return {.ok = true, .error = {}};
}

}  // namespace ttiom::test::qwen4
