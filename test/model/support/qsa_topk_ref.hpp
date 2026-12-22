// SPDX-License-Identifier: Apache-2.0

// Pure-host synthetic top-k reference, exact tie-set verifier, synthetic case builders (including the Exit 3,521-group
// case), and dispatch-threshold helper matching topk_large_indices's sentinel and tie-set contract.

#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ttiom::test::qwen4 {

inline constexpr std::uint32_t kTopkSkipRow = 0xFFFF'FFFFU;
inline constexpr std::uint32_t kTopkK = 512U;

enum class TopkOrder : std::uint8_t { Any, AscendingId, DescendingScore, FusedBf16 };

struct TopkCheckResult {
    bool ok = true;
    std::string error{};

    explicit operator bool() const { return ok; }
};

struct TopkCase {
    std::string name{};
    std::uint32_t rows = 0;
    std::uint32_t T = 0;
    std::uint32_t k = kTopkK;
    std::vector<float> scores{};         // [rows, T]
    std::vector<std::uint32_t> windows;  // [rows, 2]: (start, len) per row
};

struct TopkDispatchOutcome {
    std::vector<std::uint32_t> picks{};
    std::string kernel_tag{};
};

// Round-to-nearest-even FP32 <-> BF16 conversion (pure host; no tt-metal headers).
std::uint16_t float_to_bf16_bits(float x);
float bf16_bits_to_float(std::uint16_t bits);
float round_to_bf16(float x);

// Host full-sort reference: selects up to k highest-scoring non-(-inf) column IDs per row in [start, start + len),
// breaking ties by lower ID, optionally re-sorting valid picks into AscendingId order, and padding remaining lanes with
// kTopkSkipRow (0xFFFFFFFF). Throws std::invalid_argument on mismatched sizes, out-of-range windows, or NaN in-window.
std::vector<std::uint32_t> full_sort_topk(
    std::span<const float> scores,
    std::span<const std::uint32_t> windows,
    std::uint32_t rows,
    std::uint32_t T,
    std::uint32_t k = kTopkK,
    bool bf16_scores = true,
    TopkOrder order = TopkOrder::DescendingScore);

std::vector<std::uint32_t> full_sort_topk(
    const TopkCase& tc, bool bf16_scores = true, TopkOrder order = TopkOrder::DescendingScore);

// Verifies picks [rows, k] against the exact top-k tie-set contract (matching topk_large_indices):
// - expected_valid = min(k, count of non-(-inf) scores in [start, start + len));
// - picks[0..expected_valid) are unique, in [start, start + len), non-(-inf), score >= cutoff, with no unselected
//   in-window index having score > cutoff and the exact reference count at score == cutoff;
// - picks[expected_valid..k) all equal kTopkSkipRow;
// - optional AscendingId, DescendingScore or per-row FusedBf16 order on picks[0..expected_valid).
TopkCheckResult verify_topk_exact_set(
    std::span<const float> scores,
    std::span<const std::uint32_t> windows,
    std::uint32_t rows,
    std::uint32_t T,
    std::span<const std::uint32_t> picks,
    std::uint32_t k = kTopkK,
    bool bf16_scores = true,
    TopkOrder order = TopkOrder::Any);

TopkCheckResult verify_topk_exact_set(
    const TopkCase& tc,
    std::span<const std::uint32_t> picks,
    bool bf16_scores = true,
    TopkOrder order = TopkOrder::Any);

// Synthetic cases (all window starts are multiples of 8 for topk_large_indices compatibility).
// Tie groups straddling rank k (positive ties, negative ties, all-equal rows, non-zero starts, out-of-window traps).
TopkCase make_topk_tie_case(std::uint32_t rows = 32, std::uint32_t T = 4096, std::uint32_t k = kTopkK);

// All-masked (-inf) rows, len == 0, 0 < len < k, partial -inf rows, exact len == k, and mixed active/idle rows.
TopkCase make_topk_masked_and_sentinel_case(std::uint32_t rows = 32, std::uint32_t T = 1024, std::uint32_t k = kTopkK);

// Mandatory Exit 3,521-group (14,084-token) case: T >= 3552, window (0, 3521), blocks 0..31 and 3,520 hold the highest
// BF16 scores (> all other blocks), with a tie group straddling rank k among lower-scoring blocks.
TopkCase make_topk_exit_3521_case(std::uint32_t rows = 32, std::uint32_t T = 3552, std::uint32_t k = kTopkK);

// Evaluates paired inputs at window length (threshold_len - 1) and threshold_len via `eval`, asserting
// verify_topk_exact_set on both and checking kernel_tag == expected_below / expected_above.
TopkCheckResult check_dispatch_threshold(
    std::uint32_t threshold_len,
    std::uint32_t rows,
    std::uint32_t T,
    std::string_view expected_below,
    std::string_view expected_above,
    const std::function<TopkDispatchOutcome(const TopkCase&)>& eval,
    std::uint32_t k = kTopkK,
    bool bf16_scores = true,
    TopkOrder order = TopkOrder::Any);

}  // namespace ttiom::test::qwen4
