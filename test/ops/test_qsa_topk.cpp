// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "ops/qsa_topk/plan.hpp"
#include "ttiom/ops/qsa_topk.hpp"
#include "ttnn_compat/indexer_ops.hpp"

using namespace ttiom::ops;
using namespace ttiom::ops::detail;
using tt::tt_metal::BufferType;
using tt::tt_metal::Layout;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;
using ttnn::Tensor;

namespace {

float bf16_bits_to_float(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

std::uint16_t float_to_bf16_bits(float v) noexcept { return std::bit_cast<std::uint16_t>(bfloat16(v)); }

// Standalone host full-sort reference matching QSA-HARNESS's exact tie-set contract.
// Ranks finite / +inf scores in [start_r, min(T, start_r + len_r)) by (ordered_key DESC, local_offset ASC),
// excluding -inf and NaN (which become skip_row sentinels), and orders the selected n <= k IDs per `order`.
std::vector<std::uint32_t> full_sort_topk(
    const std::vector<std::uint32_t>& ordered_keys,
    const std::vector<std::uint32_t>& windows,
    std::uint32_t rows,
    std::uint32_t width,
    std::uint32_t neg_inf_ordered,
    QsaTopkOrder order,
    bool shortcut_enabled = false,
    std::uint32_t m_live = kQsaTopkRows) {
    std::vector<std::uint32_t> out(std::size_t{rows} * kQsaTopkK, skip_row);
    const std::uint32_t live = std::min(rows, m_live);
    for (std::uint32_t r = 0; r < live; ++r) {
        const std::uint32_t raw_start = windows[2U * r];
        const std::uint32_t raw_len = windows[2U * r + 1U];
        const std::uint32_t start = (raw_start < width) ? raw_start : 0U;
        const std::uint32_t len = (raw_start < width) ? std::min(raw_len, width - raw_start) : 0U;
        std::uint32_t* dst = out.data() + std::size_t{r} * kQsaTopkK;

        if (shortcut_enabled && order != QsaTopkOrder::DescendingScore && len <= kQsaTopkK) {
            for (std::uint32_t i = 0; i < len; ++i) {
                dst[i] = start + i;
            }
            continue;
        }

        std::vector<std::pair<std::uint32_t, std::uint32_t>> cand;
        cand.reserve(len);
        const std::size_t row_off = std::size_t{r} * width;
        for (std::uint32_t i = 0; i < len; ++i) {
            const std::uint32_t k = ordered_keys[row_off + start + i];
            if (k > neg_inf_ordered) {
                cand.emplace_back(k, start + i);
            }
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            return a.second < b.second;
        });
        const std::size_t n = std::min<std::size_t>(kQsaTopkK, cand.size());
        cand.resize(n);
        if (order == QsaTopkOrder::AscendingId) {
            std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        }
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] = cand[i].second;
        }
    }
    return out;
}

struct ExactSetCheckResult {
    bool ok = true;
    std::string reason;
};

// Independent exact tie-set checker matching QSA-HARNESS's verify_topk_exact_set contract.
ExactSetCheckResult verify_topk_exact_set(
    const std::vector<std::uint32_t>& ordered_keys,
    const std::vector<std::uint32_t>& windows,
    const std::vector<std::uint32_t>& picks,
    std::uint32_t rows,
    std::uint32_t width,
    std::uint32_t neg_inf_ordered,
    std::optional<QsaTopkOrder> required_order = std::nullopt,
    bool shortcut_enabled = false,
    std::uint32_t m_live = kQsaTopkRows) {
    if (picks.size() != std::size_t{rows} * kQsaTopkK) {
        return {false, "picks size mismatch"};
    }
    const std::uint32_t live = std::min(rows, m_live);
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint32_t* row_picks = picks.data() + std::size_t{r} * kQsaTopkK;
        if (r >= live) {
            for (std::uint32_t j = 0; j < kQsaTopkK; ++j) {
                if (row_picks[j] != skip_row) {
                    return {false, "inactive row " + std::to_string(r) + " has non-sentinel"};
                }
            }
            continue;
        }

        const std::uint32_t raw_start = windows[2U * r];
        const std::uint32_t raw_len = windows[2U * r + 1U];
        const std::uint32_t start = (raw_start < width) ? raw_start : 0U;
        const std::uint32_t len = (raw_start < width) ? std::min(raw_len, width - raw_start) : 0U;

        if (shortcut_enabled && required_order == QsaTopkOrder::AscendingId && len <= kQsaTopkK) {
            for (std::uint32_t j = 0; j < kQsaTopkK; ++j) {
                const std::uint32_t want = (j < len) ? (start + j) : skip_row;
                if (row_picks[j] != want) {
                    return {false, "shortcut row " + std::to_string(r) + " mismatch at lane " + std::to_string(j)};
                }
            }
            continue;
        }

        // Gather all valid (non--inf, non-NaN) keys in [start, start + len).
        const std::size_t row_off = std::size_t{r} * width;
        std::vector<std::uint32_t> valid_keys;
        valid_keys.reserve(len);
        for (std::uint32_t i = 0; i < len; ++i) {
            const std::uint32_t k = ordered_keys[row_off + start + i];
            if (k > neg_inf_ordered) {
                valid_keys.push_back(k);
            }
        }
        const std::size_t expected_n = std::min<std::size_t>(kQsaTopkK, valid_keys.size());
        std::sort(valid_keys.begin(), valid_keys.end(), std::greater<std::uint32_t>{});

        std::uint32_t cutoff = 0U;
        std::size_t expected_gt = 0;
        std::size_t expected_eq = 0;
        if (expected_n > 0) {
            cutoff = valid_keys[expected_n - 1U];
            for (std::size_t i = 0; i < expected_n; ++i) {
                if (valid_keys[i] > cutoff) {
                    ++expected_gt;
                } else {
                    ++expected_eq;
                }
            }
        }

        // First expected_n lanes must be valid, distinct, in-window IDs; remaining lanes must be skip_row.
        std::vector<std::uint32_t> seen;
        seen.reserve(expected_n);
        std::size_t got_gt = 0;
        std::size_t got_eq = 0;
        for (std::uint32_t j = 0; j < kQsaTopkK; ++j) {
            const std::uint32_t id = row_picks[j];
            if (j >= expected_n) {
                if (id != skip_row) {
                    return {false, "row " + std::to_string(r) + " expected sentinel at lane " + std::to_string(j)};
                }
                continue;
            }
            if (id < start || id >= start + len) {
                return {false, "row " + std::to_string(r) + " out-of-window id at lane " + std::to_string(j)};
            }
            const std::uint32_t k = ordered_keys[row_off + id];
            if (k <= neg_inf_ordered) {
                return {false, "row " + std::to_string(r) + " selected -inf/NaN at lane " + std::to_string(j)};
            }
            if (k < cutoff) {
                return {
                    false, "row " + std::to_string(r) + " selected score below cutoff at lane " + std::to_string(j)};
            }
            if (k > cutoff) {
                ++got_gt;
            } else {
                ++got_eq;
            }
            if (required_order.has_value() && j > 0) {
                const std::uint32_t prev_id = row_picks[j - 1U];
                if (*required_order == QsaTopkOrder::AscendingId) {
                    if (id <= prev_id) {
                        return {
                            false, "row " + std::to_string(r) + " not strictly ascending at lane " + std::to_string(j)};
                    }
                } else {
                    const std::uint32_t prev_k = ordered_keys[row_off + prev_id];
                    if (k > prev_k) {
                        return {
                            false,
                            "row " + std::to_string(r) + " not non-increasing score at lane " + std::to_string(j)};
                    }
                }
            }
            seen.push_back(id);
        }
        std::sort(seen.begin(), seen.end());
        if (std::adjacent_find(seen.begin(), seen.end()) != seen.end()) {
            return {false, "row " + std::to_string(r) + " duplicate id"};
        }
        if (got_gt != expected_gt || got_eq != expected_eq) {
            return {false, "row " + std::to_string(r) + " gt/eq count mismatch against cutoff"};
        }
    }
    return {true, {}};
}

// Mandatory Exit 3,521-group (14,084-token) exactness fixture: blocks 0..31 and 3,520 score highest,
// remaining top-512 filled from lower-scoring groups including a tie group straddling rank 512.
std::vector<std::uint16_t> make_exit_3521_bf16_row(std::uint32_t width, std::uint32_t start) {
    std::vector<std::uint16_t> row(width, float_to_bf16_bits(100.0F));  // poison outside window
    for (std::uint32_t i = 0; i < 3521U; ++i) {
        float val = 1.0F;
        if (i < 32U) {
            val = 64.0F - static_cast<float>(i) * 0.25F;  // 32 highest blocks
        } else if (i == 3520U) {
            val = 50.0F;  // last group (block 3,520) must be selected!
        } else if (i < 450U) {
            val = 10.0F;  // 418 blocks strictly above tie cutoff
        } else if (i < 1200U) {
            val = 5.0F;  // 750-wide tie group straddling rank 512 (32 + 1 + 418 = 451 > 5.0; need 61 of 750)
        } else {
            val = -2.0F - static_cast<float>(i % 17U) * 0.125F;
        }
        row[start + i] = float_to_bf16_bits(val);
    }
    return row;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("bf16_to_ordered is strictly monotonic over all 65,536 bit patterns") {
        // Check special values.
        CHECK(bf16_to_ordered(0xFF80U) == kQsaTopkBf16NegInfOrdered);  // -inf
        CHECK(bf16_to_ordered(0x8000U) == bf16_to_ordered(0x0000U));   // -0.0 == +0.0
        CHECK(bf16_to_ordered(0x0000U) == 0x8000U);
        CHECK(bf16_to_ordered(0x7F80U) == 0xFF80U);  // +inf
        CHECK(bf16_to_ordered(0xFF7FU) == 0x0080U);  // -max_finite > -inf

        std::vector<std::pair<float, std::uint16_t>> finite_and_posinf;
        finite_and_posinf.reserve(65536);
        for (std::uint32_t raw = 0; raw < 65536U; ++raw) {
            const auto bits = static_cast<std::uint16_t>(raw);
            const std::uint16_t ord = bf16_to_ordered(bits);
            const float f = bf16_bits_to_float(bits);
            if (std::isnan(f)) {
                CHECK(ord == 0U);
                CHECK(ord < kQsaTopkBf16NegInfOrdered);
            } else if (bits == 0xFF80U) {
                CHECK(ord == kQsaTopkBf16NegInfOrdered);
            } else {
                CHECK(ord > kQsaTopkBf16NegInfOrdered);
                if (bits != 0x8000U) {  // -0.0 tested separately for equality with +0.0
                    finite_and_posinf.emplace_back(f, ord);
                }
            }
        }
        std::sort(finite_and_posinf.begin(), finite_and_posinf.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        for (std::size_t i = 1; i < finite_and_posinf.size(); ++i) {
            REQUIRE(finite_and_posinf[i - 1U].first < finite_and_posinf[i].first);
            REQUIRE(finite_and_posinf[i - 1U].second < finite_and_posinf[i].second);
        }
    }

    TEST_CASE("fp32_to_ordered preserves ordering on edge values and random pairs") {
        const float inf = std::numeric_limits<float>::infinity();
        const float max_f = std::numeric_limits<float>::max();
        const float min_n = std::numeric_limits<float>::min();
        const float denorm = std::numeric_limits<float>::denorm_min();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float snan = std::numeric_limits<float>::signaling_NaN();

        CHECK(fp32_to_ordered(std::bit_cast<std::uint32_t>(qnan)) == 0U);
        CHECK(fp32_to_ordered(std::bit_cast<std::uint32_t>(-qnan)) == 0U);
        CHECK(fp32_to_ordered(std::bit_cast<std::uint32_t>(snan)) == 0U);
        CHECK(fp32_to_ordered(0x7F800001U) == 0U);
        CHECK(fp32_to_ordered(0xFFFFFFFFU) == 0U);
        CHECK(fp32_to_ordered(std::bit_cast<std::uint32_t>(-inf)) == kQsaTopkFp32NegInfOrdered);
        CHECK(fp32_to_ordered(0x80000000U) == fp32_to_ordered(0x00000000U));

        const std::vector<float> ladder = {
            -inf, -max_f, -1e10F, -1.0F, -min_n, -denorm, 0.0F, denorm, min_n, 1.0F, 1e10F, max_f, inf};
        for (std::size_t i = 1; i < ladder.size(); ++i) {
            const std::uint32_t a = fp32_to_ordered(std::bit_cast<std::uint32_t>(ladder[i - 1U]));
            const std::uint32_t b = fp32_to_ordered(std::bit_cast<std::uint32_t>(ladder[i]));
            CHECK(a < b);
        }

        std::mt19937 rng(42U);
        std::uniform_int_distribution<std::uint32_t> dist(0U, 0xFFFFFFFFU);
        for (int i = 0; i < 10000; ++i) {
            const std::uint32_t ba = dist(rng);
            const std::uint32_t bb = dist(rng);
            const float fa = std::bit_cast<float>(ba);
            const float fb = std::bit_cast<float>(bb);
            const std::uint32_t oa = fp32_to_ordered(ba);
            const std::uint32_t ob = fp32_to_ordered(bb);
            if (std::isnan(fa)) {
                CHECK(oa == 0U);
            } else if (fa == -inf) {
                CHECK(oa == kQsaTopkFp32NegInfOrdered);
            } else {
                CHECK(oa > kQsaTopkFp32NegInfOrdered);
            }
            if (!std::isnan(fa) && !std::isnan(fb)) {
                if (fa < fb) {
                    CHECK(oa < ob);
                } else if (fa > fb) {
                    CHECK(oa > ob);
                } else {
                    CHECK(oa == ob);
                }
            }
        }
    }

    TEST_CASE("plan_qsa_topk grid sizing, L1 layout alignment and non-overlap, and group partitioning") {
        constexpr std::uint64_t kP150aL1 = 1350ULL << 10U;

        for (const DataType dt : {DataType::BFLOAT16, DataType::FLOAT32}) {
            for (const QsaTopkOrder ord :
                 {QsaTopkOrder::AscendingId, QsaTopkOrder::DescendingScore, QsaTopkOrder::FusedBf16}) {
                if (ord == QsaTopkOrder::FusedBf16 && dt == DataType::FLOAT32) {
                    CHECK_THROWS_AS(plan_qsa_topk(11U, 10U, kP150aL1, dt, ord), std::invalid_argument);
                    continue;
                }
                const QsaTopkPlan p = plan_qsa_topk(11U, 10U, kP150aL1, dt, ord);
                CHECK(p.grid_w == 8U);
                CHECK(p.grid_h == 8U);
                CHECK(p.total_cores == 64U);
                CHECK(p.worker_grid.ranges().size() == 1U);
                CHECK(p.worker_grid.num_cores() == 64U);
                CHECK(p.is_fp32 == (dt == DataType::FLOAT32));
                CHECK(p.order_desc == (ord != QsaTopkOrder::AscendingId));

                const auto& l = p.l1;
                struct Region {
                    std::uint32_t off;
                    std::uint32_t len;
                };
                const std::vector<Region> regions = {
                    {l.scores_off, l.scores_bytes},
                    {l.active_off, l.active_bytes},
                    {l.hist_row_off, l.hist_row_bytes},
                    {l.hist_col_off, l.hist_col_bytes},
                    {l.nc_hist_off, l.nc_hist_bytes},
                    {l.my_hist_off, l.my_hist_bytes},
                    {l.counts_all_off, l.counts_all_bytes},
                    {l.bcast_off, l.bcast_bytes},
                    {l.out_ids_off, l.out_ids_bytes},
                    {l.split_hist_off, l.split_hist_bytes},
                    {l.meta_off, l.meta_bytes},
                    {l.win_stage_off, l.win_stage_bytes},
                    {l.sync_off, l.sync_bytes},
                };
                std::uint32_t cursor = 0U;
                for (const Region& r : regions) {
                    CHECK(r.off % kQsaTopkAlignBytes == 0U);
                    CHECK(r.len % kQsaTopkAlignBytes == 0U);
                    CHECK(r.off == cursor);
                    cursor += r.len;
                }
                CHECK(cursor == l.total_aligned_bytes);
                CHECK(l.cb_alloc_bytes == l.total_aligned_bytes + kQsaTopkAlignBytes);
                CHECK(l.cb_alloc_bytes <= kP150aL1);
                const std::uint32_t min_bcast =
                    ((p.grid_w * 4U + 4U) * 4U + kQsaTopkAlignBytes - 1U) / kQsaTopkAlignBytes * kQsaTopkAlignBytes;
                CHECK(l.bcast_bytes >= min_bcast);
                if (!p.is_fp32) {
                    CHECK(l.active_bytes == 0U);
                    CHECK(l.cb_alloc_bytes < (64U << 10U));
                } else {
                    CHECK(l.active_bytes == kQsaTopkMaxL1Keys * 4U);
                    CHECK(l.cb_alloc_bytes < (192U << 10U));
                }
                if (!p.order_desc) {
                    CHECK(l.out_ids_bytes == kQsaTopkK * sizeof(std::uint32_t));
                    CHECK(l.split_hist_bytes == 0U);
                } else {
                    CHECK(l.out_ids_bytes == kQsaTopkK * 2U * sizeof(std::uint32_t));
                    CHECK(l.split_hist_bytes == kQsaTopkHistBins * sizeof(std::uint16_t));
                }
            }
        }

        // Smaller / non-pow2 grids clamp down to largest power-of-2 <= min(8, dim), and 8x1 bcast still fits Row-0
        // partition table.
        {
            const QsaTopkPlan p8x1 = plan_qsa_topk(8U, 1U, kP150aL1, DataType::BFLOAT16, QsaTopkOrder::FusedBf16);
            CHECK(p8x1.grid_w == 8U);
            CHECK(p8x1.grid_h == 1U);
            const std::uint32_t min_bcast_8x1 =
                ((8U * 4U + 4U) * 4U + kQsaTopkAlignBytes - 1U) / kQsaTopkAlignBytes * kQsaTopkAlignBytes;
            CHECK(p8x1.l1.bcast_bytes >= min_bcast_8x1);
        }
        CHECK(plan_qsa_topk(7U, 5U, kP150aL1, DataType::BFLOAT16, QsaTopkOrder::AscendingId).grid_w == 4U);
        CHECK(plan_qsa_topk(7U, 5U, kP150aL1, DataType::BFLOAT16, QsaTopkOrder::AscendingId).grid_h == 4U);
        CHECK(plan_qsa_topk(1U, 1U, kP150aL1, DataType::BFLOAT16, QsaTopkOrder::AscendingId).total_cores == 1U);

        // Dynamic group partitioning on 8x8.
        CHECK(partition_qsa_topk_groups(8U, 8U, 0U).num_groups == 0U);
        {
            const auto g1 = partition_qsa_topk_groups(8U, 8U, 1U);
            CHECK(g1.num_groups == 1U);
            CHECK(g1.rows_per_group == 8U);
            CHECK(g1.group_cores == 64U);
            const auto g2 = partition_qsa_topk_groups(8U, 8U, 2U);
            CHECK(g2.num_groups == 2U);
            CHECK(g2.rows_per_group == 4U);
            CHECK(g2.group_cores == 32U);
            const auto g3 = partition_qsa_topk_groups(8U, 8U, 3U);
            CHECK(g3.num_groups == 4U);
            CHECK(g3.rows_per_group == 2U);
            CHECK(g3.group_cores == 16U);
            const auto g4 = partition_qsa_topk_groups(8U, 8U, 4U);
            CHECK(g4.num_groups == 4U);
            CHECK(g4.rows_per_group == 2U);
            CHECK(g4.group_cores == 16U);
            const auto g5 = partition_qsa_topk_groups(8U, 8U, 5U);
            CHECK(g5.num_groups == 8U);
            CHECK(g5.rows_per_group == 1U);
            CHECK(g5.group_cores == 8U);
            const auto g32 = partition_qsa_topk_groups(8U, 8U, 32U);
            CHECK(g32.num_groups == 8U);
            CHECK(g32.rows_per_group == 1U);
            CHECK(g32.group_cores == 8U);
            // Clamped on 4x4 grid.
            const auto g32_4x4 = partition_qsa_topk_groups(4U, 4U, 32U);
            CHECK(g32_4x4.num_groups == 4U);
            CHECK(g32_4x4.rows_per_group == 1U);
            CHECK(g32_4x4.group_cores == 4U);
        }

        // Invalid inputs rejected.
        CHECK_THROWS_AS(
            plan_qsa_topk(11U, 10U, kP150aL1, DataType::BFLOAT8_B, QsaTopkOrder::AscendingId), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_qsa_topk(11U, 10U, kP150aL1, DataType::UINT32, QsaTopkOrder::AscendingId), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_qsa_topk(0U, 10U, kP150aL1, DataType::BFLOAT16, QsaTopkOrder::AscendingId), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_qsa_topk(11U, 10U, 4096ULL, DataType::BFLOAT16, QsaTopkOrder::AscendingId), std::invalid_argument);
    }

    TEST_CASE("partition_qsa_topk_active and qsa_topk_use_u16_hist cover all regimes and u16 overflow boundary") {
        // Degenerate zero grid.
        CHECK(partition_qsa_topk_active(0U, 8U, 2048U).active_cores == 0U);
        CHECK(partition_qsa_topk_active(8U, 0U, 2048U).active_cores == 0U);

        // 8x8 group (M_live = 1): 1-level 8x1 for <= 8192, 8x2 for <= 16384, 8x4 for <= 32768, 8x8 above.
        {
            const auto a512 = partition_qsa_topk_active(8U, 8U, 512U);
            CHECK(a512.active_w == 8U);
            CHECK(a512.active_h == 1U);
            CHECK(a512.active_cores == 8U);

            const auto a2048 = partition_qsa_topk_active(8U, 8U, 2048U);
            CHECK(a2048.active_w == 8U);
            CHECK(a2048.active_h == 1U);
            CHECK(a2048.active_cores == 8U);

            const auto a4096 = partition_qsa_topk_active(8U, 8U, 4096U);
            CHECK(a4096.active_w == 8U);
            CHECK(a4096.active_h == 1U);
            CHECK(a4096.active_cores == 8U);

            const auto a8192 = partition_qsa_topk_active(8U, 8U, 8192U);
            CHECK(a8192.active_w == 8U);
            CHECK(a8192.active_h == 1U);
            CHECK(a8192.active_cores == 8U);

            const auto a16384 = partition_qsa_topk_active(8U, 8U, 16384U);
            CHECK(a16384.active_w == 8U);
            CHECK(a16384.active_h == 2U);
            CHECK(a16384.active_cores == 16U);

            const auto a32768 = partition_qsa_topk_active(8U, 8U, 32768U);
            CHECK(a32768.active_w == 8U);
            CHECK(a32768.active_h == 4U);
            CHECK(a32768.active_cores == 32U);

            const auto a65536 = partition_qsa_topk_active(8U, 8U, 65536U);
            CHECK(a65536.active_w == 8U);
            CHECK(a65536.active_h == 8U);
            CHECK(a65536.active_cores == 64U);

            const auto a131072 = partition_qsa_topk_active(8U, 8U, 131072U);
            CHECK(a131072.active_w == 8U);
            CHECK(a131072.active_h == 8U);
            CHECK(a131072.active_cores == 64U);
        }

        // Sweep M_live = 1..32 and len_r in 512..524288 on 8x8, 4x4, 2x2, 1x1 grids: active rectangle always fits
        // within group and is non-empty.
        for (const auto [gw, gh] :
             std::vector<std::pair<std::uint32_t, std::uint32_t>>{{8, 8}, {4, 4}, {2, 2}, {1, 1}}) {
            for (const std::uint32_t m_live : {1U, 2U, 3U, 4U, 5U, 8U, 16U, 32U}) {
                const auto grp = partition_qsa_topk_groups(gw, gh, m_live);
                for (const std::uint32_t len_r :
                     {512U, 513U, 2048U, 4096U, 8192U, 16384U, 32768U, 65536U, 131072U, 524288U}) {
                    const auto act = partition_qsa_topk_active(gw, grp.rows_per_group, len_r);
                    CHECK(act.active_w >= 1U);
                    CHECK(act.active_w <= gw);
                    CHECK(act.active_h >= 1U);
                    CHECK(act.active_h <= grp.rows_per_group);
                    CHECK(act.active_cores == act.active_w * act.active_h);
                }
            }
        }

        // Exact u16 histogram boundary: chunk_elems <= kQsaTopkMaxL1Keys (16,384) and chunk_elems * active_w <= 65535.
        CHECK(qsa_topk_use_u16_hist(kQsaTopkMaxL1Keys, 1U));
        CHECK_FALSE(qsa_topk_use_u16_hist(kQsaTopkMaxL1Keys + 1U, 1U));
        CHECK(qsa_topk_use_u16_hist(16383U, 4U));             // 65,532 <= 65,535
        CHECK_FALSE(qsa_topk_use_u16_hist(16384U, 4U));       // 65,536 > 65,535
        CHECK(qsa_topk_use_u16_hist(8191U, 8U));              // 65,528 <= 65,535
        CHECK_FALSE(qsa_topk_use_u16_hist(8192U, 8U));        // 65,536 > 65,535 (500K M_live=4 boundary)
        CHECK(qsa_topk_use_u16_hist(2048U, 8U));              // 16,384 <= 65,535 (500K M_live=1)
        CHECK_FALSE(qsa_topk_use_u16_hist(0x40000000U, 8U));  // 32-bit multiply overflow must not wrap
    }

    TEST_CASE("full_sort_topk and verify_topk_exact_set pass Exit 3521 fixture and catch negative mutations") {
        constexpr std::uint32_t kT = 4096U;
        constexpr std::uint32_t kStart = 128U;
        const std::vector<std::uint16_t> bf_row = make_exit_3521_bf16_row(kT, kStart);
        std::vector<std::uint32_t> ord_keys(kT);
        for (std::uint32_t i = 0; i < kT; ++i) {
            ord_keys[i] = bf16_to_ordered(bf_row[i]);
        }
        const std::vector<std::uint32_t> windows = {kStart, 3521U};

        for (const QsaTopkOrder ord : {QsaTopkOrder::AscendingId, QsaTopkOrder::DescendingScore}) {
            const auto picks = full_sort_topk(ord_keys, windows, 1U, kT, kQsaTopkBf16NegInfOrdered, ord);
            const auto res = verify_topk_exact_set(ord_keys, windows, picks, 1U, kT, kQsaTopkBf16NegInfOrdered, ord);
            CHECK_MESSAGE(res.ok, res.reason);

            // Blocks 0..31 and 3,520 (offset by kStart) must all be present.
            for (std::uint32_t b = 0; b < 32U; ++b) {
                CHECK(std::find(picks.begin(), picks.end(), kStart + b) != picks.end());
            }
            CHECK(std::find(picks.begin(), picks.end(), kStart + 3520U) != picks.end());

            // Negative mutation 1: drop block 3,520 and replace with an unselected lower-scoring block.
            {
                auto bad = picks;
                auto it = std::find(bad.begin(), bad.end(), kStart + 3520U);
                REQUIRE(it != bad.end());
                *it = kStart + 2000U;
                CHECK_FALSE(verify_topk_exact_set(ord_keys, windows, bad, 1U, kT, kQsaTopkBf16NegInfOrdered, ord).ok);
            }
            // Negative mutation 2: duplicate an ID.
            {
                auto bad = picks;
                bad[10] = bad[0];
                CHECK_FALSE(
                    verify_topk_exact_set(ord_keys, windows, bad, 1U, kT, kQsaTopkBf16NegInfOrdered, std::nullopt).ok);
            }
            // Negative mutation 3: out-of-window ID (poisoned with score 100.0).
            {
                auto bad = picks;
                bad[0] = 0U;
                CHECK_FALSE(
                    verify_topk_exact_set(ord_keys, windows, bad, 1U, kT, kQsaTopkBf16NegInfOrdered, std::nullopt).ok);
            }
            // Negative mutation 4: order violation.
            {
                auto bad = picks;
                std::swap(bad[0], bad[511]);
                CHECK_FALSE(verify_topk_exact_set(ord_keys, windows, bad, 1U, kT, kQsaTopkBf16NegInfOrdered, ord).ok);
            }
        }
    }
}

namespace {

TensorSpec rm_spec(const ttnn::Shape& shape, DataType dt, const MemoryConfig& mc = MemoryConfig{}) {
    return TensorSpec(shape, TensorLayout(dt, PageConfig(Layout::ROW_MAJOR), mc));
}

Tensor upload_bf16_scores(ttnn::MeshDevice& dev, const std::vector<std::uint16_t>& bits, std::uint32_t width) {
    std::vector<bfloat16> vals(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        vals[i] = std::bit_cast<bfloat16>(bits[i]);
    }
    return Tensor::from_vector(vals, rm_spec(ttnn::Shape({1, 1, kQsaTopkRows, width}), DataType::BFLOAT16), &dev);
}

Tensor upload_fp32_scores(ttnn::MeshDevice& dev, const std::vector<float>& vals, std::uint32_t width) {
    return Tensor::from_vector(vals, rm_spec(ttnn::Shape({1, 1, kQsaTopkRows, width}), DataType::FLOAT32), &dev);
}

Tensor upload_windows(ttnn::MeshDevice& dev, const std::vector<std::uint32_t>& windows) {
    return Tensor::from_vector(windows, rm_spec(ttnn::Shape({kQsaTopkRows, 2}), DataType::UINT32), &dev);
}

Tensor alloc_picks(ttnn::MeshDevice& dev, std::uint32_t fill_val = 0xDEADBEEFU) {
    const std::vector<std::uint32_t> init(std::size_t{kQsaTopkRows} * kQsaTopkK, fill_val);
    return Tensor::from_vector(init, rm_spec(ttnn::Shape({1, 1, kQsaTopkRows, kQsaTopkK}), DataType::UINT32), &dev);
}

Tensor upload_live_rows(ttnn::MeshDevice& dev, std::uint32_t m_live) {
    return Tensor::from_vector(std::vector<std::uint32_t>{m_live}, rm_spec(ttnn::Shape({1}), DataType::UINT32), &dev);
}

Tensor upload_stats(ttnn::MeshDevice& dev, std::uint32_t shortcut = 0U, std::uint32_t radix = 0U) {
    return Tensor::from_vector(
        std::vector<std::uint32_t>{shortcut, radix}, rm_spec(ttnn::Shape({2}), DataType::UINT32), &dev);
}

std::vector<std::uint32_t> to_ordered_bf16(const std::vector<std::uint16_t>& bits) {
    std::vector<std::uint32_t> out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        out[i] = bf16_to_ordered(bits[i]);
    }
    return out;
}

std::vector<std::uint32_t> to_ordered_fp32(const std::vector<float>& vals) {
    std::vector<std::uint32_t> out(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        out[i] = fp32_to_ordered(std::bit_cast<std::uint32_t>(vals[i]));
    }
    return out;
}

std::vector<std::uint32_t> run_topk_large_indices_ref(const Tensor& scores_bf16, const Tensor& windows) {
    return ttnn::experimental::topk_large_indices(
               scores_bf16,
               kQsaTopkK,
               std::nullopt,
               std::nullopt,
               0,
               std::nullopt,
               std::nullopt,
               std::nullopt,
               std::nullopt,
               windows)
        .to_vector<std::uint32_t>();
}

// Mirrors test_qsa_state.cpp's tie_scores pattern: equal scores distributed across each window,
// with higher poisoned values outside the window.
std::vector<float> make_tie_scores_like_qsa_state(const std::vector<std::uint32_t>& windows, std::uint32_t width) {
    std::vector<float> out(std::size_t{kQsaTopkRows} * width, 100.0F);
    for (std::uint32_t r = 0; r < kQsaTopkRows; ++r) {
        const std::uint32_t start = windows[2U * r];
        const std::uint32_t len = windows[2U * r + 1U];
        for (std::uint32_t i = 0; i < len && start + i < width; ++i) {
            float v = 1.0F;
            if (i % 64U == 0U) {
                v = 4.0F;
            } else if (i % 2U == 0U) {
                v = 2.0F;
            }
            out[std::size_t{r} * width + start + i] = v;
        }
    }
    return out;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("qsa_topk core: BF16 and FP32 exactness vs full-sort reference and topk_large_indices") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kT = 4096U;
        std::mt19937 rng(12345U);
        std::normal_distribution<float> dist(0.0F, 5.0F);

        std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
        // Mix of aligned and unaligned start_r, negative/positive scores, and varied lengths.
        const std::uint32_t starts[] = {0U, 8U, 16U, 32U, 64U, 128U, 256U, 512U};
        const std::uint32_t lens[] = {1024U, 2048U, 3000U, 600U, 513U, 1500U, 3500U, 777U};
        for (std::uint32_t r = 0; r < 8U; ++r) {
            windows[2U * r] = starts[r];
            windows[2U * r + 1U] = lens[r];
        }
        // Row 8 tests odd (non-8-multiple) start_r against full-sort reference.
        windows[2U * 8U] = 3U;
        windows[2U * 8U + 1U] = 1025U;
        // Row 9 has strictly negative scores only (verifies all 256 bins including sign=1).
        windows[2U * 9U] = 64U;
        windows[2U * 9U + 1U] = 2000U;

        std::vector<float> fp32_host(std::size_t{kQsaTopkRows} * kT);
        std::vector<std::uint16_t> bf16_host(std::size_t{kQsaTopkRows} * kT);
        for (std::uint32_t r = 0; r < kQsaTopkRows; ++r) {
            for (std::uint32_t c = 0; c < kT; ++c) {
                float v = dist(rng);
                if (r == 9U) {
                    v = -std::abs(v) - 0.5F;
                }
                const std::size_t idx = std::size_t{r} * kT + c;
                fp32_host[idx] = v;
                bf16_host[idx] = float_to_bf16_bits(v);
            }
        }
        // Inject -0.0 and +0.0 ties in row 0.
        fp32_host[10] = -0.0F;
        fp32_host[11] = 0.0F;
        bf16_host[10] = 0x8000U;
        bf16_host[11] = 0x0000U;

        const Tensor win_dev = upload_windows(dev, windows);

        // BF16 path.
        {
            const Tensor scores_dev = upload_bf16_scores(dev, bf16_host, kT);
            Tensor picks_dev = alloc_picks(dev);
            qsa_topk(scores_dev, win_dev, picks_dev);
            const std::vector<std::uint32_t> got = picks_dev.to_vector<std::uint32_t>();
            const std::vector<std::uint32_t> ord = to_ordered_bf16(bf16_host);
            const std::vector<std::uint32_t> ref =
                full_sort_topk(ord, windows, kQsaTopkRows, kT, kQsaTopkBf16NegInfOrdered, QsaTopkOrder::AscendingId);
            CHECK(got == ref);
            const auto chk = verify_topk_exact_set(
                ord, windows, got, kQsaTopkRows, kT, kQsaTopkBf16NegInfOrdered, QsaTopkOrder::AscendingId);
            CHECK_MESSAGE(chk.ok, chk.reason);

            // Compare rows 0..7 (8-aligned starts required by topk_large_indices) against topk_large_indices.
            std::vector<std::uint32_t> aligned_win = windows;
            aligned_win[2U * 8U] = 0U;
            aligned_win[2U * 8U + 1U] = 0U;
            const Tensor aligned_win_dev = upload_windows(dev, aligned_win);
            const std::vector<std::uint32_t> xl = run_topk_large_indices_ref(scores_dev, aligned_win_dev);
            for (std::uint32_t r = 0; r < 8U; ++r) {
                std::vector<std::uint32_t> got_scores, xl_scores;
                for (std::uint32_t j = 0; j < kQsaTopkK; ++j) {
                    const std::uint32_t gi = got[std::size_t{r} * kQsaTopkK + j];
                    const std::uint32_t xi = xl[std::size_t{r} * kQsaTopkK + j];
                    REQUIRE(gi != skip_row);
                    REQUIRE(xi != skip_row);
                    got_scores.push_back(ord[std::size_t{r} * kT + gi]);
                    xl_scores.push_back(ord[std::size_t{r} * kT + xi]);
                }
                std::sort(got_scores.begin(), got_scores.end(), std::greater<std::uint32_t>{});
                std::sort(xl_scores.begin(), xl_scores.end(), std::greater<std::uint32_t>{});
                CHECK(got_scores == xl_scores);
            }
        }

        // FP32 path.
        {
            const Tensor scores_dev = upload_fp32_scores(dev, fp32_host, kT);
            Tensor picks_dev = alloc_picks(dev);
            qsa_topk(scores_dev, win_dev, picks_dev);
            const std::vector<std::uint32_t> got = picks_dev.to_vector<std::uint32_t>();
            const std::vector<std::uint32_t> ord = to_ordered_fp32(fp32_host);
            const std::vector<std::uint32_t> ref =
                full_sort_topk(ord, windows, kQsaTopkRows, kT, kQsaTopkFp32NegInfOrdered, QsaTopkOrder::AscendingId);
            CHECK(got == ref);
            const auto chk = verify_topk_exact_set(
                ord, windows, got, kQsaTopkRows, kT, kQsaTopkFp32NegInfOrdered, QsaTopkOrder::AscendingId);
            CHECK_MESSAGE(chk.ok, chk.reason);
        }
    }

    TEST_CASE("qsa_topk core: ties straddling rank 512 match topk_large_indices and are window-start invariant") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kS = 16384U;
        constexpr std::uint32_t kT = (4U * kS / 4U) + 32U;
        std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
        std::uint32_t r = 0U;
        for (const std::uint32_t w : {7U, 512U, 513U, 4096U}) {
            for (const std::uint32_t u : {0U, 1U, 3U}) {
                windows[2U * r] = u * (kS / 4U);
                windows[2U * r + 1U] = w;
                ++r;
            }
        }
        REQUIRE(r == 12U);

        const std::vector<float> scores_f32 = make_tie_scores_like_qsa_state(windows, kT);
        std::vector<std::uint16_t> scores_bf16(scores_f32.size());
        for (std::size_t i = 0; i < scores_f32.size(); ++i) {
            scores_bf16[i] = float_to_bf16_bits(scores_f32[i]);
        }
        const std::vector<std::uint32_t> ord_bf16 = to_ordered_bf16(scores_bf16);

        const Tensor scores_dev = upload_bf16_scores(dev, scores_bf16, kT);
        const Tensor win_dev = upload_windows(dev, windows);
        const std::vector<std::uint32_t> xl = run_topk_large_indices_ref(scores_dev, win_dev);

        for (const bool shortcut : {true, false}) {
            CAPTURE(shortcut);
            Tensor picks_dev = alloc_picks(dev);
            const QsaTopkConfig cfg{.order = QsaTopkOrder::AscendingId, .allow_all_visible_shortcut = shortcut};
            qsa_topk(scores_dev, win_dev, picks_dev, cfg);
            const std::vector<std::uint32_t> got = picks_dev.to_vector<std::uint32_t>();

            // Deterministic repeat check.
            Tensor picks_dev2 = alloc_picks(dev);
            qsa_topk(scores_dev, win_dev, picks_dev2, cfg);
            CHECK(picks_dev2.to_vector<std::uint32_t>() == got);

            const std::vector<std::uint32_t> ref = full_sort_topk(
                ord_bf16, windows, kQsaTopkRows, kT, kQsaTopkBf16NegInfOrdered, QsaTopkOrder::AscendingId, shortcut);
            CHECK(got == ref);

            const auto chk = verify_topk_exact_set(
                ord_bf16,
                windows,
                got,
                kQsaTopkRows,
                kT,
                kQsaTopkBf16NegInfOrdered,
                QsaTopkOrder::AscendingId,
                shortcut);
            CHECK_MESSAGE(chk.ok, chk.reason);

            // Exact sorted top-k score multiset equality with topk_large_indices on all 32 rows.
            for (std::uint32_t row = 0; row < kQsaTopkRows; ++row) {
                const std::uint32_t len = windows[2U * row + 1U];
                const std::uint32_t n = std::min(kQsaTopkK, len);
                std::vector<std::uint32_t> got_vals, xl_vals;
                for (std::uint32_t j = 0; j < n; ++j) {
                    got_vals.push_back(ord_bf16[std::size_t{row} * kT + got[std::size_t{row} * kQsaTopkK + j]]);
                    xl_vals.push_back(ord_bf16[std::size_t{row} * kT + xl[std::size_t{row} * kQsaTopkK + j]]);
                }
                std::sort(got_vals.begin(), got_vals.end(), std::greater<std::uint32_t>{});
                std::sort(xl_vals.begin(), xl_vals.end(), std::greater<std::uint32_t>{});
                CHECK(got_vals == xl_vals);
            }

            // Window-start invariance: pa - start_a == pb - start_b for every width.
            for (std::uint32_t wi = 0; wi < 4U; ++wi) {
                for (std::uint32_t k = 1U; k < 3U; ++k) {
                    const std::uint32_t a = 3U * wi;
                    const std::uint32_t b = 3U * wi + k;
                    for (std::uint32_t j = 0; j < kQsaTopkK; ++j) {
                        const std::uint32_t pa = got[std::size_t{a} * kQsaTopkK + j];
                        const std::uint32_t pb = got[std::size_t{b} * kQsaTopkK + j];
                        if (pa == skip_row || pb == skip_row) {
                            CHECK(pa == pb);
                        } else {
                            CHECK(pa - windows[2U * a] == pb - windows[2U * b]);
                        }
                    }
                }
            }
        }
    }

    TEST_CASE("qsa_topk core: all-neginf, mixed neginf/NaN, length_r==0, and Exit 3521-group exactness") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kT = 4096U;
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();

        std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
        // Row 0: Exit 3,521-group case at start=0.
        windows[0] = 0U;
        windows[1] = 3521U;
        // Row 1: Exit 3,521-group case at start=256 (window-start invariance).
        windows[2] = 256U;
        windows[3] = 3521U;
        // Row 2: all -inf with len > 512 (radix path even with shortcut=true).
        windows[4] = 64U;
        windows[5] = 1024U;
        // Row 3: all -inf with len = 300 (tested with shortcut=false).
        windows[6] = 128U;
        windows[7] = 300U;
        // Row 4: mixed -inf + NaN + exactly 100 finite scores inside len=1000.
        windows[8] = 32U;
        windows[9] = 1000U;
        // Row 5: length_r == 0.
        windows[10] = 512U;
        windows[11] = 0U;
        // Row 6: start_r >= T (clamps to len=0).
        windows[12] = kT + 16U;
        windows[13] = 600U;

        std::vector<std::uint16_t> bf16_host(std::size_t{kQsaTopkRows} * kT, 0xFF80U);
        std::vector<float> fp32_host(std::size_t{kQsaTopkRows} * kT, neg_inf);

        // Fill rows 0 & 1 with Exit 3,521-group fixture.
        for (const std::uint32_t r : {0U, 1U}) {
            const std::uint32_t st = windows[2U * r];
            const auto exit_row = make_exit_3521_bf16_row(kT, st);
            for (std::uint32_t c = 0; c < kT; ++c) {
                bf16_host[std::size_t{r} * kT + c] = exit_row[c];
                fp32_host[std::size_t{r} * kT + c] = bf16_bits_to_float(exit_row[c]);
            }
        }
        // Row 4: 100 finite values + NaNs + -inf.
        for (std::uint32_t i = 0; i < 1000U; ++i) {
            const std::size_t idx = std::size_t{4} * kT + 32U + i;
            if (i % 10U == 0U) {
                const float v = -5.0F + 0.125F * static_cast<float>(i / 10U);
                bf16_host[idx] = float_to_bf16_bits(v);
                fp32_host[idx] = v;
            } else if (i % 10U == 1U) {
                bf16_host[idx] = 0x7FC0U;  // qNaN
                fp32_host[idx] = qnan;
            }
        }

        const Tensor win_dev = upload_windows(dev, windows);

        // BF16 check (shortcut=false so row 3 also runs radix -inf check, and shortcut=true).
        {
            const Tensor scores_dev = upload_bf16_scores(dev, bf16_host, kT);
            const std::vector<std::uint32_t> ord = to_ordered_bf16(bf16_host);
            for (const bool shortcut : {false, true}) {
                CAPTURE(shortcut);
                Tensor picks_dev = alloc_picks(dev);
                qsa_topk(
                    scores_dev,
                    win_dev,
                    picks_dev,
                    QsaTopkConfig{.order = QsaTopkOrder::AscendingId, .allow_all_visible_shortcut = shortcut});
                const auto got = picks_dev.to_vector<std::uint32_t>();
                const auto ref = full_sort_topk(
                    ord, windows, kQsaTopkRows, kT, kQsaTopkBf16NegInfOrdered, QsaTopkOrder::AscendingId, shortcut);
                CHECK(got == ref);

                // Row 0 & Row 1: verify Exit blocks 0..31 and 3,520 are all selected and window-start invariant.
                for (std::uint32_t b = 0; b < 32U; ++b) {
                    CHECK(std::find(got.begin(), got.begin() + kQsaTopkK, b) != got.begin() + kQsaTopkK);
                }
                CHECK(std::find(got.begin(), got.begin() + kQsaTopkK, 3520U) != got.begin() + kQsaTopkK);
                for (std::uint32_t j = 0; j < kQsaTopkK; ++j) {
                    CHECK(got[j] == got[kQsaTopkK + j] - 256U);
                }
                // Row 2 (all -inf, len=1024), Row 5 (len=0), Row 6 (clamped len=0): all sentinels.
                for (const std::uint32_t rr : {2U, 5U, 6U}) {
                    for (std::uint32_t j = 0; j < kQsaTopkK; ++j) {
                        CHECK(got[std::size_t{rr} * kQsaTopkK + j] == skip_row);
                    }
                }
                // Row 4: exactly 100 picks then 412 sentinels.
                for (std::uint32_t j = 0; j < 100U; ++j) {
                    CHECK(got[std::size_t{4} * kQsaTopkK + j] == 32U + j * 10U);
                }
                for (std::uint32_t j = 100U; j < kQsaTopkK; ++j) {
                    CHECK(got[std::size_t{4} * kQsaTopkK + j] == skip_row);
                }
            }
        }

        // FP32 check (shortcut=false).
        {
            const Tensor scores_dev = upload_fp32_scores(dev, fp32_host, kT);
            const std::vector<std::uint32_t> ord = to_ordered_fp32(fp32_host);
            Tensor picks_dev = alloc_picks(dev);
            qsa_topk(
                scores_dev,
                win_dev,
                picks_dev,
                QsaTopkConfig{.order = QsaTopkOrder::AscendingId, .allow_all_visible_shortcut = false});
            const auto got = picks_dev.to_vector<std::uint32_t>();
            const auto ref = full_sort_topk(
                ord, windows, kQsaTopkRows, kT, kQsaTopkFp32NegInfOrdered, QsaTopkOrder::AscendingId, false);
            CHECK(got == ref);
        }
    }

    TEST_CASE("qsa_topk core: partial-page widths and 2051/2052 thresholds with shortcut true/false") {
        auto& dev = ttiom::test::dense::device();
        std::mt19937 rng(99U);
        std::uniform_real_distribution<float> dist(-10.0F, 10.0F);

        for (const std::uint32_t w : {1U, 7U, 31U, 33U, 511U, 512U, 513U, 3521U}) {
            CAPTURE(w);
            const std::uint32_t kT = w;  // T itself equals partial-page width!
            std::vector<std::uint16_t> bf16_host(std::size_t{kQsaTopkRows} * kT);
            for (auto& x : bf16_host) {
                x = float_to_bf16_bits(dist(rng));
            }
            const auto ord = to_ordered_bf16(bf16_host);
            std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
            windows[0] = 0U;
            windows[1] = w;

            const Tensor scores_dev = upload_bf16_scores(dev, bf16_host, kT);
            const Tensor win_dev = upload_windows(dev, windows);
            const Tensor live_dev = upload_live_rows(dev, 1U);

            for (const bool shortcut : {true, false}) {
                CAPTURE(shortcut);
                Tensor picks_dev = alloc_picks(dev);
                Tensor stats_dev = upload_stats(dev, 0U, 0U);
                qsa_topk(
                    scores_dev,
                    win_dev,
                    picks_dev,
                    QsaTopkConfig{.order = QsaTopkOrder::AscendingId, .allow_all_visible_shortcut = shortcut},
                    live_dev,
                    stats_dev);
                const auto got = picks_dev.to_vector<std::uint32_t>();
                const auto ref = full_sort_topk(
                    ord, windows, kQsaTopkRows, kT, kQsaTopkBf16NegInfOrdered, QsaTopkOrder::AscendingId, shortcut, 1U);
                CHECK(got == ref);

                // Verify dispatch-threshold counters (2,051 pos => w=512 hits shortcut; 2,052 pos => w=513 runs radix).
                const auto stats = stats_dev.to_vector<std::uint32_t>();
                const bool expect_shortcut = shortcut && (w <= kQsaTopkK);
                CHECK(stats[0] == (expect_shortcut ? 1U : 0U));
                CHECK(stats[1] == (expect_shortcut ? 0U : 1U));
            }
        }
    }

    TEST_CASE("qsa_topk core: negative validation throws invalid_argument naming the bad tensor") {
        auto& dev = ttiom::test::dense::device();
        const MemoryConfig l1_mc(TensorMemoryLayout::INTERLEAVED, BufferType::L1);

        const Tensor scores =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 1024}), DataType::BFLOAT16, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor windows = ttnn::zeros(ttnn::Shape({32, 2}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor picks =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 512}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor live = upload_live_rows(dev, 1U);
        const Tensor stats = upload_stats(dev, 0U, 0U);

        auto expect_bad = [](const auto& fn, const char* expected_name) {
            bool threw = false;
            try {
                fn();
            } catch (const std::invalid_argument& e) {
                threw = true;
                CAPTURE(e.what());
                CAPTURE(expected_name);
                CHECK(std::string(e.what()).find(expected_name) != std::string::npos);
            }
            CHECK(threw);
        };

        // Invalid shapes / ranks.
        const Tensor bad_scores_rows =
            ttnn::zeros(ttnn::Shape({1, 1, 16, 1024}), DataType::BFLOAT16, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor bad_scores_rank =
            ttnn::zeros(ttnn::Shape({32, 1024}), DataType::BFLOAT16, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor bad_win_shape =
            ttnn::zeros(ttnn::Shape({16, 2}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor bad_picks_k =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 256}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor bad_live_shape = ttnn::zeros(ttnn::Shape({2}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor bad_stats_shape =
            ttnn::zeros(ttnn::Shape({4}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        expect_bad([&]() { qsa_topk(bad_scores_rows, windows, picks); }, "scores");
        expect_bad([&]() { qsa_topk(bad_scores_rank, windows, picks); }, "scores");
        expect_bad([&]() { qsa_topk(scores, bad_win_shape, picks); }, "windows");
        expect_bad([&]() { qsa_topk(scores, windows, bad_picks_k); }, "picks_out");
        expect_bad([&]() { qsa_topk(scores, windows, picks, {}, bad_live_shape); }, "live_rows_table");
        expect_bad([&]() { qsa_topk(scores, windows, picks, {}, std::nullopt, bad_stats_shape); }, "stats_out");

        // Unsupported dtypes.
        const Tensor bad_scores_dt =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 1024}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor bad_win_dt =
            ttnn::zeros(ttnn::Shape({32, 2}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor bad_picks_dt =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 512}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor bad_live_dt = ttnn::zeros(ttnn::Shape({1}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor bad_stats_dt = ttnn::zeros(ttnn::Shape({2}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        expect_bad([&]() { qsa_topk(bad_scores_dt, windows, picks); }, "scores");
        expect_bad([&]() { qsa_topk(scores, bad_win_dt, picks); }, "windows");
        expect_bad([&]() { qsa_topk(scores, windows, bad_picks_dt); }, "picks_out");
        expect_bad([&]() { qsa_topk(scores, windows, picks, {}, bad_live_dt); }, "live_rows_table");
        expect_bad([&]() { qsa_topk(scores, windows, picks, {}, std::nullopt, bad_stats_dt); }, "stats_out");

        // Non-ROW_MAJOR layout.
        const Tensor tile_scores =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 1024}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor tile_picks =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 512}), DataType::UINT32, Layout::TILE, std::ref(dev));
        expect_bad([&]() { qsa_topk(tile_scores, windows, picks); }, "scores");
        expect_bad([&]() { qsa_topk(scores, windows, tile_picks); }, "picks_out");

        // Non-DRAM (L1) memory config.
        const Tensor l1_scores =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 1024}), DataType::BFLOAT16, Layout::ROW_MAJOR, std::ref(dev), l1_mc);
        const Tensor l1_win =
            ttnn::zeros(ttnn::Shape({32, 2}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), l1_mc);
        const Tensor l1_picks =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 512}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), l1_mc);
        const Tensor l1_live = ttnn::zeros(ttnn::Shape({1}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), l1_mc);
        const Tensor l1_stats =
            ttnn::zeros(ttnn::Shape({2}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev), l1_mc);
        expect_bad([&]() { qsa_topk(l1_scores, windows, picks); }, "scores");
        expect_bad([&]() { qsa_topk(scores, l1_win, picks); }, "windows");
        expect_bad([&]() { qsa_topk(scores, windows, l1_picks); }, "picks_out");
        expect_bad([&]() { qsa_topk(scores, windows, picks, {}, l1_live); }, "live_rows_table");
        expect_bad([&]() { qsa_topk(scores, windows, picks, {}, std::nullopt, l1_stats); }, "stats_out");

        // Host tensors.
        expect_bad([&]() { qsa_topk(scores.cpu(), windows, picks); }, "scores");
        expect_bad([&]() { qsa_topk(scores, windows.cpu(), picks); }, "windows");
        expect_bad([&]() { qsa_topk(scores, windows, picks.cpu()); }, "picks_out");
        expect_bad([&]() { qsa_topk(scores, windows, picks, {}, live.cpu()); }, "live_rows_table");
        expect_bad([&]() { qsa_topk(scores, windows, picks, {}, std::nullopt, stats.cpu()); }, "stats_out");

        // Valid baseline call succeeds.
        CHECK_NOTHROW(qsa_topk(scores, windows, picks, {}, live, stats));
    }

    TEST_CASE("qsa_topk: fused BF16 ranks selected groups but skips all-visible rows") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kT = 4096U;
        std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
        windows[1] = 3521U;
        windows[2] = 128U;
        windows[3] = 512U;
        windows[4] = 32U;
        windows[5] = 513U;
        windows[7] = 600U;
        std::vector<std::uint16_t> scores(std::size_t{kQsaTopkRows} * kT, 0xFF80U);
        const auto exit_row = make_exit_3521_bf16_row(kT, 0U);
        std::copy(exit_row.begin(), exit_row.end(), scores.begin());
        // Row 1 has no usable scores. Row 2 has a tie at the cutoff. Row 3 is entirely masked.
        for (std::uint32_t i = 0; i < 513U; ++i) {
            scores[2U * kT + 32U + i] = float_to_bf16_bits(static_cast<float>(i % 17U) - 8.0F);
        }
        auto ref = full_sort_topk(
            to_ordered_bf16(scores),
            windows,
            kQsaTopkRows,
            kT,
            kQsaTopkBf16NegInfOrdered,
            QsaTopkOrder::DescendingScore,
            false,
            4U);
        std::iota(ref.begin() + 512, ref.begin() + 1024, 128U);
        const Tensor picks = alloc_picks(dev);
        const Tensor stats = upload_stats(dev, 0U, 0U);
        qsa_topk(
            upload_bf16_scores(dev, scores, kT),
            upload_windows(dev, windows),
            picks,
            {.order = QsaTopkOrder::FusedBf16},
            upload_live_rows(dev, 4U),
            stats);
        CHECK(picks.to_vector<std::uint32_t>() == ref);
        CHECK(stats.to_vector<std::uint32_t>() == std::vector<std::uint32_t>{1U, 3U});
    }

    TEST_CASE("qsa_topk: DescendingScore exactness on BF16 and FP32 ignores shortcut") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kT = 4096U;
        const float neg_inf = -std::numeric_limits<float>::infinity();
        std::mt19937 rng(777U);
        std::normal_distribution<float> dist(0.0F, 4.0F);

        std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
        // Row 0: Exit 3,521-group with ties at rank 512.
        windows[0] = 0U;
        windows[1] = 3521U;
        // Row 1: len = 300 (<= 512) with allow_all_visible_shortcut=true must STILL rank descending!
        windows[2] = 128U;
        windows[3] = 300U;
        // Row 2: len = 512 with ties + -inf entries.
        windows[4] = 512U;
        windows[5] = 512U;
        // Row 3: random scores with negative values, len = 2048.
        windows[6] = 1024U;
        windows[7] = 2048U;
        // Row 4: all -inf with len = 600.
        windows[8] = 64U;
        windows[9] = 600U;
        // Row 5: len = 0.
        windows[10] = 0U;
        windows[11] = 0U;

        std::vector<std::uint16_t> bf16_host(std::size_t{kQsaTopkRows} * kT, 0xFF80U);
        std::vector<float> fp32_host(std::size_t{kQsaTopkRows} * kT, neg_inf);
        const auto exit_row = make_exit_3521_bf16_row(kT, 0U);
        for (std::uint32_t c = 0; c < kT; ++c) {
            bf16_host[c] = exit_row[c];
            fp32_host[c] = bf16_bits_to_float(exit_row[c]);
        }
        // Row 1: strictly increasing scores so DescendingScore reverses AscendingId completely!
        for (std::uint32_t i = 0; i < 300U; ++i) {
            const float v = -10.0F + 0.125F * static_cast<float>(i);
            bf16_host[std::size_t{1} * kT + 128U + i] = float_to_bf16_bits(v);
            fp32_host[std::size_t{1} * kT + 128U + i] = v;
        }
        // Row 2: half -inf, half tied or distinct finite scores.
        for (std::uint32_t i = 0; i < 512U; ++i) {
            if (i % 2U == 0U) {
                const float v = static_cast<float>((i / 2U) % 16U) - 4.0F;
                bf16_host[std::size_t{2} * kT + 512U + i] = float_to_bf16_bits(v);
                fp32_host[std::size_t{2} * kT + 512U + i] = v;
            }
        }
        // Row 3: random normal scores.
        for (std::uint32_t c = 0; c < kT; ++c) {
            const float v = dist(rng);
            bf16_host[std::size_t{3} * kT + c] = float_to_bf16_bits(v);
            fp32_host[std::size_t{3} * kT + c] = v;
        }

        const Tensor win_dev = upload_windows(dev, windows);
        const Tensor live_dev = upload_live_rows(dev, 6U);

        // BF16 DescendingScore with allow_all_visible_shortcut=true and false.
        {
            const Tensor scores_dev = upload_bf16_scores(dev, bf16_host, kT);
            const auto ord = to_ordered_bf16(bf16_host);
            const auto ref = full_sort_topk(
                ord, windows, kQsaTopkRows, kT, kQsaTopkBf16NegInfOrdered, QsaTopkOrder::DescendingScore, false, 6U);
            for (const bool allow_sc : {true, false}) {
                CAPTURE(allow_sc);
                Tensor picks_dev = alloc_picks(dev);
                Tensor stats_dev = upload_stats(dev, 0U, 0U);
                qsa_topk(
                    scores_dev,
                    win_dev,
                    picks_dev,
                    QsaTopkConfig{.order = QsaTopkOrder::DescendingScore, .allow_all_visible_shortcut = allow_sc},
                    live_dev,
                    stats_dev);
                const auto got = picks_dev.to_vector<std::uint32_t>();
                CHECK(got == ref);
                const auto chk = verify_topk_exact_set(
                    ord,
                    windows,
                    got,
                    kQsaTopkRows,
                    kT,
                    kQsaTopkBf16NegInfOrdered,
                    QsaTopkOrder::DescendingScore,
                    false,
                    6U);
                CHECK_MESSAGE(chk.ok, chk.reason);
                // DescendingScore never takes the shortcut: all 6 active rows count under radix.
                const auto st = stats_dev.to_vector<std::uint32_t>();
                CHECK(st[0] == 0U);
                CHECK(st[1] == 6U);
            }
        }

        // FP32 DescendingScore.
        {
            const Tensor scores_dev = upload_fp32_scores(dev, fp32_host, kT);
            const auto ord = to_ordered_fp32(fp32_host);
            const auto ref = full_sort_topk(
                ord, windows, kQsaTopkRows, kT, kQsaTopkFp32NegInfOrdered, QsaTopkOrder::DescendingScore, false, 6U);
            Tensor picks_dev = alloc_picks(dev);
            qsa_topk(
                scores_dev,
                win_dev,
                picks_dev,
                QsaTopkConfig{.order = QsaTopkOrder::DescendingScore, .allow_all_visible_shortcut = true},
                live_dev);
            const auto got = picks_dev.to_vector<std::uint32_t>();
            CHECK(got == ref);
        }
    }

    TEST_CASE("qsa_topk: mixed-Session batches, M_live=0..32/omitted, stats_out, and row independence") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kT = 4096U;
        std::mt19937 rng(2026U);
        std::normal_distribution<float> dist(0.0F, 3.0F);

        std::vector<std::uint16_t> bf16_host(std::size_t{kQsaTopkRows} * kT);
        for (auto& x : bf16_host) {
            x = float_to_bf16_bits(dist(rng));
        }
        const auto ord = to_ordered_bf16(bf16_host);

        // Build 32 mixed-Session windows alternating shortcut (<= 512) and radix (> 512) with distinct start_r.
        std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
        for (std::uint32_t r = 0; r < kQsaTopkRows; ++r) {
            const std::uint32_t start = (r * 97U) % 1024U;
            const std::uint32_t len = (r % 2U == 0U) ? (100U + r * 11U) : (600U + r * 53U);
            windows[2U * r] = start;
            windows[2U * r + 1U] = len;
        }
        // Make row 2 hit exact threshold 512, row 3 hit 513, row 4 hit 0.
        windows[2U * 2U + 1U] = 512U;
        windows[2U * 3U + 1U] = 513U;
        windows[2U * 4U + 1U] = 0U;

        const Tensor scores_dev = upload_bf16_scores(dev, bf16_host, kT);
        const Tensor win_dev = upload_windows(dev, windows);
        Tensor stats_dev = upload_stats(dev, 0U, 0U);
        std::uint32_t expected_sc_total = 0U;
        std::uint32_t expected_rx_total = 0U;

        // Sweep M_live = 0, 1, 2, 3, 4, 5, 16, 32, 99 (clamped to 32), and omitted (nullopt => 32).
        for (const std::optional<std::uint32_t> m_opt :
             {std::optional<std::uint32_t>{0U},
              std::optional<std::uint32_t>{1U},
              std::optional<std::uint32_t>{2U},
              std::optional<std::uint32_t>{3U},
              std::optional<std::uint32_t>{4U},
              std::optional<std::uint32_t>{5U},
              std::optional<std::uint32_t>{16U},
              std::optional<std::uint32_t>{32U},
              std::optional<std::uint32_t>{99U},
              std::optional<std::uint32_t>{std::nullopt}}) {
            const std::uint32_t eff_m = m_opt.has_value() ? std::min(*m_opt, kQsaTopkRows) : kQsaTopkRows;
            CAPTURE(eff_m);
            std::optional<Tensor> live_dev =
                m_opt.has_value() ? std::optional<Tensor>(upload_live_rows(dev, *m_opt)) : std::nullopt;
            Tensor picks_dev = alloc_picks(dev, 0xCAFEBABEU);
            qsa_topk(
                scores_dev,
                win_dev,
                picks_dev,
                QsaTopkConfig{.order = QsaTopkOrder::AscendingId, .allow_all_visible_shortcut = true},
                live_dev,
                stats_dev);

            const auto got = picks_dev.to_vector<std::uint32_t>();
            const auto ref = full_sort_topk(
                ord, windows, kQsaTopkRows, kT, kQsaTopkBf16NegInfOrdered, QsaTopkOrder::AscendingId, true, eff_m);
            CHECK(got == ref);

            for (std::uint32_t r = 0; r < eff_m; ++r) {
                if (windows[2U * r + 1U] <= kQsaTopkK) {
                    ++expected_sc_total;
                } else {
                    ++expected_rx_total;
                }
            }
            const auto st = stats_dev.to_vector<std::uint32_t>();
            CHECK(st[0] == expected_sc_total);
            CHECK(st[1] == expected_rx_total);
        }

        // Row independence check (M_live = 4): keep radix row 1 (len = 653 > 512) untouched while mutating both
        // scores and windows (including shortcut<->radix mode flips) of rows 0, 2, 3.
        {
            Tensor picks_base = alloc_picks(dev);
            const Tensor live4 = upload_live_rows(dev, 4U);
            qsa_topk(scores_dev, win_dev, picks_base, {}, live4);
            const auto base_vec = picks_base.to_vector<std::uint32_t>();

            auto bf16_mut = bf16_host;
            auto win_mut = windows;
            for (const std::uint32_t r : {0U, 2U, 3U}) {
                for (std::uint32_t c = 0; c < kT; ++c) {
                    bf16_mut[std::size_t{r} * kT + c] = float_to_bf16_bits(50.0F - 0.01F * static_cast<float>(c));
                }
            }
            win_mut[2U * 0U] = 17U;
            win_mut[2U * 0U + 1U] = 2048U;  // shortcut -> radix
            win_mut[2U * 2U] = 33U;
            win_mut[2U * 2U + 1U] = 1500U;  // shortcut (512) -> radix
            win_mut[2U * 3U] = 64U;
            win_mut[2U * 3U + 1U] = 256U;  // radix (513) -> shortcut

            const Tensor scores_mut = upload_bf16_scores(dev, bf16_mut, kT);
            const Tensor win_mut_dev = upload_windows(dev, win_mut);
            Tensor picks_mut = alloc_picks(dev);
            qsa_topk(scores_mut, win_mut_dev, picks_mut, {}, live4);
            const auto mut_vec = picks_mut.to_vector<std::uint32_t>();

            bool row0_changed = false;
            for (std::uint32_t j = 0; j < kQsaTopkK; ++j) {
                if (mut_vec[j] != base_vec[j]) {
                    row0_changed = true;
                }
                CHECK(base_vec[kQsaTopkK + j] != skip_row);
                CHECK(mut_vec[kQsaTopkK + j] == base_vec[kQsaTopkK + j]);
            }
            CHECK(row0_changed);
        }

        // Shared-group row-reuse independence check (M_live = 16, num_groups = 8 on 8x8 -> group 1 runs row 1 then
        // row 9 sequentially): keep radix row 9 (len = 1077 > 512) untouched while mutating its same-group peer
        // row 1 (scores + window, both radix-with-ties and all-(-inf) early-exit paths).
        {
            const Tensor live16 = upload_live_rows(dev, 16U);
            Tensor picks_base16 = alloc_picks(dev);
            qsa_topk(scores_dev, win_dev, picks_base16, {}, live16);
            const auto base16 = picks_base16.to_vector<std::uint32_t>();

            // Variant A: mutate same-group peer row 1 to a wider radix window with heavy ties and -inf entries.
            auto bf16_mut = bf16_host;
            auto win_mut = windows;
            const std::uint16_t neg_inf_bits = float_to_bf16_bits(-std::numeric_limits<float>::infinity());
            const std::uint16_t tie_bits = float_to_bf16_bits(12.5F);
            for (std::uint32_t c = 0; c < kT; ++c) {
                bf16_mut[std::size_t{1U} * kT + c] = (c % 5U == 0U) ? neg_inf_bits : tie_bits;
                bf16_mut[std::size_t{0U} * kT + c] = float_to_bf16_bits(20.0F - 0.005F * static_cast<float>(c));
                bf16_mut[std::size_t{10U} * kT + c] = float_to_bf16_bits(-3.0F + 0.002F * static_cast<float>(c));
            }
            win_mut[2U * 1U] = 5U;
            win_mut[2U * 1U + 1U] = 3000U;
            win_mut[2U * 0U] = 12U;
            win_mut[2U * 0U + 1U] = 1200U;

            const Tensor scores_mut_a = upload_bf16_scores(dev, bf16_mut, kT);
            const Tensor win_mut_a = upload_windows(dev, win_mut);
            Tensor picks_mut_a = alloc_picks(dev);
            qsa_topk(scores_mut_a, win_mut_a, picks_mut_a, {}, live16);
            const auto mut_a = picks_mut_a.to_vector<std::uint32_t>();

            bool row1_changed = false;
            const std::size_t row9_off = std::size_t{9U} * kQsaTopkK;
            for (std::uint32_t j = 0; j < kQsaTopkK; ++j) {
                if (mut_a[kQsaTopkK + j] != base16[kQsaTopkK + j]) {
                    row1_changed = true;
                }
                CHECK(base16[row9_off + j] != skip_row);
                CHECK(mut_a[row9_off + j] == base16[row9_off + j]);
            }
            CHECK(row1_changed);

            // Variant B: mutate same-group peer row 1 to all-(-inf) (early-exit path) and re-check row 9 invariance.
            for (std::uint32_t c = 0; c < kT; ++c) {
                bf16_mut[std::size_t{1U} * kT + c] = neg_inf_bits;
            }
            win_mut[2U * 1U] = 5U;
            win_mut[2U * 1U + 1U] = 2000U;
            const Tensor scores_mut_b = upload_bf16_scores(dev, bf16_mut, kT);
            const Tensor win_mut_b = upload_windows(dev, win_mut);
            Tensor picks_mut_b = alloc_picks(dev);
            qsa_topk(scores_mut_b, win_mut_b, picks_mut_b, {}, live16);
            const auto mut_b = picks_mut_b.to_vector<std::uint32_t>();
            for (std::uint32_t j = 0; j < kQsaTopkK; ++j) {
                CHECK(mut_b[kQsaTopkK + j] == skip_row);
                CHECK(mut_b[row9_off + j] == base16[row9_off + j]);
            }
        }
    }

    TEST_CASE("qsa_topk: 500K depth (130,048 and 131,072 groups) BF16/FP32 and streaming fallback") {
        auto& dev = ttiom::test::dense::device();
        // 131,584 = 8 * 16,448 so M_live=5 (8 cores/row) gives chunk = 16,448: Tile 0 = 16,384 (zero_flag=1) and
        // Tile 1 = 64 (half=32 < 64 for both BF16 & FP32), exercising helper multi-tile accumulation (zero_flag=0).
        constexpr std::uint32_t kT = 131584U;
        std::mt19937 rng(500512U);
        std::uniform_int_distribution<std::int32_t> idist(-200, 200);

        // Fill active rows 0..4 with structured scores + planted needles at start, middle, Tile-1 helper halves,
        // and tail (len - 1) plus a wide tie group straddling rank 512. Keep host setup fast by filling rows 5..31
        // with 0.
        std::vector<std::uint16_t> bf16_host(std::size_t{kQsaTopkRows} * kT, 0U);
        std::vector<float> fp32_host(std::size_t{kQsaTopkRows} * kT, 0.0F);
        for (std::uint32_t r = 0; r < 5U; ++r) {
            const std::size_t row_off = std::size_t{r} * kT;
            for (std::uint32_t c = 0; c < kT; ++c) {
                const float v = static_cast<float>(idist(rng)) * 0.0625F;
                bf16_host[row_off + c] = float_to_bf16_bits(v);
                fp32_host[row_off + c] = v;
            }
            // Plant 100 strict-top needles spread across the full 500K span, including the very last slots.
            for (std::uint32_t n = 0; n < 100U; ++n) {
                const std::uint32_t pos = (n < 50U) ? (n * 13U) : (130047U - (n - 50U) * 7U);
                const float v = 40.0F + static_cast<float>(n) * 0.25F;
                bf16_host[row_off + pos] = float_to_bf16_bits(v);
                fp32_host[row_off + pos] = v;
            }
            // Also plant needle at 131,071 (last slot of 131,072 window) and inside Tile-1 helper halves
            // (worker 0: [16416, 16448), worker 7: [131552, 131584)) so zero_flag=0 accumulation is verified.
            bf16_host[row_off + 131071U] = float_to_bf16_bits(99.0F);
            fp32_host[row_off + 131071U] = 99.0F;
            for (std::uint32_t t = 0; t < 8U; ++t) {
                const std::uint32_t p0 = 16416U + t * 3U;
                const std::uint32_t p7 = 131552U + t * 3U;
                const float v0 = 80.0F + static_cast<float>(t) * 0.5F;
                const float v7 = 85.0F + static_cast<float>(t) * 0.5F;
                bf16_host[row_off + p0] = float_to_bf16_bits(v0);
                fp32_host[row_off + p0] = v0;
                bf16_host[row_off + p7] = float_to_bf16_bits(v7);
                fp32_host[row_off + p7] = v7;
            }
            bf16_host[row_off + kT - 1U] = float_to_bf16_bits(105.0F);
            fp32_host[row_off + kT - 1U] = 105.0F;
        }

        const auto make_host_ref_rows = [&](const auto& keys_host,
                                            bool is_fp32,
                                            const std::vector<std::uint32_t>& windows,
                                            QsaTopkOrder ord,
                                            std::uint32_t m_live) {
            std::vector<std::uint32_t> out(std::size_t{kQsaTopkRows} * kQsaTopkK, skip_row);
            const std::uint32_t neg_inf_ord = is_fp32 ? kQsaTopkFp32NegInfOrdered : kQsaTopkBf16NegInfOrdered;
            for (std::uint32_t r = 0; r < m_live; ++r) {
                const std::uint32_t st = windows[2U * r];
                const std::uint32_t ln = windows[2U * r + 1U];
                std::vector<std::pair<std::uint32_t, std::uint32_t>> cand;
                cand.reserve(ln);
                const std::size_t row_off = std::size_t{r} * kT;
                for (std::uint32_t i = 0; i < ln; ++i) {
                    std::uint32_t k = 0U;
                    if constexpr (std::is_same_v<std::decay_t<decltype(keys_host[0])>, std::uint16_t>) {
                        k = bf16_to_ordered(keys_host[row_off + st + i]);
                    } else {
                        k = fp32_to_ordered(std::bit_cast<std::uint32_t>(keys_host[row_off + st + i]));
                    }
                    if (k > neg_inf_ord) {
                        cand.emplace_back(k, st + i);
                    }
                }
                const std::size_t n = std::min<std::size_t>(kQsaTopkK, cand.size());
                std::nth_element(
                    cand.begin(),
                    cand.begin() + static_cast<std::ptrdiff_t>(n),
                    cand.end(),
                    [](const auto& a, const auto& b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                    });
                cand.resize(n);
                if (ord == QsaTopkOrder::AscendingId) {
                    std::sort(
                        cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
                } else {
                    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                    });
                }
                for (std::size_t j = 0; j < n; ++j) {
                    out[std::size_t{r} * kQsaTopkK + j] = cand[j].second;
                }
            }
            return out;
        };

        const Tensor bf16_dev = upload_bf16_scores(dev, bf16_host, kT);
        const Tensor fp32_dev = upload_fp32_scores(dev, fp32_host, kT);

        // 1. M_live = 1 and M_live = 4 at 130,048 and 131,072 groups (BF16 & FP32).
        for (const std::uint32_t m_live : {1U, 4U}) {
            const Tensor live_dev = upload_live_rows(dev, m_live);
            for (const std::uint32_t depth : {130048U, 131072U}) {
                CAPTURE(m_live);
                CAPTURE(depth);
                std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
                for (std::uint32_t r = 0; r < m_live; ++r) {
                    windows[2U * r] = 0U;
                    windows[2U * r + 1U] = depth;
                }
                const Tensor win_dev = upload_windows(dev, windows);

                {
                    Tensor picks_dev = alloc_picks(dev);
                    qsa_topk(bf16_dev, win_dev, picks_dev, {}, live_dev);
                    CHECK(
                        picks_dev.to_vector<std::uint32_t>() ==
                        make_host_ref_rows(bf16_host, false, windows, QsaTopkOrder::AscendingId, m_live));
                }
                {
                    Tensor picks_dev = alloc_picks(dev);
                    qsa_topk(fp32_dev, win_dev, picks_dev, {}, live_dev);
                    CHECK(
                        picks_dev.to_vector<std::uint32_t>() ==
                        make_host_ref_rows(fp32_host, true, windows, QsaTopkOrder::AscendingId, m_live));
                }
            }
        }

        // 2. Streaming fallback: M_live = 5 (8 cores/row on 8x8 -> 131,584 / 8 = 16,448 > kQsaTopkMaxL1Keys=16,384,
        // Tile 1 = 64 elements with half = 32 < 64 for both BF16 and FP32 so helper runs with zero_flag = 0).
        {
            std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
            for (std::uint32_t r = 0; r < 5U; ++r) {
                windows[2U * r] = 0U;
                windows[2U * r + 1U] = kT;
            }
            const Tensor win_dev = upload_windows(dev, windows);
            const Tensor live5 = upload_live_rows(dev, 5U);

            for (const QsaTopkOrder ord : {QsaTopkOrder::AscendingId, QsaTopkOrder::DescendingScore}) {
                CAPTURE(static_cast<int>(ord));
                Tensor picks_bf16 = alloc_picks(dev);
                qsa_topk(bf16_dev, win_dev, picks_bf16, QsaTopkConfig{.order = ord}, live5);
                CHECK(picks_bf16.to_vector<std::uint32_t>() == make_host_ref_rows(bf16_host, false, windows, ord, 5U));

                Tensor picks_fp32 = alloc_picks(dev);
                qsa_topk(fp32_dev, win_dev, picks_fp32, QsaTopkConfig{.order = ord}, live5);
                CHECK(picks_fp32.to_vector<std::uint32_t>() == make_host_ref_rows(fp32_host, true, windows, ord, 5U));
            }
        }
    }

    TEST_CASE("qsa_topk: CQ0 Metal trace capture and multi-replay with zero dynamic allocation") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kT = 4096U;
        std::mt19937 rng(31415U);
        std::normal_distribution<float> dist(0.0F, 3.0F);

        auto make_scores = [&]() {
            std::vector<std::uint16_t> v(std::size_t{kQsaTopkRows} * kT);
            for (auto& x : v) {
                x = float_to_bf16_bits(dist(rng));
            }
            return v;
        };

        const auto scores_a_host = make_scores();
        const auto scores_b_host = make_scores();
        const auto ord_a = to_ordered_bf16(scores_a_host);
        const auto ord_b = to_ordered_bf16(scores_b_host);

        std::vector<std::uint32_t> win_a_host(2U * kQsaTopkRows, 0U);
        std::vector<std::uint32_t> win_b_host(2U * kQsaTopkRows, 0U);
        for (std::uint32_t r = 0; r < kQsaTopkRows; ++r) {
            win_a_host[2U * r] = (r * 32U) % 512U;
            win_a_host[2U * r + 1U] = (r % 2U == 0U) ? 256U : 2048U;
            win_b_host[2U * r] = (r * 64U) % 1024U;
            win_b_host[2U * r + 1U] = (r % 3U == 0U) ? 512U : (r % 3U == 1U ? 513U : 0U);
        }

        Tensor tr_scores = upload_bf16_scores(dev, scores_a_host, kT);
        Tensor tr_win = upload_windows(dev, win_a_host);
        Tensor tr_picks = alloc_picks(dev);
        Tensor tr_live = upload_live_rows(dev, 4U);
        Tensor tr_stats = upload_stats(dev, 0U, 0U);

        const Tensor scores_a_src = upload_bf16_scores(dev, scores_a_host, kT);
        const Tensor scores_b_src = upload_bf16_scores(dev, scores_b_host, kT);
        const Tensor win_a_src = upload_windows(dev, win_a_host);
        const Tensor win_b_src = upload_windows(dev, win_b_host);

        // Warm up program cache and verify zero dynamic allocation on eager launch.
        qsa_topk(tr_scores, tr_win, tr_picks, {.order = QsaTopkOrder::FusedBf16}, tr_live, tr_stats);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

        ttiom::test::dense::expect_no_allocation(dev, [&]() {
            qsa_topk(tr_scores, tr_win, tr_picks, {.order = QsaTopkOrder::FusedBf16}, tr_live, tr_stats);
        });
        const auto eager_peak = ttiom::test::dense::graph_peak(dev, [&]() {
            qsa_topk(tr_scores, tr_win, tr_picks, {.order = QsaTopkOrder::FusedBf16}, tr_live, tr_stats);
        });
        CHECK(eager_peak.buffer_allocations == 0);

        struct ReplayStep {
            std::uint32_t m_live;
            bool use_b;
        };
        const std::vector<ReplayStep> steps = {
            {4U, false},
            {1U, true},
            {3U, false},
            {16U, true},
            {2U, false},
            {0U, true},
            {1U, false},
        };
        std::vector<Tensor> live_srcs;
        live_srcs.reserve(steps.size());
        for (const auto& s : steps) {
            live_srcs.push_back(upload_live_rows(dev, s.m_live));
        }

        // Reset stats before trace capture.
        const Tensor zero_stats = upload_stats(dev, 0U, 0U);
        ttnn::copy(zero_stats, tr_stats);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        qsa_topk(tr_scores, tr_win, tr_picks, {.order = QsaTopkOrder::FusedBf16}, tr_live, tr_stats);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

        // Capture itself does not execute on device in TT-Metal, so stats start at [0, 0].
        std::uint32_t exp_sc = 0U;
        std::uint32_t exp_rx = 0U;
        for (std::size_t idx = 0; idx < steps.size(); ++idx) {
            const auto [m, use_b] = steps[idx];
            CAPTURE(idx);
            CAPTURE(m);
            CAPTURE(use_b);
            ttnn::copy(live_srcs[idx], tr_live);
            ttnn::copy(use_b ? scores_b_src : scores_a_src, tr_scores);
            ttnn::copy(use_b ? win_b_src : win_a_src, tr_win);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            ttiom::test::dense::expect_no_allocation(
                dev, [&]() { ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true); });

            const auto& ord = use_b ? ord_b : ord_a;
            const auto& win = use_b ? win_b_host : win_a_host;
            const auto ref =
                full_sort_topk(ord, win, kQsaTopkRows, kT, kQsaTopkBf16NegInfOrdered, QsaTopkOrder::FusedBf16, true, m);
            CHECK(tr_picks.to_vector<std::uint32_t>() == ref);

            for (std::uint32_t r = 0; r < m; ++r) {
                if (win[2U * r + 1U] <= kQsaTopkK) {
                    ++exp_sc;
                } else {
                    ++exp_rx;
                }
            }
            const auto st = tr_stats.to_vector<std::uint32_t>();
            CHECK(st[0] == exp_sc);
            CHECK(st[1] == exp_rx);
        }

        ttnn::operations::trace::release_trace(&dev, tid);
    }

    TEST_CASE("qsa_topk: adaptive active-grid regimes, mixed-len_r semaphore reuse, ties/-inf/NaN, and u16 boundary") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kT = 65536U;
        const std::uint16_t neg_inf_bf16 = 0xFF80U;
        const std::uint16_t nan_bf16 = 0x7FC0U;
        const std::uint16_t tie_bf16 = float_to_bf16_bits(2.5F);
        const std::uint16_t hi_bf16 = float_to_bf16_bits(12.0F);
        const std::uint16_t lo_bf16 = float_to_bf16_bits(-3.0F);

        std::vector<std::uint16_t> bf16_host(std::size_t{kQsaTopkRows} * kT, lo_bf16);
        std::vector<float> fp32_host(std::size_t{kQsaTopkRows} * kT, -3.0F);
        for (std::uint32_t r = 0; r < 16U; ++r) {
            const std::size_t row_off = std::size_t{r} * kT;
            for (std::uint32_t c = 0; c < kT; ++c) {
                if ((c % 37U) == (r % 7U)) {
                    bf16_host[row_off + c] = neg_inf_bf16;
                    fp32_host[row_off + c] = -std::numeric_limits<float>::infinity();
                } else if ((c % 53U) == (r % 11U)) {
                    bf16_host[row_off + c] = nan_bf16;
                    fp32_host[row_off + c] = std::numeric_limits<float>::quiet_NaN();
                } else if ((c % 5U) == 0U) {
                    bf16_host[row_off + c] = tie_bf16;
                    fp32_host[row_off + c] = 2.5F;
                }
            }
            // Plant 128 strict-top blocks across [0, 65536), leaving 384 slots to be filled from the tie group.
            for (std::uint32_t i = 0; i < 128U; ++i) {
                const std::uint32_t pos = (i < 64U) ? (i * 7U + 1U) : (kT - 1U - (i - 64U) * 19U);
                bf16_host[row_off + pos] = hi_bf16;
                fp32_host[row_off + pos] = 12.0F;
            }
        }

        const auto ord_bf16 = to_ordered_bf16(bf16_host);
        const auto ord_fp32 = to_ordered_fp32(fp32_host);
        const Tensor bf16_dev = upload_bf16_scores(dev, bf16_host, kT);
        const Tensor fp32_dev = upload_fp32_scores(dev, fp32_host, kT);

        // 1. M_live = 1..4 across every adaptive active-grid threshold (128..65,536 blocks = 512..262,144 tokens).
        for (const std::uint32_t m_live : {1U, 2U, 3U, 4U}) {
            const Tensor live_dev = upload_live_rows(dev, m_live);
            for (const std::uint32_t len_r : {128U, 512U, 513U, 2048U, 4096U, 8192U, 16384U, 32768U, 65536U}) {
                CAPTURE(m_live);
                CAPTURE(len_r);
                std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
                for (std::uint32_t r = 0; r < m_live; ++r) {
                    windows[2U * r] = 0U;
                    windows[2U * r + 1U] = len_r;
                }
                const Tensor win_dev = upload_windows(dev, windows);
                Tensor picks_bf16 = alloc_picks(dev);
                qsa_topk(bf16_dev, win_dev, picks_bf16, {}, live_dev);
                const auto got_bf16 = picks_bf16.to_vector<std::uint32_t>();
                const auto ref_bf16 = full_sort_topk(
                    ord_bf16,
                    windows,
                    kQsaTopkRows,
                    kT,
                    kQsaTopkBf16NegInfOrdered,
                    QsaTopkOrder::AscendingId,
                    true,
                    m_live);
                CHECK(got_bf16 == ref_bf16);
                const auto chk_bf16 = verify_topk_exact_set(
                    ord_bf16,
                    windows,
                    got_bf16,
                    kQsaTopkRows,
                    kT,
                    kQsaTopkBf16NegInfOrdered,
                    QsaTopkOrder::AscendingId,
                    true,
                    m_live);
                CHECK_MESSAGE(chk_bf16.ok, chk_bf16.reason);
            }
        }

        // 2. Mixed-len_r rows inside the same group (M_live = 16 -> 2 rows/group on 8x8): alternating 2,048 (8x1,
        // u16 hist) and 65,536 (8x1, u32 hist) in both orders, stressing per-row semaphore reuse and u16/u32 mode
        // transitions across rows, including CQ0 trace replay.
        {
            std::vector<std::uint32_t> win_a(2U * kQsaTopkRows, 0U);
            std::vector<std::uint32_t> win_b(2U * kQsaTopkRows, 0U);
            for (std::uint32_t r = 0; r < 16U; ++r) {
                const bool small_a = (r < 8U);
                win_a[2U * r] = 0U;
                win_a[2U * r + 1U] = small_a ? 2048U : 65536U;
                win_b[2U * r] = 0U;
                win_b[2U * r + 1U] = small_a ? 65536U : 2048U;
            }
            const Tensor live16 = upload_live_rows(dev, 16U);
            Tensor tr_win = upload_windows(dev, win_a);
            const Tensor win_a_src = upload_windows(dev, win_a);
            const Tensor win_b_src = upload_windows(dev, win_b);
            Tensor picks_bf16 = alloc_picks(dev);
            Tensor picks_fp32 = alloc_picks(dev);

            // Eager BF16 & FP32
            qsa_topk(bf16_dev, tr_win, picks_bf16, {}, live16);
            CHECK(
                picks_bf16.to_vector<std::uint32_t>() == full_sort_topk(
                                                             ord_bf16,
                                                             win_a,
                                                             kQsaTopkRows,
                                                             kT,
                                                             kQsaTopkBf16NegInfOrdered,
                                                             QsaTopkOrder::AscendingId,
                                                             true,
                                                             16U));

            qsa_topk(fp32_dev, tr_win, picks_fp32, {}, live16);
            CHECK(
                picks_fp32.to_vector<std::uint32_t>() == full_sort_topk(
                                                             ord_fp32,
                                                             win_a,
                                                             kQsaTopkRows,
                                                             kT,
                                                             kQsaTopkFp32NegInfOrdered,
                                                             QsaTopkOrder::AscendingId,
                                                             true,
                                                             16U));

            // Traced replay toggling small->large and large->small mixed rows
            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            qsa_topk(bf16_dev, tr_win, picks_bf16, {}, live16);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

            for (const bool use_b : {true, false, true}) {
                ttnn::copy(use_b ? win_b_src : win_a_src, tr_win);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue());
                ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);
                const auto& win = use_b ? win_b : win_a;
                CHECK(
                    picks_bf16.to_vector<std::uint32_t>() == full_sort_topk(
                                                                 ord_bf16,
                                                                 win,
                                                                 kQsaTopkRows,
                                                                 kT,
                                                                 kQsaTopkBf16NegInfOrdered,
                                                                 QsaTopkOrder::AscendingId,
                                                                 true,
                                                                 16U));
            }
            ttnn::operations::trace::release_trace(&dev, tid);
        }

        // 3. Exact u16 overflow boundary: M_live = 4, len_r = 131,072 (524,288 tokens) -> chunk = 8,192, active_w = 8,
        // chunk * active_w = 65,536 > 65,535. All 131,072 elements tied at one BF16 value would wrap u16 to 0 if u16
        // mode were mistakenly selected.
        {
            constexpr std::uint32_t kT500 = 131072U;
            const std::vector<std::uint16_t> all_tied(std::size_t{kQsaTopkRows} * kT500, tie_bf16);
            std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
            for (std::uint32_t r = 0; r < 4U; ++r) {
                windows[2U * r] = 0U;
                windows[2U * r + 1U] = kT500;
            }
            const Tensor tied_dev = upload_bf16_scores(dev, all_tied, kT500);
            const Tensor win_dev = upload_windows(dev, windows);
            const Tensor live4 = upload_live_rows(dev, 4U);
            Tensor picks_dev = alloc_picks(dev);
            qsa_topk(tied_dev, win_dev, picks_dev, {}, live4);
            const auto got = picks_dev.to_vector<std::uint32_t>();
            for (std::uint32_t r = 0; r < 4U; ++r) {
                for (std::uint32_t j = 0; j < kQsaTopkK; ++j) {
                    CHECK(got[std::size_t{r} * kQsaTopkK + j] == j);
                }
            }
            for (std::uint32_t r = 4U; r < kQsaTopkRows; ++r) {
                for (std::uint32_t j = 0; j < kQsaTopkK; ++j) {
                    CHECK(got[std::size_t{r} * kQsaTopkK + j] == skip_row);
                }
            }
        }
    }

    TEST_CASE("qsa_topk: DescendingScore and FusedBf16 parallel emission regimes, 8K/256K, and CQ0 trace replay") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kT = 65536U;
        const std::uint16_t neg_inf_bf16 = 0xFF80U;
        const std::uint16_t nan_bf16 = 0x7FC0U;
        const float neg_inf_f32 = -std::numeric_limits<float>::infinity();
        const float nan_f32 = std::numeric_limits<float>::quiet_NaN();

        std::mt19937 rng(261227U);
        std::vector<std::uint16_t> bf16_host(std::size_t{kQsaTopkRows} * kT, neg_inf_bf16);
        std::vector<float> fp32_host(std::size_t{kQsaTopkRows} * kT, neg_inf_f32);

        // Row 0: single high-byte bin (BF16 0x3F80..0x3FFF -> ordered 0xBF80..0xBFFF, triggers single_hi_fast) + ties +
        // -inf/NaN.
        for (std::uint32_t c = 0; c < kT; ++c) {
            if ((c % 41U) == 0U) {
                bf16_host[c] = neg_inf_bf16;
                fp32_host[c] = neg_inf_f32;
            } else if ((c % 59U) == 0U) {
                bf16_host[c] = nan_bf16;
                fp32_host[c] = nan_f32;
            } else {
                const std::uint16_t bits = static_cast<std::uint16_t>(0x3F80U + (rng() & 0x7FU));
                bf16_host[c] = bits;
                fp32_host[c] = bf16_bits_to_float(bits);
            }
        }

        // Row 1: 3 high-byte bins (2.0..15.9) with straddling ties + -inf/NaN.
        for (std::uint32_t c = 0; c < kT; ++c) {
            const std::size_t idx = std::size_t{1U} * kT + c;
            if ((c % 37U) == 1U) {
                bf16_host[idx] = neg_inf_bf16;
                fp32_host[idx] = neg_inf_f32;
            } else if ((c % 53U) == 2U) {
                bf16_host[idx] = nan_bf16;
                fp32_host[idx] = nan_f32;
            } else if ((c % 97U) == 0U) {
                const float v = 8.0F + static_cast<float>(c % 16U) * 0.5F;
                bf16_host[idx] = float_to_bf16_bits(v);
                fp32_host[idx] = v;
            } else if ((c % 7U) == 0U) {
                bf16_host[idx] = float_to_bf16_bits(4.5F);
                fp32_host[idx] = 4.5F;
            } else {
                const float v = 2.0F + static_cast<float>(c % 15U) * 0.125F;
                bf16_host[idx] = float_to_bf16_bits(v);
                fp32_host[idx] = v;
            }
        }

        // Row 2: wide-range multi-bin (20+ high bytes, positive and negative, -0.0/+0.0) + -inf/NaN.
        std::normal_distribution<float> wide_dist(0.0F, 18.0F);
        for (std::uint32_t c = 0; c < kT; ++c) {
            const std::size_t idx = std::size_t{2U} * kT + c;
            if ((c % 43U) == 3U) {
                bf16_host[idx] = neg_inf_bf16;
                fp32_host[idx] = neg_inf_f32;
            } else if ((c % 61U) == 4U) {
                bf16_host[idx] = nan_bf16;
                fp32_host[idx] = nan_f32;
            } else {
                const float v = wide_dist(rng);
                bf16_host[idx] = float_to_bf16_bits(v);
                fp32_host[idx] = v;
            }
        }
        bf16_host[std::size_t{2U} * kT + 10U] = 0x8000U;
        bf16_host[std::size_t{2U} * kT + 11U] = 0x0000U;
        fp32_host[std::size_t{2U} * kT + 10U] = -0.0F;
        fp32_host[std::size_t{2U} * kT + 11U] = 0.0F;

        // Row 3: all-tied finite score (3.5F) + -inf/NaN.
        for (std::uint32_t c = 0; c < kT; ++c) {
            const std::size_t idx = std::size_t{3U} * kT + c;
            if ((c % 29U) == 5U) {
                bf16_host[idx] = neg_inf_bf16;
                fp32_host[idx] = neg_inf_f32;
            } else if ((c % 47U) == 6U) {
                bf16_host[idx] = nan_bf16;
                fp32_host[idx] = nan_f32;
            } else {
                bf16_host[idx] = float_to_bf16_bits(3.5F);
                fp32_host[idx] = 3.5F;
            }
        }

        // Row 4: heavily-tied threshold (0.0F) with <= 64 strictly greater scores (exercises bf16_small_gt fast path)
        // + -inf/NaN.
        for (std::uint32_t c = 0; c < kT; ++c) {
            const std::size_t idx = std::size_t{4U} * kT + c;
            if ((c % 31U) == 7U) {
                bf16_host[idx] = neg_inf_bf16;
                fp32_host[idx] = neg_inf_f32;
            } else if ((c % 67U) == 8U) {
                bf16_host[idx] = nan_bf16;
                fp32_host[idx] = nan_f32;
            } else {
                bf16_host[idx] = float_to_bf16_bits(0.0F);
                fp32_host[idx] = 0.0F;
            }
        }
        for (std::uint32_t j = 0; j < 24U; ++j) {
            const std::uint32_t pos = 130U + j * 83U;
            const float v = 1.0F + static_cast<float>(j % 11U) * 1.25F;
            bf16_host[std::size_t{4U} * kT + pos] = float_to_bf16_bits(v);
            fp32_host[std::size_t{4U} * kT + pos] = v;
        }

        const auto ord_bf16 = to_ordered_bf16(bf16_host);
        const auto ord_fp32 = to_ordered_fp32(fp32_host);
        const Tensor bf16_dev = upload_bf16_scores(dev, bf16_host, kT);
        const Tensor fp32_dev = upload_fp32_scores(dev, fp32_host, kT);

        // 1. Eager parity across short (<= 512), 8K (2,048), and 256K (65,536) windows for M_live in {1, 2, 4}.
        for (const std::uint32_t m_live : {1U, 2U, 4U}) {
            const Tensor live_dev = upload_live_rows(dev, m_live);
            for (const std::uint32_t len_r : {128U, 512U, 2048U, 65536U}) {
                CAPTURE(m_live);
                CAPTURE(len_r);
                std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
                for (std::uint32_t r = 0; r < m_live; ++r) {
                    windows[2U * r] = 0U;
                    windows[2U * r + 1U] = len_r;
                }
                const Tensor win_dev = upload_windows(dev, windows);

                for (const QsaTopkOrder ord : {QsaTopkOrder::DescendingScore, QsaTopkOrder::FusedBf16}) {
                    CAPTURE(static_cast<int>(ord));
                    Tensor picks_bf16 = alloc_picks(dev);
                    qsa_topk(bf16_dev, win_dev, picks_bf16, QsaTopkConfig{.order = ord}, live_dev);
                    const auto ref_bf16 = full_sort_topk(
                        ord_bf16, windows, kQsaTopkRows, kT, kQsaTopkBf16NegInfOrdered, ord, true, m_live);
                    CHECK(picks_bf16.to_vector<std::uint32_t>() == ref_bf16);
                }

                Tensor picks_fp32 = alloc_picks(dev);
                qsa_topk(
                    fp32_dev, win_dev, picks_fp32, QsaTopkConfig{.order = QsaTopkOrder::DescendingScore}, live_dev);
                const auto ref_fp32 = full_sort_topk(
                    ord_fp32,
                    windows,
                    kQsaTopkRows,
                    kT,
                    kQsaTopkFp32NegInfOrdered,
                    QsaTopkOrder::DescendingScore,
                    true,
                    m_live);
                CHECK(picks_fp32.to_vector<std::uint32_t>() == ref_fp32);
            }
        }

        // 1b. Non-zero start_r + bf16_small_gt (Row 4) across 8K (2,048) and 256K-scale windows.
        {
            const std::uint32_t m_live = 5U;
            const Tensor live_dev = upload_live_rows(dev, m_live);
            for (const std::pair<std::uint32_t, std::uint32_t> win :
                 {std::pair{123U, 2048U}, std::pair{0U, 2048U}, std::pair{123U, 16384U}}) {
                CAPTURE(win.first);
                CAPTURE(win.second);
                std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
                for (std::uint32_t r = 0; r < m_live; ++r) {
                    windows[2U * r] = win.first;
                    windows[2U * r + 1U] = win.second;
                }
                const Tensor win_dev = upload_windows(dev, windows);
                for (const QsaTopkOrder ord : {QsaTopkOrder::DescendingScore, QsaTopkOrder::FusedBf16}) {
                    CAPTURE(static_cast<int>(ord));
                    Tensor picks_bf16 = alloc_picks(dev);
                    qsa_topk(bf16_dev, win_dev, picks_bf16, QsaTopkConfig{.order = ord}, live_dev);
                    const auto ref_bf16 = full_sort_topk(
                        ord_bf16, windows, kQsaTopkRows, kT, kQsaTopkBf16NegInfOrdered, ord, true, m_live);
                    CHECK(picks_bf16.to_vector<std::uint32_t>() == ref_bf16);
                }
            }
        }

        // 2. Multi-iteration CQ0 trace replay for DescendingScore (BF16 & FP32) and FusedBf16 (BF16) cycling across
        //    single-hi fast path, multi-bin parallel path, short windows, 8K, and 256K.
        struct TraceStep {
            std::uint32_t m_live;
            std::uint32_t len_r;
        };
        const std::vector<TraceStep> trace_steps = {
            {1U, 2048U},
            {4U, 65536U},
            {2U, 300U},
            {4U, 2048U},
            {1U, 65536U},
        };
        std::vector<std::vector<std::uint32_t>> step_wins;
        std::vector<Tensor> step_win_srcs;
        std::vector<Tensor> step_live_srcs;
        for (const auto& s : trace_steps) {
            std::vector<std::uint32_t> w(2U * kQsaTopkRows, 0U);
            for (std::uint32_t r = 0; r < s.m_live; ++r) {
                w[2U * r] = 0U;
                w[2U * r + 1U] = s.len_r;
            }
            step_win_srcs.push_back(upload_windows(dev, w));
            step_live_srcs.push_back(upload_live_rows(dev, s.m_live));
            step_wins.push_back(std::move(w));
        }

        auto run_traced = [&](const Tensor& scores_dev,
                              const std::vector<std::uint32_t>& ord_host,
                              std::uint32_t neg_inf_ord,
                              QsaTopkOrder ord) {
            Tensor tr_win = upload_windows(dev, step_wins[0]);
            Tensor tr_live = upload_live_rows(dev, trace_steps[0].m_live);
            Tensor tr_picks = alloc_picks(dev);

            // Warm program cache.
            qsa_topk(scores_dev, tr_win, tr_picks, QsaTopkConfig{.order = ord}, tr_live);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            qsa_topk(scores_dev, tr_win, tr_picks, QsaTopkConfig{.order = ord}, tr_live);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

            for (std::size_t idx = 0; idx < trace_steps.size(); ++idx) {
                CAPTURE(idx);
                CAPTURE(trace_steps[idx].m_live);
                CAPTURE(trace_steps[idx].len_r);
                ttnn::copy(step_win_srcs[idx], tr_win);
                ttnn::copy(step_live_srcs[idx], tr_live);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

                ttiom::test::dense::expect_no_allocation(dev, [&]() {
                    ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);
                });
                const auto ref = full_sort_topk(
                    ord_host, step_wins[idx], kQsaTopkRows, kT, neg_inf_ord, ord, true, trace_steps[idx].m_live);
                CHECK(tr_picks.to_vector<std::uint32_t>() == ref);
            }
            ttnn::operations::trace::release_trace(&dev, tid);
        };

        run_traced(bf16_dev, ord_bf16, kQsaTopkBf16NegInfOrdered, QsaTopkOrder::DescendingScore);
        run_traced(bf16_dev, ord_bf16, kQsaTopkBf16NegInfOrdered, QsaTopkOrder::FusedBf16);
        run_traced(fp32_dev, ord_fp32, kQsaTopkFp32NegInfOrdered, QsaTopkOrder::DescendingScore);
    }

    TEST_CASE("qsa_topk: multi-row-per-group descending sort does not collide with next-row Pass-1 semaphore") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kT = 2048U;
        const std::uint16_t neg_inf_bf16 = 0xFF80U;
        const float neg_inf_f32 = -std::numeric_limits<float>::infinity();

        std::mt19937 rng(2612271U);
        std::vector<std::uint16_t> bf16_host(std::size_t{kQsaTopkRows} * kT, neg_inf_bf16);
        std::vector<float> fp32_host(std::size_t{kQsaTopkRows} * kT, neg_inf_f32);

        // Fill all 32 rows with distributions that exercise multi-row-per-group (M_live = 16 and 32 -> 2 and 4 rows
        // per group) with uneven Row-0 sort slices (some peers get 0 elements while others sort 100+ elements),
        // alongside wide multi-bin, bf16_small_gt, and all-tied rows.
        std::normal_distribution<float> wide_dist(0.0F, 12.0F);
        for (std::uint32_t r = 0; r < kQsaTopkRows; ++r) {
            const std::size_t base = std::size_t{r} * kT;
            const std::uint32_t kind = r % 4U;
            if (kind == 0U) {
                // Heavily skewed multi-bin: ~250 values in one wide range + ~300 ties in a single bin so some Row-0
                // peers finish sort immediately (my_cnt == 0) while another peer sorts a large slice.
                for (std::uint32_t c = 0; c < kT; ++c) {
                    float v = -10.0F;
                    if (c < 260U) {
                        v = 1.0F + static_cast<float>(rng() % 256U) * 0.0625F;
                    } else if (c < 560U) {
                        v = 0.5F;
                    }
                    bf16_host[base + c] = float_to_bf16_bits(v);
                    fp32_host[base + c] = v;
                }
            } else if (kind == 1U) {
                // Wide multi-bin normal distribution.
                for (std::uint32_t c = 0; c < kT; ++c) {
                    const float v = wide_dist(rng);
                    bf16_host[base + c] = float_to_bf16_bits(v);
                    fp32_host[base + c] = v;
                }
            } else if (kind == 2U) {
                // bf16_small_gt (<= 64 strictly greater than tied threshold).
                for (std::uint32_t c = 0; c < kT; ++c) {
                    bf16_host[base + c] = float_to_bf16_bits(0.0F);
                    fp32_host[base + c] = 0.0F;
                }
                for (std::uint32_t j = 0; j < 20U; ++j) {
                    const std::uint32_t pos = 17U + j * 71U;
                    const float v = 2.0F + static_cast<float>(j) * 0.25F;
                    bf16_host[base + pos] = float_to_bf16_bits(v);
                    fp32_host[base + pos] = v;
                }
            } else {
                // All-tied finite score.
                for (std::uint32_t c = 0; c < kT; ++c) {
                    bf16_host[base + c] = float_to_bf16_bits(3.0F);
                    fp32_host[base + c] = 3.0F;
                }
            }
        }

        const auto ord_bf16 = to_ordered_bf16(bf16_host);
        const auto ord_fp32 = to_ordered_fp32(fp32_host);
        const Tensor bf16_dev = upload_bf16_scores(dev, bf16_host, kT);
        const Tensor fp32_dev = upload_fp32_scores(dev, fp32_host, kT);

        for (const std::uint32_t m_live : {16U, 32U}) {
            const Tensor live_dev = upload_live_rows(dev, m_live);
            for (const std::uint32_t len_r : {1536U, 2048U}) {
                CAPTURE(m_live);
                CAPTURE(len_r);
                std::vector<std::uint32_t> windows(2U * kQsaTopkRows, 0U);
                for (std::uint32_t r = 0; r < m_live; ++r) {
                    windows[2U * r] = 0U;
                    windows[2U * r + 1U] = len_r;
                }
                const Tensor win_dev = upload_windows(dev, windows);

                for (const QsaTopkOrder ord : {QsaTopkOrder::FusedBf16, QsaTopkOrder::DescendingScore}) {
                    CAPTURE(static_cast<int>(ord));
                    const auto ref_bf16 = full_sort_topk(
                        ord_bf16, windows, kQsaTopkRows, kT, kQsaTopkBf16NegInfOrdered, ord, true, m_live);
                    Tensor picks_bf16 = alloc_picks(dev);
                    for (int iter = 0; iter < 16; ++iter) {
                        CAPTURE(iter);
                        qsa_topk(bf16_dev, win_dev, picks_bf16, QsaTopkConfig{.order = ord}, live_dev);
                        REQUIRE(picks_bf16.to_vector<std::uint32_t>() == ref_bf16);
                    }
                }

                const auto ref_fp32 = full_sort_topk(
                    ord_fp32,
                    windows,
                    kQsaTopkRows,
                    kT,
                    kQsaTopkFp32NegInfOrdered,
                    QsaTopkOrder::DescendingScore,
                    true,
                    m_live);
                Tensor picks_fp32 = alloc_picks(dev);
                for (int iter = 0; iter < 8; ++iter) {
                    CAPTURE(iter);
                    qsa_topk(
                        fp32_dev, win_dev, picks_fp32, QsaTopkConfig{.order = QsaTopkOrder::DescendingScore}, live_dev);
                    REQUIRE(picks_fp32.to_vector<std::uint32_t>() == ref_fp32);
                }
            }
        }
    }
}
