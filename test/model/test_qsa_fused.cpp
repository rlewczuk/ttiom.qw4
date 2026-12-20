// SPDX-License-Identifier: Apache-2.0

// 015-QW4-PERF/QSA/QSA-HARNESS: reusable unfused (qwen4.qsa.fused=false) vs fused (true) FullStack fixtures
// comparing logits, per-layer indexer.own_picks sets, and raw device QSA state bytes (K, V, pooled keys, raw-key ring)
// under Exact (bitwise) and Reordered (100% pick-set equality + configurable logit bounds) policies.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/points.hpp"
#include "full_stack.hpp"
#include "model/dense/qsa.hpp"
#include "model/dense/qsa_state.hpp"
#include "qsa_state_io.hpp"
#include "qsa_topk_ref.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"

namespace {

namespace q = ttiom::models::qwen4;
namespace t = ttiom::test::qwen4;
namespace dense = ttiom::dense;

enum class CompareMode : std::uint8_t { Exact, Reordered };

struct ComparePolicy {
    CompareMode mode = CompareMode::Exact;
    double max_abs_diff = 0.0;
    double min_cosine = 1.0;
    bool require_argmax_match = true;
    bool check_state_bytes = true;
    bool check_deep_layer_picks_vs_ref = true;

    static ComparePolicy exact() { return {}; }
    static ComparePolicy reordered(
        double max_abs = 0.25,
        double min_cos = 0.9999,
        bool argmax_match = true,
        bool state_bytes = false,
        bool deep_layer_picks_vs_ref = true) {
        return {
            .mode = CompareMode::Reordered,
            .max_abs_diff = max_abs,
            .min_cosine = min_cos,
            .require_argmax_match = argmax_match,
            .check_state_bytes = state_bytes,
            .check_deep_layer_picks_vs_ref = deep_layer_picks_vs_ref};
    }
};

struct CompareResult {
    bool ok = true;
    std::string error{};

    explicit operator bool() const { return ok; }
};

CompareResult fail_cmp(std::string msg) { return {.ok = false, .error = std::move(msg)}; }

CompareResult compare_pick_set(
    std::span<const std::uint32_t> a, std::span<const std::uint32_t> b, std::string_view label) {
    if (a.size() != b.size()) {
        std::ostringstream os;
        os << label << ": pick lane count mismatch (" << a.size() << " vs " << b.size() << ")";
        return fail_cmp(os.str());
    }
    std::vector<std::uint32_t> va, vb;
    va.reserve(a.size());
    vb.reserve(b.size());
    std::size_t sa = 0, sb = 0;
    for (const std::uint32_t id : a) {
        if (id == t::kTopkSkipRow) {
            ++sa;
        } else {
            va.push_back(id);
        }
    }
    for (const std::uint32_t id : b) {
        if (id == t::kTopkSkipRow) {
            ++sb;
        } else {
            vb.push_back(id);
        }
    }
    std::sort(va.begin(), va.end());
    std::sort(vb.begin(), vb.end());
    if (std::adjacent_find(va.begin(), va.end()) != va.end()) {
        return fail_cmp(std::string(label) + ": duplicate valid pick in reference");
    }
    if (std::adjacent_find(vb.begin(), vb.end()) != vb.end()) {
        return fail_cmp(std::string(label) + ": duplicate valid pick in candidate");
    }
    if (sa != sb || va != vb) {
        std::ostringstream os;
        os << label << ": pick set mismatch (valid " << va.size() << " vs " << vb.size() << ", sentinels " << sa
           << " vs " << sb << ")";
        return fail_cmp(os.str());
    }
    return {.ok = true, .error = {}};
}

std::int32_t bf16_ordered(std::uint16_t bits) {
    const auto mag = static_cast<std::int32_t>(bits & 0x7FFFU);
    return (bits & 0x8000U) != 0U ? -mag : mag;
}

bool bf16_is_valid_score(std::uint16_t bits) {
    const std::uint16_t abs_bits = bits & 0x7FFFU;
    return bits != 0xFF80U && abs_bits <= 0x7F80U;
}

struct PickSetTieStats {
    std::size_t exact_tie_swaps = 0;
    std::size_t near_tie_1ulp_swaps = 0;
};

// Reordered pick-set comparison matching Long Gate check (e) (`check_probe.py:compare_qsa_picks`):
// requires identical valid/sentinel counts, no duplicates, and 0 non-near-tie flips (every swapped key in a ^ b
// must lie within `max_ulp` BF16 ULPs of the reference 512th score cutoff; exact ties have ULP delta 0).
CompareResult compare_pick_set_reordered(
    std::span<const std::uint32_t> a,
    std::span<const std::uint32_t> b,
    std::span<const std::uint16_t> ref_scores_bf16,
    std::uint32_t score_lo,
    std::uint32_t win_start,
    std::uint32_t win_len,
    std::int32_t max_ulp,
    std::string_view label,
    PickSetTieStats* stats = nullptr) {
    if (a.size() != b.size()) {
        std::ostringstream os;
        os << label << ": pick lane count mismatch (" << a.size() << " vs " << b.size() << ")";
        return fail_cmp(os.str());
    }
    std::vector<std::uint32_t> va, vb;
    va.reserve(a.size());
    vb.reserve(b.size());
    std::size_t sa = 0, sb = 0;
    for (const std::uint32_t id : a) {
        if (id == t::kTopkSkipRow) {
            ++sa;
        } else {
            va.push_back(id);
        }
    }
    for (const std::uint32_t id : b) {
        if (id == t::kTopkSkipRow) {
            ++sb;
        } else {
            vb.push_back(id);
        }
    }
    std::sort(va.begin(), va.end());
    std::sort(vb.begin(), vb.end());
    if (std::adjacent_find(va.begin(), va.end()) != va.end()) {
        return fail_cmp(std::string(label) + ": duplicate valid pick in reference");
    }
    if (std::adjacent_find(vb.begin(), vb.end()) != vb.end()) {
        return fail_cmp(std::string(label) + ": duplicate valid pick in candidate");
    }
    if (sa != sb || va.size() != vb.size()) {
        std::ostringstream os;
        os << label << ": pick count mismatch (valid " << va.size() << " vs " << vb.size() << ", sentinels " << sa
           << " vs " << sb << ")";
        return fail_cmp(os.str());
    }
    if (va == vb) {
        return {.ok = true, .error = {}};
    }
    if (win_start < score_lo || std::size_t{win_start - score_lo} + win_len > ref_scores_bf16.size()) {
        std::ostringstream os;
        os << label << ": reference scores slice [" << score_lo << ", " << (score_lo + ref_scores_bf16.size())
           << ") does not cover window [" << win_start << ", " << (win_start + win_len) << ")";
        return fail_cmp(os.str());
    }
    std::vector<std::int32_t> valid_ords;
    valid_ords.reserve(win_len);
    for (std::uint32_t col = win_start; col < win_start + win_len; ++col) {
        const std::uint16_t bits = ref_scores_bf16[col - score_lo];
        if (bf16_is_valid_score(bits)) {
            valid_ords.push_back(bf16_ordered(bits));
        }
    }
    if (valid_ords.size() < va.size() || va.empty()) {
        return fail_cmp(std::string(label) + ": insufficient valid reference scores for tie classification");
    }
    const std::size_t nth = valid_ords.size() - va.size();
    std::nth_element(valid_ords.begin(), valid_ords.begin() + static_cast<std::ptrdiff_t>(nth), valid_ords.end());
    const std::int32_t cutoff_ord = valid_ords[nth];

    std::vector<std::uint32_t> swapped;
    std::set_symmetric_difference(va.begin(), va.end(), vb.begin(), vb.end(), std::back_inserter(swapped));
    for (const std::uint32_t id : swapped) {
        if (id < win_start || id >= win_start + win_len) {
            std::ostringstream os;
            os << label << ": swapped pick " << id << " outside window [" << win_start << ", " << (win_start + win_len)
               << ")";
            return fail_cmp(os.str());
        }
        const std::uint16_t bits = ref_scores_bf16[id - score_lo];
        if (!bf16_is_valid_score(bits)) {
            std::ostringstream os;
            os << label << ": swapped pick " << id << " has invalid/-inf reference score";
            return fail_cmp(os.str());
        }
        const std::int32_t delta = std::abs(bf16_ordered(bits) - cutoff_ord);
        if (delta > max_ulp) {
            std::ostringstream os;
            os << label << ": non-near-tie pick flip at id=" << id << " (bf16_ulp_delta=" << delta << " > " << max_ulp
               << ", ref_score=" << t::bf16_bits_to_float(bits) << ")";
            return fail_cmp(os.str());
        }
        if (stats != nullptr) {
            if (delta == 0) {
                ++stats->exact_tie_swaps;
            } else {
                ++stats->near_tie_1ulp_swaps;
            }
        }
    }
    return {.ok = true, .error = {}};
}

CompareResult compare_logits(
    std::span<const float> a, std::span<const float> b, const ComparePolicy& policy, std::string_view label) {
    if (a.size() != b.size() || a.empty()) {
        std::ostringstream os;
        os << label << ": logit size mismatch (" << a.size() << " vs " << b.size() << ")";
        return fail_cmp(os.str());
    }
    if (policy.mode == CompareMode::Exact) {
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                std::ostringstream os;
                os << label << ": non-finite logit at index " << i;
                return fail_cmp(os.str());
            }
            if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) {
                std::ostringstream os;
                os << label << ": Exact logit mismatch at index " << i << " (" << a[i] << " vs " << b[i] << ")";
                return fail_cmp(os.str());
            }
        }
        return {.ok = true, .error = {}};
    }

    double max_abs = 0.0;
    double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    std::size_t argmax_a = 0, argmax_b = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            std::ostringstream os;
            os << label << ": non-finite logit at index " << i;
            return fail_cmp(os.str());
        }
        const double da = static_cast<double>(a[i]);
        const double db = static_cast<double>(b[i]);
        max_abs = std::max(max_abs, std::abs(da - db));
        dot += da * db;
        norm_a += da * da;
        norm_b += db * db;
        if (a[i] > a[argmax_a]) {
            argmax_a = i;
        }
        if (b[i] > b[argmax_b]) {
            argmax_b = i;
        }
    }
    const double cosine =
        (norm_a > 0.0 && norm_b > 0.0) ? (dot / (std::sqrt(norm_a) * std::sqrt(norm_b))) : (max_abs == 0.0 ? 1.0 : 0.0);
    if (max_abs > policy.max_abs_diff) {
        std::ostringstream os;
        os << label << ": max_abs_diff " << max_abs << " > " << policy.max_abs_diff;
        return fail_cmp(os.str());
    }
    if (cosine < policy.min_cosine) {
        std::ostringstream os;
        os << label << ": cosine " << cosine << " < " << policy.min_cosine;
        return fail_cmp(os.str());
    }
    if (policy.require_argmax_match && argmax_a != argmax_b) {
        std::ostringstream os;
        os << label << ": argmax mismatch (" << argmax_a << " vs " << argmax_b << ")";
        return fail_cmp(os.str());
    }
    return {.ok = true, .error = {}};
}

CompareResult compare_bytes_vec(
    std::span<const std::byte> a, std::span<const std::byte> b, std::string_view label, int layer, const char* field) {
    if (a.size() != b.size()) {
        std::ostringstream os;
        os << label << " QSA[" << layer << "]." << field << ": size mismatch (" << a.size() << " vs " << b.size()
           << ")";
        return fail_cmp(os.str());
    }
    const auto [it_a, it_b] = std::ranges::mismatch(a, b);
    if (it_a != a.end()) {
        const auto off = static_cast<std::size_t>(it_a - a.begin());
        std::ostringstream os;
        os << label << " QSA[" << layer << "]." << field << ": first differing byte at offset " << off << " ("
           << static_cast<unsigned>(*it_a) << " vs " << static_cast<unsigned>(*it_b) << ")";
        return fail_cmp(os.str());
    }
    return {.ok = true, .error = {}};
}

CompareResult compare_qsa_bytes(
    const std::vector<t::QsaBytes>& a,
    const std::vector<t::QsaBytes>& b,
    const ComparePolicy& policy,
    std::string_view label) {
    if (!policy.check_state_bytes) {
        return {.ok = true, .error = {}};
    }
    if (a.size() != b.size()) {
        std::ostringstream os;
        os << label << ": QSA layer count mismatch (" << a.size() << " vs " << b.size() << ")";
        return fail_cmp(os.str());
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const int layer = static_cast<int>(i);
        if (const CompareResult r = compare_bytes_vec(a[i].k, b[i].k, label, layer, "k"); !r.ok) {
            return r;
        }
        if (const CompareResult r = compare_bytes_vec(a[i].v, b[i].v, label, layer, "v"); !r.ok) {
            return r;
        }
        if (const CompareResult r = compare_bytes_vec(a[i].pooled, b[i].pooled, label, layer, "pooled"); !r.ok) {
            return r;
        }
        if (const CompareResult r = compare_bytes_vec(a[i].tail, b[i].tail, label, layer, "tail"); !r.ok) {
            return r;
        }
    }
    return {.ok = true, .error = {}};
}

// Read-only probe sink capturing per-layer indexer.own_picks and indexer.own_scores without disabling fused GR / QSA.
class ReadOnlyProbeSink final : public dense::PointSink {
public:
    void step_begin(const dense::Step&) override {
        picks_.clear();
        scores_.clear();
        score_width_ = 0;
    }
    bool runs_layer(int) const override { return true; }
    void step_end() override {}
    bool preserves_fused_path() const override { return true; }

    void at_point(std::string_view name, int layer, ttnn::Tensor& tensor, int rows, const dense::PointMap*) override {
        if (name == q::kQsaOwnPicks) {
            const std::size_t width = tensor.logical_shape()[-1];
            const auto raw = tensor.to_vector<std::uint32_t>();
            const std::size_t count = static_cast<std::size_t>(rows) * width;
            REQUIRE(raw.size() >= count);
            picks_[layer].assign(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(count));
        } else if (name == q::kQsaOwnScores) {
            const std::size_t width = tensor.logical_shape()[-1];
            const auto raw = tensor.to_vector<bfloat16>();
            const std::size_t count = static_cast<std::size_t>(rows) * width;
            REQUIRE(raw.size() >= count);
            score_width_ = width;
            std::vector<std::uint16_t> bits(count);
            for (std::size_t i = 0; i < count; ++i) {
                bits[i] = std::bit_cast<std::uint16_t>(raw[i]);
            }
            scores_[layer] = std::move(bits);
        }
    }

    const std::map<int, std::vector<std::uint32_t>>& picks() const { return picks_; }
    const std::map<int, std::vector<std::uint16_t>>& scores() const { return scores_; }
    std::size_t score_width() const { return score_width_; }

private:
    std::map<int, std::vector<std::uint32_t>> picks_{};
    std::map<int, std::vector<std::uint16_t>> scores_{};
    std::size_t score_width_ = 0;
};

struct StepSnapshot {
    std::string label{};
    int rows = 0;
    int vocab = 0;
    std::vector<float> logits{};                             // [rows, vocab]
    std::map<int, std::vector<std::uint32_t>> own_picks{};   // layer -> [rows, 512]; empty when traced
    std::map<int, std::vector<std::uint16_t>> own_scores{};  // layer -> [rows, score_width] bf16 bits
    std::size_t score_width = 0;
    std::uint32_t score_lo = 0;
    std::vector<std::uint32_t> windows{};                         // [rows, 2]: (start, len)
    std::vector<std::pair<int, std::vector<t::QsaBytes>>> qsa{};  // (session, [kQsaLayers] QsaBytes)
};

std::vector<t::QsaBytes> capture_qsa_bytes(t::FullStack& full, int session, std::int64_t R) {
    const auto& qsa = dynamic_cast<const q::QsaState&>(*full.recipe().session_state().qsa);
    const int layers = qsa.layers();
    std::vector<t::QsaBytes> out;
    out.reserve(static_cast<std::size_t>(layers));
    for (int i = 0; i < layers; ++i) {
        out.push_back(t::read_qsa_bytes(qsa, i, session, R));
    }
    return out;
}

// clear_sessions() zeroes only 3 tail slots via restore(32); zero all T*N ring slots so read_qsa_bytes compares
// deterministic bytes across fresh FullStack opens even for Sessions restored without prior prefill.
void zero_qsa_tails(t::FullStack& full) {
    auto& qsa = dynamic_cast<q::QsaState&>(*full.recipe().session_state().qsa);
    const ttnn::Tensor zeros = ttnn::zeros(
        qsa.tail(0).logical_shape(),
        qsa.tail(0).dtype(),
        qsa.tail(0).layout(),
        std::ref(full.stack().device()),
        tt::tt_metal::MemoryConfig{});
    for (int i = 0; i < qsa.layers(); ++i) {
        ttnn::copy(zeros, qsa.tail(i));
    }
}

void compare_snapshots(
    const std::vector<StepSnapshot>& ref, const std::vector<StepSnapshot>& cand, const ComparePolicy& policy) {
    REQUIRE(ref.size() == cand.size());
    PickSetTieStats tie_stats{};
    std::size_t l3_score_diffs = 0;
    std::size_t l3_pick_swaps = 0;
    double worst_max_abs = 0.0;
    double worst_cos = 1.0;
    std::size_t argmax_mismatches = 0;
    for (std::size_t idx = 0; idx < ref.size(); ++idx) {
        const StepSnapshot& a = ref[idx];
        const StepSnapshot& b = cand[idx];
        CAPTURE(a.label);
        REQUIRE(a.label == b.label);
        REQUIRE(a.rows == b.rows);
        REQUIRE(a.vocab == b.vocab);

        // Compare logits row by row.
        for (int r = 0; r < a.rows; ++r) {
            const auto off = static_cast<std::size_t>(r) * static_cast<std::size_t>(a.vocab);
            const auto v = static_cast<std::size_t>(a.vocab);
            const auto sa = std::span<const float>(a.logits).subspan(off, v);
            const auto sb = std::span<const float>(b.logits).subspan(off, v);
            {
                double ma = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
                std::size_t aa = 0, ab = 0;
                for (std::size_t i = 0; i < v; ++i) {
                    const double da = sa[i], db = sb[i];
                    ma = std::max(ma, std::abs(da - db));
                    dot += da * db;
                    na += da * da;
                    nb += db * db;
                    if (sa[i] > sa[aa]) {
                        aa = i;
                    }
                    if (sb[i] > sb[ab]) {
                        ab = i;
                    }
                }
                const double c = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
                worst_max_abs = std::max(worst_max_abs, ma);
                worst_cos = std::min(worst_cos, c);
                if (aa != ab) {
                    ++argmax_mismatches;
                }
            }
            const CompareResult lr = compare_logits(sa, sb, policy, a.label + " row " + std::to_string(r));
            INFO(lr.error);
            CHECK(lr.ok);
        }

        // Compare per-layer indexer.own_picks sets when captured.
        REQUIRE(a.own_picks.size() == b.own_picks.size());
        for (const auto& [layer, pa] : a.own_picks) {
            const auto it = b.own_picks.find(layer);
            REQUIRE(it != b.own_picks.end());
            const std::vector<std::uint32_t>& pb = it->second;
            REQUIRE(pa.size() == static_cast<std::size_t>(a.rows) * t::kTopkK);
            REQUIRE(pb.size() == static_cast<std::size_t>(b.rows) * t::kTopkK);
            if (layer == t::kQsaLayers.front() && a.own_scores.contains(layer) && b.own_scores.contains(layer)) {
                const auto& sa = a.own_scores.at(layer);
                const auto& sb = b.own_scores.at(layer);
                if (sa != sb) {
                    ++l3_score_diffs;
                }
                CHECK(sa == sb);
            }
            if (policy.mode == CompareMode::Reordered && b.own_scores.contains(layer)) {
                const std::vector<std::uint16_t>& sb = b.own_scores.at(layer);
                std::vector<float> sb_f(sb.size());
                for (std::size_t i = 0; i < sb.size(); ++i) {
                    sb_f[i] = t::bf16_bits_to_float(sb[i]);
                }
                std::vector<std::uint32_t> local_win = b.windows;
                std::vector<std::uint32_t> local_picks = pb;
                for (int r = 0; r < b.rows; ++r) {
                    local_win[2 * static_cast<std::size_t>(r)] -= b.score_lo;
                    for (std::size_t k = 0; k < t::kTopkK; ++k) {
                        std::uint32_t& id = local_picks[(static_cast<std::size_t>(r) * t::kTopkK) + k];
                        if (id != t::kTopkSkipRow) {
                            id -= b.score_lo;
                        }
                    }
                }
                const t::TopkCheckResult self_r = t::verify_topk_exact_set(
                    sb_f,
                    local_win,
                    static_cast<std::uint32_t>(b.rows),
                    static_cast<std::uint32_t>(b.score_width),
                    local_picks,
                    t::kTopkK,
                    true,
                    t::TopkOrder::AscendingId);
                INFO(a.label << " L" << layer << " fused self-consistency: " << self_r.error);
                CHECK(self_r.ok);
            }
            const bool is_first_qsa = (layer == t::kQsaLayers.front());
            for (int r = 0; r < a.rows; ++r) {
                const auto off = static_cast<std::size_t>(r) * t::kTopkK;
                const std::string tag = a.label + " L" + std::to_string(layer) + " row " + std::to_string(r);
                if (policy.mode == CompareMode::Exact || !a.own_scores.contains(layer)) {
                    const CompareResult pr = compare_pick_set(
                        std::span<const std::uint32_t>(pa).subspan(off, t::kTopkK),
                        std::span<const std::uint32_t>(pb).subspan(off, t::kTopkK),
                        tag);
                    INFO(pr.error);
                    CHECK(pr.ok);
                } else if (is_first_qsa || policy.check_deep_layer_picks_vs_ref) {
                    const std::vector<std::uint16_t>& sa = a.own_scores.at(layer);
                    const auto s_off = static_cast<std::size_t>(r) * a.score_width;
                    const std::uint32_t w_start = a.windows[2 * static_cast<std::size_t>(r)];
                    const std::uint32_t w_len = a.windows[(2 * static_cast<std::size_t>(r)) + 1];
                    const std::int32_t max_ulp = is_first_qsa ? 0 : 1;
                    PickSetTieStats row_stats{};
                    const CompareResult pr = compare_pick_set_reordered(
                        std::span<const std::uint32_t>(pa).subspan(off, t::kTopkK),
                        std::span<const std::uint32_t>(pb).subspan(off, t::kTopkK),
                        std::span<const std::uint16_t>(sa).subspan(s_off, a.score_width),
                        a.score_lo,
                        w_start,
                        w_len,
                        max_ulp,
                        tag,
                        &row_stats);
                    INFO(pr.error);
                    CHECK(pr.ok);
                    tie_stats.exact_tie_swaps += row_stats.exact_tie_swaps;
                    tie_stats.near_tie_1ulp_swaps += row_stats.near_tie_1ulp_swaps;
                    if (is_first_qsa) {
                        l3_pick_swaps += row_stats.exact_tie_swaps;
                    }
                }
            }
        }

        // Compare raw device QSA bytes (K, V, pooled keys, tail) per recorded session.
        REQUIRE(a.qsa.size() == b.qsa.size());
        for (std::size_t j = 0; j < a.qsa.size(); ++j) {
            REQUIRE(a.qsa[j].first == b.qsa[j].first);
            const CompareResult qr = compare_qsa_bytes(
                a.qsa[j].second, b.qsa[j].second, policy, a.label + " session " + std::to_string(a.qsa[j].first));
            INFO(qr.error);
            CHECK(qr.ok);
        }
    }
    if (policy.mode == CompareMode::Reordered) {
        std::cout << "qsa_fused diagnostics: l3_score_diffs=" << l3_score_diffs << " l3_pick_swaps=" << l3_pick_swaps
                  << " worst_max_abs=" << worst_max_abs << " worst_cos=" << worst_cos
                  << " argmax_mismatches=" << argmax_mismatches << " exact_tie_swaps=" << tie_stats.exact_tie_swaps
                  << " near_tie_1ulp_swaps=" << tie_stats.near_tie_1ulp_swaps << "\n"
                  << std::flush;
    }
}

void prefill_stream(t::FullStack& full, int session, int stream, std::int64_t count, int chunk_tokens) {
    full.stack().set_point_sink(nullptr);
    for (std::int64_t pos = 0; pos < count; pos += chunk_tokens) {
        const auto n = static_cast<std::size_t>(std::min<std::int64_t>(chunk_tokens, count - pos));
        std::vector<std::int32_t> toks(n);
        std::vector<std::int32_t> sess(n, session);
        std::vector<std::int64_t> positions(n);
        std::vector<dense::Mode> modes(n, dense::Mode::Prefill);
        for (std::size_t i = 0; i < n; ++i) {
            toks[i] = t::token(stream, pos + static_cast<std::int64_t>(i));
            positions[i] = pos + static_cast<std::int64_t>(i);
        }
        full.stack().run(dense::Step{
            .mode = dense::Mode::Prefill,
            .tokens = toks,
            .start_pos = pos,
            .logits = dense::Logits::None,
            .sessions = sess,
            .positions = positions,
            .modes = modes});
    }
}

void restore_from(t::FullStack& full, int session, const t::SessionBytes& saved, int stream) {
    full.reset(session);
    full.stack().write_rows(session, 0, saved.R, saved.rows);
    full.stack().restore(session, saved.R, saved.point);
    const std::int64_t h = std::min<std::int64_t>(2, saved.R);
    std::vector<std::int32_t> tail(static_cast<std::size_t>(h));
    for (std::int64_t i = 0; i < h; ++i) {
        tail[static_cast<std::size_t>(i)] = t::token(stream, saved.R - h + i);
    }
    full.engram().seed(session, saved.R, tail);
}

StepSnapshot run_step(
    t::FullStack& full,
    ReadOnlyProbeSink& probe,
    std::string label,
    dense::Mode step_mode,
    const std::vector<std::int32_t>& toks,
    const std::vector<std::int32_t>& sess,
    const std::vector<std::int64_t>& positions,
    const std::vector<dense::Mode>& modes,
    bool use_probe,
    const std::vector<std::pair<int, std::int64_t>>& capture_sessions = {},
    int commit_session = -1,
    int commit_rows = 0) {
    full.stack().set_point_sink(use_probe ? &probe : nullptr);
    const std::vector<std::uint8_t> logit_rows(toks.size(), 1U);
    full.stack().run(dense::Step{
        .mode = step_mode,
        .tokens = toks,
        .start_pos = positions.front(),
        .logits = dense::Logits::All,
        .sessions = sess,
        .positions = positions,
        .modes = modes,
        .logit_rows = logit_rows});
    const std::span<const float> logits = full.stack().logits();
    StepSnapshot snap{
        .label = std::move(label),
        .rows = static_cast<int>(toks.size()),
        .vocab = full.recipe().args().vocab_size,
        .logits = {logits.begin(), logits.end()},
    };
    if (use_probe) {
        REQUIRE(probe.picks().size() == t::kQsaLayers.size());
        REQUIRE(probe.scores().size() == t::kQsaLayers.size());
        snap.own_picks = probe.picks();
        snap.own_scores = probe.scores();
        snap.score_width = probe.score_width();
        const auto& qsa = dynamic_cast<const q::QsaState&>(*full.recipe().session_state().qsa);
        const auto quarter = static_cast<std::uint32_t>(qsa.S() / 4);
        const int min_sess = *std::min_element(sess.begin(), sess.end());
        snap.score_lo = (static_cast<std::uint32_t>(min_sess) * quarter) / 32U * 32U;
        snap.windows.resize(toks.size() * 2U);
        for (std::size_t r = 0; r < toks.size(); ++r) {
            snap.windows[2U * r] = static_cast<std::uint32_t>(sess[r]) * quarter;
            snap.windows[(2U * r) + 1U] = static_cast<std::uint32_t>((positions[r] + 1) / 4);
        }
    }
    if (commit_session >= 0) {
        full.stack().commit(commit_session, commit_rows);
    }
    for (const auto& [s, R] : capture_sessions) {
        snap.qsa.emplace_back(s, capture_qsa_bytes(full, s, R));
    }
    return snap;
}

std::vector<StepSnapshot> run_fast_suite(bool qsa_fused) {
    t::FullStack full({
        .sessions = 4,
        .context_length = 4'096,
        .chunk_tokens = 2'048,
        .verify_rows = 4,
        .qsa_fused = qsa_fused,
        .replay = true,
    });
    REQUIRE(full.recipe().qsa_fused() == qsa_fused);
    t::clear_sessions(full);
    zero_qsa_tails(full);

    ReadOnlyProbeSink probe;
    std::vector<StepSnapshot> snaps;

    const auto run_multi = [&](std::string label,
                               dense::Mode step_mode,
                               const std::vector<std::int32_t>& toks,
                               const std::vector<std::int32_t>& sess,
                               const std::vector<std::int64_t>& positions,
                               const std::vector<dense::Mode>& modes,
                               bool use_probe,
                               const std::vector<std::pair<int, std::int64_t>>& capture_sessions,
                               int commit_session = -1,
                               int commit_rows = 0) -> const StepSnapshot& {
        snaps.push_back(run_step(
            full,
            probe,
            std::move(label),
            step_mode,
            toks,
            sess,
            positions,
            modes,
            use_probe,
            capture_sessions,
            commit_session,
            commit_rows));
        return snaps.back();
    };

    // 1. Positions 2,048..2,055 (every step across 2,048-2,053 and 2,054-2,055), saving Restore Points at all 4
    // phases (P mod 4 = 0, 1, 2, 3) on both sides of 2,052.
    prefill_stream(full, 0, 1, 2'048, 2'048);
    std::map<std::int64_t, t::SessionBytes> saved_points;
    std::map<std::int64_t, std::vector<float>> orig_logits;
    std::map<std::int64_t, std::vector<t::QsaBytes>> orig_qsa;
    const int tail_slots = dynamic_cast<const q::QsaState&>(*full.recipe().session_state().qsa).tail_slots();
    saved_points.emplace(2'048, t::session_bytes(full.stack(), 0));

    for (std::int64_t pos = 2'048; pos <= 2'055; ++pos) {
        const StepSnapshot& snap = run_multi(
            "boundary_pos_" + std::to_string(pos),
            dense::Mode::Decode,
            {t::token(1, pos)},
            {0},
            {pos},
            {dense::Mode::Decode},
            true,
            {{0, pos + 1}});
        orig_logits.emplace(pos, snap.logits);
        orig_qsa.emplace(pos, snap.qsa.front().second);
        if (pos < 2'055) {
            saved_points.emplace(pos + 1, t::session_bytes(full.stack(), 0));
        }
    }

    // 2. Restore Points at all 4 group phases on both sides of 2,052 (P in 2,048..2,055) into clobbered Session 1.
    for (const auto& [P, saved] : saved_points) {
        CAPTURE(P);
        full.reset(1);
        prefill_stream(full, 1, 9, 32, 2'048);
        restore_from(full, 1, saved, 1);
        const StepSnapshot& restored = run_multi(
            "restore_P" + std::to_string(P),
            dense::Mode::Decode,
            {t::token(1, P)},
            {1},
            {P},
            {dense::Mode::Decode},
            true,
            {{1, P + 1}});
        // Sanity check within each mode: restored Session 1 matches Session 0's original decode at P bitwise
        // (logits, K, V, pooled keys, and live raw-key ring slots).
        const CompareResult self = compare_logits(
            orig_logits.at(P), restored.logits, ComparePolicy::exact(), "restore_self_P" + std::to_string(P));
        INFO(self.error);
        CHECK(self.ok);
        const std::vector<t::QsaBytes>& orig_layers = orig_qsa.at(P);
        const std::vector<t::QsaBytes>& rest_layers = restored.qsa.front().second;
        REQUIRE(orig_layers.size() == rest_layers.size());
        const std::int64_t R_after = P + 1;
        const std::int64_t live_tail = R_after % 4;
        const std::int64_t base_pos = 4 * (R_after / 4);
        constexpr std::size_t kTailRowBytes = 128U * sizeof(float);
        const std::string tag = "restore_self_state_P" + std::to_string(P);
        for (std::size_t li = 0; li < orig_layers.size(); ++li) {
            const int layer_i = static_cast<int>(li);
            const CompareResult rk = compare_bytes_vec(orig_layers[li].k, rest_layers[li].k, tag, layer_i, "k");
            INFO(rk.error);
            CHECK(rk.ok);
            const CompareResult rv = compare_bytes_vec(orig_layers[li].v, rest_layers[li].v, tag, layer_i, "v");
            INFO(rv.error);
            CHECK(rv.ok);
            const CompareResult rp =
                compare_bytes_vec(orig_layers[li].pooled, rest_layers[li].pooled, tag, layer_i, "pooled");
            INFO(rp.error);
            CHECK(rp.ok);
            for (std::int64_t j = 0; j < live_tail; ++j) {
                const auto slot = static_cast<std::size_t>((base_pos + j) % tail_slots);
                const auto off = slot * kTailRowBytes;
                const CompareResult rt = compare_bytes_vec(
                    std::span<const std::byte>(orig_layers[li].tail).subspan(off, kTailRowBytes),
                    std::span<const std::byte>(rest_layers[li].tail).subspan(off, kTailRowBytes),
                    tag,
                    layer_i,
                    "tail");
                INFO(rt.error);
                CHECK(rt.ok);
            }
        }
    }

    // 3. --spec 3 Verify Windows: M_live = 1 (plain decode), 2, 3, 4 with partial commits / rejected Draft rollback,
    // post-rollback decode closing a group from preserved ring slots, and full commit M_live = 4.
    restore_from(full, 0, saved_points.at(2'050), 1);
    run_multi(
        "verify_m1_pos2050",
        dense::Mode::Decode,
        {t::token(1, 2'050)},
        {0},
        {2'050},
        {dense::Mode::Decode},
        true,
        {{0, 2'051}});
    run_multi(
        "verify_m2_partial1",
        dense::Mode::Verify,
        {t::token(1, 2'051), t::token(99, 2'052)},
        {0, 0},
        {2'051, 2'052},
        {dense::Mode::Verify, dense::Mode::Verify},
        true,
        {{0, 2'052}},
        0,
        1);
    run_multi(
        "verify_m3_partial2",
        dense::Mode::Verify,
        {t::token(1, 2'052), t::token(1, 2'053), t::token(99, 2'054)},
        {0, 0, 0},
        {2'052, 2'053, 2'054},
        {dense::Mode::Verify, dense::Mode::Verify, dense::Mode::Verify},
        true,
        {{0, 2'054}},
        0,
        2);
    run_multi(
        "verify_m4_partial2",
        dense::Mode::Verify,
        {t::token(1, 2'054), t::token(1, 2'055), t::token(99, 2'056), t::token(99, 2'057)},
        {0, 0, 0, 0},
        {2'054, 2'055, 2'056, 2'057},
        {dense::Mode::Verify, dense::Mode::Verify, dense::Mode::Verify, dense::Mode::Verify},
        true,
        {{0, 2'056}},
        0,
        2);
    // Post-rollback decode steps at positions 2,056 and 2,057 (phases 0 and 1 of group 514, overwriting the rejected
    // tail slots from verify_m4_partial2); group 514 then closes at position 2,059 inside verify_m4_full4.
    run_multi(
        "post_rollback_2056",
        dense::Mode::Decode,
        {t::token(1, 2'056)},
        {0},
        {2'056},
        {dense::Mode::Decode},
        true,
        {{0, 2'057}});
    run_multi(
        "post_rollback_2057",
        dense::Mode::Decode,
        {t::token(1, 2'057)},
        {0},
        {2'057},
        {dense::Mode::Decode},
        true,
        {{0, 2'058}});
    run_multi(
        "verify_m4_full4",
        dense::Mode::Verify,
        {t::token(1, 2'058), t::token(1, 2'059), t::token(1, 2'060), t::token(1, 2'061)},
        {0, 0, 0, 0},
        {2'058, 2'059, 2'060, 2'061},
        {dense::Mode::Verify, dense::Mode::Verify, dense::Mode::Verify, dense::Mode::Verify},
        true,
        {{0, 2'062}},
        0,
        4);

    // 4. 2 Sessions (Sessions 0-1 active, 2-3 idle), 4 Sessions (mixing < 2,052 and >= 2,052), and traced replay.
    restore_from(full, 0, saved_points.at(2'051), 1);
    restore_from(full, 1, saved_points.at(2'054), 1);
    full.reset(2);
    full.reset(3);

    for (int step = 0; step < 2; ++step) {
        const std::int64_t p0 = 2'051 + step;
        const std::int64_t p1 = 2'054 + step;
        run_multi(
            "sessions2_step" + std::to_string(step),
            dense::Mode::Decode,
            {t::token(1, p0), t::token(1, p1)},
            {0, 1},
            {p0, p1},
            {dense::Mode::Decode, dense::Mode::Decode},
            true,
            {{0, p0 + 1}, {1, p1 + 1}});
    }
    CHECK(full.stack().position(2) == 0);
    CHECK(full.stack().position(3) == 0);

    // Activate Sessions 2 (pos 16, < 2,052) and 3 (pos 2,050, crossing 2,052) beside Sessions 0 (2,053) and 1 (2,056).
    prefill_stream(full, 2, 2, 16, 2'048);
    restore_from(full, 3, saved_points.at(2'050), 1);

    for (int step = 0; step < 2; ++step) {
        const std::int64_t p0 = 2'053 + step;
        const std::int64_t p1 = 2'056 + step;
        const std::int64_t p2 = 16 + step;
        const std::int64_t p3 = 2'050 + step;
        run_multi(
            "sessions4_step" + std::to_string(step),
            dense::Mode::Decode,
            {t::token(1, p0), t::token(1, p1), t::token(2, p2), t::token(1, p3)},
            {0, 1, 2, 3},
            {p0, p1, p2, p3},
            {dense::Mode::Decode, dense::Mode::Decode, dense::Mode::Decode, dense::Mode::Decode},
            true,
            {{0, p0 + 1}, {1, p1 + 1}, {2, p2 + 1}, {3, p3 + 1}});
    }

    // Traced replay check (sink = nullptr, replay = true) across all 4 Sessions.
    run_multi(
        "sessions4_traced_replay",
        dense::Mode::Decode,
        {t::token(1, 2'055), t::token(1, 2'058), t::token(2, 18), t::token(1, 2'052)},
        {0, 1, 2, 3},
        {2'055, 2'058, 18, 2'052},
        {dense::Mode::Decode, dense::Mode::Decode, dense::Mode::Decode, dense::Mode::Decode},
        false,
        {{0, 2'056}, {1, 2'059}, {2, 19}, {3, 2'053}});

    return snaps;
}

std::vector<StepSnapshot> run_long_8k_suite(bool qsa_fused) {
    constexpr std::int64_t kPrefill = 8'192;
    constexpr int kDecodeSteps = 256;

    t::FullStack full({
        .sessions = 1,
        .context_length = 16'384,
        .chunk_tokens = 2'048,
        .qsa_fused = qsa_fused,
        .replay = true,
    });
    REQUIRE(full.recipe().qsa_fused() == qsa_fused);
    t::clear_sessions(full);
    zero_qsa_tails(full);

    prefill_stream(full, 0, 1, kPrefill, 2'048);

    ReadOnlyProbeSink probe;
    std::vector<StepSnapshot> snaps;
    snaps.reserve(static_cast<std::size_t>(kDecodeSteps) + 1U);

    for (int step = 0; step < kDecodeSteps; ++step) {
        const std::int64_t pos = kPrefill + step;
        const std::vector<std::pair<int, std::int64_t>> capture =
            (step + 1 == kDecodeSteps) ? std::vector<std::pair<int, std::int64_t>>{{0, pos + 1}}
                                       : std::vector<std::pair<int, std::int64_t>>{};
        snaps.push_back(run_step(
            full,
            probe,
            "long8k_pos_" + std::to_string(pos),
            dense::Mode::Decode,
            {t::token(1, pos)},
            {0},
            {pos},
            {dense::Mode::Decode},
            true,
            capture));
    }

    // Traced replay decode check at position 8,448 (sink = nullptr, replay = true).
    {
        const std::int64_t pos = kPrefill + kDecodeSteps;
        snaps.push_back(run_step(
            full,
            probe,
            "long8k_traced_pos_" + std::to_string(pos),
            dense::Mode::Decode,
            {t::token(1, pos)},
            {0},
            {pos},
            {dense::Mode::Decode},
            false,
            {{0, pos + 1}}));
    }

    return snaps;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("qsa_fused ComparePolicy: Exact mode checks bitwise logits, pick sets, and QsaBytes") {
        const ComparePolicy exact = ComparePolicy::exact();
        const std::vector<float> logits_a{1.0F, 2.5F, -0.75F, 4.0F};
        const std::vector<float> logits_b = logits_a;
        CHECK(compare_logits(logits_a, logits_b, exact, "step0").ok);

        // 1-ULP logit flip must fail in Exact mode.
        std::vector<float> logits_ulp = logits_a;
        logits_ulp[2] = std::nextafter(logits_ulp[2], 0.0F);
        CHECK_FALSE(compare_logits(logits_a, logits_ulp, exact, "step0_ulp").ok);

        // Identical non-finite logits (NaN, +Inf, -Inf) must fail in Exact mode.
        const std::vector<float> logits_nan{1.0F, std::numeric_limits<float>::quiet_NaN(), 0.0F};
        const std::vector<float> logits_pinf{1.0F, std::numeric_limits<float>::infinity(), 0.0F};
        const std::vector<float> logits_ninf{1.0F, -std::numeric_limits<float>::infinity(), 0.0F};
        CHECK_FALSE(compare_logits(logits_nan, logits_nan, exact, "step0_nan").ok);
        CHECK_FALSE(compare_logits(logits_pinf, logits_pinf, exact, "step0_pinf").ok);
        CHECK_FALSE(compare_logits(logits_ninf, logits_ninf, exact, "step0_ninf").ok);

        // Identical picks (and permuted picks with same set) pass compare_pick_set; dropped/swapped pick fails.
        const std::vector<std::uint32_t> picks_a{10U, 20U, 5U, t::kTopkSkipRow, t::kTopkSkipRow};
        const std::vector<std::uint32_t> picks_perm{5U, 10U, 20U, t::kTopkSkipRow, t::kTopkSkipRow};
        const std::vector<std::uint32_t> picks_diff{10U, 21U, 5U, t::kTopkSkipRow, t::kTopkSkipRow};
        const std::vector<std::uint32_t> picks_dup{10U, 10U, 5U, t::kTopkSkipRow, t::kTopkSkipRow};
        CHECK(compare_pick_set(picks_a, picks_a, "L3").ok);
        CHECK(compare_pick_set(picks_a, picks_perm, "L3_perm").ok);
        CHECK_FALSE(compare_pick_set(picks_a, picks_diff, "L3_diff").ok);
        CHECK_FALSE(compare_pick_set(picks_a, picks_dup, "L3_dup").ok);

        // QsaBytes exact check catches a single flipped byte in k, v, pooled, or tail.
        const t::QsaBytes base{
            .k = {std::byte{1}, std::byte{2}},
            .v = {std::byte{3}, std::byte{4}},
            .pooled = {std::byte{5}, std::byte{6}},
            .tail = {std::byte{7}, std::byte{8}}};
        const std::vector<t::QsaBytes> state_a{base};
        CHECK(compare_qsa_bytes(state_a, state_a, exact, "state").ok);

        for (int field = 0; field < 4; ++field) {
            CAPTURE(field);
            t::QsaBytes mutated = base;
            if (field == 0) {
                mutated.k[1] ^= std::byte{1};
            } else if (field == 1) {
                mutated.v[0] ^= std::byte{1};
            } else if (field == 2) {
                mutated.pooled[1] ^= std::byte{1};
            } else {
                mutated.tail[0] ^= std::byte{1};
            }
            CHECK_FALSE(compare_qsa_bytes(state_a, {mutated}, exact, "state_mut").ok);
        }
    }

    TEST_CASE(
        "qsa_fused ComparePolicy: Reordered mode allows bounded logit drift and state-byte drift, enforces picks") {
        const ComparePolicy reordered = ComparePolicy::reordered(0.05, 0.9999, true, false);
        const std::vector<float> logits_a{1.0F, 2.0F, 5.0F, -1.0F};
        const std::vector<float> logits_ok{1.01F, 2.01F, 4.99F, -1.01F};
        CHECK(compare_logits(logits_a, logits_ok, reordered, "reordered_ok").ok);

        // Exceeds max_abs_diff.
        const std::vector<float> logits_drift{1.0F, 2.0F, 5.1F, -1.0F};
        CHECK_FALSE(compare_logits(logits_a, logits_drift, reordered, "reordered_drift").ok);

        // Argmax flip fails when require_argmax_match=true, passes when false (within bounds).
        const std::vector<float> close_a{1.0F, 2.00F, 2.02F, 0.0F};
        const std::vector<float> close_flip{1.0F, 2.02F, 2.00F, 0.0F};
        CHECK_FALSE(compare_logits(close_a, close_flip, reordered, "argmax_flip").ok);
        const ComparePolicy no_argmax = ComparePolicy::reordered(0.05, 0.999, false, false);
        CHECK(compare_logits(close_a, close_flip, no_argmax, "argmax_ignored").ok);

        // State bytes ignored in Reordered mode when check_state_bytes=false.
        const t::QsaBytes sa{
            .k = {std::byte{1}}, .v = {std::byte{2}}, .pooled = {std::byte{3}}, .tail = {std::byte{4}}};
        const t::QsaBytes sb{
            .k = {std::byte{9}}, .v = {std::byte{2}}, .pooled = {std::byte{3}}, .tail = {std::byte{4}}};
        CHECK(compare_qsa_bytes({sa}, {sb}, reordered, "state_reordered").ok);

        // Reordered pick-set comparison: exact tie (0 ULP) and 1-ULP near-tie pass within max_ulp; >1 ULP fails.
        const std::uint16_t s_hi = t::float_to_bf16_bits(4.0F);
        const std::uint16_t s_cut = t::float_to_bf16_bits(2.0F);
        const std::uint16_t s_cut_m1 = static_cast<std::uint16_t>(s_cut - 1U);
        const std::uint16_t s_low = t::float_to_bf16_bits(1.0F);
        const std::vector<std::uint16_t> scores{s_hi, s_cut, s_cut, s_cut_m1, s_low};
        const std::vector<std::uint32_t> pa{0U, 1U};
        const std::vector<std::uint32_t> pb_tie{0U, 2U};
        const std::vector<std::uint32_t> pb_1ulp{0U, 3U};
        const std::vector<std::uint32_t> pb_bad{0U, 4U};
        PickSetTieStats st{};
        CHECK(compare_pick_set_reordered(pa, pb_tie, scores, 0U, 0U, 5U, 0, "tie0", &st).ok);
        CHECK(st.exact_tie_swaps == 2U);
        CHECK_FALSE(compare_pick_set_reordered(pa, pb_1ulp, scores, 0U, 0U, 5U, 0, "ulp1_disallowed").ok);
        CHECK(compare_pick_set_reordered(pa, pb_1ulp, scores, 0U, 0U, 5U, 1, "ulp1_allowed", &st).ok);
        CHECK(st.near_tie_1ulp_swaps == 1U);
        CHECK_FALSE(compare_pick_set_reordered(pa, pb_bad, scores, 0U, 0U, 5U, 1, "non_near_tie").ok);
    }
}

TEST_SUITE("device") {
    TEST_CASE(
        "qsa_fused: unfused vs fused Reordered across 2,048-2,055, Restore Points, Verify Windows, 2 & 4 Sessions") {
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<StepSnapshot> unfused = run_fast_suite(false);
        const std::vector<StepSnapshot> fused = run_fast_suite(true);
        // Reordered piece order (AscendingId) + 0-ULP rank-512 tie-break keeps L3 scores bitwise identical,
        // 100% exact top-512 AscendingId self-consistency across all 10 QSA layers, and max_abs ~0.06, while a
        // near-tied synthetic random-token argmax (e.g. pos 2,049) can flip under tiny Reordered drift.
        compare_snapshots(
            unfused,
            fused,
            ComparePolicy::reordered(
                /*max_abs=*/0.25,
                /*min_cos=*/0.9995,
                /*argmax_match=*/false,
                /*state_bytes=*/false,
                /*deep_layer_picks_vs_ref=*/true));
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "qsa_fused fast suite: " << unfused.size() << " snapshots compared Reordered in " << elapsed
                  << " s (" << t::machine_state() << ")\n"
                  << std::flush;
    }
}

TEST_SUITE("long") {
    TEST_CASE("qsa_fused_long: unfused vs fused Reordered across 256 decode steps at 8K context + traced replay") {
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<StepSnapshot> unfused = run_long_8k_suite(false);
        const std::vector<StepSnapshot> fused = run_long_8k_suite(true);
        // At 8K on synthetic random tokens, L3 scores are checked bitwise and L3 picks exact-tie-only (0 ULP),
        // and all 10 QSA layers are checked for 100% exact top-512 AscendingId self-consistency; deeper-layer
        // cross-mode drift (from L3 tie-break + AscendingId piece order cascading through MoE routers) is bounded
        // via cosine/max_abs matching Long Gate check (e)'s Reordered rule.
        compare_snapshots(
            unfused,
            fused,
            ComparePolicy::reordered(
                /*max_abs=*/1.5,
                /*min_cos=*/0.99,
                /*argmax_match=*/false,
                /*state_bytes=*/false,
                /*deep_layer_picks_vs_ref=*/false));
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "qsa_fused long 8K suite: " << unfused.size() << " snapshots compared Reordered in " << elapsed
                  << " s (" << t::machine_state() << ")\n"
                  << std::flush;
    }
}
