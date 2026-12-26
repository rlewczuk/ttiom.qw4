// SPDX-License-Identifier: Apache-2.0

// 015-QW4-PERF/QSA/QSA-HARNESS: reusable unfused (qwen4.qsa.fused=false) vs fused (true) FullStack fixtures
// comparing logits, per-layer indexer.own_picks / indexer.own_scores, and raw device QSA state bytes (K, V, pooled
// keys, raw-key ring) under Exact (bitwise) and Reordered (100% top-512 self-consistency + cross-mode pick-overlap
// floors + calibrated ZeroMoe logit bounds) policies.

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
#include <optional>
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
    bool check_self_consistency = false;
    double min_l3_overlap = 1.0;
    double min_pick_overlap = 1.0;
    double min_mean_pick_overlap = 1.0;
    std::optional<std::size_t> max_pick_diff = std::size_t{0};

    static ComparePolicy exact() { return {}; }
    static ComparePolicy reordered(
        double max_abs = 0.25,
        double min_cos = 0.9995,
        bool argmax_match = false,
        bool state_bytes = false,
        double l3_overlap = 1.0,
        double pick_overlap = 0.996,
        double mean_overlap = 0.996,
        std::optional<std::size_t> max_diff = std::size_t{2}) {
        return {
            .mode = CompareMode::Reordered,
            .max_abs_diff = max_abs,
            .min_cosine = min_cos,
            .require_argmax_match = argmax_match,
            .check_state_bytes = state_bytes,
            .check_self_consistency = true,
            .min_l3_overlap = l3_overlap,
            .min_pick_overlap = pick_overlap,
            .min_mean_pick_overlap = mean_overlap,
            .max_pick_diff = max_diff};
    }
    static ComparePolicy reordered_long() {
        // ZeroMoe at 8K amplifies router_proj's 0-6 ULP (~1e-7) split-K FP32 rounding in shared_gate_ across BF16
        // boundaries (even unfused-vs-unfused QSA drops to cos 0.9925 at pos 8293); 0.99 accommodates this without
        // relaxing max_abs_diff (1.50), self-consistency, or 2K reordered() (0.9995).
        // L3 min_l3_overlap = 0.996 (<= 2 non-tie diffs out of 512): qsa_proj IndexQK FP32 K-reduction order differs
        // from WeightMatmul by max_abs 3.34e-6, shifting 2 prefill blocks (id=841, 1013) at pos 8222 by -1 BF16 ULP
        // (7.15625 -> 7.125) onto the exact 7.125 rank-512 cutoff where qsa_topk's AscendingId tie-breaker picks
        // lower-ID tied blocks (non_tie_diff = 2/512 = 0.996094); 2K reordered() keeps 1.0 (0 non-tie diffs).
        return reordered(1.50, 0.99, false, false, 0.996, 0.80, 0.95, std::nullopt);
    }
};

struct CompareResult {
    bool ok = true;
    std::string error{};

    explicit operator bool() const { return ok; }
};

struct PickCompareResult {
    bool ok = true;
    std::size_t diff = 0;
    double overlap = 1.0;
    std::size_t non_tie_diff = 0;
    double non_tie_overlap = 1.0;
    std::string error{};

    explicit operator bool() const { return ok; }
};

struct RefScoreWindow {
    std::span<const float> scores;
    std::uint32_t score_col_lo = 0;
    std::uint32_t win_start_rel = 0;
    std::uint32_t win_len = 0;
};

std::int32_t bf16_ordered(float f) {
    const std::uint16_t bits = t::float_to_bf16_bits(f);
    const auto mag = static_cast<std::int32_t>(bits & 0x7FFFU);
    return (bits & 0x8000U) != 0U ? -mag : mag;
}

CompareResult fail_cmp(std::string msg) { return {.ok = false, .error = std::move(msg)}; }

PickCompareResult compare_pick_set_policy(
    std::span<const std::uint32_t> a,
    std::span<const std::uint32_t> b,
    int layer,
    const ComparePolicy& policy,
    std::string_view label,
    const RefScoreWindow* l3_ref_scores = nullptr) {
    if (a.size() != b.size()) {
        std::ostringstream os;
        os << label << ": pick lane count mismatch (" << a.size() << " vs " << b.size() << ")";
        return {.ok = false, .diff = a.size(), .overlap = 0.0, .error = os.str()};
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
        return {
            .ok = false,
            .diff = va.size(),
            .overlap = 0.0,
            .error = std::string(label) + ": duplicate valid pick in reference"};
    }
    if (std::adjacent_find(vb.begin(), vb.end()) != vb.end()) {
        return {
            .ok = false,
            .diff = vb.size(),
            .overlap = 0.0,
            .error = std::string(label) + ": duplicate valid pick in candidate"};
    }
    if (sa != sb || va.size() != vb.size()) {
        std::ostringstream os;
        os << label << ": pick count mismatch (valid " << va.size() << " vs " << vb.size() << ", sentinels " << sa
           << " vs " << sb << ")";
        return {.ok = false, .diff = std::max(va.size(), vb.size()), .overlap = 0.0, .error = os.str()};
    }
    std::vector<std::uint32_t> only_a;
    std::set_difference(va.begin(), va.end(), vb.begin(), vb.end(), std::back_inserter(only_a));
    const std::size_t diff = only_a.size();
    const double overlap = va.empty() ? 1.0 : static_cast<double>(va.size() - diff) / static_cast<double>(va.size());
    if (policy.mode == CompareMode::Exact) {
        if (diff != 0) {
            std::ostringstream os;
            os << label << ": pick set mismatch (valid " << va.size() << " vs " << vb.size() << ", sentinels " << sa
               << " vs " << sb << ", diff " << diff << ")";
            return {
                .ok = false,
                .diff = diff,
                .overlap = overlap,
                .non_tie_diff = diff,
                .non_tie_overlap = overlap,
                .error = os.str()};
        }
        return {.ok = true, .diff = 0, .overlap = overlap, .non_tie_diff = 0, .non_tie_overlap = overlap, .error = {}};
    }
    std::size_t non_tie_diff = diff;
    double non_tie_overlap = overlap;
    if (layer == 3 && l3_ref_scores != nullptr && diff > 0 && !va.empty()) {
        const std::size_t w0 = l3_ref_scores->win_start_rel;
        const std::size_t wl = l3_ref_scores->win_len;
        if (w0 + wl > l3_ref_scores->scores.size()) {
            return {
                .ok = false,
                .diff = diff,
                .overlap = overlap,
                .non_tie_diff = diff,
                .non_tie_overlap = overlap,
                .error = std::string(label) + ": L3 reference score slice too short for window"};
        }
        std::vector<std::int32_t> ords;
        ords.reserve(wl);
        for (std::size_t c = 0; c < wl; ++c) {
            const float s = l3_ref_scores->scores[w0 + c];
            if (std::isfinite(s)) {
                ords.push_back(bf16_ordered(s));
            }
        }
        if (ords.size() < va.size()) {
            return {
                .ok = false,
                .diff = diff,
                .overlap = overlap,
                .non_tie_diff = diff,
                .non_tie_overlap = overlap,
                .error = std::string(label) + ": insufficient finite L3 reference scores for tie cutoff"};
        }
        const std::size_t nth = ords.size() - va.size();
        std::nth_element(ords.begin(), ords.begin() + static_cast<std::ptrdiff_t>(nth), ords.end());
        const std::int32_t cut_ord = ords[nth];

        std::vector<std::uint32_t> only_b;
        std::set_difference(vb.begin(), vb.end(), va.begin(), va.end(), std::back_inserter(only_b));
        const auto count_non_tie = [&](const std::vector<std::uint32_t>& ids, std::size_t& out_count) -> bool {
            out_count = 0;
            for (const std::uint32_t id : ids) {
                if (id < l3_ref_scores->score_col_lo) {
                    return false;
                }
                const std::size_t rel = static_cast<std::size_t>(id - l3_ref_scores->score_col_lo);
                if (rel < w0 || rel >= w0 + wl) {
                    return false;
                }
                const float s = l3_ref_scores->scores[rel];
                if (!std::isfinite(s)) {
                    return false;
                }
                if (bf16_ordered(s) != cut_ord) {
                    ++out_count;
                }
            }
            return true;
        };
        std::size_t nt_a = 0, nt_b = 0;
        if (!count_non_tie(only_a, nt_a) || !count_non_tie(only_b, nt_b)) {
            return {
                .ok = false,
                .diff = diff,
                .overlap = overlap,
                .non_tie_diff = diff,
                .non_tie_overlap = overlap,
                .error = std::string(label) + ": swapped L3 pick outside valid reference window"};
        }
        non_tie_diff = std::max(nt_a, nt_b);
        non_tie_overlap = static_cast<double>(va.size() - non_tie_diff) / static_cast<double>(va.size());
    }
    if (layer == 3 && non_tie_overlap < policy.min_l3_overlap) {
        std::ostringstream os;
        os << label << ": L3 non-tie pick overlap " << non_tie_overlap << " < " << policy.min_l3_overlap
           << " (non_tie_diff " << non_tie_diff << "/" << va.size() << ", raw diff " << diff << ")";
        return {
            .ok = false,
            .diff = diff,
            .overlap = overlap,
            .non_tie_diff = non_tie_diff,
            .non_tie_overlap = non_tie_overlap,
            .error = os.str()};
    }
    if (overlap < policy.min_pick_overlap || (policy.max_pick_diff.has_value() && diff > *policy.max_pick_diff)) {
        std::ostringstream os;
        os << label << ": pick overlap " << overlap << " < " << policy.min_pick_overlap << " (diff " << diff << "/"
           << va.size() << ")";
        return {
            .ok = false,
            .diff = diff,
            .overlap = overlap,
            .non_tie_diff = non_tie_diff,
            .non_tie_overlap = non_tie_overlap,
            .error = os.str()};
    }
    return {
        .ok = true,
        .diff = diff,
        .overlap = overlap,
        .non_tie_diff = non_tie_diff,
        .non_tie_overlap = non_tie_overlap,
        .error = {}};
}

CompareResult compare_pick_set(
    std::span<const std::uint32_t> a, std::span<const std::uint32_t> b, std::string_view label) {
    const PickCompareResult r = compare_pick_set_policy(a, b, 3, ComparePolicy::exact(), label);
    return {.ok = r.ok, .error = r.error};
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

// Read-only probe sink capturing per-layer indexer.own_picks and indexer.own_scores without disabling fused GR / QSA
// paths (wants() returns false for internal points qsa.q_normed, qsa.k_normed, indexer.q_normed).
class ReadOnlyProbeSink final : public dense::PointSink {
public:
    void step_begin(const dense::Step&) override {
        picks_.clear();
        scores_.clear();
        score_widths_.clear();
        score_fp32_.clear();
    }
    bool runs_layer(int) const override { return true; }
    void step_end() override {}
    bool preserves_fused_path() const override { return true; }
    bool wants(std::string_view name) const override { return name == q::kQsaOwnPicks || name == q::kQsaOwnScores; }

    void at_point(std::string_view name, int layer, ttnn::Tensor& tensor, int rows, const dense::PointMap*) override {
        if (name == q::kQsaOwnPicks) {
            const std::size_t width = tensor.logical_shape()[-1];
            const auto raw = tensor.to_vector<std::uint32_t>();
            const std::size_t count = static_cast<std::size_t>(rows) * width;
            REQUIRE(raw.size() >= count);
            picks_[layer].assign(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(count));
        } else if (name == q::kQsaOwnScores) {
            const std::size_t width = tensor.logical_shape()[-1];
            const std::size_t count = static_cast<std::size_t>(rows) * width;
            std::vector<float> f(count);
            if (tensor.dtype() == ttnn::DataType::FLOAT32) {
                const auto raw = tensor.to_vector<float>();
                REQUIRE(raw.size() >= count);
                std::copy(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(count), f.begin());
                score_fp32_[layer] = true;
            } else {
                REQUIRE(tensor.dtype() == ttnn::DataType::BFLOAT16);
                const auto raw = tensor.to_vector<bfloat16>();
                REQUIRE(raw.size() >= count);
                for (std::size_t i = 0; i < count; ++i) {
                    f[i] = static_cast<float>(raw[i]);
                }
                score_fp32_[layer] = false;
            }
            scores_[layer] = std::move(f);
            score_widths_[layer] = static_cast<std::uint32_t>(width);
        }
    }

    const std::map<int, std::vector<std::uint32_t>>& picks() const { return picks_; }
    const std::map<int, std::vector<float>>& scores() const { return scores_; }
    const std::map<int, std::uint32_t>& score_widths() const { return score_widths_; }
    const std::map<int, bool>& score_fp32() const { return score_fp32_; }

private:
    std::map<int, std::vector<std::uint32_t>> picks_{};
    std::map<int, std::vector<float>> scores_{};
    std::map<int, std::uint32_t> score_widths_{};
    std::map<int, bool> score_fp32_{};
};

struct StepSnapshot {
    std::string label{};
    int rows = 0;
    int vocab = 0;
    std::uint32_t score_col_lo = 0;                               // floor32(kv_start) of indexer.own_scores columns
    std::vector<std::uint32_t> score_windows{};                   // [rows * 2]: (start - score_col_lo, len)
    std::vector<float> logits{};                                  // [rows, vocab]
    std::map<int, std::vector<std::uint32_t>> own_picks{};        // layer -> [rows, 512]; empty when traced
    std::map<int, std::vector<float>> own_scores{};               // layer -> [rows, W]; empty when traced
    std::map<int, std::uint32_t> score_widths{};                  // layer -> W
    std::map<int, bool> score_fp32{};                             // layer -> scores are FLOAT32
    std::vector<std::pair<int, std::vector<t::QsaBytes>>> qsa{};  // (session, [kQsaLayers] QsaBytes)
};

CompareResult verify_snapshot_self_consistency(const StepSnapshot& snap, int layer, std::string_view label) {
    const auto pit = snap.own_picks.find(layer);
    const auto sit = snap.own_scores.find(layer);
    const auto wit = snap.score_widths.find(layer);
    if (pit == snap.own_picks.end() || sit == snap.own_scores.end() || wit == snap.score_widths.end()) {
        return fail_cmp(std::string(label) + ": missing own_picks or own_scores for self-consistency check");
    }
    const std::vector<std::uint32_t>& abs_picks = pit->second;
    const std::uint32_t W = wit->second;
    std::vector<std::uint32_t> rel_picks(abs_picks.size());
    for (std::size_t i = 0; i < abs_picks.size(); ++i) {
        if (abs_picks[i] == t::kTopkSkipRow) {
            rel_picks[i] = t::kTopkSkipRow;
        } else {
            if (abs_picks[i] < snap.score_col_lo) {
                std::ostringstream os;
                os << label << ": pick " << abs_picks[i] << " < score_col_lo " << snap.score_col_lo;
                return fail_cmp(os.str());
            }
            rel_picks[i] = abs_picks[i] - snap.score_col_lo;
        }
    }
    const bool fp32_scores = snap.score_fp32.contains(layer) && snap.score_fp32.at(layer);
    const t::TopkOrder want_order = fp32_scores ? t::TopkOrder::DescendingScore : t::TopkOrder::FusedBf16;
    const t::TopkCheckResult tr = t::verify_topk_exact_set(
        sit->second,
        snap.score_windows,
        static_cast<std::uint32_t>(snap.rows),
        W,
        rel_picks,
        t::kTopkK,
        !fp32_scores,
        want_order);
    if (!tr.ok) {
        return fail_cmp(std::string(label) + ": top-512 self-consistency failed: " + tr.error);
    }
    return {.ok = true, .error = {}};
}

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
    double worst_max_abs = 0.0;
    double worst_cos = 1.0;
    std::size_t argmax_mismatches = 0;
    double sum_overlap = 0.0;
    std::size_t overlap_count = 0;
    double min_overlap = 1.0;
    double min_l3_overlap = 1.0;
    double min_l3_non_tie_overlap = 1.0;
    std::size_t max_diff = 0;
    std::size_t max_l3_diff = 0;
    std::size_t max_l3_non_tie_diff = 0;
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

        // Compare per-layer indexer.own_picks sets (and candidate 100% top-512 self-consistency in Reordered mode).
        REQUIRE(a.own_picks.size() == b.own_picks.size());
        for (const auto& [layer, pa] : a.own_picks) {
            const auto it = b.own_picks.find(layer);
            REQUIRE(it != b.own_picks.end());
            const std::vector<std::uint32_t>& pb = it->second;
            REQUIRE(pa.size() == static_cast<std::size_t>(a.rows) * t::kTopkK);
            REQUIRE(pb.size() == static_cast<std::size_t>(b.rows) * t::kTopkK);
            if (policy.check_self_consistency) {
                const CompareResult sr =
                    verify_snapshot_self_consistency(b, layer, a.label + " L" + std::to_string(layer));
                INFO(sr.error);
                CHECK(sr.ok);
            }
            for (int r = 0; r < a.rows; ++r) {
                const auto off = static_cast<std::size_t>(r) * t::kTopkK;
                std::optional<RefScoreWindow> l3_ref;
                if (layer == 3 && a.own_scores.contains(3) && a.score_widths.contains(3)) {
                    const std::uint32_t W = a.score_widths.at(3);
                    const std::size_t soff = static_cast<std::size_t>(r) * W;
                    l3_ref = RefScoreWindow{
                        .scores = std::span<const float>(a.own_scores.at(3)).subspan(soff, W),
                        .score_col_lo = a.score_col_lo,
                        .win_start_rel = a.score_windows[2U * static_cast<std::size_t>(r)],
                        .win_len = a.score_windows[(2U * static_cast<std::size_t>(r)) + 1U]};
                }
                const PickCompareResult pr = compare_pick_set_policy(
                    std::span<const std::uint32_t>(pa).subspan(off, t::kTopkK),
                    std::span<const std::uint32_t>(pb).subspan(off, t::kTopkK),
                    layer,
                    policy,
                    a.label + " L" + std::to_string(layer) + " row " + std::to_string(r),
                    l3_ref ? &*l3_ref : nullptr);
                sum_overlap += pr.overlap;
                ++overlap_count;
                min_overlap = std::min(min_overlap, pr.overlap);
                max_diff = std::max(max_diff, pr.diff);
                if (layer == 3) {
                    min_l3_overlap = std::min(min_l3_overlap, pr.overlap);
                    max_l3_diff = std::max(max_l3_diff, pr.diff);
                    min_l3_non_tie_overlap = std::min(min_l3_non_tie_overlap, pr.non_tie_overlap);
                    max_l3_non_tie_diff = std::max(max_l3_non_tie_diff, pr.non_tie_diff);
                }
                INFO(pr.error);
                CHECK(pr.ok);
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
    if (policy.mode == CompareMode::Reordered && overlap_count > 0) {
        const double mean_overlap = sum_overlap / static_cast<double>(overlap_count);
        INFO(
            "pick overlap summary: mean=" << mean_overlap << " min=" << min_overlap << " max_diff=" << max_diff
                                          << " L3_non_tie_min=" << min_l3_non_tie_overlap
                                          << " L3_non_tie_max_diff=" << max_l3_non_tie_diff
                                          << " L3_raw_min=" << min_l3_overlap << " L3_raw_max_diff=" << max_l3_diff);
        CHECK(mean_overlap >= policy.min_mean_pick_overlap);
        std::cout << "qsa_fused pick overlap: mean=" << mean_overlap << " min=" << min_overlap
                  << " max_diff=" << max_diff << " L3_non_tie_min=" << min_l3_non_tie_overlap
                  << " L3_non_tie_max_diff=" << max_l3_non_tie_diff << " L3_raw_min=" << min_l3_overlap
                  << " L3_raw_max_diff=" << max_l3_diff << " (" << overlap_count
                  << " checks) worst_max_abs=" << worst_max_abs << " worst_cos=" << worst_cos
                  << " argmax_mismatches=" << argmax_mismatches << "\n"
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
        const auto& qsa = dynamic_cast<const q::QsaState&>(*full.recipe().session_state().qsa);
        const auto quarter = static_cast<std::uint32_t>(qsa.S() / 4);
        const int lowest_sess = *std::min_element(sess.begin(), sess.end());
        const std::uint32_t kv_start = static_cast<std::uint32_t>(lowest_sess) * quarter;
        snap.score_col_lo = (kv_start / 32U) * 32U;
        snap.score_windows.reserve(toks.size() * 2U);
        for (std::size_t r = 0; r < toks.size(); ++r) {
            const std::uint32_t base = static_cast<std::uint32_t>(sess[r]) * quarter;
            snap.score_windows.push_back(base - snap.score_col_lo);
            snap.score_windows.push_back(static_cast<std::uint32_t>((positions[r] + 1) / 4));
        }
        REQUIRE(probe.picks().size() == t::kQsaLayers.size());
        REQUIRE(probe.scores().size() == t::kQsaLayers.size());
        snap.own_picks = probe.picks();
        snap.own_scores = probe.scores();
        snap.score_widths = probe.score_widths();
        snap.score_fp32 = probe.score_fp32();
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
        .qsa_score_fp32 = false,  // unfused reference is BF16; keep both sides BF16 under TTIOM_QSA_SCORE_FP32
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
    const auto& qsa_state = dynamic_cast<const q::QsaState&>(*full.recipe().session_state().qsa);
    const std::int64_t tail_slots = qsa_state.tail_slots();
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
        // Within each mode (unfused and fused), restored Session 1 matches Session 0 bitwise on logits and QSA state
        // (K, V, pooled keys, and every active raw-key ring slot at P + 1).
        const CompareResult self = compare_logits(
            orig_logits.at(P), restored.logits, ComparePolicy::exact(), "restore_self_P" + std::to_string(P));
        INFO(self.error);
        CHECK(self.ok);
        const auto& ref_qsa = orig_qsa.at(P);
        const auto& got_qsa = restored.qsa.front().second;
        REQUIRE(ref_qsa.size() == got_qsa.size());
        constexpr std::size_t kTailRowBytes = 128U * sizeof(float);
        const std::int64_t next_pos = P + 1;
        const std::int64_t rem = next_pos % 4;
        const std::int64_t group_start = next_pos - rem;
        for (std::size_t li = 0; li < ref_qsa.size(); ++li) {
            const int layer_idx = static_cast<int>(li);
            const std::string lbl = "restore_self_qsa_P" + std::to_string(P);
            const CompareResult rk = compare_bytes_vec(ref_qsa[li].k, got_qsa[li].k, lbl, layer_idx, "k");
            INFO(rk.error);
            CHECK(rk.ok);
            const CompareResult rv = compare_bytes_vec(ref_qsa[li].v, got_qsa[li].v, lbl, layer_idx, "v");
            INFO(rv.error);
            CHECK(rv.ok);
            const CompareResult rp =
                compare_bytes_vec(ref_qsa[li].pooled, got_qsa[li].pooled, lbl, layer_idx, "pooled");
            INFO(rp.error);
            CHECK(rp.ok);
            for (std::int64_t j = 0; j < rem; ++j) {
                const auto slot = static_cast<std::size_t>((group_start + j) % tail_slots);
                const std::size_t off = slot * kTailRowBytes;
                const CompareResult rt = compare_bytes_vec(
                    std::span<const std::byte>(ref_qsa[li].tail).subspan(off, kTailRowBytes),
                    std::span<const std::byte>(got_qsa[li].tail).subspan(off, kTailRowBytes),
                    lbl + "_slot" + std::to_string(slot),
                    layer_idx,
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
        .qsa_score_fp32 = false,  // unfused reference is BF16; keep both sides BF16 under TTIOM_QSA_SCORE_FP32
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
        "qsa_fused ComparePolicy: Reordered mode checks top-512 self-consistency, overlap floors, and logit bounds") {
        const ComparePolicy fast = ComparePolicy::reordered();
        const ComparePolicy long8k = ComparePolicy::reordered_long();

        const std::vector<float> logits_a{1.0F, 2.0F, 5.0F, -1.0F};
        const std::vector<float> logits_ok{1.01F, 2.01F, 4.99F, -1.01F};
        CHECK(compare_logits(logits_a, logits_ok, fast, "reordered_ok").ok);

        // Exceeds max_abs_diff (0.25 for 2K, 1.50 for 8K).
        const std::vector<float> logits_drift{1.0F, 2.0F, 5.30F, -1.0F};
        CHECK_FALSE(compare_logits(logits_a, logits_drift, fast, "reordered_drift_2k").ok);
        CHECK(compare_logits(logits_a, logits_drift, long8k, "reordered_drift_8k_ok").ok);
        const std::vector<float> logits_drift_8k{1.0F, 2.0F, 6.60F, -1.0F};
        CHECK_FALSE(compare_logits(logits_a, logits_drift_8k, long8k, "reordered_drift_8k_fail").ok);

        // Cosine floors: 8K long accepts ~0.992 (>= 0.99) and rejects ~0.9896 (< 0.99); fast 2K keeps 0.9995.
        const std::vector<float> cos_base_8k{10.0F, 0.0F};
        const std::vector<float> cos_0992{10.0F, 1.26F};   // cos ~= 0.992155, max_abs = 1.26 <= 1.50
        const std::vector<float> cos_09896{10.0F, 1.45F};  // cos ~= 0.989650, max_abs = 1.45 <= 1.50
        CHECK(compare_logits(cos_base_8k, cos_0992, long8k, "reordered_8k_cos_0992").ok);
        CHECK_FALSE(compare_logits(cos_base_8k, cos_09896, long8k, "reordered_8k_cos_09896").ok);
        const std::vector<float> cos_base_2k{5.0F, 0.0F};
        const std::vector<float> cos_09992{5.0F, 0.20F};  // cos ~= 0.999201 < 0.9995, max_abs = 0.20 <= 0.25
        CHECK_FALSE(compare_logits(cos_base_2k, cos_09992, fast, "reordered_2k_cos_09992").ok);

        // Argmax flip fails when require_argmax_match=true, passes under Reordered ZeroMoe defaults (false).
        const ComparePolicy strict_argmax = ComparePolicy::reordered(0.05, 0.9999, true, false);
        const std::vector<float> close_a{1.0F, 2.00F, 2.02F, 0.0F};
        const std::vector<float> close_flip{1.0F, 2.02F, 2.00F, 0.0F};
        CHECK_FALSE(compare_logits(close_a, close_flip, strict_argmax, "argmax_flip").ok);
        CHECK(compare_logits(close_a, close_flip, fast, "argmax_ignored_2k").ok);
        CHECK(compare_logits(close_a, close_flip, long8k, "argmax_ignored_8k").ok);

        // State bytes ignored in Reordered mode when check_state_bytes=false.
        const t::QsaBytes sa{
            .k = {std::byte{1}}, .v = {std::byte{2}}, .pooled = {std::byte{3}}, .tail = {std::byte{4}}};
        const t::QsaBytes sb{
            .k = {std::byte{9}}, .v = {std::byte{2}}, .pooled = {std::byte{3}}, .tail = {std::byte{4}}};
        CHECK(compare_qsa_bytes({sa}, {sb}, fast, "state_reordered").ok);

        // Cross-mode pick overlap floors: 2K (L3 diff == 0, all-layer diff <= 2 / >= 99.6%), 8K (L3 >= 99.6% / <= 2
        // non-tie diffs, min >= 80.0%).
        std::vector<std::uint32_t> base_picks(t::kTopkK);
        for (std::uint32_t i = 0; i < t::kTopkK; ++i) {
            base_picks[i] = i;
        }
        auto with_swaps = [&](std::size_t n) {
            std::vector<std::uint32_t> p = base_picks;
            for (std::size_t i = 0; i < n; ++i) {
                p[i] = 1000U + static_cast<std::uint32_t>(i);
            }
            return p;
        };
        CHECK(compare_pick_set_policy(base_picks, base_picks, 3, fast, "2k_l3_0").ok);
        CHECK_FALSE(compare_pick_set_policy(base_picks, with_swaps(1), 3, fast, "2k_l3_1").ok);
        CHECK(compare_pick_set_policy(base_picks, with_swaps(2), 11, fast, "2k_l11_2").ok);
        CHECK_FALSE(compare_pick_set_policy(base_picks, with_swaps(3), 11, fast, "2k_l11_3").ok);

        CHECK(compare_pick_set_policy(base_picks, with_swaps(2), 3, long8k, "8k_l3_2").ok);
        CHECK_FALSE(compare_pick_set_policy(base_picks, with_swaps(3), 3, long8k, "8k_l3_3").ok);
        CHECK(compare_pick_set_policy(base_picks, with_swaps(102), 39, long8k, "8k_l39_102").ok);
        CHECK_FALSE(compare_pick_set_policy(base_picks, with_swaps(103), 39, long8k, "8k_l39_103").ok);

        // L3 0-ULP tie-modulo comparison: exact ties at the 512th BF16 cutoff are excluded on L3 while non-tie swaps
        // (above or below cutoff) are counted against min_l3_overlap.
        {
            constexpr std::uint32_t kTieLo = 256U;
            constexpr std::uint32_t kTieW = 544U;
            std::vector<float> tie_scores(kTieW, -std::numeric_limits<float>::infinity());
            for (std::uint32_t c = 0; c < 6U; ++c) {
                tie_scores[c] = t::round_to_bf16(0.25F * static_cast<float>(c + 1U));  // strictly below cutoff
            }
            for (std::uint32_t c = 6U; c < 12U; ++c) {
                tie_scores[c] = 2.0F;  // 6 blocks tied at exact rank-512 cutoff
            }
            for (std::uint32_t c = 12U; c < 520U; ++c) {
                tie_scores[c] = t::round_to_bf16(2.25F + (0.0625F * static_cast<float>(c - 12U)));  // strictly above
            }
            const RefScoreWindow ref_win{
                .scores = tie_scores, .score_col_lo = kTieLo, .win_start_rel = 0U, .win_len = 520U};
            std::vector<std::uint32_t> pa(t::kTopkK);
            pa[0] = kTieLo + 6U;
            pa[1] = kTieLo + 7U;
            for (std::uint32_t i = 2U; i < t::kTopkK; ++i) {
                pa[i] = kTieLo + 10U + i;  // kTieLo + 12 .. kTieLo + 519
            }
            // Swap 2 tied cutoff blocks {6, 7} -> {8, 9}: raw diff = 2, non_tie_diff = 0 -> passes 2K fast & 8K long.
            std::vector<std::uint32_t> pb_tie = pa;
            pb_tie[0] = kTieLo + 8U;
            pb_tie[1] = kTieLo + 9U;
            const PickCompareResult r_tie = compare_pick_set_policy(pa, pb_tie, 3, fast, "l3_tie0_2k", &ref_win);
            CHECK(r_tie.ok);
            CHECK(r_tie.diff == 2U);
            CHECK(r_tie.non_tie_diff == 0U);
            CHECK(compare_pick_set_policy(pa, pb_tie, 3, long8k, "l3_tie0_8k", &ref_win).ok);

            // Swap 1 strictly-above-cutoff block (12) for a cutoff block (8): non_tie_diff = 1 -> fails 2K, passes 8K.
            std::vector<std::uint32_t> pb_nt1 = pa;
            pb_nt1[2] = kTieLo + 8U;
            const PickCompareResult r_nt1_2k = compare_pick_set_policy(pa, pb_nt1, 3, fast, "l3_nt1_2k", &ref_win);
            CHECK_FALSE(r_nt1_2k.ok);
            CHECK(r_nt1_2k.non_tie_diff == 1U);
            const PickCompareResult r_nt1_8k = compare_pick_set_policy(pa, pb_nt1, 3, long8k, "l3_nt1_8k", &ref_win);
            CHECK(r_nt1_8k.ok);
            CHECK(r_nt1_8k.non_tie_diff == 1U);

            // Swap 1 cutoff block (6) for a strictly-below-cutoff block (0): non_tie_diff = 1 -> fails 2K.
            std::vector<std::uint32_t> pb_below = pa;
            pb_below[0] = kTieLo + 0U;
            const PickCompareResult r_below = compare_pick_set_policy(pa, pb_below, 3, fast, "l3_below_2k", &ref_win);
            CHECK_FALSE(r_below.ok);
            CHECK(r_below.non_tie_diff == 1U);

            // Swap 2 strictly-above-cutoff blocks (12, 13) -> non_tie_diff = 2 -> fails 2K, passes 8K (0.996 floor).
            std::vector<std::uint32_t> pb_nt2 = pa;
            pb_nt2[2] = kTieLo + 8U;
            pb_nt2[3] = kTieLo + 9U;
            CHECK_FALSE(compare_pick_set_policy(pa, pb_nt2, 3, fast, "l3_nt2_2k", &ref_win).ok);
            const PickCompareResult r_nt2_8k = compare_pick_set_policy(pa, pb_nt2, 3, long8k, "l3_nt2_8k", &ref_win);
            CHECK(r_nt2_8k.ok);
            CHECK(r_nt2_8k.non_tie_diff == 2U);

            // Swap 3 strictly-above-cutoff blocks (12, 13, 14) -> non_tie_diff = 3 -> fails both 2K and 8K.
            std::vector<std::uint32_t> pb_nt3 = pb_nt2;
            pb_nt3[4] = kTieLo + 10U;
            CHECK_FALSE(compare_pick_set_policy(pa, pb_nt3, 3, fast, "l3_nt3_2k", &ref_win).ok);
            const PickCompareResult r_nt3_8k = compare_pick_set_policy(pa, pb_nt3, 3, long8k, "l3_nt3_8k", &ref_win);
            CHECK_FALSE(r_nt3_8k.ok);
            CHECK(r_nt3_8k.non_tie_diff == 3U);
        }

        // Exact top-512 FusedBf16 self-consistency check (including non-zero score_col_lo shift).
        constexpr std::uint32_t kLo = 1024U;
        constexpr std::uint32_t kW = 544U;
        StepSnapshot snap{
            .label = "self_check",
            .rows = 1,
            .vocab = 4,
            .score_col_lo = kLo,
            .score_windows = {0U, 520U},
        };
        std::vector<float> scores(kW, -std::numeric_limits<float>::infinity());
        for (std::uint32_t c = 0; c < 520U; ++c) {
            scores[c] = std::bit_cast<float>((0x3f80U + c) << 16);
        }
        std::vector<std::uint32_t> good_picks(t::kTopkK);
        for (std::uint32_t i = 0; i < t::kTopkK; ++i) {
            good_picks[i] = kLo + 519U - i;
        }
        snap.own_scores[3] = scores;
        snap.score_widths[3] = kW;
        snap.own_picks[3] = good_picks;
        CHECK(verify_snapshot_self_consistency(snap, 3, "self_ok").ok);
        std::swap(snap.own_picks[3][0], snap.own_picks[3][1]);
        CHECK_FALSE(verify_snapshot_self_consistency(snap, 3, "self_unsorted").ok);
        std::swap(snap.own_picks[3][0], snap.own_picks[3][1]);
        snap.own_picks[3][0] = kLo;  // replace highest top-512 block with lowest-scoring block
        CHECK_FALSE(verify_snapshot_self_consistency(snap, 3, "self_bad").ok);

        // ReadOnlyProbeSink wants only indexer.own_picks and indexer.own_scores so fused 4A+4B executes without
        // internal-point fallback.
        ReadOnlyProbeSink probe;
        CHECK(probe.preserves_fused_path());
        CHECK(probe.wants(q::kQsaOwnPicks));
        CHECK(probe.wants(q::kQsaOwnScores));
        CHECK_FALSE(probe.wants("qsa.q_normed"));
        CHECK_FALSE(probe.wants("qsa.k_normed"));
        CHECK_FALSE(probe.wants("indexer.q_normed"));
    }
}

TEST_SUITE("device") {
    TEST_CASE(
        "qsa_fused: unfused vs fused Reordered across 2,048-2,055, Restore Points, Verify Windows, 2 & 4 Sessions") {
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<StepSnapshot> unfused = run_fast_suite(false);
        const std::vector<StepSnapshot> fused = run_fast_suite(true);
        compare_snapshots(unfused, fused, ComparePolicy::reordered());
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
        compare_snapshots(unfused, fused, ComparePolicy::reordered_long());
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "qsa_fused long 8K suite: " << unfused.size() << " snapshots compared Reordered in " << elapsed
                  << " s (" << t::machine_state() << ")\n"
                  << std::flush;
    }
}
