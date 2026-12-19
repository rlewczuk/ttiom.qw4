// SPDX-License-Identifier: Apache-2.0

#include "dense/sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ttiom::dense {

namespace {

std::uint64_t splitmix64(std::uint64_t x) {
    std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct Candidate {
    double val;
    std::int32_t id;
};

// Per thread, reused: a call allocates nothing once the vocabulary size was seen.
struct Scratch {
    std::vector<Candidate> cands;  // (value, id) for the shared core
    std::vector<Candidate> kept;   // the top_p prefix, sorted by id for its sum
    std::vector<float> penalized;  // a penalized row's copy
};

// The allowed ids of a mask over n ids, ascending, into `cands` with values from `logits`.
void allowed_candidates(
    std::span<const std::uint64_t> allowed, std::span<const float> logits, std::vector<Candidate>& cands) {
    cands.clear();
    const std::size_t n = logits.size();
    for (std::size_t w = 0; w < allowed.size(); ++w) {
        std::uint64_t bits = allowed[w];
        if (w == n / 64) {
            bits &= (std::uint64_t{1} << (n % 64)) - 1;  // past the logits (n % 64 is 0 only past the last word)
        }
        while (bits != 0) {
            const auto id = static_cast<std::int32_t>((w * 64) + static_cast<std::size_t>(std::countr_zero(bits)));
            cands.push_back({static_cast<double>(logits[static_cast<std::size_t>(id)]), id});
            bits &= bits - 1;
        }
    }
}

std::size_t count_allowed_ids(std::span<const std::uint64_t> allowed, std::size_t n) {
    std::size_t total = 0;
    for (std::size_t w = 0; w < allowed.size(); ++w) {
        std::uint64_t bits = allowed[w];
        if (w == n / 64) {
            bits &= (std::uint64_t{1} << (n % 64)) - 1;
        }
        total += static_cast<std::size_t>(std::popcount(bits));
    }
    return total;
}

// Shared sampling core over non-empty `cands` (raw/penalized fp32 values promoted to double, with token ids).
// Both sample_logits() and try_sample_record() call this so the top_k cut, id-order sum, top_p prefix and draw
// perform the exact same operations on the exact same numbers.
std::int32_t sample_core(
    std::vector<Candidate>& cands,
    const Sampling& s,
    std::int64_t index,
    bool ids_sorted,
    std::vector<Candidate>& kept) {
    const auto first = [](const Candidate& a, const Candidate& b) {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    if (s.temperature == 0) {
        const auto best = std::min_element(cands.begin(), cands.end(), first);
        return best->id;
    }

    const double t = s.temperature;
    for (Candidate& c : cands) {
        c.val /= t;
    }

    bool need_id_sort = !ids_sorted;
    if (s.top_k > 0 && static_cast<std::size_t>(s.top_k) < cands.size()) {
        const auto k = static_cast<std::ptrdiff_t>(s.top_k);
        std::nth_element(cands.begin(), cands.begin() + (k - 1), cands.end(), first);
        cands.resize(static_cast<std::size_t>(k));
        need_id_sort = true;
    }
    if (need_id_sort) {
        std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) { return a.id < b.id; });
    }

    double max = cands.front().val;
    for (const Candidate& c : cands) {
        max = std::max(max, c.val);
    }
    double sum = 0;  // in id order
    for (Candidate& c : cands) {
        c.val = std::exp(c.val - max);
        sum += c.val;
    }

    // cands[0, sorted) in (p desc, id asc) order, extended on demand: a full sort costs several ms a call.
    std::size_t sorted = 0;
    const auto at = [&](std::size_t j) -> const Candidate& {
        if (j >= sorted) {
            std::size_t want = std::max<std::size_t>(256, 2 * sorted);
            while (want <= j) {
                want *= 2;
            }
            want = std::min(want, cands.size());
            std::partial_sort(
                cands.begin() + static_cast<std::ptrdiff_t>(sorted),
                cands.begin() + static_cast<std::ptrdiff_t>(want),
                cands.end(),
                first);
            sorted = want;
        }
        return cands[j];
    };

    std::size_t keep = cands.size();
    if (s.top_p < 1) {
        const double target = static_cast<double>(s.top_p) * sum;
        double cum = 0;
        keep = 0;
        while (keep < cands.size() && cum < target) {
            cum += at(keep++).val;
        }
        kept.assign(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(keep));
        std::sort(kept.begin(), kept.end(), [](const Candidate& a, const Candidate& b) { return a.id < b.id; });
        sum = 0;
        for (const Candidate& c : kept) {
            sum += c.val;
        }
    }

    const double u = static_cast<double>(splitmix64(sample_key(s.seed, index)) >> 11) * 0x1p-53;
    const double target = u * sum;
    double cum = 0;
    for (std::size_t j = 0; j < keep; ++j) {
        const Candidate& c = at(j);
        cum += c.val;
        if (cum > target) {
            return c.id;
        }
    }
    return at(keep - 1).id;  // rounding left no id above the target
}

}  // namespace

std::uint64_t sample_key(std::uint64_t seed, std::int64_t index) {
    return splitmix64(seed ^ splitmix64(static_cast<std::uint64_t>(index)));
}

void check_sampling(const Sampling& s) {
    if (!(s.temperature >= 0)) {
        throw std::invalid_argument("sampling: temperature " + std::to_string(s.temperature) + " is below 0");
    }
    if (s.top_k < 0) {
        throw std::invalid_argument("sampling: top_k " + std::to_string(s.top_k) + " is below 0");
    }
    if (!(s.top_p > 0 && s.top_p <= 1)) {
        throw std::invalid_argument("sampling: top_p " + std::to_string(s.top_p) + " is outside (0, 1]");
    }
}

bool has_penalty(const Penalties& p) { return p.presence != 0 || p.frequency != 0; }

void check_penalties(const Penalties& p, std::size_t n) {
    for (const auto& [name, v] : {std::pair{"presence", p.presence}, std::pair{"frequency", p.frequency}}) {
        if (!(v >= -2 && v <= 2)) {
            throw std::invalid_argument(
                std::string("sampling: ") + name + " penalty " + std::to_string(v) + " is outside [-2, 2]");
        }
    }
    std::int64_t last = -1;
    for (const TokenCount& t : p.counts) {
        if (t.id <= last || static_cast<std::size_t>(t.id) >= n) {
            throw std::invalid_argument(
                "sampling: penalty id " + std::to_string(t.id) + " after " + std::to_string(last) +
                " is not ascending or outside " + std::to_string(n) + " ids");
        }
        if (t.count < 1) {
            throw std::invalid_argument(
                "sampling: penalty id " + std::to_string(t.id) + " has count " + std::to_string(t.count));
        }
        last = t.id;
    }
}

bool is_unconstrained_greedy(const RowSample& e) {
    return e.sampling.temperature == 0 && e.allowed.empty() && !has_penalty(e.penalties);
}

bool is_bounded_entry(const RowSample& e) {
    if (is_unconstrained_greedy(e)) {
        return false;
    }
    return e.sampling.temperature == 0 ||
           (e.sampling.top_k >= 1 && static_cast<std::size_t>(e.sampling.top_k) <= kHeadTopk);
}

HeadRecord decode_head_record(std::span<const std::uint32_t> words, std::size_t vocab) {
    const std::size_t k = std::min(kHeadTopk, vocab);
    if (words.size() < 2 + (2 * k)) {
        throw std::invalid_argument("decode_head_record: buffer too small");
    }
    HeadRecord rec;
    rec.top1_id = words[0];
    rec.non_finite = words[1];
    rec.k = k;
    for (std::size_t i = 0; i < k; ++i) {
        rec.candidates[i] = {
            .value = std::bit_cast<float>(words[2 + (2 * i)]), .id = static_cast<std::int32_t>(words[2 + (2 * i) + 1])};
    }
    return rec;
}

void unpack_bf16_tile_row(std::span<const std::uint16_t> tile_data, int row, std::size_t hidden, std::span<float> out) {
    if (row < 0 || row >= 32 || (hidden % 32) != 0 || tile_data.size() < 32 * hidden || out.size() < hidden) {
        throw std::invalid_argument("unpack_bf16_tile_row: invalid shape or row");
    }
    const std::size_t tiles_w = hidden / 32;
    const auto r = static_cast<std::size_t>(row);
    const std::size_t face_r = r / 16;
    const std::size_t in_r = r % 16;
    for (std::size_t t = 0; t < tiles_w; ++t) {
        const std::size_t base = t * 1024;
        const std::size_t f0 = base + ((face_r * 2) * 256) + (in_r * 16);
        const std::size_t f1 = base + (((face_r * 2) + 1) * 256) + (in_r * 16);
        const std::size_t col = t * 32;
        for (std::size_t c = 0; c < 16; ++c) {
            out[col + c] = std::bit_cast<float>(std::uint32_t{tile_data[f0 + c]} << 16);
            out[col + 16 + c] = std::bit_cast<float>(std::uint32_t{tile_data[f1 + c]} << 16);
        }
    }
}

void rescore_head_record_fp32(
    HeadRecord& rec, std::span<const float> x_row, std::span<const std::uint16_t> host_w_bf16, std::size_t hidden) {
    if (rec.k == 0 || rec.non_finite != 0) {
        return;
    }
    if (x_row.size() < hidden || hidden == 0) {
        throw std::invalid_argument("rescore_head_record_fp32: invalid hidden size");
    }
    if (rec.k > kHeadTopk) {
        ++rec.non_finite;
        return;
    }
    const std::size_t max_vocab = host_w_bf16.size() / hidden;
    const float* x = x_row.data();
    for (std::size_t i = 0; i < rec.k; ++i) {
        const std::int32_t raw_id = rec.candidates[i].id;
        if (raw_id < 0 || static_cast<std::size_t>(raw_id) >= max_vocab) {
            ++rec.non_finite;
            return;
        }
        const auto id = static_cast<std::size_t>(raw_id);
        const std::uint16_t* w = host_w_bf16.data() + (id * hidden);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        std::size_t j = 0;
        for (; j + 4 <= hidden; j += 4) {
            s0 += x[j] * std::bit_cast<float>(std::uint32_t{w[j]} << 16);
            s1 += x[j + 1] * std::bit_cast<float>(std::uint32_t{w[j + 1]} << 16);
            s2 += x[j + 2] * std::bit_cast<float>(std::uint32_t{w[j + 2]} << 16);
            s3 += x[j + 3] * std::bit_cast<float>(std::uint32_t{w[j + 3]} << 16);
        }
        float acc = (s0 + s1) + (s2 + s3);
        for (; j < hidden; ++j) {
            acc += x[j] * std::bit_cast<float>(std::uint32_t{w[j]} << 16);
        }
        rec.candidates[i].value = acc;
        if (!std::isfinite(acc)) {
            ++rec.non_finite;
        }
    }
    if (rec.non_finite != 0) {
        return;
    }
    std::sort(
        rec.candidates.begin(),
        rec.candidates.begin() + static_cast<std::ptrdiff_t>(rec.k),
        [](const HeadCandidate& a, const HeadCandidate& b) {
            return a.value > b.value || (a.value == b.value && a.id < b.id);
        });
    rec.top1_id = static_cast<std::uint32_t>(rec.candidates[0].id);
}

BoundedSampleResult try_sample_record(
    const HeadRecord& rec,
    std::size_t vocab,
    const Sampling& s,
    std::int64_t index,
    std::span<const std::uint64_t> allowed,
    const Penalties& penalties) {
    check_sampling(s);
    check_penalties(penalties, vocab);
    if (vocab == 0) {
        throw std::runtime_error("sampling: no logits");
    }
    const bool masked = !allowed.empty();
    if (masked && allowed.size() != (vocab + 63) / 64) {
        throw std::invalid_argument(
            "sampling: a mask of " + std::to_string(allowed.size()) + " words for " + std::to_string(vocab) +
            " logits");
    }
    if (s.temperature > 0.0f && (s.top_k == 0 || static_cast<std::size_t>(s.top_k) > kHeadTopk)) {
        return {.id = std::nullopt, .fallback = perf::HeadFallback::unbounded};
    }
    // Rule 1: non-finite count must be 0.
    if (rec.non_finite != 0) {
        return {.id = std::nullopt, .fallback = perf::HeadFallback::non_finite};
    }
    const std::size_t k = rec.k;
    if (k == 0 || k > kHeadTopk || k > vocab) {
        return {.id = std::nullopt, .fallback = perf::HeadFallback::non_finite};
    }
    for (std::size_t i = 0; i < k; ++i) {
        const std::int32_t id = rec.candidates[i].id;
        if (id < 0 || static_cast<std::size_t>(id) >= vocab || !std::isfinite(rec.candidates[i].value)) {
            return {.id = std::nullopt, .fallback = perf::HeadFallback::non_finite};
        }
    }

    const auto is_allowed = [&](std::int32_t id) -> bool {
        if (!masked) {
            return true;
        }
        const auto u = static_cast<std::size_t>(id);
        return ((allowed[u / 64] >> (u % 64)) & std::uint64_t{1}) != 0;
    };

    const float b_val = rec.candidates[k - 1].value;
    const std::int32_t b_id = rec.candidates[k - 1].id;
    std::array<float, kHeadTopk> pen_val{};
    for (std::size_t i = 0; i < k; ++i) {
        pen_val[i] = rec.candidates[i].value;
    }

    // Rule 2: apply exact fp32 penalties to listed ids in C, and upper-bound listed allowed ids outside C.
    const bool penalized = has_penalty(penalties) && !penalties.counts.empty();
    bool has_outside_pen = false;
    float outside_pen_max = -std::numeric_limits<float>::infinity();
    if (penalized) {
        std::array<std::pair<std::int32_t, std::uint8_t>, kHeadTopk> by_id{};
        for (std::size_t i = 0; i < k; ++i) {
            by_id[i] = {rec.candidates[i].id, static_cast<std::uint8_t>(i)};
        }
        std::sort(by_id.begin(), by_id.begin() + static_cast<std::ptrdiff_t>(k), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        std::size_t ci = 0;
        for (const TokenCount& t : penalties.counts) {
            while (ci < k && by_id[ci].first < t.id) {
                ++ci;
            }
            // Two statements: no fused multiply-add, matching sample_logits' fp32 rounding.
            const float f = penalties.frequency * static_cast<float>(t.count);
            const float sub = f + penalties.presence;
            if (ci < k && by_id[ci].first == t.id) {
                const std::size_t idx = by_id[ci].second;
                pen_val[idx] = rec.candidates[idx].value - sub;
                if (!std::isfinite(pen_val[idx])) {
                    return {.id = std::nullopt, .fallback = perf::HeadFallback::penalty};
                }
            } else if (is_allowed(t.id)) {
                const float bound = b_val - sub;
                if (!std::isfinite(bound)) {
                    return {.id = std::nullopt, .fallback = perf::HeadFallback::penalty};
                }
                if (!has_outside_pen || bound > outside_pen_max) {
                    outside_pen_max = bound;
                    has_outside_pen = true;
                }
            }
        }
    }

    // Rule 3: count allowed candidates in C with keys (pen_val desc, id asc) >= b and strictly > outside_pen_max.
    thread_local Scratch scratch;
    std::vector<Candidate>& cands = scratch.cands;
    cands.clear();
    const std::size_t need = (s.temperature == 0.0f) ? 1 : static_cast<std::size_t>(s.top_k);
    std::size_t qualifying = 0;
    for (std::size_t i = 0; i < k; ++i) {
        const std::int32_t id = rec.candidates[i].id;
        if (!is_allowed(id)) {
            continue;
        }
        const float pv = pen_val[i];
        cands.push_back({static_cast<double>(pv), id});
        const bool ge_b = (pv > b_val) || (pv == b_val && id <= b_id);
        const bool gt_pen = !has_outside_pen || (pv > outside_pen_max);
        if (ge_b && gt_pen) {
            ++qualifying;
        }
    }

    if (cands.empty()) {
        return {.id = std::nullopt, .fallback = perf::HeadFallback::mask};
    }
    bool accepted = (k == vocab) || (qualifying >= need);
    if (!accepted && masked) {
        if (count_allowed_ids(allowed, vocab) == cands.size()) {
            accepted = true;
        }
    }
    if (!accepted) {
        perf::HeadFallback reason = perf::HeadFallback::penalty;
        if (masked && (!penalized || cands.size() < need)) {
            reason = perf::HeadFallback::mask;
        }
        return {.id = std::nullopt, .fallback = reason};
    }

    const std::int32_t chosen = sample_core(cands, s, index, /*ids_sorted=*/false, scratch.kept);
    return {.id = chosen, .fallback = std::nullopt};
}

std::int32_t sample_logits(
    std::span<const float> raw,
    const Sampling& s,
    std::int64_t index,
    std::span<const std::uint64_t> allowed,
    const Penalties& penalties) {
    check_sampling(s);
    check_penalties(penalties, raw.size());
    if (raw.empty()) {
        throw std::runtime_error("sampling: no logits");
    }
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (!std::isfinite(raw[i])) {
            throw std::runtime_error("sampling: logit " + std::to_string(i) + " is not finite");
        }
    }
    thread_local Scratch scratch;
    std::span<const float> logits = raw;
    if (has_penalty(penalties) && !penalties.counts.empty()) {
        std::vector<float>& v = scratch.penalized;
        v.assign(raw.begin(), raw.end());
        for (const TokenCount& t : penalties.counts) {
            // Two statements: no fused multiply-add, the rule's fp32 rounding.
            const float f = penalties.frequency * static_cast<float>(t.count);
            const float sub = f + penalties.presence;
            v[static_cast<std::size_t>(t.id)] -= sub;
        }
        logits = v;
    }
    const std::size_t n = logits.size();
    const bool masked = !allowed.empty();
    if (masked && allowed.size() != (n + 63) / 64) {
        throw std::invalid_argument(
            "sampling: a mask of " + std::to_string(allowed.size()) + " words for " + std::to_string(n) + " logits");
    }

    std::vector<Candidate>& cands = scratch.cands;
    if (masked) {
        allowed_candidates(allowed, logits, cands);
        if (cands.empty()) {
            throw std::invalid_argument("sampling: the mask allows no id");
        }
    } else {
        if (s.temperature == 0) {
            std::size_t best = 0;
            for (std::size_t i = 1; i < n; ++i) {
                if (logits[i] > logits[best]) {
                    best = i;
                }
            }
            return static_cast<std::int32_t>(best);
        }
        cands.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            cands[i] = {static_cast<double>(logits[i]), static_cast<std::int32_t>(i)};
        }
    }
    return sample_core(cands, s, index, /*ids_sorted=*/true, scratch.kept);
}

SampleReads plan_sample_reads(std::span<const RowSample> entries, int rows, int /*h_row*/, bool chunk) {
    SampleReads r;
    r.device_offset = chunk ? rows - 1 : 0;
    int greedy_min = rows, greedy_max = -1;
    int bounded_min = rows, bounded_max = -1;
    int logit_min = rows, logit_max = -1;
    for (const RowSample& e : entries) {
        if (e.row < 0 || e.row >= rows) {
            throw std::invalid_argument(
                "sample: row " + std::to_string(e.row) + " is outside the step's " + std::to_string(rows) + " rows");
        }
        if (chunk && e.row != rows - 1) {
            throw std::invalid_argument(
                "sample: row " + std::to_string(e.row) + " after a chunk; only its last row " +
                std::to_string(rows - 1) + " has logits");
        }
        check_sampling(e.sampling);
        if (is_unconstrained_greedy(e)) {
            greedy_min = std::min(greedy_min, e.row);
            greedy_max = std::max(greedy_max, e.row);
        } else if (!chunk && is_bounded_entry(e)) {
            bounded_min = std::min(bounded_min, e.row);
            bounded_max = std::max(bounded_max, e.row);
        } else {
            logit_min = std::min(logit_min, e.row);
            logit_max = std::max(logit_max, e.row);
        }
    }
    if (chunk) {
        if (greedy_max >= 0) {
            r.ids_from = SampleReads::From::argmax_out;
            r.id_first = greedy_min;
            r.id_count = greedy_max - greedy_min + 1;
        }
    } else if (bounded_max >= 0) {
        const int rec_min = greedy_max >= 0 ? std::min(greedy_min, bounded_min) : bounded_min;
        const int rec_max = greedy_max >= 0 ? std::max(greedy_max, bounded_max) : bounded_max;
        r.ids_from = SampleReads::From::records;
        r.record_first = rec_min;
        r.record_count = rec_max - rec_min + 1;
    } else if (greedy_max >= 0) {
        if (greedy_min == greedy_max) {
            r.ids_from = SampleReads::From::record_word0;
            r.id_first = greedy_min;
            r.id_count = 1;
        } else {
            r.ids_from = SampleReads::From::records;
            r.record_first = greedy_min;
            r.record_count = greedy_max - greedy_min + 1;
        }
    }
    if (logit_max >= 0) {
        r.logit_first = logit_min;
        r.logit_count = logit_max - logit_min + 1;
    }
    return r;
}

void sample_rows(
    std::span<const RowSample> entries,
    std::span<const std::uint32_t> ids,
    int id_first,
    std::span<const float> logits,
    int logit_first,
    std::span<std::int32_t> out,
    std::size_t vocab) {
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const RowSample& e = entries[i];
        if (is_unconstrained_greedy(e)) {
            out[i] = static_cast<std::int32_t>(ids[static_cast<std::size_t>(e.row - id_first)]);
        } else {
            out[i] = sample_logits(
                logits.subspan(static_cast<std::size_t>(e.row - logit_first) * vocab, vocab),
                e.sampling,
                e.index,
                e.allowed,
                e.penalties);
        }
    }
}

}  // namespace ttiom::dense
