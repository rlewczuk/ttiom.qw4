// SPDX-License-Identifier: Apache-2.0

// HEAD's host sampling (HEAD spec § Sampling): sample_key against splitmix64 values computed independently, the
// exact rules on small logits, and chi-square tests of 10,000 draws per setting on synthetic multi_bin_logits() in
// `head sampling` against exact_distribution().

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "dense/sampling.hpp"

using ttiom::dense::BoundedSampleResult;
using ttiom::dense::decode_head_record;
using ttiom::dense::HeadCandidate;
using ttiom::dense::HeadRecord;
using ttiom::dense::kHeadRecordBytes;
using ttiom::dense::kHeadRecordWords;
using ttiom::dense::kHeadTopk;
using ttiom::dense::Penalties;
using ttiom::dense::plan_sample_reads;
using ttiom::dense::RowSample;
using ttiom::dense::sample_key;
using ttiom::dense::sample_logits;
using ttiom::dense::sample_rows;
using ttiom::dense::SampleReads;
using ttiom::dense::Sampling;
using ttiom::dense::TokenCount;
using ttiom::dense::try_sample_record;
using ttiom::perf::HeadFallback;

namespace {

constexpr std::size_t kVocab = 129'280;

// The lowest index among the maxima.
std::int64_t argmax(std::span<const float> row) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < row.size(); ++i) {
        if (row[i] > row[best]) {
            best = i;
        }
    }
    return static_cast<std::int64_t>(best);
}

// Equal maxima at a and b (a < b), everything else lower.
std::vector<float> tie(std::size_t n, std::size_t a, std::size_t b) {
    std::vector<float> v(n, -1.0f);
    v[a] = 2.0f;
    v[b] = 2.0f;
    return v;
}

// The exact distribution of § Sampling, from the definition: a full sort by (l desc, id asc) for top_k, the
// normalized softmax, a full sort by (p desc, id asc) for top_p, renormalized. Probabilities by id.
// With `allowed` (one flag per id), only the allowed ids take part, as if the others were −∞.
std::vector<double> exact_distribution(
    std::span<const float> logits, const Sampling& s, const std::vector<bool>& allowed = {}) {
    const std::size_t n = logits.size();
    std::vector<double> l(n);
    for (std::size_t i = 0; i < n; ++i) {
        l[i] = static_cast<double>(logits[i]) / s.temperature;
    }
    std::vector<std::size_t> ids;
    for (std::size_t i = 0; i < n; ++i) {
        if (allowed.empty() || allowed[i]) {
            ids.push_back(i);
        }
    }
    std::sort(ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) { return l[a] != l[b] ? l[a] > l[b] : a < b; });
    if (s.top_k > 0 && static_cast<std::size_t>(s.top_k) < ids.size()) {
        ids.resize(static_cast<std::size_t>(s.top_k));
    }
    const double max = l[ids.front()];
    std::vector<double> p(n, 0.0);
    double sum = 0;
    for (const std::size_t i : ids) {
        p[i] = std::exp(l[i] - max);
        sum += p[i];
    }
    for (const std::size_t i : ids) {
        p[i] /= sum;
    }
    if (s.top_p < 1.0f) {
        std::sort(
            ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) { return p[a] != p[b] ? p[a] > p[b] : a < b; });
        double cum = 0;
        std::size_t keep = 0;
        while (keep < ids.size() && cum < s.top_p) {
            cum += p[ids[keep++]];
        }
        std::vector<double> q(n, 0.0);
        for (std::size_t k = 0; k < keep; ++k) {
            q[ids[k]] = p[ids[k]] / cum;
        }
        return q;
    }
    return p;
}

// The regularized upper incomplete gamma Q(a, x) (Numerical Recipes' gammq): the series below a + 1, Lentz's
// continued fraction above. The chi-square p of a statistic x with df degrees of freedom is Q(df / 2, x / 2).
double gamma_q(double a, double x) {
    if (x <= 0) {
        return 1.0;
    }
    const double lead = (a * std::log(x)) - x - std::lgamma(a);
    if (x < a + 1) {
        double term = 1.0 / a, sum = term;
        for (int n = 1; n < 10'000 && std::abs(term) > std::abs(sum) * 1e-16; ++n) {
            term *= x / (a + n);
            sum += term;
        }
        return 1.0 - (sum * std::exp(lead));
    }
    constexpr double tiny = 1e-300;
    double b = x + 1 - a, c = 1 / tiny, d = 1 / b, h = d;
    for (int i = 1; i < 10'000; ++i) {
        const double an = -i * (i - a);
        b += 2;
        d = (an * d) + b;
        d = std::abs(d) < tiny ? tiny : d;
        c = b + (an / c);
        c = std::abs(c) < tiny ? tiny : c;
        d = 1 / d;
        const double delta = d * c;
        h *= delta;
        if (std::abs(delta - 1) < 1e-16) {
            break;
        }
    }
    return std::exp(lead) * h;
}

struct ChiSquare {
    double statistic;
    int df;
    double p;
};

// Bins of expected count >= 5 each, the rest merged into one (into the smallest bin if that one is still < 5).
ChiSquare chi_square(std::span<const std::int64_t> counts, std::span<const double> prob, std::int64_t draws) {
    std::vector<std::pair<double, double>> bins;  // (expected, observed)
    double rest_e = 0, rest_o = 0;
    for (std::size_t i = 0; i < prob.size(); ++i) {
        const double e = prob[i] * static_cast<double>(draws);
        if (e >= 5) {
            bins.emplace_back(e, static_cast<double>(counts[i]));
        } else {
            rest_e += e;
            rest_o += static_cast<double>(counts[i]);
        }
    }
    if (rest_e >= 5 || bins.empty()) {
        bins.emplace_back(rest_e, rest_o);
    } else {
        auto smallest = std::min_element(bins.begin(), bins.end());
        smallest->first += rest_e;
        smallest->second += rest_o;
    }
    double x = 0;
    for (const auto& [e, o] : bins) {
        x += (o - e) * (o - e) / e;
    }
    const int df = static_cast<int>(bins.size()) - 1;
    return {x, df, df == 0 ? 1.0 : gamma_q(df / 2.0, x / 2.0)};  // one bin: nothing to test
}

// out[i] = f(i) for i in [0, n), on min(16, hardware_concurrency) threads, each a slice.
template <class F>
std::vector<std::int32_t> parallel_ids(std::int64_t n, F f) {
    std::vector<std::int32_t> ids(static_cast<std::size_t>(n));
    const auto threads = static_cast<std::int64_t>(std::clamp(std::thread::hardware_concurrency(), 1U, 16U));
    std::vector<std::jthread> pool;
    pool.reserve(static_cast<std::size_t>(threads));
    for (std::int64_t t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            for (std::int64_t i = n * t / threads; i < n * (t + 1) / threads; ++i) {
                ids[static_cast<std::size_t>(i)] = f(i);
            }
        });
    }
    pool.clear();  // joins
    return ids;
}

// Counts by id of sample_logits at indices [0, draws), masked by `allowed` (empty: unconstrained).
std::vector<std::int64_t> draw_counts(
    std::span<const float> logits, const Sampling& s, std::int64_t draws, std::span<const std::uint64_t> allowed = {}) {
    const std::vector<std::int32_t> ids =
        parallel_ids(draws, [&](std::int64_t p) { return sample_logits(logits, s, p, allowed); });
    std::vector<std::int64_t> counts(logits.size(), 0);
    for (const std::int32_t id : ids) {
        ++counts.at(static_cast<std::size_t>(id));
    }
    return counts;
}

// The mask of SampleRow::allowed over n ids: bit i % 64 of word i / 64 for each listed id.
std::vector<std::uint64_t> mask_of(std::size_t n, std::span<const std::size_t> ids) {
    std::vector<std::uint64_t> m((n + 63) / 64, 0);
    for (const std::size_t i : ids) {
        m[i / 64] |= std::uint64_t{1} << (i % 64);
    }
    return m;
}

bool bit(std::span<const std::uint64_t> m, std::int32_t id) {
    const auto i = static_cast<std::size_t>(id);
    return ((m[i / 64] >> (i % 64)) & 1U) != 0;
}

std::vector<bool> flags(std::size_t n, std::span<const std::uint64_t> m) {
    std::vector<bool> f(n);
    for (std::size_t i = 0; i < n; ++i) {
        f[i] = bit(m, static_cast<std::int32_t>(i));
    }
    return f;
}

// Synthetic logits over the full vocabulary: normal, sd 3, seeded.
std::vector<float> synthetic_logits(std::uint32_t seed) {
    std::vector<float> v(kVocab);
    std::mt19937 gen(seed);
    std::normal_distribution<float> d(0.0f, 3.0f);
    for (float& x : v) {
        x = d(gen);
    }
    return v;
}

// Deterministic logits over kVocab with 64 spread entries carrying non-trivial softmax weights across
// T = 0.7, top_k = 40, top_p = 0.9, and an id % 3 == 0 mask (df >= 15 under every tested setting).
const std::vector<float>& multi_bin_logits() {
    static const std::vector<float> logits = [] {
        std::vector<float> v(kVocab, -50.0f);
        for (std::size_t j = 0; j < 64; ++j) {
            v[(j * 2003) + 1] = 3.0f - (0.025f * static_cast<float>(j));
        }
        return v;
    }();
    return logits;
}

void check_chi_square_logits(
    const char* what,
    const char* source,
    std::span<const float> logits,
    const Sampling& s,
    std::span<const std::uint64_t> allowed = {},
    int min_df = 2) {
    constexpr std::int64_t draws = 10'000;
    REQUIRE(logits.size() == std::size_t{kVocab});
    const std::vector<double> prob =
        exact_distribution(logits, s, allowed.empty() ? std::vector<bool>{} : flags(kVocab, allowed));
    const std::vector<std::int64_t> counts = draw_counts(logits, s, draws, allowed);
    for (std::size_t i = 0; i < prob.size(); ++i) {
        if (prob[i] == 0) {
            REQUIRE_MESSAGE(counts[i] == 0, what, ": id ", i, " drawn outside the support");
        }
    }
    const ChiSquare c = chi_square(counts, prob, draws);
    std::clog << "sampling chi-square, " << what << ", " << source << ": statistic " << c.statistic << ", df " << c.df
              << ", p " << c.p << "\n";
    CHECK_MESSAGE(c.p >= 0.01, what, ": chi-square ", c.statistic, " df ", c.df, " p ", c.p);
    if (min_df > 0) {
        CHECK(c.df >= min_df);
    }
}

// 32 rows of synthetic logits (normal, sd 3), seeded; rows 4 and 8 greedy-tied at (3, kVocab - 1) and
// (70,000, 70,001) above every other logit of their row.
std::vector<float> rows_logits() {
    std::vector<float> v(std::size_t{32} * kVocab);
    std::mt19937 gen(7);
    std::normal_distribution<float> d(0.0f, 3.0f);
    for (float& x : v) {
        x = d(gen);
    }
    for (const auto [row, a, b] : {std::array<std::size_t, 3>{4, 3, kVocab - 1}, {8, 70'000, 70'001}}) {
        v[row * kVocab + a] = 100.0f;
        v[row * kVocab + b] = 100.0f;
    }
    return v;
}

// The settings cycle of acceptance.md: greedy, T 1, (T 0.7, top_p 0.9, top_k 40), (T 0.8, top_p 0.95).
Sampling cycle_settings(int row) {
    const auto seed = std::uint64_t{1} + static_cast<std::uint64_t>(row);
    switch (row % 4) {
        case 0: return Sampling{.temperature = 0.0f, .seed = seed};
        case 1: return Sampling{.temperature = 1.0f, .seed = seed};
        case 2: return Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = seed};
        default: return Sampling{.temperature = 0.8f, .top_p = 0.95f, .seed = seed};
    }
}

// The head's host part on `logits` (32 rows at R = 32, H row 31): plan the reads, take the read spans from `logits`
// (the id span as the device argmax would give it: the lowest id among a row's maxima), sample.
std::vector<std::int32_t> sample_list(std::span<const float> logits, std::span<const RowSample> list) {
    (void)plan_sample_reads(list, 32, 31, false);
    std::vector<std::uint32_t> ids(32);
    for (int row = 0; row < 32; ++row) {
        ids[static_cast<std::size_t>(row)] =
            static_cast<std::uint32_t>(argmax(logits.subspan(static_cast<std::size_t>(row) * kVocab, kVocab)));
    }
    std::vector<std::int32_t> out(list.size());
    sample_rows(list, ids, 0, logits, 0, out, kVocab);
    return out;
}

// `logits` with each listed id lowered by frequency · count + presence, in fp32 (the § Math rule, written out here).
std::vector<float> penalized(std::span<const float> logits, const Penalties& p) {
    std::vector<float> v(logits.begin(), logits.end());
    for (const TokenCount& t : p.counts) {
        const float f = p.frequency * static_cast<float>(t.count);
        const float sub = f + p.presence;
        v[static_cast<std::size_t>(t.id)] -= sub;
    }
    return v;
}

}  // namespace

TEST_SUITE("head sampling") {
    TEST_CASE("sample_key: splitmix64 of the seed and splitmix64 of the index") {
        // Values from a Python splitmix64 (head-plan-facts.md); splitmix64(0) = 0xE220A8397B1DCDAF is the published
        // first output for seed 0.
        CHECK(sample_key(0, 0) == 0xA706DD2F4D197E6FULL);
        CHECK(sample_key(1, 0) == 0x08B4FDA8C892B50EULL);
        CHECK(sample_key(1, 1) == 0xE9FD6049D65AF21EULL);
        CHECK(sample_key(1, 9999) == 0x1D2925BE067455EFULL);
        CHECK(sample_key(42, -1) == 0x3BBA41B6BB9F1EACULL);
    }

    TEST_CASE("sample_logits: the draw's u over 100 equal logits") {
        // Equal p: id = floor(u · 100), u = (splitmix64(sample_key) >> 11) · 2^-53 from the same Python values, all
        // far from a bin edge.
        const std::vector<float> flat(100, 0.5f);
        CHECK(sample_logits(flat, Sampling{.temperature = 1.0f, .seed = 0}, 0) == 13);
        CHECK(sample_logits(flat, Sampling{.temperature = 1.0f, .seed = 1}, 0) == 26);
        CHECK(sample_logits(flat, Sampling{.temperature = 1.0f, .seed = 1}, 1) == 34);
        CHECK(sample_logits(flat, Sampling{.temperature = 1.0f, .seed = 1}, 9999) == 27);
        CHECK(sample_logits(flat, Sampling{.temperature = 2.0f, .seed = 42}, -1) == 45);
    }

    TEST_CASE("sample_logits: temperature 0 is the argmax, ties to the lower id") {
        const Sampling greedy{.temperature = 0.0f};
        CHECK(sample_logits(tie(kVocab, 3, kVocab - 1), greedy, 0) == 3);
        CHECK(sample_logits(tie(kVocab, 70'000, 70'001), greedy, 5) == 70'000);
    }

    TEST_CASE("sample_logits: the same logits, settings, seed and index repeat") {
        // Multi-bin logits, where the drawn id depends on u. A call on other logits between the two
        // leaves the sampler's scratch in another state.
        const std::vector<float>& logits = multi_bin_logits();
        const std::vector<float> other = synthetic_logits(1);
        for (const Sampling& s :
             {Sampling{.temperature = 1.0f, .seed = 1},
              Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1}}) {
            CAPTURE(s.temperature);
            std::vector<std::int32_t> ids;
            for (std::int64_t p = 0; p < 16; ++p) {
                CAPTURE(p);
                const std::int32_t first = sample_logits(logits, s, p);
                (void)sample_logits(other, s, p + 1);
                CHECK(sample_logits(logits, s, p) == first);
                ids.push_back(first);
            }
            std::sort(ids.begin(), ids.end());
            CHECK(std::unique(ids.begin(), ids.end()) - ids.begin() > 1);  // the row is not one-hot under s
        }
        // A flat distribution makes the draw depend on u alone: different seeds differ somewhere.
        const std::vector<float> flat(1000, 0.0f);
        int differ = 0;
        for (std::int64_t p = 0; p < 16; ++p) {
            differ += sample_logits(flat, Sampling{.seed = 1}, p) != sample_logits(flat, Sampling{.seed = 2}, p);
        }
        CHECK(differ > 0);
    }

    TEST_CASE("sample_logits: top_k 1 and top_p 1e-9 return the argmax") {
        const std::vector<float>& logits = multi_bin_logits();
        const auto argmax_id = static_cast<std::int32_t>(argmax(logits));
        for (std::int64_t p = 0; p < 64; ++p) {
            CAPTURE(p);
            CHECK(sample_logits(logits, Sampling{.top_k = 1, .seed = 1}, p) == argmax_id);
            CHECK(sample_logits(logits, Sampling{.top_p = 1e-9f, .seed = 1}, p) == argmax_id);
            CHECK(sample_logits(tie(kVocab, 70'000, 70'001), Sampling{.top_k = 1, .seed = 1}, p) == 70'000);
            CHECK(sample_logits(tie(kVocab, 3, kVocab - 1), Sampling{.top_p = 1e-9f, .seed = 1}, p) == 3);
        }
    }

    TEST_CASE("sample_logits: top_k 40 draws only the 40 ids first by (logit desc, id asc)") {
        // Many equal logits around the 40th place: the cut must take the lower ids among them.
        std::vector<float> logits(kVocab, 0.0f);
        for (std::size_t i = 0; i < 30; ++i) {
            logits[i * 4001] = 3.0f;  // 30 clear winners
        }
        for (std::size_t i = 0; i < 50; ++i) {
            logits[kVocab - 1 - (i * 997)] = 2.0f;  // 50 tied for the remaining 10 places
        }
        std::vector<std::size_t> ids(kVocab);
        std::iota(ids.begin(), ids.end(), std::size_t{0});
        std::sort(ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) {
            return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
        });
        std::vector<bool> allowed(kVocab, false);
        for (std::size_t k = 0; k < 40; ++k) {
            allowed[ids[k]] = true;
        }
        const Sampling s{.temperature = 0.5f, .top_k = 40, .seed = 1};
        std::vector<bool> seen(kVocab, false);
        for (std::int64_t p = 0; p < 2000; ++p) {
            const std::int32_t id = sample_logits(logits, s, p);
            REQUIRE(allowed.at(static_cast<std::size_t>(id)));
            seen[static_cast<std::size_t>(id)] = true;
        }
        // The tied ones inside the cut are drawn too (p ≈ 0.4 % each, ≈ 8.6 draws expected of 2,000).
        CHECK(std::count(seen.begin(), seen.end(), true) == 40);
    }

    TEST_CASE("sample_logits: invalid settings and a non-finite logit throw") {
        const std::vector<float> logits(16, 0.0f);
        CHECK_THROWS_AS(sample_logits(logits, Sampling{.temperature = -0.1f}, 0), std::invalid_argument);
        CHECK_THROWS_AS(sample_logits(logits, Sampling{.top_k = -1}, 0), std::invalid_argument);
        CHECK_THROWS_AS(sample_logits(logits, Sampling{.top_p = 0.0f}, 0), std::invalid_argument);
        CHECK_THROWS_AS(sample_logits(logits, Sampling{.top_p = 1.5f}, 0), std::invalid_argument);
        CHECK_THROWS_AS(
            sample_logits(logits, Sampling{.top_p = std::numeric_limits<float>::quiet_NaN()}, 0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            sample_logits(logits, Sampling{.temperature = std::numeric_limits<float>::quiet_NaN()}, 0),
            std::invalid_argument);
        CHECK_THROWS_AS(ttiom::dense::check_sampling(Sampling{.top_k = -1}), std::invalid_argument);
        std::vector<float> nan = logits;
        nan[7] = std::numeric_limits<float>::quiet_NaN();
        CHECK_THROWS_AS(sample_logits(nan, Sampling{}, 0), std::runtime_error);
        CHECK_THROWS_AS(sample_logits(nan, Sampling{.temperature = 0.0f}, 0), std::runtime_error);
        std::vector<float> inf = logits;
        inf[3] = std::numeric_limits<float>::infinity();
        CHECK_THROWS_AS(sample_logits(inf, Sampling{}, 0), std::runtime_error);
    }

    TEST_CASE("chi-square: the upper incomplete gamma against the tables") {
        CHECK(gamma_q(0.5, 3.841 / 2) == doctest::Approx(0.05).epsilon(1e-3));
        CHECK(gamma_q(5.0, 18.307 / 2) == doctest::Approx(0.05).epsilon(1e-3));
        CHECK(gamma_q(50.0, 124.342 / 2) == doctest::Approx(0.05).epsilon(2e-3));  // df 100
    }

    TEST_CASE("chi-square: temperature 0.7") {
        check_chi_square_logits(
            "temperature 0.7",
            "multi_bin_logits",
            multi_bin_logits(),
            Sampling{.temperature = 0.7f, .seed = 1},
            {},
            15);
    }

    TEST_CASE("chi-square: top_k 40") {
        check_chi_square_logits(
            "top_k 40", "multi_bin_logits", multi_bin_logits(), Sampling{.top_k = 40, .seed = 1}, {}, 15);
    }

    TEST_CASE("chi-square: top_p 0.9") {
        check_chi_square_logits(
            "top_p 0.9", "multi_bin_logits", multi_bin_logits(), Sampling{.top_p = 0.9f, .seed = 1}, {}, 15);
    }

    TEST_CASE("chi-square: temperature 0.7, top_k 40, top_p 0.9") {
        check_chi_square_logits(
            "all three",
            "multi_bin_logits",
            multi_bin_logits(),
            Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1},
            {},
            15);
    }

    TEST_CASE("sample_logits mask: empty and all-ones masks give today's ids") {
        // 3 settings × 1,000 (seed, index) pairs × 2 full-vocabulary draws, on threads. The empty mask is the
        // parameter's default, so the unmasked call is it.
        const std::vector<float> logits = synthetic_logits(11);
        const std::vector<std::uint64_t> ones(kVocab / 64, ~std::uint64_t{0});
        REQUIRE(kVocab % 64 == 0);
        for (const Sampling& base :
             {Sampling{.temperature = 0.0f},
              Sampling{.temperature = 1.0f},
              Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40}}) {
            CAPTURE(base.temperature);
            const auto setting = [&](std::int64_t i) {
                Sampling s = base;
                s.seed = 1 + static_cast<std::uint64_t>(i);
                return s;
            };
            const std::vector<std::int32_t> all = parallel_ids(
                1'000, [&](std::int64_t i) { return sample_logits(logits, setting(i), (i * 37) - 5, ones); });
            const std::vector<std::int32_t> unmasked =
                parallel_ids(1'000, [&](std::int64_t i) { return sample_logits(logits, setting(i), (i * 37) - 5); });
            CHECK(all == unmasked);
        }
    }

    TEST_CASE("sample_logits mask: a masked id is never drawn") {
        const std::vector<float> logits = synthetic_logits(12);
        std::vector<std::size_t> half;
        std::mt19937 gen(3);
        for (std::size_t i = 0; i < kVocab; ++i) {
            if ((gen() & 1U) != 0) {
                half.push_back(i);
            }
        }
        std::vector<std::size_t> word(64);
        std::iota(word.begin(), word.end(), std::size_t{64} * 1'000);
        const std::vector<std::vector<std::size_t>> sets{{77'777}, {5, kVocab - 1}, word, half};
        for (const std::vector<std::size_t>& ids : sets) {
            CAPTURE(ids.size());
            const std::vector<std::uint64_t> m = mask_of(kVocab, ids);
            const std::vector<std::int32_t> got = parallel_ids(1'000, [&](std::int64_t p) {
                return sample_logits(logits, Sampling{.temperature = 1.0f, .seed = 9}, p, m);
            });
            for (const std::int32_t id : got) {
                REQUIRE(bit(m, id));
            }
        }
        // One allowed id is the only answer at every temperature.
        const std::vector<std::uint64_t> one = mask_of(kVocab, std::vector<std::size_t>{77'777});
        for (const Sampling& s :
             {Sampling{.temperature = 0.0f},
              Sampling{.temperature = 0.3f, .seed = 2},
              Sampling{.temperature = 1.0f, .seed = 3},
              Sampling{.temperature = 4.0f, .top_p = 0.5f, .top_k = 3, .seed = 4}}) {
            CAPTURE(s.temperature);
            for (std::int64_t p = 0; p < 16; ++p) {
                CHECK(sample_logits(logits, s, p, one) == 77'777);
            }
        }
    }

    TEST_CASE("sample_logits mask: temperature 0 is the masked argmax, ties to the lower id") {
        std::vector<float> logits(kVocab, -1.0f);
        logits[10] = 9.0f;      // masked, the highest
        logits[500] = 4.0f;     // allowed, tied
        logits[90'000] = 4.0f;  // allowed, tied
        logits[600] = 3.0f;     // allowed
        const std::vector<std::uint64_t> m = mask_of(kVocab, std::vector<std::size_t>{90'000, 600, 500, 7});
        CHECK(sample_logits(logits, Sampling{.temperature = 0.0f}, 0, m) == 500);
        CHECK(sample_logits(logits, Sampling{.temperature = 0.0f}, 0) == 10);
        // Against a brute-force masked argmax over synthetic logits and a random half mask.
        const std::vector<float> synth = synthetic_logits(13);
        std::vector<std::size_t> half;
        std::mt19937 gen(4);
        for (std::size_t i = 0; i < kVocab; ++i) {
            if ((gen() & 1U) != 0) {
                half.push_back(i);
            }
        }
        const std::vector<std::uint64_t> hm = mask_of(kVocab, half);
        std::size_t want = half.front();
        for (const std::size_t i : half) {
            want = synth[i] > synth[want] ? i : want;
        }
        CHECK(sample_logits(synth, Sampling{.temperature = 0.0f}, 0, hm) == static_cast<std::int32_t>(want));
    }

    TEST_CASE("sample_logits mask: top_k is cut over the allowed ids") {
        // 10 allowed ids; the top 3 by (logit desc, id asc) are 40 (5), 30 and 90'000 (4, tied with 95'000, which
        // loses on its id); masked ids around them are higher still.
        std::vector<float> logits(kVocab, 0.0f);
        const std::vector<std::size_t> ids{3, 30, 40, 41, 300, 3'000, 50'000, 90'000, 95'000, 120'000};
        for (const auto [id, l] : std::vector<std::pair<std::size_t, float>>{
                 {40, 5.0f}, {30, 4.0f}, {90'000, 4.0f}, {95'000, 4.0f}, {3, 3.0f}, {41, 3.5f}}) {
            logits[id] = l;
        }
        for (const std::size_t masked : {std::size_t{1}, std::size_t{31}, std::size_t{89'999}}) {
            logits[masked] = 8.0f;
        }
        const std::vector<std::uint64_t> m = mask_of(kVocab, ids);
        const std::vector<std::int32_t> got = parallel_ids(1'000, [&](std::int64_t p) {
            return sample_logits(logits, Sampling{.temperature = 1.0f, .top_k = 3, .seed = 5}, p, m);
        });
        std::map<std::int32_t, int> seen;
        for (const std::int32_t id : got) {
            ++seen[id];
        }
        CHECK(seen.size() == 3);
        CHECK(seen.contains(40));
        CHECK(seen.contains(30));
        CHECK(seen.contains(90'000));
    }

    // 10,000 draws over 43,094 allowed ids each, on threads.
    TEST_CASE("chi-square mask: every third id, renormalized over the allowed ids") {
        std::vector<std::size_t> thirds;
        for (std::size_t i = 0; i < kVocab; i += 3) {
            thirds.push_back(i);
        }
        const std::vector<std::uint64_t> m = mask_of(kVocab, thirds);
        check_chi_square_logits(
            "masked, temperature 1", "multi_bin_logits", multi_bin_logits(), Sampling{.seed = 1}, m, 15);
        check_chi_square_logits(
            "masked, temperature 0.7, top_k 40",
            "multi_bin_logits",
            multi_bin_logits(),
            Sampling{.temperature = 0.7f, .top_k = 40, .seed = 1},
            m,
            15);
    }

    TEST_CASE("sample_logits mask: a mask of the wrong size or with no allowed id throws") {
        const std::vector<float> logits(100, 0.0f);  // 2 words; bits 100-127 lie past the logits
        for (const Sampling& s : {Sampling{.temperature = 0.0f}, Sampling{.seed = 1}}) {
            CAPTURE(s.temperature);
            CHECK_THROWS_AS(sample_logits(logits, s, 0, std::vector<std::uint64_t>{1}), std::invalid_argument);
            CHECK_THROWS_AS(sample_logits(logits, s, 0, std::vector<std::uint64_t>{1, 0, 0}), std::invalid_argument);
            CHECK_THROWS_AS(sample_logits(logits, s, 0, std::vector<std::uint64_t>{0, 0}), std::invalid_argument);
            CHECK_THROWS_AS(
                sample_logits(logits, s, 0, std::vector<std::uint64_t>{0, ~std::uint64_t{0} << 36}),
                std::invalid_argument);
            // Bits past the logits are ignored: id 99 is the only allowed one.
            CHECK(sample_logits(logits, s, 0, std::vector<std::uint64_t>{0, ~std::uint64_t{0} << 35}) == 99);
            std::vector<float> nan = logits;
            nan[7] = std::numeric_limits<float>::quiet_NaN();  // masked
            CHECK_THROWS_AS(sample_logits(nan, s, 0, std::vector<std::uint64_t>{1, 0}), std::runtime_error);
        }
    }

    TEST_CASE("sample_rows: each row's id equals that row sampled alone") {
        const std::vector<float> logits = rows_logits();
        std::vector<RowSample> list;
        list.reserve(32);
        for (int row = 0; row < 32; ++row) {
            list.push_back(RowSample{.row = row, .sampling = cycle_settings(row), .index = 1'000 + row});
        }
        std::vector<std::int32_t> want;
        want.reserve(list.size());
        for (const RowSample& e : list) {
            want.push_back(sample_logits(
                std::span<const float>(logits).subspan(static_cast<std::size_t>(e.row) * kVocab, kVocab),
                e.sampling,
                e.index));
        }
        CHECK(want[4] == 3);
        CHECK(want[8] == 70'000);
        CHECK(sample_list(logits, list) == want);
        std::vector<RowSample> reversed(list.rbegin(), list.rend());
        std::vector<std::int32_t> got = sample_list(logits, reversed);
        std::reverse(got.begin(), got.end());
        CHECK(got == want);
        for (const RowSample& e : list) {
            CAPTURE(e.row);
            CHECK(
                sample_list(logits, std::span(&e, 1)) ==
                std::vector<std::int32_t>{want[static_cast<std::size_t>(e.row)]});
        }
    }

    TEST_CASE("plan_sample_reads: rows and bytes") {
        const Sampling greedy{.temperature = 0.0f};
        const Sampling bounded{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1};
        const Sampling unbounded{.temperature = 0.7f, .top_p = 0.9f, .top_k = 0, .seed = 1};
        const Sampling wide_k{.temperature = 0.7f, .top_p = 0.9f, .top_k = 65, .seed = 1};
        const auto one = [](int row, Sampling s) { return std::vector<RowSample>{{row, s, 7}}; };

        // Single unconstrained greedy row (any row at R 32): word 0 of its record (4 B).
        SampleReads r = plan_sample_reads(one(31, greedy), 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::record_word0);
        CHECK(r.id_first == 31);
        CHECK(r.id_bytes() == 4);
        CHECK(r.record_count == 0);
        CHECK(r.logit_count == 0);

        r = plan_sample_reads(one(3, greedy), 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::record_word0);
        CHECK(r.id_first == 3);
        CHECK(r.id_bytes() == 4);
        CHECK(r.record_count == 0);
        CHECK(r.logit_count == 0);

        // Bounded sampled (1 <= top_k <= 64): reads its 520 B record, no logits.
        r = plan_sample_reads(one(31, bounded), 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::records);
        CHECK(r.record_first == 31);
        CHECK(r.record_count == 1);
        CHECK(r.record_bytes() == kHeadRecordBytes);
        CHECK(r.logit_count == 0);

        // Unbounded sampled (top_k == 0 or > 64): reads its logits row directly.
        r = plan_sample_reads(one(31, unbounded), 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::none);
        CHECK(r.record_count == 0);
        CHECK(r.logit_first == 31);
        CHECK(r.logit_bytes(kVocab) == 517'120);

        r = plan_sample_reads(one(12, wide_k), 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::none);
        CHECK(r.logit_first == 12);
        CHECK(r.logit_count == 1);

        // All 32 unconstrained greedy rows: coalesced record read.
        std::vector<RowSample> all;
        for (int row = 31; row >= 0; --row) {
            all.push_back({row, greedy, row});
        }
        r = plan_sample_reads(all, 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::records);
        CHECK(r.record_first == 0);
        CHECK(r.record_count == 32);
        CHECK(r.record_bytes() == 32 * kHeadRecordBytes);
        CHECK(r.logit_count == 0);

        // Mixed: greedy on 2, 9, 31; bounded on 5; unbounded on 20, 12.
        const std::vector<RowSample> mixed{
            {9, greedy, 0},
            {5, bounded, 0},
            {31, greedy, 0},
            {20, unbounded, 0},
            {2, greedy, 0},
            {12, unbounded, 0},
            {20, unbounded, 1}};
        r = plan_sample_reads(mixed, 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::records);
        CHECK(r.record_first == 2);
        CHECK(r.record_count == 30);
        CHECK(r.logit_first == 12);
        CHECK(r.logit_count == 9);
        CHECK(r.device_offset == 0);

        r = plan_sample_reads({}, 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::none);
        CHECK(r.id_bytes() == 0);
        CHECK(r.record_bytes() == 0);
        CHECK(r.logit_bytes(kVocab) == 0);

        // After a 200-row chunk, row 199 is the H row (device row 0 of the head's path): unchanged.
        r = plan_sample_reads(one(199, greedy), 200, 199, true);
        CHECK(r.ids_from == SampleReads::From::argmax_out);
        CHECK(r.id_first == 199);
        CHECK(r.id_bytes() == 4);
        r = plan_sample_reads(one(199, bounded), 200, 199, true);
        CHECK(r.logit_first == 199);
        CHECK(r.logit_bytes(kVocab) == 517'120);
        CHECK(r.logit_first - r.device_offset == 0);
    }

    TEST_CASE("plan_sample_reads: masked entries use bounded records at R 32 and logits after a chunk") {
        const Sampling greedy{.temperature = 0.0f};
        const Sampling bounded{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1};
        const Sampling unbounded{.temperature = 0.7f, .top_p = 0.9f, .top_k = 0, .seed = 1};
        const std::vector<std::uint64_t> all((kVocab + 63) / 64, ~std::uint64_t{0});
        const std::span<const std::uint64_t> m = all;

        // Constrained greedy at R 32: reads its 520 B record, no logits.
        SampleReads r = plan_sample_reads(std::vector<RowSample>{{31, greedy, 7, m}}, 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::records);
        CHECK(r.record_first == 31);
        CHECK(r.record_count == 1);
        CHECK(r.logit_count == 0);

        // Constrained greedy on 5 beside unconstrained greedy on 31: coalesced record read [5, 31].
        r = plan_sample_reads(std::vector<RowSample>{{5, greedy, 7, m}, {31, greedy, 7}}, 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::records);
        CHECK(r.record_first == 5);
        CHECK(r.record_count == 27);
        CHECK(r.logit_count == 0);

        // Rows 2, 9, 20, 30: greedy, masked greedy, bounded drawn, unbounded masked drawn.
        r = plan_sample_reads(
            std::vector<RowSample>{{2, greedy, 0}, {9, greedy, 0, m}, {20, bounded, 0}, {30, unbounded, 0, m}},
            32,
            31,
            false);
        CHECK(r.ids_from == SampleReads::From::records);
        CHECK(r.record_first == 2);
        CHECK(r.record_count == 19);
        CHECK(r.logit_first == 30);
        CHECK(r.logit_count == 1);

        // After a 100-row chunk: constrained greedy on its last row still reads logits.
        r = plan_sample_reads(std::vector<RowSample>{{99, greedy, 0, m}}, 100, 99, true);
        CHECK(r.ids_from == SampleReads::From::none);
        CHECK(r.logit_first == 99);
        CHECK(r.logit_count == 1);
        CHECK(r.device_offset == 99);
    }

    TEST_CASE("sample_rows: masked entries equal sample_logits with their mask") {
        const std::vector<float> logits = rows_logits();
        const auto row_of = [&logits](int row) {
            return std::span<const float>(logits).subspan(static_cast<std::size_t>(row) * kVocab, kVocab);
        };
        // Per row: every id but the row's unmasked argmax (constrained greedy and drawn alike).
        std::vector<std::vector<std::uint64_t>> masks(32);
        for (int row = 0; row < 32; ++row) {
            masks[static_cast<std::size_t>(row)].assign((kVocab + 63) / 64, ~std::uint64_t{0});
            const auto a = static_cast<std::size_t>(argmax(row_of(row)));
            masks[static_cast<std::size_t>(row)][a / 64] &= ~(std::uint64_t{1} << (a % 64));
        }
        std::vector<RowSample> list;
        list.reserve(32);
        for (int row = 0; row < 32; ++row) {
            // By row % 4: unconstrained greedy, unconstrained drawn, constrained greedy, constrained drawn.
            const bool masked = row % 4 >= 2;
            const auto seed = std::uint64_t{1} + static_cast<std::uint64_t>(row);
            const Sampling s = row % 2 == 0 ? Sampling{.temperature = 0.0f, .seed = seed}
                                            : Sampling{.temperature = 0.8f, .top_p = 0.95f, .seed = seed};
            list.push_back(RowSample{
                .row = row,
                .sampling = s,
                .index = 1'000 + row,
                .allowed = masked ? std::span<const std::uint64_t>(masks[static_cast<std::size_t>(row)])
                                  : std::span<const std::uint64_t>{}});
        }
        std::vector<std::int32_t> want;
        want.reserve(list.size());
        for (const RowSample& e : list) {
            want.push_back(sample_logits(row_of(e.row), e.sampling, e.index, e.allowed));
        }
        for (const int row : {2, 6, 10}) {  // constrained greedy: the masked argmax, not the row's argmax
            CAPTURE(row);
            CHECK(want[static_cast<std::size_t>(row)] != argmax(row_of(row)));
        }
        CHECK(want[0] == argmax(row_of(0)));
        CHECK(want[4] == 3);  // unconstrained greedy tie to the lower id, as before
        CHECK(sample_list(logits, list) == want);
        for (const RowSample& e : list) {
            CAPTURE(e.row);
            CHECK(
                sample_list(logits, std::span(&e, 1)) ==
                std::vector<std::int32_t>{want[static_cast<std::size_t>(e.row)]});
        }
    }

    TEST_CASE("plan_sample_reads: invalid lists throw before any read") {
        const Sampling greedy{.temperature = 0.0f};
        const auto plan = [](const std::vector<RowSample>& list, int rows, bool chunk) {
            (void)plan_sample_reads(list, rows, rows - 1, chunk);
        };
        CHECK_THROWS_AS(plan({{0, greedy, 0}, {-1, greedy, 0}}, 32, false), std::invalid_argument);
        CHECK_THROWS_AS(plan({{32, greedy, 0}}, 32, false), std::invalid_argument);
        CHECK_THROWS_AS(plan({{5, greedy, 0}}, 5, false), std::invalid_argument);  // a 5-row step's rows are 0-4
        CHECK_THROWS_AS(plan({{198, greedy, 0}}, 200, true), std::invalid_argument);
        CHECK_THROWS_AS(plan({{0, greedy, 0}}, 200, true), std::invalid_argument);
        CHECK_THROWS_AS(plan({{3, Sampling{.temperature = -1.0f}, 0}}, 32, false), std::invalid_argument);
        CHECK_THROWS_AS(plan({{3, greedy, 0}, {4, Sampling{.top_p = 0.0f}, 0}}, 32, false), std::invalid_argument);
        CHECK_THROWS_AS(plan({{3, Sampling{.top_k = -1}, 0}}, 32, false), std::invalid_argument);
        CHECK_NOTHROW(plan({{0, greedy, 0}, {31, greedy, 0}}, 32, false));
        CHECK_NOTHROW(plan({{199, greedy, 0}}, 200, true));
    }

    TEST_CASE("sample_logits penalties: 200 random cases equal the unpenalized sampler on a penalized copy") {
        constexpr std::size_t n = 1'000;
        std::mt19937 gen(21);
        std::normal_distribution<float> logit(0.0f, 3.0f);
        std::uniform_real_distribution<float> pen(-2.0f, 2.0f);
        std::uniform_int_distribution<int> count(1, 6);
        std::bernoulli_distribution pick(0.05);
        for (int c = 0; c < 200; ++c) {
            CAPTURE(c);
            std::vector<float> logits(n);
            for (float& x : logits) {
                x = logit(gen);
            }
            std::vector<TokenCount> counts;
            for (std::size_t i = 0; i < n; ++i) {
                if (pick(gen)) {
                    counts.push_back({static_cast<std::int32_t>(i), count(gen)});
                }
            }
            const Penalties p{.presence = pen(gen), .frequency = pen(gen), .counts = counts};
            const bool masked = c % 2 == 1;
            std::vector<std::uint64_t> m((n + 63) / 64, ~std::uint64_t{0});
            if (masked) {
                for (std::size_t i = 0; i < n; i += 3) {
                    m[i / 64] &= ~(std::uint64_t{1} << (i % 64));
                }
            }
            const std::span<const std::uint64_t> allowed =
                masked ? std::span<const std::uint64_t>(m) : std::span<const std::uint64_t>{};
            const Sampling s =
                c % 4 < 2
                    ? Sampling{.temperature = 0.0f}
                    : Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = static_cast<std::uint64_t>(c)};
            const std::vector<float> ref = penalized(logits, p);
            CHECK(sample_logits(logits, s, c, allowed, p) == sample_logits(ref, s, c, allowed));
        }
    }

    TEST_CASE("sample_logits penalties: hand-checked cases") {
        const Sampling greedy{.temperature = 0.0f};
        // Frequency 2, count 3 lowers id 5 by exactly 6: 10 → 4, below id 7's 5.
        std::vector<float> logits(16, 0.0f);
        logits[5] = 10.0f;
        logits[7] = 5.0f;
        const std::vector<TokenCount> five{{5, 3}};
        CHECK(sample_logits(logits, greedy, 0) == 5);
        CHECK(sample_logits(logits, greedy, 0, {}, Penalties{.frequency = 2.0f, .counts = five}) == 7);
        logits[7] = 3.99f;
        CHECK(sample_logits(logits, greedy, 0, {}, Penalties{.frequency = 2.0f, .counts = five}) == 5);
        // A negative presence raises a listed id to the argmax: id 2 at 9.0 + 1.5 over id 5's 10.
        logits[2] = 9.0f;
        const std::vector<TokenCount> two{{2, 1}};
        CHECK(sample_logits(logits, greedy, 0, {}, Penalties{.presence = -1.5f, .counts = two}) == 2);
        // A tie after the penalty goes to the lower id: id 5 at 10 − 1 = 9 ties id 2's 9.
        CHECK(sample_logits(logits, greedy, 0, {}, Penalties{.presence = 1.0f, .counts = five}) == 2);
        logits[12] = 10.0f;  // 12 at 10 − 1 = 9 ties 2 and 5's 9 (5 lowered too): the lowest, 2
        const std::vector<TokenCount> both{{5, 1}, {12, 1}};
        CHECK(sample_logits(logits, greedy, 0, {}, Penalties{.presence = 1.0f, .counts = both}) == 2);
        logits[12] = 0.0f;
        // A masked id stays undrawable whatever its penalty: id 7 at 9.5 + 4, the argmax unless masked.
        logits[7] = 9.5f;
        std::vector<std::uint64_t> m{~std::uint64_t{0}};
        m[0] &= ~(std::uint64_t{1} << 7);
        const std::vector<TokenCount> seven{{7, 1}};
        CHECK(
            sample_logits(logits, greedy, 0, {}, Penalties{.presence = -2.0f, .frequency = -2.0f, .counts = seven}) ==
            7);
        CHECK(
            sample_logits(logits, greedy, 0, m, Penalties{.presence = -2.0f, .frequency = -2.0f, .counts = seven}) ==
            5);
        for (std::int64_t pos = 0; pos < 64; ++pos) {
            CHECK(
                sample_logits(
                    logits,
                    Sampling{.temperature = 4.0f, .seed = 3},
                    pos,
                    m,
                    Penalties{.presence = -2.0f, .frequency = -2.0f, .counts = seven}) != 7);
        }
        // A penalty with empty counts, and both penalties 0 with counts: the unpenalized id.
        const std::vector<float> wide = synthetic_logits(31);
        const std::vector<TokenCount> top{{static_cast<std::int32_t>(argmax(wide)), 50}};
        for (const Sampling& s : {greedy, Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 2}}) {
            CAPTURE(s.temperature);
            for (std::int64_t pos = 0; pos < 8; ++pos) {
                const std::int32_t want = sample_logits(wide, s, pos);
                CHECK(sample_logits(wide, s, pos, {}, Penalties{.presence = 2.0f, .frequency = 2.0f}) == want);
                CHECK(sample_logits(wide, s, pos, {}, Penalties{.counts = top}) == want);
            }
        }
    }

    TEST_CASE("sample_logits penalties: invalid lists and values throw") {
        const std::vector<float> logits(100, 0.0f);
        const Sampling greedy{.temperature = 0.0f};
        const auto run = [&](const std::vector<TokenCount>& counts, float presence, float frequency) {
            (void)sample_logits(
                logits, greedy, 0, {}, Penalties{.presence = presence, .frequency = frequency, .counts = counts});
        };
        CHECK_THROWS_AS(run({{5, 1}, {3, 1}}, 1.0f, 0.0f), std::invalid_argument);  // unsorted
        CHECK_THROWS_AS(run({{5, 1}, {5, 2}}, 1.0f, 0.0f), std::invalid_argument);  // duplicate
        CHECK_THROWS_AS(run({{100, 1}}, 1.0f, 0.0f), std::invalid_argument);        // past the logits
        CHECK_THROWS_AS(run({{-1, 1}}, 1.0f, 0.0f), std::invalid_argument);         // negative id
        CHECK_THROWS_AS(run({{5, 0}}, 1.0f, 0.0f), std::invalid_argument);          // count < 1
        CHECK_THROWS_AS(run({{5, 1}}, 2.0001f, 0.0f), std::invalid_argument);
        CHECK_THROWS_AS(run({{5, 1}}, 0.0f, -2.0001f), std::invalid_argument);
        CHECK_THROWS_AS(run({}, std::numeric_limits<float>::quiet_NaN(), 0.0f), std::invalid_argument);
        CHECK_NOTHROW(run({{0, 1}, {99, 7}}, -2.0f, 2.0f));
    }

    TEST_CASE("plan_sample_reads penalties: penalized greedy uses bounded records at R 32") {
        const Sampling greedy{.temperature = 0.0f};
        const std::vector<TokenCount> counts{{3, 1}};
        const Penalties p{.frequency = 1.0f, .counts = counts};
        // Unmasked greedy with a penalty at R 32: reads its record.
        SampleReads r = plan_sample_reads(std::vector<RowSample>{{31, greedy, 7, {}, p}}, 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::records);
        CHECK(r.record_first == 31);
        CHECK(r.record_count == 1);
        CHECK(r.logit_count == 0);
        // Beside unpenalized greedy rows on 5 and 31: coalesced record read [5, 31].
        r = plan_sample_reads(
            std::vector<RowSample>{{5, greedy, 0}, {20, greedy, 0, {}, p}, {31, greedy, 0}}, 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::records);
        CHECK(r.record_first == 5);
        CHECK(r.record_count == 27);
        CHECK(r.logit_count == 0);
        // Both penalties 0 with counts: planned as unconstrained greedy (word 0 only).
        r = plan_sample_reads(std::vector<RowSample>{{31, greedy, 7, {}, Penalties{.counts = counts}}}, 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::record_word0);
        CHECK(r.id_first == 31);
        CHECK(r.id_count == 1);
        CHECK(r.logit_count == 0);
    }

    TEST_CASE("sample_rows penalties: each penalized row equals sample_logits with its penalties") {
        const std::vector<float> logits = rows_logits();
        const auto row_of = [&logits](int row) {
            return std::span<const float>(logits).subspan(static_cast<std::size_t>(row) * kVocab, kVocab);
        };
        std::vector<std::vector<TokenCount>> counts(32);
        std::vector<RowSample> list;
        for (int row = 0; row < 32; ++row) {
            counts[static_cast<std::size_t>(row)] = {{static_cast<std::int32_t>(argmax(row_of(row))), 8}};
            const bool penal = row % 3 != 0;
            list.push_back(RowSample{
                .row = row,
                .sampling = cycle_settings(row),
                .index = 500 + row,
                .penalties =
                    penal
                        ? Penalties{.presence = 0.5f, .frequency = 2.0f, .counts = counts[static_cast<std::size_t>(row)]}
                        : Penalties{}});
        }
        std::vector<std::int32_t> want;
        for (const RowSample& e : list) {
            want.push_back(sample_logits(row_of(e.row), e.sampling, e.index, e.allowed, e.penalties));
        }
        for (const int row : {4, 8, 16}) {  // greedy, penalized: no longer the row's argmax
            CAPTURE(row);
            CHECK(want[static_cast<std::size_t>(row)] != argmax(row_of(row)));
        }
        CHECK(sample_list(logits, list) == want);
    }

    TEST_CASE("try_sample_record: planted rejection cases and decode_head_record") {
        constexpr std::size_t kV = 200;
        const auto build_record = [](std::span<const float> row) {
            std::vector<std::uint32_t> words(kHeadRecordWords, 0);
            std::uint32_t nf = 0;
            std::vector<std::pair<float, std::int32_t>> items;
            items.reserve(row.size());
            for (std::size_t i = 0; i < row.size(); ++i) {
                if (!std::isfinite(row[i])) {
                    ++nf;
                } else {
                    items.emplace_back(row[i], static_cast<std::int32_t>(i));
                }
            }
            const auto cmp = [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            };
            std::sort(items.begin(), items.end(), cmp);
            const std::size_t k = std::min(kHeadTopk, items.size());
            words[0] = k > 0 ? static_cast<std::uint32_t>(items[0].second) : 0;
            words[1] = nf;
            for (std::size_t i = 0; i < k; ++i) {
                words[2 + (2 * i)] = std::bit_cast<std::uint32_t>(items[i].first);
                words[2 + (2 * i) + 1] = static_cast<std::uint32_t>(items[i].second);
            }
            return decode_head_record(words, row.size());
        };

        // 1. Mask with no allowed candidate in C (while an outside id is allowed): must reject with mask.
        {
            std::vector<float> row(kV, 0.0f);
            for (std::size_t i = 0; i < kHeadTopk; ++i) {
                row[i] = 10.0f - static_cast<float>(i) * 0.05f;
            }
            row[150] = -1.0f;  // outside C
            std::vector<std::uint64_t> mask((kV + 63) / 64, 0);
            mask[150 / 64] |= std::uint64_t{1} << (150 % 64);
            const HeadRecord rec = build_record(row);
            const BoundedSampleResult r = try_sample_record(rec, kV, {.temperature = 0.0f}, 0, mask);
            CHECK_FALSE(r.id.has_value());
            CHECK(r.fallback == HeadFallback::mask);
            CHECK(sample_logits(row, {.temperature = 0.0f}, 0, mask) == 150);
        }

        // 2. Mask allowing only 1 id, which IS inside C: must accept (every allowed id of vocab is a candidate).
        {
            std::vector<float> row(kV, 0.0f);
            for (std::size_t i = 0; i < kHeadTopk; ++i) {
                row[i] = 10.0f - static_cast<float>(i) * 0.05f;
            }
            std::vector<std::uint64_t> mask((kV + 63) / 64, 0);
            mask[63 / 64] |= std::uint64_t{1} << (63 % 64);
            const HeadRecord rec = build_record(row);
            const BoundedSampleResult r = try_sample_record(rec, kV, {.temperature = 0.7f, .top_k = 20}, 3, mask);
            REQUIRE(r.id.has_value());
            CHECK(*r.id == 63);
            CHECK(*r.id == sample_logits(row, {.temperature = 0.7f, .top_k = 20}, 3, mask));
        }

        // 3. Negative penalty lifting an outside id above top-1: must reject with penalty.
        {
            std::vector<float> row(kV, 5.0f);
            for (std::size_t i = 0; i < kHeadTopk; ++i) {
                row[i] = 6.0f - static_cast<float>(i) * 0.01f;  // b = (5.37, 63)
            }
            row[180] = 5.36f;  // outside C, boosted by -(-2.0) = +2.0 -> 7.36 > 6.0!
            const std::vector<TokenCount> counts{{180, 1}};
            const Penalties p{.presence = -2.0f, .counts = counts};
            const HeadRecord rec = build_record(row);
            const BoundedSampleResult r = try_sample_record(rec, kV, {.temperature = 0.0f}, 0, {}, p);
            CHECK_FALSE(r.id.has_value());
            CHECK(r.fallback == HeadFallback::penalty);
            CHECK(sample_logits(row, {.temperature = 0.0f}, 0, {}, p) == 180);
        }

        // 4. Tie at b: candidate with id > b.id penalized down to b.value while outside id in (b.id, id) has raw ==
        // b.value -> must reject.
        {
            std::vector<float> row(kV, 1.0f);
            // Put b at id 10 with value 5.0, outside id 20 with value 5.0, and top-63 at ids 100..162 with value 6.0.
            row[10] = 5.0f;
            row[20] = 5.0f;
            std::vector<TokenCount> counts;
            for (std::size_t i = 100; i < 163; ++i) {
                row[i] = 6.0f;
                counts.push_back({static_cast<std::int32_t>(i), 1});
            }
            // Also mask out id 10 so only ids 100..162 (penalized from 6.0 -> 5.0) are allowed in C; outside id 20 is
            // allowed and has (5.0, 20) which beats (5.0, 100)!
            std::vector<std::uint64_t> mask((kV + 63) / 64, ~std::uint64_t{0});
            mask[10 / 64] &= ~(std::uint64_t{1} << (10 % 64));
            const Penalties p{.presence = 1.0f, .counts = counts};
            const HeadRecord rec = build_record(row);
            CHECK(rec.candidates[kHeadTopk - 1].value == 5.0f);
            CHECK(rec.candidates[kHeadTopk - 1].id == 10);
            const BoundedSampleResult r = try_sample_record(rec, kV, {.temperature = 0.0f}, 0, mask, p);
            CHECK_FALSE(r.id.has_value());
            CHECK(r.fallback == HeadFallback::penalty);
            CHECK(sample_logits(row, {.temperature = 0.0f}, 0, mask, p) == 20);
        }

        // 5. Non-finite count > 0: must reject with non_finite.
        {
            std::vector<float> row(kV, 1.0f);
            row[199] = std::numeric_limits<float>::quiet_NaN();
            const HeadRecord rec = build_record(row);
            CHECK(rec.non_finite == 1);
            const BoundedSampleResult r = try_sample_record(rec, kV, {.temperature = 0.0f}, 0);
            CHECK_FALSE(r.id.has_value());
            CHECK(r.fallback == HeadFallback::non_finite);
            CHECK_THROWS_AS(sample_logits(row, {.temperature = 0.0f}, 0), std::runtime_error);
        }
    }

    TEST_CASE("try_sample_record: 10,000 random 248,320-logit rows with ties/near-ties match sample_logits") {
        constexpr std::size_t kFullVocab = 248'320;
        constexpr std::size_t kMaskWords = (kFullVocab + 63) / 64;
        constexpr int kNumRows = 10'000;

        // Fast deterministic PRNG (splitmix64).
        std::uint64_t state = 0x123456789ABCDEF0ULL;
        const auto next_u64 = [&]() {
            std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };

        // Precompute a small pool of base logit rows (realistic peaked + noisy background) and mutate each of the
        // 10,000 rows with freshly planted top peaks, exact ties, and 1-ULP near-ties.
        std::vector<float> base(kFullVocab);
        for (std::size_t i = 0; i < kFullVocab; ++i) {
            const float u = static_cast<float>(next_u64() & 0xFFFFFFULL) * (1.0f / 16777216.0f);
            base[i] = -6.0f + 10.0f * u;  // [-6, +4)
        }
        std::vector<float> row(kFullVocab);

        // Precompute masks: none, 1 id, 50 ids, 90% of ids.
        std::vector<std::uint64_t> mask_90(kMaskWords, 0);
        for (std::size_t i = 0; i < kFullVocab; ++i) {
            if ((next_u64() % 10) != 0) {
                mask_90[i / 64] |= std::uint64_t{1} << (i % 64);
            }
        }
        std::vector<std::uint64_t> mask_1(kMaskWords, 0);
        std::vector<std::uint64_t> mask_50(kMaskWords, 0);

        constexpr std::array<float, 2> kTemps{0.0f, 0.7f};
        constexpr std::array<std::int32_t, 3> kTopKs{1, 20, 64};
        constexpr std::array<float, 3> kTopPs{1.0f, 0.95f, 0.8f};
        constexpr std::array<float, 6> kPenVals{0.0f, -2.0f, -0.5f, 0.5f, 1.5f, 2.0f};

        // Single-pass top-64 extractor matching head_topk's (val desc, id asc) order.
        const auto extract_record = [&](std::span<const float> logits) {
            std::array<HeadCandidate, kHeadTopk> top{};
            const auto better = [](const HeadCandidate& a, const HeadCandidate& b) {
                return a.value > b.value || (a.value == b.value && a.id < b.id);
            };
            for (std::size_t i = 0; i < kHeadTopk; ++i) {
                top[i] = {logits[i], static_cast<std::int32_t>(i)};
            }
            std::sort(top.begin(), top.end(), better);
            for (std::size_t i = kHeadTopk; i < logits.size(); ++i) {
                const float v = logits[i];
                const HeadCandidate& worst = top[kHeadTopk - 1];
                if (v > worst.value) {  // i > worst.id always since we scan ascending
                    std::size_t pos = kHeadTopk - 1;
                    while (pos > 0 && v > top[pos - 1].value) {
                        top[pos] = top[pos - 1];
                        --pos;
                    }
                    top[pos] = {v, static_cast<std::int32_t>(i)};
                }
            }
            HeadRecord rec;
            rec.top1_id = static_cast<std::uint32_t>(top[0].id);
            rec.non_finite = 0;
            rec.k = kHeadTopk;
            rec.candidates = top;
            return rec;
        };

        std::size_t accepted_count = 0;
        std::size_t rejected_count = 0;
        std::vector<TokenCount> counts;
        counts.reserve(16);

        for (int r = 0; r < kNumRows; ++r) {
            row.assign(base.begin(), base.end());
            // Plant 80 high values with exact ties and 1-ULP near-ties.
            std::array<std::int32_t, 80> planted{};
            const float peak = 8.0f + static_cast<float>(r % 7);
            for (int j = 0; j < 80; ++j) {
                const auto id = static_cast<std::int32_t>(next_u64() % kFullVocab);
                planted[static_cast<std::size_t>(j)] = id;
                float val = peak - static_cast<float>(j / 3) * 0.125f;
                if (j % 3 == 1) {
                    val = std::nextafter(val, -std::numeric_limits<float>::infinity());  // near-tie
                }
                // j % 3 == 2 keeps exact tie with j - 2!
                row[static_cast<std::size_t>(id)] = val;
            }

            const HeadRecord rec = extract_record(row);

            const float temp = kTemps[static_cast<std::size_t>(r) % kTemps.size()];
            const std::int32_t top_k = kTopKs[(static_cast<std::size_t>(r) / 2) % kTopKs.size()];
            const float top_p = kTopPs[(static_cast<std::size_t>(r) / 6) % kTopPs.size()];
            const Sampling samp{
                .temperature = temp,
                .top_p = top_p,
                .top_k = temp == 0.0f ? 0 : top_k,
                .seed = static_cast<std::uint64_t>(r + 1)};

            const int mask_kind = (r / 18) % 4;  // 0: none, 1: 1 id, 2: 50 ids, 3: 90%
            std::span<const std::uint64_t> mask{};
            if (mask_kind == 1) {
                std::fill(mask_1.begin(), mask_1.end(), 0);
                const std::int32_t pick = (r % 2 == 0) ? rec.candidates[static_cast<std::size_t>(r) % kHeadTopk].id
                                                       : static_cast<std::int32_t>(next_u64() % kFullVocab);
                mask_1[static_cast<std::size_t>(pick) / 64] |= std::uint64_t{1}
                                                               << (static_cast<std::size_t>(pick) % 64);
                mask = mask_1;
            } else if (mask_kind == 2) {
                std::fill(mask_50.begin(), mask_50.end(), 0);
                for (int j = 0; j < 50; ++j) {
                    const std::int32_t pick = (j < 35) ? rec.candidates[static_cast<std::size_t>(j)].id
                                                       : static_cast<std::int32_t>(next_u64() % kFullVocab);
                    mask_50[static_cast<std::size_t>(pick) / 64] |= std::uint64_t{1}
                                                                    << (static_cast<std::size_t>(pick) % 64);
                }
                mask = mask_50;
            } else if (mask_kind == 3) {
                mask = mask_90;
            }

            const float pres = kPenVals[(static_cast<std::size_t>(r) / 72) % kPenVals.size()];
            const float freq = kPenVals[(static_cast<std::size_t>(r) / 432) % kPenVals.size()];
            counts.clear();
            if (pres != 0.0f || freq != 0.0f) {
                for (int j = 0; j < 8; ++j) {
                    const std::int32_t id = (j < 4) ? rec.candidates[static_cast<std::size_t>(j * 5)].id
                                                    : static_cast<std::int32_t>(next_u64() % kFullVocab);
                    counts.push_back({id, 1 + (j % 3)});
                }
                std::sort(
                    counts.begin(), counts.end(), [](const TokenCount& a, const TokenCount& b) { return a.id < b.id; });
                counts.erase(
                    std::unique(
                        counts.begin(),
                        counts.end(),
                        [](const TokenCount& a, const TokenCount& b) { return a.id == b.id; }),
                    counts.end());
            }
            const Penalties pen{.presence = pres, .frequency = freq, .counts = counts};

            const BoundedSampleResult res = try_sample_record(rec, kFullVocab, samp, r, mask, pen);
            if (res.id.has_value()) {
                ++accepted_count;
                const std::int32_t exact = sample_logits(row, samp, r, mask, pen);
                if (*res.id != exact) {
                    CAPTURE(r);
                    CAPTURE(temp);
                    CAPTURE(top_k);
                    CAPTURE(top_p);
                    CAPTURE(mask_kind);
                    CAPTURE(pres);
                    CAPTURE(freq);
                    REQUIRE(*res.id == exact);
                }
            } else {
                ++rejected_count;
                REQUIRE(res.fallback.has_value());
            }
        }
        CHECK(accepted_count > 0);
        CHECK(rejected_count > 0);
    }

    TEST_CASE("PERF 6C: unpack_bf16_tile_row and rescore_head_record_fp32 match exact FP32 dot products") {
        constexpr std::size_t kHidden = 64;  // 2 tiles wide
        constexpr std::size_t kV = 128;
        const auto f32_to_bf16 = [](float v) -> std::uint16_t {
            return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16);
        };
        const auto bf16_to_f32 = [](std::uint16_t u) -> float { return std::bit_cast<float>(std::uint32_t{u} << 16); };

        // Build row-major [32, 64] bf16 and pack into TILED_NFACES [2 tiles * 1024].
        std::vector<std::uint16_t> rm(32 * kHidden, 0);
        std::vector<std::uint16_t> tiled(2 * 1024, 0);
        for (std::size_t r = 0; r < 32; ++r) {
            for (std::size_t c = 0; c < kHidden; ++c) {
                const std::uint16_t b = f32_to_bf16(0.25f * static_cast<float>(r + 1) - 0.03f * static_cast<float>(c));
                rm[(r * kHidden) + c] = b;
                const std::size_t t = c / 32;
                const std::size_t tc = c % 32;
                const std::size_t face = ((r / 16) * 2) + (tc / 16);
                tiled[(t * 1024) + (face * 256) + ((r % 16) * 16) + (tc % 16)] = b;
            }
        }
        std::vector<float> unpacked(kHidden, 0.0f);
        for (int r : {0, 15, 16, 31}) {
            ttiom::dense::unpack_bf16_tile_row(tiled, r, kHidden, unpacked);
            for (std::size_t c = 0; c < kHidden; ++c) {
                CHECK(unpacked[c] == bf16_to_f32(rm[(static_cast<std::size_t>(r) * kHidden) + c]));
            }
        }

        // Build host BF16 weights [kV, kHidden] and verify rescore re-ranks scrambled candidates accurately.
        std::vector<std::uint16_t> w(kV * kHidden, 0);
        for (std::size_t v = 0; v < kV; ++v) {
            for (std::size_t c = 0; c < kHidden; ++c) {
                w[(v * kHidden) + c] =
                    f32_to_bf16(static_cast<float>((v % 11) - 5) * 0.1f + 0.01f * static_cast<float>(c));
            }
        }
        ttiom::dense::unpack_bf16_tile_row(tiled, 7, kHidden, unpacked);
        HeadRecord rec;
        rec.k = 8;
        rec.non_finite = 0;
        for (std::size_t i = 0; i < rec.k; ++i) {
            rec.candidates[i] = {.value = 0.0f, .id = static_cast<std::int32_t>(i * 13)};
        }
        ttiom::dense::rescore_head_record_fp32(rec, unpacked, w, kHidden);

        std::vector<std::pair<float, std::int32_t>> expected;
        for (std::size_t i = 0; i < rec.k; ++i) {
            const auto id = static_cast<std::size_t>(i * 13);
            float dot = 0.0f;
            for (std::size_t c = 0; c < kHidden; ++c) {
                dot += unpacked[c] * bf16_to_f32(w[(id * kHidden) + c]);
            }
            expected.emplace_back(dot, static_cast<std::int32_t>(id));
        }
        std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        CHECK(rec.top1_id == static_cast<std::uint32_t>(expected[0].second));
        for (std::size_t i = 0; i < rec.k; ++i) {
            CHECK(rec.candidates[i].id == expected[i].second);
            CHECK(rec.candidates[i].value == doctest::Approx(expected[i].first).epsilon(1e-5));
        }
    }

    TEST_CASE("PERF 6C: rescore_head_record_fp32 and try_sample_record reject NaN and out-of-range candidate ids") {
        constexpr std::size_t kHidden = 64;
        constexpr std::size_t kV = 128;
        const auto f32_to_bf16 = [](float v) -> std::uint16_t {
            return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16);
        };
        std::vector<float> x(kHidden, 1.0f);
        std::vector<std::uint16_t> w(kV * kHidden, f32_to_bf16(0.5f));

        // NaN in x_row: must mark non_finite and return before sorting (no UB in std::sort).
        {
            std::vector<float> x_nan = x;
            x_nan[3] = std::numeric_limits<float>::quiet_NaN();
            HeadRecord rec;
            rec.k = kHeadTopk;
            rec.non_finite = 0;
            rec.top1_id = 7;
            for (std::size_t i = 0; i < kHeadTopk; ++i) {
                rec.candidates[i] = {.value = 0.0f, .id = static_cast<std::int32_t>(i)};
            }
            ttiom::dense::rescore_head_record_fp32(rec, x_nan, w, kHidden);
            CHECK(rec.non_finite == kHeadTopk);
            const BoundedSampleResult res = try_sample_record(rec, kV, Sampling{.temperature = 0.0f}, 0, {}, {});
            CHECK_FALSE(res.id.has_value());
            CHECK(res.fallback == ttiom::perf::HeadFallback::non_finite);
        }

        // Single NaN weight row among finite candidates: must still skip sort and fall back.
        {
            std::vector<std::uint16_t> w_nan = w;
            w_nan[(5 * kHidden) + 1] = f32_to_bf16(std::numeric_limits<float>::quiet_NaN());
            HeadRecord rec;
            rec.k = 32;
            rec.non_finite = 0;
            for (std::size_t i = 0; i < rec.k; ++i) {
                rec.candidates[i] = {.value = 0.0f, .id = static_cast<std::int32_t>(i)};
            }
            ttiom::dense::rescore_head_record_fp32(rec, x, w_nan, kHidden);
            CHECK(rec.non_finite == 1);
            const BoundedSampleResult res = try_sample_record(rec, kV, Sampling{.temperature = 0.0f}, 0, {}, {});
            CHECK_FALSE(res.id.has_value());
            CHECK(res.fallback == ttiom::perf::HeadFallback::non_finite);
        }

        // rec.k > kHeadTopk, negative id, and id >= vocab in rescore_head_record_fp32.
        for (const auto bad_case : {0, 1, 2}) {
            HeadRecord rec;
            rec.k = (bad_case == 0) ? (kHeadTopk + 1) : 4;
            rec.non_finite = 0;
            for (std::size_t i = 0; i < 4; ++i) {
                rec.candidates[i] = {.value = 1.0f, .id = static_cast<std::int32_t>(i)};
            }
            if (bad_case == 1) {
                rec.candidates[2].id = -1;
            } else if (bad_case == 2) {
                rec.candidates[2].id = static_cast<std::int32_t>(kV);
            }
            ttiom::dense::rescore_head_record_fp32(rec, x, w, kHidden);
            CHECK(rec.non_finite > 0);
        }

        // Negative id and id >= vocab in try_sample_record with a mask present.
        const std::vector<std::uint64_t> mask((kV + 63) / 64, ~std::uint64_t{0});
        for (const std::int32_t bad_id : {-1, static_cast<std::int32_t>(kV), static_cast<std::int32_t>(kV + 1000)}) {
            HeadRecord rec;
            rec.k = 4;
            rec.non_finite = 0;
            for (std::size_t i = 0; i < 4; ++i) {
                rec.candidates[i] = {.value = 10.0f - static_cast<float>(i), .id = static_cast<std::int32_t>(i)};
            }
            rec.candidates[1].id = bad_id;
            const BoundedSampleResult res = try_sample_record(rec, kV, Sampling{.temperature = 0.0f}, 0, mask, {});
            CHECK_FALSE(res.id.has_value());
            CHECK(res.fallback == ttiom::perf::HeadFallback::non_finite);
        }
    }
}
