// SPDX-License-Identifier: Apache-2.0

// The host sampling side of a Verify Window (014-QW4-MTP/SPEC-SAMPLING): row_mask, TokenCounts, path_counts, accept
// and DraftMasks (src/engine/draft_path.hpp) over the fake's byte Vocabulary (support/grammar.hpp), against
// docs/engine.md § Generation and docs/adr/014-qw4-mtp.md decision 2; suite draft_path_tokenizer on Qwen4's real
// Vocabulary (qwen4_tokenizer_fixture): the masks along a draft path and their cost on the pool.

#include <doctest/doctest.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "dense/sampling.hpp"
#include "engine/draft_path.hpp"
#include "grammars.hpp"
#include "qwen4_vocab.hpp"
#include "time_bound.hpp"
#include "support/grammar.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/grammar/grammar.hpp"

using ttiom::engine::TokenCount;
using ttiom::engine::detail::accept;
using ttiom::engine::detail::DraftMasks;
using ttiom::engine::detail::path_counts;
using ttiom::engine::detail::row_mask;
using ttiom::engine::detail::TokenCounts;
using ttiom::grammar::Matcher;
using ttiom::test::grammar::json_grammar;

namespace {

constexpr std::int32_t byte(char c) { return 3 + static_cast<std::int32_t>(static_cast<unsigned char>(c)); }

const ttiom::grammar::Vocabulary& vocab() {
    static const ttiom::grammar::Vocabulary v = ttiom::test::engine::byte_vocabulary();
    return v;
}

ttiom::grammar::Grammar grammar(std::string_view text) { return ttiom::grammar::compile(text, vocab()); }

const std::vector<std::int32_t> kEnds{1, 0};

// Up to n CPUs of this thread's affinity (host::ThreadPool refuses others).
std::vector<int> allowed_cpus(std::size_t n) {
    cpu_set_t set;
    CPU_ZERO(&set);
    REQUIRE(sched_getaffinity(0, sizeof(set), &set) == 0);
    std::vector<int> out;
    for (int c = 0; c < CPU_SETSIZE && out.size() < n; ++c) {
        if (CPU_ISSET(c, &set)) {
            out.push_back(c);
        }
    }
    return out;
}

// The ids whose bit is set, ascending.
std::vector<std::int32_t> ids_of(std::span<const std::uint64_t> bits) {
    std::vector<std::int32_t> out;
    for (std::size_t i = 0; i < bits.size() * 64; ++i) {
        if ((bits[i / 64] >> (i % 64) & 1U) != 0) {
            out.push_back(static_cast<std::int32_t>(i));
        }
    }
    return out;
}

std::vector<std::uint64_t> mask_of(const Matcher& m) {
    std::vector<std::uint64_t> bits(vocab().words(), ~std::uint64_t{0});  // row_mask overwrites every word
    row_mask(m, kEnds, bits);
    return bits;
}

// The serial masks along a path: row 0 = m; row i + 1 = row i after ids[i] (an end id leaves it unchanged).
std::vector<std::vector<std::uint64_t>> serial_masks(Matcher m, std::span<const std::int32_t> ids) {
    std::vector<std::vector<std::uint64_t>> out;
    out.push_back(mask_of(m));
    for (const std::int32_t id : ids) {
        if (id != 0 && id != 1) {
            REQUIRE(m.accept(id));
        }
        out.push_back(mask_of(m));
    }
    return out;
}

// Machine load for mask-cost bound enforcement: 1-minute loadavg and /proc/pressure/cpu some avg10 (NaN if
// unreadable).
struct MachineLoad {
    double load1, cpu_some10;
};

MachineLoad read_machine_load() {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    MachineLoad m{nan, nan};
    double load = 0;
    if (std::ifstream("/proc/loadavg") >> load) {
        m.load1 = load;
    }
    std::ifstream pressure("/proc/pressure/cpu");
    for (std::string line; std::getline(pressure, line);) {
        const auto at = line.find("avg10=");
        if (line.starts_with("some") && at != std::string::npos) {
            m.cpu_some10 = std::strtod(line.c_str() + at + 6, nullptr);
            break;
        }
    }
    return m;
}

enum class MaskCostVerdict { within, over, not_enforced };

MaskCostVerdict mask_cost_verdict(double window, double bound, bool plain, const MachineLoad& m) {
    if (window <= bound) {
        return MaskCostVerdict::within;
    }
    if (!plain || !(m.load1 < 8.0) || (!std::isnan(m.cpu_some10) && m.cpu_some10 >= 10.0)) {
        return MaskCostVerdict::not_enforced;
    }
    return MaskCostVerdict::over;
}

struct Pair {
    std::int32_t id, count;
    bool operator==(const Pair&) const = default;
};

std::vector<Pair> pairs(std::span<const TokenCount> c) {
    std::vector<Pair> out;
    for (const TokenCount& t : c) {
        out.push_back({t.id, t.count});
    }
    return out;
}

// The window identity test's fake model: deterministic logits L(index, previous id) over the byte Vocabulary. `{`,
// `"` and letters other than t, f and n lead, so a JSON value opens as an object and its strings stay open long
// (they close at temperature 1); every 13th index lifts the end ids to the top.
constexpr std::size_t kVocab = 263;

std::uint64_t mix(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

float bias(std::int32_t id) {
    if (id == 0 || id == 1) {
        return 1.0f;
    }
    if (id < 3 || id > 258) {
        return -1.0f;
    }
    const char c = static_cast<char>(id - 3);
    if (c >= 'a' && c <= 'z') {
        return (c == 't' || c == 'f' || c == 'n') ? 0.0f : 3.0f;
    }
    switch (c) {
        case '{': return 3.5f;
        case '"': return 2.5f;
        case ':': return 2.0f;
        case ',': return 1.5f;
        case '}': return 1.0f;
        case ' ': return 0.5f;
        default: return 0.0f;
    }
}

std::vector<float> fake_logits(std::int64_t index, std::int32_t previous) {
    std::vector<float> l(kVocab);
    const std::uint64_t row = mix((static_cast<std::uint64_t>(index) << 20) ^ static_cast<std::uint64_t>(previous));
    for (std::size_t id = 0; id < kVocab; ++id) {
        const double u = static_cast<double>(mix(row ^ id) >> 11) * 0x1p-53;
        l[id] = bias(static_cast<std::int32_t>(id)) + static_cast<float>(2.0 * u);
    }
    if (index % 13 == 5) {
        l[1] += 6.0f;
        l[0] += 5.5f;
    }
    return l;
}

struct Settings {
    ttiom::dense::Sampling sampling;
    float presence = 0;
    std::optional<std::string> grammar;
};

// One row's draw as Generate makes it: the mask (with a grammar), the penalties over `counts`, key `index`.
std::int32_t draw(
    const Settings& s,
    std::int64_t index,
    std::int32_t previous,
    std::span<const std::uint64_t> allowed,
    const TokenCounts& counts) {
    std::vector<ttiom::dense::TokenCount> c;
    for (const TokenCount& t : counts.counts()) {
        c.push_back({.id = t.id, .count = t.count});
    }
    const ttiom::dense::Penalties p{.presence = s.presence, .frequency = 0, .counts = c};
    return ttiom::dense::sample_logits(fake_logits(index, previous), s.sampling, index, allowed, p);
}

constexpr std::int32_t kFirstPrevious = 2;  // the prompt's last id

// The one-row-per-step loop (Generate's rule; end ids do not stop it, as ignore_eos): n tokens.
std::vector<std::int32_t> one_row_per_step(const Settings& s, std::size_t n) {
    std::optional<Matcher> m;
    if (s.grammar) {
        m.emplace(grammar(*s.grammar));
    }
    TokenCounts counts;
    std::vector<std::uint64_t> bits(vocab().words());
    std::vector<std::int32_t> out;
    std::int32_t previous = kFirstPrevious;
    for (std::size_t i = 0; i < n; ++i) {
        if (m) {
            row_mask(*m, kEnds, bits);
        }
        const std::int32_t id = draw(
            s,
            static_cast<std::int64_t>(i),
            previous,
            m ? std::span<const std::uint64_t>(bits) : std::span<const std::uint64_t>{},
            counts);
        if (m && id != 0 && id != 1) {
            REQUIRE(m->accept(id));
        }
        counts.add(id);
        previous = id;
        out.push_back(id);
    }
    return out;
}

struct WindowCounts {
    std::vector<int> accepted;  // by accepted Drafts, 0 … k (k: full acceptance)
    int end_drafts = 0, refused = 0;
};

// The same tokens through Verify Windows of k Drafts: the Drafter proposes the reference's next k tokens and, on a
// fixed schedule, corrupts Draft r (r = 0 … k − 1, or none) with a random id, an end id or, with a grammar, an id
// the matcher walked to row r refuses. The base matcher and counts advance over the emitted tokens only.
std::vector<std::int32_t> verify_windows(
    const Settings& s, std::span<const std::int32_t> reference, int k, std::size_t n, WindowCounts& wc) {
    const std::size_t words = vocab().words();
    std::optional<Matcher> base;
    if (s.grammar) {
        base.emplace(grammar(*s.grammar));
    }
    DraftMasks masks(k + 1, allowed_cpus(4), words);
    TokenCounts base_counts;
    std::vector<TokenCounts> rows(static_cast<std::size_t>(k) + 1);
    wc.accepted.assign(static_cast<std::size_t>(k) + 1, 0);
    std::vector<std::int32_t> out;
    std::int32_t previous = kFirstPrevious;
    for (std::uint64_t w = 0; out.size() < n; ++w) {
        const std::size_t index = out.size();
        std::vector<std::int32_t> drafts(
            reference.begin() + static_cast<std::ptrdiff_t>(index),
            reference.begin() + static_cast<std::ptrdiff_t>(index) + k);
        const auto r = static_cast<std::size_t>(w % static_cast<std::uint64_t>(k + 2));
        const auto kind = (w / static_cast<std::uint64_t>(k + 2)) % 3;
        if (r < drafts.size()) {
            const std::int32_t want = drafts[r];
            std::int32_t bad = static_cast<std::int32_t>(mix(w) % kVocab);
            if (kind == 1) {
                bad = want == 1 ? 0 : 1;
            } else if (kind == 2 && base) {
                Matcher walked = *base;
                for (std::size_t i = 0; i < r; ++i) {
                    if (drafts[i] != 0 && drafts[i] != 1) {
                        REQUIRE(walked.accept(drafts[i]));
                    }
                }
                std::vector<std::uint64_t> bits(words);
                walked.mask(bits);
                for (std::size_t t = 0; t < kVocab; ++t) {
                    const auto id = static_cast<std::int32_t>((static_cast<std::size_t>(bad) + t) % kVocab);
                    if (id != 0 && id != 1 && (bits[static_cast<std::size_t>(id) / 64] >> (id % 64) & 1U) == 0) {
                        bad = id;
                        break;
                    }
                }
            }
            if (bad == want) {
                bad = static_cast<std::int32_t>((static_cast<std::size_t>(bad) + 1) % kVocab);
            }
            drafts[r] = bad;
        }
        wc.end_drafts += static_cast<int>(
            std::count_if(drafts.begin(), drafts.end(), [](std::int32_t d) { return d == 0 || d == 1; }));

        std::span<const std::uint64_t> allowed;
        if (base) {
            masks.start(*base, drafts, kEnds);
            allowed = masks.join();
            wc.refused += masks.walked() < k + 1 ? 1 : 0;
        }
        path_counts(base_counts, drafts, rows);
        const auto a = accept(drafts, [&](int i) {
            const auto u = static_cast<std::size_t>(i);
            return draw(
                s,
                static_cast<std::int64_t>(index + u),
                i == 0 ? previous : drafts[u - 1],
                base ? allowed.subspan(u * words, words) : std::span<const std::uint64_t>{},
                rows[u]);
        });
        ++wc.accepted[static_cast<std::size_t>(a.accepted)];
        std::vector<std::int32_t> emitted(drafts.begin(), drafts.begin() + a.accepted);
        emitted.push_back(a.next);
        for (const std::int32_t id : emitted) {
            if (base && id != 0 && id != 1) {
                REQUIRE(base->accept(id));
            }
            base_counts.add(id);
            previous = id;
            out.push_back(id);
        }
    }
    out.resize(n);  // the cut at n
    return out;
}

}  // namespace

TEST_SUITE("draft_path") {
    TEST_CASE("row_mask: the end ids are set in an accepting state, forced when nothing else is, clear otherwise") {
        Matcher m(grammar(R"(root ::= "a" "b"? | "cd")"));
        CHECK(ids_of(mask_of(m)) == std::vector<std::int32_t>{byte('a'), byte('c')});  // neither

        Matcher a = m;
        REQUIRE(a.accept(byte('a')));
        CHECK(ids_of(mask_of(a)) == std::vector<std::int32_t>{0, 1, byte('b')});  // accepting, `b` still allowed

        REQUIRE(a.accept(byte('b')));
        CHECK(ids_of(mask_of(a)) == std::vector<std::int32_t>{0, 1});  // accepting, nothing else

        // Not accepting and nothing allowed: a Vocabulary with no token for `d`.
        const ttiom::grammar::Vocabulary small(
            {{.bytes = "<e>", .special = true}, {.bytes = "c"}, {.bytes = "x"}, {.bytes = "<f>", .special = true}},
            {3, 0});
        Matcher c(ttiom::grammar::compile(R"(root ::= "cd")", small));
        REQUIRE(c.accept(1));
        REQUIRE_FALSE(c.accepting());
        std::vector<std::uint64_t> bits(small.words());
        row_mask(c, std::vector<std::int32_t>{3, 0}, bits);
        CHECK(ids_of(bits) == std::vector<std::int32_t>{0, 3});  // forced
    }

    TEST_CASE("TokenCounts: every id added, ascending by id, end ids counted") {
        TokenCounts t;
        CHECK(t.counts().empty());
        for (const std::int32_t id : {50, 1, 50, 7, 0, 50, 1}) {
            t.add(id);
        }
        CHECK(pairs(t.counts()) == std::vector<Pair>{{0, 1}, {1, 2}, {7, 1}, {50, 3}});
    }

    TEST_CASE("path_counts: row i is the base plus the first i Drafts; the rows' storage is reused") {
        TokenCounts base;
        base.add(5);
        base.add(9);
        const std::vector<std::int32_t> drafts{9, 2, 9};
        std::vector<TokenCounts> rows(drafts.size() + 1);
        path_counts(base, drafts, rows);
        CHECK(pairs(rows[0].counts()) == std::vector<Pair>{{5, 1}, {9, 1}});
        CHECK(pairs(rows[1].counts()) == std::vector<Pair>{{5, 1}, {9, 2}});
        CHECK(pairs(rows[2].counts()) == std::vector<Pair>{{2, 1}, {5, 1}, {9, 2}});
        CHECK(pairs(rows[3].counts()) == std::vector<Pair>{{2, 1}, {5, 1}, {9, 3}});
        CHECK(pairs(base.counts()) == std::vector<Pair>{{5, 1}, {9, 1}});

        const TokenCount* storage = rows[3].counts().data();
        TokenCounts other;
        other.add(4);
        const std::vector<std::int32_t> one{4};
        path_counts(other, one, std::span(rows).first(2));
        CHECK(pairs(rows[0].counts()) == std::vector<Pair>{{4, 1}});
        CHECK(pairs(rows[1].counts()) == std::vector<Pair>{{4, 2}});
        path_counts(base, drafts, rows);
        CHECK(rows[3].counts().data() == storage);
        CHECK(pairs(rows[3].counts()) == std::vector<Pair>{{2, 1}, {5, 1}, {9, 3}});

        CHECK_THROWS_AS(path_counts(base, drafts, std::span(rows).first(3)), std::invalid_argument);
    }

    TEST_CASE("accept: Draft i is accepted iff row i samples it and every earlier Draft was; rows past it unsampled") {
        const std::vector<std::int32_t> drafts{10, 11, 12};
        for (int reject = 0; reject <= 3; ++reject) {  // 3: every Draft accepted
            CAPTURE(reject);
            std::vector<int> calls;
            const auto a = accept(drafts, [&](int row) {
                calls.push_back(row);
                return row == reject ? std::int32_t{90 + row} : drafts.at(static_cast<std::size_t>(row));
            });
            CHECK(a.accepted == reject);
            CHECK(a.next == 90 + reject);
            std::vector<int> want;
            for (int r = 0; r <= reject; ++r) {
                want.push_back(r);
            }
            CHECK(calls == want);
        }
        std::vector<int> calls;
        const auto none = accept(std::span<const std::int32_t>{}, [&](int row) {
            calls.push_back(row);
            return std::int32_t{7};
        });
        CHECK(none.accepted == 0);
        CHECK(none.next == 7);
        CHECK(calls == std::vector<int>{0});
    }
    TEST_CASE("DraftMasks: row i is the mask after Drafts 0 .. i, an end-id Draft leaves the matcher unchanged") {
        const Matcher m(grammar(R"(root ::= "ab" [a-z]* ".")"));
        const std::vector<std::int32_t> drafts{byte('a'), byte('b'), 1, byte('c'), 0, byte('.')};
        const auto want = serial_masks(m, drafts);
        const std::size_t words = vocab().words();
        for (const std::size_t n : {std::size_t{1}, std::size_t{4}}) {
            CAPTURE(n);
            DraftMasks masks(8, allowed_cpus(n), words);
            for (int round = 0; round < 2; ++round) {  // a second window on the same object
                masks.start(m, drafts, kEnds);
                const std::span<const std::uint64_t> got = masks.join();
                CHECK(masks.walked() == 7);
                REQUIRE(got.size() == 7 * words);
                for (std::size_t r = 0; r < 7; ++r) {
                    CAPTURE(r);
                    CHECK(
                        std::vector<std::uint64_t>(got.begin() + r * words, got.begin() + (r + 1) * words) == want[r]);
                }
            }
        }
    }

    TEST_CASE("DraftMasks: a refused Draft ends the walk; the rows past it repeat the last walked row") {
        Matcher m(grammar(R"(root ::= "ab" [a-z]* ".")"));
        REQUIRE(m.accept(byte('a')));
        const std::vector<std::int32_t> drafts{byte('b'), byte('Z'), byte('c')};  // `Z` is refused after "ab"
        const std::vector<std::int32_t> walked{byte('b')};
        const auto want = serial_masks(m, walked);
        const std::size_t words = vocab().words();
        DraftMasks masks(4, allowed_cpus(4), words);
        masks.start(m, drafts, kEnds);
        const std::span<const std::uint64_t> got = masks.join();
        CHECK(masks.walked() == 2);
        REQUIRE(got.size() == 4 * words);
        for (std::size_t r = 0; r < 4; ++r) {
            CAPTURE(r);
            CHECK(
                std::vector<std::uint64_t>(got.begin() + r * words, got.begin() + (r + 1) * words) ==
                want[std::min<std::size_t>(r, 1)]);
        }
        const std::span<const std::uint64_t> row1 = got.subspan(words, words);
        CHECK_FALSE((row1[byte('Z') / 64] >> (byte('Z') % 64) & 1U));  // so accept stops at row 1
    }

    TEST_CASE("DraftMasks: sizes are checked in start; join needs a start; one window at a time; workers") {
        const Matcher m(grammar(R"(root ::= [a-z]+)"));
        const std::size_t words = vocab().words();
        DraftMasks masks(3, allowed_cpus(4), words);
        const std::vector<std::int32_t> three{byte('a'), byte('b'), byte('c')};
        CHECK_THROWS_AS(masks.start(m, three, kEnds), std::invalid_argument);  // 4 rows > max_rows 3
        const std::vector<std::int32_t> bad_end{static_cast<std::int32_t>(words * 64)};
        CHECK_THROWS_AS(masks.start(m, {}, bad_end), std::invalid_argument);
        CHECK_THROWS_AS((void)masks.join(), std::logic_error);
        masks.start(m, std::span(three).first(2), kEnds);
        CHECK_THROWS_AS(masks.start(m, {}, kEnds), std::logic_error);
        CHECK(masks.join().size() == 3 * words);
        CHECK_THROWS_AS((void)masks.join(), std::logic_error);

        const auto cpus = allowed_cpus(3);
        CHECK(DraftMasks(2, cpus, words).workers() == std::min<int>(2, static_cast<int>(cpus.size())));
        CHECK(DraftMasks(9, cpus, words).workers() == static_cast<int>(cpus.size()));
    }

    TEST_CASE("DraftMasks: a mask that throws on the pool is rethrown by join") {
        const Matcher m(grammar(R"(root ::= [a-z]+)"));
        DraftMasks masks(2, allowed_cpus(2), vocab().words() + 1);  // the matcher's Vocabulary takes words()
        masks.start(m, std::vector<std::int32_t>{byte('a')}, kEnds);
        CHECK_THROWS_AS((void)masks.join(), std::invalid_argument);
    }

    TEST_CASE("DraftMasks: constructs when caller is pinned outside the pool's CPUs and restores caller affinity") {
        const auto cpus = allowed_cpus(2);
        if (cpus.size() < 2) {
            return;
        }
        cpu_set_t orig{};
        CPU_ZERO(&orig);
        REQUIRE(sched_getaffinity(0, sizeof(orig), &orig) == 0);

        struct Restore {
            cpu_set_t set;
            ~Restore() { (void)sched_setaffinity(0, sizeof(set), &set); }
        } restore{orig};

        cpu_set_t pinned{};
        CPU_ZERO(&pinned);
        CPU_SET(cpus[0], &pinned);
        REQUIRE(sched_setaffinity(0, sizeof(pinned), &pinned) == 0);

        const std::vector<int> other{cpus[1]};
        const Matcher m(grammar(R"(root ::= [a-z]+)"));
        DraftMasks masks(2, other, vocab().words());
        CHECK(masks.workers() == 1);

        cpu_set_t after{};
        CPU_ZERO(&after);
        REQUIRE(sched_getaffinity(0, sizeof(after), &after) == 0);
        CHECK(CPU_EQUAL(&after, &pinned));

        masks.start(m, std::vector<std::int32_t>{byte('a')}, kEnds);
        CHECK(masks.join().size() == 2 * vocab().words());
    }
    TEST_CASE("window identity: Verify Windows emit the one-row-per-step loop's tokens, token for token") {
        constexpr std::size_t kTokens = 200;
        const std::array<Settings, 2> samplings{
            Settings{.sampling = {.temperature = 0.0f}},
            Settings{.sampling = {.temperature = 1.0f, .top_p = 0.95f}, .presence = 1.5f}};
        for (const std::uint64_t seed : {1, 2, 3}) {
            for (std::size_t si = 0; si < samplings.size(); ++si) {
                for (const bool with_grammar : {false, true}) {
                    Settings s = samplings[si];
                    s.sampling.seed = seed;
                    if (with_grammar) {
                        s.grammar = json_grammar;
                    }
                    const std::vector<std::int32_t> reference = one_row_per_step(s, kTokens + 8);
                    const std::vector<std::int32_t> want(reference.begin(), reference.begin() + kTokens);
                    for (const int k : {1, 3, 8}) {
                        CAPTURE(seed);
                        CAPTURE(si);
                        CAPTURE(with_grammar);
                        CAPTURE(k);
                        WindowCounts wc;
                        CHECK(verify_windows(s, reference, k, kTokens, wc) == want);
                        std::string line = "seed " + std::to_string(seed) + " sampling " + std::to_string(si) +
                                           (with_grammar ? " json" : " free") + " k " + std::to_string(k) +
                                           ": accepted";
                        for (std::size_t a = 0; a < wc.accepted.size(); ++a) {
                            line += " " + std::to_string(a) + ":" + std::to_string(wc.accepted[a]);
                            CHECK(wc.accepted[a] > 0);
                        }
                        line += ", end-id drafts " + std::to_string(wc.end_drafts) + ", refused " +
                                std::to_string(wc.refused);
                        MESSAGE(line);
                        CHECK(wc.end_drafts > 0);
                        if (with_grammar) {
                            CHECK(wc.refused > 0);
                        }
                    }
                    const auto distinct =
                        std::count_if(want.begin(), want.end(), [&](std::int32_t id) { return id != want.front(); });
                    CHECK(distinct > 0);
                }
            }
        }
    }
    TEST_CASE("mask_cost_verdict: enforces over-bound failures only on a quiet plain build") {
        constexpr double nan = std::numeric_limits<double>::quiet_NaN();
        CHECK(mask_cost_verdict(50.99, 45.50, true, {2.0, 0.0}) == MaskCostVerdict::over);
        CHECK(mask_cost_verdict(31.32, 46.72, true, {2.0, 0.0}) == MaskCostVerdict::within);
        CHECK(mask_cost_verdict(31.32, 46.72, false, {20.0, 50.0}) == MaskCostVerdict::within);
        CHECK(mask_cost_verdict(50.99, 45.50, true, {8.0, 0.0}) == MaskCostVerdict::not_enforced);
        CHECK(mask_cost_verdict(50.99, 45.50, true, {12.0, 0.0}) == MaskCostVerdict::not_enforced);
        CHECK(mask_cost_verdict(50.99, 45.50, true, {4.85, 10.0}) == MaskCostVerdict::not_enforced);
        CHECK(mask_cost_verdict(50.99, 45.50, true, {4.85, 25.0}) == MaskCostVerdict::not_enforced);
        CHECK(mask_cost_verdict(50.99, 45.50, false, {2.0, 0.0}) == MaskCostVerdict::not_enforced);
        CHECK(mask_cost_verdict(50.99, 45.50, true, {2.0, nan}) == MaskCostVerdict::over);
        CHECK(mask_cost_verdict(50.99, 45.50, true, {nan, 0.0}) == MaskCostVerdict::not_enforced);
    }
}

namespace {

// A draft path on the real Vocabulary: the base matcher and three Drafts.
struct RealPath {
    std::string name;
    Matcher base;
    std::vector<std::int32_t> drafts;
};

std::vector<RealPath> real_paths() {
    const auto& r = ttiom::test::grammar::real();
    const auto tool_g = ttiom::grammar::compile(ttiom::test::grammar::qwen4_tool_grammar, r.vocab);
    const auto json_g = ttiom::grammar::compile(json_grammar, r.vocab);
    std::vector<RealPath> out;
    Matcher tool(tool_g);  // free text before </think>
    for (const std::int32_t id : r.tok.encode_plain("Hello, the weather")) {
        REQUIRE(tool.accept(id));
    }
    const std::vector<std::int32_t> function = r.tok.encode_plain("\n<function=");
    REQUIRE(!function.empty());
    out.push_back({"</think>, <tool_call>, \\n<function=", tool, {r.think_end, r.tool_open, function[0]}});
    Matcher str(json_g);
    for (const std::int32_t id : r.tok.encode_plain("{\"city\": \"Par")) {
        REQUIRE(str.accept(id));
    }
    std::vector<std::int32_t> inside = r.tok.encode_plain("is, France and");
    REQUIRE(inside.size() >= 3);
    inside.resize(3);
    out.push_back({"inside a JSON string", str, inside});
    // The tool grammar's costly state (plan decision 9): </think>, <tool_call> and the ids of \n<function=, the base
    // late enough that the last row is the state after \n<function=.
    std::vector<std::int32_t> opener{r.think_end, r.tool_open};
    opener.insert(opener.end(), function.begin(), function.end());
    Matcher late(tool_g);
    for (const std::int32_t id : r.tok.encode_plain("Hello, the weather")) {
        REQUIRE(late.accept(id));
    }
    const std::size_t split = opener.size() - 3;
    for (std::size_t i = 0; i < split; ++i) {
        REQUIRE(late.accept(opener[i]));
    }
    out.push_back({"to the state after \\n<function=", late, {opener.begin() + split, opener.end()}});
    return out;
}

// The serial masks of a path's rows on the real Vocabulary: row 0 = base, row i + 1 = row i after drafts[i].
std::vector<std::vector<std::uint64_t>> real_serial(const RealPath& p, std::span<const std::int32_t> ends) {
    const std::size_t words = ttiom::test::grammar::real().vocab.words();
    std::vector<std::vector<std::uint64_t>> out;
    Matcher m = p.base;
    for (std::size_t i = 0; i <= p.drafts.size(); ++i) {
        std::vector<std::uint64_t> bits(words);
        row_mask(m, ends, bits);
        out.push_back(std::move(bits));
        if (i < p.drafts.size()) {
            REQUIRE(m.accept(p.drafts[i]));  // every Draft of these paths is allowed: the walk covers every row
        }
    }
    return out;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double ms_of(const auto& fn) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

TEST_SUITE("draft_path_tokenizer") {
    TEST_CASE("DraftMasks on Qwen4's Vocabulary: every row equals a serial row_mask, with 1 and 4 workers") {
        const auto& r = ttiom::test::grammar::real();
        const std::vector<std::int32_t> ends{r.tok.eos()};
        const std::size_t words = r.vocab.words();
        for (const RealPath& p : real_paths()) {
            CAPTURE(p.name);
            const auto want = real_serial(p, ends);
            for (const std::size_t n : {std::size_t{1}, std::size_t{4}}) {
                CAPTURE(n);
                DraftMasks masks(4, allowed_cpus(n), words);
                masks.start(p.base, p.drafts, ends);
                const std::span<const std::uint64_t> got = masks.join();
                CHECK(masks.walked() == 4);
                REQUIRE(got.size() == 4 * words);
                for (std::size_t row = 0; row < 4; ++row) {
                    CAPTURE(row);
                    CHECK(
                        std::vector<std::uint64_t>(
                            got.begin() + static_cast<std::ptrdiff_t>(row * words),
                            got.begin() + static_cast<std::ptrdiff_t>((row + 1) * words)) == want[row]);
                }
            }
        }
    }

    // Plan decisions 5 and 9: S = the path's slowest serial row_mask (the bound isolates the pool's overhead);
    // S >= 1 ms gives window <= 2.0 x S, a fast-path path window <= S + 0.1 ms (the pool's wake-up alone exceeds 2 x a
    // 2.4 us row). Uses all allowed CPUs (still 4 unpinned workers, avoiding affinity trapping on CPUs 0-3),
    // interleaves serial and parallel samples so both medians see the same load, retries a failing path up to kTries
    // times on a plain build, and gates enforcement through mask_cost_verdict (plain build, 1-minute load < 8.0, and
    // /proc/pressure/cpu some avg10 < 10.0 when readable).
    TEST_CASE("DraftMasks on Qwen4's Vocabulary: 4 rows on 4 workers within the bound of the slowest serial row") {
        const auto& r = ttiom::test::grammar::real();
        const std::vector<std::int32_t> ends{r.tok.eos()};
        const std::size_t words = r.vocab.words();
        constexpr int kReps = 20;
        constexpr int kTries = 3;
        const bool plain = ttiom::test::time_scale() == 1.0;
        const MachineLoad start_load = read_machine_load();
        REQUIRE(!std::isnan(start_load.load1));
        MESSAGE(
            "mask cost: 1-minute load " << start_load.load1 << ", cpu some avg10 " << start_load.cpu_some10 << ", "
                                        << std::string(plain ? "plain build" : "sanitized, -O0 or wrapped build"));
        const std::vector<int> cpus = allowed_cpus(CPU_SETSIZE);
        DraftMasks masks(4, cpus, words);
        REQUIRE(masks.workers() == std::min<int>(4, static_cast<int>(cpus.size())));
        for (const RealPath& p : real_paths()) {
            CAPTURE(p.name);
            REQUIRE(p.drafts.size() == 3);
            std::vector<Matcher> rows{p.base};
            for (const std::int32_t d : p.drafts) {
                rows.push_back(rows.back());
                REQUIRE(rows.back().accept(d));
            }
            std::vector<std::uint64_t> bits(words);
            struct MaskSample {
                double window, slowest, bound;
                bool costly;
            };
            MaskSample best{};
            for (int attempt = 1; attempt <= kTries; ++attempt) {
                std::array<std::vector<double>, 4> serial_t;
                for (auto& v : serial_t) {
                    v.reserve(kReps);
                }
                std::vector<double> window_t;
                window_t.reserve(kReps);
                for (int rep = 0; rep < kReps; ++rep) {
                    for (std::size_t row = 0; row < rows.size(); ++row) {
                        serial_t[row].push_back(ms_of([&] { row_mask(rows[row], ends, bits); }));
                    }
                    window_t.push_back(ms_of([&] {
                        masks.start(p.base, p.drafts, ends);
                        (void)masks.join();
                    }));
                }
                double slowest = 0;
                for (std::size_t row = 0; row < rows.size(); ++row) {
                    slowest = std::max(slowest, median(serial_t[row]));
                }
                const double window = median(window_t);
                const bool costly = slowest >= 1.0;
                const double bound = costly ? 2.0 * slowest : slowest + 0.1;
                const MaskSample sample{window, slowest, bound, costly};
                if (attempt == 1 || sample.window / sample.bound < best.window / best.bound) {
                    best = sample;
                }
                if (!plain || window <= bound || attempt == kTries) {
                    break;
                }
                const MachineLoad m = read_machine_load();
                MESSAGE(
                    "mask cost, " << p.name << ": try " << attempt << " of " << kTries << " " << window
                                  << " ms over bound " << bound << " ms (slowest " << slowest << " ms, ratio "
                                  << window / slowest << ", 1-minute load " << m.load1 << ", cpu some avg10 "
                                  << m.cpu_some10 << ")");
            }
            MESSAGE(
                "mask cost, " << p.name << ": 4 rows on " << masks.workers() << " workers " << best.window
                              << " ms (median of " << kReps << "), slowest row serial S " << best.slowest
                              << " ms, ratio " << best.window / best.slowest << ", bound " << best.bound << " ms ("
                              << std::string(best.costly ? "2.0 x S" : "S + 0.1 ms") << ")");
            if (best.window <= best.bound) {
                CHECK(best.window <= best.bound);
            } else {
                const MachineLoad m = read_machine_load();
                const MaskCostVerdict v = mask_cost_verdict(best.window, best.bound, plain, m);
                if (v == MaskCostVerdict::not_enforced) {
                    MESSAGE(
                        "mask cost, " << p.name << ": over bound, not enforced (plain " << plain << ", 1-minute load "
                                      << m.load1 << ", cpu some avg10 " << m.cpu_some10 << ")");
                } else {
                    CHECK_MESSAGE(
                        v == MaskCostVerdict::within,
                        "mask cost, " << p.name << ": best of " << kTries << " tries " << best.window
                                      << " ms over bound " << best.bound << " ms on a quiet machine (1-minute load "
                                      << m.load1 << ", cpu some avg10 " << m.cpu_some10 << ")");
                }
            }
        }
    }
}
