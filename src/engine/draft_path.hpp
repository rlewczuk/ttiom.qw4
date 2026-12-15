// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <span>
#include <vector>

#include "ttiom/engine/backend.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "ttiom/host/thread_pool.hpp"

// The host sampling side of a Verify Window (docs/adr/014-qw4-mtp.md decision 2): row i of a window over Drafts
// d[0 .. k) is sampled as the Backbone's own row would be after d[0 .. i) — the mask of the matcher walked along the
// Drafts, the penalty counts of the Request plus those Drafts, and the draw keyed on the Request's generated-token
// index step + i — so seeded output is the same with speculation on and off. Host only; Generate uses row_mask and
// TokenCounts for its one row per step.
namespace ttiom::engine::detail {

// The engine's mask of one row (docs/engine.md § Generation): matcher.mask(bits), every end id cleared, then every end
// id set iff matcher.accepting() or no other bit is set. bits.size() is the Vocabulary's words().
void row_mask(const grammar::Matcher&, std::span<const std::int32_t> end_ids, std::span<std::uint64_t> bits);

// A Request's penalty count map (docs/adr/007-qwen4-35b.md "Penalties count the request's generated tokens"): its
// sampled ids, end ids included, ascending by id, each count >= 1.
class TokenCounts {
public:
    void add(std::int32_t id);
    // Valid until the next add or assignment.
    std::span<const TokenCount> counts() const { return counts_; }

private:
    std::vector<TokenCount> counts_;  // ascending by id
};

// rows[i] = base + drafts[0 .. i) for i = 0 .. drafts.size(); reuses rows' storage. std::invalid_argument unless
// rows.size() == drafts.size() + 1.
void path_counts(const TokenCounts& base, std::span<const std::int32_t> drafts, std::span<TokenCounts> rows);

// The masks of a Verify Window's rows along the draft path, on threads of their own. Drafts are unconstrained; only
// the Backbone's rows are masked.
class DraftMasks {
public:
    // A host::ThreadPool of min(max_rows, cpus.size()) unpinned workers over `cpus` (spin_us 0); words = the
    // Vocabulary's words(). The pool's errors; std::invalid_argument for max_rows < 1.
    DraftMasks(int max_rows, std::span<const int> cpus, std::size_t words);
    ~DraftMasks();  // waits for a job in flight
    DraftMasks(const DraftMasks&) = delete;
    DraftMasks& operator=(const DraftMasks&) = delete;

    // On the caller: copies `matcher` and walks it along `drafts` (row 0 = matcher; row i + 1 = row i after
    // drafts[i]: an end id leaves the copy unchanged, as Generate's advance does; a Draft the copy refuses ends the
    // walk). Then starts row_mask of the walked rows on the pool and returns. Rows past the walk repeat its last mask.
    // std::invalid_argument for drafts.size() + 1 > max_rows or an end id outside [0, words · 64); std::logic_error
    // while a window is in flight; Matcher::accept's std::out_of_range for a Draft outside the Vocabulary.
    void start(const grammar::Matcher&, std::span<const std::int32_t> drafts, std::span<const std::int32_t> end_ids);
    // Waits for start's job: (drafts.size() + 1) · words, row i at i · words; valid until the next start. Rethrows the
    // first error of a row's mask (e.g. a matcher over a Vocabulary of other than `words` words); std::logic_error
    // without a start since the last join.
    std::span<const std::uint64_t> join();
    // The rows whose mask follows the draft path, 1 … drafts.size() + 1, of the last start.
    int walked() const { return static_cast<int>(matchers_.size()); }
    int workers() const { return pool_.size(); }

private:
    static void task(void* self, std::size_t row, int worker);

    std::size_t max_rows_, words_;
    host::ThreadPool pool_;
    std::vector<grammar::Matcher> matchers_;  // the walked rows'
    std::vector<std::int32_t> ends_;
    std::vector<std::uint64_t> bits_;  // max_rows · words
    std::size_t rows_ = 0;
    bool in_flight_ = false;
    std::mutex error_mutex_;
    std::exception_ptr error_;  // the first task's error of the job in flight
};

// The acceptance rule (docs/adr/014-qw4-mtp.md decision 2): Draft i is accepted iff sample(i) == drafts[i] and every
// earlier Draft was; next = sample(accepted), the Backbone's own token after the accepted Drafts. sample(row) is
// called for rows 0 … accepted only, in order. The Accepted Length is accepted + 1.
struct Acceptance {
    std::int32_t accepted, next;
};
template <class Sample>  // std::int32_t(int row)
Acceptance accept(std::span<const std::int32_t> drafts, Sample&& sample) {
    std::int32_t i = 0;
    for (;; ++i) {
        const std::int32_t id = sample(static_cast<int>(i));
        if (static_cast<std::size_t>(i) == drafts.size() || id != drafts[static_cast<std::size_t>(i)]) {
            return {.accepted = i, .next = id};
        }
    }
}

}  // namespace ttiom::engine::detail
