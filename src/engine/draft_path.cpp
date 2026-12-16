// SPDX-License-Identifier: Apache-2.0

// The host sampling side of a Verify Window (draft_path.hpp).

#include "engine/draft_path.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dense/cpu_mask.hpp"

namespace ttiom::engine::detail {

void row_mask(const grammar::Matcher& matcher, std::span<const std::int32_t> end_ids, std::span<std::uint64_t> bits) {
    matcher.mask(bits);
    for (const std::int32_t end : end_ids) {
        const auto e = static_cast<std::size_t>(end);
        bits[e / 64] &= ~(std::uint64_t{1} << (e % 64));
    }
    const bool other = std::any_of(bits.begin(), bits.end(), [](std::uint64_t w) { return w != 0; });
    if (!other || matcher.accepting()) {
        for (const std::int32_t end : end_ids) {
            const auto e = static_cast<std::size_t>(end);
            bits[e / 64] |= std::uint64_t{1} << (e % 64);
        }
    }
}

void TokenCounts::add(std::int32_t id) {
    const auto it = std::lower_bound(
        counts_.begin(), counts_.end(), id, [](const TokenCount& c, std::int32_t v) { return c.id < v; });
    if (it != counts_.end() && it->id == id) {
        ++it->count;
    } else {
        counts_.insert(it, {.id = id, .count = 1});
    }
}

void path_counts(const TokenCounts& base, std::span<const std::int32_t> drafts, std::span<TokenCounts> rows) {
    if (rows.size() != drafts.size() + 1) {
        throw std::invalid_argument(
            "path_counts: " + std::to_string(rows.size()) + " rows for " + std::to_string(drafts.size()) + " drafts");
    }
    rows[0] = base;
    for (std::size_t i = 0; i < drafts.size(); ++i) {
        rows[i + 1] = rows[i];
        rows[i + 1].add(drafts[i]);
    }
}

namespace {

host::ThreadPoolOptions pool_options(int max_rows, std::span<const int> cpus) {
    if (max_rows < 1) {
        throw std::invalid_argument("DraftMasks: max_rows " + std::to_string(max_rows) + ", at least 1");
    }
    return {
        .cpus = std::vector<int>(cpus.begin(), cpus.end()),
        .spin_us = 0,
        .unpinned = std::min(max_rows, static_cast<int>(cpus.size()))};
}

host::ThreadPool make_mask_pool(int max_rows, std::span<const int> cpus) {
    const host::ThreadPoolOptions options = pool_options(max_rows, cpus);
    const dense::detail::ScopedCallerCpus caller(cpus);
    return host::ThreadPool(options);
}

}  // namespace

DraftMasks::DraftMasks(int max_rows, std::span<const int> cpus, std::size_t words) :
    max_rows_(static_cast<std::size_t>(std::max(max_rows, 0))),
    words_(words),
    pool_(make_mask_pool(max_rows, cpus)),
    bits_(max_rows_ * words) {
    matchers_.reserve(max_rows_);
}

DraftMasks::~DraftMasks() { pool_.wait(); }

void DraftMasks::start(
    const grammar::Matcher& matcher, std::span<const std::int32_t> drafts, std::span<const std::int32_t> end_ids) {
    if (in_flight_) {
        throw std::logic_error("DraftMasks::start: a window is in flight");
    }
    if (drafts.size() + 1 > max_rows_) {
        throw std::invalid_argument(
            "DraftMasks::start: " + std::to_string(drafts.size()) + " drafts, at most " +
            std::to_string(max_rows_ - 1));
    }
    for (const std::int32_t end : end_ids) {
        if (end < 0 || static_cast<std::size_t>(end) >= words_ * 64) {
            throw std::invalid_argument("DraftMasks::start: end id " + std::to_string(end) + " outside the mask");
        }
    }
    const auto is_end = [&](std::int32_t id) { return std::find(end_ids.begin(), end_ids.end(), id) != end_ids.end(); };
    matchers_.clear();
    matchers_.push_back(matcher);
    for (const std::int32_t d : drafts) {
        grammar::Matcher next = matchers_.back();
        if (!is_end(d) && !next.accept(d)) {
            break;
        }
        matchers_.push_back(std::move(next));
    }
    ends_.assign(end_ids.begin(), end_ids.end());
    rows_ = drafts.size() + 1;
    error_ = nullptr;
    const host::ThreadPool::Phase phase{.n_tasks = matchers_.size(), .fn = &DraftMasks::task, .ctx = this};
    pool_.start(std::span(&phase, 1), 0);
    in_flight_ = true;
}

void DraftMasks::task(void* self, std::size_t row, int /*worker*/) {
    auto& m = *static_cast<DraftMasks*>(self);
    try {
        row_mask(m.matchers_[row], m.ends_, std::span(m.bits_).subspan(row * m.words_, m.words_));
    } catch (...) {
        const std::scoped_lock lock(m.error_mutex_);
        if (!m.error_) {
            m.error_ = std::current_exception();
        }
    }
}

std::span<const std::uint64_t> DraftMasks::join() {
    if (!in_flight_) {
        throw std::logic_error("DraftMasks::join: no window started");
    }
    pool_.wait();
    in_flight_ = false;
    if (error_) {
        std::rethrow_exception(std::exchange(error_, nullptr));
    }
    const std::span<std::uint64_t> all = std::span(bits_).first(rows_ * words_);
    const std::span<const std::uint64_t> last = all.subspan((matchers_.size() - 1) * words_, words_);
    for (std::size_t r = matchers_.size(); r < rows_; ++r) {
        std::copy(last.begin(), last.end(), all.begin() + static_cast<std::ptrdiff_t>(r * words_));
    }
    return all;
}

}  // namespace ttiom::engine::detail
