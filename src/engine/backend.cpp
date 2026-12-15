// SPDX-License-Identifier: Apache-2.0

// v1's Backend calls as wrappers on session 0 of the multi-session seam (002-ENGINE/BATCH/SCHEDULER).

#include "ttiom/engine/backend.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

namespace ttiom::engine {

void Backend::verify(std::span<const VerifyRow>, std::span<Verdict>) { throw std::logic_error("verify: no Drafter"); }

void Backend::commit(std::int32_t, std::int32_t) { throw std::logic_error("commit: no Drafter"); }

void Backend::draft(std::span<const DraftWant>, std::span<std::int32_t>) {
    throw std::logic_error("draft: no Drafter");
}

void Backend::read_rows(std::int32_t, std::int64_t, std::int64_t, std::span<std::byte>) {
    throw std::logic_error("read_rows: no KV I/O");
}

void Backend::write_rows(std::int32_t, std::int64_t, std::int64_t, std::span<const std::byte>) {
    throw std::logic_error("write_rows: no KV I/O");
}

void Backend::read_point(std::int32_t, std::int64_t, std::span<std::byte>) {
    throw std::logic_error("read_point: no KV I/O");
}

void Backend::restore(std::int32_t, std::int64_t, std::span<const std::int32_t>, std::span<const std::byte>) {
    throw std::logic_error("restore: no KV I/O");
}

bool Backend::prefill(std::span<const std::int32_t> ids, const Progress& progress) {
    if (ids.empty()) {
        throw std::invalid_argument("prefill: no ids");
    }
    const ModelInfo i = info();
    const auto n = static_cast<std::int64_t>(ids.size());
    if (position(0) + n > i.max_context) {
        throw std::invalid_argument(
            "prefill: position " + std::to_string(position(0)) + " + " + std::to_string(n) +
            " ids exceeds context_length " + std::to_string(i.max_context));
    }
    const auto chunk = static_cast<std::size_t>(i.chunk_tokens);
    for (std::size_t at = 0; at < ids.size(); at += chunk) {
        const std::size_t rows = std::min(chunk, ids.size() - at);
        prefill(0, ids.subspan(at, rows));
        if (progress && !progress()) {
            end_prompt(0, false, n);
            return false;
        }
    }
    end_prompt(0, true, n);
    return true;
}

void Backend::window(std::span<const std::int32_t> ids, std::span<float> logits) {
    if (ids.size() > 16) {
        throw std::invalid_argument("window: " + std::to_string(ids.size()) + " ids, more than 16");
    }
    const Part part{
        .session = 0, .kind = logits.empty() ? PartKind::decode : PartKind::score, .ids = ids, .logits = logits};
    window(std::span(&part, 1));
}

std::int32_t Backend::sample(const Sampling& s, std::uint64_t step) {
    const SampleRow row{.session = 0, .sampling = s, .step = step};
    std::int32_t id = 0;
    sample(std::span(&row, 1), std::span(&id, 1));
    return id;
}

}  // namespace ttiom::engine
