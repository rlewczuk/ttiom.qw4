// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>

namespace ttiom::dense {

struct CatchUp {
    int session;
    int first_row, rows;                   // consecutive rows of the last 32-row Step, all of `session`
    std::span<const int32_t> next_tokens;  // `rows` ids: the token at each row's position + 1
    bool draft = false;                    // the last row also runs MoE and head: Draft 1, held for draft()
    // When true: `rows` must be 1 (`first_row` ignored); takes layer-39 input at position(session) - 1 from the
    // Session's pending row instead of the last Step's streams (valid after a chunk step, sweep, or another Session).
    bool from_pending = false;
};

class Drafter {
public:
    virtual ~Drafter() = default;
    // One Drafter step over every part (Σ rows ≤ 32): the Drafter's KV at the rows' positions from the last Step's
    // layer-39 streams. Valid until the next Step; a later catch_up of the same Session continues it.
    virtual void catch_up(std::span<const CatchUp>) = 0;
    // Drafts 1..k (1 ≤ k ≤ 31) of each Session whose last catch_up since the last Step had draft = true;
    // out: sessions.size() × k ids, Session-major. Steps 2..k run every listed Session in one Drafter step each.
    virtual void draft(std::span<const int> sessions, int k, std::span<int32_t> out) = 0;
};

}  // namespace ttiom::dense
