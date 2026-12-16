// SPDX-License-Identifier: Apache-2.0

// Qwen4's Prompt Cache layout and reach rule: the shared engine sizes, slices and cuts through a concrete KvPolicy
// (device format 2/3 or --fake-backend 16-B FakeCells) and asks KvReachRule which R a Session still reaches.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ttiom::engine {

struct FakeCell {  // one 16-B row of the fake's payloads
    std::uint64_t tag;
    std::int64_t position;  // the digest's position; < 0: a row of zeros
};

// The bytes of a Session's KV as the Prompt Cache stores them: rows payloads and the point at R.
// Device mode (format 2/3 without Drafter, 4/5 with Drafter) uses Qwen4's kv_layout sizes; fake mode uses 16-B
// FakeCell payloads at format 2 (without Drafter) or 4 (with Drafter).
// Both align rows to 32-position groups and are readable only at the Session's current position.
class KvPolicy {
public:
    static constexpr std::int64_t kRowAlign = 32;
    static constexpr std::size_t kFakeCellBytes = 16;
    static constexpr std::size_t kFakeGroupBytes = 10 * (32 + 8) * kFakeCellBytes;         // 6,400
    static constexpr std::size_t kFakeDrafterGroupBytes = 11 * (32 + 8) * kFakeCellBytes;  // 7,040
    static constexpr std::size_t kFakePointCells = 41;
    static constexpr std::size_t kFakeDrafterPointCells = 43;

    static KvPolicy device(std::uint32_t format);  // 2..5, else std::invalid_argument
    static KvPolicy fake(bool drafter = false);

    std::uint32_t format() const { return format_; }      // kv_format, part of the namespace key
    std::int64_t row_align() const { return kRowAlign; }  // a rows payload starts at a multiple of it
    bool is_fake() const { return fake_; }
    // Rows [first, end), first aligned; std::invalid_argument for first < 0 or first > end.
    std::size_t rows_bytes(std::int64_t first, std::int64_t end) const;
    // Rows [first, end) out of `rows`, rows [begin, end) (begin and first aligned, begin <= first <= end);
    // std::invalid_argument otherwise or for `rows` of other than rows_bytes(begin, end).
    std::vector<std::byte> slice_rows(
        std::int64_t begin, std::int64_t end, std::int64_t first, std::span<const std::byte> rows) const;
    // The point at R: the state at R the rows do not hold; std::invalid_argument for R < 0.
    std::size_t point_bytes(std::int64_t R) const;
    // Whether a Session at `position` can give the point at R (Qwen4: only at the position).
    bool readable(std::int64_t R, std::int64_t position) const { return R >= 0 && R == position; }

    // FakeBackend's 16-B FakeCell layouts (rows_bytes / 16 and point_bytes / 16).
    static std::vector<FakeCell> fake_row_cells(std::int64_t first, std::int64_t end, bool drafter = false);
    static std::vector<FakeCell> fake_point_cells(std::int64_t R, bool drafter = false);

private:
    KvPolicy(std::uint32_t format, bool fake) : format_(format), fake_(fake) {}

    std::uint32_t format_;
    bool fake_;
};

// Which R a Session's state still reaches, driven by a backend from its own calls. One entry per KV set;
// Step Thread only. Qwen4's state is readable only at the Session's current position, with source 0.
// A session outside the sets is std::invalid_argument.
class KvReachRule {
public:
    explicit KvReachRule(std::int32_t sets);  // std::invalid_argument for sets < 1
    void reset(int session);
    // One call of `rows` from the Session's position.
    void fed(int session, std::int64_t rows);
    // The Session resumed at R, from a point (with_point) or in place (R == position, else std::invalid_argument).
    void restored(int session, std::int64_t R, bool with_point);
    // The lowest R from which every R the policy finds readable up to the position is reachable.
    std::int64_t point_reach(int session) const;
    // Where the state at R is held (always 0 for Qwen4); std::invalid_argument unless R == position.
    std::uint32_t source(int session, std::int64_t R) const;

private:
    std::size_t index(int session) const;  // std::invalid_argument outside the sets
    std::int64_t& at(int session);
    std::int64_t at(int session) const;
    std::vector<std::int64_t> positions_;
};

}  // namespace ttiom::engine
