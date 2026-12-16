// SPDX-License-Identifier: Apache-2.0

// Qwen4's per-Session device state: one slot per state part, in the Restore Point's order
// (docs/architecture.md § 8.1.7), each filled by its owner in Recipe::load, and the KV I/O over them (kv_io.hpp).

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace ttiom::models::qwen4 {

class KvIo;

// One part's device state, sized for the Runtime's sets (the sessions plus the device Tier's).
class StatePart {
public:
    virtual ~StatePart() = default;
    virtual void reset(int session) = 0;  // the Session's empty sequence
    virtual std::size_t bytes_per_session() const = 0;
};

class SessionState {
public:
    SessionState();
    ~SessionState();

    // The parts, null until their owner fills them (Recipe::load), in the Restore Point's order.
    std::unique_ptr<StatePart> gdn;     // 007-QWEN4-35B/QWEN-STACK/GDN: the Recurrent State and the conv state
    std::unique_ptr<StatePart> engram;  // 007-QWEN4-35B/QWEN-STACK/ENGRAM: the conv history
    std::unique_ptr<StatePart> qsa;     // 007-QWEN4-35B/QWEN-STACK/QSA: K/V, pooled keys, index-key tails
    // 014-QW4-MTP/DRAFTER-PREFILL: per-Session pending layer-39 row ([4, 2048] fp32), allocated when a Drafter is set.
    std::unique_ptr<StatePart> drafter_pending;

    void reset(int session);                    // each filled part's
    void commit_verify(int session, int rows);  // switches GDN's live set to slot_base(session) + rows - 1
    std::size_t bytes_per_session() const;      // the filled parts' sum
    // Builds the KV I/O when all three parts are filled, so its form check runs at open; nothing to compile.
    void warm();

    // The KV I/O over the three parts, built on first use; std::logic_error naming a part that is not filled (a
    // recipe that loaded no GDN layer, no Engram hook or no QSA layer).
    KvIo& kv_io();

    // KvIo's checks first (std::invalid_argument), then its copies; `source` must be 0 (QwenReach's).
    void read_rows(int session, std::int64_t first, std::int64_t end, std::span<std::byte> out);
    void write_rows(int session, std::int64_t first, std::int64_t end, std::span<const std::byte> in);
    // R in [0, context_length]: the Session's current state (the reach rule has checked R = position).
    void read_point(int session, std::int64_t R, std::span<std::byte> out, std::uint32_t source);
    // Every check first (size, source, R). A point is written into the four parts (rows ≥ R left as they are); R = 0
    // is reset; an empty point is accepted only at R = position (nothing changes) or R = 0.
    void restore(
        int session, std::int64_t R, std::int64_t position, std::span<const std::byte> point, std::uint32_t source);

private:
    template <typename F>
    void each(F&& f) const;

    std::unique_ptr<KvIo> io_;
};

}  // namespace ttiom::models::qwen4
