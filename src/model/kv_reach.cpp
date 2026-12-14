// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/kv_policy.hpp"

#include <stdexcept>
#include <string>

namespace ttiom::engine {

KvReachRule::KvReachRule(std::int32_t sets) : positions_(static_cast<std::size_t>(sets < 0 ? 0 : sets), 0) {
    if (sets < 1) {
        throw std::invalid_argument("KvReachRule: sets " + std::to_string(sets));
    }
}

std::size_t KvReachRule::index(int session) const {
    if (session < 0 || static_cast<std::size_t>(session) >= positions_.size()) {
        throw std::invalid_argument(
            "KvReachRule: session " + std::to_string(session) + " outside [0, " + std::to_string(positions_.size()) +
            ")");
    }
    return static_cast<std::size_t>(session);
}

std::int64_t& KvReachRule::at(int session) { return positions_[index(session)]; }

std::int64_t KvReachRule::at(int session) const { return positions_[index(session)]; }

void KvReachRule::reset(int session) { at(session) = 0; }

void KvReachRule::fed(int session, std::int64_t rows) { at(session) += rows; }

void KvReachRule::restored(int session, std::int64_t R, bool with_point) {
    std::int64_t& p = at(session);
    if (R < 0 || (!with_point && R != p)) {
        throw std::invalid_argument(
            "KvReachRule: an in-place restore at " + std::to_string(R) + ", position " + std::to_string(p));
    }
    p = R;
}

std::int64_t KvReachRule::point_reach(int session) const { return at(session); }

std::uint32_t KvReachRule::source(int session, std::int64_t R) const {
    if (R != at(session)) {
        throw std::invalid_argument(
            "KvReachRule: R " + std::to_string(R) + " is not the position " + std::to_string(at(session)));
    }
    return 0;
}

}  // namespace ttiom::engine
