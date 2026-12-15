// SPDX-License-Identifier: Apache-2.0

#include <stdexcept>
#include <string>
#include <unordered_set>

#include "ttiom/ops/gdn_step.hpp"

namespace ttiom::ops {

std::array<std::uint32_t, kGdnTableWords> gdn_step_table(std::span<const GdnPart> parts, int sets) {
    if (parts.size() > static_cast<std::size_t>(kGdnMaxParts)) {
        throw std::invalid_argument(
            "gdn_step_table: " + std::to_string(parts.size()) + " parts, at most " + std::to_string(kGdnMaxParts));
    }
    std::array<std::uint32_t, kGdnTableWords> table{};
    std::uint32_t taken = 0;  // step rows of the parts so far, one bit per row
    std::unordered_set<std::uint32_t> named;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const GdnPart& p = parts[i];
        const auto fail = [i](const std::string& why) {
            throw std::invalid_argument("gdn_step_table: part " + std::to_string(i) + ": " + why);
        };
        constexpr auto kRows = static_cast<std::uint32_t>(kGdnRows);
        if (p.rows == 0 || p.rows > kRows) {
            fail("rows " + std::to_string(p.rows) + " not in 1 .. 32");
        }
        if (p.first_row > kRows - p.rows) {  // first_row + rows > 32, without u32 wrap
            fail("rows " + std::to_string(p.first_row) + " + " + std::to_string(p.rows) + " past row 32");
        }
        if (sets <= 0 || p.set >= static_cast<std::uint32_t>(sets)) {
            fail("set " + std::to_string(p.set) + " not below sets " + std::to_string(sets));
        }
        if (p.commit > p.rows) {
            fail("commit " + std::to_string(p.commit) + " > rows " + std::to_string(p.rows));
        }
        const std::uint32_t mask = (p.rows == kRows ? ~0U : ((1U << p.rows) - 1U)) << p.first_row;
        if ((taken & mask) != 0) {
            fail("rows overlap an earlier part");
        }
        taken |= mask;
        if (!named.insert(p.set).second) {
            fail("set " + std::to_string(p.set) + " repeated");
        }
        const bool has_slot = p.slot != kGdnNoSlot;
        if (has_slot) {
            if (p.commit > 0) {
                fail("slot " + std::to_string(p.slot) + " with commit " + std::to_string(p.commit) + " > 0");
            }
            if (p.rows > static_cast<std::uint32_t>(sets) || p.slot > static_cast<std::uint32_t>(sets) - p.rows) {
                fail(
                    "slot range " + std::to_string(p.slot) + " + " + std::to_string(p.rows) + " past sets " +
                    std::to_string(sets));
            }
        }
        for (std::size_t j = 0; j < i; ++j) {
            const GdnPart& prev = parts[j];
            if (prev.slot != kGdnNoSlot && p.set >= prev.slot && p.set < prev.slot + prev.rows) {
                fail("set " + std::to_string(p.set) + " in part " + std::to_string(j) + "'s slot range");
            }
            if (has_slot) {
                if (prev.set >= p.slot && prev.set < p.slot + p.rows) {
                    fail("slot range holds part " + std::to_string(j) + "'s set " + std::to_string(prev.set));
                }
                if (prev.slot != kGdnNoSlot && p.slot < prev.slot + prev.rows && prev.slot < p.slot + p.rows) {
                    fail("slot range overlaps part " + std::to_string(j) + "'s slot range");
                }
            }
        }
        table[4 * i] = p.set;
        table[4 * i + 1] = p.first_row;
        table[4 * i + 2] = p.rows;
        table[4 * i + 3] = p.commit;
        table[4 * kGdnMaxParts + i] = has_slot ? p.slot + 1 : 0;
    }
    return table;
}

}  // namespace ttiom::ops
