// SPDX-License-Identifier: Apache-2.0

// Qwen's GDN 32-row stage fusion toggles (015-QW4-PERF/GDN-WIRE): each part enables one fused component on the 32-row
// decode path, leaving the split path intact when unset.

#pragma once

#include <string>
#include <string_view>

namespace ttiom::models::qwen4 {

struct GdnFuse {
    bool proj = false;   // ops::gdn_proj fused qkv + z + a + b projection with DRAM-sharded qkv (Reordered vs "")
    bool gates = false;  // ops::gdn_step GdnGates fold (Exact)
    bool norm = false;   // ops::gdn_step GdnNorm fold + pre-sharded out_proj (Reordered)

    // A comma-separated list of the parts set, e.g. "proj,norm"; "" sets none; repeats are allowed. An unknown (or
    // empty) part throws std::invalid_argument naming it.
    static GdnFuse parse(std::string_view text);
    // The parts set, comma-joined in canonical order proj, gates, norm; "" for none. parse(str()) == *this.
    std::string str() const;
    // The non-Exact parts set, comma-joined in canonical order; "" when only Exact parts (or none) are set.
    std::string non_exact_str() const;

    bool operator==(const GdnFuse&) const = default;
};

}  // namespace ttiom::models::qwen4
