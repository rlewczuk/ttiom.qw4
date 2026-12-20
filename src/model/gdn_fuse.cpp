// SPDX-License-Identifier: Apache-2.0

#include "model/gdn_fuse.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

#include "ttiom/dense/step.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::string_view kKey = "qwen4.gdn_fuse";
constexpr std::array<std::string_view, 3> kParts = {"proj", "gates", "norm"};

// The key's own grammar (GdnFuse::parse allows repeats): distinct parts of kParts, "" none.
void check(std::string_view value) {
    std::array<bool, kParts.size()> seen{};
    for (std::size_t at = 0; !value.empty();) {
        const std::size_t comma = std::min(value.find(',', at), value.size());
        const auto it = std::find(kParts.begin(), kParts.end(), value.substr(at, comma - at));
        if (it == kParts.end() || seen.at(it - kParts.begin())) {
            throw std::invalid_argument(
                std::string(kKey) + ": \"" + std::string(value) +
                "\" is not a comma list of distinct parts of proj, gates, norm");
        }
        seen.at(it - kParts.begin()) = true;
        if (comma == value.size()) {
            break;
        }
        at = comma + 1;
    }
}

}  // namespace

GdnFuse gdn_fuse(const dense::Config& config) {
    check(config.gdn_fuse);
    return GdnFuse::parse(config.gdn_fuse);
}

}  // namespace ttiom::models::qwen4
