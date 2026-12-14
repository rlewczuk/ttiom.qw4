// SPDX-License-Identifier: Apache-2.0

#include "models/qwen4/fp32.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

#include "ttiom/dense/step.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::string_view kKey = "qwen4.fp32";
constexpr std::array<std::string_view, 4> kParts = {"hc", "qsa", "indexer", "router"};

// The key's own grammar (Precision::parse allows repeats): distinct parts of kParts, "" none.
void check(std::string_view value) {
    std::array<bool, kParts.size()> seen{};
    for (std::size_t at = 0; !value.empty();) {
        const std::size_t comma = std::min(value.find(',', at), value.size());
        const auto it = std::find(kParts.begin(), kParts.end(), value.substr(at, comma - at));
        if (it == kParts.end() || seen.at(it - kParts.begin())) {
            throw std::invalid_argument(
                std::string(kKey) + ": \"" + std::string(value) +
                "\" is not a comma list of distinct parts of hc, qsa, indexer, router");
        }
        seen.at(it - kParts.begin()) = true;
        if (comma == value.size()) {
            break;
        }
        at = comma + 1;
    }
}

}  // namespace

Precision fp32(const dense::Config& config) {
    check(config.fp32);
    return Precision::parse(config.fp32);
}

}  // namespace ttiom::models::qwen4
