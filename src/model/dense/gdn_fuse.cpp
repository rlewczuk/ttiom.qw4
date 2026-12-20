// SPDX-License-Identifier: Apache-2.0

#include "model/dense/gdn_fuse.hpp"

#include <array>
#include <stdexcept>
#include <utility>

namespace ttiom::models::qwen4 {

namespace {

struct PartDef {
    std::string_view name;
    bool GdnFuse::* member;
    bool exact;
};

constexpr std::array<PartDef, 3> kParts{{
    {.name = "proj", .member = &GdnFuse::proj, .exact = false},
    {.name = "gates", .member = &GdnFuse::gates, .exact = true},
    {.name = "norm", .member = &GdnFuse::norm, .exact = false},
}};

}  // namespace

GdnFuse GdnFuse::parse(std::string_view text) {
    GdnFuse f;
    if (text.empty()) {
        return f;
    }
    while (true) {
        const std::size_t comma = text.find(',');
        const std::string_view part = text.substr(0, comma);
        bool found = false;
        for (const PartDef& p : kParts) {
            if (part == p.name) {
                f.*(p.member) = true;
                found = true;
            }
        }
        if (!found) {
            throw std::invalid_argument("qwen4 gdn_fuse: unknown part \"" + std::string(part) + "\"");
        }
        if (comma == std::string_view::npos) {
            return f;
        }
        text.remove_prefix(comma + 1);
    }
}

std::string GdnFuse::str() const {
    std::string out;
    for (const PartDef& p : kParts) {
        if (this->*(p.member)) {
            if (!out.empty()) {
                out += ',';
            }
            out += p.name;
        }
    }
    return out;
}

std::string GdnFuse::non_exact_str() const {
    std::string out;
    for (const PartDef& p : kParts) {
        if (!p.exact && this->*(p.member)) {
            if (!out.empty()) {
                out += ',';
            }
            out += p.name;
        }
    }
    return out;
}

}  // namespace ttiom::models::qwen4
