// SPDX-License-Identifier: Apache-2.0

#include "dense/weights.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <future>
#include <iterator>
#include <stdexcept>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/dram_sharded.hpp"
#include "ttiom/dense/step.hpp"

namespace ttiom::dense {

std::string_view matrix_role_name(MatrixRole role) {
    switch (role) {
        case MatrixRole::Backbone: return "backbone";
        case MatrixRole::Drafter: return "drafter";
    }
    throw std::invalid_argument("dense plan: unknown matrix role");
}

std::string_view logical_format_name(LogicalFormat format) {
    switch (format) {
        case LogicalFormat::Bf16: return "bf16";
        case LogicalFormat::Fp32: return "fp32";
        case LogicalFormat::Bfp8B: return "bfp8_b";
        case LogicalFormat::Bfp4B: return "bfp4_b";
        case LogicalFormat::Q8Code: return "q8_code";
    }
    throw std::invalid_argument("dense plan: unknown logical format");
}

std::string_view storage_format_name(ttnn::DataType dtype) {
    switch (dtype) {
        case ttnn::DataType::BFLOAT16: return "bf16";
        case ttnn::DataType::FLOAT32: return "fp32";
        case ttnn::DataType::BFLOAT8_B: return "bfp8_b";
        case ttnn::DataType::BFLOAT4_B: return "bfp4_b";
        default: return "unknown";
    }
}

std::string_view fidelity_name(Fidelity fidelity) {
    switch (fidelity) {
        case Fidelity::HiFi4: return "hifi4";
        case Fidelity::HiFi2: return "hifi2";
        case Fidelity::LoFi: return "lofi";
    }
    throw std::invalid_argument("dense plan: unknown fidelity");
}

std::string_view k_order_name(KOrder order) {
    switch (order) {
        case KOrder::Standard: return "standard";
        case KOrder::Reordered: return "reordered";
    }
    throw std::invalid_argument("dense plan: unknown K order");
}

std::string_view layout_kind_name(LayoutKind kind) {
    switch (kind) {
        case LayoutKind::Interleaved: return "interleaved";
        case LayoutKind::WidthSharded: return "width_sharded";
        case LayoutKind::BankOrder: return "bank_order";
        case LayoutKind::FusedGrDown: return "fused_gr_down";
    }
    throw std::invalid_argument("dense plan: unknown layout");
}

namespace {

constexpr std::uint32_t kTile = 32;

std::uint32_t ceil_div(std::uint32_t a, std::uint32_t b) { return (a + b - 1U) / b; }

std::uint64_t tile_page_bytes(ttnn::DataType dtype) {
    switch (dtype) {
        case ttnn::DataType::BFLOAT16: return 32U * 32U * 2U;
        case ttnn::DataType::FLOAT32: return 32U * 32U * 4U;
        case ttnn::DataType::BFLOAT8_B: return 1088U;
        case ttnn::DataType::BFLOAT4_B: return 576U;
        default: throw std::invalid_argument("dense plan: unsupported storage dtype");
    }
}

LogicalFormat logical_for_storage(ttnn::DataType dtype) {
    switch (dtype) {
        case ttnn::DataType::BFLOAT16: return LogicalFormat::Bf16;
        case ttnn::DataType::FLOAT32: return LogicalFormat::Fp32;
        case ttnn::DataType::BFLOAT8_B: return LogicalFormat::Bfp8B;
        case ttnn::DataType::BFLOAT4_B: return LogicalFormat::Bfp4B;
        default: throw std::invalid_argument("dense plan: unsupported storage dtype");
    }
}

std::uint64_t useful_bytes(LogicalFormat format, std::uint32_t rows, std::uint32_t cols) {
    const std::uint64_t elements = std::uint64_t{rows} * cols;
    switch (format) {
        case LogicalFormat::Bf16: return elements * 2U;
        case LogicalFormat::Fp32: return elements * 4U;
        case LogicalFormat::Bfp8B: return elements;
        case LogicalFormat::Bfp4B: return (elements + 1U) / 2U;
        case LogicalFormat::Q8Code: return elements + (std::uint64_t{cols} * ceil_div(rows, kTile) * 2U);
    }
    throw std::invalid_argument("dense plan: unknown logical format");
}

bool family_lossy_capable(std::string_view family) {
    return std::find(std::begin(kDenseLossyFamilies), std::end(kDenseLossyFamilies), family) !=
           std::end(kDenseLossyFamilies);
}

bool family_format_policy_eligible(std::string_view family) {
    // Protected precisions (router, Engram, indexer, GDN a/b, norms, conv, stage constants) keep today's dtype.
    return family_lossy_capable(family) || family == "qsa_v";
}

bool is_auto_bfp8_source(gguf::Type type) {
    return type == gguf::Type::Q6_K || type == gguf::Type::Q5_K || type == gguf::Type::Q4_K ||
           type == gguf::Type::MXFP4;
}

std::string source_types_text(std::span<const MatrixSource> sources) {
    std::vector<std::string_view> seen;
    std::string out;
    for (const MatrixSource& source : sources) {
        const std::string_view name = gguf::type_name(source.type);
        if (std::find(seen.begin(), seen.end(), name) != seen.end()) {
            continue;
        }
        seen.push_back(name);
        out += (out.empty() ? "" : ",") + std::string(name);
    }
    return out;
}

// -1: no sources, 0: none match, 1: some match, 2: all match.
template <class Pred>
int source_match(std::span<const MatrixSource> sources, Pred pred) {
    if (sources.empty()) {
        return -1;
    }
    bool any = false, all = true;
    for (const MatrixSource& source : sources) {
        const bool match = pred(source.type);
        any = any || match;
        all = all && match;
    }
    return all ? 2 : any ? 1 : 0;
}

MatrixPlan base_plan(const MatrixRequest& request, const MatrixConstraints& constraints) {
    if (request.rows == 0U || request.cols == 0U) {
        throw std::invalid_argument(
            "dense plan: " + request.internal_name + " has zero dimension [" + std::to_string(request.rows) + ", " +
            std::to_string(request.cols) + "]");
    }
    MatrixPlan plan;
    plan.internal_name = request.internal_name;
    plan.role = request.role;
    plan.family = request.family;
    plan.storage = request.stage_dtype;
    plan.logical = logical_for_storage(request.stage_dtype);
    plan.fidelity = request.fidelity;
    plan.rows = request.rows;
    plan.cols = request.cols;
    plan.layout.kind = request.layout;
    plan.layout.k_order = KOrder::Standard;
    const std::uint64_t page = tile_page_bytes(request.stage_dtype);
    plan.useful_bytes = useful_bytes(plan.logical, request.rows, request.cols);

    const std::uint32_t banks = constraints.dram_banks;
    switch (request.layout) {
        case LayoutKind::Interleaved: {
            plan.layout.k_tiles = ceil_div(request.rows, kTile);
            plan.layout.n_tiles = ceil_div(request.cols, kTile);
            plan.layout.padded_rows = plan.layout.k_tiles * kTile;
            plan.layout.padded_cols = plan.layout.n_tiles * kTile;
            const std::uint64_t bytes = std::uint64_t{plan.layout.k_tiles} * plan.layout.n_tiles * page;
            plan.tile_bytes = plan.chunk_bytes = plan.bank_bytes = plan.padded_bytes = bytes;
            break;
        }
        case LayoutKind::WidthSharded: {
            if (constraints.readers == 0U || constraints.chunks == 0U || banks == 0U) {
                throw std::invalid_argument(
                    "dense plan: " + request.internal_name + " has no width-sharded table entry");
            }
            // The same tile and N rounding as ds::plan; the entry's padding, whole-tile and core-grid rules are
            // enforced where the upload job is built (Weights).
            const std::uint32_t kt = ceil_div(request.rows, kTile);
            const std::uint32_t nt = ceil_div(request.cols, kTile);
            const std::uint32_t unit = banks * constraints.readers;
            const std::uint32_t chunk = ceil_div(nt, constraints.chunks);
            const std::uint32_t chunk_tiles = ceil_div(chunk, unit) * unit;
            plan.layout.banks = banks;
            plan.layout.readers = constraints.readers;
            plan.layout.chunks = constraints.chunks;
            plan.layout.chunk_tiles = chunk_tiles;
            plan.layout.k_tiles = kt;
            plan.layout.n_tiles = nt;
            plan.layout.padded_rows = kt * kTile;
            plan.layout.padded_cols = constraints.chunks * chunk_tiles * kTile;
            plan.tile_bytes = std::uint64_t{kt} * nt * page;
            plan.chunk_bytes = std::uint64_t{kt} * constraints.chunks * chunk * page;
            plan.bank_bytes = plan.padded_bytes = std::uint64_t{kt} * constraints.chunks * chunk_tiles * page;
            break;
        }
        case LayoutKind::BankOrder: {
            if (banks == 0U || request.rows % kTile != 0U || request.cols % kTile != 0U) {
                throw std::invalid_argument(std::format(
                    "dense plan: {} shape [{}, {}] invalid for bank-order packing (banks={})",
                    request.internal_name,
                    request.rows,
                    request.cols,
                    banks));
            }
            const std::uint32_t kt = request.rows / kTile;
            const std::uint32_t nt = request.cols / kTile;
            const std::uint32_t nt_per_bank = ceil_div(nt, banks);
            plan.layout.banks = banks;
            plan.layout.k_tiles = kt;
            plan.layout.n_tiles = nt;
            plan.layout.nt_per_bank = nt_per_bank;
            plan.layout.chunk_tiles = nt_per_bank;
            plan.layout.padded_rows = request.rows;
            plan.layout.padded_cols = banks * nt_per_bank * kTile;
            plan.tile_bytes = std::uint64_t{kt} * nt * page;
            plan.chunk_bytes = plan.tile_bytes;
            plan.bank_bytes = plan.padded_bytes = std::uint64_t{kt} * banks * nt_per_bank * page;
            break;
        }
        case LayoutKind::FusedGrDown: {
            if (banks == 0U || request.rows % kTile != 0U || (request.rows / kTile) % banks != 0U) {
                throw std::invalid_argument(std::format(
                    "dense plan: {} K={} not divisible by 32*banks (banks={})",
                    request.internal_name,
                    request.rows,
                    banks));
            }
            const std::uint32_t kt = request.rows / kTile;
            const std::uint32_t nt = ceil_div(request.cols, kTile);
            plan.layout.banks = banks;
            plan.layout.k_tiles = kt;
            plan.layout.n_tiles = nt;
            plan.layout.padded_rows = request.rows;
            plan.layout.padded_cols = nt * kTile;
            plan.tile_bytes = plan.chunk_bytes = plan.bank_bytes = plan.padded_bytes = std::uint64_t{kt} * nt * page;
            break;
        }
    }
    plan.resolved = true;
    return plan;
}

using LossySelection = std::vector<bool>;

struct FidelityOverride {
    std::size_t index;
    Fidelity fidelity;
};

std::string dense_lossy_families_text() {
    std::string families;
    for (const auto f : kDenseLossyFamilies) {
        families += (families.empty() ? "" : ", ") + std::string(f);
    }
    return families;
}

std::string dense_fidelities_text() {
    std::string fidelities;
    for (const auto f : kDenseFidelities) {
        fidelities += (fidelities.empty() ? "" : ", ") + std::string(f);
    }
    return fidelities;
}

std::size_t dense_family_index(std::string_view family) {
    const auto it = std::find(std::begin(kDenseLossyFamilies), std::end(kDenseLossyFamilies), family);
    return it == std::end(kDenseLossyFamilies) ? std::size(kDenseLossyFamilies)
                                               : static_cast<std::size_t>(it - std::begin(kDenseLossyFamilies));
}

std::optional<Fidelity> fidelity_from_token(std::string_view token) {
    if (token == "hifi4") {
        return Fidelity::HiFi4;
    }
    if (token == "hifi2") {
        return Fidelity::HiFi2;
    }
    if (token == "lofi") {
        return Fidelity::LoFi;
    }
    return std::nullopt;
}

LossySelection parse_lossy_selection(std::string_view lossy) {
    std::vector<bool> seen(std::size(kDenseLossyFamilies), false);
    if (lossy.empty()) {
        return seen;
    }
    std::size_t at = 0;
    while (true) {
        const std::size_t comma = std::min(lossy.find(',', at), lossy.size());
        const std::string_view part = lossy.substr(at, comma - at);
        if (part.empty()) {
            throw std::invalid_argument("empty family entry");
        }
        const std::size_t index = dense_family_index(part);
        if (index == std::size(kDenseLossyFamilies)) {
            throw std::invalid_argument(
                "unknown family \"" + std::string(part) + "\" (" + dense_lossy_families_text() + ")");
        }
        if (seen[index]) {
            throw std::invalid_argument("family \"" + std::string(part) + "\" twice");
        }
        seen[index] = true;
        if (comma == lossy.size()) {
            break;
        }
        at = comma + 1;
    }
    return seen;
}

std::string format_lossy_selection(const LossySelection& seen) {
    std::string canonical;
    for (std::size_t i = 0; i < std::size(kDenseLossyFamilies); ++i) {
        if (seen[i]) {
            canonical += (canonical.empty() ? "" : ",") + std::string(kDenseLossyFamilies[i]);
        }
    }
    return canonical;
}

std::vector<FidelityOverride> parse_fidelity_selection(std::string_view text) {
    std::vector<bool> seen(std::size(kDenseLossyFamilies), false);
    std::vector<FidelityOverride> parsed;
    if (text.empty()) {
        return parsed;
    }
    const std::string vocab = "families " + dense_lossy_families_text() + "; fidelities " + dense_fidelities_text();
    std::size_t at = 0;
    while (true) {
        const std::size_t comma = std::min(text.find(',', at), text.size());
        const std::string item(text.substr(at, comma - at));
        const std::size_t eq = item.find('=');
        if (item.empty() || eq == std::string::npos || eq == 0U || eq + 1U == item.size() ||
            item.find('=', eq + 1U) != std::string::npos) {
            throw std::invalid_argument(
                "malformed entry \"" + item + "\": must be a comma list of distinct family=fidelity entries (" + vocab +
                ")");
        }
        const std::string family = item.substr(0, eq);
        const std::string token = item.substr(eq + 1U);
        const std::size_t index = dense_family_index(family);
        if (index == std::size(kDenseLossyFamilies)) {
            throw std::invalid_argument("unknown family \"" + family + "\" (" + dense_lossy_families_text() + ")");
        }
        if (seen[index]) {
            throw std::invalid_argument("family \"" + family + "\" twice");
        }
        const std::optional<Fidelity> fidelity = fidelity_from_token(token);
        if (!fidelity) {
            throw std::invalid_argument("unknown fidelity \"" + token + "\" (" + dense_fidelities_text() + ")");
        }
        if (family == "shared" && *fidelity != Fidelity::HiFi4) {
            throw std::invalid_argument("shared stays hifi4");
        }
        seen[index] = true;
        parsed.push_back({index, *fidelity});
        if (comma == text.size()) {
            break;
        }
        at = comma + 1;
    }
    std::sort(parsed.begin(), parsed.end(), [](const auto& a, const auto& b) { return a.index < b.index; });
    return parsed;
}

std::string format_fidelity_selection(std::span<const FidelityOverride> parsed) {
    std::string canonical;
    for (const auto& entry : parsed) {
        canonical += (canonical.empty() ? "" : ",") + std::string(kDenseLossyFamilies[entry.index]) + "=" +
                     std::string(fidelity_name(entry.fidelity));
    }
    return canonical;
}

void check_fidelity_subset(
    const LossySelection& selected, std::span<const FidelityOverride> overrides, std::string_view lossy) {
    for (const auto& entry : overrides) {
        if (!selected[entry.index]) {
            throw std::invalid_argument(
                std::string(kDenseLossyFamilies[entry.index]) + " is not in qwen4.dense_lossy (" + std::string(lossy) +
                ")");
        }
    }
}

}  // namespace

std::string canonical_dense_lossy(std::string_view lossy) {
    return format_lossy_selection(parse_lossy_selection(lossy));
}

std::string canonical_dense_lossy_fidelity(std::string_view lossy_fidelity) {
    return format_fidelity_selection(parse_fidelity_selection(lossy_fidelity));
}

void check_dense_lossy_fidelity_subset(std::string_view lossy, std::string_view lossy_fidelity) {
    check_fidelity_subset(parse_lossy_selection(lossy), parse_fidelity_selection(lossy_fidelity), lossy);
}

DensePolicy parse_dense_policy(
    bool stream,
    bool reordered,
    bool auto_bfp8,
    bool q8_codes,
    std::string_view lossy,
    std::string_view lossy_fidelity) {
    if (reordered && !stream) {
        throw std::invalid_argument("qwen4.dense_reordered: requires qwen4.dense_stream=true");
    }
    DensePolicy policy;
    policy.stream = stream;
    policy.reordered = reordered;
    policy.auto_bfp8 = auto_bfp8;
    policy.q8_codes = q8_codes;

    LossySelection selected;
    try {
        selected = parse_lossy_selection(lossy);
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(std::string("qwen4.dense_lossy: ") + e.what());
    }
    for (std::size_t i = 0; i < std::size(kDenseLossyFamilies); ++i) {
        if (selected[i]) {
            policy.lossy.emplace_back(kDenseLossyFamilies[i]);
        }
    }

    std::vector<FidelityOverride> overrides;
    try {
        overrides = parse_fidelity_selection(lossy_fidelity);
        check_fidelity_subset(selected, overrides, lossy);
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(std::string("qwen4.dense_lossy_fidelity: ") + e.what());
    }
    for (const auto& entry : overrides) {
        policy.lossy_fidelity.emplace_back(kDenseLossyFamilies[entry.index], entry.fidelity);
    }
    return policy;
}

bool DensePolicy::lossy_selected(std::string_view family) const {
    return std::find(lossy.begin(), lossy.end(), family) != lossy.end();
}

std::optional<Fidelity> DensePolicy::fidelity_override(std::string_view family) const {
    for (const auto& [name, fidelity] : lossy_fidelity) {
        if (name == family) {
            return fidelity;
        }
    }
    return std::nullopt;
}

MatrixPlan resolve_matrix_plan(
    const MatrixRequest& request, const DensePolicy& policy, const MatrixConstraints& constraints) {
    MatrixPlan plan = base_plan(request, constraints);
    std::vector<std::string> reasons;
    const auto reason = [&](std::string text) { reasons.push_back(std::move(text)); };

    if (policy.stream && request.stream_eligible) {
        // An existing bank-order layout (fused GR up) already satisfies the request; matrices outside
        // request.stream_eligible (non-whole-tile norms, conv taps, biases) are not request sites.
        if (plan.layout.kind != LayoutKind::BankOrder) {
            reason("qwen4.dense_stream: bank-order consumer unavailable");
        }
        if (policy.reordered) {
            reason("qwen4.dense_reordered: reordered K-order consumer unavailable");
        }
    }

    if (family_format_policy_eligible(request.family)) {
        const std::string mixed = "mixed source types (" + source_types_text(request.sources) + ")";
        if (policy.q8_codes) {
            const int match = source_match(request.sources, [](gguf::Type t) { return t == gguf::Type::Q8_0; });
            if (match == 2) {
                reason("qwen4.dense_q8_codes: Q8 code producer unavailable");
            } else if (match == 1) {
                reason("qwen4.dense_q8_codes: " + mixed);
            }
        }
        if (policy.auto_bfp8) {
            const int match = source_match(request.sources, is_auto_bfp8_source);
            if (match == 2) {
                reason("qwen4.dense_auto_bfp8: bfp8_b producer unavailable");
            } else if (match == 1) {
                reason("qwen4.dense_auto_bfp8: " + mixed);
            }
        }
        if (policy.lossy_selected(request.family)) {
            const int match = source_match(request.sources, [](gguf::Type t) { return t == gguf::Type::BF16; });
            if (match == 2) {
                reason(
                    std::string("qwen4.dense_lossy: ") + (request.family == "shared" ? "q8_code" : "bfp8_b") +
                    " producer unavailable");
            } else if (match == 1) {
                reason("qwen4.dense_lossy: " + mixed);
            }
        }
    }

    for (std::size_t i = 0; i < reasons.size(); ++i) {
        if (i > 0) {
            plan.fallback_reason += "; ";
        }
        plan.fallback_reason += reasons[i];
    }
    return plan;
}

void validate_matrix_plan(const MatrixPlan& plan) {
    const std::string who = "dense plan: " + (plan.internal_name.empty() ? "<unnamed>" : plan.internal_name) + ": ";
    if (!plan.resolved) {
        throw std::invalid_argument(who + "not resolved");
    }
    if (plan.internal_name.empty()) {
        throw std::invalid_argument(who + "empty internal name");
    }
    if (plan.rows == 0U || plan.cols == 0U) {
        throw std::invalid_argument(who + "zero dimension");
    }
    (void)matrix_role_name(plan.role);
    (void)logical_format_name(plan.logical);
    (void)fidelity_name(plan.fidelity);
    (void)k_order_name(plan.layout.k_order);
    (void)layout_kind_name(plan.layout.kind);
    const std::uint64_t page = tile_page_bytes(plan.storage);
    const auto invalid = [&](const std::string& detail) { throw std::invalid_argument(who + detail); };
    switch (plan.logical) {
        case LogicalFormat::Bf16:
            if (plan.storage != ttnn::DataType::BFLOAT16) {
                invalid("bf16 logical format needs BFLOAT16 storage");
            }
            break;
        case LogicalFormat::Fp32:
            if (plan.storage != ttnn::DataType::FLOAT32) {
                invalid("fp32 logical format needs FLOAT32 storage");
            }
            break;
        case LogicalFormat::Bfp8B:
        case LogicalFormat::Q8Code:
            if (plan.storage != ttnn::DataType::BFLOAT8_B) {
                invalid("bfp8_b/q8_code logical format needs BFLOAT8_B storage");
            }
            break;
        case LogicalFormat::Bfp4B:
            if (plan.storage != ttnn::DataType::BFLOAT4_B) {
                invalid("bfp4_b logical format needs BFLOAT4_B storage");
            }
            break;
    }
    if (plan.layout.kind == LayoutKind::WidthSharded) {
        if (plan.layout.banks == 0U || plan.layout.readers == 0U || plan.layout.chunks == 0U ||
            plan.layout.chunk_tiles == 0U ||
            plan.layout.chunk_tiles % (plan.layout.banks * plan.layout.readers) != 0U) {
            invalid("invalid width-sharded packing parameters");
        }
    } else if (plan.layout.kind == LayoutKind::BankOrder) {
        if (plan.layout.banks == 0U || plan.rows % kTile != 0U || plan.cols % kTile != 0U) {
            invalid("invalid bank-order packing parameters");
        }
    } else if (plan.layout.kind == LayoutKind::FusedGrDown) {
        if (plan.layout.banks == 0U || plan.rows % kTile != 0U || (plan.rows / kTile) % plan.layout.banks != 0U) {
            invalid("invalid fused GR down packing parameters");
        }
    }
    const std::uint32_t kt = plan.layout.kind == LayoutKind::BankOrder || plan.layout.kind == LayoutKind::FusedGrDown
                                 ? plan.rows / kTile
                                 : ceil_div(plan.rows, kTile);
    const std::uint32_t nt = plan.layout.kind == LayoutKind::BankOrder ? plan.cols / kTile : ceil_div(plan.cols, kTile);
    std::uint64_t tile = 0, chunk = 0, bank = 0, padded = 0;
    if (plan.layout.kind == LayoutKind::Interleaved) {
        if (plan.layout.k_tiles != kt || plan.layout.n_tiles != nt || plan.layout.padded_rows != kt * kTile ||
            plan.layout.padded_cols != nt * kTile || plan.layout.banks != 0U || plan.layout.readers != 0U ||
            plan.layout.chunks != 1U || plan.layout.chunk_tiles != 0U || plan.layout.nt_per_bank != 0U) {
            invalid("interleaved layout fields disagree with the logical dimensions");
        }
        tile = chunk = bank = padded = std::uint64_t{kt} * nt * page;
    } else if (plan.layout.kind == LayoutKind::WidthSharded) {
        const std::uint32_t chunk_min = ceil_div(nt, plan.layout.chunks);
        if (plan.layout.k_tiles != kt || plan.layout.n_tiles != nt || plan.layout.padded_rows != kt * kTile ||
            plan.layout.padded_cols != plan.layout.chunks * plan.layout.chunk_tiles * kTile ||
            plan.layout.nt_per_bank != 0U) {
            invalid("width-sharded layout fields disagree with the logical dimensions");
        }
        tile = std::uint64_t{kt} * nt * page;
        chunk = std::uint64_t{kt} * plan.layout.chunks * chunk_min * page;
        bank = padded = std::uint64_t{kt} * plan.layout.chunks * plan.layout.chunk_tiles * page;
    } else if (plan.layout.kind == LayoutKind::BankOrder) {
        const std::uint32_t nt_per_bank = ceil_div(nt, plan.layout.banks);
        if (plan.layout.k_tiles != kt || plan.layout.n_tiles != nt || plan.layout.padded_rows != plan.rows ||
            plan.layout.nt_per_bank != nt_per_bank || plan.layout.chunk_tiles != nt_per_bank ||
            plan.layout.padded_cols != plan.layout.banks * nt_per_bank * kTile || plan.layout.chunks != 1U ||
            plan.layout.readers != 0U) {
            invalid("bank-order layout fields disagree with the logical dimensions");
        }
        tile = chunk = std::uint64_t{kt} * nt * page;
        bank = padded = std::uint64_t{kt} * plan.layout.banks * nt_per_bank * page;
    } else {
        if (plan.layout.k_tiles != kt || plan.layout.n_tiles != nt || plan.layout.padded_rows != plan.rows ||
            plan.layout.padded_cols != nt * kTile || plan.layout.chunks != 1U || plan.layout.readers != 0U ||
            plan.layout.nt_per_bank != 0U || plan.layout.chunk_tiles != 0U) {
            invalid("fused GR down layout fields disagree with the logical dimensions");
        }
        tile = chunk = bank = padded = std::uint64_t{kt} * nt * page;
    }
    const std::uint64_t useful = useful_bytes(plan.logical, plan.rows, plan.cols);
    if (plan.useful_bytes != useful || plan.tile_bytes != tile || plan.chunk_bytes != chunk ||
        plan.bank_bytes != bank || plan.padded_bytes != padded) {
        invalid("byte totals disagree with the layout");
    }
    if (tile < useful || chunk < tile || bank < chunk) {
        invalid("byte stages are not monotonic");
    }
}

Checksum dense_plan_digest(std::span<const MatrixPlan> plans) {
    std::vector<const MatrixPlan*> sorted;
    sorted.reserve(plans.size());
    for (const MatrixPlan& plan : plans) {
        sorted.push_back(&plan);
    }
    std::sort(sorted.begin(), sorted.end(), [](const MatrixPlan* a, const MatrixPlan* b) {
        return a->internal_name < b->internal_name;
    });
    std::vector<std::byte> bytes;
    const auto u32 = [&](std::uint32_t value) {
        for (unsigned shift = 0; shift < 32; shift += 8) {
            bytes.push_back(static_cast<std::byte>((value >> shift) & 0xFFU));
        }
    };
    const auto token = [&](std::string_view text) {
        u32(static_cast<std::uint32_t>(text.size()));
        for (const char c : text) {
            bytes.push_back(static_cast<std::byte>(c));
        }
    };
    u32(static_cast<std::uint32_t>(sorted.size()));
    for (const MatrixPlan* plan : sorted) {
        token(plan->internal_name);
        token(logical_format_name(plan->logical));
        token(layout_kind_name(plan->layout.kind));
        u32(plan->layout.banks);
        u32(plan->layout.readers);
        u32(plan->layout.chunks);
        u32(plan->layout.chunk_tiles);
        u32(plan->layout.k_tiles);
        u32(plan->layout.n_tiles);
        u32(plan->layout.nt_per_bank);
        u32(plan->layout.padded_rows);
        u32(plan->layout.padded_cols);
        token(k_order_name(plan->layout.k_order));
        token(fidelity_name(plan->fidelity));
    }
    return xxh3_128(bytes);
}

namespace {

tt::tt_metal::TensorSpec tile_spec(
    const ttnn::Shape& shape, ttnn::DataType dtype, const tt::tt_metal::MemoryConfig& memory = {}) {
    return tt::tt_metal::TensorSpec(
        shape, tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), memory));
}

}  // namespace

std::optional<std::pair<int, std::string_view>> pack_layer(std::string_view name) {
    constexpr std::string_view prefix = "layers.";
    if (!name.starts_with(prefix)) {
        return std::nullopt;
    }
    int layer = -1;
    const char* first = name.data() + prefix.size();
    const auto [end, ec] = std::from_chars(first, name.data() + name.size(), layer);
    if (ec != std::errc{} || end == first || end == name.data() + name.size() || *end != '.') {
        return std::nullopt;
    }
    return std::pair{layer, std::string_view(end + 1, name.data() + name.size() - (end + 1))};
}

namespace {

// The internal name's table key: without "layers.L.".
std::string_view table_name(std::string_view name) {
    const auto layer = pack_layer(name);
    return layer ? layer->second : name;
}

struct GgufJob {
    const GgufTensorSpec* spec;
    std::uint32_t first_col;
    std::uint32_t padded_cols;
    tt::tt_metal::TensorSpec device_spec;
};

void validate_gguf_spec(const GgufTensorSpec& s) {
    if (s.rows == 0U || s.cols == 0U) {
        throw std::invalid_argument("upload_gguf: " + s.internal_name + " has zero dimension");
    }
    if (s.dtype != ttnn::DataType::BFLOAT16 && s.dtype != ttnn::DataType::FLOAT32 &&
        s.dtype != ttnn::DataType::BFLOAT8_B && s.dtype != ttnn::DataType::BFLOAT4_B) {
        throw std::invalid_argument(
            "upload_gguf: " + s.internal_name + " must be BFLOAT16, FLOAT32, BFLOAT8_B, or BFLOAT4_B");
    }
    if (!s.produce_pages) {
        throw std::invalid_argument("upload_gguf: " + s.internal_name + " has no page producer");
    }
    if (s.plan.resolved) {
        validate_matrix_plan(s.plan);
        const std::string who = "upload_gguf: " + s.internal_name + ": ";
        if (s.plan.internal_name != s.internal_name) {
            throw std::invalid_argument(who + "plan names " + s.plan.internal_name);
        }
        if (s.plan.storage != s.dtype) {
            throw std::invalid_argument(who + "plan storage dtype disagrees with the spec");
        }
        if (s.plan.rows != s.rows) {
            throw std::invalid_argument(who + "plan rows disagree with the spec");
        }
        if (s.plan.layout.kind == LayoutKind::FusedGrDown) {
            if (s.cols != s.plan.layout.padded_cols) {
                throw std::invalid_argument(who + "plan padded columns disagree with the spec");
            }
        } else if (s.cols != s.plan.cols) {
            throw std::invalid_argument(who + "plan columns disagree with the spec");
        }
    }
}

MatrixPlan resolve_spec_plan(const GgufTensorSpec& spec, const ds::Device& facts, std::span<const ds::Entry> table) {
    if (spec.plan.resolved) {
        return spec.plan;
    }
    if (spec.device_spec) {
        throw std::invalid_argument(
            "upload_gguf: " + spec.internal_name + " has a custom device spec but no resolved plan");
    }
    MatrixRequest req;
    req.internal_name = spec.internal_name;
    req.rows = spec.rows;
    req.cols = spec.cols;
    req.stage_dtype = spec.dtype;
    req.fidelity = spec.dtype == ttnn::DataType::BFLOAT8_B   ? Fidelity::HiFi2
                   : spec.dtype == ttnn::DataType::BFLOAT4_B ? Fidelity::LoFi
                                                             : Fidelity::HiFi4;
    MatrixConstraints constraints;
    constraints.dram_banks = facts.banks;
    constraints.dram_cores = facts.cores;
    if (const ds::Entry* e = ds::entry(table, table_name(spec.internal_name)); e != nullptr && e->readers > 0U) {
        constraints.readers = e->readers;
        constraints.chunks = e->chunks;
        constraints.out = e->out;
        constraints.pads = e->pads;
        req.layout = LayoutKind::WidthSharded;
    } else {
        req.layout = LayoutKind::Interleaved;
    }
    MatrixPlan plan = resolve_matrix_plan(req, DensePolicy{}, constraints);
    validate_matrix_plan(plan);
    return plan;
}

void check_plan_against_device_spec(
    const GgufTensorSpec& spec, const MatrixPlan& plan, const tt::tt_metal::TensorSpec& dev, std::uint32_t chunks) {
    const std::string who = "upload_gguf: " + spec.internal_name + ": ";
    const auto fail = [&](std::string_view detail) { throw std::invalid_argument(who + std::string(detail)); };
    if (dev.data_type() != spec.dtype || plan.storage != spec.dtype) {
        fail("dtype disagrees with the plan");
    }
    if (chunks != plan.layout.chunks) {
        fail("chunk count disagrees with the plan");
    }
    if (dev.compute_packed_buffer_size_bytes() * chunks != plan.padded_bytes) {
        fail("packed bytes disagree with the plan");
    }
    const auto& shape = dev.logical_shape();
    const auto& mc = dev.memory_config();
    const auto check_sharded = [&](const std::uint32_t rows,
                                   const std::uint32_t cols,
                                   const std::uint32_t shard_rows,
                                   const std::uint32_t shard_cols) {
        if (!mc.is_sharded() || !mc.is_dram() ||
            mc.memory_layout() != tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED) {
            fail("memory layout is not width-sharded DRAM");
        }
        const auto& ss = mc.shard_spec();
        if (!ss || ss->grid.num_cores() != plan.layout.banks) {
            fail("DRAM bank count disagrees with the plan");
        }
        if (ss->shape[0] != shard_rows || ss->shape[1] != shard_cols) {
            fail("shard shape disagrees with the plan");
        }
        if (shape[-2] != rows || shape[-1] != cols) {
            fail("logical shape disagrees with the plan");
        }
    };
    switch (plan.layout.kind) {
        case LayoutKind::Interleaved:
            if (chunks != 1U || mc.is_sharded()) {
                fail("interleaved layout disagrees with the plan");
            }
            if (shape[-2] != spec.rows || shape[-1] != spec.cols) {
                fail("logical shape disagrees with the plan");
            }
            break;
        case LayoutKind::WidthSharded: {
            const std::uint32_t chunk_cols = plan.layout.chunk_tiles * kTile;
            const std::uint32_t shard_tiles = plan.layout.chunk_tiles / plan.layout.banks;
            check_sharded(spec.rows, chunk_cols, spec.rows, shard_tiles * kTile);
            break;
        }
        case LayoutKind::BankOrder:
            check_sharded(
                plan.layout.nt_per_bank * kTile,
                plan.layout.banks * spec.rows,
                plan.layout.nt_per_bank * kTile,
                spec.rows);
            break;
        case LayoutKind::FusedGrDown:
            check_sharded(spec.cols, spec.rows, spec.cols, spec.rows / plan.layout.banks);
            break;
    }
}

std::vector<ttnn::Tensor> upload_gguf_jobs(
    ttnn::MeshDevice& device, const GgufSet& set, std::span<const GgufJob> jobs) {
    std::vector<ttnn::Tensor> out;
    out.reserve(jobs.size());
    if (jobs.empty()) {
        return out;
    }
    // Double-buffered host prep (SSD read + dequant + transform + tilize) overlapped with CQ0 upload.
    // `bufs` is declared before `next` so `next`'s destructor always joins any in-flight prep before `bufs` goes.
    std::array<std::vector<std::byte>, 2> bufs;
    const auto prepare = [&](std::size_t k) {
        return std::async(std::launch::async, [&set, job = jobs[k], &buf = bufs[k % 2]] {
            job.spec->produce_pages(set, job.first_col, job.padded_cols, buf);
        });
    };
    auto& queue = device.mesh_command_queue(0);
    std::future<void> next = prepare(0);
    for (std::size_t k = 0; k < jobs.size(); ++k) {
        next.get();
        const std::vector<std::byte>& pages = bufs[k % 2];
        const std::uint64_t expected = jobs[k].device_spec.compute_packed_buffer_size_bytes();
        if (pages.size() != expected) {
            throw std::invalid_argument(
                "upload_gguf: " + jobs[k].spec->internal_name + ": produced " + std::to_string(pages.size()) +
                " B, expected " + std::to_string(expected) + " B");
        }
        if (k + 1 < jobs.size()) {
            next = prepare(k + 1);
        }
        out.push_back(ttnn::create_device_tensor(jobs[k].device_spec, &device));
        ttnn::copy_to_device(queue, pages.data(), out.back(), std::nullopt);
        tt::tt_metal::distributed::Finish(queue);  // keep pages alive until DMA completes
    }
    return out;
}

}  // namespace

std::vector<ttnn::Tensor> upload_sharded(
    ttnn::MeshDevice& device, const GgufSet& set, std::span<const ds::Entry> table, const GgufTensorSpec& spec) {
    validate_gguf_spec(spec);
    const ds::Device facts = ds::device_facts(device);
    const MatrixPlan plan = resolve_spec_plan(spec, facts, table);
    const ds::Entry* e = ds::entry(table, table_name(spec.internal_name));
    if (e == nullptr || e->readers == 0U) {
        throw std::invalid_argument(
            "upload_sharded: " + spec.internal_name + " is not a width-sharded weight of the table");
    }
    if (plan.layout.kind != LayoutKind::WidthSharded) {
        throw std::invalid_argument("upload_sharded: " + spec.internal_name + ": plan layout is not width-sharded");
    }
    const ds::Plan p = ds::plan(*e, spec.rows, spec.cols, facts, spec.dtype);
    const tt::tt_metal::MemoryConfig mc = ds::weight_memory_config(p, device);
    const std::uint32_t chunk_cols = p.chunk_tiles * 32U;
    const tt::tt_metal::TensorSpec dev_spec = tile_spec(ttnn::Shape({spec.rows, chunk_cols}), spec.dtype, mc);
    check_plan_against_device_spec(spec, plan, dev_spec, p.chunks);
    std::vector<GgufJob> jobs;
    jobs.reserve(p.chunks);
    for (std::uint32_t c = 0; c < p.chunks; ++c) {
        jobs.push_back(
            GgufJob{.spec = &spec, .first_col = c * chunk_cols, .padded_cols = chunk_cols, .device_spec = dev_spec});
    }
    return upload_gguf_jobs(device, set, jobs);
}

Weights::Weights(
    ttnn::MeshDevice& device,
    const GgufSet& set,
    std::span<const ds::Entry> table,
    const GgufUploadPlan& plan,
    const std::optional<std::vector<int>>& layers,
    bool top) :
    top_names_(plan.top) {
    const ds::Device facts = ds::device_facts(device);
    struct Target {
        std::string name;
        std::size_t job_begin;
        std::uint32_t chunks;
    };
    std::vector<GgufJob> jobs;
    std::vector<Target> targets;
    for (const GgufTensorSpec& spec : plan.tensors) {
        if (spec.layer >= 0) {
            ++layer_counts_[spec.layer].first;
        }
        if ((spec.layer < 0 && !top) ||
            (spec.layer >= 0 && layers && std::find(layers->begin(), layers->end(), spec.layer) == layers->end())) {
            continue;
        }
        if (spec.layer >= 0) {
            ++layer_counts_[spec.layer].second;
        }
        validate_gguf_spec(spec);
        const MatrixPlan plan = resolve_spec_plan(spec, facts, table);
        if (plan_index_.contains(spec.internal_name)) {
            throw std::invalid_argument("upload_gguf: duplicate matrix " + spec.internal_name);
        }
        const std::size_t job_begin = jobs.size();
        if (spec.device_spec) {
            if (plan.layout.kind != LayoutKind::BankOrder && plan.layout.kind != LayoutKind::FusedGrDown) {
                throw std::invalid_argument(
                    "upload_gguf: " + spec.internal_name + ": custom device spec plan is not fused");
            }
            const tt::tt_metal::TensorSpec dev_spec = spec.device_spec(device);
            check_plan_against_device_spec(spec, plan, dev_spec, 1U);
            jobs.push_back(GgufJob{.spec = &spec, .first_col = 0U, .padded_cols = spec.cols, .device_spec = dev_spec});
            targets.push_back(Target{.name = spec.internal_name, .job_begin = job_begin, .chunks = 1U});
        } else if (const ds::Entry* e = ds::entry(table, table_name(spec.internal_name));
                   e != nullptr && e->readers > 0U) {
            if (plan.layout.kind != LayoutKind::WidthSharded) {
                throw std::invalid_argument(
                    "upload_gguf: " + spec.internal_name + ": plan layout is not width-sharded");
            }
            const ds::Plan p = ds::plan(*e, spec.rows, spec.cols, facts, spec.dtype);
            const tt::tt_metal::MemoryConfig mc = ds::weight_memory_config(p, device);
            const std::uint32_t chunk_cols = p.chunk_tiles * 32U;
            const tt::tt_metal::TensorSpec dev_spec = tile_spec(ttnn::Shape({spec.rows, chunk_cols}), spec.dtype, mc);
            check_plan_against_device_spec(spec, plan, dev_spec, p.chunks);
            for (std::uint32_t c = 0; c < p.chunks; ++c) {
                jobs.push_back(GgufJob{
                    .spec = &spec, .first_col = c * chunk_cols, .padded_cols = chunk_cols, .device_spec = dev_spec});
            }
            targets.push_back(Target{.name = spec.internal_name, .job_begin = job_begin, .chunks = p.chunks});
        } else {
            if (plan.layout.kind != LayoutKind::Interleaved) {
                throw std::invalid_argument("upload_gguf: " + spec.internal_name + ": plan layout is not interleaved");
            }
            const tt::tt_metal::TensorSpec dev_spec = tile_spec(ttnn::Shape({spec.rows, spec.cols}), spec.dtype);
            check_plan_against_device_spec(spec, plan, dev_spec, 1U);
            jobs.push_back(GgufJob{.spec = &spec, .first_col = 0U, .padded_cols = spec.cols, .device_spec = dev_spec});
            targets.push_back(Target{.name = spec.internal_name, .job_begin = job_begin, .chunks = 1U});
        }
        plan_index_.emplace(spec.internal_name, plans_.size());
        plans_.push_back(plan);
    }
    std::vector<ttnn::Tensor> uploaded = upload_gguf_jobs(device, set, jobs);
    for (const Target& t : targets) {
        if (t.chunks > 1U) {
            std::vector<ttnn::Tensor> parts;
            parts.reserve(t.chunks);
            for (std::uint32_t c = 0; c < t.chunks; ++c) {
                parts.push_back(std::move(uploaded[t.job_begin + c]));
            }
            chunks_.emplace(t.name, std::move(parts));
        } else {
            tensors_.emplace(t.name, std::move(uploaded[t.job_begin]));
        }
    }
}

bool Weights::has_layer(int layer) const {
    const auto it = layer_counts_.find(layer);
    return it != layer_counts_.end() && it->second.first > 0 && it->second.second == it->second.first;
}

const MatrixPlan& Weights::plan(std::string_view internal_name) const {
    const auto it = plan_index_.find(internal_name);
    if (it == plan_index_.end()) {
        throw std::out_of_range("weights: no plan for " + std::string(internal_name));
    }
    return plans_[it->second];
}

bool Weights::has_top() const {
    return std::all_of(top_names_.begin(), top_names_.end(), [&](const std::string& name) {
        return tensors_.contains(name) || chunks_.contains(name);
    });
}

const ttnn::Tensor& Weights::find(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::out_of_range(
            "weights: no tensor " + name + (chunks_.contains(name) ? " (uploaded in chunks: top_chunks)" : ""));
    }
    return it->second;
}

const ttnn::Tensor& Weights::at(int layer, std::string_view name) const {
    return find("layers." + std::to_string(layer) + "." + std::string(name));
}

const ttnn::Tensor& Weights::top(std::string_view name) const { return find(std::string(name)); }

std::span<const ttnn::Tensor> Weights::top_chunks(std::string_view name) const {
    const auto it = chunks_.find(name);
    if (it == chunks_.end()) {
        throw std::out_of_range("weights: no chunked tensor " + std::string(name));
    }
    return it->second;
}

}  // namespace ttiom::dense
