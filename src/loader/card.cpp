// SPDX-License-Identifier: Apache-2.0

#include "ttiom/loader/card.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>

#include "ttiom/loader/gguf_set.hpp"

namespace ttiom {

namespace {

using json = nlohmann::json;

std::uint64_t checked_mul_u64(std::uint64_t a, std::uint64_t b, std::string_view what) {
    std::uint64_t out = 0;
    if (__builtin_mul_overflow(a, b, &out)) {
        throw std::runtime_error(std::format("integer overflow computing {}", what));
    }
    return out;
}

std::uint64_t checked_add_u64(std::uint64_t a, std::uint64_t b, std::string_view what) {
    std::uint64_t out = 0;
    if (__builtin_add_overflow(a, b, &out)) {
        throw std::runtime_error(std::format("integer overflow computing {}", what));
    }
    return out;
}

std::uint64_t checked_align_up(std::uint64_t n, std::uint64_t alignment, std::string_view what) {
    if (alignment == 0) {
        throw std::runtime_error(std::format("zero alignment computing {}", what));
    }
    const std::uint64_t rem = n % alignment;
    if (rem == 0) {
        return n;
    }
    return checked_add_u64(n, alignment - rem, what);
}

bool contains_str(std::span<const std::string_view> allowed, std::string_view value) {
    return std::ranges::find(allowed, value) != allowed.end();
}

constexpr std::array<std::string_view, 4> kValidDenseDtypes{"bfp8_b", "bf16", "q8_code", "f32"};
constexpr std::array<std::string_view, 3> kValidExpertDtypes{"bfp4_b", "mxfp4_coded", "bfp8_b"};
constexpr std::array<std::string_view, 4> kValidSharedDtypes{"q8_code", "bf16", "bfp8_b", "f32"};
constexpr std::array<std::string_view, 2> kValidKvDtypes{"bfp8_b", "bf16"};
constexpr std::array<std::string_view, 4> kValidFidelities{"LoFi", "HiFi2", "HiFi3", "HiFi4"};
constexpr std::array<std::string_view, 6> kValidOverrideDtypes{
    "bfp8_b", "bfp4_b", "mxfp4_coded", "q8_code", "bf16", "f32"};

void record_error(CardMetadata& meta, std::string msg) {
    if (!meta.parse_error) {
        meta.parse_error = std::move(msg);
    }
}

std::optional<json> parse_json_kv(const gguf::Reader& shard0, std::string_view key, CardMetadata& meta) {
    const auto info = shard0.value_info(key);
    if (!info) {
        record_error(meta, "missing required metadata key '" + std::string(key) + "'");
        return std::nullopt;
    }
    if (info->array || info->type != gguf::ValueType::STRING) {
        record_error(meta, "metadata key '" + std::string(key) + "' must be a STRING");
        return std::nullopt;
    }
    const std::string raw = shard0.get<std::string>(key);
    try {
        json parsed = json::parse(raw);
        if (!parsed.is_object()) {
            record_error(meta, "metadata key '" + std::string(key) + "' must be a JSON object");
            return std::nullopt;
        }
        return parsed;
    } catch (const json::exception& e) {
        record_error(meta, "malformed JSON in '" + std::string(key) + "': " + std::string(e.what()));
        return std::nullopt;
    }
}

bool read_uint32_field(const json& obj, const char* field, std::uint32_t& out) {
    const auto it = obj.find(field);
    if (it == obj.end() || !it->is_number_integer() || it->is_boolean()) {
        return false;
    }
    const auto v = it->get<std::int64_t>();
    if (v < 0 || v > std::numeric_limits<std::uint32_t>::max()) {
        return false;
    }
    out = static_cast<std::uint32_t>(v);
    return true;
}

bool read_uint64_field(const json& obj, const char* field, std::uint64_t& out) {
    const auto it = obj.find(field);
    if (it == obj.end() || !it->is_number_integer() || it->is_boolean()) {
        return false;
    }
    if (it->is_number_unsigned()) {
        out = it->get<std::uint64_t>();
        return true;
    }
    const auto v = it->get<std::int64_t>();
    if (v < 0) {
        return false;
    }
    out = static_cast<std::uint64_t>(v);
    return true;
}

std::string format_refusal(
    const std::string& model_path,
    const std::string& reason,
    const CardMetadata& meta,
    const CardRuntimeInfo& runtime,
    std::string_view eng_commit) {
    const std::string file_ver = meta.has_layout_version ? std::to_string(meta.layout_version) : "unknown";
    const std::string file_arch = meta.device.arch.empty() ? "unknown" : meta.device.arch;
    const std::string file_profile = !meta.profile.cli_profile.empty()    ? meta.profile.cli_profile
                                     : !meta.profile.profile_name.empty() ? meta.profile.profile_name
                                                                          : "unknown";
    const std::string source_file = meta.source.source_file.empty() ? "<source>" : meta.source.source_file;
    const std::string sha_prefix =
        meta.source.source_sha256.empty()
            ? "unknown"
            : meta.source.source_sha256.substr(0, std::min<std::size_t>(12, meta.source.source_sha256.size()));
    const std::string commit = eng_commit.empty() ? "unknown" : std::string(eng_commit);

    std::string msg = std::format(
        "error: incompatible Card File '{}': {}\n"
        "  file:   layout_version={}, device={}/{}banks, profile={}\n"
        "  engine: layout_version={}, device={}/{}banks (commit {})\n"
        "  source: {} (sha256:{})\n"
        "rebuild with:\n"
        "  ttiom-convert card --from {} --profile {} --out {}",
        model_path,
        reason,
        file_ver,
        file_arch,
        meta.device.dram_banks,
        file_profile,
        runtime.layout_version,
        runtime.arch,
        runtime.dram_banks,
        commit,
        source_file,
        sha_prefix,
        source_file,
        file_profile,
        model_path);
    if (meta.source.gptq.enabled) {
        msg += " --hessians <hessian_dir>";
    }
    return msg;
}

}  // namespace

bool CardTensorDesc::has_transform(std::string_view name) const {
    return std::ranges::find(transforms, name) != transforms.end();
}

const CardTensorDesc* CardMetadata::find_tensor(std::string_view name) const {
    const auto it = tensors.find(std::string(name));
    return it == tensors.end() ? nullptr : &it->second;
}

std::uint32_t card_tile_bytes(gguf::Type type) {
    switch (type) {
        case gguf::Type::TTIOM_BFP8_B: return 1088;
        case gguf::Type::TTIOM_BFP4_B: return 576;
        case gguf::Type::TTIOM_MXFP4_CODED: return 1088;
        case gguf::Type::TTIOM_Q8_CODE_SCALE: return 1088;
        case gguf::Type::TTIOM_BF16_TILED: return 2048;
        case gguf::Type::TTIOM_F32_TILED: return 4096;
        default: return 0;
    }
}

std::uint64_t expected_card_tensor_bytes(
    const CardTensorDesc& desc, gguf::Type type, std::span<const std::uint64_t> ne) {
    if (!gguf::is_known_card_type(type)) {
        throw std::runtime_error(
            std::format("unknown private Card type ID 0x{:04x}", static_cast<std::uint32_t>(type)));
    }
    const std::uint32_t want_tile = card_tile_bytes(type);
    if (desc.tile_bytes != want_tile) {
        throw std::runtime_error(
            std::format("tile_bytes {} != {} for {}", desc.tile_bytes, want_tile, gguf::type_name(type)));
    }
    if (desc.banks == 0 || desc.kt == 0 || desc.nt == 0 || desc.nt_per_bank == 0 || desc.bank_stride_bytes == 0) {
        throw std::runtime_error("descriptor has zero dimension or stride");
    }
    if (type == gguf::Type::TTIOM_Q8_CODE_SCALE && desc.layout != "bank_local_nmajor" &&
        desc.layout != "fused_gr_down") {
        throw std::runtime_error(
            "TTIOM_Q8_CODE_SCALE requires layout 'bank_local_nmajor' or 'fused_gr_down', got '" + desc.layout + "'");
    }

    const std::size_t want_rank = desc.layout == "slot_pages" ? 3 : 2;
    if (ne.size() != want_rank) {
        throw std::runtime_error(std::format("{} requires {}-D ne, got {}-D", desc.layout, want_rank, ne.size()));
    }
    if (ne[0] != static_cast<std::uint64_t>(desc.kt) * 32) {
        throw std::runtime_error(
            std::format("ne[0] {} != kt*32 ({})", ne[0], static_cast<std::uint64_t>(desc.kt) * 32));
    }
    if (ne[1] != static_cast<std::uint64_t>(desc.nt) * 32) {
        throw std::runtime_error(
            std::format("ne[1] {} != nt*32 ({})", ne[1], static_cast<std::uint64_t>(desc.nt) * 32));
    }

    if (desc.layout == "bank_local_nmajor") {
        const std::uint64_t want_nt_per_bank =
            checked_add_u64(desc.nt, static_cast<std::uint64_t>(desc.banks) - 1, "nt_per_bank") / desc.banks;
        if (desc.nt_per_bank != want_nt_per_bank) {
            throw std::runtime_error(std::format(
                "nt_per_bank {} != ceil({}/{}) = {}", desc.nt_per_bank, desc.nt, desc.banks, want_nt_per_bank));
        }
        const std::uint64_t tiles_per_bank = checked_mul_u64(desc.kt, desc.nt_per_bank, "kt*nt_per_bank");
        const std::uint64_t code_bytes = checked_mul_u64(tiles_per_bank, desc.tile_bytes, "bank code_bytes");
        std::uint64_t want_stride = 0;
        if (type == gguf::Type::TTIOM_Q8_CODE_SCALE) {
            const std::uint64_t want_scale_off = checked_align_up(code_bytes, kCardAlignment, "scale_offset_bytes");
            if (desc.scale_offset_bytes != want_scale_off) {
                throw std::runtime_error(
                    std::format("scale_offset_bytes {} != {}", desc.scale_offset_bytes, want_scale_off));
            }
            const std::uint64_t scale_bytes = checked_mul_u64(tiles_per_bank, kQ8ScaleStripBytes, "bank scale_bytes");
            const std::uint64_t aligned_scale_bytes =
                checked_align_up(scale_bytes, kCardAlignment, "aligned bank scale_bytes");
            want_stride = checked_add_u64(want_scale_off, aligned_scale_bytes, "Q8 bank_stride_bytes");
        } else {
            if (desc.scale_offset_bytes != 0) {
                throw std::runtime_error(
                    std::format("scale_offset_bytes must be 0 for non-Q8 layout, got {}", desc.scale_offset_bytes));
            }
            want_stride = checked_align_up(code_bytes, kCardAlignment, "bank_stride_bytes");
        }
        if (desc.bank_stride_bytes != want_stride) {
            throw std::runtime_error(
                std::format("bank_stride_bytes {} != expected {}", desc.bank_stride_bytes, want_stride));
        }
        return checked_mul_u64(desc.banks, desc.bank_stride_bytes, "banks*bank_stride_bytes");
    }

    if (desc.layout == "fused_gr_down") {
        if ((desc.kt % desc.banks) != 0) {
            throw std::runtime_error(
                std::format("fused_gr_down requires kt ({}) divisible by banks ({})", desc.kt, desc.banks));
        }
        if (desc.nt_per_bank != desc.nt) {
            throw std::runtime_error(
                std::format("fused_gr_down requires nt_per_bank ({}) == nt ({})", desc.nt_per_bank, desc.nt));
        }
        const std::uint64_t kt_per_bank = desc.kt / desc.banks;
        const std::uint64_t tiles_per_bank = checked_mul_u64(desc.nt, kt_per_bank, "nt*kt_per_bank");
        const std::uint64_t code_bytes = checked_mul_u64(tiles_per_bank, desc.tile_bytes, "fused_gr_down code_bytes");
        std::uint64_t want_stride = 0;
        if (type == gguf::Type::TTIOM_Q8_CODE_SCALE) {
            const std::uint64_t want_scale_off = checked_align_up(code_bytes, kCardAlignment, "scale_offset_bytes");
            if (desc.scale_offset_bytes != want_scale_off) {
                throw std::runtime_error(
                    std::format("scale_offset_bytes {} != {}", desc.scale_offset_bytes, want_scale_off));
            }
            const std::uint64_t scale_bytes =
                checked_mul_u64(tiles_per_bank, kQ8ScaleStripBytes, "fused_gr_down scale_bytes");
            const std::uint64_t aligned_scale_bytes =
                checked_align_up(scale_bytes, kCardAlignment, "aligned bank scale_bytes");
            want_stride = checked_add_u64(want_scale_off, aligned_scale_bytes, "Q8 bank_stride_bytes");
        } else {
            if (desc.scale_offset_bytes != 0) {
                throw std::runtime_error(
                    std::format("scale_offset_bytes must be 0 for non-Q8 layout, got {}", desc.scale_offset_bytes));
            }
            want_stride = checked_align_up(code_bytes, kCardAlignment, "bank_stride_bytes");
        }
        if (desc.bank_stride_bytes != want_stride) {
            throw std::runtime_error(
                std::format("bank_stride_bytes {} != expected {}", desc.bank_stride_bytes, want_stride));
        }
        return checked_mul_u64(desc.banks, desc.bank_stride_bytes, "banks*bank_stride_bytes");
    }

    if (desc.layout == "interleaved_tiles") {
        if (desc.banks != 1 || desc.nt_per_bank != desc.nt || desc.scale_offset_bytes != 0) {
            throw std::runtime_error("interleaved_tiles requires banks=1, nt_per_bank=nt, scale_offset_bytes=0");
        }
        const std::uint64_t tiles = checked_mul_u64(desc.kt, desc.nt, "interleaved_tiles kt*nt");
        const std::uint64_t total = checked_mul_u64(tiles, desc.tile_bytes, "interleaved_tiles total bytes");
        if (desc.bank_stride_bytes != total) {
            throw std::runtime_error(std::format("bank_stride_bytes {} != expected {}", desc.bank_stride_bytes, total));
        }
        return total;
    }

    if (desc.layout == "slot_pages") {
        if (desc.scale_offset_bytes != 0) {
            throw std::runtime_error(
                std::format("slot_pages requires scale_offset_bytes=0, got {}", desc.scale_offset_bytes));
        }
        const std::uint64_t experts = desc.experts != 0 ? desc.experts : ne[2];
        if (experts == 0 || ne[2] != experts) {
            throw std::runtime_error(std::format("slot_pages experts {} != ne[2] {}", experts, ne[2]));
        }
        const std::uint64_t kt_nt = checked_mul_u64(desc.kt, desc.nt, "slot_pages kt*nt");
        std::uint64_t want_pages = 0;
        if (type == gguf::Type::TTIOM_MXFP4_CODED) {
            if (desc.kt % 2 != 0) {
                throw std::runtime_error(std::format("TTIOM_MXFP4_CODED requires even kt, got {}", desc.kt));
            }
            want_pages = kt_nt / 2;
        } else if (type == gguf::Type::TTIOM_BFP4_B || type == gguf::Type::TTIOM_BFP8_B) {
            want_pages = kt_nt;
        } else {
            throw std::runtime_error("unsupported slot_pages type " + std::string(gguf::type_name(type)));
        }
        const std::uint64_t pages_per_slot = desc.pages_per_slot != 0 ? desc.pages_per_slot : want_pages;
        if (pages_per_slot != want_pages) {
            throw std::runtime_error(std::format("pages_per_slot {} != expected {}", pages_per_slot, want_pages));
        }
        const std::uint64_t slot_bytes = checked_mul_u64(pages_per_slot, desc.tile_bytes, "slot_bytes");
        if (desc.bank_stride_bytes != slot_bytes) {
            throw std::runtime_error(
                std::format("bank_stride_bytes {} != slot_bytes {}", desc.bank_stride_bytes, slot_bytes));
        }
        return checked_mul_u64(experts, slot_bytes, "experts*slot_bytes");
    }

    if (desc.layout == "rotating_bank") {
        const std::uint64_t group_tiles = checked_mul_u64(desc.banks, desc.group_k_tiles, "banks*group_k_tiles");
        if (desc.group_k_tiles == 0 || group_tiles == 0 || (static_cast<std::uint64_t>(desc.kt) % group_tiles) != 0) {
            throw std::runtime_error(std::format(
                "rotating_bank requires kt ({}) divisible by banks*group_k_tiles ({}*{})",
                desc.kt,
                desc.banks,
                desc.group_k_tiles));
        }
        if (desc.scale_offset_bytes != 0) {
            throw std::runtime_error(
                std::format("rotating_bank requires scale_offset_bytes=0, got {}", desc.scale_offset_bytes));
        }
        const std::uint64_t tiles = checked_mul_u64(desc.kt, desc.nt, "rotating_bank kt*nt");
        const std::uint64_t total = checked_mul_u64(tiles, desc.tile_bytes, "rotating_bank total bytes");
        if (desc.bank_stride_bytes != total) {
            throw std::runtime_error(std::format("bank_stride_bytes {} != expected {}", desc.bank_stride_bytes, total));
        }
        return total;
    }

    throw std::runtime_error("unknown tensor descriptor layout '" + desc.layout + "'");
}

CardMetadata parse_card_metadata(const gguf::Reader& shard0) {
    CardMetadata meta{};

    // 1. ttiom.card.layout_version (UINT32)
    if (const auto info = shard0.value_info("ttiom.card.layout_version")) {
        if (!info->array && info->type == gguf::ValueType::UINT32) {
            meta.has_layout_version = true;
            meta.layout_version = shard0.get<std::uint32_t>("ttiom.card.layout_version");
        } else {
            record_error(meta, "metadata key 'ttiom.card.layout_version' must be a UINT32");
        }
    } else {
        record_error(meta, "missing required metadata key 'ttiom.card.layout_version'");
    }

    // 2. ttiom.card.profile (STRING JSON)
    if (const auto prof = parse_json_kv(shard0, "ttiom.card.profile", meta)) {
        const auto get_str = [&](const char* k, std::string& dst, bool required = true) {
            const auto it = prof->find(k);
            if (it == prof->end() || !it->is_string()) {
                if (required) {
                    record_error(meta, std::string("ttiom.card.profile missing string field '") + k + "'");
                }
                return;
            }
            dst = it->get<std::string>();
        };
        get_str("profile_name", meta.profile.profile_name);
        get_str("cli_profile", meta.profile.cli_profile, /*required=*/false);
        get_str("dense_dtype", meta.profile.dense_dtype);
        get_str("expert_dtype", meta.profile.expert_dtype);
        get_str("shared_expert_dtype", meta.profile.shared_expert_dtype, /*required=*/false);
        get_str("kv_dtype", meta.profile.kv_dtype);
        get_str("index_dtype", meta.profile.index_dtype);
        get_str("profile_sha256", meta.profile.profile_sha256);
        if (const auto it = prof->find("fp32_parts"); it != prof->end() && it->is_array()) {
            for (const auto& item : *it) {
                if (item.is_string()) {
                    meta.profile.fp32_parts.push_back(item.get<std::string>());
                }
            }
        }
        if (const auto it = prof->find("fidelity"); it != prof->end() && it->is_object()) {
            const auto get_fid = [&](const char* k, std::string& dst) {
                if (const auto f = it->find(k); f != it->end() && f->is_string()) {
                    dst = f->get<std::string>();
                }
            };
            get_fid("bulk_dense", meta.profile.fidelity.bulk_dense);
            get_fid("shared_expert", meta.profile.fidelity.shared_expert);
            get_fid("small_dense", meta.profile.fidelity.small_dense);
            get_fid("lm_head", meta.profile.fidelity.lm_head);
            get_fid("routed_experts", meta.profile.fidelity.routed_experts);
        } else {
            record_error(meta, "ttiom.card.profile missing object field 'fidelity'");
        }
        if (const auto it = prof->find("overrides"); it != prof->end()) {
            if (!it->is_object()) {
                record_error(meta, "ttiom.card.profile field 'overrides' must be an object");
            } else {
                for (const auto& [k, v] : it->items()) {
                    if (!v.is_object()) {
                        record_error(meta, "ttiom.card.profile override '" + k + "' must be an object");
                        continue;
                    }
                    CardOverride ov{};
                    if (const auto d = v.find("dtype"); d != v.end() && d->is_string()) {
                        ov.dtype = d->get<std::string>();
                    }
                    if (const auto f = v.find("fidelity"); f != v.end() && f->is_string()) {
                        ov.fidelity = f->get<std::string>();
                    }
                    meta.profile.overrides.emplace(k, std::move(ov));
                }
            }
        }
    }

    // 3. ttiom.card.device (STRING JSON)
    if (const auto dev = parse_json_kv(shard0, "ttiom.card.device", meta)) {
        if (const auto it = dev->find("arch"); it != dev->end() && it->is_string()) {
            meta.device.arch = it->get<std::string>();
        } else {
            record_error(meta, "ttiom.card.device missing string field 'arch'");
        }
        if (!read_uint32_field(*dev, "dram_banks", meta.device.dram_banks)) {
            record_error(meta, "ttiom.card.device missing integer field 'dram_banks'");
        }
        if (const auto it = dev->find("worker_grid"); it != dev->end() && it->is_array() && it->size() == 2 &&
                                                      (*it)[0].is_number_integer() && (*it)[1].is_number_integer()) {
            const auto gx = (*it)[0].get<std::int64_t>();
            const auto gy = (*it)[1].get<std::int64_t>();
            if (gx >= 0 && gy >= 0) {
                meta.device.worker_grid = {static_cast<std::uint32_t>(gx), static_cast<std::uint32_t>(gy)};
            }
        }
        if (const auto it = dev->find("harvesting"); it != dev->end() && it->is_string()) {
            meta.device.harvesting = it->get<std::string>();
        }
        read_uint32_field(*dev, "page_alignment", meta.device.page_alignment);
    }

    // 4. ttiom.card.source (STRING JSON)
    if (const auto src = parse_json_kv(shard0, "ttiom.card.source", meta)) {
        if (const auto it = src->find("source_file"); it != src->end() && it->is_string()) {
            meta.source.source_file = it->get<std::string>();
        }
        if (const auto it = src->find("source_format"); it != src->end() && it->is_string()) {
            meta.source.source_format = it->get<std::string>();
        }
        if (const auto it = src->find("source_sha256"); it != src->end() && it->is_string()) {
            meta.source.source_sha256 = it->get<std::string>();
        }
        if (const auto it = src->find("converter_commit"); it != src->end() && it->is_string()) {
            meta.source.converter_commit = it->get<std::string>();
        }
        if (const auto it = src->find("gptq"); it != src->end() && it->is_object()) {
            if (const auto en = it->find("enabled"); en != it->end() && en->is_boolean()) {
                meta.source.gptq.enabled = en->get<bool>();
            }
            if (const auto d = it->find("damp"); d != it->end() && d->is_number()) {
                meta.source.gptq.damp = d->get<double>();
            }
            if (const auto dp = it->find("dead_policy"); dp != it->end() && dp->is_string()) {
                meta.source.gptq.dead_policy = dp->get<std::string>();
            }
            if (const auto es = it->find("exp_search"); es != it->end() && es->is_number_integer()) {
                meta.source.gptq.exp_search = es->get<int>();
            }
            if (const auto hs = it->find("hessian_sha256"); hs != it->end() && hs->is_string()) {
                meta.source.gptq.hessian_sha256 = hs->get<std::string>();
            }
            read_uint64_field(*it, "calibration_tokens", meta.source.gptq.calibration_tokens);
            if (const auto aw = it->find("agentic_weight"); aw != it->end() && aw->is_number()) {
                meta.source.gptq.agentic_weight = aw->get<double>();
            }
        }
    }

    // 5. ttiom.card.tensors (STRING JSON)
    if (const auto tens = parse_json_kv(shard0, "ttiom.card.tensors", meta)) {
        for (const auto& [name, val] : tens->items()) {
            if (!val.is_object()) {
                record_error(meta, "ttiom.card.tensors['" + name + "'] must be a JSON object");
                continue;
            }
            CardTensorDesc d{};
            if (const auto it = val.find("layout"); it != val.end() && it->is_string()) {
                d.layout = it->get<std::string>();
            }
            const bool ok = read_uint32_field(val, "banks", d.banks) && read_uint32_field(val, "kt", d.kt) &&
                            read_uint32_field(val, "nt", d.nt) &&
                            read_uint32_field(val, "nt_per_bank", d.nt_per_bank) &&
                            read_uint64_field(val, "bank_stride_bytes", d.bank_stride_bytes) &&
                            read_uint32_field(val, "tile_bytes", d.tile_bytes) &&
                            read_uint64_field(val, "scale_offset_bytes", d.scale_offset_bytes) &&
                            read_uint32_field(val, "group_k_tiles", d.group_k_tiles) &&
                            read_uint32_field(val, "cols_per_worker", d.cols_per_worker);
            if (!ok) {
                record_error(meta, "ttiom.card.tensors['" + name + "'] missing or invalid integer field");
            }
            read_uint32_field(val, "experts", d.experts);
            read_uint32_field(val, "pages_per_slot", d.pages_per_slot);
            if (const auto it = val.find("transforms"); it != val.end() && it->is_array()) {
                for (const auto& t : *it) {
                    if (t.is_string()) {
                        d.transforms.push_back(t.get<std::string>());
                    } else {
                        record_error(meta, "ttiom.card.tensors['" + name + "'].transforms must contain strings");
                    }
                }
            } else {
                record_error(meta, "ttiom.card.tensors['" + name + "'] missing array field 'transforms'");
            }
            meta.tensors.emplace(name, std::move(d));
        }
    }

    return meta;
}

void validate_card_file(const GgufSet& set, const CardRuntimeInfo& runtime, std::string_view eng_commit) {
    if (!set.is_card_file()) {
        return;
    }
    const std::string model_path = set.shard_paths().empty() ? "<unknown>" : set.shard_paths()[0].string();
    const CardMetadata empty_meta{};
    const CardMetadata& meta = set.card_metadata() ? *set.card_metadata() : empty_meta;

    auto refuse = [&](const std::string& reason) {
        throw CardIncompatibleError(format_refusal(model_path, reason, meta, runtime, eng_commit));
    };

    if (meta.parse_error) {
        refuse(*meta.parse_error);
    }

    // 1. Layout version
    if (meta.layout_version != runtime.layout_version) {
        refuse(std::format(
            "layout_version {} is not supported (engine requires {})", meta.layout_version, runtime.layout_version));
    }

    // 2. Device arch & DRAM banks
    if (meta.device.arch != runtime.arch) {
        refuse(std::format("device arch '{}' does not match runtime '{}'", meta.device.arch, runtime.arch));
    }
    if (meta.device.dram_banks != runtime.dram_banks) {
        refuse(
            std::format("device dram_banks {} does not match runtime {}", meta.device.dram_banks, runtime.dram_banks));
    }

    // 3. Profile dtypes and fidelities
    if (!contains_str(kValidDenseDtypes, meta.profile.dense_dtype)) {
        refuse("unsupported dense_dtype '" + meta.profile.dense_dtype + "' in ttiom.card.profile");
    }
    if (!contains_str(kValidExpertDtypes, meta.profile.expert_dtype)) {
        refuse("unsupported expert_dtype '" + meta.profile.expert_dtype + "' in ttiom.card.profile");
    }
    if (!meta.profile.shared_expert_dtype.empty() &&
        !contains_str(kValidSharedDtypes, meta.profile.shared_expert_dtype)) {
        refuse("unsupported shared_expert_dtype '" + meta.profile.shared_expert_dtype + "' in ttiom.card.profile");
    }
    if (!contains_str(kValidKvDtypes, meta.profile.kv_dtype)) {
        refuse("unsupported kv_dtype '" + meta.profile.kv_dtype + "' in ttiom.card.profile");
    }
    if (!contains_str(kValidKvDtypes, meta.profile.index_dtype)) {
        refuse("unsupported index_dtype '" + meta.profile.index_dtype + "' in ttiom.card.profile");
    }
    const auto check_fid = [&](std::string_view label, const std::string& fid) {
        if (!contains_str(kValidFidelities, fid)) {
            refuse(std::format("unsupported fidelity '{}' for '{}' in ttiom.card.profile", fid, label));
        }
    };
    check_fid("bulk_dense", meta.profile.fidelity.bulk_dense);
    check_fid("shared_expert", meta.profile.fidelity.shared_expert);
    check_fid("small_dense", meta.profile.fidelity.small_dense);
    check_fid("lm_head", meta.profile.fidelity.lm_head);
    check_fid("routed_experts", meta.profile.fidelity.routed_experts);
    for (const auto& [k, ov] : meta.profile.overrides) {
        if (ov.dtype && !contains_str(kValidOverrideDtypes, *ov.dtype)) {
            refuse(std::format("unsupported override dtype '{}' for '{}'", *ov.dtype, k));
        }
        if (ov.fidelity && !contains_str(kValidFidelities, *ov.fidelity)) {
            refuse(std::format("unsupported override fidelity '{}' for '{}'", *ov.fidelity, k));
        }
    }

    // 4. Every private-type tensor across all shards: known type, descriptor present, byte size, worker_grid,
    //    and uniform routed expert Card type within backbone and within drafter.
    const std::uint64_t runtime_workers = static_cast<std::uint64_t>(runtime.worker_grid[0]) * runtime.worker_grid[1];
    const std::optional<std::string> drafter_prefix =
        set.drafter_layer() ? std::optional<std::string>("blk." + std::to_string(*set.drafter_layer()) + ".")
                            : std::nullopt;
    std::optional<gguf::Type> backbone_expert_type;
    std::optional<gguf::Type> drafter_expert_type;
    for (std::uint32_t s = 0; s < set.shard_count(); ++s) {
        const gguf::Reader& shard = set.shard_header(s);
        const std::uint64_t shard_align = shard.alignment();
        for (const gguf::TensorInfo& info : shard.tensors()) {
            if (!gguf::is_card_type(info.type)) {
                continue;
            }
            if (!gguf::is_known_card_type(info.type)) {
                refuse(std::format(
                    "tensor '{}' has unknown private type ID 0x{:04x}",
                    info.name,
                    static_cast<std::uint32_t>(info.type)));
            }
            const CardTensorDesc* desc = meta.find_tensor(info.name);
            if (desc == nullptr) {
                refuse("private-type tensor '" + info.name + "' is missing from ttiom.card.tensors");
            }
            std::uint64_t expected = 0;
            std::uint64_t aligned_expected = 0;
            try {
                expected = expected_card_tensor_bytes(*desc, info.type, info.ne);
                aligned_expected = checked_align_up(expected, shard_align, "aligned tensor byte size");
            } catch (const std::exception& e) {
                refuse("tensor '" + info.name + "': " + e.what());
            }
            if (info.size != aligned_expected) {
                refuse(std::format(
                    "tensor '{}' byte size {} does not match descriptor expected {} (aligned {})",
                    info.name,
                    info.size,
                    expected,
                    aligned_expected));
            }
            if (desc->layout == "slot_pages") {
                const bool is_drafter = drafter_prefix && info.name.starts_with(*drafter_prefix);
                std::optional<gguf::Type>& group_type = is_drafter ? drafter_expert_type : backbone_expert_type;
                if (!group_type) {
                    group_type = info.type;
                } else if (*group_type != info.type) {
                    refuse(std::format(
                        "mixed routed expert Card types in {} (saw {} and {} on '{}')",
                        is_drafter ? "drafter" : "backbone",
                        gguf::type_name(*group_type),
                        gguf::type_name(info.type),
                        info.name));
                }
            }
            if ((desc->layout == "bank_local_nmajor" || desc->layout == "fused_gr_down") &&
                desc->banks != runtime.dram_banks) {
                refuse(std::format(
                    "tensor '{}' {} banks {} != runtime dram_banks {}",
                    info.name,
                    desc->layout,
                    desc->banks,
                    runtime.dram_banks));
            }
            if (desc->layout == "rotating_bank") {
                std::uint64_t max_cols = 0;
                const bool cols_overflow = __builtin_mul_overflow(
                    runtime_workers, static_cast<std::uint64_t>(desc->cols_per_worker), &max_cols);
                if (desc->cols_per_worker == 0 || runtime_workers == 0 ||
                    (runtime_workers % desc->cols_per_worker != 0) || (!cols_overflow && max_cols < desc->nt)) {
                    refuse(std::format(
                        "tensor '{}' rotating_bank cols_per_worker {} is incompatible with runtime worker_grid {}x{} "
                        "({} workers)",
                        info.name,
                        desc->cols_per_worker,
                        runtime.worker_grid[0],
                        runtime.worker_grid[1],
                        runtime_workers));
                }
            }
        }
    }
}

}  // namespace ttiom
