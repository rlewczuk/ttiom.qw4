// SPDX-License-Identifier: Apache-2.0

#include "model/dense/gguf_weights.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat4.hpp>
#include <tt-metalium/bfloat8.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "dense/tilize.hpp"
#include "model/dense/dense_stream_table.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/qsa_proj.hpp"

namespace ttiom::models::qwen4 {

namespace {

using dense::GgufTensorSpec;
using dense::GgufUploadPlan;

ShardTensor require_tensor(const GgufSet& set, std::string_view name) {
    const auto found = set.find(name);
    if (!found) {
        throw std::invalid_argument("qwen4 gguf: missing tensor " + std::string(name));
    }
    return *found;
}

std::string_view gguf_table_key(std::string_view internal_name) {
    const auto layer = dense::pack_layer(internal_name);
    return layer ? layer->second : internal_name;
}

std::string_view matrix_family(std::string_view name) {
    if (name == "lm_head.weight") {
        return "lm_head";
    }
    if (name.ends_with("linear_attn.in_proj_qkv.weight")) {
        return "gdn_qkv";
    }
    if (name.ends_with("linear_attn.in_proj_z.weight")) {
        return "gdn_z";
    }
    if (name.ends_with("linear_attn.out_proj.weight")) {
        return "gdn_out";
    }
    if (name.ends_with("linear_attn.in_proj_a.weight") || name.ends_with("linear_attn.in_proj_b.weight") ||
        name.ends_with("linear_attn.dt_bias") || name.ends_with("linear_attn.A_log")) {
        return "gdn_ab";
    }
    if (name.ends_with("linear_attn.norm.weight")) {
        return "norm";
    }
    if (name.ends_with("linear_attn.conv1d.weight")) {
        return "conv";
    }
    if (name.ends_with("self_attn.q_proj.weight")) {
        return "qsa_q";
    }
    if (name.ends_with("self_attn.k_proj.weight")) {
        return "qsa_k";
    }
    if (name.ends_with("self_attn.v_proj.weight")) {
        return "qsa_v";
    }
    if (name.ends_with("self_attn.o_proj.weight")) {
        return "qsa_o";
    }
    if (name.find("self_attn.indexer.") != std::string_view::npos) {
        return "qsa_indexer";
    }
    if (name.ends_with("self_attn.q_norm.weight") || name.ends_with("self_attn.k_norm.weight")) {
        return "norm";
    }
    if (name.ends_with("hyper_connection.down_inject.weight") ||
        name.ends_with("hyper_connection.input_mix_weight_up.weight") ||
        name.ends_with("hyper_connection_mixer.input_mix_weight_down.weight") ||
        name.ends_with("hyper_connection_mixer.input_mix_weight_up.weight")) {
        return "gr_hc";
    }
    if (name.ends_with("hc_norm.weight")) {
        return "norm";
    }
    if (name.ends_with("mlp.shared_expert.gate_proj.weight") || name.ends_with("mlp.shared_expert.up_proj.weight") ||
        name.ends_with("mlp.shared_expert.down_proj.weight")) {
        return "shared";
    }
    if (name.ends_with("mlp.gate.weight") || name.ends_with("mlp.shared_expert_gate.weight")) {
        return "router";
    }
    if (name.find(".ple.") != std::string_view::npos) {
        return "engram";
    }
    if (name.starts_with("mtp.")) {
        return "mtp";
    }
    return "other";
}

bool is_compact_eligible_family(std::string_view family) {
    return family == "qsa_v" ||
           std::find(std::begin(dense::kDenseLossyFamilies), std::end(dense::kDenseLossyFamilies), family) !=
               std::end(dense::kDenseLossyFamilies);
}

std::size_t tile_bytes_for(ttnn::DataType dtype) {
    switch (dtype) {
        case ttnn::DataType::BFLOAT16: return dense::kBf16TileBytes;
        case ttnn::DataType::FLOAT32: return dense::kFp32TileBytes;
        case ttnn::DataType::BFLOAT8_B: return dense::kBfp8TileBytes;
        case ttnn::DataType::BFLOAT4_B: return 576U;
        default: throw std::invalid_argument("qwen4 gguf: unsupported tile dtype");
    }
}

bool is_card_tensor(const GgufSet& set, std::string_view name) {
    const auto st = set.find(name);
    return st.has_value() && gguf::is_card_type(st->info->type);
}

ttnn::DataType card_storage_dtype(gguf::Type type) {
    switch (type) {
        case gguf::Type::TTIOM_BFP8_B: return ttnn::DataType::BFLOAT8_B;
        case gguf::Type::TTIOM_Q8_CODE_SCALE: return ttnn::DataType::BFLOAT8_B;
        case gguf::Type::TTIOM_BF16_TILED: return ttnn::DataType::BFLOAT16;
        case gguf::Type::TTIOM_F32_TILED: return ttnn::DataType::FLOAT32;
        default:
            throw std::invalid_argument(
                "qwen4 gguf: unsupported Card dense tensor type " + std::string(gguf::type_name(type)));
    }
}

dense::Fidelity parse_card_fidelity(std::string_view text) {
    if (text == "LoFi" || text == "lofi") {
        return dense::Fidelity::LoFi;
    }
    if (text == "HiFi2" || text == "hifi2") {
        return dense::Fidelity::HiFi2;
    }
    return dense::Fidelity::HiFi4;
}

dense::Fidelity card_fidelity_for(
    const CardMetadata& meta, std::string_view internal_name, std::string_view gguf_name) {
    if (const auto it = meta.profile.overrides.find(std::string(internal_name));
        it != meta.profile.overrides.end() && it->second.fidelity) {
        return parse_card_fidelity(*it->second.fidelity);
    }
    if (const auto it = meta.profile.overrides.find(std::string(gguf_name));
        it != meta.profile.overrides.end() && it->second.fidelity) {
        return parse_card_fidelity(*it->second.fidelity);
    }
    const std::string_view fam = matrix_family(internal_name);
    if (fam == "lm_head") {
        return parse_card_fidelity(meta.profile.fidelity.lm_head);
    }
    if (fam == "shared") {
        return parse_card_fidelity(meta.profile.fidelity.shared_expert);
    }
    if (fam == "gdn_ab" || fam == "qsa_indexer" || fam == "router" || fam == "norm" || fam == "conv") {
        return parse_card_fidelity(meta.profile.fidelity.small_dense);
    }
    return parse_card_fidelity(meta.profile.fidelity.bulk_dense);
}

std::pair<std::uint32_t, std::uint32_t> card_bank_n_range(std::uint32_t nt, std::uint32_t banks, std::uint32_t bank) {
    const std::uint32_t base = nt / banks;
    const std::uint32_t rem = nt % banks;
    const std::uint32_t count = base + (bank < rem ? 1U : 0U);
    const std::uint32_t offset = bank * base + std::min(bank, rem);
    return {count, offset};
}

// Zero-repack straight copy from bank_local_nmajor [b][nl][kt] on disk to WIDTH_SHARDED host [nl][b][kt].
void read_card_bank_local_raw(
    const GgufSet& set,
    const ShardTensor& st,
    const CardTensorDesc& desc,
    std::uint64_t intra_bank_offset,
    std::uint32_t item_bytes,
    std::vector<std::byte>& out) {
    const std::uint32_t banks = desc.banks;
    const std::uint32_t kt = desc.kt;
    const std::uint32_t nt_per_bank = desc.nt_per_bank;
    const std::size_t row_bytes = std::size_t{kt} * item_bytes;
    const std::uint64_t shard_bytes = std::uint64_t{nt_per_bank} * row_bytes;
    out.resize(std::size_t{nt_per_bank} * banks * row_bytes);

    io::AlignedBuffer buf;
    for (std::uint32_t b = 0; b < banks; ++b) {
        const FileRange range{
            st.shard, st.info->offset + (std::uint64_t{b} * desc.bank_stride_bytes) + intra_bank_offset, shard_bytes};
        const auto src = set.read(range, buf);
        for (std::uint32_t nl = 0; nl < nt_per_bank; ++nl) {
            std::memcpy(
                out.data() + ((std::size_t{nl} * banks) + b) * row_bytes,
                src.data() + (std::size_t{nl} * row_bytes),
                row_bytes);
        }
    }
}

// Zero-repack straight copy from fused_gr_down [b][n][kt_per_bank] on disk to WIDTH_SHARDED host [n][b][kt_per_bank].
void read_card_fused_gr_down_raw(
    const GgufSet& set,
    const ShardTensor& st,
    const CardTensorDesc& desc,
    std::uint64_t intra_bank_offset,
    std::uint32_t item_bytes,
    std::vector<std::byte>& out) {
    const std::uint32_t banks = desc.banks;
    const std::uint32_t kt_per_bank = desc.kt / banks;
    const std::uint32_t nt = desc.nt;
    const std::size_t row_bytes = std::size_t{kt_per_bank} * item_bytes;
    const std::uint64_t shard_bytes = std::uint64_t{nt} * row_bytes;
    out.resize(std::size_t{nt} * banks * row_bytes);

    io::AlignedBuffer buf;
    for (std::uint32_t b = 0; b < banks; ++b) {
        const FileRange range{
            st.shard, st.info->offset + (std::uint64_t{b} * desc.bank_stride_bytes) + intra_bank_offset, shard_bytes};
        const auto src = set.read(range, buf);
        for (std::uint32_t n = 0; n < nt; ++n) {
            std::memcpy(
                out.data() + ((std::size_t{n} * banks) + b) * row_bytes,
                src.data() + (std::size_t{n} * row_bytes),
                row_bytes);
        }
    }
}

// Reads a [first_col, first_col + padded_cols) bank-local slice from a bank_local_nmajor Card tensor into the
// destination chunk's WIDTH_SHARDED host layout ([dst_nl][dst_bank][kt]), zero-padding tiles past desc.nt.
void read_card_bank_local_slice(
    const GgufSet& set,
    const ShardTensor& st,
    const CardTensorDesc& desc,
    std::uint64_t intra_bank_offset,
    std::uint32_t item_bytes,
    std::uint32_t first_col,
    std::uint32_t padded_cols,
    std::uint32_t dst_banks,
    std::vector<std::byte>& out) {
    if (desc.layout != "bank_local_nmajor") {
        throw std::invalid_argument("qwen4 gguf: unsupported Card Q8 layout '" + desc.layout + "' for slicing");
    }
    if (first_col % dense::kTileDim != 0U || padded_cols == 0U || padded_cols % dense::kTileDim != 0U) {
        throw std::invalid_argument(
            "qwen4 gguf: Card bank-local slice requires 32-aligned first_col and positive 32-aligned padded_cols");
    }
    const std::uint32_t kt = desc.kt;
    const ops::Q8CodeGeometry dst_geom = ops::q8_code_geometry(kt * dense::kTileDim, padded_cols, dst_banks);
    out.assign(std::size_t{dst_geom.padded_tiles} * item_bytes, std::byte{0});

    const std::uint32_t first_nt = first_col / dense::kTileDim;
    if (first_nt >= desc.nt) {
        return;
    }
    const std::uint32_t end_nt = std::min(desc.nt, first_nt + dst_geom.nt);
    const std::size_t row_bytes = std::size_t{kt} * item_bytes;
    const std::uint64_t shard_bytes = std::uint64_t{desc.nt_per_bank} * row_bytes;

    io::AlignedBuffer buf;
    for (std::uint32_t b = 0; b < desc.banks; ++b) {
        const auto [valid_n, out_base] = card_bank_n_range(desc.nt, desc.banks, b);
        const std::uint32_t b_lo = std::max(out_base, first_nt);
        const std::uint32_t b_hi = std::min(out_base + valid_n, end_nt);
        if (b_lo >= b_hi) {
            continue;
        }
        const FileRange range{
            st.shard, st.info->offset + (std::uint64_t{b} * desc.bank_stride_bytes) + intra_bank_offset, shard_bytes};
        const auto src = set.read(range, buf);
        for (std::uint32_t ng = b_lo; ng < b_hi; ++ng) {
            const std::uint32_t src_nl = ng - out_base;
            const std::uint32_t dst_n = ng - first_nt;
            const std::uint64_t dst_tile_0 = ops::q8_code_packed_tile_index(0U, dst_n, dst_geom);
            std::memcpy(
                out.data() + (dst_tile_0 * item_bytes), src.data() + (std::size_t{src_nl} * row_bytes), row_bytes);
        }
    }
}

// Zero-repack tile-level copy from interleaved_tiles or bank_local_nmajor into [k_tile_count, pad_nt, tile_bytes].
void read_card_tiles_slice(
    const GgufSet& set,
    const ShardTensor& st,
    const CardTensorDesc& desc,
    std::uint32_t first_col,
    std::uint32_t padded_cols,
    std::uint32_t k_tile_start,
    std::uint32_t k_tile_count,
    std::vector<std::byte>& out) {
    const std::uint32_t tile_bytes = desc.tile_bytes;
    const std::uint32_t pad_nt = (padded_cols + dense::kTileDim - 1U) / dense::kTileDim;
    const std::uint32_t first_nt = first_col / dense::kTileDim;
    if (first_col % dense::kTileDim != 0U) {
        throw std::invalid_argument("qwen4 gguf: Card tensor slice first_col must be a multiple of 32");
    }
    out.assign(std::size_t{k_tile_count} * pad_nt * tile_bytes, std::byte{0});
    if (first_nt >= desc.nt) {
        return;
    }
    const std::uint32_t end_nt = std::min(desc.nt, first_nt + pad_nt);
    io::AlignedBuffer buf;

    if (desc.layout == "interleaved_tiles") {
        const std::size_t src_row_bytes = std::size_t{desc.nt} * tile_bytes;
        const FileRange range{
            st.shard,
            st.info->offset + (std::uint64_t{k_tile_start} * src_row_bytes),
            std::uint64_t{k_tile_count} * src_row_bytes};
        const auto src = set.read(range, buf);
        if (first_nt == 0U && pad_nt == desc.nt) {
            std::memcpy(out.data(), src.data(), out.size());
            return;
        }
        const std::size_t copy_bytes = std::size_t{end_nt - first_nt} * tile_bytes;
        for (std::uint32_t k = 0; k < k_tile_count; ++k) {
            std::memcpy(
                out.data() + (std::size_t{k} * pad_nt * tile_bytes),
                src.data() + ((std::size_t{k} * desc.nt) + first_nt) * tile_bytes,
                copy_bytes);
        }
        return;
    }

    if (desc.layout == "bank_local_nmajor") {
        const std::uint32_t banks = desc.banks;
        const std::uint32_t kt = desc.kt;
        const std::uint64_t shard_bytes = std::uint64_t{desc.nt_per_bank} * kt * tile_bytes;
        for (std::uint32_t b = 0; b < banks; ++b) {
            const auto [valid_n, out_base] = card_bank_n_range(desc.nt, banks, b);
            const std::uint32_t b_lo = std::max(out_base, first_nt);
            const std::uint32_t b_hi = std::min(out_base + valid_n, end_nt);
            if (b_lo >= b_hi) {
                continue;
            }
            const FileRange range{st.shard, st.info->offset + (std::uint64_t{b} * desc.bank_stride_bytes), shard_bytes};
            const auto src = set.read(range, buf);
            for (std::uint32_t ng = b_lo; ng < b_hi; ++ng) {
                const std::uint32_t nl = ng - out_base;
                const std::uint32_t dst_n = ng - first_nt;
                for (std::uint32_t k = 0; k < k_tile_count; ++k) {
                    const std::uint32_t src_k = k_tile_start + k;
                    std::memcpy(
                        out.data() + ((std::size_t{k} * pad_nt) + dst_n) * tile_bytes,
                        src.data() + ((std::size_t{nl} * kt) + src_k) * tile_bytes,
                        tile_bytes);
                }
            }
        }
        return;
    }

    throw std::invalid_argument("qwen4 gguf: unsupported Card dense layout '" + desc.layout + "'");
}

// Decodes a single TTIOM_Q8_CODE_SCALE tile (1,088 B code + 64 B binary16 scale strip) into a 2,048 B BF16 tile.
void decode_q8_tile_to_bf16(std::span<const std::byte> code_tile, const std::byte* scale_strip, std::byte* dst_tile) {
    std::array<std::int8_t, 1024> codes{};
    std::array<float, 32> scales{};
    ops::q8_decode_tile(code_tile, codes);
    for (std::uint32_t j = 0; j < 32U; ++j) {
        std::uint16_t d_bits = 0;
        std::memcpy(&d_bits, scale_strip + (std::size_t{j} * sizeof(std::uint16_t)), sizeof(d_bits));
        scales[j] = ops::q8_widen_binary16(d_bits);
    }
    for (std::uint32_t face_r = 0; face_r < 2U; ++face_r) {
        for (std::uint32_t face_c = 0; face_c < 2U; ++face_c) {
            const std::uint32_t face = (face_r * 2U) + face_c;
            for (std::uint32_t r = 0; r < 16U; ++r) {
                const std::uint32_t kr = (face_r * 16U) + r;
                for (std::uint32_t c = 0; c < 16U; ++c) {
                    const std::uint32_t nc = (face_c * 16U) + c;
                    const float val = static_cast<float>(codes[(kr * 32U) + nc]) * scales[nc];
                    const std::uint16_t bf16 = dense::float_to_bf16_finite(val);
                    const std::size_t elem_off = (std::size_t{face} * 256U) + (std::size_t{r} * 16U) + c;
                    std::memcpy(dst_tile + (elem_off * sizeof(std::uint16_t)), &bf16, sizeof(bf16));
                }
            }
        }
    }
}

// Host-decodes a [k_tile_start .. k_tile_start + k_tile_count) x [first_col .. first_col + padded_cols) slice of a
// bank_local_nmajor TTIOM_Q8_CODE_SCALE Card tensor into standard BF16 TILED_NFACES pages (2,048 B/tile).
void decode_card_q8_to_bf16_slice(
    const GgufSet& set,
    const ShardTensor& st,
    const CardTensorDesc& desc,
    std::uint32_t first_col,
    std::uint32_t padded_cols,
    std::uint32_t k_tile_start,
    std::uint32_t k_tile_count,
    std::vector<std::byte>& out) {
    if (desc.layout != "bank_local_nmajor") {
        throw std::invalid_argument("qwen4 gguf: unsupported Card Q8 layout '" + desc.layout + "' for BF16 decode");
    }
    if (first_col % dense::kTileDim != 0U) {
        throw std::invalid_argument("qwen4 gguf: Card Q8 BF16 decode first_col must be a multiple of 32");
    }
    const std::uint32_t pad_nt = (padded_cols + dense::kTileDim - 1U) / dense::kTileDim;
    const std::uint32_t first_nt = first_col / dense::kTileDim;
    out.assign(std::size_t{k_tile_count} * pad_nt * dense::kBf16TileBytes, std::byte{0});
    if (first_nt >= desc.nt) {
        return;
    }
    const std::uint32_t end_nt = std::min(desc.nt, first_nt + pad_nt);
    const std::uint32_t banks = desc.banks;
    const std::uint32_t kt = desc.kt;
    const std::uint64_t code_shard_bytes = std::uint64_t{desc.nt_per_bank} * kt * ops::kQ8CodeTileBytes;
    const std::uint64_t scale_shard_bytes = std::uint64_t{desc.nt_per_bank} * kt * ops::kQ8ScaleStripBytes;

    io::AlignedBuffer code_buf;
    io::AlignedBuffer scale_buf;

    for (std::uint32_t b = 0; b < banks; ++b) {
        const auto [valid_n, out_base] = card_bank_n_range(desc.nt, banks, b);
        const std::uint32_t b_lo = std::max(out_base, first_nt);
        const std::uint32_t b_hi = std::min(out_base + valid_n, end_nt);
        if (b_lo >= b_hi) {
            continue;
        }
        const std::uint64_t bank_base = st.info->offset + (std::uint64_t{b} * desc.bank_stride_bytes);
        const auto code_src = set.read(FileRange{st.shard, bank_base, code_shard_bytes}, code_buf);
        const auto scale_src =
            set.read(FileRange{st.shard, bank_base + desc.scale_offset_bytes, scale_shard_bytes}, scale_buf);

        for (std::uint32_t ng = b_lo; ng < b_hi; ++ng) {
            const std::uint32_t nl = ng - out_base;
            const std::uint32_t dst_n = ng - first_nt;
            for (std::uint32_t k = 0; k < k_tile_count; ++k) {
                const std::uint32_t src_k = k_tile_start + k;
                const std::size_t tile_idx = (std::size_t{nl} * kt) + src_k;
                std::byte* dst_tile = out.data() + (((std::size_t{k} * pad_nt) + dst_n) * dense::kBf16TileBytes);
                decode_q8_tile_to_bf16(
                    code_src.subspan(tile_idx * ops::kQ8CodeTileBytes, ops::kQ8CodeTileBytes),
                    scale_src.data() + (tile_idx * ops::kQ8ScaleStripBytes),
                    dst_tile);
            }
        }
    }
}

// Host-decodes a bank_local_nmajor TTIOM_Q8_CODE_SCALE Card tensor into WIDTH_SHARDED host [nl][b][kt] BF16 tiles.
void decode_card_q8_to_bf16_bank_local(
    const GgufSet& set, const ShardTensor& st, const CardTensorDesc& desc, std::vector<std::byte>& out) {
    if (desc.layout != "bank_local_nmajor") {
        throw std::invalid_argument(
            "qwen4 gguf: unsupported Card Q8 layout '" + desc.layout + "' for bank-local BF16 decode");
    }
    const std::uint32_t banks = desc.banks;
    const std::uint32_t kt = desc.kt;
    const std::uint32_t nt_per_bank = desc.nt_per_bank;
    const std::uint64_t code_shard_bytes = std::uint64_t{nt_per_bank} * kt * ops::kQ8CodeTileBytes;
    const std::uint64_t scale_shard_bytes = std::uint64_t{nt_per_bank} * kt * ops::kQ8ScaleStripBytes;
    out.assign(std::size_t{nt_per_bank} * banks * kt * dense::kBf16TileBytes, std::byte{0});

    io::AlignedBuffer code_buf;
    io::AlignedBuffer scale_buf;
    for (std::uint32_t b = 0; b < banks; ++b) {
        const auto [valid_n, out_base] = card_bank_n_range(desc.nt, banks, b);
        if (valid_n == 0U) {
            continue;
        }
        const std::uint64_t bank_base = st.info->offset + (std::uint64_t{b} * desc.bank_stride_bytes);
        const auto code_src = set.read(FileRange{st.shard, bank_base, code_shard_bytes}, code_buf);
        const auto scale_src =
            set.read(FileRange{st.shard, bank_base + desc.scale_offset_bytes, scale_shard_bytes}, scale_buf);
        for (std::uint32_t nl = 0; nl < valid_n; ++nl) {
            for (std::uint32_t k = 0; k < kt; ++k) {
                const std::size_t tile_idx = (std::size_t{nl} * kt) + k;
                std::byte* dst_tile =
                    out.data() + (((((std::size_t{nl} * banks) + b) * kt) + k) * dense::kBf16TileBytes);
                decode_q8_tile_to_bf16(
                    code_src.subspan(tile_idx * ops::kQ8CodeTileBytes, ops::kQ8CodeTileBytes),
                    scale_src.data() + (tile_idx * ops::kQ8ScaleStripBytes),
                    dst_tile);
            }
        }
    }
}

tt::tt_metal::MathFidelity math_fidelity_of(dense::Fidelity f) {
    switch (f) {
        case dense::Fidelity::HiFi4: return tt::tt_metal::MathFidelity::HiFi4;
        case dense::Fidelity::HiFi2: return tt::tt_metal::MathFidelity::HiFi2;
        case dense::Fidelity::LoFi: return tt::tt_metal::MathFidelity::LoFi;
    }
    throw std::invalid_argument("qwen4 gguf: unknown fidelity");
}

dense::Fidelity default_fidelity(
    std::string_view family, ttnn::DataType dtype, const Precision& precision, bool head_shortlist = false) {
    if (head_shortlist) {
        if (dtype == ttnn::DataType::BFLOAT8_B) {
            return dense::Fidelity::HiFi2;
        }
        if (dtype == ttnn::DataType::BFLOAT4_B) {
            return dense::Fidelity::LoFi;
        }
    }
    if (family == "gr_hc") {
        return precision.hc ? dense::Fidelity::HiFi4 : dense::Fidelity::HiFi2;
    }
    if (family == "router") {
        return precision.router ? dense::Fidelity::HiFi4 : dense::Fidelity::HiFi2;
    }
    return dense::Fidelity::HiFi4;
}

bool dense_stream_eligible(std::uint32_t rows, std::uint32_t cols) {
    // Standalone 2-D projections are whole-tile matrices; norms, biases and conv taps have a non-tile dimension.
    return rows % dense::kTileDim == 0U && cols % dense::kTileDim == 0U;
}

bool q8_consumer_wired(std::string_view family) {
    return family == "gdn_qkv" || family == "gdn_z" || family == "gdn_out" || family == "lm_head" ||
           family == "gr_hc" || family == "qsa_q" || family == "qsa_k" || family == "qsa_v" || family == "qsa_o" ||
           family == "shared";
}

// Resolves and validates one matrix's plan from its own GgufSet sources and the effective sharded table.
struct PlanContext {
    const GgufSet* set = nullptr;
    const GgufPlanOptions* options = nullptr;
    dense::MatrixRole role = dense::MatrixRole::Backbone;
    std::span<const dense::ds::Entry> table;

    dense::MatrixConstraints constraints_for(std::string_view internal_name) const {
        dense::MatrixConstraints c;
        c.dram_banks = options->dram_banks;
        c.dram_cores = options->dram_cores;
        const dense::ds::Entry* e = dense::ds::entry(table, gguf_table_key(internal_name));
        if (e != nullptr && e->readers > 0U) {
            c.readers = e->readers;
            c.chunks = e->chunks;
            c.out = e->out;
            c.pads = e->pads;
        }
        return c;
    }

    dense::DensePolicy legacy_policy() const {
        dense::DensePolicy p = options->policy;
        p.q8_codes = false;
        p.lossy.erase(std::remove(p.lossy.begin(), p.lossy.end(), "shared"), p.lossy.end());
        p.lossy_fidelity.erase(
            std::remove_if(
                p.lossy_fidelity.begin(),
                p.lossy_fidelity.end(),
                [](const auto& entry) { return entry.first == "shared"; }),
            p.lossy_fidelity.end());
        return p;
    }

    ops::DenseStreamDeviceInfo dense_stream_device() const {
        if (options->dense_stream_device) {
            return *options->dense_stream_device;
        }
        return synthetic_dense_stream_device_info(options->dram_banks, options->dram_cores);
    }

    struct ResolvedOverride {
        ttnn::DataType dtype = ttnn::DataType::BFLOAT16;
        dense::Fidelity fidelity = dense::Fidelity::HiFi4;
        bool explicit_dtype_override = false;
    };

    bool all_auto_bfp8_sources(std::span<const std::string_view> sources) const {
        if (sources.empty()) {
            return false;
        }
        for (const std::string_view source : sources) {
            const gguf::Type type = require_tensor(*set, source).info->type;
            if (type != gguf::Type::Q6_K && type != gguf::Type::Q5_K && type != gguf::Type::Q4_K &&
                type != gguf::Type::MXFP4) {
                return false;
            }
        }
        return true;
    }

    ResolvedOverride resolve_override(
        std::string_view internal_name,
        std::span<const std::string_view> sources,
        ttnn::DataType hook_dtype = ttnn::DataType::BFLOAT16,
        bool head_shortlist = false) const {
        const std::string_view family = matrix_family(internal_name);
        ResolvedOverride out{
            .dtype = hook_dtype, .fidelity = default_fidelity(family, hook_dtype, options->precision, head_shortlist)};
        if (options->dense_override_for) {
            if (const std::optional<dense::MatrixOverride> ov = options->dense_override_for(role, internal_name)) {
                if (head_shortlist) {
                    throw std::invalid_argument(
                        "qwen4 gguf: " + std::string(internal_name) +
                        " cannot combine head_dtype shortlist with dense_override_for");
                }
                if (ov->logical) {
                    out.explicit_dtype_override = true;
                    if (*ov->logical == dense::LogicalFormat::Bfp8B) {
                        if (!is_compact_eligible_family(family)) {
                            throw std::invalid_argument(
                                "qwen4 gguf: protected matrix " + std::string(internal_name) + " cannot use BFLOAT8_B");
                        }
                        out.dtype = ttnn::DataType::BFLOAT8_B;
                    } else if (*ov->logical == dense::LogicalFormat::Bf16) {
                        out.dtype = ttnn::DataType::BFLOAT16;
                    } else {
                        throw std::invalid_argument(
                            "qwen4 gguf: unsupported logical format override for " + std::string(internal_name));
                    }
                }
                if (ov->fidelity) {
                    if (!is_compact_eligible_family(family)) {
                        throw std::invalid_argument(
                            "qwen4 gguf: protected matrix " + std::string(internal_name) + " cannot override fidelity");
                    }
                    out.fidelity = *ov->fidelity;
                }
            }
        }
        if (!out.explicit_dtype_override && !head_shortlist && out.dtype == ttnn::DataType::BFLOAT16 &&
            options->policy.auto_bfp8 && is_compact_eligible_family(family) && all_auto_bfp8_sources(sources)) {
            out.dtype = ttnn::DataType::BFLOAT8_B;
        }
        return out;
    }

    ResolvedOverride resolve_override1(
        std::string_view internal_name,
        std::string_view source,
        ttnn::DataType hook_dtype = ttnn::DataType::BFLOAT16,
        bool head_shortlist = false) const {
        const std::array<std::string_view, 1> sources{source};
        return resolve_override(internal_name, sources, hook_dtype, head_shortlist);
    }

    ResolvedOverride effective_lossy_target(
        std::string_view internal_name, std::span<const std::string_view> sources, const ResolvedOverride& ov) const {
        if (ov.explicit_dtype_override || ov.dtype == ttnn::DataType::BFLOAT8_B ||
            ov.dtype == ttnn::DataType::BFLOAT4_B || sources.empty()) {
            return ov;
        }
        const std::string_view family = matrix_family(internal_name);
        if (family == "shared" || !options->policy.lossy_selected(family)) {
            return ov;
        }
        for (const std::string_view source : sources) {
            if (require_tensor(*set, source).info->type != gguf::Type::BF16) {
                return ov;
            }
        }
        return ResolvedOverride{
            .dtype = ttnn::DataType::BFLOAT8_B,
            .fidelity = options->policy.fidelity_override(family).value_or(ov.fidelity)};
    }

    std::optional<DenseStreamChoice> dense_stream_choice(
        std::string_view internal_name,
        std::uint32_t K,
        std::uint32_t N,
        ttnn::DataType stage_dtype,
        dense::Fidelity fidelity = dense::Fidelity::HiFi4) const {
        if (!options->policy.stream) {
            return std::nullopt;
        }
        std::optional<ops::WeightFormat> wf;
        if (stage_dtype == ttnn::DataType::BFLOAT16) {
            wf = ops::WeightFormat::Bf16;
        } else if (stage_dtype == ttnn::DataType::BFLOAT8_B) {
            wf = ops::WeightFormat::Bfp8B;
        } else {
            return std::nullopt;
        }
        const std::string_view key = gguf_table_key(internal_name);
        const auto site = standalone_dense_stream_site(
            key, options->gdn_proj, options->gdn_norm, options->gr_fused, options->qsa_fused, options->precision);
        if (!site) {
            return std::nullopt;
        }
        if (site->reordered_only && !options->policy.reordered) {
            return std::nullopt;
        }
        const ops::DenseStreamDeviceInfo dev = dense_stream_device();
        const auto choice = select_dense_stream_choice(
            dev,
            K,
            N,
            *wf,
            site->x_dtype,
            site->out_dtype,
            math_fidelity_of(fidelity),
            *site,
            /*rows=*/1U,
            DenseStreamRowRegime::Decode,
            options->policy.reordered);
        if (site->reordered_only && (!choice || choice->k_order != dense::KOrder::Reordered)) {
            return std::nullopt;
        }
        return choice;
    }

    dense::MatrixPlan resolve_impl(
        std::string_view internal_name,
        std::span<const std::string_view> sources,
        std::uint32_t rows,
        std::uint32_t cols,
        ttnn::DataType stage_dtype,
        std::optional<dense::LayoutKind> layout,
        dense::KOrder k_order,
        const dense::DensePolicy& policy,
        bool q8_scale_groups_intact,
        bool q8_head_shortlist,
        std::optional<dense::Fidelity> fidelity_override,
        bool explicit_dtype_override) const {
        if (options->dense_override_for && !fidelity_override) {
            (void)resolve_override(internal_name, sources, stage_dtype, q8_head_shortlist);
        }
        const std::string_view family = matrix_family(internal_name);
        dense::MatrixRequest req;
        req.internal_name = std::string(internal_name);
        req.role = role;
        req.family = std::string(family);
        req.sources.reserve(sources.size());
        for (const std::string_view source : sources) {
            const ShardTensor st = require_tensor(*set, source);
            dense::MatrixSource ms;
            ms.type = st.info->type;
            ms.dims.reserve(st.info->ne.size());
            for (const std::uint64_t dim : st.info->ne) {
                ms.dims.push_back(static_cast<std::uint32_t>(dim));
            }
            req.sources.push_back(std::move(ms));
        }
        req.rows = rows;
        req.cols = cols;
        req.stage_dtype = stage_dtype;
        req.fidelity = fidelity_override ? *fidelity_override
                                         : default_fidelity(family, stage_dtype, options->precision, q8_head_shortlist);
        req.gr_fused = options->gr_fused;
        req.qsa_fused = options->qsa_fused;
        req.stream_eligible = dense_stream_eligible(rows, cols);
        req.q8_scale_groups_intact = q8_scale_groups_intact;
        req.q8_head_shortlist = q8_head_shortlist;
        req.q8_consumer_available = options->q8_include_unwired_pages || q8_consumer_wired(family);
        req.explicit_dtype_override = explicit_dtype_override;
        const dense::MatrixConstraints constraints = constraints_for(internal_name);
        req.layout =
            layout ? *layout
                   : (constraints.readers > 0U ? dense::LayoutKind::WidthSharded : dense::LayoutKind::Interleaved);
        req.k_order = k_order;
        // The Drafter's mtp.* tops keep their legacy plans: Q8 code and lossy Shared Expert selection never apply.
        dense::DensePolicy mtp_policy;
        const dense::DensePolicy* effective_policy = &policy;
        if (internal_name.starts_with("mtp.")) {
            mtp_policy = legacy_policy();
            effective_policy = &mtp_policy;
        }
        dense::MatrixPlan plan = dense::resolve_matrix_plan(req, *effective_policy, constraints);
        dense::validate_matrix_plan(plan);
        return plan;
    }

    dense::MatrixPlan resolve(
        std::string_view internal_name,
        std::span<const std::string_view> sources,
        std::uint32_t rows,
        std::uint32_t cols,
        ttnn::DataType stage_dtype,
        std::optional<dense::LayoutKind> layout = std::nullopt,
        bool q8_scale_groups_intact = true,
        bool q8_head_shortlist = false,
        dense::KOrder k_order = dense::KOrder::Standard,
        std::optional<dense::Fidelity> fidelity_override = std::nullopt,
        bool explicit_dtype_override = false) const {
        return resolve_impl(
            internal_name,
            sources,
            rows,
            cols,
            stage_dtype,
            layout,
            k_order,
            options->policy,
            q8_scale_groups_intact,
            q8_head_shortlist,
            fidelity_override,
            explicit_dtype_override);
    }

    dense::MatrixPlan resolve_legacy(
        std::string_view internal_name,
        std::span<const std::string_view> sources,
        std::uint32_t rows,
        std::uint32_t cols,
        ttnn::DataType stage_dtype,
        std::optional<dense::LayoutKind> layout = std::nullopt,
        dense::KOrder k_order = dense::KOrder::Standard,
        std::optional<dense::Fidelity> fidelity_override = std::nullopt,
        bool explicit_dtype_override = false) const {
        return resolve_impl(
            internal_name,
            sources,
            rows,
            cols,
            stage_dtype,
            layout,
            k_order,
            legacy_policy(),
            true,
            false,
            fidelity_override,
            explicit_dtype_override);
    }

    dense::MatrixPlan resolve1(
        std::string_view internal_name,
        std::string_view source,
        std::uint32_t rows,
        std::uint32_t cols,
        ttnn::DataType stage_dtype,
        std::optional<dense::LayoutKind> layout = std::nullopt,
        bool q8_scale_groups_intact = true,
        bool q8_head_shortlist = false,
        dense::KOrder k_order = dense::KOrder::Standard,
        std::optional<dense::Fidelity> fidelity_override = std::nullopt,
        bool explicit_dtype_override = false) const {
        const std::array<std::string_view, 1> sources{source};
        return resolve(
            internal_name,
            sources,
            rows,
            cols,
            stage_dtype,
            layout,
            q8_scale_groups_intact,
            q8_head_shortlist,
            k_order,
            fidelity_override,
            explicit_dtype_override);
    }

    dense::MatrixPlan resolve_legacy1(
        std::string_view internal_name,
        std::string_view source,
        std::uint32_t rows,
        std::uint32_t cols,
        ttnn::DataType stage_dtype,
        std::optional<dense::LayoutKind> layout = std::nullopt,
        dense::KOrder k_order = dense::KOrder::Standard,
        std::optional<dense::Fidelity> fidelity_override = std::nullopt,
        bool explicit_dtype_override = false) const {
        const std::array<std::string_view, 1> sources{source};
        return resolve_legacy(
            internal_name,
            sources,
            rows,
            cols,
            stage_dtype,
            layout,
            k_order,
            fidelity_override,
            explicit_dtype_override);
    }
};

std::size_t row_byte_width(const gguf::TensorInfo& info, std::uint32_t cols) {
    const gguf::TypeTraits tr = gguf::traits(info.type);
    if (cols % tr.block_elems != 0U) {
        throw std::invalid_argument(
            "qwen4 gguf: " + info.name + " ne[0]=" + std::to_string(cols) + " not a multiple of block_elems");
    }
    return (std::size_t{cols} / tr.block_elems) * tr.block_bytes;
}

void check_2d_shape(const gguf::TensorInfo& info, std::uint32_t ne0, std::uint32_t ne1, bool allow_1d = false) {
    const bool ok_2d = info.ne.size() == 2 && info.ne[0] == ne0 && info.ne[1] == ne1;
    const bool ok_1d = allow_1d && ne1 == 1U && info.ne.size() == 1 && info.ne[0] == ne0;
    if (!ok_2d && !ok_1d) {
        throw std::invalid_argument(
            std::format("qwen4 gguf: {} has unexpected shape (expected [{}, {}])", info.name, ne0, ne1));
    }
    const std::size_t rb = row_byte_width(info, ne0);
    if (info.size != std::uint64_t{ne1} * rb) {
        throw std::invalid_argument("qwen4 gguf: " + info.name + " byte size mismatch");
    }
}

void check_norm_shape(const gguf::TensorInfo& info, std::uint32_t total, std::uint32_t ne0_2d, std::uint32_t ne1_2d) {
    const bool ok_1d = info.ne.size() == 1 && info.ne[0] == total;
    const bool ok_2d = ne1_2d > 1U && info.ne.size() == 2 && info.ne[0] == ne0_2d && info.ne[1] == ne1_2d;
    if (!ok_1d && !ok_2d) {
        throw std::invalid_argument(
            std::format("qwen4 gguf: {} has unexpected norm shape (expected {} elements)", info.name, total));
    }
    const std::uint32_t row_cols = ok_2d ? ne0_2d : total;
    const std::uint32_t rows = ok_2d ? ne1_2d : 1U;
    const std::size_t rb = row_byte_width(info, row_cols);
    if (info.size != std::uint64_t{rows} * rb) {
        throw std::invalid_argument("qwen4 gguf: " + info.name + " byte size mismatch");
    }
}

void check_conv1d_shape(const gguf::TensorInfo& info, std::uint32_t taps, std::uint32_t channels) {
    const bool ok_2d = info.ne.size() == 2 && info.ne[0] == taps && info.ne[1] == channels;
    const bool ok_3d = info.ne.size() == 3 && info.ne[0] == taps && info.ne[1] == 1U && info.ne[2] == channels;
    if (!ok_2d && !ok_3d) {
        throw std::invalid_argument(
            std::format("qwen4 gguf: {} has unexpected conv1d shape (expected [{}, {}])", info.name, taps, channels));
    }
    const std::size_t rb = row_byte_width(info, taps);
    if (info.size != std::uint64_t{channels} * rb) {
        throw std::invalid_argument("qwen4 gguf: " + info.name + " byte size mismatch");
    }
}

// Reads rows [row_begin, row_begin + row_count) of a [cols, total_rows] tensor and dequantizes to bf16 bytes.
void read_rows_bf16(
    const GgufSet& set,
    const ShardTensor& st,
    std::uint32_t cols,
    std::uint32_t row_begin,
    std::uint32_t row_count,
    std::vector<std::byte>& out) {
    const std::size_t rb = row_byte_width(*st.info, cols);
    io::AlignedBuffer io_buf;
    const std::span<const std::byte> raw = set.read(
        FileRange{
            .file = st.shard,
            .offset = st.info->offset + (std::uint64_t{row_begin} * rb),
            .size = std::uint64_t{row_count} * rb},
        io_buf);
    dense::dequantize_rows_to_bf16(st.info->type, raw, row_count, cols, out);
}

// Reads rows [row_begin, row_begin + row_count) of a [cols, total_rows] tensor and dequantizes to float32.
void read_rows_f32(
    const GgufSet& set,
    const ShardTensor& st,
    std::uint32_t cols,
    std::uint32_t row_begin,
    std::uint32_t row_count,
    std::vector<float>& out) {
    const std::size_t rb = row_byte_width(*st.info, cols);
    io::AlignedBuffer io_buf;
    const std::span<const std::byte> raw = set.read(
        FileRange{
            .file = st.shard,
            .offset = st.info->offset + (std::uint64_t{row_begin} * rb),
            .size = std::uint64_t{row_count} * rb},
        io_buf);
    dense::dequantize_rows_to_f32(st.info->type, raw, row_count, cols, out);
}

void zero_tiles_bf16(std::uint32_t rows, std::uint32_t cols, std::vector<std::byte>& out) {
    const std::uint32_t rt = (rows + dense::kTileDim - 1U) / dense::kTileDim;
    const std::uint32_t ct = (cols + dense::kTileDim - 1U) / dense::kTileDim;
    out.assign(std::size_t{rt} * ct * dense::kBf16TileBytes, std::byte{0});
}

void zero_tiles_bfp8(std::uint32_t rows, std::uint32_t cols, std::vector<std::byte>& out) {
    const std::uint32_t rt = (rows + dense::kTileDim - 1U) / dense::kTileDim;
    const std::uint32_t ct = (cols + dense::kTileDim - 1U) / dense::kTileDim;
    out.assign(std::size_t{rt} * ct * dense::kBfp8TileBytes, std::byte{0});
}

void slice_kn_bf16(
    std::span<const std::byte> all_rows,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t first_col,
    std::uint32_t padded_cols,
    std::vector<std::byte>& out) {
    if (first_col >= N) {
        zero_tiles_bf16(K, padded_cols, out);
        return;
    }
    const std::uint32_t valid_n = std::min(N - first_col, padded_cols);
    const std::size_t row_bytes = std::size_t{K} * sizeof(std::uint16_t);
    dense::tilize_kn_bf16(
        all_rows.subspan(std::size_t{first_col} * row_bytes, std::size_t{valid_n} * row_bytes),
        K,
        valid_n,
        padded_cols,
        out);
}

void slice_kn_f32_to_bf16(
    std::span<const float> all_rows,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t first_col,
    std::uint32_t padded_cols,
    std::vector<std::byte>& out) {
    if (first_col >= N) {
        zero_tiles_bf16(K, padded_cols, out);
        return;
    }
    const std::uint32_t valid_n = std::min(N - first_col, padded_cols);
    dense::tilize_kn_f32_to_bf16(
        all_rows.subspan(std::size_t{first_col} * K, std::size_t{valid_n} * K), K, valid_n, padded_cols, out);
}

void slice_kn_f32_to_bfp8(
    std::span<const float> all_rows,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t first_col,
    std::uint32_t padded_cols,
    std::vector<std::byte>& out) {
    if (first_col >= N) {
        zero_tiles_bfp8(K, padded_cols, out);
        return;
    }
    const std::uint32_t valid_n = std::min(N - first_col, padded_cols);
    dense::tilize_kn_f32_to_bfp8(
        all_rows.subspan(std::size_t{first_col} * K, std::size_t{valid_n} * K), K, valid_n, padded_cols, out);
}

// TT RoPE permutation on a 1-D vector of length d with rotary width r (docs/formats.md § Weight conventions).
void rope_permute_vec(std::span<float> dst, std::span<const float> src, std::uint32_t d, std::uint32_t r) {
    const std::uint32_t non_rot = d - r;
    for (std::uint32_t j = 0; j < non_rot; ++j) {
        dst[j] = src[r + j];
    }
    const std::uint32_t half = r / 2U;
    for (std::uint32_t i = 0; i < half; ++i) {
        dst[non_rot + (2U * i)] = src[i];
        dst[non_rot + (2U * i) + 1U] = src[i + half];
    }
}

// Source row of output row `local_row` within one TT RoPE-permuted head (identity past `head_dim`).
std::uint32_t rope_permuted_row(std::uint32_t head_dim, std::uint32_t r, std::uint32_t local_row) {
    if (local_row >= head_dim) {
        return local_row;
    }
    const std::uint32_t non_rot = head_dim - r;
    if (local_row < non_rot) {
        return r + local_row;
    }
    const std::uint32_t k = local_row - non_rot;
    const std::uint32_t i = k / 2U;
    return (k % 2U == 0U) ? i : i + (r / 2U);
}

// Applies TT RoPE permutation to the first `head_dim` rows of each head (stride `head_stride` rows per head).
void rope_permute_rows(
    std::vector<float>& rows,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    std::uint32_t head_stride,
    std::uint32_t r,
    std::uint32_t K) {
    std::vector<float> tmp(std::size_t{head_dim} * K);
    const std::size_t row_bytes = std::size_t{K} * sizeof(float);
    for (std::uint32_t h = 0; h < n_heads; ++h) {
        float* base = rows.data() + (std::size_t{h} * head_stride * K);
        for (std::uint32_t j = 0; j < head_dim; ++j) {
            const std::uint32_t src = rope_permuted_row(head_dim, r, j);
            std::memcpy(tmp.data() + (std::size_t{j} * K), base + (std::size_t{src} * K), row_bytes);
        }
        std::memcpy(base, tmp.data(), tmp.size() * sizeof(float));
    }
}

std::uint32_t vhead_source_head(std::uint32_t h, std::uint32_t nk, std::uint32_t nv) {
    const std::uint32_t r = nv / nk;
    const std::uint32_t a = h / r;
    const std::uint32_t b = h % r;
    return (b * nk) + a;
}

// Output head `h` -> source head, expanded to `rows_per_head` output rows (or K blocks for GDN out).
std::vector<std::uint32_t> vhead_row_map(std::uint32_t nk, std::uint32_t nv, std::uint32_t rows_per_head) {
    std::vector<std::uint32_t> map(std::size_t{nv} * rows_per_head);
    for (std::uint32_t h = 0; h < nv; ++h) {
        const std::uint32_t g = vhead_source_head(h, nk, nv);
        for (std::uint32_t i = 0; i < rows_per_head; ++i) {
            map[std::size_t{h} * rows_per_head + i] = g * rows_per_head + i;
        }
    }
    return map;
}

// Un-reorders GDN V-heads from GGUF tiled order (r, nk, block_elems) back to HF grouped order (nk, r, block_elems).
template <typename T>
void unreorder_v_heads_blocks(T* dst, const T* src, std::uint32_t nk, std::uint32_t nv, std::size_t block_elems) {
    if (nk == nv) {
        if (dst != src) {
            std::memcpy(dst, src, std::size_t{nv} * block_elems * sizeof(T));
        }
        return;
    }
    for (std::uint32_t h = 0; h < nv; ++h) {
        const std::uint32_t g = vhead_source_head(h, nk, nv);
        std::memcpy(
            dst + (std::size_t{h} * block_elems), src + (std::size_t{g} * block_elems), block_elems * sizeof(T));
    }
}

void pack_bf16_tiles_to_bfp(std::span<const std::byte> bf16_tiles, ttnn::DataType dtype, std::vector<std::byte>& out) {
    const std::size_t n_tiles = bf16_tiles.size() / dense::kBf16TileBytes;
    const std::size_t out_tile_bytes = (dtype == ttnn::DataType::BFLOAT8_B) ? 1088U : 576U;
    out.resize(n_tiles * out_tile_bytes);
    const std::size_t threads = std::min<std::size_t>(8, std::max<std::size_t>(1, n_tiles / 256));
    const auto worker = [&](std::size_t tid) {
        std::array<float, 1024> tile_f32{};
        for (std::size_t t = tid; t < n_tiles; t += threads) {
            const std::byte* src = bf16_tiles.data() + (t * dense::kBf16TileBytes);
            for (std::size_t i = 0; i < 1024; ++i) {
                std::uint16_t bits = 0;
                std::memcpy(&bits, src + (i * 2), 2);
                tile_f32[i] = std::bit_cast<float>(std::uint32_t{bits} << 16);
            }
            const std::vector<std::uint32_t> packed =
                (dtype == ttnn::DataType::BFLOAT8_B)
                    ? pack_as_bfp8_tiles<float>(ttsl::make_const_span(tile_f32), /*row_major_input=*/false, false)
                    : pack_as_bfp4_tiles<float>(ttsl::make_const_span(tile_f32), /*row_major_input=*/false, false);
            std::memcpy(out.data() + (t * out_tile_bytes), packed.data(), out_tile_bytes);
        }
    };
    if (threads == 1) {
        worker(0);
    } else {
        std::vector<std::jthread> pool;
        pool.reserve(threads);
        for (std::size_t tid = 0; tid < threads; ++tid) {
            pool.emplace_back(worker, tid);
        }
    }
}

using Q8Error = std::optional<ops::Q8CodeError>;

struct RawRows {
    std::vector<std::byte> bytes;
    std::uint32_t rows = 0;
    std::size_t row_bytes = 0;
};

// Reads GGUF output rows [row_begin, row_begin + row_count) raw (Q8_0 blocks or BF16 bytes) without dequantizing.
RawRows read_raw_rows(
    const GgufSet& set,
    std::string_view name,
    std::uint32_t K,
    std::uint32_t row_begin,
    std::uint32_t row_count,
    bool require_q8) {
    const ShardTensor st = require_tensor(set, name);
    if (require_q8 && st.info->type != gguf::Type::Q8_0) {
        throw std::invalid_argument("qwen4 gguf: Q8 page producer requires a Q8_0 source (" + std::string(name) + ")");
    }
    RawRows out;
    out.rows = row_count;
    out.row_bytes = row_byte_width(*st.info, K);
    if (row_count == 0U) {
        return out;
    }
    if (st.info->ne.size() < 2U || std::uint64_t{row_begin} + row_count > st.info->ne[1]) {
        throw std::invalid_argument("qwen4 gguf: " + std::string(name) + " row range out of bounds");
    }
    io::AlignedBuffer io_buf;
    const std::span<const std::byte> raw = set.read(
        FileRange{
            .file = st.shard,
            .offset = st.info->offset + (std::uint64_t{row_begin} * out.row_bytes),
            .size = std::uint64_t{row_count} * out.row_bytes},
        io_buf);
    out.bytes.assign(raw.begin(), raw.end());
    return out;
}

// Gathers output rows by map (index into the concatenation of segments; -1 is a zero row).
std::vector<std::byte> gather_raw_rows(
    std::span<const RawRows> segments, const std::vector<std::int32_t>& map, std::size_t row_bytes) {
    std::vector<std::byte> out(map.size() * row_bytes, std::byte{0});
    std::vector<std::size_t> offsets(segments.size() + 1U, 0U);
    for (std::size_t i = 0; i < segments.size(); ++i) {
        if (segments[i].row_bytes != row_bytes) {
            throw std::invalid_argument("qwen4 gguf: Q8 segment row width mismatch");
        }
        offsets[i + 1U] = offsets[i] + segments[i].rows;
    }
    for (std::size_t n = 0; n < map.size(); ++n) {
        const std::int32_t src = map[n];
        if (src < 0) {
            continue;
        }
        const std::size_t idx = static_cast<std::size_t>(src);
        if (idx >= offsets.back()) {
            throw std::invalid_argument("qwen4 gguf: Q8 row map index out of range");
        }
        std::size_t seg = 0;
        while (seg + 1U < segments.size() && idx >= offsets[seg + 1U]) {
            ++seg;
        }
        std::memcpy(
            out.data() + n * row_bytes, segments[seg].bytes.data() + (idx - offsets[seg]) * row_bytes, row_bytes);
    }
    return out;
}

std::vector<std::int32_t> identity_row_map(std::uint32_t rows) {
    std::vector<std::int32_t> map(rows);
    for (std::uint32_t i = 0; i < rows; ++i) {
        map[i] = static_cast<std::int32_t>(i);
    }
    return map;
}

std::vector<std::int32_t> padded_identity_row_map(std::uint32_t valid, std::uint32_t padded) {
    std::vector<std::int32_t> map(padded, -1);
    for (std::uint32_t i = 0; i < valid; ++i) {
        map[i] = static_cast<std::int32_t>(i);
    }
    return map;
}

Q8Error pack_q8_raw_logical(
    std::span<const std::byte> raw_blocks,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t banks,
    std::vector<std::byte>& code,
    std::vector<std::byte>& scale) {
    const ops::Q8CodeGeometry geom = ops::q8_code_geometry(K, N, banks);
    if (raw_blocks.size() != std::size_t{N} * geom.kt * ops::kQ8BlockBytes) {
        throw std::invalid_argument("qwen4 gguf: Q8 raw block payload size disagrees with geometry");
    }
    code.resize(geom.padded_code_bytes);
    scale.resize(geom.padded_scale_bytes);
    const Q8Error err = ops::pack_q8_0_bank_local(raw_blocks, K, N, banks, code, scale);
    if (err == ops::Q8CodeError::BadSize) {
        throw std::invalid_argument("qwen4 gguf: Q8 raw block payload size disagrees with geometry");
    }
    return err;
}

Q8Error pack_q8_bf16_logical(
    std::span<const std::uint16_t> bf16_kn,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t banks,
    std::vector<std::byte>& code,
    std::vector<std::byte>& scale) {
    const ops::Q8CodeGeometry geom = ops::q8_code_geometry(K, N, banks);
    if (bf16_kn.size() != std::size_t{K} * N) {
        throw std::invalid_argument("qwen4 gguf: BF16 Q8 carrier payload size disagrees with geometry");
    }
    code.resize(geom.padded_code_bytes);
    scale.resize(geom.padded_scale_bytes);
    const Q8Error err = ops::pack_bf16_bank_local(bf16_kn, K, N, banks, code, scale);
    if (err == ops::Q8CodeError::BadSize) {
        throw std::invalid_argument("qwen4 gguf: BF16 Q8 carrier payload size disagrees with geometry");
    }
    return err;
}

std::function<tt::tt_metal::TensorSpec(ttnn::MeshDevice&)> make_q8_code_device_spec(
    std::uint32_t K, std::uint32_t chunk_n, std::uint32_t banks) {
    return [K, chunk_n, banks](ttnn::MeshDevice& dev) {
        const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(dev);
        if (info.banks != banks) {
            throw std::invalid_argument(
                "qwen4 gguf: Q8 device DRAM banks (" + std::to_string(info.banks) + ") != planned banks (" +
                std::to_string(banks) + ")");
        }
        const ops::Q8CodeMatmulPlan plan = ops::plan_q8_code_matmul(K, chunk_n, info);
        const ops::Q8CodeGeometry& geom = plan.geometry;
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, geom.nt_per_bank * 32U, geom.banks * K}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::BFLOAT8_B,
                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                ops::q8_code_weight_memory_config(plan, dev)));
    };
}

std::function<tt::tt_metal::TensorSpec(ttnn::MeshDevice&)> make_q8_scale_device_spec(
    std::uint32_t K, std::uint32_t chunk_n, std::uint32_t banks) {
    return [K, chunk_n, banks](ttnn::MeshDevice& dev) {
        const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(dev);
        if (info.banks != banks) {
            throw std::invalid_argument(
                "qwen4 gguf: Q8 device DRAM banks (" + std::to_string(info.banks) + ") != planned banks (" +
                std::to_string(banks) + ")");
        }
        const ops::Q8CodeMatmulPlan plan = ops::plan_q8_code_matmul(K, chunk_n, info);
        const ops::Q8CodeGeometry& geom = plan.geometry;
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, geom.nt_per_bank, geom.banks * geom.kt * 32U}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::UINT16,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                ops::q8_code_scale_memory_config(plan, dev)));
    };
}

std::function<tt::tt_metal::TensorSpec(ttnn::MeshDevice&)> make_gr_down_q8_code_device_spec(
    std::uint32_t K, std::uint32_t n_packed, std::uint32_t banks) {
    return [K, n_packed, banks](ttnn::MeshDevice& dev) {
        const auto dg = dev.dram_grid_size();
        const std::uint32_t dev_banks = static_cast<std::uint32_t>(dg.x * dg.y);
        if (dev_banks != banks) {
            throw std::invalid_argument(
                "qwen4 gguf: gr_down Q8 device DRAM banks (" + std::to_string(dev_banks) + ") != planned banks (" +
                std::to_string(banks) + ")");
        }
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, n_packed, K}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::BFLOAT8_B,
                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                ops::gr_down_weight_memory_config(K, n_packed, ttnn::DataType::BFLOAT8_B, dev)));
    };
}

std::function<tt::tt_metal::TensorSpec(ttnn::MeshDevice&)> make_gr_down_q8_scale_device_spec(
    std::uint32_t K, std::uint32_t n_packed, std::uint32_t banks) {
    return [K, n_packed, banks](ttnn::MeshDevice& dev) {
        const auto dg = dev.dram_grid_size();
        const std::uint32_t dev_banks = static_cast<std::uint32_t>(dg.x * dg.y);
        if (dev_banks != banks) {
            throw std::invalid_argument(
                "qwen4 gguf: gr_down Q8 device DRAM banks (" + std::to_string(dev_banks) + ") != planned banks (" +
                std::to_string(banks) + ")");
        }
        const tt::tt_metal::CoreRangeSet dram_grid(tt::tt_metal::CoreRange({0, 0}, {dg.x - 1, dg.y - 1}));
        const tt::tt_metal::MemoryConfig mc(
            tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED,
            tt::tt_metal::BufferType::DRAM,
            tt::tt_metal::ShardSpec(dram_grid, {n_packed / 32U, K / banks}, tt::tt_metal::ShardOrientation::ROW_MAJOR));
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, n_packed / 32U, K}),
            tt::tt_metal::TensorLayout(ttnn::DataType::UINT16, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), mc));
    };
}

std::string q8_prefix_for(
    const PlanContext& ctx, std::string_view internal_name, std::span<const std::string_view> sources) {
    const ShardTensor st = require_tensor(*ctx.set, sources.front());
    if (matrix_family(internal_name) == "shared" && st.info->type == gguf::Type::BF16 &&
        ctx.options->policy.lossy_selected("shared")) {
        return "qwen4.dense_lossy";
    }
    return "qwen4.dense_q8_codes";
}

GgufTensorSpec attach_q8(
    GgufTensorSpec legacy, const dense::MatrixPlan& q8_plan, dense::Q8PageProducer produce, std::string prefix) {
    dense::Q8PageSpec desc;
    desc.produce = std::move(produce);
    desc.fallback_dtype = legacy.dtype;
    desc.fallback_produce_pages = std::move(legacy.produce_pages);
    desc.fallback_device_spec = std::move(legacy.device_spec);
    desc.fallback_plan = legacy.plan;
    desc.fallback_reason_prefix = std::move(prefix);
    const std::uint32_t banks = q8_plan.layout.banks;
    if (q8_plan.layout.kind == dense::LayoutKind::FusedGrDown) {
        const std::uint32_t n_packed = q8_plan.layout.padded_cols;
        desc.code_device_spec = make_gr_down_q8_code_device_spec(q8_plan.rows, n_packed, banks);
        desc.scale_device_spec = make_gr_down_q8_scale_device_spec(q8_plan.rows, n_packed, banks);
    } else {
        const std::uint32_t chunk_n = q8_plan.layout.chunks > 1U ? q8_plan.layout.chunk_tiles * 32U : q8_plan.cols;
        desc.code_device_spec = make_q8_code_device_spec(q8_plan.rows, chunk_n, banks);
        desc.scale_device_spec = make_q8_scale_device_spec(q8_plan.rows, chunk_n, banks);
    }
    legacy.dtype = q8_plan.storage;
    legacy.plan = q8_plan;
    legacy.produce_pages = nullptr;
    legacy.device_spec = nullptr;
    legacy.q8 = std::move(desc);
    return legacy;
}

// A plain GGUF row-major matrix gathered into logical pages: Q8_0 raw blocks, or the BF16 Shared Expert carrier.
dense::Q8PageProducer make_plain_q8_producer(
    std::string gguf_name,
    std::uint32_t K,
    std::uint32_t N_total,
    std::uint32_t row_offset,
    std::uint32_t banks,
    bool bf16_carrier) {
    return [gguf_name = std::move(gguf_name), K, N_total, row_offset, banks, bf16_carrier](
               const GgufSet& set,
               std::uint32_t first_col,
               std::uint32_t padded_cols,
               std::vector<std::byte>& code,
               std::vector<std::byte>& scale) -> Q8Error {
        if (bf16_carrier) {
            if (first_col != 0U || padded_cols != N_total) {
                throw std::invalid_argument("qwen4 gguf: BF16 Q8 carrier does not support column slicing");
            }
            const RawRows rows = read_raw_rows(set, gguf_name, K, row_offset, N_total, false);
            if (rows.row_bytes != std::size_t{K} * sizeof(std::uint16_t)) {
                throw std::invalid_argument("qwen4 gguf: BF16 Q8 carrier source is not BF16");
            }
            std::vector<std::uint16_t> kn(std::size_t{K} * N_total);
            for (std::uint32_t n = 0; n < N_total; ++n) {
                const std::byte* src_row = rows.bytes.data() + (std::size_t{n} * rows.row_bytes);
                for (std::uint32_t k = 0; k < K; ++k) {
                    std::uint16_t bits = 0;
                    std::memcpy(&bits, src_row + (std::size_t{k} * 2U), 2U);
                    kn[std::size_t{k} * N_total + n] = bits;
                }
            }
            return pack_q8_bf16_logical(kn, K, N_total, banks, code, scale);
        }
        if (padded_cols % 32U != 0U) {
            throw std::invalid_argument("qwen4 gguf: Q8 padded columns must be multiples of 32");
        }
        if (first_col >= N_total) {
            // Whole chunk past the matrix: deterministic zero pages.
            const std::vector<int32_t> map(padded_cols, -1);
            RawRows zero;
            zero.rows = 0U;
            zero.row_bytes = std::size_t{K / 32U} * ops::kQ8BlockBytes;
            const std::array<RawRows, 1> segs{std::move(zero)};
            std::vector<std::byte> blocks;
            blocks.assign(map.size() * segs[0].row_bytes, std::byte{0});
            return pack_q8_raw_logical(blocks, K, padded_cols, banks, code, scale);
        }
        const std::uint32_t valid_n = std::min(N_total - first_col, padded_cols);
        RawRows rows = read_raw_rows(set, gguf_name, K, row_offset + first_col, valid_n, true);
        const std::size_t row_bytes = rows.row_bytes;
        std::vector<RawRows> segments;
        segments.push_back(std::move(rows));
        const std::vector<std::byte> blocks =
            gather_raw_rows(segments, padded_identity_row_map(valid_n, padded_cols), row_bytes);
        return pack_q8_raw_logical(blocks, K, padded_cols, banks, code, scale);
    };
}

dense::Q8PageProducer make_head_q8_producer(
    std::string gguf_name, std::uint32_t K, std::uint32_t N, std::uint32_t banks) {
    return [gguf_name = std::move(gguf_name), K, N, banks](
               const GgufSet& set,
               std::uint32_t first_col,
               std::uint32_t padded_cols,
               std::vector<std::byte>& code,
               std::vector<std::byte>& scale) -> Q8Error {
        if (padded_cols % 32U != 0U) {
            throw std::invalid_argument("qwen4 gguf: Q8 head padded columns must be multiples of 32");
        }
        const std::uint32_t valid_n = first_col < N ? std::min(N - first_col, padded_cols) : 0U;
        RawRows rows = read_raw_rows(set, gguf_name, K, first_col, valid_n, true);
        const std::size_t row_bytes = rows.row_bytes;
        std::vector<RawRows> segments;
        segments.push_back(std::move(rows));
        const std::vector<std::byte> blocks =
            gather_raw_rows(segments, padded_identity_row_map(valid_n, padded_cols), row_bytes);
        return pack_q8_raw_logical(blocks, K, padded_cols, banks, code, scale);
    };
}

struct QsaSegSpec {
    std::string name;
    std::uint32_t row_offset = 0;
    std::uint32_t rows = 0;
};

struct QsaRowPlan {
    std::vector<QsaSegSpec> segments;
    std::vector<std::uint32_t> row_map;  // output row -> concatenated source row
};

QsaRowPlan make_identity_row_plan(std::vector<QsaSegSpec> segments) {
    std::uint32_t total = 0;
    for (const QsaSegSpec& seg : segments) {
        total += seg.rows;
    }
    QsaRowPlan plan;
    plan.segments = std::move(segments);
    plan.row_map.resize(total);
    for (std::uint32_t i = 0; i < total; ++i) {
        plan.row_map[i] = i;
    }
    return plan;
}

QsaRowPlan make_rope_row_plan(
    std::string name,
    std::uint32_t row_offset,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    std::uint32_t head_stride,
    std::uint32_t rope_r) {
    QsaRowPlan plan;
    plan.segments.push_back(
        QsaSegSpec{.name = std::move(name), .row_offset = row_offset, .rows = n_heads * head_stride});
    plan.row_map.resize(std::size_t{n_heads} * head_stride);
    for (std::uint32_t h = 0; h < n_heads; ++h) {
        for (std::uint32_t lr = 0; lr < head_stride; ++lr) {
            const std::uint32_t src = lr < head_dim ? rope_permuted_row(head_dim, rope_r, lr) : lr;
            plan.row_map[std::size_t{h} * head_stride + lr] = h * head_stride + src;
        }
    }
    return plan;
}

QsaRowPlan make_concat_rope_row_plan(
    std::vector<QsaSegSpec> segments, std::uint32_t n_heads, std::uint32_t head_dim, std::uint32_t rope_r) {
    QsaRowPlan plan;
    plan.segments = std::move(segments);
    plan.row_map.resize(std::size_t{n_heads} * head_dim);
    for (std::uint32_t h = 0; h < n_heads; ++h) {
        for (std::uint32_t lr = 0; lr < head_dim; ++lr) {
            plan.row_map[std::size_t{h} * head_dim + lr] = h * head_dim + rope_permuted_row(head_dim, rope_r, lr);
        }
    }
    return plan;
}

dense::Q8PageProducer make_qsa_q8_producer(QsaRowPlan row_plan, std::uint32_t K, std::uint32_t N, std::uint32_t banks) {
    return [row_plan = std::move(row_plan), K, N, banks](
               const GgufSet& set,
               std::uint32_t first_col,
               std::uint32_t padded_cols,
               std::vector<std::byte>& code,
               std::vector<std::byte>& scale) -> Q8Error {
        if (first_col != 0U || padded_cols != N) {
            throw std::invalid_argument("qwen4 gguf: QSA Q8 does not support column slicing");
        }
        std::vector<RawRows> segments;
        segments.reserve(row_plan.segments.size());
        for (const QsaSegSpec& seg : row_plan.segments) {
            segments.push_back(read_raw_rows(set, seg.name, K, seg.row_offset, seg.rows, true));
        }
        std::vector<std::int32_t> map(N, -1);
        for (std::uint32_t n = 0; n < N; ++n) {
            map[n] = static_cast<std::int32_t>(row_plan.row_map[n]);
        }
        const std::size_t row_bytes = segments.front().row_bytes;
        const std::vector<std::byte> blocks = gather_raw_rows(segments, map, row_bytes);
        return pack_q8_raw_logical(blocks, K, N, banks, code, scale);
    };
}

dense::Q8PageProducer make_gdn_qkv_q8_producer(
    std::string qkv_src,
    std::uint32_t hidden,
    std::uint32_t k_dim,
    std::uint32_t v_dim,
    std::uint32_t qkv_dim,
    std::uint32_t nk,
    std::uint32_t nv,
    std::uint32_t vd,
    std::uint32_t banks) {
    const std::vector<std::uint32_t> v_map = vhead_row_map(nk, nv, vd);
    return [qkv_src = std::move(qkv_src), hidden, k_dim, v_dim, qkv_dim, v_map, banks](
               const GgufSet& set,
               std::uint32_t first_col,
               std::uint32_t padded_cols,
               std::vector<std::byte>& code,
               std::vector<std::byte>& scale) -> Q8Error {
        if (first_col != 0U || padded_cols != qkv_dim) {
            throw std::invalid_argument("qwen4 gguf: Q8 GDN qkv does not support column slicing");
        }
        RawRows rows = read_raw_rows(set, qkv_src, hidden, 0U, qkv_dim, true);
        const std::size_t row_bytes = rows.row_bytes;
        std::vector<RawRows> segments;
        segments.push_back(std::move(rows));
        std::vector<std::int32_t> map(qkv_dim);
        for (std::uint32_t r = 0; r < 2U * k_dim; ++r) {
            map[r] = static_cast<std::int32_t>(r);
        }
        for (std::uint32_t r = 0; r < v_dim; ++r) {
            map[2U * k_dim + r] = static_cast<std::int32_t>(2U * k_dim + v_map[r]);
        }
        const std::vector<std::byte> blocks = gather_raw_rows(segments, map, row_bytes);
        return pack_q8_raw_logical(blocks, hidden, qkv_dim, banks, code, scale);
    };
}

dense::Q8PageProducer make_gdn_z_q8_producer(
    std::string z_src,
    std::uint32_t z_row_off,
    std::uint32_t hidden,
    std::uint32_t v_dim,
    std::uint32_t nk,
    std::uint32_t nv,
    std::uint32_t vd,
    std::uint32_t banks) {
    const std::vector<std::uint32_t> v_map = vhead_row_map(nk, nv, vd);
    return [z_src = std::move(z_src), z_row_off, hidden, v_dim, v_map, banks](
               const GgufSet& set,
               std::uint32_t first_col,
               std::uint32_t padded_cols,
               std::vector<std::byte>& code,
               std::vector<std::byte>& scale) -> Q8Error {
        if (first_col != 0U || padded_cols != v_dim) {
            throw std::invalid_argument("qwen4 gguf: Q8 GDN z does not support column slicing");
        }
        RawRows rows = read_raw_rows(set, z_src, hidden, z_row_off, v_dim, true);
        const std::size_t row_bytes = rows.row_bytes;
        std::vector<RawRows> segments;
        segments.push_back(std::move(rows));
        std::vector<std::int32_t> map(v_dim);
        for (std::uint32_t r = 0; r < v_dim; ++r) {
            map[r] = static_cast<std::int32_t>(v_map[r]);
        }
        const std::vector<std::byte> blocks = gather_raw_rows(segments, map, row_bytes);
        return pack_q8_raw_logical(blocks, hidden, v_dim, banks, code, scale);
    };
}

dense::Q8PageProducer make_gdn_out_q8_producer(
    std::string out_name,
    std::uint32_t v_dim,
    std::uint32_t hidden,
    std::uint32_t nk,
    std::uint32_t nv,
    std::uint32_t vd,
    std::uint32_t banks) {
    const std::uint32_t kt = v_dim / 32U;
    const std::vector<std::uint32_t> block_map = vhead_row_map(nk, nv, vd / 32U);
    return [out_name = std::move(out_name), v_dim, hidden, kt, block_map, banks](
               const GgufSet& set,
               std::uint32_t first_col,
               std::uint32_t padded_cols,
               std::vector<std::byte>& code,
               std::vector<std::byte>& scale) -> Q8Error {
        if (first_col != 0U || padded_cols != hidden) {
            throw std::invalid_argument("qwen4 gguf: Q8 GDN out does not support column slicing");
        }
        const RawRows rows = read_raw_rows(set, out_name, v_dim, 0U, hidden, true);
        const std::size_t row_bytes = rows.row_bytes;
        if (row_bytes != std::size_t{kt} * ops::kQ8BlockBytes || block_map.size() != kt) {
            throw std::invalid_argument("qwen4 gguf: Q8 GDN out K-block map disagrees with the source");
        }
        std::vector<std::byte> blocks(rows.bytes.size(), std::byte{0});
        for (std::uint32_t row = 0; row < hidden; ++row) {
            const std::byte* src_row = rows.bytes.data() + (std::size_t{row} * row_bytes);
            std::byte* dst_row = blocks.data() + (std::size_t{row} * row_bytes);
            for (std::uint32_t b = 0; b < kt; ++b) {
                std::memcpy(
                    dst_row + (std::size_t{b} * ops::kQ8BlockBytes),
                    src_row + (std::size_t{block_map[b]} * ops::kQ8BlockBytes),
                    ops::kQ8BlockBytes);
            }
        }
        return pack_q8_raw_logical(blocks, v_dim, hidden, banks, code, scale);
    };
}

dense::Q8PageProducer make_down_inject_q8_producer(
    std::string fused_name,
    std::string down_name,
    std::string inject_name,
    bool fused,
    std::uint32_t K_hc,
    std::uint32_t L,
    std::uint32_t S,
    std::uint32_t banks) {
    const std::uint32_t N_out = L + (32U * S);
    return [fused_name = std::move(fused_name),
            down_name = std::move(down_name),
            inject_name = std::move(inject_name),
            fused,
            K_hc,
            L,
            S,
            N_out,
            banks](
               const GgufSet& set,
               std::uint32_t first_col,
               std::uint32_t padded_cols,
               std::vector<std::byte>& code,
               std::vector<std::byte>& scale) -> Q8Error {
        if (first_col != 0U || padded_cols != N_out) {
            throw std::invalid_argument("qwen4 gguf: Q8 down_inject does not support column slicing");
        }
        std::vector<RawRows> segments;
        if (fused) {
            segments.push_back(read_raw_rows(set, fused_name, K_hc, 0U, L + S, true));
        } else {
            segments.push_back(read_raw_rows(set, down_name, K_hc, 0U, L, true));
            segments.push_back(read_raw_rows(set, inject_name, K_hc, 0U, S, true));
        }
        const std::size_t row_bytes = segments.front().row_bytes;
        std::vector<std::int32_t> map(N_out, -1);
        for (std::uint32_t r = 0; r < L; ++r) {
            map[r] = static_cast<std::int32_t>(r);
        }
        for (std::uint32_t idx = 0; idx < S; ++idx) {
            map[L + (32U * idx)] = static_cast<std::int32_t>(L + idx);
        }
        const std::vector<std::byte> blocks = gather_raw_rows(segments, map, row_bytes);
        return pack_q8_raw_logical(blocks, K_hc, N_out, banks, code, scale);
    };
}

dense::Q8PageProducer make_gr_down_fused_q8_producer(
    std::string fused_name,
    std::string down_name,
    std::string inject_name,
    bool fused,
    std::uint32_t K_hc,
    std::uint32_t L,
    std::uint32_t S,
    std::uint32_t n_packed) {
    const std::uint32_t n_raw = L + S;
    return [fused_name = std::move(fused_name),
            down_name = std::move(down_name),
            inject_name = std::move(inject_name),
            fused,
            K_hc,
            L,
            S,
            n_raw,
            n_packed](
               const GgufSet& set,
               std::uint32_t first_col,
               std::uint32_t padded_cols,
               std::vector<std::byte>& code,
               std::vector<std::byte>& scale) -> Q8Error {
        if (first_col != 0U || padded_cols != n_packed) {
            throw std::invalid_argument("qwen4 gguf: fused GR down Q8 does not support column slicing");
        }
        std::vector<RawRows> segments;
        if (fused) {
            segments.push_back(read_raw_rows(set, fused_name, K_hc, 0U, n_raw, true));
        } else {
            segments.push_back(read_raw_rows(set, down_name, K_hc, 0U, L, true));
            segments.push_back(read_raw_rows(set, inject_name, K_hc, 0U, S, true));
        }
        const std::size_t row_bytes = segments.front().row_bytes;
        std::vector<std::int32_t> map(n_packed, -1);
        for (std::uint32_t r = 0; r < n_raw; ++r) {
            map[r] = static_cast<std::int32_t>(r);
        }
        const std::vector<std::byte> blocks = gather_raw_rows(segments, map, row_bytes);
        // banks=1 yields the K-sharded [n][k] logical page order of pack_gr_down_inplace.
        return pack_q8_raw_logical(blocks, K_hc, n_packed, 1U, code, scale);
    };
}

dense::Q8PageProducer make_gr_final_down_q8_producer(
    std::string gguf_name, std::uint32_t K_hc, std::uint32_t L, std::uint32_t n_packed) {
    return [gguf_name = std::move(gguf_name), K_hc, L, n_packed](
               const GgufSet& set,
               std::uint32_t first_col,
               std::uint32_t padded_cols,
               std::vector<std::byte>& code,
               std::vector<std::byte>& scale) -> Q8Error {
        if (first_col != 0U || padded_cols != n_packed) {
            throw std::invalid_argument("qwen4 gguf: fused GR final down Q8 does not support column slicing");
        }
        RawRows rows = read_raw_rows(set, gguf_name, K_hc, 0U, L, true);
        const std::size_t row_bytes = rows.row_bytes;
        std::vector<RawRows> segments;
        segments.push_back(std::move(rows));
        const std::vector<std::byte> blocks =
            gather_raw_rows(segments, padded_identity_row_map(L, n_packed), row_bytes);
        return pack_q8_raw_logical(blocks, K_hc, n_packed, 1U, code, scale);
    };
}

GgufTensorSpec make_plain_kn_legacy_spec(
    std::string internal_name,
    int layer,
    std::string gguf_name,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t row_offset,
    ttnn::DataType dtype,
    dense::MatrixPlan plan) {
    return GgufTensorSpec{
        .internal_name = std::move(internal_name),
        .layer = layer,
        .rows = K,
        .cols = N,
        .dtype = dtype,
        .produce_pages =
            [gguf_name = std::move(gguf_name), K, N, row_offset, dtype](
                const GgufSet& set, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                if (first_col >= N) {
                    if (dtype == ttnn::DataType::BFLOAT8_B) {
                        zero_tiles_bfp8(K, padded_cols, out);
                    } else {
                        zero_tiles_bf16(K, padded_cols, out);
                    }
                    return;
                }
                const ShardTensor st = require_tensor(set, gguf_name);
                const std::uint32_t valid_n = std::min(N - first_col, padded_cols);
                if (dtype == ttnn::DataType::BFLOAT8_B) {
                    std::vector<float> f32_rows;
                    read_rows_f32(set, st, K, row_offset + first_col, valid_n, f32_rows);
                    dense::tilize_kn_f32_to_bfp8(f32_rows, K, valid_n, padded_cols, out);
                } else {
                    std::vector<std::byte> bf16_rows;
                    read_rows_bf16(set, st, K, row_offset + first_col, valid_n, bf16_rows);
                    dense::tilize_kn_bf16(bf16_rows, K, valid_n, padded_cols, out);
                }
            },
        .plan = std::move(plan)};
}

// Reusable bank-order page producer wrapper (shared with STREAM-REST): runs the site's original tile producer
// (preserving GGUF transforms and rounding), pads to `kt * banks * nt_per_bank` tiles, packs in place into
// BankLocalNMajor order, and attaches a single DRAM WIDTH_SHARDED TensorSpec via ops::weight_memory_config.
GgufTensorSpec make_bank_order_spec(GgufTensorSpec spec, const DenseStreamChoice& choice, std::uint32_t banks) {
    const std::uint32_t K = spec.rows;
    const std::uint32_t N = spec.cols;
    if (banks == 0U || K % dense::kTileDim != 0U || N % dense::kTileDim != 0U) {
        throw std::invalid_argument(std::format(
            "qwen4 gguf: {} shape [{}, {}] invalid for bank-order packing (banks={})",
            spec.internal_name,
            K,
            N,
            banks));
    }
    const std::uint32_t kt = K / dense::kTileDim;
    const std::uint32_t nt = N / dense::kTileDim;
    const std::uint32_t nt_per_bank = (nt + banks - 1U) / banks;
    const std::size_t tile_bytes = tile_bytes_for(spec.dtype);
    const std::size_t packed_bytes = std::size_t{kt} * banks * nt_per_bank * tile_bytes;
    auto inner = std::move(spec.produce_pages);
    spec.produce_pages =
        [inner = std::move(inner), N, kt, nt, banks, tile_bytes, packed_bytes, name = spec.internal_name](
            const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
            if (first_col != 0U || padded_cols != N) {
                throw std::invalid_argument("qwen4 gguf: bank-order " + name + " does not support column slicing");
            }
            inner(s, 0U, N, out);
            out.resize(packed_bytes, std::byte{0});
            ops::pack_bank_local_nmajor_inplace(out, tile_bytes, kt, nt, banks);
        };
    const ops::DenseStreamConfig cfg = choice.config;
    const ttnn::DataType x_dtype = choice.plan.x_dtype;
    const ttnn::DataType out_dtype = choice.plan.out_dtype;
    const ttnn::DataType w_dtype = spec.dtype;
    spec.device_spec =
        [K, N, banks, cfg, x_dtype, w_dtype, out_dtype, name = spec.internal_name](ttnn::MeshDevice& dev) {
            const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(dev);
            if (info.banks != banks) {
                throw std::invalid_argument(
                    "qwen4 gguf: " + name + " device DRAM banks (" + std::to_string(info.banks) +
                    ") != planned banks (" + std::to_string(banks) + ")");
            }
            const ops::DenseStreamPlan ds_plan =
                ops::plan_dense_stream(K, N, info, cfg, x_dtype, w_dtype, out_dtype, /*rows=*/1U);
            const auto mc = ops::weight_memory_config(ds_plan, dev);
            return tt::tt_metal::TensorSpec(
                ttnn::Shape({ds_plan.nt_per_bank * dense::kTileDim, ds_plan.banks * ds_plan.k}),
                tt::tt_metal::TensorLayout(w_dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
        };
    return spec;
}

GgufTensorSpec make_plain_kn_spec(
    const PlanContext& ctx,
    std::string internal_name,
    int layer,
    std::string gguf_name,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t row_offset = 0,
    ttnn::DataType hook_dtype = ttnn::DataType::BFLOAT16) {
    const std::array<std::string_view, 1> sources{gguf_name};
    const PlanContext::ResolvedOverride ov = ctx.resolve_override1(internal_name, gguf_name, hook_dtype);
    const PlanContext::ResolvedOverride eff = ctx.effective_lossy_target(internal_name, sources, ov);
    const std::optional<DenseStreamChoice> stream =
        ctx.dense_stream_choice(internal_name, K, N, eff.dtype, eff.fidelity);
    const std::optional<dense::LayoutKind> layout =
        stream ? std::optional<dense::LayoutKind>(dense::LayoutKind::BankOrder) : std::nullopt;
    const dense::KOrder k_order = stream ? stream->k_order : dense::KOrder::Standard;
    dense::MatrixPlan plan = ctx.resolve1(
        internal_name,
        gguf_name,
        K,
        N,
        ov.dtype,
        layout,
        true,
        false,
        k_order,
        ov.fidelity,
        ov.explicit_dtype_override);
    const auto make_non_q8 = [&](dense::MatrixPlan p) {
        const ttnn::DataType dt = p.storage;
        GgufTensorSpec spec =
            make_plain_kn_legacy_spec(internal_name, layer, gguf_name, K, N, row_offset, dt, std::move(p));
        if (stream && spec.plan.layout.kind == dense::LayoutKind::BankOrder) {
            return make_bank_order_spec(std::move(spec), *stream, spec.plan.layout.banks);
        }
        return spec;
    };
    if (plan.logical != dense::LogicalFormat::Q8Code) {
        return make_non_q8(std::move(plan));
    }
    const ShardTensor src = require_tensor(*ctx.set, gguf_name);
    const bool bf16_carrier = src.info->type == gguf::Type::BF16;
    dense::MatrixPlan legacy_plan = ctx.resolve_legacy1(
        internal_name, gguf_name, K, N, ov.dtype, layout, k_order, ov.fidelity, ov.explicit_dtype_override);
    GgufTensorSpec legacy = make_non_q8(std::move(legacy_plan));
    dense::Q8PageProducer producer =
        make_plain_q8_producer(gguf_name, K, N, row_offset, plan.layout.banks, bf16_carrier);
    const std::string prefix = q8_prefix_for(ctx, internal_name, sources);
    return attach_q8(std::move(legacy), plan, std::move(producer), prefix);
}

GgufTensorSpec make_paired_kn_legacy_spec(
    std::string internal_name,
    int layer,
    std::string src_a,
    std::uint32_t N_a,
    std::string src_b,
    std::uint32_t N_b,
    std::uint32_t K,
    ttnn::DataType dtype,
    dense::MatrixPlan plan) {
    const std::uint32_t N = N_a + N_b;
    return GgufTensorSpec{
        .internal_name = std::move(internal_name),
        .layer = layer,
        .rows = K,
        .cols = N,
        .dtype = dtype,
        .produce_pages =
            [src_a = std::move(src_a), N_a, src_b = std::move(src_b), N, K, dtype](
                const GgufSet& set, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                if (first_col >= N) {
                    if (dtype == ttnn::DataType::BFLOAT8_B) {
                        zero_tiles_bfp8(K, padded_cols, out);
                    } else {
                        zero_tiles_bf16(K, padded_cols, out);
                    }
                    return;
                }
                const std::uint32_t valid_n = std::min(N - first_col, padded_cols);
                const std::uint32_t end_col = first_col + valid_n;
                if (dtype == ttnn::DataType::BFLOAT8_B) {
                    std::vector<float> f32_rows;
                    f32_rows.reserve(std::size_t{valid_n} * K);
                    if (first_col < N_a) {
                        std::vector<float> a_rows;
                        read_rows_f32(
                            set, require_tensor(set, src_a), K, first_col, std::min(end_col, N_a) - first_col, a_rows);
                        f32_rows.insert(f32_rows.end(), a_rows.begin(), a_rows.end());
                    }
                    if (end_col > N_a) {
                        const std::uint32_t b_begin = first_col > N_a ? first_col - N_a : 0U;
                        std::vector<float> b_rows;
                        read_rows_f32(set, require_tensor(set, src_b), K, b_begin, (end_col - N_a) - b_begin, b_rows);
                        f32_rows.insert(f32_rows.end(), b_rows.begin(), b_rows.end());
                    }
                    dense::tilize_kn_f32_to_bfp8(f32_rows, K, valid_n, padded_cols, out);
                } else {
                    std::vector<std::byte> bf16_rows;
                    bf16_rows.reserve(std::size_t{valid_n} * K * sizeof(std::uint16_t));
                    if (first_col < N_a) {
                        std::vector<std::byte> a_rows;
                        read_rows_bf16(
                            set, require_tensor(set, src_a), K, first_col, std::min(end_col, N_a) - first_col, a_rows);
                        bf16_rows.insert(bf16_rows.end(), a_rows.begin(), a_rows.end());
                    }
                    if (end_col > N_a) {
                        const std::uint32_t b_begin = first_col > N_a ? first_col - N_a : 0U;
                        std::vector<std::byte> b_rows;
                        read_rows_bf16(set, require_tensor(set, src_b), K, b_begin, (end_col - N_a) - b_begin, b_rows);
                        bf16_rows.insert(bf16_rows.end(), b_rows.begin(), b_rows.end());
                    }
                    dense::tilize_kn_bf16(bf16_rows, K, valid_n, padded_cols, out);
                }
            },
        .plan = std::move(plan)};
}

GgufTensorSpec make_paired_kn_spec(
    const PlanContext& ctx,
    std::string internal_name,
    int layer,
    std::string src_a,
    std::uint32_t N_a,
    std::string src_b,
    std::uint32_t N_b,
    std::uint32_t K,
    ttnn::DataType hook_dtype = ttnn::DataType::BFLOAT16) {
    const std::uint32_t N = N_a + N_b;
    const std::array<std::string_view, 2> sources{src_a, src_b};
    const PlanContext::ResolvedOverride ov = ctx.resolve_override(internal_name, sources, hook_dtype);
    const std::optional<DenseStreamChoice> stream = ctx.dense_stream_choice(internal_name, K, N, ov.dtype, ov.fidelity);
    const std::optional<dense::LayoutKind> layout =
        stream ? std::optional<dense::LayoutKind>(dense::LayoutKind::BankOrder) : std::nullopt;
    const dense::KOrder k_order = stream ? stream->k_order : dense::KOrder::Standard;
    dense::MatrixPlan plan = ctx.resolve(
        internal_name, sources, K, N, ov.dtype, layout, true, false, k_order, ov.fidelity, ov.explicit_dtype_override);
    const auto make_non_q8 = [&](dense::MatrixPlan p) {
        GgufTensorSpec spec =
            make_paired_kn_legacy_spec(internal_name, layer, src_a, N_a, src_b, N_b, K, ov.dtype, std::move(p));
        if (stream && spec.plan.layout.kind == dense::LayoutKind::BankOrder) {
            return make_bank_order_spec(std::move(spec), *stream, spec.plan.layout.banks);
        }
        return spec;
    };
    if (plan.logical != dense::LogicalFormat::Q8Code) {
        return make_non_q8(std::move(plan));
    }
    dense::MatrixPlan legacy_plan = ctx.resolve_legacy(
        internal_name, sources, K, N, ov.dtype, layout, k_order, ov.fidelity, ov.explicit_dtype_override);
    GgufTensorSpec legacy = make_non_q8(std::move(legacy_plan));
    const std::uint32_t banks = plan.layout.banks;
    dense::Q8PageProducer producer = [src_a = std::move(src_a), N_a, src_b = std::move(src_b), N_b, N, K, banks](
                                         const GgufSet& set,
                                         std::uint32_t first_col,
                                         std::uint32_t padded_cols,
                                         std::vector<std::byte>& code,
                                         std::vector<std::byte>& scale) -> Q8Error {
        if (padded_cols % 32U != 0U) {
            throw std::invalid_argument("qwen4 gguf: Q8 padded columns must be multiples of 32");
        }
        std::vector<RawRows> segments;
        segments.push_back(read_raw_rows(set, src_a, K, 0U, N_a, true));
        segments.push_back(read_raw_rows(set, src_b, K, 0U, N_b, true));
        const std::size_t row_bytes = segments[0].row_bytes;
        std::vector<std::int32_t> map(padded_cols, -1);
        for (std::uint32_t i = 0; i < padded_cols && first_col + i < N; ++i) {
            map[i] = static_cast<std::int32_t>(first_col + i);
        }
        const std::vector<std::byte> blocks = gather_raw_rows(segments, map, row_bytes);
        return pack_q8_raw_logical(blocks, K, padded_cols, banks, code, scale);
    };
    const std::string prefix = q8_prefix_for(ctx, internal_name, sources);
    return attach_q8(std::move(legacy), plan, std::move(producer), prefix);
}

GgufTensorSpec make_shared_expert_bank_order_spec(
    const PlanContext& ctx,
    std::string internal_name,
    int layer,
    std::string gguf_name,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t banks) {
    const std::uint32_t kt = K / dense::kTileDim;
    const std::uint32_t nt = N / dense::kTileDim;
    const std::uint32_t nt_per_bank = (nt + banks - 1U) / banks;
    const auto ov = ctx.resolve_override1(internal_name, gguf_name, ttnn::DataType::BFLOAT16);
    dense::MatrixPlan plan = ctx.resolve1(
        internal_name,
        gguf_name,
        K,
        N,
        ov.dtype,
        dense::LayoutKind::BankOrder,
        true,
        false,
        dense::KOrder::Standard,
        ov.fidelity,
        ov.explicit_dtype_override);
    if (plan.logical == dense::LogicalFormat::Q8Code) {
        return make_plain_kn_spec(ctx, std::move(internal_name), layer, std::move(gguf_name), K, N);
    }
    const ttnn::DataType dt = plan.storage;
    GgufTensorSpec spec = make_plain_kn_legacy_spec(internal_name, layer, gguf_name, K, N, 0U, dt, std::move(plan));
    if (spec.plan.layout.kind != dense::LayoutKind::BankOrder) {
        return spec;
    }
    const ttnn::DataType w_dtype = spec.dtype;
    const std::size_t tile_bytes = tile_bytes_for(w_dtype);
    const std::size_t packed_bytes = std::size_t{kt} * banks * nt_per_bank * tile_bytes;
    auto inner = std::move(spec.produce_pages);
    spec.produce_pages =
        [inner = std::move(inner), N, kt, nt, banks, tile_bytes, packed_bytes, name = spec.internal_name](
            const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
            if (first_col != 0U || padded_cols != N) {
                throw std::invalid_argument("qwen4 gguf: bank-order " + name + " does not support column slicing");
            }
            inner(s, 0U, N, out);
            out.resize(packed_bytes, std::byte{0});
            ops::pack_bank_local_nmajor_inplace(out, tile_bytes, kt, nt, banks);
        };
    spec.device_spec = [K, N, banks, w_dtype, name = spec.internal_name](ttnn::MeshDevice& dev) {
        const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(dev);
        if (info.banks != banks) {
            throw std::invalid_argument(
                "qwen4 gguf: " + name + " device DRAM banks (" + std::to_string(info.banks) + ") != planned banks (" +
                std::to_string(banks) + ")");
        }
        ops::DenseStreamConfig ds_cfg;
        ds_cfg.layout = ops::DenseStreamLayout::BankLocalNMajor;
        ds_cfg.placement = ops::DenseStreamPlacement::Direct16c;
        const ops::DenseStreamPlan ds_plan = ops::plan_dense_stream(
            K, N, info, ds_cfg, ttnn::DataType::BFLOAT16, w_dtype, ttnn::DataType::BFLOAT16, /*rows=*/1U);
        const auto mc = ops::weight_memory_config(ds_plan, dev);
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, ds_plan.nt_per_bank * dense::kTileDim, ds_plan.banks * ds_plan.k}),
            tt::tt_metal::TensorLayout(w_dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
    };
    return spec;
}

GgufTensorSpec make_head_kn_spec(
    const PlanContext& ctx,
    std::string internal_name,
    std::string gguf_name,
    std::uint32_t K,
    std::uint32_t N,
    ttnn::DataType head_dtype) {
    if (head_dtype == ttnn::DataType::BFLOAT16) {
        const PlanContext::ResolvedOverride ov = ctx.resolve_override1(internal_name, gguf_name);
        const std::array<std::string_view, 1> sources{gguf_name};
        dense::MatrixPlan plan = ctx.resolve1(
            internal_name,
            gguf_name,
            K,
            N,
            ov.dtype,
            std::nullopt,
            true,
            false,
            dense::KOrder::Standard,
            ov.fidelity,
            ov.explicit_dtype_override);
        if (plan.logical != dense::LogicalFormat::Q8Code) {
            const ttnn::DataType dt = plan.storage;
            return make_plain_kn_legacy_spec(
                std::move(internal_name), -1, std::move(gguf_name), K, N, 0U, dt, std::move(plan));
        }
        dense::MatrixPlan legacy_plan = ctx.resolve_legacy1(
            internal_name,
            gguf_name,
            K,
            N,
            ov.dtype,
            std::nullopt,
            dense::KOrder::Standard,
            ov.fidelity,
            ov.explicit_dtype_override);
        const ttnn::DataType legacy_dt = legacy_plan.storage;
        GgufTensorSpec legacy =
            make_plain_kn_legacy_spec(internal_name, -1, gguf_name, K, N, 0U, legacy_dt, std::move(legacy_plan));
        dense::Q8PageProducer producer = make_head_q8_producer(gguf_name, K, N, plan.layout.banks);
        const std::string prefix = q8_prefix_for(ctx, internal_name, sources);
        return attach_q8(std::move(legacy), plan, std::move(producer), prefix);
    }
    if (head_dtype != ttnn::DataType::BFLOAT8_B && head_dtype != ttnn::DataType::BFLOAT4_B) {
        throw std::invalid_argument("qwen4 gguf: unsupported head_dtype for lm_head.weight");
    }
    (void)ctx.resolve_override1(internal_name, gguf_name, head_dtype, /*head_shortlist=*/true);
    const std::size_t out_tile_bytes = tile_bytes_for(head_dtype);
    dense::MatrixPlan plan =
        ctx.resolve1(internal_name, gguf_name, K, N, head_dtype, std::nullopt, true, /*q8_head_shortlist=*/true);
    return GgufTensorSpec{
        .internal_name = std::move(internal_name),
        .layer = -1,
        .rows = K,
        .cols = N,
        .dtype = head_dtype,
        .produce_pages =
            [gguf_name = std::move(gguf_name), K, N, head_dtype, out_tile_bytes](
                const GgufSet& set, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                if (first_col >= N) {
                    const std::size_t tiles =
                        (std::size_t{K} / dense::kTileDim) * (std::size_t{padded_cols} / dense::kTileDim);
                    out.assign(tiles * out_tile_bytes, std::byte{0});
                    return;
                }
                const ShardTensor st = require_tensor(set, gguf_name);
                const std::uint32_t valid_n = std::min(N - first_col, padded_cols);
                std::vector<std::byte> bf16_rows;
                read_rows_bf16(set, st, K, first_col, valid_n, bf16_rows);
                std::vector<std::byte> bf16_tiles;
                dense::tilize_kn_bf16(bf16_rows, K, valid_n, padded_cols, bf16_tiles);
                pack_bf16_tiles_to_bfp(bf16_tiles, head_dtype, out);
            },
        .plan = std::move(plan)};
}

// kn [K, N] from input columns [col_begin, col_begin + K) of a [K_total, N] tensor (rows are outputs): one half of
// the Drafter's eh_proj ([embedding | hidden] inputs).
GgufTensorSpec make_input_cols_kn_spec(
    const PlanContext& ctx,
    std::string internal_name,
    std::string gguf_name,
    std::uint32_t K_total,
    std::uint32_t col_begin,
    std::uint32_t K,
    std::uint32_t N) {
    const std::optional<DenseStreamChoice> stream =
        ctx.dense_stream_choice(internal_name, K, N, ttnn::DataType::BFLOAT16);
    const std::optional<dense::LayoutKind> layout =
        stream ? std::optional<dense::LayoutKind>(dense::LayoutKind::BankOrder) : std::nullopt;
    const dense::KOrder k_order = stream ? stream->k_order : dense::KOrder::Standard;
    dense::MatrixPlan plan =
        ctx.resolve1(internal_name, gguf_name, K, N, ttnn::DataType::BFLOAT16, layout, true, false, k_order);
    GgufTensorSpec spec{
        .internal_name = std::move(internal_name),
        .layer = -1,
        .rows = K,
        .cols = N,
        .dtype = ttnn::DataType::BFLOAT16,
        .produce_pages =
            [gguf_name = std::move(gguf_name), K_total, col_begin, K, N](
                const GgufSet& set, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                if (first_col >= N) {
                    zero_tiles_bf16(K, padded_cols, out);
                    return;
                }
                const std::uint32_t valid_n = std::min(N - first_col, padded_cols);
                std::vector<std::byte> all_rows;
                read_rows_bf16(set, require_tensor(set, gguf_name), K_total, first_col, valid_n, all_rows);
                const std::size_t row_bytes = std::size_t{K} * sizeof(std::uint16_t);
                std::vector<std::byte> rows(std::size_t{valid_n} * row_bytes);
                for (std::uint32_t r = 0; r < valid_n; ++r) {
                    std::memcpy(
                        rows.data() + (std::size_t{r} * row_bytes),
                        all_rows.data() + ((std::size_t{r} * K_total) + col_begin) * sizeof(std::uint16_t),
                        row_bytes);
                }
                dense::tilize_kn_bf16(rows, K, valid_n, padded_cols, out);
            },
        .plan = std::move(plan)};
    if (stream && spec.plan.layout.kind == dense::LayoutKind::BankOrder) {
        return make_bank_order_spec(std::move(spec), *stream, spec.plan.layout.banks);
    }
    return spec;
}

GgufTensorSpec make_norm_spec(
    const PlanContext& ctx,
    std::string internal_name,
    int layer,
    std::string gguf_name,
    std::uint32_t total,
    std::uint32_t ne0_2d,
    std::uint32_t ne1_2d,
    bool subtract_one,
    std::uint32_t rope_r = 0) {
    dense::MatrixPlan plan = ctx.resolve1(internal_name, gguf_name, 1U, total, ttnn::DataType::BFLOAT16);
    return GgufTensorSpec{
        .internal_name = std::move(internal_name),
        .layer = layer,
        .rows = 1,
        .cols = total,
        .dtype = ttnn::DataType::BFLOAT16,
        .produce_pages =
            [gguf_name = std::move(gguf_name), total, ne0_2d, ne1_2d, subtract_one, rope_r](
                const GgufSet& set, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                if (first_col != 0U || padded_cols != total) {
                    throw std::invalid_argument("qwen4 gguf: norm does not support column slicing");
                }
                const ShardTensor st = require_tensor(set, gguf_name);
                const bool is_2d = st.info->ne.size() == 2;
                const std::uint32_t cols = is_2d ? ne0_2d : total;
                const std::uint32_t rows = is_2d ? ne1_2d : 1U;
                std::vector<float> vals;
                read_rows_f32(set, st, cols, 0, rows, vals);
                if (subtract_one) {
                    for (float& v : vals) {
                        v = dense::canonicalize_f32_finite(v - 1.0f);
                    }
                }
                if (rope_r > 0U) {
                    std::vector<float> perm(total);
                    rope_permute_vec(perm, vals, total, rope_r);
                    vals = std::move(perm);
                }
                dense::tilize_nk_f32_to_bf16(vals, 1U, total, out);
            },
        .plan = std::move(plan)};
}

GgufTensorSpec make_down_inject_spec(
    const PlanContext& ctx,
    const GgufSet& set,
    std::string internal_name,
    int layer,
    const std::string& gguf_prefix,
    std::uint32_t K_hc,
    std::uint32_t L,
    std::uint32_t S,
    ttnn::DataType hook_dtype = ttnn::DataType::BFLOAT16) {
    const std::string fused_name = gguf_prefix + "_down_inject.weight";
    const std::string down_name = gguf_prefix + "_down.weight";
    const std::string inject_name = gguf_prefix + "_inject.weight";
    const bool fused = set.find(fused_name).has_value();
    if (fused) {
        check_2d_shape(*require_tensor(set, fused_name).info, K_hc, L + S);
    } else {
        check_2d_shape(*require_tensor(set, down_name).info, K_hc, L);
        check_2d_shape(*require_tensor(set, inject_name).info, K_hc, S);
    }
    const std::uint32_t N_out = L + (32U * S);
    const std::vector<std::string_view> sources =
        fused ? std::vector<std::string_view>{fused_name} : std::vector<std::string_view>{down_name, inject_name};
    const PlanContext::ResolvedOverride ov = ctx.resolve_override(internal_name, sources, hook_dtype);
    dense::MatrixPlan plan = ctx.resolve(
        internal_name,
        sources,
        K_hc,
        N_out,
        ov.dtype,
        std::nullopt,
        true,
        false,
        dense::KOrder::Standard,
        ov.fidelity,
        ov.explicit_dtype_override);
    const auto make_legacy = [&](dense::MatrixPlan p) {
        const ttnn::DataType dtype = p.storage;
        return GgufTensorSpec{
            .internal_name = internal_name,
            .layer = layer,
            .rows = K_hc,
            .cols = N_out,
            .dtype = dtype,
            .produce_pages =
                [fused, fused_name, down_name, inject_name, K_hc, L, S, N_out, dtype](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                    if (dtype == ttnn::DataType::BFLOAT8_B) {
                        std::vector<float> combined(std::size_t{N_out} * K_hc, 0.0f);
                        if (fused) {
                            std::vector<float> all_f32;
                            read_rows_f32(s, require_tensor(s, fused_name), K_hc, 0, L + S, all_f32);
                            std::memcpy(combined.data(), all_f32.data(), std::size_t{L} * K_hc * sizeof(float));
                            for (std::uint32_t idx = 0; idx < S; ++idx) {
                                std::memcpy(
                                    combined.data() + ((std::size_t{L} + (32U * idx)) * K_hc),
                                    all_f32.data() + ((std::size_t{L} + idx) * K_hc),
                                    std::size_t{K_hc} * sizeof(float));
                            }
                        } else {
                            std::vector<float> down_f32;
                            std::vector<float> inject_f32;
                            read_rows_f32(s, require_tensor(s, down_name), K_hc, 0, L, down_f32);
                            read_rows_f32(s, require_tensor(s, inject_name), K_hc, 0, S, inject_f32);
                            std::memcpy(combined.data(), down_f32.data(), std::size_t{L} * K_hc * sizeof(float));
                            for (std::uint32_t idx = 0; idx < S; ++idx) {
                                std::memcpy(
                                    combined.data() + ((std::size_t{L} + (32U * idx)) * K_hc),
                                    inject_f32.data() + (std::size_t{idx} * K_hc),
                                    std::size_t{K_hc} * sizeof(float));
                            }
                        }
                        slice_kn_f32_to_bfp8(combined, K_hc, N_out, first_col, padded_cols, out);
                        return;
                    }
                    const std::size_t row_bytes = std::size_t{K_hc} * sizeof(std::uint16_t);
                    std::vector<std::byte> combined(std::size_t{N_out} * row_bytes, std::byte{0});
                    std::vector<std::byte> down_bf16;
                    std::vector<std::byte> inject_bf16;
                    if (fused) {
                        const ShardTensor st = require_tensor(s, fused_name);
                        std::vector<std::byte> all_bf16;
                        read_rows_bf16(s, st, K_hc, 0, L + S, all_bf16);
                        std::memcpy(combined.data(), all_bf16.data(), std::size_t{L} * row_bytes);
                        for (std::uint32_t idx = 0; idx < S; ++idx) {
                            std::memcpy(
                                combined.data() + ((std::size_t{L} + (32U * idx)) * row_bytes),
                                all_bf16.data() + ((std::size_t{L} + idx) * row_bytes),
                                row_bytes);
                        }
                    } else {
                        read_rows_bf16(s, require_tensor(s, down_name), K_hc, 0, L, down_bf16);
                        read_rows_bf16(s, require_tensor(s, inject_name), K_hc, 0, S, inject_bf16);
                        std::memcpy(combined.data(), down_bf16.data(), std::size_t{L} * row_bytes);
                        for (std::uint32_t idx = 0; idx < S; ++idx) {
                            std::memcpy(
                                combined.data() + ((std::size_t{L} + (32U * idx)) * row_bytes),
                                inject_bf16.data() + (std::size_t{idx} * row_bytes),
                                row_bytes);
                        }
                    }
                    slice_kn_bf16(combined, K_hc, N_out, first_col, padded_cols, out);
                },
            .plan = std::move(p)};
    };
    if (plan.logical != dense::LogicalFormat::Q8Code) {
        return make_legacy(std::move(plan));
    }
    const std::string prefix = q8_prefix_for(ctx, internal_name, sources);
    dense::Q8PageProducer producer =
        make_down_inject_q8_producer(fused_name, down_name, inject_name, fused, K_hc, L, S, plan.layout.banks);
    GgufTensorSpec legacy = make_legacy(ctx.resolve_legacy(
        internal_name,
        sources,
        K_hc,
        N_out,
        ov.dtype,
        std::nullopt,
        dense::KOrder::Standard,
        ov.fidelity,
        ov.explicit_dtype_override));
    return attach_q8(std::move(legacy), plan, std::move(producer), prefix);
}

ttnn::DataType resolve_gr_dtype(const GgufPlanOptions& options, std::string_view internal_name) {
    const ttnn::DataType dt = options.gr_dtype_for ? options.gr_dtype_for(internal_name) : ttnn::DataType::BFLOAT16;
    if (dt != ttnn::DataType::BFLOAT16 && dt != ttnn::DataType::BFLOAT8_B) {
        throw std::invalid_argument(
            "qwen4 gguf: unsupported GR weight dtype for " + std::string(internal_name) +
            " (only BFLOAT16 and BFLOAT8_B are implemented)");
    }
    if (dt == ttnn::DataType::BFLOAT8_B && !is_compact_eligible_family(matrix_family(internal_name))) {
        throw std::invalid_argument(
            "qwen4 gguf: protected matrix " + std::string(internal_name) + " cannot use BFLOAT8_B");
    }
    return dt;
}

ttnn::DataType resolve_qsa_dtype(const GgufPlanOptions& options, std::string_view internal_name) {
    const ttnn::DataType dt = options.qsa_dtype_for ? options.qsa_dtype_for(internal_name) : ttnn::DataType::BFLOAT16;
    if (dt != ttnn::DataType::BFLOAT16 && dt != ttnn::DataType::BFLOAT8_B) {
        throw std::invalid_argument(
            "qwen4 gguf: unsupported QSA weight dtype for " + std::string(internal_name) +
            " (only BFLOAT16 and BFLOAT8_B are implemented)");
    }
    if (dt == ttnn::DataType::BFLOAT8_B && !is_compact_eligible_family(matrix_family(internal_name))) {
        throw std::invalid_argument(
            "qwen4 gguf: protected matrix " + std::string(internal_name) + " cannot use BFLOAT8_B");
    }
    return dt;
}

std::size_t qsa_proj_packed_bytes(
    std::string_view internal_name, std::uint32_t K, std::uint32_t N, std::uint32_t banks, ttnn::DataType dtype) {
    if (banks == 0U || K % dense::kTileDim != 0U || N % dense::kTileDim != 0U) {
        throw std::invalid_argument(std::format(
            "qwen4 gguf: {} shape [{}, {}] invalid for QSA bank-order packing (banks={})", internal_name, K, N, banks));
    }
    const std::uint32_t kt = K / dense::kTileDim;
    const std::uint32_t nt = N / dense::kTileDim;
    const std::uint32_t nt_per_bank = (nt + banks - 1U) / banks;
    return std::size_t{kt} * banks * nt_per_bank * tile_bytes_for(dtype);
}

std::function<tt::tt_metal::TensorSpec(ttnn::MeshDevice&)> make_qsa_proj_device_spec(
    ops::QsaProjKind kind, std::uint32_t K, std::uint32_t N, std::uint32_t banks, ttnn::DataType dtype) {
    return [kind, K, N, banks, dtype](ttnn::MeshDevice& dev) {
        const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(dev);
        if (info.banks != banks) {
            throw std::invalid_argument(
                "qwen4 gguf: qsa_proj device DRAM banks (" + std::to_string(info.banks) + ") != planned banks (" +
                std::to_string(banks) + ")");
        }
        const std::uint32_t nt = N / dense::kTileDim;
        const std::uint32_t nt_per_bank = (nt + banks - 1U) / banks;
        const auto mc = ops::qsa_proj_weight_memory_config(kind, K, N, info, dev);
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({nt_per_bank * dense::kTileDim, banks * K}),
            tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
    };
}

GgufTensorSpec make_qsa_proj_fused_spec(
    const PlanContext& ctx,
    std::string internal_name,
    int layer,
    ops::QsaProjKind kind,
    std::uint32_t K,
    std::uint32_t N,
    const GgufPlanOptions& options,
    std::span<const std::string_view> sources,
    std::function<void(const GgufSet&, ttnn::DataType, std::vector<std::byte>&)> produce_kn_tiles,
    const QsaRowPlan* q8_row_plan = nullptr) {
    const ttnn::DataType hook_dt = resolve_qsa_dtype(options, internal_name);
    const PlanContext::ResolvedOverride ov = ctx.resolve_override(internal_name, sources, hook_dt);
    const std::uint32_t banks = options.dram_banks;
    dense::MatrixPlan plan = ctx.resolve(
        internal_name,
        sources,
        K,
        N,
        ov.dtype,
        dense::LayoutKind::BankOrder,
        true,
        false,
        dense::KOrder::Standard,
        ov.fidelity,
        ov.explicit_dtype_override);
    const std::string err = "qwen4 gguf: fused qsa " + internal_name + " does not support column slicing";
    const auto make_legacy = [&](dense::MatrixPlan p) {
        const ttnn::DataType dt = p.storage;
        const std::size_t tile_bytes = tile_bytes_for(dt);
        const std::size_t packed = qsa_proj_packed_bytes(internal_name, K, N, banks, dt);
        return GgufTensorSpec{
            .internal_name = internal_name,
            .layer = layer,
            .rows = K,
            .cols = N,
            .dtype = dt,
            .produce_pages =
                [produce_kn_tiles = produce_kn_tiles, kind, K, N, banks, dt, tile_bytes, packed, err](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                    if (first_col != 0U || padded_cols != N) {
                        throw std::invalid_argument(err);
                    }
                    produce_kn_tiles(s, dt, out);
                    out.resize(packed, std::byte{0});
                    ops::pack_qsa_proj_weights_inplace(kind, out, tile_bytes, K, N, banks);
                },
            .device_spec = make_qsa_proj_device_spec(kind, K, N, banks, dt),
            .plan = std::move(p)};
    };
    if (plan.logical != dense::LogicalFormat::Q8Code) {
        return make_legacy(std::move(plan));
    }
    if (q8_row_plan == nullptr) {
        throw std::invalid_argument("qwen4 gguf: fused QSA Q8 producer requires its row plan");
    }
    const std::string prefix = q8_prefix_for(ctx, internal_name, sources);
    dense::Q8PageProducer producer = make_qsa_q8_producer(*q8_row_plan, K, N, plan.layout.banks);
    GgufTensorSpec legacy = make_legacy(ctx.resolve_legacy(
        internal_name,
        sources,
        K,
        N,
        ov.dtype,
        dense::LayoutKind::BankOrder,
        dense::KOrder::Standard,
        ov.fidelity,
        ov.explicit_dtype_override));
    return attach_q8(std::move(legacy), plan, std::move(producer), prefix);
}

GgufTensorSpec make_qsa_proj_spec(
    const PlanContext& ctx,
    std::string internal_name,
    int layer,
    ops::QsaProjKind kind,
    std::uint32_t K,
    std::uint32_t N,
    const GgufPlanOptions& options,
    std::span<const std::string_view> sources,
    std::function<void(const GgufSet&, std::vector<float>&)> load_rows,
    const QsaRowPlan* q8_row_plan = nullptr) {
    if (options.qsa_fused) {
        return make_qsa_proj_fused_spec(
            ctx,
            std::move(internal_name),
            layer,
            kind,
            K,
            N,
            options,
            sources,
            [load_rows = std::move(load_rows), K, N](const GgufSet& s, ttnn::DataType dt, std::vector<std::byte>& out) {
                std::vector<float> rows;
                load_rows(s, rows);
                if (dt == ttnn::DataType::BFLOAT8_B) {
                    dense::tilize_kn_f32_to_bfp8(rows, K, N, N, out);
                } else {
                    dense::tilize_kn_f32_to_bf16(rows, K, N, N, out);
                }
            },
            q8_row_plan);
    }
    const PlanContext::ResolvedOverride ov = ctx.resolve_override(internal_name, sources);
    const PlanContext::ResolvedOverride eff = ctx.effective_lossy_target(internal_name, sources, ov);
    const std::optional<DenseStreamChoice> stream =
        ctx.dense_stream_choice(internal_name, K, N, eff.dtype, eff.fidelity);
    const std::optional<dense::LayoutKind> layout =
        stream ? std::optional<dense::LayoutKind>(dense::LayoutKind::BankOrder) : std::nullopt;
    const dense::KOrder k_order = stream ? stream->k_order : dense::KOrder::Standard;
    dense::MatrixPlan plan = ctx.resolve(
        internal_name, sources, K, N, ov.dtype, layout, true, false, k_order, ov.fidelity, ov.explicit_dtype_override);
    const auto make_legacy = [&](dense::MatrixPlan p) {
        const ttnn::DataType dt = p.storage;
        GgufTensorSpec spec{
            .internal_name = internal_name,
            .layer = layer,
            .rows = K,
            .cols = N,
            .dtype = dt,
            .produce_pages =
                [load_rows = load_rows, K, N, dt](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                    std::vector<float> rows;
                    load_rows(s, rows);
                    if (dt == ttnn::DataType::BFLOAT8_B) {
                        slice_kn_f32_to_bfp8(rows, K, N, first_col, padded_cols, out);
                    } else {
                        slice_kn_f32_to_bf16(rows, K, N, first_col, padded_cols, out);
                    }
                },
            .plan = std::move(p)};
        if (stream && spec.plan.layout.kind == dense::LayoutKind::BankOrder) {
            return make_bank_order_spec(std::move(spec), *stream, spec.plan.layout.banks);
        }
        return spec;
    };
    if (plan.logical != dense::LogicalFormat::Q8Code) {
        return make_legacy(std::move(plan));
    }
    if (q8_row_plan == nullptr) {
        throw std::invalid_argument("qwen4 gguf: QSA Q8 producer requires its row plan");
    }
    const std::string prefix = q8_prefix_for(ctx, internal_name, sources);
    dense::Q8PageProducer producer = make_qsa_q8_producer(*q8_row_plan, K, N, plan.layout.banks);
    GgufTensorSpec legacy = make_legacy(ctx.resolve_legacy(
        internal_name, sources, K, N, ov.dtype, layout, k_order, ov.fidelity, ov.explicit_dtype_override));
    return attach_q8(std::move(legacy), plan, std::move(producer), prefix);
}

void check_gr_down_pack_dims(std::string_view internal_name, std::uint32_t K, std::uint32_t banks) {
    if (banks == 0U || K % dense::kTileDim != 0U || (K / dense::kTileDim) % banks != 0U) {
        throw std::invalid_argument(
            std::format("qwen4 gguf: {} K={} not divisible by 32*banks (banks={})", internal_name, K, banks));
    }
}

GgufTensorSpec make_gr_down_inject_fused_spec(
    const PlanContext& ctx,
    const GgufSet& set,
    std::string internal_name,
    int layer,
    const std::string& gguf_prefix,
    std::uint32_t K_hc,
    std::uint32_t L,
    std::uint32_t S,
    std::uint32_t banks,
    ttnn::DataType hook_dtype) {
    check_gr_down_pack_dims(internal_name, K_hc, banks);
    const std::string fused_name = gguf_prefix + "_down_inject.weight";
    const std::string down_name = gguf_prefix + "_down.weight";
    const std::string inject_name = gguf_prefix + "_inject.weight";
    const bool fused = set.find(fused_name).has_value();
    if (fused) {
        check_2d_shape(*require_tensor(set, fused_name).info, K_hc, L + S);
    } else {
        check_2d_shape(*require_tensor(set, down_name).info, K_hc, L);
        check_2d_shape(*require_tensor(set, inject_name).info, K_hc, S);
    }
    const std::uint32_t n_raw = L + S;
    const std::uint32_t n_tiles = (n_raw + dense::kTileDim - 1U) / dense::kTileDim;
    const std::uint32_t n_packed = n_tiles * dense::kTileDim;
    const std::uint32_t kt = K_hc / dense::kTileDim;
    const std::vector<std::string_view> sources =
        fused ? std::vector<std::string_view>{fused_name} : std::vector<std::string_view>{down_name, inject_name};
    const PlanContext::ResolvedOverride ov = ctx.resolve_override(internal_name, sources, hook_dtype);
    dense::MatrixPlan plan = ctx.resolve(
        internal_name,
        sources,
        K_hc,
        n_raw,
        ov.dtype,
        dense::LayoutKind::FusedGrDown,
        true,
        false,
        dense::KOrder::Standard,
        ov.fidelity,
        ov.explicit_dtype_override);
    const auto make_legacy = [&](dense::MatrixPlan p) {
        const ttnn::DataType dtype = p.storage;
        const std::size_t tile_bytes = tile_bytes_for(dtype);
        return GgufTensorSpec{
            .internal_name = internal_name,
            .layer = layer,
            .rows = K_hc,
            .cols = n_packed,
            .dtype = dtype,
            .produce_pages =
                [fused,
                 fused_name,
                 down_name,
                 inject_name,
                 K_hc,
                 L,
                 S,
                 n_raw,
                 n_packed,
                 kt,
                 n_tiles,
                 banks,
                 dtype,
                 tile_bytes](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                    if (first_col != 0U || padded_cols != n_packed) {
                        throw std::invalid_argument("qwen4 gguf: fused gr down_inject does not support column slicing");
                    }
                    std::vector<float> vals;
                    if (fused) {
                        read_rows_f32(s, require_tensor(s, fused_name), K_hc, 0, n_raw, vals);
                    } else {
                        std::vector<float> inj_vals;
                        read_rows_f32(s, require_tensor(s, down_name), K_hc, 0, L, vals);
                        read_rows_f32(s, require_tensor(s, inject_name), K_hc, 0, S, inj_vals);
                        vals.insert(vals.end(), inj_vals.begin(), inj_vals.end());
                    }
                    for (float& v : vals) {
                        v *= 0.25f;
                    }
                    if (dtype == ttnn::DataType::BFLOAT8_B) {
                        dense::tilize_kn_f32_to_bfp8(vals, K_hc, n_raw, n_packed, out);
                    } else {
                        dense::tilize_kn_f32_to_bf16(vals, K_hc, n_raw, n_packed, out);
                    }
                    ops::pack_gr_down_inplace(out, tile_bytes, kt, n_tiles, banks);
                },
            .device_spec =
                [K_hc, n_packed, banks, dtype](ttnn::MeshDevice& dev) {
                    const std::uint32_t dev_banks =
                        static_cast<std::uint32_t>(dev.dram_grid_size().x * dev.dram_grid_size().y);
                    if (dev_banks != banks) {
                        throw std::invalid_argument(
                            "qwen4 gguf: gr_down device DRAM banks (" + std::to_string(dev_banks) +
                            ") != planned banks (" + std::to_string(banks) + ")");
                    }
                    const auto mc = ops::gr_down_weight_memory_config(K_hc, n_packed, dtype, dev);
                    return tt::tt_metal::TensorSpec(
                        ttnn::Shape({n_packed, K_hc}),
                        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
                },
            .plan = std::move(p)};
    };
    if (plan.logical != dense::LogicalFormat::Q8Code) {
        return make_legacy(std::move(plan));
    }
    const std::string prefix = q8_prefix_for(ctx, internal_name, sources);
    dense::Q8PageProducer producer =
        make_gr_down_fused_q8_producer(fused_name, down_name, inject_name, fused, K_hc, L, S, n_packed);
    GgufTensorSpec legacy = make_legacy(ctx.resolve_legacy(
        internal_name,
        sources,
        K_hc,
        n_raw,
        ov.dtype,
        dense::LayoutKind::FusedGrDown,
        dense::KOrder::Standard,
        ov.fidelity,
        ov.explicit_dtype_override));
    return attach_q8(std::move(legacy), plan, std::move(producer), prefix);
}

GgufTensorSpec make_gr_final_down_fused_spec(
    const PlanContext& ctx,
    std::string internal_name,
    int layer,
    std::string gguf_name,
    std::uint32_t K_hc,
    std::uint32_t L,
    std::uint32_t banks,
    ttnn::DataType hook_dtype) {
    check_gr_down_pack_dims(internal_name, K_hc, banks);
    const std::uint32_t n_tiles = (L + dense::kTileDim - 1U) / dense::kTileDim;
    const std::uint32_t n_packed = n_tiles * dense::kTileDim;
    const std::uint32_t kt = K_hc / dense::kTileDim;
    const PlanContext::ResolvedOverride ov = ctx.resolve_override1(internal_name, gguf_name, hook_dtype);
    dense::MatrixPlan plan = ctx.resolve1(
        internal_name,
        gguf_name,
        K_hc,
        L,
        ov.dtype,
        dense::LayoutKind::FusedGrDown,
        true,
        false,
        dense::KOrder::Standard,
        ov.fidelity,
        ov.explicit_dtype_override);
    const auto make_legacy = [&](dense::MatrixPlan p) {
        const ttnn::DataType dtype = p.storage;
        const std::size_t tile_bytes = tile_bytes_for(dtype);
        return GgufTensorSpec{
            .internal_name = internal_name,
            .layer = layer,
            .rows = K_hc,
            .cols = n_packed,
            .dtype = dtype,
            .produce_pages =
                [gguf_name, K_hc, L, n_packed, kt, n_tiles, banks, dtype, tile_bytes](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                    if (first_col != 0U || padded_cols != n_packed) {
                        throw std::invalid_argument("qwen4 gguf: fused gr final down does not support column slicing");
                    }
                    std::vector<float> vals;
                    read_rows_f32(s, require_tensor(s, gguf_name), K_hc, 0, L, vals);
                    for (float& v : vals) {
                        v *= 0.25f;
                    }
                    if (dtype == ttnn::DataType::BFLOAT8_B) {
                        dense::tilize_kn_f32_to_bfp8(vals, K_hc, L, n_packed, out);
                    } else {
                        dense::tilize_kn_f32_to_bf16(vals, K_hc, L, n_packed, out);
                    }
                    ops::pack_gr_down_inplace(out, tile_bytes, kt, n_tiles, banks);
                },
            .device_spec =
                [K_hc, n_packed, banks, dtype](ttnn::MeshDevice& dev) {
                    const std::uint32_t dev_banks =
                        static_cast<std::uint32_t>(dev.dram_grid_size().x * dev.dram_grid_size().y);
                    if (dev_banks != banks) {
                        throw std::invalid_argument(
                            "qwen4 gguf: gr_down device DRAM banks (" + std::to_string(dev_banks) +
                            ") != planned banks (" + std::to_string(banks) + ")");
                    }
                    const auto mc = ops::gr_down_weight_memory_config(K_hc, n_packed, dtype, dev);
                    return tt::tt_metal::TensorSpec(
                        ttnn::Shape({n_packed, K_hc}),
                        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
                },
            .plan = std::move(p)};
    };
    if (plan.logical != dense::LogicalFormat::Q8Code) {
        return make_legacy(std::move(plan));
    }
    const std::array<std::string_view, 1> sources{gguf_name};
    const std::string prefix = q8_prefix_for(ctx, internal_name, sources);
    dense::Q8PageProducer producer = make_gr_final_down_q8_producer(gguf_name, K_hc, L, n_packed);
    GgufTensorSpec legacy = make_legacy(ctx.resolve_legacy1(
        internal_name,
        gguf_name,
        K_hc,
        L,
        ov.dtype,
        dense::LayoutKind::FusedGrDown,
        dense::KOrder::Standard,
        ov.fidelity,
        ov.explicit_dtype_override));
    return attach_q8(std::move(legacy), plan, std::move(producer), prefix);
}

GgufTensorSpec make_gr_up_fused_spec(
    const PlanContext& ctx,
    std::string internal_name,
    int layer,
    std::string gguf_name,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t banks,
    ttnn::DataType hook_dtype) {
    if (banks == 0U || K % dense::kTileDim != 0U || N % dense::kTileDim != 0U) {
        throw std::invalid_argument(std::format(
            "qwen4 gguf: {} shape [{}, {}] invalid for bank-order packing (banks={})", internal_name, K, N, banks));
    }
    const PlanContext::ResolvedOverride ov = ctx.resolve_override1(internal_name, gguf_name, hook_dtype);
    const std::uint32_t kt = K / dense::kTileDim;
    const std::uint32_t nt = N / dense::kTileDim;
    const std::uint32_t nt_per_bank = (nt + banks - 1U) / banks;
    dense::MatrixPlan plan = ctx.resolve1(
        internal_name,
        gguf_name,
        K,
        N,
        ov.dtype,
        dense::LayoutKind::BankOrder,
        true,
        false,
        dense::KOrder::Standard,
        ov.fidelity,
        ov.explicit_dtype_override);
    const auto make_legacy = [&](dense::MatrixPlan p) {
        const ttnn::DataType dtype = p.storage;
        const std::size_t tile_bytes = tile_bytes_for(dtype);
        const std::size_t packed_bytes = std::size_t{kt} * banks * nt_per_bank * tile_bytes;
        return GgufTensorSpec{
            .internal_name = internal_name,
            .layer = layer,
            .rows = K,
            .cols = N,
            .dtype = dtype,
            .produce_pages =
                [gguf_name, K, N, kt, nt, banks, dtype, tile_bytes, packed_bytes](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                    if (first_col != 0U || padded_cols != N) {
                        throw std::invalid_argument("qwen4 gguf: fused gr up does not support column slicing");
                    }
                    if (dtype == ttnn::DataType::BFLOAT8_B) {
                        std::vector<float> f32_rows;
                        read_rows_f32(s, require_tensor(s, gguf_name), K, 0, N, f32_rows);
                        dense::tilize_kn_f32_to_bfp8(f32_rows, K, N, N, out);
                    } else {
                        std::vector<std::byte> bf16_rows;
                        read_rows_bf16(s, require_tensor(s, gguf_name), K, 0, N, bf16_rows);
                        dense::tilize_kn_bf16(bf16_rows, K, N, N, out);
                    }
                    out.resize(packed_bytes, std::byte{0});
                    ops::pack_bank_local_nmajor_inplace(out, tile_bytes, kt, nt, banks);
                },
            .device_spec =
                [K, N, banks, dtype](ttnn::MeshDevice& dev) {
                    const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(dev);
                    if (info.banks != banks) {
                        throw std::invalid_argument(
                            "qwen4 gguf: gr_up device DRAM banks (" + std::to_string(info.banks) +
                            ") != planned banks (" + std::to_string(banks) + ")");
                    }
                    ops::DenseStreamConfig ds_cfg;
                    ds_cfg.layout = ops::DenseStreamLayout::BankLocalNMajor;
                    ds_cfg.placement = ops::DenseStreamPlacement::Direct16c;
                    const ops::DenseStreamPlan ds_plan = ops::plan_dense_stream(
                        K, N, info, ds_cfg, ttnn::DataType::FLOAT32, dtype, ttnn::DataType::FLOAT32);
                    const auto mc = ops::weight_memory_config(ds_plan, dev);
                    return tt::tt_metal::TensorSpec(
                        ttnn::Shape({ds_plan.nt_per_bank * dense::kTileDim, ds_plan.banks * ds_plan.k}),
                        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
                },
            .plan = std::move(p)};
    };
    if (plan.logical != dense::LogicalFormat::Q8Code) {
        return make_legacy(std::move(plan));
    }
    const std::array<std::string_view, 1> sources{gguf_name};
    const std::string prefix = q8_prefix_for(ctx, internal_name, sources);
    dense::Q8PageProducer producer = make_plain_q8_producer(gguf_name, K, N, 0U, banks, /*bf16_carrier=*/false);
    GgufTensorSpec legacy = make_legacy(ctx.resolve_legacy1(
        internal_name,
        gguf_name,
        K,
        N,
        ov.dtype,
        dense::LayoutKind::BankOrder,
        dense::KOrder::Standard,
        ov.fidelity,
        ov.explicit_dtype_override));
    return attach_q8(std::move(legacy), plan, std::move(producer), prefix);
}

struct PlanDims {
    std::uint32_t hidden, hc_count, hc_lowrank, K_hc, vocab, n_exp, shared_inter;
    std::uint32_t nk, nv, kd, vd, conv_t, k_dim, v_dim, qkv_dim;
    std::uint32_t nh, nkv, hd, rope_r, ix_nh, ix_nkv, ix_hd;
};

PlanDims plan_dims(const Qwen4Args& args) {
    if (args.num_hidden_layers <= 0 || args.layer_types.size() != static_cast<std::size_t>(args.num_hidden_layers)) {
        throw std::invalid_argument("qwen4 gguf: invalid Qwen4Args layer_types");
    }
    if (args.linear_num_key_heads <= 0 || args.linear_num_value_heads <= 0 ||
        args.linear_num_value_heads % args.linear_num_key_heads != 0) {
        throw std::invalid_argument("qwen4 gguf: linear_num_value_heads must be a multiple of linear_num_key_heads");
    }

    const auto hidden = static_cast<std::uint32_t>(args.hidden_size);
    const auto hc_count = static_cast<std::uint32_t>(args.hc_count);
    const auto hc_lowrank = static_cast<std::uint32_t>(args.hc_lowrank);
    const std::uint32_t K_hc = hidden * hc_count;
    const auto vocab = static_cast<std::uint32_t>(args.vocab_size);
    const auto n_exp = static_cast<std::uint32_t>(args.num_experts);
    const auto shared_inter = static_cast<std::uint32_t>(args.shared_expert_intermediate_size);

    const auto nk = static_cast<std::uint32_t>(args.linear_num_key_heads);
    const auto nv = static_cast<std::uint32_t>(args.linear_num_value_heads);
    const auto kd = static_cast<std::uint32_t>(args.linear_key_head_dim);
    const auto vd = static_cast<std::uint32_t>(args.linear_value_head_dim);
    const auto conv_t = static_cast<std::uint32_t>(args.linear_conv_kernel_dim);
    const std::uint32_t k_dim = nk * kd;
    const std::uint32_t v_dim = nv * vd;
    const std::uint32_t qkv_dim = (2U * k_dim) + v_dim;

    const auto nh = static_cast<std::uint32_t>(args.num_attention_heads);
    const auto nkv = static_cast<std::uint32_t>(args.num_key_value_heads);
    const auto hd = static_cast<std::uint32_t>(args.head_dim);
    const auto rope_r = static_cast<std::uint32_t>(std::lround(static_cast<double>(hd) * args.partial_rotary_factor));
    const auto ix_nh = static_cast<std::uint32_t>(args.indexer_n_heads);
    const auto ix_nkv = static_cast<std::uint32_t>(args.indexer_kv_heads);
    const auto ix_hd = static_cast<std::uint32_t>(args.indexer_head_dim);
    if (rope_r == 0U || rope_r % 2U != 0U || rope_r > hd || rope_r > ix_hd) {
        throw std::invalid_argument("qwen4 gguf: invalid rotary width");
    }
    return {hidden, hc_count, hc_lowrank, K_hc,    vocab, n_exp, shared_inter, nk,     nv,    kd,     vd,
            conv_t, k_dim,    v_dim,      qkv_dim, nh,    nkv,   hd,           rope_r, ix_nh, ix_nkv, ix_hd};
}

std::function<tt::tt_metal::TensorSpec(ttnn::MeshDevice&)> make_card_bank_order_device_spec(
    const std::string& internal_name,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t banks,
    const std::optional<DenseStreamChoice>& stream,
    ttnn::DataType dt) {
    const ops::DenseStreamConfig cfg = stream ? stream->config
                                              : ops::DenseStreamConfig{
                                                    .layout = ops::DenseStreamLayout::BankLocalNMajor,
                                                    .placement = ops::DenseStreamPlacement::Direct16c};
    const ttnn::DataType x_dtype = stream ? stream->plan.x_dtype : ttnn::DataType::BFLOAT16;
    const ttnn::DataType out_dtype = stream ? stream->plan.out_dtype : ttnn::DataType::BFLOAT16;
    const bool four_d_shape = !stream.has_value() && matrix_family(internal_name) == "shared";
    return [K, N, banks, cfg, x_dtype, dt, out_dtype, four_d_shape, name = internal_name](ttnn::MeshDevice& dev) {
        const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(dev);
        if (info.banks != banks) {
            throw std::invalid_argument(
                "qwen4 gguf: " + name + " device DRAM banks (" + std::to_string(info.banks) + ") != Card banks (" +
                std::to_string(banks) + ")");
        }
        const ops::DenseStreamPlan ds_plan =
            ops::plan_dense_stream(K, N, info, cfg, x_dtype, dt, out_dtype, /*rows=*/1U);
        const auto mc = ops::weight_memory_config(ds_plan, dev);
        const ttnn::Shape shape =
            four_d_shape ? ttnn::Shape({1, 1, ds_plan.nt_per_bank * dense::kTileDim, ds_plan.banks * ds_plan.k})
                         : ttnn::Shape({ds_plan.nt_per_bank * dense::kTileDim, ds_plan.banks * ds_plan.k});
        return tt::tt_metal::TensorSpec(
            shape, tt::tt_metal::TensorLayout(dt, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
    };
}

GgufTensorSpec make_card_dense_spec(
    const PlanContext& ctx,
    std::string internal_name,
    int layer,
    std::string gguf_name,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t k_offset_tiles = 0,
    bool force_bank_order = false) {
    const GgufSet& set = *ctx.set;
    const ShardTensor st = require_tensor(set, gguf_name);
    if (!set.card_metadata()) {
        throw std::invalid_argument("qwen4 gguf: Card tensor '" + gguf_name + "' without CardMetadata");
    }
    const CardTensorDesc* desc_ptr = set.card_metadata()->find_tensor(gguf_name);
    if (desc_ptr == nullptr) {
        throw std::invalid_argument("qwen4 gguf: Card tensor '" + gguf_name + "' missing from ttiom.card.tensors");
    }
    const CardTensorDesc desc = *desc_ptr;
    const std::uint32_t kt = (K + dense::kTileDim - 1U) / dense::kTileDim;
    const std::uint32_t nt = (N + dense::kTileDim - 1U) / dense::kTileDim;
    if (k_offset_tiles + kt > desc.kt || nt != desc.nt) {
        throw std::invalid_argument(std::format(
            "qwen4 gguf: Card tensor '{}' tiles [{}..{}, {}] incompatible with descriptor [{}, {}]",
            gguf_name,
            k_offset_tiles,
            k_offset_tiles + kt,
            nt,
            desc.kt,
            desc.nt));
    }

    const dense::Fidelity fidelity = card_fidelity_for(*set.card_metadata(), internal_name, gguf_name);

    // 1. TTIOM_Q8_CODE_SCALE: Q8Code straight-copy/slice on wired families (always HiFi4, including fused_gr_down),
    //    or host BF16 decode fallback on unwired families and K-sliced tensors.
    if (st.info->type == gguf::Type::TTIOM_Q8_CODE_SCALE) {
        const bool is_gr_down = desc.layout == "fused_gr_down";
        if (is_gr_down && k_offset_tiles != 0U) {
            throw std::invalid_argument(
                "qwen4 gguf: Card Q8 fused_gr_down " + gguf_name + " does not support K slicing");
        }
        const std::uint32_t n_packed = nt * dense::kTileDim;
        const std::optional<DenseStreamChoice> bf16_stream =
            (!is_gr_down && desc.layout == "bank_local_nmajor" && k_offset_tiles == 0U)
                ? ctx.dense_stream_choice(internal_name, K, N, ttnn::DataType::BFLOAT16, dense::Fidelity::HiFi4)
                : std::nullopt;
        const bool q8_fallback_bank_order =
            !is_gr_down && desc.layout == "bank_local_nmajor" && k_offset_tiles == 0U &&
            (force_bank_order || (bf16_stream.has_value() && bf16_stream->k_order == dense::KOrder::Standard));
        const std::optional<dense::LayoutKind> q8_layout =
            is_gr_down ? std::optional<dense::LayoutKind>(dense::LayoutKind::FusedGrDown)
                       : (q8_fallback_bank_order ? std::optional<dense::LayoutKind>(dense::LayoutKind::BankOrder)
                                                 : std::nullopt);
        dense::MatrixPlan plan = ctx.resolve1(
            internal_name,
            gguf_name,
            K,
            N,
            ttnn::DataType::BFLOAT16,
            q8_layout,
            /*q8_scale_groups_intact=*/(k_offset_tiles == 0U),
            /*q8_head_shortlist=*/false,
            dense::KOrder::Standard,
            dense::Fidelity::HiFi4,
            /*explicit_dtype_override=*/false);
        auto bf16_producer =
            [gguf_name, desc, k_offset_tiles, kt](
                const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                decode_card_q8_to_bf16_slice(
                    s, require_tensor(s, gguf_name), desc, first_col, padded_cols, k_offset_tiles, kt, out);
            };
        if (k_offset_tiles != 0U || plan.logical != dense::LogicalFormat::Q8Code) {
            if (q8_fallback_bank_order && plan.layout.kind == dense::LayoutKind::BankOrder) {
                auto bank_order_dev_spec = make_card_bank_order_device_spec(
                    internal_name, K, N, desc.banks, bf16_stream, ttnn::DataType::BFLOAT16);
                return GgufTensorSpec{
                    .internal_name = std::move(internal_name),
                    .layer = layer,
                    .rows = K,
                    .cols = N,
                    .dtype = ttnn::DataType::BFLOAT16,
                    .produce_pages =
                        [gguf_name = std::move(gguf_name), desc, N](
                            const GgufSet& s,
                            std::uint32_t first_col,
                            std::uint32_t padded_cols,
                            std::vector<std::byte>& out) {
                            if (first_col != 0U || padded_cols != N) {
                                throw std::invalid_argument(
                                    "qwen4 gguf: Card Q8 bank-order BF16 fallback " + gguf_name +
                                    " does not support column slicing");
                            }
                            decode_card_q8_to_bf16_bank_local(s, require_tensor(s, gguf_name), desc, out);
                        },
                    .device_spec = std::move(bank_order_dev_spec),
                    .plan = std::move(plan)};
            }
            return GgufTensorSpec{
                .internal_name = std::move(internal_name),
                .layer = layer,
                .rows = K,
                .cols = N,
                .dtype = ttnn::DataType::BFLOAT16,
                .produce_pages = std::move(bf16_producer),
                .plan = std::move(plan)};
        }
        const std::optional<dense::LayoutKind> legacy_layout =
            is_gr_down ? std::optional<dense::LayoutKind>(dense::LayoutKind::FusedGrDown) : std::nullopt;
        dense::MatrixPlan legacy_plan = ctx.resolve1(
            internal_name,
            gguf_name,
            K,
            N,
            ttnn::DataType::BFLOAT16,
            legacy_layout,
            /*q8_scale_groups_intact=*/false,
            /*q8_head_shortlist=*/false,
            dense::KOrder::Standard,
            dense::Fidelity::HiFi4,
            /*explicit_dtype_override=*/true);
        GgufTensorSpec legacy{
            .internal_name = internal_name,
            .layer = layer,
            .rows = K,
            .cols = is_gr_down ? n_packed : N,
            .dtype = ttnn::DataType::BFLOAT16,
            .produce_pages = std::move(bf16_producer),
            .plan = std::move(legacy_plan)};
        const std::uint32_t plan_banks = plan.layout.banks;
        dense::Q8PageProducer producer = [gguf_name, desc, n_packed, is_gr_down, plan_banks](
                                             const GgufSet& s,
                                             std::uint32_t first_col,
                                             std::uint32_t padded_cols,
                                             std::vector<std::byte>& code,
                                             std::vector<std::byte>& scale) -> Q8Error {
            const ShardTensor src = require_tensor(s, gguf_name);
            if (is_gr_down) {
                if (first_col != 0U || padded_cols != n_packed) {
                    throw std::invalid_argument(
                        "qwen4 gguf: Card Q8 fused_gr_down tensor " + gguf_name + " does not support slicing");
                }
                read_card_fused_gr_down_raw(s, src, desc, 0U, ops::kQ8CodeTileBytes, code);
                read_card_fused_gr_down_raw(s, src, desc, desc.scale_offset_bytes, ops::kQ8ScaleStripBytes, scale);
            } else if (first_col == 0U && padded_cols == desc.nt * dense::kTileDim && desc.banks == plan_banks) {
                read_card_bank_local_raw(s, src, desc, 0U, ops::kQ8CodeTileBytes, code);
                read_card_bank_local_raw(s, src, desc, desc.scale_offset_bytes, ops::kQ8ScaleStripBytes, scale);
            } else {
                read_card_bank_local_slice(
                    s, src, desc, 0U, ops::kQ8CodeTileBytes, first_col, padded_cols, plan_banks, code);
                read_card_bank_local_slice(
                    s,
                    src,
                    desc,
                    desc.scale_offset_bytes,
                    ops::kQ8ScaleStripBytes,
                    first_col,
                    padded_cols,
                    plan_banks,
                    scale);
            }
            return std::nullopt;
        };
        return attach_q8(std::move(legacy), plan, std::move(producer), "card");
    }

    const ttnn::DataType dt = card_storage_dtype(st.info->type);

    // 2. Non-Q8 fused_gr_down: straight copy into K-sharded WIDTH_SHARDED DRAM for ops::gr_down.
    if (desc.layout == "fused_gr_down") {
        if (k_offset_tiles != 0U) {
            throw std::invalid_argument("qwen4 gguf: Card fused_gr_down " + gguf_name + " does not support K slicing");
        }
        const std::uint32_t n_packed = nt * dense::kTileDim;
        const std::uint32_t banks = desc.banks;
        dense::MatrixPlan plan = ctx.resolve1(
            internal_name,
            gguf_name,
            K,
            N,
            dt,
            dense::LayoutKind::FusedGrDown,
            /*q8_scale_groups_intact=*/true,
            /*q8_head_shortlist=*/false,
            dense::KOrder::Standard,
            fidelity,
            /*explicit_dtype_override=*/true);
        return GgufTensorSpec{
            .internal_name = std::move(internal_name),
            .layer = layer,
            .rows = K,
            .cols = n_packed,
            .dtype = dt,
            .produce_pages =
                [gguf_name = std::move(gguf_name), desc, n_packed](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                    if (first_col != 0U || padded_cols != n_packed) {
                        throw std::invalid_argument(
                            "qwen4 gguf: Card fused_gr_down " + gguf_name + " does not support column slicing");
                    }
                    read_card_fused_gr_down_raw(s, require_tensor(s, gguf_name), desc, 0U, desc.tile_bytes, out);
                },
            .device_spec =
                [K, n_packed, banks, dt](ttnn::MeshDevice& dev) {
                    const std::uint32_t dev_banks =
                        static_cast<std::uint32_t>(dev.dram_grid_size().x * dev.dram_grid_size().y);
                    if (dev_banks != banks) {
                        throw std::invalid_argument(
                            "qwen4 gguf: gr_down device DRAM banks (" + std::to_string(dev_banks) +
                            ") != Card banks (" + std::to_string(banks) + ")");
                    }
                    const auto mc = ops::gr_down_weight_memory_config(K, n_packed, dt, dev);
                    return tt::tt_metal::TensorSpec(
                        ttnn::Shape({n_packed, K}),
                        tt::tt_metal::TensorLayout(dt, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
                },
            .plan = std::move(plan)};
    }

    const std::optional<DenseStreamChoice> stream = (desc.layout == "bank_local_nmajor" && k_offset_tiles == 0U)
                                                        ? ctx.dense_stream_choice(internal_name, K, N, dt, fidelity)
                                                        : std::nullopt;
    const bool use_bank_order =
        desc.layout == "bank_local_nmajor" && k_offset_tiles == 0U &&
        (force_bank_order || (stream.has_value() && stream->k_order == dense::KOrder::Standard));
    const std::optional<DenseStreamChoice> reordered_stream =
        (desc.layout == "interleaved_tiles" && k_offset_tiles == 0U && ctx.options != nullptr &&
         ctx.options->policy.reordered)
            ? ctx.dense_stream_choice(internal_name, K, N, dt, fidelity)
            : std::nullopt;
    const bool use_reordered_interleaved =
        reordered_stream.has_value() && reordered_stream->k_order == dense::KOrder::Reordered;
    const std::optional<dense::LayoutKind> layout = (use_bank_order || use_reordered_interleaved)
                                                        ? std::optional<dense::LayoutKind>(dense::LayoutKind::BankOrder)
                                                        : std::nullopt;
    const dense::KOrder k_order = use_reordered_interleaved ? dense::KOrder::Reordered : dense::KOrder::Standard;

    dense::MatrixPlan plan = ctx.resolve1(
        internal_name,
        gguf_name,
        K,
        N,
        dt,
        layout,
        /*q8_scale_groups_intact=*/true,
        /*q8_head_shortlist=*/false,
        k_order,
        fidelity,
        /*explicit_dtype_override=*/true);

    if (use_bank_order && plan.layout.kind == dense::LayoutKind::BankOrder) {
        auto bank_order_dev_spec = make_card_bank_order_device_spec(internal_name, K, N, desc.banks, stream, dt);
        GgufTensorSpec spec{
            .internal_name = internal_name,
            .layer = layer,
            .rows = K,
            .cols = N,
            .dtype = dt,
            .produce_pages =
                [gguf_name, desc, N](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                    if (first_col != 0U || padded_cols != N) {
                        throw std::invalid_argument(
                            "qwen4 gguf: Card bank-order " + gguf_name + " does not support column slicing");
                    }
                    read_card_bank_local_raw(s, require_tensor(s, gguf_name), desc, 0U, desc.tile_bytes, out);
                },
            .device_spec = std::move(bank_order_dev_spec),
            .plan = std::move(plan)};
        return spec;
    }

    GgufTensorSpec spec{
        .internal_name = std::move(internal_name),
        .layer = layer,
        .rows = K,
        .cols = N,
        .dtype = dt,
        .produce_pages =
            [gguf_name = std::move(gguf_name), desc, k_offset_tiles, kt](
                const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                read_card_tiles_slice(
                    s, require_tensor(s, gguf_name), desc, first_col, padded_cols, k_offset_tiles, kt, out);
            },
        .plan = std::move(plan)};
    if (use_reordered_interleaved && spec.plan.layout.kind == dense::LayoutKind::BankOrder) {
        return make_bank_order_spec(std::move(spec), *reordered_stream, spec.plan.layout.banks);
    }
    return spec;
}

// One layer's dense tensors under "layers.L.": its hyper-connections, router and shared expert, GDN (`linear`) or
// QSA attention, and its Engram projections (`engram`). The Backbone's layers and the Drafter's share it.
void add_layer_specs(
    GgufUploadPlan& plan,
    const PlanContext& ctx,
    const GgufSet& set,
    const Qwen4Args& args,
    const PlanDims& dims,
    int L,
    bool linear,
    bool engram,
    const GgufPlanOptions& options = {}) {
    const std::uint32_t hidden = dims.hidden;
    const std::uint32_t hc_count = dims.hc_count;
    const std::uint32_t hc_lowrank = dims.hc_lowrank;
    const std::uint32_t K_hc = dims.K_hc;
    const std::uint32_t n_exp = dims.n_exp;
    const std::uint32_t shared_inter = dims.shared_inter;
    const std::uint32_t nk = dims.nk;
    const std::uint32_t nv = dims.nv;
    const std::uint32_t vd = dims.vd;
    const std::uint32_t conv_t = dims.conv_t;
    const std::uint32_t k_dim = dims.k_dim;
    const std::uint32_t v_dim = dims.v_dim;
    const std::uint32_t qkv_dim = dims.qkv_dim;
    const std::uint32_t nh = dims.nh;
    const std::uint32_t nkv = dims.nkv;
    const std::uint32_t hd = dims.hd;
    const std::uint32_t rope_r = dims.rope_r;
    const std::uint32_t ix_nh = dims.ix_nh;
    const std::uint32_t ix_nkv = dims.ix_nkv;
    const std::uint32_t ix_hd = dims.ix_hd;
    const std::string blk = "blk." + std::to_string(L) + ".";
    const std::string lp = "layers." + std::to_string(L) + ".";

    // Hyper-connections (attn & mlp).
    for (const auto& [hc_int, hc_gguf] :
         {std::pair{"attn_hyper_connection.", "hc_attn"}, std::pair{"mlp_hyper_connection.", "hc_ffn"}}) {
        const std::string norm_name = blk + hc_gguf + "_norm.weight";
        check_norm_shape(*require_tensor(set, norm_name).info, K_hc, hidden, hc_count);
        plan.tensors.push_back(
            make_norm_spec(ctx, lp + hc_int + "hc_norm.weight", L, norm_name, K_hc, hidden, hc_count, true));

        const std::string down_int = lp + hc_int + "down_inject.weight";
        const std::string card_di_name = blk + hc_gguf + "_down_inject.weight";
        if (is_card_tensor(set, card_di_name)) {
            plan.tensors.push_back(make_card_dense_spec(ctx, down_int, L, card_di_name, K_hc, hc_lowrank + hc_count));
        } else {
            const ttnn::DataType down_dt = resolve_gr_dtype(options, down_int);
            if (options.gr_fused) {
                plan.tensors.push_back(make_gr_down_inject_fused_spec(
                    ctx, set, down_int, L, blk + hc_gguf, K_hc, hc_lowrank, hc_count, options.dram_banks, down_dt));
            } else {
                plan.tensors.push_back(
                    make_down_inject_spec(ctx, set, down_int, L, blk + hc_gguf, K_hc, hc_lowrank, hc_count, down_dt));
            }
        }

        const std::string up_name = blk + hc_gguf + "_up.weight";
        const std::string up_int = lp + hc_int + "input_mix_weight_up.weight";
        if (is_card_tensor(set, up_name)) {
            plan.tensors.push_back(make_card_dense_spec(
                ctx, up_int, L, up_name, hc_lowrank, K_hc, 0U, /*force_bank_order=*/options.gr_fused));
        } else {
            check_2d_shape(*require_tensor(set, up_name).info, hc_lowrank, K_hc);
            const ttnn::DataType up_dt = resolve_gr_dtype(options, up_int);
            if (options.gr_fused) {
                plan.tensors.push_back(
                    make_gr_up_fused_spec(ctx, up_int, L, up_name, hc_lowrank, K_hc, options.dram_banks, up_dt));
            } else {
                plan.tensors.push_back(make_plain_kn_spec(ctx, up_int, L, up_name, hc_lowrank, K_hc, 0U, up_dt));
            }
        }
    }

    // Router & shared expert.
    check_2d_shape(*require_tensor(set, blk + "ffn_gate_inp.weight").info, hidden, n_exp);
    plan.tensors.push_back(
        make_plain_kn_spec(ctx, lp + "mlp.gate.weight", L, blk + "ffn_gate_inp.weight", hidden, n_exp));

    check_2d_shape(*require_tensor(set, blk + "ffn_gate_inp_shexp.weight").info, hidden, 1U, /*allow_1d=*/true);
    plan.tensors.push_back(make_plain_kn_spec(
        ctx, lp + "mlp.shared_expert_gate.weight", L, blk + "ffn_gate_inp_shexp.weight", hidden, 1U));

    const bool shared_bank_order = options.shared_expert_bank_order && options.role == dense::MatrixRole::Backbone &&
                                   hidden == 2048U && shared_inter == 512U && options.dram_banks == 8U;
    if (is_card_tensor(set, blk + "ffn_gate_shexp.weight")) {
        plan.tensors.push_back(make_card_dense_spec(
            ctx,
            lp + "mlp.shared_expert.gate_proj.weight",
            L,
            blk + "ffn_gate_shexp.weight",
            hidden,
            shared_inter,
            0U,
            shared_bank_order));
    } else {
        check_2d_shape(*require_tensor(set, blk + "ffn_gate_shexp.weight").info, hidden, shared_inter);
        if (shared_bank_order) {
            plan.tensors.push_back(make_shared_expert_bank_order_spec(
                ctx,
                lp + "mlp.shared_expert.gate_proj.weight",
                L,
                blk + "ffn_gate_shexp.weight",
                hidden,
                shared_inter,
                options.dram_banks));
        } else {
            plan.tensors.push_back(make_plain_kn_spec(
                ctx,
                lp + "mlp.shared_expert.gate_proj.weight",
                L,
                blk + "ffn_gate_shexp.weight",
                hidden,
                shared_inter));
        }
    }

    if (is_card_tensor(set, blk + "ffn_up_shexp.weight")) {
        plan.tensors.push_back(make_card_dense_spec(
            ctx,
            lp + "mlp.shared_expert.up_proj.weight",
            L,
            blk + "ffn_up_shexp.weight",
            hidden,
            shared_inter,
            0U,
            shared_bank_order));
    } else {
        check_2d_shape(*require_tensor(set, blk + "ffn_up_shexp.weight").info, hidden, shared_inter);
        if (shared_bank_order) {
            plan.tensors.push_back(make_shared_expert_bank_order_spec(
                ctx,
                lp + "mlp.shared_expert.up_proj.weight",
                L,
                blk + "ffn_up_shexp.weight",
                hidden,
                shared_inter,
                options.dram_banks));
        } else {
            plan.tensors.push_back(make_plain_kn_spec(
                ctx, lp + "mlp.shared_expert.up_proj.weight", L, blk + "ffn_up_shexp.weight", hidden, shared_inter));
        }
    }

    if (is_card_tensor(set, blk + "ffn_down_shexp.weight")) {
        plan.tensors.push_back(make_card_dense_spec(
            ctx,
            lp + "mlp.shared_expert.down_proj.weight",
            L,
            blk + "ffn_down_shexp.weight",
            shared_inter,
            hidden,
            0U,
            shared_bank_order));
    } else {
        check_2d_shape(*require_tensor(set, blk + "ffn_down_shexp.weight").info, shared_inter, hidden);
        if (shared_bank_order) {
            plan.tensors.push_back(make_shared_expert_bank_order_spec(
                ctx,
                lp + "mlp.shared_expert.down_proj.weight",
                L,
                blk + "ffn_down_shexp.weight",
                shared_inter,
                hidden,
                options.dram_banks));
        } else {
            plan.tensors.push_back(make_plain_kn_spec(
                ctx,
                lp + "mlp.shared_expert.down_proj.weight",
                L,
                blk + "ffn_down_shexp.weight",
                shared_inter,
                hidden));
        }
    }

    if (linear) {
        if (is_card_tensor(set, blk + "attn_qkv.weight")) {
            // Card File GDN layer: transforms (transpose_kn, gdn_v_grouped, conv1d_tap_major) are already baked in.
            plan.tensors.push_back(make_card_dense_spec(
                ctx,
                lp + "linear_attn.in_proj_qkv.weight",
                L,
                blk + "attn_qkv.weight",
                hidden,
                qkv_dim,
                0U,
                /*force_bank_order=*/options.gdn_proj));
            plan.tensors.push_back(make_card_dense_spec(
                ctx,
                lp + "linear_attn.in_proj_z.weight",
                L,
                blk + "attn_gate.weight",
                hidden,
                v_dim,
                0U,
                /*force_bank_order=*/options.gdn_proj));
            plan.tensors.push_back(make_card_dense_spec(
                ctx, lp + "linear_attn.conv1d.weight", L, blk + "ssm_conv1d.weight", conv_t, qkv_dim));
            plan.tensors.push_back(
                make_card_dense_spec(ctx, lp + "linear_attn.in_proj_b.weight", L, blk + "ssm_beta.weight", hidden, nv));
            plan.tensors.push_back(make_card_dense_spec(
                ctx, lp + "linear_attn.in_proj_a.weight", L, blk + "ssm_alpha.weight", hidden, nv));
            plan.tensors.push_back(make_card_dense_spec(
                ctx, lp + "linear_attn.out_proj.weight", L, blk + "ssm_out.weight", v_dim, hidden));
        } else {
            // GDN: attn_qkv_gate (fused) vs attn_qkv + attn_gate (split).
            const bool fused_qkvz = set.find(blk + "attn_qkv_gate.weight").has_value();
            const std::string qkv_src = fused_qkvz ? (blk + "attn_qkv_gate.weight") : (blk + "attn_qkv.weight");
            const std::string z_src = fused_qkvz ? (blk + "attn_qkv_gate.weight") : (blk + "attn_gate.weight");
            if (fused_qkvz) {
                check_2d_shape(*require_tensor(set, qkv_src).info, hidden, qkv_dim + v_dim);
            } else {
                check_2d_shape(*require_tensor(set, qkv_src).info, hidden, qkv_dim);
                check_2d_shape(*require_tensor(set, z_src).info, hidden, v_dim);
            }

            const std::string qkv_int = lp + "linear_attn.in_proj_qkv.weight";
            const std::array<std::string_view, 1> qkv_sources{qkv_src};
            const PlanContext::ResolvedOverride qkv_ov = ctx.resolve_override1(qkv_int, qkv_src);
            const PlanContext::ResolvedOverride qkv_eff = ctx.effective_lossy_target(qkv_int, qkv_sources, qkv_ov);
            const std::optional<DenseStreamChoice> qkv_stream =
                ctx.dense_stream_choice(qkv_int, hidden, qkv_dim, qkv_eff.dtype, qkv_eff.fidelity);
            const std::optional<dense::LayoutKind> qkv_layout =
                qkv_stream ? std::optional<dense::LayoutKind>(dense::LayoutKind::BankOrder) : std::nullopt;
            const dense::KOrder qkv_k_order = qkv_stream ? qkv_stream->k_order : dense::KOrder::Standard;
            dense::MatrixPlan qkv_plan = ctx.resolve1(
                qkv_int,
                qkv_src,
                hidden,
                qkv_dim,
                qkv_ov.dtype,
                qkv_layout,
                true,
                false,
                qkv_k_order,
                qkv_ov.fidelity,
                qkv_ov.explicit_dtype_override);
            const auto make_qkv_legacy = [&](dense::MatrixPlan p) {
                const ttnn::DataType dt = p.storage;
                GgufTensorSpec spec{
                    .internal_name = qkv_int,
                    .layer = L,
                    .rows = hidden,
                    .cols = qkv_dim,
                    .dtype = dt,
                    .produce_pages =
                        [qkv_src, hidden, k_dim, v_dim, qkv_dim, nk, nv, vd, dt](
                            const GgufSet& s,
                            std::uint32_t first_col,
                            std::uint32_t padded_cols,
                            std::vector<std::byte>& out) {
                            if (dt == ttnn::DataType::BFLOAT8_B) {
                                std::vector<float> raw;
                                read_rows_f32(s, require_tensor(s, qkv_src), hidden, 0, qkv_dim, raw);
                                std::vector<float> reordered = raw;
                                unreorder_v_heads_blocks(
                                    reordered.data() + (std::size_t{2U * k_dim} * hidden),
                                    raw.data() + (std::size_t{2U * k_dim} * hidden),
                                    nk,
                                    nv,
                                    std::size_t{vd} * hidden);
                                slice_kn_f32_to_bfp8(reordered, hidden, qkv_dim, first_col, padded_cols, out);
                                return;
                            }
                            std::vector<std::byte> raw;
                            read_rows_bf16(s, require_tensor(s, qkv_src), hidden, 0, qkv_dim, raw);
                            const std::size_t row_bytes = std::size_t{hidden} * sizeof(std::uint16_t);
                            std::vector<std::byte> reordered = raw;
                            unreorder_v_heads_blocks(
                                reordered.data() + (std::size_t{2U * k_dim} * row_bytes),
                                raw.data() + (std::size_t{2U * k_dim} * row_bytes),
                                nk,
                                nv,
                                std::size_t{vd} * row_bytes);
                            slice_kn_bf16(reordered, hidden, qkv_dim, first_col, padded_cols, out);
                        },
                    .plan = std::move(p)};
                if (qkv_stream && spec.plan.layout.kind == dense::LayoutKind::BankOrder) {
                    return make_bank_order_spec(std::move(spec), *qkv_stream, spec.plan.layout.banks);
                }
                return spec;
            };
            if (qkv_plan.logical != dense::LogicalFormat::Q8Code) {
                plan.tensors.push_back(make_qkv_legacy(std::move(qkv_plan)));
            } else {
                const std::array<std::string_view, 1> sources{qkv_src};
                const std::string prefix = q8_prefix_for(ctx, qkv_int, sources);
                dense::Q8PageProducer producer =
                    make_gdn_qkv_q8_producer(qkv_src, hidden, k_dim, v_dim, qkv_dim, nk, nv, vd, qkv_plan.layout.banks);
                GgufTensorSpec legacy = make_qkv_legacy(ctx.resolve_legacy1(
                    qkv_int,
                    qkv_src,
                    hidden,
                    qkv_dim,
                    qkv_ov.dtype,
                    qkv_layout,
                    qkv_k_order,
                    qkv_ov.fidelity,
                    qkv_ov.explicit_dtype_override));
                plan.tensors.push_back(attach_q8(std::move(legacy), qkv_plan, std::move(producer), prefix));
            }

            const std::uint32_t z_row_off = fused_qkvz ? qkv_dim : 0U;
            const std::string z_int = lp + "linear_attn.in_proj_z.weight";
            const std::array<std::string_view, 1> z_sources{z_src};
            const PlanContext::ResolvedOverride z_ov = ctx.resolve_override1(z_int, z_src);
            const PlanContext::ResolvedOverride z_eff = ctx.effective_lossy_target(z_int, z_sources, z_ov);
            const std::optional<DenseStreamChoice> z_stream =
                ctx.dense_stream_choice(z_int, hidden, v_dim, z_eff.dtype, z_eff.fidelity);
            const std::optional<dense::LayoutKind> z_layout =
                z_stream ? std::optional<dense::LayoutKind>(dense::LayoutKind::BankOrder) : std::nullopt;
            const dense::KOrder z_k_order = z_stream ? z_stream->k_order : dense::KOrder::Standard;
            dense::MatrixPlan z_plan = ctx.resolve1(
                z_int,
                z_src,
                hidden,
                v_dim,
                z_ov.dtype,
                z_layout,
                true,
                false,
                z_k_order,
                z_ov.fidelity,
                z_ov.explicit_dtype_override);
            const auto make_z_legacy = [&](dense::MatrixPlan p) {
                const ttnn::DataType dt = p.storage;
                GgufTensorSpec spec{
                    .internal_name = z_int,
                    .layer = L,
                    .rows = hidden,
                    .cols = v_dim,
                    .dtype = dt,
                    .produce_pages =
                        [z_src, z_row_off, hidden, v_dim, nk, nv, vd, dt](
                            const GgufSet& s,
                            std::uint32_t first_col,
                            std::uint32_t padded_cols,
                            std::vector<std::byte>& out) {
                            if (dt == ttnn::DataType::BFLOAT8_B) {
                                std::vector<float> raw;
                                read_rows_f32(s, require_tensor(s, z_src), hidden, z_row_off, v_dim, raw);
                                std::vector<float> reordered(raw.size());
                                unreorder_v_heads_blocks(
                                    reordered.data(), raw.data(), nk, nv, std::size_t{vd} * hidden);
                                slice_kn_f32_to_bfp8(reordered, hidden, v_dim, first_col, padded_cols, out);
                                return;
                            }
                            std::vector<std::byte> raw;
                            read_rows_bf16(s, require_tensor(s, z_src), hidden, z_row_off, v_dim, raw);
                            const std::size_t row_bytes = std::size_t{hidden} * sizeof(std::uint16_t);
                            std::vector<std::byte> reordered(raw.size());
                            unreorder_v_heads_blocks(reordered.data(), raw.data(), nk, nv, std::size_t{vd} * row_bytes);
                            slice_kn_bf16(reordered, hidden, v_dim, first_col, padded_cols, out);
                        },
                    .plan = std::move(p)};
                if (z_stream && spec.plan.layout.kind == dense::LayoutKind::BankOrder) {
                    return make_bank_order_spec(std::move(spec), *z_stream, spec.plan.layout.banks);
                }
                return spec;
            };
            if (z_plan.logical != dense::LogicalFormat::Q8Code) {
                plan.tensors.push_back(make_z_legacy(std::move(z_plan)));
            } else {
                const std::array<std::string_view, 1> sources{z_src};
                const std::string prefix = q8_prefix_for(ctx, z_int, sources);
                dense::Q8PageProducer producer =
                    make_gdn_z_q8_producer(z_src, z_row_off, hidden, v_dim, nk, nv, vd, z_plan.layout.banks);
                GgufTensorSpec legacy = make_z_legacy(ctx.resolve_legacy1(
                    z_int,
                    z_src,
                    hidden,
                    v_dim,
                    z_ov.dtype,
                    z_layout,
                    z_k_order,
                    z_ov.fidelity,
                    z_ov.explicit_dtype_override));
                plan.tensors.push_back(attach_q8(std::move(legacy), z_plan, std::move(producer), prefix));
            }

            // GDN conv1d: channel-major [qkv_dim, T] -> un-reorder V channels -> tap-major [T, qkv_dim] nk.
            const std::string conv_name = blk + "ssm_conv1d.weight";
            check_conv1d_shape(*require_tensor(set, conv_name).info, conv_t, qkv_dim);
            const std::string conv_int = lp + "linear_attn.conv1d.weight";
            dense::MatrixPlan conv_plan = ctx.resolve1(conv_int, conv_name, conv_t, qkv_dim, ttnn::DataType::BFLOAT16);
            plan.tensors.push_back(GgufTensorSpec{
                .internal_name = conv_int,
                .layer = L,
                .rows = conv_t,
                .cols = qkv_dim,
                .dtype = ttnn::DataType::BFLOAT16,
                .produce_pages =
                    [conv_name, conv_t, k_dim, qkv_dim, nk, nv, vd](
                        const GgufSet& s,
                        std::uint32_t first_col,
                        std::uint32_t padded_cols,
                        std::vector<std::byte>& out) {
                        if (first_col != 0U || padded_cols != qkv_dim) {
                            throw std::invalid_argument("qwen4 gguf: conv1d does not support column slicing");
                        }
                        std::vector<float> chan_major;
                        read_rows_f32(s, require_tensor(s, conv_name), conv_t, 0, qkv_dim, chan_major);
                        std::vector<float> reordered = chan_major;
                        unreorder_v_heads_blocks(
                            reordered.data() + (std::size_t{2U * k_dim} * conv_t),
                            chan_major.data() + (std::size_t{2U * k_dim} * conv_t),
                            nk,
                            nv,
                            std::size_t{vd} * conv_t);
                        std::vector<float> tap_major(std::size_t{conv_t} * qkv_dim);
                        for (std::uint32_t c = 0; c < qkv_dim; ++c) {
                            for (std::uint32_t t = 0; t < conv_t; ++t) {
                                tap_major[(std::size_t{t} * qkv_dim) + c] = reordered[(std::size_t{c} * conv_t) + t];
                            }
                        }
                        dense::tilize_nk_f32_to_bf16(tap_major, conv_t, qkv_dim, out);
                    },
                .plan = std::move(conv_plan)});

            // GDN ssm_beta_alpha (fused) vs ssm_beta + ssm_alpha (split).
            const bool fused_ba = set.find(blk + "ssm_beta_alpha.weight").has_value();
            const std::string b_src = fused_ba ? (blk + "ssm_beta_alpha.weight") : (blk + "ssm_beta.weight");
            const std::string a_src = fused_ba ? (blk + "ssm_beta_alpha.weight") : (blk + "ssm_alpha.weight");
            if (fused_ba) {
                check_2d_shape(*require_tensor(set, b_src).info, hidden, 2U * nv);
            } else {
                check_2d_shape(*require_tensor(set, b_src).info, hidden, nv);
                check_2d_shape(*require_tensor(set, a_src).info, hidden, nv);
            }
            const auto add_ba = [&](std::string int_name, std::string src_name, std::uint32_t row_off) {
                dense::MatrixPlan ba_plan = ctx.resolve1(int_name, src_name, hidden, nv, ttnn::DataType::BFLOAT16);
                plan.tensors.push_back(GgufTensorSpec{
                    .internal_name = std::move(int_name),
                    .layer = L,
                    .rows = hidden,
                    .cols = nv,
                    .dtype = ttnn::DataType::BFLOAT16,
                    .produce_pages =
                        [src_name = std::move(src_name), row_off, hidden, nk, nv](
                            const GgufSet& s,
                            std::uint32_t first_col,
                            std::uint32_t padded_cols,
                            std::vector<std::byte>& out) {
                            std::vector<std::byte> raw;
                            read_rows_bf16(s, require_tensor(s, src_name), hidden, row_off, nv, raw);
                            const std::size_t row_bytes = std::size_t{hidden} * sizeof(std::uint16_t);
                            std::vector<std::byte> reordered(raw.size());
                            unreorder_v_heads_blocks(reordered.data(), raw.data(), nk, nv, row_bytes);
                            slice_kn_bf16(reordered, hidden, nv, first_col, padded_cols, out);
                        },
                    .plan = std::move(ba_plan)});
            };
            add_ba(lp + "linear_attn.in_proj_b.weight", b_src, 0U);
            add_ba(lp + "linear_attn.in_proj_a.weight", a_src, fused_ba ? nv : 0U);

            // GDN ssm_out.weight: [v_dim, hidden] -> un-reorder V heads along K (input) dim -> kn [v_dim, hidden].
            const std::string out_name = blk + "ssm_out.weight";
            check_2d_shape(*require_tensor(set, out_name).info, v_dim, hidden);
            const std::string out_int = lp + "linear_attn.out_proj.weight";
            const std::array<std::string_view, 1> out_sources{out_name};
            const PlanContext::ResolvedOverride out_ov = ctx.resolve_override1(out_int, out_name);
            const PlanContext::ResolvedOverride out_eff = ctx.effective_lossy_target(out_int, out_sources, out_ov);
            const std::optional<DenseStreamChoice> out_stream =
                ctx.dense_stream_choice(out_int, v_dim, hidden, out_eff.dtype, out_eff.fidelity);
            const std::optional<dense::LayoutKind> out_layout =
                out_stream ? std::optional<dense::LayoutKind>(dense::LayoutKind::BankOrder) : std::nullopt;
            const dense::KOrder out_k_order = out_stream ? out_stream->k_order : dense::KOrder::Standard;
            dense::MatrixPlan out_plan = ctx.resolve1(
                out_int,
                out_name,
                v_dim,
                hidden,
                out_ov.dtype,
                out_layout,
                /*q8_scale_groups_intact=*/vd % 32U == 0U,
                false,
                out_k_order,
                out_ov.fidelity,
                out_ov.explicit_dtype_override);
            const auto make_out_legacy = [&](dense::MatrixPlan p) {
                const ttnn::DataType dt = p.storage;
                GgufTensorSpec spec{
                    .internal_name = out_int,
                    .layer = L,
                    .rows = v_dim,
                    .cols = hidden,
                    .dtype = dt,
                    .produce_pages =
                        [out_name, v_dim, hidden, nk, nv, vd, dt](
                            const GgufSet& s,
                            std::uint32_t first_col,
                            std::uint32_t padded_cols,
                            std::vector<std::byte>& out) {
                            if (first_col >= hidden) {
                                if (dt == ttnn::DataType::BFLOAT8_B) {
                                    zero_tiles_bfp8(v_dim, padded_cols, out);
                                } else {
                                    zero_tiles_bf16(v_dim, padded_cols, out);
                                }
                                return;
                            }
                            const std::uint32_t valid_n = std::min(hidden - first_col, padded_cols);
                            if (dt == ttnn::DataType::BFLOAT8_B) {
                                std::vector<float> raw;
                                read_rows_f32(s, require_tensor(s, out_name), v_dim, first_col, valid_n, raw);
                                std::vector<float> reordered(raw.size());
                                for (std::uint32_t row = 0; row < valid_n; ++row) {
                                    unreorder_v_heads_blocks(
                                        reordered.data() + (std::size_t{row} * v_dim),
                                        raw.data() + (std::size_t{row} * v_dim),
                                        nk,
                                        nv,
                                        vd);
                                }
                                dense::tilize_kn_f32_to_bfp8(reordered, v_dim, valid_n, padded_cols, out);
                                return;
                            }
                            std::vector<std::byte> raw;
                            read_rows_bf16(s, require_tensor(s, out_name), v_dim, first_col, valid_n, raw);
                            const std::size_t row_bytes = std::size_t{v_dim} * sizeof(std::uint16_t);
                            const std::size_t head_bytes = std::size_t{vd} * sizeof(std::uint16_t);
                            std::vector<std::byte> reordered(raw.size());
                            for (std::uint32_t row = 0; row < valid_n; ++row) {
                                unreorder_v_heads_blocks(
                                    reordered.data() + (std::size_t{row} * row_bytes),
                                    raw.data() + (std::size_t{row} * row_bytes),
                                    nk,
                                    nv,
                                    head_bytes);
                            }
                            dense::tilize_kn_bf16(reordered, v_dim, valid_n, padded_cols, out);
                        },
                    .plan = std::move(p)};
                if (out_stream && spec.plan.layout.kind == dense::LayoutKind::BankOrder) {
                    return make_bank_order_spec(std::move(spec), *out_stream, spec.plan.layout.banks);
                }
                return spec;
            };
            if (out_plan.logical != dense::LogicalFormat::Q8Code) {
                plan.tensors.push_back(make_out_legacy(std::move(out_plan)));
            } else {
                const std::array<std::string_view, 1> sources{out_name};
                const std::string prefix = q8_prefix_for(ctx, out_int, sources);
                dense::Q8PageProducer producer =
                    make_gdn_out_q8_producer(out_name, v_dim, hidden, nk, nv, vd, out_plan.layout.banks);
                GgufTensorSpec legacy = make_out_legacy(ctx.resolve_legacy1(
                    out_int,
                    out_name,
                    v_dim,
                    hidden,
                    out_ov.dtype,
                    out_layout,
                    out_k_order,
                    out_ov.fidelity,
                    out_ov.explicit_dtype_override));
                plan.tensors.push_back(attach_q8(std::move(legacy), out_plan, std::move(producer), prefix));
            }
        }

        // Standard F32 GDN scalars (dt_bias, A_log) and norm stay on the portable path for both portable and Card
        // Files.
        const std::string dt_name = blk + "ssm_dt.bias";
        check_norm_shape(*require_tensor(set, dt_name).info, nv, nv, 1U);
        const std::string dt_int = lp + "linear_attn.dt_bias";
        dense::MatrixPlan dt_plan = ctx.resolve1(dt_int, dt_name, 1U, nv, ttnn::DataType::BFLOAT16);
        plan.tensors.push_back(GgufTensorSpec{
            .internal_name = dt_int,
            .layer = L,
            .rows = 1,
            .cols = nv,
            .dtype = ttnn::DataType::BFLOAT16,
            .produce_pages =
                [dt_name, nk, nv](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                    if (first_col != 0U || padded_cols != nv) {
                        throw std::invalid_argument("qwen4 gguf: dt_bias does not support column slicing");
                    }
                    std::vector<float> raw;
                    read_rows_f32(s, require_tensor(s, dt_name), nv, 0, 1, raw);
                    std::vector<float> reordered(nv);
                    unreorder_v_heads_blocks(reordered.data(), raw.data(), nk, nv, 1U);
                    dense::tilize_nk_f32_to_bf16(reordered, 1U, nv, out);
                },
            .plan = std::move(dt_plan)});

        const std::string a_name = blk + "ssm_a";
        check_norm_shape(*require_tensor(set, a_name).info, nv, nv, 1U);
        const std::string a_int = lp + "linear_attn.A_log";
        dense::MatrixPlan a_plan = ctx.resolve1(a_int, a_name, 1U, nv, ttnn::DataType::BFLOAT16);
        plan.tensors.push_back(GgufTensorSpec{
            .internal_name = a_int,
            .layer = L,
            .rows = 1,
            .cols = nv,
            .dtype = ttnn::DataType::BFLOAT16,
            .produce_pages =
                [a_name, nk, nv](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                    if (first_col != 0U || padded_cols != nv) {
                        throw std::invalid_argument("qwen4 gguf: ssm_a does not support column slicing");
                    }
                    std::vector<float> raw;
                    read_rows_f32(s, require_tensor(s, a_name), nv, 0, 1, raw);
                    for (float& v : raw) {
                        if (!(v < 0.0f)) {
                            throw std::invalid_argument("qwen4 gguf: " + a_name + " must be strictly negative");
                        }
                        v = dense::canonicalize_f32_finite(std::log(-v));
                    }
                    std::vector<float> reordered(nv);
                    unreorder_v_heads_blocks(reordered.data(), raw.data(), nk, nv, 1U);
                    dense::tilize_nk_f32_to_bf16(reordered, 1U, nv, out);
                },
            .plan = std::move(a_plan)});

        check_norm_shape(*require_tensor(set, blk + "ssm_norm.weight").info, vd, vd, 1U);
        plan.tensors.push_back(
            make_norm_spec(ctx, lp + "linear_attn.norm.weight", L, blk + "ssm_norm.weight", vd, vd, 1U, false));
    } else {
        if (is_card_tensor(set, blk + "attn_q.weight")) {
            // Card File QSA layer: transpose_kn and tt_rope are already baked into attn_q/k/v/output and indexer.
            const std::uint32_t q_rows = 2U * nh * hd;
            const std::uint32_t kv_rows = nkv * hd;
            const std::uint32_t ix_qk_rows = (ix_nh + ix_nkv) * ix_hd;
            plan.tensors.push_back(make_card_dense_spec(
                ctx,
                lp + "self_attn.q_proj.weight",
                L,
                blk + "attn_q.weight",
                hidden,
                q_rows,
                0U,
                /*force_bank_order=*/options.qsa_fused));
            plan.tensors.push_back(make_card_dense_spec(
                ctx,
                lp + "self_attn.k_proj.weight",
                L,
                blk + "attn_k.weight",
                hidden,
                kv_rows,
                0U,
                /*force_bank_order=*/options.qsa_fused));
            plan.tensors.push_back(make_card_dense_spec(
                ctx,
                lp + "self_attn.v_proj.weight",
                L,
                blk + "attn_v.weight",
                hidden,
                kv_rows,
                0U,
                /*force_bank_order=*/options.qsa_fused));
            plan.tensors.push_back(make_card_dense_spec(
                ctx, lp + "self_attn.o_proj.weight", L, blk + "attn_output.weight", nh * hd, hidden));
            plan.tensors.push_back(make_card_dense_spec(
                ctx,
                lp + "self_attn.indexer.index_qk_proj.weight",
                L,
                blk + "indexer.index_qk_proj.weight",
                hidden,
                ix_qk_rows,
                0U,
                /*force_bank_order=*/options.qsa_fused));
        } else {
            // QSA: attn_qkv (fused) vs attn_q + attn_k + attn_v (split).
            const std::uint32_t q_rows = 2U * nh * hd;
            const std::uint32_t kv_rows = nkv * hd;
            const bool fused_qkv = set.find(blk + "attn_qkv.weight").has_value();
            const std::string q_src = fused_qkv ? (blk + "attn_qkv.weight") : (blk + "attn_q.weight");
            const std::string k_src = fused_qkv ? (blk + "attn_qkv.weight") : (blk + "attn_k.weight");
            const std::string v_src = fused_qkv ? (blk + "attn_qkv.weight") : (blk + "attn_v.weight");
            if (fused_qkv) {
                check_2d_shape(*require_tensor(set, q_src).info, hidden, q_rows + (2U * kv_rows));
            } else {
                check_2d_shape(*require_tensor(set, q_src).info, hidden, q_rows);
                check_2d_shape(*require_tensor(set, k_src).info, hidden, kv_rows);
                check_2d_shape(*require_tensor(set, v_src).info, hidden, kv_rows);
            }

            // q_proj: per-head TT RoPE on q-half only, gate-half untouched.
            const std::array<std::string_view, 1> q_sources{q_src};
            const QsaRowPlan q_row_plan = make_rope_row_plan(q_src, 0U, nh, hd, 2U * hd, rope_r);
            plan.tensors.push_back(make_qsa_proj_spec(
                ctx,
                lp + "self_attn.q_proj.weight",
                L,
                ops::QsaProjKind::QGate,
                hidden,
                q_rows,
                options,
                q_sources,
                [q_src, hidden, q_rows, nh, hd, rope_r](const GgufSet& s, std::vector<float>& rows) {
                    read_rows_f32(s, require_tensor(s, q_src), hidden, 0, q_rows, rows);
                    rope_permute_rows(rows, nh, hd, 2U * hd, rope_r, hidden);
                },
                &q_row_plan));

            // k_proj: per-head TT RoPE on all nkv heads.
            const std::uint32_t k_off = fused_qkv ? q_rows : 0U;
            const std::array<std::string_view, 1> k_sources{k_src};
            const QsaRowPlan k_row_plan = make_rope_row_plan(k_src, k_off, nkv, hd, hd, rope_r);
            plan.tensors.push_back(make_qsa_proj_spec(
                ctx,
                lp + "self_attn.k_proj.weight",
                L,
                ops::QsaProjKind::K,
                hidden,
                kv_rows,
                options,
                k_sources,
                [k_src, k_off, hidden, kv_rows, nkv, hd, rope_r](const GgufSet& s, std::vector<float>& rows) {
                    read_rows_f32(s, require_tensor(s, k_src), hidden, k_off, kv_rows, rows);
                    rope_permute_rows(rows, nkv, hd, hd, rope_r, hidden);
                },
                &k_row_plan));

            // v_proj: no RoPE.
            const std::uint32_t v_off = fused_qkv ? (q_rows + kv_rows) : 0U;
            const std::string v_int = lp + "self_attn.v_proj.weight";
            const std::array<std::string_view, 1> v_sources{v_src};
            if (options.qsa_fused) {
                const QsaRowPlan v_row_plan =
                    make_identity_row_plan({QsaSegSpec{.name = v_src, .row_offset = v_off, .rows = kv_rows}});
                plan.tensors.push_back(make_qsa_proj_fused_spec(
                    ctx,
                    v_int,
                    L,
                    ops::QsaProjKind::V,
                    hidden,
                    kv_rows,
                    options,
                    v_sources,
                    [v_src, v_off, hidden, kv_rows](const GgufSet& s, ttnn::DataType dt, std::vector<std::byte>& out) {
                        if (dt == ttnn::DataType::BFLOAT8_B) {
                            std::vector<float> f32_rows;
                            read_rows_f32(s, require_tensor(s, v_src), hidden, v_off, kv_rows, f32_rows);
                            dense::tilize_kn_f32_to_bfp8(f32_rows, hidden, kv_rows, kv_rows, out);
                        } else {
                            std::vector<std::byte> bf16_rows;
                            read_rows_bf16(s, require_tensor(s, v_src), hidden, v_off, kv_rows, bf16_rows);
                            dense::tilize_kn_bf16(bf16_rows, hidden, kv_rows, kv_rows, out);
                        }
                    },
                    &v_row_plan));
            } else {
                plan.tensors.push_back(make_plain_kn_spec(ctx, v_int, L, v_src, hidden, kv_rows, v_off));
            }

            // o_proj.
            check_2d_shape(*require_tensor(set, blk + "attn_output.weight").info, nh * hd, hidden);
            plan.tensors.push_back(make_plain_kn_spec(
                ctx, lp + "self_attn.o_proj.weight", L, blk + "attn_output.weight", nh * hd, hidden));

            // indexer.index_qk_proj: concat(indexer.q_proj, indexer.k_proj) + per-head TT RoPE.
            const std::string ix_q_src = blk + "indexer.q_proj.weight";
            const std::string ix_k_src = blk + "indexer.k_proj.weight";
            const std::uint32_t ix_q_rows = ix_nh * ix_hd;
            const std::uint32_t ix_k_rows = ix_nkv * ix_hd;
            const std::uint32_t ix_qk_rows = ix_q_rows + ix_k_rows;
            check_2d_shape(*require_tensor(set, ix_q_src).info, hidden, ix_q_rows);
            check_2d_shape(*require_tensor(set, ix_k_src).info, hidden, ix_k_rows);
            const std::array<std::string_view, 2> ix_sources{ix_q_src, ix_k_src};
            const QsaRowPlan ix_row_plan = make_concat_rope_row_plan(
                {
                    QsaSegSpec{.name = ix_q_src, .row_offset = 0U, .rows = ix_q_rows},
                    QsaSegSpec{.name = ix_k_src, .row_offset = 0U, .rows = ix_k_rows},
                },
                ix_nh + ix_nkv,
                ix_hd,
                rope_r);
            plan.tensors.push_back(make_qsa_proj_spec(
                ctx,
                lp + "self_attn.indexer.index_qk_proj.weight",
                L,
                ops::QsaProjKind::IndexQK,
                hidden,
                ix_qk_rows,
                options,
                ix_sources,
                [ix_q_src, ix_k_src, hidden, ix_q_rows, ix_k_rows, ix_nh, ix_nkv, ix_hd, rope_r](
                    const GgufSet& s, std::vector<float>& combined) {
                    std::vector<float> q_part;
                    std::vector<float> k_part;
                    read_rows_f32(s, require_tensor(s, ix_q_src), hidden, 0, ix_q_rows, q_part);
                    read_rows_f32(s, require_tensor(s, ix_k_src), hidden, 0, ix_k_rows, k_part);
                    combined.clear();
                    combined.reserve(q_part.size() + k_part.size());
                    combined.insert(combined.end(), q_part.begin(), q_part.end());
                    combined.insert(combined.end(), k_part.begin(), k_part.end());
                    rope_permute_rows(combined, ix_nh + ix_nkv, ix_hd, ix_hd, rope_r, hidden);
                },
                &ix_row_plan));
        }

        // Standard F32 QSA & indexer norms stay on the portable path for both portable and Card Files.
        check_norm_shape(*require_tensor(set, blk + "attn_q_norm.weight").info, hd, hd, 1U);
        plan.tensors.push_back(make_norm_spec(
            ctx, lp + "self_attn.q_norm.weight", L, blk + "attn_q_norm.weight", hd, hd, 1U, true, rope_r));

        check_norm_shape(*require_tensor(set, blk + "attn_k_norm.weight").info, hd, hd, 1U);
        plan.tensors.push_back(make_norm_spec(
            ctx, lp + "self_attn.k_norm.weight", L, blk + "attn_k_norm.weight", hd, hd, 1U, true, rope_r));

        check_norm_shape(*require_tensor(set, blk + "indexer.q_norm.weight").info, ix_hd, ix_hd, 1U);
        plan.tensors.push_back(make_norm_spec(
            ctx,
            lp + "self_attn.indexer.q_layernorm.weight",
            L,
            blk + "indexer.q_norm.weight",
            ix_hd,
            ix_hd,
            1U,
            true,
            rope_r));

        check_norm_shape(*require_tensor(set, blk + "indexer.k_norm.weight").info, ix_hd, ix_hd, 1U);
        plan.tensors.push_back(make_norm_spec(
            ctx,
            lp + "self_attn.indexer.k_layernorm.weight",
            L,
            blk + "indexer.k_norm.weight",
            ix_hd,
            ix_hd,
            1U,
            true,
            rope_r));
    }

    // PLE / Engram dense tensors on engram_layers when enabled.
    if (engram) {
        const auto ple_d = static_cast<std::uint32_t>(args.ple_embed_dim);
        const auto ple_t = static_cast<std::uint32_t>(args.ple_conv_kernel_size);

        if (is_card_tensor(set, blk + "ple_kv.weight")) {
            plan.tensors.push_back(
                make_card_dense_spec(ctx, lp + "ple.kv_proj.weight", L, blk + "ple_kv.weight", ple_d, K_hc + hidden));
        } else {
            check_2d_shape(*require_tensor(set, blk + "ple_key.weight").info, ple_d, K_hc);
            check_2d_shape(*require_tensor(set, blk + "ple_value.weight").info, ple_d, hidden);
            if (ctx.options->engram_fused) {
                plan.tensors.push_back(make_paired_kn_spec(
                    ctx,
                    lp + "ple.kv_proj.weight",
                    L,
                    blk + "ple_key.weight",
                    K_hc,
                    blk + "ple_value.weight",
                    hidden,
                    ple_d));
            } else {
                plan.tensors.push_back(
                    make_plain_kn_spec(ctx, lp + "ple.key_proj.weight", L, blk + "ple_key.weight", ple_d, K_hc));
                plan.tensors.push_back(
                    make_plain_kn_spec(ctx, lp + "ple.value_proj.weight", L, blk + "ple_value.weight", ple_d, hidden));
            }
        }

        for (const auto& [int_n, gguf_n] :
             {std::pair{"ple.norm_key.weight", "ple_norm_key.weight"},
              std::pair{"ple.norm_query.weight", "ple_norm_query.weight"},
              std::pair{"ple.norm_conv.weight", "ple_norm_conv.weight"}}) {
            check_norm_shape(*require_tensor(set, blk + gguf_n).info, K_hc, hidden, hc_count);
            plan.tensors.push_back(make_norm_spec(ctx, lp + int_n, L, blk + gguf_n, K_hc, hidden, hc_count, true));
        }

        const std::string pconv = blk + "ple_conv1d.weight";
        const std::string pconv_int = lp + "ple.conv1d.weight";
        if (is_card_tensor(set, pconv)) {
            plan.tensors.push_back(make_card_dense_spec(ctx, pconv_int, L, pconv, ple_t, K_hc));
        } else {
            check_conv1d_shape(*require_tensor(set, pconv).info, ple_t, K_hc);
            dense::MatrixPlan pconv_plan = ctx.resolve1(pconv_int, pconv, ple_t, K_hc, ttnn::DataType::BFLOAT16);
            plan.tensors.push_back(GgufTensorSpec{
                .internal_name = pconv_int,
                .layer = L,
                .rows = ple_t,
                .cols = K_hc,
                .dtype = ttnn::DataType::BFLOAT16,
                .produce_pages =
                    [pconv, ple_t, K_hc](
                        const GgufSet& s,
                        std::uint32_t first_col,
                        std::uint32_t padded_cols,
                        std::vector<std::byte>& out) {
                        if (first_col != 0U || padded_cols != K_hc) {
                            throw std::invalid_argument("qwen4 gguf: ple_conv1d does not support column slicing");
                        }
                        std::vector<float> chan_major;
                        read_rows_f32(s, require_tensor(s, pconv), ple_t, 0, K_hc, chan_major);
                        std::vector<float> tap_major(std::size_t{ple_t} * K_hc);
                        for (std::uint32_t c = 0; c < K_hc; ++c) {
                            for (std::uint32_t t = 0; t < ple_t; ++t) {
                                tap_major[(std::size_t{t} * K_hc) + c] = chan_major[(std::size_t{c} * ple_t) + t];
                            }
                        }
                        dense::tilize_nk_f32_to_bf16(tap_major, ple_t, K_hc, out);
                    },
                .plan = std::move(pconv_plan)});
        }
    }
}

}  // namespace

GgufUploadPlan qwen4_gguf_plan(const GgufSet& set, const Qwen4Args& args, bool engram, const GgufPlanOptions& options) {
    const PlanDims dims = plan_dims(args);
    const std::uint32_t hidden = dims.hidden;
    const std::uint32_t hc_count = dims.hc_count;
    const std::uint32_t hc_lowrank = dims.hc_lowrank;
    const std::uint32_t K_hc = dims.K_hc;
    const std::uint32_t vocab = dims.vocab;

    GgufPlanOptions eff_opts = options;
    if (set.is_card_file()) {
        if (!eff_opts.gr_fused) {
            throw std::invalid_argument(
                "qwen4 gguf: qwen4.gr.fused=false is not supported on Card Files; "
                "use a portable GGUF for unfused GR debugging");
        }
        if (!eff_opts.engram_fused) {
            throw std::invalid_argument(
                "qwen4 gguf: qwen4.engram.fused=false is not supported on Card Files; "
                "use a portable GGUF for unfused Engram debugging");
        }
    }

    const bool shared_bank_order = eff_opts.shared_expert_bank_order && eff_opts.role == dense::MatrixRole::Backbone &&
                                   dims.hidden == 2048U && dims.shared_inter == 512U && eff_opts.dram_banks == 8U;
    const auto sharded = dram_sharded_table_for(
        eff_opts.head_dtype, eff_opts.gr_fused, eff_opts.gdn_proj, eff_opts.qsa_fused, shared_bank_order);
    const PlanContext ctx{.set = &set, .options = &eff_opts, .role = eff_opts.role, .table = sharded};

    GgufUploadPlan plan;
    plan.top = {
        "hyper_connection_mixer.hc_norm.weight",
        "hyper_connection_mixer.input_mix_weight_down.weight",
        "hyper_connection_mixer.input_mix_weight_up.weight",
        "lm_head.weight"};

    // ---- Top tensors ----
    {
        const std::string head_src = set.find("output.weight").has_value() ? "output.weight" : "token_embd.weight";
        if (is_card_tensor(set, head_src)) {
            plan.tensors.push_back(make_card_dense_spec(ctx, "lm_head.weight", -1, head_src, hidden, vocab));
        } else {
            check_2d_shape(*require_tensor(set, head_src).info, hidden, vocab);
            plan.tensors.push_back(
                make_head_kn_spec(ctx, "lm_head.weight", head_src, hidden, vocab, options.head_dtype));
        }

        check_norm_shape(*require_tensor(set, "output_hc_norm.weight").info, K_hc, hidden, hc_count);
        plan.tensors.push_back(make_norm_spec(
            ctx, "hyper_connection_mixer.hc_norm.weight", -1, "output_hc_norm.weight", K_hc, hidden, hc_count, true));

        if (is_card_tensor(set, "output_hc_down.weight")) {
            plan.tensors.push_back(make_card_dense_spec(
                ctx,
                "hyper_connection_mixer.input_mix_weight_down.weight",
                -1,
                "output_hc_down.weight",
                K_hc,
                hc_lowrank));
        } else {
            check_2d_shape(*require_tensor(set, "output_hc_down.weight").info, K_hc, hc_lowrank);
            const ttnn::DataType out_down_dt =
                resolve_gr_dtype(options, "hyper_connection_mixer.input_mix_weight_down.weight");
            if (options.gr_fused) {
                plan.tensors.push_back(make_gr_final_down_fused_spec(
                    ctx,
                    "hyper_connection_mixer.input_mix_weight_down.weight",
                    -1,
                    "output_hc_down.weight",
                    K_hc,
                    hc_lowrank,
                    options.dram_banks,
                    out_down_dt));
            } else {
                plan.tensors.push_back(make_plain_kn_spec(
                    ctx,
                    "hyper_connection_mixer.input_mix_weight_down.weight",
                    -1,
                    "output_hc_down.weight",
                    K_hc,
                    hc_lowrank,
                    0U,
                    out_down_dt));
            }
        }

        if (is_card_tensor(set, "output_hc_up.weight")) {
            plan.tensors.push_back(make_card_dense_spec(
                ctx,
                "hyper_connection_mixer.input_mix_weight_up.weight",
                -1,
                "output_hc_up.weight",
                hc_lowrank,
                K_hc,
                0U,
                /*force_bank_order=*/eff_opts.gr_fused));
        } else {
            check_2d_shape(*require_tensor(set, "output_hc_up.weight").info, hc_lowrank, K_hc);
            const ttnn::DataType out_up_dt =
                resolve_gr_dtype(options, "hyper_connection_mixer.input_mix_weight_up.weight");
            if (options.gr_fused) {
                plan.tensors.push_back(make_gr_up_fused_spec(
                    ctx,
                    "hyper_connection_mixer.input_mix_weight_up.weight",
                    -1,
                    "output_hc_up.weight",
                    hc_lowrank,
                    K_hc,
                    options.dram_banks,
                    out_up_dt));
            } else {
                plan.tensors.push_back(make_plain_kn_spec(
                    ctx,
                    "hyper_connection_mixer.input_mix_weight_up.weight",
                    -1,
                    "output_hc_up.weight",
                    hc_lowrank,
                    K_hc,
                    0U,
                    out_up_dt));
            }
        }
    }

    // ---- Per-layer trunk tensors (0 .. num_hidden_layers - 1; the Drafter's layer is qwen4_drafter_plan's) ----
    for (int L = 0; L < args.num_hidden_layers; ++L) {
        const bool linear = args.layer_types[static_cast<std::size_t>(L)] == "linear_attention";
        const bool engram_layer =
            engram && std::find(args.engram_layers.begin(), args.engram_layers.end(), L) != args.engram_layers.end();
        add_layer_specs(plan, ctx, set, args, dims, L, linear, engram_layer, eff_opts);
    }

    return plan;
}

GgufUploadPlan qwen4_drafter_plan(
    const GgufSet& source, const Qwen4Args& args, int drafter_layer, const GgufPlanOptions& options) {
    const PlanDims dims = plan_dims(args);
    const std::uint32_t hidden = dims.hidden;
    const std::uint32_t hc_count = dims.hc_count;
    const std::uint32_t hc_lowrank = dims.hc_lowrank;
    const std::uint32_t K_hc = dims.K_hc;

    GgufUploadPlan plan;
    // Drafter QSA weights always keep the unfused layout (QSA-WIRE-PREP).
    GgufPlanOptions drafter_opts = options;
    drafter_opts.qsa_fused = false;
    drafter_opts.qsa_dtype_for = nullptr;
    drafter_opts.shared_expert_bank_order = false;
    drafter_opts.role = dense::MatrixRole::Drafter;
    if (source.is_card_file() && !drafter_opts.gr_fused) {
        throw std::invalid_argument(
            "qwen4 gguf: qwen4.gr.fused=false is not supported on Card Files; "
            "use a portable GGUF for unfused GR debugging");
    }
    const auto drafter_sharded =
        dram_sharded_table(ttnn::DataType::BFLOAT16, drafter_opts.gr_fused, /*qsa_fused=*/false);
    const PlanContext ctx{
        .set = &source, .options = &drafter_opts, .role = dense::MatrixRole::Drafter, .table = drafter_sharded};
    add_layer_specs(plan, ctx, source, args, dims, drafter_layer, /*linear=*/false, /*engram=*/false, drafter_opts);

    const std::string nextn = "blk." + std::to_string(drafter_layer) + ".nextn.";
    const std::string eh_proj = nextn + "eh_proj.weight";
    if (is_card_tensor(source, eh_proj)) {
        plan.tensors.push_back(make_card_dense_spec(ctx, "mtp.fc_embedding.weight", -1, eh_proj, hidden, hidden, 0U));
        plan.tensors.push_back(
            make_card_dense_spec(ctx, "mtp.fc_hidden.weight", -1, eh_proj, hidden, hidden, hidden / dense::kTileDim));
    } else {
        check_2d_shape(*require_tensor(source, eh_proj).info, 2U * hidden, hidden);
        plan.tensors.push_back(
            make_input_cols_kn_spec(ctx, "mtp.fc_embedding.weight", eh_proj, 2U * hidden, 0U, hidden, hidden));
        plan.tensors.push_back(
            make_input_cols_kn_spec(ctx, "mtp.fc_hidden.weight", eh_proj, 2U * hidden, hidden, hidden, hidden));
    }

    check_norm_shape(*require_tensor(source, nextn + "enorm.weight").info, hidden, hidden, 1U);
    plan.tensors.push_back(
        make_norm_spec(ctx, "mtp.pre_fc_norm_embedding.weight", -1, nextn + "enorm.weight", hidden, hidden, 1U, true));
    check_norm_shape(*require_tensor(source, nextn + "hnorm.weight").info, K_hc, hidden, hc_count);
    plan.tensors.push_back(
        make_norm_spec(ctx, "mtp.pre_fc_norm_hidden.weight", -1, nextn + "hnorm.weight", K_hc, hidden, hc_count, true));

    check_norm_shape(*require_tensor(source, nextn + "hc_head_norm.weight").info, K_hc, hidden, hc_count);
    plan.tensors.push_back(make_norm_spec(
        ctx,
        "mtp.hyper_connection_mixer.hc_norm.weight",
        -1,
        nextn + "hc_head_norm.weight",
        K_hc,
        hidden,
        hc_count,
        true));
    if (is_card_tensor(source, nextn + "hc_head_down.weight")) {
        plan.tensors.push_back(make_card_dense_spec(
            ctx,
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            -1,
            nextn + "hc_head_down.weight",
            K_hc,
            hc_lowrank));
    } else {
        check_2d_shape(*require_tensor(source, nextn + "hc_head_down.weight").info, K_hc, hc_lowrank);
        const ttnn::DataType head_down_dt =
            resolve_gr_dtype(options, "mtp.hyper_connection_mixer.input_mix_weight_down.weight");
        if (options.gr_fused) {
            plan.tensors.push_back(make_gr_final_down_fused_spec(
                ctx,
                "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                -1,
                nextn + "hc_head_down.weight",
                K_hc,
                hc_lowrank,
                options.dram_banks,
                head_down_dt));
        } else {
            plan.tensors.push_back(make_plain_kn_spec(
                ctx,
                "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                -1,
                nextn + "hc_head_down.weight",
                K_hc,
                hc_lowrank,
                0U,
                head_down_dt));
        }
    }
    if (is_card_tensor(source, nextn + "hc_head_up.weight")) {
        plan.tensors.push_back(make_card_dense_spec(
            ctx,
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
            -1,
            nextn + "hc_head_up.weight",
            hc_lowrank,
            K_hc,
            0U,
            /*force_bank_order=*/drafter_opts.gr_fused));
    } else {
        check_2d_shape(*require_tensor(source, nextn + "hc_head_up.weight").info, hc_lowrank, K_hc);
        const ttnn::DataType head_up_dt =
            resolve_gr_dtype(options, "mtp.hyper_connection_mixer.input_mix_weight_up.weight");
        if (options.gr_fused) {
            plan.tensors.push_back(make_gr_up_fused_spec(
                ctx,
                "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
                -1,
                nextn + "hc_head_up.weight",
                hc_lowrank,
                K_hc,
                options.dram_banks,
                head_up_dt));
        } else {
            plan.tensors.push_back(make_plain_kn_spec(
                ctx,
                "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
                -1,
                nextn + "hc_head_up.weight",
                hc_lowrank,
                K_hc,
                0U,
                head_up_dt));
        }
    }

    for (const auto& spec : plan.tensors) {
        if (spec.layer < 0) {
            plan.top.push_back(spec.internal_name);
        }
    }
    return plan;
}

std::vector<std::uint16_t> load_host_head_bf16(const GgufSet& set, const Qwen4Args& args) {
    const PlanDims dims = plan_dims(args);
    const std::string head_src = set.find("output.weight").has_value() ? "output.weight" : "token_embd.weight";
    const ShardTensor st = require_tensor(set, head_src);
    check_2d_shape(*st.info, dims.hidden, dims.vocab);
    std::vector<std::uint16_t> out(std::size_t{dims.vocab} * dims.hidden);
    constexpr std::uint32_t kChunkRows = 16384;
    std::vector<std::byte> buf;
    for (std::uint32_t row = 0; row < dims.vocab; row += kChunkRows) {
        const std::uint32_t n = std::min(kChunkRows, dims.vocab - row);
        read_rows_bf16(set, st, dims.hidden, row, n, buf);
        std::memcpy(
            out.data() + (std::size_t{row} * dims.hidden),
            buf.data(),
            std::size_t{n} * dims.hidden * sizeof(std::uint16_t));
    }
    return out;
}

}  // namespace ttiom::models::qwen4
