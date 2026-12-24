// SPDX-License-Identifier: Apache-2.0

#include "cache/expert_table.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

#include "cache/bfp8_coded.hpp"
#include "ttiom/loader/gguf_set.hpp"

namespace ttiom::cache::detail {

namespace {

const char* const matrix_names[3] = {"gate", "up", "down"};
constexpr std::array<Matrix, 3> kMatrices = {Matrix::gate, Matrix::up, Matrix::down};

}  // namespace

std::array<MatrixKind, 3> layer_kinds(const GgufSet& set, int l, bool mxfp4_mode) {
    const int experts = set.experts();
    const std::uint64_t hidden = set.hidden_size();
    const std::uint64_t inter = set.intermediate_size();
    std::array<MatrixKind, 3> kinds{};
    for (int m = 0; m < 3; ++m) {
        const Matrix mat = kMatrices[m];
        const gguf::Type type = set.expert_type(l, mat);
        const std::uint64_t rows = (m == 2 ? hidden : inter);
        const std::uint64_t cols = (m == 2 ? inter : hidden);

        std::uint64_t pages = 0;
        std::uint32_t page_bytes = kCodedPageBytes;
        std::uint64_t in_strip = 0;
        std::uint64_t out_strip = 0;

        if (gguf::is_card_type(type)) {
            if (rows == 0 || rows % 32 != 0 || cols == 0 || cols % 32 != 0) {
                throw std::runtime_error(
                    "Expert Cache: layer " + std::to_string(l) + " " + matrix_names[m] + ": Card shape [" +
                    std::to_string(rows) + ", " + std::to_string(cols) + "] requires multiples of 32");
            }
            if (type == gguf::Type::TTIOM_BFP4_B) {
                page_bytes = 576U;
                pages = (rows / 32) * (cols / 32);
                in_strip = (cols / 32) * page_bytes;
                out_strip = in_strip;
            } else if (type == gguf::Type::TTIOM_MXFP4_CODED) {
                if (cols % 64 != 0) {
                    throw std::runtime_error(
                        "Expert Cache: layer " + std::to_string(l) + " " + matrix_names[m] +
                        ": TTIOM_MXFP4_CODED requires cols % 64 == 0");
                }
                page_bytes = kCodedPageBytes;
                pages = (rows / 32) * (cols / 64);
                in_strip = (cols / 64) * page_bytes;
                out_strip = in_strip;
            } else if (type == gguf::Type::TTIOM_BFP8_B) {
                page_bytes = kCodedPageBytes;
                pages = (rows / 32) * (cols / 32);
                in_strip = (cols / 32) * page_bytes;
                out_strip = in_strip;
            } else {
                throw std::runtime_error(
                    "Expert Cache: layer " + std::to_string(l) + " " + matrix_names[m] +
                    ": unsupported Card expert type " + std::string(gguf::type_name(type)));
            }
        } else if (mxfp4_mode) {
            if (rows == 0 || rows % 32 != 0 || cols == 0 || cols % 64 != 0) {
                throw std::runtime_error(
                    "Expert Cache: layer " + std::to_string(l) + " " + matrix_names[m] + ": shape [" +
                    std::to_string(rows) + ", " + std::to_string(cols) +
                    "] requires rows % 32 == 0 and cols % 64 == 0 for MXFP4");
            }
            pages = (rows / 32) * (cols / 64);
            in_strip = mxfp4_strip_bytes(cols);
            out_strip = in_strip;
        } else {
            if (!is_bfp8_convertible(type)) {
                throw std::runtime_error(
                    "Expert Cache: layer " + std::to_string(l) + " " + matrix_names[m] + ": unsupported GGUF type " +
                    std::to_string(static_cast<std::uint32_t>(type)));
            }
            const auto tr = gguf::traits(type);
            if (rows == 0 || rows % 32 != 0 || cols == 0 || cols % 32 != 0 || cols % tr.block_elems != 0) {
                throw std::runtime_error(
                    "Expert Cache: layer " + std::to_string(l) + " " + matrix_names[m] + ": shape [" +
                    std::to_string(rows) + ", " + std::to_string(cols) +
                    "] requires rows % 32 == 0, cols % 32 == 0, and cols % " + std::to_string(tr.block_elems) +
                    " == 0");
            }
            pages = (rows / 32) * (cols / 32);
            in_strip = gguf_strip_bytes(type, cols);
            out_strip = bfp8_strip_bytes(cols);
        }

        if (rows > std::numeric_limits<std::uint32_t>::max() || cols > std::numeric_limits<std::uint32_t>::max() ||
            pages > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error(
                "Expert Cache: layer " + std::to_string(l) + " " + matrix_names[m] +
                ": matrix dimensions overflow uint32_t");
        }

        kinds[m] = MatrixKind{
            .pages = static_cast<std::uint32_t>(pages),
            .page_bytes = page_bytes,
            .rows = static_cast<std::uint32_t>(rows),
            .cols = static_cast<std::uint32_t>(cols),
            .type = type,
            .in_strip_bytes = in_strip,
            .out_strip_bytes = out_strip,
        };

        const std::uint64_t expected_slice = (rows / 32) * in_strip;
        for (int e = 0; e < experts; ++e) {
            const FileRange slice = set.expert_slice(l, mat, e);
            if (slice.size != expected_slice) {
                throw std::runtime_error(
                    "Expert Cache: layer " + std::to_string(l) + " " + matrix_names[m] + " expert " +
                    std::to_string(e) + ": slice size " + std::to_string(slice.size) + " != expected " +
                    std::to_string(expected_slice));
            }
        }
    }
    return kinds;
}

ExpertTable make_table(const GgufSet& set) {
    const int layers = set.layers();
    const int experts = set.experts();
    const bool mxfp4_mode = set.all_experts_mxfp4();
    SourceMode mode = mxfp4_mode ? SourceMode::raw_gguf_mxfp4 : SourceMode::raw_gguf_bfp8;
    if (layers > 0) {
        const gguf::Type t0 = set.expert_type(0, Matrix::gate);
        if (t0 == gguf::Type::TTIOM_BFP4_B) {
            mode = SourceMode::card_bfp4_b;
        } else if (t0 == gguf::Type::TTIOM_MXFP4_CODED) {
            mode = SourceMode::card_mxfp4_coded;
        } else if (t0 == gguf::Type::TTIOM_BFP8_B) {
            mode = SourceMode::card_bfp8_b;
        }
    }

    ExpertTable table{
        .path = set.shard_paths().empty() ? std::filesystem::path{} : set.shard_paths()[0],
        .layers = layers,
        .experts = experts,
        .mode = mode,
        .kinds = {},
        .sources = {},
    };
    table.kinds.reserve(static_cast<std::size_t>(layers));
    table.sources.reserve(static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts));

    for (int l = 0; l < layers; ++l) {
        const std::array<MatrixKind, 3> kinds = layer_kinds(set, l, mxfp4_mode);
        table.kinds.push_back(kinds);

        for (int e = 0; e < experts; ++e) {
            ExpertSource source;
            std::uint64_t copy_offset = 0;
            for (int m = 0; m < 3; ++m) {
                const FileRange slice = set.expert_slice(l, kMatrices[m], e);
                const std::string name =
                    "blk." + std::to_string(l) + ".ffn_" + matrix_names[m] + "_exps.weight[" + std::to_string(e) + "]";
                source.matrices[m] = MatrixSource{
                    .name = name,
                    .bytes = slice,
                    .checksum = {},
                    .copy_offset = copy_offset,
                    .cols = kinds[m].cols,
                    .type = kinds[m].type,
                    .page_bytes = kinds[m].page_bytes,
                    .in_strip_bytes = kinds[m].in_strip_bytes,
                    .out_strip_bytes = kinds[m].out_strip_bytes,
                };
                copy_offset += slice.size;
            }
            source.copy_bytes = copy_offset;
            table.sources.push_back(std::move(source));
        }
    }
    return table;
}

}  // namespace ttiom::cache::detail
