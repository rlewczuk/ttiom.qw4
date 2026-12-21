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
#include <tt-metalium/mesh_device.hpp>

#include "dense/tilize.hpp"
#include "model/dense/dram_sharded_table.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/gr_down.hpp"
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

dense::Fidelity default_fidelity(std::string_view family, ttnn::DataType dtype, const Precision& precision) {
    if (dtype == ttnn::DataType::BFLOAT8_B) {
        return dense::Fidelity::HiFi2;
    }
    if (dtype == ttnn::DataType::BFLOAT4_B) {
        return dense::Fidelity::LoFi;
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

    dense::MatrixPlan resolve(
        std::string_view internal_name,
        std::span<const std::string_view> sources,
        std::uint32_t rows,
        std::uint32_t cols,
        ttnn::DataType stage_dtype,
        std::optional<dense::LayoutKind> layout = std::nullopt) const {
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
        req.fidelity = default_fidelity(family, stage_dtype, options->precision);
        req.gr_fused = options->gr_fused;
        req.qsa_fused = options->qsa_fused;
        req.stream_eligible = dense_stream_eligible(rows, cols);
        const dense::MatrixConstraints constraints = constraints_for(internal_name);
        req.layout =
            layout ? *layout
                   : (constraints.readers > 0U ? dense::LayoutKind::WidthSharded : dense::LayoutKind::Interleaved);
        dense::MatrixPlan plan = dense::resolve_matrix_plan(req, options->policy, constraints);
        dense::validate_matrix_plan(plan);
        return plan;
    }

    dense::MatrixPlan resolve1(
        std::string_view internal_name,
        std::string_view source,
        std::uint32_t rows,
        std::uint32_t cols,
        ttnn::DataType stage_dtype,
        std::optional<dense::LayoutKind> layout = std::nullopt) const {
        const std::array<std::string_view, 1> sources{source};
        return resolve(internal_name, sources, rows, cols, stage_dtype, layout);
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

// Applies TT RoPE permutation to the first `head_dim` rows of each head (stride `head_stride` rows per head).
void rope_permute_rows(
    std::vector<float>& rows,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    std::uint32_t head_stride,
    std::uint32_t r,
    std::uint32_t K) {
    const std::uint32_t non_rot = head_dim - r;
    const std::uint32_t half = r / 2U;
    std::vector<float> tmp(std::size_t{head_dim} * K);
    const std::size_t row_bytes = std::size_t{K} * sizeof(float);
    for (std::uint32_t h = 0; h < n_heads; ++h) {
        float* base = rows.data() + (std::size_t{h} * head_stride * K);
        for (std::uint32_t j = 0; j < non_rot; ++j) {
            std::memcpy(tmp.data() + (std::size_t{j} * K), base + (std::size_t{r + j} * K), row_bytes);
        }
        for (std::uint32_t i = 0; i < half; ++i) {
            std::memcpy(tmp.data() + (std::size_t{non_rot + (2U * i)} * K), base + (std::size_t{i} * K), row_bytes);
            std::memcpy(
                tmp.data() + (std::size_t{non_rot + (2U * i) + 1U} * K), base + (std::size_t{i + half} * K), row_bytes);
        }
        std::memcpy(base, tmp.data(), tmp.size() * sizeof(float));
    }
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
    const std::uint32_t r = nv / nk;
    for (std::uint32_t h = 0; h < nv; ++h) {
        const std::uint32_t a = h / r;
        const std::uint32_t b = h % r;
        const std::uint32_t g = (b * nk) + a;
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

GgufTensorSpec make_plain_kn_spec(
    const PlanContext& ctx,
    std::string internal_name,
    int layer,
    std::string gguf_name,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t row_offset = 0) {
    dense::MatrixPlan plan = ctx.resolve1(internal_name, gguf_name, K, N, ttnn::DataType::BFLOAT16);
    return GgufTensorSpec{
        .internal_name = std::move(internal_name),
        .layer = layer,
        .rows = K,
        .cols = N,
        .dtype = ttnn::DataType::BFLOAT16,
        .produce_pages =
            [gguf_name = std::move(gguf_name), K, N, row_offset](
                const GgufSet& set, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                if (first_col >= N) {
                    zero_tiles_bf16(K, padded_cols, out);
                    return;
                }
                const ShardTensor st = require_tensor(set, gguf_name);
                const std::uint32_t valid_n = std::min(N - first_col, padded_cols);
                std::vector<std::byte> bf16_rows;
                read_rows_bf16(set, st, K, row_offset + first_col, valid_n, bf16_rows);
                dense::tilize_kn_bf16(bf16_rows, K, valid_n, padded_cols, out);
            },
        .plan = std::move(plan)};
}

GgufTensorSpec make_head_kn_spec(
    const PlanContext& ctx,
    std::string internal_name,
    std::string gguf_name,
    std::uint32_t K,
    std::uint32_t N,
    ttnn::DataType head_dtype) {
    if (head_dtype == ttnn::DataType::BFLOAT16) {
        return make_plain_kn_spec(ctx, std::move(internal_name), -1, std::move(gguf_name), K, N);
    }
    if (head_dtype != ttnn::DataType::BFLOAT8_B && head_dtype != ttnn::DataType::BFLOAT4_B) {
        throw std::invalid_argument("qwen4 gguf: unsupported head_dtype for lm_head.weight");
    }
    const std::size_t out_tile_bytes = (head_dtype == ttnn::DataType::BFLOAT8_B) ? 1088U : 576U;
    dense::MatrixPlan plan = ctx.resolve1(internal_name, gguf_name, K, N, head_dtype);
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
    dense::MatrixPlan plan = ctx.resolve1(internal_name, gguf_name, K, N, ttnn::DataType::BFLOAT16);
    return GgufTensorSpec{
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
    std::uint32_t S) {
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
    dense::MatrixPlan plan = ctx.resolve(internal_name, sources, K_hc, N_out, ttnn::DataType::BFLOAT16);
    return GgufTensorSpec{
        .internal_name = std::move(internal_name),
        .layer = layer,
        .rows = K_hc,
        .cols = N_out,
        .dtype = ttnn::DataType::BFLOAT16,
        .produce_pages =
            [fused, fused_name, down_name, inject_name, K_hc, L, S, N_out](
                const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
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
        .plan = std::move(plan)};
}

ttnn::DataType resolve_gr_dtype(const GgufPlanOptions& options, std::string_view internal_name) {
    const ttnn::DataType dt = options.gr_dtype_for ? options.gr_dtype_for(internal_name) : ttnn::DataType::BFLOAT16;
    if (dt != ttnn::DataType::BFLOAT16) {
        throw std::invalid_argument(
            "qwen4 gguf: unsupported GR weight dtype for " + std::string(internal_name) +
            " (only BFLOAT16 is implemented)");
    }
    return dt;
}

ttnn::DataType resolve_qsa_dtype(const GgufPlanOptions& options, std::string_view internal_name) {
    const ttnn::DataType dt = options.qsa_dtype_for ? options.qsa_dtype_for(internal_name) : ttnn::DataType::BFLOAT16;
    if (dt != ttnn::DataType::BFLOAT16) {
        throw std::invalid_argument(
            "qwen4 gguf: unsupported QSA weight dtype for " + std::string(internal_name) +
            " (only BFLOAT16 is implemented)");
    }
    return dt;
}

std::size_t qsa_proj_packed_bytes(
    std::string_view internal_name, std::uint32_t K, std::uint32_t N, std::uint32_t banks) {
    if (banks == 0U || K % dense::kTileDim != 0U || N % dense::kTileDim != 0U) {
        throw std::invalid_argument(std::format(
            "qwen4 gguf: {} shape [{}, {}] invalid for QSA bank-order packing (banks={})", internal_name, K, N, banks));
    }
    const std::uint32_t kt = K / dense::kTileDim;
    const std::uint32_t nt = N / dense::kTileDim;
    const std::uint32_t nt_per_bank = (nt + banks - 1U) / banks;
    return std::size_t{kt} * banks * nt_per_bank * dense::kBf16TileBytes;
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
    std::function<void(const GgufSet&, std::vector<std::byte>&)> produce_kn_tiles) {
    const ttnn::DataType dt = resolve_qsa_dtype(options, internal_name);
    const std::uint32_t banks = options.dram_banks;
    const std::size_t packed = qsa_proj_packed_bytes(internal_name, K, N, banks);
    dense::MatrixPlan plan = ctx.resolve(internal_name, sources, K, N, dt, dense::LayoutKind::BankOrder);
    const std::string err = "qwen4 gguf: fused qsa " + internal_name + " does not support column slicing";
    return GgufTensorSpec{
        .internal_name = std::move(internal_name),
        .layer = layer,
        .rows = K,
        .cols = N,
        .dtype = dt,
        .produce_pages =
            [produce_kn_tiles = std::move(produce_kn_tiles), kind, K, N, banks, packed, err](
                const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                if (first_col != 0U || padded_cols != N) {
                    throw std::invalid_argument(err);
                }
                produce_kn_tiles(s, out);
                out.resize(packed, std::byte{0});
                ops::pack_qsa_proj_weights_inplace(kind, out, dense::kBf16TileBytes, K, N, banks);
            },
        .device_spec = make_qsa_proj_device_spec(kind, K, N, banks, dt),
        .plan = std::move(plan)};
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
    std::function<void(const GgufSet&, std::vector<float>&)> load_rows) {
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
            [load_rows = std::move(load_rows), K, N](const GgufSet& s, std::vector<std::byte>& out) {
                std::vector<float> rows;
                load_rows(s, rows);
                dense::tilize_kn_f32_to_bf16(rows, K, N, N, out);
            });
    }
    dense::MatrixPlan plan = ctx.resolve(internal_name, sources, K, N, ttnn::DataType::BFLOAT16);
    return GgufTensorSpec{
        .internal_name = std::move(internal_name),
        .layer = layer,
        .rows = K,
        .cols = N,
        .dtype = ttnn::DataType::BFLOAT16,
        .produce_pages =
            [load_rows = std::move(load_rows), K, N](
                const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                std::vector<float> rows;
                load_rows(s, rows);
                slice_kn_f32_to_bf16(rows, K, N, first_col, padded_cols, out);
            },
        .plan = std::move(plan)};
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
    ttnn::DataType dtype) {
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
    dense::MatrixPlan plan = ctx.resolve(internal_name, sources, K_hc, n_raw, dtype, dense::LayoutKind::FusedGrDown);
    return GgufTensorSpec{
        .internal_name = std::move(internal_name),
        .layer = layer,
        .rows = K_hc,
        .cols = n_packed,
        .dtype = dtype,
        .produce_pages =
            [fused, fused_name, down_name, inject_name, K_hc, L, S, n_raw, n_packed, kt, n_tiles, banks](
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
                dense::tilize_kn_f32_to_bf16(vals, K_hc, n_raw, n_packed, out);
                ops::pack_gr_down_inplace(out, dense::kBf16TileBytes, kt, n_tiles, banks);
            },
        .device_spec =
            [K_hc, n_packed, banks, dtype](ttnn::MeshDevice& dev) {
                const std::uint32_t dev_banks =
                    static_cast<std::uint32_t>(dev.dram_grid_size().x * dev.dram_grid_size().y);
                if (dev_banks != banks) {
                    throw std::invalid_argument(
                        "qwen4 gguf: gr_down device DRAM banks (" + std::to_string(dev_banks) + ") != planned banks (" +
                        std::to_string(banks) + ")");
                }
                const auto mc = ops::gr_down_weight_memory_config(K_hc, n_packed, dtype, dev);
                return tt::tt_metal::TensorSpec(
                    ttnn::Shape({n_packed, K_hc}),
                    tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
            },
        .plan = std::move(plan)};
}

GgufTensorSpec make_gr_final_down_fused_spec(
    const PlanContext& ctx,
    std::string internal_name,
    int layer,
    std::string gguf_name,
    std::uint32_t K_hc,
    std::uint32_t L,
    std::uint32_t banks,
    ttnn::DataType dtype) {
    check_gr_down_pack_dims(internal_name, K_hc, banks);
    const std::uint32_t n_tiles = (L + dense::kTileDim - 1U) / dense::kTileDim;
    const std::uint32_t n_packed = n_tiles * dense::kTileDim;
    const std::uint32_t kt = K_hc / dense::kTileDim;
    dense::MatrixPlan plan = ctx.resolve1(internal_name, gguf_name, K_hc, L, dtype, dense::LayoutKind::FusedGrDown);
    return GgufTensorSpec{
        .internal_name = std::move(internal_name),
        .layer = layer,
        .rows = K_hc,
        .cols = n_packed,
        .dtype = dtype,
        .produce_pages =
            [gguf_name = std::move(gguf_name), K_hc, L, n_packed, kt, n_tiles, banks](
                const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                if (first_col != 0U || padded_cols != n_packed) {
                    throw std::invalid_argument("qwen4 gguf: fused gr final down does not support column slicing");
                }
                std::vector<float> vals;
                read_rows_f32(s, require_tensor(s, gguf_name), K_hc, 0, L, vals);
                for (float& v : vals) {
                    v *= 0.25f;
                }
                dense::tilize_kn_f32_to_bf16(vals, K_hc, L, n_packed, out);
                ops::pack_gr_down_inplace(out, dense::kBf16TileBytes, kt, n_tiles, banks);
            },
        .device_spec =
            [K_hc, n_packed, banks, dtype](ttnn::MeshDevice& dev) {
                const std::uint32_t dev_banks =
                    static_cast<std::uint32_t>(dev.dram_grid_size().x * dev.dram_grid_size().y);
                if (dev_banks != banks) {
                    throw std::invalid_argument(
                        "qwen4 gguf: gr_down device DRAM banks (" + std::to_string(dev_banks) + ") != planned banks (" +
                        std::to_string(banks) + ")");
                }
                const auto mc = ops::gr_down_weight_memory_config(K_hc, n_packed, dtype, dev);
                return tt::tt_metal::TensorSpec(
                    ttnn::Shape({n_packed, K_hc}),
                    tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
            },
        .plan = std::move(plan)};
}

GgufTensorSpec make_gr_up_fused_spec(
    const PlanContext& ctx,
    std::string internal_name,
    int layer,
    std::string gguf_name,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t banks,
    ttnn::DataType dtype) {
    if (banks == 0U || K % dense::kTileDim != 0U || N % dense::kTileDim != 0U) {
        throw std::invalid_argument(std::format(
            "qwen4 gguf: {} shape [{}, {}] invalid for bank-order packing (banks={})", internal_name, K, N, banks));
    }
    const std::uint32_t kt = K / dense::kTileDim;
    const std::uint32_t nt = N / dense::kTileDim;
    const std::uint32_t nt_per_bank = (nt + banks - 1U) / banks;
    const std::size_t packed_bytes = std::size_t{kt} * banks * nt_per_bank * dense::kBf16TileBytes;
    dense::MatrixPlan plan = ctx.resolve1(internal_name, gguf_name, K, N, dtype, dense::LayoutKind::BankOrder);
    return GgufTensorSpec{
        .internal_name = std::move(internal_name),
        .layer = layer,
        .rows = K,
        .cols = N,
        .dtype = dtype,
        .produce_pages =
            [gguf_name = std::move(gguf_name), K, N, kt, nt, banks, packed_bytes](
                const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                if (first_col != 0U || padded_cols != N) {
                    throw std::invalid_argument("qwen4 gguf: fused gr up does not support column slicing");
                }
                std::vector<std::byte> bf16_rows;
                read_rows_bf16(s, require_tensor(s, gguf_name), K, 0, N, bf16_rows);
                dense::tilize_kn_bf16(bf16_rows, K, N, N, out);
                out.resize(packed_bytes, std::byte{0});
                ops::pack_bank_local_nmajor_inplace(out, dense::kBf16TileBytes, kt, nt, banks);
            },
        .device_spec =
            [K, N, banks, dtype](ttnn::MeshDevice& dev) {
                const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(dev);
                if (info.banks != banks) {
                    throw std::invalid_argument(
                        "qwen4 gguf: gr_up device DRAM banks (" + std::to_string(info.banks) + ") != planned banks (" +
                        std::to_string(banks) + ")");
                }
                ops::DenseStreamConfig ds_cfg;
                ds_cfg.layout = ops::DenseStreamLayout::BankLocalNMajor;
                ds_cfg.placement = ops::DenseStreamPlacement::Direct16c;
                const ops::DenseStreamPlan ds_plan =
                    ops::plan_dense_stream(K, N, info, ds_cfg, ttnn::DataType::FLOAT32, dtype, ttnn::DataType::FLOAT32);
                const auto mc = ops::weight_memory_config(ds_plan, dev);
                return tt::tt_metal::TensorSpec(
                    ttnn::Shape({ds_plan.nt_per_bank * dense::kTileDim, ds_plan.banks * ds_plan.k}),
                    tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
            },
        .plan = std::move(plan)};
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
        const ttnn::DataType down_dt = resolve_gr_dtype(options, down_int);
        if (options.gr_fused) {
            plan.tensors.push_back(make_gr_down_inject_fused_spec(
                ctx, set, down_int, L, blk + hc_gguf, K_hc, hc_lowrank, hc_count, options.dram_banks, down_dt));
        } else {
            plan.tensors.push_back(
                make_down_inject_spec(ctx, set, down_int, L, blk + hc_gguf, K_hc, hc_lowrank, hc_count));
        }

        const std::string up_name = blk + hc_gguf + "_up.weight";
        const std::string up_int = lp + hc_int + "input_mix_weight_up.weight";
        check_2d_shape(*require_tensor(set, up_name).info, hc_lowrank, K_hc);
        const ttnn::DataType up_dt = resolve_gr_dtype(options, up_int);
        if (options.gr_fused) {
            plan.tensors.push_back(
                make_gr_up_fused_spec(ctx, up_int, L, up_name, hc_lowrank, K_hc, options.dram_banks, up_dt));
        } else {
            plan.tensors.push_back(make_plain_kn_spec(ctx, up_int, L, up_name, hc_lowrank, K_hc));
        }
    }

    // Router & shared expert.
    check_2d_shape(*require_tensor(set, blk + "ffn_gate_inp.weight").info, hidden, n_exp);
    plan.tensors.push_back(
        make_plain_kn_spec(ctx, lp + "mlp.gate.weight", L, blk + "ffn_gate_inp.weight", hidden, n_exp));

    check_2d_shape(*require_tensor(set, blk + "ffn_gate_inp_shexp.weight").info, hidden, 1U, /*allow_1d=*/true);
    plan.tensors.push_back(make_plain_kn_spec(
        ctx, lp + "mlp.shared_expert_gate.weight", L, blk + "ffn_gate_inp_shexp.weight", hidden, 1U));

    check_2d_shape(*require_tensor(set, blk + "ffn_gate_shexp.weight").info, hidden, shared_inter);
    plan.tensors.push_back(make_plain_kn_spec(
        ctx, lp + "mlp.shared_expert.gate_proj.weight", L, blk + "ffn_gate_shexp.weight", hidden, shared_inter));

    check_2d_shape(*require_tensor(set, blk + "ffn_up_shexp.weight").info, hidden, shared_inter);
    plan.tensors.push_back(make_plain_kn_spec(
        ctx, lp + "mlp.shared_expert.up_proj.weight", L, blk + "ffn_up_shexp.weight", hidden, shared_inter));

    check_2d_shape(*require_tensor(set, blk + "ffn_down_shexp.weight").info, shared_inter, hidden);
    plan.tensors.push_back(make_plain_kn_spec(
        ctx, lp + "mlp.shared_expert.down_proj.weight", L, blk + "ffn_down_shexp.weight", shared_inter, hidden));

    if (linear) {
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
        dense::MatrixPlan qkv_plan = ctx.resolve1(qkv_int, qkv_src, hidden, qkv_dim, ttnn::DataType::BFLOAT16);
        plan.tensors.push_back(GgufTensorSpec{
            .internal_name = qkv_int,
            .layer = L,
            .rows = hidden,
            .cols = qkv_dim,
            .dtype = ttnn::DataType::BFLOAT16,
            .produce_pages =
                [qkv_src, hidden, k_dim, v_dim, qkv_dim, nk, nv, vd](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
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
            .plan = std::move(qkv_plan)});

        const std::uint32_t z_row_off = fused_qkvz ? qkv_dim : 0U;
        const std::string z_int = lp + "linear_attn.in_proj_z.weight";
        dense::MatrixPlan z_plan = ctx.resolve1(z_int, z_src, hidden, v_dim, ttnn::DataType::BFLOAT16);
        plan.tensors.push_back(GgufTensorSpec{
            .internal_name = z_int,
            .layer = L,
            .rows = hidden,
            .cols = v_dim,
            .dtype = ttnn::DataType::BFLOAT16,
            .produce_pages =
                [z_src, z_row_off, hidden, v_dim, nk, nv, vd](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                    std::vector<std::byte> raw;
                    read_rows_bf16(s, require_tensor(s, z_src), hidden, z_row_off, v_dim, raw);
                    const std::size_t row_bytes = std::size_t{hidden} * sizeof(std::uint16_t);
                    std::vector<std::byte> reordered(raw.size());
                    unreorder_v_heads_blocks(reordered.data(), raw.data(), nk, nv, std::size_t{vd} * row_bytes);
                    slice_kn_bf16(reordered, hidden, v_dim, first_col, padded_cols, out);
                },
            .plan = std::move(z_plan)});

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
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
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

        // GDN dt_bias: [nv] -> un-reorder V heads -> nk [1, nv].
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

        // GDN ssm_a (-exp(A_log)) -> log(-v) -> un-reorder V heads -> nk [1, nv].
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

        // GDN ssm_norm.weight: verbatim (no -1).
        check_norm_shape(*require_tensor(set, blk + "ssm_norm.weight").info, vd, vd, 1U);
        plan.tensors.push_back(
            make_norm_spec(ctx, lp + "linear_attn.norm.weight", L, blk + "ssm_norm.weight", vd, vd, 1U, false));

        // GDN ssm_out.weight: [v_dim, hidden] -> un-reorder V heads along K (input) dim -> kn [v_dim, hidden].
        const std::string out_name = blk + "ssm_out.weight";
        check_2d_shape(*require_tensor(set, out_name).info, v_dim, hidden);
        const std::string out_int = lp + "linear_attn.out_proj.weight";
        dense::MatrixPlan out_plan = ctx.resolve1(out_int, out_name, v_dim, hidden, ttnn::DataType::BFLOAT16);
        plan.tensors.push_back(GgufTensorSpec{
            .internal_name = out_int,
            .layer = L,
            .rows = v_dim,
            .cols = hidden,
            .dtype = ttnn::DataType::BFLOAT16,
            .produce_pages =
                [out_name, v_dim, hidden, nk, nv, vd](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                    if (first_col >= hidden) {
                        zero_tiles_bf16(v_dim, padded_cols, out);
                        return;
                    }
                    const std::uint32_t valid_n = std::min(hidden - first_col, padded_cols);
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
            .plan = std::move(out_plan)});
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
            }));

        // k_proj: per-head TT RoPE on all nkv heads.
        const std::uint32_t k_off = fused_qkv ? q_rows : 0U;
        const std::array<std::string_view, 1> k_sources{k_src};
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
            }));

        // v_proj: no RoPE.
        const std::uint32_t v_off = fused_qkv ? (q_rows + kv_rows) : 0U;
        const std::string v_int = lp + "self_attn.v_proj.weight";
        const std::array<std::string_view, 1> v_sources{v_src};
        if (options.qsa_fused) {
            plan.tensors.push_back(make_qsa_proj_fused_spec(
                ctx,
                v_int,
                L,
                ops::QsaProjKind::V,
                hidden,
                kv_rows,
                options,
                v_sources,
                [v_src, v_off, hidden, kv_rows](const GgufSet& s, std::vector<std::byte>& out) {
                    std::vector<std::byte> bf16_rows;
                    read_rows_bf16(s, require_tensor(s, v_src), hidden, v_off, kv_rows, bf16_rows);
                    dense::tilize_kn_bf16(bf16_rows, hidden, kv_rows, kv_rows, out);
                }));
        } else {
            plan.tensors.push_back(make_plain_kn_spec(ctx, v_int, L, v_src, hidden, kv_rows, v_off));
        }

        // o_proj.
        check_2d_shape(*require_tensor(set, blk + "attn_output.weight").info, nh * hd, hidden);
        plan.tensors.push_back(
            make_plain_kn_spec(ctx, lp + "self_attn.o_proj.weight", L, blk + "attn_output.weight", nh * hd, hidden));

        // q_norm & k_norm: -1 + TT RoPE.
        check_norm_shape(*require_tensor(set, blk + "attn_q_norm.weight").info, hd, hd, 1U);
        plan.tensors.push_back(make_norm_spec(
            ctx, lp + "self_attn.q_norm.weight", L, blk + "attn_q_norm.weight", hd, hd, 1U, true, rope_r));

        check_norm_shape(*require_tensor(set, blk + "attn_k_norm.weight").info, hd, hd, 1U);
        plan.tensors.push_back(make_norm_spec(
            ctx, lp + "self_attn.k_norm.weight", L, blk + "attn_k_norm.weight", hd, hd, 1U, true, rope_r));

        // indexer.index_qk_proj: concat(indexer.q_proj, indexer.k_proj) + per-head TT RoPE.
        const std::string ix_q_src = blk + "indexer.q_proj.weight";
        const std::string ix_k_src = blk + "indexer.k_proj.weight";
        const std::uint32_t ix_q_rows = ix_nh * ix_hd;
        const std::uint32_t ix_k_rows = ix_nkv * ix_hd;
        const std::uint32_t ix_qk_rows = ix_q_rows + ix_k_rows;
        check_2d_shape(*require_tensor(set, ix_q_src).info, hidden, ix_q_rows);
        check_2d_shape(*require_tensor(set, ix_k_src).info, hidden, ix_k_rows);
        const std::array<std::string_view, 2> ix_sources{ix_q_src, ix_k_src};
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
            }));

        // indexer.q_layernorm & k_layernorm: -1 + TT RoPE.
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

        check_2d_shape(*require_tensor(set, blk + "ple_key.weight").info, ple_d, K_hc);
        plan.tensors.push_back(
            make_plain_kn_spec(ctx, lp + "ple.key_proj.weight", L, blk + "ple_key.weight", ple_d, K_hc));

        check_2d_shape(*require_tensor(set, blk + "ple_value.weight").info, ple_d, hidden);
        plan.tensors.push_back(
            make_plain_kn_spec(ctx, lp + "ple.value_proj.weight", L, blk + "ple_value.weight", ple_d, hidden));

        for (const auto& [int_n, gguf_n] :
             {std::pair{"ple.norm_key.weight", "ple_norm_key.weight"},
              std::pair{"ple.norm_query.weight", "ple_norm_query.weight"},
              std::pair{"ple.norm_conv.weight", "ple_norm_conv.weight"}}) {
            check_norm_shape(*require_tensor(set, blk + gguf_n).info, K_hc, hidden, hc_count);
            plan.tensors.push_back(make_norm_spec(ctx, lp + int_n, L, blk + gguf_n, K_hc, hidden, hc_count, true));
        }

        const std::string pconv = blk + "ple_conv1d.weight";
        check_conv1d_shape(*require_tensor(set, pconv).info, ple_t, K_hc);
        const std::string pconv_int = lp + "ple.conv1d.weight";
        dense::MatrixPlan pconv_plan = ctx.resolve1(pconv_int, pconv, ple_t, K_hc, ttnn::DataType::BFLOAT16);
        plan.tensors.push_back(GgufTensorSpec{
            .internal_name = pconv_int,
            .layer = L,
            .rows = ple_t,
            .cols = K_hc,
            .dtype = ttnn::DataType::BFLOAT16,
            .produce_pages =
                [pconv, ple_t, K_hc](
                    const GgufSet& s, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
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

}  // namespace

GgufUploadPlan qwen4_gguf_plan(const GgufSet& set, const Qwen4Args& args, bool engram, const GgufPlanOptions& options) {
    const PlanDims dims = plan_dims(args);
    const std::uint32_t hidden = dims.hidden;
    const std::uint32_t hc_count = dims.hc_count;
    const std::uint32_t hc_lowrank = dims.hc_lowrank;
    const std::uint32_t K_hc = dims.K_hc;
    const std::uint32_t vocab = dims.vocab;

    const auto sharded =
        dram_sharded_table_for(options.head_dtype, options.gr_fused, options.gdn_proj, options.qsa_fused);
    const PlanContext ctx{.set = &set, .options = &options, .role = options.role, .table = sharded};

    GgufUploadPlan plan;
    plan.top = {
        "hyper_connection_mixer.hc_norm.weight",
        "hyper_connection_mixer.input_mix_weight_down.weight",
        "hyper_connection_mixer.input_mix_weight_up.weight",
        "lm_head.weight"};

    // ---- Top tensors ----
    {
        const std::string head_src = set.find("output.weight").has_value() ? "output.weight" : "token_embd.weight";
        check_2d_shape(*require_tensor(set, head_src).info, hidden, vocab);
        plan.tensors.push_back(make_head_kn_spec(ctx, "lm_head.weight", head_src, hidden, vocab, options.head_dtype));

        check_norm_shape(*require_tensor(set, "output_hc_norm.weight").info, K_hc, hidden, hc_count);
        plan.tensors.push_back(make_norm_spec(
            ctx, "hyper_connection_mixer.hc_norm.weight", -1, "output_hc_norm.weight", K_hc, hidden, hc_count, true));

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
                hc_lowrank));
        }

        check_2d_shape(*require_tensor(set, "output_hc_up.weight").info, hc_lowrank, K_hc);
        const ttnn::DataType out_up_dt = resolve_gr_dtype(options, "hyper_connection_mixer.input_mix_weight_up.weight");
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
                ctx, "hyper_connection_mixer.input_mix_weight_up.weight", -1, "output_hc_up.weight", hc_lowrank, K_hc));
        }
    }

    // ---- Per-layer trunk tensors (0 .. num_hidden_layers - 1; the Drafter's layer is qwen4_drafter_plan's) ----
    for (int L = 0; L < args.num_hidden_layers; ++L) {
        const bool linear = args.layer_types[static_cast<std::size_t>(L)] == "linear_attention";
        const bool engram_layer =
            engram && std::find(args.engram_layers.begin(), args.engram_layers.end(), L) != args.engram_layers.end();
        add_layer_specs(plan, ctx, set, args, dims, L, linear, engram_layer, options);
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
    drafter_opts.role = dense::MatrixRole::Drafter;
    const auto drafter_sharded =
        dram_sharded_table(ttnn::DataType::BFLOAT16, drafter_opts.gr_fused, /*qsa_fused=*/false);
    const PlanContext ctx{
        .set = &source, .options = &drafter_opts, .role = dense::MatrixRole::Drafter, .table = drafter_sharded};
    add_layer_specs(plan, ctx, source, args, dims, drafter_layer, /*linear=*/false, /*engram=*/false, drafter_opts);

    const std::string nextn = "blk." + std::to_string(drafter_layer) + ".nextn.";
    const std::string eh_proj = nextn + "eh_proj.weight";
    check_2d_shape(*require_tensor(source, eh_proj).info, 2U * hidden, hidden);
    plan.tensors.push_back(
        make_input_cols_kn_spec(ctx, "mtp.fc_embedding.weight", eh_proj, 2U * hidden, 0U, hidden, hidden));
    plan.tensors.push_back(
        make_input_cols_kn_spec(ctx, "mtp.fc_hidden.weight", eh_proj, 2U * hidden, hidden, hidden, hidden));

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
            hc_lowrank));
    }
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
            K_hc));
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
