// SPDX-License-Identifier: Apache-2.0

// Device test on ttb1 for on-the-fly dense::Weights and dense::upload_sharded from a synthetic GgufSet.
// Verifies interleaved (bf16 & fp32), DRAM-sharded padded, and DRAM-sharded multi-chunk uploads bitwise on readback.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/bfloat8.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt_stl/span.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/support/bfp8_fixture.hpp"
#include "dense/tilize.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "host/cpu_features.hpp"
#include "q8_reference.hpp"
#include "support/gguf_writer.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

namespace {

namespace fs = std::filesystem;
namespace ds = ttiom::dense::ds;
using ttiom::FileRange;
using ttiom::GgufSet;
using ttiom::ShardTensor;
using ttiom::dense::GgufTensorSpec;
using ttiom::dense::GgufUploadPlan;
using ttiom::dense::Weights;
using ttiom::gguf::Type;
using ttiom::test::GgufWriter;
using ttiom::test::dense::device;
using ttiom::test::dense::make_asymmetric_rows;
using ttiom::test::dense::make_quant_payload;

fs::path temp_dir() {
    if (const char* d = std::getenv("TTIOM_TEST_TMP_DIR"); d != nullptr && *d != '\0') {
        return fs::path(d);
    }
    return fs::temp_directory_path();
}

struct ScopedFile {
    fs::path path;
    ~ScopedFile() { fs::remove(path); }
};

std::uint16_t f32_to_bf16(float v) { return ttiom::dense::float_to_bf16_finite(v); }

std::vector<std::byte> pack_bf16(const std::vector<float>& vals) {
    std::vector<std::byte> out(vals.size() * 2U);
    for (std::size_t i = 0; i < vals.size(); ++i) {
        const std::uint16_t h = f32_to_bf16(vals[i]);
        std::memcpy(out.data() + (i * 2U), &h, 2U);
    }
    return out;
}

std::vector<std::byte> pack_f32(const std::vector<float>& vals) {
    std::vector<std::byte> out(vals.size() * 4U);
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

std::vector<float> make_values(std::size_t n, float scale) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(static_cast<int>((i * 17U) % 127U) - 63) * scale;
    }
    return v;
}

GgufTensorSpec make_kn_spec(
    std::string internal_name, int layer, std::string gguf_name, std::uint32_t K, std::uint32_t N) {
    return GgufTensorSpec{
        .internal_name = std::move(internal_name),
        .layer = layer,
        .rows = K,
        .cols = N,
        .dtype = ttnn::DataType::BFLOAT16,
        .produce_pages =
            [gguf_name = std::move(gguf_name), K, N](
                const GgufSet& set, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                const auto st = set.find(gguf_name);
                REQUIRE(st.has_value());
                const std::uint32_t valid_n = first_col < N ? std::min(N - first_col, padded_cols) : 0U;
                const std::size_t row_bytes = std::size_t{K} * 2U;
                ttiom::io::AlignedBuffer io_buf;
                const std::span<const std::byte> raw = set.read(
                    FileRange{
                        .file = st->shard,
                        .offset = st->info->offset + (std::uint64_t{first_col} * row_bytes),
                        .size = std::uint64_t{valid_n} * row_bytes},
                    io_buf);
                std::vector<std::byte> bf16;
                ttiom::dense::dequantize_rows_to_bf16(st->info->type, raw, valid_n, K, bf16);
                ttiom::dense::tilize_kn_bf16(bf16, K, valid_n, padded_cols, out);
            }};
}

GgufTensorSpec make_bfp8_kn_spec(
    std::string internal_name, int layer, std::string gguf_name, std::uint32_t K, std::uint32_t N) {
    return GgufTensorSpec{
        .internal_name = std::move(internal_name),
        .layer = layer,
        .rows = K,
        .cols = N,
        .dtype = ttnn::DataType::BFLOAT8_B,
        .produce_pages =
            [gguf_name = std::move(gguf_name), K, N](
                const GgufSet& set, std::uint32_t first_col, std::uint32_t padded_cols, std::vector<std::byte>& out) {
                if (first_col >= N) {
                    const std::vector<float> empty;
                    ttiom::dense::tilize_kn_f32_to_bfp8(empty, K, 0U, padded_cols, out);
                    return;
                }
                const auto st = set.find(gguf_name);
                REQUIRE(st.has_value());
                const std::uint32_t valid_n = std::min(N - first_col, padded_cols);
                const auto tr = ttiom::gguf::traits(st->info->type);
                const std::size_t row_bytes = (std::size_t{K} / tr.block_elems) * tr.block_bytes;
                ttiom::io::AlignedBuffer io_buf;
                const std::span<const std::byte> raw = set.read(
                    FileRange{
                        .file = st->shard,
                        .offset = st->info->offset + (std::uint64_t{first_col} * row_bytes),
                        .size = std::uint64_t{valid_n} * row_bytes},
                    io_buf);
                std::vector<float> rows;
                ttiom::dense::dequantize_rows_to_f32(st->info->type, raw, valid_n, K, rows);
                ttiom::dense::tilize_kn_f32_to_bfp8(rows, K, valid_n, padded_cols, out);
            }};
}

// Independent tt-metal oracle: pack concrete [K, padded_n] values (explicitly transposed and zero-padded by the
// oracle's face-order tile layout) with pack_as_bfp8_tiles<float>. Needs the device context open.
std::vector<std::byte> ttmetal_bfp8_pages(
    std::span<const float> rows, std::uint32_t K, std::uint32_t valid_n, std::uint32_t padded_n) {
    const std::uint32_t rt = (K + 31U) / 32U;
    const std::uint32_t ct = (padded_n + 31U) / 32U;
    std::vector<std::byte> out(std::size_t{rt} * ct * ttiom::dense::kBfp8TileBytes);
    std::vector<float> tile(std::size_t{32U} * 32U);
    for (std::uint32_t tr = 0; tr < rt; ++tr) {
        for (std::uint32_t tc = 0; tc < ct; ++tc) {
            std::fill(tile.begin(), tile.end(), 0.0f);
            for (std::uint32_t f = 0; f < 4U; ++f) {
                const std::uint32_t fy = f / 2U;
                const std::uint32_t fx = f % 2U;
                for (std::uint32_t fr = 0; fr < 16U; ++fr) {
                    const std::uint32_t k = (tr * 32U) + (fy * 16U) + fr;
                    for (std::uint32_t fc = 0; fc < 16U; ++fc) {
                        const std::uint32_t n = (tc * 32U) + (fx * 16U) + fc;
                        if (k < K && n < valid_n) {
                            tile[(256U * f) + (16U * fr) + fc] = rows[std::size_t{n} * K + k];
                        }
                    }
                }
            }
            const std::vector<std::uint32_t> packed =
                pack_as_bfp8_tiles<float>(ttsl::make_const_span(tile), /*row_major_input=*/false, false);
            REQUIRE(packed.size() == ttiom::dense::kBfp8TileBytes / 4U);
            std::memcpy(
                out.data() + ((std::size_t{tr} * ct + tc) * ttiom::dense::kBfp8TileBytes),
                packed.data(),
                ttiom::dense::kBfp8TileBytes);
        }
    }
    return out;
}

std::uint16_t rd_u16(const std::byte* p) {
    return static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[0])) |
           static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[1]) << 8U);
}

void wr_u16(std::byte* p, std::uint16_t v) {
    p[0] = static_cast<std::byte>(v & 0xFFU);
    p[1] = static_cast<std::byte>((v >> 8U) & 0xFFU);
}

// Distinguishable binary16 scales (including subnormals) and signed codes in every 34-byte Q8_0 block.
std::vector<std::byte> make_q8_raw_blocks(
    std::uint32_t N, std::uint32_t K, std::uint32_t seed, bool with_min_odd = false) {
    REQUIRE(K % 32U == 0U);
    const std::uint32_t kt = K / 32U;
    std::vector<std::byte> out(std::size_t{N} * kt * 34U, std::byte{0});
    for (std::uint32_t n = 0; n < N; ++n) {
        for (std::uint32_t b = 0; b < kt; ++b) {
            const std::size_t idx = std::size_t{n} * kt + b;
            std::byte* block = out.data() + idx * 34U;
            std::uint16_t d_bits;
            if (idx % 97U == 13U) {
                d_bits = static_cast<std::uint16_t>(0x0001U + ((idx + seed) % 5U));  // fp16 subnormal, non-zero
            } else {
                d_bits = static_cast<std::uint16_t>(0x3800U + ((idx * 73U + seed * 11U) % 0x300U));
            }
            wr_u16(block, d_bits);
            for (std::uint32_t i = 0; i < 32; ++i) {
                int q = static_cast<int>((idx * 17U + i * 13U + seed * 7U) % 255U) - 127;
                if (with_min_odd && n == 0U && b == 0U && i == 0U) {
                    q = -128;
                } else if (with_min_odd && n == 1U && b == 0U && i == 0U) {
                    q = 1;
                }
                block[2U + i] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
            }
        }
    }
    return out;
}

void add_min_qwen4_gguf_header(GgufWriter& w, std::uint32_t K) {
    w.set_alignment(4096);
    w.add_string("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", 1);
    w.add_u32("qwen4exp.expert_count", 1);
    w.add_u32("qwen4exp.embedding_length", K);
    w.add_u32("qwen4exp.expert_feed_forward_length", K);
    w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {K, K, 1});
    w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {K, K, 1});
    w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {K, K, 1});
}

std::vector<std::byte> read_q8_rows_from_set(
    const GgufSet& set,
    std::string_view name,
    std::uint32_t K,
    std::uint32_t first_col,
    std::uint32_t valid_n,
    std::uint32_t padded_cols) {
    const auto st = set.find(name);
    REQUIRE(st.has_value());
    REQUIRE(st->info->type == Type::Q8_0);
    const std::size_t row_bytes = std::size_t{K / 32U} * 34U;
    std::vector<std::byte> out(std::size_t{padded_cols} * row_bytes, std::byte{0});
    if (valid_n == 0U) {
        return out;
    }
    ttiom::io::AlignedBuffer io_buf;
    const std::span<const std::byte> raw = set.read(
        FileRange{
            .file = st->shard,
            .offset = st->info->offset + (std::uint64_t{first_col} * row_bytes),
            .size = std::uint64_t{valid_n} * row_bytes},
        io_buf);
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

std::vector<std::byte> raw_tensor_bytes(const ttnn::Tensor& t) {
    std::vector<std::byte> bytes(t.tensor_spec().compute_packed_buffer_size_bytes());
    ttnn::copy_to_host(t.device()->mesh_command_queue(0), t, bytes.data());
    return bytes;
}

// Independent raw-page decoder of the documented OP-Q8-CODE-MATMUL layout (not Q8CodeReader/packers).
std::uint64_t independent_packed_tile_index(
    std::uint32_t k_tile,
    std::uint32_t n_tile,
    std::uint32_t kt,
    std::uint32_t nt,
    std::uint32_t banks,
    bool k_sharded) {
    if (k_sharded) {
        return std::uint64_t{n_tile} * kt + k_tile;
    }
    const std::uint32_t base = nt / banks;
    const std::uint32_t rem = nt % banks;
    const std::uint32_t threshold = rem * (base + 1U);
    std::uint32_t bank = 0;
    std::uint32_t local_n = 0;
    if (n_tile < threshold) {
        bank = n_tile / (base + 1U);
        local_n = n_tile % (base + 1U);
    } else {
        const std::uint32_t off = n_tile - threshold;
        bank = rem + off / base;
        local_n = off % base;
    }
    return std::uint64_t{local_n} * banks * kt + std::uint64_t{bank} * kt + k_tile;
}

struct PageDecodeResult {
    std::size_t mismatches = 0;
    std::uint32_t first_n = 0;
    std::uint32_t first_k = 0;
    std::uint16_t got_scale = 0;
    std::uint16_t want_scale = 0;
    int got_code = 0;
    int want_code = 0;
};

PageDecodeResult check_q8_pages_independent(
    std::span<const std::byte> code,
    std::span<const std::byte> scale,
    std::uint32_t K,
    std::uint32_t chunk_cols,
    std::uint32_t banks,
    bool k_sharded,
    std::span<const std::byte> raw_full,
    std::uint32_t N_full,
    std::uint32_t first_col) {
    PageDecodeResult result;
    const std::uint32_t kt = K / 32U;
    const std::uint32_t nt = chunk_cols / 32U;
    REQUIRE(chunk_cols % 32U == 0U);
    const std::uint32_t padded_nt_per_bank = k_sharded ? nt : ((nt + banks - 1U) / banks);
    const std::uint32_t padded_nt = k_sharded ? nt : banks * padded_nt_per_bank;
    const std::uint64_t tiles = std::uint64_t{kt} * padded_nt;
    if (code.size() != tiles * 1088U || scale.size() != tiles * 64U) {
        result.mismatches = 1;
        return result;
    }
    std::vector<bool> valid_tile(tiles, false);
    for (std::uint32_t kt_i = 0; kt_i < kt; ++kt_i) {
        for (std::uint32_t nt_i = 0; nt_i < nt; ++nt_i) {
            const std::uint64_t tile_idx = independent_packed_tile_index(kt_i, nt_i, kt, nt, banks, k_sharded);
            valid_tile[tile_idx] = true;
            const std::byte* tile = code.data() + tile_idx * 1088U;
            const std::byte* strip = scale.data() + tile_idx * 64U;
            for (std::uint32_t j = 0; j < 32U; ++j) {
                const std::uint32_t n_local = nt_i * 32U + j;
                const std::uint32_t n_global = first_col + n_local;
                const std::uint16_t got_scale = rd_u16(strip + j * 2U);
                for (std::uint32_t i = 0; i < 32U; ++i) {
                    const std::uint32_t k_glob = kt_i * 32U + i;
                    const std::uint32_t f = 2U * (i / 16U) + (j / 16U);
                    const std::uint32_t fr = i % 16U;
                    const std::uint32_t fc = j % 16U;
                    const std::uint8_t exp = std::to_integer<std::uint8_t>(tile[16U * f + fr]);
                    const std::uint8_t byte = std::to_integer<std::uint8_t>(tile[64U + 256U * f + 16U * fr + fc]);
                    const int mag = byte & 0x7F;
                    int got_code = 0;
                    if (exp == 133U) {
                        got_code = mag;
                    } else if (exp == 134U) {
                        got_code = mag * 2;
                    }
                    if ((byte & 0x80U) != 0U) {
                        got_code = -got_code;
                    }
                    std::uint16_t want_scale = 0;
                    int want_code = 0;
                    if (n_global < N_full) {
                        const std::size_t block_idx = std::size_t{n_global} * kt + kt_i;
                        const std::byte* block = raw_full.data() + block_idx * 34U;
                        want_scale = rd_u16(block);
                        want_code = static_cast<int>(std::bit_cast<std::int8_t>(block[2U + i]));
                    }
                    if (got_scale != want_scale || got_code != want_code) {
                        if (result.mismatches == 0U) {
                            result.first_n = n_global;
                            result.first_k = k_glob;
                            result.got_scale = got_scale;
                            result.want_scale = want_scale;
                            result.got_code = got_code;
                            result.want_code = want_code;
                        }
                        ++result.mismatches;
                    }
                }
            }
        }
    }
    for (std::uint64_t tile_idx = 0; tile_idx < tiles; ++tile_idx) {
        if (valid_tile[tile_idx]) {
            continue;
        }
        const std::byte* tile = code.data() + tile_idx * 1088U;
        const std::byte* strip = scale.data() + tile_idx * 64U;
        for (std::size_t b = 0; b < 1088U; ++b) {
            if (tile[b] != std::byte{0}) {
                ++result.mismatches;
                break;
            }
        }
        for (std::size_t b = 0; b < 64U; ++b) {
            if (strip[b] != std::byte{0}) {
                ++result.mismatches;
                break;
            }
        }
    }
    return result;
}

tt::tt_metal::TensorSpec make_q8_code_device_spec(std::uint32_t K, std::uint32_t chunk_n, ttnn::MeshDevice& dev) {
    const ttiom::ops::DenseStreamDeviceInfo info = ttiom::ops::dense_stream_device_info(dev);
    const ttiom::ops::Q8CodeMatmulPlan plan = ttiom::ops::plan_q8_code_matmul(K, chunk_n, info);
    const ttiom::ops::Q8CodeGeometry& geom = plan.geometry;
    const tt::tt_metal::MemoryConfig mc = ttiom::ops::q8_code_weight_memory_config(plan, dev);
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({1, 1, geom.nt_per_bank * 32U, geom.banks * K}),
        tt::tt_metal::TensorLayout(ttnn::DataType::BFLOAT8_B, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mc));
}

tt::tt_metal::TensorSpec make_q8_scale_device_spec(std::uint32_t K, std::uint32_t chunk_n, ttnn::MeshDevice& dev) {
    const ttiom::ops::DenseStreamDeviceInfo info = ttiom::ops::dense_stream_device_info(dev);
    const ttiom::ops::Q8CodeMatmulPlan plan = ttiom::ops::plan_q8_code_matmul(K, chunk_n, info);
    const ttiom::ops::Q8CodeGeometry& geom = plan.geometry;
    const tt::tt_metal::MemoryConfig mc = ttiom::ops::q8_code_scale_memory_config(plan, dev);
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({1, 1, geom.nt_per_bank, geom.banks * geom.kt * 32U}),
        tt::tt_metal::TensorLayout(ttnn::DataType::UINT16, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), mc));
}

}  // namespace

TEST_CASE("dense::Weights and upload_sharded(GgufSet): interleaved bf16/fp32, padded sharded, and multi-chunk") {
    constexpr std::uint32_t kK = 256;
    constexpr std::uint32_t kInterN = 64;
    constexpr std::uint32_t kPadN = 384;    // pads to 512 on 8 banks (1 reader)
    constexpr std::uint32_t kChunkN = 960;  // 2 chunks of 512 on 8 banks (2 readers)
    constexpr std::uint32_t kFp32R = 32;
    constexpr std::uint32_t kFp32C = 64;

    const std::vector<float> inter_vals = make_values(std::size_t{kInterN} * kK, 0.125f);
    const std::vector<float> pad_vals = make_values(std::size_t{kPadN} * kK, 0.0625f);
    const std::vector<float> chunk_vals = make_values(std::size_t{kChunkN} * kK, 0.03125f);
    const std::vector<float> fp32_vals = make_values(std::size_t{kFp32R} * kFp32C, 0.01f);

    const ScopedFile file{temp_dir() / "test_dense_gguf_upload.gguf"};
    {
        GgufWriter w;
        w.set_alignment(4096);
        w.add_string("general.architecture", "qwen4exp");
        w.add_u32("qwen4exp.block_count", 1);
        w.add_u32("qwen4exp.expert_count", 1);
        w.add_u32("qwen4exp.embedding_length", kK);
        w.add_u32("qwen4exp.expert_feed_forward_length", kK);
        w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {kK, kK, 1});
        w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {kK, kK, 1});
        w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {kK, kK, 1});
        w.add_tensor("blk.0.inter.weight", Type::BF16, {kK, kInterN}, pack_bf16(inter_vals));
        w.add_tensor("blk.0.padded.weight", Type::BF16, {kK, kPadN}, pack_bf16(pad_vals));
        w.add_tensor("blk.0.fp32.weight", Type::F32, {kFp32C, kFp32R}, pack_f32(fp32_vals));
        w.add_tensor("output.weight", Type::BF16, {kK, kChunkN}, pack_bf16(chunk_vals));
        w.write(file.path);
    }

    const GgufSet set(file.path);
    GgufUploadPlan plan;
    plan.top = {"lm_head.weight"};
    plan.tensors.push_back(make_kn_spec("layers.0.inter.weight", 0, "blk.0.inter.weight", kK, kInterN));
    plan.tensors.push_back(make_kn_spec("layers.0.padded.weight", 0, "blk.0.padded.weight", kK, kPadN));
    plan.tensors.push_back(GgufTensorSpec{
        .internal_name = "layers.0.fp32.weight",
        .layer = 0,
        .rows = kFp32R,
        .cols = kFp32C,
        .dtype = ttnn::DataType::FLOAT32,
        .produce_pages = [](const GgufSet& s, std::uint32_t, std::uint32_t, std::vector<std::byte>& out) {
            const auto st = s.find("blk.0.fp32.weight");
            REQUIRE(st.has_value());
            ttiom::io::AlignedBuffer io_buf;
            const auto raw =
                s.read(FileRange{.file = st->shard, .offset = st->info->offset, .size = st->info->size}, io_buf);
            ttiom::dense::tilize_nk_f32(raw, kFp32R, kFp32C, out);
        }});
    const GgufTensorSpec head_spec = make_kn_spec("lm_head.weight", -1, "output.weight", kK, kChunkN);
    plan.tensors.push_back(head_spec);

    const std::array table{
        ds::Entry{.name = "padded.weight", .readers = 1, .chunks = 1, .out = ttnn::DataType::FLOAT32, .pads = true},
        ds::Entry{.name = "lm_head.weight", .readers = 2, .chunks = 2, .out = ttnn::DataType::FLOAT32, .pads = true},
    };

    ttnn::MeshDevice& dev = device();
    const Weights weights(dev, set, table, plan, std::optional<std::vector<int>>{{0}}, /*top=*/true);
    CHECK(weights.has_layer(0));
    CHECK(weights.has_top());
    CHECK(weights.size() == 4U);

    // 1. Interleaved bf16 [K, kInterN] bitwise match.
    {
        const ttnn::Tensor& t = weights.at(0, "inter.weight");
        CHECK(t.dtype() == ttnn::DataType::BFLOAT16);
        const std::vector<bfloat16> got = t.to_vector<bfloat16>();
        REQUIRE(got.size() == std::size_t{kK} * kInterN);
        for (std::uint32_t r = 0; r < kK; ++r) {
            for (std::uint32_t c = 0; c < kInterN; ++c) {
                const std::uint16_t want = f32_to_bf16(inter_vals[(std::size_t{c} * kK) + r]);
                CHECK(std::bit_cast<std::uint16_t>(got[(std::size_t{r} * kInterN) + c]) == want);
            }
        }
    }

    // 2. Interleaved fp32 [kFp32R, kFp32C] bitwise match.
    {
        const ttnn::Tensor& t = weights.at(0, "fp32.weight");
        CHECK(t.dtype() == ttnn::DataType::FLOAT32);
        const std::vector<float> got = t.to_vector<float>();
        REQUIRE(got.size() == fp32_vals.size());
        for (std::size_t i = 0; i < got.size(); ++i) {
            CHECK(std::bit_cast<std::uint32_t>(got[i]) == std::bit_cast<std::uint32_t>(fp32_vals[i]));
        }
    }

    // 3. DRAM-sharded padded [K, 384] -> [K, padded_cols] bitwise match (valid + zero-padded tail).
    {
        const ttnn::Tensor& t = weights.at(0, "padded.weight");
        CHECK(t.dtype() == ttnn::DataType::BFLOAT16);
        const std::uint32_t padded_cols = t.logical_shape()[-1];
        CHECK(padded_cols >= kPadN);
        const std::vector<bfloat16> got = t.to_vector<bfloat16>();
        REQUIRE(got.size() == std::size_t{kK} * padded_cols);
        for (std::uint32_t r = 0; r < kK; ++r) {
            for (std::uint32_t c = 0; c < padded_cols; ++c) {
                const std::uint16_t want =
                    c < kPadN ? f32_to_bf16(pad_vals[(std::size_t{c} * kK) + r]) : std::uint16_t{0};
                CHECK(std::bit_cast<std::uint16_t>(got[(std::size_t{r} * padded_cols) + c]) == want);
            }
        }
    }

    // 4. DRAM-sharded multi-chunk lm_head.weight via both Weights::top_chunks and dense::upload_sharded.
    const std::vector<ttnn::Tensor> direct_chunks = ttiom::dense::upload_sharded(dev, set, table, head_spec);
    const std::span<const ttnn::Tensor> w_chunks = weights.top_chunks("lm_head.weight");
    REQUIRE(w_chunks.size() == 2U);
    REQUIRE(direct_chunks.size() == 2U);
    for (std::size_t ci = 0; ci < 2U; ++ci) {
        const std::uint32_t chunk_cols = w_chunks[ci].logical_shape()[-1];
        const std::vector<bfloat16> got_w = w_chunks[ci].to_vector<bfloat16>();
        const std::vector<bfloat16> got_d = direct_chunks[ci].to_vector<bfloat16>();
        REQUIRE(got_w.size() == std::size_t{kK} * chunk_cols);
        REQUIRE(got_d.size() == got_w.size());
        for (std::uint32_t r = 0; r < kK; ++r) {
            for (std::uint32_t c = 0; c < chunk_cols; ++c) {
                const std::uint32_t global_c = (static_cast<std::uint32_t>(ci) * chunk_cols) + c;
                const std::uint16_t want =
                    global_c < kChunkN ? f32_to_bf16(chunk_vals[(std::size_t{global_c} * kK) + r]) : std::uint16_t{0};
                const std::size_t idx = (std::size_t{r} * chunk_cols) + c;
                CHECK(std::bit_cast<std::uint16_t>(got_w[idx]) == want);
                CHECK(std::bit_cast<std::uint16_t>(got_d[idx]) == want);
            }
        }
    }

    // 5. Loaded plan metadata: manually built specs are resolved from table/device facts, and match the uploads.
    REQUIRE(weights.plans().size() == 4U);
    const auto& inter_plan = weights.plan("layers.0.inter.weight");
    CHECK(inter_plan.logical == ttiom::dense::LogicalFormat::Bf16);
    CHECK(inter_plan.storage == ttnn::DataType::BFLOAT16);
    CHECK(inter_plan.layout.kind == ttiom::dense::LayoutKind::Interleaved);
    CHECK(inter_plan.layout.padded_cols == kInterN);
    CHECK(inter_plan.padded_bytes == std::size_t{kK} * kInterN * 2U);

    const auto& padded_plan = weights.plan("layers.0.padded.weight");
    CHECK(padded_plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
    CHECK(padded_plan.layout.readers == 1U);
    CHECK(padded_plan.layout.chunks == 1U);
    CHECK(padded_plan.layout.chunk_tiles == 16U);
    CHECK(padded_plan.layout.padded_cols == 512U);
    CHECK(padded_plan.padded_bytes == std::size_t{8U} * 16U * 2048U);

    const auto& fp32_plan = weights.plan("layers.0.fp32.weight");
    CHECK(fp32_plan.logical == ttiom::dense::LogicalFormat::Fp32);
    CHECK(fp32_plan.storage == ttnn::DataType::FLOAT32);
    CHECK(fp32_plan.fidelity == ttiom::dense::Fidelity::HiFi4);
    CHECK(fp32_plan.padded_bytes == 2U * 4096U);

    const auto& head_plan = weights.plan("lm_head.weight");
    CHECK(head_plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
    CHECK(head_plan.layout.readers == 2U);
    CHECK(head_plan.layout.chunks == 2U);
    CHECK(head_plan.layout.chunk_tiles == 16U);
    CHECK(head_plan.layout.padded_cols == 1024U);
    CHECK(head_plan.padded_bytes == std::size_t{8U} * 2U * 16U * 2048U);
    CHECK_THROWS_AS(weights.plan("lm_head.missing"), std::out_of_range);
}

TEST_CASE("dense::Weights and upload_sharded: plan/spec mismatches fail before page production") {
    constexpr std::uint32_t kK = 256;
    constexpr std::uint32_t kChunkN = 960;
    const ScopedFile file{temp_dir() / "test_dense_gguf_plan_mismatch.gguf"};
    {
        GgufWriter w;
        w.set_alignment(4096);
        w.add_string("general.architecture", "qwen4exp");
        w.add_u32("qwen4exp.block_count", 1);
        w.add_u32("qwen4exp.expert_count", 1);
        w.add_u32("qwen4exp.embedding_length", kK);
        w.add_u32("qwen4exp.expert_feed_forward_length", kK);
        w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {kK, kK, 1});
        w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {kK, kK, 1});
        w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {kK, kK, 1});
        w.add_tensor(
            "output.weight", Type::BF16, {kK, kChunkN}, pack_bf16(make_values(std::size_t{kK} * kChunkN, 0.5f)));
        w.write(file.path);
    }
    const GgufSet set(file.path);
    const std::array table{
        ds::Entry{.name = "lm_head.weight", .readers = 2, .chunks = 2, .out = ttnn::DataType::FLOAT32, .pads = true},
    };
    GgufTensorSpec head_spec = make_kn_spec("lm_head.weight", -1, "output.weight", kK, kChunkN);
    ttnn::MeshDevice& dev = device();

    const ds::Device facts = ds::device_facts(dev);
    ttiom::dense::MatrixRequest req;
    req.internal_name = "lm_head.weight";
    req.rows = kK;
    req.cols = kChunkN;
    req.stage_dtype = ttnn::DataType::BFLOAT16;
    req.layout = ttiom::dense::LayoutKind::WidthSharded;
    const auto wrong_plan = ttiom::dense::resolve_matrix_plan(
        req,
        ttiom::dense::DensePolicy{},
        ttiom::dense::MatrixConstraints{
            .dram_banks = facts.banks,
            .dram_cores = facts.cores,
            .readers = 1,
            .chunks = 1,
            .out = ttnn::DataType::FLOAT32,
            .pads = true});

    bool produced = false;
    GgufTensorSpec bad = head_spec;
    bad.produce_pages = [&](const GgufSet&, std::uint32_t, std::uint32_t, std::vector<std::byte>&) { produced = true; };
    bad.plan = wrong_plan;
    GgufUploadPlan bad_plan;
    bad_plan.top = {"lm_head.weight"};
    bad_plan.tensors.push_back(bad);
    CHECK_THROWS_WITH_AS(
        (Weights(dev, set, table, bad_plan, std::optional<std::vector<int>>{}, /*top=*/true)),
        doctest::Contains("chunk count disagrees"),
        std::invalid_argument);
    CHECK_FALSE(produced);
    CHECK_THROWS_WITH_AS(
        (void)ttiom::dense::upload_sharded(dev, set, table, bad),
        doctest::Contains("chunk count disagrees"),
        std::invalid_argument);

    // A custom device spec without a resolved plan is rejected before it is built.
    bool built = false;
    GgufTensorSpec custom = head_spec;
    custom.plan = {};
    custom.device_spec = [&](ttnn::MeshDevice&) {
        built = true;
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({kK, 512}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    };
    GgufUploadPlan custom_plan;
    custom_plan.top = {"lm_head.weight"};
    custom_plan.tensors.push_back(custom);
    CHECK_THROWS_WITH_AS(
        (Weights(dev, set, table, custom_plan, std::optional<std::vector<int>>{}, /*top=*/true)),
        doctest::Contains("no resolved plan"),
        std::invalid_argument);
    CHECK_FALSE(built);
}

TEST_CASE("dense::Weights Q8 upload: single BankOrder pages, independent decode, matmul and trace replay") {
    constexpr std::uint32_t K = 256;
    constexpr std::uint32_t N = 128;
    ttnn::MeshDevice& dev = device();
    const ds::Device facts = ds::device_facts(dev);
    const std::uint32_t banks = facts.banks;
    const std::vector<std::byte> raw = make_q8_raw_blocks(N, K, 31U);

    const ScopedFile file{temp_dir() / "test_dense_q8_single.gguf"};
    {
        GgufWriter w;
        add_min_qwen4_gguf_header(w, K);
        w.add_tensor("blk.0.q8.weight", Type::Q8_0, {K, N}, raw);
        w.write(file.path);
    }
    const GgufSet set(file.path);

    const ttiom::dense::MatrixRequest req{
        .internal_name = "layers.0.q8.weight",
        .family = "gdn_z",
        .sources = {ttiom::dense::MatrixSource{.type = Type::Q8_0, .dims = {K, N}}},
        .rows = K,
        .cols = N,
        .layout = ttiom::dense::LayoutKind::Interleaved};
    const ttiom::dense::MatrixConstraints constraints{.dram_banks = banks, .dram_cores = facts.cores};
    const ttiom::dense::MatrixPlan q8_plan = ttiom::dense::resolve_matrix_plan(
        req, ttiom::dense::parse_dense_policy(false, false, false, true, "", ""), constraints);
    ttiom::dense::validate_matrix_plan(q8_plan);
    const ttiom::dense::MatrixPlan legacy_plan =
        ttiom::dense::resolve_matrix_plan(req, ttiom::dense::DensePolicy{}, constraints);
    ttiom::dense::validate_matrix_plan(legacy_plan);

    GgufTensorSpec spec;
    spec.internal_name = req.internal_name;
    spec.layer = 0;
    spec.rows = K;
    spec.cols = N;
    spec.dtype = ttnn::DataType::BFLOAT8_B;
    spec.plan = q8_plan;
    ttiom::dense::Q8PageSpec q8;
    q8.produce = [banks, K, N](
                     const GgufSet& s,
                     std::uint32_t first_col,
                     std::uint32_t padded_cols,
                     std::vector<std::byte>& code,
                     std::vector<std::byte>& scale) -> std::optional<ttiom::ops::Q8CodeError> {
        REQUIRE(first_col == 0U);
        REQUIRE(padded_cols == N);
        const std::vector<std::byte> rows = read_q8_rows_from_set(s, "blk.0.q8.weight", K, 0U, N, N);
        const ttiom::ops::Q8CodeGeometry geom = ttiom::ops::q8_code_geometry(K, N, banks);
        code.resize(geom.padded_code_bytes);
        scale.resize(geom.padded_scale_bytes);
        return ttiom::ops::pack_q8_0_bank_local(rows, K, N, banks, code, scale);
    };
    q8.code_device_spec = [K, N](ttnn::MeshDevice& d) { return make_q8_code_device_spec(K, N, d); };
    q8.scale_device_spec = [K, N](ttnn::MeshDevice& d) { return make_q8_scale_device_spec(K, N, d); };
    q8.fallback_dtype = ttnn::DataType::BFLOAT16;
    const std::size_t fb_bytes = legacy_plan.tile_bytes;
    q8.fallback_produce_pages = [fb_bytes](const GgufSet&, std::uint32_t, std::uint32_t, std::vector<std::byte>& out) {
        out.assign(fb_bytes, std::byte{0});
    };
    q8.fallback_plan = legacy_plan;
    q8.fallback_reason_prefix = "qwen4.dense_q8_codes";
    spec.q8 = std::move(q8);

    GgufUploadPlan upload_plan;
    upload_plan.tensors.push_back(spec);
    const std::array<ds::Entry, 0> no_table{};
    const Weights weights(dev, set, no_table, upload_plan, std::optional<std::vector<int>>{{0}}, /*top=*/false);
    REQUIRE(weights.has_layer(0));
    CHECK(weights.size() == 1U);
    const ttiom::dense::MatrixPlan& loaded = weights.plan("layers.0.q8.weight");
    CHECK(loaded.logical == ttiom::dense::LogicalFormat::Q8Code);
    CHECK(loaded.padded_bytes == q8_plan.padded_bytes);
    CHECK(loaded.useful_bytes * 8U == 9U * K * N);

    const std::vector<std::byte> code_raw = raw_tensor_bytes(weights.at(0, "q8.weight"));
    const std::vector<std::byte> scale_raw = raw_tensor_bytes(weights.scale_at(0, "q8.weight"));
    CHECK(code_raw.size() + scale_raw.size() == q8_plan.padded_bytes);
    const PageDecodeResult decoded =
        check_q8_pages_independent(code_raw, scale_raw, K, N, banks, /*k_sharded=*/false, raw, N, 0U);
    CAPTURE(decoded.mismatches);
    CAPTURE(decoded.first_n);
    CAPTURE(decoded.first_k);
    CAPTURE(decoded.got_scale);
    CAPTURE(decoded.want_scale);
    CAPTURE(decoded.got_code);
    CAPTURE(decoded.want_code);
    CHECK(decoded.mismatches == 0U);

    // q8_code_matmul consumes the Weights-owned tensors and agrees with the independent raw-block oracle.
    std::vector<float> x_vals(std::size_t{32U} * K);
    std::vector<float> x_bf16(std::size_t{32U} * K);
    for (std::size_t i = 0; i < x_vals.size(); ++i) {
        x_vals[i] = static_cast<float>(static_cast<int>((i * 29U) % 101U) - 50) / 64.0F;
        const std::uint16_t h = f32_to_bf16(x_vals[i]);
        const std::uint32_t u = static_cast<std::uint32_t>(h) << 16U;
        float r = 0.0F;
        std::memcpy(&r, &u, sizeof(r));
        x_bf16[i] = r;
    }
    const tt::tt_metal::TensorSpec x_fp32_spec(
        ttnn::Shape({1, 1, 32, K}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    ttnn::Tensor x = ttnn::Tensor::from_vector(x_vals, x_fp32_spec, &dev);
    x = ttnn::typecast(x, ttnn::DataType::BFLOAT16);
    ttnn::Tensor out =
        ttnn::zeros(ttnn::Shape({1, 1, 32, N}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
    ttiom::ops::Q8CodeMatmulConfig cfg;
    cfg.m_live = 32U;
    ttiom::ops::q8_code_matmul(x, weights.at(0, "q8.weight"), weights.scale_at(0, "q8.weight"), out, cfg);
    tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
    const std::vector<float> got = out.to_vector<float>();
    const auto ref = ttiom::test::q8::reference_matmul(raw, K, N, x_bf16, 32U);
    const auto bound = ttiom::test::q8::check_bound(got, ref, 32U, N);
    CAPTURE(bound.failures);
    CAPTURE(bound.max_ratio);
    CAPTURE(bound.max_abs);
    CHECK(bound.failures == 0U);
    CHECK(bound.max_ratio <= 1.0);

    // Trace capture/replay with the Weights-owned address lifetimes.
    ttnn::Tensor tr_out =
        ttnn::zeros(ttnn::Shape({1, 1, 32, N}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(dev));
    const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
    ttiom::ops::q8_code_matmul(x, weights.at(0, "q8.weight"), weights.scale_at(0, "q8.weight"), tr_out, cfg);
    ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
    ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
    tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
    const std::vector<float> tr_got = tr_out.to_vector<float>();
    ttnn::operations::trace::release_trace(&dev, tid);
    const auto tr_bound = ttiom::test::q8::check_bound(tr_got, ref, 32U, N);
    CAPTURE(tr_bound.failures);
    CAPTURE(tr_bound.max_ratio);
    CHECK(tr_bound.failures == 0U);
}

TEST_CASE("dense::Weights Q8 upload: chunked uneven head allocations and malformed scale partners") {
    constexpr std::uint32_t K = 256;
    constexpr std::uint32_t N = 950;  // 30 tiles over 2 chunks of 512 columns (uneven tail)
    ttnn::MeshDevice& dev = device();
    const ds::Device facts = ds::device_facts(dev);
    const std::uint32_t banks = facts.banks;
    const std::vector<std::byte> raw = make_q8_raw_blocks(N, K, 57U);

    const ScopedFile file{temp_dir() / "test_dense_q8_head.gguf"};
    {
        GgufWriter w;
        add_min_qwen4_gguf_header(w, K);
        w.add_tensor("output.weight", Type::Q8_0, {K, N}, raw);
        w.write(file.path);
    }
    const GgufSet set(file.path);
    const std::array table{
        ds::Entry{.name = "lm_head.weight", .readers = 1, .chunks = 2, .out = ttnn::DataType::FLOAT32, .pads = true},
    };
    const ttiom::dense::MatrixRequest req{
        .internal_name = "lm_head.weight",
        .family = "lm_head",
        .sources = {ttiom::dense::MatrixSource{.type = Type::Q8_0, .dims = {K, N}}},
        .rows = K,
        .cols = N,
        .layout = ttiom::dense::LayoutKind::WidthSharded};
    const ttiom::dense::MatrixConstraints constraints{
        .dram_banks = banks,
        .dram_cores = facts.cores,
        .readers = 1,
        .chunks = 2,
        .out = ttnn::DataType::FLOAT32,
        .pads = true};
    const ttiom::dense::MatrixPlan q8_plan = ttiom::dense::resolve_matrix_plan(
        req, ttiom::dense::parse_dense_policy(false, false, false, true, "", ""), constraints);
    ttiom::dense::validate_matrix_plan(q8_plan);
    REQUIRE(q8_plan.logical == ttiom::dense::LogicalFormat::Q8Code);
    REQUIRE(q8_plan.layout.kind == ttiom::dense::LayoutKind::BankOrder);
    REQUIRE(q8_plan.layout.chunks == 2U);
    REQUIRE(q8_plan.layout.chunk_tiles == 16U);
    const std::uint32_t chunk_cols = q8_plan.layout.chunk_tiles * 32U;
    const ttiom::dense::MatrixPlan legacy_plan =
        ttiom::dense::resolve_matrix_plan(req, ttiom::dense::DensePolicy{}, constraints);
    ttiom::dense::validate_matrix_plan(legacy_plan);
    REQUIRE(legacy_plan.layout.kind == ttiom::dense::LayoutKind::WidthSharded);

    GgufTensorSpec spec;
    spec.internal_name = "lm_head.weight";
    spec.layer = -1;
    spec.rows = K;
    spec.cols = N;
    spec.dtype = ttnn::DataType::BFLOAT8_B;
    spec.plan = q8_plan;
    ttiom::dense::Q8PageSpec q8;
    q8.produce = [banks, K, N, chunk_cols](
                     const GgufSet& s,
                     std::uint32_t first_col,
                     std::uint32_t padded_cols,
                     std::vector<std::byte>& code,
                     std::vector<std::byte>& scale) -> std::optional<ttiom::ops::Q8CodeError> {
        REQUIRE(padded_cols == chunk_cols);
        const std::uint32_t valid_n = first_col < N ? std::min(N - first_col, chunk_cols) : 0U;
        const std::vector<std::byte> rows =
            read_q8_rows_from_set(s, "output.weight", K, first_col, valid_n, chunk_cols);
        const ttiom::ops::Q8CodeGeometry geom = ttiom::ops::q8_code_geometry(K, chunk_cols, banks);
        code.resize(geom.padded_code_bytes);
        scale.resize(geom.padded_scale_bytes);
        return ttiom::ops::pack_q8_0_bank_local(rows, K, chunk_cols, banks, code, scale);
    };
    q8.code_device_spec = [K, chunk_cols](ttnn::MeshDevice& d) { return make_q8_code_device_spec(K, chunk_cols, d); };
    q8.scale_device_spec = [K, chunk_cols](ttnn::MeshDevice& d) { return make_q8_scale_device_spec(K, chunk_cols, d); };
    q8.fallback_dtype = ttnn::DataType::BFLOAT16;
    const std::size_t fb_chunk_bytes = std::size_t{K / 32U} * legacy_plan.layout.chunk_tiles * (32U * 32U) * 2U;
    q8.fallback_produce_pages = [fb_chunk_bytes](
                                    const GgufSet&, std::uint32_t, std::uint32_t, std::vector<std::byte>& out) {
        out.assign(fb_chunk_bytes, std::byte{0});
    };
    q8.fallback_plan = legacy_plan;
    q8.fallback_reason_prefix = "qwen4.dense_q8_codes";
    spec.q8 = std::move(q8);

    GgufUploadPlan upload_plan;
    upload_plan.top = {"lm_head.weight"};
    upload_plan.tensors.push_back(spec);
    const Weights weights(dev, set, table, upload_plan, std::optional<std::vector<int>>{}, /*top=*/true);
    REQUIRE(weights.has_top());
    CHECK(weights.size() == 1U);
    const std::span<const ttnn::Tensor> code_chunks = weights.top_chunks("lm_head.weight");
    const std::span<const ttnn::Tensor> scale_chunks = weights.top_scale_chunks("lm_head.weight");
    REQUIRE(code_chunks.size() == 2U);
    REQUIRE(scale_chunks.size() == 2U);
    std::size_t total_bytes = 0;
    std::vector<std::byte> chunk0_scale;
    for (std::uint32_t c = 0; c < 2U; ++c) {
        const std::vector<std::byte> code_raw = raw_tensor_bytes(code_chunks[c]);
        const std::vector<std::byte> scale_raw = raw_tensor_bytes(scale_chunks[c]);
        total_bytes += code_raw.size() + scale_raw.size();
        if (c == 0U) {
            chunk0_scale = scale_raw;
        } else {
            CHECK(scale_raw != chunk0_scale);
        }
        const PageDecodeResult decoded = check_q8_pages_independent(
            code_raw,
            scale_raw,
            K,
            chunk_cols,
            banks,
            /*k_sharded=*/false,
            raw,
            N,
            c * chunk_cols);
        CAPTURE(c);
        CAPTURE(decoded.mismatches);
        CAPTURE(decoded.first_n);
        CAPTURE(decoded.first_k);
        CAPTURE(decoded.got_scale);
        CAPTURE(decoded.want_scale);
        CHECK(decoded.mismatches == 0U);
    }
    CHECK(total_bytes == q8_plan.padded_bytes);

    // Non-32-aligned vocabulary fallback: a Q8 rejection uploads the stored padded legacy width-sharded plan (tile
    // aligning ds::plan's N) and preserves the legacy plan's existing fallback reason.
    {
        GgufTensorSpec fb_spec = spec;
        ttiom::dense::MatrixPlan stored = legacy_plan;
        stored.fallback_reason = "qwen4.dense_stream: bank-order consumer unavailable";
        fb_spec.q8->fallback_plan = stored;
        fb_spec.q8->produce =
            [](const GgufSet&, std::uint32_t, std::uint32_t, std::vector<std::byte>&, std::vector<std::byte>&)
            -> std::optional<ttiom::ops::Q8CodeError> { return ttiom::ops::Q8CodeError::NonRepresentableGroup; };
        GgufUploadPlan fb_plan;
        fb_plan.top = {"lm_head.weight"};
        fb_plan.tensors.push_back(fb_spec);
        const Weights fb_weights(dev, set, table, fb_plan, std::optional<std::vector<int>>{}, /*top=*/true);
        const ttiom::dense::MatrixPlan& loaded = fb_weights.plan("lm_head.weight");
        CHECK(loaded.logical == ttiom::dense::LogicalFormat::Bf16);
        CHECK(loaded.layout.kind == ttiom::dense::LayoutKind::WidthSharded);
        CHECK(loaded.layout.chunk_tiles == legacy_plan.layout.chunk_tiles);
        CHECK(
            loaded.fallback_reason ==
            "qwen4.dense_stream: bank-order consumer unavailable; qwen4.dense_q8_codes: non-representable group (-128 "
            "with odd neighbour)");
        const std::span<const ttnn::Tensor> fb_chunks = fb_weights.top_chunks("lm_head.weight");
        REQUIRE(fb_chunks.size() == 2U);
        for (const ttnn::Tensor& chunk : fb_chunks) {
            CHECK(chunk.dtype() == ttnn::DataType::BFLOAT16);
        }
        CHECK_THROWS_AS(fb_weights.scale_top("lm_head.weight"), std::out_of_range);
    }

    // Dropped scale chunk: a producer that returns an empty scale buffer for the second chunk is rejected.
    GgufTensorSpec dropped = spec;
    dropped.q8->produce = [base = spec.q8->produce](
                              const GgufSet& s,
                              std::uint32_t first_col,
                              std::uint32_t padded_cols,
                              std::vector<std::byte>& code,
                              std::vector<std::byte>& scale) {
        auto err = base(s, first_col, padded_cols, code, scale);
        if (first_col > 0U) {
            scale.clear();
        }
        return err;
    };
    GgufUploadPlan dropped_plan;
    dropped_plan.top = {"lm_head.weight"};
    dropped_plan.tensors.push_back(dropped);
    CHECK_THROWS_WITH_AS(
        (Weights(dev, set, table, dropped_plan, std::optional<std::vector<int>>{}, /*top=*/true)),
        doctest::Contains("scale B"),
        std::invalid_argument);

    // Malformed scale allocation spec: scale must be UINT16 ROW_MAJOR.
    GgufTensorSpec malformed = spec;
    malformed.q8->scale_device_spec = spec.q8->code_device_spec;
    GgufUploadPlan malformed_plan;
    malformed_plan.top = {"lm_head.weight"};
    malformed_plan.tensors.push_back(malformed);
    CHECK_THROWS_WITH_AS(
        (Weights(dev, set, table, malformed_plan, std::optional<std::vector<int>>{}, /*top=*/true)),
        doctest::Contains("scale tensor must be UINT16 ROW_MAJOR"),
        std::invalid_argument);
}

TEST_CASE("dense::Weights Q8 upload: fused GR down K-sharded pages, -128 fallback and pair invariants") {
    constexpr std::uint32_t K = 512;
    constexpr std::uint32_t N_raw = 34;
    constexpr std::uint32_t N_packed = 64;
    ttnn::MeshDevice& dev = device();
    const ds::Device facts = ds::device_facts(dev);
    const std::uint32_t banks = facts.banks;
    const std::vector<std::byte> raw = make_q8_raw_blocks(N_raw, K, 73U);

    const ScopedFile file{temp_dir() / "test_dense_q8_gr.gguf"};
    {
        GgufWriter w;
        add_min_qwen4_gguf_header(w, K);
        w.add_tensor("blk.0.q8_gr.weight", Type::Q8_0, {K, N_raw}, raw);
        w.write(file.path);
    }
    const GgufSet set(file.path);
    const ttiom::dense::MatrixRequest req{
        .internal_name = "layers.0.attn_hyper_connection.down_inject.weight",
        .family = "gr_hc",
        .sources = {ttiom::dense::MatrixSource{.type = Type::Q8_0, .dims = {K, N_raw}}},
        .rows = K,
        .cols = N_raw,
        .layout = ttiom::dense::LayoutKind::FusedGrDown};
    const ttiom::dense::MatrixConstraints constraints{.dram_banks = banks, .dram_cores = facts.cores};
    const ttiom::dense::MatrixPlan q8_plan = ttiom::dense::resolve_matrix_plan(
        req, ttiom::dense::parse_dense_policy(false, false, false, true, "", ""), constraints);
    ttiom::dense::validate_matrix_plan(q8_plan);
    REQUIRE(q8_plan.layout.kind == ttiom::dense::LayoutKind::FusedGrDown);
    REQUIRE(q8_plan.layout.padded_cols == N_packed);
    const ttiom::dense::MatrixPlan legacy_plan =
        ttiom::dense::resolve_matrix_plan(req, ttiom::dense::DensePolicy{}, constraints);
    ttiom::dense::validate_matrix_plan(legacy_plan);

    GgufTensorSpec spec;
    spec.internal_name = req.internal_name;
    spec.layer = 0;
    spec.rows = K;
    spec.cols = N_packed;
    spec.dtype = ttnn::DataType::BFLOAT8_B;
    spec.plan = q8_plan;
    ttiom::dense::Q8PageSpec q8;
    q8.produce = [K, N_raw, N_packed](
                     const GgufSet& s,
                     std::uint32_t first_col,
                     std::uint32_t padded_cols,
                     std::vector<std::byte>& code,
                     std::vector<std::byte>& scale) -> std::optional<ttiom::ops::Q8CodeError> {
        REQUIRE(first_col == 0U);
        REQUIRE(padded_cols == N_packed);
        const std::vector<std::byte> rows = read_q8_rows_from_set(s, "blk.0.q8_gr.weight", K, 0U, N_raw, N_packed);
        const ttiom::ops::Q8CodeGeometry geom = ttiom::ops::q8_code_geometry(K, N_packed, 1U);
        code.resize(geom.padded_code_bytes);
        scale.resize(geom.padded_scale_bytes);
        return ttiom::ops::pack_q8_0_bank_local(rows, K, N_packed, 1U, code, scale);
    };
    q8.code_device_spec = [K, N_packed](ttnn::MeshDevice& d) {
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, N_packed, K}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::BFLOAT8_B,
                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                ttiom::ops::gr_down_weight_memory_config(K, N_packed, ttnn::DataType::BFLOAT8_B, d)));
    };
    q8.scale_device_spec = [banks, K, N_packed](ttnn::MeshDevice& d) {
        const auto dg = d.dram_grid_size();
        REQUIRE(static_cast<std::uint32_t>(dg.x * dg.y) == banks);
        const tt::tt_metal::CoreRangeSet dram_grid(tt::tt_metal::CoreRange({0, 0}, {dg.x - 1, dg.y - 1}));
        const tt::tt_metal::MemoryConfig mc(
            tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED,
            tt::tt_metal::BufferType::DRAM,
            tt::tt_metal::ShardSpec(dram_grid, {N_packed / 32U, K / banks}, tt::tt_metal::ShardOrientation::ROW_MAJOR));
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, N_packed / 32U, K}),
            tt::tt_metal::TensorLayout(ttnn::DataType::UINT16, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), mc));
    };
    q8.fallback_dtype = ttnn::DataType::BFLOAT16;
    const std::size_t fb_bytes = legacy_plan.padded_bytes;
    q8.fallback_produce_pages = [fb_bytes](const GgufSet&, std::uint32_t, std::uint32_t, std::vector<std::byte>& out) {
        out.assign(fb_bytes, std::byte{0});
    };
    q8.fallback_device_spec = [K, N_packed](ttnn::MeshDevice& d) {
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, N_packed, K}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                ttiom::ops::gr_down_weight_memory_config(K, N_packed, ttnn::DataType::BFLOAT16, d)));
    };
    q8.fallback_plan = legacy_plan;
    q8.fallback_reason_prefix = "qwen4.dense_q8_codes";
    spec.q8 = std::move(q8);

    GgufUploadPlan upload_plan;
    upload_plan.tensors.push_back(spec);
    const std::array<ds::Entry, 0> no_table{};
    const Weights weights(dev, set, no_table, upload_plan, std::optional<std::vector<int>>{{0}}, /*top=*/false);
    REQUIRE(weights.has_layer(0));
    const std::vector<std::byte> code_raw = raw_tensor_bytes(weights.at(0, "attn_hyper_connection.down_inject.weight"));
    const std::vector<std::byte> scale_raw =
        raw_tensor_bytes(weights.scale_at(0, "attn_hyper_connection.down_inject.weight"));
    CHECK(code_raw.size() + scale_raw.size() == q8_plan.padded_bytes);
    const PageDecodeResult decoded =
        check_q8_pages_independent(code_raw, scale_raw, K, N_packed, banks, /*k_sharded=*/true, raw, N_raw, 0U);
    CAPTURE(decoded.mismatches);
    CAPTURE(decoded.first_n);
    CAPTURE(decoded.first_k);
    CAPTURE(decoded.got_scale);
    CAPTURE(decoded.want_scale);
    CAPTURE(decoded.got_code);
    CAPTURE(decoded.want_code);
    CHECK(decoded.mismatches == 0U);

    // -128 next to an odd code: the Q8 matrix falls back to its stored legacy BF16 producer and plan.
    constexpr std::uint32_t kFbK = 64;
    constexpr std::uint32_t kFbN = 32;
    const std::vector<std::byte> fb_raw = make_q8_raw_blocks(kFbN, kFbK, 91U, /*with_min_odd=*/true);
    const ScopedFile fb_file{temp_dir() / "test_dense_q8_fallback.gguf"};
    {
        GgufWriter w;
        add_min_qwen4_gguf_header(w, kFbK);
        w.add_tensor("blk.0.q8_fb.weight", Type::Q8_0, {kFbK, kFbN}, fb_raw);
        w.write(fb_file.path);
    }
    const GgufSet fb_set(fb_file.path);
    const ttiom::dense::MatrixRequest fb_req{
        .internal_name = "layers.0.linear_attn.out_proj.weight",
        .family = "gdn_out",
        .sources = {ttiom::dense::MatrixSource{.type = Type::Q8_0, .dims = {kFbK, kFbN}}},
        .rows = kFbK,
        .cols = kFbN,
        .layout = ttiom::dense::LayoutKind::Interleaved};
    const ttiom::dense::MatrixPlan fb_q8 = ttiom::dense::resolve_matrix_plan(
        fb_req, ttiom::dense::parse_dense_policy(false, false, false, true, "", ""), constraints);
    const ttiom::dense::MatrixPlan fb_legacy =
        ttiom::dense::resolve_matrix_plan(fb_req, ttiom::dense::DensePolicy{}, constraints);
    GgufTensorSpec fb_spec;
    fb_spec.internal_name = fb_req.internal_name;
    fb_spec.layer = 0;
    fb_spec.rows = kFbK;
    fb_spec.cols = kFbN;
    fb_spec.dtype = ttnn::DataType::BFLOAT8_B;
    fb_spec.plan = fb_q8;
    ttiom::dense::Q8PageSpec fb_q8_desc;
    fb_q8_desc.produce = [banks, kFbK, kFbN](
                             const GgufSet& s,
                             std::uint32_t first_col,
                             std::uint32_t padded_cols,
                             std::vector<std::byte>& code,
                             std::vector<std::byte>& scale) -> std::optional<ttiom::ops::Q8CodeError> {
        REQUIRE(first_col == 0U);
        REQUIRE(padded_cols == kFbN);
        const std::vector<std::byte> rows = read_q8_rows_from_set(s, "blk.0.q8_fb.weight", kFbK, 0U, kFbN, kFbN);
        const ttiom::ops::Q8CodeGeometry geom = ttiom::ops::q8_code_geometry(kFbK, kFbN, banks);
        code.resize(geom.padded_code_bytes);
        scale.resize(geom.padded_scale_bytes);
        return ttiom::ops::pack_q8_0_bank_local(rows, kFbK, kFbN, banks, code, scale);
    };
    fb_q8_desc.code_device_spec = [kFbK, kFbN](ttnn::MeshDevice& d) { return make_q8_code_device_spec(kFbK, kFbN, d); };
    fb_q8_desc.scale_device_spec = [kFbK, kFbN](ttnn::MeshDevice& d) {
        return make_q8_scale_device_spec(kFbK, kFbN, d);
    };
    fb_q8_desc.fallback_dtype = ttnn::DataType::BFLOAT16;
    const std::size_t fb_legacy_bytes = fb_legacy.tile_bytes;
    fb_q8_desc.fallback_produce_pages = [fb_legacy_bytes](
                                            const GgufSet&, std::uint32_t, std::uint32_t, std::vector<std::byte>& out) {
        out.assign(fb_legacy_bytes, std::byte{0});
    };
    fb_q8_desc.fallback_plan = fb_legacy;
    fb_q8_desc.fallback_reason_prefix = "qwen4.dense_q8_codes";
    fb_spec.q8 = std::move(fb_q8_desc);
    GgufUploadPlan fb_plan;
    fb_plan.tensors.push_back(fb_spec);
    const Weights fb_weights(dev, fb_set, no_table, fb_plan, std::optional<std::vector<int>>{{0}}, /*top=*/false);
    const ttiom::dense::MatrixPlan& fb_loaded = fb_weights.plan("layers.0.linear_attn.out_proj.weight");
    CHECK(fb_loaded.logical == ttiom::dense::LogicalFormat::Bf16);
    CHECK(fb_loaded.layout.kind == ttiom::dense::LayoutKind::Interleaved);
    CHECK(fb_loaded.fallback_reason.find("qwen4.dense_q8_codes: non-representable group") != std::string::npos);
    CHECK(fb_weights.at(0, "linear_attn.out_proj.weight").dtype() == ttnn::DataType::BFLOAT16);
    CHECK_THROWS_AS(fb_weights.scale_at(0, "linear_attn.out_proj.weight"), std::out_of_range);
    const std::array fb_q8_only{fb_q8};
    CHECK(ttiom::dense::dense_plan_digest(fb_q8_only) != ttiom::dense::dense_plan_digest(fb_weights.plans()));

    // One-scale-partner-per-allocation invariants and malformed specs fail before page production.
    bool produced = false;
    const auto poison = [&](const GgufSet&, std::uint32_t, std::uint32_t, std::vector<std::byte>&) { produced = true; };
    GgufTensorSpec no_scale = spec;
    no_scale.q8 = std::nullopt;
    no_scale.produce_pages = poison;
    GgufUploadPlan no_scale_plan;
    no_scale_plan.tensors.push_back(no_scale);
    CHECK_THROWS_WITH_AS(
        (Weights(dev, set, no_table, no_scale_plan, std::optional<std::vector<int>>{{0}}, /*top=*/false)),
        doctest::Contains("Q8 plan without a scale partner"),
        std::invalid_argument);
    GgufTensorSpec scale_without_q8 = spec;
    scale_without_q8.plan = legacy_plan;
    scale_without_q8.dtype = ttnn::DataType::BFLOAT16;
    GgufUploadPlan scale_without_q8_plan;
    scale_without_q8_plan.tensors.push_back(scale_without_q8);
    CHECK_THROWS_WITH_AS(
        (Weights(dev, set, no_table, scale_without_q8_plan, std::optional<std::vector<int>>{{0}}, /*top=*/false)),
        doctest::Contains("scale partner without a Q8 plan"),
        std::invalid_argument);
    GgufTensorSpec malformed_scale = spec;
    malformed_scale.q8->scale_device_spec = malformed_scale.q8->code_device_spec;
    GgufUploadPlan malformed_scale_plan;
    malformed_scale_plan.tensors.push_back(malformed_scale);
    CHECK_THROWS_WITH_AS(
        (Weights(dev, set, no_table, malformed_scale_plan, std::optional<std::vector<int>>{{0}}, /*top=*/false)),
        doctest::Contains("scale tensor must be UINT16 ROW_MAJOR"),
        std::invalid_argument);
    GgufTensorSpec missing_fallback = spec;
    missing_fallback.q8->fallback_produce_pages = nullptr;
    GgufUploadPlan missing_fallback_plan;
    missing_fallback_plan.tensors.push_back(missing_fallback);
    CHECK_THROWS_WITH_AS(
        (Weights(dev, set, no_table, missing_fallback_plan, std::optional<std::vector<int>>{{0}}, /*top=*/false)),
        doctest::Contains("no legacy fallback producer"),
        std::invalid_argument);
    CHECK_FALSE(produced);
}

TEST_CASE("dense::Weights and upload_sharded(GgufSet): BFLOAT8_B pages, padding, chunks and tt-metal oracle") {
    using ttiom::host::detail::CpuFeatures;
    using ttiom::host::detail::ScopedCpuFeatures;
    constexpr std::uint32_t kK = 256;
    constexpr std::uint32_t kInterN = 64;
    constexpr std::uint32_t kPadN = 384;
    constexpr std::uint32_t kChunkN = 960;
    constexpr std::uint32_t kAllPadN = 320;

    const std::vector<float> inter_vals = make_values(std::size_t{kInterN} * kK, 0.125f);
    const std::vector<float> pad_vals = make_values(std::size_t{kPadN} * kK, 0.0625f);
    const std::vector<float> chunk_vals = make_values(std::size_t{kChunkN} * kK, 0.03125f);
    const std::vector<float> allpad_vals = make_values(std::size_t{kAllPadN} * kK, 0.03125f);

    const ScopedFile file{temp_dir() / "test_dense_gguf_upload_bfp8.gguf"};
    {
        GgufWriter w;
        w.set_alignment(4096);
        w.add_string("general.architecture", "qwen4exp");
        w.add_u32("qwen4exp.block_count", 1);
        w.add_u32("qwen4exp.expert_count", 1);
        w.add_u32("qwen4exp.embedding_length", kK);
        w.add_u32("qwen4exp.expert_feed_forward_length", kK);
        w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {kK, kK, 1});
        w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {kK, kK, 1});
        w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {kK, kK, 1});
        w.add_tensor("blk.0.inter8.weight", Type::F32, {kK, kInterN}, pack_f32(inter_vals));
        w.add_tensor("blk.0.padded8.weight", Type::F32, {kK, kPadN}, pack_f32(pad_vals));
        w.add_tensor("blk.0.allpad8.weight", Type::F32, {kK, kAllPadN}, pack_f32(allpad_vals));
        w.add_tensor("output8.weight", Type::F32, {kK, kChunkN}, pack_f32(chunk_vals));
        w.write(file.path);
    }
    const GgufSet set(file.path);
    ttnn::MeshDevice& dev = device();

    // 1. Both forced scalar and the default (AVX-512 when supported) match tt-metal's packer on asymmetric
    //    multi-tile values: zero groups, signs, exponent boundaries, ties, saturation and mixed magnitudes.
    {
        constexpr std::uint32_t K = 67, valid_n = 45, padded_n = 96;
        const std::vector<float> rows = make_asymmetric_rows(K, valid_n);
        const std::vector<std::byte> oracle = ttmetal_bfp8_pages(rows, K, valid_n, padded_n);
        REQUIRE(oracle.size() == 3U * 3U * ttiom::dense::kBfp8TileBytes);
        std::vector<std::byte> scalar_out;
        {
            const ScopedCpuFeatures fake{CpuFeatures{}};
            ttiom::dense::tilize_kn_f32_to_bfp8(rows, K, valid_n, padded_n, scalar_out);
        }
        std::vector<std::byte> default_out;
        ttiom::dense::tilize_kn_f32_to_bfp8(rows, K, valid_n, padded_n, default_out);
        CHECK(scalar_out == oracle);
        CHECK(default_out == oracle);
    }

    GgufUploadPlan plan;
    plan.top = {"lm_head.weight", "allpad.weight"};
    plan.tensors.push_back(make_bfp8_kn_spec("layers.0.inter8.weight", 0, "blk.0.inter8.weight", kK, kInterN));
    plan.tensors.push_back(make_bfp8_kn_spec("layers.0.padded8.weight", 0, "blk.0.padded8.weight", kK, kPadN));
    const GgufTensorSpec allpad_spec = make_bfp8_kn_spec("allpad.weight", -1, "blk.0.allpad8.weight", kK, kAllPadN);
    const GgufTensorSpec head_spec = make_bfp8_kn_spec("lm_head.weight", -1, "output8.weight", kK, kChunkN);
    plan.tensors.push_back(allpad_spec);
    plan.tensors.push_back(head_spec);

    const std::array table{
        ds::Entry{.name = "padded8.weight", .readers = 1, .chunks = 1, .out = ttnn::DataType::FLOAT32, .pads = true},
        ds::Entry{.name = "lm_head.weight", .readers = 2, .chunks = 2, .out = ttnn::DataType::FLOAT32, .pads = true},
        ds::Entry{.name = "allpad.weight", .readers = 2, .chunks = 2, .out = ttnn::DataType::FLOAT32, .pads = true},
    };

    const Weights weights(dev, set, table, plan, std::optional<std::vector<int>>{{0}}, /*top=*/true);
    CHECK(weights.has_layer(0));
    CHECK(weights.has_top());
    CHECK(weights.size() == 4U);

    const auto check_bytes = [](const ttnn::Tensor& t, const std::vector<std::byte>& expected) {
        CHECK(t.dtype() == ttnn::DataType::BFLOAT8_B);
        CHECK(t.tensor_spec().compute_packed_buffer_size_bytes() == expected.size());
        CHECK(raw_tensor_bytes(t) == expected);
    };

    // 2. Interleaved [K, N] BFLOAT8_B upload.
    {
        const ttnn::Tensor& t = weights.at(0, "inter8.weight");
        CHECK(t.logical_shape() == ttnn::Shape({kK, kInterN}));
        const std::vector<std::byte> expected = ttmetal_bfp8_pages(inter_vals, kK, kInterN, kInterN);
        REQUIRE(expected.size() == (kK / 32U) * (kInterN / 32U) * ttiom::dense::kBfp8TileBytes);
        check_bytes(t, expected);
    }

    // 3. DRAM-sharded padded [K, 384] -> [K, 512] with zero padding.
    {
        const ttnn::Tensor& t = weights.at(0, "padded8.weight");
        const std::uint32_t padded_cols = t.logical_shape()[-1];
        CHECK(padded_cols == 512U);
        const std::vector<std::byte> expected = ttmetal_bfp8_pages(pad_vals, kK, kPadN, padded_cols);
        REQUIRE(expected.size() == (kK / 32U) * (padded_cols / 32U) * ttiom::dense::kBfp8TileBytes);
        check_bytes(t, expected);
    }

    // 4. Multi-chunk lm_head [K, 960] -> 2 chunks of [K, 512]: unequal valid widths (512 and 448 with padding).
    {
        const std::span<const ttnn::Tensor> w_chunks = weights.top_chunks("lm_head.weight");
        const std::vector<ttnn::Tensor> direct_chunks = ttiom::dense::upload_sharded(dev, set, table, head_spec);
        REQUIRE(w_chunks.size() == 2U);
        REQUIRE(direct_chunks.size() == 2U);
        for (std::size_t ci = 0; ci < 2U; ++ci) {
            const std::uint32_t chunk_cols = w_chunks[ci].logical_shape()[-1];
            CHECK(chunk_cols == 512U);
            const std::uint32_t first_col = static_cast<std::uint32_t>(ci) * chunk_cols;
            const std::uint32_t valid_n = first_col < kChunkN ? std::min(kChunkN - first_col, chunk_cols) : 0U;
            CAPTURE(ci);
            CAPTURE(valid_n);
            CHECK(valid_n == (ci == 0U ? 512U : 448U));
            const std::span<const float> slice =
                std::span<const float>(chunk_vals).subspan(std::size_t{first_col} * kK, std::size_t{valid_n} * kK);
            const std::vector<std::byte> expected = ttmetal_bfp8_pages(slice, kK, valid_n, chunk_cols);
            REQUIRE(expected.size() == (kK / 32U) * (chunk_cols / 32U) * ttiom::dense::kBfp8TileBytes);
            check_bytes(w_chunks[ci], expected);
            check_bytes(direct_chunks[ci], expected);
        }
    }

    // 5. Multi-chunk allpad [K, 320] -> chunk 0 valid 320 with padding, chunk 1 wholly past N (zero pages).
    {
        const std::span<const ttnn::Tensor> w_chunks = weights.top_chunks("allpad.weight");
        const std::vector<ttnn::Tensor> direct_chunks = ttiom::dense::upload_sharded(dev, set, table, allpad_spec);
        REQUIRE(w_chunks.size() == 2U);
        REQUIRE(direct_chunks.size() == 2U);
        for (std::size_t ci = 0; ci < 2U; ++ci) {
            const std::uint32_t chunk_cols = w_chunks[ci].logical_shape()[-1];
            CHECK(chunk_cols == 512U);
            const std::uint32_t first_col = static_cast<std::uint32_t>(ci) * chunk_cols;
            const std::uint32_t valid_n = first_col < kAllPadN ? std::min(kAllPadN - first_col, chunk_cols) : 0U;
            CAPTURE(ci);
            CAPTURE(valid_n);
            CHECK(valid_n == (ci == 0U ? 320U : 0U));
            std::span<const float> slice;
            if (valid_n > 0U) {
                slice =
                    std::span<const float>(allpad_vals).subspan(std::size_t{first_col} * kK, std::size_t{valid_n} * kK);
            }
            const std::vector<std::byte> expected = ttmetal_bfp8_pages(slice, kK, valid_n, chunk_cols);
            REQUIRE(expected.size() == (kK / 32U) * (chunk_cols / 32U) * ttiom::dense::kBfp8TileBytes);
            if (valid_n == 0U) {
                CHECK(std::all_of(expected.begin(), expected.end(), [](std::byte b) { return b == std::byte{0}; }));
            }
            check_bytes(w_chunks[ci], expected);
            check_bytes(direct_chunks[ci], expected);
        }
    }
}

TEST_CASE("dense::Weights(GgufSet): quantized BFLOAT8_B rows match tt-metal oracle") {
    constexpr std::uint32_t kK = 256, kN = 48;
    struct Case {
        Type type;
        const char* name;
    };
    const std::array cases{
        Case{Type::Q4_K, "q4k8"},
        Case{Type::Q5_K, "q5k8"},
        Case{Type::Q6_K, "q6k8"},
        Case{Type::MXFP4, "mxfp48"},
        Case{Type::BF16, "bf168"},
    };

    const ScopedFile file{temp_dir() / "test_dense_gguf_upload_bfp8_quant.gguf"};
    {
        GgufWriter w;
        w.set_alignment(4096);
        w.add_string("general.architecture", "qwen4exp");
        w.add_u32("qwen4exp.block_count", 1);
        w.add_u32("qwen4exp.expert_count", 1);
        w.add_u32("qwen4exp.embedding_length", kK);
        w.add_u32("qwen4exp.expert_feed_forward_length", kK);
        w.add_tensor("blk.0.ffn_gate_exps.weight", Type::MXFP4, {kK, kK, 1});
        w.add_tensor("blk.0.ffn_up_exps.weight", Type::MXFP4, {kK, kK, 1});
        w.add_tensor("blk.0.ffn_down_exps.weight", Type::MXFP4, {kK, kK, 1});
        for (const Case& c : cases) {
            w.add_tensor(
                std::string{"blk.0."} + c.name + ".weight", c.type, {kK, kN}, make_quant_payload(c.type, kN, kK));
        }
        w.write(file.path);
    }
    const GgufSet set(file.path);
    ttnn::MeshDevice& dev = device();

    GgufUploadPlan plan;
    for (const Case& c : cases) {
        plan.tensors.push_back(make_bfp8_kn_spec(
            std::string{"layers.0."} + c.name + ".weight", 0, std::string{"blk.0."} + c.name + ".weight", kK, kN));
    }
    constexpr std::array<ds::Entry, 0> no_sharded_entries{};
    const Weights weights(dev, set, no_sharded_entries, plan, std::optional<std::vector<int>>{{0}}, /*top=*/false);

    for (const Case& c : cases) {
        CAPTURE(c.name);
        const std::vector<std::byte> payload = make_quant_payload(c.type, kN, kK);
        std::vector<float> rows;
        ttiom::dense::dequantize_rows_to_f32(c.type, payload, kN, kK, rows);
        const std::vector<std::byte> expected = ttmetal_bfp8_pages(rows, kK, kN, kN);
        REQUIRE(expected.size() == (kK / 32U) * ((kN + 31U) / 32U) * ttiom::dense::kBfp8TileBytes);
        const ttnn::Tensor& t = weights.at(0, std::string{c.name} + ".weight");
        CHECK(t.dtype() == ttnn::DataType::BFLOAT8_B);
        CHECK(t.tensor_spec().compute_packed_buffer_size_bytes() == expected.size());
        CHECK(raw_tensor_bytes(t) == expected);
    }
}
