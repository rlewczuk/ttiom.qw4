// SPDX-License-Identifier: Apache-2.0

// Device test on ttb1 for on-the-fly dense::Weights and dense::upload_sharded from a synthetic GgufSet.
// Verifies interleaved (bf16 & fp32), DRAM-sharded padded, and DRAM-sharded multi-chunk uploads bitwise on readback.

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/tilize.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "support/gguf_writer.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"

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
