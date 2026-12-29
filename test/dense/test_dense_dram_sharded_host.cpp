// SPDX-License-Identifier: Apache-2.0

// The DRAM-sharded weights' host planning (src/dense/dram_sharded.hpp): every Qwen4 table row against the configs
// opbench measured, the circular-buffer limit against the configs opbench saw refused, other bank counts, fp32 in0,
// and the column page remap on a hand-written grid.

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "dense/dram_sharded.hpp"
#include "model/dense/dram_sharded_table.hpp"

namespace ds = ttiom::dense::ds;
using ttnn::DataType;

namespace {

constexpr ds::Device kBlackhole{.banks = 8, .cores = 110};
constexpr auto kTableBfp8 = ttiom::models::qwen4::dram_sharded_table(DataType::BFLOAT8_B);
constexpr auto kTableBf16 = ttiom::models::qwen4::dram_sharded_table(DataType::BFLOAT16);

struct Row {
    const char* name;
    std::uint32_t K, N;
    DataType out, in1;
    // expected
    std::uint32_t chunk_tiles, shard_tiles, in0_cores, per_core_n, in0_block_w, chunks;
};

}  // namespace

TEST_CASE("plan: every Qwen4 table row as opbench ran it") {
    const DataType bf16 = DataType::BFLOAT16, fp32 = DataType::FLOAT32, bfp8 = DataType::BFLOAT8_B;
    const std::vector<Row> rows{
        {"lm_head.weight", 2048, 248320, fp32, bfp8, 1120, 140, 8, 140, 2, 7},
        {"attn_hyper_connection.down_inject.weight", 8192, 384, fp32, bf16, 16, 2, 8, 2, 8, 1},  // N 12 → 16 tiles
        {"mlp_hyper_connection.down_inject.weight", 8192, 384, fp32, bf16, 16, 2, 8, 2, 8, 1},   // N 12 → 16 tiles
        {"hyper_connection_mixer.input_mix_weight_down.weight", 8192, 256, fp32, bf16, 8, 1, 8, 1, 8, 1},
        {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", 8192, 256, fp32, bf16, 8, 1, 8, 1, 8, 1},
        {"linear_attn.out_proj.weight", 4096, 2048, fp32, bf16, 64, 8, 8, 8, 4, 1},
        {"linear_attn.in_proj_qkv.weight", 2048, 8192, bf16, bf16, 256, 32, 8, 32, 2, 1},
        {"linear_attn.in_proj_z.weight", 2048, 4096, bf16, bfp8, 128, 16, 8, 16, 2, 1},
        {"self_attn.o_proj.weight", 4096, 2048, fp32, bf16, 64, 8, 8, 8, 4, 1},
        {"self_attn.k_proj.weight", 2048, 512, fp32, bfp8, 16, 2, 8, 2, 2, 1},
        {"self_attn.v_proj.weight", 2048, 512, bf16, bfp8, 16, 2, 8, 2, 2, 1},
        {"self_attn.indexer.index_qk_proj.weight", 2048, 640, fp32, bfp8, 32, 4, 8, 4, 2, 1},  // N 20 → 32 tiles
        {"mlp.shared_expert.gate_proj.weight", 2048, 512, bf16, bfp8, 16, 2, 8, 2, 2, 1},
        {"mlp.shared_expert.up_proj.weight", 2048, 512, bf16, bfp8, 16, 2, 8, 2, 2, 1},
        {"mlp.shared_expert.down_proj.weight", 512, 2048, bf16, bfp8, 64, 8, 8, 8, 1, 1},
    };
    CHECK(rows.size() == kTableBfp8.size());
    for (const Row& r : rows) {
        CAPTURE(r.name);
        const ds::Entry* e = ds::entry(kTableBfp8, r.name);
        REQUIRE(e != nullptr);
        REQUIRE(e->readers > 0);
        CHECK(e->out == r.out);
        const ds::Plan p = ds::plan(r.K, r.N, e->readers, e->chunks, kBlackhole, r.out, r.in1);
        CHECK(p.chunks == r.chunks);
        CHECK(p.chunk_tiles == r.chunk_tiles);
        CHECK(p.shard_tiles == r.shard_tiles);
        CHECK(p.in0_cores == r.in0_cores);
        CHECK(p.per_core_n == r.per_core_n);
        CHECK(p.in0_block_w == r.in0_block_w);
        CHECK(p.cb_bytes <= ds::kCbBudget);
    }
    const ds::BatchedPlan b = ds::plan_batched(8, 4096, 1024, kBlackhole);
    CHECK(b.groups_per_bank == 1);
    CHECK(b.in0_block_w == 4);
    CHECK(b.n_tiles == 32);
    CHECK(b.k_tiles == 128);
    CHECK(b.cb_bytes == 999424);
    CHECK(ds::entry(kTableBfp8, "self_attn.q_norm.weight") == nullptr);
    CHECK(ds::entry(kTableBfp8, "embed.weight") == nullptr);
    // entry reads the table it is given: a local one-row table, not Qwen4's.
    static constexpr std::array<ds::Entry, 1> local{
        {{.name = "x.weight", .readers = 1, .chunks = 1, .out = DataType::BFLOAT16, .pads = false}}};
    CHECK(ds::entry(local, "x.weight") == &local[0]);
    CHECK(ds::entry(local, "lm_head.weight") == nullptr);
    CHECK(ds::entry({}, "lm_head.weight") == nullptr);
}

TEST_CASE("plan: the circular-buffer limit refuses what tt-metal refused") {
    const DataType bf16 = DataType::BFLOAT16, fp32 = DataType::FLOAT32;
    CHECK_THROWS_AS(ds::plan(1280, 32768, 1, 1, kBlackhole, bf16), std::invalid_argument);
    CHECK_THROWS_AS(ds::plan(5120, 129280, 1, 8, kBlackhole, fp32), std::invalid_argument);
    CHECK_THROWS_AS(ds::plan(5120, 129280, 2, 1, kBlackhole, fp32), std::invalid_argument);
    CHECK_THROWS_AS(ds::plan(2048, 248320, 2, 4, kBlackhole, fp32, DataType::BFLOAT8_B), std::invalid_argument);
    // The configs that ran stay inside it.
    CHECK_NOTHROW(ds::plan(8192, 5120, 1, 1, kBlackhole, bf16));
    CHECK_NOTHROW(ds::plan(8192, 5120, 2, 1, kBlackhole, bf16));
    CHECK_NOTHROW(ds::plan(2304, 5120, 1, 1, kBlackhole, bf16));
    CHECK_NOTHROW(ds::plan(5120, 129280, 2, 10, kBlackhole, fp32));
}

TEST_CASE("plan: a bfp8_b weight's circular buffer counts its own 1,088-B tiles") {
    // Qwen's lm_head [2,048, 248,320] (docs/formats.md), 2 readers, fp32 out: 7,760 tiles.
    const DataType fp32 = DataType::FLOAT32, bf16 = DataType::BFLOAT16, bfp8 = DataType::BFLOAT8_B;
    CHECK_THROWS_AS(ds::plan(2048, 248320, 2, 5, kBlackhole, fp32, bf16), std::invalid_argument);
    const ds::Plan p = ds::plan(2048, 248320, 2, 5, kBlackhole, fp32, bfp8);
    CHECK(p.chunk_tiles == 1552);
    CHECK(p.in0_block_w == 2);
    CHECK(p.cb_bytes == 1038720);
    const ds::Plan w = ds::plan(2048, 248320, 2, 7, kBlackhole, fp32, bf16);
    CHECK(w.chunk_tiles == 1120);
    CHECK(w.cb_bytes == 1155072);
    CHECK(ds::plan(2048, 248320, 2, 7, kBlackhole, fp32).cb_bytes == w.cb_bytes);  // bf16 by default
    CHECK_THROWS_AS(ds::plan(2048, 248320, 2, 7, kBlackhole, fp32, fp32), std::invalid_argument);
}

TEST_CASE("plan: other bank counts, and shapes no plan fits") {
    for (const std::uint32_t banks : {4U, 12U}) {
        CAPTURE(banks);
        const ds::Device d{.banks = banks, .cores = 110};
        const ds::Plan p = ds::plan(5120, 1280, 1, 1, d, DataType::BFLOAT16);
        CHECK(p.chunk_tiles % banks == 0);
        CHECK(p.chunk_tiles >= 40);
        CHECK(p.shard_tiles * banks == p.chunk_tiles);
        CHECK(p.per_core_n * p.in0_cores == p.chunk_tiles);
        CHECK(160 % p.in0_cores == 0);
    }
    const ds::Plan h = ds::plan(5120, 129280, 2, 8, {.banks = 12, .cores = 110}, DataType::FLOAT32);
    CHECK(h.chunk_tiles == 528);
    CHECK_THROWS_AS(ds::plan(5120, 129280, 2, 8, {.banks = 4, .cores = 110}, DataType::FLOAT32), std::invalid_argument);
    CHECK(ds::plan(5120, 1280, 1, 1, {.banks = 12, .cores = 110}, DataType::BFLOAT16).chunk_tiles == 48);
    CHECK(ds::plan_batched(8, 4096, 1024, {.banks = 4, .cores = 110}).groups_per_bank == 2);
    CHECK_THROWS_AS(ds::plan_batched(8, 4096, 1024, {.banks = 12, .cores = 110}), std::invalid_argument);
    CHECK_THROWS_AS(ds::plan_batched(2, 64, 64, kBlackhole), std::invalid_argument);
    CHECK_THROWS_AS(ds::plan(100, 64, 1, 1, kBlackhole, DataType::BFLOAT16), std::invalid_argument);
    CHECK_THROWS_AS(ds::plan(32 * 7, 256, 1, 1, kBlackhole, DataType::BFLOAT16), std::invalid_argument);  // 7 tiles
}

TEST_CASE(
    "plan(entry): only lm_head, down_inject and index_qk_proj may pad; any other entry that would pad fails at open") {
    CHECK(ds::entry(kTableBfp8, "lm_head.weight")->pads);
    CHECK(ds::entry(kTableBfp8, "attn_hyper_connection.down_inject.weight")->pads);
    CHECK(ds::entry(kTableBfp8, "mlp_hyper_connection.down_inject.weight")->pads);
    CHECK(ds::entry(kTableBfp8, "self_attn.indexer.index_qk_proj.weight")->pads);
    CHECK_FALSE(ds::entry(kTableBfp8, "linear_attn.in_proj_z.weight")->pads);
    CHECK_FALSE(ds::entry(kTableBfp8, "self_attn.k_proj.weight")->pads);
    // 8 banks: nothing but lm_head, down_inject and index_qk_proj pads.
    CHECK(
        ds::plan(*ds::entry(kTableBfp8, "linear_attn.in_proj_z.weight"), 2048, 4096, kBlackhole, DataType::BFLOAT8_B)
            .chunk_tiles == 128);
    CHECK(
        ds::plan(*ds::entry(kTableBfp8, "attn_hyper_connection.down_inject.weight"), 8192, 384, kBlackhole)
            .chunk_tiles == 16);
    CHECK(
        ds::plan(
            *ds::entry(kTableBfp8, "self_attn.indexer.index_qk_proj.weight"),
            2048,
            640,
            kBlackhole,
            DataType::BFLOAT8_B)
            .chunk_tiles == 32);
    // 12 banks: in_proj_z (128 tiles) would pad to 144 tiles (12 * 2 readers = 24), so plan(entry) refuses.
    const ds::Device d12{.banks = 12, .cores = 110};
    CHECK(
        ds::plan(*ds::entry(kTableBfp8, "attn_hyper_connection.down_inject.weight"), 8192, 384, d12).chunk_tiles == 12);
    CHECK(
        ds::plan(*ds::entry(kTableBfp8, "self_attn.indexer.index_qk_proj.weight"), 2048, 640, d12, DataType::BFLOAT8_B)
            .chunk_tiles == 24);
    try {
        (void)ds::plan(*ds::entry(kTableBfp8, "linear_attn.in_proj_z.weight"), 2048, 4096, d12, DataType::BFLOAT8_B);
        FAIL("in_proj_z padded at 12 banks without a throw");
    } catch (const std::invalid_argument& e) {
        const std::string what = e.what();
        CHECK(what.find("linear_attn.in_proj_z.weight") != std::string::npos);
        CHECK(what.find("12 banks") != std::string::npos);
    }
    CHECK_THROWS_AS(
        ds::plan(*ds::entry(kTableBfp8, "linear_attn.out_proj.weight"), 4096, 2048, d12), std::invalid_argument);
    CHECK_THROWS_AS(
        ds::plan(*ds::entry(kTableBfp8, "self_attn.k_proj.weight"), 2048, 512, d12, DataType::BFLOAT8_B),
        std::invalid_argument);
    CHECK_THROWS_AS(
        ds::plan(*ds::entry(kTableBfp8, "mlp.shared_expert.gate_proj.weight"), 2048, 512, d12, DataType::BFLOAT8_B),
        std::invalid_argument);
}

TEST_CASE("plan: Qwen4's table plans at both bf16 and bfp8_b weights") {
    struct EntryShape {
        const char* name;
        std::uint32_t K, N;
    };
    const std::vector<EntryShape> shapes{
        {"lm_head.weight", 2048, 248320},
        {"attn_hyper_connection.down_inject.weight", 8192, 384},
        {"mlp_hyper_connection.down_inject.weight", 8192, 384},
        {"hyper_connection_mixer.input_mix_weight_down.weight", 8192, 256},
        {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", 8192, 256},
        {"linear_attn.out_proj.weight", 4096, 2048},
        {"linear_attn.in_proj_qkv.weight", 2048, 8192},
        {"linear_attn.in_proj_z.weight", 2048, 4096},
        {"self_attn.o_proj.weight", 4096, 2048},
        {"self_attn.k_proj.weight", 2048, 512},
        {"self_attn.v_proj.weight", 2048, 512},
        {"self_attn.indexer.index_qk_proj.weight", 2048, 640},
        {"mlp.shared_expert.gate_proj.weight", 2048, 512},
        {"mlp.shared_expert.up_proj.weight", 2048, 512},
        {"mlp.shared_expert.down_proj.weight", 512, 2048},
    };
    CHECK(shapes.size() == kTableBfp8.size());
    for (const auto& [table, in1] :
         {std::pair{kTableBf16, DataType::BFLOAT16}, std::pair{kTableBfp8, DataType::BFLOAT8_B}}) {
        for (const EntryShape& s : shapes) {
            CAPTURE(s.name);
            CAPTURE(in1);
            const ds::Entry* e = ds::entry(table, s.name);
            REQUIRE(e != nullptr);
            const ds::Plan p = ds::plan(*e, s.K, s.N, kBlackhole, in1);
            CHECK(p.k_tiles == s.K / 32);
            CHECK(p.n_tiles == s.N / 32);
            CHECK(p.chunks == e->chunks);
            CHECK(p.readers == e->readers);
            CHECK(p.cb_bytes <= ds::kCbBudget);
            if (!e->pads) {
                CHECK(p.chunk_tiles * p.chunks == p.n_tiles);
            }
        }
    }
}

TEST_CASE("plan: an fp32 x counts in0's double buffer at 4,096-B tiles") {
    const DataType bf16 = DataType::BFLOAT16, fp32 = DataType::FLOAT32, bfp8 = DataType::BFLOAT8_B;
    // Qwen's GR read down [8192, 384] bf16 (in0_block_w 8) and k_proj [2048, 512] bfp8_b.
    for (const auto& [K, N, in1, out] :
         {std::tuple{8192U, 384U, bf16, fp32},
          std::tuple{2048U, 512U, bfp8, fp32},
          std::tuple{2048U, 512U, bfp8, bf16}}) {
        CAPTURE(K);
        CAPTURE(N);
        const ds::Plan b = ds::plan(K, N, 1, 1, kBlackhole, out, in1);
        CHECK(ds::plan(K, N, 1, 1, kBlackhole, out, in1, bf16).cb_bytes == b.cb_bytes);  // bf16 by default
        const ds::Plan f = ds::plan(K, N, 1, 1, kBlackhole, out, in1, fp32);
        CHECK(f.cb_bytes == b.cb_bytes + (2ULL * b.in0_block_w * 2048));
        CHECK(f.chunk_tiles == b.chunk_tiles);  // the layout does not depend on in0
        CHECK(f.in0_block_w == b.in0_block_w);
    }
    CHECK(ds::plan(8192, 384, 1, 1, kBlackhole, fp32, bf16, fp32).in0_block_w == 8);
    CHECK_THROWS_AS(ds::plan(2048, 512, 1, 1, kBlackhole, fp32, bfp8, bfp8), std::invalid_argument);
    // The entry overload passes it on.
    const ds::Entry e{.name = "k.weight", .readers = 1, .chunks = 1, .out = fp32, .pads = false};
    CHECK(
        ds::plan(e, 2048, 512, kBlackhole, bfp8, fp32).cb_bytes ==
        ds::plan(2048, 512, 1, 1, kBlackhole, fp32, bfp8, fp32).cb_bytes);
}

TEST_CASE("column_pages: a column range of every tile row, zero past the end") {
    // 2 tile rows × 3 tile cols of 2-byte pages; page (r, c) holds {10r + c, 0xff}.
    std::vector<std::byte> src;
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 3; ++c) {
            src.push_back(std::byte(10 * r + c));
            src.push_back(std::byte{0xff});
        }
    }
    const auto b = [](int v) { return std::byte(v); };
    // Padded 3 → 4 columns.
    CHECK(
        ds::column_pages(src, 2, 2, 3, 0, 4) == std::vector<std::byte>{
                                                    b(0),
                                                    b(255),
                                                    b(1),
                                                    b(255),
                                                    b(2),
                                                    b(255),
                                                    b(0),
                                                    b(0),
                                                    b(10),
                                                    b(255),
                                                    b(11),
                                                    b(255),
                                                    b(12),
                                                    b(255),
                                                    b(0),
                                                    b(0)});
    // A chunk of 2 from column 2: the last real column, then a zero page.
    CHECK(
        ds::column_pages(src, 2, 2, 3, 2, 2) ==
        std::vector<std::byte>{b(2), b(255), b(0), b(0), b(12), b(255), b(0), b(0)});
    // A chunk wholly past the end.
    CHECK(ds::column_pages(src, 2, 2, 3, 4, 1) == std::vector<std::byte>(4, std::byte{0}));
    // A zero-column range returns an empty vector.
    CHECK(ds::column_pages(src, 2, 2, 3, 0, 0).empty());
    CHECK_THROWS_AS(ds::column_pages(src, 2, 3, 3, 0, 1), std::invalid_argument);
}
