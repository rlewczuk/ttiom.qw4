// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/compute_config.hpp"
#include "dense/dram_sharded.hpp"
#include "device_fixture.hpp"
#include "model/dense/dense_stream_table.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/gdn_step.hpp"
#include "ttiom/ops/qsa_out_gate.hpp"

using namespace ttiom::ops;
using tt::tt_metal::CoreCoord;
using ttnn::DataType;

namespace {

// Representative Blackhole P150a 11x10 compute grid and 8 DRAM-optimal NOC_0 workers on 8 distinct rows.
DenseStreamDeviceInfo p150a_device() {
    DenseStreamDeviceInfo info;
    info.banks = 8;
    info.grid_x = 11;
    info.grid_y = 10;
    info.l1_available_bytes = 1350ULL << 10;
    info.optimal_dram_workers = {
        {0, 0},
        {0, 2},
        {0, 4},
        {0, 6},
        {10, 1},
        {10, 3},
        {10, 5},
        {10, 7},
    };
    return info;
}

std::vector<std::byte> make_tagged_tiles(std::size_t num_tiles, std::size_t tile_bytes) {
    std::vector<std::byte> buf(num_tiles * tile_bytes, std::byte{0});
    for (std::size_t t = 0; t < num_tiles; ++t) {
        const auto tag = static_cast<std::uint32_t>(t + 1);
        std::memcpy(buf.data() + t * tile_bytes, &tag, sizeof(tag));
        const auto tail = static_cast<std::uint32_t>(0xA5000000U ^ tag);
        std::memcpy(buf.data() + (t + 1) * tile_bytes - sizeof(tail), &tail, sizeof(tail));
    }
    return buf;
}

std::uint32_t read_tag(const std::vector<std::byte>& buf, std::size_t tile_idx, std::size_t tile_bytes) {
    std::uint32_t tag = 0;
    std::memcpy(&tag, buf.data() + tile_idx * tile_bytes, sizeof(tag));
    return tag;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("select_cores Direct16c places 2 cores/bank on 8 distinct rows") {
        const auto dev = p150a_device();
        const auto cores = select_cores(dev, DenseStreamPlacement::Direct16c, 2);
        REQUIRE(cores.size() == 16);

        std::set<std::pair<std::size_t, std::size_t>> uniq;
        std::set<std::size_t> rows;
        for (std::size_t i = 0; i < cores.size(); ++i) {
            CHECK(cores[i].x < dev.grid_x);
            CHECK(cores[i].y < dev.grid_y);
            uniq.emplace(cores[i].x, cores[i].y);
            rows.insert(cores[i].y);
            // Each bank's 2 cores stay on that bank's optimal worker row.
            const std::size_t b = i / 2;
            CHECK(cores[i].y == dev.optimal_dram_workers[b].y);
        }
        CHECK(uniq.size() == 16);
        CHECK(rows.size() == 8);
    }

    TEST_CASE("select_cores Spread10 covers all 10 rows and uses West/East edges") {
        const auto dev = p150a_device();
        const auto cores = select_cores(dev, DenseStreamPlacement::Spread10, 3);
        REQUIRE(cores.size() == 24);

        std::set<std::pair<std::size_t, std::size_t>> uniq;
        std::set<std::size_t> rows;
        std::size_t west_or_east = 0;
        for (const auto& c : cores) {
            CHECK(c.x < dev.grid_x);
            CHECK(c.y < dev.grid_y);
            uniq.emplace(c.x, c.y);
            rows.insert(c.y);
            if (c.x == 0 || c.x == dev.grid_x - 1) {
                ++west_or_east;
            }
        }
        CHECK(uniq.size() == 24);
        CHECK(rows.size() == dev.grid_y);  // all 10 rows covered
        CHECK(west_or_east >= 16);         // majority on West/East edges, never a compact 8x8 rectangle
    }

    TEST_CASE("plan_dense_stream computes valid L1 CB budget and balanced non-multiple-of-8 nt") {
        const auto dev = p150a_device();

        // GDN in_proj_qkv: 2048 x 8192 (kt=64, nt=256)
        const auto p_qkv =
            plan_dense_stream(2048, 8192, dev, {}, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        CHECK(p_qkv.kt == 64);
        CHECK(p_qkv.nt == 256);
        CHECK(p_qkv.nt_per_bank == 32);
        CHECK(p_qkv.total_cores == 16);
        CHECK(p_qkv.blk_k > 0);
        CHECK(p_qkv.kt % p_qkv.blk_k == 0);
        CHECK(p_qkv.ring_depth >= 3);
        CHECK(p_qkv.ring_depth <= 6);
        CHECK(p_qkv.cb_bytes <= dev.l1_available_bytes);

        // GR down_inject: 8192 x 288 (kt=256, nt=9, non-multiple-of-8!)
        DenseStreamConfig cfg_gr;
        cfg_gr.fidelity = tt::tt_metal::MathFidelity::HiFi4;
        const auto p_gr =
            plan_dense_stream(8192, 288, dev, cfg_gr, DataType::FLOAT32, DataType::BFLOAT16, DataType::FLOAT32);
        CHECK(p_gr.kt == 256);
        CHECK(p_gr.nt == 9);
        CHECK(p_gr.nt_per_bank == 2);
        CHECK(p_gr.n_padded == 16 * 32);
        CHECK(p_gr.cb_bytes <= dev.l1_available_bytes);
        // Every output tile 0..8 is owned by exactly one core; padded slots are never assigned.
        std::vector<int> owned(9, 0);
        for (std::size_t c = 0; c < p_gr.total_cores; ++c) {
            for (std::uint32_t n = p_gr.core_n_start[c]; n < p_gr.core_n_end[c]; ++n) {
                const std::uint32_t g = p_gr.core_out_tile_base[c] + n;
                REQUIRE(g < 9);
                owned[g]++;
            }
        }
        for (int cnt : owned) {
            CHECK(cnt == 1);
        }
    }

    TEST_CASE("plan_dense_stream validates arguments and Q8Code extension point") {
        const auto dev = p150a_device();
        CHECK_THROWS_AS(plan_dense_stream(2040, 8192, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_dense_stream(2048, 8190, dev), std::invalid_argument);

        DenseStreamConfig bad_m;
        bad_m.m_live = 0;
        CHECK_THROWS_AS(plan_dense_stream(2048, 4096, dev, bad_m), std::invalid_argument);
        bad_m.m_live = 33;
        CHECK_THROWS_AS(plan_dense_stream(2048, 4096, dev, bad_m), std::invalid_argument);

        // Q8Code validates geometry in planner (same 1088 B tile footprint as bfp8_b)
        DenseStreamConfig q8_cfg;
        q8_cfg.weight_format = WeightFormat::Q8Code;
        const auto p_q8 =
            plan_dense_stream(2048, 4096, dev, q8_cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16);
        CHECK(p_q8.weight_format == WeightFormat::Q8Code);
        CHECK(p_q8.cb_bytes <= dev.l1_available_bytes);

        // Adversarial large group_k_tiles must not overflow uint32_t multiplication to 0 before modulo.
        DenseStreamConfig rot_overflow;
        rot_overflow.layout = DenseStreamLayout::RotatingBank;
        rot_overflow.group_k_tiles = 0x20000000U;  // 8 * 0x20000000 == 2^32 (0 in uint32_t)
        CHECK_THROWS_AS(plan_dense_stream(1024, 512, dev, rot_overflow), std::invalid_argument);
        std::vector<std::byte> dummy(64);
        CHECK_THROWS_AS(pack_rotating_bank_inplace(dummy, 64, 32, 16, 8, 0x20000000U, 1), std::invalid_argument);
    }

    TEST_CASE("pack_bank_local_nmajor_inplace round-trip and exact bank/offset mapping") {
        constexpr std::size_t tile_bytes = 64;
        constexpr std::uint32_t kt = 8;
        constexpr std::uint32_t nt = 16;
        constexpr std::uint32_t banks = 8;

        const auto orig = make_tagged_tiles(std::size_t{kt} * nt, tile_bytes);
        auto buf = orig;
        pack_bank_local_nmajor_inplace(buf, tile_bytes, kt, nt, banks);

        // Verify exact mapping: bank b, n_local in [0, 2), k in [0, 8)
        // sits at logical [nt_per_bank=2, banks*kt=64] index: n_local * (banks*kt) + b * kt + k.
        for (std::uint32_t b = 0; b < banks; ++b) {
            for (std::uint32_t nl = 0; nl < 2; ++nl) {
                const std::uint32_t n = b * 2 + nl;
                for (std::uint32_t k = 0; k < kt; ++k) {
                    const std::size_t dst = std::size_t{nl} * (banks * kt) + std::size_t{b} * kt + k;
                    const std::uint32_t expected_tag = k * nt + n + 1;
                    CHECK(read_tag(buf, dst, tile_bytes) == expected_tag);
                }
            }
        }

        unpack_bank_local_nmajor_inplace(buf, tile_bytes, kt, nt, banks);
        CHECK(buf == orig);
    }

    TEST_CASE("pack_bank_local_nmajor_inplace handles non-multiple-of-8 nt=9") {
        constexpr std::size_t tile_bytes = 64;
        constexpr std::uint32_t kt = 4;
        constexpr std::uint32_t nt = 9;
        constexpr std::uint32_t banks = 8;
        constexpr std::uint32_t nt_per_bank = 2;
        constexpr std::size_t total_tiles = std::size_t{kt} * banks * nt_per_bank;

        auto orig = make_tagged_tiles(std::size_t{kt} * nt, tile_bytes);
        orig.resize(total_tiles * tile_bytes, std::byte{0});
        auto buf = orig;
        pack_bank_local_nmajor_inplace(buf, tile_bytes, kt, nt, banks);

        // Bank 0 gets global n=0,1; banks 1..7 get global n=2..8 at n_local=0 and zero at n_local=1.
        for (std::uint32_t k = 0; k < kt; ++k) {
            CHECK(read_tag(buf, 0 * (banks * kt) + 0 * kt + k, tile_bytes) == k * nt + 0 + 1);
            CHECK(read_tag(buf, 1 * (banks * kt) + 0 * kt + k, tile_bytes) == k * nt + 1 + 1);
            for (std::uint32_t b = 1; b < banks; ++b) {
                const std::uint32_t n = 2 + (b - 1);
                CHECK(read_tag(buf, 0 * (banks * kt) + b * kt + k, tile_bytes) == k * nt + n + 1);
                CHECK(read_tag(buf, 1 * (banks * kt) + b * kt + k, tile_bytes) == 0);
            }
        }

        unpack_bank_local_nmajor_inplace(buf, tile_bytes, kt, nt, banks);
        CHECK(buf == orig);
    }

    TEST_CASE("pack_rotating_bank_inplace round-trip and exact bank-rotating mapping") {
        constexpr std::size_t tile_bytes = 64;
        constexpr std::uint32_t kt = 32;
        constexpr std::uint32_t nt = 14;  // last worker has 2 cols when cols_per_worker=4
        constexpr std::uint32_t banks = 8;
        constexpr std::uint32_t group_k = 4;
        constexpr std::uint32_t cols_per_worker = 4;

        const auto orig = make_tagged_tiles(std::size_t{kt} * nt, tile_bytes);
        auto buf = orig;
        pack_rotating_bank_inplace(buf, tile_bytes, kt, nt, banks, group_k, cols_per_worker);

        const std::uint32_t workers = (nt + cols_per_worker - 1) / cols_per_worker;
        const std::uint32_t pages_per_worker_per_bank = (kt / banks) * cols_per_worker;
        for (std::uint32_t w = 0; w < workers; ++w) {
            const std::uint32_t valid_cols = std::min(cols_per_worker, nt - w * cols_per_worker);
            for (std::uint32_t g = 0; g < kt / group_k; ++g) {
                const std::uint32_t bank = (w + g) % banks;
                const std::uint32_t bank_page = w * pages_per_worker_per_bank + (g / banks) * group_k * valid_cols;
                for (std::uint32_t h = 0; h < group_k; ++h) {
                    for (std::uint32_t c = 0; c < valid_cols; ++c) {
                        const std::size_t dst = bank + banks * (bank_page + h * valid_cols + c);
                        const std::uint32_t k = g * group_k + h;
                        const std::uint32_t n = w * cols_per_worker + c;
                        CHECK(read_tag(buf, dst, tile_bytes) == k * nt + n + 1);
                    }
                }
            }
        }

        unpack_rotating_bank_inplace(buf, tile_bytes, kt, nt, banks, group_k, cols_per_worker);
        CHECK(buf == orig);
    }

    TEST_CASE("dense_stream_row_mode and dense_stream_supported expose the row/layout/split matrix") {
        CHECK(dense_stream_row_mode(0) == DenseStreamRowMode::Decode);
        CHECK(dense_stream_row_mode(1) == DenseStreamRowMode::Decode);
        CHECK(dense_stream_row_mode(32) == DenseStreamRowMode::Decode);
        CHECK(dense_stream_row_mode(33) == DenseStreamRowMode::Chunk);
        CHECK(dense_stream_row_mode(64) == DenseStreamRowMode::Chunk);
        CHECK(dense_stream_row_mode(2048) == DenseStreamRowMode::Chunk);

        const DenseStreamConfig base;
        CHECK(dense_stream_supported(base, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 1));
        CHECK(dense_stream_supported(base, DataType::FLOAT32, DataType::BFLOAT8_B, DataType::FLOAT32, 32));
        CHECK(dense_stream_supported(base, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16, 64));
        CHECK_FALSE(dense_stream_supported(base, DataType::BFLOAT16, DataType::FLOAT32, DataType::BFLOAT16, 1));
        CHECK_FALSE(dense_stream_supported(base, DataType::BFLOAT4_B, DataType::BFLOAT16, DataType::BFLOAT16, 1));
        CHECK_FALSE(dense_stream_supported(base, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT8_B, 1));

        DenseStreamConfig chunk_bad = base;
        chunk_bad.split_k = 2;
        CHECK_FALSE(dense_stream_supported(chunk_bad, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 64));
        chunk_bad = base;
        chunk_bad.weight_format = WeightFormat::Bfp4B;
        CHECK_FALSE(dense_stream_supported(chunk_bad, DataType::BFLOAT16, DataType::BFLOAT4_B, DataType::BFLOAT16, 64));
        CHECK(dense_stream_supported(base, DataType::BFLOAT16, DataType::BFLOAT4_B, DataType::BFLOAT16, 32));
        chunk_bad = base;
        chunk_bad.layout = DenseStreamLayout::RotatingBank;
        CHECK_FALSE(dense_stream_supported(chunk_bad, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 64));
        CHECK(dense_stream_supported(chunk_bad, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 32));

        DenseStreamConfig decode_split = base;
        decode_split.split_k = 2;
        CHECK(dense_stream_supported(decode_split, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 32));
        decode_split.layout = DenseStreamLayout::RotatingBank;
        CHECK_FALSE(
            dense_stream_supported(decode_split, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 32));
        DenseStreamConfig decode_accum = base;
        decode_accum.accum_k_block = 4;
        CHECK(dense_stream_supported(decode_accum, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 32));
        decode_accum.layout = DenseStreamLayout::RotatingBank;
        CHECK_FALSE(
            dense_stream_supported(decode_accum, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 32));

        DenseStreamConfig bad_noc = base;
        bad_noc.reader_noc = 0;
        bad_noc.writer_noc = 0;
        CHECK_FALSE(dense_stream_supported(bad_noc, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 1));
        bad_noc.writer_noc = 2;
        CHECK_FALSE(dense_stream_supported(bad_noc, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 1));

        DenseStreamConfig q8 = base;
        q8.weight_format = WeightFormat::Q8Code;
        CHECK_FALSE(dense_stream_supported(q8, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16, 1));

        // Capability query and planner agree on the shared config validation.
        const auto dev = p150a_device();
        DenseStreamConfig bad_pair = base;
        bad_pair.split_k = 2;
        bad_pair.accum_k_block = 4;
        CHECK_FALSE(dense_stream_supported(bad_pair, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 32));
        CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, bad_pair), std::invalid_argument);

        DenseStreamConfig chunk_accum = base;
        chunk_accum.accum_k_block = 4;
        CHECK_FALSE(
            dense_stream_supported(chunk_accum, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 64));
        CHECK_THROWS_AS(
            plan_dense_stream(
                512, 512, dev, chunk_accum, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 64),
            std::invalid_argument);

        for (const std::uint32_t rd : {1U, 9U}) {
            DenseStreamConfig bad_ring = base;
            bad_ring.ring_depth = rd;
            CHECK_FALSE(
                dense_stream_supported(bad_ring, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 32));
            CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, bad_ring), std::invalid_argument);
        }

        DenseStreamConfig rot_group = base;
        rot_group.layout = DenseStreamLayout::RotatingBank;
        rot_group.group_k_tiles = 0;
        CHECK_FALSE(dense_stream_supported(rot_group, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 32));
        CHECK_THROWS_AS(plan_dense_stream(1024, 512, dev, rot_group), std::invalid_argument);

        for (auto mutate : {0, 1, 2}) {
            DenseStreamConfig split_knob = base;
            split_knob.split_k = 2;
            if (mutate == 0) {
                split_knob.blk_k = 1;
            } else if (mutate == 1) {
                split_knob.ring_depth = 4;
            } else {
                split_knob.use_trid_ring = true;
            }
            CHECK_FALSE(
                dense_stream_supported(split_knob, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 32));
            CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, split_knob), std::invalid_argument);
        }
    }

    TEST_CASE("plan_dense_stream split-K tasks cover K once per output with one reducer and idle workers") {
        const auto dev = p150a_device();
        constexpr std::uint32_t K = 512;  // kt = 16
        constexpr std::uint32_t N = 288;  // nt = 9, nonuniform banks
        constexpr std::uint32_t nt = 9;
        constexpr std::uint32_t kt = 16;
        for (const std::uint32_t split_k : {1U, 2U, 3U, 4U}) {
            DenseStreamConfig cfg;
            cfg.split_k = split_k;
            const auto p = plan_dense_stream(K, N, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT32);
            REQUIRE(p.split_k == split_k);
            REQUIRE(p.row_mode == DenseStreamRowMode::Decode);
            CHECK(p.kt == kt);
            CHECK(p.nt == nt);
            CHECK(p.nt_per_bank == 2);
            CHECK(p.total_cores == 16);
            if (split_k > 1) {
                CHECK(p.split_tasks.size() == nt * split_k);
                std::vector<std::uint32_t> per_tile_tasks(nt, 0);
                std::vector<std::vector<std::uint32_t>> covered(nt, std::vector<std::uint32_t>(kt, 0));
                for (const auto& t : p.split_tasks) {
                    REQUIRE(t.global_n < nt);
                    const auto [valid_n, out_base] = detail::bank_n_range(nt, p.banks, t.bank);
                    CHECK(t.global_n == out_base + t.n_local);
                    CHECK(t.n_local < valid_n);  // padded columns are never assigned
                    REQUIRE(t.core < p.total_cores);
                    CHECK(t.reducer_core == p.reducer_core_index[t.global_n]);
                    CHECK(t.reducer_slot < p.core_recv_slots[t.reducer_core]);
                    CHECK(t.k_start < t.k_end);
                    CHECK(t.k_end <= kt);
                    for (std::uint32_t k = t.k_start; k < t.k_end; ++k) {
                        ++covered[t.global_n][k];
                    }
                    ++per_tile_tasks[t.global_n];
                }
                for (std::uint32_t gn = 0; gn < nt; ++gn) {
                    CHECK(per_tile_tasks[gn] == split_k);
                    for (std::uint32_t k = 0; k < kt; ++k) {
                        CHECK(covered[gn][k] == 1);
                    }
                }
            } else {
                CHECK(p.split_tasks.empty());  // unsplit decode never builds the split-K task table
            }

            std::vector<std::uint32_t> reduce_count(nt, 0);
            std::uint32_t idle_cores = 0;
            std::uint32_t max_recv_slots = 0;
            for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                REQUIRE(p.core_task_begin[cid] <= p.core_task_end[cid]);
                for (std::uint32_t i = p.core_task_begin[cid]; i < p.core_task_end[cid]; ++i) {
                    CHECK(p.split_tasks[i].core == cid);
                }
                if (split_k > 1 ? (p.core_task_begin[cid] == p.core_task_end[cid]) : p.core_reduce_n[cid].empty()) {
                    ++idle_cores;
                }
                CHECK(p.core_recv_slots[cid] == p.core_reduce_n[cid].size() * split_k);
                max_recv_slots = std::max(max_recv_slots, p.core_recv_slots[cid]);
                for (const std::uint32_t gn : p.core_reduce_n[cid]) {
                    CHECK(p.reducer_core_index[gn] == cid);
                    CHECK(p.reducer_cores[gn] == p.cores[cid]);
                    ++reduce_count[gn];
                }
            }
            for (std::uint32_t gn = 0; gn < nt; ++gn) {
                CHECK(reduce_count[gn] == 1);  // every output tile has exactly one final writer
            }
            // N=288 with nt=9: banks 1..7 have one valid tile; split_k=1 leaves their second worker idle.
            if (split_k == 1) {
                CHECK(idle_cores == 7);
            } else {
                CHECK(idle_cores == 0);
            }

            const std::uint32_t max_task_len = (kt + split_k - 1) / split_k;
            CHECK(p.cb_in0 == std::uint64_t{kt} * 2048);
            CHECK(p.cb_out == 4ULL * 4096);
            CHECK(p.cb_part == (split_k == 1 ? 0ULL : 4096ULL));
            CHECK(p.cb_recv == (split_k == 1 ? 0ULL : std::uint64_t{max_recv_slots} * 4096));
            if (split_k > 1) {
                CHECK(p.blk_k == max_task_len);
                CHECK(p.ring_depth == 1);
                CHECK_FALSE(p.use_trid_ring);
            }
            CHECK(p.cb_bytes == p.cb_in0 + p.cb_w + p.cb_part + p.cb_recv + p.cb_out);
            CHECK(p.cb_bytes <= dev.l1_available_bytes);
        }
    }

    TEST_CASE("split-K reducer ownership matches L1-sharded output shards") {
        const auto dev = p150a_device();
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t N = 1024;  // nt = 32, 16 cores -> 2 tiles per shard
        DenseStreamConfig cfg;
        cfg.split_k = 3;
        const auto p = plan_dense_stream(K, N, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        REQUIRE(p.nt == 32);
        REQUIRE(p.nt % p.total_cores == 0);
        const auto mc = output_l1_memory_config(p);
        CHECK(mc.memory_layout() == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED);
        const std::uint32_t per_shard = p.nt / p.total_cores;
        for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
            const std::uint32_t shard_start = cid * per_shard;
            REQUIRE(p.core_reduce_n[cid].size() == per_shard);
            for (std::uint32_t i = 0; i < per_shard; ++i) {
                CHECK(p.core_reduce_n[cid][i] == shard_start + i);
                CHECK(p.reducer_core_index[shard_start + i] == cid);
            }
        }
    }

    TEST_CASE("plan_dense_stream validates split-K, K-block, NoC, chunk and L1 limits") {
        const auto dev = p150a_device();

        DenseStreamConfig cfg;
        cfg.split_k = 0;
        CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, cfg), std::invalid_argument);
        cfg.split_k = 5;  // kt = 4 for K = 128
        CHECK_THROWS_AS(plan_dense_stream(128, 512, dev, cfg), std::invalid_argument);

        cfg = {};
        cfg.schedule = DenseStreamSchedule::TwoReaders;
        CHECK_THROWS_AS(plan_dense_stream(4096, 2048, dev, cfg), std::invalid_argument);
        cfg.accum_k_block = 4;
        cfg.cores_per_bank = 4;
        const auto rotated = plan_dense_stream(4096, 2048, dev, cfg);
        CHECK(rotated.cb_part == 0);
        CHECK_FALSE(rotated.stream_x);
        CHECK(rotated.core_k_start.at(1) == 0);
        CHECK(rotated.core_k_start.at(2) == 8);
        CHECK(rotated.core_k_start.at(31) == 120);
        cfg.cores_per_bank = 8;
        CHECK(plan_dense_stream(4096, 2048, dev, cfg).stream_x);
        CHECK_THROWS_AS(plan_dense_stream(4096, 2016, dev, cfg), std::invalid_argument);
        cfg.cores_per_bank = 3;
        CHECK_THROWS_AS(plan_dense_stream(4096, 2048, dev, cfg), std::invalid_argument);
        cfg.schedule = DenseStreamSchedule::Ascending;
        CHECK(plan_dense_stream(2048, 8192, dev, cfg).core_k_start.back() == 0);
        cfg = {};
        cfg.accum_k_block = 3;  // kt = 16 not divisible by 3
        CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, cfg), std::invalid_argument);
        cfg.accum_k_block = 8;
        {
            const auto p =
                plan_dense_stream(512, 512, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
            CHECK(p.accum_k_block == 8);
            CHECK(p.cb_part == 4096);
        }
        cfg.accum_k_block = 16;  // one block: no cross-block partial needed
        {
            const auto p =
                plan_dense_stream(512, 512, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
            CHECK(p.cb_part == 0);
        }
        cfg.accum_k_block = 1;
        cfg.split_k = 2;
        CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, cfg), std::invalid_argument);

        cfg = {};
        cfg.reader_noc = 2;
        CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, cfg), std::invalid_argument);
        cfg.reader_noc = 0;
        cfg.writer_noc = 2;
        CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, cfg), std::invalid_argument);
        cfg.writer_noc = 0;
        CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, cfg), std::invalid_argument);
        cfg.writer_noc = 1;
        cfg.reader_noc = 1;
        cfg.writer_noc = 0;
        {
            const auto p =
                plan_dense_stream(512, 512, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
            CHECK(p.reader_noc == 1);
            CHECK(p.writer_noc == 0);
        }

        cfg = {};
        cfg.layout = DenseStreamLayout::RotatingBank;
        cfg.split_k = 2;
        CHECK_THROWS_AS(plan_dense_stream(1024, 512, dev, cfg), std::invalid_argument);
        cfg.split_k = 1;
        cfg.accum_k_block = 4;
        CHECK_THROWS_AS(plan_dense_stream(1024, 512, dev, cfg), std::invalid_argument);

        cfg = {};
        cfg.weight_format = WeightFormat::Bfp4B;
        CHECK_THROWS_AS(
            plan_dense_stream(512, 512, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT4_B, DataType::BFLOAT16, 64),
            std::invalid_argument);
        cfg = {};
        cfg.split_k = 2;
        CHECK_THROWS_AS(
            plan_dense_stream(512, 512, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 64),
            std::invalid_argument);
        cfg = {};
        cfg.layout = DenseStreamLayout::RotatingBank;
        CHECK_THROWS_AS(
            plan_dense_stream(1024, 512, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 64),
            std::invalid_argument);

        cfg = {};
        cfg.weight_format = WeightFormat::Bf16;
        CHECK_THROWS_AS(
            plan_dense_stream(512, 512, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16),
            std::invalid_argument);

        // Insufficient L1 on both unsplit and split-K paths.
        auto small = dev;
        small.l1_available_bytes = 64ULL << 10;
        cfg = {};
        CHECK_THROWS_AS(plan_dense_stream(2048, 8192, small, cfg), std::invalid_argument);
        cfg.split_k = 2;
        CHECK_THROWS_AS(plan_dense_stream(2048, 256, small, cfg), std::invalid_argument);

        // Split-K rejects the unsplit tuning knobs instead of silently ignoring them.
        cfg = {};
        cfg.split_k = 2;
        cfg.blk_k = 1;
        CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, cfg), std::invalid_argument);
        cfg.blk_k = 0;
        cfg.ring_depth = 4;
        CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, cfg), std::invalid_argument);
        cfg.ring_depth = 0;
        cfg.use_trid_ring = true;
        CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, cfg), std::invalid_argument);

        // Unsplit ring_depth range and RotatingBank group_k_tiles are validated before launch.
        cfg = {};
        cfg.ring_depth = 1;
        CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, cfg), std::invalid_argument);
        cfg.ring_depth = 9;
        CHECK_THROWS_AS(plan_dense_stream(512, 512, dev, cfg), std::invalid_argument);
        cfg = {};
        cfg.layout = DenseStreamLayout::RotatingBank;
        cfg.group_k_tiles = 0;
        CHECK_THROWS_AS(plan_dense_stream(1024, 512, dev, cfg), std::invalid_argument);

        // Chunk row mode records the actual row extent, 2D-multicast tiling, L1 CB budget, and zero DRAM scratch.
        cfg = {};
        const auto chunk =
            plan_dense_stream(512, 512, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 2048);
        CHECK(chunk.row_mode == DenseStreamRowMode::Chunk);
        CHECK(chunk.rows == 2048);
        CHECK(chunk.tile_rows == 64);
        CHECK(chunk.scratch_bytes == 0);
        CHECK(chunk.cb_bytes > 0);
        CHECK(chunk.cb_bytes <= dev.l1_available_bytes);
        CHECK(chunk.chunk_grid_x > 0);
        CHECK(chunk.chunk_grid_y > 0);
        CHECK(chunk.chunk_per_core_m % chunk.chunk_out_block_h == 0);
        CHECK(chunk.chunk_per_core_n % chunk.chunk_out_block_w == 0);
        CHECK(chunk.chunk_out_block_h % chunk.chunk_subblock_h == 0);
        CHECK(chunk.chunk_out_block_w % chunk.chunk_subblock_w == 0);
        CHECK(chunk.chunk_subblock_h * chunk.chunk_subblock_w <= 4);

        // K = 24,576 (kt = 768) BF16 would need 1.5 MiB for decode cb_in0, but Chunk streams K blocks in L1.
        const auto big_chunk =
            plan_dense_stream(24576, 512, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 2048);
        CHECK(big_chunk.row_mode == DenseStreamRowMode::Chunk);
        CHECK(big_chunk.cb_bytes > 0);
        CHECK(big_chunk.cb_bytes <= dev.l1_available_bytes);
        CHECK(big_chunk.scratch_bytes == 0);
        const auto fp32_chunk =
            plan_dense_stream(12288, 512, dev, cfg, DataType::FLOAT32, DataType::BFLOAT16, DataType::FLOAT32, 64);
        CHECK(fp32_chunk.row_mode == DenseStreamRowMode::Chunk);
        CHECK(fp32_chunk.cb_bytes > 0);
        CHECK(fp32_chunk.cb_bytes <= dev.l1_available_bytes);
        CHECK(fp32_chunk.scratch_bytes == 0);

        // GDN & SharedExpert chunk shapes at R = 64, 2048, 4096 (bfp8_b and bf16) plus non-divisible nt = 9.
        struct ChunkShape {
            std::uint32_t k, n, rows;
            DataType x_dt, w_dt, out_dt;
            std::uint32_t want_ibw;
        };
        const ChunkShape shapes[] = {
            {2048, 8192, 2048, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16, 1},
            {2048, 4096, 2048, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16, 1},
            {4096, 2048, 2048, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16, 1},
            {2048, 512, 2048, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16, 1},
            {512, 2048, 2048, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16, 1},
            {2048, 8192, 4096, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 1},
            {2048, 512, 4096, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16, 1},
            {2048, 8192, 64, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16, 2},  // narrow: 8192/64 > 8
            {8192, 288, 2048, DataType::FLOAT32, DataType::BFLOAT16, DataType::FLOAT32, 1},    // nt = 9
            {12288, 2048, 2048, DataType::FLOAT32, DataType::BFLOAT16, DataType::FLOAT32, 1},  // large K
        };
        for (const auto& s : shapes) {
            CAPTURE(s.k);
            CAPTURE(s.n);
            CAPTURE(s.rows);
            const auto p = plan_dense_stream(s.k, s.n, dev, cfg, s.x_dt, s.w_dt, s.out_dt, s.rows);
            CHECK(p.row_mode == DenseStreamRowMode::Chunk);
            CHECK(p.scratch_bytes == 0);
            CHECK(p.cb_bytes > 0);
            CHECK(p.cb_bytes <= dev.l1_available_bytes);
            CHECK(p.chunk_grid_x <= dev.grid_x);
            CHECK(p.chunk_grid_y <= dev.grid_y);
            CHECK(p.chunk_grid_x * p.chunk_per_core_n >= p.nt);
            CHECK(p.chunk_grid_y * p.chunk_per_core_m >= p.tile_rows);
            CHECK(p.chunk_per_core_m % p.chunk_out_block_h == 0);
            CHECK(p.chunk_per_core_n % p.chunk_out_block_w == 0);
            CHECK(p.chunk_out_block_h % p.chunk_subblock_h == 0);
            CHECK(p.chunk_out_block_w % p.chunk_subblock_w == 0);
            CHECK(p.chunk_subblock_h * p.chunk_subblock_w <= 4);
            CHECK(p.chunk_in0_block_w == s.want_ibw);
            CHECK(p.kt % p.chunk_in0_block_w == 0);
        }

        // Chunk rows reject matched K-block accumulation instead of silently ignoring it.
        cfg = {};
        cfg.accum_k_block = 4;
        CHECK_THROWS_AS(
            plan_dense_stream(512, 512, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 64),
            std::invalid_argument);
        cfg = {};
        const auto decode =
            plan_dense_stream(512, 512, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 32);
        CHECK(decode.row_mode == DenseStreamRowMode::Decode);
        CHECK(decode.tile_rows == 1);
        CHECK(decode.scratch_bytes == 0);
    }

    TEST_CASE("validate_dense_stream_weight_shape checks packed layouts and rejects malformed shards") {
        const auto dev = p150a_device();
        constexpr std::uint32_t K = 256;
        constexpr std::uint32_t N = 288;  // nt = 9, nt_per_bank = 2
        DenseStreamConfig nmajor;
        validate_dense_stream_weight_shape(nmajor, K, N, dev, DataType::BFLOAT16, 64, 8 * K);
        CHECK_THROWS_AS(
            validate_dense_stream_weight_shape(nmajor, K, N, dev, DataType::BFLOAT16, 96, 8 * K),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_dense_stream_weight_shape(nmajor, K, N, dev, DataType::BFLOAT16, 64, 7 * K),
            std::invalid_argument);
        CHECK_THROWS_AS(
            validate_dense_stream_weight_shape(nmajor, K, N, dev, DataType::FLOAT32, 64, 8 * K), std::invalid_argument);
        // Chunk packed shape matches the decode packed shape for BF16 and BFP8_b.
        validate_dense_stream_weight_shape(nmajor, K, N, dev, DataType::BFLOAT16, 64, 8 * K, 64);
        validate_dense_stream_weight_shape(nmajor, K, N, dev, DataType::BFLOAT8_B, 64, 8 * K, 2048);
        // Chunk rejects BFP4_b and RotatingBank before launch.
        CHECK_THROWS_AS(
            validate_dense_stream_weight_shape(nmajor, K, N, dev, DataType::BFLOAT4_B, 64, 8 * K, 64),
            std::invalid_argument);
        constexpr std::uint32_t KR = 1024;  // kt = 32, divisible by banks * group_k_tiles
        DenseStreamConfig rot;
        rot.layout = DenseStreamLayout::RotatingBank;
        validate_dense_stream_weight_shape(rot, KR, N, dev, DataType::BFLOAT16, KR, N);
        CHECK_THROWS_AS(
            validate_dense_stream_weight_shape(rot, KR, N, dev, DataType::BFLOAT16, N, KR), std::invalid_argument);
        CHECK_THROWS_AS(
            validate_dense_stream_weight_shape(rot, KR, N, dev, DataType::BFLOAT16, KR, N, 64), std::invalid_argument);
        DenseStreamConfig q8;
        q8.weight_format = WeightFormat::Q8Code;
        validate_dense_stream_weight_shape(q8, K, N, dev, DataType::BFLOAT8_B, 64, 8 * K);
    }

    TEST_CASE("input_width_sharded_l1_memory_config matches qsa_out_gate on Direct16c and validates kt divisibility") {
        const auto dev = p150a_device();
        DenseStreamConfig cfg;
        cfg.placement = DenseStreamPlacement::Direct16c;
        cfg.fidelity = tt::tt_metal::MathFidelity::HiFi2;
        const auto plan =
            plan_dense_stream(4096, 2048, dev, cfg, DataType::FLOAT32, DataType::BFLOAT8_B, DataType::BFLOAT16);
        const auto mc = input_width_sharded_l1_memory_config(plan);
        CHECK(mc == qsa_out_gate_l1_memory_config(dev));
        CHECK(mc.buffer_type() == tt::tt_metal::BufferType::L1);
        CHECK(mc.memory_layout() == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED);
        REQUIRE(mc.shard_spec().has_value());
        CHECK(mc.shard_spec()->shape == std::array<std::uint32_t, 2>{32U, 256U});
        CHECK(mc.shard_spec()->orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);

        // kt = 8 is not divisible by total_cores = 16.
        const auto bad_plan =
            plan_dense_stream(256, 2048, dev, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16);
        CHECK_THROWS_AS(input_width_sharded_l1_memory_config(bad_plan), std::invalid_argument);
    }
}

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::HostBuffer;
using tt::tt_metal::Layout;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;
using ttnn::Tensor;

std::vector<float> make_random_floats(std::size_t n, std::uint32_t seed, float scale = 0.25F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, scale);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

Tensor upload_tile_tensor(
    ttnn::MeshDevice& dev,
    const std::vector<float>& vals,
    std::uint32_t rows,
    std::uint32_t cols,
    DataType dt,
    const MemoryConfig& mc = MemoryConfig{}) {
    const TensorSpec fp32_spec(
        ttnn::Shape({1, 1, rows, cols}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{}));
    Tensor t = Tensor::from_vector(vals, fp32_spec, &dev);
    if (dt != DataType::FLOAT32) {
        t = ttnn::typecast(t, dt);
    }
    if (mc != MemoryConfig{}) {
        t = ttnn::to_memory_config(t, mc);
    }
    return t;
}

std::vector<float> read_row_major_fp32(const Tensor& t) {
    Tensor rm = ttnn::to_layout(ttnn::typecast(t, DataType::FLOAT32), Layout::ROW_MAJOR);
    return rm.to_vector<float>();
}

// Extracts raw tile bytes from a device TILE tensor in any dtype (bf16, bfp8_b, bfp4_b).
std::vector<std::byte> extract_raw_tile_bytes(const Tensor& dev_tile_tensor) {
    const Tensor cpu_t = dev_tile_tensor.cpu();
    if (dev_tile_tensor.dtype() == DataType::BFLOAT16) {
        const auto span = tt::tt_metal::host_buffer::get_as<bfloat16>(cpu_t);
        const auto bytes = std::as_bytes(span);
        return std::vector<std::byte>(bytes.begin(), bytes.end());
    }
    const auto span = tt::tt_metal::host_buffer::get_as<std::uint32_t>(cpu_t);
    const auto bytes = std::as_bytes(span);
    return std::vector<std::byte>(bytes.begin(), bytes.end());
}

// Uploads raw tile bytes into a device TILE tensor with the given logical shape, dtype, and memory config.
Tensor upload_raw_tile_bytes(
    ttnn::MeshDevice& dev,
    std::vector<std::byte> raw_bytes,
    const ttnn::Shape& shape,
    DataType dt,
    const MemoryConfig& mc) {
    const TensorSpec spec(shape, TensorLayout(dt, PageConfig(Layout::TILE), mc));
    if (dt == DataType::BFLOAT16) {
        std::vector<bfloat16> typed(raw_bytes.size() / sizeof(bfloat16));
        std::memcpy(typed.data(), raw_bytes.data(), raw_bytes.size());
        return Tensor(HostBuffer(std::move(typed)), spec).to_device(&dev, mc);
    }
    // BFLOAT8_B and BFLOAT4_B store packed uint32_t words.
    std::vector<std::uint32_t> typed(raw_bytes.size() / sizeof(std::uint32_t));
    std::memcpy(typed.data(), raw_bytes.data(), raw_bytes.size());
    return Tensor(HostBuffer(std::move(typed)), spec).to_device(&dev, mc);
}

// Packs an interleaved [K, N] device weight into BankLocalNMajor WIDTH_SHARDED DRAM using the in-place packer.
Tensor pack_device_weight_nmajor(ttnn::MeshDevice& dev, const Tensor& w_interleaved, const DenseStreamPlan& plan) {
    const std::size_t tile_bytes = detail::dense_stream_tile_bytes(w_interleaved.dtype());
    std::vector<std::byte> raw = extract_raw_tile_bytes(w_interleaved);
    const std::size_t target_tiles = std::size_t{plan.kt} * plan.banks * plan.nt_per_bank;
    raw.resize(target_tiles * tile_bytes, std::byte{0});
    pack_bank_local_nmajor_inplace(raw, tile_bytes, plan.kt, plan.nt, plan.banks);
    const MemoryConfig w_mc = weight_memory_config(plan, dev);
    const ttnn::Shape packed_shape({1, 1, plan.nt_per_bank * 32U, plan.banks * plan.k});
    return upload_raw_tile_bytes(dev, std::move(raw), packed_shape, w_interleaved.dtype(), w_mc);
}

// Independent host FP64 matmul reference on rows [0, m_live).
std::vector<float> host_matmul_ref(
    const std::vector<float>& x, const std::vector<float>& w, std::uint32_t m_live, std::uint32_t k, std::uint32_t n) {
    std::vector<float> y(std::size_t{m_live} * n, 0.0F);
    for (std::uint32_t r = 0; r < m_live; ++r) {
        for (std::uint32_t c = 0; c < n; ++c) {
            double acc = 0.0;
            for (std::uint32_t i = 0; i < k; ++i) {
                acc += static_cast<double>(x[std::size_t{r} * k + i]) * static_cast<double>(w[std::size_t{i} * n + c]);
            }
            y[std::size_t{r} * n + c] = static_cast<float>(acc);
        }
    }
    return y;
}

double rel_l2_rows(
    const std::vector<float>& got, const std::vector<float>& ref, std::uint32_t m_live, std::uint32_t n) {
    double num = 0.0;
    double den = 0.0;
    for (std::uint32_t r = 0; r < m_live; ++r) {
        for (std::uint32_t c = 0; c < n; ++c) {
            const std::size_t idx = std::size_t{r} * n + c;
            const double d = static_cast<double>(got[idx]) - static_cast<double>(ref[idx]);
            num += d * d;
            den += static_cast<double>(ref[idx]) * static_cast<double>(ref[idx]);
        }
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Swaps the first two 32-row K tile blocks of an interleaved row-major [K, N] weight.
std::vector<float> swap_k_tiles(const std::vector<float>& w, std::uint32_t k, std::uint32_t n) {
    std::vector<float> out = w;
    for (std::uint32_t r = 0; r < 32U; ++r) {
        for (std::uint32_t c = 0; c < n; ++c) {
            out[std::size_t{r} * n + c] = w[std::size_t{r + 32U} * n + c];
            out[std::size_t{r + 32U} * n + c] = w[std::size_t{r} * n + c];
        }
    }
    (void)k;
    return out;
}

// Explicit one-row ttnn::matmul program config with K blocks of `block` tiles (the matched-K-blocking reference).
ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig one_row_config(
    ttnn::MeshDevice& dev, std::uint32_t block) {
    return ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig{
        .compute_with_storage_grid_size = dev.compute_with_storage_grid_size(),
        .in0_block_w = block,
        .out_subblock_h = 1,
        .out_subblock_w = 1,
        .out_block_h = 1,
        .out_block_w = 1,
        .per_core_M = 1,
        .per_core_N = 1,
        .fuse_batch = true,
        .fused_activation = std::nullopt,
        .mcast_in0 = true,
        .hop_cores = {}};
}

Tensor matched_block_matmul(
    ttnn::MeshDevice& dev,
    const Tensor& x,
    const Tensor& w_interleaved,
    DataType out_dt,
    tt::tt_metal::MathFidelity fid,
    std::uint32_t block) {
    const auto& w_shape = w_interleaved.logical_shape();
    const std::uint32_t rows = x.logical_shape()[-2];
    const std::uint32_t n = w_shape[-1];
    Tensor out = ttnn::zeros(ttnn::Shape({1, 1, rows, n}), out_dt, Layout::TILE, std::ref(dev));
    const std::optional<ttnn::operations::matmul::MatmulProgramConfig> pc = one_row_config(dev, block);
    ttnn::matmul(
        x,
        w_interleaved,
        false,
        false,
        std::nullopt,
        out_dt,
        pc,
        std::nullopt,
        ttiom::dense::matmul_config(fid),
        std::nullopt,
        std::nullopt,
        out);
    return out;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("nmajor BF16 HiFi4 matches ttnn::matmul across M_live=1..4") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t N = 512;

        const auto x_vals = make_random_floats(32 * K, 101);
        const auto w_vals = make_random_floats(K * N, 202);
        const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

        DenseStreamConfig cfg;
        cfg.layout = DenseStreamLayout::BankLocalNMajor;
        cfg.placement = DenseStreamPlacement::Direct16c;
        cfg.fidelity = MathFidelity::HiFi4;

        const auto plan =
            plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);

        const Tensor ref_out = ttnn::linear(
            x,
            w_inter,
            std::nullopt,
            false,
            false,
            MemoryConfig{},
            DataType::BFLOAT16,
            std::nullopt,
            std::nullopt,
            ttiom::dense::matmul_config(MathFidelity::HiFi4));
        const auto ref_vals = read_row_major_fp32(ref_out);

        for (const std::uint32_t m_live : {1U, 2U, 3U, 4U, 6U, 8U, 16U}) {
            cfg.m_live = m_live;
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            dense_stream(x, w_packed, out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto got_vals = read_row_major_fp32(out);
            const double err = rel_l2_rows(got_vals, ref_vals, m_live, N);
            CHECK(err < 1e-3);
        }
    }

    TEST_CASE("nmajor bfp8_b and bfp4_b across HiFi4/HiFi2/LoFi match host FP64 dequantized reference") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t N = 512;

        const auto x_vals = make_random_floats(32 * K, 303);
        const auto w_vals = make_random_floats(K * N, 404);
        const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
        const auto x_deq = read_row_major_fp32(x);

        struct FormatCase {
            DataType w_dt;
            MathFidelity fid;
            double max_rel_l2;
        };
        const std::vector<FormatCase> cases = {
            {DataType::BFLOAT8_B, MathFidelity::HiFi4, 5e-3},
            {DataType::BFLOAT8_B, MathFidelity::HiFi2, 6e-3},
            {DataType::BFLOAT8_B, MathFidelity::LoFi, 3e-2},  // 5-bit srcB mantissa in LoFi (~2^-5)
            {DataType::BFLOAT4_B, MathFidelity::HiFi4, 1e-2},
            {DataType::BFLOAT4_B, MathFidelity::LoFi, 3.5e-2},
        };

        for (const auto& tc : cases) {
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, tc.w_dt);
            const auto w_deq = read_row_major_fp32(w_inter);
            const auto ref = host_matmul_ref(x_deq, w_deq, 4, K, N);

            DenseStreamConfig cfg;
            cfg.layout = DenseStreamLayout::BankLocalNMajor;
            cfg.placement = DenseStreamPlacement::Direct16c;
            cfg.fidelity = tc.fid;
            cfg.m_live = 4;

            const auto plan = plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, tc.w_dt, DataType::BFLOAT16);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));

            dense_stream(x, w_packed, out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto got = read_row_major_fp32(out);
            const double err = rel_l2_rows(got, ref, 4, N);
            CHECK(err < tc.max_rel_l2);
        }
    }

    TEST_CASE("nmajor L1-sharded zero-copy I/O, FP32 I/O, non-multiple-of-8 nt=9, and Spread10") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        // 1. L1-sharded zero-copy x and out on Direct16c (K=512, N=512).
        {
            constexpr std::uint32_t K = 512;
            constexpr std::uint32_t N = 512;
            const auto x_vals = make_random_floats(32 * K, 505);
            const auto w_vals = make_random_floats(K * N, 606);
            const Tensor x_inter = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

            DenseStreamConfig cfg;
            cfg.m_live = 1;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);

            // Replicate x across the 16 worker cores in L1 HEIGHT_SHARDED.
            std::vector<float> x_rep;
            x_rep.reserve(plan.total_cores * 32 * K);
            for (std::uint32_t c = 0; c < plan.total_cores; ++c) {
                x_rep.insert(x_rep.end(), x_vals.begin(), x_vals.end());
            }
            const Tensor x_sharded = upload_tile_tensor(
                dev, x_rep, plan.total_cores * 32, K, DataType::BFLOAT16, input_l1_memory_config(plan));
            Tensor out_sharded = ttnn::zeros(
                ttnn::Shape({1, 1, 32, N}),
                DataType::BFLOAT16,
                Layout::TILE,
                std::ref(dev),
                output_l1_memory_config(plan));

            dense_stream(x_sharded, w_packed, out_sharded, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const Tensor out_inter = ttnn::to_memory_config(out_sharded, MemoryConfig{});
            const auto got = read_row_major_fp32(out_inter);
            const auto ref = host_matmul_ref(read_row_major_fp32(x_inter), read_row_major_fp32(w_inter), 1, K, N);
            CHECK(rel_l2_rows(got, ref, 1, N) < 3e-3);  // BF16 output quantization floor (~2^-8 / sqrt(3))
        }

        // 2. Non-multiple-of-8 nt=9 (K=256, N=288), FP32 x and out, Spread10 placement.
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 288;  // nt = 9
            const auto x_vals = make_random_floats(32 * K, 707);
            const auto w_vals = make_random_floats(K * N, 808);
            const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::FLOAT32);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

            DenseStreamConfig cfg;
            cfg.placement = DenseStreamPlacement::Spread10;
            cfg.m_live = 2;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::FLOAT32, DataType::BFLOAT16, DataType::FLOAT32);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));

            dense_stream(x, w_packed, out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto got = read_row_major_fp32(out);
            const auto ref = host_matmul_ref(read_row_major_fp32(x), read_row_major_fp32(w_inter), 2, K, N);
            CHECK(rel_l2_rows(got, ref, 2, N) < 1e-3);
        }
    }

    TEST_CASE("nmajor short-job fresh-L1, repeated program-cache calls, trace replay, and M>32 fallback") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        // Short job K=128 (kt=4), fresh L1 first call + repeated calls + trace capture/replay.
        constexpr std::uint32_t K = 128;
        constexpr std::uint32_t N = 256;
        const auto x_vals = make_random_floats(32 * K, 909);
        const auto w_vals = make_random_floats(K * N, 1010);
        const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT8_B);

        DenseStreamConfig cfg;
        cfg.m_live = 1;
        cfg.use_trid_ring = true;  // planner must safely disable TRID on short job (chunks_per_n < ring_depth)
        const auto plan =
            plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16);
        CHECK_FALSE(plan.use_trid_ring);
        const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
        Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));

        const auto ref = host_matmul_ref(read_row_major_fp32(x), read_row_major_fp32(w_inter), 1, K, N);

        // First call (compile + execute).
        dense_stream(x, w_packed, out, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(rel_l2_rows(read_row_major_fp32(out), ref, 1, N) < 6e-3);

        // Second call (program cache hit) into a new output buffer.
        Tensor out2 = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        dense_stream(x, w_packed, out2, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(rel_l2_rows(read_row_major_fp32(out2), ref, 1, N) < 6e-3);

        // Trace capture + replay.
        Tensor out_tr = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        dense_stream(x, w_packed, out_tr, cfg);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
        ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
        ttnn::operations::trace::release_trace(&dev, tid);
        CHECK(rel_l2_rows(read_row_major_fp32(out_tr), ref, 1, N) < 6e-3);

        // Prefill M=64 (>32): unpacked INTERLEAVED fallback and packed BankLocalNMajor both succeed and match.
        const auto x64_vals = make_random_floats(64 * K, 1111);
        const Tensor x64 = upload_tile_tensor(dev, x64_vals, 64, K, DataType::BFLOAT16);
        Tensor out64 = ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        Tensor out64_unpacked =
            ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        dense_stream(x64, w_inter, out64_unpacked, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const auto ref64_vals = read_row_major_fp32(out64_unpacked);

        dense_stream(x64, w_packed, out64, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const auto got64_vals = read_row_major_fp32(out64);
        CHECK(got64_vals.size() == ref64_vals.size());
        CHECK(std::memcmp(got64_vals.data(), ref64_vals.data(), got64_vals.size() * sizeof(float)) == 0);

        // Chunk rejections: RotatingBank layout and Q8Code chunk are refused before launch.
        DenseStreamConfig rot_cfg = cfg;
        rot_cfg.layout = DenseStreamLayout::RotatingBank;
        CHECK_THROWS_AS(dense_stream(x64, w_packed, out64, rot_cfg), std::invalid_argument);
        DenseStreamConfig q8_chunk = cfg;
        q8_chunk.weight_format = WeightFormat::Q8Code;
        CHECK_THROWS_AS(dense_stream(x64, w_packed, out64, q8_chunk), std::invalid_argument);
    }

    TEST_CASE("nmajor active TRID-ring accuracy matches host reference") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        // K=512 (kt=16), blk_k=4, ring_depth=4 -> chunks_per_n=4 >= ring_depth -> TRID-ring active.
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t N = 512;
        const auto x_vals = make_random_floats(32 * K, 1616);
        const auto w_vals = make_random_floats(K * N, 1717);
        const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

        DenseStreamConfig cfg;
        cfg.layout = DenseStreamLayout::BankLocalNMajor;
        cfg.placement = DenseStreamPlacement::Direct16c;
        cfg.fidelity = MathFidelity::HiFi4;
        cfg.m_live = 2;
        cfg.blk_k = 4;
        cfg.ring_depth = 4;
        cfg.use_trid_ring = true;

        const auto plan =
            plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        REQUIRE(plan.use_trid_ring);
        REQUIRE(plan.chunks_per_n == 4);

        const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
        Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        dense_stream(x, w_packed, out, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

        const auto ref = host_matmul_ref(read_row_major_fp32(x), read_row_major_fp32(w_inter), 2, K, N);
        CHECK(rel_l2_rows(read_row_major_fp32(out), ref, 2, N) < 3e-3);

        // Repeat call (program cache hit) into a fresh output buffer.
        Tensor out2 = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        dense_stream(x, w_packed, out2, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(rel_l2_rows(read_row_major_fp32(out2), ref, 2, N) < 3e-3);
    }

    TEST_CASE("rotating bank layout (DST-only and FP32-partial paths) and Q8Code extension contract") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);

        auto pack_device_weight_rotating = [&](const Tensor& w_inter, const DenseStreamPlan& plan) -> Tensor {
            const std::size_t tile_bytes = detail::dense_stream_tile_bytes(w_inter.dtype());
            std::vector<std::byte> raw = extract_raw_tile_bytes(w_inter);
            pack_rotating_bank_inplace(
                raw, tile_bytes, plan.kt, plan.nt, plan.banks, plan.group_k_tiles, plan.cols_per_worker);
            return upload_raw_tile_bytes(
                dev, std::move(raw), w_inter.logical_shape(), w_inter.dtype(), weight_memory_config(plan, dev));
        };

        // 1. Small RotatingBank (K=1024, N=512 -> kt=32, nt=16, 16 cores -> cols_per_worker=1, USE_PART=0).
        {
            constexpr std::uint32_t K = 1024;
            constexpr std::uint32_t N = 512;
            const auto x_vals = make_random_floats(32 * K, 1212);
            const auto w_vals = make_random_floats(K * N, 1313);
            const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

            DenseStreamConfig cfg;
            cfg.layout = DenseStreamLayout::RotatingBank;
            cfg.placement = DenseStreamPlacement::Direct16c;
            cfg.fidelity = MathFidelity::HiFi4;
            cfg.m_live = 2;

            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
            CHECK(plan.cols_per_worker == 1);
            const Tensor w_rot = pack_device_weight_rotating(w_inter, plan);
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));

            dense_stream(x, w_rot, out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto ref = host_matmul_ref(read_row_major_fp32(x), read_row_major_fp32(w_inter), 2, K, N);
            CHECK(rel_l2_rows(read_row_major_fp32(out), ref, 2, N) < 3e-3);

            // Second call (program cache hit).
            Tensor out2 = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            dense_stream(x, w_rot, out2, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            CHECK(rel_l2_rows(read_row_major_fp32(out2), ref, 2, N) < 3e-3);
        }

        // 2. Wide RotatingBank (K=1024, N=4096 -> kt=32, nt=128, 16 cores -> cols_per_worker=8, USE_PART=1) in bfp8_b.
        {
            constexpr std::uint32_t K = 1024;
            constexpr std::uint32_t N = 4096;
            const auto x_vals = make_random_floats(32 * K, 1414);
            const auto w_vals = make_random_floats(K * N, 1515);
            const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT8_B);

            DenseStreamConfig cfg;
            cfg.layout = DenseStreamLayout::RotatingBank;
            cfg.placement = DenseStreamPlacement::Direct16c;
            cfg.fidelity = MathFidelity::HiFi2;
            cfg.m_live = 1;

            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16);
            CHECK(plan.cols_per_worker == 8);
            const Tensor w_rot = pack_device_weight_rotating(w_inter, plan);
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));

            dense_stream(x, w_rot, out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto ref = host_matmul_ref(read_row_major_fp32(x), read_row_major_fp32(w_inter), 1, K, N);
            CHECK(rel_l2_rows(read_row_major_fp32(out), ref, 1, N) < 6e-3);

            // Q8Code extension contract: validates geometry, rejects missing scales and deferred decode cleanly.
            DenseStreamConfig q8_cfg = cfg;
            q8_cfg.weight_format = WeightFormat::Q8Code;
            CHECK_THROWS_AS(dense_stream(x, w_rot, out, q8_cfg, std::nullopt), std::invalid_argument);
            CHECK_THROWS_AS(dense_stream(x, w_rot, out, q8_cfg, x), std::invalid_argument);
        }
    }

    TEST_CASE("dense_stream rejects invalid ranks, shapes, and sharded memory configs") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t N = 512;

        DenseStreamConfig d16_cfg;
        d16_cfg.layout = DenseStreamLayout::BankLocalNMajor;
        d16_cfg.placement = DenseStreamPlacement::Direct16c;
        d16_cfg.m_live = 1;
        const auto d16_plan =
            plan_dense_stream(K, N, info, d16_cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);

        DenseStreamConfig sp10_cfg = d16_cfg;
        sp10_cfg.placement = DenseStreamPlacement::Spread10;
        const auto sp10_plan =
            plan_dense_stream(K, N, info, sp10_cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);

        const Tensor x = ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor w_ok = ttnn::zeros(
            ttnn::Shape({1, 1, d16_plan.nt_per_bank * 32U, d16_plan.banks * K}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            weight_memory_config(d16_plan, dev));

        // 1. Rank < 2 rejected.
        const Tensor x_1d = ttnn::zeros(ttnn::Shape({K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(dense_stream(x_1d, w_ok, out, d16_cfg), std::invalid_argument);

        // 2. Non-unit leading batch dim rejected.
        const Tensor x_b2 = ttnn::zeros(ttnn::Shape({2, 1, 32, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(dense_stream(x_b2, w_ok, out, d16_cfg), std::invalid_argument);

        // 3. Mismatched out_shape[-2] (64 vs 32) rejected.
        const Tensor out_64 = ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(dense_stream(x, w_ok, out_64, d16_cfg), std::invalid_argument);

        // 4. Mismatched BankLocalNMajor weight shape / shard spec rejected (e.g. packed for N=256 passed for N=512).
        const auto small_plan =
            plan_dense_stream(K, 256, info, d16_cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
        const Tensor w_wrong_n = ttnn::zeros(
            ttnn::Shape({1, 1, small_plan.nt_per_bank * 32U, small_plan.banks * K}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            weight_memory_config(small_plan, dev));
        CHECK_THROWS_AS(dense_stream(x, w_wrong_n, out, d16_cfg), std::invalid_argument);

        // 5. Mismatched RotatingBank weight shape rejected.
        DenseStreamConfig rot_cfg;
        rot_cfg.layout = DenseStreamLayout::RotatingBank;
        const Tensor x_rot =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 1024}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor w_rot_wrong =
            ttnn::zeros(ttnn::Shape({1, 1, 1024, 256}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        CHECK_THROWS_AS(dense_stream(x_rot, w_rot_wrong, out, rot_cfg), std::invalid_argument);

        // 6. Mismatched x L1 shard grid (Spread10 tensor passed to Direct16c config) rejected.
        const Tensor x_sp10 = ttnn::zeros(
            ttnn::Shape({1, 1, sp10_plan.total_cores * 32U, K}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            input_l1_memory_config(sp10_plan));
        CHECK_THROWS_AS(dense_stream(x_sp10, w_ok, out, d16_cfg), std::invalid_argument);

        // 7. Unsupported sharded layout on x (L1 WIDTH_SHARDED) and out (L1 HEIGHT_SHARDED) rejected.
        const Tensor x_wsharded = ttnn::zeros(
            ttnn::Shape({1, 1, 32, K}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            output_l1_memory_config(d16_plan));
        CHECK_THROWS_AS(dense_stream(x_wsharded, w_ok, out, d16_cfg), std::invalid_argument);

        const Tensor out_hsharded = ttnn::zeros(
            ttnn::Shape({1, 1, d16_plan.total_cores * 32U, N}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            input_l1_memory_config(d16_plan));
        CHECK_THROWS_AS(dense_stream(x, w_ok, out_hsharded, d16_cfg), std::invalid_argument);

        // 8. Mismatched out L1 shard grid (Spread10 config with Direct16c output shard) rejected.
        const Tensor out_d16 = ttnn::zeros(
            ttnn::Shape({1, 1, 32, N}),
            DataType::BFLOAT16,
            Layout::TILE,
            std::ref(dev),
            output_l1_memory_config(d16_plan));
        CHECK_THROWS_AS(dense_stream(x, w_ok, out_d16, sp10_cfg), std::invalid_argument);
    }

    // Compile the four published shapes once per row mode and share packed weights across all modes.
    TEST_CASE("Exact mixer table preserves legacy bits through trace replay and packed prefill") {
        namespace ds = ttiom::dense::ds;
        using namespace ttiom::models::qwen4;
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr auto bf = DataType::BFLOAT16;
        constexpr auto fp = DataType::FLOAT32;
        constexpr auto fid = MathFidelity::HiFi4;
        for (unsigned site = 0; site < 4; ++site) {
            CAPTURE(site);
            const unsigned k = site < 2 ? 2048 : 4096;
            const unsigned n = site == 0 ? 8192 : site == 1 ? 4096 : 2048;
            const auto dt = site == 3 ? fp : bf;
            const auto out_dt = site < 2 ? bf : fp;
            const auto w = upload_tile_tensor(dev, make_random_floats(k * n, 532, 0.5F), k, n, bf);
            const auto p = ds::plan(k, n, 2, 1, ds::device_facts(dev), out_dt, bf, dt);
            const auto legacy = site ? ttnn::to_memory_config(w, ds::weight_memory_config(p, dev)) : w;
            DenseStreamKey key{
                .topology = {info.banks, info.grid_x, info.grid_y},
                .k = k,
                .n = n,
                .rows = 1,
                .io = {site == 2, false},
                .x_dtype = dt,
                .out_dtype = out_dt,
                .legacy_k_block = p.in0_block_w,
                .schedule = site ? DenseStreamSchedule::TwoReaders : DenseStreamSchedule::Ascending};
            const auto first = dense_stream_lookup(info, key);
            REQUIRE(first);
            REQUIRE(first->exact);
            const auto packed = pack_device_weight_nmajor(dev, w, first->exact->plan);
            for (unsigned live : {1U, 2U, 3U, 4U, 16U, 32U, 2048U}) {
                CAPTURE(live);
                const auto rows = std::max(live, 32U);
                key.rows = live;
                key.row_regime = live == 2048 ? DenseStreamRowRegime::Prefill : DenseStreamRowRegime::Decode;
                key.io.l1_input = site == 2 && live <= 4;
                const auto r = dense_stream_lookup(info, key);
                REQUIRE(r);
                REQUIRE(r->exact);
                auto x = upload_tile_tensor(dev, make_random_floats(rows * k, 533 + live, 0.5F), rows, k, dt);
                const auto shape = ttnn::Shape({1, 1, rows, n});
                auto out = ttnn::zeros(shape, out_dt, Layout::TILE, std::ref(dev));
                auto ref = ttnn::zeros(shape, out_dt, Layout::TILE, std::ref(dev));
                ds::Linear lin(dev, p, rows, fid, out_dt);
                const auto input = key.io.l1_input ? ttnn::to_memory_config(x, lin.x_memory_config()) : x;
                const auto run = [&] { dense_stream(input, packed, out, r->exact->config); };
                run();
                if (live == 32) {
                    const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
                    run();
                    ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
                    const auto changed = upload_tile_tensor(dev, make_random_floats(rows * k, 600, 0.5F), rows, k, dt);
                    ttnn::copy(changed, x);
                    ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
                    ttnn::operations::trace::release_trace(&dev, tid);
                }
                if (!site) {
                    ref = ttnn::linear(
                        x,
                        w,
                        std::nullopt,
                        false,
                        false,
                        MemoryConfig{},
                        bf,
                        std::nullopt,
                        std::nullopt,
                        ttiom::dense::matmul_config(fid));
                } else if (key.io.l1_input) {
                    lin.run_sharded(input, legacy, ref);
                } else {
                    lin.run(x, legacy, ref);
                }
                auto expected = read_row_major_fp32(ref);
                expected.resize(live * n);
                const auto check = [&] {
                    auto got = read_row_major_fp32(out);
                    got.resize(live * n);
                    CHECK(same_bits(got, expected));
                };
                check();
                if (key.io.l1_input) {
                    // The BF16 gated QSA variant has the same arithmetic and interleaved X.
                    dense_stream(x, packed, out, r->exact->config);
                    check();
                }
            }
        }
    }

    TEST_CASE("cyclic output projections preserve live bits from gated QSA and sharded GDN norm") {
        namespace ds = ttiom::dense::ds;
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr auto bf = DataType::BFLOAT16;
        constexpr auto fp = DataType::FLOAT32;
        constexpr unsigned k = 4096;
        constexpr unsigned n = 2048;
        const auto w = upload_tile_tensor(dev, make_random_floats(k * n, 425, 0.5F), k, n, bf);
        const auto shape = ttnn::Shape({1, 1, 32, n});
        Tensor ref = ttnn::zeros(shape, fp, Layout::TILE, std::ref(dev));
        const auto out = ttnn::zeros(shape, fp, Layout::TILE, std::ref(dev));
        for (auto dt : {fp, bf}) {
            const auto p = ds::plan(k, n, 2, 1, ds::device_facts(dev), fp, bf, dt);
            ds::Linear lin(dev, p, 32, MathFidelity::HiFi4, fp);
            const auto legacy = ttnn::to_memory_config(w, ds::weight_memory_config(p, dev));
            DenseStreamConfig cfg;
            cfg.cores_per_bank = 8;
            cfg.blk_k = 8;
            cfg.schedule = DenseStreamSchedule::TwoReaders;
            cfg.accum_k_block = p.in0_block_w;
            const auto plan = plan_dense_stream(k, n, info, cfg, dt, bf, fp);
            const auto packed = pack_device_weight_nmajor(dev, w, plan);
            Tensor previous;
            for (unsigned seed : {426U, 427U}) {
                const auto raw = upload_tile_tensor(dev, make_random_floats(32 * k, seed, 0.5F), 32, k, dt);
                const auto x = dt == bf ? ttnn::to_memory_config(raw, lin.x_memory_config()) : raw;
                lin.run(raw, legacy, ref);
                for (unsigned live = 1; live <= 4; ++live) {
                    cfg.m_live = live;
                    dense_stream(x, packed, out, cfg);
                    auto expected = read_row_major_fp32(ref);
                    auto got = read_row_major_fp32(out);
                    expected.resize(live * n);
                    got.resize(live * n);
                    CHECK(same_bits(got, expected));
                }
                previous = x;
            }
            if (dt == bf) {
                const auto other = output_l1_memory_config(plan_dense_stream(512, k, info));
                const auto bad = ttnn::to_memory_config(previous, other);
                CHECK_THROWS_AS(dense_stream(bad, packed, out, cfg), std::invalid_argument);
                for (const auto& tile : {tt::tt_metal::Tile({32, 32}, true), tt::tt_metal::Tile({16, 32})}) {
                    CAPTURE(tile.get_height());
                    const auto mc = lin.x_memory_config();
                    const TensorSpec spec(
                        previous.logical_shape(), TensorLayout(bf, PageConfig(Layout::TILE, tile), mc));
                    const auto bad_tile = Tensor::from_vector(std::vector<bfloat16>(32 * k), spec, &dev);
                    REQUIRE(bad_tile.memory_config() == previous.memory_config());
                    CHECK_THROWS_AS(dense_stream(bad_tile, packed, out, cfg), std::invalid_argument);
                }
                cfg.m_live = 16;
                CHECK_THROWS_AS(dense_stream(previous, packed, out, cfg), std::invalid_argument);
                dense_stream(ttnn::to_memory_config(previous, MemoryConfig{}), packed, out, cfg);
                auto got16 = read_row_major_fp32(out);
                auto exp16 = read_row_major_fp32(ref);
                got16.resize(std::size_t{16} * n);
                exp16.resize(std::size_t{16} * n);
                CHECK(same_bits(got16, exp16));
            }
        }
    }

    TEST_CASE("mixer schedules preserve standalone matmul and two-reader bits") {
        namespace ds = ttiom::dense::ds;
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr auto bf = DataType::BFLOAT16;
        constexpr auto fid = MathFidelity::HiFi4;
        for (const bool cyclic : {true, false}) {
            const unsigned k = cyclic ? 4096 : 2048;
            const unsigned n = cyclic ? 2048 : 8192;
            const auto dt = cyclic ? DataType::FLOAT32 : bf;
            const auto x = upload_tile_tensor(dev, make_random_floats(32 * k, 421, 0.5F), 32, k, bf);
            const auto w = upload_tile_tensor(dev, make_random_floats(k * n, 422, 0.5F), k, n, bf);
            const auto shape = ttnn::Shape({1, 1, 32, n});
            Tensor ref = ttnn::zeros(shape, dt, Layout::TILE, std::ref(dev));
            DenseStreamConfig cfg;
            cfg.m_live = 32;
            cfg.cores_per_bank = 8;
            if (cyclic) {
                const auto p = ds::plan(k, n, 2, 1, ds::device_facts(dev), dt);
                ds::Linear(dev, p, 32, fid, dt)
                    .run(x, ttnn::to_memory_config(w, ds::weight_memory_config(p, dev)), ref);
                cfg.schedule = DenseStreamSchedule::TwoReaders;
                cfg.accum_k_block = p.in0_block_w;
            } else {
                ref = ttnn::linear(
                    x,
                    w,
                    std::nullopt,
                    false,
                    false,
                    MemoryConfig{},
                    dt,
                    std::nullopt,
                    std::nullopt,
                    ttiom::dense::matmul_config(fid));
                cfg.schedule = DenseStreamSchedule::Ascending;
                cfg.accum_k_block = 2;
            }
            const auto packed = pack_device_weight_nmajor(dev, w, plan_dense_stream(k, n, info, cfg, bf, bf, dt));
            const auto out = ttnn::zeros(shape, dt, Layout::TILE, std::ref(dev));
            auto wrong = cfg;
            wrong.schedule = DenseStreamSchedule::Default;
            wrong.accum_k_block = 0;
            dense_stream(x, packed, out, wrong);
            const auto expected = read_row_major_fp32(ref);
            CHECK_FALSE(same_bits(read_row_major_fp32(out), expected));
            dense_stream(x, packed, out, cfg);
            CHECK(same_bits(read_row_major_fp32(out), expected));
        }
    }

    TEST_CASE("unsplit BF16 HiFi4 Exact matches matched-K-block matmul on live rows and attribute changes") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 512;
        constexpr std::uint32_t N = 512;
        constexpr std::uint32_t block = 4;
        const auto x_vals = make_random_floats(32 * K, 2101, 0.5F);
        const auto w_vals = make_random_floats(K * N, 2102, 0.5F);
        const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

        const Tensor ref_b4 = matched_block_matmul(dev, x, w_inter, DataType::FLOAT32, MathFidelity::HiFi4, block);
        const Tensor ref_b16 = matched_block_matmul(dev, x, w_inter, DataType::FLOAT32, MathFidelity::HiFi4, K / 32);
        const auto ref_b4_vals = read_row_major_fp32(ref_b4);
        const auto ref_b16_vals = read_row_major_fp32(ref_b16);
        CHECK_FALSE(same_bits(ref_b4_vals, ref_b16_vals));  // K blocking changes FP32 output bits

        const auto w_perm_vals = swap_k_tiles(w_vals, K, N);
        const Tensor w_perm = upload_tile_tensor(dev, w_perm_vals, K, N, DataType::BFLOAT16);
        const Tensor ref_perm = matched_block_matmul(dev, x, w_perm, DataType::FLOAT32, MathFidelity::HiFi4, block);
        CHECK_FALSE(
            same_bits(ref_b4_vals, read_row_major_fp32(ref_perm)));  // nonzero data distinguishes K permutations

        DenseStreamConfig cfg;
        cfg.m_live = 32;
        cfg.accum_k_block = block;
        const auto plan = plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT32);
        const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);

        // Changing accum_k_block selects a distinct cached program (whole-K first, then blocks).
        DenseStreamConfig cfg_wk = cfg;
        cfg_wk.accum_k_block = 0;
        Tensor out_wk = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        dense_stream(x, w_packed, out_wk, cfg_wk);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(same_bits(read_row_major_fp32(out_wk), ref_b16_vals));

        for (const std::uint32_t m_live : {1U, 2U, 3U, 4U, 6U, 8U, 16U, 32U}) {
            DenseStreamConfig c = cfg;
            c.m_live = m_live;
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x, w_packed, out, c);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto got = read_row_major_fp32(out);
            const std::size_t count = std::size_t{m_live} * N;
            const std::vector<float> got_head(got.begin(), got.begin() + count);
            const std::vector<float> ref_head(ref_b4_vals.begin(), ref_b4_vals.begin() + count);
            CHECK(same_bits(got_head, ref_head));
        }
    }

    TEST_CASE("swapped NoC pair, cache hits at new interleaved/sharded addresses, and trace replay bits") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 256;
        constexpr std::uint32_t N = 512;
        const auto x1_vals = make_random_floats(32 * K, 2201, 0.5F);
        const auto x2_vals = make_random_floats(32 * K, 2202, 0.5F);
        const auto w_vals = make_random_floats(K * N, 2203, 0.5F);
        const Tensor x1 = upload_tile_tensor(dev, x1_vals, 32, K, DataType::BFLOAT16);
        const Tensor x2 = upload_tile_tensor(dev, x2_vals, 32, K, DataType::BFLOAT16);
        const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);
        const auto ref1_vals =
            read_row_major_fp32(matched_block_matmul(dev, x1, w_inter, DataType::FLOAT32, MathFidelity::HiFi4, 4));
        const auto ref2_vals =
            read_row_major_fp32(matched_block_matmul(dev, x2, w_inter, DataType::FLOAT32, MathFidelity::HiFi4, 4));

        DenseStreamConfig cfg;
        cfg.m_live = 4;
        cfg.accum_k_block = 4;
        const auto plan = plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT32);
        const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);

        const auto head4 = [&](const std::vector<float>& v) {
            return std::vector<float>(v.begin(), v.begin() + std::size_t{4} * N);
        };

        Tensor out1 = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        dense_stream(x1, w_packed, out1, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(same_bits(head4(read_row_major_fp32(out1)), head4(ref1_vals)));

        // Cache hit with new interleaved x and out addresses.
        Tensor out2 = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        dense_stream(x2, w_packed, out2, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const auto got2 = head4(read_row_major_fp32(out2));
        CHECK(same_bits(got2, head4(ref2_vals)));

        // Cache hit with a new packed weight address (same shape, different buffer) updates r[0].
        const auto w2_vals = make_random_floats(K * N, 2204, 0.5F);
        const Tensor w2_inter = upload_tile_tensor(dev, w2_vals, K, N, DataType::BFLOAT16);
        const Tensor w_packed2 = pack_device_weight_nmajor(dev, w2_inter, plan);
        const auto ref_w2_vals =
            read_row_major_fp32(matched_block_matmul(dev, x1, w2_inter, DataType::FLOAT32, MathFidelity::HiFi4, 4));
        Tensor out_w2 = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        dense_stream(x1, w_packed2, out_w2, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(same_bits(head4(read_row_major_fp32(out_w2)), head4(ref_w2_vals)));

        // Swapped reader/writer NoC pair is correct and selects a distinct program.
        DenseStreamConfig cfg_swap = cfg;
        cfg_swap.reader_noc = 1;
        cfg_swap.writer_noc = 0;
        Tensor out_swap = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        dense_stream(x2, w_packed, out_swap, cfg_swap);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        CHECK(same_bits(head4(read_row_major_fp32(out_swap)), got2));

        // Cache hits with new L1-sharded x and out addresses.
        const std::uint32_t rows_sh = plan.total_cores * 32U;
        std::vector<float> xs1_vals;
        std::vector<float> xs2_vals;
        xs1_vals.reserve(std::size_t{rows_sh} * K);
        xs2_vals.reserve(std::size_t{rows_sh} * K);
        for (std::uint32_t c = 0; c < plan.total_cores; ++c) {
            xs1_vals.insert(xs1_vals.end(), x1_vals.begin(), x1_vals.end());
            xs2_vals.insert(xs2_vals.end(), x2_vals.begin(), x2_vals.end());
        }
        const Tensor xs1 =
            upload_tile_tensor(dev, xs1_vals, rows_sh, K, DataType::BFLOAT16, input_l1_memory_config(plan));
        const Tensor xs2 =
            upload_tile_tensor(dev, xs2_vals, rows_sh, K, DataType::BFLOAT16, input_l1_memory_config(plan));
        Tensor os1 = ttnn::zeros(
            ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev), output_l1_memory_config(plan));
        Tensor os2 = ttnn::zeros(
            ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev), output_l1_memory_config(plan));
        dense_stream(xs1, w_packed, os1, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        dense_stream(xs2, w_packed, os2, cfg);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
        const Tensor os2_inter = ttnn::to_memory_config(os2, MemoryConfig{});
        CHECK(same_bits(head4(read_row_major_fp32(os2_inter)), head4(ref2_vals)));

        // Trace replay gives the same bits as eager execution.
        Tensor out_tr = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        dense_stream(x1, w_packed, out_tr, cfg);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
        ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
        ttnn::operations::trace::release_trace(&dev, tid);
        CHECK(same_bits(head4(read_row_major_fp32(out_tr)), head4(ref1_vals)));
    }

    TEST_CASE("packed BankLocalNMajor chunk rows 64 and 2048 match original matmul and keep weights unchanged") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const std::vector<std::pair<std::uint32_t, std::uint32_t>> shapes = {{256U, 1024U}, {256U, 288U}};
        std::uint32_t seed = 2300;
        for (const auto [K, N] : shapes) {
            const auto w_vals = make_random_floats(K * N, seed++, 0.25F);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);
            DenseStreamConfig cfg;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 2048);
            CHECK(plan.row_mode == DenseStreamRowMode::Chunk);
            CHECK(plan.tile_rows == 64);
            CHECK(plan.scratch_bytes == 0);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            const auto raw_before = extract_raw_tile_bytes(w_packed);

            for (const std::uint32_t rows : {64U, 2048U}) {
                const auto x_vals = make_random_floats(rows * K, seed++ + rows, 0.25F);
                const Tensor x = upload_tile_tensor(dev, x_vals, rows, K, DataType::BFLOAT16);
                Tensor out = ttnn::zeros(ttnn::Shape({1, 1, rows, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                dense_stream(x, w_packed, out, cfg);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

                Tensor ref_out =
                    ttnn::zeros(ttnn::Shape({1, 1, rows, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                dense_stream(x, w_inter, ref_out, cfg);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                CHECK(same_bits(read_row_major_fp32(out), read_row_major_fp32(ref_out)));
            }
            CHECK(extract_raw_tile_bytes(w_packed) == raw_before);
        }

        // BFP8_b packed chunk matches host FP64 dequantized tiles at HiFi4 for R = 64 and R = 2,048,
        // and keeps the same packed allocation unchanged.
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 288;
            const auto w_vals = make_random_floats(K * N, 2401, 0.25F);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT8_B);
            const auto w_deq = read_row_major_fp32(w_inter);
            DenseStreamConfig cfg;
            const auto plan64 =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16, 64);
            CHECK(plan64.scratch_bytes == 0);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan64);
            const auto raw_before = extract_raw_tile_bytes(w_packed);
            for (const std::uint32_t rows : {64U, 2048U}) {
                const auto x_vals = make_random_floats(rows * K, 2402 + rows, 0.25F);
                const Tensor x = upload_tile_tensor(dev, x_vals, rows, K, DataType::BFLOAT16);
                const auto ref = host_matmul_ref(read_row_major_fp32(x), w_deq, rows, K, N);
                Tensor out = ttnn::zeros(ttnn::Shape({1, 1, rows, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                dense_stream(x, w_packed, out, cfg);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                CHECK(rel_l2_rows(read_row_major_fp32(out), ref, rows, N) < 5e-3);
                const auto plan_rows = plan_dense_stream(
                    K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16, rows);
                CHECK(plan_rows.scratch_bytes == 0);
            }
            CHECK(extract_raw_tile_bytes(w_packed) == raw_before);
        }

        // FP32 x and out on the packed Chunk route matches the unpacked fallback bit-for-bit.
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 288;
            const auto w_vals = make_random_floats(K * N, 2405, 0.25F);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);
            const auto x_vals = make_random_floats(64 * K, 2406, 0.25F);
            const Tensor x64 = upload_tile_tensor(dev, x_vals, 64, K, DataType::FLOAT32);
            DenseStreamConfig cfg;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::FLOAT32, DataType::BFLOAT16, DataType::FLOAT32, 64);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x64, w_packed, out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            Tensor ref = ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x64, w_inter, ref, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            CHECK(out.dtype() == DataType::FLOAT32);
            CHECK(same_bits(read_row_major_fp32(out), read_row_major_fp32(ref)));
        }

        // Large-K packed Chunk (K = 12,288, FP32 x) exceeds the decode CB L1 budget but still succeeds.
        {
            constexpr std::uint32_t K = 12288;
            constexpr std::uint32_t N = 256;
            const auto w_vals = make_random_floats(K * N, 2407, 0.25F);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);
            const auto x_vals = make_random_floats(64 * K, 2408, 0.25F);
            const Tensor x64 = upload_tile_tensor(dev, x_vals, 64, K, DataType::FLOAT32);
            DenseStreamConfig cfg;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::FLOAT32, DataType::BFLOAT16, DataType::FLOAT32, 64);
            CHECK(plan.cb_bytes > 0);
            CHECK(plan.cb_bytes <= info.l1_available_bytes);
            CHECK(plan.scratch_bytes == 0);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x64, w_packed, out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            Tensor ref = ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x64, w_inter, ref, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            CHECK(same_bits(read_row_major_fp32(out), read_row_major_fp32(ref)));
        }

        // Repeated eager calls and trace replay are bit-identical for the chunk path.
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 288;
            const auto w_vals = make_random_floats(K * N, 2410, 0.25F);
            const auto x_vals = make_random_floats(64 * K, 2411, 0.25F);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);
            const Tensor x = upload_tile_tensor(dev, x_vals, 64, K, DataType::BFLOAT16);
            DenseStreamConfig cfg;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 64);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            Tensor out1 = ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            Tensor out2 = ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            dense_stream(x, w_packed, out1, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            dense_stream(x, w_packed, out2, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            CHECK(same_bits(read_row_major_fp32(out1), read_row_major_fp32(out2)));

            Tensor out_tr = ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            dense_stream(x, w_packed, out_tr, cfg);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
            ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
            ttnn::operations::trace::release_trace(&dev, tid);
            CHECK(same_bits(read_row_major_fp32(out_tr), read_row_major_fp32(out1)));
        }

        // Chunk rejections: L1-sharded out, malformed packed weight and BFP4_B packed chunk.
        {
            constexpr std::uint32_t K = 256;
            constexpr std::uint32_t N = 1024;
            const auto w_vals = make_random_floats(K * N, 2420, 0.25F);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);
            const auto x_vals = make_random_floats(64 * K, 2421, 0.25F);
            const Tensor x64 = upload_tile_tensor(dev, x_vals, 64, K, DataType::BFLOAT16);
            DenseStreamConfig cfg;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 64);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            const MemoryConfig out_sh_mc(
                tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED,
                BufferType::L1,
                tt::tt_metal::ShardSpec(
                    detail::cores_to_range_set(plan.cores),
                    {64U, N / plan.total_cores},
                    tt::tt_metal::ShardOrientation::ROW_MAJOR));
            const Tensor out_l1_sharded =
                ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), out_sh_mc);
            CHECK_THROWS_AS(dense_stream(x64, w_packed, out_l1_sharded, cfg), std::invalid_argument);

            const auto narrow_w_vals = make_random_floats(K * 288, 2430, 0.25F);
            const auto narrow_w_inter = upload_tile_tensor(dev, narrow_w_vals, K, 288, DataType::BFLOAT16);
            const auto narrow_plan =
                plan_dense_stream(K, 288, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
            const Tensor w_wrong = pack_device_weight_nmajor(dev, narrow_w_inter, narrow_plan);
            Tensor out64 = ttnn::zeros(ttnn::Shape({1, 1, 64, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            CHECK_THROWS_AS(dense_stream(x64, w_wrong, out64, cfg), std::invalid_argument);

            const Tensor w_inter_bf4 = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT4_B);
            const auto bf4_plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT4_B, DataType::BFLOAT16);
            const Tensor w_packed_bf4 = pack_device_weight_nmajor(dev, w_inter_bf4, bf4_plan);
            CHECK_THROWS_AS(dense_stream(x64, w_packed_bf4, out64, cfg), std::invalid_argument);

            // Matched K-block accumulation is rejected for both packed and interleaved Chunk weights.
            DenseStreamConfig accum_chunk = cfg;
            accum_chunk.accum_k_block = 4;
            CHECK_THROWS_AS(dense_stream(x64, w_packed, out64, accum_chunk), std::invalid_argument);
            CHECK_THROWS_AS(dense_stream(x64, w_inter, out64, accum_chunk), std::invalid_argument);

            // Non-unit leading batch dimensions are rejected for packed Chunk weights.
            const Tensor x64_b2 =
                ttnn::zeros(ttnn::Shape({2, 1, 64, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            const Tensor out64_b2 =
                ttnn::zeros(ttnn::Shape({2, 1, 64, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            CHECK_THROWS_AS(dense_stream(x64_b2, w_packed, out64_b2, cfg), std::invalid_argument);

            // Buffer aliasing (out aliasing x) is rejected for packed Chunk weights.
            const auto sq_w_vals = make_random_floats(K * K, 2431, 0.25F);
            const Tensor sq_w_inter = upload_tile_tensor(dev, sq_w_vals, K, K, DataType::BFLOAT16);
            const auto sq_plan =
                plan_dense_stream(K, K, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, 64);
            const Tensor sq_w_packed = pack_device_weight_nmajor(dev, sq_w_inter, sq_plan);
            CHECK_THROWS_AS(dense_stream(x64, sq_w_packed, x64, cfg), std::invalid_argument);
        }
    }

    TEST_CASE("split-K narrow decode matches unsplit and host FP64 across N=256/288 and split 2,3,4") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        constexpr std::uint32_t K = 512;

        for (const std::uint32_t N : {256U, 288U}) {
            const auto x_vals = make_random_floats(32 * K, 2500 + N, 0.5F);
            const auto w_vals = make_random_floats(K * N, 2600 + N, 0.5F);
            const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

            DenseStreamConfig base;
            base.m_live = 4;
            const auto plan_ref =
                plan_dense_stream(K, N, info, base, DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT32);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan_ref);
            Tensor ref_out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x, w_packed, ref_out, base);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto ref_vals = read_row_major_fp32(ref_out);

            for (const std::uint32_t split_k : {2U, 3U, 4U}) {
                DenseStreamConfig cfg = base;
                cfg.split_k = split_k;
                Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
                dense_stream(x, w_packed, out, cfg);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                CHECK(rel_l2_rows(read_row_major_fp32(out), ref_vals, 4, N) < 1e-3);
            }
        }

        // BFP8_b split-K against host FP64 dequantized tiles across HiFi4/HiFi2/LoFi.
        {
            constexpr std::uint32_t N = 288;
            const auto x_vals = make_random_floats(32 * K, 2701, 0.25F);
            const auto w_vals = make_random_floats(K * N, 2702, 0.25F);
            const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT8_B);
            const auto ref = host_matmul_ref(read_row_major_fp32(x), read_row_major_fp32(w_inter), 4, K, N);
            DenseStreamConfig cfg;
            cfg.m_live = 4;
            cfg.split_k = 3;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            struct FidCase {
                MathFidelity fid;
                double tol;
            };
            for (const auto& fc : std::vector<FidCase>{
                     {MathFidelity::HiFi4, 5e-3}, {MathFidelity::HiFi2, 6e-3}, {MathFidelity::LoFi, 3e-2}}) {
                DenseStreamConfig c = cfg;
                c.fidelity = fc.fid;
                Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                dense_stream(x, w_packed, out, c);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                CHECK(rel_l2_rows(read_row_major_fp32(out), ref, 4, N) < fc.tol);
            }
        }

        // FP32 x and out split-K matches the unsplit reference within tolerance.
        {
            constexpr std::uint32_t N = 256;
            const auto x_vals = make_random_floats(32 * K, 2810, 0.5F);
            const auto w_vals = make_random_floats(K * N, 2811, 0.5F);
            const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::FLOAT32);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);
            DenseStreamConfig cfg;
            cfg.m_live = 4;
            cfg.split_k = 2;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::FLOAT32, DataType::BFLOAT16, DataType::FLOAT32);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            DenseStreamConfig cfg_ref = cfg;
            cfg_ref.split_k = 1;
            Tensor ref_out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x, w_packed, ref_out, cfg_ref);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x, w_packed, out, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            CHECK(out.dtype() == DataType::FLOAT32);
            CHECK(rel_l2_rows(read_row_major_fp32(out), read_row_major_fp32(ref_out), 4, N) < 1e-3);
        }

        // Output dtype preserved (FP32 and BF16) and L1-sharded output ownership with split-K.
        {
            constexpr std::uint32_t N = 512;  // nt = 16 -> one tile per L1 output shard
            const auto x_vals = make_random_floats(32 * K, 2801, 0.5F);
            const auto w_vals = make_random_floats(K * N, 2802, 0.5F);
            const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

            DenseStreamConfig cfg;
            cfg.m_live = 4;
            cfg.split_k = 2;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT32);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            DenseStreamConfig cfg_ref = cfg;
            cfg_ref.split_k = 1;
            Tensor ref_out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x, w_packed, ref_out, cfg_ref);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto ref_vals = read_row_major_fp32(ref_out);

            const std::uint32_t rows_sh = plan.total_cores * 32U;
            std::vector<float> xs_vals;
            xs_vals.reserve(std::size_t{rows_sh} * K);
            for (std::uint32_t c = 0; c < plan.total_cores; ++c) {
                xs_vals.insert(xs_vals.end(), x_vals.begin(), x_vals.end());
            }
            const Tensor xs =
                upload_tile_tensor(dev, xs_vals, rows_sh, K, DataType::BFLOAT16, input_l1_memory_config(plan));
            Tensor out_sh = ttnn::zeros(
                ttnn::Shape({1, 1, 32, N}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev),
                output_l1_memory_config(plan));
            dense_stream(xs, w_packed, out_sh, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const Tensor out_inter = ttnn::to_memory_config(out_sh, MemoryConfig{});
            CHECK(rel_l2_rows(read_row_major_fp32(out_inter), ref_vals, 4, N) < 1e-3);

            DenseStreamConfig cfg_bf16 = cfg;
            cfg_bf16.split_k = 2;
            const auto plan_bf16 =
                plan_dense_stream(K, N, info, cfg_bf16, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
            const Tensor w_packed_bf16 = pack_device_weight_nmajor(dev, w_inter, plan_bf16);
            Tensor out_bf16 = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            dense_stream(x, w_packed_bf16, out_bf16, cfg_bf16);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            CHECK(out_bf16.dtype() == DataType::BFLOAT16);
            const auto ref_bf16 = host_matmul_ref(read_row_major_fp32(x), read_row_major_fp32(w_inter), 4, K, N);
            CHECK(rel_l2_rows(read_row_major_fp32(out_bf16), ref_bf16, 4, N) < 3e-3);
        }

        // Repeated calls, trace replay and cache hits with new addresses are bit-identical / correct.
        {
            constexpr std::uint32_t N = 256;
            const auto x1_vals = make_random_floats(32 * K, 2901, 0.5F);
            const auto x2_vals = make_random_floats(32 * K, 2902, 0.5F);
            const auto w_vals = make_random_floats(K * N, 2903, 0.5F);
            const Tensor x1 = upload_tile_tensor(dev, x1_vals, 32, K, DataType::BFLOAT16);
            const Tensor x2 = upload_tile_tensor(dev, x2_vals, 32, K, DataType::BFLOAT16);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);
            DenseStreamConfig cfg;
            cfg.m_live = 4;
            cfg.split_k = 2;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT32);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            Tensor out1 = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            Tensor out2 = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x1, w_packed, out1, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            dense_stream(x1, w_packed, out2, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto head4 = [&](const std::vector<float>& v) {
                return std::vector<float>(v.begin(), v.begin() + std::size_t{4} * N);
            };
            const auto got1 = head4(read_row_major_fp32(out1));
            CHECK(same_bits(got1, head4(read_row_major_fp32(out2))));

            Tensor out_tr = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            dense_stream(x1, w_packed, out_tr, cfg);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
            ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
            ttnn::operations::trace::release_trace(&dev, tid);
            CHECK(same_bits(head4(read_row_major_fp32(out_tr)), got1));

            Tensor out_new = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x2, w_packed, out_new, cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            DenseStreamConfig ref_cfg = cfg;
            ref_cfg.split_k = 1;
            Tensor ref_new = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x2, w_packed, ref_new, ref_cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            CHECK(rel_l2_rows(read_row_major_fp32(out_new), read_row_major_fp32(ref_new), 4, N) < 1e-3);
        }

        // Invalid split-K configurations are rejected before execution.
        {
            constexpr std::uint32_t N = 256;
            const auto x_vals = make_random_floats(32 * K, 2950, 0.5F);
            const auto w_vals = make_random_floats(K * N, 2951, 0.5F);
            const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);
            DenseStreamConfig cfg;
            cfg.m_live = 4;
            cfg.split_k = 2;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT32);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            DenseStreamConfig bad = cfg;
            bad.split_k = 0;
            CHECK_THROWS_AS(dense_stream(x, w_packed, out, bad), std::invalid_argument);
            bad.split_k = 100;
            CHECK_THROWS_AS(dense_stream(x, w_packed, out, bad), std::invalid_argument);
            bad = cfg;
            bad.accum_k_block = 3;
            CHECK_THROWS_AS(dense_stream(x, w_packed, out, bad), std::invalid_argument);
            bad = cfg;
            bad.layout = DenseStreamLayout::RotatingBank;
            CHECK_THROWS_AS(dense_stream(x, w_packed, out, bad), std::invalid_argument);
            bad = cfg;
            bad.reader_noc = 0;
            bad.writer_noc = 0;
            CHECK_THROWS_AS(dense_stream(x, w_packed, out, bad), std::invalid_argument);
            // Spread10 split-K with a Direct16c L1 output shard grid is not a valid destination ownership.
            DenseStreamConfig sp_cfg = cfg;
            sp_cfg.placement = DenseStreamPlacement::Spread10;
            const auto plan_d16_512 =
                plan_dense_stream(K, 512, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT32);
            const Tensor out_d16 = ttnn::zeros(
                ttnn::Shape({1, 1, 32, 512}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev),
                output_l1_memory_config(plan_d16_512));
            const auto w_512 =
                upload_tile_tensor(dev, make_random_floats(K * 512, 2952, 0.5F), K, 512, DataType::BFLOAT16);
            const Tensor w_packed_512 = pack_device_weight_nmajor(dev, w_512, plan_d16_512);
            CHECK_THROWS_AS(dense_stream(x, w_packed_512, out_d16, sp_cfg), std::invalid_argument);
        }
    }

    TEST_CASE("packed BankLocalNMajor allocation serves decode rows 1..32 and prefill 64/2048 for wide and narrow") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto head = [](const std::vector<float>& v, std::uint32_t rows, std::uint32_t cols) {
            return std::vector<float>(v.begin(), v.begin() + std::size_t{rows} * cols);
        };
        for (const std::pair<std::uint32_t, std::uint32_t>& shape :
             std::vector<std::pair<std::uint32_t, std::uint32_t>>{{256U, 1024U}, {256U, 288U}}) {
            const std::uint32_t K = shape.first;
            const std::uint32_t N = shape.second;
            const auto x_vals = make_random_floats(32 * K, 3000 + N, 0.5F);
            const auto w_vals = make_random_floats(K * N, 3100 + N, 0.25F);
            const Tensor x = upload_tile_tensor(dev, x_vals, 32, K, DataType::BFLOAT16);
            const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT16);

            DenseStreamConfig cfg;
            cfg.accum_k_block = 4;
            const auto plan =
                plan_dense_stream(K, N, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT32);
            const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan);
            const auto raw_before = extract_raw_tile_bytes(w_packed);
            const auto ref_vals =
                read_row_major_fp32(matched_block_matmul(dev, x, w_inter, DataType::FLOAT32, MathFidelity::HiFi4, 4));

            for (const std::uint32_t live : {1U, 2U, 3U, 4U, 32U}) {
                DenseStreamConfig c = cfg;
                c.m_live = live;
                Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
                dense_stream(x, w_packed, out, c);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                CHECK(same_bits(head(read_row_major_fp32(out), live, N), head(ref_vals, live, N)));
            }

            // Cache hit at a different output address for the same decode shape.
            DenseStreamConfig c4 = cfg;
            c4.m_live = 4;
            Tensor out_a = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            Tensor out_b = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x, w_packed, out_a, c4);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            dense_stream(x, w_packed, out_b, c4);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            CHECK(same_bits(read_row_major_fp32(out_a), read_row_major_fp32(out_b)));

            // Split-K tolerance on the same packed allocation.
            DenseStreamConfig split_cfg = c4;
            split_cfg.split_k = 2;
            split_cfg.accum_k_block = 0;
            Tensor out_split = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x, w_packed, out_split, split_cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            CHECK(rel_l2_rows(read_row_major_fp32(out_split), head(ref_vals, 4, N), 4, N) < 1e-3);

            // Packed prefill at R = 64 and 2,048 on the same allocation, matched to the unpacked original matmul.
            for (const std::uint32_t rows : {64U, 2048U}) {
                const Tensor xr = upload_tile_tensor(
                    dev, make_random_floats(rows * K, 3200 + rows + N, 0.25F), rows, K, DataType::BFLOAT16);
                DenseStreamConfig chunk_cfg;
                chunk_cfg.fidelity = MathFidelity::HiFi4;
                Tensor out = ttnn::zeros(ttnn::Shape({1, 1, rows, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                Tensor ref = ttnn::zeros(ttnn::Shape({1, 1, rows, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                dense_stream(xr, w_packed, out, chunk_cfg);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                dense_stream(xr, w_inter, ref, chunk_cfg);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                CHECK(same_bits(read_row_major_fp32(out), read_row_major_fp32(ref)));
                const auto chunk_plan = plan_dense_stream(
                    K, N, info, chunk_cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, rows);
                CHECK(chunk_plan.scratch_bytes == 0);
            }
            CHECK(extract_raw_tile_bytes(w_packed) == raw_before);

            // Eager repeat and trace replay are bit-identical for the selected split-K decode order.
            Tensor out_rep = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            Tensor out_tr = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            dense_stream(x, w_packed, out_rep, split_cfg);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            dense_stream(x, w_packed, out_tr, split_cfg);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
            ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
            ttnn::operations::trace::release_trace(&dev, tid);
            CHECK(same_bits(read_row_major_fp32(out_rep), read_row_major_fp32(out_tr)));
        }
    }

    TEST_CASE(
        "nmajor L1 WIDTH_SHARDED x all-gather matches DRAM x bitwise across m_live, qsa_out_gate, gdn_step, and "
        "trace") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        const auto head = [](const std::vector<float>& v, std::uint32_t rows, std::uint32_t cols) {
            return std::vector<float>(v.begin(), v.begin() + std::size_t{rows} * cols);
        };

        constexpr std::uint32_t K = 4096;
        constexpr std::uint32_t N = 2048;
        const auto w_vals = make_random_floats(std::size_t{K} * N, 4100, 0.25F);
        const Tensor w_inter = upload_tile_tensor(dev, w_vals, K, N, DataType::BFLOAT8_B);

        DenseStreamConfig base_cfg;
        base_cfg.placement = DenseStreamPlacement::Direct16c;
        base_cfg.fidelity = MathFidelity::HiFi2;
        const auto plan_f32 =
            plan_dense_stream(K, N, info, base_cfg, DataType::FLOAT32, DataType::BFLOAT8_B, DataType::BFLOAT16);
        const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan_f32);
        const MemoryConfig ws_mc = input_width_sharded_l1_memory_config(plan_f32);
        REQUIRE(ws_mc == qsa_out_gate_l1_memory_config(info));

        // 1. Direct bitwise parity vs DRAM x across FP32 (qsa_o) and BF16 (gdn_out) and all 6 decode m_live buckets.
        for (const DataType x_dt : {DataType::FLOAT32, DataType::BFLOAT16}) {
            const auto x_vals = make_random_floats(32U * K, x_dt == DataType::FLOAT32 ? 4200U : 4300U, 0.5F);
            const Tensor x_dram = upload_tile_tensor(dev, x_vals, 32, K, x_dt);
            const Tensor x_l1 = ttnn::to_memory_config(x_dram, ws_mc);

            for (const std::uint32_t live : {1U, 2U, 3U, 4U, 16U, 32U}) {
                DenseStreamConfig cfg = base_cfg;
                cfg.m_live = live;
                Tensor out_ref =
                    ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                Tensor out_l1 =
                    ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                dense_stream(x_dram, w_packed, out_ref, cfg);
                dense_stream(x_l1, w_packed, out_l1, cfg);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                CHECK(
                    same_bits(head(read_row_major_fp32(out_l1), live, N), head(read_row_major_fp32(out_ref), live, N)));
            }

            // Trace replay parity (m_live = 1).
            DenseStreamConfig cfg1 = base_cfg;
            cfg1.m_live = 1;
            Tensor out_ref = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            Tensor out_tr = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            dense_stream(x_dram, w_packed, out_ref, cfg1);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            dense_stream(x_l1, w_packed, out_tr, cfg1);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
            ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true);
            ttnn::operations::trace::release_trace(&dev, tid);
            CHECK(same_bits(head(read_row_major_fp32(out_tr), 1, N), head(read_row_major_fp32(out_ref), 1, N)));
        }

        // 2. End-to-end qsa_out_gate (L1 Direct16c) -> dense_stream vs DRAM qsa_out_gate -> dense_stream.
        {
            const Tensor attn =
                upload_tile_tensor(dev, make_random_floats(32U * K, 4400, 0.5F), 32, K, DataType::FLOAT32);
            const Tensor gate =
                upload_tile_tensor(dev, make_random_floats(32U * K, 4401, 0.5F), 32, K, DataType::FLOAT32);
            Tensor gated_dram = ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            Tensor gated_l1 =
                ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::FLOAT32, Layout::TILE, std::ref(dev), ws_mc);
            qsa_out_gate(attn, gate, gated_dram);
            qsa_out_gate(attn, gate, gated_l1);
            for (const std::uint32_t live : {1U, 4U}) {
                DenseStreamConfig cfg = base_cfg;
                cfg.m_live = live;
                Tensor out_ref =
                    ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                Tensor out_l1 =
                    ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                dense_stream(gated_dram, w_packed, out_ref, cfg);
                dense_stream(gated_l1, w_packed, out_l1, cfg);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                CHECK(
                    same_bits(head(read_row_major_fp32(out_l1), live, N), head(read_row_major_fp32(out_ref), live, N)));
            }
        }

        // 3. End-to-end gdn_step (L1 Direct16c {32, 256}) -> dense_stream vs DRAM gdn_step -> dense_stream.
        {
            constexpr int Hk = 16;
            constexpr int Hv = 32;  // Hv * 128 = 4096 = K
            constexpr std::uint32_t C = (2 * Hk + Hv) * 128;
            const Tensor qkv =
                upload_tile_tensor(dev, make_random_floats(32U * C, 4500, 0.25F), 32, C, DataType::BFLOAT16);
            const Tensor g =
                upload_tile_tensor(dev, make_random_floats(32U * Hv, 4501, 0.1F), 32, Hv, DataType::FLOAT32);
            const Tensor beta =
                upload_tile_tensor(dev, make_random_floats(32U * Hv, 4502, 0.1F), 32, Hv, DataType::FLOAT32);
            const TensorSpec conv_w_spec(
                ttnn::Shape({1, 1, 4, C}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
            const Tensor conv_w = Tensor::from_vector(make_random_floats(4U * C, 4503, 0.2F), conv_w_spec, &dev);
            const auto part_words = gdn_step_table(std::array<GdnPart, 1>{GdnPart{0, 0, 4, 0}}, 1);
            const TensorSpec parts_spec(
                ttnn::Shape({1, 1, 1, static_cast<std::uint32_t>(kGdnTableWords)}),
                TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
            const Tensor parts =
                Tensor::from_vector(std::vector<std::uint32_t>(part_words.begin(), part_words.end()), parts_spec, &dev);
            const Tensor state_a =
                ttnn::zeros(ttnn::Shape({1, Hv, 128, 128}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            const Tensor state_b =
                ttnn::zeros(ttnn::Shape({1, Hv, 128, 128}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            const Tensor conv_state_a =
                ttnn::zeros(ttnn::Shape({1, 1, 3, C}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
            const Tensor conv_state_b =
                ttnn::zeros(ttnn::Shape({1, 1, 3, C}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
            const Tensor z =
                upload_tile_tensor(dev, make_random_floats(32U * K, 4504, 0.5F), 32, K, DataType::BFLOAT16);
            const TensorSpec norm_w_spec(
                ttnn::Shape({128}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig{}));
            const Tensor norm_w = ttnn::typecast(
                Tensor::from_vector(
                    make_random_floats(128, 4505, 0.5F),
                    TensorSpec(
                        ttnn::Shape({128}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), MemoryConfig{})),
                    &dev),
                DataType::BFLOAT16);
            (void)norm_w_spec;

            Tensor normed_dram =
                ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            Tensor normed_l1 =
                ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), ws_mc);
            const GdnNorm norm{.z = z, .weight = norm_w, .eps = 1e-6F};
            gdn_step(qkv, GdnDecay{.g = g, .beta = beta}, conv_w, parts, state_a, conv_state_a, normed_dram, Hk, norm);
            gdn_step(qkv, GdnDecay{.g = g, .beta = beta}, conv_w, parts, state_b, conv_state_b, normed_l1, Hk, norm);

            for (const std::uint32_t live : {1U, 4U}) {
                DenseStreamConfig cfg = base_cfg;
                cfg.m_live = live;
                Tensor out_ref =
                    ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                Tensor out_l1 =
                    ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                dense_stream(normed_dram, w_packed, out_ref, cfg);
                dense_stream(normed_l1, w_packed, out_l1, cfg);
                tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                CHECK(
                    same_bits(head(read_row_major_fp32(out_l1), live, N), head(read_row_major_fp32(out_ref), live, N)));
            }
        }

        // 4. Validation error cases: wrong shard shape, wrong shard grid, split_k > 1 with WIDTH_SHARDED L1 x.
        {
            const Tensor out = ttnn::zeros(ttnn::Shape({1, 1, 32, N}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            // Wrong shard shape (8 cores x 512 instead of 16 cores x 256).
            const MemoryConfig bad_shape_mc(
                tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED,
                BufferType::L1,
                tt::tt_metal::ShardSpec(
                    tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {7, 0})),
                    {32U, 512U},
                    tt::tt_metal::ShardOrientation::ROW_MAJOR));
            const Tensor x_bad_shape =
                ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), bad_shape_mc);
            CHECK_THROWS_AS(dense_stream(x_bad_shape, w_packed, out, base_cfg), std::invalid_argument);

            // Wrong shard grid (16-core rectangle {0,0}-{3,3} instead of Direct16c).
            const MemoryConfig bad_grid_mc(
                tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED,
                BufferType::L1,
                tt::tt_metal::ShardSpec(
                    tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {3, 3})),
                    {32U, 256U},
                    tt::tt_metal::ShardOrientation::ROW_MAJOR));
            const Tensor x_bad_grid =
                ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), bad_grid_mc);
            CHECK_THROWS_AS(dense_stream(x_bad_grid, w_packed, out, base_cfg), std::invalid_argument);

            // split_k > 1 rejects WIDTH_SHARDED L1 x.
            const Tensor x_ws =
                ttnn::zeros(ttnn::Shape({1, 1, 32, K}), DataType::BFLOAT16, Layout::TILE, std::ref(dev), ws_mc);
            DenseStreamConfig split_cfg = base_cfg;
            split_cfg.split_k = 2;
            CHECK_THROWS_AS(dense_stream(x_ws, w_packed, out, split_cfg), std::invalid_argument);
        }
    }

    TEST_CASE("BankOrder chunk matmul is bitwise identical to ttnn::linear on GDN and SharedExpert shapes") {
        auto& dev = ttiom::test::dense::device();
        const auto info = dense_stream_device_info(dev);
        // Reuse deterministic random pools and per-(K, rows) inputs so host setup stays well under 1 s.
        const auto w_pool = make_random_floats(std::size_t{2048} * 8192, 4101, 0.25F);
        const auto x_pool = make_random_floats(std::size_t{4096} * 4096, 4102, 0.25F);

        struct ShapeCase {
            std::uint32_t k, n;
        };
        const ShapeCase shapes[] = {
            {2048U, 8192U},  // GDN in_proj_qkv
            {2048U, 4096U},  // GDN in_proj_z
            {4096U, 2048U},  // GDN out_proj
            {2048U, 512U},   // SharedExpert gate_proj / up_proj
            {512U, 2048U},   // SharedExpert down_proj
        };

        std::map<std::pair<std::uint32_t, std::uint32_t>, Tensor> x_cache;
        for (const std::uint32_t k : {512U, 2048U, 4096U}) {
            for (const std::uint32_t rows : {2048U, 4096U}) {
                const std::vector<float> x_vals(x_pool.begin(), x_pool.begin() + std::size_t{rows} * k);
                x_cache.emplace(std::pair{k, rows}, upload_tile_tensor(dev, x_vals, rows, k, DataType::BFLOAT16));
            }
        }

        DenseStreamConfig cfg;
        cfg.fidelity = MathFidelity::HiFi4;

        for (const auto& s : shapes) {
            for (const DataType w_dt : {DataType::BFLOAT8_B, DataType::BFLOAT16}) {
                CAPTURE(s.k);
                CAPTURE(s.n);
                CAPTURE(static_cast<int>(w_dt));
                const std::vector<float> w_vals(w_pool.begin(), w_pool.begin() + std::size_t{s.k} * s.n);
                const Tensor w_inter = upload_tile_tensor(dev, w_vals, s.k, s.n, w_dt);
                const auto plan2k =
                    plan_dense_stream(s.k, s.n, info, cfg, DataType::BFLOAT16, w_dt, DataType::BFLOAT16, 2048U);
                CHECK(plan2k.scratch_bytes == 0);
                const Tensor w_packed = pack_device_weight_nmajor(dev, w_inter, plan2k);

                for (const std::uint32_t rows : {2048U, 4096U}) {
                    CAPTURE(rows);
                    const Tensor& x = x_cache.at({s.k, rows});
                    Tensor out =
                        ttnn::zeros(ttnn::Shape({1, 1, rows, s.n}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                    Tensor ref =
                        ttnn::zeros(ttnn::Shape({1, 1, rows, s.n}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
                    dense_stream(x, w_packed, out, cfg);
                    dense_stream(x, w_inter, ref, cfg);
                    tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));
                    CHECK(extract_raw_tile_bytes(out) == extract_raw_tile_bytes(ref));
                }
            }
        }
    }
}
