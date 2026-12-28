// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/bfloat4.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "ops/dense_stream/plan.hpp"
#include "ttiom/ops/bfp4_expert_down.hpp"
#include "ttiom/ops/bfp4_expert_gate_up.hpp"
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/expert_shared.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/slot_sum.hpp"

#if __has_include("ttiom/ops/bfp4_slot_matmul.hpp")
#include "ttiom/ops/bfp4_slot_matmul.hpp"
#define TTIOM_TEST_HAS_BFP4_SLOT_MATMUL 1
#else
#define TTIOM_TEST_HAS_BFP4_SLOT_MATMUL 0
#endif

using ttiom::ops::bfp4_expert_down;
using ttiom::ops::bfp4_expert_down_with_shared;
using ttiom::ops::Bfp4ExpertDownConfig;
using ttiom::ops::Bfp4ExpertDownPlan;
using ttiom::ops::DenseStreamDeviceInfo;
using ttiom::ops::expert_shared;
using ttiom::ops::ExpertSharedConfig;
using ttiom::ops::is_supported_bfp4_expert_down_g;
using ttiom::ops::kBfp4ExpertDownPad;
using ttiom::ops::kBfp4ExpertDownPageBytes;
using ttiom::ops::kBfp4ExpertDownPageWords;
using ttiom::ops::plan_bfp4_expert_down;
using ttiom::ops::select_disjoint_expert_shared_cores;

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::HostBuffer;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;
using ttnn::Layout;
using ttnn::Tensor;

const MemoryConfig kDram{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
const MemoryConfig kL1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

DenseStreamDeviceInfo make_blackhole_dev(std::uint64_t l1_bytes = 1200ULL << 10) {
    return DenseStreamDeviceInfo{
        .banks = 8,
        .grid_x = 11,
        .grid_y = 10,
        .l1_available_bytes = l1_bytes,
        .optimal_dram_workers = {},
    };
}

void check_partition_invariants(const Bfp4ExpertDownPlan& p) {
    CHECK(p.rect_w >= 1U);
    CHECK(p.rect_h >= 1U);
    CHECK(p.total_cores == p.rect_w * p.rect_h);
    CHECK(p.worker_grid.ranges().size() == 1U);
    CHECK(p.cores.size() == p.total_cores);
    CHECK(p.core_col_start.size() == p.total_cores);
    CHECK(p.core_col_count.size() == p.total_cores);
    CHECK(p.kb >= 1U);
    CHECK(p.nb >= 1U);
    CHECK(p.kb * p.nb == p.kt);
    CHECK(p.slot_pages == p.kt * p.nt);
    CHECK(p.ring_w_slots >= 2U);
    CHECK(p.ring_h_slots >= 2U);

    // Every output column tile [0, nt) is covered exactly once in contiguous ascending order.
    std::uint32_t expected_col = 0;
    std::uint32_t max_cols = 0;
    for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
        CHECK(p.cores[cid].x == cid % p.rect_w);
        CHECK(p.cores[cid].y == cid / p.rect_w);
        CHECK(p.core_col_start[cid] == expected_col);
        CHECK(p.core_col_count[cid] >= 1U);
        expected_col += p.core_col_count[cid];
        if (p.core_col_count[cid] > max_cols) {
            max_cols = p.core_col_count[cid];
        }
    }
    CHECK(expected_col == p.nt);
    CHECK(max_cols == p.max_cols_per_core);
}

TensorSpec make_spec(
    DataType dt, std::vector<std::uint32_t> shape, Layout lay = Layout::TILE, const MemoryConfig& mem = kDram) {
    return TensorSpec(ttnn::Shape(std::move(shape)), TensorLayout(dt, PageConfig(lay), mem));
}

// Packs row-major W [K, N] into N-major kn Bfp4_b pages [nt, kt, 144] uint32_t words via tt-metal pack_as_bfp4_tiles.
std::vector<std::uint32_t> pack_bfp4_kn_slot(std::span<const float> w_kn, std::uint32_t k, std::uint32_t n) {
    const std::uint32_t kt = k / 32U;
    const std::uint32_t nt = n / 32U;
    std::vector<std::uint32_t> out(std::size_t{kt} * nt * kBfp4ExpertDownPageWords);
    std::vector<float> tile_rm(1024);
    for (std::uint32_t tc = 0; tc < nt; ++tc) {
        for (std::uint32_t tr = 0; tr < kt; ++tr) {
            for (std::uint32_t r = 0; r < 32U; ++r) {
                for (std::uint32_t c = 0; c < 32U; ++c) {
                    tile_rm[(r * 32U) + c] = w_kn[(std::size_t{(tr * 32U) + r} * n) + (tc * 32U) + c];
                }
            }
            const auto packed = ::pack_as_bfp4_tiles<float>(ttsl::make_const_span(tile_rm), true, false);
            REQUIRE(packed.size() == kBfp4ExpertDownPageWords);
            const std::size_t page = (std::size_t{tc} * kt) + tr;
            std::memcpy(
                out.data() + (page * kBfp4ExpertDownPageWords),
                packed.data(),
                kBfp4ExpertDownPageWords * sizeof(std::uint32_t));
        }
    }
    return out;
}

// Decodes N-major kn Bfp4_b pages [nt, kt, 144] back to row-major W [K, N] FP32.
std::vector<float> decode_bfp4_kn_slot(std::span<const std::uint32_t> words, std::uint32_t k, std::uint32_t n) {
    const std::uint32_t kt = k / 32U;
    const std::uint32_t nt = n / 32U;
    std::vector<float> out(std::size_t{k} * n, 0.0f);
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(words.data());
    for (std::uint32_t tc = 0; tc < nt; ++tc) {
        for (std::uint32_t tr = 0; tr < kt; ++tr) {
            const std::uint8_t* p = bytes + (((std::size_t{tc} * kt) + tr) * kBfp4ExpertDownPageBytes);
            for (std::uint32_t f = 0; f < 4U; ++f) {
                const std::uint32_t kr = (f / 2U) * 16U;
                const std::uint32_t nc = (f % 2U) * 16U;
                for (std::uint32_t fr = 0; fr < 16U; ++fr) {
                    const std::uint8_t e = p[(16U * f) + fr];
                    const float scale = (e == 0U) ? 0.0f : std::ldexp(1.0f, static_cast<int>(e) - 129);
                    for (std::uint32_t fc = 0; fc < 16U; ++fc) {
                        const std::uint8_t byte = p[64U + (128U * f) + (8U * fr) + (fc / 2U)];
                        const std::uint8_t code = (fc & 1U) ? (byte >> 4U) : (byte & 0x0FU);
                        const int mag = code & 0x7;
                        const float val = (mag == 0) ? 0.0f : ((code & 0x8) ? -float(mag) : float(mag)) * scale;
                        const std::uint32_t kr_full = (tr * 32U) + kr + fr;
                        const std::uint32_t nc_full = (tc * 32U) + nc + fc;
                        out[(std::size_t{kr_full} * n) + nc_full] = val;
                    }
                }
            }
        }
    }
    return out;
}

// Reorders N-major [nt, kt] packed Bfp4_b slot words to row-major [kt, nt] BFLOAT4_B TILE device tensor.
Tensor make_bfp4_tile_weight_from_slot(
    ttnn::MeshDevice& dev, std::span<const std::uint32_t> slot_words, std::uint32_t k, std::uint32_t n) {
    const std::uint32_t kt = k / 32U;
    const std::uint32_t nt = n / 32U;
    std::vector<std::uint32_t> kmajor(std::size_t{kt} * nt * kBfp4ExpertDownPageWords);
    for (std::uint32_t tr = 0; tr < kt; ++tr) {
        for (std::uint32_t tc = 0; tc < nt; ++tc) {
            const std::size_t src_page = (std::size_t{tc} * kt) + tr;
            const std::size_t dst_page = (std::size_t{tr} * nt) + tc;
            std::memcpy(
                kmajor.data() + (dst_page * kBfp4ExpertDownPageWords),
                slot_words.data() + (src_page * kBfp4ExpertDownPageWords),
                kBfp4ExpertDownPageWords * sizeof(std::uint32_t));
        }
    }
    return Tensor(HostBuffer(std::move(kmajor)), make_spec(DataType::BFLOAT4_B, {1, 1, k, n}, Layout::TILE))
        .to_device(&dev, kDram);
}

// Independent host FP64 oracle for rows [0, m_live).
std::vector<float> host_fp64_oracle(
    std::span<const float> h_vals,
    const std::vector<std::vector<float>>& w_dec_slots,
    std::span<const std::uint16_t> idx,
    std::uint32_t m_live,
    std::uint32_t k,
    std::uint32_t n) {
    std::vector<double> acc(std::size_t{m_live} * n, 0.0);
    for (std::uint32_t g = 0; g < idx.size(); ++g) {
        if (idx[g] == kBfp4ExpertDownPad) {
            continue;
        }
        const auto& w = w_dec_slots[idx[g]];
        const std::size_t h_off = std::size_t{g} * 32U * k;
        for (std::uint32_t r = 0; r < m_live; ++r) {
            for (std::uint32_t c = 0; c < n; ++c) {
                double dot = 0.0;
                for (std::uint32_t j = 0; j < k; ++j) {
                    dot += double(h_vals[h_off + (std::size_t{r} * k) + j]) * double(w[(std::size_t{j} * n) + c]);
                }
                acc[(std::size_t{r} * n) + c] += dot;
            }
        }
    }
    std::vector<float> out(acc.size());
    for (std::size_t i = 0; i < acc.size(); ++i) {
        out[i] = static_cast<float>(acc[i]);
    }
    return out;
}

double rel_l2(std::span<const float> got, std::span<const float> ref) {
    REQUIRE(got.size() == ref.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

// Device reference: per-group BFLOAT4_B LoFi ttnn::matmul (FP32 dest acc, exact 1D K-order) + ascending FP32 ttnn::add
// starting from +0.0f.
std::vector<float> device_matmul_add_reference(
    ttnn::MeshDevice& dev,
    std::span<const float> h_vals,
    const std::vector<Tensor>& w_slot_tensors,
    std::span<const std::uint16_t> idx,
    std::uint32_t k,
    std::uint32_t n,
    MathFidelity fidelity = MathFidelity::LoFi) {
    ttnn::WormholeComputeKernelConfig ccfg{
        .math_fidelity = fidelity,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = false,
    };
    const std::uint32_t kt = k / 32U;
    const std::uint32_t nt = n / 32U;
    const CoreCoord grid = dev.compute_with_storage_grid_size();
    const std::uint32_t cores_x = std::min<std::uint32_t>(static_cast<std::uint32_t>(grid.x), nt);
    const std::uint32_t per_core_n = (nt + cores_x - 1U) / cores_x;
    ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig pcfg{
        .compute_with_storage_grid_size = CoreCoord{cores_x, 1},
        .in0_block_w = kt,
        .out_subblock_h = 1,
        .out_subblock_w = 1,
        .out_block_h = 1,
        .out_block_w = per_core_n,
        .per_core_M = 1,
        .per_core_N = per_core_n,
        .fuse_batch = true,
        .fused_activation = std::nullopt,
        .mcast_in0 = true,
    };

    Tensor acc = ttnn::Tensor::from_vector(
        std::vector<float>(std::size_t{32} * n, 0.0f), make_spec(DataType::FLOAT32, {1, 1, 32, n}), &dev);
    for (std::uint32_t g = 0; g < idx.size(); ++g) {
        if (idx[g] == kBfp4ExpertDownPad) {
            continue;
        }
        std::vector<bfloat16> hg(std::size_t{32} * k);
        const std::size_t off = std::size_t{g} * 32U * k;
        for (std::size_t i = 0; i < hg.size(); ++i) {
            hg[i] = bfloat16(h_vals[off + i]);
        }
        Tensor hg_t = Tensor::from_vector(hg, make_spec(DataType::BFLOAT16, {1, 1, 32, k}), &dev);
        Tensor yg = ttnn::matmul(
            hg_t, w_slot_tensors[idx[g]], false, false, kDram, DataType::FLOAT32, pcfg, std::nullopt, ccfg);
        acc = ttnn::add(acc, yg, DataType::FLOAT32, kDram);
    }
    return acc.to_vector<float>();
}

Tensor make_h_tensor(ttnn::MeshDevice& dev, std::span<const float> h_vals, std::uint32_t g, std::uint32_t k) {
    std::vector<bfloat16> bf(h_vals.size());
    for (std::size_t i = 0; i < h_vals.size(); ++i) {
        bf[i] = bfloat16(h_vals[i]);
    }
    return Tensor::from_vector(bf, make_spec(DataType::BFLOAT16, {1, g, 32, k}), &dev);
}

Tensor make_buffer_view(const Tensor& base, const TensorSpec& view_spec, std::uint64_t offset) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    auto config = std::get<tt::tt_metal::distributed::ReplicatedBufferConfig>(buffer.global_config());
    config.size = view_spec.compute_packed_buffer_size_bytes();
    auto local = buffer.device_local_config();
    local.page_size = view_spec.compute_page_size_bytes();
    auto part =
        tt::tt_metal::distributed::MeshBuffer::create(config, local, buffer.device(), buffer.address() + offset);
    return Tensor(ttnn::DeviceStorage(
        base.device_storage(),
        tt::tt_metal::mesh_tensor_from_buffer_with_topology(std::move(*part), view_spec, base.tensor_topology())));
}

Tensor pack_bf16_nmajor(ttnn::MeshDevice& dev, std::span<const float> vals, std::uint32_t k, std::uint32_t n) {
    const Tensor w_inter = ttnn::typecast(
        Tensor::from_vector(
            std::vector<float>(vals.begin(), vals.end()), make_spec(DataType::FLOAT32, {1, 1, k, n}), &dev),
        DataType::BFLOAT16);
    const DenseStreamDeviceInfo info = ttiom::ops::dense_stream_device_info(dev);
    const ttiom::ops::DenseStreamPlan plan = ttiom::ops::plan_dense_stream(
        k, n, info, ttiom::ops::DenseStreamConfig{}, DataType::BFLOAT16, DataType::BFLOAT16);
    const std::size_t tile_bytes = ttiom::ops::detail::dense_stream_tile_bytes(DataType::BFLOAT16);
    const Tensor cpu_t = w_inter.cpu();
    const auto span = tt::tt_metal::host_buffer::get_as<bfloat16>(cpu_t);
    const auto bytes = std::as_bytes(span);
    std::vector<std::byte> raw(bytes.begin(), bytes.end());
    raw.resize(std::size_t{plan.kt} * plan.banks * plan.nt_per_bank * tile_bytes, std::byte{0});
    ttiom::ops::pack_bank_local_nmajor_inplace(raw, tile_bytes, plan.kt, plan.nt, plan.banks);
    const MemoryConfig w_mc = ttiom::ops::weight_memory_config(plan, dev);
    const TensorSpec spec(
        ttnn::Shape({1U, 1U, plan.nt_per_bank * 32U, plan.banks * plan.k}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), w_mc));
    std::vector<bfloat16> typed(raw.size() / sizeof(bfloat16));
    std::memcpy(typed.data(), raw.data(), raw.size());
    return Tensor(HostBuffer(std::move(typed)), spec).to_device(&dev, w_mc);
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("constants match 576 B Bfp4_b page geometry and compact pad sentinel") {
        CHECK(kBfp4ExpertDownPageBytes == 576U);
        CHECK(kBfp4ExpertDownPageWords == 144U);
        CHECK(kBfp4ExpertDownPad == 0xFFFFU);
        CHECK(is_supported_bfp4_expert_down_g(8));
        CHECK(is_supported_bfp4_expert_down_g(16));
        CHECK(is_supported_bfp4_expert_down_g(32));
        CHECK(is_supported_bfp4_expert_down_g(64));
        CHECK(is_supported_bfp4_expert_down_g(128));
        CHECK_FALSE(is_supported_bfp4_expert_down_g(0));
        CHECK_FALSE(is_supported_bfp4_expert_down_g(4));
        CHECK_FALSE(is_supported_bfp4_expert_down_g(24));
        CHECK_FALSE(is_supported_bfp4_expert_down_g(256));
    }

    TEST_CASE("plan_bfp4_expert_down: Qwen4 shape across all G buckets and out layouts") {
        const DenseStreamDeviceInfo dev = make_blackhole_dev();
        for (const std::uint32_t g : {8U, 16U, 32U, 64U, 128U}) {
            for (const bool l1_out : {false, true}) {
                const Bfp4ExpertDownPlan p = plan_bfp4_expert_down(g, 512, 2048, dev, {}, l1_out);
                check_partition_invariants(p);
                CHECK(p.g == g);
                CHECK(p.kt == 16U);
                CHECK(p.nt == 64U);
                CHECK(p.slot_pages == 1024U);
                CHECK(p.kb == 16U);
                CHECK(p.nb == 1U);
                CHECK(p.rect_w == 8U);
                CHECK(p.rect_h == 8U);
                CHECK(p.total_cores == 64U);
                CHECK(p.max_cols_per_core == 1U);
                CHECK(p.out_l1_sharded == l1_out);
                CHECK(p.cb_bytes <= dev.l1_available_bytes);
            }
        }
    }

    TEST_CASE("plan_bfp4_expert_down: mini, odd-N, and large-K shapes") {
        const DenseStreamDeviceInfo dev = make_blackhole_dev();

        // Mini shape K=64, N=64 -> nt=2 -> 2x1 single CoreRange, 1 col/core.
        {
            const Bfp4ExpertDownPlan p = plan_bfp4_expert_down(8, 64, 64, dev);
            check_partition_invariants(p);
            CHECK(p.kt == 2U);
            CHECK(p.nt == 2U);
            CHECK(p.kb == 2U);
            CHECK(p.nb == 1U);
            CHECK(p.rect_w == 2U);
            CHECK(p.rect_h == 1U);
            CHECK(p.total_cores == 2U);
            CHECK(p.max_cols_per_core == 1U);
        }

        // Odd N=416 (nt=13) on 11x10 -> cannot fit 13x1, selects 4x3 = 12 cores (1 core owns 2 cols, 11 own 1).
        {
            const Bfp4ExpertDownPlan p = plan_bfp4_expert_down(16, 128, 416, dev);
            check_partition_invariants(p);
            CHECK(p.nt == 13U);
            CHECK(p.total_cores == 12U);
            CHECK(p.rect_w == 4U);
            CHECK(p.rect_h == 3U);
            CHECK(p.max_cols_per_core == 2U);
            CHECK(p.core_col_count[0] == 2U);
            CHECK(p.core_col_count[1] == 1U);
        }

        // Large K=2048 (kt=64) splits into kb=16, nb=4.
        {
            const Bfp4ExpertDownPlan p = plan_bfp4_expert_down(32, 2048, 2048, dev);
            check_partition_invariants(p);
            CHECK(p.kt == 64U);
            CHECK(p.kb == 16U);
            CHECK(p.nb == 4U);
            CHECK(p.cb_bytes <= dev.l1_available_bytes);
        }

        // Narrow grid (4x4) with N=2048 (nt=64) -> 4x4 = 16 cores, 4 cols/core.
        {
            DenseStreamDeviceInfo small_dev = make_blackhole_dev();
            small_dev.grid_x = 4;
            small_dev.grid_y = 4;
            const Bfp4ExpertDownPlan p = plan_bfp4_expert_down(8, 512, 2048, small_dev);
            check_partition_invariants(p);
            CHECK(p.rect_w == 4U);
            CHECK(p.rect_h == 4U);
            CHECK(p.total_cores == 16U);
            CHECK(p.max_cols_per_core == 4U);
        }
    }

    TEST_CASE("plan_bfp4_expert_down: rejects invalid config, shapes, and insufficient L1") {
        const DenseStreamDeviceInfo dev = make_blackhole_dev();
        CHECK_THROWS_AS(plan_bfp4_expert_down(0, 512, 2048, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_expert_down(12, 512, 2048, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_expert_down(256, 512, 2048, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_expert_down(8, 0, 2048, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_expert_down(8, 500, 2048, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_expert_down(8, 512, 0, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_expert_down(8, 512, 2000, dev), std::invalid_argument);

        Bfp4ExpertDownConfig bad_m0;
        bad_m0.m_live = 0;
        CHECK_THROWS_AS(plan_bfp4_expert_down(8, 512, 2048, dev, bad_m0), std::invalid_argument);

        Bfp4ExpertDownConfig bad_m33;
        bad_m33.m_live = 33;
        CHECK_THROWS_AS(plan_bfp4_expert_down(8, 512, 2048, dev, bad_m33), std::invalid_argument);

        const DenseStreamDeviceInfo tiny_l1 = make_blackhole_dev(8ULL << 10);
        CHECK_THROWS_AS(plan_bfp4_expert_down(8, 512, 2048, tiny_l1), std::invalid_argument);
    }

    TEST_CASE("plan_bfp4_expert_down: cb_bytes accounts for both cb_w and cb_w1 with >= 2 slots each") {
        const DenseStreamDeviceInfo dev = make_blackhole_dev();
        const Bfp4ExpertDownPlan full = plan_bfp4_expert_down(8, 512, 2048, dev);
        REQUIRE(full.kb == 16U);
        REQUIRE(full.ring_w_slots == 4U);
        REQUIRE(full.ring_h_slots == 8U);
        const std::uint64_t expected_w_pair = 2ULL * full.ring_w_slots * full.kb * kBfp4ExpertDownPageBytes;
        const std::uint64_t expected_h = std::uint64_t{full.ring_h_slots} * full.kb * 2048ULL;
        const std::uint64_t expected_out = 2ULL * 4096ULL;
        CHECK(full.cb_bytes > expected_w_pair + expected_h + expected_out);

        // Tight L1 that cannot fit ring_w=4 for both cb_w and cb_w1 (with ring_h=2, kb=16) must fall back to
        // ring_w=2 (2 slots per CB, never 1) or smaller kb while keeping cb_bytes <= l1_available_bytes.
        const DenseStreamDeviceInfo tight = make_blackhole_dev(120ULL << 10);
        const Bfp4ExpertDownPlan p_tight = plan_bfp4_expert_down(8, 512, 2048, tight);
        CHECK(p_tight.ring_w_slots >= 2U);
        CHECK(p_tight.cb_bytes <= tight.l1_available_bytes);
        const std::uint64_t tight_w_pair = 2ULL * p_tight.ring_w_slots * p_tight.kb * kBfp4ExpertDownPageBytes;
        const std::uint64_t tight_h = std::uint64_t{p_tight.ring_h_slots} * p_tight.kb * 2048ULL;
        CHECK(p_tight.cb_bytes >= tight_w_pair + tight_h + expected_out);
    }

    TEST_CASE("select_disjoint_expert_shared_cores yields 16 cores disjoint from bfp4_expert_down 8x8 rect") {
        const DenseStreamDeviceInfo dev = make_blackhole_dev();
        const Bfp4ExpertDownPlan dn = plan_bfp4_expert_down(8, 512, 2048, dev, {}, true);
        REQUIRE(dn.total_cores == 64U);
        const std::vector<CoreCoord> sh_cores = select_disjoint_expert_shared_cores(dev, dn.worker_grid);
        REQUIRE(sh_cores.size() == 16U);
        std::set<std::pair<std::size_t, std::size_t>> occupied;
        for (const CoreCoord& c : dn.cores) {
            occupied.emplace(c.x, c.y);
        }
        std::set<std::pair<std::size_t, std::size_t>> picked;
        for (const CoreCoord& c : sh_cores) {
            CHECK(c.x < dev.grid_x);
            CHECK(c.y < dev.grid_y);
            CHECK(occupied.count({c.x, c.y}) == 0U);
            CHECK(picked.emplace(c.x, c.y).second);
        }
    }
}

TEST_SUITE("device") {
    TEST_CASE("Qwen4 shape: accuracy vs FP64 oracle, bitwise parity vs device reference, and HiFi2 == LoFi") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kG = 8;
        constexpr std::uint32_t kS = 16;
        constexpr std::uint32_t kK = 512;
        constexpr std::uint32_t kN = 2048;
        constexpr std::uint32_t kP = (kK / 32U) * (kN / 32U);

        std::mt19937 gen(20261220U);
        std::normal_distribution<float> nd(0.0f, 0.25f);

        std::vector<std::uint32_t> w_all(std::size_t{kS} * kP * kBfp4ExpertDownPageWords);
        std::vector<std::vector<float>> w_dec(kS);
        std::vector<Tensor> w_ref_slots;
        w_ref_slots.reserve(kS);
        for (std::uint32_t s = 0; s < kS; ++s) {
            std::vector<float> w_kn(std::size_t{kK} * kN);
            for (float& v : w_kn) {
                v = nd(gen);
            }
            const auto slot_words = pack_bfp4_kn_slot(w_kn, kK, kN);
            std::memcpy(
                w_all.data() + (std::size_t{s} * kP * kBfp4ExpertDownPageWords),
                slot_words.data(),
                slot_words.size() * sizeof(std::uint32_t));
            w_dec[s] = decode_bfp4_kn_slot(slot_words, kK, kN);
            w_ref_slots.push_back(make_bfp4_tile_weight_from_slot(dev, slot_words, kK, kN));
        }

        const std::vector<std::uint16_t> idx = {13, 2, 7, kBfp4ExpertDownPad, 2, 15, 0, 9};
        std::vector<float> h_vals(std::size_t{kG} * 32U * kK);
        for (float& v : h_vals) {
            v = static_cast<float>(bfloat16(nd(gen)));
        }

        const Tensor w_t = Tensor::from_vector(
            w_all, make_spec(DataType::UINT32, {1, kS, kP, kBfp4ExpertDownPageWords}, Layout::ROW_MAJOR), &dev);
        const Tensor h_t = make_h_tensor(dev, h_vals, kG, kK);
        const Tensor idx_t =
            Tensor::from_vector(idx, make_spec(DataType::UINT16, {1, 1, 1, kG}, Layout::ROW_MAJOR), &dev);

        const auto dev_ref = device_matmul_add_reference(dev, h_vals, w_ref_slots, idx, kK, kN, MathFidelity::LoFi);

        for (const std::uint32_t m_live : {1U, 4U, 6U, 8U, 16U, 32U}) {
            const Tensor out_lofi = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
            bfp4_expert_down(
                h_t, w_t, idx_t, out_lofi, Bfp4ExpertDownConfig{.fidelity = MathFidelity::LoFi, .m_live = m_live});
            const auto got_lofi = out_lofi.to_vector<float>();

            const auto oracle = host_fp64_oracle(h_vals, w_dec, idx, m_live, kK, kN);
            const double err = rel_l2(std::span<const float>(got_lofi).first(std::size_t{m_live} * kN), oracle);
            CHECK(err < 0.008);

            // Bitwise identity vs device BFLOAT4_B LoFi matmul + ascending FP32 add on live rows.
            CHECK(std::memcmp(got_lofi.data(), dev_ref.data(), std::size_t{m_live} * kN * sizeof(float)) == 0);

            // HiFi2 == LoFi bit-identical on Blackhole Tensix FPU for BF16 x Bfp4_b.
            const Tensor out_hifi2 = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
            bfp4_expert_down(
                h_t, w_t, idx_t, out_hifi2, Bfp4ExpertDownConfig{.fidelity = MathFidelity::HiFi2, .m_live = m_live});
            const auto got_hifi2 = out_hifi2.to_vector<float>();
            CHECK(std::memcmp(got_lofi.data(), got_hifi2.data(), std::size_t{m_live} * kN * sizeof(float)) == 0);
        }

#if TTIOM_TEST_HAS_BFP4_SLOT_MATMUL
        {
            const Tensor y_unfused = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, kG, 32, kN}), &dev);
            const Tensor ref_sum = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
            ttiom::ops::bfp4_slot_matmul(ttiom::ops::SlotMode::grouped, h_t, w_t, idx_t, y_unfused, MathFidelity::LoFi);
            ttiom::ops::slot_sum(y_unfused, ref_sum);
            const auto got_ref_sum = ref_sum.to_vector<float>();

            const Tensor out_fused = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
            bfp4_expert_down(
                h_t, w_t, idx_t, out_fused, Bfp4ExpertDownConfig{.fidelity = MathFidelity::LoFi, .m_live = 32});
            const auto got_fused = out_fused.to_vector<float>();
            CHECK(std::memcmp(got_fused.data(), got_ref_sum.data(), got_fused.size() * sizeof(float)) == 0);
        }
#endif
    }

    TEST_CASE("cancellation: non-associative multi-expert sum proves strict ascending group order") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kG = 8;
        constexpr std::uint32_t kS = 3;
        constexpr std::uint32_t kK = 64;
        constexpr std::uint32_t kN = 64;
        constexpr std::uint32_t kP = (kK / 32U) * (kN / 32U);

        // Slot 0 contributes +2^24, slot 1 contributes +1.0f, slot 2 contributes -2^24 (at k=0, all n).
        // Exact in BF16 and Bfp4_b:
        //   Order [0, 1, 2]: ((0 + 2^24) + 1.0) - 2^24 = 2^24 - 2^24 = 0.0f
        //   Order [0, 2, 1]: ((0 + 2^24) - 2^24) + 1.0 = 0 + 1.0 = 1.0f
        std::vector<std::uint32_t> w_all(std::size_t{kS} * kP * kBfp4ExpertDownPageWords);
        const float slot_vals[kS] = {16777216.0f, 1.0f, -16777216.0f};
        for (std::uint32_t s = 0; s < kS; ++s) {
            std::vector<float> w_kn(std::size_t{kK} * kN, 0.0f);
            for (std::uint32_t c = 0; c < kN; ++c) {
                w_kn[c] = slot_vals[s];  // row k=0
            }
            const auto words = pack_bfp4_kn_slot(w_kn, kK, kN);
            std::memcpy(
                w_all.data() + (std::size_t{s} * kP * kBfp4ExpertDownPageWords),
                words.data(),
                words.size() * sizeof(std::uint32_t));
        }

        std::vector<float> h_vals(std::size_t{kG} * 32U * kK, 0.0f);
        for (std::uint32_t g = 0; g < kG; ++g) {
            for (std::uint32_t r = 0; r < 4U; ++r) {
                h_vals[(std::size_t{g} * 32U * kK) + (std::size_t{r} * kK) + 0U] = 1.0f;
            }
        }
        const Tensor w_t = Tensor::from_vector(
            w_all, make_spec(DataType::UINT32, {1, kS, kP, kBfp4ExpertDownPageWords}, Layout::ROW_MAJOR), &dev);
        const Tensor h_t = make_h_tensor(dev, h_vals, kG, kK);

        const std::vector<std::uint16_t> idx_absorb = {
            0,
            kBfp4ExpertDownPad,
            1,
            kBfp4ExpertDownPad,
            2,
            kBfp4ExpertDownPad,
            kBfp4ExpertDownPad,
            kBfp4ExpertDownPad};
        const std::vector<std::uint16_t> idx_keep = {
            0,
            kBfp4ExpertDownPad,
            2,
            kBfp4ExpertDownPad,
            1,
            kBfp4ExpertDownPad,
            kBfp4ExpertDownPad,
            kBfp4ExpertDownPad};

        for (const std::uint32_t m_live : {1U, 4U}) {
            const Tensor idx_a =
                Tensor::from_vector(idx_absorb, make_spec(DataType::UINT16, {1, 1, 1, kG}, Layout::ROW_MAJOR), &dev);
            const Tensor idx_k =
                Tensor::from_vector(idx_keep, make_spec(DataType::UINT16, {1, 1, 1, kG}, Layout::ROW_MAJOR), &dev);
            const Tensor out_a = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
            const Tensor out_k = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);

            bfp4_expert_down(h_t, w_t, idx_a, out_a, Bfp4ExpertDownConfig{.m_live = m_live});
            bfp4_expert_down(h_t, w_t, idx_k, out_k, Bfp4ExpertDownConfig{.m_live = m_live});

            const auto va = out_a.to_vector<float>();
            const auto vk = out_k.to_vector<float>();
            for (std::uint32_t r = 0; r < m_live; ++r) {
                for (std::uint32_t c = 0; c < kN; ++c) {
                    CHECK(std::bit_cast<std::uint32_t>(va[(std::size_t{r} * kN) + c]) == 0x00000000U);
                    CHECK(vk[(std::size_t{r} * kN) + c] == 1.0f);
                }
            }
        }
    }

    TEST_CASE(
        "compact buckets, padding, repeated slots, all-pad/neg-zero, odd N, multi-block K, and row independence") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t kS = 6;
        constexpr std::uint32_t kK = 64;
        constexpr std::uint32_t kN = 64;
        constexpr std::uint32_t kP = (kK / 32U) * (kN / 32U);

        std::mt19937 gen(1337U);
        std::normal_distribution<float> nd(0.0f, 0.35f);

        std::vector<std::uint32_t> w_all(std::size_t{kS} * kP * kBfp4ExpertDownPageWords);
        std::vector<Tensor> w_ref_slots;
        w_ref_slots.reserve(kS);
        for (std::uint32_t s = 0; s < kS; ++s) {
            std::vector<float> w_kn(std::size_t{kK} * kN);
            for (float& v : w_kn) {
                v = nd(gen);
            }
            const auto words = pack_bfp4_kn_slot(w_kn, kK, kN);
            std::memcpy(
                w_all.data() + (std::size_t{s} * kP * kBfp4ExpertDownPageWords),
                words.data(),
                words.size() * sizeof(std::uint32_t));
            w_ref_slots.push_back(make_bfp4_tile_weight_from_slot(dev, words, kK, kN));
        }
        const Tensor w_t = Tensor::from_vector(
            w_all, make_spec(DataType::UINT32, {1, kS, kP, kBfp4ExpertDownPageWords}, Layout::ROW_MAJOR), &dev);

        // Sweep all compact buckets G in {8, 16, 32, 64, 128} with repeated slots and 0xFFFF pads.
        for (const std::uint32_t g : {8U, 16U, 32U, 64U, 128U}) {
            std::vector<std::uint16_t> idx(g, kBfp4ExpertDownPad);
            for (std::uint32_t i = 0; i < g; ++i) {
                if (i % 5U != 0U) {
                    idx[i] = static_cast<std::uint16_t>((i * 3U) % kS);
                }
            }
            std::vector<float> h_vals(std::size_t{g} * 32U * kK);
            for (float& v : h_vals) {
                v = static_cast<float>(bfloat16(nd(gen)));
            }
            const Tensor h_t = make_h_tensor(dev, h_vals, g, kK);
            const Tensor idx_t =
                Tensor::from_vector(idx, make_spec(DataType::UINT16, {1, 1, 1, g}, Layout::ROW_MAJOR), &dev);
            const auto ref = device_matmul_add_reference(dev, h_vals, w_ref_slots, idx, kK, kN, MathFidelity::LoFi);

            const std::uint32_t m_live = (g == 8U) ? 2U : ((g == 16U) ? 1U : 4U);
            const Tensor out = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
            bfp4_expert_down(h_t, w_t, idx_t, out, Bfp4ExpertDownConfig{.m_live = m_live});
            const auto got = out.to_vector<float>();
            CHECK(std::memcmp(got.data(), ref.data(), std::size_t{m_live} * kN * sizeof(float)) == 0);
        }

        // All-0xFFFF pad and all-(-0.0f) produce canonical +0.0f (signbit == false) even over sentinel out.
        {
            constexpr std::uint32_t g = 8;
            const std::vector<float> sentinel(std::size_t{32} * kN, -42.5f);
            const std::vector<std::uint16_t> all_pad(g, kBfp4ExpertDownPad);
            std::vector<float> h_neg0(std::size_t{g} * 32U * kK, -0.0f);
            const Tensor h_t = make_h_tensor(dev, h_neg0, g, kK);
            const Tensor idx_pad =
                Tensor::from_vector(all_pad, make_spec(DataType::UINT16, {1, 1, 1, g}, Layout::ROW_MAJOR), &dev);
            const Tensor out_pad = Tensor::from_vector(sentinel, make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);

            bfp4_expert_down(h_t, w_t, idx_pad, out_pad, Bfp4ExpertDownConfig{.m_live = 4});
            const auto v_pad = out_pad.to_vector<float>();
            for (const float v : v_pad) {
                CHECK(std::bit_cast<std::uint32_t>(v) == 0x00000000U);
            }

            // Active experts with -0.0f activations and 0.0f weights -> canonical +0.0f.
            const std::vector<std::uint32_t> w_zero(std::size_t{2} * kP * kBfp4ExpertDownPageWords, 0U);
            const Tensor wz_t = Tensor::from_vector(
                w_zero, make_spec(DataType::UINT32, {1, 2, kP, kBfp4ExpertDownPageWords}, Layout::ROW_MAJOR), &dev);
            const std::vector<std::uint16_t> idx_act = {0, 1, 0, 1, 0, 1, 0, 1};
            const Tensor idx_act_t =
                Tensor::from_vector(idx_act, make_spec(DataType::UINT16, {1, 1, 1, g}, Layout::ROW_MAJOR), &dev);
            const Tensor out_neg0 = Tensor::from_vector(sentinel, make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
            bfp4_expert_down(h_t, wz_t, idx_act_t, out_neg0, Bfp4ExpertDownConfig{.m_live = 4});
            const auto v_neg0 = out_neg0.to_vector<float>();
            for (const float v : v_neg0) {
                CHECK(std::bit_cast<std::uint32_t>(v) == 0x00000000U);
            }
        }

        // Row independence at M_live = 4: mutating rows 1..3 of h does not change row 0 bits.
        {
            constexpr std::uint32_t g = 8;
            const std::vector<std::uint16_t> idx = {0, 1, 2, 3, 4, 5, 0, 2};
            std::vector<float> h_a(std::size_t{g} * 32U * kK);
            for (float& v : h_a) {
                v = static_cast<float>(bfloat16(nd(gen)));
            }
            std::vector<float> h_b = h_a;
            for (std::uint32_t gi = 0; gi < g; ++gi) {
                for (std::uint32_t r = 1U; r < 32U; ++r) {
                    for (std::uint32_t j = 0; j < kK; ++j) {
                        h_b[(std::size_t{gi} * 32U * kK) + (std::size_t{r} * kK) + j] =
                            static_cast<float>(bfloat16(nd(gen) * 10.0f));
                    }
                }
            }
            const Tensor ha_t = make_h_tensor(dev, h_a, g, kK);
            const Tensor hb_t = make_h_tensor(dev, h_b, g, kK);
            const Tensor idx_t =
                Tensor::from_vector(idx, make_spec(DataType::UINT16, {1, 1, 1, g}, Layout::ROW_MAJOR), &dev);
            const Tensor out_a = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
            const Tensor out_b = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);

            bfp4_expert_down(ha_t, w_t, idx_t, out_a, Bfp4ExpertDownConfig{.m_live = 4});
            bfp4_expert_down(hb_t, w_t, idx_t, out_b, Bfp4ExpertDownConfig{.m_live = 4});
            const auto va = out_a.to_vector<float>();
            const auto vb = out_b.to_vector<float>();
            CHECK(std::memcmp(va.data(), vb.data(), std::size_t{kN} * sizeof(float)) == 0);
        }

        // Non-divisible N=416 (nt=13 -> 4x3 grid with idle cores on pass 1) and multi-block K=1024 (kb=16, nb=2).
        {
            constexpr std::uint32_t g = 8;
            constexpr std::uint32_t k_big = 1024;
            constexpr std::uint32_t n_odd = 416;
            constexpr std::uint32_t p_odd = (k_big / 32U) * (n_odd / 32U);
            constexpr std::uint32_t s_odd = 2;
            std::vector<std::uint32_t> w_odd(std::size_t{s_odd} * p_odd * kBfp4ExpertDownPageWords);
            std::vector<Tensor> w_odd_ref;
            for (std::uint32_t s = 0; s < s_odd; ++s) {
                std::vector<float> w_kn(std::size_t{k_big} * n_odd);
                for (float& v : w_kn) {
                    v = nd(gen);
                }
                const auto words = pack_bfp4_kn_slot(w_kn, k_big, n_odd);
                std::memcpy(
                    w_odd.data() + (std::size_t{s} * p_odd * kBfp4ExpertDownPageWords),
                    words.data(),
                    words.size() * sizeof(std::uint32_t));
                w_odd_ref.push_back(make_bfp4_tile_weight_from_slot(dev, words, k_big, n_odd));
            }
            const std::vector<std::uint16_t> idx = {0, 1, kBfp4ExpertDownPad, 0, kBfp4ExpertDownPad, 1, 0, 1};
            std::vector<float> h_odd(std::size_t{g} * 32U * k_big);
            for (float& v : h_odd) {
                v = static_cast<float>(bfloat16(nd(gen)));
            }
            const Tensor w_odd_t = Tensor::from_vector(
                w_odd,
                make_spec(DataType::UINT32, {1, s_odd, p_odd, kBfp4ExpertDownPageWords}, Layout::ROW_MAJOR),
                &dev);
            const Tensor h_odd_t = make_h_tensor(dev, h_odd, g, k_big);
            const Tensor idx_t =
                Tensor::from_vector(idx, make_spec(DataType::UINT16, {1, 1, 1, g}, Layout::ROW_MAJOR), &dev);
            const Tensor out_odd = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, n_odd}), &dev);

            bfp4_expert_down(h_odd_t, w_odd_t, idx_t, out_odd, Bfp4ExpertDownConfig{.m_live = 2});
            const auto got = out_odd.to_vector<float>();
            const auto ref = device_matmul_add_reference(dev, h_odd, w_odd_ref, idx, k_big, n_odd, MathFidelity::LoFi);
            CHECK(std::memcmp(got.data(), ref.data(), std::size_t{2} * n_odd * sizeof(float)) == 0);
        }
    }

    TEST_CASE("validation: invalid inputs throw std::invalid_argument before enqueuing") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t g = 8;
        constexpr std::uint32_t s = 2;
        constexpr std::uint32_t k = 64;
        constexpr std::uint32_t n = 64;
        constexpr std::uint32_t p = (k / 32U) * (n / 32U);

        const Tensor h = ttnn::create_device_tensor(make_spec(DataType::BFLOAT16, {1, g, 32, k}), &dev);
        const Tensor w = ttnn::create_device_tensor(
            make_spec(DataType::UINT32, {1, s, p, kBfp4ExpertDownPageWords}, Layout::ROW_MAJOR), &dev);
        const Tensor idx =
            ttnn::create_device_tensor(make_spec(DataType::UINT16, {1, 1, 1, g}, Layout::ROW_MAJOR), &dev);
        const Tensor out = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, n}), &dev);

        // Host tensor.
        const Tensor host_out = Tensor::from_vector(
            std::vector<float>(std::size_t{32} * n, 0.0f), make_spec(DataType::FLOAT32, {1, 1, 32, n}));
        CHECK_THROWS_AS(bfp4_expert_down(h, w, idx, host_out), std::invalid_argument);

        // Wrong rank.
        const Tensor h_r3 = ttnn::create_device_tensor(make_spec(DataType::BFLOAT16, {g, 32, k}), &dev);
        const Tensor out_r3 = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 32, n}), &dev);
        CHECK_THROWS_AS(bfp4_expert_down(h_r3, w, idx, out), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_expert_down(h, w, idx, out_r3), std::invalid_argument);

        // Unsupported G.
        const Tensor h_g4 = ttnn::create_device_tensor(make_spec(DataType::BFLOAT16, {1, 4, 32, k}), &dev);
        const Tensor idx_g4 =
            ttnn::create_device_tensor(make_spec(DataType::UINT16, {1, 1, 1, 4}, Layout::ROW_MAJOR), &dev);
        CHECK_THROWS_AS(bfp4_expert_down(h_g4, w, idx_g4, out), std::invalid_argument);

        // Bad w_down width != 144 or P != kt*nt.
        const Tensor w_bad_width =
            ttnn::create_device_tensor(make_spec(DataType::UINT32, {1, s, p, 128}, Layout::ROW_MAJOR), &dev);
        const Tensor w_bad_p = ttnn::create_device_tensor(
            make_spec(DataType::UINT32, {1, s, p + 1, kBfp4ExpertDownPageWords}, Layout::ROW_MAJOR), &dev);
        CHECK_THROWS_AS(bfp4_expert_down(h, w_bad_width, idx, out), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_expert_down(h, w_bad_p, idx, out), std::invalid_argument);

        // Wrong dtype / layout / memory.
        const Tensor h_fp32 = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, g, 32, k}), &dev);
        const Tensor h_rm =
            ttnn::create_device_tensor(make_spec(DataType::BFLOAT16, {1, g, 32, k}, Layout::ROW_MAJOR), &dev);
        const Tensor h_l1 =
            ttnn::create_device_tensor(make_spec(DataType::BFLOAT16, {1, g, 32, k}, Layout::TILE, kL1), &dev);
        const Tensor w_tile = ttnn::create_device_tensor(
            make_spec(DataType::UINT32, {1, s, p, kBfp4ExpertDownPageWords}, Layout::TILE), &dev);
        const Tensor idx_u32 =
            ttnn::create_device_tensor(make_spec(DataType::UINT32, {1, 1, 1, g}, Layout::ROW_MAJOR), &dev);
        const Tensor idx_l1 =
            ttnn::create_device_tensor(make_spec(DataType::UINT16, {1, 1, 1, g}, Layout::ROW_MAJOR, kL1), &dev);
        const Tensor out_bf16 = ttnn::create_device_tensor(make_spec(DataType::BFLOAT16, {1, 1, 32, n}), &dev);
        const Tensor out_rm =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, n}, Layout::ROW_MAJOR), &dev);
        CHECK_THROWS_AS(bfp4_expert_down(h_fp32, w, idx, out), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_expert_down(h_rm, w, idx, out), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_expert_down(h_l1, w, idx, out), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_expert_down(h, w_tile, idx, out), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_expert_down(h, w, idx_u32, out), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_expert_down(h, w, idx_l1, out), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_expert_down(h, w, idx, out_bf16), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_expert_down(h, w, idx, out_rm), std::invalid_argument);

        // Invalid m_live.
        CHECK_THROWS_AS(bfp4_expert_down(h, w, idx, out, Bfp4ExpertDownConfig{.m_live = 0}), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_expert_down(h, w, idx, out, Bfp4ExpertDownConfig{.m_live = 33}), std::invalid_argument);

        // Aliased out (overlapping h's buffer).
        const Tensor out_alias_h = make_buffer_view(h, make_spec(DataType::FLOAT32, {1, 1, 32, n}), 0);
        CHECK_THROWS_AS(bfp4_expert_down(h, w, idx, out_alias_h), std::invalid_argument);

        // Invalid live_rows_table (wrong dtype, layout, volume, or sharded).
        const Tensor live_u16 =
            ttnn::create_device_tensor(make_spec(DataType::UINT16, {1, 1, 1, 1}, Layout::ROW_MAJOR), &dev);
        const Tensor live_tile =
            ttnn::create_device_tensor(make_spec(DataType::UINT32, {1, 1, 32, 32}, Layout::TILE), &dev);
        const Tensor live_vol2 =
            ttnn::create_device_tensor(make_spec(DataType::UINT32, {1, 1, 1, 2}, Layout::ROW_MAJOR), &dev);
        CHECK_THROWS_AS(bfp4_expert_down(h, w, idx, out, {}, live_u16), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_expert_down(h, w, idx, out, {}, live_tile), std::invalid_argument);
        CHECK_THROWS_AS(bfp4_expert_down(h, w, idx, out, {}, live_vol2), std::invalid_argument);

        // Invalid L1 out (interleaved L1 instead of WIDTH_SHARDED, or wrong shard shape).
        const Tensor out_l1_inter =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, n}, Layout::TILE, kL1), &dev);
        CHECK_THROWS_AS(bfp4_expert_down(h, w, idx, out_l1_inter), std::invalid_argument);
    }

    TEST_CASE("Direct16c L1 WIDTH_SHARDED out, DRAM/L1 live_rows_table, zero-alloc, and Metal trace replay") {
        auto& dev = ttiom::test::dense::device();
        const DenseStreamDeviceInfo dev_info = ttiom::ops::dense_stream_device_info(dev);
        const MemoryConfig l1_16c = ttiom::ops::gr_up_mix_output_l1_memory_config(dev_info, DataType::FLOAT32);

        constexpr std::uint32_t kG = 8;
        constexpr std::uint32_t kS = 8;
        constexpr std::uint32_t kK = 512;
        constexpr std::uint32_t kN = 2048;
        constexpr std::uint32_t kP = (kK / 32U) * (kN / 32U);

        std::mt19937 gen(424242U);
        std::normal_distribution<float> nd(0.0f, 0.25f);

        auto build_w = [&](std::uint32_t seed_off) {
            std::mt19937 g2(424242U + seed_off);
            std::vector<std::uint32_t> w_all(std::size_t{kS} * kP * kBfp4ExpertDownPageWords);
            for (std::uint32_t s = 0; s < kS; ++s) {
                std::vector<float> w_kn(std::size_t{kK} * kN);
                for (float& v : w_kn) {
                    v = nd(g2);
                }
                const auto words = pack_bfp4_kn_slot(w_kn, kK, kN);
                std::memcpy(
                    w_all.data() + (std::size_t{s} * kP * kBfp4ExpertDownPageWords),
                    words.data(),
                    words.size() * sizeof(std::uint32_t));
            }
            return Tensor::from_vector(
                w_all, make_spec(DataType::UINT32, {1, kS, kP, kBfp4ExpertDownPageWords}, Layout::ROW_MAJOR), &dev);
        };

        auto build_h = [&](std::uint32_t seed_off) {
            std::mt19937 g2(777777U + seed_off);
            std::vector<float> h_vals(std::size_t{kG} * 32U * kK);
            for (float& v : h_vals) {
                v = static_cast<float>(bfloat16(nd(g2)));
            }
            return make_h_tensor(dev, h_vals, kG, kK);
        };

        const Tensor w_a = build_w(0);
        const Tensor w_b = build_w(100);
        const Tensor h_a = build_h(0);
        const Tensor h_b = build_h(100);

        const std::vector<std::uint16_t> idx_1 = {5, 1, 7, kBfp4ExpertDownPad, 3, 1, 0, 6};
        const std::vector<std::uint16_t> idx_2 = {2, 4, 0, 6, 7, kBfp4ExpertDownPad, 5, 3};
        const std::vector<std::uint16_t> idx_pad(kG, kBfp4ExpertDownPad);

        Tensor idx_a = Tensor::from_vector(idx_1, make_spec(DataType::UINT16, {1, 1, 1, kG}, Layout::ROW_MAJOR), &dev);
        Tensor idx_b = Tensor::from_vector(idx_2, make_spec(DataType::UINT16, {1, 1, 1, kG}, Layout::ROW_MAJOR), &dev);

        Tensor live_dram = Tensor::from_vector(
            std::vector<std::uint32_t>{1U}, make_spec(DataType::UINT32, {1, 1, 1, 1}, Layout::ROW_MAJOR, kDram), &dev);
        Tensor live_l1 = Tensor::from_vector(
            std::vector<std::uint32_t>{4U}, make_spec(DataType::UINT32, {1, 1, 1, 1}, Layout::ROW_MAJOR, kL1), &dev);

        Tensor out_dram =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, kDram), &dev);
        Tensor out_l1 =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, l1_16c), &dev);

        // 1. DRAM vs Direct16c L1 WIDTH_SHARDED out bitwise identity across M_live in {1, 2, 4, 32} (cfg &
        // live_rows_table).
        for (const std::uint32_t m_live : {1U, 2U, 4U, 32U}) {
            bfp4_expert_down(h_a, w_a, idx_a, out_dram, Bfp4ExpertDownConfig{.m_live = m_live});
            bfp4_expert_down(h_a, w_a, idx_a, out_l1, Bfp4ExpertDownConfig{.m_live = m_live});
            const auto v_dram = out_dram.to_vector<float>();
            const auto v_l1 = out_l1.to_vector<float>();
            CHECK(std::memcmp(v_dram.data(), v_l1.data(), v_dram.size() * sizeof(float)) == 0);
        }

        auto check_tail_rows = [&](const std::vector<float>& out_vals, std::uint32_t m_live, bool all_pad) {
            constexpr std::size_t kTailStart = std::size_t{4} * kN;
            if (all_pad || m_live <= 4U) {
                bool all_pos_zero = true;
                for (std::size_t i = kTailStart; i < out_vals.size(); ++i) {
                    if (std::bit_cast<std::uint32_t>(out_vals[i]) != 0x00000000U) {
                        all_pos_zero = false;
                        break;
                    }
                }
                CHECK(all_pos_zero);
            } else {
                bool any_nonzero = false;
                for (std::size_t i = kTailStart; i < out_vals.size(); ++i) {
                    if (out_vals[i] != 0.0f) {
                        any_nonzero = true;
                        break;
                    }
                }
                CHECK(any_nonzero);
            }
        };

        // Verify live_rows_table (both DRAM and L1) overrides opposing cfg.m_live across the fast_live boundary
        // (1..4 vs 5..32) and matches static cfg.m_live bitwise across all 32 rows.
        for (const std::uint32_t m_live : {1U, 2U, 4U, 32U}) {
            const std::uint32_t opposing_cfg_m_live = (m_live <= 4U) ? 32U : 1U;
            ttnn::copy_to_device(
                Tensor::from_vector(
                    std::vector<std::uint32_t>{m_live}, make_spec(DataType::UINT32, {1, 1, 1, 1}, Layout::ROW_MAJOR)),
                live_dram,
                ttnn::QueueId(0));
            ttnn::copy_to_device(
                Tensor::from_vector(
                    std::vector<std::uint32_t>{m_live}, make_spec(DataType::UINT32, {1, 1, 1, 1}, Layout::ROW_MAJOR)),
                live_l1,
                ttnn::QueueId(0));

            bfp4_expert_down(h_a, w_a, idx_a, out_dram, Bfp4ExpertDownConfig{.m_live = m_live});
            const auto v_static = out_dram.to_vector<float>();
            check_tail_rows(v_static, m_live, false);

            bfp4_expert_down(h_a, w_a, idx_a, out_dram, Bfp4ExpertDownConfig{.m_live = opposing_cfg_m_live}, live_dram);
            const auto v_live_dram = out_dram.to_vector<float>();
            CHECK(std::memcmp(v_static.data(), v_live_dram.data(), v_static.size() * sizeof(float)) == 0);

            bfp4_expert_down(h_a, w_a, idx_a, out_l1, Bfp4ExpertDownConfig{.m_live = opposing_cfg_m_live}, live_l1);
            const auto v_live_l1 = out_l1.to_vector<float>();
            CHECK(std::memcmp(v_static.data(), v_live_l1.data(), v_static.size() * sizeof(float)) == 0);
        }

        // 2. Program cache reuse across distinct buffer addresses & zero dynamic device allocations (DRAM + L1).
        const std::size_t entries_before = dev.num_program_cache_entries();
        ttiom::test::dense::expect_no_allocation(dev, [&] {
            bfp4_expert_down(h_b, w_b, idx_b, out_dram, Bfp4ExpertDownConfig{.m_live = 1}, live_dram);
            bfp4_expert_down(h_b, w_b, idx_b, out_l1, Bfp4ExpertDownConfig{.m_live = 1}, live_l1);
        });
        CHECK(dev.num_program_cache_entries() == entries_before);

        // 3. Metal trace capture/replay with distinct buffer addresses, mutated idx, and mutated live_rows_table
        // crossing the fast_live boundary in both directions (DRAM: 1 -> 4 -> 32 -> 1; L1: 1 -> 32 -> 4 -> 2).
        Tensor eager_dram =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, kDram), &dev);
        Tensor eager_l1 =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, l1_16c), &dev);

        const auto trace = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        bfp4_expert_down(h_a, w_a, idx_a, out_dram, Bfp4ExpertDownConfig{.m_live = 1}, live_dram);
        bfp4_expert_down(h_b, w_b, idx_b, out_l1, Bfp4ExpertDownConfig{.m_live = 32}, live_l1);
        ttnn::operations::trace::end_trace_capture(&dev, trace, ttnn::QueueId(0));

        struct ReplayStep {
            std::uint32_t m_a;
            std::uint32_t m_b;
            const std::vector<std::uint16_t>* ia;
            const std::vector<std::uint16_t>* ib;
        };
        const ReplayStep steps[] = {
            {1U, 1U, &idx_1, &idx_2},
            {4U, 32U, &idx_2, &idx_1},
            {32U, 4U, &idx_1, &idx_2},
            {1U, 2U, &idx_pad, &idx_2},
        };
        for (const auto& st : steps) {
            ttnn::copy_to_device(
                Tensor::from_vector(*st.ia, make_spec(DataType::UINT16, {1, 1, 1, kG}, Layout::ROW_MAJOR)),
                idx_a,
                ttnn::QueueId(0));
            ttnn::copy_to_device(
                Tensor::from_vector(*st.ib, make_spec(DataType::UINT16, {1, 1, 1, kG}, Layout::ROW_MAJOR)),
                idx_b,
                ttnn::QueueId(0));
            ttnn::copy_to_device(
                Tensor::from_vector(
                    std::vector<std::uint32_t>{st.m_a}, make_spec(DataType::UINT32, {1, 1, 1, 1}, Layout::ROW_MAJOR)),
                live_dram,
                ttnn::QueueId(0));
            ttnn::copy_to_device(
                Tensor::from_vector(
                    std::vector<std::uint32_t>{st.m_b}, make_spec(DataType::UINT32, {1, 1, 1, 1}, Layout::ROW_MAJOR)),
                live_l1,
                ttnn::QueueId(0));

            ttnn::operations::trace::execute_trace(&dev, trace, ttnn::QueueId(0), false);
            const auto traced_dram = out_dram.to_vector<float>();
            const auto traced_l1 = out_l1.to_vector<float>();

            bfp4_expert_down(h_a, w_a, idx_a, eager_dram, Bfp4ExpertDownConfig{.m_live = st.m_a});
            bfp4_expert_down(h_b, w_b, idx_b, eager_l1, Bfp4ExpertDownConfig{.m_live = st.m_b});
            const auto ref_dram = eager_dram.to_vector<float>();
            const auto ref_l1 = eager_l1.to_vector<float>();

            CHECK(std::memcmp(traced_dram.data(), ref_dram.data(), traced_dram.size() * sizeof(float)) == 0);
            CHECK(std::memcmp(traced_l1.data(), ref_l1.data(), traced_l1.size() * sizeof(float)) == 0);
            check_tail_rows(traced_dram, st.m_a, st.ia == &idx_pad);
            check_tail_rows(traced_l1, st.m_b, st.ib == &idx_pad);
            if (st.ia == &idx_pad) {
                for (const float v : traced_dram) {
                    CHECK(std::bit_cast<std::uint32_t>(v) == 0x00000000U);
                }
            }
        }
        ttnn::operations::trace::release_trace(&dev, trace);
    }

    TEST_CASE(
        "bfp4_expert_down_with_shared: bitwise parity vs standalone across G/M_live/L1/DRAM, trace, cache, "
        "validation") {
        auto& dev = ttiom::test::dense::device();
        const DenseStreamDeviceInfo dev_info = ttiom::ops::dense_stream_device_info(dev);
        const MemoryConfig l1_bf16_mc = ttiom::ops::gr_up_mix_output_l1_memory_config(dev_info, DataType::BFLOAT16);
        const MemoryConfig l1_fp32_mc = ttiom::ops::gr_up_mix_output_l1_memory_config(dev_info, DataType::FLOAT32);

        constexpr std::uint32_t kS = 8U;
        constexpr std::uint32_t kK = 512U;
        constexpr std::uint32_t kN = 2048U;
        constexpr std::uint32_t kP = (kK / 32U) * (kN / 32U);

        std::mt19937 gen(20261225U);
        std::normal_distribution<float> nd(0.0f, 0.2f);
        auto rand_vec = [&](std::size_t n) {
            std::vector<float> v(n);
            for (float& x : v) {
                x = nd(gen);
            }
            return v;
        };

        // Shared routed-down weights (Bfp4_b N-major slots) and BF16 BankLocalNMajor shared_expert weights.
        std::vector<std::uint32_t> w_all(std::size_t{kS} * kP * kBfp4ExpertDownPageWords);
        for (std::uint32_t s = 0; s < kS; ++s) {
            const auto words = pack_bfp4_kn_slot(rand_vec(std::size_t{kK} * kN), kK, kN);
            std::memcpy(
                w_all.data() + (std::size_t{s} * kP * kBfp4ExpertDownPageWords),
                words.data(),
                words.size() * sizeof(std::uint32_t));
        }
        const Tensor w_routed = Tensor::from_vector(
            w_all, make_spec(DataType::UINT32, {1, kS, kP, kBfp4ExpertDownPageWords}, Layout::ROW_MAJOR), &dev);

        const Tensor w_sh_gate = pack_bf16_nmajor(dev, rand_vec(std::size_t{kN} * kK), kN, kK);
        const Tensor w_sh_up = pack_bf16_nmajor(dev, rand_vec(std::size_t{kN} * kK), kN, kK);
        const Tensor w_sh_down = pack_bf16_nmajor(dev, rand_vec(std::size_t{kK} * kN), kK, kN);

        const Tensor x_dram_a = ttnn::typecast(
            Tensor::from_vector(rand_vec(std::size_t{32} * kN), make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev),
            DataType::BFLOAT16);
        const Tensor x_dram_b = ttnn::typecast(
            Tensor::from_vector(rand_vec(std::size_t{32} * kN), make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev),
            DataType::BFLOAT16);
        const Tensor x_l1_a = ttnn::to_memory_config(x_dram_a, l1_bf16_mc);
        const Tensor x_l1_b = ttnn::to_memory_config(x_dram_b, l1_bf16_mc);

        const Tensor sh_gate =
            Tensor::from_vector(rand_vec(32U), make_spec(DataType::FLOAT32, {1, 1, 32, 1}, Layout::TILE), &dev);

        Tensor ref_dn_dram = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
        Tensor ref_dn_l1 =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, l1_fp32_mc), &dev);
        Tensor ref_sh_dram = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
        Tensor ref_sh_l1 =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, l1_fp32_mc), &dev);

        Tensor conc_dn_dram = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
        Tensor conc_dn_l1 =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, l1_fp32_mc), &dev);
        Tensor conc_sh_dram = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
        Tensor conc_sh_l1 =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, l1_fp32_mc), &dev);

        Tensor live_dev = Tensor::from_vector(
            std::vector<std::uint32_t>{1U}, make_spec(DataType::UINT32, {1, 1, 1, 1}, Layout::ROW_MAJOR), &dev);

        const ExpertSharedConfig sh_cfg{
            .fidelity = MathFidelity::HiFi4, .m_live = 1U, .weight_format = ttiom::ops::WeightFormat::Bf16};

        // 1. Bitwise parity vs standalone bfp4_expert_down + expert_shared across all G buckets, M_live in {1, 2, 4},
        //    0xFFFF pad, DRAM and Direct16c L1 outputs.
        struct ParityCase {
            std::uint32_t g;
            std::uint32_t m_live;
        };
        const ParityCase cases[] = {{8U, 1U}, {16U, 2U}, {32U, 4U}, {64U, 1U}, {128U, 4U}};
        for (const auto& c : cases) {
            CAPTURE(c.g);
            CAPTURE(c.m_live);
            std::vector<std::uint16_t> idx(c.g, kBfp4ExpertDownPad);
            for (std::uint32_t i = 0; i < c.g; ++i) {
                if (i % 4U != 3U) {
                    idx[i] = static_cast<std::uint16_t>((i * 3U) % kS);
                }
            }
            std::vector<float> h_vals = rand_vec(std::size_t{c.g} * 32U * kK);
            for (float& v : h_vals) {
                v = static_cast<float>(bfloat16(v));
            }
            const Tensor h_t = make_h_tensor(dev, h_vals, c.g, kK);
            const Tensor idx_t =
                Tensor::from_vector(idx, make_spec(DataType::UINT16, {1, 1, 1, c.g}, Layout::ROW_MAJOR), &dev);
            ttnn::copy_to_device(
                Tensor::from_vector(
                    std::vector<std::uint32_t>{c.m_live}, make_spec(DataType::UINT32, {1, 1, 1, 1}, Layout::ROW_MAJOR)),
                live_dev,
                ttnn::QueueId(0));

            bfp4_expert_down(h_t, w_routed, idx_t, ref_dn_dram, {}, live_dev);
            expert_shared(x_dram_a, w_sh_gate, w_sh_up, w_sh_down, sh_gate, ref_sh_dram, sh_cfg, live_dev);
            bfp4_expert_down_with_shared(
                h_t,
                w_routed,
                idx_t,
                conc_dn_dram,
                x_dram_a,
                w_sh_gate,
                w_sh_up,
                w_sh_down,
                sh_gate,
                conc_sh_dram,
                {},
                sh_cfg,
                live_dev);

            const auto v_ref_dn = ref_dn_dram.to_vector<float>();
            const auto v_ref_sh = ref_sh_dram.to_vector<float>();
            const auto v_conc_dn = conc_dn_dram.to_vector<float>();
            const auto v_conc_sh = conc_sh_dram.to_vector<float>();
            const std::size_t live_bytes = std::size_t{c.m_live} * kN * sizeof(float);
            CHECK(std::memcmp(v_conc_dn.data(), v_ref_dn.data(), live_bytes) == 0);
            CHECK(std::memcmp(v_conc_sh.data(), v_ref_sh.data(), live_bytes) == 0);

            if (c.g == 8U || c.g == 32U) {
                bfp4_expert_down(h_t, w_routed, idx_t, ref_dn_l1, {}, live_dev);
                expert_shared(x_l1_a, w_sh_gate, w_sh_up, w_sh_down, sh_gate, ref_sh_l1, sh_cfg, live_dev);
                bfp4_expert_down_with_shared(
                    h_t,
                    w_routed,
                    idx_t,
                    conc_dn_l1,
                    x_l1_a,
                    w_sh_gate,
                    w_sh_up,
                    w_sh_down,
                    sh_gate,
                    conc_sh_l1,
                    {},
                    sh_cfg,
                    live_dev);
                const auto v_ref_dn_l1 = ref_dn_l1.to_vector<float>();
                const auto v_ref_sh_l1 = ref_sh_l1.to_vector<float>();
                const auto v_conc_dn_l1 = conc_dn_l1.to_vector<float>();
                const auto v_conc_sh_l1 = conc_sh_l1.to_vector<float>();
                CHECK(std::memcmp(v_conc_dn_l1.data(), v_ref_dn_l1.data(), live_bytes) == 0);
                CHECK(std::memcmp(v_conc_sh_l1.data(), v_ref_sh_l1.data(), live_bytes) == 0);
            }
        }

        // 2. Program-cache reuse with swapped buffers & Metal trace replay == eager across live_rows_table mutations.
        constexpr std::uint32_t kG = 8U;
        const std::vector<std::uint16_t> idx_1 = {0, 2, 4, kBfp4ExpertDownPad, 1, 3, 5, 7};
        const std::vector<std::uint16_t> idx_2 = {7, 5, kBfp4ExpertDownPad, 3, 1, 6, 4, 2};
        const std::vector<std::uint16_t> idx_pad(kG, kBfp4ExpertDownPad);
        const Tensor h_a = make_h_tensor(dev, rand_vec(std::size_t{kG} * 32U * kK), kG, kK);
        const Tensor h_b = make_h_tensor(dev, rand_vec(std::size_t{kG} * 32U * kK), kG, kK);
        Tensor idx_dev =
            Tensor::from_vector(idx_1, make_spec(DataType::UINT16, {1, 1, 1, kG}, Layout::ROW_MAJOR), &dev);

        Tensor dn_l1_b =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, l1_fp32_mc), &dev);
        Tensor sh_l1_b =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, l1_fp32_mc), &dev);
        REQUIRE(dn_l1_b.buffer()->address() != conc_dn_l1.buffer()->address());
        REQUIRE(sh_l1_b.buffer()->address() != conc_sh_l1.buffer()->address());

        const std::size_t entries_warm = dev.num_program_cache_entries();
        ttiom::test::dense::expect_no_allocation(dev, [&] {
            bfp4_expert_down_with_shared(
                h_b,
                w_routed,
                idx_dev,
                dn_l1_b,
                x_l1_b,
                w_sh_gate,
                w_sh_up,
                w_sh_down,
                sh_gate,
                sh_l1_b,
                {},
                sh_cfg,
                live_dev);
        });
        CHECK(dev.num_program_cache_entries() == entries_warm);

        const auto trace = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        bfp4_expert_down_with_shared(
            h_a,
            w_routed,
            idx_dev,
            conc_dn_l1,
            x_l1_a,
            w_sh_gate,
            w_sh_up,
            w_sh_down,
            sh_gate,
            conc_sh_l1,
            {},
            sh_cfg,
            live_dev);
        ttnn::operations::trace::end_trace_capture(&dev, trace, ttnn::QueueId(0));

        struct TraceStep {
            std::uint32_t m_live;
            const std::vector<std::uint16_t>* idx;
        };
        for (const auto& st : {TraceStep{1U, &idx_1}, TraceStep{2U, &idx_2}, TraceStep{4U, &idx_pad}}) {
            ttnn::copy_to_device(
                Tensor::from_vector(*st.idx, make_spec(DataType::UINT16, {1, 1, 1, kG}, Layout::ROW_MAJOR)),
                idx_dev,
                ttnn::QueueId(0));
            ttnn::copy_to_device(
                Tensor::from_vector(
                    std::vector<std::uint32_t>{st.m_live},
                    make_spec(DataType::UINT32, {1, 1, 1, 1}, Layout::ROW_MAJOR)),
                live_dev,
                ttnn::QueueId(0));
            ttnn::operations::trace::execute_trace(&dev, trace, ttnn::QueueId(0), false);
            const auto tr_dn = conc_dn_l1.to_vector<float>();
            const auto tr_sh = conc_sh_l1.to_vector<float>();

            bfp4_expert_down(h_a, w_routed, idx_dev, ref_dn_l1, {}, live_dev);
            expert_shared(x_l1_a, w_sh_gate, w_sh_up, w_sh_down, sh_gate, ref_sh_l1, sh_cfg, live_dev);
            const auto eg_dn = ref_dn_l1.to_vector<float>();
            const auto eg_sh = ref_sh_l1.to_vector<float>();
            const std::size_t live_bytes = std::size_t{st.m_live} * kN * sizeof(float);
            CHECK(std::memcmp(tr_dn.data(), eg_dn.data(), live_bytes) == 0);
            CHECK(std::memcmp(tr_sh.data(), eg_sh.data(), live_bytes) == 0);
        }
        ttnn::operations::trace::release_trace(&dev, trace);

        // 3. Cross-op aliasing & validation rejection.
        CHECK_THROWS_AS(
            bfp4_expert_down_with_shared(
                h_a,
                w_routed,
                idx_dev,
                conc_dn_dram,
                x_dram_a,
                w_sh_gate,
                w_sh_up,
                w_sh_down,
                sh_gate,
                conc_dn_dram,
                {},
                sh_cfg,
                live_dev),
            std::invalid_argument);
        const Tensor dn_alias_x = make_buffer_view(x_dram_a, make_spec(DataType::FLOAT32, {1, 1, 32, kN}), 0);
        CHECK_THROWS_AS(
            bfp4_expert_down_with_shared(
                h_a,
                w_routed,
                idx_dev,
                dn_alias_x,
                x_dram_a,
                w_sh_gate,
                w_sh_up,
                w_sh_down,
                sh_gate,
                conc_sh_dram,
                {},
                sh_cfg,
                live_dev),
            std::invalid_argument);
        const Tensor sh_alias_h = make_buffer_view(h_a, make_spec(DataType::FLOAT32, {1, 1, 32, kN}), 0);
        CHECK_THROWS_AS(
            bfp4_expert_down_with_shared(
                h_a,
                w_routed,
                idx_dev,
                conc_dn_dram,
                x_dram_a,
                w_sh_gate,
                w_sh_up,
                w_sh_down,
                sh_gate,
                sh_alias_h,
                {},
                sh_cfg,
                live_dev),
            std::invalid_argument);
        CHECK_THROWS_AS(
            bfp4_expert_down_with_shared(
                h_a,
                w_routed,
                idx_dev,
                conc_dn_dram,
                x_dram_a,
                w_sh_gate,
                w_sh_up,
                w_sh_down,
                sh_gate,
                conc_sh_dram,
                Bfp4ExpertDownConfig{.m_live = 0},
                sh_cfg,
                std::nullopt),
            std::invalid_argument);
    }

    TEST_CASE("L1 BLOCK_SHARDED h: G=8/16/32, m_live=1/4/32, DRAM & L1 out, chained gate_up->down, trace, validation") {
        using tt::tt_metal::CoreCoord;
        using tt::tt_metal::CoreRange;
        using tt::tt_metal::CoreRangeSet;
        auto& dev = ttiom::test::dense::device();
        const DenseStreamDeviceInfo dev_info = ttiom::ops::dense_stream_device_info(dev);
        const MemoryConfig l1_fp32_mc = ttiom::ops::gr_up_mix_output_l1_memory_config(dev_info, DataType::FLOAT32);

        constexpr std::uint32_t kS = 8U;
        constexpr std::uint32_t kK = 512U;
        constexpr std::uint32_t kN = 2048U;
        constexpr std::uint32_t kP = (kK / 32U) * (kN / 32U);

        std::mt19937 gen(20261226U);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        auto rand_vec = [&](std::size_t n) {
            std::vector<float> v(n);
            for (float& x : v) {
                x = nd(gen);
            }
            return v;
        };

        std::vector<std::uint32_t> w_dn_all(std::size_t{kS} * kP * kBfp4ExpertDownPageWords);
        std::vector<std::uint32_t> w_gu_all(std::size_t{kS} * kP * kBfp4ExpertDownPageWords);
        for (std::uint32_t s = 0; s < kS; ++s) {
            const auto dn_words = pack_bfp4_kn_slot(rand_vec(std::size_t{kK} * kN), kK, kN);
            const auto gu_words = pack_bfp4_kn_slot(rand_vec(std::size_t{kN} * kK), kN, kK);
            std::memcpy(
                w_dn_all.data() + (std::size_t{s} * kP * kBfp4ExpertDownPageWords),
                dn_words.data(),
                dn_words.size() * sizeof(std::uint32_t));
            std::memcpy(
                w_gu_all.data() + (std::size_t{s} * kP * kBfp4ExpertDownPageWords),
                gu_words.data(),
                gu_words.size() * sizeof(std::uint32_t));
        }
        const Tensor w_down = Tensor::from_vector(
            w_dn_all, make_spec(DataType::UINT32, {1, kS, kP, kBfp4ExpertDownPageWords}, Layout::ROW_MAJOR), &dev);
        const Tensor w_gate = Tensor::from_vector(
            w_gu_all, make_spec(DataType::UINT32, {1, kS, kP, kBfp4ExpertDownPageWords}, Layout::ROW_MAJOR), &dev);

        const auto make_l1_h_mc = [](std::uint32_t g) {
            return MemoryConfig(
                TensorMemoryLayout::BLOCK_SHARDED,
                BufferType::L1,
                tt::tt_metal::ShardSpec(
                    CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{7, 7})),
                    {(g / 8U) * 32U, 64U},
                    tt::tt_metal::ShardOrientation::ROW_MAJOR));
        };

        Tensor out_ref_dram = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
        Tensor out_got_dram = ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev);
        Tensor out_ref_l1 =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, l1_fp32_mc), &dev);
        Tensor out_got_l1 =
            ttnn::create_device_tensor(make_spec(DataType::FLOAT32, {1, 1, 32, kN}, Layout::TILE, l1_fp32_mc), &dev);

        // 1. Standalone bfp4_expert_down bitwise parity vs DRAM h across G in {8, 16, 32}, m_live in {1, 4, 32},
        //    both DRAM and L1 outputs.
        for (const std::uint32_t g : {8U, 16U, 32U}) {
            std::vector<std::uint16_t> idx(g, kBfp4ExpertDownPad);
            for (std::uint32_t i = 0; i < g; ++i) {
                if (i % 4U != 2U) {
                    idx[i] = static_cast<std::uint16_t>((i * 3U + 1U) % kS);
                }
            }
            const Tensor idx_t =
                Tensor::from_vector(idx, make_spec(DataType::UINT16, {1, 1, 1, g}, Layout::ROW_MAJOR), &dev);
            const Tensor h_dram = make_h_tensor(dev, rand_vec(std::size_t{g} * 32U * kK), g, kK);
            const Tensor h_l1 = ttnn::to_memory_config(h_dram, make_l1_h_mc(g));

            for (const std::uint32_t m_live : {1U, 4U, 6U, 8U, 16U, 32U}) {
                if (g == 32U && m_live == 32U) {
                    continue;
                }
                const Bfp4ExpertDownConfig cfg{.m_live = m_live};
                bfp4_expert_down(h_dram, w_down, idx_t, out_ref_dram, cfg);
                bfp4_expert_down(h_l1, w_down, idx_t, out_got_dram, cfg);
                const auto ref_d = out_ref_dram.to_vector<float>();
                const auto got_d = out_got_dram.to_vector<float>();
                CHECK_MESSAGE(
                    std::memcmp(ref_d.data(), got_d.data(), ref_d.size() * sizeof(float)) == 0,
                    "DRAM out G=" << g << " m_live=" << m_live);

                bfp4_expert_down(h_dram, w_down, idx_t, out_ref_l1, cfg);
                bfp4_expert_down(h_l1, w_down, idx_t, out_got_l1, cfg);
                const auto ref_l = out_ref_l1.to_vector<float>();
                const auto got_l = out_got_l1.to_vector<float>();
                CHECK_MESSAGE(
                    std::memcmp(ref_l.data(), got_l.data(), ref_l.size() * sizeof(float)) == 0,
                    "L1 out G=" << g << " m_live=" << m_live);
            }
        }

        // 2. Chained bfp4_expert_gate_up -> bfp4_expert_down via L1 BLOCK_SHARDED h + trace replay + zero alloc.
        {
            constexpr std::uint32_t g = 8U;
            const std::vector<std::uint16_t> idx = {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U};
            const Tensor idx_t =
                Tensor::from_vector(idx, make_spec(DataType::UINT16, {1, 1, 1, g}, Layout::ROW_MAJOR), &dev);
            const Tensor x = ttnn::typecast(
                Tensor::from_vector(rand_vec(32U * kN), make_spec(DataType::FLOAT32, {1, 1, 32, kN}), &dev),
                DataType::BFLOAT16);
            const Tensor gw = Tensor::from_vector(
                std::vector<float>(std::size_t{g} * 32U, 0.125f),
                make_spec(DataType::FLOAT32, {1, g, 32, 1}, Layout::TILE),
                &dev);
            Tensor h_dram = ttnn::create_device_tensor(make_spec(DataType::BFLOAT16, {1, g, 32, kK}), &dev);
            Tensor h_l1 = ttnn::create_device_tensor(
                make_spec(DataType::BFLOAT16, {1, g, 32, kK}, Layout::TILE, make_l1_h_mc(g)), &dev);

            ttiom::ops::bfp4_expert_gate_up(x, w_gate, w_gate, idx_t, gw, h_dram, {.m_live = 1U});
            bfp4_expert_down(h_dram, w_down, idx_t, out_ref_l1, {.m_live = 1U});

            ttiom::ops::bfp4_expert_gate_up(x, w_gate, w_gate, idx_t, gw, h_l1, {.m_live = 1U});
            bfp4_expert_down(h_l1, w_down, idx_t, out_got_l1, {.m_live = 1U});
            const auto ref_v = out_ref_l1.to_vector<float>();
            const auto got_v = out_got_l1.to_vector<float>();
            CHECK(std::memcmp(ref_v.data(), got_v.data(), ref_v.size() * sizeof(float)) == 0);

            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            ttiom::ops::bfp4_expert_gate_up(x, w_gate, w_gate, idx_t, gw, h_l1, {.m_live = 1U});
            bfp4_expert_down(h_l1, w_down, idx_t, out_got_l1, {.m_live = 1U});
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
            ttiom::test::dense::expect_no_allocation(
                dev, [&] { ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), true); });
            const auto tr_v = out_got_l1.to_vector<float>();
            CHECK(std::memcmp(ref_v.data(), tr_v.data(), ref_v.size() * sizeof(float)) == 0);
            ttnn::operations::trace::release_trace(&dev, tid);
        }

        // 3. Validation errors on invalid L1 shard specs for h.
        {
            const Tensor idx_t = Tensor::from_vector(
                std::vector<std::uint16_t>(8U, 0U), make_spec(DataType::UINT16, {1, 1, 1, 8}, Layout::ROW_MAJOR), &dev);
            const MemoryConfig bad_col_major(
                TensorMemoryLayout::BLOCK_SHARDED,
                BufferType::L1,
                tt::tt_metal::ShardSpec(
                    CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{7, 7})),
                    {32U, 64U},
                    tt::tt_metal::ShardOrientation::COL_MAJOR));
            const Tensor h_col = ttnn::create_device_tensor(
                make_spec(DataType::BFLOAT16, {1, 8, 32, kK}, Layout::TILE, bad_col_major), &dev);
            CHECK_THROWS_AS(bfp4_expert_down(h_col, w_down, idx_t, out_got_dram), std::invalid_argument);
        }
    }
}
