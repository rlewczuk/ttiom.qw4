// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/bfloat4.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "ttiom/ops/bfp4_prefill_ffn.hpp"
#include "ttiom/ops/bfp4_slot_matmul.hpp"
#include "ttiom/ops/untilize_row_scatter.hpp"

using namespace ttiom::ops;
using tt::tt_metal::BufferType;
using tt::tt_metal::Layout;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;
using ttnn::Tensor;

namespace {

DenseStreamDeviceInfo p150a_device() {
    DenseStreamDeviceInfo info;
    info.banks = 8;
    info.grid_x = 11;
    info.grid_y = 10;
    info.l1_available_bytes = 1350ULL << 10;
    return info;
}

TensorSpec dram_spec(DataType dt, Layout lay, std::vector<std::uint32_t> shape) {
    return TensorSpec(
        ttnn::Shape(std::move(shape)),
        TensorLayout(dt, PageConfig(lay), MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM)));
}

struct OwnedTables {
    Tensor slot_counts;
    Tensor slot_offsets;
    Tensor gather_rows;
    Tensor gather_weights;
    Tensor target_planes;

    Bfp4PrefillFfnTables view() const {
        return Bfp4PrefillFfnTables{
            .slot_counts = slot_counts,
            .slot_offsets = slot_offsets,
            .gather_rows = gather_rows,
            .gather_weights = gather_weights,
            .target_planes = target_planes,
        };
    }
};

OwnedTables make_empty_tables(ttnn::MeshDevice& dev, std::uint32_t slots, std::uint32_t rows, std::uint32_t k) {
    const std::uint32_t total = k * rows;
    return OwnedTables{
        .slot_counts = Tensor::from_vector(
            std::vector<std::uint32_t>(slots, 0U),
            dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, slots}),
            &dev),
        .slot_offsets = Tensor::from_vector(
            std::vector<std::uint32_t>(slots + 1U, 0U),
            dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, slots + 1U}),
            &dev),
        .gather_rows = Tensor::from_vector(
            std::vector<std::uint32_t>(total, kBfp4PrefillFfnSkipRow),
            dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, total}),
            &dev),
        .gather_weights = Tensor::from_vector(
            std::vector<float>(total, 0.0f),
            dram_spec(DataType::FLOAT32, Layout::ROW_MAJOR, {1U, 1U, 1U, total}),
            &dev),
        .target_planes = Tensor::from_vector(
            std::vector<std::uint32_t>(total, kBfp4PrefillFfnSkipRow),
            dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, total}),
            &dev),
    };
}

struct Pick {
    std::uint32_t row = 0U;
    std::uint32_t slot = 0U;
    float weight = 0.0f;
};

struct HostTables {
    std::vector<std::uint32_t> slot_counts;
    std::vector<std::uint32_t> slot_offsets;
    std::vector<std::uint32_t> gather_rows;
    std::vector<float> gather_weights;
    std::vector<std::uint32_t> target_planes;
};

HostTables build_csr_tables(std::uint32_t slots, std::uint32_t rows, std::uint32_t k, std::span<const Pick> picks) {
    const std::uint32_t total = k * rows;
    HostTables ht;
    ht.slot_counts.assign(slots, 0U);
    ht.slot_offsets.assign(slots + 1U, 0U);
    ht.gather_rows.assign(total, kBfp4PrefillFfnSkipRow);
    ht.gather_weights.assign(total, 0.0f);
    ht.target_planes.assign(total, kBfp4PrefillFfnSkipRow);

    std::vector<std::vector<std::pair<std::uint32_t, float>>> per_slot(slots);
    std::vector<std::uint32_t> row_rank(rows, 0U);
    std::vector<Pick> sorted(picks.begin(), picks.end());
    std::sort(sorted.begin(), sorted.end(), [](const Pick& a, const Pick& b) {
        if (a.slot != b.slot) {
            return a.slot < b.slot;
        }
        return a.row < b.row;
    });
    for (const auto& p : sorted) {
        per_slot[p.slot].emplace_back(p.row, p.weight);
    }
    std::uint32_t off = 0U;
    for (std::uint32_t s = 0U; s < slots; ++s) {
        ht.slot_offsets[s] = off;
        ht.slot_counts[s] = static_cast<std::uint32_t>(per_slot[s].size());
        for (const auto& [r, w] : per_slot[s]) {
            const std::uint32_t q = row_rank[r]++;
            ht.gather_rows[off] = r;
            ht.gather_weights[off] = w;
            ht.target_planes[off] = (q * rows) + r;
            ++off;
        }
    }
    ht.slot_offsets[slots] = off;
    return ht;
}

OwnedTables upload_tables(ttnn::MeshDevice& dev, const HostTables& ht) {
    return OwnedTables{
        .slot_counts = Tensor::from_vector(
            ht.slot_counts,
            dram_spec(
                DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, static_cast<std::uint32_t>(ht.slot_counts.size())}),
            &dev),
        .slot_offsets = Tensor::from_vector(
            ht.slot_offsets,
            dram_spec(
                DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, static_cast<std::uint32_t>(ht.slot_offsets.size())}),
            &dev),
        .gather_rows = Tensor::from_vector(
            ht.gather_rows,
            dram_spec(
                DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, static_cast<std::uint32_t>(ht.gather_rows.size())}),
            &dev),
        .gather_weights = Tensor::from_vector(
            ht.gather_weights,
            dram_spec(
                DataType::FLOAT32,
                Layout::ROW_MAJOR,
                {1U, 1U, 1U, static_cast<std::uint32_t>(ht.gather_weights.size())}),
            &dev),
        .target_planes = Tensor::from_vector(
            ht.target_planes,
            dram_spec(
                DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, static_cast<std::uint32_t>(ht.target_planes.size())}),
            &dev),
    };
}

// Pack W [N, K] (row-major) into N-major kn Bfp4_b pages [nt, kt, 144 uint32].
std::vector<std::uint32_t> pack_bfp4_kn_words(std::span<const float> w_nk, std::uint32_t n, std::uint32_t k) {
    const std::uint32_t nt = n / 32U;
    const std::uint32_t kt = k / 32U;
    std::vector<std::uint32_t> out(std::size_t{nt} * kt * kBfp4PrefillFfnPageWords);
    std::vector<float> tile_rm(1024U);
    for (std::uint32_t tc = 0U; tc < nt; ++tc) {
        for (std::uint32_t tr = 0U; tr < kt; ++tr) {
            for (std::uint32_t r = 0U; r < 32U; ++r) {
                for (std::uint32_t c = 0U; c < 32U; ++c) {
                    tile_rm[(r * 32U) + c] = w_nk[(std::size_t{(tc * 32U) + c} * k) + ((tr * 32U) + r)];
                }
            }
            const auto packed = pack_as_bfp4_tiles<float>(ttsl::make_const_span(tile_rm), true, false);
            REQUIRE(packed.size() == kBfp4PrefillFfnPageWords);
            std::memcpy(
                out.data() + ((std::size_t{tc} * kt + tr) * kBfp4PrefillFfnPageWords),
                packed.data(),
                kBfp4PrefillFfnPageBytes);
        }
    }
    return out;
}

struct PackedExpertWeights {
    Tensor w_gate;
    Tensor w_up;
    Tensor w_down;
};

PackedExpertWeights make_weights(
    ttnn::MeshDevice& dev,
    std::uint32_t slots,
    std::uint32_t dim,
    std::uint32_t inter,
    std::uint32_t distinct_templates,
    std::uint32_t seed) {
    const std::uint32_t p = (dim / 32U) * (inter / 32U);
    const std::uint32_t slot_words = p * kBfp4PrefillFfnPageWords;
    std::mt19937 gen(seed);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    const std::uint32_t n_tpl = std::min(slots, distinct_templates);
    std::vector<std::vector<std::uint32_t>> gate_tpl(n_tpl);
    std::vector<std::vector<std::uint32_t>> up_tpl(n_tpl);
    std::vector<std::vector<std::uint32_t>> down_tpl(n_tpl);
    std::vector<float> tmp_gu(std::size_t{inter} * dim);
    std::vector<float> tmp_dn(std::size_t{dim} * inter);

    for (std::uint32_t t = 0U; t < n_tpl; ++t) {
        for (float& v : tmp_gu) {
            v = nd(gen);
        }
        gate_tpl[t] = pack_bfp4_kn_words(tmp_gu, inter, dim);
        for (float& v : tmp_gu) {
            v = nd(gen);
        }
        up_tpl[t] = pack_bfp4_kn_words(tmp_gu, inter, dim);
        for (float& v : tmp_dn) {
            v = nd(gen);
        }
        down_tpl[t] = pack_bfp4_kn_words(tmp_dn, dim, inter);
    }

    std::vector<std::uint32_t> gate_all(std::size_t{slots} * slot_words);
    std::vector<std::uint32_t> up_all(std::size_t{slots} * slot_words);
    std::vector<std::uint32_t> down_all(std::size_t{slots} * slot_words);
    for (std::uint32_t s = 0U; s < slots; ++s) {
        const std::uint32_t t = s % n_tpl;
        std::memcpy(gate_all.data() + (std::size_t{s} * slot_words), gate_tpl[t].data(), slot_words * 4U);
        std::memcpy(up_all.data() + (std::size_t{s} * slot_words), up_tpl[t].data(), slot_words * 4U);
        std::memcpy(down_all.data() + (std::size_t{s} * slot_words), down_tpl[t].data(), slot_words * 4U);
    }

    const auto w_spec = dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, slots, p, kBfp4PrefillFfnPageWords});
    return PackedExpertWeights{
        .w_gate = Tensor::from_vector(gate_all, w_spec, &dev),
        .w_up = Tensor::from_vector(up_all, w_spec, &dev),
        .w_down = Tensor::from_vector(down_all, w_spec, &dev),
    };
}

// Unfused reference matching HotExpertFfn::enqueue_prefill:
// bfp4_slot_matmul (grouped) + FP32 SwiGLU * weight + BF16 h + bfp4_slot_matmul down + FP32 ascending-slot sum.
std::vector<float> unfused_reference(
    ttnn::MeshDevice& dev,
    const Tensor& x_rm,
    const PackedExpertWeights& w,
    const HostTables& ht,
    std::uint32_t slots,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t inter,
    const Bfp4PrefillFfnConfig& cfg) {
    std::vector<float> out_acc(std::size_t{rows} * dim, 0.0f);
    if (ht.slot_offsets[slots] == 0U) {
        return out_acc;
    }

    // Build 32-row groups across all active slots in ascending slot order.
    struct Group {
        std::uint16_t slot;
        std::uint32_t offset;
        std::uint32_t count;
    };
    std::vector<Group> groups;
    for (std::uint32_t s = 0U; s < slots; ++s) {
        std::uint32_t rem = ht.slot_counts[s];
        std::uint32_t off = ht.slot_offsets[s];
        while (rem > 0U) {
            const std::uint32_t chunk = std::min(rem, 32U);
            groups.push_back(Group{static_cast<std::uint16_t>(s), off, chunk});
            off += chunk;
            rem -= chunk;
        }
    }

    const std::uint32_t g_count = static_cast<std::uint32_t>(groups.size());
    std::vector<std::uint32_t> gather_idx(std::size_t{g_count} * 32U, 0U);
    std::vector<std::uint16_t> slot_idx(g_count, 0U);
    std::vector<float> wgt_vec(std::size_t{g_count} * 32U, 0.0f);
    for (std::uint32_t g = 0U; g < g_count; ++g) {
        slot_idx[g] = groups[g].slot;
        for (std::uint32_t j = 0U; j < groups[g].count; ++j) {
            gather_idx[(std::size_t{g} * 32U) + j] = ht.gather_rows[groups[g].offset + j];
            wgt_vec[(std::size_t{g} * 32U) + j] = ht.gather_weights[groups[g].offset + j];
        }
    }

    const Tensor idx_t =
        Tensor::from_vector(slot_idx, dram_spec(DataType::UINT16, Layout::ROW_MAJOR, {1U, 1U, 1U, g_count}), &dev);
    const Tensor gather_t = Tensor::from_vector(
        gather_idx, dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, g_count * 32U}), &dev);
    const Tensor wgt_t =
        Tensor::from_vector(wgt_vec, dram_spec(DataType::FLOAT32, Layout::TILE, {1U, g_count, 32U, 1U}), &dev);

    Tensor x_gathered = ttnn::embedding(
        gather_t,
        x_rm,
        std::nullopt,
        Layout::TILE,
        ttnn::prim::EmbeddingsType::GENERIC,
        std::nullopt,
        std::nullopt,
        std::nullopt);
    x_gathered = x_gathered.reshape(ttnn::Shape({1U, g_count, 32U, dim}));

    const auto gu_spec = dram_spec(DataType::FLOAT32, Layout::TILE, {1U, g_count, 32U, inter});
    Tensor gate32 = Tensor::from_vector(std::vector<float>(std::size_t{g_count} * 32U * inter, 0.0f), gu_spec, &dev);
    const Tensor up32 =
        Tensor::from_vector(std::vector<float>(std::size_t{g_count} * 32U * inter, 0.0f), gu_spec, &dev);
    bfp4_slot_matmul(SlotMode::grouped, x_gathered, w.w_gate, idx_t, gate32, cfg.fidelity);
    bfp4_slot_matmul(SlotMode::grouped, x_gathered, w.w_up, idx_t, up32, cfg.fidelity);
    if (cfg.swiglu_limit > 0.0f) {
        const ttnn::operations::unary::EltwiseUnaryWithParam gate_acts[] = {
            {ttnn::operations::unary::UnaryOpType::MINIMUM, cfg.swiglu_limit},
            {ttnn::operations::unary::UnaryOpType::SILU},
        };
        const ttnn::operations::unary::EltwiseUnaryWithParam up_acts[] = {
            {ttnn::operations::unary::UnaryOpType::CLAMP_TSS, -cfg.swiglu_limit, cfg.swiglu_limit},
        };
        gate32 = ttnn::multiply(gate32, up32, DataType::FLOAT32, std::nullopt, std::nullopt, {}, gate_acts, up_acts);
    } else {
        const ttnn::operations::unary::EltwiseUnaryWithParam gate_acts[] = {
            {ttnn::operations::unary::UnaryOpType::SILU},
        };
        gate32 = ttnn::multiply(gate32, up32, DataType::FLOAT32, std::nullopt, std::nullopt, {}, gate_acts, {});
    }
    gate32 = ttnn::multiply(gate32, wgt_t, DataType::FLOAT32);
    const Tensor h_bf16 = ttnn::typecast(gate32, DataType::BFLOAT16);

    const auto y_spec = dram_spec(DataType::FLOAT32, Layout::TILE, {1U, g_count, 32U, dim});
    const Tensor y_fp32 = Tensor::from_vector(std::vector<float>(std::size_t{g_count} * 32U * dim, 0.0f), y_spec, &dev);
    bfp4_slot_matmul(SlotMode::grouped, h_bf16, w.w_down, idx_t, y_fp32, cfg.fidelity);

    const auto y_host = y_fp32.to_vector<float>();
    for (std::uint32_t g = 0U; g < g_count; ++g) {
        for (std::uint32_t j = 0U; j < groups[g].count; ++j) {
            const std::uint32_t r = ht.gather_rows[groups[g].offset + j];
            const std::size_t src_off = ((std::size_t{g} * 32U) + j) * dim;
            const std::size_t dst_off = std::size_t{r} * dim;
            for (std::uint32_t c = 0U; c < dim; ++c) {
                out_acc[dst_off + c] += y_host[src_off + c];
            }
        }
    }
    return out_acc;
}

struct AccuracyStats {
    double cosine = 0.0;
    double max_abs = 0.0;
    double rel_rmse = 0.0;
    std::size_t non_finite = 0U;
};

AccuracyStats check_accuracy(std::span<const float> got, std::span<const float> ref) {
    REQUIRE(got.size() == ref.size());
    double dot = 0.0;
    double n_got = 0.0;
    double n_ref = 0.0;
    double sum_sq_err = 0.0;
    double max_abs = 0.0;
    std::size_t non_finite = 0U;
    for (std::size_t i = 0U; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++non_finite;
            continue;
        }
        const double g = got[i];
        const double r = ref[i];
        const double d = std::abs(g - r);
        dot += g * r;
        n_got += g * g;
        n_ref += r * r;
        sum_sq_err += d * d;
        max_abs = std::max(max_abs, d);
    }
    const double denom = std::sqrt(n_got) * std::sqrt(n_ref);
    const double cosine = (denom > 0.0) ? (dot / denom) : 1.0;
    const double rel_rmse = std::sqrt(sum_sq_err / std::max(n_ref, 1e-30));
    return AccuracyStats{.cosine = cosine, .max_abs = max_abs, .rel_rmse = rel_rmse, .non_finite = non_finite};
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan_bfp4_prefill_ffn Qwen4 R=2048 and R=4096") {
        const auto dev = p150a_device();
        for (const std::uint32_t rows : {2048U, 4096U}) {
            const auto p = plan_bfp4_prefill_ffn(256U, rows, 2048U, 512U, dev);
            CHECK(p.slots == 256U);
            CHECK(p.rows == rows);
            CHECK(p.dim == 2048U);
            CHECK(p.inter == 512U);
            CHECK(p.rt == rows / 32U);
            CHECK(p.dt == 64U);
            CHECK(p.it == 16U);
            CHECK(p.rect_w == 8U);
            CHECK(p.rect_h == 8U);
            CHECK(p.total_cores == 64U);
            CHECK(p.max_cols_per_core == 1U);
            CHECK(p.group_h == 1U);
            CHECK(p.group_size == 8U);
            CHECK(p.num_groups == 8U);
            CHECK(p.max_it_per_core == 2U);
            CHECK(p.kb_gu == 16U);
            CHECK(p.nb_gu == 4U);
            CHECK(p.kb_down == 16U);
            CHECK(p.nb_down == 1U);
            CHECK(p.mb_wave == 8U);
            CHECK(p.cb_bytes > 0U);
            CHECK(p.cb_bytes <= dev.l1_available_bytes);
            CHECK(p.worker_grid.num_cores() == 64U);
        }
    }

    TEST_CASE("plan_bfp4_prefill_ffn mini shape") {
        const auto dev = p150a_device();
        const auto p = plan_bfp4_prefill_ffn(16U, 64U, 128U, 64U, dev);
        CHECK(p.rt == 2U);
        CHECK(p.dt == 4U);
        CHECK(p.it == 2U);
        CHECK(p.rect_w == 2U);
        CHECK(p.rect_h == 2U);
        CHECK(p.total_cores == 4U);
        CHECK(p.max_cols_per_core == 1U);
        CHECK(p.group_h == 1U);
        CHECK(p.group_size == 2U);
        CHECK(p.num_groups == 2U);
        CHECK(p.max_it_per_core == 1U);
        CHECK(p.kb_gu == 4U);
        CHECK(p.nb_gu == 1U);
        CHECK(p.kb_down == 2U);
        CHECK(p.nb_down == 1U);
        CHECK(p.cb_meta_bytes == 64U);
        CHECK(p.cb_bytes <= dev.l1_available_bytes);
    }

    TEST_CASE("plan_bfp4_prefill_ffn scales cb_meta_bytes for num_groups > 15 and accounts for ring_x == 1") {
        auto tall_dev = p150a_device();
        tall_dev.grid_x = 4U;
        tall_dev.grid_y = 16U;
        const auto p = plan_bfp4_prefill_ffn(64U, 2048U, 2048U, 512U, tall_dev);
        CHECK(p.num_groups == 16U);
        CHECK(p.cb_meta_bytes == 128U);
        CHECK(p.cb_meta_bytes >= (1U + p.num_groups) * 4U);
        CHECK((p.cb_meta_bytes % 64U) == 0U);
        CHECK(p.cb_bytes <= tall_dev.l1_available_bytes);

        // Tight L1 forcing ring_x == 1: verify cb_bytes equals exact sum of allocated CBs (no hidden cb_x_rm stub).
        const auto p2 = plan_bfp4_prefill_ffn(256U, 4096U, 2048U, 512U, p150a_device());
        REQUIRE(p2.ring_x == 2U);
        auto tight_dev = p150a_device();
        tight_dev.l1_available_bytes = p2.cb_bytes - 1U;
        const auto p1 = plan_bfp4_prefill_ffn(256U, 4096U, 2048U, 512U, tight_dev);
        CHECK(p1.ring_x == 1U);
        CHECK(p1.cb_meta_bytes == 64U);
        CHECK(p1.cb_bytes == p2.cb_bytes - (std::uint64_t{p2.dt} * 2048ULL));
        CHECK(p1.cb_bytes <= tight_dev.l1_available_bytes);
    }

    TEST_CASE("plan_bfp4_prefill_ffn rejects invalid parameters and L1 overflow") {
        const auto dev = p150a_device();

        CHECK_THROWS_AS(plan_bfp4_prefill_ffn(0U, 2048U, 2048U, 512U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_prefill_ffn(16U, 0U, 128U, 64U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_prefill_ffn(16U, 48U, 128U, 64U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_prefill_ffn(16U, 64U, 0U, 64U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_prefill_ffn(16U, 64U, 32U, 64U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_prefill_ffn(16U, 64U, 96U, 64U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_prefill_ffn(16U, 64U, 128U, 0U, dev), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_prefill_ffn(16U, 64U, 128U, 48U, dev), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_bfp4_prefill_ffn(16U, 64U, 128U, 64U, dev, Bfp4PrefillFfnConfig{.k = 0U}), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_bfp4_prefill_ffn(16U, 64U, 128U, 64U, dev, Bfp4PrefillFfnConfig{.swiglu_limit = -1.0f}),
            std::invalid_argument);
        const Bfp4PrefillFfnConfig nan_cfg{.swiglu_limit = std::numeric_limits<float>::quiet_NaN()};
        const Bfp4PrefillFfnConfig inf_cfg{.swiglu_limit = std::numeric_limits<float>::infinity()};
        CHECK_THROWS_AS(plan_bfp4_prefill_ffn(16U, 64U, 128U, 64U, dev, nan_cfg), std::invalid_argument);
        CHECK_THROWS_AS(plan_bfp4_prefill_ffn(16U, 64U, 128U, 64U, dev, inf_cfg), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_bfp4_prefill_ffn(
                16U, 64U, 128U, 64U, dev, Bfp4PrefillFfnConfig{.fidelity = static_cast<MathFidelity>(0xFF)}),
            std::invalid_argument);
        auto bad_dev = dev;
        bad_dev.banks = 0U;
        CHECK_THROWS_AS(plan_bfp4_prefill_ffn(16U, 64U, 128U, 64U, bad_dev), std::invalid_argument);
        auto tiny_l1 = dev;
        tiny_l1.l1_available_bytes = 64ULL << 10;
        CHECK_THROWS_AS(plan_bfp4_prefill_ffn(256U, 2048U, 2048U, 512U, tiny_l1), std::invalid_argument);
        CHECK_THROWS_AS(
            plan_bfp4_prefill_ffn(16U, 0x80000000U, 128U, 64U, dev, Bfp4PrefillFfnConfig{.k = 8U}),
            std::invalid_argument);
    }
}

TEST_SUITE("device") {
    TEST_CASE("bfp4_prefill_ffn validation rejects bad shapes, dtypes, layouts, and aliasing") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 4U;
        constexpr std::uint32_t R = 64U;
        constexpr std::uint32_t dim = 128U;
        constexpr std::uint32_t inter = 64U;
        constexpr std::uint32_t P = (dim / 32U) * (inter / 32U);
        constexpr std::uint32_t K = 4U;
        const Bfp4PrefillFfnConfig cfg{.k = K};

        const Tensor x = Tensor::from_vector(
            std::vector<bfloat16>(std::size_t{R} * dim, bfloat16(0.0f)),
            dram_spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1U, 1U, R, dim}),
            &dev);
        const Tensor w = Tensor::from_vector(
            std::vector<std::uint32_t>(std::size_t{S} * P * kBfp4PrefillFfnPageWords, 0U),
            dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, S, P, kBfp4PrefillFfnPageWords}),
            &dev);
        const Tensor out = Tensor::from_vector(
            std::vector<float>(std::size_t{R} * dim, 0.0f),
            dram_spec(DataType::FLOAT32, Layout::TILE, {1U, 1U, R, dim}),
            &dev);
        const auto tables = make_empty_tables(dev, S, R, K);
        const auto tv = tables.view();

        const Tensor bad_x_dt = Tensor::from_vector(
            std::vector<float>(std::size_t{R} * dim, 0.0f),
            dram_spec(DataType::FLOAT32, Layout::ROW_MAJOR, {1U, 1U, R, dim}),
            &dev);
        CHECK_THROWS_AS(bfp4_prefill_ffn(bad_x_dt, w, w, w, tv, out, cfg), std::invalid_argument);

        const Tensor bad_out_lay = Tensor::from_vector(
            std::vector<float>(std::size_t{R} * dim, 0.0f),
            dram_spec(DataType::FLOAT32, Layout::ROW_MAJOR, {1U, 1U, R, dim}),
            &dev);
        CHECK_THROWS_AS(bfp4_prefill_ffn(x, w, w, w, tv, bad_out_lay, cfg), std::invalid_argument);

        const Tensor bad_out_shape = Tensor::from_vector(
            std::vector<float>(std::size_t{32U} * dim, 0.0f),
            dram_spec(DataType::FLOAT32, Layout::TILE, {1U, 1U, 32U, dim}),
            &dev);
        CHECK_THROWS_AS(bfp4_prefill_ffn(x, w, w, w, tv, bad_out_shape, cfg), std::invalid_argument);

        const Tensor bad_w = Tensor::from_vector(
            std::vector<std::uint32_t>(std::size_t{S + 1U} * P * kBfp4PrefillFfnPageWords, 0U),
            dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, S + 1U, P, kBfp4PrefillFfnPageWords}),
            &dev);
        CHECK_THROWS_AS(bfp4_prefill_ffn(x, w, w, bad_w, tv, out, cfg), std::invalid_argument);

        const auto bad_tables = make_empty_tables(dev, S, R, K + 1U);
        CHECK_THROWS_AS(bfp4_prefill_ffn(x, w, w, w, bad_tables.view(), out, cfg), std::invalid_argument);

        CHECK_THROWS_AS(bfp4_prefill_ffn(x, w, w, w, tv, x, cfg), std::invalid_argument);
    }

    TEST_CASE("bfp4_prefill_ffn zero_picks writes canonical +0.0f over poisoned out") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 4U;
        constexpr std::uint32_t R = 64U;
        constexpr std::uint32_t dim = 128U;
        constexpr std::uint32_t inter = 64U;
        constexpr std::uint32_t P = (dim / 32U) * (inter / 32U);
        constexpr std::uint32_t K = 4U;

        const Tensor x = Tensor::from_vector(
            std::vector<bfloat16>(std::size_t{R} * dim, bfloat16(1.5f)),
            dram_spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1U, 1U, R, dim}),
            &dev);
        const Tensor w = Tensor::from_vector(
            std::vector<std::uint32_t>(std::size_t{S} * P * kBfp4PrefillFfnPageWords, 0x77777777U),
            dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, S, P, kBfp4PrefillFfnPageWords}),
            &dev);
        std::vector<float> poison(std::size_t{R} * dim, -42.5f);
        poison[0] = -0.0f;
        const Tensor out =
            Tensor::from_vector(poison, dram_spec(DataType::FLOAT32, Layout::TILE, {1U, 1U, R, dim}), &dev);
        const auto tables = make_empty_tables(dev, S, R, K);

        bfp4_prefill_ffn(x, w, w, w, tables.view(), out, Bfp4PrefillFfnConfig{.k = K});
        const auto got = out.to_vector<float>();
        REQUIRE(got.size() == std::size_t{R} * dim);
        for (const float v : got) {
            CHECK(std::bit_cast<std::uint32_t>(v) == 0U);
        }
    }

    TEST_CASE("bfp4_prefill_ffn mini accuracy ROW_MAJOR, TILE, swiglu_limit, partial rows, and skewed >256") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 12U;
        constexpr std::uint32_t R = 320U;
        constexpr std::uint32_t dim = 128U;
        constexpr std::uint32_t inter = 64U;
        constexpr std::uint32_t K = 4U;

        std::mt19937 gen(12345U);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<bfloat16> x_vec(std::size_t{R} * dim);
        for (auto& v : x_vec) {
            v = bfloat16(nd(gen));
        }
        const Tensor x_rm =
            Tensor::from_vector(x_vec, dram_spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1U, 1U, R, dim}), &dev);
        const Tensor x_tile = ttnn::tilize_with_zero_padding(x_rm);
        const auto weights = make_weights(dev, S, dim, inter, S, 777U);

        // Skewed picks with partial rows (M_live = 295 < R = 320):
        //   slot 0: 0 picks
        //   slot 1: 295 picks (> 256, exercises multi-work-item split!)
        //   slot 2: 128 picks
        //   slot 3: 64 picks
        //   slot 4: 32 picks
        //   slot 5: 17 picks (1..31 partial block)
        //   slot 6: 1 pick
        //   slots 7..11: varying small counts & zeros
        std::vector<Pick> picks;
        std::uniform_real_distribution<float> wd(0.05f, 0.45f);
        for (std::uint32_t r = 0U; r < 295U; ++r) {
            picks.push_back(Pick{r, 1U, wd(gen)});
            if (r < 128U) {
                picks.push_back(Pick{r, 2U, wd(gen)});
            }
            if (r < 64U) {
                picks.push_back(Pick{r, 3U, wd(gen)});
            }
            if (r < 32U) {
                picks.push_back(Pick{r, 4U, wd(gen)});
            } else if (r < 49U) {
                picks.push_back(Pick{r, 5U, wd(gen)});
            } else if (r == 49U) {
                picks.push_back(Pick{r, 6U, wd(gen)});
            }
        }
        const HostTables ht = build_csr_tables(S, R, K, picks);
        const OwnedTables tables = upload_tables(dev, ht);

        for (const float limit : {0.0f, 3.0f}) {
            const Bfp4PrefillFfnConfig cfg{.swiglu_limit = limit, .fidelity = MathFidelity::LoFi, .k = K};
            const std::vector<float> ref = unfused_reference(dev, x_rm, weights, ht, S, R, dim, inter, cfg);

            for (const bool use_tile : {false, true}) {
                const Tensor out = Tensor::from_vector(
                    std::vector<float>(std::size_t{R} * dim, -99.0f),
                    dram_spec(DataType::FLOAT32, Layout::TILE, {1U, 1U, R, dim}),
                    &dev);
                bfp4_prefill_ffn(
                    use_tile ? x_tile : x_rm, weights.w_gate, weights.w_up, weights.w_down, tables.view(), out, cfg);
                const auto got = out.to_vector<float>();
                const auto st = check_accuracy(got, ref);
                INFO(
                    "limit=" << limit << " use_tile=" << use_tile << " cos=" << st.cosine << " max_abs=" << st.max_abs
                             << " rel_rmse=" << st.rel_rmse);
                CHECK(st.non_finite == 0U);
                CHECK(st.cosine >= 0.99999);
                CHECK((st.max_abs <= 1e-2 || st.rel_rmse <= 1e-3));

                // Verify zero-pick tail rows [295, 320) received canonical +0.0f.
                for (std::uint32_t r = 295U; r < R; ++r) {
                    for (std::uint32_t c = 0U; c < dim; ++c) {
                        CHECK(std::bit_cast<std::uint32_t>(got[(std::size_t{r} * dim) + c]) == 0U);
                    }
                }
            }
        }
    }

    TEST_CASE("bfp4_prefill_ffn dim>2048 non-multiple-of-2048 partial-block padding") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 4U;
        constexpr std::uint32_t R = 64U;
        constexpr std::uint32_t dim = 2112U;  // DT = 66, kRowBytes = 4224 > 4096 (tail 128 B)
        constexpr std::uint32_t inter = 64U;
        constexpr std::uint32_t K = 2U;
        const Bfp4PrefillFfnConfig cfg{.swiglu_limit = 0.0f, .fidelity = MathFidelity::LoFi, .k = K};

        std::mt19937 gen(2112U);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        std::vector<bfloat16> x_vec(std::size_t{R} * dim);
        for (auto& v : x_vec) {
            v = bfloat16(nd(gen));
        }
        const Tensor x_rm =
            Tensor::from_vector(x_vec, dram_spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1U, 1U, R, dim}), &dev);
        const auto weights = make_weights(dev, S, dim, inter, S, 2113U);

        // Partial slot counts (< 32 and non-multiple of 32) so USE_TRISC_TILIZE exercises padding-row zero-fill.
        std::vector<Pick> picks;
        std::uniform_real_distribution<float> wd(0.1f, 0.4f);
        for (std::uint32_t r = 0U; r < 17U; ++r) {
            picks.push_back(Pick{r, 1U, wd(gen)});
        }
        for (std::uint32_t r = 0U; r < 37U; ++r) {
            picks.push_back(Pick{r, 2U, wd(gen)});
        }
        const HostTables ht = build_csr_tables(S, R, K, picks);
        const OwnedTables tables = upload_tables(dev, ht);
        const std::vector<float> ref = unfused_reference(dev, x_rm, weights, ht, S, R, dim, inter, cfg);

        const Tensor out = Tensor::from_vector(
            std::vector<float>(std::size_t{R} * dim, -5.0f),
            dram_spec(DataType::FLOAT32, Layout::TILE, {1U, 1U, R, dim}),
            &dev);
        bfp4_prefill_ffn(x_rm, weights.w_gate, weights.w_up, weights.w_down, tables.view(), out, cfg);
        const auto got = out.to_vector<float>();
        const auto st = check_accuracy(got, ref);
        INFO("dim=2112 cos=" << st.cosine << " max_abs=" << st.max_abs << " rel_rmse=" << st.rel_rmse);
        CHECK(st.non_finite == 0U);
        CHECK(st.cosine >= 0.99999);
        CHECK((st.max_abs <= 1e-2 || st.rel_rmse <= 1e-3));
        for (std::uint32_t r = 37U; r < R; ++r) {
            for (std::uint32_t c = 0U; c < dim; ++c) {
                CHECK(std::bit_cast<std::uint32_t>(got[(std::size_t{r} * dim) + c]) == 0U);
            }
        }
    }

    TEST_CASE("bfp4_prefill_ffn qwen4 R=2048 and R=4096 skewed accuracy") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 256U;
        constexpr std::uint32_t dim = 2048U;
        constexpr std::uint32_t inter = 512U;
        constexpr std::uint32_t K = 8U;

        const auto weights = make_weights(dev, S, dim, inter, 4U, 2026U);

        for (const std::uint32_t R : {2048U, 4096U}) {
            std::mt19937 gen(4242U + R);
            std::normal_distribution<float> nd(0.0f, 0.35f);
            std::vector<bfloat16> x_vec(std::size_t{R} * dim);
            for (auto& v : x_vec) {
                v = bfloat16(nd(gen));
            }
            const Tensor x_rm =
                Tensor::from_vector(x_vec, dram_spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1U, 1U, R, dim}), &dev);

            // Representative skewed routing with:
            //   - empty slots (slot 0, slot 255)
            //   - hot slot 1 with > 256 picks (320 picks for R=2048, 410 picks for R=4096)
            //   - exact boundary counts (1, 17, 32, 64, 128) and uniform spread across remaining slots
            //   - partial live rows (M_live = R - 19)
            const std::uint32_t m_live = R - 19U;
            std::vector<Pick> picks;
            picks.reserve(std::size_t{m_live} * K);
            std::uniform_real_distribution<float> wd(0.05f, 0.3f);
            const std::uint32_t hot_count = (R == 2048U) ? 320U : 410U;
            for (std::uint32_t r = 0U; r < m_live; ++r) {
                std::vector<std::uint32_t> chosen;
                chosen.reserve(K);
                if (r < hot_count) {
                    chosen.push_back(1U);
                }
                if (r < 128U) {
                    chosen.push_back(2U);
                }
                if (r < 64U) {
                    chosen.push_back(3U);
                }
                if (r < 32U) {
                    chosen.push_back(4U);
                }
                if (r < 17U) {
                    chosen.push_back(5U);
                }
                if (r == 0U) {
                    chosen.push_back(6U);
                }
                std::uint32_t s = 7U + ((r * 13U) % (S - 8U));
                while (chosen.size() < K) {
                    if (std::find(chosen.begin(), chosen.end(), s) == chosen.end()) {
                        chosen.push_back(s);
                    }
                    s = 7U + ((s - 7U + 1U) % (S - 8U));
                }
                float wsum = 0.0f;
                std::vector<float> rw(K);
                for (std::uint32_t q = 0U; q < K; ++q) {
                    rw[q] = wd(gen);
                    wsum += rw[q];
                }
                for (std::uint32_t q = 0U; q < K; ++q) {
                    picks.push_back(Pick{r, chosen[q], rw[q] / wsum});
                }
            }

            const HostTables ht = build_csr_tables(S, R, K, picks);
            const OwnedTables tables = upload_tables(dev, ht);
            const Bfp4PrefillFfnConfig cfg{.swiglu_limit = 0.0f, .fidelity = MathFidelity::LoFi, .k = K};

            const std::vector<float> ref = unfused_reference(dev, x_rm, weights, ht, S, R, dim, inter, cfg);
            const Tensor out = Tensor::from_vector(
                std::vector<float>(std::size_t{R} * dim, -7.0f),
                dram_spec(DataType::FLOAT32, Layout::TILE, {1U, 1U, R, dim}),
                &dev);
            bfp4_prefill_ffn(x_rm, weights.w_gate, weights.w_up, weights.w_down, tables.view(), out, cfg);
            const auto got = out.to_vector<float>();
            const auto st = check_accuracy(got, ref);
            INFO("Qwen4 R=" << R << " cos=" << st.cosine << " max_abs=" << st.max_abs << " rel_rmse=" << st.rel_rmse);
            CHECK(st.non_finite == 0U);
            CHECK(st.cosine >= 0.99999);
            CHECK((st.max_abs <= 1e-2 || st.rel_rmse <= 1e-3));

            for (std::uint32_t r = m_live; r < R; ++r) {
                for (std::uint32_t c = 0U; c < dim; ++c) {
                    if (std::bit_cast<std::uint32_t>(got[(std::size_t{r} * dim) + c]) != 0U) {
                        FAIL_CHECK("tail row " << r << " col " << c << " was not +0.0f");
                        break;
                    }
                }
            }
        }
    }

    TEST_CASE("bfp4_prefill_ffn cache hit with differing buffer addresses and zero allocation") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 8U;
        constexpr std::uint32_t R = 64U;
        constexpr std::uint32_t dim = 128U;
        constexpr std::uint32_t inter = 64U;
        constexpr std::uint32_t K = 4U;
        const Bfp4PrefillFfnConfig cfg{.swiglu_limit = 0.0f, .fidelity = MathFidelity::LoFi, .k = K};

        std::vector<Pick> picks;
        for (std::uint32_t r = 0U; r < R; ++r) {
            picks.push_back(Pick{r, r % S, 0.5f});
            picks.push_back(Pick{r, (r + 1U) % S, 0.5f});
        }
        const HostTables ht = build_csr_tables(S, R, K, picks);

        // First set of buffers (warms program cache).
        const Tensor x1 = Tensor::from_vector(
            std::vector<bfloat16>(std::size_t{R} * dim, bfloat16(0.25f)),
            dram_spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1U, 1U, R, dim}),
            &dev);
        const auto w1 = make_weights(dev, S, dim, inter, 2U, 101U);
        const auto t1 = upload_tables(dev, ht);
        const Tensor out1 = Tensor::from_vector(
            std::vector<float>(std::size_t{R} * dim, 0.0f),
            dram_spec(DataType::FLOAT32, Layout::TILE, {1U, 1U, R, dim}),
            &dev);

        bfp4_prefill_ffn(x1, w1.w_gate, w1.w_up, w1.w_down, t1.view(), out1, cfg);
        tt::tt_metal::distributed::Synchronize(dev, std::nullopt);
        const std::size_t entries_after_first = dev.num_program_cache_entries();

        // Second set of buffers at distinct DRAM addresses (hold set 1 alive!).
        const Tensor x2 = Tensor::from_vector(
            std::vector<bfloat16>(std::size_t{R} * dim, bfloat16(0.25f)),
            dram_spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1U, 1U, R, dim}),
            &dev);
        const auto w2 = make_weights(dev, S, dim, inter, 2U, 101U);
        const auto t2 = upload_tables(dev, ht);
        const Tensor out2 = Tensor::from_vector(
            std::vector<float>(std::size_t{R} * dim, -1.0f),
            dram_spec(DataType::FLOAT32, Layout::TILE, {1U, 1U, R, dim}),
            &dev);
        CHECK(x1.buffer()->address() != x2.buffer()->address());
        CHECK(out1.buffer()->address() != out2.buffer()->address());

        ttiom::test::dense::expect_no_allocation(
            dev, [&]() { bfp4_prefill_ffn(x2, w2.w_gate, w2.w_up, w2.w_down, t2.view(), out2, cfg); });
        CHECK(dev.num_program_cache_entries() == entries_after_first);

        const auto v1 = out1.to_vector<float>();
        const auto v2 = out2.to_vector<float>();
        CHECK(v1 == v2);
    }
}

TEST_SUITE("long") {
    TEST_CASE("bfp4_prefill_ffn bench Qwen4 R=2048 vs unfused chain") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 256U;
        constexpr std::uint32_t R = 2048U;
        constexpr std::uint32_t dim = 2048U;
        constexpr std::uint32_t inter = 512U;
        constexpr std::uint32_t K = 8U;
        const Bfp4PrefillFfnConfig cfg{.swiglu_limit = 0.0f, .fidelity = MathFidelity::LoFi, .k = K};

        const auto weights = make_weights(dev, S, dim, inter, 4U, 9001U);
        const Tensor x_rm = Tensor::from_vector(
            std::vector<bfloat16>(std::size_t{R} * dim, bfloat16(0.125f)),
            dram_spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1U, 1U, R, dim}),
            &dev);
        const Tensor x_tile = ttnn::tilize_with_zero_padding(x_rm);

        // Representative 40-layer-like prefill routing: 16,384 picks across 256 slots with realistic skew
        // (empty slots, partial <32 slots, medium 32..128 slots, and hot >128 / >256 slots).
        std::mt19937 gen(4040U);
        std::vector<double> slot_probs(S, 0.0);
        std::vector<std::uint32_t> perm(S);
        std::iota(perm.begin(), perm.end(), 0U);
        std::shuffle(perm.begin(), perm.end(), gen);
        for (std::uint32_t rank = 0U; rank < S; ++rank) {
            double w = 0.0;
            if (rank < 12U) {
                w = 0.0;  // empty slots
            } else if (rank < 48U) {
                w = 0.025;  // cold partial <32 slots
            } else {
                w = 1.0 / std::pow(static_cast<double>(rank - 47U), 0.6);  // Zipf skewed hot/medium tail
            }
            slot_probs[perm[rank]] = w;
        }
        std::discrete_distribution<std::uint32_t> slot_dist(slot_probs.begin(), slot_probs.end());

        std::vector<Pick> picks;
        picks.reserve(std::size_t{R} * K);
        for (std::uint32_t r = 0U; r < R; ++r) {
            std::vector<std::uint32_t> chosen;
            chosen.reserve(K);
            while (chosen.size() < K) {
                const std::uint32_t s = slot_dist(gen);
                if (std::find(chosen.begin(), chosen.end(), s) == chosen.end()) {
                    chosen.push_back(s);
                    picks.push_back(Pick{r, s, 1.0f / static_cast<float>(K)});
                }
            }
        }
        const HostTables ht = build_csr_tables(S, R, K, picks);
        std::uint32_t n_empty = 0U;
        std::uint32_t n_partial = 0U;
        std::uint32_t n_hot = 0U;
        std::uint32_t max_cnt = 0U;
        for (const std::uint32_t c : ht.slot_counts) {
            if (c == 0U) {
                ++n_empty;
            } else if (c < 32U) {
                ++n_partial;
            } else if (c > 128U) {
                ++n_hot;
            }
            max_cnt = std::max(max_cnt, c);
        }
        CHECK(n_empty > 0U);
        CHECK(n_partial > 0U);
        CHECK(n_hot > 0U);
        CHECK(max_cnt > 128U);
        const OwnedTables tables = upload_tables(dev, ht);
        const Tensor out = Tensor::from_vector(
            std::vector<float>(std::size_t{R} * dim, 0.0f),
            dram_spec(DataType::FLOAT32, Layout::TILE, {1U, 1U, R, dim}),
            &dev);

        // Prepare unfused chain matching HotExpertFfn::enqueue_prefill (G <= 128 bucket passes + untilize(x) + 8
        // planes).
        struct Group {
            std::uint16_t slot;
            std::uint32_t offset;
            std::uint32_t count;
        };
        std::vector<Group> groups;
        for (std::uint32_t s = 0U; s < S; ++s) {
            std::uint32_t rem = ht.slot_counts[s];
            std::uint32_t off = ht.slot_offsets[s];
            while (rem > 0U) {
                const std::uint32_t chunk = std::min(rem, 32U);
                groups.push_back(Group{static_cast<std::uint16_t>(s), off, chunk});
                off += chunk;
                rem -= chunk;
            }
        }
        struct BucketPass {
            std::uint32_t g_cap;
            Tensor idx_t;
            Tensor gather_t;
            Tensor targets_t;
            Tensor wgt_t;
            Tensor x_rows_buf;
            Tensor x_grp_view;
            Tensor gate_bf16;
            Tensor up_bf16;
            Tensor gate32;
            Tensor up32;
            Tensor h_bf16;
            Tensor y_rows_buf;
            Tensor y_grp_view;
        };
        std::vector<BucketPass> passes;
        for (std::size_t g0 = 0U; g0 < groups.size();) {
            const std::uint32_t rem = static_cast<std::uint32_t>(groups.size() - g0);
            const std::uint32_t gc = std::min(rem, 128U);
            std::vector<std::uint32_t> gather_idx(std::size_t{gc} * 32U, 0U);
            std::vector<std::uint16_t> slot_idx(gc, 0U);
            std::vector<float> wgt_vec(std::size_t{gc} * 32U, 0.0f);
            std::vector<std::uint32_t> scatter_targets(std::size_t{gc} * 32U, kBfp4PrefillFfnSkipRow);
            for (std::uint32_t g = 0U; g < gc; ++g) {
                const auto& gr = groups[g0 + g];
                slot_idx[g] = gr.slot;
                for (std::uint32_t j = 0U; j < gr.count; ++j) {
                    gather_idx[(std::size_t{g} * 32U) + j] = ht.gather_rows[gr.offset + j];
                    wgt_vec[(std::size_t{g} * 32U) + j] = ht.gather_weights[gr.offset + j];
                    scatter_targets[(std::size_t{g} * 32U) + j] = ht.target_planes[gr.offset + j];
                }
            }
            const auto gu_bf16_spec = dram_spec(DataType::BFLOAT16, Layout::TILE, {1U, gc, 32U, inter});
            const auto gu_fp32_spec = dram_spec(DataType::FLOAT32, Layout::TILE, {1U, gc, 32U, inter});
            Tensor x_rows = Tensor::from_vector(
                std::vector<bfloat16>(std::size_t{gc} * 32U * dim, bfloat16(0.0f)),
                dram_spec(DataType::BFLOAT16, Layout::TILE, {1U, 1U, gc * 32U, dim}),
                &dev);
            Tensor x_grp = x_rows.reshape(ttnn::Shape({1U, gc, 32U, dim}));
            Tensor y_rows = Tensor::from_vector(
                std::vector<float>(std::size_t{gc} * 32U * dim, 0.0f),
                dram_spec(DataType::FLOAT32, Layout::TILE, {1U, 1U, gc * 32U, dim}),
                &dev);
            Tensor y_grp = y_rows.reshape(ttnn::Shape({1U, gc, 32U, dim}));
            passes.push_back(BucketPass{
                .g_cap = gc,
                .idx_t = Tensor::from_vector(
                    slot_idx, dram_spec(DataType::UINT16, Layout::ROW_MAJOR, {1U, 1U, 1U, gc}), &dev),
                .gather_t = Tensor::from_vector(
                    gather_idx, dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, gc * 32U}), &dev),
                .targets_t = Tensor::from_vector(
                    scatter_targets, dram_spec(DataType::UINT32, Layout::ROW_MAJOR, {gc * 32U}), &dev),
                .wgt_t =
                    Tensor::from_vector(wgt_vec, dram_spec(DataType::FLOAT32, Layout::TILE, {1U, gc, 32U, 1U}), &dev),
                .x_rows_buf = std::move(x_rows),
                .x_grp_view = std::move(x_grp),
                .gate_bf16 = Tensor::from_vector(
                    std::vector<bfloat16>(std::size_t{gc} * 32U * inter, bfloat16(0.0f)), gu_bf16_spec, &dev),
                .up_bf16 = Tensor::from_vector(
                    std::vector<bfloat16>(std::size_t{gc} * 32U * inter, bfloat16(0.0f)), gu_bf16_spec, &dev),
                .gate32 =
                    Tensor::from_vector(std::vector<float>(std::size_t{gc} * 32U * inter, 0.0f), gu_fp32_spec, &dev),
                .up32 =
                    Tensor::from_vector(std::vector<float>(std::size_t{gc} * 32U * inter, 0.0f), gu_fp32_spec, &dev),
                .h_bf16 = Tensor::from_vector(
                    std::vector<bfloat16>(std::size_t{gc} * 32U * inter, bfloat16(0.0f)), gu_bf16_spec, &dev),
                .y_rows_buf = std::move(y_rows),
                .y_grp_view = std::move(y_grp),
            });
            g0 += gc;
        }
        const Tensor yall = Tensor::from_vector(
            std::vector<float>(std::size_t{K} * R * dim, 0.0f),
            dram_spec(DataType::FLOAT32, Layout::ROW_MAJOR, {1U, 1U, K * R, dim}),
            &dev);
        std::vector<Tensor> plane_rms;
        plane_rms.reserve(K);
        for (std::uint32_t q = 0U; q < K; ++q) {
            plane_rms.push_back(Tensor::from_vector(
                std::vector<float>(std::size_t{R} * dim, 0.0f),
                dram_spec(DataType::FLOAT32, Layout::ROW_MAJOR, {1U, 1U, R, dim}),
                &dev));
        }

        auto run_unfused_on_rm = [&](const Tensor& x_u) {
            const ttnn::operations::unary::EltwiseUnaryWithParam silu[] = {
                {ttnn::operations::unary::UnaryOpType::SILU}};
            for (const auto& bp : passes) {
                (void)ttnn::embedding(
                    bp.gather_t,
                    x_u,
                    std::nullopt,
                    Layout::TILE,
                    ttnn::prim::EmbeddingsType::GENERIC,
                    std::nullopt,
                    std::nullopt,
                    bp.x_rows_buf);
                bfp4_slot_matmul(
                    SlotMode::grouped, bp.x_grp_view, weights.w_gate, bp.idx_t, bp.gate_bf16, cfg.fidelity);
                bfp4_slot_matmul(SlotMode::grouped, bp.x_grp_view, weights.w_up, bp.idx_t, bp.up_bf16, cfg.fidelity);
                ttnn::typecast(bp.gate_bf16, DataType::FLOAT32, std::nullopt, bp.gate32);
                ttnn::typecast(bp.up_bf16, DataType::FLOAT32, std::nullopt, bp.up32);
                ttnn::multiply(bp.gate32, bp.up32, DataType::FLOAT32, std::nullopt, bp.gate32, {}, silu, {});
                ttnn::multiply(bp.gate32, bp.wgt_t, DataType::FLOAT32, std::nullopt, bp.gate32);
                ttnn::typecast(bp.gate32, DataType::BFLOAT16, std::nullopt, bp.h_bf16);
                bfp4_slot_matmul(SlotMode::grouped, bp.h_bf16, weights.w_down, bp.idx_t, bp.y_grp_view, cfg.fidelity);
                untilize_row_scatter(bp.y_rows_buf, bp.targets_t, yall, 0U);
            }
            for (std::uint32_t q = 0U; q < K; ++q) {
                const Tensor p = ttnn::tilize_with_zero_padding(plane_rms[q]);
                if (q == 0U) {
                    ttnn::add(p, 0.0f, std::nullopt, std::nullopt, out);
                } else {
                    ttnn::add(out, p, std::nullopt, std::nullopt, out);
                }
            }
        };

        auto bench_ms = [&](const auto& fn, int warmup, int iters) {
            for (int i = 0; i < warmup; ++i) {
                fn();
            }
            tt::tt_metal::distributed::Synchronize(dev, std::nullopt);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                fn();
            }
            tt::tt_metal::distributed::Synchronize(dev, std::nullopt);
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
        };

        // Equal-layout comparisons: (1) both starting from x_rm, (2) both starting from x_tile (paying untilize).
        const double unfused_rm_ms = bench_ms([&]() { run_unfused_on_rm(x_rm); }, 2, 5);
        const double fused_rm_ms = bench_ms(
            [&]() { bfp4_prefill_ffn(x_rm, weights.w_gate, weights.w_up, weights.w_down, tables.view(), out, cfg); },
            2,
            10);
        const double unfused_tile_ms = bench_ms(
            [&]() {
                const Tensor x_u = ttnn::untilize(x_tile);
                run_unfused_on_rm(x_u);
            },
            2,
            5);
        const double fused_untilize_ms = bench_ms(
            [&]() {
                const Tensor x_u = ttnn::untilize(x_tile);
                bfp4_prefill_ffn(x_u, weights.w_gate, weights.w_up, weights.w_down, tables.view(), out, cfg);
            },
            2,
            10);

        const double cut_rm = 1.0 - (fused_rm_ms / unfused_rm_ms);
        const double cut_tile = 1.0 - (fused_untilize_ms / unfused_tile_ms);
        std::cout << "bfp4_prefill_ffn bench (Qwen4 R=2048, 256 slots, empty=" << n_empty << " partial=" << n_partial
                  << " hot>128=" << n_hot << " max=" << max_cnt << " groups=" << groups.size() << "): "
                  << "rm: unfused=" << unfused_rm_ms << " ms/layer, fused=" << fused_rm_ms << " ms/layer ("
                  << (fused_rm_ms * 40.0) << " ms/chunk, cut=" << (cut_rm * 100.0) << "%); "
                  << "tile+untilize: unfused=" << unfused_tile_ms << " ms/layer, fused=" << fused_untilize_ms
                  << " ms/layer (" << (fused_untilize_ms * 40.0) << " ms/chunk, cut=" << (cut_tile * 100.0) << "%)\n";

        CHECK(fused_rm_ms <= 6.0);
        CHECK(cut_rm >= 0.45);
        CHECK(fused_untilize_ms <= 6.0);
        CHECK(cut_tile >= 0.45);
    }
}
