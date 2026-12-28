// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/compute_config.hpp"
#include "dense/rope.hpp"
#include "dense/tensor_helpers.hpp"
#include "device_fixture.hpp"
#include "model/dense/qsa_tables.hpp"
#include "ops/qsa_prep/plan.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/qsa_index_prep.hpp"
#include "ttiom/ops/qsa_prep.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_write.hpp"

using namespace ttiom::ops;
using tt::tt_metal::BufferType;
using tt::tt_metal::Layout;
using tt::tt_metal::TensorMemoryLayout;
using ttiom::ops::detail::kQsaPrepCores;
using ttiom::ops::detail::kQsaPrepHeadDim;
using ttiom::ops::detail::kQsaPrepHeadTiles;
using ttiom::ops::detail::kQsaPrepKvHeads;
using ttiom::ops::detail::kQsaPrepKvRowsCount;
using ttiom::ops::detail::kQsaPrepKvWidth;
using ttiom::ops::detail::kQsaPrepQHeads;
using ttiom::ops::detail::kQsaPrepQWidth;
using ttiom::ops::detail::kQsaPrepRopeDim;
using ttiom::ops::detail::kQsaPrepRows;
using ttiom::ops::detail::QsaPrepCbBytes;
using ttiom::ops::detail::QsaPrepInputMeta;
using ttiom::ops::detail::QsaPrepPlan;
using ttiom::ops::detail::QsaPrepTensorMeta;
using ttiom::ops::detail::validate_qsa_prep;
using ttnn::DataType;

namespace {

constexpr std::uintptr_t kFakeDev = 0x1000U;

QsaPrepTensorMeta make_meta(
    std::vector<std::uint32_t> shape,
    DataType dt,
    Layout layout,
    BufferType bt,
    std::uintptr_t buf_id,
    TensorMemoryLayout ml = TensorMemoryLayout::INTERLEAVED,
    std::uintptr_t dev_id = kFakeDev) {
    return QsaPrepTensorMeta{
        .shape = std::move(shape),
        .dtype = dt,
        .layout = layout,
        .buffer_type = bt,
        .memory_layout = ml,
        .device_id = dev_id,
        .buffer_id = buf_id,
    };
}

QsaPrepInputMeta make_valid_meta(
    std::uint32_t q_norm_w = kQsaPrepHeadDim,
    std::uint32_t k_norm_w = kQsaPrepHeadDim,
    bool with_live_rows = true,
    std::uint32_t seq_len = 256,
    bool state_4d_sessions = true,
    std::uint32_t sessions = 2) {
    std::uintptr_t id = 1;
    QsaPrepInputMeta m;
    m.q = make_meta({1, 1, 32, 4096}, DataType::FLOAT32, Layout::TILE, BufferType::DRAM, id++);
    m.k = make_meta({1, 1, 32, 512}, DataType::FLOAT32, Layout::TILE, BufferType::DRAM, id++);
    m.v = make_meta({1, 1, 32, 512}, DataType::BFLOAT16, Layout::TILE, BufferType::DRAM, id++);
    m.q_norm = make_meta({1, q_norm_w}, DataType::BFLOAT16, Layout::TILE, BufferType::DRAM, id++);
    m.k_norm = make_meta({1, k_norm_w}, DataType::BFLOAT16, Layout::TILE, BufferType::DRAM, id++);
    m.cos_hi = make_meta({seq_len, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.sin_hi = make_meta({seq_len, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.cos_lo = make_meta({seq_len, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.sin_lo = make_meta({seq_len, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.positions = make_meta({1, 32}, DataType::UINT32, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.kv_rows = make_meta({64}, DataType::UINT32, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.q_out = make_meta({1, 16, 32, 256}, DataType::FLOAT32, Layout::TILE, BufferType::DRAM, id++);
    const std::vector<std::uint32_t> state_shape = state_4d_sessions
                                                       ? std::vector<std::uint32_t>{sessions, 2, seq_len, 256}
                                                       : std::vector<std::uint32_t>{1, 1, 2U * sessions * seq_len, 256};
    m.k_state = make_meta(state_shape, DataType::BFLOAT8_B, Layout::TILE, BufferType::DRAM, id++);
    m.v_state = make_meta(state_shape, DataType::BFLOAT8_B, Layout::TILE, BufferType::DRAM, id++);
    if (with_live_rows) {
        m.live_rows_table = make_meta({1}, DataType::UINT32, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    }
    m.grid_x = 11;
    m.grid_y = 10;
    return m;
}

template <typename Fn>
void expect_invalid(Fn&& fn, const char* substr) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        threw = true;
        CHECK_MESSAGE(
            std::string(e.what()).find(substr) != std::string::npos, "expected '", substr, "' in: ", e.what());
    }
    CHECK(threw);
}

// Independent host BFP8_b face-row packer matching tt-metal convert_u32_to_bfp<Bfp8_b, false>.
void ref_pack_bfp8_face_row(const bfloat16* in16, std::uint8_t& exp_out, std::uint8_t* mant_out) {
    std::uint16_t raw[16];
    std::uint32_t shared = 0;
    for (std::uint32_t j = 0; j < 16U; ++j) {
        raw[j] = std::bit_cast<std::uint16_t>(in16[j]);
        const std::uint32_t e = (raw[j] >> 7) & 0xFFU;
        if (e > shared) {
            shared = e;
        }
    }
    exp_out = static_cast<std::uint8_t>(shared);
    for (std::uint32_t j = 0; j < 16U; ++j) {
        const std::uint32_t e = (raw[j] >> 7) & 0xFFU;
        if (e == 0U) {
            mant_out[j] = 0;
            continue;
        }
        const std::uint32_t diff = shared - e;
        std::uint32_t m = (1U << 23) | ((raw[j] & 0x7FU) << 16);
        m = diff < 32U ? (m >> diff) : 0U;
        const std::uint32_t rem = m & 0x1FFFFU;
        m >>= 17;
        if (rem > 0x10000U || (rem == 0x10000U && (m & 1U) != 0U)) {
            ++m;
        }
        if (m > 127U) {
            m = 127U;
        }
        const std::uint32_t sign = (m == 0U) ? 0U : ((raw[j] >> 15) & 1U);
        mant_out[j] = static_cast<std::uint8_t>((sign << 7) | m);
    }
}

void ref_patch_bfp8_row(std::vector<std::uint8_t>& state_bytes, std::uint32_t dst_row, const bfloat16* row256) {
    constexpr std::uint32_t kTileBytes = 1088U;
    const std::uint32_t tile_row = dst_row >> 5;
    const std::uint32_t in_tile = dst_row & 31U;
    const std::uint32_t fr = in_tile & 15U;
    for (std::uint32_t k = 0; k < kQsaPrepHeadTiles; ++k) {
        std::uint8_t* tile =
            state_bytes.data() + static_cast<std::size_t>(tile_row * kQsaPrepHeadTiles + k) * kTileBytes;
        for (std::uint32_t h = 0; h < 2U; ++h) {
            const std::uint32_t face = (in_tile >> 4) * 2U + h;
            ref_pack_bfp8_face_row(
                row256 + k * 32U + h * 16U, tile[face * 16U + fr], tile + 64U + face * 256U + fr * 16U);
        }
    }
}

struct HostRefResult {
    std::vector<double> q_fp64;         // [16, 32, 256]
    std::vector<float> q_fp32;          // [16, 32, 256]
    std::vector<double> k_fp64;         // [2, 32, 256]
    std::vector<bfloat16> k_bf16;       // [2, 32, 256]
    std::vector<std::uint8_t> k_state;  // raw BFP8_b tile bytes
    std::vector<std::uint8_t> v_state;  // raw BFP8_b tile bytes
};

// Independent FP64/FP32 + exact integer BFP8_b host reference for qsa_prep.
HostRefResult ref_qsa_prep(
    const std::vector<float>& q,          // [32, 4096]
    const std::vector<float>& k,          // [32, 512]
    const std::vector<bfloat16>& v,       // [32, 512]
    const std::vector<bfloat16>& q_norm,  // [256] or [4096]
    const std::vector<bfloat16>& k_norm,  // [256] or [512]
    const std::vector<bfloat16>& cos_hi,  // [S, 64]
    const std::vector<bfloat16>& sin_hi,  // [S, 64]
    const std::vector<bfloat16>& cos_lo,  // [S, 64]
    const std::vector<bfloat16>& sin_lo,  // [S, 64]
    std::uint32_t seq_len,
    const std::vector<std::uint32_t>& positions,  // [32]
    const std::vector<std::uint32_t>& kv_rows,    // [64]
    const std::vector<std::uint8_t>& k_state_in,
    const std::vector<std::uint8_t>& v_state_in,
    std::uint32_t total_kv_rows,
    const QsaPrepConfig& cfg,
    std::uint32_t m_live) {
    const std::uint32_t active_rows = (m_live >= 1U && m_live <= 16U) ? m_live : kQsaPrepRows;
    const bool q_rep = (q_norm.size() == kQsaPrepQWidth);
    const bool k_rep = (k_norm.size() == kQsaPrepKvWidth);

    HostRefResult res;
    res.q_fp64.assign(std::size_t{kQsaPrepQHeads} * kQsaPrepRows * kQsaPrepHeadDim, 0.0);
    res.q_fp32.assign(res.q_fp64.size(), 0.0f);
    res.k_fp64.assign(std::size_t{kQsaPrepKvHeads} * kQsaPrepRows * kQsaPrepHeadDim, 0.0);
    res.k_bf16.assign(res.k_fp64.size(), bfloat16(0.0f));
    res.k_state = k_state_in;
    res.v_state = v_state_in;

    auto process_head = [&](const std::vector<float>& src,
                            std::uint32_t total_cols,
                            const std::vector<bfloat16>& w,
                            bool w_replicated,
                            std::uint32_t head,
                            std::vector<double>& dst_fp64,
                            std::vector<float>* dst_fp32,
                            std::vector<bfloat16>* dst_bf16) {
        const std::size_t w_off = w_replicated ? std::size_t{head} * kQsaPrepHeadDim : 0U;
        for (std::uint32_t r = 0; r < active_rows; ++r) {
            const std::size_t src_row = std::size_t{r} * total_cols + std::size_t{head} * kQsaPrepHeadDim;
            const std::size_t dst_row = (std::size_t{head} * kQsaPrepRows + r) * kQsaPrepHeadDim;

            double sum_sq64 = 0.0;
            for (std::uint32_t d = 0; d < kQsaPrepHeadDim; ++d) {
                const double x = static_cast<double>(src[src_row + d]);
                sum_sq64 += x * x;
            }
            const double scale64 =
                1.0 / std::sqrt(sum_sq64 / static_cast<double>(kQsaPrepHeadDim) + static_cast<double>(cfg.eps));
            const float scale32 = 1.0f / std::sqrt(static_cast<float>(sum_sq64) * (1.0f / 256.0f) + cfg.eps);

            std::array<double, kQsaPrepHeadDim> normed64{};
            std::array<float, kQsaPrepHeadDim> normed32{};
            for (std::uint32_t d = 0; d < kQsaPrepHeadDim; ++d) {
                const double wf64 = 1.0 + static_cast<double>(static_cast<float>(w[w_off + d]));
                const float wf32 = 1.0f + static_cast<float>(w[w_off + d]);
                normed64[d] = (static_cast<double>(src[src_row + d]) * scale64) * wf64;
                normed32[d] = (src[src_row + d] * scale32) * wf32;
            }

            std::uint32_t p = positions[r];
            if (p >= seq_len) {
                p = 0U;
            }
            const std::size_t rope_off = std::size_t{p} * kQsaPrepRopeDim;
            constexpr std::uint32_t kRopeBase = kQsaPrepHeadDim - kQsaPrepRopeDim;  // 192
            for (std::uint32_t i = 0; i < kQsaPrepRopeDim; i += 2U) {
                const double c0_64 = static_cast<double>(static_cast<float>(cos_hi[rope_off + i])) +
                                     static_cast<double>(static_cast<float>(cos_lo[rope_off + i]));
                const double c1_64 = static_cast<double>(static_cast<float>(cos_hi[rope_off + i + 1U])) +
                                     static_cast<double>(static_cast<float>(cos_lo[rope_off + i + 1U]));
                const double s0_64 = static_cast<double>(static_cast<float>(sin_hi[rope_off + i])) +
                                     static_cast<double>(static_cast<float>(sin_lo[rope_off + i]));
                const double s1_64 = static_cast<double>(static_cast<float>(sin_hi[rope_off + i + 1U])) +
                                     static_cast<double>(static_cast<float>(sin_lo[rope_off + i + 1U]));
                const double xe64 = normed64[kRopeBase + i];
                const double xo64 = normed64[kRopeBase + i + 1U];
                normed64[kRopeBase + i] = xe64 * c0_64 - xo64 * s0_64;
                normed64[kRopeBase + i + 1U] = xo64 * c1_64 + xe64 * s1_64;

                const float c0_32 = static_cast<float>(cos_hi[rope_off + i]) + static_cast<float>(cos_lo[rope_off + i]);
                const float c1_32 =
                    static_cast<float>(cos_hi[rope_off + i + 1U]) + static_cast<float>(cos_lo[rope_off + i + 1U]);
                const float s0_32 = static_cast<float>(sin_hi[rope_off + i]) + static_cast<float>(sin_lo[rope_off + i]);
                const float s1_32 =
                    static_cast<float>(sin_hi[rope_off + i + 1U]) + static_cast<float>(sin_lo[rope_off + i + 1U]);
                const float xe32 = normed32[kRopeBase + i];
                const float xo32 = normed32[kRopeBase + i + 1U];
                normed32[kRopeBase + i] = (xe32 * c0_32) - (xo32 * s0_32);
                normed32[kRopeBase + i + 1U] = (xo32 * c1_32) + (xe32 * s1_32);
            }

            for (std::uint32_t d = 0; d < kQsaPrepHeadDim; ++d) {
                dst_fp64[dst_row + d] = normed64[d];
                if (dst_fp32 != nullptr) {
                    (*dst_fp32)[dst_row + d] = normed32[d];
                }
                if (dst_bf16 != nullptr) {
                    (*dst_bf16)[dst_row + d] = bfloat16(normed32[d]);
                }
            }
        }
    };

    for (std::uint32_t h = 0; h < kQsaPrepQHeads; ++h) {
        process_head(q, kQsaPrepQWidth, q_norm, q_rep, h, res.q_fp64, &res.q_fp32, nullptr);
    }
    for (std::uint32_t g = 0; g < kQsaPrepKvHeads; ++g) {
        process_head(k, kQsaPrepKvWidth, k_norm, k_rep, g, res.k_fp64, nullptr, &res.k_bf16);
        for (std::uint32_t r = 0; r < active_rows; ++r) {
            const std::uint32_t dst_row = kv_rows[g * kQsaPrepRows + r];
            if (dst_row == skip_row || dst_row >= total_kv_rows) {
                continue;
            }
            const bfloat16* k_row = res.k_bf16.data() + (std::size_t{g} * kQsaPrepRows + r) * kQsaPrepHeadDim;
            const bfloat16* v_row = v.data() + std::size_t{r} * kQsaPrepKvWidth + std::size_t{g} * kQsaPrepHeadDim;
            ref_patch_bfp8_row(res.k_state, dst_row, k_row);
            ref_patch_bfp8_row(res.v_state, dst_row, v_row);
        }
    }
    return res;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("qsa_prep plan accepts valid contracts and builds 20 disjoint cores") {
        // Single-head norms, [N, 2, S, 256] state, with live_rows_table.
        {
            const auto m = make_valid_meta(256, 256, true, 128, true, 2);
            const QsaPrepPlan p = validate_qsa_prep(m, QsaPrepConfig{.eps = 1e-6f});
            CHECK(p.eps == doctest::Approx(1e-6f));
            CHECK_FALSE(p.q_norm_replicated);
            CHECK_FALSE(p.k_norm_replicated);
            CHECK(p.has_live_rows);
            CHECK(p.seq_len == 128U);
            CHECK(p.total_kv_rows == 512U);  // 2 * 2 * 128
            CHECK(p.q_cb_bytes == QsaPrepCbBytes::q_total(true));
            CHECK(p.k_cb_bytes == QsaPrepCbBytes::k_total());
            CHECK(p.v_cb_bytes == QsaPrepCbBytes::v_total(true));
            CHECK(p.q_cb_bytes < 256U * 1024U);
            CHECK(p.k_cb_bytes < 256U * 1024U);
            CHECK(p.v_cb_bytes < 64U * 1024U);

            std::set<std::pair<std::size_t, std::size_t>> seen;
            for (const auto& c : p.q_cores) {
                seen.emplace(c.x, c.y);
            }
            for (const auto& c : p.k_cores) {
                seen.emplace(c.x, c.y);
            }
            for (const auto& c : p.v_cores) {
                seen.emplace(c.x, c.y);
            }
            CHECK(seen.size() == kQsaPrepCores);
        }

        // Replicated norms ([1, 4096] / [1, 512]), flat state [1, 1, T, 256], L1 norms/tables, omitted live_rows_table.
        {
            auto m = make_valid_meta(4096, 512, false, 256, false, 4);
            m.q_norm.shape = {1, 1, 1, 4096};
            m.q_norm.buffer_type = BufferType::L1;
            m.k_norm.shape = {1, 1, 1, 512};
            m.k_norm.buffer_type = BufferType::L1;
            m.positions.shape = {32};
            m.positions.buffer_type = BufferType::L1;
            m.kv_rows.shape = {1, 64};
            m.kv_rows.buffer_type = BufferType::L1;
            const QsaPrepPlan p = validate_qsa_prep(m, QsaPrepConfig{.eps = 1e-5f});
            CHECK(p.q_norm_replicated);
            CHECK(p.k_norm_replicated);
            CHECK_FALSE(p.has_live_rows);
            CHECK(p.seq_len == 256U);
            CHECK(p.total_kv_rows == 2048U);
            CHECK(p.q_cb_bytes == QsaPrepCbBytes::q_total(false));
            CHECK(p.v_cb_bytes == QsaPrepCbBytes::v_total(false));
        }

        // State total_kv_rows may differ from cos_hi S (e.g. N=1, S_kv=64 while cos_hi has S=512).
        {
            auto m = make_valid_meta(256, 256, true, 512, true, 1);
            m.k_state.shape = {1, 2, 64, 256};
            m.v_state.shape = {1, 1, 128, 256};
            const QsaPrepPlan p = validate_qsa_prep(m);
            CHECK(p.seq_len == 512U);
            CHECK(p.total_kv_rows == 128U);
        }
    }

    TEST_CASE("qsa_prep plan rejects invalid eps, grid, device, shapes, dtypes, layouts, memory, and aliasing") {
        // eps
        expect_invalid([&] { (void)validate_qsa_prep(make_valid_meta(), {.eps = 0.0f}); }, "eps");
        expect_invalid([&] { (void)validate_qsa_prep(make_valid_meta(), {.eps = -1e-6f}); }, "eps");
        expect_invalid(
            [&] { (void)validate_qsa_prep(make_valid_meta(), {.eps = std::numeric_limits<float>::quiet_NaN()}); },
            "eps");
        expect_invalid(
            [&] { (void)validate_qsa_prep(make_valid_meta(), {.eps = std::numeric_limits<float>::infinity()}); },
            "eps");

        // grid < 20 cores
        {
            auto m = make_valid_meta();
            m.grid_x = 4;
            m.grid_y = 4;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "grid");
        }

        // host tensor / device mismatch
        {
            auto m = make_valid_meta();
            m.q.device_id = 0;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "q");
        }
        {
            auto m = make_valid_meta();
            m.k_state.device_id = 0;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "k_state");
        }
        {
            auto m = make_valid_meta();
            m.v.device_id = kFakeDev + 1U;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "v");
        }

        // q / k / v / q_out shapes, dtypes, layouts, memory
        {
            auto m = make_valid_meta();
            m.q.shape = {1, 1, 64, 4096};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "q");
        }
        {
            auto m = make_valid_meta();
            m.q.dtype = DataType::BFLOAT16;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "q");
        }
        {
            auto m = make_valid_meta();
            m.q.layout = Layout::ROW_MAJOR;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "q");
        }
        {
            auto m = make_valid_meta();
            m.q.buffer_type = BufferType::L1;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "q");
        }
        {
            auto m = make_valid_meta();
            m.k.shape = {1, 1, 32, 256};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "k");
        }
        {
            auto m = make_valid_meta();
            m.k.dtype = DataType::BFLOAT16;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "k");
        }
        {
            auto m = make_valid_meta();
            m.v.dtype = DataType::FLOAT32;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "v");
        }
        {
            auto m = make_valid_meta();
            m.v.shape = {1, 2, 32, 256};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "v");
        }
        {
            auto m = make_valid_meta();
            m.q_out.shape = {1, 1, 32, 4096};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "q_out");
        }
        {
            auto m = make_valid_meta();
            m.q_out.dtype = DataType::BFLOAT16;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "q_out");
        }

        // q_norm / k_norm
        {
            auto m = make_valid_meta();
            m.q_norm.shape = {1, 512};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "q_norm");
        }
        {
            auto m = make_valid_meta();
            m.q_norm.dtype = DataType::FLOAT32;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "q_norm");
        }
        {
            auto m = make_valid_meta();
            m.k_norm.shape = {1, 128};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "k_norm");
        }
        {
            auto m = make_valid_meta();
            m.k_norm.layout = Layout::ROW_MAJOR;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "k_norm");
        }

        // RoPE tables
        {
            auto m = make_valid_meta();
            m.cos_hi.shape = {0, 64};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "cos_hi");
        }
        {
            auto m = make_valid_meta();
            m.sin_hi.shape = {128, 64};  // mismatches cos_hi S=256
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "sin_hi");
        }
        {
            auto m = make_valid_meta();
            m.cos_lo.layout = Layout::TILE;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "cos_lo");
        }
        {
            auto m = make_valid_meta();
            m.sin_lo.shape = {256, 32};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "sin_lo");
        }

        // positions / kv_rows
        {
            auto m = make_valid_meta();
            m.positions.shape = {64};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "positions");
        }
        {
            auto m = make_valid_meta();
            m.positions.dtype = DataType::INT32;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "positions");
        }
        {
            auto m = make_valid_meta();
            m.kv_rows.shape = {32};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "kv_rows");
        }
        {
            auto m = make_valid_meta();
            m.kv_rows.layout = Layout::TILE;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "kv_rows");
        }

        // k_state / v_state
        {
            auto m = make_valid_meta();
            m.k_state.dtype = DataType::BFLOAT16;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "k_state");
        }
        {
            auto m = make_valid_meta();
            m.v_state.dtype = DataType::FLOAT32;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "v_state");
        }
        {
            auto m = make_valid_meta();
            m.k_state.shape = {2, 2, 48, 256};  // S not multiple of 32
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "k_state");
        }
        {
            auto m = make_valid_meta();
            m.k_state.shape = {2, 4, 64, 256};  // head dim != 2
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "k_state");
        }
        {
            auto m = make_valid_meta();
            m.v_state.shape = {1, 2, 256, 256};  // total_rows 512 != k_state's 1024
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "v_state");
        }
        {
            // uint64_t wraparound: 0xAAAAAAAB * 2 * 0xC0000000 == 2^64 + 2^31 (wraps to 0x80000000 <= uint32_t::max).
            auto m = make_valid_meta();
            m.k_state.shape = {0xAAAAAAABU, 2U, 0xC0000000U, 256U};
            m.v_state.shape = m.k_state.shape;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "k_state");
        }

        // live_rows_table
        {
            auto m = make_valid_meta();
            m.live_rows_table->shape = {2};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "live_rows_table");
        }
        {
            auto m = make_valid_meta();
            m.live_rows_table->shape = {};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "live_rows_table");
        }
        {
            // uint64_t wraparound: (641 * 6700417 * 0xFFFFFFFF)^2 == (2^64 - 1)^2 == 1 (mod 2^64).
            auto m = make_valid_meta();
            m.live_rows_table->shape = {641U, 6700417U, 0xFFFFFFFFU, 641U, 6700417U, 0xFFFFFFFFU};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "live_rows_table");
        }
        {
            auto m = make_valid_meta();
            m.live_rows_table->dtype = DataType::INT32;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "live_rows_table");
        }

        // aliasing
        {
            auto m = make_valid_meta();
            m.q_out.buffer_id = m.q.buffer_id;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "q_out");
        }
        {
            auto m = make_valid_meta();
            m.k_state.buffer_id = m.v_state.buffer_id;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "k_state");
        }
        {
            auto m = make_valid_meta();
            m.v_state.buffer_id = m.v.buffer_id;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "v_state");
        }
    }

    TEST_CASE("qsa_prep host reference matches worked analytical example and BFP8_b edge cases") {
        // Worked analytical example:
        // Row 0, head 0 of Q: all 256 entries = 2.0f -> rms^2 = 4.0, eps = 0 -> with eps = 1e-6:
        // scale = 1 / sqrt(4 + 1e-6). Zero-centred q_norm = 0.5f -> w' = 1.5f -> normed = 2 * 1.5 * scale ≈ 1.5.
        // At position p = 1, set cos = 0 (hi=0, lo=0), sin = 1 (hi=1, lo=0):
        //   unrotated cols 0..191 stay ≈ 1.5
        //   rotated cols 192..255: (xe, xo) -> (-xo, +xe) = (-1.5, +1.5).
        constexpr std::uint32_t S = 64;
        std::vector<float> q(kQsaPrepRows * kQsaPrepQWidth, 0.0f);
        std::vector<float> k(kQsaPrepRows * kQsaPrepKvWidth, 0.0f);
        std::vector<bfloat16> v(kQsaPrepRows * kQsaPrepKvWidth, bfloat16(0.0f));
        for (std::uint32_t d = 0; d < kQsaPrepHeadDim; ++d) {
            q[d] = 2.0f;
            k[d] = 4.0f;
            v[d] = bfloat16(1.25f);
        }
        std::vector<bfloat16> q_norm(kQsaPrepHeadDim, bfloat16(0.5f));
        std::vector<bfloat16> k_norm(kQsaPrepHeadDim, bfloat16(0.0f));  // w' = 1.0
        std::vector<bfloat16> cos_hi(S * kQsaPrepRopeDim, bfloat16(1.0f));
        std::vector<bfloat16> sin_hi(S * kQsaPrepRopeDim, bfloat16(0.0f));
        std::vector<bfloat16> cos_lo(S * kQsaPrepRopeDim, bfloat16(0.0f));
        std::vector<bfloat16> sin_lo(S * kQsaPrepRopeDim, bfloat16(0.0f));
        for (std::uint32_t d = 0; d < kQsaPrepRopeDim; ++d) {
            cos_hi[1U * kQsaPrepRopeDim + d] = bfloat16(0.0f);
            sin_hi[1U * kQsaPrepRopeDim + d] = bfloat16(1.0f);
        }
        std::vector<std::uint32_t> positions(kQsaPrepRows, 0U);
        positions[0] = 1U;
        std::vector<std::uint32_t> kv_rows(kQsaPrepKvRowsCount, skip_row);
        kv_rows[0] = 5U;  // head 0 row 0 -> dst_row 5

        const std::uint32_t total_kv_rows = 2U * S;
        const std::size_t state_bytes = std::size_t{total_kv_rows / 32U} * kQsaPrepHeadTiles * 1088U;
        std::vector<std::uint8_t> k_state_in(state_bytes, 0xA5U);
        std::vector<std::uint8_t> v_state_in(state_bytes, 0x5AU);

        const auto res = ref_qsa_prep(
            q,
            k,
            v,
            q_norm,
            k_norm,
            cos_hi,
            sin_hi,
            cos_lo,
            sin_lo,
            S,
            positions,
            kv_rows,
            k_state_in,
            v_state_in,
            total_kv_rows,
            QsaPrepConfig{.eps = 1e-6f},
            1U);

        const double expected_normed = 2.0 * 1.5 / std::sqrt(4.0 + 1e-6);
        CHECK(res.q_fp64[0] == doctest::Approx(expected_normed).epsilon(1e-12));
        CHECK(res.q_fp64[191] == doctest::Approx(expected_normed).epsilon(1e-12));
        CHECK(res.q_fp64[192] == doctest::Approx(-expected_normed).epsilon(1e-12));
        CHECK(res.q_fp64[193] == doctest::Approx(expected_normed).epsilon(1e-12));

        // Verify exact BFP8_b packing on edge cases: ±0, denormal, normal, tie-to-even, saturation.
        std::array<bfloat16, 16> edge{};
        edge[0] = bfloat16(1.0f);                                  // exp = 127, mant = 1.0 -> 0x40 (64)
        edge[1] = bfloat16(-0.0f);                                 // exp = 0 -> 0x00 (sign stripped)
        edge[2] = std::bit_cast<bfloat16>(std::uint16_t{0x007F});  // max BF16 denormal (exp = 0 -> 0x00)
        edge[3] = bfloat16(1.9921875f);                            // 0x3FFF: 1 + 127/128 -> rounds to 127 (saturated)
        edge[4] = std::bit_cast<bfloat16>(std::uint16_t{0x3F81});  // diff = 0 tie-to-even -> 64 (round down)
        edge[5] = std::bit_cast<bfloat16>(std::uint16_t{0x3F83});  // diff = 0 tie-to-even -> 66 (round up)
        edge[6] = std::bit_cast<bfloat16>(std::uint16_t{0xBF83});  // diff = 0 negative tie-to-even -> -66 (0xC2)
        edge[7] = std::bit_cast<bfloat16>(std::uint16_t{0x3F02});  // diff = 1 tie-to-even -> 32 (round down)
        edge[8] = std::bit_cast<bfloat16>(std::uint16_t{0x3F06});  // diff = 1 tie-to-even -> 34 (round up)
        for (std::size_t j = 9; j < 16; ++j) {
            edge[j] = bfloat16(0.0f);
        }
        std::uint8_t shared_exp = 0;
        std::array<std::uint8_t, 16> mant{};
        ref_pack_bfp8_face_row(edge.data(), shared_exp, mant.data());
        CHECK(shared_exp == 127U);
        CHECK(mant[0] == 64U);
        CHECK(mant[1] == 0U);
        CHECK(mant[2] == 0U);
        CHECK(mant[3] == 127U);
        CHECK(mant[4] == 64U);
        CHECK(mant[5] == 66U);
        CHECK(mant[6] == 0xC2U);
        CHECK(mant[7] == 32U);
        CHECK(mant[8] == 34U);

        // Verify untouched tiles in k_state/v_state remain bitwise unchanged.
        for (std::size_t i = 8U * 1088U; i < state_bytes; ++i) {
            CHECK(res.k_state[i] == 0xA5U);
            CHECK(res.v_state[i] == 0x5AU);
        }
    }

    TEST_CASE("qsa_prep merged plan builds 25 disjoint cores and rejects bad grid, contracts, and cross-aliasing") {
        auto make_merged_meta = [](std::uint32_t seq_len = 256, std::uint32_t sessions = 2) {
            QsaPrepInputMeta m = make_valid_meta(kQsaPrepHeadDim, kQsaPrepHeadDim, true, seq_len, true, sessions);
            std::uintptr_t id = 100;
            ttiom::ops::detail::QsaPrepIndexInputMeta ix;
            ix.ix_qk = make_meta({1, 1, 32, 640}, DataType::FLOAT32, Layout::TILE, BufferType::DRAM, id++);
            ix.ix_q_norm = make_meta({1, 128}, DataType::BFLOAT16, Layout::TILE, BufferType::DRAM, id++);
            ix.ix_k_norm = make_meta({1, 128}, DataType::BFLOAT16, Layout::TILE, BufferType::DRAM, id++);
            ix.pool_positions = make_meta({1, 32}, DataType::UINT32, Layout::ROW_MAJOR, BufferType::DRAM, id++);
            ix.pool_sources = make_meta({32, 4}, DataType::UINT32, Layout::ROW_MAJOR, BufferType::DRAM, id++);
            ix.pooled_rows = make_meta({32}, DataType::UINT32, Layout::ROW_MAJOR, BufferType::DRAM, id++);
            ix.tail_rows = make_meta({32}, DataType::UINT32, Layout::ROW_MAJOR, BufferType::DRAM, id++);
            ix.ix_q16_out = make_meta({1, 4, 32, 128}, DataType::BFLOAT16, Layout::TILE, BufferType::DRAM, id++);
            ix.tail_state =
                make_meta({1, 1, 3U * sessions, 128}, DataType::FLOAT32, Layout::ROW_MAJOR, BufferType::DRAM, id++);
            ix.pooled_state = make_meta(
                {1, 1, sessions * (seq_len / 4U) + 32U, 128},
                DataType::BFLOAT8_B,
                Layout::TILE,
                BufferType::DRAM,
                id++);
            m.index = std::move(ix);
            return m;
        };

        const QsaPrepPlan p = validate_qsa_prep(make_merged_meta());
        REQUIRE(p.index.has_value());
        std::set<tt::tt_metal::CoreCoord> all_cores;
        for (const auto& c : p.q_cores) {
            all_cores.insert(c);
        }
        for (const auto& c : p.k_cores) {
            all_cores.insert(c);
        }
        for (const auto& c : p.v_cores) {
            all_cores.insert(c);
        }
        for (const auto& c : p.index->q_cores) {
            all_cores.insert(c);
        }
        all_cores.insert(p.index->k_core);
        CHECK(all_cores.size() == ttiom::ops::detail::kQsaPrepMergedCores);

        // Grid with 24 cores fails merged validation.
        {
            auto m = make_merged_meta();
            m.grid_x = 6;
            m.grid_y = 4;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "grid");
        }
        // Indexer contract violation propagates.
        {
            auto m = make_merged_meta();
            m.index->ix_qk.shape = {1, 1, 32, 512};
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "ix_qk");
        }
        // Cross-device check.
        {
            auto m = make_merged_meta();
            m.index->ix_qk.device_id = kFakeDev + 1U;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "ix_qk");
        }
        // Cross-aliasing: QSA output aliasing indexer input/output, and indexer output aliasing QSA input.
        {
            auto m = make_merged_meta();
            m.q_out.buffer_id = m.index->ix_qk.buffer_id;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "q_out");
        }
        {
            auto m = make_merged_meta();
            m.k_state.buffer_id = m.index->pooled_state.buffer_id;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "k_state");
        }
        {
            auto m = make_merged_meta();
            m.index->ix_q16_out.buffer_id = m.q.buffer_id;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "ix_q16_out");
        }
        {
            auto m = make_merged_meta();
            m.index->tail_state.buffer_id = m.v.buffer_id;
            expect_invalid([&] { (void)validate_qsa_prep(m); }, "tail_state");
        }
    }
}

namespace {

using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorSpec;
using ttnn::Tensor;

const MemoryConfig kDram{};
const MemoryConfig kL1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

std::vector<float> make_random_floats(std::size_t n, std::uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

std::vector<bfloat16> make_random_bf16(std::size_t n, std::uint32_t seed, float scale = 0.25f) {
    const auto f = make_random_floats(n, seed, scale);
    std::vector<bfloat16> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = bfloat16(f[i]);
    }
    return out;
}

struct RopeFixture {
    std::uint32_t seq_len = 0;
    std::vector<bfloat16> cos_hi_host, sin_hi_host, cos_lo_host, sin_lo_host;
    Tensor cos_hi, sin_hi, cos_lo, sin_lo;
    Tensor trans64;
};

RopeFixture make_rope_fixture(ttnn::MeshDevice& dev, std::uint32_t seq_len) {
    ttiom::dense::RopeFreqs freqs{};
    for (std::size_t i = 0; i < freqs.size(); ++i) {
        freqs[i] = static_cast<float>(std::pow(10'000'000.0, -2.0 * static_cast<double>(i) / 64.0));
    }
    auto make_hi_lo = [&](bool sine) {
        const std::vector<float> vals = ttiom::dense::rope_values(freqs, sine, 0, seq_len);
        std::vector<bfloat16> hi(vals.size()), lo(vals.size());
        for (std::size_t i = 0; i < vals.size(); ++i) {
            hi[i] = bfloat16(vals[i]);
            lo[i] = bfloat16(vals[i] - static_cast<float>(hi[i]));
        }
        return std::pair{std::move(hi), std::move(lo)};
    };
    auto [chi, clo] = make_hi_lo(false);
    auto [shi, slo] = make_hi_lo(true);
    const TensorSpec rspec(
        ttnn::Shape({seq_len, kQsaPrepRopeDim}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), kDram));
    RopeFixture f;
    f.seq_len = seq_len;
    f.cos_hi_host = chi;
    f.sin_hi_host = shi;
    f.cos_lo_host = clo;
    f.sin_lo_host = slo;
    f.cos_hi = Tensor::from_vector(std::move(chi), rspec, &dev);
    f.sin_hi = Tensor::from_vector(std::move(shi), rspec, &dev);
    f.cos_lo = Tensor::from_vector(std::move(clo), rspec, &dev);
    f.sin_lo = Tensor::from_vector(std::move(slo), rspec, &dev);

    const std::vector<bfloat16> t32 = ttiom::dense::trans_matrix(false);
    std::vector<bfloat16> t64(std::size_t{64} * 64, bfloat16(0.0f));
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t i = 0; i < 32; ++i) {
            for (std::size_t j = 0; j < 32; ++j) {
                t64[((b * 32 + i) * 64) + (b * 32) + j] = t32[(i * 32) + j];
            }
        }
    }
    f.trans64 = Tensor::from_vector(
        std::move(t64),
        TensorSpec(ttnn::Shape({1, 1, 64, 64}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), kDram)),
        &dev);
    return f;
}

Tensor upload_u32(
    ttnn::MeshDevice& dev,
    const std::vector<std::uint32_t>& v,
    const ttnn::Shape& shape,
    const MemoryConfig& mc = kDram) {
    return Tensor::from_vector(
        v, TensorSpec(shape, TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), mc)), &dev);
}

Tensor upload_bf16_norm(
    ttnn::MeshDevice& dev, const std::vector<bfloat16>& v, std::uint32_t width, const MemoryConfig& mc = kDram) {
    return Tensor::from_vector(
        v, TensorSpec(ttnn::Shape({1, width}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mc)), &dev);
}

std::vector<bfloat16> replicate_norm(const std::vector<bfloat16>& single, std::uint32_t heads) {
    std::vector<bfloat16> out;
    out.reserve(single.size() * heads);
    for (std::uint32_t h = 0; h < heads; ++h) {
        out.insert(out.end(), single.begin(), single.end());
    }
    return out;
}

std::uint64_t fp32_ulp_diff(float a, float b) {
    auto to_ord = [](float x) -> std::int64_t {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
        if ((bits & 0x7FFF'FFFFU) == 0U) {
            return 0;
        }
        return (bits & 0x8000'0000U) != 0 ? -static_cast<std::int64_t>(bits & 0x7FFF'FFFFU)
                                          : static_cast<std::int64_t>(bits & 0x7FFF'FFFFU);
    };
    const std::int64_t d = to_ord(a) - to_ord(b);
    return static_cast<std::uint64_t>(d < 0 ? -d : d);
}

double rel_l2_fp32(
    const std::vector<float>& got, const std::vector<float>& expected, std::uint32_t heads, std::uint32_t active_rows) {
    double num = 0.0;
    double den = 0.0;
    for (std::uint32_t h = 0; h < heads; ++h) {
        for (std::uint32_t r = 0; r < active_rows; ++r) {
            for (std::uint32_t d = 0; d < kQsaPrepHeadDim; ++d) {
                const std::size_t idx = (std::size_t{h} * kQsaPrepRows + r) * kQsaPrepHeadDim + d;
                const double diff = static_cast<double>(got[idx]) - static_cast<double>(expected[idx]);
                num += diff * diff;
                den += static_cast<double>(expected[idx]) * static_cast<double>(expected[idx]);
            }
        }
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

void check_q_ulp(
    const std::vector<float>& got,
    const std::vector<float>& expected,
    std::uint32_t active_rows,
    std::uint64_t max_allowed_ulp,
    const char* label) {
    REQUIRE(got.size() == expected.size());
    std::uint64_t worst = 0;
    std::size_t mismatches = 0;
    for (std::uint32_t h = 0; h < kQsaPrepQHeads; ++h) {
        for (std::uint32_t r = 0; r < active_rows; ++r) {
            for (std::uint32_t d = 0; d < kQsaPrepHeadDim; ++d) {
                const std::size_t idx = (std::size_t{h} * kQsaPrepRows + r) * kQsaPrepHeadDim + d;
                const std::uint64_t u = fp32_ulp_diff(got[idx], expected[idx]);
                worst = std::max(worst, u);
                if (u > max_allowed_ulp) {
                    ++mismatches;
                }
            }
        }
    }
    CHECK_MESSAGE(
        mismatches == 0,
        std::string(label),
        ": ",
        mismatches,
        " elements exceeded ",
        max_allowed_ulp,
        " ULP (worst=",
        worst,
        ")");
}

// Unfused Qsa::run Q path: block_norm(G=256, zero_centred) -> page_view [1,16,32,256] -> rope32.
// Returns {rope32_host, post_block_norm_host} (both [16, 32, 256] FP32).
std::pair<std::vector<float>, std::vector<float>> unfused_q_path(
    ttnn::MeshDevice& dev,
    const Tensor& q,
    const Tensor& q_norm_4096,
    const RopeFixture& rope,
    const Tensor& positions_1x32,
    float eps) {
    using Index = ttsl::SmallVector<std::uint32_t>;
    const Index step{1, 1, 1, 1};
    const Tensor q_normed =
        ttnn::zeros(ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepQWidth}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
    block_norm(q, q_norm_4096, eps, q_normed, kQsaPrepHeadDim, true);
    const Tensor qh =
        ttiom::dense::page_view(q_normed, ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}));
    std::vector<float> q_normed_host = qh.to_vector<float>();

    auto make_ang = [&](DataType dt) {
        return ttnn::zeros(ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepRopeDim}), dt, Layout::TILE, std::ref(dev));
    };
    Tensor cos_hi = make_ang(DataType::BFLOAT16);
    Tensor sin_hi = make_ang(DataType::BFLOAT16);
    Tensor cos_lo = make_ang(DataType::BFLOAT16);
    Tensor sin_lo = make_ang(DataType::BFLOAT16);
    ttiom::dense::gather_cos_sin({.cos = rope.cos_hi, .sin = rope.sin_hi}, positions_1x32, cos_hi, sin_hi);
    ttiom::dense::gather_cos_sin({.cos = rope.cos_lo, .sin = rope.sin_lo}, positions_1x32, cos_lo, sin_lo);
    const Tensor cos32 =
        ttnn::add(ttnn::typecast(cos_hi, DataType::FLOAT32), ttnn::typecast(cos_lo, DataType::FLOAT32));
    const Tensor sin32 =
        ttnn::add(ttnn::typecast(sin_hi, DataType::FLOAT32), ttnn::typecast(sin_lo, DataType::FLOAT32));

    constexpr std::uint32_t kGroups = kQsaPrepQHeads;
    constexpr std::uint32_t kTiles = kQsaPrepHeadDim / 32;
    constexpr std::uint32_t kRopeTiles = kQsaPrepRopeDim / 32;
    constexpr std::uint32_t kTileValues = 1024;
    const auto rows_view = [&](const Tensor& t, std::uint32_t n) {
        return ttiom::dense::page_view(t, ttnn::Shape({1, kGroups, n, kTileValues}), 0, Layout::ROW_MAJOR);
    };
    const Tensor rot = ttnn::zeros(
        ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepRopeDim}),
        DataType::FLOAT32,
        Layout::TILE,
        std::ref(dev));
    ttnn::slice(
        rows_view(qh, kTiles),
        Index{0, 0, kTiles - kRopeTiles, 0},
        Index{1, kGroups, kTiles, kTileValues},
        step,
        std::nullopt,
        rows_view(rot, kRopeTiles));
    const Tensor hi = ttnn::typecast(rot, DataType::BFLOAT16);
    const Tensor lo = ttnn::subtract(rot, ttnn::typecast(hi, DataType::FLOAT32));
    const auto cfg = ttiom::dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4);
    const Tensor xt_hi =
        ttnn::matmul(hi, rope.trans64, false, false, std::nullopt, DataType::FLOAT32, std::nullopt, std::nullopt, cfg);
    const Tensor xt_lo =
        ttnn::matmul(lo, rope.trans64, false, false, std::nullopt, DataType::FLOAT32, std::nullopt, std::nullopt, cfg);
    const Tensor xt = ttnn::add(xt_hi, xt_lo);
    const Tensor rotated = ttnn::add(ttnn::multiply(rot, cos32), ttnn::multiply(xt, sin32));
    Tensor out_rows = rows_view(qh, kTiles);
    ttnn::experimental::slice_write(
        rows_view(rotated, kRopeTiles),
        out_rows,
        Index{0, 0, kTiles - kRopeTiles, 0},
        Index{1, kGroups, kTiles, kTileValues},
        step);
    return {qh.to_vector<float>(), std::move(q_normed_host)};
}

// Applies exact FP32 hi+lo adjacent-pair RoPE on the host to a [16, 32, 256] post-block_norm tensor.
std::vector<float> apply_exact_rope_fp32(
    std::vector<float> normed,
    const RopeFixture& rope,
    const std::vector<std::uint32_t>& positions,
    std::uint32_t active_rows) {
    constexpr std::uint32_t kRopeBase = kQsaPrepHeadDim - kQsaPrepRopeDim;
    for (std::uint32_t h = 0; h < kQsaPrepQHeads; ++h) {
        for (std::uint32_t r = 0; r < active_rows; ++r) {
            const std::uint32_t p = positions[r] < rope.seq_len ? positions[r] : 0U;
            const std::size_t ro = std::size_t{p} * kQsaPrepRopeDim;
            const std::size_t base = (std::size_t{h} * kQsaPrepRows + r) * kQsaPrepHeadDim + kRopeBase;
            for (std::uint32_t i = 0; i < kQsaPrepRopeDim; i += 2U) {
                const float c0 =
                    static_cast<float>(rope.cos_hi_host[ro + i]) + static_cast<float>(rope.cos_lo_host[ro + i]);
                const float c1 = static_cast<float>(rope.cos_hi_host[ro + i + 1U]) +
                                 static_cast<float>(rope.cos_lo_host[ro + i + 1U]);
                const float s0 =
                    static_cast<float>(rope.sin_hi_host[ro + i]) + static_cast<float>(rope.sin_lo_host[ro + i]);
                const float s1 = static_cast<float>(rope.sin_hi_host[ro + i + 1U]) +
                                 static_cast<float>(rope.sin_lo_host[ro + i + 1U]);
                const float xe = normed[base + i];
                const float xo = normed[base + i + 1U];
                normed[base + i] = (xe * c0) - (xo * s0);
                normed[base + i + 1U] = (xo * c1) + (xe * s1);
            }
        }
    }
    return normed;
}

std::vector<std::uint32_t> host_words(const Tensor& t) {
    const Tensor cpu = t.cpu();
    const auto words = tt::tt_metal::host_buffer::get_as<std::uint32_t>(cpu.host_tensor());
    return {words.begin(), words.end()};
}

std::vector<std::uint8_t> words_to_bytes(const std::vector<std::uint32_t>& words) {
    std::vector<std::uint8_t> bytes(words.size() * 4U);
    std::memcpy(bytes.data(), words.data(), bytes.size());
    return bytes;
}

Tensor make_bfp8_state(ttnn::MeshDevice& dev, const ttnn::Shape& shape, const std::vector<std::uint32_t>& raw_words) {
    const TensorSpec s(shape, TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), kDram));
    return Tensor(tt::tt_metal::HostBuffer(raw_words), s).to_device(&dev);
}

// Builds a deterministic BFP8_b state tensor initialized from float values (returning both raw words and device
// tensor).
std::pair<Tensor, std::vector<std::uint32_t>> make_init_bfp8_state(
    ttnn::MeshDevice& dev, const ttnn::Shape& shape, std::uint32_t seed) {
    const TensorSpec s(shape, TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), kDram));
    std::size_t elems = 1;
    for (std::uint32_t i = 0; i < shape.rank(); ++i) {
        elems *= shape[i];
    }
    const Tensor host_t = Tensor::from_vector(make_random_floats(elems, seed, 0.5f), s);
    const auto words = tt::tt_metal::host_buffer::get_as<std::uint32_t>(host_t.host_tensor());
    std::vector<std::uint32_t> raw(words.begin(), words.end());
    return {Tensor(tt::tt_metal::HostBuffer(raw), s).to_device(&dev), std::move(raw)};
}

// Applies unfused block_norm(G=256) + exact FP32 RoPE (host) -> BF16 -> ops::write_tile_rows for K,
// and untilize + ops::write_tile_rows for V, returning raw BFP8_b words for both states.
std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>> unfused_kv_write_tile_rows(
    ttnn::MeshDevice& dev,
    const Tensor& k_t,
    const Tensor& v_t,
    const Tensor& k_norm_512,
    const RopeFixture& rope,
    const std::vector<std::uint32_t>& positions,
    const Tensor& kv_rows_t,
    const std::vector<std::uint32_t>& k_init_words,
    const std::vector<std::uint32_t>& v_init_words,
    std::uint32_t total_kv_rows,
    float eps,
    std::uint32_t active_rows) {
    // 1. K: block_norm on device -> exact FP32 RoPE -> BF16 ROW_MAJOR [1, 1, 64, 256] -> write_tile_rows.
    const Tensor k_normed =
        ttnn::zeros(ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepKvWidth}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
    block_norm(k_t, k_norm_512, eps, k_normed, kQsaPrepHeadDim, true);
    const Tensor kh =
        ttiom::dense::page_view(k_normed, ttnn::Shape({1, kQsaPrepKvHeads, kQsaPrepRows, kQsaPrepHeadDim}));
    auto kh_host = kh.to_vector<float>();

    constexpr std::uint32_t kRopeBase = kQsaPrepHeadDim - kQsaPrepRopeDim;
    std::vector<bfloat16> k_bf16_rows(std::size_t{kQsaPrepKvHeads} * kQsaPrepRows * kQsaPrepHeadDim, bfloat16(0.0f));
    for (std::uint32_t g = 0; g < kQsaPrepKvHeads; ++g) {
        for (std::uint32_t r = 0; r < kQsaPrepRows; ++r) {
            const std::size_t row_off = (std::size_t{g} * kQsaPrepRows + r) * kQsaPrepHeadDim;
            if (r < active_rows) {
                const std::uint32_t p = positions[r] < rope.seq_len ? positions[r] : 0U;
                const std::size_t ro = std::size_t{p} * kQsaPrepRopeDim;
                for (std::uint32_t i = 0; i < kQsaPrepRopeDim; i += 2U) {
                    const float c0 =
                        static_cast<float>(rope.cos_hi_host[ro + i]) + static_cast<float>(rope.cos_lo_host[ro + i]);
                    const float c1 = static_cast<float>(rope.cos_hi_host[ro + i + 1U]) +
                                     static_cast<float>(rope.cos_lo_host[ro + i + 1U]);
                    const float s0 =
                        static_cast<float>(rope.sin_hi_host[ro + i]) + static_cast<float>(rope.sin_lo_host[ro + i]);
                    const float s1 = static_cast<float>(rope.sin_hi_host[ro + i + 1U]) +
                                     static_cast<float>(rope.sin_lo_host[ro + i + 1U]);
                    const float xe = kh_host[row_off + kRopeBase + i];
                    const float xo = kh_host[row_off + kRopeBase + i + 1U];
                    kh_host[row_off + kRopeBase + i] = (xe * c0) - (xo * s0);
                    kh_host[row_off + kRopeBase + i + 1U] = (xo * c1) + (xe * s1);
                }
            }
            for (std::uint32_t d = 0; d < kQsaPrepHeadDim; ++d) {
                k_bf16_rows[row_off + d] = bfloat16(kh_host[row_off + d]);
            }
        }
    }

    const Tensor k_src = Tensor::from_vector(
        k_bf16_rows,
        TensorSpec(
            ttnn::Shape({1, 1, kQsaPrepKvRowsCount, kQsaPrepHeadDim}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), kDram)),
        &dev);
    const Tensor vh = ttiom::dense::page_view(v_t, ttnn::Shape({1, kQsaPrepKvHeads, kQsaPrepRows, kQsaPrepHeadDim}));
    const Tensor v_untilized = ttnn::untilize(vh);
    const Tensor v_src = ttiom::dense::page_view(
        v_untilized, ttnn::Shape({1, 1, kQsaPrepKvRowsCount, kQsaPrepHeadDim}), 0, Layout::ROW_MAJOR);

    const ttnn::Shape flat_shape({1, 1, total_kv_rows, kQsaPrepHeadDim});
    const Tensor k_st = make_bfp8_state(dev, flat_shape, k_init_words);
    const Tensor v_st = make_bfp8_state(dev, flat_shape, v_init_words);
    write_tile_rows(k_src, kv_rows_t, k_st);
    write_tile_rows(v_src, kv_rows_t, v_st);
    return {host_words(k_st), host_words(v_st)};
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("qsa_prep Q path matches FP32 reference and unfused block_norm+rope32 across M_live, norms, and L1") {
        ttnn::MeshDevice& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 128;
        constexpr float eps = 1e-6f;
        const RopeFixture rope = make_rope_fixture(dev, S);

        const auto q_host = make_random_floats(kQsaPrepRows * kQsaPrepQWidth, 101U, 0.75f);
        const auto k_host = make_random_floats(kQsaPrepRows * kQsaPrepKvWidth, 102U, 0.75f);
        const auto v_host = make_random_bf16(kQsaPrepRows * kQsaPrepKvWidth, 103U, 0.5f);
        const auto q_norm_256 = make_random_bf16(kQsaPrepHeadDim, 104U, 0.3f);
        const auto k_norm_256 = make_random_bf16(kQsaPrepHeadDim, 105U, 0.3f);
        const auto q_norm_4096 = replicate_norm(q_norm_256, kQsaPrepQHeads);
        const auto k_norm_512 = replicate_norm(k_norm_256, kQsaPrepKvHeads);

        std::vector<std::uint32_t> positions(kQsaPrepRows, 0U);
        for (std::uint32_t r = 0; r < kQsaPrepRows; ++r) {
            positions[r] = (r * 7U + 3U) % S;
        }
        std::vector<std::uint32_t> kv_rows(kQsaPrepKvRowsCount, skip_row);

        const Tensor q_t = Tensor::from_vector(
            q_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepQWidth}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
            &dev);
        const Tensor k_t = Tensor::from_vector(
            k_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepKvWidth}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
            &dev);
        const Tensor v_t = Tensor::from_vector(
            v_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepKvWidth}),
                TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), kDram)),
            &dev);
        const Tensor qn_single_dram = upload_bf16_norm(dev, q_norm_256, kQsaPrepHeadDim, kDram);
        const Tensor qn_rep_dram = upload_bf16_norm(dev, q_norm_4096, kQsaPrepQWidth, kDram);
        const Tensor qn_single_l1 = upload_bf16_norm(dev, q_norm_256, kQsaPrepHeadDim, kL1);
        const Tensor kn_single_dram = upload_bf16_norm(dev, k_norm_256, kQsaPrepHeadDim, kDram);
        const Tensor pos_dram = upload_u32(dev, positions, ttnn::Shape({1, kQsaPrepRows}), kDram);
        const Tensor pos_l1 = upload_u32(dev, positions, ttnn::Shape({kQsaPrepRows}), kL1);
        const Tensor kv_rows_dram = upload_u32(dev, kv_rows, ttnn::Shape({kQsaPrepKvRowsCount}), kDram);

        const Tensor k_state =
            ttnn::zeros(ttnn::Shape({1, 2, S, kQsaPrepHeadDim}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev));
        const Tensor v_state =
            ttnn::zeros(ttnn::Shape({1, 2, S, kQsaPrepHeadDim}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev));

        // Unfused reference on device (exact block_norm + TF32 rope32, plus exact host FP32 RoPE on block_norm).
        const auto [unfused_q_host, unfused_q_normed_host] = unfused_q_path(dev, q_t, qn_rep_dram, rope, pos_dram, eps);
        const auto exact_from_bn = apply_exact_rope_fp32(unfused_q_normed_host, rope, positions, kQsaPrepRows);

        const std::vector<std::uint8_t> dummy_state(std::size_t{2U * S / 32U} * kQsaPrepHeadTiles * 1088U, 0U);
        const auto host_ref = ref_qsa_prep(
            q_host,
            k_host,
            v_host,
            q_norm_256,
            k_norm_256,
            rope.cos_hi_host,
            rope.sin_hi_host,
            rope.cos_lo_host,
            rope.sin_lo_host,
            S,
            positions,
            kv_rows,
            dummy_state,
            dummy_state,
            2U * S,
            QsaPrepConfig{.eps = eps},
            32U);

        // 1. Test M_live = 1, 2, 3, 4, 5, 16, 32 and omitted (nullopt).
        const std::array<std::optional<std::uint32_t>, 8> m_cases = {1U, 2U, 3U, 4U, 5U, 16U, 32U, std::nullopt};
        std::vector<float> q_out_single_m32;
        for (const auto m_opt : m_cases) {
            const std::uint32_t active_rows =
                (m_opt.has_value() && *m_opt >= 1U && *m_opt <= 16U) ? *m_opt : kQsaPrepRows;
            const Tensor q_out = ttnn::zeros(
                ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev));
            std::optional<Tensor> lr_t;
            if (m_opt.has_value()) {
                lr_t = upload_u32(dev, {*m_opt}, ttnn::Shape({1}), kDram);
            }
            qsa_prep(
                q_t,
                k_t,
                v_t,
                qn_single_dram,
                kn_single_dram,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_dram,
                kv_rows_dram,
                q_out,
                k_state,
                v_state,
                QsaPrepConfig{.eps = eps},
                lr_t);
            const auto got = q_out.to_vector<float>();

            // Bitwise (0 ULP) match against exact block_norm + exact FP32 RoPE!
            check_q_ulp(got, exact_from_bn, active_rows, 0U, "vs exact block_norm + FP32 RoPE");
            // End-to-end vs independent CPU FP32 reference (< 1e-6 rel L2; SFPU rsqrt vs IEEE 1/sqrt)
            // and vs unfused block_norm + TF32 rope32 (< 1e-5 rel L2).
            CHECK(rel_l2_fp32(got, host_ref.q_fp32, kQsaPrepQHeads, active_rows) < 1e-6);
            CHECK(rel_l2_fp32(got, unfused_q_host, kQsaPrepQHeads, active_rows) < 1e-5);

            if (!m_opt.has_value()) {
                q_out_single_m32 = got;
            }
        }

        // 2. Single-head [1, 256] vs replicated [1, 4096] q_norm must be bitwise identical.
        {
            const Tensor q_out_rep = ttnn::zeros(
                ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev));
            qsa_prep(
                q_t,
                k_t,
                v_t,
                qn_rep_dram,
                kn_single_dram,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_dram,
                kv_rows_dram,
                q_out_rep,
                k_state,
                v_state,
                QsaPrepConfig{.eps = eps},
                std::nullopt);
            const auto got_rep = q_out_rep.to_vector<float>();
            REQUIRE(got_rep.size() == q_out_single_m32.size());
            CHECK(std::memcmp(got_rep.data(), q_out_single_m32.data(), got_rep.size() * sizeof(float)) == 0);
        }

        // 3. L1 q_norm, L1 positions, L1 live_rows_table must match DRAM bitwise on active rows.
        {
            const Tensor q_out_l1 = ttnn::zeros(
                ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev));
            const Tensor lr_l1 = upload_u32(dev, {3U}, ttnn::Shape({1}), kL1);
            qsa_prep(
                q_t,
                k_t,
                v_t,
                qn_single_l1,
                kn_single_dram,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_l1,
                kv_rows_dram,
                q_out_l1,
                k_state,
                v_state,
                QsaPrepConfig{.eps = eps},
                lr_l1);
            const auto got_l1 = q_out_l1.to_vector<float>();
            check_q_ulp(got_l1, exact_from_bn, 3U, 0U, "L1 inputs vs exact block_norm + FP32 RoPE");
        }
    }

    TEST_CASE(
        "qsa_prep K/V BFP8_b parity matches write_tile_rows across edge cases, norm forms, state shapes, and L1") {
        ttnn::MeshDevice& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 128;
        constexpr std::uint32_t N = 2;
        constexpr std::uint32_t total_kv_rows = N * 2U * S;
        constexpr float eps = 1e-6f;
        const RopeFixture rope = make_rope_fixture(dev, S);

        auto q_host = make_random_floats(kQsaPrepRows * kQsaPrepQWidth, 201U, 0.5f);
        auto k_host = make_random_floats(kQsaPrepRows * kQsaPrepKvWidth, 202U, 0.75f);
        auto v_host = make_random_bf16(kQsaPrepRows * kQsaPrepKvWidth, 203U, 1.0f);
        const auto q_norm_256 = make_random_bf16(kQsaPrepHeadDim, 204U, 0.25f);
        const auto k_norm_256 = make_random_bf16(kQsaPrepHeadDim, 205U, 0.25f);
        const auto k_norm_512 = replicate_norm(k_norm_256, kQsaPrepKvHeads);

        // Plant BFP8_b edge cases into V row 0 (both heads): fill all 16 elements of Face 0 row 0 with exp <= 127
        // so shared == 127 deterministically on both heads, covering +0, -0, BF16 denormals, diff=0 and diff=1
        // tie-to-even boundaries, saturation (0x3FFF / 0xBFFF), tiny normal, and an all-zero/denormal Face 1 row.
        for (std::uint32_t g = 0; g < kQsaPrepKvHeads; ++g) {
            // Row 0 Face 0 (all 16 slots explicitly populated, max exp == 127):
            const std::size_t r0 = std::size_t{0} * kQsaPrepKvWidth + std::size_t{g} * kQsaPrepHeadDim;
            v_host[r0 + 0] = bfloat16(1.0f);                                   // exp=127 -> 64
            v_host[r0 + 1] = bfloat16(0.0f);                                   // +0 -> 0
            v_host[r0 + 2] = bfloat16(-0.0f);                                  // -0 -> 0 (sign stripped)
            v_host[r0 + 3] = std::bit_cast<bfloat16>(std::uint16_t{0x0001});   // min positive denormal -> 0
            v_host[r0 + 4] = std::bit_cast<bfloat16>(std::uint16_t{0x007F});   // max positive denormal -> 0
            v_host[r0 + 5] = std::bit_cast<bfloat16>(std::uint16_t{0x807F});   // max negative denormal -> 0
            v_host[r0 + 6] = std::bit_cast<bfloat16>(std::uint16_t{0x3FFF});   // 1.9921875 -> 127 -> 128 -> sat 127
            v_host[r0 + 7] = std::bit_cast<bfloat16>(std::uint16_t{0xBFFF});   // -1.9921875 -> sat -127 (0xFF)
            v_host[r0 + 8] = std::bit_cast<bfloat16>(std::uint16_t{0x3F81});   // diff=0 tie-to-even -> 64 (round down)
            v_host[r0 + 9] = std::bit_cast<bfloat16>(std::uint16_t{0x3F83});   // diff=0 tie-to-even -> 66 (round up)
            v_host[r0 + 10] = std::bit_cast<bfloat16>(std::uint16_t{0xBF83});  // diff=0 neg tie-to-even -> -66 (0xC2)
            v_host[r0 + 11] = std::bit_cast<bfloat16>(std::uint16_t{0x3F02});  // diff=1 tie-to-even -> 32 (round down)
            v_host[r0 + 12] = std::bit_cast<bfloat16>(std::uint16_t{0x3F06});  // diff=1 tie-to-even -> 34 (round up)
            v_host[r0 + 13] = std::bit_cast<bfloat16>(std::uint16_t{0xBF06});  // diff=1 neg tie-to-even -> -34 (0xA2)
            v_host[r0 + 14] = std::bit_cast<bfloat16>(std::uint16_t{0x0080});  // tiny normal (diff >= 32 -> 0)
            v_host[r0 + 15] = std::bit_cast<bfloat16>(std::uint16_t{0xBF81});  // diff=0 neg tie-to-even -> -64 (0xC0)
            // Face 1 row 0: all zeros / -0 / denormals (shared exp == 0).
            for (std::uint32_t j = 16; j < 32; ++j) {
                v_host[r0 + j] = (j % 3 == 0)
                                     ? bfloat16(-0.0f)
                                     : (j % 3 == 1 ? std::bit_cast<bfloat16>(std::uint16_t{0x003F}) : bfloat16(0.0f));
            }
            // Also plant an all-zero K row at row 2 to test K zero-input norm + BFP8_b packing.
            const std::size_t kr2 = std::size_t{2} * kQsaPrepKvWidth + std::size_t{g} * kQsaPrepHeadDim;
            std::fill_n(k_host.begin() + static_cast<std::ptrdiff_t>(kr2), kQsaPrepHeadDim, 0.0f);
        }

        std::vector<std::uint32_t> positions(kQsaPrepRows, 0U);
        for (std::uint32_t r = 0; r < kQsaPrepRows; ++r) {
            positions[r] = (r * 3U + 5U) % S;
        }
        // Row mapping covering 2 sessions (u=0 for even rows, u=1 for odd rows), crossing multiple 32-row tile rows.
        std::vector<std::uint32_t> kv_rows_all(kQsaPrepKvRowsCount, skip_row);
        for (std::uint32_t r = 0; r < kQsaPrepRows; ++r) {
            const std::uint32_t u = (r < 4U) ? 0U : (r & 1U);
            const std::uint32_t p = (r < 4U) ? (10U + r) : ((r * 3U + 7U) % S);
            for (std::uint32_t g = 0; g < kQsaPrepKvHeads; ++g) {
                kv_rows_all[g * kQsaPrepRows + r] = (2U * u + g) * S + p;
            }
        }

        const Tensor q_t = Tensor::from_vector(
            q_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepQWidth}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
            &dev);
        const Tensor k_t = Tensor::from_vector(
            k_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepKvWidth}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
            &dev);
        const Tensor v_t = Tensor::from_vector(
            v_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepKvWidth}),
                TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), kDram)),
            &dev);
        const Tensor qn_t = upload_bf16_norm(dev, q_norm_256, kQsaPrepHeadDim, kDram);
        const Tensor kn_single_dram = upload_bf16_norm(dev, k_norm_256, kQsaPrepHeadDim, kDram);
        const Tensor kn_rep_dram = upload_bf16_norm(dev, k_norm_512, kQsaPrepKvWidth, kDram);
        const Tensor kn_single_l1 = upload_bf16_norm(dev, k_norm_256, kQsaPrepHeadDim, kL1);
        const Tensor pos_t = upload_u32(dev, positions, ttnn::Shape({1, kQsaPrepRows}), kDram);
        const Tensor q_out = ttnn::zeros(
            ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}),
            DataType::FLOAT32,
            Layout::TILE,
            std::ref(dev));

        const ttnn::Shape shape_4d({N, 2U, S, kQsaPrepHeadDim});
        const ttnn::Shape shape_flat({1U, 1U, total_kv_rows, kQsaPrepHeadDim});
        const auto [k_seed_t, k_init_words] = make_init_bfp8_state(dev, shape_4d, 301U);
        const auto [v_seed_t, v_init_words] = make_init_bfp8_state(dev, shape_4d, 302U);
        (void)k_seed_t;
        (void)v_seed_t;

        // 1. Test M_live = 1, 4 (single-tile fast path) and M_live = 32 / omitted (multi-tile general path)
        //    bitwise against unfused block_norm + exact FP32 RoPE + ops::write_tile_rows!
        const std::array<std::optional<std::uint32_t>, 4> m_cases = {1U, 4U, 32U, std::nullopt};
        std::vector<std::uint32_t> k_words_single_m32;
        std::vector<std::uint32_t> v_words_single_m32;
        for (const auto m_opt : m_cases) {
            const std::uint32_t active_rows =
                (m_opt.has_value() && *m_opt >= 1U && *m_opt <= 16U) ? *m_opt : kQsaPrepRows;
            // Mask kv_rows >= active_rows to skip_row for write_tile_rows reference.
            std::vector<std::uint32_t> ref_kv_rows = kv_rows_all;
            for (std::uint32_t g = 0; g < kQsaPrepKvHeads; ++g) {
                for (std::uint32_t r = active_rows; r < kQsaPrepRows; ++r) {
                    ref_kv_rows[g * kQsaPrepRows + r] = skip_row;
                }
            }
            const Tensor kv_rows_t = upload_u32(dev, kv_rows_all, ttnn::Shape({kQsaPrepKvRowsCount}), kDram);
            const Tensor ref_kv_rows_t = upload_u32(dev, ref_kv_rows, ttnn::Shape({kQsaPrepKvRowsCount}), kDram);
            const auto [exp_k_words, exp_v_words] = unfused_kv_write_tile_rows(
                dev,
                k_t,
                v_t,
                kn_rep_dram,
                rope,
                positions,
                ref_kv_rows_t,
                k_init_words,
                v_init_words,
                total_kv_rows,
                eps,
                active_rows);

            const Tensor k_state = make_bfp8_state(dev, shape_4d, k_init_words);
            const Tensor v_state = make_bfp8_state(dev, shape_4d, v_init_words);
            std::optional<Tensor> lr_t;
            if (m_opt.has_value()) {
                lr_t = upload_u32(dev, {*m_opt}, ttnn::Shape({1}), kDram);
            }
            qsa_prep(
                q_t,
                k_t,
                v_t,
                qn_t,
                kn_single_dram,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                kv_rows_t,
                q_out,
                k_state,
                v_state,
                QsaPrepConfig{.eps = eps},
                lr_t);

            const auto got_k_words = host_words(k_state);
            const auto got_v_words = host_words(v_state);
            CHECK(got_k_words == exp_k_words);
            CHECK(got_v_words == exp_v_words);

            // Also verify V state bitwise against host integer BFP8_b reference.
            const auto host_ref = ref_qsa_prep(
                q_host,
                k_host,
                v_host,
                q_norm_256,
                k_norm_256,
                rope.cos_hi_host,
                rope.sin_hi_host,
                rope.cos_lo_host,
                rope.sin_lo_host,
                S,
                positions,
                kv_rows_all,
                words_to_bytes(k_init_words),
                words_to_bytes(v_init_words),
                total_kv_rows,
                QsaPrepConfig{.eps = eps},
                m_opt.value_or(32U));
            const auto got_v_bytes = words_to_bytes(got_v_words);
            CHECK(got_v_bytes == host_ref.v_state);

            // Explicitly confirm the planted edge-case face rows on both heads hit shared == 127 (Face 0)
            // and shared == 0 (Face 1) with exact tie-to-even and saturation packed bytes.
            constexpr std::array<std::uint8_t, 16> kExpectedEdgeMant = {
                64U, 0U, 0U, 0U, 0U, 0U, 127U, 0xFFU, 64U, 66U, 0xC2U, 32U, 34U, 0xA2U, 0U, 0xC0U};
            for (std::uint32_t g = 0; g < kQsaPrepKvHeads; ++g) {
                const std::uint32_t dst_row = kv_rows_all[g * kQsaPrepRows + 0U];
                const std::size_t tile_off = static_cast<std::size_t>(dst_row >> 5) * kQsaPrepHeadTiles * 1088U;
                const std::uint32_t fr = dst_row & 15U;
                CHECK(got_v_bytes[tile_off + fr] == 127U);
                for (std::size_t j = 0; j < 16U; ++j) {
                    CHECK(got_v_bytes[tile_off + 64U + fr * 16U + j] == kExpectedEdgeMant[j]);
                }
                CHECK(got_v_bytes[tile_off + 16U + fr] == 0U);
                for (std::size_t j = 0; j < 16U; ++j) {
                    CHECK(got_v_bytes[tile_off + 64U + 256U + fr * 16U + j] == 0U);
                }
            }

            if (!m_opt.has_value()) {
                k_words_single_m32 = got_k_words;
                v_words_single_m32 = got_v_words;
            }
        }

        // 2. [1, 256] vs [1, 512] k_norm + [1, 1, 2*N*S, 256] flat state + L1 k_norm/kv_rows: bitwise identical.
        {
            const Tensor kv_rows_l1 = upload_u32(dev, kv_rows_all, ttnn::Shape({1, kQsaPrepKvRowsCount}), kL1);
            const Tensor k_state_rep = make_bfp8_state(dev, shape_flat, k_init_words);
            const Tensor v_state_rep = make_bfp8_state(dev, shape_flat, v_init_words);
            qsa_prep(
                q_t,
                k_t,
                v_t,
                qn_t,
                kn_rep_dram,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                kv_rows_l1,
                q_out,
                k_state_rep,
                v_state_rep,
                QsaPrepConfig{.eps = eps},
                std::nullopt);
            CHECK(host_words(k_state_rep) == k_words_single_m32);
            CHECK(host_words(v_state_rep) == v_words_single_m32);

            const Tensor k_state_l1 = make_bfp8_state(dev, shape_4d, k_init_words);
            const Tensor v_state_l1 = make_bfp8_state(dev, shape_4d, v_init_words);
            qsa_prep(
                q_t,
                k_t,
                v_t,
                qn_t,
                kn_single_l1,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                kv_rows_l1,
                q_out,
                k_state_l1,
                v_state_l1,
                QsaPrepConfig{.eps = eps},
                std::nullopt);
            CHECK(host_words(k_state_l1) == k_words_single_m32);
            CHECK(host_words(v_state_l1) == v_words_single_m32);
        }
    }

    TEST_CASE("qsa_prep poison preservation, skip_row, multi-Session, Verify Windows, and row independence") {
        ttnn::MeshDevice& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 128;
        constexpr float eps = 1e-6f;
        const RopeFixture rope = make_rope_fixture(dev, S);

        const auto q_host = make_random_floats(kQsaPrepRows * kQsaPrepQWidth, 401U, 0.5f);
        const auto k_host = make_random_floats(kQsaPrepRows * kQsaPrepKvWidth, 402U, 0.5f);
        const auto v_host = make_random_bf16(kQsaPrepRows * kQsaPrepKvWidth, 403U, 0.5f);
        const auto q_norm_256 = make_random_bf16(kQsaPrepHeadDim, 404U, 0.25f);
        const auto k_norm_256 = make_random_bf16(kQsaPrepHeadDim, 405U, 0.25f);

        const Tensor q_t = Tensor::from_vector(
            q_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepQWidth}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
            &dev);
        const Tensor k_t = Tensor::from_vector(
            k_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepKvWidth}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
            &dev);
        const Tensor v_t = Tensor::from_vector(
            v_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepKvWidth}),
                TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), kDram)),
            &dev);
        const Tensor qn_t = upload_bf16_norm(dev, q_norm_256, kQsaPrepHeadDim, kDram);
        const Tensor kn_t = upload_bf16_norm(dev, k_norm_256, kQsaPrepHeadDim, kDram);
        const Tensor kn_rep = upload_bf16_norm(dev, replicate_norm(k_norm_256, kQsaPrepKvHeads), kQsaPrepKvWidth);
        const Tensor q_out = ttnn::zeros(
            ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}),
            DataType::FLOAT32,
            Layout::TILE,
            std::ref(dev));

        // Builds a raw BFP8_b state filled with NaN/Inf exponent poison (0xFF in exponent bytes, distinct non-zero
        // pattern in mantissas) so any stray touch to an untouched row or sibling face row is caught bitwise.
        auto make_poison_words = [](std::uint32_t total_kv_rows, std::uint8_t salt) {
            constexpr std::uint32_t kTileBytes = 1088U;
            const std::uint32_t num_tiles = (total_kv_rows / 32U) * kQsaPrepHeadTiles;
            std::vector<std::uint8_t> bytes(std::size_t{num_tiles} * kTileBytes);
            for (std::uint32_t t = 0; t < num_tiles; ++t) {
                std::uint8_t* tile = bytes.data() + std::size_t{t} * kTileBytes;
                for (std::uint32_t e = 0; e < 64U; ++e) {
                    tile[e] = (e & 1U) ? 0xFFU : 0xFEU;  // NaN/Inf/max-exp poison
                }
                for (std::uint32_t m = 0; m < 1024U; ++m) {
                    tile[64U + m] = static_cast<std::uint8_t>((t * 37U + m * 13U + salt) | 0x81U);
                }
            }
            std::vector<std::uint32_t> words(bytes.size() / 4U);
            std::memcpy(words.data(), bytes.data(), bytes.size());
            return words;
        };

        auto verify_untouched_poison = [](const std::vector<std::uint32_t>& got_words,
                                          const std::vector<std::uint32_t>& poison_words,
                                          const std::vector<std::uint32_t>& kv_rows,
                                          std::uint32_t active_rows,
                                          std::uint32_t total_kv_rows) {
            const auto got = words_to_bytes(got_words);
            const auto poison = words_to_bytes(poison_words);
            REQUIRE(got.size() == poison.size());
            std::vector<bool> touched(total_kv_rows, false);
            for (std::uint32_t g = 0; g < kQsaPrepKvHeads; ++g) {
                for (std::uint32_t r = 0; r < active_rows; ++r) {
                    const std::uint32_t dst = kv_rows[g * kQsaPrepRows + r];
                    if (dst < total_kv_rows) {
                        touched[dst] = true;
                    }
                }
            }
            std::size_t clobbered = 0;
            for (std::uint32_t dst = 0; dst < total_kv_rows; ++dst) {
                if (touched[dst]) {
                    continue;
                }
                const std::uint32_t tr = dst >> 5;
                const std::uint32_t in_tile = dst & 31U;
                const std::uint32_t fr = in_tile & 15U;
                for (std::uint32_t k = 0; k < kQsaPrepHeadTiles; ++k) {
                    const std::size_t tbase = std::size_t{tr * kQsaPrepHeadTiles + k} * 1088U;
                    for (std::uint32_t h = 0; h < 2U; ++h) {
                        const std::uint32_t face = (in_tile >> 4) * 2U + h;
                        if (got[tbase + face * 16U + fr] != poison[tbase + face * 16U + fr]) {
                            ++clobbered;
                        }
                        const std::size_t mbase = tbase + 64U + face * 256U + fr * 16U;
                        if (std::memcmp(got.data() + mbase, poison.data() + mbase, 16U) != 0) {
                            ++clobbered;
                        }
                    }
                }
            }
            CHECK(clobbered == 0);
        };

        // 1. All-skip_row (+ out-of-bounds dst_row) leaves poisoned k_state & v_state 100% bitwise untouched.
        {
            constexpr std::uint32_t N = 1;
            constexpr std::uint32_t total = N * 2U * S;
            const ttnn::Shape st_shape({N, 2U, S, kQsaPrepHeadDim});
            const auto k_poison = make_poison_words(total, 0x11U);
            const auto v_poison = make_poison_words(total, 0x22U);
            const Tensor k_st = make_bfp8_state(dev, st_shape, k_poison);
            const Tensor v_st = make_bfp8_state(dev, st_shape, v_poison);
            std::vector<std::uint32_t> kv_skip(kQsaPrepKvRowsCount, skip_row);
            kv_skip[0] = total;       // out of bounds -> must skip cleanly
            kv_skip[33] = total + 9;  // out of bounds -> must skip cleanly
            const std::vector<std::uint32_t> pos(kQsaPrepRows, 0U);
            qsa_prep(
                q_t,
                k_t,
                v_t,
                qn_t,
                kn_t,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                upload_u32(dev, pos, ttnn::Shape({kQsaPrepRows})),
                upload_u32(dev, kv_skip, ttnn::Shape({kQsaPrepKvRowsCount})),
                q_out,
                k_st,
                v_st,
                QsaPrepConfig{.eps = eps},
                upload_u32(dev, {4U}, ttnn::Shape({1})));
            CHECK(host_words(k_st) == k_poison);
            CHECK(host_words(v_st) == v_poison);
        }

        // 2. 1, 2, and 4 Sessions with Verify Windows (both single-tile and crossing 32-row tile boundaries).
        struct Scenario {
            std::uint32_t sessions;
            std::vector<ttiom::models::qwen4::QsaRow> rows;
            std::uint32_t m_live;
        };
        const std::vector<Scenario> scenarios = {
            // 1 Session, M_live = 1 (single-tile fast path).
            {1U, {{.row = 0, .session = 0, .pos = 15}}, 1U},
            // 1 Session, M_live = 4 Verify Window inside one tile row (pos 10..13).
            {1U,
             {{.row = 0, .session = 0, .pos = 10},
              {.row = 1, .session = 0, .pos = 11},
              {.row = 2, .session = 0, .pos = 12},
              {.row = 3, .session = 0, .pos = 13}},
             4U},
            // 1 Session, M_live = 4 Verify Window crossing a 32-row tile boundary (pos 30..33, multi-tile under live4).
            {1U,
             {{.row = 0, .session = 0, .pos = 30},
              {.row = 1, .session = 0, .pos = 31},
              {.row = 2, .session = 0, .pos = 32},
              {.row = 3, .session = 0, .pos = 33}},
             4U},
            // 1 Session, Verify Window of 8 rows crossing a tile boundary (pos 28..35, general path).
            {1U,
             {{.row = 0, .session = 0, .pos = 28},
              {.row = 1, .session = 0, .pos = 29},
              {.row = 2, .session = 0, .pos = 30},
              {.row = 3, .session = 0, .pos = 31},
              {.row = 4, .session = 0, .pos = 32},
              {.row = 5, .session = 0, .pos = 33},
              {.row = 6, .session = 0, .pos = 34},
              {.row = 7, .session = 0, .pos = 35}},
             8U},
            // 2 Sessions: mixed Verify Window (3 rows) + single decode row, with skipped padding.
            {2U,
             {{.row = 0, .session = 0, .pos = 31},
              {.row = 1, .session = 0, .pos = 32},
              {.row = 2, .session = 0, .pos = 33},
              {.row = 17, .session = 1, .pos = 64}},
             20U},
            // 4 Sessions: all 4 sessions active across rows 0..31 (including Face 2-3 rows 16..31).
            {4U,
             {{.row = 0, .session = 0, .pos = 1},
              {.row = 1, .session = 0, .pos = 2},
              {.row = 5, .session = 1, .pos = 63},
              {.row = 6, .session = 1, .pos = 64},
              {.row = 18, .session = 2, .pos = 95},
              {.row = 19, .session = 2, .pos = 96},
              {.row = 30, .session = 3, .pos = 126},
              {.row = 31, .session = 3, .pos = 127}},
             32U},
        };

        for (const auto& sc : scenarios) {
            const std::uint32_t total = sc.sessions * 2U * S;
            const ttnn::Shape st_shape({sc.sessions, 2U, S, kQsaPrepHeadDim});
            const auto tables = ttiom::models::qwen4::qsa_tables_rows(
                sc.rows, static_cast<int>(kQsaPrepRows), static_cast<int>(sc.sessions), S, 4);
            const std::uint32_t active_rows = (sc.m_live >= 1U && sc.m_live <= 16U) ? sc.m_live : kQsaPrepRows;

            const auto k_poison = make_poison_words(total, static_cast<std::uint8_t>(0x30U + sc.sessions));
            const auto v_poison = make_poison_words(total, static_cast<std::uint8_t>(0x60U + sc.sessions));
            const Tensor k_st = make_bfp8_state(dev, st_shape, k_poison);
            const Tensor v_st = make_bfp8_state(dev, st_shape, v_poison);
            const Tensor pos_t = upload_u32(dev, tables.positions, ttnn::Shape({1, kQsaPrepRows}));
            const Tensor kv_t = upload_u32(dev, tables.kv_rows, ttnn::Shape({kQsaPrepKvRowsCount}));

            qsa_prep(
                q_t,
                k_t,
                v_t,
                qn_t,
                kn_t,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                kv_t,
                q_out,
                k_st,
                v_st,
                QsaPrepConfig{.eps = eps},
                upload_u32(dev, {sc.m_live}, ttnn::Shape({1})));

            const auto got_k = host_words(k_st);
            const auto got_v = host_words(v_st);
            verify_untouched_poison(got_k, k_poison, tables.kv_rows, active_rows, total);
            verify_untouched_poison(got_v, v_poison, tables.kv_rows, active_rows, total);

            // Also verify bitwise match against ops::write_tile_rows on the poisoned state.
            const auto [exp_k, exp_v] = unfused_kv_write_tile_rows(
                dev, k_t, v_t, kn_rep, rope, tables.positions, kv_t, k_poison, v_poison, total, eps, active_rows);
            CHECK(got_k == exp_k);
            CHECK(got_v == exp_v);
        }

        // 3. Row independence under permutation + padding + non-contiguous tile revisit.
        //    Logical rows [0, 1, 2, 3] map to dst_rows in tile rows [0, 1, 0, 2] -> revisiting tile row 0 after tile
        //    row 1 checks that multi-tile write_back waits for its write barrier before re-reading tile row 0!
        {
            constexpr std::uint32_t N = 1;
            constexpr std::uint32_t total = N * 2U * S;
            const ttnn::Shape st_shape({N, 2U, S, kQsaPrepHeadDim});
            const auto k_poison = make_poison_words(total, 0x91U);
            const auto v_poison = make_poison_words(total, 0x92U);

            const std::array<std::uint32_t, 4> logical_pos = {5U, 38U, 6U, 70U};
            const std::array<std::uint32_t, 4> perm_rows = {19U, 3U, 27U, 0U};

            // Build Run A: logical rows at device rows [0, 1, 2, 3] with M_live = 4; rows 4..31 garbage.
            auto q_a = make_random_floats(kQsaPrepRows * kQsaPrepQWidth, 501U, 1.0f);
            auto k_a = make_random_floats(kQsaPrepRows * kQsaPrepKvWidth, 502U, 1.0f);
            auto v_a = make_random_bf16(kQsaPrepRows * kQsaPrepKvWidth, 503U, 1.0f);
            std::vector<std::uint32_t> pos_a(kQsaPrepRows, 99999U);
            std::vector<std::uint32_t> kv_a(kQsaPrepKvRowsCount, skip_row);
            for (std::uint32_t i = 0; i < 4U; ++i) {
                pos_a[i] = logical_pos[i];
                for (std::uint32_t g = 0; g < kQsaPrepKvHeads; ++g) {
                    kv_a[g * kQsaPrepRows + i] = g * S + logical_pos[i];
                }
            }

            // Build Run B: same 4 logical rows placed at permuted device rows [19, 3, 27, 0] with different garbage
            // on the other 28 rows and M_live = 32 (full general path).
            auto q_b = make_random_floats(kQsaPrepRows * kQsaPrepQWidth, 601U, 2.0f);
            auto k_b = make_random_floats(kQsaPrepRows * kQsaPrepKvWidth, 602U, 2.0f);
            auto v_b = make_random_bf16(kQsaPrepRows * kQsaPrepKvWidth, 603U, 2.0f);
            std::vector<std::uint32_t> pos_b(kQsaPrepRows, 88888U);
            std::vector<std::uint32_t> kv_b(kQsaPrepKvRowsCount, skip_row);
            for (std::uint32_t i = 0; i < 4U; ++i) {
                const std::uint32_t dr = perm_rows[i];
                std::copy_n(
                    q_a.begin() + static_cast<std::ptrdiff_t>(std::size_t{i} * kQsaPrepQWidth),
                    kQsaPrepQWidth,
                    q_b.begin() + static_cast<std::ptrdiff_t>(std::size_t{dr} * kQsaPrepQWidth));
                std::copy_n(
                    k_a.begin() + static_cast<std::ptrdiff_t>(std::size_t{i} * kQsaPrepKvWidth),
                    kQsaPrepKvWidth,
                    k_b.begin() + static_cast<std::ptrdiff_t>(std::size_t{dr} * kQsaPrepKvWidth));
                std::copy_n(
                    v_a.begin() + static_cast<std::ptrdiff_t>(std::size_t{i} * kQsaPrepKvWidth),
                    kQsaPrepKvWidth,
                    v_b.begin() + static_cast<std::ptrdiff_t>(std::size_t{dr} * kQsaPrepKvWidth));
                pos_b[dr] = logical_pos[i];
                for (std::uint32_t g = 0; g < kQsaPrepKvHeads; ++g) {
                    kv_b[g * kQsaPrepRows + dr] = g * S + logical_pos[i];
                }
            }

            const Tensor q_out_a = ttnn::zeros(
                ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev));
            const Tensor q_out_b = ttnn::zeros(
                ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev));
            const Tensor k_st_a = make_bfp8_state(dev, st_shape, k_poison);
            const Tensor v_st_a = make_bfp8_state(dev, st_shape, v_poison);
            const Tensor k_st_b = make_bfp8_state(dev, st_shape, k_poison);
            const Tensor v_st_b = make_bfp8_state(dev, st_shape, v_poison);

            auto upload_f32 = [&](const std::vector<float>& d, std::uint32_t w) {
                return Tensor::from_vector(
                    d,
                    TensorSpec(
                        ttnn::Shape({1, 1, kQsaPrepRows, w}),
                        TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
                    &dev);
            };
            auto upload_bf16 = [&](const std::vector<bfloat16>& d, std::uint32_t w) {
                return Tensor::from_vector(
                    d,
                    TensorSpec(
                        ttnn::Shape({1, 1, kQsaPrepRows, w}),
                        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), kDram)),
                    &dev);
            };

            qsa_prep(
                upload_f32(q_a, kQsaPrepQWidth),
                upload_f32(k_a, kQsaPrepKvWidth),
                upload_bf16(v_a, kQsaPrepKvWidth),
                qn_t,
                kn_t,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                upload_u32(dev, pos_a, ttnn::Shape({kQsaPrepRows})),
                upload_u32(dev, kv_a, ttnn::Shape({kQsaPrepKvRowsCount})),
                q_out_a,
                k_st_a,
                v_st_a,
                QsaPrepConfig{.eps = eps},
                upload_u32(dev, {4U}, ttnn::Shape({1})));

            qsa_prep(
                upload_f32(q_b, kQsaPrepQWidth),
                upload_f32(k_b, kQsaPrepKvWidth),
                upload_bf16(v_b, kQsaPrepKvWidth),
                qn_t,
                kn_t,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                upload_u32(dev, pos_b, ttnn::Shape({kQsaPrepRows})),
                upload_u32(dev, kv_b, ttnn::Shape({kQsaPrepKvRowsCount})),
                q_out_b,
                k_st_b,
                v_st_b,
                QsaPrepConfig{.eps = eps},
                upload_u32(dev, {32U}, ttnn::Shape({1})));

            const auto qa_vec = q_out_a.to_vector<float>();
            const auto qb_vec = q_out_b.to_vector<float>();
            std::size_t q_diffs = 0;
            for (std::uint32_t h = 0; h < kQsaPrepQHeads; ++h) {
                for (std::uint32_t i = 0; i < 4U; ++i) {
                    const std::size_t off_a = (std::size_t{h} * kQsaPrepRows + i) * kQsaPrepHeadDim;
                    const std::size_t off_b = (std::size_t{h} * kQsaPrepRows + perm_rows[i]) * kQsaPrepHeadDim;
                    if (std::memcmp(qa_vec.data() + off_a, qb_vec.data() + off_b, kQsaPrepHeadDim * sizeof(float)) !=
                        0) {
                        ++q_diffs;
                    }
                }
            }
            CHECK(q_diffs == 0);
            CHECK(host_words(k_st_a) == host_words(k_st_b));
            CHECK(host_words(v_st_a) == host_words(v_st_b));
        }
    }

    TEST_CASE("qsa_prep Metal trace replay across M_live = 1, 2, 3, 4, 5, 16, 32 and omitted live_rows_table") {
        ttnn::MeshDevice& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 128;
        constexpr std::uint32_t N = 2;
        constexpr std::uint32_t total_kv_rows = N * 2U * S;
        constexpr float eps = 1e-6f;
        const QsaPrepConfig cfg{.eps = eps};
        const RopeFixture rope = make_rope_fixture(dev, S);

        const auto q_norm_256 = make_random_bf16(kQsaPrepHeadDim, 701U, 0.25f);
        const auto k_norm_256 = make_random_bf16(kQsaPrepHeadDim, 702U, 0.25f);
        const Tensor qn_t = upload_bf16_norm(dev, q_norm_256, kQsaPrepHeadDim);
        const Tensor kn_t = upload_bf16_norm(dev, k_norm_256, kQsaPrepHeadDim);
        const Tensor kn_rep = upload_bf16_norm(dev, replicate_norm(k_norm_256, kQsaPrepKvHeads), kQsaPrepKvWidth);

        const TensorSpec q_spec(
            ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepQWidth}),
            TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram));
        const TensorSpec k_spec(
            ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepKvWidth}),
            TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram));
        const TensorSpec v_spec(
            ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepKvWidth}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), kDram));
        const TensorSpec u32_1x32(
            ttnn::Shape({1, kQsaPrepRows}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), kDram));
        const TensorSpec u32_64(
            ttnn::Shape({kQsaPrepKvRowsCount}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), kDram));
        const TensorSpec u32_1(ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), kDram));

        // 1. Single Metal trace with live_rows_table replayed across M_live = 1, 2, 3, 4, 5, 16, 32 without re-capture.
        {
            const ttnn::Shape st_shape({N, 2U, S, kQsaPrepHeadDim});
            Tensor q_t = ttnn::zeros(q_spec.logical_shape(), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            Tensor k_t = ttnn::zeros(k_spec.logical_shape(), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            Tensor v_t = ttnn::zeros(v_spec.logical_shape(), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            Tensor pos_t = upload_u32(dev, std::vector<std::uint32_t>(kQsaPrepRows, 0U), u32_1x32.logical_shape());
            Tensor kv_t =
                upload_u32(dev, std::vector<std::uint32_t>(kQsaPrepKvRowsCount, skip_row), u32_64.logical_shape());
            Tensor lr_t = upload_u32(dev, {1U}, u32_1.logical_shape());
            Tensor q_out = ttnn::zeros(
                ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev));
            auto [k_state, k_ref_words] = make_init_bfp8_state(dev, st_shape, 710U);
            auto [v_state, v_ref_words] = make_init_bfp8_state(dev, st_shape, 711U);

            // Warmup before trace capture (program cache populate).
            qsa_prep(
                q_t,
                k_t,
                v_t,
                qn_t,
                kn_t,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                kv_t,
                q_out,
                k_state,
                v_state,
                cfg,
                lr_t);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            qsa_prep(
                q_t,
                k_t,
                v_t,
                qn_t,
                kn_t,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                kv_t,
                q_out,
                k_state,
                v_state,
                cfg,
                lr_t);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

            const std::array<std::uint32_t, 7> m_seq = {1U, 2U, 3U, 4U, 5U, 16U, 32U};
            for (std::size_t step = 0; step < m_seq.size(); ++step) {
                const std::uint32_t m_live = m_seq[step];
                const std::uint32_t active_rows = (m_live >= 1U && m_live <= 16U) ? m_live : kQsaPrepRows;
                const auto q_h =
                    make_random_floats(kQsaPrepRows * kQsaPrepQWidth, 720U + static_cast<std::uint32_t>(step), 0.6f);
                const auto k_h =
                    make_random_floats(kQsaPrepRows * kQsaPrepKvWidth, 740U + static_cast<std::uint32_t>(step), 0.6f);
                const auto v_h =
                    make_random_bf16(kQsaPrepRows * kQsaPrepKvWidth, 760U + static_cast<std::uint32_t>(step), 0.6f);
                std::vector<std::uint32_t> pos_h(kQsaPrepRows, 0U);
                std::vector<std::uint32_t> kv_h(kQsaPrepKvRowsCount, skip_row);
                const std::uint32_t rows_to_write = std::min(m_live, kQsaPrepRows);
                for (std::uint32_t r = 0; r < rows_to_write; ++r) {
                    const std::uint32_t u = static_cast<std::uint32_t>((step + r) & 1U);
                    const std::uint32_t p = static_cast<std::uint32_t>((step * 17U + r * 3U) % S);
                    pos_h[r] = p;
                    for (std::uint32_t g = 0; g < kQsaPrepKvHeads; ++g) {
                        kv_h[g * kQsaPrepRows + r] = (2U * u + g) * S + p;
                    }
                }

                ttnn::copy_to_device(Tensor::from_vector(q_h, q_spec), q_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(k_h, k_spec), k_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(v_h, v_spec), v_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(pos_h, u32_1x32), pos_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(kv_h, u32_64), kv_t, ttnn::QueueId(0));
                ttnn::copy_to_device(
                    Tensor::from_vector(std::vector<std::uint32_t>{m_live}, u32_1), lr_t, ttnn::QueueId(0));
                ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);

                // Verify Q against host FP32 reference and K/V bitwise against write_tile_rows.
                const auto href = ref_qsa_prep(
                    q_h,
                    k_h,
                    v_h,
                    q_norm_256,
                    k_norm_256,
                    rope.cos_hi_host,
                    rope.sin_hi_host,
                    rope.cos_lo_host,
                    rope.sin_lo_host,
                    S,
                    pos_h,
                    kv_h,
                    words_to_bytes(k_ref_words),
                    words_to_bytes(v_ref_words),
                    total_kv_rows,
                    cfg,
                    m_live);
                CHECK(rel_l2_fp32(q_out.to_vector<float>(), href.q_fp32, kQsaPrepQHeads, active_rows) < 1e-6);

                auto [exp_k, exp_v] = unfused_kv_write_tile_rows(
                    dev,
                    k_t,
                    v_t,
                    kn_rep,
                    rope,
                    pos_h,
                    kv_t,
                    k_ref_words,
                    v_ref_words,
                    total_kv_rows,
                    eps,
                    active_rows);
                k_ref_words = std::move(exp_k);
                v_ref_words = std::move(exp_v);
                CHECK(host_words(k_state) == k_ref_words);
                CHECK(host_words(v_state) == v_ref_words);
            }
            ttnn::operations::trace::release_trace(&dev, tid);
        }

        // 2. Separate Metal trace with live_rows_table = std::nullopt.
        {
            const ttnn::Shape st_shape({1U, 2U, S, kQsaPrepHeadDim});
            constexpr std::uint32_t total1 = 2U * S;
            Tensor q_t = ttnn::zeros(q_spec.logical_shape(), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            Tensor k_t = ttnn::zeros(k_spec.logical_shape(), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            Tensor v_t = ttnn::zeros(v_spec.logical_shape(), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            Tensor pos_t = upload_u32(dev, std::vector<std::uint32_t>(kQsaPrepRows, 0U), u32_1x32.logical_shape());
            Tensor kv_t =
                upload_u32(dev, std::vector<std::uint32_t>(kQsaPrepKvRowsCount, skip_row), u32_64.logical_shape());
            Tensor q_out = ttnn::zeros(
                ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev));
            auto [k_state, k_ref_words] = make_init_bfp8_state(dev, st_shape, 780U);
            auto [v_state, v_ref_words] = make_init_bfp8_state(dev, st_shape, 781U);

            qsa_prep(
                q_t,
                k_t,
                v_t,
                qn_t,
                kn_t,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                kv_t,
                q_out,
                k_state,
                v_state,
                cfg,
                std::nullopt);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            qsa_prep(
                q_t,
                k_t,
                v_t,
                qn_t,
                kn_t,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                kv_t,
                q_out,
                k_state,
                v_state,
                cfg,
                std::nullopt);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

            for (std::uint32_t step = 0; step < 2U; ++step) {
                const auto q_h = make_random_floats(kQsaPrepRows * kQsaPrepQWidth, 790U + step, 0.5f);
                const auto k_h = make_random_floats(kQsaPrepRows * kQsaPrepKvWidth, 792U + step, 0.5f);
                const auto v_h = make_random_bf16(kQsaPrepRows * kQsaPrepKvWidth, 794U + step, 0.5f);
                std::vector<std::uint32_t> pos_h(kQsaPrepRows, 0U);
                std::vector<std::uint32_t> kv_h(kQsaPrepKvRowsCount, skip_row);
                for (std::uint32_t r = 0; r < kQsaPrepRows; ++r) {
                    const std::uint32_t p = (step * 40U + r * 2U) % S;
                    pos_h[r] = p;
                    for (std::uint32_t g = 0; g < kQsaPrepKvHeads; ++g) {
                        kv_h[g * kQsaPrepRows + r] = g * S + p;
                    }
                }
                ttnn::copy_to_device(Tensor::from_vector(q_h, q_spec), q_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(k_h, k_spec), k_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(v_h, v_spec), v_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(pos_h, u32_1x32), pos_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(kv_h, u32_64), kv_t, ttnn::QueueId(0));
                ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);

                const auto href = ref_qsa_prep(
                    q_h,
                    k_h,
                    v_h,
                    q_norm_256,
                    k_norm_256,
                    rope.cos_hi_host,
                    rope.sin_hi_host,
                    rope.cos_lo_host,
                    rope.sin_lo_host,
                    S,
                    pos_h,
                    kv_h,
                    words_to_bytes(k_ref_words),
                    words_to_bytes(v_ref_words),
                    total1,
                    cfg,
                    kQsaPrepRows);
                CHECK(rel_l2_fp32(q_out.to_vector<float>(), href.q_fp32, kQsaPrepQHeads, kQsaPrepRows) < 1e-6);

                auto [exp_k, exp_v] = unfused_kv_write_tile_rows(
                    dev, k_t, v_t, kn_rep, rope, pos_h, kv_t, k_ref_words, v_ref_words, total1, eps, kQsaPrepRows);
                k_ref_words = std::move(exp_k);
                v_ref_words = std::move(exp_v);
                CHECK(host_words(k_state) == k_ref_words);
                CHECK(host_words(v_state) == v_ref_words);
            }
            ttnn::operations::trace::release_trace(&dev, tid);
        }
    }

    TEST_CASE("qsa_prep zero dynamic allocations and single program cache hit across buffer changes and dynamic S/N") {
        ttnn::MeshDevice& dev = ttiom::test::dense::device();
        constexpr float eps = 1e-6f;
        const QsaPrepConfig cfg{.eps = eps};

        struct Bundle {
            RopeFixture rope;
            std::vector<float> q_h, k_h;
            std::vector<bfloat16> v_h, qn_h, kn_h;
            std::vector<std::uint32_t> pos_h, kv_h, k_init, v_init;
            Tensor q, k, v, qn, kn, kn_rep, pos, kv, lr, q_out, k_st, v_st;
            std::uint32_t total_kv_rows = 0;
        };

        auto make_bundle = [&](std::uint32_t seq_len,
                               std::uint32_t sessions,
                               std::uint32_t session_idx,
                               std::uint32_t pos_val,
                               std::uint32_t seed) {
            Bundle b;
            b.rope = make_rope_fixture(dev, seq_len);
            b.total_kv_rows = sessions * 2U * seq_len;
            b.q_h = make_random_floats(kQsaPrepRows * kQsaPrepQWidth, seed, 0.5f);
            b.k_h = make_random_floats(kQsaPrepRows * kQsaPrepKvWidth, seed + 1U, 0.5f);
            b.v_h = make_random_bf16(kQsaPrepRows * kQsaPrepKvWidth, seed + 2U, 0.5f);
            b.qn_h = make_random_bf16(kQsaPrepHeadDim, seed + 3U, 0.25f);
            b.kn_h = make_random_bf16(kQsaPrepHeadDim, seed + 4U, 0.25f);
            b.pos_h.assign(kQsaPrepRows, 0U);
            b.pos_h[0] = pos_val;
            b.kv_h.assign(kQsaPrepKvRowsCount, skip_row);
            for (std::uint32_t g = 0; g < kQsaPrepKvHeads; ++g) {
                b.kv_h[g * kQsaPrepRows + 0] = (2U * session_idx + g) * seq_len + pos_val;
            }
            b.q = Tensor::from_vector(
                b.q_h,
                TensorSpec(
                    ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepQWidth}),
                    TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
                &dev);
            b.k = Tensor::from_vector(
                b.k_h,
                TensorSpec(
                    ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepKvWidth}),
                    TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
                &dev);
            b.v = Tensor::from_vector(
                b.v_h,
                TensorSpec(
                    ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepKvWidth}),
                    TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), kDram)),
                &dev);
            b.qn = upload_bf16_norm(dev, b.qn_h, kQsaPrepHeadDim);
            b.kn = upload_bf16_norm(dev, b.kn_h, kQsaPrepHeadDim);
            b.kn_rep = upload_bf16_norm(dev, replicate_norm(b.kn_h, kQsaPrepKvHeads), kQsaPrepKvWidth);
            b.pos = upload_u32(dev, b.pos_h, ttnn::Shape({1, kQsaPrepRows}));
            b.kv = upload_u32(dev, b.kv_h, ttnn::Shape({kQsaPrepKvRowsCount}));
            b.lr = upload_u32(dev, {1U}, ttnn::Shape({1}));
            b.q_out = ttnn::zeros(
                ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev));
            const ttnn::Shape st_shape({sessions, 2U, seq_len, kQsaPrepHeadDim});
            std::tie(b.k_st, b.k_init) = make_init_bfp8_state(dev, st_shape, seed + 5U);
            std::tie(b.v_st, b.v_init) = make_init_bfp8_state(dev, st_shape, seed + 6U);
            return b;
        };

        // Warmup on b1 (S = 128, N = 1, total_kv_rows = 256).
        auto b1 = make_bundle(128U, 1U, 0U, 15U, 800U);
        qsa_prep(
            b1.q,
            b1.k,
            b1.v,
            b1.qn,
            b1.kn,
            b1.rope.cos_hi,
            b1.rope.sin_hi,
            b1.rope.cos_lo,
            b1.rope.sin_lo,
            b1.pos,
            b1.kv,
            b1.q_out,
            b1.k_st,
            b1.v_st,
            cfg,
            b1.lr);
        tt::tt_metal::distributed::Synchronize(&dev, std::nullopt);

        const std::size_t entries_after_first = dev.get_program_cache().num_entries();
        const auto& alloc = dev.allocator();
        const std::size_t dram_before = alloc->get_statistics(BufferType::DRAM).total_allocated_bytes;
        const std::size_t l1_before = alloc->get_statistics(BufferType::L1).total_allocated_bytes;
        for (int i = 0; i < 32; ++i) {
            qsa_prep(
                b1.q,
                b1.k,
                b1.v,
                b1.qn,
                b1.kn,
                b1.rope.cos_hi,
                b1.rope.sin_hi,
                b1.rope.cos_lo,
                b1.rope.sin_lo,
                b1.pos,
                b1.kv,
                b1.q_out,
                b1.k_st,
                b1.v_st,
                cfg,
                b1.lr);
        }
        tt::tt_metal::distributed::Synchronize(&dev, std::nullopt);
        CHECK(alloc->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_before);
        CHECK(alloc->get_statistics(BufferType::L1).total_allocated_bytes == l1_before);
        CHECK(dev.get_program_cache().num_entries() == entries_after_first);

        // Fresh bundle b2 with larger S = 256, N = 2 (total_kv_rows = 1024), exercising pos = 200 >= 128 and
        // dst_row >= 256 so override_runtime_arguments must update both seq_len and total_kv_rows on a cache hit!
        auto b2 = make_bundle(256U, 2U, 1U, 200U, 820U);
        REQUIRE(b2.pos_h[0] >= 128U);
        REQUIRE(b2.kv_h[0] >= 256U);
        qsa_prep(
            b2.q,
            b2.k,
            b2.v,
            b2.qn,
            b2.kn,
            b2.rope.cos_hi,
            b2.rope.sin_hi,
            b2.rope.cos_lo,
            b2.rope.sin_lo,
            b2.pos,
            b2.kv,
            b2.q_out,
            b2.k_st,
            b2.v_st,
            cfg,
            b2.lr);
        tt::tt_metal::distributed::Synchronize(&dev, std::nullopt);
        CHECK(dev.get_program_cache().num_entries() == entries_after_first);

        const auto href2 = ref_qsa_prep(
            b2.q_h,
            b2.k_h,
            b2.v_h,
            b2.qn_h,
            b2.kn_h,
            b2.rope.cos_hi_host,
            b2.rope.sin_hi_host,
            b2.rope.cos_lo_host,
            b2.rope.sin_lo_host,
            256U,
            b2.pos_h,
            b2.kv_h,
            words_to_bytes(b2.k_init),
            words_to_bytes(b2.v_init),
            b2.total_kv_rows,
            cfg,
            1U);
        CHECK(rel_l2_fp32(b2.q_out.to_vector<float>(), href2.q_fp32, kQsaPrepQHeads, 1U) < 1e-6);
        const auto [exp_k2, exp_v2] = unfused_kv_write_tile_rows(
            dev, b2.k, b2.v, b2.kn_rep, b2.rope, b2.pos_h, b2.kv, b2.k_init, b2.v_init, b2.total_kv_rows, eps, 1U);
        CHECK(host_words(b2.k_st) == exp_k2);
        CHECK(host_words(b2.v_st) == exp_v2);
    }

    TEST_CASE(
        "qsa_prep device validation throws std::invalid_argument on invalid tensors, host tensors, and aliasing") {
        ttnn::MeshDevice& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 128;
        const RopeFixture rope = make_rope_fixture(dev, S);

        const Tensor q = ttnn::zeros(ttnn::Shape({1, 1, 32, 4096}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor k = ttnn::zeros(ttnn::Shape({1, 1, 32, 512}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor v = ttnn::zeros(ttnn::Shape({1, 1, 32, 512}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor qn = ttnn::zeros(ttnn::Shape({1, 256}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor kn = ttnn::zeros(ttnn::Shape({1, 256}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor pos = ttnn::zeros(ttnn::Shape({1, 32}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor kv_rows = ttnn::zeros(ttnn::Shape({64}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor q_out = ttnn::zeros(ttnn::Shape({1, 16, 32, 256}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        const Tensor k_st = ttnn::zeros(ttnn::Shape({1, 2, S, 256}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev));
        const Tensor v_st = ttnn::zeros(ttnn::Shape({1, 2, S, 256}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev));

        // Bad dtypes & layouts.
        const Tensor bf16_q =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 4096}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_prep(
                    bf16_q,
                    k,
                    v,
                    qn,
                    kn,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    kv_rows,
                    q_out,
                    k_st,
                    v_st);
            },
            "q");
        const Tensor fp32_v = ttnn::zeros(ttnn::Shape({1, 1, 32, 512}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_prep(
                    q,
                    k,
                    fp32_v,
                    qn,
                    kn,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    kv_rows,
                    q_out,
                    k_st,
                    v_st);
            },
            "v");
        const Tensor rm_k =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 512}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_prep(
                    q,
                    rm_k,
                    v,
                    qn,
                    kn,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    kv_rows,
                    q_out,
                    k_st,
                    v_st);
            },
            "k");

        // Non-BFLOAT8_B state (BF16 and FP32).
        const Tensor bf16_st =
            ttnn::zeros(ttnn::Shape({1, 2, S, 256}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_prep(
                    q,
                    k,
                    v,
                    qn,
                    kn,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    kv_rows,
                    q_out,
                    bf16_st,
                    v_st);
            },
            "k_state");
        const Tensor fp32_st = ttnn::zeros(ttnn::Shape({1, 2, S, 256}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_prep(
                    q,
                    k,
                    v,
                    qn,
                    kn,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    kv_rows,
                    q_out,
                    k_st,
                    fp32_st);
            },
            "v_state");

        // Aliased q / q_out via page_view sharing the same DRAM address, and aliased k_state / v_state.
        const Tensor q_alias = ttiom::dense::page_view(q, ttnn::Shape({1, 16, 32, 256}));
        expect_invalid(
            [&] {
                qsa_prep(
                    q,
                    k,
                    v,
                    qn,
                    kn,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    kv_rows,
                    q_alias,
                    k_st,
                    v_st);
            },
            "q_out");
        expect_invalid(
            [&] {
                qsa_prep(
                    q,
                    k,
                    v,
                    qn,
                    kn,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    kv_rows,
                    q_out,
                    k_st,
                    k_st);
            },
            "k_state");

        // Bad kv_rows, live_rows_table, eps.
        const Tensor bad_kv_rows = ttnn::zeros(ttnn::Shape({32}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_prep(
                    q,
                    k,
                    v,
                    qn,
                    kn,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    bad_kv_rows,
                    q_out,
                    k_st,
                    v_st);
            },
            "kv_rows");
        const Tensor bad_lr = ttnn::zeros(ttnn::Shape({2}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_prep(
                    q,
                    k,
                    v,
                    qn,
                    kn,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    kv_rows,
                    q_out,
                    k_st,
                    v_st,
                    {},
                    bad_lr);
            },
            "live_rows_table");
        expect_invalid(
            [&] {
                qsa_prep(
                    q,
                    k,
                    v,
                    qn,
                    kn,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    kv_rows,
                    q_out,
                    k_st,
                    v_st,
                    QsaPrepConfig{.eps = 0.0f});
            },
            "eps");

        // Host tensors must throw std::invalid_argument (not TT_FATAL).
        const Tensor host_q = Tensor::from_vector(
            std::vector<float>(std::size_t{32} * 4096, 0.0f),
            TensorSpec(
                ttnn::Shape({1, 1, 32, 4096}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)));
        expect_invalid(
            [&] {
                qsa_prep(
                    host_q,
                    k,
                    v,
                    qn,
                    kn,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    kv_rows,
                    q_out,
                    k_st,
                    v_st);
            },
            "q");
        const Tensor host_pos = Tensor::from_vector(
            std::vector<std::uint32_t>(32, 0U),
            TensorSpec(ttnn::Shape({1, 32}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), kDram)));
        expect_invalid(
            [&] {
                qsa_prep(
                    q,
                    k,
                    v,
                    qn,
                    kn,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    host_pos,
                    kv_rows,
                    q_out,
                    k_st,
                    v_st);
            },
            "positions");
        const Tensor host_lr = Tensor::from_vector(
            std::vector<std::uint32_t>{1U},
            TensorSpec(ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), kDram)));
        expect_invalid(
            [&] {
                qsa_prep(
                    q,
                    k,
                    v,
                    qn,
                    kn,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    kv_rows,
                    q_out,
                    k_st,
                    v_st,
                    {},
                    host_lr);
            },
            "live_rows_table");
    }

    TEST_CASE(
        "qsa_prep merged 25-core mode matches standalone qsa_prep + qsa_index_prep bitwise across phases and trace") {
        ttnn::MeshDevice& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 128;
        constexpr std::uint32_t N = 2;
        constexpr std::uint32_t total_kv_rows = 2U * N * S;
        constexpr std::uint32_t tail_rows_total = 3U * N;
        constexpr std::uint32_t pooled_rows_total = N * (S / 4U) + 32U;
        constexpr float eps = 1e-6f;
        const RopeFixture rope = make_rope_fixture(dev, S);

        const auto q_host = make_random_floats(kQsaPrepRows * kQsaPrepQWidth, 701U, 0.7f);
        const auto k_host = make_random_floats(kQsaPrepRows * kQsaPrepKvWidth, 702U, 0.7f);
        const auto v_host = make_random_bf16(kQsaPrepRows * kQsaPrepKvWidth, 703U, 0.5f);
        const auto qn_host = make_random_bf16(kQsaPrepHeadDim, 704U, 0.3f);
        const auto kn_host = make_random_bf16(kQsaPrepHeadDim, 705U, 0.3f);

        const auto ix_qk_host = make_random_floats(kQsaPrepRows * 640U, 706U, 0.6f);
        const auto ix_qn_host = make_random_bf16(128U, 707U, 0.3f);
        const auto ix_kn_host = make_random_bf16(128U, 708U, 0.3f);

        const Tensor q = Tensor::from_vector(
            q_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepQWidth}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
            &dev);
        const Tensor k = Tensor::from_vector(
            k_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepKvWidth}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
            &dev);
        const Tensor v = Tensor::from_vector(
            v_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaPrepRows, kQsaPrepKvWidth}),
                TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), kDram)),
            &dev);
        const Tensor qn = upload_bf16_norm(dev, qn_host, kQsaPrepHeadDim);
        const Tensor kn = upload_bf16_norm(dev, kn_host, kQsaPrepHeadDim);

        const Tensor ix_qk = Tensor::from_vector(
            ix_qk_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaPrepRows, 640U}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
            &dev);
        const Tensor ix_qn = upload_bf16_norm(dev, ix_qn_host, 128U);
        const Tensor ix_kn = upload_bf16_norm(dev, ix_kn_host, 128U);

        // Initial state buffers (deterministic non-zero patterns: 1 BFP8_b tile = 1088 B = 272 u32 words).
        const ttnn::Shape kv_shape({N, 2, S, kQsaPrepHeadDim});
        const ttnn::Shape pooled_shape({1, 1, pooled_rows_total, 128U});
        const std::vector<std::uint32_t> k_init_words(
            static_cast<std::size_t>(total_kv_rows / 32U) * (kQsaPrepHeadDim / 32U) * 272U, 0x33A51234U);
        const std::vector<std::uint32_t> v_init_words(
            static_cast<std::size_t>(total_kv_rows / 32U) * (kQsaPrepHeadDim / 32U) * 272U, 0x55C39876U);
        const std::vector<std::uint32_t> pooled_init_words(
            static_cast<std::size_t>(pooled_rows_total / 32U) * (128U / 32U) * 272U, 0x77E14567U);
        const auto tail_init_host = make_random_floats(tail_rows_total * 128U, 709U, 0.4f);

        auto build_tables = [&](std::uint32_t phase, std::uint32_t m_live) {
            std::vector<std::uint32_t> pos(kQsaPrepRows, 0U);
            std::vector<std::uint32_t> pool_pos(kQsaPrepRows, 0U);
            std::vector<std::uint32_t> kv_rows(kQsaPrepKvRowsCount, total_kv_rows);
            std::vector<std::uint32_t> pool_src(kQsaPrepRows * 4U, 0U);
            std::vector<std::uint32_t> pooled_rows(kQsaPrepRows, pooled_rows_total);
            std::vector<std::uint32_t> tail_rows(kQsaPrepRows, tail_rows_total);

            const std::uint32_t active = (m_live >= 1U && m_live <= 16U) ? m_live : kQsaPrepRows;
            for (std::uint32_t r = 0; r < active; ++r) {
                const std::uint32_t u = r % N;
                const std::uint32_t p = (4U * (2U + r) + phase) % S;
                pos[r] = p;
                kv_rows[r] = (2U * u + 0U) * S + p;
                kv_rows[kQsaPrepRows + r] = (2U * u + 1U) * S + p;
                if ((p & 3U) == 3U) {
                    const std::uint32_t b = p / 4U;
                    pool_pos[r] = 4U * b;
                    pooled_rows[r] = u * (S / 4U) + b;
                    pool_src[4U * r + 0U] = 3U * u + 0U;
                    pool_src[4U * r + 1U] = 3U * u + 1U;
                    pool_src[4U * r + 2U] = 3U * u + 2U;
                    pool_src[4U * r + 3U] = tail_rows_total + r;
                } else {
                    tail_rows[r] = 3U * u + (p & 3U);
                }
            }
            return std::tuple{pos, pool_pos, kv_rows, pool_src, pooled_rows, tail_rows};
        };

        auto check_case = [&](std::uint32_t phase, std::uint32_t m_live, bool round_mean_bf16) {
            const auto [pos_h, pool_pos_h, kv_rows_h, pool_src_h, pooled_rows_h, tail_rows_h] =
                build_tables(phase, m_live);
            const Tensor pos = upload_u32(dev, pos_h, ttnn::Shape({1, kQsaPrepRows}));
            const Tensor pool_pos = upload_u32(dev, pool_pos_h, ttnn::Shape({1, kQsaPrepRows}));
            const Tensor kv_rows = upload_u32(dev, kv_rows_h, ttnn::Shape({kQsaPrepKvRowsCount}));
            const Tensor pool_src = upload_u32(dev, pool_src_h, ttnn::Shape({kQsaPrepRows, 4U}));
            const Tensor pooled_rows = upload_u32(dev, pooled_rows_h, ttnn::Shape({kQsaPrepRows}));
            const Tensor tail_rows = upload_u32(dev, tail_rows_h, ttnn::Shape({kQsaPrepRows}));
            const std::optional<Tensor> lr =
                (m_live > 0U) ? std::optional<Tensor>(upload_u32(dev, {m_live}, ttnn::Shape({1}))) : std::nullopt;

            const auto q_out_spec = TensorSpec(
                ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram));
            const auto ix_q_spec = TensorSpec(
                ttnn::Shape({1, 4, kQsaPrepRows, 128U}),
                TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), kDram));
            const auto tail_spec = TensorSpec(
                ttnn::Shape({1, 1, tail_rows_total, 128U}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), kDram));

            // Standalone reference outputs.
            const Tensor q_out_ref =
                ttnn::zeros(q_out_spec.logical_shape(), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            const Tensor k_st_ref = make_bfp8_state(dev, kv_shape, k_init_words);
            const Tensor v_st_ref = make_bfp8_state(dev, kv_shape, v_init_words);
            const Tensor ix_q_ref =
                ttnn::zeros(ix_q_spec.logical_shape(), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            const Tensor tail_ref = Tensor::from_vector(tail_init_host, tail_spec, &dev);
            const Tensor pooled_ref = make_bfp8_state(dev, pooled_shape, pooled_init_words);

            qsa_prep(
                q,
                k,
                v,
                qn,
                kn,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos,
                kv_rows,
                q_out_ref,
                k_st_ref,
                v_st_ref,
                QsaPrepConfig{.eps = eps},
                lr);
            qsa_index_prep(
                ix_qk,
                ix_qn,
                ix_kn,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos,
                pool_pos,
                pool_src,
                pooled_rows,
                tail_rows,
                ix_q_ref,
                tail_ref,
                pooled_ref,
                QsaIndexPrepConfig{.eps = eps, .round_mean_bf16 = round_mean_bf16},
                lr);

            // Merged 25-core outputs.
            const Tensor q_out_m =
                ttnn::zeros(q_out_spec.logical_shape(), DataType::FLOAT32, Layout::TILE, std::ref(dev));
            const Tensor k_st_m = make_bfp8_state(dev, kv_shape, k_init_words);
            const Tensor v_st_m = make_bfp8_state(dev, kv_shape, v_init_words);
            const Tensor ix_q_m =
                ttnn::zeros(ix_q_spec.logical_shape(), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
            const Tensor tail_m = Tensor::from_vector(tail_init_host, tail_spec, &dev);
            const Tensor pooled_m = make_bfp8_state(dev, pooled_shape, pooled_init_words);

            QsaPrepIndexArgs ix_args{
                .ix_qk = ix_qk,
                .ix_q_norm = ix_qn,
                .ix_k_norm = ix_kn,
                .pool_positions = pool_pos,
                .pool_sources = pool_src,
                .pooled_rows = pooled_rows,
                .tail_rows = tail_rows,
                .ix_q16_out = ix_q_m,
                .tail_state = tail_m,
                .pooled_state = pooled_m,
                .round_mean_bf16 = round_mean_bf16,
            };
            qsa_prep(
                q,
                k,
                v,
                qn,
                kn,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos,
                kv_rows,
                q_out_m,
                k_st_m,
                v_st_m,
                QsaPrepConfig{.eps = eps},
                lr,
                ix_args);

            const std::uint32_t active_rows = (m_live >= 1U && m_live <= 16U) ? m_live : kQsaPrepRows;
            auto eq_f32_head_rows = [&](const Tensor& a, const Tensor& b, std::uint32_t heads, std::uint32_t dim) {
                const auto va = a.to_vector<float>();
                const auto vb = b.to_vector<float>();
                if (va.size() != vb.size()) {
                    return false;
                }
                for (std::uint32_t h = 0; h < heads; ++h) {
                    const std::size_t off = std::size_t{h} * kQsaPrepRows * dim;
                    if (std::memcmp(va.data() + off, vb.data() + off, std::size_t{active_rows} * dim * sizeof(float)) !=
                        0) {
                        return false;
                    }
                }
                return true;
            };
            auto eq_bf16_head_rows = [&](const Tensor& a, const Tensor& b, std::uint32_t heads, std::uint32_t dim) {
                const auto va = a.to_vector<bfloat16>();
                const auto vb = b.to_vector<bfloat16>();
                if (va.size() != vb.size()) {
                    return false;
                }
                for (std::uint32_t h = 0; h < heads; ++h) {
                    const std::size_t off = std::size_t{h} * kQsaPrepRows * dim;
                    if (std::memcmp(
                            va.data() + off, vb.data() + off, std::size_t{active_rows} * dim * sizeof(bfloat16)) != 0) {
                        return false;
                    }
                }
                return true;
            };
            auto eq_f32_all = [](const Tensor& a, const Tensor& b) {
                const auto va = a.to_vector<float>();
                const auto vb = b.to_vector<float>();
                return va.size() == vb.size() && std::memcmp(va.data(), vb.data(), va.size() * sizeof(float)) == 0;
            };

            CAPTURE(phase);
            CAPTURE(m_live);
            CAPTURE(round_mean_bf16);
            CHECK(eq_f32_head_rows(q_out_m, q_out_ref, kQsaPrepQHeads, kQsaPrepHeadDim));
            CHECK(host_words(k_st_m) == host_words(k_st_ref));
            CHECK(host_words(v_st_m) == host_words(v_st_ref));
            CHECK(eq_bf16_head_rows(ix_q_m, ix_q_ref, 4U, 128U));
            CHECK(eq_f32_all(tail_m, tail_ref));
            CHECK(host_words(pooled_m) == host_words(pooled_ref));
        };

        // Check all 4 pool phases, M_live = 1, 4, and omitted (0 -> 32 rows), plus round_mean_bf16 = true.
        for (std::uint32_t phase = 0; phase < 4U; ++phase) {
            check_case(phase, 1U, false);
        }
        check_case(3U, 4U, false);
        check_case(3U, 4U, true);
        check_case(3U, 0U, false);

        // Trace replay + zero dynamic allocation check.
        const auto [pos_h0, pool_pos_h0, kv_rows_h0, pool_src_h0, pooled_rows_h0, tail_rows_h0] = build_tables(3U, 1U);
        const Tensor pos = upload_u32(dev, pos_h0, ttnn::Shape({1, kQsaPrepRows}));
        const Tensor pool_pos = upload_u32(dev, pool_pos_h0, ttnn::Shape({1, kQsaPrepRows}));
        const Tensor kv_rows = upload_u32(dev, kv_rows_h0, ttnn::Shape({kQsaPrepKvRowsCount}));
        const Tensor pool_src = upload_u32(dev, pool_src_h0, ttnn::Shape({kQsaPrepRows, 4U}));
        const Tensor pooled_rows = upload_u32(dev, pooled_rows_h0, ttnn::Shape({kQsaPrepRows}));
        const Tensor tail_rows = upload_u32(dev, tail_rows_h0, ttnn::Shape({kQsaPrepRows}));
        const Tensor lr = upload_u32(dev, {1U}, ttnn::Shape({1}));

        const Tensor q_out_tr = ttnn::zeros(
            ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}),
            DataType::FLOAT32,
            Layout::TILE,
            std::ref(dev));
        const Tensor k_st_tr = make_bfp8_state(dev, kv_shape, k_init_words);
        const Tensor v_st_tr = make_bfp8_state(dev, kv_shape, v_init_words);
        const Tensor ix_q_tr =
            ttnn::zeros(ttnn::Shape({1, 4, kQsaPrepRows, 128U}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor tail_tr = Tensor::from_vector(
            tail_init_host,
            TensorSpec(
                ttnn::Shape({1, 1, tail_rows_total, 128U}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), kDram)),
            &dev);
        const Tensor pooled_tr = make_bfp8_state(dev, pooled_shape, pooled_init_words);

        QsaPrepIndexArgs tr_ix{
            .ix_qk = ix_qk,
            .ix_q_norm = ix_qn,
            .ix_k_norm = ix_kn,
            .pool_positions = pool_pos,
            .pool_sources = pool_src,
            .pooled_rows = pooled_rows,
            .tail_rows = tail_rows,
            .ix_q16_out = ix_q_tr,
            .tail_state = tail_tr,
            .pooled_state = pooled_tr,
            .round_mean_bf16 = false,
        };
        // Warmup program cache before trace capture.
        qsa_prep(
            q,
            k,
            v,
            qn,
            kn,
            rope.cos_hi,
            rope.sin_hi,
            rope.cos_lo,
            rope.sin_lo,
            pos,
            kv_rows,
            q_out_tr,
            k_st_tr,
            v_st_tr,
            QsaPrepConfig{.eps = eps},
            lr,
            tr_ix);
        tt::tt_metal::distributed::Finish(dev.mesh_command_queue());

        const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        qsa_prep(
            q,
            k,
            v,
            qn,
            kn,
            rope.cos_hi,
            rope.sin_hi,
            rope.cos_lo,
            rope.sin_lo,
            pos,
            kv_rows,
            q_out_tr,
            k_st_tr,
            v_st_tr,
            QsaPrepConfig{.eps = eps},
            lr,
            tr_ix);
        ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

        ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);
        ttnn::operations::trace::release_trace(&dev, tid);

        // Verify traced output matches standalone reference.
        const Tensor q_out_ref = ttnn::zeros(
            ttnn::Shape({1, kQsaPrepQHeads, kQsaPrepRows, kQsaPrepHeadDim}),
            DataType::FLOAT32,
            Layout::TILE,
            std::ref(dev));
        const Tensor k_st_ref = make_bfp8_state(dev, kv_shape, k_init_words);
        const Tensor v_st_ref = make_bfp8_state(dev, kv_shape, v_init_words);
        const Tensor ix_q_ref =
            ttnn::zeros(ttnn::Shape({1, 4, kQsaPrepRows, 128U}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor tail_ref = Tensor::from_vector(
            tail_init_host,
            TensorSpec(
                ttnn::Shape({1, 1, tail_rows_total, 128U}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), kDram)),
            &dev);
        const Tensor pooled_ref = make_bfp8_state(dev, pooled_shape, pooled_init_words);

        qsa_prep(
            q,
            k,
            v,
            qn,
            kn,
            rope.cos_hi,
            rope.sin_hi,
            rope.cos_lo,
            rope.sin_lo,
            pos,
            kv_rows,
            q_out_ref,
            k_st_ref,
            v_st_ref,
            QsaPrepConfig{.eps = eps},
            lr);
        qsa_index_prep(
            ix_qk,
            ix_qn,
            ix_kn,
            rope.cos_hi,
            rope.sin_hi,
            rope.cos_lo,
            rope.sin_lo,
            pos,
            pool_pos,
            pool_src,
            pooled_rows,
            tail_rows,
            ix_q_ref,
            tail_ref,
            pooled_ref,
            QsaIndexPrepConfig{.eps = eps, .round_mean_bf16 = false},
            lr);

        auto eq_f32_head_row0 = [](const Tensor& a, const Tensor& b, std::uint32_t heads, std::uint32_t dim) {
            const auto va = a.to_vector<float>();
            const auto vb = b.to_vector<float>();
            if (va.size() != vb.size()) {
                return false;
            }
            for (std::uint32_t h = 0; h < heads; ++h) {
                const std::size_t off = std::size_t{h} * kQsaPrepRows * dim;
                if (std::memcmp(va.data() + off, vb.data() + off, dim * sizeof(float)) != 0) {
                    return false;
                }
            }
            return true;
        };
        auto eq_bf16_head_row0 = [](const Tensor& a, const Tensor& b, std::uint32_t heads, std::uint32_t dim) {
            const auto va = a.to_vector<bfloat16>();
            const auto vb = b.to_vector<bfloat16>();
            if (va.size() != vb.size()) {
                return false;
            }
            for (std::uint32_t h = 0; h < heads; ++h) {
                const std::size_t off = std::size_t{h} * kQsaPrepRows * dim;
                if (std::memcmp(va.data() + off, vb.data() + off, dim * sizeof(bfloat16)) != 0) {
                    return false;
                }
            }
            return true;
        };
        auto eq_f32_all = [](const Tensor& a, const Tensor& b) {
            const auto va = a.to_vector<float>();
            const auto vb = b.to_vector<float>();
            return va.size() == vb.size() && std::memcmp(va.data(), vb.data(), va.size() * sizeof(float)) == 0;
        };
        CHECK(eq_f32_head_row0(q_out_tr, q_out_ref, kQsaPrepQHeads, kQsaPrepHeadDim));
        CHECK(host_words(k_st_tr) == host_words(k_st_ref));
        CHECK(host_words(v_st_tr) == host_words(v_st_ref));
        CHECK(eq_bf16_head_row0(ix_q_tr, ix_q_ref, 4U, 128U));
        CHECK(eq_f32_all(tail_tr, tail_ref));
        CHECK(host_words(pooled_tr) == host_words(pooled_ref));
    }
}
