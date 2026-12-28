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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/bfloat8.hpp>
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
#include "ops/qsa_index_prep/plan.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/qsa_index_prep.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_write.hpp"

using namespace ttiom::ops;
using tt::tt_metal::BufferType;
using tt::tt_metal::Layout;
using tt::tt_metal::TensorMemoryLayout;
using ttiom::ops::detail::kQsaIndexPrepHeadDim;
using ttiom::ops::detail::kQsaIndexPrepHeads;
using ttiom::ops::detail::kQsaIndexPrepQKWidth;
using ttiom::ops::detail::kQsaIndexPrepQWidth;
using ttiom::ops::detail::kQsaIndexPrepRatio;
using ttiom::ops::detail::kQsaIndexPrepRopeDim;
using ttiom::ops::detail::kQsaIndexPrepRows;
using ttiom::ops::detail::QsaIndexPrepInputMeta;
using ttiom::ops::detail::QsaIndexPrepPlan;
using ttiom::ops::detail::QsaTensorMeta;
using ttiom::ops::detail::validate_qsa_index_prep;
using ttnn::DataType;

namespace {

constexpr std::uintptr_t kFakeDev = 0x1000U;

QsaTensorMeta make_meta(
    std::vector<std::uint32_t> shape,
    DataType dt,
    Layout layout,
    BufferType bt,
    std::uintptr_t buf_id,
    TensorMemoryLayout ml = TensorMemoryLayout::INTERLEAVED,
    std::uintptr_t dev_id = kFakeDev) {
    return QsaTensorMeta{
        .shape = std::move(shape),
        .dtype = dt,
        .layout = layout,
        .buffer_type = bt,
        .memory_layout = ml,
        .device_id = dev_id,
        .buffer_id = buf_id,
    };
}

QsaIndexPrepInputMeta make_valid_meta(
    std::uint32_t q_norm_w = 512,
    bool pool_sources_2d = true,
    bool with_live_rows = true,
    std::uint32_t seq_len = 256,
    std::uint32_t tail_rows = 8,
    std::uint32_t pooled_rows = 96) {
    std::uintptr_t id = 1;
    QsaIndexPrepInputMeta m;
    m.ix_qk = make_meta({1, 1, 32, 640}, DataType::FLOAT32, Layout::TILE, BufferType::DRAM, id++);
    m.ix_q_norm = make_meta({1, q_norm_w}, DataType::BFLOAT16, Layout::TILE, BufferType::DRAM, id++);
    m.ix_k_norm = make_meta({1, 128}, DataType::BFLOAT16, Layout::TILE, BufferType::DRAM, id++);
    m.cos_hi = make_meta({seq_len, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.sin_hi = make_meta({seq_len, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.cos_lo = make_meta({seq_len, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.sin_lo = make_meta({seq_len, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.positions = make_meta({1, 32}, DataType::UINT32, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.pool_positions = make_meta({1, 32}, DataType::UINT32, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.pool_sources = make_meta(
        pool_sources_2d ? std::vector<std::uint32_t>{32, 4} : std::vector<std::uint32_t>{128},
        DataType::UINT32,
        Layout::ROW_MAJOR,
        BufferType::DRAM,
        id++);
    m.pooled_rows = make_meta({32}, DataType::UINT32, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.tail_rows = make_meta({32}, DataType::UINT32, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.ix_q16_out = make_meta({1, 4, 32, 128}, DataType::BFLOAT16, Layout::TILE, BufferType::DRAM, id++);
    m.tail_state = make_meta({1, 1, tail_rows, 128}, DataType::FLOAT32, Layout::ROW_MAJOR, BufferType::DRAM, id++);
    m.pooled_state = make_meta({1, 1, pooled_rows, 128}, DataType::BFLOAT8_B, Layout::TILE, BufferType::DRAM, id++);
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

// Independent FP64 host reference for qsa_index_prep.
struct HostRefResult {
    std::vector<double> ix_q_fp64;              // [4, 32, 128]
    std::vector<bfloat16> ix_q_bf16;            // [4, 32, 128]
    std::vector<float> tail_state_after;        // [tail_num_rows, 128]
    std::vector<double> pooled_written_fp64;    // [pooled_num_rows, 128] (only written rows valid)
    std::vector<bfloat16> pooled_written_bf16;  // [pooled_num_rows, 128] (only written rows valid)
    std::vector<bool> pooled_row_written;       // [pooled_num_rows]
    std::vector<bool> tail_row_written;         // [tail_num_rows]
};

HostRefResult ref_qsa_index_prep(
    const std::vector<float>& ix_qk,         // [32, 640]
    const std::vector<bfloat16>& ix_q_norm,  // [128] or [512]
    const std::vector<bfloat16>& ix_k_norm,  // [128]
    const std::vector<bfloat16>& cos_hi,     // [S, 64]
    const std::vector<bfloat16>& sin_hi,     // [S, 64]
    const std::vector<bfloat16>& cos_lo,     // [S, 64]
    const std::vector<bfloat16>& sin_lo,     // [S, 64]
    std::uint32_t seq_len,
    const std::vector<std::uint32_t>& positions,       // [32]
    const std::vector<std::uint32_t>& pool_positions,  // [32]
    const std::vector<std::uint32_t>& pool_sources,    // [32 * 4]
    const std::vector<std::uint32_t>& pooled_rows,     // [32]
    const std::vector<std::uint32_t>& tail_rows,       // [32]
    const std::vector<float>& tail_state_before,       // [tail_num_rows, 128]
    std::uint32_t pooled_num_rows,
    const QsaIndexPrepConfig& cfg,
    std::uint32_t m_live) {
    const std::uint32_t active_rows = (m_live >= 1U && m_live <= 16U) ? m_live : kQsaIndexPrepRows;
    const std::uint32_t tail_num_rows = static_cast<std::uint32_t>(tail_state_before.size() / kQsaIndexPrepHeadDim);
    const bool q_norm_per_head = (ix_q_norm.size() == kQsaIndexPrepQWidth);

    HostRefResult out;
    out.ix_q_fp64.assign(std::size_t{kQsaIndexPrepHeads} * kQsaIndexPrepRows * kQsaIndexPrepHeadDim, 0.0);
    out.ix_q_bf16.assign(out.ix_q_fp64.size(), bfloat16(0.0f));
    out.tail_state_after = tail_state_before;
    out.pooled_written_fp64.assign(std::size_t{pooled_num_rows} * kQsaIndexPrepHeadDim, 0.0);
    out.pooled_written_bf16.assign(out.pooled_written_fp64.size(), bfloat16(0.0f));
    out.pooled_row_written.assign(pooled_num_rows, false);
    out.tail_row_written.assign(tail_num_rows, false);

    auto apply_norm_and_rope =
        [&](const std::array<double, kQsaIndexPrepHeadDim>& x, const bfloat16* w_row, std::uint32_t pos) {
            double sq = 0.0;
            for (std::uint32_t d = 0; d < kQsaIndexPrepHeadDim; ++d) {
                sq += x[d] * x[d];
            }
            const double inv_rms =
                1.0 / std::sqrt(sq / static_cast<double>(kQsaIndexPrepHeadDim) + static_cast<double>(cfg.eps));
            std::array<double, kQsaIndexPrepHeadDim> y{};
            for (std::uint32_t d = 0; d < kQsaIndexPrepHeadDim; ++d) {
                y[d] = x[d] * inv_rms * (1.0 + static_cast<double>(static_cast<float>(w_row[d])));
            }
            const std::uint32_t p = pos < seq_len ? pos : 0U;
            const std::size_t rbase = std::size_t{p} * kQsaIndexPrepRopeDim;
            for (std::uint32_t k = 0; k < kQsaIndexPrepRopeDim; k += 2) {
                const double c0 = static_cast<double>(static_cast<float>(cos_hi[rbase + k])) +
                                  static_cast<double>(static_cast<float>(cos_lo[rbase + k]));
                const double c1 = static_cast<double>(static_cast<float>(cos_hi[rbase + k + 1])) +
                                  static_cast<double>(static_cast<float>(cos_lo[rbase + k + 1]));
                const double s0 = static_cast<double>(static_cast<float>(sin_hi[rbase + k])) +
                                  static_cast<double>(static_cast<float>(sin_lo[rbase + k]));
                const double s1 = static_cast<double>(static_cast<float>(sin_hi[rbase + k + 1])) +
                                  static_cast<double>(static_cast<float>(sin_lo[rbase + k + 1]));
                const double ye = y[64 + k];
                const double yo = y[64 + k + 1];
                y[64 + k] = ye * c0 + (-yo) * s0;
                y[64 + k + 1] = yo * c1 + ye * s1;
            }
            return y;
        };

    // 1. Index Q heads for r < active_rows.
    for (std::uint32_t r = 0; r < active_rows; ++r) {
        for (std::uint32_t h = 0; h < kQsaIndexPrepHeads; ++h) {
            std::array<double, kQsaIndexPrepHeadDim> x{};
            for (std::uint32_t d = 0; d < kQsaIndexPrepHeadDim; ++d) {
                x[d] = static_cast<double>(ix_qk[std::size_t{r} * kQsaIndexPrepQKWidth + h * kQsaIndexPrepHeadDim + d]);
            }
            const bfloat16* w_ptr = ix_q_norm.data() + (q_norm_per_head ? h * kQsaIndexPrepHeadDim : 0U);
            const auto y = apply_norm_and_rope(x, w_ptr, positions[r]);
            const std::size_t dst_off = (std::size_t{h} * kQsaIndexPrepRows + r) * kQsaIndexPrepHeadDim;
            for (std::uint32_t d = 0; d < kQsaIndexPrepHeadDim; ++d) {
                out.ix_q_fp64[dst_off + d] = y[d];
                out.ix_q_bf16[dst_off + d] = bfloat16(static_cast<float>(y[d]));
            }
        }
    }

    // 2. Predicated pooling strictly from pre-step tail_state and current-step raw_k.
    for (std::uint32_t r = 0; r < active_rows; ++r) {
        const std::uint32_t dst_row = pooled_rows[r];
        if (dst_row >= pooled_num_rows) {
            continue;
        }
        std::array<double, kQsaIndexPrepHeadDim> mean{};
        for (std::uint32_t j = 0; j < kQsaIndexPrepRatio; ++j) {
            const std::uint32_t src = pool_sources[std::size_t{r} * kQsaIndexPrepRatio + j];
            if (src < kQsaIndexPrepRows) {
                const std::size_t off = std::size_t{src} * kQsaIndexPrepQKWidth + kQsaIndexPrepQWidth;
                for (std::uint32_t d = 0; d < kQsaIndexPrepHeadDim; ++d) {
                    mean[d] += static_cast<double>(ix_qk[off + d]);
                }
            } else if (src - kQsaIndexPrepRows < tail_num_rows) {
                const std::size_t off = std::size_t{src - kQsaIndexPrepRows} * kQsaIndexPrepHeadDim;
                for (std::uint32_t d = 0; d < kQsaIndexPrepHeadDim; ++d) {
                    mean[d] += static_cast<double>(tail_state_before[off + d]);
                }
            }
        }
        for (std::uint32_t d = 0; d < kQsaIndexPrepHeadDim; ++d) {
            mean[d] *= 0.25;
            if (cfg.round_mean_bf16) {
                mean[d] = static_cast<double>(static_cast<float>(bfloat16(static_cast<float>(mean[d]))));
            }
        }
        const auto y = apply_norm_and_rope(mean, ix_k_norm.data(), pool_positions[r]);
        const std::size_t dst_off = std::size_t{dst_row} * kQsaIndexPrepHeadDim;
        for (std::uint32_t d = 0; d < kQsaIndexPrepHeadDim; ++d) {
            out.pooled_written_fp64[dst_off + d] = y[d];
            out.pooled_written_bf16[dst_off + d] = bfloat16(static_cast<float>(y[d]));
        }
        out.pooled_row_written[dst_row] = true;
    }

    // 3. Raw-key ring write after pooling reads.
    for (std::uint32_t r = 0; r < active_rows; ++r) {
        const std::uint32_t dst_row = tail_rows[r];
        if (dst_row >= tail_num_rows) {
            continue;
        }
        const std::size_t src_off = std::size_t{r} * kQsaIndexPrepQKWidth + kQsaIndexPrepQWidth;
        const std::size_t dst_off = std::size_t{dst_row} * kQsaIndexPrepHeadDim;
        std::copy_n(
            ix_qk.begin() + static_cast<std::ptrdiff_t>(src_off),
            kQsaIndexPrepHeadDim,
            out.tail_state_after.begin() + static_cast<std::ptrdiff_t>(dst_off));
        out.tail_row_written[dst_row] = true;
    }

    return out;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("plan: valid contracts across norm widths, pool_sources shapes, L1/DRAM tables, and live_rows") {
        // Default 512-wide ix_q_norm, 2D [32, 4] pool_sources, with live_rows.
        {
            const auto m = make_valid_meta(512, true, true, 256, 8, 96);
            const QsaIndexPrepPlan p = validate_qsa_index_prep(m);
            CHECK(p.q_norm_width == 512U);
            CHECK(p.pool_sources_2d);
            CHECK(p.has_live_rows);
            CHECK(p.seq_len == 256U);
            CHECK(p.tail_num_rows == 8U);
            CHECK(p.pooled_num_rows == 96U);
            CHECK(p.q_cores[0] == tt::tt_metal::CoreCoord{0, 0});
            CHECK(p.q_cores[3] == tt::tt_metal::CoreCoord{3, 0});
            CHECK(p.k_core == tt::tt_metal::CoreCoord{4, 0});
            CHECK(p.q_cb_bytes < (512ULL << 10));
            CHECK(p.k_cb_bytes < (512ULL << 10));
        }

        // 128-wide ix_q_norm, 1D [128] pool_sources, [32] positions, L1 norm/tables, no live_rows.
        {
            auto m = make_valid_meta(128, false, false, 128, 4, 64);
            m.ix_q_norm.buffer_type = BufferType::L1;
            m.ix_k_norm.buffer_type = BufferType::L1;
            m.positions.shape = {32};
            m.positions.buffer_type = BufferType::L1;
            m.pool_positions.shape = {32};
            m.pool_positions.buffer_type = BufferType::L1;
            m.pool_sources.buffer_type = BufferType::L1;
            m.pooled_rows.shape = {1, 32};
            m.pooled_rows.buffer_type = BufferType::L1;
            m.tail_rows.shape = {1, 32};
            m.tail_rows.buffer_type = BufferType::L1;
            const QsaIndexPrepPlan p =
                validate_qsa_index_prep(m, QsaIndexPrepConfig{.eps = 1e-5f, .round_mean_bf16 = true});
            CHECK(p.q_norm_width == 128U);
            CHECK_FALSE(p.pool_sources_2d);
            CHECK_FALSE(p.has_live_rows);
            CHECK(p.round_mean_bf16);
        }

        // Narrow grid (2x3 = 6 cores >= 5).
        {
            auto m = make_valid_meta();
            m.grid_x = 2;
            m.grid_y = 3;
            const QsaIndexPrepPlan p = validate_qsa_index_prep(m);
            CHECK(p.k_core == tt::tt_metal::CoreCoord{0, 2});
        }
    }

    TEST_CASE("plan: rejects invalid config, grid, shapes, dtypes, layouts, memory configs, and aliasing") {
        // eps & grid.
        expect_invalid([&] { (void)validate_qsa_index_prep(make_valid_meta(), {.eps = 0.0f}); }, "eps");
        expect_invalid([&] { (void)validate_qsa_index_prep(make_valid_meta(), {.eps = -1e-6f}); }, "eps");
        expect_invalid(
            [&] { (void)validate_qsa_index_prep(make_valid_meta(), {.eps = std::numeric_limits<float>::quiet_NaN()}); },
            "eps");
        {
            auto m = make_valid_meta();
            m.grid_x = 2;
            m.grid_y = 2;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "grid");
        }

        // ix_qk violations.
        {
            auto m = make_valid_meta();
            m.ix_qk.shape = {1, 1, 64, 640};
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "ix_qk");
        }
        {
            auto m = make_valid_meta();
            m.ix_qk.dtype = DataType::BFLOAT16;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "ix_qk");
        }
        {
            auto m = make_valid_meta();
            m.ix_qk.layout = Layout::ROW_MAJOR;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "ix_qk");
        }
        {
            auto m = make_valid_meta();
            m.ix_qk.buffer_type = BufferType::L1;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "ix_qk");
        }

        // ix_q_norm / ix_k_norm violations.
        {
            auto m = make_valid_meta();
            m.ix_q_norm.shape = {1, 256};
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "ix_q_norm");
        }
        {
            auto m = make_valid_meta();
            m.ix_k_norm.shape = {1, 512};
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "ix_k_norm");
        }
        {
            auto m = make_valid_meta();
            m.ix_k_norm.dtype = DataType::FLOAT32;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "ix_k_norm");
        }

        // RoPE table violations (mismatched S, bad width, bad layout).
        {
            auto m = make_valid_meta();
            m.sin_hi.shape = {128, 64};
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "sin_hi");
        }
        {
            auto m = make_valid_meta();
            m.cos_lo.shape = {256, 32};
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "cos_lo");
        }
        {
            auto m = make_valid_meta();
            m.sin_lo.layout = Layout::TILE;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "sin_lo");
        }

        // pool_sources violations.
        {
            auto m = make_valid_meta();
            m.pool_sources.shape = {32, 2};
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "pool_sources");
        }
        {
            auto m = make_valid_meta();
            m.pool_sources.shape = {64};
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "pool_sources");
        }
        {
            auto m = make_valid_meta();
            m.pool_sources.dtype = DataType::INT32;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "pool_sources");
        }
        {
            auto m = make_valid_meta();
            m.pool_sources.layout = Layout::TILE;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "pool_sources");
        }
        {
            auto m = make_valid_meta();
            m.pool_sources.memory_layout = TensorMemoryLayout::HEIGHT_SHARDED;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "pool_sources");
        }

        // pooled_state non-BFLOAT8_B & non-multiple-of-32.
        {
            auto m = make_valid_meta();
            m.pooled_state.dtype = DataType::BFLOAT16;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "pooled_state");
        }
        {
            auto m = make_valid_meta();
            m.pooled_state.dtype = DataType::FLOAT32;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "pooled_state");
        }
        {
            auto m = make_valid_meta();
            m.pooled_state.shape = {1, 1, 48, 128};
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "pooled_state");
        }

        // tail_state & ix_q16_out & live_rows_table.
        {
            auto m = make_valid_meta();
            m.tail_state.shape = {1, 1, 3, 128};
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "tail_state");
        }
        {
            auto m = make_valid_meta();
            m.ix_q16_out.dtype = DataType::FLOAT32;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "ix_q16_out");
        }
        {
            auto m = make_valid_meta();
            m.live_rows_table->shape = {2};
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "live_rows_table");
        }

        // Aliasing & device mismatch.
        {
            auto m = make_valid_meta();
            m.tail_state.buffer_id = m.ix_qk.buffer_id;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "tail_state");
        }
        {
            auto m = make_valid_meta();
            m.pooled_state.buffer_id = m.tail_state.buffer_id;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "tail_state");
        }
        {
            auto m = make_valid_meta();
            m.positions.device_id = kFakeDev + 1;
            expect_invalid([&] { (void)validate_qsa_index_prep(m); }, "positions");
        }
    }

    TEST_CASE("reference: hand-worked RMSNorm, adjacent-pair RoPE, and read-before-write ring wraparound") {
        // Construct an analytically solvable case:
        //   - ix_qk row 0, head 0: all elements = 2.0f -> RMS = 2.0, inv_rms = 1 / sqrt(4 + 1e-6) ≈ 0.5
        //   - ix_q_norm = 0.0 (zero-centred -> weight 1.0)
        //   - cos = 0, sin = 1 (90-degree rotation) -> out_even = -y_odd = -1.0, out_odd = +y_even = +1.0
        //   - Verify RBW wraparound: tail_state has 4 slots [0..3], row 0 closes group reading tail slots 0,1,2 and
        //     raw_k[0], and ALSO writes raw_k[0] to tail slot 0 (overwriting a slot read in the same step).
        constexpr std::uint32_t S = 16;
        std::vector<float> ix_qk(std::size_t{kQsaIndexPrepRows} * kQsaIndexPrepQKWidth, 0.0f);
        for (std::uint32_t d = 0; d < kQsaIndexPrepHeadDim; ++d) {
            ix_qk[d] = 2.0f;                        // head 0
            ix_qk[kQsaIndexPrepQWidth + d] = 4.0f;  // raw_k row 0
        }
        const std::vector<bfloat16> zero_w(kQsaIndexPrepHeadDim, bfloat16(0.0f));
        std::vector<bfloat16> cos_hi(std::size_t{S} * kQsaIndexPrepRopeDim, bfloat16(1.0f));
        std::vector<bfloat16> sin_hi(std::size_t{S} * kQsaIndexPrepRopeDim, bfloat16(0.0f));
        const std::vector<bfloat16> zeros_lo(std::size_t{S} * kQsaIndexPrepRopeDim, bfloat16(0.0f));
        // Position 3: 90-degree rotation (cos = 0, sin = 1).
        for (std::uint32_t k = 0; k < kQsaIndexPrepRopeDim; ++k) {
            cos_hi[3 * kQsaIndexPrepRopeDim + k] = bfloat16(0.0f);
            sin_hi[3 * kQsaIndexPrepRopeDim + k] = bfloat16(1.0f);
        }
        std::vector<std::uint32_t> positions(kQsaIndexPrepRows, 0);
        positions[0] = 3;
        std::vector<std::uint32_t> pool_positions(kQsaIndexPrepRows, 0);
        pool_positions[0] = 0;  // cos=1, sin=0 -> identity rotation
        std::vector<std::uint32_t> pool_sources(std::size_t{kQsaIndexPrepRows} * kQsaIndexPrepRatio, skip_row);
        pool_sources[0] = 32 + 0;  // pre-step tail slot 0 (value 0.0)
        pool_sources[1] = 32 + 1;  // pre-step tail slot 1 (value 2.0)
        pool_sources[2] = 32 + 2;  // pre-step tail slot 2 (value 2.0)
        pool_sources[3] = 0;       // current raw_k[0] (value 4.0) -> mean = (0+2+2+4)/4 = 2.0 -> normed = 1.0
        std::vector<std::uint32_t> pooled_rows(kQsaIndexPrepRows, skip_row);
        pooled_rows[0] = 5;
        std::vector<std::uint32_t> tail_rows(kQsaIndexPrepRows, skip_row);
        tail_rows[0] = 0;  // overwrites tail slot 0 that pooling read!

        std::vector<float> tail_before(std::size_t{4} * kQsaIndexPrepHeadDim, 0.0f);
        std::fill_n(tail_before.begin() + kQsaIndexPrepHeadDim, kQsaIndexPrepHeadDim, 2.0f);
        std::fill_n(tail_before.begin() + 2 * kQsaIndexPrepHeadDim, kQsaIndexPrepHeadDim, 2.0f);

        const auto res = ref_qsa_index_prep(
            ix_qk,
            zero_w,
            zero_w,
            cos_hi,
            sin_hi,
            zeros_lo,
            zeros_lo,
            S,
            positions,
            pool_positions,
            pool_sources,
            pooled_rows,
            tail_rows,
            tail_before,
            32,
            QsaIndexPrepConfig{.eps = 1e-6f, .round_mean_bf16 = false},
            1);

        // Unrotated Q dims [0..63] = +1.0; rotated Q dims [64..127]: even = -1.0, odd = +1.0.
        CHECK(res.ix_q_fp64[0] == doctest::Approx(1.0).epsilon(1e-6));
        CHECK(res.ix_q_fp64[63] == doctest::Approx(1.0).epsilon(1e-6));
        CHECK(res.ix_q_fp64[64] == doctest::Approx(-1.0).epsilon(1e-6));
        CHECK(res.ix_q_fp64[65] == doctest::Approx(1.0).epsilon(1e-6));
        // Pooled row 5 used pre-step tail[0] = 0.0 (not 4.0), so mean = 2.0 and normed = 1.0.
        CHECK(res.pooled_row_written[5]);
        CHECK(res.pooled_written_fp64[5 * kQsaIndexPrepHeadDim + 0] == doctest::Approx(1.0).epsilon(1e-6));
        // Post-step tail[0] has raw_k[0] = 4.0f bitwise.
        CHECK(res.tail_row_written[0]);
        CHECK(res.tail_state_after[0] == 4.0f);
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
        ttnn::Shape({seq_len, kQsaIndexPrepRopeDim}),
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

// Unfused Qsa::run indexer Q path: slice(0..512) -> block_norm(G=128, zero_centred) -> page_view [1,4,32,128]
// -> gather_cos_sin(hi+lo) -> rope32 -> typecast BF16.
Tensor unfused_q_path(
    ttnn::MeshDevice& dev,
    const Tensor& ix_qk,
    const Tensor& ix_q_norm_512,
    const RopeFixture& rope,
    const Tensor& positions_1x32,
    float eps) {
    using Index = ttsl::SmallVector<std::uint32_t>;
    const Index step{1, 1, 1, 1};
    const Tensor ix_q =
        ttnn::slice(ix_qk, Index{0, 0, 0, 0}, Index{1, 1, kQsaIndexPrepRows, kQsaIndexPrepQWidth}, step);
    const Tensor ix_q_normed = ttnn::zeros(
        ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepQWidth}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
    block_norm(ix_q, ix_q_norm_512, eps, ix_q_normed, kQsaIndexPrepHeadDim, true);
    const Tensor ix_qh = ttiom::dense::page_view(
        ix_q_normed, ttnn::Shape({1, kQsaIndexPrepHeads, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}));

    auto make_ang = [&](DataType dt) {
        return ttnn::zeros(
            ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepRopeDim}), dt, Layout::TILE, std::ref(dev));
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

    // Apply rope32 identically to qsa.cpp:211-260.
    constexpr std::uint32_t kGroups = kQsaIndexPrepHeads;
    constexpr std::uint32_t kTiles = kQsaIndexPrepHeadDim / 32;
    constexpr std::uint32_t kRopeTiles = kQsaIndexPrepRopeDim / 32;
    constexpr std::uint32_t kTileValues = 1024;
    const auto rows_view = [&](const Tensor& t, std::uint32_t n) {
        return ttiom::dense::page_view(t, ttnn::Shape({1, kGroups, n, kTileValues}), 0, Layout::ROW_MAJOR);
    };
    const Tensor rot = ttnn::zeros(
        ttnn::Shape({1, kQsaIndexPrepHeads, kQsaIndexPrepRows, kQsaIndexPrepRopeDim}),
        DataType::FLOAT32,
        Layout::TILE,
        std::ref(dev));
    ttnn::slice(
        rows_view(ix_qh, kTiles),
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
    Tensor out_rows = rows_view(ix_qh, kTiles);
    ttnn::experimental::slice_write(
        rows_view(rotated, kRopeTiles),
        out_rows,
        Index{0, 0, kTiles - kRopeTiles, 0},
        Index{1, kGroups, kTiles, kTileValues},
        step);
    return ttnn::typecast(ix_qh, DataType::BFLOAT16);
}

std::uint32_t bf16_ulp_diff(bfloat16 a, bfloat16 b) {
    auto to_ord = [](bfloat16 x) -> std::int32_t {
        const std::uint16_t bits = std::bit_cast<std::uint16_t>(x);
        if ((bits & 0x7FFFU) == 0U) {
            return 0;  // +0 == -0
        }
        return (bits & 0x8000U) != 0 ? -static_cast<std::int32_t>(bits & 0x7FFFU)
                                     : static_cast<std::int32_t>(bits & 0x7FFFU);
    };
    return static_cast<std::uint32_t>(std::abs(to_ord(a) - to_ord(b)));
}

void check_ix_q16_rows(
    const std::vector<bfloat16>& got,
    const std::vector<bfloat16>& expected,
    std::uint32_t active_rows,
    std::uint32_t max_allowed_ulp,
    const char* label) {
    REQUIRE(got.size() == expected.size());
    std::uint32_t worst_ulp = 0;
    std::size_t mismatches = 0;
    for (std::uint32_t h = 0; h < kQsaIndexPrepHeads; ++h) {
        for (std::uint32_t r = 0; r < active_rows; ++r) {
            for (std::uint32_t d = 0; d < kQsaIndexPrepHeadDim; ++d) {
                const std::size_t idx = (std::size_t{h} * kQsaIndexPrepRows + r) * kQsaIndexPrepHeadDim + d;
                const std::uint32_t u = bf16_ulp_diff(got[idx], expected[idx]);
                worst_ulp = std::max(worst_ulp, u);
                if (u > max_allowed_ulp) {
                    ++mismatches;
                }
            }
        }
    }
    CHECK_MESSAGE(
        mismatches == 0,
        label,
        ": ",
        mismatches,
        " elements exceeded ",
        max_allowed_ulp,
        " ULP (worst=",
        worst_ulp,
        ")");
}

std::vector<std::uint32_t> host_words(const Tensor& t) {
    const Tensor cpu = t.cpu();
    const auto words = tt::tt_metal::host_buffer::get_as<std::uint32_t>(cpu.host_tensor());
    return {words.begin(), words.end()};
}

Tensor make_bfp8_tensor(
    ttnn::MeshDevice& dev,
    std::uint32_t num_rows,
    const std::vector<bfloat16>& init_bf16,
    std::vector<std::uint32_t>& out_pages) {
    const TensorSpec s(
        ttnn::Shape({1, 1, num_rows, kQsaIndexPrepHeadDim}),
        TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), kDram));
    std::vector<float> f(init_bf16.size());
    for (std::size_t i = 0; i < init_bf16.size(); ++i) {
        f[i] = static_cast<float>(init_bf16[i]);
    }
    const Tensor host_t = Tensor::from_vector(std::move(f), s);
    const auto words = tt::tt_metal::host_buffer::get_as<std::uint32_t>(host_t.host_tensor());
    out_pages.assign(words.begin(), words.end());
    return Tensor(tt::tt_metal::HostBuffer(out_pages), s).to_device(&dev);
}

// Applies expected BF16 rows into BFP8_b page words via tt-metal's host packer (identical to test_tile_row_write.cpp).
void apply_bfp8_rows(
    std::vector<std::uint32_t>& pages,
    std::vector<bfloat16>& host_bf16,
    const std::vector<bfloat16>& written_bf16,
    const std::vector<bool>& written_mask) {
    constexpr std::uint32_t kTileWords = 1088U / 4U;
    constexpr std::uint32_t kRowTiles = kQsaIndexPrepHeadDim / 32U;
    std::vector<bool> touched_tr(written_mask.size() / 32U, false);
    for (std::uint32_t r = 0; r < written_mask.size(); ++r) {
        if (!written_mask[r]) {
            continue;
        }
        std::copy_n(
            written_bf16.begin() + static_cast<std::ptrdiff_t>(std::size_t{r} * kQsaIndexPrepHeadDim),
            kQsaIndexPrepHeadDim,
            host_bf16.begin() + static_cast<std::ptrdiff_t>(std::size_t{r} * kQsaIndexPrepHeadDim));
        touched_tr[r / 32U] = true;
    }
    std::vector<float> tile(32U * 32U);
    for (std::uint32_t tr = 0; tr < touched_tr.size(); ++tr) {
        if (!touched_tr[tr]) {
            continue;
        }
        for (std::uint32_t tc = 0; tc < kRowTiles; ++tc) {
            for (std::uint32_t i = 0; i < 32U; ++i) {
                for (std::uint32_t j = 0; j < 32U; ++j) {
                    tile[i * 32U + j] = static_cast<float>(
                        host_bf16[(std::size_t{tr} * 32U + i) * kQsaIndexPrepHeadDim + tc * 32U + j]);
                }
            }
            const auto packed = pack_as_bfp8_tiles<float>(ttsl::make_const_span(tile), true, false);
            REQUIRE(packed.size() == kTileWords);
            std::copy(
                packed.begin(),
                packed.end(),
                pages.begin() + static_cast<std::ptrdiff_t>((std::size_t{tr} * kRowTiles + tc) * kTileWords));
        }
    }
}

void check_fp32_bitwise(const std::vector<float>& got, const std::vector<float>& expected, const char* label) {
    REQUIRE(got.size() == expected.size());
    std::size_t diffs = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(expected[i])) {
            ++diffs;
        }
    }
    CHECK_MESSAGE(diffs == 0, label, ": ", diffs, " FP32 words differ bitwise");
}

void check_u32_bitwise(
    const std::vector<std::uint32_t>& got, const std::vector<std::uint32_t>& expected, const char* label) {
    REQUIRE(got.size() == expected.size());
    std::size_t diffs = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != expected[i]) {
            ++diffs;
        }
    }
    CHECK_MESSAGE(diffs == 0, label, ": ", diffs, " BFP8_b page words differ bitwise");
}

// Unfused Qsa::pool + write_rows path (src/model/dense/qsa.cpp:543-545, 762-787).
void unfused_k_pool_and_tail(
    ttnn::MeshDevice& dev,
    const Tensor& ix_qk,
    const Tensor& ix_k_norm,
    const RopeFixture& rope,
    const std::vector<std::uint32_t>& pool_sources_host,
    const Tensor& pool_positions_1x32,
    const Tensor& pooled_rows_t,
    const Tensor& tail_rows_t,
    Tensor& tail_state,
    Tensor& pooled_state,
    const QsaIndexPrepConfig& cfg) {
    using Index = ttsl::SmallVector<std::uint32_t>;
    const Index step{1, 1, 1, 1};
    const Tensor raw_tile = ttnn::slice(
        ix_qk, Index{0, 0, 0, kQsaIndexPrepQWidth}, Index{1, 1, kQsaIndexPrepRows, kQsaIndexPrepQKWidth}, step);
    const Tensor raw = ttnn::untilize(raw_tile);

    const std::uint32_t tail_num_rows = tail_state.logical_shape()[-2];
    std::vector<std::uint32_t> from_keys(kQsaIndexPrepRows, skip_row);
    std::vector<std::uint32_t> from_tails(tail_num_rows, skip_row);
    for (std::uint32_t c = 0; c < kQsaIndexPrepRows; ++c) {
        for (std::uint32_t j = 0; j < kQsaIndexPrepRatio; ++j) {
            const std::uint32_t src = pool_sources_host[std::size_t{c} * kQsaIndexPrepRatio + j];
            if (src == skip_row) {
                continue;
            }
            if (src < kQsaIndexPrepRows) {
                from_keys[src] = j * kQsaIndexPrepRows + c;
            } else if (src - kQsaIndexPrepRows < tail_num_rows) {
                from_tails[src - kQsaIndexPrepRows] = j * kQsaIndexPrepRows + c;
            }
        }
    }
    const Tensor pool = ttnn::zeros(
        ttnn::Shape({1, 1, kQsaIndexPrepRatio * kQsaIndexPrepRows, kQsaIndexPrepHeadDim}),
        DataType::FLOAT32,
        Layout::ROW_MAJOR,
        std::ref(dev));
    write_rows(tail_state, upload_u32(dev, from_tails, ttnn::Shape({tail_num_rows})), pool, 0);
    write_rows(raw, upload_u32(dev, from_keys, ttnn::Shape({kQsaIndexPrepRows})), pool, 0);

    auto slab = [&](std::uint32_t j) {
        return ttnn::to_layout(
            ttiom::dense::page_view(
                pool,
                ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}),
                std::uint64_t{j} * kQsaIndexPrepRows,
                Layout::ROW_MAJOR),
            Layout::TILE);
    };
    Tensor pool_sum = ttnn::add(slab(0), slab(1));
    pool_sum = ttnn::add(pool_sum, slab(2));
    pool_sum = ttnn::add(pool_sum, slab(3));
    pool_sum = ttnn::multiply(pool_sum, 0.25f);
    if (cfg.round_mean_bf16) {
        pool_sum = ttnn::typecast(ttnn::typecast(pool_sum, DataType::BFLOAT16), DataType::FLOAT32);
    }

    const Tensor pooled = ttnn::zeros(
        ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
    block_norm(pool_sum, ix_k_norm, cfg.eps, pooled, kQsaIndexPrepHeadDim, true);

    auto make_ang = [&](DataType dt) {
        return ttnn::zeros(
            ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepRopeDim}), dt, Layout::TILE, std::ref(dev));
    };
    Tensor cos_hi = make_ang(DataType::BFLOAT16);
    Tensor sin_hi = make_ang(DataType::BFLOAT16);
    Tensor cos_lo = make_ang(DataType::BFLOAT16);
    Tensor sin_lo = make_ang(DataType::BFLOAT16);
    ttiom::dense::gather_cos_sin({.cos = rope.cos_hi, .sin = rope.sin_hi}, pool_positions_1x32, cos_hi, sin_hi);
    ttiom::dense::gather_cos_sin({.cos = rope.cos_lo, .sin = rope.sin_lo}, pool_positions_1x32, cos_lo, sin_lo);
    const Tensor cos32 =
        ttnn::add(ttnn::typecast(cos_hi, DataType::FLOAT32), ttnn::typecast(cos_lo, DataType::FLOAT32));
    const Tensor sin32 =
        ttnn::add(ttnn::typecast(sin_hi, DataType::FLOAT32), ttnn::typecast(sin_lo, DataType::FLOAT32));

    constexpr std::uint32_t kTiles = kQsaIndexPrepHeadDim / 32;
    constexpr std::uint32_t kRopeTiles = kQsaIndexPrepRopeDim / 32;
    constexpr std::uint32_t kTileValues = 1024;
    auto rows_view = [&](const Tensor& t, std::uint32_t n) {
        return ttiom::dense::page_view(t, ttnn::Shape({1, 1, n, kTileValues}), 0, Layout::ROW_MAJOR);
    };
    const Tensor rot = ttnn::zeros(
        ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepRopeDim}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
    ttnn::slice(
        rows_view(pooled, kTiles),
        Index{0, 0, kTiles - kRopeTiles, 0},
        Index{1, 1, kTiles, kTileValues},
        step,
        std::nullopt,
        rows_view(rot, kRopeTiles));
    const Tensor hi = ttnn::typecast(rot, DataType::BFLOAT16);
    const Tensor lo = ttnn::subtract(rot, ttnn::typecast(hi, DataType::FLOAT32));
    const auto mm_cfg = ttiom::dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4);
    const Tensor xt = ttnn::add(
        ttnn::matmul(
            hi, rope.trans64, false, false, std::nullopt, DataType::FLOAT32, std::nullopt, std::nullopt, mm_cfg),
        ttnn::matmul(
            lo, rope.trans64, false, false, std::nullopt, DataType::FLOAT32, std::nullopt, std::nullopt, mm_cfg));
    const Tensor rotated = ttnn::add(ttnn::multiply(rot, cos32), ttnn::multiply(xt, sin32));
    Tensor out_rows = rows_view(pooled, kTiles);
    ttnn::experimental::slice_write(
        rows_view(rotated, kRopeTiles),
        out_rows,
        Index{0, 0, kTiles - kRopeTiles, 0},
        Index{1, 1, kTiles, kTileValues},
        step);

    const Tensor pooled16 = ttnn::typecast(pooled, DataType::BFLOAT16);
    write_tile_rows(ttnn::untilize(pooled16), pooled_rows_t, pooled_state);
    write_rows(raw, tail_rows_t, tail_state, 0);
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("Q path: ix_q16_out matches unfused Qsa path and FP64 ref across norm widths, M_live, and L1/DRAM") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 128;
        constexpr std::uint32_t kTailRows = 8;
        constexpr std::uint32_t kPooledRows = 64;
        constexpr float eps = 1e-6f;

        const RopeFixture rope = make_rope_fixture(dev, S);
        const auto ix_qk_host = make_random_floats(std::size_t{kQsaIndexPrepRows} * kQsaIndexPrepQKWidth, 1001, 0.7f);
        const Tensor ix_qk = Tensor::from_vector(
            ix_qk_host,
            TensorSpec(
                ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepQKWidth}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
            &dev);

        // Distinct per-head weights for [1, 512] and shared weights for [1, 128].
        const auto q_norm_512_host = make_random_bf16(kQsaIndexPrepQWidth, 1002, 0.25f);
        const auto q_norm_128_host = make_random_bf16(kQsaIndexPrepHeadDim, 1003, 0.25f);
        std::vector<bfloat16> q_norm_128_rep;
        q_norm_128_rep.reserve(kQsaIndexPrepQWidth);
        for (std::uint32_t h = 0; h < kQsaIndexPrepHeads; ++h) {
            q_norm_128_rep.insert(q_norm_128_rep.end(), q_norm_128_host.begin(), q_norm_128_host.end());
        }
        const auto k_norm_host = make_random_bf16(kQsaIndexPrepHeadDim, 1004, 0.25f);
        const Tensor k_norm = upload_bf16_norm(dev, k_norm_host, kQsaIndexPrepHeadDim);

        std::vector<std::uint32_t> pos_host(kQsaIndexPrepRows);
        for (std::uint32_t r = 0; r < kQsaIndexPrepRows; ++r) {
            pos_host[r] = (r * 3U + 5U) % S;
        }
        const std::vector<std::uint32_t> pool_pos_host(kQsaIndexPrepRows, 0U);
        const std::vector<std::uint32_t> pool_src_host(std::size_t{kQsaIndexPrepRows} * kQsaIndexPrepRatio, skip_row);
        const std::vector<std::uint32_t> skip_rows_host(kQsaIndexPrepRows, skip_row);

        const Tensor pos_dram = upload_u32(dev, pos_host, ttnn::Shape({1, kQsaIndexPrepRows}), kDram);
        const Tensor pool_pos_dram = upload_u32(dev, pool_pos_host, ttnn::Shape({1, kQsaIndexPrepRows}), kDram);
        const Tensor pool_src_dram = upload_u32(dev, pool_src_host, ttnn::Shape({kQsaIndexPrepRows, 4}), kDram);
        const Tensor pooled_rows_dram = upload_u32(dev, skip_rows_host, ttnn::Shape({kQsaIndexPrepRows}), kDram);
        const Tensor tail_rows_dram = upload_u32(dev, skip_rows_host, ttnn::Shape({kQsaIndexPrepRows}), kDram);

        const std::vector<float> tail_init(std::size_t{kTailRows} * kQsaIndexPrepHeadDim, 0.0f);
        const Tensor tail_state = Tensor::from_vector(
            tail_init,
            TensorSpec(
                ttnn::Shape({1, 1, kTailRows, kQsaIndexPrepHeadDim}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), kDram)),
            &dev);
        const Tensor pooled_state = ttnn::zeros(
            ttnn::Shape({1, 1, kPooledRows, kQsaIndexPrepHeadDim}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev));

        for (const bool use_512 : {true, false}) {
            const auto& q_norm_host = use_512 ? q_norm_512_host : q_norm_128_host;
            const auto& q_norm_512_ref = use_512 ? q_norm_512_host : q_norm_128_rep;
            const Tensor q_norm_unfused = upload_bf16_norm(dev, q_norm_512_ref, kQsaIndexPrepQWidth, kDram);
            const auto unfused_host =
                unfused_q_path(dev, ix_qk, q_norm_unfused, rope, pos_dram, eps).to_vector<bfloat16>();
            const auto fp64_ref = ref_qsa_index_prep(
                ix_qk_host,
                q_norm_host,
                k_norm_host,
                rope.cos_hi_host,
                rope.sin_hi_host,
                rope.cos_lo_host,
                rope.sin_lo_host,
                S,
                pos_host,
                pool_pos_host,
                pool_src_host,
                skip_rows_host,
                skip_rows_host,
                tail_init,
                kPooledRows,
                QsaIndexPrepConfig{.eps = eps, .round_mean_bf16 = false},
                kQsaIndexPrepRows);

            for (const bool use_l1 : {false, true}) {
                const MemoryConfig& tbl_mc = use_l1 ? kL1 : kDram;
                const Tensor q_norm =
                    upload_bf16_norm(dev, q_norm_host, use_512 ? kQsaIndexPrepQWidth : kQsaIndexPrepHeadDim, tbl_mc);
                const Tensor pos_t = upload_u32(
                    dev,
                    pos_host,
                    use_l1 ? ttnn::Shape({kQsaIndexPrepRows}) : ttnn::Shape({1, kQsaIndexPrepRows}),
                    tbl_mc);

                // Check M_live = 1, 2, 3, 4, 5, 32 and omitted (nullopt).
                const std::array<std::optional<std::uint32_t>, 7> m_cases = {1U, 2U, 3U, 4U, 5U, 32U, std::nullopt};
                for (const auto m_opt : m_cases) {
                    if (use_l1 && m_opt.has_value() && (*m_opt == 2U || *m_opt == 3U || *m_opt == 5U)) {
                        continue;  // Keep L1 sweep focused on M_live = 1, 4, 32, nullopt.
                    }
                    const std::uint32_t active = (m_opt.has_value() && *m_opt >= 1U && *m_opt <= 16U) ? *m_opt : 32U;
                    std::optional<Tensor> lr_t;
                    if (m_opt.has_value()) {
                        lr_t = upload_u32(dev, {*m_opt}, ttnn::Shape({1}), tbl_mc);
                    }
                    const Tensor ix_q16_out = ttnn::zeros(
                        ttnn::Shape({1, kQsaIndexPrepHeads, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}),
                        DataType::BFLOAT16,
                        Layout::TILE,
                        std::ref(dev));
                    qsa_index_prep(
                        ix_qk,
                        q_norm,
                        k_norm,
                        rope.cos_hi,
                        rope.sin_hi,
                        rope.cos_lo,
                        rope.sin_lo,
                        pos_t,
                        pool_pos_dram,
                        pool_src_dram,
                        pooled_rows_dram,
                        tail_rows_dram,
                        ix_q16_out,
                        tail_state,
                        pooled_state,
                        QsaIndexPrepConfig{.eps = eps, .round_mean_bf16 = false},
                        lr_t);
                    const auto got = ix_q16_out.to_vector<bfloat16>();
                    check_ix_q16_rows(got, unfused_host, active, 1U, "Q path vs unfused");
                    check_ix_q16_rows(got, fp64_ref.ix_q_bf16, active, 1U, "Q path vs FP64");
                }
            }
        }
    }

    TEST_CASE("phases: 4 group phases (p % 4 = 0..3), round_mean_bf16 false/true, and 2D/1D pool_sources") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 128;
        constexpr std::uint32_t kTailSlots = 4;
        constexpr std::uint32_t kSets = 1;
        constexpr std::uint32_t kPooledRows = S / 4U + 32U;  // 64
        constexpr float eps = 1e-6f;

        const RopeFixture rope = make_rope_fixture(dev, S);
        const auto q_norm_host = make_random_bf16(kQsaIndexPrepQWidth, 2001, 0.25f);
        const auto k_norm_host = make_random_bf16(kQsaIndexPrepHeadDim, 2002, 0.25f);
        const Tensor q_norm = upload_bf16_norm(dev, q_norm_host, kQsaIndexPrepQWidth);
        const Tensor k_norm = upload_bf16_norm(dev, k_norm_host, kQsaIndexPrepHeadDim);

        for (const bool round_mean_bf16 : {false, true}) {
            for (const bool ps_2d : {true, false}) {
                CAPTURE(round_mean_bf16);
                CAPTURE(ps_2d);
                const QsaIndexPrepConfig cfg{.eps = eps, .round_mean_bf16 = round_mean_bf16};

                // Initialize tail_state and pooled_state identically for fused, unfused, and host FP64 reference.
                std::vector<float> tail_host =
                    make_random_floats(std::size_t{kTailSlots} * kQsaIndexPrepHeadDim, 2010, 0.6f);
                const TensorSpec tail_spec(
                    ttnn::Shape({1, 1, kTailSlots, kQsaIndexPrepHeadDim}),
                    TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), kDram));
                Tensor tail_fused = Tensor::from_vector(tail_host, tail_spec, &dev);
                Tensor tail_unfused = Tensor::from_vector(tail_host, tail_spec, &dev);

                std::vector<bfloat16> pooled_host =
                    make_random_bf16(std::size_t{kPooledRows} * kQsaIndexPrepHeadDim, 2020, 0.5f);
                std::vector<std::uint32_t> pooled_pages_ref;
                Tensor pooled_fused = make_bfp8_tensor(dev, kPooledRows, pooled_host, pooled_pages_ref);
                std::vector<std::uint32_t> pooled_pages_unfused_init;
                Tensor pooled_unfused = make_bfp8_tensor(dev, kPooledRows, pooled_host, pooled_pages_unfused_init);

                const Tensor lr_t = upload_u32(dev, {1U}, ttnn::Shape({1}));

                // Walk 8 consecutive single-token decode steps covering p % 4 = 0, 1, 2, 3 twice (starting at p = 4).
                for (std::uint32_t step_idx = 0; step_idx < 8U; ++step_idx) {
                    const std::int64_t pos = 4 + static_cast<std::int64_t>(step_idx);
                    const std::array<ttiom::models::qwen4::QsaRow, 1> qrows = {
                        ttiom::models::qwen4::QsaRow{.row = 0, .session = 0, .pos = pos}};
                    const auto tbl =
                        ttiom::models::qwen4::qsa_tables_rows(qrows, kQsaIndexPrepRows, kSets, S, kTailSlots);

                    const auto ix_qk_host = make_random_floats(
                        std::size_t{kQsaIndexPrepRows} * kQsaIndexPrepQKWidth, 2100U + step_idx, 0.65f);
                    const Tensor ix_qk = Tensor::from_vector(
                        ix_qk_host,
                        TensorSpec(
                            ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepQKWidth}),
                            TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
                        &dev);

                    const Tensor pos_t = upload_u32(dev, tbl.positions, ttnn::Shape({1, kQsaIndexPrepRows}));
                    const Tensor pool_pos_t = upload_u32(dev, tbl.pool_positions, ttnn::Shape({1, kQsaIndexPrepRows}));
                    const Tensor pool_src_t = upload_u32(
                        dev,
                        tbl.pool_sources,
                        ps_2d ? ttnn::Shape({kQsaIndexPrepRows, 4}) : ttnn::Shape({kQsaIndexPrepRows * 4U}));
                    const Tensor pooled_rows_t = upload_u32(dev, tbl.pooled_rows, ttnn::Shape({kQsaIndexPrepRows}));
                    const Tensor tail_rows_t = upload_u32(dev, tbl.tail_rows, ttnn::Shape({kQsaIndexPrepRows}));
                    const Tensor ix_q16_out = ttnn::zeros(
                        ttnn::Shape({1, kQsaIndexPrepHeads, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}),
                        DataType::BFLOAT16,
                        Layout::TILE,
                        std::ref(dev));

                    qsa_index_prep(
                        ix_qk,
                        q_norm,
                        k_norm,
                        rope.cos_hi,
                        rope.sin_hi,
                        rope.cos_lo,
                        rope.sin_lo,
                        pos_t,
                        pool_pos_t,
                        pool_src_t,
                        pooled_rows_t,
                        tail_rows_t,
                        ix_q16_out,
                        tail_fused,
                        pooled_fused,
                        cfg,
                        lr_t);

                    const Tensor unfused_q = unfused_q_path(dev, ix_qk, q_norm, rope, pos_t, eps);
                    unfused_k_pool_and_tail(
                        dev,
                        ix_qk,
                        k_norm,
                        rope,
                        tbl.pool_sources,
                        pool_pos_t,
                        pooled_rows_t,
                        tail_rows_t,
                        tail_unfused,
                        pooled_unfused,
                        cfg);

                    const auto ref = ref_qsa_index_prep(
                        ix_qk_host,
                        q_norm_host,
                        k_norm_host,
                        rope.cos_hi_host,
                        rope.sin_hi_host,
                        rope.cos_lo_host,
                        rope.sin_lo_host,
                        S,
                        tbl.positions,
                        tbl.pool_positions,
                        tbl.pool_sources,
                        tbl.pooled_rows,
                        tbl.tail_rows,
                        tail_host,
                        kPooledRows,
                        cfg,
                        1U);
                    tail_host = ref.tail_state_after;
                    apply_bfp8_rows(pooled_pages_ref, pooled_host, ref.pooled_written_bf16, ref.pooled_row_written);

                    // 1. ix_q16_out BF16 parity.
                    const auto q_got = ix_q16_out.to_vector<bfloat16>();
                    check_ix_q16_rows(q_got, unfused_q.to_vector<bfloat16>(), 1U, 1U, "phases Q vs unfused");
                    check_ix_q16_rows(q_got, ref.ix_q_bf16, 1U, 1U, "phases Q vs FP64");

                    // 2. tail_state bitwise FP32 parity against BOTH host ref and unfused Qsa path.
                    const auto tail_got = tail_fused.to_vector<float>();
                    check_fp32_bitwise(tail_got, tail_host, "phases tail_state vs host ref");
                    check_fp32_bitwise(tail_got, tail_unfused.to_vector<float>(), "phases tail_state vs unfused");

                    // 3. pooled_state bitwise BFP8_b parity against BOTH host packer (FP64 ref) and unfused
                    // write_tile_rows.
                    const auto pooled_got_words = host_words(pooled_fused);
                    check_u32_bitwise(pooled_got_words, pooled_pages_ref, "phases pooled_state vs host packer");
                    check_u32_bitwise(
                        pooled_got_words, host_words(pooled_unfused), "phases pooled_state vs unfused write_tile_rows");
                }
            }
        }
    }

    TEST_CASE("Verify Windows: RBW wraparound, 0/1/2 groups, 2 & 4 Sessions, and NaN/Inf poison preservation") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 128;  // S/4 = 32 pooled rows per session -> session u starts at tile row u!
        constexpr float eps = 1e-6f;
        const RopeFixture rope = make_rope_fixture(dev, S);
        const auto q_norm_host = make_random_bf16(kQsaIndexPrepQWidth, 3001, 0.25f);
        const auto k_norm_host = make_random_bf16(kQsaIndexPrepHeadDim, 3002, 0.25f);
        const Tensor q_norm = upload_bf16_norm(dev, q_norm_host, kQsaIndexPrepQWidth);
        const Tensor k_norm = upload_bf16_norm(dev, k_norm_host, kQsaIndexPrepHeadDim);

        auto run_case = [&](const char* name,
                            std::uint32_t sets,
                            std::uint32_t tail_slots,
                            std::uint32_t m_live,
                            const std::vector<ttiom::models::qwen4::QsaRow>& qrows,
                            std::uint32_t seed,
                            bool poison_padded_ix_qk) {
            CAPTURE(name);
            const std::uint32_t tail_num_rows = sets * tail_slots;
            const std::uint32_t pooled_num_rows = sets * (S / 4U) + 32U;
            auto tbl = ttiom::models::qwen4::qsa_tables_rows(
                qrows, kQsaIndexPrepRows, static_cast<int>(sets), S, static_cast<int>(tail_slots));

            // Poison padded table entries for r >= active_rows when m_live in [1..4] to prove they are ignored.
            const std::uint32_t active = (m_live >= 1U && m_live <= 16U) ? m_live : kQsaIndexPrepRows;
            if (active < kQsaIndexPrepRows && poison_padded_ix_qk) {
                for (std::uint32_t r = active; r < kQsaIndexPrepRows; ++r) {
                    tbl.pooled_rows[r] = 0U;  // would clobber row 0 if active_rows gating failed!
                    tbl.tail_rows[r] = 0U;    // would clobber tail 0 if active_rows gating failed!
                }
            }

            std::vector<float> ix_qk_host =
                make_random_floats(std::size_t{kQsaIndexPrepRows} * kQsaIndexPrepQKWidth, seed, 0.6f);
            if (poison_padded_ix_qk) {
                for (std::uint32_t r = active; r < kQsaIndexPrepRows; ++r) {
                    for (std::uint32_t c = 0; c < kQsaIndexPrepQKWidth; ++c) {
                        ix_qk_host[std::size_t{r} * kQsaIndexPrepQKWidth + c] =
                            (c & 1U) ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
                    }
                }
            }

            // Initialize tail_state with random finite values on slots that may be read, and distinct NaN/Inf poison
            // on untouched rows (plus verify untouched rows stay bitwise identical).
            std::vector<float> tail_init =
                make_random_floats(std::size_t{tail_num_rows} * kQsaIndexPrepHeadDim, seed + 1U, 0.55f);
            std::vector<bool> tail_read(tail_num_rows, false);
            std::vector<bool> tail_written(tail_num_rows, false);
            for (std::uint32_t r = 0; r < active; ++r) {
                if (tbl.pooled_rows[r] < pooled_num_rows) {
                    for (std::uint32_t j = 0; j < 4U; ++j) {
                        const std::uint32_t s = tbl.pool_sources[std::size_t{r} * 4U + j];
                        if (s >= 32U && s - 32U < tail_num_rows) {
                            tail_read[s - 32U] = true;
                        }
                    }
                }
                if (tbl.tail_rows[r] < tail_num_rows) {
                    tail_written[tbl.tail_rows[r]] = true;
                }
            }
            for (std::uint32_t tr = 0; tr < tail_num_rows; ++tr) {
                if (!tail_read[tr] && !tail_written[tr]) {
                    for (std::uint32_t d = 0; d < kQsaIndexPrepHeadDim; ++d) {
                        const std::uint32_t pat = (d % 4U == 0U)   ? 0x7FC1'2345U
                                                  : (d % 4U == 1U) ? 0xFF80'0000U
                                                  : (d % 4U == 2U) ? 0x7F80'0000U
                                                                   : 0x8000'0000U;
                        tail_init[std::size_t{tr} * kQsaIndexPrepHeadDim + d] = std::bit_cast<float>(pat);
                    }
                }
            }

            // Initialize pooled_state with arbitrary poison bit patterns in raw BFP8_b words (including NaN/Inf-like
            // exponent 0xFF and distinctive sentinel words) so untouched rows (even inside touched tiles!) are checked.
            const TensorSpec pooled_spec(
                ttnn::Shape({1, 1, pooled_num_rows, kQsaIndexPrepHeadDim}),
                TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), kDram));
            const std::size_t num_tiles = std::size_t{pooled_num_rows / 32U} * (kQsaIndexPrepHeadDim / 32U);
            constexpr std::size_t kTileWords = 1088U / 4U;
            std::vector<std::uint32_t> pooled_init_words(num_tiles * kTileWords);
            for (std::size_t i = 0; i < pooled_init_words.size(); ++i) {
                pooled_init_words[i] = 0xFF7F'0000U ^ static_cast<std::uint32_t>(i * 2654435761U + seed);
            }

            Tensor tail_fused = Tensor::from_vector(
                tail_init,
                TensorSpec(
                    ttnn::Shape({1, 1, tail_num_rows, kQsaIndexPrepHeadDim}),
                    TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), kDram)),
                &dev);
            Tensor pooled_fused = Tensor(tt::tt_metal::HostBuffer(pooled_init_words), pooled_spec).to_device(&dev);
            Tensor pooled_ref_dev = Tensor(tt::tt_metal::HostBuffer(pooled_init_words), pooled_spec).to_device(&dev);

            const Tensor ix_qk = Tensor::from_vector(
                ix_qk_host,
                TensorSpec(
                    ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepQKWidth}),
                    TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
                &dev);
            const Tensor pos_t = upload_u32(dev, tbl.positions, ttnn::Shape({1, kQsaIndexPrepRows}));
            const Tensor pool_pos_t = upload_u32(dev, tbl.pool_positions, ttnn::Shape({1, kQsaIndexPrepRows}));
            const Tensor pool_src_t = upload_u32(dev, tbl.pool_sources, ttnn::Shape({kQsaIndexPrepRows, 4}));
            const Tensor pooled_rows_t = upload_u32(dev, tbl.pooled_rows, ttnn::Shape({kQsaIndexPrepRows}));
            const Tensor tail_rows_t = upload_u32(dev, tbl.tail_rows, ttnn::Shape({kQsaIndexPrepRows}));
            const Tensor lr_t = upload_u32(dev, {m_live}, ttnn::Shape({1}));
            const Tensor ix_q16_out = ttnn::zeros(
                ttnn::Shape({1, kQsaIndexPrepHeads, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}),
                DataType::BFLOAT16,
                Layout::TILE,
                std::ref(dev));

            const QsaIndexPrepConfig cfg{.eps = eps, .round_mean_bf16 = false};
            qsa_index_prep(
                ix_qk,
                q_norm,
                k_norm,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                pool_pos_t,
                pool_src_t,
                pooled_rows_t,
                tail_rows_t,
                ix_q16_out,
                tail_fused,
                pooled_fused,
                cfg,
                lr_t);

            // Compute exact host FP64 reference, then apply its written BF16 rows via ops::write_tile_rows onto
            // pooled_ref_dev (with identical poison bytes!) so untouched rows inside touched tiles are verified
            // bitwise!
            const auto ref = ref_qsa_index_prep(
                ix_qk_host,
                q_norm_host,
                k_norm_host,
                rope.cos_hi_host,
                rope.sin_hi_host,
                rope.cos_lo_host,
                rope.sin_lo_host,
                S,
                tbl.positions,
                tbl.pool_positions,
                tbl.pool_sources,
                tbl.pooled_rows,
                tbl.tail_rows,
                tail_init,
                pooled_num_rows,
                cfg,
                m_live);

            std::vector<bfloat16> ref_pooled_src(std::size_t{kQsaIndexPrepRows} * kQsaIndexPrepHeadDim, bfloat16(0.0f));
            std::vector<std::uint32_t> ref_pooled_ids(kQsaIndexPrepRows, skip_row);
            for (std::uint32_t r = 0; r < active; ++r) {
                const std::uint32_t dst_row = tbl.pooled_rows[r];
                if (dst_row < pooled_num_rows) {
                    ref_pooled_ids[r] = dst_row;
                    std::copy_n(
                        ref.pooled_written_bf16.begin() +
                            static_cast<std::ptrdiff_t>(std::size_t{dst_row} * kQsaIndexPrepHeadDim),
                        kQsaIndexPrepHeadDim,
                        ref_pooled_src.begin() + static_cast<std::ptrdiff_t>(std::size_t{r} * kQsaIndexPrepHeadDim));
                }
            }
            const Tensor ref_src_t = Tensor::from_vector(
                ref_pooled_src,
                TensorSpec(
                    ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}),
                    TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), kDram)),
                &dev);
            write_tile_rows(
                ref_src_t, upload_u32(dev, ref_pooled_ids, ttnn::Shape({kQsaIndexPrepRows})), pooled_ref_dev);

            check_ix_q16_rows(ix_q16_out.to_vector<bfloat16>(), ref.ix_q_bf16, active, 1U, name);
            check_fp32_bitwise(tail_fused.to_vector<float>(), ref.tail_state_after, name);
            check_u32_bitwise(host_words(pooled_fused), host_words(pooled_ref_dev), name);
        };

        using ttiom::models::qwen4::QsaRow;
        // 1. M_live = 1 closing 0 groups (with padded row poison).
        run_case("M1-close0", 1, 4, 1, {QsaRow{0, 0, 5}}, 3100, true);
        // 2. M_live = 2 closing 1 group (mixed tail_state[0,1] + raw_k[0,1]).
        run_case("M2-close1-mixed", 1, 4, 2, {QsaRow{0, 0, 6}, QsaRow{1, 0, 7}}, 3110, true);
        // 3. M_live = 3 closing 0 groups.
        run_case("M3-close0", 1, 4, 3, {QsaRow{0, 0, 4}, QsaRow{1, 0, 5}, QsaRow{2, 0, 6}}, 3120, true);
        // 4. M_live = 4 closing 1 group with T = 4 RBW wraparound:
        //    row 1 (p=7) reads tail_state[0] (p=4) & tail_state[1] (p=5), while row 2 (p=8) overwrites tail_state[0]
        //    and row 3 (p=9) overwrites tail_state[1] in the SAME step!
        run_case(
            "M4-close1-T4-RBW-wraparound",
            1,
            4,
            4,
            {QsaRow{0, 0, 6}, QsaRow{1, 0, 7}, QsaRow{2, 0, 8}, QsaRow{3, 0, 9}},
            3130,
            true);
        // 5. M_live = 4 closing 1 group from all 4 current-step raw_k[0..3] (no tail reads).
        run_case(
            "M4-close1-all-current",
            1,
            8,
            4,
            {QsaRow{0, 0, 4}, QsaRow{1, 0, 5}, QsaRow{2, 0, 6}, QsaRow{3, 0, 7}},
            3140,
            true);
        // 6. M_live = 4 closing 2 groups across 2 Sessions (different tile rows, poison on untouched rows).
        run_case(
            "M4-2sessions-close2",
            2,
            4,
            4,
            {QsaRow{0, 0, 6}, QsaRow{1, 0, 7}, QsaRow{2, 1, 10}, QsaRow{3, 1, 11}},
            3150,
            true);
        // 7. M_live = 8 (32-row path) closing 2 groups in the SAME 32-row tile + T=4 wraparound!
        run_case(
            "M8-same-tile-close2-RBW",
            1,
            4,
            8,
            {QsaRow{0, 0, 6},
             QsaRow{1, 0, 7},
             QsaRow{2, 0, 8},
             QsaRow{3, 0, 9},
             QsaRow{4, 0, 10},
             QsaRow{5, 0, 11},
             QsaRow{6, 0, 12},
             QsaRow{7, 0, 13}},
            3160,
            false);
        // 8. 4 Sessions (N = 4, mixed closing & non-closing, multi-tile jumps, untouched poison rows).
        run_case(
            "4sessions-mixed-close",
            4,
            8,
            32,
            {QsaRow{0, 0, 7},
             QsaRow{1, 0, 8},
             QsaRow{2, 1, 5},
             QsaRow{3, 2, 11},
             QsaRow{4, 3, 14},
             QsaRow{5, 3, 15},
             QsaRow{6, 3, 16}},
            3170,
            false);
    }

    TEST_CASE("K-core high closing count (>4 and >=17) and L1-resident K-core tables (2D/1D pool_sources)") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 128;
        constexpr float eps = 1e-6f;
        const RopeFixture rope = make_rope_fixture(dev, S);
        const auto q_norm_host = make_random_bf16(kQsaIndexPrepQWidth, 3501, 0.25f);
        const auto k_norm_host = make_random_bf16(kQsaIndexPrepHeadDim, 3502, 0.25f);
        const Tensor q_norm_dram = upload_bf16_norm(dev, q_norm_host, kQsaIndexPrepQWidth, kDram);
        const Tensor q_norm_l1 = upload_bf16_norm(dev, q_norm_host, kQsaIndexPrepQWidth, kL1);
        const Tensor k_norm_dram = upload_bf16_norm(dev, k_norm_host, kQsaIndexPrepHeadDim, kDram);
        const Tensor k_norm_l1 = upload_bf16_norm(dev, k_norm_host, kQsaIndexPrepHeadDim, kL1);

        auto run_k_case = [&](const char* name,
                              std::uint32_t sets,
                              std::uint32_t tail_slots,
                              std::optional<std::uint32_t> m_live_opt,
                              const std::vector<ttiom::models::qwen4::QsaRow>& qrows,
                              bool round_mean_bf16,
                              bool ps_2d,
                              bool use_l1,
                              bool check_unfused,
                              std::uint32_t seed) {
            CAPTURE(name);
            CAPTURE(round_mean_bf16);
            CAPTURE(ps_2d);
            CAPTURE(use_l1);
            const std::uint32_t tail_num_rows = sets * tail_slots;
            const std::uint32_t pooled_num_rows = sets * (S / 4U) + 32U;
            const std::uint32_t m_live = m_live_opt.value_or(kQsaIndexPrepRows);
            const std::uint32_t active = (m_live >= 1U && m_live <= 16U) ? m_live : kQsaIndexPrepRows;

            const auto tbl = ttiom::models::qwen4::qsa_tables_rows(
                qrows, kQsaIndexPrepRows, static_cast<int>(sets), S, static_cast<int>(tail_slots));
            const std::vector<float> ix_qk_host =
                make_random_floats(std::size_t{kQsaIndexPrepRows} * kQsaIndexPrepQKWidth, seed, 0.6f);
            std::vector<float> tail_init =
                make_random_floats(std::size_t{tail_num_rows} * kQsaIndexPrepHeadDim, seed + 1U, 0.55f);

            // Poison untouched tail_state rows with NaN/Inf bit patterns to prove they stay bitwise unchanged.
            std::vector<bool> tail_touched(tail_num_rows, false);
            for (std::uint32_t r = 0; r < active; ++r) {
                if (tbl.pooled_rows[r] < pooled_num_rows) {
                    for (std::uint32_t j = 0; j < 4U; ++j) {
                        const std::uint32_t s = tbl.pool_sources[std::size_t{r} * 4U + j];
                        if (s >= 32U && s - 32U < tail_num_rows) {
                            tail_touched[s - 32U] = true;
                        }
                    }
                }
                if (tbl.tail_rows[r] < tail_num_rows) {
                    tail_touched[tbl.tail_rows[r]] = true;
                }
            }
            for (std::uint32_t tr = 0; tr < tail_num_rows; ++tr) {
                if (!tail_touched[tr]) {
                    for (std::uint32_t d = 0; d < kQsaIndexPrepHeadDim; ++d) {
                        tail_init[std::size_t{tr} * kQsaIndexPrepHeadDim + d] =
                            std::bit_cast<float>((d & 1U) ? 0x7FC0'BEEFU : 0xFF80'0000U);
                    }
                }
            }

            const TensorSpec pooled_spec(
                ttnn::Shape({1, 1, pooled_num_rows, kQsaIndexPrepHeadDim}),
                TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), kDram));
            constexpr std::size_t kTileWords = 1088U / 4U;
            const std::size_t num_tiles = std::size_t{pooled_num_rows / 32U} * (kQsaIndexPrepHeadDim / 32U);
            std::vector<std::uint32_t> pooled_init_words(num_tiles * kTileWords);
            for (std::size_t i = 0; i < pooled_init_words.size(); ++i) {
                pooled_init_words[i] = 0xFF7F'0000U ^ static_cast<std::uint32_t>(i * 2654435761U + seed);
            }

            const TensorSpec tail_spec(
                ttnn::Shape({1, 1, tail_num_rows, kQsaIndexPrepHeadDim}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), kDram));
            Tensor tail_fused = Tensor::from_vector(tail_init, tail_spec, &dev);
            Tensor pooled_fused = Tensor(tt::tt_metal::HostBuffer(pooled_init_words), pooled_spec).to_device(&dev);
            Tensor pooled_ref_dev = Tensor(tt::tt_metal::HostBuffer(pooled_init_words), pooled_spec).to_device(&dev);

            const Tensor ix_qk = Tensor::from_vector(
                ix_qk_host,
                TensorSpec(
                    ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepQKWidth}),
                    TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
                &dev);

            const MemoryConfig& tbl_mc = use_l1 ? kL1 : kDram;
            const Tensor& q_norm = use_l1 ? q_norm_l1 : q_norm_dram;
            const Tensor& k_norm = use_l1 ? k_norm_l1 : k_norm_dram;
            const Tensor pos_t = upload_u32(
                dev,
                tbl.positions,
                use_l1 ? ttnn::Shape({kQsaIndexPrepRows}) : ttnn::Shape({1, kQsaIndexPrepRows}),
                tbl_mc);
            const Tensor pool_pos_t = upload_u32(
                dev,
                tbl.pool_positions,
                use_l1 ? ttnn::Shape({kQsaIndexPrepRows}) : ttnn::Shape({1, kQsaIndexPrepRows}),
                tbl_mc);
            const Tensor pool_src_t = upload_u32(
                dev,
                tbl.pool_sources,
                ps_2d ? ttnn::Shape({kQsaIndexPrepRows, 4}) : ttnn::Shape({kQsaIndexPrepRows * 4U}),
                tbl_mc);
            const Tensor pooled_rows_t = upload_u32(dev, tbl.pooled_rows, ttnn::Shape({kQsaIndexPrepRows}), tbl_mc);
            const Tensor tail_rows_t = upload_u32(dev, tbl.tail_rows, ttnn::Shape({kQsaIndexPrepRows}), tbl_mc);
            std::optional<Tensor> lr_t;
            if (m_live_opt.has_value()) {
                lr_t = upload_u32(dev, {*m_live_opt}, ttnn::Shape({1}), tbl_mc);
            }
            const Tensor ix_q16_out = ttnn::zeros(
                ttnn::Shape({1, kQsaIndexPrepHeads, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}),
                DataType::BFLOAT16,
                Layout::TILE,
                std::ref(dev));

            const QsaIndexPrepConfig cfg{.eps = eps, .round_mean_bf16 = round_mean_bf16};
            qsa_index_prep(
                ix_qk,
                q_norm,
                k_norm,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                pool_pos_t,
                pool_src_t,
                pooled_rows_t,
                tail_rows_t,
                ix_q16_out,
                tail_fused,
                pooled_fused,
                cfg,
                lr_t);

            const auto ref = ref_qsa_index_prep(
                ix_qk_host,
                q_norm_host,
                k_norm_host,
                rope.cos_hi_host,
                rope.sin_hi_host,
                rope.cos_lo_host,
                rope.sin_lo_host,
                S,
                tbl.positions,
                tbl.pool_positions,
                tbl.pool_sources,
                tbl.pooled_rows,
                tbl.tail_rows,
                tail_init,
                pooled_num_rows,
                cfg,
                m_live);

            std::vector<bfloat16> ref_pooled_src(std::size_t{kQsaIndexPrepRows} * kQsaIndexPrepHeadDim, bfloat16(0.0f));
            std::vector<std::uint32_t> ref_pooled_ids(kQsaIndexPrepRows, skip_row);
            for (std::uint32_t r = 0; r < active; ++r) {
                const std::uint32_t dst_row = tbl.pooled_rows[r];
                if (dst_row < pooled_num_rows) {
                    ref_pooled_ids[r] = dst_row;
                    std::copy_n(
                        ref.pooled_written_bf16.begin() +
                            static_cast<std::ptrdiff_t>(std::size_t{dst_row} * kQsaIndexPrepHeadDim),
                        kQsaIndexPrepHeadDim,
                        ref_pooled_src.begin() + static_cast<std::ptrdiff_t>(std::size_t{r} * kQsaIndexPrepHeadDim));
                }
            }
            const Tensor ref_src_t = Tensor::from_vector(
                ref_pooled_src,
                TensorSpec(
                    ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}),
                    TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), kDram)),
                &dev);
            write_tile_rows(
                ref_src_t, upload_u32(dev, ref_pooled_ids, ttnn::Shape({kQsaIndexPrepRows})), pooled_ref_dev);

            check_ix_q16_rows(ix_q16_out.to_vector<bfloat16>(), ref.ix_q_bf16, active, 1U, name);
            check_fp32_bitwise(tail_fused.to_vector<float>(), ref.tail_state_after, name);
            const auto pooled_got_words = host_words(pooled_fused);
            check_u32_bitwise(pooled_got_words, host_words(pooled_ref_dev), name);

            if (check_unfused) {
                Tensor tail_unfused = Tensor::from_vector(tail_init, tail_spec, &dev);
                Tensor pooled_unfused =
                    Tensor(tt::tt_metal::HostBuffer(pooled_init_words), pooled_spec).to_device(&dev);
                const Tensor pool_pos_dram = upload_u32(dev, tbl.pool_positions, ttnn::Shape({1, kQsaIndexPrepRows}));
                const Tensor pooled_rows_dram = upload_u32(dev, tbl.pooled_rows, ttnn::Shape({kQsaIndexPrepRows}));
                const Tensor tail_rows_dram = upload_u32(dev, tbl.tail_rows, ttnn::Shape({kQsaIndexPrepRows}));
                unfused_k_pool_and_tail(
                    dev,
                    ix_qk,
                    k_norm_dram,
                    rope,
                    tbl.pool_sources,
                    pool_pos_dram,
                    pooled_rows_dram,
                    tail_rows_dram,
                    tail_unfused,
                    pooled_unfused,
                    cfg);
                check_fp32_bitwise(tail_fused.to_vector<float>(), tail_unfused.to_vector<float>(), name);
                check_u32_bitwise(pooled_got_words, host_words(pooled_unfused), name);
            }
        };

        using ttiom::models::qwen4::QsaRow;

        // A. 32-row Verify Window closing 8 groups (closing_count = 8 > 4, k_live_fast == false, T=4 RBW wraparound),
        //    covering both round_mean_bf16 = false and true.
        std::vector<QsaRow> verify32_rows;
        verify32_rows.reserve(32);
        for (std::uint32_t r = 0; r < 32U; ++r) {
            verify32_rows.push_back(QsaRow{.row = static_cast<int>(r), .session = 0, .pos = 6 + static_cast<int>(r)});
        }
        run_k_case("verify32-close8-fp32mean", 1, 4, 32U, verify32_rows, false, true, false, true, 3600);
        run_k_case("verify32-close8-bf16mean", 1, 4, std::nullopt, verify32_rows, true, false, false, true, 3610);

        // B. Multi-session step closing 20 groups (closing_count = 20 >= 17, exercising c >= 16 Face 2-3 indexing,
        //    non-zero closing_orig[0] = 1, tile-row jumps and shared tile rows), across round_mean_bf16 = false/true,
        //    2D [32, 4] and 1D [128] pool_sources, and DRAM vs L1-resident K-core tables.
        std::vector<QsaRow> close20_rows;
        close20_rows.reserve(24);
        int next_row = 0;
        // Interleave 4 non-closing rows (sessions 20..23) so closing_orig[0] > 0 and closing_orig[c] != c.
        for (int u = 0; u < 20; ++u) {
            if (u % 5 == 0) {
                const int nc_session = 20 + (u / 5);
                close20_rows.push_back(QsaRow{.row = next_row++, .session = nc_session, .pos = 4 + (u / 5)});
            }
            // Closing position p % 4 == 3, spanning both upper (<16) and lower (>=16) halves of each 32-row tile.
            const std::int64_t pos = 7 + 4 * static_cast<std::int64_t>((u * 3) % 28);
            close20_rows.push_back(QsaRow{.row = next_row++, .session = u, .pos = pos});
        }
        run_k_case("close20-dram-2d-fp32mean", 24, 4, 32U, close20_rows, false, true, false, true, 3620);
        run_k_case("close20-dram-1d-bf16mean", 24, 4, std::nullopt, close20_rows, true, false, false, true, 3630);
        run_k_case("close20-l1-2d-fp32mean", 24, 4, 32U, close20_rows, false, true, true, false, 3640);
        run_k_case("close20-l1-1d-bf16mean", 24, 4, std::nullopt, close20_rows, true, false, true, false, 3650);

        // C. L1-resident K-core tables on fast path (closing_count = 2 <= 4, M_live = 4) with non-zero closing_orig
        //    for both 2D [32, 4] (16-B L1 alignment) and 1D [128] pool_sources.
        const std::vector<QsaRow> l1_fast_rows = {QsaRow{0, 0, 6}, QsaRow{1, 0, 7}, QsaRow{2, 1, 10}, QsaRow{3, 1, 11}};
        run_k_case("l1-fast-close2-2d", 2, 4, 4U, l1_fast_rows, false, true, true, false, 3660);
        run_k_case("l1-fast-close2-1d", 2, 4, 4U, l1_fast_rows, true, false, true, false, 3670);
    }

    TEST_CASE("trace replay: single trace across all 4 phases and M_live = 1..4, 8, 32, plus omitted live_rows") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 128;
        constexpr std::uint32_t kTailSlots = 4;
        constexpr std::uint32_t kPooledRows = S / 4U + 32U;
        constexpr float eps = 1e-6f;
        const QsaIndexPrepConfig cfg{.eps = eps, .round_mean_bf16 = false};

        const RopeFixture rope = make_rope_fixture(dev, S);
        const auto q_norm_host = make_random_bf16(kQsaIndexPrepQWidth, 4001, 0.25f);
        const auto k_norm_host = make_random_bf16(kQsaIndexPrepHeadDim, 4002, 0.25f);
        const Tensor q_norm = upload_bf16_norm(dev, q_norm_host, kQsaIndexPrepQWidth);
        const Tensor k_norm = upload_bf16_norm(dev, k_norm_host, kQsaIndexPrepHeadDim);

        const TensorSpec ix_qk_spec(
            ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepQKWidth}),
            TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram));
        const TensorSpec u32_1x32(
            ttnn::Shape({1, kQsaIndexPrepRows}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), kDram));
        const TensorSpec u32_32(
            ttnn::Shape({kQsaIndexPrepRows}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), kDram));
        const TensorSpec u32_32x4(
            ttnn::Shape({kQsaIndexPrepRows, 4}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), kDram));
        const TensorSpec u32_1(ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), kDram));
        const TensorSpec tail_spec(
            ttnn::Shape({1, 1, kTailSlots, kQsaIndexPrepHeadDim}),
            TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), kDram));
        const TensorSpec pooled_spec(
            ttnn::Shape({1, 1, kPooledRows, kQsaIndexPrepHeadDim}),
            TensorLayout(DataType::BFLOAT8_B, PageConfig(Layout::TILE), kDram));

        // 1. Single trace with live_rows_table replayed across p % 4 = 0,1,2,3 and M_live = 1,2,3,4,8,32.
        {
            std::vector<float> tail_host =
                make_random_floats(std::size_t{kTailSlots} * kQsaIndexPrepHeadDim, 4010, 0.5f);
            constexpr std::size_t kTileWords = 1088U / 4U;
            const std::size_t num_tiles = std::size_t{kPooledRows / 32U} * (kQsaIndexPrepHeadDim / 32U);
            std::vector<std::uint32_t> pooled_poison(num_tiles * kTileWords);
            for (std::size_t i = 0; i < pooled_poison.size(); ++i) {
                pooled_poison[i] = 0xAA55'0000U ^ static_cast<std::uint32_t>(i * 1103515245U + 4020U);
            }

            Tensor ix_qk = ttnn::zeros(
                ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepQKWidth}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev));
            Tensor pos_t = upload_u32(dev, std::vector<std::uint32_t>(kQsaIndexPrepRows, 0U), ttnn::Shape({1, 32}));
            Tensor pool_pos_t =
                upload_u32(dev, std::vector<std::uint32_t>(kQsaIndexPrepRows, 0U), ttnn::Shape({1, 32}));
            Tensor pool_src_t =
                upload_u32(dev, std::vector<std::uint32_t>(kQsaIndexPrepRows * 4U, skip_row), ttnn::Shape({32, 4}));
            Tensor pooled_rows_t =
                upload_u32(dev, std::vector<std::uint32_t>(kQsaIndexPrepRows, skip_row), ttnn::Shape({32}));
            Tensor tail_rows_t =
                upload_u32(dev, std::vector<std::uint32_t>(kQsaIndexPrepRows, skip_row), ttnn::Shape({32}));
            Tensor lr_t = upload_u32(dev, {1U}, ttnn::Shape({1}));
            Tensor ix_q16_out = ttnn::zeros(
                ttnn::Shape({1, kQsaIndexPrepHeads, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}),
                DataType::BFLOAT16,
                Layout::TILE,
                std::ref(dev));
            Tensor tail_state = Tensor::from_vector(tail_host, tail_spec, &dev);
            Tensor pooled_state = Tensor(tt::tt_metal::HostBuffer(pooled_poison), pooled_spec).to_device(&dev);
            Tensor pooled_oracle = Tensor(tt::tt_metal::HostBuffer(pooled_poison), pooled_spec).to_device(&dev);
            const TensorSpec ref_src_spec(
                ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}),
                TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), kDram));
            Tensor ref_src_t = ttnn::zeros(
                ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}),
                DataType::BFLOAT16,
                Layout::ROW_MAJOR,
                std::ref(dev));

            // Warmup compile (all skip_row so state is untouched).
            qsa_index_prep(
                ix_qk,
                q_norm,
                k_norm,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                pool_pos_t,
                pool_src_t,
                pooled_rows_t,
                tail_rows_t,
                ix_q16_out,
                tail_state,
                pooled_state,
                cfg,
                lr_t);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            qsa_index_prep(
                ix_qk,
                q_norm,
                k_norm,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                pool_pos_t,
                pool_src_t,
                pooled_rows_t,
                tail_rows_t,
                ix_q16_out,
                tail_state,
                pooled_state,
                cfg,
                lr_t);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

            struct ReplayStep {
                const char* label;
                std::uint32_t m_live;
                std::int64_t start_pos;
                std::uint32_t count;
                bool expect_closing;
            };
            const std::array<ReplayStep, 10> steps = {{
                {"p=4 (phase 0, M=1, non-closing)", 1, 4, 1, false},
                {"p=5 (phase 1, M=1, non-closing)", 1, 5, 1, false},
                {"p=6 (phase 2, M=1, non-closing)", 1, 6, 1, false},
                {"p=7 (phase 3, M=1, closing)", 1, 7, 1, true},
                {"p=8..9 (M=2, non-closing)", 2, 8, 2, false},
                {"p=10..12 (M=3, closing)", 3, 10, 3, true},
                {"p=13..16 (M=4, closing + T4 RBW)", 4, 13, 4, true},
                {"p=17..24 (M=8 > 4, closing 2)", 8, 17, 8, true},
                {"p=25..31 (M=32, closing 2)", 32, 25, 7, true},
                {"p=32..63 (M=32, closing 8, k_live_fast=false)", 32, 32, 32, true},
            }};

            std::vector<std::uint32_t> prev_pooled_words = host_words(pooled_state);
            for (std::size_t si = 0; si < steps.size(); ++si) {
                const auto& rs = steps[si];
                CAPTURE(rs.label);
                std::vector<ttiom::models::qwen4::QsaRow> qrows;
                for (std::uint32_t r = 0; r < rs.count; ++r) {
                    qrows.push_back(ttiom::models::qwen4::QsaRow{
                        .row = static_cast<int>(r), .session = 0, .pos = rs.start_pos + static_cast<std::int64_t>(r)});
                }
                const auto tbl =
                    ttiom::models::qwen4::qsa_tables_rows(qrows, kQsaIndexPrepRows, 1, S, static_cast<int>(kTailSlots));
                const auto ix_qk_host = make_random_floats(
                    std::size_t{kQsaIndexPrepRows} * kQsaIndexPrepQKWidth,
                    4100U + static_cast<std::uint32_t>(si),
                    0.6f);

                ttnn::copy_to_device(Tensor::from_vector(ix_qk_host, ix_qk_spec), ix_qk, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(tbl.positions, u32_1x32), pos_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(tbl.pool_positions, u32_1x32), pool_pos_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(tbl.pool_sources, u32_32x4), pool_src_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(tbl.pooled_rows, u32_32), pooled_rows_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(tbl.tail_rows, u32_32), tail_rows_t, ttnn::QueueId(0));
                ttnn::copy_to_device(
                    Tensor::from_vector(std::vector<std::uint32_t>{rs.m_live}, u32_1), lr_t, ttnn::QueueId(0));

                ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);

                const auto ref = ref_qsa_index_prep(
                    ix_qk_host,
                    q_norm_host,
                    k_norm_host,
                    rope.cos_hi_host,
                    rope.sin_hi_host,
                    rope.cos_lo_host,
                    rope.sin_lo_host,
                    S,
                    tbl.positions,
                    tbl.pool_positions,
                    tbl.pool_sources,
                    tbl.pooled_rows,
                    tbl.tail_rows,
                    tail_host,
                    kPooledRows,
                    cfg,
                    rs.m_live);
                tail_host = ref.tail_state_after;

                const std::uint32_t active = (rs.m_live >= 1U && rs.m_live <= 16U) ? rs.m_live : kQsaIndexPrepRows;
                check_ix_q16_rows(ix_q16_out.to_vector<bfloat16>(), ref.ix_q_bf16, active, 1U, rs.label);
                check_fp32_bitwise(tail_state.to_vector<float>(), tail_host, rs.label);

                const auto cur_pooled_words = host_words(pooled_state);
                if (!rs.expect_closing) {
                    // Non-closing step: pooled_state must be 100% bitwise untouched!
                    check_u32_bitwise(cur_pooled_words, prev_pooled_words, rs.label);
                } else {
                    std::vector<bfloat16> ref_src(
                        std::size_t{kQsaIndexPrepRows} * kQsaIndexPrepHeadDim, bfloat16(0.0f));
                    for (std::uint32_t r = 0; r < active; ++r) {
                        const std::uint32_t dst_row = tbl.pooled_rows[r];
                        if (dst_row < kPooledRows) {
                            std::copy_n(
                                ref.pooled_written_bf16.begin() +
                                    static_cast<std::ptrdiff_t>(std::size_t{dst_row} * kQsaIndexPrepHeadDim),
                                kQsaIndexPrepHeadDim,
                                ref_src.begin() + static_cast<std::ptrdiff_t>(std::size_t{r} * kQsaIndexPrepHeadDim));
                        }
                    }
                    ttnn::copy_to_device(Tensor::from_vector(ref_src, ref_src_spec), ref_src_t, ttnn::QueueId(0));
                    write_tile_rows(ref_src_t, pooled_rows_t, pooled_oracle);
                    check_u32_bitwise(cur_pooled_words, host_words(pooled_oracle), rs.label);
                }
                prev_pooled_words = cur_pooled_words;
            }
            ttnn::operations::trace::release_trace(&dev, tid);
        }

        // 2. Separate trace with live_rows_table = std::nullopt across non-closing, closing, and 20-group closing
        //    (k_live_fast == false, c >= 16 Face 2-3 indexing).
        {
            constexpr std::uint32_t kSets2 = 24;
            constexpr std::uint32_t kTailRows2 = kSets2 * kTailSlots;
            constexpr std::uint32_t kPooledRows2 = kSets2 * (S / 4U) + 32U;
            const TensorSpec tail_spec2(
                ttnn::Shape({1, 1, kTailRows2, kQsaIndexPrepHeadDim}),
                TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), kDram));

            std::vector<float> tail_host =
                make_random_floats(std::size_t{kTailRows2} * kQsaIndexPrepHeadDim, 4210, 0.5f);
            std::vector<bfloat16> pooled_host =
                make_random_bf16(std::size_t{kPooledRows2} * kQsaIndexPrepHeadDim, 4220, 0.4f);
            std::vector<std::uint32_t> pooled_pages_ref;

            Tensor ix_qk = ttnn::zeros(
                ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepQKWidth}),
                DataType::FLOAT32,
                Layout::TILE,
                std::ref(dev));
            Tensor pos_t = upload_u32(dev, std::vector<std::uint32_t>(kQsaIndexPrepRows, 0U), ttnn::Shape({1, 32}));
            Tensor pool_pos_t =
                upload_u32(dev, std::vector<std::uint32_t>(kQsaIndexPrepRows, 0U), ttnn::Shape({1, 32}));
            Tensor pool_src_t =
                upload_u32(dev, std::vector<std::uint32_t>(kQsaIndexPrepRows * 4U, skip_row), ttnn::Shape({32, 4}));
            Tensor pooled_rows_t =
                upload_u32(dev, std::vector<std::uint32_t>(kQsaIndexPrepRows, skip_row), ttnn::Shape({32}));
            Tensor tail_rows_t =
                upload_u32(dev, std::vector<std::uint32_t>(kQsaIndexPrepRows, skip_row), ttnn::Shape({32}));
            Tensor ix_q16_out = ttnn::zeros(
                ttnn::Shape({1, kQsaIndexPrepHeads, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}),
                DataType::BFLOAT16,
                Layout::TILE,
                std::ref(dev));
            Tensor tail_state = Tensor::from_vector(tail_host, tail_spec2, &dev);
            Tensor pooled_state = make_bfp8_tensor(dev, kPooledRows2, pooled_host, pooled_pages_ref);

            qsa_index_prep(
                ix_qk,
                q_norm,
                k_norm,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                pool_pos_t,
                pool_src_t,
                pooled_rows_t,
                tail_rows_t,
                ix_q16_out,
                tail_state,
                pooled_state,
                cfg,
                std::nullopt);
            tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0));

            const auto tid = ttnn::operations::trace::begin_trace_capture(&dev, ttnn::QueueId(0));
            qsa_index_prep(
                ix_qk,
                q_norm,
                k_norm,
                rope.cos_hi,
                rope.sin_hi,
                rope.cos_lo,
                rope.sin_lo,
                pos_t,
                pool_pos_t,
                pool_src_t,
                pooled_rows_t,
                tail_rows_t,
                ix_q16_out,
                tail_state,
                pooled_state,
                cfg,
                std::nullopt);
            ttnn::operations::trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));

            using ttiom::models::qwen4::QsaRow;
            std::vector<std::pair<const char*, std::vector<QsaRow>>> nullopt_steps = {
                {"nullopt trace p=4", {QsaRow{0, 0, 4}}},
                {"nullopt trace p=5", {QsaRow{0, 0, 5}}},
                {"nullopt trace p=6", {QsaRow{0, 0, 6}}},
                {"nullopt trace p=7", {QsaRow{0, 0, 7}}},
            };
            std::vector<QsaRow> close20_trace_rows;
            close20_trace_rows.reserve(24);
            int next_row = 0;
            for (int u = 0; u < 20; ++u) {
                if (u % 5 == 0) {
                    close20_trace_rows.push_back(QsaRow{next_row++, 20 + (u / 5), 4 + (u / 5)});
                }
                close20_trace_rows.push_back(QsaRow{next_row++, u, 11 + 4 * ((u * 3) % 27)});
            }
            nullopt_steps.emplace_back("nullopt trace close20 (c>=16)", std::move(close20_trace_rows));

            for (std::size_t si = 0; si < nullopt_steps.size(); ++si) {
                const auto& [label, qrows] = nullopt_steps[si];
                CAPTURE(label);
                const auto tbl = ttiom::models::qwen4::qsa_tables_rows(
                    qrows, kQsaIndexPrepRows, static_cast<int>(kSets2), S, static_cast<int>(kTailSlots));
                const auto ix_qk_host = make_random_floats(
                    std::size_t{kQsaIndexPrepRows} * kQsaIndexPrepQKWidth,
                    4300U + static_cast<std::uint32_t>(si),
                    0.6f);
                ttnn::copy_to_device(Tensor::from_vector(ix_qk_host, ix_qk_spec), ix_qk, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(tbl.positions, u32_1x32), pos_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(tbl.pool_positions, u32_1x32), pool_pos_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(tbl.pool_sources, u32_32x4), pool_src_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(tbl.pooled_rows, u32_32), pooled_rows_t, ttnn::QueueId(0));
                ttnn::copy_to_device(Tensor::from_vector(tbl.tail_rows, u32_32), tail_rows_t, ttnn::QueueId(0));
                ttnn::operations::trace::execute_trace(&dev, tid, ttnn::QueueId(0), /*blocking=*/true);

                const auto ref = ref_qsa_index_prep(
                    ix_qk_host,
                    q_norm_host,
                    k_norm_host,
                    rope.cos_hi_host,
                    rope.sin_hi_host,
                    rope.cos_lo_host,
                    rope.sin_lo_host,
                    S,
                    tbl.positions,
                    tbl.pool_positions,
                    tbl.pool_sources,
                    tbl.pooled_rows,
                    tbl.tail_rows,
                    tail_host,
                    kPooledRows2,
                    cfg,
                    32U);
                tail_host = ref.tail_state_after;
                apply_bfp8_rows(pooled_pages_ref, pooled_host, ref.pooled_written_bf16, ref.pooled_row_written);

                check_ix_q16_rows(ix_q16_out.to_vector<bfloat16>(), ref.ix_q_bf16, 32U, 1U, label);
                check_fp32_bitwise(tail_state.to_vector<float>(), tail_host, label);
                check_u32_bitwise(host_words(pooled_state), pooled_pages_ref, label);
            }
            ttnn::operations::trace::release_trace(&dev, tid);
        }
    }

    TEST_CASE("zero-alloc and single program cache hit across fresh buffer addresses and dynamic S/N") {
        auto& dev = ttiom::test::dense::device();
        constexpr float eps = 1e-6f;
        const QsaIndexPrepConfig cfg{.eps = eps, .round_mean_bf16 = false};

        auto make_bundle = [&](std::uint32_t seq_len,
                               std::uint32_t sets,
                               std::uint32_t tail_slots,
                               std::uint32_t pooled_rows,
                               int session,
                               std::int64_t pos,
                               std::uint32_t seed) {
            struct Bundle {
                RopeFixture rope;
                std::vector<float> ix_qk_host, tail_init;
                std::vector<bfloat16> q_norm_host, k_norm_host, pooled_host;
                std::vector<std::uint32_t> pooled_pages;
                ttiom::models::qwen4::QsaTables tbl;
                Tensor ix_qk, q_norm, k_norm, pos, pool_pos, pool_src, pooled_rows_t, tail_rows_t, lr, q_out, tail_s,
                    pooled_s;
            };
            const std::uint32_t tail_rows = sets * tail_slots;
            Bundle b;
            b.rope = make_rope_fixture(dev, seq_len);
            b.ix_qk_host = make_random_floats(std::size_t{kQsaIndexPrepRows} * kQsaIndexPrepQKWidth, seed, 0.5f);
            b.q_norm_host = make_random_bf16(kQsaIndexPrepQWidth, seed + 1U, 0.25f);
            b.k_norm_host = make_random_bf16(kQsaIndexPrepHeadDim, seed + 2U, 0.25f);
            b.tail_init = make_random_floats(std::size_t{tail_rows} * kQsaIndexPrepHeadDim, seed + 3U, 0.5f);
            b.pooled_host = make_random_bf16(std::size_t{pooled_rows} * kQsaIndexPrepHeadDim, seed + 4U, 0.4f);

            const std::array<ttiom::models::qwen4::QsaRow, 1> qrows = {
                ttiom::models::qwen4::QsaRow{.row = 0, .session = session, .pos = pos}};
            b.tbl = ttiom::models::qwen4::qsa_tables_rows(
                qrows, kQsaIndexPrepRows, static_cast<int>(sets), seq_len, static_cast<int>(tail_slots));

            b.ix_qk = Tensor::from_vector(
                b.ix_qk_host,
                TensorSpec(
                    ttnn::Shape({1, 1, kQsaIndexPrepRows, kQsaIndexPrepQKWidth}),
                    TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)),
                &dev);
            b.q_norm = upload_bf16_norm(dev, b.q_norm_host, kQsaIndexPrepQWidth);
            b.k_norm = upload_bf16_norm(dev, b.k_norm_host, kQsaIndexPrepHeadDim);
            b.pos = upload_u32(dev, b.tbl.positions, ttnn::Shape({1, kQsaIndexPrepRows}));
            b.pool_pos = upload_u32(dev, b.tbl.pool_positions, ttnn::Shape({1, kQsaIndexPrepRows}));
            b.pool_src = upload_u32(dev, b.tbl.pool_sources, ttnn::Shape({kQsaIndexPrepRows, 4}));
            b.pooled_rows_t = upload_u32(dev, b.tbl.pooled_rows, ttnn::Shape({kQsaIndexPrepRows}));
            b.tail_rows_t = upload_u32(dev, b.tbl.tail_rows, ttnn::Shape({kQsaIndexPrepRows}));
            b.lr = upload_u32(dev, {1U}, ttnn::Shape({1}));
            b.q_out = ttnn::zeros(
                ttnn::Shape({1, kQsaIndexPrepHeads, kQsaIndexPrepRows, kQsaIndexPrepHeadDim}),
                DataType::BFLOAT16,
                Layout::TILE,
                std::ref(dev));
            b.tail_s = Tensor::from_vector(
                b.tail_init,
                TensorSpec(
                    ttnn::Shape({1, 1, tail_rows, kQsaIndexPrepHeadDim}),
                    TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), kDram)),
                &dev);
            b.pooled_s = make_bfp8_tensor(dev, pooled_rows, b.pooled_host, b.pooled_pages);
            return b;
        };

        // First bundle: warmup + zero-allocation check (S = 128, tail_rows = 4, pooled_rows = 64).
        auto b1 = make_bundle(128, 1, 4, 64, 0, 7, 5000);
        qsa_index_prep(
            b1.ix_qk,
            b1.q_norm,
            b1.k_norm,
            b1.rope.cos_hi,
            b1.rope.sin_hi,
            b1.rope.cos_lo,
            b1.rope.sin_lo,
            b1.pos,
            b1.pool_pos,
            b1.pool_src,
            b1.pooled_rows_t,
            b1.tail_rows_t,
            b1.q_out,
            b1.tail_s,
            b1.pooled_s,
            cfg,
            b1.lr);
        tt::tt_metal::distributed::Synchronize(&dev, std::nullopt);

        const std::size_t entries_after_first = dev.get_program_cache().num_entries();
        const auto& alloc = dev.allocator();
        const std::size_t dram_before = alloc->get_statistics(BufferType::DRAM).total_allocated_bytes;
        const std::size_t l1_before = alloc->get_statistics(BufferType::L1).total_allocated_bytes;
        for (int i = 0; i < 32; ++i) {
            qsa_index_prep(
                b1.ix_qk,
                b1.q_norm,
                b1.k_norm,
                b1.rope.cos_hi,
                b1.rope.sin_hi,
                b1.rope.cos_lo,
                b1.rope.sin_lo,
                b1.pos,
                b1.pool_pos,
                b1.pool_src,
                b1.pooled_rows_t,
                b1.tail_rows_t,
                b1.q_out,
                b1.tail_s,
                b1.pooled_s,
                cfg,
                b1.lr);
        }
        tt::tt_metal::distributed::Synchronize(&dev, std::nullopt);
        CHECK(alloc->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_before);
        CHECK(alloc->get_statistics(BufferType::L1).total_allocated_bytes == l1_before);
        CHECK(dev.get_program_cache().num_entries() == entries_after_first);

        // Second bundle with fresh buffer addresses AND larger S = 256, tail_rows = 16 (sets = 2, T = 8),
        // pooled_rows = 160, using indices strictly beyond b1's bounds (pos = 199 >= 128, tail_row = 15 >= 4,
        // pooled_row = 113 >= 64) to prove override_runtime_arguments updates every scalar bound on cache hits.
        auto b2 = make_bundle(256, 2, 8, 160, 1, 199, 5100);
        REQUIRE(b2.tbl.positions[0] >= 128U);
        REQUIRE(b2.tbl.pool_positions[0] >= 128U);
        REQUIRE(b2.tbl.tail_rows[0] >= 4U);
        REQUIRE(b2.tbl.pooled_rows[0] >= 64U);
        qsa_index_prep(
            b2.ix_qk,
            b2.q_norm,
            b2.k_norm,
            b2.rope.cos_hi,
            b2.rope.sin_hi,
            b2.rope.cos_lo,
            b2.rope.sin_lo,
            b2.pos,
            b2.pool_pos,
            b2.pool_src,
            b2.pooled_rows_t,
            b2.tail_rows_t,
            b2.q_out,
            b2.tail_s,
            b2.pooled_s,
            cfg,
            b2.lr);
        tt::tt_metal::distributed::Synchronize(&dev, std::nullopt);
        CHECK(dev.get_program_cache().num_entries() == entries_after_first);

        const auto ref2 = ref_qsa_index_prep(
            b2.ix_qk_host,
            b2.q_norm_host,
            b2.k_norm_host,
            b2.rope.cos_hi_host,
            b2.rope.sin_hi_host,
            b2.rope.cos_lo_host,
            b2.rope.sin_lo_host,
            256,
            b2.tbl.positions,
            b2.tbl.pool_positions,
            b2.tbl.pool_sources,
            b2.tbl.pooled_rows,
            b2.tbl.tail_rows,
            b2.tail_init,
            160,
            cfg,
            1U);
        apply_bfp8_rows(b2.pooled_pages, b2.pooled_host, ref2.pooled_written_bf16, ref2.pooled_row_written);
        check_ix_q16_rows(b2.q_out.to_vector<bfloat16>(), ref2.ix_q_bf16, 1U, 1U, "cache-hit b2 Q");
        check_fp32_bitwise(b2.tail_s.to_vector<float>(), ref2.tail_state_after, "cache-hit b2 tail");
        check_u32_bitwise(host_words(b2.pooled_s), b2.pooled_pages, "cache-hit b2 pooled");
    }

    TEST_CASE(
        "validation: device op rejects invalid shapes, dtypes, layouts, non-BFP8 pooled_state, and pool_sources") {
        auto& dev = ttiom::test::dense::device();
        constexpr std::uint32_t S = 128;
        const RopeFixture rope = make_rope_fixture(dev, S);

        const Tensor ix_qk =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 640}), DataType::FLOAT32, Layout::TILE, std::ref(dev), kDram);
        const Tensor q_norm = ttnn::zeros(ttnn::Shape({1, 512}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor k_norm = ttnn::zeros(ttnn::Shape({1, 128}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor pos = ttnn::zeros(ttnn::Shape({1, 32}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor pool_pos = ttnn::zeros(ttnn::Shape({1, 32}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor pool_src = ttnn::zeros(ttnn::Shape({32, 4}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor pooled_rows = ttnn::zeros(ttnn::Shape({32}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor tail_rows = ttnn::zeros(ttnn::Shape({32}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor q_out = ttnn::zeros(ttnn::Shape({1, 4, 32, 128}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        const Tensor tail_s =
            ttnn::zeros(ttnn::Shape({1, 1, 4, 128}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        const Tensor pooled_s =
            ttnn::zeros(ttnn::Shape({1, 1, 64, 128}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev));

        // Bad ix_qk dtype/shape/layout.
        const Tensor bf16_qk =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 640}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_index_prep(
                    bf16_qk,
                    q_norm,
                    k_norm,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    pool_pos,
                    pool_src,
                    pooled_rows,
                    tail_rows,
                    q_out,
                    tail_s,
                    pooled_s);
            },
            "ix_qk");
        const Tensor rm_qk =
            ttnn::zeros(ttnn::Shape({1, 1, 32, 640}), DataType::FLOAT32, Layout::ROW_MAJOR, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_index_prep(
                    rm_qk,
                    q_norm,
                    k_norm,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    pool_pos,
                    pool_src,
                    pooled_rows,
                    tail_rows,
                    q_out,
                    tail_s,
                    pooled_s);
            },
            "ix_qk");

        // Non-BFLOAT8_B pooled_state (BF16 and FP32).
        const Tensor bf16_pooled =
            ttnn::zeros(ttnn::Shape({1, 1, 64, 128}), DataType::BFLOAT16, Layout::TILE, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_index_prep(
                    ix_qk,
                    q_norm,
                    k_norm,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    pool_pos,
                    pool_src,
                    pooled_rows,
                    tail_rows,
                    q_out,
                    tail_s,
                    bf16_pooled);
            },
            "pooled_state");
        const Tensor fp32_pooled =
            ttnn::zeros(ttnn::Shape({1, 1, 64, 128}), DataType::FLOAT32, Layout::TILE, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_index_prep(
                    ix_qk,
                    q_norm,
                    k_norm,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    pool_pos,
                    pool_src,
                    pooled_rows,
                    tail_rows,
                    q_out,
                    tail_s,
                    fp32_pooled);
            },
            "pooled_state");

        // Invalid pool_sources (bad shape, bad dtype, bad layout, sharded).
        const Tensor bad_ps_shape =
            ttnn::zeros(ttnn::Shape({32, 2}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_index_prep(
                    ix_qk,
                    q_norm,
                    k_norm,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    pool_pos,
                    bad_ps_shape,
                    pooled_rows,
                    tail_rows,
                    q_out,
                    tail_s,
                    pooled_s);
            },
            "pool_sources");
        const Tensor bad_ps_dtype =
            ttnn::zeros(ttnn::Shape({32, 4}), DataType::INT32, Layout::ROW_MAJOR, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_index_prep(
                    ix_qk,
                    q_norm,
                    k_norm,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    pool_pos,
                    bad_ps_dtype,
                    pooled_rows,
                    tail_rows,
                    q_out,
                    tail_s,
                    pooled_s);
            },
            "pool_sources");
        const Tensor bad_ps_layout = ttnn::zeros(ttnn::Shape({32, 32}), DataType::UINT32, Layout::TILE, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_index_prep(
                    ix_qk,
                    q_norm,
                    k_norm,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    pool_pos,
                    bad_ps_layout,
                    pooled_rows,
                    tail_rows,
                    q_out,
                    tail_s,
                    pooled_s);
            },
            "pool_sources");

        // Invalid live_rows_table, eps, and aliasing.
        const Tensor bad_lr = ttnn::zeros(ttnn::Shape({2}), DataType::UINT32, Layout::ROW_MAJOR, std::ref(dev));
        expect_invalid(
            [&] {
                qsa_index_prep(
                    ix_qk,
                    q_norm,
                    k_norm,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    pool_pos,
                    pool_src,
                    pooled_rows,
                    tail_rows,
                    q_out,
                    tail_s,
                    pooled_s,
                    {},
                    bad_lr);
            },
            "live_rows_table");
        expect_invalid(
            [&] {
                qsa_index_prep(
                    ix_qk,
                    q_norm,
                    k_norm,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    pool_pos,
                    pool_src,
                    pooled_rows,
                    tail_rows,
                    q_out,
                    tail_s,
                    pooled_s,
                    QsaIndexPrepConfig{.eps = 0.0f});
            },
            "eps");
        expect_invalid(
            [&] {
                qsa_index_prep(
                    ix_qk,
                    q_norm,
                    k_norm,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    pool_pos,
                    pool_src,
                    pooled_rows,
                    tail_rows,
                    q_out,
                    ix_qk,
                    pooled_s);
            },
            "tail_state");

        // Host tensors must throw std::invalid_argument naming the offending parameter (not TT_FATAL).
        const Tensor host_qk = Tensor::from_vector(
            std::vector<float>(std::size_t{32} * 640, 0.0f),
            TensorSpec(ttnn::Shape({1, 1, 32, 640}), TensorLayout(DataType::FLOAT32, PageConfig(Layout::TILE), kDram)));
        expect_invalid(
            [&] {
                qsa_index_prep(
                    host_qk,
                    q_norm,
                    k_norm,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    pool_pos,
                    pool_src,
                    pooled_rows,
                    tail_rows,
                    q_out,
                    tail_s,
                    pooled_s);
            },
            "ix_qk");
        const Tensor host_pos = Tensor::from_vector(
            std::vector<std::uint32_t>(32, 0U),
            TensorSpec(ttnn::Shape({1, 32}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), kDram)));
        expect_invalid(
            [&] {
                qsa_index_prep(
                    ix_qk,
                    q_norm,
                    k_norm,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    host_pos,
                    pool_pos,
                    pool_src,
                    pooled_rows,
                    tail_rows,
                    q_out,
                    tail_s,
                    pooled_s);
            },
            "positions");
        const Tensor host_lr = Tensor::from_vector(
            std::vector<std::uint32_t>{1U},
            TensorSpec(ttnn::Shape({1}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), kDram)));
        expect_invalid(
            [&] {
                qsa_index_prep(
                    ix_qk,
                    q_norm,
                    k_norm,
                    rope.cos_hi,
                    rope.sin_hi,
                    rope.cos_lo,
                    rope.sin_lo,
                    pos,
                    pool_pos,
                    pool_src,
                    pooled_rows,
                    tail_rows,
                    q_out,
                    tail_s,
                    pooled_s,
                    {},
                    host_lr);
            },
            "live_rows_table");
    }
}
