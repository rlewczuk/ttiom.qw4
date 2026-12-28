// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <tt-metalium/base_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::ops {

inline constexpr std::uint32_t kBfp4PrefillFfnTile = 32;
inline constexpr std::uint32_t kBfp4PrefillFfnPageBytes = 576;
inline constexpr std::uint32_t kBfp4PrefillFfnPageWords = 144;
inline constexpr std::uint32_t kBfp4PrefillFfnSkipRow = skip_row;  // 0xFFFFFFFF

struct Bfp4PrefillFfnConfig {
    float swiglu_limit = 0.0f;  // 0: silu(g)*u; >0: silu(min(g, L))*clamp(u, -L, L)
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::LoFi;
    std::uint32_t k = 8;  // top-k experts per token (plane count when scattering to planes)
};

// CSR per-slot binned routing tables (all DRAM INTERLEAVED ROW_MAJOR).
// Matches RoutePrefillTables from OP-ROUTE-PREFILL directly with zero adapter.
struct Bfp4PrefillFfnTables {
    const ttnn::Tensor& slot_counts;     // [1, 1, 1, S] UINT32: picks assigned to slot s in [0, S)
    const ttnn::Tensor& slot_offsets;    // [1, 1, 1, S + 1] UINT32: exclusive prefix sum of slot_counts
    const ttnn::Tensor& gather_rows;     // [1, 1, 1, k * R] UINT32: token row r in [0, R), ascending per slot
    const ttnn::Tensor& gather_weights;  // [1, 1, 1, k * R] FLOAT32: normalized routing weight per binned pick
    const ttnn::Tensor& target_planes;   // [1, 1, 1, k * R] UINT32: q * R + r (rank q in ascending slot order)
};

struct Bfp4PrefillFfnPlan {
    std::uint32_t slots = 0;
    std::uint32_t rows = 0;
    std::uint32_t dim = 0;
    std::uint32_t inter = 0;
    std::uint32_t rt = 0;
    std::uint32_t dt = 0;
    std::uint32_t it = 0;
    std::uint32_t k = 8;
    std::uint32_t kb_gu = 0;
    std::uint32_t nb_gu = 0;
    std::uint32_t kb_down = 0;
    std::uint32_t nb_down = 0;
    std::uint32_t mb_wave = 0;
    std::uint32_t ring_x = 0;
    std::uint32_t rect_w = 0;
    std::uint32_t rect_h = 0;
    std::uint32_t total_cores = 0;
    std::uint32_t group_h = 0;
    std::uint32_t group_size = 0;
    std::uint32_t num_groups = 0;
    std::uint32_t max_cols_per_core = 0;
    std::uint32_t max_it_per_core = 0;
    std::uint32_t max_work_items = 0;
    std::uint32_t banks = 0;
    std::uint32_t cb_meta_bytes = 0;
    std::uint32_t scratch_r_bytes = 0;
    std::uint32_t scratch_w_bytes = 0;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::LoFi;
    std::uint64_t cb_bytes = 0;
    tt::tt_metal::CoreRangeSet worker_grid;
};

// Pure host planner: selects column-owning grid, horizontal strip groups, K-blocking, wave cap, and L1 CB layout.
Bfp4PrefillFfnPlan plan_bfp4_prefill_ffn(
    std::uint32_t slots,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t inter,
    const DenseStreamDeviceInfo& dev,
    const Bfp4PrefillFfnConfig& cfg = {});

// Fused chunk-mode native Bfp4_b routed-expert FFN:
// indexed gather + paired Gate/Up + FP32 SwiGLU * weight -> BF16 h + Down + deterministic FP32 accumulation -> out.
void bfp4_prefill_ffn(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_gate,
    const ttnn::Tensor& w_up,
    const ttnn::Tensor& w_down,
    const Bfp4PrefillFfnTables& tables,
    const ttnn::Tensor& out,
    const Bfp4PrefillFfnConfig& cfg = {});

}  // namespace ttiom::ops
