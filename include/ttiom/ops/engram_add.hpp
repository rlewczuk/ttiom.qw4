// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

struct EngramAddConfig {
    float eps = 1e-6f;
    bool zero_centred = true;
};

// Device step tables matching ttiom::models::qwen4::EngramTables (engram_history.hpp).
// All 7 tensors are 1-D UINT32 ROW_MAJOR INTERLEAVED (DRAM or L1), using ttiom::ops::skip_row
// (0xFFFF'FFFF) for inactive entries:
//   - tap[j - 1]  [R]:       src row r -> dst row for tap j (3j positions back within this step)
//   - hist[j - 1] [H_total]: history slot h -> dst row for tap j (from pre-step history)
//   - write       [R]:       src row r -> history slot to overwrite with n[r] AFTER all history reads
struct EngramAddTables {
    std::array<ttnn::Tensor, 3> tap;
    std::array<ttnn::Tensor, 3> hist;
    ttnn::Tensor write;
};

// Fused 64-core Blackhole device op replacing the post-projection Engram chain
// (src/model/dense/engram_add.cpp:124-177) for kStreams = 4, kWidth = 2048 (kWide = 8192),
// kTaps = 4 (dilation 3, >= 9 history slots per session), and R >= 32 with R % 32 == 0.
//
// Tensor contract:
//   - key:         [..., R, 8192] FLOAT32 TILE DRAM INTERLEAVED
//   - value:       [..., R, 2048] FLOAT32 TILE DRAM INTERLEAVED (broadcast across 4 streams)
//   - streams:     [..., R, 8192] FLOAT32 TILE DRAM INTERLEAVED (in/out, updated in place: streams += out)
//   - norm_key_w:  [..., 1|32, 8192] BFLOAT16 or FLOAT32 TILE INTERLEAVED (row 0)
//   - norm_query_w:[..., 1|32, 8192] BFLOAT16 or FLOAT32 TILE INTERLEAVED (row 0)
//   - norm_conv_w: [..., 1|32, 8192] BFLOAT16 or FLOAT32 TILE INTERLEAVED (row 0)
//   - conv_w:      [..., 4, 8192] BFLOAT16 or FLOAT32, TILE or ROW_MAJOR INTERLEAVED (row k = tap k, k=3 is current)
//   - history:     [..., H_total, 8192] FLOAT32 ROW_MAJOR DRAM INTERLEAVED (in/out, updated in place; H_total >= 9)
//   - tables:      EngramAddTables (tap[0..2] len R, hist[0..2] len H_total, write len R; UINT32 ROW_MAJOR INTERLEAVED)
//   - live_rows_table: optional [1] UINT32 ROW_MAJOR INTERLEAVED; when R == 32 and 1 <= M_live <= 4,
//                      uses the decode band-0 fast path (reads/writes only rows 0..M_live-1).
//
// Semantics:
//   All arithmetic runs in FP32 (UnpackToDestFp32). History is read for all taps before any
//   write[r] != skip_row updates history. Rows with write[r] == skip_row and unnamed session
//   slots in history are untouched.
//   The decode band-0 fast path (`live_fast`: R == 32 && 1 <= M_live <= 4) and the full-tile
//   path (`!live_fast`) execute identical SFPI FP32 arithmetic and accumulation order, so FP32
//   bit patterns in `streams` and `history` are bitwise identical and independent of `M_live`
//   and `R` for matching active row inputs and history.
//   Program-cache key hashes shapes, dtypes, layouts, memory configs, eps, zero_centred, and
//   live_rows_table presence (never buffer addresses), so one cached program serves all table
//   sets and Metal trace replays with zero device allocations.
//
// Change Class: Reordered.
//   Uses 16-worker per-stream tree reduction in ascending worker order c = 0..15, algebraically
//   factored 1-round-trip RMSNorm/dot-product/conv-norm scaling, and fused FP32 SFPU sigmoid/SiLU
//   (rel_l2 <= 1e-5 vs both the unfused composite chain and an FP64 host reference), with exact
//   internal bitwise parity across `M_live` and `R`.
void engram_add(
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    const ttnn::Tensor& streams,
    const ttnn::Tensor& norm_key_w,
    const ttnn::Tensor& norm_query_w,
    const ttnn::Tensor& norm_conv_w,
    const ttnn::Tensor& conv_w,
    const ttnn::Tensor& history,
    const EngramAddTables& tables,
    const EngramAddConfig& cfg = {},
    std::optional<ttnn::Tensor> live_rows_table = std::nullopt);

}  // namespace ttiom::ops
