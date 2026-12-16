// SPDX-License-Identifier: Apache-2.0

// Per-Session pending layer-39 streams for the Drafter ([1, 1, sets, 8192] fp32 ROW_MAJOR, 32,768 B/set).
// Written by prompt calls and LayerStack::keep_pending; read as the boundary row of the next prompt call and by
// CatchUp::from_pending. Exposed as raw bytes for CACHE-DRAFTER and tests.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "model/dense/session_state.hpp"

namespace ttiom::models::qwen4 {

class PendingRowState final : public StatePart {
public:
    static constexpr int kWidth = 8192;  // 4 HC streams of 2,048 fp32
    static constexpr std::size_t kBytesPerSet = static_cast<std::size_t>(kWidth) * sizeof(float);

    // [1, 1, sets, 8192] fp32 ROW_MAJOR in DRAM, zero-initialized. std::invalid_argument for sets < 1.
    PendingRowState(ttnn::MeshDevice&, int sets);

    ttnn::Tensor& tensor() { return rows_; }
    const ttnn::Tensor& tensor() const { return rows_; }
    int sets() const { return sets_; }

    // Zeroes Session `session`'s row on CQ0 (non-blocking, zero allocations). std::invalid_argument outside [0, sets).
    void reset(int session) override;
    std::size_t bytes_per_session() const override { return kBytesPerSet; }

    // Raw host byte I/O for CACHE-DRAFTER and tests. std::invalid_argument for session or size mismatch.
    void read(int session, std::span<std::byte> out) const;
    void write(int session, std::span<const std::byte> in);

private:
    void check_session(int session, const char* what) const;

    ttnn::MeshDevice& device_;
    int sets_;
    ttnn::Tensor rows_;      // [1, 1, sets, 8192] fp32 ROW_MAJOR
    ttnn::Tensor zero_;      // [1, 1, 1, 8192] fp32 ROW_MAJOR: reset's source
    ttnn::Tensor zero_idx_;  // [1] u32: {0}
};

std::unique_ptr<PendingRowState> make_pending_row_state(ttnn::MeshDevice&, int sets);

}  // namespace ttiom::models::qwen4
