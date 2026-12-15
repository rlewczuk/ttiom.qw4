// SPDX-License-Identifier: Apache-2.0

// Qwen's Engram conv history: per set the last 9 normed rows n (norm_conv's output, as
// HF caches it) of the Engram layer, the conv's taps before the step's rows. The engram part of Qwen's SessionState.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "model/dense/session_state.hpp"
#include "ttiom/dense/step.hpp"

namespace ttiom::dense {
struct Context;
}  // namespace ttiom::dense

namespace ttiom::models::qwen4 {

// Ring size H = max(9, verify_rows + 8): 9 at verify_rows = 0, 12 at 4, 24 at 16.
// std::invalid_argument for verify_rows not 0 or in [2, 32].
int engram_history_slots(int verify_rows);

// Pure-host Engram conv step tables for R rows, `sets` Sessions and `slots` (>= 9) ring rows per set.
struct EngramTables {
    std::array<std::vector<std::uint32_t>, 3> tap;   // tap[j - 1][r]: row r -> target row for tap j (3j back)
    std::array<std::vector<std::uint32_t>, 3> hist;  // hist[j - 1][slot]: history row -> target row for tap j
    std::vector<std::uint32_t> write;                // write[r]: row r -> history slot H*s + (p mod H), else skip_row
};

EngramTables engram_tables(const dense::Step&, int R, int sets, int slots = 9);

class EngramHistory final : public StatePart {
public:
    static constexpr int kSlots = 9;     // (ple_conv_kernel_size − 1) · 3: the taps reach 9 positions back
    static constexpr int kWidth = 8192;  // 4 streams of 2,048
    // [1,1,sets·slots,8192] fp32 ROW_MAJOR in DRAM, zero: position p of set s at row slots·s + (p mod slots).
    // std::invalid_argument for sets < 1 or slots < kSlots.
    EngramHistory(ttnn::MeshDevice&, int sets, int slots = kSlots);

    ttnn::Tensor& tensor() { return history_; }  // restores write it
    const ttnn::Tensor& tensor() const { return history_; }
    int sets() const { return sets_; }
    int slots() const { return slot_count_; }
    std::int64_t first_row(int set) const { return std::int64_t{slot_count_} * set; }
    // Host phase: the set's `slots` rows to zero (HF's initial state), on CQ0; std::invalid_argument outside [0, sets).
    void reset(int set) override;
    // A set's rows: slot_count_ × kWidth × 4 B.
    std::size_t bytes_per_session() const override {
        return static_cast<std::size_t>(slot_count_) * kWidth * sizeof(float);
    }

private:
    int sets_;
    int slot_count_;
    ttnn::Tensor history_;
    ttnn::Tensor zeros_;  // [1,1,slot_count_,8192] fp32 ROW_MAJOR: reset's source
    ttnn::Tensor slots_;  // [slot_count_] u32: 0 .. slot_count_ - 1
};

// The history of ctx's recipe at `sets` sets, or nullptr when ctx loads no Engram (Context::engram_layers empty).
std::unique_ptr<EngramHistory> make_engram_history(const dense::Context&, int sets, int verify_rows = 0);

}  // namespace ttiom::models::qwen4
