// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "dense/sampling.hpp"
#include "ttiom/dense/layer_recipe.hpp"

// The host part of a Model's head (dense::HeadStage's logits, sample and warm; docs/architecture.md § 3.4), over the
// head's device buffers: logits_rm [1,1,32,vocab] fp32 ROW_MAJOR (32 rows at R = 32, row 0 the head row after a
// chunk), argmax_out [1,1,1,1] u32 ROW_MAJOR (chunked head only), and records [1,1,32,130] u32 ROW_MAJOR (R = 32,
// written by ops::head_topk).
// At R = 32, unconstrained greedy rows read word 0 of their record (one 520 B page for one row due to ROW_MAJOR page
// alignment, coalesced records for multiple), bounded entries (masked/penalized greedy or 1 <= top_k <= 64) read
// their 520 B record and run the exact 3-rule bound check, and only unbounded or rejected entries read logits rows
// (triggering the eager logits pass if H ran H_ids).
namespace ttiom::dense {

class HeadReadback {
public:
    static constexpr int kRows = 32;  // the head path's rows in both shapes

    // The buffers outlive the readback; at R == 32 `records` must be non-null; at chunked `argmax_out` must be
    // non-null.
    HeadReadback(
        const ShapeEnv& shape,
        std::size_t vocab,
        const ttnn::Tensor& logits_rm,
        const ttnn::Tensor* argmax_out,
        const ttnn::Tensor* records);

    std::span<const float> logits(const Step&);
    void sample(
        std::span<const RowSample> entries,
        const SampleReads& reads,
        std::span<std::int32_t> out,
        const std::function<void()>& ensure_logits_rm = {},
        const std::function<void(int row, HeadRecord&)>& rescore_record = {});
    void warm();

private:
    std::span<const float> all_rows(int rows);
    std::span<const float> marked_rows(std::span<const std::uint8_t> marked);
    int last_row(int rows) const;
    void read_rows(int first, int n);

    const ShapeEnv& shape_;
    std::size_t vocab_;
    const ttnn::Tensor& logits_rm_;
    const ttnn::Tensor* argmax_out_;
    const ttnn::Tensor* records_;
    std::array<std::uint32_t, kRows> ids_{};
    std::vector<std::uint32_t> records_host_;  // [kRows * kHeadRecordWords] at R == 32
    std::vector<float> host_;                  // read-back logits rows, valid until the next run
    std::uint64_t read_step_ = 0;
    int read_first_ = 0, read_rows_ = 0;
};

}  // namespace ttiom::dense
