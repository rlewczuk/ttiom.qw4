// SPDX-License-Identifier: Apache-2.0

#include "dense/head_readback.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "ttiom/perf/breakdown.hpp"

namespace ttiom::dense {

HeadReadback::HeadReadback(
    const ShapeEnv& shape,
    std::size_t vocab,
    const ttnn::Tensor& logits_rm,
    const ttnn::Tensor* argmax_out,
    const ttnn::Tensor* records) :
    shape_(shape),
    vocab_(vocab),
    logits_rm_(logits_rm),
    argmax_out_(argmax_out),
    records_(records),
    records_host_(shape.R == kRows ? static_cast<std::size_t>(kRows) * kHeadRecordWords : 0),
    host_(static_cast<std::size_t>(shape.R == kRows ? kRows : 1) * vocab) {
    if (shape.R == kRows) {
        if (records == nullptr) {
            throw std::invalid_argument("dense::HeadReadback: records must be given when R is 32");
        }
    } else {
        if (argmax_out == nullptr) {
            throw std::invalid_argument("dense::HeadReadback: argmax_out must be given when R != 32");
        }
    }
}

std::span<const float> HeadReadback::logits(const Step& step) {
    const auto rows = static_cast<int>(step.tokens.size());
    switch (step.logits) {
        case Logits::None: return {};
        case Logits::Last: read_rows(last_row(rows), 1); return std::span<const float>(host_).first(vocab_);
        case Logits::All: return step.logit_rows.empty() ? all_rows(rows) : marked_rows(step.logit_rows);
    }
    return {};
}

void HeadReadback::sample(
    std::span<const RowSample> entries,
    const SampleReads& reads,
    std::span<std::int32_t> out,
    const std::function<void()>& ensure_logits_rm,
    const std::function<void(int row, HeadRecord&)>& rescore_record) {
    if (shape_.R != kRows) {
        // Chunked path (R > 32): unchanged.
        if (reads.ids_from == SampleReads::From::argmax_out) {
            perf::count_readback(shape_.breakdown, reads.id_bytes());
            const perf::Scope read(shape_.breakdown, perf::Part::sync, perf::SubPart::sync_head_read);
            ttnn::copy_to_host(
                shape_.device.mesh_command_queue(0),
                *argmax_out_,
                reinterpret_cast<std::byte*>(ids_.data()),
                tt::tt_metal::BufferRegion(0, reads.id_bytes()));
        }
        std::span<const float> logits;
        if (reads.logit_count > 0) {
            const int first = reads.logit_first - reads.device_offset;
            if (read_step_ != shape_.step || first < read_first_ ||
                first + reads.logit_count > read_first_ + read_rows_) {
                read_rows(first, reads.logit_count);
            }
            logits = std::span<const float>(host_).subspan(
                static_cast<std::size_t>(first - read_first_) * vocab_,
                static_cast<std::size_t>(reads.logit_count) * vocab_);
        }
        const perf::Scope host(shape_.breakdown, perf::Part::sampling);
        sample_rows(
            entries,
            std::span<const std::uint32_t>(ids_).first(static_cast<std::size_t>(reads.id_count)),
            reads.id_first,
            logits,
            reads.logit_first,
            out,
            vocab_);
        return;
    }

    // R == 32: head_topk record readback + bounded sampling + fallback.
    // Every ROW_MAJOR read from records_ is page-aligned (1 page = 1 row = 520 B).
    const bool rescore = static_cast<bool>(rescore_record);
    int rec_first = reads.record_first;
    int rec_count = reads.record_count;
    if (reads.ids_from == SampleReads::From::record_word0) {
        rec_first = reads.id_first;
        rec_count = 1;
    }
    if (rec_count > 0) {
        const std::size_t bytes = static_cast<std::size_t>(rec_count) * kHeadRecordBytes;
        perf::count_readback(shape_.breakdown, bytes);
        const perf::Scope read(shape_.breakdown, perf::Part::sync, perf::SubPart::sync_head_read);
        ttnn::copy_to_host(
            shape_.device.mesh_command_queue(0),
            *records_,
            reinterpret_cast<std::byte*>(records_host_.data()),
            tt::tt_metal::BufferRegion(static_cast<std::size_t>(rec_first) * kHeadRecordBytes, bytes));
    }

    const auto record_span = [&](int row) {
        return std::span<const std::uint32_t>(records_host_)
            .subspan(static_cast<std::size_t>(row - rec_first) * kHeadRecordWords, kHeadRecordWords);
    };

    std::vector<std::size_t> need_logits;
    int fb_min = kRows, fb_max = -1;
    {
        const perf::Scope host(shape_.breakdown, perf::Part::sampling);
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const RowSample& e = entries[i];
            if (is_unconstrained_greedy(e)) {
                if (rescore) {
                    HeadRecord rec = decode_head_record(record_span(e.row), vocab_);
                    rescore_record(e.row, rec);
                    if (rec.non_finite != 0) {
                        perf::count_head_fallback(shape_.breakdown, perf::HeadFallback::non_finite);
                        need_logits.push_back(i);
                        fb_min = std::min(fb_min, e.row);
                        fb_max = std::max(fb_max, e.row);
                    } else {
                        out[i] = static_cast<std::int32_t>(rec.top1_id);
                        perf::count_head_bounded(shape_.breakdown);
                    }
                } else {
                    out[i] = static_cast<std::int32_t>(
                        records_host_[static_cast<std::size_t>(e.row - rec_first) * kHeadRecordWords]);
                }
            } else if (is_bounded_entry(e)) {
                HeadRecord rec = decode_head_record(record_span(e.row), vocab_);
                if (rescore) {
                    rescore_record(e.row, rec);
                }
                const BoundedSampleResult res =
                    try_sample_record(rec, vocab_, e.sampling, e.index, e.allowed, e.penalties);
                if (res.id.has_value()) {
                    out[i] = *res.id;
                    perf::count_head_bounded(shape_.breakdown);
                } else {
                    perf::count_head_fallback(shape_.breakdown, *res.fallback);
                    need_logits.push_back(i);
                    fb_min = std::min(fb_min, e.row);
                    fb_max = std::max(fb_max, e.row);
                }
            } else {
                perf::count_head_fallback(shape_.breakdown, perf::HeadFallback::unbounded);
                need_logits.push_back(i);
                fb_min = std::min(fb_min, e.row);
                fb_max = std::max(fb_max, e.row);
            }
        }
    }

    if (need_logits.empty()) {
        return;
    }

    if (!shape_.h_logits) {
        perf::count_head_fallback(shape_.breakdown, perf::HeadFallback::no_hint, need_logits.size());
    }
    if (ensure_logits_rm) {
        ensure_logits_rm();
    }
    const int fb_count = fb_max - fb_min + 1;
    if (read_step_ != shape_.step || fb_min < read_first_ || fb_min + fb_count > read_first_ + read_rows_) {
        read_rows(fb_min, fb_count);
    }
    const perf::Scope host(shape_.breakdown, perf::Part::sampling);
    for (const std::size_t i : need_logits) {
        const RowSample& e = entries[i];
        const std::span<const float> row =
            std::span<const float>(host_).subspan(static_cast<std::size_t>(e.row - read_first_) * vocab_, vocab_);
        out[i] = sample_logits(row, e.sampling, e.index, e.allowed, e.penalties);
    }
}

void HeadReadback::warm() {}

std::span<const float> HeadReadback::all_rows(int rows) {
    read_rows(0, rows);
    return std::span<const float>(host_).first(static_cast<std::size_t>(rows) * vocab_);
}

// One readback of the span from the first marked row to the last, then the marked rows moved to the front in row
// order; sample() must not reuse the compacted rows.
std::span<const float> HeadReadback::marked_rows(std::span<const std::uint8_t> marked) {
    const auto on = [](std::uint8_t m) { return m != 0; };
    const auto first = std::find_if(marked.begin(), marked.end(), on);
    if (first == marked.end()) {
        return {};
    }
    const auto last = std::find_if(marked.rbegin(), marked.rend(), on).base() - 1;
    const auto f = static_cast<int>(first - marked.begin());
    read_rows(f, static_cast<int>(last - first) + 1);
    std::size_t n = 0;
    for (auto it = first; it <= last; ++it) {
        if (*it != 0) {
            const auto row = static_cast<std::size_t>(it - first);
            if (row != n) {
                std::memmove(&host_[n * vocab_], &host_[row * vocab_], vocab_ * sizeof(float));
            }
            ++n;
        }
    }
    read_rows_ = 0;
    return std::span<const float>(host_).first(n * vocab_);
}

// R = 32: the step's last valid row; a chunk: row 0.
int HeadReadback::last_row(int rows) const { return shape_.R == kRows ? rows - 1 : 0; }

// Rows [first, first + n) of logits_rm into host_ from its start, remembered for this step.
void HeadReadback::read_rows(int first, int n) {
    const std::size_t row_bytes = vocab_ * sizeof(float);
    const std::size_t bytes = static_cast<std::size_t>(n) * row_bytes;
    perf::count_readback(shape_.breakdown, bytes);
    const perf::Scope read(shape_.breakdown, perf::Part::sync, perf::SubPart::sync_head_read);
    ttnn::copy_to_host(
        shape_.device.mesh_command_queue(0),
        logits_rm_,
        reinterpret_cast<std::byte*>(host_.data()),
        tt::tt_metal::BufferRegion(static_cast<std::size_t>(first) * row_bytes, bytes));
    read_step_ = shape_.step;
    read_first_ = first;
    read_rows_ = n;
}

}  // namespace ttiom::dense
