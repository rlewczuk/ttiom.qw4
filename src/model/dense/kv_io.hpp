// SPDX-License-Identifier: Apache-2.0

// Qwen's KV I/O: a Session's rows and point as raw device bytes in kv_layout.hpp's layout,
// over the state parts GDN, ENGRAM and QSA own. Every copy is ttnn::copy_to_host / copy_to_device on CQ0 with
// BufferRegions of whole pages, ended by Finish; nothing is allocated on the device and no program is compiled.
// Step Thread only, between steps.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "model/dense/engram_history.hpp"
#include "model/dense/gdn_state.hpp"
#include "model/dense/pending_row.hpp"
#include "model/dense/qsa_state.hpp"

namespace ttiom::models::qwen4 {

class KvIo {
public:
    // The open: the parts' sets agree, and each part's tensors (dtype, page size, pages per set) are
    // kv_layout.hpp's; std::logic_error naming the part otherwise. Formats 4/5 require `pending` != nullptr and
    // QSA with 11 layers.
    KvIo(GdnState&, EngramHistory&, QsaState&, PendingRowState* pending = nullptr);

    int sets() const { return sets_; }
    std::int64_t context_length() const { return qsa_->context_length(); }
    std::uint32_t format() const { return format_; }
    std::size_t rows_bytes(std::int64_t first, std::int64_t end) const;
    std::size_t point_bytes() const;

    // Rows [first, end) of set s, whole groups: std::invalid_argument before any copy for s outside [0, sets),
    // first % 32 ≠ 0, first < 0, end < first, end > context_length, or a buffer of other than rows_bytes.
    void read_rows(int s, std::int64_t first, std::int64_t end, std::span<std::byte> out) const;
    // Changes exactly the payload's groups of set s: the pooled keys' partial head and tail tile rows are read
    // first and written back merged.
    void write_rows(int s, std::int64_t first, std::int64_t end, std::span<const std::byte> in);
    // Zeros the rows payload [first, end) of set s: write_rows in bounded chunks so no host buffer scales with end.
    // Same bounds as write_rows. A fresh Session's rows come from device memory that is not cleared on allocation;
    // zero a zero-state Session's rows with this rather than leaving arbitrary bits for the attention to read.
    void zero_rows(int s, std::int64_t first, std::int64_t end);
    // Set s's point at position R (kv_layout::kPointBytes); std::invalid_argument for s outside the sets or another
    // size. Gathers/scatters Engram [R - 9, R) and QSA tail [4*floor(R/4), R) from the rings; uses GDN live_set(s).
    void read_point(int s, std::int64_t R, std::span<std::byte> out) const;
    void write_point(int s, std::int64_t R, std::span<const std::byte> in);
    void read_point(int s, std::span<std::byte> out) const { read_point(s, 0, out); }
    void write_point(int s, std::span<const std::byte> in) { write_point(s, 0, in); }

private:
    void check_rows(int s, std::int64_t first, std::int64_t end, std::size_t bytes, const char* what) const;
    void write_rows_unchecked(int s, std::int64_t first, std::int64_t end, std::span<const std::byte> in);
    void check_point(int s, std::size_t bytes, const char* what) const;

    GdnState* gdn_;
    EngramHistory* engram_;
    QsaState* qsa_;
    PendingRowState* pending_;
    int sets_;
    std::uint32_t format_;
};

}  // namespace ttiom::models::qwen4
