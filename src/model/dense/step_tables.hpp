// SPDX-License-Identifier: Apache-2.0

// Qwen's step tables: named u32 ROW_MAJOR device tables, each added by its owner at
// stage construction (GR's positions and head_row by the program), with host values per chunk of a step that the
// owners fill in the host phase. A table is written only when its bytes changed.

#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

namespace ttiom::models::qwen4 {

namespace detail {

constexpr std::uint64_t align_up(std::uint64_t value, std::uint64_t align) {
    return ((value + align - 1U) / align) * align;
}

constexpr std::uint64_t interleaved_per_bank_bytes(
    std::uint64_t page_size, std::uint64_t num_pages, std::uint64_t num_banks, std::uint64_t align) {
    if (num_pages == 0U) {
        return 0U;
    }
    const std::uint64_t aligned_page = align_up(page_size, align);
    const std::uint64_t pages_per_bank = (num_pages + num_banks - 1U) / num_banks;
    return pages_per_bank * aligned_page;
}

// Packs a ROW_MAJOR u32 interleaved table (`src`, `num_pages` pages of `page_size` bytes) into a
// DRAM-interleaved slab staging buffer (`staging`, page size `align` bytes, `num_banks` banks)
// at per-bank offset `bank_offset` (a multiple of `align`).
void pack_interleaved_table(
    std::span<const std::uint32_t> src,
    std::uint64_t page_size,
    std::uint64_t num_pages,
    std::uint64_t bank_offset,
    std::uint64_t num_banks,
    std::uint64_t align,
    std::span<std::uint32_t> staging);

struct TableWriteInfo {
    std::size_t index = 0;
    std::uint64_t bank_offset = 0;
    std::uint64_t bank_end = 0;
    bool batched = false;
    bool skip = false;
    bool dirty = false;
};

struct PlannedWrite {
    enum class Kind { SingleTable, SlabSlice };
    Kind kind = Kind::SingleTable;
    std::size_t table_index = 0;   // valid when kind == SingleTable
    std::uint64_t bank_begin = 0;  // valid when kind == SlabSlice
    std::uint64_t bank_end = 0;    // valid when kind == SlabSlice
    std::size_t tables_begin = 0;  // range into WritePlan::tables
    std::size_t tables_end = 0;
};

struct WritePlan {
    std::vector<PlannedWrite> writes;
    std::vector<std::size_t> tables;
    std::vector<const TableWriteInfo*> run_dirty;

    std::span<const std::size_t> write_tables(const PlannedWrite& w) const {
        return std::span<const std::size_t>(tables).subspan(w.tables_begin, w.tables_end - w.tables_begin);
    }
};

// Partitions batched tables into maximal contiguous non-skipped runs (trimming clean edges,
// writing 1-dirty runs directly via SingleTable and >= 2-dirty runs via SlabSlice) and emits
// SingleTable writes for dirty non-skipped unbatched tables. Reuses `out` buffers across calls
// so steady-state planning performs zero heap allocations.
void plan_batched_writes(std::span<const TableWriteInfo> tables, WritePlan& out);

}  // namespace detail

class StepTables {
public:
    StepTables(ttnn::MeshDevice&, int R);
    StepTables(const StepTables&) = delete;
    StepTables& operator=(const StepTables&) = delete;

    int R() const { return R_; }

    // A table of `shape`, zero-filled on the device and in every chunk's host values; std::invalid_argument when the
    // name is taken. The tensor lives as long as the tables. Set `batched = false` for device-mutated tables that
    // should keep their own standalone DRAM buffer outside the contiguous slab.
    const ttnn::Tensor& add(std::string name, std::vector<std::uint32_t> shape, bool batched = true);
    const ttnn::Tensor& tensor(std::string_view name) const;  // std::out_of_range when absent
    ttnn::Tensor& mutable_tensor(std::string_view name);      // std::out_of_range when absent
    bool contains(std::string_view name) const;
    // Skipped tables are omitted by write() (preserving any dirty flag); invalidate() forces the next non-skipped
    // write() even when host == written.
    void set_skip(std::string_view name, bool skip);
    void invalidate(std::string_view name);

    // Host phase: host values for `n` chunks (allocating only when n grows), each as the last tables() left it.
    void chunks(int n);
    int chunks() const { return chunks_; }
    // Chunk c's host values of a table, its volume long; std::out_of_range for an absent name or chunk.
    std::vector<std::uint32_t>& host(std::string_view name, int chunk);
    const std::vector<std::uint32_t>& host(std::string_view name, int chunk) const;

    struct WriteResult {
        std::size_t writes = 0;
        std::uint64_t bytes = 0;
    };

    // Chunk c's tables whose host values differ from those last written to them (at first the zeros), each written
    // whole on CQ0, non-blocking (the host values stay until the next host phase); the count and bytes written.
    WriteResult write(int chunk);

private:
    struct Table {
        std::string name;
        ttnn::Tensor tensor;
        std::vector<std::uint32_t> written;             // what the tensor holds
        std::vector<std::vector<std::uint32_t>> hosts;  // by chunk
        std::uint64_t page_size = 0;
        std::uint64_t num_pages = 0;
        std::uint64_t bank_offset = 0;
        std::uint64_t bank_end = 0;
        bool batched = false;
        bool skip = false;
        bool dirty = false;
    };
    Table& find(std::string_view name);
    const Table& find(std::string_view name) const;
    ttnn::Tensor& slab_slice_view(std::uint64_t bank_begin, std::uint64_t bank_end);

    ttnn::MeshDevice* device_;
    int R_;
    int chunks_ = 1;
    std::uint64_t num_banks_ = 0;
    std::uint64_t align_ = 0;
    std::uint64_t slab_per_bank_bytes_ = 0;
    std::uint64_t slab_used_bank_bytes_ = 0;
    ttnn::Tensor slab_;  // owns DRAM slab; must outlive non-owning views in tables_ and slice_views_
    std::vector<std::uint32_t> staging_;
    std::vector<detail::TableWriteInfo> write_info_;
    detail::WritePlan write_plan_;
    std::deque<Table> tables_;
    std::map<std::pair<std::uint64_t, std::uint64_t>, ttnn::Tensor> slice_views_;
};

}  // namespace ttiom::models::qwen4
