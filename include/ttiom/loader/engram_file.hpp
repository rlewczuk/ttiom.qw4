// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom {

// docs/formats.md § Engram File: the data offset D and the 4 KiB block size.
inline constexpr std::uint64_t engram_data_offset = 65536;
inline constexpr std::size_t engram_block_bytes = 4096;

// engram.gguf (version 2): its Engram rows, read one 4 KiB block per row, and the hash
// tables, loaded at open. A layer argument is a model layer id, one of layers();
// a layer not in layers() or a row >= rows(layer) throws std::out_of_range.
// Immutable after open; every const member may run concurrently. Move-only.
class EngramFile {
public:
    // The Engram File's part of docs/formats.md § Quick check step 3; throws
    // LoadError (gguf::Error included) naming the file and the failed check.
    static EngramFile open(const std::filesystem::path& path);

    EngramFile(EngramFile&&) noexcept = default;
    EngramFile& operator=(EngramFile&&) noexcept = default;
    EngramFile(const EngramFile&) = delete;
    EngramFile& operator=(const EngramFile&) = delete;
    ~EngramFile() = default;

    const gguf::Reader& metadata() const { return metadata_; }
    const std::filesystem::path& path() const { return metadata_.path(); }
    // ttiom-engram.version_major (always 2).
    std::uint32_t version() const { return version_; }
    // The row layout from the file's keys. LOADER checks their sizes, never interprets the format.
    std::string_view row_format() const { return row_format_; }
    std::uint32_t row_values() const { return row_values_; }
    std::size_t row_bytes() const { return row_bytes_; }
    std::size_t rows_per_block() const { return rows_per_block_; }
    // ttiom-engram.hash_family (the policy its constants are for).
    std::string_view hash_family() const { return hash_family_; }
    std::span<const int> layers() const { return layer_ids_; }
    std::uint64_t rows(int layer) const;
    std::uint64_t row_offset(int layer, std::uint64_t row) const;  // absolute file offset
    // One read of the row's 4 KiB block into a thread_local buffer, then its row_bytes() to dst; a dst of another
    // size throws std::invalid_argument.
    void read_row(int layer, std::uint64_t row, std::span<std::byte> dst) const;

    // The layer's hash tensor rows at their stored lengths (16, 16, 3 for Qwen4).
    std::span<const std::int64_t> primes(int layer) const;
    std::span<const std::int64_t> offsets(int layer) const;
    std::span<const std::int64_t> multipliers(int layer) const;

private:
    struct Table {
        std::uint64_t rows;
        std::uint64_t offset;  // absolute: D + the tensor's offset
        std::vector<std::int64_t> primes, offsets, multipliers;
    };

    void read_hash(const gguf::TensorInfo& t, std::vector<std::int64_t> Table::* field);

    EngramFile(gguf::Reader metadata, io::DirectReader reader);
    const Table& table(int layer) const;
    const Table& table(int layer, std::uint64_t row) const;  // also checks row < rows

    gguf::Reader metadata_;
    io::DirectReader reader_;
    std::vector<int> layer_ids_;
    std::vector<Table> tables_;
    std::uint32_t version_ = 0;
    std::string row_format_, hash_family_;
    std::uint32_t row_values_ = 0;
    std::size_t row_bytes_ = 0, rows_per_block_ = 0;
};

}  // namespace ttiom
