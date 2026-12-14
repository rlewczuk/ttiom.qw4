// SPDX-License-Identifier: Apache-2.0

#include "ttiom/loader/engram_file.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "ttiom/loader/error.hpp"

namespace ttiom {

static_assert(std::endian::native == std::endian::little, "the hash tables are read as stored, little-endian");

namespace {

constexpr std::string_view arch = "ttiom-engram";
constexpr std::uint32_t engram_major = 2;
constexpr std::uint32_t alignment = 4096;
// § Version 2: the hash tensors after the row tables, one row per table.
constexpr std::array<std::string_view, 3> hash_tensors{
    "engram_multipliers.weight", "engram_primes.weight", "engram_offsets.weight"};

std::string key(std::string_view name) { return std::string(arch) + "." + std::string(name); }

std::string str(std::uint64_t n) { return std::to_string(n); }

std::string ne_str(const std::vector<std::uint64_t>& ne) {
    std::string s = "[";
    for (std::size_t i = 0; i < ne.size(); ++i) {
        s += (i ? ", " : "") + str(ne[i]);
    }
    return s + "]";
}

// Checks of docs/formats.md § Quick check step 3 that read only metadata; each failure names the key or tensor.
class Checker {
public:
    explicit Checker(const gguf::Reader& reader) : r_(reader) {}

    [[noreturn]] void fail(const std::string& reason) const { throw LoadError(r_.path(), reason); }

    void equal(const std::string& name, std::uint64_t got, std::uint64_t expected) const {
        if (got != expected) {
            fail(name + " is " + str(got) + ", not " + str(expected));
        }
    }

    // The u32 key of name equals expected.
    void key_equal(std::string_view name, std::uint32_t expected) const {
        equal(key(name), r_.get<std::uint32_t>(key(name)), expected);
    }

    // Tensor i has name, type and ne.
    void tensor(std::size_t i, const std::string& name, gguf::Type type, const std::vector<std::uint64_t>& ne) const {
        const gguf::TensorInfo& t = r_.tensors()[i];
        if (t.name != name) {
            fail("tensor " + str(i) + " is '" + t.name + "', not '" + name + "'");
        }
        if (t.type != type) {
            fail(
                "tensor '" + name + "' has type " + std::string(gguf::type_name(t.type)) + ", not " +
                std::string(gguf::type_name(type)));
        }
        if (t.ne != ne) {
            fail("tensor '" + name + "' has ne " + ne_str(t.ne) + ", not " + ne_str(ne));
        }
    }

    // The per-tensor source and checksum arrays hold n entries, each source file index in source.files.
    void sources(std::size_t n) const {
        equal(key("tensor.source") + " length", r_.get_array<std::string>(key("tensor.source")).size(), n);
        const auto source_files = r_.get_array<std::string>(key("source.files")).size();
        const auto source_file = r_.get_array<std::uint16_t>(key("tensor.source_file"));
        equal(key("tensor.source_file") + " length", source_file.size(), n);
        for (std::size_t i = 0; i < n; ++i) {
            if (source_file[i] >= source_files) {
                fail(
                    key("tensor.source_file") + "[" + str(i) + "] is " + str(source_file[i]) + ", but " +
                    key("source.files") + " has " + str(source_files));
            }
        }
        equal(key("tensor.checksum") + " length", r_.get_array<std::uint64_t>(key("tensor.checksum")).size(), 2 * n);
    }

private:
    const gguf::Reader& r_;
};

}  // namespace

EngramFile::EngramFile(gguf::Reader metadata, io::DirectReader reader) :
    metadata_(std::move(metadata)), reader_(std::move(reader)) {}

EngramFile EngramFile::open(const std::filesystem::path& path) {
    gguf::Reader metadata(path);
    const Checker check(metadata);

    const auto architecture = metadata.get<std::string>("general.architecture");
    if (architecture != arch) {
        check.fail("general.architecture is '" + architecture + "', not '" + std::string(arch) + "'");
    }
    check.key_equal("version_major", engram_major);
    check.equal("general.alignment", metadata.alignment(), alignment);
    check.equal(
        "the data section (at the end of " + key("header_pad") + ")", metadata.data_offset(), engram_data_offset);

    io::DirectReader reader(path);
    EngramFile file(std::move(metadata), std::move(reader));
    file.version_ = engram_major;

    const gguf::Reader& meta = file.metadata_;
    const Checker meta_check(meta);
    file.row_format_ = meta.get<std::string>(key("row_format"));
    file.hash_family_ = meta.get<std::string>(key("hash_family"));
    file.row_values_ = meta.get<std::uint32_t>(key("row_values"));
    const auto row_bytes = meta.get<std::uint32_t>(key("row_bytes"));
    if (file.row_values_ < 1 || row_bytes < 1 || row_bytes > engram_block_bytes) {
        meta_check.fail(
            key("row_values") + " " + str(file.row_values_) + " and " + key("row_bytes") + " " + str(row_bytes) +
            ": not >= 1 values in 1 to " + str(engram_block_bytes) + " B");
    }
    meta_check.key_equal("block_bytes", engram_block_bytes);
    const std::size_t rows_per_block = engram_block_bytes / row_bytes;
    meta_check.key_equal("rows_per_block", static_cast<std::uint32_t>(rows_per_block));
    file.row_bytes_ = row_bytes;
    file.rows_per_block_ = rows_per_block;

    const auto layer_ids = meta.get_array<std::int32_t>(key("layer_ids"));
    const auto num_embeddings = meta.get_array<std::int32_t>(key("num_embeddings"));
    const std::size_t n = layer_ids.size();
    if (n < 1) {
        meta_check.fail(key("layer_ids") + " is empty");
    }
    meta_check.equal(key("num_embeddings") + " length", num_embeddings.size(), n);
    for (std::size_t i = 0; i < n; ++i) {
        if (num_embeddings[i] < 1) {
            meta_check.fail(
                key("num_embeddings") + "[" + str(i) + "] is " + std::to_string(num_embeddings[i]) + ", not >= 1");
        }
    }
    const std::size_t n_tensors = n + hash_tensors.size();
    meta_check.equal("the tensor count", meta.tensors().size(), n_tensors);
    const auto tensors = meta.tensors();
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t rows = static_cast<std::uint64_t>(num_embeddings[i]);
        const std::uint64_t blocks = (rows + file.rows_per_block_ - 1) / file.rows_per_block_;
        meta_check.tensor(
            i, "layers." + std::to_string(layer_ids[i]) + ".engram.rows", gguf::Type::I8, {engram_block_bytes, blocks});
        file.layer_ids_.push_back(layer_ids[i]);
        file.tables_.push_back({rows, tensors[i].offset, {}, {}, {}});
    }

    for (std::size_t j = 0; j < hash_tensors.size(); ++j) {
        const auto& ne = tensors[n + j].ne;
        meta_check.tensor(n + j, std::string(hash_tensors[j]), gguf::Type::I64, {ne.empty() ? 0 : ne[0], n});
    }
    meta_check.equal("engram_offsets.weight ne[0]", tensors[n + 2].ne[0], tensors[n + 1].ne[0]);
    meta_check.sources(n_tensors);

    file.read_hash(tensors[n], &Table::multipliers);
    file.read_hash(tensors[n + 1], &Table::primes);
    file.read_hash(tensors[n + 2], &Table::offsets);
    // Every bucket inside its table, so every row id a policy computes is a row of it.
    for (std::size_t i = 0; i < n; ++i) {
        const Table& t = file.tables_[i];
        for (std::size_t c = 0; c < t.primes.size(); ++c) {
            const std::int64_t o = t.offsets[c], p = t.primes[c];
            if (o < 0 || p < 1 || static_cast<std::uint64_t>(o) + static_cast<std::uint64_t>(p) > t.rows) {
                meta_check.fail(
                    "engram_offsets.weight[" + str(i) + "][" + str(c) + "] " + std::to_string(o) +
                    " and engram_primes.weight[" + str(i) + "][" + str(c) + "] " + std::to_string(p) +
                    ": not 0 <= offset, 1 <= prime, offset + prime <= " + key("num_embeddings") + "[" + str(i) + "] " +
                    str(t.rows));
            }
        }
    }
    return file;
}

void EngramFile::read_hash(const gguf::TensorInfo& t, std::vector<std::int64_t> Table::* field) {
    // An (n tables, N) hash tensor in numpy order: row i to field of table i.
    std::vector<std::int64_t> values(t.size / sizeof(std::int64_t));
    reader_.read(t.offset, std::as_writable_bytes(std::span(values)));
    const std::size_t per_table = values.size() / tables_.size();
    for (std::size_t i = 0; i < tables_.size(); ++i) {
        const auto first = values.begin() + static_cast<std::ptrdiff_t>(i * per_table);
        (tables_[i].*field).assign(first, first + static_cast<std::ptrdiff_t>(per_table));
    }
}

const EngramFile::Table& EngramFile::table(int layer) const {
    for (std::size_t i = 0; i < tables_.size(); ++i) {
        if (layer_ids_[i] == layer) {
            return tables_[i];
        }
    }
    throw std::out_of_range("EngramFile: layer " + std::to_string(layer) + " has no Engram table");
}

const EngramFile::Table& EngramFile::table(int layer, std::uint64_t row) const {
    const Table& t = table(layer);
    if (row >= t.rows) {
        throw std::out_of_range(
            "EngramFile: row " + str(row) + " of layer " + std::to_string(layer) + ", which has " + str(t.rows));
    }
    return t;
}

std::uint64_t EngramFile::rows(int layer) const { return table(layer).rows; }

std::uint64_t EngramFile::row_offset(int layer, std::uint64_t row) const {
    return table(layer, row).offset + row / rows_per_block_ * engram_block_bytes + row % rows_per_block_ * row_bytes_;
}

void EngramFile::read_row(int layer, std::uint64_t row, std::span<std::byte> dst) const {
    if (dst.size() != row_bytes_) {
        throw std::invalid_argument(
            "EngramFile::read_row: " + str(dst.size()) + " B for a row of " + str(row_bytes_) + " B");
    }
    const Table& t = table(layer, row);
    // Scratch only, so one buffer per thread serves every EngramFile.
    thread_local io::AlignedBuffer buf;
    const auto block =
        reader_.read_into(t.offset + row / rows_per_block_ * engram_block_bytes, engram_block_bytes, buf);
    std::copy_n(
        block.begin() + static_cast<std::ptrdiff_t>(row % rows_per_block_ * row_bytes_), row_bytes_, dst.begin());
}

std::span<const std::int64_t> EngramFile::primes(int layer) const { return table(layer).primes; }

std::span<const std::int64_t> EngramFile::offsets(int layer) const { return table(layer).offsets; }

std::span<const std::int64_t> EngramFile::multipliers(int layer) const { return table(layer).multipliers; }

}  // namespace ttiom
