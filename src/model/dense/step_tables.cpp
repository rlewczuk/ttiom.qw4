// SPDX-License-Identifier: Apache-2.0

#include "model/dense/step_tables.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <utility>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tensor/mesh_tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

namespace ttiom::models::qwen4 {

namespace detail {

void pack_interleaved_table(
    std::span<const std::uint32_t> src,
    std::uint64_t page_size,
    std::uint64_t num_pages,
    std::uint64_t bank_offset,
    std::uint64_t num_banks,
    std::uint64_t align,
    std::span<std::uint32_t> staging) {
    constexpr std::uint64_t kWord = sizeof(std::uint32_t);
    if (align == 0U || align % kWord != 0U || num_banks == 0U || page_size == 0U || page_size % kWord != 0U ||
        bank_offset % align != 0U) {
        throw std::invalid_argument("qwen4 step tables: invalid interleaved packing geometry");
    }
    const std::uint64_t page_words = page_size / kWord;
    if (src.size() != num_pages * page_words) {
        throw std::invalid_argument("qwen4 step tables: source size does not match page geometry");
    }
    const std::uint64_t per_bank = interleaved_per_bank_bytes(page_size, num_pages, num_banks, align);
    const std::uint64_t required_words = ((bank_offset + per_bank) * num_banks) / kWord;
    if (staging.size() < required_words) {
        throw std::invalid_argument("qwen4 step tables: staging buffer too small for table");
    }
    const std::uint64_t align_words = align / kWord;
    const std::uint64_t aligned_page = align_up(page_size, align);
    for (std::uint64_t p = 0; p < num_pages; ++p) {
        const std::uint64_t bank = p % num_banks;
        const std::uint64_t base_bo = bank_offset + ((p / num_banks) * aligned_page);
        const std::uint64_t src_page_off = p * page_words;
        for (std::uint64_t off = 0; off < page_size; off += align) {
            const std::uint64_t slab_page = (((base_bo + off) / align) * num_banks) + bank;
            const std::uint64_t dst_off = slab_page * align_words;
            const std::uint64_t chunk_words = std::min(align, page_size - off) / kWord;
            const std::uint64_t src_off = src_page_off + (off / kWord);
            std::copy_n(src.data() + src_off, chunk_words, staging.data() + dst_off);
            if (chunk_words < align_words) {
                std::fill_n(staging.data() + dst_off + chunk_words, align_words - chunk_words, 0U);
            }
        }
    }
}

void plan_batched_writes(std::span<const TableWriteInfo> tables, WritePlan& out) {
    out.writes.clear();
    out.tables.clear();
    out.run_dirty.clear();
    auto flush_run = [&] {
        if (out.run_dirty.empty()) {
            return;
        }
        const std::size_t begin = out.tables.size();
        if (out.run_dirty.size() == 1U) {
            const TableWriteInfo& only = *out.run_dirty.front();
            out.tables.push_back(only.index);
            out.writes.push_back(PlannedWrite{
                .kind = PlannedWrite::Kind::SingleTable,
                .table_index = only.index,
                .tables_begin = begin,
                .tables_end = out.tables.size()});
        } else {
            for (const TableWriteInfo* t : out.run_dirty) {
                out.tables.push_back(t->index);
            }
            out.writes.push_back(PlannedWrite{
                .kind = PlannedWrite::Kind::SlabSlice,
                .bank_begin = out.run_dirty.front()->bank_offset,
                .bank_end = out.run_dirty.back()->bank_end,
                .tables_begin = begin,
                .tables_end = out.tables.size()});
        }
        out.run_dirty.clear();
    };

    for (const TableWriteInfo& t : tables) {
        if (!t.batched) {
            continue;
        }
        if (t.skip) {
            flush_run();
            continue;
        }
        if (t.dirty) {
            out.run_dirty.push_back(&t);
        }
    }
    flush_run();

    for (const TableWriteInfo& t : tables) {
        if (t.batched || t.skip || !t.dirty) {
            continue;
        }
        const std::size_t begin = out.tables.size();
        out.tables.push_back(t.index);
        out.writes.push_back(PlannedWrite{
            .kind = PlannedWrite::Kind::SingleTable,
            .table_index = t.index,
            .tables_begin = begin,
            .tables_end = out.tables.size()});
    }
}

}  // namespace detail

StepTables::StepTables(ttnn::MeshDevice& device, int R) : device_(&device), R_(R) {
    if (R < 1) {
        throw std::invalid_argument("qwen4 step tables: R must be positive");
    }
    const auto& allocator = device.allocator();
    num_banks_ = allocator->get_num_banks(tt::tt_metal::BufferType::DRAM);
    align_ = allocator->get_alignment(tt::tt_metal::BufferType::DRAM);
    const std::uint64_t min_per_bank =
        R <= 32 ? 8192U : std::max<std::uint64_t>(65536U, static_cast<std::uint64_t>(R) * 128U);
    slab_per_bank_bytes_ = detail::align_up(min_per_bank, align_);
    const std::uint64_t slab_pages = (slab_per_bank_bytes_ / align_) * num_banks_;
    const std::uint64_t align_words = align_ / sizeof(std::uint32_t);
    const tt::tt_metal::TensorSpec slab_spec(
        ttnn::Shape({static_cast<std::uint32_t>(slab_pages), static_cast<std::uint32_t>(align_words)}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    staging_.assign(static_cast<std::size_t>(slab_pages * align_words), 0U);
    slab_ = ttnn::Tensor::from_vector(staging_, slab_spec, device_);
}

const ttnn::Tensor& StepTables::add(std::string name, std::vector<std::uint32_t> shape, bool batched) {
    if (contains(name)) {
        throw std::invalid_argument("qwen4 step tables: " + name + " is taken");
    }
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape(shape),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    const std::uint64_t page_size = spec.compute_page_size_bytes();
    const std::uint64_t packed_bytes = spec.compute_packed_buffer_size_bytes();
    const std::uint64_t num_pages = page_size > 0U ? packed_bytes / page_size : 0U;
    const std::uint64_t per_bank = detail::interleaved_per_bank_bytes(page_size, num_pages, num_banks_, align_);
    const bool use_slab = batched && num_pages > 0U && slab_used_bank_bytes_ + per_bank <= slab_per_bank_bytes_;

    std::vector<std::uint32_t> zeros(spec.logical_shape().volume(), 0U);
    std::uint64_t bank_offset = 0U;
    std::uint64_t bank_end = 0U;
    auto make_tensor = [&]() -> ttnn::Tensor {
        if (!use_slab) {
            return ttnn::Tensor::from_vector(zeros, spec, device_);
        }
        bank_offset = slab_used_bank_bytes_;
        bank_end = bank_offset + per_bank;
        slab_used_bank_bytes_ = bank_end;
        const auto& slab_buf = slab_.device_storage().get_mesh_buffer();
        const tt::tt_metal::distributed::ReplicatedBufferConfig global{.size = packed_bytes};
        const tt::tt_metal::distributed::DeviceLocalBufferConfig local{
            .page_size = page_size, .buffer_type = tt::tt_metal::BufferType::DRAM};
        auto view = tt::tt_metal::distributed::MeshBuffer::create(
            global, local, slab_buf.device(), slab_buf.address() + bank_offset);
        return ttnn::Tensor(tt::tt_metal::MeshTensor::from_buffer(std::move(*view), spec));
    };

    Table t{
        .name = std::move(name),
        .tensor = make_tensor(),
        .written = zeros,
        .hosts = std::vector<std::vector<std::uint32_t>>(static_cast<std::size_t>(chunks_), zeros),
        .page_size = page_size,
        .num_pages = num_pages,
        .bank_offset = bank_offset,
        .bank_end = bank_end,
        .batched = use_slab};
    tables_.push_back(std::move(t));
    return tables_.back().tensor;
}

ttnn::Tensor& StepTables::slab_slice_view(std::uint64_t bank_begin, std::uint64_t bank_end) {
    const auto key = std::make_pair(bank_begin, bank_end);
    if (const auto it = slice_views_.find(key); it != slice_views_.end()) {
        return it->second;
    }
    const std::uint64_t slice_pages = ((bank_end - bank_begin) / align_) * num_banks_;
    const std::uint64_t align_words = align_ / sizeof(std::uint32_t);
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({static_cast<std::uint32_t>(slice_pages), static_cast<std::uint32_t>(align_words)}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    const auto& slab_buf = slab_.device_storage().get_mesh_buffer();
    const tt::tt_metal::distributed::ReplicatedBufferConfig global{.size = slice_pages * align_};
    const tt::tt_metal::distributed::DeviceLocalBufferConfig local{
        .page_size = align_, .buffer_type = tt::tt_metal::BufferType::DRAM};
    auto view = tt::tt_metal::distributed::MeshBuffer::create(
        global, local, slab_buf.device(), slab_buf.address() + bank_begin);
    auto [it, _] =
        slice_views_.emplace(key, ttnn::Tensor(tt::tt_metal::MeshTensor::from_buffer(std::move(*view), spec)));
    return it->second;
}

StepTables::Table& StepTables::find(std::string_view name) {
    const auto it = std::find_if(tables_.begin(), tables_.end(), [&](const Table& t) { return t.name == name; });
    if (it == tables_.end()) {
        throw std::out_of_range("qwen4 step tables: no table " + std::string(name));
    }
    return *it;
}

const StepTables::Table& StepTables::find(std::string_view name) const {
    return const_cast<StepTables*>(this)->find(name);  // NOLINT(cppcoreguidelines-pro-type-const-cast)
}

const ttnn::Tensor& StepTables::tensor(std::string_view name) const { return find(name).tensor; }

ttnn::Tensor& StepTables::mutable_tensor(std::string_view name) { return find(name).tensor; }

bool StepTables::contains(std::string_view name) const {
    return std::any_of(tables_.begin(), tables_.end(), [&](const Table& t) { return t.name == name; });
}

void StepTables::set_skip(std::string_view name, bool skip) { find(name).skip = skip; }

void StepTables::invalidate(std::string_view name) { find(name).dirty = true; }

void StepTables::chunks(int n) {
    if (n < 1) {
        throw std::invalid_argument("qwen4 step tables: a step of no chunks");
    }
    for (Table& t : tables_) {
        if (t.hosts.size() < static_cast<std::size_t>(n)) {
            t.hosts.resize(static_cast<std::size_t>(n), t.written);
        }
    }
    chunks_ = n;
}

std::vector<std::uint32_t>& StepTables::host(std::string_view name, int chunk) {
    if (chunk < 0 || chunk >= chunks_) {
        throw std::out_of_range("qwen4 step tables: chunk " + std::to_string(chunk) + " of " + std::to_string(chunks_));
    }
    return find(name).hosts[static_cast<std::size_t>(chunk)];
}

const std::vector<std::uint32_t>& StepTables::host(std::string_view name, int chunk) const {
    return const_cast<StepTables*>(this)->host(name, chunk);  // NOLINT(cppcoreguidelines-pro-type-const-cast)
}

StepTables::WriteResult StepTables::write(int chunk) {
    if (chunk < 0 || chunk >= chunks_) {
        throw std::out_of_range("qwen4 step tables: chunk " + std::to_string(chunk) + " of " + std::to_string(chunks_));
    }
    write_info_.clear();
    write_info_.reserve(tables_.size());
    for (std::size_t i = 0; i < tables_.size(); ++i) {
        const Table& t = tables_[i];
        bool is_dirty = false;
        if (!t.skip) {
            const std::vector<std::uint32_t>& host = t.hosts[static_cast<std::size_t>(chunk)];
            if (host.size() != t.written.size()) {
                throw std::invalid_argument("qwen4 step tables: " + t.name + "'s host values changed size");
            }
            is_dirty = t.dirty || host != t.written;
        }
        write_info_.push_back(detail::TableWriteInfo{
            .index = i,
            .bank_offset = t.bank_offset,
            .bank_end = t.bank_end,
            .batched = t.batched,
            .skip = t.skip,
            .dirty = is_dirty});
    }

    detail::plan_batched_writes(write_info_, write_plan_);
    WriteResult result{};
    auto& cq0 = device_->mesh_command_queue(0);
    for (const detail::PlannedWrite& w : write_plan_.writes) {
        if (w.kind == detail::PlannedWrite::Kind::SingleTable) {
            Table& t = tables_[w.table_index];
            const std::vector<std::uint32_t>& host = t.hosts[static_cast<std::size_t>(chunk)];
            if (t.batched) {
                detail::pack_interleaved_table(
                    host, t.page_size, t.num_pages, t.bank_offset, num_banks_, align_, staging_);
            }
            ttnn::copy_to_device(cq0, reinterpret_cast<const std::byte*>(host.data()), t.tensor);
            std::copy(host.begin(), host.end(), t.written.begin());
            t.dirty = false;
            ++result.writes;
            result.bytes += host.size() * sizeof(std::uint32_t);
        } else {
            for (const std::size_t idx : write_plan_.write_tables(w)) {
                Table& t = tables_[idx];
                const std::vector<std::uint32_t>& host = t.hosts[static_cast<std::size_t>(chunk)];
                detail::pack_interleaved_table(
                    host, t.page_size, t.num_pages, t.bank_offset, num_banks_, align_, staging_);
                std::copy(host.begin(), host.end(), t.written.begin());
                t.dirty = false;
            }
            ttnn::Tensor& slice = slab_slice_view(w.bank_begin, w.bank_end);
            const std::uint64_t staging_word_offset = (w.bank_begin * num_banks_) / sizeof(std::uint32_t);
            ttnn::copy_to_device(cq0, reinterpret_cast<const std::byte*>(staging_.data() + staging_word_offset), slice);
            ++result.writes;
            result.bytes += (w.bank_end - w.bank_begin) * num_banks_;
        }
    }
    return result;
}

}  // namespace ttiom::models::qwen4
