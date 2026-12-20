// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/slot_sum.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "ops/slot_sum/slot_sum_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t kTileSide = 32;
constexpr std::uint32_t kFp32TileBytes = 4096;
constexpr std::uint32_t kReadBatch = 8;
constexpr std::uint32_t kReaderKernel = 0;
constexpr std::uint32_t kWriterKernel = 1;
constexpr std::uint32_t kComputeKernel = 2;

void validate_tensor_common(const Tensor& t, const char* name) {
    if (t.storage_type() != ttnn::StorageType::DEVICE || t.device() == nullptr || t.buffer() == nullptr) {
        throw std::invalid_argument(std::string("slot_sum: ") + name + " must be a device tensor");
    }
    if (t.dtype() != DataType::FLOAT32) {
        throw std::invalid_argument(std::string("slot_sum: ") + name + " must have FLOAT32 dtype");
    }
    if (t.layout() != Layout::TILE) {
        throw std::invalid_argument(std::string("slot_sum: ") + name + " must have TILE layout");
    }
    if (t.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument(std::string("slot_sum: ") + name + " must have INTERLEAVED memory layout");
    }
    if (t.memory_config().buffer_type() != BufferType::DRAM) {
        throw std::invalid_argument(std::string("slot_sum: ") + name + " must be in DRAM");
    }
    const Tile tile = t.tensor_spec().tile();
    if (tile.get_height() != kTileSide || tile.get_width() != kTileSide || tile.get_face_shape()[0] != 16 ||
        tile.get_face_shape()[1] != 16 || t.buffer()->page_size() != kFp32TileBytes) {
        throw std::invalid_argument(std::string("slot_sum: ") + name + " must use 32x32 FLOAT32 tiles of 16x16 faces");
    }
}

CoreRangeSet validate_and_resolve_grid(
    const Tensor& src, const Tensor& out, const std::optional<CoreRangeSet>& sub_core_grids) {
    validate_tensor_common(src, "src");
    validate_tensor_common(out, "out");
    if (src.device() != out.device()) {
        throw std::invalid_argument("slot_sum: src and out must reside on the same device");
    }

    const auto& s = src.logical_shape();
    const auto& o = out.logical_shape();
    if (s.rank() != 4) {
        throw std::invalid_argument("slot_sum: src must have rank 4");
    }
    if (o.rank() != 4) {
        throw std::invalid_argument("slot_sum: out must have rank 4");
    }
    if (s[0] != 1 || s[1] < 1 || s[2] < kTileSide || s[2] % kTileSide != 0 || s[3] < kTileSide ||
        s[3] % kTileSide != 0) {
        throw std::invalid_argument(
            "slot_sum: src must have shape [1, S, R, W] with S >= 1 and R, W positive multiples of 32");
    }
    if (src.padded_shape() != s) {
        throw std::invalid_argument("slot_sum: src padded_shape must match logical_shape");
    }
    if (o[0] != 1 || o[1] != 1 || o[2] != s[2] || o[3] != s[3]) {
        throw std::invalid_argument("slot_sum: out must have shape [1, 1, R, W] matching src");
    }
    if (out.padded_shape() != o) {
        throw std::invalid_argument("slot_sum: out padded_shape must match logical_shape");
    }

    const std::uint64_t ht = s[2] / kTileSide;
    const std::uint64_t wt = s[3] / kTileSide;
    const std::uint64_t num_output_tiles = ht * wt;
    if (num_output_tiles == 0 || std::uint64_t{s[1]} > std::numeric_limits<std::uint32_t>::max() / num_output_tiles) {
        throw std::invalid_argument("slot_sum: total tile count overflows uint32_t");
    }

    const Buffer* src_buf = src.buffer();
    const Buffer* out_buf = out.buffer();
    const std::uint64_t src_lo = src_buf->address();
    const std::uint64_t src_hi = src_lo + src_buf->aligned_size_per_bank();
    const std::uint64_t out_lo = out_buf->address();
    const std::uint64_t out_hi = out_lo + out_buf->aligned_size_per_bank();
    if (src_buf == out_buf || (src_lo < out_hi && out_lo < src_hi)) {
        throw std::invalid_argument("slot_sum: src and out must not alias or overlap in device memory");
    }

    const CoreCoord grid = src.device()->compute_with_storage_grid_size();
    const CoreRange full_range({0, 0}, {grid.x - 1, grid.y - 1});
    if (sub_core_grids.has_value()) {
        if (sub_core_grids->empty()) {
            throw std::invalid_argument("slot_sum: sub_core_grids must be non-empty");
        }
        if (!full_range.contains(*sub_core_grids)) {
            throw std::invalid_argument("slot_sum: sub_core_grids must be contained in the device compute grid");
        }
        return *sub_core_grids;
    }
    return CoreRangeSet(full_range);
}

std::uint32_t output_tile_count(const Tensor& out) {
    const auto& o = out.logical_shape();
    return (o[2] / kTileSide) * (o[3] / kTileSide);
}

struct SlotSumDeviceOperation {
    struct operation_attributes_t {
        CoreRangeSet worker_grid;
    };
    struct tensor_args_t {
        const Tensor& src;
        std::optional<Tensor> out;  // preallocated by the caller, written in place
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            Buffer* src_buf = args.src.buffer();
            Buffer* out_buf = out.buffer();
            const std::uint32_t num_slots = args.src.logical_shape()[1];
            const std::uint32_t num_output_tiles = output_tile_count(out);

            const auto [num_cores, used_cores, group1, group2, per_core1, per_core2] =
                split_work_to_cores(attrs.worker_grid, num_output_tiles, /*row_wise=*/false);
            const std::vector<CoreCoord> cores = corerange_to_cores(used_cores, num_cores, /*row_wise=*/false);

            constexpr std::uint32_t cb_in = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_1;

            ProgramDescriptor desc;
            desc.cbs.push_back(CBDescriptor{
                .total_size = 2 * kReadBatch * kFp32TileBytes,
                .core_ranges = used_cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_in),
                    .data_format = tt::DataFormat::Float32,
                    .page_size = kFp32TileBytes,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });
            desc.cbs.push_back(CBDescriptor{
                .total_size = 2 * kFp32TileBytes,
                .core_ranges = used_cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_out),
                    .data_format = tt::DataFormat::Float32,
                    .page_size = kFp32TileBytes,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            KernelDescriptor reader;
            reader.kernel_source = slot_sum_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = used_cores;
            reader.compile_time_args = {cb_in, num_output_tiles, kReadBatch};
            TensorAccessorArgs(*src_buf).append_to(reader.compile_time_args);
            reader.config = ReaderConfigDescriptor{};

            KernelDescriptor writer;
            writer.kernel_source = slot_sum_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = used_cores;
            writer.compile_time_args = {cb_out};
            TensorAccessorArgs(*out_buf).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            KernelDescriptor compute;
            compute.kernel_source = slot_sum_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = used_cores;
            compute.compile_time_args = {cb_in, cb_out, kReadBatch};
            ComputeConfigDescriptor::UnpackToDestModes to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            to_dest[cb_in] = UnpackToDestMode::UnpackToDestFp32;
            compute.config = ComputeConfigDescriptor{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = std::move(to_dest),
                .math_approx_mode = false};

            std::uint32_t tile_start = 0;
            for (const CoreCoord& core : cores) {
                const std::uint32_t n = group1.contains(core) ? per_core1 : per_core2;
                reader.emplace_runtime_args(core, {src_buf, tile_start, n, num_slots});
                writer.emplace_runtime_args(core, {out_buf, tile_start, n});
                compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{n, num_slots});
                tile_start += n;
            }

            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            const std::uint32_t src_addr = args.src.buffer()->address();
            const std::uint32_t out_addr = out.buffer()->address();
            const std::uint32_t num_slots = args.src.logical_shape()[1];
            const std::uint32_t num_output_tiles = output_tile_count(out);

            const auto [num_cores, used_cores, group1, group2, per_core1, per_core2] =
                split_work_to_cores(attrs.worker_grid, num_output_tiles, /*row_wise=*/false);
            const std::vector<CoreCoord> cores = corerange_to_cores(used_cores, num_cores, /*row_wise=*/false);

            for (const CoreCoord& core : cores) {
                auto& r = GetRuntimeArgs(program, kReaderKernel, core);
                r[0] = src_addr;
                r[3] = num_slots;
                auto& w = GetRuntimeArgs(program, kWriterKernel, core);
                w[0] = out_addr;
                auto& c = GetRuntimeArgs(program, kComputeKernel, core);
                c[1] = num_slots;
            }
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& out_of(const tensor_args_t& args) {
        TT_FATAL(args.out.has_value(), "slot_sum: the out tensor is missing");
        return *args.out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(out_of(args).tensor_spec(), attrs.worker_grid);
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args);
    }
};

}  // namespace

void slot_sum(
    const ttnn::Tensor& src, const ttnn::Tensor& out, const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids) {
    CoreRangeSet worker_grid = validate_and_resolve_grid(src, out, sub_core_grids);
    ttnn::device_operation::launch<SlotSumDeviceOperation>(
        SlotSumDeviceOperation::operation_attributes_t{std::move(worker_grid)},
        SlotSumDeviceOperation::tensor_args_t{src, out});
}

}  // namespace ttiom::ops
