// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/route_prefill.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "ops/route_prefill/plan.hpp"
#include "ops/route_prefill/route_prefill_kernel_sources.hpp"
#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t kReaderKernelIdx = 0U;
constexpr std::uint32_t kWriterKernelIdx = 1U;
constexpr std::uint32_t kSemMerge = 0U;
constexpr std::uint32_t kSemTileReady = 1U;
constexpr std::uint32_t kSemTileDone = 2U;
constexpr std::uint32_t kSemP2Go = 3U;
constexpr std::uint32_t kSemP2Done = 4U;
constexpr std::uint32_t kSemP2Peer = 5U;

std::uint32_t noc_alignment() { return std::max(hal::get_dram_alignment(), hal::get_l1_alignment()); }

detail::RoutePrefillDtype classify_dtype(DataType dt) {
    switch (dt) {
        case DataType::FLOAT32: return detail::RoutePrefillDtype::Float32;
        case DataType::UINT32: return detail::RoutePrefillDtype::Uint32;
        case DataType::UINT16: return detail::RoutePrefillDtype::Uint16;
        default: return detail::RoutePrefillDtype::Other;
    }
}

detail::RoutePrefillLayout classify_layout(Layout layout) {
    switch (layout) {
        case Layout::TILE: return detail::RoutePrefillLayout::Tile;
        case Layout::ROW_MAJOR: return detail::RoutePrefillLayout::RowMajor;
        default: return detail::RoutePrefillLayout::Other;
    }
}

std::vector<std::uint32_t> shape_vec(const ttnn::Shape& s) {
    std::vector<std::uint32_t> out(s.rank());
    for (std::size_t i = 0; i < s.rank(); ++i) {
        out[i] = s[i];
    }
    return out;
}

detail::RoutePrefillTensorMeta extract_meta(const Tensor& t, ttnn::MeshDevice* expected_dev) {
    detail::RoutePrefillTensorMeta m;
    m.is_device = (t.storage_type() == ttnn::StorageType::DEVICE && t.device() != nullptr && t.buffer() != nullptr);
    m.same_device = (expected_dev == nullptr || (m.is_device && t.device() == expected_dev));
    if (m.is_device) {
        m.is_dram = (t.memory_config().buffer_type() == BufferType::DRAM);
        m.is_interleaved = (t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED);
        m.page_size = static_cast<std::uint32_t>(t.buffer()->page_size());
        m.buf_addr = t.buffer()->address();
        m.buf_size = t.buffer()->aligned_size_per_bank();
    } else {
        m.is_dram = false;
        m.is_interleaved = false;
    }
    m.dtype = classify_dtype(t.dtype());
    m.layout = classify_layout(t.layout());
    m.logical_shape = shape_vec(t.logical_shape());
    m.padded_shape = shape_vec(t.padded_shape());
    if (t.layout() == Layout::TILE) {
        const Tile tile = t.tensor_spec().tile();
        m.tile_h = tile.get_height();
        m.tile_w = tile.get_width();
        m.face_h = tile.get_face_shape()[0];
        m.face_w = tile.get_face_shape()[1];
    }
    return m;
}

std::uint32_t validate_tensors(
    const Tensor& probs,
    const Tensor& live_rows,
    const Tensor& slot_map,
    const Tensor& eligibility,
    const RoutePrefillTables& out,
    const RoutePrefillConfig& cfg) {
    ttnn::MeshDevice* const dev = (probs.storage_type() == ttnn::StorageType::DEVICE) ? probs.device() : nullptr;
    detail::RoutePrefillMeta meta;
    meta.probs = extract_meta(probs, nullptr);
    meta.live_rows = extract_meta(live_rows, dev);
    meta.slot_map = extract_meta(slot_map, dev);
    meta.eligibility = extract_meta(eligibility, dev);
    meta.slot_counts = extract_meta(out.slot_counts, dev);
    meta.slot_offsets = extract_meta(out.slot_offsets, dev);
    meta.gather_rows = extract_meta(out.gather_rows, dev);
    meta.gather_weights = extract_meta(out.gather_weights, dev);
    meta.target_planes = extract_meta(out.target_planes, dev);
    meta.picks_out = extract_meta(out.picks_out, dev);

    const std::uint32_t rows = detail::validate_route_prefill_meta(meta, cfg);
    const std::uint32_t align = noc_alignment();
    if (live_rows.buffer()->aligned_page_size() > align) {
        throw std::invalid_argument("route_prefill: live_rows aligned page size exceeds NOC alignment");
    }

    const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
    (void)detail::plan_route_prefill(
        rows, cfg.k, dev_info.grid_x * dev_info.grid_y, dev_info.l1_available_bytes, align);
    return rows;
}

struct RoutePrefillDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t layer = 0U;
        std::uint32_t k = detail::kRoutePrefillTopK;
        std::uint32_t rows = 0U;
    };
    struct tensor_args_t {
        const Tensor& probs;
        const Tensor& live_rows;
        const Tensor& slot_map;
        const Tensor& eligibility;
        const Tensor& slot_counts;
        const Tensor& slot_offsets;
        const Tensor& gather_rows;
        const Tensor& gather_weights;
        const Tensor& target_planes;
        const Tensor& picks_out;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*out*/) {
            ttnn::MeshDevice* const dev = args.probs.device();
            const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
            const std::uint32_t align = noc_alignment();
            const detail::RoutePrefillPlan plan = detail::plan_route_prefill(
                attrs.rows, attrs.k, dev_info.grid_x * dev_info.grid_y, dev_info.l1_available_bytes, align);

            const CoreCoord grid = dev->compute_with_storage_grid_size();
            const CoreRangeSet core_set = num_cores_to_corerangeset(plan.num_cores, grid, /*row_wise=*/true);
            const std::vector<CoreCoord> cores = corerange_to_cores(core_set, plan.num_cores, /*row_wise=*/true);
            const CoreCoord merge_phys = dev->worker_core_from_logical_core(cores[0]);

            constexpr std::uint32_t cb_worker = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_merge = tt::CBIndex::c_1;

            ProgramDescriptor desc;
            desc.cbs.push_back(CBDescriptor{
                .total_size = plan.cb_worker_bytes,
                .core_ranges = core_set,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_worker),
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = plan.cb_worker_bytes,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });
            desc.cbs.push_back(CBDescriptor{
                .total_size = plan.cb_merge_bytes,
                .core_ranges = core_set,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_merge),
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = plan.cb_merge_bytes,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            for (std::uint32_t sem_id : {kSemMerge, kSemTileReady, kSemTileDone, kSemP2Go, kSemP2Done, kSemP2Peer}) {
                desc.semaphores.push_back(SemaphoreDescriptor{
                    .id = sem_id, .core_type = tt::CoreType::WORKER, .core_ranges = core_set, .initial_value = 0U});
            }

            std::array<std::uint32_t, 8> p2_xy{};
            for (std::uint32_t p = 0U; p < plan.num_p2_cores; ++p) {
                const CoreCoord phys = dev->worker_core_from_logical_core(cores[p]);
                p2_xy[p] = (static_cast<std::uint32_t>(phys.x) << 16U) | (static_cast<std::uint32_t>(phys.y) & 0xFFFFU);
            }

            Buffer* const probs_buf = args.probs.buffer();
            Buffer* const live_buf = args.live_rows.buffer();
            Buffer* const smap_buf = args.slot_map.buffer();
            Buffer* const elig_buf = args.eligibility.buffer();
            Buffer* const picks_buf = args.picks_out.buffer();
            Buffer* const sc_buf = args.slot_counts.buffer();
            Buffer* const so_buf = args.slot_offsets.buffer();
            Buffer* const gr_buf = args.gather_rows.buffer();
            Buffer* const gw_buf = args.gather_weights.buffer();
            Buffer* const tp_buf = args.target_planes.buffer();

            KernelDescriptor reader;
            reader.kernel_source =
                std::string(route_prefill_kernels::route_prefill_common) + "\n" + route_prefill_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = core_set;
            reader.compile_time_args = {
                cb_worker,
                cb_merge,
                align,
                attrs.rows,
                plan.num_cores,
                plan.num_p2_cores,
                static_cast<std::uint32_t>(live_buf->aligned_page_size()),
                kSemMerge,
                kSemTileReady,
                kSemTileDone,
                kSemP2Go,
                kSemP2Done,
                kSemP2Peer,
                p2_xy[0],
                p2_xy[1],
                p2_xy[2],
                p2_xy[3],
                p2_xy[4],
                p2_xy[5],
                p2_xy[6],
                p2_xy[7],
            };
            TensorAccessorArgs(*probs_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*live_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*smap_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*elig_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*picks_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*sc_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*so_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*gr_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*gw_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*tp_buf).append_to(reader.compile_time_args);
            reader.config = ReaderConfigDescriptor{};
            reader.common_runtime_args = {
                probs_buf->address(),
                live_buf->address(),
                smap_buf->address(),
                elig_buf->address(),
                picks_buf->address(),
                sc_buf->address(),
                so_buf->address(),
                gr_buf->address(),
                gw_buf->address(),
                tp_buf->address(),
                attrs.layer,
            };
            reader.runtime_args.reserve(plan.num_cores);

            KernelDescriptor writer;
            writer.kernel_source =
                std::string(route_prefill_kernels::route_prefill_common) + "\n" + route_prefill_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = core_set;
            writer.compile_time_args = {
                cb_worker,
                cb_merge,
                align,
                attrs.rows,
                plan.num_p2_cores,
                kSemTileReady,
                kSemTileDone,
                kSemP2Go,
                kSemP2Done,
                kSemP2Peer,
                p2_xy[0],
                p2_xy[1],
                p2_xy[2],
                p2_xy[3],
                p2_xy[4],
                p2_xy[5],
                p2_xy[6],
                p2_xy[7],
            };
            TensorAccessorArgs(*picks_buf).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};
            writer.common_runtime_args = {
                picks_buf->address(),
                attrs.layer,
            };
            writer.runtime_args.reserve(plan.num_cores);

            for (std::uint32_t cid = 0U; cid < plan.num_cores; ++cid) {
                const auto [tr_begin, tr_end] = plan.core_tile_ranges[cid];
                KernelDescriptor::CoreRuntimeArgs core_args{
                    cid,
                    tr_begin,
                    tr_end,
                    static_cast<std::uint32_t>(merge_phys.x),
                    static_cast<std::uint32_t>(merge_phys.y),
                };
                reader.runtime_args.emplace_back(cores[cid], core_args);
                writer.runtime_args.emplace_back(cores[cid], std::move(core_args));
            }

            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            return desc;
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& /*out*/,
            const std::optional<ttnn::MeshCoordinate>&) {
            auto& r = GetCommonRuntimeArgs(program, kReaderKernelIdx);
            r[0] = args.probs.buffer()->address();
            r[1] = args.live_rows.buffer()->address();
            r[2] = args.slot_map.buffer()->address();
            r[3] = args.eligibility.buffer()->address();
            r[4] = args.picks_out.buffer()->address();
            r[5] = args.slot_counts.buffer()->address();
            r[6] = args.slot_offsets.buffer()->address();
            r[7] = args.gather_rows.buffer()->address();
            r[8] = args.gather_weights.buffer()->address();
            r[9] = args.target_planes.buffer()->address();
            r[10] = attrs.layer;

            auto& w = GetCommonRuntimeArgs(program, kWriterKernelIdx);
            w[0] = args.picks_out.buffer()->address();
            w[1] = attrs.layer;
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    // Exclude buffer addresses and cfg.layer so all 41 layers and swapped buffers share one cached program per R.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.k,
            attrs.rows,
            args.probs.tensor_spec(),
            args.live_rows.tensor_spec(),
            args.slot_map.tensor_spec(),
            args.eligibility.tensor_spec(),
            args.slot_counts.tensor_spec(),
            args.slot_offsets.tensor_spec(),
            args.gather_rows.tensor_spec(),
            args.gather_weights.tensor_spec(),
            args.target_planes.tensor_spec(),
            args.picks_out.tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.slot_counts.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.slot_counts;
    }
};

}  // namespace

void route_prefill(
    const ttnn::Tensor& probs,
    const ttnn::Tensor& live_rows,
    const ttnn::Tensor& slot_map,
    const ttnn::Tensor& eligibility,
    const RoutePrefillTables& out,
    const RoutePrefillConfig& cfg) {
    const std::uint32_t rows = validate_tensors(probs, live_rows, slot_map, eligibility, out, cfg);
    const RoutePrefillDeviceOperation::operation_attributes_t attrs{
        .layer = cfg.layer,
        .k = cfg.k,
        .rows = rows,
    };
    const RoutePrefillDeviceOperation::tensor_args_t args{
        .probs = probs,
        .live_rows = live_rows,
        .slot_map = slot_map,
        .eligibility = eligibility,
        .slot_counts = out.slot_counts,
        .slot_offsets = out.slot_offsets,
        .gather_rows = out.gather_rows,
        .gather_weights = out.gather_weights,
        .target_planes = out.target_planes,
        .picks_out = out.picks_out,
    };
    ttnn::device_operation::launch<RoutePrefillDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
