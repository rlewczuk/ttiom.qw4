// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/route_topk.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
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

#include "ops/route_topk/route_topk_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t kNumLayers = 41;
constexpr std::uint32_t kNumExperts = 256;
constexpr std::uint32_t kTopK = 8;
constexpr std::uint32_t kMaxMLiveCap = 16;
constexpr std::uint32_t kTileSide = 32;
constexpr std::uint32_t kFp32TileBytes = 4096;
constexpr std::uint32_t kPicksOutWords = 16;
constexpr std::uint32_t kPicksOutBytes = kPicksOutWords * sizeof(std::uint32_t);
constexpr std::uint32_t kSlotMapRowBytes = kNumExperts * sizeof(std::uint16_t);
constexpr std::uint32_t kEligibilityBytes = kNumLayers * sizeof(std::uint32_t);
constexpr std::uint32_t kKernelIdx = 0;
constexpr std::uint32_t kSemMerge = 0;

constexpr std::array<std::uint32_t, 5> kValidGroups = {8, 16, 32, 64, 128};

std::uint32_t noc_alignment() { return std::max(hal::get_dram_alignment(), hal::get_l1_alignment()); }

std::uint32_t round_up(std::uint32_t n, std::uint32_t a) { return (n + a - 1U) / a * a; }

bool is_valid_groups(std::uint32_t g) {
    return std::find(kValidGroups.begin(), kValidGroups.end(), g) != kValidGroups.end();
}

bool buffers_overlap(const Buffer* a, const Buffer* b) {
    if (a == b) {
        return true;
    }
    const std::uint64_t a_lo = a->address();
    const std::uint64_t a_hi = a_lo + a->aligned_size_per_bank();
    const std::uint64_t b_lo = b->address();
    const std::uint64_t b_hi = b_lo + b->aligned_size_per_bank();
    return a_lo < b_hi && b_lo < a_hi;
}

void validate_device_dram_interleaved(const Tensor& t, const char* name, IDevice* expected_dev) {
    if (t.storage_type() != ttnn::StorageType::DEVICE || t.device() == nullptr || t.buffer() == nullptr) {
        throw std::invalid_argument(std::string("route_topk: ") + name + " must be a device tensor");
    }
    if (expected_dev != nullptr && t.device() != expected_dev) {
        throw std::invalid_argument(std::string("route_topk: ") + name + " must reside on the same device as probs");
    }
    if (t.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument(std::string("route_topk: ") + name + " must have INTERLEAVED memory layout");
    }
    if (t.memory_config().buffer_type() != BufferType::DRAM) {
        throw std::invalid_argument(std::string("route_topk: ") + name + " must be in DRAM");
    }
}

void validate_fp32_tile(const Tensor& t, const char* name) {
    if (t.dtype() != DataType::FLOAT32) {
        throw std::invalid_argument(std::string("route_topk: ") + name + " must have FLOAT32 dtype");
    }
    if (t.layout() != Layout::TILE) {
        throw std::invalid_argument(std::string("route_topk: ") + name + " must have TILE layout");
    }
    const Tile tile = t.tensor_spec().tile();
    if (tile.get_height() != kTileSide || tile.get_width() != kTileSide || tile.get_face_shape()[0] != 16 ||
        tile.get_face_shape()[1] != 16 || t.buffer()->page_size() != kFp32TileBytes) {
        throw std::invalid_argument(
            std::string("route_topk: ") + name + " must use 32x32 FLOAT32 tiles of 16x16 faces");
    }
}

void validate_rm_tensor(const Tensor& t, DataType dtype, const char* name) {
    if (t.dtype() != dtype) {
        throw std::invalid_argument(std::string("route_topk: ") + name + " has wrong dtype");
    }
    if (t.layout() != Layout::ROW_MAJOR) {
        throw std::invalid_argument(std::string("route_topk: ") + name + " must have ROW_MAJOR layout");
    }
    if (t.padded_shape() != t.logical_shape()) {
        throw std::invalid_argument(std::string("route_topk: ") + name + " padded_shape must match logical_shape");
    }
}

void validate_u32_scalar_rm(const Tensor& t, const char* name) {
    validate_rm_tensor(t, DataType::UINT32, name);
    const auto& s = t.logical_shape();
    if (s.rank() != 1 || s[0] != 1 || t.buffer()->page_size() != sizeof(std::uint32_t)) {
        throw std::invalid_argument(std::string("route_topk: ") + name + " must have shape [1]");
    }
}

std::uint32_t validate_inputs(
    const Tensor& probs,
    const Tensor& live_rows,
    const Tensor& slot_map,
    const Tensor& eligibility,
    const Tensor& picks_out,
    const std::optional<RouteTopkBTable>& b_tables,
    const RouteTopkConfig& cfg,
    const std::optional<Tensor>& active_row) {
    if (cfg.layer >= kNumLayers) {
        throw std::invalid_argument("route_topk: cfg.layer must be in [0, 40]");
    }
    if (cfg.k != kTopK) {
        throw std::invalid_argument("route_topk: cfg.k must be 8");
    }
    if (cfg.m_live_cap == 0U || cfg.m_live_cap > kMaxMLiveCap) {
        throw std::invalid_argument("route_topk: cfg.m_live_cap must be in [1, 16]");
    }
    if (active_row.has_value() && cfg.m_live_cap > 1U) {
        throw std::invalid_argument("route_topk: active_row is only supported when cfg.m_live_cap == 1");
    }

    validate_device_dram_interleaved(probs, "probs", nullptr);
    IDevice* const dev = probs.device();
    validate_device_dram_interleaved(live_rows, "live_rows", dev);
    validate_device_dram_interleaved(slot_map, "slot_map", dev);
    validate_device_dram_interleaved(eligibility, "eligibility", dev);
    validate_device_dram_interleaved(picks_out, "picks_out", dev);

    // probs: [1, 1, 32, 256] FLOAT32 TILE
    validate_fp32_tile(probs, "probs");
    {
        const auto& s = probs.logical_shape();
        if (s.rank() != 4 || s[0] != 1 || s[1] != 1 || s[2] != kTileSide || s[3] != kNumExperts ||
            probs.padded_shape() != s) {
            throw std::invalid_argument("route_topk: probs must have shape [1, 1, 32, 256]");
        }
    }

    // live_rows: [1] UINT32 ROW_MAJOR
    validate_u32_scalar_rm(live_rows, "live_rows");

    // slot_map: [41, 256] UINT16 ROW_MAJOR
    validate_rm_tensor(slot_map, DataType::UINT16, "slot_map");
    {
        const auto& s = slot_map.logical_shape();
        if (s.rank() != 2 || s[0] != kNumLayers || s[1] != kNumExperts ||
            slot_map.buffer()->page_size() != kSlotMapRowBytes) {
            throw std::invalid_argument("route_topk: slot_map must have shape [41, 256]");
        }
    }

    // eligibility: [41] UINT32 ROW_MAJOR
    validate_rm_tensor(eligibility, DataType::UINT32, "eligibility");
    {
        const auto& s = eligibility.logical_shape();
        if (s.rank() != 1 || s[0] != kNumLayers || eligibility.buffer()->page_size() != kEligibilityBytes) {
            throw std::invalid_argument("route_topk: eligibility must have shape [41]");
        }
    }

    // picks_out: [41, m_live_cap, 16] UINT32 ROW_MAJOR
    validate_rm_tensor(picks_out, DataType::UINT32, "picks_out");
    {
        const auto& s = picks_out.logical_shape();
        if (s.rank() != 3 || s[0] != kNumLayers || s[1] != cfg.m_live_cap || s[2] != kPicksOutWords ||
            picks_out.buffer()->page_size() != kPicksOutBytes) {
            throw std::invalid_argument("route_topk: picks_out must have shape [41, m_live_cap, 16]");
        }
    }

    if (active_row.has_value()) {
        validate_device_dram_interleaved(*active_row, "active_row", dev);
        validate_u32_scalar_rm(*active_row, "active_row");
    }

    std::uint32_t groups = 0;
    if (b_tables.has_value()) {
        const Tensor& idx = b_tables->idx;
        const Tensor& gw = b_tables->group_weights;
        validate_device_dram_interleaved(idx, "b_tables.idx", dev);
        validate_device_dram_interleaved(gw, "b_tables.group_weights", dev);

        validate_rm_tensor(idx, DataType::UINT16, "b_tables.idx");
        const auto& is = idx.logical_shape();
        if (is.rank() != 4 || is[0] != 1 || is[1] != 1 || is[2] != 1 || !is_valid_groups(is[3]) ||
            idx.buffer()->page_size() != is[3] * sizeof(std::uint16_t)) {
            throw std::invalid_argument(
                "route_topk: b_tables.idx must have shape [1, 1, 1, G] with G in {8, 16, 32, 64, 128}");
        }
        groups = is[3];

        validate_fp32_tile(gw, "b_tables.group_weights");
        const auto& gs = gw.logical_shape();
        const auto& gp = gw.padded_shape();
        if (gs.rank() != 4 || gs[0] != 1 || gs[1] != groups || gs[2] != kTileSide || gs[3] != 1 || gp.rank() != 4 ||
            gp[0] != 1 || gp[1] != groups || gp[2] != kTileSide || gp[3] != kTileSide) {
            throw std::invalid_argument(
                "route_topk: b_tables.group_weights must have logical shape [1, G, 32, 1] and padded [1, G, 32, 32]");
        }
    }

    // Output buffers must not alias or overlap any input buffer or each other.
    const std::array<const Buffer*, 5> input_bufs = {
        probs.buffer(),
        live_rows.buffer(),
        slot_map.buffer(),
        eligibility.buffer(),
        active_row.has_value() ? active_row->buffer() : nullptr,
    };
    const Buffer* const picks_buf = picks_out.buffer();
    for (const Buffer* in : input_bufs) {
        if (in != nullptr && buffers_overlap(picks_buf, in)) {
            throw std::invalid_argument("route_topk: picks_out must not alias or overlap any input buffer");
        }
    }
    if (b_tables.has_value()) {
        const Buffer* const idx_buf = b_tables->idx.buffer();
        const Buffer* const gw_buf = b_tables->group_weights.buffer();
        for (const Buffer* in : input_bufs) {
            if (in != nullptr && (buffers_overlap(idx_buf, in) || buffers_overlap(gw_buf, in))) {
                throw std::invalid_argument("route_topk: b_tables outputs must not alias or overlap any input buffer");
            }
        }
        if (buffers_overlap(picks_buf, idx_buf) || buffers_overlap(picks_buf, gw_buf) ||
            buffers_overlap(idx_buf, gw_buf)) {
            throw std::invalid_argument("route_topk: output buffers must not alias or overlap each other");
        }
    }

    return groups;
}

std::uint32_t scratch_cb_bytes(bool has_b_tables, std::uint32_t align) {
    // 3 * align (elig, live, active_row) + 1024 (probs) + 512 (slot_map) + 64 (picks_out)
    std::uint32_t bytes = 3U * align + 1024U + 512U + 64U;
    if (has_b_tables) {
        // + 256 (idx, up to 128 u16) + 512 (8 x 64B weight rows) + 4096 (zero tile / zero row)
        bytes += round_up(128U * sizeof(std::uint16_t), align) + 8U * 64U + kFp32TileBytes;
    }
    return bytes + align;
}

std::uint32_t multi_scratch_cb_bytes(std::uint32_t m_live_cap, bool has_b_tables, std::uint32_t align) {
    // 2 * align (elig, live) + 1024 (probs) + 512 (slot_map) + merge/picks (m_live_cap * 64 or 64)
    std::uint32_t bytes = 2U * align + 1024U + 512U;
    if (!has_b_tables) {
        bytes += 64U;
    } else {
        // merge_l1 (m_live_cap * 64) + idx_l1 (256) + u_l1 (256) + map_l1 (256) + pick_g_l1 (128)
        // + wrows_l1 (m_live_cap * 8 * 64) + ztile_l1 (4096)
        bytes += round_up(m_live_cap * kPicksOutBytes, align);
        bytes += round_up(128U * sizeof(std::uint16_t), align);
        bytes += round_up(128U * sizeof(std::uint16_t), align);
        bytes += round_up(kNumExperts, align);
        bytes += round_up(kMaxMLiveCap * kTopK, align);
        bytes += round_up(m_live_cap * kTopK * 64U, align);
        bytes += kFp32TileBytes;
    }
    return bytes + align;
}

struct RouteTopkDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t layer = 0;
        std::uint32_t m_live_cap = 1;
        bool has_b_tables = false;
        std::uint32_t groups = 0;
        bool pad_with_last = false;
        bool clear_unused_rows = false;
        bool has_active_row = false;
    };
    struct tensor_args_t {
        const Tensor& probs;
        const Tensor& live_rows;
        const Tensor& slot_map;
        const Tensor& eligibility;
        const Tensor& active_row;  // equals live_rows as dummy when caller passes nullopt
        std::optional<Tensor> picks_out;
        std::optional<Tensor> idx;
        std::optional<Tensor> group_weights;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct SingleCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            const CoreCoord core{0, 0};
            const CoreRangeSet core_set(CoreRange(core, core));
            const std::uint32_t align = noc_alignment();
            const std::uint32_t cb_bytes = scratch_cb_bytes(attrs.has_b_tables, align);

            constexpr std::uint32_t cb_scratch = tt::CBIndex::c_0;
            ProgramDescriptor desc;
            desc.cbs.push_back(CBDescriptor{
                .total_size = cb_bytes,
                .core_ranges = core_set,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_scratch),
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = cb_bytes,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            Buffer* const probs_buf = args.probs.buffer();
            Buffer* const live_buf = args.live_rows.buffer();
            Buffer* const smap_buf = args.slot_map.buffer();
            Buffer* const elig_buf = args.eligibility.buffer();
            Buffer* const picks_buf = out.buffer();
            Buffer* const arow_buf = args.active_row.buffer();

            KernelDescriptor k;
            k.kernel_source =
                std::string(route_topk_kernels::route_topk_common) + "\n" + route_topk_kernels::route_topk;
            k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k.core_ranges = core_set;
            k.compile_time_args = {
                cb_scratch,
                align,
                attrs.has_b_tables ? 1U : 0U,
                attrs.groups,
                static_cast<std::uint32_t>(live_buf->aligned_page_size()),
                static_cast<std::uint32_t>(arow_buf->aligned_page_size()),
            };
            TensorAccessorArgs(*probs_buf).append_to(k.compile_time_args);
            TensorAccessorArgs(*live_buf).append_to(k.compile_time_args);
            TensorAccessorArgs(*smap_buf).append_to(k.compile_time_args);
            TensorAccessorArgs(*elig_buf).append_to(k.compile_time_args);
            TensorAccessorArgs(*picks_buf).append_to(k.compile_time_args);
            TensorAccessorArgs(*arow_buf).append_to(k.compile_time_args);
            Buffer* const idx_buf = attrs.has_b_tables ? args.idx->buffer() : picks_buf;
            Buffer* const gw_buf = attrs.has_b_tables ? args.group_weights->buffer() : picks_buf;
            TensorAccessorArgs(*idx_buf).append_to(k.compile_time_args);
            TensorAccessorArgs(*gw_buf).append_to(k.compile_time_args);
            k.config = ReaderConfigDescriptor{};

            const std::uint32_t idx_addr = attrs.has_b_tables ? args.idx->buffer()->address() : 0U;
            const std::uint32_t gw_addr = attrs.has_b_tables ? args.group_weights->buffer()->address() : 0U;
            k.runtime_args.emplace_back(
                core,
                KernelDescriptor::CoreRuntimeArgs{
                    probs_buf->address(),
                    live_buf->address(),
                    smap_buf->address(),
                    elig_buf->address(),
                    picks_buf->address(),
                    arow_buf->address(),
                    idx_addr,
                    gw_addr,
                    attrs.layer,
                    attrs.has_active_row ? 1U : 0U,
                    attrs.pad_with_last ? 1U : 0U,
                    attrs.clear_unused_rows ? 1U : 0U,
                });

            desc.kernels.push_back(std::move(k));
            return desc;
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            auto& r = GetRuntimeArgs(program, kKernelIdx, CoreCoord{0, 0});
            r[0] = args.probs.buffer()->address();
            r[1] = args.live_rows.buffer()->address();
            r[2] = args.slot_map.buffer()->address();
            r[3] = args.eligibility.buffer()->address();
            r[4] = out.buffer()->address();
            r[5] = args.active_row.buffer()->address();
            r[6] = attrs.has_b_tables ? args.idx->buffer()->address() : 0U;
            r[7] = attrs.has_b_tables ? args.group_weights->buffer()->address() : 0U;
            r[8] = attrs.layer;
            r[9] = attrs.has_active_row ? 1U : 0U;
            r[10] = attrs.pad_with_last ? 1U : 0U;
            r[11] = attrs.clear_unused_rows ? 1U : 0U;
        }
    };

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            IDevice* const dev = args.probs.device();
            const CoreCoord grid = dev->compute_with_storage_grid_size();
            const CoreRangeSet core_set = num_cores_to_corerangeset(attrs.m_live_cap, grid, /*row_wise=*/true);
            const std::vector<CoreCoord> cores = corerange_to_cores(core_set, attrs.m_live_cap, /*row_wise=*/true);
            const CoreCoord merge_phys = dev->worker_core_from_logical_core(cores[0]);

            const std::uint32_t align = noc_alignment();
            const std::uint32_t cb_bytes = multi_scratch_cb_bytes(attrs.m_live_cap, attrs.has_b_tables, align);

            constexpr std::uint32_t cb_scratch = tt::CBIndex::c_0;
            ProgramDescriptor desc;
            desc.cbs.push_back(CBDescriptor{
                .total_size = cb_bytes,
                .core_ranges = core_set,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_scratch),
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = cb_bytes,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            if (attrs.has_b_tables) {
                desc.semaphores.push_back(SemaphoreDescriptor{
                    .id = kSemMerge, .core_type = tt::CoreType::WORKER, .core_ranges = core_set, .initial_value = 0});
            }

            Buffer* const probs_buf = args.probs.buffer();
            Buffer* const live_buf = args.live_rows.buffer();
            Buffer* const smap_buf = args.slot_map.buffer();
            Buffer* const elig_buf = args.eligibility.buffer();
            Buffer* const picks_buf = out.buffer();
            Buffer* const idx_buf = attrs.has_b_tables ? args.idx->buffer() : picks_buf;
            Buffer* const gw_buf = attrs.has_b_tables ? args.group_weights->buffer() : picks_buf;

            KernelDescriptor k;
            k.kernel_source =
                std::string(route_topk_kernels::route_topk_common) + "\n" + route_topk_kernels::route_topk_multi;
            k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k.core_ranges = core_set;
            k.compile_time_args = {
                cb_scratch,
                align,
                attrs.m_live_cap,
                attrs.has_b_tables ? 1U : 0U,
                attrs.groups,
                static_cast<std::uint32_t>(live_buf->aligned_page_size()),
                kSemMerge,
            };
            TensorAccessorArgs(*probs_buf).append_to(k.compile_time_args);
            TensorAccessorArgs(*live_buf).append_to(k.compile_time_args);
            TensorAccessorArgs(*smap_buf).append_to(k.compile_time_args);
            TensorAccessorArgs(*elig_buf).append_to(k.compile_time_args);
            TensorAccessorArgs(*picks_buf).append_to(k.compile_time_args);
            TensorAccessorArgs(*idx_buf).append_to(k.compile_time_args);
            TensorAccessorArgs(*gw_buf).append_to(k.compile_time_args);
            k.config = ReaderConfigDescriptor{};

            const std::uint32_t idx_addr = attrs.has_b_tables ? args.idx->buffer()->address() : 0U;
            const std::uint32_t gw_addr = attrs.has_b_tables ? args.group_weights->buffer()->address() : 0U;
            k.common_runtime_args = {
                probs_buf->address(),
                live_buf->address(),
                smap_buf->address(),
                elig_buf->address(),
                picks_buf->address(),
                idx_addr,
                gw_addr,
                attrs.layer,
                attrs.pad_with_last ? 1U : 0U,
                attrs.clear_unused_rows ? 1U : 0U,
            };
            k.runtime_args.reserve(attrs.m_live_cap);
            for (std::uint32_t cid = 0; cid < attrs.m_live_cap; ++cid) {
                k.runtime_args.emplace_back(
                    cores[cid],
                    KernelDescriptor::CoreRuntimeArgs{
                        cid,
                        static_cast<std::uint32_t>(merge_phys.x),
                        static_cast<std::uint32_t>(merge_phys.y),
                    });
            }

            desc.kernels.push_back(std::move(k));
            return desc;
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            auto& r = GetCommonRuntimeArgs(program, kKernelIdx);
            r[0] = args.probs.buffer()->address();
            r[1] = args.live_rows.buffer()->address();
            r[2] = args.slot_map.buffer()->address();
            r[3] = args.eligibility.buffer()->address();
            r[4] = out.buffer()->address();
            r[5] = attrs.has_b_tables ? args.idx->buffer()->address() : 0U;
            r[6] = attrs.has_b_tables ? args.group_weights->buffer()->address() : 0U;
            r[7] = attrs.layer;
            r[8] = attrs.pad_with_last ? 1U : 0U;
            r[9] = attrs.clear_unused_rows ? 1U : 0U;
        }
    };
    using program_factory_t = std::variant<SingleCore, MultiCore>;

    static const Tensor& out_of(const tensor_args_t& args) {
        TT_FATAL(args.picks_out.has_value(), "route_topk: picks_out tensor is missing");
        return *args.picks_out;
    }

    // layer, pad_with_last, clear_unused_rows, and has_active_row stay out so all 41 layers
    // and flag combinations share one cached program per (m_live_cap, has_b_tables, G).
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        if (attrs.has_b_tables) {
            return ttsl::hash::hash_objects_with_default_seed(
                attrs.m_live_cap,
                attrs.has_b_tables,
                attrs.groups,
                args.probs.tensor_spec(),
                args.live_rows.tensor_spec(),
                args.slot_map.tensor_spec(),
                args.eligibility.tensor_spec(),
                args.active_row.tensor_spec(),
                out_of(args).tensor_spec(),
                args.idx->tensor_spec(),
                args.group_weights->tensor_spec());
        }
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.m_live_cap,
            attrs.has_b_tables,
            attrs.groups,
            args.probs.tensor_spec(),
            args.live_rows.tensor_spec(),
            args.slot_map.tensor_spec(),
            args.eligibility.tensor_spec(),
            args.active_row.tensor_spec(),
            out_of(args).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t& attrs, const tensor_args_t&) {
        if (attrs.m_live_cap == 1U) {
            return SingleCore{};
        }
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

void route_topk(
    const ttnn::Tensor& probs,
    const ttnn::Tensor& live_rows,
    const ttnn::Tensor& slot_map,
    const ttnn::Tensor& eligibility,
    const ttnn::Tensor& picks_out,
    const std::optional<RouteTopkBTable>& b_tables,
    const RouteTopkConfig& cfg,
    const std::optional<ttnn::Tensor>& active_row) {
    const std::uint32_t groups =
        validate_inputs(probs, live_rows, slot_map, eligibility, picks_out, b_tables, cfg, active_row);
    const bool has_b_tables = b_tables.has_value();
    ttnn::device_operation::launch<RouteTopkDeviceOperation>(
        RouteTopkDeviceOperation::operation_attributes_t{
            .layer = cfg.layer,
            .m_live_cap = cfg.m_live_cap,
            .has_b_tables = has_b_tables,
            .groups = groups,
            .pad_with_last = has_b_tables ? b_tables->pad_with_last : false,
            .clear_unused_rows = has_b_tables ? b_tables->clear_unused_rows : false,
            .has_active_row = active_row.has_value(),
        },
        RouteTopkDeviceOperation::tensor_args_t{
            .probs = probs,
            .live_rows = live_rows,
            .slot_map = slot_map,
            .eligibility = eligibility,
            .active_row = active_row.has_value() ? *active_row : live_rows,
            .picks_out = picks_out,
            .idx = has_b_tables ? std::optional<Tensor>{b_tables->idx} : std::nullopt,
            .group_weights = has_b_tables ? std::optional<Tensor>{b_tables->group_weights} : std::nullopt,
        });
}

}  // namespace ttiom::ops
