// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/bfp4_prefill_ffn.hpp"

#include <bit>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/bfp4_prefill_ffn/bfp4_prefill_ffn_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::DataType;
using ttnn::Tensor;

constexpr std::uint32_t kBf16TileBytes = 2048U;
constexpr std::uint32_t kFp32TileBytes = 4096U;
constexpr std::uint32_t kAlignBytes = 64U;

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("bfp4_prefill_ffn: " + what);
    }
}

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

std::uint32_t align_up_64(std::uint32_t bytes) { return (bytes + (kAlignBytes - 1U)) & ~(kAlignBytes - 1U); }

std::uint32_t pack_xy(const CoreCoord& phys) {
    return (static_cast<std::uint32_t>(phys.x) << 16U) | (static_cast<std::uint32_t>(phys.y) & 0xFFFFU);
}

bool buffers_overlap(const Buffer* a, const Buffer* b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    if (a == b) {
        return true;
    }
    if (a->buffer_type() != b->buffer_type()) {
        return false;
    }
    const std::uint64_t a0 = a->address();
    const std::uint64_t a1 = a0 + a->aligned_size_per_bank();
    const std::uint64_t b0 = b->address();
    const std::uint64_t b1 = b0 + b->aligned_size_per_bank();
    return a0 < b1 && b0 < a1;
}

struct McastRect {
    bool use_mcast = false;
    std::uint32_t sender_xy = 0U;
    std::uint32_t start_xy = 0U;
    std::uint32_t end_xy = 0U;
};

McastRect inspect_mcast_subrect(
    ttnn::MeshDevice* dev, std::uint32_t x0, std::uint32_t y0, std::uint32_t w, std::uint32_t h) {
    McastRect info;
    const CoreCoord sender = dev->worker_core_from_logical_core(CoreCoord{x0, y0});
    info.sender_xy = pack_xy(sender);
    if (w * h <= 1U) {
        return info;
    }

    std::vector<std::uint32_t> col_x(w);
    std::vector<std::uint32_t> row_y(h);
    for (std::uint32_t dy = 0U; dy < h; ++dy) {
        for (std::uint32_t dx = 0U; dx < w; ++dx) {
            const CoreCoord p = dev->worker_core_from_logical_core(CoreCoord{x0 + dx, y0 + dy});
            if (dy == 0U) {
                col_x[dx] = static_cast<std::uint32_t>(p.x);
                if (dx > 0U && col_x[dx] <= col_x[dx - 1U]) {
                    return info;
                }
            } else if (static_cast<std::uint32_t>(p.x) != col_x[dx]) {
                return info;
            }
            if (dx == 0U) {
                row_y[dy] = static_cast<std::uint32_t>(p.y);
                if (dy > 0U && row_y[dy] <= row_y[dy - 1U]) {
                    return info;
                }
            } else if (static_cast<std::uint32_t>(p.y) != row_y[dy]) {
                return info;
            }
        }
    }

    const std::uint32_t min_x = col_x.front();
    const std::uint32_t max_x = col_x.back();
    const std::uint32_t min_y = row_y.front();
    const std::uint32_t max_y = row_y.back();
    const CoreCoord grid = dev->compute_with_storage_grid_size();
    for (std::uint32_t y = 0U; y < grid.y; ++y) {
        for (std::uint32_t x = 0U; x < grid.x; ++x) {
            if (x >= x0 && x < x0 + w && y >= y0 && y < y0 + h) {
                continue;
            }
            const CoreCoord p = dev->worker_core_from_logical_core(CoreCoord{x, y});
            if (p.x >= min_x && p.x <= max_x && p.y >= min_y && p.y <= max_y) {
                return info;
            }
        }
    }

    // Writer runs on NOC_1: multicast start is (max_x, max_y), end is (min_x, min_y).
    info.use_mcast = true;
    info.start_xy = pack_xy(CoreCoord{max_x, max_y});
    info.end_xy = pack_xy(CoreCoord{min_x, min_y});
    return info;
}

struct Bfp4PrefillFfnDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t swiglu_limit_bits = 0U;
        MathFidelity fidelity = MathFidelity::LoFi;
        std::uint32_t k = 8U;
    };
    struct tensor_args_t {
        const Tensor& x;
        const Tensor& w_gate;
        const Tensor& w_up;
        const Tensor& w_down;
        const Tensor& slot_counts;
        const Tensor& slot_offsets;
        const Tensor& gather_rows;
        const Tensor& gather_weights;
        const Tensor& target_planes;
        const Tensor& out;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*out*/) {
            auto* dev = args.x.device();
            const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
            const std::uint32_t slots = args.w_gate.logical_shape()[1];
            const std::uint32_t rows = args.x.logical_shape()[2];
            const std::uint32_t dim = args.x.logical_shape()[3];
            const std::uint32_t slot_pages = args.w_gate.logical_shape()[2];
            const std::uint32_t dt = dim / kBfp4PrefillFfnTile;
            const std::uint32_t it = slot_pages / dt;
            const std::uint32_t inter = it * kBfp4PrefillFfnTile;

            const Bfp4PrefillFfnConfig cfg{
                .swiglu_limit = std::bit_cast<float>(attrs.swiglu_limit_bits),
                .fidelity = attrs.fidelity,
                .k = attrs.k,
            };
            const Bfp4PrefillFfnPlan plan = plan_bfp4_prefill_ffn(slots, rows, dim, inter, dev_info, cfg);
            const CoreRangeSet& worker_crs = plan.worker_grid;

            constexpr std::uint32_t cb_x = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_w_gate = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_w_up = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_wgt_tile = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_h_store = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_h_recv = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_w_down = tt::CBIndex::c_6;
            constexpr std::uint32_t cb_acc_in = tt::CBIndex::c_7;
            constexpr std::uint32_t cb_acc_out = tt::CBIndex::c_8;
            constexpr std::uint32_t cb_out_acc = tt::CBIndex::c_9;
            constexpr std::uint32_t cb_meta = tt::CBIndex::c_10;
            constexpr std::uint32_t cb_scratch_r = tt::CBIndex::c_11;
            constexpr std::uint32_t cb_scratch_w = tt::CBIndex::c_12;
            constexpr std::uint32_t cb_x_rm = tt::CBIndex::c_13;

            ProgramDescriptor desc;
            auto add_cb = [&](std::uint32_t index, tt::DataFormat fmt, std::uint32_t total_size, std::uint32_t page) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = total_size,
                    .core_ranges = worker_crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(index),
                        .data_format = fmt,
                        .page_size = page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            };

            const bool x_is_tile = (args.x.layout() == Layout::TILE);
            const bool use_trisc_tilize = (!x_is_tile) && (plan.ring_x >= 2U);
            const std::uint32_t cb_x_slots = use_trisc_tilize ? 1U : std::min(plan.ring_x, 2U);
            const std::uint32_t cb_x_rm_slots = use_trisc_tilize ? (plan.ring_x - 1U) : 0U;
            add_cb(cb_x, tt::DataFormat::Float16_b, cb_x_slots * plan.dt * kBf16TileBytes, kBf16TileBytes);
            if (use_trisc_tilize) {
                add_cb(cb_x_rm, tt::DataFormat::Float16_b, cb_x_rm_slots * plan.dt * kBf16TileBytes, kBf16TileBytes);
            }
            add_cb(
                cb_w_gate,
                tt::DataFormat::Bfp4_b,
                plan.max_it_per_core * plan.dt * kBfp4PrefillFfnPageBytes,
                kBfp4PrefillFfnPageBytes);
            add_cb(
                cb_w_up,
                tt::DataFormat::Bfp4_b,
                plan.max_it_per_core * plan.dt * kBfp4PrefillFfnPageBytes,
                kBfp4PrefillFfnPageBytes);
            add_cb(cb_wgt_tile, tt::DataFormat::Float32, 2U * kFp32TileBytes, kFp32TileBytes);
            add_cb(
                cb_h_store,
                tt::DataFormat::Float16_b,
                plan.mb_wave * plan.max_it_per_core * kBf16TileBytes,
                kBf16TileBytes);
            add_cb(cb_h_recv, tt::DataFormat::Float16_b, 2U * plan.it * kBf16TileBytes, kBf16TileBytes);
            add_cb(
                cb_w_down, tt::DataFormat::Bfp4_b, 2U * plan.it * kBfp4PrefillFfnPageBytes, kBfp4PrefillFfnPageBytes);
            add_cb(cb_acc_in, tt::DataFormat::Float32, 8U * kFp32TileBytes, kFp32TileBytes);
            add_cb(cb_acc_out, tt::DataFormat::Float32, 8U * kFp32TileBytes, kFp32TileBytes);
            add_cb(
                cb_out_acc, tt::DataFormat::Float32, plan.max_cols_per_core * plan.rt * kFp32TileBytes, kFp32TileBytes);
            add_cb(cb_meta, tt::DataFormat::UInt32, plan.cb_meta_bytes, plan.cb_meta_bytes);
            add_cb(cb_scratch_r, tt::DataFormat::UInt32, plan.scratch_r_bytes, plan.scratch_r_bytes);
            add_cb(cb_scratch_w, tt::DataFormat::UInt32, plan.scratch_w_bytes, plan.scratch_w_bytes);

            constexpr std::uint32_t sem_grid_ready = 0U;
            constexpr std::uint32_t sem_grid_go = 1U;
            constexpr std::uint32_t sem_one = 2U;
            constexpr std::uint32_t sem_grp_ready = 3U;
            constexpr std::uint32_t sem_grp_go = 4U;
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_grid_ready, .core_ranges = worker_crs, .initial_value = 0U});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_grid_go, .core_ranges = worker_crs, .initial_value = 0U});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_one, .core_ranges = worker_crs, .initial_value = 1U});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_grp_ready, .core_ranges = worker_crs, .initial_value = 0U});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_grp_go, .core_ranges = worker_crs, .initial_value = 0U});

            const McastRect grid_mc = inspect_mcast_subrect(dev, 0U, 0U, plan.rect_w, plan.rect_h);
            bool all_grp_mcast = (plan.group_size > 1U);
            std::vector<std::uint32_t> grp_sender_xy(plan.num_groups);
            std::vector<std::uint32_t> grp_start_xy(plan.num_groups);
            std::vector<std::uint32_t> grp_end_xy(plan.num_groups);
            for (std::uint32_t g = 0U; g < plan.num_groups; ++g) {
                const McastRect gmc = inspect_mcast_subrect(dev, 0U, g * plan.group_h, plan.rect_w, plan.group_h);
                grp_sender_xy[g] = gmc.sender_xy;
                grp_start_xy[g] = gmc.start_xy;
                grp_end_xy[g] = gmc.end_xy;
                if (!gmc.use_mcast) {
                    all_grp_mcast = false;
                }
            }

            std::vector<std::uint32_t> core_phys_xy(plan.total_cores);
            for (std::uint32_t cid = 0U; cid < plan.total_cores; ++cid) {
                const CoreCoord logical{cid % plan.rect_w, cid / plan.rect_w};
                core_phys_xy[cid] = pack_xy(dev->worker_core_from_logical_core(logical));
            }

            Buffer* x_buf = args.x.buffer();
            Buffer* w_gate_buf = args.w_gate.buffer();
            Buffer* w_up_buf = args.w_up.buffer();
            Buffer* w_down_buf = args.w_down.buffer();
            Buffer* counts_buf = args.slot_counts.buffer();
            Buffer* offsets_buf = args.slot_offsets.buffer();
            Buffer* rows_buf = args.gather_rows.buffer();
            Buffer* wgts_buf = args.gather_weights.buffer();
            Buffer* out_buf = args.out.buffer();

            const std::uint32_t counts_page_bytes = static_cast<std::uint32_t>(counts_buf->aligned_page_size());
            const std::uint32_t offsets_page_bytes = static_cast<std::uint32_t>(offsets_buf->aligned_page_size());
            const std::uint32_t rows_page_bytes = static_cast<std::uint32_t>(rows_buf->aligned_page_size());
            const std::uint32_t wgts_page_bytes = static_cast<std::uint32_t>(wgts_buf->aligned_page_size());
            const std::uint32_t x_page_bytes = x_is_tile ? kBf16TileBytes : (dim * 2U);

            const bool fast_dram_8b = (dev_info.banks == 8U) &&
                                      (w_gate_buf->aligned_page_size() == kBfp4PrefillFfnPageBytes) &&
                                      (w_up_buf->aligned_page_size() == kBfp4PrefillFfnPageBytes) &&
                                      (w_down_buf->aligned_page_size() == kBfp4PrefillFfnPageBytes);

            // NCRISC (NOC_0): weights (gate/up/down), cb_out_acc zero/gather/scatter/writeout.
            KernelDescriptor reader;
            reader.kernel_source = bfp4_prefill_ffn_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {
                cb_w_gate,
                cb_w_up,
                cb_w_down,
                cb_acc_in,
                cb_acc_out,
                cb_out_acc,
                cb_scratch_r,
                plan.slots,
                plan.rt,
                plan.dt,
                plan.it,
                plan.kb_gu,
                plan.nb_gu,
                plan.kb_down,
                plan.nb_down,
                plan.mb_wave,
                plan.rect_w,
                plan.total_cores,
                plan.group_h,
                plan.group_size,
                plan.num_groups,
                plan.max_work_items,
                plan.banks,
                counts_page_bytes,
                offsets_page_bytes,
                rows_page_bytes,
                fast_dram_8b ? 1U : 0U,
            };
            TensorAccessorArgs(*w_gate_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*w_up_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*w_down_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*counts_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*offsets_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*rows_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*out_buf).append_to(reader.compile_time_args);
            reader.emplace_common_runtime_args(
                {w_gate_buf, w_up_buf, w_down_buf, counts_buf, offsets_buf, rows_buf, out_buf});
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): x gather+mcast, wgt tile fill, grid barriers, h_store -> h_recv fetch.
            KernelDescriptor writer;
            writer.kernel_source = bfp4_prefill_ffn_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_x,
                cb_wgt_tile,
                cb_h_store,
                cb_h_recv,
                cb_meta,
                cb_scratch_w,
                plan.slots,
                plan.dt,
                plan.it,
                plan.mb_wave,
                plan.rect_w,
                plan.total_cores,
                plan.group_h,
                plan.group_size,
                plan.num_groups,
                plan.max_it_per_core,
                plan.max_work_items,
                counts_page_bytes,
                offsets_page_bytes,
                rows_page_bytes,
                wgts_page_bytes,
                x_is_tile ? 1U : 0U,
                x_page_bytes,
                grid_mc.use_mcast ? 1U : 0U,
                grid_mc.sender_xy,
                grid_mc.start_xy,
                grid_mc.end_xy,
                all_grp_mcast ? 1U : 0U,
                sem_grid_ready,
                sem_grid_go,
                sem_one,
                sem_grp_ready,
                sem_grp_go,
                cb_x_rm,
                use_trisc_tilize ? 1U : 0U,
            };
            TensorAccessorArgs(*x_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*counts_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*offsets_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*rows_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*wgts_buf).append_to(writer.compile_time_args);
            for (std::uint32_t g = 0U; g < plan.num_groups; ++g) {
                writer.compile_time_args.push_back(grp_sender_xy[g]);
                writer.compile_time_args.push_back(grp_start_xy[g]);
                writer.compile_time_args.push_back(grp_end_xy[g]);
            }
            for (const std::uint32_t xy : core_phys_xy) {
                writer.compile_time_args.push_back(xy);
            }
            writer.emplace_common_runtime_args({x_buf, counts_buf, offsets_buf, rows_buf, wgts_buf});
            writer.config = WriterConfigDescriptor{};

            // TRISC: Stage A Gate+Up+SwiGLU*W -> cb_h_store; Stage B acc_in + H@W_down -> cb_acc_out.
            KernelDescriptor compute;
            compute.kernel_source = bfp4_prefill_ffn_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_x,
                cb_w_gate,
                cb_w_up,
                cb_wgt_tile,
                cb_h_store,
                cb_h_recv,
                cb_w_down,
                cb_acc_in,
                cb_acc_out,
                cb_meta,
                plan.dt,
                plan.it,
                plan.kb_gu,
                plan.nb_gu,
                plan.kb_down,
                plan.nb_down,
                plan.mb_wave,
                plan.num_groups,
                plan.max_it_per_core,
                attrs.swiglu_limit_bits,
                fast_dram_8b ? 1U : 0U,
                cb_x_rm,
                use_trisc_tilize ? 1U : 0U,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = attrs.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false,
            };
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_wgt_tile] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_acc_in] = UnpackToDestMode::UnpackToDestFp32;
            compute.config = cc;

            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static void validate_args(const Bfp4PrefillFfnConfig& cfg, const tensor_args_t& args) {
        auto* dev = args.x.device();
        const std::pair<const char*, const Tensor*> all_tensors[] = {
            {"x", &args.x},
            {"w_gate", &args.w_gate},
            {"w_up", &args.w_up},
            {"w_down", &args.w_down},
            {"slot_counts", &args.slot_counts},
            {"slot_offsets", &args.slot_offsets},
            {"gather_rows", &args.gather_rows},
            {"gather_weights", &args.gather_weights},
            {"target_planes", &args.target_planes},
            {"out", &args.out},
        };
        for (const auto& [name, t] : all_tensors) {
            require(
                t->storage_type() == ttnn::StorageType::DEVICE && t->device() != nullptr,
                std::string(name) + " must be on a device");
            require(t->device() == dev, std::string(name) + " must be on the same device as x");
            require(is_dram_interleaved(*t), std::string(name) + " must be DRAM INTERLEAVED");
        }

        require(
            args.x.dtype() == DataType::BFLOAT16 &&
                (args.x.layout() == Layout::ROW_MAJOR || args.x.layout() == Layout::TILE),
            "x must be BFLOAT16 ROW_MAJOR or TILE");
        require(
            args.w_gate.dtype() == DataType::UINT32 && args.w_gate.layout() == Layout::ROW_MAJOR,
            "w_gate must be UINT32 ROW_MAJOR");
        require(
            args.w_up.dtype() == DataType::UINT32 && args.w_up.layout() == Layout::ROW_MAJOR,
            "w_up must be UINT32 ROW_MAJOR");
        require(
            args.w_down.dtype() == DataType::UINT32 && args.w_down.layout() == Layout::ROW_MAJOR,
            "w_down must be UINT32 ROW_MAJOR");
        require(
            args.slot_counts.dtype() == DataType::UINT32 && args.slot_counts.layout() == Layout::ROW_MAJOR,
            "slot_counts must be UINT32 ROW_MAJOR");
        require(
            args.slot_offsets.dtype() == DataType::UINT32 && args.slot_offsets.layout() == Layout::ROW_MAJOR,
            "slot_offsets must be UINT32 ROW_MAJOR");
        require(
            args.gather_rows.dtype() == DataType::UINT32 && args.gather_rows.layout() == Layout::ROW_MAJOR,
            "gather_rows must be UINT32 ROW_MAJOR");
        require(
            args.gather_weights.dtype() == DataType::FLOAT32 && args.gather_weights.layout() == Layout::ROW_MAJOR,
            "gather_weights must be FLOAT32 ROW_MAJOR");
        require(
            args.target_planes.dtype() == DataType::UINT32 && args.target_planes.layout() == Layout::ROW_MAJOR,
            "target_planes must be UINT32 ROW_MAJOR");
        require(args.out.dtype() == DataType::FLOAT32 && args.out.layout() == Layout::TILE, "out must be FLOAT32 TILE");

        const auto& xs = args.x.logical_shape();
        const auto& wgs = args.w_gate.logical_shape();
        const auto& wus = args.w_up.logical_shape();
        const auto& wds = args.w_down.logical_shape();
        const auto& scs = args.slot_counts.logical_shape();
        const auto& sos = args.slot_offsets.logical_shape();
        const auto& grs = args.gather_rows.logical_shape();
        const auto& gws = args.gather_weights.logical_shape();
        const auto& tps = args.target_planes.logical_shape();
        const auto& os = args.out.logical_shape();

        require(xs.rank() == 4 && xs[0] == 1U && xs[1] == 1U, "x must have shape [1, 1, R, dim]");
        require(os.rank() == 4 && os[0] == 1U && os[1] == 1U, "out must have shape [1, 1, R, dim]");
        require(wgs.rank() == 4 && wgs[0] == 1U, "w_gate must have rank 4 with dim 0 == 1");
        require(wus.rank() == 4 && wus[0] == 1U, "w_up must have rank 4 with dim 0 == 1");
        require(wds.rank() == 4 && wds[0] == 1U, "w_down must have rank 4 with dim 0 == 1");
        require(
            scs.rank() == 4 && scs[0] == 1U && scs[1] == 1U && scs[2] == 1U,
            "slot_counts must have shape [1, 1, 1, S]");
        require(
            sos.rank() == 4 && sos[0] == 1U && sos[1] == 1U && sos[2] == 1U,
            "slot_offsets must have shape [1, 1, 1, S + 1]");
        require(
            grs.rank() == 4 && grs[0] == 1U && grs[1] == 1U && grs[2] == 1U,
            "gather_rows must have shape [1, 1, 1, k * R]");
        require(
            gws.rank() == 4 && gws[0] == 1U && gws[1] == 1U && gws[2] == 1U,
            "gather_weights must have shape [1, 1, 1, k * R]");
        require(
            tps.rank() == 4 && tps[0] == 1U && tps[1] == 1U && tps[2] == 1U,
            "target_planes must have shape [1, 1, 1, k * R]");

        const std::uint32_t rows = xs[2];
        const std::uint32_t dim = xs[3];
        const std::uint32_t slots = wgs[1];
        require(os[2] == rows && os[3] == dim, "out shape must match x [1, 1, R, dim]");
        require(rows >= kBfp4PrefillFfnTile && (rows % kBfp4PrefillFfnTile) == 0U, "R must be a positive mult of 32");
        require(
            dim >= 2U * kBfp4PrefillFfnTile && (dim % (2U * kBfp4PrefillFfnTile)) == 0U,
            "dim must be a positive mult of 64");
        require(slots >= 1U, "slots S must be >= 1");
        require(wus[1] == slots && wds[1] == slots, "w_up and w_down slot count S must match w_gate");
        require(
            wgs[3] == kBfp4PrefillFfnPageWords && wus[3] == kBfp4PrefillFfnPageWords &&
                wds[3] == kBfp4PrefillFfnPageWords,
            "weight width must be 144 uint32 words (576 B)");

        const std::uint32_t dt = dim / kBfp4PrefillFfnTile;
        const std::uint32_t slot_pages = wgs[2];
        require(slot_pages > 0U && (slot_pages % dt) == 0U, "w_gate page count must be a positive multiple of dim/32");
        require(wus[2] == slot_pages && wds[2] == slot_pages, "w_up and w_down page counts must match w_gate");
        const std::uint32_t it = slot_pages / dt;
        const std::uint32_t inter = it * kBfp4PrefillFfnTile;

        const std::uint64_t total_picks = std::uint64_t{cfg.k} * rows;
        require(scs[3] == slots, "slot_counts length must equal S");
        require(sos[3] == slots + 1U, "slot_offsets length must equal S + 1");
        require(std::uint64_t{grs[3]} == total_picks, "gather_rows length must equal k * R");
        require(std::uint64_t{gws[3]} == total_picks, "gather_weights length must equal k * R");
        require(std::uint64_t{tps[3]} == total_picks, "target_planes length must equal k * R");

        const Buffer* out_buf = args.out.buffer();
        for (const auto& [name, t] : all_tensors) {
            if (t == &args.out) {
                continue;
            }
            require(!buffers_overlap(out_buf, t->buffer()), std::string("out must not alias ") + name);
        }

        const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
        const Bfp4PrefillFfnPlan plan = plan_bfp4_prefill_ffn(slots, rows, dim, inter, dev_info, cfg);
        const std::uint32_t expected_sc = align_up_64(slots * 4U);
        const std::uint32_t expected_so = align_up_64((slots + 1U) * 4U);
        require(
            args.slot_counts.buffer()->aligned_page_size() <= expected_sc,
            "slot_counts aligned page size exceeds planned scratch");
        require(
            args.slot_offsets.buffer()->aligned_page_size() <= expected_so,
            "slot_offsets aligned page size exceeds planned scratch");
        (void)plan;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.swiglu_limit_bits,
            attrs.fidelity,
            attrs.k,
            args.x.tensor_spec(),
            args.w_gate.tensor_spec(),
            args.w_up.tensor_spec(),
            args.w_down.tensor_spec(),
            args.slot_counts.tensor_spec(),
            args.slot_offsets.tensor_spec(),
            args.gather_rows.tensor_spec(),
            args.gather_weights.tensor_spec(),
            args.target_planes.tensor_spec(),
            args.out.tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.out;
    }
};

}  // namespace

void bfp4_prefill_ffn(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_gate,
    const ttnn::Tensor& w_up,
    const ttnn::Tensor& w_down,
    const Bfp4PrefillFfnTables& tables,
    const ttnn::Tensor& out,
    const Bfp4PrefillFfnConfig& cfg) {
    const Bfp4PrefillFfnDeviceOperation::tensor_args_t args{
        .x = x,
        .w_gate = w_gate,
        .w_up = w_up,
        .w_down = w_down,
        .slot_counts = tables.slot_counts,
        .slot_offsets = tables.slot_offsets,
        .gather_rows = tables.gather_rows,
        .gather_weights = tables.gather_weights,
        .target_planes = tables.target_planes,
        .out = out,
    };
    Bfp4PrefillFfnDeviceOperation::validate_args(cfg, args);
    const Bfp4PrefillFfnDeviceOperation::operation_attributes_t attrs{
        .swiglu_limit_bits = (cfg.swiglu_limit == 0.0f) ? 0U : std::bit_cast<std::uint32_t>(cfg.swiglu_limit),
        .fidelity = cfg.fidelity,
        .k = cfg.k,
    };
    ttnn::device_operation::launch<Bfp4PrefillFfnDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
