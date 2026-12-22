// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/gr_down.hpp"

#include <algorithm>
#include <array>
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

#include "ops/dense_stream/plan.hpp"
#include "ops/gr_down/gr_down_kernel_sources.hpp"
#include "ops/gr_down/plan.hpp"
#include "ops/q8_code_matmul/q8_code_matmul_kernel_sources.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

tt::DataFormat to_data_format(ttnn::DataType dt) {
    switch (dt) {
        case ttnn::DataType::BFLOAT16: return tt::DataFormat::Float16_b;
        case ttnn::DataType::FLOAT32: return tt::DataFormat::Float32;
        case ttnn::DataType::BFLOAT8_B: return tt::DataFormat::Bfp8_b;
        case ttnn::DataType::BFLOAT4_B: return tt::DataFormat::Bfp4_b;
        default: throw std::invalid_argument("gr_down: unsupported DataType");
    }
}

void validate_unit_batch_dims(const ttnn::Shape& s, const char* name) {
    if (s.rank() < 2) {
        throw std::invalid_argument(std::string("gr_down: ") + name + " must have rank >= 2");
    }
    for (std::size_t i = 0; i + 2 < s.rank(); ++i) {
        if (s[i] != 1) {
            throw std::invalid_argument(std::string("gr_down: ") + name + " leading batch dimensions must be 1");
        }
    }
}

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

bool is_l1_width_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
}

bool is_l1_height_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
}

std::uint32_t pack_xy(const CoreCoord& phys) {
    return (static_cast<std::uint32_t>(phys.x) << 16U) | static_cast<std::uint32_t>(phys.y);
}

struct XnShardInfo {
    std::uint32_t mode = 0;  // 0=DRAM interleaved, 1=L1 16c zero-copy, 2=L1 remote NOC_1
    std::uint32_t tiles_per_shard = 0;
    std::vector<CoreCoord> shard_cores;
};

XnShardInfo inspect_xn(const Tensor& xn, const detail::GrDownPlan& plan) {
    XnShardInfo out;
    if (is_dram_interleaved(xn)) {
        out.mode = 0;
        return out;
    }
    if (!is_l1_width_sharded(xn) || !xn.memory_config().shard_spec().has_value()) {
        throw std::invalid_argument("gr_down: xn must be DRAM INTERLEAVED or L1 WIDTH_SHARDED");
    }
    const ShardSpec& spec = *xn.memory_config().shard_spec();
    if (spec.shape[0] != detail::kGrDownTile || spec.shape[1] == 0 || spec.shape[1] % detail::kGrDownTile != 0) {
        throw std::invalid_argument("gr_down: xn L1 shard shape must be {32, multiple_of_32}");
    }
    const std::uint32_t tiles_per_shard = spec.shape[1] / detail::kGrDownTile;
    if (plan.kt % tiles_per_shard != 0) {
        throw std::invalid_argument("gr_down: xn L1 shard width must evenly divide K");
    }
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    const std::vector<CoreCoord> cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    if (cores.size() != plan.kt / tiles_per_shard) {
        throw std::invalid_argument("gr_down: xn L1 shard core count must equal K / shard_width");
    }
    if (plan.kt_per_worker % tiles_per_shard != 0 && tiles_per_shard % plan.kt_per_worker != 0) {
        throw std::invalid_argument("gr_down: xn L1 tiles_per_shard must divide or be a multiple of kt_per_worker");
    }
    out.tiles_per_shard = tiles_per_shard;
    out.shard_cores = cores;
    if (tiles_per_shard == plan.kt_per_worker && cores == plan.cores) {
        out.mode = 1;  // exact 1:1 Direct16c zero-copy
    } else {
        out.mode = 2;
    }
    return out;
}

void configure_q8(
    ProgramDescriptor& desc,
    const detail::GrDownPlan& p,
    KernelDescriptor& reader,
    KernelDescriptor& compute,
    ComputeConfigDescriptor& cc,
    const CoreRangeSet& worker_crs) {
    constexpr uint32_t scale = 5, raw = 6;
    auto add_cb = [&](std::uint32_t idx, std::uint32_t total_size, tt::DataFormat fmt, std::uint32_t page) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = total_size,
            .core_ranges = worker_crs,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<std::uint8_t>(idx),
                .data_format = fmt,
                .page_size = page,
                .tile = std::nullopt,
                .face_geometry = std::nullopt}}},
            .remote_format_descriptors = {},
        });
    };
    add_cb(scale, p.blk_k * p.ring_depth * 4096, tt::DataFormat::Float32, 4096);
    add_cb(raw, p.blk_k * 64, tt::DataFormat::UInt16, 64);
    cc.unpack_to_dest_mode[scale] = UnpackToDestMode::UnpackToDestFp32;
    reader.kernel_source =
        std::string("#define GR_Q8 1\n") + q8_code_matmul_kernels::scale_read_helper + gr_down_kernels::reader;
    compute.kernel_source = std::string("#define GR_Q8 1\n") + q8_code_matmul_kernels::scale_apply_helper +
                            gr_down_kernels::q8_partial +
                            (p.m_tiles > 1 ? gr_down_kernels::compute_multirow : gr_down_kernels::compute);
    // With ring_depth == nt and blk_k == kt_per_worker the streaming reader fills both pinned slices exactly.
    reader.compile_time_args = {tt::CBIndex::c_1, p.nt, p.kt_per_bank, p.kt_per_worker, p.blk_k, 1088U};
}

struct GrDownDeviceOperation {
    struct operation_attributes_t {
        WeightFormat format;
        bool emit_inject = true;
        MathFidelity fidelity = MathFidelity::HiFi4;
        std::uint32_t k = 0;
        std::uint32_t n = 0;
        std::uint32_t m_tiles = 1;
    };
    struct tensor_args_t {
        const Tensor& xn;
        const Tensor& w_down_inject;
        const Tensor& act_out;
        std::optional<Tensor> post_out;
        std::optional<Tensor> live_rows_table;
        std::optional<Tensor> scales;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    static void set_reader_args(
        KernelDescriptor& reader,
        CoreCoord c,
        const tensor_args_t& args,
        const detail::GrDownPlan& p,
        std::uint32_t cid) {
        std::vector<std::variant<std::uint32_t, Buffer*>> r_args{
            args.w_down_inject.buffer(), p.core_bank[cid], p.core_bank_k_start[cid]};
        if (args.scales) {
            r_args.emplace_back(args.scales->buffer());
        }
        reader.emplace_runtime_args(c, std::move(r_args));
    }
    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*act_out*/) {
            auto* dev = args.xn.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            GrDownConfig cfg;
            cfg.emit_inject = attrs.emit_inject;
            cfg.fidelity = attrs.fidelity;
            cfg.weight_format = attrs.format;
            const detail::GrDownPlan p = detail::plan_gr_down(attrs.k, attrs.n, info, cfg, args.w_down_inject.dtype());
            const XnShardInfo xn_info = inspect_xn(args.xn, p);

            const CoreRangeSet worker_crs = detail::cores_to_range_set(p.cores);
            const bool act_l1 = is_l1_width_sharded(args.act_out);
            const bool post_l1 = attrs.emit_inject && args.post_out.has_value() && is_l1_height_sharded(*args.post_out);
            const bool has_live = args.live_rows_table.has_value();
            const bool live_is_dram =
                has_live && args.live_rows_table->memory_config().buffer_type() == BufferType::DRAM;

            constexpr std::uint32_t cb_in0 = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_w = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_part = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_recv = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_live_scratch = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;
            constexpr std::uint32_t sem_recv = 0;

            constexpr std::uint32_t fp32_tile = 4096;
            const tt::DataFormat w_fmt = to_data_format(args.w_down_inject.dtype());
            const std::uint32_t w_tile = detail::dense_stream_tile_bytes(args.w_down_inject.dtype());

            ProgramDescriptor desc;

            // CB 0: activation xn (zero-copy if 16c L1 matches Direct16c, else transient 16-tile L1 buffer).
            if (xn_info.mode == 1) {
                desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_in0, args.xn));
            } else {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = p.kt_per_worker * fp32_tile,
                    .core_ranges = worker_crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(cb_in0),
                        .data_format = tt::DataFormat::Float32,
                        .page_size = fp32_tile,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            }

            // CB 1: weight ring buffer.
            desc.cbs.push_back(CBDescriptor{
                .total_size = p.ring_depth * p.blk_k * w_tile,
                .core_ranges = worker_crs,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_w),
                    .data_format = w_fmt,
                    .page_size = w_tile,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            // CB 2: FP32 partial output (2 tiles).
            desc.cbs.push_back(CBDescriptor{
                .total_size = 2U * fp32_tile,
                .core_ranges = worker_crs,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_part),
                    .data_format = tt::DataFormat::Float32,
                    .page_size = fp32_tile,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            // CB 3: FP32 split-K receive buffer (16 tiles on all 16 cores so its L1 address is identical everywhere).
            desc.cbs.push_back(CBDescriptor{
                .total_size = p.total_cores * fp32_tile,
                .core_ranges = worker_crs,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_recv),
                    .data_format = tt::DataFormat::Float32,
                    .page_size = fp32_tile,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            // CB 4: 64B-aligned L1 scratch for live_rows_table read (allocated after CB 3 so CB 3 never shifts).
            if (has_live) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = 64U,
                    .core_ranges = worker_crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(cb_live_scratch),
                        .data_format = tt::DataFormat::RawUInt32,
                        .page_size = 64U,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            }

            // CB 16: output (sharded zero-copy on cores[0..7] if act_out is L1-sharded, plus 1-tile transient
            // on cores[8] when emit_inject=true; or 1-tile transient on all workers when act_out is DRAM).
            if (act_l1) {
                desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_out, args.act_out));
                if (p.emit_inject) {
                    const CoreRangeSet inj_crs(CoreRange(p.reducer_cores[8], p.reducer_cores[8]));
                    desc.cbs.push_back(CBDescriptor{
                        .total_size = fp32_tile,
                        .core_ranges = inj_crs,
                        .format_descriptors = {{CBFormatDescriptor{
                            .buffer_index = static_cast<std::uint8_t>(cb_out),
                            .data_format = tt::DataFormat::Float32,
                            .page_size = fp32_tile,
                            .tile = std::nullopt,
                            .face_geometry = std::nullopt}}},
                        .remote_format_descriptors = {},
                    });
                }
            } else {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = fp32_tile,
                    .core_ranges = worker_crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(cb_out),
                        .data_format = tt::DataFormat::Float32,
                        .page_size = fp32_tile,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            }

            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_recv, .core_ranges = worker_crs, .initial_value = 0});

            // NCRISC (NOC_0): K-sharded DRAM weight reader.
            KernelDescriptor reader;
            reader.kernel_source = gr_down_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {cb_w, p.nt, p.kt_per_bank, p.kt_per_worker, p.blk_k, w_tile};
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): xn reader + partial sender + reducer wait + act_out/post_out writer.
            KernelDescriptor writer;
            writer.kernel_source = gr_down_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_in0,
                cb_part,
                cb_recv,
                cb_out,
                p.nt,
                p.kt_per_worker,
                p.total_cores,
                xn_info.mode,
                xn_info.tiles_per_shard,
                act_l1 ? 1U : 0U,
                p.emit_inject ? 1U : 0U,
                post_l1 ? 1U : 0U,
                has_live ? 1U : 0U,
                live_is_dram ? 1U : 0U,
                sem_recv,
                cb_live_scratch};
            TensorAccessorArgs(xn_info.mode == 0 ? *args.xn.buffer() : *args.act_out.buffer())
                .append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.act_out.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(
                (p.emit_inject && !post_l1 && args.post_out.has_value()) ? *args.post_out->buffer()
                                                                         : *args.act_out.buffer())
                .append_to(writer.compile_time_args);
            TensorAccessorArgs(has_live ? *args.live_rows_table->buffer() : *args.act_out.buffer())
                .append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            // Common runtime args for writer: reducer physical coords (0..NT-1) + post_out L1 coords (NT..NT+3).
            writer.common_runtime_args.reserve(p.nt + detail::kGrDownPostReplicas);
            for (std::uint32_t ni = 0; ni < p.nt; ++ni) {
                writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(p.reducer_cores[ni])));
            }
            for (std::uint32_t pi = 0; pi < detail::kGrDownPostReplicas; ++pi) {
                writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(p.post_cores[pi])));
            }

            // TRISC: split-K matmul + parallel FP32 reduction + SiLU / 2*sigmoid epilogue.
            KernelDescriptor compute;
            compute.kernel_source = gr_down_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_in0,
                cb_w,
                cb_part,
                cb_recv,
                cb_out,
                p.nt,
                p.kt_per_worker,
                p.blk_k,
                p.total_cores,
                has_live ? 1U : 0U,
                cb_live_scratch};
            ComputeConfigDescriptor cc{
                .math_fidelity = p.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_recv] = UnpackToDestMode::UnpackToDestFp32;
            if (args.scales) {
                configure_q8(desc, p, reader, compute, cc, worker_crs);
            }
            compute.config = cc;

            for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                const CoreCoord c = p.cores[cid];
                const std::uint32_t reduce_n =
                    p.core_reduce_n[cid] >= 0 ? static_cast<std::uint32_t>(p.core_reduce_n[cid]) : 0xFFFFFFFFU;

                set_reader_args(reader, c, args, p, cid);
                std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                w_args.emplace_back(args.xn.buffer());
                w_args.emplace_back(args.act_out.buffer());
                if (args.post_out.has_value()) {
                    w_args.emplace_back(args.post_out->buffer());
                } else {
                    w_args.emplace_back(std::uint32_t{0});
                }
                if (args.live_rows_table.has_value()) {
                    w_args.emplace_back(args.live_rows_table->buffer());
                } else {
                    w_args.emplace_back(std::uint32_t{0});
                }
                w_args.emplace_back(cid);
                w_args.emplace_back(p.core_k_start[cid]);
                w_args.emplace_back(reduce_n);

                if (xn_info.mode == 2) {
                    const std::uint32_t first_shard = p.core_k_start[cid] / xn_info.tiles_per_shard;
                    const std::uint32_t first_tile_in_shard = p.core_k_start[cid] % xn_info.tiles_per_shard;
                    const std::uint32_t num_shards =
                        (xn_info.tiles_per_shard < p.kt_per_worker) ? (p.kt_per_worker / xn_info.tiles_per_shard) : 1U;
                    w_args.emplace_back(num_shards);
                    w_args.emplace_back(first_tile_in_shard);
                    for (std::uint32_t s = 0; s < num_shards; ++s) {
                        const CoreCoord phys = dev->worker_core_from_logical_core(xn_info.shard_cores[first_shard + s]);
                        w_args.emplace_back(pack_xy(phys));
                    }
                }
                writer.emplace_runtime_args(c, w_args);
                compute.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{reduce_n});
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }
    };

    struct MultiRow {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*act_out*/) {
            auto* dev = args.xn.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            GrDownConfig cfg;
            cfg.emit_inject = attrs.emit_inject;
            cfg.fidelity = attrs.fidelity;
            cfg.weight_format = attrs.format;
            const detail::GrDownPlan p =
                detail::plan_gr_down(attrs.k, attrs.n, info, cfg, args.w_down_inject.dtype(), attrs.m_tiles);

            // Partition available compute grid cores into G disjoint 16-core row-sharded groups (group 0 = Direct16c).
            const std::uint32_t total_grid = info.grid_x * info.grid_y;
            const std::uint32_t num_groups =
                std::min<std::uint32_t>({p.m_tiles, std::max<std::uint32_t>(1U, total_grid / p.total_cores), 6U});
            std::vector<std::vector<CoreCoord>> groups;
            groups.reserve(num_groups);
            groups.push_back(p.cores);
            if (num_groups > 1U) {
                std::vector<CoreCoord> extras;
                extras.reserve(total_grid - p.total_cores);
                for (std::uint32_t y = 0; y < info.grid_y; ++y) {
                    for (std::uint32_t x = 0; x < info.grid_x; ++x) {
                        const CoreCoord c{x, y};
                        if (std::find(p.cores.begin(), p.cores.end(), c) == p.cores.end()) {
                            extras.push_back(c);
                        }
                    }
                }
                for (std::uint32_t g = 1U; g < num_groups; ++g) {
                    const std::size_t off = std::size_t{g - 1U} * p.total_cores;
                    groups.emplace_back(
                        extras.begin() + static_cast<std::ptrdiff_t>(off),
                        extras.begin() + static_cast<std::ptrdiff_t>(off + p.total_cores));
                }
            }
            std::vector<CoreCoord> all_cores;
            all_cores.reserve(std::size_t{num_groups} * p.total_cores);
            for (const auto& grp : groups) {
                all_cores.insert(all_cores.end(), grp.begin(), grp.end());
            }
            const CoreRangeSet worker_crs = detail::cores_to_range_set(all_cores);

            constexpr std::uint32_t cb_in0 = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_w = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_part = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_recv = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;
            constexpr std::uint32_t sem_recv_0 = 0;
            constexpr std::uint32_t sem_recv_1 = 1;
            constexpr std::uint32_t sem_ack = 2;

            constexpr std::uint32_t fp32_tile = 4096;
            const tt::DataFormat w_fmt = to_data_format(args.w_down_inject.dtype());
            const std::uint32_t w_tile = detail::dense_stream_tile_bytes(args.w_down_inject.dtype());

            ProgramDescriptor desc;

            auto add_cb = [&](std::uint32_t idx, std::uint32_t total_size, tt::DataFormat fmt, std::uint32_t page) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = total_size,
                    .core_ranges = worker_crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(idx),
                        .data_format = fmt,
                        .page_size = page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            };

            add_cb(cb_in0, 2U * p.kt_per_worker * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_w, p.nt * p.kt_per_worker * w_tile, w_fmt, w_tile);
            add_cb(cb_part, p.nt * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_recv, 2U * p.total_cores * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_out, 2U * fp32_tile, tt::DataFormat::Float32, fp32_tile);

            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_recv_0, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_recv_1, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_ack, .core_ranges = worker_crs, .initial_value = 0});

            // NCRISC (NOC_0): K-sharded DRAM weight reader (pins full slice in CB_W once).
            KernelDescriptor reader;
            reader.kernel_source = gr_down_kernels::reader_multirow;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {cb_w, p.nt, p.kt_per_bank, p.kt_per_worker, w_tile};
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): double-buffered xn reader + partial sender + ping-pong reducer + DRAM writer.
            KernelDescriptor writer;
            writer.kernel_source = gr_down_kernels::writer_multirow;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_in0,
                cb_part,
                cb_recv,
                cb_out,
                p.nt,
                p.kt_per_worker,
                p.total_cores,
                p.emit_inject ? 1U : 0U,
                sem_recv_0,
                sem_recv_1,
                sem_ack,
            };
            TensorAccessorArgs(*args.xn.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.act_out.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(
                (p.emit_inject && args.post_out.has_value()) ? *args.post_out->buffer() : *args.act_out.buffer())
                .append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            // Common runtime args: per group g, reducer coords (0..NT-1) + worker coords (NT..NT+TOTAL-1).
            const std::uint32_t cra_stride = p.nt + p.total_cores;
            writer.common_runtime_args.reserve(std::size_t{num_groups} * cra_stride);
            for (std::uint32_t g = 0; g < num_groups; ++g) {
                std::vector<CoreCoord> grp_reducers(p.nt);
                for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                    if (p.core_reduce_n[cid] >= 0) {
                        grp_reducers[static_cast<std::size_t>(p.core_reduce_n[cid])] = groups[g][cid];
                    }
                }
                for (std::uint32_t ni = 0; ni < p.nt; ++ni) {
                    writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(grp_reducers[ni])));
                }
                for (std::uint32_t wid = 0; wid < p.total_cores; ++wid) {
                    writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(groups[g][wid])));
                }
            }

            // TRISC: multi-row split-K matmul + parallel FP32 reduction + SiLU / 2*sigmoid epilogue.
            KernelDescriptor compute;
            compute.kernel_source = gr_down_kernels::compute_multirow;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_in0,
                cb_w,
                cb_part,
                cb_recv,
                cb_out,
                p.nt,
                p.kt_per_worker,
                p.total_cores,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = p.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_recv] = UnpackToDestMode::UnpackToDestFp32;
            if (args.scales) {
                configure_q8(desc, p, reader, compute, cc, worker_crs);
            }
            compute.config = cc;

            const std::uint32_t base_m = p.m_tiles / num_groups;
            const std::uint32_t rem_m = p.m_tiles % num_groups;
            for (std::uint32_t g = 0; g < num_groups; ++g) {
                const std::uint32_t m_count = base_m + (g < rem_m ? 1U : 0U);
                const std::uint32_t m_start = g * base_m + std::min(g, rem_m);
                const std::uint32_t cra_base = g * cra_stride;
                for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                    const CoreCoord c = groups[g][cid];
                    const std::uint32_t reduce_n =
                        p.core_reduce_n[cid] >= 0 ? static_cast<std::uint32_t>(p.core_reduce_n[cid]) : 0xFFFFFFFFU;

                    set_reader_args(reader, c, args, p, cid);

                    std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                    w_args.emplace_back(args.xn.buffer());
                    w_args.emplace_back(args.act_out.buffer());
                    if (args.post_out.has_value()) {
                        w_args.emplace_back(args.post_out->buffer());
                    } else {
                        w_args.emplace_back(std::uint32_t{0});
                    }
                    w_args.emplace_back(cid);
                    w_args.emplace_back(p.core_k_start[cid]);
                    w_args.emplace_back(reduce_n);
                    w_args.emplace_back(m_start);
                    w_args.emplace_back(m_count);
                    w_args.emplace_back(cra_base);
                    writer.emplace_runtime_args(c, w_args);
                    compute.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{reduce_n, m_count});
                }
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }
    };

    using program_factory_t = std::variant<MultiCore, MultiRow>;

    static program_factory_t select_program_factory(const operation_attributes_t& attrs, const tensor_args_t&) {
        if (attrs.m_tiles > 1U) {
            return MultiRow{};
        }
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        if (args.xn.device() == nullptr || args.w_down_inject.device() == nullptr || args.act_out.device() == nullptr ||
            args.xn.device() != args.w_down_inject.device() || args.xn.device() != args.act_out.device()) {
            throw std::invalid_argument("gr_down: xn, w_down_inject, and act_out must be on the same device");
        }
        if (attrs.emit_inject && !args.post_out.has_value()) {
            throw std::invalid_argument("gr_down: post_out is required when emit_inject=true");
        }
        if (!attrs.emit_inject && args.post_out.has_value()) {
            throw std::invalid_argument("gr_down: post_out must be omitted when emit_inject=false");
        }
        if (args.post_out.has_value() && args.post_out->device() != args.xn.device()) {
            throw std::invalid_argument("gr_down: post_out must be on the same device");
        }
        if (args.live_rows_table.has_value() && args.live_rows_table->device() != args.xn.device()) {
            throw std::invalid_argument("gr_down: live_rows_table must be on the same device");
        }

        if (args.xn.layout() != Layout::TILE || args.w_down_inject.layout() != Layout::TILE ||
            args.act_out.layout() != Layout::TILE) {
            throw std::invalid_argument("gr_down: xn, w_down_inject, and act_out must have TILE layout");
        }
        if (args.post_out.has_value() && args.post_out->layout() != Layout::TILE) {
            throw std::invalid_argument("gr_down: post_out must have TILE layout");
        }

        if (args.act_out.buffer() == args.xn.buffer() || args.act_out.buffer() == args.w_down_inject.buffer()) {
            throw std::invalid_argument("gr_down: act_out must not alias xn or w_down_inject");
        }
        if (args.post_out.has_value() &&
            (args.post_out->buffer() == args.xn.buffer() || args.post_out->buffer() == args.w_down_inject.buffer() ||
             args.post_out->buffer() == args.act_out.buffer())) {
            throw std::invalid_argument("gr_down: post_out must not alias xn, w_down_inject, or act_out");
        }

        if (args.xn.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("gr_down: xn dtype must be FLOAT32");
        }
        if (args.act_out.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("gr_down: act_out dtype must be FLOAT32");
        }
        if (args.post_out.has_value() && args.post_out->dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("gr_down: post_out dtype must be FLOAT32");
        }

        const auto& xn_shape = args.xn.logical_shape();
        const auto& w_shape = args.w_down_inject.logical_shape();
        const auto& act_shape = args.act_out.logical_shape();
        validate_unit_batch_dims(xn_shape, "xn");
        validate_unit_batch_dims(w_shape, "w_down_inject");
        validate_unit_batch_dims(act_shape, "act_out");

        if (attrs.m_tiles == 0U) {
            throw std::invalid_argument("gr_down: m_tiles must be >= 1");
        }
        const std::uint32_t expected_rows = attrs.m_tiles * detail::kGrDownTile;

        if (xn_shape[-2] != expected_rows || xn_shape[-1] != detail::kGrDownK) {
            throw std::invalid_argument("gr_down: xn shape must be [..., 32*M_tiles, 8192]");
        }
        if (act_shape[-2] != expected_rows || act_shape[-1] != detail::kGrDownActN) {
            throw std::invalid_argument("gr_down: act_out shape must be [..., 32*M_tiles, 256]");
        }

        auto* dev = args.xn.device();
        const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
        GrDownConfig cfg;
        cfg.emit_inject = attrs.emit_inject;
        cfg.fidelity = attrs.fidelity;
        cfg.weight_format = attrs.format;
        const detail::GrDownPlan plan =
            detail::plan_gr_down(attrs.k, attrs.n, info, cfg, args.w_down_inject.dtype(), attrs.m_tiles);

        detail::validate_gr_down_scales(
            plan, args.scales ? &args.scales->tensor_spec() : nullptr, dev->dram_grid_size());
        if (args.scales) {
            const auto& sc = *args.scales;
            const auto& code = args.w_down_inject;
            if (!sc.is_allocated() || sc.device() != dev || sc.buffer() == args.xn.buffer() || !code.is_allocated() ||
                w_shape != ttnn::Shape({1, 1, plan.n, plan.k}) || code.padded_shape() != w_shape ||
                sc.buffer() == code.buffer() || sc.buffer() == args.act_out.buffer() ||
                (args.post_out && sc.buffer() == args.post_out->buffer())) {
                throw std::invalid_argument("gr_down: invalid Q8 code/scale pair");
            }
            const auto tile = code.tensor_spec().tile();
            if (tile.get_tile_shape() != std::array{kQ8CodeTile, kQ8CodeTile} ||
                tile.get_face_shape() != std::array{16U, 16U} || tile.get_transpose_within_face() ||
                tile.get_transpose_of_faces() || code.buffer()->page_size() != kQ8CodeTileBytes) {
                throw std::invalid_argument(
                    "gr_down: Q8 code requires untransposed 32x32 tiles with 16x16 faces and 1088-byte pages");
            }
        }
        if (w_shape[-2] != plan.n || w_shape[-1] != plan.k) {
            throw std::invalid_argument("gr_down: w_down_inject shape must be [..., N, K]");
        }
        const MemoryConfig expected_w_mc =
            gr_down_weight_memory_config(plan.k, plan.n, args.w_down_inject.dtype(), *dev);
        if (args.w_down_inject.memory_config() != expected_w_mc) {
            throw std::invalid_argument(
                "gr_down: w_down_inject memory config does not match gr_down_weight_memory_config");
        }

        if (attrs.m_tiles > 1U) {
            if (!is_dram_interleaved(args.xn)) {
                throw std::invalid_argument("gr_down: multi-row (R > 32) requires DRAM INTERLEAVED xn");
            }
            if (!is_dram_interleaved(args.act_out)) {
                throw std::invalid_argument("gr_down: multi-row (R > 32) requires DRAM INTERLEAVED act_out");
            }
            if (args.post_out.has_value()) {
                const auto& post_shape = args.post_out->logical_shape();
                validate_unit_batch_dims(post_shape, "post_out");
                if (!is_dram_interleaved(*args.post_out)) {
                    throw std::invalid_argument("gr_down: multi-row (R > 32) requires DRAM INTERLEAVED post_out");
                }
                if (post_shape[-2] != expected_rows || post_shape[-1] != detail::kGrDownTile) {
                    throw std::invalid_argument("gr_down: multi-row post_out shape must be [..., 32*M_tiles, 32]");
                }
            }
            if (args.live_rows_table.has_value()) {
                throw std::invalid_argument("gr_down: live_rows_table is not supported for multi-row (R > 32)");
            }
        } else {
            (void)inspect_xn(args.xn, plan);

            if (!is_dram_interleaved(args.act_out) &&
                args.act_out.memory_config() != gr_down_act_l1_memory_config(info)) {
                throw std::invalid_argument(
                    "gr_down: act_out must be DRAM INTERLEAVED or match gr_down_act_l1_memory_config(dev)");
            }

            if (args.post_out.has_value()) {
                const auto& post_shape = args.post_out->logical_shape();
                validate_unit_batch_dims(post_shape, "post_out");
                if (is_dram_interleaved(*args.post_out)) {
                    if (post_shape[-2] != detail::kGrDownTile || post_shape[-1] != detail::kGrDownTile) {
                        throw std::invalid_argument("gr_down: DRAM post_out shape must be [..., 32, 32]");
                    }
                } else if (args.post_out->memory_config() == gr_down_post_l1_memory_config(info)) {
                    if (post_shape[-2] != detail::kGrDownPostReplicas * detail::kGrDownTile ||
                        post_shape[-1] != detail::kGrDownTile) {
                        throw std::invalid_argument("gr_down: L1-replicated post_out shape must be [..., 128, 32]");
                    }
                } else {
                    throw std::invalid_argument(
                        "gr_down: post_out must be DRAM INTERLEAVED or match gr_down_post_l1_memory_config(dev)");
                }
            }

            if (args.live_rows_table.has_value()) {
                const Tensor& lr = *args.live_rows_table;
                if (lr.dtype() != ttnn::DataType::UINT32) {
                    throw std::invalid_argument("gr_down: live_rows_table dtype must be UINT32");
                }
                if (lr.layout() != Layout::ROW_MAJOR) {
                    throw std::invalid_argument("gr_down: live_rows_table layout must be ROW_MAJOR");
                }
                if (lr.logical_shape().volume() != 1) {
                    throw std::invalid_argument("gr_down: live_rows_table must have volume 1");
                }
                if (lr.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
                    throw std::invalid_argument("gr_down: live_rows_table must be INTERLEAVED");
                }
            }
        }
    }

    static void validate_on_program_cache_hit(const operation_attributes_t& attrs, const tensor_args_t& args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.act_out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.act_out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.format,
            args.scales.has_value(),
            args.scales ? args.scales->tensor_spec() : args.w_down_inject.tensor_spec(),
            args.w_down_inject.tensor_spec(),
            attrs.emit_inject,
            attrs.fidelity,
            attrs.k,
            attrs.n,
            attrs.m_tiles,
            args.xn.dtype(),
            args.xn.memory_config(),
            args.w_down_inject.dtype(),
            args.w_down_inject.memory_config(),
            args.act_out.dtype(),
            args.act_out.memory_config(),
            args.post_out.has_value(),
            args.post_out.has_value() ? args.post_out->dtype() : ttnn::DataType::INVALID,
            args.post_out.has_value() ? args.post_out->memory_config() : MemoryConfig{},
            args.live_rows_table.has_value(),
            args.live_rows_table.has_value() ? args.live_rows_table->memory_config() : MemoryConfig{});
    }
};

}  // namespace

void gr_down(
    const ttnn::Tensor& xn,
    const ttnn::Tensor& w_down_inject,
    const ttnn::Tensor& act_out,
    std::optional<ttnn::Tensor> post_out,
    const GrDownConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table,
    std::optional<ttnn::Tensor> scales) {
    if (xn.device() == nullptr || w_down_inject.device() == nullptr || act_out.device() == nullptr) {
        throw std::invalid_argument("gr_down: xn, w_down_inject, and act_out must be on a device");
    }

    const std::uint32_t k = detail::kGrDownK;
    const std::uint32_t n = cfg.emit_inject ? detail::kGrDownInjectN : detail::kGrDownActN;

    const auto& xn_shape = xn.logical_shape();
    validate_unit_batch_dims(xn_shape, "xn");
    const std::uint32_t rows = xn_shape[-2];
    if (rows == 0U || rows % detail::kGrDownTile != 0U) {
        throw std::invalid_argument("gr_down: xn rows must be a positive multiple of 32");
    }
    const std::uint32_t m_tiles = rows / detail::kGrDownTile;

    GrDownDeviceOperation::operation_attributes_t attrs{
        .format = cfg.weight_format.value_or(detail::weight_format_from_dtype(w_down_inject.dtype())),
        .emit_inject = cfg.emit_inject,
        .fidelity = cfg.fidelity,
        .k = k,
        .n = n,
        .m_tiles = m_tiles,
    };
    GrDownDeviceOperation::tensor_args_t args{
        .xn = xn,
        .w_down_inject = w_down_inject,
        .act_out = act_out,
        .post_out = std::move(post_out),
        .live_rows_table = std::move(live_rows_table),
        .scales = std::move(scales),
    };
    ttnn::device_operation::launch<GrDownDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
