// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/gr_read.hpp"

#include <array>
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

#include "ops/dense_stream/plan.hpp"
#include "ops/gr_read/gr_read_kernel_sources.hpp"
#include "ops/gr_read/plan.hpp"
#include "ops/gr_up_mix/gr_up_mix_kernel_sources.hpp"
#include "ops/q8_code_matmul/q8_code_matmul_kernel_sources.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include "ttiom/ops/gr_write_norm.hpp"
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
        default: throw std::invalid_argument("gr_read: unsupported DataType");
    }
}

std::uint32_t pack_xy(const CoreCoord& phys) {
    return (static_cast<std::uint32_t>(phys.x) << 16U) | (static_cast<std::uint32_t>(phys.y) & 0xFFFFU);
}

void validate_unit_batch_dims(const ttnn::Shape& s, const char* name) {
    if (s.rank() < 2) {
        throw std::invalid_argument(std::string("gr_read: ") + name + " must have rank >= 2");
    }
    for (std::size_t i = 0; i + 2 < s.rank(); ++i) {
        if (s[i] != 1) {
            throw std::invalid_argument(std::string("gr_read: ") + name + " leading batch dimensions must be 1");
        }
    }
}

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

bool is_interleaved(const Tensor& t) { return t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED; }

bool is_l1_width_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
}

bool is_l1_height_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
}

struct XnShardInfo {
    std::uint32_t down_mode = 0;  // 0=DRAM interleaved, 1=L1 Direct16c zero-copy, 2=L1 remote NOC_1
    std::uint32_t up_mode = 0;    // 0=DRAM interleaved, 1=L1 per-tile, 2=L1 4-tile-group
    std::uint32_t tiles_per_shard = 0;
    std::vector<CoreCoord> shard_cores;
};

XnShardInfo inspect_xn(const Tensor& xn, const detail::GrDownPlan& down) {
    XnShardInfo out;
    if (is_dram_interleaved(xn)) {
        out.down_mode = 0;
        out.up_mode = 0;
        return out;
    }
    if (!is_l1_width_sharded(xn) || !xn.memory_config().shard_spec().has_value()) {
        throw std::invalid_argument("gr_read: xn must be DRAM INTERLEAVED or L1 WIDTH_SHARDED");
    }
    const ShardSpec& spec = *xn.memory_config().shard_spec();
    if (spec.shape[0] != detail::kGrDownTile || spec.shape[1] == 0 || spec.shape[1] % detail::kGrDownTile != 0) {
        throw std::invalid_argument("gr_read: xn L1 shard shape must be {32, multiple_of_32}");
    }
    const std::uint32_t tiles_per_shard = spec.shape[1] / detail::kGrDownTile;
    if (down.kt % tiles_per_shard != 0) {
        throw std::invalid_argument("gr_read: xn L1 shard width must evenly divide K");
    }
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    const std::vector<CoreCoord> cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    if (cores.size() != down.kt / tiles_per_shard) {
        throw std::invalid_argument("gr_read: xn L1 shard core count must equal K / shard_width");
    }
    if (down.kt_per_worker % tiles_per_shard != 0 && tiles_per_shard % down.kt_per_worker != 0) {
        throw std::invalid_argument("gr_read: xn L1 tiles_per_shard must divide or be a multiple of kt_per_worker");
    }
    out.tiles_per_shard = tiles_per_shard;
    out.shard_cores = cores;
    out.down_mode = (tiles_per_shard == down.kt_per_worker && cores == down.cores) ? 1U : 2U;
    out.up_mode = (tiles_per_shard % 4U == 0U) ? 2U : 1U;
    return out;
}

struct GrReadDeviceOperation {
    struct operation_attributes_t {
        bool emit_inject = true;
        bool emit_bf16 = true;
        bool emit_fp32 = false;
        bool mirror_dram = false;
        MathFidelity fidelity = MathFidelity::HiFi4;
        std::optional<WeightFormat> down_weight_format = std::nullopt;
        std::optional<WeightFormat> up_weight_format = std::nullopt;
        std::uint32_t n_down = 0;
        GrReadWriteMode write_mode = GrReadWriteMode::None;
        std::uint32_t eps_bits = 0;
        bool zero_centred = true;
        GrReadGrid grid = GrReadGrid::Direct16c;
    };
    struct tensor_args_t {
        const Tensor& xn;
        const Tensor& w_down_inject;
        const Tensor& w_up;
        std::optional<Tensor> post_out;
        std::optional<Tensor> x_bf16_out;
        std::optional<Tensor> x_fp32_out;
        std::optional<Tensor> x_dram_mirror;
        std::optional<Tensor> live_rows_table;
        std::optional<Tensor> down_scales;
        std::optional<Tensor> up_scales;
        std::optional<Tensor> wn_residual;
        std::optional<Tensor> wn_y;
        std::optional<Tensor> wn_shared_y;
        std::optional<Tensor> wn_post_in;
        std::optional<Tensor> wn_norm_w;
        std::optional<Tensor> wn_residual_out;
        std::optional<ttnn::Shape> up_scale_shape() const {
            return up_scales ? std::optional(up_scales->logical_shape()) : std::nullopt;
        }
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t&) {
            auto* dev = args.xn.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);

            const GrReadConfig cfg{
                .emit_inject = attrs.emit_inject,
                .emit_bf16 = attrs.emit_bf16,
                .emit_fp32 = attrs.emit_fp32,
                .mirror_dram = attrs.mirror_dram,
                .fidelity = attrs.fidelity,
                .down_weight_format = attrs.down_weight_format,
                .up_weight_format = attrs.up_weight_format,
                .write_mode = GrReadWriteMode::None,
                .grid = GrReadGrid::Direct16c,
            };
            const std::optional<ttnn::DataType> mirror_dt =
                args.x_dram_mirror.has_value() ? std::optional<ttnn::DataType>(args.x_dram_mirror->dtype())
                                               : std::nullopt;
            const detail::GrReadPlan plan = detail::plan_gr_read(
                detail::kGrDownK,
                attrs.n_down,
                info,
                cfg,
                args.w_down_inject.dtype(),
                args.w_up.dtype(),
                mirror_dt,
                args.up_scale_shape());
            const detail::GrDownPlan& dp = plan.down;
            const detail::GrUpMixPlan& up = plan.up;
            const XnShardInfo xn_info = inspect_xn(args.xn, dp);

            const CoreRangeSet worker_crs = detail::cores_to_range_set(dp.cores);
            const bool post_l1 = attrs.emit_inject && args.post_out.has_value() && is_l1_height_sharded(*args.post_out);
            const bool bf16_sharded = args.x_bf16_out.has_value() && is_l1_width_sharded(*args.x_bf16_out);
            const bool fp32_sharded = args.x_fp32_out.has_value() && is_l1_width_sharded(*args.x_fp32_out);
            const bool out_bf16_dram = attrs.emit_bf16 && !bf16_sharded;
            const bool out_fp32_dram = attrs.emit_fp32 && !fp32_sharded;
            const bool mirror_bf16 = attrs.mirror_dram && args.x_dram_mirror->dtype() == ttnn::DataType::BFLOAT16;
            const bool mirror_fp32 = attrs.mirror_dram && args.x_dram_mirror->dtype() == ttnn::DataType::FLOAT32;
            const bool has_live_rows = args.live_rows_table.has_value();
            const bool live_is_dram =
                has_live_rows && args.live_rows_table->memory_config().buffer_type() == BufferType::DRAM;

            constexpr std::uint32_t cb_in0 = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_w_down = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_down_part = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_down_recv = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_down_out = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_act = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_w_up = tt::CBIndex::c_6;
            constexpr std::uint32_t cb_xn = tt::CBIndex::c_7;
            constexpr std::uint32_t cb_up_part = tt::CBIndex::c_8;
            constexpr std::uint32_t cb_up_recv = tt::CBIndex::c_9;
            constexpr std::uint32_t cb_live = tt::CBIndex::c_10;
            constexpr std::uint32_t cb_down_scale = tt::CBIndex::c_11;
            constexpr std::uint32_t cb_down_raw = tt::CBIndex::c_12;
            constexpr std::uint32_t cb_up_scale = tt::CBIndex::c_13;
            constexpr std::uint32_t cb_up_raw = tt::CBIndex::c_14;
            constexpr std::uint32_t cb_out_bf16 = tt::CBIndex::c_16;
            constexpr std::uint32_t cb_out_fp32 = tt::CBIndex::c_17;

            const bool down_q8 = (dp.weight_format == WeightFormat::Q8Code);
            const bool up_q8 = (up.weight_format == WeightFormat::Q8Code);

            constexpr std::uint32_t sem_down_recv = 0;
            constexpr std::uint32_t sem_act = 1;
            constexpr std::uint32_t sem_up_recv = 2;

            constexpr std::uint32_t fp32_tile = 4096U;
            constexpr std::uint32_t bf16_tile = 2048U;
            const tt::DataFormat w_down_fmt = to_data_format(args.w_down_inject.dtype());
            const std::uint32_t w_down_tile = detail::dense_stream_tile_bytes(args.w_down_inject.dtype());
            const tt::DataFormat w_up_fmt = to_data_format(args.w_up.dtype());
            const std::uint32_t w_up_tile = detail::dense_stream_tile_bytes(args.w_up.dtype());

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

            if (xn_info.down_mode == 1U) {
                desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_in0, args.xn));
            } else {
                add_cb(cb_in0, dp.kt_per_worker * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            }
            add_cb(cb_w_down, plan.cb_w_down_tiles * w_down_tile, w_down_fmt, w_down_tile);
            add_cb(cb_down_part, dp.nt * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_down_recv, dp.total_cores * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_down_out, fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_act, up.kt * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_w_up, plan.cb_w_up_tiles * w_up_tile, w_up_fmt, w_up_tile);
            add_cb(cb_xn, 16U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_up_part, plan.cb_up_part_tiles * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_up_recv, 16U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            if (has_live_rows) {
                add_cb(cb_live, 64U, tt::DataFormat::RawUInt32, 64U);
            }
            if (down_q8) {
                add_cb(cb_down_scale, dp.blk_k * dp.ring_depth * fp32_tile, tt::DataFormat::Float32, fp32_tile);
                add_cb(cb_down_raw, dp.blk_k * 64U, tt::DataFormat::UInt16, 64U);
            }
            if (up_q8) {
                add_cb(cb_up_scale, detail::kGrScaleTiles * fp32_tile, tt::DataFormat::Float32, fp32_tile);
                add_cb(cb_up_raw, detail::kGrRawBytes, tt::DataFormat::UInt16, 64U);
            }

            if (up.pack_bf16) {
                if (bf16_sharded) {
                    desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_out_bf16, *args.x_bf16_out));
                } else {
                    add_cb(cb_out_bf16, up.out_tiles_per_core * bf16_tile, tt::DataFormat::Float16_b, bf16_tile);
                }
            }
            if (up.pack_fp32) {
                if (fp32_sharded) {
                    desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_out_fp32, *args.x_fp32_out));
                } else {
                    add_cb(cb_out_fp32, up.out_tiles_per_core * fp32_tile, tt::DataFormat::Float32, fp32_tile);
                }
            }

            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_down_recv, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_act, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_up_recv, .core_ranges = worker_crs, .initial_value = 0});

            // NCRISC (NOC_0): streams w_down_inject then w_up.
            std::string rd_prefix;
            std::string mm_prefix;
            if (down_q8) {
                rd_prefix += "#define GR_DOWN_Q8 1\n#define CB_DOWN_SCALE " + std::to_string(cb_down_scale) +
                             "\n#define CB_DOWN_RAW " + std::to_string(cb_down_raw) + "\n";
                mm_prefix += "#define GR_DOWN_Q8 1\n#define CB_DOWN_SCALE " + std::to_string(cb_down_scale) + "\n";
            }
            if (up_q8) {
                rd_prefix += "#define GR_UP_Q8 1\n#define CB_SCALE " + std::to_string(cb_up_scale) +
                             "\n#define CB_RAW " + std::to_string(cb_up_raw) + "\n";
                mm_prefix += "#define GR_UP_Q8 1\n#define CB_SCALE " + std::to_string(cb_up_scale) + "\n";
            }
            if (down_q8 || up_q8) {
                rd_prefix += q8_code_matmul_kernels::scale_read_helper;
                mm_prefix += q8_code_matmul_kernels::scale_apply_helper;
            }
            if (up_q8) {
                rd_prefix += gr_up_mix_kernels::q8_reader;
                mm_prefix += gr_up_mix_kernels::q8_compute;
            }

            KernelDescriptor reader;
            reader.kernel_source = rd_prefix + gr_read_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {
                cb_w_down,
                dp.nt,
                dp.kt_per_bank,
                dp.kt_per_worker,
                plan.down_blk_k,
                w_down_tile,
                cb_w_up,
                up.kt,
                plan.up_blk_n,
                w_up_tile,
                plan.cb_w_down_tiles,
                plan.cb_w_up_tiles,
            };
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): xn, GrDown partials + act broadcast / post write, GrUpMix scatter/recv/outputs.
            const std::uint32_t live_page_bytes =
                has_live_rows ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size()) : 4U;

            KernelDescriptor writer;
            writer.kernel_source = gr_read_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_in0,
                cb_down_part,
                cb_down_recv,
                cb_down_out,
                cb_act,
                cb_xn,
                cb_up_part,
                cb_up_recv,
                cb_live,
                cb_out_bf16,
                cb_out_fp32,
                dp.nt,
                dp.kt_per_worker,
                dp.total_cores,
                up.kt,
                xn_info.down_mode,
                xn_info.tiles_per_shard,
                xn_info.up_mode,
                dp.emit_inject ? 1U : 0U,
                post_l1 ? 1U : 0U,
                out_bf16_dram ? 1U : 0U,
                out_fp32_dram ? 1U : 0U,
                mirror_bf16 ? 1U : 0U,
                mirror_fp32 ? 1U : 0U,
                has_live_rows ? 1U : 0U,
                live_is_dram ? 1U : 0U,
                live_page_bytes,
                sem_down_recv,
                sem_act,
                sem_up_recv,
                plan.cb_up_part_tiles,
            };

            const Buffer* xn_buf = args.xn.buffer();
            const Buffer* post_buf =
                (dp.emit_inject && !post_l1 && args.post_out.has_value()) ? args.post_out->buffer() : xn_buf;
            const Buffer* bf16_buf = args.x_bf16_out.has_value() ? args.x_bf16_out->buffer() : xn_buf;
            const Buffer* fp32_buf = args.x_fp32_out.has_value() ? args.x_fp32_out->buffer() : xn_buf;
            const Buffer* mirror_buf = args.x_dram_mirror.has_value() ? args.x_dram_mirror->buffer() : xn_buf;
            const Buffer* live_buf = has_live_rows ? args.live_rows_table->buffer() : xn_buf;

            TensorAccessorArgs(*xn_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*post_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*bf16_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*fp32_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*mirror_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*live_buf).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            std::vector<CoreCoord> phys(dp.total_cores);
            for (std::uint32_t i = 0; i < dp.total_cores; ++i) {
                phys[i] = dev->worker_core_from_logical_core(dp.cores[i]);
            }

            writer.common_runtime_args.reserve(dp.total_cores + dp.nt + detail::kGrDownPostReplicas);
            for (std::uint32_t i = 0; i < dp.total_cores; ++i) {
                writer.common_runtime_args.push_back(pack_xy(phys[i]));
            }
            for (std::uint32_t ni = 0; ni < dp.nt; ++ni) {
                writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(dp.reducer_cores[ni])));
            }
            for (std::uint32_t pi = 0; pi < detail::kGrDownPostReplicas; ++pi) {
                writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(dp.post_cores[pi])));
            }

            // TRISC: fused GrDown + GrUpMix compute.
            KernelDescriptor compute;
            compute.kernel_source = mm_prefix + gr_read_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_in0,
                cb_w_down,
                cb_down_part,
                cb_down_recv,
                cb_down_out,
                cb_act,
                cb_w_up,
                cb_xn,
                cb_up_part,
                cb_up_recv,
                cb_out_bf16,
                cb_out_fp32,
                cb_live,
                dp.nt,
                dp.kt_per_worker,
                plan.down_blk_k,
                dp.total_cores,
                up.kt,
                plan.up_blk_n,
                up.nt_per_core,
                up.pack_bf16 ? 1U : 0U,
                up.pack_fp32 ? 1U : 0U,
                has_live_rows ? 1U : 0U,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = attrs.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_down_recv] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_xn] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_up_recv] = UnpackToDestMode::UnpackToDestFp32;
            if (down_q8) {
                cc.unpack_to_dest_mode[cb_down_scale] = UnpackToDestMode::UnpackToDestFp32;
            }
            if (up_q8) {
                cc.unpack_to_dest_mode[cb_up_scale] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = cc;

            std::vector<CoreCoord> xn_phys_cores;
            if (xn_info.down_mode != 0U) {
                xn_phys_cores.reserve(xn_info.shard_cores.size());
                for (const CoreCoord& c : xn_info.shard_cores) {
                    xn_phys_cores.push_back(dev->worker_core_from_logical_core(c));
                }
            }

            for (std::uint32_t cid = 0; cid < dp.total_cores; ++cid) {
                const CoreCoord c = dp.cores[cid];
                const std::uint32_t reduce_n =
                    dp.core_reduce_n[cid] >= 0 ? static_cast<std::uint32_t>(dp.core_reduce_n[cid]) : 0xFFFFFFFFU;

                reader.emplace_runtime_args(
                    c,
                    {args.w_down_inject.buffer(),
                     args.w_up.buffer(),
                     dp.core_bank[cid],
                     dp.core_bank_k_start[cid],
                     up.core_n_start[cid],
                     up.core_n_end[cid],
                     args.down_scales ? args.down_scales->buffer() : args.w_down_inject.buffer(),
                     args.up_scales ? args.up_scales->buffer() : args.w_up.buffer()});

                std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                w_args.emplace_back(args.xn.buffer());
                w_args.emplace_back(args.post_out.has_value() ? args.post_out->buffer() : args.xn.buffer());
                w_args.emplace_back(args.x_bf16_out.has_value() ? args.x_bf16_out->buffer() : args.xn.buffer());
                w_args.emplace_back(args.x_fp32_out.has_value() ? args.x_fp32_out->buffer() : args.xn.buffer());
                w_args.emplace_back(args.x_dram_mirror.has_value() ? args.x_dram_mirror->buffer() : args.xn.buffer());
                w_args.emplace_back(has_live_rows ? args.live_rows_table->buffer() : args.xn.buffer());
                w_args.emplace_back(cid);
                w_args.emplace_back(dp.core_k_start[cid]);
                w_args.emplace_back(reduce_n);
                w_args.emplace_back(up.core_stream[cid]);
                w_args.emplace_back(up.core_out_u_start[cid]);

                const std::uint32_t dst_cid_base = up.core_u_start[cid] / up.out_tiles_per_core;
                for (std::uint32_t g = 0; g < 4; ++g) {
                    w_args.emplace_back(pack_xy(phys[dst_cid_base + g]));
                }

                if (xn_info.down_mode == 2U) {
                    const std::uint32_t first_shard = dp.core_k_start[cid] / xn_info.tiles_per_shard;
                    const std::uint32_t first_tile_in_shard = dp.core_k_start[cid] % xn_info.tiles_per_shard;
                    const std::uint32_t num_shards = (xn_info.tiles_per_shard < dp.kt_per_worker)
                                                         ? (dp.kt_per_worker / xn_info.tiles_per_shard)
                                                         : 1U;
                    w_args.emplace_back(num_shards);
                    w_args.emplace_back(first_tile_in_shard);
                    for (std::uint32_t s = 0; s < num_shards; ++s) {
                        w_args.emplace_back(pack_xy(xn_phys_cores[first_shard + s]));
                    }
                }

                if (xn_info.up_mode == 2U) {
                    for (std::uint32_t s = 0; s < 4; ++s) {
                        const std::uint32_t g = s * detail::kGrUpMixOutTiles + up.core_out_u_start[cid];
                        const CoreCoord pc = xn_phys_cores[g / xn_info.tiles_per_shard];
                        const std::uint32_t byte_off = (g % xn_info.tiles_per_shard) * fp32_tile;
                        w_args.emplace_back(pack_xy(pc));
                        w_args.emplace_back(byte_off);
                    }
                } else if (xn_info.up_mode == 1U) {
                    for (std::uint32_t s = 0; s < 4; ++s) {
                        for (std::uint32_t lu = 0; lu < 4; ++lu) {
                            const std::uint32_t g = s * detail::kGrUpMixOutTiles + up.core_out_u_start[cid] + lu;
                            const CoreCoord pc = xn_phys_cores[g / xn_info.tiles_per_shard];
                            const std::uint32_t byte_off = (g % xn_info.tiles_per_shard) * fp32_tile;
                            w_args.emplace_back(pack_xy(pc));
                            w_args.emplace_back(byte_off);
                        }
                    }
                }

                writer.emplace_runtime_args(c, std::move(w_args));
                compute.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{reduce_n});
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }
    };

    struct MultiCore64c {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t&) {
            auto* dev = args.xn.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            const bool has_wn = (attrs.write_mode != GrReadWriteMode::None);
            const bool has_wn_combine = (attrs.write_mode == GrReadWriteMode::WriteNormFfnCombine);
            const bool wn_res_l1 = has_wn && is_l1_width_sharded(*args.wn_residual);
            const bool wn_res_out_l1 = has_wn && is_l1_width_sharded(*args.wn_residual_out);
            const bool wn_y_l1 = has_wn && is_l1_width_sharded(*args.wn_y);
            const bool wn_sh_l1 = has_wn_combine && is_l1_width_sharded(*args.wn_shared_y);
            const bool wn_post_in_l1 = has_wn && is_l1_height_sharded(*args.wn_post_in);
            const ttnn::DataType wn_y_dt = has_wn ? args.wn_y->dtype() : ttnn::DataType::FLOAT32;
            const ttnn::DataType wn_sh_dt = has_wn_combine ? args.wn_shared_y->dtype() : ttnn::DataType::FLOAT32;

            const std::uint32_t down_nt = attrs.n_down / detail::kGrDownTile;
            const bool xn_l1 = is_l1_width_sharded(args.xn);
            const bool post_l1 = attrs.emit_inject && args.post_out.has_value() && is_l1_height_sharded(*args.post_out);
            const std::uint32_t out_bf16_mode =
                !attrs.emit_bf16 ? 0U : (is_l1_width_sharded(*args.x_bf16_out) ? 2U : 1U);
            const std::uint32_t out_fp32_mode =
                !attrs.emit_fp32 ? 0U : (is_l1_width_sharded(*args.x_fp32_out) ? 2U : 1U);
            const bool mirror_bf16 = attrs.mirror_dram && args.x_dram_mirror->dtype() == ttnn::DataType::BFLOAT16;
            const bool mirror_fp32 = attrs.mirror_dram && args.x_dram_mirror->dtype() == ttnn::DataType::FLOAT32;
            const bool pack_bf16 = attrs.emit_bf16 || mirror_bf16;
            const bool pack_fp32 = attrs.emit_fp32 || mirror_fp32;
            const bool has_live_rows = args.live_rows_table.has_value();
            const bool live_is_dram =
                has_live_rows && args.live_rows_table->memory_config().buffer_type() == BufferType::DRAM;

            const CoreRangeSet worker_crs(CoreRange({0, 0}, {7, 7}));
            const std::vector<CoreCoord> cores_64 = corerange_to_cores(worker_crs, std::nullopt, true);
            const std::vector<CoreCoord> d16_cores = select_cores(info, DenseStreamPlacement::Direct16c, 2);

            constexpr std::uint32_t cb_in0 = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_w_down = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_down_part = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_down_in = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_down_recv = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_down_out = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_act = tt::CBIndex::c_6;
            constexpr std::uint32_t cb_w_up = tt::CBIndex::c_7;
            constexpr std::uint32_t cb_xn = tt::CBIndex::c_8;
            constexpr std::uint32_t cb_up_part = tt::CBIndex::c_9;
            constexpr std::uint32_t cb_up_recv = tt::CBIndex::c_10;
            constexpr std::uint32_t cb_live = tt::CBIndex::c_11;
            constexpr std::uint32_t cb_out_bf16 = tt::CBIndex::c_16;
            constexpr std::uint32_t cb_out_fp32 = tt::CBIndex::c_17;
            constexpr std::uint32_t cb_wn_res = tt::CBIndex::c_18;
            constexpr std::uint32_t cb_wn_y = tt::CBIndex::c_19;
            constexpr std::uint32_t cb_wn_shared = tt::CBIndex::c_20;
            constexpr std::uint32_t cb_wn_post = tt::CBIndex::c_21;
            constexpr std::uint32_t cb_wn_post_raw = tt::CBIndex::c_22;
            constexpr std::uint32_t cb_wn_rprime = tt::CBIndex::c_23;
            constexpr std::uint32_t cb_wn_w = tt::CBIndex::c_24;
            constexpr std::uint32_t cb_wn_part = tt::CBIndex::c_25;
            constexpr std::uint32_t cb_wn_recv = tt::CBIndex::c_26;
            constexpr std::uint32_t cb_wn_s = tt::CBIndex::c_27;
            constexpr std::uint32_t cb_wn_scale = tt::CBIndex::c_28;

            constexpr std::uint32_t sem_local_recv = 0;
            constexpr std::uint32_t sem_down_recv = 1;
            constexpr std::uint32_t sem_up_recv = 2;
            constexpr std::uint32_t sem_wn_part = 3;
            constexpr std::uint32_t sem_wn_scale = 4;
            constexpr std::uint32_t sem_one = 5;
            constexpr std::uint32_t sem_act_base = 6;  // 8 semaphores: 6..13 for act[0..7]

            constexpr std::uint32_t fp32_tile = 4096U;
            constexpr std::uint32_t bf16_tile = 2048U;
            const tt::DataFormat w_down_fmt = to_data_format(args.w_down_inject.dtype());
            const std::uint32_t w_down_tile = detail::dense_stream_tile_bytes(args.w_down_inject.dtype());
            const tt::DataFormat w_up_fmt = to_data_format(args.w_up.dtype());
            const std::uint32_t w_up_tile = detail::dense_stream_tile_bytes(args.w_up.dtype());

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

            if (xn_l1) {
                desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_in0, args.xn));
            } else {
                add_cb(cb_in0, 4U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            }
            add_cb(cb_w_down, 32U * w_down_tile, w_down_fmt, w_down_tile);
            add_cb(cb_down_part, down_nt * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_down_in, 16U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_down_recv, 16U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_down_out, fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_act, 8U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_w_up, 32U * w_up_tile, w_up_fmt, w_up_tile);
            add_cb(cb_xn, 4U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_up_part, 4U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_up_recv, 4U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            if (has_live_rows) {
                add_cb(cb_live, 64U, tt::DataFormat::RawUInt32, 64U);
            }
            if (pack_bf16) {
                add_cb(cb_out_bf16, bf16_tile, tt::DataFormat::Float16_b, bf16_tile);
            }
            if (pack_fp32) {
                add_cb(cb_out_fp32, fp32_tile, tt::DataFormat::Float32, fp32_tile);
            }

            const std::uint32_t wn_y_tile = detail::dense_stream_tile_bytes(wn_y_dt);
            const std::uint32_t wn_sh_tile = detail::dense_stream_tile_bytes(wn_sh_dt);
            if (has_wn) {
                if (wn_res_l1) {
                    desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_wn_res, *args.wn_residual));
                } else {
                    add_cb(cb_wn_res, 4U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
                }
                add_cb(cb_wn_y, 4U * wn_y_tile, to_data_format(wn_y_dt), wn_y_tile);
                if (has_wn_combine) {
                    add_cb(cb_wn_shared, 4U * wn_sh_tile, to_data_format(wn_sh_dt), wn_sh_tile);
                }
                add_cb(cb_wn_post, fp32_tile, tt::DataFormat::Float32, fp32_tile);
                add_cb(cb_wn_post_raw, fp32_tile, tt::DataFormat::Float32, fp32_tile);
                if (wn_res_out_l1) {
                    desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_wn_rprime, *args.wn_residual_out));
                } else {
                    add_cb(cb_wn_rprime, 4U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
                }
                add_cb(cb_wn_w, 4U * bf16_tile, tt::DataFormat::Float16_b, bf16_tile);
                add_cb(cb_wn_part, fp32_tile, tt::DataFormat::Float32, fp32_tile);
                add_cb(cb_wn_recv, 16U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
                add_cb(cb_wn_s, fp32_tile, tt::DataFormat::Float32, fp32_tile);
                add_cb(cb_wn_scale, fp32_tile, tt::DataFormat::Float32, fp32_tile);
            }

            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_local_recv, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_down_recv, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_up_recv, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_wn_part, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_wn_scale, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_one, .core_ranges = worker_crs, .initial_value = 1});
            for (std::uint32_t r = 0; r < 8U; ++r) {
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = sem_act_base + r, .core_ranges = worker_crs, .initial_value = 0});
            }

            KernelDescriptor reader;
            reader.kernel_source = gr_read_kernels::reader_64c;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {
                cb_w_down,
                down_nt,
                32U,  // DOWN_KT_PER_BANK
                16U,  // DOWN_KT_PER_WORKER (16 K-tiles on 16 worker cores -> exact Direct16c GrDown order)
                w_down_tile,
                cb_w_up,
                8U,  // UP_KT
                4U,  // UP_NT_PER_CORE
                w_up_tile,
            };
            reader.config = ReaderConfigDescriptor{};

            const std::uint32_t live_page_bytes =
                has_live_rows ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size()) : 4U;

            KernelDescriptor writer;
            writer.kernel_source = gr_read_kernels::writer_64c;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_in0,
                cb_down_part,
                cb_down_in,
                cb_down_recv,
                cb_down_out,
                cb_act,
                cb_xn,
                cb_up_part,
                cb_up_recv,
                cb_live,
                cb_out_bf16,
                cb_out_fp32,
                down_nt,
                xn_l1 ? 1U : 0U,
                attrs.emit_inject ? 1U : 0U,
                post_l1 ? 1U : 0U,
                out_bf16_mode,
                out_fp32_mode,
                mirror_bf16 ? 1U : 0U,
                mirror_fp32 ? 1U : 0U,
                has_live_rows ? 1U : 0U,
                live_is_dram ? 1U : 0U,
                live_page_bytes,
                sem_local_recv,
                sem_down_recv,
                sem_up_recv,
                static_cast<std::uint32_t>(attrs.write_mode),
                cb_wn_res,
                cb_wn_y,
                cb_wn_shared,
                cb_wn_post,
                cb_wn_post_raw,
                cb_wn_rprime,
                cb_wn_w,
                cb_wn_part,
                cb_wn_recv,
                cb_wn_s,
                cb_wn_scale,
                wn_res_l1 ? 1U : 0U,
                wn_res_out_l1 ? 1U : 0U,
                wn_y_l1 ? 1U : 0U,
                wn_y_tile,
                wn_sh_l1 ? 1U : 0U,
                wn_sh_tile,
                wn_post_in_l1 ? 1U : 0U,
                sem_wn_part,
                sem_wn_scale,
                sem_one,
                sem_act_base,
            };

            const Buffer* xn_buf = args.xn.buffer();
            const Buffer* post_buf =
                (attrs.emit_inject && !post_l1 && args.post_out.has_value()) ? args.post_out->buffer() : xn_buf;
            const Buffer* bf16_buf = args.x_bf16_out.has_value() ? args.x_bf16_out->buffer() : xn_buf;
            const Buffer* fp32_buf = args.x_fp32_out.has_value() ? args.x_fp32_out->buffer() : xn_buf;
            const Buffer* mirror_buf = args.x_dram_mirror.has_value() ? args.x_dram_mirror->buffer() : xn_buf;
            const Buffer* live_buf = has_live_rows ? args.live_rows_table->buffer() : xn_buf;
            const Buffer* wn_res_buf = (has_wn && !wn_res_l1) ? args.wn_residual->buffer() : xn_buf;
            const Buffer* wn_y_buf = (has_wn && !wn_y_l1) ? args.wn_y->buffer() : xn_buf;
            const Buffer* wn_sh_buf = (has_wn_combine && !wn_sh_l1) ? args.wn_shared_y->buffer() : xn_buf;
            const Buffer* wn_pin_buf = (has_wn && !wn_post_in_l1) ? args.wn_post_in->buffer() : xn_buf;
            const Buffer* wn_nw_buf = has_wn ? args.wn_norm_w->buffer() : xn_buf;
            const Buffer* wn_rout_buf = (has_wn && !wn_res_out_l1) ? args.wn_residual_out->buffer() : xn_buf;

            TensorAccessorArgs(*xn_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*post_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*bf16_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*fp32_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*mirror_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*live_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*wn_res_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*wn_y_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*wn_sh_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*wn_pin_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*wn_nw_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*wn_rout_buf).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            // Common runtime args: [0..63]=phys_64c, [64..79]=d16_phys, [80..83]=post_phys,
            // [84..85]=mcast_all (NOC_1: max->min), [86..89]=mcast_stream_start, [90..93]=mcast_stream_end.
            writer.common_runtime_args.reserve(94U);
            for (const CoreCoord& c : cores_64) {
                writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(c)));
            }
            for (const CoreCoord& c : d16_cores) {
                writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(c)));
            }
            for (std::uint32_t p = 0; p < 4U; ++p) {
                writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(CoreCoord{0, p})));
            }
            writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(CoreCoord{7, 7})));
            writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(CoreCoord{0, 0})));
            for (std::uint32_t s = 0; s < 4U; ++s) {
                writer.common_runtime_args.push_back(
                    pack_xy(dev->worker_core_from_logical_core(CoreCoord{7, 2U * s + 1U})));
            }
            for (std::uint32_t s = 0; s < 4U; ++s) {
                writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(CoreCoord{0, 2U * s})));
            }

            constexpr float kInvG = 1.0f / static_cast<float>(detail::kGrUpMixOutCols);
            const bool wn_y_bf16 = has_wn && (wn_y_dt == ttnn::DataType::BFLOAT16);
            const bool wn_sh_bf16 = has_wn_combine && (wn_sh_dt == ttnn::DataType::BFLOAT16);

            KernelDescriptor compute;
            compute.kernel_source = gr_read_kernels::compute_64c;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_in0,
                cb_w_down,
                cb_down_part,
                cb_down_in,
                cb_down_recv,
                cb_down_out,
                cb_act,
                cb_w_up,
                cb_xn,
                cb_up_part,
                cb_up_recv,
                cb_out_bf16,
                cb_out_fp32,
                cb_live,
                down_nt,
                pack_bf16 ? 1U : 0U,
                pack_fp32 ? 1U : 0U,
                has_live_rows ? 1U : 0U,
                static_cast<std::uint32_t>(attrs.write_mode),
                cb_wn_res,
                cb_wn_y,
                cb_wn_shared,
                cb_wn_post,
                cb_wn_rprime,
                cb_wn_w,
                cb_wn_part,
                cb_wn_recv,
                cb_wn_s,
                cb_wn_scale,
                attrs.zero_centred ? 1U : 0U,
                attrs.eps_bits,
                std::bit_cast<std::uint32_t>(kInvG),
                wn_y_bf16 ? 1U : 0U,
                wn_sh_bf16 ? 1U : 0U,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = attrs.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_down_recv] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_xn] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_up_recv] = UnpackToDestMode::UnpackToDestFp32;
            if (has_wn) {
                cc.unpack_to_dest_mode[cb_wn_res] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_wn_y] = UnpackToDestMode::UnpackToDestFp32;
                if (has_wn_combine) {
                    cc.unpack_to_dest_mode[cb_wn_shared] = UnpackToDestMode::UnpackToDestFp32;
                }
                cc.unpack_to_dest_mode[cb_wn_post] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_wn_rprime] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_wn_w] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_wn_recv] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_wn_scale] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = cc;

            for (std::uint32_t cid = 0; cid < 64U; ++cid) {
                const CoreCoord c = cores_64[cid];
                const std::uint32_t bank = cid / 8U;
                const std::uint32_t idx_in_bank = cid % 8U;
                const std::uint32_t local_id = cid >> 2;
                const std::uint32_t is_down_worker = ((cid & 3U) == 0U) ? 1U : 0U;
                const std::uint32_t down_k_start = (local_id % 2U) * 16U;
                reader.emplace_runtime_args(
                    c,
                    {args.w_down_inject.buffer(),
                     args.w_up.buffer(),
                     bank,
                     down_k_start,
                     idx_in_bank * 4U,
                     is_down_worker});

                std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                w_args.emplace_back(args.xn.buffer());
                w_args.emplace_back(args.post_out.has_value() ? args.post_out->buffer() : args.xn.buffer());
                w_args.emplace_back(args.x_bf16_out.has_value() ? args.x_bf16_out->buffer() : args.xn.buffer());
                w_args.emplace_back(args.x_fp32_out.has_value() ? args.x_fp32_out->buffer() : args.xn.buffer());
                w_args.emplace_back(args.x_dram_mirror.has_value() ? args.x_dram_mirror->buffer() : args.xn.buffer());
                w_args.emplace_back(has_live_rows ? args.live_rows_table->buffer() : args.xn.buffer());
                w_args.emplace_back(cid);
                if (has_wn) {
                    w_args.emplace_back(args.wn_residual->buffer());
                    w_args.emplace_back(args.wn_y->buffer());
                    w_args.emplace_back(has_wn_combine ? args.wn_shared_y->buffer() : args.xn.buffer());
                    w_args.emplace_back(args.wn_post_in->buffer());
                    w_args.emplace_back(args.wn_norm_w->buffer());
                    w_args.emplace_back(args.wn_residual_out->buffer());
                }
                writer.emplace_runtime_args(c, std::move(w_args));
                compute.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{cid});
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }
    };

    using program_factory_t = std::variant<MultiCore, MultiCore64c>;

    static program_factory_t select_program_factory(const operation_attributes_t& attrs, const tensor_args_t&) {
        if (attrs.grid == GrReadGrid::Grid64c) {
            return MultiCore64c{};
        }
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        auto* dev = args.xn.device();
        if (dev == nullptr || args.w_down_inject.device() != dev || args.w_up.device() != dev) {
            throw std::invalid_argument("gr_read: xn, w_down_inject, and w_up must be on the same device");
        }
        if (args.xn.layout() != Layout::TILE || args.w_down_inject.layout() != Layout::TILE ||
            args.w_up.layout() != Layout::TILE) {
            throw std::invalid_argument("gr_read: xn, w_down_inject, and w_up must have TILE layout");
        }
        if (args.xn.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("gr_read: xn must be FLOAT32");
        }
        if (attrs.emit_inject != args.post_out.has_value()) {
            throw std::invalid_argument("gr_read: post_out presence must match cfg.emit_inject");
        }
        if (attrs.emit_bf16 != args.x_bf16_out.has_value()) {
            throw std::invalid_argument("gr_read: x_bf16_out presence must match cfg.emit_bf16");
        }
        if (attrs.emit_fp32 != args.x_fp32_out.has_value()) {
            throw std::invalid_argument("gr_read: x_fp32_out presence must match cfg.emit_fp32");
        }
        if (attrs.mirror_dram != args.x_dram_mirror.has_value()) {
            throw std::invalid_argument("gr_read: x_dram_mirror presence must match cfg.mirror_dram");
        }

        const auto& xn_shape = args.xn.logical_shape();
        validate_unit_batch_dims(xn_shape, "xn");
        if (xn_shape[-2] != detail::kGrDownTile || xn_shape[-1] != detail::kGrDownK) {
            throw std::invalid_argument("gr_read: xn shape must be [..., 32, 8192]");
        }

        const bool has_wn = (attrs.write_mode != GrReadWriteMode::None);
        const bool has_wn_combine = (attrs.write_mode == GrReadWriteMode::WriteNormFfnCombine);
        if (has_wn) {
            if (!args.wn_residual.has_value() || !args.wn_y.has_value() || !args.wn_post_in.has_value() ||
                !args.wn_norm_w.has_value() || !args.wn_residual_out.has_value()) {
                throw std::invalid_argument(
                    "gr_read: write_args (residual, y, post_in, norm_w, residual_out) required when write_mode != "
                    "None");
            }
            if (has_wn_combine != args.wn_shared_y.has_value()) {
                throw std::invalid_argument("gr_read: shared_y presence must match WriteNormFfnCombine");
            }
        } else if (
            args.wn_residual.has_value() || args.wn_y.has_value() || args.wn_shared_y.has_value() ||
            args.wn_post_in.has_value() || args.wn_norm_w.has_value() || args.wn_residual_out.has_value()) {
            throw std::invalid_argument("gr_read: write_args must be nullopt when write_mode == None");
        }

        const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
        const bool wn_res_l1 = has_wn && is_l1_width_sharded(*args.wn_residual);
        const bool wn_res_out_l1 = has_wn && is_l1_width_sharded(*args.wn_residual_out);
        const ttnn::DataType wn_y_dt = has_wn ? args.wn_y->dtype() : ttnn::DataType::FLOAT32;
        const ttnn::DataType wn_sh_dt = has_wn_combine ? args.wn_shared_y->dtype() : ttnn::DataType::FLOAT32;
        const GrReadConfig cfg{
            .emit_inject = attrs.emit_inject,
            .emit_bf16 = attrs.emit_bf16,
            .emit_fp32 = attrs.emit_fp32,
            .mirror_dram = attrs.mirror_dram,
            .fidelity = attrs.fidelity,
            .down_weight_format = attrs.down_weight_format,
            .up_weight_format = attrs.up_weight_format,
            .write_mode = attrs.write_mode,
            .eps = std::bit_cast<float>(attrs.eps_bits),
            .zero_centred = attrs.zero_centred,
            .grid = attrs.grid,
        };
        const std::optional<ttnn::DataType> mirror_dt =
            args.x_dram_mirror.has_value() ? std::optional<ttnn::DataType>(args.x_dram_mirror->dtype()) : std::nullopt;
        const detail::GrReadPlan plan = detail::plan_gr_read(
            detail::kGrDownK,
            attrs.n_down,
            info,
            cfg,
            args.w_down_inject.dtype(),
            args.w_up.dtype(),
            mirror_dt,
            args.up_scale_shape(),
            wn_res_l1,
            wn_res_out_l1,
            wn_y_dt,
            wn_sh_dt);

        const bool is_64c = (attrs.grid == GrReadGrid::Grid64c);
        if (has_wn && !is_64c) {
            throw std::invalid_argument("gr_read: write_mode != None requires GrReadGrid::Grid64c");
        }
        if (is_64c) {
            const MemoryConfig sh64_mc = gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded64c);
            if (!is_dram_interleaved(args.xn) && args.xn.memory_config() != sh64_mc) {
                throw std::invalid_argument("gr_read: Grid64c xn must be DRAM INTERLEAVED or Sharded64c L1");
            }
            if (has_wn && args.xn.memory_config() != sh64_mc) {
                throw std::invalid_argument("gr_read: Grid64c xn must be Sharded64c L1 when write_mode != None");
            }
        } else {
            (void)inspect_xn(args.xn, plan.down);
        }

        if (has_wn) {
            const MemoryConfig res_sh_mc = gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded64c);
            auto check_res_tensor = [&](const Tensor& t, const char* name) {
                if (t.device() != dev || t.layout() != Layout::TILE || t.dtype() != ttnn::DataType::FLOAT32) {
                    throw std::invalid_argument(std::string("gr_read: ") + name + " must be FLOAT32 TILE on device");
                }
                const auto& s = t.logical_shape();
                validate_unit_batch_dims(s, name);
                if (s[-2] != detail::kGrDownTile || s[-1] != detail::kGrDownK) {
                    throw std::invalid_argument(std::string("gr_read: ") + name + " shape must be [..., 32, 8192]");
                }
                if (!is_dram_interleaved(t) && t.memory_config() != res_sh_mc) {
                    throw std::invalid_argument(
                        std::string("gr_read: ") + name + " must be DRAM INTERLEAVED or matching L1 shard layout");
                }
                if (t.buffer() == args.xn.buffer()) {
                    throw std::invalid_argument(std::string("gr_read: ") + name + " must not alias xn");
                }
            };
            check_res_tensor(*args.wn_residual, "write_args.residual");
            check_res_tensor(*args.wn_residual_out, "write_args.residual_out");
            if ((wn_res_l1 || wn_res_out_l1) && args.wn_residual->buffer() == args.wn_residual_out->buffer()) {
                throw std::invalid_argument(
                    "gr_read: L1-sharded write_args.residual_out must not alias write_args.residual");
            }

            auto check_y_tensor = [&](const Tensor& t, const char* name) {
                if (t.device() != dev || t.layout() != Layout::TILE ||
                    (t.dtype() != ttnn::DataType::FLOAT32 && t.dtype() != ttnn::DataType::BFLOAT16)) {
                    throw std::invalid_argument(
                        std::string("gr_read: ") + name + " must be FLOAT32 or BFLOAT16 TILE on device");
                }
                const auto& s = t.logical_shape();
                validate_unit_batch_dims(s, name);
                if (s[-2] != detail::kGrUpMixTile || s[-1] != detail::kGrUpMixOutCols) {
                    throw std::invalid_argument(std::string("gr_read: ") + name + " shape must be [..., 32, 2048]");
                }
                if (!is_dram_interleaved(t) &&
                    t.memory_config() != gr_up_mix_output_l1_memory_config(info, t.dtype())) {
                    throw std::invalid_argument(
                        std::string("gr_read: ") + name +
                        " must be DRAM INTERLEAVED or match gr_up_mix_output_l1_memory_config");
                }
            };
            check_y_tensor(*args.wn_y, "write_args.y");
            if (has_wn_combine) {
                check_y_tensor(*args.wn_shared_y, "write_args.shared_y");
            }

            const Tensor& pin = *args.wn_post_in;
            if (pin.device() != dev || pin.layout() != Layout::TILE || pin.dtype() != ttnn::DataType::FLOAT32) {
                throw std::invalid_argument("gr_read: write_args.post_in must be FLOAT32 TILE on device");
            }
            const auto& ps = pin.logical_shape();
            validate_unit_batch_dims(ps, "write_args.post_in");
            if (is_dram_interleaved(pin)) {
                if (ps[-2] != detail::kGrDownTile || ps[-1] != detail::kGrDownTile) {
                    throw std::invalid_argument("gr_read: DRAM write_args.post_in shape must be [..., 32, 32]");
                }
            } else if (pin.memory_config() == gr_down_post_l1_memory_config(info)) {
                if (ps[-2] != detail::kGrDownPostReplicas * detail::kGrDownTile || ps[-1] != detail::kGrDownTile) {
                    throw std::invalid_argument("gr_read: L1 write_args.post_in shape must be [..., 128, 32]");
                }
            } else {
                throw std::invalid_argument(
                    "gr_read: write_args.post_in must be DRAM INTERLEAVED or match gr_down_post_l1_memory_config");
            }

            const Tensor& nw = *args.wn_norm_w;
            if (nw.device() != dev || nw.layout() != Layout::TILE || nw.dtype() != ttnn::DataType::BFLOAT16 ||
                !is_dram_interleaved(nw)) {
                throw std::invalid_argument("gr_read: write_args.norm_w must be DRAM INTERLEAVED BFLOAT16 TILE");
            }
            const auto& ns = nw.logical_shape();
            validate_unit_batch_dims(ns, "write_args.norm_w");
            if ((ns[-2] != 1U && ns[-2] != detail::kGrDownTile) || ns[-1] != detail::kGrDownK) {
                throw std::invalid_argument("gr_read: write_args.norm_w shape must be [..., 1|32, 8192]");
            }
        }

        // Validate w_down_inject and optional Q8 down_scales.
        const auto& wd_shape = args.w_down_inject.logical_shape();
        validate_unit_batch_dims(wd_shape, "w_down_inject");
        if (wd_shape[-2] != plan.down.n || wd_shape[-1] != plan.down.k) {
            throw std::invalid_argument("gr_read: w_down_inject shape must be [..., N, 8192]");
        }
        detail::validate_gr_down_scales(
            plan.down, args.down_scales ? &args.down_scales->tensor_spec() : nullptr, dev->dram_grid_size());
        if (args.down_scales) {
            const auto& sc = *args.down_scales;
            const auto& code = args.w_down_inject;
            auto aliases = [&](const std::optional<Tensor>& t) { return t && t->buffer() == sc.buffer(); };
            if (!sc.is_allocated() || sc.device() != dev || !code.is_allocated() ||
                wd_shape != ttnn::Shape({1, 1, plan.down.n, plan.down.k}) || code.padded_shape() != wd_shape ||
                sc.buffer() == args.xn.buffer() || sc.buffer() == code.buffer() || sc.buffer() == args.w_up.buffer() ||
                aliases(args.post_out) || aliases(args.x_bf16_out) || aliases(args.x_fp32_out) ||
                aliases(args.x_dram_mirror) || aliases(args.live_rows_table) || aliases(args.up_scales)) {
                throw std::invalid_argument("gr_read: invalid Q8 down code/scale pair");
            }
            const auto tile = code.tensor_spec().tile();
            if (tile.get_tile_shape() != std::array{kQ8CodeTile, kQ8CodeTile} ||
                tile.get_face_shape() != std::array{16U, 16U} || tile.get_transpose_within_face() ||
                tile.get_transpose_of_faces() || code.buffer()->page_size() != kQ8CodeTileBytes) {
                throw std::invalid_argument(
                    "gr_read: Q8 down code requires untransposed 32x32 tiles with 16x16 faces and 1088-byte pages");
            }
        }
        const MemoryConfig expected_wd_mc =
            gr_down_weight_memory_config(plan.down.k, plan.down.n, args.w_down_inject.dtype(), *dev);
        if (args.w_down_inject.memory_config() != expected_wd_mc) {
            throw std::invalid_argument(
                "gr_read: w_down_inject memory config does not match gr_down_weight_memory_config");
        }

        // Validate w_up and optional Q8 up_scales.
        DenseStreamConfig ds_cfg;
        ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
        ds_cfg.placement = DenseStreamPlacement::Direct16c;
        ds_cfg.fidelity = attrs.fidelity;
        ds_cfg.weight_format = attrs.up_weight_format;
        const DenseStreamPlan ds_plan = plan_dense_stream(
            detail::kGrUpMixK,
            detail::kGrUpMixN,
            info,
            ds_cfg,
            ttnn::DataType::FLOAT32,
            args.w_up.dtype(),
            ttnn::DataType::FLOAT32);
        if (args.w_up.memory_config() != weight_memory_config(ds_plan, *dev)) {
            throw std::invalid_argument("gr_read: w_up memory config must match BankLocalNMajor weight_memory_config");
        }
        const auto& wu_shape = args.w_up.logical_shape();
        validate_unit_batch_dims(wu_shape, "w_up");
        if (args.up_scales.has_value() != (plan.up.weight_format == WeightFormat::Q8Code)) {
            throw std::invalid_argument("gr_read: up_scales presence must match Q8Code up_weight_format");
        }
        if (args.up_scales) {
            const auto& sc = *args.up_scales;
            const Tile code_tile = args.w_up.tensor_spec().tile();
            if (code_tile.get_transpose_within_face() || code_tile.get_transpose_of_faces()) {
                throw std::invalid_argument("gr_read: Q8 up code tiles must be untransposed");
            }
            Q8CodeMatmulPlan pair;
            pair.geometry = q8_code_geometry(detail::kGrUpMixK, detail::kGrUpMixN, info.banks);
            auto aliases = [&](const std::optional<Tensor>& t) { return t && t->buffer() == sc.buffer(); };
            if (!sc.is_allocated() || sc.device() != dev || sc.layout() != Layout::ROW_MAJOR ||
                sc.dtype() != ttnn::DataType::UINT16 || sc.padded_shape() != sc.logical_shape() ||
                sc.memory_config() != q8_code_scale_memory_config(pair, *dev) ||
                sc.buffer()->aligned_page_size() != pair.geometry.kt * kQ8ScaleStripBytes ||
                sc.buffer()->size() != pair.geometry.padded_scale_bytes || !args.w_up.is_allocated() ||
                wu_shape != ttnn::Shape({1, 1, 1024, 2048}) || args.w_up.padded_shape() != wu_shape ||
                args.w_up.buffer()->aligned_page_size() != kQ8CodeTileBytes ||
                args.w_up.buffer()->size() != pair.geometry.padded_code_bytes || sc.buffer() == args.w_up.buffer() ||
                sc.buffer() == args.w_down_inject.buffer() || sc.buffer() == args.xn.buffer() ||
                aliases(args.post_out) || aliases(args.live_rows_table) || aliases(args.x_bf16_out) ||
                aliases(args.x_fp32_out) || aliases(args.x_dram_mirror) || aliases(args.down_scales)) {
                throw std::invalid_argument("gr_read: invalid Q8 up code/scale pair");
            }
        }
        if (wu_shape[-2] != ds_plan.nt_per_bank * detail::kGrUpMixTile || wu_shape[-1] != ds_plan.banks * ds_plan.k) {
            throw std::invalid_argument("gr_read: w_up shape must be [..., 1024, 2048]");
        }

        // Validate outputs & aliasing.
        auto check_no_alias_inputs = [&](const Tensor& out, const char* name) {
            if (out.buffer() == args.xn.buffer() || out.buffer() == args.w_down_inject.buffer() ||
                out.buffer() == args.w_up.buffer()) {
                throw std::invalid_argument(std::string("gr_read: ") + name + " must not alias inputs");
            }
        };

        if (args.post_out.has_value()) {
            const Tensor& post = *args.post_out;
            if (post.device() != dev || post.layout() != Layout::TILE || post.dtype() != ttnn::DataType::FLOAT32) {
                throw std::invalid_argument("gr_read: post_out must be FLOAT32 TILE on the same device");
            }
            check_no_alias_inputs(post, "post_out");
            const auto& ps = post.logical_shape();
            validate_unit_batch_dims(ps, "post_out");
            if (is_dram_interleaved(post)) {
                if (ps[-2] != detail::kGrDownTile || ps[-1] != detail::kGrDownTile) {
                    throw std::invalid_argument("gr_read: DRAM post_out shape must be [..., 32, 32]");
                }
            } else if (post.memory_config() == gr_down_post_l1_memory_config(info)) {
                if (ps[-2] != detail::kGrDownPostReplicas * detail::kGrDownTile || ps[-1] != detail::kGrDownTile) {
                    throw std::invalid_argument("gr_read: L1-replicated post_out shape must be [..., 128, 32]");
                }
            } else {
                throw std::invalid_argument(
                    "gr_read: post_out must be DRAM INTERLEAVED or match gr_down_post_l1_memory_config(dev)");
            }
        }

        auto check_x_out = [&](const Tensor& t, ttnn::DataType expected_dt, const char* name) {
            if (t.device() != dev || t.layout() != Layout::TILE || t.dtype() != expected_dt) {
                throw std::invalid_argument(std::string("gr_read: ") + name + " has invalid device, layout, or dtype");
            }
            check_no_alias_inputs(t, name);
            const auto& s = t.logical_shape();
            validate_unit_batch_dims(s, name);
            if (s[-2] != detail::kGrUpMixTile || s[-1] != detail::kGrUpMixOutCols) {
                throw std::invalid_argument(std::string("gr_read: ") + name + " shape must be [..., 32, 2048]");
            }
            if (!is_dram_interleaved(t) && t.memory_config() != gr_up_mix_output_l1_memory_config(info, expected_dt)) {
                throw std::invalid_argument(
                    std::string("gr_read: ") + name +
                    " must be DRAM INTERLEAVED or match gr_up_mix_output_l1_memory_config");
            }
        };

        if (args.x_bf16_out.has_value()) {
            check_x_out(*args.x_bf16_out, ttnn::DataType::BFLOAT16, "x_bf16_out");
        }
        if (args.x_fp32_out.has_value()) {
            check_x_out(*args.x_fp32_out, ttnn::DataType::FLOAT32, "x_fp32_out");
        }
        if (args.x_dram_mirror.has_value()) {
            const Tensor& m = *args.x_dram_mirror;
            if (m.device() != dev || m.layout() != Layout::TILE || !is_dram_interleaved(m) ||
                (m.dtype() != ttnn::DataType::BFLOAT16 && m.dtype() != ttnn::DataType::FLOAT32)) {
                throw std::invalid_argument(
                    "gr_read: x_dram_mirror must be DRAM INTERLEAVED TILE (BFLOAT16 or FLOAT32) on the same device");
            }
            check_no_alias_inputs(m, "x_dram_mirror");
            const auto& ms = m.logical_shape();
            validate_unit_batch_dims(ms, "x_dram_mirror");
            if (ms[-2] != detail::kGrUpMixTile || ms[-1] != detail::kGrUpMixOutCols) {
                throw std::invalid_argument("gr_read: x_dram_mirror shape must be [..., 32, 2048]");
            }
        }

        if (args.live_rows_table.has_value()) {
            const Tensor& lr = *args.live_rows_table;
            if (lr.device() != dev || lr.layout() != Layout::ROW_MAJOR || lr.dtype() != ttnn::DataType::UINT32 ||
                !is_interleaved(lr) || lr.logical_volume() != 1U) {
                throw std::invalid_argument(
                    "gr_read: live_rows_table must be interleaved UINT32 ROW_MAJOR of volume 1 on the same device");
            }
        }
    }

    static void validate_on_program_cache_hit(const operation_attributes_t& attrs, const tensor_args_t& args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        if (args.x_bf16_out.has_value()) {
            return args.x_bf16_out->tensor_spec();
        }
        return args.x_fp32_out->tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        if (args.x_bf16_out.has_value()) {
            return *args.x_bf16_out;
        }
        return *args.x_fp32_out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const auto opt_dt = [](const std::optional<Tensor>& t) -> std::uint32_t {
            return t.has_value() ? static_cast<std::uint32_t>(t->dtype()) + 1U : 0U;
        };
        const auto opt_mc = [](const std::optional<Tensor>& t) -> std::optional<MemoryConfig> {
            return t.has_value() ? std::optional<MemoryConfig>(t->memory_config()) : std::nullopt;
        };
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.emit_inject,
            attrs.emit_bf16,
            attrs.emit_fp32,
            attrs.mirror_dram,
            attrs.fidelity,
            attrs.down_weight_format,
            attrs.up_weight_format,
            attrs.n_down,
            args.xn.dtype(),
            args.xn.memory_config(),
            args.w_down_inject.tensor_spec(),
            args.w_up.tensor_spec(),
            args.down_scales ? std::optional(args.down_scales->tensor_spec()) : std::nullopt,
            args.up_scales ? std::optional(args.up_scales->tensor_spec()) : std::nullopt,
            opt_dt(args.post_out),
            opt_mc(args.post_out),
            opt_dt(args.x_bf16_out),
            opt_mc(args.x_bf16_out),
            opt_dt(args.x_fp32_out),
            opt_mc(args.x_fp32_out),
            opt_dt(args.x_dram_mirror),
            opt_mc(args.x_dram_mirror),
            args.live_rows_table.has_value(),
            opt_mc(args.live_rows_table),
            attrs.write_mode,
            attrs.eps_bits,
            attrs.zero_centred,
            attrs.grid,
            opt_mc(args.wn_residual),
            opt_dt(args.wn_y),
            opt_mc(args.wn_y),
            opt_dt(args.wn_shared_y),
            opt_mc(args.wn_shared_y),
            opt_mc(args.wn_post_in),
            opt_mc(args.wn_residual_out));
    }
};

}  // namespace

void gr_read(
    const ttnn::Tensor& xn,
    const ttnn::Tensor& w_down_inject,
    const ttnn::Tensor& w_up,
    std::optional<ttnn::Tensor> post_out,
    std::optional<ttnn::Tensor> x_bf16_out,
    std::optional<ttnn::Tensor> x_fp32_out,
    std::optional<ttnn::Tensor> x_dram_mirror,
    const GrReadConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table,
    std::optional<ttnn::Tensor> down_scales,
    std::optional<ttnn::Tensor> up_scales,
    std::optional<GrReadWriteArgs> write_args) {
    const auto& wd_shape = w_down_inject.logical_shape();
    const std::uint32_t n_down = wd_shape.rank() >= 2 ? wd_shape[-2] : 0U;
    std::optional<Tensor> wn_residual;
    std::optional<Tensor> wn_y;
    std::optional<Tensor> wn_shared_y;
    std::optional<Tensor> wn_post_in;
    std::optional<Tensor> wn_norm_w;
    std::optional<Tensor> wn_residual_out;
    if (write_args.has_value()) {
        wn_residual = std::move(write_args->residual);
        wn_y = std::move(write_args->y);
        wn_shared_y = std::move(write_args->shared_y);
        wn_post_in = std::move(write_args->post_in);
        wn_norm_w = std::move(write_args->norm_w);
        wn_residual_out = std::move(write_args->residual_out);
    }
    (void)ttnn::device_operation::launch<GrReadDeviceOperation>(
        GrReadDeviceOperation::operation_attributes_t{
            .emit_inject = cfg.emit_inject,
            .emit_bf16 = cfg.emit_bf16,
            .emit_fp32 = cfg.emit_fp32,
            .mirror_dram = cfg.mirror_dram,
            .fidelity = cfg.fidelity,
            .down_weight_format = cfg.down_weight_format,
            .up_weight_format = cfg.up_weight_format,
            .n_down = n_down,
            .write_mode = cfg.write_mode,
            .eps_bits = std::bit_cast<std::uint32_t>(cfg.eps),
            .zero_centred = cfg.zero_centred,
            .grid = cfg.grid,
        },
        GrReadDeviceOperation::tensor_args_t{
            .xn = xn,
            .w_down_inject = w_down_inject,
            .w_up = w_up,
            .post_out = std::move(post_out),
            .x_bf16_out = std::move(x_bf16_out),
            .x_fp32_out = std::move(x_fp32_out),
            .x_dram_mirror = std::move(x_dram_mirror),
            .live_rows_table = std::move(live_rows_table),
            .down_scales = std::move(down_scales),
            .up_scales = std::move(up_scales),
            .wn_residual = std::move(wn_residual),
            .wn_y = std::move(wn_y),
            .wn_shared_y = std::move(wn_shared_y),
            .wn_post_in = std::move(wn_post_in),
            .wn_norm_w = std::move(wn_norm_w),
            .wn_residual_out = std::move(wn_residual_out),
        });
}

}  // namespace ttiom::ops
