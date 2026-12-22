// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/gr_up_mix.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/dense_stream/plan.hpp"
#include "ops/gr_up_mix/gr_up_mix_kernel_sources.hpp"
#include "ops/gr_up_mix/plan.hpp"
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
        default: throw std::invalid_argument("gr_up_mix: unsupported DataType");
    }
}

std::uint32_t pack_xy(const CoreCoord& c) {
    return (static_cast<std::uint32_t>(c.x) << 16) | (static_cast<std::uint32_t>(c.y) & 0xFFFFU);
}

void validate_unit_batch_dims(const ttnn::Shape& s, const char* name) {
    if (s.rank() < 2) {
        throw std::invalid_argument(std::string("gr_up_mix: ") + name + " must have rank >= 2");
    }
    for (std::size_t i = 0; i + 2 < s.rank(); ++i) {
        if (s[i] != 1) {
            throw std::invalid_argument(std::string("gr_up_mix: ") + name + " leading batch dimensions must be 1");
        }
    }
}

std::vector<std::vector<std::uint32_t>> build_fanout_tree(std::uint32_t n_cores) {
    std::vector<std::vector<std::uint32_t>> dsts(n_cores);
    if (n_cores <= 1) {
        return dsts;
    }
    const std::uint32_t stride =
        std::max<std::uint32_t>(2U, static_cast<std::uint32_t>(std::ceil(std::sqrt(static_cast<double>(n_cores)))));
    for (std::uint32_t r = stride; r < n_cores; r += stride) {
        dsts[0].push_back(r);
    }
    for (std::uint32_t l = 1; l < std::min(stride, n_cores); ++l) {
        dsts[0].push_back(l);
    }
    for (std::uint32_t r = stride; r < n_cores; r += stride) {
        for (std::uint32_t l = r + 1; l < std::min(r + stride, n_cores); ++l) {
            dsts[r].push_back(l);
        }
    }
    return dsts;
}

bool is_l1_height_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
}

bool is_l1_width_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
}

bool is_interleaved(const Tensor& t) { return t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED; }

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

std::vector<CoreCoord> shard_cores_in_order(const ShardSpec& spec) {
    const bool row_major = (spec.orientation == ShardOrientation::ROW_MAJOR);
    return corerange_to_cores(spec.grid, std::nullopt, row_major);
}

constexpr uint32_t cb_scale = tt::CBIndex::c_6;
constexpr uint32_t cb_raw = tt::CBIndex::c_7;

void configure_q8(
    auto& add_cb,
    KernelDescriptor& reader,
    KernelDescriptor& compute,
    ComputeConfigDescriptor& cc,
    const char* rd,
    const char* mm) {
    add_cb(cb_scale, detail::kGrScaleTiles * 4096U, tt::DataFormat::Float32, 4096U);
    add_cb(cb_raw, detail::kGrRawBytes, tt::DataFormat::UInt16, 64U);
    cc.unpack_to_dest_mode[cb_scale] = UnpackToDestMode::UnpackToDestFp32;
    const std::string defs = "#define GR_Q8 1\n#define CB_SCALE " + std::to_string(cb_scale) + "\n#define CB_RAW " +
                             std::to_string(cb_raw) + "\n";
    reader.kernel_source = defs + q8_code_matmul_kernels::scale_read_helper + gr_up_mix_kernels::q8_reader + rd;
    compute.kernel_source = defs + q8_code_matmul_kernels::scale_apply_helper + gr_up_mix_kernels::q8_compute + mm;
}

struct GrUpMixDeviceOperation {
    struct operation_attributes_t {
        bool emit_bf16 = true;
        bool emit_fp32 = false;
        bool mirror_dram = false;
        MathFidelity fidelity = MathFidelity::HiFi4;
        std::optional<WeightFormat> weight_format = std::nullopt;
        std::uint32_t m_tiles = 1;
    };
    struct tensor_args_t {
        const Tensor& act;
        const Tensor& xn;
        const Tensor& w_up;
        std::optional<Tensor> x_bf16_out;
        std::optional<Tensor> x_fp32_out;
        std::optional<Tensor> x_dram_mirror;
        std::optional<Tensor> live_rows_table;
        std::optional<Tensor> scales;
        std::optional<ttnn::Shape> scale_shape() const {
            return scales ? std::optional(scales->logical_shape()) : std::nullopt;
        }
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t&) {
            auto* dev = args.act.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            GrUpMixConfig cfg{
                .emit_bf16 = attrs.emit_bf16,
                .emit_fp32 = attrs.emit_fp32,
                .mirror_dram = attrs.mirror_dram,
                .fidelity = attrs.fidelity,
                .weight_format = attrs.weight_format,
            };
            const std::optional<ttnn::DataType> mirror_dt =
                args.x_dram_mirror.has_value() ? std::optional<ttnn::DataType>(args.x_dram_mirror->dtype())
                                               : std::nullopt;
            const detail::GrUpMixPlan p =
                detail::plan_gr_up_mix(info, cfg, args.w_up.dtype(), mirror_dt, 1, args.scale_shape());

            const CoreRangeSet worker_crs = detail::cores_to_range_set(p.cores);

            const std::uint32_t act_mode =
                is_l1_height_sharded(args.act) ? 1U : (is_l1_width_sharded(args.act) ? 2U : 0U);
            std::uint32_t xn_mode = 0U;
            std::uint32_t xn_tiles_per_shard = 0U;
            if (is_l1_width_sharded(args.xn)) {
                xn_tiles_per_shard = args.xn.memory_config().shard_spec()->shape[1] / detail::kGrUpMixTile;
                xn_mode = (xn_tiles_per_shard % 4U == 0U) ? 2U : 1U;
            }

            const bool bf16_sharded = args.x_bf16_out.has_value() && is_l1_width_sharded(*args.x_bf16_out);
            const bool fp32_sharded = args.x_fp32_out.has_value() && is_l1_width_sharded(*args.x_fp32_out);
            const bool out_bf16_dram = attrs.emit_bf16 && !bf16_sharded;
            const bool out_fp32_dram = attrs.emit_fp32 && !fp32_sharded;
            const bool mirror_bf16 = attrs.mirror_dram && args.x_dram_mirror->dtype() == ttnn::DataType::BFLOAT16;
            const bool mirror_fp32 = attrs.mirror_dram && args.x_dram_mirror->dtype() == ttnn::DataType::FLOAT32;
            const bool has_live_rows = args.live_rows_table.has_value();

            constexpr std::uint32_t cb_act = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_w = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_xn = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_part = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_recv = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_live = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_out_bf16 = tt::CBIndex::c_16;
            constexpr std::uint32_t cb_out_fp32 = tt::CBIndex::c_17;

            constexpr std::uint32_t sem_act = 0;
            constexpr std::uint32_t sem_recv = 1;

            const tt::DataFormat w_fmt = to_data_format(args.w_up.dtype());
            const std::uint32_t w_tile = detail::dense_stream_tile_bytes(args.w_up.dtype());
            constexpr std::uint32_t fp32_tile = 4096U;
            constexpr std::uint32_t bf16_tile = 2048U;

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

            if (act_mode == 1U) {
                desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_act, args.act));
            } else {
                add_cb(cb_act, p.kt * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            }
            add_cb(cb_w, 4U * p.blk_n * p.kt * w_tile, w_fmt, w_tile);
            add_cb(cb_xn, 16U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_part, 8U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_recv, 16U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            if (has_live_rows) {
                add_cb(cb_live, 64U, tt::DataFormat::UInt32, 64U);
            }

            if (p.pack_bf16) {
                if (bf16_sharded) {
                    desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_out_bf16, *args.x_bf16_out));
                } else {
                    add_cb(cb_out_bf16, p.out_tiles_per_core * bf16_tile, tt::DataFormat::Float16_b, bf16_tile);
                }
            }
            if (p.pack_fp32) {
                if (fp32_sharded) {
                    desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_out_fp32, *args.x_fp32_out));
                } else {
                    add_cb(cb_out_fp32, p.out_tiles_per_core * fp32_tile, tt::DataFormat::Float32, fp32_tile);
                }
            }

            if (act_mode == 0U) {
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = sem_act, .core_ranges = worker_crs, .initial_value = 0});
            }
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_recv, .core_ranges = worker_crs, .initial_value = 0});

            // NCRISC (NOC_0): DRAM weight reader.
            KernelDescriptor reader;
            reader.kernel_source = gr_up_mix_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {cb_w, p.kt, p.blk_n, w_tile};
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): act, xn, Phase 1 scatter, Phase 2 recv, DRAM outputs/mirror.
            const std::uint32_t live_page_bytes =
                has_live_rows ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size()) : 4U;

            KernelDescriptor writer;
            writer.kernel_source = gr_up_mix_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_act,
                cb_xn,
                cb_part,
                cb_recv,
                cb_live,
                cb_out_bf16,
                cb_out_fp32,
                p.kt,
                act_mode,
                xn_mode,
                out_bf16_dram ? 1U : 0U,
                out_fp32_dram ? 1U : 0U,
                mirror_bf16 ? 1U : 0U,
                mirror_fp32 ? 1U : 0U,
                has_live_rows ? 1U : 0U,
                sem_act,
                sem_recv,
                live_page_bytes,
            };

            const Buffer* act_buf = args.act.buffer();
            const Buffer* xn_buf = args.xn.buffer();
            const Buffer* bf16_buf = args.x_bf16_out.has_value() ? args.x_bf16_out->buffer() : act_buf;
            const Buffer* fp32_buf = args.x_fp32_out.has_value() ? args.x_fp32_out->buffer() : act_buf;
            const Buffer* mirror_buf = args.x_dram_mirror.has_value() ? args.x_dram_mirror->buffer() : act_buf;
            const Buffer* live_buf = has_live_rows ? args.live_rows_table->buffer() : act_buf;

            TensorAccessorArgs(*act_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*xn_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*bf16_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*fp32_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*mirror_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*live_buf).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            // TRISC: fused Phase 1 + Phase 2 compute.
            KernelDescriptor compute;
            compute.kernel_source = gr_up_mix_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_act,
                cb_w,
                cb_xn,
                cb_part,
                cb_recv,
                cb_out_bf16,
                cb_out_fp32,
                p.pack_bf16 ? 1U : 0U,
                p.pack_fp32 ? 1U : 0U,
                p.kt,
                p.blk_n,
                p.nt_per_core,
                cb_live,
                has_live_rows ? 1U : 0U,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = p.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_xn] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_recv] = UnpackToDestMode::UnpackToDestFp32;
            if (args.scales) {
                configure_q8(add_cb, reader, compute, cc, gr_up_mix_kernels::reader, gr_up_mix_kernels::compute);
            }
            compute.config = cc;

            // Physical NOC coordinates for workers, act shards, and xn shards.
            std::vector<CoreCoord> phys(p.total_cores);
            for (std::uint32_t i = 0; i < p.total_cores; ++i) {
                phys[i] = dev->worker_core_from_logical_core(p.cores[i]);
            }
            const auto tree = build_fanout_tree(p.total_cores);

            if (act_mode == 2U) {
                const auto& spec = *args.act.memory_config().shard_spec();
                const auto act_cores = shard_cores_in_order(spec);
                const std::uint32_t tiles_per_shard = spec.shape[1] / detail::kGrUpMixTile;
                writer.common_runtime_args.reserve(p.kt * 2U);
                for (std::uint32_t k = 0; k < p.kt; ++k) {
                    const CoreCoord pc = dev->worker_core_from_logical_core(act_cores[k / tiles_per_shard]);
                    const std::uint32_t byte_off = (k % tiles_per_shard) * fp32_tile;
                    writer.common_runtime_args.push_back(pack_xy(pc));
                    writer.common_runtime_args.push_back(byte_off);
                }
            }

            std::vector<CoreCoord> xn_phys_cores;
            if (xn_mode != 0U) {
                const auto& spec = *args.xn.memory_config().shard_spec();
                const auto xn_cores = shard_cores_in_order(spec);
                xn_phys_cores.reserve(xn_cores.size());
                for (const CoreCoord& c : xn_cores) {
                    xn_phys_cores.push_back(dev->worker_core_from_logical_core(c));
                }
            }

            for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                const CoreCoord c = p.cores[cid];
                const std::uint32_t b = p.core_bank[cid];
                const std::uint32_t ns = p.core_n_start[cid];
                const std::uint32_t ne = p.core_n_end[cid];
                reader.emplace_runtime_args(
                    c, {args.w_up.buffer(), b, ns, ne, args.scales ? args.scales->buffer() : args.w_up.buffer()});

                std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                w_args.emplace_back(args.act.buffer());
                w_args.emplace_back(args.xn.buffer());
                w_args.emplace_back(args.x_bf16_out.has_value() ? args.x_bf16_out->buffer() : args.act.buffer());
                w_args.emplace_back(args.x_fp32_out.has_value() ? args.x_fp32_out->buffer() : args.act.buffer());
                w_args.emplace_back(args.x_dram_mirror.has_value() ? args.x_dram_mirror->buffer() : args.act.buffer());
                w_args.emplace_back(has_live_rows ? args.live_rows_table->buffer() : args.act.buffer());
                w_args.emplace_back(cid);
                w_args.emplace_back(p.core_stream[cid]);
                w_args.emplace_back(p.core_out_u_start[cid]);

                const std::uint32_t dst_cid_base = p.core_u_start[cid] / p.out_tiles_per_core;
                for (std::uint32_t g = 0; g < 4; ++g) {
                    w_args.emplace_back(pack_xy(phys[dst_cid_base + g]));
                }

                if (act_mode == 0U) {
                    w_args.emplace_back(static_cast<std::uint32_t>(tree[cid].size()));
                    for (const std::uint32_t dst_id : tree[cid]) {
                        w_args.emplace_back(pack_xy(phys[dst_id]));
                    }
                }

                if (xn_mode == 2U) {
                    for (std::uint32_t s = 0; s < 4; ++s) {
                        const std::uint32_t g = s * detail::kGrUpMixOutTiles + p.core_out_u_start[cid];
                        const CoreCoord pc = xn_phys_cores[g / xn_tiles_per_shard];
                        const std::uint32_t byte_off = (g % xn_tiles_per_shard) * fp32_tile;
                        w_args.emplace_back(pack_xy(pc));
                        w_args.emplace_back(byte_off);
                    }
                } else if (xn_mode == 1U) {
                    for (std::uint32_t s = 0; s < 4; ++s) {
                        for (std::uint32_t lu = 0; lu < 4; ++lu) {
                            const std::uint32_t g = s * detail::kGrUpMixOutTiles + p.core_out_u_start[cid] + lu;
                            const CoreCoord pc = xn_phys_cores[g / xn_tiles_per_shard];
                            const std::uint32_t byte_off = (g % xn_tiles_per_shard) * fp32_tile;
                            w_args.emplace_back(pack_xy(pc));
                            w_args.emplace_back(byte_off);
                        }
                    }
                }

                writer.emplace_runtime_args(c, w_args);
                compute.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{});
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }
    };

    struct MultiRow {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t&) {
            auto* dev = args.act.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            GrUpMixConfig cfg{
                .emit_bf16 = attrs.emit_bf16,
                .emit_fp32 = attrs.emit_fp32,
                .mirror_dram = attrs.mirror_dram,
                .fidelity = attrs.fidelity,
                .weight_format = attrs.weight_format,
            };
            const std::optional<ttnn::DataType> mirror_dt =
                args.x_dram_mirror.has_value() ? std::optional<ttnn::DataType>(args.x_dram_mirror->dtype())
                                               : std::nullopt;
            const detail::GrUpMixPlan p =
                detail::plan_gr_up_mix(info, cfg, args.w_up.dtype(), mirror_dt, attrs.m_tiles, args.scale_shape());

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

            const bool out_bf16_dram = attrs.emit_bf16;
            const bool out_fp32_dram = attrs.emit_fp32;
            const bool mirror_bf16 = attrs.mirror_dram && args.x_dram_mirror->dtype() == ttnn::DataType::BFLOAT16;
            const bool mirror_fp32 = attrs.mirror_dram && args.x_dram_mirror->dtype() == ttnn::DataType::FLOAT32;

            constexpr std::uint32_t cb_act = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_w = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_xn = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_part = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_recv = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_out_bf16 = tt::CBIndex::c_16;
            constexpr std::uint32_t cb_out_fp32 = tt::CBIndex::c_17;

            constexpr std::uint32_t sem_recv_0 = 0;
            constexpr std::uint32_t sem_recv_1 = 1;
            constexpr std::uint32_t sem_ack_0 = 2;
            constexpr std::uint32_t sem_ack_1 = 3;

            const tt::DataFormat w_fmt = to_data_format(args.w_up.dtype());
            const std::uint32_t w_tile = detail::dense_stream_tile_bytes(args.w_up.dtype());
            constexpr std::uint32_t fp32_tile = 4096U;
            constexpr std::uint32_t bf16_tile = 2048U;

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

            add_cb(cb_act, 2U * p.kt * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_w, p.nt_per_core * p.kt * w_tile, w_fmt, w_tile);
            add_cb(cb_xn, 2U * 16U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_part, 8U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_recv, 2U * 16U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            if (p.pack_bf16) {
                add_cb(cb_out_bf16, 2U * p.out_tiles_per_core * bf16_tile, tt::DataFormat::Float16_b, bf16_tile);
            }
            if (p.pack_fp32) {
                add_cb(cb_out_fp32, 2U * p.out_tiles_per_core * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            }

            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_recv_0, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_recv_1, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_ack_0, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_ack_1, .core_ranges = worker_crs, .initial_value = 0});

            // NCRISC (NOC_0): DRAM weight reader (pins full BankLocalNMajor slice once).
            KernelDescriptor reader;
            reader.kernel_source = gr_up_mix_kernels::reader_multirow;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {cb_w, p.kt, p.nt_per_core, w_tile};
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): double-buffered act/xn + Phase 1 scatter + Phase 2 recv/ack + DRAM outputs.
            KernelDescriptor writer;
            writer.kernel_source = gr_up_mix_kernels::writer_multirow;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_act,
                cb_xn,
                cb_part,
                cb_recv,
                cb_out_bf16,
                cb_out_fp32,
                p.kt,
                out_bf16_dram ? 1U : 0U,
                out_fp32_dram ? 1U : 0U,
                mirror_bf16 ? 1U : 0U,
                mirror_fp32 ? 1U : 0U,
                sem_recv_0,
                sem_recv_1,
                sem_ack_0,
                sem_ack_1,
            };

            const Buffer* act_buf = args.act.buffer();
            const Buffer* xn_buf = args.xn.buffer();
            const Buffer* bf16_buf = args.x_bf16_out.has_value() ? args.x_bf16_out->buffer() : act_buf;
            const Buffer* fp32_buf = args.x_fp32_out.has_value() ? args.x_fp32_out->buffer() : act_buf;
            const Buffer* mirror_buf = args.x_dram_mirror.has_value() ? args.x_dram_mirror->buffer() : act_buf;

            TensorAccessorArgs(*act_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*xn_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*bf16_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*fp32_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*mirror_buf).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            // TRISC: multi-row fused Phase 1 + Phase 2 compute.
            KernelDescriptor compute;
            compute.kernel_source = gr_up_mix_kernels::compute_multirow;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_act,
                cb_w,
                cb_xn,
                cb_part,
                cb_recv,
                cb_out_bf16,
                cb_out_fp32,
                p.pack_bf16 ? 1U : 0U,
                p.pack_fp32 ? 1U : 0U,
                p.kt,
                p.nt_per_core,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = p.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_xn] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_recv] = UnpackToDestMode::UnpackToDestFp32;
            if (args.scales) {
                configure_q8(
                    add_cb,
                    reader,
                    compute,
                    cc,
                    gr_up_mix_kernels::reader_multirow,
                    gr_up_mix_kernels::compute_multirow);
            }
            compute.config = cc;

            const std::uint32_t base_m = p.m_tiles / num_groups;
            const std::uint32_t rem_m = p.m_tiles % num_groups;
            for (std::uint32_t g = 0; g < num_groups; ++g) {
                const std::uint32_t m_count = base_m + (g < rem_m ? 1U : 0U);
                const std::uint32_t m_start = g * base_m + std::min(g, rem_m);
                std::vector<CoreCoord> phys(p.total_cores);
                for (std::uint32_t i = 0; i < p.total_cores; ++i) {
                    phys[i] = dev->worker_core_from_logical_core(groups[g][i]);
                }

                for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                    const CoreCoord c = groups[g][cid];
                    reader.emplace_runtime_args(
                        c,
                        {args.w_up.buffer(),
                         p.core_bank[cid],
                         p.core_n_start[cid],
                         args.scales ? args.scales->buffer() : args.w_up.buffer(),
                         m_count});

                    std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                    w_args.emplace_back(args.act.buffer());
                    w_args.emplace_back(args.xn.buffer());
                    w_args.emplace_back(args.x_bf16_out.has_value() ? args.x_bf16_out->buffer() : args.act.buffer());
                    w_args.emplace_back(args.x_fp32_out.has_value() ? args.x_fp32_out->buffer() : args.act.buffer());
                    w_args.emplace_back(
                        args.x_dram_mirror.has_value() ? args.x_dram_mirror->buffer() : args.act.buffer());
                    w_args.emplace_back(p.core_stream[cid]);
                    w_args.emplace_back(p.core_out_u_start[cid]);
                    w_args.emplace_back(m_start);
                    w_args.emplace_back(m_count);

                    const std::uint32_t dst_cid_base = p.core_u_start[cid] / p.out_tiles_per_core;
                    for (std::uint32_t d = 0; d < 4U; ++d) {
                        w_args.emplace_back(pack_xy(phys[dst_cid_base + d]));
                    }
                    const std::uint32_t group = cid / 4U;
                    for (std::uint32_t s = 0; s < 4U; ++s) {
                        w_args.emplace_back(pack_xy(phys[4U * s + group]));
                    }

                    writer.emplace_runtime_args(c, w_args);
                    compute.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{m_count});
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
        auto* dev = args.act.device();
        if (dev == nullptr || args.xn.device() != dev || args.w_up.device() != dev) {
            throw std::invalid_argument("gr_up_mix: act, xn, and w_up must be on the same device");
        }
        if (args.act.layout() != Layout::TILE || args.xn.layout() != Layout::TILE ||
            args.w_up.layout() != Layout::TILE) {
            throw std::invalid_argument("gr_up_mix: act, xn, and w_up must have TILE layout");
        }
        if (args.act.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("gr_up_mix: act must be FLOAT32");
        }
        if (args.xn.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("gr_up_mix: xn must be FLOAT32");
        }

        // Output presence strictness (Decision 3).
        if (attrs.emit_bf16 != args.x_bf16_out.has_value()) {
            throw std::invalid_argument("gr_up_mix: x_bf16_out presence must match cfg.emit_bf16");
        }
        if (attrs.emit_fp32 != args.x_fp32_out.has_value()) {
            throw std::invalid_argument("gr_up_mix: x_fp32_out presence must match cfg.emit_fp32");
        }
        if (attrs.mirror_dram != args.x_dram_mirror.has_value()) {
            throw std::invalid_argument("gr_up_mix: x_dram_mirror presence must match cfg.mirror_dram");
        }

        if (attrs.m_tiles == 0U) {
            throw std::invalid_argument("gr_up_mix: m_tiles must be >= 1");
        }
        const std::uint32_t expected_rows = attrs.m_tiles * detail::kGrUpMixTile;

        const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
        GrUpMixConfig cfg{
            .emit_bf16 = attrs.emit_bf16,
            .emit_fp32 = attrs.emit_fp32,
            .mirror_dram = attrs.mirror_dram,
            .fidelity = attrs.fidelity,
            .weight_format = attrs.weight_format,
        };
        const std::optional<ttnn::DataType> mirror_dt =
            args.x_dram_mirror.has_value() ? std::optional<ttnn::DataType>(args.x_dram_mirror->dtype()) : std::nullopt;
        const detail::GrUpMixPlan plan =
            detail::plan_gr_up_mix(info, cfg, args.w_up.dtype(), mirror_dt, attrs.m_tiles, args.scale_shape());

        // Validate w_up against OP-DENSE-STREAM BankLocalNMajor contract for K=256, N=8192.
        DenseStreamConfig ds_cfg;
        ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
        ds_cfg.placement = DenseStreamPlacement::Direct16c;
        ds_cfg.fidelity = attrs.fidelity;
        ds_cfg.weight_format = attrs.weight_format;
        const DenseStreamPlan ds_plan = plan_dense_stream(
            detail::kGrUpMixK,
            detail::kGrUpMixN,
            info,
            ds_cfg,
            ttnn::DataType::FLOAT32,
            args.w_up.dtype(),
            ttnn::DataType::FLOAT32);
        const MemoryConfig expected_w_mc = weight_memory_config(ds_plan, *dev);
        if (args.w_up.memory_config() != expected_w_mc) {
            throw std::invalid_argument(
                "gr_up_mix: w_up memory config must match OP-DENSE-STREAM BankLocalNMajor weight_memory_config");
        }
        const auto& w_shape = args.w_up.logical_shape();
        validate_unit_batch_dims(w_shape, "w_up");
        if (args.scales) {
            const auto& sc = *args.scales;
            const Tile code_tile = args.w_up.tensor_spec().tile();
            if (code_tile.get_transpose_within_face() || code_tile.get_transpose_of_faces()) {
                throw std::invalid_argument("gr_up_mix: Q8 code tiles must be untransposed");
            }
            Q8CodeMatmulPlan pair;
            pair.geometry = q8_code_geometry(detail::kGrUpMixK, detail::kGrUpMixN, info.banks);
            auto aliases = [&](const std::optional<Tensor>& t) { return t && t->buffer() == sc.buffer(); };
            if (!sc.is_allocated() || sc.device() != dev || sc.layout() != Layout::ROW_MAJOR ||
                sc.dtype() != ttnn::DataType::UINT16 || sc.padded_shape() != sc.logical_shape() ||
                sc.memory_config() != q8_code_scale_memory_config(pair, *dev) ||
                sc.buffer()->aligned_page_size() != pair.geometry.kt * kQ8ScaleStripBytes ||
                sc.buffer()->size() != pair.geometry.padded_scale_bytes || !args.w_up.is_allocated() ||
                w_shape != ttnn::Shape({1, 1, 1024, 2048}) || args.w_up.padded_shape() != w_shape ||
                args.w_up.buffer()->aligned_page_size() != kQ8CodeTileBytes ||
                args.w_up.buffer()->size() != pair.geometry.padded_code_bytes || sc.buffer() == args.w_up.buffer() ||
                sc.buffer() == args.act.buffer() || sc.buffer() == args.xn.buffer() || aliases(args.live_rows_table) ||
                aliases(args.x_bf16_out) || aliases(args.x_fp32_out) || aliases(args.x_dram_mirror)) {
                throw std::invalid_argument("gr_up_mix: invalid Q8 code/scale pair");
            }
        }
        if (w_shape[-2] != ds_plan.nt_per_bank * detail::kGrUpMixTile || w_shape[-1] != ds_plan.banks * ds_plan.k) {
            throw std::invalid_argument("gr_up_mix: w_up shape must be [..., 1024, 2048]");
        }

        // Validate act shape and memory config.
        const auto& act_shape = args.act.logical_shape();
        validate_unit_batch_dims(act_shape, "act");
        if (act_shape[-1] != detail::kGrUpMixK) {
            throw std::invalid_argument("gr_up_mix: act trailing dimension must be 256");
        }
        if (attrs.m_tiles > 1U) {
            if (!is_dram_interleaved(args.act) || act_shape[-2] != expected_rows) {
                throw std::invalid_argument(
                    "gr_up_mix: multi-row (R > 32) requires DRAM INTERLEAVED act of shape [..., 32*M_tiles, 256]");
            }
        } else if (is_interleaved(args.act)) {
            if (act_shape[-2] != detail::kGrUpMixTile) {
                throw std::invalid_argument("gr_up_mix: interleaved act rows must be 32");
            }
        } else if (is_l1_height_sharded(args.act)) {
            if (args.act.memory_config() != input_l1_memory_config(ds_plan) ||
                act_shape[-2] != plan.total_cores * detail::kGrUpMixTile) {
                throw std::invalid_argument(
                    "gr_up_mix: HEIGHT_SHARDED L1 act must match Direct16c replicated input_l1_memory_config");
            }
        } else if (is_l1_width_sharded(args.act)) {
            const auto& spec = *args.act.memory_config().shard_spec();
            if (act_shape[-2] != detail::kGrUpMixTile || spec.shape[0] != detail::kGrUpMixTile || spec.shape[1] == 0 ||
                spec.shape[1] % detail::kGrUpMixTile != 0 ||
                spec.grid.num_cores() * spec.shape[1] != detail::kGrUpMixK) {
                throw std::invalid_argument("gr_up_mix: invalid WIDTH_SHARDED L1 act shard geometry");
            }
        } else {
            throw std::invalid_argument("gr_up_mix: unsupported act memory config");
        }

        // Validate xn shape and memory config.
        const auto& xn_shape = args.xn.logical_shape();
        validate_unit_batch_dims(xn_shape, "xn");
        if (xn_shape[-2] != expected_rows || xn_shape[-1] != detail::kGrUpMixN) {
            throw std::invalid_argument("gr_up_mix: xn shape must be [..., 32*M_tiles, 8192]");
        }
        if (attrs.m_tiles > 1U) {
            if (!is_dram_interleaved(args.xn)) {
                throw std::invalid_argument("gr_up_mix: multi-row (R > 32) requires DRAM INTERLEAVED xn");
            }
        } else if (is_l1_width_sharded(args.xn)) {
            const auto& spec = *args.xn.memory_config().shard_spec();
            if (spec.shape[0] != detail::kGrUpMixTile || spec.shape[1] == 0 ||
                spec.shape[1] % detail::kGrUpMixTile != 0 ||
                spec.grid.num_cores() * spec.shape[1] != detail::kGrUpMixN) {
                throw std::invalid_argument("gr_up_mix: invalid WIDTH_SHARDED L1 xn shard geometry");
            }
        } else if (!is_interleaved(args.xn)) {
            throw std::invalid_argument("gr_up_mix: xn must be WIDTH_SHARDED L1 or INTERLEAVED");
        }

        // Validate outputs.
        auto validate_out = [&](const Tensor& t, ttnn::DataType expected_dt, const char* name) {
            if (t.device() != dev) {
                throw std::invalid_argument(std::string("gr_up_mix: ") + name + " must be on the same device");
            }
            if (t.layout() != Layout::TILE) {
                throw std::invalid_argument(std::string("gr_up_mix: ") + name + " must have TILE layout");
            }
            if (t.dtype() != expected_dt) {
                throw std::invalid_argument(std::string("gr_up_mix: ") + name + " dtype mismatch");
            }
            const auto& s = t.logical_shape();
            validate_unit_batch_dims(s, name);
            if (s[-2] != expected_rows || s[-1] != detail::kGrUpMixOutCols) {
                throw std::invalid_argument(
                    std::string("gr_up_mix: ") + name + " shape must be [..., 32*M_tiles, 2048]");
            }
            if (t.buffer() == args.act.buffer() || t.buffer() == args.xn.buffer() || t.buffer() == args.w_up.buffer()) {
                throw std::invalid_argument(std::string("gr_up_mix: ") + name + " must not alias inputs");
            }
            if (attrs.m_tiles > 1U) {
                if (!is_dram_interleaved(t)) {
                    throw std::invalid_argument(
                        std::string("gr_up_mix: multi-row (R > 32) requires DRAM INTERLEAVED ") + name);
                }
            } else if (
                !is_interleaved(t) && t.memory_config() != gr_up_mix_output_l1_memory_config(info, expected_dt)) {
                throw std::invalid_argument(
                    std::string("gr_up_mix: ") + name +
                    " must be INTERLEAVED or match gr_up_mix_output_l1_memory_config");
            }
        };

        if (args.x_bf16_out.has_value()) {
            validate_out(*args.x_bf16_out, ttnn::DataType::BFLOAT16, "x_bf16_out");
        }
        if (args.x_fp32_out.has_value()) {
            validate_out(*args.x_fp32_out, ttnn::DataType::FLOAT32, "x_fp32_out");
        }
        if (args.x_bf16_out.has_value() && args.x_fp32_out.has_value() &&
            args.x_bf16_out->buffer() == args.x_fp32_out->buffer()) {
            throw std::invalid_argument("gr_up_mix: x_bf16_out and x_fp32_out must not alias");
        }
        if (args.x_dram_mirror.has_value()) {
            const Tensor& m = *args.x_dram_mirror;
            if (m.device() != dev || m.layout() != Layout::TILE ||
                (m.dtype() != ttnn::DataType::BFLOAT16 && m.dtype() != ttnn::DataType::FLOAT32)) {
                throw std::invalid_argument("gr_up_mix: x_dram_mirror must be TILE BFLOAT16 or FLOAT32 on device");
            }
            if (m.memory_config().buffer_type() != BufferType::DRAM || !is_interleaved(m)) {
                throw std::invalid_argument("gr_up_mix: x_dram_mirror must be DRAM INTERLEAVED");
            }
            const auto& ms = m.logical_shape();
            validate_unit_batch_dims(ms, "x_dram_mirror");
            if (ms[-2] != expected_rows || ms[-1] != detail::kGrUpMixOutCols) {
                throw std::invalid_argument("gr_up_mix: x_dram_mirror shape must be [..., 32*M_tiles, 2048]");
            }
            if (m.buffer() == args.act.buffer() || m.buffer() == args.xn.buffer() || m.buffer() == args.w_up.buffer() ||
                (args.x_bf16_out.has_value() && m.buffer() == args.x_bf16_out->buffer()) ||
                (args.x_fp32_out.has_value() && m.buffer() == args.x_fp32_out->buffer())) {
                throw std::invalid_argument("gr_up_mix: x_dram_mirror must not alias other tensors");
            }
        }
        if (args.live_rows_table.has_value()) {
            if (attrs.m_tiles > 1U) {
                throw std::invalid_argument("gr_up_mix: live_rows_table is not supported for multi-row (R > 32)");
            }
            const Tensor& lt = *args.live_rows_table;
            if (lt.device() != dev) {
                throw std::invalid_argument("gr_up_mix: live_rows_table must be on the same device");
            }
            if (lt.dtype() != ttnn::DataType::UINT32) {
                throw std::invalid_argument("gr_up_mix: live_rows_table must be UINT32");
            }
            if (lt.logical_volume() < 1) {
                throw std::invalid_argument("gr_up_mix: live_rows_table must have at least 1 element");
            }
            if (!is_interleaved(lt)) {
                throw std::invalid_argument("gr_up_mix: live_rows_table must be INTERLEAVED");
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
        if (args.x_fp32_out.has_value()) {
            return args.x_fp32_out->tensor_spec();
        }
        throw std::invalid_argument("gr_up_mix: at least one output tensor is required");
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        if (args.x_bf16_out.has_value()) {
            return *args.x_bf16_out;
        }
        if (args.x_fp32_out.has_value()) {
            return *args.x_fp32_out;
        }
        throw std::invalid_argument("gr_up_mix: at least one output tensor is required");
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const auto opt_dt = [](const std::optional<Tensor>& t) -> std::uint32_t {
            return t.has_value() ? static_cast<std::uint32_t>(t->dtype()) + 1U : 0U;
        };
        const auto opt_mc = [](const std::optional<Tensor>& t) -> std::optional<MemoryConfig> {
            return t.has_value() ? std::optional<MemoryConfig>(t->memory_config()) : std::nullopt;
        };
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.emit_bf16,
            attrs.emit_fp32,
            attrs.mirror_dram,
            attrs.fidelity,
            attrs.m_tiles,
            args.act.dtype(),
            args.act.memory_config(),
            args.xn.dtype(),
            args.xn.memory_config(),
            attrs.weight_format,
            args.w_up.tensor_spec(),
            args.scales ? std::optional(args.scales->tensor_spec()) : std::nullopt,
            opt_dt(args.x_bf16_out),
            opt_mc(args.x_bf16_out),
            opt_dt(args.x_fp32_out),
            opt_mc(args.x_fp32_out),
            opt_dt(args.x_dram_mirror),
            opt_mc(args.x_dram_mirror),
            args.live_rows_table.has_value(),
            opt_mc(args.live_rows_table));
    }
};

}  // namespace

void gr_up_mix(
    const ttnn::Tensor& act,
    const ttnn::Tensor& xn,
    const ttnn::Tensor& w_up,
    std::optional<ttnn::Tensor> x_bf16_out,
    std::optional<ttnn::Tensor> x_fp32_out,
    std::optional<ttnn::Tensor> x_dram_mirror,
    const GrUpMixConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table,
    std::optional<ttnn::Tensor> scales) {
    if (act.device() == nullptr) {
        throw std::invalid_argument("gr_up_mix: act must be on a device");
    }

    if (!cfg.emit_bf16 && !cfg.emit_fp32) {
        throw std::invalid_argument("gr_up_mix: at least one of emit_bf16 or emit_fp32 must be true");
    }
    if (cfg.emit_bf16 != x_bf16_out.has_value()) {
        throw std::invalid_argument("gr_up_mix: x_bf16_out presence must match cfg.emit_bf16");
    }
    if (cfg.emit_fp32 != x_fp32_out.has_value()) {
        throw std::invalid_argument("gr_up_mix: x_fp32_out presence must match cfg.emit_fp32");
    }
    if (cfg.mirror_dram != x_dram_mirror.has_value()) {
        throw std::invalid_argument("gr_up_mix: x_dram_mirror presence must match cfg.mirror_dram");
    }

    const auto& xn_shape = xn.logical_shape();
    validate_unit_batch_dims(xn_shape, "xn");
    const std::uint32_t rows = xn_shape[-2];
    if (rows == 0U || rows % detail::kGrUpMixTile != 0U) {
        throw std::invalid_argument("gr_up_mix: xn rows must be a positive multiple of 32");
    }
    const std::uint32_t m_tiles = rows / detail::kGrUpMixTile;

    GrUpMixDeviceOperation::operation_attributes_t attrs{
        .emit_bf16 = cfg.emit_bf16,
        .emit_fp32 = cfg.emit_fp32,
        .mirror_dram = cfg.mirror_dram,
        .fidelity = cfg.fidelity,
        .weight_format = cfg.weight_format,
        .m_tiles = m_tiles,
    };
    GrUpMixDeviceOperation::tensor_args_t args{
        .act = act,
        .xn = xn,
        .w_up = w_up,
        .x_bf16_out = std::move(x_bf16_out),
        .x_fp32_out = std::move(x_fp32_out),
        .x_dram_mirror = std::move(x_dram_mirror),
        .live_rows_table = std::move(live_rows_table),
        .scales = std::move(scales),
    };
    ttnn::device_operation::launch<GrUpMixDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
