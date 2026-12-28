// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/qsa_proj.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/dense_stream/plan.hpp"
#include "ops/q8_code_matmul/q8_code_matmul_kernel_sources.hpp"
#include "ops/qsa_proj/plan.hpp"
#include "ops/qsa_proj/qsa_proj_kernel_sources.hpp"
#include "ttiom/ops/gr_up_mix.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::DataType;
using ttnn::Tensor;

tt::DataFormat to_data_format(DataType dt) {
    switch (dt) {
        case DataType::BFLOAT16: return tt::DataFormat::Float16_b;
        case DataType::FLOAT32: return tt::DataFormat::Float32;
        case DataType::BFLOAT8_B: return tt::DataFormat::Bfp8_b;
        case DataType::BFLOAT4_B: return tt::DataFormat::Bfp4_b;
        default: throw std::invalid_argument("qsa_proj: unsupported DataType");
    }
}

std::uint32_t fmt_code(WeightFormat fmt) {
    switch (fmt) {
        case WeightFormat::Bf16: return 0U;
        case WeightFormat::Bfp8B: return 1U;
        case WeightFormat::Bfp4B: return 2U;
        case WeightFormat::Q8Code: return 3U;
    }
    throw std::invalid_argument("qsa_proj: unknown WeightFormat");
}

std::uint32_t fidelity_code(MathFidelity fid) {
    switch (fid) {
        case MathFidelity::LoFi: return 0U;
        case MathFidelity::HiFi2: return 1U;
        case MathFidelity::HiFi3: return 2U;
        case MathFidelity::HiFi4: return 3U;
        default: throw std::invalid_argument("qsa_proj: unsupported MathFidelity");
    }
}

std::uint32_t pack_xy(const CoreCoord& c) {
    return (static_cast<std::uint32_t>(c.x) << 16U) | (static_cast<std::uint32_t>(c.y) & 0xFFFFU);
}

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

bool is_l1_width_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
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

void validate_unit_batch_dims(const ttnn::Shape& s, const char* name) {
    if (s.rank() < 2) {
        throw std::invalid_argument(std::string("qsa_proj: ") + name + " must have rank >= 2");
    }
    for (std::size_t i = 0; i + 2 < s.rank(); ++i) {
        if (s[i] != 1U) {
            throw std::invalid_argument(std::string("qsa_proj: ") + name + " leading batch dimensions must be 1");
        }
    }
}

void validate_output_tensor(
    const Tensor& t,
    ttnn::MeshDevice* dev,
    std::uint32_t rows,
    std::uint32_t cols,
    DataType expected_dt,
    const char* name) {
    if (t.device() == nullptr || t.device() != dev) {
        throw std::invalid_argument(std::string("qsa_proj: ") + name + " must be on the same device as x");
    }
    if (t.layout() != Layout::TILE) {
        throw std::invalid_argument(std::string("qsa_proj: ") + name + " must have TILE layout");
    }
    if (t.dtype() != expected_dt) {
        throw std::invalid_argument(std::string("qsa_proj: ") + name + " has unexpected dtype");
    }
    if (!is_dram_interleaved(t)) {
        throw std::invalid_argument(std::string("qsa_proj: ") + name + " must be DRAM INTERLEAVED");
    }
    const auto& s = t.logical_shape();
    if (s.rank() != 4 || s[0] != 1U || s[1] != 1U || s[2] != rows || s[3] != cols) {
        throw std::invalid_argument(
            std::string("qsa_proj: ") + name + " shape must be [1, 1, " + std::to_string(rows) + ", " +
            std::to_string(cols) + "]");
    }
}

struct QsaProjDeviceOperation {
    struct operation_attributes_t {
        DenseStreamPlacement placement = DenseStreamPlacement::Direct16c;
        std::uint32_t blk_k = 0;
        std::uint32_t ring_depth = 0;
        std::uint32_t m_tiles = 1;
        std::array<WeightFormat, detail::kQsaProjNumBlocks> formats{
            WeightFormat::Bf16, WeightFormat::Bf16, WeightFormat::Bf16, WeightFormat::Bf16};
        std::array<MathFidelity, detail::kQsaProjNumBlocks> fidelities{
            MathFidelity::HiFi4, MathFidelity::HiFi4, MathFidelity::HiFi4, MathFidelity::HiFi4};
    };

    struct tensor_args_t {
        const Tensor& x;
        const Tensor& w_qgate;
        const Tensor& w_k;
        const Tensor& w_v;
        const Tensor& w_ix_qk;
        std::optional<Tensor> s_qgate, s_k, s_v;
        const Tensor& out_q;
        const Tensor& out_gate;
        const Tensor& out_k;
        const Tensor& out_v;
        const Tensor& out_ix_qk;
        std::optional<Tensor> live_rows_table;
    };

    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    static void bind_weights(KernelDescriptor& reader, const tensor_args_t& args) {
        reader.emplace_common_runtime_args(
            {args.w_qgate.buffer(),
             args.w_k.buffer(),
             args.w_v.buffer(),
             args.w_ix_qk.buffer(),
             args.s_qgate ? args.s_qgate->buffer() : args.w_qgate.buffer(),
             args.s_k ? args.s_k->buffer() : args.w_k.buffer(),
             args.s_v ? args.s_v->buffer() : args.w_v.buffer()});
    }

    static void configure_compute(KernelDescriptor& compute, const operation_attributes_t& attrs, bool has_q8) {
        compute.config = ComputeConfigDescriptor{
            .math_fidelity = has_q8 ? MathFidelity::HiFi4 : attrs.fidelities[0],
            .fp32_dest_acc_en = true,
            .unpack_to_dest_mode = {},
            .math_approx_mode = false};
        if (has_q8) {
            auto& modes = std::get<ComputeConfigDescriptor>(compute.config).unpack_to_dest_mode;
            modes.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            modes[5] = UnpackToDestMode::UnpackToDestFp32;
        }
    }

    struct DecodeMultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t&) {
            auto* dev = args.x.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            const QsaProjConfig cfg{
                .placement = attrs.placement,
                .blk_k = attrs.blk_k,
                .ring_depth = attrs.ring_depth,
            };
            const std::array<detail::QsaProjBlockInput, detail::kQsaProjNumBlocks> blk_in{{
                {.kind = QsaProjKind::QGate,
                 .w_dtype = args.w_qgate.dtype(),
                 .fidelity = attrs.fidelities[0],
                 .weight_format = attrs.formats[0],
                 .scales = args.s_qgate ? &args.s_qgate->tensor_spec() : nullptr,
                 .dram_grid = dev->dram_grid_size()},
                {.kind = QsaProjKind::K,
                 .w_dtype = args.w_k.dtype(),
                 .fidelity = attrs.fidelities[1],
                 .weight_format = attrs.formats[1],
                 .scales = args.s_k ? &args.s_k->tensor_spec() : nullptr,
                 .dram_grid = dev->dram_grid_size()},
                {.kind = QsaProjKind::V,
                 .w_dtype = args.w_v.dtype(),
                 .fidelity = attrs.fidelities[2],
                 .weight_format = attrs.formats[2],
                 .scales = args.s_v ? &args.s_v->tensor_spec() : nullptr,
                 .dram_grid = dev->dram_grid_size()},
                {.kind = QsaProjKind::IndexQK,
                 .w_dtype = args.w_ix_qk.dtype(),
                 .fidelity = attrs.fidelities[3],
                 .weight_format = attrs.formats[3]},
            }};
            const bool has_live_rows = args.live_rows_table.has_value();
            const detail::QsaProjDecodePlan p =
                detail::plan_qsa_proj_decode(info, cfg, args.x.dtype(), blk_in, has_live_rows);

            const CoreRangeSet worker_crs = detail::cores_to_range_set(p.cores);
            const bool in0_l1_sharded = is_l1_width_sharded(args.x);

            constexpr std::uint32_t cb_in0 = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_w_bf16 = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_w_bfp8 = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_w_bfp4 = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_live = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_out_fp32 = tt::CBIndex::c_16;
            constexpr std::uint32_t cb_out_bf16 = tt::CBIndex::c_17;
            constexpr std::uint32_t sem_in0 = 0;

            const tt::DataFormat x_fmt = to_data_format(args.x.dtype());
            const std::uint32_t x_tile = detail::dense_stream_tile_bytes(args.x.dtype());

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

            add_cb(cb_in0, p.kt * x_tile, x_fmt, x_tile);
            if (p.has_bf16) {
                add_cb(cb_w_bf16, p.ring_depth * p.blk_k * 2048U, tt::DataFormat::Float16_b, 2048U);
            }
            if (p.has_bfp8) {
                add_cb(cb_w_bfp8, p.ring_depth * p.blk_k * 1088U, tt::DataFormat::Bfp8_b, 1088U);
            }
            if (p.has_bfp4) {
                add_cb(cb_w_bfp4, p.ring_depth * p.blk_k * 576U, tt::DataFormat::Bfp4_b, 576U);
            }
            if (p.has_q8) {
                add_cb(5, p.ring_depth * p.blk_k * 4096U, tt::DataFormat::Float32, 4096U);
            }
            if (has_live_rows) {
                add_cb(cb_live, 64U, tt::DataFormat::UInt32, 64U);
            }
            add_cb(cb_out_fp32, 4U * 4096U, tt::DataFormat::Float32, 4096U);
            add_cb(cb_out_bf16, 4U * 2048U, tt::DataFormat::Float16_b, 2048U);

            if (!in0_l1_sharded) {
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = sem_in0, .core_ranges = worker_crs, .initial_value = 0});
            }

            const std::array<std::uint32_t, 4> fmts{
                fmt_code(attrs.formats[0]),
                fmt_code(attrs.formats[1]),
                fmt_code(attrs.formats[2]),
                fmt_code(attrs.formats[3]),
            };
            const std::array<std::uint32_t, 4> fids{
                fidelity_code(attrs.fidelities[0]),
                fidelity_code(attrs.fidelities[1]),
                fidelity_code(attrs.fidelities[2]),
                fidelity_code(attrs.fidelities[3]),
            };

            // NCRISC (NOC_0): BankLocalNMajor DRAM weight reader.
            KernelDescriptor reader;
            reader.kernel_source = std::string(q8_code_matmul_kernels::scale_read_helper) +
                                   qsa_proj_kernels::q8_reader + qsa_proj_kernels::decode_reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {p.kt, p.blk_k, fmts[0], fmts[1], fmts[2], fmts[3], p.ring_depth};
            bind_weights(reader, args);
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): activation gather/fanout + output writes with inline QGate split.
            Buffer* live_buf = has_live_rows ? args.live_rows_table->buffer() : args.out_q.buffer();
            const std::uint32_t live_page_bytes =
                has_live_rows ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size()) : 4U;

            KernelDescriptor writer;
            writer.kernel_source = qsa_proj_kernels::decode_writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                p.kt, x_tile, in0_l1_sharded ? 1U : 0U, has_live_rows ? 1U : 0U, live_page_bytes, sem_in0};
            TensorAccessorArgs(*args.x.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.out_q.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.out_gate.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.out_k.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.out_v.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.out_ix_qk.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*live_buf).append_to(writer.compile_time_args);
            if (in0_l1_sharded) {
                const auto& spec = *args.x.memory_config().shard_spec();
                const auto shard_cores =
                    corerange_to_cores(spec.grid, std::nullopt, spec.orientation == ShardOrientation::ROW_MAJOR);
                for (const CoreCoord& sc : shard_cores) {
                    writer.compile_time_args.push_back(pack_xy(dev->worker_core_from_logical_core(sc)));
                }
            }
            writer.emplace_common_runtime_args({
                args.x.buffer(),
                args.out_q.buffer(),
                args.out_gate.buffer(),
                args.out_k.buffer(),
                args.out_v.buffer(),
                args.out_ix_qk.buffer(),
                live_buf,
            });
            writer.config = WriterConfigDescriptor{};

            // TRISC: multi-format, multi-fidelity matmul compute.
            KernelDescriptor compute;
            compute.kernel_source = std::string(q8_code_matmul_kernels::scale_apply_helper) +
                                    qsa_proj_kernels::q8_compute + qsa_proj_kernels::decode_compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                p.kt, p.blk_k, fmts[0], fmts[1], fmts[2], fmts[3], fids[0], fids[1], fids[2], fids[3]};
            configure_compute(compute, attrs, p.has_q8);
            // Static per-core runtime args (zero Buffer* entries -> zero per-core updates on cache hit).
            std::vector<CoreCoord> phys(p.total_cores);
            for (std::uint32_t i = 0; i < p.total_cores; ++i) {
                phys[i] = dev->worker_core_from_logical_core(p.cores[i]);
            }
            const auto tree = build_fanout_tree(p.total_cores);

            for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                const CoreCoord c = p.cores[cid];
                reader.runtime_args.emplace_back(
                    c,
                    KernelDescriptor::CoreRuntimeArgs{
                        p.core_bank[cid],
                        p.core_n_start[0][cid],
                        p.core_n_end[0][cid],
                        p.core_n_start[1][cid],
                        p.core_n_end[1][cid],
                        p.core_n_start[2][cid],
                        p.core_n_end[2][cid],
                        p.core_n_start[3][cid],
                        p.core_n_end[3][cid],
                    });

                KernelDescriptor::CoreRuntimeArgs w_args{
                    cid,
                    p.core_n_start[0][cid],
                    p.core_n_end[0][cid],
                    p.core_out_tile_base[0][cid],
                    p.core_n_start[1][cid],
                    p.core_n_end[1][cid],
                    p.core_out_tile_base[1][cid],
                    p.core_n_start[2][cid],
                    p.core_n_end[2][cid],
                    p.core_out_tile_base[2][cid],
                    p.core_n_start[3][cid],
                    p.core_n_end[3][cid],
                    p.core_out_tile_base[3][cid],
                };
                if (!in0_l1_sharded) {
                    w_args.push_back(static_cast<std::uint32_t>(tree[cid].size()));
                    for (const std::uint32_t dst_id : tree[cid]) {
                        w_args.push_back(pack_xy(phys[dst_id]));
                    }
                }
                writer.runtime_args.emplace_back(c, std::move(w_args));

                compute.runtime_args.emplace_back(
                    c,
                    KernelDescriptor::CoreRuntimeArgs{
                        p.core_n_end[0][cid] - p.core_n_start[0][cid],
                        p.core_n_end[1][cid] - p.core_n_start[1][cid],
                        p.core_n_end[2][cid] - p.core_n_start[2][cid],
                        p.core_n_end[3][cid] - p.core_n_start[3][cid],
                    });
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }
    };

    struct PrefillMultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t&) {
            auto* dev = args.x.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            const QsaProjConfig cfg{
                .placement = attrs.placement,
                .blk_k = attrs.blk_k,
                .ring_depth = attrs.ring_depth,
            };
            const std::array<detail::QsaProjBlockInput, detail::kQsaProjNumBlocks> blk_in{{
                {.kind = QsaProjKind::QGate,
                 .w_dtype = args.w_qgate.dtype(),
                 .fidelity = attrs.fidelities[0],
                 .weight_format = attrs.formats[0],
                 .scales = args.s_qgate ? &args.s_qgate->tensor_spec() : nullptr,
                 .dram_grid = dev->dram_grid_size()},
                {.kind = QsaProjKind::K,
                 .w_dtype = args.w_k.dtype(),
                 .fidelity = attrs.fidelities[1],
                 .weight_format = attrs.formats[1],
                 .scales = args.s_k ? &args.s_k->tensor_spec() : nullptr,
                 .dram_grid = dev->dram_grid_size()},
                {.kind = QsaProjKind::V,
                 .w_dtype = args.w_v.dtype(),
                 .fidelity = attrs.fidelities[2],
                 .weight_format = attrs.formats[2],
                 .scales = args.s_v ? &args.s_v->tensor_spec() : nullptr,
                 .dram_grid = dev->dram_grid_size()},
                {.kind = QsaProjKind::IndexQK,
                 .w_dtype = args.w_ix_qk.dtype(),
                 .fidelity = attrs.fidelities[3],
                 .weight_format = attrs.formats[3]},
            }};
            const detail::QsaProjPrefillPlan p =
                detail::plan_qsa_proj_prefill(attrs.m_tiles, info, cfg, args.x.dtype(), blk_in);

            const CoreRangeSet worker_crs(CoreRange({0, 0}, {p.grid_c - 1U, p.grid_r - 1U}));

            constexpr std::uint32_t cb_in0 = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_w_bf16 = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_w_bfp8 = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_w_bfp4 = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_out_fp32 = tt::CBIndex::c_16;
            constexpr std::uint32_t cb_out_bf16 = tt::CBIndex::c_17;

            constexpr std::uint32_t sem_w_ready = 0;
            constexpr std::uint32_t sem_w_valid = 1;
            constexpr std::uint32_t sem_x_ready = 2;
            constexpr std::uint32_t sem_x_valid = 3;
            constexpr std::uint32_t sem_one = 4;

            const tt::DataFormat x_fmt = to_data_format(args.x.dtype());
            const std::uint32_t x_tile = detail::dense_stream_tile_bytes(args.x.dtype());
            const std::uint32_t slot_tiles = p.max_cw * p.blk_k;
            const std::uint32_t out_cb_tiles = 2U * p.max_rh * p.max_cw;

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

            add_cb(cb_in0, p.max_rh * p.kt * x_tile, x_fmt, x_tile);
            if (p.has_bf16) {
                add_cb(cb_w_bf16, 2U * slot_tiles * 2048U, tt::DataFormat::Float16_b, 2048U);
            }
            if (p.has_bfp8) {
                add_cb(cb_w_bfp8, 2U * slot_tiles * 1088U, tt::DataFormat::Bfp8_b, 1088U);
            }
            if (p.has_bfp4) {
                add_cb(cb_w_bfp4, 2U * slot_tiles * 576U, tt::DataFormat::Bfp4_b, 576U);
            }
            if (p.has_q8) {
                add_cb(5, 2U * slot_tiles * 4096U, tt::DataFormat::Float32, 4096U);
            }
            add_cb(cb_out_fp32, out_cb_tiles * 4096U, tt::DataFormat::Float32, 4096U);
            add_cb(cb_out_bf16, out_cb_tiles * 2048U, tt::DataFormat::Float16_b, 2048U);

            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_w_ready, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_w_valid, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_x_ready, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_x_valid, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_one, .core_ranges = worker_crs, .initial_value = 1});

            const std::array<std::uint32_t, 4> fmts{
                fmt_code(attrs.formats[0]),
                fmt_code(attrs.formats[1]),
                fmt_code(attrs.formats[2]),
                fmt_code(attrs.formats[3]),
            };
            const std::array<std::uint32_t, 4> fids{
                fidelity_code(attrs.fidelities[0]),
                fidelity_code(attrs.fidelities[1]),
                fidelity_code(attrs.fidelities[2]),
                fidelity_code(attrs.fidelities[3]),
            };

            // NCRISC (NOC_0): BankLocalNMajor DRAM reader + column-multicast.
            KernelDescriptor reader;
            reader.kernel_source = std::string(q8_code_matmul_kernels::scale_read_helper) +
                                   qsa_proj_kernels::q8_reader + qsa_proj_kernels::prefill_reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {
                p.kt,
                p.blk_k,
                p.max_cw,
                info.banks,
                p.grid_r,
                p.num_m_passes,
                fmts[0],
                fmts[1],
                fmts[2],
                fmts[3],
                sem_w_ready,
                sem_w_valid,
                sem_one,
            };
            bind_weights(reader, args);
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): activation row-multicast + DRAM output writes with inline QGate split.
            KernelDescriptor writer;
            writer.kernel_source = qsa_proj_kernels::prefill_writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                p.kt,
                x_tile,
                p.max_cw,
                p.m_tiles,
                p.grid_r,
                p.grid_c,
                p.max_rh,
                p.num_m_passes,
                sem_x_ready,
                sem_x_valid,
                sem_one,
            };
            TensorAccessorArgs(*args.x.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.out_q.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.out_gate.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.out_k.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.out_v.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.out_ix_qk.buffer()).append_to(writer.compile_time_args);
            writer.emplace_common_runtime_args({
                args.x.buffer(),
                args.out_q.buffer(),
                args.out_gate.buffer(),
                args.out_k.buffer(),
                args.out_v.buffer(),
                args.out_ix_qk.buffer(),
            });
            writer.config = WriterConfigDescriptor{};

            // TRISC: 2D block matmul compute.
            KernelDescriptor compute;
            compute.kernel_source = std::string(q8_code_matmul_kernels::scale_apply_helper) +
                                    qsa_proj_kernels::q8_compute + qsa_proj_kernels::prefill_compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                p.kt,
                p.blk_k,
                p.max_cw,
                p.m_tiles,
                p.grid_r,
                p.max_rh,
                p.num_m_passes,
                fmts[0],
                fmts[1],
                fmts[2],
                fmts[3],
                fids[0],
                fids[1],
                fids[2],
                fids[3],
            };
            configure_compute(compute, attrs, p.has_q8);
            // Precompute physical coordinates of the grid_r x grid_c rectangle.
            std::vector<std::vector<CoreCoord>> phys(p.grid_r, std::vector<CoreCoord>(p.grid_c));
            for (std::uint32_t y = 0; y < p.grid_r; ++y) {
                for (std::uint32_t x = 0; x < p.grid_c; ++x) {
                    phys[y][x] = dev->worker_core_from_logical_core(CoreCoord{x, y});
                }
            }

            // NOC_0 column multicast rectangles per logical column x: (min_x, min_y) -> (max_x, max_y) over
            // y=1..grid_r-1.
            std::vector<std::uint32_t> col_mc_start(p.grid_c, 0U);
            std::vector<std::uint32_t> col_mc_end(p.grid_c, 0U);
            if (p.grid_r > 1U) {
                for (std::uint32_t x = 0; x < p.grid_c; ++x) {
                    std::size_t min_x = phys[1][x].x;
                    std::size_t max_x = phys[1][x].x;
                    std::size_t min_y = phys[1][x].y;
                    std::size_t max_y = phys[1][x].y;
                    for (std::uint32_t y = 2; y < p.grid_r; ++y) {
                        min_x = std::min(min_x, phys[y][x].x);
                        max_x = std::max(max_x, phys[y][x].x);
                        min_y = std::min(min_y, phys[y][x].y);
                        max_y = std::max(max_y, phys[y][x].y);
                    }
                    col_mc_start[x] = pack_xy(CoreCoord{min_x, min_y});
                    col_mc_end[x] = pack_xy(CoreCoord{max_x, max_y});
                }
            }

            // NOC_1 row multicast rectangles per logical row y: (max_x, max_y) -> (min_x, min_y) over x=1..grid_c-1.
            std::vector<std::uint32_t> row_mc_start(p.grid_r, 0U);
            std::vector<std::uint32_t> row_mc_end(p.grid_r, 0U);
            if (p.grid_c > 1U) {
                for (std::uint32_t y = 0; y < p.grid_r; ++y) {
                    std::size_t min_x = phys[y][1].x;
                    std::size_t max_x = phys[y][1].x;
                    std::size_t min_y = phys[y][1].y;
                    std::size_t max_y = phys[y][1].y;
                    for (std::uint32_t x = 2; x < p.grid_c; ++x) {
                        min_x = std::min(min_x, phys[y][x].x);
                        max_x = std::max(max_x, phys[y][x].x);
                        min_y = std::min(min_y, phys[y][x].y);
                        max_y = std::max(max_y, phys[y][x].y);
                    }
                    row_mc_start[y] = pack_xy(CoreCoord{max_x, max_y});
                    row_mc_end[y] = pack_xy(CoreCoord{min_x, min_y});
                }
            }

            for (std::uint32_t y = 0; y < p.grid_r; ++y) {
                for (std::uint32_t x = 0; x < p.grid_c; ++x) {
                    const CoreCoord c{x, y};
                    reader.runtime_args.emplace_back(
                        c,
                        KernelDescriptor::CoreRuntimeArgs{
                            (y == 0U) ? 1U : 0U,
                            pack_xy(phys[0][x]),
                            col_mc_start[x],
                            col_mc_end[x],
                            p.col_n_start[0][x],
                            p.col_n_end[0][x],
                            p.col_n_start[1][x],
                            p.col_n_end[1][x],
                            p.col_n_start[2][x],
                            p.col_n_end[2][x],
                            p.col_n_start[3][x],
                            p.col_n_end[3][x],
                        });

                    writer.runtime_args.emplace_back(
                        c,
                        KernelDescriptor::CoreRuntimeArgs{
                            y,
                            (x == 0U) ? 1U : 0U,
                            pack_xy(phys[y][0]),
                            row_mc_start[y],
                            row_mc_end[y],
                            p.col_n_start[0][x],
                            p.col_n_end[0][x],
                            p.col_n_start[1][x],
                            p.col_n_end[1][x],
                            p.col_n_start[2][x],
                            p.col_n_end[2][x],
                            p.col_n_start[3][x],
                            p.col_n_end[3][x],
                        });

                    compute.runtime_args.emplace_back(
                        c,
                        KernelDescriptor::CoreRuntimeArgs{
                            y,
                            p.col_n_end[0][x] - p.col_n_start[0][x],
                            p.col_n_end[1][x] - p.col_n_start[1][x],
                            p.col_n_end[2][x] - p.col_n_start[2][x],
                            p.col_n_end[3][x] - p.col_n_start[3][x],
                        });
                }
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }
    };

    using program_factory_t = std::variant<DecodeMultiCore, PrefillMultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t& attrs, const tensor_args_t&) {
        if (attrs.m_tiles == 1U) {
            return DecodeMultiCore{};
        }
        return PrefillMultiCore{};
    }

    // Full contract validation runs once in qsa_proj() before launch().
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.out_q.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.out_q;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const std::uint32_t live_page_bytes =
            (attrs.m_tiles == 1U && args.live_rows_table.has_value() && args.live_rows_table->device() != nullptr)
                ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size())
                : 0U;
        const bool has_live = (attrs.m_tiles == 1U) && args.live_rows_table.has_value();
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.placement,
            attrs.blk_k,
            attrs.ring_depth,
            attrs.m_tiles,
            attrs.formats[0],
            attrs.formats[1],
            attrs.formats[2],
            attrs.formats[3],
            attrs.fidelities[0],
            attrs.fidelities[1],
            attrs.fidelities[2],
            attrs.fidelities[3],
            args.x.dtype(),
            args.x.memory_config(),
            has_live,
            args.w_qgate.tensor_spec(),
            args.s_qgate ? args.s_qgate->tensor_spec() : args.w_qgate.tensor_spec(),
            args.w_k.tensor_spec(),
            args.s_k ? args.s_k->tensor_spec() : args.w_k.tensor_spec(),
            args.w_v.tensor_spec(),
            args.s_v ? args.s_v->tensor_spec() : args.w_v.tensor_spec(),
            live_page_bytes);
    }
};

}  // namespace

void qsa_proj(
    const ttnn::Tensor& x,
    std::span<const QsaProjBlock> blocks,
    const QsaProjOutputs& out,
    const QsaProjConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table) {
    auto* dev = x.device();
    if (dev == nullptr) {
        throw std::invalid_argument("qsa_proj: x must be on a device");
    }
    if (x.layout() != Layout::TILE) {
        throw std::invalid_argument("qsa_proj: x must have TILE layout");
    }
    if (x.dtype() != DataType::FLOAT32 && x.dtype() != DataType::BFLOAT16) {
        throw std::invalid_argument("qsa_proj: x dtype must be FLOAT32 or BFLOAT16");
    }
    const auto& x_shape = x.logical_shape();
    if (x_shape.rank() != 4 || x_shape[0] != 1U || x_shape[1] != 1U || x_shape[3] != detail::kQsaProjK) {
        throw std::invalid_argument("qsa_proj: x shape must be [1, 1, R, 2048]");
    }
    const std::uint32_t rows = x_shape[2];
    if (rows == 0 || (rows % detail::kQsaProjTile) != 0) {
        throw std::invalid_argument("qsa_proj: x rows R must be a positive multiple of 32");
    }
    const std::uint32_t m_tiles = rows / detail::kQsaProjTile;

    const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
    if (m_tiles == 1U) {
        const bool dram_x = is_dram_interleaved(x);
        const bool l1_x = !dram_x && (x.memory_config() == gr_up_mix_output_l1_memory_config(info, x.dtype()));
        if (!dram_x && !l1_x) {
            throw std::invalid_argument(
                "qsa_proj: R = 32 x must be DRAM INTERLEAVED or Direct16c WIDTH_SHARDED L1 "
                "(gr_up_mix_output_l1_memory_config)");
        }
    } else if (!is_dram_interleaved(x)) {
        throw std::invalid_argument("qsa_proj: R > 32 prefill x must be DRAM INTERLEAVED");
    }

    // Validate all 5 outputs and check for buffer aliasing.
    validate_output_tensor(out.q, dev, rows, detail::kQsaProjHalfQGateN, DataType::FLOAT32, "out.q");
    validate_output_tensor(out.gate, dev, rows, detail::kQsaProjHalfQGateN, DataType::FLOAT32, "out.gate");
    validate_output_tensor(out.k, dev, rows, detail::kQsaProjKN, DataType::FLOAT32, "out.k");
    validate_output_tensor(out.v, dev, rows, detail::kQsaProjVN, DataType::BFLOAT16, "out.v");
    validate_output_tensor(out.ix_qk, dev, rows, detail::kQsaProjIndexQKN, DataType::FLOAT32, "out.ix_qk");

    const std::array<Buffer*, 5> out_bufs{
        out.q.buffer(), out.gate.buffer(), out.k.buffer(), out.v.buffer(), out.ix_qk.buffer()};
    for (std::size_t i = 0; i < out_bufs.size(); ++i) {
        if (out_bufs[i] == x.buffer()) {
            throw std::invalid_argument("qsa_proj: output tensor must not alias x");
        }
        for (std::size_t j = i + 1; j < out_bufs.size(); ++j) {
            if (out_bufs[i] == out_bufs[j]) {
                throw std::invalid_argument("qsa_proj: output tensors must not alias each other");
            }
        }
    }

    // Validate optional live_rows_table.
    if (live_rows_table.has_value()) {
        const Tensor& lt = *live_rows_table;
        if (lt.device() == nullptr || lt.device() != dev) {
            throw std::invalid_argument("qsa_proj: live_rows_table must be on the same device as x");
        }
        if (lt.dtype() != DataType::UINT32) {
            throw std::invalid_argument("qsa_proj: live_rows_table must be UINT32");
        }
        if (lt.layout() != Layout::ROW_MAJOR) {
            throw std::invalid_argument("qsa_proj: live_rows_table must have ROW_MAJOR layout");
        }
        if (lt.logical_volume() != 1U) {
            throw std::invalid_argument("qsa_proj: live_rows_table must have shape [1]");
        }
        if (!is_dram_interleaved(lt)) {
            throw std::invalid_argument("qsa_proj: live_rows_table must be DRAM INTERLEAVED");
        }
        for (Buffer* ob : out_bufs) {
            if (lt.buffer() == ob) {
                throw std::invalid_argument("qsa_proj: output tensor must not alias live_rows_table");
            }
        }
    }

    // Canonicalize and validate the 4 weight blocks.
    if (blocks.size() != detail::kQsaProjNumBlocks) {
        throw std::invalid_argument("qsa_proj: blocks must contain exactly 4 entries (QGate, K, V, IndexQK)");
    }
    std::array<const QsaProjBlock*, detail::kQsaProjNumBlocks> ordered{};
    for (const QsaProjBlock& blk : blocks) {
        const std::uint32_t idx = detail::qsa_proj_kind_index(blk.kind);
        if (ordered[idx] != nullptr) {
            throw std::invalid_argument(
                std::string("qsa_proj: duplicate block kind ") + detail::qsa_proj_kind_name(blk.kind));
        }
        if (blk.weight == nullptr) {
            throw std::invalid_argument(
                std::string("qsa_proj: null weight pointer for ") + detail::qsa_proj_kind_name(blk.kind));
        }
        ordered[idx] = &blk;
    }

    std::array<detail::QsaProjBlockInput, detail::kQsaProjNumBlocks> plan_inputs{};
    std::array<WeightFormat, detail::kQsaProjNumBlocks> formats{};
    std::array<MathFidelity, detail::kQsaProjNumBlocks> fidelities{};

    for (std::uint32_t b = 0; b < detail::kQsaProjNumBlocks; ++b) {
        const QsaProjBlock& blk = *ordered[b];
        const Tensor& w = *blk.weight;
        const char* bname = detail::qsa_proj_kind_name(blk.kind);
        if (w.device() == nullptr || w.device() != dev) {
            throw std::invalid_argument(std::string("qsa_proj: weight for ") + bname + " must be on the same device");
        }
        if (w.layout() != Layout::TILE) {
            throw std::invalid_argument(std::string("qsa_proj: weight for ") + bname + " must have TILE layout");
        }
        for (Buffer* ob : out_bufs) {
            if (w.buffer() == ob) {
                throw std::invalid_argument(std::string("qsa_proj: output tensor must not alias weight ") + bname);
            }
        }
        const WeightFormat wfmt =
            blk.weight_format.has_value() ? *blk.weight_format : detail::weight_format_from_dtype(w.dtype());
        if (blk.scales) {
            const auto& sc = *blk.scales;
            if (!sc.tensor_attributes || !sc.is_allocated() || sc.device() != dev || sc.buffer() == w.buffer() ||
                sc.buffer() == x.buffer() ||
                std::find(out_bufs.begin(), out_bufs.end(), sc.buffer()) != out_bufs.end()) {
                throw std::invalid_argument("qsa_proj: invalid scale placement or alias");
            }
        }
        if (wfmt == WeightFormat::Q8Code) {
            const auto tile = w.tensor_spec().tile();
            if (w.padded_shape() != w.logical_shape() || tile.get_tile_shape() != std::array{32U, 32U} ||
                tile.get_face_shape() != std::array{16U, 16U} || tile.get_transpose_within_face() ||
                tile.get_transpose_of_faces() || w.buffer()->page_size() != 1088U) {
                throw std::invalid_argument("qsa_proj: invalid Q8 code tile");
            }
        }

        const std::uint32_t expected_n = detail::qsa_proj_expected_n(blk.kind);
        const std::uint32_t expected_nt = expected_n / detail::kQsaProjTile;
        const std::uint32_t nt_per_bank = (expected_nt + info.banks - 1U) / info.banks;
        const MemoryConfig expected_mc =
            qsa_proj_weight_memory_config(blk.kind, detail::kQsaProjK, expected_n, info, *dev, cfg);
        if (w.memory_config() != expected_mc) {
            throw std::invalid_argument(
                std::string("qsa_proj: weight memory config for ") + bname +
                " does not match qsa_proj_weight_memory_config");
        }
        const auto& ws = w.logical_shape();
        validate_unit_batch_dims(ws, bname);
        if (ws[-2] != nt_per_bank * detail::kQsaProjTile || ws[-1] != info.banks * detail::kQsaProjK) {
            throw std::invalid_argument(
                std::string("qsa_proj: weight shape for ") + bname + " must be [..., nt_per_bank * 32, banks * 2048]");
        }

        plan_inputs[b] = detail::QsaProjBlockInput{
            .kind = blk.kind,
            .w_dtype = w.dtype(),
            .fidelity = blk.fidelity,
            .weight_format = wfmt,
            .scales = blk.scales ? &blk.scales->tensor_spec() : nullptr,
            .dram_grid = dev->dram_grid_size(),
        };
        formats[b] = wfmt;
        fidelities[b] = blk.fidelity;
    }

    // Validate planner constraints (L1 CB budget, blk_k, ring_depth, placement, device banks).
    if (m_tiles == 1U) {
        (void)detail::plan_qsa_proj_decode(info, cfg, x.dtype(), plan_inputs, live_rows_table.has_value());
    } else {
        (void)detail::plan_qsa_proj_prefill(m_tiles, info, cfg, x.dtype(), plan_inputs);
    }

    QsaProjDeviceOperation::operation_attributes_t attrs{
        .placement = cfg.placement,
        .blk_k = cfg.blk_k,
        .ring_depth = cfg.ring_depth,
        .m_tiles = m_tiles,
        .formats = formats,
        .fidelities = fidelities,
    };
    QsaProjDeviceOperation::tensor_args_t args{
        .x = x,
        .w_qgate = *ordered[0]->weight,
        .w_k = *ordered[1]->weight,
        .w_v = *ordered[2]->weight,
        .w_ix_qk = *ordered[3]->weight,
        .s_qgate = ordered[0]->scales,
        .s_k = ordered[1]->scales,
        .s_v = ordered[2]->scales,
        .out_q = out.q,
        .out_gate = out.gate,
        .out_k = out.k,
        .out_v = out.v,
        .out_ix_qk = out.ix_qk,
        .live_rows_table = (m_tiles == 1U) ? std::move(live_rows_table) : std::nullopt,
    };
    (void)ttnn::device_operation::launch<QsaProjDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
