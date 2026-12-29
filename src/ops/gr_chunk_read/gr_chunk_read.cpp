// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/gr_chunk_read.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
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
#include "ops/gr_chunk_read/gr_chunk_read_kernel_sources.hpp"
#include "ops/gr_chunk_read/plan.hpp"
#include "ops/gr_down/plan.hpp"
#include "ops/q8_code_matmul/q8_code_matmul_kernel_sources.hpp"
#include "ttiom/ops/gr_down.hpp"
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
        default: throw std::invalid_argument("gr_chunk_read: unsupported DataType");
    }
}

void validate_unit_batch_dims(const ttnn::Shape& s, const char* name) {
    if (s.rank() < 2) {
        throw std::invalid_argument(std::string("gr_chunk_read: ") + name + " must have rank >= 2");
    }
    for (std::size_t i = 0; i + 2 < s.rank(); ++i) {
        if (s[i] != 1) {
            throw std::invalid_argument(std::string("gr_chunk_read: ") + name + " leading batch dimensions must be 1");
        }
    }
}

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

bool is_interleaved(const Tensor& t) { return t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED; }

DenseStreamDeviceInfo gr_chunk_read_device_info(ttnn::MeshDevice& dev) {
    DenseStreamDeviceInfo info = dense_stream_device_info(dev);
    const std::uint64_t base = dev.allocator()->get_base_allocator_addr(HalMemType::L1);
    const std::uint64_t top =
        dev.lowest_occupied_compute_l1_address().value_or(base + dev.allocator()->get_bank_size(BufferType::L1));
    const std::uint64_t live_l1 = top > base ? top - base : 0ULL;
    info.l1_available_bytes = std::min(info.l1_available_bytes, live_l1);
    return info;
}

std::uint32_t pack_xy(const CoreCoord& phys) {
    return (static_cast<std::uint32_t>(phys.x) << 16U) | static_cast<std::uint32_t>(phys.y);
}

struct GrChunkReadDeviceOperation {
    struct operation_attributes_t {
        float eps = 1e-6f;
        bool zero_centred = true;
        bool emit_inject = true;
        bool emit_bf16 = true;
        bool emit_fp32 = false;
        MathFidelity fidelity = MathFidelity::HiFi4;
        std::optional<WeightFormat> down_weight_format = std::nullopt;
        std::optional<WeightFormat> up_weight_format = std::nullopt;
        std::uint32_t rows = 0;
        std::uint32_t n_down = 0;
        std::uint32_t streams_bufs = 2U;
    };

    struct tensor_args_t {
        const Tensor& streams;
        const Tensor& norm_weight;
        const Tensor& w_down;
        const Tensor& w_up;
        std::optional<Tensor> post_out;
        std::optional<Tensor> x_bf16_out;
        std::optional<Tensor> x_fp32_out;
        std::optional<Tensor> down_scales;
        std::optional<Tensor> up_scales;

        std::optional<ttnn::Shape> down_scale_shape() const {
            return down_scales ? std::optional(down_scales->logical_shape()) : std::nullopt;
        }
        std::optional<ttnn::Shape> up_scale_shape() const {
            return up_scales ? std::optional(up_scales->logical_shape()) : std::nullopt;
        }
    };

    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiGroup {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*out*/) {
            auto* dev = args.streams.device();
            const DenseStreamDeviceInfo info = gr_chunk_read_device_info(*dev);
            const GrChunkReadConfig cfg{
                .eps = attrs.eps,
                .zero_centred = attrs.zero_centred,
                .emit_inject = attrs.emit_inject,
                .emit_bf16 = attrs.emit_bf16,
                .emit_fp32 = attrs.emit_fp32,
                .fidelity = attrs.fidelity,
                .down_weight_format = attrs.down_weight_format,
                .up_weight_format = attrs.up_weight_format,
            };
            const detail::GrChunkReadPlan p = detail::plan_gr_chunk_read(
                attrs.rows,
                attrs.n_down,
                info,
                cfg,
                args.norm_weight.dtype(),
                args.w_down.dtype(),
                args.w_up.dtype(),
                args.down_scale_shape(),
                args.up_scale_shape());

            std::vector<CoreCoord> all_cores;
            all_cores.reserve(std::size_t{p.num_groups} * p.group_cores);
            for (const auto& grp : p.groups) {
                all_cores.insert(all_cores.end(), grp.begin(), grp.end());
            }
            const CoreRangeSet worker_crs = detail::cores_to_range_set(all_cores);

            constexpr std::uint32_t cb_streams = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_norm_w = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_norm_part = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_norm_recv = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_norm_s = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_norm_scale = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_xn = tt::CBIndex::c_6;
            constexpr std::uint32_t cb_xn_mix = tt::CBIndex::c_7;
            constexpr std::uint32_t cb_w_down = tt::CBIndex::c_8;
            constexpr std::uint32_t cb_down_part = tt::CBIndex::c_9;
            constexpr std::uint32_t cb_down_recv = tt::CBIndex::c_10;
            constexpr std::uint32_t cb_down_out = tt::CBIndex::c_11;
            constexpr std::uint32_t cb_act = tt::CBIndex::c_12;
            constexpr std::uint32_t cb_w_up = tt::CBIndex::c_13;
            constexpr std::uint32_t cb_up_part = tt::CBIndex::c_14;
            constexpr std::uint32_t cb_up_recv = tt::CBIndex::c_15;
            constexpr std::uint32_t cb_out_fp32 = tt::CBIndex::c_16;
            constexpr std::uint32_t cb_out_bf16 = tt::CBIndex::c_17;
            constexpr std::uint32_t cb_norm_w_raw = tt::CBIndex::c_18;
            constexpr std::uint32_t cb_q8_scale = tt::CBIndex::c_19;
            constexpr std::uint32_t cb_q8_down_raw = tt::CBIndex::c_20;
            constexpr std::uint32_t cb_q8_up_raw = tt::CBIndex::c_21;

            const bool down_q8 = (p.down_weight_format == WeightFormat::Q8Code);
            const bool up_q8 = (p.up_weight_format == WeightFormat::Q8Code);

            constexpr std::uint32_t sem_norm_recv = 0;
            constexpr std::uint32_t sem_norm_scale = 1;
            constexpr std::uint32_t sem_down_recv = 2;
            constexpr std::uint32_t sem_act_recv = 3;
            constexpr std::uint32_t sem_up_recv = 4;
            constexpr std::uint32_t sem_w_down = 5;
            constexpr std::uint32_t sem_w_up = 6;
            constexpr std::uint32_t sem_one = 7;

            constexpr std::uint32_t fp32_tile = 4096;
            constexpr std::uint32_t bf16_tile = 2048;
            const tt::DataFormat w_down_fmt = to_data_format(args.w_down.dtype());
            const std::uint32_t w_down_tile = detail::dense_stream_tile_bytes(args.w_down.dtype());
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

            add_cb(cb_streams, attrs.streams_bufs * p.tiles_per_core * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_norm_w, p.tiles_per_core * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            // Alias cb_norm_part (Stage 1a) and cb_down_out (Stage 2b) on one 4 KiB core-local buffer.
            desc.cbs.push_back(CBDescriptor{
                .total_size = fp32_tile,
                .core_ranges = worker_crs,
                .format_descriptors =
                    {
                        CBFormatDescriptor{
                            .buffer_index = static_cast<std::uint8_t>(cb_norm_part),
                            .data_format = tt::DataFormat::Float32,
                            .page_size = fp32_tile,
                            .tile = std::nullopt,
                            .face_geometry = std::nullopt},
                        CBFormatDescriptor{
                            .buffer_index = static_cast<std::uint8_t>(cb_down_out),
                            .data_format = tt::DataFormat::Float32,
                            .page_size = fp32_tile,
                            .tile = std::nullopt,
                            .face_geometry = std::nullopt},
                    },
                .remote_format_descriptors = {},
            });
            add_cb(cb_norm_recv, 4U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_norm_scale, fp32_tile, tt::DataFormat::Float32, fp32_tile);
            // Alias cb_xn (Stage 2 matmul), cb_xn_mix (Stage 3 SFPU), and cb_norm_w_raw (init-only before m loop)
            // on one 64 KiB core-local buffer.
            desc.cbs.push_back(CBDescriptor{
                .total_size = p.tiles_per_core * fp32_tile,
                .core_ranges = worker_crs,
                .format_descriptors =
                    {
                        CBFormatDescriptor{
                            .buffer_index = static_cast<std::uint8_t>(cb_xn),
                            .data_format = tt::DataFormat::Float32,
                            .page_size = fp32_tile,
                            .tile = std::nullopt,
                            .face_geometry = std::nullopt},
                        CBFormatDescriptor{
                            .buffer_index = static_cast<std::uint8_t>(cb_xn_mix),
                            .data_format = tt::DataFormat::Float32,
                            .page_size = fp32_tile,
                            .tile = std::nullopt,
                            .face_geometry = std::nullopt},
                        CBFormatDescriptor{
                            .buffer_index = static_cast<std::uint8_t>(cb_norm_w_raw),
                            .data_format = tt::DataFormat::Float32,
                            .page_size = fp32_tile,
                            .tile = std::nullopt,
                            .face_geometry = std::nullopt},
                    },
                .remote_format_descriptors = {},
            });
            add_cb(cb_w_down, p.nt_down * p.tiles_per_core * w_down_tile, w_down_fmt, w_down_tile);
            add_cb(cb_down_recv, p.group_cores * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_act, detail::kGrChunkReadLowrankTiles * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_w_up, p.tiles_per_core * detail::kGrChunkReadLowrankTiles * w_up_tile, w_up_fmt, w_up_tile);
            // Alias cb_norm_s (Stage 1b), cb_down_part (Stage 2a, 2x4-tile ring), and cb_up_part (Stage 3a, 2x4-tile
            // ring) on one 32 KiB core-local buffer.
            desc.cbs.push_back(CBDescriptor{
                .total_size = 8U * fp32_tile,
                .core_ranges = worker_crs,
                .format_descriptors =
                    {
                        CBFormatDescriptor{
                            .buffer_index = static_cast<std::uint8_t>(cb_up_part),
                            .data_format = tt::DataFormat::Float32,
                            .page_size = fp32_tile,
                            .tile = std::nullopt,
                            .face_geometry = std::nullopt},
                        CBFormatDescriptor{
                            .buffer_index = static_cast<std::uint8_t>(cb_down_part),
                            .data_format = tt::DataFormat::Float32,
                            .page_size = fp32_tile,
                            .tile = std::nullopt,
                            .face_geometry = std::nullopt},
                        CBFormatDescriptor{
                            .buffer_index = static_cast<std::uint8_t>(cb_norm_s),
                            .data_format = tt::DataFormat::Float32,
                            .page_size = fp32_tile,
                            .tile = std::nullopt,
                            .face_geometry = std::nullopt},
                    },
                .remote_format_descriptors = {},
            });
            add_cb(cb_up_recv, 16U * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            if (p.emit_fp32) {
                add_cb(cb_out_fp32, 2U * p.out_tiles_per_core * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            }
            if (p.emit_bf16) {
                add_cb(cb_out_bf16, 2U * p.out_tiles_per_core * bf16_tile, tt::DataFormat::Float16_b, bf16_tile);
            }
            if (down_q8 || up_q8) {
                add_cb(
                    cb_q8_scale, detail::kGrChunkReadQ8ScaleRingTiles * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            }
            if (down_q8) {
                add_cb(cb_q8_down_raw, p.nt_down * p.tiles_per_core * 64U, tt::DataFormat::UInt16, 64U);
            }
            if (up_q8) {
                add_cb(
                    cb_q8_up_raw,
                    p.tiles_per_core * detail::kGrChunkReadLowrankTiles * 64U,
                    tt::DataFormat::UInt16,
                    64U);
            }

            for (std::uint32_t sid :
                 {sem_norm_recv, sem_norm_scale, sem_down_recv, sem_act_recv, sem_up_recv, sem_w_down, sem_w_up}) {
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = sid, .core_ranges = worker_crs, .initial_value = 0});
            }
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_one, .core_ranges = worker_crs, .initial_value = 1});

            // NCRISC (NOC_0): pinned weight reader + double-buffered streams DRAM reader (+ Q8 scales).
            KernelDescriptor reader;
            std::string reader_prefix;
            if (down_q8) {
                reader_prefix += "#define GR_DOWN_Q8 1\n";
            }
            if (up_q8) {
                reader_prefix += "#define GR_UP_Q8 1\n";
            }
            if (down_q8 || up_q8) {
                reader_prefix += q8_code_matmul_kernels::scale_read_helper;
            }
            reader.kernel_source = reader_prefix + gr_chunk_read_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {
                cb_streams,
                cb_norm_w_raw,
                cb_w_down,
                cb_w_up,
                p.norm_weight_bf16 ? 1U : 0U,
                p.nt_down,
                p.kt_per_bank,
                p.tiles_per_core,
                w_down_tile,
                detail::kGrChunkReadLowrankTiles,
                w_up_tile,
                cb_q8_scale,
                cb_q8_down_raw,
                cb_q8_up_raw,
                p.zero_centred ? 1U : 0U,
                p.num_groups,
                sem_w_down,
                sem_w_up,
            };
            TensorAccessorArgs(*args.norm_weight.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.streams.buffer()).append_to(reader.compile_time_args);
            reader.config = ReaderConfigDescriptor{};

            // Common runtime args for reader: for each cid (0..15), physical coords of groups[0..num_groups-1][cid].
            reader.common_runtime_args.reserve(std::size_t{p.group_cores} * p.num_groups);
            for (std::uint32_t cid = 0; cid < p.group_cores; ++cid) {
                for (std::uint32_t g = 0; g < p.num_groups; ++g) {
                    reader.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(p.groups[g][cid])));
                }
            }

            // BRISC (NOC_1): 3-stage inter-core NoC + DRAM output writer.
            KernelDescriptor writer;
            writer.kernel_source = gr_chunk_read_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_norm_part,
                cb_norm_recv,
                cb_norm_s,
                cb_norm_scale,
                cb_down_part,
                cb_down_recv,
                cb_down_out,
                cb_act,
                cb_up_part,
                cb_up_recv,
                cb_out_fp32,
                cb_out_bf16,
                p.nt_down,
                p.emit_inject ? 1U : 0U,
                p.emit_fp32 ? 1U : 0U,
                p.emit_bf16 ? 1U : 0U,
                sem_norm_recv,
                sem_norm_scale,
                sem_down_recv,
                sem_act_recv,
                sem_up_recv,
                sem_one,
            };
            TensorAccessorArgs(args.post_out ? *args.post_out->buffer() : *args.streams.buffer())
                .append_to(writer.compile_time_args);
            TensorAccessorArgs(args.x_fp32_out ? *args.x_fp32_out->buffer() : *args.streams.buffer())
                .append_to(writer.compile_time_args);
            TensorAccessorArgs(args.x_bf16_out ? *args.x_bf16_out->buffer() : *args.streams.buffer())
                .append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            writer.common_runtime_args.reserve(std::size_t{p.num_groups} * p.group_cores);
            for (std::uint32_t g = 0; g < p.num_groups; ++g) {
                for (std::uint32_t cid = 0; cid < p.group_cores; ++cid) {
                    writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(p.groups[g][cid])));
                }
            }

            // TRISC: BlockNorm + GrDown + GrUpMix compute kernel.
            KernelDescriptor compute;
            std::string compute_prefix;
            if (down_q8) {
                compute_prefix += "#define GR_DOWN_Q8 1\n";
            }
            if (up_q8) {
                compute_prefix += "#define GR_UP_Q8 1\n";
            }
            if (down_q8 || up_q8) {
                compute_prefix += q8_code_matmul_kernels::scale_apply_helper;
            }
            compute.kernel_source = compute_prefix + gr_chunk_read_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_streams,
                cb_norm_w,
                cb_norm_part,
                cb_norm_recv,
                cb_norm_s,
                cb_norm_scale,
                cb_xn,
                cb_xn_mix,
                cb_w_down,
                cb_down_part,
                cb_down_recv,
                cb_down_out,
                cb_act,
                cb_w_up,
                cb_up_part,
                cb_up_recv,
                cb_out_fp32,
                cb_out_bf16,
                p.nt_down,
                std::bit_cast<std::uint32_t>(p.eps),
                p.emit_fp32 ? 1U : 0U,
                p.emit_bf16 ? 1U : 0U,
                cb_q8_scale,
                cb_norm_w_raw,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = p.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_streams] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_norm_w] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_norm_w_raw] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_norm_recv] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_norm_scale] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_xn_mix] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_down_recv] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_up_recv] = UnpackToDestMode::UnpackToDestFp32;
            if (down_q8 || up_q8) {
                cc.unpack_to_dest_mode[cb_q8_scale] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = cc;

            for (std::uint32_t g = 0; g < p.num_groups; ++g) {
                const std::uint32_t m_start = p.group_m_start[g];
                const std::uint32_t m_count = p.group_m_count[g];
                const std::uint32_t cra_base = g * p.group_cores;

                // Disjoint 4-core stream multicast boxes (NOC_1: start = max, end = min).
                std::array<std::uint32_t, 4> st_mc_ok{};
                std::array<std::uint32_t, 4> st_mc_start{};
                std::array<std::uint32_t, 4> st_mc_end{};
                for (std::uint32_t s = 0; s < 4U; ++s) {
                    CoreCoord lmin = p.groups[g][s * 4U];
                    CoreCoord lmax = lmin;
                    for (std::uint32_t p_i = 1U; p_i < 4U; ++p_i) {
                        const CoreCoord lc = p.groups[g][s * 4U + p_i];
                        lmin.x = std::min(lmin.x, lc.x);
                        lmin.y = std::min(lmin.y, lc.y);
                        lmax.x = std::max(lmax.x, lc.x);
                        lmax.y = std::max(lmax.y, lc.y);
                    }
                    st_mc_ok[s] = ((lmax.x - lmin.x + 1U) * (lmax.y - lmin.y + 1U) == 4U) ? 1U : 0U;
                    st_mc_start[s] = pack_xy(dev->worker_core_from_logical_core(lmax));
                    st_mc_end[s] = pack_xy(dev->worker_core_from_logical_core(lmin));
                }

                for (std::uint32_t cid = 0; cid < p.group_cores; ++cid) {
                    const CoreCoord c = p.groups[g][cid];
                    reader.emplace_runtime_args(
                        c,
                        {args.streams.buffer(),
                         args.norm_weight.buffer(),
                         args.w_down.buffer(),
                         args.w_up.buffer(),
                         p.core_bank[cid],
                         p.core_k_start[cid],
                         p.core_bank_k_start[cid],
                         m_start,
                         m_count,
                         args.down_scales ? args.down_scales->buffer() : args.w_down.buffer(),
                         args.up_scales ? args.up_scales->buffer() : args.w_up.buffer(),
                         g,
                         cid});

                    std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                    w_args.emplace_back(args.post_out ? args.post_out->buffer() : args.streams.buffer());
                    w_args.emplace_back(args.x_fp32_out ? args.x_fp32_out->buffer() : args.streams.buffer());
                    w_args.emplace_back(args.x_bf16_out ? args.x_bf16_out->buffer() : args.streams.buffer());
                    w_args.emplace_back(cid);
                    w_args.emplace_back(m_start);
                    w_args.emplace_back(m_count);
                    w_args.emplace_back(cra_base);
                    w_args.emplace_back(st_mc_ok[cid / 4U]);
                    w_args.emplace_back(st_mc_start[cid / 4U]);
                    w_args.emplace_back(st_mc_end[cid / 4U]);
                    writer.emplace_runtime_args(c, std::move(w_args));

                    compute.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{cid, m_count});
                }
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }
    };

    using program_factory_t = std::variant<MultiGroup>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiGroup{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        auto* dev = args.streams.device();
        if (dev == nullptr || args.norm_weight.device() != dev || args.w_down.device() != dev ||
            args.w_up.device() != dev) {
            throw std::invalid_argument("gr_chunk_read: streams, norm_weight, w_down, and w_up must be on one device");
        }
        if (attrs.emit_inject != args.post_out.has_value()) {
            throw std::invalid_argument("gr_chunk_read: post_out presence must match cfg.emit_inject");
        }
        if (attrs.emit_bf16 != args.x_bf16_out.has_value()) {
            throw std::invalid_argument("gr_chunk_read: x_bf16_out presence must match cfg.emit_bf16");
        }
        if (attrs.emit_fp32 != args.x_fp32_out.has_value()) {
            throw std::invalid_argument("gr_chunk_read: x_fp32_out presence must match cfg.emit_fp32");
        }

        if (args.streams.layout() != Layout::TILE || args.norm_weight.layout() != Layout::TILE ||
            args.w_down.layout() != Layout::TILE || args.w_up.layout() != Layout::TILE) {
            throw std::invalid_argument("gr_chunk_read: streams, norm_weight, w_down, and w_up must have TILE layout");
        }
        if (args.streams.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("gr_chunk_read: streams dtype must be FLOAT32");
        }
        if (!is_dram_interleaved(args.streams)) {
            throw std::invalid_argument("gr_chunk_read: streams must be DRAM INTERLEAVED");
        }
        if (!is_interleaved(args.norm_weight)) {
            throw std::invalid_argument("gr_chunk_read: norm_weight must be INTERLEAVED");
        }

        const auto& s_shape = args.streams.logical_shape();
        validate_unit_batch_dims(s_shape, "streams");
        if (s_shape[-1] != detail::kGrChunkReadWide) {
            throw std::invalid_argument("gr_chunk_read: streams width must be 8192");
        }

        const auto& nw_shape = args.norm_weight.logical_shape();
        validate_unit_batch_dims(nw_shape, "norm_weight");
        if ((nw_shape[-2] != 1U && nw_shape[-2] != detail::kGrChunkReadTile) ||
            nw_shape[-1] != detail::kGrChunkReadWide) {
            throw std::invalid_argument("gr_chunk_read: norm_weight shape must be [..., 1|32, 8192]");
        }

        const DenseStreamDeviceInfo static_info = dense_stream_device_info(*dev);
        const DenseStreamDeviceInfo live_info = gr_chunk_read_device_info(*dev);
        const GrChunkReadConfig cfg{
            .eps = attrs.eps,
            .zero_centred = attrs.zero_centred,
            .emit_inject = attrs.emit_inject,
            .emit_bf16 = attrs.emit_bf16,
            .emit_fp32 = attrs.emit_fp32,
            .fidelity = attrs.fidelity,
            .down_weight_format = attrs.down_weight_format,
            .up_weight_format = attrs.up_weight_format,
        };
        const detail::GrChunkReadPlan plan = detail::plan_gr_chunk_read(
            attrs.rows,
            attrs.n_down,
            live_info,
            cfg,
            args.norm_weight.dtype(),
            args.w_down.dtype(),
            args.w_up.dtype(),
            args.down_scale_shape(),
            args.up_scale_shape());
        if (attrs.streams_bufs > plan.streams_bufs) {
            throw std::invalid_argument("gr_chunk_read: requested streams_bufs exceeds live L1 headroom");
        }

        // Validate w_down layout, memory config, and optional Q8 down_scales.
        const auto& wd_shape = args.w_down.logical_shape();
        validate_unit_batch_dims(wd_shape, "w_down");
        if (wd_shape[-2] != plan.n_down || wd_shape[-1] != detail::kGrChunkReadWide) {
            throw std::invalid_argument("gr_chunk_read: w_down shape must be [..., 256|288, 8192]");
        }
        const MemoryConfig expected_wd_mc =
            gr_down_weight_memory_config(detail::kGrChunkReadWide, plan.n_down, args.w_down.dtype(), *dev);
        if (args.w_down.memory_config() != expected_wd_mc) {
            throw std::invalid_argument("gr_chunk_read: w_down memory config must match gr_down_weight_memory_config");
        }
        if (args.down_scales) {
            const auto& sc = *args.down_scales;
            const auto& code = args.w_down;
            const MemoryConfig expected_sc_mc =
                gr_down_scale_memory_config(detail::kGrChunkReadWide, plan.n_down, *dev);
            const TensorSpec expected_sc_spec(
                ttnn::Shape({1, 1, plan.nt_down, detail::kGrChunkReadWide}),
                TensorLayout(ttnn::DataType::UINT16, PageConfig(Layout::ROW_MAJOR), expected_sc_mc));
            auto aliases = [&](const std::optional<Tensor>& t) { return t && t->buffer() == sc.buffer(); };
            if (!sc.is_allocated() || sc.device() != dev || sc.tensor_spec() != expected_sc_spec ||
                !code.is_allocated() || wd_shape != ttnn::Shape({1, 1, plan.n_down, detail::kGrChunkReadWide}) ||
                code.padded_shape() != wd_shape || sc.buffer() == args.streams.buffer() ||
                sc.buffer() == args.norm_weight.buffer() || sc.buffer() == code.buffer() ||
                sc.buffer() == args.w_up.buffer() || aliases(args.post_out) || aliases(args.x_bf16_out) ||
                aliases(args.x_fp32_out) || aliases(args.up_scales)) {
                throw std::invalid_argument("gr_chunk_read: invalid Q8 down_scales or w_down code pair");
            }
            const auto tile = code.tensor_spec().tile();
            if (tile.get_tile_shape() != std::array{kQ8CodeTile, kQ8CodeTile} ||
                tile.get_face_shape() != std::array{16U, 16U} || tile.get_transpose_within_face() ||
                tile.get_transpose_of_faces() || code.buffer()->page_size() != kQ8CodeTileBytes) {
                throw std::invalid_argument(
                    "gr_chunk_read: Q8 w_down requires untransposed 32x32 tiles with 16x16 faces and 1088-byte pages");
            }
        }

        // Validate w_up layout, memory config, and optional Q8 up_scales (BankLocalNMajor [1, 1, 1024, 2048]).
        DenseStreamConfig ds_cfg;
        ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
        ds_cfg.placement = DenseStreamPlacement::Direct16c;
        ds_cfg.fidelity = attrs.fidelity;
        ds_cfg.weight_format = attrs.up_weight_format;
        const DenseStreamPlan ds_plan = plan_dense_stream(
            detail::kGrChunkReadLowrank,
            detail::kGrChunkReadWide,
            static_info,
            ds_cfg,
            ttnn::DataType::FLOAT32,
            args.w_up.dtype(),
            ttnn::DataType::FLOAT32);
        if (args.w_up.memory_config() != weight_memory_config(ds_plan, *dev)) {
            throw std::invalid_argument(
                "gr_chunk_read: w_up memory config must match BankLocalNMajor weight_memory_config");
        }
        const auto& wu_shape = args.w_up.logical_shape();
        validate_unit_batch_dims(wu_shape, "w_up");
        if (wu_shape[-2] != ds_plan.nt_per_bank * detail::kGrChunkReadTile ||
            wu_shape[-1] != ds_plan.banks * ds_plan.k) {
            throw std::invalid_argument("gr_chunk_read: w_up shape must be [..., 1024, 2048]");
        }
        if (args.up_scales) {
            const auto& sc = *args.up_scales;
            const Tile code_tile = args.w_up.tensor_spec().tile();
            if (code_tile.get_transpose_within_face() || code_tile.get_transpose_of_faces()) {
                throw std::invalid_argument("gr_chunk_read: Q8 w_up code tiles must be untransposed");
            }
            Q8CodeMatmulPlan pair;
            pair.geometry = q8_code_geometry(detail::kGrChunkReadLowrank, detail::kGrChunkReadWide, static_info.banks);
            auto aliases = [&](const std::optional<Tensor>& t) { return t && t->buffer() == sc.buffer(); };
            if (!sc.is_allocated() || sc.device() != dev || sc.layout() != Layout::ROW_MAJOR ||
                sc.dtype() != ttnn::DataType::UINT16 || sc.padded_shape() != sc.logical_shape() ||
                sc.memory_config() != q8_code_scale_memory_config(pair, *dev) ||
                sc.buffer()->aligned_page_size() != pair.geometry.kt * kQ8ScaleStripBytes ||
                sc.buffer()->size() != pair.geometry.padded_scale_bytes || !args.w_up.is_allocated() ||
                wu_shape != ttnn::Shape({1, 1, 1024, 2048}) || args.w_up.padded_shape() != wu_shape ||
                args.w_up.buffer()->aligned_page_size() != kQ8CodeTileBytes ||
                args.w_up.buffer()->size() != pair.geometry.padded_code_bytes || sc.buffer() == args.w_up.buffer() ||
                sc.buffer() == args.w_down.buffer() || sc.buffer() == args.streams.buffer() ||
                sc.buffer() == args.norm_weight.buffer() || aliases(args.post_out) || aliases(args.x_bf16_out) ||
                aliases(args.x_fp32_out) || aliases(args.down_scales)) {
                throw std::invalid_argument("gr_chunk_read: invalid Q8 up_scales or w_up code pair");
            }
        }

        // Validate outputs & aliasing.
        auto check_no_alias_inputs = [&](const Tensor& out, const char* name) {
            if (out.buffer() == args.streams.buffer() || out.buffer() == args.norm_weight.buffer() ||
                out.buffer() == args.w_down.buffer() || out.buffer() == args.w_up.buffer()) {
                throw std::invalid_argument(std::string("gr_chunk_read: ") + name + " must not alias inputs");
            }
        };

        if (args.post_out.has_value()) {
            const Tensor& post = *args.post_out;
            if (post.device() != dev || post.layout() != Layout::TILE || post.dtype() != ttnn::DataType::FLOAT32 ||
                !is_dram_interleaved(post)) {
                throw std::invalid_argument(
                    "gr_chunk_read: post_out must be FLOAT32 TILE DRAM INTERLEAVED on the same device");
            }
            check_no_alias_inputs(post, "post_out");
            const auto& ps = post.logical_shape();
            validate_unit_batch_dims(ps, "post_out");
            if (ps[-2] != plan.rows || ps[-1] != detail::kGrChunkReadTile) {
                throw std::invalid_argument("gr_chunk_read: post_out shape must be [..., R, 32]");
            }
        }

        auto check_x_out = [&](const Tensor& t, ttnn::DataType expected_dt, const char* name) {
            if (t.device() != dev || t.layout() != Layout::TILE || t.dtype() != expected_dt ||
                !is_dram_interleaved(t)) {
                throw std::invalid_argument(
                    std::string("gr_chunk_read: ") + name + " must be TILE DRAM INTERLEAVED with matching dtype");
            }
            check_no_alias_inputs(t, name);
            const auto& s = t.logical_shape();
            validate_unit_batch_dims(s, name);
            if (s[-2] != plan.rows || s[-1] != detail::kGrChunkReadHidden) {
                throw std::invalid_argument(std::string("gr_chunk_read: ") + name + " shape must be [..., R, 2048]");
            }
        };

        if (args.x_bf16_out.has_value()) {
            check_x_out(*args.x_bf16_out, ttnn::DataType::BFLOAT16, "x_bf16_out");
        }
        if (args.x_fp32_out.has_value()) {
            check_x_out(*args.x_fp32_out, ttnn::DataType::FLOAT32, "x_fp32_out");
        }
        if (args.post_out && args.x_bf16_out && args.post_out->buffer() == args.x_bf16_out->buffer()) {
            throw std::invalid_argument("gr_chunk_read: post_out must not alias x_bf16_out");
        }
        if (args.post_out && args.x_fp32_out && args.post_out->buffer() == args.x_fp32_out->buffer()) {
            throw std::invalid_argument("gr_chunk_read: post_out must not alias x_fp32_out");
        }
        if (args.x_bf16_out && args.x_fp32_out && args.x_bf16_out->buffer() == args.x_fp32_out->buffer()) {
            throw std::invalid_argument("gr_chunk_read: x_bf16_out must not alias x_fp32_out");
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
        const auto opt_spec = [](const std::optional<Tensor>& t) -> std::optional<TensorSpec> {
            return t.has_value() ? std::optional<TensorSpec>(t->tensor_spec()) : std::nullopt;
        };
        return ttsl::hash::hash_objects_with_default_seed(
            std::bit_cast<std::uint32_t>(attrs.eps),
            attrs.zero_centred,
            attrs.emit_inject,
            attrs.emit_bf16,
            attrs.emit_fp32,
            attrs.fidelity,
            attrs.down_weight_format,
            attrs.up_weight_format,
            attrs.rows,
            attrs.n_down,
            attrs.streams_bufs,
            args.streams.tensor_spec(),
            args.norm_weight.tensor_spec(),
            args.w_down.tensor_spec(),
            args.w_up.tensor_spec(),
            opt_spec(args.post_out),
            opt_spec(args.x_bf16_out),
            opt_spec(args.x_fp32_out),
            opt_spec(args.down_scales),
            opt_spec(args.up_scales));
    }
};

}  // namespace

void gr_chunk_read(
    const ttnn::Tensor& streams,
    const ttnn::Tensor& norm_weight,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& w_up,
    std::optional<ttnn::Tensor> post_out,
    std::optional<ttnn::Tensor> x_bf16_out,
    std::optional<ttnn::Tensor> x_fp32_out,
    const GrChunkReadConfig& cfg,
    std::optional<ttnn::Tensor> down_scales,
    std::optional<ttnn::Tensor> up_scales) {
    if (!cfg.emit_bf16 && !cfg.emit_fp32) {
        throw std::invalid_argument("gr_chunk_read: at least one of emit_bf16 or emit_fp32 must be true");
    }
    const auto& s_shape = streams.logical_shape();
    const std::uint32_t rows = s_shape.rank() >= 2 ? s_shape[-2] : 0U;
    const auto& wd_shape = w_down.logical_shape();
    const std::uint32_t n_down = wd_shape.rank() >= 2 ? wd_shape[-2] : 0U;
    std::uint32_t streams_bufs = 2U;
    const std::uint32_t expected_n_down = cfg.emit_inject ? detail::kGrChunkReadInjectN : detail::kGrChunkReadLowrank;
    const bool valid_rows = rows > detail::kGrChunkReadTile && rows % detail::kGrChunkReadTile == 0U;
    const bool valid_nw_dtype =
        norm_weight.dtype() == ttnn::DataType::BFLOAT16 || norm_weight.dtype() == ttnn::DataType::FLOAT32;
    if (auto* dev = streams.device(); dev != nullptr && valid_rows && n_down == expected_n_down && valid_nw_dtype) {
        const DenseStreamDeviceInfo live_info = gr_chunk_read_device_info(*dev);
        const auto ds = down_scales ? std::optional(down_scales->logical_shape()) : std::nullopt;
        const auto us = up_scales ? std::optional(up_scales->logical_shape()) : std::nullopt;
        streams_bufs = detail::plan_gr_chunk_read(
                           rows, n_down, live_info, cfg, norm_weight.dtype(), w_down.dtype(), w_up.dtype(), ds, us)
                           .streams_bufs;
    }
    (void)ttnn::device_operation::launch<GrChunkReadDeviceOperation>(
        GrChunkReadDeviceOperation::operation_attributes_t{
            .eps = cfg.eps,
            .zero_centred = cfg.zero_centred,
            .emit_inject = cfg.emit_inject,
            .emit_bf16 = cfg.emit_bf16,
            .emit_fp32 = cfg.emit_fp32,
            .fidelity = cfg.fidelity,
            .down_weight_format = cfg.down_weight_format,
            .up_weight_format = cfg.up_weight_format,
            .rows = rows,
            .n_down = n_down,
            .streams_bufs = streams_bufs,
        },
        GrChunkReadDeviceOperation::tensor_args_t{
            .streams = streams,
            .norm_weight = norm_weight,
            .w_down = w_down,
            .w_up = w_up,
            .post_out = std::move(post_out),
            .x_bf16_out = std::move(x_bf16_out),
            .x_fp32_out = std::move(x_fp32_out),
            .down_scales = std::move(down_scales),
            .up_scales = std::move(up_scales),
        });
}

}  // namespace ttiom::ops
