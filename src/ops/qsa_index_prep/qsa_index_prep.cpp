// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/qsa_index_prep.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/qsa_index_prep/plan.hpp"
#include "ops/qsa_index_prep/qsa_index_prep_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

detail::QsaTensorMeta meta_of(const Tensor& t) {
    detail::QsaTensorMeta m;
    const auto& s = t.logical_shape();
    m.shape.reserve(s.rank());
    for (std::uint32_t i = 0; i < s.rank(); ++i) {
        m.shape.push_back(s[i]);
    }
    m.dtype = t.dtype();
    m.layout = t.layout();
    m.buffer_type = t.memory_config().buffer_type();
    m.memory_layout = t.memory_config().memory_layout();
    auto* dev = t.device();
    m.device_id = reinterpret_cast<std::uintptr_t>(dev);
    m.buffer_id = (dev != nullptr && t.buffer() != nullptr) ? reinterpret_cast<std::uintptr_t>(t.buffer()) : 0U;
    return m;
}

CoreRangeSet make_crs(std::span<const CoreCoord> cores) {
    std::set<CoreRange> ranges;
    for (const CoreCoord& c : cores) {
        ranges.emplace(c, c);
    }
    return CoreRangeSet(ranges).merge_ranges();
}

std::uint32_t align_up(std::uint32_t n, std::uint32_t a) { return (n + a - 1U) & ~(a - 1U); }

struct QsaIndexPrepDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t eps_bits = std::bit_cast<std::uint32_t>(1e-6f);
        bool round_mean_bf16 = false;
    };

    struct tensor_args_t {
        const Tensor& ix_qk;
        const Tensor& ix_q_norm;
        const Tensor& ix_k_norm;
        const Tensor& cos_hi;
        const Tensor& sin_hi;
        const Tensor& cos_lo;
        const Tensor& sin_lo;
        const Tensor& positions;
        const Tensor& pool_positions;
        const Tensor& pool_sources;
        const Tensor& pooled_rows;
        const Tensor& tail_rows;
        const Tensor& ix_q16_out;
        const Tensor& tail_state;
        const Tensor& pooled_state;
        std::optional<Tensor> live_rows_table;
    };

    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    static detail::QsaIndexPrepPlan build_plan(const operation_attributes_t& attrs, const tensor_args_t& args) {
        detail::QsaIndexPrepInputMeta meta{
            .ix_qk = meta_of(args.ix_qk),
            .ix_q_norm = meta_of(args.ix_q_norm),
            .ix_k_norm = meta_of(args.ix_k_norm),
            .cos_hi = meta_of(args.cos_hi),
            .sin_hi = meta_of(args.sin_hi),
            .cos_lo = meta_of(args.cos_lo),
            .sin_lo = meta_of(args.sin_lo),
            .positions = meta_of(args.positions),
            .pool_positions = meta_of(args.pool_positions),
            .pool_sources = meta_of(args.pool_sources),
            .pooled_rows = meta_of(args.pooled_rows),
            .tail_rows = meta_of(args.tail_rows),
            .ix_q16_out = meta_of(args.ix_q16_out),
            .tail_state = meta_of(args.tail_state),
            .pooled_state = meta_of(args.pooled_state),
            .live_rows_table = args.live_rows_table
                                   ? std::optional<detail::QsaTensorMeta>(meta_of(*args.live_rows_table))
                                   : std::nullopt,
        };
        if (args.ix_qk.device() != nullptr) {
            const CoreCoord grid = args.ix_qk.device()->compute_with_storage_grid_size();
            meta.grid_x = static_cast<std::uint32_t>(grid.x);
            meta.grid_y = static_cast<std::uint32_t>(grid.y);
        }
        return detail::validate_qsa_index_prep(
            meta,
            QsaIndexPrepConfig{
                .eps = std::bit_cast<float>(attrs.eps_bits),
                .round_mean_bf16 = attrs.round_mean_bf16,
            });
    }

    struct MultiCore {
        static constexpr KernelHandle kQReaderKernel = 0;
        static constexpr KernelHandle kQWriterKernel = 1;
        static constexpr KernelHandle kQComputeKernel = 2;
        static constexpr KernelHandle kKReaderKernel = 3;
        static constexpr KernelHandle kKWriterKernel = 4;
        static constexpr KernelHandle kKComputeKernel = 5;

        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*out*/) {
            const detail::QsaIndexPrepPlan p = build_plan(attrs, args);
            const CoreRangeSet q_crs = make_crs(p.q_cores);
            const CoreRangeSet k_crs(CoreRange(p.k_core, p.k_core));
            std::array<CoreCoord, detail::kQsaIndexPrepCores> all_cores{
                p.q_cores[0], p.q_cores[1], p.q_cores[2], p.q_cores[3], p.k_core};
            const CoreRangeSet all_crs = make_crs(all_cores);

            // Shared CB indices across Q and K cores.
            constexpr std::uint32_t cb_x = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_wraw_or_kmean = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_w = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_cos_hi = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_cos_lo = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_sin_hi = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_sin_lo = tt::CBIndex::c_6;
            constexpr std::uint32_t cb_scale = tt::CBIndex::c_7;
            constexpr std::uint32_t cb_ctrl = tt::CBIndex::c_8;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;

            // Q-only CB indices.
            constexpr std::uint32_t cb_pos_scratch = tt::CBIndex::c_9;
            constexpr std::uint32_t cb_rope_raw = tt::CBIndex::c_10;
            constexpr std::uint32_t cb_live_brisc = tt::CBIndex::c_11;

            // K-only CB indices.
            constexpr std::uint32_t cb_k_raw_tiles = tt::CBIndex::c_9;
            constexpr std::uint32_t cb_k_wraw = tt::CBIndex::c_10;
            constexpr std::uint32_t cb_k_rope_raw = tt::CBIndex::c_11;
            constexpr std::uint32_t cb_k_meta = tt::CBIndex::c_12;
            constexpr std::uint32_t cb_k_tail_staging = tt::CBIndex::c_13;
            constexpr std::uint32_t cb_tail_handoff = tt::CBIndex::c_14;
            constexpr std::uint32_t cb_pooled_scratch = tt::CBIndex::c_15;

            using Cb = detail::QsaIndexPrepCbBytes;

            ProgramDescriptor desc;
            auto add_cb = [&](const CoreRangeSet& crs,
                              std::uint32_t idx,
                              tt::DataFormat fmt,
                              std::uint32_t total_bytes,
                              std::uint32_t page) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = total_bytes,
                    .core_ranges = crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(idx),
                        .data_format = fmt,
                        .page_size = page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            };

            // Common CBs on all 5 cores.
            add_cb(all_crs, cb_w, tt::DataFormat::Float32, Cb::kW, Cb::kFp32Tile);
            add_cb(all_crs, cb_cos_hi, tt::DataFormat::Float32, Cb::kCosHi, Cb::kFp32Tile);
            add_cb(all_crs, cb_cos_lo, tt::DataFormat::Float32, Cb::kCosLo, Cb::kFp32Tile);
            add_cb(all_crs, cb_sin_hi, tt::DataFormat::Float32, Cb::kSinHi, Cb::kFp32Tile);
            add_cb(all_crs, cb_sin_lo, tt::DataFormat::Float32, Cb::kSinLo, Cb::kFp32Tile);
            add_cb(all_crs, cb_scale, tt::DataFormat::Float32, Cb::kScale, Cb::kFp32Tile);
            add_cb(all_crs, cb_ctrl, tt::DataFormat::RawUInt32, Cb::kCtrl, Cb::kCtrl);
            add_cb(all_crs, cb_out, tt::DataFormat::Float16_b, Cb::kOut, Cb::kBf16Tile);

            // Q-only CBs.
            add_cb(q_crs, cb_x, tt::DataFormat::Float32, Cb::kQX, Cb::kFp32Tile);
            add_cb(q_crs, cb_wraw_or_kmean, tt::DataFormat::Float16_b, Cb::kQWRaw, Cb::kBf16Tile);
            add_cb(q_crs, cb_pos_scratch, tt::DataFormat::RawUInt32, Cb::kQPosScratch, Cb::kQPosScratch);
            add_cb(q_crs, cb_rope_raw, tt::DataFormat::RawUInt32, Cb::kQRopeRaw, Cb::kQRopeRaw);
            if (p.has_live_rows) {
                add_cb(q_crs, cb_live_brisc, tt::DataFormat::RawUInt32, Cb::kQLiveBrisc, Cb::kQLiveBrisc);
            }

            // K-only CBs.
            add_cb(k_crs, cb_x, tt::DataFormat::Float32, Cb::kKX, Cb::kFp32Tile);
            add_cb(k_crs, cb_wraw_or_kmean, tt::DataFormat::Float32, Cb::kKMean, Cb::kFp32Tile);
            add_cb(k_crs, cb_k_raw_tiles, tt::DataFormat::Float32, Cb::kKRawTiles, Cb::kFp32Tile);
            add_cb(k_crs, cb_k_wraw, tt::DataFormat::Float16_b, Cb::kKWRaw, Cb::kBf16Tile);
            add_cb(k_crs, cb_k_rope_raw, tt::DataFormat::RawUInt32, Cb::kKRopeRaw, Cb::kKRopeRaw);
            add_cb(k_crs, cb_k_meta, tt::DataFormat::RawUInt32, Cb::kKMeta, Cb::kKMeta);
            add_cb(k_crs, cb_k_tail_staging, tt::DataFormat::RawUInt32, Cb::kKTailStaging, Cb::kKTailStaging);
            add_cb(k_crs, cb_tail_handoff, tt::DataFormat::RawUInt32, Cb::kKTailHandoff, Cb::kKTailHandoff);
            add_cb(k_crs, cb_pooled_scratch, tt::DataFormat::RawUInt32, Cb::kKPooledScratch, Cb::kKPooledScratch);

            const bool live_is_dram =
                p.has_live_rows && args.live_rows_table->memory_config().buffer_type() == BufferType::DRAM;
            const Buffer& fallback_buf = *args.ix_qk.buffer();
            const Buffer& live_buf = p.has_live_rows ? *args.live_rows_table->buffer() : fallback_buf;
            const std::variant<std::uint32_t, Buffer*> live_arg =
                p.has_live_rows ? std::variant<std::uint32_t, Buffer*>(args.live_rows_table->buffer())
                                : std::variant<std::uint32_t, Buffer*>(std::uint32_t{0});

            const std::uint32_t pos_read_bytes = align_up(128U, args.positions.buffer()->alignment());
            const std::uint32_t pool_pos_read_bytes = align_up(128U, args.pool_positions.buffer()->alignment());
            const std::uint32_t pooled_rows_read_bytes = align_up(128U, args.pooled_rows.buffer()->alignment());
            const std::uint32_t tail_rows_read_bytes = align_up(128U, args.tail_rows.buffer()->alignment());
            const std::uint32_t ps_row_bytes = p.pool_sources_2d ? 16U : 512U;
            const std::uint32_t ps_read_bytes = align_up(ps_row_bytes, args.pool_sources.buffer()->alignment());

            // Kernel 0: q_reader (NCRISC on q_crs).
            KernelDescriptor q_reader;
            q_reader.kernel_source = qsa_index_prep_kernels::q_reader;
            q_reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            q_reader.core_ranges = q_crs;
            q_reader.compile_time_args = {
                cb_x,
                cb_wraw_or_kmean,
                cb_w,
                cb_cos_hi,
                cb_cos_lo,
                cb_sin_hi,
                cb_sin_lo,
                cb_ctrl,
                cb_pos_scratch,
                cb_rope_raw,
                p.q_norm_width == detail::kQsaIndexPrepQWidth ? 1U : 0U,
                p.has_live_rows ? 1U : 0U,
                live_is_dram ? 1U : 0U,
                pos_read_bytes,
            };
            TensorAccessorArgs(*args.ix_qk.buffer()).append_to(q_reader.compile_time_args);
            TensorAccessorArgs(*args.ix_q_norm.buffer()).append_to(q_reader.compile_time_args);
            TensorAccessorArgs(*args.cos_hi.buffer()).append_to(q_reader.compile_time_args);
            TensorAccessorArgs(*args.sin_hi.buffer()).append_to(q_reader.compile_time_args);
            TensorAccessorArgs(*args.cos_lo.buffer()).append_to(q_reader.compile_time_args);
            TensorAccessorArgs(*args.sin_lo.buffer()).append_to(q_reader.compile_time_args);
            TensorAccessorArgs(*args.positions.buffer()).append_to(q_reader.compile_time_args);
            TensorAccessorArgs(live_buf).append_to(q_reader.compile_time_args);
            q_reader.config = ReaderConfigDescriptor{};

            // Kernel 1: q_writer (BRISC on q_crs).
            KernelDescriptor q_writer;
            q_writer.kernel_source = qsa_index_prep_kernels::q_writer;
            q_writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            q_writer.core_ranges = q_crs;
            q_writer.compile_time_args = {
                cb_out,
                cb_live_brisc,
                p.has_live_rows ? 1U : 0U,
                live_is_dram ? 1U : 0U,
            };
            TensorAccessorArgs(*args.ix_q16_out.buffer()).append_to(q_writer.compile_time_args);
            TensorAccessorArgs(live_buf).append_to(q_writer.compile_time_args);
            q_writer.config = WriterConfigDescriptor{};

            auto make_compute_cfg = [&](bool is_k) {
                ComputeConfigDescriptor cc{
                    .math_fidelity = MathFidelity::HiFi4,
                    .fp32_dest_acc_en = true,
                    .unpack_to_dest_mode = {},
                    .math_approx_mode = false,
                };
                cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
                cc.unpack_to_dest_mode[cb_x] = UnpackToDestMode::UnpackToDestFp32;
                if (is_k) {
                    cc.unpack_to_dest_mode[cb_wraw_or_kmean] = UnpackToDestMode::UnpackToDestFp32;
                }
                cc.unpack_to_dest_mode[cb_w] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_cos_hi] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_cos_lo] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_sin_hi] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_sin_lo] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_scale] = UnpackToDestMode::UnpackToDestFp32;
                return cc;
            };

            // Kernel 2: q_compute (TRISC on q_crs).
            KernelDescriptor q_compute;
            q_compute.kernel_source = qsa_index_prep_kernels::compute;
            q_compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            q_compute.core_ranges = q_crs;
            q_compute.compile_time_args = {
                cb_x,
                cb_wraw_or_kmean,
                cb_w,
                cb_cos_hi,
                cb_cos_lo,
                cb_sin_hi,
                cb_sin_lo,
                cb_scale,
                cb_ctrl,
                cb_out,
                0U,  // IS_K_CORE = 0
                attrs.round_mean_bf16 ? 1U : 0U,
                attrs.eps_bits,
            };
            q_compute.config = make_compute_cfg(false);

            for (std::uint32_t h = 0; h < detail::kQsaIndexPrepHeads; ++h) {
                const CoreCoord core = p.q_cores[h];
                q_reader.emplace_runtime_args(
                    core,
                    {args.ix_qk.buffer(),
                     args.ix_q_norm.buffer(),
                     args.cos_hi.buffer(),
                     args.sin_hi.buffer(),
                     args.cos_lo.buffer(),
                     args.sin_lo.buffer(),
                     args.positions.buffer(),
                     live_arg,
                     p.seq_len,
                     h});
                q_writer.emplace_runtime_args(core, {args.ix_q16_out.buffer(), live_arg, h});
            }

            // Kernel 3: k_reader (NCRISC on k_crs).
            KernelDescriptor k_reader;
            k_reader.kernel_source = qsa_index_prep_kernels::k_reader;
            k_reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k_reader.core_ranges = k_crs;
            k_reader.compile_time_args = {
                cb_x,
                cb_k_raw_tiles,
                cb_k_wraw,
                cb_w,
                cb_cos_hi,
                cb_cos_lo,
                cb_sin_hi,
                cb_sin_lo,
                cb_ctrl,
                cb_k_rope_raw,
                cb_k_meta,
                cb_k_tail_staging,
                cb_tail_handoff,
                p.pool_sources_2d ? 1U : 0U,
                p.has_live_rows ? 1U : 0U,
                live_is_dram ? 1U : 0U,
                pool_pos_read_bytes,
                pooled_rows_read_bytes,
                tail_rows_read_bytes,
                ps_read_bytes,
            };
            TensorAccessorArgs(*args.ix_qk.buffer()).append_to(k_reader.compile_time_args);
            TensorAccessorArgs(*args.ix_k_norm.buffer()).append_to(k_reader.compile_time_args);
            TensorAccessorArgs(*args.cos_hi.buffer()).append_to(k_reader.compile_time_args);
            TensorAccessorArgs(*args.sin_hi.buffer()).append_to(k_reader.compile_time_args);
            TensorAccessorArgs(*args.cos_lo.buffer()).append_to(k_reader.compile_time_args);
            TensorAccessorArgs(*args.sin_lo.buffer()).append_to(k_reader.compile_time_args);
            TensorAccessorArgs(*args.pool_positions.buffer()).append_to(k_reader.compile_time_args);
            TensorAccessorArgs(*args.pool_sources.buffer()).append_to(k_reader.compile_time_args);
            TensorAccessorArgs(*args.pooled_rows.buffer()).append_to(k_reader.compile_time_args);
            TensorAccessorArgs(*args.tail_rows.buffer()).append_to(k_reader.compile_time_args);
            TensorAccessorArgs(*args.tail_state.buffer()).append_to(k_reader.compile_time_args);
            TensorAccessorArgs(live_buf).append_to(k_reader.compile_time_args);
            k_reader.config = ReaderConfigDescriptor{};
            k_reader.emplace_runtime_args(
                p.k_core,
                {args.ix_qk.buffer(),
                 args.ix_k_norm.buffer(),
                 args.cos_hi.buffer(),
                 args.sin_hi.buffer(),
                 args.cos_lo.buffer(),
                 args.sin_lo.buffer(),
                 args.pool_positions.buffer(),
                 args.pool_sources.buffer(),
                 args.pooled_rows.buffer(),
                 args.tail_rows.buffer(),
                 args.tail_state.buffer(),
                 live_arg,
                 p.seq_len,
                 p.tail_num_rows,
                 p.pooled_num_rows});

            // Kernel 4: k_writer (BRISC on k_crs).
            KernelDescriptor k_writer;
            k_writer.kernel_source = qsa_index_prep_kernels::k_writer;
            k_writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k_writer.core_ranges = k_crs;
            k_writer.compile_time_args = {
                cb_tail_handoff,
                cb_out,
                cb_pooled_scratch,
            };
            TensorAccessorArgs(*args.tail_state.buffer()).append_to(k_writer.compile_time_args);
            TensorAccessorArgs(*args.pooled_state.buffer()).append_to(k_writer.compile_time_args);
            k_writer.config = WriterConfigDescriptor{};
            k_writer.emplace_runtime_args(p.k_core, {args.tail_state.buffer(), args.pooled_state.buffer()});

            // Kernel 5: k_compute (TRISC on k_crs).
            KernelDescriptor k_compute;
            k_compute.kernel_source = qsa_index_prep_kernels::compute;
            k_compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k_compute.core_ranges = k_crs;
            k_compute.compile_time_args = {
                cb_x,
                cb_wraw_or_kmean,
                cb_w,
                cb_cos_hi,
                cb_cos_lo,
                cb_sin_hi,
                cb_sin_lo,
                cb_scale,
                cb_ctrl,
                cb_out,
                1U,  // IS_K_CORE = 1
                attrs.round_mean_bf16 ? 1U : 0U,
                attrs.eps_bits,
            };
            k_compute.config = make_compute_cfg(true);

            desc.kernels = {
                std::move(q_reader),
                std::move(q_writer),
                std::move(q_compute),
                std::move(k_reader),
                std::move(k_writer),
                std::move(k_compute),
            };
            return desc;
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& /*out*/,
            const std::optional<ttnn::MeshCoordinate>&) {
            const detail::QsaIndexPrepPlan p = build_plan(attrs, args);
            const std::uint32_t ix_qk_addr = args.ix_qk.buffer()->address();
            const std::uint32_t q_norm_addr = args.ix_q_norm.buffer()->address();
            const std::uint32_t k_norm_addr = args.ix_k_norm.buffer()->address();
            const std::uint32_t cos_hi_addr = args.cos_hi.buffer()->address();
            const std::uint32_t sin_hi_addr = args.sin_hi.buffer()->address();
            const std::uint32_t cos_lo_addr = args.cos_lo.buffer()->address();
            const std::uint32_t sin_lo_addr = args.sin_lo.buffer()->address();
            const std::uint32_t pos_addr = args.positions.buffer()->address();
            const std::uint32_t pool_pos_addr = args.pool_positions.buffer()->address();
            const std::uint32_t pool_src_addr = args.pool_sources.buffer()->address();
            const std::uint32_t pooled_rows_addr = args.pooled_rows.buffer()->address();
            const std::uint32_t tail_rows_addr = args.tail_rows.buffer()->address();
            const std::uint32_t q_out_addr = args.ix_q16_out.buffer()->address();
            const std::uint32_t tail_state_addr = args.tail_state.buffer()->address();
            const std::uint32_t pooled_state_addr = args.pooled_state.buffer()->address();
            const std::uint32_t live_addr =
                args.live_rows_table.has_value() ? args.live_rows_table->buffer()->address() : 0U;

            for (std::uint32_t h = 0; h < detail::kQsaIndexPrepHeads; ++h) {
                const CoreCoord core = p.q_cores[h];
                auto& qr = GetRuntimeArgs(program, kQReaderKernel, core);
                qr[0] = ix_qk_addr;
                qr[1] = q_norm_addr;
                qr[2] = cos_hi_addr;
                qr[3] = sin_hi_addr;
                qr[4] = cos_lo_addr;
                qr[5] = sin_lo_addr;
                qr[6] = pos_addr;
                qr[7] = live_addr;
                qr[8] = p.seq_len;
                qr[9] = h;

                auto& qw = GetRuntimeArgs(program, kQWriterKernel, core);
                qw[0] = q_out_addr;
                qw[1] = live_addr;
                qw[2] = h;
            }

            {
                auto& kr = GetRuntimeArgs(program, kKReaderKernel, p.k_core);
                kr[0] = ix_qk_addr;
                kr[1] = k_norm_addr;
                kr[2] = cos_hi_addr;
                kr[3] = sin_hi_addr;
                kr[4] = cos_lo_addr;
                kr[5] = sin_lo_addr;
                kr[6] = pool_pos_addr;
                kr[7] = pool_src_addr;
                kr[8] = pooled_rows_addr;
                kr[9] = tail_rows_addr;
                kr[10] = tail_state_addr;
                kr[11] = live_addr;
                kr[12] = p.seq_len;
                kr[13] = p.tail_num_rows;
                kr[14] = p.pooled_num_rows;

                auto& kw = GetRuntimeArgs(program, kKWriterKernel, p.k_core);
                kw[0] = tail_state_addr;
                kw[1] = pooled_state_addr;
            }
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // Contract validation runs in qsa_index_prep() before launch() so host/unallocated tensors throw
    // std::invalid_argument rather than hitting launch()'s internal TT_FATAL.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.ix_q16_out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.ix_q16_out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const auto& qn_shape = args.ix_q_norm.logical_shape();
        const std::uint32_t qn_width = qn_shape.rank() >= 1 ? qn_shape[-1] : 0U;
        const bool ps_2d = (args.pool_sources.logical_shape().rank() == 2);
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.eps_bits,
            attrs.round_mean_bf16,
            qn_width,
            ps_2d,
            args.ix_qk.memory_config(),
            args.ix_q_norm.memory_config(),
            args.ix_k_norm.memory_config(),
            args.cos_hi.memory_config(),
            args.sin_hi.memory_config(),
            args.cos_lo.memory_config(),
            args.sin_lo.memory_config(),
            args.positions.memory_config(),
            args.pool_positions.memory_config(),
            args.pool_sources.memory_config(),
            args.pooled_rows.memory_config(),
            args.tail_rows.memory_config(),
            args.ix_q16_out.memory_config(),
            args.tail_state.memory_config(),
            args.pooled_state.memory_config(),
            args.live_rows_table.has_value(),
            args.live_rows_table.has_value() ? args.live_rows_table->memory_config() : MemoryConfig{});
    }
};

}  // namespace

void qsa_index_prep(
    const ttnn::Tensor& ix_qk,
    const ttnn::Tensor& ix_q_norm,
    const ttnn::Tensor& ix_k_norm,
    const ttnn::Tensor& cos_hi,
    const ttnn::Tensor& sin_hi,
    const ttnn::Tensor& cos_lo,
    const ttnn::Tensor& sin_lo,
    const ttnn::Tensor& positions,
    const ttnn::Tensor& pool_positions,
    const ttnn::Tensor& pool_sources,
    const ttnn::Tensor& pooled_rows,
    const ttnn::Tensor& tail_rows,
    const ttnn::Tensor& ix_q16_out,
    const ttnn::Tensor& tail_state,
    const ttnn::Tensor& pooled_state,
    const QsaIndexPrepConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table) {
    QsaIndexPrepDeviceOperation::operation_attributes_t attrs{
        .eps_bits = std::bit_cast<std::uint32_t>(cfg.eps),
        .round_mean_bf16 = cfg.round_mean_bf16,
    };
    QsaIndexPrepDeviceOperation::tensor_args_t args{
        .ix_qk = ix_qk,
        .ix_q_norm = ix_q_norm,
        .ix_k_norm = ix_k_norm,
        .cos_hi = cos_hi,
        .sin_hi = sin_hi,
        .cos_lo = cos_lo,
        .sin_lo = sin_lo,
        .positions = positions,
        .pool_positions = pool_positions,
        .pool_sources = pool_sources,
        .pooled_rows = pooled_rows,
        .tail_rows = tail_rows,
        .ix_q16_out = ix_q16_out,
        .tail_state = tail_state,
        .pooled_state = pooled_state,
        .live_rows_table = std::move(live_rows_table),
    };
    // Validate before ttnn::device_operation::launch so host/unallocated tensors throw std::invalid_argument
    // naming the offending parameter instead of hitting launch()'s internal TT_FATAL.
    (void)QsaIndexPrepDeviceOperation::build_plan(attrs, args);
    ttnn::device_operation::launch<QsaIndexPrepDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
