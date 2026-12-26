// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/qsa_prep.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <utility>
#include <variant>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>

#include "ops/qsa_index_prep/program_helpers.hpp"
#include "ops/qsa_prep/plan.hpp"
#include "ops/qsa_prep/qsa_prep_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

detail::QsaPrepTensorMeta meta_of(const Tensor& t) {
    detail::QsaPrepTensorMeta m;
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
    // Key buffer identity by (buffer_type, device address) so page_view/reshape aliases with distinct Buffer* wrappers
    // (e.g. q [1,1,32,4096] aliased with q_out [1,16,32,256]) are caught as aliases.
    m.buffer_id = (dev != nullptr && t.buffer() != nullptr)
                      ? (((static_cast<std::uintptr_t>(m.buffer_type) + 1U) << 48) |
                         static_cast<std::uintptr_t>(t.buffer()->address()))
                      : 0U;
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

struct QsaPrepDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t eps_bits = std::bit_cast<std::uint32_t>(1e-6f);
        bool has_index = false;
        bool round_mean_bf16 = false;
    };

    struct index_tensor_args_t {
        Tensor ix_qk;
        Tensor ix_q_norm;
        Tensor ix_k_norm;
        Tensor pool_positions;
        Tensor pool_sources;
        Tensor pooled_rows;
        Tensor tail_rows;
        Tensor ix_q16_out;
        Tensor tail_state;
        Tensor pooled_state;
    };

    struct tensor_args_t {
        const Tensor& q;
        const Tensor& k;
        const Tensor& v;
        const Tensor& q_norm;
        const Tensor& k_norm;
        const Tensor& cos_hi;
        const Tensor& sin_hi;
        const Tensor& cos_lo;
        const Tensor& sin_lo;
        const Tensor& positions;
        const Tensor& kv_rows;
        const Tensor& q_out;
        const Tensor& k_state;
        const Tensor& v_state;
        std::optional<Tensor> live_rows_table;
        std::optional<index_tensor_args_t> index;
    };

    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    static detail::QsaPrepPlan build_plan(const operation_attributes_t& attrs, const tensor_args_t& args) {
        detail::QsaPrepInputMeta meta{
            .q = meta_of(args.q),
            .k = meta_of(args.k),
            .v = meta_of(args.v),
            .q_norm = meta_of(args.q_norm),
            .k_norm = meta_of(args.k_norm),
            .cos_hi = meta_of(args.cos_hi),
            .sin_hi = meta_of(args.sin_hi),
            .cos_lo = meta_of(args.cos_lo),
            .sin_lo = meta_of(args.sin_lo),
            .positions = meta_of(args.positions),
            .kv_rows = meta_of(args.kv_rows),
            .q_out = meta_of(args.q_out),
            .k_state = meta_of(args.k_state),
            .v_state = meta_of(args.v_state),
            .live_rows_table = args.live_rows_table
                                   ? std::optional<detail::QsaPrepTensorMeta>(meta_of(*args.live_rows_table))
                                   : std::nullopt,
            .index = args.index ? std::optional<detail::QsaPrepIndexInputMeta>(detail::QsaPrepIndexInputMeta{
                                      .ix_qk = meta_of(args.index->ix_qk),
                                      .ix_q_norm = meta_of(args.index->ix_q_norm),
                                      .ix_k_norm = meta_of(args.index->ix_k_norm),
                                      .pool_positions = meta_of(args.index->pool_positions),
                                      .pool_sources = meta_of(args.index->pool_sources),
                                      .pooled_rows = meta_of(args.index->pooled_rows),
                                      .tail_rows = meta_of(args.index->tail_rows),
                                      .ix_q16_out = meta_of(args.index->ix_q16_out),
                                      .tail_state = meta_of(args.index->tail_state),
                                      .pooled_state = meta_of(args.index->pooled_state),
                                      .round_mean_bf16 = attrs.round_mean_bf16,
                                  })
                                : std::nullopt,
        };
        if (args.q.device() != nullptr) {
            const CoreCoord grid = args.q.device()->compute_with_storage_grid_size();
            meta.grid_x = static_cast<std::uint32_t>(grid.x);
            meta.grid_y = static_cast<std::uint32_t>(grid.y);
        }
        return detail::validate_qsa_prep(meta, QsaPrepConfig{.eps = std::bit_cast<float>(attrs.eps_bits)});
    }

    static detail::QsaIndexPrepProgramTensors index_program_tensors(const tensor_args_t& args) {
        const index_tensor_args_t& ix = *args.index;
        return detail::QsaIndexPrepProgramTensors{
            .ix_qk = ix.ix_qk,
            .ix_q_norm = ix.ix_q_norm,
            .ix_k_norm = ix.ix_k_norm,
            .cos_hi = args.cos_hi,
            .sin_hi = args.sin_hi,
            .cos_lo = args.cos_lo,
            .sin_lo = args.sin_lo,
            .positions = args.positions,
            .pool_positions = ix.pool_positions,
            .pool_sources = ix.pool_sources,
            .pooled_rows = ix.pooled_rows,
            .tail_rows = ix.tail_rows,
            .ix_q16_out = ix.ix_q16_out,
            .tail_state = ix.tail_state,
            .pooled_state = ix.pooled_state,
            .live_rows_table = args.live_rows_table ? &*args.live_rows_table : nullptr,
        };
    }

    struct MultiCore {
        static constexpr KernelHandle kQReaderKernel = 0;
        static constexpr KernelHandle kQWriterKernel = 1;
        static constexpr KernelHandle kQComputeKernel = 2;
        static constexpr KernelHandle kKReaderKernel = 3;
        static constexpr KernelHandle kKWriterKernel = 4;
        static constexpr KernelHandle kKComputeKernel = 5;
        static constexpr KernelHandle kVReaderKernel = 6;
        static constexpr KernelHandle kVWriterKernel = 7;
        static constexpr KernelHandle kIxBaseKernel = 8;

        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*out*/) {
            const detail::QsaPrepPlan p = build_plan(attrs, args);
            const CoreRangeSet q_crs = make_crs(p.q_cores);
            const CoreRangeSet k_crs = make_crs(p.k_cores);
            const CoreRangeSet v_crs = make_crs(p.v_cores);

            std::array<CoreCoord, detail::kQsaPrepQHeads + detail::kQsaPrepKvHeads> qk_cores{};
            for (std::uint32_t h = 0; h < detail::kQsaPrepQHeads; ++h) {
                qk_cores[h] = p.q_cores[h];
            }
            for (std::uint32_t g = 0; g < detail::kQsaPrepKvHeads; ++g) {
                qk_cores[detail::kQsaPrepQHeads + g] = p.k_cores[g];
            }
            const CoreRangeSet qk_crs = make_crs(qk_cores);

            std::array<CoreCoord, 2U * detail::kQsaPrepKvHeads> kv_cores{};
            for (std::uint32_t g = 0; g < detail::kQsaPrepKvHeads; ++g) {
                kv_cores[g] = p.k_cores[g];
                kv_cores[detail::kQsaPrepKvHeads + g] = p.v_cores[g];
            }
            const CoreRangeSet kv_crs = make_crs(kv_cores);

            constexpr std::uint32_t cb_x = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_v_live = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_wraw = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_w = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_cos_hi = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_cos_lo = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_sin_hi = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_sin_lo = tt::CBIndex::c_6;
            constexpr std::uint32_t cb_scale = tt::CBIndex::c_7;
            constexpr std::uint32_t cb_ctrl = tt::CBIndex::c_8;
            constexpr std::uint32_t cb_pos_scratch = tt::CBIndex::c_9;
            constexpr std::uint32_t cb_rope_raw = tt::CBIndex::c_10;
            constexpr std::uint32_t cb_live_brisc = tt::CBIndex::c_11;
            constexpr std::uint32_t cb_kv_scratch = tt::CBIndex::c_11;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;

            using Cb = detail::QsaPrepCbBytes;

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

            // Q + K common CBs (18 cores).
            add_cb(qk_crs, cb_x, tt::DataFormat::Float32, Cb::kX, Cb::kFp32Tile);
            add_cb(qk_crs, cb_wraw, tt::DataFormat::RawUInt32, Cb::kWRaw, Cb::kWRaw);
            add_cb(qk_crs, cb_w, tt::DataFormat::Float32, Cb::kW, Cb::kFp32Tile);
            add_cb(qk_crs, cb_cos_hi, tt::DataFormat::Float32, Cb::kCosHi, Cb::kFp32Tile);
            add_cb(qk_crs, cb_cos_lo, tt::DataFormat::Float32, Cb::kCosLo, Cb::kFp32Tile);
            add_cb(qk_crs, cb_sin_hi, tt::DataFormat::Float32, Cb::kSinHi, Cb::kFp32Tile);
            add_cb(qk_crs, cb_sin_lo, tt::DataFormat::Float32, Cb::kSinLo, Cb::kFp32Tile);
            add_cb(qk_crs, cb_scale, tt::DataFormat::Float32, Cb::kScale, Cb::kFp32Tile);
            add_cb(qk_crs, cb_ctrl, tt::DataFormat::RawUInt32, Cb::kCtrl, Cb::kCtrl);
            add_cb(qk_crs, cb_pos_scratch, tt::DataFormat::RawUInt32, Cb::kPosScratch, Cb::kPosScratch);
            add_cb(qk_crs, cb_rope_raw, tt::DataFormat::RawUInt32, Cb::kRopeRaw, Cb::kRopeRaw);

            // Q-only CBs (16 cores).
            add_cb(q_crs, cb_out, tt::DataFormat::Float32, Cb::kQOut, Cb::kFp32Tile);
            if (p.has_live_rows) {
                add_cb(q_crs, cb_live_brisc, tt::DataFormat::RawUInt32, Cb::kQLiveBrisc, Cb::kQLiveBrisc);
            }

            // K + V shared CBs (4 cores).
            add_cb(kv_crs, cb_out, tt::DataFormat::Float16_b, Cb::kKvIn, Cb::kBf16Tile);
            add_cb(kv_crs, cb_kv_scratch, tt::DataFormat::RawUInt32, Cb::kKvScratch, Cb::kKvScratch);

            // V-only CBs (2 cores).
            if (p.has_live_rows) {
                add_cb(v_crs, cb_v_live, tt::DataFormat::RawUInt32, Cb::kVLive, Cb::kVLive);
            }

            const bool live_is_dram =
                p.has_live_rows && args.live_rows_table->memory_config().buffer_type() == BufferType::DRAM;
            const Buffer& fallback_buf = *args.q.buffer();
            const Buffer& live_buf = p.has_live_rows ? *args.live_rows_table->buffer() : fallback_buf;
            const std::variant<std::uint32_t, Buffer*> live_arg =
                p.has_live_rows ? std::variant<std::uint32_t, Buffer*>(args.live_rows_table->buffer())
                                : std::variant<std::uint32_t, Buffer*>(std::uint32_t{0});

            const std::uint32_t pos_read_bytes = align_up(128U, args.positions.buffer()->alignment());
            const std::uint32_t kv_rows_read_bytes = align_up(256U, args.kv_rows.buffer()->alignment());

            auto make_qk_reader =
                [&](const CoreRangeSet& crs, const Tensor& x_t, const Tensor& w_t, bool norm_per_head) {
                    KernelDescriptor kd;
                    kd.kernel_source = qsa_prep_kernels::qk_reader;
                    kd.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                    kd.core_ranges = crs;
                    kd.compile_time_args = {
                        cb_x,
                        cb_wraw,
                        cb_w,
                        cb_cos_hi,
                        cb_cos_lo,
                        cb_sin_hi,
                        cb_sin_lo,
                        cb_ctrl,
                        cb_pos_scratch,
                        cb_rope_raw,
                        norm_per_head ? 1U : 0U,
                        p.has_live_rows ? 1U : 0U,
                        live_is_dram ? 1U : 0U,
                        pos_read_bytes,
                    };
                    TensorAccessorArgs(*x_t.buffer()).append_to(kd.compile_time_args);
                    TensorAccessorArgs(*w_t.buffer()).append_to(kd.compile_time_args);
                    TensorAccessorArgs(*args.cos_hi.buffer()).append_to(kd.compile_time_args);
                    TensorAccessorArgs(*args.sin_hi.buffer()).append_to(kd.compile_time_args);
                    TensorAccessorArgs(*args.cos_lo.buffer()).append_to(kd.compile_time_args);
                    TensorAccessorArgs(*args.sin_lo.buffer()).append_to(kd.compile_time_args);
                    TensorAccessorArgs(*args.positions.buffer()).append_to(kd.compile_time_args);
                    TensorAccessorArgs(live_buf).append_to(kd.compile_time_args);
                    kd.config = ReaderConfigDescriptor{};
                    return kd;
                };

            auto make_compute = [&](const CoreRangeSet& crs, bool cast_bf16) {
                ComputeConfigDescriptor cc{
                    .math_fidelity = MathFidelity::HiFi4,
                    .fp32_dest_acc_en = true,
                    .unpack_to_dest_mode = {},
                    .math_approx_mode = false,
                };
                cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
                cc.unpack_to_dest_mode[cb_x] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_w] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_cos_hi] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_cos_lo] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_sin_hi] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_sin_lo] = UnpackToDestMode::UnpackToDestFp32;
                cc.unpack_to_dest_mode[cb_scale] = UnpackToDestMode::UnpackToDestFp32;

                KernelDescriptor kd;
                kd.kernel_source = qsa_prep_kernels::compute;
                kd.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                kd.core_ranges = crs;
                kd.compile_time_args = {
                    cb_x,
                    cb_w,
                    cb_cos_hi,
                    cb_cos_lo,
                    cb_sin_hi,
                    cb_sin_lo,
                    cb_scale,
                    cb_ctrl,
                    cb_out,
                    cast_bf16 ? 1U : 0U,
                    attrs.eps_bits,
                };
                kd.config = std::move(cc);
                return kd;
            };

            auto make_kv_writer = [&](const CoreRangeSet& crs, const Tensor& state_t) {
                KernelDescriptor kd;
                kd.kernel_source = qsa_prep_kernels::kv_writer;
                kd.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                kd.core_ranges = crs;
                kd.compile_time_args = {
                    cb_out,
                    cb_kv_scratch,
                    p.has_live_rows ? 1U : 0U,
                    live_is_dram ? 1U : 0U,
                    kv_rows_read_bytes,
                };
                TensorAccessorArgs(*state_t.buffer()).append_to(kd.compile_time_args);
                TensorAccessorArgs(*args.kv_rows.buffer()).append_to(kd.compile_time_args);
                TensorAccessorArgs(live_buf).append_to(kd.compile_time_args);
                kd.config = WriterConfigDescriptor{};
                return kd;
            };

            // Kernels 0..2: Q cores (16 cores).
            KernelDescriptor q_reader = make_qk_reader(q_crs, args.q, args.q_norm, p.q_norm_replicated);
            KernelDescriptor q_writer;
            q_writer.kernel_source = qsa_prep_kernels::q_writer;
            q_writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            q_writer.core_ranges = q_crs;
            q_writer.compile_time_args = {
                cb_out,
                cb_live_brisc,
                p.has_live_rows ? 1U : 0U,
                live_is_dram ? 1U : 0U,
            };
            TensorAccessorArgs(*args.q_out.buffer()).append_to(q_writer.compile_time_args);
            TensorAccessorArgs(live_buf).append_to(q_writer.compile_time_args);
            q_writer.config = WriterConfigDescriptor{};
            KernelDescriptor q_compute = make_compute(q_crs, /*cast_bf16=*/false);

            for (std::uint32_t h = 0; h < detail::kQsaPrepQHeads; ++h) {
                const CoreCoord core = p.q_cores[h];
                q_reader.emplace_runtime_args(
                    core,
                    {args.q.buffer(),
                     args.q_norm.buffer(),
                     args.cos_hi.buffer(),
                     args.sin_hi.buffer(),
                     args.cos_lo.buffer(),
                     args.sin_lo.buffer(),
                     args.positions.buffer(),
                     live_arg,
                     p.seq_len,
                     h});
                q_writer.emplace_runtime_args(core, {args.q_out.buffer(), live_arg, h});
            }

            // Kernels 3..5: K cores (2 cores).
            KernelDescriptor k_reader = make_qk_reader(k_crs, args.k, args.k_norm, p.k_norm_replicated);
            KernelDescriptor k_writer = make_kv_writer(k_crs, args.k_state);
            KernelDescriptor k_compute = make_compute(k_crs, /*cast_bf16=*/true);

            for (std::uint32_t g = 0; g < detail::kQsaPrepKvHeads; ++g) {
                const CoreCoord core = p.k_cores[g];
                k_reader.emplace_runtime_args(
                    core,
                    {args.k.buffer(),
                     args.k_norm.buffer(),
                     args.cos_hi.buffer(),
                     args.sin_hi.buffer(),
                     args.cos_lo.buffer(),
                     args.sin_lo.buffer(),
                     args.positions.buffer(),
                     live_arg,
                     p.seq_len,
                     g});
                k_writer.emplace_runtime_args(
                    core, {args.k_state.buffer(), args.kv_rows.buffer(), live_arg, p.total_kv_rows, g});
            }

            // Kernels 6..7: V cores (2 cores, no compute kernel).
            KernelDescriptor v_reader;
            v_reader.kernel_source = qsa_prep_kernels::v_reader;
            v_reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            v_reader.core_ranges = v_crs;
            v_reader.compile_time_args = {
                cb_out,
                cb_v_live,
                p.has_live_rows ? 1U : 0U,
                live_is_dram ? 1U : 0U,
            };
            TensorAccessorArgs(*args.v.buffer()).append_to(v_reader.compile_time_args);
            TensorAccessorArgs(live_buf).append_to(v_reader.compile_time_args);
            v_reader.config = ReaderConfigDescriptor{};
            KernelDescriptor v_writer = make_kv_writer(v_crs, args.v_state);

            for (std::uint32_t g = 0; g < detail::kQsaPrepKvHeads; ++g) {
                const CoreCoord core = p.v_cores[g];
                v_reader.emplace_runtime_args(core, {args.v.buffer(), live_arg, g});
                v_writer.emplace_runtime_args(
                    core, {args.v_state.buffer(), args.kv_rows.buffer(), live_arg, p.total_kv_rows, g});
            }

            desc.kernels = {
                std::move(q_reader),
                std::move(q_writer),
                std::move(q_compute),
                std::move(k_reader),
                std::move(k_writer),
                std::move(k_compute),
                std::move(v_reader),
                std::move(v_writer),
            };

            if (p.index.has_value() && args.index.has_value()) {
                detail::append_qsa_index_prep_program(
                    desc, *p.index, index_program_tensors(args), attrs.eps_bits, attrs.round_mean_bf16);
            }
            return desc;
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& /*out*/,
            const std::optional<ttnn::MeshCoordinate>&) {
            const detail::QsaPrepPlan p = build_plan(attrs, args);
            const std::uint32_t q_addr = args.q.buffer()->address();
            const std::uint32_t k_addr = args.k.buffer()->address();
            const std::uint32_t v_addr = args.v.buffer()->address();
            const std::uint32_t q_norm_addr = args.q_norm.buffer()->address();
            const std::uint32_t k_norm_addr = args.k_norm.buffer()->address();
            const std::uint32_t cos_hi_addr = args.cos_hi.buffer()->address();
            const std::uint32_t sin_hi_addr = args.sin_hi.buffer()->address();
            const std::uint32_t cos_lo_addr = args.cos_lo.buffer()->address();
            const std::uint32_t sin_lo_addr = args.sin_lo.buffer()->address();
            const std::uint32_t pos_addr = args.positions.buffer()->address();
            const std::uint32_t kv_rows_addr = args.kv_rows.buffer()->address();
            const std::uint32_t q_out_addr = args.q_out.buffer()->address();
            const std::uint32_t k_state_addr = args.k_state.buffer()->address();
            const std::uint32_t v_state_addr = args.v_state.buffer()->address();
            const std::uint32_t live_addr =
                args.live_rows_table.has_value() ? args.live_rows_table->buffer()->address() : 0U;

            for (std::uint32_t h = 0; h < detail::kQsaPrepQHeads; ++h) {
                const CoreCoord core = p.q_cores[h];
                auto& qr = GetRuntimeArgs(program, kQReaderKernel, core);
                qr[0] = q_addr;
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

            for (std::uint32_t g = 0; g < detail::kQsaPrepKvHeads; ++g) {
                const CoreCoord k_core = p.k_cores[g];
                auto& kr = GetRuntimeArgs(program, kKReaderKernel, k_core);
                kr[0] = k_addr;
                kr[1] = k_norm_addr;
                kr[2] = cos_hi_addr;
                kr[3] = sin_hi_addr;
                kr[4] = cos_lo_addr;
                kr[5] = sin_lo_addr;
                kr[6] = pos_addr;
                kr[7] = live_addr;
                kr[8] = p.seq_len;
                kr[9] = g;

                auto& kw = GetRuntimeArgs(program, kKWriterKernel, k_core);
                kw[0] = k_state_addr;
                kw[1] = kv_rows_addr;
                kw[2] = live_addr;
                kw[3] = p.total_kv_rows;
                kw[4] = g;

                const CoreCoord v_core = p.v_cores[g];
                auto& vr = GetRuntimeArgs(program, kVReaderKernel, v_core);
                vr[0] = v_addr;
                vr[1] = live_addr;
                vr[2] = g;

                auto& vw = GetRuntimeArgs(program, kVWriterKernel, v_core);
                vw[0] = v_state_addr;
                vw[1] = kv_rows_addr;
                vw[2] = live_addr;
                vw[3] = p.total_kv_rows;
                vw[4] = g;
            }

            if (p.index.has_value() && args.index.has_value()) {
                detail::override_qsa_index_prep_runtime_args(
                    program, kIxBaseKernel, *p.index, index_program_tensors(args));
            }
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.q_out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.q_out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const auto& qn_shape = args.q_norm.logical_shape();
        const bool q_rep = (qn_shape.rank() >= 1 && qn_shape[-1] == detail::kQsaPrepQWidth);
        const auto& kn_shape = args.k_norm.logical_shape();
        const bool k_rep = (kn_shape.rank() >= 1 && kn_shape[-1] == detail::kQsaPrepKvWidth);
        const auto h_base = ttsl::hash::hash_objects_with_default_seed(
            attrs.eps_bits,
            attrs.has_index,
            attrs.round_mean_bf16,
            q_rep,
            k_rep,
            args.q.memory_config(),
            args.k.memory_config(),
            args.v.memory_config(),
            args.q_norm.memory_config(),
            args.k_norm.memory_config(),
            args.cos_hi.memory_config(),
            args.sin_hi.memory_config(),
            args.cos_lo.memory_config(),
            args.sin_lo.memory_config(),
            args.positions.memory_config(),
            args.kv_rows.memory_config(),
            args.q_out.memory_config(),
            args.k_state.memory_config(),
            args.v_state.memory_config(),
            args.live_rows_table.has_value(),
            args.live_rows_table.has_value() ? args.live_rows_table->memory_config() : MemoryConfig{});
        if (!args.index.has_value()) {
            return h_base;
        }
        const index_tensor_args_t& ix = *args.index;
        const auto& ix_qn_shape = ix.ix_q_norm.logical_shape();
        const std::uint32_t ix_qn_width = ix_qn_shape.rank() >= 1 ? ix_qn_shape[-1] : 0U;
        const bool ix_ps_2d = (ix.pool_sources.logical_shape().rank() == 2);
        return ttsl::hash::hash_objects_with_default_seed(
            h_base,
            ix_qn_width,
            ix_ps_2d,
            ix.ix_qk.memory_config(),
            ix.ix_q_norm.memory_config(),
            ix.ix_k_norm.memory_config(),
            ix.pool_positions.memory_config(),
            ix.pool_sources.memory_config(),
            ix.pooled_rows.memory_config(),
            ix.tail_rows.memory_config(),
            ix.ix_q16_out.memory_config(),
            ix.tail_state.memory_config(),
            ix.pooled_state.memory_config());
    }
};

}  // namespace

void qsa_prep(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& v,
    const ttnn::Tensor& q_norm,
    const ttnn::Tensor& k_norm,
    const ttnn::Tensor& cos_hi,
    const ttnn::Tensor& sin_hi,
    const ttnn::Tensor& cos_lo,
    const ttnn::Tensor& sin_lo,
    const ttnn::Tensor& positions,
    const ttnn::Tensor& kv_rows,
    const ttnn::Tensor& q_out,
    const ttnn::Tensor& k_state,
    const ttnn::Tensor& v_state,
    const QsaPrepConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table,
    const std::optional<QsaPrepIndexArgs>& index) {
    QsaPrepDeviceOperation::operation_attributes_t attrs{
        .eps_bits = std::bit_cast<std::uint32_t>(cfg.eps),
        .has_index = index.has_value(),
        .round_mean_bf16 = index.has_value() ? index->round_mean_bf16 : false,
    };
    QsaPrepDeviceOperation::tensor_args_t args{
        .q = q,
        .k = k,
        .v = v,
        .q_norm = q_norm,
        .k_norm = k_norm,
        .cos_hi = cos_hi,
        .sin_hi = sin_hi,
        .cos_lo = cos_lo,
        .sin_lo = sin_lo,
        .positions = positions,
        .kv_rows = kv_rows,
        .q_out = q_out,
        .k_state = k_state,
        .v_state = v_state,
        .live_rows_table = std::move(live_rows_table),
        .index = index ? std::optional<QsaPrepDeviceOperation::index_tensor_args_t>(
                             QsaPrepDeviceOperation::index_tensor_args_t{
                                 .ix_qk = index->ix_qk,
                                 .ix_q_norm = index->ix_q_norm,
                                 .ix_k_norm = index->ix_k_norm,
                                 .pool_positions = index->pool_positions,
                                 .pool_sources = index->pool_sources,
                                 .pooled_rows = index->pooled_rows,
                                 .tail_rows = index->tail_rows,
                                 .ix_q16_out = index->ix_q16_out,
                                 .tail_state = index->tail_state,
                                 .pooled_state = index->pooled_state,
                             })
                       : std::nullopt,
    };
    // Validate before ttnn::device_operation::launch so host/unallocated tensors throw std::invalid_argument
    // naming the offending parameter instead of hitting launch()'s internal TT_FATAL.
    (void)QsaPrepDeviceOperation::build_plan(attrs, args);
    ttnn::device_operation::launch<QsaPrepDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
