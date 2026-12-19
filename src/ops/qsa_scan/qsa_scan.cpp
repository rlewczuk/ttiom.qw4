// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/qsa_scan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/dense_stream/plan.hpp"
#include "ops/qsa_scan/plan.hpp"
#include "ops/qsa_scan/qsa_scan_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::DataType;
using ttnn::Tensor;

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

tt::DataFormat to_data_format(DataType dt) {
    switch (dt) {
        case DataType::BFLOAT8_B: return tt::DataFormat::Bfp8_b;
        case DataType::BFLOAT16: return tt::DataFormat::Float16_b;
        case DataType::FLOAT32: return tt::DataFormat::Float32;
        default: throw std::invalid_argument("qsa_scan: unsupported DataType");
    }
}

void validate_u32_scalar_dram(const Tensor& t, const IDevice* dev, const char* name) {
    if (t.device() == nullptr || t.device() != dev) {
        throw std::invalid_argument(std::string("qsa_scan: ") + name + " must be on the same device as ix_q");
    }
    if (t.dtype() != DataType::UINT32) {
        throw std::invalid_argument(std::string("qsa_scan: ") + name + " must have UINT32 dtype");
    }
    if (t.layout() != Layout::ROW_MAJOR) {
        throw std::invalid_argument(std::string("qsa_scan: ") + name + " must have ROW_MAJOR layout");
    }
    if (!is_dram_interleaved(t)) {
        throw std::invalid_argument(std::string("qsa_scan: ") + name + " must be DRAM INTERLEAVED");
    }
    if (t.logical_volume() != 1U) {
        throw std::invalid_argument(std::string("qsa_scan: ") + name + " must have logical_volume() == 1");
    }
}

struct QsaScanDeviceOperation {
    struct operation_attributes_t {
        bool fp32_scores = false;
        float head_weight = 0.0883883476f;
    };

    struct tensor_args_t {
        const Tensor& ix_q;
        const Tensor& pooled_keys;
        const Tensor& kv_start;
        const Tensor& kv_len;
        const Tensor& row_kv_len;
        const Tensor& scores_out;
        std::optional<Tensor> live_rows_table;
    };

    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static constexpr KernelHandle kReaderKernel = 0;
        static constexpr KernelHandle kWriterKernel = 1;
        static constexpr KernelHandle kComputeKernel = 2;

        using CommonArg = std::variant<std::uint32_t, Buffer*>;

        struct CommonRuntimeArgsPack {
            Buffer* q_buf = nullptr;
            Buffer* k_buf = nullptr;
            Buffer* kv_start_buf = nullptr;
            Buffer* kv_len_buf = nullptr;
            Buffer* live_buf = nullptr;
            Buffer* row_len_buf = nullptr;
            Buffer* out_buf = nullptr;
            std::array<CommonArg, 13> reader{};
            std::array<CommonArg, 2> writer{};
            std::array<CommonArg, 1> compute{};
        };

        // Single source of truth for buffer extraction, page sizes, head-weight packing, and common
        // runtime-arg slot layout shared by create_descriptor and override_runtime_arguments.
        static CommonRuntimeArgsPack pack_common_runtime_args(
            const operation_attributes_t& attrs, const tensor_args_t& args) {
            const bool has_live_rows = args.live_rows_table.has_value();
            Buffer* q_buf = args.ix_q.buffer();
            Buffer* k_buf = args.pooled_keys.buffer();
            Buffer* kv_start_buf = args.kv_start.buffer();
            Buffer* kv_len_buf = args.kv_len.buffer();
            Buffer* row_len_buf = args.row_kv_len.buffer();
            Buffer* out_buf = args.scores_out.buffer();
            Buffer* live_buf = has_live_rows ? args.live_rows_table->buffer() : kv_len_buf;

            const std::uint32_t total_keys_t = static_cast<std::uint32_t>(args.pooled_keys.logical_shape()[2]);
            const std::uint32_t kv_start_page = static_cast<std::uint32_t>(kv_start_buf->aligned_page_size());
            const std::uint32_t kv_len_page = static_cast<std::uint32_t>(kv_len_buf->aligned_page_size());
            const std::uint32_t live_page =
                has_live_rows ? static_cast<std::uint32_t>(live_buf->aligned_page_size()) : 4U;
            const std::uint32_t row_len_page = static_cast<std::uint32_t>(row_len_buf->aligned_page_size());
            const std::uint32_t out_page = static_cast<std::uint32_t>(out_buf->aligned_page_size());

            const std::uint16_t w_bf16 = std::bit_cast<std::uint16_t>(bfloat16(attrs.head_weight));
            const std::uint32_t w_bf16_pair = (std::uint32_t{w_bf16} << 16U) | std::uint32_t{w_bf16};
            const std::uint32_t w_fp32_bits = std::bit_cast<std::uint32_t>(attrs.head_weight);

            return CommonRuntimeArgsPack{
                .q_buf = q_buf,
                .k_buf = k_buf,
                .kv_start_buf = kv_start_buf,
                .kv_len_buf = kv_len_buf,
                .live_buf = live_buf,
                .row_len_buf = row_len_buf,
                .out_buf = out_buf,
                .reader =
                    {
                        q_buf,
                        k_buf,
                        kv_start_buf,
                        kv_len_buf,
                        live_buf,
                        row_len_buf,
                        total_keys_t,
                        kv_start_page,
                        kv_len_page,
                        live_page,
                        row_len_page,
                        has_live_rows ? 1U : 0U,
                        w_bf16_pair,
                    },
                .writer =
                    {
                        out_buf,
                        out_page,
                    },
                .compute =
                    {
                        w_fp32_bits,
                    },
            };
        }

        template <std::size_t N>
        static void emplace_common_args(KernelDescriptor& kd, const std::array<CommonArg, N>& items) {
            KernelDescriptor::RTArgList list;
            list.reserve(N);
            for (const CommonArg& item : items) {
                std::visit([&list](auto v) { list.push_back(v); }, item);
            }
            kd.emplace_common_runtime_args(list);
        }

        template <std::size_t N>
        static void apply_common_args(Program& program, KernelHandle kernel, const std::array<CommonArg, N>& items) {
            auto& dst = GetCommonRuntimeArgs(program, kernel);
            for (std::size_t i = 0; i < N; ++i) {
                dst[i] = std::visit(
                    [](auto v) -> std::uint32_t {
                        if constexpr (std::is_same_v<decltype(v), Buffer*>) {
                            return v->address();
                        } else {
                            return v;
                        }
                    },
                    items[i]);
            }
        }

        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t&) {
            auto* dev = args.ix_q.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            const detail::QsaScanPlan plan = detail::plan_qsa_scan(info, args.pooled_keys.dtype(), attrs.fp32_scores);

            const CoreRangeSet& worker_crs = plan.worker_grid;
            const bool keys_is_bfp8 = (args.pooled_keys.dtype() == DataType::BFLOAT8_B);

            constexpr std::uint32_t cb_q = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_k = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_qk = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_w = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_meta_trisc = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_meta_brisc = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_meta_scratch = tt::CBIndex::c_6;
            constexpr std::uint32_t cb_meta_mcast = tt::CBIndex::c_7;
            constexpr std::uint32_t cb_stage = tt::CBIndex::c_8;
            constexpr std::uint32_t cb_acc = tt::CBIndex::c_16;

            constexpr std::uint32_t kSemMeta = 0U;
            constexpr std::uint32_t kSemQ = 1U;
            constexpr std::uint32_t kSemOne = 2U;

            const tt::DataFormat k_fmt = to_data_format(args.pooled_keys.dtype());
            const tt::DataFormat out_fmt = attrs.fp32_scores ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;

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

            const detail::QsaScanCbLayout& cb = plan.cb;
            add_cb(cb_q, cb.q_bytes, tt::DataFormat::Float16_b, cb.bf16_tile_bytes);
            add_cb(cb_k, cb.k_bytes, k_fmt, cb.k_tile_bytes);
            add_cb(cb_acc, cb.acc_bytes, out_fmt, cb.out_tile_bytes);
            if (!attrs.fp32_scores) {
                add_cb(cb_qk, cb.qk_bytes, tt::DataFormat::Float16_b, cb.bf16_tile_bytes);
                add_cb(cb_w, cb.w_bytes, tt::DataFormat::Float16_b, cb.bf16_tile_bytes);
            }
            add_cb(cb_meta_trisc, cb.meta_trisc_bytes, tt::DataFormat::RawUInt32, cb.meta_trisc_bytes);
            add_cb(cb_meta_brisc, cb.meta_brisc_bytes, tt::DataFormat::RawUInt32, cb.meta_brisc_bytes);
            add_cb(cb_meta_scratch, cb.meta_scratch_bytes, tt::DataFormat::RawUInt32, cb.meta_scratch_bytes);
            add_cb(cb_meta_mcast, cb.meta_mcast_bytes, tt::DataFormat::RawUInt32, cb.meta_mcast_bytes);
            add_cb(cb_stage, cb.stage_bytes, tt::DataFormat::RawUInt32, cb.stage_bytes);

            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = kSemMeta, .core_ranges = worker_crs, .initial_value = 0U});
            desc.semaphores.push_back(SemaphoreDescriptor{.id = kSemQ, .core_ranges = worker_crs, .initial_value = 0U});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = kSemOne, .core_ranges = worker_crs, .initial_value = 1U});

            // NOC_0 2D multicast bounding box across the full compute grid (self excluded by hardware).
            const CoreCoord phys0 = dev->worker_core_from_logical_core(CoreCoord{0, 0});
            std::size_t mc_x0 = phys0.x;
            std::size_t mc_y0 = phys0.y;
            std::size_t mc_x1 = phys0.x;
            std::size_t mc_y1 = phys0.y;
            for (std::uint32_t y = 0; y < plan.grid_y; ++y) {
                for (std::uint32_t x = 0; x < plan.grid_x; ++x) {
                    const CoreCoord p = dev->worker_core_from_logical_core(CoreCoord{x, y});
                    mc_x0 = std::min(mc_x0, p.x);
                    mc_y0 = std::min(mc_y0, p.y);
                    mc_x1 = std::max(mc_x1, p.x);
                    mc_y1 = std::max(mc_y1, p.y);
                }
            }

            const CommonRuntimeArgsPack rt = pack_common_runtime_args(attrs, args);

            // NCRISC (NOC_0): root (0,0) reads metadata + row_kv_len + ix_q once and 2D-multicasts across the grid;
            // active cores stream pooled_keys in double-buffered batches of B = 8 (BF16) or B = 4 (FP32) k-tiles.
            KernelDescriptor reader;
            reader.kernel_source = qsa_scan_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {
                cb_q,
                cb_k,
                cb_w,
                cb_meta_trisc,
                cb_meta_brisc,
                cb_meta_scratch,
                cb_meta_mcast,
                attrs.fp32_scores ? 1U : 0U,
                keys_is_bfp8 ? 1U : 0U,
                plan.grid_x,
                plan.total_cores,
                static_cast<std::uint32_t>(mc_x0),
                static_cast<std::uint32_t>(mc_y0),
                static_cast<std::uint32_t>(mc_x1),
                static_cast<std::uint32_t>(mc_y1),
                kSemMeta,
                kSemQ,
                kSemOne,
            };
            TensorAccessorArgs(*rt.q_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*rt.k_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*rt.kv_start_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*rt.kv_len_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*rt.live_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*rt.row_len_buf).append_to(reader.compile_time_args);
            emplace_common_args(reader, rt.reader);
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): reads multicast row_kv_len from L1, direct face-extract with inline -inf masking,
            // coalesced DRAM writes.
            KernelDescriptor writer;
            writer.kernel_source = qsa_scan_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_acc,
                cb_meta_brisc,
                cb_meta_mcast,
                cb_stage,
                attrs.fp32_scores ? 1U : 0U,
            };
            TensorAccessorArgs(*rt.out_buf).append_to(writer.compile_time_args);
            emplace_common_args(writer, rt.writer);
            writer.config = WriterConfigDescriptor{};

            // TRISC: BF16 Exact (HiFi2, packer ReLU, ELWMUL + packer L1-acc) or FP32 Numeric (HiFi4, FP32 Dest).
            KernelDescriptor compute;
            compute.kernel_source = qsa_scan_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_q,
                cb_k,
                cb_qk,
                cb_w,
                cb_acc,
                cb_meta_trisc,
                attrs.fp32_scores ? 1U : 0U,
            };
            emplace_common_args(compute, rt.compute);
            compute.config = ComputeConfigDescriptor{
                .math_fidelity = attrs.fp32_scores ? MathFidelity::HiFi4 : MathFidelity::HiFi2,
                .fp32_dest_acc_en = attrs.fp32_scores,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false,
            };

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& /*out*/,
            const std::optional<ttnn::MeshCoordinate>&) {
            const CommonRuntimeArgsPack rt = pack_common_runtime_args(attrs, args);
            apply_common_args(program, kReaderKernel, rt.reader);
            apply_common_args(program, kWriterKernel, rt.writer);
            apply_common_args(program, kComputeKernel, rt.compute);
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_args(const operation_attributes_t& attrs, const tensor_args_t& args) {
        auto* dev = args.ix_q.device();
        if (dev == nullptr) {
            throw std::invalid_argument("qsa_scan: ix_q must be on a device");
        }
        if (args.pooled_keys.device() == nullptr || args.pooled_keys.device() != dev) {
            throw std::invalid_argument("qsa_scan: pooled_keys must be on the same device as ix_q");
        }
        if (args.row_kv_len.device() == nullptr || args.row_kv_len.device() != dev) {
            throw std::invalid_argument("qsa_scan: row_kv_len must be on the same device as ix_q");
        }
        if (args.scores_out.device() == nullptr || args.scores_out.device() != dev) {
            throw std::invalid_argument("qsa_scan: scores_out must be on the same device as ix_q");
        }

        validate_u32_scalar_dram(args.kv_start, dev, "kv_start");
        validate_u32_scalar_dram(args.kv_len, dev, "kv_len");
        if (args.live_rows_table.has_value()) {
            validate_u32_scalar_dram(*args.live_rows_table, dev, "live_rows_table");
        }

        // ix_q: [1, 4, 32, 128] BFLOAT16 TILE DRAM interleaved
        if (args.ix_q.dtype() != DataType::BFLOAT16) {
            throw std::invalid_argument("qsa_scan: ix_q must have BFLOAT16 dtype");
        }
        if (args.ix_q.layout() != Layout::TILE) {
            throw std::invalid_argument("qsa_scan: ix_q must have TILE layout");
        }
        if (!is_dram_interleaved(args.ix_q)) {
            throw std::invalid_argument("qsa_scan: ix_q must be DRAM INTERLEAVED");
        }
        {
            const auto& s = args.ix_q.logical_shape();
            if (s.rank() != 4U || s[0] != 1U || s[1] != detail::kQsaScanHeads || s[2] != detail::kQsaScanRows ||
                s[3] != detail::kQsaScanDim) {
                throw std::invalid_argument("qsa_scan: ix_q shape must be [1, 4, 32, 128]");
            }
        }

        // pooled_keys: [1, 1, T, 128] BFLOAT8_B or BFLOAT16 TILE DRAM interleaved, T > 0, T % 32 == 0
        if (args.pooled_keys.dtype() != DataType::BFLOAT8_B && args.pooled_keys.dtype() != DataType::BFLOAT16) {
            throw std::invalid_argument("qsa_scan: pooled_keys must have BFLOAT8_B or BFLOAT16 dtype");
        }
        if (args.pooled_keys.layout() != Layout::TILE) {
            throw std::invalid_argument("qsa_scan: pooled_keys must have TILE layout");
        }
        if (!is_dram_interleaved(args.pooled_keys)) {
            throw std::invalid_argument("qsa_scan: pooled_keys must be DRAM INTERLEAVED");
        }
        std::uint32_t total_keys_t = 0U;
        {
            const auto& s = args.pooled_keys.logical_shape();
            if (s.rank() != 4U || s[0] != 1U || s[1] != 1U || s[2] == 0U || (s[2] % detail::kQsaScanTile) != 0U ||
                s[3] != detail::kQsaScanDim) {
                throw std::invalid_argument(
                    "qsa_scan: pooled_keys shape must be [1, 1, T, 128] with T > 0 and T % 32 == 0");
            }
            total_keys_t = static_cast<std::uint32_t>(s[2]);
        }

        // row_kv_len: [32] UINT32 ROW_MAJOR DRAM interleaved
        if (args.row_kv_len.dtype() != DataType::UINT32) {
            throw std::invalid_argument("qsa_scan: row_kv_len must have UINT32 dtype");
        }
        if (args.row_kv_len.layout() != Layout::ROW_MAJOR) {
            throw std::invalid_argument("qsa_scan: row_kv_len must have ROW_MAJOR layout");
        }
        if (!is_dram_interleaved(args.row_kv_len)) {
            throw std::invalid_argument("qsa_scan: row_kv_len must be DRAM INTERLEAVED");
        }
        {
            const auto& s = args.row_kv_len.logical_shape();
            if (s.rank() != 1U || s[0] != detail::kQsaScanRows) {
                throw std::invalid_argument("qsa_scan: row_kv_len shape must be [32]");
            }
        }

        // scores_out: [1, 1, 32, T] BF16 (fp32_scores=false) or FP32 (fp32_scores=true) ROW_MAJOR DRAM interleaved
        const DataType expected_out_dt = attrs.fp32_scores ? DataType::FLOAT32 : DataType::BFLOAT16;
        if (args.scores_out.dtype() != expected_out_dt) {
            throw std::invalid_argument(
                attrs.fp32_scores ? "qsa_scan: scores_out must have FLOAT32 dtype when fp32_scores=true"
                                  : "qsa_scan: scores_out must have BFLOAT16 dtype when fp32_scores=false");
        }
        if (args.scores_out.layout() != Layout::ROW_MAJOR) {
            throw std::invalid_argument("qsa_scan: scores_out must have ROW_MAJOR layout");
        }
        if (!is_dram_interleaved(args.scores_out)) {
            throw std::invalid_argument("qsa_scan: scores_out must be DRAM INTERLEAVED");
        }
        {
            const auto& s = args.scores_out.logical_shape();
            if (s.rank() != 4U || s[0] != 1U || s[1] != 1U || s[2] != detail::kQsaScanRows || s[3] != total_keys_t) {
                throw std::invalid_argument("qsa_scan: scores_out shape must be [1, 1, 32, T] matching pooled_keys");
            }
        }

        // Aliasing checks: scores_out must not alias any input tensor (exact buffer or same DRAM address).
        const Buffer* out_buf = args.scores_out.buffer();
        const auto aliases_out = [out_buf](const Buffer* in_buf) {
            return in_buf == out_buf || in_buf->address() == out_buf->address();
        };
        if (aliases_out(args.ix_q.buffer())) {
            throw std::invalid_argument("qsa_scan: scores_out must not alias ix_q");
        }
        if (aliases_out(args.pooled_keys.buffer())) {
            throw std::invalid_argument("qsa_scan: scores_out must not alias pooled_keys");
        }
        if (aliases_out(args.kv_start.buffer())) {
            throw std::invalid_argument("qsa_scan: scores_out must not alias kv_start");
        }
        if (aliases_out(args.kv_len.buffer())) {
            throw std::invalid_argument("qsa_scan: scores_out must not alias kv_len");
        }
        if (aliases_out(args.row_kv_len.buffer())) {
            throw std::invalid_argument("qsa_scan: scores_out must not alias row_kv_len");
        }
        if (args.live_rows_table.has_value() && aliases_out(args.live_rows_table->buffer())) {
            throw std::invalid_argument("qsa_scan: scores_out must not alias live_rows_table");
        }

        const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
        (void)detail::plan_qsa_scan(info, args.pooled_keys.dtype(), attrs.fp32_scores);
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.scores_out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.scores_out;
    }

    // Program hash covers only the 4 compiled binary variants ({BF16, FP32} x {BFP8_B, BF16}); T, head_weight,
    // page sizes, and live_rows_table presence flow through common_runtime_args.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.fp32_scores,
            args.pooled_keys.dtype(),
            args.ix_q.memory_config(),
            args.pooled_keys.memory_config(),
            args.scores_out.memory_config());
    }
};

}  // namespace

void qsa_scan(
    const ttnn::Tensor& ix_q,
    const ttnn::Tensor& pooled_keys,
    const ttnn::Tensor& kv_start,
    const ttnn::Tensor& kv_len,
    const ttnn::Tensor& row_kv_len,
    const ttnn::Tensor& scores_out,
    const QsaScanConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table) {
    QsaScanDeviceOperation::operation_attributes_t attrs{
        .fp32_scores = cfg.fp32_scores,
        .head_weight = cfg.head_weight,
    };
    QsaScanDeviceOperation::tensor_args_t args{
        .ix_q = ix_q,
        .pooled_keys = pooled_keys,
        .kv_start = kv_start,
        .kv_len = kv_len,
        .row_kv_len = row_kv_len,
        .scores_out = scores_out,
        .live_rows_table = std::move(live_rows_table),
    };
    QsaScanDeviceOperation::validate_args(attrs, args);
    ttnn::device_operation::launch<QsaScanDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
