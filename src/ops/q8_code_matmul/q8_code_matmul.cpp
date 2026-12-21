// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/q8_code_matmul.hpp"

#include <algorithm>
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
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/dense_stream/plan.hpp"
#include "ops/q8_code_matmul/plan.hpp"
#include "ops/q8_code_matmul/q8_code_matmul_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t kCbIn0 = tt::CBIndex::c_0;
constexpr std::uint32_t kCbW = tt::CBIndex::c_1;
constexpr std::uint32_t kCbS = tt::CBIndex::c_2;
constexpr std::uint32_t kCbScr = tt::CBIndex::c_3;
constexpr std::uint32_t kCbOut = tt::CBIndex::c_16;
constexpr std::uint32_t kSemIn0 = 0;
constexpr KernelHandle kReaderKernel = 0;
constexpr KernelHandle kWriterKernel = 1;

tt::DataFormat to_data_format(ttnn::DataType dt) {
    switch (dt) {
        case ttnn::DataType::BFLOAT16: return tt::DataFormat::Float16_b;
        case ttnn::DataType::FLOAT32: return tt::DataFormat::Float32;
        case ttnn::DataType::BFLOAT8_B: return tt::DataFormat::Bfp8_b;
        case ttnn::DataType::UINT16: return tt::DataFormat::UInt16;
        default: throw std::invalid_argument("q8_code_matmul: unsupported DataType");
    }
}

void validate_rank_at_least_2(const ttnn::Shape& s, const char* name) {
    if (s.rank() < 2) {
        throw std::invalid_argument(std::string("q8_code_matmul: ") + name + " must have rank >= 2");
    }
}

void validate_unit_batch_dims(const ttnn::Shape& s, const char* name) {
    validate_rank_at_least_2(s, name);
    for (std::size_t i = 0; i + 2 < s.rank(); ++i) {
        if (s[i] != 1) {
            throw std::invalid_argument(std::string("q8_code_matmul: ") + name + " leading batch dimensions must be 1");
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

Q8CodeMatmulConfig to_config(
    const std::uint32_t layout,
    const std::uint32_t placement,
    const MathFidelity fidelity,
    const std::uint32_t m_live,
    const std::uint32_t cores_per_bank,
    const std::uint32_t blk_k,
    const std::uint32_t ring_depth) {
    Q8CodeMatmulConfig cfg;
    cfg.layout = static_cast<DenseStreamLayout>(layout);
    cfg.placement = static_cast<DenseStreamPlacement>(placement);
    cfg.fidelity = fidelity;
    cfg.m_live = m_live;
    cfg.cores_per_bank = cores_per_bank;
    cfg.blk_k = blk_k;
    cfg.ring_depth = ring_depth;
    return cfg;
}

struct Q8CodeMatmulDeviceOperation {
    struct operation_attributes_t {
        DenseStreamLayout layout = DenseStreamLayout::BankLocalNMajor;
        DenseStreamPlacement placement = DenseStreamPlacement::Direct16c;
        MathFidelity fidelity = MathFidelity::HiFi4;
        std::uint32_t m_live = 1;
        std::uint32_t cores_per_bank = 0;
        std::uint32_t blk_k = 0;
        std::uint32_t ring_depth = 0;
        std::uint32_t k = 0;
        std::uint32_t n = 0;
        std::uint32_t row_tile_offset = 0;
        bool chunk_rows = false;
    };
    struct tensor_args_t {
        const Tensor& x;
        const Tensor& code;
        const Tensor& scale;
        std::optional<Tensor> out;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            auto* dev = args.x.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            const Q8CodeMatmulConfig cfg = to_config(
                static_cast<std::uint32_t>(attrs.layout),
                static_cast<std::uint32_t>(attrs.placement),
                attrs.fidelity,
                attrs.m_live,
                attrs.cores_per_bank,
                attrs.blk_k,
                attrs.ring_depth);
            const Q8CodeMatmulPlan plan = plan_q8_code_matmul(attrs.k, attrs.n, info, cfg, args.x.dtype(), out.dtype());
            const DenseStreamPlan& dp = plan.dense;

            const CoreRangeSet worker_crs = detail::cores_to_range_set(dp.cores);
            const bool in0_sharded = is_l1_height_sharded(args.x);
            const bool out_sharded = is_l1_width_sharded(out);
            const bool out_fp32 = out.dtype() == ttnn::DataType::FLOAT32;
            const std::uint32_t m_live_eff = attrs.chunk_rows ? 32U : attrs.m_live;

            const tt::DataFormat x_fmt = to_data_format(args.x.dtype());
            const tt::DataFormat out_fmt = to_data_format(out.dtype());
            const std::uint32_t x_tile = detail::dense_stream_tile_bytes(args.x.dtype());
            const std::uint32_t out_tile = detail::dense_stream_tile_bytes(out.dtype());
            constexpr std::uint32_t w_tile = kQ8CodeTileBytes;
            constexpr std::uint32_t s_tile = detail::kQ8ScaleCbTileBytes;
            constexpr std::uint32_t strip_bytes = static_cast<std::uint32_t>(kQ8ScaleStripBytes);

            ProgramDescriptor desc;

            // CB 0: activation x (sharded zero-copy or transient L1 buffer).
            if (in0_sharded) {
                desc.cbs.push_back(cb_descriptor_from_sharded_tensor(kCbIn0, args.x));
            } else {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = dp.kt * x_tile,
                    .core_ranges = worker_crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(kCbIn0),
                        .data_format = x_fmt,
                        .page_size = x_tile,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            }

            // CB 1: bfp8_b code tile ring buffer.
            desc.cbs.push_back(CBDescriptor{
                .total_size = dp.ring_depth * dp.blk_k * w_tile,
                .core_ranges = worker_crs,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(kCbW),
                    .data_format = tt::DataFormat::Bfp8_b,
                    .page_size = w_tile,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            // CB 2: FP32 scale tile ring buffer (row 0 widened exactly by the reader).
            desc.cbs.push_back(CBDescriptor{
                .total_size = dp.ring_depth * dp.blk_k * s_tile,
                .core_ranges = worker_crs,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(kCbS),
                    .data_format = tt::DataFormat::Float32,
                    .page_size = s_tile,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            // CB 3: raw 64-byte scale strip scratch (one chunk).
            desc.cbs.push_back(CBDescriptor{
                .total_size = dp.blk_k * strip_bytes,
                .core_ranges = worker_crs,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(kCbScr),
                    .data_format = tt::DataFormat::UInt16,
                    .page_size = strip_bytes,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            // CB 16: output (sharded zero-copy or 4-tile circular buffer).
            if (out_sharded) {
                desc.cbs.push_back(cb_descriptor_from_sharded_tensor(kCbOut, out));
            } else {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = 4U * out_tile,
                    .core_ranges = worker_crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(kCbOut),
                        .data_format = out_fmt,
                        .page_size = out_tile,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            }

            if (!in0_sharded) {
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = kSemIn0, .core_ranges = worker_crs, .initial_value = 0});
            }

            // NCRISC (NOC_0): code + scale reader.
            KernelDescriptor reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.kernel_source =
                std::string(q8_code_matmul_kernels::scale_read_helper) + q8_code_matmul_kernels::nmajor_reader;
            reader.compile_time_args = {
                kCbW,
                kCbS,
                kCbScr,
                dp.kt,
                dp.blk_k,
                w_tile,
                s_tile,
                strip_bytes,
            };
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): activation fanout + output writer.
            KernelDescriptor writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.kernel_source = q8_code_matmul_kernels::nmajor_writer;
            writer.compile_time_args = {
                kCbIn0,
                kCbOut,
                dp.kt,
                x_tile,
                out_tile,
                in0_sharded ? 1U : 0U,
                out_sharded ? 1U : 0U,
                m_live_eff,
                kSemIn0,
                dp.nt};
            TensorAccessorArgs(*args.x.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*out.buffer()).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            // TRISC: HiFi4 code dot, exact FP32 scale apply, ascending FP32 accumulate, pack.
            KernelDescriptor compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.kernel_source =
                std::string(q8_code_matmul_kernels::scale_apply_helper) + q8_code_matmul_kernels::nmajor_compute;
            compute.compile_time_args = {kCbIn0, kCbW, kCbS, kCbOut, dp.kt, dp.blk_k, out_fp32 ? 1U : 0U};
            ComputeConfigDescriptor cc{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[kCbS] = UnpackToDestMode::UnpackToDestFp32;
            compute.config = cc;

            std::vector<CoreCoord> phys(dp.total_cores);
            for (std::uint32_t i = 0; i < dp.total_cores; ++i) {
                phys[i] = dev->worker_core_from_logical_core(dp.cores[i]);
            }
            const auto tree = build_fanout_tree(dp.total_cores);

            for (std::uint32_t cid = 0; cid < dp.total_cores; ++cid) {
                const CoreCoord c = dp.cores[cid];
                const std::uint32_t ns = dp.core_n_start[cid];
                const std::uint32_t ne = dp.core_n_end[cid];
                reader.emplace_runtime_args(c, {args.code.buffer(), args.scale.buffer(), dp.core_bank[cid], ns, ne});

                std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                w_args.reserve(8 + tree[cid].size() * 2);
                w_args.emplace_back(args.x.buffer());
                w_args.emplace_back(out.buffer());
                w_args.emplace_back(ns);
                w_args.emplace_back(ne);
                w_args.emplace_back(dp.core_out_tile_base[cid]);
                w_args.emplace_back(cid);
                w_args.emplace_back(static_cast<std::uint32_t>(tree[cid].size()));
                w_args.emplace_back(attrs.row_tile_offset);
                for (const std::uint32_t dst_id : tree[cid]) {
                    w_args.emplace_back(static_cast<std::uint32_t>(phys[dst_id].x));
                    w_args.emplace_back(static_cast<std::uint32_t>(phys[dst_id].y));
                }
                writer.emplace_runtime_args(c, w_args);
                compute.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{ne - ns});
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }

        // On a cache hit: re-apply tensor addresses (x/code/scale/out), the hash-excluded row-tile batch offset
        // (so every 32-row batch of a Chunk Step shares one cached program), and the dynamic CB base addresses
        // when x/out are L1-sharded. All other runtime args depend only on hashed attrs/shapes and the device.
        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            auto* dev = args.x.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            const Q8CodeMatmulConfig cfg = to_config(
                static_cast<std::uint32_t>(attrs.layout),
                static_cast<std::uint32_t>(attrs.placement),
                attrs.fidelity,
                attrs.m_live,
                attrs.cores_per_bank,
                attrs.blk_k,
                attrs.ring_depth);
            const Q8CodeMatmulPlan plan = plan_q8_code_matmul(attrs.k, attrs.n, info, cfg, args.x.dtype(), out.dtype());
            const DenseStreamPlan& dp = plan.dense;

            const std::uint32_t code_addr = args.code.buffer()->address();
            const std::uint32_t scale_addr = args.scale.buffer()->address();
            const std::uint32_t x_addr = args.x.buffer()->address();
            const std::uint32_t out_addr = out.buffer()->address();

            if (is_l1_height_sharded(args.x)) {
                for (const auto& cb : program.circular_buffers()) {
                    if (cb->buffer_indices().contains(static_cast<std::uint8_t>(kCbIn0))) {
                        UpdateDynamicCircularBufferAddress(program, cb->id(), *args.x.buffer());
                        break;
                    }
                }
            }
            if (is_l1_width_sharded(out)) {
                for (const auto& cb : program.circular_buffers()) {
                    if (cb->buffer_indices().contains(static_cast<std::uint8_t>(kCbOut))) {
                        UpdateDynamicCircularBufferAddress(program, cb->id(), *out.buffer());
                        break;
                    }
                }
            }

            for (std::uint32_t cid = 0; cid < dp.total_cores; ++cid) {
                const CoreCoord c = dp.cores[cid];
                auto& r = GetRuntimeArgs(program, kReaderKernel, c);
                r[0] = code_addr;
                r[1] = scale_addr;
                auto& w = GetRuntimeArgs(program, kWriterKernel, c);
                w[0] = x_addr;
                w[1] = out_addr;
                w[7] = attrs.row_tile_offset;
            }
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate(const operation_attributes_t& attrs, const tensor_args_t& args) {
        if (!args.out.has_value()) {
            throw std::invalid_argument("q8_code_matmul: preallocated out tensor is required");
        }
        const Tensor& out = *args.out;
        if (args.x.device() == nullptr || args.code.device() == nullptr || args.scale.device() == nullptr ||
            out.device() == nullptr || args.x.device() != args.code.device() ||
            args.x.device() != args.scale.device() || args.x.device() != out.device()) {
            throw std::invalid_argument("q8_code_matmul: all tensors must be on the same device");
        }
        if (args.x.layout() != Layout::TILE || args.code.layout() != Layout::TILE || out.layout() != Layout::TILE) {
            throw std::invalid_argument("q8_code_matmul: x, code and out must have TILE layout");
        }
        if (args.scale.layout() != Layout::ROW_MAJOR) {
            throw std::invalid_argument("q8_code_matmul: scale must have ROW_MAJOR layout");
        }
        if (args.code.dtype() != ttnn::DataType::BFLOAT8_B) {
            throw std::invalid_argument("q8_code_matmul: code dtype must be BFLOAT8_B");
        }
        if (args.scale.dtype() != ttnn::DataType::UINT16) {
            throw std::invalid_argument("q8_code_matmul: scale dtype must be UINT16");
        }

        const auto& x_shape = args.x.logical_shape();
        const auto& code_shape = args.code.logical_shape();
        const auto& scale_shape = args.scale.logical_shape();
        const auto& out_shape = out.logical_shape();
        validate_unit_batch_dims(x_shape, "x");
        validate_unit_batch_dims(code_shape, "code");
        validate_unit_batch_dims(out_shape, "out");
        if (scale_shape.rank() != 4 || scale_shape[0] != 1 || scale_shape[1] != 1) {
            throw std::invalid_argument("q8_code_matmul: scale shape must be [1, 1, nt_per_bank, banks * kt * 32]");
        }
        if (x_shape[-1] != attrs.k || out_shape[-1] != attrs.n) {
            throw std::invalid_argument("q8_code_matmul: x/out trailing dimensions do not match K/N");
        }

        auto* dev = args.x.device();
        const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
        const Q8CodeMatmulConfig cfg = to_config(
            static_cast<std::uint32_t>(attrs.layout),
            static_cast<std::uint32_t>(attrs.placement),
            attrs.fidelity,
            attrs.m_live,
            attrs.cores_per_bank,
            attrs.blk_k,
            attrs.ring_depth);
        const Q8CodeMatmulPlan plan = plan_q8_code_matmul(attrs.k, attrs.n, info, cfg, args.x.dtype(), out.dtype());
        const DenseStreamPlan& dp = plan.dense;
        const Q8CodeGeometry& geom = plan.geometry;

        if (code_shape[-2] != geom.nt_per_bank * kQ8CodeTile || code_shape[-1] != geom.banks * attrs.k) {
            throw std::invalid_argument("q8_code_matmul: code shape must be [..., nt_per_bank * 32, banks * K]");
        }
        if (args.code.memory_config() != q8_code_weight_memory_config(plan, *dev)) {
            throw std::invalid_argument("q8_code_matmul: code memory config does not match the plan");
        }
        if (scale_shape[2] != geom.nt_per_bank || scale_shape[3] != geom.banks * geom.kt * 32U) {
            throw std::invalid_argument("q8_code_matmul: scale shape must be [1, 1, nt_per_bank, banks * kt * 32]");
        }
        if (args.scale.memory_config() != q8_code_scale_memory_config(plan, *dev)) {
            throw std::invalid_argument("q8_code_matmul: scale memory config does not match the plan");
        }
        const std::uint64_t expected_scale_elems =
            static_cast<std::uint64_t>(geom.nt_per_bank) * geom.banks * geom.kt * 32U;
        if (scale_shape.volume() != expected_scale_elems) {
            throw std::invalid_argument("q8_code_matmul: scale tensor volume does not match the plan");
        }

        const bool x_interleaved = args.x.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
        const bool out_interleaved = out.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;

        if (attrs.chunk_rows) {
            if (!x_interleaved || !out_interleaved) {
                throw std::invalid_argument("q8_code_matmul: R > 32 chunk rows require interleaved x and out");
            }
            if (x_shape[-2] <= 32U || x_shape[-2] % 32U != 0U) {
                throw std::invalid_argument("q8_code_matmul: R > 32 must be a multiple of 32");
            }
            if (out_shape[-2] != x_shape[-2]) {
                throw std::invalid_argument("q8_code_matmul: out rows must match x rows");
            }
        } else if (x_interleaved) {
            if (x_shape[-2] < attrs.m_live || x_shape[-2] > 32U) {
                throw std::invalid_argument("q8_code_matmul: interleaved x rows must be in [m_live, 32]");
            }
            if (out_shape[-2] != x_shape[-2] || out_shape[-2] < attrs.m_live || out_shape[-2] > 32U) {
                throw std::invalid_argument("q8_code_matmul: interleaved out rows must match x rows");
            }
        } else if (args.x.memory_config() == input_l1_memory_config(dp)) {
            if (x_shape[-2] != dp.total_cores * 32U) {
                throw std::invalid_argument("q8_code_matmul: L1-sharded x rows must equal total_cores * 32");
            }
            if (out_shape[-2] < attrs.m_live || out_shape[-2] > 32U) {
                throw std::invalid_argument("q8_code_matmul: out rows must be in [m_live, 32]");
            }
        } else {
            throw std::invalid_argument(
                "q8_code_matmul: x memory config must be INTERLEAVED or match input_l1_memory_config(plan)");
        }

        if (!attrs.chunk_rows && !out_interleaved) {
            if (dp.nt % dp.total_cores != 0 || out.memory_config() != output_l1_memory_config(dp)) {
                throw std::invalid_argument(
                    "q8_code_matmul: out memory config must be INTERLEAVED or match output_l1_memory_config(plan)");
            }
        }

        if (out.buffer() == args.x.buffer() || out.buffer() == args.code.buffer() ||
            out.buffer() == args.scale.buffer() || args.code.buffer() == args.scale.buffer() ||
            args.x.buffer() == args.code.buffer() || args.x.buffer() == args.scale.buffer()) {
            throw std::invalid_argument("q8_code_matmul: tensors must not alias");
        }
    }

    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        validate(attrs, args);
    }

    static void validate_on_program_cache_hit(const operation_attributes_t& attrs, const tensor_args_t& args) {
        validate(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.out->tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return *args.out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.layout,
            attrs.placement,
            attrs.fidelity,
            attrs.m_live,
            attrs.cores_per_bank,
            attrs.blk_k,
            attrs.ring_depth,
            attrs.k,
            attrs.n,
            attrs.chunk_rows,
            args.x.dtype(),
            args.x.layout(),
            args.x.memory_config(),
            args.x.logical_shape(),
            args.code.dtype(),
            args.code.layout(),
            args.code.memory_config(),
            args.code.logical_shape(),
            args.scale.dtype(),
            args.scale.layout(),
            args.scale.memory_config(),
            args.scale.logical_shape(),
            args.out->dtype(),
            args.out->layout(),
            args.out->memory_config(),
            args.out->logical_shape());
    }
};

}  // namespace

void q8_code_matmul(
    const ttnn::Tensor& x,
    const ttnn::Tensor& code,
    const ttnn::Tensor& scale,
    const ttnn::Tensor& out,
    const Q8CodeMatmulConfig& cfg) {
    if (x.device() == nullptr || code.device() == nullptr || scale.device() == nullptr || out.device() == nullptr) {
        throw std::invalid_argument("q8_code_matmul: all tensors must be on a device");
    }
    validate_rank_at_least_2(x.logical_shape(), "x");
    validate_rank_at_least_2(out.logical_shape(), "out");
    const std::uint32_t k = x.logical_shape()[-1];
    const std::uint32_t n = out.logical_shape()[-1];

    const bool x_l1_sharded = is_l1_height_sharded(x);
    const std::uint32_t x_rows = x.logical_shape()[-2];
    const bool chunk_rows = !x_l1_sharded && x_rows > 32U;
    if (chunk_rows && x_rows % 32U != 0U) {
        throw std::invalid_argument("q8_code_matmul: R > 32 must be a multiple of 32");
    }

    const Q8CodeMatmulDeviceOperation::operation_attributes_t base_attrs{
        .layout = cfg.layout,
        .placement = cfg.placement,
        .fidelity = cfg.fidelity,
        .m_live = cfg.m_live,
        .cores_per_bank = cfg.cores_per_bank,
        .blk_k = cfg.blk_k,
        .ring_depth = cfg.ring_depth,
        .k = k,
        .n = n,
        .row_tile_offset = 0,
        .chunk_rows = chunk_rows,
    };

    const std::uint32_t batches = chunk_rows ? x_rows / 32U : 1U;
    for (std::uint32_t b = 0; b < batches; ++b) {
        auto attrs = base_attrs;
        attrs.row_tile_offset = b;
        Q8CodeMatmulDeviceOperation::tensor_args_t args{.x = x, .code = code, .scale = scale, .out = out};
        ttnn::device_operation::launch<Q8CodeMatmulDeviceOperation>(attrs, args);
    }
}

}  // namespace ttiom::ops
