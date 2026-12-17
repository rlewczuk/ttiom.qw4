// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/dense_stream.hpp"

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
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "dense/compute_config.hpp"
#include "ops/dense_stream/dense_stream_kernel_sources.hpp"
#include "ops/dense_stream/plan.hpp"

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
        default: throw std::invalid_argument("dense_stream: unsupported DataType");
    }
}

void validate_rank_at_least_2(const ttnn::Shape& s, const char* name) {
    if (s.rank() < 2) {
        throw std::invalid_argument(std::string("dense_stream: ") + name + " must have rank >= 2");
    }
}

void validate_unit_batch_dims(const ttnn::Shape& s, const char* name) {
    validate_rank_at_least_2(s, name);
    for (std::size_t i = 0; i + 2 < s.rank(); ++i) {
        if (s[i] != 1) {
            throw std::invalid_argument(std::string("dense_stream: ") + name + " leading batch dimensions must be 1");
        }
    }
}

// 2-level fanout tree over [0, n_cores): returns dst core indices for each cid.
std::vector<std::vector<std::uint32_t>> build_fanout_tree(std::uint32_t n_cores) {
    std::vector<std::vector<std::uint32_t>> dsts(n_cores);
    if (n_cores <= 1) {
        return dsts;
    }
    const std::uint32_t stride =
        std::max<std::uint32_t>(2U, static_cast<std::uint32_t>(std::ceil(std::sqrt(static_cast<double>(n_cores)))));
    // Core 0 sends to level-1 roots first, then its own level-2 leaves.
    for (std::uint32_t r = stride; r < n_cores; r += stride) {
        dsts[0].push_back(r);
    }
    for (std::uint32_t l = 1; l < std::min(stride, n_cores); ++l) {
        dsts[0].push_back(l);
    }
    // Each level-1 root sends to its level-2 leaves.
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

struct DenseStreamDeviceOperation {
    struct operation_attributes_t {
        DenseStreamLayout layout = DenseStreamLayout::BankLocalNMajor;
        DenseStreamPlacement placement = DenseStreamPlacement::Direct16c;
        MathFidelity fidelity = MathFidelity::HiFi4;
        std::uint32_t m_live = 1;
        std::uint32_t cores_per_bank = 0;
        std::uint32_t blk_k = 0;
        std::uint32_t ring_depth = 0;
        std::uint32_t group_k_tiles = 4;
        bool use_trid_ring = false;
        std::uint32_t k = 0;
        std::uint32_t n = 0;
    };
    struct tensor_args_t {
        const Tensor& x;
        const Tensor& w;
        std::optional<Tensor> out;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            auto* dev = args.x.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            DenseStreamConfig cfg;
            cfg.layout = attrs.layout;
            cfg.placement = attrs.placement;
            cfg.fidelity = attrs.fidelity;
            cfg.m_live = attrs.m_live;
            cfg.cores_per_bank = attrs.cores_per_bank;
            cfg.blk_k = attrs.blk_k;
            cfg.ring_depth = attrs.ring_depth;
            cfg.group_k_tiles = attrs.group_k_tiles;
            cfg.use_trid_ring = attrs.use_trid_ring;

            const DenseStreamPlan p =
                plan_dense_stream(attrs.k, attrs.n, info, cfg, args.x.dtype(), args.w.dtype(), out.dtype());

            const CoreRangeSet worker_crs = detail::cores_to_range_set(p.cores);
            const bool in0_sharded = is_l1_height_sharded(args.x);
            const bool out_sharded = is_l1_width_sharded(out);

            constexpr std::uint32_t cb_in0 = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_w = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_part = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;
            constexpr std::uint32_t sem_in0 = 0;

            const bool is_rotating = (p.layout == DenseStreamLayout::RotatingBank);
            const bool use_part = is_rotating && (p.cols_per_worker > 4);

            const tt::DataFormat x_fmt = to_data_format(args.x.dtype());
            const tt::DataFormat w_fmt = to_data_format(args.w.dtype());
            const tt::DataFormat out_fmt = to_data_format(out.dtype());
            const std::uint32_t x_tile = detail::dense_stream_tile_bytes(args.x.dtype());
            const std::uint32_t w_tile = detail::dense_stream_tile_bytes(args.w.dtype());
            const std::uint32_t out_tile = detail::dense_stream_tile_bytes(out.dtype());

            ProgramDescriptor desc;

            // CB 0: activation x (sharded zero-copy or transient L1 buffer).
            if (in0_sharded) {
                CBDescriptor cb0 = cb_descriptor_from_sharded_tensor(cb_in0, args.x);
                desc.cbs.push_back(std::move(cb0));
            } else {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = p.kt * x_tile,
                    .core_ranges = worker_crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(cb_in0),
                        .data_format = x_fmt,
                        .page_size = x_tile,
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

            // CB 2: FP32 partials for RotatingBank when cols_per_worker > 4.
            if (use_part) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = p.cols_per_worker * 4096U,
                    .core_ranges = worker_crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(cb_part),
                        .data_format = tt::DataFormat::Float32,
                        .page_size = 4096U,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            }

            // CB 16: output (sharded zero-copy or 4-tile circular buffer).
            if (out_sharded) {
                CBDescriptor cb16 = cb_descriptor_from_sharded_tensor(cb_out, out);
                desc.cbs.push_back(std::move(cb16));
            } else {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = 4U * out_tile,
                    .core_ranges = worker_crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(cb_out),
                        .data_format = out_fmt,
                        .page_size = out_tile,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            }

            if (!in0_sharded) {
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = sem_in0, .core_ranges = worker_crs, .initial_value = 0});
            }

            // NCRISC (NOC_0): DRAM weight reader.
            KernelDescriptor reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            if (is_rotating) {
                reader.kernel_source = dense_stream_kernels::rotating_reader;
                reader.compile_time_args = {cb_w, p.kt, p.blk_k, w_tile, p.banks, p.group_k_tiles, p.cols_per_worker};
            } else {
                reader.kernel_source = dense_stream_kernels::nmajor_reader;
                reader.compile_time_args = {cb_w, p.kt, p.blk_k, w_tile, p.ring_depth, p.use_trid_ring ? 1U : 0U};
            }
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): activation fanout + output writer.
            KernelDescriptor writer;
            writer.kernel_source = dense_stream_kernels::nmajor_writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_in0,
                cb_out,
                p.kt,
                x_tile,
                out_tile,
                in0_sharded ? 1U : 0U,
                out_sharded ? 1U : 0U,
                p.m_live,
                sem_in0};
            TensorAccessorArgs(*args.x.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*out.buffer()).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            // TRISC: matmul compute.
            KernelDescriptor compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            ComputeConfigDescriptor cc{
                .math_fidelity = p.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            if (is_rotating) {
                compute.kernel_source = dense_stream_kernels::rotating_compute;
                compute.compile_time_args = {
                    cb_in0, cb_w, cb_part, cb_out, p.kt, p.blk_k, p.group_k_tiles, use_part ? 1U : 0U};
                if (use_part) {
                    cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
                    cc.unpack_to_dest_mode[cb_part] = UnpackToDestMode::UnpackToDestFp32;
                }
            } else {
                compute.kernel_source = dense_stream_kernels::nmajor_compute;
                compute.compile_time_args = {cb_in0, cb_w, cb_out, p.kt, p.blk_k};
            }
            compute.config = cc;

            // Physical NOC coordinates for 2-level fanout tree.
            std::vector<CoreCoord> phys(p.total_cores);
            for (std::uint32_t i = 0; i < p.total_cores; ++i) {
                phys[i] = dev->worker_core_from_logical_core(p.cores[i]);
            }
            const auto tree = build_fanout_tree(p.total_cores);

            for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                const CoreCoord c = p.cores[cid];
                const std::uint32_t ns = p.core_n_start[cid];
                const std::uint32_t ne = p.core_n_end[cid];
                if (is_rotating) {
                    reader.emplace_runtime_args(c, {args.w.buffer(), cid, ns, ne});
                } else {
                    reader.emplace_runtime_args(c, {args.w.buffer(), p.core_bank[cid], ns, ne});
                }

                std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                w_args.reserve(7 + tree[cid].size() * 2);
                w_args.emplace_back(args.x.buffer());
                w_args.emplace_back(out.buffer());
                w_args.emplace_back(ns);
                w_args.emplace_back(ne);
                w_args.emplace_back(p.core_out_tile_base[cid]);
                w_args.emplace_back(cid);
                w_args.emplace_back(static_cast<std::uint32_t>(tree[cid].size()));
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
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        if (!args.out.has_value()) {
            throw std::invalid_argument("dense_stream: preallocated out tensor is required");
        }
        const Tensor& out = *args.out;
        if (args.x.device() == nullptr || args.w.device() == nullptr || out.device() == nullptr ||
            args.x.device() != args.w.device() || args.x.device() != out.device()) {
            throw std::invalid_argument("dense_stream: all tensors must be on the same device");
        }
        if (args.x.layout() != Layout::TILE || args.w.layout() != Layout::TILE || out.layout() != Layout::TILE) {
            throw std::invalid_argument("dense_stream: all tensors must have TILE layout");
        }
        if (out.buffer() == args.x.buffer() || out.buffer() == args.w.buffer()) {
            throw std::invalid_argument("dense_stream: out must not alias x or w");
        }

        const auto& x_shape = args.x.logical_shape();
        const auto& w_shape = args.w.logical_shape();
        const auto& out_shape = out.logical_shape();
        validate_unit_batch_dims(x_shape, "x");
        validate_unit_batch_dims(w_shape, "w");
        validate_unit_batch_dims(out_shape, "out");

        auto* dev = args.x.device();
        const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
        DenseStreamConfig cfg;
        cfg.layout = attrs.layout;
        cfg.placement = attrs.placement;
        cfg.fidelity = attrs.fidelity;
        cfg.m_live = attrs.m_live;
        cfg.cores_per_bank = attrs.cores_per_bank;
        cfg.blk_k = attrs.blk_k;
        cfg.ring_depth = attrs.ring_depth;
        cfg.group_k_tiles = attrs.group_k_tiles;
        cfg.use_trid_ring = attrs.use_trid_ring;
        const DenseStreamPlan plan =
            plan_dense_stream(attrs.k, attrs.n, info, cfg, args.x.dtype(), args.w.dtype(), out.dtype());

        const MemoryConfig expected_w_mc = weight_memory_config(plan, *dev);
        if (args.w.memory_config() != expected_w_mc) {
            throw std::invalid_argument("dense_stream: w memory config does not match weight_memory_config(plan, dev)");
        }
        if (plan.layout == DenseStreamLayout::BankLocalNMajor) {
            if (w_shape[-2] != plan.nt_per_bank * detail::kDenseStreamTile || w_shape[-1] != plan.banks * plan.k) {
                throw std::invalid_argument(
                    "dense_stream: BankLocalNMajor w shape must be [..., nt_per_bank * 32, banks * K]");
            }
        } else {
            if (w_shape[-2] != plan.k || w_shape[-1] != plan.n) {
                throw std::invalid_argument("dense_stream: RotatingBank w shape must be [..., K, N]");
            }
        }

        const bool x_interleaved = args.x.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
        if (x_shape[-1] != plan.k) {
            throw std::invalid_argument("dense_stream: x trailing dimension must equal K");
        }
        if (x_interleaved) {
            if (x_shape[-2] < plan.m_live || x_shape[-2] > detail::kDenseStreamTile) {
                throw std::invalid_argument("dense_stream: interleaved x rows must be in [m_live, 32]");
            }
        } else if (args.x.memory_config() == input_l1_memory_config(plan)) {
            if (x_shape[-2] != plan.total_cores * detail::kDenseStreamTile) {
                throw std::invalid_argument("dense_stream: L1-sharded x rows must equal total_cores * 32");
            }
        } else {
            throw std::invalid_argument(
                "dense_stream: x memory config must be INTERLEAVED or match input_l1_memory_config(plan)");
        }

        const bool out_interleaved = out.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
        if (out_shape[-1] != plan.n) {
            throw std::invalid_argument("dense_stream: out trailing dimension must equal N");
        }
        if (out_shape[-2] < plan.m_live || out_shape[-2] > detail::kDenseStreamTile) {
            throw std::invalid_argument("dense_stream: out rows must be in [m_live, 32]");
        }
        if (x_interleaved && out_shape[-2] != x_shape[-2]) {
            throw std::invalid_argument("dense_stream: out rows must match interleaved x rows");
        }
        if (!out_interleaved) {
            if (plan.nt % plan.total_cores != 0 || out.memory_config() != output_l1_memory_config(plan)) {
                throw std::invalid_argument(
                    "dense_stream: out memory config must be INTERLEAVED or match output_l1_memory_config(plan)");
            }
        }
    }

    static void validate_on_program_cache_hit(const operation_attributes_t& attrs, const tensor_args_t& args) {
        validate_on_program_cache_miss(attrs, args);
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
            attrs.group_k_tiles,
            attrs.use_trid_ring,
            attrs.k,
            attrs.n,
            args.x.dtype(),
            args.x.memory_config(),
            args.w.dtype(),
            args.w.memory_config(),
            args.out->dtype(),
            args.out->memory_config());
    }
};

}  // namespace

void dense_stream(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w,
    const ttnn::Tensor& out,
    const DenseStreamConfig& cfg,
    std::optional<ttnn::Tensor> scales) {
    if (x.device() == nullptr || w.device() == nullptr || out.device() == nullptr) {
        throw std::invalid_argument("dense_stream: all tensors must be on a device");
    }
    const auto& x_shape = x.logical_shape();
    const auto& w_shape = w.logical_shape();
    const auto& out_shape = out.logical_shape();
    validate_rank_at_least_2(x_shape, "x");
    validate_rank_at_least_2(w_shape, "w");
    validate_rank_at_least_2(out_shape, "out");

    const std::uint32_t k = x_shape[-1];
    const std::uint32_t n = out_shape[-1];

    if (cfg.weight_format == WeightFormat::Q8Code) {
        const auto info = dense_stream_device_info(*x.device());
        (void)plan_dense_stream(k, n, info, cfg, x.dtype(), w.dtype(), out.dtype());
        if (!scales.has_value()) {
            throw std::invalid_argument("dense_stream: WeightFormat::Q8Code requires a scale tensor");
        }
        throw std::invalid_argument(
            "dense_stream: WeightFormat::Q8Code kernel decode is deferred to OP-Q8-CODE-MATMUL");
    }

    const bool x_sharded = is_l1_height_sharded(x);
    const std::uint32_t m_rows = x_sharded ? detail::kDenseStreamTile : x_shape[-2];

    // Prefill / M > 32 fallback: route to interleaved ttnn::matmul only on unpacked INTERLEAVED weights.
    if (m_rows > detail::kDenseStreamTile) {
        if (x.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED ||
            out.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
            throw std::invalid_argument("dense_stream: M > 32 prefill requires INTERLEAVED x and out");
        }
        if (w.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED ||
            cfg.layout == DenseStreamLayout::RotatingBank) {
            throw std::invalid_argument(
                "dense_stream: M > 32 prefill requires unpacked INTERLEAVED weights (cannot run on decode-only "
                "packed weights)");
        }
        if (x_shape.rank() != out_shape.rank() || out_shape[-2] != x_shape[-2]) {
            throw std::invalid_argument("dense_stream: prefill x and out shape mismatch");
        }
        for (std::size_t i = 0; i + 2 < x_shape.rank(); ++i) {
            if (x_shape[i] != out_shape[i]) {
                throw std::invalid_argument("dense_stream: prefill x and out batch dimension mismatch");
            }
        }
        validate_unit_batch_dims(w_shape, "w");
        if (w_shape[-2] != k || w_shape[-1] != n) {
            throw std::invalid_argument("dense_stream: prefill weight shape mismatch");
        }
        const auto compute_cfg = ttiom::dense::matmul_config(cfg.fidelity);
        ttnn::linear(
            x,
            w,
            std::nullopt,
            false,
            false,
            out.memory_config(),
            out.dtype(),
            std::nullopt,
            std::nullopt,
            compute_cfg,
            std::nullopt,
            std::nullopt,
            out);
        return;
    }

    DenseStreamDeviceOperation::operation_attributes_t attrs{
        .layout = cfg.layout,
        .placement = cfg.placement,
        .fidelity = cfg.fidelity,
        .m_live = cfg.m_live,
        .cores_per_bank = cfg.cores_per_bank,
        .blk_k = cfg.blk_k,
        .ring_depth = cfg.ring_depth,
        .group_k_tiles = cfg.group_k_tiles,
        .use_trid_ring = cfg.use_trid_ring,
        .k = k,
        .n = n,
    };
    DenseStreamDeviceOperation::tensor_args_t args{.x = x, .w = w, .out = out};
    ttnn::device_operation::launch<DenseStreamDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
