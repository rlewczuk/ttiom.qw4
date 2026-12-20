// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/router_proj.hpp"

#include <algorithm>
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
#include "ops/router_proj/router_proj_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

tt::DataFormat to_data_format(ttnn::DataType dt) {
    switch (dt) {
        case ttnn::DataType::BFLOAT16: return tt::DataFormat::Float16_b;
        case ttnn::DataType::FLOAT32: return tt::DataFormat::Float32;
        case ttnn::DataType::BFLOAT8_B: return tt::DataFormat::Bfp8_b;
        default: throw std::invalid_argument("router_proj: unsupported DataType");
    }
}

void validate_unit_batch_dims(const ttnn::Shape& s, const char* name) {
    if (s.rank() < 2U) {
        throw std::invalid_argument(std::string("router_proj: ") + name + " must have rank >= 2");
    }
    for (std::size_t i = 0; i + 2U < s.rank(); ++i) {
        if (s[i] != 1U) {
            throw std::invalid_argument(std::string("router_proj: ") + name + " leading batch dimensions must be 1");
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

std::uint32_t pack_xy(const CoreCoord& phys) {
    return (static_cast<std::uint32_t>(phys.x) << 16U) | (static_cast<std::uint32_t>(phys.y) & 0xFFFFU);
}

struct XShardInfo {
    std::uint32_t mode = 0;  // 0=DRAM interleaved, 1=L1 Direct16c zero-copy, 2=L1 remote NOC_1
    std::uint32_t tiles_per_shard = 0;
    std::vector<CoreCoord> shard_cores;
};

XShardInfo inspect_x(const Tensor& x, const RouterProjPlan& plan) {
    XShardInfo out;
    if (is_dram_interleaved(x)) {
        out.mode = 0U;
        return out;
    }
    if (!is_l1_width_sharded(x) || !x.memory_config().shard_spec().has_value()) {
        throw std::invalid_argument("router_proj: x must be DRAM INTERLEAVED or L1 WIDTH_SHARDED");
    }
    const ShardSpec& spec = *x.memory_config().shard_spec();
    if (spec.shape[0] != kRouterProjTile || spec.shape[1] == 0U || spec.shape[1] % kRouterProjTile != 0U) {
        throw std::invalid_argument("router_proj: x L1 shard shape must be {32, multiple_of_32}");
    }
    const std::uint32_t tiles_per_shard = spec.shape[1] / kRouterProjTile;
    if (plan.kt % tiles_per_shard != 0U) {
        throw std::invalid_argument("router_proj: x L1 shard width must evenly divide K");
    }
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    const std::vector<CoreCoord> cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    if (cores.size() != plan.kt / tiles_per_shard) {
        throw std::invalid_argument("router_proj: x L1 shard core count must equal K / shard_width");
    }
    if (plan.kt_per_worker % tiles_per_shard != 0U && tiles_per_shard % plan.kt_per_worker != 0U) {
        throw std::invalid_argument("router_proj: x L1 tiles_per_shard must divide or be a multiple of kt_per_worker");
    }
    out.tiles_per_shard = tiles_per_shard;
    out.shard_cores = cores;
    if (tiles_per_shard == plan.kt_per_worker && cores == plan.cores) {
        out.mode = 1U;
    } else {
        out.mode = 2U;
    }
    return out;
}

struct RouterProjDeviceOperation {
    struct operation_attributes_t {
        MathFidelity fidelity = MathFidelity::HiFi4;
        std::uint32_t fallback_m_live = 1;  // runtime arg only; excluded from compute_program_hash
        std::optional<WeightFormat> weight_format = std::nullopt;
        std::uint32_t k = kRouterProjK;
    };
    struct tensor_args_t {
        const Tensor& x;
        const Tensor& w_packed;
        const Tensor& probs_out;
        const Tensor& shared_gate_out;
        std::optional<Tensor> live_rows_table;
        std::optional<Tensor> logits_out;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static constexpr KernelHandle kReaderKernel = 0;
        static constexpr KernelHandle kWriterKernel = 1;
        static constexpr KernelHandle kComputeKernel = 2;

        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*probs_out*/) {
            auto* dev = args.x.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            RouterProjConfig cfg{
                .fidelity = attrs.fidelity,
                .m_live = attrs.fallback_m_live,
                .weight_format = attrs.weight_format,
            };
            const RouterProjPlan p =
                plan_router_proj(attrs.k, kRouterProjN, info, cfg, args.w_packed.dtype(), args.probs_out.dtype());
            const XShardInfo x_info = inspect_x(args.x, p);

            const CoreRangeSet worker_crs = detail::cores_to_range_set(p.cores);
            const bool has_live = args.live_rows_table.has_value();
            const bool live_is_dram =
                has_live && args.live_rows_table->memory_config().buffer_type() == BufferType::DRAM;
            const bool has_logits_out = args.logits_out.has_value();

            constexpr std::uint32_t cb_x = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_w = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_part = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_recv = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_max_recv = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_gmax = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_sum_recv = tt::CBIndex::c_6;
            constexpr std::uint32_t cb_inv_sum = tt::CBIndex::c_7;
            constexpr std::uint32_t cb_logits = tt::CBIndex::c_8;
            constexpr std::uint32_t cb_exp = tt::CBIndex::c_9;
            constexpr std::uint32_t cb_local_max = tt::CBIndex::c_10;
            constexpr std::uint32_t cb_local_sum = tt::CBIndex::c_11;
            constexpr std::uint32_t cb_live = tt::CBIndex::c_12;
            constexpr std::uint32_t cb_logits_out = tt::CBIndex::c_13;
            constexpr std::uint32_t cb_bcast = tt::CBIndex::c_14;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;

            constexpr std::uint32_t sem_recv = 0;
            constexpr std::uint32_t sem_max_gather = 1;
            constexpr std::uint32_t sem_gmax = 2;
            constexpr std::uint32_t sem_sum_gather = 3;
            constexpr std::uint32_t sem_inv_sum = 4;

            constexpr std::uint32_t fp32_tile = 4096U;
            constexpr std::uint32_t bf16_tile = 2048U;
            constexpr std::uint32_t expert_tiles = 8U;
            const tt::DataFormat w_fmt = to_data_format(args.w_packed.dtype());
            const std::uint32_t w_tile = detail::dense_stream_tile_bytes(args.w_packed.dtype());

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

            // Allocate all remote-targeted CBs first on worker_crs with identical sizes so their L1 base addresses
            // are invariant across cores and trace replays.
            add_cb(cb_recv, p.total_cores * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_max_recv, (expert_tiles - 1U) * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_gmax, fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_sum_recv, (expert_tiles - 1U) * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_inv_sum, fp32_tile, tt::DataFormat::Float32, fp32_tile);

            // Local working CBs.
            add_cb(cb_w, p.ring_depth * p.sbw * p.kt_per_worker * w_tile, w_fmt, w_tile);
            add_cb(cb_part, p.nt * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_logits, fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_exp, fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_local_max, fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_local_sum, fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_bcast, fp32_tile, tt::DataFormat::Float32, fp32_tile);
            add_cb(cb_out, fp32_tile, tt::DataFormat::Float32, fp32_tile);
            if (has_logits_out) {
                add_cb(cb_logits_out, fp32_tile, tt::DataFormat::Float32, fp32_tile);
            }

            // Activation x and optional live_rows scratch last (never shift remote-targeted CB addresses).
            if (x_info.mode == 1U) {
                desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_x, args.x));
            } else {
                add_cb(cb_x, p.kt_per_worker * bf16_tile, tt::DataFormat::Float16_b, bf16_tile);
            }
            if (has_live) {
                add_cb(cb_live, 64U, tt::DataFormat::RawUInt32, 64U);
            }

            for (const std::uint32_t sem_id : {sem_recv, sem_max_gather, sem_gmax, sem_sum_gather, sem_inv_sum}) {
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = sem_id, .core_ranges = worker_crs, .initial_value = 0});
            }

            // NCRISC (NOC_0): worker-contiguous K-sharded DRAM weight reader.
            KernelDescriptor reader;
            reader.kernel_source = router_proj_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {cb_w, p.ns, p.sbw, p.kt_per_worker, w_tile};
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): live_rows, x loader, partial scatter, softmax scalar exchanges, DRAM writers.
            KernelDescriptor writer;
            writer.kernel_source = router_proj_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_x,
                cb_part,
                cb_recv,
                cb_max_recv,
                cb_gmax,
                cb_sum_recv,
                cb_inv_sum,
                cb_local_max,
                cb_local_sum,
                cb_bcast,
                cb_out,
                cb_logits_out,
                cb_live,
                p.nt,
                p.sbw,
                p.ns,
                p.kt_per_worker,
                p.total_cores,
                x_info.mode,
                x_info.tiles_per_shard,
                has_live ? 1U : 0U,
                live_is_dram ? 1U : 0U,
                has_logits_out ? 1U : 0U,
                sem_recv,
                sem_max_gather,
                sem_gmax,
                sem_sum_gather,
                sem_inv_sum,
            };
            TensorAccessorArgs(x_info.mode == 0U ? *args.x.buffer() : *args.probs_out.buffer())
                .append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.probs_out.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.shared_gate_out.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(has_logits_out ? *args.logits_out->buffer() : *args.probs_out.buffer())
                .append_to(writer.compile_time_args);
            TensorAccessorArgs(has_live ? *args.live_rows_table->buffer() : *args.probs_out.buffer())
                .append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            writer.common_runtime_args.reserve(p.nt);
            for (std::uint32_t ni = 0U; ni < p.nt; ++ni) {
                writer.common_runtime_args.push_back(pack_xy(dev->worker_core_from_logical_core(p.reducer_cores[ni])));
            }

            // TRISC: FP32 split-K matmul + deterministic FP32 reduction + distributed FP32 SFPU softmax.
            KernelDescriptor compute;
            compute.kernel_source = router_proj_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_x,
                cb_w,
                cb_part,
                cb_recv,
                cb_max_recv,
                cb_gmax,
                cb_sum_recv,
                cb_inv_sum,
                cb_logits,
                cb_exp,
                cb_local_max,
                cb_local_sum,
                cb_bcast,
                cb_out,
                cb_logits_out,
                cb_live,
                p.nt,
                p.sbw,
                p.ns,
                p.kt_per_worker,
                p.total_cores,
                has_live ? 1U : 0U,
                has_logits_out ? 1U : 0U,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = p.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_recv] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_max_recv] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_gmax] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_sum_recv] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_inv_sum] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_logits] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_exp] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_local_max] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_local_sum] = UnpackToDestMode::UnpackToDestFp32;
            compute.config = cc;

            for (std::uint32_t cid = 0U; cid < p.total_cores; ++cid) {
                const CoreCoord c = p.cores[cid];
                const std::uint32_t reduce_n =
                    p.core_reduce_n[cid] >= 0 ? static_cast<std::uint32_t>(p.core_reduce_n[cid]) : 0xFFFFFFFFU;

                reader.emplace_runtime_args(c, {args.w_packed.buffer(), p.core_bank[cid], p.core_bank_tile_base[cid]});

                std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                w_args.emplace_back(args.x.buffer());
                w_args.emplace_back(args.probs_out.buffer());
                w_args.emplace_back(args.shared_gate_out.buffer());
                if (has_logits_out) {
                    w_args.emplace_back(args.logits_out->buffer());
                } else {
                    w_args.emplace_back(std::uint32_t{0});
                }
                if (has_live) {
                    w_args.emplace_back(args.live_rows_table->buffer());
                } else {
                    w_args.emplace_back(std::uint32_t{0});
                }
                w_args.emplace_back(cid);
                w_args.emplace_back(p.core_k_start[cid]);
                w_args.emplace_back(reduce_n);
                w_args.emplace_back(attrs.fallback_m_live);

                if (x_info.mode == 2U) {
                    const std::uint32_t first_shard = p.core_k_start[cid] / x_info.tiles_per_shard;
                    const std::uint32_t first_tile_in_shard = p.core_k_start[cid] % x_info.tiles_per_shard;
                    const std::uint32_t num_shards =
                        (x_info.tiles_per_shard < p.kt_per_worker) ? (p.kt_per_worker / x_info.tiles_per_shard) : 1U;
                    w_args.emplace_back(num_shards);
                    w_args.emplace_back(first_tile_in_shard);
                    for (std::uint32_t s = 0U; s < num_shards; ++s) {
                        const CoreCoord phys = dev->worker_core_from_logical_core(x_info.shard_cores[first_shard + s]);
                        w_args.emplace_back(pack_xy(phys));
                    }
                }
                writer.emplace_runtime_args(c, w_args);
                compute.runtime_args.emplace_back(
                    c, KernelDescriptor::CoreRuntimeArgs{reduce_n, attrs.fallback_m_live});
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& /*probs_out*/,
            const std::optional<ttnn::MeshCoordinate>&) {
            auto* dev = args.x.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            const RouterProjConfig cfg{
                .fidelity = attrs.fidelity,
                .m_live = attrs.fallback_m_live,
                .weight_format = attrs.weight_format,
            };
            const RouterProjPlan p =
                plan_router_proj(attrs.k, kRouterProjN, info, cfg, args.w_packed.dtype(), args.probs_out.dtype());
            const XShardInfo x_info = inspect_x(args.x, p);

            const std::uint32_t w_addr = args.w_packed.buffer()->address();
            const std::uint32_t x_addr = args.x.buffer()->address();
            const std::uint32_t probs_addr = args.probs_out.buffer()->address();
            const std::uint32_t sg_addr = args.shared_gate_out.buffer()->address();
            const std::uint32_t logits_addr = args.logits_out.has_value() ? args.logits_out->buffer()->address() : 0U;
            const std::uint32_t live_addr =
                args.live_rows_table.has_value() ? args.live_rows_table->buffer()->address() : 0U;

            if (x_info.mode == 1U) {
                for (const auto& cb : program.circular_buffers()) {
                    if (cb->buffer_indices().contains(static_cast<std::uint8_t>(tt::CBIndex::c_0))) {
                        UpdateDynamicCircularBufferAddress(program, cb->id(), *args.x.buffer());
                        break;
                    }
                }
            }

            for (std::uint32_t cid = 0U; cid < p.total_cores; ++cid) {
                const CoreCoord c = p.cores[cid];
                auto& r = GetRuntimeArgs(program, kReaderKernel, c);
                r[0] = w_addr;

                auto& w = GetRuntimeArgs(program, kWriterKernel, c);
                w[0] = x_addr;
                w[1] = probs_addr;
                w[2] = sg_addr;
                w[3] = logits_addr;
                w[4] = live_addr;
                w[8] = attrs.fallback_m_live;

                auto& cm = GetRuntimeArgs(program, kComputeKernel, c);
                cm[1] = attrs.fallback_m_live;
            }
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        if (args.x.device() == nullptr || args.w_packed.device() == nullptr || args.probs_out.device() == nullptr ||
            args.shared_gate_out.device() == nullptr || args.x.device() != args.w_packed.device() ||
            args.x.device() != args.probs_out.device() || args.x.device() != args.shared_gate_out.device()) {
            throw std::invalid_argument(
                "router_proj: x, w_packed, probs_out, and shared_gate_out must be on the same device");
        }
        if (args.live_rows_table.has_value() && args.live_rows_table->device() != args.x.device()) {
            throw std::invalid_argument("router_proj: live_rows_table must be on the same device");
        }
        if (args.logits_out.has_value() && args.logits_out->device() != args.x.device()) {
            throw std::invalid_argument("router_proj: logits_out must be on the same device");
        }

        if (args.x.layout() != Layout::TILE || args.w_packed.layout() != Layout::TILE ||
            args.probs_out.layout() != Layout::TILE || args.shared_gate_out.layout() != Layout::TILE) {
            throw std::invalid_argument(
                "router_proj: x, w_packed, probs_out, and shared_gate_out must have TILE layout");
        }
        if (args.logits_out.has_value() && args.logits_out->layout() != Layout::TILE) {
            throw std::invalid_argument("router_proj: logits_out must have TILE layout");
        }

        if (args.x.dtype() != ttnn::DataType::BFLOAT16) {
            throw std::invalid_argument("router_proj: x dtype must be BFLOAT16");
        }
        if (args.probs_out.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("router_proj: probs_out dtype must be FLOAT32");
        }
        if (args.shared_gate_out.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("router_proj: shared_gate_out dtype must be FLOAT32");
        }
        if (args.logits_out.has_value() && args.logits_out->dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("router_proj: logits_out dtype must be FLOAT32");
        }

        // Aliasing checks.
        if (args.probs_out.buffer() == args.x.buffer() || args.probs_out.buffer() == args.w_packed.buffer() ||
            args.probs_out.buffer() == args.shared_gate_out.buffer()) {
            throw std::invalid_argument("router_proj: probs_out must not alias x, w_packed, or shared_gate_out");
        }
        if (args.shared_gate_out.buffer() == args.x.buffer() ||
            args.shared_gate_out.buffer() == args.w_packed.buffer()) {
            throw std::invalid_argument("router_proj: shared_gate_out must not alias x or w_packed");
        }
        if (args.logits_out.has_value() &&
            (args.logits_out->buffer() == args.x.buffer() || args.logits_out->buffer() == args.w_packed.buffer() ||
             args.logits_out->buffer() == args.probs_out.buffer() ||
             args.logits_out->buffer() == args.shared_gate_out.buffer())) {
            throw std::invalid_argument("router_proj: logits_out must not alias other tensors");
        }

        const auto& x_shape = args.x.logical_shape();
        const auto& w_shape = args.w_packed.logical_shape();
        const auto& probs_shape = args.probs_out.logical_shape();
        const auto& sg_shape = args.shared_gate_out.logical_shape();
        validate_unit_batch_dims(x_shape, "x");
        validate_unit_batch_dims(w_shape, "w_packed");
        validate_unit_batch_dims(probs_shape, "probs_out");
        validate_unit_batch_dims(sg_shape, "shared_gate_out");

        if (x_shape[-2] != kRouterProjTile || x_shape[-1] != attrs.k) {
            throw std::invalid_argument("router_proj: x shape must be [..., 32, K]");
        }
        if (w_shape[-2] != kRouterProjN || w_shape[-1] != attrs.k) {
            throw std::invalid_argument("router_proj: w_packed shape must be [..., 288, K]");
        }
        if (probs_shape[-2] != kRouterProjTile || probs_shape[-1] != kRouterProjExperts) {
            throw std::invalid_argument("router_proj: probs_out shape must be [..., 32, 256]");
        }
        if (sg_shape[-2] != kRouterProjTile || sg_shape[-1] != 1U) {
            throw std::invalid_argument("router_proj: shared_gate_out shape must be [..., 32, 1]");
        }

        auto* dev = args.x.device();
        const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
        RouterProjConfig cfg{
            .fidelity = attrs.fidelity,
            .m_live = attrs.fallback_m_live,
            .weight_format = attrs.weight_format,
        };
        const RouterProjPlan plan =
            plan_router_proj(attrs.k, kRouterProjN, info, cfg, args.w_packed.dtype(), args.probs_out.dtype());

        const MemoryConfig expected_w_mc = router_proj_weight_memory_config(plan, *dev);
        if (args.w_packed.memory_config() != expected_w_mc) {
            throw std::invalid_argument(
                "router_proj: w_packed memory config does not match router_proj_weight_memory_config");
        }
        (void)inspect_x(args.x, plan);

        if (!is_dram_interleaved(args.probs_out)) {
            throw std::invalid_argument("router_proj: probs_out must be DRAM INTERLEAVED");
        }
        if (!is_dram_interleaved(args.shared_gate_out)) {
            throw std::invalid_argument("router_proj: shared_gate_out must be DRAM INTERLEAVED");
        }
        if (args.logits_out.has_value()) {
            const auto& l_shape = args.logits_out->logical_shape();
            validate_unit_batch_dims(l_shape, "logits_out");
            if (l_shape[-2] != kRouterProjTile || l_shape[-1] != kRouterProjExperts) {
                throw std::invalid_argument("router_proj: logits_out shape must be [..., 32, 256]");
            }
            if (!is_dram_interleaved(*args.logits_out)) {
                throw std::invalid_argument("router_proj: logits_out must be DRAM INTERLEAVED");
            }
        }
        if (args.live_rows_table.has_value()) {
            const Tensor& lr = *args.live_rows_table;
            if (lr.dtype() != ttnn::DataType::UINT32) {
                throw std::invalid_argument("router_proj: live_rows_table dtype must be UINT32");
            }
            if (lr.layout() != Layout::ROW_MAJOR) {
                throw std::invalid_argument("router_proj: live_rows_table layout must be ROW_MAJOR");
            }
            if (lr.logical_shape().volume() != 1U) {
                throw std::invalid_argument("router_proj: live_rows_table must have volume 1");
            }
            if (lr.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
                throw std::invalid_argument("router_proj: live_rows_table must be INTERLEAVED");
            }
        }
    }

    static void validate_on_program_cache_hit(const operation_attributes_t& attrs, const tensor_args_t& args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.probs_out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.probs_out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        // fallback_m_live is passed as a runtime arg and intentionally excluded from the program hash.
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.fidelity,
            attrs.weight_format,
            attrs.k,
            args.x.dtype(),
            args.x.memory_config(),
            args.w_packed.dtype(),
            args.w_packed.memory_config(),
            args.probs_out.dtype(),
            args.probs_out.memory_config(),
            args.shared_gate_out.dtype(),
            args.shared_gate_out.memory_config(),
            args.live_rows_table.has_value(),
            args.live_rows_table.has_value() ? args.live_rows_table->memory_config() : MemoryConfig{},
            args.logits_out.has_value(),
            args.logits_out.has_value() ? args.logits_out->memory_config() : MemoryConfig{});
    }
};

}  // namespace

void router_proj(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_packed,
    const ttnn::Tensor& probs_out,
    const ttnn::Tensor& shared_gate_out,
    const RouterProjConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table,
    std::optional<ttnn::Tensor> logits_out) {
    if (x.device() == nullptr || w_packed.device() == nullptr || probs_out.device() == nullptr ||
        shared_gate_out.device() == nullptr) {
        throw std::invalid_argument("router_proj: x, w_packed, probs_out, and shared_gate_out must be on a device");
    }
    if (cfg.m_live == 0U || cfg.m_live > kRouterProjTile) {
        throw std::invalid_argument("router_proj: cfg.m_live must be in [1, 32]");
    }
    const auto& x_shape = x.logical_shape();
    validate_unit_batch_dims(x_shape, "x");
    if (x_shape[-1] != kRouterProjK) {
        throw std::invalid_argument("router_proj: x width K must be 2048");
    }

    RouterProjDeviceOperation::operation_attributes_t attrs{
        .fidelity = cfg.fidelity,
        .fallback_m_live = cfg.m_live,
        .weight_format = cfg.weight_format,
        .k = kRouterProjK,
    };
    RouterProjDeviceOperation::tensor_args_t args{
        .x = x,
        .w_packed = w_packed,
        .probs_out = probs_out,
        .shared_gate_out = shared_gate_out,
        .live_rows_table = std::move(live_rows_table),
        .logits_out = std::move(logits_out),
    };
    (void)ttnn::device_operation::launch<RouterProjDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
