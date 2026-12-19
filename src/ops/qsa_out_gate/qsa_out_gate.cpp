// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/qsa_out_gate.hpp"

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
#include "ops/qsa_out_gate/plan.hpp"
#include "ops/qsa_out_gate/qsa_out_gate_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::DataType;
using ttnn::Tensor;

tt::DataFormat to_data_format(DataType dt) {
    switch (dt) {
        case DataType::BFLOAT16: return tt::DataFormat::Float16_b;
        case DataType::FLOAT32: return tt::DataFormat::Float32;
        default: throw std::invalid_argument("qsa_out_gate: unsupported DataType");
    }
}

bool is_interleaved(const Tensor& t) { return t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED; }

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

void validate_tile_shape(const Tensor& t, const char* name) {
    const auto& s = t.logical_shape();
    if (s.rank() != 4 || s[0] != 1U || s[1] != 1U || s[2] != detail::kQsaOutGateRows ||
        s[3] != detail::kQsaOutGateCols) {
        throw std::invalid_argument(std::string("qsa_out_gate: ") + name + " shape must be [1, 1, 32, 4096]");
    }
}

struct QsaOutGateDeviceOperation {
    struct operation_attributes_t {};
    struct tensor_args_t {
        const Tensor& attn;
        const Tensor& gate;
        const Tensor& gated;
        std::optional<Tensor> live_rows_table;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t&, const tensor_args_t& args, tensor_return_value_t&) {
            auto* dev = args.attn.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
            const bool out_sharded = !is_dram_interleaved(args.gated);
            const detail::QsaOutGatePlan plan = detail::plan_qsa_out_gate(info, args.attn.dtype(), out_sharded);

            const CoreRangeSet& worker_crs = plan.worker_grid;
            const bool attn_is_bf16 = (args.attn.dtype() == DataType::BFLOAT16);
            const bool has_live_rows = args.live_rows_table.has_value();

            constexpr std::uint32_t cb_attn = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_gate = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_live_trisc = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_live_brisc = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;

            const tt::DataFormat attn_fmt = to_data_format(args.attn.dtype());
            const std::uint32_t attn_tile = detail::dense_stream_tile_bytes(args.attn.dtype());
            constexpr std::uint32_t fp32_tile = 4096U;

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

            add_cb(cb_attn, plan.cb_tiles * attn_tile, attn_fmt, attn_tile);
            add_cb(cb_gate, plan.cb_tiles * fp32_tile, tt::DataFormat::Float32, fp32_tile);
            if (has_live_rows) {
                add_cb(cb_live_trisc, 64U, tt::DataFormat::UInt32, 64U);
                if (out_sharded) {
                    add_cb(cb_live_brisc, 64U, tt::DataFormat::UInt32, 64U);
                }
            }
            if (out_sharded) {
                desc.cbs.push_back(cb_descriptor_from_sharded_tensor(cb_out, args.gated));
            } else {
                add_cb(cb_out, plan.cb_tiles * attn_tile, attn_fmt, attn_tile);
            }

            const std::uint32_t live_page_bytes =
                has_live_rows ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size()) : 4U;

            Buffer* attn_buf = args.attn.buffer();
            Buffer* gate_buf = args.gate.buffer();
            Buffer* out_buf = args.gated.buffer();
            Buffer* live_buf = has_live_rows ? args.live_rows_table->buffer() : attn_buf;

            auto append_core_xy = [&](std::vector<std::uint32_t>& ct) {
                if (plan.rect_grid_w == 0U) {
                    for (const CoreCoord& c : plan.cores) {
                        ct.push_back(
                            (static_cast<std::uint32_t>(c.x) << 8U) | (static_cast<std::uint32_t>(c.y) & 0xFFU));
                    }
                }
            };

            // NCRISC (NOC_0): attn reader (+ gate when DRAM output, + live_rows_table).
            // Buffer addresses are passed as common_runtime_args (zero per-core runtime args).
            KernelDescriptor reader;
            reader.kernel_source = qsa_out_gate_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {
                cb_attn,
                cb_gate,
                cb_live_trisc,
                cb_live_brisc,
                attn_is_bf16 ? 1U : 0U,
                out_sharded ? 1U : 0U,
                has_live_rows ? 1U : 0U,
                live_page_bytes,
                plan.tiles_per_core,
                plan.rect_grid_w,
                plan.total_cores,
            };
            TensorAccessorArgs(*attn_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*gate_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*live_buf).append_to(reader.compile_time_args);
            append_core_xy(reader.compile_time_args);
            reader.emplace_common_runtime_args({attn_buf, gate_buf, live_buf});
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): parallel gate reader when Direct16c L1 out, else DRAM writer.
            KernelDescriptor writer;
            writer.kernel_source = qsa_out_gate_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_gate,
                cb_out,
                cb_live_brisc,
                attn_is_bf16 ? 1U : 0U,
                out_sharded ? 1U : 0U,
                has_live_rows ? 1U : 0U,
                plan.tiles_per_core,
                plan.rect_grid_w,
                plan.total_cores,
            };
            TensorAccessorArgs(*gate_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*out_buf).append_to(writer.compile_time_args);
            append_core_xy(writer.compile_time_args);
            writer.emplace_common_runtime_args({gate_buf, out_buf});
            writer.config = WriterConfigDescriptor{};

            // TRISC: fused accurate FP32 sigmoid(gate) * attn in FP32 Dest accumulation (zero runtime args).
            KernelDescriptor compute;
            compute.kernel_source = qsa_out_gate_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_attn,
                cb_gate,
                cb_out,
                cb_live_trisc,
                attn_is_bf16 ? 1U : 0U,
                has_live_rows ? 1U : 0U,
                plan.tiles_per_core,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_attn] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_gate] = UnpackToDestMode::UnpackToDestFp32;
            compute.config = cc;

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_args(const tensor_args_t& args) {
        auto* dev = args.attn.device();
        if (dev == nullptr) {
            throw std::invalid_argument("qsa_out_gate: attn must be on a device");
        }
        if (args.gate.device() == nullptr || args.gate.device() != dev) {
            throw std::invalid_argument("qsa_out_gate: gate must be on the same device as attn");
        }
        if (args.gated.device() == nullptr || args.gated.device() != dev) {
            throw std::invalid_argument("qsa_out_gate: gated must be on the same device as attn");
        }

        if (args.gated.buffer() == args.attn.buffer()) {
            throw std::invalid_argument("qsa_out_gate: gated must not alias attn");
        }
        if (args.gated.buffer() == args.gate.buffer()) {
            throw std::invalid_argument("qsa_out_gate: gated must not alias gate");
        }

        if (args.attn.layout() != Layout::TILE) {
            throw std::invalid_argument("qsa_out_gate: attn must have TILE layout");
        }
        if (args.gate.layout() != Layout::TILE) {
            throw std::invalid_argument("qsa_out_gate: gate must have TILE layout");
        }
        if (args.gated.layout() != Layout::TILE) {
            throw std::invalid_argument("qsa_out_gate: gated must have TILE layout");
        }

        if (args.attn.dtype() != DataType::FLOAT32 && args.attn.dtype() != DataType::BFLOAT16) {
            throw std::invalid_argument("qsa_out_gate: attn must be FLOAT32 or BFLOAT16");
        }
        if (args.gate.dtype() != DataType::FLOAT32) {
            throw std::invalid_argument("qsa_out_gate: gate must be FLOAT32");
        }
        if (args.gated.dtype() != args.attn.dtype()) {
            throw std::invalid_argument("qsa_out_gate: gated dtype must match attn");
        }

        validate_tile_shape(args.attn, "attn");
        validate_tile_shape(args.gate, "gate");
        validate_tile_shape(args.gated, "gated");

        if (!is_interleaved(args.attn)) {
            throw std::invalid_argument("qsa_out_gate: attn must be DRAM or L1 INTERLEAVED");
        }
        if (!is_interleaved(args.gate)) {
            throw std::invalid_argument("qsa_out_gate: gate must be DRAM or L1 INTERLEAVED");
        }

        const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
        const bool out_dram = is_dram_interleaved(args.gated);
        const bool out_l1_sharded = !out_dram && (args.gated.memory_config() == qsa_out_gate_l1_memory_config(info));
        if (!out_dram && !out_l1_sharded) {
            throw std::invalid_argument(
                "qsa_out_gate: gated must be DRAM INTERLEAVED or Direct16c WIDTH_SHARDED L1 "
                "(qsa_out_gate_l1_memory_config)");
        }

        (void)detail::plan_qsa_out_gate(info, args.attn.dtype(), out_l1_sharded);

        if (args.live_rows_table.has_value()) {
            const Tensor& lt = *args.live_rows_table;
            if (lt.device() == nullptr || lt.device() != dev) {
                throw std::invalid_argument("qsa_out_gate: live_rows_table must be on the same device as attn");
            }
            if (lt.dtype() != DataType::UINT32) {
                throw std::invalid_argument("qsa_out_gate: live_rows_table must be UINT32");
            }
            if (lt.layout() != Layout::ROW_MAJOR) {
                throw std::invalid_argument("qsa_out_gate: live_rows_table must have ROW_MAJOR layout");
            }
            if (lt.logical_volume() != 1U) {
                throw std::invalid_argument("qsa_out_gate: live_rows_table must have shape [1]");
            }
            if (!is_dram_interleaved(lt)) {
                throw std::invalid_argument("qsa_out_gate: live_rows_table must be DRAM INTERLEAVED");
            }
            if (lt.buffer() == args.gated.buffer()) {
                throw std::invalid_argument("qsa_out_gate: gated must not alias live_rows_table");
            }
        }
    }

    // Full contract validation runs once in qsa_out_gate() before launch().
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.gated.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.gated;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t& args) {
        const auto opt_mc = [](const std::optional<Tensor>& t) -> std::optional<MemoryConfig> {
            return t.has_value() ? std::optional<MemoryConfig>(t->memory_config()) : std::nullopt;
        };
        const std::uint32_t live_page_bytes =
            (args.live_rows_table.has_value() && args.live_rows_table->device() != nullptr)
                ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size())
                : 0U;
        return ttsl::hash::hash_objects_with_default_seed(
            args.attn.dtype(),
            args.attn.memory_config(),
            args.gate.dtype(),
            args.gate.memory_config(),
            args.gated.dtype(),
            args.gated.memory_config(),
            args.live_rows_table.has_value(),
            opt_mc(args.live_rows_table),
            live_page_bytes);
    }
};

}  // namespace

void qsa_out_gate(
    const ttnn::Tensor& attn,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& gated,
    const QsaOutGateConfig&,
    std::optional<ttnn::Tensor> live_rows_table) {
    QsaOutGateDeviceOperation::operation_attributes_t attrs{};
    QsaOutGateDeviceOperation::tensor_args_t args{
        .attn = attn,
        .gate = gate,
        .gated = gated,
        .live_rows_table = std::move(live_rows_table),
    };
    QsaOutGateDeviceOperation::validate_args(args);
    ttnn::device_operation::launch<QsaOutGateDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
