// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/expert_shared.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/dense_stream/plan.hpp"
#include "ops/expert_down/plan.hpp"
#include "ops/expert_shared/expert_shared_kernel_sources.hpp"
#include "ops/expert_shared/validate.hpp"
#include "ops/q8_code_matmul/q8_code_matmul_kernel_sources.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::DataType;
using ttnn::Layout;
using ttnn::Tensor;

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("expert_shared: " + what);
    }
}

tt::DataFormat to_data_format(DataType dt) {
    switch (dt) {
        case DataType::BFLOAT16: return tt::DataFormat::Float16_b;
        case DataType::FLOAT32: return tt::DataFormat::Float32;
        case DataType::BFLOAT8_B: return tt::DataFormat::Bfp8_b;
        default: throw std::invalid_argument("expert_shared: unsupported DataType");
    }
}

std::uint32_t pack_xy(const CoreCoord& phys) {
    return (static_cast<std::uint32_t>(phys.x) << 16U) | (static_cast<std::uint32_t>(phys.y) & 0xFFFFU);
}

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

bool is_interleaved(const Tensor& t) { return t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED; }

bool is_l1_width_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
}

bool is_dram_width_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
}

bool buffers_overlap(const Tensor& a, const Tensor& b) {
    const Buffer* ab = a.buffer();
    const Buffer* bb = b.buffer();
    if (ab == bb) {
        return true;
    }
    if (ab->buffer_type() != bb->buffer_type()) {
        return false;
    }
    const std::uint64_t a_lo = ab->address();
    const std::uint64_t a_hi = a_lo + ab->aligned_size_per_bank();
    const std::uint64_t b_lo = bb->address();
    const std::uint64_t b_hi = b_lo + bb->aligned_size_per_bank();
    return a_lo < b_hi && b_lo < a_hi;
}

struct RectInfo {
    bool is_rect = false;
    std::uint32_t x0 = 0U;
    std::uint32_t y0 = 0U;
    std::uint32_t w = 1U;
};

RectInfo detect_row_major_rect(const std::vector<CoreCoord>& cores) {
    if (cores.empty()) {
        return {};
    }
    const std::uint32_t x0 = static_cast<std::uint32_t>(cores[0].x);
    const std::uint32_t y0 = static_cast<std::uint32_t>(cores[0].y);
    std::uint32_t w = 1U;
    while (w < cores.size() && cores[w].y == y0 && cores[w].x == x0 + w) {
        ++w;
    }
    if (cores.size() % w != 0U) {
        return {};
    }
    for (std::size_t cid = 0U; cid < cores.size(); ++cid) {
        const std::uint32_t ex = x0 + static_cast<std::uint32_t>(cid % w);
        const std::uint32_t ey = y0 + static_cast<std::uint32_t>(cid / w);
        if (cores[cid].x != ex || cores[cid].y != ey) {
            return {};
        }
    }
    return RectInfo{.is_rect = true, .x0 = x0, .y0 = y0, .w = w};
}

struct Shard16cInfo {
    bool is_l1 = false;
    std::vector<CoreCoord> shard_cores;
};

Shard16cInfo inspect_16c(const Tensor& t, const char* name) {
    Shard16cInfo info;
    if (is_dram_interleaved(t)) {
        return info;
    }
    require(
        is_l1_width_sharded(t) && t.memory_config().shard_spec().has_value(),
        std::string(name) + " must be DRAM INTERLEAVED or 16-core L1 WIDTH_SHARDED");
    const ShardSpec& spec = *t.memory_config().shard_spec();
    require(spec.shape[0] == 32U && spec.shape[1] == 128U, std::string(name) + " L1 shard shape must be {32, 128}");
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    info.shard_cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    require(info.shard_cores.size() == kExpertSharedTotalCores, std::string(name) + " L1 shard must span 16 cores");
    info.is_l1 = true;
    return info;
}

void validate_packed_weight(
    const Tensor& w, const char* name, std::uint32_t expected_rows, std::uint32_t expected_cols) {
    require(w.layout() == Layout::TILE, std::string(name) + " must have TILE layout");
    require(
        is_dram_width_sharded(w) && w.memory_config().shard_spec().has_value(),
        std::string(name) + " must be BankLocalNMajor WIDTH_SHARDED DRAM");
    const auto& ls = w.logical_shape();
    require(ls.rank() == 4, std::string(name) + " must have rank 4");
    require(w.padded_shape() == ls, std::string(name) + " padded_shape must match logical_shape");
    require(
        ls[0] == 1U && ls[1] == 1U && ls[2] == expected_rows && ls[3] == expected_cols,
        std::string(name) + " shape must be [1, 1, " + std::to_string(expected_rows) + ", " +
            std::to_string(expected_cols) + "]");
    const ShardSpec& spec = *w.memory_config().shard_spec();
    require(spec.num_cores() == kExpertSharedBanks, std::string(name) + " DRAM shard must span 8 banks");
}

void validate_packed_scale(
    const Tensor& s,
    const char* name,
    ttnn::MeshDevice* dev,
    const Tensor& code,
    const Tensor& out,
    std::uint32_t expected_nt_per_bank,
    std::uint32_t expected_kt) {
    require(
        s.storage_type() == ttnn::StorageType::DEVICE && s.device() != nullptr && s.buffer() != nullptr,
        std::string(name) + " must be on a device");
    require(s.device() == dev, std::string(name) + " must be on the same device as x");
    require(s.dtype() == DataType::UINT16, std::string(name) + " dtype must be UINT16");
    require(s.layout() == Layout::ROW_MAJOR, std::string(name) + " must have ROW_MAJOR layout");
    require(
        is_dram_width_sharded(s) && s.memory_config().shard_spec().has_value(),
        std::string(name) + " must be WIDTH_SHARDED DRAM");
    const auto& ls = s.logical_shape();
    require(ls.rank() == 4, std::string(name) + " must have rank 4");
    require(s.padded_shape() == ls, std::string(name) + " padded_shape must match logical_shape");
    const std::uint32_t expected_cols = kExpertSharedBanks * expected_kt * kExpertSharedTile;
    require(
        ls[0] == 1U && ls[1] == 1U && ls[2] == expected_nt_per_bank && ls[3] == expected_cols,
        std::string(name) + " shape must be [1, 1, " + std::to_string(expected_nt_per_bank) + ", " +
            std::to_string(expected_cols) + "]");
    const ShardSpec& spec = *s.memory_config().shard_spec();
    require(spec.num_cores() == kExpertSharedBanks, std::string(name) + " DRAM shard must span 8 banks");
    require(
        spec.shape[0] == expected_nt_per_bank && spec.shape[1] == expected_kt * kExpertSharedTile,
        std::string(name) + " shard shape must be {" + std::to_string(expected_nt_per_bank) + ", " +
            std::to_string(expected_kt * kExpertSharedTile) + "}");
    require(!buffers_overlap(out, s), "out must not alias " + std::string(name));
    require(!buffers_overlap(code, s), std::string(name) + " must not alias its code tensor");
}

struct ValidatedExpertShared {
    ExpertSharedPlan plan;
    Shard16cInfo x_info;
    Shard16cInfo out_info;
};

ValidatedExpertShared validate_expert_shared_args(
    const Tensor& x,
    const Tensor& w_gate,
    const Tensor& w_up,
    const Tensor& w_down,
    const Tensor& shared_gate,
    const Tensor& out,
    const ExpertSharedConfig& cfg,
    const std::optional<Tensor>& live_rows_table,
    const std::optional<std::vector<CoreCoord>>& override_cores,
    const ExpertSharedScales& scales) {
    require(
        x.storage_type() == ttnn::StorageType::DEVICE && x.device() != nullptr && x.buffer() != nullptr,
        "x must be on a device");
    auto* dev = x.device();
    for (const auto& [name, t] :
         {std::pair{"w_gate", &w_gate},
          {"w_up", &w_up},
          {"w_down", &w_down},
          {"shared_gate", &shared_gate},
          {"out", &out}}) {
        require(
            t->storage_type() == ttnn::StorageType::DEVICE && t->device() != nullptr && t->buffer() != nullptr,
            std::string(name) + " must be on a device");
        require(t->device() == dev, std::string(name) + " must be on the same device as x");
    }

    require(x.dtype() == DataType::BFLOAT16 && x.layout() == Layout::TILE, "x must be BF16 TILE");
    require(
        shared_gate.dtype() == DataType::FLOAT32 && shared_gate.layout() == Layout::TILE,
        "shared_gate must be FP32 TILE");
    require(out.dtype() == DataType::FLOAT32 && out.layout() == Layout::TILE, "out must be FP32 TILE");
    require(
        w_gate.dtype() == w_up.dtype() && w_gate.dtype() == w_down.dtype(),
        "w_gate, w_up, w_down must share the same dtype");
    require(
        w_gate.dtype() == DataType::BFLOAT16 || w_gate.dtype() == DataType::BFLOAT8_B,
        "weights must be BFLOAT16 or BFLOAT8_B");

    const auto& xs = x.logical_shape();
    const auto& os = out.logical_shape();
    const auto& gs = shared_gate.logical_shape();
    const auto& gps = shared_gate.padded_shape();
    require(xs.rank() == 4 && x.padded_shape() == xs, "x must be rank-4 with matching padded_shape");
    require(
        xs[0] == 1U && xs[1] == 1U && xs[2] == kExpertSharedTile && xs[3] == kExpertSharedK,
        "x shape must be [1, 1, 32, 2048]");
    require(os.rank() == 4 && out.padded_shape() == os, "out must be rank-4 with matching padded_shape");
    require(
        os[0] == 1U && os[1] == 1U && os[2] == kExpertSharedTile && os[3] == kExpertSharedK,
        "out shape must be [1, 1, 32, 2048]");
    require(gs.rank() == 4 && gps.rank() == 4, "shared_gate must have rank 4");
    require(
        gs[0] == 1U && gs[1] == 1U && gs[2] == kExpertSharedTile && (gs[3] == 1U || gs[3] == kExpertSharedTile),
        "shared_gate logical shape must be [1, 1, 32, 1] or [1, 1, 32, 32]");
    require(
        gps[0] == 1U && gps[1] == 1U && gps[2] == kExpertSharedTile && gps[3] == kExpertSharedTile,
        "shared_gate padded shape must be [1, 1, 32, 32]");
    require(is_interleaved(shared_gate), "shared_gate must be INTERLEAVED");

    // BankLocalNMajor packed shapes:
    //   w_gate / w_up (K=2048, N=512 -> nt_per_bank=2): [1, 1, 64, 16384]
    //   w_down        (K=512, N=2048 -> nt_per_bank=8): [1, 1, 256, 4096]
    const std::uint32_t gu_rows = (kExpertSharedInter / kExpertSharedBanks);
    const std::uint32_t gu_cols = kExpertSharedBanks * kExpertSharedK;
    const std::uint32_t dn_rows = (kExpertSharedK / kExpertSharedBanks);
    const std::uint32_t dn_cols = kExpertSharedBanks * kExpertSharedInter;
    validate_packed_weight(w_gate, "w_gate", gu_rows, gu_cols);
    validate_packed_weight(w_up, "w_up", gu_rows, gu_cols);
    validate_packed_weight(w_down, "w_down", dn_rows, dn_cols);

    const Shard16cInfo x_info = inspect_16c(x, "x");
    const Shard16cInfo out_info = inspect_16c(out, "out");

    require(!buffers_overlap(out, x), "out must not alias x");
    require(!buffers_overlap(out, w_gate), "out must not alias w_gate");
    require(!buffers_overlap(out, w_up), "out must not alias w_up");
    require(!buffers_overlap(out, w_down), "out must not alias w_down");
    require(!buffers_overlap(out, shared_gate), "out must not alias shared_gate");

    if (live_rows_table.has_value()) {
        const Tensor& lt = *live_rows_table;
        require(
            lt.storage_type() == ttnn::StorageType::DEVICE && lt.device() == dev && lt.buffer() != nullptr,
            "live_rows_table must be on the same device as x");
        require(lt.dtype() == DataType::UINT32, "live_rows_table must be UINT32");
        require(lt.layout() == Layout::ROW_MAJOR, "live_rows_table must have ROW_MAJOR layout");
        require(lt.logical_volume() == 1U, "live_rows_table must have volume 1");
        require(is_interleaved(lt), "live_rows_table must be DRAM or L1 INTERLEAVED");
        require(!buffers_overlap(out, lt), "out must not alias live_rows_table");
    }

    const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
    const ExpertSharedPlan plan = plan_expert_shared(dev_info, w_gate.dtype(), cfg, override_cores);

    const bool has_any_scale =
        scales.w_gate_scales.has_value() || scales.w_up_scales.has_value() || scales.w_down_scales.has_value();
    if (plan.weight_format == WeightFormat::Q8Code) {
        require(
            scales.w_gate_scales.has_value() && scales.w_up_scales.has_value() && scales.w_down_scales.has_value(),
            "Q8Code requires w_gate_scales, w_up_scales, and w_down_scales");
        constexpr std::uint32_t kGuNtPerBank = (kExpertSharedInter / kExpertSharedTile) / kExpertSharedBanks;
        constexpr std::uint32_t kGuKt = kExpertSharedK / kExpertSharedTile;
        constexpr std::uint32_t kDnNtPerBank = (kExpertSharedK / kExpertSharedTile) / kExpertSharedBanks;
        constexpr std::uint32_t kDnKt = kExpertSharedInter / kExpertSharedTile;
        validate_packed_scale(*scales.w_gate_scales, "w_gate_scales", dev, w_gate, out, kGuNtPerBank, kGuKt);
        validate_packed_scale(*scales.w_up_scales, "w_up_scales", dev, w_up, out, kGuNtPerBank, kGuKt);
        validate_packed_scale(*scales.w_down_scales, "w_down_scales", dev, w_down, out, kDnNtPerBank, kDnKt);
    } else {
        require(!has_any_scale, "scales must not be provided for non-Q8Code weights");
    }

    return ValidatedExpertShared{.plan = plan, .x_info = x_info, .out_info = out_info};
}

struct ExpertSharedDeviceOperation {
    struct operation_attributes_t {
        MathFidelity fidelity = MathFidelity::HiFi4;
        std::uint32_t m_live = 1U;
        std::optional<WeightFormat> weight_format = std::nullopt;
        bool allow_half_live = true;
    };
    struct tensor_args_t {
        const Tensor& x;
        const Tensor& w_gate;
        const Tensor& w_up;
        const Tensor& w_down;
        const Tensor& shared_gate;
        const Tensor& out;
        std::optional<Tensor> live_rows_table;
        ExpertSharedScales scales;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*out*/) {
            return make_expert_shared_descriptor(
                args.x,
                args.w_gate,
                args.w_up,
                args.w_down,
                args.shared_gate,
                args.out,
                ExpertSharedConfig{
                    .fidelity = attrs.fidelity,
                    .m_live = attrs.m_live == 0U ? 1U : attrs.m_live,
                    .weight_format = attrs.weight_format,
                    .allow_half_live = attrs.allow_half_live},
                args.live_rows_table,
                std::nullopt,
                args.scales);
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const auto opt_spec = [](const std::optional<Tensor>& t) -> std::optional<TensorSpec> {
            return t.has_value() ? std::optional<TensorSpec>(t->tensor_spec()) : std::nullopt;
        };
        const std::uint32_t live_page_bytes =
            (args.live_rows_table.has_value() && args.live_rows_table->buffer() != nullptr)
                ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size())
                : 0U;
        return ttsl::hash::hash_objects_with_default_seed(
            static_cast<std::uint32_t>(attrs.fidelity),
            attrs.weight_format.has_value() ? static_cast<std::uint32_t>(*attrs.weight_format) : 0xFFFFFFFFU,
            args.live_rows_table.has_value(),
            args.live_rows_table.has_value() ? 0U : attrs.m_live,
            attrs.allow_half_live,
            args.x.tensor_spec(),
            args.w_gate.tensor_spec(),
            args.w_up.tensor_spec(),
            args.w_down.tensor_spec(),
            args.shared_gate.tensor_spec(),
            args.out.tensor_spec(),
            opt_spec(args.live_rows_table),
            opt_spec(args.scales.w_gate_scales),
            opt_spec(args.scales.w_up_scales),
            opt_spec(args.scales.w_down_scales),
            live_page_bytes);
    }
};

ProgramDescriptor merge_disjoint_descriptors(ProgramDescriptor a, ProgramDescriptor b) {
    for (auto& k : b.kernels) {
        a.kernels.push_back(std::move(k));
    }
    for (auto& cb : b.cbs) {
        a.cbs.push_back(std::move(cb));
    }
    for (auto& s : b.semaphores) {
        a.semaphores.push_back(std::move(s));
    }
    return a;
}

struct ExpertDownWithSharedDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t down_m_live = 32U;
        MathFidelity shared_fidelity = MathFidelity::HiFi4;
        std::uint32_t shared_m_live = 1U;
        std::optional<WeightFormat> shared_weight_format = std::nullopt;
        bool shared_allow_half_live = true;
    };
    struct tensor_args_t {
        const Tensor& h;
        const Tensor& w_routed_down;
        const Tensor& idx;
        const Tensor& routed_out;
        const Tensor& x;
        const Tensor& w_shared_gate;
        const Tensor& w_shared_up;
        const Tensor& w_shared_down;
        const Tensor& shared_gate;
        const Tensor& shared_out;
        std::optional<Tensor> live_rows_table;
        ExpertSharedScales shared_scales;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& routed_out) {
            ProgramDescriptor down_desc = make_expert_down_descriptor(
                args.h,
                args.w_routed_down,
                args.idx,
                routed_out,
                ExpertDownConfig{.m_live = attrs.down_m_live},
                args.live_rows_table);
            const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*args.h.device());
            const std::vector<CoreCoord> shared_cores =
                select_disjoint_expert_shared_cores(dev_info, down_desc.kernels.front().core_ranges);
            ProgramDescriptor shared_desc = make_expert_shared_descriptor(
                args.x,
                args.w_shared_gate,
                args.w_shared_up,
                args.w_shared_down,
                args.shared_gate,
                args.shared_out,
                ExpertSharedConfig{
                    .fidelity = attrs.shared_fidelity,
                    .m_live = attrs.shared_m_live == 0U ? 1U : attrs.shared_m_live,
                    .weight_format = attrs.shared_weight_format,
                    .allow_half_live = attrs.shared_allow_half_live},
                args.live_rows_table,
                shared_cores,
                args.shared_scales);
            return merge_disjoint_descriptors(std::move(down_desc), std::move(shared_desc));
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.routed_out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.routed_out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const std::uint32_t w_down_page_bytes =
            args.w_routed_down.buffer() != nullptr
                ? static_cast<std::uint32_t>(args.w_routed_down.buffer()->aligned_page_size())
                : 0U;
        const std::uint32_t idx_page_bytes =
            args.idx.buffer() != nullptr ? static_cast<std::uint32_t>(args.idx.buffer()->aligned_page_size()) : 0U;
        const std::uint32_t live_page_bytes =
            (args.live_rows_table.has_value() && args.live_rows_table->buffer() != nullptr)
                ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size())
                : 0U;
        const auto opt_spec = [](const std::optional<Tensor>& t) -> std::optional<TensorSpec> {
            return t.has_value() ? std::optional<TensorSpec>(t->tensor_spec()) : std::nullopt;
        };
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.down_m_live,
            static_cast<std::uint32_t>(attrs.shared_fidelity),
            attrs.shared_weight_format.has_value() ? static_cast<std::uint32_t>(*attrs.shared_weight_format)
                                                   : 0xFFFFFFFFU,
            args.live_rows_table.has_value(),
            args.live_rows_table.has_value() ? 0U : attrs.shared_m_live,
            attrs.shared_allow_half_live,
            args.h.tensor_spec(),
            args.w_routed_down.tensor_spec(),
            args.idx.tensor_spec(),
            args.routed_out.tensor_spec(),
            args.x.tensor_spec(),
            args.w_shared_gate.tensor_spec(),
            args.w_shared_up.tensor_spec(),
            args.w_shared_down.tensor_spec(),
            args.shared_gate.tensor_spec(),
            args.shared_out.tensor_spec(),
            opt_spec(args.live_rows_table),
            opt_spec(args.shared_scales.w_gate_scales),
            opt_spec(args.shared_scales.w_up_scales),
            opt_spec(args.shared_scales.w_down_scales),
            w_down_page_bytes,
            idx_page_bytes,
            live_page_bytes);
    }
};

}  // namespace

namespace detail {

ExpertSharedPlan validate_expert_shared_args(
    const Tensor& x,
    const Tensor& w_gate,
    const Tensor& w_up,
    const Tensor& w_down,
    const Tensor& shared_gate,
    const Tensor& out,
    const ExpertSharedConfig& cfg,
    const std::optional<Tensor>& live_rows_table,
    const std::optional<std::vector<CoreCoord>>& override_cores,
    const ExpertSharedScales& scales) {
    return ttiom::ops::validate_expert_shared_args(
               x, w_gate, w_up, w_down, shared_gate, out, cfg, live_rows_table, override_cores, scales)
        .plan;
}

}  // namespace detail

std::vector<CoreCoord> select_disjoint_expert_shared_cores(
    const DenseStreamDeviceInfo& dev, const CoreRangeSet& occupied) {
    require(dev.grid_x > 0U && dev.grid_y > 0U, "device grid must be non-empty");
    std::set<std::pair<std::size_t, std::size_t>> used;
    for (const CoreCoord& c : corerange_to_cores(occupied)) {
        used.emplace(c.x, c.y);
    }
    std::vector<CoreCoord> free_cores;
    free_cores.reserve(kExpertSharedTotalCores);
    // Prefer spreading across y rows (2 per row east-first for 8 banks), ordered ascending in x within each row
    // so contiguous 2x8 selections form a row-major rectangle (zero per-core runtime args).
    for (std::size_t y = 0; y < dev.grid_y && free_cores.size() < kExpertSharedTotalCores; ++y) {
        const std::size_t row_start = free_cores.size();
        std::uint32_t row_picked = 0U;
        for (std::size_t x = dev.grid_x; x-- > 0 && row_picked < 2U && free_cores.size() < kExpertSharedTotalCores;) {
            if (!used.count({x, y})) {
                free_cores.emplace_back(x, y);
                used.emplace(x, y);
                ++row_picked;
            }
        }
        std::reverse(free_cores.begin() + static_cast<std::ptrdiff_t>(row_start), free_cores.end());
    }
    // Row-major fallback if fewer than 16 cores were picked in the 2/row pass.
    for (std::size_t y = 0; y < dev.grid_y && free_cores.size() < kExpertSharedTotalCores; ++y) {
        for (std::size_t x = 0; x < dev.grid_x && free_cores.size() < kExpertSharedTotalCores; ++x) {
            if (!used.count({x, y})) {
                free_cores.emplace_back(x, y);
                used.emplace(x, y);
            }
        }
    }
    require(free_cores.size() == kExpertSharedTotalCores, "cannot find 16 disjoint cores");
    return free_cores;
}

ExpertSharedPlan plan_expert_shared(
    const DenseStreamDeviceInfo& dev,
    ttnn::DataType w_dtype,
    const ExpertSharedConfig& cfg,
    std::optional<std::vector<CoreCoord>> override_cores) {
    require(dev.banks == kExpertSharedBanks, "requires an 8-bank DRAM device");
    require(cfg.m_live >= 1U && cfg.m_live <= 32U, "m_live must be in [1, 32]");

    const WeightFormat wfmt =
        cfg.weight_format.has_value() ? *cfg.weight_format : detail::weight_format_from_dtype(w_dtype);
    require(
        wfmt == WeightFormat::Bf16 || wfmt == WeightFormat::Bfp8B || wfmt == WeightFormat::Q8Code,
        "only Bf16, Bfp8B, and Q8Code are supported");
    if (wfmt == WeightFormat::Q8Code) {
        require(w_dtype == DataType::BFLOAT8_B, "Q8Code requires BFLOAT8_B code tensor");
    } else if (cfg.weight_format.has_value()) {
        const WeightFormat dtype_fmt = detail::weight_format_from_dtype(w_dtype);
        require(wfmt == dtype_fmt, "cfg.weight_format does not match weight tensor dtype");
    }
    const MathFidelity fid = cfg.fidelity.has_value()
                                 ? *cfg.fidelity
                                 : (wfmt == WeightFormat::Bfp8B ? MathFidelity::HiFi2 : MathFidelity::HiFi4);
    if (wfmt == WeightFormat::Q8Code) {
        require(fid == MathFidelity::HiFi4, "Q8Code requires HiFi4 fidelity");
    }

    ExpertSharedPlan p;
    p.m_live = cfg.m_live;
    p.weight_format = wfmt;
    p.fidelity = fid;
    if (override_cores.has_value()) {
        require(override_cores->size() == kExpertSharedTotalCores, "override_cores must have 16 cores");
        std::set<std::pair<std::size_t, std::size_t>> seen;
        for (const CoreCoord& c : *override_cores) {
            require(c.x < dev.grid_x && c.y < dev.grid_y, "override_cores contains out-of-bounds core");
            require(seen.emplace(c.x, c.y).second, "override_cores contains duplicate core");
        }
        p.cores = *override_cores;
    } else {
        p.cores = select_cores(dev, DenseStreamPlacement::Direct16c, kExpertSharedCoresPerBank);
    }
    p.core_bank.resize(kExpertSharedTotalCores);
    p.core_sub.resize(kExpertSharedTotalCores);
    for (std::uint32_t cid = 0; cid < kExpertSharedTotalCores; ++cid) {
        p.core_bank[cid] = cid / kExpertSharedCoresPerBank;
        p.core_sub[cid] = cid % kExpertSharedCoresPerBank;
    }

    const std::uint64_t w_tile_bytes = detail::dense_stream_weight_tile_bytes(wfmt);
    const std::uint64_t cb_x = 64ULL * 2048ULL;
    const std::uint64_t cb_w = std::uint64_t{p.ring_w_slots} * p.blk_k * w_tile_bytes;
    const std::uint64_t cb_h_local = 2048ULL;
    const std::uint64_t cb_h = 16ULL * 2048ULL;
    const std::uint64_t cb_gate_in = 4096ULL;
    const std::uint64_t cb_gate_sig = 4096ULL;
    const std::uint64_t cb_out = 4ULL * 4096ULL;
    const std::uint64_t cb_live = 64ULL;
    const std::uint64_t cb_s = (wfmt == WeightFormat::Q8Code) ? (std::uint64_t{p.ring_w_slots} * 4096ULL) : 0ULL;
    const std::uint64_t cb_scr = (wfmt == WeightFormat::Q8Code) ? (2ULL * p.blk_k * 64ULL) : 0ULL;
    p.cb_bytes = cb_x + cb_w + cb_h_local + cb_h + cb_gate_in + cb_gate_sig + cb_out + cb_live + cb_s + cb_scr;
    require(p.cb_bytes <= dev.l1_available_bytes, "circular buffers exceed available L1");
    return p;
}

ProgramDescriptor make_expert_shared_descriptor(
    const Tensor& x,
    const Tensor& w_gate,
    const Tensor& w_up,
    const Tensor& w_down,
    const Tensor& shared_gate,
    const Tensor& out,
    const ExpertSharedConfig& cfg,
    std::optional<Tensor> live_rows_table,
    std::optional<std::vector<CoreCoord>> override_cores,
    const ExpertSharedScales& scales,
    bool wait_gate_sem) {
    const ValidatedExpertShared v = validate_expert_shared_args(
        x, w_gate, w_up, w_down, shared_gate, out, cfg, live_rows_table, override_cores, scales);
    auto* dev = x.device();
    const ExpertSharedPlan& plan = v.plan;
    const Shard16cInfo& x_info = v.x_info;
    const Shard16cInfo& out_info = v.out_info;

    const std::uint32_t out_mode = [&]() -> std::uint32_t {
        if (!out_info.is_l1) {
            return 0U;
        }
        return (out_info.shard_cores == plan.cores) ? 1U : 2U;
    }();

    const CoreRangeSet core_set = detail::cores_to_range_set(plan.cores).merge_ranges();
    const std::uint32_t w_tile_bytes = detail::dense_stream_weight_tile_bytes(plan.weight_format);
    const tt::DataFormat w_df = to_data_format(w_gate.dtype());

    constexpr std::uint32_t kCbX = tt::CBIndex::c_0;
    constexpr std::uint32_t kCbW = tt::CBIndex::c_1;
    constexpr std::uint32_t kCbHLocal = tt::CBIndex::c_2;
    constexpr std::uint32_t kCbH = tt::CBIndex::c_3;
    constexpr std::uint32_t kCbGateIn = tt::CBIndex::c_4;
    constexpr std::uint32_t kCbGateSig = tt::CBIndex::c_5;
    constexpr std::uint32_t kCbOut = tt::CBIndex::c_6;
    constexpr std::uint32_t kCbLive = tt::CBIndex::c_7;
    constexpr std::uint32_t kCbS = tt::CBIndex::c_8;
    constexpr std::uint32_t kCbScr = tt::CBIndex::c_9;
    const bool is_q8 = (plan.weight_format == WeightFormat::Q8Code);

    constexpr std::uint32_t kSemX = 0U;
    constexpr std::uint32_t kSemH = 1U;
    constexpr std::uint32_t kReadNoc = 0U;
    constexpr std::uint32_t kWriteNoc = 1U;

    ProgramDescriptor desc;
    auto add_cb = [&](std::uint32_t idx,
                      std::uint32_t total_bytes,
                      tt::DataFormat df,
                      std::uint32_t page_bytes,
                      Buffer* buf = nullptr) {
        CBDescriptor cb;
        cb.total_size = total_bytes;
        cb.core_ranges = core_set;
        cb.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = static_cast<std::uint8_t>(idx), .data_format = df, .page_size = page_bytes});
        cb.buffer = buf;
        desc.cbs.push_back(std::move(cb));
    };

    add_cb(kCbX, 64U * 2048U, tt::DataFormat::Float16_b, 2048U);
    add_cb(kCbW, plan.ring_w_slots * plan.blk_k * w_tile_bytes, w_df, w_tile_bytes);
    add_cb(kCbHLocal, 2048U, tt::DataFormat::Float16_b, 2048U);
    add_cb(kCbH, 16U * 2048U, tt::DataFormat::Float16_b, 2048U);
    add_cb(kCbGateIn, 4096U, tt::DataFormat::Float32, 4096U);
    add_cb(kCbGateSig, 4096U, tt::DataFormat::Float32, 4096U);
    add_cb(kCbOut, 4U * 4096U, tt::DataFormat::Float32, 4096U, out_mode == 1U ? out.buffer() : nullptr);
    add_cb(kCbLive, 64U, tt::DataFormat::UInt32, 64U);
    if (is_q8) {
        constexpr std::uint32_t kStripBytes = static_cast<std::uint32_t>(kQ8ScaleStripBytes);
        add_cb(kCbS, plan.ring_w_slots * 4096U, tt::DataFormat::Float32, 4096U);
        add_cb(kCbScr, 2U * plan.blk_k * kStripBytes, tt::DataFormat::UInt16, kStripBytes);
    }

    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = kSemX, .core_type = tt::CoreType::WORKER, .core_ranges = core_set, .initial_value = 0U});
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = kSemH, .core_type = tt::CoreType::WORKER, .core_ranges = core_set, .initial_value = 0U});
    if (wait_gate_sem) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = kExpertSharedGateSem,
            .core_type = tt::CoreType::WORKER,
            .core_ranges = core_set,
            .initial_value = 0U});
    }

    const RectInfo rect = detect_row_major_rect(plan.cores);

    // Reader kernel (NCRISC, NOC_0).
    KernelDescriptor rd;
    rd.kernel_source = is_q8 ? (std::string("#define EXPERT_SHARED_Q8 1\n") + expert_shared_kernels::reader)
                             : std::string(expert_shared_kernels::reader);
    rd.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
    rd.core_ranges = core_set;
    rd.compile_time_args = {kCbW, w_tile_bytes, plan.blk_k, kReadNoc, rect.is_rect ? 1U : 0U, rect.x0, rect.y0, rect.w};
    if (is_q8) {
        rd.compile_time_args.push_back(kCbS);
        rd.compile_time_args.push_back(kCbScr);
        rd.compile_time_args.push_back(static_cast<std::uint32_t>(kQ8ScaleStripBytes));
    }
    rd.config = ReaderConfigDescriptor{};

    // Compute kernel (TRISC, FP32 DEST).
    ComputeConfigDescriptor cc;
    cc.math_fidelity = plan.fidelity;
    cc.fp32_dest_acc_en = true;
    cc.math_approx_mode = false;
    cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    cc.unpack_to_dest_mode[kCbGateIn] = UnpackToDestMode::UnpackToDestFp32;
    cc.unpack_to_dest_mode[kCbGateSig] = UnpackToDestMode::UnpackToDestFp32;
    if (is_q8) {
        cc.unpack_to_dest_mode[kCbS] = UnpackToDestMode::UnpackToDestFp32;
    }

    const bool allow_half_live = cfg.allow_half_live && (live_rows_table.has_value() || plan.m_live > 4U);
    const std::string half_live_prefix =
        allow_half_live ? "#define TTIOM_ALLOW_HALF_LIVE 1\n" : "#define TTIOM_ALLOW_HALF_LIVE 0\n";

    KernelDescriptor mm;
    mm.kernel_source = half_live_prefix;
    if (is_q8) {
        mm.kernel_source += "#define EXPERT_SHARED_Q8 1\n";
        mm.kernel_source += q8_code_matmul_kernels::scale_apply_helper;
    }
    mm.kernel_source += expert_shared_kernels::compute;
    mm.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
    mm.core_ranges = core_set;
    mm.compile_time_args = {kCbX, kCbW, kCbHLocal, kCbH, kCbGateIn, kCbGateSig, kCbOut, kCbLive, plan.blk_k};
    if (is_q8) {
        mm.compile_time_args.push_back(kCbS);
    }
    mm.config = cc;

    // Writer kernel (BRISC, NOC_1).
    KernelDescriptor wr;
    wr.kernel_source = half_live_prefix + expert_shared_kernels::writer;
    wr.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
    wr.core_ranges = core_set;
    wr.compile_time_args = {
        kCbX,
        kCbHLocal,
        kCbH,
        kCbGateIn,
        kCbOut,
        kCbLive,
        x_info.is_l1 ? 1U : 0U,
        out_mode,
        live_rows_table.has_value() ? 1U : 0U,
        plan.m_live,
        kSemX,
        kSemH,
        kWriteNoc,
        wait_gate_sem ? 1U : 0U,
        kExpertSharedGateSem,
        rect.is_rect ? 1U : 0U,
        rect.x0,
        rect.y0,
        rect.w};
    TensorAccessorArgs(*x.buffer()).append_to(wr.compile_time_args);
    TensorAccessorArgs(*shared_gate.buffer()).append_to(wr.compile_time_args);
    TensorAccessorArgs(*out.buffer()).append_to(wr.compile_time_args);
    if (live_rows_table.has_value()) {
        TensorAccessorArgs(*live_rows_table->buffer()).append_to(wr.compile_time_args);
    } else {
        TensorAccessorArgs(*x.buffer()).append_to(wr.compile_time_args);
    }
    wr.config = WriterConfigDescriptor{};

    std::vector<std::uint32_t> worker_xy(kExpertSharedTotalCores);
    for (std::uint32_t cid = 0; cid < kExpertSharedTotalCores; ++cid) {
        worker_xy[cid] = pack_xy(dev->worker_core_from_logical_core(plan.cores[cid]));
    }
    std::vector<std::uint32_t> x_shard_xy(kExpertSharedTotalCores, 0U);
    if (x_info.is_l1) {
        for (std::uint32_t s = 0; s < kExpertSharedTotalCores; ++s) {
            x_shard_xy[s] = pack_xy(dev->worker_core_from_logical_core(x_info.shard_cores[s]));
        }
    }
    std::vector<std::uint32_t> out_shard_xy(kExpertSharedTotalCores, 0U);
    if (out_mode == 2U) {
        for (std::uint32_t s = 0; s < kExpertSharedTotalCores; ++s) {
            out_shard_xy[s] = pack_xy(dev->worker_core_from_logical_core(out_info.shard_cores[s]));
        }
    }
    Buffer* x_buf = x.buffer();
    Buffer* wg_buf = w_gate.buffer();
    Buffer* wu_buf = w_up.buffer();
    Buffer* wd_buf = w_down.buffer();
    Buffer* g_buf = shared_gate.buffer();
    Buffer* o_buf = out.buffer();
    Buffer* l_buf = live_rows_table.has_value() ? live_rows_table->buffer() : nullptr;
    Buffer* wgs_buf = is_q8 ? scales.w_gate_scales->buffer() : nullptr;
    Buffer* wus_buf = is_q8 ? scales.w_up_scales->buffer() : nullptr;
    Buffer* wds_buf = is_q8 ? scales.w_down_scales->buffer() : nullptr;

    if (is_q8) {
        rd.emplace_common_runtime_args({wg_buf, wu_buf, wd_buf, wgs_buf, wus_buf, wds_buf});
    } else {
        rd.emplace_common_runtime_args({wg_buf, wu_buf, wd_buf});
    }

    KernelDescriptor::RTArgList wr_common;
    wr_common.reserve(
        4U + kExpertSharedTotalCores + (x_info.is_l1 ? kExpertSharedTotalCores : 0U) +
        (out_mode == 2U ? kExpertSharedTotalCores : 0U));
    wr_common.push_back(x_buf);
    wr_common.push_back(g_buf);
    wr_common.push_back(o_buf);
    if (l_buf != nullptr) {
        wr_common.push_back(l_buf);
    } else {
        wr_common.push_back(0U);
    }
    for (std::uint32_t p = 0; p < kExpertSharedTotalCores; ++p) {
        wr_common.push_back(worker_xy[p]);
    }
    if (x_info.is_l1) {
        for (std::uint32_t s = 0; s < kExpertSharedTotalCores; ++s) {
            wr_common.push_back(x_shard_xy[s]);
        }
    }
    if (out_mode == 2U) {
        for (std::uint32_t s = 0; s < kExpertSharedTotalCores; ++s) {
            wr_common.push_back(out_shard_xy[s]);
        }
    }
    wr.emplace_common_runtime_args(wr_common);

    if (!rect.is_rect) {
        for (std::uint32_t cid = 0; cid < kExpertSharedTotalCores; ++cid) {
            const CoreCoord c = plan.cores[cid];
            rd.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{cid});
            wr.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{cid});
        }
    }

    desc.kernels.push_back(std::move(rd));
    desc.kernels.push_back(std::move(mm));
    desc.kernels.push_back(std::move(wr));
    return desc;
}

void expert_shared(
    const Tensor& x,
    const Tensor& w_gate,
    const Tensor& w_up,
    const Tensor& w_down,
    const Tensor& shared_gate,
    const Tensor& out,
    const ExpertSharedConfig& cfg,
    std::optional<Tensor> live_rows_table,
    const ExpertSharedScales& scales) {
    const ValidatedExpertShared v = validate_expert_shared_args(
        x, w_gate, w_up, w_down, shared_gate, out, cfg, live_rows_table, std::nullopt, scales);
    ttnn::device_operation::launch<ExpertSharedDeviceOperation>(
        ExpertSharedDeviceOperation::operation_attributes_t{
            .fidelity = v.plan.fidelity,
            .m_live = live_rows_table.has_value() ? 0U : v.plan.m_live,
            .weight_format = v.plan.weight_format,
            .allow_half_live = cfg.allow_half_live},
        ExpertSharedDeviceOperation::tensor_args_t{
            .x = x,
            .w_gate = w_gate,
            .w_up = w_up,
            .w_down = w_down,
            .shared_gate = shared_gate,
            .out = out,
            .live_rows_table = std::move(live_rows_table),
            .scales = scales});
}

void expert_down_with_shared(
    const Tensor& h,
    const Tensor& w_routed_down,
    const Tensor& idx,
    const Tensor& routed_out,
    const Tensor& x,
    const Tensor& w_shared_gate,
    const Tensor& w_shared_up,
    const Tensor& w_shared_down,
    const Tensor& shared_gate,
    const Tensor& shared_out,
    const ExpertDownConfig& down_cfg,
    const ExpertSharedConfig& shared_cfg,
    std::optional<Tensor> live_rows_table,
    const ExpertSharedScales& shared_scales) {
    const ExpertDownPlan down_plan =
        detail::validate_expert_down_args(h, w_routed_down, idx, routed_out, down_cfg, live_rows_table);
    auto* dev = h.device();
    require(
        x.storage_type() == ttnn::StorageType::DEVICE && x.device() == dev && x.buffer() != nullptr,
        "expert_down_with_shared: x must be on the same device as h");
    const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
    const std::vector<CoreCoord> disjoint_cores = select_disjoint_expert_shared_cores(dev_info, down_plan.worker_grid);
    const ValidatedExpertShared shared_v = validate_expert_shared_args(
        x,
        w_shared_gate,
        w_shared_up,
        w_shared_down,
        shared_gate,
        shared_out,
        shared_cfg,
        live_rows_table,
        disjoint_cores,
        shared_scales);

    // Cross-op non-aliasing checks.
    require(!buffers_overlap(routed_out, shared_out), "routed_out must not alias shared_out");
    require(!buffers_overlap(routed_out, x), "routed_out must not alias x");
    require(!buffers_overlap(routed_out, w_shared_gate), "routed_out must not alias w_shared_gate");
    require(!buffers_overlap(routed_out, w_shared_up), "routed_out must not alias w_shared_up");
    require(!buffers_overlap(routed_out, w_shared_down), "routed_out must not alias w_shared_down");
    require(!buffers_overlap(routed_out, shared_gate), "routed_out must not alias shared_gate");
    if (shared_scales.w_gate_scales.has_value()) {
        require(!buffers_overlap(routed_out, *shared_scales.w_gate_scales), "routed_out must not alias w_gate_scales");
        require(!buffers_overlap(routed_out, *shared_scales.w_up_scales), "routed_out must not alias w_up_scales");
        require(!buffers_overlap(routed_out, *shared_scales.w_down_scales), "routed_out must not alias w_down_scales");
    }
    require(!buffers_overlap(shared_out, h), "shared_out must not alias h");
    require(!buffers_overlap(shared_out, w_routed_down), "shared_out must not alias w_routed_down");
    require(!buffers_overlap(shared_out, idx), "shared_out must not alias idx");

    ttnn::device_operation::launch<ExpertDownWithSharedDeviceOperation>(
        ExpertDownWithSharedDeviceOperation::operation_attributes_t{
            .down_m_live = down_plan.m_live,
            .shared_fidelity = shared_v.plan.fidelity,
            .shared_m_live = live_rows_table.has_value() ? 0U : shared_v.plan.m_live,
            .shared_weight_format = shared_v.plan.weight_format,
            .shared_allow_half_live = shared_cfg.allow_half_live},
        ExpertDownWithSharedDeviceOperation::tensor_args_t{
            .h = h,
            .w_routed_down = w_routed_down,
            .idx = idx,
            .routed_out = routed_out,
            .x = x,
            .w_shared_gate = w_shared_gate,
            .w_shared_up = w_shared_up,
            .w_shared_down = w_shared_down,
            .shared_gate = shared_gate,
            .shared_out = shared_out,
            .live_rows_table = std::move(live_rows_table),
            .shared_scales = shared_scales});
}

}  // namespace ttiom::ops
