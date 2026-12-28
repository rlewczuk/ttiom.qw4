// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/bfp4_expert_down.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/bfp4_expert_down/bfp4_expert_down_kernel_sources.hpp"
#include "ops/bfp4_expert_down/plan.hpp"
#include "ops/expert_shared/validate.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::DataType;
using ttnn::Layout;
using ttnn::Tensor;

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("bfp4_expert_down: " + what);
    }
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

bool is_l1_block_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::BLOCK_SHARDED;
}

std::uint32_t pack_xy(const CoreCoord& phys) {
    return (static_cast<std::uint32_t>(phys.x) << 16U) | (static_cast<std::uint32_t>(phys.y) & 0xFFFFU);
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

struct OutLayoutInfo {
    bool is_l1_sharded = false;
    std::uint32_t shard_tiles = 0;
    std::vector<CoreCoord> shard_cores;
};

OutLayoutInfo inspect_out_layout(const Tensor& out, std::uint32_t nt) {
    OutLayoutInfo info;
    if (is_dram_interleaved(out)) {
        return info;
    }
    require(
        is_l1_width_sharded(out) && out.memory_config().shard_spec().has_value(),
        "out must be DRAM INTERLEAVED or L1 WIDTH_SHARDED");
    const ShardSpec& spec = *out.memory_config().shard_spec();
    require(
        spec.shape[0] == detail::kBfp4ExpertDownTile && spec.shape[1] >= detail::kBfp4ExpertDownTile &&
            (spec.shape[1] % detail::kBfp4ExpertDownTile) == 0U,
        "out L1 shard shape must be {32, shard_tiles * 32}");
    const std::uint32_t shard_tiles = spec.shape[1] / detail::kBfp4ExpertDownTile;
    require((nt % shard_tiles) == 0U, "out L1 shard_tiles must divide N / 32");
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    const std::vector<CoreCoord> cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    require(cores.size() == (nt / shard_tiles), "out L1 shard core count must equal (N / 32) / shard_tiles");
    require(cores.size() <= 64U, "out L1 shard core count exceeds supported maximum (64)");
    info.is_l1_sharded = true;
    info.shard_tiles = shard_tiles;
    info.shard_cores = cores;
    return info;
}

bool physical_rect_is_monotonic(ttnn::MeshDevice& dev, std::uint32_t rect_w, std::uint32_t rect_h) {
    if (rect_w * rect_h <= 1U) {
        return false;
    }
    std::vector<std::uint32_t> xs(rect_w);
    std::vector<std::uint32_t> ys(rect_h);
    for (std::uint32_t x = 0; x < rect_w; ++x) {
        xs[x] = static_cast<std::uint32_t>(dev.worker_core_from_logical_core(CoreCoord{x, 0}).x);
        if (x > 0U && xs[x] <= xs[x - 1U]) {
            return false;
        }
    }
    for (std::uint32_t y = 0; y < rect_h; ++y) {
        ys[y] = static_cast<std::uint32_t>(dev.worker_core_from_logical_core(CoreCoord{0, y}).y);
        if (y > 0U && ys[y] <= ys[y - 1U]) {
            return false;
        }
    }
    for (std::uint32_t y = 0; y < rect_h; ++y) {
        for (std::uint32_t x = 0; x < rect_w; ++x) {
            const CoreCoord p = dev.worker_core_from_logical_core(CoreCoord{x, y});
            if (static_cast<std::uint32_t>(p.x) != xs[x] || static_cast<std::uint32_t>(p.y) != ys[y]) {
                return false;
            }
        }
    }
    return true;
}

struct HShardInfo {
    bool is_l1 = false;
    std::uint32_t grid_w = 0;
    std::uint32_t grid_h = 0;
    std::uint32_t shard_ht = 0;
    std::uint32_t shard_wt = 0;
    std::vector<std::uint32_t> col_x;
    std::vector<std::uint32_t> row_y;
};

HShardInfo inspect_h_shard(const Tensor& h, std::uint32_t g, std::uint32_t kt) {
    HShardInfo info;
    if (is_dram_interleaved(h)) {
        return info;
    }
    require(
        is_l1_block_sharded(h) && h.memory_config().shard_spec().has_value(),
        "h must be DRAM INTERLEAVED or L1 BLOCK_SHARDED");
    const ShardSpec& spec = *h.memory_config().shard_spec();
    require(spec.orientation == ShardOrientation::ROW_MAJOR, "h L1 shard orientation must be ROW_MAJOR");
    require(spec.grid.ranges().size() == 1U, "h L1 shard grid must be a single rectangle");
    const CoreRange& rect = spec.grid.ranges().front();
    const std::uint32_t grid_w = static_cast<std::uint32_t>(rect.end_coord.x - rect.start_coord.x + 1U);
    const std::uint32_t grid_h = static_cast<std::uint32_t>(rect.end_coord.y - rect.start_coord.y + 1U);
    require(
        spec.shape[0] >= detail::kBfp4ExpertDownTile && (spec.shape[0] % detail::kBfp4ExpertDownTile) == 0U &&
            spec.shape[1] >= detail::kBfp4ExpertDownTile && (spec.shape[1] % detail::kBfp4ExpertDownTile) == 0U,
        "h L1 shard shape must be positive multiples of 32");
    const std::uint32_t shard_ht = spec.shape[0] / detail::kBfp4ExpertDownTile;
    const std::uint32_t shard_wt = spec.shape[1] / detail::kBfp4ExpertDownTile;
    require(grid_h * shard_ht == g, "h L1 shard height * grid_h must equal G");
    require(grid_w * shard_wt == kt, "h L1 shard width * grid_w must equal K / 32");

    auto* dev = h.device();
    info.col_x.resize(grid_w);
    info.row_y.resize(grid_h);
    for (std::uint32_t sy = 0U; sy < grid_h; ++sy) {
        for (std::uint32_t sx = 0U; sx < grid_w; ++sx) {
            const CoreCoord p =
                dev->worker_core_from_logical_core(CoreCoord{rect.start_coord.x + sx, rect.start_coord.y + sy});
            if (sy == 0U) {
                info.col_x[sx] = static_cast<std::uint32_t>(p.x);
            } else {
                require(
                    static_cast<std::uint32_t>(p.x) == info.col_x[sx], "h L1 shard grid physical X must be separable");
            }
            if (sx == 0U) {
                info.row_y[sy] = static_cast<std::uint32_t>(p.y);
            } else {
                require(
                    static_cast<std::uint32_t>(p.y) == info.row_y[sy], "h L1 shard grid physical Y must be separable");
            }
        }
    }
    info.is_l1 = true;
    info.grid_w = grid_w;
    info.grid_h = grid_h;
    info.shard_ht = shard_ht;
    info.shard_wt = shard_wt;
    return info;
}

struct ValidatedBfp4ExpertDown {
    Bfp4ExpertDownPlan plan;
    HShardInfo h_info;
    OutLayoutInfo out_info;
    DenseStreamDeviceInfo dev_info;
};

ValidatedBfp4ExpertDown validate_bfp4_expert_down_impl(
    const Tensor& h,
    const Tensor& w,
    const Tensor& idx,
    const Tensor& out,
    const Bfp4ExpertDownConfig& cfg,
    const std::optional<Tensor>& live_rows_table) {
    require(
        h.storage_type() == ttnn::StorageType::DEVICE && h.device() != nullptr && h.buffer() != nullptr,
        "h must be on a device");
    auto* dev = h.device();
    for (const auto& [name, t] : {std::pair{"w_down", &w}, {"idx", &idx}, {"out", &out}}) {
        require(
            t->storage_type() == ttnn::StorageType::DEVICE && t->device() != nullptr && t->buffer() != nullptr,
            std::string(name) + " must be on a device");
        require(t->device() == dev, std::string(name) + " must be on the same device as h");
    }

    require(h.dtype() == DataType::BFLOAT16 && h.layout() == Layout::TILE, "h must be BFLOAT16 TILE");
    require(w.dtype() == DataType::UINT32 && w.layout() == Layout::ROW_MAJOR, "w_down must be UINT32 ROW_MAJOR");
    require(is_dram_interleaved(w), "w_down must be DRAM INTERLEAVED");
    require(idx.dtype() == DataType::UINT16 && idx.layout() == Layout::ROW_MAJOR, "idx must be UINT16 ROW_MAJOR");
    require(is_dram_interleaved(idx), "idx must be DRAM INTERLEAVED");
    require(out.dtype() == DataType::FLOAT32 && out.layout() == Layout::TILE, "out must be FLOAT32 TILE");

    const auto& hs = h.logical_shape();
    const auto& ws = w.logical_shape();
    const auto& is = idx.logical_shape();
    const auto& os = out.logical_shape();
    require(hs.rank() == 4, "h must have rank 4");
    require(ws.rank() == 4, "w_down must have rank 4");
    require(is.rank() == 4, "idx must have rank 4");
    require(os.rank() == 4, "out must have rank 4");
    require(h.padded_shape() == hs, "h padded_shape must match logical_shape");
    require(w.padded_shape() == ws, "w_down padded_shape must match logical_shape");
    require(idx.padded_shape() == is, "idx padded_shape must match logical_shape");
    require(out.padded_shape() == os, "out padded_shape must match logical_shape");

    const std::uint32_t g = hs[1];
    const std::uint32_t k = hs[3];
    const std::uint32_t n = os[3];
    require(hs[0] == 1U && hs[2] == detail::kBfp4ExpertDownTile, "h shape must be [1, G, 32, K]");
    require(is_supported_bfp4_expert_down_g(g), "h G must be one of {8, 16, 32, 64, 128}");
    require(k >= detail::kBfp4ExpertDownTile && (k % detail::kBfp4ExpertDownTile) == 0U, "h K must be multiple of 32");
    require(
        os[0] == 1U && os[1] == 1U && os[2] == detail::kBfp4ExpertDownTile && n >= detail::kBfp4ExpertDownTile &&
            (n % detail::kBfp4ExpertDownTile) == 0U,
        "out shape must be [1, 1, 32, N] with N positive multiple of 32");
    require(is[0] == 1U && is[1] == 1U && is[2] == 1U && is[3] == g, "idx shape must be [1, 1, 1, G] matching h");

    const std::uint32_t kt = k / detail::kBfp4ExpertDownTile;
    const std::uint32_t nt = n / detail::kBfp4ExpertDownTile;
    require(ws[0] == 1U && ws[1] >= 1U, "w_down must have shape [1, S, kt*nt, 144] with S >= 1");
    require(ws[3] == kBfp4ExpertDownPageWords, "w_down width must be 144 uint32 words (576 B)");
    require(std::uint64_t{ws[2]} == std::uint64_t{kt} * nt, "w_down page count P must equal (K/32)*(N/32)");

    const HShardInfo h_info = inspect_h_shard(h, g, kt);
    const OutLayoutInfo out_info = inspect_out_layout(out, nt);

    require(!buffers_overlap(out, h), "out must not alias h");
    require(!buffers_overlap(out, w), "out must not alias w_down");
    require(!buffers_overlap(out, idx), "out must not alias idx");

    if (live_rows_table.has_value()) {
        const Tensor& lt = *live_rows_table;
        require(
            lt.storage_type() == ttnn::StorageType::DEVICE && lt.device() == dev && lt.buffer() != nullptr,
            "live_rows_table must be on the same device as h");
        require(lt.dtype() == DataType::UINT32, "live_rows_table must be UINT32");
        require(lt.layout() == Layout::ROW_MAJOR, "live_rows_table must have ROW_MAJOR layout");
        require(lt.logical_volume() == 1U, "live_rows_table must have volume 1");
        require(is_interleaved(lt), "live_rows_table must be DRAM or L1 INTERLEAVED");
        require(!buffers_overlap(out, lt), "out must not alias live_rows_table");
    }

    const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
    const Bfp4ExpertDownPlan p = plan_bfp4_expert_down(g, k, n, dev_info, cfg, out_info.is_l1_sharded);
    const std::uint32_t idx_page_bytes = static_cast<std::uint32_t>(idx.buffer()->aligned_page_size());
    const auto cb_layout =
        detail::bfp4_expert_down_cb_layout(p.kb, p.g, idx_page_bytes, p.ring_w_slots, p.ring_h_slots);
    require(cb_layout.total() <= dev_info.l1_available_bytes, "circular buffers exceed available L1");

    return ValidatedBfp4ExpertDown{.plan = p, .h_info = h_info, .out_info = out_info, .dev_info = dev_info};
}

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

struct Bfp4ExpertDownDeviceOperation {
    struct operation_attributes_t {
        MathFidelity fidelity = MathFidelity::LoFi;
        std::uint32_t m_live = 1U;
    };
    struct tensor_args_t {
        const Tensor& h;
        const Tensor& w_down;
        const Tensor& idx;
        std::optional<Tensor> out;
        std::optional<Tensor> live_rows_table;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    static const Tensor& out_of(const tensor_args_t& args) {
        TT_FATAL(args.out.has_value(), "bfp4_expert_down: out tensor is missing");
        return *args.out;
    }

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            return make_bfp4_expert_down_descriptor(
                args.h,
                args.w_down,
                args.idx,
                out,
                Bfp4ExpertDownConfig{.fidelity = attrs.fidelity, .m_live = attrs.m_live},
                args.live_rows_table);
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args);
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const std::uint32_t w_page_bytes = args.w_down.buffer() != nullptr
                                               ? static_cast<std::uint32_t>(args.w_down.buffer()->aligned_page_size())
                                               : 0U;
        const std::uint32_t idx_page_bytes =
            args.idx.buffer() != nullptr ? static_cast<std::uint32_t>(args.idx.buffer()->aligned_page_size()) : 0U;
        const std::uint32_t live_page_bytes =
            (args.live_rows_table.has_value() && args.live_rows_table->buffer() != nullptr)
                ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size())
                : 0U;
        const std::optional<TensorSpec> live_spec = args.live_rows_table.has_value()
                                                        ? std::optional<TensorSpec>(args.live_rows_table->tensor_spec())
                                                        : std::nullopt;
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.fidelity,
            attrs.m_live,
            args.h.tensor_spec(),
            args.w_down.tensor_spec(),
            args.idx.tensor_spec(),
            out_of(args).tensor_spec(),
            args.live_rows_table.has_value(),
            live_spec,
            w_page_bytes,
            idx_page_bytes,
            live_page_bytes);
    }
};

struct Bfp4ExpertDownWithSharedDeviceOperation {
    struct operation_attributes_t {
        MathFidelity down_fidelity = MathFidelity::LoFi;
        std::uint32_t down_m_live = 1U;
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
            ProgramDescriptor down_desc = make_bfp4_expert_down_descriptor(
                args.h,
                args.w_routed_down,
                args.idx,
                routed_out,
                Bfp4ExpertDownConfig{
                    .fidelity = attrs.down_fidelity, .m_live = attrs.down_m_live == 0U ? 1U : attrs.down_m_live},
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
            static_cast<std::uint32_t>(attrs.down_fidelity),
            args.live_rows_table.has_value() ? 0U : attrs.down_m_live,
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

Bfp4ExpertDownPlan validate_bfp4_expert_down_args(
    const ttnn::Tensor& h,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& out,
    const Bfp4ExpertDownConfig& cfg,
    const std::optional<ttnn::Tensor>& live_rows_table) {
    return validate_bfp4_expert_down_impl(h, w_down, idx, out, cfg, live_rows_table).plan;
}

}  // namespace detail

tt::tt_metal::ProgramDescriptor make_bfp4_expert_down_descriptor(
    const ttnn::Tensor& h,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& out,
    const Bfp4ExpertDownConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table) {
    const ValidatedBfp4ExpertDown v = validate_bfp4_expert_down_impl(h, w_down, idx, out, cfg, live_rows_table);
    auto* dev = h.device();
    const DenseStreamDeviceInfo& dev_info = v.dev_info;
    const HShardInfo& h_info = v.h_info;
    const OutLayoutInfo& out_info = v.out_info;
    const Bfp4ExpertDownPlan& p = v.plan;

    const std::uint32_t idx_page_bytes = static_cast<std::uint32_t>(idx.buffer()->aligned_page_size());
    const bool has_live_rows = live_rows_table.has_value();
    const std::uint32_t live_page_bytes =
        has_live_rows ? static_cast<std::uint32_t>(live_rows_table->buffer()->aligned_page_size()) : 4U;

    const auto cb = detail::bfp4_expert_down_cb_layout(p.kb, p.g, idx_page_bytes, p.ring_w_slots, p.ring_h_slots);
    const CoreRangeSet& worker_crs = p.worker_grid;

    constexpr std::uint32_t cb_w = tt::CBIndex::c_0;
    constexpr std::uint32_t cb_h = tt::CBIndex::c_1;
    constexpr std::uint32_t cb_idx_r = tt::CBIndex::c_2;
    constexpr std::uint32_t cb_idx_w = tt::CBIndex::c_3;
    constexpr std::uint32_t cb_meta = tt::CBIndex::c_4;
    constexpr std::uint32_t cb_w1 = tt::CBIndex::c_5;
    constexpr std::uint32_t cb_out = tt::CBIndex::c_16;

    constexpr std::uint32_t sem_ready = 0;
    constexpr std::uint32_t sem_valid = 1;
    constexpr std::uint32_t sem_one = 2;

    ProgramDescriptor desc;
    auto add_cb = [&](std::uint32_t index, tt::DataFormat fmt, std::uint32_t total_size, std::uint32_t page) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = total_size,
            .core_ranges = worker_crs,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<std::uint8_t>(index),
                .data_format = fmt,
                .page_size = page,
                .tile = std::nullopt,
                .face_geometry = std::nullopt}}},
            .remote_format_descriptors = {},
        });
    };
    add_cb(cb_w, tt::DataFormat::Bfp4_b, cb.w, kBfp4ExpertDownPageBytes);
    add_cb(cb_w1, tt::DataFormat::Bfp4_b, cb.w1, kBfp4ExpertDownPageBytes);
    add_cb(cb_h, tt::DataFormat::Float16_b, cb.h, detail::kBfp4ExpertDownBf16TileBytes);
    add_cb(cb_idx_r, tt::DataFormat::UInt32, cb.idx_r, cb.idx_r);
    add_cb(cb_idx_w, tt::DataFormat::UInt32, cb.idx_w, cb.idx_w);
    add_cb(cb_meta, tt::DataFormat::UInt32, cb.meta, cb.meta);
    add_cb(cb_out, tt::DataFormat::Float32, cb.out, detail::kBfp4ExpertDownFp32TileBytes);

    desc.semaphores.push_back(SemaphoreDescriptor{.id = sem_ready, .core_ranges = worker_crs, .initial_value = 0});
    desc.semaphores.push_back(SemaphoreDescriptor{.id = sem_valid, .core_ranges = worker_crs, .initial_value = 0});
    desc.semaphores.push_back(SemaphoreDescriptor{.id = sem_one, .core_ranges = worker_crs, .initial_value = 1});

    const bool use_mcast = physical_rect_is_monotonic(*dev, p.rect_w, p.rect_h);
    const CoreCoord phys_min = dev->worker_core_from_logical_core(CoreCoord{0, 0});
    const CoreCoord phys_max = dev->worker_core_from_logical_core(CoreCoord{p.rect_w - 1U, p.rect_h - 1U});

    Buffer* h_buf = h.buffer();
    Buffer* w_buf = w_down.buffer();
    Buffer* idx_buf = idx.buffer();
    Buffer* out_buf = out.buffer();
    Buffer* live_buf = has_live_rows ? live_rows_table->buffer() : idx_buf;

    const std::uint32_t w_page_bytes = static_cast<std::uint32_t>(w_buf->aligned_page_size());
    const bool fast_dram_8b = (dev_info.banks == 8U) && (w_page_bytes == kBfp4ExpertDownPageBytes);
    // NCRISC (NOC_0): w_down reader.
    KernelDescriptor reader;
    reader.kernel_source = bfp4_expert_down_kernels::reader;
    reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
    reader.core_ranges = worker_crs;
    reader.compile_time_args = {
        cb_w,
        cb_idx_r,
        p.g,
        p.kt,
        p.nt,
        p.kb,
        p.nb,
        p.slot_pages,
        idx_page_bytes,
        p.rect_w,
        p.total_cores,
        fast_dram_8b ? 1U : 0U,
        w_page_bytes,
    };
    TensorAccessorArgs(*w_buf).append_to(reader.compile_time_args);
    TensorAccessorArgs(*idx_buf).append_to(reader.compile_time_args);
    reader.emplace_common_runtime_args({w_buf, idx_buf});
    reader.config = ReaderConfigDescriptor{};

    // BRISC (NOC_1): h multicast + out writer.
    // Writer runs on NOC_1: multicast start is (max_x, max_y), end is (min_x, min_y).
    const bool allow_half_live = has_live_rows ? (p.g > 32U) : (p.m_live > 4U && p.m_live <= 16U);
    const std::string half_live_prefix =
        allow_half_live ? "#define TTIOM_ALLOW_HALF_LIVE 1\n" : "#define TTIOM_ALLOW_HALF_LIVE 0\n";

    KernelDescriptor writer;
    writer.kernel_source = half_live_prefix + bfp4_expert_down_kernels::writer;
    writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
    writer.core_ranges = worker_crs;
    writer.compile_time_args = {
        cb_h,
        cb_out,
        cb_idx_w,
        cb_meta,
        p.g,
        p.kt,
        p.nt,
        p.kb,
        p.nb,
        idx_page_bytes,
        p.rect_w,
        p.total_cores,
        p.max_cols_per_core,
        p.m_live,
        has_live_rows ? 1U : 0U,
        live_page_bytes,
        use_mcast ? 1U : 0U,
        static_cast<std::uint32_t>(phys_min.x),
        static_cast<std::uint32_t>(phys_min.y),
        static_cast<std::uint32_t>(phys_max.x),
        static_cast<std::uint32_t>(phys_max.y),
        static_cast<std::uint32_t>(phys_min.x),
        static_cast<std::uint32_t>(phys_min.y),
        sem_ready,
        sem_valid,
        sem_one,
        out_info.is_l1_sharded ? 1U : 0U,
        out_info.is_l1_sharded ? out_info.shard_tiles : 1U,
        static_cast<std::uint32_t>(out_info.shard_cores.size()),
        p.ring_h_slots,
        h_info.is_l1 ? 1U : 0U,
        h_info.is_l1 ? h_info.grid_w : 1U,
        h_info.is_l1 ? h_info.grid_h : 1U,
        h_info.is_l1 ? h_info.shard_ht : 1U,
        h_info.is_l1 ? h_info.shard_wt : 1U,
        cb_w1,
        p.slot_pages,
        fast_dram_8b ? 1U : 0U,
        w_page_bytes,
    };
    TensorAccessorArgs(h_info.is_l1 ? *idx_buf : *h_buf).append_to(writer.compile_time_args);
    TensorAccessorArgs(*idx_buf).append_to(writer.compile_time_args);
    TensorAccessorArgs(out_info.is_l1_sharded ? *idx_buf : *out_buf).append_to(writer.compile_time_args);
    TensorAccessorArgs(*live_buf).append_to(writer.compile_time_args);
    TensorAccessorArgs(*w_buf).append_to(writer.compile_time_args);
    for (const CoreCoord& c : out_info.shard_cores) {
        writer.compile_time_args.push_back(pack_xy(dev->worker_core_from_logical_core(c)));
    }
    if (h_info.is_l1) {
        for (const std::uint32_t cx : h_info.col_x) {
            writer.compile_time_args.push_back(cx);
        }
        for (const std::uint32_t ry : h_info.row_y) {
            writer.compile_time_args.push_back(ry);
        }
    }
    writer.emplace_common_runtime_args({h_buf, idx_buf, out_buf, live_buf, w_buf});
    writer.config = WriterConfigDescriptor{};

    // TRISC: compute (zero runtime args).
    KernelDescriptor compute;
    compute.kernel_source = half_live_prefix + bfp4_expert_down_kernels::compute;
    compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
    compute.core_ranges = worker_crs;
    compute.compile_time_args = {
        cb_w,
        cb_h,
        cb_out,
        cb_meta,
        p.kb,
        p.nb,
        p.rect_w,
        p.total_cores,
        p.nt,
        p.max_cols_per_core,
        cb_w1,
        fast_dram_8b ? 1U : 0U,
    };
    ComputeConfigDescriptor cc{
        .math_fidelity = cfg.fidelity,
        .fp32_dest_acc_en = true,
        .unpack_to_dest_mode = {},
        .math_approx_mode = false,
    };
    cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    compute.config = cc;

    desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
    return desc;
}

void bfp4_expert_down(
    const ttnn::Tensor& h,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& out,
    const Bfp4ExpertDownConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table) {
    (void)detail::validate_bfp4_expert_down_args(h, w_down, idx, out, cfg, live_rows_table);
    Bfp4ExpertDownDeviceOperation::operation_attributes_t attrs{
        .fidelity = cfg.fidelity,
        .m_live = cfg.m_live,
    };
    Bfp4ExpertDownDeviceOperation::tensor_args_t args{
        .h = h,
        .w_down = w_down,
        .idx = idx,
        .out = out,
        .live_rows_table = std::move(live_rows_table),
    };
    ttnn::device_operation::launch<Bfp4ExpertDownDeviceOperation>(attrs, args);
}

void bfp4_expert_down_with_shared(
    const ttnn::Tensor& h,
    const ttnn::Tensor& w_routed_down,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& routed_out,
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_shared_gate,
    const ttnn::Tensor& w_shared_up,
    const ttnn::Tensor& w_shared_down,
    const ttnn::Tensor& shared_gate,
    const ttnn::Tensor& shared_out,
    const Bfp4ExpertDownConfig& down_cfg,
    const ExpertSharedConfig& shared_cfg,
    std::optional<ttnn::Tensor> live_rows_table,
    const ExpertSharedScales& shared_scales) {
    const Bfp4ExpertDownPlan down_plan =
        detail::validate_bfp4_expert_down_args(h, w_routed_down, idx, routed_out, down_cfg, live_rows_table);
    auto* dev = h.device();
    require(
        x.storage_type() == ttnn::StorageType::DEVICE && x.device() == dev && x.buffer() != nullptr,
        "bfp4_expert_down_with_shared: x must be on the same device as h");
    const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
    const std::vector<CoreCoord> disjoint_cores = select_disjoint_expert_shared_cores(dev_info, down_plan.worker_grid);
    const ExpertSharedPlan shared_plan = detail::validate_expert_shared_args(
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

    ttnn::device_operation::launch<Bfp4ExpertDownWithSharedDeviceOperation>(
        Bfp4ExpertDownWithSharedDeviceOperation::operation_attributes_t{
            .down_fidelity = down_plan.fidelity,
            .down_m_live = live_rows_table.has_value() ? 0U : down_plan.m_live,
            .shared_fidelity = shared_plan.fidelity,
            .shared_m_live = live_rows_table.has_value() ? 0U : shared_plan.m_live,
            .shared_weight_format = shared_plan.weight_format,
            .shared_allow_half_live = shared_cfg.allow_half_live},
        Bfp4ExpertDownWithSharedDeviceOperation::tensor_args_t{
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
