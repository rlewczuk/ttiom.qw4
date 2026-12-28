// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/bfp4_expert_gate_up.hpp"

#include <bit>
#include <cmath>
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

#include "ops/bfp4_expert_gate_up/bfp4_expert_gate_up_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::DataType;
using ttnn::Tensor;

constexpr std::uint32_t kBf16TileBytes = 2048U;
constexpr std::uint32_t kFp32TileBytes = 4096U;
constexpr std::uint32_t kAlignBytes = 64U;

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("bfp4_expert_gate_up: " + what);
    }
}

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

bool is_dram_or_l1_interleaved(const Tensor& t) {
    const BufferType bt = t.memory_config().buffer_type();
    return (bt == BufferType::DRAM || bt == BufferType::L1) &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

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

bool buffers_overlap(const Buffer* a, const Buffer* b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    if (a == b) {
        return true;
    }
    if (a->buffer_type() != b->buffer_type()) {
        return false;
    }
    const std::uint64_t a0 = a->address();
    const std::uint64_t a1 = a0 + a->aligned_size_per_bank();
    const std::uint64_t b0 = b->address();
    const std::uint64_t b1 = b0 + b->aligned_size_per_bank();
    return a0 < b1 && b0 < a1;
}

struct XShardInfo {
    bool is_l1 = false;
    std::uint32_t tiles_per_shard = 0;
    std::vector<CoreCoord> shard_cores;
};

XShardInfo inspect_x_shard(const Tensor& x, std::uint32_t kt) {
    XShardInfo info;
    if (is_dram_interleaved(x)) {
        return info;
    }
    require(
        is_l1_width_sharded(x) && x.memory_config().shard_spec().has_value(),
        "x must be DRAM INTERLEAVED or L1 WIDTH_SHARDED");
    const ShardSpec& spec = *x.memory_config().shard_spec();
    require(
        spec.shape[0] == kBfp4ExpertGateUpTile && spec.shape[1] > 0U && spec.shape[1] % kBfp4ExpertGateUpTile == 0U,
        "x L1 shard shape must be {32, multiple_of_32}");
    const std::uint32_t tiles_per_shard = spec.shape[1] / kBfp4ExpertGateUpTile;
    require(kt % tiles_per_shard == 0U, "x L1 shard width must evenly divide K");
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    const std::vector<CoreCoord> cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    require(cores.size() == (kt / tiles_per_shard), "x L1 shard core count must equal K / shard_width");
    info.is_l1 = true;
    info.tiles_per_shard = tiles_per_shard;
    info.shard_cores = cores;
    return info;
}

struct HOutShardInfo {
    bool is_l1 = false;
    std::uint32_t grid_w = 0;
    std::uint32_t grid_h = 0;
    std::uint32_t shard_ht = 0;
    std::uint32_t shard_wt = 0;
    std::vector<std::uint32_t> col_x;
    std::vector<std::uint32_t> row_y;
};

HOutShardInfo inspect_h_out_shard(const Tensor& h_out, std::uint32_t g, std::uint32_t nt) {
    HOutShardInfo info;
    if (is_dram_interleaved(h_out)) {
        return info;
    }
    require(
        is_l1_block_sharded(h_out) && h_out.memory_config().shard_spec().has_value(),
        "h_out must be DRAM INTERLEAVED or L1 BLOCK_SHARDED");
    const ShardSpec& spec = *h_out.memory_config().shard_spec();
    require(spec.orientation == ShardOrientation::ROW_MAJOR, "h_out L1 shard orientation must be ROW_MAJOR");
    require(spec.grid.ranges().size() == 1U, "h_out L1 shard grid must be a single rectangle");
    const CoreRange& rect = spec.grid.ranges().front();
    const std::uint32_t grid_w = static_cast<std::uint32_t>(rect.end_coord.x - rect.start_coord.x + 1U);
    const std::uint32_t grid_h = static_cast<std::uint32_t>(rect.end_coord.y - rect.start_coord.y + 1U);
    require(
        spec.shape[0] >= kBfp4ExpertGateUpTile && (spec.shape[0] % kBfp4ExpertGateUpTile) == 0U &&
            spec.shape[1] >= kBfp4ExpertGateUpTile && (spec.shape[1] % kBfp4ExpertGateUpTile) == 0U,
        "h_out L1 shard shape must be positive multiples of 32");
    const std::uint32_t shard_ht = spec.shape[0] / kBfp4ExpertGateUpTile;
    const std::uint32_t shard_wt = spec.shape[1] / kBfp4ExpertGateUpTile;
    require(grid_h * shard_ht == g, "h_out L1 shard height * grid_h must equal G");
    require(grid_w * shard_wt == nt, "h_out L1 shard width * grid_w must equal N / 32");

    auto* dev = h_out.device();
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
                    static_cast<std::uint32_t>(p.x) == info.col_x[sx],
                    "h_out L1 shard grid physical X must be separable");
            }
            if (sx == 0U) {
                info.row_y[sy] = static_cast<std::uint32_t>(p.y);
            } else {
                require(
                    static_cast<std::uint32_t>(p.y) == info.row_y[sy],
                    "h_out L1 shard grid physical Y must be separable");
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

struct McastInfo {
    bool use_mcast = false;
    std::uint32_t sender_xy = 0;
    std::uint32_t start_xy = 0;
    std::uint32_t end_xy = 0;
};

McastInfo inspect_mcast_rect(ttnn::MeshDevice* dev, std::uint32_t rect_w, std::uint32_t rect_h) {
    McastInfo info;
    const CoreCoord sender = dev->worker_core_from_logical_core(CoreCoord{0, 0});
    info.sender_xy = pack_xy(sender);
    if (rect_w * rect_h <= 1U) {
        return info;
    }

    // Verify physical bounding-box monotonicity on [0, rect_w) x [0, rect_h) and that no worker core
    // outside the rectangle falls inside [min_x, max_x] x [min_y, max_y].
    std::vector<std::uint32_t> col_x(rect_w);
    std::vector<std::uint32_t> row_y(rect_h);
    bool monotonic = true;
    for (std::uint32_t y = 0U; y < rect_h && monotonic; ++y) {
        for (std::uint32_t x = 0U; x < rect_w; ++x) {
            const CoreCoord p = dev->worker_core_from_logical_core(CoreCoord{x, y});
            if (y == 0U) {
                col_x[x] = static_cast<std::uint32_t>(p.x);
                if (x > 0U && col_x[x] <= col_x[x - 1U]) {
                    monotonic = false;
                    break;
                }
            } else if (static_cast<std::uint32_t>(p.x) != col_x[x]) {
                monotonic = false;
                break;
            }
            if (x == 0U) {
                row_y[y] = static_cast<std::uint32_t>(p.y);
                if (y > 0U && row_y[y] <= row_y[y - 1U]) {
                    monotonic = false;
                    break;
                }
            } else if (static_cast<std::uint32_t>(p.y) != row_y[y]) {
                monotonic = false;
                break;
            }
        }
    }
    if (!monotonic) {
        return info;
    }

    const std::uint32_t min_x = col_x.front();
    const std::uint32_t max_x = col_x.back();
    const std::uint32_t min_y = row_y.front();
    const std::uint32_t max_y = row_y.back();
    const CoreCoord grid = dev->compute_with_storage_grid_size();
    for (std::uint32_t y = 0U; y < grid.y; ++y) {
        for (std::uint32_t x = 0U; x < grid.x; ++x) {
            if (x < rect_w && y < rect_h) {
                continue;
            }
            const CoreCoord p = dev->worker_core_from_logical_core(CoreCoord{x, y});
            if (p.x >= min_x && p.x <= max_x && p.y >= min_y && p.y <= max_y) {
                return info;
            }
        }
    }

    // Writer runs on NOC_1: multicast start is (max_x, max_y), end is (min_x, min_y).
    info.use_mcast = true;
    info.start_xy = pack_xy(CoreCoord{max_x, max_y});
    info.end_xy = pack_xy(CoreCoord{min_x, min_y});
    return info;
}

struct Bfp4ExpertGateUpDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t swiglu_limit_bits = 0U;
        MathFidelity fidelity = MathFidelity::LoFi;
        std::uint32_t m_live = 1U;  // normalized to 0 when live_rows_table is present
    };
    struct tensor_args_t {
        const Tensor& x;
        const Tensor& w_gate;
        const Tensor& w_up;
        const Tensor& idx;
        const Tensor& group_weights;
        const Tensor& h_out;
        std::optional<Tensor> live_rows_table;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*out*/) {
            return make_bfp4_expert_gate_up_descriptor(
                args.x,
                args.w_gate,
                args.w_up,
                args.idx,
                args.group_weights,
                args.h_out,
                Bfp4ExpertGateUpConfig{
                    .swiglu_limit = std::bit_cast<float>(attrs.swiglu_limit_bits),
                    .fidelity = attrs.fidelity,
                    .m_live = args.live_rows_table.has_value() ? 1U : attrs.m_live,
                },
                args.live_rows_table,
                /*wait_router_sem=*/false);
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static void validate_args(const Bfp4ExpertGateUpConfig& cfg, const tensor_args_t& args) {
        auto* dev = args.x.device();
        for (const auto& [name, t] :
             {std::pair{"x", &args.x},
              {"w_gate", &args.w_gate},
              {"w_up", &args.w_up},
              {"idx", &args.idx},
              {"group_weights", &args.group_weights},
              {"h_out", &args.h_out}}) {
            require(
                t->storage_type() == ttnn::StorageType::DEVICE && t->device() != nullptr,
                std::string(name) + " must be on a device");
            require(t->device() == dev, std::string(name) + " must be on the same device as x");
        }

        require(is_dram_interleaved(args.w_gate), "w_gate must be DRAM INTERLEAVED");
        require(is_dram_interleaved(args.w_up), "w_up must be DRAM INTERLEAVED");
        require(is_dram_interleaved(args.idx), "idx must be DRAM INTERLEAVED");
        require(is_dram_interleaved(args.group_weights), "group_weights must be DRAM INTERLEAVED");

        require(args.x.dtype() == DataType::BFLOAT16 && args.x.layout() == Layout::TILE, "x must be BFLOAT16 TILE");
        require(
            args.w_gate.dtype() == DataType::UINT32 && args.w_gate.layout() == Layout::ROW_MAJOR,
            "w_gate must be UINT32 ROW_MAJOR");
        require(
            args.w_up.dtype() == DataType::UINT32 && args.w_up.layout() == Layout::ROW_MAJOR,
            "w_up must be UINT32 ROW_MAJOR");
        require(
            args.idx.dtype() == DataType::UINT16 && args.idx.layout() == Layout::ROW_MAJOR,
            "idx must be UINT16 ROW_MAJOR");
        require(
            args.group_weights.dtype() == DataType::FLOAT32 && args.group_weights.layout() == Layout::TILE,
            "group_weights must be FLOAT32 TILE");
        require(
            args.h_out.dtype() == DataType::BFLOAT16 && args.h_out.layout() == Layout::TILE,
            "h_out must be BFLOAT16 TILE");

        const auto& xs = args.x.logical_shape();
        const auto& wgs = args.w_gate.logical_shape();
        const auto& wus = args.w_up.logical_shape();
        const auto& is = args.idx.logical_shape();
        const auto& ws = args.group_weights.logical_shape();
        const auto& hs = args.h_out.logical_shape();

        require(
            xs.rank() == 4 && xs[0] == 1U && xs[1] == 1U && xs[2] == kBfp4ExpertGateUpTile,
            "x must have shape [1, 1, 32, K]");
        require(wgs.rank() == 4 && wgs[0] == 1U, "w_gate must have rank 4 with dim 0 == 1");
        require(wus.rank() == 4 && wus[0] == 1U, "w_up must have rank 4 with dim 0 == 1");
        require(is.rank() == 4 && is[0] == 1U && is[1] == 1U && is[2] == 1U, "idx must have shape [1, 1, 1, G]");
        require(
            ws.rank() == 4 && ws[0] == 1U && ws[2] == kBfp4ExpertGateUpTile && ws[3] == 1U,
            "group_weights must have shape [1, G, 32, 1]");
        require(hs.rank() == 4 && hs[0] == 1U && hs[2] == kBfp4ExpertGateUpTile, "h_out must have shape [1, G, 32, N]");

        const std::uint32_t k = xs[3];
        const std::uint32_t n = hs[3];
        const std::uint32_t g = is[3];
        const std::uint32_t s = wgs[1];
        require(k > 0U && k % kBfp4ExpertGateUpTile == 0U, "x K must be a positive multiple of 32");
        require(n > 0U && n % kBfp4ExpertGateUpTile == 0U, "h_out N must be a positive multiple of 32");
        require(s >= 1U, "w_gate slots S must be >= 1");
        require(wus[1] == s, "w_up slots S must match w_gate");
        require(wgs[3] == kBfp4ExpertGateUpPageWords, "w_gate width must be 144 uint32 words (576 B)");
        require(wus[3] == kBfp4ExpertGateUpPageWords, "w_up width must be 144 uint32 words (576 B)");
        const std::uint64_t expected_p =
            std::uint64_t{k / kBfp4ExpertGateUpTile} * std::uint64_t{n / kBfp4ExpertGateUpTile};
        require(std::uint64_t{wgs[2]} == expected_p, "w_gate page count P must equal (K/32)*(N/32)");
        require(std::uint64_t{wus[2]} == expected_p, "w_up page count P must equal (K/32)*(N/32)");
        require(ws[1] == g, "group_weights G must match idx");
        require(hs[1] == g, "h_out G must match idx");

        const XShardInfo x_info = inspect_x_shard(args.x, k / kBfp4ExpertGateUpTile);
        (void)inspect_h_out_shard(args.h_out, g, n / kBfp4ExpertGateUpTile);

        const Buffer* h_buf = args.h_out.buffer();
        require(!buffers_overlap(h_buf, args.x.buffer()), "h_out must not alias x");
        require(!buffers_overlap(h_buf, args.w_gate.buffer()), "h_out must not alias w_gate");
        require(!buffers_overlap(h_buf, args.w_up.buffer()), "h_out must not alias w_up");
        require(!buffers_overlap(h_buf, args.idx.buffer()), "h_out must not alias idx");
        require(!buffers_overlap(h_buf, args.group_weights.buffer()), "h_out must not alias group_weights");

        if (args.live_rows_table.has_value()) {
            const Tensor& lr = *args.live_rows_table;
            require(
                lr.storage_type() == ttnn::StorageType::DEVICE && lr.device() == dev,
                "live_rows_table must be on the same device as x");
            require(lr.dtype() == DataType::UINT32, "live_rows_table must be UINT32");
            require(lr.layout() == Layout::ROW_MAJOR, "live_rows_table must have ROW_MAJOR layout");
            require(lr.logical_shape().volume() == 1U, "live_rows_table must have volume 1");
            require(is_dram_or_l1_interleaved(lr), "live_rows_table must be DRAM or L1 INTERLEAVED");
            require(!buffers_overlap(h_buf, lr.buffer()), "h_out must not alias live_rows_table");
        }

        const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
        const Bfp4ExpertGateUpPlan plan = plan_bfp4_expert_gate_up(g, k, n, dev_info, cfg, x_info.is_l1);
        require(
            args.idx.buffer()->aligned_page_size() <= plan.idx_page_bytes,
            "idx aligned page size exceeds planned scratch");
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const std::uint32_t live_page_bytes =
            (args.live_rows_table.has_value() && args.live_rows_table->device() != nullptr)
                ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size())
                : 0U;
        const std::optional<MemoryConfig> live_mc =
            args.live_rows_table.has_value() ? std::optional<MemoryConfig>(args.live_rows_table->memory_config())
                                             : std::nullopt;
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.swiglu_limit_bits,
            attrs.fidelity,
            attrs.m_live,
            args.x.tensor_spec(),
            args.w_gate.tensor_spec(),
            args.w_up.tensor_spec(),
            args.idx.tensor_spec(),
            args.group_weights.tensor_spec(),
            args.h_out.tensor_spec(),
            args.live_rows_table.has_value(),
            live_mc,
            live_page_bytes);
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.h_out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.h_out;
    }
};

}  // namespace

tt::tt_metal::ProgramDescriptor make_bfp4_expert_gate_up_descriptor(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_gate,
    const ttnn::Tensor& w_up,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& group_weights,
    const ttnn::Tensor& h_out,
    const Bfp4ExpertGateUpConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table,
    bool wait_router_sem,
    std::uint32_t router_r0_xy) {
    Bfp4ExpertGateUpDeviceOperation::tensor_args_t args{
        .x = x,
        .w_gate = w_gate,
        .w_up = w_up,
        .idx = idx,
        .group_weights = group_weights,
        .h_out = h_out,
        .live_rows_table = live_rows_table,
    };
    Bfp4ExpertGateUpDeviceOperation::validate_args(cfg, args);

    auto* dev = x.device();
    const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
    const std::uint32_t g = idx.logical_shape()[3];
    const std::uint32_t k = x.logical_shape()[3];
    const std::uint32_t n = h_out.logical_shape()[3];
    const std::uint32_t kt = k / kBfp4ExpertGateUpTile;
    const std::uint32_t nt = n / kBfp4ExpertGateUpTile;
    const XShardInfo x_info = inspect_x_shard(x, kt);
    const HOutShardInfo h_info = inspect_h_out_shard(h_out, g, nt);
    const bool has_live = live_rows_table.has_value();
    const bool live_is_dram = has_live && live_rows_table->memory_config().buffer_type() == BufferType::DRAM;
    const std::uint32_t live_page_bytes =
        has_live ? static_cast<std::uint32_t>(live_rows_table->buffer()->aligned_page_size()) : 4U;

    const Bfp4ExpertGateUpConfig eff_cfg{
        .swiglu_limit = cfg.swiglu_limit,
        .fidelity = cfg.fidelity,
        .m_live = has_live ? 1U : cfg.m_live,
    };
    const Bfp4ExpertGateUpPlan plan = plan_bfp4_expert_gate_up(g, k, n, dev_info, eff_cfg, x_info.is_l1);
    const CoreRangeSet& worker_crs = plan.worker_grid;
    const McastInfo mcast = inspect_mcast_rect(dev, plan.rect_w, plan.rect_h);
    const std::uint32_t slot_pages = plan.kt * plan.nt;
    const std::uint32_t swiglu_limit_bits =
        (cfg.swiglu_limit == 0.0f) ? 0U : std::bit_cast<std::uint32_t>(cfg.swiglu_limit);

    constexpr std::uint32_t cb_x = tt::CBIndex::c_0;
    constexpr std::uint32_t cb_w_gate = tt::CBIndex::c_1;
    constexpr std::uint32_t cb_w_up = tt::CBIndex::c_2;
    constexpr std::uint32_t cb_wgt_tile = tt::CBIndex::c_3;
    constexpr std::uint32_t cb_meta = tt::CBIndex::c_4;
    constexpr std::uint32_t cb_idx_r = tt::CBIndex::c_5;
    constexpr std::uint32_t cb_idx_w = tt::CBIndex::c_6;
    constexpr std::uint32_t cb_wgt_raw = tt::CBIndex::c_7;
    constexpr std::uint32_t cb_zero = tt::CBIndex::c_8;
    constexpr std::uint32_t cb_out = tt::CBIndex::c_16;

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

    const std::uint32_t idx_page_bytes = static_cast<std::uint32_t>(idx.buffer()->aligned_page_size());
    const std::uint32_t w_slot_bytes = plan.kb * kBfp4ExpertGateUpPageBytes;
    add_cb(cb_x, tt::DataFormat::Float16_b, plan.kt * kBf16TileBytes, kBf16TileBytes);
    add_cb(cb_w_gate, tt::DataFormat::Bfp4_b, plan.ring_w_slots * w_slot_bytes, kBfp4ExpertGateUpPageBytes);
    add_cb(cb_w_up, tt::DataFormat::Bfp4_b, plan.ring_w_slots * w_slot_bytes, kBfp4ExpertGateUpPageBytes);
    add_cb(cb_wgt_tile, tt::DataFormat::Float32, plan.cb_wgt_tile_slots * kFp32TileBytes, kFp32TileBytes);
    add_cb(cb_meta, tt::DataFormat::UInt32, kAlignBytes, kAlignBytes);
    add_cb(cb_idx_r, tt::DataFormat::UInt32, 2U * idx_page_bytes, 2U * idx_page_bytes);
    add_cb(cb_idx_w, tt::DataFormat::UInt32, (3U * idx_page_bytes) + kAlignBytes, (3U * idx_page_bytes) + kAlignBytes);
    add_cb(cb_wgt_raw, tt::DataFormat::Float32, plan.wgt_raw_bytes, plan.wgt_raw_bytes);
    add_cb(cb_zero, tt::DataFormat::Float16_b, kBf16TileBytes, kBf16TileBytes);
    add_cb(cb_out, tt::DataFormat::Float16_b, plan.cb_out_tiles * kBf16TileBytes, kBf16TileBytes);

    constexpr std::uint32_t sem_ready = 0U;
    constexpr std::uint32_t sem_valid = 1U;
    constexpr std::uint32_t sem_one = 2U;
    constexpr std::uint32_t sem_router_w = kBfp4ExpertGateUpRouterSem;
    constexpr std::uint32_t sem_router_r = kBfp4ExpertGateUpRouterSem + 1U;
    desc.semaphores.push_back(SemaphoreDescriptor{.id = sem_ready, .core_ranges = worker_crs, .initial_value = 0U});
    desc.semaphores.push_back(SemaphoreDescriptor{.id = sem_valid, .core_ranges = worker_crs, .initial_value = 0U});
    desc.semaphores.push_back(SemaphoreDescriptor{.id = sem_one, .core_ranges = worker_crs, .initial_value = 1U});
    if (wait_router_sem) {
        desc.semaphores.push_back(
            SemaphoreDescriptor{.id = sem_router_w, .core_ranges = worker_crs, .initial_value = 0U});
        desc.semaphores.push_back(
            SemaphoreDescriptor{.id = sem_router_r, .core_ranges = worker_crs, .initial_value = 0U});
    }

    Buffer* x_buf = x.buffer();
    Buffer* w_gate_buf = w_gate.buffer();
    Buffer* w_up_buf = w_up.buffer();
    Buffer* idx_buf = idx.buffer();
    Buffer* wgt_buf = group_weights.buffer();
    Buffer* h_out_buf = h_out.buffer();
    Buffer* live_buf = has_live ? live_rows_table->buffer() : idx_buf;

    const std::uint32_t w_gate_page_bytes = static_cast<std::uint32_t>(w_gate_buf->aligned_page_size());
    const std::uint32_t w_up_page_bytes = static_cast<std::uint32_t>(w_up_buf->aligned_page_size());
    const bool fast_dram_8b = (dev_info.banks == 8U) && (w_gate_page_bytes == kBfp4ExpertGateUpPageBytes) &&
                              (w_up_page_bytes == kBfp4ExpertGateUpPageBytes);

    // NCRISC (NOC_0): w_gate reader.
    KernelDescriptor reader;
    reader.kernel_source = bfp4_expert_gate_up_kernels::reader;
    reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
    reader.core_ranges = worker_crs;
    reader.compile_time_args = {
        cb_w_gate,
        cb_idx_r,
        plan.g,
        plan.kt,
        plan.nt,
        plan.kb,
        plan.nb,
        plan.banks,
        plan.rect_w,
        plan.total_cores,
        idx_page_bytes,
        slot_pages,
        fast_dram_8b ? 1U : 0U,
        wait_router_sem ? 1U : 0U,
        sem_router_r,
    };
    TensorAccessorArgs(*w_gate_buf).append_to(reader.compile_time_args);
    TensorAccessorArgs(*idx_buf).append_to(reader.compile_time_args);
    reader.emplace_common_runtime_args({w_gate_buf, idx_buf});
    reader.config = ReaderConfigDescriptor{};

    const bool allow_half_live = has_live ? (plan.g > 32U) : (cfg.m_live > 4U && cfg.m_live <= 16U);
    const std::string half_live_prefix =
        allow_half_live ? "#define TTIOM_ALLOW_HALF_LIVE 1\n" : "#define TTIOM_ALLOW_HALF_LIVE 0\n";

    // BRISC (NOC_1): x + group_weights multicast, pad zeroing, w_up reader, h_out writer.
    KernelDescriptor writer;
    writer.kernel_source = half_live_prefix + bfp4_expert_gate_up_kernels::writer;
    writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
    writer.core_ranges = worker_crs;
    writer.compile_time_args = {
        cb_x,
        cb_w_up,
        cb_wgt_tile,
        cb_meta,
        cb_idx_w,
        cb_wgt_raw,
        cb_zero,
        cb_out,
        plan.g,
        plan.kt,
        plan.nt,
        plan.kb,
        plan.nb,
        plan.banks,
        plan.rect_w,
        plan.total_cores,
        idx_page_bytes,
        slot_pages,
        plan.cb_out_tiles,
        eff_cfg.m_live,
        has_live ? 1U : 0U,
        live_is_dram ? 1U : 0U,
        live_page_bytes,
        x_info.is_l1 ? 1U : 0U,
        x_info.is_l1 ? x_info.tiles_per_shard : 1U,
        mcast.use_mcast ? 1U : 0U,
        mcast.sender_xy,
        mcast.start_xy,
        mcast.end_xy,
        sem_ready,
        sem_valid,
        sem_one,
        h_info.is_l1 ? 1U : 0U,
        h_info.is_l1 ? h_info.grid_w : 1U,
        h_info.is_l1 ? h_info.grid_h : 1U,
        h_info.is_l1 ? h_info.shard_ht : 1U,
        h_info.is_l1 ? h_info.shard_wt : 1U,
        fast_dram_8b ? 1U : 0U,
        wait_router_sem ? 1U : 0U,
        sem_router_w,
        sem_router_r,
        cb_idx_r,
        router_r0_xy,
    };
    TensorAccessorArgs(x_info.is_l1 ? *idx_buf : *x_buf).append_to(writer.compile_time_args);
    TensorAccessorArgs(*w_up_buf).append_to(writer.compile_time_args);
    TensorAccessorArgs(*idx_buf).append_to(writer.compile_time_args);
    TensorAccessorArgs(*wgt_buf).append_to(writer.compile_time_args);
    TensorAccessorArgs(h_info.is_l1 ? *idx_buf : *h_out_buf).append_to(writer.compile_time_args);
    TensorAccessorArgs(*live_buf).append_to(writer.compile_time_args);
    if (x_info.is_l1) {
        for (const CoreCoord& c : x_info.shard_cores) {
            writer.compile_time_args.push_back(pack_xy(dev->worker_core_from_logical_core(c)));
        }
    }
    if (h_info.is_l1) {
        for (const std::uint32_t cx : h_info.col_x) {
            writer.compile_time_args.push_back(cx);
        }
        for (const std::uint32_t ry : h_info.row_y) {
            writer.compile_time_args.push_back(ry);
        }
    }
    writer.emplace_common_runtime_args({x_buf, w_up_buf, idx_buf, wgt_buf, h_out_buf, live_buf});
    writer.config = WriterConfigDescriptor{};

    // TRISC: paired Bfp4_b matmul + local FP32 SwiGLU * w -> BF16 pack.
    KernelDescriptor compute;
    compute.kernel_source = half_live_prefix + bfp4_expert_gate_up_kernels::compute;
    compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
    compute.core_ranges = worker_crs;
    compute.compile_time_args = {
        cb_x,
        cb_w_gate,
        cb_w_up,
        cb_wgt_tile,
        cb_meta,
        cb_out,
        plan.kt,
        plan.kb,
        plan.nb,
        swiglu_limit_bits,
        fast_dram_8b ? 1U : 0U,
    };
    ComputeConfigDescriptor cc{
        .math_fidelity = cfg.fidelity,
        .fp32_dest_acc_en = true,
        .unpack_to_dest_mode = {},
        .math_approx_mode = false,
    };
    cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    cc.unpack_to_dest_mode[cb_wgt_tile] = UnpackToDestMode::UnpackToDestFp32;
    compute.config = cc;

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

void override_bfp4_expert_gate_up_runtime_args(
    tt::tt_metal::Program& program,
    tt::tt_metal::KernelHandle reader_kernel_idx,
    tt::tt_metal::KernelHandle writer_kernel_idx,
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_gate,
    const ttnn::Tensor& w_up,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& group_weights,
    const ttnn::Tensor& h_out,
    const std::optional<ttnn::Tensor>& live_rows_table) {
    auto& rd_c = GetCommonRuntimeArgs(program, reader_kernel_idx);
    rd_c[0] = w_gate.buffer()->address();
    rd_c[1] = idx.buffer()->address();

    auto& wr_c = GetCommonRuntimeArgs(program, writer_kernel_idx);
    wr_c[0] = x.buffer()->address();
    wr_c[1] = w_up.buffer()->address();
    wr_c[2] = idx.buffer()->address();
    wr_c[3] = group_weights.buffer()->address();
    wr_c[4] = h_out.buffer()->address();
    wr_c[5] = live_rows_table.has_value() ? live_rows_table->buffer()->address() : idx.buffer()->address();
}

void bfp4_expert_gate_up(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_gate,
    const ttnn::Tensor& w_up,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& group_weights,
    const ttnn::Tensor& h_out,
    const Bfp4ExpertGateUpConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table) {
    const bool has_live = live_rows_table.has_value();
    Bfp4ExpertGateUpDeviceOperation::tensor_args_t args{
        .x = x,
        .w_gate = w_gate,
        .w_up = w_up,
        .idx = idx,
        .group_weights = group_weights,
        .h_out = h_out,
        .live_rows_table = std::move(live_rows_table),
    };
    Bfp4ExpertGateUpDeviceOperation::validate_args(cfg, args);
    const Bfp4ExpertGateUpDeviceOperation::operation_attributes_t attrs{
        .swiglu_limit_bits = (cfg.swiglu_limit == 0.0f) ? 0U : std::bit_cast<std::uint32_t>(cfg.swiglu_limit),
        .fidelity = cfg.fidelity,
        .m_live = has_live ? 0U : cfg.m_live,
    };
    ttnn::device_operation::launch<Bfp4ExpertGateUpDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
