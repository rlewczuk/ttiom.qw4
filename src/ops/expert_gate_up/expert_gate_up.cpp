// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/expert_gate_up.hpp"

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

#include "ops/expert_gate_up/expert_gate_up_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::DataType;
using ttnn::Tensor;

constexpr std::uint32_t kCodeTileBytes = 512U;
constexpr std::uint32_t kBf16TileBytes = 2048U;
constexpr std::uint32_t kFp32TileBytes = 4096U;
constexpr std::uint32_t kAlignBytes = 64U;

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("expert_gate_up: " + what);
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
        spec.shape[0] == kExpertGateUpTile && spec.shape[1] > 0U && spec.shape[1] % kExpertGateUpTile == 0U,
        "x L1 shard shape must be {32, multiple_of_32}");
    const std::uint32_t tiles_per_shard = spec.shape[1] / kExpertGateUpTile;
    require(kt % tiles_per_shard == 0U, "x L1 shard width must evenly divide K");
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    const std::vector<CoreCoord> cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    require(cores.size() == (kt / tiles_per_shard), "x L1 shard core count must equal K / shard_width");
    info.is_l1 = true;
    info.tiles_per_shard = tiles_per_shard;
    info.shard_cores = cores;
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

struct ExpertGateUpDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t swiglu_limit_bits = 0U;
        std::uint32_t m_live = 32U;  // normalized to 0 when live_rows_table is present
    };
    struct tensor_args_t {
        const Tensor& x;
        const Tensor& w_gate;
        const Tensor& w_up;
        const Tensor& idx;
        const Tensor& group_weights;
        const Tensor& out_h;
        std::optional<Tensor> live_rows_table;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& /*out*/) {
            auto* dev = args.x.device();
            const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
            const std::uint32_t g = args.idx.logical_shape()[3];
            const std::uint32_t k = args.x.logical_shape()[3];
            const std::uint32_t n = args.out_h.logical_shape()[3];
            const std::uint32_t kt = k / kExpertGateUpTile;
            const XShardInfo x_info = inspect_x_shard(args.x, kt);
            const bool has_live = args.live_rows_table.has_value();
            const bool live_is_dram =
                has_live && args.live_rows_table->memory_config().buffer_type() == BufferType::DRAM;
            const std::uint32_t live_page_bytes =
                has_live ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size()) : 4U;

            const ExpertGateUpConfig cfg{
                .swiglu_limit = std::bit_cast<float>(attrs.swiglu_limit_bits),
                .m_live = has_live ? 32U : attrs.m_live,
            };
            const ExpertGateUpPlan plan = plan_expert_gate_up(g, k, n, dev_info, cfg, x_info.is_l1);
            const CoreRangeSet& worker_crs = plan.worker_grid;
            const McastInfo mcast = inspect_mcast_rect(dev, plan.rect_w, plan.rect_h);
            const std::uint32_t slot_pages = plan.kp * plan.nt;

            constexpr std::uint32_t cb_w_gate = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_w_up = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_s_gate = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_s_up = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_a = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_wgt_tile = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_meta = tt::CBIndex::c_6;
            constexpr std::uint32_t cb_x = tt::CBIndex::c_7;
            constexpr std::uint32_t cb_idx_r = tt::CBIndex::c_8;
            constexpr std::uint32_t cb_idx_w = tt::CBIndex::c_9;
            constexpr std::uint32_t cb_wgt_raw = tt::CBIndex::c_10;
            constexpr std::uint32_t cb_zero = tt::CBIndex::c_11;
            constexpr std::uint32_t cb_stg_gate = tt::CBIndex::c_12;
            constexpr std::uint32_t cb_stg_up = tt::CBIndex::c_13;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;
            constexpr std::uint32_t cb_dec = tt::CBIndex::c_24;
            constexpr std::uint32_t cb_gate_fp32 = tt::CBIndex::c_25;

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

            const std::uint32_t idx_page_bytes = static_cast<std::uint32_t>(args.idx.buffer()->aligned_page_size());
            add_cb(
                cb_w_gate, tt::DataFormat::Bfp4_b, plan.ring_w_slots * (2U * plan.pb) * kCodeTileBytes, kCodeTileBytes);
            add_cb(
                cb_w_up, tt::DataFormat::Bfp4_b, plan.ring_w_slots * (2U * plan.pb) * kCodeTileBytes, kCodeTileBytes);
            add_cb(cb_s_gate, tt::DataFormat::Float16_b, 2U * plan.nso * kBf16TileBytes, kBf16TileBytes);
            add_cb(cb_s_up, tt::DataFormat::Float16_b, 2U * plan.nso * kBf16TileBytes, kBf16TileBytes);
            add_cb(cb_a, tt::DataFormat::Float16_b, plan.a_slots * plan.kt * kBf16TileBytes, kBf16TileBytes);
            add_cb(cb_wgt_tile, tt::DataFormat::Float32, plan.cb_wgt_tile_slots * kFp32TileBytes, kFp32TileBytes);
            add_cb(cb_meta, tt::DataFormat::UInt32, kAlignBytes, kAlignBytes);
            add_cb(cb_x, tt::DataFormat::Float16_b, plan.kt * kBf16TileBytes, kBf16TileBytes);
            add_cb(cb_idx_r, tt::DataFormat::UInt32, 2U * idx_page_bytes, 2U * idx_page_bytes);
            add_cb(
                cb_idx_w,
                tt::DataFormat::UInt32,
                (3U * idx_page_bytes) + kAlignBytes,
                (3U * idx_page_bytes) + kAlignBytes);
            add_cb(cb_wgt_raw, tt::DataFormat::Float32, plan.wgt_raw_bytes, plan.wgt_raw_bytes);
            add_cb(cb_zero, tt::DataFormat::Float16_b, kBf16TileBytes, kBf16TileBytes);
            add_cb(cb_stg_gate, tt::DataFormat::UInt32, 2U * plan.stg_block_bytes, plan.stg_block_bytes);
            add_cb(cb_stg_up, tt::DataFormat::UInt32, 2U * plan.stg_block_bytes, plan.stg_block_bytes);
            add_cb(cb_out, tt::DataFormat::Float16_b, plan.cb_out_tiles * kBf16TileBytes, kBf16TileBytes);
            add_cb(cb_dec, tt::DataFormat::Float16_b, plan.kt * kBf16TileBytes, kBf16TileBytes);
            add_cb(cb_gate_fp32, tt::DataFormat::Float32, kFp32TileBytes, kFp32TileBytes);

            constexpr std::uint32_t sem_ready = 0U;
            constexpr std::uint32_t sem_valid = 1U;
            constexpr std::uint32_t sem_one = 2U;
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_ready, .core_ranges = worker_crs, .initial_value = 0U});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_valid, .core_ranges = worker_crs, .initial_value = 0U});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_one, .core_ranges = worker_crs, .initial_value = 1U});

            Buffer* x_buf = args.x.buffer();
            Buffer* w_gate_buf = args.w_gate.buffer();
            Buffer* w_up_buf = args.w_up.buffer();
            Buffer* idx_buf = args.idx.buffer();
            Buffer* wgt_buf = args.group_weights.buffer();
            Buffer* out_h_buf = args.out_h.buffer();
            Buffer* live_buf = has_live ? args.live_rows_table->buffer() : idx_buf;

            // NCRISC (NOC_0): w_gate Coded Form reader + BF16 S^T unpacker.
            KernelDescriptor reader;
            reader.kernel_source = expert_gate_up_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {
                cb_w_gate,
                cb_s_gate,
                cb_idx_r,
                cb_stg_gate,
                plan.g,
                plan.kt,
                plan.kp,
                plan.nt,
                plan.pb,
                plan.nb,
                plan.nso,
                plan.banks,
                plan.rect_w,
                plan.total_cores,
                idx_page_bytes,
                slot_pages,
                plan.stg_block_bytes,
            };
            TensorAccessorArgs(*w_gate_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*idx_buf).append_to(reader.compile_time_args);
            reader.emplace_common_runtime_args({w_gate_buf, idx_buf});
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): x + group_weights multicast, cb_a builder, pad zeroing, w_up reader, out_h writer.
            KernelDescriptor writer;
            writer.kernel_source = expert_gate_up_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_x,
                cb_a,
                cb_w_up,
                cb_s_up,
                cb_wgt_tile,
                cb_meta,
                cb_idx_w,
                cb_wgt_raw,
                cb_zero,
                cb_stg_up,
                cb_out,
                plan.g,
                plan.kt,
                plan.kp,
                plan.nt,
                plan.pb,
                plan.nb,
                plan.nso,
                plan.a_slots,
                plan.banks,
                plan.rect_w,
                plan.total_cores,
                idx_page_bytes,
                slot_pages,
                plan.stg_block_bytes,
                plan.cb_out_tiles,
                has_live ? 32U : attrs.m_live,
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
            };
            TensorAccessorArgs(x_info.is_l1 ? *idx_buf : *x_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*w_up_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*idx_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*wgt_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*out_h_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*live_buf).append_to(writer.compile_time_args);
            if (x_info.is_l1) {
                for (const CoreCoord& c : x_info.shard_cores) {
                    writer.compile_time_args.push_back(pack_xy(dev->worker_core_from_logical_core(c)));
                }
            }
            writer.emplace_common_runtime_args({x_buf, w_up_buf, idx_buf, wgt_buf, out_h_buf, live_buf});
            writer.config = WriterConfigDescriptor{};

            // TRISC: bsfp4 forced-exp SFPLOADMACRO E2M1 decode + HiFi2 operand-swapped group-split matmul + FP32
            // SwiGLU * w -> BF16 pack.
            KernelDescriptor compute;
            compute.kernel_source = expert_gate_up_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_w_gate,
                cb_w_up,
                cb_s_gate,
                cb_s_up,
                cb_a,
                cb_wgt_tile,
                cb_meta,
                cb_out,
                cb_dec,
                cb_gate_fp32,
                plan.kt,
                plan.pb,
                plan.nb,
                plan.nso,
                plan.a_slots,
                attrs.swiglu_limit_bits,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = MathFidelity::HiFi2,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false,
            };
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_wgt_tile] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_gate_fp32] = UnpackToDestMode::UnpackToDestFp32;
            compute.config = cc;

            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static void validate_args(const ExpertGateUpConfig& cfg, const tensor_args_t& args) {
        auto* dev = args.x.device();
        for (const auto& [name, t] :
             {std::pair{"x", &args.x},
              {"w_gate", &args.w_gate},
              {"w_up", &args.w_up},
              {"idx", &args.idx},
              {"group_weights", &args.group_weights},
              {"out_h", &args.out_h}}) {
            require(
                t->storage_type() == ttnn::StorageType::DEVICE && t->device() != nullptr && t->buffer() != nullptr,
                std::string(name) + " must be on a device");
            require(t->device() == dev, std::string(name) + " must be on the same device as x");
        }

        require(is_dram_interleaved(args.w_gate), "w_gate must be DRAM INTERLEAVED");
        require(is_dram_interleaved(args.w_up), "w_up must be DRAM INTERLEAVED");
        require(is_dram_interleaved(args.idx), "idx must be DRAM INTERLEAVED");
        require(is_dram_interleaved(args.group_weights), "group_weights must be DRAM INTERLEAVED");
        require(is_dram_interleaved(args.out_h), "out_h must be DRAM INTERLEAVED");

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
            args.out_h.dtype() == DataType::BFLOAT16 && args.out_h.layout() == Layout::TILE,
            "out_h must be BFLOAT16 TILE");

        const auto& xs = args.x.logical_shape();
        const auto& wgs = args.w_gate.logical_shape();
        const auto& wus = args.w_up.logical_shape();
        const auto& is = args.idx.logical_shape();
        const auto& ws = args.group_weights.logical_shape();
        const auto& hs = args.out_h.logical_shape();

        require(
            xs.rank() == 4 && xs[0] == 1U && xs[1] == 1U && xs[2] == kExpertGateUpTile,
            "x must have shape [1, 1, 32, K]");
        require(wgs.rank() == 4 && wgs[0] == 1U, "w_gate must have rank 4 with dim 0 == 1");
        require(wus.rank() == 4 && wus[0] == 1U, "w_up must have rank 4 with dim 0 == 1");
        require(is.rank() == 4 && is[0] == 1U && is[1] == 1U && is[2] == 1U, "idx must have shape [1, 1, 1, G]");
        require(
            ws.rank() == 4 && ws[0] == 1U && ws[2] == kExpertGateUpTile && ws[3] == 1U,
            "group_weights must have shape [1, G, 32, 1]");
        require(hs.rank() == 4 && hs[0] == 1U && hs[2] == kExpertGateUpTile, "out_h must have shape [1, G, 32, I]");
        require(args.x.padded_shape() == xs, "x padded_shape must match logical_shape");
        require(args.w_gate.padded_shape() == wgs, "w_gate padded_shape must match logical_shape");
        require(args.w_up.padded_shape() == wus, "w_up padded_shape must match logical_shape");
        require(args.idx.padded_shape() == is, "idx padded_shape must match logical_shape");
        require(args.out_h.padded_shape() == hs, "out_h padded_shape must match logical_shape");

        const std::uint32_t k = xs[3];
        const std::uint32_t n = hs[3];
        const std::uint32_t g = is[3];
        const std::uint32_t s = wgs[1];
        require(k > 0U && k % (2U * kExpertGateUpTile) == 0U, "x K must be a positive multiple of 64");
        require(n > 0U && n % kExpertGateUpTile == 0U, "out_h I must be a positive multiple of 32");
        require(s >= 1U, "w_gate slots S must be >= 1");
        require(wus[1] == s, "w_up slots S must match w_gate");
        require(wgs[3] == kExpertGateUpPageWords, "w_gate width must be 272 uint32 words (1088 B)");
        require(wus[3] == kExpertGateUpPageWords, "w_up width must be 272 uint32 words (1088 B)");
        const std::uint64_t expected_p =
            std::uint64_t{k / (2U * kExpertGateUpTile)} * std::uint64_t{n / kExpertGateUpTile};
        require(std::uint64_t{wgs[2]} == expected_p, "w_gate page count P must equal (I * K) / 2048");
        require(std::uint64_t{wus[2]} == expected_p, "w_up page count P must equal (I * K) / 2048");
        require(ws[1] == g, "group_weights G must match idx");
        require(hs[1] == g, "out_h G must match idx");

        const XShardInfo x_info = inspect_x_shard(args.x, k / kExpertGateUpTile);

        const Buffer* h_buf = args.out_h.buffer();
        require(!buffers_overlap(h_buf, args.x.buffer()), "out_h must not alias x");
        require(!buffers_overlap(h_buf, args.w_gate.buffer()), "out_h must not alias w_gate");
        require(!buffers_overlap(h_buf, args.w_up.buffer()), "out_h must not alias w_up");
        require(!buffers_overlap(h_buf, args.idx.buffer()), "out_h must not alias idx");
        require(!buffers_overlap(h_buf, args.group_weights.buffer()), "out_h must not alias group_weights");

        if (args.live_rows_table.has_value()) {
            const Tensor& lr = *args.live_rows_table;
            require(
                lr.storage_type() == ttnn::StorageType::DEVICE && lr.device() == dev && lr.buffer() != nullptr,
                "live_rows_table must be on the same device as x");
            require(lr.dtype() == DataType::UINT32, "live_rows_table must be UINT32");
            require(lr.layout() == Layout::ROW_MAJOR, "live_rows_table must have ROW_MAJOR layout");
            require(lr.logical_shape().volume() == 1U, "live_rows_table must have volume 1");
            require(is_dram_or_l1_interleaved(lr), "live_rows_table must be DRAM or L1 INTERLEAVED");
            require(!buffers_overlap(h_buf, lr.buffer()), "out_h must not alias live_rows_table");
        }

        const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
        const ExpertGateUpPlan plan = plan_expert_gate_up(g, k, n, dev_info, cfg, x_info.is_l1);
        require(
            args.idx.buffer()->aligned_page_size() <= plan.idx_page_bytes,
            "idx aligned page size exceeds planned scratch");
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const bool has_live_buf = args.live_rows_table.has_value() && args.live_rows_table->device() != nullptr &&
                                  args.live_rows_table->buffer() != nullptr;
        const std::uint32_t live_page_bytes =
            has_live_buf ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size()) : 0U;
        const std::optional<MemoryConfig> live_mc =
            args.live_rows_table.has_value() ? std::optional<MemoryConfig>(args.live_rows_table->memory_config())
                                             : std::nullopt;
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.swiglu_limit_bits,
            attrs.m_live,
            args.x.tensor_spec(),
            args.w_gate.tensor_spec(),
            args.w_up.tensor_spec(),
            args.idx.tensor_spec(),
            args.group_weights.tensor_spec(),
            args.out_h.tensor_spec(),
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
        return args.out_h.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.out_h;
    }
};

}  // namespace

void expert_gate_up(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w_gate,
    const ttnn::Tensor& w_up,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& group_weights,
    const ttnn::Tensor& out_h,
    const ExpertGateUpConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table) {
    const bool has_live = live_rows_table.has_value();
    ExpertGateUpDeviceOperation::tensor_args_t args{
        .x = x,
        .w_gate = w_gate,
        .w_up = w_up,
        .idx = idx,
        .group_weights = group_weights,
        .out_h = out_h,
        .live_rows_table = std::move(live_rows_table),
    };
    ExpertGateUpDeviceOperation::validate_args(cfg, args);
    const ExpertGateUpDeviceOperation::operation_attributes_t attrs{
        .swiglu_limit_bits = (cfg.swiglu_limit == 0.0f) ? 0U : std::bit_cast<std::uint32_t>(cfg.swiglu_limit),
        .m_live = has_live ? 0U : cfg.m_live,
    };
    ttnn::device_operation::launch<ExpertGateUpDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
