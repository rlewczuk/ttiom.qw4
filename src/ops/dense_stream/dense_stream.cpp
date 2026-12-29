// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/dense_stream.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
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

constexpr std::uint32_t kCbIn0 = tt::CBIndex::c_0;
constexpr std::uint32_t kCbW = tt::CBIndex::c_1;
constexpr std::uint32_t kCbPart = tt::CBIndex::c_2;
constexpr std::uint32_t kCbRecv = tt::CBIndex::c_3;
constexpr std::uint32_t kCbOut = tt::CBIndex::c_16;
constexpr std::uint32_t kSemIn0 = 0;
constexpr std::uint32_t kSemRecv = 1;
constexpr KernelHandle kReaderKernel = 0;
constexpr KernelHandle kWriterKernel = 1;
constexpr KernelHandle kComputeKernel = 2;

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

// Kernel-config NOC: firmware syncs the selected NOC's in-kernel transaction counters at kernel start, so the
// kernel's noc_index must match the NOC its transfers actually use (including TensorAccessor's default noc).
NOC kernel_noc(std::uint32_t noc) { return noc == 0U ? NOC::NOC_0 : NOC::NOC_1; }

bool is_l1_height_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
}

bool is_l1_width_sharded(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::L1 &&
           t.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
}

// Host-side plan cache: plan_dense_stream is deterministic for a device geometry and config, so program-cache
// hits and override_runtime_arguments reuse the plan built at first launch instead of re-planning per call.
struct PlanCacheKey {
    const void* device = nullptr;
    int device_id = 0;
    std::uint32_t banks = 0;
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    std::uint32_t l1_size = 0;
    std::uint32_t k = 0;
    std::uint32_t n = 0;
    std::uint32_t rows = 0;
    DenseStreamLayout layout = DenseStreamLayout::BankLocalNMajor;
    DenseStreamPlacement placement = DenseStreamPlacement::Direct16c;
    std::optional<WeightFormat> weight_format;
    MathFidelity fidelity = MathFidelity::HiFi4;
    std::uint32_t m_live = 1;
    std::uint32_t cores_per_bank = 0;
    std::uint32_t blk_k = 0;
    std::uint32_t ring_depth = 0;
    std::uint32_t group_k_tiles = 4;
    bool use_trid_ring = false;
    std::uint32_t split_k = 1;
    std::uint32_t accum_k_block = 0;
    DenseStreamSchedule schedule = DenseStreamSchedule::Default;
    std::uint32_t reader_noc = 0;
    std::uint32_t writer_noc = 1;
    ttnn::DataType x_dtype = ttnn::DataType::BFLOAT16;
    ttnn::DataType w_dtype = ttnn::DataType::BFLOAT16;
    ttnn::DataType out_dtype = ttnn::DataType::BFLOAT16;

    bool operator==(const PlanCacheKey& o) const {
        return device == o.device && device_id == o.device_id && banks == o.banks && grid_x == o.grid_x &&
               grid_y == o.grid_y && l1_size == o.l1_size && k == o.k && n == o.n && rows == o.rows &&
               layout == o.layout && placement == o.placement && weight_format == o.weight_format &&
               fidelity == o.fidelity && m_live == o.m_live && cores_per_bank == o.cores_per_bank && blk_k == o.blk_k &&
               ring_depth == o.ring_depth && group_k_tiles == o.group_k_tiles && use_trid_ring == o.use_trid_ring &&
               split_k == o.split_k && accum_k_block == o.accum_k_block && schedule == o.schedule &&
               reader_noc == o.reader_noc && writer_noc == o.writer_noc && x_dtype == o.x_dtype &&
               w_dtype == o.w_dtype && out_dtype == o.out_dtype;
    }
};

std::shared_ptr<const DenseStreamPlan> cached_plan(
    ttnn::MeshDevice& dev,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamConfig& cfg,
    ttnn::DataType x_dtype,
    ttnn::DataType w_dtype,
    ttnn::DataType out_dtype,
    std::uint32_t rows) {
    constexpr std::size_t kMaxCachedPlans = 16;
    static std::mutex cache_mutex;
    static std::vector<std::pair<PlanCacheKey, std::shared_ptr<const DenseStreamPlan>>> entries;

    const CoreCoord dram = dev.dram_grid_size();
    const CoreCoord grid = dev.compute_with_storage_grid_size();
    PlanCacheKey key;
    key.device = &dev;
    key.device_id = dev.id();
    key.banks = static_cast<std::uint32_t>(dram.x * dram.y);
    key.grid_x = static_cast<std::uint32_t>(grid.x);
    key.grid_y = static_cast<std::uint32_t>(grid.y);
    key.l1_size = dev.l1_size_per_core();
    key.k = k;
    key.n = n;
    key.rows = rows;
    key.layout = cfg.layout;
    key.placement = cfg.placement;
    key.weight_format = cfg.weight_format;
    key.fidelity = cfg.fidelity;
    key.m_live = cfg.m_live;
    key.cores_per_bank = cfg.cores_per_bank;
    key.blk_k = cfg.blk_k;
    key.ring_depth = cfg.ring_depth;
    key.group_k_tiles = cfg.group_k_tiles;
    key.use_trid_ring = cfg.use_trid_ring;
    key.split_k = cfg.split_k;
    key.accum_k_block = cfg.accum_k_block;
    key.schedule = cfg.schedule;
    key.reader_noc = cfg.reader_noc;
    key.writer_noc = cfg.writer_noc;
    key.x_dtype = x_dtype;
    key.w_dtype = w_dtype;
    key.out_dtype = out_dtype;

    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        for (const auto& entry : entries) {
            if (entry.first == key) {
                return entry.second;
            }
        }
    }
    const DenseStreamDeviceInfo info = dense_stream_device_info(dev);
    auto plan =
        std::make_shared<DenseStreamPlan>(plan_dense_stream(k, n, info, cfg, x_dtype, w_dtype, out_dtype, rows));
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        entries.emplace_back(key, plan);
        if (entries.size() > kMaxCachedPlans) {
            entries.erase(entries.begin());
        }
    }
    return plan;
}

// Direct 2D-multicast chunk matmul over packed BankLocalNMajor DRAM weights (M > 32, zero DRAM scratch).
struct DenseStreamChunkDeviceOperation {
    struct operation_attributes_t {
        DenseStreamLayout layout = DenseStreamLayout::BankLocalNMajor;
        DenseStreamPlacement placement = DenseStreamPlacement::Direct16c;
        WeightFormat weight_format = WeightFormat::Bf16;
        MathFidelity fidelity = MathFidelity::HiFi4;
        std::uint32_t cores_per_bank = 0;
        std::uint32_t k = 0;
        std::uint32_t n = 0;
        std::uint32_t rows = 0;

        DenseStreamConfig config() const {
            DenseStreamConfig cfg;
            cfg.layout = layout;
            cfg.placement = placement;
            cfg.weight_format = weight_format;
            cfg.fidelity = fidelity;
            cfg.cores_per_bank = cores_per_bank;
            return cfg;
        }
    };
    struct tensor_args_t {
        const Tensor& x;
        const Tensor& w;
        const Tensor& out;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    static constexpr std::uint32_t kSemXReady = 0;
    static constexpr std::uint32_t kSemXValid = 1;
    static constexpr std::uint32_t kSemWReady = 2;
    static constexpr std::uint32_t kSemWValid = 3;
    static constexpr std::uint32_t kSemOne = 4;

    static std::uint32_t pack_xy(const CoreCoord& c) {
        return (static_cast<std::uint32_t>(c.x) << 16U) | (static_cast<std::uint32_t>(c.y) & 0xFFFFU);
    }

    struct MultiCore {
        static std::shared_ptr<const DenseStreamPlan> plan_for(
            const operation_attributes_t& attrs, const tensor_args_t& args) {
            auto* dev = args.x.device();
            return cached_plan(
                *dev, attrs.k, attrs.n, attrs.config(), args.x.dtype(), args.w.dtype(), args.out.dtype(), attrs.rows);
        }

        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            auto* dev = args.x.device();
            const auto plan_holder = plan_for(attrs, args);
            const DenseStreamPlan& p = *plan_holder;

            const std::uint32_t gx = p.chunk_grid_x;
            const std::uint32_t gy = p.chunk_grid_y;
            const std::uint32_t obh = p.chunk_out_block_h;
            const std::uint32_t obw = p.chunk_out_block_w;
            const std::uint32_t sbh = p.chunk_subblock_h;
            const std::uint32_t sbw = p.chunk_subblock_w;
            const std::uint32_t ibw = p.chunk_in0_block_w;
            const std::uint32_t num_blocks_h = p.chunk_per_core_m / obh;
            const std::uint32_t num_blocks_w = p.chunk_per_core_n / obw;
            const std::uint32_t num_blocks_k = p.kt / ibw;
            const std::uint32_t x_tile = detail::dense_stream_tile_bytes(args.x.dtype());
            const std::uint32_t w_tile = detail::dense_stream_tile_bytes(args.w.dtype());
            const std::uint32_t out_tile = detail::dense_stream_tile_bytes(out.dtype());
            const CoreRangeSet grid_crs(CoreRange({0, 0}, {gx - 1U, gy - 1U}));

            ProgramDescriptor desc;
            const auto add_cb = [&](std::uint32_t idx, std::uint32_t bytes, tt::DataFormat fmt, std::uint32_t page) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = bytes,
                    .core_ranges = grid_crs,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(idx),
                        .data_format = fmt,
                        .page_size = page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            };
            add_cb(kCbIn0, 2U * obh * ibw * x_tile, to_data_format(args.x.dtype()), x_tile);
            add_cb(kCbW, 2U * ibw * obw * w_tile, to_data_format(args.w.dtype()), w_tile);
            if (num_blocks_k > 1U) {
                add_cb(kCbPart, obh * obw * 4096U, tt::DataFormat::Float32, 4096U);
            }
            add_cb(kCbOut, 2U * sbh * sbw * out_tile, to_data_format(out.dtype()), out_tile);

            for (const std::pair<std::uint32_t, std::uint32_t>& sem :
                 {std::pair{kSemXReady, 0U},
                  std::pair{kSemXValid, 0U},
                  std::pair{kSemWReady, 0U},
                  std::pair{kSemWValid, 0U},
                  std::pair{kSemOne, 1U}}) {
                desc.semaphores.push_back(SemaphoreDescriptor{
                    .id = sem.first,
                    .core_type = tt::CoreType::WORKER,
                    .core_ranges = grid_crs,
                    .initial_value = sem.second});
            }

            // Physical NOC coordinates for the active gx x gy grid.
            std::vector<std::vector<CoreCoord>> phys(gy, std::vector<CoreCoord>(gx));
            for (std::uint32_t y = 0; y < gy; ++y) {
                for (std::uint32_t x = 0; x < gx; ++x) {
                    phys[y][x] = dev->worker_core_from_logical_core(CoreCoord{x, y});
                }
            }

            // NOC_0 row multicast bounds for receivers x in [1, gx): (min_x, min_y) -> (max_x, max_y).
            std::vector<std::uint32_t> row_mc_start(gy, 0U), row_mc_end(gy, 0U);
            if (gx > 1U) {
                for (std::uint32_t y = 0; y < gy; ++y) {
                    std::size_t min_x = phys[y][1].x, max_x = phys[y][1].x;
                    std::size_t min_y = phys[y][1].y, max_y = phys[y][1].y;
                    for (std::uint32_t x = 2; x < gx; ++x) {
                        min_x = std::min(min_x, phys[y][x].x);
                        max_x = std::max(max_x, phys[y][x].x);
                        min_y = std::min(min_y, phys[y][x].y);
                        max_y = std::max(max_y, phys[y][x].y);
                    }
                    row_mc_start[y] = pack_xy(CoreCoord{min_x, min_y});
                    row_mc_end[y] = pack_xy(CoreCoord{max_x, max_y});
                }
            }

            // NOC_1 column multicast bounds for receivers y in [1, gy): (max_x, max_y) -> (min_x, min_y).
            std::vector<std::uint32_t> col_mc_start(gx, 0U), col_mc_end(gx, 0U);
            if (gy > 1U) {
                for (std::uint32_t x = 0; x < gx; ++x) {
                    std::size_t min_x = phys[1][x].x, max_x = phys[1][x].x;
                    std::size_t min_y = phys[1][x].y, max_y = phys[1][x].y;
                    for (std::uint32_t y = 2; y < gy; ++y) {
                        min_x = std::min(min_x, phys[y][x].x);
                        max_x = std::max(max_x, phys[y][x].x);
                        min_y = std::min(min_y, phys[y][x].y);
                        max_y = std::max(max_y, phys[y][x].y);
                    }
                    col_mc_start[x] = pack_xy(CoreCoord{max_x, max_y});
                    col_mc_end[x] = pack_xy(CoreCoord{min_x, min_y});
                }
            }

            // NCRISC (NOC_0): activation reader + row multicast.
            KernelDescriptor reader;
            reader.kernel_source = dense_stream_kernels::chunk_in0_reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = grid_crs;
            reader.compile_time_args = {
                kCbIn0,
                p.tile_rows,
                p.kt,
                obh,
                ibw,
                num_blocks_h,
                num_blocks_w,
                num_blocks_k,
                gx,
                x_tile,
                kSemXReady,
                kSemXValid,
                kSemOne};
            TensorAccessorArgs(*args.x.buffer()).append_to(reader.compile_time_args);
            reader.common_runtime_args = {args.x.buffer()->address()};
            reader.config = DataMovementConfigDescriptor{
                .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_0, .noc_mode = NOC_MODE::DM_DEDICATED_NOC};

            // BRISC (NOC_1): BankLocalNMajor weight reader + col multicast + output writer.
            KernelDescriptor writer;
            writer.kernel_source = dense_stream_kernels::chunk_in1_writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = grid_crs;
            writer.compile_time_args = {kCbW, kCbOut, p.tile_rows, p.kt,       p.nt,         p.banks,      obh,
                                        obw,  sbh,    sbw,         ibw,        num_blocks_h, num_blocks_w, num_blocks_k,
                                        gy,   w_tile, out_tile,    kSemWReady, kSemWValid,   kSemOne};
            TensorAccessorArgs(*out.buffer()).append_to(writer.compile_time_args);
            writer.common_runtime_args = {args.w.buffer()->address(), out.buffer()->address()};
            writer.config = DataMovementConfigDescriptor{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1, .noc_mode = NOC_MODE::DM_DEDICATED_NOC};

            // TRISC: matmul_block compute with FP32 DEST + packer_l1_acc.
            KernelDescriptor compute;
            compute.kernel_source = dense_stream_kernels::chunk_compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = grid_crs;
            compute.compile_time_args = {
                kCbIn0, kCbW, kCbPart, kCbOut, obh, obw, sbh, sbw, ibw, num_blocks_h, num_blocks_w, num_blocks_k};
            ComputeConfigDescriptor cc{
                .math_fidelity = p.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            if (num_blocks_k > 1U) {
                cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
                cc.unpack_to_dest_mode[kCbPart] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = cc;

            for (std::uint32_t y = 0; y < gy; ++y) {
                for (std::uint32_t x = 0; x < gx; ++x) {
                    const CoreCoord c{x, y};
                    reader.emplace_runtime_args(
                        c,
                        {y * p.chunk_per_core_m,
                         x == 0U ? 1U : 0U,
                         pack_xy(phys[y][0]),
                         row_mc_start[y],
                         row_mc_end[y]});
                    writer.emplace_runtime_args(
                        c,
                        {y * p.chunk_per_core_m,
                         x * p.chunk_per_core_n,
                         y == 0U ? 1U : 0U,
                         pack_xy(phys[0][x]),
                         col_mc_start[x],
                         col_mc_end[x]});
                }
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t&,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            auto& r_common = GetCommonRuntimeArgs(program, kReaderKernel);
            r_common[0] = args.x.buffer()->address();
            auto& w_common = GetCommonRuntimeArgs(program, kWriterKernel);
            w_common[0] = args.w.buffer()->address();
            w_common[1] = out.buffer()->address();
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        if (args.x.device() == nullptr || args.w.device() == nullptr || args.out.device() == nullptr ||
            args.x.device() != args.w.device() || args.x.device() != args.out.device()) {
            throw std::invalid_argument("dense_stream: chunk tensors must be on the same device");
        }
        if (args.x.layout() != Layout::TILE || args.w.layout() != Layout::TILE || args.out.layout() != Layout::TILE) {
            throw std::invalid_argument("dense_stream: chunk tensors must have TILE layout");
        }
        if (args.out.buffer() == args.x.buffer() || args.out.buffer() == args.w.buffer()) {
            throw std::invalid_argument("dense_stream: out must not alias x or w");
        }
        validate_unit_batch_dims(args.x.logical_shape(), "x");
        validate_unit_batch_dims(args.w.logical_shape(), "w");
        validate_unit_batch_dims(args.out.logical_shape(), "out");
        if (args.x.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED ||
            args.out.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
            throw std::invalid_argument("dense_stream: chunk x and out must be INTERLEAVED");
        }
        auto* dev = args.x.device();
        const auto plan_holder = MultiCore::plan_for(attrs, args);
        const DenseStreamPlan& plan = *plan_holder;
        if (args.w.memory_config() != weight_memory_config(plan, *dev)) {
            throw std::invalid_argument(
                "dense_stream: packed w memory config does not match weight_memory_config(plan, dev)");
        }
        const auto& w_shape = args.w.logical_shape();
        detail::validate_weight_shape(plan, w_shape[-2], w_shape[-1]);
    }

    static void validate_on_program_cache_hit(const operation_attributes_t& attrs, const tensor_args_t& args) {
        validate_on_program_cache_miss(attrs, args);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.out.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.layout,
            attrs.placement,
            attrs.weight_format,
            attrs.fidelity,
            attrs.cores_per_bank,
            attrs.k,
            attrs.n,
            attrs.rows,
            args.x.tensor_spec(),
            args.w.tensor_spec(),
            args.out.tensor_spec());
    }
};

struct DenseStreamDeviceOperation {
    struct operation_attributes_t {
        DenseStreamLayout layout = DenseStreamLayout::BankLocalNMajor;
        DenseStreamPlacement placement = DenseStreamPlacement::Direct16c;
        WeightFormat weight_format = WeightFormat::Bf16;
        MathFidelity fidelity = MathFidelity::HiFi4;
        std::uint32_t m_live = 1;
        std::uint32_t cores_per_bank = 0;
        std::uint32_t blk_k = 0;
        std::uint32_t ring_depth = 0;
        std::uint32_t group_k_tiles = 4;
        bool use_trid_ring = false;
        std::uint32_t rows = 0;
        DenseStreamRowMode row_mode = DenseStreamRowMode::Decode;
        std::uint32_t split_k = 1;
        std::uint32_t accum_k_block = 0;
        DenseStreamSchedule schedule = DenseStreamSchedule::Default;
        std::uint32_t reader_noc = 0;
        std::uint32_t writer_noc = 1;
        std::uint32_t k = 0;
        std::uint32_t n = 0;

        DenseStreamConfig config() const {
            DenseStreamConfig cfg;
            cfg.layout = layout;
            cfg.placement = placement;
            cfg.weight_format = weight_format;
            cfg.fidelity = fidelity;
            cfg.m_live = m_live;
            cfg.cores_per_bank = cores_per_bank;
            cfg.blk_k = blk_k;
            cfg.ring_depth = ring_depth;
            cfg.group_k_tiles = group_k_tiles;
            cfg.use_trid_ring = use_trid_ring;
            cfg.split_k = split_k;
            cfg.accum_k_block = accum_k_block;
            cfg.schedule = schedule;
            cfg.reader_noc = reader_noc;
            cfg.writer_noc = writer_noc;
            return cfg;
        }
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
            const auto plan_holder = cached_plan(
                *dev, attrs.k, attrs.n, attrs.config(), args.x.dtype(), args.w.dtype(), out.dtype(), attrs.rows);
            const DenseStreamPlan& p = *plan_holder;

            const CoreRangeSet worker_crs = detail::cores_to_range_set(p.cores).merge_ranges();
            const bool in0_sharded = is_l1_height_sharded(args.x);
            const bool stream_x = p.stream_x && !in0_sharded;
            const bool in0_width_sharded = !in0_sharded && !stream_x && is_l1_width_sharded(args.x);
            const std::uint32_t in0_sharded_mode = in0_sharded ? 1U : (in0_width_sharded ? 2U : 0U);
            const bool out_sharded = is_l1_width_sharded(out);
            const bool is_rotating = (p.layout == DenseStreamLayout::RotatingBank);
            const bool is_splitk = (p.split_k > 1U);
            const bool use_bbox =
                in0_width_sharded && !is_splitk && !is_rotating && !out_sharded && worker_crs.ranges().size() > 1U;
            const CoreRangeSet kernel_crs = use_bbox ? CoreRangeSet(worker_crs.bounding_box()) : worker_crs;
            const bool use_part = is_rotating && (p.cols_per_worker > 4);
            const bool use_accum_part =
                !is_rotating && !is_splitk && p.accum_k_block > 0 && (p.kt / p.accum_k_block > 1U);

            const tt::DataFormat x_fmt = to_data_format(args.x.dtype());
            const tt::DataFormat w_fmt = to_data_format(args.w.dtype());
            const tt::DataFormat out_fmt = to_data_format(out.dtype());
            const std::uint32_t x_tile = detail::dense_stream_tile_bytes(args.x.dtype());
            const std::uint32_t w_tile = detail::dense_stream_tile_bytes(args.w.dtype());
            const std::uint32_t out_tile = detail::dense_stream_tile_bytes(out.dtype());

            ProgramDescriptor desc;
            auto add_cb = [&](std::uint32_t idx, std::uint64_t total_size, tt::DataFormat fmt, std::uint32_t page) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = static_cast<std::uint32_t>(total_size),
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
            auto add_in0_cb = [&]() {
                if (in0_sharded) {
                    desc.cbs.push_back(cb_descriptor_from_sharded_tensor(kCbIn0, args.x));
                } else {
                    add_cb(kCbIn0, p.cb_in0, x_fmt, x_tile);
                }
            };
            auto add_out_cb = [&]() {
                if (out_sharded) {
                    desc.cbs.push_back(cb_descriptor_from_sharded_tensor(kCbOut, out));
                } else {
                    add_cb(kCbOut, p.cb_out, out_fmt, out_tile);
                }
            };

            if (is_splitk) {
                // Remote-targeted CB_RECV first on identical-size CBs so its L1 base address is invariant.
                add_cb(kCbRecv, p.cb_recv, tt::DataFormat::Float32, 4096U);
                add_cb(kCbPart, p.cb_part, tt::DataFormat::Float32, 4096U);
                add_cb(kCbW, p.cb_w, w_fmt, w_tile);
                add_in0_cb();
                add_out_cb();
            } else {
                add_in0_cb();
                add_cb(kCbW, p.cb_w, w_fmt, w_tile);
                if (use_part || use_accum_part) {
                    add_cb(kCbPart, p.cb_part, tt::DataFormat::Float32, 4096U);
                }
                add_out_cb();
            }

            if (!in0_sharded) {
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = kSemIn0, .core_ranges = worker_crs, .initial_value = 0});
            }
            if (is_splitk) {
                desc.semaphores.push_back(
                    SemaphoreDescriptor{.id = kSemRecv, .core_ranges = worker_crs, .initial_value = 0});
            }

            // NCRISC weight reader.
            KernelDescriptor reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = kernel_crs;
            if (is_splitk) {
                reader.kernel_source = dense_stream_kernels::splitk_reader;
                reader.compile_time_args = {kCbW, p.kt, w_tile, p.reader_noc, p.blk_k};
            } else if (is_rotating) {
                reader.kernel_source = dense_stream_kernels::rotating_reader;
                reader.compile_time_args = {
                    kCbW, p.kt, p.blk_k, w_tile, p.banks, p.group_k_tiles, p.cols_per_worker, p.reader_noc};
            } else {
                reader.kernel_source = dense_stream_kernels::nmajor_reader;
                reader.compile_time_args = {
                    kCbW,
                    p.kt,
                    p.blk_k,
                    w_tile,
                    p.ring_depth,
                    p.use_trid_ring ? 1U : 0U,
                    p.reader_noc,
                    attrs.schedule == DenseStreamSchedule::TwoReaders ? 1U : 0U};
            }
            reader.config = DataMovementConfigDescriptor{
                .processor = DataMovementProcessor::RISCV_1,
                .noc = kernel_noc(p.reader_noc),
                .noc_mode = NOC_MODE::DM_DEDICATED_NOC};

            // BRISC activation fanout + partial/output writer.
            KernelDescriptor writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = kernel_crs;
            if (is_splitk) {
                writer.kernel_source =
                    std::string(dense_stream_kernels::writer_common) + "\n" + dense_stream_kernels::splitk_writer;
                writer.compile_time_args = {
                    kCbIn0,
                    kCbPart,
                    kCbRecv,
                    kCbOut,
                    p.kt,
                    x_tile,
                    out_tile,
                    in0_sharded ? 1U : 0U,
                    out_sharded ? 1U : 0U,
                    p.m_live,
                    kSemIn0,
                    kSemRecv,
                    p.writer_noc,
                    p.split_k};
            } else {
                writer.kernel_source =
                    std::string(dense_stream_kernels::writer_common) + "\n" + dense_stream_kernels::nmajor_writer;
                writer.compile_time_args = {
                    kCbIn0,
                    kCbOut,
                    p.kt,
                    x_tile,
                    out_tile,
                    in0_sharded_mode,
                    out_sharded ? 1U : 0U,
                    p.m_live,
                    kSemIn0,
                    p.writer_noc,
                    stream_x ? p.blk_k : 0U};
            }
            TensorAccessorArgs(*args.x.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*out.buffer()).append_to(writer.compile_time_args);
            if (in0_width_sharded) {
                const auto rm_cores = corerange_to_cores(args.x.memory_config().shard_spec()->grid, std::nullopt, true);
                writer.compile_time_args.push_back(p.total_cores);
                for (std::uint32_t s = 0; s < p.total_cores; ++s) {
                    const CoreCoord pxy = dev->worker_core_from_logical_core(rm_cores[s]);
                    writer.compile_time_args.push_back(
                        (static_cast<std::uint32_t>(pxy.x) << 16U) | static_cast<std::uint32_t>(pxy.y));
                }
            }
            writer.config = DataMovementConfigDescriptor{
                .processor = DataMovementProcessor::RISCV_0,
                .noc = kernel_noc(p.writer_noc),
                .noc_mode = NOC_MODE::DM_DEDICATED_NOC};

            // TRISC: matmul compute.
            KernelDescriptor compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = kernel_crs;
            ComputeConfigDescriptor cc{
                .math_fidelity = p.fidelity,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            if (is_splitk) {
                compute.kernel_source = dense_stream_kernels::splitk_compute;
                compute.compile_time_args = {kCbIn0, kCbW, kCbPart, kCbRecv, kCbOut, p.kt, p.split_k, p.blk_k};
                cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
                cc.unpack_to_dest_mode[kCbRecv] = UnpackToDestMode::UnpackToDestFp32;
            } else if (is_rotating) {
                compute.kernel_source = dense_stream_kernels::rotating_compute;
                compute.compile_time_args = {
                    kCbIn0, kCbW, kCbPart, kCbOut, p.kt, p.blk_k, p.group_k_tiles, use_part ? 1U : 0U};
                if (use_part) {
                    cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
                    cc.unpack_to_dest_mode[kCbPart] = UnpackToDestMode::UnpackToDestFp32;
                }
            } else {
                compute.kernel_source = dense_stream_kernels::nmajor_compute;
                compute.compile_time_args = {
                    kCbIn0,
                    kCbW,
                    kCbOut,
                    kCbPart,
                    p.kt,
                    p.blk_k,
                    p.accum_k_block,
                    attrs.schedule == DenseStreamSchedule::TwoReaders ? 1U : 0U,
                    stream_x ? 1U : 0U};
                if (use_accum_part) {
                    cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
                    cc.unpack_to_dest_mode[kCbPart] = UnpackToDestMode::UnpackToDestFp32;
                }
            }
            compute.config = cc;

            // Physical NOC coordinates for 2-level fanout tree.
            std::vector<CoreCoord> phys(p.total_cores);
            for (std::uint32_t i = 0; i < p.total_cores; ++i) {
                phys[i] = dev->worker_core_from_logical_core(p.cores[i]);
            }
            auto tree = build_fanout_tree(p.total_cores);
            std::vector<std::uint32_t> shard_id(p.total_cores, 0U);
            if (stream_x) {
                // Four workers share each legacy start. The first gathers X and signals the other three.
                for (std::uint32_t i = 0; i < p.total_cores; i += 4) {
                    tree[i] = {i + 1, i + 2, i + 3};
                    for (auto j = i + 1; j < i + 4; ++j) {
                        tree[j] = {i};
                    }
                }
            } else if (in0_width_sharded) {
                const auto rm_cores = corerange_to_cores(args.x.memory_config().shard_spec()->grid, std::nullopt, true);
                for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                    const auto it = std::find(rm_cores.begin(), rm_cores.end(), p.cores[cid]);
                    if (it == rm_cores.end()) {
                        throw std::logic_error("dense_stream: worker core missing from L1 WIDTH_SHARDED x grid");
                    }
                    shard_id[cid] = static_cast<std::uint32_t>(it - rm_cores.begin());
                    tree[cid].clear();
                }
            }

            for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                const CoreCoord c = p.cores[cid];
                const std::uint32_t ns = p.core_n_start[cid];
                const std::uint32_t ne = p.core_n_end[cid];
                if (is_splitk) {
                    const std::uint32_t task_begin = p.core_task_begin[cid];
                    const std::uint32_t task_end = p.core_task_end[cid];
                    const std::uint32_t num_tasks = task_end - task_begin;
                    const auto& owned = p.core_reduce_n[cid];

                    std::vector<std::variant<std::uint32_t, Buffer*>> r_args;
                    r_args.reserve(2 + 4 * num_tasks);
                    r_args.emplace_back(args.w.buffer());
                    r_args.emplace_back(num_tasks);
                    for (std::uint32_t i = task_begin; i < task_end; ++i) {
                        const auto& t = p.split_tasks[i];
                        r_args.emplace_back(t.bank);
                        r_args.emplace_back(t.n_local);
                        r_args.emplace_back(t.k_start);
                        r_args.emplace_back(t.k_end);
                    }
                    reader.emplace_runtime_args(c, r_args);

                    std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                    w_args.reserve(5 + 3 * num_tasks + owned.size() + 1 + tree[cid].size() * 2);
                    w_args.emplace_back(args.x.buffer());
                    w_args.emplace_back(out.buffer());
                    w_args.emplace_back(cid);
                    w_args.emplace_back(num_tasks);
                    w_args.emplace_back(static_cast<std::uint32_t>(owned.size()));
                    for (std::uint32_t i = task_begin; i < task_end; ++i) {
                        const auto& t = p.split_tasks[i];
                        w_args.emplace_back(static_cast<std::uint32_t>(phys[t.reducer_core].x));
                        w_args.emplace_back(static_cast<std::uint32_t>(phys[t.reducer_core].y));
                        w_args.emplace_back(t.reducer_slot);
                    }
                    for (const std::uint32_t gn : owned) {
                        w_args.emplace_back(gn);
                    }
                    w_args.emplace_back(static_cast<std::uint32_t>(tree[cid].size()));
                    for (const std::uint32_t dst_id : tree[cid]) {
                        w_args.emplace_back(static_cast<std::uint32_t>(phys[dst_id].x));
                        w_args.emplace_back(static_cast<std::uint32_t>(phys[dst_id].y));
                    }
                    writer.emplace_runtime_args(c, w_args);

                    std::vector<std::uint32_t> c_args;
                    c_args.reserve(2 + 2 * num_tasks);
                    c_args.push_back(num_tasks);
                    c_args.push_back(static_cast<std::uint32_t>(owned.size()));
                    for (std::uint32_t i = task_begin; i < task_end; ++i) {
                        c_args.push_back(p.split_tasks[i].k_start);
                        c_args.push_back(p.split_tasks[i].k_end);
                    }
                    compute.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs(std::move(c_args)));
                } else {
                    if (is_rotating) {
                        reader.emplace_runtime_args(c, {args.w.buffer(), cid, ns, ne});
                    } else {
                        reader.emplace_runtime_args(
                            c, {args.w.buffer(), p.core_bank[cid], ns, ne, p.core_k_start[cid]});
                    }

                    std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                    w_args.reserve(7 + tree[cid].size() * 2);
                    w_args.emplace_back(args.x.buffer());
                    w_args.emplace_back(out.buffer());
                    w_args.emplace_back(ns);
                    w_args.emplace_back(ne);
                    w_args.emplace_back(p.core_out_tile_base[cid]);
                    w_args.emplace_back(stream_x ? p.core_k_start[cid] : (in0_width_sharded ? shard_id[cid] : cid));
                    w_args.emplace_back(
                        in0_width_sharded ? (p.total_cores > 0U ? p.total_cores - 1U : 0U)
                                          : static_cast<std::uint32_t>(tree[cid].size()));
                    for (const std::uint32_t dst_id : tree[cid]) {
                        w_args.emplace_back(static_cast<std::uint32_t>(phys[dst_id].x));
                        w_args.emplace_back(static_cast<std::uint32_t>(phys[dst_id].y));
                    }
                    writer.emplace_runtime_args(c, w_args);
                    compute.runtime_args.emplace_back(
                        c, KernelDescriptor::CoreRuntimeArgs{ne - ns, p.core_k_start[cid]});
                }
            }

            if (use_bbox) {
                const CoreRangeSet idle_crs = kernel_crs.subtract(worker_crs);
                for (const CoreCoord& ic : corerange_to_cores(idle_crs)) {
                    reader.emplace_runtime_args(ic, {0U, 0U, 0U, 0U, 0U});
                    writer.emplace_runtime_args(ic, {0U, 0U, 0U, 0U, 0U, 0U, 0xFFFFU});
                    compute.runtime_args.emplace_back(ic, KernelDescriptor::CoreRuntimeArgs{0U, 0xFFFFU});
                }
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            return desc;
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            auto* dev = args.x.device();
            const auto plan_holder = cached_plan(
                *dev, attrs.k, attrs.n, attrs.config(), args.x.dtype(), args.w.dtype(), out.dtype(), attrs.rows);
            const DenseStreamPlan& p = *plan_holder;

            const std::uint32_t w_addr = args.w.buffer()->address();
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

            for (std::uint32_t cid = 0; cid < p.total_cores; ++cid) {
                const CoreCoord c = p.cores[cid];
                auto& r = GetRuntimeArgs(program, kReaderKernel, c);
                r[0] = w_addr;
                auto& w = GetRuntimeArgs(program, kWriterKernel, c);
                w[0] = x_addr;
                w[1] = out_addr;
            }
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
        const auto plan_holder = cached_plan(
            *dev, attrs.k, attrs.n, attrs.config(), args.x.dtype(), args.w.dtype(), out.dtype(), attrs.rows);
        const DenseStreamPlan& plan = *plan_holder;
        if (plan.row_mode != DenseStreamRowMode::Decode) {
            throw std::invalid_argument("dense_stream: device operation handles decode rows only");
        }

        const MemoryConfig expected_w_mc = weight_memory_config(plan, *dev);
        if (args.w.memory_config() != expected_w_mc) {
            throw std::invalid_argument("dense_stream: w memory config does not match weight_memory_config(plan, dev)");
        }
        detail::validate_weight_shape(plan, w_shape[-2], w_shape[-1]);

        const bool x_interleaved = args.x.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
        if (x_shape[-1] != plan.k) {
            throw std::invalid_argument("dense_stream: x trailing dimension must equal K");
        }
        if (x_interleaved) {
            if (x_shape[-2] < plan.m_live || x_shape[-2] > detail::kDenseStreamTile) {
                throw std::invalid_argument("dense_stream: interleaved x rows must be in [m_live, 32]");
            }
        } else if (plan.stream_x && is_l1_width_sharded(args.x)) {
            const MemoryConfig norm(
                TensorMemoryLayout::WIDTH_SHARDED,
                BufferType::L1,
                ShardSpec(
                    num_cores_to_corerangeset(8, dev->compute_with_storage_grid_size(), true),
                    {32, 512},
                    ShardOrientation::ROW_MAJOR));
            if (x_shape[-2] != 32 || args.x.memory_config() != norm) {
                throw std::invalid_argument("dense_stream: expected eight row-major 32x512 norm shards");
            }
        } else if (!plan.stream_x && plan.split_k == 1U && is_l1_width_sharded(args.x)) {
            if (plan.kt % plan.total_cores != 0U ||
                args.x.memory_config() != input_width_sharded_l1_memory_config(plan)) {
                throw std::invalid_argument(
                    "dense_stream: L1 WIDTH_SHARDED x must match input_width_sharded_l1_memory_config(plan)");
            }
            if (x_shape[-2] < plan.m_live || x_shape[-2] > detail::kDenseStreamTile) {
                throw std::invalid_argument("dense_stream: L1 WIDTH_SHARDED x rows must be in [m_live, 32]");
            }
        } else if (args.x.memory_config() == input_l1_memory_config(plan)) {
            if (x_shape[-2] != plan.total_cores * detail::kDenseStreamTile) {
                throw std::invalid_argument("dense_stream: L1-sharded x rows must equal total_cores * 32");
            }
        } else {
            throw std::invalid_argument(
                "dense_stream: x memory config must be INTERLEAVED or match input_l1_memory_config(plan)");
        }

        if (plan.stream_x && !is_l1_height_sharded(args.x)) {
            const auto tile = args.x.tensor_spec().tile();
            const auto tile_bytes = detail::dense_stream_tile_bytes(args.x.dtype());
            if (tile.get_tile_shape() != std::array{detail::kDenseStreamTile, detail::kDenseStreamTile} ||
                tile.get_face_shape() != std::array{16U, 16U} || tile.get_transpose_within_face() ||
                tile.get_transpose_of_faces() || args.x.buffer()->page_size() != tile_bytes) {
                throw std::invalid_argument(
                    "dense_stream: x bursts require untransposed 32x32 tiles with 16x16 faces and matching page size");
            }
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
            const std::uint32_t per_shard = plan.nt / plan.total_cores;
            for (std::uint32_t cid = 0; cid < plan.total_cores; ++cid) {
                const auto& owned = plan.core_reduce_n[cid];
                if (owned.size() != per_shard) {
                    throw std::invalid_argument("dense_stream: reducer ownership does not match the L1 output shard");
                }
                for (std::uint32_t i = 0; i < per_shard; ++i) {
                    if (owned[i] != cid * per_shard + i) {
                        throw std::invalid_argument(
                            "dense_stream: reducer ownership does not match the L1 output shard");
                    }
                }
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
            attrs.weight_format,
            attrs.fidelity,
            attrs.m_live,
            attrs.cores_per_bank,
            attrs.blk_k,
            attrs.ring_depth,
            attrs.group_k_tiles,
            attrs.use_trid_ring,
            attrs.rows,
            attrs.row_mode,
            attrs.split_k,
            attrs.accum_k_block,
            attrs.schedule,
            attrs.reader_noc,
            attrs.writer_noc,
            attrs.k,
            attrs.n,
            args.x.tensor_spec(),
            args.w.tensor_spec(),
            args.out->tensor_spec());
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
    const bool x_sharded = is_l1_height_sharded(x);
    const std::uint32_t m_rows = x_sharded ? detail::kDenseStreamTile : x_shape[-2];

    if (cfg.weight_format == WeightFormat::Q8Code) {
        (void)cached_plan(*x.device(), k, n, cfg, x.dtype(), w.dtype(), out.dtype(), m_rows);
        if (!scales.has_value()) {
            throw std::invalid_argument("dense_stream: WeightFormat::Q8Code requires a scale tensor");
        }
        throw std::invalid_argument(
            "dense_stream: WeightFormat::Q8Code kernel decode is deferred to OP-Q8-CODE-MATMUL");
    }

    if (m_rows > detail::kDenseStreamTile) {
        // Chunk rows: packed BankLocalNMajor dispatches directly to DenseStreamChunkDeviceOperation (2D-multicast
        // chunk matmul); unpacked INTERLEAVED weights fall back to ttnn::linear.
        detail::validate_dense_stream_config(cfg, DenseStreamRowMode::Chunk, std::nullopt);
        if (x.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED ||
            out.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
            throw std::invalid_argument("dense_stream: M > 32 prefill requires INTERLEAVED x and out");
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

        const auto w_layout = w.memory_config().memory_layout();
        if (w_layout == TensorMemoryLayout::WIDTH_SHARDED) {
            const WeightFormat resolved =
                cfg.weight_format.has_value() ? *cfg.weight_format : detail::weight_format_from_dtype(w.dtype());
            DenseStreamChunkDeviceOperation::operation_attributes_t cattrs{
                .layout = cfg.layout,
                .placement = cfg.placement,
                .weight_format = resolved,
                .fidelity = cfg.fidelity,
                .cores_per_bank = cfg.cores_per_bank,
                .k = k,
                .n = n,
                .rows = m_rows,
            };
            DenseStreamChunkDeviceOperation::tensor_args_t cargs{.x = x, .w = w, .out = out};
            (void)ttnn::device_operation::launch<DenseStreamChunkDeviceOperation>(cattrs, cargs);
            return;
        }
        if (w_layout != TensorMemoryLayout::INTERLEAVED) {
            throw std::invalid_argument(
                "dense_stream: M > 32 prefill requires INTERLEAVED or packed BankLocalNMajor weights");
        }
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

    const WeightFormat resolved =
        cfg.weight_format.has_value() ? *cfg.weight_format : detail::weight_format_from_dtype(w.dtype());
    DenseStreamDeviceOperation::operation_attributes_t attrs{
        .layout = cfg.layout,
        .placement = cfg.placement,
        .weight_format = resolved,
        .fidelity = cfg.fidelity,
        .m_live = cfg.m_live,
        .cores_per_bank = cfg.cores_per_bank,
        .blk_k = cfg.blk_k,
        .ring_depth = cfg.ring_depth,
        .group_k_tiles = cfg.group_k_tiles,
        .use_trid_ring = cfg.use_trid_ring,
        .rows = m_rows,
        .row_mode = dense_stream_row_mode(m_rows),
        .split_k = cfg.split_k,
        .accum_k_block = cfg.accum_k_block,
        .schedule = cfg.schedule,
        .reader_noc = cfg.reader_noc,
        .writer_noc = cfg.writer_noc,
        .k = k,
        .n = n,
    };
    DenseStreamDeviceOperation::tensor_args_t args{.x = x, .w = w, .out = out};
    ttnn::device_operation::launch<DenseStreamDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
