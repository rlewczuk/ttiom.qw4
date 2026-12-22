// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/head_topk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/dense_stream/plan.hpp"
#include "ops/head_topk/head_topk_kernel_sources.hpp"
#include "ops/head_topk/plan.hpp"
#include "ops/q8_code_matmul/q8_code_matmul_kernel_sources.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t kCbIn0 = tt::CBIndex::c_0;
constexpr std::uint32_t kCbW = tt::CBIndex::c_1;
constexpr std::uint32_t kCbRows = tt::CBIndex::c_2;
constexpr std::uint32_t kCbLocal = tt::CBIndex::c_3;
constexpr std::uint32_t kCbMerge = tt::CBIndex::c_4;
constexpr std::uint32_t kCbScale = tt::CBIndex::c_5;
constexpr std::uint32_t kCbOut = tt::CBIndex::c_16;
constexpr std::uint32_t kSemIn0 = 0;
constexpr std::uint32_t kSemMerge = 1;
constexpr std::uint32_t kSemHelperProd0 = 2;
constexpr std::uint32_t kSemHelperProd1 = 3;
constexpr std::uint32_t kSemHelperCons0 = 4;
constexpr std::uint32_t kSemHelperCons1 = 5;

// 2-level fanout tree over [0, n_cores): returns dst core indices for each cid.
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

void add_cb(
    ProgramDescriptor& desc,
    std::uint32_t cb_idx,
    std::uint32_t total_size,
    const CoreRangeSet& crs,
    tt::DataFormat fmt,
    std::uint32_t page_size) {
    desc.cbs.push_back(CBDescriptor{
        .total_size = total_size,
        .core_ranges = crs,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<std::uint8_t>(cb_idx),
            .data_format = fmt,
            .page_size = page_size,
            .tile = std::nullopt,
            .face_geometry = std::nullopt}}},
        .remote_format_descriptors = {},
    });
}

tt::DataFormat weight_cb_format(WeightFormat fmt) {
    switch (fmt) {
        case WeightFormat::Bf16: return tt::DataFormat::Float16_b;
        case WeightFormat::Bfp8B:
        case WeightFormat::Q8Code: return tt::DataFormat::Bfp8_b;
        case WeightFormat::Bfp4B: return tt::DataFormat::Bfp4_b;
    }
    throw std::invalid_argument("head_topk: unknown WeightFormat");
}

void validate_unit_batch_dims(const ttnn::Shape& s, std::size_t chunk_idx) {
    if (s.rank() < 2) {
        throw std::invalid_argument("head_topk: chunk " + std::to_string(chunk_idx) + " must have rank >= 2");
    }
    for (std::size_t i = 0; i + 2 < s.rank(); ++i) {
        if (s[i] != 1) {
            throw std::invalid_argument(
                "head_topk: chunk " + std::to_string(chunk_idx) + " leading batch dims must be 1");
        }
    }
}

struct HeadTopkDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t k_dim = 0;
        std::uint32_t num_chunks = 0;
        std::uint32_t chunk_tiles = 0;
        std::uint32_t shard_n_tiles = 0;
        std::uint32_t vocab = 0;
        std::uint32_t topk = 1;
        std::uint32_t m_live = 32;
        std::uint32_t in0_block_w = 0;
        HeadTopkWeightLayout layout = HeadTopkWeightLayout::DsKMajor;
        WeightFormat weight_format = WeightFormat::Bf16;
        ttnn::DataType w_dtype = ttnn::DataType::BFLOAT16;
        MathFidelity fidelity = MathFidelity::HiFi4;
        bool has_logits = false;
    };

    struct tensor_args_t {
        const Tensor& x;
        std::vector<Tensor> chunks;
        std::vector<Tensor> scales;
        const Tensor& rows;
        const Tensor& records;
        std::optional<Tensor> logits;
    };

    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t&) {
            auto* dev = args.x.device();
            const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);

            const detail::HeadTopkPlanSpec spec{
                .k_dim = attrs.k_dim,
                .num_chunks = attrs.num_chunks,
                .chunk_tiles = attrs.chunk_tiles,
                .shard_n_tiles = attrs.shard_n_tiles,
                .vocab = attrs.vocab,
                .topk = attrs.topk,
                .m_live = attrs.m_live,
                .in0_block_w = attrs.in0_block_w,
                .layout = attrs.layout,
                .w_dtype = attrs.w_dtype,
                .weight_format = attrs.weight_format,
                .fidelity = attrs.fidelity,
                .has_logits = attrs.has_logits,
                .scale_count = args.scales.size(),
            };

            const detail::HeadTopkPlan plan = detail::plan_head_topk(spec, info);
            const CoreRangeSet worker_crs = detail::cores_to_range_set(plan.cores);
            const CoreRangeSet helper_crs = detail::cores_to_range_set(plan.helper_cores);
            std::vector<CoreCoord> all_cores;
            all_cores.reserve(plan.cores.size() + plan.helper_cores.size());
            all_cores.insert(all_cores.end(), plan.cores.begin(), plan.cores.end());
            all_cores.insert(all_cores.end(), plan.helper_cores.begin(), plan.helper_cores.end());
            const CoreRangeSet all_crs = detail::cores_to_range_set(all_cores);

            const std::uint32_t total_cores = static_cast<std::uint32_t>(plan.cores.size());
            const std::uint32_t w_tile_bytes = detail::dense_stream_weight_tile_bytes(plan.weight_format);
            const std::uint32_t w_layout_code = (plan.layout == HeadTopkWeightLayout::DsKMajor) ? 0U : 1U;
            const std::uint32_t write_chunk = (plan.layout == HeadTopkWeightLayout::DsKMajor) ? plan.ds_pass_w : 1U;

            ProgramDescriptor desc;

            // Circular buffers (identical across all worker + helper cores so L1 addresses match for NOC transfers).
            add_cb(desc, kCbIn0, plan.kt * 2048U, all_crs, tt::DataFormat::Float16_b, 2048U);
            const std::uint32_t w_tiles =
                ((plan.layout == HeadTopkWeightLayout::DsKMajor) ? (plan.ds_blk_k * plan.ds_pass_w) : plan.nm_blk_k) *
                plan.ring_depth;
            add_cb(desc, kCbW, w_tiles * w_tile_bytes, all_crs, weight_cb_format(plan.weight_format), w_tile_bytes);
            const bool q8 = plan.weight_format == WeightFormat::Q8Code;
            if (q8) {
                add_cb(desc, kCbScale, w_tiles * 4096U, all_crs, tt::DataFormat::Float32, 4096U);
            }
            add_cb(desc, kCbRows, 256U, all_crs, tt::DataFormat::UInt32, 256U);
            add_cb(desc, kCbLocal, plan.cb_local_bytes, all_crs, tt::DataFormat::UInt32, plan.cb_local_bytes);
            add_cb(desc, kCbMerge, plan.cb_merge_bytes, all_crs, tt::DataFormat::UInt32, plan.cb_merge_bytes);
            const std::uint32_t out_tiles =
                (plan.layout == HeadTopkWeightLayout::DsKMajor) ? (2U * plan.ds_pass_w) : 4U;
            add_cb(desc, kCbOut, out_tiles * 4096U, all_crs, tt::DataFormat::Float32, 4096U);

            desc.semaphores.push_back(SemaphoreDescriptor{.id = kSemIn0, .core_ranges = all_crs, .initial_value = 0});
            desc.semaphores.push_back(SemaphoreDescriptor{.id = kSemMerge, .core_ranges = all_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = kSemHelperProd0, .core_ranges = all_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = kSemHelperProd1, .core_ranges = all_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = kSemHelperCons0, .core_ranges = all_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = kSemHelperCons1, .core_ranges = all_crs, .initial_value = 0});

            // NCRISC reader (NOC_0) on worker_crs.
            KernelDescriptor reader;
            reader.kernel_source = std::string(q8_code_matmul_kernels::scale_read_helper) + head_topk_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {
                plan.kt,
                w_layout_code,
                w_tile_bytes,
                plan.ds_pass_w,
                plan.ds_blk_k,
                plan.nm_blk_k,
                plan.shard_n_tiles,
                q8,
            };
            reader.config = ReaderConfigDescriptor{};

            // TRISC compute on worker_crs.
            KernelDescriptor compute;
            compute.kernel_source =
                std::string(q8_code_matmul_kernels::scale_apply_helper) + head_topk_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {plan.kt, w_layout_code, plan.ds_pass_w, plan.ds_blk_k, plan.nm_blk_k, q8};
            ComputeConfigDescriptor ccfg{
                .math_fidelity = plan.fidelity,
                .fp32_dest_acc_en = true,
                .dst_full_sync_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false,
            };

            if (q8) {
                ccfg.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
                ccfg.unpack_to_dest_mode[kCbScale] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = ccfg;

            // BRISC writer / scanner / merger (NOC_1) on worker_crs.
            const std::string writer_src =
                std::string(head_topk_kernels::scan_common) + "\n" + head_topk_kernels::writer;
            const std::string helper_src =
                std::string(head_topk_kernels::scan_common) + "\n" + head_topk_kernels::helper_scan;

            KernelDescriptor writer;
            writer.kernel_source = writer_src;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                plan.kt,
                plan.m_live,
                plan.vocab,
                plan.topk,
                plan.has_logits ? 1U : 0U,
                write_chunk,
                total_cores,
                plan.local_rec_bytes,
                plan.local_rec_stride,
                plan.out_rec_bytes,
                plan.out_rec_stride,
                kSemIn0,
                kSemMerge,
                kSemHelperProd0,
                kSemHelperProd1,
                kSemHelperCons0,
                kSemHelperCons1,
            };
            TensorAccessorArgs(*args.x.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.rows.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.records.buffer()).append_to(writer.compile_time_args);
            if (args.logits.has_value()) {
                TensorAccessorArgs(*args.logits->buffer()).append_to(writer.compile_time_args);
            } else {
                TensorAccessorArgs(*args.x.buffer()).append_to(writer.compile_time_args);
            }
            writer.config = WriterConfigDescriptor{};

            // Helper BRISC (ROLE=1, NOC_1) and Helper NCRISC (ROLE=2, NOC_0) on helper_crs.
            KernelDescriptor helper_brisc;
            helper_brisc.kernel_source = helper_src;
            helper_brisc.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            helper_brisc.core_ranges = helper_crs;
            helper_brisc.compile_time_args = {
                1U,
                plan.m_live,
                plan.vocab,
                plan.topk,
                write_chunk,
                total_cores,
                plan.local_rec_bytes,
                plan.local_rec_stride,
                kSemHelperProd0,
                kSemHelperCons0,
                kSemMerge,
            };
            TensorAccessorArgs(*args.rows.buffer()).append_to(helper_brisc.compile_time_args);
            helper_brisc.config = WriterConfigDescriptor{};

            KernelDescriptor helper_ncrisc;
            helper_ncrisc.kernel_source = helper_src;
            helper_ncrisc.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            helper_ncrisc.core_ranges = helper_crs;
            helper_ncrisc.compile_time_args = {
                2U,
                plan.m_live,
                plan.vocab,
                plan.topk,
                write_chunk,
                total_cores,
                plan.local_rec_bytes,
                plan.local_rec_stride,
                kSemHelperProd1,
                kSemHelperCons1,
                kSemMerge,
            };
            TensorAccessorArgs(*args.rows.buffer()).append_to(helper_ncrisc.compile_time_args);
            helper_ncrisc.config = ReaderConfigDescriptor{};

            std::vector<CoreCoord> phys(total_cores);
            std::vector<CoreCoord> helper_phys(total_cores);
            for (std::uint32_t i = 0; i < total_cores; ++i) {
                phys[i] = dev->worker_core_from_logical_core(plan.cores[i]);
                helper_phys[i] = dev->worker_core_from_logical_core(plan.helper_cores[i]);
            }
            const auto tree = build_fanout_tree(total_cores);

            for (std::uint32_t cid = 0; cid < total_cores; ++cid) {
                const CoreCoord c = plan.cores[cid];
                const CoreCoord hc = plan.helper_cores[cid];
                const auto& c_chunks = plan.core_chunks[cid];

                // Reader runtime args.
                std::vector<std::variant<std::uint32_t, Buffer*>> r_args;
                r_args.reserve(3 + c_chunks.size() * (q8 ? 4 : 3));
                r_args.emplace_back(plan.core_bank[cid]);
                r_args.emplace_back(plan.core_k_start[cid]);
                r_args.emplace_back(static_cast<std::uint32_t>(c_chunks.size()));
                for (const auto& cc : c_chunks) {
                    r_args.emplace_back(args.chunks[cc.chunk_idx].buffer());
                    r_args.emplace_back(cc.local_col_start);
                    r_args.emplace_back(cc.col_count);
                    if (q8) {
                        r_args.emplace_back(args.scales[cc.chunk_idx].buffer());
                    }
                }
                reader.emplace_runtime_args(c, r_args);

                // Compute runtime args.
                KernelDescriptor::CoreRuntimeArgs comp_args;
                comp_args.reserve(2 + c_chunks.size());
                comp_args.push_back(plan.core_k_start[cid]);
                comp_args.push_back(static_cast<std::uint32_t>(c_chunks.size()));
                for (const auto& cc : c_chunks) {
                    comp_args.push_back(cc.col_count);
                }
                compute.runtime_args.emplace_back(c, std::move(comp_args));

                // Writer runtime args.
                std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                w_args.reserve(9 + tree[cid].size() * 2 + total_cores * 2 + c_chunks.size() * 2);
                w_args.emplace_back(args.x.buffer());
                w_args.emplace_back(args.rows.buffer());
                w_args.emplace_back(args.records.buffer());
                if (args.logits.has_value()) {
                    w_args.emplace_back(args.logits->buffer());
                } else {
                    w_args.emplace_back(std::uint32_t{0});
                }
                w_args.emplace_back(cid);
                w_args.emplace_back(static_cast<std::uint32_t>(helper_phys[cid].x));
                w_args.emplace_back(static_cast<std::uint32_t>(helper_phys[cid].y));
                w_args.emplace_back(static_cast<std::uint32_t>(tree[cid].size()));
                for (const std::uint32_t dst_id : tree[cid]) {
                    w_args.emplace_back(static_cast<std::uint32_t>(phys[dst_id].x));
                    w_args.emplace_back(static_cast<std::uint32_t>(phys[dst_id].y));
                }
                for (std::uint32_t p = 0; p < total_cores; ++p) {
                    w_args.emplace_back(static_cast<std::uint32_t>(phys[p].x));
                    w_args.emplace_back(static_cast<std::uint32_t>(phys[p].y));
                }
                w_args.emplace_back(static_cast<std::uint32_t>(c_chunks.size()));
                for (const auto& cc : c_chunks) {
                    w_args.emplace_back(cc.global_tile_base);
                    w_args.emplace_back(cc.col_count);
                }
                writer.emplace_runtime_args(c, w_args);

                // Helper runtime args (identical for helper BRISC and helper NCRISC).
                std::vector<std::variant<std::uint32_t, Buffer*>> h_args;
                h_args.reserve(5 + total_cores * 2 + c_chunks.size() * 2);
                h_args.emplace_back(args.rows.buffer());
                h_args.emplace_back(cid);
                h_args.emplace_back(static_cast<std::uint32_t>(phys[cid].x));
                h_args.emplace_back(static_cast<std::uint32_t>(phys[cid].y));
                for (std::uint32_t p = 0; p < total_cores; ++p) {
                    h_args.emplace_back(static_cast<std::uint32_t>(phys[p].x));
                    h_args.emplace_back(static_cast<std::uint32_t>(phys[p].y));
                }
                h_args.emplace_back(static_cast<std::uint32_t>(c_chunks.size()));
                for (const auto& cc : c_chunks) {
                    h_args.emplace_back(cc.global_tile_base);
                    h_args.emplace_back(cc.col_count);
                }
                helper_brisc.emplace_runtime_args(hc, h_args);
                helper_ncrisc.emplace_runtime_args(hc, h_args);
            }

            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(compute));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(helper_brisc));
            desc.kernels.push_back(std::move(helper_ncrisc));
            return desc;
        }
    };

    using program_factory_t = std::variant<MultiCore>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.records.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.records;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        std::size_t h = ttsl::hash::hash_objects_with_default_seed(
            attrs.k_dim,
            attrs.num_chunks,
            attrs.chunk_tiles,
            attrs.shard_n_tiles,
            attrs.vocab,
            attrs.topk,
            attrs.m_live,
            attrs.in0_block_w,
            attrs.layout,
            attrs.weight_format,
            attrs.w_dtype,
            attrs.fidelity,
            attrs.has_logits,
            args.x.memory_config(),
            args.rows.memory_config(),
            args.records.memory_config());
        if (args.logits.has_value()) {
            h = ttsl::hash::hash_objects(h, args.logits->memory_config());
        }
        for (const auto& scale : args.scales) {
            h = ttsl::hash::hash_objects(
                h, scale.memory_config(), scale.dtype(), scale.layout(), scale.logical_shape(), scale.padded_shape());
        }
        for (const auto& code : args.chunks) {
            h = ttsl::hash::hash_objects(h, code.memory_config(), code.logical_shape(), code.padded_shape());
        }
        return h;
    }
};

}  // namespace

void head_topk(
    const ttnn::Tensor& x,
    std::span<const ttnn::Tensor> chunks,
    const ttnn::Tensor& rows,
    std::uint32_t vocab,
    std::uint32_t k,
    const ttnn::Tensor& records,
    const std::optional<ttnn::Tensor>& logits,
    const HeadTopkConfig& cfg) {
    if (chunks.empty() || chunks.size() > kMaxHeadTopkChunks) {
        throw std::invalid_argument("head_topk: chunk count must be in [1, 16]");
    }
    if (x.device() == nullptr) {
        throw std::invalid_argument("head_topk: x must be on a device");
    }
    if (x.layout() != Layout::TILE || x.dtype() != ttnn::DataType::BFLOAT16) {
        throw std::invalid_argument("head_topk: x must be bf16 TILE");
    }
    const auto& x_mc = x.memory_config();
    if (x_mc.memory_layout() != TensorMemoryLayout::INTERLEAVED ||
        (x_mc.buffer_type() != BufferType::DRAM && x_mc.buffer_type() != BufferType::L1)) {
        throw std::invalid_argument("head_topk: x must be DRAM or L1 interleaved");
    }
    const auto& x_shape = x.logical_shape();
    if (x_shape.rank() != 4 || x_shape[0] != 1 || x_shape[1] != 1 || x_shape[2] != 32 || x_shape[3] == 0 ||
        x_shape[3] % 32 != 0) {
        throw std::invalid_argument("head_topk: x shape must be [1, 1, 32, K] with K a positive multiple of 32");
    }

    auto* dev = x.device();
    const DenseStreamDeviceInfo info = dense_stream_device_info(*dev);
    const std::uint32_t k_dim = x_shape[3];

    // Validate rows [32] u32 ROW_MAJOR.
    if (rows.device() != dev || rows.layout() != Layout::ROW_MAJOR || rows.dtype() != ttnn::DataType::UINT32) {
        throw std::invalid_argument("head_topk: rows must be u32 ROW_MAJOR on the same device as x");
    }
    const auto& rows_mc = rows.memory_config();
    if (rows_mc.memory_layout() != TensorMemoryLayout::INTERLEAVED ||
        (rows_mc.buffer_type() != BufferType::DRAM && rows_mc.buffer_type() != BufferType::L1)) {
        throw std::invalid_argument("head_topk: rows must be DRAM or L1 interleaved");
    }
    if (rows.logical_shape() != ttnn::Shape({32})) {
        throw std::invalid_argument("head_topk: rows shape must be [32]");
    }

    // Validate records [1, 1, 32, 2 + 2*k] u32 ROW_MAJOR.
    if (records.device() != dev || records.layout() != Layout::ROW_MAJOR || records.dtype() != ttnn::DataType::UINT32) {
        throw std::invalid_argument("head_topk: records must be u32 ROW_MAJOR on the same device as x");
    }
    const auto& rec_mc = records.memory_config();
    if (rec_mc.memory_layout() != TensorMemoryLayout::INTERLEAVED ||
        (rec_mc.buffer_type() != BufferType::DRAM && rec_mc.buffer_type() != BufferType::L1)) {
        throw std::invalid_argument("head_topk: records must be DRAM or L1 interleaved");
    }
    if (k == 0 || k > kMaxHeadTopkK) {
        throw std::invalid_argument("head_topk: k must be in [1, 64]");
    }
    if (records.logical_shape() != ttnn::Shape({1, 1, 32, 2 + 2 * k})) {
        throw std::invalid_argument("head_topk: records shape must be [1, 1, 32, 2 + 2*k]");
    }

    // Validate chunks (homogeneous dtype, shape, and DRAM WIDTH_SHARDED layout).
    const ttnn::DataType w_dtype = chunks[0].dtype();
    const ttnn::Shape ref_shape = chunks[0].logical_shape();
    std::array<std::uint32_t, 2> ref_shard_shape{0U, 0U};
    HeadTopkWeightLayout layout = HeadTopkWeightLayout::DsKMajor;
    std::uint32_t shard_n_tiles = 0;
    std::uint32_t chunk_tiles = 0;

    std::vector<Tensor> chunk_vec;
    chunk_vec.reserve(chunks.size());

    for (std::size_t i = 0; i < chunks.size(); ++i) {
        const auto& c = chunks[i];
        if (c.device() != dev) {
            throw std::invalid_argument("head_topk: chunk " + std::to_string(i) + " must be on the same device as x");
        }
        if (c.layout() != Layout::TILE) {
            throw std::invalid_argument("head_topk: chunk " + std::to_string(i) + " must have TILE layout");
        }
        if (c.dtype() != w_dtype) {
            throw std::invalid_argument("head_topk: all chunks must share one dtype");
        }
        if (c.logical_shape() != ref_shape) {
            throw std::invalid_argument("head_topk: all chunks must share one shape");
        }
        validate_unit_batch_dims(c.logical_shape(), i);

        const auto& w_mc = c.memory_config();
        if (w_mc.buffer_type() != BufferType::DRAM || w_mc.memory_layout() != TensorMemoryLayout::WIDTH_SHARDED ||
            !w_mc.shard_spec().has_value()) {
            throw std::invalid_argument("head_topk: chunks must be DRAM WIDTH_SHARDED");
        }
        const auto& ss = *w_mc.shard_spec();
        if (ss.grid.num_cores() != info.banks || ss.orientation != ShardOrientation::ROW_MAJOR) {
            throw std::invalid_argument("head_topk: chunks must be ROW_MAJOR sharded across all DRAM banks");
        }

        if (i == 0) {
            const bool matches_ds = ref_shape[-2] == k_dim && ss.shape[0] == k_dim && ss.shape[1] > 0 &&
                                    ss.shape[1] % 32 == 0 && ref_shape[-1] == info.banks * ss.shape[1];
            const bool matches_nm = ref_shape[-1] == info.banks * k_dim && ss.shape[1] == k_dim && ss.shape[0] > 0 &&
                                    ss.shape[0] % 32 == 0 && ref_shape[-2] == ss.shape[0];
            if (cfg.weight_layout.has_value()) {
                if (*cfg.weight_layout == HeadTopkWeightLayout::DsKMajor) {
                    if (!matches_ds) {
                        throw std::invalid_argument("head_topk: chunk shard shape does not match DsKMajor layout");
                    }
                    layout = HeadTopkWeightLayout::DsKMajor;
                } else {
                    if (!matches_nm) {
                        throw std::invalid_argument(
                            "head_topk: chunk shard shape does not match BankLocalNMajor layout");
                    }
                    layout = HeadTopkWeightLayout::BankLocalNMajor;
                }
            } else if (matches_ds && matches_nm) {
                throw std::invalid_argument(
                    "head_topk: chunk shape is ambiguous between DsKMajor and BankLocalNMajor; "
                    "set cfg.weight_layout explicitly");
            } else if (matches_ds) {
                layout = HeadTopkWeightLayout::DsKMajor;
            } else if (matches_nm) {
                layout = HeadTopkWeightLayout::BankLocalNMajor;
            } else {
                throw std::invalid_argument(
                    "head_topk: chunk shard shape matches neither DsKMajor nor BankLocalNMajor layout");
            }
            ref_shard_shape = ss.shape;
            shard_n_tiles = (layout == HeadTopkWeightLayout::DsKMajor ? ss.shape[1] : ss.shape[0]) / 32U;
            chunk_tiles = info.banks * shard_n_tiles;
        } else if (ss.shape != ref_shard_shape) {
            throw std::invalid_argument("head_topk: all chunks must share one shard shape");
        }
        chunk_vec.push_back(c);
    }

    // Validate optional logits [1, 1, 32, chunks * chunk_cols] fp32 TILE.
    if (logits.has_value()) {
        const auto& l = *logits;
        if (l.device() != dev || l.layout() != Layout::TILE || l.dtype() != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument("head_topk: logits must be fp32 TILE on the same device as x");
        }
        const auto& l_mc = l.memory_config();
        if (l_mc.memory_layout() != TensorMemoryLayout::INTERLEAVED ||
            (l_mc.buffer_type() != BufferType::DRAM && l_mc.buffer_type() != BufferType::L1)) {
            throw std::invalid_argument("head_topk: logits must be DRAM or L1 interleaved");
        }
        const std::uint32_t expected_cols = static_cast<std::uint32_t>(chunks.size()) * chunk_tiles * 32U;
        if (l.logical_shape() != ttnn::Shape({1, 1, 32, expected_cols})) {
            throw std::invalid_argument("head_topk: logits shape must be [1, 1, 32, chunks * chunk_cols]");
        }
    }

    const detail::HeadTopkPlanSpec spec{
        .k_dim = k_dim,
        .num_chunks = static_cast<std::uint32_t>(chunks.size()),
        .chunk_tiles = chunk_tiles,
        .shard_n_tiles = shard_n_tiles,
        .vocab = vocab,
        .topk = k,
        .m_live = cfg.m_live,
        .in0_block_w = cfg.in0_block_w,
        .layout = layout,
        .w_dtype = w_dtype,
        .weight_format = cfg.weight_format,
        .fidelity = cfg.fidelity,
        .has_logits = logits.has_value(),
        .scale_count = cfg.scales.size(),
    };
    const detail::HeadTopkPlan plan = detail::plan_head_topk(spec, info);
    if (plan.weight_format == WeightFormat::Q8Code) {
        const auto qplan = plan_q8_code_matmul(k_dim, chunk_tiles * 32U, info);
        const auto wm = q8_code_weight_memory_config(qplan, *dev);
        const auto sm = q8_code_scale_memory_config(qplan, *dev);
        const ttnn::Shape shape({1, 1, shard_n_tiles, info.banks * k_dim});
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            const auto& code = chunks[i];
            const auto tile = code.tensor_spec().tile();
            if (tile != Tile{} || tile.get_transpose_within_face() || tile.get_transpose_of_faces()) {
                throw std::invalid_argument(
                    "head_topk: Q8Code chunk " + std::to_string(i) + " must use untransposed 32x32 code tiles");
            }
            const auto& scale = cfg.scales[i];
            if (code.memory_config() != wm || code.padded_shape() != ref_shape || scale.device() != dev ||
                scale.layout() != Layout::ROW_MAJOR || scale.dtype() != ttnn::DataType::UINT16 ||
                scale.logical_shape() != shape || scale.padded_shape() != shape || scale.memory_config() != sm) {
                throw std::invalid_argument("head_topk: invalid Q8Code chunk or scale at index " + std::to_string(i));
            }
        }
    }

    const HeadTopkDeviceOperation::operation_attributes_t attrs{
        .k_dim = plan.k_dim,
        .num_chunks = plan.num_chunks,
        .chunk_tiles = plan.chunk_tiles,
        .shard_n_tiles = plan.shard_n_tiles,
        .vocab = plan.vocab,
        .topk = plan.topk,
        .m_live = plan.m_live,
        .in0_block_w = plan.in0_block_w,
        .layout = plan.layout,
        .weight_format = plan.weight_format,
        .w_dtype = plan.w_dtype,
        .fidelity = plan.fidelity,
        .has_logits = plan.has_logits,
    };
    HeadTopkDeviceOperation::tensor_args_t args{
        .x = x,
        .chunks = std::move(chunk_vec),
        .scales = {cfg.scales.begin(), cfg.scales.end()},
        .rows = rows,
        .records = records,
        .logits = logits,
    };
    ttnn::device_operation::launch<HeadTopkDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
