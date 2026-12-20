// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/expert_down.hpp"

#include <algorithm>
#include <cmath>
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

#include "ops/expert_down/expert_down_kernel_sources.hpp"
#include "ops/expert_down/plan.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::DataType;
using ttnn::Layout;
using ttnn::Tensor;

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("expert_down: " + what);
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

std::vector<std::vector<std::uint32_t>> build_fanout_tree(std::uint32_t n_cores) {
    std::vector<std::vector<std::uint32_t>> dsts(n_cores);
    if (n_cores <= 1U) {
        return dsts;
    }
    const std::uint32_t stride =
        std::max<std::uint32_t>(2U, static_cast<std::uint32_t>(std::ceil(std::sqrt(static_cast<double>(n_cores)))));
    for (std::uint32_t r = stride; r < n_cores; r += stride) {
        dsts[0].push_back(r);
    }
    for (std::uint32_t l = 1U; l < std::min(stride, n_cores); ++l) {
        dsts[0].push_back(l);
    }
    for (std::uint32_t r = stride; r < n_cores; r += stride) {
        for (std::uint32_t l = r + 1U; l < std::min(r + stride, n_cores); ++l) {
            dsts[r].push_back(l);
        }
    }
    return dsts;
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
        spec.shape[0] == detail::kExpertDownTile && spec.shape[1] >= detail::kExpertDownTile &&
            (spec.shape[1] % detail::kExpertDownTile) == 0U,
        "out L1 shard shape must be {32, shard_tiles * 32}");
    const std::uint32_t shard_tiles = spec.shape[1] / detail::kExpertDownTile;
    require((nt % shard_tiles) == 0U, "out L1 shard_tiles must divide H / 32");
    const bool row_wise = (spec.orientation == ShardOrientation::ROW_MAJOR);
    const std::vector<CoreCoord> cores = corerange_to_cores(spec.grid, std::nullopt, row_wise);
    require(cores.size() == (nt / shard_tiles), "out L1 shard core count must equal (H / 32) / shard_tiles");
    require(cores.size() <= 64U, "out L1 shard core count exceeds supported maximum (64)");
    info.is_l1_sharded = true;
    info.shard_tiles = shard_tiles;
    info.shard_cores = cores;
    return info;
}

struct ExpertDownDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t m_live = 32U;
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
        TT_FATAL(args.out.has_value(), "expert_down: out tensor is missing");
        return *args.out;
    }

    static void validate_args(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const Tensor& h = args.h;
        const Tensor& w = args.w_down;
        const Tensor& idx = args.idx;
        require(args.out.has_value(), "out is missing");
        const Tensor& out = *args.out;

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
        require(is_dram_interleaved(h), "h must be DRAM INTERLEAVED");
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
        require(hs[0] == 1U && hs[2] == detail::kExpertDownTile, "h shape must be [1, G, 32, I]");
        require(is_supported_expert_down_g(g), "h G must be one of {8, 16, 32, 64, 128}");
        require(k >= 64U && (k % 64U) == 0U, "h I must be a positive multiple of 64");
        require(
            os[0] == 1U && os[1] == 1U && os[2] == detail::kExpertDownTile && n >= detail::kExpertDownTile &&
                (n % detail::kExpertDownTile) == 0U,
            "out shape must be [1, 1, 32, H] with H a positive multiple of 32");
        require(is[0] == 1U && is[1] == 1U && is[2] == 1U && is[3] == g, "idx shape must be [1, 1, 1, G] matching h");

        const std::uint32_t kt = k / detail::kExpertDownTile;
        const std::uint32_t nt = n / detail::kExpertDownTile;
        require(ws[0] == 1U && ws[1] >= 1U, "w_down must have shape [1, S, P, 272] with S >= 1");
        require(ws[3] == kExpertDownCodedPageWords, "w_down width must be 272 uint32 words (1088 B)");
        require(std::uint64_t{ws[2]} == std::uint64_t{nt} * (kt / 2U), "w_down page count P must equal H * I / 2048");

        const OutLayoutInfo out_info = inspect_out_layout(out, nt);

        require(!buffers_overlap(out, h), "out must not alias h");
        require(!buffers_overlap(out, w), "out must not alias w_down");
        require(!buffers_overlap(out, idx), "out must not alias idx");

        if (args.live_rows_table.has_value()) {
            const Tensor& lt = *args.live_rows_table;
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
        const ExpertDownConfig cfg{.m_live = attrs.m_live};
        const ExpertDownPlan p = plan_expert_down(g, k, n, dev_info, cfg, out_info.is_l1_sharded);
        const std::uint32_t idx_page_bytes = static_cast<std::uint32_t>(idx.buffer()->aligned_page_size());
        const auto cb_layout =
            detail::expert_down_cb_layout(p.kb, p.g, idx_page_bytes, p.ring_w_slots, p.ring_a_slots, p.ring_h_slots);
        require(cb_layout.total() <= dev_info.l1_available_bytes, "circular buffers exceed available L1");
    }

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            auto* dev = args.h.device();
            const DenseStreamDeviceInfo dev_info = dense_stream_device_info(*dev);
            const std::uint32_t g = args.h.logical_shape()[1];
            const std::uint32_t k = args.h.logical_shape()[3];
            const std::uint32_t n = out.logical_shape()[3];
            const std::uint32_t nt = n / detail::kExpertDownTile;
            const OutLayoutInfo out_info = inspect_out_layout(out, nt);
            const ExpertDownConfig cfg{.m_live = attrs.m_live};
            const ExpertDownPlan p = plan_expert_down(g, k, n, dev_info, cfg, out_info.is_l1_sharded);

            const std::uint32_t idx_page_bytes = static_cast<std::uint32_t>(args.idx.buffer()->aligned_page_size());
            const bool has_live_rows = args.live_rows_table.has_value();
            const std::uint32_t live_page_bytes =
                has_live_rows ? static_cast<std::uint32_t>(args.live_rows_table->buffer()->aligned_page_size()) : 4U;

            const auto cb = detail::expert_down_cb_layout(
                p.kb, p.g, idx_page_bytes, p.ring_w_slots, p.ring_a_slots, p.ring_h_slots);
            const CoreRangeSet& worker_crs = p.worker_grid;

            constexpr std::uint32_t cb_w = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_s = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_a = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_page_stg = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_h_stg = tt::CBIndex::c_4;
            constexpr std::uint32_t cb_idx_r = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_idx_w = tt::CBIndex::c_6;
            constexpr std::uint32_t cb_meta = tt::CBIndex::c_7;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;
            constexpr std::uint32_t cb_dec = tt::CBIndex::c_24;
            constexpr std::uint32_t cb_acc = tt::CBIndex::c_25;
            constexpr std::uint32_t cb_y = tt::CBIndex::c_26;

            constexpr std::uint32_t sem_ready_0 = 0;
            constexpr std::uint32_t sem_ready_1 = 1;
            constexpr std::uint32_t sem_valid = 2;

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
            add_cb(cb_w, tt::DataFormat::Bfp4_b, cb.w, detail::kExpertDownCodeTileBytes);
            add_cb(cb_s, tt::DataFormat::Float16_b, cb.s, detail::kExpertDownBf16TileBytes);
            add_cb(cb_a, tt::DataFormat::Float16_b, cb.a, detail::kExpertDownBf16TileBytes);
            add_cb(cb_page_stg, tt::DataFormat::UInt32, cb.page_stg, cb.page_stg);
            add_cb(cb_h_stg, tt::DataFormat::UInt32, cb.h_stg, cb.h_stg);
            add_cb(cb_idx_r, tt::DataFormat::UInt32, cb.idx_r, cb.idx_r);
            add_cb(cb_idx_w, tt::DataFormat::UInt32, cb.idx_w, cb.idx_w);
            add_cb(cb_meta, tt::DataFormat::UInt32, cb.meta, cb.meta);
            add_cb(cb_out, tt::DataFormat::Float32, cb.out, detail::kExpertDownFp32TileBytes);
            add_cb(cb_dec, tt::DataFormat::Float16_b, cb.dec, detail::kExpertDownBf16TileBytes);
            add_cb(cb_acc, tt::DataFormat::Float32, cb.acc, detail::kExpertDownFp32TileBytes);
            add_cb(cb_y, tt::DataFormat::Float32, cb.y, detail::kExpertDownFp32TileBytes);

            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_ready_0, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_ready_1, .core_ranges = worker_crs, .initial_value = 0});
            desc.semaphores.push_back(
                SemaphoreDescriptor{.id = sem_valid, .core_ranges = worker_crs, .initial_value = 0});

            std::vector<CoreCoord> phys;
            phys.reserve(p.total_cores);
            for (const CoreCoord& c : p.cores) {
                phys.push_back(dev->worker_core_from_logical_core(c));
            }
            const auto tree = build_fanout_tree(p.total_cores);

            Buffer* h_buf = args.h.buffer();
            Buffer* w_buf = args.w_down.buffer();
            Buffer* idx_buf = args.idx.buffer();
            Buffer* out_buf = out.buffer();
            Buffer* live_buf = has_live_rows ? args.live_rows_table->buffer() : idx_buf;

            const std::uint32_t w_page_bytes = static_cast<std::uint32_t>(w_buf->aligned_page_size());
            const bool fast_dram_8b = (dev_info.banks == 8U) && (w_page_bytes == kExpertDownCodedPageBytes);

            // NCRISC (NOC_0): Coded Form weight reader + 512 B code split + BF16 S^T scale tile builder.
            KernelDescriptor reader;
            reader.kernel_source = expert_down_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = worker_crs;
            reader.compile_time_args = {
                cb_w,
                cb_s,
                cb_page_stg,
                cb_idx_r,
                p.g,
                p.kt,
                p.kb,
                p.nso,
                p.slot_pages,
                idx_page_bytes,
                w_page_bytes,
                fast_dram_8b ? 1U : 0U,
            };
            TensorAccessorArgs(*w_buf).append_to(reader.compile_time_args);
            TensorAccessorArgs(*idx_buf).append_to(reader.compile_time_args);
            reader.emplace_common_runtime_args({w_buf, idx_buf});
            reader.config = ReaderConfigDescriptor{};

            // BRISC (NOC_1): idx/live_rows read, 2-level h fanout, PK=2 cb_a builder, FP32 output writeback.
            KernelDescriptor writer;
            writer.kernel_source = expert_down_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = worker_crs;
            writer.compile_time_args = {
                cb_a,
                cb_out,
                cb_h_stg,
                cb_idx_w,
                cb_meta,
                p.g,
                p.kt,
                p.nt,
                p.kb,
                p.nso,
                p.ring_a_slots,
                p.ring_h_slots,
                p.total_cores,
                p.max_cols_per_core,
                p.m_live,
                has_live_rows ? 1U : 0U,
                idx_page_bytes,
                live_page_bytes,
                static_cast<std::uint32_t>(phys[0].x),
                static_cast<std::uint32_t>(phys[0].y),
                sem_ready_0,
                sem_ready_1,
                sem_valid,
                out_info.is_l1_sharded ? 1U : 0U,
                out_info.is_l1_sharded ? out_info.shard_tiles : 1U,
                static_cast<std::uint32_t>(out_info.shard_cores.size()),
            };
            TensorAccessorArgs(*h_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*idx_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(out_info.is_l1_sharded ? *h_buf : *out_buf).append_to(writer.compile_time_args);
            TensorAccessorArgs(*live_buf).append_to(writer.compile_time_args);
            for (const CoreCoord& c : out_info.shard_cores) {
                writer.compile_time_args.push_back(pack_xy(dev->worker_core_from_logical_core(c)));
            }
            writer.emplace_common_runtime_args({h_buf, idx_buf, out_buf, live_buf});
            writer.config = WriterConfigDescriptor{};

            // TRISC: forced-exp + SFPLOADMACRO LUT D2, swapped HiFi2 matmul, E8M0 scale apply, transpose_dest,
            // subvec_transp column sums, strict ascending FP32 accumulation from +0.0f.
            KernelDescriptor compute;
            compute.kernel_source = expert_down_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = worker_crs;
            compute.compile_time_args = {
                cb_w,
                cb_s,
                cb_a,
                cb_dec,
                cb_acc,
                cb_y,
                cb_out,
                cb_meta,
                p.kt,
                p.kb,
                p.nso,
            };
            ComputeConfigDescriptor cc{
                .math_fidelity = MathFidelity::HiFi2,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false,
            };
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_acc] = UnpackToDestMode::UnpackToDestFp32;
            cc.unpack_to_dest_mode[cb_y] = UnpackToDestMode::UnpackToDestFp32;
            compute.config = cc;

            for (std::uint32_t cid = 0U; cid < p.total_cores; ++cid) {
                const CoreCoord& c = p.cores[cid];
                reader.emplace_runtime_args(
                    c, {cid, p.core_col_start[cid], p.core_col_count[cid], p.core_bank_phase[cid]});

                std::vector<std::variant<std::uint32_t, Buffer*>> w_args;
                w_args.reserve(4U + tree[cid].size());
                w_args.emplace_back(cid);
                w_args.emplace_back(p.core_col_start[cid]);
                w_args.emplace_back(p.core_col_count[cid]);
                w_args.emplace_back(static_cast<std::uint32_t>(tree[cid].size()));
                for (const std::uint32_t dst_id : tree[cid]) {
                    w_args.emplace_back(pack_xy(phys[dst_id]));
                }
                writer.emplace_runtime_args(c, w_args);
                compute.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{p.core_col_count[cid]});
            }

            desc.kernels = {std::move(reader), std::move(writer), std::move(compute)};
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

}  // namespace

void expert_down(
    const ttnn::Tensor& h,
    const ttnn::Tensor& w_down,
    const ttnn::Tensor& idx,
    const ttnn::Tensor& out,
    const ExpertDownConfig& cfg,
    std::optional<ttnn::Tensor> live_rows_table) {
    ExpertDownDeviceOperation::operation_attributes_t attrs{
        .m_live = cfg.m_live,
    };
    ExpertDownDeviceOperation::tensor_args_t args{
        .h = h,
        .w_down = w_down,
        .idx = idx,
        .out = out,
        .live_rows_table = std::move(live_rows_table),
    };
    ExpertDownDeviceOperation::validate_args(attrs, args);
    ttnn::device_operation::launch<ExpertDownDeviceOperation>(attrs, args);
}

}  // namespace ttiom::ops
