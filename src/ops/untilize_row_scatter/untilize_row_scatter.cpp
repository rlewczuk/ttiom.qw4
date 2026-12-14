// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/untilize_row_scatter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/untilize_row_scatter/untilize_row_scatter_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t tile_side = 32;
constexpr std::uint32_t fp32_tile_bytes = 4096;
// Tuned on opbench (W = 2,048): 8-tile (1,024 B) double-buffered cb_out overlaps pack_untilize with DRAM scatter
// best (417 GB/s at R = 4,096 vs 415 at 16, 398 at 32, 372 at single-buffered 64, 403 at 4).
constexpr std::uint32_t max_full_ct = 8;
constexpr std::size_t l1_scratch_budget = std::size_t{512} * 1024;
constexpr std::uint32_t reader_kernel = 0;
constexpr std::uint32_t writer_kernel = 1;

std::uint32_t noc_alignment() { return std::max(hal::get_dram_alignment(), hal::get_l1_alignment()); }

std::size_t round_up(std::size_t n, std::size_t a) { return (n + a - 1) / a * a; }

CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

std::uint32_t choose_strips(std::uint32_t ht, std::uint32_t wt, std::uint32_t max_cores) {
    if (ht >= max_cores || wt < 4) {
        return 1;
    }
    std::uint32_t s = 1;
    while (s * 2 <= wt && wt % (s * 2) == 0 && (wt / (s * 2)) >= 4 && ht * (s * 2) <= max_cores) {
        s *= 2;
    }
    return s;
}

std::uint32_t gcd_le(std::uint32_t n, std::uint32_t cap) {
    for (std::uint32_t d = std::min(n, cap); d >= 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

struct CoreWork {
    CoreCoord core;
    std::uint32_t start = 0;
    std::uint32_t count = 0;
};

struct Plan {
    std::uint32_t ht = 0;
    std::uint32_t wt = 0;
    std::uint32_t strips = 1;
    std::uint32_t strip_tiles = 0;
    std::uint32_t block_ct = 1;
    std::uint32_t full_ct = 1;
    std::uint32_t out_bufs = 2;
    std::size_t ids_cb_bytes = 0;
    std::size_t total_l1_bytes = 0;
    CoreRangeSet cores;
    std::vector<CoreWork> work;
};

Plan make_plan(const Tensor& src, const Tensor& rows) {
    const CoreCoord grid = src.device()->compute_with_storage_grid_size();
    const std::uint32_t max_cores = grid.x * grid.y;
    const std::uint32_t ht = src.logical_shape()[-2] / tile_side;
    const std::uint32_t wt = src.logical_shape()[-1] / tile_side;
    const std::uint32_t strips = choose_strips(ht, wt, max_cores);
    const std::uint32_t strip_tiles = wt / strips;
    const std::uint32_t block_ct = gcd_le(strip_tiles, 4);
    const std::uint32_t total_work = ht * strips;

    const auto [num_cores, cores, group1, group2, per_core1, per_core2] = split_work_to_cores(grid, total_work);
    const std::size_t align = noc_alignment();
    const std::size_t ids_align = rows.buffer()->alignment();

    Plan p;
    p.ht = ht;
    p.wt = wt;
    p.strips = strips;
    p.strip_tiles = strip_tiles;
    p.block_ct = block_ct;
    p.cores = cores;
    p.work.reserve(num_cores);

    std::size_t max_ids_read = 0;
    for (std::uint32_t i = 0, done = 0; i < num_cores; ++i) {
        const CoreCoord core = core_at(i, grid);
        const std::uint32_t n = group1.contains(core) ? per_core1 : per_core2;
        p.work.push_back({core, done, n});
        const std::uint32_t tr_first = done / strips;
        const std::uint32_t tr_last = (done + n - 1) / strips;
        const std::size_t r_start = std::size_t{tr_first} * tile_side;
        const std::size_t r_end = std::size_t{tr_last + 1} * tile_side;
        const std::size_t first = r_start & ~(ids_align / 4 - 1);
        const std::size_t read_bytes = round_up((r_end - first) * 4, ids_align);
        max_ids_read = std::max(max_ids_read, read_bytes);
        done += n;
    }

    p.ids_cb_bytes = round_up(max_ids_read, align) + align;
    const std::size_t cb_in_bytes = std::size_t{2} * block_ct * fp32_tile_bytes;
    const std::size_t fixed = cb_in_bytes + p.ids_cb_bytes;
    const std::size_t room = l1_scratch_budget > fixed ? l1_scratch_budget - fixed : 0;

    // Largest full_ct <= max_full_ct (a multiple of block_ct dividing strip_tiles) fitting double-buffered cb_out;
    // fall back to single-buffered only if even double-buffered block_ct does not fit.
    std::uint32_t best_full = 0;
    for (std::uint32_t f = std::min(strip_tiles, max_full_ct) / block_ct * block_ct; f >= block_ct; f -= block_ct) {
        if (strip_tiles % f == 0 && std::size_t{2} * f * fp32_tile_bytes <= room) {
            best_full = f;
            break;
        }
    }
    if (best_full > 0) {
        p.out_bufs = 2;
        p.full_ct = best_full;
    } else {
        p.out_bufs = 1;
        p.full_ct = block_ct;
        for (std::uint32_t f = strip_tiles; f >= block_ct; f -= block_ct) {
            if (strip_tiles % f == 0 && std::size_t{f} * fp32_tile_bytes <= room) {
                p.full_ct = f;
                break;
            }
        }
    }

    p.total_l1_bytes = fixed + std::size_t{p.out_bufs} * p.full_ct * fp32_tile_bytes;
    return p;
}

struct UntilizeRowScatterDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t row_offset = 0;
    };
    struct tensor_args_t {
        const Tensor& src;
        const Tensor& rows;
        std::optional<Tensor> dst;  // preallocated by the caller, written in place
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            Buffer* src = args.src.buffer();
            Buffer* rows = args.rows.buffer();
            Buffer* dst = out.buffer();
            const Plan p = make_plan(args.src, args.rows);

            constexpr std::uint32_t cb_in = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_ids = tt::CBIndex::c_2;

            ProgramDescriptor desc;
            desc.cbs.push_back(CBDescriptor{
                .total_size = 2 * p.block_ct * fp32_tile_bytes,
                .core_ranges = p.cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_in),
                    .data_format = tt::DataFormat::Float32,
                    .page_size = fp32_tile_bytes,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });
            desc.cbs.push_back(CBDescriptor{
                .total_size = p.out_bufs * p.full_ct * fp32_tile_bytes,
                .core_ranges = p.cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_out),
                    .data_format = tt::DataFormat::Float32,
                    .page_size = fp32_tile_bytes,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });
            desc.cbs.push_back(CBDescriptor{
                .total_size = static_cast<std::uint32_t>(p.ids_cb_bytes),
                .core_ranges = p.cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_ids),
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = static_cast<std::uint32_t>(p.ids_cb_bytes),
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            const std::uint32_t align = noc_alignment();
            const std::uint32_t ids_align = rows->alignment();
            const std::uint32_t num_dst_rows = out.logical_shape()[-2];

            KernelDescriptor reader;
            reader.kernel_source = untilize_row_scatter_kernels::reader;
            reader.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            reader.core_ranges = p.cores;
            reader.compile_time_args = {
                cb_in, cb_ids, p.wt, p.strips, p.strip_tiles, p.block_ct, align, ids_align, num_dst_rows};
            TensorAccessorArgs(*rows).append_to(reader.compile_time_args);
            TensorAccessorArgs(*src).append_to(reader.compile_time_args);
            reader.config = ReaderConfigDescriptor{};

            KernelDescriptor writer;
            writer.kernel_source = untilize_row_scatter_kernels::writer;
            writer.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            writer.core_ranges = p.cores;
            writer.compile_time_args = {
                cb_out, cb_ids, p.strips, p.strip_tiles, p.full_ct, align, ids_align, num_dst_rows};
            TensorAccessorArgs(*dst).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            KernelDescriptor compute;
            compute.kernel_source = untilize_row_scatter_kernels::compute;
            compute.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            compute.core_ranges = p.cores;
            compute.compile_time_args = {cb_in, cb_out, p.block_ct, p.full_ct, p.strip_tiles / p.full_ct};
            ComputeConfigDescriptor::UnpackToDestModes to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            to_dest[cb_in] = UnpackToDestMode::UnpackToDestFp32;
            compute.config = ComputeConfigDescriptor{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = std::move(to_dest),
                .math_approx_mode = false};

            for (const CoreWork& c : p.work) {
                reader.emplace_runtime_args(c.core, {src, rows, c.start, c.count, attrs.row_offset});
                writer.emplace_runtime_args(c.core, {dst, c.start, c.count, attrs.row_offset});
                compute.runtime_args.emplace_back(c.core, KernelDescriptor::CoreRuntimeArgs{c.count});
            }

            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }

        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            const std::uint32_t src = args.src.buffer()->address();
            const std::uint32_t rows = args.rows.buffer()->address();
            const std::uint32_t dst = out.buffer()->address();
            const CoreCoord grid = args.src.device()->compute_with_storage_grid_size();
            const std::uint32_t ht = args.src.logical_shape()[-2] / tile_side;
            const std::uint32_t wt = args.src.logical_shape()[-1] / tile_side;
            const std::uint32_t max_cores = grid.x * grid.y;
            const std::uint32_t total_work = ht * choose_strips(ht, wt, max_cores);
            const std::uint32_t num_cores = std::min(total_work, max_cores);
            for (std::uint32_t i = 0; i < num_cores; ++i) {
                const CoreCoord core = core_at(i, grid);
                auto& r = GetRuntimeArgs(program, reader_kernel, core);
                r[0] = src;
                r[1] = rows;
                r[4] = attrs.row_offset;
                auto& w = GetRuntimeArgs(program, writer_kernel, core);
                w[0] = dst;
                w[3] = attrs.row_offset;
            }
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& dst_of(const tensor_args_t& args) {
        TT_FATAL(args.dst.has_value(), "untilize_row_scatter: the dst tensor is missing");
        return *args.dst;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            args.src.tensor_spec(), args.rows.tensor_spec(), dst_of(args).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t& args) {
        const Tensor& src = args.src;
        const Tensor& rows = args.rows;
        const Tensor& dst = dst_of(args);
        for (const auto& [name, t] : {std::pair{"src", &src}, std::pair{"rows", &rows}, std::pair{"dst", &dst}}) {
            TT_FATAL(
                t->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                "untilize_row_scatter: {} is not interleaved",
                name);
        }
        TT_FATAL(src.layout() == Layout::TILE, "untilize_row_scatter: src is not in TILE layout");
        TT_FATAL(dst.layout() == Layout::ROW_MAJOR, "untilize_row_scatter: dst is not in ROW_MAJOR layout");
        TT_FATAL(rows.layout() == Layout::ROW_MAJOR, "untilize_row_scatter: rows is not in ROW_MAJOR layout");
        TT_FATAL(src.dtype() == DataType::FLOAT32, "untilize_row_scatter: src is {}, not FLOAT32", src.dtype());
        TT_FATAL(dst.dtype() == DataType::FLOAT32, "untilize_row_scatter: dst is {}, not FLOAT32", dst.dtype());
        TT_FATAL(rows.dtype() == DataType::UINT32, "untilize_row_scatter: rows is {}, not UINT32", rows.dtype());
        const Tile tile = src.tensor_spec().tile();
        TT_FATAL(
            tile.get_height() == tile_side && tile.get_width() == tile_side && tile.get_face_shape()[0] == 16 &&
                tile.get_face_shape()[1] == 16 && src.buffer()->page_size() == fp32_tile_bytes,
            "untilize_row_scatter: src's tiles are not 32 x 32 fp32 tiles of 16 x 16 faces");
        const auto& s = src.logical_shape();
        const auto& d = dst.logical_shape();
        TT_FATAL(
            s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] >= tile_side && s[2] % tile_side == 0 &&
                s[3] >= tile_side && s[3] % tile_side == 0,
            "untilize_row_scatter: src has shape {}, not [1, 1, R, W] with R and W positive multiples of 32",
            s);
        TT_FATAL(
            d.rank() == 4 && d[0] == 1 && d[1] == 1 && d[2] >= 1 && d[3] == s[3],
            "untilize_row_scatter: dst has shape {}, not [1, 1, T, {}] with T >= 1",
            d,
            s[3]);
        TT_FATAL(
            rows.logical_shape().rank() == 1 && rows.logical_shape()[0] == s[2],
            "untilize_row_scatter: rows has shape {}, not [{}]",
            rows.logical_shape(),
            s[2]);
        TT_FATAL(src.memory_config().buffer_type() == BufferType::DRAM, "untilize_row_scatter: src is not in DRAM");
        TT_FATAL(dst.memory_config().buffer_type() == BufferType::DRAM, "untilize_row_scatter: dst is not in DRAM");
        TT_FATAL(
            src.device() == rows.device() && src.device() == dst.device(),
            "untilize_row_scatter: the tensors are on two devices");
        TT_FATAL(src.buffer() != dst.buffer(), "untilize_row_scatter: src and dst alias the same buffer");
        const Plan p = make_plan(src, rows);
        TT_FATAL(
            p.total_l1_bytes <= l1_scratch_budget,
            "untilize_row_scatter: L1 scratch of {} bytes per core is over {} bytes",
            p.total_l1_bytes,
            l1_scratch_budget);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return dst_of(args).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return dst_of(args);
    }
};

}  // namespace

void untilize_row_scatter(
    const ttnn::Tensor& src, const ttnn::Tensor& rows, const ttnn::Tensor& dst, std::uint32_t row_offset) {
    ttnn::device_operation::launch<UntilizeRowScatterDeviceOperation>(
        UntilizeRowScatterDeviceOperation::operation_attributes_t{row_offset},
        UntilizeRowScatterDeviceOperation::tensor_args_t{src, rows, dst});
}

}  // namespace ttiom::ops
