// SPDX-License-Identifier: Apache-2.0
//
// qsa_attention_groups: direct 4-token group-ID BFP8_b sparse GQA attention (Change Class: Exact to
// qsa_index_list + qsa_attention). Directly reuses EXP-QSA-GATHER's winning Path A host op and dataflow_groups kernel
// (ttic/perf/experiments/261219-EXP-QSA-GATHER/src/ops/qsa_attention_groups/) paired with qsa_attention's partition
// (128-entry pieces, fan-in-3 combine tree) and compute kernel verbatim.

#include "ttiom/ops/qsa_attention.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/qsa_attention/partition.hpp"
#include "ops/qsa_attention/qsa_attention_kernel_sources.hpp"
#include "ttiom/ops/qsa_index_list.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t kTile = 32;
constexpr std::uint32_t kDecodeRows = 32;
constexpr std::uint32_t kQHeads = 16;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kHeadDim = 256;
constexpr std::uint32_t kDt = kHeadDim / kTile;
constexpr std::uint32_t kF32Tile = 4096;
constexpr std::uint32_t kPartTiles = 10;  // m, l, o 0..7
constexpr std::uint32_t kRecordBytes = 4 * kF32Tile;
constexpr std::uint32_t kBounceBytes = 69632;  // 8 unique tile-rows x 8 d-tiles x 1,088 B = 69,632 B (64-B aligned)
constexpr std::uint32_t kStageBytes = 16384;   // 2 out tiles (bf16 twice for 32-B parity)
constexpr std::uint32_t kDramBanks = 8;

std::uint32_t ceil64(std::uint32_t x) { return (x + 63U) & ~63U; }

std::string shape_str(const ttnn::Shape& s) {
    std::string r = "[";
    for (std::int32_t i = 0; std::cmp_less(i, s.rank()); ++i) {
        r += (i != 0 ? ", " : "") + std::to_string(s[i]);
    }
    return r + "]";
}

enum Cb : std::uint32_t {
    cb_ctrl = 0,
    cb_task,
    cb_q,
    cb_mask,
    cb_k,
    cb_v,
    cb_scaler,
    cb_s,
    cb_sr,
    cb_m,
    cb_p,
    cb_part,
    cb_min,
    cb_acc,
    cb_node,
    cb_out,
    cb_scratch0,
    cb_scratch1,
    cb_pool,
    cb_stack,
    cb_first,
    cb_vjob,
    cb_lfirst,
    cb_lmin,
};

struct Plan {
    std::uint32_t rows = 0, picks_width = 0, list_len = 0, seq = 0;
    bool q_fp32 = false, has_live_rows = false;
    std::uint32_t picks_page = 0, tails_page = 0, live_page = 0;
    detail::QsaPartition part{};
    std::uint32_t top_level = 0;
    std::uint32_t task_bytes = 0;
    std::uint32_t picks_bytes = 0;
};

struct CbSize {
    Cb id;
    tt::DataFormat format;
    std::uint32_t page, pages;
};

std::vector<CbSize> cb_sizes(const Plan& p) {
    using F = tt::DataFormat;
    const F qf = p.q_fp32 ? F::Float32 : F::Float16_b;
    const std::uint32_t qt = tt::tile_size(qf);
    const std::uint32_t kt = tt::tile_size(F::Bfp8_b);
    const std::uint32_t chunks = p.part.piece_entries / kTile;
    const std::uint32_t q = p.part.pool_depth;
    const bool u0 = (p.part.unit_level == 0);
    // Scratch0 (role 0): [picks_bytes | tails 64 | live 64 | 2 x bounce] + 64 alignment
    const std::uint32_t scr0 = p.picks_bytes + 64 + 64 + (2 * kBounceBytes) + 64;
    // Scratch1 (role 1): [2 x bounce | stage | zero 64] + 64 alignment
    const std::uint32_t scr1 = (2 * kBounceBytes) + kStageBytes + 64 + 64;
    return {
        {cb_ctrl, F::UInt32, 64, 32},
        {cb_task, F::UInt32, 64, 32},
        {cb_q, qf, qt, kDt},
        {cb_mask, F::Float32, kF32Tile, 2},
        {cb_k, F::Bfp8_b, kt, std::max<std::uint32_t>(chunks, 2) * kDt},
        {cb_v, F::Bfp8_b, kt, std::max<std::uint32_t>(chunks, 2) * kDt},
        {cb_scaler, F::Float16_b, tt::tile_size(F::Float16_b), 1},
        {cb_s, F::Float32, kF32Tile, chunks},
        {cb_sr, F::Float32, kF32Tile, chunks},
        {cb_m, F::Float32, kF32Tile, 1},
        {cb_p, qf, qt, chunks},
        {cb_part, F::Float32, kF32Tile, kPartTiles},
        {cb_min, F::Float32, kF32Tile, 8},
        {cb_acc, F::Float32, kF32Tile, 1},
        {cb_node, F::Float32, kF32Tile, 4},
        {cb_out, qf, qt, 2},
        {cb_scratch0, F::UInt32, scr0, 1},
        {cb_scratch1, F::UInt32, scr1, 1},
        {cb_pool, F::UInt32, ceil64(16 * q) + (q * kRecordBytes) + 64, 1},
        {cb_stack, F::UInt32, (std::max<std::uint32_t>(p.part.unit_level, 1) * kRecordBytes) + 64, 1},
        {cb_first, F::Float32, kF32Tile, u0 ? 4U : 8U},
        {cb_vjob, F::UInt32, p.task_bytes, 3},
        {cb_lfirst, F::Float32, kF32Tile, u0 ? 4U : 8U},
        {cb_lmin, F::Float32, kF32Tile, u0 ? 1U : 8U},
    };
}

std::uint64_t l1_bytes(const Plan& p) {
    std::uint64_t total = 0;
    for (const CbSize& c : cb_sizes(p)) {
        total += std::uint64_t{c.page} * c.pages;
    }
    return total;
}

std::uint64_t l1_free(const Tensor& q) {
    auto* dev = q.device();
    const std::uint64_t base = dev->allocator()->get_base_allocator_addr(HalMemType::L1);
    const std::uint64_t top =
        dev->lowest_occupied_compute_l1_address().value_or(base + dev->allocator()->get_bank_size(BufferType::L1));
    return top > base ? top - base : 0;
}

Plan plan_of(
    const Tensor& q,
    const Tensor& k,
    const Tensor& picks,
    const Tensor& list_tails,
    const std::optional<Tensor>& live_rows_table) {
    Plan p;
    p.rows = q.logical_shape()[2];
    p.picks_width = picks.logical_shape()[3];
    p.list_len = (4 * p.picks_width) + 4;
    p.seq = k.logical_shape()[2];
    p.q_fp32 = q.dtype() == DataType::FLOAT32;
    p.has_live_rows = live_rows_table.has_value();
    p.picks_page = static_cast<std::uint32_t>(picks.buffer()->aligned_page_size());
    p.tails_page = static_cast<std::uint32_t>(list_tails.buffer()->aligned_page_size());
    p.live_page = p.has_live_rows ? static_cast<std::uint32_t>(live_rows_table->buffer()->aligned_page_size()) : 64;
    const CoreCoord grid = q.device()->compute_with_storage_grid_size();
    p.part = detail::qsa_partition(
        p.rows,
        p.list_len,
        detail::kQsaPieceEntries,
        detail::kQsaCombineFanIn,
        static_cast<std::uint32_t>(grid.x),
        static_cast<std::uint32_t>(grid.y));
    p.top_level = detail::qsa_tree_depth(p.part.pieces_per_row, detail::kQsaCombineFanIn);
    p.picks_bytes = ceil64(p.picks_width * 4);
    p.task_bytes = 64 + ceil64((detail::kQsaPieceEntries / 4) * 4);
    return p;
}

struct QsaAttentionGroupsDeviceOperation {
    struct operation_attributes_t {
        float scale = 0.0F;
        bool has_live_rows = false;
    };
    struct tensor_args_t {
        const Tensor& q;
        const Tensor& k;
        const Tensor& v;
        const Tensor& picks;
        const Tensor& list_tails;
        std::optional<Tensor> live_rows_table;
        std::optional<Tensor> out;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            const Plan p = plan_of(args.q, args.k, args.picks, args.list_tails, args.live_rows_table);
            auto* dev = args.q.device();
            const std::uint32_t cores = p.part.cores;
            std::vector<std::uint32_t> xy;
            xy.reserve(cores);
            for (std::uint32_t i = 0; i < cores; ++i) {
                const CoreCoord v = dev->worker_core_from_logical_core({p.part.core_x(i), p.part.core_y(i)});
                xy.push_back(static_cast<std::uint32_t>(v.x) | (static_cast<std::uint32_t>(v.y) << 16));
            }
            const CoreRangeSet all =
                num_cores_to_corerangeset(cores, dev->compute_with_storage_grid_size(), /*row_wise=*/false);

            ProgramDescriptor desc;
            for (const CbSize& c : cb_sizes(p)) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = c.page * c.pages,
                    .core_ranges = all,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(c.id),
                        .data_format = c.format,
                        .page_size = c.page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            }
            constexpr std::uint32_t sem_published = 0, sem_written = 1;
            for (std::uint32_t id = 0; id < 8; ++id) {
                desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_ranges = all, .initial_value = 0});
            }

            const auto make_kernel = [&](const char* source) {
                KernelDescriptor k;
                k.kernel_source = source;
                k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                k.core_ranges = all;
                return k;
            };
            Buffer* live_buf =
                args.live_rows_table.has_value() ? args.live_rows_table->buffer() : args.list_tails.buffer();
            const auto dataflow = [&](std::uint32_t role) {
                KernelDescriptor k = make_kernel(qsa_attention_kernels::dataflow_groups);
                k.compile_time_args = {
                    role,
                    p.rows,
                    p.picks_width,
                    p.part.piece_entries,
                    p.part.fan_in,
                    p.part.unit_level,
                    p.part.unit_pieces,
                    p.part.slots_per_row,
                    cores,
                    p.part.pool_depth,
                    p.top_level,
                    p.seq,
                    p.q_fp32 ? 1U : 0U,
                    p.has_live_rows ? 1U : 0U,
                    cb_ctrl,
                    cb_task,
                    cb_q,
                    cb_mask,
                    cb_k,
                    cb_v,
                    cb_scaler,
                    cb_part,
                    cb_min,
                    cb_node,
                    cb_out,
                    role == 0 ? cb_scratch0 : cb_scratch1,
                    cb_pool,
                    cb_stack,
                    sem_published,
                    sem_written,
                    p.picks_page,
                    p.tails_page,
                    p.live_page,
                    cb_first,
                    kBounceBytes,
                    kStageBytes,
                    cb_vjob,
                    cb_lfirst,
                    cb_lmin};
                TensorAccessorArgs(*args.q.buffer()).append_to(k.compile_time_args);
                TensorAccessorArgs(*args.k.buffer()).append_to(k.compile_time_args);
                TensorAccessorArgs(*args.v.buffer()).append_to(k.compile_time_args);
                TensorAccessorArgs(*args.picks.buffer()).append_to(k.compile_time_args);
                TensorAccessorArgs(*args.list_tails.buffer()).append_to(k.compile_time_args);
                TensorAccessorArgs(*out.buffer()).append_to(k.compile_time_args);
                TensorAccessorArgs(*live_buf).append_to(k.compile_time_args);
                k.common_runtime_args = xy;
                if (role == 0) {
                    k.config = ReaderConfigDescriptor{};
                } else {
                    k.config = WriterConfigDescriptor{};
                }
                for (std::uint32_t i = 0; i < cores; ++i) {
                    k.emplace_runtime_args(
                        CoreCoord{p.part.core_x(i), p.part.core_y(i)},
                        {args.q.buffer(),
                         args.k.buffer(),
                         args.v.buffer(),
                         args.picks.buffer(),
                         args.list_tails.buffer(),
                         out.buffer(),
                         live_buf,
                         i});
                }
                return k;
            };

            // Reuse qsa_attention's exact compute kernel for bitwise output identity.
            KernelDescriptor compute = make_kernel(qsa_attention_kernels::compute);
            compute.compile_time_args = {
                cb_ctrl,
                cb_q,
                cb_mask,
                cb_k,
                cb_v,
                cb_scaler,
                cb_s,
                cb_sr,
                cb_m,
                cb_p,
                cb_part,
                cb_min,
                cb_acc,
                cb_node,
                cb_out,
                std::bit_cast<std::uint32_t>(attrs.scale),
                p.q_fp32 ? 1U : 0U,
                cb_first,
                p.part.piece_entries / kTile,
                cb_lfirst,
                cb_lmin};
            ComputeConfigDescriptor cc{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .dst_full_sync_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            for (const Cb c : {cb_s, cb_m, cb_min, cb_first, cb_acc, cb_lfirst, cb_lmin}) {
                cc.unpack_to_dest_mode[c] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = cc;

            desc.kernels.push_back(dataflow(0));
            desc.kernels.push_back(dataflow(1));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& out_of(const tensor_args_t& args) {
        TT_FATAL(args.out.has_value(), "qsa_attention_groups: the out tensor is missing");
        return *args.out;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            std::bit_cast<std::uint32_t>(attrs.scale),
            attrs.has_live_rows ? 1U : 0U,
            args.q.tensor_spec(),
            args.k.tensor_spec(),
            args.v.tensor_spec(),
            args.picks.tensor_spec(),
            args.list_tails.tensor_spec(),
            args.live_rows_table.has_value() ? args.live_rows_table->tensor_spec() : args.list_tails.tensor_spec(),
            out_of(args).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args);
    }
};

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("qsa_attention_groups: " + what);
    }
}

void validate(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& picks,
    const Tensor& list_tails,
    const Tensor& out,
    const std::optional<Tensor>& live_rows_table) {
    struct Named {
        const char* name;
        const Tensor* t;
    };
    const Named tensors[] = {
        {"q", &q}, {"k", &k}, {"v", &v}, {"picks", &picks}, {"list_tails", &list_tails}, {"out", &out}};
    for (const Named& n : tensors) {
        require(n.t->storage_type() == ttnn::StorageType::DEVICE, std::string(n.name) + " is not on the device");
    }
    if (live_rows_table.has_value()) {
        require(live_rows_table->storage_type() == ttnn::StorageType::DEVICE, "live_rows_table is not on the device");
    }
    for (const Named& n : tensors) {
        const std::string name = n.name;
        require(n.t->device() == q.device(), name + " is on another device");
        if (name != "out") {
            require(n.t->buffer() != out.buffer(), "out and " + name + " are the same buffer");
        }
    }
    if (live_rows_table.has_value()) {
        require(live_rows_table->device() == q.device(), "live_rows_table is on another device");
        require(live_rows_table->buffer() != out.buffer(), "out and live_rows_table are the same buffer");
    }
    for (const Named& n : tensors) {
        const std::string name = n.name;
        require(n.t->logical_shape().rank() == 4, name + " is not of rank 4");
        require(n.t->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED, name + " is not interleaved");
        const BufferType mem = n.t->memory_config().buffer_type();
        if (name == "k" || name == "v") {
            require(mem == BufferType::DRAM, name + " is not in DRAM");
        } else {
            require(mem == BufferType::DRAM || mem == BufferType::L1, name + " is not in DRAM or L1");
        }
    }
    const auto& qs = q.logical_shape();
    const auto& ks = k.logical_shape();
    const auto& ps = picks.logical_shape();
    const auto& ts = list_tails.logical_shape();
    const auto& os = out.logical_shape();
    require(q.dtype() == DataType::BFLOAT16 || q.dtype() == DataType::FLOAT32, "q is not BFLOAT16 or FLOAT32");
    require(q.layout() == Layout::TILE, "q is not in TILE layout");
    require(
        qs[0] == 1 && qs[1] == kQHeads && qs[2] == kDecodeRows && qs[3] == kHeadDim,
        "q " + shape_str(qs) + " is not [1, 16, 32, 256]");
    for (const Named& n : {Named{"k", &k}, Named{"v", &v}}) {
        const std::string name = n.name;
        require(n.t->dtype() == DataType::BFLOAT8_B, name + " is not BFLOAT8_B");
        require(n.t->layout() == Layout::TILE, name + " is not in TILE layout");
    }
    require(
        ks[0] >= 1 && ks[1] == kKvHeads && ks[2] > 0 && ks[2] % kTile == 0 && ks[3] == kHeadDim,
        "k " + shape_str(ks) + " is not [N, 2, S, 256] with S a positive multiple of 32");
    require(std::uint64_t{ks[0]} * ks[2] < 0xFFFF'FFFFULL, "k " + shape_str(ks) + ": N · S is not below 2^32 - 1");
    require(v.logical_shape() == ks, "v " + shape_str(v.logical_shape()) + " is not k's " + shape_str(ks));
    require(picks.dtype() == DataType::UINT32, "picks is not UINT32");
    require(picks.layout() == Layout::ROW_MAJOR, "picks is not in ROW_MAJOR layout");
    require(
        ps[0] == 1 && ps[1] == 1 && ps[2] == kDecodeRows && ps[3] >= 1 && ps[3] <= qsa_index_list_max_picks,
        "picks " + shape_str(ps) + " is not [1, 1, 32, K] with 1 <= K <= 4096");
    require(list_tails.dtype() == DataType::UINT32, "list_tails is not UINT32");
    require(list_tails.layout() == Layout::ROW_MAJOR, "list_tails is not in ROW_MAJOR layout");
    require(
        ts[0] == 1 && ts[1] == 1 && ts[2] == kDecodeRows && ts[3] == 2,
        "list_tails " + shape_str(ts) + " is not [1, 1, 32, 2]");
    require(out.dtype() == q.dtype(), "out's dtype is not q's");
    require(out.layout() == Layout::TILE, "out is not in TILE layout");
    require(
        os[0] == 1 && os[1] == 1 && os[2] == kDecodeRows && os[3] == kQHeads * kHeadDim,
        "out " + shape_str(os) + " is not [1, 1, 32, 4096]");
    if (live_rows_table.has_value()) {
        const Tensor& lr = *live_rows_table;
        require(lr.dtype() == DataType::UINT32, "live_rows_table is not UINT32");
        require(lr.layout() == Layout::ROW_MAJOR, "live_rows_table is not in ROW_MAJOR layout");
        const auto& lrs = lr.logical_shape();
        require(lrs.rank() == 1 && lrs[0] == 1, "live_rows_table " + shape_str(lrs) + " is not [1]");
        require(
            lr.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "live_rows_table is not interleaved");
        require(lr.memory_config().buffer_type() == BufferType::DRAM, "live_rows_table is not in DRAM");
    }
    require(
        q.device()->allocator()->get_num_banks(BufferType::DRAM) == kDramBanks,
        "the device has " + std::to_string(q.device()->allocator()->get_num_banks(BufferType::DRAM)) +
            " DRAM banks, not 8");
    const std::uint64_t l1 = l1_free(q);
    const Plan p = plan_of(q, k, picks, list_tails, live_rows_table);
    require(
        l1_bytes(p) <= l1,
        "picks " + shape_str(ps) + ": L1 CBs (" + std::to_string(l1_bytes(p)) + " B) exceed the " + std::to_string(l1) +
            " B free below the lowest L1 buffer");
}

}  // namespace

void qsa_attention_groups(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& picks,
    const Tensor& list_tails,
    float scale,
    const Tensor& out,
    std::optional<Tensor> live_rows_table) {
    validate(q, k, v, picks, list_tails, out, live_rows_table);
    ttnn::device_operation::launch<QsaAttentionGroupsDeviceOperation>(
        QsaAttentionGroupsDeviceOperation::operation_attributes_t{scale, live_rows_table.has_value()},
        QsaAttentionGroupsDeviceOperation::tensor_args_t{q, k, v, picks, list_tails, std::move(live_rows_table), out});
}

}  // namespace ttiom::ops
