// SPDX-License-Identifier: Apache-2.0

#include "ttiom/devexp/hot_expert_ffn.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "devexp/tables.hpp"
#include "devexp/testing.hpp"
#include "ttiom/ops/bfp4_expert_down.hpp"
#include "ttiom/ops/bfp4_expert_gate_up.hpp"
#include "ttiom/ops/bfp4_prefill_ffn.hpp"
#include "ttiom/ops/bfp4_slot_matmul.hpp"
#include "ttiom/ops/expert_down.hpp"
#include "ttiom/ops/expert_gate_up.hpp"
#include "ttiom/ops/expert_shared.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/slot_sum.hpp"
#include "ttiom/ops/untilize_row_scatter.hpp"

namespace ttiom {

namespace {

namespace mt = tt::tt_metal;
using ttnn::DataType;
using ttnn::operations::unary::EltwiseUnaryWithParam;
using ttnn::operations::unary::UnaryOpType;

constexpr std::uint32_t kTile = 32;
constexpr const char* kWho = "HotExpertFfn";

mt::TensorSpec tile_spec(DataType dtype, std::vector<std::uint32_t> shape) {
    return mt::TensorSpec(
        ttnn::Shape(std::move(shape)), mt::TensorLayout(dtype, mt::PageConfig(ttnn::Layout::TILE), mt::MemoryConfig{}));
}

mt::TensorSpec row_major_spec(DataType dtype, std::vector<std::uint32_t> shape) {
    return mt::TensorSpec(
        ttnn::Shape(std::move(shape)),
        mt::TensorLayout(dtype, mt::PageConfig(ttnn::Layout::ROW_MAJOR), mt::MemoryConfig{}));
}

// A tensor of `spec` over base's memory, sharing it, its buffer at base's address + offset bytes in every bank: TTNN
// has no public view of a part of a buffer; this is what ttnn::narrow and the view reshape do for DRAM-interleaved
// tensors. The caller checks that the view stays inside base's footprint in every bank.
ttnn::Tensor at_address(const ttnn::Tensor& base, const mt::TensorSpec& spec, std::uint64_t offset) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    auto config = std::get<mt::distributed::ReplicatedBufferConfig>(buffer.global_config());
    config.size = spec.compute_packed_buffer_size_bytes();
    auto local = buffer.device_local_config();
    local.page_size = spec.compute_page_size_bytes();
    auto part = mt::distributed::MeshBuffer::create(config, local, buffer.device(), buffer.address() + offset);
    return ttnn::Tensor(ttnn::DeviceStorage(
        base.device_storage(),
        mt::mesh_tensor_from_buffer_with_topology(std::move(*part), spec, base.tensor_topology())));
}

std::uint32_t dram_banks(const ttnn::Tensor& t) {
    return t.device_storage().get_mesh_buffer().device()->allocator()->get_num_banks(mt::BufferType::DRAM);
}

// Bytes of an interleaved buffer in its fullest bank.
std::uint64_t bank_bytes(std::uint64_t size, std::uint64_t page_size, std::uint32_t banks) {
    const std::uint64_t pages = (size + page_size - 1) / page_size;
    return (pages + banks - 1) / banks * page_size;
}

// The pages of base from first_page on, with base's page size; first_page a multiple of the DRAM banks (State's
// layout puts every view there).
ttnn::Tensor view(const ttnn::Tensor& base, const mt::TensorSpec& spec, std::uint64_t first_page) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    const std::uint64_t page = buffer.device_local_config().page_size;
    const std::uint32_t banks = dram_banks(base);
    if (page != spec.compute_page_size_bytes() || first_page % banks != 0 ||
        first_page * page + spec.compute_packed_buffer_size_bytes() >
            std::get<mt::distributed::ReplicatedBufferConfig>(buffer.global_config()).size) {
        throw std::logic_error(std::string(kWho) + ": a view outside its buffer or misaligned");
    }
    return at_address(base, spec, first_page / banks * page);
}

// A one-page row-major tensor of `spec` inside base's single page, at a byte offset (DRAM-aligned): the per-pass
// pieces of the flat prefill tables.
ttnn::Tensor in_page(const ttnn::Tensor& base, const mt::TensorSpec& spec, std::uint64_t offset) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    const auto base_size = std::get<mt::distributed::ReplicatedBufferConfig>(buffer.global_config()).size;
    const std::uint32_t alignment = buffer.device()->allocator()->get_alignment(mt::BufferType::DRAM);
    if (buffer.device_local_config().page_size != base_size || offset % alignment != 0 ||
        offset + spec.compute_page_size_bytes() > base_size ||
        spec.compute_page_size_bytes() != spec.compute_packed_buffer_size_bytes()) {
        throw std::logic_error(std::string(kWho) + ": a table piece outside its page or misaligned");
    }
    return at_address(base, spec, offset);
}

void check_tensor(const ttnn::Tensor& t, DataType dtype, const ttnn::Shape& shape, const char* what) {
    if (t.storage_type() != ttnn::StorageType::DEVICE || t.dtype() != dtype || t.layout() != ttnn::Layout::TILE ||
        t.logical_shape() != shape) {
        throw std::invalid_argument(std::string(kWho) + ": " + what + " is not a device tensor of the shape");
    }
}

// x's row count R for write_picks in run(): its dim 2, or 0 for a tensor not of rank 4 (enqueue then refuses it).
int rows_of(const ttnn::Tensor& x) {
    return x.logical_shape().rank() == 4 ? static_cast<int>(x.logical_shape()[2]) : 0;
}

// The FFN's buffers seen at one pass's shape [1, n, M, ...] (the 32-row shape: n = S, M = 32): gate and up as the
// gate and up GEMMs write them and the elementwise ops read them; gate32 and up32, their fp32 copies, over y's first
// pages, which the down GEMM writes only after they are consumed; h; y.
struct FfnViews {
    ttnn::Tensor gate, up, gate32, up32, h, y;
};

struct BucketTable {
    int groups = 0;
    ttnn::Tensor idx;            // [1, 1, 1, G] u16 ROW_MAJOR
    ttnn::Tensor group_weights;  // [1, G, 32, 1] fp32 TILE
    // What idx and group_weights hold. Two writers: this layer's host write_compact() (from write_picks) and, for
    // the G=8 variant 1, ops::route_topk on device (Router::run through HotExpertFfn::compact_table). write_compact()
    // trusts the stage and skips an identical table, so host write_picks is valid only after invalidate_compact()
    // following a device-routed step (MoeStep::device_routed).
    devexp::CompactStage stage;
};

struct LayerTables {
    int slots = 0;
    ttnn::Tensor mask;           // [1, 1, 1, S] bf16 ROW_MAJOR
    ttnn::Tensor weights;        // [1, S, 32, 1] fp32 TILE
    devexp::ScanStage stage{0};  // what mask and weights hold; write_scan() is their only writer
    // The compact variants (buckets G ∈ devexp::kCompactBuckets with slots > G, when aligned): variants = 1 +
    // buckets.size().
    int variants = 1;
    int variant = 0;  // the last 32-row write's choice: 0 the scan, 1..buckets.size() a compact bucket
    std::vector<BucketTable> buckets;
};

// The prefill buffers seen at one pass shape [n', Mg]: they depend on the shape only (each view starts at a fixed
// page), so they are built once per shape and shared by every pass of that shape.
struct ShapeViews {
    ttnn::Tensor x_rows, x, y_rows;
    FfnViews ffn;
};

// One prefill pass's tables and buffers (devexp::PrefillPass), seen at its n' x Mg rows.
struct PassViews {
    int rows = 0;
    std::uint32_t group_rows = 0;
    ttnn::Tensor gather, indices, weights;  // pieces of the flat tables
    ttnn::Tensor targets;                   // per grouped row, its row of the combine buffer
    const ShapeViews* buffers = nullptr;    // State::shape_views' entry
};

// The Hot kernel's grouped mode takes one shared x [1, 1, 32, K] for every group and a padding index
// (mxfp4_matmul or bfp4_slot_matmul), so the compact variant needs no copies of x and its padding groups read no W;
// bfp8_slot_matmul's grouped mode reads x's row block g for group g and a slot for every group.
bool mxfp4_hot(moe::HotKernel hot) { return hot == &ops::mxfp4_matmul; }
bool bfp4_native_hot(moe::HotKernel hot) { return hot == static_cast<moe::HotKernel>(&ops::bfp4_slot_matmul); }
bool shared_x_hot(moe::HotKernel hot) {
    return hot == &ops::mxfp4_matmul || hot == static_cast<moe::HotKernel>(&ops::bfp4_slot_matmul);
}
static_assert(devexp::kCompactPad == ops::kMxfp4Pad);
static_assert(devexp::kCompactPad == ops::kBfp4Pad);
static_assert(devexp::kCompactPad == ops::kExpertGateUpPad);
static_assert(devexp::kCompactPad == ops::kExpertDownPad);
static_assert(devexp::kCompactPad == ops::kBfp4ExpertGateUpPad);
static_assert(devexp::kCompactPad == ops::kBfp4ExpertDownPad);

}  // namespace

struct HotExpertFfn::State {
    ttnn::MeshDevice& device;
    moe::MoeShape shape;
    moe::HotKernel hot;        // the DeviceForm's kernel over the slot tensors' pages
    std::uint32_t dim, inter;  // shape's: K of gate and up, N of down; N of gate and up, K of down
    int max_rows;
    bool fused_experts = false;
    std::uint32_t banks;  // DRAM banks: a view starts at a multiple of them in pages

    bool scan_allocated = false;
    ttnn::Tensor gate_buf, up_buf, h_buf, y_buf;
    std::map<int, FfnViews> views;  // per distinct slot count
    // The compact variants' x, copied into each of its G groups ([1, G, 32, dim] bf16) from a single buffer sized for
    // the largest bucket, and its per-group / per-bucket views, under a Hot kernel without a shared-x grouped mode
    // (bfp8_slot_matmul); mxfp4_matmul's gate and up read the layer's x [1, 1, 32, dim] itself (mxfp4_hot). The
    // variants' other buffers are make_views(G) of the scan's. Allocated where a layer has at least one bucket.
    ttnn::Tensor group_x_buf;
    std::vector<ttnn::Tensor> group_x;
    std::map<int, ttnn::Tensor> group_x_views;
    // Persistent L1 BLOCK_SHARDED h buffers for bfp4_native fused GateUp -> Down (G in {8, 16, 32}).
    std::map<int, ttnn::Tensor> h_l1_views;
    std::vector<LayerTables> layers;

    // The prefill shape (R = max_rows > 32): buffers for ARCH's 2R grouped rows (x, gate, up and h bf16; y fp32, which
    // also holds gate's and up's fp32 copies); the combine buffer yall, [1, 1, k·R, dim] fp32 ROW_MAJOR: plane q
    // (rows q·R ...) holds each row's rank-q pick (devexp::PrefillPass::targets), one per HotExpertFfn, shared by the
    // table sets (each enqueue_prefill consumes it into out on the in-order CQ0 before the next one writes it).
    ttnn::Tensor pre_x, pre_gate, pre_up, pre_h, pre_y, yall;
    // The flat prefill tables' geometry (allocate_scan, sized by devexp::max_prefill_rows for the largest layer) and
    // their host copies, shared by every set: a non-blocking write copies its payload at the call.
    struct Geometry {
        std::size_t table_rows, pass_cap, index_stride;
        std::size_t weight_align;  // rows: each pass's weights start at a tile in DRAM bank 0, as view() needs
        std::size_t weight_rows;
    };
    Geometry geo{};
    std::vector<std::uint32_t> gather_host, target_host;
    std::vector<std::uint16_t> index_host;
    std::vector<float> weight_host;
    // Fused bfp4_prefill_ffn CSR host staging (when use_fused_prefill()).
    int largest_slots = 0;
    std::vector<std::uint32_t> csr_counts_host, csr_offsets_host, csr_rows_host, csr_planes_host;
    std::vector<float> csr_weights_host;
    devexp::PrefillPlanner planner;         // write_prefill's passes/CSR, its storage kept across layers
    std::vector<PassViews> scratch_passes;  // reused across write_prefill calls to avoid per-layer vector allocation
    std::map<std::pair<std::uint32_t, std::uint32_t>, ShapeViews> shape_views;  // views_at's, by [n', Mg]
    // One set of device tables per Prefill Sweep chunk (docs/architecture.md § 4.4), each holding one layer's picks
    // and its kept passes (or CSR tables when use_fused_prefill()).
    struct PrefillSet {
        ttnn::Tensor gather_table, target_table, index_table, weight_table;
        ttnn::Tensor csr_slot_counts, csr_slot_offsets, csr_gather_rows, csr_gather_weights, csr_target_planes;
        int prefill_layer = -1;
        std::size_t prefill_picks = 0;
        std::vector<PassViews> prefill;
        bool every_plane = false;  // every row has k picks: the passes write every row of yall
    };
    std::vector<PrefillSet> sets;

    bool use_fused_prefill() const {
        return max_rows > static_cast<int>(kTile) && fused_experts && bfp4_native_hot(hot);
    }

    State(ttnn::MeshDevice& d, const moe::MoeShape& s, moe::HotKernel k, int rows, bool fused) :
        device(d),
        shape(s),
        hot(k),
        dim(static_cast<std::uint32_t>(s.dim)),
        inter(static_cast<std::uint32_t>(s.inter)),
        max_rows(rows),
        fused_experts(fused),
        banks(d.allocator()->get_num_banks(mt::BufferType::DRAM)) {
        if (max_rows > static_cast<int>(kTile) && !use_fused_prefill()) {
            const auto T = static_cast<std::uint32_t>(2 * max_rows);
            pre_x = zeros(tile_spec(DataType::BFLOAT16, {1, 1, T, dim}));
            pre_gate = zeros(tile_spec(DataType::BFLOAT16, {1, 1, T, inter}));
            pre_up = zeros(tile_spec(DataType::BFLOAT16, {1, 1, T, inter}));
            pre_h = zeros(tile_spec(DataType::BFLOAT16, {1, 1, T, inter}));
            pre_y = zeros(y_spec(1, T));
            yall = ttnn::create_device_tensor(
                row_major_spec(
                    DataType::FLOAT32,
                    {1, 1, static_cast<std::uint32_t>(shape.k) * static_cast<std::uint32_t>(max_rows), dim}),
                &device);
            zero_yall();
        }
    }

    void zero_yall() { ttnn::zeros_like(yall, std::nullopt, std::nullopt, std::nullopt, std::nullopt, yall); }

    // A y buffer of rows rows also holds gate's fp32 copy from page 0 and up's from up32_page(rows), the first page a
    // view can start at after gate's (Qwen's: right after it).
    std::uint64_t up32_page(std::uint64_t rows) const {
        const std::uint64_t gate = rows / kTile * (inter / kTile);
        return (gate + banks - 1) / banks * banks;
    }

    // The fp32 y buffer of n × m rows ([1, n, m, dim]), made larger (flat, the same pages) when the two fp32 copies
    // need more pages than y (2 · inter > dim, or up's start rounded up).
    mt::TensorSpec y_spec(std::uint32_t n, std::uint32_t m) const {
        const std::uint64_t rows = std::uint64_t{n} * m;
        const std::uint64_t need = up32_page(rows) + (rows / kTile * (inter / kTile));
        if (need <= rows / kTile * (dim / kTile)) {
            return tile_spec(DataType::FLOAT32, {1, n, m, dim});
        }
        return tile_spec(DataType::FLOAT32, {1, 1, kTile, static_cast<std::uint32_t>(need * kTile)});
    }

    template <class T>
    ttnn::Tensor table(DataType dtype, std::size_t n) {
        return ttnn::Tensor::from_vector(
            std::vector<T>(n, T{0}), row_major_spec(dtype, {1, static_cast<std::uint32_t>(n)}), &device);
    }

    template <class T>
    ttnn::Tensor csr_table(DataType dtype, std::size_t n) {
        return ttnn::Tensor::from_vector(
            std::vector<T>(n, T{0}), row_major_spec(dtype, {1, 1, 1, static_cast<std::uint32_t>(n)}), &device);
    }

    Geometry geometry(int largest) const {
        Geometry g{};
        g.table_rows = devexp::max_prefill_rows(largest, max_rows, shape.k);
        g.pass_cap = devexp::max_prefill_passes(largest, max_rows, shape.k);
        const std::uint32_t alignment = device.allocator()->get_alignment(mt::BufferType::DRAM);
        g.index_stride = (static_cast<std::size_t>(largest) * 2 + alignment - 1) / alignment * alignment / 2;
        g.weight_align = std::size_t{device.allocator()->get_num_banks(mt::BufferType::DRAM)} * kTile;
        g.weight_rows = g.table_rows + g.pass_cap * g.weight_align;
        return g;
    }

    // The DRAM one set of tables takes, in the budget's unit (free bytes per bank × banks): an interleaved buffer
    // takes its fullest bank's share, aligned, in every bank, so a one-page table takes its size in each.
    std::uint64_t set_bytes(int largest) const {
        if (max_rows <= static_cast<int>(kTile) || largest <= 0) {
            return 0;
        }
        const std::uint32_t banks = device.allocator()->get_num_banks(mt::BufferType::DRAM);
        const std::uint64_t alignment = device.allocator()->get_alignment(mt::BufferType::DRAM);
        const auto taken = [&](std::uint64_t size, std::uint64_t page) {
            return (bank_bytes(size, page, banks) + alignment - 1) / alignment * alignment * banks;
        };
        if (use_fused_prefill()) {
            const std::uint64_t total_picks =
                static_cast<std::uint64_t>(shape.k) * static_cast<std::uint64_t>(max_rows);
            const std::uint64_t one_page[] = {
                static_cast<std::uint64_t>(largest) * 4,
                (static_cast<std::uint64_t>(largest) + 1) * 4,
                total_picks * 4,
                total_picks * 4,
                total_picks * 4,
            };
            std::uint64_t bytes = 0;
            for (const std::uint64_t b : one_page) {
                bytes += taken(b, b);
            }
            return bytes;
        }
        const Geometry g = geometry(largest);
        const std::uint64_t one_page[] = {g.table_rows * 4, g.table_rows * 4, g.pass_cap * g.index_stride * 2};
        std::uint64_t bytes = taken(g.weight_rows / kTile * kTile * kTile * 4, std::uint64_t{kTile} * kTile * 4);
        for (const std::uint64_t b : one_page) {
            bytes += taken(b, b);
        }
        return bytes;
    }

    void allocate_prefill_tables(int largest, int count) {
        largest_slots = largest;
        if (use_fused_prefill()) {
            const auto s_u = static_cast<std::size_t>(largest);
            const std::size_t total_picks = static_cast<std::size_t>(shape.k) * static_cast<std::size_t>(max_rows);
            csr_counts_host.assign(s_u, 0U);
            csr_offsets_host.assign(s_u + 1, 0U);
            csr_rows_host.assign(total_picks, 0U);
            csr_weights_host.assign(total_picks, 0.0F);
            csr_planes_host.assign(total_picks, 0U);
            for (int i = 0; i < count; ++i) {
                PrefillSet& t = sets.emplace_back();
                t.csr_slot_counts = csr_table<std::uint32_t>(DataType::UINT32, s_u);
                t.csr_slot_offsets = csr_table<std::uint32_t>(DataType::UINT32, s_u + 1);
                t.csr_gather_rows = csr_table<std::uint32_t>(DataType::UINT32, total_picks);
                t.csr_gather_weights = csr_table<float>(DataType::FLOAT32, total_picks);
                t.csr_target_planes = csr_table<std::uint32_t>(DataType::UINT32, total_picks);
            }
            return;
        }
        geo = geometry(largest);
        gather_host.assign(geo.table_rows, 0);
        target_host.assign(geo.table_rows, ops::skip_row);
        index_host.assign(geo.pass_cap * geo.index_stride, 0);
        weight_host.assign(geo.weight_rows / kTile * kTile * kTile, 0.0F);
        for (int i = 0; i < count; ++i) {
            PrefillSet& t = sets.emplace_back();
            t.gather_table = table<std::uint32_t>(DataType::UINT32, gather_host.size());
            t.target_table = table<std::uint32_t>(DataType::UINT32, target_host.size());
            t.index_table = table<std::uint16_t>(DataType::UINT16, index_host.size());
            t.weight_table =
                zeros(tile_spec(DataType::FLOAT32, {1, 1, static_cast<std::uint32_t>(geo.weight_rows), 1}));
        }
    }

    PrefillSet& prefill_set(int set) {
        if (set < 0 || static_cast<std::size_t>(set) >= sets.size()) {
            throw std::out_of_range(
                std::string(kWho) + ": table set " + std::to_string(set) + " outside the " +
                std::to_string(sets.size()) + " allocated");
        }
        return sets[static_cast<std::size_t>(set)];
    }

    // The pass buffers' views at [n, m], built on a shape's first use (at most 3 · (log2(cap) + 2) shapes, tables.hpp).
    const ShapeViews& views_at(std::uint32_t n, std::uint32_t m) {
        const auto [at, added] = shape_views.try_emplace({n, m});
        if (added) {
            const std::uint32_t r = n * m;
            ShapeViews& v = at->second;
            v.x_rows = view(pre_x, tile_spec(DataType::BFLOAT16, {1, 1, r, dim}), 0);
            v.x = view(pre_x, tile_spec(DataType::BFLOAT16, {1, n, m, dim}), 0);
            v.ffn.gate = view(pre_gate, tile_spec(DataType::BFLOAT16, {1, n, m, inter}), 0);
            v.ffn.up = view(pre_up, tile_spec(DataType::BFLOAT16, {1, n, m, inter}), 0);
            v.ffn.h = view(pre_h, tile_spec(DataType::BFLOAT16, {1, n, m, inter}), 0);
            v.ffn.gate32 = view(pre_y, tile_spec(DataType::FLOAT32, {1, n, m, inter}), 0);
            v.ffn.up32 = view(pre_y, tile_spec(DataType::FLOAT32, {1, n, m, inter}), up32_page(r));
            v.ffn.y = view(pre_y, tile_spec(DataType::FLOAT32, {1, n, m, dim}), 0);
            v.y_rows = view(pre_y, tile_spec(DataType::FLOAT32, {1, 1, r, dim}), 0);
        }
        return at->second;
    }

    // The host part of the prefill shape: the layer's passes packed directly into the flat tables, and their views.
    // The kept passes change only at the end, so a refused call leaves the previous ones (and the device tables) as
    // they were.
    int write_prefill(int layer, std::span<const HotPick> picks, int set, std::uint64_t* bytes) {
        const LayerTables& t = tables(layer);
        PrefillSet& tables_of_set = prefill_set(set);
        if (use_fused_prefill()) {
            if (t.slots == 0) {
                devexp::check_picks(0, max_rows, picks);
                if (bytes != nullptr) {
                    *bytes = 0;
                }
                tables_of_set.prefill_picks = 0;
                tables_of_set.prefill_layer = layer;
                return 0;
            }
            const devexp::CsrTargets dst{
                .slot_counts = csr_counts_host,
                .slot_offsets = csr_offsets_host,
                .gather_rows = csr_rows_host,
                .gather_weights = csr_weights_host,
                .target_planes = csr_planes_host,
            };
            const std::size_t n = planner.pack_csr(t.slots, max_rows, shape.k, picks, dst);
            std::uint64_t written_bytes = 0;
            if (n > 0) {
                auto& queue = device.mesh_command_queue(0);
                const auto s_u = static_cast<std::uint32_t>(t.slots);
                const auto n_u = static_cast<std::uint32_t>(n);
                const auto prefix = [&](const ttnn::Tensor& table, DataType dtype, std::uint32_t count) {
                    return in_page(table, row_major_spec(dtype, {1, 1, 1, count}), 0);
                };
                ttnn::Tensor sc_used = (t.slots < largest_slots)
                                           ? prefix(tables_of_set.csr_slot_counts, DataType::UINT32, s_u)
                                           : tables_of_set.csr_slot_counts;
                ttnn::Tensor so_used = (t.slots < largest_slots)
                                           ? prefix(tables_of_set.csr_slot_offsets, DataType::UINT32, s_u + 1U)
                                           : tables_of_set.csr_slot_offsets;
                const std::size_t total_picks = static_cast<std::size_t>(shape.k) * static_cast<std::size_t>(max_rows);
                ttnn::Tensor gr_used = (n < total_picks) ? prefix(tables_of_set.csr_gather_rows, DataType::UINT32, n_u)
                                                         : tables_of_set.csr_gather_rows;
                ttnn::Tensor gw_used = (n < total_picks)
                                           ? prefix(tables_of_set.csr_gather_weights, DataType::FLOAT32, n_u)
                                           : tables_of_set.csr_gather_weights;
                ttnn::Tensor tp_used = (n < total_picks)
                                           ? prefix(tables_of_set.csr_target_planes, DataType::UINT32, n_u)
                                           : tables_of_set.csr_target_planes;
                ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(csr_counts_host.data()), sc_used);
                ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(csr_offsets_host.data()), so_used);
                ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(csr_rows_host.data()), gr_used);
                ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(csr_weights_host.data()), gw_used);
                ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(csr_planes_host.data()), tp_used);
                written_bytes = (static_cast<std::uint64_t>(s_u) + (s_u + 1U) + (3ULL * n_u)) * 4ULL;
            }
            if (bytes != nullptr) {
                *bytes = written_bytes;
            }
            tables_of_set.prefill_picks = n;
            tables_of_set.prefill_layer = layer;
            return n == 0 ? 0 : 5;
        }
        const devexp::PackTargets dst{
            .gather = gather_host,
            .target = target_host,
            .index = index_host,
            .weight_tiles = weight_host,
            .pass_cap = geo.pass_cap,
            .index_stride = geo.index_stride,
            .weight_align = geo.weight_align};
        const devexp::PackResult packed = planner.pack(t.slots, max_rows, shape.k, picks, dst);
        scratch_passes.clear();
        scratch_passes.reserve(packed.passes.size());
        for (const devexp::PackedPass& p : packed.passes) {
            PassViews v;
            v.rows = p.rows();
            v.group_rows = static_cast<std::uint32_t>(p.group_rows);
            const auto n = static_cast<std::uint32_t>(p.groups);
            const auto m = v.group_rows;
            const auto r = static_cast<std::uint32_t>(v.rows);
            v.gather =
                in_page(tables_of_set.gather_table, row_major_spec(DataType::UINT32, {1, r}), p.gather_offset * 4);
            v.targets = in_page(tables_of_set.target_table, row_major_spec(DataType::UINT32, {r}), p.gather_offset * 4);
            v.indices =
                in_page(tables_of_set.index_table, row_major_spec(DataType::UINT16, {1, 1, 1, n}), p.index_offset * 2);
            v.weights =
                view(tables_of_set.weight_table, tile_spec(DataType::FLOAT32, {1, n, m, 1}), p.weight_offset / kTile);
            v.buffers = &views_at(n, m);
            scratch_passes.push_back(std::move(v));
        }
        std::uint64_t written_bytes = 0;
        if (!scratch_passes.empty()) {
            auto& queue = device.mesh_command_queue(0);
            // Only the bytes the passes read, through a one-page alias of the used prefix (a buffer region must be
            // whole pages, and these tables are one page): each pass's views lie in its own region (in_page), so the
            // tails keep an earlier layer's bytes, which no pass reads.
            const auto prefix = [&](const ttnn::Tensor& table, DataType dtype, std::size_t n) {
                return in_page(table, row_major_spec(dtype, {1, static_cast<std::uint32_t>(n)}), 0);
            };
            const std::size_t index_elems = packed.passes.size() * geo.index_stride;
            const std::size_t weight_bytes = packed.weight_rows * kTile * sizeof(float);
            ttnn::Tensor gather_used = prefix(tables_of_set.gather_table, DataType::UINT32, packed.gather_rows);
            ttnn::Tensor target_used = prefix(tables_of_set.target_table, DataType::UINT32, packed.gather_rows);
            ttnn::Tensor index_used = prefix(tables_of_set.index_table, DataType::UINT16, index_elems);
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(gather_host.data()), gather_used);
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(target_host.data()), target_used);
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(index_host.data()), index_used);
            ttnn::copy_to_device(
                queue,
                reinterpret_cast<const std::byte*>(weight_host.data()),
                tables_of_set.weight_table,
                mt::BufferRegion(0, weight_bytes));
            written_bytes =
                (2 * packed.gather_rows * sizeof(std::uint32_t)) + (index_elems * sizeof(std::uint16_t)) + weight_bytes;
        }
        if (bytes != nullptr) {
            *bytes = written_bytes;
        }
        const int writes = scratch_passes.empty() ? 0 : 4;
        std::swap(tables_of_set.prefill, scratch_passes);
        tables_of_set.prefill_layer = layer;
        // check_picks and prefill_passes allow at most k distinct picks a row, so k·R picks are k in every row.
        tables_of_set.every_plane =
            picks.size() == static_cast<std::size_t>(shape.k) * static_cast<std::size_t>(max_rows);
        return writes;
    }

    // The Numerics (Spec § Numerics) over one pass's buffers, into v.y: the gate and up GEMMs, the SiLU-GLU and the
    // routing weight in fp32, bf16 rounding of h, and the down GEMM. Scan mode (no indices) reads all
    // of x against every slot, the mask selecting the active ones (inactive places +0 on every call); grouped mode
    // reads x as the pass's groups, group g against slot indices[g], padding groups included (their zero rows and
    // weights make their rows 0). Both shapes run this one chain, so prefill adds each row's picks with the bits of the
    // 32-row path.
    void ffn(
        const FfnViews& v,
        const SlotTensors& slots,
        const ttnn::Tensor& mask,
        const ttnn::Tensor& x,
        const ttnn::Tensor& weights,
        const std::optional<ttnn::Tensor>& indices) const {
        const ops::SlotMode mode = indices ? ops::SlotMode::grouped : ops::SlotMode::scan;
        const ttnn::Tensor& select = indices ? *indices : mask;
        hot(mode, x, slots.gate, select, v.gate);
        hot(mode, x, slots.up, select, v.up);
        ttnn::typecast(v.gate, DataType::FLOAT32, std::nullopt, v.gate32);
        ttnn::typecast(v.up, DataType::FLOAT32, std::nullopt, v.up32);
        // ttnn::clamped_silu_glu's multiply, here with an output: silu(min(gate, L)) * clamp(up, -L, L), fp32; L 0
        // (no clamp): silu(gate) * up.
        const float limit = shape.swiglu_limit;
        if (limit > 0.0F) {
            const EltwiseUnaryWithParam gate_acts[] = {{UnaryOpType::MINIMUM, limit}, {UnaryOpType::SILU}};
            const EltwiseUnaryWithParam up_acts[] = {{UnaryOpType::CLAMP_TSS, -limit, limit}};
            ttnn::multiply(v.gate32, v.up32, DataType::FLOAT32, std::nullopt, v.gate32, {}, gate_acts, up_acts);
        } else {
            const EltwiseUnaryWithParam gate_acts[] = {{UnaryOpType::SILU}};
            ttnn::multiply(v.gate32, v.up32, DataType::FLOAT32, std::nullopt, v.gate32, {}, gate_acts, {});
        }
        // The routing weight before w2, as REF: a row without a pick in the slot gets exactly 0 there.
        ttnn::multiply(v.gate32, weights, DataType::FLOAT32, std::nullopt, v.gate32);
        ttnn::typecast(v.gate32, DataType::BFLOAT16, std::nullopt, v.h);
        hot(mode, v.h, slots.down, select, v.y);
    }

    // ARCH § 5.2's grouped rows, pass by pass, each pass's y rows written to their planes of yall; then the planes
    // added in rank order, out = ((Y_0 + 0) + Y_1) + ... + Y_{k-1} in fp32: per row its picks in ascending slot order
    // from +0, the 32-row path's adds (a plane without the row's pick adds +0 exactly; out never holds -0). Eager, so
    // it follows the passes write_prefill kept.
    void enqueue_prefill(
        int layer, const LayerTables& t, const SlotTensors& slots, const ttnn::Tensor& x, ttnn::Tensor& out, int set) {
        const PrefillSet& tables_of_set = prefill_set(set);
        if (tables_of_set.prefill_layer != layer) {
            throw std::logic_error(
                std::string(kWho) + ": the prefill tables hold another layer's picks: write_picks() first");
        }
        if (use_fused_prefill()) {
            if (tables_of_set.prefill_picks == 0) {
                ttnn::zeros_like(out, std::nullopt, std::nullopt, std::nullopt, std::nullopt, out);
                return;
            }
            const ttnn::Tensor x_rm = ttnn::untilize(x);
            const auto s_u = static_cast<std::uint32_t>(t.slots);
            const ttnn::Tensor sc_view =
                (t.slots < largest_slots)
                    ? in_page(tables_of_set.csr_slot_counts, row_major_spec(DataType::UINT32, {1, 1, 1, s_u}), 0)
                    : tables_of_set.csr_slot_counts;
            const ttnn::Tensor so_view =
                (t.slots < largest_slots)
                    ? in_page(tables_of_set.csr_slot_offsets, row_major_spec(DataType::UINT32, {1, 1, 1, s_u + 1U}), 0)
                    : tables_of_set.csr_slot_offsets;
            const ops::Bfp4PrefillFfnTables csr_tables{
                .slot_counts = sc_view,
                .slot_offsets = so_view,
                .gather_rows = tables_of_set.csr_gather_rows,
                .gather_weights = tables_of_set.csr_gather_weights,
                .target_planes = tables_of_set.csr_target_planes,
            };
            ops::bfp4_prefill_ffn(
                x_rm,
                slots.gate,
                slots.up,
                slots.down,
                csr_tables,
                out,
                ops::Bfp4PrefillFfnConfig{
                    .swiglu_limit = shape.swiglu_limit,
                    .fidelity = mt::MathFidelity::LoFi,
                    .k = static_cast<std::uint32_t>(shape.k),
                });
            return;
        }
        if (tables_of_set.prefill.empty()) {
            ttnn::zeros_like(out, std::nullopt, std::nullopt, std::nullopt, std::nullopt, out);
            return;
        }
        const ttnn::Tensor x_rm = ttnn::untilize(x);
        if (!tables_of_set.every_plane) {  // else every plane row is written below before it is read
            zero_yall();
        }
        for (const PassViews& v : tables_of_set.prefill) {
            (void)ttnn::embedding(
                v.gather,
                x_rm,
                std::nullopt,
                ttnn::Layout::TILE,
                ttnn::prim::EmbeddingsType::GENERIC,
                std::nullopt,
                std::nullopt,
                v.buffers->x_rows);
            ffn(v.buffers->ffn, slots, t.mask, v.buffers->x, v.weights, v.indices);
            ops::untilize_row_scatter(v.buffers->y_rows, v.targets, yall, 0);
        }
        // Plane by plane, each tilized right before its add: the transient stays [R, dim] fp32.
        const auto R = static_cast<std::uint32_t>(max_rows);
        const mt::TensorSpec plane = row_major_spec(DataType::FLOAT32, {1, 1, R, dim});
        const auto plane_at = [&](int q) {
            return ttnn::tilize_with_zero_padding(view(yall, plane, std::uint64_t{R} * static_cast<std::uint64_t>(q)));
        };
        ttnn::add(plane_at(0), 0.0F, std::nullopt, std::nullopt, out);
        for (int q = 1; q < shape.k; ++q) {
            ttnn::add(out, plane_at(q), std::nullopt, std::nullopt, out);
        }
    }

    ttnn::Tensor zeros(const mt::TensorSpec& spec) {
        ttnn::Tensor t = ttnn::create_device_tensor(spec, &device);
        return ttnn::zeros_like(t, std::nullopt, std::nullopt, std::nullopt, std::nullopt, t);
    }

    FfnViews make_views(int s) {
        const auto S = static_cast<std::uint32_t>(s);
        return {
            .gate = view(gate_buf, tile_spec(DataType::BFLOAT16, {1, S, kTile, inter}), 0),
            .up = view(up_buf, tile_spec(DataType::BFLOAT16, {1, S, kTile, inter}), 0),
            .gate32 = view(y_buf, tile_spec(DataType::FLOAT32, {1, S, kTile, inter}), 0),
            .up32 =
                view(y_buf, tile_spec(DataType::FLOAT32, {1, S, kTile, inter}), up32_page(std::uint64_t{S} * kTile)),
            .h = view(h_buf, tile_spec(DataType::BFLOAT16, {1, S, kTile, inter}), 0),
            .y = view(y_buf, tile_spec(DataType::FLOAT32, {1, S, kTile, dim}), 0)};
    }

    const LayerTables& tables(int layer) const {
        if (!scan_allocated) {
            throw std::logic_error(std::string(kWho) + ": allocate_scan() has not run");
        }
        if (layer < 0 || static_cast<std::size_t>(layer) >= layers.size()) {
            throw std::out_of_range(
                std::string(kWho) + ": layer " + std::to_string(layer) + " outside the allocated layers");
        }
        return layers[layer];
    }

    // The layer's tables for an enqueue() with its slot tensors.
    const LayerTables& tables(int layer, const SlotTensors& slots) const {
        const LayerTables& t = tables(layer);
        if (slots.count != t.slots) {
            throw std::invalid_argument(
                std::string(kWho) + ": layer " + std::to_string(layer) + " has " + std::to_string(slots.count) +
                " slots, allocate_scan() was given " + std::to_string(t.slots));
        }
        return t;
    }

    // The 32-row write: the smallest compact bucket >= distinct picked slots where the layer has it, else the scan.
    // Only the chosen variant's tables are written; the others keep what the device holds, so their stages still
    // compare right.
    int write_32(int layer, std::span<const HotPick> picks, std::uint64_t* bytes) {
        tables(layer);  // the checks
        LayerTables& t = layers[layer];
        int v = (t.variants > 1 && !devexp::testing::force_scan_enabled())
                    ? devexp::compact_variant(devexp::distinct_slots(picks), t.slots, true)
                    : 0;
        if (v >= t.variants) {
            v = 0;
        }
        const int writes = v > 0 ? write_compact(t.buckets[static_cast<std::size_t>(v - 1)], picks, bytes)
                                 : write_scan(t, picks, bytes);
        t.variant = v;
        return writes;
    }

    // Writes only the tables whose bytes changed; a non-blocking write copies its payload at the call.
    int write_compact(BucketTable& b, std::span<const HotPick> picks, std::uint64_t* bytes) {
        const devexp::CompactStage::Changed changed = b.stage.update(picks);
        auto& queue = device.mesh_command_queue(0);
        int writes = 0;
        std::uint64_t written_bytes = 0;
        if (changed.idx) {
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(b.stage.idx().data()), b.idx);
            ++writes;
            written_bytes += b.stage.idx().size() * sizeof(std::uint16_t);
        }
        if (changed.weights) {
            ttnn::copy_to_device(
                queue, reinterpret_cast<const std::byte*>(b.stage.weight_tiles().data()), b.group_weights);
            ++writes;
            written_bytes += b.stage.weight_tiles().size() * sizeof(float);
        }
        if (bytes != nullptr) {
            *bytes = written_bytes;
        }
        return writes;
    }

    int write_scan(LayerTables& t, std::span<const HotPick> picks, std::uint64_t* bytes) {
        const devexp::ScanStage::Changed changed = t.stage.update(picks);
        auto& queue = device.mesh_command_queue(0);
        int writes = 0;
        std::uint64_t written_bytes = 0;
        if (changed.mask) {
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(t.stage.mask_bits().data()), t.mask);
            ++writes;
            written_bytes += t.stage.mask_bits().size() * sizeof(std::uint16_t);
        }
        if (changed.weights) {
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(t.stage.weight_tiles().data()), t.weights);
            ++writes;
            written_bytes += t.stage.weight_tiles().size() * sizeof(float);
        }
        if (bytes != nullptr) {
            *bytes = written_bytes;
        }
        return writes;
    }

    // The fp32 sum of v.y's slots in ascending order from +0 as a single device op: out is never -0, matching the
    // prefill path's rank-ordered adds bit for bit.
    void slot_sum(const FfnViews& v, ttnn::Tensor& out) { ops::slot_sum(v.y, out); }

    // The 32-row shape, all variants: every op on the same buffers whatever the picks. Variant 0, ARCH § 5.2's scan
    // mode over all S slots (inactive slots add exactly 0); variants 1 .. n, the compact buckets over their G groups
    // (ARCH § 5.4): the scan's non-zero terms in the scan's order, so the same bits.
    void enqueue_32(
        const LayerTables& t,
        const SlotTensors& slots,
        const ttnn::Tensor& x,
        ttnn::Tensor& out,
        int v,
        const ttnn::Tensor* live_rows,
        const HotExpertFfn::SharedExpertInput* shared,
        bool skip_gate_up = false) {
        if (v < 0 || v >= t.variants) {
            throw std::out_of_range(
                std::string(kWho) + ": variant " + std::to_string(v) + " outside the layer's " +
                std::to_string(t.variants));
        }
        if (t.slots == 0) {
            if (shared != nullptr) {
                throw std::logic_error(
                    std::string(kWho) + ": concurrent Shared Expert requires a layer with slots > 0");
            }
            ttnn::zeros_like(out, std::nullopt, std::nullopt, std::nullopt, std::nullopt, out);
            return;
        }
        if (v == 0) {
            if (shared != nullptr) {
                throw std::logic_error(
                    std::string(kWho) + ": concurrent Shared Expert requires a compact variant (v > 0)");
            }
            const FfnViews& f = views.at(t.slots);
            ffn(f, slots, t.mask, x, t.weights, std::nullopt);
            slot_sum(f, out);
            return;
        }
        const BucketTable& b = t.buckets[static_cast<std::size_t>(v - 1)];
        const FfnViews& f = views.at(b.groups);
        if (shared_x_hot(hot)) {
            if (fused_experts && mxfp4_hot(hot)) {
                const std::optional<ttnn::Tensor> live =
                    live_rows != nullptr ? std::optional<ttnn::Tensor>(*live_rows) : std::nullopt;
                ops::expert_gate_up(
                    x,
                    slots.gate,
                    slots.up,
                    b.idx,
                    b.group_weights,
                    f.h,
                    ops::ExpertGateUpConfig{.swiglu_limit = shape.swiglu_limit},
                    live);
                if (shared != nullptr) {
                    ops::ExpertSharedScales shared_scales;
                    if (shared->w_gate_scales != nullptr) {
                        shared_scales.w_gate_scales = *shared->w_gate_scales;
                    }
                    if (shared->w_up_scales != nullptr) {
                        shared_scales.w_up_scales = *shared->w_up_scales;
                    }
                    if (shared->w_down_scales != nullptr) {
                        shared_scales.w_down_scales = *shared->w_down_scales;
                    }
                    ops::expert_down_with_shared(
                        f.h,
                        slots.down,
                        b.idx,
                        out,
                        *shared->x,
                        *shared->w_gate,
                        *shared->w_up,
                        *shared->w_down,
                        *shared->shared_gate,
                        *shared->out,
                        ops::ExpertDownConfig{},
                        ops::ExpertSharedConfig{
                            .fidelity = shared->fidelity,
                            .m_live = shared->m_live,
                            .weight_format = shared->weight_format,
                            .allow_half_live = shared->allow_half_live},
                        live,
                        shared_scales);
                } else {
                    ops::expert_down(f.h, slots.down, b.idx, out, ops::ExpertDownConfig{}, live);
                }
                return;
            }
            if (fused_experts && bfp4_native_hot(hot)) {
                const std::optional<ttnn::Tensor> live =
                    live_rows != nullptr ? std::optional<ttnn::Tensor>(*live_rows) : std::nullopt;
                const std::uint32_t m_live = live ? 1U : kTile;
                const auto l1_it = h_l1_views.find(b.groups);
                const ttnn::Tensor& h_tensor = (l1_it != h_l1_views.end()) ? l1_it->second : f.h;
                if (!skip_gate_up) {
                    ops::bfp4_expert_gate_up(
                        x,
                        slots.gate,
                        slots.up,
                        b.idx,
                        b.group_weights,
                        h_tensor,
                        ops::Bfp4ExpertGateUpConfig{
                            .swiglu_limit = shape.swiglu_limit, .fidelity = mt::MathFidelity::LoFi, .m_live = m_live},
                        live);
                }
                if (shared != nullptr) {
                    ops::ExpertSharedScales shared_scales;
                    if (shared->w_gate_scales != nullptr) {
                        shared_scales.w_gate_scales = *shared->w_gate_scales;
                    }
                    if (shared->w_up_scales != nullptr) {
                        shared_scales.w_up_scales = *shared->w_up_scales;
                    }
                    if (shared->w_down_scales != nullptr) {
                        shared_scales.w_down_scales = *shared->w_down_scales;
                    }
                    ops::bfp4_expert_down_with_shared(
                        h_tensor,
                        slots.down,
                        b.idx,
                        out,
                        *shared->x,
                        *shared->w_gate,
                        *shared->w_up,
                        *shared->w_down,
                        *shared->shared_gate,
                        *shared->out,
                        ops::Bfp4ExpertDownConfig{.fidelity = mt::MathFidelity::LoFi, .m_live = m_live},
                        ops::ExpertSharedConfig{
                            .fidelity = shared->fidelity,
                            .m_live = shared->m_live,
                            .weight_format = shared->weight_format,
                            .allow_half_live = shared->allow_half_live},
                        live,
                        shared_scales);
                } else {
                    ops::bfp4_expert_down(
                        h_tensor,
                        slots.down,
                        b.idx,
                        out,
                        ops::Bfp4ExpertDownConfig{.fidelity = mt::MathFidelity::LoFi, .m_live = m_live},
                        live);
                }
                return;
            }
            if (shared != nullptr) {
                throw std::logic_error(std::string(kWho) + ": concurrent Shared Expert requires fused_experts=true");
            }
            ffn(f, slots, t.mask, x, b.group_weights, b.idx);
        } else {
            if (shared != nullptr) {
                throw std::logic_error(
                    std::string(kWho) + ": concurrent Shared Expert requires MXFP4 or bfp4_native HotKernel");
            }
            for (int g = 0; g < b.groups; ++g) {
                ttnn::copy(x, group_x[static_cast<std::size_t>(g)]);
            }
            ffn(f, slots, t.mask, group_x_views.at(b.groups), b.group_weights, b.idx);
        }
        slot_sum(f, out);
    }
};

HotExpertFfn::HotExpertFfn(
    ttnn::MeshDevice& device, const moe::MoeShape& shape, moe::HotKernel hot, int max_rows, bool fused_experts) {
    if (hot == nullptr) {
        throw std::invalid_argument(std::string(kWho) + ": no Hot kernel");
    }
    if (max_rows < static_cast<int>(kTile) || max_rows % kTile != 0) {
        throw std::invalid_argument(std::string(kWho) + ": max_rows must be a positive multiple of 32");
    }
    // The Hot kernels' K and N for gate and up (K dim, N inter) and down (K inter, N dim): the MXFP4 kernel's K % 64
    // and N % 32 (the BFP8_b kernel's 32 and 32); both Models' dims are multiples of 64.
    if (shape.dim < 64 || shape.dim % 64 != 0 || shape.inter < 64 || shape.inter % 64 != 0 || shape.k < 1) {
        throw std::invalid_argument(
            std::string(kWho) + ": dim " + std::to_string(shape.dim) + " and inter " + std::to_string(shape.inter) +
            " must be multiples of 64, k at least 1");
    }
    state_ = std::make_unique<State>(device, shape, hot, max_rows, fused_experts);
}

HotExpertFfn::~HotExpertFfn() = default;

std::uint64_t HotExpertFfn::scan_bytes(const moe::MoeShape& shape, int slots, moe::HotKernel hot) {
    if (slots < 0) {
        throw std::invalid_argument(std::string(kWho) + "::scan_bytes: negative slots");
    }
    if (slots == 0) {
        return 0;
    }
    // allocate_scan()'s buffers as State lays them out, at the p150a's 8 DRAM banks (docs/architecture.md § 4.3;
    // static: no device here), each in the budget's unit: its pages rounded up to whole bank rows, as bank_bytes counts
    // them. gate, up, h bf16 of S × inter / 32 pages; y fp32 of S × dim / 32 pages, or more where gate's and up's fp32
    // copies need it (y_spec); the compact variant's G copies of x, bf16 of G × dim / 32 pages, where a layer of
    // `slots` has the variant and the Hot kernel has no shared-x grouped mode.
    constexpr std::uint64_t kBanks = 8, kBf16Page = std::uint64_t{kTile} * kTile * 2, kFp32Page = 2 * kBf16Page;
    const auto whole_rows = [](std::uint64_t pages) { return (pages + kBanks - 1) / kBanks * kBanks; };
    const auto S = static_cast<std::uint64_t>(slots);
    const std::uint64_t inter_pages = S * (static_cast<std::uint64_t>(shape.inter) / kTile);
    const std::uint64_t dim_pages = static_cast<std::uint64_t>(shape.dim) / kTile;
    const std::uint64_t y_pages = std::max(S * dim_pages, whole_rows(inter_pages) + inter_pages);
    std::uint64_t bytes = (3 * whole_rows(inter_pages) * kBf16Page) + (whole_rows(y_pages) * kFp32Page);
    const int max_g = devexp::max_compact_groups(slots, dim_pages % kBanks == 0);
    if (!shared_x_hot(hot) && max_g > 0) {
        bytes += static_cast<std::uint64_t>(max_g) * dim_pages * kBf16Page;
    }
    return bytes;
}

std::uint64_t HotExpertFfn::prefill_table_bytes(int slots) const {
    if (slots < 0) {
        throw std::invalid_argument(std::string(kWho) + "::prefill_table_bytes: negative slots");
    }
    return state_->set_bytes(slots);
}

void HotExpertFfn::allocate_scan(std::span<const std::uint16_t> slots, int prefill_sets, int max_compact_buckets) {
    State& s = *state_;
    if (s.scan_allocated) {
        throw std::logic_error(std::string(kWho) + ": allocate_scan() runs once");
    }
    if (prefill_sets < 1) {
        throw std::invalid_argument(std::string(kWho) + ": allocate_scan() needs at least one prefill table set");
    }
    const int largest = slots.empty() ? 0 : *std::max_element(slots.begin(), slots.end());
    if (largest > 0) {
        const auto S = static_cast<std::uint32_t>(largest);
        s.gate_buf = s.zeros(tile_spec(DataType::BFLOAT16, {1, S, kTile, s.inter}));
        s.up_buf = s.zeros(tile_spec(DataType::BFLOAT16, {1, S, kTile, s.inter}));
        s.h_buf = s.zeros(tile_spec(DataType::BFLOAT16, {1, S, kTile, s.inter}));
        s.y_buf = s.zeros(s.y_spec(S, kTile));
    }
    const bool aligned = (s.dim / kTile) % s.banks == 0;
    const auto cap_buckets = [&](int n) {
        const int bc = devexp::compact_bucket_count(n, aligned);
        return max_compact_buckets >= 0 ? std::min(bc, max_compact_buckets) : bc;
    };
    const int largest_buckets = cap_buckets(largest);
    if (largest_buckets > 0) {
        const int max_g = devexp::kCompactBuckets[static_cast<std::size_t>(largest_buckets - 1)];
        if (!shared_x_hot(s.hot)) {
            s.group_x_buf =
                s.zeros(tile_spec(DataType::BFLOAT16, {1, static_cast<std::uint32_t>(max_g), kTile, s.dim}));
            for (std::uint32_t g = 0; g < static_cast<std::uint32_t>(max_g); ++g) {
                s.group_x.push_back(view(
                    s.group_x_buf,
                    tile_spec(DataType::BFLOAT16, {1, 1, kTile, s.dim}),
                    std::uint64_t{g} * (s.dim / kTile)));
            }
        }
        const mt::CoreCoord grid = s.device.compute_with_storage_grid_size();
        const bool use_l1_h = s.fused_experts && bfp4_native_hot(s.hot) && grid.x >= 8U && grid.y >= 8U &&
                              s.inter >= 256U && (s.inter % 256U) == 0U;
        for (int bi = 0; bi < largest_buckets; ++bi) {
            const int G = devexp::kCompactBuckets[static_cast<std::size_t>(bi)];
            if (!shared_x_hot(s.hot)) {
                s.group_x_views.emplace(
                    G,
                    view(
                        s.group_x_buf,
                        tile_spec(DataType::BFLOAT16, {1, static_cast<std::uint32_t>(G), kTile, s.dim}),
                        0));
            }
            if (!s.views.contains(G)) {
                s.views.emplace(G, s.make_views(G));
            }
            if (use_l1_h && (G == 8 || G == 16 || G == 32 || G == 64 || G == 128) && !s.h_l1_views.contains(G)) {
                const mt::MemoryConfig h_l1_mc(
                    mt::TensorMemoryLayout::BLOCK_SHARDED,
                    mt::BufferType::L1,
                    mt::ShardSpec(
                        mt::CoreRangeSet(mt::CoreRange(mt::CoreCoord{0, 0}, mt::CoreCoord{7, 7})),
                        {static_cast<std::uint32_t>(G / 8) * kTile, s.inter / 8U},
                        mt::ShardOrientation::ROW_MAJOR));
                const mt::TensorSpec h_l1_spec(
                    ttnn::Shape({1U, static_cast<std::uint32_t>(G), kTile, s.inter}),
                    mt::TensorLayout(DataType::BFLOAT16, mt::PageConfig(ttnn::Layout::TILE), h_l1_mc));
                s.h_l1_views.emplace(G, ttnn::create_device_tensor(h_l1_spec, &s.device));
            }
        }
    }
    for (const std::uint16_t count : slots) {
        LayerTables t;
        t.slots = count;
        t.stage = devexp::ScanStage(count);
        if (count > 0) {
            const std::uint32_t S = count;
            t.mask = s.zeros(row_major_spec(DataType::BFLOAT16, {1, 1, 1, S}));
            t.weights = s.zeros(tile_spec(DataType::FLOAT32, {1, S, kTile, 1}));
            if (!s.views.contains(count)) {
                s.views.emplace(count, s.make_views(count));
            }
        }
        const int n_buckets = cap_buckets(count);
        t.variants = 1 + n_buckets;
        t.buckets.reserve(static_cast<std::size_t>(n_buckets));
        for (int bi = 0; bi < n_buckets; ++bi) {
            const int G = devexp::kCompactBuckets[static_cast<std::size_t>(bi)];
            devexp::CompactStage stage(count, G, shared_x_hot(s.hot));
            ttnn::Tensor idx = ttnn::Tensor::from_vector(
                stage.idx(), row_major_spec(DataType::UINT16, {1, 1, 1, static_cast<std::uint32_t>(G)}), &s.device);
            ttnn::Tensor group_weights =
                s.zeros(tile_spec(DataType::FLOAT32, {1, static_cast<std::uint32_t>(G), kTile, 1}));
            t.buckets.push_back(BucketTable{
                .groups = G,
                .idx = std::move(idx),
                .group_weights = std::move(group_weights),
                .stage = std::move(stage)});
        }
        s.layers.push_back(std::move(t));
    }
    if (s.max_rows > static_cast<int>(kTile) && largest > 0) {
        s.allocate_prefill_tables(largest, prefill_sets);
    } else {
        s.sets.resize(static_cast<std::size_t>(prefill_sets));  // no tables: a prefill call writes nothing
    }
    s.scan_allocated = true;
}

int HotExpertFfn::write_picks(int layer, int R, std::span<const HotPick> picks, int set, std::uint64_t* bytes) {
    if (R == static_cast<int>(kTile)) {
        if (set != 0) {
            throw std::out_of_range(std::string(kWho) + ": the 32-row shape has table set 0 only");
        }
        return state_->write_32(layer, picks, bytes);
    }
    if (R == state_->max_rows) {
        return state_->write_prefill(layer, picks, set, bytes);
    }
    throw std::invalid_argument(std::string(kWho) + ": R must be 32 or max_rows");
}

int HotExpertFfn::variants(int layer) const { return state_->tables(layer).variants; }

int HotExpertFfn::variant(int layer) const { return state_->tables(layer).variant; }

void HotExpertFfn::invalidate_compact(int layer) {
    state_->tables(layer);
    for (BucketTable& b : state_->layers[static_cast<std::size_t>(layer)].buckets) {
        b.stage.invalidate();
    }
}

ops::RouteTopkBTable HotExpertFfn::compact_table(int layer, int variant) const {
    const State& s = *state_;
    const LayerTables& t = s.tables(layer);
    if (variant < 1 || variant >= t.variants) {
        throw std::out_of_range(
            std::string(kWho) + ": compact variant " + std::to_string(variant) + " outside layer " +
            std::to_string(layer) + "'s 1.." + std::to_string(t.variants - 1));
    }
    const BucketTable& b = t.buckets[static_cast<std::size_t>(variant - 1)];
    return ops::RouteTopkBTable{
        .idx = b.idx,
        .group_weights = b.group_weights,
        .pad_with_last = !shared_x_hot(s.hot),
        .clear_unused_rows = false};
}

std::optional<HotExpertFfn::Bfp4GateUpView> HotExpertFfn::bfp4_gate_up_view(
    int layer, const SlotTensors& slots, int variant) const {
    const State& s = *state_;
    if (!s.fused_experts || !bfp4_native_hot(s.hot)) {
        return std::nullopt;
    }
    const LayerTables& t = s.tables(layer);
    if (t.slots == 0 || variant < 1 || variant >= t.variants) {
        return std::nullopt;
    }
    const BucketTable& b = t.buckets[static_cast<std::size_t>(variant - 1)];
    const FfnViews& f = s.views.at(b.groups);
    const auto l1_it = s.h_l1_views.find(b.groups);
    const ttnn::Tensor& h_tensor = (l1_it != s.h_l1_views.end()) ? l1_it->second : f.h;
    return Bfp4GateUpView{
        .w_gate = &slots.gate,
        .w_up = &slots.up,
        .h_out = &h_tensor,
        .swiglu_limit = s.shape.swiglu_limit,
    };
}

void HotExpertFfn::enqueue(
    int layer,
    const SlotTensors& slots,
    const ttnn::Tensor& x,
    ttnn::Tensor& out,
    int set,
    int variant,
    const ttnn::Tensor* live_rows,
    const SharedExpertInput* shared,
    bool skip_gate_up) {
    const State& s = *state_;
    const auto R = static_cast<std::uint32_t>(rows_of(x));
    check_tensor(x, DataType::BFLOAT16, ttnn::Shape({1, 1, R, s.dim}), "x");
    check_tensor(out, DataType::FLOAT32, ttnn::Shape({1, 1, R, s.dim}), "out");
    if (R != kTile && static_cast<int>(R) != s.max_rows) {
        throw std::invalid_argument(std::string(kWho) + ": x must have 32 or max_rows rows");
    }
    const LayerTables& t = state_->tables(layer, slots);
    if (R == kTile) {
        if (set != 0) {
            throw std::out_of_range(std::string(kWho) + ": the 32-row shape has table set 0 only");
        }
        state_->enqueue_32(t, slots, x, out, variant, live_rows, shared, skip_gate_up);
    } else {
        if (shared != nullptr) {
            throw std::logic_error(std::string(kWho) + ": concurrent Shared Expert is 32-row only");
        }
        if (variant != 0) {
            throw std::out_of_range(std::string(kWho) + ": the prefill shape has variant 0 only");
        }
        state_->enqueue_prefill(layer, t, slots, x, out, set);
    }
}

void HotExpertFfn::run(
    int layer,
    const SlotTensors& slots,
    const ttnn::Tensor& x,
    std::span<const HotPick> picks,
    ttnn::Tensor& out,
    const ttnn::Tensor* live_rows) {
    const int R = rows_of(x);
    write_picks(layer, R, picks);
    enqueue(layer, slots, x, out, 0, R == static_cast<int>(kTile) ? variant(layer) : 0, live_rows);
}

}  // namespace ttiom

namespace ttiom::devexp::testing {

namespace {
thread_local int g_force_scan_depth = 0;
}  // namespace

ScopedForceScan::ScopedForceScan() { ++g_force_scan_depth; }
ScopedForceScan::~ScopedForceScan() { --g_force_scan_depth; }
bool force_scan_enabled() { return g_force_scan_depth > 0; }

}  // namespace ttiom::devexp::testing
