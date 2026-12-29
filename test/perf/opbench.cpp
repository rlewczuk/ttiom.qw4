// SPDX-License-Identifier: Apache-2.0

// opbench (docs/PERF.md § Op microbenchmarks): times alternative configurations of one TTNN or ttiom op at the decode
// segments' shapes (R = 32; the `prefill-*` benches at a chunk's R = 2,048). Each bench runs eagerly twice (compile,
// validate), then `reps` calls are captured in one trace and replayed 6 times; the first replay is dropped and the
// median and best of the rest, ÷ reps, are printed. The host clock spans execute_trace + Finish, so a call's time
// includes the in-trace dispatch gap, as an op's share of a segment does, and no device profiler is needed.
//   opbench [--list] [--reps N] [glob ...]     (globs: fnmatch on the bench names; none: all)
// A bench is one table entry {name, reps, weight bytes, make}; make builds its tensors on the device and returns the
// Case to time, so --list never opens the device. A family of variants is one add_<family>() function, listed in
// benches().

#include <fnmatch.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tensor/mesh_tensor.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/repeat/repeat.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/kda/sigmoid_gated_rms_norm/sigmoid_gated_rms_norm.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/experimental/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads.hpp>
#include <ttnn/operations/experimental/transformer/rotary_embedding_llama/rotary_embedding_llama.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/softmax/softmax.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/operations/transformer/concatenate_heads/concatenate_heads.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#if __has_include(<ttnn/operations/experimental/deepseek_prefill/moe_fused_swiglu/device/moe_fused_swiglu_types.hpp>)
#include <ttnn/operations/experimental/deepseek_prefill/moe_fused_swiglu/moe_fused_swiglu.hpp>
#define TTIOM_HAS_MOE_FUSED_SWIGLU 1
#else
#define TTIOM_HAS_MOE_FUSED_SWIGLU 0
#endif

#if __has_include( \
    <ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/device/unified_routed_expert_ffn_types.hpp>)
#include <ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/unified_routed_expert_ffn.hpp>
#define TTIOM_HAS_UNIFIED_ROUTED_EXPERT_MOE 1
#else
#define TTIOM_HAS_UNIFIED_ROUTED_EXPERT_MOE 0
#endif

#include "cache/bfp4_coded.hpp"
#include "dense/compute_config.hpp"
#include "dense/dram_sharded.hpp"
#include "dense/rope.hpp"
#include "dense/tensor_helpers.hpp"
#include "act_quant.hpp"
#include "bfp8.hpp"
#include "coded.hpp"
#include "gdn_reference.hpp"
#include "git_commit.hpp"
#include "hc_reference.hpp"
#include "qsa_attention_reference.hpp"
#include "qsa_index_list_reference.hpp"
#include "ops/block_norm/block_norm_detail.hpp"
#include "ops/gdn_step/partition.hpp"
#include "ops/qsa_attention/qsa_attention_detail.hpp"
#include "ops/qsa_index_list/qsa_index_list_detail.hpp"
#include "ttiom/dense/device.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/ops/hc_post.hpp"
#include "ttiom/ops/hc_pre.hpp"
#include "ttiom/ops/bfp4_expert_down.hpp"
#include "ttiom/ops/bfp4_expert_gate_up.hpp"
#include "ttiom/ops/expert_gate_up.hpp"
#include "ttiom/ops/bfp4_slot_matmul.hpp"
#include "ttiom/ops/expert_down.hpp"
#include "ttiom/ops/expert_shared.hpp"
#include "ttiom/ops/route_topk.hpp"
#include "ttiom/ops/router_proj.hpp"
#include "ttiom/ops/bfp8_slot_matmul.hpp"
#if __has_include("ttiom/ops/bfp4_slot_matmul.hpp")
#include "ttiom/ops/bfp4_slot_matmul.hpp"
#define TTIOM_OPBENCH_HAS_BFP4_SLOT_MATMUL 1
#else
#define TTIOM_OPBENCH_HAS_BFP4_SLOT_MATMUL 0
#endif
#include "ttiom/ops/dense_stream.hpp"
#include "ttiom/ops/q8_code_matmul.hpp"
#include "ttiom/ops/gdn_proj.hpp"
#include "ttiom/ops/head_topk.hpp"
#include "ttiom/ops/gr_down.hpp"
#include "ttiom/ops/gr_site_deferred.hpp"
#include "ttiom/ops/gr_read.hpp"
#include "ttiom/ops/gr_up_mix.hpp"
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/engram_add.hpp"
#include "ttiom/ops/gr_write_norm.hpp"
#include "ttiom/ops/gdn_step.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"
#include "ttiom/ops/qsa_attention.hpp"
#include "ttiom/ops/qsa_index_list.hpp"
#include "ttiom/ops/qsa_index_prep.hpp"
#include "ttiom/ops/qsa_out_gate.hpp"
#include "ttiom/ops/qsa_prep.hpp"
#include "ttiom/ops/qsa_proj.hpp"
#include "ttiom/ops/qsa_scan.hpp"
#include "ttiom/ops/qsa_topk.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/slot_sum.hpp"
#include "ttiom/ops/tile_row_read.hpp"
#include "ttiom/ops/untilize_row_scatter.hpp"
#include "ttnn_compat/indexer_ops.hpp"

#if __has_include("ttiom/ops/bfp4_slot_matmul.hpp")
#include "ttiom/ops/bfp4_slot_matmul.hpp"
#define TTIOM_OPBENCH_HAS_BFP4_SLOT_MATMUL 1
#else
#define TTIOM_OPBENCH_HAS_BFP4_SLOT_MATMUL 0
#endif

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::DataType;
using tt::tt_metal::Layout;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::TensorMemoryLayout;
using ttiom::dense::matmul_config;
using ttnn::Tensor;
namespace mm = ttnn::operations::matmul;
namespace hc_reference = ttiom::test::hc_reference;
namespace ds = ttiom::dense::ds;

constexpr std::uint32_t R = 32;         // decode rows
constexpr std::uint32_t kChunk = 2048;  // a prefill chunk's rows (Config::chunk_tokens)

// What one bench times: `run` is one call of the variant (unset: the variant does no device work, a page view);
// `check`, if set, is the relative L2 of the variant's output against `against` (today's), `max_abs` the largest
// absolute difference (0: equal but perhaps for the sign of a zero), and `differing` the count of values whose bits
// differ, all computed eagerly on the same inputs after the replays. With a `bound`, each check line also says
// whether it is within it (<= bound). `before_replay(r)`, if set, runs before replay r, untimed (then a Finish).
struct Case {
    std::function<void()> run{};
    std::function<double()> check{};
    std::function<double()> max_abs{};
    std::function<std::size_t()> differing{};
    std::function<void(int replay)> before_replay{};
    std::string against = "today";
    std::optional<double> bound{};
    bool bound_differing = true;  // false: a Reordered candidate prints differing values without a pass bound
};

struct Bench {
    std::string name;  // <family>/<variant>
    int reps;          // calls per trace
    double bytes;      // the model weight's bytes the call reads (gdn_step: its state's), as GB/s; 0: none printed
    std::function<Case(ttnn::MeshDevice&)> make;
    std::uint32_t rows = R;  // x's rows: R, or kChunk for a prefill-* bench
};

using Table = std::vector<Bench>;

// ---- tensors -------------------------------------------------------------------------------------------------------

ttnn::Shape shape(std::vector<std::uint32_t> d) {
    while (d.size() < 4) {
        d.insert(d.begin(), 1);
    }
    return ttnn::Shape(ttsl::SmallVector<std::uint32_t>(d.begin(), d.end()));
}

std::vector<float> normal(std::size_t n, float scale, std::uint32_t seed) {
    std::vector<float> v(n);
    std::mt19937 g(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (float& x : v) {
        x = dist(g);
    }
    return v;
}

// Host values as an fp32 TILE DRAM tensor, then typecast (exact for values `dt` represents) and laid out.
Tensor upload(
    ttnn::MeshDevice& dev,
    std::vector<float> v,
    const std::vector<std::uint32_t>& d,
    DataType dt,
    Layout layout = Layout::TILE) {
    const tt::tt_metal::TensorSpec spec(
        shape(d),
        tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{}));
    Tensor t = Tensor::from_vector(std::move(v), spec, &dev);
    if (dt != DataType::FLOAT32) {
        t = ttnn::typecast(t, dt);
    }
    if (layout != Layout::TILE) {
        t = ttnn::to_layout(t, layout);
    }
    return t;
}

std::size_t volume(const std::vector<std::uint32_t>& d) {
    std::size_t n = 1;
    for (const std::uint32_t x : d) {
        n *= x;
    }
    return n;
}

Tensor rnd(
    ttnn::MeshDevice& dev,
    const std::vector<std::uint32_t>& d,
    DataType dt,
    float scale = 1.0f,
    Layout layout = Layout::TILE) {
    const std::size_t n = volume(d);
    return upload(dev, normal(n, scale, 1234 + static_cast<std::uint32_t>(n)), d, dt, layout);
}

// Weights and outputs are zeros: a matmul's time does not depend on the values, and a 1.3 GB head weight needs no
// host upload.
Tensor zeros(
    ttnn::MeshDevice& dev,
    const std::vector<std::uint32_t>& d,
    DataType dt,
    Layout layout = Layout::TILE,
    const MemoryConfig& mc = MemoryConfig{}) {
    return ttnn::zeros(shape(d), dt, layout, std::ref(dev), mc);
}

void finish(ttnn::MeshDevice& dev) { tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0)); }

std::vector<float> host_values(const Tensor& t) {
    return ttnn::to_layout(ttnn::typecast(t, DataType::FLOAT32), Layout::ROW_MAJOR).to_vector<float>();
}

double rel_l2(const Tensor& a, const Tensor& b) {
    const std::vector<float> va = host_values(a), vb = host_values(b);
    if (va.size() != vb.size()) {
        throw std::runtime_error("rel_l2: sizes differ");
    }
    double num = 0, den = 0;
    for (std::size_t i = 0; i < va.size(); ++i) {
        const double d = double(va[i]) - double(vb[i]);
        num += d * d;
        den += double(vb[i]) * vb[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

// A view of t's DRAM-interleaved TILE buffer with another logical shape of the same pages in the same order (as
// ttiom::dense::page_view): [1,1,32,20480]'s pages are its 640 tile columns, [1,S,32,20480/S]'s batch-major, the same
// order. The view carries its parent, so a Case that captures the view keeps the borrowed buffer alive.
struct PageView {
    Tensor view, parent;
};

PageView page_view(const Tensor& t, const std::vector<std::uint32_t>& d, Layout layout = Layout::TILE) {
    return {ttiom::dense::page_view(t, shape(d), 0, layout), t};
}

// max |a - b| over the values on the host (∞ where either is NaN); 0 is bitwise equal for bf16 values.
double max_abs(const Tensor& a, const Tensor& b) {
    const std::vector<float> va = host_values(a), vb = host_values(b);
    if (va.size() != vb.size()) {
        throw std::runtime_error("max_abs: sizes differ");
    }
    double m = 0;
    for (std::size_t i = 0; i < va.size(); ++i) {
        const double d = std::abs(double(va[i]) - double(vb[i]));
        m = std::isnan(d) ? INFINITY : std::max(m, d);
    }
    return m;
}

// The count of values whose bits differ between two fp32 tensors.
std::size_t differing(const Tensor& a, const Tensor& b) {
    const std::vector<float> va = a.to_vector<float>(), vb = b.to_vector<float>();
    if (va.size() != vb.size()) {
        throw std::runtime_error("differing: sizes differ");
    }
    std::size_t n = 0;
    for (std::size_t i = 0; i < va.size(); ++i) {
        n += static_cast<std::size_t>(std::bit_cast<std::uint32_t>(va[i]) != std::bit_cast<std::uint32_t>(vb[i]));
    }
    return n;
}

// The count of values whose bits differ between two bf16 tensors (exact through an fp32 typecast).
std::size_t bf16_differing(const Tensor& a, const Tensor& b) {
    return differing(ttnn::typecast(a, DataType::FLOAT32), ttnn::typecast(b, DataType::FLOAT32));
}

ttnn::Tensor slice(const Tensor& t, std::array<std::uint32_t, 4> begin, std::array<std::uint32_t, 4> end) {
    return ttnn::slice(
        t,
        ttsl::SmallVector<std::uint32_t>(begin.begin(), begin.end()),
        ttsl::SmallVector<std::uint32_t>(end.begin(), end.end()),
        ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1});
}

// The engine's ttnn::linear call: no bias, no transposes, `out_dtype` (nullopt: the input's), fp32 accumulation at
// `fidelity`, into `out` when given.
Tensor linear(
    const Tensor& a,
    const Tensor& w,
    MathFidelity fidelity,
    std::optional<DataType> out_dtype,
    const std::optional<Tensor>& out = std::nullopt) {
    return ttnn::linear(
        a,
        w,
        std::nullopt,
        false,
        false,
        std::nullopt,
        out_dtype,
        std::nullopt,
        std::nullopt,
        matmul_config(fidelity),
        std::nullopt,
        std::nullopt,
        out);
}

// ---- weight matmuls: today's interleaved call against the engine's DRAM-sharded ds::Linear ------------------------

struct WeightMatmul {
    std::uint32_t K, N;
    MathFidelity fidelity;
    std::optional<DataType> out_dtype;  // nullopt: the input's (bf16), as attention.cpp's linear
};

// x [rows, K] bf16 · w [K, N] bf16, as the engine's stage matmuls call ttnn::linear: attention.cpp (LoFi, out dtype
// nullopt), shared_expert.cpp (LoFi, bf16), router.cpp (HiFi4, fp32), all into a preallocated output.
Case weight_today(ttnn::MeshDevice& dev, const WeightMatmul& m, std::uint32_t rows) {
    const Tensor x = rnd(dev, {rows, m.K}, DataType::BFLOAT16);
    const Tensor w = zeros(dev, {m.K, m.N}, DataType::BFLOAT16);
    const Tensor out = zeros(dev, {rows, m.N}, m.out_dtype.value_or(DataType::BFLOAT16));
    return {.run = [=] { linear(x, w, m.fidelity, m.out_dtype, out); }};
}

// The weight as Weights loads a table entry (ds::plan: width-sharded over the DRAM banks, N padded, in `chunks`
// tensors), called through ds::Linear: at R = 32 x resharded to L1 once, a DRAM-sharded matmul per chunk and its
// L1 output copied back into an interleaved buffer; at R > 32 the weight copied to an interleaved transient.
Case weight_ds(
    ttnn::MeshDevice& dev, const WeightMatmul& m, std::uint32_t readers, std::uint32_t chunks, std::uint32_t rows) {
    const DataType out_dt = m.out_dtype.value_or(DataType::BFLOAT16);
    const ds::Plan p = ds::plan(m.K, m.N, readers, chunks, ds::device_facts(dev), out_dt);
    const auto lin = std::make_shared<ds::Linear>(dev, p, rows, m.fidelity, out_dt);
    const Tensor x = rnd(dev, {rows, m.K}, DataType::BFLOAT16);
    std::vector<Tensor> ws, outs;
    for (std::uint32_t c = 0; c < chunks; ++c) {
        ws.push_back(
            zeros(dev, {m.K, p.chunk_tiles * 32}, DataType::BFLOAT16, Layout::TILE, ds::weight_memory_config(p, dev)));
        outs.push_back(zeros(dev, {rows, p.chunk_tiles * 32}, out_dt));
    }
    return {.run = [=] { lin->run(x, ws, outs); }};
}

// Today's ttnn::linear on the sharded weight, ttnn choosing the program config: what ds::Linear does not do at R > 32.
Case weight_direct(ttnn::MeshDevice& dev, const WeightMatmul& m, std::uint32_t readers, std::uint32_t rows) {
    const DataType out_dt = m.out_dtype.value_or(DataType::BFLOAT16);
    const ds::Plan p = ds::plan(m.K, m.N, readers, 1, ds::device_facts(dev), out_dt);
    const Tensor x = rnd(dev, {rows, m.K}, DataType::BFLOAT16);
    const Tensor w =
        zeros(dev, {m.K, p.chunk_tiles * 32}, DataType::BFLOAT16, Layout::TILE, ds::weight_memory_config(p, dev));
    const Tensor out = zeros(dev, {rows, p.chunk_tiles * 32}, out_dt);
    return {.run = [=] { linear(x, w, m.fidelity, m.out_dtype, out); }};
}

// today; ds-w1-reshard and ds-w2-reshard (1 or 2 readers per bank); at R = 2,048 prefill-today, prefill-direct
// (today's call on the sharded weight) and prefill-unshard (ds::Linear's path), at the table's readers.
void add_weight_matmul(Table& t, const std::string& family, WeightMatmul m, int reps, std::uint32_t readers) {
    const double bytes = 2.0 * m.K * m.N;
    t.push_back({family + "/today", reps, bytes, [m](ttnn::MeshDevice& d) { return weight_today(d, m, R); }});
    for (const std::uint32_t r : {1U, 2U}) {
        t.push_back({family + "/ds-w" + std::to_string(r) + "-reshard", reps, bytes, [m, r](ttnn::MeshDevice& d) {
                         return weight_ds(d, m, r, 1, R);
                     }});
    }
    if (readers == 0) {
        return;  // measure-only: decode shapes only
    }
    t.push_back(
        {family + "/prefill-today", 2, bytes, [m](ttnn::MeshDevice& d) { return weight_today(d, m, kChunk); }, kChunk});
    t.push_back(
        {family + "/prefill-direct",
         2,
         bytes,
         [m, readers](ttnn::MeshDevice& d) { return weight_direct(d, m, readers, kChunk); },
         kChunk});
    t.push_back(
        {family + "/prefill-unshard",
         2,
         bytes,
         [m, readers](ttnn::MeshDevice& d) { return weight_ds(d, m, readers, 1, kChunk); },
         kChunk});
}

void add_weight_matmuls(Table& t) {
    const auto lofi = MathFidelity::LoFi, hifi4 = MathFidelity::HiFi4;
    const auto fp32 = DataType::FLOAT32, bf16 = DataType::BFLOAT16;
    add_weight_matmul(t, "wq_a", {5120, 1280, lofi, std::nullopt}, 20, 1);
    add_weight_matmul(t, "wkv", {5120, 512, lofi, std::nullopt}, 20, 2);
    add_weight_matmul(t, "router", {5120, 384, hifi4, fp32}, 20, 2);
    add_weight_matmul(t, "w1", {5120, 2304, lofi, bf16}, 20, 1);
    add_weight_matmul(t, "w2", {2304, 5120, lofi, bf16}, 20, 2);
    add_weight_matmul(t, "wq_b", {1280, 32768, lofi, std::nullopt}, 10, 2);
    add_weight_matmul(t, "wo_b", {8192, 5120, lofi, std::nullopt}, 20, 1);
    add_weight_matmul(t, "wo_a_group", {4096, 1024, lofi, std::nullopt}, 20, 0);  // one of wo_a's 8 groups
    // compressor.cpp pool2 (ratio 2, fp32 out; its ratio-1 wkv is bf16) and indexer.cpp run's weights_proj (N 1 → 16
    // tiles).
    add_weight_matmul(t, "compressor_wkv", {5120, 512, hifi4, fp32}, 20, 2);
    add_weight_matmul(t, "compressor_wgate", {5120, 512, hifi4, fp32}, 20, 2);
    add_weight_matmul(t, "indexer_weights_proj", {5120, 32, hifi4, std::nullopt}, 20, 2);
    // Measured only (DRAM-SHARDED spec § Measure-only weights), at their decode calls: indexer.cpp keys and run.
    add_weight_matmul(t, "indexer_wq_b", {1280, 4096, lofi, std::nullopt}, 20, 0);
    add_weight_matmul(t, "indexer_wk", {512, 128, hifi4, std::nullopt}, 20, 0);
    const WeightMatmul engram{6144, 25600, lofi, bf16};
    t.push_back({"engram_wkv/today", 4, 2.0 * 6144 * 25600, [engram](ttnn::MeshDevice& d) {
                     return weight_today(d, engram, R);
                 }});
    for (const std::uint32_t chunks : {1U, 2U, 4U}) {  // one chunk overflows the circular buffers (ds::plan)
        t.push_back(
            {"engram_wkv/ds-w2-" + std::to_string(chunks) + "chunks",
             4,
             2.0 * 6144 * 25600,
             [engram, chunks](ttnn::MeshDevice& d) { return weight_ds(d, engram, 2, chunks, R); }});
    }
    // Engram wkv: 2 chunks at 2 readers; a prefill block unshards each
    // chunk.
    t.push_back(
        {"engram_wkv/prefill-today",
         2,
         2.0 * 6144 * 25600,
         [engram](ttnn::MeshDevice& d) { return weight_today(d, engram, kChunk); },
         kChunk});
    t.push_back(
        {"engram_wkv/prefill-unshard-2chunks",
         2,
         2.0 * 6144 * 25600,
         [engram](ttnn::MeshDevice& d) { return weight_ds(d, engram, 2, 2, kChunk); },
         kChunk});
}

// ---- Qwen's dense weight matmuls (src/model/dense/*.cpp) ------------------------------------------------------------
// GGUF path (qwen_*/today): BF16 weights for every 2-D dense matrix (src/model/dense/gguf_weights.cpp), the site's
// standalone call (ds::Linear matching src/model/dense/dram_sharded_table.hpp, or interleaved ttnn::matmul), cycling
// through one weight copy per decode-step occurrence (capped by free DRAM). bfp8-today keeps the old Pack's format
// where it was BFP8_b; bfp8-site adds the BFP8_b rotating baseline for the old BF16 Pack families.

enum class QwenRoute : std::uint8_t {
    DsLinear,     // weight in dram_sharded_table.hpp: ds::Linear on the width-sharded weight
    Interleaved,  // standalone site on an interleaved weight: ttnn::linear/ttnn::matmul
};

struct QwenMatmul {
    std::uint32_t K, N;
    DataType w;  // the weight dtype
    DataType x, out;
    MathFidelity fidelity;
    std::uint32_t weights = 1;  // weights of one plan per call, x resharded once (the Shared Expert's gate and up)
    QwenRoute route = QwenRoute::DsLinear;
};

double weight_bytes(const QwenMatmul& m) { return (m.w == DataType::BFLOAT8_B ? 1.0625 : 2.0) * m.K * m.N * m.weights; }

// Cap rotating weight copies dynamically so a case never exceeds 60 % of free DRAM (min 1 copy).
std::uint32_t capped_copies(ttnn::MeshDevice& dev, std::uint32_t occurrences, double per_copy_bytes) {
    const auto& alloc = dev.allocator();
    const std::uint64_t free_dram = std::uint64_t{alloc->get_num_banks(tt::tt_metal::BufferType::DRAM)} *
                                    alloc->get_statistics(tt::tt_metal::BufferType::DRAM).total_free_bytes;
    const std::uint64_t budget = free_dram * 6 / 10;
    const auto per_copy = static_cast<std::uint64_t>(per_copy_bytes);
    const std::uint32_t cap =
        per_copy > 0 ? static_cast<std::uint32_t>(std::max<std::uint64_t>(1, budget / per_copy)) : 1U;
    return std::max<std::uint32_t>(1, std::min(occurrences, cap));
}

// Interleaved ttnn::matmul (as ttnn::linear) per weight, into its output (for prefill-today comparison; one copy).
Case qwen_today(ttnn::MeshDevice& dev, const QwenMatmul& m, std::uint32_t rows) {
    const Tensor x = rnd(dev, {rows, m.K}, m.x);
    std::vector<Tensor> ws, outs;
    for (std::uint32_t i = 0; i < m.weights; ++i) {
        ws.push_back(zeros(dev, {m.K, m.N}, m.w));
        outs.push_back(zeros(dev, {rows, m.N}, m.out));
    }
    return {.run = [=] {
        for (std::size_t i = 0; i < ws.size(); ++i) {
            linear(x, ws[i], m.fidelity, m.out, outs[i]);
        }
    }};
}

// Interleaved site's standalone call at rotating weight copies (same capped_copies rule as qwen_ds_rotating).
Case qwen_interleaved_rotating(
    ttnn::MeshDevice& dev, const QwenMatmul& m, std::uint32_t rows, std::uint32_t occurrences) {
    const Tensor x = rnd(dev, {rows, m.K}, m.x);
    const std::uint32_t copies = capped_copies(dev, occurrences, weight_bytes(m));
    std::vector<std::vector<Tensor>> weight_sets;
    weight_sets.reserve(copies);
    for (std::uint32_t c = 0; c < copies; ++c) {
        std::vector<Tensor> ws;
        ws.reserve(m.weights);
        for (std::uint32_t i = 0; i < m.weights; ++i) {
            ws.push_back(zeros(dev, {m.K, m.N}, m.w));
        }
        weight_sets.push_back(std::move(ws));
    }
    std::vector<Tensor> outs;
    outs.reserve(m.weights);
    for (std::uint32_t i = 0; i < m.weights; ++i) {
        outs.push_back(zeros(dev, {rows, m.N}, m.out));
    }
    const auto cursor = std::make_shared<std::size_t>(0);
    return {.run = [=] {
        const std::vector<Tensor>& ws = weight_sets[(*cursor)++ % weight_sets.size()];
        for (std::size_t i = 0; i < ws.size(); ++i) {
            linear(x, ws[i], m.fidelity, m.out, outs[i]);
        }
    }};
}

// ds::Linear matching dram_sharded_table.hpp, rotating across `copies` distinct DRAM-sharded weight sets so no rep
// in the trace reads the previous rep's weight.
Case qwen_ds_rotating(
    ttnn::MeshDevice& dev, const QwenMatmul& m, std::uint32_t readers, std::uint32_t rows, std::uint32_t occurrences) {
    const ds::Plan p = ds::plan(m.K, m.N, readers, 1, ds::device_facts(dev), m.out, m.w, m.x);
    const auto lin = std::make_shared<ds::Linear>(dev, p, rows, m.fidelity, m.out);
    const Tensor x = rnd(dev, {rows, m.K}, m.x);
    const std::uint32_t W = p.chunk_tiles * 32;
    const auto w_mem = ds::weight_memory_config(p, dev);
    const std::uint32_t copies = capped_copies(dev, occurrences, weight_bytes(m));
    std::vector<std::vector<Tensor>> weight_sets;
    weight_sets.reserve(copies);
    for (std::uint32_t c = 0; c < copies; ++c) {
        std::vector<Tensor> ws;
        ws.reserve(m.weights);
        for (std::uint32_t i = 0; i < m.weights; ++i) {
            ws.push_back(zeros(dev, {m.K, W}, m.w, Layout::TILE, w_mem));
        }
        weight_sets.push_back(std::move(ws));
    }
    std::vector<Tensor> outs;
    outs.reserve(m.weights);
    for (std::uint32_t i = 0; i < m.weights; ++i) {
        outs.push_back(zeros(dev, {rows, W}, m.out));
    }
    const auto cursor = std::make_shared<std::size_t>(0);
    return {.run = [=] {
        const std::size_t idx = (*cursor)++ % weight_sets.size();
        lin->run(x, weight_sets[idx], outs);
    }};
}

// The site's standalone call: QwenRoute::DsLinear through ds::Linear, else interleaved linear, at rotating copies.
Case qwen_site_rotating(
    ttnn::MeshDevice& dev, const QwenMatmul& m, std::uint32_t readers, std::uint32_t rows, std::uint32_t occurrences) {
    if (m.route == QwenRoute::DsLinear) {
        return qwen_ds_rotating(dev, m, readers, rows, occurrences);
    }
    return qwen_interleaved_rotating(dev, m, rows, occurrences);
}

// ds::Linear on the weight as Weights loads a table entry at `readers` (in0 counted at x's dtype); `in0_block_w`,
// when set, overrides the plan's (measure-only).
Case qwen_ds(
    ttnn::MeshDevice& dev,
    const QwenMatmul& m,
    std::uint32_t readers,
    std::uint32_t rows,
    std::optional<std::uint32_t> in0_block_w = std::nullopt) {
    ds::Plan p = ds::plan(m.K, m.N, readers, 1, ds::device_facts(dev), m.out, m.w, m.x);
    if (in0_block_w) {
        p.in0_block_w = *in0_block_w;
    }
    const auto lin = std::make_shared<ds::Linear>(dev, p, rows, m.fidelity, m.out);
    const Tensor x = rnd(dev, {rows, m.K}, m.x);
    // Random weights (N padded with zero columns), so the check against today's call on the same values means
    // something: ≈ 1e-7 is fp32 summation order, ≈ 1e-3 a lost x precision.
    const std::uint32_t W = p.chunk_tiles * 32;
    const std::vector<float> wv = normal(std::size_t{m.K} * m.N, 0.02f, 7);
    std::vector<float> padded(std::size_t{m.K} * W, 0.0f);
    for (std::size_t k = 0; k < m.K; ++k) {
        std::copy_n(
            wv.begin() + static_cast<std::ptrdiff_t>(k * m.N),
            m.N,
            padded.begin() + static_cast<std::ptrdiff_t>(k * W));
    }
    const Tensor w_today = upload(dev, wv, {m.K, m.N}, m.w);
    const Tensor w_ds = ttnn::to_memory_config(upload(dev, padded, {m.K, W}, m.w), ds::weight_memory_config(p, dev));
    std::vector<Tensor> ws, outs;
    for (std::uint32_t i = 0; i < m.weights; ++i) {
        ws.push_back(w_ds);
        outs.push_back(zeros(dev, {rows, W}, m.out));
    }
    return {
        .run = [=] { lin->run(x, ws, outs); },
        .check =
            [=] {
                const Tensor today = linear(x, w_today, m.fidelity, m.out);
                return rel_l2(slice(outs[0], {0, 0, 0, 0}, {1, 1, rows, m.N}), today);
            }};
}

// Qwen's lm_head [2048, 248320] in `chunks` DRAM-sharded weights at `readers` and `w_dtype`, as head.cpp runs it: each
// chunk's output copied back into its page view of one padded fp32 logits tensor, allocated per call (no untilize:
// the tail after the matmul is NARROW-OPS's). Keeps one weight copy (≈ 1 GB at BF16).
Case qwen_head(
    ttnn::MeshDevice& d,
    std::uint32_t chunks,
    std::uint32_t readers,
    std::optional<std::uint32_t> in0_block_w = std::nullopt,
    DataType w_dtype = DataType::BFLOAT8_B) {
    constexpr std::uint32_t K = 2048, vocab = 248320;
    ds::Plan p = ds::plan(K, vocab, readers, chunks, ds::device_facts(d), DataType::FLOAT32, w_dtype);
    if (in0_block_w) {
        p.in0_block_w = *in0_block_w;
    }
    const auto lin = std::make_shared<ds::Linear>(d, p, R, MathFidelity::HiFi4, DataType::FLOAT32);
    const Tensor x = rnd(d, {R, K}, DataType::BFLOAT16);
    std::vector<Tensor> ws;
    for (std::uint32_t c = 0; c < p.chunks; ++c) {
        ws.push_back(zeros(d, {K, p.chunk_tiles * 32}, w_dtype, Layout::TILE, ds::weight_memory_config(p, d)));
    }
    return {.run = [=, &d] {
        const Tensor logits = ttnn::create_device_tensor(
            tt::tt_metal::TensorSpec(
                shape({R, p.chunks * p.chunk_tiles * 32}),
                tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{})),
            &d);
        std::vector<Tensor> outs;
        outs.reserve(p.chunks);
        for (std::uint32_t c = 0; c < p.chunks; ++c) {
            outs.push_back(
                ttiom::dense::page_view(logits, shape({R, p.chunk_tiles * 32}), std::uint64_t{c} * p.chunk_tiles));
        }
        lin->run(x, ws, outs);
    }};
}

// Per family: today (GGUF BF16 weights at the site's fidelity, rotating weight copies, through the site's standalone
// call), bfp8-today (old Pack format at the site's format fidelity), bfp8-site (BFP8_b at the site's format fidelity
// for old BF16 Pack families), ds-w1/w2-reshard at R = 32; prefill-today and prefill-unshard-w1/w2 at 2,048 rows.
// The standalone dense sites (research/site-inventory.md), at the default qwen4.fp32 (hc,qsa,indexer,router) and
// their standalone call boundary: one table for both the qwen_* rotating baselines and the dense_stream/* sweep
// candidates. `name` is the dense_stream site name; the qwen_* family is "qwen_<qwen_family or name>". readers is
// the dram_sharded_table.hpp baseline (DsLinear), occurrences the rotating weight copies per decode step,
// legacy_k_block the old consumer's K block (ds::plan's in0_block_w for dram_sharded_table.hpp sites, ttnn::matmul's
// 1D in0_block_w = 2 for every even Kt here for interleaved sites).
struct QwenDenseSite {
    const char* name;
    const char* qwen_family = nullptr;  // default: name
    std::uint32_t K = 0, N = 0;
    DataType x = DataType::BFLOAT16, out = DataType::BFLOAT16;
    DataType pack_w = DataType::BFLOAT16;  // the old Pack weight dtype
    QwenRoute route = QwenRoute::DsLinear;
    std::uint32_t readers = 0;
    std::uint32_t occurrences = 0;
    std::uint32_t weights = 1;
    std::uint32_t legacy_k_block = 0;
    MathFidelity bfp8_fid = MathFidelity::HiFi4;  // the site's fidelity for a BFP8_b weight
};

const std::vector<QwenDenseSite>& qwen_dense_sites() {
    const auto hifi2 = MathFidelity::HiFi2, hifi4 = MathFidelity::HiFi4;
    const auto fp32 = DataType::FLOAT32, bf16 = DataType::BFLOAT16, bfp8 = DataType::BFLOAT8_B;
    static const std::vector<QwenDenseSite> sites = {
        // src/model/dense/gr.cpp, dram_sharded_table.hpp (40 layers × 2 down_inject, 1 final mix; standalone unfused)
        {.name = "gr_down",
         .K = 8192,
         .N = 384,
         .x = fp32,
         .out = fp32,
         .pack_w = bf16,
         .route = QwenRoute::DsLinear,
         .readers = 1,
         .occurrences = 80,
         .legacy_k_block = 8,
         .bfp8_fid = hifi4},
        {.name = "gr_final",
         .K = 8192,
         .N = 256,
         .x = fp32,
         .out = fp32,
         .pack_w = bf16,
         .route = QwenRoute::DsLinear,
         .readers = 1,
         .occurrences = 1,
         .legacy_k_block = 8,
         .bfp8_fid = hifi4},
        {.name = "gr_up",
         .K = 256,
         .N = 8192,
         .x = fp32,
         .out = fp32,
         .pack_w = bfp8,
         .route = QwenRoute::Interleaved,
         .readers = 1,
         .occurrences = 80,
         .legacy_k_block = 2,
         .bfp8_fid = hifi4},
        // src/model/dense/gdn.cpp, dram_sharded_table.hpp (30 GDN layers)
        {.name = "gdn_qkv",
         .K = 2048,
         .N = 8192,
         .x = bf16,
         .out = bf16,
         .pack_w = bfp8,
         .route = QwenRoute::DsLinear,
         .readers = 2,
         .occurrences = 30,
         .legacy_k_block = 2,
         .bfp8_fid = hifi4},
        {.name = "gdn_z",
         .K = 2048,
         .N = 4096,
         .x = bf16,
         .out = bf16,
         .pack_w = bfp8,
         .route = QwenRoute::DsLinear,
         .readers = 2,
         .occurrences = 30,
         .legacy_k_block = 2,
         .bfp8_fid = hifi4},
        {.name = "gdn_out",
         .K = 4096,
         .N = 2048,
         .x = bf16,
         .out = fp32,
         .pack_w = bf16,
         .route = QwenRoute::DsLinear,
         .readers = 2,
         .occurrences = 30,
         .legacy_k_block = 4,
         .bfp8_fid = hifi4},
        // src/model/dense/qsa.cpp, dram_sharded_table.hpp (10 QSA layers; q_proj standalone is an interleaved matmul)
        {.name = "qsa_q",
         .K = 2048,
         .N = 8192,
         .x = fp32,
         .out = fp32,
         .pack_w = bfp8,
         .route = QwenRoute::Interleaved,
         .readers = 2,
         .occurrences = 10,
         .legacy_k_block = 2,
         .bfp8_fid = hifi4},
        {.name = "qsa_o",
         .K = 4096,
         .N = 2048,
         .x = fp32,
         .out = fp32,
         .pack_w = bf16,
         .route = QwenRoute::DsLinear,
         .readers = 2,
         .occurrences = 10,
         .legacy_k_block = 4,
         .bfp8_fid = hifi4},
        {.name = "qsa_k",
         .K = 2048,
         .N = 512,
         .x = fp32,
         .out = fp32,
         .pack_w = bfp8,
         .route = QwenRoute::DsLinear,
         .readers = 2,
         .occurrences = 10,
         .legacy_k_block = 2,
         .bfp8_fid = hifi4},
        {.name = "qsa_v",
         .K = 2048,
         .N = 512,
         .x = fp32,
         .out = bf16,
         .pack_w = bfp8,
         .route = QwenRoute::DsLinear,
         .readers = 2,
         .occurrences = 10,
         .legacy_k_block = 2,
         .bfp8_fid = hifi4},
        {.name = "qsa_index",
         .qwen_family = "qsa_index_qk",
         .K = 2048,
         .N = 640,
         .x = fp32,
         .out = fp32,
         .pack_w = bfp8,
         .route = QwenRoute::DsLinear,
         .readers = 2,
         .occurrences = 10,
         .legacy_k_block = 2,
         .bfp8_fid = hifi4},
        // src/model/dense/shared_expert.cpp, dram_sharded_table.hpp (40 layers; BF16 HiFi4, BFP8_b HiFi2)
        {.name = "se_gate_up",
         .K = 2048,
         .N = 512,
         .x = bf16,
         .out = bf16,
         .pack_w = bfp8,
         .route = QwenRoute::DsLinear,
         .readers = 2,
         .occurrences = 40,
         .weights = 2,
         .legacy_k_block = 2,
         .bfp8_fid = hifi2},
        {.name = "se_down",
         .K = 512,
         .N = 2048,
         .x = bf16,
         .out = bf16,
         .pack_w = bfp8,
         .route = QwenRoute::DsLinear,
         .readers = 2,
         .occurrences = 40,
         .legacy_k_block = 1,
         .bfp8_fid = hifi2},
        // src/model/dense/engram_add.cpp (one PLE layer, direct interleaved matmuls at HiFi4; bf16 -> fp32)
        {.name = "ple_key",
         .K = 2048,
         .N = 8192,
         .x = bf16,
         .out = fp32,
         .pack_w = bfp8,
         .route = QwenRoute::Interleaved,
         .readers = 2,
         .occurrences = 1,
         .legacy_k_block = 2,
         .bfp8_fid = hifi4},
        {.name = "ple_value",
         .K = 2048,
         .N = 2048,
         .x = bf16,
         .out = fp32,
         .pack_w = bfp8,
         .route = QwenRoute::Interleaved,
         .readers = 2,
         .occurrences = 1,
         .legacy_k_block = 2,
         .bfp8_fid = hifi4},
        // src/model/dense/drafter.cpp (mtp.* tops, interleaved; fp32 -> fp32 at HiFi4 under qwen4.fp32.hc)
        {.name = "drafter_fc_embedding",
         .K = 2048,
         .N = 2048,
         .x = fp32,
         .out = fp32,
         .pack_w = bfp8,
         .route = QwenRoute::Interleaved,
         .readers = 2,
         .occurrences = 1,
         .legacy_k_block = 2,
         .bfp8_fid = hifi4},
        {.name = "drafter_fc_hidden",
         .K = 2048,
         .N = 2048,
         .x = fp32,
         .out = fp32,
         .pack_w = bfp8,
         .route = QwenRoute::Interleaved,
         .readers = 2,
         .occurrences = 1,
         .legacy_k_block = 2,
         .bfp8_fid = hifi4},
    };
    return sites;
}

void add_qwen_matmuls(Table& t) {
    const auto hifi2 = MathFidelity::HiFi2, hifi4 = MathFidelity::HiFi4;
    const auto fp32 = DataType::FLOAT32, bf16 = DataType::BFLOAT16, bfp8 = DataType::BFLOAT8_B;
    for (const auto& e : qwen_dense_sites()) {
        const std::string f = "qwen_" + std::string(e.qwen_family != nullptr ? e.qwen_family : e.name);
        const QwenMatmul bf16m{e.K, e.N, bf16, e.x, e.out, hifi4, e.weights, e.route};
        const QwenMatmul bfp8m{e.K, e.N, bfp8, e.x, e.out, e.bfp8_fid, e.weights, e.route};
        const QwenMatmul pack = e.pack_w == bfp8 ? bfp8m : bf16m;
        const std::uint32_t readers = e.readers, occ = e.occurrences;
        const double bf16_bytes = weight_bytes(bf16m);
        const double pack_bytes = weight_bytes(pack);
        const double bfp8_bytes = weight_bytes(bfp8m);
        t.push_back({f + "/today", 20, bf16_bytes, [bf16m, readers, occ](ttnn::MeshDevice& d) {
                         return qwen_site_rotating(d, bf16m, readers, R, occ);
                     }});
        t.push_back({f + "/bfp8-today", 20, pack_bytes, [pack, readers, occ](ttnn::MeshDevice& d) {
                         return qwen_site_rotating(d, pack, readers, R, occ);
                     }});
        if (e.pack_w == bf16) {
            t.push_back({f + "/bfp8-site", 20, bfp8_bytes, [bfp8m, readers, occ](ttnn::MeshDevice& d) {
                             return qwen_site_rotating(d, bfp8m, readers, R, occ);
                         }});
        }
        // Matching BFP8_b rotating baselines at the other swept fidelities (the site's own fidelity is bfp8-today or
        // bfp8-site above).
        for (const auto& [fid_name, fid] : std::vector<std::pair<const char*, MathFidelity>>{
                 {"hifi4", hifi4}, {"hifi2", hifi2}, {"lofi", MathFidelity::LoFi}}) {
            if (fid == e.bfp8_fid) {
                continue;
            }
            QwenMatmul alt = bfp8m;
            alt.fidelity = fid;
            t.push_back({f + "/bfp8-" + fid_name, 20, bfp8_bytes, [alt, readers, occ](ttnn::MeshDevice& d) {
                             return qwen_site_rotating(d, alt, readers, R, occ);
                         }});
        }
        for (const std::uint32_t r : {1U, 2U}) {
            t.push_back({f + "/ds-w" + std::to_string(r) + "-reshard", 20, pack_bytes, [pack, r](ttnn::MeshDevice& d) {
                             return qwen_ds(d, pack, r, R);
                         }});
        }
        t.push_back(
            {f + "/prefill-today",
             2,
             bf16_bytes,
             [bf16m](ttnn::MeshDevice& d) { return qwen_today(d, bf16m, kChunk); },
             kChunk});
        t.push_back(
            {f + "/prefill-bfp8-today",
             2,
             bfp8_bytes,
             [bfp8m](ttnn::MeshDevice& d) { return qwen_today(d, bfp8m, kChunk); },
             kChunk});
        for (const std::uint32_t r : {1U, 2U}) {
            t.push_back(
                {f + "/prefill-unshard-w" + std::to_string(r),
                 2,
                 pack_bytes,
                 [pack, r](ttnn::MeshDevice& d) { return qwen_ds(d, pack, r, kChunk); },
                 kChunk});
        }
    }
    // Measure-only: in0_block_w other than ds::plan's (8 for GR down; 2 for the head).
    const QwenMatmul gr_down{8192, 384, bf16, fp32, fp32, hifi4};
    for (const std::uint32_t bw : {4U, 16U}) {
        t.push_back(
            {"qwen_gr_down/ds-w1-reshard-bw" + std::to_string(bw),
             20,
             weight_bytes(gr_down),
             [gr_down, bw](ttnn::MeshDevice& d) { return qwen_ds(d, gr_down, 1, R, bw); }});
    }
    // src/model/dense/head.cpp, dram_sharded_table.hpp:16,29: BF16 7 chunks (GGUF), BFP8_B 5 chunks (old Pack).
    const double head_bf16_bytes = 2.0 * 2048 * 248320;
    const double head_bfp8_bytes = 1.0625 * 2048 * 248320;
    t.push_back({"qwen_head/today", 4, head_bf16_bytes, [](ttnn::MeshDevice& d) {
                     return qwen_head(d, 7, 2, std::nullopt, DataType::BFLOAT16);
                 }});
    t.push_back({"qwen_head/bfp8-today", 4, head_bfp8_bytes, [](ttnn::MeshDevice& d) {
                     return qwen_head(d, 5, 2, std::nullopt, DataType::BFLOAT8_B);
                 }});
    for (const std::uint32_t chunks : {4U, 5U, 6U, 7U}) {
        for (const std::uint32_t r : {1U, 2U}) {
            t.push_back(
                {"qwen_head/ds-" + std::to_string(chunks) + "chunks-w" + std::to_string(r),
                 4,
                 head_bfp8_bytes,
                 [chunks, r](ttnn::MeshDevice& d) { return qwen_head(d, chunks, r); }});
        }
    }
    for (const std::uint32_t bw : {1U, 4U, 8U}) {
        t.push_back({"qwen_head/ds-5chunks-w2-bw" + std::to_string(bw), 4, head_bfp8_bytes, [bw](ttnn::MeshDevice& d) {
                         return qwen_head(d, 5, 2, bw);
                     }});
    }
}

// ---- wo_a: the grouped [1,8,R,4096] · [1,8,4096,1024] (attention.cpp) ---------------------------------------------

Case wo_a_today(ttnn::MeshDevice& d, std::uint32_t rows) {
    const Tensor a = rnd(d, {1, 8, rows, 4096}, DataType::BFLOAT16);
    const Tensor w = zeros(d, {1, 8, 4096, 1024}, DataType::BFLOAT16);
    const Tensor o = zeros(d, {1, 8, rows, 1024}, DataType::BFLOAT16);
    const auto lofi = matmul_config(MathFidelity::LoFi);
    return {.run = [=] { ds::batched_matmul(a, w, lofi, o); }};
}

// The weight height-sharded over the banks, one group per bank (ds::plan_batched), through ds::BatchedLinear; with
// `direct`, today's ttnn::matmul on that weight.
Case wo_a_ds(ttnn::MeshDevice& d, std::uint32_t rows, bool direct = false) {
    const ds::BatchedPlan p = ds::plan_batched(8, 4096, 1024, ds::device_facts(d));
    const auto lin = std::make_shared<ds::BatchedLinear>(d, p, rows, MathFidelity::LoFi);
    const Tensor a = rnd(d, {1, 8, rows, 4096}, DataType::BFLOAT16);
    const Tensor w =
        zeros(d, {1, 8, 4096, 1024}, DataType::BFLOAT16, Layout::TILE, ds::batched_weight_memory_config(p, d));
    const Tensor o = zeros(d, {1, 8, rows, 1024}, DataType::BFLOAT16);
    const auto lofi = matmul_config(MathFidelity::LoFi);
    if (direct) {
        return {.run = [=] { ds::batched_matmul(a, w, lofi, o); }};
    }
    return {.run = [=] { lin->run(a, w, o); }};
}

void add_wo_a(Table& t) {
    const double bytes = 2.0 * 8 * 4096 * 1024;
    t.push_back({"wo_a/today", 10, bytes, [](ttnn::MeshDevice& d) { return wo_a_today(d, R); }});
    t.push_back({"wo_a/batched-ds-bw4-reshard", 10, bytes, [](ttnn::MeshDevice& d) { return wo_a_ds(d, R); }});
    t.push_back({"wo_a/eight-separate", 10, bytes, [](ttnn::MeshDevice& d) {
                     std::vector<Tensor> as, ws, os;
                     for (int g = 0; g < 8; ++g) {
                         as.push_back(rnd(d, {R, 4096}, DataType::BFLOAT16));
                         ws.push_back(zeros(d, {4096, 1024}, DataType::BFLOAT16));
                         os.push_back(zeros(d, {R, 1024}, DataType::BFLOAT16));
                     }
                     return Case{.run = [=] {
                         for (std::size_t g = 0; g < 8; ++g) {
                             linear(as[g], ws[g], MathFidelity::LoFi, std::nullopt, os[g]);
                         }
                     }};
                 }});
    t.push_back({"wo_a/prefill-today", 2, bytes, [](ttnn::MeshDevice& d) { return wo_a_today(d, kChunk); }, kChunk});
    t.push_back(
        {"wo_a/prefill-direct", 2, bytes, [](ttnn::MeshDevice& d) { return wo_a_ds(d, kChunk, true); }, kChunk});
    t.push_back({"wo_a/prefill-unshard", 2, bytes, [](ttnn::MeshDevice& d) { return wo_a_ds(d, kChunk); }, kChunk});
}

// ---- head: [R,5120] · [5120,129280] fp32 HiFi4 (head.cpp) ---------------------------------------------------------

constexpr std::uint32_t kDim = 5120, kVocab = 129280;

void add_head(Table& t) {
    const double bytes = 2.0 * kDim * kVocab;
    const WeightMatmul head{kDim, kVocab, MathFidelity::HiFi4, DataType::FLOAT32};
    t.push_back({"head/today", 4, bytes, [head](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kDim}, DataType::BFLOAT16);
                     const Tensor w = zeros(d, {kDim, kVocab}, DataType::BFLOAT16);
                     return Case{.run = [=] { linear(x, w, head.fidelity, head.out_dtype); }};
                 }});
    // N in `chunks` DRAM-sharded weights (the whole N's output does not fit the cores' L1), 2 readers per bank.
    for (const std::uint32_t chunks : {8U, 10U}) {
        t.push_back(
            {"head/ds-" + std::to_string(chunks) + "chunks-w2-reshard", 4, bytes, [head, chunks](ttnn::MeshDevice& d) {
                 return weight_ds(d, head, 2, chunks, R);
             }});
    }
    // As head.cpp: each chunk's output copied into its page view of one padded [32, chunks · chunk] fp32 logits
    // buffer, allocated per call, then the untilize of the vocabulary's pages (head_tail/untilize's work).
    t.push_back(
        {"head/ds-8chunks-view", 4, bytes, [head](ttnn::MeshDevice& d) {
             const ds::Plan p = ds::plan(kDim, kVocab, 2, 8, ds::device_facts(d), DataType::FLOAT32);
             const auto lin = std::make_shared<ds::Linear>(d, p, R, head.fidelity, DataType::FLOAT32);
             const Tensor x = rnd(d, {R, kDim}, DataType::BFLOAT16);
             std::vector<Tensor> ws;
             ws.reserve(p.chunks);
             for (std::uint32_t c = 0; c < p.chunks; ++c) {
                 ws.push_back(zeros(
                     d, {kDim, p.chunk_tiles * 32}, DataType::BFLOAT16, Layout::TILE, ds::weight_memory_config(p, d)));
             }
             return Case{.run = [=, &d] {
                 const Tensor logits = ttnn::create_device_tensor(
                     tt::tt_metal::TensorSpec(
                         shape({R, p.chunks * p.chunk_tiles * 32}),
                         tt::tt_metal::TensorLayout(
                             DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{})),
                     &d);
                 std::vector<Tensor> outs;
                 outs.reserve(p.chunks);
                 for (std::uint32_t c = 0; c < p.chunks; ++c) {
                     outs.push_back(ttiom::dense::page_view(
                         logits, shape({R, p.chunk_tiles * 32}), std::uint64_t{c} * p.chunk_tiles));
                 }
                 lin->run(x, ws, outs);
                 ttnn::untilize(ttiom::dense::page_view(logits, shape({R, kVocab})));
             }};
         }});
}

constexpr std::uint32_t kStreamsW = 4 * kDim;  // 20480
constexpr auto kPitch = static_cast<std::uint32_t>(ttiom::dense::kColumnPitch);

// ---- rms: rms_scale's Σ x² over a row of fp32 (hc.cpp rms_scale) -------------------------------------------------

void add_rms(Table& t) {
    const auto sumsq = [](const Tensor& x) { return ttnn::sum(ttnn::multiply(x, x), -1, true); };
    t.push_back({"rms/today", 20, 0, [sumsq](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
                     return Case{.run = [=] { sumsq(x); }};
                 }});
    // Row sums of S page-view slices [1,S,R,20480/S], then the sum over the S.
    for (const std::uint32_t S : {20U, 40U}) {
        t.push_back({"rms/ksplit-S" + std::to_string(S), 20, 0, [S, sumsq](ttnn::MeshDevice& d) {
                         const Tensor x = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
                         const PageView xv = page_view(x, {1, S, R, kStreamsW / S});
                         return Case{
                             .run = [=] { ttnn::sum(sumsq(xv.view), 1, true); },
                             .check = [=] { return rel_l2(ttnn::sum(sumsq(xv.view), 1, true), sumsq(x)); }};
                     }});
    }
    // A 5120-wide row (block_norm's statistic), for reference.
    t.push_back({"sum5120/today", 20, 0, [sumsq](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kDim}, DataType::FLOAT32);
                     return Case{.run = [=] { sumsq(x); }};
                 }});
    t.push_back({"sum5120/ksplit-S5", 20, 0, [sumsq](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kDim}, DataType::FLOAT32);
                     const PageView xv = page_view(x, {1, 5, R, kDim / 5});
                     return Case{
                         .run = [=] { ttnn::sum(sumsq(xv.view), 1, true); },
                         .check = [=] { return rel_l2(ttnn::sum(sumsq(xv.view), 1, true), sumsq(x)); }};
                 }});
}

// ---- hc_column: the composites' column(mix, c) and the products with it (hc_reference pre, post) -------------------

void add_hc_column(Table& t) {
    // today: hc_reference::column of a mix at the column pitch, a tile-aligned slice
    t.push_back({"hc_column/today", 20, 0, [](ttnn::MeshDevice& d) {
                     const Tensor mix = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32);
                     return Case{.run = [=] { hc_reference::column(mix, 2); }};
                 }});
    // unaligned: the slice of a [R,4] fp32 mix before the pitch (untilize, slice, tilize inside the op)
    t.push_back({"hc_column/unaligned", 20, 0, [](ttnn::MeshDevice& d) {
                     const Tensor mix = rnd(d, {R, 4}, DataType::FLOAT32);
                     return Case{.run = [=] { slice(mix, {0, 0, 0, 2}, {1, 1, R, 3}); }};
                 }});
    const auto operands = [](ttnn::MeshDevice& d) {
        const Tensor mix = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32);
        return std::array<Tensor, 3>{
            rnd(d, {R, kDim}, DataType::FLOAT32), hc_reference::column(mix, 2), zeros(d, {R, kDim}, DataType::FLOAT32)};
    };
    t.push_back({"hc_column/multiply", 20, 0, [operands](ttnn::MeshDevice& d) {
                     const auto [x, col, y] = operands(d);
                     return Case{.run = [=] { ttnn::multiply(x, col, std::nullopt, std::nullopt, y); }};
                 }});
    t.push_back({"hc_column/addcmul", 20, 0, [operands](ttnn::MeshDevice& d) {
                     const auto [x, col, y] = operands(d);
                     return Case{.run = [=] { ttnn::addcmul(y, x, col, 1.0f, std::nullopt, y); }};
                 }});
}

// ---- the head's tail: logits untilize + copy, argmax (head.cpp:106-108) -------------------------------------------

void add_head_tail(Table& t) {
    t.push_back({"head_tail/untilize-copy", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor logits = rnd(d, {R, kVocab}, DataType::FLOAT32);
                     const Tensor rm = zeros(d, {R, kVocab}, DataType::FLOAT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttnn::copy(ttnn::untilize(logits), rm); }};
                 }});
    t.push_back({"head_tail/untilize", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor logits = rnd(d, {R, kVocab}, DataType::FLOAT32);
                     return Case{.run = [=] { ttnn::untilize(logits); }};
                 }});
    t.push_back({"argmax/today-32rows", 4, 0, [](ttnn::MeshDevice& d) {
                     const Tensor rm = rnd(d, {R, kVocab}, DataType::FLOAT32, 1.0f, Layout::ROW_MAJOR);
                     const Tensor am = zeros(d, {R, 1}, DataType::UINT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttnn::argmax(rm, -1, true, std::nullopt, std::nullopt, am); }};
                 }});
    t.push_back({"argmax/one-row", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor rm = rnd(d, {1, kVocab}, DataType::FLOAT32, 1.0f, Layout::ROW_MAJOR);
                     const Tensor am = zeros(d, {1, 1}, DataType::UINT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttnn::argmax(rm, -1, true, std::nullopt, std::nullopt, am); }};
                 }});
    t.push_back({"argmax/slice-row0", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor rm = rnd(d, {R, kVocab}, DataType::FLOAT32, 1.0f, Layout::ROW_MAJOR);
                     const Tensor am = zeros(d, {1, 1}, DataType::UINT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] {
                         ttnn::argmax(
                             slice(rm, {0, 0, 0, 0}, {1, 1, 1, kVocab}), -1, true, std::nullopt, std::nullopt, am);
                     }};
                 }});
    t.push_back({"head_tail/qwen-row1-argmax", 10, 0, [](ttnn::MeshDevice& d) {
                     constexpr std::uint32_t qvocab = 248'320;
                     const Tensor logits = zeros(d, {R, qvocab}, DataType::FLOAT32);
                     std::vector<std::uint32_t> rv(R, ttiom::ops::skip_row);
                     rv[0] = 0;
                     const Tensor rows = Tensor::from_vector(
                         std::move(rv),
                         tt::tt_metal::TensorSpec(
                             ttnn::Shape({R}),
                             tt::tt_metal::TensorLayout(
                                 DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                         &d);
                     const Tensor head = zeros(d, {1, qvocab}, DataType::FLOAT32, Layout::ROW_MAJOR);
                     const Tensor am = zeros(d, {1, 1}, DataType::UINT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] {
                         ttiom::ops::read_tile_rows(logits, rows, head);
                         ttnn::argmax(head, -1, true, std::nullopt, std::nullopt, am);
                     }};
                 }});
}

// ---- tile_row_read: ttiom::ops::read_tile_rows of Qwen's fp32 TILE logits [32, 248,320] (OP-TILE-ROW-READ) -------
// row1: H's head row into [1, vocab]; rows<n>: rows [0, n) into [n, vocab] (row by row below
// tile_row_read_dense_rows, else dense); against today's untilize + copy and an
// untilize transient + write_rows of one row, at the same vocabulary (head_tail/* is at 129,280).

void add_tile_row_read(Table& t) {
    constexpr std::uint32_t vocab = 248'320;  // Qwen's
    // n rows: H's head row (the step's last) into [1, vocab] at n = 1, else rows [0, n) into [n, vocab].
    const auto table = [](ttnn::MeshDevice& d, std::uint32_t n) {
        std::vector<std::uint32_t> v(R, ttiom::ops::skip_row);
        if (n == 1) {
            v[R - 1] = 0;
        } else {
            std::iota(v.begin(), v.begin() + n, 0U);
        }
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({R}),
            tt::tt_metal::TensorLayout(DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        return Tensor::from_vector(std::move(v), spec, &d);
    };
    for (const std::uint32_t n : {1U, 2U, 3U, 4U, 8U, R}) {
        const std::string name = n == 1 ? "tile_row_read/row1" : "tile_row_read/rows" + std::to_string(n);
        t.push_back({name, 10, 0, [=](ttnn::MeshDevice& d) {
                         const Tensor logits = rnd(d, {R, vocab}, DataType::FLOAT32);
                         const Tensor rows = table(d, n);
                         const Tensor out = zeros(d, {n, vocab}, DataType::FLOAT32, Layout::ROW_MAJOR);
                         const Tensor want = zeros(d, {n, vocab}, DataType::FLOAT32, Layout::ROW_MAJOR);
                         return Case{
                             .run = [=] { ttiom::ops::read_tile_rows(logits, rows, out); },
                             .differing =
                                 [=] {
                                     ttiom::ops::write_rows(ttnn::untilize(logits), rows, want, 0);
                                     ttiom::ops::read_tile_rows(logits, rows, out);
                                     return differing(out, want);
                                 },
                             .against = "untilize",
                             .bound = 0};
                     }});
    }
    t.push_back({"tile_row_read/untilize-copy", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor logits = rnd(d, {R, vocab}, DataType::FLOAT32);
                     const Tensor rm = zeros(d, {R, vocab}, DataType::FLOAT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttnn::copy(ttnn::untilize(logits), rm); }};
                 }});
    t.push_back({"tile_row_read/untilize-write_rows", 10, 0, [=](ttnn::MeshDevice& d) {
                     const Tensor logits = rnd(d, {R, vocab}, DataType::FLOAT32);
                     const Tensor rows = table(d, 1);
                     const Tensor out = zeros(d, {1, vocab}, DataType::FLOAT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttiom::ops::write_rows(ttnn::untilize(logits), rows, out, 0); }};
                 }});
}

// ---- untilize_row_scatter/*: fused untilize + row-scatter for Qwen prefill MoE y -> yall (W = 2,048, T = 16,384,
// ~79% valid scattered rows), against ttnn::untilize + ops::write_rows -----------------------------------------------

void add_untilize_row_scatter(Table& t) {
    constexpr std::uint32_t W = 2048;
    constexpr std::uint32_t T = 16384;
    const auto make_ids = [](std::uint32_t r) {
        std::mt19937_64 rng(0x5CA77E00ULL + r);
        std::vector<std::uint32_t> pool(T);
        std::iota(pool.begin(), pool.end(), 0U);
        for (std::uint32_t i = 0; i < r && i < T; ++i) {
            std::swap(pool[i], pool[i + rng() % (T - i)]);
        }
        std::vector<std::uint32_t> ids(r, ttiom::ops::skip_row);
        std::uint32_t valid = 0;
        for (std::uint32_t i = 0; i < r; ++i) {
            if (rng() % 100 < 79) {
                ids[i] = pool[i];
                ++valid;
            }
        }
        return std::pair{std::move(ids), valid};
    };
    const auto ids_tensor = [](ttnn::MeshDevice& d, const std::vector<std::uint32_t>& v) {
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({static_cast<std::uint32_t>(v.size())}),
            tt::tt_metal::TensorLayout(DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        return Tensor::from_vector(v, spec, &d);
    };
    for (const std::uint32_t r : {4096U, 2048U, 1024U, 512U, 128U, 32U}) {
        const auto [ids, valid] = make_ids(r);
        const double bytes = static_cast<double>(std::uint64_t{r} + valid) * W * 4;
        const std::string name = "untilize_row_scatter/r" + std::to_string(r);
        t.push_back({name, 10, bytes, [=](ttnn::MeshDevice& d) {
                         const Tensor src = rnd(d, {r, W}, DataType::FLOAT32);
                         const Tensor rows = ids_tensor(d, ids);
                         const Tensor out = zeros(d, {T, W}, DataType::FLOAT32, Layout::ROW_MAJOR);
                         const Tensor want = zeros(d, {T, W}, DataType::FLOAT32, Layout::ROW_MAJOR);
                         return Case{
                             .run = [=] { ttiom::ops::untilize_row_scatter(src, rows, out, 0); },
                             .differing =
                                 [=] {
                                     ttiom::ops::write_rows(ttnn::untilize(src), rows, want, 0);
                                     ttiom::ops::untilize_row_scatter(src, rows, out, 0);
                                     return differing(out, want);
                                 },
                             .against = "untilize+write_rows",
                             .bound = 0};
                     }});
    }
    for (const std::uint32_t r : {4096U, 1024U}) {
        const auto [ids, valid] = make_ids(r);
        const double bytes = static_cast<double>(std::uint64_t{r} + valid) * W * 4;
        const std::string name = "untilize_row_scatter/untilize-write_rows-r" + std::to_string(r);
        t.push_back({name, 10, bytes, [=](ttnn::MeshDevice& d) {
                         const Tensor src = rnd(d, {r, W}, DataType::FLOAT32);
                         const Tensor rows = ids_tensor(d, ids);
                         const Tensor out = zeros(d, {T, W}, DataType::FLOAT32, Layout::ROW_MAJOR);
                         return Case{.run = [=] { ttiom::ops::write_rows(ttnn::untilize(src), rows, out, 0); }};
                     }});
    }
}

// ---- qwen_*: Qwen's narrow decode ops (NARROW-OPS), at R = 32 and the Pack's dtypes (a, b, the SE gate and the
// router bf16) -------------------------------------------------------------------------------------------------------
// qwen_gdn_ab (gdn.cpp project: in_proj_a and in_proj_b), qwen_se_scalar_gate (shared_expert.cpp's g), qwen_router
// (router.cpp's logits) and qwen_router_softmax: x [32, 2,048] bf16, fp32 out at HiFi4, as Qwen's stages call
// ttnn::matmul. A merged variant's columns are checked bitwise against the separate calls. qwen_rope32: qsa.cpp
// rope32's two x·trans64 matmuls at H heads. qwen_head_tail: head.cpp after lm_head at Qwen's vocabulary.

constexpr std::uint32_t kQwenWidth = 2048, kQwenExperts = 256, kQwenVocab = 248320, kQwenRot = 64;

void qwen_matmul(
    const Tensor& a, const Tensor& w, const Tensor& out, const std::optional<mm::MatmulProgramConfig>& config = {}) {
    ttnn::matmul(
        a,
        w,
        false,
        false,
        std::nullopt,
        out.dtype(),
        config,
        std::nullopt,
        matmul_config(MathFidelity::HiFi4),
        std::nullopt,
        std::nullopt,
        out);
}

// A 1-D multicast-in0 config for one tile row of x and one output tile per core, x's K in blocks of `block` tiles
// (the variants' -bw<block>).
mm::MatmulProgramConfig one_row_config(ttnn::MeshDevice& d, std::uint32_t block) {
    return mm::MatmulMultiCoreReuseMultiCast1DProgramConfig{
        .compute_with_storage_grid_size = d.compute_with_storage_grid_size(),
        .in0_block_w = block,
        .out_subblock_h = 1,
        .out_subblock_w = 1,
        .out_block_h = 1,
        .out_block_w = 1,
        .per_core_M = 1,
        .per_core_N = 1,
        .fuse_batch = true,
        .fused_activation = std::nullopt,
        .mcast_in0 = true,
        .hop_cores = {}};
}

std::optional<mm::MatmulProgramConfig> block_config(ttnn::MeshDevice& d, std::uint32_t block) {
    return block == 0 ? std::nullopt : std::optional(one_row_config(d, block));
}

std::string block_tag(std::uint32_t block) { return block == 0 ? "" : "-bw" + std::to_string(block); }

std::uint32_t dram_banks(ttnn::MeshDevice& d) { return d.allocator()->get_num_banks(BufferType::DRAM); }

// Bits differing between columns [from, from + width) of t (a [R, ·] TILE) and want.
std::size_t columns_differing(const Tensor& t, std::uint32_t from, std::uint32_t width, const Tensor& want) {
    return differing(slice(t, {0, 0, 0, from}, {1, 1, R, from + width}), want);
}

// Host: [K, n_i] row-major blocks side by side at tile column offsets `at` (in columns), zeros elsewhere, width
// `width`.
std::vector<float> side_by_side(
    std::uint32_t K,
    std::uint32_t width,
    const std::vector<std::pair<std::uint32_t, const std::vector<float>*>>& blocks,
    const std::vector<std::uint32_t>& widths) {
    std::vector<float> out(std::size_t{K} * width, 0.0f);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto [at, v] = blocks[i];
        for (std::uint32_t k = 0; k < K; ++k) {
            std::copy_n(
                v->begin() + std::ptrdiff_t{k} * widths[i], widths[i], out.begin() + std::ptrdiff_t{k} * width + at);
        }
    }
    return out;
}

void add_qwen_gdn_ab(Table& t) {
    constexpr std::uint32_t kN = 32;
    const double bytes = 2.0 * 2 * kQwenWidth * kN;
    struct Ab {
        std::vector<float> va, vb;
        Tensor x, wa, wb, a, b;
    };
    const auto ab = [](ttnn::MeshDevice& d) {
        std::vector<float> va = normal(kQwenWidth * kN, 0.02f, 11), vb = normal(kQwenWidth * kN, 0.02f, 12);
        const Tensor wa = upload(d, va, {kQwenWidth, kN}, DataType::BFLOAT16);
        const Tensor wb = upload(d, vb, {kQwenWidth, kN}, DataType::BFLOAT16);
        return Ab{
            std::move(va),
            std::move(vb),
            rnd(d, {R, kQwenWidth}, DataType::BFLOAT16),
            wa,
            wb,
            zeros(d, {R, kN}, DataType::FLOAT32),
            zeros(d, {R, kN}, DataType::FLOAT32)};
    };
    t.push_back({"qwen_gdn_ab/today-2calls", 20, bytes, [ab](ttnn::MeshDevice& d) {
                     const Ab o = ab(d);
                     return Case{.run = [=] {
                         qwen_matmul(o.x, o.wa, o.a);
                         qwen_matmul(o.x, o.wb, o.b);
                     }};
                 }});
    // a at tile column 0 and b at tile column `gap` + 1 of one weight, the rest zero; the output's columns checked
    // bitwise against the two calls. gap 0: [2,048, 64]; gap banks − 1: b's output tile is page `banks`, so a and b
    // are page views of one DRAM-interleaved output (a view starts in bank 0), what the stage can use.
    std::vector<std::pair<bool, std::uint32_t>> variants = {{false, 0}, {true, 0}};
    for (const std::uint32_t block : {2U, 4U, 8U, 16U, 32U, 64U}) {
        variants.emplace_back(true, block);
    }
    for (const auto [aligned, block] : variants) {
        t.push_back(
            {std::string("qwen_gdn_ab/merged") + (aligned ? "-bank-aligned" : "") + block_tag(block),
             20,
             bytes,
             [ab, aligned, block](ttnn::MeshDevice& d) {
                 const Ab o = ab(d);
                 const std::uint32_t b_tile = aligned ? dram_banks(d) : 1, width = (b_tile + 1) * kN;
                 const Tensor w = upload(
                     d,
                     side_by_side(kQwenWidth, width, {{0, &o.va}, {b_tile * kN, &o.vb}}, {kN, kN}),
                     {kQwenWidth, width},
                     DataType::BFLOAT16);
                 const Tensor out = zeros(d, {R, width}, DataType::FLOAT32);
                 const std::optional<mm::MatmulProgramConfig> config = block_config(d, block);
                 return Case{
                     .run = [=] { qwen_matmul(o.x, w, out, config); },
                     .differing =
                         [=] {
                             qwen_matmul(o.x, o.wa, o.a);
                             qwen_matmul(o.x, o.wb, o.b);
                             return columns_differing(out, 0, kN, o.a) + columns_differing(out, b_tile * kN, kN, o.b);
                         }};
             }});
    }
    const WeightMatmul one{kQwenWidth, kN, MathFidelity::HiFi4, DataType::FLOAT32};
    for (const std::uint32_t r : {1U, 2U}) {
        t.push_back({"qwen_gdn_ab/ds-w" + std::to_string(r) + "-2calls", 20, bytes, [one, r](ttnn::MeshDevice& d) {
                         const Case a = weight_ds(d, one, r, 1, R), b = weight_ds(d, one, r, 1, R);
                         return Case{.run = [=] {
                             a.run();
                             b.run();
                         }};
                     }});
    }
}

void add_qwen_router(Table& t) {
    const double se_bytes = 2.0 * kQwenWidth, router_bytes = 2.0 * kQwenWidth * kQwenExperts;
    t.push_back({"qwen_se_scalar_gate/today", 20, se_bytes, [](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kQwenWidth}, DataType::BFLOAT16);
                     const Tensor w = upload(d, normal(kQwenWidth, 0.02f, 13), {kQwenWidth, 1}, DataType::BFLOAT16);
                     const Tensor g = zeros(d, {R, 1}, DataType::FLOAT32);
                     return Case{.run = [=] { qwen_matmul(x, w, g); }};
                 }});
    const WeightMatmul se{kQwenWidth, 1, MathFidelity::HiFi4, DataType::FLOAT32};
    const WeightMatmul router{kQwenWidth, kQwenExperts, MathFidelity::HiFi4, DataType::FLOAT32};
    for (const std::uint32_t r : {1U, 2U}) {
        t.push_back({"qwen_se_scalar_gate/ds-w" + std::to_string(r), 20, se_bytes, [se, r](ttnn::MeshDevice& d) {
                         return weight_ds(d, se, r, 1, R);
                     }});
    }
    t.push_back(
        {"qwen_router/today", 20, router_bytes, [](ttnn::MeshDevice& d) {
             const Tensor x = rnd(d, {R, kQwenWidth}, DataType::BFLOAT16);
             const Tensor w = upload(
                 d, normal(kQwenWidth * kQwenExperts, 0.02f, 14), {kQwenWidth, kQwenExperts}, DataType::BFLOAT16);
             const Tensor out = zeros(d, {R, kQwenExperts}, DataType::FLOAT32);
             return Case{.run = [=] { qwen_matmul(x, w, out); }};
         }});
    // One [2,048, 257] weight router ‖ SE gate (padded to 288): the logits are pages 0-7 of the output, g page 8;
    // the time to beat is router/today + se_scalar_gate/today.
    for (const std::uint32_t block : {0U, 2U, 4U, 8U, 16U, 32U, 64U}) {
        t.push_back(
            {"qwen_router/merged-se-gate" + block_tag(block),
             20,
             router_bytes + se_bytes,
             [block](ttnn::MeshDevice& d) {
                 const std::vector<float> vr = normal(kQwenWidth * kQwenExperts, 0.02f, 14);
                 const std::vector<float> vg = normal(kQwenWidth, 0.02f, 13);
                 constexpr std::uint32_t width = kQwenExperts + 32;
                 const Tensor x = rnd(d, {R, kQwenWidth}, DataType::BFLOAT16);
                 const Tensor wr = upload(d, vr, {kQwenWidth, kQwenExperts}, DataType::BFLOAT16);
                 const Tensor wg = upload(d, vg, {kQwenWidth, 1}, DataType::BFLOAT16);
                 const Tensor w = upload(
                     d,
                     side_by_side(kQwenWidth, width, {{0, &vr}, {kQwenExperts, &vg}}, {kQwenExperts, 1}),
                     {kQwenWidth, width},
                     DataType::BFLOAT16);
                 const Tensor out = zeros(d, {R, width}, DataType::FLOAT32);
                 const Tensor logits = zeros(d, {R, kQwenExperts}, DataType::FLOAT32);
                 const Tensor g = zeros(d, {R, 1}, DataType::FLOAT32);
                 const std::optional<mm::MatmulProgramConfig> config = block_config(d, block);
                 return Case{
                     .run = [=] { qwen_matmul(x, w, out, config); },
                     .differing =
                         [=] {
                             qwen_matmul(x, wr, logits);
                             qwen_matmul(x, wg, g);
                             return columns_differing(out, 0, kQwenExperts, logits) +
                                    columns_differing(out, kQwenExperts, 1, g);
                         }};
             }});
    }
    for (const std::uint32_t r : {1U, 2U}) {
        t.push_back({"qwen_router/ds-w" + std::to_string(r), 20, router_bytes, [router, r](ttnn::MeshDevice& d) {
                         return weight_ds(d, router, r, 1, R);
                     }});
    }
    // ttnn's softmax has no multi-core config for one tile row: the default program factory splits by tile rows and
    // the sharded one needs a shard as wide as the tensor (softmax_device_operation.cpp). Today's call, the record.
    t.push_back({"qwen_router_softmax/today", 20, 0, [](ttnn::MeshDevice& d) {
                     const Tensor p = rnd(d, {R, kQwenExperts}, DataType::FLOAT32);
                     const auto cfg = matmul_config(MathFidelity::HiFi4);
                     return Case{
                         .run = [=] { ttnn::softmax_in_place(p, -1, ttnn::SoftmaxDefaultProgramConfig{}, cfg, true); }};
                 }});
}

// rope32's x_lo·T (fp32) and x_hi·T (bf16) into fp32 at H heads: today on [1,H,32,64]; view-flat on the same pages
// as [1,1,H·32,64]; view-flat-hilo one matmul on [fp32(x_hi) ; x_lo] stacked, its halves checked bitwise.
void add_qwen_rope32(Table& t) {
    for (const std::uint32_t H : {16U, 4U, 2U}) {  // q, the indexer's q, k
        const std::string h = "-H" + std::to_string(H);
        struct Ops {
            Tensor lo, hi, trans, tmp, xt;
        };
        const auto ops = [H](ttnn::MeshDevice& d) {
            const Tensor lo = rnd(d, {1, H, R, kQwenRot}, DataType::FLOAT32, 1e-3f);
            return Ops{
                lo,
                rnd(d, {1, H, R, kQwenRot}, DataType::BFLOAT16),
                rnd(d, {1, 1, kQwenRot, kQwenRot}, DataType::BFLOAT16),
                zeros(d, {1, H, R, kQwenRot}, DataType::FLOAT32),
                zeros(d, {1, H, R, kQwenRot}, DataType::FLOAT32)};
        };
        t.push_back({"qwen_rope32/today" + h, 20, 0, [ops](ttnn::MeshDevice& d) {
                         const Ops o = ops(d);
                         return Case{.run = [=] {
                             qwen_matmul(o.lo, o.trans, o.tmp);
                             qwen_matmul(o.hi, o.trans, o.xt);
                         }};
                     }});
        t.push_back({"qwen_rope32/view-flat" + h, 20, 0, [ops, H](ttnn::MeshDevice& d) {
                         const Ops o = ops(d);
                         const auto flat = [H](const Tensor& x) { return page_view(x, {1, 1, H * R, kQwenRot}); };
                         const PageView lo = flat(o.lo), hi = flat(o.hi), tmp = flat(o.tmp), xt = flat(o.xt);
                         const Tensor want_tmp = zeros(d, {1, H, R, kQwenRot}, DataType::FLOAT32);
                         const Tensor want_xt = zeros(d, {1, H, R, kQwenRot}, DataType::FLOAT32);
                         return Case{
                             .run =
                                 [=] {
                                     qwen_matmul(lo.view, o.trans, tmp.view);
                                     qwen_matmul(hi.view, o.trans, xt.view);
                                 },
                             .differing =
                                 [=] {
                                     qwen_matmul(o.lo, o.trans, want_tmp);
                                     qwen_matmul(o.hi, o.trans, want_xt);
                                     return differing(o.tmp, want_tmp) + differing(o.xt, want_xt);
                                 }};
                     }});
        if (H == 2) {
            continue;  // the stacked halves' second starts at page 4, not bank-aligned
        }
        t.push_back({"qwen_rope32/view-flat-hilo" + h, 20, 0, [ops, H](ttnn::MeshDevice& d) {
                         const Ops o = ops(d);
                         const Tensor stacked = zeros(d, {1, 1, 2 * H * R, kQwenRot}, DataType::FLOAT32);
                         const Tensor out = zeros(d, {1, 1, 2 * H * R, kQwenRot}, DataType::FLOAT32);
                         const std::uint64_t half = std::uint64_t{H} * (R / 32) * (kQwenRot / 32);
                         const auto at = [H](const Tensor& x, std::uint64_t first) {
                             return ttiom::dense::page_view(x, shape({1, 1, H * R, kQwenRot}), first);
                         };
                         const Tensor s_hi = at(stacked, 0), s_lo = at(stacked, half);
                         const Tensor o_hi = at(out, 0), o_lo = at(out, half);
                         ttnn::typecast(at(o.hi, 0), DataType::FLOAT32, std::nullopt, s_hi);
                         ttnn::copy(at(o.lo, 0), s_lo);
                         const Tensor want_tmp = zeros(d, {1, H, R, kQwenRot}, DataType::FLOAT32);
                         const Tensor want_xt = zeros(d, {1, H, R, kQwenRot}, DataType::FLOAT32);
                         return Case{
                             .run = [=] { qwen_matmul(stacked, o.trans, out); },
                             .differing =
                                 [=] {
                                     qwen_matmul(o.lo, o.trans, want_tmp);
                                     qwen_matmul(o.hi, o.trans, want_xt);
                                     return differing(at(want_tmp, 0), o_lo) + differing(at(want_xt, 0), o_hi);
                                 }};
                     }});
    }
}

// head.cpp after lm_head at Qwen's vocabulary (HEAD-ROW-READ's and OP-TILE-ROW-READ's basis): today untilize of the
// padded logits, copy into logits_rm, write_rows of the head row, argmax of that row; no-copy write_rows from the
// untilize's transient; tile-argmax-32rows ttnn's argmax on the TILE logits; argmax-one-row the last call alone.
void add_qwen_head_tail(Table& t) {
    struct Tail {
        Tensor logits, rm, row, head, am;
    };
    const auto tail = [](ttnn::MeshDevice& d) {
        std::vector<std::uint32_t> rows(R, ttiom::ops::skip_row);
        rows[5] = 0;
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({R}),
            tt::tt_metal::TensorLayout(DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        return Tail{
            rnd(d, {R, kQwenVocab}, DataType::FLOAT32),
            zeros(d, {R, kQwenVocab}, DataType::FLOAT32, Layout::ROW_MAJOR),
            Tensor::from_vector(std::move(rows), spec, &d),
            zeros(d, {1, kQwenVocab}, DataType::FLOAT32, Layout::ROW_MAJOR),
            zeros(d, {1, 1}, DataType::UINT32, Layout::ROW_MAJOR)};
    };
    t.push_back({"qwen_head_tail/today", 4, 0, [tail](ttnn::MeshDevice& d) {
                     const Tail o = tail(d);
                     return Case{.run = [=] {
                         ttnn::copy(ttnn::untilize(o.logits), o.rm);
                         ttiom::ops::write_rows(o.rm, o.row, o.head, 0);
                         ttnn::argmax(o.head, -1, true, std::nullopt, std::nullopt, o.am);
                     }};
                 }});
    t.push_back({"qwen_head_tail/no-copy", 4, 0, [tail](ttnn::MeshDevice& d) {
                     const Tail o = tail(d);
                     return Case{.run = [=] {
                         ttiom::ops::write_rows(ttnn::untilize(o.logits), o.row, o.head, 0);
                         ttnn::argmax(o.head, -1, true, std::nullopt, std::nullopt, o.am);
                     }};
                 }});
    t.push_back({"qwen_head_tail/tile-argmax-32rows", 1, 0, [tail](ttnn::MeshDevice& d) {
                     const Tail o = tail(d);
                     const Tensor am = zeros(d, {R, 1}, DataType::UINT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttnn::argmax(o.logits, -1, true, std::nullopt, std::nullopt, am); }};
                 }});
    t.push_back({"qwen_head_tail/argmax-one-row", 10, 0, [tail](ttnn::MeshDevice& d) {
                     const Tail o = tail(d);
                     return Case{.run = [=] { ttnn::argmax(o.head, -1, true, std::nullopt, std::nullopt, o.am); }};
                 }});
}

void add_qwen_narrow(Table& t) {
    add_qwen_gdn_ab(t);
    add_qwen_router(t);
    add_qwen_rope32(t);
    add_qwen_head_tail(t);
}

// ---- attn_glue: the attention stage's head layouts and RoPE (attention.cpp, attention/rope.cpp) -------------------

// Today's composites as the stage ran them before ATTN-GLUE, kept here so a rerun still shows the before.
void split_heads_today(const Tensor& x, int heads, const Tensor& out) {  // attention/common.hpp split_heads
    ttnn::experimental::nlp_create_qkv_heads(
        x, std::nullopt, heads, 0, false, false, std::nullopt, std::vector<std::optional<Tensor>>{out, out, out});
}

Tensor concat_heads_today(const Tensor& x) {  // attention.cpp concat_heads: [B,H,R,D] → [1,B,R,H·D]
    const auto& s = x.logical_shape();
    return ttnn::reshape(ttnn::transformer::concatenate_heads(x), ttnn::Shape({1, s[0], s[2], s[1] * s[3]}));
}

const ttsl::SmallVector<std::uint32_t> kStep1{1, 1, 1, 1};

// The 6-program rope: slices of the 64 RoPE dims and the D − 64 others into preallocated scratch (each a slice and a
// copy), rotary_embedding_llama, a concat.
Tensor rope_today(
    const Tensor& x, const Tensor& cos, const Tensor& sin, const Tensor& trans, const Tensor& nope, const Tensor& rot) {
    const auto& s = x.logical_shape();
    const std::uint32_t H = s[1], rows = s[2], D = s[3], split = D - 64;
    ttnn::slice(x, ttsl::SmallVector<std::uint32_t>{0, 0, 0, split}, {1, H, rows, D}, kStep1, std::nullopt, rot);
    ttnn::slice(x, ttsl::SmallVector<std::uint32_t>{0, 0, 0, 0}, {1, H, rows, split}, kStep1, std::nullopt, nope);
    const Tensor rotated = ttnn::experimental::rotary_embedding_llama(
        rot, cos, sin, trans, false, std::nullopt, matmul_config(MathFidelity::HiFi4));
    return ttnn::concat({nope, rotated}, -1);
}

Tensor trans_tensor(ttnn::MeshDevice& d, bool inverse) {
    std::vector<float> m;
    for (const bfloat16 v : ttiom::dense::trans_matrix(inverse)) {
        m.push_back(static_cast<float>(v));
    }
    return upload(d, std::move(m), {32, 32}, DataType::BFLOAT16);
}

struct RopeOperands {
    Tensor x, cos, sin, trans;
};

// cos (or sin) of random angles, [rows, 64] with each pair's value twice, as dense::rope_table: a rotation, so x
// stays bounded over a trace's repeated in-place calls.
std::vector<float> rope_angles(std::uint32_t rows, bool sine) {
    const std::vector<float> a = normal(std::size_t{rows} * 32, 3.0f, 11);
    std::vector<float> v(std::size_t{rows} * 64);
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = sine ? std::sin(a[i / 2]) : std::cos(a[i / 2]);
    }
    return v;
}

// Random x [1,H,rows,D] (the same values on every call for a shape), cos/sin [1,1,rows,64] bf16, the real pair-swap
// matrix.
RopeOperands rope_operands(ttnn::MeshDevice& d, std::uint32_t H, std::uint32_t rows, std::uint32_t D, bool inverse) {
    const Tensor cos = upload(d, rope_angles(rows, false), {rows, 64}, DataType::BFLOAT16);
    const Tensor sin = upload(d, rope_angles(rows, true), {rows, 64}, DataType::BFLOAT16);
    return {rnd(d, {1, H, rows, D}, DataType::BFLOAT16), cos, sin, trans_tensor(d, inverse)};
}

void add_attn_glue(Table& t) {
    // A: head split and concats as page views at R = 32 (one tile row: the same pages in the same order).
    struct Layout2 {
        std::string tag;
        std::vector<std::uint32_t> from, to;
        int heads;  // > 0: split_heads of `from` into `heads`; 0: concat_heads of `from` viewed as `concat_in`
        std::vector<std::uint32_t> concat_in;
    };
    for (const Layout2& l : std::vector<Layout2>{
             {"split-q", {1, 1, R, 64 * 512}, {1, 64, R, 512}, 64, {}},
             {"split-iq", {1, 1, R, 32 * 128}, {1, 32, R, 128}, 32, {}},
             {"concat-groups", {1, 64, R, 512}, {1, 8, R, 4096}, 0, {8, 8, R, 512}},
             {"concat-oa", {1, 8, R, 1024}, {1, 1, R, 8192}, 0, {}}}) {
        const auto today = [l](const Tensor& x, const Tensor& out) {
            if (l.heads > 0) {
                split_heads_today(x, l.heads, out);
                return out;
            }
            return concat_heads_today(l.concat_in.empty() ? x : ttnn::reshape(x, shape(l.concat_in)));
        };
        t.push_back({"attn_glue/" + l.tag + "-today", 20, 0, [l, today](ttnn::MeshDevice& d) {
                         const Tensor x = rnd(d, l.from, DataType::BFLOAT16);
                         const Tensor out = zeros(d, l.to, DataType::BFLOAT16);
                         return Case{.run = [=] { today(x, out); }};
                     }});
        t.push_back({"attn_glue/" + l.tag + "-view", 20, 0, [l, today](ttnn::MeshDevice& d) {
                         const Tensor x = rnd(d, l.from, DataType::BFLOAT16);
                         const Tensor out = zeros(d, l.to, DataType::BFLOAT16);
                         return Case{.max_abs = [=] { return max_abs(page_view(x, l.to).view, today(x, out)); }};
                     }});
    }
    // B: RoPE in place through the ROW_MAJOR page view (dense::rope), against today's 6 programs.
    struct RopeShape {
        std::string tag;
        std::uint32_t H, rows, D;
        bool inverse;
        int reps;
    };
    for (const RopeShape& r : std::vector<RopeShape>{
             {"q", 64, R, 512, false, 20},
             {"o", 64, R, 512, true, 20},
             {"kv", 1, R, 512, false, 20},
             {"iq", 32, R, 128, false, 20},
             {"ik", 1, R, 128, false, 20},
             {"prefill-q", 64, kChunk, 512, false, 2}}) {
        const std::uint32_t rows = r.rows;
        const auto scratch = [r](ttnn::MeshDevice& d) {
            return std::pair{
                zeros(d, {1, r.H, r.rows, r.D - 64}, DataType::BFLOAT16),
                zeros(d, {1, r.H, r.rows, 64}, DataType::BFLOAT16)};
        };
        // today's result on fresh operands against `variant` run in place on another copy of them
        const auto exact = [r, scratch](ttnn::MeshDevice& d, const std::function<void(const RopeOperands&)>& variant) {
            // NOLINTNEXTLINE(clang-analyzer-cplusplus.NewDeleteLeaks): the capture's std::function copy, not a leak
            return [&d, r, scratch, variant] {
                const RopeOperands a = rope_operands(d, r.H, r.rows, r.D, r.inverse);
                const RopeOperands b = rope_operands(d, r.H, r.rows, r.D, r.inverse);
                const auto [nope, rot] = scratch(d);
                const Tensor want = rope_today(a.x, a.cos, a.sin, a.trans, nope, rot);
                variant(b);
                return max_abs(b.x, want);
            };
        };
        const std::string name = "attn_glue/rope-" + r.tag;
        t.push_back(
            {name + "-today",
             r.reps,
             0,
             [r, scratch](ttnn::MeshDevice& d) {
                 const RopeOperands o = rope_operands(d, r.H, r.rows, r.D, r.inverse);
                 const auto [nope, rot] = scratch(d);
                 return Case{.run = [=] { rope_today(o.x, o.cos, o.sin, o.trans, nope, rot); }};
             },
             rows});
        t.push_back(
            {name + "-inplace",
             r.reps,
             0,
             [r, scratch, exact](ttnn::MeshDevice& d) {
                 const RopeOperands o = rope_operands(d, r.H, r.rows, r.D, r.inverse);
                 const Tensor rot = scratch(d).second;
                 const auto inplace = [rot](const RopeOperands& p) {
                     ttiom::dense::rope(p.x, p.cos, p.sin, p.trans, {.rot = rot});
                 };
                 return Case{.run = [=] { inplace(o); }, .max_abs = exact(d, inplace)};
             },
             rows});
        if (r.rows != R) {
            continue;
        }
        t.push_back({name + "-inplace-transient", r.reps, 0, [r, exact](ttnn::MeshDevice& d) {
                         const RopeOperands o = rope_operands(d, r.H, r.rows, r.D, r.inverse);
                         const auto variant = [](const RopeOperands& p) {
                             ttiom::dense::rope(p.x, p.cos, p.sin, p.trans, {});  // R = 32's path: no scratch
                         };
                         return Case{.run = [=] { variant(o); }, .max_abs = exact(d, variant)};
                     }});
    }
    // Spec B.3 for the indexer's q: one rotation over all 128 dims, cos = 1 and sin = 0 on the first 64 (timing; its
    // check is informative only).
    t.push_back({"attn_glue/rope-iq-full128", 20, 0, [](ttnn::MeshDevice& d) {
                     const RopeOperands o = rope_operands(d, 32, R, 128, false);
                     std::vector<float> c(std::size_t{R} * 128, 1.0f), s(std::size_t{R} * 128, 0.0f);
                     const std::vector<float> c64 = rope_angles(R, false), s64 = rope_angles(R, true);
                     for (std::uint32_t i = 0; i < R; ++i) {
                         for (std::uint32_t j = 0; j < 64; ++j) {
                             c[(i * 128) + 64 + j] = c64[(i * 64) + j];
                             s[(i * 128) + 64 + j] = s64[(i * 64) + j];
                         }
                     }
                     const Tensor cos = upload(d, c, {R, 128}, DataType::BFLOAT16);
                     const Tensor sin = upload(d, s, {R, 128}, DataType::BFLOAT16);
                     const auto full = [cos, sin](const RopeOperands& p) {
                         return ttnn::experimental::rotary_embedding_llama(
                             p.x, cos, sin, p.trans, false, std::nullopt, matmul_config(MathFidelity::HiFi4));
                     };
                     return Case{
                         .run = [=] { full(o); },
                         .max_abs =
                             [&d, full] {
                                 const RopeOperands a = rope_operands(d, 32, R, 128, false);
                                 const Tensor nope = zeros(d, {1, 32, R, 64}, DataType::BFLOAT16);
                                 const Tensor rot = zeros(d, {1, 32, R, 64}, DataType::BFLOAT16);
                                 return max_abs(full(a), rope_today(a.x, a.cos, a.sin, a.trans, nope, rot));
                             }};
                 }});
}

// ---- sdpa_glue: q's untilize before sparse_sdpa and o's tilize after it (attention.cpp), R = 32 --------------------

// The same 2 MiB bf16 in DRAM in shapes ttnn spreads over all 110 cores (`bound-*`): what a 110-core split of the
// [1,64,32,512] calls (64 cores, one 16-tile row each) could at best save; their outputs are not q's or o's layout.
// `o-chain-*`: o's tilize and its readers as the stage runs them at R = 32 (inverse RoPE, the FP8 rounding in place,
// wo_a's ds::BatchedLinear on the group view), o in DRAM (today) or L1.
void add_sdpa_glue(Table& t) {
    const auto untilize = [&t](const std::string& tag, const std::vector<std::uint32_t>& d) {
        t.push_back({"sdpa_glue/q-untilize-" + tag, 20, 0, [d](ttnn::MeshDevice& dev) {
                         const Tensor q = rnd(dev, d, DataType::BFLOAT16);
                         return Case{.run = [=] { ttnn::untilize(q); }};  // attention.cpp:174
                     }});
    };
    untilize("today", {1, 64, R, 512});
    untilize("bound-w32768", {1, 1, R, 32768});
    untilize("bound-w128", {1, 1, 8192, 128});
    const std::vector<std::uint32_t> o_shape{1, 64, R, 512};
    const auto tilize = [](const Tensor& o_rm, bool l1) {  // attention.cpp:205
        return l1 ? ttnn::to_layout(o_rm, Layout::TILE, std::nullopt, ttnn::L1_MEMORY_CONFIG)
                  : ttnn::to_layout(o_rm, Layout::TILE);
    };
    const auto tilize_bench = [&t, tilize](const std::string& tag, const std::vector<std::uint32_t>& d, bool l1) {
        t.push_back({"sdpa_glue/o-tilize-" + tag, 20, 0, [d, l1, tilize](ttnn::MeshDevice& dev) {
                         const Tensor o_rm = rnd(dev, d, DataType::BFLOAT16, 1.0f, Layout::ROW_MAJOR);
                         Case c{.run = [=] { tilize(o_rm, l1); }};
                         if (l1) {
                             c.differing = [=] { return bf16_differing(tilize(o_rm, true), tilize(o_rm, false)); };
                         }
                         return c;
                     }});
    };
    tilize_bench("today", o_shape, false);
    tilize_bench("l1", o_shape, true);
    tilize_bench("bound-w128", {1, 1, 8192, 128}, false);
    for (const bool l1 : {false, true}) {
        t.push_back({std::string("sdpa_glue/o-chain-") + (l1 ? "l1" : "today"), 10, 0, [=](ttnn::MeshDevice& d) {
                         const RopeOperands r = rope_operands(d, 64, R, 512, true);
                         const Tensor o_rm = ttnn::to_layout(r.x, Layout::ROW_MAJOR);
                         // wo_a as attention.cpp builds it (ds::BatchedLinear::of): random, for the check
                         const ds::BatchedPlan p = ds::plan_batched(8, 4096, 1024, ds::device_facts(d));
                         const auto lin = std::make_shared<ds::BatchedLinear>(d, p, R, MathFidelity::LoFi);
                         const Tensor w = ttnn::to_memory_config(
                             rnd(d, {1, 8, 4096, 1024}, DataType::BFLOAT16, 0.02f),
                             ds::batched_weight_memory_config(p, d));
                         const auto chain = [=](bool in_l1, const Tensor& oa) {  // attention.cpp:203-221
                             Tensor o = tilize(o_rm, in_l1);
                             ttiom::dense::rope(o, r.cos, r.sin, r.trans, {});
                             lin->run(ttiom::dense::page_view(o, shape({1, 8, R, 4096})), w, oa);
                             o.deallocate();
                         };
                         const Tensor oa = zeros(d, {1, 8, R, 1024}, DataType::BFLOAT16);
                         Case c{.run = [=] { chain(l1, oa); }};
                         if (l1) {
                             c.differing = [=, &d] {
                                 const Tensor want = zeros(d, {1, 8, R, 1024}, DataType::BFLOAT16);
                                 const Tensor got = zeros(d, {1, 8, R, 1024}, DataType::BFLOAT16);
                                 chain(false, want);
                                 chain(true, got);
                                 return bf16_differing(got, want);
                             };
                         }
                         return c;
                     }});
    }
}

// ---- hc_post: ttiom::ops::hc_post against hc_reference::post (the composite), R = 32 -------------------------------

void add_hc_post(Table& t) {
    // The operands of hc/post (the same seeds), the mixes in DRAM (prefill) or in L1 (decode).
    const auto bench = [](DataType x_dtype, bool l1_mixes) {
        return [=](ttnn::MeshDevice& d) {
            const Tensor x = rnd(d, {R, kDim}, x_dtype);
            const Tensor residual = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
            Tensor post = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32, 0.5f);
            Tensor comb = rnd(d, {R, 16 * kPitch}, DataType::FLOAT32, 0.25f);
            if (l1_mixes) {
                const MemoryConfig l1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};
                post = ttnn::to_memory_config(post, l1);
                comb = ttnn::to_memory_config(comb, l1);
            }
            const Tensor out = zeros(d, {R, kStreamsW}, DataType::FLOAT32);
            const Tensor want = zeros(d, {R, kStreamsW}, DataType::FLOAT32);
            const auto run = [=] { ttiom::ops::hc_post(x, residual, post, comb, out); };
            return Case{.run = run, .differing = [=] {
                            hc_reference::post(x, residual, post, comb, want);
                            run();
                            return differing(out, want);
                        }};
        };
    };
    t.push_back({"hc_post/op", 20, 0, bench(DataType::BFLOAT16, false)});
    t.push_back({"hc_post/op-fp32x", 20, 0, bench(DataType::FLOAT32, false)});
    t.push_back({"hc_post/op-l1mix", 20, 0, bench(DataType::BFLOAT16, true)});
}

// ---- hc_pre: ttiom::ops::hc_pre against hc_reference::pre (the composite), R = 32 ----------------------------------

void add_hc_pre(Table& t) {
    // The operands of hc/pre (the same seeds), the mix in DRAM (prefill) or in L1 (decode).
    const auto bench = [](bool l1_mix) {
        return [=](ttnn::MeshDevice& d) {
            const Tensor streams = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
            Tensor mix = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32, 0.5f);
            if (l1_mix) {
                mix = ttnn::to_memory_config(mix, MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
            }
            const Tensor out = zeros(d, {R, kDim}, DataType::FLOAT32);
            const Tensor want = zeros(d, {R, kDim}, DataType::FLOAT32);
            const auto run = [=] { ttiom::ops::hc_pre(streams, mix, out); };
            return Case{.run = run, .differing = [=] {
                            hc_reference::pre(streams, mix, want);
                            run();
                            return differing(out, want);
                        }};
        };
    };
    t.push_back({"hc_pre/op", 20, 0, bench(false)});
    t.push_back({"hc_pre/op-l1mix", 20, 0, bench(true)});
}

// ---- block_norm: ttiom::ops::block_norm at W = 5120, attention norms W = 128, 512, 1280, and g<G>-w<W>-* grouped and
// zero-centred

void add_block_norm(Table& t) {
    // in at `rows` x `width` (DRAM, or L1 for op-r32-l1in), the op at `chunks` (0: the default C).
    const auto bench = [](std::uint32_t rows, std::uint32_t width, std::uint32_t chunks, bool l1_in) {
        return [=](ttnn::MeshDevice& d) {
            constexpr float kEps = 1e-6f;
            Tensor in = rnd(d, {rows, width}, DataType::FLOAT32);
            if (l1_in) {
                in = ttnn::to_memory_config(in, MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
            }
            const Tensor w = rnd(d, {1, width}, DataType::BFLOAT16);
            const Tensor out = zeros(d, {rows, width}, DataType::BFLOAT16);
            return Case{.run = [=] { ttiom::ops::detail::block_norm(in, w, kEps, out, chunks); }};
        };
    };
    for (const std::uint32_t rows : {R, kChunk}) {
        const std::string at = rows == R ? "r32" : "r2048";
        const int reps = rows == R ? 20 : 4;
        t.push_back({"block_norm/op-" + at, reps, 0, bench(rows, kDim, 0, false), rows});
    }
    for (const std::uint32_t chunks : {10U, 16U, 20U, 32U, 40U}) {
        t.push_back({"block_norm/op-r32-c" + std::to_string(chunks), 20, 0, bench(R, kDim, chunks, false)});
    }
    t.push_back({"block_norm/op-r32-l1in", 20, 0, bench(R, kDim, 0, true)});
    // Every divisor C <= 110 of Wt at R = 32; at R = 2048 the same C at 512 and 1280 (the prefill chunk's few calls).
    const std::pair<std::uint32_t, std::vector<std::uint32_t>> widths[] = {
        {128, {1, 2, 4}}, {512, {1, 2, 4, 8, 16}}, {1280, {1, 2, 4, 5, 8, 10, 20, 40}}};
    for (const auto& [width, divisors] : widths) {
        const std::string w = "block_norm/w" + std::to_string(width) + "-";
        t.push_back({w + "op-r32", 20, 0, bench(R, width, 0, false)});
        for (const std::uint32_t c : divisors) {
            t.push_back({w + "op-r32-c" + std::to_string(c), 20, 0, bench(R, width, c, false)});
        }
        if (width == 128) {
            continue;
        }
        for (const std::uint32_t c : divisors) {
            t.push_back({w + "op-r2048-c" + std::to_string(c), 4, 0, bench(kChunk, width, c, false), kChunk});
        }
    }

    // g<G>-w<W>-<out>-r<R>[-c<C>]: groups of G, a zero-centred weight (Qwen's norms: the GR read, the q/k and the
    // indexer norms), the default C or C; no differing (no other implementation).
    const auto grouped =
        [](std::uint32_t rows, std::uint32_t width, std::uint32_t group, bool fp32_out, std::uint32_t c) {
            return [=](ttnn::MeshDevice& d) {
                const Tensor in = rnd(d, {rows, width}, DataType::FLOAT32);
                const Tensor w = rnd(d, {1, width}, DataType::BFLOAT16);
                const Tensor out = zeros(d, {rows, width}, fp32_out ? DataType::FLOAT32 : DataType::BFLOAT16);
                return Case{.run = [=] { ttiom::ops::detail::block_norm(in, w, 1e-6f, out, c, group, true); }};
            };
        };
    const std::pair<std::uint32_t, std::uint32_t> shapes[] = {{8192, 2048}, {4096, 256}, {512, 128}};
    for (const auto& [width, group] : shapes) {
        const std::string g = "block_norm/g" + std::to_string(group) + "-w" + std::to_string(width) + "-";
        for (const bool fp32_out : {false, true}) {
            t.push_back({g + (fp32_out ? "fp32" : "bf16") + "-r32", 20, 0, grouped(R, width, group, fp32_out, 0)});
        }
        for (std::uint32_t c = 1; c <= std::min(group / 32, 64U); ++c) {
            if (group / 32 % c == 0) {
                t.push_back({g + "bf16-r32-c" + std::to_string(c), 20, 0, grouped(R, width, group, false, c)});
            }
        }
    }
    t.push_back({"block_norm/g2048-w8192-bf16-r2048", 4, 0, grouped(kChunk, 8192, 2048, false, 0), kChunk});
}

// ---- qsa_index_list: ttiom::ops::qsa_index_list at K = 512, checked bitwise against the host reference. full: every
// row 512 distinct random block ids and tc 3; half: 256 ids, then skip_row lanes, and tc 3. chunks 0: the default C.

void add_qsa_index_list(Table& t) {
    const auto bench = [](std::uint32_t rows, std::uint32_t valid, std::uint32_t chunks) {
        return [=](ttnn::MeshDevice& d) {
            constexpr std::uint32_t k = 512;
            const std::vector<std::uint32_t> counts(rows, valid);
            ttiom::test::QsaIndexListInputs in =
                ttiom::test::qsa_index_list_inputs(counts, k, (1U << 30) - 1, false, rows + valid);
            for (std::uint32_t r = 0; r < rows; ++r) {
                in.tails[(2 * r) + 1] = 3;
            }
            const auto u32 = [&](const std::vector<std::uint32_t>& v, std::uint32_t width) {
                const tt::tt_metal::TensorSpec spec(
                    shape({rows, width}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                return Tensor::from_vector(v, spec, &d);
            };
            const Tensor picks = u32(in.picks, k);
            const Tensor tails = u32(in.tails, 2);
            const Tensor out = zeros(d, {rows, (4 * k) + 4}, DataType::UINT32, Layout::ROW_MAJOR);
            const std::vector<std::uint32_t> want = ttiom::test::qsa_index_list_reference(in.picks, in.tails, rows, k);
            const auto run = [=] { ttiom::ops::detail::qsa_index_list(picks, tails, out, chunks); };
            return Case{
                .run = run,
                .differing =
                    [=] {
                        run();
                        const std::vector<std::uint32_t> got = out.to_vector<std::uint32_t>();
                        std::size_t n = got.size() == want.size() ? 0 : std::max(got.size(), want.size());
                        for (std::size_t i = 0; n == 0 && i < got.size(); ++i) {
                            n += static_cast<std::size_t>(got[i] != want[i]);
                        }
                        return n;
                    },
                .against = "reference"};
        };
    };
    t.push_back({"qsa_index_list/r32-full", 20, 0, bench(R, 512, 0)});
    t.push_back({"qsa_index_list/r32-half", 20, 0, bench(R, 256, 0)});
    t.push_back({"qsa_index_list/r2048-full", 4, 0, bench(kChunk, 512, 0), kChunk});
    t.push_back({"qsa_index_list/r2048-half", 4, 0, bench(kChunk, 256, 0), kChunk});
    for (const std::uint32_t chunks : {1U, 2U, 3U, 4U}) {
        t.push_back({"qsa_index_list/r32-full-c" + std::to_string(chunks), 20, 0, bench(R, 512, chunks)});
    }
}

// ---- mxfp4_matmul: ttiom::ops::mxfp4_matmul on real Coded Form pages (make_coded_pages) in S_l = 20 slots, gate, up
// [2304, 5120] and down [5120, 2304]. <m>-scan-n<n>: decode, 32 rows on n of the 20 slots (active i · 20 / n, the
// prototype's), shared x and bf16 out for gate and up, per-slot h and fp32 out for down (as HotExpertFfn);
// <m>-grouped-mg<Mg>-g<n>: prefill, n groups of Mg rows on slots i · 20 / n. check: rel L2 of the active slots' (the
// groups') rows against an fp64 host matmul on the decoded pages, with the op tests' bounds. bl-slotlist-n<n>: one
// layer's gate, up and down scan calls, the shared mask rewritten on CQ0 before each replay (untimed) to another
// set of n; the last replay's outputs against eager calls on that mask. GB/s: the active pages' read rate.

struct MxShape {
    const char* name;
    std::uint32_t n, k;
};
constexpr MxShape kMxShapes[] = {{"gate", 2304, 5120}, {"up", 2304, 5120}, {"down", 5120, 2304}};
constexpr std::uint32_t kMxSlots = 20;  // S_l
constexpr double kMxPageBytes = 1088;   // a Coded Form page: 2,048 weights (MXFP4) or 1,024 (BFP8_b)

// The page form of the slots: MXFP4 (make_coded_pages) or BFP8_b (make_bfp8_pages, bfp8_slot_matmul/*).
enum class MxForm : std::uint8_t { mxfp4, bfp8 };

struct MxWeights {
    std::vector<std::byte> pages;
    ttiom::test::devexp::Matrix w;
};

// The slots' pages of a matrix in a form and their decode, made once per run, in parallel (~0.2 s a slot at
// larger synthetic shapes).
const std::vector<MxWeights>& mx_weights(
    const MxShape& m, MxForm form = MxForm::mxfp4, std::uint32_t count = kMxSlots) {
    static std::map<std::string, std::vector<MxWeights>> cache;
    const std::string key =
        std::format("{}-{}x{}-{}-s{}", m.name, m.n, m.k, form == MxForm::bfp8 ? "bfp8" : "mx", count);
    auto it = cache.find(key);
    if (it == cache.end()) {
        std::vector<MxWeights> slots(count);
        std::vector<std::future<void>> jobs;
        jobs.reserve(count);
        for (std::uint32_t s = 0; s < count; ++s) {
            jobs.push_back(std::async(std::launch::async, [&, s] {
                const std::uint64_t seed = (std::uint64_t{m.n} * 31) + m.k + (std::uint64_t{1000} * s) +
                                           (std::string_view(m.name) == "up" ? 7 : 0);
                const int n = static_cast<int>(m.n), k = static_cast<int>(m.k);
                if (form == MxForm::bfp8) {
                    slots[s].pages = ttiom::test::devexp::make_bfp8_pages(n, k, seed);
                    slots[s].w = ttiom::test::devexp::decode_bfp8_pages(slots[s].pages, n, k);
                } else {
                    slots[s].pages = ttiom::test::devexp::make_coded_pages(n, k, seed);
                    slots[s].w = ttiom::test::devexp::decode_coded(slots[s].pages, n, k);
                }
            }));
        }
        for (auto& j : jobs) {
            j.get();
        }
        it = cache.emplace(key, std::move(slots)).first;
    }
    return it->second;
}

tt::tt_metal::TensorSpec mx_spec(DataType dt, Layout layout, const std::vector<std::uint32_t>& d) {
    return {shape(d), tt::tt_metal::TensorLayout(dt, tt::tt_metal::PageConfig(layout), MemoryConfig{})};
}

// The slot tensor [1, S, P, 272] UINT32 (as test_mxfp4_matmul.cpp's slot_tensor); P = N·K / 2048 (MXFP4) or
// N·K / 1024 (BFP8_b).
Tensor mx_slots(ttnn::MeshDevice& dev, const MxShape& m, MxForm form = MxForm::mxfp4, std::uint32_t count = kMxSlots) {
    const auto& slots = mx_weights(m, form, count);
    const std::size_t bytes = slots.front().pages.size();
    std::vector<std::uint32_t> v(slots.size() * bytes / 4);
    for (std::size_t s = 0; s < slots.size(); ++s) {
        std::memcpy(v.data() + (s * bytes / 4), slots[s].pages.data(), bytes);
    }
    const auto pages = static_cast<std::uint32_t>(bytes / 1088);
    return Tensor::from_vector(
        std::move(v), mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, count, pages, 272}), &dev);
}

std::vector<float> mx_mask(const std::vector<std::uint32_t>& active, std::uint32_t count = kMxSlots) {
    std::vector<float> m(count, 0.0F);
    for (const std::uint32_t s : active) {
        m[s] = 1.0F;
    }
    return m;
}

Tensor mx_mask_tensor(ttnn::MeshDevice& dev, const std::vector<std::uint32_t>& active, std::uint32_t count = kMxSlots) {
    return Tensor::from_vector(
        mx_mask(active, count), mx_spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1, 1, 1, count}), &dev);
}

// i · S / n for i < n: the prototype's active slots and groups' slots (S = 20).
std::vector<std::uint32_t> mx_spread(std::uint32_t n, std::uint32_t count = kMxSlots) {
    std::vector<std::uint32_t> v;
    v.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        v.push_back(i * count / n);
    }
    return v;
}

// bf16 activations [rows, K] (normal sample rounded to bf16; sigma 1.0 for gate and up, 0.05 for down's h).
std::vector<float> mx_fp8_rows(std::size_t rows, std::size_t cols, std::uint32_t seed, float sigma) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> nd(0.0F, sigma);
    std::vector<float> x(rows * cols);
    for (auto& v : x) {
        v = ttiom::test::devexp::round_bf16(nd(gen));
    }
    return x;
}

// out[r, n] = sum_k x[r, k] W[n, k] in double for the rows of x [rows, K] (test_mxfp4_matmul.cpp's host_mm); threads
// over the columns.
std::vector<float> mx_host_mm(std::span<const float> x, std::size_t rows, const ttiom::test::devexp::Matrix& w) {
    const auto n = static_cast<std::size_t>(w.rows), k = static_cast<std::size_t>(w.cols);
    std::vector<float> out(rows * n);
    const std::size_t threads = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 16);
    std::vector<std::future<void>> jobs;
    jobs.reserve(threads);
    for (std::size_t t = 0; t < threads; ++t) {
        jobs.push_back(std::async(std::launch::async, [&, t] {
            for (std::size_t j = t; j < n; j += threads) {
                const float* wr = w.row(static_cast<int>(j));
                for (std::size_t r = 0; r < rows; ++r) {
                    double acc = 0;
                    for (std::size_t i = 0; i < k; ++i) {
                        acc += double(x[(r * k) + i]) * wr[i];
                    }
                    out[(r * n) + j] = static_cast<float>(acc);
                }
            }
        }));
    }
    for (auto& j : jobs) {
        j.get();
    }
    return out;
}

// The rel L2 of out's row blocks `blocks` ([rows, N] each, in order) against the host matmul of x's row blocks
// `x_blocks` by the slots `slots`; the reference rounded to bf16 for bf16 out (the op tests' check_close).
double mx_check(
    const Tensor& out,
    const std::vector<float>& x,
    const MxShape& m,
    std::uint32_t rows,
    const std::vector<std::uint32_t>& blocks,
    const std::vector<std::uint32_t>& x_blocks,
    const std::vector<std::uint32_t>& slots,
    MxForm form = MxForm::mxfp4,
    std::uint32_t count = kMxSlots) {
    const bool fp32 = out.dtype() == DataType::FLOAT32;
    const std::vector<float> got = out.to_vector<float>();
    const std::size_t block = std::size_t{rows} * m.n;
    double d2 = 0, w2 = 0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto xs =
            std::span<const float>(x).subspan(std::size_t{x_blocks[i]} * rows * m.k, std::size_t{rows} * m.k);
        const std::vector<float> want = mx_host_mm(xs, rows, mx_weights(m, form, count)[slots[i]].w);
        for (std::size_t j = 0; j < block; ++j) {
            const double w = fp32 ? want[j] : ttiom::test::devexp::round_bf16(want[j]);
            const double d = double(got[(blocks[i] * block) + j]) - w;
            d2 += d * d;
            w2 += w * w;
        }
    }
    return std::sqrt(d2 / std::max(w2, 1e-30));
}

double mx_bound(DataType out) { return out == DataType::FLOAT32 ? 5e-3 : 6e-3; }

Tensor mx_x(ttnn::MeshDevice& dev, const std::vector<float>& x, const std::vector<std::uint32_t>& d) {
    return Tensor::from_vector(x, mx_spec(DataType::BFLOAT16, Layout::TILE, d), &dev);
}

// A grouped call over the groups' `slots` of `count` slots at m: 32 rows a group, x shared ([1, 1, 32, K]) or copied
// ([1, G, 32, K]: x repeated into every group, or with per_group each group its own rows, as down's h). check: +inf
// when any group's rows differ in a bit from the scan output of the same x rows and slot (run once in make), else the
// rel L2 against the fp64 host matmul. per_group needs distinct slots (the scan's per-slot x holds one block a slot).
// A slot of ttiom::ops::kMxfp4Pad is a padding group: its rows must be +0.
Case mx_grouped_case(
    ttnn::MeshDevice& d,
    const MxShape& m,
    std::uint32_t count,
    const std::vector<std::uint32_t>& slots,
    bool shared,
    bool per_group,
    DataType odt,
    float sigma,
    std::uint32_t seed) {
    using ttiom::ops::Mxfp4Mode;
    const auto G = static_cast<std::uint32_t>(slots.size());
    const Tensor w = mx_slots(d, m, MxForm::mxfp4, count);
    const std::vector<std::uint16_t> idx(slots.begin(), slots.end());
    const Tensor it = Tensor::from_vector(idx, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, G}), &d);
    const std::size_t block = std::size_t{R} * m.k;
    const std::vector<float> x = mx_fp8_rows(std::size_t{per_group ? G : 1U} * R, m.k, seed, sigma);
    std::vector<std::uint32_t> groups(G), x_blocks(G, 0), real, real_x, real_slots;  // real: not padding
    std::iota(groups.begin(), groups.end(), 0U);
    if (per_group) {
        x_blocks = groups;
    }
    for (std::uint32_t g = 0; g < G; ++g) {
        if (slots[g] != ttiom::ops::kMxfp4Pad) {
            real.push_back(g);
            real_x.push_back(x_blocks[g]);
            real_slots.push_back(slots[g]);
        }
    }
    Tensor xt;
    if (shared) {
        xt = mx_x(d, x, {1, 1, R, m.k});
    } else {
        std::vector<float> copies;
        copies.reserve(block * G);
        for (std::uint32_t g = 0; g < G; ++g) {
            const auto first = x.begin() + static_cast<std::ptrdiff_t>(block * x_blocks[g]);
            copies.insert(copies.end(), first, first + static_cast<std::ptrdiff_t>(block));
        }
        xt = mx_x(d, copies, {1, G, R, m.k});
    }
    // the scan of the same x rows and slots
    std::vector<float> scan_x(per_group ? block * count : block, 0.0F);
    for (std::size_t i = 0; i < (per_group ? real.size() : 1U); ++i) {
        std::copy_n(
            x.begin() + static_cast<std::ptrdiff_t>(block * (per_group ? real[i] : 0)),
            block,
            scan_x.begin() + static_cast<std::ptrdiff_t>(per_group ? block * real_slots[i] : 0));
    }
    const Tensor scan_out = zeros(d, {1, count, R, m.n}, odt);
    ttiom::ops::mxfp4_matmul(
        Mxfp4Mode::scan,
        mx_x(d, scan_x, {1, per_group ? count : 1U, R, m.k}),
        w,
        mx_mask_tensor(d, real_slots, count),
        scan_out);
    const auto scan = std::make_shared<const std::vector<float>>(scan_out.to_vector<float>());
    const Tensor out = zeros(d, {1, G, R, m.n}, odt);
    return Case{
        .run = [=] { ttiom::ops::mxfp4_matmul(Mxfp4Mode::grouped, xt, w, it, out); },
        .check =
            [=] {
                const std::vector<float> got = out.to_vector<float>();
                const std::size_t rows = std::size_t{R} * m.n;
                const std::vector<float> zero(rows, 0.0F);
                for (std::uint32_t g = 0; g < G; ++g) {
                    const float* want =
                        slots[g] == ttiom::ops::kMxfp4Pad ? zero.data() : scan->data() + (rows * slots[g]);
                    if (std::memcmp(got.data() + (rows * g), want, rows * sizeof(float)) != 0) {
                        return std::numeric_limits<double>::infinity();
                    }
                }
                return mx_check(out, x, m, R, real, real_x, real_slots, MxForm::mxfp4, count);
            },
        .against = "fp64 host, bitwise scan",
        .bound = mx_bound(odt)};
}

// The groups' slots of a compact call with `distinct` picked slots i · count / distinct, padded to G groups by
// repeating the last (devexp::CompactStage under bfp8_slot_matmul, and before OP-MXFP4-MATMUL-COMPACT) or with the
// padding index (pad).
std::vector<std::uint32_t> mx_padded(std::uint32_t distinct, std::uint32_t G, std::uint32_t count, bool pad = false) {
    std::vector<std::uint32_t> v = mx_spread(distinct, count);
    v.resize(G, pad ? std::uint32_t{ttiom::ops::kMxfp4Pad} : v.back());
    return v;
}

void add_mxfp4_matmul(Table& t) {
    using ttiom::ops::Mxfp4Mode;
    const auto bytes = [](const MxShape& m, std::uint32_t n) { return n * (double(m.n) * m.k / 2048) * kMxPageBytes; };
    for (const MxShape& m : kMxShapes) {
        const bool down = m.n == 5120;
        const DataType odt = down ? DataType::FLOAT32 : DataType::BFLOAT16;
        const float sigma = down ? 0.05F : 1.0F;
        for (const std::uint32_t n : {1U, 2U, 8U, 20U}) {
            const auto make = [=](ttnn::MeshDevice& d) {
                const Tensor w = mx_slots(d, m);
                const std::vector<std::uint32_t> active = mx_spread(n);
                const Tensor mask = mx_mask_tensor(d, active);
                const std::uint32_t xs = down ? kMxSlots : 1;  // down: per-slot h
                const std::vector<float> x = mx_fp8_rows(std::size_t{xs} * R, m.k, 7 + m.n, sigma);
                const Tensor xt = mx_x(d, x, {1, xs, R, m.k});
                const Tensor out = zeros(d, {1, kMxSlots, R, m.n}, odt);
                return Case{
                    .run = [=] { ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, xt, w, mask, out); },
                    .check =
                        [=] {
                            const std::vector<std::uint32_t> xb = down ? active : std::vector<std::uint32_t>(n, 0);
                            return mx_check(out, x, m, R, active, xb, active);
                        },
                    .against = "fp64 host",
                    .bound = mx_bound(odt)};
            };
            t.push_back({std::format("mxfp4_matmul/{}-scan-n{}", m.name, n), 20, bytes(m, n), make});
        }
        for (const std::uint32_t mg : {32U, 64U, 128U}) {
            for (const std::uint32_t n : {1U, 8U}) {
                const auto make = [=](ttnn::MeshDevice& d) {
                    const Tensor w = mx_slots(d, m);
                    const std::vector<std::uint32_t> slots = mx_spread(n);
                    const std::vector<std::uint16_t> idx(slots.begin(), slots.end());
                    const Tensor it =
                        Tensor::from_vector(idx, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, n}), &d);
                    const std::vector<float> x = mx_fp8_rows(std::size_t{n} * mg, m.k, 11 + mg + n, sigma);
                    const Tensor xt = mx_x(d, x, {1, n, mg, m.k});
                    const Tensor out = zeros(d, {1, n, mg, m.n}, odt);
                    std::vector<std::uint32_t> groups(n);
                    std::iota(groups.begin(), groups.end(), 0U);
                    return Case{
                        .run = [=] { ttiom::ops::mxfp4_matmul(Mxfp4Mode::grouped, xt, w, it, out); },
                        .check = [=] { return mx_check(out, x, m, mg, groups, groups, slots); },
                        .against = "fp64 host",
                        .bound = mx_bound(odt)};
                };
                t.push_back(
                    {std::format("mxfp4_matmul/{}-grouped-mg{}-g{}", m.name, mg, n), 20, bytes(m, n), make, n * mg});
            }
        }
        // The compact path (DECODE-MOE-COMPACT): 8 groups on 6 distinct slots and 2 repeats of the
        // last, x copied into each group (before OP-MXFP4-MATMUL-COMPACT) or shared; -g6: the 6 alone; -g8-pad: the
        // 6 and 2 padding groups (kMxfp4Pad, the compact path since). Down reads per-group h, never a shared x: its
        // groups are copied, the 6 alone or with 2 padding groups.
        const auto compact = [&](const std::string& variant, std::uint32_t G, bool shared, bool pad) {
            const std::vector<std::uint32_t> slots = mx_padded(6, G, kMxSlots, pad);
            const auto make = [=](ttnn::MeshDevice& d) {
                return mx_grouped_case(d, m, kMxSlots, slots, shared, down, odt, sigma, 13 + m.n);
            };
            t.push_back({std::format("mxfp4_matmul/{}-{}", m.name, variant), 20, bytes(m, pad ? 6 : G), make});
        };
        if (down) {
            compact("grouped-copied-g6", 6, false, false);
            compact("grouped-copied-g8-pad", 8, false, true);
            continue;
        }
        compact("grouped-copied-g8", 8, false, false);
        compact("grouped-shared-g8", 8, true, false);
        compact("grouped-shared-g6", 6, true, false);
        compact("grouped-shared-g8-pad", 8, true, true);
    }
    for (const std::uint32_t n : {1U, 2U, 8U}) {
        // Replay r's set: the eager set shifted by 1, 2, 3, 4, 6, 7 (never a multiple of 5, n = 8's period), so each
        // differs from the last and from the eager calls'.
        const auto set = [n](int replay) {
            const std::uint32_t shift = replay + 1 + (replay >= 4 ? 1 : 0);
            std::vector<std::uint32_t> v = mx_spread(n);
            for (std::uint32_t& s : v) {
                s = (s + shift) % kMxSlots;
            }
            return v;
        };
        const auto make = [=](ttnn::MeshDevice& d) {
            const MxShape g = kMxShapes[0], u = kMxShapes[1], dn = kMxShapes[2];
            const Tensor wg = mx_slots(d, g), wu = mx_slots(d, u), wd = mx_slots(d, dn);
            const auto mask = std::make_shared<Tensor>(mx_mask_tensor(d, mx_spread(n)));
            const Tensor x = mx_x(d, mx_fp8_rows(R, g.k, 1, 1.0F), {1, 1, R, g.k});
            const Tensor h = mx_x(d, mx_fp8_rows(std::size_t{kMxSlots} * R, dn.k, 2, 0.05F), {1, kMxSlots, R, dn.k});
            const auto outs = [&] {
                return std::array<Tensor, 3>{
                    zeros(d, {1, kMxSlots, R, g.n}, DataType::BFLOAT16),
                    zeros(d, {1, kMxSlots, R, u.n}, DataType::BFLOAT16),
                    zeros(d, {1, kMxSlots, R, dn.n}, DataType::FLOAT32)};
            };
            const std::array<Tensor, 3> out = outs(), eager = outs();
            const auto layer = [=](const std::array<Tensor, 3>& o) {
                ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, x, wg, *mask, o[0]);
                ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, x, wu, *mask, o[1]);
                ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, h, wd, *mask, o[2]);
            };
            return Case{
                .run = [=] { layer(out); },
                .differing =
                    [=] {
                        layer(eager);  // on the last replay's mask
                        return bf16_differing(out[0], eager[0]) + bf16_differing(out[1], eager[1]) +
                               differing(out[2], eager[2]);
                    },
                .before_replay =
                    [=](int r) {
                        const Tensor host = Tensor::from_vector(mx_mask(set(r)), mask->tensor_spec());
                        ttnn::copy_to_device(host, *mask, ttnn::QueueId(0));
                    },
                .against = "eager",
                .bound = 0};
        };
        const double layer_bytes = bytes(kMxShapes[0], n) + bytes(kMxShapes[1], n) + bytes(kMxShapes[2], n);
        t.push_back({std::format("mxfp4_matmul/bl-slotlist-n{}", n), 20, layer_bytes, make});
    }
    // Qwen's decode shapes (OP-MXFP4-MATMUL-COMPACT), S = 64 slots as bfp8_slot_matmul's twins: gate [512, 2048] (up
    // is gate's shape) and down [2048, 512], G groups or active slots on slots i · 64 / G.
    // qwen-gate-grouped-copied-g<G> (DECODE-MOE-COMPACT's compact path), -grouped-shared-g<G> (its gate and up after
    // this leaf), -scan-n<G> (shared x); -grouped-shared-g8-u6: 6 distinct slots and 2 repeats of the last, -g8-pad6:
    // the 6 and 2 padding groups, -g6: the 6 alone. qwen-down: per-group h, -grouped-copied and -scan-n<G> (per-slot
    // h).
    constexpr std::uint32_t kQwenSlots = 64;
    constexpr MxShape kQwenGate{"gate", 512, 2048}, kQwenDown{"down", 2048, 512};
    for (const MxShape& m : {kQwenGate, kQwenDown}) {
        const bool down = m.n > m.k;
        const DataType odt = down ? DataType::FLOAT32 : DataType::BFLOAT16;
        const float sigma = down ? 0.05F : 1.0F;
        const auto grouped = [&](const std::string& variant, const std::vector<std::uint32_t>& slots, bool shared) {
            const auto make = [=](ttnn::MeshDevice& d) {
                return mx_grouped_case(d, m, kQwenSlots, slots, shared, down, odt, sigma, 17 + m.n);
            };
            t.push_back(
                {std::format("mxfp4_matmul/qwen-{}-{}", m.name, variant),
                 20,
                 bytes(
                     m,
                     static_cast<std::uint32_t>(std::count_if(
                         slots.begin(), slots.end(), [](std::uint32_t v) { return v != ttiom::ops::kMxfp4Pad; }))),
                 make});
        };
        for (const std::uint32_t G : {8U, 16U, 32U, 64U}) {
            grouped(std::format("grouped-copied-g{}", G), mx_spread(G, kQwenSlots), false);
            if (!down) {
                grouped(std::format("grouped-shared-g{}", G), mx_spread(G, kQwenSlots), true);
            }
            const auto make = [=](ttnn::MeshDevice& d) {
                const Tensor w = mx_slots(d, m, MxForm::mxfp4, kQwenSlots);
                const std::vector<std::uint32_t> active = mx_spread(G, kQwenSlots);
                const Tensor mask = mx_mask_tensor(d, active, kQwenSlots);
                const std::uint32_t xs = down ? kQwenSlots : 1;  // down: per-slot h
                const std::vector<float> x = mx_fp8_rows(std::size_t{xs} * R, m.k, 7 + m.n, sigma);
                const Tensor xt = mx_x(d, x, {1, xs, R, m.k});
                const Tensor out = zeros(d, {1, kQwenSlots, R, m.n}, odt);
                return Case{
                    .run = [=] { ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, xt, w, mask, out); },
                    .check =
                        [=] {
                            const std::vector<std::uint32_t> xb = down ? active : std::vector<std::uint32_t>(G, 0);
                            return mx_check(out, x, m, R, active, xb, active, MxForm::mxfp4, kQwenSlots);
                        },
                    .against = "fp64 host",
                    .bound = mx_bound(odt)};
            };
            t.push_back({std::format("mxfp4_matmul/qwen-{}-scan-n{}", m.name, G), 20, bytes(m, G), make});
        }
        if (!down) {
            grouped("grouped-shared-g8-u6", mx_padded(6, 8, kQwenSlots), true);
            grouped("grouped-shared-g8-pad6", mx_padded(6, 8, kQwenSlots, true), true);
            grouped("grouped-shared-g6", mx_spread(6, kQwenSlots), true);
        }
        // Qwen's prefill grouped shapes (PREFILL-MOE-PASSES): [n, Mg] pairs covering the main passes
        // ([32, 128], [64, 64], [128, 32]) and the common smaller buckets ([16, 128], [32, 64], [32, 32]).
        struct PrefillShape {
            std::uint32_t n, mg;
        };
        for (const PrefillShape ps : {PrefillShape{32, 128}, {64, 64}, {128, 32}, {16, 128}, {32, 64}, {32, 32}}) {
            const std::uint32_t count = std::max(kQwenSlots, ps.n);
            const auto make = [=](ttnn::MeshDevice& d) {
                const Tensor w = mx_slots(d, m, MxForm::mxfp4, count);
                const std::vector<std::uint32_t> slots = mx_spread(ps.n, count);
                const std::vector<std::uint16_t> idx(slots.begin(), slots.end());
                const Tensor it =
                    Tensor::from_vector(idx, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, ps.n}), &d);
                const std::vector<float> x = mx_fp8_rows(std::size_t{ps.n} * ps.mg, m.k, 19 + ps.mg + ps.n, sigma);
                const Tensor xt = mx_x(d, x, {1, ps.n, ps.mg, m.k});
                const Tensor out = zeros(d, {1, ps.n, ps.mg, m.n}, odt);
                std::vector<std::uint32_t> groups(ps.n);
                std::iota(groups.begin(), groups.end(), 0U);
                return Case{
                    .run = [=] { ttiom::ops::mxfp4_matmul(Mxfp4Mode::grouped, xt, w, it, out); },
                    .check = [=] { return mx_check(out, x, m, ps.mg, groups, groups, slots, MxForm::mxfp4, count); },
                    .against = "fp64 host",
                    .bound = mx_bound(odt)};
            };
            t.push_back(
                {std::format("mxfp4_matmul/qwen-{}-prefill-mg{}-g{}", m.name, ps.mg, ps.n),
                 20,
                 bytes(m, ps.n),
                 make,
                 ps.n * ps.mg});
        }
    }
}

// ---- bfp8_slot_matmul: ttiom::ops::bfp8_slot_matmul on BFP8_b pages (make_bfp8_pages) in S = 64 slots at Qwen's
// expert dims, gate [512, 2048] (up is gate's shape) and down [2048, 512]; each case beside its twin mx-<case>,
// mxfp4_matmul at the same dims, x and picks on make_coded_pages. <m>-scan-n<n>: decode, 32 rows on n of the 64
// slots (i · 64 / n), shared x and bf16 out for gate, per-slot h and fp32 out for down; <m>-grouped-mg<Mg>-g<n>:
// prefill, n groups of Mg rows on slots i · 64 / n. x: random bf16 (sigma 1.0 gate, 0.05 down); LoFi on mxfp4
// drops bf16 x's low bits (~0.0041 rel L2 in fp32 out, ~0.0048 in bf16 out), while HiFi4 on bfp8 is exact.
// check: rel L2 against an fp64 host matmul on the decoded pages, with the op tests' bounds. GB/s: the active pages'
// read rate.

void add_bfp8_slot_matmul(Table& t) {
    using ttiom::ops::SlotMode;
    constexpr std::uint32_t kSlots = 64;
    constexpr MxShape kShapes[] = {{"gate", 512, 2048}, {"down", 2048, 512}};
    const auto bf16_rows = [](MxForm form, std::size_t rows, std::size_t cols, std::uint32_t seed, float sigma) {
        if (form == MxForm::mxfp4) {
            return mx_fp8_rows(rows, cols, seed, sigma);
        }
        std::mt19937 gen(seed);
        std::normal_distribution<float> nd(0.0F, sigma);
        std::vector<float> x(rows * cols);
        for (auto& v : x) {
            v = ttiom::test::devexp::round_bf16(nd(gen));
        }
        return x;
    };
    std::array<Table, 2> forms;  // bfp8, then the mx twins in the same order
    for (const MxForm form : {MxForm::bfp8, MxForm::mxfp4}) {
        Table& f = forms[form == MxForm::bfp8 ? 0 : 1];
        const auto op = form == MxForm::bfp8 ? &ttiom::ops::bfp8_slot_matmul : &ttiom::ops::mxfp4_matmul;
        const std::string prefix = form == MxForm::bfp8 ? "" : "mx-";
        const double page_elems = form == MxForm::bfp8 ? 1024 : 2048;
        const auto bytes = [=](const MxShape& m, std::uint32_t n) {
            return n * (double(m.n) * m.k / page_elems) * kMxPageBytes;
        };
        for (const MxShape& m : kShapes) {
            const bool down = m.n > m.k;
            const DataType odt = down ? DataType::FLOAT32 : DataType::BFLOAT16;
            const float sigma = down ? 0.05F : 1.0F;
            for (const std::uint32_t n : {1U, 8U, 64U}) {
                const auto make = [=](ttnn::MeshDevice& d) {
                    const Tensor w = mx_slots(d, m, form, kSlots);
                    const std::vector<std::uint32_t> active = mx_spread(n, kSlots);
                    const Tensor mask = mx_mask_tensor(d, active, kSlots);
                    const std::uint32_t xs = down ? kSlots : 1;  // down: per-slot h
                    const std::vector<float> x = bf16_rows(form, std::size_t{xs} * R, m.k, 7 + m.n, sigma);
                    const Tensor xt = mx_x(d, x, {1, xs, R, m.k});
                    const Tensor out = zeros(d, {1, kSlots, R, m.n}, odt);
                    return Case{
                        .run = [=] { op(SlotMode::scan, xt, w, mask, out); },
                        .check =
                            [=] {
                                const std::vector<std::uint32_t> xb = down ? active : std::vector<std::uint32_t>(n, 0);
                                return mx_check(out, x, m, R, active, xb, active, form, kSlots);
                            },
                        .against = "fp64 host",
                        .bound = mx_bound(odt)};
                };
                f.push_back({std::format("bfp8_slot_matmul/{}{}-scan-n{}", prefix, m.name, n), 20, bytes(m, n), make});
            }
            for (const std::uint32_t mg : {32U, 64U, 128U}) {
                for (const std::uint32_t n : {1U, 8U}) {
                    const auto make = [=](ttnn::MeshDevice& d) {
                        const Tensor w = mx_slots(d, m, form, kSlots);
                        const std::vector<std::uint32_t> slots = mx_spread(n, kSlots);
                        const std::vector<std::uint16_t> idx(slots.begin(), slots.end());
                        const Tensor it =
                            Tensor::from_vector(idx, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, n}), &d);
                        const std::vector<float> x = bf16_rows(form, std::size_t{n} * mg, m.k, 11 + mg + n, sigma);
                        const Tensor xt = mx_x(d, x, {1, n, mg, m.k});
                        const Tensor out = zeros(d, {1, n, mg, m.n}, odt);
                        std::vector<std::uint32_t> groups(n);
                        std::iota(groups.begin(), groups.end(), 0U);
                        return Case{
                            .run = [=] { op(SlotMode::grouped, xt, w, it, out); },
                            .check = [=] { return mx_check(out, x, m, mg, groups, groups, slots, form, kSlots); },
                            .against = "fp64 host",
                            .bound = mx_bound(odt)};
                    };
                    f.push_back(
                        {std::format("bfp8_slot_matmul/{}{}-grouped-mg{}-g{}", prefix, m.name, mg, n),
                         20,
                         bytes(m, n),
                         make,
                         n * mg});
                }
            }
        }
    }
    for (std::size_t i = 0; i < forms[0].size(); ++i) {  // each case beside its twin
        t.push_back(forms[0][i]);
        t.push_back(forms[1][i]);
    }
}

// ---- bfp4_slot_matmul: native Bfp4_b slot-indexed expert matmul (576 B N-major kn pages, LoFi) at Qwen4
// gate [512, 2048] (BF16 out, shared x) and down [2048, 512] (FP32 out, per-group/per-slot x), S = 64, G = 8.

std::vector<float> bfp4_decode_kn(std::span<const std::byte> pages, std::uint32_t N, std::uint32_t K) {
    const std::uint32_t nt = N / 32, kt = K / 32;
    std::vector<float> out(std::size_t{N} * K, 0.0f);
    for (std::uint32_t tc = 0; tc < nt; ++tc) {
        for (std::uint32_t tr = 0; tr < kt; ++tr) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(
                pages.data() + (((std::size_t{tc} * kt) + tr) * ttiom::cache::detail::kBfp4PageBytes));
            for (std::uint32_t f = 0; f < 4; ++f) {
                const std::uint32_t kr = (f / 2) * 16, nc = (f % 2) * 16;
                for (std::uint32_t fr = 0; fr < 16; ++fr) {
                    const std::uint8_t e = p[(16 * f) + fr];
                    const float scale = (e == 0) ? 0.0f : std::ldexp(1.0f, static_cast<int>(e) - 129);
                    for (std::uint32_t fc = 0; fc < 16; ++fc) {
                        const std::uint8_t byte = p[64 + (128 * f) + (8 * fr) + (fc / 2)];
                        const std::uint8_t code = (fc & 1U) != 0U ? (byte >> 4U) : (byte & 0x0FU);
                        const int mag = code & 0x7;
                        const float val = (mag == 0) ? 0.0f : ((code & 0x8) != 0 ? -float(mag) : float(mag)) * scale;
                        out[(std::size_t{(tc * 32) + nc + fc} * K) + (tr * 32) + kr + fr] = val;
                    }
                }
            }
        }
    }
    return out;
}

double bfp4_slot_check(
    const Tensor& out,
    const std::vector<float>& x,
    const std::vector<std::vector<float>>& decoded_slots,
    const MxShape& m,
    const std::vector<std::uint32_t>& out_blocks,
    const std::vector<std::uint32_t>& x_blocks,
    const std::vector<std::uint32_t>& slots) {
    const std::vector<float> got = out.to_vector<float>();
    const bool fp32 = out.dtype() == DataType::FLOAT32;
    const std::size_t threads = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 16);
    double d2 = 0.0, w2 = 0.0;
    for (std::size_t idx = 0; idx < slots.size(); ++idx) {
        const float* x_ptr = x.data() + (std::size_t{x_blocks[idx]} * R * m.k);
        const float* w_ptr = decoded_slots[slots[idx]].data();
        const float* g_ptr = got.data() + (std::size_t{out_blocks[idx]} * R * m.n);
        std::vector<std::pair<double, double>> partials(threads, {0.0, 0.0});
        std::vector<std::future<void>> jobs;
        jobs.reserve(threads);
        for (std::size_t t = 0; t < threads; ++t) {
            jobs.push_back(std::async(std::launch::async, [&, t] {
                double ld2 = 0.0, lw2 = 0.0;
                for (std::uint32_t n = static_cast<std::uint32_t>(t); n < m.n;
                     n += static_cast<std::uint32_t>(threads)) {
                    const float* wr = w_ptr + (std::size_t{n} * m.k);
                    for (std::uint32_t r = 0; r < R; ++r) {
                        double acc = 0.0;
                        const float* xr = x_ptr + (std::size_t{r} * m.k);
                        for (std::uint32_t k = 0; k < m.k; ++k) {
                            acc += double(xr[k]) * double(wr[k]);
                        }
                        const double want =
                            fp32 ? acc : double(ttiom::test::devexp::round_bf16(static_cast<float>(acc)));
                        const double d = double(g_ptr[(std::size_t{r} * m.n) + n]) - want;
                        ld2 += d * d;
                        lw2 += want * want;
                    }
                }
                partials[t] = {ld2, lw2};
            }));
        }
        for (auto& j : jobs) {
            j.get();
        }
        for (const auto& [ld2, lw2] : partials) {
            d2 += ld2;
            w2 += lw2;
        }
    }
    return std::sqrt(d2 / std::max(w2, 1e-30));
}

void add_bfp4_slot_matmul(Table& t) {
    using ttiom::ops::kBfp4PageBytes;
    using ttiom::ops::kBfp4PageWords;
    using ttiom::ops::SlotMode;
    constexpr std::uint32_t kSlots = 64;
    constexpr std::uint32_t kG = 8;
    constexpr MxShape kShapes[] = {{"gate", 512, 2048}, {"down", 2048, 512}};
    constexpr double kActiveBytes = double(kG) * 1024.0 * double(kBfp4PageBytes);

    struct Bfp4BenchWeights {
        std::vector<std::uint32_t> words;
        std::vector<std::vector<float>> decoded;
        std::uint32_t pages_per_slot = 0;
    };
    const auto make_weights = [](const MxShape& m, const std::vector<std::uint32_t>& active) {
        const std::uint32_t P = (m.k / 32) * (m.n / 32);
        auto fx = std::make_shared<Bfp4BenchWeights>();
        fx->pages_per_slot = P;
        fx->words.resize(std::size_t{kSlots} * P * kBfp4PageWords, 0U);
        fx->decoded.resize(kSlots);
        std::mt19937 gen((m.n * 29U) + m.k);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<float> w_nk(std::size_t{m.n} * m.k);
        std::vector<std::byte> pages(std::size_t{P} * kBfp4PageBytes);
        for (const std::uint32_t s : active) {
            for (float& v : w_nk) {
                v = nd(gen);
            }
            const auto err = ttiom::cache::detail::bfp4_kn_strips_from_gguf(
                ttiom::gguf::Type::F32, std::as_bytes(std::span<const float>(w_nk)), pages, m.k);
            if (err.has_value()) {
                throw std::runtime_error("bfp4_slot_matmul opbench: packer error");
            }
            std::memcpy(fx->words.data() + (std::size_t{s} * P * kBfp4PageWords), pages.data(), pages.size());
            fx->decoded[s] = bfp4_decode_kn(pages, m.n, m.k);
        }
        return fx;
    };
    const auto bf16_vec = [](std::size_t rows, std::size_t cols, std::uint32_t seed, float sigma) {
        std::mt19937 gen(seed);
        std::normal_distribution<float> nd(0.0f, sigma);
        std::vector<float> x(rows * cols);
        for (float& v : x) {
            v = ttiom::test::devexp::round_bf16(nd(gen));
        }
        return x;
    };

    for (const MxShape& m : kShapes) {
        const bool down = m.n > m.k;
        const DataType odt = down ? DataType::FLOAT32 : DataType::BFLOAT16;
        const float sigma = down ? 0.05f : 1.0f;
        const std::vector<std::uint32_t> active = mx_spread(kG, kSlots);

        // Grouped variant: gate-grouped-shared-g8 (shared x) / down-grouped-g8 (per-group x).
        {
            const std::string variant = down ? "down-grouped-g8" : "gate-grouped-shared-g8";
            const auto make = [=](ttnn::MeshDevice& d) {
                const auto fx = make_weights(m, active);
                const Tensor w = Tensor::from_vector(
                    fx->words,
                    mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, kSlots, fx->pages_per_slot, kBfp4PageWords}),
                    &d);
                const std::vector<std::uint16_t> idx(active.begin(), active.end());
                const Tensor it =
                    Tensor::from_vector(idx, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, kG}), &d);
                const std::uint32_t xs = down ? kG : 1U;
                const std::vector<float> x = bf16_vec(std::size_t{xs} * R, m.k, 17U + m.n, sigma);
                const Tensor xt = mx_x(d, x, {1, xs, R, m.k});
                const Tensor out = zeros(d, {1, kG, R, m.n}, odt);
                std::vector<std::uint32_t> groups(kG);
                std::iota(groups.begin(), groups.end(), 0U);
                const std::vector<std::uint32_t> xb = down ? groups : std::vector<std::uint32_t>(kG, 0U);
                return Case{
                    .run = [=] { ttiom::ops::bfp4_slot_matmul(SlotMode::grouped, xt, w, it, out); },
                    .check = [=] { return bfp4_slot_check(out, x, fx->decoded, m, groups, xb, active); },
                    .against = "fp64 host",
                    .bound = 0.008};
            };
            t.push_back({std::format("bfp4_slot_matmul/{}", variant), 20, kActiveBytes, make});
        }

        // Scan variant: gate-scan-n8 (shared x) / down-scan-n8 (per-slot x).
        {
            const auto make = [=](ttnn::MeshDevice& d) {
                const auto fx = make_weights(m, active);
                const Tensor w = Tensor::from_vector(
                    fx->words,
                    mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, kSlots, fx->pages_per_slot, kBfp4PageWords}),
                    &d);
                const Tensor mask = mx_mask_tensor(d, active, kSlots);
                const std::uint32_t xs = down ? kSlots : 1U;
                const std::vector<float> x = bf16_vec(std::size_t{xs} * R, m.k, 23U + m.n, sigma);
                const Tensor xt = mx_x(d, x, {1, xs, R, m.k});
                const Tensor out = zeros(d, {1, kSlots, R, m.n}, odt);
                const std::vector<std::uint32_t> xb = down ? active : std::vector<std::uint32_t>(kG, 0U);
                return Case{
                    .run = [=] { ttiom::ops::bfp4_slot_matmul(SlotMode::scan, xt, w, mask, out); },
                    .check = [=] { return bfp4_slot_check(out, x, fx->decoded, m, active, xb, active); },
                    .against = "fp64 host",
                    .bound = 0.008};
            };
            t.push_back({std::format("bfp4_slot_matmul/{}-scan-n8", m.name), 20, kActiveBytes, make});
        }
    }
}

// ---- qsa_attention: ttiom::ops::qsa_attention on K/V [1, 2, 131,072, 256] of seeded bf16-exact values stored as
// BFP8_b or bf16, q [1, 16, R, 256] bf16 (fp32: -fp32q), lists by qsa_list at L = 2,052 (K = 512), out filled with
// 7.0 before the replays. decode-1: R = 32, row 0 n = 2,051 picked over all 131,072 rows, rows 1-31 padded;
// decode-32: row r n = 2,051 in region r of 4,096 rows; pad-32: every row padded; prefill-2048: causal_lists of an
// 8k prompt's last chunk (positions 6,144 .. 8,191, K = 512: n 2,048 .. 2,051). Bounding-term variants (BFP8_b,
// bf16 q, through detail::qsa_attention): -p<P> at P entries a piece (the others: kQsaPieceEntries), -f<F> at combine
// fan-in F (the others: kQsaCombineFanIn); decode-1-n128 one row of n = 128 (one piece); prefill-2048-bfp8-stage<s>
// with at most s slots of the K/V stage (0: every entry from DRAM; 1: 3,520 rows staged, the rest of the window from
// DRAM).
// check: the worst sampled row's rel L2 (every row at R = 32, every 64th of prefill's) against qsa_reference on q as
// uploaded and the row's K/V rows as read back; a NaN row, or a padded row not all +0, counts as +inf. GB/s: the K/V
// bytes the valid entries name (a 256-value row: 272 B BFP8_b, 512 B bf16; 2 heads, K and V), the gather's rate.

namespace qsa = ttiom::test::qsa;

constexpr std::uint32_t kQsaSeq = 131'072;
constexpr std::uint32_t kQsaListLen = 2052;
constexpr std::uint32_t kQsaFullRow = 2051;
constexpr float kQsaScale = 1.0F / 16.0F;

// The worst rel L2 of the sampled rows r = 0, step, 2·step, ...: each row against qsa_reference on a compact copy of
// the K/V rows it names (entries remapped to 0 .. n − 1: the same fp64 result), so no fp64 copy of all of K/V.
double qsa_check(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& out,
    const std::vector<std::uint32_t>& list,
    std::uint32_t rows,
    std::uint32_t step) {
    constexpr std::size_t kD = qsa::kHeadDim;
    const std::vector<float> qv = q.to_vector<float>(), kv = k.to_vector<float>(), vv = v.to_vector<float>();
    const std::vector<float> got = out.to_vector<float>();
    double worst = 0;
    for (std::uint32_t r = 0; r < rows; r += step) {
        const auto row = std::span(list).subspan(std::size_t{r} * kQsaListLen, kQsaListLen);
        const std::uint32_t n = qsa::valid_entries(row);
        if (n == 0) {
            const auto got_row = std::span(got).subspan(std::size_t{r} * qsa::kOutWidth, qsa::kOutWidth);
            if (std::any_of(
                    got_row.begin(), got_row.end(), [](float x) { return std::bit_cast<std::uint32_t>(x) != 0; })) {
                return INFINITY;
            }
            continue;
        }
        std::vector<double> qc(qsa::kQHeads * kD), kc(qsa::kKvHeads * n * kD), vc(kc.size());
        for (std::size_t h = 0; h < qsa::kQHeads; ++h) {
            std::copy_n(&qv[((h * rows) + r) * kD], kD, &qc[h * kD]);
        }
        for (std::size_t g = 0; g < qsa::kKvHeads; ++g) {
            for (std::size_t j = 0; j < n; ++j) {
                const std::size_t from = ((g * kQsaSeq) + row[j]) * kD, to = ((g * n) + j) * kD;
                std::copy_n(&kv[from], kD, &kc[to]);
                std::copy_n(&vv[from], kD, &vc[to]);
            }
        }
        std::vector<std::uint32_t> entries(n);
        std::iota(entries.begin(), entries.end(), 0U);
        std::vector<double> want(qsa::kOutWidth);
        const int ni = static_cast<int>(n);
        qsa::qsa_reference(1, 1, ni, ni, qc, kc, vc, entries, kQsaScale, want);
        const double e =
            qsa::row_rel_l2(want, std::span(got).subspan(std::size_t{r} * qsa::kOutWidth, qsa::kOutWidth), 0);
        worst = std::isnan(e) ? INFINITY : std::max(worst, e);  // std::max would drop a NaN row
    }
    return worst;
}

void add_qsa_attention(Table& t) {
    using Rows = std::vector<qsa::RowPicks>;
    const auto decode = [](std::uint32_t n) {
        return [=] {
            Rows rows(R);
            rows[0] = qsa::region_picks(51, 0, kQsaSeq, n);
            return rows;
        };
    };
    const auto decode_32 = [] {
        Rows rows;
        for (std::uint32_t r = 0; r < R; ++r) {
            rows.push_back(qsa::region_picks(52 + r, r * 4096, 4096, kQsaFullRow));
        }
        return rows;
    };
    const auto pad_32 = [] { return Rows(R); };
    const auto prefill = [] { return qsa::causal_lists(53, kChunk, 6144, 0, 512); };
    // n of every row, for the GB/s column without building the lists: decode n, decode-32 32 · 2,051, prefill the
    // causal rows' 2,048 + (p + 1) mod 4.
    double prefill_entries = 0;
    for (std::uint32_t p = 6144; p < 6144 + kChunk; ++p) {
        prefill_entries += 2048 + ((p + 1) % 4);
    }
    const auto add = [&](const std::string& name,
                         std::uint32_t rows,
                         double entries,
                         const std::function<Rows()>& lists,
                         DataType kv_dt,
                         DataType q_dt,
                         std::uint32_t piece,  // 0 (and fan_in 0): ttiom::ops::qsa_attention's own P and F
                         std::uint32_t fan_in = 0,
                         std::uint32_t stage_slots = ttiom::ops::detail::kQsaStageAuto) {
        const auto make = [=](ttnn::MeshDevice& d) {
            const std::vector<std::uint32_t> list = qsa::qsa_list(lists(), kQsaListLen);
            std::vector<float> host(std::size_t{qsa::kKvHeads} * kQsaSeq * qsa::kHeadDim);
            const auto kv_spec = mx_spec(kv_dt, Layout::TILE, {1, qsa::kKvHeads, kQsaSeq, qsa::kHeadDim});
            qsa::fill(61, host, -1.0F, 1.0F, true);
            const Tensor k = Tensor::from_vector(host, kv_spec, &d);
            qsa::fill(62, host, -1.0F, 1.0F, true);
            const Tensor v = Tensor::from_vector(host, kv_spec, &d);
            std::vector<float> qh(std::size_t{qsa::kQHeads} * rows * qsa::kHeadDim);
            qsa::fill(63, qh, -1.0F, 1.0F, q_dt == DataType::BFLOAT16);
            const Tensor q =
                Tensor::from_vector(qh, mx_spec(q_dt, Layout::TILE, {1, qsa::kQHeads, rows, qsa::kHeadDim}), &d);
            const Tensor lt =
                Tensor::from_vector(list, mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, rows, kQsaListLen}), &d);
            const Tensor out = Tensor::from_vector(
                std::vector<float>(std::size_t{rows} * qsa::kOutWidth, 7.0F),
                mx_spec(q_dt, Layout::TILE, {1, 1, rows, qsa::kOutWidth}),
                &d);
            const std::uint32_t step = rows == R ? 1 : rows / 32;
            return Case{
                .run =
                    [=] {
                        if (piece == 0 && fan_in == 0 && stage_slots == ttiom::ops::detail::kQsaStageAuto) {
                            ttiom::ops::qsa_attention(q, k, v, lt, kQsaScale, out);
                        } else {
                            ttiom::ops::detail::qsa_attention(
                                q,
                                k,
                                v,
                                lt,
                                kQsaScale,
                                out,
                                piece == 0 ? ttiom::ops::detail::kQsaPieceEntries : piece,
                                fan_in == 0 ? ttiom::ops::detail::kQsaCombineFanIn : fan_in,
                                stage_slots);
                        }
                    },
                .check = [=] { return qsa_check(q, k, v, out, list, rows, step); },
                .against = "fp64 host",
                .bound = q_dt == DataType::FLOAT32 ? 1e-3 : 4e-3};
        };
        const double row_bytes = kv_dt == DataType::BFLOAT8_B ? 272 : 512;
        t.push_back({"qsa_attention/" + name, rows == R ? 20 : 1, entries * qsa::kKvHeads * 2 * row_bytes, make, rows});
    };
    const auto f32 = DataType::FLOAT32;
    const auto bf16 = DataType::BFLOAT16;
    for (const auto [kv_dt, tag] : {std::pair{DataType::BFLOAT8_B, "bfp8"}, std::pair{bf16, "bf16"}}) {
        add(std::format("decode-1-{}", tag), R, kQsaFullRow, decode(kQsaFullRow), kv_dt, bf16, 0);
        if (kv_dt == DataType::BFLOAT8_B) {
            add("decode-1-bfp8-fp32q", R, kQsaFullRow, decode(kQsaFullRow), kv_dt, f32, 0);
        }
        add(std::format("decode-32-{}", tag), R, 32.0 * kQsaFullRow, decode_32, kv_dt, bf16, 0);
        add(std::format("pad-32-{}", tag), R, 0, pad_32, kv_dt, bf16, 0);
        add(std::format("prefill-2048-{}", tag), kChunk, prefill_entries, prefill, kv_dt, bf16, 0);
    }
    const auto bfp8 = DataType::BFLOAT8_B;
    for (const std::uint32_t p : {32U, 64U, 96U, 128U, 160U, 192U, 256U}) {
        add(std::format("decode-1-bfp8-p{}", p), R, kQsaFullRow, decode(kQsaFullRow), bfp8, bf16, p);
    }
    for (const std::uint32_t f : {2U, 3U, 4U, 8U, 16U}) {
        add(std::format("decode-1-bfp8-f{}", f), R, kQsaFullRow, decode(kQsaFullRow), bfp8, bf16, 0, f);
    }
    add("decode-1-bfp8-n128", R, 128, decode(128), bfp8, bf16, 0);
    for (const std::uint32_t p : {64U, 128U, 256U}) {
        add(std::format("prefill-2048-bfp8-p{}", p), kChunk, prefill_entries, prefill, bfp8, bf16, p);
    }
    for (const std::uint32_t slots : {0U, 1U}) {
        add(std::format("prefill-2048-bfp8-stage{}", slots), kChunk, prefill_entries, prefill, bfp8, bf16, 0, 0, slots);
    }

    // Group-ID direct BFP8_b gather vs baseline (qsa_index_list + qsa_attention) at 8K and 256K,
    // M_live in {1, 4}, {contig, rand, rep}, {fp32q, bf16q}.
    enum class GroupDist : std::uint8_t { Contig, Rand, Rep };
    const auto make_group_picks = [](std::uint32_t seq, GroupDist dist, std::uint32_t m_live) {
        constexpr std::uint32_t kTop = 512;
        const std::uint32_t g_lim = (seq / 4) - 8;
        const std::uint32_t total_tiles = g_lim / 8;
        std::vector<std::uint32_t> picks(std::size_t{R} * kTop, qsa::kSkipRow);
        std::vector<std::uint32_t> tails(std::size_t{R} * 2, 0U);
        for (std::uint32_t r = 0; r < m_live; ++r) {
            std::mt19937 rng(100U + (r * 997U));
            std::vector<std::uint32_t> row;
            row.reserve(kTop);
            if (dist == GroupDist::Contig) {
                const std::uint32_t start = g_lim - kTop;
                for (std::uint32_t i = 0; i < kTop; ++i) {
                    row.push_back(start + i);
                }
            } else if (dist == GroupDist::Rand) {
                std::vector<std::uint32_t> pool(g_lim);
                std::iota(pool.begin(), pool.end(), 0U);
                for (std::uint32_t i = 0; i < kTop; ++i) {
                    std::uniform_int_distribution<std::uint32_t> d(i, g_lim - 1);
                    std::swap(pool[i], pool[d(rng)]);
                    row.push_back(pool[i]);
                }
            } else {
                std::vector<std::uint32_t> tiles;
                tiles.reserve(128);
                for (std::uint32_t ti = 0; ti < 4; ++ti) {
                    tiles.push_back(ti);
                }
                for (std::uint32_t ti = total_tiles - 16; ti < total_tiles; ++ti) {
                    tiles.push_back(ti);
                }
                std::vector<std::uint32_t> mid(total_tiles - 20);
                std::iota(mid.begin(), mid.end(), 4U);
                for (std::uint32_t i = 0; i < 108; ++i) {
                    std::uniform_int_distribution<std::uint32_t> d(i, static_cast<std::uint32_t>(mid.size() - 1));
                    std::swap(mid[i], mid[d(rng)]);
                    tiles.push_back(mid[i]);
                }
                std::array<std::uint32_t, 8> subs = {0, 1, 2, 3, 4, 5, 6, 7};
                for (const std::uint32_t ti : tiles) {
                    std::shuffle(subs.begin(), subs.end(), rng);
                    for (std::uint32_t k_sub = 0; k_sub < 4; ++k_sub) {
                        row.push_back((ti * 8U) + subs[k_sub]);
                    }
                }
            }
            std::copy(row.begin(), row.end(), picks.begin() + static_cast<std::ptrdiff_t>(std::size_t{r} * kTop));
            tails[(2 * r) + 0] = g_lim;
            tails[(2 * r) + 1] = 3U;
        }
        return std::pair{std::move(picks), std::move(tails)};
    };

    const auto add_groups = [&](std::uint32_t seq,
                                const char* seq_tag,
                                std::uint32_t m_live,
                                GroupDist dist,
                                const char* dist_tag,
                                DataType q_dt,
                                const char* q_tag,
                                bool baseline) {
        const std::string name =
            std::format("{}-{}-m{}-{}-{}", baseline ? "groups-base" : "groups", seq_tag, m_live, dist_tag, q_tag);
        const auto make = [=](ttnn::MeshDevice& d) {
            constexpr std::uint32_t kTop = 512;
            const auto [picks_h, tails_h] = make_group_picks(seq, dist, m_live);
            std::vector<float> kv_h(std::size_t{qsa::kKvHeads} * seq * qsa::kHeadDim);
            const auto kv_spec = mx_spec(bfp8, Layout::TILE, {1, qsa::kKvHeads, seq, qsa::kHeadDim});
            qsa::fill(61, kv_h, -1.0F, 1.0F, true);
            const Tensor k = Tensor::from_vector(kv_h, kv_spec, &d);
            qsa::fill(62, kv_h, -1.0F, 1.0F, true);
            const Tensor v = Tensor::from_vector(kv_h, kv_spec, &d);
            std::vector<float> q_h(std::size_t{qsa::kQHeads} * R * qsa::kHeadDim);
            qsa::fill(63, q_h, -1.0F, 1.0F, q_dt == DataType::BFLOAT16);
            const Tensor q =
                Tensor::from_vector(q_h, mx_spec(q_dt, Layout::TILE, {1, qsa::kQHeads, R, qsa::kHeadDim}), &d);
            const Tensor picks_t =
                Tensor::from_vector(picks_h, mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, R, kTop}), &d);
            const Tensor tails_t =
                Tensor::from_vector(tails_h, mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, R, 2}), &d);
            const Tensor list_t =
                ttnn::create_device_tensor(mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 1, R, kQsaListLen}), &d);
            const Tensor live_t = Tensor::from_vector(
                std::vector<std::uint32_t>{m_live},
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1U}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                &d);
            const Tensor out = Tensor::from_vector(
                std::vector<float>(std::size_t{R} * qsa::kOutWidth, 7.0F),
                mx_spec(q_dt, Layout::TILE, {1, 1, R, qsa::kOutWidth}),
                &d);
            if (baseline) {
                return Case{
                    .run =
                        [=] {
                            ttiom::ops::qsa_index_list(picks_t, tails_t, list_t);
                            ttiom::ops::qsa_attention(q, k, v, list_t, kQsaScale, out);
                        },
                };
            }
            const Tensor ref = Tensor::from_vector(
                std::vector<float>(std::size_t{R} * qsa::kOutWidth, 7.0F),
                mx_spec(q_dt, Layout::TILE, {1, 1, R, qsa::kOutWidth}),
                &d);
            const auto diff_cache = std::make_shared<std::optional<std::size_t>>();
            const auto compute_diff = [=]() -> std::size_t {
                if (diff_cache->has_value()) {
                    return **diff_cache;
                }
                ttiom::ops::qsa_index_list(picks_t, tails_t, list_t);
                ttiom::ops::qsa_attention(q, k, v, list_t, kQsaScale, ref);
                const std::vector<float> got_v = out.to_vector<float>();
                const std::vector<float> ref_v = ref.to_vector<float>();
                std::size_t diff = 0;
                for (std::uint32_t r = 0; r < m_live; ++r) {
                    const std::size_t base = std::size_t{r} * qsa::kOutWidth;
                    for (std::size_t c = 0; c < qsa::kOutWidth; ++c) {
                        diff += static_cast<std::size_t>(
                            std::bit_cast<std::uint32_t>(got_v[base + c]) !=
                            std::bit_cast<std::uint32_t>(ref_v[base + c]));
                    }
                }
                *diff_cache = diff;
                return diff;
            };
            return Case{
                .run = [=] { ttiom::ops::qsa_attention_groups(q, k, v, picks_t, tails_t, kQsaScale, out, live_t); },
                .check = [=] { return compute_diff() == 0 ? 0.0 : INFINITY; },
                .differing = compute_diff,
                .against = "list+attn",
                .bound = 0.0,
            };
        };
        const double bytes = static_cast<double>(m_live) * kQsaFullRow * qsa::kKvHeads * 2 * 272.0;
        t.push_back({"qsa_attention/" + name, 20, bytes, make, R});
    };

    for (const auto [seq, seq_tag] : {std::pair{8192U, "8k"}, std::pair{262144U, "256k"}}) {
        for (const std::uint32_t m_live : {1U, 4U}) {
            for (const auto [dist, dist_tag] :
                 {std::pair{GroupDist::Contig, "contig"},
                  std::pair{GroupDist::Rand, "rand"},
                  std::pair{GroupDist::Rep, "rep"}}) {
                for (const auto [q_dt, q_tag] : {std::pair{f32, "fp32q"}, std::pair{bf16, "bf16q"}}) {
                    add_groups(seq, seq_tag, m_live, dist, dist_tag, q_dt, q_tag, /*baseline=*/false);
                    add_groups(seq, seq_tag, m_live, dist, dist_tag, q_dt, q_tag, /*baseline=*/true);
                }
            }
        }
    }
}

// ---- gdn_step: ttiom::ops::gdn_step at Qwen's dims (H_k 16, H_v 32, N 32), qkv, conv_w and out bf16 (the caller's
// dtypes), g and β fp32, every tensor in DRAM. One fixed part table per bench: d1 one row of set 0; w16 16 rows; p32
// 32 rows; s32 32 Sessions of one row (set i at row i); mix sets 0-7 one row each, set 8 rows 8-23, set 9 rows 24-31.
// Random inputs (g by the decay class of the value head h % 3: 0, [−1e-3, 0), [−5, −1e-3)), every set's state and
// history random. check: rel L2 of the whole out against gdn_reference (fp64) from the same start (state and history
// rewritten first: the replays changed them), with DEVICE's bf16 out bound. GB/s: s32's state read + write.

void add_gdn_step(Table& t) {
    using ttiom::ops::GdnPart;
    constexpr int kHk = 16, kHv = 32, kSets = 32;
    constexpr std::uint32_t kC = (2 * kHk + kHv) * 128, kOutW = kHv * 128, kSetElems = kHv * 128 * 128;
    struct Host {
        std::vector<float> qkv, g, beta, conv_w, state, conv_state;
    };
    const auto bench = [](std::vector<GdnPart> parts) {
        return [=](ttnn::MeshDevice& d) {
            const auto host = std::make_shared<Host>();
            std::mt19937 gen(17);
            std::normal_distribution<float> nd(0.0F, 1.0F);
            std::uniform_real_distribution<float> uni(0.0F, 1.0F);
            const auto bf16 = [](float x) {
                return std::bit_cast<float>(std::bit_cast<std::uint32_t>(x) & 0xFFFF0000U);
            };
            for (std::uint32_t i = 0; i < R * kC; ++i) {
                host->qkv.push_back(bf16(nd(gen)));
            }
            for (std::uint32_t i = 0; i < R * kHv; ++i) {
                const float u = uni(gen);
                const int c = static_cast<int>(i % kHv) % 3;
                host->g.push_back(
                    c == 0 ? 0.0F : (c == 1 ? -1e-3F * (0.01F + 0.99F * u) : -1e-3F - (5.0F - 1e-3F) * u));
                host->beta.push_back(0.02F + 0.96F * uni(gen));
            }
            for (std::uint32_t i = 0; i < 4 * kC; ++i) {
                host->conv_w.push_back(bf16(0.5F * nd(gen)));
            }
            for (std::uint32_t i = 0; i < kSets * kSetElems; ++i) {
                host->state.push_back(0.1F * nd(gen));
            }
            for (std::uint32_t i = 0; i < 3 * kSets * kC; ++i) {
                host->conv_state.push_back(nd(gen));
            }
            const auto spec = [](DataType dt, Layout layout, const std::vector<std::uint32_t>& dims) {
                return tt::tt_metal::TensorSpec(
                    shape(dims), tt::tt_metal::TensorLayout(dt, tt::tt_metal::PageConfig(layout), MemoryConfig{}));
            };
            const auto put =
                [&](const std::vector<float>& v, DataType dt, Layout layout, std::vector<std::uint32_t> s) {
                    return Tensor::from_vector(v, spec(dt, layout, s), &d);
                };
            const Tensor qkv = put(host->qkv, DataType::BFLOAT16, Layout::TILE, {R, kC});
            const Tensor g = put(host->g, DataType::FLOAT32, Layout::TILE, {R, kHv});
            const Tensor beta = put(host->beta, DataType::FLOAT32, Layout::TILE, {R, kHv});
            const Tensor conv_w = put(host->conv_w, DataType::BFLOAT16, Layout::ROW_MAJOR, {4, kC});
            const auto table = ttiom::ops::gdn_step_table(parts, kSets);
            const Tensor pt = Tensor::from_vector(
                std::vector<std::uint32_t>(table.begin(), table.end()),
                spec(DataType::UINT32, Layout::ROW_MAJOR, {1, ttiom::ops::kGdnTableWords}),
                &d);
            const Tensor state = put(host->state, DataType::FLOAT32, Layout::TILE, {kSets, kHv, 128, 128});
            const Tensor conv_state = put(host->conv_state, DataType::FLOAT32, Layout::ROW_MAJOR, {3 * kSets, kC});
            const Tensor out = zeros(d, {R, kOutW}, DataType::BFLOAT16);
            const auto run = [=] { ttiom::ops::gdn_step(qkv, g, beta, conv_w, pt, state, conv_state, out, kHk); };
            const auto check = [=] {
                const auto refill = [](const std::vector<float>& v, Tensor to) {  // a handle on the same buffer
                    ttnn::copy_to_device(Tensor::from_vector(v, to.tensor_spec()), to, ttnn::QueueId(0));
                };
                refill(host->state, state);
                refill(host->conv_state, conv_state);
                run();
                const std::vector<float> got = out.to_vector<float>();
                const auto wide = [](const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); };
                std::vector<double> s = wide(host->state), cs = wide(host->conv_state), want(R * kOutW);
                ttiom::test::gdn_reference(
                    {kHk, kHv, kSets},
                    parts,
                    wide(host->qkv),
                    wide(host->g),
                    wide(host->beta),
                    wide(host->conv_w),
                    s,
                    cs,
                    want);
                double num = 0, den = 0;
                for (std::size_t i = 0; i < want.size(); ++i) {
                    num += (got[i] - want[i]) * (got[i] - want[i]);
                    den += want[i] * want[i];
                }
                return std::sqrt(num / den);
            };
            return Case{.run = run, .check = check, .against = "gdn_reference", .bound = 4e-3};
        };
    };
    std::vector<GdnPart> s32, mix, m4x8, v4x8;
    for (std::uint32_t i = 0; i < 32; ++i) {
        s32.push_back({i, i, 1, 1});
    }
    for (std::uint32_t i = 0; i < 8; ++i) {
        mix.push_back({i, i, 1, 1});
        m4x8.push_back({4 * i, 4 * i, 4, 4});
        v4x8.push_back({4 * i, 4 * i, 4, 0, 4 * i});
    }
    mix.push_back({8, 8, 16, 16});
    mix.push_back({9, 24, 8, 8});
    t.push_back({"gdn_step/d1", 20, 0, bench({{0, 0, 1, 1}})});
    t.push_back({"gdn_step/w4", 20, 0, bench({{0, 0, 4, 4}})});
    t.push_back({"gdn_step/v4", 20, 0, bench({{0, 0, 4, 0, 0}})});
    t.push_back({"gdn_step/w16", 20, 0, bench({{0, 0, 16, 16}})});
    t.push_back({"gdn_step/p32", 20, 0, bench({{0, 0, 32, 32}})});
    t.push_back({"gdn_step/s32", 20, 2.0 * kSets * kSetElems * 4, bench(s32)});
    t.push_back({"gdn_step/mix", 20, 0, bench(mix)});
    t.push_back({"gdn_step/m4x8", 20, 0, bench(m4x8)});
    t.push_back({"gdn_step/v4x8", 20, 0, bench(v4x8)});

    // Chain vs Folded (gates + recurrence + gated RMS norm + L1 sharded out_proj handoff):
    // chain: 4 gate ops + gdn_step(fp32 out) + sigmoid_gated_rms_norm(bf16) + ds::Linear::run(out_proj).
    // fold:  gdn_step(GdnGates, GdnNorm, L1 width-sharded out) + ds::Linear::run_sharded(out_proj).
    using ttiom::ops::detail::GdnNormLayout;
    const auto bench_fold = [](std::vector<GdnPart> parts, bool is_chain, GdnNormLayout layout) {
        return [=](ttnn::MeshDevice& d) {
            constexpr std::uint32_t kOutProjN = 2048;
            struct FoldHost {
                std::vector<float> qkv, a, b, neg_a, dt_bias, z, norm_w, conv_w, state, conv_state;
            };
            const auto host = std::make_shared<FoldHost>();
            std::mt19937 gen(19);
            std::normal_distribution<float> nd(0.0F, 1.0F);
            std::uniform_real_distribution<float> uni(0.0F, 1.0F);
            const auto bf16 = [](float x) {
                return std::bit_cast<float>(std::bit_cast<std::uint32_t>(x) & 0xFFFF0000U);
            };
            host->qkv.resize(R * kC);
            for (float& v : host->qkv) {
                v = bf16(nd(gen));
            }
            host->a.resize(R * kHv);
            host->b.resize(R * kHv);
            for (std::size_t i = 0; i < R * kHv; ++i) {
                host->a[i] = bf16(nd(gen));
                host->b[i] = bf16(nd(gen));
            }
            host->neg_a.resize(kHv);
            host->dt_bias.resize(kHv);
            for (std::size_t i = 0; i < kHv; ++i) {
                host->neg_a[i] = -std::exp(-2.0F + 2.0F * uni(gen));
                host->dt_bias[i] = -0.5F + uni(gen);
            }
            host->z.resize(R * kOutW);
            for (float& v : host->z) {
                v = bf16(nd(gen));
            }
            host->norm_w.resize(128);
            for (float& v : host->norm_w) {
                v = bf16(0.5F + uni(gen));
            }
            host->conv_w.resize(4 * kC);
            for (float& v : host->conv_w) {
                v = bf16(0.5F * nd(gen));
            }
            host->state.resize(std::size_t{kSets} * kSetElems);
            for (float& v : host->state) {
                v = 0.1F * nd(gen);
            }
            host->conv_state.resize(3 * std::size_t{kSets} * kC);
            for (float& v : host->conv_state) {
                v = nd(gen);
            }
            const auto spec = [](DataType dt, Layout lay, const std::vector<std::uint32_t>& dims) {
                return tt::tt_metal::TensorSpec(
                    shape(dims), tt::tt_metal::TensorLayout(dt, tt::tt_metal::PageConfig(lay), MemoryConfig{}));
            };
            const auto put = [&](const std::vector<float>& v, DataType dt, Layout lay, std::vector<std::uint32_t> s) {
                return Tensor::from_vector(v, spec(dt, lay, s), &d);
            };
            const Tensor qkv = put(host->qkv, DataType::BFLOAT16, Layout::TILE, {R, kC});
            const Tensor a_t = put(host->a, DataType::FLOAT32, Layout::TILE, {R, kHv});
            const Tensor b_t = put(host->b, DataType::FLOAT32, Layout::TILE, {R, kHv});
            const Tensor neg_a = put(host->neg_a, DataType::FLOAT32, Layout::TILE, {1, kHv});
            const Tensor dt_bias = put(host->dt_bias, DataType::FLOAT32, Layout::TILE, {1, kHv});
            const Tensor z_t = put(host->z, DataType::BFLOAT16, Layout::TILE, {R, kOutW});
            const Tensor z3 = ttnn::experimental::view(z_t, ttnn::Shape({1, R, kOutW}));
            const Tensor norm_w = Tensor::from_vector(
                host->norm_w,
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({128}),
                    tt::tt_metal::TensorLayout(
                        DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{})),
                &d);
            const Tensor conv_w = put(host->conv_w, DataType::BFLOAT16, Layout::ROW_MAJOR, {4, kC});
            const auto table = ttiom::ops::gdn_step_table(parts, kSets);
            const Tensor pt = Tensor::from_vector(
                std::vector<std::uint32_t>(table.begin(), table.end()),
                spec(DataType::UINT32, Layout::ROW_MAJOR, {1, ttiom::ops::kGdnTableWords}),
                &d);
            const Tensor state = put(host->state, DataType::FLOAT32, Layout::TILE, {kSets, kHv, 128, 128});
            const Tensor conv_state = put(host->conv_state, DataType::FLOAT32, Layout::ROW_MAJOR, {3 * kSets, kC});
            const Tensor g_t = zeros(d, {R, kHv}, DataType::FLOAT32);
            const Tensor beta_t = zeros(d, {R, kHv}, DataType::FLOAT32);
            const Tensor core_o = zeros(d, {R, kOutW}, DataType::FLOAT32);
            const Tensor core_o3 = ttnn::experimental::view(core_o, ttnn::Shape({kHv, R, 128}));
            const ttnn::ComputeKernelConfig norm_cfg{
                .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                .math_approx_mode = false,
                .fp32_dest_acc_en = true,
                .packer_l1_acc = false};

            namespace ds = ttiom::dense::ds;
            const ds::Plan plan =
                ds::plan(kOutW, kOutProjN, 1, 1, ds::device_facts(d), DataType::FLOAT32, DataType::BFLOAT16);
            const auto lin =
                std::make_shared<ds::Linear>(d, plan, R, tt::tt_metal::MathFidelity::HiFi4, DataType::FLOAT32);
            std::vector<float> w_host(std::size_t{kOutW} * kOutProjN);
            for (float& v : w_host) {
                v = bf16(0.05F * nd(gen));
            }
            const Tensor w_ds = Tensor::from_vector(
                w_host,
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({kOutW, kOutProjN}),
                    tt::tt_metal::TensorLayout(
                        DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::TILE), ds::weight_memory_config(plan, d))),
                &d);
            const Tensor out_l1 = Tensor::from_vector(
                std::vector<float>(std::size_t{R} * kOutW, 0.0F),
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1, 1, R, kOutW}),
                    tt::tt_metal::TensorLayout(
                        DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::TILE), lin->x_memory_config())),
                &d);
            const Tensor y_out = zeros(d, {R, kOutProjN}, DataType::FLOAT32);

            const auto run = [=] {
                if (is_chain) {
                    ttnn::add(a_t, dt_bias, std::nullopt, std::nullopt, g_t);
                    ttnn::softplus(g_t, 1.0F, 20.0F, std::nullopt, g_t);
                    ttnn::multiply(g_t, neg_a, std::nullopt, std::nullopt, g_t);
                    ttnn::sigmoid(
                        b_t,
                        static_cast<int>(ttnn::operations::unary::VecMode::RC),
                        ttnn::operations::unary::SigmoidMode::ACCURATE,
                        std::nullopt,
                        beta_t);
                    ttiom::ops::gdn_step(qkv, g_t, beta_t, conv_w, pt, state, conv_state, core_o, kHk);
                    const Tensor normed = ttnn::experimental::kda::sigmoid_gated_rms_norm(
                        core_o3, z3, norm_w, kHv, 1e-6F, std::nullopt, norm_cfg, DataType::BFLOAT16);
                    const Tensor flat = ttnn::experimental::view(normed, ttnn::Shape({1, 1, R, kOutW}));
                    lin->run(flat, w_ds, y_out);
                } else {
                    ttiom::ops::detail::gdn_step_with_layout(
                        qkv,
                        ttiom::ops::GdnGates{a_t, b_t, neg_a, dt_bias},
                        conv_w,
                        pt,
                        state,
                        conv_state,
                        out_l1,
                        kHk,
                        ttiom::ops::GdnNorm{z_t, norm_w, 1e-6F},
                        layout);
                    lin->run_sharded(out_l1, w_ds, y_out);
                }
            };
            return Case{.run = run, .check = nullptr, .against = "", .bound = 0};
        };
    };
    const std::vector<std::pair<const char*, std::vector<GdnPart>>> fold_cases{
        {"d1", {{0, 0, 1, 1}}},
        {"v4", {{0, 0, 4, 0, 0}}},
        {"p32", {{0, 0, 32, 32}}},
        {"s32", s32},
    };
    for (const auto& [name, parts] : fold_cases) {
        t.push_back({std::string("gdn_step/chain-") + name, 20, 0, bench_fold(parts, true, GdnNormLayout::Default)});
        t.push_back({std::string("gdn_step/fold-") + name, 20, 0, bench_fold(parts, false, GdnNormLayout::Default)});
        t.push_back(
            {std::string("gdn_step/fold-") + name + "-owner", 20, 0, bench_fold(parts, false, GdnNormLayout::Owner)});
        t.push_back(
            {std::string("gdn_step/fold-") + name + "-single", 20, 0, bench_fold(parts, false, GdnNormLayout::Single)});
        t.push_back(
            {std::string("gdn_step/fold-") + name + "-split",
             20,
             0,
             bench_fold(parts, false, GdnNormLayout::SplitCol)});
    }
}

// ---- bfp4_hot: stock ttnn ops on BFLOAT4_B tiles at Qwen4-35B-A3B Routed Expert shapes (gate/up K 2048 N 512,
// down K 512 N 2048; S = 64 and 256 slots; zero-copy at_address alias over [1, S, P, 144] UINT32 ROW_MAJOR, 576 B/tile)
// plus contract probes (scan/indexed/grouped bitwise equality, run-to-run, eager == replay, row independence,
// inactive/padding +0, zero DRAM allocation inside trace capture).

PageView bfp4_nd_view(const Tensor& base, const std::vector<std::uint32_t>& dims, Layout layout, DataType dtype) {
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape(ttsl::SmallVector<std::uint32_t>(dims.begin(), dims.end())),
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), base.memory_config()));
    const auto& buffer = base.device_storage().get_mesh_buffer();
    const std::uint64_t page = base.tensor_spec().compute_page_size_bytes();
    if (spec.compute_page_size_bytes() != page) {
        throw std::invalid_argument("bfp4_nd_view: page size mismatch");
    }
    if (spec.compute_packed_buffer_size_bytes() != base.tensor_spec().compute_packed_buffer_size_bytes()) {
        throw std::invalid_argument("bfp4_nd_view: buffer size mismatch");
    }
    const tt::tt_metal::distributed::ReplicatedBufferConfig global{.size = spec.compute_packed_buffer_size_bytes()};
    auto view = tt::tt_metal::distributed::MeshBuffer::create(
        global, buffer.device_local_config(), buffer.device(), buffer.address());
    return {Tensor(tt::tt_metal::MeshTensor::from_buffer(std::move(*view), spec)), base};
}

struct Bfp4Slots {
    Tensor raw;   // [1, S, P, 144] UINT32 ROW_MAJOR (576 B/page)
    Tensor view;  // [1, S, N, K] BFLOAT4_B TILE zero-copy alias
};

Bfp4Slots make_bfp4_slots(
    ttnn::MeshDevice& dev,
    std::uint32_t n,
    std::uint32_t k,
    std::uint32_t s,
    bool populate = false,
    std::uint32_t seed = 42) {
    const std::uint32_t pages = (n / 32) * (k / 32);
    Tensor raw = zeros(dev, {1, s, pages, 144}, DataType::UINT32, Layout::ROW_MAJOR);
    Tensor view = ttiom::dense::page_view(raw, shape({1, s, n, k}), 0, Layout::TILE, DataType::BFLOAT4_B);
    if (populate) {
        const std::size_t elems = std::size_t{s} * n * k;
        Tensor tmp = upload(dev, normal(elems, 0.05F, seed), {1, s, n, k}, DataType::BFLOAT4_B, Layout::TILE);
        ttnn::copy(tmp, view);
        finish(dev);
    }
    return {std::move(raw), std::move(view)};
}

mm::MatmulProgramConfig bfp4_prog_cfg(
    const ttnn::MeshDevice& dev,
    std::uint32_t m_tiles,
    std::uint32_t n_tiles,
    std::uint32_t per_core_n,
    std::uint32_t in0_block_w,
    std::uint32_t out_subblock_h = 1,
    std::uint32_t out_block_h = 1) {
    const std::uint32_t cores = n_tiles / per_core_n;
    const CoreCoord grid = dev.compute_with_storage_grid_size();
    std::uint32_t cy = std::min(static_cast<std::uint32_t>(grid.y), cores);
    while (cores % cy != 0 || cores / cy > grid.x) {
        --cy;
    }
    return mm::MatmulMultiCoreReuseMultiCast1DProgramConfig{
        .compute_with_storage_grid_size = CoreCoord(cores / cy, cy),
        .in0_block_w = in0_block_w,
        .out_subblock_h = out_subblock_h,
        .out_subblock_w = 1,
        .out_block_h = out_block_h,
        .out_block_w = per_core_n,
        .per_core_M = m_tiles,
        .per_core_N = per_core_n,
        .fuse_batch = false,
        .fused_activation = std::nullopt,
        .mcast_in0 = true,
        .hop_cores = {}};
}

ttnn::DeviceComputeKernelConfig bfp4_compute_cfg(const ttnn::MeshDevice& dev, bool l1_acc) {
    return ttnn::init_device_compute_kernel_config(
        dev.arch(),
        std::nullopt,
        MathFidelity::LoFi,
        /*default_approx_mode=*/false,
        /*default_fp32_acc=*/true,
        /*default_l1_acc=*/l1_acc);
}

void call_bfp4_sparse(
    const Tensor& a,
    const Tensor& b,
    const Tensor& sparsity,
    const mm::MatmulProgramConfig& cfg,
    bool a_sparse,
    DataType odt,
    const ttnn::DeviceComputeKernelConfig& compute,
    const Tensor& out,
    const std::optional<Tensor>& indices = std::nullopt) {
    (void)ttnn::sparse_matmul(
        a,
        b,
        sparsity,
        cfg,
        /*nnz=*/std::nullopt,
        a_sparse,
        /*is_input_b_sparse=*/true,
        /*memory_config=*/std::nullopt,
        odt,
        compute,
        /*core_grid=*/std::nullopt,
        /*output_tile=*/std::nullopt,
        out,
        /*global_cb=*/std::nullopt,
        /*sub_device_id=*/std::nullopt,
        indices,
        /*bias=*/std::nullopt,
        /*prefetcher_pipes=*/{},
        /*transpose_b=*/true);
}

std::vector<std::uint32_t> read_row_bits(
    const Tensor& t, std::uint32_t group, std::uint32_t row, std::uint32_t rows_per_group, std::uint32_t cols) {
    const std::vector<float> v = host_values(t);
    const std::size_t base = (std::size_t{group} * rows_per_group + row) * cols;
    std::vector<std::uint32_t> bits(cols);
    for (std::uint32_t c = 0; c < cols; ++c) {
        bits[c] = std::bit_cast<std::uint32_t>(v[base + c]);
    }
    return bits;
}

std::size_t count_bit_diffs(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b) {
    if (a.size() != b.size()) {
        return std::max(a.size(), b.size());
    }
    std::size_t diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        diff += static_cast<std::size_t>(a[i] != b[i]);
    }
    return diff;
}

std::size_t run_bfp4_sparse_probes(ttnn::MeshDevice& dev, bool l1_acc) {
    namespace trace = ttnn::operations::trace;
    constexpr std::uint32_t kS = 64;
    constexpr std::uint32_t kG = 8;
    const std::vector<std::uint32_t> active = {0, 8, 13, 21, 32, 40, 48, 56};
    const std::vector<std::uint32_t> active_alt = {1, 9, 14, 22, 33, 41, 49, 57};
    constexpr std::uint32_t kTestSlot = 13;
    constexpr std::uint32_t kTestGroup = 2;  // active[2] == 13
    constexpr std::uint32_t kTestRow = 5;
    const auto compute = bfp4_compute_cfg(dev, l1_acc);
    std::size_t total_failures = 0;

    struct ProbeShape {
        const char* name;
        std::uint32_t n, k;
        DataType odt;
        bool down;
    };
    const ProbeShape shapes[] = {
        {"gate", 512, 2048, DataType::BFLOAT16, false},
        {"down", 2048, 512, DataType::FLOAT32, true},
    };
    for (const ProbeShape& sh : shapes) {
        const Bfp4Slots slots = make_bfp4_slots(dev, sh.n, sh.k, kS, /*populate=*/true, 100 + sh.n);
        const Tensor mask = mx_mask_tensor(dev, active, kS);
        const std::vector<std::uint16_t> idx_vec(active.begin(), active.end());
        Tensor idx_t = Tensor::from_vector(idx_vec, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, kG}), &dev);
        const auto cfg32 = bfp4_prog_cfg(dev, 1, sh.n / 32, 1, 8);

        // Seeded x rows: for gate shared [1, 1, 32, K]; for down per-slot [1, S, 32, K] with group kTestGroup's row
        // matching slot kTestSlot's row.
        const std::vector<float> x_base = normal(std::size_t{R} * sh.k, sh.down ? 0.05F : 1.0F, 200 + sh.n);
        const Tensor x_shared = upload(dev, x_base, {1, 1, R, sh.k}, DataType::BFLOAT16);
        std::vector<float> x_s_vec(std::size_t{kS} * R * sh.k, 0.0F);
        for (std::uint32_t s = 0; s < kS; ++s) {
            std::copy(x_base.begin(), x_base.end(), x_s_vec.begin() + std::size_t{s} * R * sh.k);
        }
        const Tensor x_scan = sh.down ? upload(dev, x_s_vec, {1, kS, R, sh.k}, DataType::BFLOAT16) : x_shared;
        std::vector<float> x_g_vec(std::size_t{kG} * R * sh.k, 0.0F);
        for (std::uint32_t g = 0; g < kG; ++g) {
            std::copy(x_base.begin(), x_base.end(), x_g_vec.begin() + std::size_t{g} * R * sh.k);
        }
        const Tensor x_copied = upload(dev, x_g_vec, {1, kG, R, sh.k}, DataType::BFLOAT16);

        // Probe 5 + baseline scan: pre-fill out with non-zero sentinel (-1.25f) before mask scan.
        Tensor out_scan_4d =
            upload(dev, std::vector<float>(std::size_t{kS} * R * sh.n, -1.25F), {1, kS, R, sh.n}, sh.odt);
        const PageView out_scan = sh.down ? PageView{out_scan_4d, out_scan_4d}
                                          : bfp4_nd_view(out_scan_4d, {1, 1, 1, kS, R, sh.n}, Layout::TILE, sh.odt);
        call_bfp4_sparse(x_scan, slots.view, mask, cfg32, sh.down, sh.odt, compute, out_scan.view);
        finish(dev);
        const auto scan_bits = read_row_bits(out_scan_4d, kTestSlot, kTestRow, R, sh.n);

        // Probe 5 check: every inactive slot's every element must be exact +0.0 (bit pattern 0x00000000).
        std::size_t inactive_nonzero = 0;
        {
            const std::vector<float> all_vals = host_values(out_scan_4d);
            std::vector<bool> is_active(kS, false);
            for (const std::uint32_t s : active) {
                is_active[s] = true;
            }
            const std::size_t slot_elems = std::size_t{R} * sh.n;
            for (std::uint32_t s = 0; s < kS; ++s) {
                if (is_active[s]) {
                    continue;
                }
                for (std::size_t i = 0; i < slot_elems; ++i) {
                    if (std::bit_cast<std::uint32_t>(all_vals[std::size_t{s} * slot_elems + i]) != 0U) {
                        ++inactive_nonzero;
                    }
                }
            }
        }

        // Probe 1a: indexed copied-x G=8 vs scan.
        Tensor out_idx_copied = zeros(dev, {1, kG, R, sh.n}, sh.odt);
        call_bfp4_sparse(x_copied, slots.view, mask, cfg32, true, sh.odt, compute, out_idx_copied, idx_t);
        finish(dev);
        const std::size_t diff_idx_copied =
            count_bit_diffs(scan_bits, read_row_bits(out_idx_copied, kTestGroup, kTestRow, R, sh.n));

        // Probe 1b: indexed shared-x G=8 vs scan (gate only).
        std::size_t diff_idx_shared = 0;
        if (!sh.down) {
            Tensor out_idx_shared_4d = zeros(dev, {1, kG, R, sh.n}, sh.odt);
            const PageView out_idx_shared =
                bfp4_nd_view(out_idx_shared_4d, {1, 1, 1, kG, R, sh.n}, Layout::TILE, sh.odt);
            call_bfp4_sparse(x_shared, slots.view, mask, cfg32, false, sh.odt, compute, out_idx_shared.view, idx_t);
            finish(dev);
            diff_idx_shared =
                count_bit_diffs(scan_bits, read_row_bits(out_idx_shared_4d, kTestGroup, kTestRow, R, sh.n));
        }

        // Probe 1c: grouped prefill Mg = 32, 64, 128 (n = 4, slot kTestSlot at group 2) vs scan.
        std::size_t diff_mg32 = 0, diff_mg64 = 0, diff_mg128 = 0;
        for (const std::uint32_t mg : {32U, 64U, 128U}) {
            constexpr std::uint32_t kPrefillG = 4;
            const std::vector<std::uint16_t> pidx = {0, 8, static_cast<std::uint16_t>(kTestSlot), 21};
            const Tensor pidx_t =
                Tensor::from_vector(pidx, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, kPrefillG}), &dev);
            std::vector<float> px_vec = normal(std::size_t{kPrefillG} * mg * sh.k, sh.down ? 0.05F : 1.0F, 300 + mg);
            // Copy row kTestRow of x_base into row kTestRow of group 2.
            const std::size_t src_off = std::size_t{kTestRow} * sh.k;
            const std::size_t dst_off = (std::size_t{2} * mg + kTestRow) * sh.k;
            std::copy(x_base.begin() + src_off, x_base.begin() + src_off + sh.k, px_vec.begin() + dst_off);
            const Tensor px = upload(dev, px_vec, {1, kPrefillG, mg, sh.k}, DataType::BFLOAT16);
            Tensor pout = zeros(dev, {1, kPrefillG, mg, sh.n}, sh.odt);
            const auto pcfg = bfp4_prog_cfg(dev, mg / 32, sh.n / 32, 1, 8);
            call_bfp4_sparse(px, slots.view, mask, pcfg, true, sh.odt, compute, pout, pidx_t);
            finish(dev);
            const std::size_t d = count_bit_diffs(scan_bits, read_row_bits(pout, 2, kTestRow, mg, sh.n));
            if (mg == 32) {
                diff_mg32 = d;
            } else if (mg == 64) {
                diff_mg64 = d;
            } else {
                diff_mg128 = d;
            }
        }

        // Probe 2: run-to-run bitwise equality.
        Tensor out_run2 = zeros(dev, {1, kG, R, sh.n}, sh.odt);
        call_bfp4_sparse(x_copied, slots.view, mask, cfg32, true, sh.odt, compute, out_run2, idx_t);
        finish(dev);
        const std::size_t diff_r2r = sh.odt == DataType::BFLOAT16 ? bf16_differing(out_idx_copied, out_run2)
                                                                  : differing(out_idx_copied, out_run2);

        // Probe 3 + Probe 6: eager == trace replay (with updated indices) AND zero DRAM allocation inside capture.
        Tensor out_trace = zeros(dev, {1, kG, R, sh.n}, sh.odt);
        Tensor out_eager_alt = zeros(dev, {1, kG, R, sh.n}, sh.odt);
        // Warm up once before measuring DRAM delta inside capture.
        call_bfp4_sparse(x_copied, slots.view, mask, cfg32, true, sh.odt, compute, out_trace, idx_t);
        finish(dev);
        const auto& alloc = dev.allocator();
        const std::size_t dram_before = alloc->get_statistics(BufferType::DRAM).total_allocated_bytes;
        const auto tid = trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        call_bfp4_sparse(x_copied, slots.view, mask, cfg32, true, sh.odt, compute, out_trace, idx_t);
        const std::size_t dram_during = alloc->get_statistics(BufferType::DRAM).total_allocated_bytes;
        trace::end_trace_capture(&dev, tid, ttnn::QueueId(0));
        const std::size_t dram_after = alloc->get_statistics(BufferType::DRAM).total_allocated_bytes;
        const std::size_t dram_alloc_fail =
            static_cast<std::size_t>(dram_during != dram_before || dram_after != dram_before);
        // Update indices on device and replay trace.
        const std::vector<std::uint16_t> alt_u16(active_alt.begin(), active_alt.end());
        const Tensor alt_host = Tensor::from_vector(alt_u16, idx_t.tensor_spec());
        ttnn::copy_to_device(alt_host, idx_t, ttnn::QueueId(0));
        finish(dev);
        trace::execute_trace(&dev, tid, ttnn::QueueId(0), false);
        finish(dev);
        trace::release_trace(&dev, tid);
        call_bfp4_sparse(x_copied, slots.view, mask, cfg32, true, sh.odt, compute, out_eager_alt, idx_t);
        finish(dev);
        const std::size_t diff_replay = sh.odt == DataType::BFLOAT16 ? bf16_differing(out_trace, out_eager_alt)
                                                                     : differing(out_trace, out_eager_alt);

        // Restore original indices for Probe 4 (row independence).
        const Tensor orig_host = Tensor::from_vector(idx_vec, idx_t.tensor_spec());
        ttnn::copy_to_device(orig_host, idx_t, ttnn::QueueId(0));
        finish(dev);
        std::vector<float> x_pert = normal(std::size_t{kG} * R * sh.k, sh.down ? 0.05F : 1.0F, 999 + sh.n);
        const std::size_t row_off = (std::size_t{kTestGroup} * R + kTestRow) * sh.k;
        std::copy(x_g_vec.begin() + row_off, x_g_vec.begin() + row_off + sh.k, x_pert.begin() + row_off);
        const Tensor x_pert_t = upload(dev, x_pert, {1, kG, R, sh.k}, DataType::BFLOAT16);
        Tensor out_pert = zeros(dev, {1, kG, R, sh.n}, sh.odt);
        call_bfp4_sparse(x_pert_t, slots.view, mask, cfg32, true, sh.odt, compute, out_pert, idx_t);
        finish(dev);
        const std::size_t diff_row_indep =
            count_bit_diffs(scan_bits, read_row_bits(out_pert, kTestGroup, kTestRow, R, sh.n));

        std::printf(
            "  probe-sparse(l1_acc=%d, %s): cross[idx_copied=%zu idx_shared=%zu mg32=%zu mg64=%zu mg128=%zu] "
            "r2r=%zu replay=%zu row_indep=%zu inactive_nz=%zu dram_alloc=%zu\n",
            int(l1_acc),
            sh.name,
            diff_idx_copied,
            diff_idx_shared,
            diff_mg32,
            diff_mg64,
            diff_mg128,
            diff_r2r,
            diff_replay,
            diff_row_indep,
            inactive_nonzero,
            dram_alloc_fail);
        std::fflush(stdout);
        total_failures += diff_idx_copied + diff_idx_shared + diff_mg32 + diff_mg64 + diff_mg128 + diff_r2r +
                          diff_replay + diff_row_indep + inactive_nonzero + dram_alloc_fail;
    }
    return total_failures;
}

void add_bfp4_hot(Table& t) {
    struct QwenShape {
        const char* name;
        std::uint32_t n, k;
        DataType odt;
        bool down;
    };
    constexpr QwenShape kShapes[] = {
        {"gate", 512, 2048, DataType::BFLOAT16, false},
        {"down", 2048, 512, DataType::FLOAT32, true},
    };
    const auto bfp4_bytes = [](const QwenShape& sh, std::uint32_t n_active) {
        return double(n_active) * (double(sh.n) * sh.k / 1024.0) * 576.0;
    };

    for (const QwenShape& sh : kShapes) {
        // 1. sparse_matmul mask mode (scan): S = 64 (n = 8, 64) and S = 256 (n = 8, 64, 200).
        struct ScanCfg {
            std::uint32_t s, n;
        };
        for (const ScanCfg sc : {ScanCfg{64, 8}, {64, 64}, {256, 8}, {256, 64}, {256, 200}}) {
            const auto make = [=](ttnn::MeshDevice& d) {
                const Bfp4Slots w = make_bfp4_slots(d, sh.n, sh.k, sc.s);
                const Tensor mask = mx_mask_tensor(d, mx_spread(sc.n, sc.s), sc.s);
                const std::uint32_t xs = sh.down ? sc.s : 1;
                const Tensor x = zeros(d, {1, xs, R, sh.k}, DataType::BFLOAT16);
                const Tensor out4d = zeros(d, {1, sc.s, R, sh.n}, sh.odt);
                const PageView out = sh.down ? PageView{out4d, out4d}
                                             : bfp4_nd_view(out4d, {1, 1, 1, sc.s, R, sh.n}, Layout::TILE, sh.odt);
                const auto pcfg = bfp4_prog_cfg(d, 1, sh.n / 32, 1, 8);
                const auto ccfg = bfp4_compute_cfg(d, false);
                return Case{.run = [=] { call_bfp4_sparse(x, w.view, mask, pcfg, sh.down, sh.odt, ccfg, out.view); }};
            };
            t.push_back(
                {std::format("bfp4_hot/sparse-mask-{}-s{}-n{}", sh.name, sc.s, sc.n), 20, bfp4_bytes(sh, sc.n), make});
        }

        // 2. sparse_matmul indexed mode: decode compact G = 8 (S = 64 and 256; gate shared & copied, down per-group).
        for (const std::uint32_t s : {64U, 256U}) {
            constexpr std::uint32_t kG = 8;
            const auto add_idx = [&](const std::string& tag, bool shared, bool l1_acc, std::uint32_t bw = 8) {
                const auto make = [=](ttnn::MeshDevice& d) {
                    const Bfp4Slots w = make_bfp4_slots(d, sh.n, sh.k, s);
                    const std::vector<std::uint32_t> active = mx_spread(kG, s);
                    const Tensor mask = mx_mask_tensor(d, active, s);
                    const std::vector<std::uint16_t> idx_u16(active.begin(), active.end());
                    const Tensor idx =
                        Tensor::from_vector(idx_u16, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, kG}), &d);
                    const Tensor x = zeros(d, {1, shared ? 1U : kG, R, sh.k}, DataType::BFLOAT16);
                    const Tensor out4d = zeros(d, {1, kG, R, sh.n}, sh.odt);
                    const PageView out = shared ? bfp4_nd_view(out4d, {1, 1, 1, kG, R, sh.n}, Layout::TILE, sh.odt)
                                                : PageView{out4d, out4d};
                    const auto pcfg = bfp4_prog_cfg(d, 1, sh.n / 32, 1, bw);
                    const auto ccfg = bfp4_compute_cfg(d, l1_acc);
                    return Case{
                        .run = [=] { call_bfp4_sparse(x, w.view, mask, pcfg, !shared, sh.odt, ccfg, out.view, idx); }};
                };
                t.push_back(
                    {std::format("bfp4_hot/sparse-idx-{}-s{}-{}", sh.name, s, tag), 20, bfp4_bytes(sh, kG), make});
            };
            if (!sh.down) {
                add_idx("shared-g8", true, false);
                add_idx("copied-g8", false, false);
                if (s == 256) {
                    add_idx("shared-g8-l1acc", true, true);
                    add_idx("shared-g8-bw16", true, false, 16);
                }
            } else {
                add_idx("g8", false, false);
                if (s == 256) {
                    add_idx("g8-l1acc", false, true);
                    add_idx("g8-bw16", false, false, 16);
                }
            }
        }

        // 3. sparse_matmul indexed mode: prefill grouped (PREFILL-MOE-PASSES shapes, S = 256).
        struct PrefillShape {
            std::uint32_t n, mg;
        };
        for (const PrefillShape ps : {PrefillShape{32, 128}, {64, 64}, {128, 32}, {16, 128}, {32, 64}, {32, 32}}) {
            const auto add_pre = [&](const std::string& suffix,
                                     bool l1_acc,
                                     std::uint32_t bw = 8,
                                     std::uint32_t sub_h = 1,
                                     std::uint32_t blk_h = 1) {
                const auto make = [=](ttnn::MeshDevice& d) {
                    constexpr std::uint32_t kS = 256;
                    const Bfp4Slots w = make_bfp4_slots(d, sh.n, sh.k, kS);
                    const std::vector<std::uint32_t> active = mx_spread(ps.n, kS);
                    const Tensor mask = mx_mask_tensor(d, active, kS);
                    const std::vector<std::uint16_t> idx_u16(active.begin(), active.end());
                    const Tensor idx =
                        Tensor::from_vector(idx_u16, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, ps.n}), &d);
                    const Tensor x = zeros(d, {1, ps.n, ps.mg, sh.k}, DataType::BFLOAT16);
                    const Tensor out = zeros(d, {1, ps.n, ps.mg, sh.n}, sh.odt);
                    const auto pcfg = bfp4_prog_cfg(d, ps.mg / 32, sh.n / 32, 1, bw, sub_h, blk_h);
                    const auto ccfg = bfp4_compute_cfg(d, l1_acc);
                    return Case{.run = [=] { call_bfp4_sparse(x, w.view, mask, pcfg, true, sh.odt, ccfg, out, idx); }};
                };
                t.push_back(
                    {std::format("bfp4_hot/sparse-idx-{}-prefill-mg{}-g{}{}", sh.name, ps.mg, ps.n, suffix),
                     20,
                     bfp4_bytes(sh, ps.n),
                     make,
                     ps.n * ps.mg});
            };
            add_pre("", false);
            if (ps.n == 32 && ps.mg == 128) {
                add_pre("-l1acc", true);
                add_pre("-tuned", false, 16, 4, 4);
            }
        }

        // 4. Reference batched ttnn::linear (transpose_b = true, pre-gathered BFLOAT4_B weights, no gather copy timed).
        for (const auto& [tag, g, mg] : std::initializer_list<std::tuple<const char*, std::uint32_t, std::uint32_t>>{
                 {"g8", 8, R}, {"prefill-mg128-g32", 32, 128}}) {
            const auto make = [=](ttnn::MeshDevice& d) {
                const Tensor w = zeros(d, {1, g, sh.n, sh.k}, DataType::BFLOAT4_B);
                const Tensor x = zeros(d, {1, g, mg, sh.k}, DataType::BFLOAT16);
                const Tensor out = zeros(d, {1, g, mg, sh.n}, sh.odt);
                const auto ccfg = bfp4_compute_cfg(d, false);
                return Case{.run = [=] {
                    (void)ttnn::linear(
                        x,
                        w,
                        std::nullopt,
                        false,
                        true,
                        std::nullopt,
                        sh.odt,
                        std::nullopt,
                        std::nullopt,
                        ccfg,
                        std::nullopt,
                        std::nullopt,
                        out);
                }};
            };
            t.push_back({std::format("bfp4_hot/ref-linear-{}-{}", sh.name, tag), 20, bfp4_bytes(sh, g), make, g * mg});
        }
    }

    // 5. deepseek_prefill fused MoE ops (guarded by __has_include).
    t.push_back({"bfp4_hot/deepseek-prefill-check", 1, 0, [](ttnn::MeshDevice&) {
                     std::printf(
                         "  deepseek_prefill headers installed: moe_fused_swiglu=%d unified_routed_expert_moe=%d\n",
                         TTIOM_HAS_MOE_FUSED_SWIGLU,
                         TTIOM_HAS_UNIFIED_ROUTED_EXPERT_MOE);
                     std::fflush(stdout);
                     return Case{};
                 }});

    // 6. Contract probes (l1_acc = false and l1_acc = true).
    for (const bool l1_acc : {false, true}) {
        const auto make = [=](ttnn::MeshDevice& d) {
            const std::size_t fails = run_bfp4_sparse_probes(d, l1_acc);
            return Case{.differing = [=] { return fails; }, .against = "contract", .bound = 0.0};
        };
        t.push_back({std::format("bfp4_hot/probe-sparse-l1acc{}", int(l1_acc)), 1, 0, make});
    }
}

void add_hot_expert_ffn(Table& t) {
    constexpr std::uint32_t kDim = 2048U;
    constexpr std::uint32_t kInter = 512U;
    constexpr std::uint32_t kS = 64U;
    constexpr std::uint32_t kG = 8U;
    constexpr std::uint32_t kBfp4P = (kDim / 32U) * (kInter / 32U);           // 1024 pages = 589,824 B/matrix
    constexpr std::uint32_t kMxP = (kDim / 64U) * (kInter / 32U);             // 512 pages = 557,056 B/matrix
    constexpr double kBfp4Bytes = double(kG) * 3.0 * double(kBfp4P) * 576.0;  // 14,155,776 B (14.16 MB/layer)
    constexpr double kMxBytes = double(kG) * 3.0 * double(kMxP) * 1088.0;     // 13,369,344 B (13.37 MB/layer)

    struct Cfg {
        const char* tag;
        bool bfp4;
        bool fused;
        std::uint32_t m_live;
        bool l1;
        int reps;
    };
    constexpr Cfg kCfgs[] = {
        {"bfp4-fused-g8-m1-dram", true, true, 1U, false, 40},
        {"bfp4-fused-g8-m1-l1", true, true, 1U, true, 40},
        {"bfp4-unfused-g8-m1-dram", true, false, 1U, false, 20},
        {"mxfp4-fused-g8-m1-dram", false, true, 1U, false, 40},
        {"mxfp4-fused-g8-m1-l1", false, true, 1U, true, 40},
        {"bfp4-fused-g8-m4-dram", true, true, 4U, false, 40},
        {"bfp4-fused-g8-m4-l1", true, true, 4U, true, 40},
        {"bfp4-unfused-g8-m4-dram", true, false, 4U, false, 20},
        {"mxfp4-fused-g8-m4-dram", false, true, 4U, false, 40},
    };

    for (const Cfg& c : kCfgs) {
        const auto make = [=](ttnn::MeshDevice& d) {
            ttiom::moe::MoeShape shape{};
            shape.backbone_layers = 1;
            shape.experts = static_cast<int>(kS);
            shape.k = static_cast<int>(kG);
            shape.dim = static_cast<int>(kDim);
            shape.inter = static_cast<int>(kInter);
            shape.swiglu_limit = 0.0F;

            const ttiom::moe::HotKernel hot =
                c.bfp4 ? static_cast<ttiom::moe::HotKernel>(&ttiom::ops::bfp4_slot_matmul) : &ttiom::ops::mxfp4_matmul;
            auto ffn = std::make_shared<ttiom::HotExpertFfn>(d, shape, hot, static_cast<int>(R), c.fused);
            const std::array<std::uint16_t, 1> layer_slots{static_cast<std::uint16_t>(kS)};
            ffn->allocate_scan(layer_slots, /*prefill_sets=*/1, /*max_compact_buckets=*/1);

            auto slots = std::make_shared<ttiom::SlotTensors>();
            slots->count = static_cast<int>(kS);
            if (c.bfp4) {
                const auto spec = mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, kS, kBfp4P, 144U});
                slots->gate = ttnn::create_device_tensor(spec, &d);
                slots->up = ttnn::create_device_tensor(spec, &d);
                slots->down = ttnn::create_device_tensor(spec, &d);
            } else {
                std::vector<std::uint32_t> words(
                    std::size_t{kS} * kMxP * ttiom::ops::kExpertGateUpPageWords, 0x7F7F7F7FU);
                const auto spec =
                    mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, kS, kMxP, ttiom::ops::kExpertGateUpPageWords});
                slots->gate = Tensor::from_vector(words, spec, &d);
                slots->up = Tensor::from_vector(words, spec, &d);
                slots->down = Tensor::from_vector(words, spec, &d);
            }

            const std::vector<std::uint32_t> picked = mx_spread(kG, kS);
            std::vector<ttiom::HotPick> picks;
            picks.reserve(kG);
            for (std::uint32_t i = 0U; i < kG; ++i) {
                const auto s = static_cast<std::int16_t>(picked[i]);
                picks.push_back(ttiom::HotPick{
                    .row = static_cast<std::int32_t>(i % c.m_live), .expert = s, .slot = s, .weight = 0.125F});
            }
            (void)ffn->write_picks(0, static_cast<int>(R), picks, 0);

            const Tensor x_dram = zeros(d, {1U, 1U, R, kDim}, DataType::BFLOAT16);
            const Tensor x = c.l1 ? ttnn::to_memory_config(
                                        x_dram,
                                        ttiom::ops::gr_up_mix_output_l1_memory_config(
                                            ttiom::ops::dense_stream_device_info(d), DataType::BFLOAT16))
                                  : x_dram;
            const MemoryConfig out_mc = c.l1 ? ttiom::ops::gr_up_mix_output_l1_memory_config(
                                                   ttiom::ops::dense_stream_device_info(d), DataType::FLOAT32)
                                             : MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
            auto out = std::make_shared<Tensor>(ttnn::create_device_tensor(
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1U, 1U, R, kDim}),
                    tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), out_mc)),
                &d));
            auto live = std::make_shared<Tensor>(Tensor::from_vector(
                std::vector<std::uint32_t>{c.m_live},
                mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, 1U}),
                &d));

            return Case{.run = [=] { ffn->enqueue(0, *slots, x, *out, 0, /*variant=*/1, live.get()); }};
        };
        t.push_back({std::format("hot_expert_ffn/{}", c.tag), c.reps, c.bfp4 ? kBfp4Bytes : kMxBytes, make});
    }
}

void add_bfp4_expert_gate_up(Table& t) {
    constexpr std::uint32_t kK = 2048U;
    constexpr std::uint32_t kN = 512U;
    constexpr std::uint32_t kS = 64U;
    constexpr std::uint32_t kP = (kK / 32U) * (kN / 32U);
    constexpr double kPerGroupBytes = 2.0 * double(kP) * 576.0;  // gate + up (1,179,648 B; 9.44 MB at G = 8)

    struct BenchCfg {
        std::uint32_t g;
        std::uint32_t m_live;
        bool l1_x;
        bool l1_h;
    };
    const BenchCfg cfgs[] = {
        {8U, 1U, false, false},
        {8U, 1U, true, false},
        {8U, 1U, true, true},
        {8U, 4U, false, false},
        {8U, 4U, true, false},
        {8U, 4U, true, true},
        {32U, 1U, false, false},
        {32U, 1U, true, false},
        {32U, 4U, false, false},
        {32U, 4U, true, false},
        {32U, 4U, true, true},
    };
    for (const BenchCfg& bc : cfgs) {
        const auto make = [=](ttnn::MeshDevice& d) {
            const Tensor w_gate = zeros(d, {1U, kS, kP, 144U}, DataType::UINT32, Layout::ROW_MAJOR);
            const Tensor w_up = zeros(d, {1U, kS, kP, 144U}, DataType::UINT32, Layout::ROW_MAJOR);
            const std::vector<std::uint32_t> active = mx_spread(bc.g, kS);
            const std::vector<std::uint16_t> idx_u16(active.begin(), active.end());
            const Tensor idx =
                Tensor::from_vector(idx_u16, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1U, 1U, 1U, bc.g}), &d);
            const Tensor wgt = zeros(d, {1U, bc.g, R, 1U}, DataType::FLOAT32);
            const Tensor x_dram = zeros(d, {1U, 1U, R, kK}, DataType::BFLOAT16);
            const Tensor x = bc.l1_x ? ttnn::to_memory_config(
                                           x_dram,
                                           ttiom::ops::gr_up_mix_output_l1_memory_config(
                                               ttiom::ops::dense_stream_device_info(d), DataType::BFLOAT16))
                                     : x_dram;
            const Tensor h_dram = zeros(d, {1U, bc.g, R, kN}, DataType::BFLOAT16);
            const Tensor h_out = bc.l1_h
                                     ? ttnn::to_memory_config(
                                           h_dram,
                                           MemoryConfig(
                                               TensorMemoryLayout::BLOCK_SHARDED,
                                               BufferType::L1,
                                               tt::tt_metal::ShardSpec(
                                                   tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {7, 7})),
                                                   {(bc.g / 8U) * 32U, 64U},
                                                   tt::tt_metal::ShardOrientation::ROW_MAJOR)))
                                     : h_dram;
            const Tensor live = Tensor::from_vector(
                std::vector<std::uint32_t>{bc.m_live},
                mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, 1U}),
                &d);
            const ttiom::ops::Bfp4ExpertGateUpConfig cfg{
                .swiglu_limit = 0.0f,
                .fidelity = MathFidelity::LoFi,
                .m_live = bc.m_live,
            };
            return Case{.run = [=] { ttiom::ops::bfp4_expert_gate_up(x, w_gate, w_up, idx, wgt, h_out, cfg, live); }};
        };
        t.push_back(
            {std::format(
                 "bfp4_expert_gate_up/g{}-m{}-{}{}", bc.g, bc.m_live, bc.l1_x ? "l1" : "dram", bc.l1_h ? "-l1h" : ""),
             20,
             double(bc.g) * kPerGroupBytes,
             make,
             bc.g * R});
    }

    // Paired unfused baseline: 2x bfp4_slot_matmul (when available; else 2x indexed BFLOAT4_B sparse_matmul) +
    // FP32 SwiGLU * group_weights -> BF16 h.
    for (const std::uint32_t g : {8U, 32U}) {
        const auto make = [=](ttnn::MeshDevice& d) {
            const std::vector<std::uint32_t> active = mx_spread(g, kS);
            const std::vector<std::uint16_t> idx_u16(active.begin(), active.end());
            const Tensor idx =
                Tensor::from_vector(idx_u16, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1U, 1U, 1U, g}), &d);
            const Tensor x = zeros(d, {1U, 1U, R, kK}, DataType::BFLOAT16);
            const Tensor wgt = zeros(d, {1U, g, R, 1U}, DataType::FLOAT32);
            const Tensor gate32 = zeros(d, {1U, g, R, kN}, DataType::FLOAT32);
            const Tensor up32 = zeros(d, {1U, g, R, kN}, DataType::FLOAT32);
            const Tensor h_out = zeros(d, {1U, g, R, kN}, DataType::BFLOAT16);
#if TTIOM_OPBENCH_HAS_BFP4_SLOT_MATMUL
            const Tensor w_gate = zeros(d, {1U, kS, kP, 144U}, DataType::UINT32, Layout::ROW_MAJOR);
            const Tensor w_up = zeros(d, {1U, kS, kP, 144U}, DataType::UINT32, Layout::ROW_MAJOR);
            return Case{.run = [=] {
                using ttnn::operations::unary::EltwiseUnaryWithParam;
                using ttnn::operations::unary::UnaryOpType;
                ttiom::ops::bfp4_slot_matmul(ttiom::ops::SlotMode::grouped, x, w_gate, idx, gate32, MathFidelity::LoFi);
                ttiom::ops::bfp4_slot_matmul(ttiom::ops::SlotMode::grouped, x, w_up, idx, up32, MathFidelity::LoFi);
                const EltwiseUnaryWithParam gate_acts[] = {{UnaryOpType::SILU}};
                ttnn::multiply(gate32, up32, DataType::FLOAT32, std::nullopt, gate32, {}, gate_acts, {});
                ttnn::multiply(gate32, wgt, DataType::FLOAT32, std::nullopt, gate32);
                ttnn::typecast(gate32, DataType::BFLOAT16, std::nullopt, h_out);
            }};
#else
            const Bfp4Slots w_gate = make_bfp4_slots(d, kN, kK, kS);
            const Bfp4Slots w_up = make_bfp4_slots(d, kN, kK, kS);
            const Tensor mask = mx_mask_tensor(d, active, kS);
            const PageView gate_nd = bfp4_nd_view(gate32, {1U, 1U, 1U, g, R, kN}, Layout::TILE, DataType::FLOAT32);
            const PageView up_nd = bfp4_nd_view(up32, {1U, 1U, 1U, g, R, kN}, Layout::TILE, DataType::FLOAT32);
            const auto pcfg = bfp4_prog_cfg(d, 1U, kN / 32U, 1U, 8U);
            const auto ccfg = bfp4_compute_cfg(d, false);
            return Case{.run = [=] {
                using ttnn::operations::unary::EltwiseUnaryWithParam;
                using ttnn::operations::unary::UnaryOpType;
                call_bfp4_sparse(x, w_gate.view, mask, pcfg, false, DataType::FLOAT32, ccfg, gate_nd.view, idx);
                call_bfp4_sparse(x, w_up.view, mask, pcfg, false, DataType::FLOAT32, ccfg, up_nd.view, idx);
                const EltwiseUnaryWithParam gate_acts[] = {{UnaryOpType::SILU}};
                ttnn::multiply(gate32, up32, DataType::FLOAT32, std::nullopt, gate32, {}, gate_acts, {});
                ttnn::multiply(gate32, wgt, DataType::FLOAT32, std::nullopt, gate32);
                ttnn::typecast(gate32, DataType::BFLOAT16, std::nullopt, h_out);
            }};
#endif
        };
        t.push_back({std::format("bfp4_expert_gate_up/unfused-g{}", g), 20, double(g) * kPerGroupBytes, make, g * R});
    }
}

void add_expert_gate_up(Table& t) {
    constexpr std::uint32_t kK = 2048U;
    constexpr std::uint32_t kN = 512U;
    constexpr std::uint32_t kS = 256U;
    constexpr std::uint32_t kP = (kK / 64U) * (kN / 32U);
    constexpr double kPerGroupBytes = 2.0 * double(kP) * 1088.0;  // gate + up (1,114,112 B; 8.91 MB at G = 8)

    auto make_valid_coded = [](ttnn::MeshDevice& d) {
        // 0x7F7F7F7F: valid non-(-0) E2M1 nibbles (0x7/+6, 0xF/-6) and valid E8M0 exponents (e = 127 -> 0.5).
        std::vector<std::uint32_t> words(std::size_t{kS} * kP * ttiom::ops::kExpertGateUpPageWords, 0x7F7F7F7FU);
        return Tensor::from_vector(
            words, mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, kS, kP, ttiom::ops::kExpertGateUpPageWords}), &d);
    };
    auto make_idx_ring = [](ttnn::MeshDevice& d, std::uint32_t g) {
        const std::uint32_t n_rot = kS / g;
        std::vector<Tensor> ring;
        ring.reserve(n_rot);
        for (std::uint32_t r = 0U; r < n_rot; ++r) {
            std::vector<std::uint16_t> idx_u16(g);
            for (std::uint32_t i = 0U; i < g; ++i) {
                idx_u16[i] = static_cast<std::uint16_t>((r * g) + i);
            }
            ring.push_back(
                Tensor::from_vector(idx_u16, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1U, 1U, 1U, g}), &d));
        }
        return ring;
    };

    struct BenchCfg {
        std::uint32_t g;
        std::uint32_t m_live;
        bool l1_x;
    };
    const BenchCfg cfgs[] = {
        {8U, 1U, false},
        {8U, 1U, true},
        {8U, 4U, false},
        {8U, 4U, true},
        {32U, 1U, false},
        {32U, 1U, true},
        {32U, 4U, false},
        {32U, 4U, true},
    };
    for (const BenchCfg& bc : cfgs) {
        const auto make = [=](ttnn::MeshDevice& d) {
            const Tensor w_gate = make_valid_coded(d);
            const Tensor w_up = make_valid_coded(d);
            const std::vector<Tensor> idx_ring = make_idx_ring(d, bc.g);
            const Tensor wgt = zeros(d, {1U, bc.g, R, 1U}, DataType::FLOAT32);
            const Tensor x_dram = zeros(d, {1U, 1U, R, kK}, DataType::BFLOAT16);
            const Tensor x = bc.l1_x ? ttnn::to_memory_config(
                                           x_dram,
                                           ttiom::ops::gr_up_mix_output_l1_memory_config(
                                               ttiom::ops::dense_stream_device_info(d), DataType::BFLOAT16))
                                     : x_dram;
            const Tensor out_h = zeros(d, {1U, bc.g, R, kN}, DataType::BFLOAT16);
            const Tensor live = Tensor::from_vector(
                std::vector<std::uint32_t>{bc.m_live},
                mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U, 1U, 1U, 1U}),
                &d);
            const ttiom::ops::ExpertGateUpConfig cfg{.swiglu_limit = 0.0f, .m_live = bc.m_live};
            const auto cursor = std::make_shared<std::size_t>(0);
            return Case{.run = [=] {
                const Tensor& idx = idx_ring[(*cursor)++ % idx_ring.size()];
                ttiom::ops::expert_gate_up(x, w_gate, w_up, idx, wgt, out_h, cfg, live);
            }};
        };
        t.push_back(
            {std::format("expert_gate_up/g{}-m{}-{}", bc.g, bc.m_live, bc.l1_x ? "l1" : "dram"),
             20,
             double(bc.g) * kPerGroupBytes,
             make,
             bc.g * R});
    }

    // Paired unfused baseline: 2x mxfp4_matmul (grouped, FP32 out) + FP32 SwiGLU * group_weights -> BF16 out_h.
    for (const std::uint32_t g : {8U, 32U}) {
        const auto make = [=](ttnn::MeshDevice& d) {
            const Tensor w_gate = make_valid_coded(d);
            const Tensor w_up = make_valid_coded(d);
            const std::vector<Tensor> idx_ring = make_idx_ring(d, g);
            const Tensor x = zeros(d, {1U, 1U, R, kK}, DataType::BFLOAT16);
            const Tensor wgt = zeros(d, {1U, g, R, 1U}, DataType::FLOAT32);
            const Tensor gate32 = zeros(d, {1U, g, R, kN}, DataType::FLOAT32);
            const Tensor up32 = zeros(d, {1U, g, R, kN}, DataType::FLOAT32);
            const Tensor out_h = zeros(d, {1U, g, R, kN}, DataType::BFLOAT16);
            const auto cursor = std::make_shared<std::size_t>(0);
            return Case{.run = [=] {
                using ttnn::operations::unary::EltwiseUnaryWithParam;
                using ttnn::operations::unary::UnaryOpType;
                const Tensor& idx = idx_ring[(*cursor)++ % idx_ring.size()];
                ttiom::ops::mxfp4_matmul(ttiom::ops::Mxfp4Mode::grouped, x, w_gate, idx, gate32);
                ttiom::ops::mxfp4_matmul(ttiom::ops::Mxfp4Mode::grouped, x, w_up, idx, up32);
                const EltwiseUnaryWithParam gate_acts[] = {{UnaryOpType::SILU}};
                ttnn::multiply(gate32, up32, DataType::FLOAT32, std::nullopt, gate32, {}, gate_acts, {});
                ttnn::multiply(gate32, wgt, DataType::FLOAT32, std::nullopt, gate32);
                ttnn::typecast(gate32, DataType::BFLOAT16, std::nullopt, out_h);
            }};
        };
        t.push_back({std::format("expert_gate_up/unfused-g{}", g), 20, double(g) * kPerGroupBytes, make, g * R});
    }
}

void add_mixer_exact(Table& t) {
    using namespace ttiom::ops;
    for (auto s : qwen_dense_sites()) {
        const std::string name(s.name);
        if (name != "gdn_qkv" && name != "gdn_z" && name != "gdn_out" && name != "qsa_o") {
            continue;
        }
        const bool direct = name == "gdn_qkv";
        const double bytes = 2.0 * s.K * s.N;
        for (const auto rows : {32U, 2048U}) {
            const bool decode = rows == 32;
            for (const auto cpb : {0U, 2U, 4U, 8U}) {
                for (const auto burst : {8U, 16U, 32U, 64U}) {
                    for (const bool trid : {false, true}) {
                        for (const bool spread : {false, true}) {
                            if (spread && (!decode || s.K != 4096 || cpb != 8 || trid)) {
                                continue;
                            }
                            if ((!decode || !cpb) && (burst != 32 || trid)) {
                                continue;
                            }
                            if (trid && s.K / 32 < 4 * burst) {
                                continue;
                            }
                            if (!decode && cpb && cpb != 4) {
                                continue;
                            }
                            const auto label = "mixer_exact/" + name + (decode ? "-decode-" : "-prefill-") +
                                               (cpb ? "stream" + std::to_string(cpb) + "-b" + std::to_string(burst) +
                                                          (trid ? "-trid" : "") + (spread ? "-spread" : "")
                                                    : "today");
                            t.push_back(Bench{
                                .name = label,
                                .reps = decode ? 20 : 2,
                                .bytes = bytes,
                                .make = [=](ttnn::MeshDevice& dev) -> Case {
                                    constexpr auto bf = DataType::BFLOAT16;
                                    constexpr auto fid = MathFidelity::HiFi4;
                                    const auto copies = capped_copies(dev, s.occurrences, bytes);
                                    const bool norm = decode && name == "gdn_out";
                                    bool direct_norm = false;
                                    std::shared_ptr<ds::Linear> lin;
                                    DenseStreamConfig cfg;
                                    MemoryConfig mc;
                                    std::vector<std::uint32_t> dims{s.K, s.N};
                                    if (!direct) {
                                        const auto p = ds::plan(s.K, s.N, 2, 1, ds::device_facts(dev), s.out, bf, s.x);
                                        lin = std::make_shared<ds::Linear>(dev, p, rows, fid, s.out);
                                        mc = ds::weight_memory_config(p, dev);
                                        if (decode) {
                                            cfg.schedule = DenseStreamSchedule::TwoReaders;
                                            cfg.accum_k_block = p.in0_block_w;
                                        }
                                    } else if (decode) {
                                        cfg.schedule = DenseStreamSchedule::Ascending;
                                        cfg.accum_k_block = 2;
                                    }
                                    if (cpb) {
                                        cfg.cores_per_bank = cpb;
                                        cfg.blk_k = burst;
                                        cfg.use_trid_ring = trid;
                                        if (spread) {
                                            cfg.placement = DenseStreamPlacement::Spread10;
                                            cfg.ring_depth = burst == 64 ? 3 : burst == 32 ? 4 : 8;
                                        }
                                        const auto plan = plan_dense_stream(
                                            s.K, s.N, dense_stream_device_info(dev), cfg, s.x, bf, s.out, rows);
                                        dims = {plan.nt_per_bank * 32U, plan.banks * s.K};
                                        direct_norm = norm && plan.stream_x;
                                        mc = weight_memory_config(plan, dev);
                                    }
                                    const auto x0 = rnd(dev, {rows, s.K}, s.x);
                                    const auto x = norm ? ttnn::to_memory_config(x0, lin->x_memory_config()) : x0;
                                    const auto out = zeros(dev, {rows, s.N}, s.out);
                                    std::vector<Tensor> weights;
                                    for (unsigned i = 0; i < copies; ++i) {
                                        weights.push_back(zeros(dev, dims, bf, Layout::TILE, mc));
                                    }
                                    const auto cursor = std::make_shared<std::size_t>(0);
                                    return {.run = [=] {
                                        const auto& w = weights[(*cursor)++ % weights.size()];
                                        if (cpb) {
                                            dense_stream(
                                                norm && !direct_norm ? ttnn::to_memory_config(x, MemoryConfig{}) : x,
                                                w,
                                                out,
                                                cfg);
                                        } else if (direct) {
                                            linear(x, w, fid, s.out, out);
                                        } else if (norm) {
                                            lin->run_sharded(x, w, out);
                                        } else {
                                            lin->run(x, w, out);
                                        }
                                    }};
                                },
                                .rows = rows});
                        }
                    }
                }
            }
        }
    }
}

void add_dense_stream(Table& t) {
    using ttiom::ops::dense_stream;
    using ttiom::ops::dense_stream_device_info;
    using ttiom::ops::DenseStreamConfig;
    using ttiom::ops::DenseStreamLayout;
    using ttiom::ops::DenseStreamPlacement;
    using ttiom::ops::DenseStreamPlan;
    using ttiom::ops::input_l1_memory_config;
    using ttiom::ops::output_l1_memory_config;
    using ttiom::ops::plan_dense_stream;
    using ttiom::ops::weight_memory_config;
    using ttiom::ops::WeightFormat;

    constexpr auto bf16 = DataType::BFLOAT16;
    constexpr auto bfp8 = DataType::BFLOAT8_B;
    constexpr auto nm = DenseStreamLayout::BankLocalNMajor;
    constexpr auto rot = DenseStreamLayout::RotatingBank;
    constexpr auto d16 = DenseStreamPlacement::Direct16c;
    constexpr auto sp10 = DenseStreamPlacement::Spread10;
    constexpr auto h4 = MathFidelity::HiFi4;
    constexpr auto h2 = MathFidelity::HiFi2;
    constexpr auto lf = MathFidelity::LoFi;

    // Single site table shared with the qwen_* baselines (QwenDenseSite above).
    using Site = QwenDenseSite;
    const auto& sites = qwen_dense_sites();
    const auto site_of = [&](std::string_view name) -> Site {
        for (const Site& s : sites) {
            if (std::string_view(s.name) == name) {
                return s;
            }
        }
        throw std::logic_error("dense_stream: unknown site " + std::string(name));
    };

    auto make_cfg = [&](DataType w_dt, MathFidelity fid, std::uint32_t accum) {
        DenseStreamConfig c;
        c.layout = nm;
        c.placement = d16;
        c.fidelity = fid;
        c.m_live = 1;
        c.cores_per_bank = 2;
        c.blk_k = 0;
        c.ring_depth = 0;
        c.use_trid_ring = false;
        c.split_k = 1;
        c.accum_k_block = accum;
        c.reader_noc = 0;
        c.writer_noc = 1;
        c.weight_format = w_dt == bfp8 ? WeightFormat::Bfp8B : WeightFormat::Bf16;
        return c;
    };
    const auto fid_name = [](MathFidelity f) {
        return f == MathFidelity::HiFi4 ? "hifi4" : (f == MathFidelity::HiFi2 ? "hifi2" : "lofi");
    };
    const auto tolerance = [](DataType w_dt, MathFidelity fid) {
        if (w_dt == bfp8) {
            return fid == MathFidelity::LoFi ? 3e-2 : (fid == MathFidelity::HiFi2 ? 6e-3 : 5e-3);
        }
        return 1e-3;
    };

    // Copy one 32x32 logical tile block.
    const auto copy_tile = [](const std::vector<float>& w,
                              std::vector<float>& out,
                              std::uint32_t src_k,
                              std::uint32_t src_n,
                              std::uint32_t dst_tr,
                              std::uint32_t dst_tc,
                              std::uint32_t N,
                              std::uint32_t dst_cols) {
        for (std::uint32_t r = 0; r < 32; ++r) {
            const float* src = w.data() + (std::size_t{src_k * 32 + r}) * N + src_n * 32;
            float* dst = out.data() + (std::size_t{dst_tr * 32 + r}) * dst_cols + dst_tc * 32;
            std::copy_n(src, 32, dst);
        }
    };

    // Logical [K, N] values into BankLocalNMajor's logical tensor [nt_per_bank * 32, banks * K].
    const auto pack_bank_local_values =
        [copy_tile](const std::vector<float>& w, std::uint32_t K, std::uint32_t N, std::uint32_t banks) {
            const std::uint32_t kt = K / 32, nt = N / 32;
            const std::uint32_t nt_per_bank = (nt + banks - 1) / banks;
            const std::uint32_t rows = nt_per_bank * 32, cols = banks * K;
            std::vector<float> out(std::size_t{rows} * cols, 0.0f);
            const std::uint32_t base = nt / banks, rem = nt % banks;
            for (std::uint32_t b = 0; b < banks; ++b) {
                const std::uint32_t count = base + (b < rem ? 1U : 0U);
                const std::uint32_t offset = b * base + std::min(b, rem);
                for (std::uint32_t nl = 0; nl < count; ++nl) {
                    const std::uint32_t n_tile = offset + nl;
                    for (std::uint32_t k_tile = 0; k_tile < kt; ++k_tile) {
                        copy_tile(w, out, k_tile, n_tile, nl, b * kt + k_tile, N, cols);
                    }
                }
            }
            return out;
        };

    // Logical [K, N] values into RotatingBank's logical tensor [K, N] (worker-major rotating-bank K-groups).
    const auto pack_rotating_values = [copy_tile](
                                          const std::vector<float>& w,
                                          std::uint32_t K,
                                          std::uint32_t N,
                                          std::uint32_t banks,
                                          std::uint32_t total_cores,
                                          std::uint32_t group_k_tiles) {
        const std::uint32_t kt = K / 32, nt = N / 32;
        const std::uint32_t cols_per_worker = (nt + total_cores - 1) / total_cores;
        const std::uint32_t workers = (nt + cols_per_worker - 1) / cols_per_worker;
        const std::uint32_t pages_per_worker_per_bank = (kt / banks) * cols_per_worker;
        std::vector<float> out(std::size_t{K} * N, 0.0f);
        for (std::uint32_t wi = 0; wi < workers; ++wi) {
            const std::uint32_t valid_cols = std::min(cols_per_worker, nt - wi * cols_per_worker);
            for (std::uint32_t g = 0; g < kt / group_k_tiles; ++g) {
                const std::uint32_t bank = (wi + g) % banks;
                const std::uint32_t bank_page =
                    wi * pages_per_worker_per_bank + (g / banks) * group_k_tiles * valid_cols;
                for (std::uint32_t h = 0; h < group_k_tiles; ++h) {
                    const std::uint32_t k_tile = g * group_k_tiles + h;
                    for (std::uint32_t c = 0; c < valid_cols; ++c) {
                        const std::uint32_t n_tile = wi * cols_per_worker + c;
                        const std::size_t dst_tile = bank + banks * (bank_page + h * valid_cols + c);
                        copy_tile(
                            w,
                            out,
                            k_tile,
                            n_tile,
                            static_cast<std::uint32_t>(dst_tile / nt),
                            static_cast<std::uint32_t>(dst_tile % nt),
                            N,
                            N);
                    }
                }
            }
        }
        return out;
    };

    struct DsSpec {
        std::string name;
        Site site;
        DataType w_dt;
        MathFidelity fidelity;
        DenseStreamConfig cfg;
        bool l1_x = false;
        bool l1_out = false;
        bool prefill = false;
        std::uint32_t live_rows = 1;
        int reps = 20;  // same trace repetitions/copy schedule as the matched qwen_* baselines (20 decode, 2 prefill)
        bool exact_expected = true;
    };
    std::vector<DsSpec> specs;
    const auto add_spec = [&](std::string_view site_name,
                              DataType w_dt,
                              MathFidelity fid,
                              std::string_view tail,
                              DenseStreamConfig cfg,
                              bool l1_x = false,
                              bool l1_out = false,
                              bool prefill = false,
                              std::uint32_t live_rows = 1,
                              int reps = 20,
                              bool exact_expected = true) {
        const Site s = site_of(site_name);
        const std::string fmt = w_dt == bfp8 ? "bfp8" : "bf16";
        std::string name = std::string("dense_stream/") + std::string(s.name) + "-" + fmt + "-" + fid_name(fid) + "-" +
                           std::string(tail);
        cfg.m_live = prefill ? 1U : live_rows;
        // Readers-2 ds::Linear sites rotate the old multicore pipeline's cyclic K start, so even their same-block
        // configurations are matched-block controls (tolerance bound, differing unbound), not bitwise-Exact checks.
        const bool order_unpreserved = !prefill && s.route == QwenRoute::DsLinear && s.readers >= 2U;
        specs.push_back(DsSpec{
            .name = std::move(name),
            .site = s,
            .w_dt = w_dt,
            .fidelity = fid,
            .cfg = cfg,
            .l1_x = l1_x,
            .l1_out = l1_out,
            .prefill = prefill,
            .live_rows = live_rows,
            .reps = reps,
            .exact_expected = exact_expected && !order_unpreserved});
    };

    // Primary candidates: BF16 at the site's fidelity and BFP8_b at HiFi4/HiFi2/LoFi. Exactness is checked against
    // the site's old K block (legacy_k_block); a changed block or split-K is a Reordered candidate.
    const std::pair<DataType, MathFidelity> primary_fmts[] = {{bf16, h4}, {bfp8, h4}, {bfp8, h2}, {bfp8, lf}};
    for (const Site& s : sites) {
        for (const auto& [w_dt, fid] : primary_fmts) {
            add_spec(s.name, w_dt, fid, "d16-m1-exact", make_cfg(w_dt, fid, s.legacy_k_block));
        }
        // Whole-K accumulation (Reordered): recommended only if it beats the Exact control.
        add_spec(s.name, bf16, h4, "d16-m1-k0-ord", make_cfg(bf16, h4, 0), false, false, false, 1, 20, false);
        add_spec(
            s.name,
            bfp8,
            s.bfp8_fid,
            "d16-m1-k0-ord",
            make_cfg(bfp8, s.bfp8_fid, 0),
            false,
            false,
            false,
            1,
            20,
            false);
        // Paired prefill R = 2,048 route on the same packed layout (Chunk: DRAM I/O, no split/accum/TRID).
        for (const auto& [w_dt, fid] : {std::pair<DataType, MathFidelity>{bf16, h4}, {bfp8, s.bfp8_fid}}) {
            DenseStreamConfig cfg = make_cfg(w_dt, fid, 0);
            cfg.split_k = 1;
            cfg.blk_k = 0;
            cfg.ring_depth = 0;
            cfg.use_trid_ring = false;
            add_spec(s.name, w_dt, fid, "prefill-exact", cfg, false, false, true, 1, 2, true);
        }
    }

    // Reader count, placement, K burst, ring depth, TRID on/off, NoC pair, L1 input/output, live-row and
    // rotating-layout sweeps on representative wide and narrow sites.
    const std::array<std::string_view, 4> knob_sites = {"gdn_qkv", "gdn_z", "qsa_o", "gr_down"};
    for (const std::string_view sn : knob_sites) {
        const Site s = site_of(sn);
        const auto base = make_cfg(bf16, h4, s.legacy_k_block);
        for (const std::uint32_t w : {1U, 3U}) {
            DenseStreamConfig c = base;
            c.cores_per_bank = w;
            add_spec(sn, bf16, h4, "d16-m1-w" + std::to_string(w) + "-exact", c);
        }
        {
            DenseStreamConfig c = base;
            c.placement = sp10;
            c.cores_per_bank = 3;
            add_spec(sn, bf16, h4, "sp10-m1-exact", c);
        }
        for (const std::uint32_t bk : {16U, 8U}) {
            DenseStreamConfig c = base;
            c.blk_k = bk;
            add_spec(sn, bf16, h4, "d16-m1-blk" + std::to_string(bk) + "-exact", c);
        }
        {
            DenseStreamConfig c = base;
            c.reader_noc = 1;
            c.writer_noc = 0;
            add_spec(sn, bf16, h4, "d16-m1-noc10-exact", c);
        }
        // Ring depth over its legal [2, 8] range (blk_k auto to fit L1), then TRID on/off at two fixed
        // ring/blk pairs whose chunks_per_n keeps the TRID ring active.
        for (const std::uint32_t rd : {2U, 3U, 4U, 5U, 6U, 7U, 8U}) {
            DenseStreamConfig c = base;
            c.ring_depth = rd;
            add_spec(sn, bf16, h4, "d16-m1-ring" + std::to_string(rd) + "-exact", c);
        }
        for (const auto& [rd, bk] : {std::pair{2U, 32U}, std::pair{4U, 16U}}) {
            DenseStreamConfig off = base;
            off.ring_depth = rd;
            off.blk_k = bk;
            const std::string tag = "ring" + std::to_string(rd) + "-blk" + std::to_string(bk);
            add_spec(sn, bf16, h4, "d16-m1-" + tag + "-exact", off);
            DenseStreamConfig on = off;
            on.use_trid_ring = true;
            add_spec(sn, bf16, h4, "d16-m1-trid-" + tag + "-exact", on);
        }
        {
            DenseStreamConfig c = base;
            c.layout = rot;
            c.cores_per_bank = 2;
            c.accum_k_block = 0;
            add_spec(sn, bf16, h4, "rot-d16-m1-ord", c, false, false, false, 1, 20, false);
        }
        add_spec(sn, bf16, h4, "d16-m4-exact", base, false, false, false, 4);
    }
    // L1-sharded input and output regimes. No existing producer writes dense_stream's replicated HEIGHT_SHARDED L1
    // x layout, so the timed candidate boundary includes the explicit x repeat + reshard conversion (and the L1
    // output candidates include the copy back to interleaved DRAM).
    for (const Site& s : sites) {
        add_spec(s.name, bf16, h4, "d16-m1-l1x-exact", make_cfg(bf16, h4, s.legacy_k_block), true);
        add_spec(s.name, bfp8, s.bfp8_fid, "d16-m1-l1x-exact", make_cfg(bfp8, s.bfp8_fid, s.legacy_k_block), true);
        add_spec(s.name, bf16, h4, "d16-m1-l1x-k0-ord", make_cfg(bf16, h4, 0), true, false, false, 1, 20, false);
        add_spec(
            s.name,
            bfp8,
            s.bfp8_fid,
            "d16-m1-l1x-k0-ord",
            make_cfg(bfp8, s.bfp8_fid, 0),
            true,
            false,
            false,
            1,
            20,
            false);
    }
    for (const std::string_view sn :
         {"gdn_qkv",
          "gdn_z",
          "gdn_out",
          "qsa_q",
          "qsa_o",
          "qsa_k",
          "qsa_v",
          "se_gate_up",
          "se_down",
          "ple_key",
          "ple_value",
          "gr_up"}) {
        const Site s = site_of(sn);
        add_spec(sn, bf16, h4, "d16-m1-l1o-exact", make_cfg(bf16, h4, s.legacy_k_block), false, true);
    }
    // Narrow-N split-K (Reordered): 2 and 4 partitions.
    for (const std::string_view sn : {"qsa_k", "qsa_v", "qsa_index", "gr_down", "gr_final", "se_down", "se_gate_up"}) {
        for (const std::uint32_t split : {2U, 4U}) {
            DenseStreamConfig c = make_cfg(bf16, h4, 0);
            c.split_k = split;
            add_spec(
                sn, bf16, h4, "d16-m1-split" + std::to_string(split) + "-ord", c, false, false, false, 1, 20, false);
        }
    }

    for (const DsSpec& spec : specs) {
        const Site& site = spec.site;
        const double bpe = spec.w_dt == bfp8 ? 1.0625 : 2.0;
        const double bytes = bpe * double(site.K) * double(site.N) * double(site.weights);
        t.push_back(Bench{
            .name = spec.name,
            .reps = spec.reps,
            .bytes = bytes,
            .make =
                [spec, bytes, pack_bank_local_values, pack_rotating_values, tolerance](ttnn::MeshDevice& dev) -> Case {
                const auto info = dense_stream_device_info(dev);
                const Site& s = spec.site;
                const std::uint32_t rows = spec.prefill ? kChunk : R;
                DenseStreamConfig cfg = spec.cfg;
                cfg.m_live = spec.prefill ? 1U : spec.live_rows;
                if (spec.prefill) {
                    cfg.layout = nm;
                    cfg.split_k = 1;
                    cfg.accum_k_block = 0;
                    cfg.use_trid_ring = false;
                    cfg.ring_depth = 0;
                    cfg.blk_k = 0;
                }
                const DenseStreamPlan plan = plan_dense_stream(s.K, s.N, info, cfg, s.x, spec.w_dt, s.out, rows);
                const auto w_mc = weight_memory_config(plan, dev);
                // Prefill-today keeps one static weight; matching copy boundaries means the paired prefill
                // candidate also uses one copy. Decode candidates share the qwen_* occurrences/capped_copies rule.
                const std::uint32_t copies = spec.prefill ? 1U : capped_copies(dev, s.occurrences, bytes);

                const std::vector<std::uint32_t> w_dims =
                    cfg.layout == nm ? std::vector<std::uint32_t>{plan.nt_per_bank * 32U, plan.banks * s.K}
                                     : std::vector<std::uint32_t>{s.K, s.N};
                const std::vector<float> w_vals =
                    normal(std::size_t{s.K} * s.N, 0.02f, 71U + ((s.K / 32) % 97U) + ((s.N / 32) % 89U));
                const std::vector<float> x_vals =
                    normal(std::size_t{rows} * s.K, 0.5f, 83U + ((s.K / 32) % 97U) + ((s.N / 32) % 89U));
                const Tensor x32 = upload(dev, x_vals, {rows, s.K}, s.x);
                Tensor x_l1;
                if (spec.l1_x) {
                    // The site's x is DRAM-interleaved [rows, K]; dense_stream's replicated L1 layout needs
                    // [total_cores * 32, K] with each core's 32-row shard identical. No existing producer writes
                    // that layout, so the conversion is inside the timed candidate call.
                    x_l1 = zeros(dev, {plan.total_cores * 32U, s.K}, s.x, Layout::TILE, input_l1_memory_config(plan));
                }
                const Tensor x_in = spec.l1_x ? x_l1 : x32;
                const auto convert_x = [=] {
                    if (!spec.l1_x) {
                        return;
                    }
                    ttnn::repeat(
                        x32,
                        ttsl::SmallVector<std::uint32_t>{1, 1, plan.total_cores, 1},
                        input_l1_memory_config(plan),
                        x_l1);
                };

                const std::vector<float> packed_vals =
                    cfg.layout == nm
                        ? pack_bank_local_values(w_vals, s.K, s.N, plan.banks)
                        : pack_rotating_values(w_vals, s.K, s.N, plan.banks, plan.total_cores, cfg.group_k_tiles);
                const auto make_checked_weight = [&]() {
                    Tensor t0 = upload(dev, packed_vals, w_dims, spec.w_dt);
                    if (cfg.layout == nm) {
                        t0 = ttnn::to_memory_config(t0, w_mc);
                    }
                    return t0;
                };
                std::vector<std::vector<Tensor>> weight_sets;
                weight_sets.reserve(copies);
                for (std::uint32_t c = 0; c < copies; ++c) {
                    std::vector<Tensor> ws;
                    ws.reserve(s.weights);
                    for (std::uint32_t i = 0; i < s.weights; ++i) {
                        if (c == 0) {
                            ws.push_back(make_checked_weight());
                        } else {
                            ws.push_back(zeros(dev, w_dims, spec.w_dt, Layout::TILE, w_mc));
                        }
                    }
                    weight_sets.push_back(std::move(ws));
                }
                const auto weight_sets_ptr = std::make_shared<std::vector<std::vector<Tensor>>>(std::move(weight_sets));
                const auto make_outs = [&](bool l1) {
                    std::vector<Tensor> outs;
                    outs.reserve(s.weights);
                    for (std::uint32_t i = 0; i < s.weights; ++i) {
                        if (l1) {
                            outs.push_back(zeros(dev, {rows, s.N}, s.out, Layout::TILE, output_l1_memory_config(plan)));
                        } else {
                            outs.push_back(zeros(dev, {rows, s.N}, s.out));
                        }
                    }
                    return outs;
                };
                const auto l1_outs_ptr =
                    std::make_shared<std::vector<Tensor>>(spec.l1_out ? make_outs(true) : std::vector<Tensor>{});
                const auto dram_outs_ptr = std::make_shared<std::vector<Tensor>>(make_outs(false));
                const auto cursor = std::make_shared<std::size_t>(0);
                const auto run_candidate = [=](const std::vector<Tensor>& ws, const std::vector<Tensor>& outv) {
                    for (std::size_t i = 0; i < ws.size(); ++i) {
                        dense_stream(x_in, ws[i], outv[i], cfg);
                    }
                };

                // Check baseline: the site's current standalone call at the same format/fidelity/K block; prefill
                // candidates use the interleaved prefill-today call (same format and fidelity).
                const bool use_ds_baseline = !spec.prefill && s.route == QwenRoute::DsLinear;
                std::shared_ptr<ds::Linear> base_lin;
                Tensor base_w;
                std::uint32_t base_width = s.N;
                if (use_ds_baseline) {
                    const ds::Plan bp = ds::plan(s.K, s.N, s.readers, 1, ds::device_facts(dev), s.out, spec.w_dt, s.x);
                    base_lin = std::make_shared<ds::Linear>(dev, bp, rows, spec.fidelity, s.out);
                    base_width = bp.chunk_tiles * 32;
                    std::vector<float> padded(std::size_t{s.K} * base_width, 0.0f);
                    for (std::uint32_t k = 0; k < s.K; ++k) {
                        std::copy_n(
                            w_vals.begin() + static_cast<std::ptrdiff_t>(std::size_t{k} * s.N),
                            s.N,
                            padded.begin() + static_cast<std::ptrdiff_t>(std::size_t{k} * base_width));
                    }
                    base_w = ttnn::to_memory_config(
                        upload(dev, padded, {s.K, base_width}, spec.w_dt), ds::weight_memory_config(bp, dev));
                } else {
                    base_w = upload(dev, w_vals, {s.K, s.N}, spec.w_dt);
                }
                std::vector<Tensor> base_outs;
                base_outs.reserve(s.weights);
                for (std::uint32_t i = 0; i < s.weights; ++i) {
                    base_outs.push_back(zeros(dev, {rows, base_width}, s.out));
                }
                std::vector<Tensor> base_ws(s.weights, base_w);

                struct CheckState {
                    bool done = false;
                    double rel = 0.0;
                    double max_abs = 0.0;
                    std::size_t diff = 0;
                };
                const auto check_state = std::make_shared<CheckState>();
                const auto eval_check = [=, &dev]() {
                    CheckState& cs = *check_state;
                    if (cs.done) {
                        return;
                    }
                    convert_x();
                    std::vector<Tensor> cand_l1_outs;
                    std::vector<Tensor> cand_dram_outs;
                    cand_dram_outs.reserve(s.weights);
                    if (spec.l1_out) {
                        for (std::uint32_t i = 0; i < s.weights; ++i) {
                            cand_l1_outs.push_back(
                                zeros(dev, {rows, s.N}, s.out, Layout::TILE, output_l1_memory_config(plan)));
                            cand_dram_outs.push_back(zeros(dev, {rows, s.N}, s.out));
                        }
                        run_candidate((*weight_sets_ptr)[0], cand_l1_outs);
                        for (std::uint32_t i = 0; i < s.weights; ++i) {
                            ttnn::to_memory_config(cand_l1_outs[i], MemoryConfig{}, std::nullopt, cand_dram_outs[i]);
                        }
                    } else {
                        for (std::uint32_t i = 0; i < s.weights; ++i) {
                            cand_dram_outs.push_back(zeros(dev, {rows, s.N}, s.out));
                        }
                        run_candidate((*weight_sets_ptr)[0], cand_dram_outs);
                    }
                    if (use_ds_baseline) {
                        base_lin->run(x32, base_ws, base_outs);
                    } else {
                        for (std::uint32_t i = 0; i < s.weights; ++i) {
                            linear(x32, base_w, spec.fidelity, s.out, base_outs[i]);
                        }
                    }
                    finish(dev);
                    const std::uint32_t check_rows = spec.prefill ? rows : spec.live_rows;
                    const Tensor ca = slice(cand_dram_outs[0], {0, 0, 0, 0}, {1, 1, check_rows, s.N});
                    const Tensor bb = slice(base_outs[0], {0, 0, 0, 0}, {1, 1, check_rows, s.N});
                    cs.rel = rel_l2(ca, bb);
                    cs.max_abs = max_abs(ca, bb);
                    const std::vector<float> va = host_values(ca), vb = host_values(bb);
                    if (va.size() != vb.size()) {
                        throw std::runtime_error("dense_stream check: sizes differ");
                    }
                    std::size_t n = 0;
                    for (std::size_t i = 0; i < va.size(); ++i) {
                        n += static_cast<std::size_t>(
                            std::bit_cast<std::uint32_t>(va[i]) != std::bit_cast<std::uint32_t>(vb[i]));
                    }
                    cs.diff = n;
                    cs.done = true;
                };

                const std::uint32_t reductions = cfg.split_k > 1 ? cfg.split_k - 1 : 0;
                const std::uint32_t cand_x_rep = spec.l1_x ? 1U : 0U;
                const std::uint32_t cand_x_reshard = spec.l1_x ? 1U : 0U;
                const std::uint32_t cand_out_copy = spec.l1_out ? 1U : 0U;
                const std::uint32_t base_x_reshard = use_ds_baseline ? 1U : 0U;
                const std::uint32_t base_out_copy = use_ds_baseline ? 1U : 0U;
                if (spec.prefill) {
                    std::printf(
                        "  %s boundary: candidate weight_unpacks=0 scratch_bytes=%llu; baseline none\n",
                        spec.name.c_str(),
                        static_cast<unsigned long long>(plan.scratch_bytes));
                } else {
                    std::printf(
                        "  %s boundary: candidate x_replicates=%u x_reshards=%u out_copies=%u reductions=%u "
                        "l1x=%d l1o=%d; baseline x_reshards=%u out_copies=%u\n",
                        spec.name.c_str(),
                        cand_x_rep,
                        cand_x_reshard,
                        cand_out_copy,
                        reductions,
                        spec.l1_x ? 1 : 0,
                        spec.l1_out ? 1 : 0,
                        base_x_reshard,
                        base_out_copy);
                }

                const double bound = spec.exact_expected ? 0.0 : tolerance(spec.w_dt, spec.fidelity);
                const std::string against = spec.prefill ? "prefill-today" : "site";
                return Case{
                    .run =
                        [=] {
                            const std::size_t idx = (*cursor)++ % weight_sets_ptr->size();
                            convert_x();
                            const std::vector<Tensor>& ws = (*weight_sets_ptr)[idx];
                            if (spec.l1_out) {
                                run_candidate(ws, *l1_outs_ptr);
                                for (std::size_t i = 0; i < ws.size(); ++i) {
                                    ttnn::to_memory_config(
                                        (*l1_outs_ptr)[i], MemoryConfig{}, std::nullopt, (*dram_outs_ptr)[i]);
                                }
                            } else {
                                run_candidate(ws, *dram_outs_ptr);
                            }
                        },
                    .check =
                        [=] {
                            eval_check();
                            return check_state->rel;
                        },
                    .max_abs = spec.exact_expected ? std::function<double()>([=] {
                        eval_check();
                        return check_state->max_abs;
                    })
                                                   : std::function<double()>{},
                    .differing =
                        [=] {
                            eval_check();
                            return check_state->diff;
                        },
                    .against = against,
                    .bound = bound,
                    .bound_differing = spec.exact_expected,
                };
            },
            .rows = spec.prefill ? kChunk : R,
        });
    }
}

// Previous OP-DENSE-STREAM dense_stream/* family kept for reproducibility of docs/perf/exp/261217-OP-DENSE-STREAM.md
// (LM head chunks, GR down 8192x288, BFP4 and HiFi2/LoFi/rotating variants). Its boundaries match that record; the
// STREAM-TUNE candidates, baselines and checks live in add_dense_stream above.
void add_dense_stream_legacy(Table& t) {
    using ttiom::ops::dense_stream;
    using ttiom::ops::dense_stream_device_info;
    using ttiom::ops::DenseStreamConfig;
    using ttiom::ops::DenseStreamLayout;
    using ttiom::ops::DenseStreamPlacement;
    using ttiom::ops::input_l1_memory_config;
    using ttiom::ops::plan_dense_stream;
    using ttiom::ops::weight_memory_config;

    struct DsSpec {
        std::string name;
        std::uint32_t K;
        std::uint32_t N;
        DataType x_dt;
        DataType w_dt;
        DataType out_dt;
        DenseStreamConfig cfg;
        std::uint32_t occurrences;
        bool l1_sharded_x = false;
        int reps = 40;
    };

    auto w_bytes_fn = [](std::uint32_t K, std::uint32_t N, DataType w_dt) -> double {
        const double bpe = w_dt == DataType::BFLOAT4_B ? 0.5625 : (w_dt == DataType::BFLOAT8_B ? 1.0625 : 2.0);
        return bpe * static_cast<double>(K) * static_cast<double>(N);
    };

    auto mk_cfg = [](DenseStreamLayout lay,
                     DenseStreamPlacement pl,
                     MathFidelity fid,
                     bool trid = false,
                     std::uint32_t cpb = 0,
                     std::uint32_t blk_k = 0) {
        DenseStreamConfig c;
        c.layout = lay;
        c.placement = pl;
        c.fidelity = fid;
        c.m_live = 1;
        c.use_trid_ring = trid;
        c.cores_per_bank = cpb;
        c.blk_k = blk_k;
        return c;
    };

    constexpr auto bf16 = DataType::BFLOAT16;
    constexpr auto bfp8 = DataType::BFLOAT8_B;
    constexpr auto bfp4 = DataType::BFLOAT4_B;
    constexpr auto fp32 = DataType::FLOAT32;
    constexpr auto nm = DenseStreamLayout::BankLocalNMajor;
    constexpr auto rot = DenseStreamLayout::RotatingBank;
    constexpr auto d16 = DenseStreamPlacement::Direct16c;
    constexpr auto sp10 = DenseStreamPlacement::Spread10;
    constexpr auto h4 = MathFidelity::HiFi4;
    constexpr auto h2 = MathFidelity::HiFi2;
    constexpr auto lf = MathFidelity::LoFi;

    const std::vector<DsSpec> specs = {
        // GDN in_proj_qkv (2048 x 8192)
        {"dense_stream/gdn_qkv-bf16-hifi4-d16", 2048, 8192, bf16, bf16, bf16, mk_cfg(nm, d16, h4), 30, false, 40},
        {"dense_stream/gdn_qkv-bf16-hifi2-d16", 2048, 8192, bf16, bf16, bf16, mk_cfg(nm, d16, h2), 30, false, 40},
        {"dense_stream/gdn_qkv-bf16-hifi4-d16-l1x", 2048, 8192, bf16, bf16, bf16, mk_cfg(nm, d16, h4), 30, true, 40},
        {"dense_stream/gdn_qkv-bf16-hifi4-d16-trid",
         2048,
         8192,
         bf16,
         bf16,
         bf16,
         mk_cfg(nm, d16, h4, true, 0, 16),
         30,
         false,
         40},
        {"dense_stream/gdn_qkv-bf16-hifi4-sp10", 2048, 8192, bf16, bf16, bf16, mk_cfg(nm, sp10, h4), 30, false, 40},
        {"dense_stream/gdn_qkv-bfp8-hifi4-d16", 2048, 8192, bf16, bfp8, bf16, mk_cfg(nm, d16, h4), 30, false, 40},
        {"dense_stream/gdn_qkv-bfp8-hifi2-d16", 2048, 8192, bf16, bfp8, bf16, mk_cfg(nm, d16, h2), 30, false, 40},
        {"dense_stream/gdn_qkv-bfp8-lofi-d16", 2048, 8192, bf16, bfp8, bf16, mk_cfg(nm, d16, lf), 30, false, 40},
        {"dense_stream/gdn_qkv-bfp8-hifi2-d16-l1x", 2048, 8192, bf16, bfp8, bf16, mk_cfg(nm, d16, h2), 30, true, 40},
        {"dense_stream/gdn_qkv-bfp8-lofi-d16-l1x", 2048, 8192, bf16, bfp8, bf16, mk_cfg(nm, d16, lf), 30, true, 40},
        {"dense_stream/gdn_qkv-bfp8-hifi2-d16-trid",
         2048,
         8192,
         bf16,
         bfp8,
         bf16,
         mk_cfg(nm, d16, h2, true, 0, 16),
         30,
         false,
         40},
        {"dense_stream/gdn_qkv-bfp8-hifi2-sp10", 2048, 8192, bf16, bfp8, bf16, mk_cfg(nm, sp10, h2), 30, false, 40},
        {"dense_stream/gdn_qkv-bfp4-hifi2-d16", 2048, 8192, bf16, bfp4, bf16, mk_cfg(nm, d16, h2), 30, false, 40},
        {"dense_stream/gdn_qkv-bfp4-lofi-d16", 2048, 8192, bf16, bfp4, bf16, mk_cfg(nm, d16, lf), 30, false, 40},
        {"dense_stream/gdn_qkv-bfp4-lofi-d16-l1x", 2048, 8192, bf16, bfp4, bf16, mk_cfg(nm, d16, lf), 30, true, 40},
        // GDN z / out (2048 x 4096)
        {"dense_stream/gdn_z-bf16-hifi4-d16", 2048, 4096, bf16, bf16, bf16, mk_cfg(nm, d16, h4), 30, false, 60},
        {"dense_stream/gdn_z-bf16-hifi4-d16-l1x", 2048, 4096, bf16, bf16, bf16, mk_cfg(nm, d16, h4), 30, true, 60},
        {"dense_stream/gdn_z-bfp8-hifi2-d16", 2048, 4096, bf16, bfp8, bf16, mk_cfg(nm, d16, h2), 30, false, 60},
        {"dense_stream/gdn_z-bfp8-hifi2-d16-l1x", 2048, 4096, bf16, bfp8, bf16, mk_cfg(nm, d16, h2), 30, true, 60},
        {"dense_stream/gdn_z-bfp8-lofi-d16", 2048, 4096, bf16, bfp8, bf16, mk_cfg(nm, d16, lf), 30, false, 60},
        {"dense_stream/gdn_z-bfp8-lofi-d16-l1x", 2048, 4096, bf16, bfp8, bf16, mk_cfg(nm, d16, lf), 30, true, 60},
        {"dense_stream/gdn_z-bfp8-hifi2-sp10", 2048, 4096, bf16, bfp8, bf16, mk_cfg(nm, sp10, h2), 30, false, 60},
        {"dense_stream/gdn_z-bfp4-lofi-d16", 2048, 4096, bf16, bfp4, bf16, mk_cfg(nm, d16, lf), 30, false, 60},
        {"dense_stream/gdn_z-bfp4-lofi-d16-l1x", 2048, 4096, bf16, bfp4, bf16, mk_cfg(nm, d16, lf), 30, true, 60},
        // LM head chunk (2048 x 35584)
        {"dense_stream/lm_head-bf16-hifi4-d16", 2048, 35584, bf16, bf16, fp32, mk_cfg(nm, d16, h4), 7, false, 20},
        {"dense_stream/lm_head-bf16-hifi4-d16-l1x", 2048, 35584, bf16, bf16, fp32, mk_cfg(nm, d16, h4), 7, true, 20},
        {"dense_stream/lm_head-bfp8-hifi2-d16", 2048, 35584, bf16, bfp8, fp32, mk_cfg(nm, d16, h2), 7, false, 20},
        {"dense_stream/lm_head-bfp8-hifi2-d16-l1x", 2048, 35584, bf16, bfp8, fp32, mk_cfg(nm, d16, h2), 7, true, 20},
        {"dense_stream/lm_head-bfp8-lofi-d16", 2048, 35584, bf16, bfp8, fp32, mk_cfg(nm, d16, lf), 7, false, 20},
        {"dense_stream/lm_head-bfp4-lofi-d16", 2048, 35584, bf16, bfp4, fp32, mk_cfg(nm, d16, lf), 7, false, 20},
        {"dense_stream/lm_head-bf16-hifi4-rot-d16", 2048, 35584, bf16, bf16, fp32, mk_cfg(rot, d16, h4), 7, false, 20},
        {"dense_stream/lm_head-bfp8-hifi2-rot-d16", 2048, 35584, bf16, bfp8, fp32, mk_cfg(rot, d16, h2), 7, false, 20},
        // GR down_inject (8192 x 288, nt=9 non-multiple-of-8)
        {"dense_stream/gr_down-bf16-hifi4-d16", 8192, 288, fp32, bf16, fp32, mk_cfg(nm, d16, h4), 80, false, 60},
        {"dense_stream/gr_down-bf16-hifi4-d16-l1x", 8192, 288, fp32, bf16, fp32, mk_cfg(nm, d16, h4), 80, true, 60},
        {"dense_stream/gr_down-bfp8-hifi2-d16", 8192, 288, fp32, bfp8, fp32, mk_cfg(nm, d16, h2), 80, false, 60},
        {"dense_stream/gr_down-bfp8-hifi2-d16-l1x", 8192, 288, fp32, bfp8, fp32, mk_cfg(nm, d16, h2), 80, true, 60},
        {"dense_stream/gr_down-bf16-hifi4-sp10", 8192, 288, fp32, bf16, fp32, mk_cfg(nm, sp10, h4), 80, false, 60},
    };

    for (const auto& s : specs) {
        const double bytes = w_bytes_fn(s.K, s.N, s.w_dt);
        t.push_back(Bench{
            .name = s.name,
            .reps = s.reps,
            .bytes = bytes,
            .make = [s, bytes](ttnn::MeshDevice& dev) -> Case {
                const auto info = dense_stream_device_info(dev);
                const auto plan = plan_dense_stream(s.K, s.N, info, s.cfg, s.x_dt, s.w_dt, s.out_dt);
                const auto w_mc = weight_memory_config(plan, dev);
                const std::uint32_t copies = capped_copies(dev, s.occurrences, bytes);
                std::vector<Tensor> ws;
                ws.reserve(copies);
                const std::vector<std::uint32_t> w_dims =
                    s.cfg.layout == DenseStreamLayout::BankLocalNMajor
                        ? std::vector<std::uint32_t>{plan.nt_per_bank * 32U, plan.banks * s.K}
                        : std::vector<std::uint32_t>{s.K, s.N};
                for (std::uint32_t c = 0; c < copies; ++c) {
                    ws.push_back(zeros(dev, w_dims, s.w_dt, Layout::TILE, w_mc));
                }
                const Tensor x =
                    s.l1_sharded_x
                        ? zeros(dev, {plan.total_cores * 32U, s.K}, s.x_dt, Layout::TILE, input_l1_memory_config(plan))
                        : rnd(dev, {R, s.K}, s.x_dt);
                const Tensor out = zeros(dev, {R, s.N}, s.out_dt);
                const auto cursor = std::make_shared<std::size_t>(0);
                return {.run = [=, cfg = s.cfg] {
                    const std::size_t idx = (*cursor)++ % ws.size();
                    dense_stream(x, ws[idx], out, cfg);
                }};
            },
        });
    }
}

void add_q8_code_matmul(Table& t) {
    using ttiom::ops::dense_stream_device_info;
    using ttiom::ops::plan_q8_code_matmul;
    using ttiom::ops::q8_code_matmul;
    using ttiom::ops::q8_code_scale_memory_config;
    using ttiom::ops::q8_code_weight_memory_config;
    using ttiom::ops::Q8CodeMatmulConfig;

    struct Q8Spec {
        std::string name;
        std::uint32_t K;
        std::uint32_t N;
        DataType x_dt;
        DataType out_dt;
        std::uint32_t occurrences;
        int reps;
    };
    constexpr auto bf16 = DataType::BFLOAT16;
    constexpr auto fp32 = DataType::FLOAT32;
    const std::vector<Q8Spec> specs = {
        // GDN in_proj_qkv (2048 x 8192), z (2048 x 4096), combined (2048 x 12288), and out_proj (4096 x 2048).
        {"q8_code_matmul/gdn_qkv", 2048, 8192, bf16, bf16, 30, 40},
        {"q8_code_matmul/gdn_z", 2048, 4096, bf16, bf16, 30, 60},
        {"q8_code_matmul/gdn_qkvz", 2048, 12288, bf16, bf16, 30, 30},
        {"q8_code_matmul/gdn_out", 4096, 2048, bf16, fp32, 30, 60},
        // LM head chunk (2048 x 35584), FP32 out, 7 rotating chunk copies.
        {"q8_code_matmul/lm_head", 2048, 35584, bf16, fp32, 7, 20},
        // GR up (256 x 8192).
        {"q8_code_matmul/gr_up", 256, 8192, bf16, bf16, 80, 60},
        // QSA o_proj (4096 x 2048), FP32 in/out across 10 QSA layers.
        {"q8_code_matmul/qsa_o", 4096, 2048, fp32, fp32, 10, 60},
        // Shared Expert gate/up (2048 x 512) and down (512 x 2048), BF16 in/out across 40 layers.
        {"q8_code_matmul/shared_gate_up", 2048, 512, bf16, bf16, 80, 60},
        {"q8_code_matmul/shared_down", 512, 2048, bf16, bf16, 40, 60},
    };

    for (const auto& s : specs) {
        // Useful traffic includes the scale strips: 1,088 + 64 B per 1,024 weights = 1.125 B/weight (9.0 bpw).
        const double bytes = 1.125 * static_cast<double>(s.K) * static_cast<double>(s.N);
        t.push_back(Bench{
            .name = s.name,
            .reps = s.reps,
            .bytes = bytes,
            .make = [s, bytes](ttnn::MeshDevice& dev) -> Case {
                const Q8CodeMatmulConfig cfg;
                const auto plan = plan_q8_code_matmul(s.K, s.N, dense_stream_device_info(dev), cfg, s.x_dt, s.out_dt);
                const auto& geom = plan.geometry;
                const auto w_mc = q8_code_weight_memory_config(plan, dev);
                const auto s_mc = q8_code_scale_memory_config(plan, dev);
                const std::uint32_t copies = capped_copies(dev, s.occurrences, bytes);
                std::vector<Tensor> codes;
                std::vector<Tensor> scales;
                codes.reserve(copies);
                scales.reserve(copies);
                for (std::uint32_t c = 0; c < copies; ++c) {
                    codes.push_back(zeros(
                        dev, {geom.nt_per_bank * 32U, geom.banks * s.K}, DataType::BFLOAT8_B, Layout::TILE, w_mc));
                    scales.push_back(zeros(
                        dev,
                        {geom.nt_per_bank, geom.banks * geom.kt * 32U},
                        DataType::UINT16,
                        Layout::ROW_MAJOR,
                        s_mc));
                }
                const Tensor x = rnd(dev, {R, s.K}, s.x_dt);
                const Tensor out = zeros(dev, {R, s.N}, s.out_dt);
                const auto cursor = std::make_shared<std::size_t>(0);
                return {.run = [=, cfg = cfg] {
                    const std::size_t idx = (*cursor)++ % codes.size();
                    q8_code_matmul(x, codes[idx], scales[idx], out, cfg);
                }};
            },
        });
    }
}

void add_router_proj(Table& t) {
    using ttiom::ops::dense_stream_device_info;
    using ttiom::ops::gr_up_mix_output_l1_memory_config;
    using ttiom::ops::kRouterProjExperts;
    using ttiom::ops::kRouterProjK;
    using ttiom::ops::kRouterProjN;
    using ttiom::ops::plan_router_proj;
    using ttiom::ops::router_proj;
    using ttiom::ops::router_proj_weight_memory_config;
    using ttiom::ops::RouterProjConfig;

    struct RouterProjSpec {
        std::string name;
        DataType w_dt;
        MathFidelity fid;
        std::uint32_t m_live;
        bool l1_x;
        int reps;
    };

    const std::vector<RouterProjSpec> specs = {
        {"router_proj/bf16-hifi4-m1-l1", DataType::BFLOAT16, MathFidelity::HiFi4, 1U, true, 80},
        {"router_proj/bf16-hifi4-m1-dram", DataType::BFLOAT16, MathFidelity::HiFi4, 1U, false, 80},
        {"router_proj/bf16-hifi4-m4-l1", DataType::BFLOAT16, MathFidelity::HiFi4, 4U, true, 80},
        {"router_proj/bfp8-hifi4-m1-l1", DataType::BFLOAT8_B, MathFidelity::HiFi4, 1U, true, 80},
        {"router_proj/bfp8-hifi2-m1-l1", DataType::BFLOAT8_B, MathFidelity::HiFi2, 1U, true, 80},
    };

    for (const auto& s : specs) {
        const double bpe = (s.w_dt == DataType::BFLOAT8_B) ? 1.0625 : 2.0;
        const double bytes = bpe * static_cast<double>(kRouterProjK) * static_cast<double>(kRouterProjN);
        t.push_back(Bench{
            .name = s.name,
            .reps = s.reps,
            .bytes = bytes,
            .make = [s, bytes](ttnn::MeshDevice& dev) -> Case {
                const auto info = dense_stream_device_info(dev);
                const RouterProjConfig cfg{.fidelity = s.fid, .m_live = s.m_live};
                const auto plan = plan_router_proj(kRouterProjK, kRouterProjN, info, cfg, s.w_dt);
                const auto w_mc = router_proj_weight_memory_config(plan, dev);
                const std::uint32_t copies = capped_copies(dev, 40U, bytes);
                std::vector<Tensor> ws;
                ws.reserve(copies);
                for (std::uint32_t c = 0; c < copies; ++c) {
                    ws.push_back(zeros(dev, {kRouterProjN, kRouterProjK}, s.w_dt, Layout::TILE, w_mc));
                }
                const MemoryConfig x_mc =
                    s.l1_x ? gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16) : MemoryConfig{};
                const Tensor x = zeros(dev, {R, kRouterProjK}, DataType::BFLOAT16, Layout::TILE, x_mc);
                const Tensor probs_out = zeros(dev, {R, kRouterProjExperts}, DataType::FLOAT32, Layout::TILE);
                const Tensor sg_out = zeros(dev, {R, 1U}, DataType::FLOAT32, Layout::TILE);
                const tt::tt_metal::TensorSpec lr_spec(
                    ttnn::Shape({1}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                const Tensor live_rows = Tensor::from_vector(std::vector<std::uint32_t>{s.m_live}, lr_spec, &dev);
                const auto cursor = std::make_shared<std::size_t>(0);
                return {.run = [=] {
                    const std::size_t idx = (*cursor)++ % ws.size();
                    router_proj(x, ws[idx], probs_out, sg_out, cfg, live_rows);
                }};
            },
        });
    }
}

void add_gr_down(Table& t) {
    using ttiom::ops::dense_stream_device_info;
    using ttiom::ops::gr_down;
    using ttiom::ops::gr_down_act_l1_memory_config;
    using ttiom::ops::gr_down_post_l1_memory_config;
    using ttiom::ops::gr_down_weight_memory_config;
    using ttiom::ops::GrDownConfig;

    struct GrDownSpec {
        std::string name;
        bool emit_inject;
        DataType w_dt;
        MathFidelity fid;
        std::uint32_t occurrences;
        int reps;
        bool q8 = false;
    };

    auto w_bytes_fn = [](std::uint32_t K, std::uint32_t N, DataType w_dt) -> double {
        const double bpe = w_dt == DataType::BFLOAT4_B ? 0.5625 : (w_dt == DataType::BFLOAT8_B ? 1.0625 : 2.0);
        return bpe * static_cast<double>(K) * static_cast<double>(N);
    };

    const std::vector<GrDownSpec> specs = {
        {"gr_down/q8-hifi4", true, DataType::BFLOAT8_B, MathFidelity::HiFi4, 80, 60, true},
        {"gr_down/final-256-q8-hifi4", false, DataType::BFLOAT8_B, MathFidelity::HiFi4, 80, 60, true},
        {"gr_down/bf16-hifi4", true, DataType::BFLOAT16, MathFidelity::HiFi4, 80, 60},
        {"gr_down/bfp8-hifi2", true, DataType::BFLOAT8_B, MathFidelity::HiFi2, 80, 60},
        {"gr_down/bfp4-lofi", true, DataType::BFLOAT4_B, MathFidelity::LoFi, 80, 60},
        {"gr_down/final-256-bf16-hifi4", false, DataType::BFLOAT16, MathFidelity::HiFi4, 80, 60},
    };

    for (const auto& s : specs) {
        constexpr std::uint32_t K = 8192;
        const std::uint32_t N = s.emit_inject ? 288U : 256U;
        // Include each physical 64-byte strip and the 28 padded injection lanes in traffic and rotation.
        const double bytes = w_bytes_fn(K, N, s.w_dt) + (s.q8 ? 64.0 * (K / 32) * (N / 32) : 0.0);
        t.push_back(Bench{
            .name = s.name,
            .reps = s.reps,
            .bytes = bytes,
            .make = [s, N, bytes](ttnn::MeshDevice& dev) -> Case {
                const auto info = dense_stream_device_info(dev);
                const auto w_mc = gr_down_weight_memory_config(K, N, s.w_dt, dev);
                const std::uint32_t copies = capped_copies(dev, s.occurrences, bytes);
                std::vector<Tensor> ws;
                ws.reserve(copies);
                std::vector<std::optional<Tensor>> scales(copies);
                if (s.q8) {
                    std::cerr << s.name << " rotating pairs " << copies << "\n";
                }
                const auto scale_mc = s.q8 ? ttiom::ops::gr_down_scale_memory_config(K, N, dev) : MemoryConfig{};
                for (std::uint32_t c = 0; c < copies; ++c) {
                    if (s.q8) {
                        scales[c] = zeros(dev, {N / 32, K}, DataType::UINT16, Layout::ROW_MAJOR, scale_mc);
                    }
                    ws.push_back(zeros(dev, {N, K}, s.w_dt, Layout::TILE, w_mc));
                }
                const MemoryConfig xn_mc(
                    TensorMemoryLayout::WIDTH_SHARDED,
                    BufferType::L1,
                    ShardSpec(CoreRangeSet(CoreRange({0, 0}, {7, 7})), {32U, K / 64U}, ShardOrientation::ROW_MAJOR));
                const Tensor xn = zeros(dev, {R, K}, DataType::FLOAT32, Layout::TILE, xn_mc);
                const Tensor act_out =
                    zeros(dev, {R, 256U}, DataType::FLOAT32, Layout::TILE, gr_down_act_l1_memory_config(info));
                const std::optional<Tensor> post_out =
                    s.emit_inject
                        ? std::make_optional(zeros(
                              dev, {128U, 32U}, DataType::FLOAT32, Layout::TILE, gr_down_post_l1_memory_config(info)))
                        : std::nullopt;
                const tt::tt_metal::TensorSpec lr_spec(
                    ttnn::Shape({1}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                const Tensor live_rows = Tensor::from_vector(std::vector<std::uint32_t>{1U}, lr_spec, &dev);
                GrDownConfig cfg;
                cfg.emit_inject = s.emit_inject;
                cfg.fidelity = s.fid;
                if (s.q8) {
                    cfg.weight_format = ttiom::ops::WeightFormat::Q8Code;
                }
                const auto cursor = std::make_shared<std::size_t>(0);
                return {.run = [=] {
                    const std::size_t idx = (*cursor)++ % ws.size();
                    gr_down(xn, ws[idx], act_out, post_out, cfg, live_rows, scales[idx]);
                }};
            },
        });
    }
}

void add_gr_up_mix(Table& t) {
    using ttiom::ops::dense_stream_device_info;
    using ttiom::ops::DenseStreamConfig;
    using ttiom::ops::DenseStreamLayout;
    using ttiom::ops::DenseStreamPlacement;
    using ttiom::ops::gr_down_act_l1_memory_config;
    using ttiom::ops::gr_up_mix;
    using ttiom::ops::gr_up_mix_output_l1_memory_config;
    using ttiom::ops::GrUpMixConfig;
    using ttiom::ops::plan_dense_stream;
    using ttiom::ops::weight_memory_config;

    struct GrUpMixSpec {
        std::string name;
        bool emit_bf16;
        bool emit_fp32;
        DataType w_dt;
        MathFidelity fid;
        std::uint32_t occurrences;
        int reps;
        bool q8 = false;
    };

    auto w_bytes_fn = [](std::uint32_t K, std::uint32_t N, DataType w_dt) -> double {
        const double bpe = w_dt == DataType::BFLOAT4_B ? 0.5625 : (w_dt == DataType::BFLOAT8_B ? 1.0625 : 2.0);
        return bpe * static_cast<double>(K) * static_cast<double>(N);
    };

    const std::vector<GrUpMixSpec> specs = {
        {"gr_up_mix/bf16-hifi4-bf16out", true, false, DataType::BFLOAT16, MathFidelity::HiFi4, 80, 60},
        {"gr_up_mix/bf16-hifi4-fp32out", false, true, DataType::BFLOAT16, MathFidelity::HiFi4, 80, 60},
        {"gr_up_mix/q8-hifi4-bf16out", true, false, DataType::BFLOAT8_B, MathFidelity::HiFi4, 80, 60, true},
        {"gr_up_mix/q8-hifi4-fp32out", false, true, DataType::BFLOAT8_B, MathFidelity::HiFi4, 80, 60, true},
        {"gr_up_mix/bfp8-hifi2", true, false, DataType::BFLOAT8_B, MathFidelity::HiFi2, 80, 60},
        {"gr_up_mix/bfp4-lofi", true, false, DataType::BFLOAT4_B, MathFidelity::LoFi, 80, 60},
    };

    for (const auto& s : specs) {
        constexpr std::uint32_t K = 256;
        constexpr std::uint32_t N = 8192;
        const double bytes = s.q8 ? ttiom::ops::q8_code_geometry(K, N, 8).padded_bytes : w_bytes_fn(K, N, s.w_dt);
        t.push_back(Bench{
            .name = s.name,
            .reps = s.reps,
            .bytes = bytes,
            .make = [s, bytes](ttnn::MeshDevice& dev) -> Case {
                const auto info = dense_stream_device_info(dev);
                DenseStreamConfig ds_cfg;
                ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
                ds_cfg.placement = DenseStreamPlacement::Direct16c;
                const auto plan = plan_dense_stream(K, N, info, ds_cfg, DataType::FLOAT32, s.w_dt, DataType::FLOAT32);
                const auto w_mc = weight_memory_config(plan, dev);
                const std::uint32_t copies = capped_copies(dev, s.occurrences, bytes);
                std::vector<Tensor> ws, scales;
                MemoryConfig scale_mc;
                if (s.q8) {
                    const auto pair = ttiom::ops::plan_q8_code_matmul(K, N, info);
                    scale_mc = ttiom::ops::q8_code_scale_memory_config(pair, dev);
                    scales.reserve(copies);
                }
                ws.reserve(copies);
                for (std::uint32_t c = 0; c < copies; ++c) {
                    if (s.q8) {
                        scales.push_back(zeros(
                            dev, {plan.nt_per_bank, plan.banks * K}, DataType::UINT16, Layout::ROW_MAJOR, scale_mc));
                    }
                    ws.push_back(zeros(dev, {plan.nt_per_bank * 32U, plan.banks * K}, s.w_dt, Layout::TILE, w_mc));
                }
                const MemoryConfig xn_mc(
                    TensorMemoryLayout::WIDTH_SHARDED,
                    BufferType::L1,
                    ShardSpec(CoreRangeSet(CoreRange({0, 0}, {7, 7})), {32U, N / 64U}, ShardOrientation::ROW_MAJOR));
                const Tensor act =
                    zeros(dev, {R, K}, DataType::FLOAT32, Layout::TILE, gr_down_act_l1_memory_config(info));
                const Tensor xn = zeros(dev, {R, N}, DataType::FLOAT32, Layout::TILE, xn_mc);
                const std::optional<Tensor> x16 =
                    s.emit_bf16 ? std::make_optional(zeros(
                                      dev,
                                      {R, 2048U},
                                      DataType::BFLOAT16,
                                      Layout::TILE,
                                      gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16)))
                                : std::nullopt;
                const std::optional<Tensor> x32 = s.emit_fp32
                                                      ? std::make_optional(zeros(
                                                            dev,
                                                            {R, 2048U},
                                                            DataType::FLOAT32,
                                                            Layout::TILE,
                                                            gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32)))
                                                      : std::nullopt;
                const tt::tt_metal::TensorSpec lr_spec(
                    ttnn::Shape({1}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                const Tensor live_rows = Tensor::from_vector(std::vector<std::uint32_t>{1U}, lr_spec, &dev);
                GrUpMixConfig cfg{
                    .emit_bf16 = s.emit_bf16,
                    .emit_fp32 = s.emit_fp32,
                    .mirror_dram = false,
                    .fidelity = s.fid,
                };
                if (s.q8) {
                    cfg.weight_format = ttiom::ops::WeightFormat::Q8Code;
                }
                const auto cursor = std::make_shared<std::size_t>(0);
                return {.run = [=] {
                    const std::size_t idx = (*cursor)++ % ws.size();
                    gr_up_mix(
                        act,
                        xn,
                        ws[idx],
                        x16,
                        x32,
                        std::nullopt,
                        cfg,
                        live_rows,
                        s.q8 ? std::optional(scales[idx]) : std::nullopt);
                }};
            },
        });
    }
}

void add_gr_write_norm(Table& t) {
    using ttiom::ops::dense_stream_device_info;
    using ttiom::ops::gr_write_norm;
    using ttiom::ops::gr_write_norm_post_l1_memory_config;
    using ttiom::ops::gr_write_norm_xn_l1_memory_config;
    using ttiom::ops::GrWriteNormConfig;
    using ttiom::ops::GrWriteNormMode;
    using ttiom::ops::GrWriteNormXnLayout;
    using ttiom::ops::output_l1_memory_config;
    using ttiom::ops::plan_dense_stream;

    struct Spec {
        std::string name;
        GrWriteNormMode mode;
        GrWriteNormXnLayout xn_layout;
        double bytes;
    };

    // DRAM traffic at M_live = 1: residual read (32 KiB) + residual_out write (32 KiB) +
    // norm_w row-0 read (256 * 576 B = 144 KiB).
    const std::vector<Spec> specs = {
        {"gr_write_norm/write_norm",
         GrWriteNormMode::WriteNorm,
         GrWriteNormXnLayout::Sharded64c,
         (32.0 + 32.0 + 144.0) * 1024.0},
        {"gr_write_norm/write_norm_16c",
         GrWriteNormMode::WriteNorm,
         GrWriteNormXnLayout::Sharded16c,
         (32.0 + 32.0 + 144.0) * 1024.0},
        {"gr_write_norm/write_norm_ffn_combine",
         GrWriteNormMode::WriteNormFfnCombine,
         GrWriteNormXnLayout::Sharded64c,
         (32.0 + 32.0 + 144.0) * 1024.0},
        {"gr_write_norm/write_norm_ffn_combine_16c",
         GrWriteNormMode::WriteNormFfnCombine,
         GrWriteNormXnLayout::Sharded16c,
         (32.0 + 32.0 + 144.0) * 1024.0},
        {"gr_write_norm/norm_only",
         GrWriteNormMode::NormOnly,
         GrWriteNormXnLayout::Sharded64c,
         (32.0 + 144.0) * 1024.0},
        {"gr_write_norm/write_only",
         GrWriteNormMode::WriteOnly,
         GrWriteNormXnLayout::Sharded64c,
         (32.0 + 32.0) * 1024.0},
    };

    for (const auto& s : specs) {
        t.push_back(Bench{
            .name = s.name,
            .reps = 100,
            .bytes = s.bytes,
            .make = [s](ttnn::MeshDevice& dev) -> Case {
                constexpr std::uint32_t kStreamW = 2048;
                constexpr std::uint32_t kTotalW = 8192;
                const auto info = dense_stream_device_info(dev);
                const auto ds_plan = plan_dense_stream(kStreamW, kStreamW, info);
                const auto y_mc = output_l1_memory_config(ds_plan);
                const auto post_mc = gr_write_norm_post_l1_memory_config(info);
                const auto xn_mc = gr_write_norm_xn_l1_memory_config(info, s.xn_layout);

                const Tensor res = zeros(dev, {R, kTotalW}, DataType::FLOAT32, Layout::TILE);
                const bool has_write = s.mode != GrWriteNormMode::NormOnly;
                const bool has_norm = s.mode != GrWriteNormMode::WriteOnly;
                const bool has_combine = s.mode == GrWriteNormMode::WriteNormFfnCombine;

                const std::optional<Tensor> y =
                    has_write ? std::make_optional(zeros(dev, {R, kStreamW}, DataType::FLOAT32, Layout::TILE, y_mc))
                              : std::nullopt;
                const std::optional<Tensor> shared_y =
                    has_combine ? std::make_optional(zeros(dev, {R, kStreamW}, DataType::FLOAT32, Layout::TILE, y_mc))
                                : std::nullopt;
                const std::optional<Tensor> post =
                    has_write ? std::make_optional(zeros(dev, {128U, 32U}, DataType::FLOAT32, Layout::TILE, post_mc))
                              : std::nullopt;
                const std::optional<Tensor> norm_w =
                    has_norm ? std::make_optional(zeros(dev, {R, kTotalW}, DataType::BFLOAT16, Layout::TILE))
                             : std::nullopt;
                const std::optional<Tensor> res_out =
                    has_write ? std::make_optional(zeros(dev, {R, kTotalW}, DataType::FLOAT32, Layout::TILE))
                              : std::nullopt;
                const std::optional<Tensor> xn_out =
                    has_norm ? std::make_optional(zeros(dev, {R, kTotalW}, DataType::FLOAT32, Layout::TILE, xn_mc))
                             : std::nullopt;

                const tt::tt_metal::TensorSpec lr_spec(
                    ttnn::Shape({1}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                const Tensor live_rows = Tensor::from_vector(std::vector<std::uint32_t>{1U}, lr_spec, &dev);
                const GrWriteNormConfig cfg{.mode = s.mode, .eps = 1e-6f, .zero_centred = true};
                return {.run = [=] { gr_write_norm(res, y, shared_y, post, norm_w, res_out, xn_out, cfg, live_rows); }};
            },
        });
    }
}

void add_gr_read(Table& t) {
    using ttiom::ops::dense_stream_device_info;
    using ttiom::ops::DenseStreamConfig;
    using ttiom::ops::DenseStreamLayout;
    using ttiom::ops::DenseStreamPlacement;
    using ttiom::ops::gr_down_post_l1_memory_config;
    using ttiom::ops::gr_down_weight_memory_config;
    using ttiom::ops::gr_read;
    using ttiom::ops::gr_up_mix_output_l1_memory_config;
    using ttiom::ops::gr_write_norm_xn_l1_memory_config;
    using ttiom::ops::GrReadConfig;
    using ttiom::ops::GrReadGrid;
    using ttiom::ops::GrReadWriteArgs;
    using ttiom::ops::GrReadWriteMode;
    using ttiom::ops::GrWriteNormXnLayout;
    using ttiom::ops::plan_dense_stream;
    using ttiom::ops::weight_memory_config;
    using ttiom::ops::WeightFormat;

    struct Spec {
        std::string name;
        DataType w_dt;
        WeightFormat wf;
        MathFidelity fid;
        std::uint32_t m_live;
        GrReadWriteMode write_mode = GrReadWriteMode::None;
        bool res_l1 = false;
        GrReadGrid grid = GrReadGrid::Direct16c;
    };

    const std::vector<Spec> specs = {
        {"gr_read/bfp8_l1", DataType::BFLOAT8_B, WeightFormat::Bfp8B, MathFidelity::HiFi2, 1U},
        {"gr_read/bf16_l1", DataType::BFLOAT16, WeightFormat::Bf16, MathFidelity::HiFi4, 1U},
        {"gr_read/bfp8_l1_m4", DataType::BFLOAT8_B, WeightFormat::Bfp8B, MathFidelity::HiFi2, 4U},
        {"gr_read/bfp8_64c",
         DataType::BFLOAT8_B,
         WeightFormat::Bfp8B,
         MathFidelity::HiFi2,
         1U,
         GrReadWriteMode::None,
         false,
         GrReadGrid::Grid64c},
        {"gr_read/bf16_64c",
         DataType::BFLOAT16,
         WeightFormat::Bf16,
         MathFidelity::HiFi4,
         1U,
         GrReadWriteMode::None,
         false,
         GrReadGrid::Grid64c},
        {"gr_read/write_norm_bfp8_64c",
         DataType::BFLOAT8_B,
         WeightFormat::Bfp8B,
         MathFidelity::HiFi2,
         1U,
         GrReadWriteMode::WriteNorm,
         false,
         GrReadGrid::Grid64c},
        {"gr_read/write_norm_bfp8_64c_res_l1",
         DataType::BFLOAT8_B,
         WeightFormat::Bfp8B,
         MathFidelity::HiFi2,
         1U,
         GrReadWriteMode::WriteNorm,
         true,
         GrReadGrid::Grid64c},
        {"gr_read/write_norm_ffn_bfp8_64c",
         DataType::BFLOAT8_B,
         WeightFormat::Bfp8B,
         MathFidelity::HiFi2,
         1U,
         GrReadWriteMode::WriteNormFfnCombine,
         false,
         GrReadGrid::Grid64c},
        {"gr_read/write_norm_ffn_bfp8_64c_res_l1",
         DataType::BFLOAT8_B,
         WeightFormat::Bfp8B,
         MathFidelity::HiFi2,
         1U,
         GrReadWriteMode::WriteNormFfnCombine,
         true,
         GrReadGrid::Grid64c},
        {"gr_read/write_norm_bfp8_64c_m4",
         DataType::BFLOAT8_B,
         WeightFormat::Bfp8B,
         MathFidelity::HiFi2,
         4U,
         GrReadWriteMode::WriteNorm,
         true,
         GrReadGrid::Grid64c},
        {"gr_read/write_norm_bf16_64c",
         DataType::BFLOAT16,
         WeightFormat::Bf16,
         MathFidelity::HiFi4,
         1U,
         GrReadWriteMode::WriteNorm,
         true,
         GrReadGrid::Grid64c},
    };

    for (const auto& s : specs) {
        constexpr std::uint32_t K_DOWN = 8192;
        constexpr std::uint32_t N_DOWN = 288;
        constexpr std::uint32_t K_UP = 256;
        constexpr std::uint32_t N_UP = 8192;
        constexpr std::uint32_t OUT_W = 2048;
        const double bpe = (s.w_dt == DataType::BFLOAT8_B) ? 1.0625 : 2.0;
        const double bytes = bpe * (static_cast<double>(K_DOWN) * N_DOWN + static_cast<double>(K_UP) * N_UP);
        t.push_back(Bench{
            .name = s.name,
            .reps = 60,
            .bytes = bytes,
            .make = [s, bytes](ttnn::MeshDevice& dev) -> Case {
                const auto info = dense_stream_device_info(dev);
                const auto wd_mc = gr_down_weight_memory_config(K_DOWN, N_DOWN, s.w_dt, dev);
                DenseStreamConfig ds_cfg;
                ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
                ds_cfg.placement = DenseStreamPlacement::Direct16c;
                ds_cfg.fidelity = s.fid;
                ds_cfg.weight_format = s.wf;
                const auto ds_plan =
                    plan_dense_stream(K_UP, N_UP, info, ds_cfg, DataType::FLOAT32, s.w_dt, DataType::FLOAT32);
                const auto wu_mc = weight_memory_config(ds_plan, dev);

                const std::uint32_t copies = capped_copies(dev, 80U, bytes);
                std::vector<Tensor> w_downs;
                std::vector<Tensor> w_ups;
                w_downs.reserve(copies);
                w_ups.reserve(copies);
                for (std::uint32_t c = 0; c < copies; ++c) {
                    w_downs.push_back(zeros(dev, {N_DOWN, K_DOWN}, s.w_dt, Layout::TILE, wd_mc));
                    w_ups.push_back(
                        zeros(dev, {ds_plan.nt_per_bank * 32U, ds_plan.banks * K_UP}, s.w_dt, Layout::TILE, wu_mc));
                }

                const GrWriteNormXnLayout xn_layout =
                    s.grid == GrReadGrid::Grid64c ? GrWriteNormXnLayout::Sharded64c : GrWriteNormXnLayout::Sharded16c;
                const Tensor xn = zeros(
                    dev,
                    {R, K_DOWN},
                    DataType::FLOAT32,
                    Layout::TILE,
                    gr_write_norm_xn_l1_memory_config(info, xn_layout));
                const std::optional<Tensor> post_out =
                    zeros(dev, {128U, 32U}, DataType::FLOAT32, Layout::TILE, gr_down_post_l1_memory_config(info));
                const std::optional<Tensor> x_bf16 = zeros(
                    dev,
                    {R, OUT_W},
                    DataType::BFLOAT16,
                    Layout::TILE,
                    gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
                const tt::tt_metal::TensorSpec lr_spec(
                    ttnn::Shape({1}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32,
                        tt::tt_metal::PageConfig(Layout::ROW_MAJOR),
                        MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::L1)));
                const Tensor live_rows = Tensor::from_vector(std::vector<std::uint32_t>{s.m_live}, lr_spec, &dev);
                GrReadConfig cfg;
                cfg.emit_inject = true;
                cfg.emit_bf16 = true;
                cfg.emit_fp32 = false;
                cfg.mirror_dram = false;
                cfg.fidelity = s.fid;
                cfg.down_weight_format = s.wf;
                cfg.up_weight_format = s.wf;
                cfg.write_mode = s.write_mode;
                cfg.eps = 1e-6f;
                cfg.zero_centred = true;
                cfg.grid = s.grid;
                std::optional<GrReadWriteArgs> wn_args;
                if (s.write_mode != GrReadWriteMode::None) {
                    const MemoryConfig res_mc =
                        s.res_l1 ? gr_write_norm_xn_l1_memory_config(info, xn_layout) : MemoryConfig{};
                    const MemoryConfig y_mc = gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32);
                    const Tensor res = zeros(dev, {R, K_DOWN}, DataType::FLOAT32, Layout::TILE, res_mc);
                    const Tensor res_out = zeros(dev, {R, K_DOWN}, DataType::FLOAT32, Layout::TILE, res_mc);
                    const Tensor y = zeros(dev, {R, OUT_W}, DataType::FLOAT32, Layout::TILE, y_mc);
                    std::optional<Tensor> sh;
                    if (s.write_mode == GrReadWriteMode::WriteNormFfnCombine) {
                        sh = zeros(dev, {R, OUT_W}, DataType::FLOAT32, Layout::TILE, y_mc);
                    }
                    const Tensor post_in =
                        zeros(dev, {128U, 32U}, DataType::FLOAT32, Layout::TILE, gr_down_post_l1_memory_config(info));
                    const Tensor norm_w = zeros(dev, {R, K_DOWN}, DataType::BFLOAT16, Layout::TILE);
                    wn_args = GrReadWriteArgs{
                        .residual = res,
                        .y = y,
                        .shared_y = sh,
                        .post_in = post_in,
                        .norm_w = norm_w,
                        .residual_out = res_out};
                }
                const auto cursor = std::make_shared<std::size_t>(0);
                return {.run = [=] {
                    const std::size_t idx = (*cursor)++ % copies;
                    gr_read(
                        xn,
                        w_downs[idx],
                        w_ups[idx],
                        post_out,
                        x_bf16,
                        std::nullopt,
                        std::nullopt,
                        cfg,
                        live_rows,
                        std::nullopt,
                        std::nullopt,
                        wn_args);
                }};
            },
        });
    }
}

void add_engram_add(Table& t) {
    using ttiom::ops::block_norm;
    using ttiom::ops::engram_add;
    using ttiom::ops::EngramAddConfig;
    using ttiom::ops::EngramAddTables;
    using ttiom::ops::skip_row;
    using ttiom::ops::write_rows;

    constexpr std::uint32_t kStreams = 4;
    constexpr std::uint32_t kWidth = 2048;
    constexpr std::uint32_t kWide = kStreams * kWidth;
    constexpr std::uint32_t kTaps = 4;
    constexpr std::uint32_t kSlots = 9;

    struct Spec {
        std::string name;
        bool fused;
        std::uint32_t m_live;  // 0 = no live_rows_table (full R=32)
        double bytes;
    };

    // DRAM traffic at M_live = 1: key (32 KiB) + streams r/w (64 KiB) + value (8 KiB) +
    // 3x norm_w (3 * 144 KiB) + conv_w (160 KiB) + history r/w (4 * 32 KiB = 128 KiB).
    const std::vector<Spec> specs = {
        {"engram_add/unfused-m1", false, 1, 824.0 * 1024.0},
        {"engram_add/fused-m1", true, 1, 824.0 * 1024.0},
        {"engram_add/fused-m4", true, 4, 1200.0 * 1024.0},
        {"engram_add/unfused-r32", false, 0, 5600.0 * 1024.0},
        {"engram_add/fused-r32", true, 0, 5600.0 * 1024.0},
    };

    for (const auto& s : specs) {
        t.push_back(Bench{
            .name = s.name,
            .reps = 100,
            .bytes = s.bytes,
            .make = [s](ttnn::MeshDevice& dev) -> Case {
                const Tensor key = zeros(dev, {R, kWide}, DataType::FLOAT32, Layout::TILE);
                const Tensor val = zeros(dev, {R, kWidth}, DataType::FLOAT32, Layout::TILE);
                const Tensor streams = zeros(dev, {R, kWide}, DataType::FLOAT32, Layout::TILE);
                const Tensor wk = zeros(dev, {1U, kWide}, DataType::BFLOAT16, Layout::TILE);
                const Tensor wq = zeros(dev, {1U, kWide}, DataType::BFLOAT16, Layout::TILE);
                const Tensor wc = zeros(dev, {1U, kWide}, DataType::BFLOAT16, Layout::TILE);
                const Tensor cw = zeros(dev, {kTaps, kWide}, DataType::BFLOAT16, Layout::TILE);
                const Tensor history = zeros(dev, {kSlots, kWide}, DataType::FLOAT32, Layout::ROW_MAJOR);

                auto make_u32 = [&](const std::vector<std::uint32_t>& v) {
                    const tt::tt_metal::TensorSpec sp(
                        ttnn::Shape({static_cast<std::uint32_t>(v.size())}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                    return Tensor::from_vector(v, sp, &dev);
                };

                // Representative decode/batched tables: row 0..active-1 read 3 history slots & write 1 slot.
                const std::uint32_t active = (s.m_live > 0) ? s.m_live : R;
                std::array<std::vector<std::uint32_t>, 3> tap_v;
                std::array<std::vector<std::uint32_t>, 3> hist_v;
                for (int j = 0; j < 3; ++j) {
                    tap_v[static_cast<std::size_t>(j)].assign(R, skip_row);
                    hist_v[static_cast<std::size_t>(j)].assign(kSlots, skip_row);
                }
                std::vector<std::uint32_t> write_v(R, skip_row);
                for (std::uint32_t r = 0; r < active; ++r) {
                    for (int j = 1; j <= 3; ++j) {
                        const int src = static_cast<int>(r) - 3 * j;
                        if (src >= 0) {
                            tap_v[static_cast<std::size_t>(j - 1)][static_cast<std::size_t>(src)] = r;
                        } else {
                            const std::uint32_t slot = static_cast<std::uint32_t>((src % 9 + 9) % 9);
                            hist_v[static_cast<std::size_t>(j - 1)][slot] = r;
                        }
                    }
                    if (r + kSlots >= active) {
                        write_v[r] = r % kSlots;
                    }
                }
                const EngramAddTables tables{
                    .tap = {make_u32(tap_v[0]), make_u32(tap_v[1]), make_u32(tap_v[2])},
                    .hist = {make_u32(hist_v[0]), make_u32(hist_v[1]), make_u32(hist_v[2])},
                    .write = make_u32(write_v),
                };

                if (s.fused) {
                    const std::optional<Tensor> live_rows =
                        (s.m_live > 0) ? std::make_optional(make_u32({s.m_live})) : std::nullopt;
                    const EngramAddConfig cfg{.eps = 1e-6f, .zero_centred = true};
                    return {
                        .run = [=] { engram_add(key, val, streams, wk, wq, wc, cw, history, tables, cfg, live_rows); }};
                }

                // Unfused composite chain matching src/model/dense/engram_add.cpp:124-177.
                const Tensor X = zeros(dev, {R, kWide}, DataType::FLOAT32, Layout::TILE);
                const Tensor A = zeros(dev, {R, kWide}, DataType::FLOAT32, Layout::TILE);
                const Tensor C = zeros(dev, {R, kWide}, DataType::FLOAT32, Layout::TILE);
                const Tensor tap = zeros(dev, {R, kWide}, DataType::FLOAT32, Layout::ROW_MAJOR);
                const Tensor gate = ttnn::zeros(
                    ttnn::Shape({1, kStreams, R, 1}), DataType::FLOAT32, Layout::TILE, std::ref(dev), MemoryConfig{});
                const std::array<Tensor, kTaps> cw_rows = {
                    zeros(dev, {1U, kWide}, DataType::FLOAT32, Layout::TILE),
                    zeros(dev, {1U, kWide}, DataType::FLOAT32, Layout::TILE),
                    zeros(dev, {1U, kWide}, DataType::FLOAT32, Layout::TILE),
                    zeros(dev, {1U, kWide}, DataType::FLOAT32, Layout::TILE),
                };
                return {.run = [=] {
                    block_norm(key, wk, 1e-6f, A, kWidth, true);
                    block_norm(streams, wq, 1e-6f, X, kWidth, true);
                    ttnn::multiply(A, X, std::nullopt, std::nullopt, A);
                    const ttnn::Shape four({1, kStreams, R, kWidth});
                    {
                        const Tensor d = ttnn::transpose(
                            ttnn::sum(ttnn::transpose(ttiom::dense::page_view(A, four), -2, -1), -2, true), -2, -1);
                        ttnn::multiply(
                            d, 1.0f / std::sqrt(static_cast<float>(kWidth)), std::nullopt, std::nullopt, gate);
                        ttnn::abs(gate, std::nullopt, d);
                        ttnn::relu_min(d, 1e-6f, std::nullopt, d);
                        ttnn::sqrt(d, false, std::nullopt, d);
                        ttnn::sign(gate, std::nullopt, gate);
                        ttnn::multiply(gate, d, std::nullopt, std::nullopt, gate);
                        ttnn::sigmoid(
                            gate,
                            static_cast<int>(ttnn::operations::unary::VecMode::RC),
                            ttnn::operations::unary::SigmoidMode::ACCURATE,
                            std::nullopt,
                            gate);
                    }
                    ttnn::multiply(
                        ttiom::dense::page_view(val, ttnn::Shape({1, 1, R, kWidth})),
                        gate,
                        std::nullopt,
                        std::nullopt,
                        ttiom::dense::page_view(X, four));
                    block_norm(X, wc, 1e-6f, A, kWidth, true);
                    const Tensor n = ttnn::untilize(A);
                    ttnn::multiply(A, cw_rows[3], std::nullopt, std::nullopt, C);
                    for (int j = 1; j < static_cast<int>(kTaps); ++j) {
                        write_rows(n, tables.tap[static_cast<std::size_t>(j - 1)], tap, 0);
                        write_rows(history, tables.hist[static_cast<std::size_t>(j - 1)], tap, 0);
                        const Tensor t_tile = ttnn::tilize_with_zero_padding(tap);
                        ttnn::multiply(
                            t_tile,
                            cw_rows[static_cast<std::size_t>(kTaps - 1 - j)],
                            std::nullopt,
                            std::nullopt,
                            t_tile);
                        ttnn::add(C, t_tile, std::nullopt, std::nullopt, C);
                    }
                    write_rows(n, tables.write, history, 0);
                    ttnn::silu(C, std::nullopt, C);
                    ttnn::add(X, C, std::nullopt, std::nullopt, C);
                    ttnn::add(streams, C, std::nullopt, std::nullopt, streams);
                }};
            },
        });
    }
}

void add_gdn_proj(Table& t) {
    using ttiom::dense::ds::Linear;
    using ttiom::ops::dense_stream_device_info;
    using ttiom::ops::DenseStreamConfig;
    using ttiom::ops::DenseStreamLayout;
    using ttiom::ops::gdn_proj;
    using ttiom::ops::GdnProjBlock;
    using ttiom::ops::plan_dense_stream;

    constexpr std::uint32_t K = 2048;
    constexpr std::uint32_t N_QKV = 8192;
    constexpr std::uint32_t N_Z = 4096;
    constexpr std::uint32_t N_HEAD = 32;
    constexpr std::uint32_t kLayers = 30;
    constexpr int kReps = 30;

    // Useful weight bytes per layer (unpadded): qkv + z + a + b.
    constexpr double kBf16Bytes =
        (double(K) * N_QKV + double(K) * N_Z + 2.0 * double(K) * N_HEAD) * 2.0;  // 50,593,792 B (50.6 MB)
    constexpr double kBfp8Bytes =
        (double(K / 32) * (N_QKV / 32) + double(K / 32) * (N_Z / 32)) * 1088.0 + 2.0 * double(K) * N_HEAD * 2.0;

    auto diff_bits_bf16 = [](const Tensor& a, const Tensor& b) -> std::size_t {
        const auto va = ttnn::to_layout(a, Layout::ROW_MAJOR).to_vector<bfloat16>();
        const auto vb = ttnn::to_layout(b, Layout::ROW_MAJOR).to_vector<bfloat16>();
        std::size_t n = 0;
        for (std::size_t i = 0; i < va.size(); ++i) {
            std::uint16_t ba = 0, bb = 0;
            std::memcpy(&ba, &va[i], 2);
            std::memcpy(&bb, &vb[i], 2);
            if (ba != bb) {
                ++n;
            }
        }
        return n;
    };
    auto diff_bits_fp32 = [](const Tensor& a, const Tensor& b) -> std::size_t {
        const auto va = ttnn::to_layout(a, Layout::ROW_MAJOR).to_vector<float>();
        const auto vb = ttnn::to_layout(b, Layout::ROW_MAJOR).to_vector<float>();
        std::size_t n = 0;
        for (std::size_t i = 0; i < va.size(); ++i) {
            std::uint32_t ba = 0, bb = 0;
            std::memcpy(&ba, &va[i], 4);
            std::memcpy(&bb, &vb[i], 4);
            if (ba != bb) {
                ++n;
            }
        }
        return n;
    };

    // 1. gdn_proj/today-3calls: interleaved qkv + ds::Linear z + merged ab_w.
    t.push_back(Bench{
        .name = "gdn_proj/today-3calls",
        .reps = kReps,
        .bytes = kBf16Bytes,
        .make = [](ttnn::MeshDevice& dev) -> Case {
            const std::uint32_t banks = dev.allocator()->get_num_banks(BufferType::DRAM);
            const std::uint32_t n_ab = (banks + 1) * N_HEAD;
            const auto df = ds::device_facts(dev);
            const auto zp = ds::plan(K, N_Z, 2, 1, df, DataType::BFLOAT16);
            const auto z_mc = ds::weight_memory_config(zp, dev);
            const auto mm_cfg = ttiom::dense::matmul_config(MathFidelity::HiFi4);
            const auto z_lin = std::make_shared<Linear>(dev, zp, R, MathFidelity::HiFi4, DataType::BFLOAT16);

            const std::uint32_t copies = capped_copies(dev, kLayers, kBf16Bytes);
            std::vector<Tensor> w_qkv, w_z, w_ab;
            w_qkv.reserve(copies);
            w_z.reserve(copies);
            w_ab.reserve(copies);
            for (std::uint32_t i = 0; i < copies; ++i) {
                w_qkv.push_back(zeros(dev, {K, N_QKV}, DataType::BFLOAT16));
                w_z.push_back(zeros(dev, {K, N_Z}, DataType::BFLOAT16, Layout::TILE, z_mc));
                w_ab.push_back(zeros(dev, {K, n_ab}, DataType::BFLOAT16));
            }
            const Tensor x = rnd(dev, {R, K}, DataType::BFLOAT16);
            const Tensor o_qkv = zeros(dev, {R, N_QKV}, DataType::BFLOAT16);
            const Tensor o_z = zeros(dev, {R, N_Z}, DataType::BFLOAT16);
            const Tensor o_ab = zeros(dev, {R, n_ab}, DataType::FLOAT32);
            const auto cursor = std::make_shared<std::size_t>(0);
            return {.run = [=] {
                (void)o_ab;
                const std::size_t idx = (*cursor)++ % copies;
                ttnn::matmul(
                    x,
                    w_qkv[idx],
                    false,
                    false,
                    std::nullopt,
                    DataType::BFLOAT16,
                    std::nullopt,
                    std::nullopt,
                    mm_cfg,
                    std::nullopt,
                    std::nullopt,
                    o_qkv);
                z_lin->run(x, w_z[idx], o_z);
                ttnn::matmul(
                    x,
                    w_ab[idx],
                    false,
                    false,
                    std::nullopt,
                    DataType::FLOAT32,
                    std::nullopt,
                    std::nullopt,
                    mm_cfg,
                    std::nullopt,
                    std::nullopt,
                    o_ab);
            }};
        },
    });

    // 2. gdn_proj/today-ds-qkv: ds::Linear qkv + ds::Linear z + merged ab_w.
    t.push_back(Bench{
        .name = "gdn_proj/today-ds-qkv",
        .reps = kReps,
        .bytes = kBf16Bytes,
        .make = [](ttnn::MeshDevice& dev) -> Case {
            const std::uint32_t banks = dev.allocator()->get_num_banks(BufferType::DRAM);
            const std::uint32_t n_ab = (banks + 1) * N_HEAD;
            const auto df = ds::device_facts(dev);
            const auto qp = ds::plan(K, N_QKV, 2, 1, df, DataType::BFLOAT16);
            const auto zp = ds::plan(K, N_Z, 2, 1, df, DataType::BFLOAT16);
            const auto q_mc = ds::weight_memory_config(qp, dev);
            const auto z_mc = ds::weight_memory_config(zp, dev);
            const auto mm_cfg = ttiom::dense::matmul_config(MathFidelity::HiFi4);
            const auto q_lin = std::make_shared<Linear>(dev, qp, R, MathFidelity::HiFi4, DataType::BFLOAT16);
            const auto z_lin = std::make_shared<Linear>(dev, zp, R, MathFidelity::HiFi4, DataType::BFLOAT16);

            const std::uint32_t copies = capped_copies(dev, kLayers, kBf16Bytes);
            std::vector<Tensor> w_qkv, w_z, w_ab;
            w_qkv.reserve(copies);
            w_z.reserve(copies);
            w_ab.reserve(copies);
            for (std::uint32_t i = 0; i < copies; ++i) {
                w_qkv.push_back(zeros(dev, {K, N_QKV}, DataType::BFLOAT16, Layout::TILE, q_mc));
                w_z.push_back(zeros(dev, {K, N_Z}, DataType::BFLOAT16, Layout::TILE, z_mc));
                w_ab.push_back(zeros(dev, {K, n_ab}, DataType::BFLOAT16));
            }
            const Tensor x = rnd(dev, {R, K}, DataType::BFLOAT16);
            const Tensor o_qkv = zeros(dev, {R, N_QKV}, DataType::BFLOAT16);
            const Tensor o_z = zeros(dev, {R, N_Z}, DataType::BFLOAT16);
            const Tensor o_ab = zeros(dev, {R, n_ab}, DataType::FLOAT32);
            const auto cursor = std::make_shared<std::size_t>(0);
            return {.run = [=] {
                (void)o_ab;
                const std::size_t idx = (*cursor)++ % copies;
                q_lin->run(x, w_qkv[idx], o_qkv);
                z_lin->run(x, w_z[idx], o_z);
                ttnn::matmul(
                    x,
                    w_ab[idx],
                    false,
                    false,
                    std::nullopt,
                    DataType::FLOAT32,
                    std::nullopt,
                    std::nullopt,
                    mm_cfg,
                    std::nullopt,
                    std::nullopt,
                    o_ab);
            }};
        },
    });

    // 3. Fused variants: exact, exact-m1, exact-bfp8, bw4..bw64, l1out.
    struct FusedSpec {
        std::string name;
        DataType qz_dt;
        std::uint32_t qz_bw;
        std::uint32_t m_live;
        bool l1_out;
        bool check_diff;
    };
    const std::vector<FusedSpec> fused_specs = {
        {"gdn_proj/fused-exact", DataType::BFLOAT16, 0, 32, false, true},
        {"gdn_proj/fused-exact-m1", DataType::BFLOAT16, 0, 1, false, false},
        {"gdn_proj/fused-exact-bfp8", DataType::BFLOAT8_B, 0, 32, false, false},
        {"gdn_proj/fused-bw4", DataType::BFLOAT16, 4, 32, false, true},
        {"gdn_proj/fused-bw8", DataType::BFLOAT16, 8, 32, false, true},
        {"gdn_proj/fused-bw16", DataType::BFLOAT16, 16, 32, false, true},
        {"gdn_proj/fused-bw32", DataType::BFLOAT16, 32, 32, false, true},
        {"gdn_proj/fused-bw64", DataType::BFLOAT16, 64, 32, false, true},
        {"gdn_proj/fused-l1out", DataType::BFLOAT16, 0, 1, true, false},
    };

    for (const auto& s : fused_specs) {
        const double bytes = (s.qz_dt == DataType::BFLOAT8_B) ? kBfp8Bytes : kBf16Bytes;
        t.push_back(Bench{
            .name = s.name,
            .reps = kReps,
            .bytes = bytes,
            .make = [s, bytes, diff_bits_bf16, diff_bits_fp32](ttnn::MeshDevice& dev) -> Case {
                const std::uint32_t banks = dev.allocator()->get_num_banks(BufferType::DRAM);
                const std::uint32_t n_ab = (banks + 1) * N_HEAD;
                const auto df = ds::device_facts(dev);
                const auto qp = ds::plan(K, N_QKV, 2, 1, df, DataType::BFLOAT16, s.qz_dt);
                const auto zp = ds::plan(K, N_Z, 2, 1, df, DataType::BFLOAT16, s.qz_dt);
                const auto q_mc = ds::weight_memory_config(qp, dev);
                const auto z_mc = ds::weight_memory_config(zp, dev);
                const MemoryConfig out_mc = s.l1_out ? ttnn::L1_MEMORY_CONFIG : MemoryConfig{};

                const std::uint32_t copies = capped_copies(dev, kLayers, bytes);
                std::vector<Tensor> w_qkv, w_z, w_ab;
                w_qkv.reserve(copies);
                w_z.reserve(copies);
                w_ab.reserve(copies);
                for (std::uint32_t i = 0; i < copies; ++i) {
                    if (i == 0 && s.check_diff) {
                        w_qkv.push_back(ttnn::to_memory_config(rnd(dev, {K, N_QKV}, s.qz_dt), q_mc));
                        w_z.push_back(ttnn::to_memory_config(rnd(dev, {K, N_Z}, s.qz_dt), z_mc));
                        w_ab.push_back(rnd(dev, {K, n_ab}, DataType::BFLOAT16));
                    } else {
                        w_qkv.push_back(zeros(dev, {K, N_QKV}, s.qz_dt, Layout::TILE, q_mc));
                        w_z.push_back(zeros(dev, {K, N_Z}, s.qz_dt, Layout::TILE, z_mc));
                        w_ab.push_back(zeros(dev, {K, n_ab}, DataType::BFLOAT16));
                    }
                }
                const Tensor x = rnd(dev, {R, K}, DataType::BFLOAT16);
                const Tensor o_qkv = zeros(dev, {R, N_QKV}, DataType::BFLOAT16, Layout::TILE, out_mc);
                const Tensor o_z = zeros(dev, {R, N_Z}, DataType::BFLOAT16, Layout::TILE, out_mc);
                const Tensor o_ab = zeros(dev, {R, n_ab}, DataType::FLOAT32, Layout::TILE, out_mc);
                const Tensor o_a = s.l1_out ? zeros(dev, {R, N_HEAD}, DataType::FLOAT32, Layout::TILE, out_mc)
                                            : ttiom::dense::page_view(o_ab, ttnn::Shape({1, 1, R, N_HEAD}), 0);
                const Tensor o_b = s.l1_out ? zeros(dev, {R, N_HEAD}, DataType::FLOAT32, Layout::TILE, out_mc)
                                            : ttiom::dense::page_view(o_ab, ttnn::Shape({1, 1, R, N_HEAD}), banks);

                const auto cursor = std::make_shared<std::size_t>(0);
                Case cs;
                cs.run = [=] {
                    (void)o_ab;
                    const std::size_t idx = (*cursor)++ % copies;
                    const std::array<GdnProjBlock, 4> blks = {{
                        {w_qkv[idx], 0, N_QKV / 32, o_qkv, s.qz_bw},
                        {w_z[idx], 0, N_Z / 32, o_z, s.qz_bw},
                        {w_ab[idx], 0, 1, o_a, 0},
                        {w_ab[idx], banks, 1, o_b, 0},
                    }};
                    gdn_proj(x, blks, MathFidelity::HiFi4, s.m_live);
                };
                if (s.check_diff) {
                    const Tensor ref_qkv = zeros(dev, {R, N_QKV}, DataType::BFLOAT16);
                    const Tensor ref_z = zeros(dev, {R, N_Z}, DataType::BFLOAT16);
                    const Tensor ref_ab = zeros(dev, {R, n_ab}, DataType::FLOAT32);
                    const Tensor ref_a = ttiom::dense::page_view(ref_ab, ttnn::Shape({1, 1, R, N_HEAD}), 0);
                    const Tensor ref_b = ttiom::dense::page_view(ref_ab, ttnn::Shape({1, 1, R, N_HEAD}), banks);
                    Linear(dev, qp, R, MathFidelity::HiFi4, DataType::BFLOAT16).run(x, w_qkv[0], ref_qkv);
                    Linear(dev, zp, R, MathFidelity::HiFi4, DataType::BFLOAT16).run(x, w_z[0], ref_z);
                    ttnn::matmul(
                        x,
                        w_ab[0],
                        false,
                        false,
                        std::nullopt,
                        DataType::FLOAT32,
                        std::nullopt,
                        std::nullopt,
                        ttiom::dense::matmul_config(MathFidelity::HiFi4),
                        std::nullopt,
                        std::nullopt,
                        ref_ab);
                    cs.against = "today-ds-qkv";
                    cs.differing = [=]() -> std::size_t {
                        (void)o_ab;
                        (void)ref_ab;
                        const std::array<GdnProjBlock, 4> blks = {{
                            {w_qkv[0], 0, N_QKV / 32, o_qkv, s.qz_bw},
                            {w_z[0], 0, N_Z / 32, o_z, s.qz_bw},
                            {w_ab[0], 0, 1, o_a, 0},
                            {w_ab[0], banks, 1, o_b, 0},
                        }};
                        gdn_proj(x, blks, MathFidelity::HiFi4, s.m_live);
                        return diff_bits_bf16(o_qkv, ref_qkv) + diff_bits_bf16(o_z, ref_z) +
                               diff_bits_fp32(o_a, ref_a) + diff_bits_fp32(o_b, ref_b);
                    };
                }
                return cs;
            },
        });
    }

    struct Q8Mode {
        std::string name;
        unsigned live;
        bool l1;
    };
    constexpr double q8_bytes = double(K / 32) * ((N_QKV + N_Z) / 32) * (1088 + 64) + 2.0 * K * N_HEAD * 2;
    for (const auto& mode : std::vector<Q8Mode>{{"m1", 1, false}, {"full", 32, false}, {"l1", 1, true}}) {
        t.push_back(Bench{
            .name = "gdn_proj/q8-" + mode.name,
            .reps = kReps,
            .bytes = q8_bytes,
            .make = [mode](ttnn::MeshDevice& dev) -> Case {
                using namespace ttiom::ops;
                const auto info = dense_stream_device_info(dev);
                const auto banks = info.banks;
                const auto copies = capped_copies(dev, kLayers, q8_bytes);
                auto make_pairs = [&](unsigned n) {
                    auto plan = plan_q8_code_matmul(K, n, info);
                    auto w_mc = q8_code_weight_memory_config(plan, dev);
                    auto s_mc = q8_code_scale_memory_config(plan, dev);
                    auto nt = plan.geometry.nt_per_bank;
                    std::vector<std::pair<Tensor, Tensor>> pairs;
                    for (unsigned i = 0; i < copies; ++i) {
                        pairs.emplace_back(
                            zeros(dev, {nt * 32, banks * K}, DataType::BFLOAT8_B, Layout::TILE, w_mc),
                            zeros(dev, {nt, banks * K}, DataType::UINT16, Layout::ROW_MAJOR, s_mc));
                    }
                    return pairs;
                };
                auto q = make_pairs(N_QKV), z = make_pairs(N_Z);
                std::vector<Tensor> ab;
                for (unsigned i = 0; i < copies; ++i) {
                    ab.push_back(zeros(dev, {K, (banks + 1) * N_HEAD}, DataType::BFLOAT16));
                }
                auto mc = mode.l1 ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
                auto x = rnd(dev, {R, K}, DataType::BFLOAT16);
                if (mode.l1) {
                    x = ttnn::to_memory_config(x, mc);
                }
                // Start with nonzero outputs so a missing writer fails the zero-weight check.
                auto oq = rnd(dev, {R, N_QKV}, DataType::BFLOAT16);
                auto oz = rnd(dev, {R, N_Z}, DataType::BFLOAT16);
                if (mode.l1) {
                    oq = ttnn::to_memory_config(oq, mc);
                    oz = ttnn::to_memory_config(oz, mc);
                }
                auto oa = rnd(dev, {R, N_HEAD}, DataType::FLOAT32);
                auto ob = rnd(dev, {R, N_HEAD}, DataType::FLOAT32);
                auto cursor = std::make_shared<unsigned>(0);
                return {
                    .run =
                        [=] {
                            auto idx = (*cursor)++ % copies;
                            constexpr auto nm = GdnProjWeightLayout::BankLocalNMajor;
                            std::array<GdnProjBlock, 4> blocks = {
                                {{q[idx].first, 0, N_QKV / 32, oq, 0, WeightFormat::Q8Code, &q[idx].second, nm},
                                 {z[idx].first, 0, N_Z / 32, oz, 0, WeightFormat::Q8Code, &z[idx].second, nm},
                                 {ab[idx], 0, 1, oa, 0},
                                 {ab[idx], banks, 1, ob, 0}}};
                            gdn_proj(x, blocks, MathFidelity::HiFi4, mode.live);
                        },
                    .check =
                        [=] {
                            for (auto& tensor : {oq, oz, oa, ob}) {
                                auto vals = host_values(tensor);
                                for (unsigned i = 0; i < mode.live * tensor.logical_shape()[-1]; ++i) {
                                    if (vals[i] != 0) {
                                        return 1.0;
                                    }
                                }
                            }
                            return 0.0;
                        },
                    .against = "zero weights",
                    .bound = 0};
            }});
    }

    // 4. gdn_proj/fused-nmajor: BankLocalNMajor qkv + z + merged ab_w, m_live=1, bf16 HiFi4.
    t.push_back(Bench{
        .name = "gdn_proj/fused-nmajor",
        .reps = kReps,
        .bytes = kBf16Bytes,
        .make = [](ttnn::MeshDevice& dev) -> Case {
            const auto info = dense_stream_device_info(dev);
            const std::uint32_t banks = info.banks;
            const std::uint32_t n_ab = (banks + 1) * N_HEAD;
            DenseStreamConfig cfg;
            cfg.layout = DenseStreamLayout::BankLocalNMajor;
            const auto qp =
                plan_dense_stream(K, N_QKV, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
            const auto zp =
                plan_dense_stream(K, N_Z, info, cfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16);
            const auto q_mc = ttiom::ops::weight_memory_config(qp, dev);
            const auto z_mc = ttiom::ops::weight_memory_config(zp, dev);

            const std::uint32_t copies = capped_copies(dev, kLayers, kBf16Bytes);
            std::vector<Tensor> w_qkv, w_z, w_ab;
            w_qkv.reserve(copies);
            w_z.reserve(copies);
            w_ab.reserve(copies);
            for (std::uint32_t i = 0; i < copies; ++i) {
                w_qkv.push_back(zeros(dev, {qp.nt_per_bank * 32U, banks * K}, DataType::BFLOAT16, Layout::TILE, q_mc));
                w_z.push_back(zeros(dev, {zp.nt_per_bank * 32U, banks * K}, DataType::BFLOAT16, Layout::TILE, z_mc));
                w_ab.push_back(zeros(dev, {K, n_ab}, DataType::BFLOAT16));
            }
            const Tensor x = rnd(dev, {R, K}, DataType::BFLOAT16);
            const Tensor o_qkv = zeros(dev, {R, N_QKV}, DataType::BFLOAT16);
            const Tensor o_z = zeros(dev, {R, N_Z}, DataType::BFLOAT16);
            const Tensor o_ab = zeros(dev, {R, n_ab}, DataType::FLOAT32);
            const Tensor o_a = ttiom::dense::page_view(o_ab, ttnn::Shape({1, 1, R, N_HEAD}), 0);
            const Tensor o_b = ttiom::dense::page_view(o_ab, ttnn::Shape({1, 1, R, N_HEAD}), banks);
            const auto cursor = std::make_shared<std::size_t>(0);
            return {.run = [=] {
                (void)o_ab;
                const std::size_t idx = (*cursor)++ % copies;
                const std::array<GdnProjBlock, 4> blks = {{
                    {w_qkv[idx], 0, N_QKV / 32, o_qkv, 0},
                    {w_z[idx], 0, N_Z / 32, o_z, 0},
                    {w_ab[idx], 0, 1, o_a, 0},
                    {w_ab[idx], banks, 1, o_b, 0},
                }};
                gdn_proj(x, blks, MathFidelity::HiFi4, 1);
            }};
        },
    });

    // 5. gdn_proj/fused-nmajor-c3: BankLocalNMajor bfp8_b HiFi2 qkv + z + bf16 HiFi4 a + b, Direct16c L1 x, m_live=1.
    t.push_back(Bench{
        .name = "gdn_proj/fused-nmajor-c3",
        .reps = kReps,
        .bytes = kBfp8Bytes,
        .make = [](ttnn::MeshDevice& dev) -> Case {
            const auto info = dense_stream_device_info(dev);
            const std::uint32_t banks = info.banks;
            const std::uint32_t n_ab = (banks + 1) * N_HEAD;
            DenseStreamConfig cfg;
            cfg.layout = DenseStreamLayout::BankLocalNMajor;
            const auto qp =
                plan_dense_stream(K, N_QKV, info, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16);
            const auto zp =
                plan_dense_stream(K, N_Z, info, cfg, DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT16);
            const auto q_mc = ttiom::ops::weight_memory_config(qp, dev);
            const auto z_mc = ttiom::ops::weight_memory_config(zp, dev);

            const std::uint32_t copies = capped_copies(dev, kLayers, kBfp8Bytes);
            std::vector<Tensor> w_qkv, w_z, w_ab;
            w_qkv.reserve(copies);
            w_z.reserve(copies);
            w_ab.reserve(copies);
            for (std::uint32_t i = 0; i < copies; ++i) {
                w_qkv.push_back(zeros(dev, {qp.nt_per_bank * 32U, banks * K}, DataType::BFLOAT8_B, Layout::TILE, q_mc));
                w_z.push_back(zeros(dev, {zp.nt_per_bank * 32U, banks * K}, DataType::BFLOAT8_B, Layout::TILE, z_mc));
                w_ab.push_back(zeros(dev, {K, n_ab}, DataType::BFLOAT16));
            }
            const Tensor x = ttnn::to_memory_config(
                rnd(dev, {R, K}, DataType::BFLOAT16),
                ttiom::ops::gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16));
            const Tensor o_qkv = zeros(dev, {R, N_QKV}, DataType::BFLOAT16);
            const Tensor o_z = zeros(dev, {R, N_Z}, DataType::BFLOAT16);
            const Tensor o_ab = zeros(dev, {R, n_ab}, DataType::FLOAT32);
            const Tensor o_a = ttiom::dense::page_view(o_ab, ttnn::Shape({1, 1, R, N_HEAD}), 0);
            const Tensor o_b = ttiom::dense::page_view(o_ab, ttnn::Shape({1, 1, R, N_HEAD}), banks);
            const auto cursor = std::make_shared<std::size_t>(0);
            return {.run = [=] {
                (void)o_ab;
                const std::size_t idx = (*cursor)++ % copies;
                const std::array<GdnProjBlock, 4> blks = {{
                    {w_qkv[idx],
                     0,
                     N_QKV / 32,
                     o_qkv,
                     0,
                     ttiom::ops::WeightFormat::Bfp8B,
                     nullptr,
                     ttiom::ops::GdnProjWeightLayout::BankLocalNMajor,
                     MathFidelity::HiFi2},
                    {w_z[idx],
                     0,
                     N_Z / 32,
                     o_z,
                     0,
                     ttiom::ops::WeightFormat::Bfp8B,
                     nullptr,
                     ttiom::ops::GdnProjWeightLayout::BankLocalNMajor,
                     MathFidelity::HiFi2},
                    {w_ab[idx],
                     0,
                     1,
                     o_a,
                     0,
                     ttiom::ops::WeightFormat::Bf16,
                     nullptr,
                     ttiom::ops::GdnProjWeightLayout::Interleaved,
                     MathFidelity::HiFi4},
                    {w_ab[idx],
                     banks,
                     1,
                     o_b,
                     0,
                     ttiom::ops::WeightFormat::Bf16,
                     nullptr,
                     ttiom::ops::GdnProjWeightLayout::Interleaved,
                     MathFidelity::HiFi4},
                }};
                gdn_proj(x, blks, MathFidelity::HiFi4, 1);
            }};
        },
    });
}

void add_gr_site_deferred(Table& t) {
    using ttiom::ops::dense_stream_device_info;
    using ttiom::ops::gr_down_act_l1_memory_config;
    using ttiom::ops::gr_down_post_l1_memory_config;
    using ttiom::ops::gr_down_weight_memory_config;
    using ttiom::ops::gr_site_deferred;
    using ttiom::ops::gr_up_mix_output_l1_memory_config;
    using ttiom::ops::gr_write_norm_post_l1_memory_config;
    using ttiom::ops::gr_write_norm_xn_l1_memory_config;
    using ttiom::ops::GrSiteDeferredConfig;
    using ttiom::ops::GrSiteDeferredMode;
    using ttiom::ops::GrWriteNormXnLayout;

    struct GrSiteDeferredSpec {
        std::string name;
        GrSiteDeferredMode mode;
        bool emit_inject;
        DataType w_dt;
        MathFidelity fid;
        std::uint32_t occurrences;
        int reps;
    };

    auto w_bytes_fn = [](std::uint32_t K, std::uint32_t N, DataType w_dt) -> double {
        const double bpe = w_dt == DataType::BFLOAT4_B ? 0.5625 : (w_dt == DataType::BFLOAT8_B ? 1.0625 : 2.0);
        return bpe * static_cast<double>(K) * static_cast<double>(N);
    };

    const std::vector<GrSiteDeferredSpec> specs = {
        {"gr_site_deferred/write-norm-down-bf16-hifi4",
         GrSiteDeferredMode::WriteNormDown,
         true,
         DataType::BFLOAT16,
         MathFidelity::HiFi4,
         80,
         60},
        {"gr_site_deferred/ffn-combine-bf16-hifi4",
         GrSiteDeferredMode::WriteNormDownFfnCombine,
         true,
         DataType::BFLOAT16,
         MathFidelity::HiFi4,
         80,
         60},
        {"gr_site_deferred/norm-down-bf16-hifi4",
         GrSiteDeferredMode::NormDownOnly,
         true,
         DataType::BFLOAT16,
         MathFidelity::HiFi4,
         80,
         60},
        {"gr_site_deferred/final-256-bf16-hifi4",
         GrSiteDeferredMode::WriteNormDownFfnCombine,
         false,
         DataType::BFLOAT16,
         MathFidelity::HiFi4,
         80,
         60},
        {"gr_site_deferred/bfp8-hifi2",
         GrSiteDeferredMode::WriteNormDown,
         true,
         DataType::BFLOAT8_B,
         MathFidelity::HiFi2,
         80,
         60},
    };

    for (const auto& s : specs) {
        constexpr std::uint32_t K = 8192;
        constexpr std::uint32_t G = 2048;
        const std::uint32_t N = s.emit_inject ? 288U : 256U;
        const double bytes = w_bytes_fn(K, N, s.w_dt);
        t.push_back(Bench{
            .name = s.name,
            .reps = s.reps,
            .bytes = bytes,
            .make = [s, N, bytes](ttnn::MeshDevice& dev) -> Case {
                const auto info = dense_stream_device_info(dev);
                const auto w_mc = gr_down_weight_memory_config(K, N, s.w_dt, dev);
                const std::uint32_t copies = capped_copies(dev, s.occurrences, bytes);
                std::vector<Tensor> ws;
                ws.reserve(copies);
                for (std::uint32_t c = 0; c < copies; ++c) {
                    ws.push_back(zeros(dev, {N, K}, s.w_dt, Layout::TILE, w_mc));
                }
                const bool has_write = (s.mode != GrSiteDeferredMode::NormDownOnly);
                const bool has_combine = (s.mode == GrSiteDeferredMode::WriteNormDownFfnCombine);

                const Tensor res = zeros(dev, {R, K}, DataType::FLOAT32, Layout::TILE);
                const std::optional<Tensor> y = has_write
                                                    ? std::make_optional(zeros(
                                                          dev,
                                                          {R, G},
                                                          DataType::FLOAT32,
                                                          Layout::TILE,
                                                          gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32)))
                                                    : std::nullopt;
                const std::optional<Tensor> shared_y =
                    has_combine ? std::make_optional(zeros(
                                      dev,
                                      {R, G},
                                      DataType::FLOAT32,
                                      Layout::TILE,
                                      gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32)))
                                : std::nullopt;
                const std::optional<Tensor> post_in = has_write ? std::make_optional(zeros(
                                                                      dev,
                                                                      {128U, 32U},
                                                                      DataType::FLOAT32,
                                                                      Layout::TILE,
                                                                      gr_write_norm_post_l1_memory_config(info)))
                                                                : std::nullopt;
                const Tensor norm_w = zeros(dev, {R, K}, DataType::BFLOAT16, Layout::TILE);
                const std::optional<Tensor> res_out =
                    has_write ? std::make_optional(zeros(dev, {R, K}, DataType::FLOAT32, Layout::TILE)) : std::nullopt;
                const Tensor xn_out = zeros(
                    dev,
                    {R, K},
                    DataType::FLOAT32,
                    Layout::TILE,
                    gr_write_norm_xn_l1_memory_config(info, GrWriteNormXnLayout::Sharded16c));
                const Tensor act_out =
                    zeros(dev, {R, 256U}, DataType::FLOAT32, Layout::TILE, gr_down_act_l1_memory_config(info));
                const std::optional<Tensor> post_out =
                    s.emit_inject
                        ? std::make_optional(zeros(
                              dev, {128U, 32U}, DataType::FLOAT32, Layout::TILE, gr_down_post_l1_memory_config(info)))
                        : std::nullopt;
                const tt::tt_metal::TensorSpec lr_spec(
                    ttnn::Shape({1}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32,
                        tt::tt_metal::PageConfig(Layout::ROW_MAJOR),
                        MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::L1)));
                const Tensor live_rows = Tensor::from_vector(std::vector<std::uint32_t>{1U}, lr_spec, &dev);
                GrSiteDeferredConfig cfg;
                cfg.mode = s.mode;
                cfg.emit_inject = s.emit_inject;
                cfg.fidelity = s.fid;
                const auto cursor = std::make_shared<std::size_t>(0);
                return {.run = [=] {
                    const std::size_t idx = (*cursor)++ % ws.size();
                    gr_site_deferred(
                        res, y, shared_y, post_in, norm_w, ws[idx], res_out, xn_out, act_out, post_out, cfg, live_rows);
                }};
            },
        });
    }
}

// ---- head_topk: fused LM head with local argmax and top-k merge (OP-HEAD-TOPK) -------------------------------------

void add_head_topk(Table& t) {
    constexpr std::uint32_t K = 2048;
    constexpr std::uint32_t qvocab = 248'320;
    constexpr std::uint32_t topk = 64;
    const double bf16_bytes = 2.0 * K * qvocab;
    const double bfp8_bytes = 1.0625 * K * qvocab;
    const double bfp4_bytes = 0.5625 * K * qvocab;

    auto make_rows = [](ttnn::MeshDevice& d, std::uint32_t n_active) {
        std::vector<std::uint32_t> rv(R, ttiom::ops::skip_row);
        for (std::uint32_t r = 0; r < n_active; ++r) {
            rv[r] = r;
        }
        return Tensor::from_vector(
            std::move(rv),
            tt::tt_metal::TensorSpec(
                ttnn::Shape({R}),
                tt::tt_metal::TensorLayout(
                    DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
            &d);
    };

    auto add_q8 = [&](std::string name, std::uint32_t live, bool with_logits) {
        constexpr std::uint32_t width = 35584, chunks = 7;
        t.push_back({std::move(name), 4, 1.125 * K * qvocab, [=](ttnn::MeshDevice& d) {
                         using namespace ttiom::ops;
                         const auto plan = plan_q8_code_matmul(K, width, dense_stream_device_info(d));
                         const auto& g = plan.geometry;
                         const auto wm = q8_code_weight_memory_config(plan, d);
                         const auto sm = q8_code_scale_memory_config(plan, d);
                         const auto copies = capped_copies(d, 4, chunks * g.padded_bytes);
                         struct Head {
                             std::vector<Tensor> codes, scales;
                         };
                         std::vector<Head> heads(copies);
                         for (auto& head : heads) {
                             for (std::uint32_t c = 0; c < chunks; ++c) {
                                 head.codes.push_back(zeros(
                                     d, {g.nt_per_bank * 32U, g.banks * K}, DataType::BFLOAT8_B, Layout::TILE, wm));
                                 head.scales.push_back(
                                     zeros(d, {g.nt_per_bank, g.banks * K}, DataType::UINT16, Layout::ROW_MAJOR, sm));
                             }
                         }
                         const auto x = rnd(d, {R, K}, DataType::BFLOAT16);
                         const auto rows = make_rows(d, live);
                         const auto records = zeros(d, {R, 2U + 2U * topk}, DataType::UINT32, Layout::ROW_MAJOR);
                         std::optional<Tensor> logits;
                         if (with_logits) {
                             logits = zeros(d, {R, chunks * width}, DataType::FLOAT32, Layout::TILE);
                         }
                         const auto cursor = std::make_shared<std::size_t>(0);
                         return Case{.run = [=] {
                             const auto& head = heads[(*cursor)++ % heads.size()];
                             const HeadTopkConfig cfg{
                                 .weight_layout = HeadTopkWeightLayout::BankLocalNMajor,
                                 .m_live = live,
                                 .weight_format = WeightFormat::Q8Code,
                                 .scales = head.scales};
                             head_topk(x, head.codes, rows, qvocab, topk, records, logits, cfg);
                         }};
                     }});
    };
    add_q8("head_topk/q8-k64-1row", 1, false);
    add_q8("head_topk/q8-k64-32rows", 32, false);
    add_q8("head_topk/q8-k64-logits", 1, true);

    auto make_ds_case = [=](ttnn::MeshDevice& d,
                            std::uint32_t num_chunks,
                            DataType w_dtype,
                            std::uint32_t n_active,
                            bool with_logits,
                            MathFidelity fid,
                            std::uint32_t m_live = 32) {
        const DataType plan_dt = (w_dtype == DataType::BFLOAT4_B) ? DataType::BFLOAT8_B : w_dtype;
        const ds::Plan p = ds::plan(K, qvocab, 2, num_chunks, ds::device_facts(d), DataType::FLOAT32, plan_dt);
        const Tensor x = rnd(d, {R, K}, DataType::BFLOAT16);
        std::vector<Tensor> ws;
        ws.reserve(p.chunks);
        for (std::uint32_t c = 0; c < p.chunks; ++c) {
            ws.push_back(zeros(d, {K, p.chunk_tiles * 32U}, w_dtype, Layout::TILE, ds::weight_memory_config(p, d)));
        }
        const Tensor rows = make_rows(d, n_active);
        const Tensor records = zeros(d, {R, 2U + 2U * topk}, DataType::UINT32, Layout::ROW_MAJOR);
        std::optional<Tensor> logits;
        if (with_logits) {
            logits = zeros(d, {R, p.chunks * p.chunk_tiles * 32U}, DataType::FLOAT32, Layout::TILE);
        }
        ttiom::ops::HeadTopkConfig cfg;
        cfg.weight_layout = ttiom::ops::HeadTopkWeightLayout::DsKMajor;
        cfg.fidelity = fid;
        cfg.m_live = m_live;
        return Case{.run = [=] { ttiom::ops::head_topk(x, ws, rows, qvocab, topk, records, logits, cfg); }};
    };

    t.push_back({"head_topk/bf16-k64-1row", 4, bf16_bytes, [=](ttnn::MeshDevice& d) {
                     return make_ds_case(d, 7, DataType::BFLOAT16, 1, false, MathFidelity::HiFi4);
                 }});
    t.push_back({"head_topk/bf16-k64-32rows", 4, bf16_bytes, [=](ttnn::MeshDevice& d) {
                     return make_ds_case(d, 7, DataType::BFLOAT16, 32, false, MathFidelity::HiFi4);
                 }});
    t.push_back({"head_topk/bf16-k64-logits", 4, bf16_bytes, [=](ttnn::MeshDevice& d) {
                     return make_ds_case(d, 7, DataType::BFLOAT16, 1, true, MathFidelity::HiFi4);
                 }});
    t.push_back(
        {"head_topk/bf16-nmajor-k64-1row", 4, bf16_bytes, [=](ttnn::MeshDevice& d) {
             constexpr std::uint32_t num_chunks = 7;
             const auto info = ttiom::ops::dense_stream_device_info(d);
             const ds::Plan dp =
                 ds::plan(K, qvocab, 2, num_chunks, ds::device_facts(d), DataType::FLOAT32, DataType::BFLOAT16);
             const ttiom::ops::DenseStreamConfig dscfg{
                 .layout = ttiom::ops::DenseStreamLayout::BankLocalNMajor,
                 .placement = ttiom::ops::DenseStreamPlacement::Direct16c,
                 .fidelity = MathFidelity::HiFi4,
                 .m_live = 1,
             };
             const auto nm_plan = ttiom::ops::plan_dense_stream(
                 K, dp.chunk_tiles * 32U, info, dscfg, DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT32);
             const Tensor x = rnd(d, {R, K}, DataType::BFLOAT16);
             std::vector<Tensor> ws;
             ws.reserve(num_chunks);
             for (std::uint32_t c = 0; c < num_chunks; ++c) {
                 ws.push_back(zeros(
                     d,
                     {nm_plan.nt_per_bank * 32U, nm_plan.banks * K},
                     DataType::BFLOAT16,
                     Layout::TILE,
                     ttiom::ops::weight_memory_config(nm_plan, d)));
             }
             const Tensor rows = make_rows(d, 1);
             const Tensor records = zeros(d, {R, 2U + 2U * topk}, DataType::UINT32, Layout::ROW_MAJOR);
             ttiom::ops::HeadTopkConfig cfg;
             cfg.weight_layout = ttiom::ops::HeadTopkWeightLayout::BankLocalNMajor;
             cfg.fidelity = MathFidelity::HiFi4;
             cfg.m_live = 1;
             return Case{.run = [=] { ttiom::ops::head_topk(x, ws, rows, qvocab, topk, records, std::nullopt, cfg); }};
         }});
    t.push_back({"head_topk/bfp8-k64-1row", 4, bfp8_bytes, [=](ttnn::MeshDevice& d) {
                     return make_ds_case(d, 5, DataType::BFLOAT8_B, 1, false, MathFidelity::HiFi4);
                 }});
    t.push_back({"head_topk/bfp8-hifi2-k64-1row", 4, bfp8_bytes, [=](ttnn::MeshDevice& d) {
                     return make_ds_case(d, 5, DataType::BFLOAT8_B, 1, false, MathFidelity::HiFi2);
                 }});
    t.push_back({"head_topk/bfp4-lofi-k64-1row", 4, bfp4_bytes, [=](ttnn::MeshDevice& d) {
                     return make_ds_case(d, 5, DataType::BFLOAT4_B, 1, false, MathFidelity::LoFi);
                 }});
}

// ---- qsa_index_prep: fused QSA indexer Q prep, raw-key ring & predicated pooling (OP-QSA-INDEX-PREP) ----------------

void add_qsa_index_prep(Table& t) {
    constexpr std::uint32_t S = 8192;
    constexpr std::uint32_t kTailRows = 4;
    constexpr std::uint32_t kPooledRows = S / 4U + 32U;

    auto make_case = [](ttnn::MeshDevice& d, std::uint32_t m_live, bool closing) {
        const Tensor ix_qk = rnd(d, {1, 1, R, 640}, DataType::FLOAT32);
        const Tensor ix_q_norm = rnd(d, {1, 512}, DataType::BFLOAT16);
        const Tensor ix_k_norm = rnd(d, {1, 128}, DataType::BFLOAT16);
        const Tensor cos_hi = zeros(d, {S, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR);
        const Tensor sin_hi = zeros(d, {S, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR);
        const Tensor cos_lo = zeros(d, {S, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR);
        const Tensor sin_lo = zeros(d, {S, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR);
        const Tensor ix_q16_out = zeros(d, {1, 4, R, 128}, DataType::BFLOAT16, Layout::TILE);
        const Tensor tail_state = zeros(d, {1, 1, kTailRows, 128}, DataType::FLOAT32, Layout::ROW_MAJOR);
        const Tensor pooled_state = zeros(d, {1, 1, kPooledRows, 128}, DataType::BFLOAT8_B, Layout::TILE);

        std::vector<std::uint32_t> pos(R, 0U);
        std::vector<std::uint32_t> pool_pos(R, 0U);
        std::vector<std::uint32_t> pool_src(std::size_t{R} * 4U, ttiom::ops::skip_row);
        std::vector<std::uint32_t> pooled_rows(R, ttiom::ops::skip_row);
        std::vector<std::uint32_t> tail_rows(R, ttiom::ops::skip_row);

        if (m_live == 1U && !closing) {
            pos[0] = 4096U;
            tail_rows[0] = 0U;
        } else if (m_live == 1U && closing) {
            pos[0] = 4099U;
            pool_pos[0] = 4096U;
            pool_src[0] = 32U;
            pool_src[1] = 33U;
            pool_src[2] = 34U;
            pool_src[3] = 0U;
            pooled_rows[0] = 1024U;
            tail_rows[0] = 3U;
        } else {
            // m_live == 4, closing block 1024 on row 1 with T = 4 wraparound.
            for (std::uint32_t r = 0; r < 4U; ++r) {
                pos[r] = 4098U + r;
                tail_rows[r] = (4098U + r) % 4U;
            }
            pool_pos[1] = 4096U;
            pool_src[4 + 0] = 32U;
            pool_src[4 + 1] = 33U;
            pool_src[4 + 2] = 0U;
            pool_src[4 + 3] = 1U;
            pooled_rows[1] = 1024U;
        }

        auto u32_t = [&](std::vector<std::uint32_t> v, ttnn::Shape shape) {
            return Tensor::from_vector(
                std::move(v),
                tt::tt_metal::TensorSpec(
                    std::move(shape),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                &d);
        };
        const Tensor pos_t = u32_t(std::move(pos), ttnn::Shape({1, R}));
        const Tensor pool_pos_t = u32_t(std::move(pool_pos), ttnn::Shape({1, R}));
        const Tensor pool_src_t = u32_t(std::move(pool_src), ttnn::Shape({R, 4}));
        const Tensor pooled_rows_t = u32_t(std::move(pooled_rows), ttnn::Shape({R}));
        const Tensor tail_rows_t = u32_t(std::move(tail_rows), ttnn::Shape({R}));
        const Tensor live_rows_t = u32_t({m_live}, ttnn::Shape({1}));
        const ttiom::ops::QsaIndexPrepConfig cfg{};

        return Case{.run = [=] {
            ttiom::ops::qsa_index_prep(
                ix_qk,
                ix_q_norm,
                ix_k_norm,
                cos_hi,
                sin_hi,
                cos_lo,
                sin_lo,
                pos_t,
                pool_pos_t,
                pool_src_t,
                pooled_rows_t,
                tail_rows_t,
                ix_q16_out,
                tail_state,
                pooled_state,
                cfg,
                live_rows_t);
        }};
    };

    t.push_back(
        {"qsa_index_prep/m1-nonclosing", 200, 0.0, [=](ttnn::MeshDevice& d) { return make_case(d, 1U, false); }});
    t.push_back({"qsa_index_prep/m1-closing", 200, 0.0, [=](ttnn::MeshDevice& d) { return make_case(d, 1U, true); }});
    t.push_back({"qsa_index_prep/m4-closing", 200, 0.0, [=](ttnn::MeshDevice& d) { return make_case(d, 4U, true); }});
}

void add_qsa_out_gate(Table& t) {
    using ttiom::ops::dense_stream_device_info;
    using ttiom::ops::qsa_out_gate;
    using ttiom::ops::qsa_out_gate_l1_memory_config;

    constexpr std::uint32_t kCols = 4096U;
    constexpr int kReps = 200;

    auto read_live_f32 = [](const Tensor& x, std::uint32_t m_live) {
        Tensor inter = x.memory_config().is_sharded() ? ttnn::to_memory_config(x, MemoryConfig{}) : x;
        std::vector<float> v = host_values(inter);
        v.resize(std::size_t{m_live} * kCols);
        return v;
    };

    auto make_baseline = [](DataType dt) {
        return [dt](ttnn::MeshDevice& dev) -> Case {
            const Tensor attn = rnd(dev, {R, kCols}, dt, 1.5f);
            const Tensor gate = rnd(dev, {R, kCols}, DataType::FLOAT32, 4.0f);
            const Tensor sig = zeros(dev, {R, kCols}, DataType::FLOAT32);
            const Tensor gated = zeros(dev, {R, kCols}, dt);
            return Case{.run = [=] {
                ttnn::sigmoid(
                    gate,
                    static_cast<int>(ttnn::operations::unary::VecMode::RC),
                    ttnn::operations::unary::SigmoidMode::ACCURATE,
                    std::nullopt,
                    sig);
                ttnn::multiply(attn, sig, std::nullopt, std::nullopt, gated, {}, {}, {}, false);
            }};
        };
    };

    t.push_back({"qsa_out_gate/baseline-2op-fp32", kReps, 0.0, make_baseline(DataType::FLOAT32)});
    t.push_back({"qsa_out_gate/baseline-2op-bf16", kReps, 0.0, make_baseline(DataType::BFLOAT16)});

    struct FusedSpec {
        std::string name;
        DataType dt;
        bool out_l1;
        std::uint32_t m_live;
    };
    const std::vector<FusedSpec> specs = {
        {"qsa_out_gate/dram-fp32-m1", DataType::FLOAT32, false, 1U},
        {"qsa_out_gate/dram-fp32-m4", DataType::FLOAT32, false, 4U},
        {"qsa_out_gate/dram-bf16-m1", DataType::BFLOAT16, false, 1U},
        {"qsa_out_gate/dram-bf16-m4", DataType::BFLOAT16, false, 4U},
        {"qsa_out_gate/l1-fp32-m1", DataType::FLOAT32, true, 1U},
        {"qsa_out_gate/l1-fp32-m4", DataType::FLOAT32, true, 4U},
        {"qsa_out_gate/l1-bf16-m1", DataType::BFLOAT16, true, 1U},
        {"qsa_out_gate/l1-bf16-m4", DataType::BFLOAT16, true, 4U},
    };

    for (const auto& s : specs) {
        t.push_back(Bench{
            .name = s.name,
            .reps = kReps,
            .bytes = 0.0,
            .make = [s, read_live_f32](ttnn::MeshDevice& dev) -> Case {
                const auto info = dense_stream_device_info(dev);
                const MemoryConfig out_mc = s.out_l1 ? qsa_out_gate_l1_memory_config(info) : MemoryConfig{};
                const Tensor attn = rnd(dev, {R, kCols}, s.dt, 1.5f);
                const Tensor gate = rnd(dev, {R, kCols}, DataType::FLOAT32, 4.0f);
                const Tensor gated = zeros(dev, {R, kCols}, s.dt, Layout::TILE, out_mc);
                const tt::tt_metal::TensorSpec lr_spec(
                    ttnn::Shape({1}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                const Tensor live_tbl = Tensor::from_vector(std::vector<std::uint32_t>{s.m_live}, lr_spec, &dev);

                // Compute 2-op reference eagerly on the same inputs.
                const Tensor sig_ref = zeros(dev, {R, kCols}, DataType::FLOAT32);
                const Tensor ref = zeros(dev, {R, kCols}, s.dt);
                ttnn::sigmoid(
                    gate,
                    static_cast<int>(ttnn::operations::unary::VecMode::RC),
                    ttnn::operations::unary::SigmoidMode::ACCURATE,
                    std::nullopt,
                    sig_ref);
                ttnn::multiply(attn, sig_ref, std::nullopt, std::nullopt, ref, {}, {}, {}, false);
                finish(dev);
                const std::vector<float> ref_live = read_live_f32(ref, s.m_live);

                auto run_fn = [=] { qsa_out_gate(attn, gate, gated, {}, live_tbl); };
                return Case{
                    .run = run_fn,
                    .check =
                        [=]() {
                            const std::vector<float> got = read_live_f32(gated, s.m_live);
                            double num = 0.0;
                            double den = 0.0;
                            for (std::size_t i = 0; i < got.size(); ++i) {
                                const double d = static_cast<double>(got[i]) - static_cast<double>(ref_live[i]);
                                num += d * d;
                                den += static_cast<double>(ref_live[i]) * ref_live[i];
                            }
                            return std::sqrt(num / std::max(den, 1e-30));
                        },
                    .max_abs =
                        [=]() {
                            const std::vector<float> got = read_live_f32(gated, s.m_live);
                            double m = 0.0;
                            for (std::size_t i = 0; i < got.size(); ++i) {
                                m = std::max(
                                    m, std::abs(static_cast<double>(got[i]) - static_cast<double>(ref_live[i])));
                            }
                            return m;
                        },
                    .differing =
                        [=]() {
                            const std::vector<float> got = read_live_f32(gated, s.m_live);
                            std::size_t n = 0;
                            for (std::size_t i = 0; i < got.size(); ++i) {
                                n += static_cast<std::size_t>(
                                    std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(ref_live[i]));
                            }
                            return n;
                        },
                    .against = "2-op baseline",
                };
            },
        });
    }
}

// ---- qsa_prep: fused QSA Q/K norm, partial RoPE & BFP8_b K/V row-patch (OP-QSA-PREP) --------------------------------

void add_qsa_prep(Table& t) {
    constexpr std::uint32_t S = 8192;

    auto make_case = [](ttnn::MeshDevice& d, std::uint32_t m_live) {
        const Tensor q = rnd(d, {1, 1, R, 4096}, DataType::FLOAT32);
        const Tensor k = rnd(d, {1, 1, R, 512}, DataType::FLOAT32);
        const Tensor v = rnd(d, {1, 1, R, 512}, DataType::BFLOAT16);
        const Tensor q_norm = rnd(d, {1, 256}, DataType::BFLOAT16);
        const Tensor k_norm = rnd(d, {1, 256}, DataType::BFLOAT16);
        const Tensor cos_hi = zeros(d, {S, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR);
        const Tensor sin_hi = zeros(d, {S, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR);
        const Tensor cos_lo = zeros(d, {S, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR);
        const Tensor sin_lo = zeros(d, {S, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR);
        const Tensor q_out = zeros(d, {1, 16, R, 256}, DataType::FLOAT32, Layout::TILE);
        const Tensor k_state = zeros(d, {1, 2, S, 256}, DataType::BFLOAT8_B, Layout::TILE);
        const Tensor v_state = zeros(d, {1, 2, S, 256}, DataType::BFLOAT8_B, Layout::TILE);

        std::vector<std::uint32_t> pos(R, 0U);
        std::vector<std::uint32_t> kv_rows(std::size_t{2} * R, ttiom::ops::skip_row);
        for (std::uint32_t r = 0; r < m_live; ++r) {
            const std::uint32_t p = 4096U + r;
            pos[r] = p;
            kv_rows[r] = p;
            kv_rows[R + r] = S + p;
        }

        auto u32_t = [&](std::vector<std::uint32_t> data, ttnn::Shape shape) {
            return Tensor::from_vector(
                std::move(data),
                tt::tt_metal::TensorSpec(
                    std::move(shape),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                &d);
        };
        const Tensor pos_t = u32_t(std::move(pos), ttnn::Shape({1, R}));
        const Tensor kv_rows_t = u32_t(std::move(kv_rows), ttnn::Shape({2U * R}));
        const Tensor live_rows_t = u32_t({m_live}, ttnn::Shape({1}));
        const ttiom::ops::QsaPrepConfig cfg{};

        return Case{.run = [=] {
            ttiom::ops::qsa_prep(
                q,
                k,
                v,
                q_norm,
                k_norm,
                cos_hi,
                sin_hi,
                cos_lo,
                sin_lo,
                pos_t,
                kv_rows_t,
                q_out,
                k_state,
                v_state,
                cfg,
                live_rows_t);
        }};
    };

    auto make_merged_case = [](ttnn::MeshDevice& d, std::uint32_t m_live) {
        const Tensor q = rnd(d, {1, 1, R, 4096}, DataType::FLOAT32);
        const Tensor k = rnd(d, {1, 1, R, 512}, DataType::FLOAT32);
        const Tensor v = rnd(d, {1, 1, R, 512}, DataType::BFLOAT16);
        const Tensor q_norm = rnd(d, {1, 256}, DataType::BFLOAT16);
        const Tensor k_norm = rnd(d, {1, 256}, DataType::BFLOAT16);
        const Tensor cos_hi = zeros(d, {S, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR);
        const Tensor sin_hi = zeros(d, {S, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR);
        const Tensor cos_lo = zeros(d, {S, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR);
        const Tensor sin_lo = zeros(d, {S, 64}, DataType::BFLOAT16, Layout::ROW_MAJOR);
        const Tensor q_out = zeros(d, {1, 16, R, 256}, DataType::FLOAT32, Layout::TILE);
        const Tensor k_state = zeros(d, {1, 2, S, 256}, DataType::BFLOAT8_B, Layout::TILE);
        const Tensor v_state = zeros(d, {1, 2, S, 256}, DataType::BFLOAT8_B, Layout::TILE);

        const Tensor ix_qk = rnd(d, {1, 1, R, 640}, DataType::FLOAT32);
        const Tensor ix_q_norm = rnd(d, {1, 128}, DataType::BFLOAT16);
        const Tensor ix_k_norm = rnd(d, {1, 128}, DataType::BFLOAT16);
        const Tensor ix_q16_out = zeros(d, {1, 4, R, 128}, DataType::BFLOAT16, Layout::TILE);
        constexpr std::uint32_t tail_rows_total = 6U;
        const Tensor tail_state = zeros(d, {1, 1, tail_rows_total, 128}, DataType::FLOAT32, Layout::ROW_MAJOR);
        constexpr std::uint32_t pooled_rows_total = (S / 4U) + 32U;
        const Tensor pooled_state = zeros(d, {1, 1, pooled_rows_total, 128}, DataType::BFLOAT8_B, Layout::TILE);

        std::vector<std::uint32_t> pos(R, 0U);
        std::vector<std::uint32_t> pool_pos(R, 0U);
        std::vector<std::uint32_t> kv_rows(std::size_t{2} * R, ttiom::ops::skip_row);
        std::vector<std::uint32_t> pool_src(std::size_t{4} * R, 0U);
        std::vector<std::uint32_t> pooled_rows(R, pooled_rows_total);
        std::vector<std::uint32_t> tail_rows(R, tail_rows_total);
        for (std::uint32_t r = 0; r < m_live; ++r) {
            const std::uint32_t p = 4095U + r;
            pos[r] = p;
            kv_rows[r] = p;
            kv_rows[R + r] = S + p;
            if ((p & 3U) == 3U) {
                const std::uint32_t b = p / 4U;
                pool_pos[r] = 4U * b;
                pooled_rows[r] = b;
                pool_src[4U * r + 0U] = 0U;
                pool_src[4U * r + 1U] = 1U;
                pool_src[4U * r + 2U] = 2U;
                pool_src[4U * r + 3U] = tail_rows_total + r;
            } else {
                tail_rows[r] = p & 3U;
            }
        }

        auto u32_t = [&](std::vector<std::uint32_t> data, ttnn::Shape shape) {
            return Tensor::from_vector(
                std::move(data),
                tt::tt_metal::TensorSpec(
                    std::move(shape),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                &d);
        };
        const Tensor pos_t = u32_t(std::move(pos), ttnn::Shape({1, R}));
        const Tensor kv_rows_t = u32_t(std::move(kv_rows), ttnn::Shape({2U * R}));
        const Tensor live_rows_t = u32_t({m_live}, ttnn::Shape({1}));
        const ttiom::ops::QsaPrepIndexArgs ix_args{
            .ix_qk = ix_qk,
            .ix_q_norm = ix_q_norm,
            .ix_k_norm = ix_k_norm,
            .pool_positions = u32_t(std::move(pool_pos), ttnn::Shape({1, R})),
            .pool_sources = u32_t(std::move(pool_src), ttnn::Shape({R, 4U})),
            .pooled_rows = u32_t(std::move(pooled_rows), ttnn::Shape({R})),
            .tail_rows = u32_t(std::move(tail_rows), ttnn::Shape({R})),
            .ix_q16_out = ix_q16_out,
            .tail_state = tail_state,
            .pooled_state = pooled_state,
            .round_mean_bf16 = false,
        };
        const ttiom::ops::QsaPrepConfig cfg{};

        return Case{.run = [=] {
            ttiom::ops::qsa_prep(
                q,
                k,
                v,
                q_norm,
                k_norm,
                cos_hi,
                sin_hi,
                cos_lo,
                sin_lo,
                pos_t,
                kv_rows_t,
                q_out,
                k_state,
                v_state,
                cfg,
                live_rows_t,
                ix_args);
        }};
    };

    t.push_back({"qsa_prep/m1", 200, 0.0, [=](ttnn::MeshDevice& d) { return make_case(d, 1U); }});
    t.push_back({"qsa_prep/m4", 200, 0.0, [=](ttnn::MeshDevice& d) { return make_case(d, 4U); }});
    t.push_back({"qsa_prep/m32", 200, 0.0, [=](ttnn::MeshDevice& d) { return make_case(d, 32U); }});
    t.push_back({"qsa_prep/m1-with-index", 200, 0.0, [=](ttnn::MeshDevice& d) { return make_merged_case(d, 1U); }});
    t.push_back({"qsa_prep/m4-with-index", 200, 0.0, [=](ttnn::MeshDevice& d) { return make_merged_case(d, 4U); }});
}

void add_qsa_proj(Table& t) {
    using ttiom::ops::dense_stream_device_info;
    using ttiom::ops::gr_up_mix_output_l1_memory_config;
    using ttiom::ops::qsa_proj;
    using ttiom::ops::qsa_proj_weight_memory_config;
    using ttiom::ops::QsaProjBlock;
    using ttiom::ops::QsaProjConfig;
    using ttiom::ops::QsaProjKind;
    using ttiom::ops::QsaProjOutputs;

    constexpr std::uint32_t K = 2048;
    constexpr std::uint32_t N_QG = 8192;
    constexpr std::uint32_t N_K = 512;
    constexpr std::uint32_t N_V = 512;
    constexpr std::uint32_t N_IX = 640;
    constexpr std::uint32_t kLayers = 10;
    constexpr int kDecodeReps = 30;
    constexpr int kPrefillReps = 10;
    constexpr std::uint32_t kPrefillR = 512;

    // Useful weight bytes per QSA layer (unpadded): 64 * (256 + 16 + 16 + 20) = 64 * 308 tiles.
    constexpr double kBf16Bytes = 64.0 * 308.0 * 2048.0;                                    // 40,370,176 B (40.37 MB)
    constexpr double kBfp8Bytes = 64.0 * 308.0 * 1088.0;                                    // 21,446,656 B (21.45 MB)
    constexpr double kBfp4Bytes = 64.0 * 308.0 * 576.0;                                     // 11,354,112 B (11.35 MB)
    constexpr double kMixedBytes = 64.0 * 256.0 * 1088.0 + 64.0 * (16 + 16 + 20) * 2048.0;  // 24,641,536 B (24.64 MB)

    struct QsaProjectionSpec {
        DataType x_dt;
        bool x_l1;
        std::array<DataType, 4> w_dts;
        std::array<MathFidelity, 4> fids;
        double bytes;
        bool q8 = false;
        std::uint32_t rows = R;
    };

    auto make_projection = [](ttnn::MeshDevice& dev, const QsaProjectionSpec& spec) -> Case {
        const auto info = dense_stream_device_info(dev);
        const MemoryConfig mc_qg = qsa_proj_weight_memory_config(QsaProjKind::QGate, K, N_QG, info, dev);
        const MemoryConfig mc_k = qsa_proj_weight_memory_config(QsaProjKind::K, K, N_K, info, dev);
        const MemoryConfig mc_v = qsa_proj_weight_memory_config(QsaProjKind::V, K, N_V, info, dev);
        const MemoryConfig mc_ix = qsa_proj_weight_memory_config(QsaProjKind::IndexQK, K, N_IX, info, dev);

        const std::uint32_t copies = capped_copies(dev, kLayers, spec.bytes);
        struct LayerW {
            Tensor qg, k, v, ix;
            std::array<std::optional<Tensor>, 3> scales{};
        };
        auto scale = [&](std::uint32_t n) -> std::optional<Tensor> {
            if (!spec.q8) {
                return std::nullopt;
            }
            const auto plan = ttiom::ops::plan_q8_code_matmul(K, n, info);
            return zeros(
                dev,
                {plan.geometry.nt_per_bank, info.banks * K},
                DataType::UINT16,
                Layout::ROW_MAJOR,
                ttiom::ops::q8_code_scale_memory_config(plan, dev));
        };
        auto layers = std::make_shared<std::vector<LayerW>>();
        layers->reserve(copies);
        for (std::uint32_t i = 0; i < copies; ++i) {
            layers->push_back(LayerW{
                .qg = zeros(dev, {32U * 32U, info.banks * K}, spec.w_dts[0], Layout::TILE, mc_qg),
                .k = zeros(dev, {2U * 32U, info.banks * K}, spec.w_dts[1], Layout::TILE, mc_k),
                .v = zeros(dev, {2U * 32U, info.banks * K}, spec.w_dts[2], Layout::TILE, mc_v),
                .ix = zeros(dev, {3U * 32U, info.banks * K}, spec.w_dts[3], Layout::TILE, mc_ix),
                .scales = {scale(N_QG), scale(N_K), scale(N_V)},
            });
        }

        const MemoryConfig x_mc = spec.x_l1 ? gr_up_mix_output_l1_memory_config(info, spec.x_dt) : MemoryConfig{};
        const Tensor x = zeros(dev, {spec.rows, K}, spec.x_dt, Layout::TILE, x_mc);
        const QsaProjOutputs out{
            .q = zeros(dev, {spec.rows, 4096U}, DataType::FLOAT32),
            .gate = zeros(dev, {spec.rows, 4096U}, DataType::FLOAT32),
            .k = zeros(dev, {spec.rows, N_K}, DataType::FLOAT32),
            .v = zeros(dev, {spec.rows, N_V}, DataType::BFLOAT16),
            .ix_qk = zeros(dev, {spec.rows, N_IX}, DataType::FLOAT32),
        };
        const Tensor live_tbl = Tensor::from_vector(
            std::vector<std::uint32_t>{1U},
            tt::tt_metal::TensorSpec(
                ttnn::Shape({1}),
                tt::tt_metal::TensorLayout(
                    DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
            &dev);

        const auto cursor = std::make_shared<std::size_t>(0);
        return Case{.run = [=] {
            const std::size_t idx = (*cursor)++ % copies;
            const LayerW& lw = (*layers)[idx];
            std::array<QsaProjBlock, 4> blks{{
                {.kind = QsaProjKind::QGate, .weight = &lw.qg, .fidelity = spec.fids[0]},
                {.kind = QsaProjKind::K, .weight = &lw.k, .fidelity = spec.fids[1]},
                {.kind = QsaProjKind::V, .weight = &lw.v, .fidelity = spec.fids[2]},
                {.kind = QsaProjKind::IndexQK, .weight = &lw.ix, .fidelity = spec.fids[3]},
            }};
            if (spec.q8) {
                for (unsigned j = 0; j < 3; j++) {
                    blks[j].weight_format = ttiom::ops::WeightFormat::Q8Code;
                    blks[j].scales = lw.scales[j];
                }
            }
            if (spec.rows == R) {
                qsa_proj(x, blks, out, QsaProjConfig{}, live_tbl);
            } else {
                qsa_proj(x, blks, out);
            }
        }};
    };

    constexpr unsigned codes = 64 * 288 * 1088, strips = 64 * 288 * 64;
    constexpr unsigned index = 64 * 20 * 2048, padding = 64 * 4 * 2048;
    constexpr double padded_bytes = codes + strips + index + padding;
    for (const auto& [name, rows, l1] :
         {std::tuple{"qsa_proj/q8-hifi4-l1", R, true},
          std::tuple{"qsa_proj/q8-hifi4-dram", R, false},
          std::tuple{"qsa_proj/q8-prefill-512-fused", kPrefillR, false}}) {
        t.push_back(Bench{
            .name = name,
            .reps = rows == R ? kDecodeReps : kPrefillReps,
            .bytes = padded_bytes,
            .make =
                [=](ttnn::MeshDevice& dev) {
                    std::printf(
                        "%s bytes per packed layer codes=%u strips=%u index=%u padding=%u total=%.0f\n",
                        name,
                        codes,
                        strips,
                        index,
                        padding,
                        padded_bytes);
                    return make_projection(
                        dev,
                        QsaProjectionSpec{
                            .x_dt = DataType::FLOAT32,
                            .x_l1 = l1,
                            .w_dts =
                                {DataType::BFLOAT8_B, DataType::BFLOAT8_B, DataType::BFLOAT8_B, DataType::BFLOAT16},
                            .fids =
                                {MathFidelity::HiFi4, MathFidelity::HiFi4, MathFidelity::HiFi4, MathFidelity::HiFi4},
                            .bytes = padded_bytes,
                            .q8 = true,
                            .rows = rows});
                },
            .rows = rows});
    }

    t.push_back(Bench{
        .name = "qsa_proj/bf16-hifi4-l1",
        .reps = kDecodeReps,
        .bytes = kBf16Bytes,
        .make =
            [=](ttnn::MeshDevice& d) {
                return make_projection(
                    d,
                    QsaProjectionSpec{
                        .x_dt = DataType::FLOAT32,
                        .x_l1 = true,
                        .w_dts = {DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16},
                        .fids = {MathFidelity::HiFi4, MathFidelity::HiFi4, MathFidelity::HiFi4, MathFidelity::HiFi4},
                        .bytes = kBf16Bytes,
                    });
            },
    });
    t.push_back(Bench{
        .name = "qsa_proj/bf16-hifi4-dram",
        .reps = kDecodeReps,
        .bytes = kBf16Bytes,
        .make =
            [=](ttnn::MeshDevice& d) {
                return make_projection(
                    d,
                    QsaProjectionSpec{
                        .x_dt = DataType::FLOAT32,
                        .x_l1 = false,
                        .w_dts = {DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16},
                        .fids = {MathFidelity::HiFi4, MathFidelity::HiFi4, MathFidelity::HiFi4, MathFidelity::HiFi4},
                        .bytes = kBf16Bytes,
                    });
            },
    });
    t.push_back(Bench{
        .name = "qsa_proj/bfp8-hifi2",
        .reps = kDecodeReps,
        .bytes = kBfp8Bytes,
        .make =
            [=](ttnn::MeshDevice& d) {
                return make_projection(
                    d,
                    QsaProjectionSpec{
                        .x_dt = DataType::BFLOAT16,
                        .x_l1 = true,
                        .w_dts = {DataType::BFLOAT8_B, DataType::BFLOAT8_B, DataType::BFLOAT8_B, DataType::BFLOAT8_B},
                        .fids = {MathFidelity::HiFi2, MathFidelity::HiFi2, MathFidelity::HiFi2, MathFidelity::HiFi2},
                        .bytes = kBfp8Bytes,
                    });
            },
    });
    t.push_back(Bench{
        .name = "qsa_proj/bfp4-lofi",
        .reps = kDecodeReps,
        .bytes = kBfp4Bytes,
        .make =
            [=](ttnn::MeshDevice& d) {
                return make_projection(
                    d,
                    QsaProjectionSpec{
                        .x_dt = DataType::BFLOAT16,
                        .x_l1 = true,
                        .w_dts = {DataType::BFLOAT4_B, DataType::BFLOAT4_B, DataType::BFLOAT4_B, DataType::BFLOAT4_B},
                        .fids = {MathFidelity::LoFi, MathFidelity::LoFi, MathFidelity::LoFi, MathFidelity::LoFi},
                        .bytes = kBfp4Bytes,
                    });
            },
    });
    t.push_back(Bench{
        .name = "qsa_proj/mixed-q8k-bfp8",
        .reps = kDecodeReps,
        .bytes = kMixedBytes,
        .make =
            [=](ttnn::MeshDevice& d) {
                return make_projection(
                    d,
                    QsaProjectionSpec{
                        .x_dt = DataType::FLOAT32,
                        .x_l1 = true,
                        .w_dts = {DataType::BFLOAT8_B, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16},
                        .fids = {MathFidelity::HiFi2, MathFidelity::HiFi4, MathFidelity::HiFi4, MathFidelity::HiFi4},
                        .bytes = kMixedBytes,
                    });
            },
    });

    // Prefill R=512 baseline (separate ttnn::matmul + split_q_gate matching src/model/dense/qsa.cpp) vs fused qsa_proj.
    t.push_back(Bench{
        .name = "qsa_proj/prefill-512-today",
        .reps = kPrefillReps,
        .bytes = kBf16Bytes,
        .make = [](ttnn::MeshDevice& dev) -> Case {
            const auto mm_cfg = matmul_config(MathFidelity::HiFi4);
            const std::uint32_t copies = capped_copies(dev, kLayers, kBf16Bytes);
            struct LayerW {
                Tensor qg, k, v, ix;
            };
            auto layers = std::make_shared<std::vector<LayerW>>();
            layers->reserve(copies);
            for (std::uint32_t i = 0; i < copies; ++i) {
                layers->push_back(LayerW{
                    .qg = zeros(dev, {K, N_QG}, DataType::BFLOAT16),
                    .k = zeros(dev, {K, N_K}, DataType::BFLOAT16),
                    .v = zeros(dev, {K, N_V}, DataType::BFLOAT16),
                    .ix = zeros(dev, {K, N_IX}, DataType::BFLOAT16),
                });
            }
            const Tensor x = zeros(dev, {kPrefillR, K}, DataType::FLOAT32);
            const Tensor qp = zeros(dev, {kPrefillR, N_QG}, DataType::FLOAT32);
            const Tensor q = zeros(dev, {kPrefillR, 4096U}, DataType::FLOAT32);
            const Tensor gate = zeros(dev, {kPrefillR, 4096U}, DataType::FLOAT32);
            const Tensor k = zeros(dev, {kPrefillR, N_K}, DataType::FLOAT32);
            const Tensor v = zeros(dev, {kPrefillR, N_V}, DataType::BFLOAT16);
            const Tensor ix = zeros(dev, {kPrefillR, N_IX}, DataType::FLOAT32);

            const std::uint32_t groups = (kPrefillR / 32U) * 16U;
            const Tensor all_pv = ttiom::dense::page_view(qp, shape({1, groups, 16, 1024}), 0, Layout::ROW_MAJOR);
            const Tensor q_pv = ttiom::dense::page_view(q, shape({1, groups, 8, 1024}), 0, Layout::ROW_MAJOR);
            const Tensor g_pv = ttiom::dense::page_view(gate, shape({1, groups, 8, 1024}), 0, Layout::ROW_MAJOR);
            const ttsl::SmallVector<std::uint32_t> step{1, 1, 1, 1};
            const ttsl::SmallVector<std::uint32_t> q_beg{0, 0, 0, 0};
            const ttsl::SmallVector<std::uint32_t> q_end{1, groups, 8, 1024};
            const ttsl::SmallVector<std::uint32_t> g_beg{0, 0, 8, 0};
            const ttsl::SmallVector<std::uint32_t> g_end{1, groups, 16, 1024};

            const auto cursor = std::make_shared<std::size_t>(0);
            return Case{.run = [=] {
                const std::size_t idx = (*cursor)++ % copies;
                const LayerW& lw = (*layers)[idx];
                ttnn::matmul(
                    x,
                    lw.qg,
                    false,
                    false,
                    std::nullopt,
                    DataType::FLOAT32,
                    std::nullopt,
                    std::nullopt,
                    mm_cfg,
                    std::nullopt,
                    std::nullopt,
                    qp);
                ttnn::slice(all_pv, q_beg, q_end, step, std::nullopt, q_pv);
                ttnn::slice(all_pv, g_beg, g_end, step, std::nullopt, g_pv);
                ttnn::matmul(
                    x,
                    lw.k,
                    false,
                    false,
                    std::nullopt,
                    DataType::FLOAT32,
                    std::nullopt,
                    std::nullopt,
                    mm_cfg,
                    std::nullopt,
                    std::nullopt,
                    k);
                ttnn::matmul(
                    x,
                    lw.v,
                    false,
                    false,
                    std::nullopt,
                    DataType::BFLOAT16,
                    std::nullopt,
                    std::nullopt,
                    mm_cfg,
                    std::nullopt,
                    std::nullopt,
                    v);
                ttnn::matmul(
                    x,
                    lw.ix,
                    false,
                    false,
                    std::nullopt,
                    DataType::FLOAT32,
                    std::nullopt,
                    std::nullopt,
                    mm_cfg,
                    std::nullopt,
                    std::nullopt,
                    ix);
            }};
        },
        .rows = kPrefillR,
    });
    t.push_back(Bench{
        .name = "qsa_proj/prefill-512-fused",
        .reps = kPrefillReps,
        .bytes = kBf16Bytes,
        .make = [](ttnn::MeshDevice& dev) -> Case {
            const auto info = dense_stream_device_info(dev);
            const MemoryConfig mc_qg = qsa_proj_weight_memory_config(QsaProjKind::QGate, K, N_QG, info, dev);
            const MemoryConfig mc_k = qsa_proj_weight_memory_config(QsaProjKind::K, K, N_K, info, dev);
            const MemoryConfig mc_v = qsa_proj_weight_memory_config(QsaProjKind::V, K, N_V, info, dev);
            const MemoryConfig mc_ix = qsa_proj_weight_memory_config(QsaProjKind::IndexQK, K, N_IX, info, dev);

            const std::uint32_t copies = capped_copies(dev, kLayers, kBf16Bytes);
            struct LayerW {
                Tensor qg, k, v, ix;
            };
            auto layers = std::make_shared<std::vector<LayerW>>();
            layers->reserve(copies);
            for (std::uint32_t i = 0; i < copies; ++i) {
                layers->push_back(LayerW{
                    .qg = zeros(dev, {32U * 32U, info.banks * K}, DataType::BFLOAT16, Layout::TILE, mc_qg),
                    .k = zeros(dev, {2U * 32U, info.banks * K}, DataType::BFLOAT16, Layout::TILE, mc_k),
                    .v = zeros(dev, {2U * 32U, info.banks * K}, DataType::BFLOAT16, Layout::TILE, mc_v),
                    .ix = zeros(dev, {3U * 32U, info.banks * K}, DataType::BFLOAT16, Layout::TILE, mc_ix),
                });
            }
            const Tensor x = zeros(dev, {kPrefillR, K}, DataType::FLOAT32);
            const QsaProjOutputs out{
                .q = zeros(dev, {kPrefillR, 4096U}, DataType::FLOAT32),
                .gate = zeros(dev, {kPrefillR, 4096U}, DataType::FLOAT32),
                .k = zeros(dev, {kPrefillR, N_K}, DataType::FLOAT32),
                .v = zeros(dev, {kPrefillR, N_V}, DataType::BFLOAT16),
                .ix_qk = zeros(dev, {kPrefillR, N_IX}, DataType::FLOAT32),
            };
            const auto cursor = std::make_shared<std::size_t>(0);
            return Case{.run = [=] {
                const std::size_t idx = (*cursor)++ % copies;
                const LayerW& lw = (*layers)[idx];
                const std::array<QsaProjBlock, 4> blks{{
                    {.kind = QsaProjKind::QGate, .weight = &lw.qg, .fidelity = MathFidelity::HiFi4},
                    {.kind = QsaProjKind::K, .weight = &lw.k, .fidelity = MathFidelity::HiFi4},
                    {.kind = QsaProjKind::V, .weight = &lw.v, .fidelity = MathFidelity::HiFi4},
                    {.kind = QsaProjKind::IndexQK, .weight = &lw.ix, .fidelity = MathFidelity::HiFi4},
                }};
                qsa_proj(x, blks, out);
            }};
        },
        .rows = kPrefillR,
    });
}

void add_qsa_topk(Table& t) {
    using ttiom::ops::qsa_topk;
    using ttiom::ops::QsaTopkConfig;
    using ttiom::ops::QsaTopkOrder;

    constexpr int kReps = 100;
    constexpr std::uint32_t kTopK = 512U;

    struct TopkSpec {
        std::string name;
        std::uint32_t width;
        std::uint32_t depth;
        std::uint32_t m_live;
        DataType dtype;
        bool allow_shortcut;
        QsaTopkOrder order;
    };

    const std::vector<TopkSpec> specs = {
        {"qsa_topk/shortcut-bf16-m1", 2048U, 512U, 1U, DataType::BFLOAT16, true, QsaTopkOrder::AscendingId},
        {"qsa_topk/8k-bf16-m1", 2048U, 2048U, 1U, DataType::BFLOAT16, true, QsaTopkOrder::AscendingId},
        {"qsa_topk/256k-bf16-m1", 65568U, 65536U, 1U, DataType::BFLOAT16, true, QsaTopkOrder::AscendingId},
        {"qsa_topk/500k-130k-bf16-m1", 131104U, 130048U, 1U, DataType::BFLOAT16, true, QsaTopkOrder::AscendingId},
        {"qsa_topk/500k-131k-bf16-m1", 131104U, 131072U, 1U, DataType::BFLOAT16, true, QsaTopkOrder::AscendingId},
        {"qsa_topk/500k-131k-bf16-m4", 131104U, 131072U, 4U, DataType::BFLOAT16, true, QsaTopkOrder::AscendingId},
        {"qsa_topk/500k-131k-fp32-m1", 131104U, 131072U, 1U, DataType::FLOAT32, true, QsaTopkOrder::AscendingId},
        {"qsa_topk/500k-131k-fp32-m4", 131104U, 131072U, 4U, DataType::FLOAT32, true, QsaTopkOrder::AscendingId},
        {"qsa_topk/500k-131k-bf16-m1-desc",
         131104U,
         131072U,
         1U,
         DataType::BFLOAT16,
         true,
         QsaTopkOrder::DescendingScore},
    };

    for (const auto& s : specs) {
        const double bytes_moved = s.allow_shortcut && s.order != QsaTopkOrder::DescendingScore && s.depth <= kTopK
                                       ? 0.0
                                       : static_cast<double>(s.m_live) * static_cast<double>(s.depth) *
                                             (s.dtype == DataType::FLOAT32 ? 4.0 : 2.0);
        t.push_back(Bench{
            .name = s.name,
            .reps = kReps,
            .bytes = bytes_moved,
            .make = [s](ttnn::MeshDevice& dev) -> Case {
                std::mt19937 rng(4242U);
                std::normal_distribution<float> dist(0.0F, 4.0F);
                const std::size_t total = std::size_t{R} * s.width;
                Tensor scores;
                if (s.dtype == DataType::BFLOAT16) {
                    std::vector<bfloat16> vals(total, bfloat16(0.0F));
                    for (std::uint32_t r = 0; r < s.m_live; ++r) {
                        for (std::uint32_t c = 0; c < s.width; ++c) {
                            vals[std::size_t{r} * s.width + c] = bfloat16(dist(rng));
                        }
                    }
                    const tt::tt_metal::TensorSpec sp(
                        ttnn::Shape({1, 1, R, s.width}),
                        tt::tt_metal::TensorLayout(
                            DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                    scores = Tensor::from_vector(vals, sp, &dev);
                } else {
                    std::vector<float> vals(total, 0.0F);
                    for (std::uint32_t r = 0; r < s.m_live; ++r) {
                        for (std::uint32_t c = 0; c < s.width; ++c) {
                            vals[std::size_t{r} * s.width + c] = dist(rng);
                        }
                    }
                    const tt::tt_metal::TensorSpec sp(
                        ttnn::Shape({1, 1, R, s.width}),
                        tt::tt_metal::TensorLayout(
                            DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                    scores = Tensor::from_vector(vals, sp, &dev);
                }
                std::vector<std::uint32_t> win(2U * R, 0U);
                for (std::uint32_t r = 0; r < s.m_live; ++r) {
                    win[2U * r] = 0U;
                    win[2U * r + 1U] = s.depth;
                }
                const tt::tt_metal::TensorSpec win_sp(
                    ttnn::Shape({R, 2}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                const Tensor windows = Tensor::from_vector(win, win_sp, &dev);
                const tt::tt_metal::TensorSpec picks_sp(
                    ttnn::Shape({1, 1, R, kTopK}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                const Tensor picks =
                    Tensor::from_vector(std::vector<std::uint32_t>(std::size_t{R} * kTopK, 0U), picks_sp, &dev);
                const tt::tt_metal::TensorSpec live_sp(
                    ttnn::Shape({1}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                const Tensor live_tbl = Tensor::from_vector(std::vector<std::uint32_t>{s.m_live}, live_sp, &dev);
                const QsaTopkConfig cfg{.order = s.order, .allow_all_visible_shortcut = s.allow_shortcut};
                return Case{.run = [=] { qsa_topk(scores, windows, picks, cfg, live_tbl); }};
            },
        });
    }

    // Reference: ttnn::experimental::topk_large_indices at 500K (131,072 groups, M_live = 1, BFLOAT16).
    t.push_back(Bench{
        .name = "qsa_topk/ref-topk-xl-500k-m1",
        .reps = 20,
        .bytes = 131072.0 * 2.0,
        .make = [](ttnn::MeshDevice& dev) -> Case {
            constexpr std::uint32_t kW = 131104U;
            std::mt19937 rng(4242U);
            std::normal_distribution<float> dist(0.0F, 4.0F);
            std::vector<bfloat16> vals(std::size_t{R} * kW, bfloat16(0.0F));
            for (std::uint32_t c = 0; c < kW; ++c) {
                vals[c] = bfloat16(dist(rng));
            }
            const tt::tt_metal::TensorSpec sp(
                ttnn::Shape({1, 1, R, kW}),
                tt::tt_metal::TensorLayout(
                    DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
            const Tensor scores = Tensor::from_vector(vals, sp, &dev);
            std::vector<std::uint32_t> win(2U * R, 0U);
            win[0] = 0U;
            win[1] = 131072U;
            const tt::tt_metal::TensorSpec win_sp(
                ttnn::Shape({R, 2}),
                tt::tt_metal::TensorLayout(
                    DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
            const Tensor windows = Tensor::from_vector(win, win_sp, &dev);
            return Case{.run = [=] {
                (void)ttnn::experimental::topk_large_indices(
                    scores,
                    kTopK,
                    std::nullopt,
                    std::nullopt,
                    0,
                    std::nullopt,
                    std::nullopt,
                    std::nullopt,
                    std::nullopt,
                    windows);
            }};
        },
    });
}

void add_qsa_scan(Table& t) {
    using ttiom::ops::qsa_scan;
    using ttiom::ops::QsaScanConfig;

    constexpr std::uint32_t kDim = 128U;
    constexpr std::uint32_t kHeads = 4U;
    constexpr std::uint32_t kAlloc16K = 4096U;     // 16K tokens / 4 pooled keys
    constexpr std::uint32_t kAlloc512K = 131104U;  // 512K tokens / 4 + 32 pad

    auto u32_tensor = [](ttnn::MeshDevice& dev, const std::vector<std::uint32_t>& vals, const ttnn::Shape& sh) {
        const tt::tt_metal::TensorSpec sp(
            sh,
            tt::tt_metal::TensorLayout(DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        return Tensor::from_vector(vals, sp, &dev);
    };

    struct ScanSpec {
        std::string name;
        std::uint32_t alloc_t;
        std::uint32_t filled_keys;
        std::uint32_t m_live;
        bool fp32_scores;
        int reps;
    };

    const std::vector<ScanSpec> specs = {
        {"qsa_scan/8k-t16k-bf16-m1", kAlloc16K, 2048U, 1U, false, 50},
        {"qsa_scan/8k-t512k-bf16-m1", kAlloc512K, 2048U, 1U, false, 50},
        {"qsa_scan/8k-bf16-m4", kAlloc512K, 2048U, 4U, false, 50},
        {"qsa_scan/8k-fp32-m1", kAlloc512K, 2048U, 1U, true, 50},
        {"qsa_scan/8k-fp32-m4", kAlloc512K, 2048U, 4U, true, 50},
        {"qsa_scan/256k-bf16-m1", kAlloc512K, 65536U, 1U, false, 20},
        {"qsa_scan/256k-bf16-m4", kAlloc512K, 65536U, 4U, false, 20},
        {"qsa_scan/256k-fp32-m1", kAlloc512K, 65536U, 1U, true, 20},
        {"qsa_scan/256k-fp32-m4", kAlloc512K, 65536U, 4U, true, 20},
        {"qsa_scan/500k-bf16-m1", kAlloc512K, 130048U, 1U, false, 20},
        {"qsa_scan/500k-bf16-m4", kAlloc512K, 130048U, 4U, false, 20},
        {"qsa_scan/500k-fp32-m1", kAlloc512K, 130048U, 1U, true, 20},
        {"qsa_scan/500k-fp32-m4", kAlloc512K, 130048U, 4U, true, 20},
    };

    for (const auto& s : specs) {
        const double k_bytes = static_cast<double>(s.filled_keys / 32U) * 4.0 * 1088.0;
        const double out_bytes =
            static_cast<double>(s.m_live) * static_cast<double>(s.filled_keys) * (s.fp32_scores ? 4.0 : 2.0);
        t.push_back(Bench{
            .name = s.name,
            .reps = s.reps,
            .bytes = k_bytes + out_bytes,
            .make = [s, u32_tensor](ttnn::MeshDevice& dev) -> Case {
                const Tensor ix_q = rnd(dev, {1, kHeads, R, kDim}, DataType::BFLOAT16);
                const Tensor keys =
                    ttnn::zeros(ttnn::Shape({1, 1, s.alloc_t, kDim}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev));
                const Tensor kv_start = u32_tensor(dev, {0U}, ttnn::Shape({1, 1}));
                const Tensor kv_len = u32_tensor(dev, {s.filled_keys}, ttnn::Shape({1, 1}));
                std::vector<std::uint32_t> rlen(R, 0U);
                for (std::uint32_t r = 0; r < s.m_live; ++r) {
                    rlen[r] = s.filled_keys;
                }
                const Tensor row_len = u32_tensor(dev, rlen, ttnn::Shape({R}));
                const Tensor live_tbl = u32_tensor(dev, {s.m_live}, ttnn::Shape({1}));
                const DataType out_dt = s.fp32_scores ? DataType::FLOAT32 : DataType::BFLOAT16;
                const Tensor scores =
                    ttnn::zeros(ttnn::Shape({1, 1, R, s.alloc_t}), out_dt, Layout::ROW_MAJOR, std::ref(dev));
                const QsaScanConfig cfg{.fp32_scores = s.fp32_scores};
                return Case{.run = [=] { qsa_scan(ix_q, keys, kv_start, kv_len, row_len, scores, cfg, live_tbl); }};
            },
        });
    }

    struct BaselineSpec {
        std::string name;
        std::uint32_t filled_keys;
        int reps;
    };
    const std::vector<BaselineSpec> baselines = {
        {"qsa_scan/baseline-dsa-8k", 2048U, 50},
        {"qsa_scan/baseline-dsa-256k", 65536U, 20},
        {"qsa_scan/baseline-dsa-500k", 130048U, 20},
    };
    for (const auto& b : baselines) {
        const double k_bytes = static_cast<double>(b.filled_keys / 32U) * 4.0 * 1088.0;
        const double out_bytes = static_cast<double>(R) * static_cast<double>(b.filled_keys) * 2.0;
        t.push_back(Bench{
            .name = b.name,
            .reps = b.reps,
            .bytes = k_bytes + out_bytes,
            .make = [b, u32_tensor](ttnn::MeshDevice& dev) -> Case {
                const Tensor ix_q = rnd(dev, {1, kHeads, R, kDim}, DataType::BFLOAT16);
                const Tensor keys = ttnn::zeros(
                    ttnn::Shape({1, 1, kAlloc512K, kDim}), DataType::BFLOAT8_B, Layout::TILE, std::ref(dev));
                const tt::tt_metal::TensorSpec w_sp(
                    ttnn::Shape({1, 1, R, kHeads}),
                    tt::tt_metal::TensorLayout(
                        DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{}));
                const Tensor weights = Tensor::from_vector(
                    std::vector<bfloat16>(std::size_t{R} * kHeads, bfloat16(QsaScanConfig{}.head_weight)), w_sp, &dev);
                const Tensor kv_start = u32_tensor(dev, {0U}, ttnn::Shape({1, 1}));
                const Tensor kv_len = u32_tensor(dev, {b.filled_keys}, ttnn::Shape({1, 1}));
                std::vector<std::uint32_t> rlen(R, 0U);
                rlen[0] = b.filled_keys;
                const Tensor row_len = u32_tensor(dev, rlen, ttnn::Shape({R}));
                const ttnn::WormholeComputeKernelConfig score_cfg{
                    .math_fidelity = MathFidelity::HiFi2,
                    .math_approx_mode = false,
                    .fp32_dest_acc_en = false,
                    .packer_l1_acc = false,
                    .dst_full_sync_en = false};
                return Case{.run = [=] {
                    Tensor s = ttnn::experimental::indexer_score_dsa(
                        ix_q,
                        keys,
                        weights,
                        kAlloc512K - 32U,
                        1U,
                        {},
                        score_cfg,
                        std::nullopt,
                        std::nullopt,
                        std::nullopt,
                        std::nullopt,
                        std::nullopt,
                        false,
                        kv_len,
                        row_len,
                        kv_start);
                    s.deallocate();
                }};
            },
        });
    }
}

void add_bfp4_expert_down(Table& t) {
    constexpr std::uint32_t kK = 512;
    constexpr std::uint32_t kN = 2048;
    constexpr std::uint32_t kS = 256;
    constexpr std::uint32_t kP = (kK / 32U) * (kN / 32U);  // 1024 pages = 589,824 B/expert

    const auto weight_bytes = [](std::uint32_t active) {
        return double(active) * double(kP) * double(ttiom::ops::kBfp4ExpertDownPageBytes);
    };

    struct Cfg {
        const char* tag;
        std::uint32_t g;
        std::uint32_t active;
        std::uint32_t m_live;
        bool l1_out;
        bool l1_h;
        int reps;
    };
    constexpr Cfg kCfgs[] = {
        {"g8-m1-dram", 8, 8, 1, false, false, 40},
        {"g8-m1-l1", 8, 8, 1, true, false, 40},
        {"g8-m1-l1-l1h", 8, 8, 1, true, true, 40},
        {"g8-m4-dram", 8, 8, 4, false, false, 40},
        {"g8-m4-l1", 8, 8, 4, true, false, 40},
        {"g8-m4-l1-l1h", 8, 8, 4, true, true, 40},
        {"g32-m1-dram", 32, 32, 1, false, false, 20},
        {"g32-m4-dram", 32, 32, 4, false, false, 20},
        {"g32-m4-l1", 32, 32, 4, true, false, 20},
        {"g32-m4-l1-l1h", 32, 32, 4, true, true, 20},
    };

    for (const Cfg& c : kCfgs) {
        const auto make = [=](ttnn::MeshDevice& d) {
            const Tensor w = ttnn::create_device_tensor(
                mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, kS, kP, ttiom::ops::kBfp4ExpertDownPageWords}), &d);
            const Tensor h_dram = zeros(d, {1, c.g, R, kK}, DataType::BFLOAT16);
            const Tensor h = c.l1_h ? ttnn::to_memory_config(
                                          h_dram,
                                          MemoryConfig(
                                              TensorMemoryLayout::BLOCK_SHARDED,
                                              BufferType::L1,
                                              tt::tt_metal::ShardSpec(
                                                  tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {7, 7})),
                                                  {(c.g / 8U) * 32U, 64U},
                                                  tt::tt_metal::ShardOrientation::ROW_MAJOR)))
                                    : h_dram;
            const std::vector<std::uint32_t> picked = mx_spread(c.active, kS);
            std::vector<std::uint16_t> idx_u16(c.g, ttiom::ops::kBfp4ExpertDownPad);
            for (std::uint32_t i = 0; i < c.active; ++i) {
                idx_u16[i] = static_cast<std::uint16_t>(picked[i]);
            }
            const Tensor idx =
                Tensor::from_vector(idx_u16, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, c.g}), &d);
            const MemoryConfig out_mc = c.l1_out ? ttiom::ops::gr_up_mix_output_l1_memory_config(
                                                       ttiom::ops::dense_stream_device_info(d), DataType::FLOAT32)
                                                 : MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
            const Tensor out = ttnn::create_device_tensor(
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1, 1, R, kN}),
                    tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), out_mc)),
                &d);
            const ttiom::ops::Bfp4ExpertDownConfig cfg{
                .fidelity = MathFidelity::LoFi,
                .m_live = c.m_live,
            };
            return Case{.run = [=] { ttiom::ops::bfp4_expert_down(h, w, idx, out, cfg); }};
        };
        t.push_back({std::format("bfp4_expert_down/{}", c.tag), c.reps, weight_bytes(c.active), make});
    }

    // Paired unfused baseline on the same host (G = 8, K = 512, N = 2048, S = 256, DRAM out).
    {
        constexpr std::uint32_t kG = 8;
        const auto make = [=](ttnn::MeshDevice& d) {
            const std::vector<std::uint32_t> picked = mx_spread(kG, kS);
            const std::vector<std::uint16_t> idx_u16(picked.begin(), picked.end());
            const Tensor idx =
                Tensor::from_vector(idx_u16, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, kG}), &d);
            const Tensor h = zeros(d, {1, kG, R, kK}, DataType::BFLOAT16);
            const Tensor y = zeros(d, {1, kG, R, kN}, DataType::FLOAT32);
            const Tensor out = zeros(d, {1, 1, R, kN}, DataType::FLOAT32);
#if TTIOM_OPBENCH_HAS_BFP4_SLOT_MATMUL
            const Tensor w = ttnn::create_device_tensor(
                mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, kS, kP, ttiom::ops::kBfp4ExpertDownPageWords}), &d);
            return Case{.run = [=] {
                ttiom::ops::bfp4_slot_matmul(ttiom::ops::SlotMode::grouped, h, w, idx, y, MathFidelity::LoFi);
                ttiom::ops::slot_sum(y, out);
            }};
#else
            const Bfp4Slots w = make_bfp4_slots(d, kN, kK, kS);
            const Tensor mask = mx_mask_tensor(d, picked, kS);
            const auto pcfg = bfp4_prog_cfg(d, 1, kN / 32U, 1, 16);
            const auto ccfg = bfp4_compute_cfg(d, false);
            return Case{.run = [=] {
                call_bfp4_sparse(h, w.view, mask, pcfg, true, DataType::FLOAT32, ccfg, y, idx);
                ttiom::ops::slot_sum(y, out);
            }};
#endif
        };
        t.push_back({"bfp4_expert_down/unfused-g8-dram", 20, weight_bytes(kG), make});
    }
}

void add_bfp4_expert_down_with_shared(Table& t) {
    constexpr std::uint32_t kH = ttiom::ops::kExpertSharedK;
    constexpr std::uint32_t kI = ttiom::ops::kExpertSharedInter;
    constexpr std::uint32_t kS = 256U;
    constexpr std::uint32_t kP = (kI / 32U) * (kH / 32U);  // 1024 pages = 589,824 B/expert

    const auto make_packed_zeros = [](ttnn::MeshDevice& d, std::uint32_t k, std::uint32_t n, DataType dt) {
        const auto info = ttiom::ops::dense_stream_device_info(d);
        const auto plan =
            ttiom::ops::plan_dense_stream(k, n, info, ttiom::ops::DenseStreamConfig{}, DataType::BFLOAT16, dt);
        const MemoryConfig w_mc = ttiom::ops::weight_memory_config(plan, d);
        return ttnn::zeros(
            ttnn::Shape({1U, 1U, plan.nt_per_bank * 32U, plan.banks * plan.k}), dt, Layout::TILE, std::ref(d), w_mc);
    };

    const auto make_idx_ring = [](ttnn::MeshDevice& d, std::uint32_t g, std::uint32_t copies) {
        std::vector<Tensor> idxs;
        idxs.reserve(copies);
        const std::uint32_t stride = kS / g;
        for (std::uint32_t c = 0U; c < copies; ++c) {
            std::vector<std::uint16_t> idx_u16(g);
            for (std::uint32_t i = 0U; i < g; ++i) {
                idx_u16[i] = static_cast<std::uint16_t>(((i * stride) + c) % kS);
            }
            idxs.push_back(
                Tensor::from_vector(idx_u16, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1U, 1U, 1U, g}), &d));
        }
        return idxs;
    };

    constexpr double kSharedBytes = 3.0 * double((kH / 32U) * (kI / 32U)) * 2048.0;
    for (const std::uint32_t g : {8U, 32U}) {
        const double down_bytes = double(g) * double(kP) * double(ttiom::ops::kBfp4ExpertDownPageBytes);
        const int reps = (g == 8U) ? 40 : 20;
        for (const std::uint32_t m_live : {1U, 4U}) {
            for (const bool l1 : {true, false}) {
                const char* mem_tag = l1 ? "l1" : "dram";
                const auto make = [=](ttnn::MeshDevice& d) {
                    const auto info = ttiom::ops::dense_stream_device_info(d);
                    const MemoryConfig x_mc =
                        l1 ? ttiom::ops::gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16)
                           : MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
                    const MemoryConfig out_mc =
                        l1 ? ttiom::ops::gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32)
                           : MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
                    const Tensor w_routed = ttnn::create_device_tensor(
                        mx_spec(
                            DataType::UINT32, Layout::ROW_MAJOR, {1U, kS, kP, ttiom::ops::kBfp4ExpertDownPageWords}),
                        &d);
                    const Tensor h = zeros(d, {1U, g, R, kI}, DataType::BFLOAT16);
                    const std::vector<Tensor> idxs = make_idx_ring(d, g, (g == 8U) ? 8U : 4U);
                    const Tensor routed_out =
                        ttnn::zeros(ttnn::Shape({1U, 1U, R, kH}), DataType::FLOAT32, Layout::TILE, std::ref(d), out_mc);
                    const Tensor x =
                        ttnn::zeros(ttnn::Shape({1U, 1U, R, kH}), DataType::BFLOAT16, Layout::TILE, std::ref(d), x_mc);
                    const Tensor shared_out =
                        ttnn::zeros(ttnn::Shape({1U, 1U, R, kH}), DataType::FLOAT32, Layout::TILE, std::ref(d), out_mc);
                    const Tensor w_gate = make_packed_zeros(d, kH, kI, DataType::BFLOAT16);
                    const Tensor w_up = make_packed_zeros(d, kH, kI, DataType::BFLOAT16);
                    const Tensor w_down = make_packed_zeros(d, kI, kH, DataType::BFLOAT16);
                    const Tensor gate = zeros(d, {1U, 1U, R, 1U}, DataType::FLOAT32);
                    const Tensor live = Tensor::from_vector(
                        std::vector<std::uint32_t>{m_live}, mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U}), &d);
                    const ttiom::ops::Bfp4ExpertDownConfig down_cfg{.fidelity = MathFidelity::LoFi, .m_live = m_live};
                    const ttiom::ops::ExpertSharedConfig shared_cfg{
                        .fidelity = MathFidelity::HiFi4,
                        .m_live = m_live,
                        .weight_format = ttiom::ops::WeightFormat::Bf16};
                    const auto step = std::make_shared<std::size_t>(0);
                    return Case{.run = [=] {
                        const Tensor& idx = idxs[(*step)++ % idxs.size()];
                        ttiom::ops::bfp4_expert_down_with_shared(
                            h,
                            w_routed,
                            idx,
                            routed_out,
                            x,
                            w_gate,
                            w_up,
                            w_down,
                            gate,
                            shared_out,
                            down_cfg,
                            shared_cfg,
                            live);
                    }};
                };
                t.push_back(
                    {std::format("bfp4_expert_down_with_shared/bf16-g{}-m{}-{}", g, m_live, mem_tag),
                     reps,
                     down_bytes + kSharedBytes,
                     make});
            }
        }
    }
}

void add_expert_down(Table& t) {
    constexpr std::uint32_t kK = 512;
    constexpr std::uint32_t kN = 2048;
    constexpr std::uint32_t kS = 256;
    constexpr std::uint32_t kP = (kN / 32U) * (kK / 64U);  // 512 Coded Form pages = 557,056 B/expert

    const auto weight_bytes = [](std::uint32_t active) {
        return double(active) * double(kP) * double(ttiom::ops::kExpertDownCodedPageBytes);
    };

    const auto make_idx_ring = [](ttnn::MeshDevice& d, std::uint32_t g, std::uint32_t copies) {
        std::vector<Tensor> idxs;
        idxs.reserve(copies);
        const std::uint32_t stride = kS / g;
        for (std::uint32_t c = 0U; c < copies; ++c) {
            std::vector<std::uint16_t> idx_u16(g);
            for (std::uint32_t i = 0U; i < g; ++i) {
                idx_u16[i] = static_cast<std::uint16_t>(((i * stride) + c) % kS);
            }
            idxs.push_back(
                Tensor::from_vector(idx_u16, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, g}), &d));
        }
        return idxs;
    };

    struct Cfg {
        const char* tag;
        std::uint32_t g;
        std::uint32_t m_live;
        bool l1_out;
        int reps;
    };
    constexpr Cfg kCfgs[] = {
        {"g8-m1-dram", 8, 1, false, 40},
        {"g8-m1-l1", 8, 1, true, 40},
        {"g8-m4-dram", 8, 4, false, 40},
        {"g8-m4-l1", 8, 4, true, 40},
        {"g32-m1-dram", 32, 1, false, 20},
        {"g32-m4-dram", 32, 4, false, 20},
        {"g32-m4-l1", 32, 4, true, 20},
    };

    for (const Cfg& c : kCfgs) {
        const auto make = [=](ttnn::MeshDevice& d) {
            const Tensor w = ttnn::create_device_tensor(
                mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, kS, kP, ttiom::ops::kExpertDownCodedPageWords}), &d);
            const Tensor h = zeros(d, {1, c.g, R, kK}, DataType::BFLOAT16);
            const std::uint32_t copies = (c.g == 8U) ? 8U : 4U;
            const std::vector<Tensor> idxs = make_idx_ring(d, c.g, copies);
            const MemoryConfig out_mc = c.l1_out ? ttiom::ops::gr_up_mix_output_l1_memory_config(
                                                       ttiom::ops::dense_stream_device_info(d), DataType::FLOAT32)
                                                 : MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
            const Tensor out = ttnn::create_device_tensor(
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1, 1, R, kN}),
                    tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), out_mc)),
                &d);
            const ttiom::ops::ExpertDownConfig cfg{.m_live = c.m_live};
            const auto step = std::make_shared<std::size_t>(0);
            return Case{.run = [=] {
                const Tensor& idx = idxs[(*step)++ % idxs.size()];
                ttiom::ops::expert_down(h, w, idx, out, cfg);
            }};
        };
        t.push_back({std::format("expert_down/{}", c.tag), c.reps, weight_bytes(c.g), make});
    }

    // Paired unfused Coded Form baseline on the same host (G = 8, I = 512, H = 2048, S = 256, DRAM out).
    {
        constexpr std::uint32_t kG = 8;
        const auto make = [=](ttnn::MeshDevice& d) {
            const Tensor w = ttnn::create_device_tensor(
                mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1, kS, kP, ttiom::ops::kExpertDownCodedPageWords}), &d);
            const Tensor h = zeros(d, {1, kG, R, kK}, DataType::BFLOAT16);
            const std::vector<Tensor> idxs = make_idx_ring(d, kG, 8U);
            const Tensor y = zeros(d, {1, kG, R, kN}, DataType::FLOAT32);
            const Tensor out = zeros(d, {1, 1, R, kN}, DataType::FLOAT32);
            const auto step = std::make_shared<std::size_t>(0);
            return Case{.run = [=] {
                const Tensor& idx = idxs[(*step)++ % idxs.size()];
                ttiom::ops::mxfp4_matmul(ttiom::ops::Mxfp4Mode::grouped, h, w, idx, y);
                ttiom::ops::slot_sum(y, out);
            }};
        };
        t.push_back({"expert_down/unfused-mxfp4-g8-dram", 20, weight_bytes(kG), make});
    }
}

void add_expert_shared(Table& t) {
    constexpr std::uint32_t kH = ttiom::ops::kExpertSharedK;
    constexpr std::uint32_t kI = ttiom::ops::kExpertSharedInter;

    const auto make_packed_zeros = [](ttnn::MeshDevice& d, std::uint32_t k, std::uint32_t n, DataType dt) {
        const auto info = ttiom::ops::dense_stream_device_info(d);
        const auto plan =
            ttiom::ops::plan_dense_stream(k, n, info, ttiom::ops::DenseStreamConfig{}, DataType::BFLOAT16, dt);
        const MemoryConfig w_mc = ttiom::ops::weight_memory_config(plan, d);
        return ttnn::zeros(
            ttnn::Shape({1U, 1U, plan.nt_per_bank * 32U, plan.banks * plan.k}), dt, Layout::TILE, std::ref(d), w_mc);
    };

    for (const bool bfp8 : {false, true}) {
        const DataType w_dt = bfp8 ? DataType::BFLOAT8_B : DataType::BFLOAT16;
        const char* dt_tag = bfp8 ? "bfp8" : "bf16";
        const double tile_bytes = bfp8 ? 1088.0 : 2048.0;
        const double shared_bytes = 3.0 * double((kH / 32U) * (kI / 32U)) * tile_bytes;

        for (const std::uint32_t m_live : {1U, 4U}) {
            for (const bool l1 : {true, false}) {
                const char* mem_tag = l1 ? "l1" : "dram";
                const auto make = [=](ttnn::MeshDevice& d) {
                    const auto info = ttiom::ops::dense_stream_device_info(d);
                    const MemoryConfig x_mc =
                        l1 ? ttiom::ops::gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16)
                           : MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
                    const MemoryConfig out_mc =
                        l1 ? ttiom::ops::gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32)
                           : MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
                    const Tensor x =
                        ttnn::zeros(ttnn::Shape({1U, 1U, R, kH}), DataType::BFLOAT16, Layout::TILE, std::ref(d), x_mc);
                    const Tensor out =
                        ttnn::zeros(ttnn::Shape({1U, 1U, R, kH}), DataType::FLOAT32, Layout::TILE, std::ref(d), out_mc);
                    const Tensor w_gate = make_packed_zeros(d, kH, kI, w_dt);
                    const Tensor w_up = make_packed_zeros(d, kH, kI, w_dt);
                    const Tensor w_down = make_packed_zeros(d, kI, kH, w_dt);
                    const Tensor gate = zeros(d, {1U, 1U, R, 1U}, DataType::FLOAT32);
                    const Tensor live = Tensor::from_vector(
                        std::vector<std::uint32_t>{m_live}, mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U}), &d);
                    const ttiom::ops::ExpertSharedConfig cfg{.m_live = m_live};
                    return Case{
                        .run = [=] { ttiom::ops::expert_shared(x, w_gate, w_up, w_down, gate, out, cfg, live); }};
                };
                t.push_back({std::format("expert_shared/{}-m{}-{}", dt_tag, m_live, mem_tag), 40, shared_bytes, make});
            }
        }
    }

    // Q8Code (rotating weights + scales across 40 layers via capped_copies):
    //   3 * 1,024 tiles: code = 3,145,728 B (1024 B/tile), exp = 196,608 B (64 B/tile), scale = 196,608 B (64 B/tile)
    //   total = 3,538,944 B (3.375 MiB/layer; 135.00 MiB across 40 layers).
    constexpr double kQ8Tiles = 3.0 * double((kH / 32U) * (kI / 32U));
    constexpr double kQ8CodeBytes = kQ8Tiles * 1024.0;
    constexpr double kQ8ExpBytes = kQ8Tiles * 64.0;
    constexpr double kQ8ScaleBytes = kQ8Tiles * 64.0;
    constexpr double kQ8TotalBytes = kQ8CodeBytes + kQ8ExpBytes + kQ8ScaleBytes;
    for (const std::uint32_t m_live : {1U, 4U}) {
        for (const bool l1 : {true, false}) {
            const char* mem_tag = l1 ? "l1" : "dram";
            const auto make = [=](ttnn::MeshDevice& d) {
                const auto info = ttiom::ops::dense_stream_device_info(d);
                const MemoryConfig x_mc = l1 ? ttiom::ops::gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16)
                                             : MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
                const MemoryConfig out_mc = l1 ? ttiom::ops::gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32)
                                               : MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
                const Tensor x =
                    ttnn::zeros(ttnn::Shape({1U, 1U, R, kH}), DataType::BFLOAT16, Layout::TILE, std::ref(d), x_mc);
                const Tensor out =
                    ttnn::zeros(ttnn::Shape({1U, 1U, R, kH}), DataType::FLOAT32, Layout::TILE, std::ref(d), out_mc);
                const auto gu_plan = ttiom::ops::plan_q8_code_matmul(kH, kI, info);
                const auto dn_plan = ttiom::ops::plan_q8_code_matmul(kI, kH, info);
                const MemoryConfig gu_w_mc = ttiom::ops::q8_code_weight_memory_config(gu_plan, d);
                const MemoryConfig gu_s_mc = ttiom::ops::q8_code_scale_memory_config(gu_plan, d);
                const MemoryConfig dn_w_mc = ttiom::ops::q8_code_weight_memory_config(dn_plan, d);
                const MemoryConfig dn_s_mc = ttiom::ops::q8_code_scale_memory_config(dn_plan, d);
                const std::uint32_t copies = capped_copies(d, 40U, kQ8TotalBytes);
                std::vector<Tensor> wg, wu, wd, sg, su, sd;
                wg.reserve(copies);
                wu.reserve(copies);
                wd.reserve(copies);
                sg.reserve(copies);
                su.reserve(copies);
                sd.reserve(copies);
                for (std::uint32_t c = 0U; c < copies; ++c) {
                    wg.push_back(ttnn::zeros(
                        ttnn::Shape({1U, 1U, gu_plan.geometry.nt_per_bank * 32U, gu_plan.geometry.banks * kH}),
                        DataType::BFLOAT8_B,
                        Layout::TILE,
                        std::ref(d),
                        gu_w_mc));
                    wu.push_back(ttnn::zeros(
                        ttnn::Shape({1U, 1U, gu_plan.geometry.nt_per_bank * 32U, gu_plan.geometry.banks * kH}),
                        DataType::BFLOAT8_B,
                        Layout::TILE,
                        std::ref(d),
                        gu_w_mc));
                    wd.push_back(ttnn::zeros(
                        ttnn::Shape({1U, 1U, dn_plan.geometry.nt_per_bank * 32U, dn_plan.geometry.banks * kI}),
                        DataType::BFLOAT8_B,
                        Layout::TILE,
                        std::ref(d),
                        dn_w_mc));
                    sg.push_back(ttnn::zeros(
                        ttnn::Shape(
                            {1U, 1U, gu_plan.geometry.nt_per_bank, gu_plan.geometry.banks * gu_plan.geometry.kt * 32U}),
                        DataType::UINT16,
                        Layout::ROW_MAJOR,
                        std::ref(d),
                        gu_s_mc));
                    su.push_back(ttnn::zeros(
                        ttnn::Shape(
                            {1U, 1U, gu_plan.geometry.nt_per_bank, gu_plan.geometry.banks * gu_plan.geometry.kt * 32U}),
                        DataType::UINT16,
                        Layout::ROW_MAJOR,
                        std::ref(d),
                        gu_s_mc));
                    sd.push_back(ttnn::zeros(
                        ttnn::Shape(
                            {1U, 1U, dn_plan.geometry.nt_per_bank, dn_plan.geometry.banks * dn_plan.geometry.kt * 32U}),
                        DataType::UINT16,
                        Layout::ROW_MAJOR,
                        std::ref(d),
                        dn_s_mc));
                }
                const Tensor gate = zeros(d, {1U, 1U, R, 1U}, DataType::FLOAT32);
                const Tensor live = Tensor::from_vector(
                    std::vector<std::uint32_t>{m_live}, mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U}), &d);
                const ttiom::ops::ExpertSharedConfig cfg{
                    .fidelity = tt::tt_metal::MathFidelity::HiFi4,
                    .m_live = m_live,
                    .weight_format = ttiom::ops::WeightFormat::Q8Code};
                const auto cursor = std::make_shared<std::size_t>(0);
                return Case{.run = [=] {
                    const std::size_t idx = (*cursor)++ % wg.size();
                    const ttiom::ops::ExpertSharedScales scales{
                        .w_gate_scales = sg[idx], .w_up_scales = su[idx], .w_down_scales = sd[idx]};
                    ttiom::ops::expert_shared(x, wg[idx], wu[idx], wd[idx], gate, out, cfg, live, scales);
                }};
            };
            t.push_back({std::format("expert_shared/q8-m{}-{}", m_live, mem_tag), 40, kQ8TotalBytes, make});
        }
    }
}

void add_expert_down_with_shared(Table& t) {
    constexpr std::uint32_t kH = ttiom::ops::kExpertSharedK;
    constexpr std::uint32_t kI = ttiom::ops::kExpertSharedInter;
    constexpr std::uint32_t kS = 256U;
    constexpr std::uint32_t kP = (kH / 32U) * (kI / 64U);

    const auto make_packed_zeros = [](ttnn::MeshDevice& d, std::uint32_t k, std::uint32_t n, DataType dt) {
        const auto info = ttiom::ops::dense_stream_device_info(d);
        const auto plan =
            ttiom::ops::plan_dense_stream(k, n, info, ttiom::ops::DenseStreamConfig{}, DataType::BFLOAT16, dt);
        const MemoryConfig w_mc = ttiom::ops::weight_memory_config(plan, d);
        return ttnn::zeros(
            ttnn::Shape({1U, 1U, plan.nt_per_bank * 32U, plan.banks * plan.k}), dt, Layout::TILE, std::ref(d), w_mc);
    };

    const auto make_idx_ring = [](ttnn::MeshDevice& d, std::uint32_t g, std::uint32_t copies) {
        std::vector<Tensor> idxs;
        idxs.reserve(copies);
        const std::uint32_t stride = kS / g;
        for (std::uint32_t c = 0U; c < copies; ++c) {
            std::vector<std::uint16_t> idx_u16(g);
            for (std::uint32_t i = 0U; i < g; ++i) {
                idx_u16[i] = static_cast<std::uint16_t>(((i * stride) + c) % kS);
            }
            idxs.push_back(
                Tensor::from_vector(idx_u16, mx_spec(DataType::UINT16, Layout::ROW_MAJOR, {1U, 1U, 1U, g}), &d));
        }
        return idxs;
    };

    for (const bool bfp8 : {false, true}) {
        const DataType w_dt = bfp8 ? DataType::BFLOAT8_B : DataType::BFLOAT16;
        const char* dt_tag = bfp8 ? "bfp8" : "bf16";
        const double tile_bytes = bfp8 ? 1088.0 : 2048.0;
        const double shared_bytes = 3.0 * double((kH / 32U) * (kI / 32U)) * tile_bytes;

        for (const std::uint32_t g : {8U, 32U}) {
            const double down_bytes = double(g) * double(kP) * double(ttiom::ops::kExpertDownCodedPageBytes);
            const int reps = (g == 8U) ? 40 : 20;
            for (const std::uint32_t m_live : {1U, 4U}) {
                for (const bool l1 : {true, false}) {
                    const char* mem_tag = l1 ? "l1" : "dram";
                    const auto make = [=](ttnn::MeshDevice& d) {
                        const auto info = ttiom::ops::dense_stream_device_info(d);
                        const MemoryConfig x_mc =
                            l1 ? ttiom::ops::gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16)
                               : MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
                        const MemoryConfig out_mc =
                            l1 ? ttiom::ops::gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32)
                               : MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
                        const Tensor w_routed = ttnn::create_device_tensor(
                            mx_spec(
                                DataType::UINT32,
                                Layout::ROW_MAJOR,
                                {1U, kS, kP, ttiom::ops::kExpertDownCodedPageWords}),
                            &d);
                        const Tensor h = zeros(d, {1U, g, R, kI}, DataType::BFLOAT16);
                        const std::vector<Tensor> idxs = make_idx_ring(d, g, (g == 8U) ? 8U : 4U);
                        const Tensor routed_out = ttnn::zeros(
                            ttnn::Shape({1U, 1U, R, kH}), DataType::FLOAT32, Layout::TILE, std::ref(d), out_mc);
                        const Tensor x = ttnn::zeros(
                            ttnn::Shape({1U, 1U, R, kH}), DataType::BFLOAT16, Layout::TILE, std::ref(d), x_mc);
                        const Tensor shared_out = ttnn::zeros(
                            ttnn::Shape({1U, 1U, R, kH}), DataType::FLOAT32, Layout::TILE, std::ref(d), out_mc);
                        const Tensor w_gate = make_packed_zeros(d, kH, kI, w_dt);
                        const Tensor w_up = make_packed_zeros(d, kH, kI, w_dt);
                        const Tensor w_down = make_packed_zeros(d, kI, kH, w_dt);
                        const Tensor gate = zeros(d, {1U, 1U, R, 1U}, DataType::FLOAT32);
                        const Tensor live = Tensor::from_vector(
                            std::vector<std::uint32_t>{m_live}, mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U}), &d);
                        const ttiom::ops::ExpertDownConfig down_cfg{.m_live = m_live};
                        const ttiom::ops::ExpertSharedConfig shared_cfg{.m_live = m_live};
                        const auto step = std::make_shared<std::size_t>(0);
                        return Case{.run = [=] {
                            const Tensor& idx = idxs[(*step)++ % idxs.size()];
                            ttiom::ops::expert_down_with_shared(
                                h,
                                w_routed,
                                idx,
                                routed_out,
                                x,
                                w_gate,
                                w_up,
                                w_down,
                                gate,
                                shared_out,
                                down_cfg,
                                shared_cfg,
                                live);
                        }};
                    };
                    t.push_back(
                        {std::format("expert_down_with_shared/{}-g{}-m{}-{}", dt_tag, g, m_live, mem_tag),
                         reps,
                         down_bytes + shared_bytes,
                         make});
                }
            }
        }
    }

    // Q8Code Layout 2b (rotating shared weights + scales across 40 layers via capped_copies):
    //   code = 3,145,728 B, exp = 196,608 B, scale = 196,608 B -> 3,538,944 B/layer.
    constexpr double kQ8Tiles = 3.0 * double((kH / 32U) * (kI / 32U));
    constexpr double kQ8SharedBytes = kQ8Tiles * (1024.0 + 64.0 + 64.0);
    for (const std::uint32_t g : {8U, 32U}) {
        const double down_bytes = double(g) * double(kP) * double(ttiom::ops::kExpertDownCodedPageBytes);
        const int reps = (g == 8U) ? 40 : 20;
        for (const std::uint32_t m_live : {1U, 4U}) {
            for (const bool l1 : {true, false}) {
                const char* mem_tag = l1 ? "l1" : "dram";
                const auto make = [=](ttnn::MeshDevice& d) {
                    const auto info = ttiom::ops::dense_stream_device_info(d);
                    const MemoryConfig x_mc =
                        l1 ? ttiom::ops::gr_up_mix_output_l1_memory_config(info, DataType::BFLOAT16)
                           : MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
                    const MemoryConfig out_mc =
                        l1 ? ttiom::ops::gr_up_mix_output_l1_memory_config(info, DataType::FLOAT32)
                           : MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
                    const Tensor w_routed = ttnn::create_device_tensor(
                        mx_spec(
                            DataType::UINT32, Layout::ROW_MAJOR, {1U, kS, kP, ttiom::ops::kExpertDownCodedPageWords}),
                        &d);
                    const Tensor h = zeros(d, {1U, g, R, kI}, DataType::BFLOAT16);
                    const std::vector<Tensor> idxs = make_idx_ring(d, g, (g == 8U) ? 8U : 4U);
                    const Tensor routed_out =
                        ttnn::zeros(ttnn::Shape({1U, 1U, R, kH}), DataType::FLOAT32, Layout::TILE, std::ref(d), out_mc);
                    const Tensor x =
                        ttnn::zeros(ttnn::Shape({1U, 1U, R, kH}), DataType::BFLOAT16, Layout::TILE, std::ref(d), x_mc);
                    const Tensor shared_out =
                        ttnn::zeros(ttnn::Shape({1U, 1U, R, kH}), DataType::FLOAT32, Layout::TILE, std::ref(d), out_mc);
                    const auto gu_plan = ttiom::ops::plan_q8_code_matmul(kH, kI, info);
                    const auto dn_plan = ttiom::ops::plan_q8_code_matmul(kI, kH, info);
                    const MemoryConfig gu_w_mc = ttiom::ops::q8_code_weight_memory_config(gu_plan, d);
                    const MemoryConfig gu_s_mc = ttiom::ops::q8_code_scale_memory_config(gu_plan, d);
                    const MemoryConfig dn_w_mc = ttiom::ops::q8_code_weight_memory_config(dn_plan, d);
                    const MemoryConfig dn_s_mc = ttiom::ops::q8_code_scale_memory_config(dn_plan, d);
                    const std::uint32_t copies = capped_copies(d, 40U, kQ8SharedBytes);
                    std::vector<Tensor> wg, wu, wd, sg, su, sd;
                    wg.reserve(copies);
                    wu.reserve(copies);
                    wd.reserve(copies);
                    sg.reserve(copies);
                    su.reserve(copies);
                    sd.reserve(copies);
                    for (std::uint32_t c = 0U; c < copies; ++c) {
                        wg.push_back(ttnn::zeros(
                            ttnn::Shape({1U, 1U, gu_plan.geometry.nt_per_bank * 32U, gu_plan.geometry.banks * kH}),
                            DataType::BFLOAT8_B,
                            Layout::TILE,
                            std::ref(d),
                            gu_w_mc));
                        wu.push_back(ttnn::zeros(
                            ttnn::Shape({1U, 1U, gu_plan.geometry.nt_per_bank * 32U, gu_plan.geometry.banks * kH}),
                            DataType::BFLOAT8_B,
                            Layout::TILE,
                            std::ref(d),
                            gu_w_mc));
                        wd.push_back(ttnn::zeros(
                            ttnn::Shape({1U, 1U, dn_plan.geometry.nt_per_bank * 32U, dn_plan.geometry.banks * kI}),
                            DataType::BFLOAT8_B,
                            Layout::TILE,
                            std::ref(d),
                            dn_w_mc));
                        sg.push_back(ttnn::zeros(
                            ttnn::Shape(
                                {1U,
                                 1U,
                                 gu_plan.geometry.nt_per_bank,
                                 gu_plan.geometry.banks * gu_plan.geometry.kt * 32U}),
                            DataType::UINT16,
                            Layout::ROW_MAJOR,
                            std::ref(d),
                            gu_s_mc));
                        su.push_back(ttnn::zeros(
                            ttnn::Shape(
                                {1U,
                                 1U,
                                 gu_plan.geometry.nt_per_bank,
                                 gu_plan.geometry.banks * gu_plan.geometry.kt * 32U}),
                            DataType::UINT16,
                            Layout::ROW_MAJOR,
                            std::ref(d),
                            gu_s_mc));
                        sd.push_back(ttnn::zeros(
                            ttnn::Shape(
                                {1U,
                                 1U,
                                 dn_plan.geometry.nt_per_bank,
                                 dn_plan.geometry.banks * dn_plan.geometry.kt * 32U}),
                            DataType::UINT16,
                            Layout::ROW_MAJOR,
                            std::ref(d),
                            dn_s_mc));
                    }
                    const Tensor gate = zeros(d, {1U, 1U, R, 1U}, DataType::FLOAT32);
                    const Tensor live = Tensor::from_vector(
                        std::vector<std::uint32_t>{m_live}, mx_spec(DataType::UINT32, Layout::ROW_MAJOR, {1U}), &d);
                    const ttiom::ops::ExpertDownConfig down_cfg{.m_live = m_live};
                    const ttiom::ops::ExpertSharedConfig shared_cfg{
                        .fidelity = tt::tt_metal::MathFidelity::HiFi4,
                        .m_live = m_live,
                        .weight_format = ttiom::ops::WeightFormat::Q8Code};
                    const auto step = std::make_shared<std::size_t>(0);
                    return Case{.run = [=] {
                        const std::size_t s = (*step)++;
                        const Tensor& idx = idxs[s % idxs.size()];
                        const std::size_t widx = s % wg.size();
                        const ttiom::ops::ExpertSharedScales scales{
                            .w_gate_scales = sg[widx], .w_up_scales = su[widx], .w_down_scales = sd[widx]};
                        ttiom::ops::expert_down_with_shared(
                            h,
                            w_routed,
                            idx,
                            routed_out,
                            x,
                            wg[widx],
                            wu[widx],
                            wd[widx],
                            gate,
                            shared_out,
                            down_cfg,
                            shared_cfg,
                            live,
                            scales);
                    }};
                };
                t.push_back(
                    {std::format("expert_down_with_shared/q8-g{}-m{}-{}", g, m_live, mem_tag),
                     reps,
                     down_bytes + kQ8SharedBytes,
                     make});
            }
        }
    }
}

void add_route_topk(Table& t) {
    using ttiom::ops::route_topk;
    using ttiom::ops::RouteTopkBTable;
    using ttiom::ops::RouteTopkConfig;

    constexpr int kReps = 200;
    constexpr std::uint32_t kLayers = 41U;
    constexpr std::uint32_t kExperts = 256U;

    struct RouteSpec {
        std::string name;
        std::uint32_t m_live_cap;
        std::uint32_t m_live;
        std::uint32_t groups;
        bool with_b_tables;
        bool clear_unused_rows;
        std::uint32_t eligible;
    };

    const std::vector<RouteSpec> specs = {
        {"route_topk/g8-b-tables", 1U, 1U, 8U, true, false, 1U},
        {"route_topk/g8-b-tables-clear", 1U, 1U, 8U, true, true, 1U},
        {"route_topk/picks-only", 1U, 1U, 8U, false, false, 1U},
        {"route_topk/noop-ineligible", 1U, 1U, 8U, true, false, 0U},
        {"route_topk/m4-g32-b-tables", 4U, 4U, 32U, true, false, 1U},
        {"route_topk/m4-g32-b-tables-clear", 4U, 4U, 32U, true, true, 1U},
        {"route_topk/m4-picks-only", 4U, 4U, 32U, false, false, 1U},
        {"route_topk/m4-noop-ineligible", 4U, 4U, 32U, true, false, 0U},
        {"route_topk/m16-g128-b-tables", 16U, 16U, 128U, true, false, 1U},
        {"route_topk/m16-g128-b-tables-clear", 16U, 16U, 128U, true, true, 1U},
        {"route_topk/m16-picks-only", 16U, 16U, 128U, false, false, 1U},
        {"route_topk/m16-noop-ineligible", 16U, 16U, 128U, true, false, 0U},
    };

    for (const auto& s : specs) {
        t.push_back(Bench{
            .name = s.name,
            .reps = kReps,
            .bytes = 0.0,
            .make = [s](ttnn::MeshDevice& dev) -> Case {
                std::mt19937 rng(20261220U);
                std::uniform_real_distribution<float> dist(1e-5F, 1.0F);
                std::vector<float> probs_host(std::size_t{R} * kExperts, 0.0F);
                for (std::uint32_t r = 0; r < s.m_live; ++r) {
                    for (std::uint32_t c = 0; c < kExperts; ++c) {
                        probs_host[std::size_t{r} * kExperts + c] = dist(rng);
                    }
                }
                std::vector<std::uint16_t> smap_host(std::size_t{kLayers} * kExperts);
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    for (std::uint32_t e = 0; e < kExperts; ++e) {
                        smap_host[std::size_t{l} * kExperts + e] = static_cast<std::uint16_t>((e * 37U + l) % kExperts);
                    }
                }
                const tt::tt_metal::TensorSpec probs_sp(
                    ttnn::Shape({1, 1, R, kExperts}),
                    tt::tt_metal::TensorLayout(
                        DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{}));
                const tt::tt_metal::TensorSpec live_sp(
                    ttnn::Shape({1}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                const tt::tt_metal::TensorSpec smap_sp(
                    ttnn::Shape({kLayers, kExperts}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                const tt::tt_metal::TensorSpec elig_sp(
                    ttnn::Shape({kLayers}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                const tt::tt_metal::TensorSpec picks_sp(
                    ttnn::Shape({kLayers, s.m_live_cap, 16}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                const tt::tt_metal::TensorSpec idx_sp(
                    ttnn::Shape({1, 1, 1, s.groups}),
                    tt::tt_metal::TensorLayout(
                        DataType::UINT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
                const tt::tt_metal::TensorSpec gw_sp(
                    ttnn::Shape({1, s.groups, R, 1}),
                    tt::tt_metal::TensorLayout(
                        DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{}));

                const Tensor probs = Tensor::from_vector(probs_host, probs_sp, &dev);
                const Tensor live_rows = Tensor::from_vector(std::vector<std::uint32_t>{s.m_live}, live_sp, &dev);
                const Tensor slot_map = Tensor::from_vector(smap_host, smap_sp, &dev);
                const Tensor eligibility =
                    Tensor::from_vector(std::vector<std::uint32_t>(kLayers, s.eligible), elig_sp, &dev);
                const Tensor picks_out = Tensor::from_vector(
                    std::vector<std::uint32_t>(std::size_t{kLayers} * s.m_live_cap * 16U, 0U), picks_sp, &dev);

                std::optional<RouteTopkBTable> bt;
                if (s.with_b_tables) {
                    const Tensor idx = Tensor::from_vector(std::vector<std::uint16_t>(s.groups, 0xFFFFU), idx_sp, &dev);
                    const Tensor gw =
                        Tensor::from_vector(std::vector<float>(std::size_t{s.groups} * R, 0.0F), gw_sp, &dev);
                    bt = RouteTopkBTable{
                        .idx = idx,
                        .group_weights = gw,
                        .pad_with_last = false,
                        .clear_unused_rows = s.clear_unused_rows,
                    };
                }
                const RouteTopkConfig cfg{.layer = 5U, .m_live_cap = s.m_live_cap};
                return Case{.run = [=] { route_topk(probs, live_rows, slot_map, eligibility, picks_out, bt, cfg); }};
            },
        });
    }

    // Disjoint-core concurrent route_topk || expert_shared (bf16 shared weights, Direct16c L1 x/out).
    for (const auto& [tag, cap, groups] : std::array<std::tuple<const char*, std::uint32_t, std::uint32_t>, 2>{
             {{"route_topk_with_shared/bf16-g8-m1-l1", 1U, 8U}, {"route_topk_with_shared/bf16-g32-m4-l1", 4U, 32U}}}) {
        t.push_back(Bench{
            .name = tag,
            .reps = 40,
            .bytes = 3.0 * 2048.0 * 512.0 * 2.0,
            .make = [cap, groups](ttnn::MeshDevice& dev) -> Case {
                const auto dev_info = ttiom::ops::dense_stream_device_info(dev);
                const MemoryConfig l1_bf16 =
                    ttiom::ops::gr_up_mix_output_l1_memory_config(dev_info, DataType::BFLOAT16);
                const MemoryConfig l1_fp32 = ttiom::ops::gr_up_mix_output_l1_memory_config(dev_info, DataType::FLOAT32);
                const auto make_w = [&](std::uint32_t k, std::uint32_t n) {
                    const auto plan = ttiom::ops::plan_dense_stream(
                        k, n, dev_info, ttiom::ops::DenseStreamConfig{}, DataType::BFLOAT16, DataType::BFLOAT16);
                    return ttnn::create_device_tensor(
                        tt::tt_metal::TensorSpec(
                            ttnn::Shape({1U, 1U, plan.nt_per_bank * 32U, plan.banks * plan.k}),
                            tt::tt_metal::TensorLayout(
                                DataType::BFLOAT16,
                                tt::tt_metal::PageConfig(Layout::TILE),
                                ttiom::ops::weight_memory_config(plan, dev))),
                        &dev);
                };
                const Tensor wg = make_w(2048U, 512U);
                const Tensor wu = make_w(2048U, 512U);
                const Tensor wd = make_w(512U, 2048U);
                const Tensor x = ttnn::to_memory_config(zeros(dev, {1U, 1U, R, 2048U}, DataType::BFLOAT16), l1_bf16);
                const Tensor sg = zeros(dev, {1U, 1U, R, 1U}, DataType::FLOAT32);
                const Tensor sh_out = ttnn::create_device_tensor(
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1U, 1U, R, 2048U}),
                        tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), l1_fp32)),
                    &dev);
                const Tensor probs = zeros(dev, {1U, 1U, R, kExperts}, DataType::FLOAT32);
                const Tensor live_rows = Tensor::from_vector(
                    std::vector<std::uint32_t>{cap},
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor slot_map = Tensor::from_vector(
                    std::vector<std::uint16_t>(std::size_t{kLayers} * kExperts, 0U),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({kLayers, kExperts}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor eligibility = Tensor::from_vector(
                    std::vector<std::uint32_t>(kLayers, 1U),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({kLayers}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor picks_out = Tensor::from_vector(
                    std::vector<std::uint32_t>(std::size_t{kLayers} * cap * 16U, 0U),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({kLayers, cap, 16}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor idx = Tensor::from_vector(
                    std::vector<std::uint16_t>(groups, 0xFFFFU),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, 1, 1, groups}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor gw = zeros(dev, {1U, groups, R, 1U}, DataType::FLOAT32);
                const RouteTopkBTable bt{.idx = idx, .group_weights = gw, .clear_unused_rows = true};
                const RouteTopkConfig rcfg{.layer = 5U, .m_live_cap = cap};
                const ttiom::ops::ExpertSharedConfig scfg{.m_live = cap};
                return Case{.run = [=] {
                    ttiom::ops::route_topk_with_shared(
                        probs,
                        live_rows,
                        slot_map,
                        eligibility,
                        picks_out,
                        x,
                        wg,
                        wu,
                        wd,
                        sg,
                        sh_out,
                        bt,
                        rcfg,
                        scfg,
                        std::nullopt,
                        live_rows);
                }};
            },
        });
    }

    // Fused 16-core router_proj_topk (L1 Direct16c x, bf16 HiFi4 router weight, L1 top-8 epilogue).
    for (const auto& [tag, cap, groups] : std::array<std::tuple<const char*, std::uint32_t, std::uint32_t>, 2>{
             {{"router_proj_topk/bf16-g8-m1-l1", 1U, 8U}, {"router_proj_topk/bf16-g32-m4-l1", 4U, 32U}}}) {
        t.push_back(Bench{
            .name = tag,
            .reps = 40,
            .bytes = 2048.0 * 288.0 * 2.0,
            .make = [cap, groups](ttnn::MeshDevice& dev) -> Case {
                const auto dev_info = ttiom::ops::dense_stream_device_info(dev);
                const MemoryConfig l1_bf16 =
                    ttiom::ops::gr_up_mix_output_l1_memory_config(dev_info, DataType::BFLOAT16);
                const ttiom::ops::RouterProjConfig pcfg{.fidelity = MathFidelity::HiFi4, .m_live = cap};
                const auto rplan = ttiom::ops::plan_router_proj(
                    ttiom::ops::kRouterProjK, ttiom::ops::kRouterProjN, dev_info, pcfg, DataType::BFLOAT16);
                const Tensor w_packed = ttnn::create_device_tensor(
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1U, 1U, ttiom::ops::kRouterProjN, ttiom::ops::kRouterProjK}),
                        tt::tt_metal::TensorLayout(
                            DataType::BFLOAT16,
                            tt::tt_metal::PageConfig(Layout::TILE),
                            ttiom::ops::router_proj_weight_memory_config(rplan, dev))),
                    &dev);
                const Tensor x = ttnn::to_memory_config(zeros(dev, {1U, 1U, R, 2048U}, DataType::BFLOAT16), l1_bf16);
                const Tensor sg = zeros(dev, {1U, 1U, R, 1U}, DataType::FLOAT32);
                const Tensor live_rows = Tensor::from_vector(
                    std::vector<std::uint32_t>{cap},
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor slot_map = Tensor::from_vector(
                    std::vector<std::uint16_t>(std::size_t{kLayers} * kExperts, 0U),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({kLayers, kExperts}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor eligibility = Tensor::from_vector(
                    std::vector<std::uint32_t>(kLayers, 1U),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({kLayers}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor picks_out = Tensor::from_vector(
                    std::vector<std::uint32_t>(std::size_t{kLayers} * cap * 16U, 0U),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({kLayers, cap, 16}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor idx = Tensor::from_vector(
                    std::vector<std::uint16_t>(groups, 0xFFFFU),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, 1, 1, groups}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor gw = zeros(dev, {1U, groups, R, 1U}, DataType::FLOAT32);
                const RouteTopkBTable bt{.idx = idx, .group_weights = gw, .clear_unused_rows = true};
                const RouteTopkConfig rcfg{.layer = 5U, .m_live_cap = cap};
                return Case{.run = [=] {
                    ttiom::ops::router_proj_topk(
                        x, w_packed, sg, live_rows, slot_map, eligibility, picks_out, bt, pcfg, rcfg);
                }};
            },
        });
    }

    // Disjoint 32-core router_proj_topk || expert_shared (Direct16c L1 x/out, bf16 weights).
    for (const auto& [tag, cap, groups] : std::array<std::tuple<const char*, std::uint32_t, std::uint32_t>, 2>{
             {{"router_proj_topk_with_shared/bf16-g8-m1-l1", 1U, 8U},
              {"router_proj_topk_with_shared/bf16-g32-m4-l1", 4U, 32U}}}) {
        t.push_back(Bench{
            .name = tag,
            .reps = 40,
            .bytes = (2048.0 * 288.0 + 3.0 * 2048.0 * 512.0) * 2.0,
            .make = [cap, groups](ttnn::MeshDevice& dev) -> Case {
                const auto dev_info = ttiom::ops::dense_stream_device_info(dev);
                const MemoryConfig l1_bf16 =
                    ttiom::ops::gr_up_mix_output_l1_memory_config(dev_info, DataType::BFLOAT16);
                const MemoryConfig l1_fp32 = ttiom::ops::gr_up_mix_output_l1_memory_config(dev_info, DataType::FLOAT32);
                const ttiom::ops::RouterProjConfig pcfg{.fidelity = MathFidelity::HiFi4, .m_live = cap};
                const auto rplan = ttiom::ops::plan_router_proj(
                    ttiom::ops::kRouterProjK, ttiom::ops::kRouterProjN, dev_info, pcfg, DataType::BFLOAT16);
                const Tensor w_packed = ttnn::create_device_tensor(
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1U, 1U, ttiom::ops::kRouterProjN, ttiom::ops::kRouterProjK}),
                        tt::tt_metal::TensorLayout(
                            DataType::BFLOAT16,
                            tt::tt_metal::PageConfig(Layout::TILE),
                            ttiom::ops::router_proj_weight_memory_config(rplan, dev))),
                    &dev);
                const auto make_w = [&](std::uint32_t k, std::uint32_t n) {
                    const auto plan = ttiom::ops::plan_dense_stream(
                        k, n, dev_info, ttiom::ops::DenseStreamConfig{}, DataType::BFLOAT16, DataType::BFLOAT16);
                    return ttnn::create_device_tensor(
                        tt::tt_metal::TensorSpec(
                            ttnn::Shape({1U, 1U, plan.nt_per_bank * 32U, plan.banks * plan.k}),
                            tt::tt_metal::TensorLayout(
                                DataType::BFLOAT16,
                                tt::tt_metal::PageConfig(Layout::TILE),
                                ttiom::ops::weight_memory_config(plan, dev))),
                        &dev);
                };
                const Tensor wg = make_w(2048U, 512U);
                const Tensor wu = make_w(2048U, 512U);
                const Tensor wd = make_w(512U, 2048U);
                const Tensor x = ttnn::to_memory_config(zeros(dev, {1U, 1U, R, 2048U}, DataType::BFLOAT16), l1_bf16);
                const Tensor sg = zeros(dev, {1U, 1U, R, 1U}, DataType::FLOAT32);
                const Tensor sh_out = ttnn::create_device_tensor(
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1U, 1U, R, 2048U}),
                        tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), l1_fp32)),
                    &dev);
                const Tensor live_rows = Tensor::from_vector(
                    std::vector<std::uint32_t>{cap},
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor slot_map = Tensor::from_vector(
                    std::vector<std::uint16_t>(std::size_t{kLayers} * kExperts, 0U),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({kLayers, kExperts}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor eligibility = Tensor::from_vector(
                    std::vector<std::uint32_t>(kLayers, 1U),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({kLayers}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor picks_out = Tensor::from_vector(
                    std::vector<std::uint32_t>(std::size_t{kLayers} * cap * 16U, 0U),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({kLayers, cap, 16}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor idx = Tensor::from_vector(
                    std::vector<std::uint16_t>(groups, 0xFFFFU),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, 1, 1, groups}),
                        tt::tt_metal::TensorLayout(
                            DataType::UINT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{})),
                    &dev);
                const Tensor gw = zeros(dev, {1U, groups, R, 1U}, DataType::FLOAT32);
                const RouteTopkBTable bt{.idx = idx, .group_weights = gw, .clear_unused_rows = true};
                const RouteTopkConfig rcfg{.layer = 5U, .m_live_cap = cap};
                const ttiom::ops::ExpertSharedConfig scfg{.m_live = cap};
                return Case{.run = [=] {
                    ttiom::ops::router_proj_topk_with_shared(
                        x,
                        w_packed,
                        sg,
                        live_rows,
                        slot_map,
                        eligibility,
                        picks_out,
                        x,
                        wg,
                        wu,
                        wd,
                        sh_out,
                        bt,
                        pcfg,
                        rcfg,
                        scfg);
                }};
            },
        });
    }
}

Table benches() {
    Table t;
    add_weight_matmuls(t);
    add_qwen_matmuls(t);
    add_mixer_exact(t);
    add_dense_stream(t);
    add_dense_stream_legacy(t);
    add_q8_code_matmul(t);
    add_gdn_proj(t);
    add_head_topk(t);
    add_qsa_index_prep(t);
    add_qsa_out_gate(t);
    add_qsa_prep(t);
    add_qsa_proj(t);
    add_qsa_scan(t);
    add_qsa_topk(t);
    add_route_topk(t);
    add_router_proj(t);
    add_gr_down(t);
    add_gr_site_deferred(t);
    add_gr_up_mix(t);
    add_gr_read(t);
    add_gr_write_norm(t);
    add_engram_add(t);
    add_wo_a(t);
    add_head(t);
    add_rms(t);
    add_hc_column(t);
    add_hc_post(t);
    add_hc_pre(t);
    add_block_norm(t);
    add_qsa_index_list(t);
    add_head_tail(t);
    add_tile_row_read(t);
    add_untilize_row_scatter(t);
    add_attn_glue(t);
    add_sdpa_glue(t);
    add_mxfp4_matmul(t);
    add_bfp8_slot_matmul(t);
    add_bfp4_slot_matmul(t);
    add_bfp4_hot(t);
    add_bfp4_expert_down(t);
    add_bfp4_expert_down_with_shared(t);
    add_bfp4_expert_gate_up(t);
    add_expert_down(t);
    add_expert_shared(t);
    add_expert_down_with_shared(t);
    add_expert_gate_up(t);
    add_hot_expert_ffn(t);
    add_qsa_attention(t);
    add_gdn_step(t);
    add_qwen_narrow(t);
    return t;
}

// ---- the timing core -----------------------------------------------------------------------------------------------

constexpr int kReplays = 6;  // the first is dropped

void time_bench(ttnn::MeshDevice& dev, const Bench& b, int reps) {
    namespace trace = ttnn::operations::trace;
    Case c;
    const auto verdict = [&](double v) {
        return c.bound ? std::format(" (bound {:.3g}: {})", *c.bound, v <= *c.bound ? "ok" : "FAIL") : std::string();
    };
    const auto checks = [&] {
        const char* name = b.name.c_str();
        const char* vs = c.against.c_str();
        if (c.check) {
            try {
                const double v = c.check();
                std::printf("  %s check rel L2 vs %s: %.3g%s\n", name, vs, v, verdict(v).c_str());
            } catch (const std::exception& e) {
                std::printf("  %s check FAILED: %.300s\n", name, e.what());
            }
        }
        if (c.max_abs) {
            try {
                const double v = c.max_abs();
                std::printf("  %s check max abs vs %s: %.3g%s\n", name, vs, v, verdict(v).c_str());
            } catch (const std::exception& e) {
                std::printf("  %s check FAILED: %.300s\n", name, e.what());
            }
        }
        if (c.differing) {
            try {
                const std::size_t v = c.differing();
                const std::string vtext = c.bound_differing ? verdict(double(v)) : std::string();
                std::printf("  %s check differing values vs %s: %zu%s\n", name, vs, v, vtext.c_str());
            } catch (const std::exception& e) {
                std::printf("  %s check FAILED: %.300s\n", name, e.what());
            }
        }
        std::fflush(stdout);
    };
    try {
        c = b.make(dev);
        if (c.run) {
            c.run();
            c.run();
        }
        finish(dev);
    } catch (const std::exception& e) {
        std::printf("%-34s FAILED eager: %.300s\n", b.name.c_str(), e.what());
        std::fflush(stdout);
        return;
    }
    if (!c.run) {
        std::printf("%-34s no device work (a page view)\n", b.name.c_str());
        checks();
        return;
    }
    std::vector<double> us;
    std::optional<ttnn::MeshTraceId> id;
    std::size_t trace_bytes = 0;
    try {
        const std::size_t trace_before = dev.get_trace_buffers_size();
        id = trace::begin_trace_capture(&dev, ttnn::QueueId(0));
        for (int i = 0; i < reps; ++i) {
            c.run();
        }
        trace::end_trace_capture(&dev, *id, ttnn::QueueId(0));
        trace_bytes = dev.get_trace_buffers_size() - trace_before;
        for (int r = 0; r < kReplays; ++r) {
            if (c.before_replay) {
                c.before_replay(r);
                finish(dev);
            }
            const auto t0 = std::chrono::steady_clock::now();
            trace::execute_trace(&dev, *id, ttnn::QueueId(0), false);
            finish(dev);
            const auto t1 = std::chrono::steady_clock::now();
            if (r > 0) {
                us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / reps);
            }
        }
        trace::release_trace(&dev, *id);
    } catch (const std::exception& e) {
        std::printf("%-34s FAILED trace: %.300s\n", b.name.c_str(), e.what());
        std::fflush(stdout);
        if (id) {
            try {  // leave capture mode and free the trace if tt-metal still can; the error above is the result
                trace::end_trace_capture(&dev, *id, ttnn::QueueId(0));
            } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): the first error is the result
            }
            try {
                trace::release_trace(&dev, *id);
            } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): the first error is the result
            }
        }
        return;
    }
    std::sort(us.begin(), us.end());
    const double median = us[us.size() / 2];
    std::printf("%-34s %9.1f us/call (best %9.1f)", b.name.c_str(), median, us.front());
    if (b.bytes > 0) {
        std::printf("  %6.1f GB/s", b.bytes / (median * 1e3));
    }
    if (trace_bytes > 0) {
        std::printf("  trace %zu B/call", trace_bytes / static_cast<std::size_t>(reps));
    }
    std::printf("\n");
    checks();
}

// "1-min load <l>, io full avg60 <p>", as the model benchmarks' machine_state()
// (test/model/support/), whose library brings doctest's main.
std::string machine_state() {
    std::string load, io;
    std::ifstream("/proc/loadavg") >> load;
    std::ifstream pressure("/proc/pressure/io");
    for (std::string line; std::getline(pressure, line);) {
        if (line.starts_with("full")) {
            const auto at = line.find("avg60=");
            io = line.substr(at + 6, line.find(' ', at) - at - 6);
        }
    }
    return std::format("1-min load {}, io full avg60 {}", load, io);
}

constexpr const char* kUsage =
    "usage: opbench [--list] [--reps N] [glob ...]\n"
    "  glob     fnmatch pattern on the bench names, e.g. 'w1/*' (none: every bench)\n"
    "  --list   print the selected benches (name, reps, weight MB) without opening the device\n"
    "  --reps N calls per trace for every selected bench (default: each bench's own)\n"
    "  TTIOM_OPBENCH_ARGS: more arguments, split on spaces, after the command line's\n";

int opbench_main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (const char* extra = std::getenv("TTIOM_OPBENCH_ARGS")) {
        std::istringstream words(extra);
        args.insert(args.end(), std::istream_iterator<std::string>(words), std::istream_iterator<std::string>());
    }
    bool list = false;
    std::optional<int> reps;
    std::vector<std::string> globs;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--help" || a == "-h") {
            std::cout << kUsage;
            return 0;
        }
        if (a == "--list") {
            list = true;
        } else if (a == "--reps") {
            std::size_t used = 0;
            int n = 0;
            try {
                n = i + 1 < args.size() ? std::stoi(args[i + 1], &used) : 0;
            } catch (const std::exception&) {
                used = 0;
            }
            if (i + 1 >= args.size() || used != args[i + 1].size() || n < 1) {
                std::cerr << "opbench: --reps needs a positive integer\n" << kUsage;
                return 2;
            }
            reps = n;
            ++i;
        } else if (a.starts_with("-")) {
            std::cerr << "opbench: unknown option '" << a << "'\n" << kUsage;
            return 2;
        } else {
            globs.push_back(a);
        }
    }
    const Table table = benches();
    {
        std::vector<std::string> names;
        for (const Bench& b : table) {
            names.push_back(b.name);
        }
        std::sort(names.begin(), names.end());
        if (const auto dup = std::adjacent_find(names.begin(), names.end()); dup != names.end()) {
            std::cerr << "opbench: bench name '" << *dup << "' is repeated\n";
            return 2;
        }
    }
    std::vector<const Bench*> selected;
    for (const std::string& g : globs) {
        if (std::none_of(table.begin(), table.end(), [&](const Bench& b) {
                return ::fnmatch(g.c_str(), b.name.c_str(), 0) == 0;
            })) {
            std::cerr << "opbench: '" << g << "' matches no bench (--list shows them)\n";
            return 2;
        }
    }
    for (const Bench& b : table) {
        if (globs.empty() || std::any_of(globs.begin(), globs.end(), [&](const std::string& g) {
                return ::fnmatch(g.c_str(), b.name.c_str(), 0) == 0;
            })) {
            selected.push_back(&b);
        }
    }
    if (list) {
        for (const Bench* b : selected) {
            std::printf("%-34s reps %3d  rows %4u", b->name.c_str(), reps.value_or(b->reps), b->rows);
            if (b->bytes > 0) {
                std::printf("  weight %7.1f MB", b->bytes / 1e6);
            }
            std::printf("\n");
        }
        return 0;
    }

    std::printf(
        "opbench: ttiom %s, tt-metal %s\n",
        ttiom::test::perf::ttiom_commit(TTIOM_SOURCE_DIR, true).c_str(),
        ttiom::test::perf::command_output("dpkg-query -W -f '${Version}' tt-metalium 2>/dev/null").c_str());
    std::printf("opbench: start: %s\n", machine_state().c_str());
    std::fflush(stdout);
    {
        // The engine's device configuration (L1 layout, trace region, CQs), so ops are placed as in the engine.
        const auto device = ttiom::dense::open_device(ttiom::dense::DeviceConfig{});
        const CoreCoord g = device->compute_with_storage_grid_size(), dg = device->dram_grid_size();
        std::printf("opbench: grid %zux%zu, dram grid %zux%zu, %zu benches\n", g.x, g.y, dg.x, dg.y, selected.size());
        std::fflush(stdout);
        for (const Bench* b : selected) {
            time_bench(*device, *b, reps.value_or(b->reps));  // its tensors are freed before the next bench
        }
    }
    std::printf("opbench: end: %s\n", machine_state().c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return opbench_main(argc, argv);
    } catch (const std::exception& e) {  // the error and exit 1, not an abort
        std::fprintf(stderr, "opbench: %s\n", e.what());
        return 1;
    }
}
