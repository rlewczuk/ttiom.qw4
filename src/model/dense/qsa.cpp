// SPDX-License-Identifier: Apache-2.0

#include "model/dense/qsa.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/permute/permute.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/reshape/view.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/experimental/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/compute_config.hpp"
#include "dense/rope.hpp"
#include "dense/tensor_helpers.hpp"
#include "model/dense/args.hpp"
#include "model/dense/qsa_state.hpp"
#include "model/dense/qsa_tables.hpp"
#include "model/dense/rope.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/qsa_attention.hpp"
#include "ttiom/ops/qsa_index_list.hpp"
#include "ttiom/ops/qsa_out_gate.hpp"
#include "ttiom/ops/qsa_prep.hpp"
#include "ttiom/ops/qsa_proj.hpp"
#include "ttiom/ops/qsa_scan.hpp"
#include "ttiom/ops/qsa_topk.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_write.hpp"
#include "ttnn_compat/indexer_ops.hpp"
#include "ttnn_compat/sdpa.hpp"

namespace ttiom::models::qwen4 {

namespace {

constexpr std::uint32_t kHeads = 16, kKvHeads = 2, kDim = 256;                // QSA's q heads, KV heads, head dim
constexpr std::uint32_t kIxHeads = 4, kIxDim = 128;                           // the indexer's q heads and head dim
constexpr std::uint32_t kRatio = 4, kBudget = 2048, kTop = kBudget / kRatio;  // 512 blocks of 4 positions
constexpr std::uint32_t kRot = dense::kRopeDim;                               // 64 rotated dims a head
constexpr std::uint32_t kQ = kHeads * kDim;                                   // q's (and the gate's) width: 4,096
constexpr std::uint32_t kKv = kKvHeads * kDim;                                // k's and v's width: 512
constexpr std::uint32_t kIxQ = kIxHeads * kIxDim;                             // the indexer's q width: 512
constexpr std::uint32_t kIxQK = kIxQ + kIxDim;                                // index_qk_proj's width: 640
constexpr std::uint32_t kList = 4 * kTop + 4;                                 // qsa_index_list's L: 2,052
constexpr std::uint32_t kKeyPad = 32;                                         // QsaState's pooled pad rows
constexpr float kScale = 1.0f / 16;                                           // 1/√256
constexpr std::uint64_t kScoreBytes = std::uint64_t{64} << 20;                // a score block's transient bound
constexpr std::uint32_t kTileValues = 1024;                                   // a tile's values: one page row
using Index = ttsl::SmallVector<std::uint32_t>;
const Index kStep{1, 1, 1, 1};

// The step tables (qsa_tables' fields, packed as the ops read them).
constexpr const char* kPositions = "qsa.positions";            // [1, R]: p (gather_cos_sin)
constexpr const char* kPoolPositions = "qsa.pool_positions";   // [1, R]: 4b at a row closing block b, else 0
constexpr const char* kKvRows = "qsa.kv_rows";                 // [2R]: K/V rows, g·R + r → (2u + g)·S + p
constexpr const char* kPoolFromKeys = "qsa.pool_from_keys";    // [R]: raw key r → slot j·R + c of pool, else skip
constexpr const char* kPoolFromTails = "qsa.pool_from_tails";  // [3N]: tail row 3u + j → slot j·R + c, else skip
constexpr const char* kPoolSources = "qsa.pool_sources";  // [R, 4]: raw-key/tail source ids for ops::qsa_index_prep
constexpr const char* kPooledRows = "qsa.pooled_rows";    // [R]: u·S/4 + b, else skip_row
constexpr const char* kTailRows = "qsa.tail_rows";        // [R]: 3u + p mod 4, else skip_row
constexpr const char* kRowKvLen = "qsa.row_kv_len";       // [R]: u·S/4 + ⌊(p + 1)/4⌋
constexpr const char* kKvLen = "qsa.kv_len";              // [1, 1]: max row_kv_len (≥ 1)
constexpr const char* kKvStart = "qsa.kv_start";          // [1, 1]: lowest valid set's u·S/4
constexpr const char* kWindows = "qsa.windows";           // [R, 2]: (u·S/4, ⌊(p + 1)/4⌋)
constexpr const char* kListTails = "qsa.list_tails";      // [1, 1, R, 2]: (u·S/4 + ⌊(p + 1)/4⌋, (p + 1) mod 4)
constexpr const char* kFlashCuSeqlens = "qsa.flash_cu_seqlens";  // [2]: {0, ceil32(P + n)} for windowed causal SDPA

std::string str(double v) {
    std::ostringstream s;
    s << v;
    return s.str();
}

ttnn::Tensor zeros(ttnn::MeshDevice& d, ttnn::Shape shape, ttnn::DataType dtype, ttnn::Layout layout) {
    return ttnn::zeros(std::move(shape), dtype, layout, std::ref(d), tt::tt_metal::MemoryConfig{});
}

// [1, H, R, D] TILE zeros.
ttnn::Tensor heads(ttnn::MeshDevice& d, std::uint32_t h, std::uint32_t R, std::uint32_t D, ttnn::DataType dtype) {
    return zeros(d, ttnn::Shape({1, h, R, D}), dtype, ttnn::Layout::TILE);
}

// ---- RoPE: one copy of Qwen's tables per (device, S, θ), shared by both Programs' stages

// The pair-swap of two 32-dim halves: [64, 64] block-diagonal of dense::trans_matrix(false), so that x·T over a
// head's last 64 dims is rotary_embedding_llama's x·T.
std::vector<bfloat16> trans_matrix64() {
    const std::vector<bfloat16> t = dense::trans_matrix(false);
    std::vector<bfloat16> m(std::size_t{kRot} * kRot, bfloat16(0.0f));
    for (std::size_t b = 0; b < 2; ++b) {
        for (std::size_t i = 0; i < 32; ++i) {
            for (std::size_t j = 0; j < 32; ++j) {
                m[((b * 32 + i) * kRot) + (b * 32) + j] = t[(i * 32) + j];
            }
        }
    }
    return m;
}

// lo = bf16(v − bf16(v)) of dense::rope_values v at positions 0 … n − 1, whose bf16(v) is dense::rope_table's hi:
// hi + lo carries the fp32 value to 2⁻¹⁷ of it.
std::vector<bfloat16> lo_table(const dense::RopeFreqs& freqs, bool sine, std::int64_t n) {
    const std::vector<float> v = dense::rope_values(freqs, sine, 0, n);
    std::vector<bfloat16> table(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        table[i] = bfloat16(v[i] - static_cast<float>(bfloat16(v[i])));
    }
    return table;
}

struct RopeHolder {
    dense::RopeTables hi;                 // ROPE's [S, 64] bf16 tables (16 MiB each at S 131,072)
    std::optional<dense::RopeTables> lo;  // their fp32 remainders, made when a part runs fp32
    ttnn::Tensor trans;                   // [1, 1, 32, 32] bf16: dense::rope's
    ttnn::Tensor trans64;                 // [1, 1, 64, 64] bf16: the fp32 rotation's
};

// The holder of (device, S, θ): made on first use, alive while a stage holds it.
std::shared_ptr<RopeHolder> rope_holder(ttnn::MeshDevice& device, const Qwen4Args& args, std::int64_t S, bool fp32) {
    using Key = std::tuple<const ttnn::MeshDevice*, std::int64_t, double>;
    static std::mutex mutex;
    static std::map<Key, std::weak_ptr<RopeHolder>> holders;
    const std::lock_guard lock(mutex);
    const Key key{&device, S, args.rope_theta};
    std::shared_ptr<RopeHolder> h = holders[key].lock();
    if (!h) {
        h = std::make_shared<RopeHolder>();
        h->hi = rope_tables(device, args, S);
        h->trans = dense::upload_trans_mat(device, false);
        h->trans64 = ttnn::Tensor::from_vector(
            trans_matrix64(), spec(ttnn::Shape({1, 1, kRot, kRot}), ttnn::DataType::BFLOAT16), &device);
        holders[key] = h;
    }
    if (fp32 && !h->lo) {
        const dense::RopeFreqs freqs = rope_freqs(args);
        const ttnn::Shape shape({static_cast<std::uint32_t>(S), kRot});
        const auto upload = [&](bool sine) {
            return ttnn::Tensor::from_vector(
                lo_table(freqs, sine, S), spec(shape, ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR), &device);
        };
        h->lo = dense::RopeTables{.cos = upload(false), .sin = upload(true)};
    }
    return h;
}

// cos and sin at a positions table: bf16 [1,1,R,64] TILE, and in fp32 (hi + lo) when a part runs fp32.
struct Angles {
    Angles(ttnn::MeshDevice& d, std::uint32_t R, bool fp32) :
        fp32_(fp32),
        cos(heads(d, 1, R, kRot, ttnn::DataType::BFLOAT16)),
        sin(heads(d, 1, R, kRot, ttnn::DataType::BFLOAT16)) {
        if (fp32) {
            lo_cos = heads(d, 1, R, kRot, ttnn::DataType::BFLOAT16);
            lo_sin = heads(d, 1, R, kRot, ttnn::DataType::BFLOAT16);
            cos32 = heads(d, 1, R, kRot, ttnn::DataType::FLOAT32);
            sin32 = heads(d, 1, R, kRot, ttnn::DataType::FLOAT32);
            lo32 = heads(d, 1, R, kRot, ttnn::DataType::FLOAT32);
        }
    }

    void gather(const RopeHolder& h, const ttnn::Tensor& pos) {
        dense::gather_cos_sin(h.hi, pos, cos, sin);
        if (fp32_) {
            dense::gather_cos_sin(*h.lo, pos, lo_cos, lo_sin);
            for (auto [hi, lo, out] : {std::tuple{&cos, &lo_cos, &cos32}, std::tuple{&sin, &lo_sin, &sin32}}) {
                ttnn::typecast(*hi, ttnn::DataType::FLOAT32, std::nullopt, *out);
                ttnn::typecast(*lo, ttnn::DataType::FLOAT32, std::nullopt, lo32);
                add(*out, lo32, *out);
            }
        }
    }

    bool fp32_;                                 // the fp32 forms made and gathered
    ttnn::Tensor cos, sin;                      // bf16
    ttnn::Tensor lo_cos, lo_sin, cos32, sin32;  // fp32 parts only
    ttnn::Tensor lo32;
};

// The fp32 rotation's scratch for up to kHeads heads of R rows: [1, 16, R, 64] each, viewed per H.
struct Rope32Scratch {
    ttnn::Tensor rot, lo, xt, tmp;  // fp32
    ttnn::Tensor hi;                // bf16
};

ttnn::Tensor first_heads(const ttnn::Tensor& t, std::uint32_t h) {
    const auto& s = t.logical_shape();
    return dense::page_view(t, ttnn::Shape({1, h, s[2], s[3]}));
}

// x [1,H,R,D] fp32 TILE, its last 64 dims of every head rotated in place in fp32: x·cos + (x·T)·sin (cos, sin
// [1,1,R,64] fp32, broadcast over the heads). x·T on the FPU reads an fp32 x as TF32, so it is x_hi·T + x_lo·T with
// x_hi = fp32(bf16(x)) and x_lo = x − x_hi (both exact; x_lo read as TF32 is within 2⁻¹⁹ of x). The dims are tile
// columns D/32 − 2 and D/32 − 1: on x's ROW_MAJOR page view [1, H·R/32, D/32, 1024] two rows, as dense::rope.
void rope32(
    const ttnn::Tensor& x,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    const ttnn::Tensor& trans64,
    const Rope32Scratch& s,
    const ttnn::ComputeKernelConfig& config) {
    const auto& shape = x.logical_shape();
    const std::uint32_t H = shape[1], groups = shape[1] * shape[2] / 32, tiles = shape[3] / 32;
    constexpr std::uint32_t rope_tiles = kRot / 32;
    const auto rows = [&](const ttnn::Tensor& t, std::uint32_t n) {
        return dense::page_view(t, ttnn::Shape({1, groups, n, kTileValues}), 0, ttnn::Layout::ROW_MAJOR);
    };
    const ttnn::Tensor rot = first_heads(s.rot, H), lo = first_heads(s.lo, H), xt = first_heads(s.xt, H);
    const ttnn::Tensor tmp = first_heads(s.tmp, H), hi = first_heads(s.hi, H);
    const ttsl::SmallVector<std::uint32_t> begin{0, 0, tiles - rope_tiles, 0}, end{1, groups, tiles, kTileValues};
    ttnn::slice(rows(x, tiles), begin, end, kStep, std::nullopt, rows(rot, rope_tiles));
    ttnn::typecast(rot, ttnn::DataType::BFLOAT16, std::nullopt, hi);
    ttnn::typecast(hi, ttnn::DataType::FLOAT32, std::nullopt, lo);
    ttnn::subtract(rot, lo, std::nullopt, std::nullopt, lo);
    const auto matmul = [&](const ttnn::Tensor& a, const ttnn::Tensor& out) {
        ttnn::matmul(
            a,
            trans64,
            false,
            false,
            std::nullopt,
            ttnn::DataType::FLOAT32,
            std::nullopt,
            std::nullopt,
            config,
            std::nullopt,
            std::nullopt,
            out);
    };
    // At R 32 over 2 heads, the matmuls on [1,1,H·R,64] views of the same pages: ttnn spreads M = H·R over H·R/32
    // cores where the batched [1,H,R,64] ran on 2 (opbench qwen_rope32, docs/PERF.md: 39.8 → 10.8 µs at 16 heads,
    // 12.5 → 9.9 at 4; 8.0 → 8.5 at 2, so k stays batched). Each output tile is the same K = 2 tile dot product:
    // bit-exact. The chunk shape stays batched: its prefill chunk's A device time rose 1,624 → 1,716 ms with the view
    // (one profiler-off chunk each, NARROW-OPS), and prefill is not this change's.
    const auto flat = [&](const ttnn::Tensor& t, const ttnn::Tensor& batched) {
        return H > 2 && shape[2] == 32 ? dense::page_view(t, ttnn::Shape({1, 1, H * shape[2], kRot})) : batched;
    };
    matmul(flat(s.lo, lo), flat(s.tmp, tmp));
    matmul(flat(s.hi, hi), flat(s.xt, xt));
    add(xt, tmp, xt);
    mul(rot, cos, rot);
    mul(xt, sin, xt);
    add(rot, xt, rot);
    ttnn::Tensor out = rows(x, tiles);
    ttnn::experimental::slice_write(rows(rot, rope_tiles), out, begin, end, kStep);
}

// [1,1,R,H·D] TILE → `out` [1,H,R,D] TILE, heads in column order (q only: the op still takes three outputs, and
// writes none but the first).
void split_heads(const ttnn::Tensor& x, std::uint32_t h, const ttnn::Tensor& out) {
    ttnn::experimental::nlp_create_qkv_heads(
        x,
        std::nullopt,
        static_cast<int>(h),
        0,
        false,
        false,
        std::nullopt,
        std::vector<std::optional<ttnn::Tensor>>{out, out, out});
}

// A head-major [1,H,R,D] tensor as the golden [1,1,R,H·D] ROW_MAJOR, for a probe only.
ttnn::Tensor probe_copy(const ttnn::Tensor& x) {
    const auto& s = x.logical_shape();
    return ttnn::reshape(
        ttnn::permute(ttnn::untilize(x), ttsl::SmallVector<std::int64_t>{0, 2, 1, 3}),
        ttnn::Shape({1, 1, s[2], s[1] * s[3]}));
}

bool qsa_layer(const Qwen4Args& a, int layer) {
    return layer >= 0 && static_cast<std::size_t>(layer) < a.layer_types.size() &&
           a.layer_types[static_cast<std::size_t>(layer)] == "full_attention";
}

tt::tt_metal::MathFidelity qsa_proj_fidelity(const dense::MatrixPlan& plan) {
    switch (plan.fidelity) {
        case dense::Fidelity::HiFi4: return tt::tt_metal::MathFidelity::HiFi4;
        case dense::Fidelity::HiFi2: return tt::tt_metal::MathFidelity::HiFi2;
        case dense::Fidelity::LoFi: return tt::tt_metal::MathFidelity::LoFi;
    }
    throw std::invalid_argument("qwen4 qsa: unknown fidelity for qsa_proj");
}

ops::WeightFormat qsa_proj_format(const dense::MatrixPlan& plan) {
    switch (plan.logical) {
        case dense::LogicalFormat::Bf16: return ops::WeightFormat::Bf16;
        case dense::LogicalFormat::Bfp8B: return ops::WeightFormat::Bfp8B;
        case dense::LogicalFormat::Bfp4B: return ops::WeightFormat::Bfp4B;
        case dense::LogicalFormat::Q8Code: return ops::WeightFormat::Q8Code;
        case dense::LogicalFormat::Fp32:
            throw std::invalid_argument("qwen4 qsa: FP32 weight format invalid for qsa_proj");
    }
    throw std::invalid_argument("qwen4 qsa: unknown weight format for qsa_proj");
}

ops::QsaProjBlock make_qsa_proj_block(
    const StageEnv& env, int layer, ops::QsaProjKind kind, std::string_view rel_name) {
    const std::string full = "layers." + std::to_string(layer) + "." + std::string(rel_name);
    const dense::MatrixPlan& plan = env.dense_plan(full);
    ops::QsaProjBlock blk{
        .kind = kind,
        .weight = &env.weight(layer, rel_name),
        .fidelity = qsa_proj_fidelity(plan),
        .weight_format = qsa_proj_format(plan),
        .scales = std::nullopt};
    if (kind == ops::QsaProjKind::IndexQK) {
        return blk;  // IndexQK is protected and never Q8Code.
    }
    if (plan.logical == dense::LogicalFormat::Q8Code) {
        if (plan.fidelity != dense::Fidelity::HiFi4) {
            throw std::invalid_argument("qwen4 qsa: Q8Code matrix " + full + " requires HiFi4 fidelity");
        }
        blk.scales = env.scale(layer, rel_name);
    }
    return blk;
}

// A loaded QSA layer's norm weights, each per-head weight replicated to [1, W] bf16 TILE (block_norm's form).
struct LayerConsts {
    ttnn::Tensor q_norm;  // [1, 4096]
    ttnn::Tensor k_norm;  // [1, 512]
    ttnn::Tensor ix_q;    // [1, 512]: indexer.q_layernorm
    ttnn::Tensor ix_k;    // [1, 128]: indexer.k_layernorm
};

class UnloadedQsa final : public Stage {
public:
    void run(int layer) override {
        throw std::logic_error(
            "qwen4 qsa: layer " + std::to_string(layer) + " but the recipe holds no QsaState (no QSA layer loaded)");
    }
};

class Qsa final : public Stage {
public:
    Qsa(StageEnv& env, QsaState& state, std::optional<int> drafter_layer = std::nullopt, bool kv_only = false) :
        env_(env),
        state_(state),
        drafter_layer_(drafter_layer),
        kv_only_(kv_only),
        R_(static_cast<std::uint32_t>(env.R)),
        qsa32_(env.precision.qsa),
        ix32_(env.precision.indexer),
        fused_4c_(qsa_fused_select_enabled(
            R_, drafter_layer_.has_value(), kv_only_, env.qsa_fused, qsa32_, ix32_, state.format().dtype)),
        fused_4d_(qsa_fused_gather_enabled(
            R_, drafter_layer_.has_value(), kv_only_, env.qsa_fused, qsa32_, ix32_, state.format().dtype)),
        score_fp32_(fused_4c_ && env.qsa_score_fp32),
        topk_desc_(fused_4c_ && env.qsa_topk_desc),
        qsa_packed_(
            !drafter_layer_.has_value() && !kv_only_ && env.qsa_fused && qsa32_ && ix32_ &&
            state.format().dtype == ttnn::DataType::BFLOAT8_B),
        qsa_fused_decode_(qsa_packed_ && R_ == 32),
        att_dt_(qsa32_ ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16),
        ix_dt_(ix32_ ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16),
        eps_(static_cast<float>(env.args.rms_norm_eps)),
        hifi4_(dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4)),
        // The scorer config (bf16 Dest).
        score_{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
            .math_approx_mode = false,
            .fp32_dest_acc_en = false,
            .packer_l1_acc = false,
            .dst_full_sync_en = false},
        rope_(rope_holder(env.device, env.args, state.S(), qsa32_ || ix32_)) {
        if (env.R % 32 != 0 || env.R < 32) {
            throw std::invalid_argument("qwen4 qsa: R " + std::to_string(env.R) + " is not a multiple of 32");
        }
        if (qsa_fused_decode_ && env.buffers.attn_x32_l1.has_value()) {
            env.buffers.handoff.qsa_reads_l1 = true;
        }
        if (!qsa_packed_) {
            if (!kv_only_) {
                q_mm_.emplace(
                    weight_matmul(env, drafter_layer, "self_attn.q_proj.weight", ttnn::DataType::FLOAT32, att_in()));
            }
            k_mm_.emplace(
                weight_matmul(env, drafter_layer, "self_attn.k_proj.weight", ttnn::DataType::FLOAT32, att_in()));
            v_mm_.emplace(
                weight_matmul(env, drafter_layer, "self_attn.v_proj.weight", ttnn::DataType::BFLOAT16, att_in()));
            qk_mm_.emplace(weight_matmul(env, drafter_layer, "self_attn.indexer.index_qk_proj.weight", ix_dt_, ix_dt_));
        }
        ttnn::MeshDevice& d = env.device;
        if (!qsa_fused_decode_) {
            angles_.emplace(d, R_, qsa32_ || ix32_);
            pool_angles_.emplace(d, R_, ix32_);
        }
        const auto f32 = ttnn::DataType::FLOAT32, bf16 = ttnn::DataType::BFLOAT16;
        if (!kv_only_) {
            o_mm_.emplace(weight_matmul(env, drafter_layer, "self_attn.o_proj.weight", f32, att_dt_));
            const auto T = static_cast<std::uint64_t>(state.pooled(0).logical_shape()[2]);
            B_ = qsa_score_rows(R_, T);
            if (!qsa_packed_) {
                qp_ = scratch(env, 2 * kQ, f32);
            }
            q_ = scratch(env, kQ, f32);
            gate_ = scratch(env, kQ, f32);
            q_normed_ = scratch(env, kQ, att_dt_);
            attn_ = scratch(env, kQ, att_dt_);
            if (fused_4d_ && o_mm_->is_sharded()) {
                const ops::DenseStreamDeviceInfo info = ops::dense_stream_device_info(d);
                if (info.banks == 8U && o_mm_->x_memory_config() == ops::qsa_out_gate_l1_memory_config(info)) {
                    gated_sharded_ = true;
                }
            }
            gated_ = gated_sharded_ ? ttnn::zeros(
                                          ttnn::Shape({1, 1, R_, kQ}),
                                          att_dt_,
                                          ttnn::Layout::TILE,
                                          std::ref(d),
                                          o_mm_->x_memory_config())
                                    : scratch(env, kQ, att_dt_);
        }
        k_ = scratch(env, kKv, f32);
        if (!qsa_fused_decode_) {
            k_normed_ = scratch(env, kKv, att_dt_);
        }
        v_ = scratch(env, kKv, bf16);
        // At R 32 a TILE [1,1,32,H·D] has the pages of the head-major [1,H,32,D] in order (one tile row).
        if (R_ == 32) {
            if (!kv_only_) {
                qh_ = dense::page_view(q_normed_, ttnn::Shape({1, kHeads, R_, kDim}));
            }
            if (!qsa_fused_decode_) {
                kh_ = dense::page_view(k_normed_, ttnn::Shape({1, kKvHeads, R_, kDim}));
                vh_ = dense::page_view(v_, ttnn::Shape({1, kKvHeads, R_, kDim}));
            }
        } else {
            if (!kv_only_) {
                qh_ = heads(d, kHeads, R_, kDim, att_dt_);
            }
            kh_ = heads(d, kKvHeads, R_, kDim, att_dt_);
            vh_ = heads(d, kKvHeads, R_, kDim, bf16);
        }
        if (qsa32_ && !qsa_fused_decode_) {
            k16_ = heads(d, kKvHeads, R_, kDim, bf16);
        }
        if (R_ > 32U && !drafter_layer_.has_value() && !kv_only_ && qsa32_) {
            q16_ = heads(d, kHeads, R_, kDim, bf16);
        }
        // index_qk_proj's output padded when its weight is (WeightMatmul::width): qk_ is its first 640 columns, a page
        // view at R 32 (one tile row), else a slice after the matmul. Packed QSA writes 640 cols directly.
        if (qsa_packed_) {
            qk_ = scratch(env, kIxQK, ix_dt_);
        } else if (const std::uint32_t w = qk_mm_->width(kIxQK); w == kIxQK) {
            qk_ = scratch(env, kIxQK, ix_dt_);
        } else {
            qk_padded_ = true;
            qk_pad_ = scratch(env, static_cast<int>(w), ix_dt_);
            qk_ = R_ == 32 ? dense::page_view(qk_pad_, ttnn::Shape({1, 1, R_, kIxQK})) : scratch(env, kIxQK, ix_dt_);
        }
        if (!ix32_) {
            qk32_ = scratch(env, kIxQK, f32);
        }
        if (!kv_only_) {
            if (!qsa_fused_decode_) {
                ix_q_ = scratch(env, kIxQ, f32);
                ix_q_normed_ = scratch(env, kIxQ, ix_dt_);
                ix_qh_ = R_ == 32 ? dense::page_view(ix_q_normed_, ttnn::Shape({1, kIxHeads, R_, kIxDim}))
                                  : heads(d, kIxHeads, R_, kIxDim, ix_dt_);
            }
            if (ix32_) {
                ix_q16_ = heads(d, kIxHeads, R_, kIxDim, bf16);
            }
        }
        if (!qsa_fused_decode_) {
            raw_ = scratch(env, kIxDim, f32);
            pool_ = zeros(d, ttnn::Shape({1, 1, 4 * R_, kIxDim}), f32, ttnn::Layout::ROW_MAJOR);
            pool_sum_ = scratch(env, kIxDim, f32);
            if (!ix32_) {
                pool16_ = scratch(env, kIxDim, bf16);
            }
            pooled_ = scratch(env, kIxDim, ix_dt_);
            if (ix32_) {
                pooled16_ = scratch(env, kIxDim, bf16);
            }
        }
        if (!kv_only_) {
            if (fused_4c_) {
                const auto T = static_cast<std::uint32_t>(state.pooled(0).logical_shape()[2]);
                scores_ = zeros(
                    d,
                    ttnn::Shape({1, 1, R_, T}),
                    score_fp32_ ? ttnn::DataType::FLOAT32 : bf16,
                    ttnn::Layout::ROW_MAJOR);
            } else {
                weights_ = ttnn::Tensor::from_vector(
                    std::vector<bfloat16>(
                        std::size_t{B_} * kIxHeads, bfloat16(1.0f / std::sqrt(static_cast<float>(kIxDim)))),
                    spec(ttnn::Shape({1, 1, B_, kIxHeads}), bf16),
                    &d);
            }
            picks_ = zeros(d, ttnn::Shape({1, 1, R_, kTop}), ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR);
            if (!fused_4d_) {
                list_ = zeros(d, ttnn::Shape({1, 1, R_, kList}), ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR);
            }
        }
        if (R_ != 32) {
            if (!kv_only_) {
                q_rope_ = dense::rope_scratch(d, kHeads, R_);
                ix_rope_ = dense::rope_scratch(d, kIxHeads, R_);
            }
            k_rope_ = dense::rope_scratch(d, kKvHeads, R_);
            pool_rope_ = dense::rope_scratch(d, 1, R_);
        }
        if ((qsa32_ || ix32_) && !qsa_fused_decode_) {
            const std::uint32_t h = kv_only_ ? kKvHeads : (qsa32_ ? kHeads : kIxHeads);
            rope32_ = Rope32Scratch{
                .rot = heads(d, h, R_, kRot, f32),
                .lo = heads(d, h, R_, kRot, f32),
                .xt = heads(d, h, R_, kRot, f32),
                .tmp = heads(d, h, R_, kRot, f32),
                .hi = heads(d, h, R_, kRot, bf16)};
        }
        const auto N = static_cast<std::uint32_t>(state.sets());
        const auto tail_slots = static_cast<std::uint32_t>(state.tail_slots());
        std::vector<std::pair<const char*, std::vector<std::uint32_t>>> table_specs{
            {kPositions, {1, R_}},
            {kPoolPositions, {1, R_}},
            {kKvRows, {2 * R_}},
            {kPoolFromKeys, {R_}},
            {kPoolFromTails, {tail_slots * N}},
            {kPooledRows, {R_}},
            {kTailRows, {R_}}};
        if (qsa_fused_decode_) {
            table_specs.push_back({kPoolSources, {R_, kRatio}});
        }
        if (!kv_only_) {
            table_specs.insert(
                table_specs.end(),
                {{kRowKvLen, {R_}},
                 {kKvLen, {1, 1}},
                 {kKvStart, {1, 1}},
                 {kWindows, {R_, 2}},
                 {kListTails, {1, 1, R_, 2}}});
            if (R_ > 32U && !drafter_layer_.has_value()) {
                table_specs.push_back({kFlashCuSeqlens, {2}});
            }
        }
        for (const auto& [name, shape] : table_specs) {
            if (!env.tables.contains(name)) {
                env.tables.add(name, shape);
            }
        }
        if (drafter_layer_) {
            consts_.emplace(*drafter_layer_, load(*drafter_layer_));
        } else {
            const Qwen4Args& a = env.args;
            for (const int layer : a.qsa_layers) {
                const auto& opt = env.options.layers;
                if (opt && std::find(opt->begin(), opt->end(), layer) == opt->end()) {
                    continue;  // not loaded: run's weight lookup names the layer
                }
                consts_.emplace(layer, load(layer));
            }
        }
    }

    void run(int layer) override {
        if (kv_only_) {
            throw std::logic_error("qwen4 qsa: kv_only stage cannot run full attention; use qsa_run_kv_only");
        }
        const bool is_drafter = drafter_layer_.has_value() && layer == *drafter_layer_;
        if (!is_drafter && !qsa_layer(env_.args, layer)) {
            throw std::logic_error("qwen4 qsa: layer " + std::to_string(layer) + " is not a QSA layer");
        }
        const auto it = consts_.find(layer);
        if (it == consts_.end()) {
            (void)env_.weight(layer, "self_attn.q_norm.weight");  // throws, naming the layer
            throw std::logic_error("qwen4 qsa: layer " + std::to_string(layer) + " is not loaded");
        }
        const LayerConsts& c = it->second;
        const int i = is_drafter ? kDrafterQsa : qsa_index(env_.args, layer);
        const StepTables& t = env_.tables;
        const std::string w = "self_attn.";
        Buffers& b = env_.buffers;
        const ttnn::Tensor& x = qsa32_ ? b.attn_x32 : b.attn_x;
        const ttnn::Tensor& xi = ix32_ ? b.attn_x32 : b.attn_x;

        const std::optional<ttnn::Tensor> live_rows =
            qsa_fused_decode_ ? std::optional<ttnn::Tensor>(t.tensor("live_rows")) : std::nullopt;
        if (qsa_packed_) {
            const bool use_l1 = qsa_fused_decode_ && b.handoff.qsa_reads_l1 && b.attn_x32_l1.has_value();
            const ttnn::Tensor& proj_x = use_l1 ? *b.attn_x32_l1 : x;
            const std::array<ops::QsaProjBlock, 4> blocks{{
                make_qsa_proj_block(env_, layer, ops::QsaProjKind::QGate, w + "q_proj.weight"),
                make_qsa_proj_block(env_, layer, ops::QsaProjKind::K, w + "k_proj.weight"),
                make_qsa_proj_block(env_, layer, ops::QsaProjKind::V, w + "v_proj.weight"),
                make_qsa_proj_block(env_, layer, ops::QsaProjKind::IndexQK, w + "indexer.index_qk_proj.weight"),
            }};
            const ops::QsaProjOutputs proj_out{.q = q_, .gate = gate_, .k = k_, .v = v_, .ix_qk = qk_};
            ops::qsa_proj(proj_x, blocks, proj_out, ops::QsaProjConfig{}, live_rows);
        } else {
            // q ‖ gate per head, k, v, and indexer q ‖ k (all read only x/xi and write disjoint scratch tensors).
            q_mm_->run(layer, x, env_.weight(layer, w + "q_proj.weight"), qp_);
            split_q_gate();
            k_mm_->run(layer, x, env_.weight(layer, w + "k_proj.weight"), k_);
            v_mm_->run(layer, x, env_.weight(layer, w + "v_proj.weight"), v_);
            const ttnn::Tensor& qk_w = env_.weight(layer, w + "indexer.index_qk_proj.weight");
            if (qk_padded_) {
                qk_mm_->run(layer, xi, qk_w, qk_pad_);
                if (R_ != 32) {
                    columns(qk_pad_, 0, kIxQK, qk_);
                }
            } else {
                qk_mm_->run(layer, xi, qk_w, qk_);
            }
        }
        env_.point("qsa.gate", layer, gate_);

        const bool want_internal_points =
            env_.shape.points != nullptr &&
            (env_.shape.points->wants("qsa.q_normed") || env_.shape.points->wants("qsa.k_normed") ||
             env_.shape.points->wants("indexer.q_normed"));
        if (qsa_fused_decode_ && !want_internal_points) {
            ops::qsa_prep(
                q_,
                k_,
                v_,
                c.q_norm,
                c.k_norm,
                rope_->hi.cos,
                rope_->hi.sin,
                rope_->lo->cos,
                rope_->lo->sin,
                t.tensor(kPositions),
                t.tensor(kKvRows),
                qh_,
                state_.k(i),
                state_.v(i),
                ops::QsaPrepConfig{.eps = eps_},
                live_rows,
                ops::QsaPrepIndexArgs{
                    .ix_qk = qk_,
                    .ix_q_norm = c.ix_q,
                    .ix_k_norm = c.ix_k,
                    .pool_positions = t.tensor(kPoolPositions),
                    .pool_sources = t.tensor(kPoolSources),
                    .pooled_rows = t.tensor(kPooledRows),
                    .tail_rows = t.tensor(kTailRows),
                    .ix_q16_out = ix_q16_,
                    .tail_state = state_.tail(i),
                    .pooled_state = state_.pooled(i),
                    .round_mean_bf16 = !ix32_,
                });
            env_.point("qsa.q", layer, q_normed_);
            env_.point("indexer.qk", layer, qk_);
        } else {
            if (qsa_fused_decode_) {
                ensure_unfused_prep_scratch();
            }
            angles_->gather(*rope_, t.tensor(kPositions));
            ops::block_norm(q_, c.q_norm, eps_, q_normed_, kDim, true);
            env_.point("qsa.q_normed", layer, q_normed_);
            ops::block_norm(k_, c.k_norm, eps_, k_normed_, kDim, true);
            env_.point("qsa.k_normed", layer, k_normed_);
            if (R_ != 32) {
                split_heads(q_normed_, kHeads, qh_);
                split_heads(k_normed_, kKvHeads, kh_);
                split_heads(v_, kKvHeads, vh_);
            }
            rotate(qh_, qsa32_, *angles_, q_rope_);
            rotate(kh_, qsa32_, *angles_, k_rope_);
            if (R_ == 32) {
                env_.point("qsa.q", layer, q_normed_);
            } else if (env_.shape.points != nullptr) {
                ttnn::Tensor flat = probe_copy(qh_);
                env_.point("qsa.q", layer, flat);
            }

            // K/V rows into the set (bf16 rows, packed to the state's dtype), before scoring and attention.
            write_kv(kh_, state_.k(i));
            write_kv(vh_, state_.v(i));

            // The indexer: q (norm, RoPE), the raw key, pooling and the tails.
            env_.point("indexer.qk", layer, qk_);
            const ttnn::Tensor& qk = ix32_ ? qk_ : qk32_;
            if (!ix32_) {
                ttnn::typecast(qk_, ttnn::DataType::FLOAT32, std::nullopt, qk32_);
            }
            columns(qk, 0, kIxQ, ix_q_);
            columns(qk, kIxQ, kIxDim, raw_);
            ops::block_norm(ix_q_, c.ix_q, eps_, ix_q_normed_, kIxDim, true);
            env_.point("indexer.q_normed", layer, ix_q_normed_);
            if (R_ != 32) {
                split_heads(ix_q_normed_, kIxHeads, ix_qh_);
            }
            rotate(ix_qh_, ix32_, *angles_, ix_rope_);
            if (ix32_) {
                ttnn::typecast(ix_qh_, ttnn::DataType::BFLOAT16, std::nullopt, ix_q16_);
            }
            const ttnn::Tensor raw = ttnn::untilize(raw_);
            pool(c, i, raw);
            ops::write_rows(raw, t.tensor(kTailRows), state_.tail(i), 0);  // after the pooling read the tails
        }

        // Scores and top blocks, per block of rows; the own points; gather/attention and output gate.
        const std::size_t chunk_idx = static_cast<std::size_t>(env_.shape.chunk);
        const bool late_probe = score_or_pick_probing();
        const bool use_flash = chunk_idx < flash_chunks_.size() && flash_chunks_[chunk_idx].eligible && !late_probe;
        if (use_flash) {
            run_flash_attention(i, flash_chunks_[chunk_idx]);
            env_.point("qsa.attn", layer, attn_);
            ttnn::sigmoid(
                gate_,
                static_cast<int>(ttnn::operations::unary::VecMode::RC),
                ttnn::operations::unary::SigmoidMode::ACCURATE,
                std::nullopt,
                gate_);
            mul(attn_, gate_, gated_);
            env_.point("qsa.gated", layer, gated_);
        } else {
            if (chunk_idx < flash_chunks_.size() && flash_chunks_[chunk_idx].counted_flash && late_probe) {
                flash_chunks_[chunk_idx].counted_flash = false;
                if (dispatch_stats_.scorer_skipped_steps > 0U) {
                    --dispatch_stats_.scorer_skipped_steps;
                }
                if (dispatch_stats_.flash_prefill_steps > 0U) {
                    --dispatch_stats_.flash_prefill_steps;
                }
                dispatch_stats_.topk_path = QsaTopkPath::LegacyTopkLarge;
                dispatch_stats_.last_scorer = QsaScorerPath::IndexerScoreDsa;
                ++dispatch_stats_.legacy_scorer_steps;
            }
            score(layer, i);
            env_.point(kQsaOwnPicks, layer, picks_);
            if (fused_4d_) {
                const ttnn::Tensor& live_rows = t.tensor("live_rows");
                ops::qsa_attention_groups(
                    qh_, state_.k(i), state_.v(i), picks_, t.tensor(kListTails), kScale, attn_, live_rows);
                env_.point("qsa.attn", layer, attn_);
                ops::qsa_out_gate(attn_, gate_, gated_, {}, live_rows);
                if (env_.shape.points != nullptr) {
                    ttnn::Tensor gated_probe =
                        gated_sharded_ ? ttnn::to_memory_config(gated_, tt::tt_metal::MemoryConfig{}) : gated_;
                    env_.point("qsa.gated", layer, gated_probe);
                }
            } else {
                if (!list_) {
                    list_ = zeros(
                        env_.device, ttnn::Shape({1, 1, R_, kList}), ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR);
                }
                ops::qsa_index_list(picks_, t.tensor(kListTails), *list_);
                ops::qsa_attention(qh_, state_.k(i), state_.v(i), *list_, kScale, attn_);
                env_.point("qsa.attn", layer, attn_);
                ttnn::sigmoid(
                    gate_,
                    static_cast<int>(ttnn::operations::unary::VecMode::RC),
                    ttnn::operations::unary::SigmoidMode::ACCURATE,
                    std::nullopt,
                    gate_);
                mul(attn_, gate_, gated_);
                env_.point("qsa.gated", layer, gated_);
            }
        }
        if (gated_sharded_) {
            o_mm_->run_sharded(layer, gated_, env_.weight(layer, w + "o_proj.weight"), b.attn_y);
        } else {
            o_mm_->run(layer, gated_, env_.weight(layer, w + "o_proj.weight"), b.attn_y);
        }
    }

    void run_kv_only(int layer) {
        const bool is_drafter = drafter_layer_.has_value() && layer == *drafter_layer_;
        if (!is_drafter && !qsa_layer(env_.args, layer)) {
            throw std::logic_error("qwen4 qsa: layer " + std::to_string(layer) + " is not a QSA layer");
        }
        const auto it = consts_.find(layer);
        if (it == consts_.end()) {
            (void)env_.weight(layer, "self_attn.k_norm.weight");
            throw std::logic_error("qwen4 qsa: layer " + std::to_string(layer) + " is not loaded");
        }
        const LayerConsts& c = it->second;
        const int i = is_drafter ? kDrafterQsa : qsa_index(env_.args, layer);
        const StepTables& t = env_.tables;
        const std::string w = "self_attn.";
        Buffers& b = env_.buffers;
        // L1 handoff contract (QSA): when QSA kernels consume Direct16c L1 *b.attn_x32_l1 / *b.attn_x_l1 and emit
        // *b.attn_y_l1 at R == 32, set b.handoff.qsa_reads_l1 / b.handoff.qsa_writes_l1 in the constructor.
        const ttnn::Tensor& x = qsa32_ ? b.attn_x32 : b.attn_x;
        const ttnn::Tensor& xi = ix32_ ? b.attn_x32 : b.attn_x;
        angles_->gather(*rope_, t.tensor(kPositions));

        k_mm_->run(layer, x, env_.weight(layer, w + "k_proj.weight"), k_);
        ops::block_norm(k_, c.k_norm, eps_, k_normed_, kDim, true);
        env_.point("qsa.k_normed", layer, k_normed_);
        v_mm_->run(layer, x, env_.weight(layer, w + "v_proj.weight"), v_);
        if (R_ != 32) {
            split_heads(k_normed_, kKvHeads, kh_);
            split_heads(v_, kKvHeads, vh_);
        }
        rotate(kh_, qsa32_, *angles_, k_rope_);
        write_kv(kh_, state_.k(i));
        write_kv(vh_, state_.v(i));

        const ttnn::Tensor& qk_w = env_.weight(layer, w + "indexer.index_qk_proj.weight");
        if (qk_padded_) {
            qk_mm_->run(layer, xi, qk_w, qk_pad_);
            if (R_ != 32) {
                columns(qk_pad_, 0, kIxQK, qk_);
            }
        } else {
            qk_mm_->run(layer, xi, qk_w, qk_);
        }
        env_.point("indexer.qk", layer, qk_);
        const ttnn::Tensor& qk = ix32_ ? qk_ : qk32_;
        if (!ix32_) {
            ttnn::typecast(qk_, ttnn::DataType::FLOAT32, std::nullopt, qk32_);
        }
        columns(qk, kIxQ, kIxDim, raw_);
        const ttnn::Tensor raw = ttnn::untilize(raw_);
        pool(c, i, raw);
        ops::write_rows(raw, t.tensor(kTailRows), state_.tail(i), 0);
    }

    void tables(const dense::Step& step, int chunk, StepTables& t) override {
        fill(qsa_tables(step, static_cast<int>(R_), state_.sets(), state_.S(), state_.tail_slots()), chunk, t);
    }

    void fill(const QsaTables& q, int chunk, StepTables& t) {
        const auto put = [&](const char* name, const std::vector<std::uint32_t>& v) {
            std::vector<std::uint32_t>& host = t.host(name, chunk);
            std::copy(v.begin(), v.end(), host.begin());
        };
        put(kPositions, q.positions);
        put(kPoolPositions, q.pool_positions);
        put(kKvRows, q.kv_rows);
        put(kPooledRows, q.pooled_rows);
        put(kTailRows, q.tail_rows);
        if (qsa_fused_decode_) {
            put(kPoolSources, q.pool_sources);
        }
        if (!kv_only_) {
            put(kRowKvLen, q.row_kv_len);
            put(kWindows, q.windows);
            put(kListTails, q.list_tails);
            const std::uint32_t eff_kv_len = qsa_effective_kv_len(q, fused_4c_, env_.shape.points != nullptr);
            t.host(kKvLen, chunk)[0] = eff_kv_len;
            t.host(kKvStart, chunk)[0] = q.kv_start;
            const bool flash_eligible = qsa_prefill_flash_enabled(R_, drafter_layer_.has_value(), kv_only_, q, false);
            const bool use_flash = flash_eligible && !score_or_pick_probing();
            if (R_ > 32U && !drafter_layer_.has_value()) {
                if (flash_chunks_.size() <= static_cast<std::size_t>(chunk)) {
                    flash_chunks_.resize(static_cast<std::size_t>(chunk) + 1);
                }
                flash_chunks_[static_cast<std::size_t>(chunk)] = FlashChunkInfo{
                    .eligible = flash_eligible,
                    .counted_flash = use_flash && q.has_valid_rows,
                    .session = q.single_session,
                    .start_pos = q.single_start_pos,
                    .valid_rows = q.single_valid_rows};
                std::vector<std::uint32_t>& cu = t.host(kFlashCuSeqlens, chunk);
                cu[0] = 0U;
                cu[1] = (flash_eligible && q.single_start_pos > 0U)
                            ? (((q.single_start_pos + q.single_valid_rows + 31U) / 32U) * 32U)
                            : 32U;
            }
            if (q.has_valid_rows) {
                if (use_flash) {
                    dispatch_stats_.last_kv_len = 0U;
                    dispatch_stats_.topk_path = QsaTopkPath::None;
                    dispatch_stats_.last_scorer = QsaScorerPath::Skipped;
                    ++dispatch_stats_.scorer_skipped_steps;
                    ++dispatch_stats_.flash_prefill_steps;
                } else {
                    dispatch_stats_.last_kv_len = eff_kv_len;
                    if (fused_4c_) {
                        dispatch_stats_.topk_path = QsaTopkPath::FusedRadix;
                        if (eff_kv_len == 0U) {
                            dispatch_stats_.last_scorer = QsaScorerPath::Skipped;
                            ++dispatch_stats_.scorer_skipped_steps;
                        } else {
                            dispatch_stats_.last_scorer = QsaScorerPath::QsaScan;
                            ++dispatch_stats_.qsa_scan_steps;
                        }
                    } else {
                        dispatch_stats_.topk_path = QsaTopkPath::LegacyTopkLarge;
                        dispatch_stats_.last_scorer = QsaScorerPath::IndexerScoreDsa;
                        ++dispatch_stats_.legacy_scorer_steps;
                    }
                }
            }
        }
        // pool_sources inverted: each source (a step row, or a set's tail slot) to its slot j·R + c of pool_, c the
        // row closing its block and j its place in it. A source serves at most one block.
        std::vector<std::uint32_t>& keys = t.host(kPoolFromKeys, chunk);
        std::vector<std::uint32_t>& tails = t.host(kPoolFromTails, chunk);
        std::fill(keys.begin(), keys.end(), ops::skip_row);
        std::fill(tails.begin(), tails.end(), ops::skip_row);
        for (std::uint32_t c = 0; c < R_; ++c) {
            for (std::uint32_t j = 0; j < kRatio; ++j) {
                const std::uint32_t src = q.pool_sources[(std::size_t{c} * kRatio) + j];
                if (src == ops::skip_row) {
                    continue;
                }
                std::uint32_t& at = src < R_ ? keys.at(src) : tails.at(src - R_);
                if (at != ops::skip_row) {
                    throw std::logic_error("qwen4 qsa: a pooling source serves two blocks");
                }
                at = (j * R_) + c;
            }
        }
        if (spans_.size() <= static_cast<std::size_t>(chunk)) {
            spans_.resize(static_cast<std::size_t>(chunk) + 1);
        }
        spans_[static_cast<std::size_t>(chunk)] = {q.kv_start, q.kv_len};
    }

    void enable_select_telemetry(bool enable) {
        if (enable && fused_4c_) {
            if (!topk_stats_) {
                topk_stats_ = zeros(env_.device, ttnn::Shape({2}), ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR);
            }
            dispatch_stats_.topk_telemetry_enabled = true;
        } else {
            topk_stats_.reset();
            dispatch_stats_.topk_telemetry_enabled = false;
        }
    }

    void reset_select_dispatch_stats() {
        const bool enabled = topk_stats_.has_value();
        dispatch_stats_ = {};
        dispatch_stats_.topk_telemetry_enabled = enabled;
        if (topk_stats_) {
            static constexpr std::array<std::uint32_t, 2> kZeroStats{0U, 0U};
            ttnn::copy_to_device(
                env_.device.mesh_command_queue(0), reinterpret_cast<const std::byte*>(kZeroStats.data()), *topk_stats_);
        }
    }

    QsaSelectDispatchStats select_dispatch_stats() const {
        QsaSelectDispatchStats out = dispatch_stats_;
        out.topk_telemetry_enabled = topk_stats_.has_value();
        if (topk_stats_) {
            const std::vector<std::uint32_t> counts = topk_stats_->to_vector<std::uint32_t>();
            if (counts.size() >= 2U) {
                out.topk_shortcut_rows = counts[0];
                out.topk_radix_rows = counts[1];
            }
        }
        return out;
    }

private:
    struct FlashChunkInfo {
        bool eligible = false;
        bool counted_flash = false;
        std::uint32_t session = 0;
        std::uint32_t start_pos = 0;
        std::uint32_t valid_rows = 0;
    };

    bool score_or_pick_probing() const {
        return env_.shape.points != nullptr &&
               (env_.shape.points->wants(kQsaOwnScores) || env_.shape.points->wants(kQsaOwnPicks));
    }

    // Tiled causal FlashAttention for all-visible single-session Chunk Steps (P + n <= 2048, P % 32 == 0).
    void run_flash_attention(int i, const FlashChunkInfo& fc) {
        const std::uint32_t s_q = ((fc.valid_rows + 31U) / 32U) * 32U;
        const std::uint32_t s_k = ((fc.start_pos + fc.valid_rows + 31U) / 32U) * 32U;

        if (qsa32_) {
            ttnn::typecast(qh_, ttnn::DataType::BFLOAT16, std::nullopt, q16_);
        }
        const ttnn::Tensor& q_full = qsa32_ ? q16_ : qh_;
        std::optional<ttnn::Tensor> q_slice;
        if (s_q < R_) {
            q_slice = ttnn::slice(q_full, Index{0, 0, 0, 0}, Index{1, kHeads, s_q, kDim}, kStep);
        }
        const ttnn::Tensor& q_sdpa = q_slice ? *q_slice : q_full;

        std::optional<ttnn::Tensor> k_slice, v_slice;
        const ttnn::Tensor* k_sdpa = nullptr;
        const ttnn::Tensor* v_sdpa = nullptr;
        if (fc.start_pos == 0U) {
            const ttnn::Tensor& k_full = qsa32_ ? k16_ : kh_;
            if (s_q < R_) {
                k_slice = ttnn::slice(k_full, Index{0, 0, 0, 0}, Index{1, kKvHeads, s_q, kDim}, kStep);
                v_slice = ttnn::slice(vh_, Index{0, 0, 0, 0}, Index{1, kKvHeads, s_q, kDim}, kStep);
                k_sdpa = &*k_slice;
                v_sdpa = &*v_slice;
            } else {
                k_sdpa = &k_full;
                v_sdpa = &vh_;
            }
        } else {
            const std::uint32_t u = fc.session;
            k_slice = ttnn::slice(state_.k(i), Index{u, 0, 0, 0}, Index{u + 1U, kKvHeads, s_k, kDim}, kStep);
            v_slice = ttnn::slice(state_.v(i), Index{u, 0, 0, 0}, Index{u + 1U, kKvHeads, s_k, kDim}, kStep);
            k_sdpa = &*k_slice;
            v_sdpa = &*v_slice;
        }

        const ttnn::operations::transformer::SDPAProgramConfig cfg{
            .compute_with_storage_grid_size = env_.device.compute_with_storage_grid_size(),
            .sub_core_grids = std::nullopt,
            .q_chunk_size = std::min<std::size_t>(128U, s_q),
            .k_chunk_size = std::min<std::size_t>(256U, s_k),
            .exp_approx_mode = false};

        const std::optional<ttnn::Tensor> cu_window =
            fc.start_pos > 0U ? std::optional<ttnn::Tensor>(env_.tables.tensor(kFlashCuSeqlens)) : std::nullopt;
        ttnn::Tensor out_bf16 = ttnn::transformer::scaled_dot_product_attention(
            q_sdpa,
            *k_sdpa,
            *v_sdpa,
            std::nullopt,
            true,
            kScale,
            std::nullopt,
            std::nullopt,
            cfg,
            hifi4_,
            std::nullopt,
            cu_window,
            fc.start_pos,
            std::nullopt,
            true);

        if (s_q == R_) {
            if (qsa32_) {
                ttnn::typecast(out_bf16, ttnn::DataType::FLOAT32, std::nullopt, attn_);
            } else {
                ttnn::copy(out_bf16, attn_);
            }
        } else {
            if (qsa32_) {
                ttnn::Tensor out_f32 = ttnn::typecast(out_bf16, ttnn::DataType::FLOAT32);
                ttnn::experimental::slice_write(out_f32, attn_, Index{0, 0, 0, 0}, Index{1, 1, s_q, kQ}, kStep);
                out_f32.deallocate();
            } else {
                ttnn::experimental::slice_write(out_bf16, attn_, Index{0, 0, 0, 0}, Index{1, 1, s_q, kQ}, kStep);
            }
        }
        out_bf16.deallocate();
        if (q_slice) {
            q_slice->deallocate();
        }
        if (k_slice) {
            k_slice->deallocate();
        }
        if (v_slice) {
            v_slice->deallocate();
        }
    }

    void ensure_unfused_prep_scratch() {
        if (rope32_.has_value()) {
            return;
        }
        ttnn::MeshDevice& d = env_.device;
        const auto f32 = ttnn::DataType::FLOAT32, bf16 = ttnn::DataType::BFLOAT16;
        Angles angles(d, R_, true);
        Angles pool_angles(d, R_, true);
        ttnn::Tensor k_normed = scratch(env_, kKv, att_dt_);
        ttnn::Tensor kh = dense::page_view(k_normed, ttnn::Shape({1, kKvHeads, R_, kDim}));
        ttnn::Tensor vh = dense::page_view(v_, ttnn::Shape({1, kKvHeads, R_, kDim}));
        ttnn::Tensor k16 = heads(d, kKvHeads, R_, kDim, bf16);
        ttnn::Tensor ix_q = scratch(env_, kIxQ, f32);
        ttnn::Tensor ix_q_normed = scratch(env_, kIxQ, ix_dt_);
        ttnn::Tensor ix_qh = dense::page_view(ix_q_normed, ttnn::Shape({1, kIxHeads, R_, kIxDim}));
        ttnn::Tensor raw = scratch(env_, kIxDim, f32);
        ttnn::Tensor pool = zeros(d, ttnn::Shape({1, 1, 4 * R_, kIxDim}), f32, ttnn::Layout::ROW_MAJOR);
        ttnn::Tensor pool_sum = scratch(env_, kIxDim, f32);
        ttnn::Tensor pooled = scratch(env_, kIxDim, ix_dt_);
        ttnn::Tensor pooled16 = scratch(env_, kIxDim, bf16);
        Rope32Scratch rope32{
            .rot = heads(d, kHeads, R_, kRot, f32),
            .lo = heads(d, kHeads, R_, kRot, f32),
            .xt = heads(d, kHeads, R_, kRot, f32),
            .tmp = heads(d, kHeads, R_, kRot, f32),
            .hi = heads(d, kHeads, R_, kRot, bf16)};
        k_normed_ = std::move(k_normed);
        kh_ = std::move(kh);
        vh_ = std::move(vh);
        k16_ = std::move(k16);
        ix_q_ = std::move(ix_q);
        ix_q_normed_ = std::move(ix_q_normed);
        ix_qh_ = std::move(ix_qh);
        raw_ = std::move(raw);
        pool_ = std::move(pool);
        pool_sum_ = std::move(pool_sum);
        pooled_ = std::move(pooled);
        pooled16_ = std::move(pooled16);
        angles_.emplace(std::move(angles));
        pool_angles_.emplace(std::move(pool_angles));
        rope32_.emplace(std::move(rope32));
    }

    LayerConsts load(int layer) {
        const auto replicated = [&](const std::string& name, std::uint32_t d, std::uint32_t h) {
            const std::vector<bfloat16> v = bf16_values(env_, layer, "self_attn." + name, d, "qsa");
            std::vector<bfloat16> row;
            row.reserve(std::size_t{d} * h);
            for (std::uint32_t k = 0; k < h; ++k) {
                row.insert(row.end(), v.begin(), v.end());
            }
            return ttnn::Tensor::from_vector(
                std::move(row), spec(ttnn::Shape({1, d * h}), ttnn::DataType::BFLOAT16), &env_.device);
        };
        LayerConsts out;
        if (!kv_only_) {
            out.q_norm = replicated("q_norm.weight", kDim, kHeads);
            out.ix_q = replicated("indexer.q_layernorm.weight", kIxDim, kIxHeads);
        }
        out.k_norm = replicated("k_norm.weight", kDim, kKvHeads);
        out.ix_k = replicated("indexer.k_layernorm.weight", kIxDim, 1);
        return out;
    }

    // x's dtype for q, k and v.
    ttnn::DataType att_in() const { return qsa32_ ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16; }

    // A HiFi4 weight matmul planned on the first loaded QSA layer's weight (or the Drafter layer's).
    static WeightMatmul weight_matmul(
        StageEnv& env,
        std::optional<int> drafter_layer,
        std::string_view name,
        ttnn::DataType out,
        ttnn::DataType in0) {
        const ttnn::Tensor* w =
            drafter_layer ? &env.weight(*drafter_layer, name) : env.first_loaded(name, env.args.qsa_layers);
        return {env, name, w, tt::tt_metal::MathFidelity::HiFi4, out, in0, drafter_layer.has_value()};
    }

    // q_proj's [R, 8192]: head h's q is tile columns 16h … 16h + 7, its gate 16h + 8 … 16h + 15. On the ROW_MAJOR
    // page view [1, R/32 · 16, 16, 1024] each is one slice of 8 rows, the token-major [R, 4096] TILE pages in order.
    void split_q_gate() {
        const std::uint32_t groups = R_ / 32 * kHeads;
        const auto rows = [&](const ttnn::Tensor& t, std::uint32_t n) {
            return dense::page_view(t, ttnn::Shape({1, groups, n, kTileValues}), 0, ttnn::Layout::ROW_MAJOR);
        };
        constexpr std::uint32_t half = kDim / 32;
        const ttnn::Tensor all = rows(qp_, 2 * half);
        ttnn::slice(all, Index{0, 0, 0, 0}, Index{1, groups, half, kTileValues}, kStep, std::nullopt, rows(q_, half));
        ttnn::slice(
            all, Index{0, 0, half, 0}, Index{1, groups, 2 * half, kTileValues}, kStep, std::nullopt, rows(gate_, half));
    }

    // Columns [from, from + width) of a [1,1,R,W] TILE into out [1,1,R,width] TILE (tile-aligned).
    void columns(const ttnn::Tensor& t, std::uint32_t from, std::uint32_t width, const ttnn::Tensor& out) const {
        ttnn::slice(t, Index{0, 0, 0, from}, Index{1, 1, R_, from + width}, kStep, std::nullopt, out);
    }

    // RoPE of every head of x [1,H,R,D] in place, bf16 (dense::rope) or fp32 (rope32).
    void rotate(const ttnn::Tensor& x, bool fp32, const Angles& a, const dense::RopeScratch& scratch) const {
        if (fp32) {
            rope32(x, a.cos32, a.sin32, rope_->trans64, *rope32_, hifi4_);
        } else {
            dense::rope(x, a.cos, a.sin, rope_->trans, scratch);
        }
    }

    // Head-major [1,2,R,256] K or V rows (bf16, or fp32 typecast to k16_ first) into the set's [N,2,S,256] state.
    void write_kv(const ttnn::Tensor& h, const ttnn::Tensor& state) {
        const bool fp32 = h.dtype() != ttnn::DataType::BFLOAT16;
        if (fp32) {
            ttnn::typecast(h, ttnn::DataType::BFLOAT16, std::nullopt, k16_);
        }
        const ttnn::Tensor src =
            ttnn::experimental::view(ttnn::untilize(fp32 ? k16_ : h), ttnn::Shape({1, 1, kKvHeads * R_, kDim}));
        const auto& s = state.logical_shape();
        ops::write_tile_rows(
            src, env_.tables.tensor(kKvRows), dense::page_view(state, ttnn::Shape({1, 1, s[0] * s[1] * s[2], kDim})));
    }

    // The pooled keys of the rows closing a block: the raw keys of its 4 positions (the set's tail slots before the
    // step, the step's own rows) scattered into pool_'s 4 slabs (slab j at rows j·R …, row c for the row closing the
    // block), summed in fp32 and · 0.25 (rounded to bf16 unless indexer), k_layernorm, RoPE at 4b, written to the
    // set's pooled rows.
    void pool(const LayerConsts& c, int i, const ttnn::Tensor& raw) {
        const StepTables& t = env_.tables;
        ops::write_rows(state_.tail(i), t.tensor(kPoolFromTails), pool_, 0);
        ops::write_rows(raw, t.tensor(kPoolFromKeys), pool_, 0);
        const auto slab = [&](std::uint32_t j) {
            return ttnn::to_layout(
                dense::page_view(
                    pool_, ttnn::Shape({1, 1, R_, kIxDim}), std::uint64_t{j} * R_, ttnn::Layout::ROW_MAJOR),
                ttnn::Layout::TILE);
        };
        add(slab(0), slab(1), pool_sum_);
        add(pool_sum_, slab(2), pool_sum_);
        add(pool_sum_, slab(3), pool_sum_);
        ttnn::multiply(pool_sum_, 1.0f / kRatio, std::nullopt, std::nullopt, pool_sum_);
        if (!ix32_) {
            ttnn::typecast(pool_sum_, ttnn::DataType::BFLOAT16, std::nullopt, pool16_);
            ttnn::typecast(pool16_, ttnn::DataType::FLOAT32, std::nullopt, pool_sum_);
        }
        ops::block_norm(pool_sum_, c.ix_k, eps_, pooled_, kIxDim, true);
        pool_angles_->gather(*rope_, t.tensor(kPoolPositions));
        rotate(pooled_, ix32_, *pool_angles_, pool_rope_);
        if (ix32_) {
            ttnn::typecast(pooled_, ttnn::DataType::BFLOAT16, std::nullopt, pooled16_);
        }
        ops::write_tile_rows(ttnn::untilize(ix32_ ? pooled16_ : pooled_), t.tensor(kPooledRows), state_.pooled(i));
    }

    // indexer_score_dsa per block of B rows (bf16 q, the set's pooled keys, weights 1/√128; its causal mask inert at
    // ratio 1 and chunk_start_idx T − 32; rows masked by row_kv_len, columns from kv_start's floor32 to kv_len's
    // ceil32), then topk_large_indices in each row's window, slice-written into picks_. Eager: the scores of those
    // columns as the own-scores point.
    void score(int layer, int i) {
        const StepTables& t = env_.tables;
        const ttnn::Tensor& keys = state_.pooled(i);
        const std::uint32_t T = keys.logical_shape()[2];
        const ttnn::Tensor& q = ix32_ ? ix_q16_ : ix_qh_;
        const bool probing = env_.shape.points != nullptr;
        std::uint32_t lo = 0, hi = 0;
        if (probing) {
            const auto [start, len] = spans_.at(static_cast<std::size_t>(env_.shape.chunk));
            lo = start / 32 * 32;
            hi = std::min((len + 31) / 32 * 32, T);
        }
        if (fused_4c_) {
            const ttnn::Tensor& live_rows = t.tensor("live_rows");
            ops::qsa_scan(
                q,
                keys,
                t.tensor(kKvStart),
                t.tensor(kKvLen),
                t.tensor(kRowKvLen),
                *scores_,
                ops::QsaScanConfig{.fp32_scores = score_fp32_},
                live_rows);
            const ops::QsaTopkOrder topk_order =
                topk_desc_ ? (score_fp32_ ? ops::QsaTopkOrder::DescendingScore : ops::QsaTopkOrder::FusedBf16)
                           : ops::QsaTopkOrder::AscendingId;
            ops::qsa_topk(
                *scores_,
                t.tensor(kWindows),
                picks_,
                ops::QsaTopkConfig{.order = topk_order, .allow_all_visible_shortcut = true},
                live_rows,
                topk_stats_);
            if (probing) {
                ttnn::Tensor probe =
                    ttnn::slice(*scores_, Index{0, 0, 0, lo}, Index{1, 1, R_, std::max(hi, lo + 32)}, kStep);
                env_.point(kQsaOwnScores, layer, probe);
            }
            return;
        }
        std::vector<ttnn::Tensor> parts;
        for (std::uint32_t first = 0; first < R_; first += B_) {
            const bool whole = B_ == R_;
            const auto rows = [&](const ttnn::Tensor& x) {
                const auto& s = x.logical_shape();
                return ttnn::slice(x, Index{0, 0, first, 0}, Index{s[0], s[1], first + B_, s[3]}, kStep);
            };
            const ttnn::Tensor row_kv_len = whole ? t.tensor(kRowKvLen)
                                                  : ttnn::slice(
                                                        t.tensor(kRowKvLen),
                                                        ttsl::SmallVector<std::uint32_t>{first},
                                                        ttsl::SmallVector<std::uint32_t>{first + B_},
                                                        ttsl::SmallVector<std::uint32_t>{1});
            const ttnn::Tensor windows = whole ? t.tensor(kWindows)
                                               : ttnn::slice(
                                                     t.tensor(kWindows),
                                                     ttsl::SmallVector<std::uint32_t>{first, 0},
                                                     ttsl::SmallVector<std::uint32_t>{first + B_, 2},
                                                     ttsl::SmallVector<std::uint32_t>{1, 1});
            ttnn::Tensor scores = ttnn::experimental::indexer_score_dsa(
                whole ? q : rows(q),
                keys,
                *weights_,
                T - kKeyPad,
                1,
                {},
                score_,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                false,
                t.tensor(kKvLen),
                row_kv_len,
                t.tensor(kKvStart));
            const ttnn::Tensor top = ttnn::experimental::topk_large_indices(
                scores,
                kTop,
                std::nullopt,
                std::nullopt,
                0,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                windows);
            ttnn::experimental::slice_write(top, picks_, {0, 0, first, 0}, {1, 1, first + B_, kTop}, kStep);
            if (probing) {
                parts.push_back(ttnn::slice(scores, Index{0, 0, 0, lo}, Index{1, 1, B_, std::max(hi, lo + 32)}, kStep));
            }
            scores.deallocate();
        }
        if (probing) {
            ttnn::Tensor probe = parts.size() == 1 ? parts.front() : ttnn::concat(parts, 2);
            env_.point(kQsaOwnScores, layer, probe);
        }
    }

    StageEnv& env_;
    QsaState& state_;
    std::optional<int> drafter_layer_;
    bool kv_only_ = false;
    std::uint32_t R_;
    bool qsa32_, ix32_, fused_4c_, fused_4d_;
    bool score_fp32_ = false;  // fused 4C decode with qwen4.qsa.score_fp32: FP32 score buffer and qsa_scan
    bool topk_desc_ = false;   // fused 4C decode with qwen4.qsa.topk_desc: FusedBf16 / DescendingScore top-k order
    bool qsa_packed_ = false;
    bool qsa_fused_decode_ = false;
    bool gated_sharded_ = false;
    ttnn::DataType att_dt_, ix_dt_;
    float eps_;
    ttnn::ComputeKernelConfig hifi4_, score_;
    std::shared_ptr<RopeHolder> rope_;
    std::optional<Angles> angles_, pool_angles_;  // at qsa.positions, at qsa.pool_positions
    std::uint32_t B_ = 32;                        // score block rows
    // [1,1,R,·] TILE unless said: q_proj's out [R, 8192] fp32; q and gate token-major [R, 4096] fp32; the normed q
    // and k and the attention's out and gated input in the attention's dtype; k [R, 512] fp32, v [R, 512] bf16.
    ttnn::Tensor qp_, q_, gate_, q_normed_, k_, k_normed_, v_, attn_, gated_;
    ttnn::Tensor qh_, kh_, vh_;  // head-major [1,16|2|2,R,256]: page views of the token-major ones at R 32
    ttnn::Tensor k16_;           // fp32 attention: kh_ in bf16, the K write's source
    ttnn::Tensor q16_;           // fp32 chunk attention: qh_ in bf16, FlashAttention's Q input
    // The indexer: index_qk_proj's out [R, 640] (its dtype; qk32_ its fp32 copy otherwise), q [R, 512] fp32, normed
    // q, head-major [1,4,R,128] (a page view at R 32; ix_q16_ its bf16 copy, the scorer's), the raw key [R, 128] fp32.
    ttnn::Tensor qk_, qk32_, ix_q_, ix_q_normed_, ix_qh_, ix_q16_, raw_;
    ttnn::Tensor qk_pad_;  // index_qk_proj's padded output when its weight is padded
    bool qk_padded_ = false;
    ttnn::Tensor pool_;                       // [1,1,4R,128] fp32 ROW_MAJOR: the 4 slabs of the raw keys pooled
    ttnn::Tensor pool_sum_, pool16_;          // [R, 128] fp32, bf16
    ttnn::Tensor pooled_, pooled16_;          // the pooled keys normed and rotated (the indexer's dtype), bf16
    std::optional<ttnn::Tensor> weights_;     // [1,1,B,4] bf16: 1/√128; omitted on fused 4C decode
    std::optional<ttnn::Tensor> scores_;      // [1,1,32,T] ROW_MAJOR bf16 (or fp32 with score_fp32_); fused 4C decode
    std::optional<ttnn::Tensor> topk_stats_;  // [2] u32 ROW_MAJOR; allocated only when dispatch telemetry is enabled
    QsaSelectDispatchStats dispatch_stats_{};
    ttnn::Tensor picks_;                // [1,1,R,512] u32 ROW_MAJOR
    std::optional<ttnn::Tensor> list_;  // [1,1,R,2052] u32 ROW_MAJOR; omitted on fused 4D decode
    dense::RopeScratch q_rope_, k_rope_, ix_rope_, pool_rope_;
    std::optional<Rope32Scratch> rope32_;
    std::map<int, LayerConsts> consts_;                           // by loaded QSA layer
    std::vector<std::pair<std::uint32_t, std::uint32_t>> spans_;  // by chunk: (kv_start, kv_len), the probe's
    std::vector<FlashChunkInfo> flash_chunks_;                    // by chunk: causal FlashAttention dispatch state
    std::optional<WeightMatmul> q_mm_, k_mm_, v_mm_;
    std::optional<WeightMatmul> o_mm_;
    std::optional<WeightMatmul> qk_mm_;
};

}  // namespace

void check_qsa_args(const Qwen4Args& a) {
    const auto need = [](const char* field, auto value, auto want) {
        if (value != want) {
            std::ostringstream s;
            s << "qwen4 qsa: " << field << " " << value << ", not " << want;
            throw std::invalid_argument(s.str());
        }
    };
    need("num_attention_heads", a.num_attention_heads, static_cast<int>(kHeads));
    need("num_key_value_heads", a.num_key_value_heads, static_cast<int>(kKvHeads));
    need("head_dim", a.head_dim, static_cast<int>(kDim));
    need("indexer_n_heads", a.indexer_n_heads, static_cast<int>(kIxHeads));
    need("indexer_kv_heads", a.indexer_kv_heads, 1);
    need("indexer_head_dim", a.indexer_head_dim, static_cast<int>(kIxDim));
    need("indexer_compress_ratio", a.indexer_compress_ratio, static_cast<int>(kRatio));
    need("indexer_budget", a.indexer_budget, static_cast<int>(kBudget));
    const double rotary = a.head_dim * a.partial_rotary_factor;
    if (rotary != kRot) {
        throw std::invalid_argument(
            "qwen4 qsa: head_dim · partial_rotary_factor " + std::to_string(a.head_dim) + "·" +
            str(a.partial_rotary_factor) + " = " + str(rotary) + ", not 64");
    }
    need("output_gate_type", a.output_gate_type, std::string("sigmoid"));
}

std::uint32_t qsa_score_rows(std::uint32_t R, std::uint64_t T) {
    if (R < 32 || R % 32 != 0 || T == 0) {
        throw std::invalid_argument(
            "qwen4 qsa: score rows of R " + std::to_string(R) + " over T " + std::to_string(T) +
            " (R a positive multiple of 32, T positive)");
    }
    for (std::uint32_t b = R; b > 32; b -= 32) {
        if (R % b == 0 && std::uint64_t{b} * T * 2 <= kScoreBytes) {
            return b;
        }
    }
    return 32;
}

bool qsa_fused_gather_enabled(
    std::uint32_t R, bool is_drafter, bool kv_only, bool qsa_fused, bool qsa32, bool ix32, ttnn::DataType kv_dtype) {
    return !is_drafter && !kv_only && R == 32 && qsa_fused && qsa32 && ix32 && kv_dtype == ttnn::DataType::BFLOAT8_B;
}

bool qsa_fused_select_enabled(
    std::uint32_t R, bool is_drafter, bool kv_only, bool qsa_fused, bool qsa32, bool ix32, ttnn::DataType kv_dtype) {
    return !is_drafter && !kv_only && R == 32 && qsa_fused && qsa32 && ix32 && kv_dtype == ttnn::DataType::BFLOAT8_B;
}

bool qsa_prefill_flash_enabled(std::uint32_t R, bool is_drafter, bool kv_only, const QsaTables& q, bool probing) {
    return R > 32U && !is_drafter && !kv_only && !probing && q.single_session_contiguous && q.all_visible &&
           (q.single_start_pos % 32U) == 0U &&
           (std::uint64_t{q.single_start_pos} + q.single_valid_rows) <= std::uint64_t{kBudget};
}

std::uint32_t qsa_effective_kv_len(const QsaTables& q, bool fused_select, bool probing) {
    if (fused_select && q.all_visible && !probing) {
        return 0U;
    }
    return q.kv_len;
}

std::unique_ptr<Stage> make_qsa(StageEnv& env) {
    check_qsa_args(env.args);
    auto* state = dynamic_cast<QsaState*>(env.state.qsa.get());
    if (state == nullptr) {
        return std::make_unique<UnloadedQsa>();
    }
    return std::make_unique<Qsa>(env, *state);
}

std::unique_ptr<Stage> make_drafter_qsa(StageEnv& env, int drafter_layer, bool kv_only) {
    check_qsa_args(env.args);
    auto* state = dynamic_cast<QsaState*>(env.state.qsa.get());
    if (state == nullptr) {
        throw std::logic_error("qwen4 drafter qsa: QsaState is not allocated");
    }
    if (state->layers() <= kDrafterQsa) {
        throw std::logic_error("qwen4 drafter qsa: QsaState has no Drafter layer");
    }
    return std::make_unique<Qsa>(env, *state, drafter_layer, kv_only);
}

void qsa_run_kv_only(Stage& stage, int layer) {
    auto* qsa = dynamic_cast<Qsa*>(&stage);
    if (qsa == nullptr) {
        throw std::logic_error("qwen4 qsa_run_kv_only: stage is not Qsa");
    }
    qsa->run_kv_only(layer);
}

void fill_qsa_tables(Stage& stage, const QsaTables& q, int chunk, StepTables& t) {
    auto* qsa = dynamic_cast<Qsa*>(&stage);
    if (qsa == nullptr) {
        throw std::logic_error("qwen4 fill_qsa_tables: stage is not Qsa");
    }
    qsa->fill(q, chunk, t);
}

void enable_qsa_select_telemetry(Stage& stage, bool enable) {
    auto* qsa = dynamic_cast<Qsa*>(&stage);
    if (qsa == nullptr) {
        throw std::logic_error("qwen4 enable_qsa_select_telemetry: stage is not Qsa");
    }
    qsa->enable_select_telemetry(enable);
}

void reset_qsa_select_dispatch_stats(Stage& stage) {
    auto* qsa = dynamic_cast<Qsa*>(&stage);
    if (qsa == nullptr) {
        throw std::logic_error("qwen4 reset_qsa_select_dispatch_stats: stage is not Qsa");
    }
    qsa->reset_select_dispatch_stats();
}

QsaSelectDispatchStats qsa_select_dispatch_stats(const Stage& stage) {
    const auto* qsa = dynamic_cast<const Qsa*>(&stage);
    if (qsa == nullptr) {
        throw std::logic_error("qwen4 qsa_select_dispatch_stats: stage is not Qsa");
    }
    return qsa->select_dispatch_stats();
}

}  // namespace ttiom::models::qwen4
