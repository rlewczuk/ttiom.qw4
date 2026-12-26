// SPDX-License-Identifier: Apache-2.0

#include "host/card_host_form.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "host/card_host_kernels.hpp"
#include "host/cpu_features.hpp"
#include "host/mxfp4_kernels.hpp"
#include "host/sweep.hpp"
#include "ttiom/loader/card.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom::host::detail {

namespace {

constexpr int kTile = 32;
constexpr int kChunk = 16;
constexpr int kQuantizeRows = 4;
constexpr std::size_t kFixedBytes = std::size_t{64} * 1024;
const char* const kWho = "HostKernel (card)";

[[noreturn]] void invalid(const std::string& what) { throw std::invalid_argument(std::string(kWho) + ": " + what); }

std::uint64_t expected_card_slice_bytes(gguf::Type type, int out_n, int in_k) {
    if (out_n <= 0 || in_k <= 0 || out_n % kTile != 0 || in_k % kTile != 0) {
        invalid(
            "Card expert shape [" + std::to_string(out_n) + ", " + std::to_string(in_k) +
            "] must be positive multiples of 32");
    }
    const std::uint64_t nt = static_cast<std::uint64_t>(out_n / kTile);
    const std::uint64_t kt = static_cast<std::uint64_t>(in_k / kTile);
    switch (type) {
        case gguf::Type::TTIOM_BFP4_B: return kt * nt * 576ULL;
        case gguf::Type::TTIOM_MXFP4_CODED:
            if (in_k % 64 != 0) {
                invalid("TTIOM_MXFP4_CODED requires K % 64 == 0, got K=" + std::to_string(in_k));
            }
            return (kt * nt / 2ULL) * 1088ULL;
        case gguf::Type::TTIOM_BFP8_B: return kt * nt * 1088ULL;
        default: invalid("unsupported Card expert tensor type " + std::string(gguf::type_name(type)));
    }
}

// Evaluate 32 output rows [32*nt_idx .. 32*nt_idx+31] of W [N, K] stored as TTIOM_BFP4_B [nt, kt, 576] kn tiles.
void dot_tile_block_bfp4_kn(const std::byte* slice, int nt_idx, int kt, const float* x, float* out32) {
    std::fill_n(out32, kTile, 0.0F);
    const std::byte* nt_base = slice + static_cast<std::size_t>(nt_idx) * static_cast<std::size_t>(kt) * 576U;
    for (int kt_idx = 0; kt_idx < kt; ++kt_idx) {
        const std::byte* tile = nt_base + static_cast<std::size_t>(kt_idx) * 576U;
        const float* x_tile = x + static_cast<std::size_t>(kt_idx) * kTile;
        for (int f = 0; f < 4; ++f) {
            const int k_face = (f / 2) * 16;
            const int n_face = (f % 2) * 16;
            const std::byte* f_exp = tile + static_cast<std::size_t>(f) * 16U;
            const std::byte* f_nib = tile + 64U + static_cast<std::size_t>(f) * 128U;
            for (int fr = 0; fr < 16; ++fr) {
                const int e = std::to_integer<int>(f_exp[fr]);
                if (e == 0) {
                    continue;
                }
                const float scale = std::ldexp(1.0F, e - 129);
                const float xk = x_tile[k_face + fr] * scale;
                const std::byte* row_nib = f_nib + static_cast<std::size_t>(fr) * 8U;
                float* dst = out32 + n_face;
                for (int p = 0; p < 8; ++p) {
                    const unsigned b = std::to_integer<unsigned>(row_nib[p]);
                    const unsigned lo = b & 0x0FU;
                    const unsigned hi = (b >> 4U) & 0x0FU;
                    const float vlo = (lo & 8U) != 0 ? -static_cast<float>(lo & 7U) : static_cast<float>(lo & 7U);
                    const float vhi = (hi & 8U) != 0 ? -static_cast<float>(hi & 7U) : static_cast<float>(hi & 7U);
                    dst[2 * p] += xk * vlo;
                    dst[2 * p + 1] += xk * vhi;
                }
            }
        }
    }
}

// Evaluate 32 output rows [32*tr .. 32*tr+31] of W [N, K] stored as TTIOM_MXFP4_CODED [rt, ct/2, 1088] pages.
void dot_tile_block_mxfp4_coded(const std::byte* slice, int tr, int ct, const float* x, float* out32) {
    static constexpr std::array<float, 8> kMag = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 4.0F, 3.0F, 6.0F};
    std::fill_n(out32, kTile, 0.0F);
    const int pages_per_row = ct / 2;
    const std::byte* row_base = slice + static_cast<std::size_t>(tr) * static_cast<std::size_t>(pages_per_row) * 1088U;
    for (int pk = 0; pk < pages_per_row; ++pk) {
        const std::byte* page = row_base + static_cast<std::size_t>(pk) * 1088U;
        for (int half = 0; half < 2; ++half) {
            const int tc = 2 * pk + half;
            const float* x_tile = x + static_cast<std::size_t>(tc) * kTile;
            const std::byte* codes = page + (half != 0 ? 576U : 0U);
            const std::byte* exps = page + (half != 0 ? 544U : 512U);
            for (int f = 0; f < 4; ++f) {
                const int i_face = (f / 2) * 16;
                const int j_face = (f % 2) * 16;
                const std::byte* f_codes = codes + static_cast<std::size_t>(f) * 128U;
                const float* x_face = x_tile + j_face;
                for (int fr = 0; fr < 16; ++fr) {
                    const int i = i_face + fr;
                    const float scale = std::ldexp(1.0F, std::to_integer<int>(exps[i]) - 128);
                    const std::byte* row_codes = f_codes + static_cast<std::size_t>(fr) * 8U;
                    float acc = 0.0F;
                    for (int p = 0; p < 8; ++p) {
                        const unsigned b = std::to_integer<unsigned>(row_codes[p]);
                        const unsigned lo = b & 0x0FU;
                        const unsigned hi = (b >> 4U) & 0x0FU;
                        const float vlo = (lo & 8U) != 0 ? -kMag[lo & 7U] : kMag[lo & 7U];
                        const float vhi = (hi & 8U) != 0 ? -kMag[hi & 7U] : kMag[hi & 7U];
                        acc += x_face[2 * p] * vlo + x_face[2 * p + 1] * vhi;
                    }
                    out32[i] += acc * scale;
                }
            }
        }
    }
}

// Evaluate 32 output rows [32*tr .. 32*tr+31] of W [N, K] stored as TTIOM_BFP8_B [rt, ct, 1088] nk tiles.
void dot_tile_block_bfp8_nk(const std::byte* slice, int tr, int ct, const float* x, float* out32) {
    std::fill_n(out32, kTile, 0.0F);
    const std::byte* row_base = slice + static_cast<std::size_t>(tr) * static_cast<std::size_t>(ct) * 1088U;
    for (int tc = 0; tc < ct; ++tc) {
        const std::byte* tile = row_base + static_cast<std::size_t>(tc) * 1088U;
        const float* x_tile = x + static_cast<std::size_t>(tc) * kTile;
        for (int f = 0; f < 4; ++f) {
            const int i_face = (f / 2) * 16;
            const int j_face = (f % 2) * 16;
            const std::byte* f_exp = tile + static_cast<std::size_t>(f) * 16U;
            const std::byte* f_mag = tile + 64U + static_cast<std::size_t>(f) * 256U;
            const float* x_face = x_tile + j_face;
            for (int fr = 0; fr < 16; ++fr) {
                const int e = std::to_integer<int>(f_exp[fr]);
                if (e == 0) {
                    continue;
                }
                const float scale = std::ldexp(1.0F, e - 133);
                const std::byte* row_mag = f_mag + static_cast<std::size_t>(fr) * 16U;
                float acc = 0.0F;
                for (int fc = 0; fc < 16; ++fc) {
                    const unsigned b = std::to_integer<unsigned>(row_mag[fc]);
                    const float v = (b & 0x80U) != 0 ? -static_cast<float>(b & 0x7FU) : static_cast<float>(b & 0x7FU);
                    acc += x_face[fc] * v;
                }
                out32[i_face + fr] += acc * scale;
            }
        }
    }
}

void eval_card_block(gguf::Type type, const std::byte* slice, int tile_n, int kt, const float* x, float* out32) {
    switch (type) {
        case gguf::Type::TTIOM_BFP4_B: dot_tile_block_bfp4_kn(slice, tile_n, kt, x, out32); return;
        case gguf::Type::TTIOM_MXFP4_CODED: dot_tile_block_mxfp4_coded(slice, tile_n, kt, x, out32); return;
        case gguf::Type::TTIOM_BFP8_B: dot_tile_block_bfp8_nk(slice, tile_n, kt, x, out32); return;
        default: invalid("unsupported Card expert tensor type " + std::string(gguf::type_name(type)));
    }
}

void eval_card_rows_avx512(
    gguf::Type type,
    const std::byte* slice,
    int tile_n,
    int kt,
    int n_rows,
    const float* const* xs_fp32,
    const std::byte* const* xs_bf16,
    float* const* out) {
    switch (type) {
        case gguf::Type::TTIOM_BFP4_B: card::bfp4_kn_rows_dot(slice, tile_n, kt, n_rows, xs_fp32, out); return;
        case gguf::Type::TTIOM_MXFP4_CODED: mxfp4::rows_dot(slice, kt, tile_n, n_rows, xs_bf16, out); return;
        case gguf::Type::TTIOM_BFP8_B: card::bfp8_nk_rows_dot(slice, tile_n, kt, n_rows, xs_fp32, out); return;
        default: invalid("unsupported Card expert tensor type " + std::string(gguf::type_name(type)));
    }
}

struct CardLayerMeta {
    std::array<gguf::Type, 3> types{};
    std::array<std::size_t, 3> slice_bytes{};
    std::size_t up_offset = 0;
    std::size_t down_offset = 0;
    std::uint64_t slot_bytes = 0;
    bool needs_x_bf16 = false;
};

struct CardLayout {
    moe::MoeShape shape{};
    bool needs_x_bf16 = false;
    std::vector<CardLayerMeta> layers;
};

std::uint64_t card_scratch_bytes(const CardLayout& layout, int max_rows) {
    const int rows = std::max(max_rows, 1);
    const int picks = PickTable::max_picks_for(kWho, rows, layout.shape.k);
    const std::size_t x_total =
        layout.needs_x_bf16 ? static_cast<std::size_t>(rows) * mxfp4::act_bytes(layout.shape.dim) : 0U;
    const std::size_t h_total =
        static_cast<std::size_t>(picks) * static_cast<std::size_t>(layout.shape.inter) * sizeof(float);
    return x_total + h_total + PickTable::bytes_for(rows, picks, std::max(layout.shape.experts, 1)) + kFixedBytes;
}

class CardHostKernel final : public HostKernel {
public:
    CardHostKernel(const CardLayout& layout, ThreadPool& pool, int max_rows) :
        layout_(layout),
        table_(make_table(layout, max_rows)),
        hidden_(layout.shape.dim),
        inter_(layout.shape.inter),
        use_avx512_(missing_mxfp4_cpu_feature(cpu_features()) == nullptr),
        ha_(static_cast<std::size_t>(table_.max_picks()) * static_cast<std::size_t>(inter_) * sizeof(float)),
        sweep_(pool, units(), layout.shape.experts) {
        if (use_avx512_ && layout_.needs_x_bf16) {
            xa_ = Scratch(static_cast<std::size_t>(table_.max_rows()) * mxfp4::act_bytes(hidden_));
        }
    }

    ~CardHostKernel() override { sweep_.wait(); }
    CardHostKernel(const CardHostKernel&) = delete;
    CardHostKernel& operator=(const CardHostKernel&) = delete;

    void start(
        int layer,
        std::span<const float> x,
        int rows,
        std::span<const ColdPick> picks,
        std::span<float> y,
        int spin_us,
        const WaveReads& waves) override {
        if (sweep_.in_flight()) {
            throw std::logic_error(std::string(kWho) + "::start: a run is in flight");
        }
        const auto t0 = std::chrono::steady_clock::now();
        times_ = {t0, t0, t0, t0};
        const int n_picks = table_.prepare(layer, layout_.shape.backbone_layers, x, rows, picks, y, hidden_);
        const int n_waves = table_.prepare_waves(waves);
        if (n_picks == 0) {
            std::fill(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(rows) * hidden_, 0.0F);
            return;
        }
        layer_ = layer;
        x_data_ = x.data();
        y_data_ = y.data();
        n_rows_ = rows;
        const CardLayerMeta& lm = layout_.layers[static_cast<std::size_t>(layer)];
        SweepJob job;
        job.prologue_tasks = (use_avx512_ && lm.needs_x_bf16)
                                 ? static_cast<std::size_t>((rows + kQuantizeRows - 1) / kQuantizeRows)
                                 : 0U;
        job.n_active = table_.n_active();
        job.landed = table_.active_landed();
        job.waves = table_.waves(n_waves);
        job.hook = waves;
        job.spin_us = spin_us;
        sweep_.start(job);
        started_ = t0;
    }

    JobTimes wait() override {
        if (sweep_.in_flight()) {
            times_ = sweep_.wait();
            times_.start = started_;
        }
        return times_;
    }

private:
    static PickTable make_table(const CardLayout& layout, int max_rows) {
        if (max_rows < 1) {
            invalid("max_rows must be at least 1");
        }
        return PickTable(
            kWho, max_rows, PickTable::max_picks_for(kWho, max_rows, layout.shape.k), layout.shape.experts);
    }

    SweepUnits units() {
        SweepUnits u;
        u.gate_up_units = inter_ / kTile;
        u.down_blocks = hidden_ / kTile;
        u.prologue = &CardHostKernel::quantize_task;
        u.gate_up = &CardHostKernel::gate_up_unit;
        u.down = &CardHostKernel::down_unit;
        u.ctx = this;
        return u;
    }

    std::byte* x_bf16_row(int r) const {
        return xa_.as<std::byte>() + static_cast<std::size_t>(r) * mxfp4::act_bytes(hidden_);
    }

    float* h_slot(int s) const {
        return ha_.as<float>() + static_cast<std::size_t>(s) * static_cast<std::size_t>(inter_);
    }

    std::byte* h_bf16_slot(int s) const { return reinterpret_cast<std::byte*>(h_slot(s)); }

    static void quantize_task(void* ctx, std::size_t task, int /*worker*/) {
        const auto& m = *static_cast<const CardHostKernel*>(ctx);
        const int r0 = static_cast<int>(task) * kQuantizeRows;
        const int r1 = std::min(m.n_rows_, r0 + kQuantizeRows);
        for (int r = r0; r < r1; ++r) {
            const float* xr = m.x_data_ + static_cast<std::size_t>(r) * static_cast<std::size_t>(m.hidden_);
            mxfp4::round_row(xr, m.hidden_, m.x_bf16_row(r));
        }
    }

    static void gate_up_unit(void* ctx, int a, int unit, int /*worker*/) {
        const auto& m = *static_cast<const CardHostKernel*>(ctx);
        const CardLayerMeta& lm = m.layout_.layers[static_cast<std::size_t>(m.layer_)];
        const PickTable& t = m.table_;
        const int e = t.active()[a];
        const int* es = t.exp_start();
        const std::byte* gate = t.record(e);
        const std::byte* up = gate + lm.up_offset;
        const int kt = m.hidden_ / kTile;
        const int c0 = unit * kTile;
        const float limit = m.layout_.shape.swiglu_limit;

        if (!m.use_avx512_) {
            std::array<float, kTile> g_buf{};
            std::array<float, kTile> u_buf{};
            for (int s = es[e]; s < es[e + 1]; ++s) {
                const int row = t.slot_row()[s];
                const float* xr = m.x_data_ + static_cast<std::size_t>(row) * static_cast<std::size_t>(m.hidden_);
                eval_card_block(lm.types[0], gate, unit, kt, xr, g_buf.data());
                eval_card_block(lm.types[1], up, unit, kt, xr, u_buf.data());
                const float weight = t.slot_weight()[s];
                float* dst = m.h_slot(s) + c0;
                for (int j = 0; j < kTile; ++j) {
                    float gv = g_buf[j];
                    float uv = u_buf[j];
                    if (limit > 0.0F) {
                        gv = std::min(gv, limit);
                        uv = std::clamp(uv, -limit, limit);
                    }
                    const float silu = gv / (1.0F + std::exp(-gv));
                    dst[j] = weight * (silu * uv);
                }
            }
            return;
        }

        alignas(64) float g_buf[kChunk * kTile];
        alignas(64) float u_buf[kChunk * kTile];
        float* gp[kChunk];
        float* up_p[kChunk];
        for (int i = 0; i < kChunk; ++i) {
            gp[i] = g_buf + static_cast<std::ptrdiff_t>(i) * kTile;
            up_p[i] = u_buf + static_cast<std::ptrdiff_t>(i) * kTile;
        }
        const float* xs_fp32[kChunk];
        const std::byte* xs_bf16[kChunk];
        const bool down_is_bf16 = (lm.types[2] == gguf::Type::TTIOM_MXFP4_CODED);
        const std::size_t h_bf16_off = mxfp4::act_bytes(c0);

        for (int s0 = es[e]; s0 < es[e + 1]; s0 += kChunk) {
            const int n = std::min(kChunk, es[e + 1] - s0);
            for (int i = 0; i < n; ++i) {
                const int row = t.slot_row()[s0 + i];
                xs_fp32[i] = m.x_data_ + static_cast<std::size_t>(row) * static_cast<std::size_t>(m.hidden_);
                if (lm.needs_x_bf16) {
                    xs_bf16[i] = m.x_bf16_row(row);
                }
            }
            eval_card_rows_avx512(lm.types[0], gate, unit, kt, n, xs_fp32, xs_bf16, gp);
            eval_card_rows_avx512(lm.types[1], up, unit, kt, n, xs_fp32, xs_bf16, up_p);
            for (int i = 0; i < n; ++i) {
                const float weight = t.slot_weight()[s0 + i];
                if (down_is_bf16) {
                    alignas(64) float h_tmp[kTile];
                    mxfp4::h_block(gp[i], up_p[i], weight, limit, h_tmp);
                    mxfp4::round_row(h_tmp, kTile, m.h_bf16_slot(s0 + i) + h_bf16_off);
                } else {
                    card::swiglu_block_fp32(gp[i], up_p[i], weight, limit, m.h_slot(s0 + i) + c0);
                }
            }
        }
    }

    static void down_unit(void* ctx, int a, int block, int /*worker*/) {
        const auto& m = *static_cast<const CardHostKernel*>(ctx);
        const CardLayerMeta& lm = m.layout_.layers[static_cast<std::size_t>(m.layer_)];
        const PickTable& t = m.table_;
        const int c0 = block * kTile;
        const int hidden = m.hidden_;
        if (a == 0) {
            for (int r = 0; r < m.n_rows_; ++r) {
                std::fill_n(
                    m.y_data_ + static_cast<std::size_t>(r) * static_cast<std::size_t>(hidden) + c0, kTile, 0.0F);
            }
        }
        const int e = t.active()[a];
        const int* es = t.exp_start();
        const std::byte* down = t.record(e) + lm.down_offset;
        const int kt = m.inter_ / kTile;

        if (!m.use_avx512_) {
            std::array<float, kTile> o_buf{};
            for (int s = es[e]; s < es[e + 1]; ++s) {
                eval_card_block(lm.types[2], down, block, kt, m.h_slot(s), o_buf.data());
                float* yr =
                    m.y_data_ + static_cast<std::size_t>(t.slot_row()[s]) * static_cast<std::size_t>(hidden) + c0;
                for (int j = 0; j < kTile; ++j) {
                    yr[j] += o_buf[j];
                }
            }
            return;
        }

        alignas(64) float o_buf[kChunk * kTile];
        float* op[kChunk];
        for (int i = 0; i < kChunk; ++i) {
            op[i] = o_buf + static_cast<std::ptrdiff_t>(i) * kTile;
        }
        const float* hs_fp32[kChunk];
        const std::byte* hs_bf16[kChunk];
        const bool down_is_bf16 = (lm.types[2] == gguf::Type::TTIOM_MXFP4_CODED);

        for (int s0 = es[e]; s0 < es[e + 1]; s0 += kChunk) {
            const int n = std::min(kChunk, es[e + 1] - s0);
            for (int i = 0; i < n; ++i) {
                if (down_is_bf16) {
                    hs_bf16[i] = m.h_bf16_slot(s0 + i);
                } else {
                    hs_fp32[i] = m.h_slot(s0 + i);
                }
            }
            eval_card_rows_avx512(lm.types[2], down, block, kt, n, hs_fp32, hs_bf16, op);
            for (int i = 0; i < n; ++i) {
                float* yr =
                    m.y_data_ + static_cast<std::size_t>(t.slot_row()[s0 + i]) * static_cast<std::size_t>(hidden) + c0;
                for (int j = 0; j < kTile; ++j) {
                    yr[j] += op[i][j];
                }
            }
        }
    }

    CardLayout layout_;
    PickTable table_;
    int hidden_;
    int inter_;
    bool use_avx512_ = false;
    Scratch xa_;
    Scratch ha_;
    JobTimes times_;
    std::chrono::steady_clock::time_point started_;

    int layer_ = 0;
    const float* x_data_ = nullptr;
    float* y_data_ = nullptr;
    int n_rows_ = 0;

    Sweep sweep_;
};

class CardHostForm final : public HostForm {
public:
    CardHostForm(const GgufSet& source, const moe::MoeShape& shape) : source_(source) {
        if (shape.backbone_layers < 1 || shape.experts < 1 || shape.k < 1 || shape.dim < 1 || shape.inter < 1 ||
            !(shape.swiglu_limit >= 0.0F)) {
            invalid("invalid MoeShape");
        }
        if (source.layers() != shape.backbone_layers || source.experts() != shape.experts) {
            invalid(
                "GgufSet has " + std::to_string(source.layers()) + " layers and " + std::to_string(source.experts()) +
                " experts, expected " + std::to_string(shape.backbone_layers) + " and " +
                std::to_string(shape.experts));
        }
        if (source.hidden_size() != static_cast<std::uint64_t>(shape.dim) ||
            source.intermediate_size() != static_cast<std::uint64_t>(shape.inter)) {
            invalid(
                "GgufSet dims [" + std::to_string(source.hidden_size()) + ", " +
                std::to_string(source.intermediate_size()) + "] do not match MoeShape [" + std::to_string(shape.dim) +
                ", " + std::to_string(shape.inter) + "]");
        }

        layout_.shape = shape;
        layout_.layers.resize(static_cast<std::size_t>(shape.backbone_layers));
        constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};
        for (int l = 0; l < shape.backbone_layers; ++l) {
            CardLayerMeta& lm = layout_.layers[static_cast<std::size_t>(l)];
            for (std::size_t m = 0; m < 3; ++m) {
                const gguf::Type type = source.expert_type(l, kMats[m]);
                lm.types[m] = type;
                const int in_k = (m == 2) ? shape.inter : shape.dim;
                const int out_n = (m == 2) ? shape.dim : shape.inter;
                const std::uint64_t want = expected_card_slice_bytes(type, out_n, in_k);
                const FileRange sample = source.expert_slice(l, kMats[m], 0);
                if (sample.size != want) {
                    invalid(
                        "layer " + std::to_string(l) + " slice size " + std::to_string(sample.size) + " != expected " +
                        std::to_string(want));
                }
                lm.slice_bytes[m] = static_cast<std::size_t>(want);
            }
            lm.up_offset = lm.slice_bytes[0];
            lm.down_offset = lm.slice_bytes[0] + lm.slice_bytes[1];
            const std::uint64_t payload = lm.slice_bytes[0] + lm.slice_bytes[1] + lm.slice_bytes[2];
            lm.slot_bytes = (payload + 4095ULL) / 4096ULL * 4096ULL;
            lm.needs_x_bf16 =
                (lm.types[0] == gguf::Type::TTIOM_MXFP4_CODED || lm.types[1] == gguf::Type::TTIOM_MXFP4_CODED);
            layout_.needs_x_bf16 = layout_.needs_x_bf16 || lm.needs_x_bf16;
        }
    }

    FileRange locate(int layer, int expert) const override { return locate_slices(layer, expert)[0]; }

    std::array<FileRange, 3> locate_slices(int layer, int expert) const override {
        std::array<FileRange, 3> out{};
        constexpr std::array<Matrix, 3> kMats = {Matrix::gate, Matrix::up, Matrix::down};
        for (std::size_t m = 0; m < 3; ++m) {
            FileRange r = source_.expert_slice(layer, kMats[m], expert);
            r.file = reader::file_id(reader::Pack::coded, r.file);
            out[m] = r;
        }
        return out;
    }

    std::uint64_t slot_bytes(int layer, int /*expert*/) const override {
        if (layer < 0 || layer >= layout_.shape.backbone_layers) {
            throw std::out_of_range("CardHostForm::slot_bytes: layer out of range");
        }
        return layout_.layers[static_cast<std::size_t>(layer)].slot_bytes;
    }

    bool copies_feed_promotions() const override { return true; }

    std::uint64_t sweep_row_scratch() const override {
        const std::uint64_t x_row =
            layout_.needs_x_bf16 ? static_cast<std::uint64_t>(mxfp4::act_bytes(layout_.shape.dim)) : 0ULL;
        return x_row + static_cast<std::uint64_t>(layout_.shape.k) * static_cast<std::uint64_t>(layout_.shape.inter) *
                           sizeof(float);
    }

    std::uint64_t scratch_bytes(int max_rows) const override { return card_scratch_bytes(layout_, max_rows); }

    std::unique_ptr<HostKernel> make_kernel(ThreadPool& pool, int max_rows) const override {
        return std::make_unique<CardHostKernel>(layout_, pool, max_rows);
    }

private:
    const GgufSet& source_;
    CardLayout layout_;
};

}  // namespace

std::unique_ptr<HostForm> make_card_host_form(const GgufSet& source, const moe::MoeShape& shape) {
    return std::make_unique<CardHostForm>(source, shape);
}

}  // namespace ttiom::host::detail
