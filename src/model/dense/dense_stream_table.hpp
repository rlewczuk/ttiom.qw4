// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "dense/weights.hpp"
#include "model/dense/precision.hpp"
#include "ttiom/ops/dense_stream.hpp"

namespace ttiom::models::qwen4 {

enum class DenseStreamRowRegime : std::uint8_t { Decode, Prefill };

struct DenseStreamIo {
    bool l1_input = false;
    bool l1_output = false;
    bool operator==(const DenseStreamIo&) const = default;
};

struct DenseStreamTopology {
    std::uint32_t banks = 0;
    std::uint32_t grid_x = 0;
    std::uint32_t grid_y = 0;
    bool operator==(const DenseStreamTopology&) const = default;
};

struct DenseStreamKey {
    DenseStreamTopology topology;
    std::uint32_t k = 0;
    std::uint32_t n = 0;
    DenseStreamRowRegime row_regime = DenseStreamRowRegime::Decode;
    std::uint32_t rows = 0;  // live rows for Decode (1..4, 16, 32), 2048 for Prefill
    DenseStreamIo io;
    ttiom::ops::WeightFormat weight_format = ttiom::ops::WeightFormat::Bf16;
    ttnn::DataType x_dtype = ttnn::DataType::BFLOAT16;
    ttnn::DataType out_dtype = ttnn::DataType::BFLOAT16;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::uint32_t legacy_k_block = 0;  // old site's K accumulation block in tiles; 0 = whole-K
    ttiom::ops::DenseStreamSchedule schedule = ttiom::ops::DenseStreamSchedule::Default;
};

struct DenseStreamChoice {
    ttiom::ops::DenseStreamConfig config;
    ttiom::ops::DenseStreamPlan plan;
    dense::KOrder k_order = dense::KOrder::Standard;
};

// exact is present whenever a bitwise order-preserving route exists, including direct interleaved sites whose
// matched-block control is slower than the original call (available for Exact-only callers, while `reordered` is the
// faster measured recommendation). It is empty only when no bitwise match exists (unmatched ds::Linear readers-2
// sites' cyclic K start). reordered is present only when a measured configuration beats its matched-block control.
// A Prefill query places the order-preserving Chunk route in both exact and prefill, with reordered empty.
struct DenseStreamResolution {
    std::optional<DenseStreamChoice> exact;
    std::optional<DenseStreamChoice> reordered;
    DenseStreamChoice prefill;  // paired R = 2,048 route, same packed layout
};

namespace detail {

// The sole topology measured by the STREAM-TUNE sweep (Blackhole p150a: 8 DRAM banks, 11x10 compute grid).
inline constexpr DenseStreamTopology kMeasuredDenseStreamTopology{8, 11, 10};

struct DenseStreamTableEntry {
    std::uint32_t k = 0;
    std::uint32_t n = 0;
    DenseStreamIo io;
    ttiom::ops::WeightFormat weight_format = ttiom::ops::WeightFormat::Bf16;
    ttnn::DataType x_dtype = ttnn::DataType::BFLOAT16;
    ttnn::DataType out_dtype = ttnn::DataType::BFLOAT16;
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    std::uint32_t legacy_k_block = 0;
    ttiom::ops::DenseStreamSchedule schedule = ttiom::ops::DenseStreamSchedule::Default;
    std::optional<ttiom::ops::DenseStreamConfig> exact;      // accum_k_block == legacy_k_block
    std::optional<ttiom::ops::DenseStreamConfig> reordered;  // measured win over the exact control
};

// Published reader settings are pinned explicitly (burst tiles and ring depth) so planner
// auto-default changes cannot silently alter the measured configurations.
inline constexpr ttiom::ops::DenseStreamConfig dense_stream_cfg(
    ttiom::ops::WeightFormat format,
    tt::tt_metal::MathFidelity fidelity,
    std::uint32_t accum_k_block,
    std::uint32_t blk_k = 32U) {
    ttiom::ops::DenseStreamConfig cfg;
    cfg.layout = ttiom::ops::DenseStreamLayout::BankLocalNMajor;
    cfg.placement = ttiom::ops::DenseStreamPlacement::Direct16c;
    cfg.fidelity = fidelity;
    cfg.m_live = 1;
    cfg.cores_per_bank = 2;
    cfg.blk_k = blk_k;
    cfg.ring_depth = 4U;
    cfg.use_trid_ring = false;
    cfg.split_k = 1;
    cfg.accum_k_block = accum_k_block;
    cfg.reader_noc = 0;
    cfg.writer_noc = 1;
    cfg.weight_format = format;
    return cfg;
}

// Default entries from docs/perf/exp/261222-STREAM-TUNE.md (on beha, p150a 8x11x10). All use BankLocalNMajor,
// Direct16c, two readers per bank and plain barriers (see that record for the RotatingBank/Spread10/TRID/reader-count
// comparison and the omitted reasons). Only sites whose full-boundary time (including the L1 x repeat+reshard
// conversion) is not slower than the original call are listed; omitted sites return no match so callers keep their
// original route. Exact configs on the direct interleaved entries remain available for order-preserving callers even
// where their matched-block control is slower than the original call.
inline const std::vector<DenseStreamTableEntry>& entries() {
    using tt::tt_metal::MathFidelity;
    using ttiom::ops::WeightFormat;
    constexpr auto h4 = MathFidelity::HiFi4;
    constexpr auto h2 = MathFidelity::HiFi2;
    constexpr auto lofi = MathFidelity::LoFi;
    constexpr auto bf16 = ttnn::DataType::BFLOAT16;
    constexpr auto fp32 = ttnn::DataType::FLOAT32;
    constexpr auto l1 = DenseStreamIo{.l1_input = true, .l1_output = false};
    constexpr auto dram = DenseStreamIo{};

    using Schedule = ttiom::ops::DenseStreamSchedule;
    const auto mixer = [=](std::uint32_t k,
                           std::uint32_t n,
                           ttnn::DataType x,
                           WeightFormat wf = WeightFormat::Bf16,
                           MathFidelity fid = MathFidelity::HiFi4) {
        const auto block = k == 2048 ? 2U : 4U;
        const bool qkv = n == 8192;
        const Schedule key_schedule = qkv ? Schedule::Ascending : Schedule::TwoReaders;
        const bool matched = wf == WeightFormat::Bf16 && fid == h4;
        const std::uint32_t blk_k = matched ? (qkv ? 16U : k == 4096U ? 8U : 32U) : 32U;
        auto cfg = dense_stream_cfg(wf, fid, matched ? block : 0U, blk_k);
        std::optional<ttiom::ops::DenseStreamConfig> reordered;
        if (matched) {
            cfg.schedule = key_schedule;
            cfg.cores_per_bank = n == 4096 ? 4 : 8;
            cfg.use_trid_ring = qkv;
            if (k == 4096U) {
                auto rcfg = dense_stream_cfg(wf, fid, 0U, 32U);
                rcfg.use_trid_ring = true;
                reordered = rcfg;
            }
        } else if (k == 4096U) {
            cfg.use_trid_ring = true;
        }
        return DenseStreamTableEntry{
            .k = k,
            .n = n,
            .io = k == 4096 && x == bf16 ? l1 : dram,
            .weight_format = wf,
            .x_dtype = x,
            .out_dtype = k == 4096 ? fp32 : bf16,
            .fidelity = fid,
            .legacy_k_block = block,
            .schedule = key_schedule,
            .exact = cfg,
            .reordered = reordered};
    };
    const auto bfp8_gr_up = [=](MathFidelity fid) {
        return DenseStreamTableEntry{
            .k = 256,
            .n = 8192,
            .io = dram,
            .weight_format = WeightFormat::Bfp8B,
            .x_dtype = fp32,
            .out_dtype = fp32,
            .fidelity = fid,
            .legacy_k_block = 2,
            .exact = dense_stream_cfg(WeightFormat::Bfp8B, fid, 2, 8),
            .reordered = dense_stream_cfg(WeightFormat::Bfp8B, fid, 0, 8)};
    };
    const auto bfp8_qsa_q = [=](DenseStreamIo io, MathFidelity fid) {
        return DenseStreamTableEntry{
            .k = 2048,
            .n = 8192,
            .io = io,
            .weight_format = WeightFormat::Bfp8B,
            .x_dtype = fp32,
            .out_dtype = fp32,
            .fidelity = fid,
            .legacy_k_block = 2,
            .exact = dense_stream_cfg(WeightFormat::Bfp8B, fid, 2),
            .reordered = io.l1_input ? std::optional<ttiom::ops::DenseStreamConfig>(
                                           dense_stream_cfg(WeightFormat::Bfp8B, fid, 0))
                                     : std::optional<ttiom::ops::DenseStreamConfig>(std::nullopt)};
    };
    static const std::vector<DenseStreamTableEntry> table = {
        // Exact mixer pairs measured on ttb1 (docs/PERF.md). Only live GDN out consumes norm shards.
        mixer(2048, 8192, bf16),
        mixer(2048, 4096, bf16),
        mixer(4096, 2048, bf16),
        mixer(4096, 2048, fp32),
        // Compact BFP8_b mixer entries across HiFi4/HiFi2/LoFi so opt-in lossy mixers stay in BankOrder.
        mixer(2048, 8192, bf16, WeightFormat::Bfp8B, h4),
        mixer(2048, 8192, bf16, WeightFormat::Bfp8B, h2),
        mixer(2048, 8192, bf16, WeightFormat::Bfp8B, lofi),
        mixer(2048, 4096, bf16, WeightFormat::Bfp8B, h4),
        mixer(2048, 4096, bf16, WeightFormat::Bfp8B, h2),
        mixer(2048, 4096, bf16, WeightFormat::Bfp8B, lofi),
        mixer(4096, 2048, bf16, WeightFormat::Bfp8B, h4),
        mixer(4096, 2048, bf16, WeightFormat::Bfp8B, h2),
        mixer(4096, 2048, bf16, WeightFormat::Bfp8B, lofi),
        mixer(4096, 2048, fp32, WeightFormat::Bfp8B, h4),
        mixer(4096, 2048, fp32, WeightFormat::Bfp8B, h2),
        mixer(4096, 2048, fp32, WeightFormat::Bfp8B, lofi),
        // Direct interleaved GR up (K=256 narrow K, N=8192): bitwise Exact at the old block is available; whole-K
        // DRAM is the measured win over both the Exact control and the original call.
        {.k = 256,
         .n = 8192,
         .io = dram,
         .weight_format = WeightFormat::Bf16,
         .x_dtype = fp32,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bf16, h4, 2, 8),
         .reordered = dense_stream_cfg(WeightFormat::Bf16, h4, 0, 8)},
        bfp8_gr_up(h4),
        bfp8_gr_up(h2),
        bfp8_gr_up(lofi),
        // GDN qkv BFP8_b L1 whole-K: Reordered-only (the old readers-2 cyclic K start changes the FP32 summation
        // order even on this fixture). Measured win over the original bfp8-today call (62.4 vs 62.7 us).
        {.k = 2048,
         .n = 8192,
         .io = l1,
         .weight_format = WeightFormat::Bfp8B,
         .x_dtype = bf16,
         .out_dtype = bf16,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = std::nullopt,
         .reordered = dense_stream_cfg(WeightFormat::Bfp8B, h4, 0)},
        // QSA q FP32 direct interleaved: the DRAM entry keeps the bitwise Exact choice available (whole-K DRAM is
        // not a win over the original call, 90.3 vs 90.2 us); the L1 entry adds the measured whole-K win (85.6 us).
        {.k = 2048,
         .n = 8192,
         .io = dram,
         .weight_format = WeightFormat::Bf16,
         .x_dtype = fp32,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bf16, h4, 2),
         .reordered = std::nullopt},
        {.k = 2048,
         .n = 8192,
         .io = l1,
         .weight_format = WeightFormat::Bf16,
         .x_dtype = fp32,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bf16, h4, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bf16, h4, 0)},
        bfp8_qsa_q(dram, h4),
        bfp8_qsa_q(dram, h2),
        bfp8_qsa_q(dram, lofi),
        bfp8_qsa_q(l1, h4),
        bfp8_qsa_q(l1, h2),
        bfp8_qsa_q(l1, lofi),
        // PLE key (bf16 -> fp32) direct interleaved: DRAM whole-K win (80.6 vs 90.0 us), Exact available-only.
        {.k = 2048,
         .n = 8192,
         .io = dram,
         .weight_format = WeightFormat::Bf16,
         .x_dtype = bf16,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bf16, h4, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bf16, h4, 0)},
        // PLE paired kv_proj (bf16 -> fp32, 2048x10240 = key 8192 || value 2048): DRAM BF16 and BFP8_b.
        {.k = 2048,
         .n = 10240,
         .io = dram,
         .weight_format = WeightFormat::Bf16,
         .x_dtype = bf16,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bf16, h4, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bf16, h4, 0)},
        {.k = 2048,
         .n = 10240,
         .io = dram,
         .weight_format = WeightFormat::Bfp8B,
         .x_dtype = bf16,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bfp8B, h4, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bfp8B, h4, 0)},
        {.k = 2048,
         .n = 10240,
         .io = dram,
         .weight_format = WeightFormat::Bfp8B,
         .x_dtype = bf16,
         .out_dtype = fp32,
         .fidelity = h2,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bfp8B, h2, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bfp8B, h2, 0)},
        {.k = 2048,
         .n = 10240,
         .io = dram,
         .weight_format = WeightFormat::Bfp8B,
         .x_dtype = bf16,
         .out_dtype = fp32,
         .fidelity = lofi,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bfp8B, lofi, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bfp8B, lofi, 0)},
        // PLE value (bf16 -> fp32, 2048x2048): DRAM and L1 whole-K wins for BF16 and BFP8_b; Exact available-only.
        {.k = 2048,
         .n = 2048,
         .io = dram,
         .weight_format = WeightFormat::Bf16,
         .x_dtype = bf16,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bf16, h4, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bf16, h4, 0)},
        {.k = 2048,
         .n = 2048,
         .io = l1,
         .weight_format = WeightFormat::Bf16,
         .x_dtype = bf16,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bf16, h4, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bf16, h4, 0)},
        {.k = 2048,
         .n = 2048,
         .io = dram,
         .weight_format = WeightFormat::Bfp8B,
         .x_dtype = bf16,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bfp8B, h4, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bfp8B, h4, 0)},
        {.k = 2048,
         .n = 2048,
         .io = l1,
         .weight_format = WeightFormat::Bfp8B,
         .x_dtype = bf16,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bfp8B, h4, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bfp8B, h4, 0)},
        // Drafter fc embedding/hidden (fp32 -> fp32, 2048x2048) direct interleaved: DRAM and L1 whole-K wins for BF16
        // and BFP8_b; Exact available-only.
        {.k = 2048,
         .n = 2048,
         .io = dram,
         .weight_format = WeightFormat::Bf16,
         .x_dtype = fp32,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bf16, h4, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bf16, h4, 0)},
        {.k = 2048,
         .n = 2048,
         .io = l1,
         .weight_format = WeightFormat::Bf16,
         .x_dtype = fp32,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bf16, h4, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bf16, h4, 0)},
        {.k = 2048,
         .n = 2048,
         .io = dram,
         .weight_format = WeightFormat::Bfp8B,
         .x_dtype = fp32,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bfp8B, h4, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bfp8B, h4, 0)},
        {.k = 2048,
         .n = 2048,
         .io = l1,
         .weight_format = WeightFormat::Bfp8B,
         .x_dtype = fp32,
         .out_dtype = fp32,
         .fidelity = h4,
         .legacy_k_block = 2,
         .exact = dense_stream_cfg(WeightFormat::Bfp8B, h4, 2),
         .reordered = dense_stream_cfg(WeightFormat::Bfp8B, h4, 0)},
    };
    return table;
}

inline std::optional<ttnn::DataType> weight_dtype(ttiom::ops::WeightFormat format) {
    switch (format) {
        case ttiom::ops::WeightFormat::Bf16: return ttnn::DataType::BFLOAT16;
        case ttiom::ops::WeightFormat::Bfp8B: return ttnn::DataType::BFLOAT8_B;
        case ttiom::ops::WeightFormat::Bfp4B: return ttnn::DataType::BFLOAT4_B;
        case ttiom::ops::WeightFormat::Q8Code: return std::nullopt;
    }
    return std::nullopt;
}

inline std::optional<DenseStreamChoice> validate_choice(
    const DenseStreamKey& key,
    const ttiom::ops::DenseStreamConfig& source,
    const ttiom::ops::DenseStreamDeviceInfo& dev,
    ttnn::DataType w_dtype,
    std::uint32_t rows,
    dense::KOrder k_order) {
    ttiom::ops::DenseStreamConfig cfg = source;
    cfg.weight_format = key.weight_format;
    if (rows <= 32U) {
        cfg.m_live = key.rows;
    }
    if (!ttiom::ops::dense_stream_supported(cfg, key.x_dtype, w_dtype, key.out_dtype, rows)) {
        return std::nullopt;
    }
    ttiom::ops::DenseStreamPlan plan;
    try {
        plan = ttiom::ops::plan_dense_stream(key.k, key.n, dev, cfg, key.x_dtype, w_dtype, key.out_dtype, rows);
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
    if (key.io.l1_input && cfg.schedule == ttiom::ops::DenseStreamSchedule::TwoReaders && !plan.stream_x) {
        return std::nullopt;
    }
    if (plan.weight_format != key.weight_format) {
        return std::nullopt;
    }
    return DenseStreamChoice{.config = cfg, .plan = std::move(plan), .k_order = k_order};
}

inline bool same_packing(const ttiom::ops::DenseStreamPlan& a, const ttiom::ops::DenseStreamPlan& b) {
    return a.kt == b.kt && a.nt == b.nt && a.banks == b.banks && a.nt_per_bank == b.nt_per_bank &&
           a.n_padded == b.n_padded;
}

inline std::optional<DenseStreamChoice> make_prefill(
    const DenseStreamKey& key,
    const DenseStreamTableEntry& entry,
    const ttiom::ops::DenseStreamDeviceInfo& dev,
    ttnn::DataType w_dtype,
    const ttiom::ops::DenseStreamPlan& decode_plan) {
    const auto& seed = entry.exact ? *entry.exact : *entry.reordered;
    ttiom::ops::DenseStreamConfig cfg = seed;
    cfg.m_live = 1;
    cfg.layout = ttiom::ops::DenseStreamLayout::BankLocalNMajor;
    cfg.split_k = 1;
    cfg.blk_k = 0;
    cfg.ring_depth = 0;
    cfg.use_trid_ring = false;
    cfg.accum_k_block = 0;
    cfg.schedule = ttiom::ops::DenseStreamSchedule::Default;
    if (entry.schedule != ttiom::ops::DenseStreamSchedule::Default) {
        cfg.cores_per_bank = 4;
    }
    DenseStreamKey pkey = key;
    pkey.row_regime = DenseStreamRowRegime::Prefill;
    pkey.rows = 2048;
    pkey.io = DenseStreamIo{};
    auto prefill = validate_choice(pkey, cfg, dev, w_dtype, 2048U, dense::KOrder::Standard);
    if (!prefill || !same_packing(decode_plan, prefill->plan)) {
        return std::nullopt;
    }
    return prefill;
}

}  // namespace detail

// Looks up a validated dense_stream configuration for a Qwen4 dense site. Returns std::nullopt on an unsupported
// topology/key, unsupported dtypes/format/fidelity, planner failure (including insufficient L1), or an unmeasured
// I/O regime (including L1-sharded output, which no measured entry provides and whose ownership contract is owned by
// the device op), so callers keep their original route before upload.
inline std::optional<DenseStreamResolution> dense_stream_lookup(
    const ttiom::ops::DenseStreamDeviceInfo& dev, const DenseStreamKey& key) {
    using detail::DenseStreamTableEntry;

    if (key.topology != detail::kMeasuredDenseStreamTopology) {
        return std::nullopt;
    }
    if (dev.banks != key.topology.banks || dev.grid_x != key.topology.grid_x || dev.grid_y != key.topology.grid_y) {
        return std::nullopt;
    }
    if (key.row_regime == DenseStreamRowRegime::Decode) {
        const bool full = key.rows == 8U || key.rows == 16U || key.rows == 32U;
        if (key.rows < 1U || (key.rows > 4U && !full)) {
            return std::nullopt;
        }
    } else if (key.rows != 2048U) {
        return std::nullopt;
    }
    const auto w_dtype = detail::weight_dtype(key.weight_format);
    if (!w_dtype) {
        return std::nullopt;
    }
    if (key.row_regime == DenseStreamRowRegime::Prefill && (key.io.l1_input || key.io.l1_output)) {
        return std::nullopt;
    }

    const DenseStreamTableEntry* found = nullptr;
    for (const DenseStreamTableEntry& e : detail::entries()) {
        const bool fields = e.k == key.k && e.n == key.n && e.weight_format == key.weight_format &&
                            e.x_dtype == key.x_dtype && e.out_dtype == key.out_dtype && e.fidelity == key.fidelity &&
                            e.legacy_k_block == key.legacy_k_block && e.schedule == key.schedule;
        const bool drop_io = key.schedule == ttiom::ops::DenseStreamSchedule::TwoReaders && key.rows > 4U;
        const bool io = key.row_regime == DenseStreamRowRegime::Prefill || (drop_io ? DenseStreamIo{} : e.io) == key.io;
        if (fields && io) {
            found = &e;
            break;
        }
    }
    if (found == nullptr) {
        return std::nullopt;
    }

    if (key.row_regime == DenseStreamRowRegime::Prefill) {
        DenseStreamKey dkey = key;
        dkey.row_regime = DenseStreamRowRegime::Decode;
        dkey.rows = 1;
        dkey.io = found->io;
        const auto& seed = found->exact ? *found->exact : *found->reordered;
        auto decode = detail::validate_choice(dkey, seed, dev, *w_dtype, 1, dense::KOrder::Standard);
        if (!decode) {
            return std::nullopt;
        }
        auto prefill = detail::make_prefill(key, *found, dev, *w_dtype, decode->plan);
        if (!prefill) {
            return std::nullopt;
        }
        return DenseStreamResolution{.exact = *prefill, .reordered = std::nullopt, .prefill = *prefill};
    }

    std::optional<DenseStreamChoice> exact;
    if (found->exact) {
        exact = detail::validate_choice(key, *found->exact, dev, *w_dtype, key.rows, dense::KOrder::Standard);
        if (!exact) {
            return std::nullopt;
        }
    }
    std::optional<DenseStreamChoice> reordered;
    if (found->reordered) {
        reordered = detail::validate_choice(key, *found->reordered, dev, *w_dtype, key.rows, dense::KOrder::Reordered);
    }
    if (!exact && !reordered) {
        return std::nullopt;
    }
    const ttiom::ops::DenseStreamPlan& decode_plan = exact ? exact->plan : reordered->plan;
    auto prefill = detail::make_prefill(key, *found, dev, *w_dtype, decode_plan);
    if (!prefill) {
        return std::nullopt;
    }
    return DenseStreamResolution{
        .exact = std::move(exact), .reordered = std::move(reordered), .prefill = std::move(*prefill)};
}

// Synthesizes a host-only DenseStreamDeviceInfo matching the measured Blackhole p150a topology when no live device
// was passed (e.g. host GGUF plan tests); non-matching topologies yield an empty grid so lookup falls back.
inline ttiom::ops::DenseStreamDeviceInfo synthetic_dense_stream_device_info(
    std::uint32_t dram_banks, std::uint32_t dram_cores) {
    ttiom::ops::DenseStreamDeviceInfo info;
    info.banks = dram_banks;
    if (dram_banks == 8U && dram_cores == 110U) {
        info.grid_x = 11;
        info.grid_y = 10;
        info.l1_available_bytes = 1350ULL << 10;
        info.optimal_dram_workers = {{0, 0}, {0, 2}, {0, 4}, {0, 6}, {10, 1}, {10, 3}, {10, 5}, {10, 7}};
    } else {
        info.grid_x = 0;
        info.grid_y = 0;
    }
    return info;
}

struct DenseStreamSiteParams {
    ttnn::DataType x_dtype = ttnn::DataType::BFLOAT16;
    ttnn::DataType out_dtype = ttnn::DataType::BFLOAT16;
    DenseStreamIo io{};
    std::uint32_t legacy_k_block = 0;
    ttiom::ops::DenseStreamSchedule schedule = ttiom::ops::DenseStreamSchedule::Default;
    bool reordered_only = false;
};

// Returns the dense_stream table parameters for the four BF16 mixer projection families, or std::nullopt for sites
// not wired here or excluded by the current fusion/precision mode.
inline std::optional<DenseStreamSiteParams> mixer_dense_stream_site(
    std::string_view table_key, bool gdn_proj, bool gdn_norm, bool qsa32) {
    using Schedule = ttiom::ops::DenseStreamSchedule;
    if (table_key == "linear_attn.in_proj_qkv.weight") {
        if (gdn_proj) {
            return std::nullopt;
        }
        return DenseStreamSiteParams{
            .x_dtype = ttnn::DataType::BFLOAT16,
            .out_dtype = ttnn::DataType::BFLOAT16,
            .io = DenseStreamIo{},
            .legacy_k_block = 2,
            .schedule = Schedule::Ascending};
    }
    if (table_key == "linear_attn.in_proj_z.weight") {
        if (gdn_proj) {
            return std::nullopt;
        }
        return DenseStreamSiteParams{
            .x_dtype = ttnn::DataType::BFLOAT16,
            .out_dtype = ttnn::DataType::BFLOAT16,
            .io = DenseStreamIo{},
            .legacy_k_block = 2,
            .schedule = Schedule::TwoReaders};
    }
    if (table_key == "linear_attn.out_proj.weight") {
        if (!gdn_norm) {
            return std::nullopt;
        }
        return DenseStreamSiteParams{
            .x_dtype = ttnn::DataType::BFLOAT16,
            .out_dtype = ttnn::DataType::FLOAT32,
            .io = DenseStreamIo{.l1_input = true, .l1_output = false},
            .legacy_k_block = 4,
            .schedule = Schedule::TwoReaders};
    }
    if (table_key == "self_attn.o_proj.weight") {
        if (!qsa32) {
            return std::nullopt;
        }
        return DenseStreamSiteParams{
            .x_dtype = ttnn::DataType::FLOAT32,
            .out_dtype = ttnn::DataType::FLOAT32,
            .io = DenseStreamIo{},
            .legacy_k_block = 4,
            .schedule = Schedule::TwoReaders};
    }
    return std::nullopt;
}

// Returns the dense_stream table parameters for every wired standalone dense projection family (the four mixer
// families plus Engram PLE key/value, standalone QSA q_proj, unfused GR input_mix_weight_up, and Drafter
// mtp.fc_embedding/mtp.fc_hidden), or std::nullopt for fused, protected, or omitted sites.
inline std::optional<DenseStreamSiteParams> standalone_dense_stream_site(
    std::string_view table_key,
    bool gdn_proj,
    bool gdn_norm,
    bool gr_fused,
    bool qsa_fused,
    const Precision& precision) {
    if (auto mixer = mixer_dense_stream_site(table_key, gdn_proj, gdn_norm, precision.qsa)) {
        return mixer;
    }
    using Schedule = ttiom::ops::DenseStreamSchedule;
    if (table_key == "ple.key_proj.weight" || table_key == "ple.value_proj.weight" ||
        table_key == "ple.kv_proj.weight") {
        return DenseStreamSiteParams{
            .x_dtype = ttnn::DataType::BFLOAT16,
            .out_dtype = ttnn::DataType::FLOAT32,
            .io = DenseStreamIo{},
            .legacy_k_block = 2,
            .schedule = Schedule::Default,
            .reordered_only = true};
    }
    if (table_key == "self_attn.q_proj.weight") {
        if (qsa_fused || !precision.qsa) {
            return std::nullopt;
        }
        return DenseStreamSiteParams{
            .x_dtype = ttnn::DataType::FLOAT32,
            .out_dtype = ttnn::DataType::FLOAT32,
            .io = DenseStreamIo{.l1_input = true, .l1_output = false},
            .legacy_k_block = 2,
            .schedule = Schedule::Default,
            .reordered_only = true};
    }
    if (table_key == "attn_hyper_connection.input_mix_weight_up.weight" ||
        table_key == "mlp_hyper_connection.input_mix_weight_up.weight" ||
        table_key == "hyper_connection_mixer.input_mix_weight_up.weight" ||
        table_key == "mtp.hyper_connection_mixer.input_mix_weight_up.weight") {
        if (gr_fused || !precision.hc) {
            return std::nullopt;
        }
        return DenseStreamSiteParams{
            .x_dtype = ttnn::DataType::FLOAT32,
            .out_dtype = ttnn::DataType::FLOAT32,
            .io = DenseStreamIo{},
            .legacy_k_block = 2,
            .schedule = Schedule::Default,
            .reordered_only = true};
    }
    if (table_key == "mtp.fc_embedding.weight" || table_key == "mtp.fc_hidden.weight") {
        if (!precision.hc) {
            return std::nullopt;
        }
        return DenseStreamSiteParams{
            .x_dtype = ttnn::DataType::FLOAT32,
            .out_dtype = ttnn::DataType::FLOAT32,
            .io = DenseStreamIo{.l1_input = true, .l1_output = false},
            .legacy_k_block = 2,
            .schedule = Schedule::Default,
            .reordered_only = true};
    }
    return std::nullopt;
}

// Queries dense_stream_lookup at the site's actual shape, dtypes, I/O, fidelity and schedule. Selects `reordered`
// only when `allow_reordered && res->reordered`, else `exact` (KOrder::Standard), else std::nullopt.
inline std::optional<DenseStreamChoice> select_dense_stream_choice(
    const ttiom::ops::DenseStreamDeviceInfo& dev,
    std::uint32_t k,
    std::uint32_t n,
    ttiom::ops::WeightFormat weight_format,
    ttnn::DataType x_dtype,
    ttnn::DataType out_dtype,
    tt::tt_metal::MathFidelity fidelity,
    const DenseStreamSiteParams& site,
    std::uint32_t rows,
    DenseStreamRowRegime row_regime,
    bool allow_reordered) {
    DenseStreamKey key;
    key.topology = DenseStreamTopology{dev.banks, dev.grid_x, dev.grid_y};
    key.k = k;
    key.n = n;
    key.row_regime = row_regime;
    key.rows = rows;
    const bool drop_io = row_regime == DenseStreamRowRegime::Prefill ||
                         (site.schedule == ttiom::ops::DenseStreamSchedule::TwoReaders && rows > 4U);
    key.io = drop_io ? DenseStreamIo{} : site.io;
    key.weight_format = weight_format;
    key.x_dtype = x_dtype;
    key.out_dtype = out_dtype;
    key.fidelity = fidelity;
    key.legacy_k_block = site.legacy_k_block;
    key.schedule = site.schedule;
    const std::optional<DenseStreamResolution> res = dense_stream_lookup(dev, key);
    if (!res) {
        return std::nullopt;
    }
    if (row_regime == DenseStreamRowRegime::Prefill) {
        return res->prefill;
    }
    if (allow_reordered && res->reordered) {
        return *res->reordered;
    }
    if (res->exact) {
        return *res->exact;
    }
    return std::nullopt;
}

}  // namespace ttiom::models::qwen4
