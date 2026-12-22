// SPDX-License-Identifier: Apache-2.0

#include "ops/qsa_proj/plan.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ops/dense_stream/plan.hpp"

namespace ttiom::ops {

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::TensorMemoryLayout;

void validate_kind_k_n(QsaProjKind kind, std::uint32_t k, std::uint32_t n) {
    if (k != detail::kQsaProjK) {
        throw std::invalid_argument("qsa_proj: K must be 2048");
    }
    const std::uint32_t expected_n = detail::qsa_proj_expected_n(kind);
    if (n != expected_n) {
        throw std::invalid_argument(
            std::string("qsa_proj: ") + detail::qsa_proj_kind_name(kind) + " N must be " + std::to_string(expected_n));
    }
}

std::array<detail::QsaProjBlockSpec, detail::kQsaProjNumBlocks> canonicalize_blocks(
    std::span<const detail::QsaProjBlockInput> inputs, std::uint32_t banks) {
    if (inputs.size() != detail::kQsaProjNumBlocks) {
        throw std::invalid_argument("qsa_proj: blocks must contain exactly 4 entries (QGate, K, V, IndexQK)");
    }

    std::array<bool, detail::kQsaProjNumBlocks> seen{};
    std::array<detail::QsaProjBlockSpec, detail::kQsaProjNumBlocks> out{};

    for (const auto& in : inputs) {
        const std::uint32_t idx = detail::qsa_proj_kind_index(in.kind);
        if (seen[idx]) {
            throw std::invalid_argument(
                std::string("qsa_proj: duplicate block kind ") + detail::qsa_proj_kind_name(in.kind));
        }
        seen[idx] = true;

        WeightFormat wfmt = WeightFormat::Bf16;
        if (in.weight_format.has_value()) {
            wfmt = *in.weight_format;
            if (wfmt == WeightFormat::Q8Code) {
                if (in.w_dtype != ttnn::DataType::BFLOAT8_B) {
                    throw std::invalid_argument("qsa_proj: WeightFormat::Q8Code requires BFLOAT8_B storage tiles");
                }
            } else if (detail::weight_format_from_dtype(in.w_dtype) != wfmt) {
                throw std::invalid_argument(
                    std::string("qsa_proj: weight_format does not match weight dtype for ") +
                    detail::qsa_proj_kind_name(in.kind));
            }
        } else {
            wfmt = detail::weight_format_from_dtype(in.w_dtype);
        }

        const std::uint32_t n = detail::qsa_proj_expected_n(in.kind);
        const std::uint32_t nt = n / detail::kQsaProjTile;
        if (wfmt == WeightFormat::Q8Code) {
            using namespace tt::tt_metal;
            if (in.kind == QsaProjKind::IndexQK || in.fidelity != MathFidelity::HiFi4 || !in.scales) {
                throw std::invalid_argument("qsa_proj: Q8Code requires QGate, K or V with HiFi4 and scales");
            }
            const auto grid = in.dram_grid;
            const auto rows = nt / banks;
            const MemoryConfig mc(
                TensorMemoryLayout::WIDTH_SHARDED,
                BufferType::DRAM,
                ShardSpec(
                    CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1})),
                    {rows, detail::kQsaProjK},
                    ShardOrientation::ROW_MAJOR));
            const TensorSpec expected(
                ttnn::Shape({1, 1, rows, banks * detail::kQsaProjK}),
                TensorLayout(ttnn::DataType::UINT16, PageConfig(Layout::ROW_MAJOR), mc));
            if (*in.scales != expected) {
                throw std::invalid_argument("qsa_proj: invalid scale tensor specification");
            }
        } else if (in.scales) {
            throw std::invalid_argument("qsa_proj: scales require explicit Q8Code");
        }
        out[idx] = detail::QsaProjBlockSpec{
            .kind = in.kind,
            .weight_format = wfmt,
            .fidelity = in.fidelity,
            .n = n,
            .nt = nt,
            .nt_per_bank = (nt + banks - 1U) / banks,
        };
    }

    return out;
}

}  // namespace

void pack_qsa_proj_weights_inplace(
    QsaProjKind kind,
    std::span<std::byte> tiles,
    std::size_t tile_bytes,
    std::uint32_t k,
    std::uint32_t n,
    std::uint32_t banks) {
    validate_kind_k_n(kind, k, n);
    if (banks == 0) {
        throw std::invalid_argument("qsa_proj: banks must be >= 1");
    }
    pack_bank_local_nmajor_inplace(tiles, tile_bytes, k / detail::kQsaProjTile, n / detail::kQsaProjTile, banks);
}

MemoryConfig qsa_proj_weight_memory_config(
    QsaProjKind kind,
    std::uint32_t k,
    std::uint32_t n,
    const DenseStreamDeviceInfo& dev,
    ttnn::MeshDevice& mesh_dev,
    const QsaProjConfig& cfg) {
    validate_kind_k_n(kind, k, n);
    if (cfg.placement != DenseStreamPlacement::Direct16c) {
        throw std::invalid_argument("qsa_proj: only DenseStreamPlacement::Direct16c is supported");
    }
    if (dev.banks != detail::kQsaProjBanks) {
        throw std::invalid_argument("qsa_proj: requires an 8-bank DRAM device");
    }
    DenseStreamConfig ds_cfg;
    ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
    ds_cfg.placement = cfg.placement;
    ds_cfg.blk_k = cfg.blk_k;
    ds_cfg.ring_depth = cfg.ring_depth;
    const DenseStreamPlan ds_plan = plan_dense_stream(k, n, dev, ds_cfg);
    return weight_memory_config(ds_plan, mesh_dev);
}

namespace detail {

std::uint32_t qsa_proj_kind_index(QsaProjKind kind) {
    switch (kind) {
        case QsaProjKind::QGate: return 0;
        case QsaProjKind::K: return 1;
        case QsaProjKind::V: return 2;
        case QsaProjKind::IndexQK: return 3;
    }
    throw std::invalid_argument("qsa_proj: unknown QsaProjKind");
}

const char* qsa_proj_kind_name(QsaProjKind kind) {
    switch (kind) {
        case QsaProjKind::QGate: return "QGate";
        case QsaProjKind::K: return "K";
        case QsaProjKind::V: return "V";
        case QsaProjKind::IndexQK: return "IndexQK";
    }
    throw std::invalid_argument("qsa_proj: unknown QsaProjKind");
}

std::uint32_t qsa_proj_expected_n(QsaProjKind kind) {
    switch (kind) {
        case QsaProjKind::QGate: return kQsaProjQGateN;
        case QsaProjKind::K: return kQsaProjKN;
        case QsaProjKind::V: return kQsaProjVN;
        case QsaProjKind::IndexQK: return kQsaProjIndexQKN;
    }
    throw std::invalid_argument("qsa_proj: unknown QsaProjKind");
}

std::uint32_t qsa_proj_expected_nt(QsaProjKind kind) { return qsa_proj_expected_n(kind) / kQsaProjTile; }

std::pair<std::uint32_t, std::uint32_t> qsa_proj_nmajor_bank_col(
    std::uint32_t n, std::uint32_t nt, std::uint32_t banks) {
    if (banks == 0 || n >= nt) {
        throw std::invalid_argument("qsa_proj: invalid BankLocalNMajor column index");
    }
    const std::uint32_t base = nt / banks;
    const std::uint32_t rem = nt % banks;
    const std::uint32_t threshold = rem * (base + 1U);
    if (n < threshold) {
        return {n / (base + 1U), n % (base + 1U)};
    }
    const std::uint32_t off = n - threshold;
    return {rem + off / base, off % base};
}

MemoryConfig qsa_proj_weight_memory_config_from_info(
    QsaProjKind kind, std::uint32_t k, std::uint32_t n, const DenseStreamDeviceInfo& dev, const QsaProjConfig& cfg) {
    validate_kind_k_n(kind, k, n);
    if (cfg.placement != DenseStreamPlacement::Direct16c) {
        throw std::invalid_argument("qsa_proj: only DenseStreamPlacement::Direct16c is supported");
    }
    if (dev.banks != kQsaProjBanks) {
        throw std::invalid_argument("qsa_proj: requires an 8-bank DRAM device");
    }
    DenseStreamConfig ds_cfg;
    ds_cfg.layout = DenseStreamLayout::BankLocalNMajor;
    ds_cfg.placement = cfg.placement;
    ds_cfg.blk_k = cfg.blk_k;
    ds_cfg.ring_depth = cfg.ring_depth;
    const DenseStreamPlan ds_plan = plan_dense_stream(k, n, dev, ds_cfg);
    const CoreRangeSet dram_grid(CoreRange({0, 0}, {dev.banks - 1U, 0}));
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::DRAM,
        ShardSpec(dram_grid, {ds_plan.nt_per_bank * kQsaProjTile, k}, ShardOrientation::ROW_MAJOR));
}

QsaProjDecodePlan plan_qsa_proj_decode(
    const DenseStreamDeviceInfo& dev,
    const QsaProjConfig& cfg,
    ttnn::DataType x_dtype,
    std::span<const QsaProjBlockInput> blocks,
    bool has_live_rows) {
    if (dev.banks != kQsaProjBanks) {
        throw std::invalid_argument("qsa_proj: decode requires an 8-bank DRAM device");
    }
    if (cfg.placement != DenseStreamPlacement::Direct16c) {
        throw std::invalid_argument("qsa_proj: only DenseStreamPlacement::Direct16c is supported");
    }
    if (x_dtype != ttnn::DataType::BFLOAT16 && x_dtype != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument("qsa_proj: x dtype must be FLOAT32 or BFLOAT16");
    }

    QsaProjDecodePlan p;
    p.banks = dev.banks;
    p.cores_per_bank = kQsaProjDecodeCoresPerBank;
    p.total_cores = dev.banks * kQsaProjDecodeCoresPerBank;
    p.kt = kQsaProjKt;
    p.x_dtype = x_dtype;
    p.has_live_rows = has_live_rows;
    p.blocks = canonicalize_blocks(blocks, dev.banks);
    p.cores = select_cores(dev, cfg.placement, p.cores_per_bank);

    for (const auto& blk : p.blocks) {
        if (blk.weight_format == WeightFormat::Bf16) {
            p.has_bf16 = true;
        } else if (blk.weight_format == WeightFormat::Bfp8B || blk.weight_format == WeightFormat::Q8Code) {
            p.has_bfp8 = true;
            p.has_q8 |= blk.weight_format == WeightFormat::Q8Code;
        } else if (blk.weight_format == WeightFormat::Bfp4B) {
            p.has_bfp4 = true;
        }
    }

    std::vector<std::uint32_t> blk_candidates;
    if (cfg.blk_k > 0) {
        if (p.kt % cfg.blk_k != 0) {
            throw std::invalid_argument("qsa_proj: blk_k must divide kt (64)");
        }
        blk_candidates.push_back(cfg.blk_k);
    } else {
        blk_candidates = {32U, 16U, 8U, 4U, 2U, 1U};
    }

    std::vector<std::uint32_t> ring_candidates;
    if (cfg.ring_depth > 0) {
        if (cfg.ring_depth < 2 || cfg.ring_depth > 8) {
            throw std::invalid_argument("qsa_proj: ring_depth must be in [2, 8]");
        }
        ring_candidates.push_back(cfg.ring_depth);
    } else {
        ring_candidates = {4U, 3U};
    }

    const std::uint64_t x_tile = dense_stream_tile_bytes(x_dtype);
    const std::uint64_t cb_in0 = std::uint64_t{p.kt} * x_tile;
    const std::uint64_t w_per_k = (p.has_bf16 ? 2048ULL : 0ULL) + (p.has_bfp8 ? 1088ULL : 0ULL) +
                                  (p.has_bfp4 ? 576ULL : 0ULL) + (p.has_q8 ? 4096ULL : 0ULL);
    const std::uint64_t cb_out = 4ULL * 4096ULL + 4ULL * 2048ULL;
    const std::uint64_t cb_live = has_live_rows ? 64ULL : 0ULL;

    bool found = false;
    for (const std::uint32_t bk : blk_candidates) {
        for (const std::uint32_t rd : ring_candidates) {
            const std::uint64_t total = cb_in0 + std::uint64_t{rd} * bk * w_per_k + cb_out + cb_live;
            if (total <= dev.l1_available_bytes) {
                p.blk_k = bk;
                p.ring_depth = rd;
                p.cb_bytes = total;
                found = true;
                break;
            }
        }
        if (found) {
            break;
        }
    }
    if (!found) {
        throw std::invalid_argument("qsa_proj: decode circular buffers exceed available L1");
    }
    p.chunks_per_n = p.kt / p.blk_k;

    p.core_bank.resize(p.total_cores);
    for (std::uint32_t b = 0; b < kQsaProjNumBlocks; ++b) {
        p.core_n_start[b].resize(p.total_cores);
        p.core_n_end[b].resize(p.total_cores);
        p.core_out_tile_base[b].resize(p.total_cores);
    }

    for (std::uint32_t bank = 0; bank < p.banks; ++bank) {
        for (std::uint32_t idx = 0; idx < p.cores_per_bank; ++idx) {
            const std::uint32_t cid = bank * p.cores_per_bank + idx;
            p.core_bank[cid] = bank;
        }
        for (std::uint32_t b = 0; b < kQsaProjNumBlocks; ++b) {
            const auto [valid_n, out_base] = bank_n_range(p.blocks[b].nt, p.banks, bank);
            const std::uint32_t q = valid_n / p.cores_per_bank;
            const std::uint32_t r = valid_n % p.cores_per_bank;
            for (std::uint32_t idx = 0; idx < p.cores_per_bank; ++idx) {
                const std::uint32_t cid = bank * p.cores_per_bank + idx;
                const std::uint32_t ns = idx * q + std::min(idx, r);
                const std::uint32_t ne = ns + q + (idx < r ? 1U : 0U);
                p.core_n_start[b][cid] = ns;
                p.core_n_end[b][cid] = ne;
                p.core_out_tile_base[b][cid] = out_base;
            }
        }
    }

    return p;
}

QsaProjPrefillPlan plan_qsa_proj_prefill(
    std::uint32_t m_tiles,
    const DenseStreamDeviceInfo& dev,
    const QsaProjConfig& cfg,
    ttnn::DataType x_dtype,
    std::span<const QsaProjBlockInput> blocks) {
    if (m_tiles < 2U) {
        throw std::invalid_argument("qsa_proj: prefill requires m_tiles >= 2 (R > 32)");
    }
    if (dev.banks != kQsaProjBanks) {
        throw std::invalid_argument("qsa_proj: prefill requires an 8-bank DRAM device");
    }
    if (dev.grid_x == 0 || dev.grid_y == 0) {
        throw std::invalid_argument("qsa_proj: invalid compute grid");
    }
    if (cfg.placement != DenseStreamPlacement::Direct16c) {
        throw std::invalid_argument("qsa_proj: only DenseStreamPlacement::Direct16c is supported");
    }
    if (x_dtype != ttnn::DataType::BFLOAT16 && x_dtype != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument("qsa_proj: x dtype must be FLOAT32 or BFLOAT16");
    }

    QsaProjPrefillPlan p;
    p.m_tiles = m_tiles;
    p.kt = kQsaProjKt;
    p.x_dtype = x_dtype;
    p.max_cw = kQsaProjPrefillMaxCw;
    p.blocks = canonicalize_blocks(blocks, dev.banks);

    for (const auto& blk : p.blocks) {
        if (blk.weight_format == WeightFormat::Bf16) {
            p.has_bf16 = true;
        } else if (blk.weight_format == WeightFormat::Bfp8B || blk.weight_format == WeightFormat::Q8Code) {
            p.has_bfp8 = true;
            p.has_q8 |= blk.weight_format == WeightFormat::Q8Code;
        } else if (blk.weight_format == WeightFormat::Bfp4B) {
            p.has_bfp4 = true;
        }
    }

    if (p.has_q8) {
        p.max_cw = 1;
    }
    p.grid_c = std::min<std::uint32_t>(dev.grid_x, kQsaProjPrefillMaxGridC);
    if (m_tiles >= 16U && (m_tiles % 8U) == 0U && dev.grid_y >= 8U) {
        p.grid_r = 8U;
    } else {
        p.grid_r = std::min<std::uint32_t>(dev.grid_y, m_tiles);
    }

    std::vector<std::uint32_t> blk_candidates;
    if (cfg.blk_k > 0) {
        if (p.kt % cfg.blk_k != 0) {
            throw std::invalid_argument("qsa_proj: blk_k must divide kt (64)");
        }
        blk_candidates.push_back(cfg.blk_k);
    } else {
        blk_candidates = {kQsaProjPrefillDefaultBlkK, 8U, 4U, 2U, 1U};
    }

    const std::vector<std::uint32_t> rh_candidates =
        (!p.has_q8 && m_tiles > p.grid_r) ? std::vector<std::uint32_t>{2U, 1U} : std::vector<std::uint32_t>{1U};

    const std::uint64_t x_tile = dense_stream_tile_bytes(x_dtype);
    const std::uint64_t w_per_tile = (p.has_bf16 ? 2048ULL : 0ULL) + (p.has_bfp8 ? 1088ULL : 0ULL) +
                                     (p.has_bfp4 ? 576ULL : 0ULL) + (p.has_q8 ? 4096ULL : 0ULL);

    bool found = false;
    for (const std::uint32_t rh : rh_candidates) {
        for (const std::uint32_t bk : blk_candidates) {
            const std::uint64_t cb_in0 = std::uint64_t{rh} * p.kt * x_tile;
            const std::uint64_t cb_w = 2ULL * p.max_cw * bk * w_per_tile;
            const std::uint64_t cb_out = 2ULL * rh * p.max_cw * (4096ULL + 2048ULL);
            const std::uint64_t total = cb_in0 + cb_w + cb_out;
            if (total <= dev.l1_available_bytes) {
                p.max_rh = rh;
                p.blk_k = bk;
                p.cb_bytes = total;
                found = true;
                break;
            }
        }
        if (found) {
            break;
        }
    }
    if (!found) {
        throw std::invalid_argument("qsa_proj: prefill circular buffers exceed available L1");
    }

    const std::uint32_t pass_m = p.grid_r * p.max_rh;
    p.num_m_passes = (m_tiles + pass_m - 1U) / pass_m;

    std::uint32_t rot = 0;
    for (std::uint32_t b = 0; b < kQsaProjNumBlocks; ++b) {
        const std::uint32_t nt = p.blocks[b].nt;
        const std::uint32_t base = nt / p.grid_c;
        const std::uint32_t rem = nt % p.grid_c;
        p.col_n_start[b].resize(p.grid_c);
        p.col_n_end[b].resize(p.grid_c);
        std::uint32_t cursor = 0;
        for (std::uint32_t c = 0; c < p.grid_c; ++c) {
            const std::uint32_t extra = (((c + p.grid_c - rot) % p.grid_c) < rem) ? 1U : 0U;
            const std::uint32_t cnt = base + extra;
            p.col_n_start[b][c] = cursor;
            p.col_n_end[b][c] = cursor + cnt;
            cursor += cnt;
        }
        rot = (rot + rem) % p.grid_c;
    }

    return p;
}

}  // namespace detail

}  // namespace ttiom::ops
