// SPDX-License-Identifier: Apache-2.0

#include "ops/gr_chunk_read/plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ops/dense_stream/plan.hpp"

namespace ttiom::ops::detail {

namespace {

WeightFormat resolve_weight_format(
    const std::optional<WeightFormat>& cfg_fmt, ttnn::DataType dtype, const char* which) {
    if (cfg_fmt.has_value()) {
        const WeightFormat fmt = *cfg_fmt;
        if (fmt == WeightFormat::Q8Code) {
            if (dtype != ttnn::DataType::BFLOAT8_B) {
                throw std::invalid_argument(
                    std::string("gr_chunk_read: ") + which + " WeightFormat::Q8Code requires BFLOAT8_B storage tiles");
            }
            return fmt;
        }
        if (weight_format_from_dtype(dtype) != fmt) {
            throw std::invalid_argument(
                std::string("gr_chunk_read: ") + which + " weight_format does not match tensor dtype");
        }
        return fmt;
    }
    return weight_format_from_dtype(dtype);
}

}  // namespace

GrChunkReadPlan plan_gr_chunk_read(
    std::uint32_t rows,
    std::uint32_t n_down,
    const DenseStreamDeviceInfo& dev,
    const GrChunkReadConfig& cfg,
    ttnn::DataType norm_weight_dtype,
    ttnn::DataType w_down_dtype,
    ttnn::DataType w_up_dtype,
    std::optional<ttnn::Shape> down_scales_shape,
    std::optional<ttnn::Shape> up_scales_shape) {
    if (rows <= kGrChunkReadTile || rows % kGrChunkReadTile != 0U) {
        throw std::invalid_argument("gr_chunk_read: R (rows) must be > 32 and a multiple of 32");
    }
    if (!std::isfinite(cfg.eps) || cfg.eps < 0.0f) {
        throw std::invalid_argument("gr_chunk_read: cfg.eps must be finite and >= 0");
    }
    if (!cfg.emit_bf16 && !cfg.emit_fp32) {
        throw std::invalid_argument("gr_chunk_read: at least one of emit_bf16 or emit_fp32 must be true");
    }
    const std::uint32_t expected_n_down = cfg.emit_inject ? kGrChunkReadInjectN : kGrChunkReadLowrank;
    if (n_down != expected_n_down) {
        throw std::invalid_argument(
            "gr_chunk_read: w_down N must be 288 when emit_inject=true or 256 when emit_inject=false");
    }
    if (dev.banks != kGrChunkReadBanks) {
        throw std::invalid_argument("gr_chunk_read: requires an 8-bank DRAM device");
    }
    if (dev.grid_x * dev.grid_y < kGrChunkReadGroupCores) {
        throw std::invalid_argument("gr_chunk_read: device compute grid must have at least 16 cores");
    }
    if (norm_weight_dtype != ttnn::DataType::BFLOAT16 && norm_weight_dtype != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument("gr_chunk_read: norm_weight dtype must be BFLOAT16 or FLOAT32");
    }

    const WeightFormat down_fmt = resolve_weight_format(cfg.down_weight_format, w_down_dtype, "w_down");
    const WeightFormat up_fmt = resolve_weight_format(cfg.up_weight_format, w_up_dtype, "w_up");
    const bool down_q8 = (down_fmt == WeightFormat::Q8Code);
    const bool up_q8 = (up_fmt == WeightFormat::Q8Code);
    const std::uint32_t nt_down = n_down / kGrChunkReadTile;

    if (down_q8) {
        if (cfg.fidelity != tt::tt_metal::MathFidelity::HiFi4) {
            throw std::invalid_argument("gr_chunk_read: Q8Code w_down requires HiFi4 fidelity");
        }
        if (!down_scales_shape.has_value() || *down_scales_shape != ttnn::Shape({1, 1, nt_down, kGrChunkReadWide})) {
            throw std::invalid_argument(
                "gr_chunk_read: Q8Code w_down requires down_scales of shape [1, 1, N/32, 8192]");
        }
    } else if (down_scales_shape.has_value()) {
        throw std::invalid_argument("gr_chunk_read: down_scales must be omitted unless down_weight_format is Q8Code");
    }

    if (up_q8) {
        if (cfg.fidelity != tt::tt_metal::MathFidelity::HiFi4) {
            throw std::invalid_argument("gr_chunk_read: Q8Code w_up requires HiFi4 fidelity");
        }
        if (!up_scales_shape.has_value() ||
            *up_scales_shape != ttnn::Shape({1, 1, kGrChunkReadKtPerBank, kGrChunkReadBanks * kGrChunkReadLowrank})) {
            throw std::invalid_argument("gr_chunk_read: Q8Code w_up requires up_scales of shape [1, 1, 32, 2048]");
        }
    } else if (up_scales_shape.has_value()) {
        throw std::invalid_argument("gr_chunk_read: up_scales must be omitted unless up_weight_format is Q8Code");
    }

    GrChunkReadPlan p;
    p.rows = rows;
    p.m_tiles = rows / kGrChunkReadTile;
    p.n_down = n_down;
    p.nt_down = nt_down;
    p.eps = cfg.eps;
    p.zero_centred = cfg.zero_centred;
    p.emit_inject = cfg.emit_inject;
    p.emit_bf16 = cfg.emit_bf16;
    p.emit_fp32 = cfg.emit_fp32;
    p.norm_weight_bf16 = (norm_weight_dtype == ttnn::DataType::BFLOAT16);
    p.down_weight_format = down_fmt;
    p.up_weight_format = up_fmt;
    p.fidelity = cfg.fidelity;

    // Exact per-core L1 circular buffer budget (accounting for core-local non-overlapping CB aliases:
    // cb_norm_w_raw -> cb_xn/cb_xn_mix, cb_down_part & cb_norm_s -> cb_up_part, cb_norm_part -> cb_down_out).
    constexpr std::uint64_t kFp32Tile = 4096ULL;
    constexpr std::uint64_t kBf16Tile = 2048ULL;
    const std::uint64_t w_down_tile = dense_stream_weight_tile_bytes(down_fmt);
    const std::uint64_t w_up_tile = dense_stream_weight_tile_bytes(up_fmt);

    const std::uint64_t cb_streams_buf = std::uint64_t{kGrChunkReadTilesPerCore} * kFp32Tile;  // 16 tiles / buf
    const std::uint64_t cb_norm_w = std::uint64_t{kGrChunkReadTilesPerCore} * kFp32Tile;       // 16 tiles pinned
    const std::uint64_t cb_norm_recv = 4ULL * kFp32Tile;                                       // 4 tiles
    const std::uint64_t cb_norm_scale = kFp32Tile;                                             // 1 tile
    const std::uint64_t cb_xn =
        std::uint64_t{kGrChunkReadTilesPerCore} * kFp32Tile;  // 16 tiles (aliased CB_XN / CB_XN_MIX / CB_NORM_W_RAW)
    const std::uint64_t cb_w_down = std::uint64_t{nt_down} * kGrChunkReadTilesPerCore * w_down_tile;
    const std::uint64_t cb_down_recv = std::uint64_t{kGrChunkReadGroupCores} * kFp32Tile;  // 16 tiles
    const std::uint64_t cb_down_out = kFp32Tile;                                           // 1 tile (+ CB_NORM_PART)
    const std::uint64_t cb_act = std::uint64_t{kGrChunkReadLowrankTiles} * kFp32Tile;      // 8 tiles
    const std::uint64_t cb_w_up = std::uint64_t{kGrChunkReadTilesPerCore} * kGrChunkReadLowrankTiles * w_up_tile;
    const std::uint64_t cb_up_part =
        8ULL * kFp32Tile;  // 8 tiles (2 x 4-tile ring; aliased CB_DOWN_PART / CB_UP_PART / CB_NORM_S)
    const std::uint64_t cb_up_recv = std::uint64_t{kGrChunkReadStreams} * kGrChunkReadOutTilesPerCore * kFp32Tile;
    const std::uint64_t cb_out_fp32 = p.emit_fp32 ? (2ULL * kGrChunkReadOutTilesPerCore * kFp32Tile) : 0ULL;
    const std::uint64_t cb_out_bf16 = p.emit_bf16 ? (2ULL * kGrChunkReadOutTilesPerCore * kBf16Tile) : 0ULL;
    const std::uint64_t cb_q8_scale =
        (down_q8 || up_q8) ? (std::uint64_t{kGrChunkReadQ8ScaleRingTiles} * kFp32Tile) : 0ULL;
    const std::uint64_t cb_q8_down_raw = down_q8 ? (std::uint64_t{nt_down} * kGrChunkReadTilesPerCore * 64ULL) : 0ULL;
    const std::uint64_t cb_q8_up_raw =
        up_q8 ? (std::uint64_t{kGrChunkReadTilesPerCore} * kGrChunkReadLowrankTiles * 64ULL) : 0ULL;

    const std::uint64_t fixed_cb_bytes = cb_norm_w + cb_norm_recv + cb_norm_scale + cb_xn + cb_w_down + cb_down_recv +
                                         cb_down_out + cb_act + cb_w_up + cb_up_part + cb_up_recv + cb_out_fp32 +
                                         cb_out_bf16 + cb_q8_scale + cb_q8_down_raw + cb_q8_up_raw;

    if (fixed_cb_bytes + 2ULL * cb_streams_buf <= dev.l1_available_bytes) {
        p.streams_bufs = 2U;
    } else if (fixed_cb_bytes + cb_streams_buf <= dev.l1_available_bytes) {
        p.streams_bufs = 1U;
    } else {
        const std::uint64_t min_bytes = fixed_cb_bytes + cb_streams_buf;
        throw std::invalid_argument(
            "gr_chunk_read: circular buffers (" + std::to_string(min_bytes) + " B minimum) exceed available L1 (" +
            std::to_string(dev.l1_available_bytes) + " B)");
    }
    p.cb_bytes = fixed_cb_bytes + std::uint64_t{p.streams_bufs} * cb_streams_buf;

    // Partition available compute grid cores into num_groups compact rectangular 16-core groups
    // to minimize inter-core NoC hop distance within every group.
    const std::uint32_t total_grid = dev.grid_x * dev.grid_y;
    p.num_groups = std::min<std::uint32_t>(
        {p.m_tiles, std::max<std::uint32_t>(1U, total_grid / kGrChunkReadGroupCores), kGrChunkReadMaxGroups});

    p.groups.reserve(p.num_groups);
    std::vector<bool> used(total_grid, false);
    auto add_rect = [&](std::uint32_t x0, std::uint32_t y0, std::uint32_t w, std::uint32_t h) {
        if (p.groups.size() >= p.num_groups) {
            return;
        }
        std::vector<tt::tt_metal::CoreCoord> grp;
        grp.reserve(kGrChunkReadGroupCores);
        for (std::uint32_t y = y0; y < y0 + h; ++y) {
            for (std::uint32_t x = x0; x < x0 + w; ++x) {
                used[y * dev.grid_x + x] = true;
                grp.push_back(tt::tt_metal::CoreCoord{x, y});
            }
        }
        p.groups.push_back(std::move(grp));
    };

    for (std::uint32_t y = 0; y + 4U <= dev.grid_y && p.groups.size() < p.num_groups; y += 4U) {
        for (std::uint32_t x = 0; x + 4U <= dev.grid_x && p.groups.size() < p.num_groups; x += 4U) {
            add_rect(x, y, 4U, 4U);
        }
    }
    if (p.groups.size() < p.num_groups && dev.grid_x >= 10U && dev.grid_y >= 8U) {
        add_rect(8U, 0U, 2U, 8U);
    }
    if (p.groups.size() < p.num_groups && dev.grid_x >= 8U && dev.grid_y >= 10U) {
        add_rect(0U, 8U, 8U, 2U);
    }
    if (p.groups.size() < p.num_groups) {
        std::vector<tt::tt_metal::CoreCoord> rem;
        for (std::uint32_t y = 0; y < dev.grid_y; ++y) {
            for (std::uint32_t x = 0; x < dev.grid_x; ++x) {
                if (!used[y * dev.grid_x + x]) {
                    rem.push_back(tt::tt_metal::CoreCoord{x, y});
                }
            }
        }
        for (std::size_t off = 0; p.groups.size() < p.num_groups && off + kGrChunkReadGroupCores <= rem.size();
             off += kGrChunkReadGroupCores) {
            p.groups.emplace_back(
                rem.begin() + static_cast<std::ptrdiff_t>(off),
                rem.begin() + static_cast<std::ptrdiff_t>(off + kGrChunkReadGroupCores));
        }
    }

    p.core_bank.resize(kGrChunkReadGroupCores);
    p.core_stream.resize(kGrChunkReadGroupCores);
    p.core_k_start.resize(kGrChunkReadGroupCores);
    p.core_bank_k_start.resize(kGrChunkReadGroupCores);
    p.core_u_start.resize(kGrChunkReadGroupCores);
    p.core_out_u_start.resize(kGrChunkReadGroupCores);
    p.core_reduce_n.assign(kGrChunkReadGroupCores, -1);

    for (std::uint32_t cid = 0; cid < kGrChunkReadGroupCores; ++cid) {
        const std::uint32_t b = cid / kGrChunkReadCoresPerBank;
        const std::uint32_t idx = cid % kGrChunkReadCoresPerBank;
        p.core_bank[cid] = b;
        p.core_stream[cid] = cid / 4U;
        p.core_k_start[cid] = cid * kGrChunkReadTilesPerCore;
        p.core_bank_k_start[cid] = idx * kGrChunkReadTilesPerCore;
        p.core_u_start[cid] = (cid % 4U) * kGrChunkReadTilesPerCore;
        p.core_out_u_start[cid] = cid * kGrChunkReadOutTilesPerCore;
        if (cid < nt_down) {
            p.core_reduce_n[cid] = static_cast<std::int32_t>(cid);
        }
    }

    p.group_m_start.resize(p.num_groups);
    p.group_m_count.resize(p.num_groups);
    const std::uint32_t base_m = p.m_tiles / p.num_groups;
    const std::uint32_t rem_m = p.m_tiles % p.num_groups;
    for (std::uint32_t g = 0; g < p.num_groups; ++g) {
        p.group_m_count[g] = base_m + (g < rem_m ? 1U : 0U);
        p.group_m_start[g] = g * base_m + std::min(g, rem_m);
    }

    return p;
}

}  // namespace ttiom::ops::detail
