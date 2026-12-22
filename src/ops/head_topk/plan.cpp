// SPDX-License-Identifier: Apache-2.0
// argmax_f32_greater follows tt-metal's argmax_float32_greater
// (ttnn/cpp/ttnn/operations/reduction/argmax/device/kernels/argmax_common.hpp:120-128, Apache-2.0).

#include "ops/head_topk/plan.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "ops/dense_stream/plan.hpp"

namespace ttiom::ops::detail {

namespace {

constexpr std::uint32_t kTile = 32;
constexpr std::uint32_t kCoresPerBank = 2;
constexpr std::uint32_t kHeadRows = 32;
constexpr std::uint32_t kAlign64 = 64;

constexpr std::uint32_t align_up(std::uint32_t n, std::uint32_t a) noexcept { return (n + a - 1U) & ~(a - 1U); }

std::uint32_t largest_divisor_le(std::uint32_t n, std::uint32_t cap) noexcept {
    for (std::uint32_t d = std::max<std::uint32_t>(1U, std::min(n, cap)); d > 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

// Matches ds::plan's default in0_block_w selection (src/dense/dram_sharded.cpp:173-184).
std::uint32_t default_ds_in0_block_w(std::uint32_t kt, std::uint32_t chunk_tiles, std::uint32_t grid_cores) noexcept {
    std::uint32_t in0_cores = 0;
    for (const std::uint32_t c : {8U, 16U, 10U, 4U, 5U, 2U, 20U, 40U}) {
        if (c <= grid_cores && kt % c == 0 && chunk_tiles % c == 0) {
            in0_cores = c;
            break;
        }
    }
    if (in0_cores == 0) {
        return largest_divisor_le(kt, 2U);
    }
    const std::uint32_t shard_w = kt / in0_cores;
    return largest_divisor_le(shard_w, std::max<std::uint32_t>(1U, shard_w / 4U));
}

constexpr bool is_nan_f32(std::uint32_t u) noexcept {
    return (u & 0x7F80'0000u) == 0x7F80'0000u && (u & 0x007F'FFFFu) != 0;
}

}  // namespace

HeadTopkPlan plan_head_topk(const HeadTopkPlanSpec& spec, const DenseStreamDeviceInfo& dev) {
    if (spec.k_dim == 0 || spec.k_dim % kTile != 0) {
        throw std::invalid_argument("head_topk: K must be a positive multiple of 32");
    }
    if (spec.num_chunks == 0 || spec.num_chunks > kMaxHeadTopkChunks) {
        throw std::invalid_argument("head_topk: chunk count must be in [1, 16]");
    }
    if (spec.chunk_tiles == 0 || spec.shard_n_tiles == 0) {
        throw std::invalid_argument("head_topk: chunk_tiles and shard_n_tiles must be > 0");
    }
    if (spec.m_live == 0 || spec.m_live > kHeadRows) {
        throw std::invalid_argument("head_topk: m_live must be in [1, 32]");
    }
    if (dev.banks == 0 || dev.grid_x == 0 || dev.grid_y == 0) {
        throw std::invalid_argument("head_topk: invalid device geometry");
    }

    const std::uint64_t total_cols = std::uint64_t{spec.num_chunks} * spec.chunk_tiles * kTile;
    if (spec.vocab == 0 || spec.vocab > total_cols) {
        throw std::invalid_argument("head_topk: vocab must be in [1, chunks * chunk_cols]");
    }
    if (spec.topk == 0 || spec.topk > kMaxHeadTopkK || spec.topk > spec.vocab) {
        throw std::invalid_argument("head_topk: k must be in [1, min(64, vocab)]");
    }

    const std::uint32_t kt = spec.k_dim / kTile;
    if (spec.in0_block_w > 0 && (spec.in0_block_w > kt || kt % spec.in0_block_w != 0)) {
        throw std::invalid_argument("head_topk: in0_block_w must divide K's tiles");
    }

    if (spec.w_dtype != ttnn::DataType::BFLOAT16 && spec.w_dtype != ttnn::DataType::BFLOAT8_B &&
        spec.w_dtype != ttnn::DataType::BFLOAT4_B) {
        throw std::invalid_argument("head_topk: chunk dtype must be bf16, bfp8_b, or bfp4_b");
    }

    WeightFormat wfmt = WeightFormat::Bf16;
    if (spec.weight_format.has_value()) {
        wfmt = *spec.weight_format;
        if (wfmt == WeightFormat::Q8Code) {
            if (spec.w_dtype != ttnn::DataType::BFLOAT8_B) {
                throw std::invalid_argument("head_topk: WeightFormat::Q8Code requires BFLOAT8_B chunk storage");
            }
            if (spec.layout != HeadTopkWeightLayout::BankLocalNMajor ||
                spec.fidelity != tt::tt_metal::MathFidelity::HiFi4) {
                throw std::invalid_argument("head_topk: Q8Code requires BankLocalNMajor and HiFi4");
            }
            if (spec.scale_count != spec.num_chunks) {
                throw std::invalid_argument("head_topk: WeightFormat::Q8Code requires one scale tensor per chunk");
            }
        } else {
            const WeightFormat expected = weight_format_from_dtype(spec.w_dtype);
            if (wfmt != expected) {
                throw std::invalid_argument("head_topk: weight_format does not match chunk dtype");
            }
        }
    } else {
        wfmt = weight_format_from_dtype(spec.w_dtype);
    }

    if (wfmt != WeightFormat::Q8Code && spec.scale_count != 0) {
        throw std::invalid_argument("head_topk: scales require explicit Q8Code");
    }

    if (spec.layout == HeadTopkWeightLayout::DsKMajor) {
        if (spec.chunk_tiles != dev.banks * spec.shard_n_tiles) {
            throw std::invalid_argument("head_topk: DsKMajor chunk_tiles must equal banks * shard_n_tiles");
        }
    } else {
        const std::uint32_t expected_shard = (spec.chunk_tiles + dev.banks - 1U) / dev.banks;
        if (spec.shard_n_tiles != expected_shard) {
            throw std::invalid_argument(
                "head_topk: BankLocalNMajor shard_n_tiles must equal ceil(chunk_tiles / banks)");
        }
    }

    HeadTopkPlan plan;
    plan.k_dim = spec.k_dim;
    plan.kt = kt;
    plan.banks = dev.banks;
    plan.num_chunks = spec.num_chunks;
    plan.chunk_tiles = spec.chunk_tiles;
    plan.shard_n_tiles = spec.shard_n_tiles;
    plan.vocab = spec.vocab;
    plan.vocab_tiles = (spec.vocab + kTile - 1U) / kTile;
    plan.topk = spec.topk;
    plan.m_live = spec.m_live;
    plan.layout = spec.layout;
    plan.weight_format = wfmt;
    plan.w_dtype = spec.w_dtype;
    plan.fidelity = spec.fidelity;
    plan.has_logits = spec.has_logits;

    const std::uint32_t grid_cores = dev.grid_x * dev.grid_y;
    plan.in0_block_w = (spec.in0_block_w > 0) ? spec.in0_block_w
                                              : (spec.layout == HeadTopkWeightLayout::DsKMajor
                                                     ? default_ds_in0_block_w(kt, spec.chunk_tiles, grid_cores)
                                                     : kt);

    plan.cores = select_cores(dev, DenseStreamPlacement::Direct16c, kCoresPerBank);
    const std::uint32_t total_cores = static_cast<std::uint32_t>(plan.cores.size());
    plan.helper_cores.reserve(total_cores);
    {
        std::set<std::pair<std::size_t, std::size_t>> used;
        for (const auto& c : plan.cores) {
            used.emplace(c.x, c.y);
        }
        for (const auto& w : plan.cores) {
            bool found = false;
            // Prefer nearest unused core on the same row (minimum 1-hop NOC_1 latency).
            for (std::uint32_t dx = 1; dx < dev.grid_x && !found; ++dx) {
                if (w.x + dx < dev.grid_x && used.emplace(w.x + dx, w.y).second) {
                    plan.helper_cores.push_back(tt::tt_metal::CoreCoord{w.x + dx, w.y});
                    found = true;
                } else if (w.x >= dx && used.emplace(w.x - dx, w.y).second) {
                    plan.helper_cores.push_back(tt::tt_metal::CoreCoord{w.x - dx, w.y});
                    found = true;
                }
            }
            for (std::uint32_t y = 0; y < dev.grid_y && !found; ++y) {
                for (std::uint32_t x = 0; x < dev.grid_x && !found; ++x) {
                    if (used.emplace(x, y).second) {
                        plan.helper_cores.push_back(tt::tt_metal::CoreCoord{x, y});
                        found = true;
                    }
                }
            }
            if (!found) {
                throw std::invalid_argument("head_topk: compute grid too small for workers and scan helpers");
            }
        }
    }
    plan.core_bank.resize(total_cores);
    plan.core_k_start.resize(total_cores, 0U);
    plan.core_chunks.resize(total_cores);

    const std::uint32_t nblk = kt / plan.in0_block_w;
    for (std::uint32_t cid = 0; cid < total_cores; ++cid) {
        const std::uint32_t bank = cid / kCoresPerBank;
        const std::uint32_t cn = cid % kCoresPerBank;
        plan.core_bank[cid] = bank;

        if (plan.layout == HeadTopkWeightLayout::DsKMajor) {
            // Matches bmm_dram_sharded_multicore.cpp:167 (ROT = 1): rot = grp * nblk / NGRP.
            const std::uint32_t rot = (cid * nblk) / total_cores;
            plan.core_k_start[cid] = (rot * plan.in0_block_w) % kt;
        }

        for (std::uint32_t ch = 0; ch < plan.num_chunks; ++ch) {
            std::uint32_t local_start = 0;
            std::uint32_t col_count = 0;
            std::uint32_t global_base = 0;

            if (plan.layout == HeadTopkWeightLayout::DsKMajor) {
                const std::uint32_t c0 = (plan.shard_n_tiles * cn) / kCoresPerBank;
                const std::uint32_t c1 = (plan.shard_n_tiles * (cn + 1U)) / kCoresPerBank;
                local_start = c0;
                col_count = c1 - c0;
                global_base = ch * plan.chunk_tiles + bank * plan.shard_n_tiles + c0;
            } else {
                const auto [valid_n, bank_out_base] = bank_n_range(plan.chunk_tiles, dev.banks, bank);
                const std::uint32_t q = valid_n / kCoresPerBank;
                const std::uint32_t r = valid_n % kCoresPerBank;
                const std::uint32_t ns = cn * q + std::min(cn, r);
                const std::uint32_t ne = ns + q + (cn < r ? 1U : 0U);
                local_start = ns;
                col_count = ne - ns;
                global_base = ch * plan.chunk_tiles + bank_out_base + ns;
            }

            if (!plan.has_logits) {
                if (global_base >= plan.vocab_tiles) {
                    col_count = 0;
                } else {
                    col_count = std::min(col_count, plan.vocab_tiles - global_base);
                }
            }

            if (col_count > 0) {
                plan.core_chunks[cid].push_back(HeadTopkCoreChunk{
                    .chunk_idx = ch,
                    .bank_id = bank,
                    .local_col_start = local_start,
                    .col_count = col_count,
                    .global_tile_base = global_base,
                });
            }
        }
    }

    // L1 circular buffer sizing.
    plan.ds_pass_w = 8;
    plan.ring_depth = 3;
    plan.ds_blk_k = largest_divisor_le(kt, 4U);
    plan.nm_blk_k = largest_divisor_le(kt, 32U);

    plan.local_rec_bytes = (4U + 2U * plan.topk) * 4U;
    plan.local_rec_stride = align_up(plan.local_rec_bytes, kAlign64);
    plan.out_rec_bytes = (2U + 2U * plan.topk) * 4U;
    plan.out_rec_stride = align_up(plan.out_rec_bytes, kAlign64);
    plan.cb_local_bytes =
        align_up(kHeadRows * plan.local_rec_stride + kHeadRows * plan.topk * 4U + kHeadRows * 4U, kAlign64);
    const std::uint32_t rows_per_owner = (kHeadRows + total_cores - 1U) / total_cores;
    plan.cb_merge_bytes = rows_per_owner * total_cores * plan.local_rec_stride + rows_per_owner * plan.out_rec_stride;

    const std::uint64_t cb_in0 = std::uint64_t{kt} * dense_stream_tile_bytes(ttnn::DataType::BFLOAT16);
    const std::uint64_t cb_rows = 256ULL;
    const std::uint64_t w_tile_bytes =
        dense_stream_weight_tile_bytes(wfmt) + (wfmt == WeightFormat::Q8Code ? 4096U : 0U);

    auto compute_total_cb = [&](std::uint32_t depth, std::uint32_t ds_bk, std::uint32_t nm_bk) {
        const std::uint64_t w_tiles = (plan.layout == HeadTopkWeightLayout::DsKMajor)
                                          ? std::uint64_t{ds_bk} * plan.ds_pass_w
                                          : std::uint64_t{nm_bk};
        const std::uint64_t cb_w = std::uint64_t{depth} * w_tiles * w_tile_bytes;
        const std::uint64_t cb_out =
            (plan.layout == HeadTopkWeightLayout::DsKMajor ? 2ULL * plan.ds_pass_w : 4ULL) * 4096ULL;
        return cb_in0 + cb_w + cb_out + cb_rows + plan.cb_local_bytes + plan.cb_merge_bytes;
    };

    plan.total_cb_bytes = compute_total_cb(plan.ring_depth, plan.ds_blk_k, plan.nm_blk_k);
    if (plan.total_cb_bytes > dev.l1_available_bytes) {
        plan.ring_depth = 2;
        plan.ds_blk_k = largest_divisor_le(kt, 2U);
        plan.nm_blk_k = largest_divisor_le(kt, 16U);
        plan.total_cb_bytes = compute_total_cb(plan.ring_depth, plan.ds_blk_k, plan.nm_blk_k);
    }
    while (wfmt == WeightFormat::Q8Code && plan.total_cb_bytes > dev.l1_available_bytes && plan.nm_blk_k > 1) {
        plan.nm_blk_k = largest_divisor_le(kt, plan.nm_blk_k - 1);
        plan.total_cb_bytes = compute_total_cb(plan.ring_depth, plan.ds_blk_k, plan.nm_blk_k);
    }
    if (plan.total_cb_bytes > dev.l1_available_bytes) {
        throw std::invalid_argument("head_topk: circular buffers exceed available L1");
    }

    return plan;
}

bool argmax_f32_greater(std::uint32_t a, std::uint32_t b) noexcept {
    const bool a_nan = is_nan_f32(a);
    const bool b_nan = is_nan_f32(b);
    if (a_nan || b_nan) {
        return a_nan && !b_nan;
    }
    if ((a & 0x7FFF'FFFFu) == 0 && (b & 0x7FFF'FFFFu) == 0) {
        return false;
    }
    return ordered_f32_key(a) > ordered_f32_key(b);
}

HeadTopkLocalRecord scan_head_topk_local(
    std::span<const std::uint32_t> fp32_bits, std::span<const std::uint32_t> col_ids, std::uint32_t k) {
    HeadTopkLocalRecord rec;
    if (fp32_bits.size() != col_ids.size() || k == 0) {
        return rec;
    }

    rec.cands.reserve(k);
    std::vector<std::uint32_t> keys;
    keys.reserve(k);
    std::uint32_t fast_thresh_off = 0;

    for (std::size_t i = 0; i < fp32_bits.size(); ++i) {
        const std::uint32_t u = fp32_bits[i];
        const std::uint32_t raw_key = ordered_f32_key(u);
        if ((raw_key - 0x0080'0000u) < fast_thresh_off) {
            continue;
        }

        const std::uint32_t col = col_ids[i];
        if (rec.top1_id == kHeadTopkInvalidId || argmax_f32_greater(u, rec.top1_bits)) {
            rec.top1_bits = u;
            rec.top1_id = col;
        }

        if (is_nonfinite_f32(u)) {
            ++rec.nonfinite_count;
            continue;
        }

        const std::uint32_t ckey = canonical_f32_key(u);
        const std::uint32_t cnt = static_cast<std::uint32_t>(rec.cands.size());
        if (cnt == k) {
            const std::uint32_t last_key = keys[k - 1];
            if (ckey < last_key || (ckey == last_key && col >= rec.cands[k - 1].id)) {
                continue;
            }
        }

        std::uint32_t pos = cnt < k ? cnt : k - 1;
        if (cnt < k) {
            rec.cands.push_back({u, col});
            keys.push_back(ckey);
        }
        while (pos > 0) {
            const std::uint32_t pk = keys[pos - 1];
            if (pk > ckey || (pk == ckey && rec.cands[pos - 1].id < col)) {
                break;
            }
            keys[pos] = pk;
            rec.cands[pos] = rec.cands[pos - 1];
            --pos;
        }
        keys[pos] = ckey;
        rec.cands[pos] = {u, col};

        if (rec.cands.size() == k) {
            fast_thresh_off = (keys[k - 1] - 0x0080'0000u) + 1U;
        }
    }

    return rec;
}

HeadTopkMergedRecord merge_head_topk_records(std::span<const HeadTopkLocalRecord> locals, std::uint32_t k) {
    HeadTopkMergedRecord out;
    std::uint32_t best_bits = 0;
    std::uint32_t best_id = kHeadTopkInvalidId;

    for (const auto& loc : locals) {
        out.nonfinite_count += loc.nonfinite_count;
        if (loc.top1_id == kHeadTopkInvalidId) {
            continue;
        }
        if (best_id == kHeadTopkInvalidId) {
            best_bits = loc.top1_bits;
            best_id = loc.top1_id;
        } else if (argmax_f32_greater(loc.top1_bits, best_bits)) {
            best_bits = loc.top1_bits;
            best_id = loc.top1_id;
        } else if (!argmax_f32_greater(best_bits, loc.top1_bits) && loc.top1_id < best_id) {
            best_bits = loc.top1_bits;
            best_id = loc.top1_id;
        }
    }
    out.top1_id = best_id;

    std::vector<std::uint32_t> ptrs(locals.size(), 0U);
    out.cands.reserve(k);
    for (std::uint32_t out_i = 0; out_i < k; ++out_i) {
        std::size_t best_src = locals.size();
        std::uint32_t best_ckey = 0;
        std::uint32_t best_cid = kHeadTopkInvalidId;
        for (std::size_t s = 0; s < locals.size(); ++s) {
            if (ptrs[s] >= locals[s].cands.size()) {
                continue;
            }
            const auto& cand = locals[s].cands[ptrs[s]];
            const std::uint32_t ckey = canonical_f32_key(cand.bits);
            if (best_src == locals.size() || ckey > best_ckey || (ckey == best_ckey && cand.id < best_cid)) {
                best_src = s;
                best_ckey = ckey;
                best_cid = cand.id;
            }
        }
        if (best_src == locals.size()) {
            break;
        }
        out.cands.push_back(locals[best_src].cands[ptrs[best_src]]);
        ++ptrs[best_src];
    }

    return out;
}

}  // namespace ttiom::ops::detail
