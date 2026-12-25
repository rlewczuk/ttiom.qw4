// SPDX-License-Identifier: Apache-2.0

#include "ops/gdn_proj/plan.hpp"

#include <algorithm>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "ops/dense_stream/plan.hpp"

namespace ttiom::ops::detail {

namespace {

constexpr std::uint32_t kTile = 32;
constexpr auto kMaxCtrlCols = GdnProjPlan::ctrl_output_tiles;
constexpr std::uint32_t kCoresPerBank = 2;

std::uint32_t largest_divisor_le(std::uint32_t n, std::uint32_t cap) {
    for (std::uint32_t d = std::max<std::uint32_t>(1U, std::min(n, cap)); d > 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

// Matches ds::plan's default in0_block_w selection (src/dense/dram_sharded.cpp:173-184).
std::uint32_t default_ds_in0_block_w(std::uint32_t kt, std::uint32_t w_n_tiles, std::uint32_t grid_cores) {
    std::uint32_t in0_cores = 0;
    for (const std::uint32_t c : {8U, 16U, 10U, 4U, 5U, 2U, 20U, 40U}) {
        if (c <= grid_cores && kt % c == 0 && w_n_tiles % c == 0) {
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

std::string block_msg(std::size_t idx, const std::string& reason) {
    return "gdn_proj: block " + std::to_string(idx) + ": " + reason;
}

std::vector<tt::tt_metal::CoreCoord> pick_ctrl_cores(
    const DenseStreamDeviceInfo& dev,
    const std::vector<tt::tt_metal::CoreCoord>& stream_cores,
    std::uint32_t num_ctrl) {
    std::set<std::pair<std::size_t, std::size_t>> used;
    std::vector<std::uint32_t> row_used(dev.grid_y, 0);
    for (const auto& c : stream_cores) {
        used.emplace(c.x, c.y);
        if (c.y < dev.grid_y) {
            row_used[c.y]++;
        }
    }

    std::vector<tt::tt_metal::CoreCoord> ctrl;
    ctrl.reserve(num_ctrl);

    // Prefer unused rows first (keeps control traffic off stream rows), then West/East edges.
    for (std::uint32_t pass = 0; pass < 2 && ctrl.size() < num_ctrl; ++pass) {
        for (std::uint32_t y = 0; y < dev.grid_y && ctrl.size() < num_ctrl; ++y) {
            if (pass == 0 && row_used[y] != 0) {
                continue;
            }
            for (std::uint32_t x = 0; x < dev.grid_x && ctrl.size() < num_ctrl; ++x) {
                if (used.emplace(x, y).second) {
                    ctrl.push_back(tt::tt_metal::CoreCoord{x, y});
                    row_used[y]++;
                }
            }
        }
    }

    if (ctrl.size() < num_ctrl) {
        throw std::invalid_argument("gdn_proj: compute grid too small for stream and control cores");
    }
    return ctrl;
}

}  // namespace

bool interleaved_spans_overlap(const InterleavedBufferSpan& a, const InterleavedBufferSpan& b) {
    if (a.buffer_type != b.buffer_type) {
        return false;
    }
    if (a.pages == 0 || b.pages == 0 || a.aligned_page_size == 0 || b.aligned_page_size == 0) {
        return false;
    }
    const std::uint64_t a_banks = std::max<std::uint64_t>(1U, a.num_banks);
    const std::uint64_t b_banks = std::max<std::uint64_t>(1U, b.num_banks);
    const std::uint64_t a_span = ((a.pages + a_banks - 1) / a_banks) * a.aligned_page_size;
    const std::uint64_t b_span = ((b.pages + b_banks - 1) / b_banks) * b.aligned_page_size;
    const std::uint64_t a_end = a.address + a_span;
    const std::uint64_t b_end = b.address + b_span;
    return a.address < b_end && b.address < a_end;
}

GdnProjPlan plan_gdn_proj(
    std::uint32_t k,
    std::span<const GdnProjBlockSpec> blocks,
    const DenseStreamDeviceInfo& dev,
    tt::tt_metal::MathFidelity fidelity,
    std::uint32_t m_live) {
    if (k == 0 || k % kTile != 0) {
        throw std::invalid_argument("gdn_proj: K must be a positive multiple of 32");
    }
    if (blocks.empty() || blocks.size() > kMaxGdnProjBlocks) {
        throw std::invalid_argument("gdn_proj: blocks count must be in [1, 8]");
    }
    if (m_live == 0 || m_live > kTile) {
        throw std::invalid_argument("gdn_proj: m_live must be in [1, 32]");
    }
    if (dev.banks == 0 || dev.grid_x == 0 || dev.grid_y == 0) {
        throw std::invalid_argument("gdn_proj: invalid device geometry");
    }

    const std::uint32_t kt = k / kTile;
    const std::uint32_t grid_cores = dev.grid_x * dev.grid_y;

    GdnProjPlan plan;
    plan.k = k;
    plan.kt = kt;
    plan.banks = dev.banks;
    plan.m_live = m_live;
    plan.fidelity = fidelity;
    plan.stream_fidelity = fidelity;
    plan.ctrl_fidelity = fidelity;
    plan.blocks.reserve(blocks.size());

    std::uint32_t num_ctrl = 0;
    std::uint32_t num_stream = 0;
    std::optional<tt::tt_metal::MathFidelity> stream_fid;
    std::optional<tt::tt_metal::MathFidelity> ctrl_fid;

    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto& b = blocks[i];
        if (b.w_k_tiles != kt) {
            throw std::invalid_argument(block_msg(i, "weight K does not match x K"));
        }
        if (b.cols == 0) {
            throw std::invalid_argument(block_msg(i, "cols must be > 0"));
        }
        if (b.w_n_tiles == 0 || b.first_col > b.w_n_tiles || b.cols > b.w_n_tiles - b.first_col) {
            throw std::invalid_argument(
                block_msg(i, "column range [first_col, first_col + cols) exceeds weight width"));
        }
        if (b.out_dtype != ttnn::DataType::BFLOAT16 && b.out_dtype != ttnn::DataType::FLOAT32) {
            throw std::invalid_argument(block_msg(i, "out dtype must be bf16 or fp32"));
        }
        if (b.out_buffer_type != tt::tt_metal::BufferType::DRAM && b.out_buffer_type != tt::tt_metal::BufferType::L1) {
            throw std::invalid_argument(block_msg(i, "out must be in DRAM or L1"));
        }
        if (b.in0_block_w > 0 && (b.in0_block_w > kt || kt % b.in0_block_w != 0)) {
            throw std::invalid_argument(block_msg(i, "in0_block_w must divide K's tiles"));
        }

        if (b.w_dtype != ttnn::DataType::BFLOAT16 && b.w_dtype != ttnn::DataType::BFLOAT8_B &&
            b.w_dtype != ttnn::DataType::BFLOAT4_B) {
            throw std::invalid_argument(block_msg(i, "weight dtype must be bf16, bfp8_b, or bfp4_b"));
        }

        WeightFormat wfmt = WeightFormat::Bf16;
        if (b.weight_format.has_value()) {
            wfmt = *b.weight_format;
            if (wfmt == WeightFormat::Q8Code) {
                if (b.w_dtype != ttnn::DataType::BFLOAT8_B) {
                    throw std::invalid_argument(block_msg(i, "WeightFormat::Q8Code requires BFLOAT8_B weight storage"));
                }
                if (!b.has_scales) {
                    throw std::invalid_argument(block_msg(i, "WeightFormat::Q8Code requires scales tensor"));
                }
            } else {
                const WeightFormat expected = weight_format_from_dtype(b.w_dtype);
                if (wfmt != expected) {
                    throw std::invalid_argument(block_msg(i, "weight_format does not match weight dtype"));
                }
            }
        } else {
            wfmt = weight_format_from_dtype(b.w_dtype);
        }

        const tt::tt_metal::MathFidelity eff_fid = b.fidelity.value_or(fidelity);
        if (wfmt == WeightFormat::Q8Code) {
            if (eff_fid != tt::tt_metal::MathFidelity::HiFi4 || b.w_layout != GdnProjWeightLayout::BankLocalNMajor) {
                throw std::invalid_argument(block_msg(i, "Q8Code requires HiFi4 and BankLocalNMajor"));
            }
            if ((b.w_n_tiles - 1) / dev.banks + 1 != b.shard_n_tiles ||
                b.scale_bytes != std::uint64_t{b.shard_n_tiles} * dev.banks * kt * 64) {
                throw std::invalid_argument(block_msg(i, "invalid Q8Code shard or scale size"));
            }
            plan.stream_has_q8 = true;
        } else if (b.has_scales || b.scale_bytes) {
            throw std::invalid_argument(block_msg(i, "scales require explicit Q8Code"));
        } else if (b.w_layout == GdnProjWeightLayout::DsKMajor) {
            if (b.shard_n_tiles == 0 || b.w_n_tiles != dev.banks * b.shard_n_tiles) {
                throw std::invalid_argument(block_msg(i, "DsKMajor weight width must equal banks * shard_n_tiles"));
            }
        } else if (b.w_layout == GdnProjWeightLayout::BankLocalNMajor) {
            if (b.shard_n_tiles == 0 || (b.w_n_tiles - 1) / dev.banks + 1 != b.shard_n_tiles) {
                throw std::invalid_argument(block_msg(i, "BankLocalNMajor logical width does not match nt_per_bank"));
            }
        }

        const GdnProjGroup grp = (b.w_layout == GdnProjWeightLayout::Interleaved && b.cols <= kMaxCtrlCols)
                                     ? GdnProjGroup::Control
                                     : GdnProjGroup::Stream;

        std::uint32_t eff_bw = b.in0_block_w;
        if (eff_bw == 0) {
            if (grp == GdnProjGroup::Control) {
                eff_bw = largest_divisor_le(kt, 2U);
            } else if (b.w_layout == GdnProjWeightLayout::DsKMajor) {
                eff_bw = default_ds_in0_block_w(kt, b.w_n_tiles, grid_cores);
            } else {
                eff_bw = kt;
            }
        }

        GdnProjPlannedBlock pb;
        pb.group = grp;
        pb.w_layout = b.w_layout;
        pb.weight_format = wfmt;
        pb.w_dtype = b.w_dtype;
        pb.out_dtype = b.out_dtype;
        pb.out_buffer_type = b.out_buffer_type;
        pb.w_n_tiles = b.w_n_tiles;
        pb.shard_n_tiles = b.shard_n_tiles;
        pb.first_col = b.first_col;
        pb.cols = b.cols;
        pb.in0_block_w = eff_bw;

        if (grp == GdnProjGroup::Control) {
            if (!ctrl_fid.has_value()) {
                ctrl_fid = eff_fid;
            } else if (*ctrl_fid != eff_fid) {
                throw std::invalid_argument(block_msg(i, "control blocks must share the same MathFidelity"));
            }
            pb.ctrl_core_idx = num_ctrl++;
            plan.ctrl_has_bf16_w |= (wfmt == WeightFormat::Bf16);
            plan.ctrl_has_bfp8_w |= (wfmt == WeightFormat::Bfp8B || wfmt == WeightFormat::Q8Code);
            plan.ctrl_has_bfp4_w |= (wfmt == WeightFormat::Bfp4B);
            plan.ctrl_has_bf16_out |= (b.out_dtype == ttnn::DataType::BFLOAT16);
            plan.ctrl_has_fp32_out |= (b.out_dtype == ttnn::DataType::FLOAT32);
        } else {
            if (!stream_fid.has_value()) {
                stream_fid = eff_fid;
            } else if (*stream_fid != eff_fid) {
                throw std::invalid_argument(block_msg(i, "stream blocks must share the same MathFidelity"));
            }
            ++num_stream;
            plan.stream_has_bf16_w |= (wfmt == WeightFormat::Bf16);
            plan.stream_has_bfp8_w |= (wfmt == WeightFormat::Bfp8B || wfmt == WeightFormat::Q8Code);
            plan.stream_has_bfp4_w |= (wfmt == WeightFormat::Bfp4B);
            plan.stream_has_bf16_out |= (b.out_dtype == ttnn::DataType::BFLOAT16);
            plan.stream_has_fp32_out |= (b.out_dtype == ttnn::DataType::FLOAT32);
        }

        plan.blocks.push_back(pb);
    }

    if (stream_fid.has_value()) {
        plan.stream_fidelity = *stream_fid;
    }
    if (ctrl_fid.has_value()) {
        plan.ctrl_fidelity = *ctrl_fid;
    }

    if (num_stream > 0) {
        plan.stream_cores = select_cores(dev, DenseStreamPlacement::Direct16c, kCoresPerBank);
    }
    if (num_ctrl > 0) {
        plan.ctrl_cores = pick_ctrl_cores(dev, plan.stream_cores, num_ctrl);
    }

    plan.all_cores.reserve(plan.ctrl_cores.size() + plan.stream_cores.size());
    plan.all_cores.insert(plan.all_cores.end(), plan.ctrl_cores.begin(), plan.ctrl_cores.end());
    plan.all_cores.insert(plan.all_cores.end(), plan.stream_cores.begin(), plan.stream_cores.end());

    plan.ctrl_blk_k = largest_divisor_le(kt, 4U);

    const std::uint64_t cb_in0 = std::uint64_t{kt} * dense_stream_tile_bytes(ttnn::DataType::BFLOAT16);

    if (num_ctrl > 0) {
        plan.ctrl_weight_tiles = 2 * plan.ctrl_blk_k * kMaxCtrlCols;
        std::uint64_t cb_w = 0;
        if (plan.ctrl_has_bf16_w) {
            cb_w += plan.ctrl_weight_tiles * 2048ULL;
        }
        if (plan.ctrl_has_bfp8_w) {
            cb_w += plan.ctrl_weight_tiles * 1088ULL;
        }
        if (plan.ctrl_has_bfp4_w) {
            cb_w += plan.ctrl_weight_tiles * 576ULL;
        }
        const std::uint64_t cb_out = (plan.ctrl_has_bf16_out ? kMaxCtrlCols * 2048ULL : 0ULL) +
                                     (plan.ctrl_has_fp32_out ? kMaxCtrlCols * 4096ULL : 0ULL);
        const std::uint64_t cb_part = kMaxCtrlCols * 4096ULL;
        plan.ctrl_cb_bytes = cb_in0 + cb_w + cb_part + cb_out;
        if (plan.ctrl_cb_bytes > dev.l1_available_bytes) {
            throw std::invalid_argument("gdn_proj: control circular buffers exceed available L1");
        }
    }

    plan.core_strips.resize(plan.all_cores.size());
    const std::uint32_t stream_offset = static_cast<std::uint32_t>(plan.ctrl_cores.size());
    const std::uint32_t total_stream = static_cast<std::uint32_t>(plan.stream_cores.size());

    for (std::uint32_t bi = 0; bi < plan.blocks.size(); ++bi) {
        auto& pb = plan.blocks[bi];
        if (pb.group == GdnProjGroup::Control) {
            // Three columns need slack after the dense payload to divide the ring exactly.
            pb.ctrl_chunk_tiles = plan.ctrl_blk_k * (pb.cols == 3 ? 4 : pb.cols);
            GdnProjCoreStrip strip;
            strip.block_idx = bi;
            strip.bank_id = 0;
            strip.col_start = pb.first_col;
            strip.col_count = pb.cols;
            strip.out_tile_base = 0;
            strip.k_start = 0;
            plan.core_strips[pb.ctrl_core_idx].push_back(strip);
            continue;
        }

        if (pb.w_layout == GdnProjWeightLayout::DsKMajor) {
            const std::uint32_t nbt = pb.shard_n_tiles;
            const std::uint32_t nblk = kt / pb.in0_block_w;
            for (std::uint32_t scid = 0; scid < total_stream; ++scid) {
                const std::uint32_t bank = scid / kCoresPerBank;
                const std::uint32_t cn = scid % kCoresPerBank;
                const std::uint32_t bank_global_lo = bank * nbt;
                const std::uint32_t bank_global_hi = bank_global_lo + nbt;
                const std::uint32_t req_lo = pb.first_col;
                const std::uint32_t req_hi = pb.first_col + pb.cols;
                const std::uint32_t inter_lo = std::max(bank_global_lo, req_lo);
                const std::uint32_t inter_hi = std::min(bank_global_hi, req_hi);
                if (inter_lo >= inter_hi) {
                    continue;
                }
                const std::uint32_t local_lo = inter_lo - bank_global_lo;
                const std::uint32_t local_cnt = inter_hi - inter_lo;
                const std::uint32_t c0 = local_lo + (local_cnt * cn) / kCoresPerBank;
                const std::uint32_t c1 = local_lo + (local_cnt * (cn + 1)) / kCoresPerBank;
                if (c0 >= c1) {
                    continue;
                }
                // Matches bmm_dram_sharded_multicore.cpp:167 (ROT = 1): rot = grp * nblk / NGRP.
                const std::uint32_t rot = (scid * nblk) / total_stream;
                const std::uint32_t k_start = (rot * pb.in0_block_w) % kt;

                GdnProjCoreStrip strip;
                strip.block_idx = bi;
                strip.bank_id = bank;
                strip.col_start = c0;
                strip.col_count = c1 - c0;
                strip.out_tile_base = (bank_global_lo + c0) - pb.first_col;
                strip.k_start = k_start;
                plan.core_strips[stream_offset + scid].push_back(strip);
            }
        } else if (pb.w_layout == GdnProjWeightLayout::BankLocalNMajor) {
            for (std::uint32_t scid = 0; scid < total_stream; ++scid) {
                const std::uint32_t bank = scid / kCoresPerBank;
                const std::uint32_t cn = scid % kCoresPerBank;
                const auto [count, bank_out_base] = bank_n_range(pb.w_n_tiles, dev.banks, bank);
                const auto lo = std::max(bank_out_base, pb.first_col);
                const auto hi = std::min(bank_out_base + count, pb.first_col + pb.cols);
                if (lo >= hi) {
                    continue;
                }
                const auto valid_n = hi - lo;
                const std::uint32_t q = valid_n / kCoresPerBank;
                const std::uint32_t r = valid_n % kCoresPerBank;
                const std::uint32_t ns = cn * q + std::min(cn, r);
                const std::uint32_t ne = ns + q + (cn < r ? 1U : 0U);
                if (ns >= ne) {
                    continue;
                }
                GdnProjCoreStrip strip;
                strip.block_idx = bi;
                strip.bank_id = bank;
                strip.col_start = lo - bank_out_base + ns;
                strip.col_count = ne - ns;
                strip.out_tile_base = lo - pb.first_col + ns;
                strip.k_start = 0;
                plan.core_strips[stream_offset + scid].push_back(strip);
            }
        } else {
            // Wide Interleaved block distributed across stream_cores.
            const std::uint32_t q = pb.cols / total_stream;
            const std::uint32_t r = pb.cols % total_stream;
            for (std::uint32_t scid = 0; scid < total_stream; ++scid) {
                const std::uint32_t local_start = scid * q + std::min(scid, r);
                const std::uint32_t local_end = local_start + q + (scid < r ? 1U : 0U);
                if (local_start >= local_end) {
                    continue;
                }
                GdnProjCoreStrip strip;
                strip.block_idx = bi;
                strip.bank_id = 0;
                strip.col_start = pb.first_col + local_start;
                strip.col_count = local_end - local_start;
                strip.out_tile_base = local_start;
                strip.k_start = 0;
                plan.core_strips[stream_offset + scid].push_back(strip);
            }
        }
    }

    if (num_stream > 0) {
        // Every strip advances shared CBs in full transactions, even after a slice.
        // N-major strips always produce singles and fix the common K chunk too.
        bool n_major = false;
        for (const auto& strips : plan.core_strips) {
            for (const auto& strip : strips) {
                const auto& block = plan.blocks[strip.block_idx];
                if (block.group == GdnProjGroup::Stream) {
                    n_major |= block.w_layout == GdnProjWeightLayout::BankLocalNMajor;
                    plan.ds_pass_w = std::gcd(plan.ds_pass_w, strip.col_count);
                }
            }
        }
        if (n_major) {
            plan.ds_pass_w = 1;
        }
        plan.stream_output_tiles = 2 * plan.ds_pass_w;
        const auto output_bytes =
            plan.stream_output_tiles * (2048ULL * plan.stream_has_bf16_out + 4096ULL * plan.stream_has_fp32_out);
        const auto weight_bytes_per_tile = 2048ULL * plan.stream_has_bf16_w + 1088ULL * plan.stream_has_bfp8_w +
                                           576ULL * plan.stream_has_bfp4_w + 4096ULL * plan.stream_has_q8;

        auto size_stream = [&](unsigned depth, unsigned nm_cap, unsigned ds_cap) {
            plan.ring_depth = depth;
            plan.nm_blk_k = largest_divisor_le(kt, nm_cap);
            plan.ds_blk_k = n_major ? plan.nm_blk_k : largest_divisor_le(kt, ds_cap);
            plan.stream_weight_tiles = depth * plan.ds_blk_k * plan.ds_pass_w;
            const auto scratch = plan.stream_has_q8 ? plan.nm_blk_k * 64ULL : 0ULL;
            plan.stream_cb_bytes = cb_in0 + output_bytes + plan.stream_weight_tiles * weight_bytes_per_tile + scratch;
        };
        size_stream(3, 32, 4);
        if (plan.stream_cb_bytes > dev.l1_available_bytes) {
            size_stream(2, 8, 2);
        }
        if (plan.stream_cb_bytes > dev.l1_available_bytes) {
            throw std::invalid_argument("gdn_proj: stream circular buffers exceed available L1");
        }
    }

    return plan;
}

}  // namespace ttiom::ops::detail
