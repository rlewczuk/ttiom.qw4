// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "dense/dram_sharded.hpp"

namespace ttiom::models::qwen4 {

// lm_head [2,048, 248,320] at 2 readers and an fp32 out is cut into 7 chunks of 1,120 tiles (70 tiles/worker, matching
// bf16's proven L1 footprint under qwen4.gr.fused=true). At 5 chunks (97 tiles/worker), ds::Linear::run_sharded in the
// R = 2048 chunk Program::head_only() allocates static dataflow buffers up to 744,832 B (bfp8_b) / 695,680 B (bfp4_b),
// clashing with FusedGrScratch's persistent L1 buffers at 684,032 B.
constexpr std::uint32_t head_chunks(ttnn::DataType /*head*/) { return 7; }

// Qwen's DRAM-sharded weights (src/dense/dram_sharded.hpp), by name without "layers.L.", for an lm_head of dtype
// `head` (the Pack's). Readers per bank from opbench's qwen_* families at the Pack's dtypes (docs/PERF.md § Qwen
// dense): 1 for the GR reads' down projections (2 is slower), else 2. `pads`: the head's logits, GR's [down ‖ inject]
// (N 12 → 16 tiles: its slices read the first 384 columns) and the indexer's qk (20 → 32 tiles: a page view or a
// slice of its first 640); every other stage writes into a buffer of the model's N. A weight left out stays
// interleaved (qwen4's WeightMatmul).
constexpr auto dram_sharded_table(ttnn::DataType head, bool gr_fused = false, bool qsa_fused = false) {
    using dense::ds::Entry;
    constexpr ttnn::DataType kFp32 = ttnn::DataType::FLOAT32;
    constexpr ttnn::DataType kBf16 = ttnn::DataType::BFLOAT16;
    const std::uint32_t gr_readers = gr_fused ? 0U : 1U;
    const std::uint32_t qsa_readers = qsa_fused ? 0U : 2U;
    return std::array{
        Entry{.name = "lm_head.weight", .readers = 2, .chunks = head_chunks(head), .out = kFp32, .pads = true},
        Entry{
            .name = "attn_hyper_connection.down_inject.weight",
            .readers = gr_readers,
            .chunks = 1,
            .out = kFp32,
            .pads = true},
        Entry{
            .name = "mlp_hyper_connection.down_inject.weight",
            .readers = gr_readers,
            .chunks = 1,
            .out = kFp32,
            .pads = true},
        Entry{
            .name = "hyper_connection_mixer.input_mix_weight_down.weight",
            .readers = gr_readers,
            .chunks = 1,
            .out = kFp32,
            .pads = false},
        Entry{
            .name = "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            .readers = gr_readers,
            .chunks = 1,
            .out = kFp32,
            .pads = false},
        Entry{.name = "linear_attn.out_proj.weight", .readers = 2, .chunks = 1, .out = kFp32, .pads = false},
        Entry{.name = "linear_attn.in_proj_qkv.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "linear_attn.in_proj_z.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "self_attn.o_proj.weight", .readers = 2, .chunks = 1, .out = kFp32, .pads = false},
        Entry{.name = "self_attn.k_proj.weight", .readers = qsa_readers, .chunks = 1, .out = kFp32, .pads = false},
        Entry{.name = "self_attn.v_proj.weight", .readers = qsa_readers, .chunks = 1, .out = kBf16, .pads = false},
        Entry{
            .name = "self_attn.indexer.index_qk_proj.weight",
            .readers = qsa_readers,
            .chunks = 1,
            .out = kFp32,
            .pads = true},
        Entry{.name = "mlp.shared_expert.gate_proj.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "mlp.shared_expert.up_proj.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
        Entry{.name = "mlp.shared_expert.down_proj.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
    };
}

// Effective DRAM-sharded table for Recipe::load: omits linear_attn.in_proj_qkv.weight when gdn_proj is off so qkv
// stays interleaved (readers == 0 would mean BatchedLinear, not interleaved), and omits mlp.shared_expert.* when
// shared_bank_order is on so they pack as BankOrder.
inline std::vector<dense::ds::Entry> dram_sharded_table_for(
    ttnn::DataType head, bool gr_fused, bool gdn_proj, bool qsa_fused = false, bool shared_bank_order = false) {
    const auto full = dram_sharded_table(head, gr_fused, qsa_fused);
    std::vector<dense::ds::Entry> out(full.begin(), full.end());
    if (!gdn_proj) {
        std::erase_if(out, [](const dense::ds::Entry& e) { return e.name == "linear_attn.in_proj_qkv.weight"; });
    }
    if (shared_bank_order) {
        std::erase_if(out, [](const dense::ds::Entry& e) {
            return e.name == "mlp.shared_expert.gate_proj.weight" || e.name == "mlp.shared_expert.up_proj.weight" ||
                   e.name == "mlp.shared_expert.down_proj.weight";
        });
    }
    return out;
}

}  // namespace ttiom::models::qwen4
