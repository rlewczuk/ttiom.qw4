// SPDX-License-Identifier: Apache-2.0

// Qwen's final mix and head in segment H (GR's spec § GR stages, final mix and head; docs/architecture.md § 11.1 rows
// 33, 34): the final mix is a GR read without inject on hyper_connection_mixer.* (no final norm follows, untied
// lm_head), the head lm_head [248,320 ← 2,048] in the Pack's DRAM-sharded chunks into fp32 logits at 32 rows, then
// the argmax of the step's head row. Both run at kTopLayer, so their points are top points.

#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>

#include "model/dense/stage.hpp"

namespace ttiom::models::qwen4 {

// Number of lm_head chunks the Drafter runs for qwen4.drafter.head_vocab = head_vocab (0: all total_chunks).
inline std::size_t drafter_head_chunks(int head_vocab, std::size_t total_chunks, std::size_t chunk_vocab) {
    if (head_vocab < 0) {
        throw std::invalid_argument("qwen4.drafter.head_vocab: must be >= 0");
    }
    if (head_vocab == 0) {
        return total_chunks;
    }
    if (chunk_vocab == 0) {
        throw std::invalid_argument("qwen4.drafter.head_vocab: chunk_vocab must be > 0");
    }
    const std::size_t n = static_cast<std::size_t>(head_vocab);
    return std::min(1 + (n - 1) / chunk_vocab, total_chunks);
}

// streams → attn_x32 (point final.x) and head_x (when given, else attn_x) over R rows, on `share`'s scratch.
std::unique_ptr<Stage> make_final_mix(StageEnv&, const Stage* share, ttnn::Tensor* head_x = nullptr);

// At R 32 final_mix writes into head-owned head_x_, and segment H runs one ops::head_topk (k = 64) over head_rows
// into records_ (H_ids, variant 0, no logits write; H_logits, variant 1, also writes persistent fp32 TILE logits). At
// a chunk (R > 32) the head row (GR's head_row table) moves into row 0 of a 32-row path first, then ds::Linear +
// read_tile_rows + ttnn::argmax. Point logits is recorded on the TILE logits (when written at R 32, or the head row
// at a chunk); argmax ([1] u32) is chunked only. The host part is dense::HeadReadback: at R 32 over records_ and
// logits_rm (filled outside H via an eager head_topk logits pass if H ran H_ids and sample() falls back, plus
// read_tile_rows); at a chunk over the head row H read. Without the top (RecipeOptions::top false) the head allocates
// nothing and every method throws std::logic_error naming lm_head.weight and the top.
std::unique_ptr<dense::HeadStage> make_head(StageEnv&);

}  // namespace ttiom::models::qwen4
