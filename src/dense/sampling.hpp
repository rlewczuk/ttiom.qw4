// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/perf/breakdown.hpp"

// Host sampling (HEAD spec § Sampling; DENSE spec § Sampling): ttnn::sampling takes top_k <= 32 and bf16 values only,
// so every non-greedy draw happens here, in double over the full vocabulary, repeatable from (seed, index), index = the
// Request's generated-token index of the sampled token (0 first; docs/adr/014-qw4-mtp.md decision 2).
namespace ttiom::dense {

// splitmix64(seed ^ splitmix64(index)), splitmix64(x) the first output of the standard generator seeded with x.
std::uint64_t sample_key(std::uint64_t seed, std::int64_t index);

// std::invalid_argument for temperature < 0, top_k < 0 or top_p outside (0, 1] (NaN included).
void check_sampling(const Sampling&);

// presence != 0 || frequency != 0.
bool has_penalty(const Penalties&);

// std::invalid_argument for a penalty outside [-2, 2] (NaN included), or a count list over n ids not ascending by id,
// with an id outside [0, n) or a count < 1.
void check_penalties(const Penalties&, std::size_t n);

// One id from `logits`: temperature 0 the argmax; otherwise l = logit / T, the top_k ids by (l desc, id asc), their
// softmax (max subtracted, summed in id order), the shortest (p desc, id asc) prefix reaching top_p, and the first id
// in that order whose cumulative p exceeds u · Σp, u = (splitmix64(sample_key(seed, index)) >> 11) · 2^-53.
// Ties go to the lower id. check_sampling's errors; std::runtime_error for a non-finite logit or no logits.
// `allowed` (empty: every id) masks the draw: ⌈logits.size() / 64⌉ words, id i allowed iff bit i % 64 of word i / 64
// is set; masked ids count as l = −∞ before temperature, top_k and top_p, bits past the logits are ignored, and the
// draw's u is unchanged, so an all-ones mask gives the unmasked id. std::invalid_argument for another word count or
// no allowed id; the non-finite check covers every logit.
// `penalties` (has_penalty) lower each listed id j's logit to logit_j − (frequency · c_j + presence) in fp32 before
// everything above (a masked id stays masked); the non-finite check is on the raw logits. check_penalties' errors.
std::int32_t sample_logits(
    std::span<const float> logits,
    const Sampling&,
    std::int64_t index,
    std::span<const std::uint64_t> allowed = {},
    const Penalties& penalties = {});

inline constexpr std::size_t kHeadTopk = 64;
inline constexpr std::size_t kHeadRecordWords = 2 + (2 * kHeadTopk);  // 130 u32s = 520 B per row
inline constexpr std::size_t kHeadRecordBytes = kHeadRecordWords * sizeof(std::uint32_t);

// One candidate from head_topk's record (raw fp32 logit and token id).
struct HeadCandidate {
    float value = 0.0f;
    std::int32_t id = 0;
};

// Decoded view of one row's head_topk record (k = min(kHeadTopk, vocab) candidates, sorted by raw value desc, id asc).
struct HeadRecord {
    std::uint32_t top1_id = 0;
    std::uint32_t non_finite = 0;
    std::size_t k = 0;
    std::array<HeadCandidate, kHeadTopk> candidates{};
};

// Decodes one row's raw head_topk record words ([2 + 2*k] u32) into a HeadRecord.
HeadRecord decode_head_record(std::span<const std::uint32_t> words, std::size_t vocab);

// Unpacks row `row` (0..31) from a [1, 1, 32, hidden] BF16 TILED_NFACES buffer into float32 `out` (size `hidden`).
void unpack_bf16_tile_row(std::span<const std::uint16_t> tile_data, int row, std::size_t hidden, std::span<float> out);

// PERF § 6C exact FP32 CPU rescoring of a HeadRecord's candidates against row-major host BF16 lm_head [vocab, hidden]:
// recomputes each candidate's dot product with `x_row` in fp32, re-sorts (value desc, id asc), and updates top1_id.
void rescore_head_record_fp32(
    HeadRecord& rec, std::span<const float> x_row, std::span<const std::uint16_t> host_w_bf16, std::size_t hidden);

// Result of bounded sampling over one HeadRecord.
struct BoundedSampleResult {
    std::optional<std::int32_t> id;
    std::optional<perf::HeadFallback> fallback;
};

// Bounded sampling over a decoded HeadRecord: applies mask & penalties, runs the 3-rule bound check (HEAD spec §
// Sampling), and when accepted samples through the same core as sample_logits().
BoundedSampleResult try_sample_record(
    const HeadRecord& rec,
    std::size_t vocab,
    const Sampling& s,
    std::int64_t index,
    std::span<const std::uint64_t> allowed = {},
    const Penalties& penalties = {});

// True iff an entry is unconstrained greedy (temperature 0, no mask, no penalty).
bool is_unconstrained_greedy(const RowSample& e);

// True iff an entry is eligible for bounded sampling from its head_topk record at R 32
// (greedy with mask/penalties, or temperature > 0 with 1 <= top_k <= 64).
bool is_bounded_entry(const RowSample& e);

// What LayerStack::sample(span) reads back for a list of rows (docs/architecture.md § 3.4): at most one span of ids or
// records and one span of logits rows, each [min, max] of its entries' rows. Rows are the step's; the head's device
// row of logits_rm is row - device_offset (0 at R = 32; rows - 1 after a chunk, whose head row is device row 0).
struct SampleReads {
    enum class From : std::uint8_t { none, argmax_out, record_word0, records };
    From ids_from = From::none;
    int id_first = 0, id_count = 0;
    int record_first = 0, record_count = 0;
    int logit_first = 0, logit_count = 0;
    int device_offset = 0;

    std::size_t id_bytes() const {
        if (ids_from == From::argmax_out || ids_from == From::record_word0) {
            return static_cast<std::size_t>(id_count) * sizeof(std::uint32_t);
        }
        return 0;
    }
    std::size_t record_bytes() const { return static_cast<std::size_t>(record_count) * kHeadRecordBytes; }
    std::size_t logit_bytes(std::size_t vocab) const {
        return static_cast<std::size_t>(logit_count) * vocab * sizeof(float);
    }
};

// For a step of `rows` rows whose head row is h_row (`chunk`: a prefill chunk, more than 32 rows). Unconstrained greedy
// entries all on h_row read argmax_out; any other unconstrained greedy entry runs the rows argmax, and then every
// unconstrained greedy entry reads argmax_rows. Every other entry (drawn, masked or penalized) reads its logits row.
// std::invalid_argument, per entry in list order: a row outside [0, rows), a chunk's row other than rows - 1, then
// check_sampling's errors.
SampleReads plan_sample_reads(std::span<const RowSample>, int rows, int h_row, bool chunk);

// out[i] for entries[i]: an unconstrained greedy entry ids[row - id_first], any other sample_logits of logits row
// row - logit_first (logits: rows of `vocab`, vocab = logits.size() / the read count) at its index, with its mask
// and penalties.
// Row after row, in list order.
void sample_rows(
    std::span<const RowSample> entries,
    std::span<const std::uint32_t> ids,
    int id_first,
    std::span<const float> logits,
    int logit_first,
    std::span<std::int32_t> out,
    std::size_t vocab);

}  // namespace ttiom::dense
