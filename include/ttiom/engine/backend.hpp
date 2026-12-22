// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/engine/kv_policy.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace ttiom {
struct HostCacheLoadReport;  // ttiom/hostcache/host_cache.hpp
}
namespace ttiom::reader {
class Reader;
}

// The seam between the request loop and the model (002-ENGINE/ENGINE spec § Seam). REQUESTS drives a Backend,
// DEVICE implements it on the accelerator, FakeBackend (fake_backend.hpp) without one.
namespace ttiom::engine {

class Config;
class Codec;

struct PromptCacheDir {          // a usable prompt_cache.ssd.dirs entry (SSD-READS)
    std::filesystem::path path;  // canonical
    std::uint64_t max_bytes = 0;
};

struct ModelInfo {
    std::int32_t vocab = 0;
    std::vector<std::int32_t> end_ids{};  // the end tokens, the primary first; non-empty (Model::end_ids)
    std::int64_t max_context = 0;         // per session
    double kv_mib = 0;
    std::uint32_t cache_slots = 0;
    std::int32_t sessions = 1;         // Requests run at once: the `sessions` key
    std::int64_t chunk_tokens = 2048;  // the chunk shape R: prefill.chunk_tokens
    // prefill.sweep_tokens resolved, a multiple of chunk_tokens: a call above chunk_tokens is a Prefill Sweep
    // (docs/architecture.md § 3.2). 0 or chunk_tokens: no sweep. Read through sweep_rows.
    std::int64_t sweep_tokens = 0;
    // The Prompt Cache (006-CACHE): what the KV depends on, one line per input (part of the namespace); the host Tier's
    // capacity, 0 when the Prompt Cache is off, and where it came from: "set", "slack" or "host_cache"
    // (docs/architecture.md § 10.8).
    std::string kv_identity{};
    std::uint64_t prompt_cache_host_bytes = 0;
    std::string prompt_cache_host_source{};
    // The KV sets, sessions plus the device Tier's (prompt_cache.device.sessions while the Prompt Cache is on); 0 means
    // `sessions`. Read through kv_sets.
    std::int32_t kv_sets = 0;
    std::uint64_t prompt_cache_device_bytes = 0;  // the KV of the sets beyond sessions; 0 without them
    // The SSD Tier's usable dirs, in the reader's cache_dirs order; empty: no SSD Tier.
    std::vector<PromptCacheDir> prompt_cache_ssd_dirs{};
    std::string model{};  // the Model's served name, ready.model; empty: not written (test backends)
    // restore()'s tail: the Engram hash history (ModelConstants::restore_ids); 0 for a backend without KV I/O.
    std::int32_t restore_ids = 0;
    std::int32_t draft_length = 0;  // the run's Draft Length k; 0: speculation off
};

// A one-session prefill call's limit: max(chunk_tokens, sweep_tokens).
inline std::int64_t sweep_rows(const ModelInfo& i) { return std::max(i.chunk_tokens, i.sweep_tokens); }

inline std::int32_t kv_sets(const ModelInfo& i) { return i.kv_sets == 0 ? i.sessions : i.kv_sets; }

struct Sampling {
    float temperature = 1.0f, top_p = 1.0f;
    std::int32_t top_k = 0;
    std::uint64_t seed = 0;
};

struct DriveCounters {  // one reader drive's completed bytes per reader::ByteClass, in reader drive order
    std::string disk;
    std::uint64_t demand = 0, promotion = 0, prefetch = 0, fill = 0, cache = 0;
    double rate_bps = 0;  // its rate now (the calibrated seed, then measured); not a total
};

struct Counters {  // totals since construction
    std::uint64_t routed_picks, hot_picks, promotions, promotion_failures, evictions;
    std::uint64_t host_picks = 0, offline_picks = 0;  // Cold picks found in the Host Cache, or read for their step
    // The reader's completed bytes per reader::ByteClass, every request's together.
    std::uint64_t ssd_demand_bytes = 0, ssd_promotion_bytes = 0, ssd_prefetch_bytes = 0, ssd_fill_bytes = 0;
    std::uint64_t ssd_cache_bytes = 0;       // the Prompt Cache's SSD Tier reads (SSD-READS)
    std::uint64_t promotions_from_host = 0;  // done Promotions uploaded from a Host copy, not read
    // The done Promotions' bytes (from a Host copy too) and their upload time: the upload rate is bytes ÷ ms.
    std::uint64_t promotion_bytes = 0;
    double promotion_upload_ms = 0;
    // The skip rule's router picks not computed, and its stand-ins (MoeCounters); 0 on the fake backend.
    std::uint64_t skipped_picks = 0, substituted_picks = 0;
    std::vector<DriveCounters> drives{};  // per drive, summing to the ssd_* bytes; none without a reader
};

// Called at every chunk boundary of the v1 prefill; false cancels.
using Progress = std::function<bool()>;

// A window part's rows (docs/architecture.md § 8.1.3): a decode row, a Score Window, a short prompt's tail, or a
// Verify Window (ids = last sampled id, then 1..draft_length Drafts, 2..32 rows; logits empty; leaves the Session
// uncommitted: position() unchanged, and only verify() then commit() may follow on it, std::logic_error otherwise).
enum class PartKind : std::uint8_t { decode, score, prompt, verify };

// Read-only probe sink for score requests (015-QW4-PERF/LONG-GATE/PROBE): receives per-position QSA picks/scores
// and router logits during probed Score Windows, and per-layer GDN state at request end.
enum class ProbeScoreFormat : std::uint8_t { bf16, fp32 };

class ProbeSink {
public:
    virtual ~ProbeSink() = default;
    virtual void on_qsa_picks(int layer, std::int64_t pos, std::span<const std::uint32_t> picks) = 0;
    // One score row: raw little-endian bf16 bits (ProbeScoreFormat::bf16) or little-endian float32 values (fp32).
    virtual void on_qsa_scores(
        int layer, std::int64_t pos, std::span<const std::byte> scores, ProbeScoreFormat format) = 0;
    virtual void on_router_logits(int layer, std::int64_t pos, std::span<const float> logits) = 0;
    virtual void on_gdn(int layer, std::span<const float> recurrent, std::span<const float> conv) = 0;
};

// One session's rows of a 32-row step: ids consecutive at that session's position. `logits` is ids × vocab fp32
// for a score part, else empty (the part's last row is kept for sample).
struct Part {
    std::int32_t session;
    PartKind kind;
    std::span<const std::int32_t> ids;
    std::span<float> logits;
    std::span<const std::int64_t> probe_positions = {};
    ProbeSink* probe_sink = nullptr;
    // hint: part's sampling may need full logits (masked, or temperature > 0 and top_k == 0 or > 64)
    bool head_logits = false;
};

// One id to sample from `session`'s last fed row; `step` is its completion index (0 first). `allowed` empty:
// unconstrained; else ⌈vocab / 64⌉ words, id i allowed iff bit i % 64 of word i / 64 is set (grammar::Matcher::mask's
// layout), valid during the sample call only.
struct TokenCount {
    std::int32_t id, count;  // count >= 1
};
// A row has a penalty iff presence != 0 || frequency != 0 (docs/ENGINE-JSONL.md § generate's penalties).
struct Penalties {
    float presence = 0, frequency = 0;
    std::span<const TokenCount> counts = {};  // the Request's generated ids so far: ascending by id, each id once
};

struct SampleRow {
    std::int32_t session;
    Sampling sampling;
    std::uint64_t step;
    std::span<const std::uint64_t> allowed = {};
    Penalties penalties = {};  // valid during the sample call only
};

// One verify part of the last step (014-QW4-MTP/ENGINE-SPEC § Interfaces).
struct VerifyRow {
    std::int32_t session;
    Sampling sampling;
    std::uint64_t step;                           // row i draws with key step + i (its generated-token index)
    std::span<const std::int32_t> drafts;         // the part's ids[1..]
    std::span<const std::uint64_t> allowed = {};  // empty, or (drafts.size()+1) · ⌈vocab/64⌉ words, row i at i · words
    std::span<const Penalties> penalties = {};    // empty, or drafts.size()+1: row i counts the ids up to Draft i
};

// Drafts accepted j; the Backbone's sample at row j. A window's tokens are drafts[0..accepted) then next; its Accepted
// Length is accepted + 1.
struct Verdict {
    std::int32_t accepted;
    std::int32_t next;
};

// One Session's Drafter request after a step (count 0 catches up the Drafter's KV without chaining Drafts).
struct DraftWant {
    std::int32_t session, next, count;  // next: sampled, not yet fed; count 0..draft_length
};

struct Picks {  // one session's, since its reset
    std::uint64_t routed_picks, hot_picks;
    std::uint64_t host_picks = 0, offline_picks = 0;
    std::uint64_t skipped_picks = 0, substituted_picks = 0;
    double stall_ms = 0;  // its share of its steps' stall (MoeCounters::stall_ms); 0 without a breakdown
};

struct Notices {  // the engine implements it; thread-safe; backends call it from any thread
    virtual ~Notices() = default;
    virtual void warning(std::string_view code, std::string_view message) = 0;
    virtual void cache_loaded(double ms, std::uint32_t experts, std::uint32_t failed) = 0;
    virtual void host_cache_loaded(const HostCacheLoadReport&) = 0;  // the Host Cache fill's end, once
    virtual void diag(const nlohmann::json& fields) = 0;           // a `diag` event with these fields, at any log.level
    virtual void memory_ledger(const nlohmann::json& fields) = 0;  // the `memory_ledger` event (DeviceBackend's step)
    // The Step Thread only, inside a timed Backend call: the call is making progress (a Host Cache fill join landed).
    // The engine restarts the step watchdog's clock and may write `busy` (docs/ENGINE-JSONL.md § Lifecycle).
    virtual void step_progress() {}
};

class DeviceError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Called from the Step Thread only. Any method may throw (DeviceError or other). A session is a KV set
// 0 .. kv_sets(info()) − 1 with its own KV, position and sample count; a precondition broken (a session out of
// range, no ids, position + ids > max_context, the part limits) is std::invalid_argument before any step.
class Backend {
public:
    virtual ~Backend() = default;
    virtual ModelInfo info() const = 0;
    virtual const Codec& codec() const = 0;
    // Once; Notices::cache_loaded exactly once, before returning if `wait`.
    virtual void load_initial_experts(bool wait) = 0;
    // That session's KV, position, samples and per-session state to 0; no other session changes.
    virtual void reset(std::int32_t session) = 0;
    virtual std::int64_t position(std::int32_t session) const = 0;  // the session's next position
    // One prefill chunk (1 .. sweep_tokens ids) of one session at its position: one step, no tick.
    virtual void prefill(std::int32_t session, std::span<const std::int32_t> ids) = 0;
    // The session's prompt of `prompt_tokens` ended, done or cancelled: one prompt tick. FakeBackend makes none on a
    // cancel; DeviceBackend ends the prompt either way, so the cancelled rows never count towards the next
    // request's tick (DEVICE plan decision 2).
    virtual void end_prompt(std::int32_t session, bool completed, std::int64_t prompt_tokens) = 0;
    // One 32-row step: parts of distinct sessions, Σ ids <= 32; decode and score parts 1-16 ids, prompt parts
    // 1-32. One tick at its end iff it has a decode or score part (docs/architecture.md § 8.1.4).
    virtual void window(std::span<const Part> parts) = 0;
    // Reads all GDN layers' Recurrent State and conv state for `session` into `sink` (Step Thread, between steps).
    // Default is a no-op (e.g. FakeBackend).
    virtual void read_gdn_state(std::int32_t /*session*/, ProbeSink& /*sink*/) {}
    // One id per row into out (out.size() == rows.size()), rows of distinct sessions, each from its session's last
    // fed row. Temperature 0: argmax, ties to the lower id. A row's `allowed` masks its draw as dense::sample_logits
    // does (masked ids count as −∞ before temperature, top_k and top_p); its `penalties` lower its listed ids' logits
    // first, as dense::sample_logits does.
    virtual void sample(std::span<const SampleRow> rows, std::span<std::int32_t> out) = 0;
    // Speculative decoding seam (014-QW4-MTP/ENGINE-SPEC § Interfaces): defaults report no Drafter (draft_length 0)
    // and throw std::logic_error.
    virtual bool has_drafter() const { return false; }
    // Distinct sessions; rows past the first rejected Draft are never read.
    virtual void verify(std::span<const VerifyRow> rows, std::span<Verdict> out);
    // 1 .. accepted+1: keeps rows 0..rows−1, position += rows.
    virtual void commit(std::int32_t session, std::int32_t rows);
    // Runs the Drafter over the Session's rows fed since its last draft, then `next`'s embedding, and chains `count`
    // Drafts (Σ count ids into `out`, in want order). count 0 only catches up.
    virtual void draft(std::span<const DraftWant> wants, std::span<std::int32_t> out);
    virtual Counters counters() const = 0;
    virtual Picks session_picks(std::int32_t session) const = 0;
    virtual bool save_profile() = 0;  // UsageProfile::save()'s result; also flushes the trace
    // Totals since construction (as counters()); the engine takes deltas around each phase. perf.breakdown false:
    // every ms 0, the counts still counted.
    virtual perf::Totals breakdown() const { return {}; }
    // The per-step segment records since the last call; perf.sync_segments only, else none.
    virtual std::vector<perf::SegmentTimes> take_segments() { return {}; }
    // The expert reader, which also reads the Prompt Cache's SSD files (any thread); nullptr without one (FakeBackend).
    virtual reader::Reader* reader() { return nullptr; }

    // KV I/O (006-CACHE/KV-IO spec § Interfaces, docs/architecture.md § 8.1.7): Step Thread, between steps, on a
    // Session not inside a call; a broken precondition is std::invalid_argument before any change. The defaults are
    // a backend without KV I/O: no policy, reach position(s), and the four copies throw std::logic_error. Sizes and
    // alignment are the policy's (P below), the Model's for this run, valid while the backend lives.
    virtual const KvPolicy* kv_policy() const { return nullptr; }
    virtual std::int64_t point_reach(std::int32_t s) const { return position(s); }  // the lowest R read_point takes
    // Rows [first, end) of s (first a multiple of P.row_align(), first < end <= position(s)), P.rows_bytes(first, end)
    // bytes.
    virtual void read_rows(std::int32_t s, std::int64_t first, std::int64_t end, std::span<std::byte> out);
    // Rows [first, end) into s (first aligned, end <= context_length), for a restore: until the next restore or reset
    // of s, only write_rows, restore and reset may follow on s (std::logic_error otherwise).
    virtual void write_rows(std::int32_t s, std::int64_t first, std::int64_t end, std::span<const std::byte> in);
    // The point at R (P.readable(R, position(s)), not below point_reach), P.point_bytes(R).
    virtual void read_point(std::int32_t s, std::int64_t R, std::span<std::byte> out);
    // Resumes s at R: `tail` the ids at max(0, R − restore_ids) .. R − 1 (ModelInfo::restore_ids), `point`
    // P.point_bytes(R) bytes or empty (in place: R readable from s). Rows [0, R) are s's own or written since its last
    // reset or restore. R = 0 is reset(s). A restore ends the last step for every Session: no sample may follow it
    // before the next step that feeds a row.
    virtual void restore(
        std::int32_t s, std::int64_t R, std::span<const std::int32_t> tail, std::span<const std::byte> point);

    // v1's calls, on session 0 (implementations re-expose them with `using Backend::…`).
    void reset() { reset(0); }
    // The prompt in chunks of chunk_tokens, Progress after each; false at once when it returns false, else true;
    // end_prompt either way. The whole prompt is checked before its first chunk.
    bool prefill(std::span<const std::int32_t> ids, const Progress&);
    // 1-16 ids: a score part when `logits` holds ids.size() × vocab fp32, else a decode part.
    void window(std::span<const std::int32_t> ids, std::span<float> logits);
    std::int32_t sample(const Sampling&, std::uint64_t step);
};

std::unique_ptr<Backend> make_fake_backend(const Config&, Notices&);
std::unique_ptr<Backend> make_device_backend(const Config&, Notices&);  // throws on a startup failure

}  // namespace ttiom::engine
