// SPDX-License-Identifier: Apache-2.0

// A generate request on the Step Thread (002-ENGINE/ENGINE/REQUESTS spec § Generation).

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine/draft_path.hpp"
#include "engine/prompt_check.hpp"
#include "engine/request.hpp"
#include "engine/scheduler.hpp"
#include "ttiom/protocol/stop.hpp"

namespace ttiom::engine::detail {

namespace {

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

class Generate final : public Runner {
public:
    explicit Generate(Running& r) : Runner(r) {}

    bool start() override {
        const Request& q = r_.request;
        limit_ = r_.context_limit();
        if (q.compiled) {  // checked, and compiled with grammar, on the reader at arrival
            prompt_ = q.compiled->ids;
            if (q.compiled->grammar) {
                matcher_.emplace(*q.compiled->grammar);
            }
            r_.timings.tokenize_ms = q.compiled->tokenize_ms;
            r_.timings.grammar_ms = q.compiled->grammar_ms;
        } else {
            PromptCheck check = check_prompt(q.prompt, r_.codec, r_.info, limit_);
            r_.timings.tokenize_ms = check.tokenize_ms;
            if (const auto& no = check.rejection) {
                if (has_stderr_error(no->code)) {
                    r_.reject(no->message);
                } else {
                    r_.prompt_tokens = no->prompt_tokens;
                    r_.final(protocol::FinishReason::error, std::nullopt, protocol::FinalError{no->code, no->message});
                }
                return false;
            }
            prompt_ = std::move(check.ids);
        }
        const auto n = static_cast<std::int64_t>(prompt_.size());
        r_.prompt_tokens = n;
        if (q.grammar && !q.compiled) {  // read before `ready`: compiled at admission, before any step (§ Grammars)
            GrammarCheck g = check_grammar(*q.grammar, r_.vocabulary);
            r_.timings.grammar_ms = g.ms;
            if (!g.grammar) {
                r_.refuse({.code = protocol::ErrorCode::unsupported_grammar, .message = std::move(g.refusal)});
                return false;
            }
            matcher_.emplace(*g.grammar);
        }
        if (matcher_) {
            bits_.assign(r_.vocabulary.words(), 0);
        }

        k_r_ = r_.info.draft_length;
        if (q.spec) {
            k_r_ = std::min(k_r_, *q.spec);
        }
        if (k_r_ > 0) {
            r_.spec_stats.draft_length = k_r_;
            r_.spec_stats.drafted_at.assign(static_cast<std::size_t>(k_r_), 0);
            r_.spec_stats.accepted_at.assign(static_cast<std::size_t>(k_r_), 0);
            if (matcher_) {
                draft_masks_ = std::make_unique<DraftMasks>(k_r_ + 1, r_.aux_cpus(), r_.vocabulary.words());
            }
        }

        sampling_ = q.sampling;
        if (r_.reproducible()) {
            sampling_ = {.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0};
            if (q.asks_sampling) {
                r_.warning("sampling_overridden", q.id + ": Reproducible Mode samples greedily with seed 0");
            }
        }
        penalties_ = {.presence = q.presence_penalty, .frequency = q.frequency_penalty};
        max_tokens_ = q.max_tokens.value_or(limit_ - n);
        decoder_ = r_.codec.decoder();
        stop_.emplace(q.stop);
        return true;
    }

    std::span<const std::int32_t> prompt_ids() const override { return prompt_; }

    // The prompt from R: rows [0, R) are restored, the rest goes through prompt_feed as from 0.
    void admitted(const CacheMatch* match) override {
        const std::int64_t R = match ? match->cached_tokens : 0;
        fed_ = static_cast<std::size_t>(R);
        start_ = fed_;
        targets_ = r_.cache_targets(prompt_, R);
        last_point_ = targets_.start;
        std::optional<protocol::ProgressCache> cache;
        if (match) {
            cache = protocol::ProgressCache{
                .matched_tokens = match->matched_tokens,
                .cached_tokens = R,
                .tier = match->tier,
                .restore_ms = r_.restore_ms};
        }
        progress(std::move(cache));  // fail() during the prefill reports the prompt length
    }

    bool needs_head_logits() const {
        constexpr std::int32_t kMaxBoundedTopK = 64;
        // Hint unbounded sampled rows and masked rows (HEAD spec § Sampling: unhinted constrained-speed had 21.2%
        // mask fallbacks on tool requests, dropping C/U ratio to 0.890 < 0.95).
        return static_cast<bool>(matcher_) ||
               (sampling_.temperature > 0.0f && (sampling_.top_k == 0 || sampling_.top_k > kMaxBoundedTopK));
    }

    std::optional<Feed> feed() override {
        const std::span<const std::int32_t> prompt(prompt_);
        switch (state_) {
            case State::prompt: {
                // The largest chunk it may take now, ending at a cut; the loop feeds the rows the chooser gives it.
                const auto at = static_cast<std::int64_t>(fed_), p = static_cast<std::int64_t>(prompt_.size());
                const PromptFeed f = cache_feed(targets_, at, p, r_.sweep_tokens(), r_.sessions());
                const bool final_part = !f.chunk && (fed_ + static_cast<std::size_t>(f.rows) == prompt_.size());
                return Feed{
                    .chunk = f.chunk,
                    .kind = PartKind::prompt,
                    .ids = prompt.subspan(fed_, static_cast<std::size_t>(f.rows)),
                    .logits = {},
                    .head_logits = final_part && needs_head_logits()};
            }
            case State::decode:
                return Feed{
                    .chunk = false,
                    .kind = PartKind::decode,
                    .ids = std::span(&previous_, 1),
                    .logits = {},
                    .head_logits = needs_head_logits()};
            case State::verify_ready:
                return Feed{
                    .chunk = false,
                    .kind = PartKind::verify,
                    .ids = window_ids_,
                    .logits = {},
                    .head_logits = needs_head_logits()};
            default: return std::nullopt;
        }
    }

    void fed(std::size_t rows) override {
        if (state_ == State::decode) {
            state_ = State::sample;
            due_ = false;
            return;
        }
        if (state_ == State::verify_ready) {
            state_ = State::verify_done;
            due_ = false;
            return;
        }
        call_first_ = static_cast<std::int64_t>(fed_);
        call_end_ = static_cast<std::int64_t>(fed_ + rows);
        due_ = true;
        fed_ += rows;
        if (fed_ == prompt_.size()) {
            state_ = State::prompt_due;
        }
        progress();
    }

    std::vector<PlannedPoint> due_points(std::int64_t lowest) override {
        if (!due_) {
            return {};
        }
        due_ = false;
        std::vector<PlannedPoint> points = call_points(
            targets_, call_first_, call_end_, static_cast<std::int64_t>(prompt_.size()), lowest, last_point_);
        if (!points.empty()) {
            last_point_ = points.back().position;
        }
        return points;
    }

    bool prompt_due() const override { return state_ == State::prompt_due; }
    bool prompt_open() const override {
        return fed_ > start_ && (state_ == State::prompt || state_ == State::prompt_due);
    }

    void prompt_ended(bool completed) override {
        if (!r_.first_call) {
            throw std::logic_error("generate: the prompt ended before any backend call");
        }
        const auto first_call = *r_.first_call;
        decode_start_ = Clock::now();
        r_.timings.prefill_ms = ms_between(first_call, decode_start_);  // cancelled or not, as v1
        r_.publish();
        if (completed) {
            last_event_ = first_call;
            state_ = State::sample;
        }
    }

    std::optional<SampleWant> sample() override {
        if (state_ != State::sample) {
            return std::nullopt;
        }
        const SampleWant want{
            .sampling = sampling_,
            .step = static_cast<std::uint64_t>(r_.completion_tokens),
            .allowed = {},
            .penalties = penalties_};
        if (!matcher_) {
            return want;
        }
        // The end-token rule (§ Grammars): the engine owns the end tokens' bits, all set in an accepting state or
        // when nothing else is allowed (forced).
        if (mask_cached_) {
            mask_cached_ = false;
        } else {
            const auto t0 = Clock::now();
            row_mask(*matcher_, r_.info.end_ids, bits_);
            r_.timings.mask_ms += ms_between(t0, Clock::now());
        }
        return SampleWant{.sampling = want.sampling, .step = want.step, .allowed = bits_, .penalties = want.penalties};
    }

    void after_step(std::optional<std::int32_t> sampled) override {
        if (!sampled) {
            r_.publish();
            return;
        }
        const auto now = Clock::now();
        Emitted e = emit_token(*sampled, bits_, ms_between(last_event_, now));
        r_.timings.decode_ms = ms_between(decode_start_, now);
        r_.publish({std::move(e.event)});
        last_event_ = now;
        state_ = State::decode;
        if (e.reason) {
            r_.final(*e.reason, std::move(e.stop_text));
        }
    }

    std::optional<VerifyWant> verify() override {
        if (state_ != State::verify_done) {
            return std::nullopt;
        }
        const std::span<const std::int32_t> drafts = std::span<const std::int32_t>(window_ids_).subspan(1);
        const std::size_t n = window_ids_.size();
        verify_allowed_ = {};
        if (matcher_) {
            const auto t0 = Clock::now();
            verify_allowed_ = draft_masks_->join();
            r_.timings.mask_ms += ms_between(t0, Clock::now());
        }
        verify_penalties_.clear();
        if (penalties_.presence != 0 || penalties_.frequency != 0) {
            verify_counts_.resize(n);
            path_counts(counts_, drafts, verify_counts_);
            verify_penalties_.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                verify_penalties_[i] = {
                    .presence = penalties_.presence,
                    .frequency = penalties_.frequency,
                    .counts = verify_counts_[i].counts()};
            }
        }
        return VerifyWant{
            .sampling = sampling_,
            .step = static_cast<std::uint64_t>(r_.completion_tokens),
            .drafts = drafts,
            .allowed = verify_allowed_,
            .penalties = verify_penalties_};
    }

    std::int32_t after_verify(Verdict v) override {
        const std::size_t k_prime = window_ids_.size() - 1;
        if (v.accepted < 0 || static_cast<std::size_t>(v.accepted) > k_prime) {
            throw std::logic_error(
                "generate " + r_.request.id + ": verify accepted " + std::to_string(v.accepted) + " of " +
                std::to_string(k_prime) + " drafts");
        }
        staged_events_.clear();
        staged_reason_.reset();
        staged_stop_text_.reset();
        const auto now = Clock::now();
        const std::size_t words = r_.vocabulary.words();
        std::int32_t emitted = 0;
        for (std::int32_t i = 0; i <= v.accepted; ++i) {
            const std::int32_t id = i < v.accepted ? window_ids_[static_cast<std::size_t>(i + 1)] : v.next;
            const std::span<const std::uint64_t> mask_row =
                matcher_ ? verify_allowed_.subspan(static_cast<std::size_t>(i) * words, words)
                         : std::span<const std::uint64_t>{};
            const double token_ms = emitted == 0 ? ms_between(last_event_, now) : 0.0;
            Emitted e = emit_token(id, mask_row, token_ms);
            ++emitted;
            staged_events_.push_back(std::move(e.event));
            if (e.reason) {
                staged_reason_ = e.reason;
                staged_stop_text_ = std::move(e.stop_text);
                break;
            }
        }
        last_event_ = now;
        r_.timings.decode_ms = ms_between(decode_start_, now);
        ++r_.spec_stats.windows;
        r_.spec_stats.drafted += k_prime;
        for (std::size_t i = 0; i < k_prime; ++i) {
            ++r_.spec_stats.drafted_at[i];
        }
        const std::int32_t emitted_drafts = std::min(emitted, v.accepted);
        r_.spec_stats.accepted += static_cast<std::uint64_t>(emitted_drafts);
        for (std::int32_t i = 0; i < emitted_drafts; ++i) {
            ++r_.spec_stats.accepted_at[static_cast<std::size_t>(i)];
        }
        r_.spec_stats.emitted += static_cast<std::uint64_t>(emitted);
        state_ = State::decode;
        return emitted;
    }

    void publish_verify() override {
        r_.publish(std::move(staged_events_));
        staged_events_.clear();
        if (staged_reason_) {
            r_.final(*staged_reason_, std::move(staged_stop_text_));
        }
    }

    std::optional<NextDraft> draft_want() override {
        if (state_ != State::decode) {
            return std::nullopt;
        }
        const std::int64_t rem =
            std::min(max_tokens_ - r_.completion_tokens, limit_ - r_.prompt_tokens - r_.completion_tokens);
        std::int32_t k = static_cast<std::int32_t>(std::min<std::int64_t>(k_r_, std::max<std::int64_t>(0, rem - 1)));
        if (k > 0 && matcher_ && r_.spec_plain_grammar()) {
            const auto t0 = Clock::now();
            row_mask(*matcher_, r_.info.end_ids, bits_);
            r_.timings.mask_ms += ms_between(t0, Clock::now());
            mask_cached_ = true;
            const std::span<const std::uint64_t> non_special = r_.non_special_mask();
            for (std::size_t w = 0; w < non_special.size(); ++w) {
                if ((bits_[w] & non_special[w]) != non_special[w]) {
                    k = 0;
                    break;
                }
            }
        }
        return NextDraft{.next = previous_, .count = k};
    }

    void drafted(std::span<const std::int32_t> drafts) override {
        if (drafts.empty()) {
            return;
        }
        mask_cached_ = false;
        window_ids_.clear();
        window_ids_.reserve(drafts.size() + 1);
        window_ids_.push_back(previous_);
        window_ids_.insert(window_ids_.end(), drafts.begin(), drafts.end());
        state_ = State::verify_ready;
        if (matcher_) {
            const auto t0 = Clock::now();
            draft_masks_->start(*matcher_, std::span<const std::int32_t>(window_ids_).subspan(1), r_.info.end_ids);
            r_.timings.mask_ms += ms_between(t0, Clock::now());
        }
    }

private:
    struct Emitted {
        protocol::TokenEvent event;
        std::optional<protocol::FinishReason> reason;
        std::optional<std::string> stop_text;
    };

    Emitted emit_token(std::int32_t id, std::span<const std::uint64_t> mask_row, double token_ms) {
        const Request& q = r_.request;
        if (matcher_) {
            advance(*matcher_, id, mask_row);
        }
        previous_ = id;
        count(id);
        const bool special = r_.codec.is_special(id);
        std::string piece = decoder_->push(id);
        ++r_.completion_tokens;
        r_.completion_ids.push_back(id);

        // The trim at stop strings (docs/ENGINE-JSONL.md § Stop strings and held text): an end token wins, after the
        // held text; at a match the decoder's held bytes are dropped; at length the held text and bytes come out.
        protocol::StopMatcher& stop = *stop_;  // NOLINT(bugprone-unchecked-optional-access): start() emplaced it
        std::optional<protocol::FinishReason> reason;
        std::optional<std::string> stop_text;
        std::string text;
        if (is_end(id) && !q.ignore_eos) {
            reason = protocol::FinishReason::stop;
            text = stop.release() + piece + decoder_->flush();
        } else {
            protocol::StopMatcher::Step step = stop.push(piece, special);
            text = std::move(step.text);
            if (step.stop) {
                reason = protocol::FinishReason::stop;
                stop_text = std::move(step.stop);
            } else if (r_.completion_tokens == max_tokens_ || r_.prompt_tokens + r_.completion_tokens == limit_) {
                reason = protocol::FinishReason::length;
                text += stop.release() + decoder_->flush();
            }
        }
        return {
            .event =
                protocol::TokenEvent{
                    .id = q.id, .token = id, .text = std::move(text), .ms = token_ms, .special = special},
            .reason = reason,
            .stop_text = std::move(stop_text)};
    }
    bool is_end(std::int32_t id) const {
        return std::find(r_.info.end_ids.begin(), r_.info.end_ids.end(), id) != r_.info.end_ids.end();
    }

    // A penalized request's count map (docs/adr/007-qwen4-35b.md "Penalties count the request's generated tokens"):
    // every sampled id, end tokens included, never the prompt.
    void count(std::int32_t id) {
        if (penalties_.presence == 0 && penalties_.frequency == 0) {
            return;
        }
        counts_.add(id);
        penalties_.counts = counts_.counts();
    }

    // The matcher past the sampled id; a masked or unaccepted id is the backend's fault (the failure path).
    void advance(grammar::Matcher& matcher, std::int32_t id, std::span<const std::uint64_t> mask_row) {
        const auto t0 = Clock::now();
        const auto i = static_cast<std::size_t>(id);
        if (id < 0 || i / 64 >= mask_row.size() || (mask_row[i / 64] >> (i % 64) & 1U) == 0) {
            throw std::logic_error(
                "generate " + r_.request.id + ": the backend sampled masked id " + std::to_string(id));
        }
        if (!is_end(id) && !matcher.accept(id)) {
            throw std::logic_error(
                "generate " + r_.request.id + ": the grammar does not accept sampled id " + std::to_string(id));
        }
        r_.timings.mask_ms += ms_between(t0, Clock::now());
        if (!pruned_warned_ && matcher.pruned()) {  // § Grammars, Masked sampling: once per request
            pruned_warned_ = true;
            r_.warning(
                "grammar_pruned",
                r_.request.id + ": the grammar's parse stacks reached 4096; some continuations are no longer allowed");
        }
    }

    void progress(std::optional<protocol::ProgressCache> cache = std::nullopt) {
        r_.publish({protocol::ProgressEvent{
            .id = r_.request.id,
            .prompt_tokens = r_.prompt_tokens,
            .prefilled = static_cast<std::int64_t>(fed_),
            .session = r_.session,
            .cache = std::move(cache)}});
    }

    // prompt: chunks or the short part to feed; prompt_due: all fed, end_prompt next; sample: a row to sample;
    // decode: the last id to feed; verify_ready: a Verify Window to feed; verify_done: ready for verify().
    enum class State : std::uint8_t { prompt, prompt_due, sample, decode, verify_ready, verify_done };

    State state_ = State::prompt;
    std::int32_t k_r_ = 0;  // min(request.spec, info.draft_length)
    std::int64_t limit_ = 0, max_tokens_ = 0;
    std::vector<std::int32_t> prompt_;
    std::size_t fed_ = 0, start_ = 0;             // start_: R, the rows restored at admission
    CacheTargets targets_{};                      // r_.cache_targets(prompt_, R), from admitted()
    std::int64_t call_first_ = 0, call_end_ = 0;  // the prompt call just fed, [first, end)
    bool due_ = false;                            // its points not yet asked for
    std::int64_t last_point_ = 0;                 // the position of the previous point, else targets_.start
    Sampling sampling_;
    Penalties penalties_;  // its counts span counts_
    TokenCounts counts_;
    std::unique_ptr<PieceDecoder> decoder_;
    std::optional<protocol::StopMatcher> stop_;  // built in start()
    std::int32_t previous_ = 0;
    Clock::time_point decode_start_, last_event_;
    std::optional<grammar::Matcher> matcher_;  // with a grammar
    std::vector<std::uint64_t> bits_;          // its mask, then the end-token rule
    bool mask_cached_ = false;                 // bits_ already computed by draft_want() for a plain grammar span
    bool pruned_warned_ = false;
    std::unique_ptr<DraftMasks> draft_masks_;  // parallel masks for Verify Windows; joined before destroy
    std::vector<std::int32_t> window_ids_;     // {previous_, drafts...}
    std::span<const std::uint64_t> verify_allowed_{};
    std::vector<TokenCounts> verify_counts_;
    std::vector<Penalties> verify_penalties_;
    std::vector<protocol::Event> staged_events_;
    std::optional<protocol::FinishReason> staged_reason_;
    std::optional<std::string> staged_stop_text_;
};

}  // namespace

std::unique_ptr<Runner> make_generate(Running& r) { return std::make_unique<Generate>(r); }

}  // namespace ttiom::engine::detail
