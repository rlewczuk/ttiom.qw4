// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/fake_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "dense/cpu_mask.hpp"
#include "dense/sampling.hpp"
#include "engine/cache_reads.hpp"
#include "engine/draft_path.hpp"
#include "model/model.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/kv_policy.hpp"
#include "ttiom/hostcache/host_cache.hpp"

namespace ttiom::engine {

namespace {

// The first output of the standard splitmix64 generator seeded with x (as src/dense/sampling.cpp's).
std::uint64_t splitmix64(std::uint64_t x) {
    std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Per row fed and per tick (spec § FakeBackend, Counters).
constexpr std::uint64_t routed_per_row = 240;
constexpr std::uint64_t hot_per_row = 120;
constexpr std::size_t max_part = 16;    // decode and score parts
constexpr std::size_t max_prompt = 32;  // a short prompt's part
constexpr std::size_t max_rows = 32;    // a window's rows

void check_layout(const FakeLogitLayout& l) {
    const auto check = [&](std::int32_t id, const char* what) {
        if (id < 0 || id >= l.vocab) {
            throw std::invalid_argument(
                std::string("FakeLogitLayout: ") + what + " id " + std::to_string(id) + " is outside the vocabulary " +
                std::to_string(l.vocab));
        }
    };
    check(l.end, "end");
    for (const std::int32_t id : l.held_ids) {
        check(id, "held");
    }
    for (const std::int32_t id : l.markup_ids) {
        check(id, "markup");
    }
}

std::optional<float> read_markup_logit(const Config& config) {
    const auto& v = config.value("fake.markup_logit");
    if (v.is_null()) {
        return std::nullopt;
    }
    return static_cast<float>(v.get<double>());
}

constexpr std::size_t kRow = KvPolicy::kFakeCellBytes;

// A row [d, splitmix64(d ⊕ tag)].
void put_row(std::span<std::byte> out, std::uint64_t d, std::uint64_t t) {
    const std::uint64_t mac = splitmix64(d ^ t);
    std::memcpy(out.data(), &d, 8);
    std::memcpy(out.data() + 8, &mac, 8);
}

// The row's d when it has the form of a row of tag t.
std::optional<std::uint64_t> get_row(std::span<const std::byte> in, std::uint64_t t) {
    std::uint64_t d = 0;
    std::uint64_t mac = 0;
    std::memcpy(&d, in.data(), 8);
    std::memcpy(&mac, in.data() + 8, 8);
    if (mac != splitmix64(d ^ t)) {
        return std::nullopt;
    }
    return d;
}

std::size_t read_sweep_tokens(const Config& config, std::size_t chunk) {
    const auto& v = config.value("prefill.sweep_tokens");
    return v.is_string() ? chunk : v.get<std::size_t>();
}

std::vector<std::int32_t> read_draft_hits(const Config& config) {
    std::vector<std::int32_t> out;
    for (const auto& v : config.value("fake.draft_hits")) {
        out.push_back(static_cast<std::int32_t>(v.get<std::int64_t>()));
    }
    return out;
}

std::int32_t replace_draft(std::int32_t id) {
    constexpr std::int32_t first_byte = 3;
    constexpr std::int32_t end_byte = first_byte + 256;
    if (id >= first_byte && id < end_byte) {
        return first_byte + ((id - first_byte + 1) % 256);
    }
    return first_byte;
}

}  // namespace

FakeBackend::FakeBackend(const Config& config, Notices& notices) :
    notices_(notices),
    codec_(models::qwen4::fake_codec()),
    end_ids_(models::qwen4::end_ids(codec_)),
    layout_(fake_logit_layout()),
    model_(models::qwen4::kServedName),
    restore_ids_(models::qwen4::constants().restore_ids),
    kv_policy_(KvPolicy::fake(config.get_bool("fake.drafter") && config.get_int("spec") > 0)),
    salt_(static_cast<std::uint64_t>(config.get_int("fake.salt"))),
    eos_after_(config.get_int("fake.eos_after")),
    tie_(config.get_bool("fake.tie_logits")),
    kv_logits_(config.get_bool("fake.kv_logits")),
    special_logit_(static_cast<float>(config.get_number("fake.special_logit"))),
    markup_logit_(read_markup_logit(config)),
    step_ms_(config.get_int("fake.step_ms")),
    hang_at_(config.get_int("fake.hang_at_step")),
    throw_at_(config.get_int("fake.throw_at_step")),
    warn_at_(config.get_int("fake.warn_at_step")),
    join_at_(config.get_int("fake.join_at_step")),
    join_marks_(config.get_int("fake.join_marks")),
    join_every_ms_(config.get_int("fake.join_every_ms")),
    join_stall_(config.get_bool("fake.join_stall")),
    chunk_(static_cast<std::size_t>(config.get_int("prefill.chunk_tokens"))),
    sweep_(read_sweep_tokens(config, chunk_)),
    max_context_(config.get_int("context_length")),
    sessions_(kv_sets(config)),
    running_(static_cast<std::int32_t>(config.get_int("sessions"))),
    drafter_(config.get_bool("fake.drafter")),
    draft_length_(drafter_ ? static_cast<std::int32_t>(config.get_int("spec")) : 0),
    draft_hits_(read_draft_hits(config)),
    profile_writes_(!config.placement().profile.read_only && !config.placement().profile.shipped_only),
    info_diag_(config.get_string("log.level") != "warning"),
    prompt_cache_bytes_(!prompt_cache_wanted(config) ? 0 : config.prompt_cache_host_mib().value_or(4096) << 20),
    prompt_cache_source_(config.prompt_cache_host_mib() ? "set" : "host_cache"),
    prompt_cache_dirs_(
        prompt_cache_wanted(config)
            ? prepare_cache_dirs(
                  config.prompt_cache_ssd_dirs(),
                  [&notices](std::string_view code, std::string_view message) { notices.warning(code, message); })
            : std::vector<PromptCacheDir>{}),
    aux_cpus_(config.get_cpus("threads.aux_cpus")),
    seqs_(static_cast<std::size_t>(sessions_)),
    reach_(sessions_),
    breakdown_(perf::Breakdown::Options{
        .timed = config.get_bool("perf.breakdown"),
        .sync_segments = config.get_bool("perf.sync_segments"),
        .layer_events = config.get_bool("perf.layer_events"),
        .layers = models::qwen4::constants().layers}),
    picks_(static_cast<std::size_t>(sessions_)) {
    for (Sequence& s : seqs_) {
        s.last_row.resize(static_cast<std::size_t>(layout_.vocab));
    }
    if (config.get_int("spec") > 0 && !drafter_) {
        notices_.warning("no_drafter", "no Drafter: fake.drafter is false; speculation off");
    }
}

FakeBackend::~FakeBackend() {
    std::vector<std::thread> loaders;
    {
        const std::lock_guard lock(mutex_);
        loaders.swap(loaders_);
    }
    for (auto& t : loaders) {
        t.join();
    }
}

FakeLogitLayout fake_logit_layout() {
    const FakeCodec& fake = models::qwen4::fake_codec();
    const ByteCodec codec(fake);
    FakeLogitLayout l{
        .vocab = codec.vocab(),
        .end = models::qwen4::end_ids(codec).front(),
        .held_ids = fake.held_ids,
        .markup_ids = fake.markup_ids};
    check_layout(l);
    return l;
}

void FakeBackend::logits(
    const FakeLogitLayout& layout,
    std::uint64_t salt,
    std::int64_t eos_after,
    bool tie,
    std::int64_t p,
    std::int32_t x,
    std::uint64_t g,
    std::span<float> row,
    float special_logit,
    std::optional<float> markup_logit) {
    if (row.size() != static_cast<std::size_t>(layout.vocab)) {
        throw std::invalid_argument(
            "FakeBackend::logits: the row has " + std::to_string(row.size()) + " values, not " +
            std::to_string(layout.vocab));
    }
    check_layout(layout);
    const std::uint64_t base =
        splitmix64(splitmix64(splitmix64(salt) ^ static_cast<std::uint64_t>(p)) ^ static_cast<std::uint64_t>(x));
    constexpr std::int32_t first_byte = 3;
    constexpr std::int32_t end_byte = first_byte + 256;
    for (std::int32_t id = first_byte; id < end_byte; ++id) {
        const std::uint64_t h = splitmix64(base ^ static_cast<std::uint64_t>(id));
        // 24 bits times 2^-20 minus 8: exact in fp32.
        const float v = static_cast<float>(static_cast<double>(h >> 40) * 0x1p-24 * 16 - 8);
        row[static_cast<std::size_t>(id)] = tie ? std::round(v) : v;
    }
    std::fill(row.begin(), row.begin() + first_byte, special_logit);
    std::fill(row.begin() + end_byte, row.end(), special_logit);
    for (const std::int32_t id : layout.held_ids) {
        row[static_cast<std::size_t>(id)] = -30.0f;
    }
    row[static_cast<std::size_t>(layout.end)] =
        eos_after >= 0 && g >= static_cast<std::uint64_t>(eos_after) ? 30.0f : -30.0f;
    if (markup_logit) {
        for (const std::int32_t id : layout.markup_ids) {
            row[static_cast<std::size_t>(id)] = tie ? std::round(*markup_logit) : *markup_logit;
        }
    }
}

ModelInfo FakeBackend::info() const {
    return {
        .vocab = codec_.vocab(),
        .end_ids = end_ids_,
        .max_context = max_context_,
        .kv_mib = 0,
        .cache_slots = 0,
        .sessions = running_,
        .chunk_tokens = static_cast<std::int64_t>(chunk_),
        .sweep_tokens = static_cast<std::int64_t>(sweep_),
        .kv_identity = "fake\nmodel=qwen4\nfake.salt=" + std::to_string(salt_),
        .prompt_cache_host_bytes = prompt_cache_bytes_,
        .prompt_cache_host_source = prompt_cache_bytes_ == 0 ? "" : prompt_cache_source_,
        .kv_sets = sessions_,
        .prompt_cache_ssd_dirs = prompt_cache_dirs_,
        .model = model_,
        .restore_ids = restore_ids_,
        .draft_length = draft_length_};
}

void FakeBackend::load_initial_experts(bool wait) {
    const auto emit_device_memory = [this] {
        if (!info_diag_) {
            return;
        }
        notices_.diag(
            {{"device_memory",
              {{"weights", 0},
               {"drafter_weights", 0},
               {"kv", 0},
               {"kv_tile", 0},
               {"kv_session", 0},
               {"kv_shared", 0},
               {"activations", 0},
               {"drafter_fill", 0},
               {"sweep_store", 0},
               {"trace_region", 0},
               {"hooks", nlohmann::json::object()},
               {"cache_bytes", 0},
               {"cache_slots", 0},
               {"trace_used", 0},
               {"free_dram", 0},
               {"largest_free_dram_block", 0}}}});
    };
    {
        const std::lock_guard lock(mutex_);
        record_.initial_loads.push_back(wait);
        if (!wait) {
            loaders_.emplace_back([this, emit_device_memory] {
                notices_.cache_loaded(0, 0, 0);
                emit_device_memory();
                notices_.host_cache_loaded({.ms = 0, .experts = 0, .failed = 0, .bytes = 0});
            });
            // Started on the Step Thread (Engine::run): pinned from here, so it never runs on threads.step_cpu.
            dense::detail::name_and_pin(loaders_.back(), "fake_loads", aux_cpus_);
            return;
        }
    }
    notices_.cache_loaded(0, 0, 0);
    emit_device_memory();
    notices_.host_cache_loaded({.ms = 0, .experts = 0, .failed = 0, .bytes = 0});
}

FakeBackend::Sequence& FakeBackend::seq(std::int32_t session) {
    return const_cast<Sequence&>(std::as_const(*this).seq(session));  // NOLINT(cppcoreguidelines-pro-type-const-cast)
}

const FakeBackend::Sequence& FakeBackend::seq(std::int32_t session) const {
    if (session < 0 || session >= sessions_) {
        throw std::invalid_argument(
            "FakeBackend: session " + std::to_string(session) + " outside [0, " + std::to_string(sessions_) + ")");
    }
    return seqs_[static_cast<std::size_t>(session)];
}

void FakeBackend::reset(std::int32_t session) {
    Sequence& s = seq(session);
    s.position = 0;
    s.generated = 0;
    s.has_row = false;
    s.prompt_open = false;
    s.prompt_chunks = 0;
    s.digests.clear();
    s.write_pending = false;
    s.written.clear();
    s.verify_pending = false;
    s.verified = false;
    s.verify_accepted = 0;
    s.verify_ids.clear();
    s.verify_digests.clear();
    s.draft_window = 0;
    reach_.reset(session);
    const std::lock_guard lock(mutex_);
    ++record_.resets;
    record_.reset_log.push_back({.session = session, .after_step = next_step_});
    picks_[static_cast<std::size_t>(session)] = {};
}

std::int64_t FakeBackend::position(std::int32_t session) const { return seq(session).position; }

void FakeBackend::check_feed(const Sequence& s, std::span<const std::int32_t> ids) const {
    if (ids.empty()) {
        throw std::invalid_argument("FakeBackend: no ids to feed");
    }
    if (s.position + static_cast<std::int64_t>(ids.size()) > max_context_) {
        throw std::invalid_argument(
            "FakeBackend: feeding " + std::to_string(ids.size()) + " ids at position " + std::to_string(s.position) +
            " passes context_length " + std::to_string(max_context_));
    }
}

// Decision 4: the step number is taken when the step starts, so each *_at_step fires once.
std::uint64_t FakeBackend::begin_step() {
    const std::uint64_t step = next_step_++;
    const auto n = static_cast<std::int64_t>(step);
    if (n == hang_at_) {
        std::unique_lock lock(mutex_);
        hang_cv_.wait(lock, [this] { return hang_released_; });
    }
    if (n == join_at_) {  // joined reads landing every join_every_ms, each a progress mark; then a stall, if asked
        for (std::int64_t k = 0; k < join_marks_; ++k) {
            std::this_thread::sleep_for(std::chrono::milliseconds(join_every_ms_));
            notices_.step_progress();
        }
        if (join_stall_) {
            std::unique_lock lock(mutex_);
            hang_cv_.wait(lock, [this] { return hang_released_; });
        }
    }
    if (n == throw_at_) {
        throw DeviceError("fake.throw_at_step " + std::to_string(n));
    }
    if (n == warn_at_) {
        {
            const std::lock_guard lock(mutex_);
            ++counters_.promotion_failures;
        }
        notices_.warning("promotion_failed", "fake.warn_at_step " + std::to_string(n));
    }
    {
        const std::lock_guard lock(mutex_);
        ++record_.steps;
    }
    breakdown_.step();
    breakdown_.writes(perf::Write::p, 1, 128);
    breakdown_.residency(0, 0);
    if (step_ms_ > 0) {
        const auto t0 = breakdown_.now();
        {
            const perf::Scope s(&breakdown_, perf::Part::device_a);
            std::this_thread::sleep_for(std::chrono::milliseconds(step_ms_));
        }
        if (breakdown_.sync_segments()) {
            perf::SegmentTimes& seg = breakdown_.segments();
            const auto layers = static_cast<double>(seg.a_ms.size());
            const double each =
                std::chrono::duration<double, std::milli>(breakdown_.now() - t0).count() / ((2 * layers) + 1);
            std::ranges::fill(seg.a_ms, each);
            std::ranges::fill(seg.b_ms, each);
            seg.h_ms = each;
        }
    }
    if (breakdown_.layer_events()) {
        // Event e of layer L at e + L / 100 ms: increasing in the order of perf::Event, one value per layer.
        auto& events = breakdown_.segments().events;
        for (std::size_t l = 0; l < events.size(); ++l) {
            for (std::size_t e = 0; e < perf::kEvents; ++e) {
                events[l][e] = static_cast<float>(e) + (static_cast<float>(l) / 100.0F);
            }
        }
    }
    return step;
}

void FakeBackend::row(const Sequence& s, std::int64_t p, std::int32_t x, std::span<float> out) const {
    const std::uint64_t salt = kv_logits_ ? salt_ ^ s.digests[static_cast<std::size_t>(p)] : salt_;
    logits(layout_, salt, eos_after_, tie_, p, x, s.generated, out, special_logit_, markup_logit_);
}

void FakeBackend::extend(Sequence& s, std::span<const std::int32_t> ids) const {
    std::uint64_t d = s.digests.empty() ? splitmix64(salt_) : s.digests.back();
    auto q = static_cast<std::uint64_t>(s.digests.size());
    for (const std::int32_t x : ids) {
        d = splitmix64(d + static_cast<std::uint64_t>(x) * 0x9E3779B97F4A7C15ULL + q++);
        s.digests.push_back(d);
    }
}

void FakeBackend::count_rows(std::int32_t session, std::size_t rows) {
    const std::lock_guard lock(mutex_);
    counters_.routed_picks += routed_per_row * rows;
    counters_.hot_picks += hot_per_row * rows;
    Picks& p = picks_[static_cast<std::size_t>(session)];
    p.routed_picks += routed_per_row * rows;
    p.hot_picks += hot_per_row * rows;
}

void FakeBackend::tick() {
    const std::lock_guard lock(mutex_);
    ++record_.ticks;
    ++counters_.promotions;
    ++counters_.evictions;
}

// The prompt opens at its first chunk or part.
void FakeBackend::feed_prompt(Sequence& s, std::uint64_t step) {
    if (!s.prompt_open) {
        s.prompt_open = true;
        s.prompt_start = s.position;
        s.prompt_chunks = 0;
    }
    s.prompt_step = step;
}

void FakeBackend::prefill(std::int32_t session, std::span<const std::int32_t> ids) {
    Sequence& s = seq(session);
    check_feed(s, ids);
    if (ids.size() > sweep_) {
        throw std::invalid_argument(
            "FakeBackend::prefill: a chunk of " + std::to_string(ids.size()) + " ids, more than " +
            std::to_string(sweep_));
    }
    check_not_written(s, "prefill");
    check_not_uncommitted(s, "prefill");
    const std::uint64_t step = begin_step();
    feed_prompt(s, step);
    ++s.prompt_chunks;
    extend(s, ids);
    reach_.fed(session, static_cast<std::int64_t>(ids.size()));
    s.position += static_cast<std::int64_t>(ids.size());
    count_rows(session, ids.size());
    // Only the last fed row is ever read (by sample): the inner rows are not computed.
    {
        const perf::Scope d(&breakdown_, perf::Part::dispatch);
        row(s, s.position - 1, ids.back(), s.last_row);
    }
    s.has_row = true;
    const std::lock_guard lock(mutex_);
    record_.chunks.push_back({.session = session, .step = step, .length = ids.size()});
}

void FakeBackend::end_prompt(std::int32_t session, bool completed, std::int64_t prompt_tokens) {
    Sequence& s = seq(session);
    check_not_uncommitted(s, "end_prompt");
    if (completed) {
        tick();
    }
    const FakePrefill p{
        .start = s.prompt_open ? s.prompt_start : s.position,
        .tokens = static_cast<std::size_t>(prompt_tokens),
        .chunks = s.prompt_open ? s.prompt_chunks : 0,
        .completed = completed,
        .session = session,
        .step = s.prompt_step};
    s.prompt_open = false;
    s.prompt_chunks = 0;
    const std::lock_guard lock(mutex_);
    record_.prefills.push_back(p);
}

void FakeBackend::window(std::span<const Part> parts) {
    if (parts.empty()) {
        throw std::invalid_argument("FakeBackend::window: no parts");
    }
    const auto v = static_cast<std::size_t>(layout_.vocab);
    std::size_t rows = 0;
    bool ticks = false;
    std::vector<bool> seen(static_cast<std::size_t>(sessions_));
    for (const Part& p : parts) {
        const Sequence& s = seq(p.session);
        if (seen[static_cast<std::size_t>(p.session)]) {
            throw std::invalid_argument("FakeBackend::window: two parts of session " + std::to_string(p.session));
        }
        seen[static_cast<std::size_t>(p.session)] = true;
        check_feed(s, p.ids);
        check_not_written(s, "window");
        check_not_uncommitted(s, "window");
        if (p.kind == PartKind::verify) {
            if (draft_length_ == 0) {
                throw std::logic_error("FakeBackend::window: verify part with draft_length 0");
            }
            if (p.ids.size() < 2 || p.ids.size() > static_cast<std::size_t>(draft_length_) + 1 ||
                p.ids.size() > max_rows) {
                throw std::invalid_argument(
                    "FakeBackend::window: a verify part of " + std::to_string(p.ids.size()) + " ids, outside 2.." +
                    std::to_string(std::min<std::size_t>(max_rows, static_cast<std::size_t>(draft_length_) + 1)));
            }
        } else {
            const std::size_t limit = p.kind == PartKind::prompt ? max_prompt : max_part;
            if (p.ids.size() > limit) {
                throw std::invalid_argument(
                    "FakeBackend::window: a part of " + std::to_string(p.ids.size()) + " ids, more than " +
                    std::to_string(limit));
            }
        }
        const std::size_t want = p.kind == PartKind::score ? p.ids.size() * v : 0;
        if (p.logits.size() != want) {
            throw std::invalid_argument(
                "FakeBackend::window: " + std::to_string(p.logits.size()) + " logits for " +
                std::to_string(p.ids.size()) + " ids");
        }
        rows += p.ids.size();
        ticks = ticks || p.kind != PartKind::prompt;
    }
    if (rows > max_rows) {
        throw std::invalid_argument("FakeBackend::window: " + std::to_string(rows) + " rows, more than 32");
    }
    const std::uint64_t step = begin_step();
    std::vector<FakeWindow> records;
    {
        const perf::Scope dispatch(&breakdown_, perf::Part::dispatch);
        for (const Part& p : parts) {
            Sequence& s = seq(p.session);
            const std::int64_t start = s.position;
            if (p.kind == PartKind::verify) {
                s.verify_ids.assign(p.ids.begin(), p.ids.end());
                s.verify_digests.clear();
                s.verify_digests.reserve(p.ids.size());
                std::uint64_t d = s.digests.empty() ? splitmix64(salt_) : s.digests.back();
                auto q = static_cast<std::uint64_t>(s.digests.size());
                for (const std::int32_t x : p.ids) {
                    d = splitmix64(d + static_cast<std::uint64_t>(x) * 0x9E3779B97F4A7C15ULL + q++);
                    s.verify_digests.push_back(d);
                }
                s.verify_pending = true;
                s.verified = false;
                s.verify_accepted = 0;
                s.verify_step = step;
                s.has_row = false;
                count_rows(p.session, p.ids.size());
                records.push_back(
                    {.start = start,
                     .length = p.ids.size(),
                     .all_logits = false,
                     .session = p.session,
                     .step = step,
                     .kind = p.kind});
                continue;
            }
            extend(s, p.ids);
            if (p.kind == PartKind::score) {
                for (std::size_t i = 0; i < p.ids.size(); ++i) {
                    row(s, start + static_cast<std::int64_t>(i), p.ids[i], p.logits.subspan(i * v, v));
                }
                const auto last = p.logits.subspan((p.ids.size() - 1) * v, v);
                s.last_row.assign(last.begin(), last.end());
            } else {
                row(s, start + static_cast<std::int64_t>(p.ids.size()) - 1, p.ids.back(), s.last_row);
            }
            if (p.kind == PartKind::prompt) {
                feed_prompt(s, step);
            }
            s.has_row = true;
            reach_.fed(p.session, static_cast<std::int64_t>(p.ids.size()));
            s.position += static_cast<std::int64_t>(p.ids.size());
            count_rows(p.session, p.ids.size());
            records.push_back(
                {.start = start,
                 .length = p.ids.size(),
                 .all_logits = p.kind == PartKind::score,
                 .session = p.session,
                 .step = step,
                 .kind = p.kind});
        }
    }
    if (ticks) {
        tick();
    }
    const std::lock_guard lock(mutex_);
    record_.windows.insert(record_.windows.end(), records.begin(), records.end());
}

void FakeBackend::sample(std::span<const SampleRow> rows, std::span<std::int32_t> out) {
    if (out.size() != rows.size()) {
        throw std::invalid_argument(
            "FakeBackend::sample: " + std::to_string(out.size()) + " outputs for " + std::to_string(rows.size()) +
            " rows");
    }
    std::vector<bool> seen(static_cast<std::size_t>(sessions_));
    for (const SampleRow& r : rows) {
        const Sequence& s = seq(r.session);
        if (seen[static_cast<std::size_t>(r.session)]) {
            throw std::invalid_argument("FakeBackend::sample: two rows of session " + std::to_string(r.session));
        }
        seen[static_cast<std::size_t>(r.session)] = true;
        check_not_written(s, "sample");
        check_not_uncommitted(s, "sample");
        if (!s.has_row) {
            throw std::logic_error("FakeBackend::sample: no row fed since the last reset or restore");
        }
    }
    const perf::Scope sampling(&breakdown_, perf::Part::sampling);
    breakdown_.readback(rows.size() * sizeof(std::uint32_t));
    const std::uint64_t last_step = next_step_ > 0 ? next_step_ - 1 : 0;
    std::vector<dense::TokenCount> counts;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const SampleRow& r = rows[i];
        Sequence& s = seq(r.session);
        const dense::Sampling d{
            .temperature = r.sampling.temperature,
            .top_p = r.sampling.top_p,
            .top_k = r.sampling.top_k,
            .seed = r.sampling.seed};
        counts.clear();
        for (const TokenCount& c : r.penalties.counts) {
            counts.push_back({.id = c.id, .count = c.count});
        }
        const dense::Penalties p{
            .presence = r.penalties.presence, .frequency = r.penalties.frequency, .counts = counts};
        out[i] = dense::sample_logits(s.last_row, d, static_cast<std::int64_t>(r.step), r.allowed, p);
        ++s.generated;
    }
    const std::lock_guard lock(mutex_);
    for (const SampleRow& r : rows) {
        record_.samples.push_back({.session = r.session, .step = last_step});
    }
}

void FakeBackend::verify(std::span<const VerifyRow> rows, std::span<Verdict> out) {
    if (draft_length_ == 0) {
        throw std::logic_error("FakeBackend::verify: speculation is off");
    }
    if (out.size() != rows.size()) {
        throw std::invalid_argument(
            "FakeBackend::verify: " + std::to_string(out.size()) + " verdicts for " + std::to_string(rows.size()) +
            " rows");
    }
    const std::size_t words = (static_cast<std::size_t>(layout_.vocab) + 63) / 64;
    std::vector<bool> seen(static_cast<std::size_t>(sessions_));
    for (const VerifyRow& r : rows) {
        const Sequence& s = seq(r.session);
        if (seen[static_cast<std::size_t>(r.session)]) {
            throw std::invalid_argument("FakeBackend::verify: two rows of session " + std::to_string(r.session));
        }
        seen[static_cast<std::size_t>(r.session)] = true;
        check_not_written(s, "verify");
        if (!s.verify_pending || s.verified) {
            throw std::logic_error(
                "FakeBackend::verify: session " + std::to_string(r.session) + " has no unverified window");
        }
        const std::size_t n = s.verify_ids.size();
        if (r.drafts.size() != n - 1 || !std::equal(r.drafts.begin(), r.drafts.end(), s.verify_ids.begin() + 1)) {
            throw std::invalid_argument("FakeBackend::verify: drafts do not match the verify window");
        }
        if (!r.allowed.empty() && r.allowed.size() != n * words) {
            throw std::invalid_argument(
                "FakeBackend::verify: " + std::to_string(r.allowed.size()) + " mask words, not " +
                std::to_string(n * words));
        }
        if (!r.penalties.empty() && r.penalties.size() != n) {
            throw std::invalid_argument(
                "FakeBackend::verify: " + std::to_string(r.penalties.size()) + " penalties, not " + std::to_string(n));
        }
    }
    const perf::Scope sampling(&breakdown_, perf::Part::sampling);
    breakdown_.readback(rows.size() * sizeof(std::uint32_t));
    std::vector<float> row_buf(static_cast<std::size_t>(layout_.vocab));
    std::vector<dense::TokenCount> counts;
    std::vector<FakeVerify> records;
    records.reserve(rows.size());
    for (std::size_t idx = 0; idx < rows.size(); ++idx) {
        const VerifyRow& r = rows[idx];
        Sequence& s = seq(r.session);
        const dense::Sampling d{
            .temperature = r.sampling.temperature,
            .top_p = r.sampling.top_p,
            .top_k = r.sampling.top_k,
            .seed = r.sampling.seed};
        const detail::Acceptance acc = detail::accept(r.drafts, [&](int i) -> std::int32_t {
            const auto ui = static_cast<std::size_t>(i);
            const std::uint64_t salt = kv_logits_ ? salt_ ^ s.verify_digests[ui] : salt_;
            logits(
                layout_,
                salt,
                eos_after_,
                tie_,
                s.position + i,
                s.verify_ids[ui],
                s.generated + static_cast<std::uint64_t>(i),
                row_buf,
                special_logit_,
                markup_logit_);
            const std::span<const std::uint64_t> allowed_i =
                r.allowed.empty() ? std::span<const std::uint64_t>{} : r.allowed.subspan(ui * words, words);
            dense::Penalties pen{};
            if (!r.penalties.empty()) {
                counts.clear();
                for (const TokenCount& c : r.penalties[ui].counts) {
                    counts.push_back({.id = c.id, .count = c.count});
                }
                pen = {.presence = r.penalties[ui].presence, .frequency = r.penalties[ui].frequency, .counts = counts};
            }
            return dense::sample_logits(
                row_buf, d, static_cast<std::int64_t>(r.step + static_cast<std::uint64_t>(i)), allowed_i, pen);
        });
        s.verified = true;
        s.verify_accepted = acc.accepted;
        out[idx] = {.accepted = acc.accepted, .next = acc.next};
        records.push_back(
            {.session = r.session,
             .step = s.verify_step,
             .drafts = r.drafts.size(),
             .accepted = acc.accepted,
             .next = acc.next});
    }
    const std::lock_guard lock(mutex_);
    record_.verifies.insert(record_.verifies.end(), records.begin(), records.end());
}

void FakeBackend::commit(std::int32_t session, std::int32_t rows) {
    if (draft_length_ == 0) {
        throw std::logic_error("FakeBackend::commit: speculation is off");
    }
    Sequence& s = seq(session);
    check_not_written(s, "commit");
    if (!s.verify_pending || !s.verified) {
        throw std::logic_error(
            "FakeBackend::commit: session " + std::to_string(session) + " has no verified window to commit");
    }
    if (rows < 1 || rows > s.verify_accepted + 1) {
        throw std::invalid_argument(
            "FakeBackend::commit: " + std::to_string(rows) + " rows outside 1.." +
            std::to_string(s.verify_accepted + 1));
    }
    s.digests.insert(s.digests.end(), s.verify_digests.begin(), s.verify_digests.begin() + rows);
    reach_.fed(session, rows);
    s.position += rows;
    s.generated += static_cast<std::uint64_t>(rows);
    s.has_row = false;
    s.verify_pending = false;
    s.verified = false;
    const std::uint64_t step = s.verify_step;
    const std::lock_guard lock(mutex_);
    record_.commits.push_back({.session = session, .step = step, .rows = rows});
}

void FakeBackend::draft(std::span<const DraftWant> wants, std::span<std::int32_t> out) {
    if (draft_length_ == 0) {
        throw std::logic_error("FakeBackend::draft: speculation is off");
    }
    std::vector<bool> seen(static_cast<std::size_t>(sessions_));
    std::size_t total = 0;
    for (const DraftWant& w : wants) {
        const Sequence& s = seq(w.session);
        if (seen[static_cast<std::size_t>(w.session)]) {
            throw std::invalid_argument("FakeBackend::draft: two wants of session " + std::to_string(w.session));
        }
        seen[static_cast<std::size_t>(w.session)] = true;
        check_not_written(s, "draft");
        check_not_uncommitted(s, "draft");
        if (w.count < 0 || w.count > draft_length_) {
            throw std::invalid_argument(
                "FakeBackend::draft: count " + std::to_string(w.count) + " outside 0.." +
                std::to_string(draft_length_));
        }
        if (w.next < 0 || w.next >= layout_.vocab) {
            throw std::invalid_argument(
                "FakeBackend::draft: next id " + std::to_string(w.next) + " outside vocabulary " +
                std::to_string(layout_.vocab));
        }
        total += static_cast<std::size_t>(w.count);
    }
    if (out.size() != total) {
        throw std::invalid_argument(
            "FakeBackend::draft: " + std::to_string(out.size()) + " outputs for " + std::to_string(total) + " drafts");
    }
    std::vector<float> row_buf(static_cast<std::size_t>(layout_.vocab));
    std::vector<FakeDraft> records;
    records.reserve(wants.size());
    std::size_t at = 0;
    const dense::Sampling greedy{.temperature = 0.0f};
    for (const DraftWant& w : wants) {
        Sequence& s = seq(w.session);
        if (w.count > 0) {
            std::uint64_t d = s.digests.empty() ? splitmix64(salt_) : s.digests.back();
            std::int64_t p = s.position;
            std::int32_t x = w.next;
            std::uint64_t g = s.generated;
            for (std::int32_t i = 0; i < w.count; ++i) {
                d = splitmix64(
                    d + static_cast<std::uint64_t>(x) * 0x9E3779B97F4A7C15ULL + static_cast<std::uint64_t>(p));
                const std::uint64_t salt = kv_logits_ ? salt_ ^ d : salt_;
                logits(layout_, salt, eos_after_, tie_, p, x, g, row_buf, special_logit_, markup_logit_);
                const std::int32_t id = dense::sample_logits(row_buf, greedy, 0);
                out[at + static_cast<std::size_t>(i)] = id;
                x = id;
                ++p;
                ++g;
            }
            if (!draft_hits_.empty()) {
                const std::int32_t keep = draft_hits_[static_cast<std::size_t>(s.draft_window % draft_hits_.size())];
                for (std::int32_t i = keep; i < w.count; ++i) {
                    out[at + static_cast<std::size_t>(i)] = replace_draft(out[at + static_cast<std::size_t>(i)]);
                }
            }
            ++s.draft_window;
            at += static_cast<std::size_t>(w.count);
        }
        records.push_back({.session = w.session, .next = w.next, .count = w.count, .after_step = next_step_});
    }
    const std::lock_guard lock(mutex_);
    record_.drafts.insert(record_.drafts.end(), records.begin(), records.end());
}

void FakeBackend::check_not_uncommitted(const Sequence& s, const char* call) const {
    if (s.verify_pending) {
        throw std::logic_error(
            std::string("FakeBackend::") + call + ": session " + std::to_string(&s - seqs_.data()) +
            " has an uncommitted verify window");
    }
}

void FakeBackend::check_not_written(const Sequence& s, const char* call) const {
    if (s.write_pending) {
        throw std::logic_error(
            std::string("FakeBackend::") + call + ": session " + std::to_string(&s - seqs_.data()) +
            " has rows written since its last restore or reset");
    }
}

const KvPolicy* FakeBackend::kv_policy() const { return &kv_policy_; }

std::int64_t FakeBackend::point_reach(std::int32_t session) const {
    (void)seq(session);
    return reach_.point_reach(session);
}

namespace {

void check_rows(
    const char* call,
    std::int64_t first,
    std::int64_t end,
    std::int64_t limit,
    std::int64_t align,
    std::size_t bytes,
    std::size_t want) {
    if (first < 0 || first % align != 0 || first >= end || end > limit) {
        throw std::invalid_argument(
            std::string("FakeBackend::") + call + ": rows [" + std::to_string(first) + ", " + std::to_string(end) +
            ") need a first aligned to " + std::to_string(align) + " and first < end <= " + std::to_string(limit));
    }
    if (bytes != want) {
        throw std::invalid_argument(
            std::string("FakeBackend::") + call + ": " + std::to_string(bytes) + " bytes, not " + std::to_string(want));
    }
}

std::string cell_name(const FakeCell& c) {
    return "tag " + std::to_string(c.tag >> 32) + ":" + std::to_string(c.tag & 0xFFFFFFFFULL) + " position " +
           std::to_string(c.position);
}

}  // namespace

void FakeBackend::put_cells(const Sequence& s, std::span<const FakeCell> cells, std::span<std::byte> out) const {
    std::size_t at = 0;
    for (const FakeCell& c : cells) {
        if (c.position < 0) {
            std::fill_n(out.begin() + static_cast<std::ptrdiff_t>(at), kRow, std::byte{0});
        } else {
            put_row(out.subspan(at, kRow), s.digests[static_cast<std::size_t>(c.position)], c.tag);
        }
        at += kRow;
    }
}

void FakeBackend::read_rows(std::int32_t session, std::int64_t first, std::int64_t end, std::span<std::byte> out) {
    const Sequence& s = seq(session);
    check_rows(
        "read_rows",
        first,
        end,
        s.position,
        kv_policy_.row_align(),
        out.size(),
        first < end ? kv_policy_.rows_bytes(first, end) : 0);
    check_not_written(s, "read_rows");
    check_not_uncommitted(s, "read_rows");
    {
        const std::lock_guard lock(mutex_);
        ++record_.kv_reads;
    }
    put_cells(s, KvPolicy::fake_row_cells(first, end, draft_length_ > 0), out);
}

void FakeBackend::write_rows(
    std::int32_t session, std::int64_t first, std::int64_t end, std::span<const std::byte> in) {
    Sequence& s = seq(session);
    check_not_uncommitted(s, "write_rows");
    check_rows(
        "write_rows",
        first,
        end,
        max_context_,
        kv_policy_.row_align(),
        in.size(),
        first < end && first >= 0 ? kv_policy_.rows_bytes(first, end) : 0);
    // Every row's form before any change; a zero cell (past `end` in its row group) holds zeros and is not stored.
    const std::vector<FakeCell> cells = KvPolicy::fake_row_cells(first, end, draft_length_ > 0);
    std::vector<std::uint64_t> ds;
    ds.reserve(cells.size());
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const auto bytes = in.subspan(i * kRow, kRow);
        if (cells[i].position < 0) {
            if (std::any_of(bytes.begin(), bytes.end(), [](std::byte b) { return b != std::byte{0}; })) {
                throw std::logic_error("FakeBackend::write_rows: the row of " + cell_name(cells[i]) + " is not zero");
            }
            ds.push_back(0);
            continue;
        }
        const auto d = get_row(bytes, cells[i].tag);
        if (!d) {
            throw std::logic_error("FakeBackend::write_rows: the row of " + cell_name(cells[i]) + " is not a row");
        }
        ds.push_back(*d);
    }
    const auto need = static_cast<std::size_t>(end);
    for (std::size_t i = 0; i < cells.size(); ++i) {
        if (cells[i].position < 0) {
            continue;
        }
        auto& rows = s.written[cells[i].tag];
        if (rows.size() < need) {
            rows.resize(need);
        }
        rows[static_cast<std::size_t>(cells[i].position)] = ds[i];
    }
    s.write_pending = true;
}

void FakeBackend::read_point(std::int32_t session, std::int64_t R, std::span<std::byte> out) {
    const Sequence& s = seq(session);
    (void)reach_.source(session, R);
    const std::size_t want = kv_policy_.point_bytes(R);
    if (out.size() != want) {
        throw std::invalid_argument(
            "FakeBackend::read_point: " + std::to_string(out.size()) + " bytes, not " + std::to_string(want));
    }
    check_not_written(s, "read_point");
    check_not_uncommitted(s, "read_point");
    {
        const std::lock_guard lock(mutex_);
        ++record_.kv_reads;
    }
    put_cells(s, KvPolicy::fake_point_cells(R, draft_length_ > 0), out);
}

void FakeBackend::restore(
    std::int32_t session, std::int64_t R, std::span<const std::int32_t> tail, std::span<const std::byte> point) {
    Sequence& s = seq(session);
    check_not_uncommitted(s, "restore");
    if (R < 0 || R >= max_context_) {
        throw std::invalid_argument(
            "FakeBackend::restore: R " + std::to_string(R) + " outside [0, " + std::to_string(max_context_) + ")");
    }
    if (static_cast<std::int64_t>(tail.size()) != std::min<std::int64_t>(restore_ids_, R)) {
        throw std::invalid_argument(
            "FakeBackend::restore: " + std::to_string(tail.size()) + " tail ids at R " + std::to_string(R));
    }
    if (!point.empty() && point.size() != kv_policy_.point_bytes(R)) {
        throw std::invalid_argument(
            "FakeBackend::restore: a point of " + std::to_string(point.size()) + " bytes, not " +
            std::to_string(kv_policy_.point_bytes(R)));
    }
    if (point.empty() && R != 0) {
        (void)reach_.source(session, R);
    }
    const auto fail = [](const std::string& what) { throw std::logic_error("FakeBackend::restore: " + what); };
    // The rows [0, R): each cell the written one, else the Session's own; every position named, its cells agreeing.
    std::vector<std::optional<std::uint64_t>> found(static_cast<std::size_t>(R));
    for (const FakeCell& c : KvPolicy::fake_row_cells(0, R, draft_length_ > 0)) {
        if (c.position < 0) {
            continue;  // a zero cell past R in its row group
        }
        std::optional<std::uint64_t> d;
        if (const auto w = s.written.find(c.tag);
            w != s.written.end() && static_cast<std::size_t>(c.position) < w->second.size()) {
            d = w->second[static_cast<std::size_t>(c.position)];
        }
        if (!d && c.position < s.position) {
            d = s.digests[static_cast<std::size_t>(c.position)];
        }
        if (!d) {
            fail("the row of " + cell_name(c) + " is missing");
        }
        auto& digest = found[static_cast<std::size_t>(c.position)];
        if (digest && *digest != *d) {
            fail("the row of " + cell_name(c) + " disagrees with the other rows of its position");
        }
        digest = d;
    }
    std::vector<std::uint64_t> digests(static_cast<std::size_t>(R));
    for (std::int64_t q = 0; q < R; ++q) {
        const auto& d = found[static_cast<std::size_t>(q)];
        if (!d) {
            fail("position " + std::to_string(q) + "'s rows are missing");
        }
        digests[static_cast<std::size_t>(q)] = *d;
    }
    // The point's cells, or (in place) the Session's own digests, agree with the rows.
    const std::vector<FakeCell> cells = KvPolicy::fake_point_cells(R, draft_length_ > 0);
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const FakeCell& c = cells[i];
        if (point.empty()) {
            if (c.position >= 0 &&
                s.digests[static_cast<std::size_t>(c.position)] != digests[static_cast<std::size_t>(c.position)]) {
                fail("the Session's own " + cell_name(c) + " disagrees with the rows");
            }
            continue;
        }
        const auto bytes = point.subspan(i * kRow, kRow);
        if (c.position < 0) {
            if (std::any_of(bytes.begin(), bytes.end(), [](std::byte b) { return b != std::byte{0}; })) {
                fail("the point's " + cell_name(c) + " is not zero");
            }
            continue;
        }
        const auto d = get_row(bytes, c.tag);
        if (!d || *d != digests[static_cast<std::size_t>(c.position)]) {
            fail("the point's " + cell_name(c) + (d ? " disagrees with the rows" : " is not a row"));
        }
    }
    const std::uint64_t after = next_step_;
    for (Sequence& other : seqs_) {  // a restore ends the last step for every Session (backend.hpp)
        other.has_row = false;
    }
    if (R == 0) {
        reset(session);
    } else {
        s.digests = std::move(digests);
        s.position = R;
        s.generated = 0;
        s.has_row = false;
        s.prompt_open = false;
        s.prompt_chunks = 0;
        s.write_pending = false;
        s.written.clear();
        s.verify_pending = false;
        s.verified = false;
        s.verify_accepted = 0;
        s.verify_ids.clear();
        s.verify_digests.clear();
        s.draft_window = 0;
        reach_.restored(session, R, !point.empty());
    }
    const std::lock_guard lock(mutex_);
    picks_[static_cast<std::size_t>(session)] = {};
    record_.restore_log.push_back({.session = session, .R = R, .in_place = point.empty(), .after_step = after});
}

Counters FakeBackend::counters() const {
    const std::lock_guard lock(mutex_);
    return counters_;
}

Picks FakeBackend::session_picks(std::int32_t session) const {
    (void)seq(session);
    const std::lock_guard lock(mutex_);
    return picks_[static_cast<std::size_t>(session)];
}

bool FakeBackend::save_profile() {
    const std::lock_guard lock(mutex_);
    ++record_.save_calls;
    if (profile_writes_) {
        ++record_.saves;
    }
    return true;
}

FakeRecord FakeBackend::record() const {
    const std::lock_guard lock(mutex_);
    return record_;
}

void FakeBackend::release_hang() {
    {
        const std::lock_guard lock(mutex_);
        hang_released_ = true;
    }
    hang_cv_.notify_all();
}

std::unique_ptr<Backend> make_fake_backend(const Config& config, Notices& notices) {
    return std::make_unique<FakeBackend>(config, notices);
}

}  // namespace ttiom::engine
