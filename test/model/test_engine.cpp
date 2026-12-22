// SPDX-License-Identifier: Apache-2.0

// RUNTIME/ENGINE: the engine on Qwen's portable GGUF ($TTIOM_MODEL). engine: build/ttiom through Subprocess
// (test/engine's spawn_engine), one 32-token greedy request at Qwen's defaults; the protocol, the startup lines and
// a decode step's transfer counts. engine_repro: ttiom-eval repro's method in process (support/engine_run.hpp;
// build/ttiom emits no logits): Reproducible Mode, two generates on engine A and one on a fresh engine B, the ids
// and the 16 fixed ids' score logits bitwise equal. Run: see the entries' registrations (CMakeLists.txt).

#include <doctest/doctest.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "support/engine_run.hpp"
#include "moe_step_kit.hpp"
#include "support/forward_backend.hpp"
#include "support/model_run.hpp"
#include "support/passage.hpp"
#include "temp_dir.hpp"
#include "test_paths.hpp"
#include "ttiom/chat/chat.hpp"
#include "ttiom/chat/format.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/placement/usage_profile.hpp"

using nlohmann::json;
namespace eng = ttiom::test::engine;
namespace q = ttiom::test::qwen4;

namespace {

void check_no_failure(const eng::EngineRun& r) {
    CHECK(r.of("error").empty());
    CHECK(r.of("fatal").empty());
    for (const auto& j : r.err) {
        CHECK_MESSAGE(j.value("code", "") != "startup_failed", j.dump());
    }
}

// The diags of `r` with key `key` (and, for a per-phase diag, `phase`).
std::vector<json> diags(const eng::EngineRun& r, const char* key, const char* phase = nullptr) {
    std::vector<json> d;
    for (const json& j : r.of("diag")) {
        if (j.contains(key) && (phase == nullptr || j.at(key).value("phase", "") == phase)) {
            d.push_back(j.at(key));
        }
    }
    return d;
}

// The engine's run, below qwen4_engine's ctest TIMEOUT (130 s), so a hang reports its own message and keeps the
// run dir.
constexpr auto kEngineDeadline = std::chrono::seconds(120);

// After Decode windows, hides counters()/session_picks() from the engine so the Fast-path picks of a decode step stay
// pending until DeviceBackend::save_profile() drains them (the request-end save is their first consumer).
class SaveProfileProbe final : public eng::ForwardBackend {
public:
    explicit SaveProfileProbe(ttiom::engine::Backend& inner) : eng::ForwardBackend(inner), inner_ref_(inner) {}

    void load_initial_experts(bool /*wait*/) override {
        // Non-reproducible runs start the initial load asynchronously after `ready`; block so every expert is mapped
        // before the request's decode steps and all layers are Fast-path eligible (profile stays writable).
        ForwardBackend::load_initial_experts(true);
    }
    void window(std::span<const ttiom::engine::Part> parts) override {
        ForwardBackend::window(parts);
        for (const ttiom::engine::Part& p : parts) {
            if (p.kind == ttiom::engine::PartKind::decode) {
                suppress_ = true;
            }
        }
    }
    ttiom::engine::Counters counters() const override {
        if (suppress_) {
            return last_counters_;
        }
        last_counters_ = inner_ref_.counters();
        return last_counters_;
    }
    ttiom::engine::Picks session_picks(std::int32_t session) const override {
        if (suppress_) {
            return last_picks_;
        }
        last_picks_ = inner_ref_.session_picks(session);
        return last_picks_;
    }
    bool save_profile() override {
        suppress_ = false;
        return inner_ref_.save_profile();
    }
    void release() { suppress_ = false; }
    ttiom::engine::Backend& inner_ref() { return inner_ref_; }

private:
    ttiom::engine::Backend& inner_ref_;
    mutable bool suppress_ = false;
    mutable ttiom::engine::Counters last_counters_{};
    mutable ttiom::engine::Picks last_picks_{0, 0};
};

}  // namespace

TEST_CASE("engine") {
    const std::filesystem::path model = eng::model_or_skip("TTIOM_MODEL");
    const auto t0 = std::filesystem::file_time_type::clock::now();
    const eng::KeptRunDir kept("qwen4-engine");
    const json request{
        {"type", "generate"},
        {"id", "p"},
        {"text", "The capital of France is"},
        {"max_tokens", 32},
        {"temperature", 0},
        {"ignore_eos", true}};
    const eng::EngineRun r = eng::spawn_engine(
        {"--model",
         model.string(),
         "--set",
         "memory.cap_mib=131072",
         "--set",
         "moe.host_fill=false",
         "--set",
         "moe.fast_path=false"},
        {request},
        kept.dir,
        kEngineDeadline);
    CHECK(r.exit_code == 0);
    check_no_failure(r);
    for (const std::string& p : r.strict_problems) {
        FAIL_CHECK(p);
    }

    const auto configs = r.of("config");
    REQUIRE(configs.size() == 1);
    CHECK(configs[0].at("hardware").at("model") == "qwen4");
    CHECK(diags(r, "usage_profile").empty());  // the directory's shipped profile loaded: no fallback, no diag

    const auto ledger = r.of("memory_ledger");
    REQUIRE(ledger.size() == 1);
    for (const json& e : ledger[0].at("entries")) {
        MESSAGE("memory_ledger ", e.at("name").get<std::string>(), ": ", e.at("bytes").get<std::uint64_t>(), " B");
    }
    const std::int64_t chunk = configs[0].at("config").at("prefill.chunk_tokens").get<std::int64_t>();
    MESSAGE("sweep_tokens ", ledger[0].at("sweep_tokens"), ", prefill.chunk_tokens ", chunk);
    CHECK(ledger[0].at("sweep_tokens").get<std::int64_t>() == chunk);  // ../plan.md deviation 1's premise

    const auto ready = r.of("ready");
    REQUIRE(ready.size() == 1);
    CHECK(ready[0].at("model") == "qwen4-35b-a3b");
    CHECK(ready[0].at("context_length") == 131072);
    MESSAGE("ready: cache_slots ", ready[0].at("cache_slots"), ", kv_mib ", ready[0].at("kv_mib"));

    const json f = r.final_of("p");
    REQUIRE(f.is_object());
    const std::string text = r.text("p");
    MESSAGE("\"", text, "\" in ", r.seconds, " s");
    CHECK(text.find("Paris") != std::string::npos);
    const auto completion = f.at("completion_tokens").get<std::uint64_t>();
    CHECK(completion == 32);
    const json& stats = f.at("stats");
    MESSAGE(
        "hot_picks ",
        stats.at("hot_picks"),
        ", host_picks ",
        stats.at("host_picks"),
        ", offline_picks ",
        stats.at("offline_picks"),
        ", decode_tok_s ",
        f.at("timings").at("decode_tok_s"));

    // A decode step: 2 x 40 + 1 replays, 40 L1 readbacks + T, at most 16 P + 1 E0 + 1 E + 40 x (2 L2 + 1 L3) writes;
    // the first sample's T counts in decode (docs/PERF.md § Breakdown).
    const json& dec = f.at("timings").at("breakdown").at("decode");
    MESSAGE("decode breakdown: ", dec.dump());
    const std::uint64_t steps = completion - 1;
    CHECK(dec.at("steps").get<std::uint64_t>() == steps);
    CHECK(dec.at("replays").get<std::uint64_t>() == 81 * steps);
    CHECK(dec.at("readbacks").get<std::uint64_t>() == (41 * steps) + 1);
    CHECK(dec.at("writes").get<std::uint64_t>() <= 138 * steps);
    const auto writes = diags(r, "perf_writes", "decode");
    REQUIRE(writes.size() == 1);
    const json& w = writes[0];
    MESSAGE("decode perf_writes: ", w.dump());
    CHECK(w.at("p").get<double>() <= 16);
    // E0 and E: one region a step, and one more on the first decode step: the zero region over the prompt tail's
    // rows of the same 32-row shape that turned into padding (dense::e0_regions, docs/architecture.md § 3.5).
    const auto total = [&](const char* c) { return std::llround(w.at(c).get<double>() * static_cast<double>(steps)); };
    CHECK(total("e0") == static_cast<long long>(steps) + 1);
    CHECK(total("e") == static_cast<long long>(steps) + 1);
    CHECK(w.at("l2").get<double>() <= 80);
    // L3: one region a layer, and on the first decode step one more in its first layer with Cold picks: the zero
    // region over the prefill's rows of the same shape (moe_step's write_cold_rows). With the shipped profile every
    // layer has Cold picks at nearly every step, so the extra region shows.
    CHECK(total("l3") <= (40 * static_cast<long long>(steps)) + 1);

    eng::check_unchanged_since(model.parent_path(), t0);
}

namespace {

constexpr std::int64_t kReproTokens = 256;
// The whole case's wait for finals, below qwen4_engine_repro's ctest TIMEOUT (450 s), so a hang reports its own
// message and the case's checks run.
constexpr auto kReproDeadline = std::chrono::seconds(400);

json passage_request(const std::string& id) {
    return {
        {"type", "generate"},
        {"id", id},
        {"text", eng::passage_text(TTIOM_SOURCE_DIR)},
        {"max_tokens", kReproTokens},
        {"temperature", 0},
        {"ignore_eos", true}};
}

struct Probe {
    std::int64_t position = -1;  // Session 0's, before the score
    std::vector<float> logits;
};

}  // namespace

TEST_CASE("engine_repro") {
    std::cout << std::unitbuf;
    const ttiom::engine::Config config = q::qwen4_engine_config(q::kReproSets);
    q::pin_step_thread(config);
    const auto deadline = std::chrono::steady_clock::now() + kReproDeadline;
    const auto probe = [](Probe& p) {
        return [&p](ttiom::engine::Backend& b) {
            p.position = b.position(0);
            const q::Ids ids = q::fixed_ids(b.codec());
            p.logits = q::score_logits(b, 0, ids);
        };
    };
    const auto generate = [&](q::Driver& d, const std::string& name, const std::string& id) {
        const auto t = std::chrono::steady_clock::now();
        d.send(passage_request(id));
        const auto left = std::chrono::duration_cast<std::chrono::seconds>(deadline - std::chrono::steady_clock::now());
        const bool done = d.wait_final(id, std::max(left, std::chrono::seconds(1)));
        CHECK_MESSAGE(done, "no final for " << id);
        std::cout << name << ": " << id << " "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() << " s\n";
        return done;
    };

    Probe pa, pb;
    const q::EngineRun a = q::run_engine(
        config,
        "engine A",
        [&](q::Driver& d) {
            if (generate(d, "engine A", "a1")) {
                generate(d, "engine A", "a2");
            }
        },
        probe(pa));
    REQUIRE(a.code == 0);
    const q::EngineRun b =
        q::run_engine(config, "engine B", [&](q::Driver& d) { generate(d, "engine B", "b1"); }, probe(pb));
    REQUIRE(b.code == 0);

    const std::vector<std::pair<const q::Lines*, std::string>> runs{{&a.out, "a1"}, {&a.out, "a2"}, {&b.out, "b1"}};
    std::vector<q::Ids> ids;
    for (const auto& [out, id] : runs) {
        CAPTURE(id);
        const json f = q::final_of(*out, id);
        REQUIRE(f.is_object());
        CHECK(f.at("reproducible") == true);
        CHECK(f.at("completion_tokens") == kReproTokens);
        ids.push_back(q::token_ids(*out, id));
        CHECK(ids.back().size() == static_cast<std::size_t>(kReproTokens));
    }
    const q::Ids first16(ids[0].begin(), ids[0].begin() + std::min<std::ptrdiff_t>(16, std::ssize(ids[0])));
    std::cout << "first 16 ids: " << json(first16).dump() << "\n";
    for (std::size_t k = 1; k < ids.size(); ++k) {
        CAPTURE(runs[k].second);
        const auto diff = std::mismatch(ids[0].begin(), ids[0].end(), ids[k].begin(), ids[k].end());
        CHECK_MESSAGE(ids[k] == ids[0], "first difference from a1 at index " << (diff.first - ids[0].begin()));
    }
    CHECK(pa.position == pb.position);
    REQUIRE(pa.logits.size() == pb.logits.size());
    CHECK(pa.logits.size() == 16 * static_cast<std::size_t>(248320));
    const bool same = std::memcmp(pa.logits.data(), pb.logits.data(), pa.logits.size() * sizeof(float)) == 0;
    CHECK(same);
    std::cout << "engine_repro: opens " << a.open_s << " / " << b.open_s << " s, runs " << a.run_s << " / " << b.run_s
              << " s, position " << pa.position << ", logits " << (same ? "bitwise" : "DIFFERENT") << "\n";
}

namespace {

// The whole case's wait for finals, below qwen4_engine_repro_tier's ctest TIMEOUT.
constexpr auto kTierDeadline = std::chrono::seconds(360);

json ready_of(const q::Lines& err) {
    for (const json& j : err) {
        if (j.value("type", "") == "ready") {
            return j;
        }
    }
    return nullptr;
}

}  // namespace

// QWEN-RUNS/REPRO: moe.reproducible_tier host runs every routed pick on the Cold Expert pool, so the Expert Cache's
// size does not change the output: engines at cache.budget_mib "auto" and 4,096 give the same 256 ids and bitwise
// equal score logits, with 0 Hot picks; a frozen engine at "auto" has Hot picks.
TEST_CASE("engine_repro_tier") {
    std::cout << std::unitbuf;
    std::vector<std::string> host_sets = q::kReproSets;
    host_sets.emplace_back("moe.reproducible_tier=host");
    std::vector<std::string> small_sets = host_sets;
    small_sets.emplace_back("cache.budget_mib=4096");
    const ttiom::engine::Config host_auto = q::qwen4_engine_config(host_sets);
    const ttiom::engine::Config host_small = q::qwen4_engine_config(small_sets);
    const ttiom::engine::Config frozen = q::qwen4_engine_config(q::kReproSets);
    q::pin_step_thread(host_auto);
    const auto deadline = std::chrono::steady_clock::now() + kTierDeadline;
    const auto probe = [](Probe& p) {
        return [&p](ttiom::engine::Backend& b) {
            p.position = b.position(0);
            const q::Ids ids = q::fixed_ids(b.codec());
            p.logits = q::score_logits(b, 0, ids);
        };
    };
    const auto generate = [&](q::Driver& d, const std::string& name, json request) {
        const std::string id = request.at("id");
        const auto t = std::chrono::steady_clock::now();
        d.send(request);
        const auto left = std::chrono::duration_cast<std::chrono::seconds>(deadline - std::chrono::steady_clock::now());
        const bool done = d.wait_final(id, std::max(left, std::chrono::seconds(1)));
        CHECK_MESSAGE(done, "no final for " << id);
        std::cout << name << ": " << id << " "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() << " s\n";
    };

    Probe p1, p2;
    const q::EngineRun h1 = q::run_engine(
        host_auto, "host auto", [&](q::Driver& d) { generate(d, "host auto", passage_request("h1")); }, probe(p1));
    REQUIRE(h1.code == 0);
    const q::EngineRun h2 = q::run_engine(
        host_small, "host 4096", [&](q::Driver& d) { generate(d, "host 4096", passage_request("h2")); }, probe(p2));
    REQUIRE(h2.code == 0);
    json short_request = passage_request("f");
    short_request["max_tokens"] = 16;
    const q::EngineRun f =
        q::run_engine(frozen, "frozen auto", [&](q::Driver& d) { generate(d, "frozen auto", short_request); });
    REQUIRE(f.code == 0);

    // The two host engines really differ in their Expert Cache.
    const json r1 = ready_of(h1.err), r2 = ready_of(h2.err);
    REQUIRE(r1.is_object());
    REQUIRE(r2.is_object());
    CHECK(r1.at("cache_slots") != r2.at("cache_slots"));

    std::vector<q::Ids> ids;
    std::vector<json> finals;
    for (const auto& [out, id] : {std::pair{&h1.out, "h1"}, std::pair{&h2.out, "h2"}}) {
        CAPTURE(id);
        const json fin = q::final_of(*out, id);
        REQUIRE(fin.is_object());
        CHECK(fin.at("reproducible") == true);
        CHECK(fin.at("completion_tokens") == kReproTokens);
        const json& s = fin.at("stats");
        CHECK(s.at("hot_picks") == 0);
        CHECK(s.at("routed_picks").get<std::uint64_t>() > 0);
        CHECK(
            s.at("host_picks").get<std::uint64_t>() + s.at("offline_picks").get<std::uint64_t>() ==
            s.at("routed_picks").get<std::uint64_t>());
        finals.push_back(fin);
        ids.push_back(q::token_ids(*out, id));
        CHECK(ids.back().size() == static_cast<std::size_t>(kReproTokens));
    }
    const auto diff = std::mismatch(ids[0].begin(), ids[0].end(), ids[1].begin(), ids[1].end());
    CHECK_MESSAGE(ids[1] == ids[0], "first difference at index " << (diff.first - ids[0].begin()));
    CHECK(p1.position == p2.position);
    REQUIRE(p1.logits.size() == p2.logits.size());
    CHECK(p1.logits.size() == 16 * static_cast<std::size_t>(248320));
    const bool same = std::memcmp(p1.logits.data(), p2.logits.data(), p1.logits.size() * sizeof(float)) == 0;
    CHECK(same);

    const json ff = q::final_of(f.out, "f");
    REQUIRE(ff.is_object());
    CHECK(ff.at("stats").at("hot_picks").get<std::uint64_t>() > 0);

    std::cout << "engine_repro_tier: cache_slots " << r1.at("cache_slots") << " / " << r2.at("cache_slots")
              << ", opens " << h1.open_s << " / " << h2.open_s << " / " << f.open_s << " s, runs " << h1.run_s << " / "
              << h2.run_s << " / " << f.run_s << " s, position " << p1.position << ", logits "
              << (same ? "bitwise" : "DIFFERENT") << ", frozen hot picks " << ff.at("stats").at("hot_picks") << "\n";
    for (std::size_t k = 0; k < finals.size(); ++k) {
        const json& t = finals[k].at("timings");
        const double tok_s = t.at("decode_tok_s").get<double>();
        std::cout << "engine_repro_tier: " << (k == 0 ? "h1" : "h2") << " host decode "
                  << (tok_s > 0 ? 1000.0 / tok_s : 0.0) << " ms/token, prefill " << t.at("prefill_ms")
                  << " ms, decode breakdown " << t.at("breakdown").at("decode").dump() << "\n";
    }
    std::cout << "engine_repro_tier: frozen decode " << 1000.0 / ff.at("timings").at("decode_tok_s").get<double>()
              << " ms/token\n";
}

// FAST-PATH engine counters (015-QW4-PERF/MOE/FAST-PATH): in-process engine at 8K with all 40 layers resident
// (cache_slots 10240) and moe.fast_path=true: every decode layer is Fast-path, decode readbacks are token readbacks
// only (steps + 1, 0 staging), and decode L2 writes are 0 per step.
TEST_CASE("engine_fast_path") {
    std::cout << std::unitbuf;
    const std::vector<std::string> sets = q::kReproSets;
    const ttiom::engine::Config config = q::qwen4_engine_config(sets);
    // Built before pin_step_thread() narrows this thread's affinity, as Config reads the process's CPUs there.
    const ttiom::test::TempDir tmp;
    const std::string trace_path = tmp.path("fast-path-save.trace");
    const std::string learned_path = tmp.path("fast-path-save.profile");
    const ttiom::engine::Config save_config = q::qwen4_engine_config(
        {"context_length=8192",
         "memory.cap_mib=32768",
         "moe.host_fill=false",
         "placement.trace=" + trace_path,
         "placement.profile.learned=" + learned_path});
    q::pin_step_thread(config);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
    const json request{
        {"type", "generate"},
        {"id", "fp"},
        {"text", "The capital of France is"},
        {"max_tokens", 17},
        {"temperature", 0},
        {"ignore_eos", true}};
    const q::EngineRun r = q::run_engine(config, "engine fast_path", [&](q::Driver& d) {
        d.send(request);
        const auto left = std::chrono::duration_cast<std::chrono::seconds>(deadline - std::chrono::steady_clock::now());
        CHECK_MESSAGE(d.wait_final("fp", std::max(left, std::chrono::seconds(1))), "no final for fp");
    });
    REQUIRE(r.code == 0);
    std::ostringstream config_event_stream;
    config.write_config_event(config_event_stream, 0.0);
    const json config_event = json::parse(config_event_stream.str());
    CHECK(config_event.at("config").at("moe.fast_path") == true);
    CHECK(config_event.at("source").at("moe.fast_path") == "default");
    const json ready = ready_of(r.err);
    REQUIRE(ready.is_object());
    CHECK(ready.at("cache_slots") == 10240);
    const json f = q::final_of(r.out, "fp");
    REQUIRE(f.is_object());
    CHECK(f.at("completion_tokens") == 17);
    const json& dec = f.at("timings").at("breakdown").at("decode");
    MESSAGE("decode breakdown: ", dec.dump());
    const auto steps = dec.at("steps").get<std::uint64_t>();
    CHECK(steps == 16);
    CHECK(dec.at("fast_layers").get<double>() == 40.0);
    CHECK(dec.at("fast_layers_min") == 40);
    CHECK(dec.at("readbacks") == steps + 1);
    json writes;
    for (const json& j : r.err) {
        if (j.value("type", "") == "diag" && j.contains("perf_writes") &&
            j.at("perf_writes").value("phase", "") == "decode") {
            writes = j.at("perf_writes");
        }
    }
    REQUIRE(writes.is_object());
    MESSAGE("decode perf_writes: ", writes.dump());
    CHECK(writes.at("l2").get<double>() == 0.0);

    // Request-end Usage Profile save (015-QW4-PERF/MOE/PICK-ACCOUNTING): with the probe hiding counters() and
    // session_picks() after Decode windows, DeviceBackend::save_profile() is the first consumer of the last decode
    // step's pending picks. Its drain must observe/count them, run the deferred zero-token Swap Tick, and flush the
    // trace before the learned profile is saved.
    {
        SaveProfileProbe* probe = nullptr;
        std::size_t fast_steps = 0, decode_ticks = 0, deferred_ticks = 0;
        std::uint64_t routed = 0, own_routed = 0, learned_sum = 0;
        int last_tick_phase = -1;
        std::uint32_t last_tick_tokens = 1;
        const json save_request{
            {"type", "generate"},
            {"id", "sp"},
            {"text", "The capital of France is"},
            {"max_tokens", 5},
            {"temperature", 0},
            {"ignore_eos", true}};
        const q::EngineRun sr = q::run_engine(
            save_config,
            "engine fast_path save_profile",
            [&](q::Driver& d) {
                d.send(save_request);
                const auto left =
                    std::chrono::duration_cast<std::chrono::seconds>(deadline - std::chrono::steady_clock::now());
                CHECK_MESSAGE(d.wait_final("sp", std::max(left, std::chrono::seconds(1))), "no final for sp");
            },
            [&](ttiom::engine::Backend& backend) {
                auto* p = dynamic_cast<SaveProfileProbe*>(&backend);
                REQUIRE(p != nullptr);
                p->release();
                const ttiom::engine::Counters c = p->inner_ref().counters();
                const ttiom::engine::Picks own = p->inner_ref().session_picks(0);
                routed = c.routed_picks;
                own_routed = own.routed_picks;
                CHECK(c.routed_picks > 0);
                CHECK(c.hot_picks > 0);
                CHECK(own_routed > 0);
                const ttiom::placement::UsageProfile profile = ttiom::placement::UsageProfile::load(
                    ttiom::placement::ProfileOptions{.shipped = learned_path, .read_only = true});
                for (std::uint16_t l = 0; l < profile.layers(); ++l) {
                    for (const std::uint64_t n : profile.counts(l)) {
                        learned_sum += n;
                    }
                }
                ttiom::placement::TraceReader reader(trace_path);
                while (auto rec = reader.next()) {
                    if (const auto* s = std::get_if<ttiom::placement::StepRecord>(&*rec)) {
                        if (s->phase == ttiom::placement::Phase::decode && s->tokens == 1) {
                            ++fast_steps;
                        }
                    } else if (const auto* t = std::get_if<ttiom::placement::TickRecord>(&*rec)) {
                        if (t->phase == ttiom::placement::Phase::decode) {
                            if (t->tokens == 0) {
                                ++deferred_ticks;
                            } else {
                                ++decode_ticks;
                            }
                        }
                        last_tick_phase = static_cast<int>(t->phase);
                        last_tick_tokens = t->tokens;
                    }
                }
            },
            [&](ttiom::engine::Backend& inner) {
                auto p = std::make_unique<SaveProfileProbe>(inner);
                probe = p.get();
                return p;
            });
        REQUIRE(sr.code == 0);
        REQUIRE(probe != nullptr);
        const json sf = q::final_of(sr.out, "sp");
        REQUIRE(sf.is_object());
        CHECK(sf.at("completion_tokens") == 5);
        const json& sdec = sf.at("timings").at("breakdown").at("decode");
        const auto ssteps = sdec.at("steps").get<std::uint64_t>();
        CHECK(ssteps >= 1);
        CHECK(sdec.at("fast_layers").get<double>() == 40.0);
        CHECK(routed == learned_sum);
        CHECK(own_routed > 0);
        CHECK(fast_steps == ssteps * 40);
        CHECK(decode_ticks == ssteps);
        CHECK(deferred_ticks == 1);
        CHECK(last_tick_phase == static_cast<int>(ttiom::placement::Phase::decode));
        CHECK(last_tick_tokens == 0);
    }
}

// QWEN-RUNS/PLACEMENT: all-Hot regression at 256k context, 1 Session, MXFP4, BFP8_b KV, every placement.* key and
// Usage Profile at its default; 8,192-token prompt and 64 decode steps (max_tokens 65) with zero Cold picks and
// cold_ms == 0 in every phase.
TEST_CASE("all_hot_256k") {
    const std::filesystem::path model = eng::model_or_skip("TTIOM_MODEL");
    const std::filesystem::path ids_path =
        std::filesystem::path(TTIOM_SOURCE_DIR) / "python/src/ttiom/eval/data/qwen4/speed-prompt.ids.json";
    std::ifstream ids_file(ids_path);
    REQUIRE_MESSAGE(ids_file.is_open(), "cannot open " << ids_path);
    const json ids_doc = json::parse(ids_file);
    const json& ids = ids_doc.at("ids");
    REQUIRE(ids.is_array());
    REQUIRE(ids.size() == 8192);

    const auto t0 = std::filesystem::file_time_type::clock::now();
    const eng::KeptRunDir kept("qwen4-all-hot-256k");
    const json request = {
        {"type", "generate"},
        {"id", "p"},
        {"tokens", ids},
        {"max_tokens", 65},
        {"temperature", 0},
        {"ignore_eos", true}};
    constexpr auto kAllHotDeadline = std::chrono::seconds(540);
    eng::RunHooks hooks;
    hooks.before_requests = [](ttiom::test::Subprocess& p) {
        const auto deadline = ttiom::test::Subprocess::Clock::now() + std::chrono::seconds(180);
        const auto line = p.wait_line(
            ttiom::test::Subprocess::Stream::err,
            [](const std::string& t) {
                const auto j = json::parse(t, nullptr, false);
                return j.is_object() && j.value("type", "") == "cache_loaded";
            },
            deadline);
        REQUIRE_MESSAGE(line.has_value(), "no cache_loaded before request");
    };
    const eng::EngineRun r = eng::spawn_engine(
        {"--model", model.string(), "--set", "context_length=262144"}, {request}, kept.dir, kAllHotDeadline, hooks);
    CHECK(r.exit_code == 0);
    check_no_failure(r);
    for (const std::string& p : r.strict_problems) {
        FAIL_CHECK(p);
    }

    const auto configs = r.of("config");
    REQUIRE(configs.size() == 1);
    CHECK(configs[0].at("hardware").at("model") == "qwen4");
    CHECK(configs[0].at("config").at("qwen4.kv_format") == "bfp8_b");
    for (const auto& [k, src] : configs[0].at("source").items()) {
        // spawn_engine redirects placement.profile.learned to a temp file so tests never touch the model dir.
        if (k.starts_with("placement.") && k != "placement.profile.learned") {
            CAPTURE(k);
            CHECK(src == "default");
        }
    }
    CHECK(diags(r, "usage_profile").empty());

    const auto ready = r.of("ready");
    REQUIRE(ready.size() == 1);
    CHECK(ready[0].at("context_length") == 262144);
    CHECK(ready[0].at("cache_slots") == 10240);

    const json f = r.final_of("p");
    REQUIRE(f.is_object());
    CHECK(f.at("completion_tokens") == 65);
    const json& stats = f.at("stats");
    CHECK(stats.at("routed_picks").get<std::uint64_t>() > 0);
    CHECK(stats.at("hot_picks") == stats.at("routed_picks"));
    CHECK(stats.at("host_picks") == 0);
    CHECK(stats.at("offline_picks") == 0);

    const json& bd = f.at("timings").at("breakdown");
    for (const char* phase : {"prefill", "decode", "score"}) {
        if (bd.contains(phase)) {
            CAPTURE(phase);
            CHECK(bd.at(phase).at("cold_ms").get<double>() == 0.0);
        }
    }
    MESSAGE(
        "all_hot_256k: cache_slots ",
        ready[0].at("cache_slots"),
        ", routed ",
        stats.at("routed_picks"),
        ", host ",
        stats.at("host_picks"),
        ", offline ",
        stats.at("offline_picks"),
        " in ",
        r.seconds,
        " s");

    eng::check_unchanged_since(model.parent_path(), t0);
}

namespace {

// The finals' waits of the drafter case, below qwen4_engine_drafter's ctest TIMEOUT.
constexpr auto kDrafterDeadline = std::chrono::seconds(240);
constexpr int kDrafterTokens = 64;
// 256 bfp8_b slots of the Drafter's gate, up and down (each 1,024 pages of 1,088 B: 512 x 2,048 / 1,024).
constexpr std::uint64_t kDrafterExpertBytes = 256ULL * 3 * 1024 * 1088;

std::size_t warnings(const q::Lines& err, const char* code) {
    return static_cast<std::size_t>(std::count_if(err.begin(), err.end(), [&](const json& j) {
        return j.value("type", "") == "warning" && j.value("code", "") == code;
    }));
}

std::vector<json> drafter_diags(const q::Lines& err) {
    std::vector<json> d;
    for (const json& j : err) {
        if (j.value("type", "") == "diag" && j.contains("drafter")) {
            d.push_back(j.at("drafter"));
        }
    }
    return d;
}

}  // namespace

// MTP-LOAD: --drafter loads Unsloth's MTP-only Drafter beside --model's Backbone without changing it: one no_drafter
// warning without it and one drafter diag with it; in Reproducible Mode at the same cache.budget_mib, the 64 greedy
// ids of passage.txt and the score logits of its ids [496, 512) after a 496-token prefill are bitwise equal with
// and without; with it at "auto" and the default context_length all 10,240 Backbone experts are still Hot.
TEST_CASE("drafter") {
    std::cout << std::unitbuf;
    const std::filesystem::path mtp =
        ttiom::test::require_path("TTIOM_QWEN4_UNSLOTH_DIR") / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf";
    const std::string drafter_set = "drafter=" + json(mtp.string()).dump();
    std::vector<std::string> base = q::kReproSets;
    base.emplace_back("cache.budget_mib=4096");
    std::vector<std::string> with = base;
    with.push_back(drafter_set);
    // Every config before the pin: it narrows the process's CPU mask, from which a config's CPU defaults come.
    const ttiom::engine::Config without_config = q::qwen4_engine_config(base);
    const ttiom::engine::Config with_config = q::qwen4_engine_config(with);
    const ttiom::engine::Config auto_config =
        q::qwen4_engine_config({"reproducible=true", "memory.cap_mib=32768", "moe.host_fill=false", drafter_set});
    q::pin_step_thread(without_config);
    const auto deadline = std::chrono::steady_clock::now() + kDrafterDeadline;

    struct Run {
        q::EngineRun run;
        bool has_drafter = false;
        std::vector<float> logits;
    };
    const auto run = [&](const ttiom::engine::Config& config, const char* name) {
        Run r;
        r.run = q::run_engine(
            config,
            name,
            [&](q::Driver& d) {
                d.send(
                    {{"type", "generate"},
                     {"id", "g"},
                     {"text", eng::passage_text(TTIOM_SOURCE_DIR)},
                     {"max_tokens", kDrafterTokens},
                     {"temperature", 0},
                     {"ignore_eos", true}});
                const auto left =
                    std::chrono::duration_cast<std::chrono::seconds>(deadline - std::chrono::steady_clock::now());
                CHECK_MESSAGE(d.wait_final("g", std::max(left, std::chrono::seconds(1))), name << ": no final");
            },
            [&](ttiom::engine::Backend& b) {
                r.has_drafter = b.has_drafter();
                const q::Ids body = b.codec().encode_plain(eng::passage_text(TTIOM_SOURCE_DIR));
                REQUIRE(body.size() >= 512);
                b.reset(0);
                b.prefill(0, std::span(body).first(496));
                r.logits = q::score_logits(b, 0, std::span(body).subspan(496, 16));
            });
        return r;
    };

    const Run without = run(without_config, "without --drafter");
    REQUIRE(without.run.code == 0);
    CHECK_FALSE(without.has_drafter);
    CHECK(warnings(without.run.err, "no_drafter") == 0);
    CHECK(drafter_diags(without.run.err).empty());

    const Run drafter = run(with_config, "with --drafter");
    REQUIRE(drafter.run.code == 0);
    CHECK(drafter.has_drafter);
    CHECK(warnings(drafter.run.err, "no_drafter") == 0);
    const std::vector<json> d = drafter_diags(drafter.run.err);
    REQUIRE(d.size() == 1);
    MESSAGE("drafter diag: ", d[0].dump());
    CHECK(d[0].at("source") == mtp.string());
    CHECK(d[0].at("layer") == 40);
    CHECK(d[0].at("form") == "bfp8_b");
    CHECK(d[0].at("expert_bytes") == kDrafterExpertBytes);
    CHECK(d[0].at("dense_bytes").get<std::uint64_t>() > 0);

    const q::Ids a = q::token_ids(without.run.out, "g");
    const q::Ids b = q::token_ids(drafter.run.out, "g");
    CHECK(a.size() == static_cast<std::size_t>(kDrafterTokens));
    CHECK(a == b);
    REQUIRE(without.logits.size() == 16 * static_cast<std::size_t>(248320));
    REQUIRE(drafter.logits.size() == without.logits.size());
    CHECK(std::memcmp(without.logits.data(), drafter.logits.data(), without.logits.size() * sizeof(float)) == 0);

    // "auto" at the default context_length: the Drafter's slots leave the 10,240 Backbone experts Hot.
    const q::EngineRun all_hot = q::run_engine(auto_config, "with --drafter, auto", [](q::Driver&) {});
    REQUIRE(all_hot.code == 0);
    std::vector<json> loaded;
    for (const json& j : all_hot.err) {
        if (j.value("type", "") == "cache_loaded") {
            loaded.push_back(j);
        }
    }
    REQUIRE(loaded.size() == 1);
    MESSAGE("cache_loaded: ", loaded[0].dump());
    CHECK(loaded[0].at("experts") == 10240);
    CHECK(loaded[0].at("failed") == 0);
    std::cout << "drafter: opens " << without.run.open_s << " / " << drafter.run.open_s << " / " << all_hot.open_s
              << " s, runs " << without.run.run_s << " / " << drafter.run.run_s << " / " << all_hot.run_s << " s\n";
}

namespace {

constexpr std::int64_t kSpecTokens = 256;
constexpr auto kSpecDeadline = std::chrono::seconds(900);

struct ScopedAffinity {
    cpu_set_t saved{};
    bool ok = false;
    ScopedAffinity() {
        CPU_ZERO(&saved);
        ok = sched_getaffinity(0, sizeof(saved), &saved) == 0;
    }
    ~ScopedAffinity() {
        if (ok) {
            (void)sched_setaffinity(0, sizeof(saved), &saved);
        }
    }
    ScopedAffinity(const ScopedAffinity&) = delete;
    ScopedAffinity& operator=(const ScopedAffinity&) = delete;
};

std::filesystem::path mtp_drafter_path() {
    return ttiom::test::require_path("TTIOM_QWEN4_UNSLOTH_DIR") / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf";
}

std::vector<std::string> spec_prompts() {
    return {
        eng::passage_text(TTIOM_SOURCE_DIR),
        "Explain the difference between a process and a thread in an operating system, covering memory spaces, "
        "scheduling, and synchronization.",
        "Write a short Python function that merges two sorted lists of integers into a single sorted list without "
        "using built-in sort, and explain its time complexity.",
        "Summarize the causes and major milestones of the Age of Exploration in the fifteenth and sixteenth "
        "centuries."};
}

json make_spec_request(
    const std::string& id,
    const std::string& text,
    double temperature,
    std::optional<double> top_p = std::nullopt,
    std::optional<double> presence_penalty = std::nullopt,
    std::optional<std::uint64_t> seed = std::nullopt) {
    json req{
        {"type", "generate"},
        {"id", id},
        {"text", text},
        {"max_tokens", kSpecTokens},
        {"temperature", temperature},
        {"ignore_eos", true}};
    if (top_p) {
        req["top_p"] = *top_p;
    }
    if (presence_penalty) {
        req["presence_penalty"] = *presence_penalty;
    }
    if (seed) {
        req["seed"] = *seed;
    }
    return req;
}

json parts_to_json(const ttiom::protocol::Parts& parts) {
    json arr = json::array();
    for (const auto& item : parts.parts) {
        if (const auto* s = std::get_if<std::string>(&item)) {
            arr.push_back(*s);
        } else {
            arr.push_back({{"special", std::get<ttiom::protocol::Special>(item).name}});
        }
    }
    return arr;
}

// Compute the top-2 logit margin at the divergence row using a score request on a --spec 0 engine.
double divergence_top2_margin(
    const ttiom::engine::Config& spec0_config, const json& orig_request, const q::Ids& spec0_ids, std::size_t div_idx) {
    double margin = 1e9;
    const q::EngineRun r = q::run_engine(spec0_config, "score-margin", [&](q::Driver& d) {
        CHECK(d.wait_err("cache_loaded", std::chrono::seconds(180)));
        q::Ids prefix;
        if (orig_request.contains("text")) {
            prefix = d.codec.encode_plain(orig_request.at("text").get<std::string>());
        } else {
            const json& parts = orig_request.at("parts");
            for (const json& item : parts) {
                if (item.is_string()) {
                    const q::Ids chunk = d.codec.encode_plain(item.get<std::string>());
                    prefix.insert(prefix.end(), chunk.begin(), chunk.end());
                } else {
                    const auto sp = d.codec.special(item.at("special").get<std::string>());
                    REQUIRE(sp.has_value());
                    prefix.push_back(*sp);
                }
            }
        }
        prefix.insert(prefix.end(), spec0_ids.begin(), spec0_ids.begin() + static_cast<std::ptrdiff_t>(div_idx));
        const std::int64_t row_pos = static_cast<std::int64_t>(prefix.size()) - 1;
        prefix.push_back(spec0_ids[div_idx]);
        d.send({{"type", "score"}, {"id", "margin"}, {"tokens", prefix}, {"start", row_pos}});
        CHECK(d.wait_final("margin", std::chrono::seconds(120)));
    });
    REQUIRE(r.code == 0);
    for (const json& j : r.out) {
        if (j.value("type", "") == "score" && j.value("id", "") == "margin") {
            const json& top = j.at("top");
            if (top.size() >= 2) {
                margin = top[0][1].get<double>() - top[1][1].get<double>();
            }
        }
    }
    return margin;
}

void check_ids_or_margin(
    const std::string& label,
    const ttiom::engine::Config& spec0_config,
    const json& orig_request,
    const q::Ids& spec0_ids,
    const q::Ids& spec3_ids) {
    REQUIRE(spec0_ids.size() == spec3_ids.size());
    if (spec0_ids == spec3_ids) {
        std::cout << label << ": exact match (" << spec0_ids.size() << " tokens)\n";
        return;
    }
    const auto diff = std::mismatch(spec0_ids.begin(), spec0_ids.end(), spec3_ids.begin(), spec3_ids.end());
    const auto idx = static_cast<std::size_t>(diff.first - spec0_ids.begin());
    const double margin = divergence_top2_margin(spec0_config, orig_request, spec0_ids, idx);
    std::cout << label << ": first divergence at index " << idx << " (spec0=" << *diff.first
              << " spec3=" << *diff.second << "), top-2 margin=" << margin << "\n";
    CHECK_MESSAGE(margin < 1e-3, label << " divergence at " << idx << " margin " << margin);
}

}  // namespace

TEST_SUITE("spec") {
    TEST_CASE("spec_repro") {
        const ScopedAffinity restore_affinity;
        std::cout << std::unitbuf;
        const std::string drafter_set = "drafter=" + json(mtp_drafter_path().string()).dump();
        const auto prompts = spec_prompts();

        const auto make_cfg = [&](int sessions, int spec) {
            std::vector<std::string> sets = q::kReproSets;
            sets.push_back(drafter_set);
            sets.push_back("sessions=" + std::to_string(sessions));
            sets.push_back("spec=" + std::to_string(spec));
            return q::qwen4_engine_config(sets);
        };
        const ttiom::engine::Config cfg1_0 = make_cfg(1, 0);
        const ttiom::engine::Config cfg1_3 = make_cfg(1, 3);
        CHECK(cfg1_3.get_int("qwen4.drafter.head_vocab") == 98304);
        const ttiom::engine::Config cfg4_0 = make_cfg(4, 0);
        const ttiom::engine::Config cfg4_3 = make_cfg(4, 3);
        q::pin_step_thread(cfg1_0);

        struct SessionProbe {
            std::int64_t position = -1;
            std::vector<float> logits;
        };
        const auto run_repro = [&](const ttiom::engine::Config& cfg,
                                   const char* name,
                                   int sessions,
                                   std::vector<SessionProbe>& probes) {
            probes.assign(static_cast<std::size_t>(sessions), {});
            return q::run_engine(
                cfg,
                name,
                [&](q::Driver& d) {
                    const auto deadline = std::chrono::steady_clock::now() + kSpecDeadline;
                    for (int s = 0; s < sessions; ++s) {
                        d.send(make_spec_request("r" + std::to_string(s), prompts[static_cast<std::size_t>(s)], 0.0));
                    }
                    for (int s = 0; s < sessions; ++s) {
                        const auto left = std::chrono::duration_cast<std::chrono::seconds>(
                            deadline - std::chrono::steady_clock::now());
                        CHECK(d.wait_final("r" + std::to_string(s), std::max(left, std::chrono::seconds(1))));
                    }
                },
                [&](ttiom::engine::Backend& b) {
                    const q::Ids ids = q::fixed_ids(b.codec());
                    for (int s = 0; s < sessions; ++s) {
                        probes[static_cast<std::size_t>(s)].position = b.position(s);
                        probes[static_cast<std::size_t>(s)].logits = q::score_logits(b, s, ids);
                    }
                });
        };

        // sessions = 1
        std::vector<SessionProbe> p1_0, p1_3;
        const q::EngineRun r1_0 = run_repro(cfg1_0, "repro s1 spec0", 1, p1_0);
        REQUIRE(r1_0.code == 0);
        const q::EngineRun r1_3 = run_repro(cfg1_3, "repro s1 spec3", 1, p1_3);
        REQUIRE(r1_3.code == 0);

        const q::Ids ids1_0 = q::token_ids(r1_0.out, "r0");
        const q::Ids ids1_3 = q::token_ids(r1_3.out, "r0");
        CHECK(ids1_0.size() == static_cast<std::size_t>(kSpecTokens));
        CHECK(ids1_3 == ids1_0);
        CHECK(p1_3[0].position == p1_0[0].position);
        REQUIRE(p1_3[0].logits.size() == p1_0[0].logits.size());
        CHECK(std::memcmp(p1_3[0].logits.data(), p1_0[0].logits.data(), p1_0[0].logits.size() * sizeof(float)) == 0);

        const json f1_0 = q::final_of(r1_0.out, "r0");
        const json f1_3 = q::final_of(r1_3.out, "r0");
        REQUIRE(f1_0.is_object());
        REQUIRE(f1_3.is_object());
        const json& sp0 = f1_0.at("stats").at("spec");
        const json& sp3 = f1_3.at("stats").at("spec");
        CHECK(sp0.at("windows").get<std::uint64_t>() == 0);
        CHECK(sp3.at("windows").get<std::uint64_t>() > 0);
        CHECK(sp3.at("drafted").get<std::uint64_t>() > 0);
        CHECK(sp3.at("mean_accepted_length").get<double>() >= 1.5);
        const json& dec0 = f1_0.at("timings").at("breakdown").at("decode");
        const json& dec3 = f1_3.at("timings").at("breakdown").at("decode");
        CHECK(dec0.at("drafter_ms").get<double>() == 0.0);
        CHECK(dec0.at("verify_ms").get<double>() == 0.0);
        CHECK(dec3.at("drafter_ms").get<double>() > 0.0);
        CHECK(dec3.at("verify_ms").get<double>() > 0.0);
        std::cout << "spec_repro s1: windows=" << sp3.at("windows") << " drafted=" << sp3.at("drafted")
                  << " mean_accepted_length=" << sp3.at("mean_accepted_length")
                  << " drafter_ms=" << dec3.at("drafter_ms") << " verify_ms=" << dec3.at("verify_ms") << "\n";

        // sessions = 4
        std::vector<SessionProbe> p4_0, p4_3;
        const q::EngineRun r4_0 = run_repro(cfg4_0, "repro s4 spec0", 4, p4_0);
        REQUIRE(r4_0.code == 0);
        const q::EngineRun r4_3 = run_repro(cfg4_3, "repro s4 spec3", 4, p4_3);
        REQUIRE(r4_3.code == 0);

        for (int s = 0; s < 4; ++s) {
            const std::string id = "r" + std::to_string(s);
            CAPTURE(id);
            const q::Ids a = q::token_ids(r4_0.out, id);
            const q::Ids b = q::token_ids(r4_3.out, id);
            CHECK(a.size() == static_cast<std::size_t>(kSpecTokens));
            CHECK(b == a);
            CHECK(p4_3[static_cast<std::size_t>(s)].position == p4_0[static_cast<std::size_t>(s)].position);
            REQUIRE(p4_3[static_cast<std::size_t>(s)].logits.size() == p4_0[static_cast<std::size_t>(s)].logits.size());
            CHECK(
                std::memcmp(
                    p4_3[static_cast<std::size_t>(s)].logits.data(),
                    p4_0[static_cast<std::size_t>(s)].logits.data(),
                    p4_0[static_cast<std::size_t>(s)].logits.size() * sizeof(float)) == 0);
        }
    }

    TEST_CASE("spec_sampling") {
        const ScopedAffinity restore_affinity;
        std::cout << std::unitbuf;
        const std::string drafter_set = "drafter=" + json(mtp_drafter_path().string()).dump();
        const auto prompts = spec_prompts();

        const auto make_cfg = [&](int sessions, int spec) {
            return q::qwen4_engine_config(
                {"context_length=8192",
                 "memory.cap_mib=32768",
                 "moe.host_fill=false",
                 drafter_set,
                 "sessions=" + std::to_string(sessions),
                 "spec=" + std::to_string(spec)});
        };
        const ttiom::engine::Config cfg1_0 = make_cfg(1, 0);
        const ttiom::engine::Config cfg1_3 = make_cfg(1, 3);
        CHECK(cfg1_3.get_int("qwen4.drafter.head_vocab") == 98304);
        const ttiom::engine::Config cfg4_0 = make_cfg(4, 0);
        const ttiom::engine::Config cfg4_3 = make_cfg(4, 3);
        q::pin_step_thread(cfg1_0);

        // sessions = 1: greedy, seed 1, seed 2
        const std::vector<json> reqs1{
            make_spec_request("g", prompts[0], 0.0),
            make_spec_request("s1", prompts[0], 1.0, 0.95, 1.5, 1),
            make_spec_request("s2", prompts[0], 1.0, 0.95, 1.5, 2)};
        const auto run_seq = [&](const ttiom::engine::Config& cfg, const char* name, const std::vector<json>& reqs) {
            return q::run_engine(cfg, name, [&](q::Driver& d) {
                CHECK(d.wait_err("cache_loaded", std::chrono::seconds(180)));
                const auto deadline = std::chrono::steady_clock::now() + kSpecDeadline;
                for (const json& req : reqs) {
                    d.send(req);
                    const auto left =
                        std::chrono::duration_cast<std::chrono::seconds>(deadline - std::chrono::steady_clock::now());
                    CHECK(d.wait_final(req.at("id").get<std::string>(), std::max(left, std::chrono::seconds(1))));
                }
            });
        };
        const q::EngineRun r1_0 = run_seq(cfg1_0, "sampling s1 spec0", reqs1);
        REQUIRE(r1_0.code == 0);
        const q::EngineRun r1_3 = run_seq(cfg1_3, "sampling s1 spec3", reqs1);
        REQUIRE(r1_3.code == 0);
        for (const json& req : reqs1) {
            const std::string id = req.at("id");
            check_ids_or_margin("s1/" + id, cfg1_0, req, q::token_ids(r1_0.out, id), q::token_ids(r1_3.out, id));
        }

        // sessions = 4: 4 prompts at once for greedy, then seed 1, then seed 2
        struct Wave {
            std::string tag;
            std::vector<json> reqs;
        };
        std::vector<Wave> waves;
        {
            Wave g{"g", {}}, s1{"s1", {}}, s2{"s2", {}};
            for (int i = 0; i < 4; ++i) {
                const auto ui = static_cast<std::size_t>(i);
                g.reqs.push_back(make_spec_request("g_" + std::to_string(i), prompts[ui], 0.0));
                s1.reqs.push_back(make_spec_request("s1_" + std::to_string(i), prompts[ui], 1.0, 0.95, 1.5, 1));
                s2.reqs.push_back(make_spec_request("s2_" + std::to_string(i), prompts[ui], 1.0, 0.95, 1.5, 2));
            }
            waves.push_back(std::move(g));
            waves.push_back(std::move(s1));
            waves.push_back(std::move(s2));
        }
        const auto run_waves = [&](const ttiom::engine::Config& cfg, const char* name) {
            return q::run_engine(cfg, name, [&](q::Driver& d) {
                CHECK(d.wait_err("cache_loaded", std::chrono::seconds(180)));
                const auto deadline = std::chrono::steady_clock::now() + kSpecDeadline;
                for (const Wave& w : waves) {
                    for (const json& req : w.reqs) {
                        d.send(req);
                    }
                    for (const json& req : w.reqs) {
                        const auto left = std::chrono::duration_cast<std::chrono::seconds>(
                            deadline - std::chrono::steady_clock::now());
                        CHECK(d.wait_final(req.at("id").get<std::string>(), std::max(left, std::chrono::seconds(1))));
                    }
                }
            });
        };
        const q::EngineRun r4_0 = run_waves(cfg4_0, "sampling s4 spec0");
        REQUIRE(r4_0.code == 0);
        const q::EngineRun r4_3 = run_waves(cfg4_3, "sampling s4 spec3");
        REQUIRE(r4_3.code == 0);
        for (const Wave& w : waves) {
            for (const json& req : w.reqs) {
                const std::string id = req.at("id");
                check_ids_or_margin("s4/" + id, cfg1_0, req, q::token_ids(r4_0.out, id), q::token_ids(r4_3.out, id));
            }
        }
    }

    TEST_CASE("spec_grammar") {
        const ScopedAffinity restore_affinity;
        std::cout << std::unitbuf;
        const std::filesystem::path fixture_path =
            std::filesystem::path(TTIOM_SOURCE_DIR) / "python/src/ttiom/eval/data/constrained-speed-tool.json";
        std::ifstream f(fixture_path);
        REQUIRE_MESSAGE(f.is_open(), "cannot open " << fixture_path);
        const ttiom::chat::ordered_json doc = ttiom::chat::ordered_json::parse(f);

        ttiom::chat::Chat chat;
        for (const auto& m : doc.at("messages")) {
            ttiom::chat::Message msg;
            const std::string role = m.at("role").get<std::string>();
            msg.role = role == "system" ? ttiom::chat::Role::system : ttiom::chat::Role::user;
            msg.content.push_back({.text = m.at("content").get<std::string>()});
            chat.messages.push_back(std::move(msg));
        }
        chat.tools = doc.at("tools");
        chat.mode = ttiom::chat::Mode::thinking;
        chat.effort = ttiom::chat::Effort::low;
        chat.constrain_calls = true;
        const ttiom::chat::Rendered rendered = ttiom::chat::render(chat);
        ttiom::chat::OutputConstraint oc;
        oc.reasoning = true;
        oc.calls = ttiom::chat::OutputConstraint::Calls::optional;
        oc.tools = rendered.tools;
        const std::string gram = ttiom::chat::output_grammar(oc);

        const json req{
            {"type", "generate"},
            {"id", "tool"},
            {"parts", parts_to_json(std::get<ttiom::protocol::Parts>(rendered.prompt))},
            {"grammar", gram},
            {"max_tokens", kSpecTokens},
            {"temperature", 0},
            {"ignore_eos", false}};

        const std::string drafter_set = "drafter=" + json(mtp_drafter_path().string()).dump();
        const auto make_cfg = [&](int spec) {
            return q::qwen4_engine_config(
                {"context_length=8192",
                 "memory.cap_mib=32768",
                 "moe.host_fill=false",
                 drafter_set,
                 "spec=" + std::to_string(spec)});
        };
        const ttiom::engine::Config cfg0 = make_cfg(0);
        const ttiom::engine::Config cfg3 = make_cfg(3);
        q::pin_step_thread(cfg0);

        const q::EngineRun r0 = q::run_engine(cfg0, "grammar spec0", [&](q::Driver& d) {
            CHECK(d.wait_err("cache_loaded", std::chrono::seconds(180)));
            d.send(req);
            CHECK(d.wait_final("tool", kSpecDeadline));
        });
        REQUIRE(r0.code == 0);
        const q::Ids ids0 = q::token_ids(r0.out, "tool");

        q::Ids ids3_live;
        bool grammar_valid = false;
        const q::EngineRun r3 = q::run_engine(
            cfg3,
            "grammar spec3",
            [&](q::Driver& d) {
                CHECK(d.wait_err("cache_loaded", std::chrono::seconds(180)));
                d.send(req);
                CHECK(d.wait_final("tool", kSpecDeadline));
                ids3_live = q::token_ids(d.out(), "tool");
            },
            [&](ttiom::engine::Backend& b) {
                std::vector<ttiom::grammar::Token> vtoks;
                const std::int32_t nv = b.info().vocab;
                vtoks.reserve(static_cast<std::size_t>(nv));
                for (std::int32_t id = 0; id < nv; ++id) {
                    vtoks.push_back({.bytes = b.codec().token_bytes(id), .special = b.codec().is_special(id)});
                }
                const ttiom::grammar::Vocabulary vocab(vtoks, b.info().end_ids);
                const ttiom::grammar::Grammar compiled = ttiom::grammar::compile(gram, vocab);
                ttiom::grammar::Matcher matcher(compiled);
                grammar_valid = true;
                for (const std::int32_t id : ids3_live) {
                    const bool is_end =
                        std::find(b.info().end_ids.begin(), b.info().end_ids.end(), id) != b.info().end_ids.end();
                    if (is_end) {
                        break;
                    }
                    if (!matcher.accept(id)) {
                        grammar_valid = false;
                        break;
                    }
                }
            });
        REQUIRE(r3.code == 0);
        const q::Ids ids3 = q::token_ids(r3.out, "tool");
        CHECK(!ids3.empty());
        CHECK(grammar_valid);

        check_ids_or_margin("grammar", cfg0, req, ids0, ids3);

        const json f0 = q::final_of(r0.out, "tool");
        const json f3 = q::final_of(r3.out, "tool");
        REQUIRE(f0.is_object());
        REQUIRE(f3.is_object());
        const double mask0_per_tok =
            f0.at("timings").at("mask_ms").get<double>() / f0.at("completion_tokens").get<double>();
        const double mask3_per_tok =
            f3.at("timings").at("mask_ms").get<double>() / f3.at("completion_tokens").get<double>();
        std::cout << "spec_grammar: mask_ms/tok spec0=" << mask0_per_tok << " spec3=" << mask3_per_tok << " (tokens "
                  << f0.at("completion_tokens") << " / " << f3.at("completion_tokens") << ")\n";
        CHECK(mask3_per_tok <= mask0_per_tok);
    }

    TEST_CASE("spec_no_drafter") {
        const ScopedAffinity restore_affinity;
        std::cout << std::unitbuf;
        const auto prompts = spec_prompts();
        const auto make_cfg = [&](int spec) {
            std::vector<std::string> sets = q::kReproSets;
            sets.push_back("spec=" + std::to_string(spec));
            return q::qwen4_engine_config(sets);
        };
        const ttiom::engine::Config cfg0 = make_cfg(0);
        const ttiom::engine::Config cfg3 = make_cfg(3);
        q::pin_step_thread(cfg0);

        const auto run_one = [&](const ttiom::engine::Config& cfg, const char* name) {
            return q::run_engine(cfg, name, [&](q::Driver& d) {
                d.send(make_spec_request("g", prompts[0], 0.0));
                CHECK(d.wait_final("g", kSpecDeadline));
            });
        };
        const q::EngineRun r0 = run_one(cfg0, "no_drafter spec0");
        REQUIRE(r0.code == 0);
        const q::EngineRun r3 = run_one(cfg3, "no_drafter spec3");
        REQUIRE(r3.code == 0);

        CHECK(warnings(r0.err, "no_drafter") == 0);
        CHECK(warnings(r3.err, "no_drafter") == 1);
        const json ready3 = ready_of(r3.err);
        REQUIRE(ready3.is_object());
        CHECK(ready3.at("spec") == 0);
        const q::Ids ids0 = q::token_ids(r0.out, "g");
        const q::Ids ids3 = q::token_ids(r3.out, "g");
        CHECK(ids0.size() == static_cast<std::size_t>(kSpecTokens));
        CHECK(ids3 == ids0);
    }
}

namespace {

class BlockingSpecLoad final : public eng::ForwardBackend {
public:
    explicit BlockingSpecLoad(ttiom::engine::Backend& inner) : eng::ForwardBackend(inner) {}
    void load_initial_experts(bool) override { ForwardBackend::load_initial_experts(true); }
};

std::vector<std::uint64_t> spec_row40(const std::filesystem::path& uniform, const std::filesystem::path& learned) {
    const ttiom::placement::UsageProfile profile = ttiom::placement::UsageProfile::load(
        {.shipped = uniform,
         .learned = learned,
         .read_only = true,
         .layers = 40,
         .experts = 256,
         .k = 8,
         .drafter_layers = 1});
    const auto c = profile.counts(40);
    return {c.begin(), c.end()};
}

json decode_perf_writes(const q::Lines& err) {
    for (const json& j : err) {
        if (j.value("type", "") == "diag" && j.contains("perf_writes") &&
            j.at("perf_writes").value("phase", "") == "decode") {
            return j.at("perf_writes");
        }
    }
    return {};
}

}  // namespace

// DRAFTER-FAST: in-process --spec 3 greedy parity between moe.fast_path=false and true: 256 token ids equal,
// saved Usage Profile row 40 equal (8 picks per Drafter MoE row = 8 * stats.spec.drafted), Drafter diag present,
// decode perf_writes l2; and a sessions=2 multi-head spot check whose Drafter stays on the host path (no layer-40
// trace records) with equal token ids.
TEST_CASE("engine_spec_fast_path") {
    std::cout << std::unitbuf;
    const ScopedAffinity restore_affinity;
    const ttiom::test::TempDir tmp;
    const std::filesystem::path uniform =
        ttiom::test::moe::write_uniform_profile(tmp.path("spec-fast.shipped"), 40, 256, 8);
    const std::filesystem::path learned_off = tmp.path("spec-fast-off.learned");
    const std::filesystem::path learned_on = tmp.path("spec-fast-on.learned");
    const std::filesystem::path learned_2s_off = tmp.path("spec-fast-2s-off.learned");
    const std::filesystem::path learned_2s_on = tmp.path("spec-fast-2s-on.learned");
    const std::filesystem::path trace_2s = tmp.path("spec-fast-2s.trace");
    const std::filesystem::path trace_repro = tmp.path("spec-fast-repro.trace");
    const std::filesystem::path learned_repro = tmp.path("spec-fast-repro.learned");
    const std::string drafter_set = "drafter=" + json(mtp_drafter_path().string()).dump();

    const auto make_cfg =
        [&](bool fast, int sessions, const std::filesystem::path& learned, const std::filesystem::path& trace) {
            std::vector<std::string> sets{
                "context_length=8192",
                "memory.cap_mib=32768",
                "moe.host_fill=false",
                "placement.policy=static",
                "placement.profile.shipped=" + uniform.string(),
                "placement.profile.learned=" + learned.string(),
                "moe.fast_path=" + std::string(fast ? "true" : "false"),
                drafter_set,
                "spec=3",
                "sessions=" + std::to_string(sessions)};
            if (!trace.empty()) {
                sets.push_back("placement.trace=" + trace.string());
            }
            return q::qwen4_engine_config(sets);
        };
    const auto make_repro_cfg = [&](bool fast, const std::filesystem::path& trace) {
        std::vector<std::string> sets{
            "reproducible=true",
            "context_length=8192",
            "memory.cap_mib=32768",
            "moe.host_fill=false",
            "moe.reproducible_tier=host",
            "placement.profile.shipped=" + uniform.string(),
            "placement.profile.learned=" + learned_repro.string(),
            "moe.fast_path=" + std::string(fast ? "true" : "false"),
            drafter_set,
            "spec=3",
            "sessions=1"};
        if (!trace.empty()) {
            sets.push_back("placement.trace=" + trace.string());
        }
        return q::qwen4_engine_config(sets);
    };
    // Every config before pin_step_thread(): it narrows the CPU affinity the configs' defaults read.
    const ttiom::engine::Config off_cfg = make_cfg(false, 1, learned_off, {});
    const ttiom::engine::Config on_cfg = make_cfg(true, 1, learned_on, {});
    const ttiom::engine::Config off_2s_cfg = make_cfg(false, 2, learned_2s_off, {});
    const ttiom::engine::Config on_2s_cfg = make_cfg(true, 2, learned_2s_on, trace_2s);
    const ttiom::engine::Config repro_off_cfg = make_repro_cfg(false, {});
    const ttiom::engine::Config repro_on_cfg = make_repro_cfg(true, trace_repro);
    q::pin_step_thread(on_cfg);

    struct SpecRun {
        q::EngineRun run;
        std::vector<q::Ids> ids;
        std::vector<json> finals;
    };
    const auto run_spec = [&](const ttiom::engine::Config& cfg, const char* name, const std::vector<json>& reqs) {
        SpecRun out;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(500);
        out.run = q::run_engine(
            cfg,
            name,
            [&](q::Driver& d) {
                for (const json& req : reqs) {
                    d.send(req);
                }
                for (const json& req : reqs) {
                    const std::string id = req.at("id");
                    const auto left =
                        std::chrono::duration_cast<std::chrono::seconds>(deadline - std::chrono::steady_clock::now());
                    CHECK_MESSAGE(
                        d.wait_final(id, std::max(left, std::chrono::seconds(1))), name << ": no final for " << id);
                }
            },
            {},
            [](ttiom::engine::Backend& inner) { return std::make_unique<BlockingSpecLoad>(inner); });
        if (out.run.code == 0) {
            for (const json& req : reqs) {
                const std::string id = req.at("id");
                out.ids.push_back(q::token_ids(out.run.out, id));
                out.finals.push_back(q::final_of(out.run.out, id));
            }
        }
        return out;
    };

    const json req = make_spec_request("g", eng::passage_text(TTIOM_SOURCE_DIR), 0.0);
    const SpecRun off = run_spec(off_cfg, "spec fast_path off", {req});
    REQUIRE(off.run.code == 0);
    const SpecRun on = run_spec(on_cfg, "spec fast_path on", {req});
    REQUIRE(on.run.code == 0);

    REQUIRE(off.ids.size() == 1);
    REQUIRE(on.ids.size() == 1);
    REQUIRE(on.ids[0].size() == static_cast<std::size_t>(kSpecTokens));
    CHECK(on.ids[0] == off.ids[0]);
    CHECK(drafter_diags(on.run.err).size() == 1);
    CHECK(drafter_diags(off.run.err).size() == 1);

    std::ostringstream cfg_stream;
    on_cfg.write_config_event(cfg_stream, 0.0);
    const json cfg_event = json::parse(cfg_stream.str());
    CHECK(cfg_event.at("config").at("moe.fast_path") == true);

    const std::vector<std::uint64_t> row40_off = spec_row40(uniform, learned_off);
    const std::vector<std::uint64_t> row40_on = spec_row40(uniform, learned_on);
    CHECK(row40_on == row40_off);
    REQUIRE(on.finals[0].is_object());
    const std::uint64_t drafted = on.finals[0].at("stats").at("spec").at("drafted").get<std::uint64_t>();
    std::uint64_t row40_sum = 0;
    for (const std::uint64_t n : row40_on) {
        row40_sum += n;
    }
    MESSAGE("spec fast_path: drafted ", drafted, ", row40 sum ", row40_sum);
    CHECK(row40_sum == 8ULL * drafted);

    const json on_writes = decode_perf_writes(on.run.err);
    const json off_writes = decode_perf_writes(off.run.err);
    REQUIRE(on_writes.is_object());
    REQUIRE(off_writes.is_object());
    MESSAGE("fast spec decode perf_writes: ", on_writes.dump());
    MESSAGE("host spec decode perf_writes: ", off_writes.dump());
    // The shared Backbone Verify-window L2 writes are the same in both runs (not pinned to an absolute count);
    // fast_path=false adds the Drafter's host-routed L2 writes, so the fast run stays strictly below the host one.
    CHECK(on_writes.at("l2").get<double>() <= off_writes.at("l2").get<double>());
    CHECK(off_writes.at("l2").get<double>() > on_writes.at("l2").get<double>());

    // sessions=2 spot check: two concurrent requests force multi-head Drafter steps (host path).
    const json req0{
        {"type", "generate"},
        {"id", "m0"},
        {"text", "The capital of France is"},
        {"max_tokens", 24},
        {"temperature", 0},
        {"ignore_eos", true}};
    const json req1{
        {"type", "generate"},
        {"id", "m1"},
        {"text", "The capital of France is"},
        {"max_tokens", 24},
        {"temperature", 0},
        {"ignore_eos", true}};
    const SpecRun off_2s = run_spec(off_2s_cfg, "spec fast_path 2s off", {req0, req1});
    REQUIRE(off_2s.run.code == 0);
    const SpecRun on_2s = run_spec(on_2s_cfg, "spec fast_path 2s on", {req0, req1});
    REQUIRE(on_2s.run.code == 0);
    REQUIRE(off_2s.ids.size() == 2);
    REQUIRE(on_2s.ids.size() == 2);
    CHECK(on_2s.ids == off_2s.ids);
    std::size_t layer40_records = 0;
    {
        ttiom::placement::TraceReader reader(trace_2s);
        while (auto rec = reader.next()) {
            if (const auto* s = std::get_if<ttiom::placement::StepRecord>(&*rec)) {
                if (s->layer == 40) {
                    ++layer40_records;
                }
            }
        }
    }
    CHECK(layer40_records == 0);
    std::vector<std::uint64_t> row40_2s_off;
    std::vector<std::uint64_t> row40_2s_on;
    if (off_2s.run.code == 0 && on_2s.run.code == 0) {
        row40_2s_off = spec_row40(uniform, learned_2s_off);
        row40_2s_on = spec_row40(uniform, learned_2s_on);
        CHECK(row40_2s_on == row40_2s_off);
    }

    // moe.reproducible_tier=host forces the Drafter onto the host path even with moe.fast_path=true: all_cold gates
    // eligibility[40] off, so no layer-40 trace records appear and the greedy tokens match fast_path=false.
    const json repro_req{
        {"type", "generate"},
        {"id", "r"},
        {"text", "The capital of France is"},
        {"max_tokens", 16},
        {"temperature", 0},
        {"ignore_eos", true}};
    const SpecRun repro_off = run_spec(repro_off_cfg, "spec fast_path repro host off", {repro_req});
    REQUIRE(repro_off.run.code == 0);
    const SpecRun repro_on = run_spec(repro_on_cfg, "spec fast_path repro host on", {repro_req});
    REQUIRE(repro_on.run.code == 0);
    REQUIRE(repro_off.ids.size() == 1);
    REQUIRE(repro_on.ids.size() == 1);
    CHECK(repro_on.ids[0] == repro_off.ids[0]);
    std::size_t repro_layer40 = 0;
    {
        ttiom::placement::TraceReader reader(trace_repro);
        while (auto rec = reader.next()) {
            if (const auto* s = std::get_if<ttiom::placement::StepRecord>(&*rec)) {
                if (s->layer == 40) {
                    ++repro_layer40;
                }
            }
        }
    }
    CHECK(repro_layer40 == 0);
}
