// SPDX-License-Identifier: Apache-2.0

// RUNTIME/ENGINE: the engine on Qwen's portable GGUF ($TTIOM_MODEL). engine: build/ttiom through Subprocess
// (test/engine's spawn_engine), one 32-token greedy request at Qwen's defaults; the protocol, the startup lines and
// a decode step's transfer counts. engine_repro: ttiom-eval repro's method in process (support/engine_run.hpp;
// build/ttiom emits no logits): Reproducible Mode, two generates on engine A and one on a fresh engine B, the ids
// and the 16 fixed ids' score logits bitwise equal. Run: see the entries' registrations (CMakeLists.txt).

#include <doctest/doctest.h>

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
#include <string>
#include <utility>
#include <vector>

#include "support/engine_run.hpp"
#include "support/model_run.hpp"
#include "support/passage.hpp"
#include "test_paths.hpp"
#include "ttiom/engine/backend.hpp"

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
        {"--model", model.string(), "--set", "memory.cap_mib=131072", "--set", "moe.host_fill=false"},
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
    CHECK(warnings(without.run.err, "no_drafter") == 1);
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
