// SPDX-License-Identifier: Apache-2.0

// 007-QWEN4-35B/QWEN-STACK/RUNTIME/KEYS. Suite qwen4-config (host_qwen4_config, < 1 s, writes only temp manifests):
// qwen4.fp32's grammar and canonical form, its reader models::qwen4::fp32 tied to the registry, manifest defaults,
// and build/ttiom --print-config's exit 2.

#include <doctest/doctest.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "engine/support/strict.hpp"
#include "model/dense/head.hpp"
#include "model/dense/precision.hpp"
#include "model/dense/stage.hpp"
#include "model/fp32.hpp"
#include "model/model.hpp"
#include "support/subprocess.hpp"
#include "support/temp_dir.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/protocol/event.hpp"

namespace {

namespace qwen4 = ttiom::models::qwen4;
using nlohmann::json;
using ttiom::engine::Config;
using ttiom::engine::ConfigError;
using ttiom::engine::Source;
using ttiom::test::Subprocess;
using ttiom::test::TempDir;

constexpr const char* kParts[] = {"hc", "qsa", "indexer", "router"};

// A finished fake Qwen Config after the given --set values, without hardware rows (the machine's do not apply).
Config qwen_config(const std::vector<std::string>& sets) {
    static const std::vector<ttiom::engine::HardwareRow> no_rows;
    Config c(ttiom::engine::ConfigOptions{.fake = true, .hardware_rows = &no_rows});
    for (const auto& s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

json event_of(const Config& c) {
    std::ostringstream os;
    c.write_config_event(os, 0.0);
    return json::parse(os.str());
}

template <class F>
ConfigError error_of(F f) {
    try {
        f();
    } catch (const ConfigError& e) {
        return e;
    }
    FAIL("no ConfigError");
    return ConfigError("(none)", "(none)");
}

// The recipe's view of c: device_params' copy of its Model's keys.
ttiom::dense::Config dense_of(const Config& c) {
    ttiom::dense::Config d;
    d.fp32 = c.get_string("qwen4.fp32");
    d.kv_format = c.get_string("qwen4.kv_format");
    return d;
}

// The parts of subset `mask` (bit i: kParts[i]) in canonical order.
std::vector<std::string> parts_of(unsigned mask) {
    std::vector<std::string> out;
    for (unsigned i = 0; i < 4; ++i) {
        if ((mask & (1U << i)) != 0) {
            out.emplace_back(kParts[i]);
        }
    }
    return out;
}

std::string join(const std::vector<std::string>& parts) {
    std::string out;
    for (const auto& p : parts) {
        out += (out.empty() ? "" : ",") + p;
    }
    return out;
}

// A finished non-fake Config with a placeholder model path (check_gguf=false), after `sets`.
Config model_config(std::initializer_list<const char*> sets) {
    static const std::vector<ttiom::engine::HardwareRow> no_rows;
    Config c(ttiom::engine::ConfigOptions{.hardware_rows = &no_rows, .check_gguf = false});
    c.apply_model("/tmp/placeholder.gguf");
    for (const char* s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

// build/ttiom on `model` at memory.cap_mib=1024 (no case reaches the device), host_engine_startup's form, plus
// `sets`; its stderr lines parsed, each strict, warnings reader_uncalibrated dropped, and its exit code.
struct Startup {
    int exit_code = 0;
    std::vector<json> err{};
};

// The argv of one start; started together (each start costs ~0.3 s, most of it waiting), then collected.
std::vector<std::string> start_argv(const std::string& model, const std::vector<std::string>& sets) {
    std::vector<std::string> argv{
        TTIOM_BIN,
        "--model",
        model,
        "--set",
        "memory.cap_mib=1024",
        "--set",
        "memory.lock_host_variants=false",
        "--set",
        "placement.profile.read_only=true",
        "--set",
        "prefill.sweep_tokens=auto"};
    for (const auto& s : sets) {
        argv.emplace_back("--set");
        argv.push_back(s);
    }
    return argv;
}

Startup collect(Subprocess& p) {
    const Subprocess::Finished f = p.finish(Subprocess::Clock::now() + 3 * Subprocess::default_timeout());
    CHECK_FALSE(f.killed);
    CHECK(f.out.empty());
    Startup r{.exit_code = f.exit_code};
    for (const auto& l : f.err) {
        ttiom::test::engine::check_strict(l.text, ttiom::protocol::Stream::err);
        json j = json::parse(l.text);
        if (j.value("type", "") == "warning" && j.value("code", "") == "reader_uncalibrated") {
            continue;
        }
        r.err.push_back(std::move(j));
    }
    return r;
}

std::string env_dir(const char* name) {
    const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): read only
    REQUIRE(v != nullptr);
    return v;
}

}  // namespace

TEST_SUITE("qwen4-config") {
    TEST_CASE("qwen4.fp32: default hc,qsa,indexer,router (CEILING's Ceiling precision), source default") {
        const Config c = qwen_config({});
        CHECK(c.get_string("qwen4.fp32") == "hc,qsa,indexer,router");
        CHECK(c.source("qwen4.fp32") == Source::default_value);
        const json e = event_of(c);
        CHECK(e["config"]["qwen4.fp32"] == "hc,qsa,indexer,router");
        CHECK(e["source"]["qwen4.fp32"] == "default");
    }

    TEST_CASE("qwen4.fp32: all 16 subsets, in their own order and reversed, are stored in canonical order") {
        for (unsigned mask = 0; mask < 16; ++mask) {
            std::vector<std::string> parts = parts_of(mask);
            const std::string canonical = join(parts);
            std::vector<std::string> reversed(parts.rbegin(), parts.rend());
            for (const std::string& given : {canonical, join(reversed)}) {
                CAPTURE(given);
                const Config c = qwen_config({"qwen4.fp32=" + given});
                CHECK(c.get_string("qwen4.fp32") == canonical);
                CHECK(c.source("qwen4.fp32") == Source::set);
                const json e = event_of(c);
                CHECK(e["config"]["qwen4.fp32"] == canonical);
                CHECK(e["source"]["qwen4.fp32"] == "set");
            }
        }
    }

    TEST_CASE("qwen4.fp32: an empty value and \"\" are the empty set") {
        for (const char* set : {"qwen4.fp32=", "qwen4.fp32=\"\""}) {
            CAPTURE(set);
            const Config c = qwen_config({set});
            CHECK(c.get_string("qwen4.fp32").empty());
            CHECK(c.source("qwen4.fp32") == Source::set);
        }
    }

    TEST_CASE("qwen4.fp32: an unknown, empty or repeated part is a ConfigError naming the key and the four parts") {
        for (const char* value : {"bogus", "HC", "hc,", ",hc", "gdn", "hc,hc", "qsa,router,qsa"}) {
            CAPTURE(value);
            const ConfigError e = error_of([&] { (void)qwen_config({std::string("qwen4.fp32=") + value}); });
            CHECK(e.key() == "qwen4.fp32");
            CHECK(
                std::string(e.what()) ==
                "qwen4.fp32: must be a comma list of distinct parts of hc, qsa, indexer, router");
        }
    }

    TEST_CASE("qwen4.fp32: Reproducible Mode forces nothing on it") {
        const Config d = qwen_config({"reproducible=true"});
        CHECK(d.get_string("qwen4.fp32") == "hc,qsa,indexer,router");
        CHECK(d.source("qwen4.fp32") == Source::default_value);
        const Config s = qwen_config({"reproducible=true", "qwen4.fp32=router,qsa"});
        CHECK(s.get_string("qwen4.fp32") == "qsa,router");
        CHECK(s.source("qwen4.fp32") == Source::set);
    }

    TEST_CASE("fp32: an absent entry is the registry's default; each canonical value parses as itself") {
        const Config d = qwen_config({});
        CHECK(qwen4::fp32(ttiom::dense::Config{}) == qwen4::Precision::parse(d.get_string("qwen4.fp32")));
        CHECK(qwen4::fp32(ttiom::dense::Config{}) == qwen4::Precision{true, true, true, true});
        for (unsigned mask = 0; mask < 16; ++mask) {
            const std::string v = join(parts_of(mask));
            CAPTURE(v);
            CHECK(qwen4::fp32(dense_of(qwen_config({"qwen4.fp32=" + v}))) == qwen4::Precision::parse(v));
        }
        ttiom::dense::Config none;
        none.fp32.clear();
        CHECK(qwen4::fp32(none) == qwen4::Precision{});
    }

    TEST_CASE("fp32: a repeated or unknown part throws invalid_argument naming the key and the value") {
        for (const char* value : {"hc,hc", "fp8"}) {
            CAPTURE(value);
            ttiom::dense::Config d;
            d.fp32 = value;
            try {
                (void)qwen4::fp32(d);
                FAIL("no invalid_argument");
            } catch (const std::invalid_argument& e) {
                const std::string what = e.what();
                CHECK(what.find("qwen4.fp32") != std::string::npos);
                CHECK(what.find(value) != std::string::npos);
            }
        }
    }

    TEST_CASE("non-fake config defaults qwen4.fp32") {
        CHECK(event_of(model_config({}))["config"]["qwen4.fp32"] == "hc,qsa,indexer,router");
    }

    TEST_CASE("qwen4.drafter.hnorm: default flat, accepts per_stream, rejects others") {
        const Config d = qwen_config({});
        CHECK(d.get_string("qwen4.drafter.hnorm") == "flat");
        CHECK(d.source("qwen4.drafter.hnorm") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.drafter.hnorm"] == "flat");
        CHECK(de["source"]["qwen4.drafter.hnorm"] == "default");

        const Config ps = qwen_config({"qwen4.drafter.hnorm=per_stream"});
        CHECK(ps.get_string("qwen4.drafter.hnorm") == "per_stream");
        CHECK(ps.source("qwen4.drafter.hnorm") == Source::set);
        const json pse = event_of(ps);
        CHECK(pse["config"]["qwen4.drafter.hnorm"] == "per_stream");
        CHECK(pse["source"]["qwen4.drafter.hnorm"] == "set");

        for (const char* bad : {"", "FLAT", "stream", "bogus"}) {
            CAPTURE(bad);
            const ConfigError e = error_of([&] { (void)qwen_config({std::string("qwen4.drafter.hnorm=") + bad}); });
            CHECK(e.key() == "qwen4.drafter.hnorm");
            CHECK(std::string(e.what()).find("qwen4.drafter.hnorm") != std::string::npos);
        }

        CHECK(qwen4::parse_drafter_hnorm("flat") == qwen4::DrafterHnorm::flat);
        CHECK(qwen4::parse_drafter_hnorm("per_stream") == qwen4::DrafterHnorm::per_stream);
        CHECK(qwen4::parse_drafter_hnorm(ttiom::dense::Config{}.drafter_hnorm) == qwen4::DrafterHnorm::flat);
        try {
            (void)qwen4::parse_drafter_hnorm("bogus");
            FAIL("no invalid_argument");
        } catch (const std::invalid_argument& e) {
            const std::string what = e.what();
            CHECK(what.find("qwen4.drafter.hnorm") != std::string::npos);
            CHECK(what.find("bogus") != std::string::npos);
        }
    }

    TEST_CASE("qwen4.drafter.head_vocab: default 98304, accepts >= 0, rejects negative/non-int, chunk rounding") {
        const Config d = qwen_config({});
        CHECK(d.get_int("qwen4.drafter.head_vocab") == 98304);
        CHECK(d.source("qwen4.drafter.head_vocab") == Source::default_value);
        const json de = event_of(d);
        CHECK(de["config"]["qwen4.drafter.head_vocab"] == 98304);
        CHECK(de["source"]["qwen4.drafter.head_vocab"] == "default");

        for (const int n : {0, 65536, 98304}) {
            CAPTURE(n);
            const Config s = qwen_config({"qwen4.drafter.head_vocab=" + std::to_string(n)});
            CHECK(s.get_int("qwen4.drafter.head_vocab") == n);
            CHECK(s.source("qwen4.drafter.head_vocab") == Source::set);
            const json se = event_of(s);
            CHECK(se["config"]["qwen4.drafter.head_vocab"] == n);
            CHECK(se["source"]["qwen4.drafter.head_vocab"] == "set");
        }

        for (const char* bad : {"-1", "abc", "1.5"}) {
            CAPTURE(bad);
            const ConfigError e =
                error_of([&] { (void)qwen_config({std::string("qwen4.drafter.head_vocab=") + bad}); });
            CHECK(e.key() == "qwen4.drafter.head_vocab");
            CHECK(std::string(e.what()).find("qwen4.drafter.head_vocab") != std::string::npos);
        }

        CHECK(ttiom::dense::Config{}.drafter_head_vocab == 0);
        // 7 bf16 chunks of 35,840 ids each (248,320 vocab).
        CHECK(qwen4::drafter_head_chunks(0, 7, 35840) == 7);
        CHECK(qwen4::drafter_head_chunks(1, 7, 35840) == 1);
        CHECK(qwen4::drafter_head_chunks(35840, 7, 35840) == 1);
        CHECK(qwen4::drafter_head_chunks(35841, 7, 35840) == 2);
        CHECK(qwen4::drafter_head_chunks(65536, 7, 35840) == 2);
        CHECK(qwen4::drafter_head_chunks(98304, 7, 35840) == 3);
        CHECK(qwen4::drafter_head_chunks(248320, 7, 35840) == 7);
        CHECK(qwen4::drafter_head_chunks(500000, 7, 35840) == 7);
        CHECK_THROWS_AS((void)qwen4::drafter_head_chunks(-1, 7, 35840), std::invalid_argument);
        CHECK_THROWS_AS((void)qwen4::drafter_head_chunks(65536, 7, 0), std::invalid_argument);
    }

    TEST_CASE(
        "build/ttiom --print-config --fake-backend: a bad qwen4.fp32 or retired host.form is one fatal "
        "bad_config, exit 2") {
        // The last set names the key the message names.
        const std::vector<std::vector<std::string>> cases{
            {"qwen4.fp32=gdn"},
            {"qwen4.fp32=hc,hc"},
            {"qwen4.drafter.hnorm=bogus"},
            {"qwen4.drafter.head_vocab=-1"},
            {"host.form=q4"},
        };
        std::vector<std::unique_ptr<Subprocess>> runs;  // started together, then collected
        for (const auto& sets : cases) {
            std::vector<std::string> argv{TTIOM_BIN, "--print-config", "--fake-backend"};
            for (const auto& s : sets) {
                argv.emplace_back("--set");
                argv.push_back(s);
            }
            runs.push_back(std::make_unique<Subprocess>(argv));
            runs.back()->close_stdin();
        }
        for (std::size_t i = 0; i < cases.size(); ++i) {
            CAPTURE(cases[i].back());
            const Subprocess::Finished f = runs[i]->finish(Subprocess::Clock::now() + Subprocess::default_timeout());
            CHECK_FALSE(f.killed);
            CHECK(f.exit_code == 2);
            CHECK(f.out.empty());
            REQUIRE(f.err.size() == 1);
            ttiom::test::engine::check_strict(f.err[0].text, ttiom::protocol::Stream::err);
            const json fatal = json::parse(f.err[0].text);
            CHECK(fatal["type"] == "fatal");
            CHECK(fatal["code"] == "bad_config");
            const std::string key = cases[i].back().substr(0, cases[i].back().find('='));
            CHECK(fatal.value("message", "").find(key) != std::string::npos);
        }
    }
}

TEST_SUITE("qwen4-startup") {
    TEST_CASE("build/ttiom: an explicit missing shipped profile is startup_failed at step usage profile") {
        const TempDir tmp;
        const std::string missing = tmp.path("missing.shipped");
        const std::vector<const char*> envs{"TTIOM_MODEL"};
        std::vector<std::unique_ptr<Subprocess>> runs;
        for (const char* env : envs) {
            runs.push_back(
                std::make_unique<Subprocess>(start_argv(env_dir(env), {"placement.profile.shipped=" + missing})));
            runs.back()->close_stdin();
        }
        for (std::size_t i = 0; i < envs.size(); ++i) {
            CAPTURE(envs[i]);
            const Startup r = collect(*runs[i]);
            CHECK(r.exit_code == 3);
            REQUIRE_FALSE(r.err.empty());
            for (const json& j : r.err) {
                CHECK_FALSE(j.contains("usage_profile"));
                CHECK(j["type"] != "memory_ledger");
            }
            const json& fatal = r.err.back();
            CHECK(fatal["type"] == "fatal");
            CHECK(fatal["code"] == "startup_failed");
            const std::string message = fatal.value("message", "");
            CAPTURE(message);
            CHECK(message.rfind("usage profile: ", 0) == 0);
            CHECK(message.find(missing) != std::string::npos);
        }
    }

    TEST_CASE("build/ttiom: a shipped profile whose k is not the Model's is startup_failed naming both") {
        // The Model Directory's own profile with its k (header offset 28, docs/formats.md § Usage Profile) one more.
        const TempDir tmp;
        const std::vector<const char*> envs{"TTIOM_MODEL"};
        std::vector<std::string> paths;
        std::vector<std::uint32_t> ks;
        std::vector<std::unique_ptr<Subprocess>> runs;
        for (const char* env : envs) {
            const std::string path = tmp.path(std::string(env) + ".shipped");
            const std::filesystem::path model_path = env_dir(env);
            std::filesystem::copy_file(model_path.parent_path() / "usage-profile.shipped", path);
            std::filesystem::permissions(  // the Model Directory's file may be read-only
                path,
                std::filesystem::perms::owner_write,
                std::filesystem::perm_options::add);
            std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
            std::uint32_t k = 0;
            f.seekg(28);
            f.read(reinterpret_cast<char*>(&k), sizeof k);  // little-endian, as the host
            const std::uint32_t wrong = k + 1;
            f.seekp(28);
            f.write(reinterpret_cast<const char*>(&wrong), sizeof wrong);
            REQUIRE(f.good());
            f.close();
            paths.push_back(path);
            ks.push_back(k);
            runs.push_back(
                std::make_unique<Subprocess>(start_argv(env_dir(env), {"placement.profile.shipped=" + path})));
            runs.back()->close_stdin();
        }
        for (std::size_t i = 0; i < envs.size(); ++i) {
            CAPTURE(envs[i]);
            const Startup r = collect(*runs[i]);
            CHECK(r.exit_code == 3);
            REQUIRE_FALSE(r.err.empty());
            const json& fatal = r.err.back();
            CHECK(fatal["code"] == "startup_failed");
            const std::string message = fatal.value("message", "");
            CAPTURE(message);
            CHECK(
                message == "usage profile: " + paths[i] + ": k " + std::to_string(ks[i] + 1) +
                               ", but the Model routes " + std::to_string(ks[i]) + " experts per token");
        }
    }
}
