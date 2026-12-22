// SPDX-License-Identifier: Apache-2.0

// Model-level device test for score.probe (015-QW4-PERF/LONG-GATE/PROBE): verifies Exactness against an unprobed
// score request, all 180 binary probe files + manifest.json, and exact host top-512 agreement between QSA picks and
// bf16 scores. Opt-in (`LABEL model`, ~68 MiB written to TempDir).

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <string>
#include <vector>

#include "subprocess.hpp"
#include "temp_dir.hpp"
#include "test_paths.hpp"

using namespace std::chrono_literals;
using nlohmann::json;
using ttiom::test::Subprocess;
using ttiom::test::TempDir;

namespace {

template <class T>
std::vector<T> read_array(const std::filesystem::path& path, std::size_t expected_count) {
    REQUIRE_MESSAGE(std::filesystem::exists(path), "missing probe file: ", path.string());
    const std::size_t expected_bytes = expected_count * sizeof(T);
    CHECK_MESSAGE(std::filesystem::file_size(path) == expected_bytes, path.string());
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());
    std::vector<T> out(expected_count);
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expected_bytes));
    REQUIRE(in.gcount() == static_cast<std::streamsize>(expected_bytes));
    return out;
}

float bf16_to_float(std::uint16_t bits) { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U); }

std::vector<std::uint32_t> host_top512(const std::vector<std::uint16_t>& scores_bf16, std::int64_t pos) {
    const auto visible = static_cast<std::size_t>((pos + 1) / 4);
    REQUIRE(visible <= scores_bf16.size());
    for (std::size_t c = visible; c < scores_bf16.size(); ++c) {
        const float v = bf16_to_float(scores_bf16[c]);
        CHECK_MESSAGE((std::isinf(v) && v < 0.0f), "non-visible col ", c, " at pos ", pos, " is ", v);
    }
    std::vector<std::uint32_t> idx(visible);
    std::iota(idx.begin(), idx.end(), 0U);
    const std::size_t k = std::min<std::size_t>(512, visible);
    std::partial_sort(
        idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(), [&](std::uint32_t a, std::uint32_t b) {
            const float sa = bf16_to_float(scores_bf16[a]);
            const float sb = bf16_to_float(scores_bf16[b]);
            return sa > sb || (sa == sb && a < b);
        });
    std::vector<std::uint32_t> out(512, 0xFFFFFFFFU);
    for (std::size_t i = 0; i < k; ++i) {
        out[i] = idx[i];
    }
    return out;
}

std::vector<std::uint32_t> host_top512_f32(const std::vector<float>& scores, std::int64_t pos) {
    const auto visible = static_cast<std::size_t>((pos + 1) / 4);
    REQUIRE(visible <= scores.size());
    for (std::size_t c = visible; c < scores.size(); ++c) {
        CHECK_MESSAGE(
            (std::isinf(scores[c]) && scores[c] < 0.0f), "non-visible col ", c, " at pos ", pos, " is ", scores[c]);
    }
    std::vector<std::uint32_t> idx(visible);
    std::iota(idx.begin(), idx.end(), 0U);
    const std::size_t k = std::min<std::size_t>(512, visible);
    std::partial_sort(
        idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(), [&](std::uint32_t a, std::uint32_t b) {
            return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
        });
    std::vector<std::uint32_t> out(512, 0xFFFFFFFFU);
    for (std::size_t i = 0; i < k; ++i) {
        out[i] = idx[i];
    }
    return out;
}

json strip_nondeterministic_final(json f) {
    f.erase("id");
    f.erase("timings");
    f.erase("probe");
    return f;
}

}  // namespace

TEST_SUITE("model_probe") {
    TEST_CASE("score.probe is bitwise-exact and self-consistent on Qwen4-35B-A3B with fused QSA (BF16/FP32)") {
        const std::string model = ttiom::test::require_path("TTIOM_MODEL").string();
        const TempDir tmp;

        // 2080 tokens (within context_length=4096): pos 10 has visible=2 (<512, exercises 0xFFFFFFFF padding)
        // and pos 2060 has visible=515 (>512, exercises score decoding, top-512 selection, and tie-breaking)
        // across non-adjacent Score Windows.
        std::vector<std::int32_t> tokens(2080);
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            tokens[i] = 100 + static_cast<std::int32_t>(i * 17);
        }
        const std::vector<std::int64_t> probe_positions{10, 2060};

        for (const bool score_fp32 : {false, true}) {
            CAPTURE(score_fp32);
            const std::filesystem::path probe_dir = tmp.path(score_fp32 ? "probe_fp32" : "probe_bf16");
            const json req_plain{{"type", "score"}, {"id", "plain"}, {"tokens", tokens}};
            const json req_probed{
                {"type", "score"},
                {"id", "probed"},
                {"tokens", tokens},
                {"probe", {{"positions", probe_positions}, {"dir", probe_dir.string()}}}};

            Subprocess proc(
                {TTIOM_BIN,
                 "--model",
                 model,
                 "--set",
                 "context_length=4096",
                 "--set",
                 "spec=0",
                 "--set",
                 "qwen4.gr.fused=true",
                 "--set",
                 "qwen4.qsa.fused=true",
                 "--set",
                 std::string("qwen4.qsa.score_fp32=") + (score_fp32 ? "true" : "false"),
                 "--set",
                 "reproducible=true"});
            proc.write(req_plain.dump() + "\n" + req_probed.dump() + "\n");
            proc.close_stdin();

            const Subprocess::Finished fin = proc.finish(Subprocess::Clock::now() + 540s);
            REQUIRE_MESSAGE(!fin.killed, "engine timed out");
            REQUIRE_MESSAGE(fin.exit_code == 0, "engine exit code ", fin.exit_code);

            std::vector<json> plain_scores, probed_scores;
            json plain_final, probed_final;
            for (const auto& line : fin.out) {
                const json e = json::parse(line.text);
                const std::string type = e.at("type").get<std::string>();
                const std::string id = e.value("id", "");
                if (type == "score") {
                    if (id == "plain") {
                        plain_scores.push_back(e);
                    } else if (id == "probed") {
                        probed_scores.push_back(e);
                    }
                } else if (type == "final") {
                    if (id == "plain") {
                        plain_final = e;
                    } else if (id == "probed") {
                        probed_final = e;
                    }
                }
            }

            // Probing leaves model outputs bitwise unchanged within each setting.
            REQUIRE(plain_scores.size() == tokens.size() - 1);
            REQUIRE(probed_scores.size() == tokens.size() - 1);
            for (std::size_t i = 0; i < plain_scores.size(); ++i) {
                json a = plain_scores[i];
                json b = probed_scores[i];
                a.erase("id");
                b.erase("id");
                CHECK_MESSAGE(a == b, "score event mismatch at index ", i);
            }
            REQUIRE_FALSE(plain_final.is_null());
            REQUIRE_FALSE(probed_final.is_null());
            CHECK_FALSE(plain_final.contains("probe"));
            REQUIRE(probed_final.contains("probe"));
            CHECK(strip_nondeterministic_final(plain_final) == strip_nondeterministic_final(probed_final));

            // manifest.json, all 180 binary files, exact byte sizes, and host top-512 self-consistency.
            const json& fp = probed_final.at("probe");
            CHECK(fp.at("dir") == probe_dir.string());
            CHECK(fp.at("manifest") == (probe_dir / "manifest.json").string());
            CHECK(fp.at("positions") == json(probe_positions));
            CHECK(fp.at("file_count") == 181);

            std::ifstream mf(probe_dir / "manifest.json");
            REQUIRE(mf.good());
            const json m = json::parse(mf);
            CHECK(m.at("version") == 1);
            CHECK(m.at("positions") == json(probe_positions));
            const auto qsa_layers = m.at("qsa_layers").get<std::vector<int>>();
            const auto moe_layers = m.at("moe_layers").get<std::vector<int>>();
            const auto gdn_layers = m.at("gdn_layers").get<std::vector<int>>();
            CHECK(qsa_layers.size() == 10);
            CHECK(moe_layers.size() == 40);
            CHECK(gdn_layers.size() == 30);
            CHECK(m.at("files").size() == 180);

            const std::string suffix = score_fp32 ? ".scores.f32" : ".scores.bf16";
            const std::string other_suffix = score_fp32 ? ".scores.bf16" : ".scores.f32";
            for (const int L : qsa_layers) {
                for (const std::int64_t pos : probe_positions) {
                    const std::size_t width = m.at("score_widths").at(std::to_string(pos)).get<std::size_t>();
                    const std::string base = "qsa_l" + std::to_string(L) + "_p" + std::to_string(pos);
                    const auto& files = m.at("files");
                    CHECK_MESSAGE(
                        std::find(files.begin(), files.end(), base + suffix) != files.end(),
                        "manifest files missing ",
                        base + suffix);
                    CHECK_FALSE(std::filesystem::exists(probe_dir / (base + other_suffix)));
                    const auto picks = read_array<std::uint32_t>(probe_dir / (base + ".picks.u32"), 512);
                    std::vector<std::uint32_t> want_set;
                    if (score_fp32) {
                        const auto scores = read_array<float>(probe_dir / (base + ".scores.f32"), width);
                        want_set = host_top512_f32(scores, pos);
                    } else {
                        const auto scores = read_array<std::uint16_t>(probe_dir / (base + ".scores.bf16"), width);
                        want_set = host_top512(scores, pos);
                    }
                    auto got_set = picks;
                    std::sort(got_set.begin(), got_set.end());
                    std::sort(want_set.begin(), want_set.end());
                    CHECK_MESSAGE(got_set == want_set, "top-512 set mismatch at QSA layer ", L, " pos ", pos);
                }
            }
            for (const int L : moe_layers) {
                for (const std::int64_t pos : probe_positions) {
                    const std::string name =
                        "router_l" + std::to_string(L) + "_p" + std::to_string(pos) + ".logits.f32";
                    (void)read_array<float>(probe_dir / name, 256);
                }
            }
            for (const int L : gdn_layers) {
                const std::string base = "gdn_l" + std::to_string(L);
                (void)read_array<float>(probe_dir / (base + ".recurrent.f32"), 32U * 128U * 128U);
                (void)read_array<float>(probe_dir / (base + ".conv.f32"), 3U * 8192U);
            }
            std::filesystem::remove_all(probe_dir);
        }
    }
}
