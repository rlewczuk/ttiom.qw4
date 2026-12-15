// SPDX-License-Identifier: Apache-2.0
// Standalone harness: run llama.cpp's public common_speculative draft-mtp API
// on golden set ids + anchors and emit JSON drafts on stdout.

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "nlohmann/json.hpp"
#include "speculative.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using json = nlohmann::json;

struct HarnessOpts {
    std::string ids_path;
    std::string anchors_path;
    int32_t n_max = 3;
};

void usage(const char* prog) {
    std::fprintf(stderr, "usage: %s --model GGUF --ids FILE --anchors FILE [--n-max 3] [llama.cpp options...]\n", prog);
}

void stderr_log_cb(enum ggml_log_level /*level*/, const char* text, void* /*user_data*/) {
    if (text) {
        std::fputs(text, stderr);
    }
}

json read_json_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    json j;
    in >> j;
    return j;
}

std::vector<llama_token> parse_ids(const std::string& path) {
    json j = read_json_file(path);
    std::vector<llama_token> out;
    if (j.is_array()) {
        for (const auto& v : j) {
            out.push_back(v.get<llama_token>());
        }
        return out;
    }
    if (j.is_object() && j.contains("prompt") && j["prompt"].is_array()) {
        for (const auto& v : j["prompt"]) {
            out.push_back(v.get<llama_token>());
        }
        if (j.contains("decode") && j["decode"].is_array()) {
            for (const auto& v : j["decode"]) {
                out.push_back(v.get<llama_token>());
            }
        }
        return out;
    }
    throw std::runtime_error(path + ": expected JSON array or {\"prompt\": [...], \"decode\": [...]}");
}

std::vector<int32_t> parse_anchors(const std::string& path) {
    json j = read_json_file(path);
    std::vector<int32_t> out;
    const json* arr = nullptr;
    if (j.is_array()) {
        arr = &j;
    } else if (j.is_object() && j.contains("anchors") && j["anchors"].is_array()) {
        arr = &j["anchors"];
    } else {
        throw std::runtime_error(path + ": expected JSON array or {\"anchors\": [...]}");
    }
    for (const auto& v : *arr) {
        out.push_back(v.get<int32_t>());
    }
    if (out.empty()) {
        throw std::runtime_error(path + ": empty anchors list");
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::string resolved_llama_commit() {
    const char* c = llama_commit();
    std::string s = c ? std::string(c) : std::string();
#ifdef LLAMA_COMMIT_OVERRIDE
    if (s.empty() || s == "unknown") {
        s = LLAMA_COMMIT_OVERRIDE;
    }
#endif
    return s.empty() ? std::string("unknown") : s;
}

}  // namespace

int main(int argc, char** argv) {
    std::setlocale(LC_NUMERIC, "C");

    // Preserve real stdout for JSON output and route any llama.cpp stdout logs to stderr.
    int json_fd = dup(STDOUT_FILENO);
    if (json_fd < 0) {
        std::perror("dup(stdout)");
        return 1;
    }
    if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
        std::perror("dup2(stderr, stdout)");
        return 1;
    }

    HarnessOpts opts;
    std::vector<std::string> fwd_storage;
    fwd_storage.reserve(static_cast<size_t>(argc) + 8);
    fwd_storage.emplace_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--ids" && i + 1 < argc) {
            opts.ids_path = argv[++i];
        } else if (arg == "--anchors" && i + 1 < argc) {
            opts.anchors_path = argv[++i];
        } else if (arg == "--n-max" && i + 1 < argc) {
            opts.n_max = std::atoi(argv[++i]);
        } else if (arg == "-h" || arg == "--help") {
            usage(argv[0]);
            return 0;
        } else {
            fwd_storage.push_back(std::move(arg));
        }
    }

    if (opts.ids_path.empty() || opts.anchors_path.empty() || opts.n_max < 1) {
        usage(argv[0]);
        return 2;
    }

    std::vector<llama_token> all_ids;
    std::vector<int32_t> anchors;
    try {
        all_ids = parse_ids(opts.ids_path);
        anchors = parse_anchors(opts.anchors_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "llamacpp-mtp-drafts: %s\n", e.what());
        return 2;
    }

    const int32_t max_anchor = anchors.back();
    if (anchors.front() < 0 || static_cast<size_t>(max_anchor + 1) >= all_ids.size()) {
        std::fprintf(
            stderr,
            "llamacpp-mtp-drafts: anchor range [%d, %d] out of bounds for %zu ids (need max_anchor + 1 < ids)\n",
            anchors.front(),
            max_anchor,
            all_ids.size());
        return 2;
    }

    // Force draft-mtp, n_max, and greedy sampling.
    fwd_storage.emplace_back("--spec-type");
    fwd_storage.emplace_back("draft-mtp");
    fwd_storage.emplace_back("--spec-draft-n-max");
    fwd_storage.emplace_back(std::to_string(opts.n_max));
    fwd_storage.emplace_back("--temp");
    fwd_storage.emplace_back("0");

    std::vector<char*> fwd_argv;
    fwd_argv.reserve(fwd_storage.size());
    for (auto& s : fwd_storage) {
        fwd_argv.push_back(s.data());
    }

    common_log_set_verbosity_thold(LOG_LEVEL_WARN);
    llama_log_set(stderr_log_cb, nullptr);

    common_params params;
    common_init();

    if (!common_params_parse(static_cast<int>(fwd_argv.size()), fwd_argv.data(), params, LLAMA_EXAMPLE_SPECULATIVE)) {
        std::fprintf(stderr, "llamacpp-mtp-drafts: failed to parse llama.cpp parameters\n");
        return 2;
    }

    const int32_t min_ctx = max_anchor + opts.n_max + 64;
    if (params.n_ctx < min_ctx) {
        params.n_ctx = min_ctx;
    }

    const auto output_limits = common_speculative_get_output_limits(
        params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init_tgt = common_init_from_params(params);
    llama_model* model_tgt = llama_init_tgt->model();
    llama_context* ctx_tgt = llama_init_tgt->context();
    if (!model_tgt || !ctx_tgt) {
        std::fprintf(stderr, "llamacpp-mtp-drafts: failed to initialize target model/context\n");
        llama_backend_free();
        return 1;
    }

    common_params params_dft = common_base_params_to_speculative(params);
    auto spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
    params.speculative.draft.ctx_tgt = ctx_tgt;
    params.speculative.draft.ctx_dft = spec_init->context();
    llama_context* ctx_dft = params.speculative.draft.ctx_dft;
    if (!ctx_dft) {
        std::fprintf(stderr, "llamacpp-mtp-drafts: failed to initialize MTP draft context\n");
        llama_backend_free();
        return 1;
    }

    common_speculative_ptr spec;
    try {
        spec.reset(common_speculative_init(params.speculative, 1));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "llamacpp-mtp-drafts: common_speculative_init: %s\n", e.what());
        llama_backend_free();
        return 1;
    }
    if (!spec) {
        std::fprintf(stderr, "llamacpp-mtp-drafts: common_speculative_init returned null\n");
        llama_backend_free();
        return 1;
    }

    const llama_seq_id seq_id = 0;
    const int32_t n_batch = static_cast<int32_t>(llama_n_batch(ctx_tgt));
    common_batch batch_tgt(ctx_tgt);
    llama_tokens prompt_tgt;
    prompt_tgt.reserve(static_cast<size_t>(max_anchor) + 2);

    int32_t n_past = 0;
    bool begun = false;
    json results = json::array();

    for (int32_t anchor : anchors) {
        const int32_t target_end = anchor + 1;
        while (n_past < target_end) {
            const int32_t chunk_end = std::min(target_end, n_past + n_batch);
            batch_tgt.clear();
            for (int32_t p = n_past; p < chunk_end; ++p) {
                batch_tgt.add(all_ids[static_cast<size_t>(p)], p, seq_id, false);
                prompt_tgt.push_back(all_ids[static_cast<size_t>(p)]);
            }
            const int32_t rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
            if (rc != 0) {
                std::fprintf(stderr, "llamacpp-mtp-drafts: llama_process(tgt) failed rc=%d at pos=%d\n", rc, n_past);
                llama_backend_free();
                return 1;
            }
            if (!common_speculative_process(spec.get(), batch_tgt)) {
                std::fprintf(stderr, "llamacpp-mtp-drafts: common_speculative_process failed at pos=%d\n", n_past);
                llama_backend_free();
                return 1;
            }
            n_past = chunk_end;
        }

        if (!begun) {
            common_speculative_begin(spec.get(), seq_id, prompt_tgt);
            begun = true;
        }

        llama_tokens draft;
        common_speculative_get_draft_params(spec.get(), seq_id) = {
            /* .drafting = */ true,
            /* .n_max    = */ opts.n_max,
            /* .pos0     = */ n_past,
            /* .id_last  = */ all_ids[static_cast<size_t>(n_past)],
            /* .prompt   = */ &prompt_tgt,
            /* .result   = */ &draft,
        };
        common_speculative_draft(spec.get());

        // Remove only the draft KV entries so pending_h (= h_tgt[anchor]) stays intact.
        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);

        if (static_cast<int32_t>(draft.size()) != opts.n_max) {
            std::fprintf(
                stderr,
                "llamacpp-mtp-drafts: anchor %d produced %zu drafts, expected %d\n",
                anchor,
                draft.size(),
                opts.n_max);
            llama_backend_free();
            return 1;
        }

        json d_arr = json::array();
        for (llama_token tok : draft) {
            d_arr.push_back(static_cast<int32_t>(tok));
        }
        results.push_back({{"anchor", anchor}, {"drafts", std::move(d_arr)}});
    }

    json out = {
        {"llama_commit", resolved_llama_commit()},
        {"gguf", std::filesystem::path(params.model.path).filename().string()},
        {"anchors", std::move(results)},
    };
    const std::string serialized = out.dump(1) + "\n";

    FILE* json_out = fdopen(json_fd, "w");
    if (!json_out) {
        std::perror("fdopen(json_fd)");
        llama_backend_free();
        return 1;
    }
    std::fwrite(serialized.data(), 1, serialized.size(), json_out);
    std::fflush(json_out);
    std::fclose(json_out);

    spec.reset();
    llama_backend_free();
    return 0;
}
