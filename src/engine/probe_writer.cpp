// SPDX-License-Identifier: Apache-2.0

#include "engine/probe_writer.hpp"

#include <bit>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace ttiom::engine::detail {

static_assert(std::endian::native == std::endian::little, "ProbeWriter assumes little-endian host");

namespace {

std::string layer_pos_name(const char* prefix, int layer, std::int64_t pos, const char* suffix) {
    return std::string(prefix) + "_l" + std::to_string(layer) + "_p" + std::to_string(pos) + suffix;
}

std::string gdn_name(int layer, const char* suffix) { return "gdn_l" + std::to_string(layer) + suffix; }

}  // namespace

void normalize_qsa_picks(
    std::span<const std::uint32_t> raw, std::uint32_t session_block_offset, std::span<std::uint32_t> out) {
    if (raw.size() != out.size()) {
        throw std::invalid_argument(
            "normalize_qsa_picks: output size " + std::to_string(out.size()) + " does not match input size " +
            std::to_string(raw.size()));
    }
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const std::uint32_t v = raw[i];
        if (v == kQsaPickPad) {
            out[i] = kQsaPickPad;
            continue;
        }
        if (v < session_block_offset) {
            throw std::invalid_argument(
                "normalize_qsa_picks: raw pick " + std::to_string(v) + " at index " + std::to_string(i) +
                " is below session block offset " + std::to_string(session_block_offset));
        }
        out[i] = v - session_block_offset;
    }
}

ProbeWriter::ProbeWriter(std::filesystem::path dir, std::vector<std::int64_t> positions) :
    dir_(std::move(dir)), positions_(std::move(positions)) {
    std::error_code ec;
    if (std::filesystem::exists(dir_, ec)) {
        if (ec) {
            throw std::runtime_error("probe: cannot stat " + dir_.string() + ": " + ec.message());
        }
        if (!std::filesystem::is_directory(dir_, ec) || ec) {
            throw std::runtime_error("probe: " + dir_.string() + " exists and is not a directory");
        }
    } else {
        if (ec) {
            throw std::runtime_error("probe: cannot stat " + dir_.string() + ": " + ec.message());
        }
        std::filesystem::create_directories(dir_, ec);
        if (ec) {
            throw std::runtime_error("probe: cannot create directory " + dir_.string() + ": " + ec.message());
        }
    }
}

void ProbeWriter::write_bytes(const std::string& filename, const void* data, std::size_t bytes) {
    const std::filesystem::path path = dir_ / filename;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("probe: cannot open " + path.string() + ": " + std::strerror(errno));
    }
    if (bytes > 0) {
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    }
    out.flush();
    out.close();
    if (!out) {
        throw std::runtime_error("probe: write failed for " + path.string() + ": " + std::strerror(errno));
    }
}

void ProbeWriter::on_qsa_picks(int layer, std::int64_t pos, std::span<const std::uint32_t> picks) {
    if (picks.size() != kProbeQsaPicks) {
        throw std::runtime_error(
            "probe: qsa picks size " + std::to_string(picks.size()) + " != " + std::to_string(kProbeQsaPicks));
    }
    const std::string name = layer_pos_name("qsa", layer, pos, ".picks.u32");
    write_bytes(name, picks.data(), picks.size_bytes());
    qsa_layers_.insert(layer);
    files_.insert(name);
}

void ProbeWriter::on_qsa_scores(
    int layer, std::int64_t pos, std::span<const std::byte> scores, ProbeScoreFormat format) {
    const std::size_t elem_bytes = format == ProbeScoreFormat::fp32 ? sizeof(float) : sizeof(std::uint16_t);
    if (scores.empty() || scores.size() % elem_bytes != 0) {
        throw std::runtime_error(
            "probe: empty or misaligned qsa scores for layer " + std::to_string(layer) + " at pos " +
            std::to_string(pos));
    }
    const std::size_t width = scores.size() / elem_bytes;
    const auto [it, inserted] = score_widths_.emplace(pos, width);
    if (!inserted && it->second != width) {
        throw std::runtime_error(
            "probe: qsa score width mismatch at pos " + std::to_string(pos) + ": " + std::to_string(width) +
            " != " + std::to_string(it->second));
    }
    const auto [fit, finserted] = score_formats_.emplace(pos, format);
    if (!finserted && fit->second != format) {
        throw std::runtime_error("probe: qsa score format mismatch at pos " + std::to_string(pos));
    }
    const std::string name =
        layer_pos_name("qsa", layer, pos, format == ProbeScoreFormat::fp32 ? ".scores.f32" : ".scores.bf16");
    write_bytes(name, scores.data(), scores.size());
    qsa_layers_.insert(layer);
    files_.insert(name);
}

void ProbeWriter::on_router_logits(int layer, std::int64_t pos, std::span<const float> logits) {
    if (logits.size() != kProbeRouterLogits) {
        throw std::runtime_error(
            "probe: router logits size " + std::to_string(logits.size()) + " != " + std::to_string(kProbeRouterLogits));
    }
    const std::string name = layer_pos_name("router", layer, pos, ".logits.f32");
    write_bytes(name, logits.data(), logits.size_bytes());
    moe_layers_.insert(layer);
    files_.insert(name);
}

void ProbeWriter::on_gdn(int layer, std::span<const float> recurrent, std::span<const float> conv) {
    if (recurrent.size() != kProbeGdnRecurrent) {
        throw std::runtime_error(
            "probe: gdn recurrent size " + std::to_string(recurrent.size()) +
            " != " + std::to_string(kProbeGdnRecurrent));
    }
    if (conv.size() != kProbeGdnConv) {
        throw std::runtime_error(
            "probe: gdn conv size " + std::to_string(conv.size()) + " != " + std::to_string(kProbeGdnConv));
    }
    const std::string rec_name = gdn_name(layer, ".recurrent.f32");
    const std::string conv_name = gdn_name(layer, ".conv.f32");
    write_bytes(rec_name, recurrent.data(), recurrent.size_bytes());
    write_bytes(conv_name, conv.data(), conv.size_bytes());
    gdn_layers_.insert(layer);
    files_.insert(rec_name);
    files_.insert(conv_name);
}

protocol::FinalProbe ProbeWriter::finish() {
    nlohmann::json widths = nlohmann::json::object();
    for (const auto& [pos, width] : score_widths_) {
        widths[std::to_string(pos)] = width;
    }
    const nlohmann::json manifest{
        {"version", 1},
        {"positions", positions_},
        {"qsa_layers", std::vector<int>(qsa_layers_.begin(), qsa_layers_.end())},
        {"moe_layers", std::vector<int>(moe_layers_.begin(), moe_layers_.end())},
        {"gdn_layers", std::vector<int>(gdn_layers_.begin(), gdn_layers_.end())},
        {"score_widths", std::move(widths)},
        {"files", std::vector<std::string>(files_.begin(), files_.end())}};
    const std::string text = manifest.dump() + "\n";
    write_bytes("manifest.json", text.data(), text.size());
    return protocol::FinalProbe{
        .dir = dir_.string(),
        .manifest = (dir_ / "manifest.json").string(),
        .positions = positions_,
        .file_count = static_cast<std::int64_t>(files_.size()) + 1};
}

}  // namespace ttiom::engine::detail
