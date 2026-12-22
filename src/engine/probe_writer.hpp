// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "ttiom/engine/backend.hpp"
#include "ttiom/protocol/event.hpp"

namespace ttiom::dense {
class PointSink;
}

// Host-only binary writer for score.probe (015-QW4-PERF/LONG-GATE/PROBE): normalizes QSA picks to session-local block
// indices, writes raw little-endian arrays to probe.dir, and emits manifest.json on finish().
namespace ttiom::engine::detail {

inline constexpr std::uint32_t kQsaPickPad = 0xFFFFFFFFU;
inline constexpr std::size_t kProbeQsaPicks = 512;
inline constexpr std::size_t kProbeRouterLogits = 256;
inline constexpr std::size_t kProbeGdnRecurrent = 32U * 128U * 128U;
inline constexpr std::size_t kProbeGdnConv = 3U * 8192U;

// Normalizes absolute QSA block ids `u * S/4 + b` to session-local block indices `b`, preserving `kQsaPickPad`.
// Throws std::invalid_argument on size mismatch or a non-pad value below `session_block_offset`.
void normalize_qsa_picks(
    std::span<const std::uint32_t> raw, std::uint32_t session_block_offset, std::span<std::uint32_t> out);

class ProbeWriter final : public ProbeSink {
public:
    // Creates `dir` (and parents) if absent; throws std::runtime_error on any filesystem error.
    ProbeWriter(std::filesystem::path dir, std::vector<std::int64_t> positions);
    ProbeWriter(const ProbeWriter&) = delete;
    ProbeWriter& operator=(const ProbeWriter&) = delete;

    void on_qsa_picks(int layer, std::int64_t pos, std::span<const std::uint32_t> picks) override;
    void on_qsa_scores(
        int layer, std::int64_t pos, std::span<const std::byte> scores, ProbeScoreFormat format) override;
    void on_router_logits(int layer, std::int64_t pos, std::span<const float> logits) override;
    void on_gdn(int layer, std::span<const float> recurrent, std::span<const float> conv) override;

    // Writes manifest.json and returns the summary for final.probe.
    protocol::FinalProbe finish();

private:
    void write_bytes(const std::string& filename, const void* data, std::size_t bytes);

    std::filesystem::path dir_;
    std::vector<std::int64_t> positions_;
    std::set<int> qsa_layers_;
    std::set<int> moe_layers_;
    std::set<int> gdn_layers_;
    std::map<std::int64_t, std::size_t> score_widths_;
    std::map<std::int64_t, ProbeScoreFormat> score_formats_;
    std::set<std::string> files_;
};

// Factory for the score.probe PointSink in device_backend.cpp (for unit testing wants/preserves_fused_path).
std::unique_ptr<dense::PointSink> make_score_probe_point_sink(
    ProbeSink& sink,
    std::int64_t window_start,
    std::size_t window_rows,
    std::span<const std::int64_t> probe_positions,
    std::uint32_t session_block_offset);

}  // namespace ttiom::engine::detail
