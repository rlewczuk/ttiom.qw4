// SPDX-License-Identifier: Apache-2.0

// The Expert Cache's one internal table (docs/architecture.md § 5.3): the cache's checked
// per-layer view of a portable GgufSet. Pipeline and the slot tensor allocation read only this.

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "cache/mxfp4_coded.hpp"
#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom {
class GgufSet;
}

namespace ttiom::cache::detail {

enum class SourceMode : std::uint8_t {
    raw_gguf_mxfp4,  // GgufSet all-MXFP4 -> bfp4_b Coded Form (P = N * K / 2048)
    raw_gguf_bfp8,   // GgufSet non-MXFP4 or mixed -> uniform bfp8_b (P = N * K / 1024)
};

struct MatrixSource {
    std::string name;
    FileRange bytes;  // in GgufSet's shard bytes.file
    Checksum checksum;
    std::uint64_t copy_offset = 0;        // offset inside HostCopy::bytes
    std::uint32_t cols = 0;               // K
    gguf::Type type = gguf::Type::MXFP4;  // per-(layer, matrix) GGUF type
    std::uint64_t in_strip_bytes = 0;     // 32 input rows in bytes
    std::uint64_t out_strip_bytes = 0;    // 32 output pages in bytes
};

struct ExpertSource {
    std::array<MatrixSource, 3> matrices;  // gate, up, down
    std::uint64_t copy_bytes = 0;          // expected HostCopy::bytes size
};

// One (layer, matrix)'s slot, the same for every expert of the layer: P pages of
// kCodedPageBytes (1,088 B), the unit of reads and write calls.
struct MatrixKind {
    std::uint32_t pages = 0;
    std::uint32_t rows = 0;  // N (nonzero for GgufSet)
    std::uint32_t cols = 0;  // K (nonzero for GgufSet)
    gguf::Type type = gguf::Type::MXFP4;
    std::uint64_t in_strip_bytes = 0;
    std::uint64_t out_strip_bytes = 0;

    std::uint64_t bytes() const { return std::uint64_t{pages} * kCodedPageBytes; }
};

struct ExpertTable {
    std::filesystem::path path;
    int layers = 0, experts = 0;
    SourceMode mode = SourceMode::raw_gguf_mxfp4;
    std::vector<std::array<MatrixKind, 3>> kinds;  // per layer
    std::vector<ExpertSource> sources;             // layer * experts + expert

    const ExpertSource& expert(int layer, int expert) const {
        return sources[static_cast<std::size_t>(layer) * experts + expert];
    }
};

// One layer's MatrixKinds (gate, up, down) in MXFP4 (bfp4_b) or bfp8_b mode, its expert slices' sizes checked; the
// rules and errors of make_table. Accepts the GgufSet's Drafter layer (GgufSet::drafter_layer()).
std::array<MatrixKind, 3> layer_kinds(const GgufSet&, int layer, bool mxfp4_mode);

// Auto-dispatches raw_gguf_mxfp4 (when set.all_experts_mxfp4()) or raw_gguf_bfp8 (otherwise).
// Throws std::runtime_error on unsupported types, invalid shapes (N % 32 != 0, K % 64 != 0 in
// MXFP4 mode, K % 32 != 0 or K % block_elems != 0 in bfp8_b mode), or mismatched slice sizes.
ExpertTable make_table(const GgufSet&);

}  // namespace ttiom::cache::detail
