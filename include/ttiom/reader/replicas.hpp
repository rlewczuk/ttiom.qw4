// SPDX-License-Identifier: Apache-2.0

// The Replicas (docs/architecture.md § 10.4): the pack copies the Reader reads, the Model Directory's and those in the
// reader.replica_dirs directories, checked at step `reader` and kept one per whole disk.

#pragma once

#include <array>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "ttiom/reader/reader.hpp"

namespace ttiom {
class GgufSet;
}  // namespace ttiom

namespace ttiom::reader {

struct Copy {
    Pack pack;
    std::filesystem::path path;  // as listed (a symlink stays a symlink)
    std::string disk;            // the whole-disk name (Reader::disk)
    std::uint32_t shard = 0;
};

class Replicas {
public:
    // Multi-shard / single-file GGUF overload: matches replicated shard filenames by exact file size + GGUF header
    // checksum [0, data_offset()) against the primary shards, deduplicating copies per whole disk per shard, and
    // collecting the shard holding per_layer_token_embd.weight into engram_shards.
    static Replicas open(
        const GgufSet& main,
        std::span<const std::filesystem::path> dirs,
        const std::filesystem::path& sysfs = "/sys",
        std::function<std::string(const std::filesystem::path&)> disk_of = {});

    std::span<const Copy> copies(Pack) const;  // the used ones: primary first, then dirs in order
    ReaderFiles files() const;                 // copies(coded/coded_shards), engram/engram_shards, sysfs, disk_of

private:
    std::array<std::vector<Copy>, 1> copies_;
    std::filesystem::path engram_, sysfs_;
    bool sharded_ = false;
    std::uint32_t shard_count_ = 0;
    std::vector<std::filesystem::path> engram_shards_;
    std::function<std::string(const std::filesystem::path&)> disk_of_;
};

}  // namespace ttiom::reader
