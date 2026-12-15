// SPDX-License-Identifier: Apache-2.0

#include "ttiom/reader/replicas.hpp"

#include <dirent.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "reader/disks.hpp"
#include "reader/replica_check.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::reader {

namespace fs = std::filesystem;

namespace detail {

void check_copy(const fs::path& file, const CopyEntry& e) {
    const auto fail = [&](const std::string& why) {
        return std::runtime_error("replica " + file.string() + ": " + why);
    };
    std::error_code ec;
    const std::uint64_t size = fs::file_size(file, ec);
    if (ec) {
        throw fail("cannot open: " + ec.message());
    }
    if (size != e.size) {
        throw fail("size " + std::to_string(size) + " B, manifest " + std::to_string(e.size) + " B");
    }
    Checksum found;
    try {
        const io::DirectReader reader(file);
        io::AlignedBuffer buf;
        found = checksum(reader, 0, e.header_bytes, buf);
    } catch (const std::exception& x) {
        throw fail(std::string("cannot open: ") + x.what());
    }
    if (found != e.checksum) {
        throw fail(
            "header [0, " + std::to_string(e.header_bytes) + ") checksum " + found.hex() +
            " does not match the manifest's " + e.checksum.hex());
    }
}

}  // namespace detail

namespace {

// The manifest's entry of the Coded Pack, by file name; an entry's checksum covers the header, or the whole file.
std::optional<detail::CopyEntry> pack_entry(const nlohmann::json& manifest, const std::string& name) {
    for (const auto& f : manifest.at("files")) {
        if (f.at("name") == name) {
            const auto size = f.at("size").get<std::uint64_t>();
            return detail::CopyEntry{
                .name = name,
                .size = size,
                .checksum = Checksum::from_hex(f.at("checksum").get<std::string>()),
                .header_bytes =
                    f.value("covers", "file") == "header" ? f.at("header_bytes").get<std::uint64_t>() : size};
        }
    }
    return std::nullopt;
}

void check_directory(const fs::path& dir) {
    DIR* d = ::opendir(dir.c_str());
    if (d == nullptr) {
        throw std::runtime_error("replica " + dir.string() + ": cannot open the directory: " + std::strerror(errno));
    }
    ::closedir(d);
}

struct ShardCheckEntry {
    std::uint32_t shard;
    std::string name;
    std::uint64_t size;
    std::uint64_t header_bytes;
    Checksum header_checksum;
};

void check_gguf_shard_copy(const fs::path& file, const ShardCheckEntry& e, io::AlignedBuffer& buf) {
    const auto fail = [&](const std::string& why) {
        return std::runtime_error("replica " + file.string() + ": " + why);
    };
    std::error_code ec;
    const std::uint64_t size = fs::file_size(file, ec);
    if (ec) {
        throw fail("cannot open: " + ec.message());
    }
    if (size != e.size) {
        throw fail("size " + std::to_string(size) + " B, primary " + std::to_string(e.size) + " B");
    }
    Checksum found;
    try {
        const io::DirectReader reader(file);
        found = checksum(reader, 0, e.header_bytes, buf);
    } catch (const std::exception& x) {
        throw fail(std::string("cannot open: ") + x.what());
    }
    if (found != e.header_checksum) {
        try {
            (void)gguf::Reader(file);
        } catch (const gguf::Error& ge) {
            throw fail(std::string("invalid GGUF header: ") + ge.what());
        }
        throw fail(
            "header [0, " + std::to_string(e.header_bytes) + ") checksum " + found.hex() +
            " does not match primary's " + e.header_checksum.hex());
    }
}

}  // namespace

Replicas Replicas::open(
    const ModelDir& dir,
    const CodedPack& coded,
    std::span<const fs::path> dirs,
    const fs::path& sysfs,
    std::function<std::string(const fs::path&)> disk_of) {
    Replicas r;
    r.sysfs_ = sysfs;
    r.disk_of_ = std::move(disk_of);
    r.engram_ = dir.engram().path();
    const auto add = [&](Pack p, const fs::path& path) {
        std::string disk = detail::disk_for(path, r.sysfs_, r.disk_of_).name;
        auto& list = r.copies_[static_cast<std::size_t>(p)];
        if (std::none_of(list.begin(), list.end(), [&](const Copy& c) { return c.disk == disk; })) {
            list.push_back({.pack = p, .path = path, .disk = std::move(disk)});
        }
    };
    // The Model Directory's copy passed ModelDir::open's quick check.
    const fs::path coded_path = coded.reader(0).path();
    add(Pack::coded, coded_path);
    const auto entry = pack_entry(dir.manifest(), coded_path.filename().string());
    for (const fs::path& d : dirs) {
        check_directory(d);
        if (!entry) {
            throw std::runtime_error("replica " + d.string() + ": holds no pack the manifest lists ()");
        }
        const fs::path file = d / entry->name;
        std::error_code ec;
        if (!fs::exists(fs::symlink_status(file, ec))) {
            throw std::runtime_error(
                "replica " + d.string() + ": holds no pack the manifest lists (" + entry->name + ")");
        }
        detail::check_copy(file, *entry);
        add(Pack::coded, file);
    }
    return r;
}

Replicas Replicas::open(
    const GgufSet& main,
    std::span<const fs::path> dirs,
    const fs::path& sysfs,
    std::function<std::string(const fs::path&)> disk_of) {
    Replicas r;
    r.sysfs_ = sysfs;
    r.disk_of_ = std::move(disk_of);
    r.sharded_ = true;
    r.shard_count_ = main.shard_count();

    const auto add = [&](std::uint32_t shard, const fs::path& path) {
        std::string disk = detail::disk_for(path, r.sysfs_, r.disk_of_).name;
        auto& list = r.copies_[0];
        const bool dup =
            std::any_of(list.begin(), list.end(), [&](const Copy& c) { return c.shard == shard && c.disk == disk; });
        if (!dup) {
            list.push_back({.pack = Pack::coded, .path = path, .disk = std::move(disk), .shard = shard});
        }
    };

    io::AlignedBuffer buf;
    std::vector<ShardCheckEntry> entries;
    const auto paths = main.shard_paths();
    for (std::uint32_t s = 0; s < main.shard_count(); ++s) {
        const gguf::Reader& hdr = main.shard_header(s);
        add(s, paths[s]);
        if (hdr.find("per_layer_token_embd.weight") != nullptr) {
            r.engram_shards_.push_back(paths[s]);
        }
        if (!dirs.empty()) {
            const std::uint64_t header_bytes = std::min(hdr.data_offset(), hdr.file_size());
            entries.push_back(
                {.shard = s,
                 .name = paths[s].filename().string(),
                 .size = hdr.file_size(),
                 .header_bytes = header_bytes,
                 .header_checksum = checksum(main.reader(s), 0, header_bytes, buf)});
        }
    }

    for (const fs::path& d : dirs) {
        check_directory(d);
        std::string listed;
        bool any = false;
        for (const auto& entry : entries) {
            listed += listed.empty() ? "" : ", ";
            listed += entry.name;
            const fs::path file = d / entry.name;
            std::error_code ec;
            if (!fs::exists(fs::symlink_status(file, ec))) {
                continue;
            }
            any = true;
            check_gguf_shard_copy(file, entry, buf);
            add(entry.shard, file);
        }
        if (!any) {
            throw std::runtime_error("replica " + d.string() + ": holds no shard of the model (" + listed + ")");
        }
    }
    return r;
}

std::span<const Copy> Replicas::copies(Pack p) const { return copies_[static_cast<std::size_t>(p)]; }

ReaderFiles Replicas::files() const {
    ReaderFiles f;
    if (sharded_) {
        f.coded_shards.resize(shard_count_);
        for (const Copy& c : copies_[0]) {
            f.coded_shards[c.shard].push_back(c.path);
        }
        f.engram_shards = engram_shards_;
    } else {
        for (const Copy& c : copies_[0]) {
            f.coded.push_back(c.path);
        }
        f.engram = engram_;
    }
    f.sysfs = sysfs_;
    f.disk_of = disk_of_;
    return f;
}

}  // namespace ttiom::reader
