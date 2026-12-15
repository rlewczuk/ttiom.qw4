// SPDX-License-Identifier: Apache-2.0

// reader::Replicas and its copy check (005-SSD-STREAMING/HOST-TIER/REPLICAS/COPIES acceptance "Any Replica layout",
// "Check failures"). Suite reader: the detail check over synthetic files of ≈ 1 MiB and multi-shard GGUF checks.
// Suite replicas: Replicas::open on an in-process synthetic portable qwen4exp GGUF with Replicas of symlinks on fake
// disks (disk_of), and a Reader over its files().

#include <doctest/doctest.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gguf_writer.hpp"
#include "reader/replica_check.hpp"
#include "reader_test.hpp"
#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/reader/reader.hpp"
#include "ttiom/reader/replicas.hpp"

namespace fs = std::filesystem;
using namespace ttiom::reader;
using ttiom::test::reader::TempDir;

namespace {

constexpr std::uint64_t KiB = 1024, MiB = 1024 * KiB;

// The message of the runtime_error f throws; FAILs without one.
template <class F>
std::string thrown(F&& f) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    FAIL("no throw");
    return {};
}

bool starts(const std::string& s, const std::string& prefix) { return s.rfind(prefix, 0) == 0; }

// A file of 1 MiB + 64 KiB of a byte pattern and its entry: the checksum covers the first MiB.
struct Synthetic {
    TempDir tmp;
    fs::path file = tmp.path / "model.gguf";
    std::vector<std::byte> bytes;
    detail::CopyEntry entry;
    Synthetic() : bytes(MiB + 64 * KiB) {
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<std::byte>((i * 131 + i / 4096) & 0xFF);
        }
        write();
        entry = {
            .name = "model.gguf",
            .size = bytes.size(),
            .checksum = ttiom::checksum(std::span(bytes).first(MiB)),
            .header_bytes = MiB};
    }
    void write() const {
        std::ofstream(file, std::ios::binary | std::ios::trunc)
            .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    void flip(std::size_t at) {
        bytes[at] ^= std::byte{0x01};
        write();
    }
};

}  // namespace

TEST_SUITE("reader") {
    TEST_CASE("replica check: size, then the header checksum; a byte past the header passes") {
        Synthetic s;
        CHECK_NOTHROW(detail::check_copy(s.file, s.entry));

        detail::CopyEntry bigger = s.entry;
        bigger.size += 4096;
        const std::string size = thrown([&] { detail::check_copy(s.file, bigger); });
        CHECK(
            size == "replica " + s.file.string() + ": size " + std::to_string(s.entry.size) + " B, manifest " +
                        std::to_string(bigger.size) + " B");

        for (const std::size_t at : {std::size_t{0}, std::size_t{MiB - 1}}) {
            CAPTURE(at);
            s.flip(at);
            const std::string header = thrown([&] { detail::check_copy(s.file, s.entry); });
            CHECK(starts(header, "replica " + s.file.string() + ": header [0, 1048576) checksum "));
            CHECK(header.find("does not match the manifest's " + s.entry.checksum.hex()) != std::string::npos);
            s.flip(at);
        }
        s.flip(MiB);
        CHECK_NOTHROW(detail::check_copy(s.file, s.entry));

        const fs::path missing = s.tmp.path / "missing.gguf";
        CHECK(starts(
            thrown([&] { detail::check_copy(missing, s.entry); }), "replica " + missing.string() + ": cannot open: "));
    }
}

namespace {

constexpr const char* kModelFile = "model.gguf";

// Shared synthetic single-file qwen4exp GGUF for TEST_SUITE("replicas").
// Writes ~8.05 MiB once (> 8 MiB default threshold) so read_through exercises 8 x 1 MiB round-robin parts.
struct SyntheticModel {
    TempDir tmp;
    fs::path path = tmp.path / kModelFile;
    ttiom::GgufSet gguf;

    static fs::path write_model(const fs::path& dst) {
        ttiom::test::GgufWriter w;
        w.set_alignment(4096);
        w.add_string("general.architecture", "qwen4exp");
        w.add_u32("qwen4exp.block_count", 1);
        w.add_u32("qwen4exp.expert_count", 32);
        w.add_u32("qwen4exp.embedding_length", 32);
        w.add_u32("qwen4exp.expert_feed_forward_length", 1024);
        std::vector<std::byte> payload(8 * MiB);
        for (std::size_t i = 0; i < payload.size(); ++i) {
            payload[i] = static_cast<std::byte>((i * 131 + i / 4096) & 0xFF);
        }
        w.add_tensor("blk.0.ffn_gate_up_exps.weight", ttiom::gguf::Type::F32, {32, 2048, 32}, std::move(payload));
        w.add_tensor("blk.0.ffn_down_exps.weight", ttiom::gguf::Type::MXFP4, {1024, 32, 32});
        w.add_tensor("per_layer_token_embd.weight", ttiom::gguf::Type::Q8_0, {32, 4});
        w.write(dst);
        return dst;
    }

    SyntheticModel() : gguf(write_model(path)) {}
};

const SyntheticModel& synthetic_model() {
    static const SyntheticModel m;
    return m;
}

// Replica directories under TMPDIR of symlinks to the synthetic GGUF; disk_of maps a file's directory to its fake
// disk (the primary's: fake0n1).
struct Layout {
    TempDir tmp;
    fs::path primary;
    std::map<fs::path, std::string> disk{};
    std::vector<fs::path> dirs{};

    explicit Layout(fs::path model_path = synthetic_model().path) : primary(std::move(model_path)) {}
    // A Replica directory <tmp>/<name> on `on`, with a link to model.gguf when with_shard is true.
    fs::path add(const std::string& name, const std::string& on, bool with_shard = true) {
        const fs::path d = tmp.path / name;
        fs::create_directories(d);
        if (with_shard) {
            fs::create_symlink(fs::absolute(primary), d / kModelFile);
        }
        disk[d] = on;
        dirs.push_back(d);
        return d;
    }
    std::function<std::string(const fs::path&)> disk_of() const {
        return [m = disk](const fs::path& p) {
            const auto it = m.find(p.parent_path());
            return it == m.end() ? std::string("fake0n1") : it->second;
        };
    }
    Replicas open(const ttiom::GgufSet& gguf) const { return Replicas::open(gguf, dirs, tmp.path / "sys", disk_of()); }
};

std::vector<fs::path> paths(std::span<const Copy> copies) {
    std::vector<fs::path> out;
    for (const Copy& c : copies) {
        out.push_back(c.path);
    }
    return out;
}

// A Reader over the Replicas' files, round robin: a prefetch of the first 8 MiB of shard 0 in 1 MiB parts, every part
// read through the hook, which records its copy's path. The bytes must equal the primary GGUF's, every used copy must
// serve a part, and lanes(Pack::coded) is Σ depth over the drives holding a used copy.
void read_through(const Replicas& reps, const fs::path& model_path) {
    std::mutex mu;
    std::set<fs::path> served;
    ReaderFiles f = reps.files();
    f.part_io = [&](const PartRead& p) {
        {
            const std::lock_guard lk(mu);
            served.insert(p.file.path());
        }
        p.file.read(p.offset, p.dst);
    };
    ReaderConfig c;
    c.part_bytes = 1 * MiB;
    c.round_robin = true;  // every holder gets a part whatever the measured rates (the choice: test_choice.cpp)
    ttiom::io::AlignedBuffer got(8 * MiB);
    {
        Reader r(f, c);
        const auto copies = reps.copies(Pack::coded);
        int lanes = 0;
        for (int d = 0; d < static_cast<int>(r.drives().size()); ++d) {
            const bool holds =
                std::any_of(copies.begin(), copies.end(), [&](const Copy& x) { return x.disk == r.disk(d); });
            CHECK(r.holds(d, Pack::coded) == holds);
            lanes += holds ? r.drives()[static_cast<std::size_t>(d)].depth : 0;
        }
        CHECK(r.lanes(Pack::coded) == lanes);
        std::mutex dm;
        std::condition_variable cv;
        int done = 0;
        (void)r.submit(
            {.range = {file_id(Pack::coded, 0), 0, 8 * MiB},
             .dst = got.span(),
             .priority = Priority::prefetch,
             .cls = ByteClass::prefetch,
             .done = [&](const ReadResult& res) {
                 CHECK(res.status == ReadResult::Status::done);
                 const std::lock_guard lk(dm);
                 ++done;
                 cv.notify_all();
             }});
        std::unique_lock lk(dm);
        REQUIRE(cv.wait_for(lk, std::chrono::seconds(10), [&] { return done == 1; }));
    }
    const std::vector<fs::path> used = paths(reps.copies(Pack::coded));
    CHECK(served == std::set<fs::path>(used.begin(), used.end()));
    ttiom::io::AlignedBuffer want(8 * MiB);
    ttiom::io::DirectReader(model_path).read(0, want.span());
    CHECK(std::equal(want.span().begin(), want.span().end(), got.span().begin()));
}

}  // namespace

TEST_SUITE("replicas") {
    TEST_CASE("replicas: every layout lists the used copies, the primary first, and serves reads from each") {
        const SyntheticModel& sm = synthetic_model();
        Layout l(sm.path);
        std::vector<fs::path> coded{sm.path};
        SUBCASE("no Replica") {}
        SUBCASE("one Replica") { coded.push_back(l.add("r1", "fake1n1") / kModelFile); }
        SUBCASE("two Replicas") {
            coded.push_back(l.add("r1", "fake1n1") / kModelFile);
            coded.push_back(l.add("r2", "fake2n1") / kModelFile);
        }
        SUBCASE("a directory on the primary's disk: checked, not used") { (void)l.add("same", "fake0n1"); }
        const Replicas reps = l.open(sm.gguf);
        CHECK(paths(reps.copies(Pack::coded)) == coded);
        CHECK(reps.copies(Pack::coded)[0].disk == "fake0n1");
        const ReaderFiles f = reps.files();
        REQUIRE(f.coded_shards.size() == 1);
        CHECK(f.coded_shards[0] == coded);
        CHECK(f.engram_shards == std::vector<fs::path>{sm.path});
        read_through(reps, sm.path);
    }

    TEST_CASE("replicas: a check failure names the file or directory; the first in list order throws") {
        const SyntheticModel& sm = synthetic_model();
        Layout l(sm.path);
        // A symlink to a sparse file of another size.
        const auto wrong_size = [&](const fs::path& d) {
            const fs::path other = l.tmp.path / ("other-" + d.filename().string() + ".bin");
            const int fd = ::open(other.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
            REQUIRE(fd >= 0);
            REQUIRE(::ftruncate(fd, 4 * MiB) == 0);
            ::close(fd);
            fs::remove(d / kModelFile);
            fs::create_symlink(other, d / kModelFile);
        };
        SUBCASE("a wrong-size copy") {
            const fs::path d = l.add("r1", "fake1n1");
            wrong_size(d);
            const std::string what = thrown([&] { (void)l.open(sm.gguf); });
            CHECK(starts(what, "replica " + (d / kModelFile).string() + ": size 4194304 B, primary "));
        }
        SUBCASE("a wrong-size copy on the primary's disk") {
            const fs::path d = l.add("same", "fake0n1");
            wrong_size(d);
            CHECK(starts(thrown([&] { (void)l.open(sm.gguf); }), "replica " + (d / kModelFile).string() + ": size "));
        }
        SUBCASE("a missing directory, listed before a bad one") {
            const fs::path missing = l.tmp.path / "missing";
            l.dirs.push_back(missing);
            wrong_size(l.add("r1", "fake1n1"));
            CHECK(thrown([&] {
                      (void)l.open(sm.gguf);
                  }) == "replica " + missing.string() + ": cannot open the directory: No such file or directory");
        }
        SUBCASE("a directory holding no listed shard") {
            const fs::path d = l.add("r1", "fake1n1", false);
            std::ofstream(d / "notes.txt") << "x";
            CHECK(thrown([&] {
                      (void)l.open(sm.gguf);
                  }) == "replica " + d.string() + ": holds no shard of the model (model.gguf)");
        }
        SUBCASE("a wrong header checksum") {
            // Copies the ~8.05 MiB synthetic GGUF (> 8 MiB default threshold) to test same-size header corruption.
            const fs::path d = l.add("r1", "fake1n1", false);
            const fs::path copy = d / kModelFile;
            fs::copy_file(sm.path, copy);
            const std::uint64_t pad_at = sm.gguf.shard_header(0).data_offset() - 1;
            {
                std::fstream bf(copy, std::ios::binary | std::ios::in | std::ios::out);
                bf.seekg(static_cast<std::streamoff>(pad_at));
                char byte = 0;
                bf.read(&byte, 1);
                byte ^= 0x01;
                bf.seekp(static_cast<std::streamoff>(pad_at));
                bf.write(&byte, 1);
                REQUIRE(bf);
            }
            const std::string what = thrown([&] { (void)l.open(sm.gguf); });
            CHECK(starts(what, "replica " + copy.string() + ": header [0, "));
            CHECK(what.find("does not match primary's ") != std::string::npos);
        }
    }
}

TEST_SUITE("reader") {
    TEST_CASE("replicas: gguf multi-shard matching, deduplication, mismatch rejection, and PLE shard detection") {
        TempDir tmp;
        const fs::path primary_dir = tmp.path / "primary";
        const fs::path r1_dir = tmp.path / "r1";
        const fs::path r2_dir = tmp.path / "r2";
        const fs::path empty_dir = tmp.path / "empty";
        fs::create_directories(primary_dir);
        fs::create_directories(r1_dir);
        fs::create_directories(r2_dir);
        fs::create_directories(empty_dir);

        // Write a 2-shard qwen4exp GGUF where shard 1 holds per_layer_token_embd.weight
        const fs::path s0 = primary_dir / "qwen4-00001-of-00002.gguf";
        const fs::path s1 = primary_dir / "qwen4-00002-of-00002.gguf";
        {
            ttiom::test::GgufWriter w;
            w.set_alignment(4096);
            w.add_string("general.architecture", "qwen4exp");
            w.add_u32("qwen4exp.block_count", 1);
            w.add_u32("qwen4exp.expert_count", 2);
            w.add_u32("qwen4exp.embedding_length", 32);
            w.add_u32("qwen4exp.expert_feed_forward_length", 32);
            w.add_u16("split.no", 0);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 3);
            w.add_tensor("blk.0.ffn_gate_up_exps.weight", ttiom::gguf::Type::MXFP4, {32, 64, 2});
            w.write(s0);
        }
        {
            ttiom::test::GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 1);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 3);
            w.add_tensor("blk.0.ffn_down_exps.weight", ttiom::gguf::Type::MXFP4, {32, 32, 2});
            w.add_tensor("per_layer_token_embd.weight", ttiom::gguf::Type::Q8_0, {32, 4});
            w.write(s1);
        }

        const ttiom::GgufSet model(s0);

        // Replicate shard 0 into r1 (new disk fake1n1) and r2 (same disk fake0n1 as primary -> deduplicated)
        fs::copy_file(s0, r1_dir / s0.filename());
        fs::copy_file(s0, r2_dir / s0.filename());
        fs::copy_file(s1, r1_dir / s1.filename());

        const auto disk_of = [&](const fs::path& p) -> std::string {
            if (p.parent_path() == r1_dir) {
                return "fake1n1";
            }
            return "fake0n1";
        };

        const std::vector<fs::path> dirs{r1_dir, r2_dir};
        const Replicas reps = Replicas::open(model, dirs, "/sys", disk_of);
        const ReaderFiles f = reps.files();

        REQUIRE(f.coded_shards.size() == 2);
        CHECK(f.coded_shards[0] == std::vector<fs::path>{s0, r1_dir / s0.filename()});
        CHECK(f.coded_shards[1] == std::vector<fs::path>{s1, r1_dir / s1.filename()});
        CHECK(f.engram_shards == std::vector<fs::path>{s1});

        // Empty replica dir fails
        const std::vector<fs::path> empty_dirs{empty_dir};
        CHECK_THROWS_AS(Replicas::open(model, empty_dirs, "/sys", disk_of), std::runtime_error);

        // Corrupted header byte (same size, wrong header checksum) fails
        const fs::path bad_hdr_dir = tmp.path / "bad_hdr";
        fs::create_directories(bad_hdr_dir);
        fs::copy_file(s0, bad_hdr_dir / s0.filename());
        {
            std::fstream bf(bad_hdr_dir / s0.filename(), std::ios::binary | std::ios::in | std::ios::out);
            bf.seekp(0);
            char bad = 'X';
            bf.write(&bad, 1);
            REQUIRE(bf);
        }
        const std::vector<fs::path> bad_hdr_dirs{bad_hdr_dir};
        CHECK_THROWS_AS(Replicas::open(model, bad_hdr_dirs, "/sys", disk_of), std::runtime_error);

        // Wrong size fails
        const fs::path bad_sz_dir = tmp.path / "bad_sz";
        fs::create_directories(bad_sz_dir);
        fs::copy_file(s0, bad_sz_dir / s0.filename());
        fs::resize_file(bad_sz_dir / s0.filename(), fs::file_size(s0) - 16);
        const std::vector<fs::path> bad_sz_dirs{bad_sz_dir};
        CHECK_THROWS_AS(Replicas::open(model, bad_sz_dirs, "/sys", disk_of), std::runtime_error);
    }

    TEST_CASE("replicas: gguf handles unpadded 0-tensor metadata-only shard 0") {
        TempDir tmp;
        const fs::path primary_dir = tmp.path / "primary";
        const fs::path replica_dir = tmp.path / "r1";
        fs::create_directories(primary_dir);
        fs::create_directories(replica_dir);

        // Shard 0 has 0 tensors and is unpadded (file_size() < data_offset()),
        // matching llama-gguf-split --split-no-tensor-first-split.
        const fs::path s0 = primary_dir / "qwen4-00001-of-00002.gguf";
        const fs::path s1 = primary_dir / "qwen4-00002-of-00002.gguf";
        {
            ttiom::test::GgufWriter w;
            w.set_alignment(4096);
            w.add_string("general.architecture", "qwen4exp");
            w.add_u32("qwen4exp.block_count", 1);
            w.add_u32("qwen4exp.expert_count", 2);
            w.add_u32("qwen4exp.embedding_length", 32);
            w.add_u32("qwen4exp.expert_feed_forward_length", 32);
            w.add_u16("split.no", 0);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 2);
            w.write(s0, /*pad_end=*/false, /*pad_empty_header=*/false);
        }
        {
            ttiom::test::GgufWriter w;
            w.set_alignment(4096);
            w.add_u16("split.no", 1);
            w.add_u16("split.count", 2);
            w.add_i32("split.tensors.count", 2);
            w.add_tensor("blk.0.ffn_gate_up_exps.weight", ttiom::gguf::Type::MXFP4, {32, 64, 2});
            w.add_tensor("blk.0.ffn_down_exps.weight", ttiom::gguf::Type::MXFP4, {32, 32, 2});
            w.write(s1);
        }

        const ttiom::GgufSet model(s0);
        REQUIRE(model.shard_header(0).tensors().empty());
        REQUIRE(model.shard_header(0).file_size() < model.shard_header(0).data_offset());

        fs::copy_file(s0, replica_dir / s0.filename());
        fs::copy_file(s1, replica_dir / s1.filename());
        const auto disk_of = [&](const fs::path& p) -> std::string {
            return p.parent_path() == replica_dir ? "fake1n1" : "fake0n1";
        };
        const std::vector<fs::path> dirs{replica_dir};
        const Replicas reps = Replicas::open(model, dirs, "/sys", disk_of);
        const ReaderFiles f = reps.files();
        REQUIRE(f.coded_shards.size() == 2);
        CHECK(f.coded_shards[0] == std::vector<fs::path>{s0, replica_dir / s0.filename()});
        CHECK(f.coded_shards[1] == std::vector<fs::path>{s1, replica_dir / s1.filename()});
    }
}
