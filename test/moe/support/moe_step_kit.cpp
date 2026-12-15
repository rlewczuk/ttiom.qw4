// SPDX-License-Identifier: Apache-2.0

#include "moe_step_kit.hpp"

#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "../../placement/placement_test.hpp"
#include "moe/adapters.hpp"
#include "moe/testing.hpp"
#include "ttiom/loader/gguf_set.hpp"
#include "ttiom/reader/replicas.hpp"

namespace ttiom::test::moe {

namespace {

// The first n CPUs of the affinity other than 0 and 1 (the step thread's and the Expert Cache's I/O CPU).
std::vector<int> pool_cpus(int n) {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) {
        throw std::runtime_error("make_moe_step: sched_getaffinity failed");
    }
    std::vector<int> cpus;
    for (int c = 2; c < CPU_SETSIZE && static_cast<int>(cpus.size()) < n; ++c) {
        if (CPU_ISSET(c, &set)) {
            cpus.push_back(c);
        }
    }
    if (static_cast<int>(cpus.size()) < n) {
        throw std::invalid_argument(
            "make_moe_step: the affinity has " + std::to_string(cpus.size()) + " CPUs besides 0 and 1, not " +
            std::to_string(n));
    }
    return cpus;
}

placement::Config forced_profile(const ModelDir& dir, placement::Config c) {
    c.profile.shipped_only = true;
    c.profile.read_only = true;
    if (c.profile.shipped.empty()) {
        c.profile.shipped = dir.shipped_profile();
    }
    if (c.profile.learned.empty()) {
        c.profile.learned = dir.learned_profile();
    }
    return c;
}

placement::Config forced_profile(const GgufSet& model, placement::Config c) {
    c.profile.shipped_only = true;
    c.profile.read_only = true;
    const std::filesystem::path dir = model.shard_paths()[0].parent_path();
    if (c.profile.shipped.empty()) {
        c.profile.shipped = dir / "usage-profile.shipped";
    }
    if (c.profile.learned.empty()) {
        c.profile.learned = dir / "usage-profile.learned";
    }
    return c;
}

ExpertCacheConfig kit_cache(ExpertCacheConfig c) {
    if (c.cpus.empty()) {
        c.cpus = {1};
    }
    return c;
}

constexpr std::uint64_t kSmallHostBytes = std::uint64_t{8} << 30;  // KitHost::small: 8 GiB

// The kit's Host Cache classes over the form's slot bytes, floor = the Host Pack's reader lanes + the pool's CPUs (as
// ENGINE's ledger_inputs): 8 GiB, or (full) every record plus each class's floor. Any size above the floors gives the
// same outputs; only the test time depends on it.
placement::HostBudget kit_budget(
    KitHost host,
    int layers,
    int experts,
    const host::HostForm& form,
    const reader::Reader& reader,
    std::size_t pool_size,
    const placement::UsageProfile& profile) {
    std::vector<std::uint64_t> slot_bytes;
    slot_bytes.reserve(static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts));
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            slot_bytes.push_back(form.slot_bytes(l, e));
        }
    }
    const reader::Pack pack = reader::file_pack(form.locate(0, 0).file);
    const auto floor = static_cast<std::uint32_t>(reader.lanes(pack)) + static_cast<std::uint32_t>(pool_size);
    std::uint64_t bytes = kSmallHostBytes;
    if (host == KitHost::full) {
        const std::set<std::uint64_t> sizes(slot_bytes.begin(), slot_bytes.end());
        bytes = 0;
        for (const std::uint64_t b : slot_bytes) {
            bytes += b;
        }
        for (const std::uint64_t b : sizes) {
            bytes += std::uint64_t{floor} * b;
        }
    }
    return placement::host_classes(bytes, slot_bytes, floor, profile);
}

HostCacheConfig kit_host_config(int layers, int experts) {
    return {
        .layers = static_cast<std::uint16_t>(layers),
        .experts = static_cast<std::uint16_t>(experts),
        .lock = false,
        .fill_cpus = {1}};
}

// KitHost::small runs the miss path (HOST-TIER § Tests and runs): no fill, so every non-Hot expert starts Offline.
// The caller's host_cache_loaded runs, then `loaded` is set.
MoeOptions kit_moe(MoeOptions o, KitHost host, const std::shared_ptr<std::promise<void>>& loaded) {
    o.host_fill = host == KitHost::full;
    o.host_cache_loaded = [inner = std::move(o.host_cache_loaded), loaded](const HostCacheLoadReport& r) {
        if (inner) {
            inner(r);
        }
        loaded->set_value();
    };
    return o;
}

// The caller's shape, checked against the Coded Pack or GgufSet the backend and the Host Cache are sized from.
const ttiom::moe::MoeShape& checked_shape(const ModelDir& dir, const KitForm& form) {
    const ttiom::moe::MoeShape& s = form.shape;
    if (s.layers != dir.coded_pack().layers() || s.experts != dir.coded_pack().experts()) {
        throw std::logic_error(
            "make_moe_step: the shape has " + std::to_string(s.layers) + " layers × " + std::to_string(s.experts) +
            " experts, the Coded Pack " + std::to_string(dir.coded_pack().layers()) + " × " +
            std::to_string(dir.coded_pack().experts()));
    }
    return s;
}

const ttiom::moe::MoeShape& checked_shape(const GgufSet& model, const ttiom::moe::MoeShape& s) {
    if (s.layers != model.layers() || s.experts != model.experts()) {
        throw std::logic_error(
            "make_moe_step: the shape has " + std::to_string(s.layers) + " layers × " + std::to_string(s.experts) +
            " experts, the GgufSet " + std::to_string(model.layers()) + " × " + std::to_string(model.experts()));
    }
    return s;
}

}  // namespace

MoeStepKit::MoeStepKit(const ModelDir& dir, const KitForm& kf, const MoeStepOptions& o, std::vector<int> cpus) :
    shape_(checked_shape(dir, kf)),
    cache_(kit_cache(o.cache)),
    placement_(forced_profile(dir, o.placement)),
    pool_(std::make_unique<host::ThreadPool>(host::ThreadPoolOptions{.cpus = std::move(cpus)})),
    profile_(placement::UsageProfile::load(
        {.shipped = placement_.profile.shipped,
         .learned = placement_.profile.learned,
         .read_only = true,
         .shipped_only = true})),
    device_form_(ttiom::moe::make_device_form(kf.kind, dir)),
    reader_(reader::Replicas::open(dir, *device_form_.pack, {}).files(), reader::ReaderConfig{.cpus = {1}}),
    host_config_(kit_host_config(dir.coded_pack().layers(), dir.coded_pack().experts())),
    form_(host::make_host_form(kf.kind, dir, shape_)),
    host_(o.host),
    host_budget_(kit_budget(
        o.host,
        dir.coded_pack().layers(),
        dir.coded_pack().experts(),
        *form_,
        reader_,
        static_cast<std::size_t>(pool_->size()),
        profile_)),
    step_(ttiom::moe::testing::make(
        ttiom::moe::make_backend(shape_, *form_, device_form_, *pool_, cache_, reader_, host_config_),
        shape_,
        ttiom::moe::make_policy(placement_, o.moe),
        profile_,
        o.trace,
        kit_moe(o.moe, o.host, loaded_),
        host_budget_)) {}

MoeStepKit::MoeStepKit(
    const GgufSet& model, const ttiom::moe::MoeShape& shape, const MoeStepOptions& o, std::vector<int> cpus) :
    shape_(checked_shape(model, shape)),
    cache_(kit_cache(o.cache)),
    placement_(forced_profile(model, o.placement)),
    pool_(std::make_unique<host::ThreadPool>(host::ThreadPoolOptions{.cpus = std::move(cpus)})),
    profile_(placement::UsageProfile::load(
        {.shipped = placement_.profile.shipped,
         .learned = placement_.profile.learned,
         .read_only = true,
         .shipped_only = true})),
    device_form_(ttiom::moe::make_device_form(model)),
    reader_(reader::Replicas::open(model, {}).files(), reader::ReaderConfig{.cpus = {1}}),
    host_config_(kit_host_config(model.layers(), model.experts())),
    form_(host::make_host_form(model, shape_)),
    host_(o.host),
    host_budget_(kit_budget(
        o.host, model.layers(), model.experts(), *form_, reader_, static_cast<std::size_t>(pool_->size()), profile_)),
    gguf_(&model),
    step_(ttiom::moe::testing::make(
        ttiom::moe::make_backend(shape_, *form_, model, device_form_, *pool_, cache_, reader_, host_config_),
        shape_,
        ttiom::moe::make_policy(placement_, o.moe),
        profile_,
        o.trace,
        kit_moe(o.moe, o.host, loaded_),
        host_budget_)) {}

struct MoeStepKit::MappedPack {
    std::filesystem::path path;
    std::byte* base = nullptr;
    std::size_t bytes = 0;

    explicit MappedPack(std::filesystem::path p) : path(std::move(p)) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            throw std::runtime_error(path.string() + ": open: " + std::strerror(errno));
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            const int e = errno;
            ::close(fd);
            throw std::runtime_error(path.string() + ": fstat: " + std::strerror(e));
        }
        bytes = static_cast<std::size_t>(st.st_size);
        void* m = ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        const int e = errno;
        ::close(fd);
        if (m == MAP_FAILED) {
            throw std::runtime_error(path.string() + ": mmap: " + std::strerror(e));
        }
        base = static_cast<std::byte*>(m);
    }
    ~MappedPack() { ::munmap(base, bytes); }
    MappedPack(const MappedPack&) = delete;
    MappedPack& operator=(const MappedPack&) = delete;

    const std::byte* at(std::uint64_t offset) const {
        if (offset >= bytes) {
            throw std::out_of_range(path.string() + ": offset " + std::to_string(offset) + " past the end");
        }
        return base + offset;
    }
};

MoeStepKit::~MoeStepKit() = default;

MoeStep& MoeStepKit::step() { return *step_; }
host::ThreadPool& MoeStepKit::pool() { return *pool_; }
placement::UsageProfile& MoeStepKit::profile() { return profile_; }
const host::HostForm& MoeStepKit::form() { return *form_; }
const ttiom::moe::DeviceForm& MoeStepKit::device_form() const { return device_form_; }
KitHost MoeStepKit::host() const { return host_; }
void MoeStepKit::wait_host_cache_loaded() { loaded_future_.wait(); }
const std::byte* MoeStepKit::record(int layer, int expert) {
    if (gguf_ != nullptr) {
        const auto key = std::make_pair(layer, expert);
        if (const auto it = gguf_records_.find(key); it != gguf_records_.end()) {
            return it->second.data();
        }
        std::vector<std::byte> buf;
        io::AlignedBuffer tmp(4096);
        for (const Matrix m : {Matrix::gate, Matrix::up, Matrix::down}) {
            const FileRange r = gguf_->expert_slice(layer, m, expert);
            const auto bytes = gguf_->read(r, tmp);
            buf.insert(buf.end(), bytes.begin(), bytes.end());
        }
        return gguf_records_.emplace(key, std::move(buf)).first->second.data();
    }
    const FileRange r = form_->locate(layer, expert);
    if (!map_) {
        map_ = std::make_unique<MappedPack>(device_form_.pack->reader(0).path());
    }
    return map_->at(r.offset);
}

int pool_cpus_available() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) {
        throw std::runtime_error("pool_cpus_available: sched_getaffinity failed");
    }
    int n = 0;
    for (int c = 2; c < CPU_SETSIZE; ++c) {
        n += CPU_ISSET(c, &set) ? 1 : 0;
    }
    return n;
}

std::vector<int> clamp_pools(const std::vector<int>& wanted, int available, std::vector<std::string>* notes) {
    const std::string why = ": the affinity has " + std::to_string(available) + " CPUs besides 0 and 1";
    std::vector<int> out;
    for (const int w : wanted) {
        const int n = std::min(w, available);
        if (n <= 0 || std::find(out.begin(), out.end(), n) != out.end()) {
            if (notes != nullptr) {
                notes->push_back("pool " + std::to_string(w) + " skipped" + why);
            }
            continue;
        }
        if (n != w && notes != nullptr) {
            notes->push_back("pool " + std::to_string(w) + " clamped to " + std::to_string(n) + why);
        }
        out.push_back(n);
    }
    return out;
}

std::unique_ptr<MoeStepKit> make_moe_step(const ModelDir& dir, const KitForm& form, const MoeStepOptions& options) {
    (void)checked_shape(dir, form);  // the logic_error before the pool's invalid_argument
    return std::unique_ptr<MoeStepKit>(new MoeStepKit(dir, form, options, pool_cpus(options.pool_size)));
}

std::unique_ptr<MoeStepKit> make_moe_step(
    const GgufSet& model, const ttiom::moe::MoeShape& shape, const MoeStepOptions& options) {
    (void)checked_shape(model, shape);  // the logic_error before the pool's invalid_argument
    return std::unique_ptr<MoeStepKit>(new MoeStepKit(model, shape, options, pool_cpus(options.pool_size)));
}

std::unique_ptr<MoeStepKit> kit_or_skip(const ModelDir& dir, const KitForm& form, const MoeStepOptions& o) {
    try {
        return make_moe_step(dir, form, o);
    } catch (const std::invalid_argument& e) {
        std::cerr << "skipped: " << e.what() << "\n";
        std::exit(77);
    }
}

std::unique_ptr<MoeStepKit> kit_or_skip(
    const GgufSet& model, const ttiom::moe::MoeShape& shape, const MoeStepOptions& o) {
    try {
        return make_moe_step(model, shape, o);
    } catch (const std::invalid_argument& e) {
        std::cerr << "skipped: " << e.what() << "\n";
        std::exit(77);
    }
}

placement::CardPlacement forced_placement(const ttiom::moe::MoeShape& shape, const std::vector<std::vector<int>>& hot) {
    const int layers = shape.layers;
    if (std::cmp_not_equal(hot.size(), layers)) {
        throw std::invalid_argument(
            "forced_placement: " + std::to_string(hot.size()) + " layers, not " + std::to_string(layers));
    }
    placement::CardPlacement p;
    p.spare.assign(static_cast<std::size_t>(layers), 0);
    std::uint32_t id = 1;
    for (int l = 0; l < layers; ++l) {
        const std::vector<int>& experts = hot[l];
        if (std::set<int>(experts.begin(), experts.end()).size() != experts.size()) {
            throw std::invalid_argument("forced_placement: layer " + std::to_string(l) + " repeats an expert");
        }
        p.slots.push_back(static_cast<std::uint16_t>(experts.size()));
        for (const int e : experts) {
            if (e < 0 || e >= shape.experts) {
                throw std::invalid_argument(
                    "forced_placement: expert " + std::to_string(e) + " at layer " + std::to_string(l));
            }
            p.loads.push_back(
                {.id = id++,
                 .layer = static_cast<std::uint16_t>(l),
                 .expert = static_cast<placement::Expert>(e),
                 .replaces = -1});
        }
    }
    return p;
}

std::filesystem::path write_uniform_profile(const std::filesystem::path& path, int layers, int experts, int k) {
    if (layers <= 0 || experts <= 0 || k <= 0 || k > experts) {
        throw std::invalid_argument(
            "write_uniform_profile: " + std::to_string(layers) + " layers × " + std::to_string(experts) +
            " experts at k " + std::to_string(k));
    }
    const ttiom::test::placement::ProfileFile f{
        .layers = static_cast<std::uint32_t>(layers),
        .experts = static_cast<std::uint32_t>(experts),
        .k = static_cast<std::uint32_t>(k),
        .tokens = 0,
        .source = "uniform",
        .model = "synthetic",
        .counts = std::vector<std::uint64_t>(static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts), 1)};
    ttiom::test::placement::write_file(path, f.bytes());
    return path;
}

}  // namespace ttiom::test::moe
