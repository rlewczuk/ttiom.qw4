// SPDX-License-Identifier: Apache-2.0

// The commit follows Strata's cache_tick_swaps (ds4_model.cu L7000-7078): the incoming
// expert takes the spare, the outgoing expert's slot becomes the new spare.

#include "ttiom/cache/expert_cache.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/tensor/tensor_spec.hpp>
#include <ttnn/tensor/types.hpp>

#include "cache/device_slot_writer.hpp"
#include "cache/expert_table.hpp"
#include "cache/pipeline.hpp"
#include "cache/residency.hpp"

namespace ttiom {

namespace {

using cache::detail::Clock;
using placement::Result;

using cache::detail::ExpertTable;
using cache::detail::make_table;
using cache::detail::MatrixKind;

const char* const matrix_names[3] = {"gate", "up", "down"};

std::vector<std::uint64_t> slot_bytes_of(const ExpertTable& table) {
    std::vector<std::uint64_t> bytes;
    bytes.reserve(table.kinds.size());
    for (const auto& layer : table.kinds) {
        bytes.push_back(layer[0].bytes() + layer[1].bytes() + layer[2].bytes());
    }
    return bytes;
}

}  // namespace

struct ExpertCache::State {
    struct Pending {
        std::uint16_t layer;
        placement::Expert expert, replaces;
        std::uint16_t slot;
        bool load;
    };

    State(ExpertTable t, const placement::CardPlacement& placement, const ExpertCacheConfig& c) :
        table(std::move(t)), config(c), residency(check(placement, table), table.experts) {
        check_config();
    }

    static std::span<const std::uint16_t> check(const placement::CardPlacement& placement, const ExpertTable& table) {
        if (placement.slots.size() != static_cast<std::size_t>(table.layers)) {
            throw std::invalid_argument(
                "Expert Cache: the Placement has " + std::to_string(placement.slots.size()) +
                " layers, the Coded Pack " + std::to_string(table.layers));
        }
        return placement.slots;
    }

    std::uint32_t page_bytes() const {
        return table.kinds.empty() ? cache::detail::kCodedPageBytes : table.kinds[0][0].page_bytes;
    }

    void check_config() const {
        const std::uint32_t page = page_bytes();
        const std::size_t unit = std::lcm<std::size_t>(page, io::AlignedBuffer::alignment);
        if (config.part_bytes < unit) {
            throw std::invalid_argument(
                "Expert Cache: reader.part_kib holds less than " + std::to_string(unit) + " bytes");
        }
        const std::uint64_t part_unit = cache::detail::Pipeline::part_unit(config.part_bytes, page);
        for (const auto& layer : table.kinds) {
            for (const auto& k : layer) {
                const std::uint64_t need = std::max(k.in_strip_bytes, k.out_strip_bytes);
                if (part_unit < need) {
                    throw std::invalid_argument(
                        "Expert Cache: reader.part_kib (" + std::to_string(part_unit) +
                        " B) is smaller than one 32-row strip (" + std::to_string(need) + " B)");
                }
            }
        }
        if (config.write_bytes < page) {
            throw std::invalid_argument("Expert Cache: cache.write_kib is smaller than one page");
        }
    }

    void take_loads(const placement::CardPlacement& placement) {
        std::vector<std::uint16_t> next(residency.layers(), 0);
        for (const placement::Promotion& p : placement.loads) {
            check_range(p.layer, p.expert);
            if (next[p.layer] >= residency.slot_count(p.layer) || residency.promoting(p.layer, p.expert)) {
                throw std::invalid_argument(
                    "Expert Cache: initial load " + std::to_string(p.id) + " of layer " + std::to_string(p.layer) +
                    " does not fit its slots or repeats an expert");
            }
            const std::uint16_t slot = next[p.layer]++;
            residency.take(p.layer, slot);  // the i-th load of a layer lands in slot i
            residency.set_promoting(p.layer, p.expert, true);
            if (!pending.emplace(p.id, Pending{p.layer, p.expert, -1, slot, true}).second) {
                throw std::invalid_argument("Expert Cache: initial load id " + std::to_string(p.id) + " repeats");
            }
            loads.push_back(p);
        }
    }

    void start(cache::SlotWriter& w, cache::ExpertReader& r) {
        writer = &w;
        const bool needs_convert = !cache::detail::is_card_source_mode(table.mode);
        pipeline = std::make_unique<cache::detail::Pipeline>(config, *writer, r, page_bytes(), needs_convert);
    }

    void check_range(int layer, int expert) const {
        if (layer < 0 || layer >= residency.layers() || expert < 0 || expert >= residency.experts()) {
            throw std::invalid_argument(
                "Expert Cache: layer " + std::to_string(layer) + " expert " + std::to_string(expert) +
                " is out of range");
        }
    }

    std::shared_ptr<cache::detail::Job> job(
        std::uint32_t id, const Pending& p, bool load, std::span<const std::byte> copy = {}) const {
        auto j = std::make_shared<cache::detail::Job>();
        j->id = id;
        j->layer = p.layer;
        j->slot = p.slot;
        j->load = load;
        j->mode = table.mode;
        j->applied = Clock::now();
        j->pack = &table.expert(p.layer, p.expert);
        j->copy = copy;
        return j;
    }

    // Every check of apply() before any change: ranges, ids not already pending or repeated, and the copies.
    void validate(const placement::Decisions& d, std::span<const cache::HostCopy> copies) const {
        for (std::size_t i = 0; i < d.promote.size(); ++i) {
            const placement::Promotion& p = d.promote[i];
            check_range(p.layer, p.expert);
            if (p.replaces >= 0) {
                check_range(p.layer, p.replaces);
            }
            bool repeated = pending.count(p.id) != 0;
            for (std::size_t j = 0; j < i && !repeated; ++j) {
                repeated = d.promote[j].id == p.id;
            }
            if (repeated) {
                throw std::invalid_argument("Expert Cache: Promotion id " + std::to_string(p.id) + " is in use");
            }
        }
        for (const placement::Eviction& e : d.evict) {
            check_range(e.layer, e.expert);
        }
        for (std::size_t i = 0; i < copies.size(); ++i) {
            const cache::HostCopy& c = copies[i];
            const auto p =
                std::find_if(d.promote.begin(), d.promote.end(), [&](const auto& q) { return q.id == c.id; });
            const std::string what = "Expert Cache: the copy of Promotion " + std::to_string(c.id);
            if (p == d.promote.end()) {
                throw std::invalid_argument(what + " names no Promotion of these Decisions");
            }
            for (std::size_t j = 0; j < i; ++j) {
                if (copies[j].id == c.id) {
                    throw std::invalid_argument(what + " is given twice");
                }
            }
            const std::uint64_t size = table.expert(p->layer, p->expert).copy_bytes;
            if (c.bytes.size() != size) {
                throw std::invalid_argument(
                    what + " has " + std::to_string(c.bytes.size()) + " bytes, its region " + std::to_string(size));
            }
        }
    }

    void reject(std::uint32_t id) {
        results.push_back({id, Result::Status::cancelled, 0, 0, 0, 0});
        ++stats.rejected;
    }

    void promote(const placement::Promotion& p, std::span<const std::byte> copy) {
        if (frozen || residency.hot(p.layer, p.expert) || residency.promoting(p.layer, p.expert) ||
            (p.replaces >= 0 && !residency.hot(p.layer, p.replaces))) {
            reject(p.id);
            return;
        }
        const auto slot = residency.take_free(p.layer);
        if (!slot) {
            reject(p.id);
            return;
        }
        residency.set_promoting(p.layer, p.expert, true);
        const Pending entry{p.layer, p.expert, p.replaces, *slot, false};
        pending.emplace(p.id, entry);
        pipeline->push(job(p.id, entry, false, copy));
    }

    // A queued Promotion is dropped and reported now; one in flight reports itself when it stops.
    void cancel(std::uint32_t id) {
        auto it = pending.find(id);
        if (it == pending.end()) {
            return;  // unknown or already reported
        }
        if (it->second.load && !loads_started) {  // never queued: start_initial_load() skips it
            loads.erase(std::find_if(loads.begin(), loads.end(), [id](const auto& p) { return p.id == id; }));
            ++loads_cancelled;
        } else if (pipeline->cancel(id) != cache::detail::Pipeline::Cancel::queued) {
            return;  // in flight: it reports itself when it stops
        }
        residency.release(it->second.layer, it->second.slot);
        residency.set_promoting(it->second.layer, it->second.expert, false);
        pending.erase(it);
        results.push_back({id, Result::Status::cancelled, 0, 0, 0, 0});
        ++stats.cancelled;
    }

    void evicted(std::uint16_t layer, std::uint16_t slot) {
        writer->freed(layer, slot);
        ++stats.evictions;
    }

    // The body of commit(): Evictions, then the finished Promotions in the order they finished.
    void absorb() {
        if (config.warn) {
            for (const std::string& notice : pipeline->take_pin_errors()) {
                config.warn("reader_cpus_ignored", notice);
            }
        }
        for (const placement::Eviction& e : evictions) {
            if (auto slot = residency.evict(e.layer, e.expert)) {
                evicted(e.layer, *slot);
            }
        }
        evictions.clear();
        for (cache::detail::Finished& f : pipeline->take_finished()) {
            auto it = pending.find(f.id);
            const Pending p = it->second;
            pending.erase(it);
            residency.set_promoting(p.layer, p.expert, false);
            auto status = f.status;
            if (status == Result::Status::done && frozen) {
                status = Result::Status::cancelled;  // nothing changes after freeze()
                if (f.has_ready) {
                    writer->dropped(f.id);
                }
            }
            if (status == Result::Status::done) {
                residency.make_hot(p.layer, p.expert, p.slot);
                if (p.replaces >= 0) {
                    if (auto slot = residency.evict(p.layer, p.replaces)) {
                        evicted(p.layer, *slot);
                    }
                }
                if (f.has_ready) {
                    writer->made_hot(f.id);
                }
                ++stats.done;
                stats.bytes += f.bytes;
                stats.from_host += f.from_host ? 1 : 0;
                stats.read_ms += f.read_ms;
                stats.upload_ms += f.upload_ms;
                stats.total_ms += f.total_ms;
            } else {
                residency.release(p.layer, p.slot);
                if (status == Result::Status::failed) {
                    ++stats.failed;
                    if (config.warn) {
                        config.warn(
                            "promotion_failed",
                            "layer " + std::to_string(p.layer) + " expert " + std::to_string(p.expert) + ": " +
                                f.cause);
                    }
                } else {
                    ++stats.cancelled;
                }
            }
            results.push_back({f.id, status, f.bytes, f.queue_ms, f.read_ms, f.upload_ms});
        }
    }

    void init_device(ttnn::MeshDevice& device, const placement::CardPlacement& placement, cache::ExpertReader& reader) {
        const int layers = table.layers;
        tensors.resize(layers);
        std::vector<std::array<std::uint64_t, 3>> bytes(layers);
        // [1, S_l, P, page_words] UINT32 ROW_MAJOR: one page per row (144 words for bfp4_b, 272 for coded/bfp8_b).
        const tt::tt_metal::TensorLayout layout(
            tt::tt_metal::DataType::UINT32,
            tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
            tt::tt_metal::MemoryConfig{});
        for (int l = 0; l < layers; ++l) {
            SlotTensors& t = tensors[l];
            t.count = placement.slots[l];
            for (int m = 0; m < 3; ++m) {
                const MatrixKind& k = table.kinds[l][m];
                bytes[l][m] = k.bytes();
                if (t.count == 0) {
                    continue;
                }
                const tt::tt_metal::TensorSpec spec(ttnn::Shape({1, t.count, k.pages, k.page_words()}), layout);
                try {
                    (m == 0 ? t.gate : m == 1 ? t.up : t.down) = ttnn::create_device_tensor(spec, &device);
                } catch (const std::exception& e) {
                    throw std::runtime_error(
                        "Expert Cache: layer " + std::to_string(l) + ": cannot allocate " + std::to_string(t.count) +
                        " " + matrix_names[m] + " slots: " + e.what());
                }
            }
        }
        owned_writer = std::make_unique<cache::detail::DeviceSlotWriter>(device, tensors, std::move(bytes));
        take_loads(placement);
        start(*owned_writer, reader);
    }

    void init_host(const placement::CardPlacement& placement, cache::SlotWriter& w, cache::ExpertReader& reader) {
        tensors.resize(table.layers);
        for (int l = 0; l < table.layers; ++l) {
            tensors[l].count = placement.slots[l];
        }
        take_loads(placement);
        start(w, reader);
    }

    ExpertTable table;
    ExpertCacheConfig config;
    cache::detail::Residency residency;
    std::vector<SlotTensors> tensors;
    std::unique_ptr<cache::SlotWriter> owned_writer;
    cache::SlotWriter* writer = nullptr;
    std::unordered_map<std::uint32_t, Pending> pending;
    std::vector<placement::Promotion> loads;
    std::vector<placement::Eviction> evictions;
    std::vector<Result> results;
    ExpertCacheStats stats;
    bool frozen = false;
    bool loads_started = false;
    std::uint32_t loads_cancelled = 0;                  // before start_initial_load()
    std::unique_ptr<cache::detail::Pipeline> pipeline;  // declared last: its thread stops first
};

std::vector<std::uint64_t> ExpertCache::slot_bytes(const GgufSet& set) { return slot_bytes_of(make_table(set)); }

std::uint64_t ExpertCache::staging_bytes(const ExpertCacheConfig& config) {
    // 4 read staging buffers + 1 conversion output buffer.
    return std::uint64_t{cache::detail::Pipeline::staging_buffers + 1} *
           cache::detail::Pipeline::part_unit(config.part_bytes);
}

namespace {

placement::CardBudget budgets_for(
    ttnn::MeshDevice& device, std::vector<std::uint64_t> slots, const ExpertCacheConfig& config) {
    placement::CardBudget budgets{0, std::move(slots)};
    if (config.budget_mib) {
        budgets.cache_bytes = *config.budget_mib << 20;
        return budgets;
    }
    // The statistics are per bank (ARCH E4).
    const auto type = tt::tt_metal::BufferType::DRAM;
    const auto& allocator = device.allocator();
    const std::uint64_t free =
        std::uint64_t{allocator->get_statistics(type).total_free_bytes} * allocator->get_num_banks(type);
    const std::uint64_t reserve = config.reserve_mib << 20;
    budgets.cache_bytes = free > reserve ? free - reserve : 0;
    return budgets;
}

}  // namespace

placement::CardBudget ExpertCache::budgets(
    ttnn::MeshDevice& device, const GgufSet& set, const ExpertCacheConfig& config) {
    return budgets_for(device, slot_bytes(set), config);
}

ExpertCache::ExpertCache(
    ttnn::MeshDevice& device,
    const GgufSet& set,
    const placement::CardPlacement& placement,
    const ExpertCacheConfig& config,
    cache::ExpertReader& reader) :
    state_(std::make_unique<State>(make_table(set), placement, config)) {
    state_->init_device(device, placement, reader);
}

ExpertCache::ExpertCache(
    const GgufSet& set,
    const placement::CardPlacement& placement,
    const ExpertCacheConfig& config,
    cache::SlotWriter& writer,
    cache::ExpertReader& reader) :
    state_(std::make_unique<State>(make_table(set), placement, config)) {
    state_->init_host(placement, writer, reader);
}

ExpertCache::~ExpertCache() {
    State& s = *state_;
    s.pipeline.reset();
    for (const auto& [id, p] : s.pending) {
        s.writer->dropped(id);
    }
    s.writer->finish();
}

void ExpertCache::start_initial_load(std::function<void(const InitialLoadReport&)> done) {
    State& s = *state_;
    if (s.loads_started) {
        throw std::logic_error("Expert Cache: start_initial_load() called twice");
    }
    s.loads_started = true;
    s.pipeline->start_loads(s.loads.size(), s.loads_cancelled, std::move(done));
    if (!cache::detail::is_card_source_mode(s.table.mode)) {
        for (const placement::Promotion& p : s.loads) {
            s.pipeline->push(s.job(p.id, s.pending.at(p.id), true));
        }
        return;
    }

    // Group Card File initial loads by layer (preserving per-layer slot order from take_loads())
    // and coalesce maximal runs contiguous in both slot and disk offset up to unit_.
    std::vector<std::vector<const placement::Promotion*>> by_layer(static_cast<std::size_t>(s.table.layers));
    for (const placement::Promotion& p : s.loads) {
        by_layer[p.layer].push_back(&p);
    }
    const std::uint64_t unit = cache::detail::Pipeline::part_unit(s.config.part_bytes, s.page_bytes());
    const auto is_contiguous = [&](const placement::Promotion& prev, const placement::Promotion& cur) {
        const State::Pending& pp = s.pending.at(prev.id);
        const State::Pending& cp = s.pending.at(cur.id);
        if (cp.slot != pp.slot + 1U) {
            return false;
        }
        const cache::detail::ExpertSource& ps = s.table.expert(prev.layer, prev.expert);
        const cache::detail::ExpertSource& cs = s.table.expert(cur.layer, cur.expert);
        for (int m = 0; m < 3; ++m) {
            const FileRange& pr = ps.matrices[m].bytes;
            const FileRange& cr = cs.matrices[m].bytes;
            if (cr.file != pr.file || cr.offset != pr.offset + pr.size) {
                return false;
            }
        }
        return true;
    };
    for (int l = 0; l < s.table.layers; ++l) {
        const auto& layer_loads = by_layer[static_cast<std::size_t>(l)];
        if (layer_loads.empty()) {
            continue;
        }
        const auto& kinds = s.table.kinds[static_cast<std::size_t>(l)];
        const std::uint64_t max_matrix_bytes = std::max({kinds[0].bytes(), kinds[1].bytes(), kinds[2].bytes()});
        const std::size_t max_k =
            max_matrix_bytes > 0 ? std::max<std::size_t>(1U, static_cast<std::size_t>(unit / max_matrix_bytes)) : 1U;
        for (std::size_t i = 0; i < layer_loads.size();) {
            std::size_t j = i + 1;
            while (j < layer_loads.size() && (j - i) < max_k && is_contiguous(*layer_loads[j - 1], *layer_loads[j])) {
                ++j;
            }
            if (j - i == 1) {
                const placement::Promotion& p = *layer_loads[i];
                s.pipeline->push(s.job(p.id, s.pending.at(p.id), true));
            } else {
                const placement::Promotion& first = *layer_loads[i];
                auto batch_job = s.job(first.id, s.pending.at(first.id), true);
                batch_job->batch.reserve(j - i);
                for (std::size_t k = i; k < j; ++k) {
                    const placement::Promotion& p = *layer_loads[k];
                    const State::Pending& pend = s.pending.at(p.id);
                    batch_job->batch.push_back(
                        cache::detail::BatchItem{p.id, pend.slot, &s.table.expert(p.layer, p.expert)});
                }
                s.pipeline->push(std::move(batch_job));
            }
            i = j;
        }
    }
}

void ExpertCache::wait_initial_load() {
    State& s = *state_;
    if (!s.loads_started) {
        throw std::logic_error("Expert Cache: wait_initial_load() before start_initial_load()");
    }
    if (!s.pipeline->gate().is_open()) {
        throw std::logic_error("Expert Cache: wait_initial_load() while writes are paused");
    }
    s.pipeline->wait_loads();
    s.absorb();
}

void ExpertCache::pause_writes() { state_->pipeline->gate().close(); }

void ExpertCache::resume_writes() { state_->pipeline->gate().open(); }

void ExpertCache::freeze() {
    State& s = *state_;
    s.frozen = true;
    s.evictions.clear();
    std::vector<std::uint32_t> ids;
    ids.reserve(s.pending.size());
    for (const auto& [id, p] : s.pending) {
        ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    for (std::uint32_t id : ids) {
        s.cancel(id);
    }
}

void ExpertCache::apply(const placement::Decisions& decisions, std::span<const cache::HostCopy> copies) {
    State& s = *state_;
    s.validate(decisions, copies);
    if (!s.frozen) {
        for (std::uint32_t id : decisions.cancel) {
            s.cancel(id);
        }
    }
    for (const placement::Promotion& p : decisions.promote) {
        const auto c = std::find_if(copies.begin(), copies.end(), [&](const auto& h) { return h.id == p.id; });
        s.promote(p, c == copies.end() ? std::span<const std::byte>{} : c->bytes);
    }
    if (!s.frozen) {
        s.evictions.insert(s.evictions.end(), decisions.evict.begin(), decisions.evict.end());
    }
}

std::vector<Result> ExpertCache::commit() {
    State& s = *state_;
    s.absorb();
    return std::exchange(s.results, {});
}

int ExpertCache::slot(int layer, int expert) const {
    state_->check_range(layer, expert);
    return state_->residency.slot(layer, expert);
}

std::span<const int> ExpertCache::residency(int layer) const {
    state_->check_range(layer, 0);
    return state_->residency.map(layer);
}

const SlotTensors& ExpertCache::slots(int layer) const {
    state_->check_range(layer, 0);
    return state_->tensors[layer];
}

ExpertCacheStats ExpertCache::stats() const { return state_->stats; }

}  // namespace ttiom
