// SPDX-License-Identifier: Apache-2.0

// MoeStep's narrow seams over the Expert Cache, the Host Cache, both Expert FFNs and MOE's own device work, so that its
// logic runs on the host with fakes (src/moe/testing.hpp); src/moe/adapters.cpp holds the real ones.

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/moe/drafter_experts.hpp"
#include "ttiom/ops/route_topk.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom::moe {

class HotSeam {  // HotExpertFfn
public:
    virtual ~HotSeam() = default;
    virtual std::uint64_t scan_bytes(int slots) const = 0;
    virtual std::uint64_t table_bytes(int slots) const = 0;  // one prefill table set's (prefill_table_bytes)
    virtual void allocate_scan(std::span<const std::uint16_t> slots, int sets) = 0;
    // `set`: a Prefill Sweep chunk's table set, 0 outside sweeps.
    virtual int write_picks(
        int layer, int R, std::span<const HotPick> picks, int set, std::uint64_t* bytes = nullptr) = 0;
    virtual int variants(int layer) const = 0;  // the 32-row shape's, after allocate_scan
    virtual int variant(int layer) const = 0;   // the last 32-row write_picks' choice
    virtual void invalidate_compact(int /*layer*/) {}
    // The compact G-bucket table views of variant 1 .. variants(layer) - 1; nullopt on seams without compact tables.
    virtual std::optional<ops::RouteTopkBTable> compact_table(int /*layer*/, int /*variant*/) const {
        return std::nullopt;
    }
    virtual std::optional<HotExpertFfn::Bfp4GateUpView> bfp4_gate_up_view(
        int /*layer*/, const SlotTensors& /*slots*/, int /*variant*/) const {
        return std::nullopt;
    }
    virtual void enqueue(
        int layer,
        const SlotTensors& slots,
        const ttnn::Tensor& x,
        ttnn::Tensor& out,
        int set,
        int variant,
        const ttnn::Tensor* live_rows = nullptr,
        const HotExpertFfn::SharedExpertInput* shared = nullptr) = 0;
    virtual void enqueue_down_only(
        int layer,
        const SlotTensors& slots,
        const ttnn::Tensor& x,
        ttnn::Tensor& out,
        int set,
        int variant,
        const ttnn::Tensor* live_rows = nullptr,
        const HotExpertFfn::SharedExpertInput* shared = nullptr) {
        enqueue(layer, slots, x, out, set, variant, live_rows, shared);
    }
};

class ColdSeam {  // host::HostKernel
public:
    virtual ~ColdSeam() = default;
    // start returns at once; wait returns once y is complete (at once with no run in flight).
    virtual void start(
        int layer,
        std::span<const float> x,
        int n_rows,
        std::span<const host::ColdPick> picks,
        std::span<float> y,
        int spin_us,
        const host::WaveReads& waves) = 0;
    virtual host::JobTimes wait() = 0;
};

// A ColdSeam over a Host Form's kernel (src/moe/adapters.cpp): start and wait forward.
std::unique_ptr<ColdSeam> make_cold_seam(std::unique_ptr<host::HostKernel> kernel);

class CacheSeam {  // ExpertCache
public:
    virtual ~CacheSeam() = default;
    virtual int slot(int layer, int expert) const = 0;
    virtual const SlotTensors& slots(int layer) const = 0;
    virtual std::vector<placement::Result> commit() = 0;
    virtual void apply(const placement::Decisions&, std::span<const cache::HostCopy> copies) = 0;
    virtual void pause_writes() = 0;
    virtual void resume_writes() = 0;
    virtual void start_initial_load(std::function<void(const InitialLoadReport&)> done) = 0;
    virtual void wait_initial_load() = 0;
    virtual void freeze() = 0;
    virtual ExpertCache* real() = 0;  // nullptr on fakes
};

// HostCache's calls MOE makes, plus the record offsets that order the fill and the demand reads' results. Members as
// HostCache's.
class HostSeam {
public:
    virtual ~HostSeam() = default;
    virtual std::optional<HostSlot> find(int layer, int expert) const = 0;
    virtual HostCache::State state(const HostSlot&) const = 0;
    virtual std::uint8_t flags(const HostSlot&) const = 0;
    virtual bool failed(const HostSlot&) const = 0;
    virtual const std::atomic<bool>& landed(const HostSlot&) const = 0;
    virtual void demand(const HostSlot&) = 0;
    virtual void set_hot(int layer, int expert, bool hot) = 0;
    virtual std::vector<placement::Result> commit() = 0;
    virtual void set_heat(std::span<const float> heat) = 0;
    virtual void start_fill(
        std::span<const placement::Prefetch> host_loads, std::function<void(const HostCacheLoadReport&)> done) = 0;
    virtual void wait_fill() = 0;                                   // Reproducible Mode, before ready
    virtual std::uint64_t offset(int layer, int expert) const = 0;  // the record's offset in its pack
    virtual std::uint64_t size(int layer, int expert) const = 0;    // the record's size: a HostCopy's bytes
    virtual void pin(const HostSlot&) = 0;
    virtual void unpin(const HostSlot&) = 0;
    virtual void touch(const HostSlot&) = 0;
    virtual std::optional<HostSlot> lease(int layer, int expert) = 0;
    virtual std::optional<HostSlot> stream_slot(std::uint8_t cls) = 0;
    virtual void stream_head(const HostSlot&) = 0;
    virtual HostCache::Digest resident_digest() const = 0;
    virtual void end_stream(std::span<const HostSlot> slots) = 0;
    virtual reader::ReadRequest wave_read(const HostSlot&, int layer, int expert) const = 0;
    virtual std::array<reader::ReadRequest, 3> wave_reads(const HostSlot& s, int layer, int expert) const {
        return {wave_read(s, layer, expert), {}, {}};
    }
    virtual void end_waves(std::span<const std::pair<HostSlot, placement::ExpertRef>> last) = 0;
    virtual std::span<const placement::ExpertRef> transients() const = 0;
    virtual void check(const placement::Decisions&) const = 0;
    virtual void apply(const placement::Decisions&) = 0;
    // The slot's last demand-class read once its done has run, taken once: nullopt before, and after the take.
    virtual std::optional<reader::ReadResult> demand_result(const HostSlot&) = 0;
};

// The reads the Cold job submits for later waves (WAVES): reader::Reader's submit.
class ReaderSeam {
public:
    virtual ~ReaderSeam() = default;
    virtual reader::Ticket submit(reader::ReadRequest) = 0;
};

// MOE's own buffers and device work, per shape R (32 or chunk_tokens): the Hot sum (fp32 [1,1,R,dim] TILE) and the
// Cold staging (fp32 [1,1,R,dim] ROW_MAJOR), both zero-filled at allocation. The chunk shape has one Hot sum per
// Prefill Sweep chunk (`chunk`, docs/architecture.md § 4.4); the 32-row shape has chunk 0 only.
class DeviceWork {
public:
    virtual ~DeviceWork() = default;
    virtual ttnn::Tensor& hot_sum(int R, int chunk) = 0;
    virtual void zero_hot(int R, int chunk) = 0;  // device: the Hot sum = +0.0
    // host: staging rows [first_row, first_row + rows) = rows × dim values of src; an empty src writes zeros.
    virtual void write_cold(int R, int first_row, int rows, std::span<const float> src) = 0;
    virtual void combine(int R, int chunk, ttnn::Tensor& out) = 0;  // device: out = Hot sum + tilized staging, one add
    virtual void copy_hot(int R, int chunk, ttnn::Tensor& out) { combine(R, chunk, out); }  // device: out = Hot sum
    // device (eager startup transient): fold Cold staging into Direct16c L1 routed_l1.
    virtual void add_cold_to_l1(int /*R*/, ttnn::Tensor& /*routed_l1*/) {}
    virtual void wait_device() = 0;  // host: CQ0's work so far has finished
    virtual const ttnn::Tensor* slot_map() const = 0;
    virtual const ttnn::Tensor* eligibility() const = 0;
    virtual const ttnn::Tensor* picks_out(int m_live_cap = 1) const = 0;
    // device: one non-blocking CQ0 D2H of picks_out rows 0..39 (40 × m_live_cap × 64 B) into host; false when there is
    // no picks tensor (host fakes).
    virtual bool copy_picks_out(std::span<std::byte> /*host*/, int /*m_live_cap*/ = 1) { return false; }
    // device: one non-blocking CQ0 D2H of picks_out row 40 (64 B) into host; false when there is no picks tensor.
    virtual bool copy_drafter_picks_out(std::span<std::byte> /*host*/) { return false; }
    virtual void write_slot_map_row(int layer, std::span<const std::uint16_t> row) = 0;
    virtual void write_eligibility(std::span<const std::uint32_t> flags) = 0;
};

// Made once; prepare() asks it for the rest in the order of docs/architecture.md § 4.3 item 4.
class Backend {
public:
    virtual ~Backend() = default;
    virtual void bind(ttnn::MeshDevice& /*device*/) {}  // the public prepare(), before the rest
    // The Coded Pack's expert layers and count, and the picks per token (k) of its inference config.
    virtual placement::TraceDims dims() const = 0;
    virtual bool is_mxfp4() const { return false; }
    virtual bool is_bfp4_native() const { return false; }
    virtual bool supports_fused_l1() const { return is_mxfp4() || is_bfp4_native(); }
    virtual std::unique_ptr<HotSeam> make_hot(int max_rows) = 0;
    virtual std::unique_ptr<ColdSeam> make_cold(int max_rows) = 0;
    // chunk_sets: the chunk shape's Hot sums, W_max (1 without Prefill Sweeps).
    virtual std::unique_ptr<DeviceWork> make_device_work(int decode_rows, int chunk_tokens, int chunk_sets) = 0;
    virtual placement::CardBudget budgets() = 0;
    virtual std::uint64_t reserve_bytes() const { return 0; }
    virtual std::vector<placement::Drive> drives() const = 0;  // Budgets.drives: the reader's (Reader::drives)
    // Tick.io: the reader's snapshot, on the Step Thread only; drive_rate_bps is valid until the next call.
    virtual placement::IoSnapshot io() = 0;
    virtual std::unique_ptr<CacheSeam> make_cache(const placement::CardPlacement&) = 0;  // the last device allocation
    // The Drafter's experts from source's Drafter layer, on the device, filled (before budgets()); nullptr on fakes.
    virtual std::unique_ptr<DrafterExperts> make_drafter(const GgufSet& source) = 0;
    // 1-layer 32-row HotSeam for the Drafter in its own DeviceForm's HotKernel; nullptr without a Drafter.
    virtual std::unique_ptr<HotSeam> make_drafter_hot(int /*decode_rows*/, const DrafterExperts*) { return nullptr; }
    virtual std::unique_ptr<ReaderSeam> make_reader() = 0;
    virtual std::unique_ptr<HostSeam> make_host(const placement::HostBudget&) = 0;  // the region, locked
};

}  // namespace ttiom::moe
