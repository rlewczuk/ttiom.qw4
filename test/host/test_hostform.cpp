// SPDX-License-Identifier: Apache-2.0

// The Host-form seam (005-SSD-STREAMING/HOST-TIER/HOST-FORM): the MXFP4 HostKernel on synthetic records, landed
// gating, the wave-read hook, AllIdle and the job times. Nothing is written to disk.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "alloc_hook.hpp"
#include "host/gguf_host_form.hpp"
#include "host/sweep.hpp"
#include "host_test.hpp"
#include "mxfp4_fixture.hpp"
#include "sweep_harness.hpp"
#include "synthetic.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/moe/moe_shape.hpp"

using ttiom::host::ColdPick;
using ttiom::host::HostKernel;
using ttiom::host::JobTimes;
using ttiom::host::ThreadPool;
using ttiom::host::ThreadPoolOptions;
using ttiom::host::WaveRead;
using ttiom::host::WaveReads;
namespace hd = ttiom::host::detail;
namespace th = ttiom::test::host;

namespace {

constexpr int kDim = 5120;
constexpr int kInter = 2304;
constexpr int kExperts = th::mxfp4_experts;
constexpr int kMaxRows = 512;
constexpr double x_scale = 0.004;

struct Batch {
    int n_rows = 0;
    std::vector<float> x;
    std::vector<ColdPick> picks;
};

ttiom::moe::MoeShape shape() {
    return {
        .backbone_layers = th::mxfp4_layers,
        .experts = th::mxfp4_experts,
        .k = 6,
        .dim = kDim,
        .inter = kInter,
        .swiglu_limit = 10.0F};
}

ThreadPool& pool_of(int workers) {
    static ThreadPool one(th::pool_options(1));
    static ThreadPool many(th::pool_options(14));
    return workers == 1 ? one : many;
}

std::unique_ptr<HostKernel> kernel_on(ThreadPool& pool, int max_rows = kMaxRows) {
    return hd::make_uniform_gguf_kernel(ttiom::gguf::Type::MXFP4, shape(), pool, max_rows);
}

std::vector<ColdPick> with_records(std::vector<ColdPick> picks, int layer) {
    const auto& records = th::Mxfp4Records::get();
    for (auto& p : picks) {
        p.record = records.record(layer, p.expert);
    }
    return picks;
}

std::vector<float> run_kernel(
    HostKernel& k, int layer, const Batch& b, std::span<const ColdPick> picks, const WaveReads& waves = {}) {
    std::vector<float> y(static_cast<std::size_t>(b.n_rows) * kDim, 123.0F);
    k.start(layer, b.x, b.n_rows, picks, y, -1, waves);
    k.wait();
    return y;
}

struct Marks {
    std::array<std::atomic<bool>, kExperts> m{};
    explicit Marks(bool set = true) {
        for (auto& v : m) {
            v.store(set);
        }
    }
};

th::Slots slots_of(int layer) {
    return th::Slots(
        {th::mxfp4_record_bytes, [layer](int e) { return th::Mxfp4Records::get().record(layer, e); }}, kExperts);
}

std::vector<int> experts_of(const Batch& b) {
    std::vector<int> e;
    e.reserve(b.picks.size());
    for (const auto& p : b.picks) {
        e.push_back(p.expert);
    }
    std::sort(e.begin(), e.end());
    e.erase(std::unique(e.begin(), e.end()), e.end());
    return e;
}

Batch decode_batch(std::uint64_t seed) {
    Batch b;
    b.n_rows = 1;
    b.x = th::mxfp4_rows(1, kDim, x_scale, seed);
    th::Rng rng(seed + 1);
    for (int i = 0; i < 6; ++i) {
        b.picks.push_back({0, (i * 3) % kExperts, static_cast<float>(rng.uniform(0.05, 0.5))});
    }
    return b;
}

Batch one_expert_batch(std::uint64_t seed, int n_rows, int expert) {
    Batch b;
    b.n_rows = n_rows;
    b.x = th::mxfp4_rows(n_rows, kDim, x_scale, seed);
    th::Rng rng(seed + 1);
    for (int r = 0; r < n_rows; ++r) {
        b.picks.push_back({r, expert, static_cast<float>(rng.uniform(0.05, 0.5))});
    }
    return b;
}

// 4 rows over the 6 experts 1, 3, 6, 8, 11 and 14, every expert in 1 to 3 rows.
Batch six_experts_batch() {
    Batch b;
    b.n_rows = 4;
    b.x = th::mxfp4_rows(4, kDim, x_scale, 711);
    th::Rng rng(712);
    const int rows[6][3] = {{0, 1, -1}, {1, 2, 3}, {0, -1, -1}, {2, 3, -1}, {0, 1, 3}, {2, -1, -1}};
    const int experts[6] = {1, 3, 6, 8, 11, 14};
    for (int i = 0; i < 6; ++i) {
        for (const int r : rows[i]) {
            if (r >= 0) {
                b.picks.push_back({r, experts[i], static_cast<float>(rng.uniform(0.05, 0.5))});
            }
        }
    }
    return b;
}

}  // namespace

TEST_SUITE("hostform") {
    TEST_CASE("ColdPick keeps its aggregate initialiser; resident_done equals done outside marked jobs") {
        const ColdPick p{1, 2, 0.5F, 3};
        CHECK(p.record == nullptr);
        CHECK(p.landed == nullptr);
        ThreadPool& pool = pool_of(14);
        pool.run(3, [](std::size_t, int) {});
        const JobTimes t = pool.last_job();
        CHECK(t.resident_done == t.done);
        const Batch b = decode_batch(700);
        auto k = kernel_on(pool);
        std::vector<float> y(kDim);
        k->start(0, b.x, 1, with_records(b.picks, 0), y, -1, {});
        const JobTimes f = k->wait();
        CHECK(f.resident_done == f.done);
        k->start(0, b.x, 1, {}, y, -1, {});
        const JobTimes none = k->wait();
        CHECK(none.resident_done == none.done);
    }

    TEST_CASE("a row's bits in a Prefill Sweep's 8,192-row job equal its own 2,048-row chunk's") {
        constexpr int kChunk = 2048, kRows = 4 * kChunk;
        Batch big;
        big.n_rows = kRows;
        big.x = th::mxfp4_rows(kRows, kDim, x_scale, 720);
        th::Rng rng(721);
        for (int r = 0; r < kRows; ++r) {
            const int e = (r * 7) % kExperts;
            big.picks.push_back({r, e, static_cast<float>(rng.uniform(0.05, 0.5))});
            if (r % 2 == 1) {
                big.picks.push_back({r, (e + 5) % kExperts, static_cast<float>(rng.uniform(0.05, 0.5))});
            }
        }
        auto k = kernel_on(pool_of(14), kRows);
        const int layer = 1;
        const std::vector<float> y = run_kernel(*k, layer, big, with_records(big.picks, layer));
        for (const int c : {0, 3}) {
            CAPTURE(c);
            Batch chunk;
            chunk.n_rows = kChunk;
            const auto from = static_cast<std::ptrdiff_t>(c) * kChunk * kDim;
            chunk.x.assign(big.x.begin() + from, big.x.begin() + from + std::ptrdiff_t{kChunk} * kDim);
            for (ColdPick p : big.picks) {
                if (p.row >= c * kChunk && p.row < (c + 1) * kChunk) {
                    p.row -= c * kChunk;
                    chunk.picks.push_back(p);
                }
            }
            const std::vector<float> alone = run_kernel(*k, layer, chunk, with_records(chunk.picks, layer));
            CHECK(
                th::same_bits(std::span<const float>(y).subspan(static_cast<std::size_t>(from), alone.size()), alone));
        }
    }

    TEST_CASE("start refuses bad picks before writing y, refuses while in flight, and zeroes y without picks") {
        auto k = kernel_on(pool_of(14));
        const Batch b = decode_batch(705);
        const auto good = with_records(b.picks, 0);
        std::vector<float> y(kDim, 7.0F);
        const auto untouched = [&] { return std::all_of(y.begin(), y.end(), [](float v) { return v == 7.0F; }); };
        const auto refuses = [&](std::vector<ColdPick> picks, const WaveReads& waves = {}) {
            CHECK_THROWS_AS(k->start(0, b.x, 1, picks, y, -1, waves), std::invalid_argument);
            CHECK(untouched());
        };
        auto no_record = good;
        no_record[2].record = nullptr;
        refuses(no_record);
        // one expert, two rows: records or marks that differ
        Batch two = one_expert_batch(706, 2, 3);
        const auto two_good = with_records(two.picks, 0);
        std::vector<float> y2(std::size_t{2} * kDim, 7.0F);
        auto other_record = two_good;
        other_record[1].record = th::Mxfp4Records::get().record(0, 4);
        CHECK_THROWS_AS(k->start(0, two.x, 2, other_record, y2, -1, {}), std::invalid_argument);
        Marks marks;
        auto other_mark = two_good;
        other_mark[1].landed = &marks.m[0];
        CHECK_THROWS_AS(k->start(0, two.x, 2, other_mark, y2, -1, {}), std::invalid_argument);
        CHECK(std::all_of(y2.begin(), y2.end(), [](float v) { return v == 7.0F; }));
        auto bad_expert = good;
        bad_expert[0].expert = kExperts;
        refuses(bad_expert);
        CHECK_THROWS_AS(k->start(th::mxfp4_layers, b.x, 1, good, y, -1, {}), std::invalid_argument);

        k->start(0, b.x, 1, good, y, -1, {});
        CHECK_THROWS_AS(k->start(0, b.x, 1, good, y, -1, {}), std::logic_error);
        const JobTimes t = k->wait();
        CHECK(t.start <= t.first_task);
        CHECK(t.first_task <= t.done);

        std::fill(y.begin(), y.end(), 7.0F);
        k->start(0, b.x, 1, {}, y, -1, {});
        k->wait();
        CHECK(std::all_of(y.begin(), y.end(), [](float v) { return v == 0.0F && !std::signbit(v); }));
    }
}

TEST_SUITE("hostform") {
    // 64 splits × 3 orders on a plain pool and on a jittered one: 384 jobs of 4 rows, ~ms each, each against the
    // 14-worker pool's bits. 4 workers, not 14: every wait in a job spins without yielding, and under CPU load 14
    // spinners starve the lander thread the job waits on.
    TEST_CASE("ascending-id sums: every Host/Offline split and arrival order gives the all-resident bits") {
        const Batch b = six_experts_batch();
        const std::vector<int> experts = experts_of(b);
        REQUIRE(experts.size() == 6);
        const int layer = 1;
        const auto resident = with_records(b.picks, layer);
        auto k14 = kernel_on(pool_of(14));
        const auto want = run_kernel(*k14, layer, b, resident);
        ThreadPool plain(th::pool_options(4));
        ThreadPool jittered(th::pool_options(4, 2000, 200));
        auto kp = kernel_on(plain);
        auto kj = kernel_on(jittered);
        th::Slots slots = slots_of(layer);
        th::Rng rng(712);
        for (HostKernel* k : {kp.get(), kj.get()}) {
            int same = 0;
            int runs = 0;
            for (int split = 0; split < 64; ++split) {
                std::vector<int> offline;
                for (int i = 0; i < 6; ++i) {
                    if ((split >> i & 1) != 0) {
                        offline.push_back(experts[static_cast<std::size_t>(i)]);
                    }
                }
                for (int order = 0; order < 3; ++order) {
                    auto arrival = offline;
                    for (std::size_t i = arrival.size(); i > 1; --i) {
                        std::swap(arrival[i - 1], arrival[rng.below(i)]);
                    }
                    const auto picks = th::split_picks(resident, slots, offline);
                    std::atomic<bool> go{false};
                    std::thread t = th::arrive(slots, arrival, rng.next(), go);
                    std::vector<float> y(want.size(), 123.0F);
                    k->start(layer, b.x, b.n_rows, picks, y, -1, {});
                    go.store(true, std::memory_order_release);
                    k->wait();
                    t.join();
                    same += th::same_bits(y, want) ? 1 : 0;
                    ++runs;
                }
            }
            CHECK(same == runs);
        }
    }

    TEST_CASE("no head-of-line waiting: resident work ends before a late record lands") {
        auto k = kernel_on(pool_of(1));
        const Batch b = six_experts_batch();
        const int layer = 1;
        const auto resident = with_records(b.picks, layer);
        std::vector<float> want(static_cast<std::size_t>(b.n_rows) * kDim);
        k->start(layer, b.x, b.n_rows, resident, want, -1, {});
        const JobTimes plain = k->wait();
        CHECK(plain.resident_done == plain.done);
        // ≥ 50 ms, and well past the whole resident job (a sanitizer slows it ~10-20x)
        const auto late_by = std::max<std::chrono::steady_clock::duration>(
            std::chrono::milliseconds(50), 4 * (plain.done - plain.start));

        const int last = experts_of(b).back();
        th::Slots slots = slots_of(layer);
        const auto picks = th::split_picks(resident, slots, {last});
        std::chrono::steady_clock::time_point set_at;
        std::vector<float> y(want.size(), 123.0F);
        const auto t0 = std::chrono::steady_clock::now();
        std::thread late([&] {
            std::this_thread::sleep_until(t0 + late_by);
            std::memcpy(slots.slot(last), th::Mxfp4Records::get().record(layer, last), th::mxfp4_record_bytes);
            set_at = std::chrono::steady_clock::now();
            slots.mark(last).store(true, std::memory_order_release);
        });
        k->start(layer, b.x, b.n_rows, picks, y, -1, {});
        const JobTimes t = k->wait();
        late.join();
        CHECK(t.resident_done < set_at);
        CHECK(set_at < t.done);
        CHECK(t.first_task <= t.resident_done);
        CHECK(th::same_bits(y, want));
    }

    TEST_CASE("wave reads: chains of 1 and 2 reuses and two slots at once give the all-resident bits") {
        const Batch b = six_experts_batch();  // experts 1, 3, 6, 8, 11, 14
        const int layer = 0;
        const auto resident = with_records(b.picks, layer);
        auto k = kernel_on(pool_of(14));
        const auto want = run_kernel(*k, layer, b, resident);
        th::Slots slots = slots_of(layer);
        th::FakeReader reader(slots);
        struct Case {
            const char* name;
            std::vector<std::vector<int>> chains;  // per slot: its experts in order; slot = the first one's id
        };
        const std::vector<Case> cases = {
            {"a chain of 1 reuse", {{3, 8}}},
            {"a chain of 2 reuses", {{1, 6, 14}}},
            {"two slots at once", {{1, 11}, {3, 8}}},
        };
        for (const auto& c : cases) {
            CAPTURE(c.name);
            for (const bool first_marked : {false, true}) {
                CAPTURE(first_marked);
                auto picks = resident;
                std::vector<WaveRead> reads;
                for (const auto& chain : c.chains) {
                    const int s = chain.front();
                    slots.poison(s);
                    slots.land(s, s);
                    for (std::size_t i = 0; i < chain.size(); ++i) {
                        for (auto& p : picks) {
                            if (p.expert == chain[i]) {
                                p.record = slots.slot(s);
                                p.landed = i > 0 || first_marked ? &slots.mark(s) : nullptr;
                            }
                        }
                        if (i > 0) {
                            reads.push_back({chain[i - 1], chain[i], &slots.mark(s), static_cast<std::uint64_t>(s)});
                        }
                    }
                }
                reader.reset();
                CHECK(th::same_bits(run_kernel(*k, layer, b, picks, reader.hook(reads)), want));
                CHECK(reader.calls() == static_cast<int>(reads.size()));
                for (int i = 0; i < reader.calls(); ++i) {
                    CHECK_FALSE(reader.mark_at_call(i));
                }
            }
        }
    }

    TEST_CASE("wave reads: downs_first claims downs first, so a slot frees before the residents' gate + up") {
        // One worker: expert 1 (landed, slot 1) then 14 read into its slot; 3, 6, 8 and 11 resident above 1. Gate +
        // up first runs every resident's before 1's downs (a 32-row step's order); downs first (a chunk step's)
        // submits 14's read right after 1's gate + up.
        const Batch b = six_experts_batch();
        const int layer = 0;
        const auto resident = with_records(b.picks, layer);
        auto k = kernel_on(pool_of(1));
        const auto want = run_kernel(*k, layer, b, resident);
        for (const bool downs_first : {true, false}) {
            CAPTURE(downs_first);
            th::Slots slots = slots_of(layer);
            th::FakeReader reader(slots);
            slots.poison(1);
            slots.land(1, 1);
            auto picks = resident;
            for (auto& p : picks) {
                if (p.expert == 1 || p.expert == 14) {
                    p.record = slots.slot(1);
                    p.landed = &slots.mark(1);
                }
            }
            const std::vector<WaveRead> reads{{1, 14, &slots.mark(1), 1}};
            WaveReads hook = reader.hook(reads);
            hook.downs_first = downs_first;
            std::vector<float> y(want.size(), 123.0F);
            k->start(layer, b.x, b.n_rows, picks, y, -1, hook);
            const JobTimes t = k->wait();
            REQUIRE(reader.calls() == 1);
            CHECK((reader.at_call(0) < t.resident_done) == downs_first);
            CHECK(th::same_bits(y, want));
        }
    }

    TEST_CASE("job times: starved is the time every worker found nothing to claim") {
        const Batch b = six_experts_batch();
        const int layer = 1;
        const auto resident = with_records(b.picks, layer);
        std::vector<ColdPick> one;
        std::copy_if(
            resident.begin(), resident.end(), std::back_inserter(one), [](const ColdPick& p) { return p.expert == 6; });
        auto k = kernel_on(pool_of(14));
        std::vector<float> y(static_cast<std::size_t>(b.n_rows) * kDim);
        k->start(layer, b.x, b.n_rows, one, y, -1, {});
        CHECK(k->wait().starved.count() == 0);  // resident: never all idle long enough to count much
        double ms = 0;
        double waited = 0;
        for (const int late_ms : {50, 150, 450}) {
            th::Slots slots = slots_of(layer);
            const auto picks = th::split_picks(one, slots, {6});
            std::chrono::steady_clock::time_point landed_at;  // read after the join
            std::thread lander([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(late_ms));
                landed_at = std::chrono::steady_clock::now();
                slots.land(6, 6);
            });
            k->start(layer, b.x, b.n_rows, picks, y, -1, {});
            const JobTimes t = k->wait();
            lander.join();
            ms = std::chrono::duration<double, std::milli>(t.starved).count();
            const double wall = std::chrono::duration<double, std::milli>(t.done - t.start).count();
            waited = std::chrono::duration<double, std::milli>(landed_at - t.resident_done).count();
            REQUIRE(waited > 0.5 * late_ms);
            CHECK(ms < std::max(55.0, wall));
            if (ms > 0.5 * waited) {
                break;
            }
        }
        CHECK(ms > 0.5 * waited);
    }

    TEST_CASE("job times: a worker running a unit it claimed while idle is not counted idle") {
        struct Units {
            std::atomic<int> gate_up_worker{-1};
            std::atomic<bool> long_started{false};
        } u;
        hd::SweepUnits units;
        units.gate_up_units = 1;
        units.down_blocks = 2;
        units.ctx = &u;
        units.gate_up = [](void* ctx, int /*a*/, int /*unit*/, int worker) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            static_cast<Units*>(ctx)->gate_up_worker.store(worker);
        };
        units.down = [](void* ctx, int /*a*/, int /*block*/, int worker) {
            auto& v = *static_cast<Units*>(ctx);
            if (v.gate_up_worker.load() != worker) {
                v.long_started.store(true);
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                return;
            }
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!v.long_started.load() && std::chrono::steady_clock::now() < until) {
                std::this_thread::yield();
            }
        };
        ThreadPool pool(th::pool_options(2));
        REQUIRE(pool.size() == 2);
        hd::Sweep sweep(pool, units, 1);
        const std::array<const std::atomic<bool>*, 1> landed{nullptr};
        hd::SweepJob job;
        job.n_active = 1;
        job.landed = landed;
        sweep.start(job);
        CHECK(sweep.wait().starved.count() == 0);
        CHECK(u.long_started.load());
    }

    // AllIdle's accounting driven single-threaded with chosen times: each case is one interleaving of the claim loops'
    // enter, stamp, leave and close (a Sweep cannot force the ns-wide windows between them).
    TEST_CASE("all-idle: an interval counts from its stamp to its close") {
        hd::AllIdle idle;
        idle.reset(3);
        CHECK(idle.enter() == 0);
        CHECK(idle.enter() == 0);
        const std::uint32_t t = idle.enter();
        REQUIRE(t != 0);
        idle.stamp(t, 1000);
        CHECK(idle.leave() == t);
        idle.close(t, 1500);
        CHECK(idle.leave() == 0);
        CHECK(idle.leave() == 0);
        CHECK(idle.starved_ns() == 500);
    }

    TEST_CASE("all-idle: a stamp written after its interval closed is not counted later") {
        hd::AllIdle idle;
        idle.reset(2);
        CHECK(idle.enter() == 0);               // A
        const std::uint32_t t1 = idle.enter();  // B fills
        REQUIRE(t1 != 0);
        CHECK(idle.leave() == t1);  // A closes, B has not stamped
        idle.close(t1, 2000);
        idle.stamp(t1, 1000);                   // B's late stamp
        const std::uint32_t t2 = idle.enter();  // A fills again
        REQUIRE(t2 != 0);
        CHECK(t2 != t1);
        CHECK(idle.leave() == t2);  // B closes before A stamps
        idle.close(t2, 5000);
        CHECK(idle.starved_ns() == 0);

        idle.stamp(t2, 5100);
        const std::uint32_t t3 = idle.enter();  // B fills: A is still idle
        REQUIRE(t3 != 0);
        idle.stamp(t3, 6000);
        CHECK(idle.leave() == t3);
        idle.close(t3, 6250);
        CHECK(idle.starved_ns() == 250);
    }

    TEST_CASE("all-idle: a stamp later than its closer's clock counts nothing") {
        hd::AllIdle idle;
        idle.reset(2);
        CHECK(idle.enter() == 0);              // M
        const std::uint32_t t = idle.enter();  // L fills
        REQUIRE(t != 0);
        CHECK(idle.leave() == t);  // M closes and reads its clock: 100
        idle.stamp(t, 105);        // L stamps after M's clock read
        idle.close(t, 100);        // M exchanges L's stamp
        CHECK(idle.starved_ns() == 0);
    }

    TEST_CASE("all-idle: an interval across a 2^40 ns boundary of the clock counts its length") {
        hd::AllIdle idle;
        idle.reset(1);
        constexpr std::int64_t boundary = std::int64_t{7} << 40;
        const std::uint32_t t = idle.enter();
        REQUIRE(t != 0);
        idle.stamp(t, boundary - 300);
        CHECK(idle.leave() == t);
        idle.close(t, boundary + 200);
        CHECK(idle.starved_ns() == 500);
    }

    TEST_CASE("start refuses each invalid WaveReads before writing y") {
        const Batch b = six_experts_batch();
        const int layer = 0;
        auto k = kernel_on(pool_of(14));
        th::Slots slots = slots_of(layer);
        th::FakeReader reader(slots);
        // slot 3 holds 3, then 8
        auto picks = with_records(b.picks, layer);
        for (auto& p : picks) {
            if (p.expert == 3 || p.expert == 8) {
                p.record = slots.slot(3);
                p.landed = p.expert == 8 ? &slots.mark(3) : nullptr;
            }
        }
        std::vector<float> y(static_cast<std::size_t>(b.n_rows) * kDim, 7.0F);
        const auto refuses = [&](const std::vector<WaveRead>& reads, const std::vector<ColdPick>& ps) {
            CHECK_THROWS_AS(k->start(layer, b.x, b.n_rows, ps, y, -1, reader.hook(reads)), std::invalid_argument);
            CHECK(std::all_of(y.begin(), y.end(), [](float v) { return v == 7.0F; }));
        };
        std::atomic<bool>* m = &slots.mark(3);
        SUBCASE("after ≥ expert") { refuses({{8, 3, m, 3}}, picks); }
        SUBCASE("after == expert") { refuses({{8, 8, m, 3}}, picks); }
        SUBCASE("an expert twice") {
            auto ps = picks;
            for (auto& p : ps) {
                if (p.expert == 6) {
                    p.record = slots.slot(3);
                    p.landed = m;
                }
            }
            refuses({{3, 8, m, 3}, {6, 8, m, 3}}, ps);
        }
        SUBCASE("an unpicked after") { refuses({{2, 8, m, 3}}, picks); }
        SUBCASE("an unpicked expert") { refuses({{3, 9, m, 3}}, picks); }
        SUBCASE("a record that is not after's") {
            auto ps = picks;
            for (auto& p : ps) {
                if (p.expert == 8) {
                    p.record = th::Mxfp4Records::get().record(layer, 8);
                }
            }
            refuses({{3, 8, m, 3}}, ps);
        }
        SUBCASE("a mark that is not the expert's landed") { refuses({{3, 8, &slots.mark(4), 3}}, picks); }
        CHECK(reader.calls() == 0);
    }

    TEST_CASE("start and wait allocate nothing, with and without marks and waves") {
        const Batch b = six_experts_batch();
        const int layer = 1;
        auto k = kernel_on(pool_of(14));
        const auto resident = with_records(b.picks, layer);
        th::Slots slots = slots_of(layer);
        th::FakeReader reader(slots);
        std::vector<float> y(static_cast<std::size_t>(b.n_rows) * kDim);
        const auto want = run_kernel(*k, layer, b, resident);  // warm: the first run's lazy state

        th::start_counting_allocations();
        k->start(layer, b.x, b.n_rows, resident, y, -1, {});
        k->wait();
        CHECK(th::stop_counting_allocations() == 0);

        const auto marked = th::split_picks(resident, slots, {6, 14});
        std::atomic<bool> go{false};
        std::thread t = th::arrive(slots, {14, 6}, 713, go);
        th::start_counting_allocations();
        k->start(layer, b.x, b.n_rows, marked, y, -1, {});
        go.store(true, std::memory_order_release);
        k->wait();
        CHECK(th::stop_counting_allocations() == 0);
        t.join();
        CHECK(th::same_bits(y, want));

        auto waved = resident;
        slots.poison(3);
        slots.land(3, 3);
        for (auto& p : waved) {
            if (p.expert == 3 || p.expert == 8) {
                p.record = slots.slot(3);
                p.landed = p.expert == 8 ? &slots.mark(3) : nullptr;
            }
        }
        const std::vector<WaveRead> reads = {{3, 8, &slots.mark(3), 3}};
        reader.reset();
        const WaveReads hook = reader.hook(reads);
        th::start_counting_allocations();
        k->start(layer, b.x, b.n_rows, waved, y, -1, hook);
        k->wait();
        CHECK(th::stop_counting_allocations() == 0);
        CHECK(reader.calls() == 1);
        CHECK(th::same_bits(y, want));
    }
}
