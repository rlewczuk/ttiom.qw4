// SPDX-License-Identifier: Apache-2.0

// hostexp_bench: the MXFP4 and BFP8_b Host Forms' HostKernels on Coded Pack records or synthetic records.
// Prints a Markdown table: ms per run, rows/s and GB/s of expert weights read (the record
// of each distinct picked expert), per core set, and optionally the DRAM read ceiling of the
// same core set. Built, not registered in ctest; run it under `scripts/device-run --device --ram`
// (timing-sensitive). How to run and read it: docs/PERF.md § Host kernels.
//
//   hostexp_bench [--form mxfp4] [--cases decode,G,chunk,R] [--cpus LIST | --unpinned N]... [--seconds S] [--stream]
//   hostexp_bench --form bfp8_b|mxfp4 --synthetic --dim D --inter I --k K --experts E [--cases ...] [--cpus ...]...
//                 [--seconds S] [--stream]
//
// Without --cpus or --unpinned: the core sets 0-15 (16 threads) and 2-15 (one worker per core from the third). --cpus:
// one pinned worker per CPU; --unpinned N: N workers that the OS places over the process's affinity at start. Each
// pool's placement column names the L3 groups (CCDs, from sysfs, printed first) its CPUs are on.
// --stream: each worker reads its share of a 2 GiB buffer with 512-bit loads, best of 5, printed as GB/s.
// --form mxfp4: the MXFP4 HostKernel on $TTIOM_MODEL_DIR/coded-pack.gguf's records (mxfp4_mode).
// --synthetic: the BFP8_b or MXFP4 kernel on synthetic records in RAM at the given dims, no model (synthetic_mode).

#include <immintrin.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <optional>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "bfp8.hpp"
#include "coded.hpp"
#include "host/bfp8_form.hpp"
#include "host/gguf_host_form.hpp"
#include "host/mxfp4_form.hpp"
#include "host_test.hpp"
#include "quant_test_util.hpp"
#include "synthetic.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/quant_registry.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/moe/moe_shape.hpp"

using ttiom::host::ColdPick;
using ttiom::host::ThreadPool;
using ttiom::host::ThreadPoolOptions;

namespace {

constexpr int hidden = 2048;
constexpr int qwen4_experts = 256;
constexpr int qwen4_k = 8;

ttiom::ModelFiles qwen4_files() {
    return {
        .required =
            {ttiom::FileRole::device_pack,
             ttiom::FileRole::coded_pack,
             ttiom::FileRole::engram,
             ttiom::FileRole::usage_profile},
        .optional = {ttiom::FileRole::coded_pack_bfp8},
        .shape = {.layers = 40, .experts = 256, .hidden = 2048, .intermediate = 512}};
}

struct Case {
    std::string name;
    int n_rows;
    std::vector<ColdPick> picks;
    int experts;
    int expert_rows;                            // rows per expert
    std::vector<int> layers = {0, 17, 23, 25};  // run in turn
};

// The 1-minute load and /proc/pressure/io's full avg60.
std::string machine_load() {
    std::ifstream loadavg("/proc/loadavg");
    std::string load = "?";
    loadavg >> load;
    std::ifstream pressure("/proc/pressure/io");
    std::string line;
    std::string io = "?";
    while (std::getline(pressure, line)) {
        if (line.rfind("full ", 0) == 0) {
            const auto at = line.find("avg60=");
            if (at != std::string::npos) {
                io = line.substr(at + 6, line.find(' ', at) - at - 6);
            }
        }
    }
    return "load " + load + ", io full avg60 " + io;
}

std::string format_cpus(const std::vector<int>& cpus) {
    std::string out;
    for (std::size_t i = 0; i < cpus.size();) {
        std::size_t j = i;
        while (j + 1 < cpus.size() && cpus[j + 1] == cpus[j] + 1) {
            ++j;
        }
        out += (out.empty() ? "" : ",") + std::to_string(cpus[i]) + (j > i ? "-" + std::to_string(cpus[j]) : "");
        i = j + 1;
    }
    return out;
}

// Each CPU's L3 group (a CCD on Zen 5), numbered by the groups' first CPU; empty without sysfs.
std::map<int, int> l3_groups(std::vector<std::string>& lists) {
    std::map<std::string, int> first_cpu;  // shared_cpu_list → its first CPU
    std::map<int, std::string> list_of;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index3/shared_cpu_list");
        std::string list;
        if (!(f >> list)) {
            continue;
        }
        first_cpu.emplace(list, cpu);
        list_of[cpu] = list;
    }
    std::map<int, std::string> by_first;
    for (const auto& [list, cpu] : first_cpu) {
        by_first[cpu] = list;
    }
    std::map<std::string, int> index;
    for (const auto& [cpu, list] : by_first) {
        index[list] = static_cast<int>(lists.size());
        lists.push_back(list);
    }
    std::map<int, int> group;
    for (const auto& [cpu, list] : list_of) {
        group[cpu] = index[list];
    }
    return group;
}

struct Pool {
    std::string set;  // the table's core set column
    ThreadPoolOptions options;
    std::string placement;  // e.g. "L3 1", "L3 0+1 (2+2)", "unpinned over 0-31"
};

std::string placement_of(const std::vector<int>& cpus, const std::map<int, int>& group) {
    std::map<int, int> count;  // L3 group → CPUs of the set on it
    for (const int cpu : cpus) {
        const auto g = group.find(cpu);
        ++count[g == group.end() ? -1 : g->second];
    }
    std::string ids, counts;
    for (const auto& [g, n] : count) {
        ids += (ids.empty() ? "" : "+") + (g < 0 ? std::string("?") : std::to_string(g));
        counts += (counts.empty() ? "" : "+") + std::to_string(n);
    }
    return "L3 " + ids + (count.size() > 1 ? " (" + counts + ")" : "");
}

__attribute__((target("avx512f"))) std::uint64_t read_512(const std::byte* p, std::size_t bytes) {
    __m512i a0 = _mm512_setzero_si512();
    __m512i a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512();
    __m512i a3 = _mm512_setzero_si512();
    for (std::size_t i = 0; i + 256 <= bytes; i += 256) {
        a0 = _mm512_xor_si512(a0, _mm512_load_si512(p + i));
        a1 = _mm512_xor_si512(a1, _mm512_load_si512(p + i + 64));
        a2 = _mm512_xor_si512(a2, _mm512_load_si512(p + i + 128));
        a3 = _mm512_xor_si512(a3, _mm512_load_si512(p + i + 192));
    }
    const __m512i a = _mm512_xor_si512(_mm512_xor_si512(a0, a1), _mm512_xor_si512(a2, a3));
    return static_cast<std::uint64_t>(_mm512_reduce_add_epi64(a));
}

// The DRAM read ceiling of the pool's cores: a 2 GiB buffer (8x this CPU's 64 MiB L3),
// each worker's task reading one contiguous share, best of 5. (2 MiB chunks over the
// pool gave the same 44.5 GB/s on CPUs 2-15.)
double stream_gbps(ThreadPool& pool) {
    constexpr std::size_t bytes = std::size_t{2} << 30;
    const auto n = static_cast<std::size_t>(pool.size());
    const std::size_t share = bytes / n / 256 * 256;
    auto* buf = static_cast<std::byte*>(std::aligned_alloc(64, bytes));
    if (buf == nullptr) {
        std::fprintf(stderr, "hostexp_bench: no memory for the stream buffer\n");
        std::exit(1);
    }
    pool.run(n, [&](std::size_t task, int) { std::memset(buf + task * share, 1, share); });
    std::vector<std::uint64_t> sink(n);
    double best = 0;
    for (int pass = 0; pass < 5; ++pass) {
        const auto start = std::chrono::steady_clock::now();
        pool.run(n, [&](std::size_t task, int worker) {
            sink[static_cast<std::size_t>(worker)] += read_512(buf + task * share, share);
        });
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        best = std::max(best, static_cast<double>(share * n) / s / 1e9);
    }
    std::uint64_t total = 0;
    for (const auto v : sink) {
        total += v;
    }
    std::free(buf);
    return total == 42 ? best + 1e-12 : best;  // total is used, so the loads are kept
}

}  // namespace

namespace {

// The decode case as the engine runs it: start, idle_us of sleep on the caller (A_L), then the wait.
// Per run: wake = the first task's claim − the start call, cpu = the last task's end − the start call (the trace's
// cpu_ms), seen = the wait's return − the last task's end. Medians over the runs.
// The 64-bit FNV-1a of the y bits, chained over calls.
std::uint64_t fnv1a(std::uint64_t h, const float* y, std::size_t n) {
    const auto* b = reinterpret_cast<const unsigned char*>(y);
    for (std::size_t i = 0; i < n * sizeof(float); ++i) {
        h = (h ^ b[i]) * 0x100000001b3ULL;
    }
    return h;
}

// The form's records of the cases' experts, read by O_DIRECT from the form's pack file (reader) into one anonymous
// region at their slot sizes, if they fit max_bytes.
class Records {
public:
    Records(
        const ttiom::io::DirectReader& reader,
        const ttiom::host::HostForm& form,
        const std::vector<Case>& cases,
        std::uint64_t max_bytes) :
        max_bytes_(max_bytes) {
        std::vector<std::pair<int, int>> list;  // (layer, expert), file order
        for (const Case& c : cases) {
            for (const int l : c.layers) {
                for (const ColdPick& p : c.picks) {
                    list.emplace_back(l, p.expert);
                }
            }
        }
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
        std::vector<std::uint64_t> at;
        for (const auto& [l, e] : list) {
            at.push_back(size_);
            size_ += form.slot_bytes(l, e);
        }
        count_ = list.size();
        if (size_ > max_bytes_) {
            return;
        }
        void* p = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            throw std::runtime_error("hostexp_bench: no memory for the records");
        }
        base_ = static_cast<std::byte*>(p);
        locked_ = mlock(base_, size_) == 0;
        const auto t0 = std::chrono::steady_clock::now();
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> threads;
        threads.reserve(8);
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&] {
                for (std::size_t i; (i = next++) < list.size();) {
                    const auto [l, e] = list[i];
                    const ttiom::FileRange r = form.locate(l, e);
                    reader.read(r.offset, {base_ + at[i], r.size});
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (std::size_t i = 0; i < list.size(); ++i) {
            where_[list[i]] = base_ + at[i];
        }
    }
    ~Records() {
        if (base_ != nullptr) {
            munmap(base_, size_);
        }
    }
    Records(const Records&) = delete;
    Records& operator=(const Records&) = delete;

    std::uint64_t max_bytes() const { return max_bytes_; }
    bool loaded() const { return base_ != nullptr; }
    std::uint64_t bytes() const { return size_; }
    std::size_t count() const { return count_; }
    double load_s() const { return load_s_; }
    bool locked() const { return locked_; }
    const std::byte* get(int layer, int expert) const { return where_.at({layer, expert}); }

private:
    std::uint64_t max_bytes_;
    std::byte* base_ = nullptr;
    std::uint64_t size_ = 0;
    std::size_t count_ = 0;
    double load_s_ = 0;
    bool locked_ = false;
    std::map<std::pair<int, int>, const std::byte*> where_;
};

std::vector<ColdPick> spread_of(int rows, int k, int experts, std::uint64_t seed) {
    ttiom::test::host::Rng rng(seed);
    std::vector<ColdPick> p;
    for (int r = 0; r < rows; ++r) {
        std::vector<int> ex;
        while (static_cast<int>(ex.size()) < k) {
            const int e = static_cast<int>(rng.below(static_cast<std::size_t>(experts)));
            if (std::find(ex.begin(), ex.end(), e) == ex.end()) {
                ex.push_back(e);
            }
        }
        for (const int e : ex) {
            p.push_back({r, e, 0.25F});
        }
    }
    return p;
}

int distinct_of(const std::vector<ColdPick>& p, int experts) {
    std::vector<bool> u(static_cast<std::size_t>(experts));
    for (const auto& q : p) {
        u[static_cast<std::size_t>(q.expert)] = true;
    }
    return static_cast<int>(std::count(u.begin(), u.end(), true));
}

// --form mxfp4: the MXFP4 HostKernel on Qwen4's Coded Pack records (40 layers, 256 experts, k = 8, dim = 2048,
// inter = 512). decode: 1 row, experts 17 + 31i (i = 0..7); G=8 / G=32 spread: 32 rows of 8 distinct experts
// uniform over 256 (seed 132), G=8 their first 8 rows; these rotate over layers 0, 17, 23, 25. chunk: 2,048 rows,
// 8 distinct uniform experts each (seed 2048), layer 0; R=r: 64 experts (every 4th) × r rows, layer 0.
// The branch's FNV-1a offset basis (a digit short of the standard one): with it, the y hashes compare with
// MXFP4-KERNEL-BENCH's K-BF16 tables.
constexpr std::uint64_t branch_basis = 1469598103934665603ULL;

int mxfp4_mode(const std::vector<Pool>& pools, const std::string& cases_arg, double seconds, bool stream) {
    const char* model = std::getenv("TTIOM_MODEL_DIR");
    if (model == nullptr || *model == '\0') {
        std::fprintf(stderr, "hostexp_bench: --form mxfp4 needs TTIOM_MODEL_DIR\n");
        return 64;
    }
    const auto want = [&](const char* c) {
        return ("," + cases_arg + ",").find(std::string(",") + c + ",") != std::string::npos;
    };
    const std::vector<int> rot = {0, 17, 23, 25};
    std::vector<std::vector<Case>> groups(2);  // records read per group
    if (want("decode")) {
        Case c{"decode", 1, {}, qwen4_k, 1, rot};
        for (int i = 0; i < qwen4_k; ++i) {
            c.picks.push_back({0, 17 + 31 * i, 0.25F});
        }
        groups[0].push_back(c);
    }
    if (want("G")) {
        const auto g32 = spread_of(32, qwen4_k, qwen4_experts, 132);
        const std::vector<ColdPick> g8(g32.begin(), g32.begin() + 8 * qwen4_k);
        groups[0].push_back({"G=8 spread", 8, g8, distinct_of(g8, qwen4_experts), 1, rot});
        groups[0].push_back({"G=32 spread", 32, g32, distinct_of(g32, qwen4_experts), 1, rot});
    }
    if (want("chunk")) {
        const auto p = spread_of(2048, qwen4_k, qwen4_experts, 2048);
        groups[1].push_back({"chunk", 2048, p, distinct_of(p, qwen4_experts), 32, {0}});
    }
    if (want("R")) {
        constexpr int every = qwen4_experts / 64;
        for (const int r : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
            Case c{"R=" + std::to_string(r), (64 * r + qwen4_k - 1) / qwen4_k, {}, 64, r, {0}};
            for (int q = 0; q < 64 * r; ++q) {
                c.picks.push_back({q / qwen4_k, every * (q % 64), 0.25F});
            }
            groups[1].push_back(c);
        }
    }
    if (groups[0].empty() && groups[1].empty()) {
        std::fprintf(stderr, "hostexp_bench: --form mxfp4 needs --cases of decode,G,chunk,R\n");
        return 64;
    }
    const ttiom::ModelDir dir = ttiom::ModelDir::open(model, qwen4_files());
    const auto form = ttiom::host::make_host_form(
        ttiom::host::FormKind::mxfp4,
        dir,
        ttiom::moe::MoeShape{.layers = 40, .experts = 256, .k = 8, .dim = 2048, .inter = 512, .swiglu_limit = 0.0F});
    int max_rows = 1;
    for (const auto& g : groups) {
        for (const auto& c : g) {
            max_rows = std::max(max_rows, c.n_rows);
        }
    }
    ttiom::test::host::Rng rng(7);
    std::vector<float> x(static_cast<std::size_t>(max_rows) * hidden);
    for (auto& v : x) {
        v = static_cast<float>(0.4 * rng.normal());  // the kernel rounds it to bf16, as the branch's bench did
    }
    std::vector<float> y(x.size());
    std::printf(
        "| core set | workers | placement | case | rows | experts | ms per run | rows/s | GB/s | %% stream | y hash "
        "|\n|---|---|---|---|---|---|---|---|---|---|---|\n");
    std::map<std::string, double> ceiling;
    for (const auto& cases : groups) {
        if (cases.empty()) {
            continue;
        }
        const Records rec(dir.coded_pack().reader(0), *form, cases, 12'000'000'000ULL);
        if (!rec.loaded()) {
            std::printf(
                "records: %.2f GB over the budget of 12 GB, not read\n", static_cast<double>(rec.bytes()) / 1e9);
            return 2;
        }
        std::printf(
            "\nrecords: %zu, %.2f GB read by O_DIRECT from coded-pack.gguf in %.1f s (%.2f GB/s), %s\n\n",
            rec.count(),
            static_cast<double>(rec.bytes()) / 1e9,
            rec.load_s(),
            static_cast<double>(rec.bytes()) / 1e9 / rec.load_s(),
            rec.locked() ? "mlocked" : "not mlocked");
        for (const Pool& p : pools) {
            ThreadPool pool(p.options);
            if (stream && ceiling.count(p.set) == 0) {
                ceiling[p.set] = stream_gbps(pool);
            }
            const auto kernel = form->make_kernel(pool, max_rows);
            for (const auto& c : cases) {
                std::map<int, std::vector<ColdPick>> picks;  // per layer, with the records
                for (const int l : c.layers) {
                    auto& pl = picks[l];
                    pl = c.picks;
                    for (auto& q : pl) {
                        q.record = rec.get(l, q.expert);
                    }
                }
                const auto run = [&](int l) {
                    kernel->start(l, x, c.n_rows, picks[l], y, -1, {});
                    kernel->wait();
                };
                for (const int l : c.layers) {
                    run(l);
                }
                int runs = 0;
                const auto start = std::chrono::steady_clock::now();
                double elapsed = 0;
                do {
                    for (const int l : c.layers) {
                        run(l);
                        ++runs;
                    }
                    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                } while (elapsed < seconds);
                run(c.layers[0]);
                const double gbs = static_cast<double>(c.experts) * static_cast<double>(form->locate(0, 0).size) *
                                   runs / elapsed / 1e9;
                char pct[16] = "-";
                if (stream) {
                    std::snprintf(pct, sizeof pct, "%ld %%", std::lround(100 * gbs / ceiling[p.set]));
                }
                std::printf(
                    "| %s | %d | %s | %s | %d | %d | %.3f | %.0f | %.1f | %s | %016llx |\n",
                    p.set.c_str(),
                    pool.size(),
                    p.placement.c_str(),
                    c.name.c_str(),
                    c.n_rows,
                    c.experts,
                    1e3 * elapsed / runs,
                    c.n_rows * runs / elapsed,
                    gbs,
                    pct,
                    static_cast<unsigned long long>(
                        fnv1a(branch_basis, y.data(), static_cast<std::size_t>(c.n_rows) * hidden)));
                std::fflush(stdout);
            }
        }
    }
    std::printf("\n");
    for (const auto& [set, gbs] : ceiling) {
        std::printf("stream ceiling %s: %.1f GB/s\n", set.c_str(), gbs);
    }
    std::printf("end: %s\n", machine_load().c_str());
    return 0;
}
// --synthetic: the BFP8_b (--form bfp8_b) or MXFP4 (--form mxfp4) kernel on one layer of E synthetic records in RAM
// at the given dims: gate, up and down pages from make_bfp8_pages or make_coded_pages, expert e's rotated by e tile
// rows, each record at a 4 KiB-aligned stride. The MXFP4 mode's cases at k picks a row: decode, 1 row of k experts
// spread over E (E / k pick sets rotated per run, so the runs read every record and not one L3's worth); G=8 / G=32
// spread, rows of k distinct uniform experts (4 seeds rotated); chunk, 2,048 such rows; R=r, 64 experts (every
// E/64-th) × r rows.
struct SynthCase {
    std::string name;
    int n_rows;
    std::vector<std::vector<ColdPick>> sets;  // rotated per run
};

struct SynthShape {
    std::string form;  // bfp8_b, mxfp4, or a registered GGML quant type name
    int dim = 0, inter = 0, k = 0, experts = 0;
};

std::optional<ttiom::gguf::Type> parse_synthetic_gguf_type(std::string_view form) {
    using ttiom::gguf::Type;
    if (form == "q4_0") {
        return Type::Q4_0;
    }
    if (form == "q4_1") {
        return Type::Q4_1;
    }
    if (form == "q5_0") {
        return Type::Q5_0;
    }
    if (form == "q5_1") {
        return Type::Q5_1;
    }
    if (form == "q8_0") {
        return Type::Q8_0;
    }
    if (form == "q2_k") {
        return Type::Q2_K;
    }
    if (form == "q3_k") {
        return Type::Q3_K;
    }
    if (form == "q4_k") {
        return Type::Q4_K;
    }
    if (form == "q5_k") {
        return Type::Q5_K;
    }
    if (form == "q6_k") {
        return Type::Q6_K;
    }
    if (form == "iq1_s") {
        return Type::IQ1_S;
    }
    if (form == "iq1_m") {
        return Type::IQ1_M;
    }
    if (form == "iq3_s") {
        return Type::IQ3_S;
    }
    if (form == "iq4_xs") {
        return Type::IQ4_XS;
    }
    if (form == "iq4_nl") {
        return Type::IQ4_NL;
    }
    if (form == "iq2_xxs") {
        return Type::IQ2_XXS;
    }
    if (form == "iq2_xs") {
        return Type::IQ2_XS;
    }
    if (form == "iq2_s") {
        return Type::IQ2_S;
    }
    if (form == "iq3_xxs") {
        return Type::IQ3_XXS;
    }
    if (form == "bf16") {
        return Type::BF16;
    }
    if (form == "f16") {
        return Type::F16;
    }
    return std::nullopt;
}

int synthetic_mode(
    const std::vector<Pool>& pools, const SynthShape& s, const std::string& cases_arg, double seconds, bool stream) {
    namespace devexp = ttiom::test::devexp;
    namespace hd = ttiom::host::detail;
    const bool bfp8 = s.form == "bfp8_b";
    const auto gguf_type = parse_synthetic_gguf_type(s.form);
    if (gguf_type.has_value()) {
        if (s.dim <= 0 || s.inter <= 0 || s.k <= 0 || s.experts < 64 || s.k > s.experts) {
            std::fprintf(
                stderr,
                "hostexp_bench: --synthetic needs positive --dim, --inter, --k and --experts (at least 64 and k)\n");
            return 64;
        }
        const auto& kern = ttiom::host::QuantRegistry::instance().require(*gguf_type);
        const auto tr = ttiom::gguf::traits(*gguf_type);
        const int k_req = std::lcm(
            std::lcm(kern.min_k_multiple, ttiom::host::act_block_elems(kern.act_format)),
            static_cast<int>(tr.block_elems));
        const int gu_cols = std::lcm(kern.col_block, ttiom::host::act_block_elems(kern.act_format));
        if (s.dim % k_req != 0 || s.inter % k_req != 0 || s.inter % gu_cols != 0 || s.dim % kern.col_block != 0) {
            std::fprintf(
                stderr,
                "hostexp_bench: --form %s --synthetic needs --dim and --inter divisible by %d\n",
                s.form.c_str(),
                std::lcm(k_req, gu_cols));
            return 64;
        }
    } else if (
        s.dim <= 0 || s.inter <= 0 || s.k <= 0 || s.experts < 64 || s.k > s.experts || s.dim % 32 != 0 ||
        s.inter % (bfp8 ? 32 : 64) != 0) {
        std::fprintf(
            stderr,
            "hostexp_bench: --synthetic needs --dim (a multiple of 32), --inter (of 32; mxfp4: 64), --k and --experts "
            "(at least 64 and k)\n");
        return 64;
    }
    const auto want = [&](const char* c) {
        return ("," + cases_arg + ",").find(std::string(",") + c + ",") != std::string::npos;
    };
    std::vector<SynthCase> cases;
    if (want("decode")) {
        SynthCase c{"decode", 1, {}};
        const int stride = s.experts / s.k;
        for (int set = 0; set < stride; ++set) {
            std::vector<ColdPick> p;
            for (int i = 0; i < s.k; ++i) {
                p.push_back({0, set + stride * i, 0.25F});
            }
            c.sets.push_back(p);
        }
        cases.push_back(c);
    }
    if (want("G")) {
        for (const int g : {8, 32}) {
            SynthCase c{"G=" + std::to_string(g) + " spread", g, {}};
            for (std::uint64_t seed = 0; seed < 4; ++seed) {
                c.sets.push_back(spread_of(g, s.k, s.experts, 132 + seed));
            }
            cases.push_back(c);
        }
    }
    if (want("chunk")) {
        cases.push_back({"chunk", 2048, {spread_of(2048, s.k, s.experts, 2048)}});
    }
    if (want("R")) {
        const int every = s.experts / 64;
        for (const int r : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
            SynthCase c{"R=" + std::to_string(r), (64 * r + s.k - 1) / s.k, {{}}};
            for (int q = 0; q < 64 * r; ++q) {
                c.sets[0].push_back({q / s.k, every * (q % 64), 0.25F});
            }
            cases.push_back(c);
        }
    }
    if (cases.empty()) {
        std::fprintf(stderr, "hostexp_bench: --synthetic needs --cases of decode,G,chunk,R\n");
        return 64;
    }

    // The records: one page/block set per matrix, rotated per expert.
    std::size_t record_bytes = 0;
    std::size_t matrix_bytes = 0;
    std::size_t matrix_stride = 0;
    if (gguf_type.has_value()) {
        const auto tr = ttiom::gguf::traits(*gguf_type);
        const std::size_t g_bytes =
            static_cast<std::size_t>(s.inter) * (static_cast<std::size_t>(s.dim) / tr.block_elems * tr.block_bytes);
        const std::size_t d_bytes =
            static_cast<std::size_t>(s.dim) * (static_cast<std::size_t>(s.inter) / tr.block_elems * tr.block_bytes);
        record_bytes = 2 * g_bytes + d_bytes;
    } else {
        matrix_bytes = bfp8 ? hd::bfp8_matrix_bytes(s.inter, s.dim) : hd::mxfp4_matrix_bytes(s.inter, s.dim);
        matrix_stride = bfp8 ? hd::bfp8_matrix_stride(s.inter, s.dim) : hd::mxfp4_matrix_stride(s.inter, s.dim);
        record_bytes = 3 * matrix_stride;
    }
    const std::size_t stride = (record_bytes + 4095) / 4096 * 4096;
    const std::size_t total = stride * static_cast<std::size_t>(s.experts);
    auto* region = static_cast<std::byte*>(std::aligned_alloc(4096, total));
    if (region == nullptr) {
        std::fprintf(stderr, "hostexp_bench: no memory for %zu B of records\n", total);
        return 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (gguf_type.has_value()) {
        const auto tr = ttiom::gguf::traits(*gguf_type);
        const std::size_t n_blocks = record_bytes / tr.block_bytes;
        std::vector<std::byte> tmpl(record_bytes);
        ttiom::test::host::fill_synthetic_gguf_blocks(*gguf_type, tmpl.data(), n_blocks, 0x5EED10ULL);
        for (int e = 0; e < s.experts; ++e) {
            const std::size_t rot = (static_cast<std::size_t>(e) * 17U % n_blocks) * tr.block_bytes;
            std::byte* dst = region + stride * static_cast<std::size_t>(e);
            const std::size_t head = record_bytes - rot;
            std::memcpy(dst, tmpl.data() + rot, head);
            std::memcpy(dst + head, tmpl.data(), rot);
        }
    } else {
        const int dims[3][2] = {{s.inter, s.dim}, {s.inter, s.dim}, {s.dim, s.inter}};  // N, K
        for (int m = 0; m < 3; ++m) {
            const int N = dims[m][0], K = dims[m][1];
            const auto pages = bfp8 ? devexp::make_bfp8_pages(N, K, 0x5EED00ULL + static_cast<std::uint64_t>(m))
                                    : devexp::make_coded_pages(N, K, 0x5EED00ULL + static_cast<std::uint64_t>(m));
            const int rt = N / 32;
            const std::size_t row_bytes = matrix_bytes / static_cast<std::size_t>(rt);
            for (int e = 0; e < s.experts; ++e) {
                const auto by = static_cast<std::size_t>(e % rt);
                std::byte* dst =
                    region + stride * static_cast<std::size_t>(e) + matrix_stride * static_cast<std::size_t>(m);
                const std::size_t head = (static_cast<std::size_t>(rt) - by) * row_bytes;
                std::memcpy(dst, pages.data() + by * row_bytes, head);
                std::memcpy(dst + head, pages.data(), by * row_bytes);
            }
        }
    }
    std::printf(
        "records: %d synthetic %s records of %zu B (dim %d, inter %d), %.2f GB in RAM, built in %.1f s; k %d\n\n",
        s.experts,
        s.form.c_str(),
        record_bytes,
        s.dim,
        s.inter,
        static_cast<double>(record_bytes) * s.experts / 1e9,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
        s.k);
    const auto record = [&](int e) { return region + stride * static_cast<std::size_t>(e); };

    int max_rows = 1;
    for (const auto& c : cases) {
        max_rows = std::max(max_rows, c.n_rows);
    }
    ttiom::test::host::Rng rng(7);
    std::vector<float> x(static_cast<std::size_t>(max_rows) * s.dim);
    for (auto& v : x) {
        v = static_cast<float>(0.4 * rng.normal());  // the kernel rounds it to bf16
    }
    std::vector<float> y(x.size());
    std::printf(
        "| core set | workers | placement | case | rows | experts | ms per run | rows/s | GB/s | %% stream | y hash "
        "|\n|---|---|---|---|---|---|---|---|---|---|---|\n");
    std::map<std::string, double> ceiling;
    for (const Pool& p : pools) {
        ThreadPool pool(p.options);
        if (stream && ceiling.count(p.set) == 0) {
            ceiling[p.set] = stream_gbps(pool);
        }
        const ttiom::moe::MoeShape shape{1, s.experts, s.k, s.dim, s.inter, 0.0F};
        const auto kernel =
            gguf_type.has_value()
                ? hd::make_uniform_gguf_kernel(*gguf_type, shape, pool, max_rows)
                : (bfp8 ? hd::make_bfp8_kernel(shape, pool, max_rows)
                        : hd::make_mxfp4_kernel(
                              hd::Mxfp4Layout{1, s.experts, s.k, 0.0F, s.dim, s.inter}, pool, max_rows));
        for (auto c : cases) {
            std::vector<int> experts_of;  // distinct experts per set
            for (auto& set : c.sets) {
                for (auto& q : set) {
                    q.record = record(q.expert);
                }
                experts_of.push_back(distinct_of(set, s.experts));
            }
            const auto run = [&](std::size_t i) {
                kernel->start(0, x, c.n_rows, c.sets[i], y, -1, {});
                kernel->wait();
            };
            for (std::size_t i = 0; i < c.sets.size(); ++i) {
                run(i);
            }
            long runs = 0;
            double experts_read = 0;
            const auto start = std::chrono::steady_clock::now();
            double elapsed = 0;
            do {
                for (std::size_t i = 0; i < c.sets.size(); ++i) {
                    run(i);
                    experts_read += experts_of[i];
                    ++runs;
                }
                elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            } while (elapsed < seconds);
            run(0);
            const double gbs = experts_read * static_cast<double>(record_bytes) / elapsed / 1e9;
            char pct[16] = "-";
            if (stream) {
                std::snprintf(pct, sizeof pct, "%ld %%", std::lround(100 * gbs / ceiling[p.set]));
            }
            std::printf(
                "| %s | %d | %s | %s | %d | %d | %.3f | %.0f | %.1f | %s | %016llx |\n",
                p.set.c_str(),
                pool.size(),
                p.placement.c_str(),
                c.name.c_str(),
                c.n_rows,
                experts_of[0],
                1e3 * elapsed / static_cast<double>(runs),
                static_cast<double>(c.n_rows) * static_cast<double>(runs) / elapsed,
                gbs,
                pct,
                static_cast<unsigned long long>(
                    fnv1a(branch_basis, y.data(), static_cast<std::size_t>(c.n_rows) * s.dim)));
            std::fflush(stdout);
        }
    }
    std::free(region);
    std::printf("\n");
    for (const auto& [set, gbs] : ceiling) {
        std::printf("stream ceiling %s: %.1f GB/s\n", set.c_str(), gbs);
    }
    std::printf("end: %s\n", machine_load().c_str());
    return 0;
}

int run(int argc, char** argv) {
    std::vector<std::pair<bool, std::string>> pool_args;  // (unpinned, LIST or N) in command-line order
    double seconds = 2.0;
    bool stream = false;
    std::string form = "mxfp4";
    std::string mx_cases = "decode,G,chunk,R";
    bool synthetic = false;
    SynthShape synth;
    bool bad_arg = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpus") == 0 && i + 1 < argc) {
            pool_args.emplace_back(false, argv[++i]);
        } else if (std::strcmp(argv[i], "--unpinned") == 0 && i + 1 < argc) {
            pool_args.emplace_back(true, argv[++i]);
        } else if (std::strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) {
            seconds = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--stream") == 0) {
            stream = true;
        } else if (std::strcmp(argv[i], "--form") == 0 && i + 1 < argc) {
            form = argv[++i];
        } else if (std::strcmp(argv[i], "--cases") == 0 && i + 1 < argc) {
            mx_cases = argv[++i];
        } else if (std::strcmp(argv[i], "--synthetic") == 0) {
            synthetic = true;
        } else if (std::strcmp(argv[i], "--dim") == 0 && i + 1 < argc) {
            synth.dim = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--inter") == 0 && i + 1 < argc) {
            synth.inter = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--k") == 0 && i + 1 < argc) {
            synth.k = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--experts") == 0 && i + 1 < argc) {
            synth.experts = std::atoi(argv[++i]);
        } else {
            bad_arg = true;
            break;
        }
    }
    if (bad_arg ||
        (form != "mxfp4" && !(synthetic && (form == "bfp8_b" || parse_synthetic_gguf_type(form).has_value())))) {
        std::fprintf(
            stderr,
            "usage: hostexp_bench [--form mxfp4] [--cases decode,G,chunk,R] [--cpus LIST | --unpinned N]... [--seconds "
            "S] [--stream]\n"
            "       hostexp_bench --form bfp8_b|mxfp4|<ggml-quant> --synthetic --dim D --inter I --k K --experts E\n"
            "                     [--cases decode,G,chunk,R] [--cpus LIST | --unpinned N]... [--seconds S] "
            "[--stream]\n");
        return 64;
    }
    if (pool_args.empty()) {
        pool_args = {{false, "0-15"}, {false, "2-15"}};
    }
    std::vector<int> affinity;  // read before any pool exists
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        sched_getaffinity(0, sizeof set, &set);
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &set)) {
                affinity.push_back(cpu);
            }
        }
    }
    std::vector<std::string> l3_lists;
    const std::map<int, int> group = l3_groups(l3_lists);
    std::vector<Pool> pools;
    for (const auto& [unpinned, arg] : pool_args) {
        if (unpinned) {
            const int n = std::atoi(arg.c_str());
            if (n <= 0) {
                std::fprintf(stderr, "hostexp_bench: --unpinned needs a positive count\n");
                return 64;
            }
            pools.push_back(
                {"unpinned " + arg,
                 ThreadPoolOptions{.cpus = affinity, .unpinned = n},
                 "unpinned over " + format_cpus(affinity)});
        } else {
            const auto cpus = ttiom::host::parse_cpu_list(arg);
            pools.push_back({arg, ThreadPoolOptions{cpus}, placement_of(cpus, group)});
        }
    }
    std::printf("start: %s\n", machine_load().c_str());
    for (std::size_t g = 0; g < l3_lists.size(); ++g) {
        std::printf("L3 %zu: CPUs %s\n", g, l3_lists[g].c_str());
    }
    std::printf("\n");
    if (synthetic) {
        synth.form = form;
        return synthetic_mode(pools, synth, mx_cases, seconds, stream);
    }
    return mxfp4_mode(pools, mx_cases, seconds, stream);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hostexp_bench: %s\n", e.what());
        return 1;
    }
}
