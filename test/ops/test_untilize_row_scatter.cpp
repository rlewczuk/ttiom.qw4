// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::untilize_row_scatter on the device, against both ttnn::untilize + ops::write_rows and a host scatter
// of the src rows, compared bit for bit over all of dst (prefilled with a random pattern so untouched rows are
// checked too).

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "alloc_check.hpp"
#include "device_fixture.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/untilize_row_scatter.hpp"

using ttiom::ops::skip_row;
using ttiom::ops::untilize_row_scatter;
using ttiom::ops::write_rows;
using ttiom::test::dense::device;

namespace {

using Bits = std::vector<std::uint32_t>;  // fp32 bit patterns, row-major
using Ids = std::vector<std::uint32_t>;
using tt::tt_metal::BufferType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;

const MemoryConfig dram{};
const MemoryConfig l1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

TensorSpec spec(
    DataType dtype,
    const std::vector<std::uint32_t>& shape,
    ttnn::Layout layout = ttnn::Layout::ROW_MAJOR,
    const MemoryConfig& memory = dram) {
    return TensorSpec(ttnn::Shape(shape), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), memory));
}

// splitmix64
struct Random {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    std::uint32_t below(std::uint64_t n) { return static_cast<std::uint32_t>(next() % n); }
};

// Random fp32 bit patterns, with -0, NaN payloads, infinities and denormals at the start of every row.
Bits matrix(std::uint32_t rows, std::uint32_t width, std::uint64_t seed) {
    Random rng{seed};
    Bits b(std::size_t{rows} * width);
    for (auto& v : b) {
        v = static_cast<std::uint32_t>(rng.next());
    }
    const std::uint32_t specials[] = {0x8000'0000, 0x7FC0'0001, 0xFF80'0123, 0x7F80'0000, 0x0000'0001, 0x807F'FFFF};
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::copy_n(
            std::begin(specials),
            std::min<std::size_t>(std::size(specials), width),
            b.begin() + std::ptrdiff_t{r} * width);
    }
    return b;
}

std::vector<float> floats(const Bits& b) {
    std::vector<float> f(b.size());
    std::transform(b.begin(), b.end(), f.begin(), [](std::uint32_t v) { return std::bit_cast<float>(v); });
    return f;
}

Bits bits(const std::vector<float>& f) {
    Bits b(f.size());
    std::transform(f.begin(), f.end(), b.begin(), [](float v) { return std::bit_cast<std::uint32_t>(v); });
    return b;
}

ttnn::Tensor ids_tensor(const Ids& ids, ttnn::MeshDevice* dev = &device(), const MemoryConfig& memory = dram) {
    return ttnn::Tensor::from_vector(
        ids, spec(DataType::UINT32, {static_cast<std::uint32_t>(ids.size())}, ttnn::Layout::ROW_MAJOR, memory), dev);
}

struct Src {
    std::uint32_t num_rows, width;
    ttnn::Tensor tensor;
    Bits host;

    Src(std::uint32_t r, std::uint32_t w, std::uint64_t seed, ttnn::MeshDevice* dev = &device()) :
        num_rows(r),
        width(w),
        tensor(ttnn::Tensor::from_vector(
            floats(matrix(r, w, seed)), spec(DataType::FLOAT32, {1, 1, r, w}, ttnn::Layout::TILE), dev)),
        host(bits((dev == nullptr ? tensor : tensor.cpu()).to_vector<float>())) {}
};

struct Dst {
    std::uint32_t num_rows, width;
    Bits host;
    ttnn::Tensor tensor;

    Dst(std::uint32_t t, std::uint32_t w, std::uint64_t seed) :
        num_rows(t),
        width(w),
        host(matrix(t, w, seed)),
        tensor(ttnn::Tensor::from_vector(floats(host), spec(DataType::FLOAT32, {1, 1, t, w}), &device())) {}

    void apply(const Bits& src, const Ids& ids, std::uint32_t row_offset) {
        for (std::size_t r = 0; r < ids.size(); ++r) {
            if (row_offset < num_rows && ids[r] < num_rows - row_offset) {
                std::copy_n(
                    src.begin() + static_cast<std::ptrdiff_t>(r * width),
                    width,
                    host.begin() + static_cast<std::ptrdiff_t>(std::size_t{ids[r] + row_offset} * width));
            }
        }
    }

    static void check_bit_vectors(const Bits& got, const Bits& expected, std::uint32_t w, const std::string& what) {
        REQUIRE(got.size() == expected.size());
        std::set<std::uint32_t> wrong;
        for (std::size_t k = 0; k < got.size(); ++k) {
            if (got[k] != expected[k]) {
                wrong.insert(static_cast<std::uint32_t>(k / w));
            }
        }
        if (wrong.empty()) {
            CHECK(true);
            return;
        }
        std::string list;
        for (std::uint32_t r : wrong) {
            if (!list.empty()) {
                list += ", ";
            }
            list += std::to_string(r);
            if (list.size() > 80) {
                list += ", ...";
                break;
            }
        }
        FAIL_CHECK(what << ": " << wrong.size() << " rows differ (" << list << ")");
    }

    void check_bits(const Bits& expected, const std::string& what) const {
        check_bit_vectors(bits(tensor.to_vector<float>()), expected, width, what);
    }

    void check(const std::string& what) const { check_bits(host, what); }
};

// Scattered row ids: ~79% valid unique targets in [0, T), plus explicit empty tile rows (k = 0) and skip_row.
Ids scattered_ids(std::uint32_t r, std::uint32_t t, std::uint64_t seed, bool with_empty_tile_row) {
    Random rng{seed};
    std::vector<std::uint32_t> pool(t);
    std::iota(pool.begin(), pool.end(), 0U);
    for (std::uint32_t i = 0; i < r && i < t; ++i) {
        std::swap(pool[i], pool[i + rng.below(t - i)]);
    }
    Ids ids(r, skip_row);
    for (std::uint32_t i = 0; i < r; ++i) {
        if (rng.below(100) < 79) {
            ids[i] = pool[i];
        }
    }
    if (with_empty_tile_row && r >= 64) {
        // Leave tile row 1 completely skipped (k = 0).
        std::fill_n(ids.begin() + 32, 32, skip_row);
    }
    return ids;
}

}  // namespace

TEST_CASE("qwen prefill shapes: bit-exact against untilize + write_rows and host scatter") {
    constexpr std::uint32_t W = 2048;
    constexpr std::uint32_t T = 16384;
    // Upload the 128 MiB base destination once and reset got/ref on-device per R (avoids 11 redundant 128 MiB H2D
    // uploads and 6 redundant 128 MiB D2H readbacks).
    const Dst base(T, W, 0x1002ULL);
    const TensorSpec dst_spec = spec(DataType::FLOAT32, {1, 1, T, W});
    ttnn::Tensor got_tensor = ttnn::create_device_tensor(dst_spec, &device());
    ttnn::Tensor ref_tensor = ttnn::create_device_tensor(dst_spec, &device());
    for (const std::uint32_t R : {4096U, 2048U, 1024U, 512U, 128U, 32U}) {
        const std::uint64_t seed = 0x1000ULL + R;
        const Src src(R, W, seed);
        const Ids ids = scattered_ids(R, T, seed + 1, R >= 64);
        const ttnn::Tensor rows = ids_tensor(ids);

        ttnn::copy(base.tensor, got_tensor);
        untilize_row_scatter(src.tensor, rows, got_tensor, 0);
        const Bits got_bits = bits(got_tensor.to_vector<float>());
        Bits expected_host = base.host;
        for (std::size_t r = 0; r < ids.size(); ++r) {
            if (ids[r] < T) {
                std::copy_n(
                    src.host.begin() + static_cast<std::ptrdiff_t>(r * W),
                    W,
                    expected_host.begin() + static_cast<std::ptrdiff_t>(std::size_t{ids[r]} * W));
            }
        }
        Dst::check_bit_vectors(got_bits, expected_host, W, "host scatter R=" + std::to_string(R));

        // Also compare bit-for-bit against main's ttnn::untilize + ops::write_rows path.
        ttnn::copy(base.tensor, ref_tensor);
        write_rows(ttnn::untilize(src.tensor), rows, ref_tensor, 0);
        Dst::check_bit_vectors(
            got_bits, bits(ref_tensor.to_vector<float>()), W, "untilize+write_rows R=" + std::to_string(R));
    }
}

TEST_CASE("small and uneven widths, row_offset, out-of-range targets, and rows in L1") {
    std::uint64_t seed = 0x2000ULL;
    for (const std::uint32_t W : {32U, 64U, 96U, 256U, 288U, 480U}) {
        for (const std::uint32_t R : {32U, 64U, 128U}) {
            const std::uint32_t T = R + 20;
            const std::uint32_t row_offset = 17;
            const Src src(R, W, seed++);
            Ids ids = scattered_ids(R, T, seed++, R >= 64);
            // Force a couple of targets to >= T - row_offset (must be skipped) and one to 0xFFFF'FFFE.
            ids[0] = T - row_offset;
            ids[1] = T - row_offset + 5;
            ids[2] = 0xFFFF'FFFEU;
            // Test with rows in L1.
            const ttnn::Tensor rows = ids_tensor(ids, &device(), l1);
            Dst dst(T, W, seed++);
            untilize_row_scatter(src.tensor, rows, dst.tensor, row_offset);
            dst.apply(src.host, ids, row_offset);
            dst.check("W=" + std::to_string(W) + " R=" + std::to_string(R) + " L1 rows");
        }
    }
    // W = 480 (wt = 15, block_ct = 3) with R > max_cores * 32 so cores get work_count >= 2.
    {
        constexpr std::uint32_t R = 4096;
        constexpr std::uint32_t W = 480;
        constexpr std::uint32_t T = R + 64;
        const Src src_multi(R, W, seed++);
        const Ids ids_multi = scattered_ids(R, T, seed++, true);
        Dst dst_multi(T, W, seed++);
        untilize_row_scatter(src_multi.tensor, ids_tensor(ids_multi), dst_multi.tensor, 0);
        dst_multi.apply(src_multi.host, ids_multi, 0);
        dst_multi.check("W=480 R=4096 multi-work-item");
    }
    // row_offset >= T: every row must be skipped, dst untouched.
    const Src src(32, 64, seed++);
    Ids ids(32);
    std::iota(ids.begin(), ids.end(), 0U);
    Dst dst(10, 64, seed++);
    untilize_row_scatter(src.tensor, ids_tensor(ids), dst.tensor, 10);
    dst.check("row_offset == T leaves dst untouched");
}

TEST_CASE("validation: invalid calls throw") {
    const auto tensor = [](DataType dtype,
                           const std::vector<std::uint32_t>& shape,
                           ttnn::Layout layout = ttnn::Layout::ROW_MAJOR,
                           const MemoryConfig& memory = dram) {
        return ttnn::create_device_tensor(spec(dtype, shape, layout, memory), &device());
    };
    const auto tile = ttnn::Layout::TILE;
    const ttnn::Tensor src = tensor(DataType::FLOAT32, {1, 1, 32, 128}, tile);
    const ttnn::Tensor dst = tensor(DataType::FLOAT32, {1, 1, 4, 128});
    const ttnn::Tensor rows = ids_tensor(Ids(32, skip_row));
    CHECK_NOTHROW(untilize_row_scatter(src, rows, dst));

    const ttnn::Tensor src_bf16 = tensor(DataType::BFLOAT16, {1, 1, 32, 128}, tile);
    const ttnn::Tensor src_rm = tensor(DataType::FLOAT32, {1, 1, 32, 128});
    const ttnn::Tensor src_l1 = tensor(DataType::FLOAT32, {1, 1, 32, 128}, tile, l1);
    const ttnn::Tensor src_short = tensor(DataType::FLOAT32, {1, 1, 16, 128}, tile);
    const ttnn::Tensor src_narrow = tensor(DataType::FLOAT32, {1, 1, 32, 48}, tile);
    const ttnn::Tensor dst_tile = tensor(DataType::FLOAT32, {1, 1, 32, 128}, tile);
    const ttnn::Tensor dst_bf16 = tensor(DataType::BFLOAT16, {1, 1, 4, 128});
    const ttnn::Tensor dst_wide = tensor(DataType::FLOAT32, {1, 1, 4, 256});
    const ttnn::Tensor dst_l1 = tensor(DataType::FLOAT32, {1, 1, 4, 128}, ttnn::Layout::ROW_MAJOR, l1);
    const ttnn::Tensor dst_narrow = tensor(DataType::FLOAT32, {1, 1, 4, 48});
    const ttnn::Tensor rows_long = ids_tensor(Ids(64, skip_row));
    const ttnn::Tensor rows_int32 = tensor(DataType::INT32, {32});
    CHECK_THROWS_WITH(untilize_row_scatter(src_bf16, rows, dst), doctest::Contains("not FLOAT32"));
    CHECK_THROWS_WITH(untilize_row_scatter(src_rm, rows, dst), doctest::Contains("src is not in TILE"));
    CHECK_THROWS_WITH(untilize_row_scatter(src_l1, rows, dst), doctest::Contains("src is not in DRAM"));
    CHECK_THROWS_WITH(
        untilize_row_scatter(src_short, ids_tensor(Ids(16, skip_row)), dst), doctest::Contains("src has shape"));
    CHECK_THROWS_WITH(untilize_row_scatter(src_narrow, rows, dst_narrow), doctest::Contains("src has shape"));
    CHECK_THROWS_WITH(untilize_row_scatter(src, rows, dst_tile), doctest::Contains("dst is not in ROW_MAJOR"));
    CHECK_THROWS_WITH(untilize_row_scatter(src, rows, dst_bf16), doctest::Contains("not FLOAT32"));
    CHECK_THROWS_WITH(untilize_row_scatter(src, rows, dst_wide), doctest::Contains("dst has shape"));
    CHECK_THROWS_WITH(untilize_row_scatter(src, rows, dst_l1), doctest::Contains("dst is not in DRAM"));
    CHECK_THROWS_WITH(untilize_row_scatter(src, rows_long, dst), doctest::Contains("rows has shape"));
    CHECK_THROWS_WITH(untilize_row_scatter(src, rows_int32, dst), doctest::Contains("not UINT32"));
}

TEST_CASE("program cache reuse across different buffers and row_offset") {
    constexpr std::uint32_t R = 128;
    constexpr std::uint32_t W = 256;
    constexpr std::uint32_t T = 200;
    const Src s1(R, W, 41);
    Dst d1(T, W, 42);
    const Ids ids1 = scattered_ids(R, T - 10, 43, true);
    untilize_row_scatter(s1.tensor, ids_tensor(ids1), d1.tensor, 0);
    d1.apply(s1.host, ids1, 0);
    d1.check("first call");

    const std::size_t entries = device().get_program_cache().num_entries();

    const Src s2(R, W, 44);
    Dst d2(T, W, 45);
    const Ids ids2 = scattered_ids(R, T - 25, 46, true);
    untilize_row_scatter(s2.tensor, ids_tensor(ids2), d2.tensor, 25);
    d2.apply(s2.host, ids2, 25);
    d2.check("second call with different buffers and row_offset");

    CHECK(device().get_program_cache().num_entries() == entries);
}

TEST_CASE("trace replay equals eager across two different rows tables") {
    ttnn::MeshDevice* mesh = &device();
    constexpr std::uint32_t R = 256;
    constexpr std::uint32_t W = 2048;
    constexpr std::uint32_t T = 1024;
    Src s(R, W, 51);
    Dst d(T, W, 52);
    Ids ids = scattered_ids(R, T, 53, true);
    ttnn::Tensor rows = ids_tensor(ids);
    untilize_row_scatter(s.tensor, rows, d.tensor, 0);  // compiled before capture
    d.apply(s.host, ids, 0);

    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    untilize_row_scatter(s.tensor, rows, d.tensor, 0);
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));

    for (std::uint64_t seed : {54ULL, 55ULL}) {
        ids = scattered_ids(R, T, seed, true);
        const Src next(R, W, seed + 100, nullptr);  // host-only: no device allocation during trace
        ttnn::copy_to_device(ids_tensor(ids, nullptr), rows, ttnn::QueueId(0));
        ttnn::copy_to_device(next.tensor, s.tensor, ttnn::QueueId(0));
        ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), false);
        d.apply(next.host, ids, 0);
        d.check("trace replay seed=" + std::to_string(seed));
    }
    ttnn::operations::trace::release_trace(mesh, trace);
}

TEST_CASE("no device allocation across repeated calls at [4096, 2048]") {
    constexpr std::uint32_t R = 4096;
    constexpr std::uint32_t W = 2048;
    constexpr std::uint32_t T = 16384;
    const Src s(R, W, 61);
    const Dst d(T, W, 62);
    const ttnn::Tensor rows = ids_tensor(scattered_ids(R, T, 63, true));
    untilize_row_scatter(s.tensor, rows, d.tensor, 0);  // warm program cache
    ttiom::test::dense::expect_no_allocation(device(), [&] {
        for (int i = 0; i < 3; ++i) {
            untilize_row_scatter(s.tensor, rows, d.tensor, 0);
        }
    });
}
