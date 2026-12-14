// SPDX-License-Identifier: Apache-2.0

#pragma once

// Synthetic RNG and aligned buffers for the test_hostexp suites.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>

namespace ttiom::test::host {

// 4 KiB-aligned bytes, freed on destruction.
struct AlignedBytes {
    struct Free {
        void operator()(std::byte* ptr) const { std::free(ptr); }
    };
    std::unique_ptr<std::byte, Free> p;
    std::size_t size = 0;
    explicit AlignedBytes(std::size_t bytes) : size((bytes + 4095) / 4096 * 4096) {
        p.reset(static_cast<std::byte*>(std::aligned_alloc(4096, size)));
        if (!p) {
            throw std::bad_alloc();
        }
    }
    std::byte* data() const { return p.get(); }
};

// splitmix64: fast, and the same stream on every run.
class Rng {
public:
    explicit Rng(std::uint64_t seed) : state_(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }  // [0, 1)
    double uniform(double lo, double hi) { return lo + (hi - lo) * uniform(); }
    double normal() {  // Box-Muller
        const double u1 = uniform();
        const double u2 = uniform();
        return std::sqrt(-2.0 * std::log(1.0 - u1)) * std::cos(6.283185307179586 * u2);
    }
    std::size_t below(std::size_t n) { return static_cast<std::size_t>(next() % n); }

private:
    std::uint64_t state_;
};

}  // namespace ttiom::test::host
