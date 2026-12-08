#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using U = uint64_t;
using Fn = U (*)(const U*, U, U);

#define NIPA __attribute__((noipa))
#define DECL(n) extern "C" U lk_##n(const U*, U, U); extern "C" U ab_##n(const U*, U, U);

// LLVM kernel declarations
DECL(affine)
DECL(quadratic)
DECL(xor_range)
DECL(sum)
DECL(dot_self)
DECL(count)
DECL(bits)
DECL(hash)
DECL(search)
DECL(gcd)
DECL(mix)
DECL(cubic)
DECL(quartic)
DECL(recurrence)
DECL(bitmask)
DECL(clipped_sum)

// C++ baseline kernels
NIPA U cpp_affine(const U*, U, U b) {
    U s = 0;

    for (U i = 0; i < b; ++i)
        s += i * 7 + 3;

    return s;
}

NIPA U cpp_quadratic(const U*, U, U b) {
    U s = 0;

    for (U i = 0; i < b; ++i)
        s += i * i + 3 * i + 7;

    return s;
}

NIPA U cpp_xor_range(const U*, U, U b) {
    U s = 0;

    for (U i = 0; i < b; ++i)
        s ^= i;

    return s;
}

NIPA U cpp_sum(const U* a, U n, U b) {
    U s = b;

    for (U i = 0; i < n; ++i)
        s += a[i];

    return s;
}

NIPA U cpp_dot_self(const U* a, U n, U b) {
    U s = b;

    for (U i = 0; i < n; ++i)
        s += a[i] * a[i];

    return s;
}

NIPA U cpp_count(const U* a, U n, U b) {
    U s = 0;

    for (U i = 0; i < n; ++i)
        s += a[i] < b;

    return s;
}

NIPA U cpp_bits(const U* a, U n, U b) {
    U s = b;

    for (U i = 0; i < n; ++i)
        s += __builtin_popcountll(a[i]);

    return s;
}

NIPA U cpp_hash(const U* a, U n, U b) {
    U s = b;

    for (U i = 0; i < n; ++i) {
        U x = s ^ a[i];
        s = ((x << 13) | (x >> 51)) * 0x9e3779b97f4a7c15ULL;
    }

    return s;
}

NIPA U cpp_search(const U* a, U n, U b) {
    U lo = 0, hi = n;

    while (lo < hi) {
        U mid = lo + ((hi - lo) >> 1);

        if (a[mid] < b)
            lo = mid + 1;
        else
            hi = mid;
    }

    return lo;
}

NIPA U cpp_gcd(const U* a, U n, U b) {
    U s = 0;

    for (U i = 0; i < n; ++i) {
        U x = a[i], y = b;

        while (y) {
            U r = x % y;
            x = y;
            y = r;
        }

        s += x;
    }

    return s;
}

NIPA U cpp_mix(const U* a, U n, U b) {
    U s = b;

    for (U i = 0; i < n; ++i) {
        U x = a[i];
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        s += x ^ (x >> 31);
    }

    return s;
}

NIPA U cpp_cubic(const U*, U, U b) {
    U s = 0;

    for (U i = 0; i < b; ++i)
        s += i * i * i + 3 * i * i + 7;

    return s;
}

// Hand-optimized C++ formulas
NIPA U formula_cubic(const U*, U, U n) {
    U t = (n & 1) ? n * ((n - 1) / 2) : (n / 2) * (n - 1);
    return t * t + t * (2 * n - 1) + 7 * n;
}

NIPA U formula_affine(const U*, U, U n) {
    U t = (n & 1) ? n * ((n - 1) / 2) : (n / 2) * (n - 1);
    return 7 * t + 3 * n;
}

NIPA U formula_quadratic(const U*, U, U n) {
    U t = (n & 1) ? n * ((n - 1) / 2) : (n / 2) * (n - 1);
    return t * (2 * n - 1) * 0xaaaaaaaaaaaaaaabULL + 3 * t + 7 * n;
}

NIPA U formula_xor_range(const U*, U, U n) {
    switch (n & 3) {
        case 0: return 0;
        case 1: return n - 1;
        case 2: return 1;
        default: return n;
    }
}

// Additional baseline and formula pairs
NIPA U cpp_quartic(const U*, U, U n) {
    U s = 0;

    for (U i = 0; i < n; ++i)
        s += i * i * i * i;

    return s;
}

NIPA U formula_quartic(const U*, U, U n) {
    U t = (n / 2) * ((n - 1) | 1);
    return t * (2 * n - 1) * (3 * n * n - 3 * n - 1) * 0xeeeeeeeeeeeeeeefULL;
}

NIPA U cpp_recurrence(const U*, U, U n) {
    U s = 5;

    for (U i = 0; i < n; ++i)
        s = s * 3 + 7;

    return s;
}

NIPA U formula_recurrence(const U*, U, U n) {
    U s = 5, m = 3, a = 7;

    while (n) {
        if (n & 1)
            s = s * m + a;

        a *= m + 1;
        m *= m;
        n >>= 1;
    }

    return s;
}

NIPA U cpp_bitmask(const U*, U, U n) {
    U s = 0xffff;

    for (U i = 0; i < n; ++i)
        s &= n * 17;

    return s;
}

NIPA U formula_bitmask(const U*, U, U n) {
    return n ? 0xffff & (n * 17) : 0xffff;
}

NIPA U cpp_clipped_sum(const U* a, U n, U b) {
    U s = 0;

    for (U i = 0; i < std::min(n, b % 2048); ++i)
        s += a[i];

    return s;
}

// Benchmark registry
struct Kernel {
    const char* name;
    Fn cpp, llvm, ab, formula;
};

#define K(n, f) {#n, cpp_##n, lk_##n, ab_##n, f}

const Kernel kernels[] = {
    K(affine, formula_affine),
    K(quadratic, formula_quadratic),
    K(xor_range, formula_xor_range),
    K(sum, nullptr),
    K(dot_self, nullptr),
    K(count, nullptr),
    K(bits, nullptr),
    K(hash, nullptr),
    K(search, nullptr),
    K(gcd, nullptr),
    K(mix, nullptr),
    K(cubic, formula_cubic),
    K(quartic, formula_quartic),
    K(recurrence, formula_recurrence),
    K(bitmask, formula_bitmask),
    K(clipped_sum, nullptr)
};

volatile U sink = 0;

struct Input {
    const U* p;
    U n, b;
};

// Native execution timing
NIPA double measure(Fn f, const std::vector<Input>& inputs, U repeat) {
    auto start = std::chrono::steady_clock::now();
    U s = 0;

    for (U k = 0; k < repeat; ++k)
        for (const auto& x : inputs)
            s += f(x.p, x.n, x.b);

    auto end = std::chrono::steady_clock::now();
    sink = s;

    return std::chrono::duration<double, std::nano>(end - start).count() / double(repeat * inputs.size());
}

int main(int argc, char** argv) {
    // Separate deterministic seeds for training and held-out measurements.
    const bool train = argc > 1 && std::string(argv[1]) == "train";
    const U seed = train ? 0x746172696eULL : 0x68656c646f7574ULL + (argc > 2 ? std::stoull(argv[2]) : 0);
    std::mt19937_64 rng(seed);

    // Generate inputs, including sorted arrays for binary search.
    std::vector<std::vector<U>> buffers(64);

    for (auto& a : buffers) {
        a.resize(256 + rng() % 1025);

        for (auto& v : a)
            v = rng();
    }

    auto sorted = buffers;

    for (auto& a : sorted)
        std::sort(a.begin(), a.end());

    std::vector<Input> inputs;
    size_t checks = 0;

    for (size_t j = 0; j < std::size(kernels); ++j) {
        const auto& k = kernels[j];
        inputs.clear();

        for (auto& a : (j == 8 ? sorted : buffers)) {
            U b = k.formula ? 64 + rng() % 2048 : rng();

            if (j == 8 && rng() % 2 == 0)
                b = a[rng() % a.size()];

            inputs.push_back({a.data(), U(a.size()), b});
        }

        // Compare outputs, including edge cases, before timing.
        auto checks_in = inputs;
        checks_in.push_back({nullptr, 0, 0});
        checks_in.push_back({nullptr, 0, 1});
        auto& edge = j == 8 ? sorted[0] : buffers[0];
        checks_in.push_back({edge.data(), U(edge.size()), 0});

        for (auto x : checks_in) {
            U v = k.cpp(x.p, x.n, x.b);

            if (v != k.llvm(x.p, x.n, x.b) || v != k.ab(x.p, x.n, x.b) || (k.formula && v != k.formula(x.p, x.n, x.b)))
                throw std::runtime_error(std::string("mismatch ") + k.name);

            checks += k.formula ? 3 : 2;
        }

        // Calibrate repetitions using the C++ baseline.
        U repeat = 1;

        while (repeat < 4096 && measure(k.cpp, inputs, repeat) * repeat * inputs.size() < 1000000)
            repeat *= 2;

        std::array<Fn, 4> f = {k.cpp, k.llvm, k.ab, k.formula};
        size_t variants = k.formula ? 4 : 3;

        // Warm up each implementation.
        for (size_t v = 0; v < variants; ++v)
            measure(f[v], inputs, repeat);

        // Collect nine timing samples in rotating order.
        std::array<std::vector<double>, 4> samples;

        for (size_t round = 0; round < 9; ++round) {
            for (size_t q = 0; q < variants; ++q) {
                size_t v = (q + round) % variants;
                samples[v].push_back(measure(f[v], inputs, repeat));
            }
        }

        // Output median timings for held-out runs only.
        if (!train) {
            std::cout << k.name << ',' << repeat;

            for (size_t v = 0; v < variants; ++v) {
                auto& s = samples[v];
                std::sort(s.begin(), s.end());
                std::cout << ',' << s[s.size() / 2];
            }

            if (!k.formula)
                std::cout << ',';

            std::cout << '\n';
        }
    }

    std::cerr << (train ? "training" : "held-out") << " comparisons passed: " << checks << "; sink=" << sink << '\n';
}
