#include "kmeans/kmeans_variants.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace ttss_kmeans {

std::vector<double> init_forgy(const double* data,
                               std::uint64_t n,
                               std::uint64_t d,
                               std::uint64_t k,
                               std::uint64_t seed) {
    if (data == nullptr) {
        throw std::invalid_argument("init_forgy received null data pointer");
    }
    if (n == 0ULL || d == 0ULL) {
        throw std::invalid_argument("init_forgy requires n >= 1 and d >= 1");
    }
    if (k == 0ULL || k > n) {
        throw std::invalid_argument("init_forgy requires 1 <= k <= n");
    }
    if (n > std::numeric_limits<std::uint64_t>::max() / d ||
        k > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(d)) {
        throw std::invalid_argument("init_forgy dimensions overflow addressable memory");
    }

    // Floyd's algorithm: O(K) time and O(K) memory to sample K distinct indices uniformly.
    std::mt19937_64 rng(seed);
    std::unordered_set<std::uint64_t> used;
    used.reserve(static_cast<std::size_t>(k) * 2U);

    std::vector<std::uint64_t> chosen;
    chosen.reserve(static_cast<std::size_t>(k));

    for (std::uint64_t r = n - k; r < n; ++r) {
        std::uniform_int_distribution<std::uint64_t> dist(0ULL, r);
        const std::uint64_t candidate = dist(rng);
        if (used.insert(candidate).second) {
            chosen.push_back(candidate);
        } else {
            used.insert(r);
            chosen.push_back(r);
        }
    }

    std::vector<double> centroids(static_cast<std::size_t>(k * d));
    for (std::uint64_t c = 0ULL; c < k; ++c) {
        const std::uint64_t src_idx = chosen[static_cast<std::size_t>(c)];
        const double* src = data + static_cast<std::size_t>(src_idx * d);
        double* dst = centroids.data() + static_cast<std::size_t>(c * d);
        std::copy(src, src + static_cast<std::size_t>(d), dst);
    }

    return centroids;
}

} // namespace ttss_kmeans
