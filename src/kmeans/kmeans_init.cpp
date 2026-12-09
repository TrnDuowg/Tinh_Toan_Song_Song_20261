#include "kmeans/kmeans_variants.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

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

namespace {

double sq_dist(const double* a, const double* b, std::uint64_t d) {
    double s = 0.0;
    for (std::uint64_t j = 0ULL; j < d; ++j) {
        const double diff = a[j] - b[j];
        s += diff * diff;
    }
    return s;
}

// Balanced split [lo, hi) of n points into nblocks, remainder to the first n % nblocks blocks
// (same N/p formula as the MPI contract).
std::uint64_t block_lo(std::uint64_t n, std::uint64_t nblocks, std::uint64_t b) {
    return (n / nblocks) * b + std::min(b, n % nblocks);
}

// Lowers min_dist_sq with the newest centroid and sums each block in index order.
void update_and_block_sums_seq(const double* data,
                               std::uint64_t n,
                               std::uint64_t d,
                               const double* newest,
                               std::vector<double>& min_dist_sq,
                               std::vector<double>& block_sum) {
    const std::uint64_t nblocks = block_sum.size();
    for (std::uint64_t b = 0ULL; b < nblocks; ++b) {
        double s = 0.0;
        for (std::uint64_t i = block_lo(n, nblocks, b); i < block_lo(n, nblocks, b + 1ULL); ++i) {
            double& md = min_dist_sq[static_cast<std::size_t>(i)];
            md = std::min(md, sq_dist(data + static_cast<std::size_t>(i * d), newest, d));
            s += md;
        }
        block_sum[static_cast<std::size_t>(b)] = s;
    }
}

#ifdef _OPENMP
// Parallel twin of update_and_block_sums_seq: blocks are fixed by block_sum.size(), not by the
// team size, so the result depends only on (seed, threads) and matches seq when threads == 1.
void update_and_block_sums_omp(const double* data,
                               std::uint64_t n,
                               std::uint64_t d,
                               const double* newest,
                               std::vector<double>& min_dist_sq,
                               std::vector<double>& block_sum,
                               int threads) {
    double* md = min_dist_sq.data();
    double* bs = block_sum.data();
    std::uint64_t nblocks = block_sum.size();
#pragma omp parallel default(none) shared(data, n, d, newest, md, bs, nblocks) num_threads(threads)
    {
#pragma omp for schedule(runtime)
        for (std::uint64_t i = 0ULL; i < n; ++i) {
            md[i] = std::min(md[i], sq_dist(data + static_cast<std::size_t>(i * d), newest, d));
        }
        const std::uint64_t tid = static_cast<std::uint64_t>(omp_get_thread_num());
        const std::uint64_t team = static_cast<std::uint64_t>(omp_get_num_threads());
        for (std::uint64_t b = tid; b < nblocks; b += team) {
            double s = 0.0;
            for (std::uint64_t i = block_lo(n, nblocks, b); i < block_lo(n, nblocks, b + 1ULL); ++i) {
                s += md[i];
            }
            bs[b] = s;
        }
    }
}
#endif

// Two-level prefix sum: level 1 picks the block, level 2 scans inside it. Strict '>' means a
// zero-weight point (already chosen or identical to a centroid) is never picked here.
std::uint64_t pick_weighted(std::uint64_t n,
                            const std::vector<double>& min_dist_sq,
                            const std::vector<double>& block_sum,
                            double target) {
    const std::uint64_t nblocks = block_sum.size();
    std::uint64_t pick_b = nblocks;
    std::uint64_t last_nonzero_b = nblocks;
    double prefix = 0.0;
    double pick_prefix = 0.0;
    double last_nonzero_prefix = 0.0;
    for (std::uint64_t b = 0ULL; b < nblocks; ++b) {
        const double w = block_sum[static_cast<std::size_t>(b)];
        if (w > 0.0) {
            last_nonzero_b = b;
            last_nonzero_prefix = prefix;
            if (prefix + w > target) {
                pick_b = b;
                pick_prefix = prefix;
                break;
            }
        }
        prefix += w;
    }
    if (pick_b == nblocks) {  // target == total after FP rounding
        pick_b = last_nonzero_b;
        pick_prefix = last_nonzero_prefix;
    }

    const double local_target = target - pick_prefix;
    double cum = 0.0;
    std::uint64_t last_positive = n;
    for (std::uint64_t i = block_lo(n, nblocks, pick_b); i < block_lo(n, nblocks, pick_b + 1ULL); ++i) {
        const double w = min_dist_sq[static_cast<std::size_t>(i)];
        if (w > 0.0) {
            last_positive = i;
            cum += w;
            if (cum > local_target) {
                return i;
            }
        }
    }
    return last_positive;  // block_sum > 0 guarantees one positive weight
}

// Returns the r-th (0-based) index with chosen[i] == 0.
std::uint64_t pick_unchosen(const std::vector<std::uint8_t>& chosen, std::uint64_t r) {
    for (std::size_t i = 0U; i < chosen.size(); ++i) {
        if (chosen[i] == 0U) {
            if (r == 0ULL) {
                return static_cast<std::uint64_t>(i);
            }
            --r;
        }
    }
    throw std::logic_error("init_kmeanspp: fewer unchosen points than expected");
}

} // namespace

std::vector<double> init_kmeanspp(const double* data,
                                  std::uint64_t n,
                                  std::uint64_t d,
                                  std::uint64_t k,
                                  std::uint64_t seed,
                                  bool parallel,
                                  int threads,
                                  OmpScheduleKind schedule,
                                  int chunk) {
    if (data == nullptr) {
        throw std::invalid_argument("init_kmeanspp received null data pointer");
    }
    if (n == 0ULL || d == 0ULL) {
        throw std::invalid_argument("init_kmeanspp requires n >= 1 and d >= 1");
    }
    if (k == 0ULL || k > n) {
        throw std::invalid_argument("init_kmeanspp requires 1 <= k <= n");
    }
    if (n > std::numeric_limits<std::uint64_t>::max() / d ||
        k > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(d)) {
        throw std::invalid_argument("init_kmeanspp dimensions overflow addressable memory");
    }
    if (threads < 1 || chunk < 0) {
        throw std::invalid_argument("init_kmeanspp requires threads >= 1 and chunk >= 0");
    }
    // parallel == false never touches OpenMP, even with threads > 1 (--init-omp 0).
    const std::uint64_t nblocks =
        parallel ? std::min<std::uint64_t>(static_cast<std::uint64_t>(threads), n) : 1ULL;
    if (parallel) {
#ifdef _OPENMP
        omp_set_dynamic(0);
        omp_sched_t kind = omp_sched_static;
        switch (schedule) {
            case OmpScheduleKind::Static: kind = omp_sched_static; break;
            case OmpScheduleKind::Dynamic: kind = omp_sched_dynamic; break;
            case OmpScheduleKind::Guided: kind = omp_sched_guided; break;
        }
        omp_set_schedule(kind, chunk);
#else
        throw std::invalid_argument("init_kmeanspp parallel requires an OpenMP build");
#endif
    } else {
        (void)schedule;
    }

    std::vector<double> centroids(static_cast<std::size_t>(k * d));
    std::vector<double> min_dist_sq(static_cast<std::size_t>(n),
                                    std::numeric_limits<double>::infinity());
    std::vector<std::uint8_t> chosen(static_cast<std::size_t>(n), 0U);
    std::vector<double> block_sum(static_cast<std::size_t>(nblocks), 0.0);

    std::mt19937_64 rng(seed);
    auto take = [&](std::uint64_t c, std::uint64_t idx) {
        chosen[static_cast<std::size_t>(idx)] = 1U;
        const double* src = data + static_cast<std::size_t>(idx * d);
        std::copy(src, src + static_cast<std::size_t>(d),
                  centroids.data() + static_cast<std::size_t>(c * d));
    };
    take(0ULL, std::uniform_int_distribution<std::uint64_t>(0ULL, n - 1ULL)(rng));

    for (std::uint64_t c = 1ULL; c < k; ++c) {
        const double* newest = centroids.data() + static_cast<std::size_t>((c - 1ULL) * d);
        if (parallel) {
#ifdef _OPENMP
            update_and_block_sums_omp(data, n, d, newest, min_dist_sq, block_sum, threads);
#endif
        } else {
            update_and_block_sums_seq(data, n, d, newest, min_dist_sq, block_sum);
        }

        double total = 0.0;
        for (double s : block_sum) {
            total += s;
        }
        if (!std::isfinite(total)) {
            throw std::invalid_argument("init_kmeanspp: squared distances overflow double");
        }

        if (total <= 0.0) {
            // Every remaining point coincides with a chosen centroid: pick uniformly among unchosen.
            const std::uint64_t r =
                std::uniform_int_distribution<std::uint64_t>(0ULL, n - c - 1ULL)(rng);
            take(c, pick_unchosen(chosen, r));
        } else {
            const double target = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * total;
            take(c, pick_weighted(n, min_dist_sq, block_sum, target));
        }
    }
    return centroids;
}

std::vector<double> init_centroids(const bin_io::MatrixData& matrix, const KMeansConfig& cfg) {
    if (matrix.n == 0ULL || matrix.d == 0ULL) {
        throw std::invalid_argument("init_centroids requires n >= 1 and d >= 1");
    }
    if (matrix.n > std::numeric_limits<std::uint64_t>::max() / matrix.d ||
        matrix.data.size() != static_cast<std::size_t>(matrix.n * matrix.d)) {
        throw std::invalid_argument("init_centroids: matrix data size does not match n * d");
    }
    validate_kmeans_config(cfg, matrix.n, matrix.d);

    switch (cfg.init_method) {
        case InitMethod::Forgy:
            return init_forgy(matrix.data.data(), matrix.n, matrix.d, cfg.k, cfg.seed);
        case InitMethod::KMeansPP:
            return init_kmeanspp(matrix.data.data(), matrix.n, matrix.d, cfg.k, cfg.seed,
                                 cfg.init_parallel, cfg.threads, cfg.schedule, cfg.chunk);
    }
    throw std::invalid_argument("init_centroids: unknown InitMethod");
}

} // namespace ttss_kmeans
