#include "common/timer.hpp"
#include "kmeans/kmeans_common.hpp"
#include "kmeans/kmeans_variants.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ttss_kmeans {

KMeansResult run_kmeans_seq_simd(const bin_io::MatrixData& matrix,
                                 const KMeansConfig& cfg,
                                 const std::vector<double>* initial_centroids) {
    KMeansResult res;
    std::vector<double> c_old;
    detail::prepare_kmeans_run(
        matrix, cfg, KMeansVariant::SeqSimd, initial_centroids, res, c_old);

    const std::uint64_t n = res.n;
    const std::uint64_t d = res.d;
    const std::uint64_t k = res.k;
    const double* x = matrix.data.data();

    std::vector<double> c_new(static_cast<std::size_t>(k * d), 0.0);
    std::vector<double> sums(static_cast<std::size_t>(k * d), 0.0);
    std::vector<std::uint64_t> counts(static_cast<std::size_t>(k), 0ULL);

    if (cfg.record_sse_history) {
        res.history.reserve(cfg.max_iter);
    }

    double prev_sse = 0.0;
    const auto compute_start = timer::now();

    for (std::uint32_t iter = 1U; iter <= cfg.max_iter; ++iter) {
        const auto iter_start = timer::now();

        // Phase 1: Assignment with SIMD reduction across feature dimensions D
        const auto assign_start = timer::now();
        std::uint64_t changed_points = 0ULL;
        for (std::uint64_t i = 0ULL; i < n; ++i) {
            const double* xi = x + static_cast<std::size_t>(i * d);
            double best_dist = std::numeric_limits<double>::infinity();
            std::uint64_t best_k = 0ULL;

            for (std::uint64_t c = 0ULL; c < k; ++c) {
                const double* cc = c_old.data() + static_cast<std::size_t>(c * d);
                double dist = 0.0;
#if defined(_OPENMP) || defined(_OPENMP_SIMD)
#pragma omp simd reduction(+ : dist)
#endif
                for (std::uint64_t j = 0ULL; j < d; ++j) {
                    const double diff = xi[static_cast<std::size_t>(j)] -
                                        cc[static_cast<std::size_t>(j)];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_k = c;
                }
            }

            if (best_k != res.labels[static_cast<std::size_t>(i)]) {
                res.labels[static_cast<std::size_t>(i)] = best_k;
                ++changed_points;
            }
        }
        res.t_assign_ms += timer::elapsed_ms(assign_start, timer::now());

        // Phase 2: Accumulate, update centroids (preserving empty clusters), and compute SSE on c_new
        const auto update_start = timer::now();
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0ULL);

        for (std::uint64_t i = 0ULL; i < n; ++i) {
            const std::uint64_t cid = res.labels[static_cast<std::size_t>(i)];
            ++counts[static_cast<std::size_t>(cid)];
            const double* xi = x + static_cast<std::size_t>(i * d);
            double* sum_dst = sums.data() + static_cast<std::size_t>(cid * d);
#if defined(_OPENMP) || defined(_OPENMP_SIMD)
#pragma omp simd
#endif
            for (std::uint64_t j = 0ULL; j < d; ++j) {
                sum_dst[static_cast<std::size_t>(j)] += xi[static_cast<std::size_t>(j)];
            }
        }

        detail::finalize_centroids_from_buffers(k, d, sums, counts, c_old, c_new);

        double curr_sse = 0.0;
        for (std::uint64_t i = 0ULL; i < n; ++i) {
            const std::uint64_t cid = res.labels[static_cast<std::size_t>(i)];
            const double* xi = x + static_cast<std::size_t>(i * d);
            const double* cc = c_new.data() + static_cast<std::size_t>(cid * d);
            double dist = 0.0;
#if defined(_OPENMP) || defined(_OPENMP_SIMD)
#pragma omp simd reduction(+ : dist)
#endif
            for (std::uint64_t j = 0ULL; j < d; ++j) {
                const double diff = xi[static_cast<std::size_t>(j)] -
                                    cc[static_cast<std::size_t>(j)];
                dist += diff * diff;
            }
            curr_sse += dist;
        }

        c_old.swap(c_new);
        res.t_update_ms += timer::elapsed_ms(update_start, timer::now());

        const double iter_ms = timer::elapsed_ms(iter_start, timer::now());
        if (cfg.record_sse_history) {
            res.history.push_back(KMeansIterStat{iter, curr_sse, changed_points, iter_ms});
        }

        res.iters_done = iter;
        res.final_sse = curr_sse;

        if (detail::should_stop_lloyd(cfg, iter, prev_sse, curr_sse, changed_points)) {
            res.converged = true;
            break;
        }
        prev_sse = curr_sse;
    }

    const double raw_compute_ms = timer::elapsed_ms(compute_start, timer::now());
    const double compute_ms =
        std::max(raw_compute_ms, res.t_assign_ms + res.t_update_ms + res.t_comm_ms);
    res.centroids = std::move(c_old);
    detail::finalize_kmeans_metrics(res, compute_ms);
    return res;
}

} // namespace ttss_kmeans
