#ifndef TTSS_KMEANS_COMMON_HPP
#define TTSS_KMEANS_COMMON_HPP

#include "common/bin_io.hpp"
#include "common/memory.hpp"
#include "common/timer.hpp"
#include "kmeans/kmeans_variants.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ttss_kmeans::detail {

inline void prepare_kmeans_run(const bin_io::MatrixData& matrix,
                               const KMeansConfig& cfg,
                               KMeansVariant expected_variant,
                               const std::vector<double>* initial_centroids,
                               KMeansResult& out_res,
                               std::vector<double>& out_centroids) {
    if (cfg.variant != expected_variant) {
        throw std::invalid_argument("KMeans variant does not match selected runner");
    }
    if (matrix.n == 0ULL || matrix.d == 0ULL) {
        throw std::invalid_argument("Matrix must have n >= 1 and d >= 1");
    }
    if (matrix.n > std::numeric_limits<std::uint64_t>::max() / matrix.d) {
        throw std::invalid_argument("Matrix dimensions overflow uint64_t");
    }
    if (matrix.data.size() != static_cast<std::size_t>(matrix.n * matrix.d)) {
        throw std::invalid_argument("Matrix data size does not match n * d");
    }

    validate_kmeans_config(cfg, matrix.n, matrix.d);

    out_res = KMeansResult{};
    out_res.n = matrix.n;
    out_res.d = matrix.d;
    out_res.k = cfg.k;
    out_res.t_io_ms = 0.0;

    const auto init_start = timer::now();
    if (initial_centroids != nullptr) {
        if (cfg.k > std::numeric_limits<std::uint64_t>::max() / matrix.d ||
            initial_centroids->size() != static_cast<std::size_t>(cfg.k * matrix.d)) {
            throw std::invalid_argument("Explicit initial_centroids size does not match K * D");
        }
        for (double v : *initial_centroids) {
            if (!std::isfinite(v)) {
                throw std::invalid_argument("Non-finite value in initial_centroids");
            }
        }
        out_centroids = *initial_centroids;
    } else if (cfg.init_method == InitMethod::Forgy) {
        out_centroids = init_forgy(matrix.data.data(), matrix.n, matrix.d, cfg.k, cfg.seed);
    } else {
        throw std::invalid_argument(
            "KMeansPP initialization requires T16 init_kmeanspp or explicit initial_centroids");
    }
    out_res.t_init_ms = timer::elapsed_ms(init_start, timer::now());
    out_res.labels.assign(static_cast<std::size_t>(matrix.n),
                          std::numeric_limits<std::uint64_t>::max());
}

inline void finalize_centroids_from_buffers(std::uint64_t k,
                                            std::uint64_t d,
                                            const std::vector<double>& sums,
                                            const std::vector<std::uint64_t>& counts,
                                            const std::vector<double>& c_old,
                                            std::vector<double>& c_new) {
    for (std::uint64_t cluster = 0ULL; cluster < k; ++cluster) {
        const std::size_t base = static_cast<std::size_t>(cluster * d);
        const std::uint64_t cnt = counts[static_cast<std::size_t>(cluster)];
        if (cnt > 0ULL) {
            const double denom = static_cast<double>(cnt);
            for (std::uint64_t j = 0ULL; j < d; ++j) {
                c_new[base + static_cast<std::size_t>(j)] =
                    sums[base + static_cast<std::size_t>(j)] / denom;
            }
        } else {
            for (std::uint64_t j = 0ULL; j < d; ++j) {
                c_new[base + static_cast<std::size_t>(j)] =
                    c_old[base + static_cast<std::size_t>(j)];
            }
        }
    }
}

inline bool should_stop_lloyd(const KMeansConfig& cfg,
                              std::uint32_t iter,
                              double prev_sse,
                              double curr_sse,
                              std::uint64_t changed_points) noexcept {
    if (cfg.mode == KMeansRunMode::FixedIter) {
        return false;
    }
    if (changed_points == 0ULL) {
        return true;
    }
    if (iter >= 2U) {
        const double rel_diff =
            std::abs(prev_sse - curr_sse) / std::max(1.0, prev_sse);
        if (rel_diff <= cfg.tol) {
            return true;
        }
    }
    return false;
}

inline void finalize_kmeans_metrics(KMeansResult& res, double compute_ms) noexcept {
    res.t_compute_ms = compute_ms;
    res.t_total_ms = res.t_io_ms + res.t_init_ms + res.t_compute_ms;
    res.ms_per_iter = (res.iters_done > 0U)
                          ? (res.t_compute_ms / static_cast<double>(res.iters_done))
                          : 0.0;
    res.peak_rss_bytes = memory::get_peak_rss_bytes();
}

} // namespace ttss_kmeans::detail

#endif // TTSS_KMEANS_COMMON_HPP
