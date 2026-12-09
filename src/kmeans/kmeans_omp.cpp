#include "common/timer.hpp"
#include "kmeans/kmeans_common.hpp"
#include "kmeans/kmeans_variants.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>

namespace ttss_kmeans {

namespace {

template <typename T>
struct Aligned64Allocator {
    using value_type = T;

    Aligned64Allocator() noexcept = default;
    template <typename U>
    Aligned64Allocator(const Aligned64Allocator<U>&) noexcept {}

    T* allocate(std::size_t n) {
        if (n == 0U) {
            return nullptr;
        }
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{64}));
    }

    void deallocate(T* p, std::size_t n) noexcept {
        if (p != nullptr) {
            ::operator delete(p, n * sizeof(T), std::align_val_t{64});
        }
    }

    template <typename U>
    bool operator==(const Aligned64Allocator<U>&) const noexcept {
        return true;
    }

    template <typename U>
    bool operator!=(const Aligned64Allocator<U>&) const noexcept {
        return false;
    }
};

void configure_omp_runtime(const KMeansConfig& cfg) {
    omp_set_dynamic(0);
    omp_set_num_threads(cfg.threads);
    omp_sched_t kind = omp_sched_static;
    switch (cfg.schedule) {
        case OmpScheduleKind::Static: kind = omp_sched_static; break;
        case OmpScheduleKind::Dynamic: kind = omp_sched_dynamic; break;
        case OmpScheduleKind::Guided: kind = omp_sched_guided; break;
    }
    omp_set_schedule(kind, cfg.chunk);
}

struct ThreadLocalScratch {
    int max_threads = 1;
    std::size_t kd = 0U;
    std::size_t k_sz = 0U;
    std::size_t sum_stride = 0U;
    std::size_t count_stride = 0U;
    std::vector<double, Aligned64Allocator<double>> sums_buf;
    std::vector<std::uint64_t, Aligned64Allocator<std::uint64_t>> counts_buf;

    double* sums_ptr() noexcept { return sums_buf.data(); }
    std::uint64_t* counts_ptr() noexcept { return counts_buf.data(); }
};

ThreadLocalScratch make_thread_local_scratch(const KMeansConfig& cfg,
                                             std::uint64_t k,
                                             std::uint64_t d) {
    ThreadLocalScratch s;
    const int thread_limit = std::max(1, omp_get_thread_limit());
    s.max_threads = std::max(1, std::min(cfg.threads, thread_limit));
    s.kd = static_cast<std::size_t>(k * d);
    s.k_sz = static_cast<std::size_t>(k);
    const std::size_t sum_blocks = (s.kd + 7U) / 8U;
    const std::size_t count_blocks = (s.k_sz + 7U) / 8U;
    s.sum_stride = sum_blocks * 8U;
    s.count_stride = count_blocks * 8U;
    s.sums_buf.assign(static_cast<std::size_t>(s.max_threads) * s.sum_stride, 0.0);
    s.counts_buf.assign(static_cast<std::size_t>(s.max_threads) * s.count_stride, 0ULL);
    return s;
}

inline void merge_single_cluster(std::uint64_t cluster,
                                 std::uint64_t d,
                                 int team_threads,
                                 const double* local_sums_ptr,
                                 const std::uint64_t* local_counts_ptr,
                                 std::size_t sum_stride,
                                 std::size_t count_stride,
                                 const double* c_old_ptr,
                                 double* c_new_ptr) noexcept {
    const std::size_t base = static_cast<std::size_t>(cluster * d);
    std::uint64_t total_cnt = 0ULL;
    for (int t = 0; t < team_threads; ++t) {
        const std::uint64_t* t_counts =
            local_counts_ptr + static_cast<std::size_t>(t) * count_stride;
        total_cnt += t_counts[static_cast<std::size_t>(cluster)];
    }
    if (total_cnt > 0ULL) {
        const double denom = static_cast<double>(total_cnt);
        for (std::uint64_t j = 0ULL; j < d; ++j) {
            double total_sum = 0.0;
            for (int t = 0; t < team_threads; ++t) {
                const double* t_sums =
                    local_sums_ptr + static_cast<std::size_t>(t) * sum_stride;
                total_sum += t_sums[base + static_cast<std::size_t>(j)];
            }
            c_new_ptr[base + static_cast<std::size_t>(j)] = total_sum / denom;
        }
    } else {
        for (std::uint64_t j = 0ULL; j < d; ++j) {
            c_new_ptr[base + static_cast<std::size_t>(j)] =
                c_old_ptr[base + static_cast<std::size_t>(j)];
        }
    }
}

KMeansResult run_kmeans_omp_thread_local(const bin_io::MatrixData& matrix,
                                         const KMeansConfig& cfg,
                                         const std::vector<double>* initial_centroids) {
    KMeansResult res;
    std::vector<double> c_old;
    detail::prepare_kmeans_run(
        matrix, cfg, KMeansVariant::OmpThreadLocal, initial_centroids, res, c_old);

    configure_omp_runtime(cfg);

    const std::uint64_t n = res.n;
    const std::uint64_t d = res.d;
    const std::uint64_t k = res.k;
    const double* x = matrix.data.data();
    std::uint64_t* labels_ptr = res.labels.data();

    ThreadLocalScratch scratch = make_thread_local_scratch(cfg, k, d);
    const int max_threads = scratch.max_threads;
    const std::size_t kd = scratch.kd;
    const std::size_t sum_stride = scratch.sum_stride;
    const std::size_t count_stride = scratch.count_stride;
    double* local_sums_ptr = scratch.sums_ptr();
    std::uint64_t* local_counts_ptr = scratch.counts_ptr();

    std::vector<double> c_new(kd, 0.0);

    if (cfg.record_sse_history) {
        res.history.reserve(cfg.max_iter);
    }

    double prev_sse = 0.0;
    const auto compute_start = timer::now();

    for (std::uint32_t iter = 1U; iter <= cfg.max_iter; ++iter) {
        const auto iter_start = timer::now();
        const double* c_old_ptr = c_old.data();
        double* c_new_ptr = c_new.data();

        // Phase 1: Parallel cluster assignment (CR on X, c_old; EW on labels[i])
        const auto assign_start = timer::now();
        std::uint64_t changed_points = 0ULL;

#pragma omp parallel for default(none) num_threads(cfg.threads) \
    shared(x, c_old_ptr, labels_ptr, n, d, k) \
    reduction(+ : changed_points) schedule(runtime)
        for (std::uint64_t i = 0ULL; i < n; ++i) {
            const double* xi = x + static_cast<std::size_t>(i * d);
            double best_dist = std::numeric_limits<double>::infinity();
            std::uint64_t best_k = 0ULL;

            for (std::uint64_t c = 0ULL; c < k; ++c) {
                const double* cc = c_old_ptr + static_cast<std::size_t>(c * d);
                double dist = 0.0;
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

            if (best_k != labels_ptr[static_cast<std::size_t>(i)]) {
                labels_ptr[static_cast<std::size_t>(i)] = best_k;
                ++changed_points;
            }
        }
        res.t_assign_ms += timer::elapsed_ms(assign_start, timer::now());

        // Phase 2: Thread-local accumulation, parallel cluster merge, and SSE on c_new
        const auto update_start = timer::now();
        double curr_sse = 0.0;

#pragma omp parallel default(none) num_threads(cfg.threads) \
    shared(x, labels_ptr, local_sums_ptr, local_counts_ptr, c_old_ptr, c_new_ptr, \
           curr_sse, n, d, k, kd, sum_stride, count_stride, max_threads)
        {
            const int tid = omp_get_thread_num();
            const int team_size = std::min(omp_get_num_threads(), max_threads);
            double* my_sums = local_sums_ptr + static_cast<std::size_t>(tid) * sum_stride;
            std::uint64_t* my_counts =
                local_counts_ptr + static_cast<std::size_t>(tid) * count_stride;
            std::fill_n(my_sums, kd, 0.0);
            std::fill_n(my_counts, static_cast<std::size_t>(k), 0ULL);

#pragma omp for schedule(runtime)
            for (std::uint64_t i = 0ULL; i < n; ++i) {
                const std::uint64_t cid = labels_ptr[static_cast<std::size_t>(i)];
                ++my_counts[static_cast<std::size_t>(cid)];
                const double* xi = x + static_cast<std::size_t>(i * d);
                double* dst = my_sums + static_cast<std::size_t>(cid * d);
                for (std::uint64_t j = 0ULL; j < d; ++j) {
                    dst[static_cast<std::size_t>(j)] += xi[static_cast<std::size_t>(j)];
                }
            }

#pragma omp for schedule(static)
            for (std::uint64_t cluster = 0ULL; cluster < k; ++cluster) {
                merge_single_cluster(cluster, d, team_size, local_sums_ptr, local_counts_ptr,
                                     sum_stride, count_stride, c_old_ptr, c_new_ptr);
            }

#pragma omp for schedule(runtime) reduction(+ : curr_sse)
            for (std::uint64_t i = 0ULL; i < n; ++i) {
                const std::uint64_t cid = labels_ptr[static_cast<std::size_t>(i)];
                const double* xi = x + static_cast<std::size_t>(i * d);
                const double* cc = c_new_ptr + static_cast<std::size_t>(cid * d);
                double dist = 0.0;
                for (std::uint64_t j = 0ULL; j < d; ++j) {
                    const double diff = xi[static_cast<std::size_t>(j)] -
                                        cc[static_cast<std::size_t>(j)];
                    dist += diff * diff;
                }
                curr_sse += dist;
            }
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

KMeansResult run_kmeans_omp_fused_padded_simd(const bin_io::MatrixData& matrix,
                                              const KMeansConfig& cfg,
                                              const std::vector<double>* initial_centroids) {
    KMeansResult res;
    std::vector<double> c_old;
    detail::prepare_kmeans_run(
        matrix, cfg, KMeansVariant::OmpFusedPaddedSimd, initial_centroids, res, c_old);

    configure_omp_runtime(cfg);

    const std::uint64_t n = res.n;
    const std::uint64_t d = res.d;
    const std::uint64_t k = res.k;
    const double* x = matrix.data.data();
    std::uint64_t* labels_ptr = res.labels.data();

    ThreadLocalScratch scratch = make_thread_local_scratch(cfg, k, d);
    const int max_threads = scratch.max_threads;
    const std::size_t kd = scratch.kd;
    const std::size_t sum_stride = scratch.sum_stride;
    const std::size_t count_stride = scratch.count_stride;
    double* local_sums_ptr = scratch.sums_ptr();
    std::uint64_t* local_counts_ptr = scratch.counts_ptr();

    std::vector<double> c_new(kd, 0.0);

    if (cfg.record_sse_history) {
        res.history.reserve(cfg.max_iter);
    }

    double prev_sse = 0.0;
    const auto compute_start = timer::now();

    for (std::uint32_t iter = 1U; iter <= cfg.max_iter; ++iter) {
        const auto iter_start = timer::now();
        const double* c_old_ptr = c_old.data();
        double* c_new_ptr = c_new.data();

        // Phase 1: Single-pass fused assignment + 64B-aligned thread-local accumulation with SIMD
        const auto assign_start = timer::now();
        std::uint64_t changed_points = 0ULL;
        int phase1_threads = 1;

#pragma omp parallel default(none) num_threads(cfg.threads) \
    shared(x, c_old_ptr, labels_ptr, local_sums_ptr, local_counts_ptr, \
           phase1_threads, n, d, k, kd, sum_stride, count_stride, max_threads) \
    reduction(+ : changed_points)
        {
            const int tid = omp_get_thread_num();
            if (tid == 0) {
                phase1_threads = std::min(omp_get_num_threads(), max_threads);
            }
            double* my_sums = local_sums_ptr + static_cast<std::size_t>(tid) * sum_stride;
            std::uint64_t* my_counts =
                local_counts_ptr + static_cast<std::size_t>(tid) * count_stride;
            std::fill_n(my_sums, kd, 0.0);
            std::fill_n(my_counts, static_cast<std::size_t>(k), 0ULL);

#pragma omp for schedule(runtime)
            for (std::uint64_t i = 0ULL; i < n; ++i) {
                const double* xi = x + static_cast<std::size_t>(i * d);
                double best_dist = std::numeric_limits<double>::infinity();
                std::uint64_t best_k = 0ULL;

                for (std::uint64_t c = 0ULL; c < k; ++c) {
                    const double* cc = c_old_ptr + static_cast<std::size_t>(c * d);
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

                if (best_k != labels_ptr[static_cast<std::size_t>(i)]) {
                    labels_ptr[static_cast<std::size_t>(i)] = best_k;
                    ++changed_points;
                }

                ++my_counts[static_cast<std::size_t>(best_k)];
                double* dst = my_sums + static_cast<std::size_t>(best_k * d);
#if defined(_OPENMP) || defined(_OPENMP_SIMD)
#pragma omp simd
#endif
                for (std::uint64_t j = 0ULL; j < d; ++j) {
                    dst[static_cast<std::size_t>(j)] += xi[static_cast<std::size_t>(j)];
                }
            }
        }
        res.t_assign_ms += timer::elapsed_ms(assign_start, timer::now());

        // Phase 2: Merge thread-local buffers into c_new (preserving empty clusters) + SIMD SSE
        const auto update_start = timer::now();
        double curr_sse = 0.0;

#pragma omp parallel default(none) num_threads(cfg.threads) \
    shared(x, labels_ptr, local_sums_ptr, local_counts_ptr, c_old_ptr, c_new_ptr, \
           curr_sse, n, d, k, sum_stride, count_stride, phase1_threads)
        {
#pragma omp for schedule(static)
            for (std::uint64_t cluster = 0ULL; cluster < k; ++cluster) {
                merge_single_cluster(cluster, d, phase1_threads, local_sums_ptr, local_counts_ptr,
                                     sum_stride, count_stride, c_old_ptr, c_new_ptr);
            }

#pragma omp for schedule(runtime) reduction(+ : curr_sse)
            for (std::uint64_t i = 0ULL; i < n; ++i) {
                const std::uint64_t cid = labels_ptr[static_cast<std::size_t>(i)];
                const double* xi = x + static_cast<std::size_t>(i * d);
                const double* cc = c_new_ptr + static_cast<std::size_t>(cid * d);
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

// Contention baselines for E06/E07 (docs/pcam_design.md §2.2): every thread adds straight into ONE
// shared sums[K*D] / counts[K]. UseAtomic = false is omp_critical, true is omp_atomic.
//
// Design notes:
// - omp_critical locks the whole per-point update (count + D sums) under one global named
//   critical. That serialises the Update phase on purpose: it is the worst-case baseline PCAM
//   §2.2 asks us to measure, not an oversight.
// - sums/counts are plain std::vector with no alignas(64) padding, so threads keep fighting
//   over the same cache lines; that contention is exactly what E06/E07 measure against
//   thread_local / fused_padded_simd.
// - Phase 1 (assignment) and the SSE pass are copied from run_kmeans_omp_thread_local instead
//   of being factored into shared helpers, to avoid touching Duong's tested runner while
//   T18/T22 are in flight; merge them into helpers after T22.
template <bool UseAtomic>
KMeansResult run_kmeans_omp_shared(const bin_io::MatrixData& matrix,
                                   const KMeansConfig& cfg,
                                   const std::vector<double>* initial_centroids) {
    KMeansResult res;
    std::vector<double> c_old;
    detail::prepare_kmeans_run(matrix,
                               cfg,
                               UseAtomic ? KMeansVariant::OmpAtomic : KMeansVariant::OmpCritical,
                               initial_centroids,
                               res,
                               c_old);

    configure_omp_runtime(cfg);

    std::uint64_t n = res.n;
    std::uint64_t d = res.d;
    std::uint64_t k = res.k;
    const double* x = matrix.data.data();
    std::uint64_t* labels_ptr = res.labels.data();

    const std::size_t kd = static_cast<std::size_t>(k * d);
    std::vector<double> c_new(kd, 0.0);
    std::vector<double> sums(kd, 0.0);
    std::vector<std::uint64_t> counts(static_cast<std::size_t>(k), 0ULL);
    double* sums_ptr = sums.data();
    std::uint64_t* counts_ptr = counts.data();

    if (cfg.record_sse_history) {
        res.history.reserve(cfg.max_iter);
    }

    double prev_sse = 0.0;
    const auto compute_start = timer::now();

    for (std::uint32_t iter = 1U; iter <= cfg.max_iter; ++iter) {
        const auto iter_start = timer::now();
        const double* c_old_ptr = c_old.data();

        // Phase 1: Parallel cluster assignment (copied from thread_local, see design notes)
        const auto assign_start = timer::now();
        std::uint64_t changed_points = 0ULL;

#pragma omp parallel for default(none) num_threads(cfg.threads) \
    shared(x, c_old_ptr, labels_ptr, n, d, k) \
    reduction(+ : changed_points) schedule(runtime)
        for (std::uint64_t i = 0ULL; i < n; ++i) {
            const double* xi = x + static_cast<std::size_t>(i * d);
            double best_dist = std::numeric_limits<double>::infinity();
            std::uint64_t best_k = 0ULL;

            for (std::uint64_t c = 0ULL; c < k; ++c) {
                const double* cc = c_old_ptr + static_cast<std::size_t>(c * d);
                double dist = 0.0;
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

            if (best_k != labels_ptr[static_cast<std::size_t>(i)]) {
                labels_ptr[static_cast<std::size_t>(i)] = best_k;
                ++changed_points;
            }
        }
        res.t_assign_ms += timer::elapsed_ms(assign_start, timer::now());

        // Phase 2: Concurrent writes into the shared sums/counts, then c_new and SSE on c_new
        const auto update_start = timer::now();
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0ULL);

#pragma omp parallel for default(none) num_threads(cfg.threads) \
    shared(x, labels_ptr, sums_ptr, counts_ptr, n, d) schedule(runtime)
        for (std::uint64_t i = 0ULL; i < n; ++i) {
            const std::uint64_t cid = labels_ptr[static_cast<std::size_t>(i)];
            const double* xi = x + static_cast<std::size_t>(i * d);
            double* dst = sums_ptr + static_cast<std::size_t>(cid * d);
            if constexpr (UseAtomic) {
                // Element-level lock: each count/sum slot is updated atomically on its own.
#pragma omp atomic update
                counts_ptr[static_cast<std::size_t>(cid)] += 1ULL;
                for (std::uint64_t j = 0ULL; j < d; ++j) {
#pragma omp atomic update
                    dst[static_cast<std::size_t>(j)] += xi[static_cast<std::size_t>(j)];
                }
            } else {
                // One global lock around the whole per-point update (see design notes).
#pragma omp critical(ttss_kmeans_update)
                {
                    counts_ptr[static_cast<std::size_t>(cid)] += 1ULL;
                    for (std::uint64_t j = 0ULL; j < d; ++j) {
                        dst[static_cast<std::size_t>(j)] += xi[static_cast<std::size_t>(j)];
                    }
                }
            }
        }

        detail::finalize_centroids_from_buffers(k, d, sums, counts, c_old, c_new);

        const double* c_new_ptr = c_new.data();
        double curr_sse = 0.0;
#pragma omp parallel for default(none) num_threads(cfg.threads) \
    shared(x, labels_ptr, c_new_ptr, n, d) reduction(+ : curr_sse) schedule(runtime)
        for (std::uint64_t i = 0ULL; i < n; ++i) {
            const std::uint64_t cid = labels_ptr[static_cast<std::size_t>(i)];
            const double* xi = x + static_cast<std::size_t>(i * d);
            const double* cc = c_new_ptr + static_cast<std::size_t>(cid * d);
            double dist = 0.0;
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

} // namespace

KMeansResult run_kmeans_omp(const bin_io::MatrixData& matrix,
                            const KMeansConfig& cfg,
                            const std::vector<double>* initial_centroids) {
    switch (cfg.variant) {
        case KMeansVariant::OmpThreadLocal:
            return run_kmeans_omp_thread_local(matrix, cfg, initial_centroids);
        case KMeansVariant::OmpCritical:
            return run_kmeans_omp_shared<false>(matrix, cfg, initial_centroids);
        case KMeansVariant::OmpAtomic:
            return run_kmeans_omp_shared<true>(matrix, cfg, initial_centroids);
        case KMeansVariant::OmpFusedPaddedSimd:
            return run_kmeans_omp_fused_padded_simd(matrix, cfg, initial_centroids);
        case KMeansVariant::Seq:
        case KMeansVariant::SeqSimd:
        case KMeansVariant::Mpi:
            throw std::invalid_argument(
                "KMeans variant does not match OpenMP runner");
    }
    throw std::invalid_argument("Unknown KMeansVariant");
}

} // namespace ttss_kmeans

#else // !_OPENMP

namespace ttss_kmeans {

KMeansResult run_kmeans_omp(const bin_io::MatrixData&,
                            const KMeansConfig& cfg,
                            const std::vector<double>*) {
    if (cfg.variant == KMeansVariant::Seq ||
        cfg.variant == KMeansVariant::SeqSimd ||
        cfg.variant == KMeansVariant::Mpi) {
        throw std::invalid_argument("KMeans variant does not match OpenMP runner");
    }
    throw std::logic_error("OpenMP is not enabled in this build target");
}

} // namespace ttss_kmeans

#endif // _OPENMP
