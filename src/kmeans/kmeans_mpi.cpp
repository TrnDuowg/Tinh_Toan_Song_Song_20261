// Distributed-memory MPI Lloyd K-means runner.
// @spec docs/interface_contract.md (§1, §3.1, §3.2, §4.2)

#include <mpi.h>

#include "common/memory.hpp"
#include "common/timer.hpp"
#include "kmeans/kmeans_common.hpp"
#include "kmeans/kmeans_variants.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ttss_kmeans {

namespace {

enum class SyncStatus : int {
    Ok = 0,
    InvalidArgument = 1,
    RuntimeError = 2
};

class MpiDatatypeGuard {
public:
    explicit MpiDatatypeGuard(int count, MPI_Datatype oldtype) {
        if (MPI_Type_contiguous(count, oldtype, &type_) != MPI_SUCCESS) {
            throw std::runtime_error("MPI_Type_contiguous failed");
        }
        if (MPI_Type_commit(&type_) != MPI_SUCCESS) {
            MPI_Type_free(&type_);
            throw std::runtime_error("MPI_Type_commit failed");
        }
        committed_ = true;
    }

    ~MpiDatatypeGuard() {
        if (committed_) {
            MPI_Type_free(&type_);
        }
    }

    MpiDatatypeGuard(const MpiDatatypeGuard&) = delete;
    MpiDatatypeGuard& operator=(const MpiDatatypeGuard&) = delete;

    MPI_Datatype get() const noexcept { return type_; }

private:
    MPI_Datatype type_ = MPI_DATATYPE_NULL;
    bool committed_ = false;
};

[[noreturn]] void throw_synced_status(SyncStatus status, const std::string& msg) {
    if (status == SyncStatus::InvalidArgument) {
        throw std::invalid_argument(msg);
    }
    throw std::runtime_error(msg);
}

void broadcast_status_and_throw_if_err(int rank, SyncStatus status, const std::string& err_msg) {
    int status_code = static_cast<int>(status);
    MPI_Bcast(&status_code, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (status_code == static_cast<int>(SyncStatus::Ok)) {
        return;
    }
    int len = 0;
    if (rank == 0) {
        const std::size_t capped = std::min<std::size_t>(
            err_msg.size(), static_cast<std::size_t>(std::numeric_limits<int>::max()));
        len = static_cast<int>(capped);
    }
    MPI_Bcast(&len, 1, MPI_INT, 0, MPI_COMM_WORLD);
    std::string synced_msg(static_cast<std::size_t>(len), '\0');
    if (len > 0) {
        if (rank == 0) {
            std::copy_n(err_msg.data(), static_cast<std::size_t>(len), synced_msg.data());
        }
        MPI_Bcast(synced_msg.data(), len, MPI_CHAR, 0, MPI_COMM_WORLD);
    }
    throw_synced_status(static_cast<SyncStatus>(status_code), synced_msg);
}

double point_sq_dist(const double* a, const double* b, std::uint64_t d) noexcept {
    double dist = 0.0;
    for (std::uint64_t j = 0ULL; j < d; ++j) {
        const double diff = a[static_cast<std::size_t>(j)] - b[static_cast<std::size_t>(j)];
        dist += diff * diff;
    }
    return dist;
}

std::uint64_t split_count(std::uint64_t n, std::uint64_t p, std::uint64_t r) noexcept {
    return (n / p) + (r < (n % p) ? 1ULL : 0ULL);
}

std::uint64_t split_displ(std::uint64_t n, std::uint64_t p, std::uint64_t r) noexcept {
    return (n / p) * r + std::min<std::uint64_t>(r, n % p);
}

} // namespace

KMeansResult run_kmeans_mpi(const bin_io::MatrixData* rank0_matrix,
                            const KMeansConfig& cfg,
                            const std::vector<double>* initial_centroids) {
    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    // Stage 1: Validate inputs on rank 0 and synchronize any validation failure across all ranks.
    SyncStatus entry_status = SyncStatus::Ok;
    std::string entry_err;
    if (rank == 0) {
        try {
            if (cfg.variant != KMeansVariant::Mpi) {
                throw std::invalid_argument("KMeans variant does not match MPI runner");
            }
            if (rank0_matrix == nullptr) {
                throw std::invalid_argument("run_kmeans_mpi requires non-null rank0_matrix on rank 0");
            }
            if (rank0_matrix->n == 0ULL || rank0_matrix->d == 0ULL) {
                throw std::invalid_argument("Matrix must have n >= 1 and d >= 1");
            }
            if (rank0_matrix->n > std::numeric_limits<std::uint64_t>::max() / rank0_matrix->d) {
                throw std::invalid_argument("Matrix dimensions overflow uint64_t");
            }
            if (rank0_matrix->data.size() !=
                static_cast<std::size_t>(rank0_matrix->n * rank0_matrix->d)) {
                throw std::invalid_argument("Matrix data size does not match n * d");
            }
            validate_kmeans_config(cfg, rank0_matrix->n, rank0_matrix->d);

            constexpr std::uint64_t kIntMax =
                static_cast<std::uint64_t>(std::numeric_limits<int>::max());
            if (rank0_matrix->n > kIntMax || rank0_matrix->d > kIntMax) {
                throw std::invalid_argument("MPI KMeans requires n and d <= INT_MAX");
            }
            if (cfg.k > (kIntMax - 1ULL) || cfg.k > kIntMax / rank0_matrix->d) {
                throw std::invalid_argument("MPI KMeans buffer sizes (k*d, k+1) exceed INT_MAX");
            }
            if (initial_centroids != nullptr) {
                if (initial_centroids->size() !=
                    static_cast<std::size_t>(cfg.k * rank0_matrix->d)) {
                    throw std::invalid_argument(
                        "Explicit initial_centroids size does not match K * D");
                }
                for (double v : *initial_centroids) {
                    if (!std::isfinite(v)) {
                        throw std::invalid_argument("Non-finite value in initial_centroids");
                    }
                }
            }
        } catch (const std::invalid_argument& e) {
            entry_status = SyncStatus::InvalidArgument;
            entry_err = e.what();
        } catch (const std::exception& e) {
            entry_status = SyncStatus::RuntimeError;
            entry_err = e.what();
        }
    }
    broadcast_status_and_throw_if_err(rank, entry_status, entry_err);

    // Sync matrix dimensions and run config from rank 0 before t_init_ms.
    std::uint64_t meta[6] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    double synced_tol = cfg.tol;
    if (rank == 0) {
        meta[0] = rank0_matrix->n;
        meta[1] = rank0_matrix->d;
        meta[2] = cfg.k;
        meta[3] = static_cast<std::uint64_t>(cfg.mode);
        meta[4] = static_cast<std::uint64_t>(cfg.max_iter);
        meta[5] = cfg.record_sse_history ? 1ULL : 0ULL;
    }
    MPI_Bcast(meta, 6, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(&synced_tol, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    const std::uint64_t n = meta[0];
    const std::uint64_t d = meta[1];
    const std::uint64_t k = meta[2];

    KMeansConfig synced_cfg = cfg;
    synced_cfg.mode = static_cast<KMeansRunMode>(meta[3]);
    synced_cfg.max_iter = static_cast<std::uint32_t>(meta[4]);
    synced_cfg.record_sse_history = (meta[5] != 0ULL);
    synced_cfg.tol = synced_tol;

    KMeansResult res;
    if (rank == 0) {
        res.n = n;
        res.d = d;
        res.k = k;
        res.t_io_ms = 0.0;
    }

    // Initialization phase (t_init_ms): rank 0 selects centroids, then Scatterv(X) + Bcast(C) + Barrier.
    MPI_Barrier(MPI_COMM_WORLD);
    const auto init_start = timer::now();

    std::vector<double> c_old;
    SyncStatus init_status = SyncStatus::Ok;
    std::string init_err;
    if (rank == 0) {
        try {
            if (initial_centroids != nullptr) {
                c_old = *initial_centroids;
            } else {
                c_old = init_centroids(*rank0_matrix, synced_cfg);
            }
        } catch (const std::invalid_argument& e) {
            init_status = SyncStatus::InvalidArgument;
            init_err = e.what();
        } catch (const std::exception& e) {
            init_status = SyncStatus::RuntimeError;
            init_err = e.what();
        }
    }
    broadcast_status_and_throw_if_err(rank, init_status, init_err);

    if (rank != 0) {
        c_old.resize(static_cast<std::size_t>(k * d));
    }

    const std::uint64_t p_u64 = static_cast<std::uint64_t>(comm_size);
    const std::uint64_t local_n = split_count(n, p_u64, static_cast<std::uint64_t>(rank));

    std::vector<int> point_counts;
    std::vector<int> point_displs;
    if (rank == 0) {
        point_counts.resize(static_cast<std::size_t>(comm_size));
        point_displs.resize(static_cast<std::size_t>(comm_size));
        for (int r = 0; r < comm_size; ++r) {
            point_counts[static_cast<std::size_t>(r)] =
                static_cast<int>(split_count(n, p_u64, static_cast<std::uint64_t>(r)));
            point_displs[static_cast<std::size_t>(r)] =
                static_cast<int>(split_displ(n, p_u64, static_cast<std::uint64_t>(r)));
        }
    }

    std::vector<double> local_x(static_cast<std::size_t>(local_n * d));
    {
        MpiDatatypeGuard row_type(static_cast<int>(d), MPI_DOUBLE);
        double dummy_d = 0.0;
        MPI_Scatterv((rank == 0) ? rank0_matrix->data.data() : nullptr,
                     point_counts.data(),
                     point_displs.data(),
                     row_type.get(),
                     local_x.empty() ? &dummy_d : local_x.data(),
                     static_cast<int>(local_n),
                     row_type.get(),
                     0,
                     MPI_COMM_WORLD);
    }

    MPI_Bcast(c_old.data(), static_cast<int>(k * d), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    const double init_ms = timer::elapsed_ms(init_start, timer::now());
    if (rank == 0) {
        res.t_init_ms = init_ms;
    }

    // Per-contract label sentinel ensures iter 1 counts all N points as changed.
    std::vector<std::uint64_t> local_labels(
        static_cast<std::size_t>(local_n), std::numeric_limits<std::uint64_t>::max());
    std::vector<double> c_new(static_cast<std::size_t>(k * d), 0.0);
    std::vector<double> local_sums(static_cast<std::size_t>(k * d), 0.0);
    std::vector<double> global_sums(static_cast<std::size_t>(k * d), 0.0);
    std::vector<std::uint64_t> local_counts_changed(static_cast<std::size_t>(k + 1ULL), 0ULL);
    std::vector<std::uint64_t> global_counts_changed(static_cast<std::size_t>(k + 1ULL), 0ULL);
    std::vector<std::uint64_t> global_counts(static_cast<std::size_t>(k), 0ULL);

    if (rank == 0 && synced_cfg.record_sse_history) {
        res.history.reserve(synced_cfg.max_iter);
    }

    double prev_sse = 0.0;
    const auto compute_start = timer::now();

    for (std::uint32_t iter = 1U; iter <= synced_cfg.max_iter; ++iter) {
        const auto iter_start = timer::now();

        // Phase 1: Local cluster assignment (t_assign_ms)
        const auto assign_start = timer::now();
        std::uint64_t local_changed = 0ULL;
        for (std::uint64_t i = 0ULL; i < local_n; ++i) {
            const double* xi = local_x.data() + static_cast<std::size_t>(i * d);
            double best_dist = std::numeric_limits<double>::infinity();
            std::uint64_t best_k = 0ULL;
            for (std::uint64_t c = 0ULL; c < k; ++c) {
                const double dist = point_sq_dist(
                    xi, c_old.data() + static_cast<std::size_t>(c * d), d);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_k = c;
                }
            }
            if (best_k != local_labels[static_cast<std::size_t>(i)]) {
                local_labels[static_cast<std::size_t>(i)] = best_k;
                ++local_changed;
            }
        }
        const double assign_ms = timer::elapsed_ms(assign_start, timer::now());

        // Phase 2a: Local accumulation (t_update_ms)
        const auto update_start1 = timer::now();
        std::fill(local_sums.begin(), local_sums.end(), 0.0);
        std::fill(local_counts_changed.begin(), local_counts_changed.end(), 0ULL);
        for (std::uint64_t i = 0ULL; i < local_n; ++i) {
            const std::uint64_t cid = local_labels[static_cast<std::size_t>(i)];
            ++local_counts_changed[static_cast<std::size_t>(cid)];
            const double* xi = local_x.data() + static_cast<std::size_t>(i * d);
            double* dst = local_sums.data() + static_cast<std::size_t>(cid * d);
            for (std::uint64_t j = 0ULL; j < d; ++j) {
                dst[static_cast<std::size_t>(j)] += xi[static_cast<std::size_t>(j)];
            }
        }
        local_counts_changed[static_cast<std::size_t>(k)] = local_changed;
        double update_ms = timer::elapsed_ms(update_start1, timer::now());

        // Phase 2b: Collective reduction of sums, counts, and changed_points (t_comm_ms)
        const auto comm_start1 = timer::now();
        MPI_Allreduce(local_sums.data(),
                      global_sums.data(),
                      static_cast<int>(k * d),
                      MPI_DOUBLE,
                      MPI_SUM,
                      MPI_COMM_WORLD);
        MPI_Allreduce(local_counts_changed.data(),
                      global_counts_changed.data(),
                      static_cast<int>(k + 1ULL),
                      MPI_UINT64_T,
                      MPI_SUM,
                      MPI_COMM_WORLD);
        double comm_ms = timer::elapsed_ms(comm_start1, timer::now());

        // Phase 2c: Finalize centroids and evaluate local SSE on c_new (t_update_ms)
        const auto update_start2 = timer::now();
        std::copy_n(global_counts_changed.begin(),
                    static_cast<std::size_t>(k),
                    global_counts.begin());
        const std::uint64_t global_changed = global_counts_changed[static_cast<std::size_t>(k)];
        detail::finalize_centroids_from_buffers(
            k, d, global_sums, global_counts, c_old, c_new);

        double local_sse = 0.0;
        for (std::uint64_t i = 0ULL; i < local_n; ++i) {
            const std::uint64_t cid = local_labels[static_cast<std::size_t>(i)];
            local_sse += point_sq_dist(
                local_x.data() + static_cast<std::size_t>(i * d),
                c_new.data() + static_cast<std::size_t>(cid * d),
                d);
        }
        c_old.swap(c_new);
        update_ms += timer::elapsed_ms(update_start2, timer::now());

        // Phase 2d: Collective SSE reduction and rank-0 stopping synchronization (t_comm_ms)
        const auto comm_start2 = timer::now();
        double global_sse = 0.0;
        MPI_Allreduce(&local_sse, &global_sse, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        int stop_flag = 0;
        if (rank == 0 &&
            detail::should_stop_lloyd(synced_cfg, iter, prev_sse, global_sse, global_changed)) {
            stop_flag = 1;
        }
        MPI_Bcast(&stop_flag, 1, MPI_INT, 0, MPI_COMM_WORLD);
        comm_ms += timer::elapsed_ms(comm_start2, timer::now());

        const double iter_ms = timer::elapsed_ms(iter_start, timer::now());
        if (rank == 0) {
            res.t_assign_ms += assign_ms;
            res.t_update_ms += update_ms;
            res.t_comm_ms += comm_ms;
            if (synced_cfg.record_sse_history) {
                res.history.push_back(
                    KMeansIterStat{iter, global_sse, global_changed, iter_ms});
            }
            res.iters_done = iter;
            res.final_sse = global_sse;
            if (stop_flag != 0) {
                res.converged = true;
            }
        }

        if (stop_flag != 0) {
            break;
        }
        prev_sse = global_sse;
    }

    const double raw_compute_ms = timer::elapsed_ms(compute_start, timer::now());

    // Gather full N-element labels to rank 0 outside compute timing, before RSS measurement.
    if (rank == 0) {
        res.labels.resize(static_cast<std::size_t>(n));
    }
    std::uint64_t dummy_u64 = 0ULL;
    MPI_Gatherv(local_labels.empty() ? &dummy_u64 : local_labels.data(),
                static_cast<int>(local_n),
                MPI_UINT64_T,
                (rank == 0) ? res.labels.data() : nullptr,
                point_counts.data(),
                point_displs.data(),
                MPI_UINT64_T,
                0,
                MPI_COMM_WORLD);

    // Measure Peak RSS per process before freeing large allocations, then sum on rank 0.
    const std::uint64_t local_rss = memory::get_peak_rss_bytes();
    std::uint64_t total_rss = 0ULL;
    MPI_Reduce(&local_rss, &total_rss, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        const double compute_ms =
            std::max(raw_compute_ms, res.t_assign_ms + res.t_update_ms + res.t_comm_ms);
        res.t_compute_ms = compute_ms;
        res.t_total_ms = res.t_io_ms + res.t_init_ms + res.t_compute_ms;
        res.ms_per_iter = (res.iters_done > 0U)
                              ? (res.t_compute_ms / static_cast<double>(res.iters_done))
                              : 0.0;
        res.peak_rss_bytes = total_rss;
        res.centroids = std::move(c_old);
    }

    return res;
}

} // namespace ttss_kmeans
