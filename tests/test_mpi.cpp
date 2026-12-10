// Multi-process MPI integration & contract tests for Bài A2 K-means.
// @spec docs/interface_contract.md (§3.1, §3.2, §4.2)
// Linked against kmeans_seq.o compiled with isolated CXXFLAGS_SEQ (-fno-tree-vectorize).

#include <mpi.h>

#include "common/bin_io.hpp"
#include "common/memory.hpp"
#include "kmeans/kmeans_variants.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void record_failure(int& local_failures,
                    int rank,
                    const char* expr,
                    int line,
                    const std::string& detail = "") {
    ++local_failures;
    std::cerr << "[FAIL][rank " << rank << "] line " << line << ": " << expr;
    if (!detail.empty()) {
        std::cerr << " (" << detail << ")";
    }
    std::cerr << '\n';
}

#define MPI_CHECK(expr)                                                     \
    do {                                                                    \
        if (!(expr)) {                                                      \
            record_failure(local_failures, rank, #expr, __LINE__);          \
        }                                                                   \
    } while (false)

#define MPI_CHECK_MSG(expr, msg)                                            \
    do {                                                                    \
        if (!(expr)) {                                                      \
            record_failure(local_failures, rank, #expr, __LINE__, (msg));   \
        }                                                                   \
    } while (false)

template <typename ExceptionT, typename Fn>
void expect_mpi_throw_all(int& local_failures, int rank, Fn&& fn, const char* label) {
    try {
        fn();
        record_failure(local_failures, rank, label, __LINE__,
                       "expected exception, none thrown");
    } catch (const ExceptionT&) {
    } catch (const std::exception& e) {
        record_failure(local_failures, rank, label, __LINE__,
                       std::string("unexpected exception: ") + e.what());
    }
}

bool rel_close(double a, double b, double tol = 1e-12) {
    const double denom = std::max(1.0, std::abs(b));
    return std::abs(a - b) / denom <= tol;
}

bin_io::MatrixData make_matrix(std::uint64_t n,
                               std::uint64_t d,
                               std::vector<double> vals) {
    bin_io::MatrixData m;
    m.n = n;
    m.d = d;
    m.data = std::move(vals);
    return m;
}

ttss_kmeans::KMeansConfig make_mpi_cfg(std::uint64_t k,
                                       std::uint32_t max_iter,
                                       ttss_kmeans::InitMethod init = ttss_kmeans::InitMethod::Forgy,
                                       ttss_kmeans::KMeansRunMode mode = ttss_kmeans::KMeansRunMode::FixedIter,
                                       double tol = 1e-6,
                                       std::uint64_t seed = 42ULL,
                                       bool record_history = true) {
    ttss_kmeans::KMeansConfig cfg;
    cfg.variant = ttss_kmeans::KMeansVariant::Mpi;
    cfg.init_method = init;
    cfg.init_parallel = false;
    cfg.mode = mode;
    cfg.k = k;
    cfg.max_iter = max_iter;
    cfg.tol = tol;
    cfg.seed = seed;
    cfg.threads = 1;
    cfg.schedule = ttss_kmeans::OmpScheduleKind::Static;
    cfg.chunk = 0;
    cfg.record_sse_history = record_history;
    return cfg;
}

ttss_kmeans::KMeansConfig to_seq_cfg(const ttss_kmeans::KMeansConfig& src) {
    ttss_kmeans::KMeansConfig cfg = src;
    cfg.variant = ttss_kmeans::KMeansVariant::Seq;
    cfg.init_parallel = false;
    cfg.threads = 1;
    return cfg;
}

void check_rank0_invariants(int& local_failures,
                            int rank,
                            const ttss_kmeans::KMeansResult& res,
                            std::uint64_t expected_n,
                            std::uint64_t expected_d,
                            std::uint64_t expected_k,
                            const ttss_kmeans::KMeansConfig& cfg,
                            const std::string& tag) {
    if (rank != 0) {
        return;
    }
    MPI_CHECK_MSG(res.n == expected_n, tag + ": n mismatch");
    MPI_CHECK_MSG(res.d == expected_d, tag + ": d mismatch");
    MPI_CHECK_MSG(res.k == expected_k, tag + ": k mismatch");
    MPI_CHECK_MSG(res.iters_done >= 1U && res.iters_done <= cfg.max_iter,
                  tag + ": iters_done out of range");
    MPI_CHECK_MSG(res.labels.size() == static_cast<std::size_t>(expected_n),
                  tag + ": labels size mismatch");
    for (std::uint64_t lbl : res.labels) {
        if (lbl >= expected_k) {
            record_failure(local_failures, rank, "lbl < expected_k", __LINE__, tag);
            break;
        }
    }
    MPI_CHECK_MSG(res.centroids.size() == static_cast<std::size_t>(expected_k * expected_d),
                  tag + ": centroids size mismatch");
    for (double v : res.centroids) {
        if (!std::isfinite(v)) {
            record_failure(local_failures, rank, "std::isfinite(centroid)", __LINE__, tag);
            break;
        }
    }
    MPI_CHECK_MSG(std::isfinite(res.final_sse) && res.final_sse >= 0.0,
                  tag + ": invalid final_sse");
    MPI_CHECK_MSG(res.t_io_ms == 0.0, tag + ": runner t_io_ms must be 0");
    MPI_CHECK_MSG(std::isfinite(res.t_init_ms) && res.t_init_ms >= 0.0, tag + ": t_init_ms");
    MPI_CHECK_MSG(std::isfinite(res.t_assign_ms) && res.t_assign_ms >= 0.0, tag + ": t_assign_ms");
    MPI_CHECK_MSG(std::isfinite(res.t_update_ms) && res.t_update_ms >= 0.0, tag + ": t_update_ms");
    MPI_CHECK_MSG(std::isfinite(res.t_comm_ms) && res.t_comm_ms >= 0.0, tag + ": t_comm_ms");
    MPI_CHECK_MSG(res.t_compute_ms >= res.t_assign_ms + res.t_update_ms + res.t_comm_ms,
                  tag + ": t_compute_ms < sum of phases");
    MPI_CHECK_MSG(rel_close(res.t_total_ms, res.t_init_ms + res.t_compute_ms, 1e-12),
                  tag + ": t_total_ms mismatch");
    const double expected_mpi =
        (res.iters_done > 0U) ? (res.t_compute_ms / static_cast<double>(res.iters_done)) : 0.0;
    MPI_CHECK_MSG(rel_close(res.ms_per_iter, expected_mpi, 1e-12),
                  tag + ": ms_per_iter mismatch");
    MPI_CHECK_MSG(res.peak_rss_bytes > 0ULL, tag + ": peak_rss_bytes == 0");

    if (cfg.record_sse_history) {
        MPI_CHECK_MSG(res.history.size() == res.iters_done, tag + ": history size mismatch");
        for (std::size_t idx = 0U; idx < res.history.size(); ++idx) {
            const auto& st = res.history[idx];
            MPI_CHECK_MSG(st.iter == idx + 1U, tag + ": history iter index");
            MPI_CHECK_MSG(std::isfinite(st.sse) && st.sse >= 0.0, tag + ": history sse");
            MPI_CHECK_MSG(std::isfinite(st.iter_ms) && st.iter_ms >= 0.0, tag + ": history iter_ms");
        }
        if (!res.history.empty()) {
            MPI_CHECK_MSG(res.history.front().changed_points == expected_n,
                          tag + ": iter 1 must count all N points changed");
            MPI_CHECK_MSG(res.history.back().sse == res.final_sse,
                          tag + ": final_sse != history.back().sse");
        }
    } else {
        MPI_CHECK_MSG(res.history.empty(), tag + ": history must be empty");
    }
}

bin_io::MatrixData make_separated_clusters(std::uint64_t n,
                                           std::uint64_t d,
                                           std::uint64_t k) {
    std::vector<double> vals(static_cast<std::size_t>(n * d), 0.0);
    for (std::uint64_t i = 0ULL; i < n; ++i) {
        const std::uint64_t cid = i % k;
        const double offset = static_cast<double>(i / k % 7ULL) * 1e-3 - 3e-3;
        for (std::uint64_t j = 0ULL; j < d; ++j) {
            vals[static_cast<std::size_t>(i * d + j)] =
                static_cast<double>(cid) * 100.0 + static_cast<double>(j) * 0.5 + offset;
        }
    }
    return make_matrix(n, d, std::move(vals));
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    int local_failures = 0;

    // 1. Equivalence vs run_kmeans_seq on well-separated clusters (N % p != 0)
    {
        const std::uint64_t n = 123ULL;
        const std::uint64_t d = 5ULL;
        const std::uint64_t k = 4ULL;
        bin_io::MatrixData mat;
        std::vector<double> init;
        ttss_kmeans::KMeansConfig cfg = make_mpi_cfg(k, 10U);
        ttss_kmeans::KMeansResult seq_res;

        if (rank == 0) {
            mat = make_separated_clusters(n, d, k);
            init = ttss_kmeans::init_forgy(mat.data.data(), n, d, k, 42ULL);
            seq_res = ttss_kmeans::run_kmeans_seq(mat, to_seq_cfg(cfg), &init);
        }

        const ttss_kmeans::KMeansResult mpi_res = ttss_kmeans::run_kmeans_mpi(
            (rank == 0) ? &mat : nullptr, cfg, (rank == 0) ? &init : nullptr);

        check_rank0_invariants(local_failures, rank, mpi_res, n, d, k, cfg, "separated");
        if (rank == 0) {
            MPI_CHECK(rel_close(mpi_res.final_sse, seq_res.final_sse, 1e-12));
            MPI_CHECK(mpi_res.labels == seq_res.labels);
            for (std::size_t i = 0U; i < seq_res.centroids.size(); ++i) {
                MPI_CHECK(rel_close(mpi_res.centroids[i], seq_res.centroids[i], 1e-12));
            }
        }
    }

    // 2. Real sample fixture equivalence (motor_sample.bin, N=2000, D=12, K=16, FixedIter)
    {
        const std::filesystem::path sample_path("data/sample/motor_sample.bin");
        bool has_sample = false;
        if (rank == 0) {
            has_sample = std::filesystem::is_regular_file(sample_path);
        }
        int has_sample_flag = has_sample ? 1 : 0;
        MPI_Bcast(&has_sample_flag, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (has_sample_flag == 1) {
            bin_io::MatrixData mat;
            std::vector<double> init;
            ttss_kmeans::KMeansConfig cfg = make_mpi_cfg(16ULL, 10U);
            ttss_kmeans::KMeansResult seq_res;
            if (rank == 0) {
                mat = bin_io::load_matrix(sample_path.string());
                init = ttss_kmeans::init_forgy(mat.data.data(), mat.n, mat.d, cfg.k, 123ULL);
                seq_res = ttss_kmeans::run_kmeans_seq(mat, to_seq_cfg(cfg), &init);
            }

            const ttss_kmeans::KMeansResult mpi_res = ttss_kmeans::run_kmeans_mpi(
                (rank == 0) ? &mat : nullptr, cfg, (rank == 0) ? &init : nullptr);

            check_rank0_invariants(
                local_failures, rank, mpi_res, mat.n, mat.d, cfg.k, cfg, "motor_sample");
            if (rank == 0) {
                MPI_CHECK(mpi_res.iters_done == seq_res.iters_done);
                MPI_CHECK(rel_close(mpi_res.final_sse, seq_res.final_sse, 1e-6));
                for (std::size_t it = 0U; it < seq_res.history.size(); ++it) {
                    MPI_CHECK(rel_close(mpi_res.history[it].sse, seq_res.history[it].sse, 1e-6));
                }
                if (comm_size == 1) {
                    MPI_CHECK(mpi_res.labels == seq_res.labels);
                }
            }
        }
    }

    // 3. End-to-end determinism for Forgy & KMeans++ initialization (same seed -> identical outputs)
    {
        const std::uint64_t n = 97ULL;
        const std::uint64_t d = 4ULL;
        const std::uint64_t k = 5ULL;
        bin_io::MatrixData mat;
        if (rank == 0) {
            mat = make_separated_clusters(n, d, k);
        }

        for (ttss_kmeans::InitMethod method :
             {ttss_kmeans::InitMethod::Forgy, ttss_kmeans::InitMethod::KMeansPP}) {
            const ttss_kmeans::KMeansConfig cfg =
                make_mpi_cfg(k, 8U, method, ttss_kmeans::KMeansRunMode::FixedIter, 1e-6, 77ULL);
            const auto r1 = ttss_kmeans::run_kmeans_mpi((rank == 0) ? &mat : nullptr, cfg);
            const auto r2 = ttss_kmeans::run_kmeans_mpi((rank == 0) ? &mat : nullptr, cfg);
            check_rank0_invariants(local_failures, rank, r1, n, d, k, cfg, "det1");
            if (rank == 0) {
                MPI_CHECK(r1.iters_done == r2.iters_done);
                MPI_CHECK(r1.converged == r2.converged);
                MPI_CHECK(r1.final_sse == r2.final_sse);
                MPI_CHECK(r1.labels == r2.labels);
                MPI_CHECK(r1.centroids == r2.centroids);
            }
        }
    }

    // 4. Tol convergence mode & record_sse_history == false
    {
        const std::uint64_t n = 60ULL;
        const std::uint64_t d = 3ULL;
        const std::uint64_t k = 3ULL;
        bin_io::MatrixData mat;
        std::vector<double> init;
        if (rank == 0) {
            mat = make_separated_clusters(n, d, k);
            // Offset centroids slightly so iter 1 moves centers and iter 2 converges.
            init = {10.0, 0.0, 0.0, 110.0, 0.0, 0.0, 210.0, 0.0, 0.0};
        }

        const auto cfg_hist = make_mpi_cfg(
            k, 20U, ttss_kmeans::InitMethod::Forgy, ttss_kmeans::KMeansRunMode::Tol, 1e-6, 1ULL, true);
        const auto cfg_no_hist = make_mpi_cfg(
            k, 20U, ttss_kmeans::InitMethod::Forgy, ttss_kmeans::KMeansRunMode::Tol, 1e-6, 1ULL, false);

        const auto r_hist = ttss_kmeans::run_kmeans_mpi(
            (rank == 0) ? &mat : nullptr, cfg_hist, (rank == 0) ? &init : nullptr);
        const auto r_no_hist = ttss_kmeans::run_kmeans_mpi(
            (rank == 0) ? &mat : nullptr, cfg_no_hist, (rank == 0) ? &init : nullptr);

        check_rank0_invariants(local_failures, rank, r_hist, n, d, k, cfg_hist, "tol_hist");
        check_rank0_invariants(local_failures, rank, r_no_hist, n, d, k, cfg_no_hist, "tol_no_hist");
        if (rank == 0) {
            MPI_CHECK(r_hist.converged);
            MPI_CHECK(r_hist.iters_done < 20U);
            MPI_CHECK(r_no_hist.converged);
            MPI_CHECK(r_no_hist.iters_done == r_hist.iters_done);
            MPI_CHECK(r_no_hist.final_sse == r_hist.final_sse);
            MPI_CHECK(r_no_hist.centroids == r_hist.centroids);
            MPI_CHECK(r_no_hist.labels == r_hist.labels);
        }

        // Unconverged Tol hitting max_iter=1 with tol=0.0
        const auto cfg_unconv = make_mpi_cfg(
            k, 1U, ttss_kmeans::InitMethod::Forgy, ttss_kmeans::KMeansRunMode::Tol, 0.0, 1ULL, true);
        const auto r_unconv = ttss_kmeans::run_kmeans_mpi(
            (rank == 0) ? &mat : nullptr, cfg_unconv, (rank == 0) ? &init : nullptr);
        check_rank0_invariants(local_failures, rank, r_unconv, n, d, k, cfg_unconv, "tol_unconv");
        if (rank == 0) {
            MPI_CHECK(!r_unconv.converged);
            MPI_CHECK(r_unconv.iters_done == 1U);
        }
    }

    // 5. Edge cases: K=1, K=N, N < comm_size (ranks with 0 points), and empty cluster preservation
    {
        // 5a: K = 1
        {
            bin_io::MatrixData mat;
            if (rank == 0) {
                mat = make_matrix(5ULL, 2ULL, {0.0, 0.0, 2.0, 4.0, 4.0, 8.0, 6.0, 12.0, 8.0, 16.0});
            }
            const auto cfg = make_mpi_cfg(
                1ULL, 5U, ttss_kmeans::InitMethod::Forgy, ttss_kmeans::KMeansRunMode::Tol, 1e-9);
            const auto res = ttss_kmeans::run_kmeans_mpi((rank == 0) ? &mat : nullptr, cfg);
            check_rank0_invariants(local_failures, rank, res, 5ULL, 2ULL, 1ULL, cfg, "k1");
            if (rank == 0) {
                MPI_CHECK(res.converged);
                MPI_CHECK(res.iters_done == 2U);
                MPI_CHECK(rel_close(res.centroids[0], 4.0, 1e-12));
                MPI_CHECK(rel_close(res.centroids[1], 8.0, 1e-12));
            }
        }

        // 5b: K = N and N < comm_size (when comm_size == 4, ranks 2 & 3 get local_n == 0)
        {
            bin_io::MatrixData mat;
            std::vector<double> init;
            ttss_kmeans::KMeansResult seq_res;
            const auto cfg = make_mpi_cfg(2ULL, 3U);
            if (rank == 0) {
                mat = make_matrix(2ULL, 3ULL, {1.0, 2.0, 3.0, 10.0, 20.0, 30.0});
                init = {1.0, 2.0, 3.0, 10.0, 20.0, 30.0};
                seq_res = ttss_kmeans::run_kmeans_seq(mat, to_seq_cfg(cfg), &init);
            }
            const auto res = ttss_kmeans::run_kmeans_mpi(
                (rank == 0) ? &mat : nullptr, cfg, (rank == 0) ? &init : nullptr);
            check_rank0_invariants(local_failures, rank, res, 2ULL, 3ULL, 2ULL, cfg, "n_lt_p");
            if (rank == 0) {
                MPI_CHECK(rel_close(res.final_sse, seq_res.final_sse, 1e-12));
                MPI_CHECK(res.labels == seq_res.labels);
                MPI_CHECK(res.centroids == seq_res.centroids);
            }
        }

        // 5c: Empty cluster preservation (count == 0 must preserve old centroid)
        {
            bin_io::MatrixData mat;
            std::vector<double> init;
            const auto cfg = make_mpi_cfg(3ULL, 2U);
            if (rank == 0) {
                mat = make_matrix(4ULL, 2ULL, {0.0, 0.0, 0.2, 0.0, 10.0, 10.0, 10.2, 10.0});
                init = {0.1, 0.0, 10.1, 10.0, 999.0, -999.0};
            }
            const auto res = ttss_kmeans::run_kmeans_mpi(
                (rank == 0) ? &mat : nullptr, cfg, (rank == 0) ? &init : nullptr);
            check_rank0_invariants(local_failures, rank, res, 4ULL, 2ULL, 3ULL, cfg, "empty_cluster");
            if (rank == 0) {
                MPI_CHECK(rel_close(res.centroids[4], 999.0, 1e-12));
                MPI_CHECK(rel_close(res.centroids[5], -999.0, 1e-12));
            }
        }
    }

    // 6. Summed Peak RSS check across ranks
    {
        const std::uint64_t n = 1000ULL;
        const std::uint64_t d = 12ULL;
        bin_io::MatrixData mat;
        if (rank == 0) {
            mat = make_separated_clusters(n, d, 8ULL);
        }
        const std::uint64_t rank0_before = (rank == 0) ? memory::get_peak_rss_bytes() : 0ULL;
        const auto res = ttss_kmeans::run_kmeans_mpi((rank == 0) ? &mat : nullptr, make_mpi_cfg(8ULL, 3U));
        if (rank == 0) {
            MPI_CHECK(res.peak_rss_bytes >= rank0_before);
            if (comm_size >= 2) {
                MPI_CHECK(res.peak_rss_bytes > rank0_before);
            }
        }
    }

    // 7. Collective error paths (must throw synchronously on all ranks without deadlocking)
    {
        bin_io::MatrixData valid_mat;
        if (rank == 0) {
            valid_mat = make_separated_clusters(10ULL, 2ULL, 2ULL);
        }

        expect_mpi_throw_all<std::invalid_argument>(
            local_failures, rank,
            [&]() { (void)ttss_kmeans::run_kmeans_mpi(nullptr, make_mpi_cfg(2ULL, 2U)); },
            "rank0 null matrix");

        expect_mpi_throw_all<std::invalid_argument>(
            local_failures, rank,
            [&]() {
                auto bad = make_mpi_cfg(2ULL, 2U);
                bad.variant = ttss_kmeans::KMeansVariant::Seq;
                (void)ttss_kmeans::run_kmeans_mpi((rank == 0) ? &valid_mat : nullptr, bad);
            },
            "wrong variant");

        expect_mpi_throw_all<std::invalid_argument>(
            local_failures, rank,
            [&]() {
                (void)ttss_kmeans::run_kmeans_mpi((rank == 0) ? &valid_mat : nullptr, make_mpi_cfg(0ULL, 2U));
            },
            "k == 0");

        expect_mpi_throw_all<std::invalid_argument>(
            local_failures, rank,
            [&]() {
                (void)ttss_kmeans::run_kmeans_mpi((rank == 0) ? &valid_mat : nullptr, make_mpi_cfg(11ULL, 2U));
            },
            "k > n");

        expect_mpi_throw_all<std::invalid_argument>(
            local_failures, rank,
            [&]() {
                auto bad = make_mpi_cfg(2ULL, 2U);
                bad.init_parallel = true;
                (void)ttss_kmeans::run_kmeans_mpi((rank == 0) ? &valid_mat : nullptr, bad);
            },
            "init_parallel disallowed in mpi");

        expect_mpi_throw_all<std::invalid_argument>(
            local_failures, rank,
            [&]() {
                std::vector<double> wrong_len = {1.0, 2.0};
                (void)ttss_kmeans::run_kmeans_mpi(
                    (rank == 0) ? &valid_mat : nullptr,
                    make_mpi_cfg(2ULL, 2U),
                    (rank == 0) ? &wrong_len : nullptr);
            },
            "wrong size initial_centroids");

        expect_mpi_throw_all<std::invalid_argument>(
            local_failures, rank,
            [&]() {
                std::vector<double> bad_init = {1.0, std::numeric_limits<double>::quiet_NaN(), 2.0, 3.0};
                (void)ttss_kmeans::run_kmeans_mpi(
                    (rank == 0) ? &valid_mat : nullptr,
                    make_mpi_cfg(2ULL, 2U),
                    (rank == 0) ? &bad_init : nullptr);
            },
            "non-finite initial_centroids");

        expect_mpi_throw_all<std::invalid_argument>(
            local_failures, rank,
            [&]() {
                bin_io::MatrixData huge_mat;
                if (rank == 0) {
                    huge_mat = make_matrix(3ULL, 2ULL, {0.0, 0.0, 1e200, 0.0, -1e200, 0.0});
                }
                (void)ttss_kmeans::run_kmeans_mpi(
                    (rank == 0) ? &huge_mat : nullptr,
                    make_mpi_cfg(2ULL, 2U, ttss_kmeans::InitMethod::KMeansPP));
            },
            "init_kmeanspp 1e200 overflow sync");
    }

    int total_failures = 0;
    MPI_Allreduce(&local_failures, &total_failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    if (rank == 0) {
        if (total_failures > 0) {
            std::cerr << "[FAIL] test_mpi finished with " << total_failures << " failure(s)\n";
        } else {
            std::cout << "[PASS] test_mpi (ranks=" << comm_size << ")\n";
        }
    }

    MPI_Finalize();
    return (total_failures == 0) ? 0 : 1;
}
