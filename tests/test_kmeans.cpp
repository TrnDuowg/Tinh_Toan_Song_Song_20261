// Integration & contract tests for Bài A2 K-means (docs/interface_contract.md §4.2).
// Compiled with -fopenmp; seq and seq_simd objects are linked with isolated compiler flags.
// Covers seq, seq_simd, init_forgy, init_kmeanspp, write_sse_log, omp_critical, omp_atomic,
// omp_thread_local, and omp_fused_padded_simd.

#include "common/bin_io.hpp"
#include "kmeans/kmeans_variants.hpp"
#include "kmeans/sse_log.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

void fail_msg(const char* expr, int line, const std::string& detail = "") {
    ++g_failures;
    std::cerr << "[FAIL] line " << line << ": " << expr;
    if (!detail.empty()) {
        std::cerr << " (" << detail << ")";
    }
    std::cerr << '\n';
}

#define CHECK(expr)                                                     \
    do {                                                                \
        if (!(expr)) {                                                  \
            fail_msg(#expr, __LINE__);                                  \
        }                                                               \
    } while (false)

#define CHECK_MSG(expr, msg)                                            \
    do {                                                                \
        if (!(expr)) {                                                  \
            fail_msg(#expr, __LINE__, (msg));                           \
        }                                                               \
    } while (false)

template <typename Fn>
void expect_invalid_arg(Fn&& fn, const char* label) {
    try {
        fn();
        fail_msg(label, __LINE__, "expected std::invalid_argument, none thrown");
    } catch (const std::invalid_argument&) {
    } catch (const std::exception& e) {
        fail_msg(label, __LINE__,
                 std::string("unexpected exception: ") + e.what());
    }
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

bool rel_close(double a, double b, double tol = 1e-12) {
    const double denom = std::max(1.0, std::abs(b));
    return std::abs(a - b) / denom <= tol;
}

void check_common_invariants(const ttss_kmeans::KMeansResult& res,
                             std::uint64_t expected_n,
                             std::uint64_t expected_d,
                             std::uint64_t expected_k,
                             bool expect_history,
                             bool strict_timer_bound,
                             const std::string& tag) {
    CHECK_MSG(res.n == expected_n, tag + ": n mismatch");
    CHECK_MSG(res.d == expected_d, tag + ": d mismatch");
    CHECK_MSG(res.k == expected_k, tag + ": k mismatch");
    CHECK_MSG(res.labels.size() == static_cast<std::size_t>(expected_n),
              tag + ": labels size");
    CHECK_MSG(res.centroids.size() == static_cast<std::size_t>(expected_k * expected_d),
              tag + ": centroids size");
    CHECK_MSG(std::isfinite(res.final_sse) && res.final_sse >= 0.0,
              tag + ": final_sse finite");

    for (std::uint64_t lbl : res.labels) {
        CHECK_MSG(lbl < expected_k, tag + ": label out of range");
        if (lbl >= expected_k) break;
    }
    for (double cval : res.centroids) {
        CHECK_MSG(std::isfinite(cval), tag + ": non-finite centroid");
        if (!std::isfinite(cval)) break;
    }

    CHECK_MSG(res.t_comm_ms == 0.0, tag + ": t_comm_ms must be 0 for shared-memory/seq");
    CHECK_MSG(res.t_io_ms == 0.0, tag + ": t_io_ms must be 0 in runner");
    CHECK_MSG(res.t_init_ms >= 0.0 && res.t_assign_ms >= 0.0 && res.t_update_ms >= 0.0,
              tag + ": negative phase timer");
    if (strict_timer_bound) {
        CHECK_MSG(res.t_compute_ms >= res.t_assign_ms + res.t_update_ms + res.t_comm_ms,
                  tag + ": t_compute < t_assign + t_update + t_comm");
    } else {
        CHECK_MSG(res.t_compute_ms + 1e-9 >= res.t_assign_ms + res.t_update_ms + res.t_comm_ms,
                  tag + ": t_compute < t_assign + t_update + t_comm");
    }
    CHECK_MSG(rel_close(res.t_total_ms, res.t_io_ms + res.t_init_ms + res.t_compute_ms, 1e-12),
              tag + ": t_total != t_io + t_init + t_compute");
    if (res.iters_done > 0U) {
        CHECK_MSG(rel_close(res.ms_per_iter,
                            res.t_compute_ms / static_cast<double>(res.iters_done), 1e-12),
                  tag + ": ms_per_iter formula");
    } else {
        CHECK_MSG(res.ms_per_iter == 0.0, tag + ": ms_per_iter zero when iters_done == 0");
    }
    CHECK_MSG(res.peak_rss_bytes > 0ULL, tag + ": peak_rss_bytes must be > 0");

    if (expect_history) {
        CHECK_MSG(res.history.size() == res.iters_done, tag + ": history size");
        if (!res.history.empty()) {
            CHECK_MSG(res.history.front().iter == 1U, tag + ": iter 1 start");
            CHECK_MSG(res.history.front().changed_points == expected_n,
                      tag + ": iter 1 must change all N points");
            CHECK_MSG(rel_close(res.history.back().sse, res.final_sse, 1e-12),
                      tag + ": last history SSE matches final_sse");
            for (std::size_t idx = 0; idx < res.history.size(); ++idx) {
                CHECK_MSG(res.history[idx].iter == static_cast<std::uint32_t>(idx + 1U),
                          tag + ": sequential iter index");
                CHECK_MSG(std::isfinite(res.history[idx].sse) && res.history[idx].sse >= 0.0,
                          tag + ": history SSE finite");
                CHECK_MSG(res.history[idx].iter_ms >= 0.0, tag + ": iter_ms >= 0");
                CHECK_MSG(res.history[idx].changed_points <= expected_n,
                          tag + ": changed_points exceeds N");
                if (idx > 0U) {
                    const double prev = res.history[idx - 1U].sse;
                    const double curr = res.history[idx].sse;
                    const double slack = 1e-9 * std::max(1.0, prev);
                    CHECK_MSG(curr <= prev + slack, tag + ": Lloyd SSE increased");
                }
            }
        }
    } else {
        CHECK_MSG(res.history.empty(), tag + ": history must be empty when disabled");
    }
}

// Independent oracle: verifies that non-empty centroids equal the mean of assigned points,
// final_sse equals sum_i ||x_i - c_new[labels[i]]||^2, and (at fixed-point convergence with
// changed_points == 0) every label matches the nearest centroid under strict `<` tie-breaking.
void verify_oracle_labels_centroids_sse(const bin_io::MatrixData& m,
                                        const ttss_kmeans::KMeansResult& res,
                                        bool check_fixed_point_labels,
                                        const std::string& tag) {
    const std::uint64_t n = m.n;
    const std::uint64_t d = m.d;
    const std::uint64_t k = res.k;

    std::vector<double> sums(static_cast<std::size_t>(k * d), 0.0);
    std::vector<std::uint64_t> counts(static_cast<std::size_t>(k), 0ULL);
    double recomputed_sse = 0.0;

    bool label_mismatch_reported = false;
    for (std::uint64_t i = 0ULL; i < n; ++i) {
        const std::uint64_t cid = res.labels[static_cast<std::size_t>(i)];
        if (cid >= k) {
            fail_msg("cid < k", __LINE__, tag + ": label out of bounds in oracle");
            return;
        }
        ++counts[static_cast<std::size_t>(cid)];
        const double* xi = m.data.data() + static_cast<std::size_t>(i * d);
        const double* cc = res.centroids.data() + static_cast<std::size_t>(cid * d);
        double dist = 0.0;
        for (std::uint64_t j = 0ULL; j < d; ++j) {
            const double val = xi[static_cast<std::size_t>(j)];
            sums[static_cast<std::size_t>(cid * d + j)] += val;
            const double diff = val - cc[static_cast<std::size_t>(j)];
            dist += diff * diff;
        }
        recomputed_sse += dist;

        if (check_fixed_point_labels && !label_mismatch_reported) {
            double best_dist = std::numeric_limits<double>::infinity();
            std::uint64_t best_k = 0ULL;
            for (std::uint64_t c = 0ULL; c < k; ++c) {
                const double* cand = res.centroids.data() + static_cast<std::size_t>(c * d);
                double cand_dist = 0.0;
                for (std::uint64_t j = 0ULL; j < d; ++j) {
                    const double diff = xi[static_cast<std::size_t>(j)] -
                                        cand[static_cast<std::size_t>(j)];
                    cand_dist += diff * diff;
                }
                if (cand_dist < best_dist) {
                    best_dist = cand_dist;
                    best_k = c;
                }
            }
            if (best_k != cid) {
                fail_msg("best_k == cid", __LINE__, tag + ": fixed-point label mismatch");
                label_mismatch_reported = true;
            }
        }
    }

    CHECK_MSG(rel_close(res.final_sse, recomputed_sse, 1e-11),
              tag + ": final_sse does not match oracle SSE on c_new");

    for (std::uint64_t c = 0ULL; c < k; ++c) {
        const std::uint64_t cnt = counts[static_cast<std::size_t>(c)];
        if (cnt == 0ULL) continue;
        const double denom = static_cast<double>(cnt);
        for (std::uint64_t j = 0ULL; j < d; ++j) {
            const double expected = sums[static_cast<std::size_t>(c * d + j)] / denom;
            const double actual = res.centroids[static_cast<std::size_t>(c * d + j)];
            if (!rel_close(actual, expected, 1e-11)) {
                fail_msg("centroid == cluster mean", __LINE__,
                         tag + ": centroid mismatch on non-empty cluster");
                return;
            }
        }
    }
}

void test_init_forgy() {
    constexpr std::uint64_t N = 20ULL;
    constexpr std::uint64_t D = 3ULL;
    std::vector<double> data(static_cast<std::size_t>(N * D), 0.0);
    for (std::uint64_t i = 0; i < N; ++i) {
        data[static_cast<std::size_t>(i * D + 0ULL)] = static_cast<double>(i);
        data[static_cast<std::size_t>(i * D + 1ULL)] = static_cast<double>(i * 10ULL + 1ULL);
        data[static_cast<std::size_t>(i * D + 2ULL)] = -static_cast<double>(i);
    }

    const auto c1 = ttss_kmeans::init_forgy(data.data(), N, D, 5ULL, 42ULL);
    const auto c2 = ttss_kmeans::init_forgy(data.data(), N, D, 5ULL, 42ULL);
    CHECK(c1.size() == 5ULL * D);
    CHECK(c1 == c2);

    std::set<std::uint64_t> picked_ids;
    for (std::uint64_t k = 0; k < 5ULL; ++k) {
        const auto id = static_cast<std::uint64_t>(c1[static_cast<std::size_t>(k * D)]);
        CHECK(id < N);
        CHECK(c1[static_cast<std::size_t>(k * D + 1ULL)] ==
              static_cast<double>(id * 10ULL + 1ULL));
        CHECK(c1[static_cast<std::size_t>(k * D + 2ULL)] == -static_cast<double>(id));
        CHECK(picked_ids.insert(id).second);
    }

    const auto c3 = ttss_kmeans::init_forgy(data.data(), N, D, 5ULL, 99ULL);
    CHECK(c3 != c1);

    // K == 1 and K == N boundaries
    const auto k1 = ttss_kmeans::init_forgy(data.data(), N, D, 1ULL, 7ULL);
    CHECK(k1.size() == D);
    CHECK(static_cast<std::uint64_t>(k1[0]) < N);

    const auto kn = ttss_kmeans::init_forgy(data.data(), N, D, N, 7ULL);
    CHECK(kn.size() == N * D);
    std::set<std::uint64_t> all_ids;
    for (std::uint64_t k = 0; k < N; ++k) {
        const auto id = static_cast<std::uint64_t>(kn[static_cast<std::size_t>(k * D)]);
        CHECK(id < N);
        CHECK(all_ids.insert(id).second);
    }
    CHECK(all_ids.size() == N);

    expect_invalid_arg([&]() { (void)ttss_kmeans::init_forgy(nullptr, N, D, 2ULL, 1ULL); }, "forgy nullptr");
    expect_invalid_arg([&]() { (void)ttss_kmeans::init_forgy(data.data(), 0ULL, D, 1ULL, 1ULL); }, "forgy n=0");
    expect_invalid_arg([&]() { (void)ttss_kmeans::init_forgy(data.data(), N, 0ULL, 1ULL, 1ULL); }, "forgy d=0");
    expect_invalid_arg([&]() { (void)ttss_kmeans::init_forgy(data.data(), N, D, 0ULL, 1ULL); }, "forgy k=0");
    expect_invalid_arg([&]() { (void)ttss_kmeans::init_forgy(data.data(), N, D, N + 1ULL, 1ULL); }, "forgy k>n");
}

using RunnerFn = ttss_kmeans::KMeansResult (*)(const bin_io::MatrixData&,
                                              const ttss_kmeans::KMeansConfig&,
                                              const std::vector<double>*);

constexpr std::array<ttss_kmeans::KMeansVariant, 4> kOmpVariants = {
    ttss_kmeans::KMeansVariant::OmpCritical,
    ttss_kmeans::KMeansVariant::OmpAtomic,
    ttss_kmeans::KMeansVariant::OmpThreadLocal,
    ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd,
};

struct RunnerSpec {
    std::string name;
    RunnerFn fn;
    ttss_kmeans::KMeansVariant variant;
    int threads;
    ttss_kmeans::OmpScheduleKind schedule;
    int chunk;
};

std::vector<RunnerSpec> make_single_runners() {
    return {
        {"seq", ttss_kmeans::run_kmeans_seq, ttss_kmeans::KMeansVariant::Seq, 1,
         ttss_kmeans::OmpScheduleKind::Static, 0},
        {"seq_simd", ttss_kmeans::run_kmeans_seq_simd, ttss_kmeans::KMeansVariant::SeqSimd, 1,
         ttss_kmeans::OmpScheduleKind::Static, 0},
        {"omp_critical", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpCritical, 4,
         ttss_kmeans::OmpScheduleKind::Static, 0},
        {"omp_atomic", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpAtomic, 4,
         ttss_kmeans::OmpScheduleKind::Static, 0},
        {"omp_thread_local", ttss_kmeans::run_kmeans_omp,
         ttss_kmeans::KMeansVariant::OmpThreadLocal, 4, ttss_kmeans::OmpScheduleKind::Static, 0},
        {"omp_fused_padded_simd", ttss_kmeans::run_kmeans_omp,
         ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd, 4, ttss_kmeans::OmpScheduleKind::Static, 0},
    };
}

void verify_runner_contract(const RunnerSpec& spec) {
    const std::string tag_base = std::string(spec.name) + " p=" + std::to_string(spec.threads);
    const bool strict_timer = true;

    auto make_cfg = [&](std::uint64_t k,
                        ttss_kmeans::KMeansRunMode mode,
                        std::uint32_t max_iter) {
        ttss_kmeans::KMeansConfig cfg;
        cfg.variant = spec.variant;
        cfg.init_method = ttss_kmeans::InitMethod::Forgy;
        cfg.mode = mode;
        cfg.k = k;
        cfg.max_iter = max_iter;
        cfg.tol = 1e-6;
        cfg.seed = 42ULL;
        cfg.threads = spec.threads;
        cfg.schedule = spec.schedule;
        cfg.chunk = spec.chunk;
        cfg.record_sse_history = true;
        return cfg;
    };

    // 1. Well-separated 2D clusters: Tol vs FixedIter vs record_sse_history=false
    {
        const auto m = make_matrix(6ULL, 2ULL, {
            0.0, 0.0,
            2.0, 0.0,
            1.0, 2.0,
            100.0, 100.0,
            102.0, 100.0,
            101.0, 102.0
        });
        const std::vector<double> init_c = {0.0, 0.0, 100.0, 100.0};

        const auto cfg_tol = make_cfg(2ULL, ttss_kmeans::KMeansRunMode::Tol, 20U);
        const auto res_tol = spec.fn(m, cfg_tol, &init_c);
        check_common_invariants(res_tol, 6ULL, 2ULL, 2ULL, true, strict_timer, tag_base + " well_sep_tol");
        verify_oracle_labels_centroids_sse(m, res_tol, true, tag_base + " well_sep_tol");
        CHECK_MSG(res_tol.converged == true, tag_base + ": well_sep_tol converged");
        CHECK_MSG(res_tol.iters_done == 2U, tag_base + ": well_sep_tol iters_done==2");
        CHECK_MSG(res_tol.labels == std::vector<std::uint64_t>({0, 0, 0, 1, 1, 1}),
                  tag_base + ": well_sep_tol labels");
        // Iter 1 SSE must already be evaluated against updated centroids c_new (28/3), not c_old (18).
        if (res_tol.history.size() >= 2U) {
            CHECK_MSG(rel_close(res_tol.history[0].sse, 28.0 / 3.0),
                      tag_base + ": well_sep_tol iter 1 SSE evaluated on c_new");
            CHECK_MSG(res_tol.history[1].changed_points == 0ULL,
                      tag_base + ": well_sep_tol iter 2 changed_points==0");
        }
        CHECK_MSG(rel_close(res_tol.final_sse, 28.0 / 3.0),
                  tag_base + ": well_sep_tol SSE");

        const auto cfg_fix = make_cfg(2ULL, ttss_kmeans::KMeansRunMode::FixedIter, 10U);
        const auto res_fix = spec.fn(m, cfg_fix, &init_c);
        check_common_invariants(res_fix, 6ULL, 2ULL, 2ULL, true, strict_timer, tag_base + " well_sep_fix");
        verify_oracle_labels_centroids_sse(m, res_fix, false, tag_base + " well_sep_fix");
        CHECK_MSG(res_fix.converged == false, tag_base + ": FixedIter converged==false");
        CHECK_MSG(res_fix.iters_done == 10U, tag_base + ": FixedIter iters_done==10");
        CHECK_MSG(rel_close(res_fix.final_sse, 28.0 / 3.0), tag_base + ": FixedIter SSE");

        auto cfg_nolog_fix = cfg_fix;
        cfg_nolog_fix.record_sse_history = false;
        const auto res_nolog_fix = spec.fn(m, cfg_nolog_fix, &init_c);
        check_common_invariants(res_nolog_fix, 6ULL, 2ULL, 2ULL, false, strict_timer, tag_base + " nolog_fix");
        verify_oracle_labels_centroids_sse(m, res_nolog_fix, false, tag_base + " nolog_fix");
        CHECK_MSG(res_nolog_fix.iters_done == 10U, tag_base + ": nolog_fix iters_done");

        auto cfg_nolog_tol = cfg_tol;
        cfg_nolog_tol.record_sse_history = false;
        const auto res_nolog_tol = spec.fn(m, cfg_nolog_tol, &init_c);
        check_common_invariants(res_nolog_tol, 6ULL, 2ULL, 2ULL, false, strict_timer, tag_base + " nolog_tol");
        verify_oracle_labels_centroids_sse(m, res_nolog_tol, true, tag_base + " nolog_tol");
        CHECK_MSG(res_nolog_tol.converged == true && res_nolog_tol.iters_done == 2U,
                  tag_base + ": nolog_tol converges without history buffer");
    }

    // 2. Strict tie-breaking (<) + empty cluster preservation (including cluster 0 empty)
    {
        const auto m = make_matrix(2ULL, 1ULL, {1.0, 1.0});
        const std::vector<double> tie_c = {0.0, 2.0};
        const auto cfg = make_cfg(2ULL, ttss_kmeans::KMeansRunMode::FixedIter, 1U);
        const auto res = spec.fn(m, cfg, &tie_c);
        check_common_invariants(res, 2ULL, 1ULL, 2ULL, true, strict_timer, tag_base + " tie");
        verify_oracle_labels_centroids_sse(m, res, false, tag_base + " tie");
        CHECK_MSG(res.labels == std::vector<std::uint64_t>({0ULL, 0ULL}),
                  tag_base + ": tie selects smallest k=0");
        if (res.centroids.size() >= 2U) {
            CHECK_MSG(rel_close(res.centroids[0], 1.0), tag_base + ": cluster 0 updated");
            CHECK_MSG(rel_close(res.centroids[1], 2.0), tag_base + ": empty cluster 1 preserved");
        }
        CHECK_MSG(rel_close(res.final_sse, 0.0), tag_base + ": tie SSE == 0");

        const auto m_c0 = make_matrix(2ULL, 1ULL, {5.0, 5.0});
        const std::vector<double> init_c0 = {100.0, 4.0};
        const auto res_c0 = spec.fn(m_c0, cfg, &init_c0);
        check_common_invariants(res_c0, 2ULL, 1ULL, 2ULL, true, strict_timer, tag_base + " empty_c0");
        verify_oracle_labels_centroids_sse(m_c0, res_c0, false, tag_base + " empty_c0");
        CHECK_MSG(res_c0.labels == std::vector<std::uint64_t>({1ULL, 1ULL}),
                  tag_base + ": all points assigned to cluster 1");
        if (res_c0.centroids.size() >= 2U) {
            CHECK_MSG(rel_close(res_c0.centroids[0], 100.0),
                      tag_base + ": empty cluster 0 preserved");
            CHECK_MSG(rel_close(res_c0.centroids[1], 5.0),
                      tag_base + ": cluster 1 updated");
        }
    }

    // 3. K == 1 boundary
    {
        const auto m = make_matrix(4ULL, 2ULL, {
            0.0, 0.0,
            2.0, 0.0,
            0.0, 4.0,
            2.0, 4.0
        });
        const auto cfg = make_cfg(1ULL, ttss_kmeans::KMeansRunMode::Tol, 20U);
        const auto res = spec.fn(m, cfg, nullptr);
        check_common_invariants(res, 4ULL, 2ULL, 1ULL, true, strict_timer, tag_base + " k1");
        verify_oracle_labels_centroids_sse(m, res, true, tag_base + " k1");
        CHECK_MSG(res.converged == true && res.iters_done == 2U, tag_base + ": k1 converged");
        if (res.centroids.size() >= 2U) {
            CHECK_MSG(rel_close(res.centroids[0], 1.0) && rel_close(res.centroids[1], 2.0),
                      tag_base + ": k1 centroid");
        }
        CHECK_MSG(rel_close(res.final_sse, 20.0), tag_base + ": k1 SSE");
    }

    // 4. K == N boundary (zero SSE)
    {
        const auto m = make_matrix(4ULL, 2ULL, {
            0.0, 0.0,
            10.0, 0.0,
            0.0, 10.0,
            10.0, 10.0
        });
        const auto cfg = make_cfg(4ULL, ttss_kmeans::KMeansRunMode::FixedIter, 3U);
        const auto res = spec.fn(m, cfg, nullptr);
        check_common_invariants(res, 4ULL, 2ULL, 4ULL, true, strict_timer, tag_base + " kn");
        verify_oracle_labels_centroids_sse(m, res, false, tag_base + " kn");
        CHECK_MSG(!res.converged && res.iters_done == 3U, tag_base + ": kn FixedIter");
        CHECK_MSG(rel_close(res.final_sse, 0.0), tag_base + ": kn SSE == 0");
    }

    // 5. Tol stopping rules: max_iter=1, relative SSE drop <= tol, and tol=0.0
    {
        const auto m1 = make_matrix(3ULL, 1ULL, {0.0, 1.0, 10.0});
        const std::vector<double> init_c1 = {0.0, 10.0};
        const auto cfg1 = make_cfg(2ULL, ttss_kmeans::KMeansRunMode::Tol, 1U);
        const auto res1 = spec.fn(m1, cfg1, &init_c1);
        check_common_invariants(res1, 3ULL, 1ULL, 2ULL, true, strict_timer, tag_base + " tol_max1");
        verify_oracle_labels_centroids_sse(m1, res1, false, tag_base + " tol_max1");
        CHECK_MSG(res1.iters_done == 1U && res1.converged == false,
                  tag_base + ": max_iter=1 with changed>0 not converged");

        const auto m2 = make_matrix(8ULL, 2ULL, {
            0.0, -50.0,
            0.0, 50.0,
            -3.0, 0.0,
            -3.0, 0.0,
            4.9, 0.0,
            5.1, 0.0,
            5.1, 0.0,
            14.1, 0.0
        });
        const std::vector<double> init_c2 = {0.0, 0.0, 10.0, 0.0};
        auto cfg_stop = make_cfg(2ULL, ttss_kmeans::KMeansRunMode::Tol, 10U);
        cfg_stop.tol = 0.01;
        const auto res_stop = spec.fn(m2, cfg_stop, &init_c2);
        check_common_invariants(res_stop, 8ULL, 2ULL, 2ULL, true, strict_timer, tag_base + " tol_rel_stop");
        verify_oracle_labels_centroids_sse(m2, res_stop, false, tag_base + " tol_rel_stop");
        CHECK_MSG(res_stop.converged == true && res_stop.iters_done == 2U,
                  tag_base + ": tol rel stop at iter 2");
        if (res_stop.history.size() >= 2U) {
            CHECK_MSG(res_stop.history[1].changed_points == 1ULL,
                      tag_base + ": tol rel stop changed_points==1");
        }

        // Relative SSE drop check also works when history recording is off.
        auto cfg_stop_nolog = cfg_stop;
        cfg_stop_nolog.record_sse_history = false;
        const auto res_stop_nolog = spec.fn(m2, cfg_stop_nolog, &init_c2);
        check_common_invariants(res_stop_nolog, 8ULL, 2ULL, 2ULL, false, strict_timer,
                                tag_base + " tol_rel_stop_nolog");
        CHECK_MSG(res_stop_nolog.converged == true && res_stop_nolog.iters_done == 2U,
                  tag_base + ": tol rel stop nolog at iter 2");

        auto cfg_zero_tol = cfg_stop;
        cfg_zero_tol.tol = 0.0;
        const auto res_zero_tol = spec.fn(m2, cfg_zero_tol, &init_c2);
        check_common_invariants(res_zero_tol, 8ULL, 2ULL, 2ULL, true, strict_timer, tag_base + " tol_zero");
        verify_oracle_labels_centroids_sse(m2, res_zero_tol, true, tag_base + " tol_zero");
        CHECK_MSG(res_zero_tol.converged == true && res_zero_tol.iters_done == 3U,
                  tag_base + ": tol=0 stops when changed_points==0");

        // Tol with max_iter=2 stops on cap (not converged) when points still move, and
        // prev_sse < 1.0 uses denominator max(1.0, prev_sse) == 1.0.
        const auto m_cap = make_matrix(6ULL, 1ULL, {0.0, 2.0, 4.0, 6.0, 8.0, 10.0});
        const std::vector<double> c0_cap = {0.0, 2.0};
        auto cfg_cap = make_cfg(2ULL, ttss_kmeans::KMeansRunMode::Tol, 2U);
        cfg_cap.tol = 1e-6;
        const auto res_cap = spec.fn(m_cap, cfg_cap, &c0_cap);
        check_common_invariants(res_cap, 6ULL, 1ULL, 2ULL, true, strict_timer, tag_base + " tol_cap2");
        verify_oracle_labels_centroids_sse(m_cap, res_cap, false, tag_base + " tol_cap2");
        CHECK_MSG(res_cap.iters_done == 2U && !res_cap.converged,
                  tag_base + ": tol max_iter=2 stops without convergence");

        const auto m_small_sse = make_matrix(6ULL, 1ULL, {0.0, 0.02, 0.04, 0.06, 0.08, 0.10});
        const std::vector<double> c0_small_sse = {0.0, 0.02};
        auto cfg_small_sse = make_cfg(2ULL, ttss_kmeans::KMeansRunMode::Tol, 20U);
        cfg_small_sse.tol = 0.01;
        const auto res_small_sse = spec.fn(m_small_sse, cfg_small_sse, &c0_small_sse);
        check_common_invariants(res_small_sse, 6ULL, 1ULL, 2ULL, true, strict_timer,
                                tag_base + " tol_prev_sse_lt_1");
        verify_oracle_labels_centroids_sse(m_small_sse, res_small_sse, false,
                                           tag_base + " tol_prev_sse_lt_1");
        CHECK_MSG(res_small_sse.converged && res_small_sse.iters_done == 2U,
                  tag_base + ": tol prev_sse < 1 uses max(1.0, prev_sse)");
        if (res_small_sse.history.size() >= 2U) {
            CHECK_MSG(res_small_sse.history[0].sse < 1.0 &&
                          res_small_sse.history[1].changed_points > 0ULL,
                      tag_base + ": tol prev_sse < 1 stops while changed_points > 0");
        }
    }

    // 6. Minimal N=1, D=1, K=1 and duplicate identical points with empty clusters
    {
        const auto m_min = make_matrix(1ULL, 1ULL, {7.5});
        const auto cfg_min = make_cfg(1ULL, ttss_kmeans::KMeansRunMode::Tol, 10U);
        const auto res_min = spec.fn(m_min, cfg_min, nullptr);
        check_common_invariants(res_min, 1ULL, 1ULL, 1ULL, true, strict_timer, tag_base + " min_1x1");
        verify_oracle_labels_centroids_sse(m_min, res_min, true, tag_base + " min_1x1");
        CHECK_MSG(res_min.converged && res_min.iters_done == 2U, tag_base + ": min_1x1 converged");
        if (!res_min.centroids.empty()) {
            CHECK_MSG(rel_close(res_min.centroids[0], 7.5), tag_base + ": min_1x1 centroid");
        }
        CHECK_MSG(rel_close(res_min.final_sse, 0.0), tag_base + ": min_1x1 SSE");

        const auto m_dup = make_matrix(10ULL, 2ULL, {
            3.5, -1.5, 3.5, -1.5, 3.5, -1.5, 3.5, -1.5, 3.5, -1.5,
            3.5, -1.5, 3.5, -1.5, 3.5, -1.5, 3.5, -1.5, 3.5, -1.5
        });
        const std::vector<double> init_dup = {3.5, -1.5, 9.0, 9.0, -4.0, 2.0};
        const auto cfg_dup = make_cfg(3ULL, ttss_kmeans::KMeansRunMode::Tol, 10U);
        const auto res_dup = spec.fn(m_dup, cfg_dup, &init_dup);
        check_common_invariants(res_dup, 10ULL, 2ULL, 3ULL, true, strict_timer, tag_base + " dup_pts");
        verify_oracle_labels_centroids_sse(m_dup, res_dup, true, tag_base + " dup_pts");
        CHECK_MSG(res_dup.converged && res_dup.iters_done == 2U, tag_base + ": dup_pts converged");
        CHECK_MSG(res_dup.labels == std::vector<std::uint64_t>(10U, 0ULL),
                  tag_base + ": dup_pts all in cluster 0");
        if (res_dup.centroids.size() >= 6U) {
            CHECK_MSG(rel_close(res_dup.centroids[2], 9.0) &&
                          rel_close(res_dup.centroids[5], 2.0),
                      tag_base + ": dup_pts empty centroids preserved");
        }
        CHECK_MSG(rel_close(res_dup.final_sse, 0.0), tag_base + ": dup_pts SSE==0");
    }

    // 7. Mid-run empty cluster preservation:
    //    Iter 1: p0..p3 -> c0, p4(2,3) & p5(2,10) -> c1 => c1_new=(2.0, 6.5), p6..p9 -> c2 => c2_new=(2.0, 10.5).
    //    Iter 2: c0_new=(2.25, 0) pulls p4 and c2_new=(2, 10.5) pulls p5, leaving c1 empty (count==0).
    //    Iter 3: changed_points==0, converged=true; c1 must remain preserved at (2.0, 6.5).
    {
        const auto m_mid = make_matrix(10ULL, 2ULL, {
            0.0, 0.0,
            3.0, 0.0,
            3.0, 0.0,
            3.0, 0.0,
            2.0, 3.0,
            2.0, 10.0,
            2.0, 10.5,
            2.0, 10.5,
            2.0, 10.5,
            2.0, 10.5
        });
        const std::vector<double> init_mid = {0.0, 0.0, 2.0, 6.0, 2.0, 14.9};
        const auto cfg_mid = make_cfg(3ULL, ttss_kmeans::KMeansRunMode::Tol, 10U);
        const auto res_mid = spec.fn(m_mid, cfg_mid, &init_mid);
        check_common_invariants(res_mid, 10ULL, 2ULL, 3ULL, true, strict_timer, tag_base + " mid_empty");
        verify_oracle_labels_centroids_sse(m_mid, res_mid, true, tag_base + " mid_empty");
        CHECK_MSG(res_mid.converged == true, tag_base + ": mid_empty converged");
        CHECK_MSG(res_mid.iters_done == 3U, tag_base + ": mid_empty iters_done==3");
        if (res_mid.history.size() >= 2U) {
            CHECK_MSG(res_mid.history[1].changed_points == 2ULL,
                      tag_base + ": mid_empty iter 2 moves p4 and p5 out of c1");
        }
        if (res_mid.centroids.size() >= 4U) {
            CHECK_MSG(rel_close(res_mid.centroids[2], 2.0) &&
                          rel_close(res_mid.centroids[3], 6.5),
                      tag_base + ": mid_empty preserved iter-1 centroid (2.0, 6.5)");
        }
    }
}

void test_invalid_arguments() {
    const auto m = make_matrix(3ULL, 2ULL, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});

    auto check_bad_cfg = [&](const char* label, auto mutator) {
        for (const RunnerSpec& spec : make_single_runners()) {
            ttss_kmeans::KMeansConfig cfg;
            cfg.variant = spec.variant;
            cfg.k = 2ULL;
            mutator(cfg);
            expect_invalid_arg([&]() { (void)spec.fn(m, cfg, nullptr); }, label);
        }
    };

    check_bad_cfg("k=0", [](ttss_kmeans::KMeansConfig& c) { c.k = 0ULL; });
    check_bad_cfg("k>n", [](ttss_kmeans::KMeansConfig& c) { c.k = 4ULL; });
    check_bad_cfg("max_iter=0", [](ttss_kmeans::KMeansConfig& c) { c.max_iter = 0U; });
    check_bad_cfg("tol<0", [](ttss_kmeans::KMeansConfig& c) { c.tol = -1e-9; });
    check_bad_cfg("tol=NaN", [](ttss_kmeans::KMeansConfig& c) {
        c.tol = std::numeric_limits<double>::quiet_NaN();
    });
    check_bad_cfg("tol=Inf", [](ttss_kmeans::KMeansConfig& c) {
        c.tol = std::numeric_limits<double>::infinity();
    });
    check_bad_cfg("threads=0", [](ttss_kmeans::KMeansConfig& c) { c.threads = 0; });
    check_bad_cfg("threads=-1", [](ttss_kmeans::KMeansConfig& c) { c.threads = -1; });
    check_bad_cfg("chunk=-1", [](ttss_kmeans::KMeansConfig& c) { c.chunk = -1; });

    // Empty/mismatched matrix across all 6 runners
    for (const RunnerSpec& spec : make_single_runners()) {
        const auto m_n0 = make_matrix(0ULL, 2ULL, {});
        const auto m_d0 = make_matrix(2ULL, 0ULL, {});
        const auto m_bad_sz = make_matrix(3ULL, 2ULL, {1.0, 2.0});
        ttss_kmeans::KMeansConfig cfg;
        cfg.variant = spec.variant;
        cfg.k = 1ULL;
        cfg.threads = spec.threads;
        expect_invalid_arg([&]() { (void)spec.fn(m_n0, cfg, nullptr); }, "n=0");
        expect_invalid_arg([&]() { (void)spec.fn(m_d0, cfg, nullptr); }, "d=0");
        expect_invalid_arg([&]() { (void)spec.fn(m_bad_sz, cfg, nullptr); }, "data size mismatch");
    }

    // Sequential runners reject threads != 1 and init_parallel == true
    for (const auto& pair : std::vector<std::pair<RunnerFn, ttss_kmeans::KMeansVariant>>{
             {ttss_kmeans::run_kmeans_seq, ttss_kmeans::KMeansVariant::Seq},
             {ttss_kmeans::run_kmeans_seq_simd, ttss_kmeans::KMeansVariant::SeqSimd}}) {
        ttss_kmeans::KMeansConfig bad_t;
        bad_t.variant = pair.second;
        bad_t.k = 2ULL;
        bad_t.threads = 2;
        expect_invalid_arg([&]() { (void)pair.first(m, bad_t, nullptr); }, "seq threads != 1");

        ttss_kmeans::KMeansConfig bad_init;
        bad_init.variant = pair.second;
        bad_init.k = 2ULL;
        bad_init.init_parallel = true;
        expect_invalid_arg([&]() { (void)pair.first(m, bad_init, nullptr); }, "seq init_parallel=true");
    }

    // Runner/variant mismatch
    {
        ttss_kmeans::KMeansConfig cfg;
        cfg.k = 2ULL;
        cfg.variant = ttss_kmeans::KMeansVariant::OmpThreadLocal;
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_seq(m, cfg); }, "seq <- omp");
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_seq_simd(m, cfg); }, "seq_simd <- omp");
        cfg.variant = ttss_kmeans::KMeansVariant::Mpi;
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_seq(m, cfg); }, "seq <- mpi");
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_seq_simd(m, cfg); }, "seq_simd <- mpi");

        cfg.variant = ttss_kmeans::KMeansVariant::Seq;
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_omp(m, cfg); }, "omp <- seq");
        cfg.variant = ttss_kmeans::KMeansVariant::SeqSimd;
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_omp(m, cfg); }, "omp <- seq_simd");
        cfg.variant = ttss_kmeans::KMeansVariant::Mpi;
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_omp(m, cfg); }, "omp <- mpi");
    }

    // Config enum/mapping helpers from kmeans_types.hpp
    {
        CHECK(ttss_kmeans::parse_kmeans_variant("omp_fused_padded_simd") ==
              ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd);
        CHECK(ttss_kmeans::parse_init_method("kmeanspp") == ttss_kmeans::InitMethod::KMeansPP);
        CHECK(ttss_kmeans::parse_kmeans_run_mode("tol") == ttss_kmeans::KMeansRunMode::Tol);
        expect_invalid_arg([&]() { (void)ttss_kmeans::parse_kmeans_variant("unknown"); },
                           "parse_kmeans_variant unknown");
        expect_invalid_arg([&]() { (void)ttss_kmeans::parse_init_method("unknown"); },
                           "parse_init_method unknown");
        expect_invalid_arg([&]() { (void)ttss_kmeans::parse_kmeans_run_mode("unknown"); },
                           "parse_kmeans_run_mode unknown");

        cli::KMeansCliOptions cli_opts;
        cli_opts.input_path = "sample.bin";
        cli_opts.variant = "omp_thread_local";
        cli_opts.init_method = "kmeanspp";
        cli_opts.init_parallel = true;
        cli_opts.mode = "tol";
        cli_opts.k = 4ULL;
        cli_opts.max_iter = 50U;
        cli_opts.tol = 1e-5;
        cli_opts.seed = 99ULL;
        cli_opts.threads = 4;
        cli_opts.schedule = ttss_kmeans::OmpScheduleKind::Dynamic;
        cli_opts.chunk = 16;
        const ttss_kmeans::KMeansConfig mapped = ttss_kmeans::make_kmeans_config(cli_opts);
        CHECK(mapped.variant == ttss_kmeans::KMeansVariant::OmpThreadLocal &&
              mapped.init_method == ttss_kmeans::InitMethod::KMeansPP &&
              mapped.init_parallel && mapped.mode == ttss_kmeans::KMeansRunMode::Tol &&
              mapped.k == 4ULL && mapped.max_iter == 50U && mapped.tol == 1e-5 &&
              mapped.seed == 99ULL && mapped.threads == 4 && mapped.chunk == 16 &&
              mapped.record_sse_history);
    }

    // Explicit initial_centroids validation across all 6 runners
    for (const RunnerSpec& spec : make_single_runners()) {
        ttss_kmeans::KMeansConfig cfg;
        cfg.variant = spec.variant;
        cfg.k = 2ULL;
        cfg.threads = spec.threads;
        const std::vector<double> bad_len = {1.0, 2.0};
        const std::vector<double> nan_c = {1.0, std::numeric_limits<double>::quiet_NaN(), 3.0, 4.0};
        const std::vector<double> inf_c = {1.0, 2.0, std::numeric_limits<double>::infinity(), 4.0};
        expect_invalid_arg([&]() { (void)spec.fn(m, cfg, &bad_len); }, "bad init len");
        expect_invalid_arg([&]() { (void)spec.fn(m, cfg, &nan_c); }, "NaN init");
        expect_invalid_arg([&]() { (void)spec.fn(m, cfg, &inf_c); }, "Inf init");
    }

    // KMeansPP without explicit initial_centroids runs init_kmeanspp (sequential and parallel);
    // explicit initial_centroids with InitMethod::KMeansPP must still work.
    for (ttss_kmeans::KMeansVariant omp_var : kOmpVariants) {
        ttss_kmeans::KMeansConfig kpp_cfg;
        kpp_cfg.variant = omp_var;
        kpp_cfg.init_method = ttss_kmeans::InitMethod::KMeansPP;
        kpp_cfg.k = 2ULL;
        kpp_cfg.threads = 2;
        for (bool init_par : {false, true}) {
            kpp_cfg.init_parallel = init_par;
            const auto res_auto = ttss_kmeans::run_kmeans_omp(m, kpp_cfg, nullptr);
            check_common_invariants(res_auto, 3ULL, 2ULL, 2ULL, true, true,
                                    std::string(ttss_kmeans::to_string(omp_var)) +
                                        " KMeansPP auto init_parallel=" + (init_par ? "1" : "0"));
        }
        kpp_cfg.init_parallel = false;

        const std::vector<double> explicit_c = {1.0, 2.0, 5.0, 6.0};
        const auto res_kpp = ttss_kmeans::run_kmeans_omp(m, kpp_cfg, &explicit_c);
        const std::string tag = std::string(ttss_kmeans::to_string(omp_var)) + " KMeansPP explicit_c";
        check_common_invariants(res_kpp, 3ULL, 2ULL, 2ULL, true, true, tag);
        verify_oracle_labels_centroids_sse(m, res_kpp, false, tag);
    }
}

void verify_omp_fixed_iter_equivalence(const bin_io::MatrixData& m,
                                       const ttss_kmeans::KMeansConfig& cfg_seq,
                                       const ttss_kmeans::KMeansResult& res_seq,
                                       const std::vector<double>* shared_c,
                                       const std::vector<int>& thread_counts,
                                       const std::string& base_tag) {
    for (ttss_kmeans::KMeansVariant omp_var : kOmpVariants) {
        for (int p : thread_counts) {
            ttss_kmeans::KMeansConfig cfg_omp = cfg_seq;
            cfg_omp.variant = omp_var;
            cfg_omp.threads = p;
            const auto res_omp = ttss_kmeans::run_kmeans_omp(m, cfg_omp, shared_c);
            const std::string tag =
                base_tag + " " + std::string(ttss_kmeans::to_string(omp_var)) +
                " p=" + std::to_string(p);
            check_common_invariants(res_omp, m.n, m.d, cfg_seq.k, true, true, tag);
            verify_oracle_labels_centroids_sse(m, res_omp, false, tag);
            CHECK_MSG(res_omp.iters_done == cfg_seq.max_iter && !res_omp.converged,
                      tag + ": FixedIter must run max_iter");
            // Parallel equivalence threshold: |SSE_par - SSE_seq| / max(1.0, SSE_seq) < 1e-6
            CHECK_MSG(rel_close(res_omp.final_sse, res_seq.final_sse, 1e-6),
                      tag + ": SSE diverges from seq");
            CHECK_MSG(res_omp.history.size() == res_seq.history.size(),
                      tag + ": history length matches seq");
            const std::size_t hist_n =
                std::min(res_omp.history.size(), res_seq.history.size());
            for (std::size_t r = 0U; r < hist_n; ++r) {
                CHECK_MSG(rel_close(res_omp.history[r].sse, res_seq.history[r].sse, 1e-6),
                          tag + ": iter SSE diverges at r=" + std::to_string(r + 1U));
            }
            if (p == 1) {
                CHECK_MSG(res_omp.labels == res_seq.labels, tag + ": p=1 labels match seq");
                CHECK_MSG(rel_close(res_omp.final_sse, res_seq.final_sse, 1e-11),
                          tag + ": p=1 SSE tight match");
            }
        }
    }
}

void test_parallel_vs_seq_samples() {
    const std::vector<std::string> sample_files = {
        "data/sample/susy_sample.bin",
        "data/sample/synthetic_uniform_n2000_d12_k4.bin",
        "data/sample/synthetic_skewed_n2000_d12_k4.bin"
    };
    const std::vector<std::uint64_t> ks = {4ULL, 16ULL};
    const std::vector<int> thread_counts = {1, 2, 4, 8, 12};

    for (const auto& path : sample_files) {
        const bin_io::MatrixData m = bin_io::load_matrix(path);
        CHECK(m.n == 2000ULL && (m.d == 12ULL || m.d == 18ULL));

        for (std::uint64_t k : ks) {
            ttss_kmeans::KMeansConfig cfg_seq;
            cfg_seq.variant = ttss_kmeans::KMeansVariant::Seq;
            cfg_seq.init_method = ttss_kmeans::InitMethod::Forgy;
            cfg_seq.mode = ttss_kmeans::KMeansRunMode::FixedIter;
            cfg_seq.k = k;
            cfg_seq.max_iter = 20U;
            cfg_seq.seed = 42ULL;

            const auto res_seq = ttss_kmeans::run_kmeans_seq(m, cfg_seq);
            check_common_invariants(res_seq, m.n, m.d, k, true, true, path + " seq k=" + std::to_string(k));
            verify_oracle_labels_centroids_sse(m, res_seq, false, path + " seq k=" + std::to_string(k));
            CHECK_MSG(res_seq.iters_done == 20U && !res_seq.converged,
                      path + " seq FixedIter iters_done==20");

            ttss_kmeans::KMeansConfig cfg_simd = cfg_seq;
            cfg_simd.variant = ttss_kmeans::KMeansVariant::SeqSimd;
            const auto res_simd = ttss_kmeans::run_kmeans_seq_simd(m, cfg_simd);
            check_common_invariants(res_simd, m.n, m.d, k, true, true, path + " seq_simd k=" + std::to_string(k));
            verify_oracle_labels_centroids_sse(m, res_simd, false, path + " seq_simd k=" + std::to_string(k));
            CHECK_MSG(res_simd.labels == res_seq.labels,
                      path + " seq_simd labels match seq k=" + std::to_string(k));
            CHECK_MSG(rel_close(res_simd.final_sse, res_seq.final_sse, 1e-11),
                      path + " seq_simd SSE match seq k=" + std::to_string(k));

            verify_omp_fixed_iter_equivalence(m, cfg_seq, res_seq, nullptr, thread_counts,
                                              path + " k=" + std::to_string(k));
        }
    }
}

void test_schedules_and_chunks() {
    const std::vector<std::string> files = {
        "data/sample/susy_sample.bin",
        "data/sample/synthetic_skewed_n2000_d12_k4.bin"
    };
    const std::vector<ttss_kmeans::OmpScheduleKind> schedules = {
        ttss_kmeans::OmpScheduleKind::Static,
        ttss_kmeans::OmpScheduleKind::Dynamic,
        ttss_kmeans::OmpScheduleKind::Guided
    };
    const std::vector<int> chunks = {0, 1, 7, 1024};

    for (const auto& path : files) {
        const bin_io::MatrixData m = bin_io::load_matrix(path);
        ttss_kmeans::KMeansConfig cfg_seq;
        cfg_seq.variant = ttss_kmeans::KMeansVariant::Seq;
        cfg_seq.mode = ttss_kmeans::KMeansRunMode::FixedIter;
        cfg_seq.k = 8ULL;
        cfg_seq.max_iter = 20U;
        cfg_seq.seed = 123ULL;
        const auto res_seq = ttss_kmeans::run_kmeans_seq(m, cfg_seq);

        for (ttss_kmeans::KMeansVariant omp_var : kOmpVariants) {
            for (ttss_kmeans::OmpScheduleKind sched : schedules) {
                for (int chunk : chunks) {
                    ttss_kmeans::KMeansConfig cfg_omp = cfg_seq;
                    cfg_omp.variant = omp_var;
                    cfg_omp.threads = 4;
                    cfg_omp.schedule = sched;
                    cfg_omp.chunk = chunk;

                    const auto res_omp = ttss_kmeans::run_kmeans_omp(m, cfg_omp);
                    const std::string tag = path + " " + std::string(ttss_kmeans::to_string(omp_var)) +
                                            " sched=" + std::to_string(static_cast<int>(sched)) +
                                            " chunk=" + std::to_string(chunk);
                    check_common_invariants(res_omp, m.n, m.d, 8ULL, true, true, tag);
                    verify_oracle_labels_centroids_sse(m, res_omp, false, tag);
                    CHECK_MSG(res_omp.iters_done == 20U && !res_omp.converged, tag + ": iters_done==20");
                    CHECK_MSG(rel_close(res_omp.final_sse, res_seq.final_sse, 1e-6),
                              tag + ": SSE mismatch vs seq");
                }
            }
        }
    }
}

void test_non_power_of_two_dims_and_skewed() {
    // Non-power-of-two N=1003, D=13, K=7 with heavily skewed cluster sizes and threads=5
    constexpr std::uint64_t N = 1003ULL;
    constexpr std::uint64_t D = 13ULL;
    constexpr std::uint64_t K = 7ULL;
    std::vector<double> data(static_cast<std::size_t>(N * D), 0.0);
    for (std::uint64_t i = 0; i < N; ++i) {
        const double cluster_base = (i < 900ULL) ? 0.0 : static_cast<double>((i - 900ULL) % 6ULL + 1ULL) * 20.0;
        for (std::uint64_t j = 0; j < D; ++j) {
            const double jitter = static_cast<double>((i * 17ULL + j * 31ULL) % 97ULL) * 0.01;
            data[static_cast<std::size_t>(i * D + j)] = cluster_base + jitter;
        }
    }
    const auto m = make_matrix(N, D, std::move(data));

    ttss_kmeans::KMeansConfig cfg_seq;
    cfg_seq.variant = ttss_kmeans::KMeansVariant::Seq;
    cfg_seq.mode = ttss_kmeans::KMeansRunMode::FixedIter;
    cfg_seq.k = K;
    cfg_seq.max_iter = 20U;
    cfg_seq.seed = 77ULL;
    const auto res_seq = ttss_kmeans::run_kmeans_seq(m, cfg_seq);

    for (ttss_kmeans::KMeansVariant omp_var : kOmpVariants) {
        ttss_kmeans::KMeansConfig cfg_omp = cfg_seq;
        cfg_omp.variant = omp_var;
        cfg_omp.threads = 5;
        cfg_omp.schedule = ttss_kmeans::OmpScheduleKind::Dynamic;
        cfg_omp.chunk = 13;
        const auto res_omp = ttss_kmeans::run_kmeans_omp(m, cfg_omp);
        const std::string tag = std::string(ttss_kmeans::to_string(omp_var)) + " skewed_1003x13";
        check_common_invariants(res_omp, N, D, K, true, true, tag);
        verify_oracle_labels_centroids_sse(m, res_omp, false, tag);
        CHECK_MSG(rel_close(res_omp.final_sse, res_seq.final_sse, 1e-6),
                  tag + ": SSE matches seq");
    }
}

void test_threads_exceed_n_and_high_dim_and_negative_coords() {
    // 1. N < threads (N=3, K=2, threads=16) + init_parallel=true with Forgy
    {
        const auto m = make_matrix(3ULL, 2ULL, {
            -1000.0, 500.0,
            -998.0, 502.0,
            1000.0, -500.0
        });
        const std::vector<double> init_c = {-1000.0, 500.0, 1000.0, -500.0};

        ttss_kmeans::KMeansConfig cfg_seq;
        cfg_seq.variant = ttss_kmeans::KMeansVariant::Seq;
        cfg_seq.mode = ttss_kmeans::KMeansRunMode::FixedIter;
        cfg_seq.k = 2ULL;
        cfg_seq.max_iter = 5U;
        const auto res_seq = ttss_kmeans::run_kmeans_seq(m, cfg_seq, &init_c);

        for (ttss_kmeans::KMeansVariant omp_var : kOmpVariants) {
            ttss_kmeans::KMeansConfig cfg_omp = cfg_seq;
            cfg_omp.variant = omp_var;
            cfg_omp.init_parallel = true;
            cfg_omp.threads = 16;
            cfg_omp.schedule = ttss_kmeans::OmpScheduleKind::Guided;
            cfg_omp.chunk = 1;
            const auto res_omp = ttss_kmeans::run_kmeans_omp(m, cfg_omp, &init_c);

            const std::string tag = std::string(ttss_kmeans::to_string(omp_var)) + " n_lt_threads_16";
            check_common_invariants(res_omp, 3ULL, 2ULL, 2ULL, true, true, tag);
            verify_oracle_labels_centroids_sse(m, res_omp, false, tag);
            CHECK_MSG(res_omp.labels == res_seq.labels, tag + ": labels match seq");
            CHECK_MSG(rel_close(res_omp.final_sse, res_seq.final_sse, 1e-11),
                      tag + ": SSE matches seq");
        }
    }

    // 2. High-D (D=64), K=5, N=257 with negative and large-magnitude coordinates
    {
        constexpr std::uint64_t N = 257ULL;
        constexpr std::uint64_t D = 64ULL;
        constexpr std::uint64_t K = 5ULL;
        std::vector<double> data(static_cast<std::size_t>(N * D), 0.0);
        for (std::uint64_t i = 0; i < N; ++i) {
            const std::uint64_t grp = i % K;
            const double sign = (grp % 2ULL == 0ULL) ? 1.0 : -1.0;
            const double center = sign * static_cast<double>((grp + 1ULL) * 150ULL);
            for (std::uint64_t j = 0; j < D; ++j) {
                const double offset = static_cast<double>((i * 13ULL + j * 7ULL) % 29ULL) - 14.0;
                data[static_cast<std::size_t>(i * D + j)] = center + offset * 0.25;
            }
        }
        const auto m = make_matrix(N, D, std::move(data));

        ttss_kmeans::KMeansConfig cfg_seq;
        cfg_seq.variant = ttss_kmeans::KMeansVariant::Seq;
        cfg_seq.mode = ttss_kmeans::KMeansRunMode::FixedIter;
        cfg_seq.k = K;
        cfg_seq.max_iter = 20U;
        cfg_seq.seed = 99ULL;
        const auto res_seq = ttss_kmeans::run_kmeans_seq(m, cfg_seq);

        for (ttss_kmeans::KMeansVariant omp_var : kOmpVariants) {
            ttss_kmeans::KMeansConfig cfg_omp = cfg_seq;
            cfg_omp.variant = omp_var;
            cfg_omp.init_parallel = true;
            cfg_omp.threads = 8;
            const auto res_omp = ttss_kmeans::run_kmeans_omp(m, cfg_omp);

            const std::string tag = std::string(ttss_kmeans::to_string(omp_var)) + " high_d_64";
            check_common_invariants(res_omp, N, D, K, true, true, tag);
            verify_oracle_labels_centroids_sse(m, res_omp, false, tag);
            CHECK_MSG(rel_close(res_omp.final_sse, res_seq.final_sse, 1e-6),
                      tag + ": SSE matches seq");
        }
    }
}

void test_bin_slicing_integration() {
    const bin_io::MatrixData sliced =
        bin_io::load_matrix("data/sample/susy_sample.bin", 500ULL, 7ULL);
    CHECK(sliced.n == 500ULL && sliced.d == 7ULL);

    ttss_kmeans::KMeansConfig cfg_seq;
    cfg_seq.variant = ttss_kmeans::KMeansVariant::Seq;
    cfg_seq.mode = ttss_kmeans::KMeansRunMode::FixedIter;
    cfg_seq.k = 6ULL;
    cfg_seq.max_iter = 20U;
    cfg_seq.seed = 42ULL;
    const auto res_seq = ttss_kmeans::run_kmeans_seq(sliced, cfg_seq);

    ttss_kmeans::KMeansConfig cfg_simd = cfg_seq;
    cfg_simd.variant = ttss_kmeans::KMeansVariant::SeqSimd;
    const auto res_simd = ttss_kmeans::run_kmeans_seq_simd(sliced, cfg_simd);
    check_common_invariants(res_simd, 500ULL, 7ULL, 6ULL, true, true, "seq_simd sliced_500x7");
    verify_oracle_labels_centroids_sse(sliced, res_simd, false, "seq_simd sliced_500x7");
    CHECK_MSG(res_simd.labels == res_seq.labels, "seq_simd sliced_500x7: labels match seq");
    CHECK_MSG(rel_close(res_simd.final_sse, res_seq.final_sse, 1e-11),
              "seq_simd sliced_500x7: SSE matches seq");

    for (ttss_kmeans::KMeansVariant omp_var : kOmpVariants) {
        ttss_kmeans::KMeansConfig cfg_omp = cfg_seq;
        cfg_omp.variant = omp_var;
        cfg_omp.threads = 4;
        const auto res_omp = ttss_kmeans::run_kmeans_omp(sliced, cfg_omp);
        const std::string tag = std::string(ttss_kmeans::to_string(omp_var)) + " sliced_500x7";
        check_common_invariants(res_omp, 500ULL, 7ULL, 6ULL, true, true, tag);
        verify_oracle_labels_centroids_sse(sliced, res_omp, false, tag);
        CHECK_MSG(res_omp.iters_done == 20U && !res_omp.converged, tag + ": iters_done==20");
        CHECK_MSG(rel_close(res_omp.final_sse, res_seq.final_sse, 1e-6),
                  tag + ": SSE matches seq");
    }
}

// Lost-update canary for the shared-buffer variants: with x_i = i every partial sum is an
// integer below 2^53, so the result is exact in any summation order and a single lost
// atomic/critical update shows up as a wrong centroid or count.
void test_shared_accum_contention() {
    constexpr std::uint64_t N = 20000ULL;
    std::vector<double> xs(static_cast<std::size_t>(N));
    for (std::uint64_t i = 0; i < N; ++i) {
        xs[static_cast<std::size_t>(i)] = static_cast<double>(i);
    }
    const auto m1 = make_matrix(N, 1ULL, xs);

    long double exact_sse = 0.0L;
    for (std::uint64_t i = 0; i < N; ++i) {
        const long double diff = static_cast<long double>(i) - 9999.5L;
        exact_sse += diff * diff;
    }

    // Skewed K=2: 19990 points near 0 and 10 points near 1e6.
    std::vector<double> xs2 = xs;
    for (std::uint64_t i = 19990ULL; i < N; ++i) {
        xs2[static_cast<std::size_t>(i)] = 1e6 + static_cast<double>(i);
    }
    const auto m2 = make_matrix(N, 1ULL, xs2);
    const std::vector<double> c2 = {0.0, 1e6};

    for (ttss_kmeans::KMeansVariant var :
         {ttss_kmeans::KMeansVariant::OmpCritical, ttss_kmeans::KMeansVariant::OmpAtomic}) {
        for (const auto& sched : std::vector<std::pair<ttss_kmeans::OmpScheduleKind, int>>{
                 {ttss_kmeans::OmpScheduleKind::Static, 0},
                 {ttss_kmeans::OmpScheduleKind::Dynamic, 1}}) {
            const std::string tag = std::string(ttss_kmeans::to_string(var)) + " contention chunk=" +
                                    std::to_string(sched.second);
            ttss_kmeans::KMeansConfig cfg;
            cfg.variant = var;
            cfg.mode = ttss_kmeans::KMeansRunMode::FixedIter;
            cfg.max_iter = 2U;
            cfg.threads = 8;
            cfg.schedule = sched.first;
            cfg.chunk = sched.second;

            cfg.k = 1ULL;
            const auto r1 = ttss_kmeans::run_kmeans_omp(m1, cfg, nullptr);
            CHECK_MSG(r1.centroids.size() == 1U && r1.centroids[0] == 9999.5,
                      tag + ": K=1 centroid is the exact mean");
            CHECK_MSG(r1.history.size() == 2U && r1.history[0].changed_points == N &&
                          r1.history[1].changed_points == 0ULL,
                      tag + ": K=1 changed_points");
            CHECK_MSG(rel_close(r1.final_sse, static_cast<double>(exact_sse), 1e-12),
                      tag + ": K=1 SSE");

            cfg.k = 2ULL;
            const auto r2 = ttss_kmeans::run_kmeans_omp(m2, cfg, &c2);
            CHECK_MSG(r2.centroids.size() == 2U && r2.centroids[0] == 9994.5 &&
                          r2.centroids[1] == 1e6 + 19994.5,
                      tag + ": skewed K=2 centroids are exact group means");
        }
    }
}

class TempFileGuard {
public:
    explicit TempFileGuard(std::filesystem::path p) : path_(std::move(p)) {}
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }
    TempFileGuard(const TempFileGuard&) = delete;
    TempFileGuard& operator=(const TempFileGuard&) = delete;

    std::string str() const { return path_.string(); }

private:
    std::filesystem::path path_;
};

std::filesystem::path unique_temp_path(const std::string& prefix, const std::string& ext) {
    static std::atomic<std::uint64_t> counter{0ULL};
    const std::uint64_t seq = counter.fetch_add(1ULL, std::memory_order_relaxed);
    const auto ticks = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    return std::filesystem::temp_directory_path() /
           (prefix + "_" + std::to_string(ticks) + "_" + std::to_string(seq) + ext);
}

std::vector<std::string> split_csv_line(const std::string& text, char sep) {
    std::vector<std::string> parts;
    std::size_t start = 0U;
    for (std::size_t pos = text.find(sep); pos != std::string::npos; pos = text.find(sep, start)) {
        parts.push_back(text.substr(start, pos - start));
        start = pos + 1U;
    }
    parts.push_back(text.substr(start));
    return parts;
}

bool try_parse_u64_strict(const std::string& s, std::uint64_t& out) {
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s.front()))) {
        return false;
    }
    try {
        std::size_t pos = 0U;
        out = static_cast<std::uint64_t>(std::stoull(s, &pos, 10));
        return pos == s.size();
    } catch (const std::exception&) {
        return false;
    }
}

bool try_parse_double_strict(const std::string& s, double& out) {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s.front())) ||
        std::isspace(static_cast<unsigned char>(s.back()))) {
        return false;
    }
    try {
        std::size_t pos = 0U;
        out = std::stod(s, &pos);
        return pos == s.size() && std::isfinite(out);
    } catch (const std::exception&) {
        return false;
    }
}

void verify_sse_csv_matches_history(const std::string& path,
                                    const std::vector<ttss_kmeans::KMeansIterStat>& history,
                                    const std::string& tag) {
    std::ifstream in(path, std::ios::binary);
    CHECK_MSG(static_cast<bool>(in), tag + ": cannot reopen sse log file");
    if (!in) {
        return;
    }
    const std::string content((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
    CHECK_MSG(content.find('\r') == std::string::npos, tag + ": CR found in sse log");
    CHECK_MSG(!content.empty() && content.back() == '\n', tag + ": missing trailing LF");
    std::vector<std::string> lines = split_csv_line(content, '\n');
    if (!content.empty() && content.back() == '\n' && !lines.empty()) {
        lines.pop_back();
    }
    CHECK_MSG(lines.size() == history.size() + 1U, tag + ": sse log line count mismatch");
    if (lines.empty()) {
        return;
    }
    CHECK_MSG(lines[0] == "iter,sse,changed_points,iter_ms", tag + ": unexpected CSV header");
    const std::size_t rows = std::min(history.size(), lines.size() - 1U);
    for (std::size_t r = 0U; r < rows; ++r) {
        const auto cols = split_csv_line(lines[r + 1U], ',');
        CHECK_MSG(cols.size() == 4U, tag + ": row must have 4 columns");
        if (cols.size() != 4U) {
            continue;
        }
        std::uint64_t iter_v = 0ULL;
        double sse_v = 0.0;
        std::uint64_t chg_v = 0ULL;
        double ms_v = 0.0;
        const bool parsed_ok = try_parse_u64_strict(cols[0], iter_v) &&
                               try_parse_double_strict(cols[1], sse_v) &&
                               try_parse_u64_strict(cols[2], chg_v) &&
                               try_parse_double_strict(cols[3], ms_v);
        CHECK_MSG(parsed_ok, tag + ": invalid numeric CSV field");
        if (!parsed_ok) {
            continue;
        }
        CHECK_MSG(iter_v == history[r].iter, tag + ": iter mismatch in CSV");
        CHECK_MSG(sse_v == history[r].sse, tag + ": sse bitwise round-trip mismatch");
        CHECK_MSG(chg_v == history[r].changed_points, tag + ": changed_points mismatch in CSV");
        CHECK_MSG(ms_v == history[r].iter_ms, tag + ": iter_ms bitwise round-trip mismatch");
    }
}

void test_kmeanspp_integration() {
    // 1. Heavily skewed 4-group dataset in 4D: KMeansPP finds all 4 groups cleanly (both seq and
    //    parallel init), converges in Tol mode, and handles record_sse_history=false.
    {
        constexpr std::uint64_t N = 100ULL;
        constexpr std::uint64_t D = 4ULL;
        constexpr std::uint64_t K = 4ULL;
        std::vector<double> vals(static_cast<std::size_t>(N * D), 0.0);
        for (std::uint64_t i = 0; i < N; ++i) {
            if (i >= 70ULL && i < 80ULL) {
                vals[static_cast<std::size_t>(i * D + 0ULL)] = 1000.0;
            } else if (i >= 80ULL && i < 90ULL) {
                vals[static_cast<std::size_t>(i * D + 1ULL)] = 1000.0;
            } else if (i >= 90ULL) {
                vals[static_cast<std::size_t>(i * D + 2ULL)] = 1000.0;
            }
            vals[static_cast<std::size_t>(i * D + 3ULL)] = static_cast<double>(i % 2ULL);
        }
        // Within each group, dim 3 alternates {0, 1} evenly => per-point sq dist to group mean = 0.25.
        constexpr double kExpectedExactSse = 25.0;
        const auto m_skew4 = make_matrix(N, D, std::move(vals));

        for (const RunnerSpec& spec : make_single_runners()) {
            const bool is_omp =
                (spec.variant != ttss_kmeans::KMeansVariant::Seq &&
                 spec.variant != ttss_kmeans::KMeansVariant::SeqSimd);
            for (bool init_par : {false, true}) {
                if (!is_omp && init_par) {
                    continue;
                }
                for (std::uint64_t seed : {1ULL, 7ULL, 42ULL}) {
                    for (bool record_hist : {true, false}) {
                        ttss_kmeans::KMeansConfig cfg;
                        cfg.variant = spec.variant;
                        cfg.init_method = ttss_kmeans::InitMethod::KMeansPP;
                        cfg.init_parallel = init_par;
                        cfg.mode = ttss_kmeans::KMeansRunMode::Tol;
                        cfg.max_iter = 20U;
                        cfg.tol = 1e-6;
                        cfg.k = K;
                        cfg.seed = seed;
                        cfg.threads = spec.threads;
                        cfg.schedule = ttss_kmeans::OmpScheduleKind::Dynamic;
                        cfg.chunk = 8;
                        cfg.record_sse_history = record_hist;

                        const auto res = spec.fn(m_skew4, cfg, nullptr);
                        const std::string tag = std::string(spec.name) + " kpp_skew4 par=" +
                                                (init_par ? "1" : "0") + " seed=" +
                                                std::to_string(seed) + " hist=" +
                                                (record_hist ? "1" : "0");
                        check_common_invariants(res, N, D, K, record_hist, true, tag);
                        verify_oracle_labels_centroids_sse(m_skew4, res, true, tag);
                        CHECK_MSG(res.converged, tag + ": must converge");
                        CHECK_MSG(rel_close(res.final_sse, kExpectedExactSse, 1e-11),
                                  tag + ": KMeansPP must hit optimal 4-group SSE");
                    }
                }
            }
        }
    }

    // 2. Sample .bin files: KMeansPP (init_parallel=0 & 1) across seq, seq_simd, and all 4 omp_*.
    for (const std::string& path :
         {std::string("data/sample/susy_sample.bin"),
          std::string("data/sample/synthetic_uniform_n2000_d12_k4.bin"),
          std::string("data/sample/synthetic_skewed_n2000_d12_k4.bin")}) {
        const bin_io::MatrixData m = bin_io::load_matrix(path);
        ttss_kmeans::KMeansConfig cfg_seq;
        cfg_seq.variant = ttss_kmeans::KMeansVariant::Seq;
        cfg_seq.init_method = ttss_kmeans::InitMethod::KMeansPP;
        cfg_seq.init_parallel = false;
        cfg_seq.mode = ttss_kmeans::KMeansRunMode::FixedIter;
        cfg_seq.k = 16ULL;
        cfg_seq.max_iter = 10U;
        cfg_seq.seed = 42ULL;

        const auto res_seq = ttss_kmeans::run_kmeans_seq(m, cfg_seq);
        check_common_invariants(res_seq, m.n, m.d, 16ULL, true, true, path + " seq kpp");
        verify_oracle_labels_centroids_sse(m, res_seq, false, path + " seq kpp");

        ttss_kmeans::KMeansConfig cfg_simd = cfg_seq;
        cfg_simd.variant = ttss_kmeans::KMeansVariant::SeqSimd;
        const auto res_simd = ttss_kmeans::run_kmeans_seq_simd(m, cfg_simd);
        check_common_invariants(res_simd, m.n, m.d, 16ULL, true, true, path + " seq_simd kpp");
        verify_oracle_labels_centroids_sse(m, res_simd, false, path + " seq_simd kpp");
        CHECK_MSG(res_simd.labels == res_seq.labels, path + " seq_simd kpp labels match seq");
        CHECK_MSG(rel_close(res_simd.final_sse, res_seq.final_sse, 1e-11),
                  path + " seq_simd kpp SSE match seq");

        for (ttss_kmeans::KMeansVariant omp_var : kOmpVariants) {
            // init_parallel=false: must match seq KMeansPP within 1e-6 (p=1 within 1e-11 + labels).
            for (int p : {1, 4, 8}) {
                ttss_kmeans::KMeansConfig cfg_omp = cfg_seq;
                cfg_omp.variant = omp_var;
                cfg_omp.threads = p;
                const auto res_omp = ttss_kmeans::run_kmeans_omp(m, cfg_omp);
                const std::string tag = path + " " + std::string(ttss_kmeans::to_string(omp_var)) +
                                        " kpp_seqinit p=" + std::to_string(p);
                check_common_invariants(res_omp, m.n, m.d, 16ULL, true, true, tag);
                verify_oracle_labels_centroids_sse(m, res_omp, false, tag);
                CHECK_MSG(rel_close(res_omp.final_sse, res_seq.final_sse, 1e-6),
                          tag + ": SSE diverges from seq KMeansPP");
                if (p == 1) {
                    CHECK_MSG(res_omp.labels == res_seq.labels, tag + ": p=1 labels match seq");
                    CHECK_MSG(rel_close(res_omp.final_sse, res_seq.final_sse, 1e-11),
                              tag + ": p=1 SSE tight match");
                }
            }

            // init_parallel=true: p=1 matches seq; p=4 and p=12 have deterministic KMeansPP init
            // and stay within contract tolerance (< 1e-6) against seq from the same init centroids.
            {
                ttss_kmeans::KMeansConfig cfg_p1 = cfg_seq;
                cfg_p1.variant = omp_var;
                cfg_p1.init_parallel = true;
                cfg_p1.threads = 1;
                const auto res_p1 = ttss_kmeans::run_kmeans_omp(m, cfg_p1);
                const std::string tag1 = path + " " + std::string(ttss_kmeans::to_string(omp_var)) +
                                         " kpp_parinit p=1";
                check_common_invariants(res_p1, m.n, m.d, 16ULL, true, true, tag1);
                verify_oracle_labels_centroids_sse(m, res_p1, false, tag1);
                CHECK_MSG(res_p1.labels == res_seq.labels, tag1 + ": labels match seq");
                CHECK_MSG(rel_close(res_p1.final_sse, res_seq.final_sse, 1e-11),
                          tag1 + ": SSE match seq");

                for (int p : {4, 12}) {
                    ttss_kmeans::KMeansConfig cfg_par = cfg_p1;
                    cfg_par.threads = p;
                    cfg_par.schedule = ttss_kmeans::OmpScheduleKind::Dynamic;
                    cfg_par.chunk = 32;
                    const std::vector<double> init_a = ttss_kmeans::init_centroids(m, cfg_par);
                    const std::vector<double> init_b = ttss_kmeans::init_centroids(m, cfg_par);
                    const auto res_seq_init = ttss_kmeans::run_kmeans_seq(m, cfg_seq, &init_a);
                    const auto res_a = ttss_kmeans::run_kmeans_omp(m, cfg_par);
                    const auto res_b = ttss_kmeans::run_kmeans_omp(m, cfg_par);
                    const std::string tagp = path + " " + std::string(ttss_kmeans::to_string(omp_var)) +
                                             " kpp_parinit p=" + std::to_string(p);
                    check_common_invariants(res_a, m.n, m.d, 16ULL, true, true, tagp);
                    verify_oracle_labels_centroids_sse(m, res_a, false, tagp);
                    check_common_invariants(res_b, m.n, m.d, 16ULL, true, true, tagp + " run_b");
                    verify_oracle_labels_centroids_sse(m, res_b, false, tagp + " run_b");
                    CHECK_MSG(init_a == init_b,
                              tagp + ": parallel init_kmeanspp deterministic for fixed (seed, threads)");
                    CHECK_MSG(rel_close(res_a.final_sse, res_seq_init.final_sse, 1e-6),
                              tagp + ": SSE diverges from seq on same parallel KMeansPP init");
                    CHECK_MSG(rel_close(res_a.final_sse, res_b.final_sse, 1e-6),
                              tagp + ": SSE unstable across dynamic runs");
                }
            }
        }
    }

    // 3. N < threads (Forgy with nullptr and KMeansPP seq/par), plus K=1 & total_dist_sq == 0 fallback.
    {
        const auto m_small = make_matrix(5ULL, 3ULL, {
            0.0, 0.0, 0.0,
            0.1, 0.0, 0.0,
            50.0, 0.0, 0.0,
            0.0, 50.0, 0.0,
            0.0, 0.0, 50.0
        });
        for (ttss_kmeans::KMeansVariant omp_var : kOmpVariants) {
            for (ttss_kmeans::InitMethod init_m :
                 {ttss_kmeans::InitMethod::Forgy, ttss_kmeans::InitMethod::KMeansPP}) {
                ttss_kmeans::KMeansConfig cfg;
                cfg.variant = omp_var;
                cfg.init_method = init_m;
                cfg.init_parallel = true;
                cfg.mode = ttss_kmeans::KMeansRunMode::Tol;
                cfg.k = 3ULL;
                cfg.max_iter = 15U;
                cfg.threads = 12;
                cfg.seed = 9ULL;
                const auto res = ttss_kmeans::run_kmeans_omp(m_small, cfg);
                const std::string tag = std::string(ttss_kmeans::to_string(omp_var)) + " " +
                                        std::string(ttss_kmeans::to_string(init_m)) +
                                        "_n_lt_threads";
                check_common_invariants(res, 5ULL, 3ULL, 3ULL, true, true, tag);
                CHECK_MSG(res.converged, tag + ": m_small must converge");
                const bool exact_fixed_pt =
                    res.converged && !res.history.empty() && res.history.back().changed_points == 0ULL;
                verify_oracle_labels_centroids_sse(m_small, res, exact_fixed_pt, tag);
            }
        }

        const auto m_ident = make_matrix(8ULL, 2ULL, {
            4.5, -2.5, 4.5, -2.5, 4.5, -2.5, 4.5, -2.5,
            4.5, -2.5, 4.5, -2.5, 4.5, -2.5, 4.5, -2.5
        });
        for (ttss_kmeans::KMeansVariant omp_var : kOmpVariants) {
            for (bool init_par : {false, true}) {
                for (std::uint64_t k_val : {1ULL, 4ULL, 8ULL}) {
                    ttss_kmeans::KMeansConfig cfg;
                    cfg.variant = omp_var;
                    cfg.init_method = ttss_kmeans::InitMethod::KMeansPP;
                    cfg.init_parallel = init_par;
                    cfg.mode = ttss_kmeans::KMeansRunMode::Tol;
                    cfg.k = k_val;
                    cfg.max_iter = 10U;
                    cfg.threads = 4;
                    cfg.seed = 11ULL;
                    const auto res = ttss_kmeans::run_kmeans_omp(m_ident, cfg);
                    const std::string tag = std::string(ttss_kmeans::to_string(omp_var)) +
                                            " kpp_zero_weight par=" + (init_par ? "1" : "0") +
                                            " k=" + std::to_string(k_val);
                    check_common_invariants(res, 8ULL, 2ULL, k_val, true, true, tag);
                    verify_oracle_labels_centroids_sse(m_ident, res, true, tag);
                    CHECK_MSG(res.converged && rel_close(res.final_sse, 0.0),
                              tag + ": identical points hit 0 SSE");
                }
            }
        }
    }
}

void test_sse_log_integration() {
    const bin_io::MatrixData m = bin_io::load_matrix("data/sample/susy_sample.bin");

    for (const RunnerSpec& spec : make_single_runners()) {
        for (ttss_kmeans::KMeansRunMode mode :
             {ttss_kmeans::KMeansRunMode::FixedIter, ttss_kmeans::KMeansRunMode::Tol}) {
            ttss_kmeans::KMeansConfig cfg;
            cfg.variant = spec.variant;
            cfg.init_method = ttss_kmeans::InitMethod::KMeansPP;
            cfg.init_parallel = false;
            cfg.mode = mode;
            cfg.k = 8ULL;
            cfg.max_iter = (mode == ttss_kmeans::KMeansRunMode::FixedIter) ? 8U : 50U;
            cfg.tol = 1e-6;
            cfg.seed = 42ULL;
            cfg.threads = spec.threads;
            cfg.schedule = spec.schedule;
            cfg.chunk = spec.chunk;
            cfg.record_sse_history = true;

            const auto res = spec.fn(m, cfg, nullptr);
            const std::string tag =
                std::string(spec.name) + " sse_log_" +
                std::string(ttss_kmeans::to_string(mode));
            check_common_invariants(res, m.n, m.d, 8ULL, true, true, tag);
            if (mode == ttss_kmeans::KMeansRunMode::FixedIter) {
                CHECK_MSG(res.history.size() == 8U, tag + ": FixedIter history length == 8");
            } else {
                CHECK_MSG(!res.history.empty(), tag + ": Tol history must not be empty");
            }
            TempFileGuard tf(unique_temp_path("ttss_kmeans_sselog", ".csv"));
            ttss_kmeans::write_sse_log(tf.str(), res.history);
            verify_sse_csv_matches_history(tf.str(), res.history, tag);
        }
    }

    // Truncate/overwrite, non-finite pre-open validation, and disabled history header-only CSV.
    {
        ttss_kmeans::KMeansConfig cfg;
        cfg.variant = ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd;
        cfg.k = 4ULL;
        cfg.max_iter = 6U;
        cfg.threads = 2;
        const auto res_long = ttss_kmeans::run_kmeans_omp(m, cfg);
        CHECK(res_long.history.size() == 6U);

        cfg.max_iter = 2U;
        const auto res_short = ttss_kmeans::run_kmeans_omp(m, cfg);
        CHECK(res_short.history.size() == 2U);

        TempFileGuard tf(unique_temp_path("ttss_kmeans_sselog_trunc", ".csv"));
        ttss_kmeans::write_sse_log(tf.str(), res_long.history);
        ttss_kmeans::write_sse_log(tf.str(), res_short.history);
        verify_sse_csv_matches_history(tf.str(), res_short.history, "sse_log_overwrite_trunc");

        // Non-finite SSE history must fail before opening/clobbering the existing log file.
        auto bad_hist = res_short.history;
        if (!bad_hist.empty()) {
            bad_hist[0].sse = std::numeric_limits<double>::quiet_NaN();
            bool threw = false;
            try {
                ttss_kmeans::write_sse_log(tf.str(), bad_hist);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            CHECK_MSG(threw, "write_sse_log must throw runtime_error on NaN");
            verify_sse_csv_matches_history(tf.str(), res_short.history,
                                           "sse_log_nan_leaves_existing_intact");
        }

        cfg.record_sse_history = false;
        const auto res_empty = ttss_kmeans::run_kmeans_omp(m, cfg);
        check_common_invariants(res_empty, m.n, m.d, 4ULL, false, true, "sse_log_disabled");
        CHECK(res_empty.history.empty());
        ttss_kmeans::write_sse_log(tf.str(), res_empty.history);
        verify_sse_csv_matches_history(tf.str(), res_empty.history,
                                       "omp_fused_padded_simd empty_history");
    }
}

void test_fixed_iter_and_tol_equivalence() {
    // 1. FixedIter=20 equivalence matrix across p={1,2,4,8,12} at anchor K=32 (both Forgy and
    //    KMeansPP shared centroids): rel_sse_diff < 1e-6 at every iteration and final_sse.
    const std::vector<int> p_levels = {1, 2, 4, 8, 12};
    for (const std::string& path :
         {std::string("data/sample/susy_sample.bin"),
          std::string("data/sample/synthetic_skewed_n2000_d12_k4.bin")}) {
        const bin_io::MatrixData m = bin_io::load_matrix(path);
        for (ttss_kmeans::InitMethod init_m :
             {ttss_kmeans::InitMethod::Forgy, ttss_kmeans::InitMethod::KMeansPP}) {
            ttss_kmeans::KMeansConfig init_cfg;
            init_cfg.variant = ttss_kmeans::KMeansVariant::OmpThreadLocal;
            init_cfg.init_method = init_m;
            init_cfg.init_parallel = (init_m == ttss_kmeans::InitMethod::KMeansPP);
            init_cfg.k = 32ULL;
            init_cfg.seed = 42ULL;
            init_cfg.threads = (init_m == ttss_kmeans::InitMethod::KMeansPP) ? 8 : 1;
            const std::vector<double> shared_c = ttss_kmeans::init_centroids(m, init_cfg);

            ttss_kmeans::KMeansConfig cfg_seq;
            cfg_seq.variant = ttss_kmeans::KMeansVariant::Seq;
            cfg_seq.init_method = init_m;
            cfg_seq.mode = ttss_kmeans::KMeansRunMode::FixedIter;
            cfg_seq.k = 32ULL;
            cfg_seq.max_iter = 20U;
            cfg_seq.seed = 42ULL;
            const auto res_seq = ttss_kmeans::run_kmeans_seq(m, cfg_seq, &shared_c);
            const std::string base_tag =
                path + " " + std::string(ttss_kmeans::to_string(init_m)) + " K=32";
            check_common_invariants(res_seq, m.n, m.d, 32ULL, true, true, base_tag + " seq");
            verify_oracle_labels_centroids_sse(m, res_seq, false, base_tag + " seq");

            ttss_kmeans::KMeansConfig cfg_simd = cfg_seq;
            cfg_simd.variant = ttss_kmeans::KMeansVariant::SeqSimd;
            const auto res_simd = ttss_kmeans::run_kmeans_seq_simd(m, cfg_simd, &shared_c);
            check_common_invariants(res_simd, m.n, m.d, 32ULL, true, true, base_tag + " seq_simd");
            verify_oracle_labels_centroids_sse(m, res_simd, false, base_tag + " seq_simd");
            CHECK_MSG(res_simd.labels == res_seq.labels, base_tag + " seq_simd labels == seq");
            CHECK_MSG(rel_close(res_simd.final_sse, res_seq.final_sse, 1e-11),
                      base_tag + " seq_simd SSE == seq");
            CHECK_MSG(res_simd.history.size() == res_seq.history.size(),
                      base_tag + " seq_simd history length == seq");
            const std::size_t simd_hist_n =
                std::min(res_simd.history.size(), res_seq.history.size());
            for (std::size_t r = 0U; r < simd_hist_n; ++r) {
                CHECK_MSG(rel_close(res_simd.history[r].sse, res_seq.history[r].sse, 1e-11),
                          base_tag + " seq_simd iter SSE == seq at r=" + std::to_string(r + 1U));
            }

            verify_omp_fixed_iter_equivalence(m, cfg_seq, res_seq, &shared_c, p_levels, base_tag);
        }
    }

    // 2. Separated Tol=1e-6 validation (contract §4.2 item 5: allows differing iters_done / border
    //    flips on multi-threaded runs while enforcing convergence & oracle invariants across Seq,
    //    SeqSimd, and all 4 OMP variants for p={1,2,4,8,12}).
    {
        const bin_io::MatrixData m = bin_io::load_matrix("data/sample/susy_sample.bin");

        // Exact-tie Voronoi fixture: in IEEE 754 double, 25.0 + 1e-26 == 25.0, so (5, +-1e-13)
        // are exact ties between (0,0) and (10,0) -> deterministic convergence in 2 iterations.
        const auto m_exact_tie = make_matrix(8ULL, 2ULL, {
            0.0, 0.0,   0.2, 0.0,   -0.2, 0.0,
            5.0, 1e-13, 5.0, -1e-13,
            10.0, 0.0,  9.8, 0.0,   10.2, 0.0
        });
        const std::vector<double> exact_tie_c = {0.0, 0.0, 10.0, 0.0};

        // FP-reduction-sensitive near-tie fixture: cluster 0 includes cancelling +/-8.0 and 14
        // tiny positive offsets; thread reduction order can shift the final ULP of c0 around 0,
        // affecting the boundary point at 10.0 on iter 2 before settling cleanly.
        const auto m_fp_tie = make_matrix(21ULL, 1ULL, {
            8.0,
            1e-15, 1e-15, 1e-15, 1e-15, 1e-15, 1e-15, 1e-15,
            1e-15, 1e-15, 1e-15, 1e-15, 1e-15, 1e-15, 1e-15,
            -8.0,
            10.0,
            20.0, 20.0, 20.0, 20.0
        });
        const std::vector<double> fp_tie_c = {0.0, 20.0};

        auto check_tol_result = [](const bin_io::MatrixData& mat,
                                   const ttss_kmeans::KMeansResult& res,
                                   std::uint64_t k,
                                   const std::string& tag) {
            check_common_invariants(res, mat.n, mat.d, k, true, true, tag);
            CHECK_MSG(res.converged, tag + ": Tol=1e-6 must converge within max_iter");
            const bool fixed_pt =
                res.converged && !res.history.empty() && res.history.back().changed_points == 0ULL;
            verify_oracle_labels_centroids_sse(mat, res, fixed_pt, tag);
        };

        for (ttss_kmeans::InitMethod init_m :
             {ttss_kmeans::InitMethod::Forgy, ttss_kmeans::InitMethod::KMeansPP}) {
            ttss_kmeans::KMeansConfig init_cfg;
            init_cfg.variant = ttss_kmeans::KMeansVariant::OmpThreadLocal;
            init_cfg.init_method = init_m;
            init_cfg.init_parallel = (init_m == ttss_kmeans::InitMethod::KMeansPP);
            init_cfg.k = 16ULL;
            init_cfg.seed = 42ULL;
            init_cfg.threads = (init_m == ttss_kmeans::InitMethod::KMeansPP) ? 4 : 1;
            const std::vector<double> shared_c = ttss_kmeans::init_centroids(m, init_cfg);
            const std::string motor_prefix =
                "tol_motor_" + std::string(ttss_kmeans::to_string(init_m));

            ttss_kmeans::KMeansConfig cfg_seq;
            cfg_seq.variant = ttss_kmeans::KMeansVariant::Seq;
            cfg_seq.init_method = init_m;
            cfg_seq.mode = ttss_kmeans::KMeansRunMode::Tol;
            cfg_seq.k = 16ULL;
            cfg_seq.max_iter = 100U;
            cfg_seq.tol = 1e-6;
            check_tol_result(m, ttss_kmeans::run_kmeans_seq(m, cfg_seq, &shared_c), 16ULL,
                             motor_prefix + " seq");

            ttss_kmeans::KMeansConfig cfg_simd = cfg_seq;
            cfg_simd.variant = ttss_kmeans::KMeansVariant::SeqSimd;
            check_tol_result(m, ttss_kmeans::run_kmeans_seq_simd(m, cfg_simd, &shared_c), 16ULL,
                             motor_prefix + " seq_simd");

            for (ttss_kmeans::KMeansVariant omp_var : kOmpVariants) {
                for (int p : p_levels) {
                    ttss_kmeans::KMeansConfig cfg = cfg_seq;
                    cfg.variant = omp_var;
                    cfg.threads = p;
                    cfg.schedule = ttss_kmeans::OmpScheduleKind::Dynamic;
                    cfg.chunk = 16;
                    check_tol_result(m, ttss_kmeans::run_kmeans_omp(m, cfg, &shared_c), 16ULL,
                                     motor_prefix + " " +
                                         std::string(ttss_kmeans::to_string(omp_var)) +
                                         " p=" + std::to_string(p));
                }
            }
        }

        for (ttss_kmeans::KMeansVariant omp_var : kOmpVariants) {
            for (int p : p_levels) {
                ttss_kmeans::KMeansConfig cfg_t;
                cfg_t.variant = omp_var;
                cfg_t.mode = ttss_kmeans::KMeansRunMode::Tol;
                cfg_t.k = 2ULL;
                cfg_t.max_iter = 20U;
                cfg_t.tol = 1e-6;
                cfg_t.threads = p;
                cfg_t.schedule = ttss_kmeans::OmpScheduleKind::Dynamic;
                cfg_t.chunk = 1;

                const std::string tag_ex =
                    "tol_exact_tie " + std::string(ttss_kmeans::to_string(omp_var)) +
                    " p=" + std::to_string(p);
                const auto res_ex = ttss_kmeans::run_kmeans_omp(m_exact_tie, cfg_t, &exact_tie_c);
                check_tol_result(m_exact_tie, res_ex, 2ULL, tag_ex);
                CHECK_MSG(res_ex.iters_done == 2U, tag_ex + ": exact tie settles in 2 iters");

                const std::string tag_fp =
                    "tol_fp_tie " + std::string(ttss_kmeans::to_string(omp_var)) +
                    " p=" + std::to_string(p);
                check_tol_result(m_fp_tie, ttss_kmeans::run_kmeans_omp(m_fp_tie, cfg_t, &fp_tie_c),
                                 2ULL, tag_fp);
            }
        }
    }

    // 3. Empty-then-recaptured cluster (including N=6 < threads=8 Dynamic chunk=1): c1 is empty on
    //    iter 1 (keeps 4.0) while c2 jumps from 8.0 to 24.25; on iter 2 c1 recaptures point 7.0
    //    and converges cleanly on iter 3 with SSE == 0.
    {
        const auto m_recap = make_matrix(6ULL, 1ULL, {0.0, 0.0, 7.0, 30.0, 30.0, 30.0});
        const std::vector<double> c_recap = {0.0, 4.0, 8.0};
        std::vector<RunnerSpec> recap_runners = make_single_runners();
        for (ttss_kmeans::KMeansVariant omp_var : kOmpVariants) {
            recap_runners.push_back(
                {std::string(ttss_kmeans::to_string(omp_var)), ttss_kmeans::run_kmeans_omp, omp_var,
                 8, ttss_kmeans::OmpScheduleKind::Dynamic, 1});
        }
        for (const RunnerSpec& spec : recap_runners) {
            ttss_kmeans::KMeansConfig cfg;
            cfg.variant = spec.variant;
            cfg.mode = ttss_kmeans::KMeansRunMode::Tol;
            cfg.k = 3ULL;
            cfg.max_iter = 10U;
            cfg.tol = 1e-6;
            cfg.threads = spec.threads;
            cfg.schedule = spec.schedule;
            cfg.chunk = spec.chunk;
            const auto res = spec.fn(m_recap, cfg, &c_recap);
            const std::string tag =
                std::string(spec.name) + " empty_then_recaptured p=" + std::to_string(spec.threads);
            check_common_invariants(res, 6ULL, 1ULL, 3ULL, true, true, tag);
            verify_oracle_labels_centroids_sse(m_recap, res, true, tag);
            CHECK_MSG(res.converged && res.iters_done == 3U, tag + ": converges on iter 3");
            if (res.history.size() >= 2U) {
                CHECK_MSG(res.history[1].changed_points == 1ULL,
                          tag + ": iter 2 recaptures point 7.0 into c1");
            }
            CHECK_MSG(res.labels == std::vector<std::uint64_t>({0ULL, 0ULL, 1ULL, 2ULL, 2ULL, 2ULL}),
                      tag + ": final labels");
            CHECK_MSG(rel_close(res.final_sse, 0.0), tag + ": final SSE == 0");
        }
    }
}

} // namespace

int main() {
    test_init_forgy();

    const std::vector<RunnerSpec> runners = {
        {"seq", ttss_kmeans::run_kmeans_seq, ttss_kmeans::KMeansVariant::Seq,
         1, ttss_kmeans::OmpScheduleKind::Static, 0},
        {"seq_simd", ttss_kmeans::run_kmeans_seq_simd, ttss_kmeans::KMeansVariant::SeqSimd,
         1, ttss_kmeans::OmpScheduleKind::Static, 0},
        {"omp_critical", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpCritical,
         1, ttss_kmeans::OmpScheduleKind::Static, 0},
        {"omp_critical", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpCritical,
         4, ttss_kmeans::OmpScheduleKind::Static, 0},
        {"omp_critical", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpCritical,
         8, ttss_kmeans::OmpScheduleKind::Dynamic, 2},
        {"omp_atomic", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpAtomic,
         1, ttss_kmeans::OmpScheduleKind::Static, 0},
        {"omp_atomic", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpAtomic,
         4, ttss_kmeans::OmpScheduleKind::Static, 0},
        {"omp_atomic", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpAtomic,
         8, ttss_kmeans::OmpScheduleKind::Dynamic, 2},
        {"omp_thread_local", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpThreadLocal,
         1, ttss_kmeans::OmpScheduleKind::Static, 0},
        {"omp_thread_local", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpThreadLocal,
         4, ttss_kmeans::OmpScheduleKind::Static, 0},
        {"omp_thread_local", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpThreadLocal,
         8, ttss_kmeans::OmpScheduleKind::Dynamic, 2},
        {"omp_fused_padded_simd", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd,
         1, ttss_kmeans::OmpScheduleKind::Static, 0},
        {"omp_fused_padded_simd", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd,
         4, ttss_kmeans::OmpScheduleKind::Static, 0},
        {"omp_fused_padded_simd", ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd,
         8, ttss_kmeans::OmpScheduleKind::Dynamic, 2},
    };
    for (const RunnerSpec& spec : runners) {
        verify_runner_contract(spec);
    }

    test_invalid_arguments();
    test_parallel_vs_seq_samples();
    test_schedules_and_chunks();
    test_non_power_of_two_dims_and_skewed();
    test_threads_exceed_n_and_high_dim_and_negative_coords();
    test_bin_slicing_integration();
    test_shared_accum_contention();
    test_kmeanspp_integration();
    test_sse_log_integration();
    test_fixed_iter_and_tol_equivalence();

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_kmeans finished with " << g_failures
                  << " failure(s)\n";
        return 1;
    }
    std::cout << "[PASS] test_kmeans\n";
    return 0;
}
