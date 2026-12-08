// Integration & contract tests for Bài A2 K-means (docs/interface_contract.md §4.2).
// Compiled with -fopenmp; seq and seq_simd objects are linked with isolated compiler flags.
// Covers seq, seq_simd, init_forgy, omp_critical, omp_atomic, omp_thread_local, and
// omp_fused_padded_simd.

#include "common/bin_io.hpp"
#include "kmeans/kmeans_variants.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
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

        if (check_fixed_point_labels) {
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
                break;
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

struct RunnerSpec {
    const char* name;
    RunnerFn fn;
    ttss_kmeans::KMeansVariant variant;
    int threads;
    ttss_kmeans::OmpScheduleKind schedule;
    int chunk;
};

void verify_runner_contract(const RunnerSpec& spec) {
    const std::string tag_base = std::string(spec.name) + " p=" + std::to_string(spec.threads);
    const bool strict_timer =
        (spec.variant != ttss_kmeans::KMeansVariant::Seq &&
         spec.variant != ttss_kmeans::KMeansVariant::SeqSimd);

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
        CHECK_MSG(rel_close(res_tol.history[0].sse, 28.0 / 3.0),
                  tag_base + ": well_sep_tol iter 1 SSE evaluated on c_new");
        CHECK_MSG(res_tol.history[1].changed_points == 0ULL,
                  tag_base + ": well_sep_tol iter 2 changed_points==0");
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

    // 2. Strict tie-breaking (<) + empty cluster preservation
    {
        const auto m = make_matrix(2ULL, 1ULL, {1.0, 1.0});
        const std::vector<double> tie_c = {0.0, 2.0};
        const auto cfg = make_cfg(2ULL, ttss_kmeans::KMeansRunMode::FixedIter, 1U);
        const auto res = spec.fn(m, cfg, &tie_c);
        check_common_invariants(res, 2ULL, 1ULL, 2ULL, true, strict_timer, tag_base + " tie");
        verify_oracle_labels_centroids_sse(m, res, false, tag_base + " tie");
        CHECK_MSG(res.labels == std::vector<std::uint64_t>({0ULL, 0ULL}),
                  tag_base + ": tie selects smallest k=0");
        CHECK_MSG(rel_close(res.centroids[0], 1.0), tag_base + ": cluster 0 updated");
        CHECK_MSG(rel_close(res.centroids[1], 2.0), tag_base + ": empty cluster preserved");
        CHECK_MSG(rel_close(res.final_sse, 0.0), tag_base + ": tie SSE == 0");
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
        CHECK_MSG(rel_close(res.centroids[0], 1.0) && rel_close(res.centroids[1], 2.0),
                  tag_base + ": k1 centroid");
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
        CHECK_MSG(res_stop.history[1].changed_points == 1ULL,
                  tag_base + ": tol rel stop changed_points==1");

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
    }

    // 6. Minimal N=1, D=1, K=1 and duplicate identical points with empty clusters
    {
        const auto m_min = make_matrix(1ULL, 1ULL, {7.5});
        const auto cfg_min = make_cfg(1ULL, ttss_kmeans::KMeansRunMode::Tol, 10U);
        const auto res_min = spec.fn(m_min, cfg_min, nullptr);
        check_common_invariants(res_min, 1ULL, 1ULL, 1ULL, true, strict_timer, tag_base + " min_1x1");
        verify_oracle_labels_centroids_sse(m_min, res_min, true, tag_base + " min_1x1");
        CHECK_MSG(res_min.converged && res_min.iters_done == 2U, tag_base + ": min_1x1 converged");
        CHECK_MSG(rel_close(res_min.centroids[0], 7.5), tag_base + ": min_1x1 centroid");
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
        CHECK_MSG(rel_close(res_dup.centroids[2], 9.0) && rel_close(res_dup.centroids[5], 2.0),
                  tag_base + ": dup_pts empty centroids preserved");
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
        CHECK_MSG(res_mid.history[1].changed_points == 2ULL,
                  tag_base + ": mid_empty iter 2 moves p4 and p5 out of c1");
        CHECK_MSG(rel_close(res_mid.centroids[2], 2.0) && rel_close(res_mid.centroids[3], 6.5),
                  tag_base + ": mid_empty preserved iter-1 centroid (2.0, 6.5)");
    }
}

void test_invalid_arguments() {
    const auto m = make_matrix(3ULL, 2ULL, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});

    auto check_bad_cfg = [&](const char* label, auto mutator) {
        for (const auto& pair : std::vector<std::pair<RunnerFn, ttss_kmeans::KMeansVariant>>{
                 {ttss_kmeans::run_kmeans_seq, ttss_kmeans::KMeansVariant::Seq},
                 {ttss_kmeans::run_kmeans_seq_simd, ttss_kmeans::KMeansVariant::SeqSimd},
                 {ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpCritical},
                 {ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpAtomic},
                 {ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpThreadLocal},
                 {ttss_kmeans::run_kmeans_omp, ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd}}) {
            ttss_kmeans::KMeansConfig cfg;
            cfg.variant = pair.second;
            cfg.k = 2ULL;
            mutator(cfg);
            expect_invalid_arg([&]() { (void)pair.first(m, cfg, nullptr); }, label);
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

    // Empty/mismatched matrix
    for (ttss_kmeans::KMeansVariant omp_var :
         {ttss_kmeans::KMeansVariant::OmpCritical,
          ttss_kmeans::KMeansVariant::OmpAtomic,
          ttss_kmeans::KMeansVariant::OmpThreadLocal,
          ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd}) {
        const auto m_n0 = make_matrix(0ULL, 2ULL, {});
        const auto m_d0 = make_matrix(2ULL, 0ULL, {});
        const auto m_bad_sz = make_matrix(3ULL, 2ULL, {1.0, 2.0});
        ttss_kmeans::KMeansConfig cfg;
        cfg.variant = omp_var;
        cfg.k = 1ULL;
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_omp(m_n0, cfg); }, "n=0");
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_omp(m_d0, cfg); }, "d=0");
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_omp(m_bad_sz, cfg); }, "data size mismatch");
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

        cfg.variant = ttss_kmeans::KMeansVariant::Seq;
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_omp(m, cfg); }, "omp <- seq");
        cfg.variant = ttss_kmeans::KMeansVariant::SeqSimd;
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_omp(m, cfg); }, "omp <- seq_simd");
        cfg.variant = ttss_kmeans::KMeansVariant::Mpi;
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_omp(m, cfg); }, "omp <- mpi");
    }

    // Explicit initial_centroids validation
    for (ttss_kmeans::KMeansVariant omp_var :
         {ttss_kmeans::KMeansVariant::OmpCritical,
          ttss_kmeans::KMeansVariant::OmpAtomic,
          ttss_kmeans::KMeansVariant::OmpThreadLocal,
          ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd}) {
        ttss_kmeans::KMeansConfig cfg;
        cfg.variant = omp_var;
        cfg.k = 2ULL;
        cfg.threads = 2;
        const std::vector<double> bad_len = {1.0, 2.0};
        const std::vector<double> nan_c = {1.0, std::numeric_limits<double>::quiet_NaN(), 3.0, 4.0};
        const std::vector<double> inf_c = {1.0, 2.0, std::numeric_limits<double>::infinity(), 4.0};
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_omp(m, cfg, &bad_len); }, "bad init len");
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_omp(m, cfg, &nan_c); }, "NaN init");
        expect_invalid_arg([&]() { (void)ttss_kmeans::run_kmeans_omp(m, cfg, &inf_c); }, "Inf init");
    }

    // KMeansPP without explicit initial_centroids runs init_kmeanspp (sequential and parallel);
    // explicit initial_centroids with InitMethod::KMeansPP must still work.
    for (ttss_kmeans::KMeansVariant omp_var :
         {ttss_kmeans::KMeansVariant::OmpCritical,
          ttss_kmeans::KMeansVariant::OmpAtomic,
          ttss_kmeans::KMeansVariant::OmpThreadLocal,
          ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd}) {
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

void test_parallel_vs_seq_samples() {
    const std::vector<std::string> sample_files = {
        "data/sample/motor_sample.bin",
        "data/sample/synthetic_uniform_n2000_d12_k4.bin",
        "data/sample/synthetic_skewed_n2000_d12_k4.bin"
    };
    const std::vector<std::uint64_t> ks = {4ULL, 16ULL};
    const std::vector<int> thread_counts = {1, 2, 4, 8, 12};

    for (const auto& path : sample_files) {
        const bin_io::MatrixData m = bin_io::load_matrix(path);
        CHECK(m.n == 2000ULL && m.d == 12ULL);

        for (std::uint64_t k : ks) {
            ttss_kmeans::KMeansConfig cfg_seq;
            cfg_seq.variant = ttss_kmeans::KMeansVariant::Seq;
            cfg_seq.init_method = ttss_kmeans::InitMethod::Forgy;
            cfg_seq.mode = ttss_kmeans::KMeansRunMode::FixedIter;
            cfg_seq.k = k;
            cfg_seq.max_iter = 20U;
            cfg_seq.seed = 42ULL;

            const auto res_seq = ttss_kmeans::run_kmeans_seq(m, cfg_seq);
            check_common_invariants(res_seq, m.n, m.d, k, true, false, path + " seq k=" + std::to_string(k));
            verify_oracle_labels_centroids_sse(m, res_seq, false, path + " seq k=" + std::to_string(k));
            CHECK_MSG(res_seq.iters_done == 20U && !res_seq.converged,
                      path + " seq FixedIter iters_done==20");

            ttss_kmeans::KMeansConfig cfg_simd = cfg_seq;
            cfg_simd.variant = ttss_kmeans::KMeansVariant::SeqSimd;
            const auto res_simd = ttss_kmeans::run_kmeans_seq_simd(m, cfg_simd);
            check_common_invariants(res_simd, m.n, m.d, k, true, false, path + " seq_simd k=" + std::to_string(k));
            verify_oracle_labels_centroids_sse(m, res_simd, false, path + " seq_simd k=" + std::to_string(k));
            CHECK_MSG(res_simd.labels == res_seq.labels,
                      path + " seq_simd labels match seq k=" + std::to_string(k));
            CHECK_MSG(rel_close(res_simd.final_sse, res_seq.final_sse, 1e-11),
                      path + " seq_simd SSE match seq k=" + std::to_string(k));

            for (ttss_kmeans::KMeansVariant omp_var :
                 {ttss_kmeans::KMeansVariant::OmpCritical,
                  ttss_kmeans::KMeansVariant::OmpAtomic,
                  ttss_kmeans::KMeansVariant::OmpThreadLocal,
                  ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd}) {
                for (int p : thread_counts) {
                    ttss_kmeans::KMeansConfig cfg_omp = cfg_seq;
                    cfg_omp.variant = omp_var;
                    cfg_omp.threads = p;
                    const auto res_omp = ttss_kmeans::run_kmeans_omp(m, cfg_omp);
                    const std::string tag = path + " " + std::string(ttss_kmeans::to_string(omp_var)) +
                                            " k=" + std::to_string(k) + " p=" + std::to_string(p);
                    check_common_invariants(res_omp, m.n, m.d, k, true, true, tag);
                    verify_oracle_labels_centroids_sse(m, res_omp, false, tag);
                    CHECK_MSG(res_omp.iters_done == 20U && !res_omp.converged,
                              tag + ": FixedIter iters_done==20");
                    // Parallel equivalence threshold: |SSE_par - SSE_seq| / max(1.0, SSE_seq) < 1e-6
                    CHECK_MSG(rel_close(res_omp.final_sse, res_seq.final_sse, 1e-6),
                              tag + ": SSE diverges from seq");
                    if (p == 1) {
                        CHECK_MSG(res_omp.labels == res_seq.labels, tag + ": p=1 labels match seq");
                        CHECK_MSG(rel_close(res_omp.final_sse, res_seq.final_sse, 1e-11),
                                  tag + ": p=1 SSE tight match");
                    }
                }
            }
        }
    }
}

void test_schedules_and_chunks() {
    const std::vector<std::string> files = {
        "data/sample/motor_sample.bin",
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

        for (ttss_kmeans::KMeansVariant omp_var :
             {ttss_kmeans::KMeansVariant::OmpCritical,
              ttss_kmeans::KMeansVariant::OmpAtomic,
              ttss_kmeans::KMeansVariant::OmpThreadLocal,
              ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd}) {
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

    for (ttss_kmeans::KMeansVariant omp_var :
         {ttss_kmeans::KMeansVariant::OmpCritical,
          ttss_kmeans::KMeansVariant::OmpAtomic,
          ttss_kmeans::KMeansVariant::OmpThreadLocal,
          ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd}) {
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

        for (ttss_kmeans::KMeansVariant omp_var :
             {ttss_kmeans::KMeansVariant::OmpCritical,
              ttss_kmeans::KMeansVariant::OmpAtomic,
              ttss_kmeans::KMeansVariant::OmpThreadLocal,
              ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd}) {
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

        for (ttss_kmeans::KMeansVariant omp_var :
             {ttss_kmeans::KMeansVariant::OmpCritical,
              ttss_kmeans::KMeansVariant::OmpAtomic,
              ttss_kmeans::KMeansVariant::OmpThreadLocal,
              ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd}) {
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
        bin_io::load_matrix("data/sample/motor_sample.bin", 500ULL, 7ULL);
    CHECK(sliced.n == 500ULL && sliced.d == 7ULL);

    ttss_kmeans::KMeansConfig cfg_seq;
    cfg_seq.variant = ttss_kmeans::KMeansVariant::Seq;
    cfg_seq.mode = ttss_kmeans::KMeansRunMode::FixedIter;
    cfg_seq.k = 6ULL;
    cfg_seq.max_iter = 20U;
    cfg_seq.seed = 42ULL;
    const auto res_seq = ttss_kmeans::run_kmeans_seq(sliced, cfg_seq);

    for (ttss_kmeans::KMeansVariant omp_var :
         {ttss_kmeans::KMeansVariant::OmpCritical,
          ttss_kmeans::KMeansVariant::OmpAtomic,
          ttss_kmeans::KMeansVariant::OmpThreadLocal,
          ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd}) {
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

    // TODO(duong): Extend runners & add KMeansPP / --sse-log tests when available.

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_kmeans finished with " << g_failures
                  << " failure(s)\n";
        return 1;
    }
    std::cout << "[PASS] test_kmeans\n";
    return 0;
}
