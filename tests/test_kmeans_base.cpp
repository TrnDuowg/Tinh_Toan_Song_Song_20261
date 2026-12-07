#include "common/bin_io.hpp"
#include "kmeans/kmeans_variants.hpp"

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

void test_init_forgy() {
    constexpr std::uint64_t N = 20ULL;
    constexpr std::uint64_t D = 3ULL;
    std::vector<double> data(static_cast<std::size_t>(N * D), 0.0);
    for (std::uint64_t i = 0; i < N; ++i) {
        data[static_cast<std::size_t>(i * D + 0ULL)] = static_cast<double>(i);
        data[static_cast<std::size_t>(i * D + 1ULL)] = static_cast<double>(i * 10ULL + 1ULL);
        data[static_cast<std::size_t>(i * D + 2ULL)] = -static_cast<double>(i);
    }

    // Distinctness, exact source rows, and determinism for seed=42
    const auto c1 = ttss_kmeans::init_forgy(data.data(), N, D, 5ULL, 42ULL);
    const auto c2 = ttss_kmeans::init_forgy(data.data(), N, D, 5ULL, 42ULL);
    CHECK(c1.size() == 5ULL * D);
    CHECK(c1 == c2);

    std::set<std::uint64_t> picked_ids;
    for (std::uint64_t k = 0; k < 5ULL; ++k) {
        const double x0 = c1[static_cast<std::size_t>(k * D)];
        const auto id = static_cast<std::uint64_t>(x0);
        CHECK(id < N);
        CHECK(c1[static_cast<std::size_t>(k * D + 1ULL)] ==
              static_cast<double>(id * 10ULL + 1ULL));
        CHECK(c1[static_cast<std::size_t>(k * D + 2ULL)] ==
              -static_cast<double>(id));
        CHECK(picked_ids.insert(id).second);
    }

    const auto c3 = ttss_kmeans::init_forgy(data.data(), N, D, 5ULL, 99ULL);
    CHECK(c3 != c1);

    // K == 1 and K == N boundary cases
    const auto k1 = ttss_kmeans::init_forgy(data.data(), N, D, 1ULL, 7ULL);
    CHECK(k1.size() == D);
    const auto k1_id = static_cast<std::uint64_t>(k1[0]);
    CHECK(k1_id < N);

    const auto kn = ttss_kmeans::init_forgy(data.data(), N, D, N, 7ULL);
    CHECK(kn.size() == N * D);
    std::set<std::uint64_t> all_ids;
    for (std::uint64_t k = 0; k < N; ++k) {
        const auto id = static_cast<std::uint64_t>(kn[static_cast<std::size_t>(k * D)]);
        CHECK(id < N);
        CHECK(all_ids.insert(id).second);
    }
    CHECK(all_ids.size() == N);

    // Invalid parameters
    expect_invalid_arg([&]() { (void)ttss_kmeans::init_forgy(nullptr, N, D, 2ULL, 1ULL); }, "forgy nullptr");
    expect_invalid_arg([&]() { (void)ttss_kmeans::init_forgy(data.data(), 0ULL, D, 1ULL, 1ULL); }, "forgy n=0");
    expect_invalid_arg([&]() { (void)ttss_kmeans::init_forgy(data.data(), N, 0ULL, 1ULL, 1ULL); }, "forgy d=0");
    expect_invalid_arg([&]() { (void)ttss_kmeans::init_forgy(data.data(), N, D, 0ULL, 1ULL); }, "forgy k=0");
    expect_invalid_arg([&]() { (void)ttss_kmeans::init_forgy(data.data(), N, D, N + 1ULL, 1ULL); }, "forgy k>n");
}

template <typename RunnerFn>
void verify_kmeans_runner_contract(RunnerFn runner,
                                   ttss_kmeans::KMeansVariant variant) {
    // 1. Well-separated 2D clusters + FixedIter vs Tol
    {
        const auto m = make_matrix(6ULL, 2ULL, {
            0.0, 0.0,
            2.0, 0.0,
            1.0, 2.0,
            100.0, 100.0,
            102.0, 100.0,
            101.0, 102.0
        });
        const std::vector<double> init_c = {
            0.0, 0.0,
            100.0, 100.0
        };

        ttss_kmeans::KMeansConfig cfg_tol;
        cfg_tol.variant = variant;
        cfg_tol.mode = ttss_kmeans::KMeansRunMode::Tol;
        cfg_tol.k = 2ULL;
        cfg_tol.max_iter = 20U;
        cfg_tol.tol = 1e-6;
        const auto res_tol = runner(m, cfg_tol, &init_c);

        CHECK(res_tol.n == 6ULL && res_tol.d == 2ULL && res_tol.k == 2ULL);
        CHECK(res_tol.converged == true);
        CHECK(res_tol.iters_done == 2U);
        CHECK(res_tol.labels == std::vector<std::uint64_t>({0, 0, 0, 1, 1, 1}));
        CHECK(res_tol.history.size() == 2U);
        CHECK(res_tol.history[0].iter == 1U && res_tol.history[0].changed_points == 6ULL);
        CHECK(res_tol.history[1].iter == 2U && res_tol.history[1].changed_points == 0ULL);
        // Analytical centroids: (1, 2/3) and (101, 100 + 2/3); per-cluster SSE = 2 + 8/3 = 14/3; total = 28/3
        CHECK(rel_close(res_tol.final_sse, 28.0 / 3.0));
        CHECK(res_tol.t_comm_ms == 0.0);
        CHECK(res_tol.t_compute_ms >= res_tol.t_assign_ms + res_tol.t_update_ms);
        CHECK(res_tol.peak_rss_bytes > 0ULL);

        // FixedIter must NOT stop early
        ttss_kmeans::KMeansConfig cfg_fix = cfg_tol;
        cfg_fix.mode = ttss_kmeans::KMeansRunMode::FixedIter;
        cfg_fix.max_iter = 10U;
        const auto res_fix = runner(m, cfg_fix, &init_c);
        CHECK(res_fix.converged == false);
        CHECK(res_fix.iters_done == 10U);
        CHECK(res_fix.history.size() == 10U);
        CHECK(rel_close(res_fix.final_sse, 28.0 / 3.0));

        // record_sse_history == false leaves history empty
        ttss_kmeans::KMeansConfig cfg_nolog = cfg_fix;
        cfg_nolog.record_sse_history = false;
        const auto res_nolog = runner(m, cfg_nolog, &init_c);
        CHECK(res_nolog.history.empty());
        CHECK(res_nolog.iters_done == 10U);
    }

    // 2. Strict tie-breaking: equidistant points select smallest cluster index k
    {
        const auto m2 = make_matrix(2ULL, 1ULL, {1.0, 1.0});
        const std::vector<double> tie_c = {0.0, 2.0};
        ttss_kmeans::KMeansConfig cfg;
        cfg.variant = variant;
        cfg.mode = ttss_kmeans::KMeansRunMode::FixedIter;
        cfg.k = 2ULL;
        cfg.max_iter = 1U;
        const auto res = runner(m2, cfg, &tie_c);
        CHECK(res.labels == std::vector<std::uint64_t>({0ULL, 0ULL}));
        // Empty cluster k=1 must preserve its old centroid (2.0), NOT become NaN or 0.0!
        CHECK(std::isfinite(res.centroids[0]) && std::isfinite(res.centroids[1]));
        CHECK(rel_close(res.centroids[0], 1.0));
        CHECK(rel_close(res.centroids[1], 2.0));
        CHECK(rel_close(res.final_sse, 0.0));
    }

    // 3. K == 1 boundary: iter=1 changed_points MUST be N
    {
        const auto m = make_matrix(4ULL, 2ULL, {
            0.0, 0.0,
            2.0, 0.0,
            0.0, 4.0,
            2.0, 4.0
        });
        ttss_kmeans::KMeansConfig cfg;
        cfg.variant = variant;
        cfg.init_method = ttss_kmeans::InitMethod::Forgy;
        cfg.mode = ttss_kmeans::KMeansRunMode::Tol;
        cfg.k = 1ULL;
        cfg.max_iter = 20U;
        cfg.seed = 42ULL;
        const auto res = runner(m, cfg, nullptr);
        CHECK(res.history.size() == 2U);
        CHECK(res.history[0].changed_points == 4ULL);
        CHECK(res.history[1].changed_points == 0ULL);
        CHECK(res.converged == true);
        CHECK(rel_close(res.centroids[0], 1.0));
        CHECK(rel_close(res.centroids[1], 2.0));
        // sum of squared distances from (1,2): 4 * (1 + 4) = 20
        CHECK(rel_close(res.final_sse, 20.0));
    }

    // 4. K == N boundary: zero SSE
    {
        const auto m = make_matrix(4ULL, 2ULL, {
            0.0, 0.0,
            10.0, 0.0,
            0.0, 10.0,
            10.0, 10.0
        });
        ttss_kmeans::KMeansConfig cfg;
        cfg.variant = variant;
        cfg.init_method = ttss_kmeans::InitMethod::Forgy;
        cfg.mode = ttss_kmeans::KMeansRunMode::FixedIter;
        cfg.k = 4ULL;
        cfg.max_iter = 3U;
        cfg.seed = 42ULL;
        const auto res = runner(m, cfg, nullptr);
        CHECK(res.iters_done == 3U && !res.converged);
        CHECK(rel_close(res.final_sse, 0.0));
    }

    // 5. Tol hitting max_iter=1 before iter>=2 must return converged=false when points changed
    {
        const auto m = make_matrix(3ULL, 1ULL, {0.0, 1.0, 10.0});
        const std::vector<double> init_c = {0.0, 10.0};
        ttss_kmeans::KMeansConfig cfg;
        cfg.variant = variant;
        cfg.mode = ttss_kmeans::KMeansRunMode::Tol;
        cfg.k = 2ULL;
        cfg.max_iter = 1U;
        const auto res = runner(m, cfg, &init_c);
        CHECK(res.iters_done == 1U);
        CHECK(res.history[0].changed_points == 3ULL);
        CHECK(res.converged == false);
    }

    // 5b. Tol stopping via relative SSE drop <= cfg.tol while changed_points > 0
    {
        // vs init {(0,0), (10,0)}: iter 1 yields curr_sse1 = 5095.768 and c = {(-0.22,0), (8.1,0)};
        // iter 2 flips (4.9,0) -> k=1 (changed_points=1) with curr_sse2 = 5070.68 (rel_diff ~= 0.004923).
        const auto m = make_matrix(8ULL, 2ULL, {
            0.0, -50.0,
            0.0, 50.0,
            -3.0, 0.0,
            -3.0, 0.0,
            4.9, 0.0,
            5.1, 0.0,
            5.1, 0.0,
            14.1, 0.0
        });
        const std::vector<double> init_c = {0.0, 0.0, 10.0, 0.0};
        ttss_kmeans::KMeansConfig cfg_stop;
        cfg_stop.variant = variant;
        cfg_stop.mode = ttss_kmeans::KMeansRunMode::Tol;
        cfg_stop.k = 2ULL;
        cfg_stop.max_iter = 10U;
        cfg_stop.tol = 0.01;
        const auto res_stop = runner(m, cfg_stop, &init_c);
        CHECK(res_stop.converged == true);
        CHECK(res_stop.iters_done == 2U);
        CHECK(res_stop.history.size() == 2U);
        CHECK(res_stop.history[1].changed_points == 1ULL);

        ttss_kmeans::KMeansConfig cfg_cont = cfg_stop;
        cfg_cont.tol = 0.001;
        const auto res_cont = runner(m, cfg_cont, &init_c);
        CHECK(res_cont.converged == true);
        CHECK(res_cont.iters_done == 3U);
        CHECK(res_cont.history[2].changed_points == 0ULL);
    }

    // 5c. N == 1, D == 1, K == 1 minimal matrix boundary
    {
        const auto m1 = make_matrix(1ULL, 1ULL, {7.5});
        ttss_kmeans::KMeansConfig cfg;
        cfg.variant = variant;
        cfg.init_method = ttss_kmeans::InitMethod::Forgy;
        cfg.mode = ttss_kmeans::KMeansRunMode::Tol;
        cfg.k = 1ULL;
        cfg.max_iter = 10U;
        cfg.seed = 7ULL;
        const auto res = runner(m1, cfg, nullptr);
        CHECK(res.converged == true);
        CHECK(res.iters_done == 2U);
        CHECK(res.history[0].changed_points == 1ULL);
        CHECK(res.history[1].changed_points == 0ULL);
        CHECK(res.labels == std::vector<std::uint64_t>({0ULL}));
        CHECK(rel_close(res.centroids[0], 7.5));
        CHECK(rel_close(res.final_sse, 0.0));
    }

    // 6. Invalid argument rejections
    {
        const auto m = make_matrix(3ULL, 2ULL, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
        ttss_kmeans::KMeansConfig bad_threads;
        bad_threads.variant = variant;
        bad_threads.k = 2ULL;
        bad_threads.threads = 2;
        expect_invalid_arg([&]() { (void)runner(m, bad_threads, nullptr); }, "seq threads != 1");

        ttss_kmeans::KMeansConfig wrong_var;
        wrong_var.variant = ttss_kmeans::KMeansVariant::OmpThreadLocal;
        wrong_var.k = 2ULL;
        expect_invalid_arg([&]() { (void)runner(m, wrong_var, nullptr); }, "wrong variant");

        ttss_kmeans::KMeansConfig ok_cfg;
        ok_cfg.variant = variant;
        ok_cfg.k = 2ULL;
        const std::vector<double> bad_len = {1.0, 2.0};
        expect_invalid_arg([&]() { (void)runner(m, ok_cfg, &bad_len); }, "wrong initial_centroids len");

        const std::vector<double> nan_c = {
            1.0, std::numeric_limits<double>::quiet_NaN(), 3.0, 4.0
        };
        expect_invalid_arg([&]() { (void)runner(m, ok_cfg, &nan_c); }, "NaN in initial_centroids");

        ttss_kmeans::KMeansConfig kpp_cfg = ok_cfg;
        kpp_cfg.init_method = ttss_kmeans::InitMethod::KMeansPP;
        expect_invalid_arg([&]() { (void)runner(m, kpp_cfg, nullptr); },
                           "KMeansPP without init_kmeanspp or explicit centroids");
    }
}

void test_seq_vs_simd_on_pr7_samples() {
    const std::vector<std::string> sample_files = {
        "data/sample/motor_sample.bin",
        "data/sample/synthetic_uniform_n2000_d12_k4.bin",
        "data/sample/synthetic_skewed_n2000_d12_k4.bin"
    };

    for (const auto& path : sample_files) {
        const bin_io::MatrixData m = bin_io::load_matrix(path);
        CHECK(m.n == 2000ULL && m.d == 12ULL);

        ttss_kmeans::KMeansConfig cfg_seq;
        cfg_seq.variant = ttss_kmeans::KMeansVariant::Seq;
        cfg_seq.init_method = ttss_kmeans::InitMethod::Forgy;
        cfg_seq.mode = ttss_kmeans::KMeansRunMode::FixedIter;
        cfg_seq.k = 4ULL;
        cfg_seq.max_iter = 20U;
        cfg_seq.seed = 42ULL;

        ttss_kmeans::KMeansConfig cfg_simd = cfg_seq;
        cfg_simd.variant = ttss_kmeans::KMeansVariant::SeqSimd;

        const auto res_seq = ttss_kmeans::run_kmeans_seq(m, cfg_seq);
        const auto res_simd = ttss_kmeans::run_kmeans_seq_simd(m, cfg_simd);

        CHECK(res_seq.iters_done == 20U && res_simd.iters_done == 20U);
        CHECK(res_seq.labels == res_simd.labels);
        CHECK(rel_close(res_simd.final_sse, res_seq.final_sse, 1e-11));
        CHECK(res_seq.t_init_ms >= 0.0 && res_simd.t_init_ms >= 0.0);
        CHECK(res_seq.t_compute_ms >= 0.0 && res_simd.t_compute_ms >= 0.0);
        CHECK(res_seq.t_comm_ms == 0.0 && res_simd.t_comm_ms == 0.0);
        CHECK(rel_close(res_seq.t_total_ms,
                        res_seq.t_io_ms + res_seq.t_init_ms + res_seq.t_compute_ms, 1e-12));
        CHECK(rel_close(res_simd.t_total_ms,
                        res_simd.t_io_ms + res_simd.t_init_ms + res_simd.t_compute_ms, 1e-12));
        CHECK(rel_close(res_seq.ms_per_iter,
                        res_seq.t_compute_ms / static_cast<double>(res_seq.iters_done), 1e-12));
        CHECK(rel_close(res_simd.ms_per_iter,
                        res_simd.t_compute_ms / static_cast<double>(res_simd.iters_done), 1e-12));
        CHECK(res_seq.peak_rss_bytes > 0ULL && res_simd.peak_rss_bytes > 0ULL);
    }
}

} // namespace

int main() {
    test_init_forgy();
    verify_kmeans_runner_contract(ttss_kmeans::run_kmeans_seq,
                                  ttss_kmeans::KMeansVariant::Seq);
    verify_kmeans_runner_contract(ttss_kmeans::run_kmeans_seq_simd,
                                  ttss_kmeans::KMeansVariant::SeqSimd);
    test_seq_vs_simd_on_pr7_samples();

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_kmeans_base finished with " << g_failures
                  << " failure(s)\n";
        return 1;
    }
    std::cout << "[PASS] test_kmeans_base\n";
    return 0;
}
