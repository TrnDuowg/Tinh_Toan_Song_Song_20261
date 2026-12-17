#include "common/bin_io.hpp"
#include "kmeans/kmeans_variants.hpp"
#include "kmeans/sse_log.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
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

// Every row of c (k x d) is finite and an exact copy of some data row; returns the matched row ids
// (first match), so callers on duplicate-free data can also check pairwise distinctness.
std::vector<std::uint64_t> match_rows(const std::vector<double>& c,
                                      const std::vector<double>& data,
                                      std::uint64_t n,
                                      std::uint64_t d,
                                      std::uint64_t k,
                                      const std::string& tag) {
    std::vector<std::uint64_t> ids;
    if (c.size() != static_cast<std::size_t>(k * d)) {
        fail_msg("c.size() == k * d", __LINE__, tag);
        return ids;
    }
    for (std::uint64_t r = 0; r < k; ++r) {
        const double* row = c.data() + static_cast<std::size_t>(r * d);
        bool found = false;
        for (std::uint64_t i = 0; i < n && !found; ++i) {
            const double* src = data.data() + static_cast<std::size_t>(i * d);
            if (std::equal(row, row + d, src) && std::isfinite(row[0])) {
                ids.push_back(i);
                found = true;
            }
        }
        if (!found) {
            fail_msg("centroid row copied from data", __LINE__, tag);
        }
    }
    return ids;
}

std::vector<double> kpp_seq(const std::vector<double>& data,
                            std::uint64_t n,
                            std::uint64_t d,
                            std::uint64_t k,
                            std::uint64_t seed) {
    return ttss_kmeans::init_kmeanspp(data.data(), n, d, k, seed, false, 1,
                                      ttss_kmeans::OmpScheduleKind::Static, 0);
}

void test_init_kmeanspp_seq() {
    const std::vector<double> two_groups = {
        0.0, 0.0,   0.0, 1.0,   1.0, 0.0,
        100.0, 100.0,   100.0, 101.0,   101.0, 100.0
    };

    // two_groups: K-means++ must seed one centroid in each far-apart group.
    for (std::uint64_t seed = 1; seed <= 20; ++seed) {
        const std::string tag = "kpp two_groups seed=" + std::to_string(seed);
        const auto c = kpp_seq(two_groups, 6ULL, 2ULL, 2ULL, seed);
        const auto ids = match_rows(c, two_groups, 6ULL, 2ULL, 2ULL, tag);
        if (c.size() == 4U) {
            CHECK(std::min(c[0], c[2]) < 50.0);
            CHECK(std::max(c[0], c[2]) > 50.0);
        }
        CHECK(ids.size() == 2U && ids[0] != ids[1]);
    }

    // deterministic for a fixed seed
    CHECK(kpp_seq(two_groups, 6ULL, 2ULL, 2ULL, 7ULL) == kpp_seq(two_groups, 6ULL, 2ULL, 2ULL, 7ULL));

    // k1
    const auto k1 = kpp_seq(two_groups, 6ULL, 2ULL, 1ULL, 3ULL);
    CHECK(match_rows(k1, two_groups, 6ULL, 2ULL, 1ULL, "kpp k1").size() == 1U);

    // test_kmeanspp_duplicates_k_equals_n: picking a duplicate index would change the multiset.
    const std::vector<double> dup = {2.0, 2.0, 2.0, 9.0, 9.0, 9.0};
    for (std::uint64_t seed = 1; seed <= 50; ++seed) {
        auto c = kpp_seq(dup, 6ULL, 1ULL, 6ULL, seed);
        std::sort(c.begin(), c.end());
        CHECK(c == dup);
    }
    const std::vector<double> same(8U, 3.0);
    const auto c_same = kpp_seq(same, 4ULL, 2ULL, 4ULL, 5ULL);
    CHECK(c_same == same);

    // invalid
    const double* p = two_groups.data();
    using ttss_kmeans::init_kmeanspp;
    const auto st = ttss_kmeans::OmpScheduleKind::Static;
    expect_invalid_arg([&]() { (void)init_kmeanspp(nullptr, 6ULL, 2ULL, 2ULL, 1ULL, false, 1, st, 0); }, "kpp nullptr");
    expect_invalid_arg([&]() { (void)init_kmeanspp(p, 0ULL, 2ULL, 1ULL, 1ULL, false, 1, st, 0); }, "kpp n=0");
    expect_invalid_arg([&]() { (void)init_kmeanspp(p, 6ULL, 0ULL, 1ULL, 1ULL, false, 1, st, 0); }, "kpp d=0");
    expect_invalid_arg([&]() { (void)init_kmeanspp(p, 6ULL, 2ULL, 0ULL, 1ULL, false, 1, st, 0); }, "kpp k=0");
    expect_invalid_arg([&]() { (void)init_kmeanspp(p, 6ULL, 2ULL, 7ULL, 1ULL, false, 1, st, 0); }, "kpp k>n");

    // overflow: squared distance 1e400 is +inf in double
    const std::vector<double> huge = {0.0, 1e200};
    expect_invalid_arg([&]() { (void)kpp_seq(huge, 2ULL, 1ULL, 2ULL, 1ULL); }, "kpp overflow");
}

void test_init_kmeanspp_parallel() {
    using ttss_kmeans::OmpScheduleKind;
    using ttss_kmeans::init_kmeanspp;
    const bin_io::MatrixData m = bin_io::load_matrix("data/sample/synthetic_uniform_n2000_d12_k4.bin");
    const double* p = m.data.data();

    for (std::uint64_t k : {4ULL, 32ULL}) {
        for (std::uint64_t seed = 1; seed <= 5; ++seed) {
            const std::string tag = "kpp par k=" + std::to_string(k) + " seed=" + std::to_string(seed);
            const auto seq = init_kmeanspp(p, m.n, m.d, k, seed, false, 1, OmpScheduleKind::Static, 0);

            // parallel_threads1_equals_seq
            CHECK(init_kmeanspp(p, m.n, m.d, k, seed, true, 1, OmpScheduleKind::Static, 0) == seq);

            for (int t : {2, 4, 7, 8, 12}) {
                const auto st = init_kmeanspp(p, m.n, m.d, k, seed, true, t, OmpScheduleKind::Static, 0);
                const auto dy = init_kmeanspp(p, m.n, m.d, k, seed, true, t, OmpScheduleKind::Dynamic, 3);
                const auto gu = init_kmeanspp(p, m.n, m.d, k, seed, true, t, OmpScheduleKind::Guided, 0);
                // parallel_schedules_agree + parallel_deterministic
                CHECK(st == dy && st == gu);
                CHECK(st == init_kmeanspp(p, m.n, m.d, k, seed, true, t, OmpScheduleKind::Static, 0));
                // Invariants only vs seq: block sums round differently from one running sum.
                const auto ids = match_rows(st, m.data, m.n, m.d, k, tag + " t=" + std::to_string(t));
                CHECK(std::set<std::uint64_t>(ids.begin(), ids.end()).size() == k);
            }
        }
    }

    const std::vector<double> two_groups = {
        0.0, 0.0,   0.0, 1.0,   1.0, 0.0,
        100.0, 100.0,   100.0, 101.0,   101.0, 100.0
    };
    for (std::uint64_t seed = 1; seed <= 20; ++seed) {
        const std::string tag = "kpp par two_groups seed=" + std::to_string(seed);
        const auto c = init_kmeanspp(two_groups.data(), 6ULL, 2ULL, 2ULL, seed, true, 4,
                                     OmpScheduleKind::Static, 0);
        const auto ids = match_rows(c, two_groups, 6ULL, 2ULL, 2ULL, tag);
        if (c.size() == 4U) {
            CHECK(std::min(c[0], c[2]) < 50.0);
            CHECK(std::max(c[0], c[2]) > 50.0);
        }
        CHECK(ids.size() == 2U && ids[0] != ids[1]);
    }

    // total_dist_sq == 0.0 fallback under parallel=true (all identical, mixed duplicates, and N < threads).
    const std::vector<double> all_same(16U, 2.5);
    for (int t : {1, 4, 8, 12}) {
        const auto c_same =
            init_kmeanspp(all_same.data(), 8ULL, 2ULL, 5ULL, 3ULL, true, t, OmpScheduleKind::Static, 0);
        CHECK(c_same.size() == 10U && std::all_of(c_same.begin(), c_same.end(), [](double v) {
                  return v == 2.5;
              }));
    }
    const std::vector<double> dup = {2.0, 2.0, 2.0, 9.0, 9.0, 9.0};
    for (int t : {1, 4, 8}) {
        for (std::uint64_t seed = 1; seed <= 20; ++seed) {
            auto c_dup = init_kmeanspp(dup.data(), 6ULL, 1ULL, 6ULL, seed, true, t,
                                       OmpScheduleKind::Static, 0);
            std::sort(c_dup.begin(), c_dup.end());
            CHECK(c_dup == dup);
        }
    }
    const std::vector<double> three_dup = {1.0, 1.0, 5.0};
    for (OmpScheduleKind sk : {OmpScheduleKind::Static, OmpScheduleKind::Dynamic}) {
        const int ch = (sk == OmpScheduleKind::Dynamic) ? 1 : 0;
        for (std::uint64_t seed = 1; seed <= 10; ++seed) {
            auto c_td = init_kmeanspp(three_dup.data(), 3ULL, 1ULL, 3ULL, seed, true, 8, sk, ch);
            std::sort(c_td.begin(), c_td.end());
            CHECK(c_td == three_dup);
        }
    }

    // threads_exceed_n: blocks are capped at n, so no empty block skews the draw.
    const std::vector<double> three = {0.0, 0.0, 5.0, 5.0, -3.0, 7.0};
    for (std::uint64_t seed = 1; seed <= 10; ++seed) {
        const auto c = init_kmeanspp(three.data(), 3ULL, 2ULL, 3ULL, seed, true, 8,
                                     OmpScheduleKind::Dynamic, 1);
        const auto ids = match_rows(c, three, 3ULL, 2ULL, 3ULL, "kpp threads>n");
        CHECK(std::set<std::uint64_t>(ids.begin(), ids.end()).size() == 3U);
    }

    const std::vector<double> huge = {0.0, 1e200};
    expect_invalid_arg([&]() { (void)init_kmeanspp(huge.data(), 2ULL, 1ULL, 2ULL, 1ULL, true, 2, OmpScheduleKind::Static, 0); },
                       "kpp par overflow t=2");
    expect_invalid_arg([&]() { (void)init_kmeanspp(huge.data(), 2ULL, 1ULL, 2ULL, 1ULL, true, 4, OmpScheduleKind::Static, 0); },
                       "kpp par overflow t=4");

    expect_invalid_arg([&]() { (void)init_kmeanspp(p, m.n, m.d, 4ULL, 1ULL, false, 0, OmpScheduleKind::Static, 0); },
                       "kpp seq threads=0");
    expect_invalid_arg([&]() { (void)init_kmeanspp(p, m.n, m.d, 4ULL, 1ULL, false, 1, OmpScheduleKind::Static, -1); },
                       "kpp seq chunk=-1");
    expect_invalid_arg([&]() { (void)init_kmeanspp(p, m.n, m.d, 4ULL, 1ULL, true, 0, OmpScheduleKind::Static, 0); },
                       "kpp par threads=0");
    expect_invalid_arg([&]() { (void)init_kmeanspp(p, m.n, m.d, 4ULL, 1ULL, true, 2, OmpScheduleKind::Static, -1); },
                       "kpp par chunk=-1");
}

void test_init_centroids() {
    using ttss_kmeans::init_centroids;
    const bin_io::MatrixData m = make_matrix(4ULL, 2ULL, {0.0, 0.0, 1.0, 1.0, 9.0, 9.0, 10.0, 10.0});
    ttss_kmeans::KMeansConfig cfg;
    cfg.k = 2ULL;
    cfg.seed = 11ULL;

    CHECK(init_centroids(m, cfg) == ttss_kmeans::init_forgy(m.data.data(), 4ULL, 2ULL, 2ULL, 11ULL));
    cfg.init_method = ttss_kmeans::InitMethod::KMeansPP;
    CHECK(init_centroids(m, cfg) ==
          ttss_kmeans::init_kmeanspp(m.data.data(), 4ULL, 2ULL, 2ULL, 11ULL, false, 1,
                                     ttss_kmeans::OmpScheduleKind::Static, 0));

    expect_invalid_arg([&]() { (void)init_centroids(make_matrix(0ULL, 2ULL, {}), cfg); }, "init_centroids n=0");
    expect_invalid_arg([&]() { (void)init_centroids(make_matrix(4ULL, 0ULL, {}), cfg); }, "init_centroids d=0");
    expect_invalid_arg([&]() { (void)init_centroids(make_matrix(4ULL, 2ULL, {1.0, 2.0}), cfg); },
                       "init_centroids size != n*d");
    ttss_kmeans::KMeansConfig bad_k = cfg;
    bad_k.k = 0ULL;
    expect_invalid_arg([&]() { (void)init_centroids(m, bad_k); }, "init_centroids k=0");
    ttss_kmeans::KMeansConfig bad_init = cfg;
    bad_init.init_method = static_cast<ttss_kmeans::InitMethod>(99);
    expect_invalid_arg([&]() { (void)init_centroids(m, bad_init); }, "init_centroids unknown InitMethod");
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

std::string read_binary(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::vector<std::string> split(const std::string& text, char sep) {
    std::vector<std::string> parts;
    std::size_t start = 0U;
    for (std::size_t pos = text.find(sep); pos != std::string::npos; pos = text.find(sep, start)) {
        parts.push_back(text.substr(start, pos - start));
        start = pos + 1U;
    }
    parts.push_back(text.substr(start));
    return parts;
}

double parse_double_field(const std::string& f) {
    std::size_t pos = 0U;
    const double v = std::stod(f, &pos);
    CHECK(pos == f.size());
    return v;
}

std::uint64_t parse_u64_field(const std::string& f) {
    std::size_t pos = 0U;
    const auto v = static_cast<std::uint64_t>(std::stoull(f, &pos));
    CHECK(pos == f.size());
    return v;
}

// Reads a --sse-log file back and checks it matches history exactly (LF only, bitwise doubles).
void expect_sse_log_matches(const std::string& path,
                            const std::vector<ttss_kmeans::KMeansIterStat>& history,
                            const std::string& tag) {
    const std::string content = read_binary(path);
    if (content.find('\r') != std::string::npos) {
        fail_msg("no CR in sse log", __LINE__, tag);
    }
    CHECK(!content.empty() && content.back() == '\n');
    std::vector<std::string> lines = split(content, '\n');
    lines.pop_back();  // empty piece after the final '\n'
    if (lines.size() != history.size() + 1U) {
        fail_msg("line count == history + header", __LINE__, tag);
        return;
    }
    CHECK(lines[0] == "iter,sse,changed_points,iter_ms");
    for (std::size_t r = 0U; r < history.size(); ++r) {
        const auto f = split(lines[r + 1U], ',');
        if (f.size() != 4U) {
            fail_msg("4 fields per row", __LINE__, tag);
            continue;
        }
        CHECK(parse_u64_field(f[0]) == history[r].iter);
        CHECK(parse_double_field(f[1]) == history[r].sse);
        CHECK(parse_u64_field(f[2]) == history[r].changed_points);
        CHECK(parse_double_field(f[3]) == history[r].iter_ms);
    }
}

template <typename Fn>
void expect_runtime_error_exit1(Fn&& fn, const char* label) {
    try {
        fn();
        fail_msg(label, __LINE__, "expected std::runtime_error, none thrown");
    } catch (const std::runtime_error& e) {
        CHECK(cli::exit_code_from_exception(e) == 1);
    } catch (const std::exception& e) {
        fail_msg(label, __LINE__, std::string("unexpected exception: ") + e.what());
    }
}

void test_write_sse_log() {
    using ttss_kmeans::KMeansIterStat;
    using ttss_kmeans::write_sse_log;

    // write_sse_log_roundtrip
    {
        TempFileGuard tf(unique_temp_path("ttss_sse", ".csv"));
        const std::vector<KMeansIterStat> h = {{1U, 10.5, 4ULL, 0.25}, {2U, 1.0 / 3.0, 0ULL, 0.1}};
        write_sse_log(tf.str(), h);
        expect_sse_log_matches(tf.str(), h, "roundtrip");
        // Rewriting truncates: a shorter history leaves no stale rows.
        write_sse_log(tf.str(), {h[0]});
        expect_sse_log_matches(tf.str(), {h[0]}, "truncate");
    }

    // write_sse_log_empty
    {
        TempFileGuard tf(unique_temp_path("ttss_sse_empty", ".csv"));
        write_sse_log(tf.str(), {});
        CHECK(read_binary(tf.str()) == "iter,sse,changed_points,iter_ms\n");
    }

    // write_sse_log_bad_path and empty path
    const std::vector<KMeansIterStat> one = {{1U, 1.0, 1ULL, 1.0}};
    const std::string bad =
        (unique_temp_path("ttss_no_such_dir", "") / "x.csv").string();
    expect_runtime_error_exit1([&]() { write_sse_log(bad, one); }, "sse log bad path");
    expect_runtime_error_exit1([&]() { write_sse_log("", one); }, "sse log empty path");

    // non-finite values are rejected before anything is written
    {
        TempFileGuard tf(unique_temp_path("ttss_sse_nan", ".csv"));
        const std::vector<KMeansIterStat> nan_sse = {{1U, std::numeric_limits<double>::quiet_NaN(), 1ULL, 1.0}};
        const std::vector<KMeansIterStat> inf_ms = {{1U, 1.0, 1ULL, std::numeric_limits<double>::infinity()}};
        expect_runtime_error_exit1([&]() { write_sse_log(tf.str(), nan_sse); }, "sse log NaN sse");
        expect_runtime_error_exit1([&]() { write_sse_log(tf.str(), inf_ms); }, "sse log Inf iter_ms");
        CHECK(!std::filesystem::exists(tf.str()));
    }

    // write_sse_log_from_runner
    {
        const bin_io::MatrixData m = bin_io::load_matrix("data/sample/synthetic_uniform_n2000_d12_k4.bin");
        ttss_kmeans::KMeansConfig cfg;
        cfg.variant = ttss_kmeans::KMeansVariant::Seq;
        cfg.mode = ttss_kmeans::KMeansRunMode::Tol;
        cfg.tol = 1e-6;
        cfg.max_iter = 100U;
        cfg.k = 4ULL;
        cfg.seed = 42ULL;
        const auto res = ttss_kmeans::run_kmeans_seq(m, cfg);
        CHECK(res.history.size() == res.iters_done);
        for (std::size_t r = 0U; r < res.history.size(); ++r) {
            CHECK(res.history[r].iter == static_cast<std::uint32_t>(r + 1U));
        }
        CHECK(!res.history.empty() && res.history.back().sse == res.final_sse);

        TempFileGuard tf(unique_temp_path("ttss_sse_run", ".csv"));
        write_sse_log(tf.str(), res.history);
        expect_sse_log_matches(tf.str(), res.history, "from_runner");
    }
}

// Tol-mode edges on 1D points {0,2,4,6,8,10} * scale, K=2, centroids starting at {0, 2*scale}:
// iter 1 SSE = 40*scale^2, iter 2 moves point 2 to cluster 0 and SSE = 22*scale^2.
void test_tol_mode_edges() {
    struct Runner {
        const char* name;
        ttss_kmeans::KMeansResult (*fn)(const bin_io::MatrixData&, const ttss_kmeans::KMeansConfig&,
                                        const std::vector<double>*);
        ttss_kmeans::KMeansVariant variant;
    };
    const Runner runners[] = {
        {"seq", ttss_kmeans::run_kmeans_seq, ttss_kmeans::KMeansVariant::Seq},
        {"seq_simd", ttss_kmeans::run_kmeans_seq_simd, ttss_kmeans::KMeansVariant::SeqSimd},
    };
    for (const Runner& r : runners) {
        const std::string tag = r.name;
        ttss_kmeans::KMeansConfig cfg;
        cfg.variant = r.variant;
        cfg.mode = ttss_kmeans::KMeansRunMode::Tol;
        cfg.k = 2ULL;

        // Tol with max_iter >= 2 stops on the iteration cap, not on convergence.
        {
            const auto m = make_matrix(6ULL, 1ULL, {0.0, 2.0, 4.0, 6.0, 8.0, 10.0});
            const std::vector<double> c0 = {0.0, 2.0};
            ttss_kmeans::KMeansConfig c = cfg;
            c.max_iter = 2U;
            c.tol = 1e-6;
            const auto res = r.fn(m, c, &c0);
            CHECK(res.iters_done == 2U && res.converged == false);
            CHECK(res.history.size() == 2U && res.history[1].changed_points == 1ULL);
            if (res.history.size() == 2U) {
                CHECK(rel_close(res.history[0].sse, 40.0) && rel_close(res.history[1].sse, 22.0));
            }
            if (!(res.iters_done == 2U && !res.converged)) {
                fail_msg("tol max_iter cap", __LINE__, tag);
            }
        }

        // prev_sse < 1.0: the drop 0.0018 is compared against max(1.0, prev_sse) = 1.0, so
        // tol = 0.01 stops at iter 2 (a plain relative test would see 0.45 and keep going).
        {
            const auto m = make_matrix(6ULL, 1ULL, {0.0, 0.02, 0.04, 0.06, 0.08, 0.10});
            const std::vector<double> c0 = {0.0, 0.02};
            ttss_kmeans::KMeansConfig c = cfg;
            c.max_iter = 20U;
            c.tol = 0.01;
            const auto res = r.fn(m, c, &c0);
            CHECK(res.converged == true && res.iters_done == 2U);
            CHECK(res.history.size() == 2U && res.history[0].sse < 1.0 &&
                  res.history[1].changed_points > 0ULL);
            if (!(res.converged && res.iters_done == 2U)) {
                fail_msg("tol prev_sse < 1 branch", __LINE__, tag);
            }
        }
    }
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

        // KMeansPP without explicit centroids runs init_kmeanspp inside the runner.
        ttss_kmeans::KMeansConfig kpp_cfg = ok_cfg;
        kpp_cfg.init_method = ttss_kmeans::InitMethod::KMeansPP;
        const std::vector<double> kpp_c = ttss_kmeans::init_kmeanspp(
            m.data.data(), m.n, m.d, kpp_cfg.k, kpp_cfg.seed, false, 1,
            ttss_kmeans::OmpScheduleKind::Static, 0);
        const auto res_auto = runner(m, kpp_cfg, nullptr);
        const auto res_explicit = runner(m, kpp_cfg, &kpp_c);
        CHECK(res_auto.final_sse == res_explicit.final_sse);
        CHECK(res_auto.centroids == res_explicit.centroids);
    }
}

void test_seq_vs_simd_on_pr7_samples() {
    const std::vector<std::string> sample_files = {
        "data/sample/susy_sample.bin",
        "data/sample/synthetic_uniform_n2000_d12_k4.bin",
        "data/sample/synthetic_skewed_n2000_d12_k4.bin"
    };

    for (const auto& path : sample_files) {
        const bin_io::MatrixData m = bin_io::load_matrix(path);
        CHECK(m.n == 2000ULL && (m.d == 12ULL || m.d == 18ULL));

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
    test_init_kmeanspp_seq();
    test_init_kmeanspp_parallel();
    test_init_centroids();
    test_write_sse_log();
    test_tol_mode_edges();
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
