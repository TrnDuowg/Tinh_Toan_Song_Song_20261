// Kiểm thử đúng đắn Bài A1 (docs/interface_contract.md, mục 4.1).
// Biên dịch với -fopenmp (cờ omp); các biến thể seq/seq_simd được link từ object riêng.

#include "dot/dot_common.hpp"
#include "dot/dot_variants.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
    }
}

struct Variant {
    const char* name;
    DotResult (*fn)(const DotConfig&);
    bool uses_threads;
    DotVariant id;
};

const std::vector<Variant>& variants() {
    static const std::vector<Variant> v = {
        {"seq", run_dot_seq, false, DotVariant::Seq},
        {"seq_simd", run_dot_seq_simd, false, DotVariant::SeqSimd},
        {"omp_false_sharing", run_dot_omp_false_sharing, true, DotVariant::OmpFalseSharing},
        {"omp_padded", run_dot_omp_padded, true, DotVariant::OmpPadded},
        {"omp_reduction", run_dot_omp_reduction, true, DotVariant::OmpReduction},
    };
    return v;
}

// Tham chiếu độc lập: tính trực tiếp từ công thức sinh vector, không qua mảng của biến thể.
long double reference(std::uint64_t n) {
    long double sum = 0.0L;
    long double comp = 0.0L;
    for (std::uint64_t i = 0; i < n; ++i) {
        const long double term = static_cast<long double>(dot::gen_a(i)) *
                                 static_cast<long double>(dot::gen_b(i));
        const long double y = term - comp;
        const long double t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    return sum;
}

double rel_err(double value, long double ref) {
    return static_cast<double>(std::abs(static_cast<long double>(value) - ref) /
                               std::max(1.0L, std::abs(ref)));
}

void test_generators() {
    check(dot::gen_a(0) == 1.0, "gen_a(0) == 1.0");
    check(std::abs(dot::gen_a(1025) - (1.0 + 1 * 1e-3)) < 1e-15, "gen_a wraps modulo 1024");
    check(std::abs(dot::gen_b(0) - (0.5 + 3 * 1e-3)) < 1e-15, "gen_b(0) == 0.503");
    // (1*7+3) % 512 = 10
    check(std::abs(dot::gen_b(1) - (0.5 + 10 * 1e-3)) < 1e-15, "gen_b(1) == 0.51");
    bool a_matches = true;
    bool b_matches = true;
    for (std::uint64_t i = 0; i < 2048; ++i) {
        // Cố ý làm tròn tích trước phép cộng, kể cả khi bản test bật -march=native.
        const volatile double scaled_a = static_cast<double>(i % 1024ULL) * 1e-3;
        const volatile double scaled_b = static_cast<double>((i * 7ULL + 3ULL) % 512ULL) * 1e-3;
        const double expected_a = 1.0 + scaled_a;
        const double expected_b = 0.5 + scaled_b;
        const double actual_a = dot::gen_a(i);
        const double actual_b = dot::gen_b(i);
        a_matches &= std::memcmp(&actual_a, &expected_a, sizeof(double)) == 0;
        b_matches &= std::memcmp(&actual_b, &expected_b, sizeof(double)) == 0;
    }
    check(a_matches, "gen_a matches the two-rounding formula bit for bit");
    check(b_matches, "gen_b matches the two-rounding formula bit for bit");
}

void test_all_variants_match_reference() {
    const std::vector<std::uint64_t> sizes = {
        0, 1, 2, 3, 7, 63, 64, 65, 1000, 4095, 4096, 4097, 12345, 1000003
    };
    const std::vector<int> thread_counts = {1, 2, 3, 4, 8};
    for (const Variant& v : variants()) {
        for (std::uint64_t n : sizes) {
            const long double ref = reference(n);
            for (int p : (v.uses_threads ? thread_counts : std::vector<int>{1})) {
                DotConfig cfg;
                cfg.variant = v.id;
                cfg.n = n;
                cfg.threads = p;
                const DotResult r = v.fn(cfg);
                const std::string tag = std::string(v.name) + " n=" + std::to_string(n) +
                                        " p=" + std::to_string(p);
                check(rel_err(r.value, ref) < 1e-11, tag + ": value matches reference");
                check(r.rel_error < 1e-11, tag + ": reported rel_error < 1e-11");
                check(std::isfinite(r.t_compute_ms) && r.t_compute_ms >= 0.0, tag + ": t_compute sane");
                check(std::abs(r.t_total_ms - (r.t_init_ms + r.t_compute_ms)) < 1e-9,
                      tag + ": t_total == t_init + t_compute");
                check(r.t_io_ms == 0.0, tag + ": t_io == 0");
            }
        }
    }
}

void test_n_zero() {
    for (const Variant& v : variants()) {
        DotConfig cfg;
        cfg.variant = v.id;
        cfg.n = 0;
        cfg.threads = v.uses_threads ? 4 : 1;
        const DotResult r = v.fn(cfg);
        check(r.value == 0.0 && r.ref_value == 0.0 && r.rel_error == 0.0 &&
                  r.bandwidth_gbps == 0.0,
              std::string(v.name) + ": N=0 returns zeros");
    }
}

void test_large_scalar_regression() {
    DotConfig cfg;
    cfg.n = 20000000ULL;
    const DotResult r = run_dot_seq(cfg);
    check(rel_err(r.value, reference(cfg.n)) < 1e-11, "seq N=20000000 matches reference");
    check(r.rel_error < 1e-11, "seq N=20000000 reports rel_error < 1e-11");
}

void test_schedules_and_chunks() {
    const std::uint64_t n = 100001;
    const long double ref = reference(n);
    const std::vector<OmpScheduleKind> kinds = {OmpScheduleKind::Static, OmpScheduleKind::Dynamic,
                                                OmpScheduleKind::Guided};
    const std::vector<int> chunks = {0, 1, 7, 1024};
    for (const Variant& v : variants()) {
        if (!v.uses_threads) continue;
        for (OmpScheduleKind k : kinds) {
            for (int c : chunks) {
                DotConfig cfg;
                cfg.variant = v.id;
                cfg.n = n;
                cfg.threads = 3;
                cfg.schedule = k;
                cfg.chunk = c;
                const DotResult r = v.fn(cfg);
                check(rel_err(r.value, ref) < 1e-11,
                      std::string(v.name) + " schedule=" + std::to_string(static_cast<int>(k)) +
                          " chunk=" + std::to_string(c));
            }
        }
    }
}

void test_reps_and_verify_flag() {
    const std::uint64_t n = 5000;
    const long double ref = reference(n);
    for (const Variant& v : variants()) {
        DotConfig cfg;
        cfg.variant = v.id;
        cfg.n = n;
        cfg.threads = v.uses_threads ? 2 : 1;
        cfg.reps = 5;
        DotResult r = v.fn(cfg);
        check(rel_err(r.value, ref) < 1e-11, std::string(v.name) + ": reps=5 value unchanged");
        cfg.verify = false;
        r = v.fn(cfg);
        check(r.ref_value == 0.0 && r.rel_error == 0.0,
              std::string(v.name) + ": verify=0 leaves ref_value and rel_error at 0");
        check(rel_err(r.value, ref) < 1e-11, std::string(v.name) + ": verify=0 value still correct");
    }
}

void test_bandwidth_formula() {
    check(dot::bandwidth_gbps(1000000, 0.0) == 0.0, "bandwidth is 0 when t_compute == 0");
    // 2 * 1e6 * 8 byte = 16e6 byte trong 1 ms = 16 GB/s
    check(std::abs(dot::bandwidth_gbps(1000000, 1.0) - 16.0) < 1e-9, "bandwidth formula");
}

void test_more_threads_than_elements() {
    for (const Variant& v : variants()) {
        if (!v.uses_threads) continue;
        DotConfig cfg;
        cfg.variant = v.id;
        cfg.n = 3;
        cfg.threads = 16;
        const DotResult r = v.fn(cfg);
        check(rel_err(r.value, reference(3)) < 1e-11,
              std::string(v.name) + ": N < threads");
    }
}

} // namespace

int main() {
    test_generators();
    test_all_variants_match_reference();
    test_n_zero();
    test_large_scalar_regression();
    test_schedules_and_chunks();
    test_reps_and_verify_flag();
    test_bandwidth_formula();
    test_more_threads_than_elements();
    if (g_failures != 0) {
        std::fprintf(stderr, "[FAIL] test_dot: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::puts("[PASS] test_dot");
    return 0;
}
