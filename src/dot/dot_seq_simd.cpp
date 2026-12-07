// A1 tuần tự + SIMD: biên dịch với -O3 -march=native -fopenmp-simd.

#include "common/memory.hpp"
#include "common/timer.hpp"
#include "dot/dot_common.hpp"
#include "dot/dot_variants.hpp"

#include <cstdint>
#include <memory>

DotResult run_dot_seq_simd(const DotConfig& cfg) {
    const std::uint64_t n = cfg.n;
    DotResult r;

    std::unique_ptr<double[]> a;
    std::unique_ptr<double[]> b;
    {
        timer::ScopedTimer t(r.t_init_ms);
        a.reset(new double[n]);
        b.reset(new double[n]);
#if defined(_OPENMP) || defined(_OPENMP_SIMD)
#pragma omp simd
#endif
        for (std::uint64_t i = 0ULL; i < n; ++i) {
            a[i] = dot::gen_a(i);
            b[i] = dot::gen_b(i);
        }
    }

    const double* pa = a.get();
    const double* pb = b.get();
    double sum = 0.0;
    double elapsed_ms = 0.0;
    {
        timer::ScopedTimer t(elapsed_ms);
        for (std::uint32_t rep = 0U; rep < cfg.reps; ++rep) {
            asm volatile("" ::: "memory");
            double local = 0.0;
#if defined(_OPENMP) || defined(_OPENMP_SIMD)
#pragma omp simd reduction(+ : local)
#endif
            for (std::uint64_t i = 0ULL; i < n; ++i) {
                local += pa[i] * pb[i];
            }
            sum = local;
        }
    }
    r.value = sum;
    r.t_compute_ms = elapsed_ms / static_cast<double>(cfg.reps);
    r.peak_rss_bytes = memory::get_peak_rss_bytes();
    dot::finalize(r, cfg, pa, pb);
    return r;
}
