// A1 OpenMP: false_sharing, padded, reduction. Biên dịch với -fopenmp.
// Ở các target không có OpenMP, các hàm chỉ ném std::logic_error (không bao giờ được gọi
// vì cli::validate_dot_cli đã chặn biến thể omp_* trên target seq/seq_simd).

#include "common/memory.hpp"
#include "common/timer.hpp"
#include "dot/dot_common.hpp"
#include "dot/dot_variants.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>

namespace {

// Một ô tổng riêng chiếm trọn một cache line (64 byte) để tránh false sharing.
struct alignas(64) PaddedSlot {
    double v;
    char pad[56];
};
static_assert(sizeof(PaddedSlot) == 64, "PaddedSlot must be exactly one cache line");

void configure_runtime(const DotConfig& cfg) {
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

// Hai kernel dưới đây dùng cùng mẫu truy cập: mỗi vòng lặp đọc-ghi ô tổng riêng của luồng.
// `volatile` ép việc ghi bộ nhớ ở từng vòng lặp để mô hình tranh chấp cache line không bị
// trình biên dịch đưa vào thanh ghi; chỉ khác nhau ở khoảng cách giữa các ô (8 byte vs 64 byte).

double kernel_false_sharing(const double* pa, const double* pb, std::uint64_t n,
                            int threads) {
    std::vector<double> partial(static_cast<std::size_t>(threads), 0.0);
    double* slots = partial.data();
#pragma omp parallel default(none) shared(pa, pb, n, slots)
    {
        volatile double* slot = slots + omp_get_thread_num();
#pragma omp for schedule(runtime)
        for (std::uint64_t i = 0ULL; i < n; ++i) {
            *slot = *slot + pa[i] * pb[i];
        }
    }
    double sum = 0.0;
    for (double v : partial) {
        sum += v;
    }
    return sum;
}

double kernel_padded(const double* pa, const double* pb, std::uint64_t n, int threads) {
    std::vector<PaddedSlot> partial(static_cast<std::size_t>(threads), PaddedSlot{0.0, {}});
    PaddedSlot* slots = partial.data();
#pragma omp parallel default(none) shared(pa, pb, n, slots)
    {
        volatile double* slot = &slots[omp_get_thread_num()].v;
#pragma omp for schedule(runtime)
        for (std::uint64_t i = 0ULL; i < n; ++i) {
            *slot = *slot + pa[i] * pb[i];
        }
    }
    double sum = 0.0;
    for (const PaddedSlot& s : partial) {
        sum += s.v;
    }
    return sum;
}

double kernel_reduction(const double* pa, const double* pb, std::uint64_t n, int /*threads*/) {
    double sum = 0.0;
#pragma omp parallel for default(none) shared(pa, pb, n) reduction(+ : sum) schedule(runtime)
    for (std::uint64_t i = 0ULL; i < n; ++i) {
        sum += pa[i] * pb[i];
    }
    return sum;
}

using Kernel = double (*)(const double*, const double*, std::uint64_t, int);

DotResult run_omp(const DotConfig& cfg, Kernel kernel) {
    configure_runtime(cfg);
    const std::uint64_t n = cfg.n;
    DotResult r;

    std::unique_ptr<double[]> a;
    std::unique_ptr<double[]> b;
    {
        timer::ScopedTimer t(r.t_init_ms);
        // new[] không khởi tạo: vùng nhớ được chạm lần đầu trong vòng lặp song song (first-touch).
        a.reset(new double[n]);
        b.reset(new double[n]);
        double* wa = a.get();
        double* wb = b.get();
#pragma omp parallel for default(none) shared(wa, wb, n) schedule(runtime)
        for (std::uint64_t i = 0ULL; i < n; ++i) {
            wa[i] = dot::gen_a(i);
            wb[i] = dot::gen_b(i);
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
            sum = kernel(pa, pb, n, cfg.threads);
        }
    }
    r.value = sum;
    r.t_compute_ms = elapsed_ms / static_cast<double>(cfg.reps);
    r.peak_rss_bytes = memory::get_peak_rss_bytes();
    dot::finalize(r, cfg, pa, pb);
    return r;
}

} // namespace

DotResult run_dot_omp_false_sharing(const DotConfig& cfg) {
    return run_omp(cfg, kernel_false_sharing);
}

DotResult run_dot_omp_padded(const DotConfig& cfg) {
    return run_omp(cfg, kernel_padded);
}

DotResult run_dot_omp_reduction(const DotConfig& cfg) {
    return run_omp(cfg, kernel_reduction);
}

#else // !_OPENMP

DotResult run_dot_omp_false_sharing(const DotConfig&) {
    throw std::logic_error("OpenMP is not enabled in this build target");
}

DotResult run_dot_omp_padded(const DotConfig&) {
    throw std::logic_error("OpenMP is not enabled in this build target");
}

DotResult run_dot_omp_reduction(const DotConfig&) {
    throw std::logic_error("OpenMP is not enabled in this build target");
}

#endif // _OPENMP
