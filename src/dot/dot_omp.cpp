// A1 OpenMP: false_sharing, padded, reduction. Biên dịch với -fopenmp.
// Ở các target không có OpenMP, các hàm chỉ ném std::logic_error (không bao giờ được gọi
// vì cli::validate_dot_cli đã chặn biến thể omp_* trên target seq/seq_simd).

#include "common/memory.hpp"
#include "common/timer.hpp"
#include "dot/dot_common.hpp"
#include "dot/dot_variants.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>

namespace {

constexpr std::size_t kSlotsPerLine = 64 / sizeof(double);

// Cả hai layout bắt đầu ở biên cache line. Padded chỉ dùng một ô mỗi line.
template <std::size_t SlotsPerLine>
struct alignas(64) SlotLine {
    double values[SlotsPerLine];
};
static_assert(sizeof(SlotLine<1>) == 64 && sizeof(SlotLine<kSlotsPerLine>) == 64,
              "SlotLine must be exactly one cache line");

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

template <std::size_t SlotsPerLine>
double kernel_slots(const double* pa, const double* pb, std::uint64_t n, int threads) {
    const auto count = static_cast<std::size_t>(threads);
    std::vector<SlotLine<SlotsPerLine>> partial((count + SlotsPerLine - 1) / SlotsPerLine);
    auto* slots = partial.data();
#pragma omp parallel default(none) shared(pa, pb, n, slots)
    {
        const auto tid = static_cast<std::size_t>(omp_get_thread_num());
        volatile double* slot = &slots[tid / SlotsPerLine].values[tid % SlotsPerLine];
        dot::BlockTotal total;
        std::uint64_t remaining = dot::kBlockSize;
#pragma omp for schedule(runtime) nowait
        for (std::uint64_t i = 0ULL; i < n; ++i) {
            *slot = *slot + pa[i] * pb[i];
            if (--remaining == 0) {
                total.add(*slot);
                *slot = 0.0;
                remaining = dot::kBlockSize;
            }
        }
        total.add(*slot);
        *slot = total.value();
    }
    dot::BlockTotal total;
    for (std::size_t tid = 0; tid < count; ++tid) {
        total.add(slots[tid / SlotsPerLine].values[tid % SlotsPerLine]);
    }
    return total.value();
}

double kernel_reduction(const double* pa, const double* pb, std::uint64_t n, int /*threads*/) {
    double sum = 0.0;
    const std::uint64_t block_size = dot::kBlockSize;
    const std::uint64_t blocks = n / block_size + (n % block_size != 0);
#pragma omp parallel default(none) shared(pa, pb, n, blocks, block_size) reduction(+ : sum)
    {
        dot::BlockTotal total;
#pragma omp for schedule(runtime) nowait
        for (std::uint64_t index = 0; index < blocks; ++index) {
            const std::uint64_t first = index * block_size;
            const std::uint64_t end = first + std::min(n - first, block_size);
            double block = 0.0;
            for (std::uint64_t i = first; i < end; ++i) {
                block += pa[i] * pb[i];
            }
            total.add(block);
        }
        sum = total.value();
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
            sum = kernel(pa, pb, n, cfg.threads);
            asm volatile("" : : "g"(sum) : "memory");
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
    return run_omp(cfg, kernel_slots<kSlotsPerLine>);
}

DotResult run_dot_omp_padded(const DotConfig& cfg) {
    return run_omp(cfg, kernel_slots<1>);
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
