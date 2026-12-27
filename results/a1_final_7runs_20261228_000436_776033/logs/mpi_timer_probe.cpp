#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>
#include <mpi.h>

#include "common/memory.hpp"
#include "common/timer.hpp"
#include "dot/dot_common.hpp"
#include "dot/dot_variants.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>

namespace {

void validate_config(const DotConfig& cfg, int comm_size) {
    std::uint64_t settings[] = {cfg.n, cfg.reps, cfg.verify ? 1ULL : 0ULL};
    MPI_Bcast(settings, 3, MPI_UINT64_T, 0, MPI_COMM_WORLD);

    const int invalid = cfg.variant != DotVariant::Mpi || cfg.reps == 0 ||
                        (cfg.threads != 1 && cfg.threads != comm_size) ||
                        cfg.n != settings[0] || cfg.reps != settings[1] ||
                        cfg.verify != (settings[2] != 0);
    int any_invalid = 0;
    MPI_Allreduce(&invalid, &any_invalid, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any_invalid) {
        throw std::invalid_argument("Invalid or inconsistent A1 MPI configuration across ranks");
    }
}

double local_dot(const double* a, const double* b, std::uint64_t n) noexcept {
    dot::BlockTotal total;
    for (std::uint64_t first = 0; first < n;) {
        const std::uint64_t end = first + std::min(n - first, dot::kBlockSize);
        double block = 0.0;
        for (std::uint64_t i = first; i < end; ++i) {
            block += a[i] * b[i];
        }
        total.add(block);
        first = end;
    }
    return total.value();
}

} // namespace

DotResult run_dot_mpi(const DotConfig& cfg, double& t_comm_ms) {
    t_comm_ms = 0.0;
    int rank = 0;
    int comm_size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    validate_config(cfg, comm_size);

    const auto p = static_cast<std::uint64_t>(comm_size);
    const auto r = static_cast<std::uint64_t>(rank);
    const std::uint64_t block = cfg.n / p;
    const std::uint64_t remainder = cfg.n % p;
    const std::uint64_t local_n = block + (r < remainder ? 1ULL : 0ULL);
    const std::uint64_t first = r * block + std::min(r, remainder);
    DotResult result;

    std::unique_ptr<double[]> a;
    std::unique_ptr<double[]> b;
    int allocation_failed = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    const auto init_start = timer::now();
    try {
        if (local_n != 0) {
            a.reset(new double[local_n]);
            b.reset(new double[local_n]);
        }
    } catch (const std::bad_alloc&) {
        allocation_failed = 1;
    }
    if (!allocation_failed) {
        for (std::uint64_t i = 0; i < local_n; ++i) {
            a[i] = dot::gen_a(first + i);
            b[i] = dot::gen_b(first + i);
        }
    }
    if (rank == 1 && std::getenv("A1_PROBE_DELAY")) {
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
    }
    const double init_ms = timer::elapsed_ms(init_start, timer::now());

    // Mọi rank phải biết lỗi cấp phát trước khi đi vào vòng MPI_Reduce.
    int any_allocation_failed = 0;
    MPI_Allreduce(&allocation_failed, &any_allocation_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any_allocation_failed) {
        throw std::bad_alloc();
    }

    double value = 0.0;
    MPI_Barrier(MPI_COMM_WORLD);
    const auto compute_start = timer::now();
    for (std::uint32_t rep = 0; rep < cfg.reps; ++rep) {
        asm volatile("" ::: "memory"); // Thực hiện lại phép tính trên mỗi rep.
        const double local_value = local_dot(a.get(), b.get(), local_n);
        const auto comm_start = rank == 0 ? timer::now() : timer::TimePoint{};
        MPI_Reduce(&local_value, &value, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            t_comm_ms += timer::elapsed_ms(comm_start, timer::now());
        }
    }
    if (rank == 1 && std::getenv("A1_PROBE_DELAY")) {
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
    }
    const double compute_ms = timer::elapsed_ms(compute_start, timer::now());

    // Reduce rank-local phase durations only after both timers have stopped.
    const double local_times[] = {init_ms, compute_ms};
    double max_times[2] = {};
    MPI_Reduce(local_times, max_times, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    std::vector<double> observed(rank == 0 ? 2 * comm_size : 0);
    MPI_Gather(local_times, 2, MPI_DOUBLE, observed.data(), 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        std::cerr << std::setprecision(17);
        for (double elapsed : observed) {
            std::cerr << elapsed << ' ';
        }
        std::cerr << '\n';
    }

    const std::uint64_t local_peak = memory::get_peak_rss_bytes();
    std::uint64_t total_peak = 0;
    MPI_Reduce(&local_peak, &total_peak, 1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        result.value = value;
        result.t_init_ms = max_times[0];
        // Includes the result reductions. Rank 0's Reduce time is reported
        // separately for diagnosis and is already inside this interval.
        result.t_compute_ms = max_times[1] / cfg.reps;
        result.peak_rss_bytes = total_peak;
        t_comm_ms /= cfg.reps;
        dot::finalize_timings(result, cfg.n);
        if (cfg.verify) {
            // Phát lại toàn bộ dãy đúng thứ tự trên root, ngoài vùng đo và không cấp phát thêm.
            dot::set_reference(result, dot::kahan_sum(cfg.n, [](std::uint64_t i) {
                return static_cast<long double>(dot::gen_a(i)) *
                       static_cast<long double>(dot::gen_b(i));
            }));
        }
    }
    return result;
}
