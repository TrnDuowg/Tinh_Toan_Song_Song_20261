#include <mpi.h>

#include "common/bin_io.hpp"
#include "common/cli.hpp"
#include "common/memory.hpp"
#include "common/timer.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

void record_failure(int& local_failures, int rank, const char* expr, int line,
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

template <typename ExceptionT, typename Fn>
void expect_mpi_throw_exit(int& local_failures, int rank, Fn&& fn,
                           int expected_exit, const char* label) {
    try {
        fn();
        record_failure(local_failures, rank, label, __LINE__,
                       "expected exception, none thrown");
    } catch (const ExceptionT& e) {
        const int code = cli::exit_code_from_exception(e);
        if (code != expected_exit) {
            record_failure(local_failures, rank, label, __LINE__,
                           "expected exit " + std::to_string(expected_exit) +
                               ", got " + std::to_string(code));
        }
    } catch (const std::exception& e) {
        record_failure(local_failures, rank, label, __LINE__,
                       std::string("unexpected exception: ") + e.what());
    }
}

class Rank0TempFileGuard {
public:
    Rank0TempFileGuard(bool is_owner, std::filesystem::path p)
        : is_owner_(is_owner), path_(std::move(p)) {}

    ~Rank0TempFileGuard() {
        if (is_owner_) {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
    }

    Rank0TempFileGuard(const Rank0TempFileGuard&) = delete;
    Rank0TempFileGuard& operator=(const Rank0TempFileGuard&) = delete;

    const std::filesystem::path& path() const noexcept { return path_; }
    std::string str() const { return path_.string(); }

private:
    bool is_owner_;
    std::filesystem::path path_;
};

cli::DotCliOptions parse_dot_args(const std::vector<std::string>& args,
                                  int comm_size) {
    std::vector<const char*> ptrs;
    ptrs.reserve(args.size());
    for (const auto& s : args) {
        ptrs.push_back(s.c_str());
    }
    return cli::parse_dot_cli(static_cast<int>(ptrs.size()), ptrs.data(),
                              cli::current_build_target(), comm_size);
}

cli::KMeansCliOptions parse_kmeans_args(const std::vector<std::string>& args,
                                        int comm_size) {
    std::vector<const char*> ptrs;
    ptrs.reserve(args.size());
    for (const auto& s : args) {
        ptrs.push_back(s.c_str());
    }
    return cli::parse_kmeans_cli(static_cast<int>(ptrs.size()), ptrs.data(),
                                 cli::current_build_target(), comm_size);
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    int local_failures = 0;

    // 1. Verify BuildTarget::Mpi active
    MPI_CHECK(cli::current_build_target() == cli::BuildTarget::Mpi);
    MPI_CHECK(comm_size >= 1);

    // 2. CLI contract under Mpi target
    {
        auto d_omitted = parse_dot_args({"dot_mpi_cli", "--variant", "mpi"}, comm_size);
        MPI_CHECK(d_omitted.variant == "mpi");
        MPI_CHECK(d_omitted.threads == comm_size);
        MPI_CHECK(d_omitted.schedule_str == "mpi");
        MPI_CHECK(d_omitted.chunk == 0);
        cli::validate_dot_cli(d_omitted, cli::BuildTarget::Mpi, comm_size);
        MPI_CHECK(d_omitted.threads == comm_size && d_omitted.schedule_str == "mpi");

        const auto d_t1 = parse_dot_args(
            {"dot_mpi_cli", "--variant=mpi", "--threads=1"}, comm_size);
        MPI_CHECK(d_t1.threads == comm_size && d_t1.schedule_str == "mpi");

        const auto d_tp = parse_dot_args(
            {"dot_mpi_cli", "--variant", "mpi", "--threads",
             std::to_string(comm_size), "--schedule", "dynamic", "--chunk", "16"},
            comm_size);
        MPI_CHECK(d_tp.threads == comm_size &&
                  d_tp.schedule == cli::OmpScheduleKind::Static &&
                  d_tp.schedule_str == "mpi" && d_tp.chunk == 0);

        auto km_omitted = parse_kmeans_args(
            {"kmeans_mpi_cli", "--input", "in.bin", "--variant", "mpi", "--k", "4"},
            comm_size);
        MPI_CHECK(km_omitted.threads == comm_size);
        MPI_CHECK(km_omitted.schedule_str == "mpi");
        MPI_CHECK(km_omitted.chunk == 0);
        cli::validate_kmeans_cli(km_omitted, cli::BuildTarget::Mpi, comm_size);
        MPI_CHECK(km_omitted.threads == comm_size && km_omitted.schedule_str == "mpi");

        const auto km_t1 = parse_kmeans_args(
            {"kmeans_mpi_cli", "--input=in.bin", "--variant=mpi", "--k=4",
             "--threads=1"},
            comm_size);
        MPI_CHECK(km_t1.threads == comm_size && km_t1.schedule_str == "mpi");

        const auto km_tp = parse_kmeans_args(
            {"kmeans_mpi_cli", "--input=in.bin", "--variant=mpi", "--k=4",
             "--threads=" + std::to_string(comm_size), "--schedule=guided", "--chunk=8"},
            comm_size);
        MPI_CHECK(km_tp.threads == comm_size &&
                  km_tp.schedule == cli::OmpScheduleKind::Static &&
                  km_tp.schedule_str == "mpi" && km_tp.chunk == 0);

        expect_mpi_throw_exit<std::invalid_argument>(
            local_failures, rank,
            [&]() { (void)parse_dot_args({"dot_mpi_cli", "--variant", "seq"}, comm_size); },
            2, "mpi dot --variant seq");
        expect_mpi_throw_exit<std::invalid_argument>(
            local_failures, rank,
            [&]() { (void)parse_dot_args({"dot_mpi_cli", "--variant", "omp_reduction"}, comm_size); },
            2, "mpi dot --variant omp_reduction");
        expect_mpi_throw_exit<std::invalid_argument>(
            local_failures, rank,
            [&]() { (void)parse_dot_args({"dot_mpi_cli", "--variant", "mpi", "--schedule", "mpi"}, comm_size); },
            2, "mpi dot --schedule mpi");
        expect_mpi_throw_exit<std::invalid_argument>(
            local_failures, rank,
            [&]() { (void)parse_dot_args({"dot_mpi_cli", "--variant", "mpi", "--threads", "999"}, comm_size); },
            2, "mpi dot --threads 999");

        expect_mpi_throw_exit<std::invalid_argument>(
            local_failures, rank,
            [&]() { (void)parse_kmeans_args({"kmeans_mpi_cli", "--input", "in.bin", "--variant", "seq", "--k", "4"}, comm_size); },
            2, "mpi kmeans --variant seq");
        expect_mpi_throw_exit<std::invalid_argument>(
            local_failures, rank,
            [&]() { (void)parse_kmeans_args({"kmeans_mpi_cli", "--input", "in.bin", "--variant", "omp_critical", "--k", "4"}, comm_size); },
            2, "mpi kmeans --variant omp_critical");
        expect_mpi_throw_exit<std::invalid_argument>(
            local_failures, rank,
            [&]() { (void)parse_kmeans_args({"kmeans_mpi_cli", "--input", "in.bin", "--variant", "mpi", "--k", "4", "--init-omp", "1"}, comm_size); },
            2, "mpi kmeans --init-omp 1");
        expect_mpi_throw_exit<std::invalid_argument>(
            local_failures, rank,
            [&]() { (void)parse_kmeans_args({"kmeans_mpi_cli", "--input", "in.bin", "--variant", "mpi", "--k", "4", "--threads", "999"}, comm_size); },
            2, "mpi kmeans --threads 999");
    }

    // 3. Peak RSS per rank & MPI_Reduce(SUM) to rank 0
    {
        constexpr std::size_t kElems = 512ULL * 1024ULL; // 4 MiB
        std::vector<double> rank_buf(kElems, static_cast<double>(rank + 1));
        volatile double sink = 0.0;
        double acc = 0.0;
        for (std::size_t i = 0; i < kElems; i += 256U) {
            acc += rank_buf[i];
        }
        sink = acc;
        (void)sink;

        const std::uint64_t local_rss = memory::get_peak_rss_bytes();
        MPI_CHECK(local_rss > 0ULL);

        std::uint64_t total_rss = 0ULL;
        const int rc = MPI_Reduce(&local_rss, &total_rss, 1, MPI_UINT64_T,
                                  MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_CHECK(rc == MPI_SUCCESS);
        if (rank == 0) {
            MPI_CHECK(total_rss >= local_rss);
            MPI_CHECK(total_rss >=
                      static_cast<std::uint64_t>(comm_size) * 4ULL * 1024ULL * 1024ULL);
        }
    }

    // 4. Rank-0 bin_io::load_matrix with MPI_Barrier fencing
    {
        const auto ticks = static_cast<std::uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const std::filesystem::path tmp_path =
            std::filesystem::temp_directory_path() /
            ("ttss_mpi_common_" + std::to_string(ticks) + ".bin");

        Rank0TempFileGuard guard(rank == 0, tmp_path);

        if (rank == 0) {
            bin_io::BinHeader hdr{};
            std::memcpy(hdr.magic, "TTSS", 4);
            hdr.version = 1U;
            hdr.num_points = 3ULL;
            hdr.num_dims = 2ULL;
            const std::vector<double> vals = {1.0, 2.0, 3.5, -4.5, 5.25, 6.75};

            std::ofstream ofs(guard.path(), std::ios::binary | std::ios::trunc);
            MPI_CHECK(ofs.is_open());
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(vals.data()),
                      static_cast<std::streamsize>(vals.size() * sizeof(double)));
            ofs.flush();
            MPI_CHECK(ofs.good());
        }

        MPI_Barrier(MPI_COMM_WORLD);

        if (rank == 0) {
            const bin_io::MatrixData full = bin_io::load_matrix(guard.str());
            MPI_CHECK(full.n == 3ULL && full.d == 2ULL);
            MPI_CHECK(full.data == std::vector<double>({1.0, 2.0, 3.5, -4.5, 5.25, 6.75}));

            const bin_io::MatrixData sliced = bin_io::load_matrix(guard.str(), 2ULL, 1ULL);
            MPI_CHECK(sliced.n == 2ULL && sliced.d == 1ULL);
            MPI_CHECK(sliced.data == std::vector<double>({1.0, 3.5}));

            expect_mpi_throw_exit<std::invalid_argument>(
                local_failures, rank,
                [&]() { (void)bin_io::load_matrix(guard.str(), 4ULL, 0ULL); },
                2, "rank 0 out-of-bounds slice");
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }

    // 5. timer::Stopwatch around MPI_Barrier + guarded OpenMP/SIMD compile check
    {
        timer::Stopwatch sw;
        MPI_CHECK(sw.elapsed_ms() == 0.0);
        sw.start();
        MPI_Barrier(MPI_COMM_WORLD);
        const double ms = sw.stop_ms();
        MPI_CHECK(std::isfinite(ms) && ms >= 0.0);

        constexpr std::size_t kLen = 128U;
        std::vector<double> buf(kLen, 2.0);
        double simd_sum = 0.0;
#if defined(_OPENMP) || defined(_OPENMP_SIMD)
#pragma omp simd reduction(+ : simd_sum)
#endif
        for (std::size_t i = 0; i < kLen; ++i) {
            simd_sum += buf[i];
        }
        MPI_CHECK(std::abs(simd_sum - 256.0) < 1e-9);

        double omp_sum = 0.0;
#ifdef _OPENMP
        int t = omp_get_max_threads();
        MPI_CHECK(t >= 1);
#pragma omp parallel default(none) shared(buf, kLen) reduction(+ : omp_sum)
        {
#pragma omp for schedule(static)
            for (std::size_t i = 0; i < kLen; ++i) {
                omp_sum += buf[i];
            }
        }
#else
        for (std::size_t i = 0; i < kLen; ++i) {
            omp_sum += buf[i];
        }
#endif
        MPI_CHECK(std::abs(omp_sum - 256.0) < 1e-9);
    }

    int total_failures = 0;
    MPI_Allreduce(&local_failures, &total_failures, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);

    if (rank == 0) {
        if (total_failures > 0) {
            std::cerr << "[FAIL] test_common_mpi finished with "
                      << total_failures << " failure(s)\n";
        } else {
            std::cout << "[PASS] test_common_mpi (ranks=" << comm_size << ")\n";
        }
    }

    MPI_Finalize();
    return (total_failures == 0) ? 0 : 1;
}
