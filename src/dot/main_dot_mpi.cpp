// dot_mpi_cli: chạy A1 trên MPI_COMM_WORLD, chỉ rank 0 xuất kết quả.
#include <mpi.h>

#include "common/cli.hpp"
#include "dot/dot_cli_output.hpp"
#include "dot/dot_variants.hpp"

#include <exception>
#include <iomanip>
#include <iostream>

namespace {

int run_cli(int argc, char** argv, int rank, int comm_size) {
    cli::DotCliOptions opts;
    int local_exit = 0;
    try {
        opts = cli::parse_dot_cli(argc, argv, cli::BuildTarget::Mpi, comm_size);
    } catch (const std::exception& e) {
        if (rank == 0) {
            std::cerr << "error: " << e.what() << '\n';
        }
        local_exit = cli::exit_code_from_exception(e);
    }

    int exit_code = 0;
    MPI_Allreduce(&local_exit, &exit_code, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (exit_code != 0) {
        if (rank == 0 && local_exit == 0) {
            std::cerr << "error: A1 MPI argument parsing failed on another rank\n";
        }
        return exit_code;
    }

    DotConfig cfg;
    cfg.variant = DotVariant::Mpi;
    cfg.n = opts.n;
    cfg.threads = opts.threads;
    cfg.reps = opts.reps;
    cfg.verify = opts.verify;

    try {
        double t_comm_ms = 0.0;
        const DotResult result = run_dot_mpi(cfg, t_comm_ms);
        if (rank == 0) {
            if (opts.json) {
                dot::print_json(std::cout, cfg, "mpi", opts.schedule_str, result, &t_comm_ms);
            } else {
                std::cout << "variant=mpi n=" << cfg.n << " threads=" << cfg.threads
                          << std::setprecision(17) << " value=" << result.value
                          << " ref_value=" << result.ref_value << " rel_error=" << result.rel_error
                          << std::setprecision(6) << " t_init_ms=" << result.t_init_ms
                          << " t_compute_ms=" << result.t_compute_ms << " t_comm_ms=" << t_comm_ms
                          << " t_total_ms=" << result.t_total_ms
                          << " bandwidth_gbps=" << result.bandwidth_gbps
                          << " peak_rss_bytes=" << result.peak_rss_bytes << '\n';
            }
            std::cout.flush();
            if (!std::cout) {
                std::cerr << "error: failed writing output stream\n";
                local_exit = static_cast<int>(cli::ExitCode::SystemOrIoError);
            }
        }
    } catch (const std::exception& e) {
        if (rank == 0) {
            std::cerr << "error: " << e.what() << '\n';
        }
        local_exit = cli::exit_code_from_exception(e);
    }
    MPI_Allreduce(&local_exit, &exit_code, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    return exit_code;
}

} // namespace

int main(int argc, char** argv) {
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        return static_cast<int>(cli::ExitCode::SystemOrIoError);
    }

    int rank = 0;
    int comm_size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    const int exit_code = run_cli(argc, argv, rank, comm_size);
    return MPI_Finalize() == MPI_SUCCESS ? exit_code : static_cast<int>(cli::ExitCode::SystemOrIoError);
}
