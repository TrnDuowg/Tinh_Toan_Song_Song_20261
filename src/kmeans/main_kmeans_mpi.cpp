// kmeans_mpi_cli: run distributed-memory A2 K-means (docs/interface_contract.md §5.2, §5.3, §6.1).
// @spec docs/interface_contract.md

#include <mpi.h>

#include "common/bin_io.hpp"
#include "common/cli.hpp"
#include "common/timer.hpp"
#include "kmeans/kmeans_common.hpp"
#include "kmeans/kmeans_types.hpp"
#include "kmeans/kmeans_variants.hpp"
#include "kmeans/sse_log.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

class MpiSessionGuard {
public:
    MpiSessionGuard(int& argc, char**& argv) {
        MPI_Init(&argc, &argv);
    }

    ~MpiSessionGuard() {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) {
            MPI_Finalize();
        }
    }

    MpiSessionGuard(const MpiSessionGuard&) = delete;
    MpiSessionGuard& operator=(const MpiSessionGuard&) = delete;
};

} // namespace

int main(int argc, char* argv[]) {
    MpiSessionGuard mpi_guard(argc, argv);

    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    cli::KMeansCliOptions opts;
    ttss_kmeans::KMeansConfig cfg;
    int cli_exit = static_cast<int>(cli::ExitCode::Ok);
    try {
        opts = cli::parse_kmeans_cli(argc, argv, cli::BuildTarget::Mpi, comm_size);
        cfg = ttss_kmeans::make_kmeans_config(opts);
    } catch (const std::exception& e) {
        if (rank == 0) {
            std::cerr << "error: " << e.what() << '\n';
        }
        cli_exit = cli::exit_code_from_exception(e);
    } catch (...) {
        if (rank == 0) {
            std::cerr << "error: unknown CLI error\n";
        }
        cli_exit = static_cast<int>(cli::ExitCode::InvalidArgs);
    }
    if (cli_exit != static_cast<int>(cli::ExitCode::Ok)) {
        return cli_exit;
    }

    // Rank 0 reads the input matrix and broadcasts any load failure so all ranks exit cleanly.
    bin_io::MatrixData matrix;
    double io_ms = 0.0;
    int io_exit = static_cast<int>(cli::ExitCode::Ok);
    if (rank == 0) {
        try {
            const auto io_start = timer::now();
            matrix = bin_io::load_matrix(opts.input_path, opts.limit_n, opts.limit_d);
            io_ms = timer::elapsed_ms(io_start, timer::now());
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << '\n';
            io_exit = cli::exit_code_from_exception(e);
        } catch (...) {
            std::cerr << "error: unknown I/O exception\n";
            io_exit = static_cast<int>(cli::ExitCode::SystemOrIoError);
        }
    }
    MPI_Bcast(&io_exit, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (io_exit != static_cast<int>(cli::ExitCode::Ok)) {
        return io_exit;
    }

    ttss_kmeans::KMeansResult res;
    int run_exit = static_cast<int>(cli::ExitCode::Ok);
    try {
        res = ttss_kmeans::run_kmeans_mpi((rank == 0) ? &matrix : nullptr, cfg);
    } catch (const std::exception& e) {
        if (rank == 0) {
            std::cerr << "error: " << e.what() << '\n';
        }
        run_exit = cli::exit_code_from_exception(e);
    } catch (...) {
        if (rank == 0) {
            std::cerr << "error: unknown runtime exception\n";
        }
        run_exit = static_cast<int>(cli::ExitCode::SystemOrIoError);
    }
    if (run_exit != static_cast<int>(cli::ExitCode::Ok)) {
        return run_exit;
    }

    // Rank 0 only writes --sse-log and stdout, then broadcasts exit code before MPI_Finalize().
    int final_exit = static_cast<int>(cli::ExitCode::Ok);
    if (rank == 0) {
        try {
            res.t_io_ms = io_ms;
            res.t_total_ms = res.t_io_ms + res.t_init_ms + res.t_compute_ms;

            if (!opts.sse_log_path.empty()) {
                ttss_kmeans::write_sse_log(opts.sse_log_path, res.history);
            }

            if (opts.json) {
                ttss_kmeans::detail::print_kmeans_json(std::cout, cfg, opts.schedule_str, res);
            } else {
                ttss_kmeans::detail::print_kmeans_summary(std::cout, cfg, res);
            }
            std::cout.flush();
            if (!std::cout) {
                std::cerr << "error: failed writing output stream\n";
                final_exit = static_cast<int>(cli::ExitCode::SystemOrIoError);
            }
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << '\n';
            final_exit = cli::exit_code_from_exception(e);
        } catch (...) {
            std::cerr << "error: unknown output exception\n";
            final_exit = static_cast<int>(cli::ExitCode::SystemOrIoError);
        }
    }
    MPI_Bcast(&final_exit, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return final_exit;
}
