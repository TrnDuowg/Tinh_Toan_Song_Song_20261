// kmeans_cli: run an A2 K-means variant (docs/interface_contract.md §5.2, §5.3, §6.1).
// @spec docs/interface_contract.md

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

ttss_kmeans::KMeansResult dispatch_runner(const bin_io::MatrixData& matrix,
                                           const ttss_kmeans::KMeansConfig& cfg) {
    switch (cfg.variant) {
        case ttss_kmeans::KMeansVariant::Seq:
            return ttss_kmeans::run_kmeans_seq(matrix, cfg);
        case ttss_kmeans::KMeansVariant::SeqSimd:
            return ttss_kmeans::run_kmeans_seq_simd(matrix, cfg);
        case ttss_kmeans::KMeansVariant::OmpCritical:
        case ttss_kmeans::KMeansVariant::OmpAtomic:
        case ttss_kmeans::KMeansVariant::OmpThreadLocal:
        case ttss_kmeans::KMeansVariant::OmpFusedPaddedSimd:
            return ttss_kmeans::run_kmeans_omp(matrix, cfg);
        case ttss_kmeans::KMeansVariant::Mpi:
            break;
    }
    throw std::invalid_argument("Variant 'mpi' is only available in kmeans_mpi_cli");
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const cli::KMeansCliOptions opts = cli::parse_kmeans_cli(argc, argv);
        const ttss_kmeans::KMeansConfig cfg = ttss_kmeans::make_kmeans_config(opts);
        if (cfg.variant == ttss_kmeans::KMeansVariant::Mpi) {
            throw std::invalid_argument("Variant 'mpi' is only available in kmeans_mpi_cli");
        }

        const auto io_start = timer::now();
        const bin_io::MatrixData matrix =
            bin_io::load_matrix(opts.input_path, opts.limit_n, opts.limit_d);
        const double io_ms = timer::elapsed_ms(io_start, timer::now());

        ttss_kmeans::KMeansResult res = dispatch_runner(matrix, cfg);
        res.t_io_ms = io_ms;
        res.t_total_ms = res.t_io_ms + res.t_init_ms + res.t_compute_ms;

        // Write --sse-log after compute timing and peak RSS settle, before printing JSON.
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
            return static_cast<int>(cli::ExitCode::SystemOrIoError);
        }
        return static_cast<int>(cli::ExitCode::Ok);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return cli::exit_code_from_exception(e);
    } catch (...) {
        std::cerr << "error: unknown exception\n";
        return static_cast<int>(cli::ExitCode::SystemOrIoError);
    }
}
