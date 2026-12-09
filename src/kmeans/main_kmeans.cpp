// kmeans_cli: run an A2 K-means variant (docs/interface_contract.md §5.2, §5.3, §6.1).
// @spec docs/interface_contract.md

#include "common/bin_io.hpp"
#include "common/cli.hpp"
#include "common/timer.hpp"
#include "kmeans/kmeans_types.hpp"
#include "kmeans/kmeans_variants.hpp"
#include "kmeans/sse_log.hpp"

#include <exception>
#include <iomanip>
#include <iostream>
#include <locale>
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

void print_json(std::ostream& os,
                const ttss_kmeans::KMeansConfig& cfg,
                const std::string& schedule,
                const ttss_kmeans::KMeansResult& r) {
    os.imbue(std::locale::classic());
    os << "{\n"
       << "  \"problem\": \"A2-KMeans\",\n"
       << "  \"variant\": \"" << ttss_kmeans::to_string(cfg.variant) << "\",\n"
       << "  \"init_method\": \"" << ttss_kmeans::to_string(cfg.init_method) << "\",\n"
       << "  \"init_parallel\": " << (cfg.init_parallel ? "true" : "false") << ",\n"
       << "  \"mode\": \"" << ttss_kmeans::to_string(cfg.mode) << "\",\n"
       << "  \"max_iter\": " << cfg.max_iter << ",\n"
       << std::defaultfloat << std::setprecision(17)
       << "  \"tol\": " << cfg.tol << ",\n"
       << "  \"schedule\": \"" << schedule << "\",\n"
       << "  \"chunk\": " << cfg.chunk << ",\n"
       << "  \"n\": " << r.n << ",\n"
       << "  \"d\": " << r.d << ",\n"
       << "  \"k\": " << r.k << ",\n"
       << "  \"threads\": " << cfg.threads << ",\n"
       << "  \"seed\": " << cfg.seed << ",\n"
       << "  \"iters_done\": " << r.iters_done << ",\n"
       << "  \"converged\": " << (r.converged ? "true" : "false") << ",\n"
       << std::fixed << std::setprecision(6)
       << "  \"t_io_ms\": " << r.t_io_ms << ",\n"
       << "  \"t_init_ms\": " << r.t_init_ms << ",\n"
       << "  \"t_assign_ms\": " << r.t_assign_ms << ",\n"
       << "  \"t_update_ms\": " << r.t_update_ms << ",\n"
       << "  \"t_comm_ms\": " << r.t_comm_ms << ",\n"
       << "  \"t_compute_ms\": " << r.t_compute_ms << ",\n"
       << "  \"t_total_ms\": " << r.t_total_ms << ",\n"
       << "  \"ms_per_iter\": " << r.ms_per_iter << ",\n"
       << std::defaultfloat << std::setprecision(17)
       << "  \"final_sse\": " << r.final_sse << ",\n"
       << "  \"peak_rss_bytes\": " << r.peak_rss_bytes << "\n"
       << "}\n";
}

void print_summary(std::ostream& os,
                   const ttss_kmeans::KMeansConfig& cfg,
                   const ttss_kmeans::KMeansResult& r) {
    os.imbue(std::locale::classic());
    os << "variant=" << ttss_kmeans::to_string(cfg.variant)
       << " n=" << r.n
       << " d=" << r.d
       << " k=" << r.k
       << " threads=" << cfg.threads
       << " iters_done=" << r.iters_done
       << " converged=" << (r.converged ? "true" : "false")
       << std::defaultfloat << std::setprecision(17)
       << " final_sse=" << r.final_sse
       << std::fixed << std::setprecision(6)
       << " t_io_ms=" << r.t_io_ms
       << " t_init_ms=" << r.t_init_ms
       << " t_compute_ms=" << r.t_compute_ms
       << " t_total_ms=" << r.t_total_ms
       << " peak_rss_bytes=" << r.peak_rss_bytes << '\n';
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
            print_json(std::cout, cfg, opts.schedule_str, res);
        } else {
            print_summary(std::cout, cfg, res);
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
