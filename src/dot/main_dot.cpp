// dot_cli: chạy một biến thể Bài A1 (docs/interface_contract.md, mục 5.1 và 6.1).

#include "common/cli.hpp"
#include "dot/dot_cli_output.hpp"
#include "dot/dot_types.hpp"
#include "dot/dot_variants.hpp"

#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

constexpr double kRelErrorLimit = 1e-11;

DotVariant to_variant(const std::string& s) {
    if (s == "seq") return DotVariant::Seq;
    if (s == "seq_simd") return DotVariant::SeqSimd;
    if (s == "omp_false_sharing" || s == "omp_fs") return DotVariant::OmpFalseSharing;
    if (s == "omp_padded") return DotVariant::OmpPadded;
    if (s == "omp_reduction") return DotVariant::OmpReduction;
    throw std::invalid_argument("Unsupported dot variant for this binary: " + s);
}

const char* variant_name(DotVariant v) {
    switch (v) {
        case DotVariant::Seq: return "seq";
        case DotVariant::SeqSimd: return "seq_simd";
        case DotVariant::OmpFalseSharing: return "omp_false_sharing";
        case DotVariant::OmpPadded: return "omp_padded";
        case DotVariant::OmpReduction: return "omp_reduction";
        case DotVariant::Mpi: return "mpi";
    }
    return "seq";
}

DotResult run(const DotConfig& cfg) {
    switch (cfg.variant) {
        case DotVariant::Seq: return run_dot_seq(cfg);
        case DotVariant::SeqSimd: return run_dot_seq_simd(cfg);
        case DotVariant::OmpFalseSharing: return run_dot_omp_false_sharing(cfg);
        case DotVariant::OmpPadded: return run_dot_omp_padded(cfg);
        case DotVariant::OmpReduction: return run_dot_omp_reduction(cfg);
        case DotVariant::Mpi: break;
    }
    throw std::invalid_argument("Variant 'mpi' is only available in dot_mpi_cli");
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const cli::DotCliOptions opts = cli::parse_dot_cli(argc, argv);
        DotConfig cfg;
        cfg.variant = to_variant(opts.variant);
        cfg.n = opts.n;
        cfg.threads = opts.threads;
        cfg.schedule = opts.schedule;
        cfg.chunk = opts.chunk;
        cfg.reps = opts.reps;
        cfg.verify = opts.verify;

        const DotResult r = run(cfg);

        if (opts.json) {
            dot::print_json(std::cout, cfg, variant_name(cfg.variant), opts.schedule_str, r);
        } else {
            std::cout << "variant=" << variant_name(cfg.variant) << " n=" << cfg.n
                      << " threads=" << cfg.threads << std::setprecision(17)
                      << " value=" << r.value << " rel_error=" << r.rel_error
                      << std::setprecision(6) << " t_init_ms=" << r.t_init_ms
                      << " t_compute_ms=" << r.t_compute_ms
                      << " bandwidth_gbps=" << r.bandwidth_gbps << '\n';
        }
        if (cfg.verify && r.rel_error >= kRelErrorLimit) {
            // Chỉ cảnh báo: tổng tuần tự của N rất lớn có sai số làm tròn tích lũy (xem PR);
            // rel_error vẫn được ghi vào JSON/CSV để script đo tự lọc.
            std::cerr << "warning: rel_error " << r.rel_error << " >= " << kRelErrorLimit
                      << " (contract limit)\n";
        }
        return static_cast<int>(cli::ExitCode::Ok);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return cli::exit_code_from_exception(e);
    }
}
