#ifndef TTSS_DOT_DOT_CLI_OUTPUT_HPP
#define TTSS_DOT_DOT_CLI_OUTPUT_HPP

#include "dot/dot_types.hpp"

#include <iomanip>
#include <cstdlib>
#include <limits>
#include <ostream>
#include <string_view>

namespace dot {

inline void print_json(std::ostream& os, const DotConfig& cfg, std::string_view variant,
                       std::string_view schedule, const DotResult& r,
                       const double* t_comm_ms = nullptr) {
    const char* setting = std::getenv("TTSS_A1_FULL_PRECISION_JSON");
    const bool full_precision = setting && std::string_view(setting) == "1";
    if (full_precision) {
        os << std::defaultfloat << std::setprecision(std::numeric_limits<double>::max_digits10);
    } else {
        os << std::fixed << std::setprecision(6);
    }
    os << "{\n"
       << "  \"problem\": \"A1-Dot\",\n"
       << "  \"variant\": \"" << variant << "\",\n"
       << "  \"n\": " << cfg.n << ",\n"
       << "  \"threads\": " << cfg.threads << ",\n"
       << "  \"schedule\": \"" << schedule << "\",\n"
       << "  \"chunk\": " << cfg.chunk << ",\n"
       << "  \"reps\": " << cfg.reps << ",\n"
       << "  \"t_io_ms\": " << r.t_io_ms << ",\n"
       << "  \"t_init_ms\": " << r.t_init_ms << ",\n"
       << "  \"t_compute_ms\": " << r.t_compute_ms << ",\n"
       << "  \"t_total_ms\": " << r.t_total_ms << ",\n"
       << "  \"bandwidth_gbps\": " << r.bandwidth_gbps << ",\n";
    os << std::defaultfloat << std::setprecision(17);
    os << "  \"value\": " << r.value << ",\n"
       << "  \"ref_value\": " << r.ref_value << ",\n"
       << "  \"rel_error\": " << r.rel_error << ",\n"
       << "  \"peak_rss_bytes\": " << r.peak_rss_bytes;
    if (full_precision && t_comm_ms) {
        os << ",\n  \"t_comm_ms\": " << *t_comm_ms;
    }
    os << "\n}\n";
}

} // namespace dot

#endif // TTSS_DOT_DOT_CLI_OUTPUT_HPP
