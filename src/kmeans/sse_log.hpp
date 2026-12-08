#ifndef TTSS_KMEANS_SSE_LOG_HPP
#define TTSS_KMEANS_SSE_LOG_HPP

#include "kmeans/kmeans_types.hpp"

#include <cmath>
#include <fstream>
#include <ios>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <vector>

namespace ttss_kmeans {

/**
 * Writes the per-iteration history as CSV `iter,sse,changed_points,iter_ms` (LF, 17 significant
 * digits so doubles round-trip bitwise). Call it only after the runner has returned, so the file
 * I/O never lands inside t_compute_ms (T17). Throws std::runtime_error (CLI exit code 1).
 */
inline void write_sse_log(const std::string& path, const std::vector<KMeansIterStat>& history) {
    // Validate first so a bad history never leaves a half-written file behind.
    for (const KMeansIterStat& stat : history) {
        if (!std::isfinite(stat.sse) || !std::isfinite(stat.iter_ms)) {
            throw std::runtime_error("Non-finite value in SSE history at iter " +
                                     std::to_string(stat.iter));
        }
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Cannot open --sse-log file: " + path);
    }
    out.imbue(std::locale::classic());
    out.precision(std::numeric_limits<double>::max_digits10);

    out << "iter,sse,changed_points,iter_ms\n";
    for (const KMeansIterStat& stat : history) {
        out << stat.iter << ',' << stat.sse << ',' << stat.changed_points << ',' << stat.iter_ms
            << '\n';
    }

    out.flush();
    out.close();
    if (!out) {
        throw std::runtime_error("Failed writing --sse-log file: " + path);
    }
}

} // namespace ttss_kmeans

#endif // TTSS_KMEANS_SSE_LOG_HPP
