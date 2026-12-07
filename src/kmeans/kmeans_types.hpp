#ifndef TTSS_KMEANS_TYPES_HPP
#define TTSS_KMEANS_TYPES_HPP

#include "common/cli.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ttss_kmeans {

using cli::OmpScheduleKind;

enum class KMeansVariant {
    Seq,
    SeqSimd,
    OmpCritical,
    OmpAtomic,
    OmpThreadLocal,
    OmpFusedPaddedSimd,
    Mpi
};

enum class InitMethod {
    Forgy,
    KMeansPP
};

enum class KMeansRunMode {
    FixedIter,
    Tol
};

struct KMeansIterStat {
    std::uint32_t iter = 0U;
    double sse = 0.0;
    std::uint64_t changed_points = 0ULL;
    double iter_ms = 0.0;
};

struct KMeansConfig {
    KMeansVariant variant = KMeansVariant::Seq;
    InitMethod init_method = InitMethod::Forgy;
    bool init_parallel = false;
    KMeansRunMode mode = KMeansRunMode::FixedIter;
    std::string input_path;
    std::uint64_t limit_n = 0ULL;
    std::uint64_t limit_d = 0ULL;
    std::uint64_t k = 32ULL;
    std::uint32_t max_iter = 20U;
    double tol = 1e-6;
    std::uint64_t seed = 42ULL;
    int threads = 1;
    OmpScheduleKind schedule = OmpScheduleKind::Static;
    int chunk = 0;
    bool record_sse_history = true;
};

struct KMeansResult {
    std::uint64_t n = 0ULL;
    std::uint64_t d = 0ULL;
    std::uint64_t k = 0ULL;
    std::uint32_t iters_done = 0U;
    bool converged = false;
    double final_sse = 0.0;
    double t_io_ms = 0.0;
    double t_init_ms = 0.0;
    double t_assign_ms = 0.0;
    double t_update_ms = 0.0;
    double t_comm_ms = 0.0;
    double t_compute_ms = 0.0;
    double t_total_ms = 0.0;
    double ms_per_iter = 0.0;
    std::uint64_t peak_rss_bytes = 0ULL;
    std::vector<std::uint64_t> labels;
    std::vector<double> centroids;
    std::vector<KMeansIterStat> history;
};

inline std::string_view to_string(KMeansVariant variant) noexcept {
    switch (variant) {
        case KMeansVariant::Seq: return "seq";
        case KMeansVariant::SeqSimd: return "seq_simd";
        case KMeansVariant::OmpCritical: return "omp_critical";
        case KMeansVariant::OmpAtomic: return "omp_atomic";
        case KMeansVariant::OmpThreadLocal: return "omp_thread_local";
        case KMeansVariant::OmpFusedPaddedSimd: return "omp_fused_padded_simd";
        case KMeansVariant::Mpi: return "mpi";
    }
    return "seq";
}

inline KMeansVariant parse_kmeans_variant(std::string_view sv) {
    if (sv == "seq") return KMeansVariant::Seq;
    if (sv == "seq_simd") return KMeansVariant::SeqSimd;
    if (sv == "omp_critical") return KMeansVariant::OmpCritical;
    if (sv == "omp_atomic") return KMeansVariant::OmpAtomic;
    if (sv == "omp_thread_local") return KMeansVariant::OmpThreadLocal;
    if (sv == "omp_fused_padded_simd") return KMeansVariant::OmpFusedPaddedSimd;
    if (sv == "mpi") return KMeansVariant::Mpi;
    throw std::invalid_argument("Unknown KMeansVariant: " + std::string(sv));
}

inline std::string_view to_string(InitMethod method) noexcept {
    switch (method) {
        case InitMethod::Forgy: return "forgy";
        case InitMethod::KMeansPP: return "kmeanspp";
    }
    return "forgy";
}

inline InitMethod parse_init_method(std::string_view sv) {
    if (sv == "forgy") return InitMethod::Forgy;
    if (sv == "kmeanspp") return InitMethod::KMeansPP;
    throw std::invalid_argument("Unknown InitMethod: " + std::string(sv));
}

inline std::string_view to_string(KMeansRunMode mode) noexcept {
    switch (mode) {
        case KMeansRunMode::FixedIter: return "fixed_iter";
        case KMeansRunMode::Tol: return "tol";
    }
    return "fixed_iter";
}

inline KMeansRunMode parse_kmeans_run_mode(std::string_view sv) {
    if (sv == "fixed_iter") return KMeansRunMode::FixedIter;
    if (sv == "tol") return KMeansRunMode::Tol;
    throw std::invalid_argument("Unknown KMeansRunMode: " + std::string(sv));
}

inline KMeansConfig make_kmeans_config(const cli::KMeansCliOptions& opts) {
    KMeansConfig cfg;
    cfg.variant = parse_kmeans_variant(opts.variant);
    cfg.init_method = parse_init_method(opts.init_method);
    cfg.init_parallel = opts.init_parallel;
    cfg.mode = parse_kmeans_run_mode(opts.mode);
    cfg.input_path = opts.input_path;
    cfg.limit_n = opts.limit_n;
    cfg.limit_d = opts.limit_d;
    cfg.k = opts.k;
    cfg.max_iter = opts.max_iter;
    cfg.tol = opts.tol;
    cfg.seed = opts.seed;
    cfg.threads = opts.threads;
    cfg.schedule = opts.schedule;
    cfg.chunk = opts.chunk;
    cfg.record_sse_history = true;
    return cfg;
}

inline void validate_kmeans_config(const KMeansConfig& cfg,
                                   std::uint64_t n,
                                   std::uint64_t d) {
    if (n == 0ULL || d == 0ULL) {
        throw std::invalid_argument("KMeans requires n >= 1 and d >= 1");
    }
    if (cfg.k == 0ULL || cfg.k > n) {
        throw std::invalid_argument("KMeans requires 1 <= k <= n");
    }
    if (cfg.max_iter < 1U) {
        throw std::invalid_argument("KMeans requires max_iter >= 1");
    }
    if (!std::isfinite(cfg.tol) || cfg.tol < 0.0) {
        throw std::invalid_argument("KMeans requires finite tol >= 0.0");
    }
    if (cfg.threads < 1) {
        throw std::invalid_argument("KMeans requires threads >= 1");
    }
    if (cfg.chunk < 0) {
        throw std::invalid_argument("KMeans requires chunk >= 0");
    }
    if ((cfg.variant == KMeansVariant::Seq || cfg.variant == KMeansVariant::SeqSimd) &&
        (cfg.threads != 1 || cfg.init_parallel)) {
        throw std::invalid_argument("Sequential KMeans requires threads == 1 and init_parallel == false");
    }
    if (cfg.variant == KMeansVariant::Mpi && cfg.init_parallel) {
        throw std::invalid_argument("MPI KMeans requires init_parallel == false");
    }
}

} // namespace ttss_kmeans

#endif // TTSS_KMEANS_TYPES_HPP
