#ifndef TTSS_COMMON_CLI_HPP
#define TTSS_COMMON_CLI_HPP

#include "bin_io.hpp"

#include <cctype>
#include <cstddef>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>

#if (defined(TARGET_SEQ) ? 1 : 0) + (defined(TARGET_SEQ_SIMD) ? 1 : 0) + \
    (defined(TARGET_OMP) ? 1 : 0) + (defined(TARGET_MPI) ? 1 : 0) + \
    (defined(TARGET_DEBUG) ? 1 : 0) + (defined(TARGET_ASAN) ? 1 : 0) > 1
#error "Multiple TARGET_* macros defined; at most one TARGET_* macro is allowed"
#endif

namespace cli {

enum class ExitCode : int {
    Ok = 0,
    SystemOrIoError = 1,
    InvalidArgs = 2,
    InvalidBinData = 3
};

inline int exit_code_from_exception(const std::exception& e) noexcept {
    if (dynamic_cast<const bin_io::BinFormatError*>(&e) != nullptr) {
        return static_cast<int>(ExitCode::InvalidBinData);
    }
    if (dynamic_cast<const std::invalid_argument*>(&e) != nullptr ||
        dynamic_cast<const std::logic_error*>(&e) != nullptr) {
        return static_cast<int>(ExitCode::InvalidArgs);
    }
    if (dynamic_cast<const std::bad_alloc*>(&e) != nullptr ||
        dynamic_cast<const std::system_error*>(&e) != nullptr ||
        dynamic_cast<const std::runtime_error*>(&e) != nullptr) {
        return static_cast<int>(ExitCode::SystemOrIoError);
    }
    return static_cast<int>(ExitCode::SystemOrIoError);
}

enum class BuildTarget {
    Seq,
    SeqSimd,
    Omp,
    Mpi,
    Debug,
    Asan
};

constexpr BuildTarget current_build_target() noexcept {
#if defined(TARGET_SEQ)
    return BuildTarget::Seq;
#elif defined(TARGET_SEQ_SIMD)
    return BuildTarget::SeqSimd;
#elif defined(TARGET_OMP)
    return BuildTarget::Omp;
#elif defined(TARGET_MPI)
    return BuildTarget::Mpi;
#elif defined(TARGET_DEBUG)
    return BuildTarget::Debug;
#elif defined(TARGET_ASAN)
    return BuildTarget::Asan;
#elif defined(_OPENMP)
    return BuildTarget::Omp;
#elif defined(_OPENMP_SIMD)
    return BuildTarget::SeqSimd;
#else
    return BuildTarget::Seq;
#endif
}

inline std::string_view to_string(BuildTarget t) noexcept {
    switch (t) {
        case BuildTarget::Seq: return "seq";
        case BuildTarget::SeqSimd: return "seq_simd";
        case BuildTarget::Omp: return "omp";
        case BuildTarget::Mpi: return "mpi";
        case BuildTarget::Debug: return "debug";
        case BuildTarget::Asan: return "asan";
    }
    return "seq";
}

enum class OmpScheduleKind {
    Static,
    Dynamic,
    Guided
};

struct DotCliOptions {
    std::string variant;
    std::uint64_t n = 1000000ULL;
    int threads = 1;
    OmpScheduleKind schedule = OmpScheduleKind::Static;
    std::string schedule_str = "static";
    int chunk = 0;
    std::uint32_t reps = 1U;
    bool verify = true;
    bool json = false;
};

struct KMeansCliOptions {
    std::string input_path;
    std::string variant;
    std::uint64_t k = 0ULL;
    std::uint64_t limit_n = 0ULL;
    std::uint64_t limit_d = 0ULL;
    std::string init_method = "forgy";
    bool init_parallel = false;
    std::string mode = "fixed_iter";
    std::uint32_t max_iter = 20U;
    double tol = 1e-6;
    std::uint64_t seed = 42ULL;
    int threads = 1;
    OmpScheduleKind schedule = OmpScheduleKind::Static;
    std::string schedule_str = "static";
    int chunk = 0;
    std::string sse_log_path;
    bool json = false;
};

namespace detail {

inline std::uint64_t parse_uint64(std::string_view sv) {
    if (sv.empty()) {
        throw std::invalid_argument("Expected unsigned integer, got empty value");
    }
    std::uint64_t value = 0ULL;
    for (char ch : sv) {
        if (ch < '0' || ch > '9') {
            throw std::invalid_argument("Invalid uint64 value: " + std::string(sv));
        }
        const auto digit = static_cast<std::uint64_t>(ch - '0');
        if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10ULL) {
            throw std::invalid_argument("uint64 value out of range: " + std::string(sv));
        }
        value = value * 10ULL + digit;
    }
    return value;
}

inline std::uint32_t parse_uint32(std::string_view sv) {
    const std::uint64_t v = parse_uint64(sv);
    if (v > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("uint32 value out of range: " + std::string(sv));
    }
    return static_cast<std::uint32_t>(v);
}

inline int parse_int(std::string_view sv) {
    if (sv.empty()) {
        throw std::invalid_argument("Expected integer, got empty value");
    }
    bool negative = false;
    std::size_t idx = 0U;
    if (sv[0] == '-') {
        negative = true;
        idx = 1U;
    }
    if (idx >= sv.size()) {
        throw std::invalid_argument("Invalid int value: " + std::string(sv));
    }
    const std::uint64_t max_mag = negative
        ? (static_cast<std::uint64_t>(std::numeric_limits<int>::max()) + 1ULL)
        : static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    std::uint64_t mag = 0ULL;
    for (; idx < sv.size(); ++idx) {
        const char ch = sv[idx];
        if (ch < '0' || ch > '9') {
            throw std::invalid_argument("Invalid int value: " + std::string(sv));
        }
        const auto digit = static_cast<std::uint64_t>(ch - '0');
        if (mag > (max_mag - digit) / 10ULL) {
            throw std::invalid_argument("int value out of range: " + std::string(sv));
        }
        mag = mag * 10ULL + digit;
    }
    if (negative) {
        if (mag == static_cast<std::uint64_t>(std::numeric_limits<int>::max()) + 1ULL) {
            return std::numeric_limits<int>::min();
        }
        return -static_cast<int>(mag);
    }
    return static_cast<int>(mag);
}

inline double parse_double(std::string_view sv) {
    if (sv.empty()) {
        throw std::invalid_argument("Expected double, got empty value");
    }
    if (std::isspace(static_cast<unsigned char>(sv.front())) ||
        std::isspace(static_cast<unsigned char>(sv.back()))) {
        throw std::invalid_argument("Whitespace is not allowed in double value: " + std::string(sv));
    }
    std::string copy(sv);
    char* end = nullptr;
    errno = 0;
    const double val = std::strtod(copy.c_str(), &end);
    if (end != copy.c_str() + copy.size()) {
        throw std::invalid_argument("Invalid double value: " + copy);
    }
    if (errno == ERANGE) {
        throw std::invalid_argument("Double value out of representable range: " + copy);
    }
    if (!std::isfinite(val)) {
        throw std::invalid_argument("Non-finite double value is not allowed: " + copy);
    }
    return val;
}

inline bool parse_bool01(std::string_view sv) {
    if (sv == "0") {
        return false;
    }
    if (sv == "1") {
        return true;
    }
    throw std::invalid_argument("Expected 0 or 1 for boolean flag, got: " + std::string(sv));
}

inline OmpScheduleKind parse_cli_schedule(std::string_view sv) {
    if (sv == "static") {
        return OmpScheduleKind::Static;
    }
    if (sv == "dynamic") {
        return OmpScheduleKind::Dynamic;
    }
    if (sv == "guided") {
        return OmpScheduleKind::Guided;
    }
    throw std::invalid_argument("Invalid --schedule value (expected static|dynamic|guided): " + std::string(sv));
}

inline bool is_flag_token(std::string_view sv) noexcept {
    return sv.size() >= 2U && sv[0] == '-' && sv[1] == '-';
}

inline void extract_flag_and_value(std::string_view token,
                                   std::string_view& out_flag,
                                   bool& out_has_inline_value,
                                   std::string_view& out_value) {
    if (!is_flag_token(token)) {
        throw std::invalid_argument("Unexpected positional argument: " + std::string(token));
    }
    const std::size_t eq_pos = token.find('=');
    if (eq_pos != std::string_view::npos) {
        out_flag = token.substr(0U, eq_pos);
        out_has_inline_value = true;
        out_value = token.substr(eq_pos + 1U);
    } else {
        out_flag = token;
        out_has_inline_value = false;
        out_value = std::string_view{};
    }
}

inline std::string_view require_flag_value(int argc,
                                           const char* const* argv,
                                           int& index,
                                           std::string_view flag,
                                           bool has_inline_value,
                                           std::string_view inline_value) {
    if (has_inline_value) {
        if (inline_value.empty()) {
            throw std::invalid_argument("Empty value for flag: " + std::string(flag));
        }
        return inline_value;
    }
    if (index + 1 >= argc) {
        throw std::invalid_argument("Missing value for flag: " + std::string(flag));
    }
    const std::string_view next(argv[index + 1]);
    if (is_flag_token(next)) {
        throw std::invalid_argument("Missing value for flag: " + std::string(flag));
    }
    if (next.empty()) {
        throw std::invalid_argument("Empty value for flag: " + std::string(flag));
    }
    ++index;
    return next;
}

} // namespace detail

inline void validate_dot_cli(DotCliOptions& opts,
                             BuildTarget target = current_build_target(),
                             int mpi_comm_size = 1) {
    if (opts.variant.empty()) {
        throw std::invalid_argument("Missing required --variant");
    }
    const bool valid_variant =
        (opts.variant == "seq") ||
        (opts.variant == "seq_simd") ||
        (opts.variant == "omp_false_sharing") ||
        (opts.variant == "omp_fs") ||
        (opts.variant == "omp_padded") ||
        (opts.variant == "omp_reduction") ||
        (opts.variant == "mpi");
    if (!valid_variant) {
        throw std::invalid_argument("Unknown dot --variant: " + opts.variant);
    }

    if (opts.threads < 1) {
        throw std::invalid_argument("--threads must be >= 1");
    }
    if (opts.chunk < 0) {
        throw std::invalid_argument("--chunk must be >= 0");
    }
    if (opts.reps < 1U) {
        throw std::invalid_argument("--reps must be >= 1");
    }

    if (opts.schedule_str == "static") {
        opts.schedule = OmpScheduleKind::Static;
    } else if (opts.schedule_str == "dynamic") {
        opts.schedule = OmpScheduleKind::Dynamic;
    } else if (opts.schedule_str == "guided") {
        opts.schedule = OmpScheduleKind::Guided;
    } else if (opts.schedule_str == "mpi" && target == BuildTarget::Mpi) {
        // Allowed for idempotent re-validation of normalized MPI options.
    } else {
        throw std::invalid_argument("Invalid --schedule: " + opts.schedule_str);
    }

    switch (target) {
        case BuildTarget::Seq:
            if (opts.variant != "seq" || opts.threads != 1) {
                throw std::invalid_argument("Build target 'seq' requires --variant seq and --threads 1");
            }
            break;
        case BuildTarget::SeqSimd:
            if (opts.variant != "seq_simd" || opts.threads != 1) {
                throw std::invalid_argument("Build target 'seq_simd' requires --variant seq_simd and --threads 1");
            }
            break;
        case BuildTarget::Omp:
        case BuildTarget::Debug:
        case BuildTarget::Asan:
            if (opts.variant != "omp_false_sharing" &&
                opts.variant != "omp_fs" &&
                opts.variant != "omp_padded" &&
                opts.variant != "omp_reduction") {
                throw std::invalid_argument("OpenMP/Debug/ASan target requires an omp_* dot variant");
            }
            break;
        case BuildTarget::Mpi:
            if (opts.variant != "mpi") {
                throw std::invalid_argument("Build target 'mpi' requires --variant mpi");
            }
            if (mpi_comm_size < 1) {
                throw std::invalid_argument("mpi_comm_size must be >= 1");
            }
            if (opts.threads != 1 && opts.threads != mpi_comm_size) {
                throw std::invalid_argument("MPI --threads must be 1 or equal to MPI_Comm_size");
            }
            opts.threads = mpi_comm_size;
            opts.schedule = OmpScheduleKind::Static;
            opts.schedule_str = "mpi";
            opts.chunk = 0;
            break;
    }
}

inline DotCliOptions parse_dot_cli(int argc,
                                   const char* const* argv,
                                   BuildTarget target = current_build_target(),
                                   int mpi_comm_size = 1) {
    if (argc > 1 && argv == nullptr) {
        throw std::invalid_argument("Null argv passed with argc > 1");
    }
    if (argc > 1) {
        for (int i = 1; i < argc; ++i) {
            if (argv[i] == nullptr) {
                throw std::invalid_argument("Null entry in argv");
            }
        }
    }

    DotCliOptions opts;
    std::unordered_set<std::string> seen_flags;

    if (argc > 1 && argv != nullptr) {
        for (int i = 1; i < argc; ++i) {
            std::string_view flag;
            bool has_inline_value = false;
            std::string_view inline_value;
            detail::extract_flag_and_value(std::string_view(argv[i]), flag, has_inline_value, inline_value);

            if (!seen_flags.insert(std::string(flag)).second) {
                throw std::invalid_argument("Duplicate CLI flag: " + std::string(flag));
            }

            if (flag == "--json") {
                if (has_inline_value) {
                    throw std::invalid_argument("--json does not accept a value");
                }
                opts.json = true;
            } else if (flag == "--variant") {
                opts.variant = std::string(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--n") {
                opts.n = detail::parse_uint64(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--threads") {
                opts.threads = detail::parse_int(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--schedule") {
                const std::string_view val = detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value);
                opts.schedule = detail::parse_cli_schedule(val);
                opts.schedule_str = std::string(val);
            } else if (flag == "--chunk") {
                opts.chunk = detail::parse_int(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--reps") {
                opts.reps = detail::parse_uint32(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--verify") {
                opts.verify = detail::parse_bool01(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else {
                throw std::invalid_argument("Unknown CLI flag for dot: " + std::string(flag));
            }
        }
    }

    if (seen_flags.find("--variant") == seen_flags.end()) {
        throw std::invalid_argument("Missing required --variant flag");
    }

    validate_dot_cli(opts, target, mpi_comm_size);
    return opts;
}

inline DotCliOptions parse_dot_cli(int argc,
                                   char* argv[],
                                   BuildTarget target = current_build_target(),
                                   int mpi_comm_size = 1) {
    return parse_dot_cli(argc, static_cast<const char* const*>(argv), target, mpi_comm_size);
}

inline DotCliOptions parse_dot_cli(int argc,
                                   std::nullptr_t,
                                   BuildTarget target = current_build_target(),
                                   int mpi_comm_size = 1) {
    return parse_dot_cli(argc, static_cast<const char* const*>(nullptr), target, mpi_comm_size);
}

inline void validate_kmeans_cli(KMeansCliOptions& opts,
                                BuildTarget target = current_build_target(),
                                int mpi_comm_size = 1) {
    if (opts.input_path.empty()) {
        throw std::invalid_argument("Missing or empty --input");
    }
    if (opts.variant.empty()) {
        throw std::invalid_argument("Missing required --variant");
    }
    const bool valid_variant =
        (opts.variant == "seq") ||
        (opts.variant == "seq_simd") ||
        (opts.variant == "omp_critical") ||
        (opts.variant == "omp_atomic") ||
        (opts.variant == "omp_thread_local") ||
        (opts.variant == "omp_fused_padded_simd") ||
        (opts.variant == "mpi");
    if (!valid_variant) {
        throw std::invalid_argument("Unknown kmeans --variant: " + opts.variant);
    }

    if (opts.k < 1ULL) {
        throw std::invalid_argument("--k must be >= 1");
    }
    if (opts.limit_n != 0ULL && opts.k > opts.limit_n) {
        throw std::invalid_argument("--k must be <= --n when --n > 0");
    }
    if (opts.init_method != "forgy" && opts.init_method != "kmeanspp") {
        throw std::invalid_argument("Invalid --init (expected forgy|kmeanspp): " + opts.init_method);
    }
    if (opts.mode != "fixed_iter" && opts.mode != "tol") {
        throw std::invalid_argument("Invalid --mode (expected fixed_iter|tol): " + opts.mode);
    }
    if (opts.max_iter < 1U) {
        throw std::invalid_argument("--max-iter must be >= 1");
    }
    if (!std::isfinite(opts.tol) || opts.tol < 0.0) {
        throw std::invalid_argument("--tol must be finite and >= 0.0");
    }
    if (opts.threads < 1) {
        throw std::invalid_argument("--threads must be >= 1");
    }
    if (opts.chunk < 0) {
        throw std::invalid_argument("--chunk must be >= 0");
    }

    if (opts.schedule_str == "static") {
        opts.schedule = OmpScheduleKind::Static;
    } else if (opts.schedule_str == "dynamic") {
        opts.schedule = OmpScheduleKind::Dynamic;
    } else if (opts.schedule_str == "guided") {
        opts.schedule = OmpScheduleKind::Guided;
    } else if (opts.schedule_str == "mpi" && target == BuildTarget::Mpi) {
        // Allowed for idempotent re-validation of normalized MPI options.
    } else {
        throw std::invalid_argument("Invalid --schedule: " + opts.schedule_str);
    }

    switch (target) {
        case BuildTarget::Seq:
            if (opts.variant != "seq" || opts.threads != 1 || opts.init_parallel) {
                throw std::invalid_argument("Build target 'seq' requires --variant seq, --threads 1, and --init-omp 0");
            }
            break;
        case BuildTarget::SeqSimd:
            if (opts.variant != "seq_simd" || opts.threads != 1 || opts.init_parallel) {
                throw std::invalid_argument("Build target 'seq_simd' requires --variant seq_simd, --threads 1, and --init-omp 0");
            }
            break;
        case BuildTarget::Omp:
        case BuildTarget::Debug:
        case BuildTarget::Asan:
            if (opts.variant != "omp_critical" &&
                opts.variant != "omp_atomic" &&
                opts.variant != "omp_thread_local" &&
                opts.variant != "omp_fused_padded_simd") {
                throw std::invalid_argument("OpenMP/Debug/ASan target requires an omp_* kmeans variant");
            }
            break;
        case BuildTarget::Mpi:
            if (opts.variant != "mpi" || opts.init_parallel) {
                throw std::invalid_argument("Build target 'mpi' requires --variant mpi and --init-omp 0");
            }
            if (mpi_comm_size < 1) {
                throw std::invalid_argument("mpi_comm_size must be >= 1");
            }
            if (opts.threads != 1 && opts.threads != mpi_comm_size) {
                throw std::invalid_argument("MPI --threads must be 1 or equal to MPI_Comm_size");
            }
            opts.threads = mpi_comm_size;
            opts.schedule = OmpScheduleKind::Static;
            opts.schedule_str = "mpi";
            opts.chunk = 0;
            break;
    }
}

inline KMeansCliOptions parse_kmeans_cli(int argc,
                                         const char* const* argv,
                                         BuildTarget target = current_build_target(),
                                         int mpi_comm_size = 1) {
    if (argc > 1 && argv == nullptr) {
        throw std::invalid_argument("Null argv passed with argc > 1");
    }
    if (argc > 1) {
        for (int i = 1; i < argc; ++i) {
            if (argv[i] == nullptr) {
                throw std::invalid_argument("Null entry in argv");
            }
        }
    }

    KMeansCliOptions opts;
    std::unordered_set<std::string> seen_flags;

    if (argc > 1 && argv != nullptr) {
        for (int i = 1; i < argc; ++i) {
            std::string_view flag;
            bool has_inline_value = false;
            std::string_view inline_value;
            detail::extract_flag_and_value(std::string_view(argv[i]), flag, has_inline_value, inline_value);

            if (!seen_flags.insert(std::string(flag)).second) {
                throw std::invalid_argument("Duplicate CLI flag: " + std::string(flag));
            }

            if (flag == "--json") {
                if (has_inline_value) {
                    throw std::invalid_argument("--json does not accept a value");
                }
                opts.json = true;
            } else if (flag == "--input") {
                opts.input_path = std::string(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--variant") {
                opts.variant = std::string(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--k") {
                opts.k = detail::parse_uint64(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--n") {
                opts.limit_n = detail::parse_uint64(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--d") {
                opts.limit_d = detail::parse_uint64(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--init") {
                opts.init_method = std::string(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--init-omp") {
                opts.init_parallel = detail::parse_bool01(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--mode") {
                opts.mode = std::string(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--max-iter") {
                opts.max_iter = detail::parse_uint32(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--tol") {
                opts.tol = detail::parse_double(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--seed") {
                opts.seed = detail::parse_uint64(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--threads") {
                opts.threads = detail::parse_int(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--schedule") {
                const std::string_view val = detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value);
                opts.schedule = detail::parse_cli_schedule(val);
                opts.schedule_str = std::string(val);
            } else if (flag == "--chunk") {
                opts.chunk = detail::parse_int(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else if (flag == "--sse-log") {
                opts.sse_log_path = std::string(detail::require_flag_value(argc, argv, i, flag, has_inline_value, inline_value));
            } else {
                throw std::invalid_argument("Unknown CLI flag for kmeans: " + std::string(flag));
            }
        }
    }

    if (seen_flags.find("--input") == seen_flags.end()) {
        throw std::invalid_argument("Missing required --input flag");
    }
    if (seen_flags.find("--variant") == seen_flags.end()) {
        throw std::invalid_argument("Missing required --variant flag");
    }
    if (seen_flags.find("--k") == seen_flags.end()) {
        throw std::invalid_argument("Missing required --k flag");
    }

    validate_kmeans_cli(opts, target, mpi_comm_size);
    return opts;
}

inline KMeansCliOptions parse_kmeans_cli(int argc,
                                         char* argv[],
                                         BuildTarget target = current_build_target(),
                                         int mpi_comm_size = 1) {
    return parse_kmeans_cli(argc, static_cast<const char* const*>(argv), target, mpi_comm_size);
}

inline KMeansCliOptions parse_kmeans_cli(int argc,
                                         std::nullptr_t,
                                         BuildTarget target = current_build_target(),
                                         int mpi_comm_size = 1) {
    return parse_kmeans_cli(argc, static_cast<const char* const*>(nullptr), target, mpi_comm_size);
}

} // namespace cli

#endif // TTSS_COMMON_CLI_HPP
