#ifndef TTSS_DOT_DOT_TYPES_HPP
#define TTSS_DOT_DOT_TYPES_HPP

// Kiểu dữ liệu Bài A1 (docs/interface_contract.md, mục 4.1).

#include "common/cli.hpp"

#include <cstdint>

// Dùng chung một định nghĩa lịch OpenMP với bộ phân tích CLI.
using OmpScheduleKind = cli::OmpScheduleKind;

enum class DotVariant {
    Seq,
    SeqSimd,
    OmpFalseSharing,
    OmpPadded,
    OmpReduction,
    Mpi
};

struct DotConfig {
    DotVariant variant = DotVariant::Seq;
    std::uint64_t n = 1000000ULL;
    int threads = 1;
    OmpScheduleKind schedule = OmpScheduleKind::Static;
    int chunk = 0;            // >= 0; 0 = mặc định của OpenMP runtime
    std::uint32_t reps = 1U;  // >= 1; dùng > 1 khi N nhỏ nằm trong cache
    bool verify = true;
};

struct DotResult {
    double value = 0.0;
    double ref_value = 0.0;
    double rel_error = 0.0;
    double t_io_ms = 0.0;
    double t_init_ms = 0.0;
    double t_compute_ms = 0.0;
    double t_total_ms = 0.0;
    double bandwidth_gbps = 0.0;
    std::uint64_t peak_rss_bytes = 0ULL;
};

#endif // TTSS_DOT_DOT_TYPES_HPP
