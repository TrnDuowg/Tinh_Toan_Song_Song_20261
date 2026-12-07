#ifndef TTSS_DOT_DOT_VARIANTS_HPP
#define TTSS_DOT_DOT_VARIANTS_HPP

#include "dot/dot_types.hpp"

// Mỗi hàm tự cấp phát, khởi tạo, tính tích vô hướng `cfg.reps` lần và trả kết quả.
DotResult run_dot_seq(const DotConfig& cfg);               // dot_seq.cpp
DotResult run_dot_seq_simd(const DotConfig& cfg);          // dot_seq_simd.cpp
DotResult run_dot_omp_false_sharing(const DotConfig& cfg); // dot_omp.cpp
DotResult run_dot_omp_padded(const DotConfig& cfg);        // dot_omp.cpp
DotResult run_dot_omp_reduction(const DotConfig& cfg);     // dot_omp.cpp

#endif // TTSS_DOT_DOT_VARIANTS_HPP
