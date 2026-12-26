#ifndef TTSS_DOT_DOT_VARIANTS_HPP
#define TTSS_DOT_DOT_VARIANTS_HPP

#include "dot/dot_types.hpp"

// Mỗi hàm tự cấp phát, khởi tạo, tính tích vô hướng `cfg.reps` lần và trả kết quả.
DotResult run_dot_seq(const DotConfig& cfg);               // dot_seq.cpp
DotResult run_dot_seq_simd(const DotConfig& cfg);          // dot_seq_simd.cpp
DotResult run_dot_omp_false_sharing(const DotConfig& cfg); // dot_omp.cpp
DotResult run_dot_omp_padded(const DotConfig& cfg);        // dot_omp.cpp
DotResult run_dot_omp_reduction(const DotConfig& cfg);     // dot_omp.cpp

// Gọi tập thể trên MPI_COMM_WORLD sau MPI_Init. Kết quả và t_comm_ms chỉ có ý nghĩa ở rank 0.
// t_comm_ms là thời gian trung bình trong MPI_Reduce trên rank 0, đã nằm trong t_compute_ms.
DotResult run_dot_mpi(const DotConfig& cfg, double& t_comm_ms); // dot_mpi.cpp

#endif // TTSS_DOT_DOT_VARIANTS_HPP
