#ifndef TTSS_KMEANS_VARIANTS_HPP
#define TTSS_KMEANS_VARIANTS_HPP

#include "common/bin_io.hpp"
#include "kmeans/kmeans_types.hpp"

#include <cstdint>
#include <vector>

namespace ttss_kmeans {

/** Samples K distinct initial centroids from data using uniform Forgy selection. */
std::vector<double> init_forgy(const double* data,
                               std::uint64_t n,
                               std::uint64_t d,
                               std::uint64_t k,
                               std::uint64_t seed);

/** Selects K initial centroids using sequential or OpenMP-parallel K-means++. */
std::vector<double> init_kmeanspp(const double* data,
                                  std::uint64_t n,
                                  std::uint64_t d,
                                  std::uint64_t k,
                                  std::uint64_t seed,
                                  bool parallel,
                                  int threads,
                                  OmpScheduleKind schedule,
                                  int chunk);

/** Dispatches centroid initialization according to cfg (returns K * D row-major). */
std::vector<double> init_centroids(const bin_io::MatrixData& matrix,
                                   const KMeansConfig& cfg);

/** Runs strict scalar sequential Lloyd K-means (compiled with -fno-tree-vectorize). */
KMeansResult run_kmeans_seq(const bin_io::MatrixData& matrix,
                            const KMeansConfig& cfg,
                            const std::vector<double>* initial_centroids = nullptr);

/** Runs SIMD-vectorized sequential Lloyd K-means (compiled with -fopenmp-simd). */
KMeansResult run_kmeans_seq_simd(const bin_io::MatrixData& matrix,
                                 const KMeansConfig& cfg,
                                 const std::vector<double>* initial_centroids = nullptr);

/** Runs OpenMP shared-memory K-means variants (critical, atomic, thread_local, fused_padded_simd). */
KMeansResult run_kmeans_omp(const bin_io::MatrixData& matrix,
                            const KMeansConfig& cfg,
                            const std::vector<double>* initial_centroids = nullptr);

/** Runs distributed-memory MPI K-means; rank 0 populates full result, metrics, and history. */
KMeansResult run_kmeans_mpi(const bin_io::MatrixData* rank0_matrix,
                            const KMeansConfig& cfg,
                            const std::vector<double>* initial_centroids = nullptr);

} // namespace ttss_kmeans

#endif // TTSS_KMEANS_VARIANTS_HPP
