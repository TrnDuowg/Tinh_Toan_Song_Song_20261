#ifndef TTSS_DOT_DOT_COMMON_HPP
#define TTSS_DOT_DOT_COMMON_HPP

// Hàm dùng chung của Bài A1: sinh vector xác định, tham chiếu Kahan,
// băng thông và hoàn tất DotResult.

#include "dot/dot_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace dot {

inline double gen_a(std::uint64_t i) noexcept {
    // Giữ hai lần làm tròn giống build scalar khi target hỗ trợ FMA.
    return 1.0 + __builtin_assoc_barrier(static_cast<double>(i % 1024ULL) * 1e-3);
}

inline double gen_b(std::uint64_t i) noexcept {
    return 0.5 + __builtin_assoc_barrier(static_cast<double>((i * 7ULL + 3ULL) % 512ULL) * 1e-3);
}

// Chặn độ dài chuỗi cộng double. Với các tích dương của A1, 4096 số hạng
// cho cận sai số làm tròn nội khối khoảng 4.6e-13 ở binary64.
constexpr std::uint64_t kBlockSize = 4096;

class BlockTotal {
public:
    void add(double block_sum) noexcept {
        const double adjusted = block_sum - correction_;
        const double next = sum_ + adjusted;
        correction_ = (next - sum_) - adjusted;
        sum_ = next;
    }

    double value() const noexcept { return sum_; }

private:
    double sum_ = 0.0;
    double correction_ = 0.0;
};

// Tổng a[i]*b[i] bằng long double + cộng bù Kahan.
inline long double kahan_reference(const double* a, const double* b,
                                   std::uint64_t n) noexcept {
    long double sum = 0.0L;
    long double comp = 0.0L;
    for (std::uint64_t i = 0ULL; i < n; ++i) {
        const long double term = static_cast<long double>(a[i]) *
                                 static_cast<long double>(b[i]);
        const long double y = term - comp;
        const long double t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    return sum;
}

inline double bandwidth_gbps(std::uint64_t n, double t_compute_ms) noexcept {
    return (t_compute_ms > 0.0)
               ? (2.0 * static_cast<double>(n) * static_cast<double>(sizeof(double))) /
                     (t_compute_ms * 1e6)
               : 0.0;
}

// Điền value/ref/rel_error/băng thông/t_total vào kết quả (ngoài vùng đo).
inline void finalize(DotResult& r, const DotConfig& cfg, const double* a,
                     const double* b) {
    r.t_total_ms = r.t_init_ms + r.t_compute_ms;
    r.bandwidth_gbps = bandwidth_gbps(cfg.n, r.t_compute_ms);
    if (cfg.verify && cfg.n > 0ULL) {
        const long double ref = kahan_reference(a, b, cfg.n);
        r.ref_value = static_cast<double>(ref);
        const long double diff = std::abs(static_cast<long double>(r.value) - ref);
        r.rel_error = static_cast<double>(diff / std::max(1.0L, std::abs(ref)));
    } else {
        r.ref_value = 0.0;
        r.rel_error = 0.0;
    }
}

} // namespace dot

#endif // TTSS_DOT_DOT_COMMON_HPP
