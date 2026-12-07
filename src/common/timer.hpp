#ifndef TTSS_COMMON_TIMER_HPP
#define TTSS_COMMON_TIMER_HPP

#include <chrono>

namespace timer {

using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;

inline TimePoint now() noexcept {
    return Clock::now();
}

inline double elapsed_ms(TimePoint start, TimePoint end) noexcept {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

class Stopwatch {
public:
    void start() noexcept {
        start_ = now();
        running_ = true;
    }

    double stop_ms() noexcept {
        if (running_) {
            last_elapsed_ms_ = timer::elapsed_ms(start_, now());
            running_ = false;
        }
        return last_elapsed_ms_;
    }

    double elapsed_ms() const noexcept {
        if (running_) {
            return timer::elapsed_ms(start_, now());
        }
        return last_elapsed_ms_;
    }

    void reset() noexcept {
        running_ = false;
        last_elapsed_ms_ = 0.0;
    }

private:
    TimePoint start_{};
    double last_elapsed_ms_ = 0.0;
    bool running_ = false;
};

class ScopedTimer {
public:
    explicit ScopedTimer(double& out_ms) noexcept
        : out_ms_(out_ms), start_(now()) {}

    ~ScopedTimer() noexcept {
        out_ms_ = elapsed_ms(start_, now());
    }

    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;

private:
    double& out_ms_;
    TimePoint start_;
};

class AccumulatingTimer {
public:
    explicit AccumulatingTimer(double& accum_ms) noexcept
        : accum_ms_(accum_ms), start_(now()) {}

    ~AccumulatingTimer() noexcept {
        accum_ms_ += elapsed_ms(start_, now());
    }

    AccumulatingTimer(const AccumulatingTimer&) = delete;
    AccumulatingTimer& operator=(const AccumulatingTimer&) = delete;

private:
    double& accum_ms_;
    TimePoint start_;
};

} // namespace timer

#endif // TTSS_COMMON_TIMER_HPP
