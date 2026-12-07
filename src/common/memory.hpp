#ifndef TTSS_COMMON_MEMORY_HPP
#define TTSS_COMMON_MEMORY_HPP

#include <cstdint>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <fstream>
#include <sstream>
#include <string>
#include <sys/resource.h>
#endif

namespace memory {

inline std::uint64_t get_peak_rss_bytes() noexcept {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)) != 0) {
        return static_cast<std::uint64_t>(pmc.PeakWorkingSetSize);
    }
    return 0ULL;
#elif defined(__linux__)
    std::ifstream status_file("/proc/self/status");
    if (status_file.is_open()) {
        std::string line;
        while (std::getline(status_file, line)) {
            if (line.compare(0, 6, "VmHWM:") == 0) {
                std::istringstream iss(line.substr(6));
                std::uint64_t kb = 0ULL;
                if (iss >> kb) {
                    return kb * 1024ULL;
                }
            }
        }
    }
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) == 0 && usage.ru_maxrss > 0) {
        return static_cast<std::uint64_t>(usage.ru_maxrss) * 1024ULL;
    }
    return 0ULL;
#else
    return 0ULL;
#endif
}

} // namespace memory

#endif // TTSS_COMMON_MEMORY_HPP
