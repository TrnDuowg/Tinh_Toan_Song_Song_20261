#ifndef TTSS_COMMON_BIN_IO_HPP
#define TTSS_COMMON_BIN_IO_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
#error "bin_io requires a little-endian architecture"
#endif

static_assert(sizeof(double) == 8, "double must be 8 bytes (IEEE 754 binary64)");

namespace bin_io {

struct BinHeader {
    char magic[4];
    std::uint32_t version;
    std::uint64_t num_points;
    std::uint64_t num_dims;
};

static_assert(std::is_trivially_copyable_v<BinHeader>, "BinHeader must be trivially copyable");
static_assert(sizeof(BinHeader) == 24, "BinHeader must be exactly 24 bytes");
static_assert(offsetof(BinHeader, version) == 4, "version offset must be 4");
static_assert(offsetof(BinHeader, num_points) == 8, "num_points offset must be 8");
static_assert(offsetof(BinHeader, num_dims) == 16, "num_dims offset must be 16");

class BinFormatError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct MatrixData {
    std::uint64_t n = 0ULL;
    std::uint64_t d = 0ULL;
    std::vector<double> data;
};

namespace detail {

inline void read_exact_bytes(std::ifstream& ifs,
                             char* dst,
                             std::uint64_t byte_count,
                             const std::string& path) {
    constexpr std::uint64_t kMaxChunkBytes = 1ULL << 30;
    std::uint64_t offset = 0ULL;
    while (offset < byte_count) {
        const std::uint64_t remaining = byte_count - offset;
        const std::uint64_t chunk = (remaining < kMaxChunkBytes) ? remaining : kMaxChunkBytes;
        const auto chunk_ss = static_cast<std::streamsize>(chunk);
        ifs.read(dst + static_cast<std::size_t>(offset), chunk_ss);
        if (!ifs || ifs.gcount() != chunk_ss) {
            throw std::runtime_error("Failed to read binary matrix payload: " + path);
        }
        offset += chunk;
    }
}

} // namespace detail

inline MatrixData load_matrix(const std::string& path,
                              std::uint64_t limit_n = 0ULL,
                              std::uint64_t limit_d = 0ULL) {
    const std::filesystem::path fs_path(path);
    std::error_code ec;
    const std::uintmax_t raw_size = std::filesystem::file_size(fs_path, ec);
    if (ec) {
        throw std::system_error(ec, "Failed to stat binary file: " + path);
    }

    const bool regular = std::filesystem::is_regular_file(fs_path, ec);
    if (ec) {
        throw std::system_error(ec, "Failed to inspect binary file: " + path);
    }
    if (!regular) {
        throw std::runtime_error("Binary path is not a regular file: " + path);
    }

    std::ifstream ifs(fs_path, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open binary file: " + path);
    }

    if (raw_size < static_cast<std::uintmax_t>(sizeof(BinHeader))) {
        throw BinFormatError("Binary file smaller than 24-byte header: " + path);
    }

    BinHeader h{};
    ifs.read(reinterpret_cast<char*>(&h), static_cast<std::streamsize>(sizeof(BinHeader)));
    if (!ifs || ifs.gcount() != static_cast<std::streamsize>(sizeof(BinHeader))) {
        throw std::runtime_error("Failed to read 24-byte header: " + path);
    }

    if (std::memcmp(h.magic, "TTSS", 4) != 0) {
        throw BinFormatError("Invalid binary magic (expected TTSS): " + path);
    }
    if (h.version != 1U) {
        throw BinFormatError("Unsupported binary version (expected 1): " + path);
    }
    if (h.num_points < 1ULL || h.num_dims < 1ULL) {
        throw BinFormatError("Invalid binary dimensions (num_points and num_dims must be >= 1): " + path);
    }
    if (h.num_points > std::numeric_limits<std::uint64_t>::max() / h.num_dims) {
        throw BinFormatError("Binary dimensions overflow uint64_t: " + path);
    }

    const std::uint64_t total_elems = h.num_points * h.num_dims;
    if (total_elems > (std::numeric_limits<std::uint64_t>::max() - 24ULL) / sizeof(double)) {
        throw BinFormatError("Binary byte size overflows uint64_t: " + path);
    }

    const std::uint64_t expected_size = 24ULL + total_elems * sizeof(double);
    if (raw_size > static_cast<std::uintmax_t>(std::numeric_limits<std::uint64_t>::max()) ||
        static_cast<std::uint64_t>(raw_size) != expected_size) {
        throw BinFormatError("Binary file size mismatch: " + path);
    }

    if (limit_n > h.num_points || limit_d > h.num_dims) {
        throw std::invalid_argument("Requested matrix slice exceeds binary dimensions");
    }

    const std::uint64_t eff_n = (limit_n == 0ULL) ? h.num_points : limit_n;
    const std::uint64_t eff_d = (limit_d == 0ULL) ? h.num_dims : limit_d;
    const std::uint64_t slice_elems = eff_n * eff_d;

    if (slice_elems > std::numeric_limits<std::size_t>::max() / sizeof(double)) {
        throw std::runtime_error("Requested matrix slice exceeds addressable memory: " + path);
    }

    MatrixData out;
    out.n = eff_n;
    out.d = eff_d;
    out.data.resize(static_cast<std::size_t>(slice_elems));

    if (eff_d == h.num_dims) {
        detail::read_exact_bytes(
            ifs,
            reinterpret_cast<char*>(out.data.data()),
            slice_elems * sizeof(double),
            path);
    } else {
        const std::uint64_t row_bytes = eff_d * sizeof(double);
        const std::uint64_t skip_bytes = (h.num_dims - eff_d) * sizeof(double);
        if (skip_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max())) {
            throw std::runtime_error("Row skip offset exceeds std::streamoff range: " + path);
        }
        const auto skip_off = static_cast<std::streamoff>(skip_bytes);
        for (std::uint64_t i = 0ULL; i < eff_n; ++i) {
            detail::read_exact_bytes(
                ifs,
                reinterpret_cast<char*>(out.data.data() + static_cast<std::size_t>(i * eff_d)),
                row_bytes,
                path);
            if (i + 1ULL < eff_n) {
                ifs.seekg(skip_off, std::ios::cur);
                if (!ifs) {
                    throw std::runtime_error("Failed while seeking binary matrix row: " + path);
                }
            }
        }
    }

    for (double val : out.data) {
        if (!std::isfinite(val)) {
            throw BinFormatError("Non-finite value (NaN/Inf) in binary matrix: " + path);
        }
    }

    return out;
}

} // namespace bin_io

#endif // TTSS_COMMON_BIN_IO_HPP
